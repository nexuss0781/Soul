//! Metacognition — the operation envelope (§7), the permission table and the
//! frozen tool names (§8), the reinforcement procedure (§5.2), the probe gate
//! (§5.3) and the halt conditions (§7).
//!
//! This module **implements** the design; it does not invent it. Concretely:
//!
//! * [`OpEnvelope`] is emitted for every operation the agent performs on behalf
//!   of an actor, with a monotonic `op_id`, the operation's stable snake_case
//!   name, its instant, its parent operation, the episode it concerns and a
//!   short human summary (never a raw matrix).
//! * [`Permission`] is the §8 table, and [`Metacognition::authorize`] enforces it
//!   in code: a teacher call to `reinforce` / `forget` / `replay` is a structured
//!   [`AgentError::Permission`] **and** a journaled attempt.
//! * [`Metacognition::reinforce`] is the §5.2 procedure's arithmetic: one habit
//!   logit delta per judged step, clamped to `[−clamp, +clamp]`, journaled as an
//!   `OpMarker/Reinforcement` whose `caused_by` is the episode.
//! * [`ProbeGate`] is the §5.3 gate: the probe action distribution must shift
//!   toward the taught-comfort action versus the pre-teaching baseline.
//! * [`HaltReason`] covers the three §7 halt conditions: corruption on open, a
//!   γ̂ clamp-saturation burst, and non-finite telemetry. A halt is always a
//!   structured error returned to the caller — never a panic and never silent
//!   corruption.

use std::collections::{BTreeMap, VecDeque};

use crate::memory::{Actor, JournalEntry, OpMarkerKind};
use crate::meta_cognition::teacher::TeacherRecord;

use super::error::{AgentError, AgentResult};

/// Operational D-4 window: the latest 64 teacher-labelled confidence
/// predictions, with 58 correct required (90.625%, the first whole count at or
/// above 90%). Neutral judgements are not binary labels and are excluded.
pub const HANDOVER_WINDOW: usize = 64;
pub const HANDOVER_REQUIRED_CORRECT: usize = 58;

/// One operation the agent performed on behalf of an actor (design §7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpEnvelope {
    /// Monotonic per agent, starting at 1.
    pub op_id: u64,
    /// Who asked for the operation.
    pub actor: Actor,
    /// Stable snake_case operation name from §8 (§7 field name is `operation`).
    pub operation: &'static str,
    /// The operation's instant on the lesson clock, nanoseconds.
    pub at_ns: u64,
    /// The parent operation, when this one happened inside another.
    pub cause: Option<u64>,
    /// The episode this operation concerns, when it concerns one.
    pub episode_key: Option<Vec<u8>>,
    /// A human summary of at most 256 bytes; never a raw matrix or belief.
    pub detail: String,
}

impl OpEnvelope {
    /// A one-line rendering for logs and tests.
    pub fn summary(&self) -> String {
        format!(
            "op {} {} {} -> {}",
            self.op_id,
            self.actor.name(),
            self.operation,
            self.detail
        )
    }
}

/// The frozen tool surface (design §8). Names are the training target for the
/// future 135M teacher and must not change.
pub const TOOL_NAMES: [&str; 13] = [
    "perceive_text",
    "observe_passive",
    "run_lesson",
    "signal_teacher",
    "request_probe",
    "recall_context",
    "recall_by_key",
    "memory_health",
    "checkpoint",
    "resume",
    "reinforce",
    "forget",
    "replay",
];

/// Whether a tool mutates durable state. Every mutating tool is journaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Reads only (still enveloped; external recalls are journaled).
    Read,
    /// Mutates durable state; always journaled.
    Mutate,
}

/// Who may call a tool (design §8, "Actor allowed" column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permission {
    /// Any actor, including the teacher.
    Anyone,
    /// The teacher and the baby only.
    TeacherOrBaby,
    /// The teacher and metacognition only.
    TeacherOrMetacognition,
    /// Metacognition only; a teacher call is a permission error.
    MetacognitionOnly,
}

/// The §8 table, one row per frozen tool.
pub fn permission_of(tool: &str) -> Option<Permission> {
    Some(match tool {
        "perceive_text" => Permission::TeacherOrBaby,
        "observe_passive" => Permission::TeacherOrBaby,
        "run_lesson" => Permission::Anyone,
        "signal_teacher" => Permission::Anyone,
        "request_probe" => Permission::Anyone,
        "recall_context" => Permission::TeacherOrMetacognition,
        "recall_by_key" => Permission::TeacherOrMetacognition,
        "memory_health" => Permission::Anyone,
        "checkpoint" => Permission::TeacherOrMetacognition,
        "resume" => Permission::TeacherOrMetacognition,
        "reinforce" => Permission::MetacognitionOnly,
        "forget" => Permission::MetacognitionOnly,
        "replay" => Permission::MetacognitionOnly,
        _ => return None,
    })
}

/// The §8 effect column.
pub fn effect_of(tool: &str) -> Option<Effect> {
    Some(match tool {
        "recall_context" | "recall_by_key" | "memory_health" => Effect::Read,
        "perceive_text" | "observe_passive" | "run_lesson" | "signal_teacher" | "request_probe"
        | "checkpoint" | "resume" | "reinforce" | "forget" | "replay" => Effect::Mutate,
        _ => return None,
    })
}

/// Tools that must never hand a raw belief, matrix or evidence payload to the
/// teacher (design §8 "explicitly not exposed"). Used by the schema test.
pub const FORBIDDEN_TOOLS: [&str; 13] = [
    "set_precision",
    "set_preference",
    "set_inferred_precision",
    "commit_charge",
    "query_belief",
    "query_affect",
    "export_evidence",
    "import_evidence",
    "observe",
    "step_emotion",
    "learn",
    "act",
    "reset_episode",
];

/// The §5.3 probe gate verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeGate {
    /// The action the teaching block comforted.
    pub taught_action: u16,
    /// Pre-teaching probe action rates, indexed by action.
    pub baseline: Vec<f64>,
    /// Post-teaching probe action rates, indexed by action.
    pub after: Vec<f64>,
    /// The probed comforted-action rate before teaching.
    pub baseline_rate: f64,
    /// The probed comforted-action rate after teaching.
    pub after_rate: f64,
    /// The required improvement (the config's margin).
    pub margin: f64,
    /// The baseline blocks' **combined reference profile**: the per-action
    /// mean of the baseline blocks available to this gate.
    ///
    /// With one baseline this is that block's distribution. When the gate runs
    /// in a later lesson of the same agent, the `FLAG_PROBE` episodes already
    /// recorded are an unbiased pre-teaching measurement (they predate this
    /// lesson's teaching block), so the reference is their mean too. Averaging
    /// `m` blocks of `n` samples is still an unbiased block estimator of
    /// `P(a)` and has `m` times the samples, which is what a 24-step block
    /// needs to resolve a 0.1 margin — and what makes the gate falsifiable: an
    /// inverted teacher drives the taught action **down** in the post block
    /// while the reference stays where the untaught curriculum put it.
    pub reference: Vec<f64>,
    /// Whether the gate passed.
    pub passed: bool,
}

impl ProbeGate {
    /// The verdict as a one-line summary.
    pub fn summary(&self) -> String {
        format!(
            "taught action {}: {:.3} -> {:.3} (margin {:.3}) => {}",
            self.taught_action,
            self.baseline_rate,
            self.after_rate,
            self.margin,
            if self.passed { "passed" } else { "failed" }
        )
    }
}

/// One **real** teacher-off probe block (design §5.3).
///
/// A block is a trial the agent runs through its normal step path — engine,
/// filter, beam, selection, episode — with no teacher callback at all:
/// `teacher_signal = 0`, `FLAG_PROBE | FLAG_NO_TEACHER` set, `actor = Baby`,
/// `op = ObserveStep`, and **no reinforcement**. The block's telemetry is the
/// realised action tally over its steps; the gate reads the taught action's
/// rate from that tally, and both the baseline and the post-teaching probe are
/// measured exactly the same way.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeBlock {
    /// The stage the block ran in.
    pub stage: u8,
    /// The durable trial number the block claimed.
    pub trial: u32,
    /// The observation the first step saw (the probe runs the same curriculum).
    pub first_observation: u16,
    /// Steps taken in the block.
    pub steps: u32,
    /// Per-action counts over the block's steps, indexed by action.
    pub tally: Vec<u64>,
    /// Per-action rates over the block's steps (the tally normalised).
    pub rates: Vec<f64>,
    /// The episode keys the block wrote, in order.
    pub episodes: Vec<Vec<u8>>,
    /// `γ̄` before the block.
    pub expected_precision_before: f64,
    /// `γ̄` after the block (equal: a probe takes no judgement).
    pub expected_precision_after: f64,
    /// The factor-`E` action logits before the block.
    pub habit_logits_before: Vec<f64>,
    /// The factor-`E` action logits after the block (must be identical).
    pub habit_logits_after: Vec<f64>,
}

impl ProbeBlock {
    /// The realised rate of `action` over the block.
    pub fn rate_of(&self, action: u16) -> f64 {
        self.rates.get(usize::from(action)).copied().unwrap_or(0.0)
    }

    /// The most-taken action at the end of the block.
    pub fn argmax_action(&self) -> Option<u16> {
        let mut best: Option<(u16, u64)> = None;
        for (action, &count) in self.tally.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let action = u16::try_from(action).ok()?;
            best = match best {
                Some((_, best_count)) if best_count >= count => best,
                _ => Some((action, count)),
            };
        }
        best.map(|(action, _)| action)
    }

    /// Whether the block left the habit channel exactly as it found it (§5.3:
    /// a probe is never reinforced).
    pub fn is_untaught(&self) -> bool {
        self.habit_logits_before == self.habit_logits_after
    }

    /// The block as a one-line summary.
    pub fn summary(&self) -> String {
        format!(
            "probe {}x{:?} (trial {})",
            self.steps, self.tally, self.trial
        )
    }
}

/// The three §7 halt conditions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HaltReason {
    /// A store failed to open (corruption): the agent refuses to run on it.
    Corruption {
        /// Which store.
        store: String,
        /// What was wrong.
        detail: String,
    },
    /// The γ̂ clamp saturated more than the threshold in one trial.
    ClampBurst {
        /// Events observed in the burst window.
        events: u64,
        /// The configured threshold.
        threshold: u64,
    },
    /// A telemetry scalar was not finite.
    NonFinite {
        /// The offending quantity.
        quantity: &'static str,
    },
}

impl HaltReason {
    /// A stable error code for the caller.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Corruption { .. } => "agent.halt.corruption",
            Self::ClampBurst { .. } => "agent.halt.clamp_burst",
            Self::NonFinite { .. } => "agent.halt.non_finite",
        }
    }
}

/// The supervisor: envelope emission, permissions, reinforcement, and halts.
#[derive(Clone, Debug)]
pub struct Metacognition {
    next_op_id: u64,
    envelopes: Vec<OpEnvelope>,
    /// Per-action habit logits the supervisor has reinforced (its own view; the
    /// authoritative copy lives in the model's factor E).
    habits: BTreeMap<u16, f64>,
    habit_clamp: f64,
    delta: f64,
    clamp_burst_threshold: u64,
    halted: Option<HaltReason>,
    max_envelopes: usize,
    engine_stepped_count: u64,
    pending_teacher_record: Option<TeacherRecord>,
    last_teacher_record: Option<TeacherRecord>,
    handover_samples: VecDeque<bool>,
    handover_latched: bool,
}

impl Metacognition {
    /// A supervisor for a configuration.
    pub fn new(habit_clamp: f64, delta: f64, clamp_burst_threshold: u64) -> Self {
        Self {
            next_op_id: 1,
            envelopes: Vec::new(),
            habits: BTreeMap::new(),
            habit_clamp,
            delta,
            clamp_burst_threshold,
            halted: None,
            max_envelopes: 4096,
            engine_stepped_count: 0,
            pending_teacher_record: None,
            last_teacher_record: None,
            handover_samples: VecDeque::with_capacity(HANDOVER_WINDOW),
            handover_latched: false,
        }
    }

    /// The next operation id that will be emitted.
    pub const fn next_op_id(&self) -> u64 {
        self.next_op_id
    }

    /// Restore the next externally visible operation id from a committed host
    /// runtime-state marker. Existing envelopes are intentionally transient.
    pub(crate) fn restore_next_op_id(&mut self, next_op_id: u64) {
        self.next_op_id = self.next_op_id.max(next_op_id.max(1));
    }

    /// Rebuild the supervisor's arithmetic view from authoritative factor E.
    pub(crate) fn restore_habit(&mut self, action: u16, value: f64) {
        if value.is_finite() {
            self.habits.insert(action, value);
        }
    }

    /// Number of active-inference lesson steps forwarded through C1–C9.
    pub const fn engine_stepped_count(&self) -> u64 {
        self.engine_stepped_count
    }

    /// Record one successfully processed C1–C9 step.
    pub(crate) fn note_engine_step(&mut self) {
        self.engine_stepped_count = self.engine_stepped_count.saturating_add(1);
    }

    /// The teacher record most recently delivered to C1–C9.
    pub const fn last_teacher_record(&self) -> Option<TeacherRecord> {
        self.last_teacher_record
    }

    /// Queue a validated teacher record for the corresponding interconnect step.
    pub(crate) fn queue_teacher_record(&mut self, record: TeacherRecord) {
        self.pending_teacher_record = Some(record);
    }

    /// Consume a queued teacher record at the corresponding C1–C9 boundary.
    pub(crate) fn take_teacher_record(&mut self) -> Option<TeacherRecord> {
        self.pending_teacher_record.take()
    }

    /// Record the teacher record passed to the C1–C9 input.
    pub(crate) fn note_teacher_record(&mut self, record: TeacherRecord) {
        self.last_teacher_record = Some(record);
    }

    /// Compare one C6 confidence classification against a non-neutral teacher
    /// label. Returns the just-completed window only at the one-way transition.
    pub(crate) fn observe_handover_prediction(
        &mut self,
        prediction: bool,
        teacher_label: bool,
    ) -> Option<(usize, usize)> {
        if self.handover_latched {
            return None;
        }
        if self.handover_samples.len() == HANDOVER_WINDOW {
            self.handover_samples.pop_front();
        }
        self.handover_samples.push_back(prediction == teacher_label);
        if self.handover_samples.len() != HANDOVER_WINDOW {
            return None;
        }
        let correct = self
            .handover_samples
            .iter()
            .filter(|sample| **sample)
            .count();
        (correct >= HANDOVER_REQUIRED_CORRECT).then(|| {
            self.handover_latched = true;
            (self.handover_samples.len(), correct)
        })
    }

    /// Restore the rolling accuracy window and one-way latch from journal data.
    pub(crate) fn restore_handover(
        &mut self,
        samples: impl IntoIterator<Item = bool>,
        latched: bool,
    ) {
        self.handover_samples.clear();
        for sample in samples {
            if self.handover_samples.len() == HANDOVER_WINDOW {
                self.handover_samples.pop_front();
            }
            self.handover_samples.push_back(sample);
        }
        self.handover_latched = latched;
    }

    /// Whether the handover transition has already been durably recorded.
    pub const fn handover_latched(&self) -> bool {
        self.handover_latched
    }

    /// Every envelope emitted so far, oldest first.
    pub fn envelopes(&self) -> &[OpEnvelope] {
        &self.envelopes
    }

    /// The envelopes emitted for one operation name.
    pub fn envelopes_for<'a>(&'a self, operation: &'a str) -> impl Iterator<Item = &'a OpEnvelope> {
        self.envelopes
            .iter()
            .filter(move |envelope| envelope.operation == operation)
    }

    /// Stamps and records one envelope for `(actor, operation)`.
    ///
    /// The `op_id` is monotonic and never reused; the envelope is kept bounded so
    /// a very long session cannot grow without limit (the durable audit lives in
    /// the journal).
    pub fn emit(
        &mut self,
        actor: Actor,
        operation: &'static str,
        at_ns: u64,
        cause: Option<u64>,
        episode_key: Option<Vec<u8>>,
        detail: impl Into<String>,
    ) -> OpEnvelope {
        let envelope = OpEnvelope {
            op_id: self.next_op_id,
            actor,
            operation,
            at_ns,
            cause,
            episode_key,
            detail: truncate(detail.into()),
        };
        self.next_op_id = self.next_op_id.saturating_add(1);
        if self.envelopes.len() >= self.max_envelopes {
            // Bounded memory: drop the oldest quarter, keeping recent context.
            let drop_to = self.max_envelopes / 4;
            self.envelopes.drain(..drop_to);
        }
        self.envelopes.push(envelope.clone());
        envelope
    }

    /// Enforces the §8 table for `(actor, tool)`.
    ///
    /// A denied call returns [`AgentError::Permission`]; the caller journals the
    /// attempt (see `UnifiedAgent::journal_denied`).
    pub fn authorize(&self, actor: Actor, tool: &str) -> AgentResult<()> {
        let permission = permission_of(tool).ok_or_else(|| AgentError::UnknownTool {
            tool: tool.to_owned(),
        })?;
        let allowed = match permission {
            Permission::Anyone => true,
            Permission::TeacherOrBaby => matches!(actor, Actor::Teacher | Actor::Baby),
            Permission::TeacherOrMetacognition => {
                matches!(actor, Actor::Teacher | Actor::Metacognition)
            }
            Permission::MetacognitionOnly => actor == Actor::Metacognition,
        };
        if allowed {
            Ok(())
        } else {
            Err(AgentError::Permission {
                actor,
                tool: tool.to_owned(),
                permission: match permission {
                    Permission::Anyone => "anyone",
                    Permission::TeacherOrBaby => "teacher_or_baby",
                    Permission::TeacherOrMetacognition => "teacher_or_metacognition",
                    Permission::MetacognitionOnly => "metacognition_only",
                },
            })
        }
    }

    /// The habit logit the supervisor believes `action` carries.
    pub fn habit(&self, action: u16) -> f64 {
        self.habits.get(&action).copied().unwrap_or(0.0)
    }

    /// Computes the §5.2 habit delta for one judged step and updates the
    /// supervisor's own view of the habit, clamped to `[−clamp, +clamp]`.
    ///
    /// Returns the delta **actually applied** (which differs from the table delta
    /// when the clamp truncates it). The caller applies the same delta to the
    /// model's factor E through `HabitFactor::reinforce_action_habit`.
    pub fn plan_reinforcement(&mut self, action: u16, comfort: i16) -> AgentResult<f64> {
        if let Some(halt) = &self.halted {
            return Err(AgentError::Halted(Box::new(halt.clone())));
        }
        let requested = match comfort {
            0 => 0.0,
            value if value > 0 => self.delta,
            _ => -self.delta,
        };
        let current = self.habit(action);
        let next = (current + requested).clamp(-self.habit_clamp, self.habit_clamp);
        let applied = next - current;
        if !applied.is_finite() {
            return Err(AgentError::Halted(Box::new(HaltReason::NonFinite {
                quantity: "habit delta",
            })));
        }
        self.habits.insert(action, next);
        Ok(applied)
    }

    /// Journals a reinforcement as `OpMarker/Reinforcement` (§5.2 step 4).
    pub fn journal_reinforcement(
        journal: &mut crate::memory::Journal,
        at_ns: u64,
        episode_key: &[u8],
        action: u16,
        applied: f64,
        comfort: i16,
    ) -> AgentResult<()> {
        journal.append(JournalEntry::OpMarker {
            kind: OpMarkerKind::Reinforcement,
            actor: Actor::Metacognition,
            at_ns,
            caused_by: Some(episode_key.to_vec()),
            summary: format!("action {action} comfort {comfort:+} delta {applied:+.4}"),
        })?;
        Ok(())
    }

    /// Journals a denied tool attempt (§8: "journaled as an attempt").
    pub fn journal_denied(
        journal: &mut crate::memory::Journal,
        at_ns: u64,
        actor: Actor,
        tool: &str,
        reason: &str,
    ) -> AgentResult<()> {
        journal.append(JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor,
            at_ns,
            caused_by: None,
            summary: format!("denied {tool}: {reason}"),
        })?;
        Ok(())
    }

    /// Journals a generic operation marker.
    pub fn journal_marker(
        journal: &mut crate::memory::Journal,
        kind: OpMarkerKind,
        actor: Actor,
        at_ns: u64,
        caused_by: Option<Vec<u8>>,
        summary: impl Into<String>,
    ) -> AgentResult<()> {
        journal.append(JournalEntry::OpMarker {
            kind,
            actor,
            at_ns,
            caused_by,
            summary: truncate(summary.into()),
        })?;
        Ok(())
    }

    /// The §5.3 probe gate.
    ///
    /// `baseline` is the reference action distribution (the mean of the
    /// `FLAG_PROBE` blocks that predate the teaching block), `after` is the
    /// post-teaching probe block's distribution, and the gate passes only when
    /// the taught action's rate rises **strictly** by more than `margin`:
    /// `after_rate > baseline_rate + margin`, never `>=`.
    pub fn probe_gate(
        taught_action: u16,
        baseline: &[f64],
        after: &[f64],
        margin: f64,
    ) -> ProbeGate {
        let rate = |dist: &[f64], action: u16| -> f64 {
            dist.get(usize::from(action)).copied().unwrap_or(0.0)
        };
        let baseline_rate = rate(baseline, taught_action);
        let after_rate = rate(after, taught_action);
        ProbeGate {
            taught_action,
            baseline: baseline.to_vec(),
            after: after.to_vec(),
            baseline_rate,
            after_rate,
            margin,
            reference: baseline.to_vec(),
            passed: after_rate > baseline_rate + margin,
        }
    }

    /// Halts: a corruption on open (§7).
    pub fn halt_corruption(&mut self, store: impl Into<String>, detail: impl Into<String>) {
        self.halted.get_or_insert(HaltReason::Corruption {
            store: store.into(),
            detail: detail.into(),
        });
    }

    /// Halts: non-finite telemetry (§7).
    pub fn halt_non_finite(&mut self, quantity: &'static str) {
        self.halted
            .get_or_insert(HaltReason::NonFinite { quantity });
    }

    /// Halts: a γ̂ clamp-saturation burst (§7, from the E4 counter).
    pub fn check_clamp_burst(&mut self, events: u64) -> AgentResult<()> {
        if events > self.clamp_burst_threshold {
            let reason = HaltReason::ClampBurst {
                events,
                threshold: self.clamp_burst_threshold,
            };
            self.halted.get_or_insert_with(|| reason.clone());
            return Err(AgentError::Halted(Box::new(reason)));
        }
        Ok(())
    }

    /// Checks a batch of telemetry scalars for finiteness, halting on the first
    /// offender.
    pub fn check_finite(&mut self, values: &[(&'static str, f64)]) -> AgentResult<()> {
        for (quantity, value) in values {
            if !value.is_finite() {
                self.halt_non_finite(quantity);
                return Err(AgentError::Halted(Box::new(HaltReason::NonFinite {
                    quantity,
                })));
            }
        }
        Ok(())
    }

    /// The recorded halt, if any.
    pub const fn halted(&self) -> Option<&HaltReason> {
        self.halted.as_ref()
    }

    /// Refuses further work once halted.
    pub fn ensure_running(&self) -> AgentResult<()> {
        match &self.halted {
            None => Ok(()),
            Some(reason) => Err(AgentError::Halted(Box::new(reason.clone()))),
        }
    }
}

fn truncate(mut detail: String) -> String {
    const LIMIT: usize = 256;
    if detail.len() <= LIMIT {
        return detail;
    }
    let mut cut = LIMIT;
    while cut > 0 && !detail.is_char_boundary(cut) {
        cut -= 1;
    }
    detail.truncate(cut);
    detail
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Journal;

    #[test]
    fn tool_names_and_permissions_pin_the_design_table() {
        // §8 verbatim: the frozen names, in order.
        assert_eq!(
            TOOL_NAMES,
            [
                "perceive_text",
                "observe_passive",
                "run_lesson",
                "signal_teacher",
                "request_probe",
                "recall_context",
                "recall_by_key",
                "memory_health",
                "checkpoint",
                "resume",
                "reinforce",
                "forget",
                "replay",
            ]
        );
        for tool in TOOL_NAMES {
            assert!(permission_of(tool).is_some(), "{tool} has a permission");
            assert!(effect_of(tool).is_some(), "{tool} has an effect");
        }
        assert_eq!(
            permission_of("reinforce"),
            Some(Permission::MetacognitionOnly)
        );
        assert_eq!(permission_of("forget"), Some(Permission::MetacognitionOnly));
        assert_eq!(permission_of("replay"), Some(Permission::MetacognitionOnly));
        assert_eq!(
            permission_of("recall_context"),
            Some(Permission::TeacherOrMetacognition)
        );
        assert_eq!(
            permission_of("perceive_text"),
            Some(Permission::TeacherOrBaby)
        );
        assert_eq!(permission_of("memory_health"), Some(Permission::Anyone));
        assert_eq!(permission_of("set_preference"), None);
        assert_eq!(effect_of("reinforce"), Some(Effect::Mutate));
        assert_eq!(effect_of("memory_health"), Some(Effect::Read));
    }

    #[test]
    fn forbidden_tools_are_not_in_the_table() {
        for tool in FORBIDDEN_TOOLS {
            assert!(permission_of(tool).is_none(), "{tool} must stay unexposed");
        }
    }

    #[test]
    fn teacher_cannot_reach_metacognition_only_tools() {
        let supervisor = Metacognition::new(4.0, 0.25, 8);
        for tool in ["reinforce", "forget", "replay"] {
            let error = supervisor.authorize(Actor::Teacher, tool).unwrap_err();
            assert!(matches!(error, AgentError::Permission { .. }));
            assert_eq!(error.code(), "agent.permission");
            supervisor.authorize(Actor::Metacognition, tool).unwrap();
        }
        // And the converse direction: metacognition is not the baby.
        assert!(supervisor.authorize(Actor::Baby, "recall_context").is_err());
        assert!(
            supervisor
                .authorize(Actor::Teacher, "recall_context")
                .is_ok()
        );
    }

    #[test]
    fn unknown_tools_are_structured_errors() {
        let supervisor = Metacognition::new(4.0, 0.25, 8);
        let error = supervisor
            .authorize(Actor::Teacher, "set_preference")
            .unwrap_err();
        assert!(matches!(error, AgentError::UnknownTool { .. }));
    }

    #[test]
    fn envelopes_are_monotonic_and_bounded() {
        let mut supervisor = Metacognition::new(4.0, 0.25, 8);
        let first = supervisor.emit(Actor::Baby, "observe_passive", 10, None, None, "symbol 3");
        let second = supervisor.emit(
            Actor::Teacher,
            "run_lesson",
            20,
            Some(first.op_id),
            Some(b"key".to_vec()),
            "4 steps",
        );
        assert_eq!(first.op_id, 1);
        assert_eq!(second.op_id, 2);
        assert_eq!(second.cause, Some(1));
        assert_eq!(supervisor.next_op_id(), 3);
        assert_eq!(supervisor.envelopes().len(), 2);
        // Detail is bounded at 256 bytes.
        let long = supervisor.emit(
            Actor::Baby,
            "memory_health",
            30,
            None,
            None,
            "x".repeat(1000),
        );
        assert_eq!(long.detail.len(), 256);
    }

    #[test]
    fn reinforcement_follows_the_locked_delta_table_and_clamps() {
        let mut supervisor = Metacognition::new(4.0, 0.25, 8);
        assert_eq!(supervisor.plan_reinforcement(1, 1).unwrap(), 0.25);
        assert_eq!(supervisor.plan_reinforcement(1, 0).unwrap(), 0.0);
        assert_eq!(supervisor.plan_reinforcement(1, -1).unwrap(), -0.25);
        assert_eq!(supervisor.habit(1), 0.0);
        let mut supervisor = Metacognition::new(4.0, 0.25, 8);
        for _ in 0..20 {
            supervisor.plan_reinforcement(0, 1).unwrap();
        }
        assert!((supervisor.habit(0) - 4.0).abs() < 1e-12, "clamped at +4");
        for _ in 0..40 {
            supervisor.plan_reinforcement(0, -1).unwrap();
        }
        assert!((supervisor.habit(0) + 4.0).abs() < 1e-12, "clamped at -4");
    }

    #[test]
    fn reinforcement_is_journaled_with_causation() {
        let mut journal = Journal::volatile();
        Metacognition::journal_reinforcement(&mut journal, 42, b"episode-key", 1, 0.25, 1).unwrap();
        let marker = journal.markers().next().unwrap();
        match marker {
            JournalEntry::OpMarker {
                kind,
                actor,
                at_ns,
                caused_by,
                summary,
            } => {
                assert_eq!(*kind, OpMarkerKind::Reinforcement);
                assert_eq!(*actor, Actor::Metacognition);
                assert_eq!(*at_ns, 42);
                assert_eq!(caused_by.as_deref(), Some(&b"episode-key"[..]));
                assert!(summary.contains("action 1"));
            }
            other => panic!("unexpected entry: {other:?}"),
        }
    }

    #[test]
    fn denied_attempts_are_journaled() {
        let mut journal = Journal::volatile();
        Metacognition::journal_denied(
            &mut journal,
            7,
            Actor::Teacher,
            "forget",
            "metacognition_only",
        )
        .unwrap();
        let marker = journal.markers().next().unwrap();
        match marker {
            JournalEntry::OpMarker { summary, actor, .. } => {
                assert_eq!(*actor, Actor::Teacher);
                assert!(summary.contains("denied forget"));
            }
            other => panic!("unexpected entry: {other:?}"),
        }
    }

    #[test]
    fn the_probe_gate_needs_a_shift_toward_the_taught_action() {
        let pass = Metacognition::probe_gate(1, &[0.6, 0.4], &[0.3, 0.7], 0.0);
        assert!(pass.passed);
        assert_eq!(pass.baseline_rate, 0.4);
        assert_eq!(pass.after_rate, 0.7);
        assert!(pass.summary().contains("passed"));

        let fail = Metacognition::probe_gate(1, &[0.6, 0.4], &[0.45, 0.55], 0.25);
        assert!(!fail.passed);

        // No change at all never passes.
        let flat = Metacognition::probe_gate(0, &[0.5, 0.5], &[0.5, 0.5], 0.0);
        assert!(!flat.passed);
    }

    #[test]
    fn handover_latches_once_at_the_sixty_four_sample_ninety_percent_threshold() {
        let mut supervisor = Metacognition::new(4.0, 0.25, 4);
        for _ in 0..58 {
            assert_eq!(supervisor.observe_handover_prediction(true, true), None);
        }
        for index in 0..6 {
            let transition = supervisor.observe_handover_prediction(false, true);
            if index < 5 {
                assert_eq!(transition, None);
            } else {
                assert_eq!(
                    transition,
                    Some((HANDOVER_WINDOW, HANDOVER_REQUIRED_CORRECT))
                );
            }
        }
        assert!(supervisor.handover_latched());
        assert_eq!(supervisor.observe_handover_prediction(false, false), None);

        let mut restored = Metacognition::new(4.0, 0.25, 4);
        restored.restore_handover([true; HANDOVER_WINDOW], true);
        assert!(restored.handover_latched());
    }

    #[test]
    fn halt_conditions_are_structured_and_sticky() {
        let mut supervisor = Metacognition::new(4.0, 0.25, 4);
        supervisor.check_clamp_burst(3).unwrap();
        let error = supervisor.check_clamp_burst(5).unwrap_err();
        assert_eq!(error.code(), "agent.halt.clamp_burst");
        assert!(matches!(
            supervisor.halted(),
            Some(HaltReason::ClampBurst {
                events: 5,
                threshold: 4
            })
        ));
        // Sticky: later work refuses.
        assert!(supervisor.ensure_running().is_err());
        assert!(supervisor.plan_reinforcement(0, 1).is_err());

        let mut supervisor = Metacognition::new(4.0, 0.25, 4);
        let error = supervisor
            .check_finite(&[("valence", f64::NAN)])
            .unwrap_err();
        assert_eq!(error.code(), "agent.halt.non_finite");
        assert_eq!(
            supervisor.halted(),
            Some(&HaltReason::NonFinite {
                quantity: "valence"
            })
        );

        let mut supervisor = Metacognition::new(4.0, 0.25, 4);
        supervisor.halt_corruption("episodes", "bad magic");
        assert_eq!(
            supervisor.halted().map(HaltReason::code),
            Some("agent.halt.corruption")
        );
    }
}
