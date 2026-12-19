//! `UnifiedAgent` — the shipped subsystems composed into one model (design §1).
//!
//! # Ownership (design §1 R1–R3), expressed in the type
//!
//! * **R1** — the agent never stores an `Engine`. `Engine::new` borrows
//!   `&mut model`, so storing one would alias the model. The model is a field;
//!   engines are created inside one operation and dropped before returning.
//! * **R2** — the agent never stores a `Learner` either. A learner borrows
//!   `&mut model` the same way. The authoritative Dirichlet evidence is **data**
//!   ([`LearningEvidence`]) that the agent owns; each learner is created, seeded
//!   with that evidence, used, and dropped, and the evidence is exported back.
//! * **R3** — affect state is data too: `γ̄`/`γ̂` (and, on the v2 path, the whole
//!   `EMST` tuple) live in the agent; the coupling function is run and dropped.
//!
//! ```text
//! UnifiedAgent
//!   ├─ model: SparseGenerativeModel        (owned; the one mutable model)
//!   ├─ evidence: LearningEvidence          (R2: data, not a learner)
//!   ├─ memory: LessonMemory                (durable lessons, journal, epoch)
//!   ├─ layers: MemoryLayers                (the other layer kinds, on demand)
//!   ├─ affect: AffectState                 (R3: γ̄/γ̂, not a coupling borrow)
//!   ├─ text: TextChannel                   (§4 passive channel)
//!   ├─ metacognition: Metacognition        (§7 envelopes, §8 permissions)
//!   └─ config: UnifiedConfig               (§2, restated in every checkpoint)
//! ```

use std::path::{Path, PathBuf};

use active_inference::engine::{Engine, EngineSnapshot, EngineStep};
use active_inference::learn::{Learner, LearningConfig};
use active_inference::model::{
    GenerativeModel, HabitFactor, LikelihoodFactor, PreferenceFactor, SparseGenerativeModel,
    TransitionFactor,
};
use active_inference::perceive;
use active_inference::{EngineConfig, InitialStateFactor};

use crate::interconnect::{Interconnect, InterconnectEvent, InterconnectFrame};
use crate::memory::{
    Actor, EmotionSnapshot, Episode, EpisodeOp, EpisodeSnapshot, FLAG_NO_TEACHER, FLAG_PROBE,
    Journal, JournalEntry, LayerDigest, LearningEvidence, LessonMemory, MemoryLayers, OpMarkerKind,
    RecallKind, TombstoneReason,
};
use crate::meta_cognition::teacher::{TeacherRecord, Timestamp};

use super::checkpoint::{
    MODEL_SYMBOLS_FILE, OpenReport, UnifiedCheckpoint, validate_checkpoint_manifest,
    write_checkpoint_manifest,
};
use super::config::UnifiedConfig;
use super::error::{AgentError, AgentResult};
use super::metacognition::{Metacognition, OpEnvelope, ProbeBlock, ProbeGate, TOOL_NAMES};
use super::passive::{PASSIVE_STAGE, PassiveState, Percept, TextChannel, passive_episode};

/// The two digits of the lesson: stage 0 (vowel) and stage 1 (word).
pub const LESSON_STAGES: [u8; 2] = [0, 1];

/// The lesson's environment seed (the `SoulModel` default stream).
pub const LESSON_ENV_SEED: u64 = 0x5EED_2026;

/// The affect loop's data, owned by the agent (design §1 R3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffectState {
    /// Discrete expected (valence) precision `γ̄`.
    pub expected: f64,
    /// Discrete inferred precision `γ̂`.
    pub inferred: f64,
    /// The continuous engine state `(t, u, m, P, ℓ)`.
    pub continuous: active_inference::continuous::EngineState,
    /// Whether the coupling has run at least once (the continuous tuple is then
    /// meaningful rather than the initial condition).
    pub coupled: bool,
}

impl AffectState {
    /// The initial condition of the loop (design §2: `initial_precision`).
    pub fn new(initial_precision: f64) -> Self {
        Self {
            expected: initial_precision,
            inferred: initial_precision,
            continuous: initial_continuous(),
            coupled: false,
        }
    }

    /// The `EMST` v2 image of this state, under the agent's own config.
    pub fn snapshot(
        &self,
        eta: f64,
        coupling: active_inference::CouplingConfig,
    ) -> EmotionSnapshot {
        EmotionSnapshot::with_config(
            self.continuous,
            self.expected,
            self.inferred,
            eta,
            coupling,
            active_inference::default_affective_params(),
        )
    }

    /// Adopts an `EMST` state (checkpoint resume, §6).
    pub fn adopt(&mut self, snapshot: &EmotionSnapshot) {
        self.expected = snapshot.expected_precision;
        self.inferred = snapshot.inferred_precision;
        self.continuous = snapshot.engine;
        self.coupled = true;
    }
}

/// The continuous engine's initial state: zero means, unit covariance, no
/// evidence yet.
fn initial_continuous() -> active_inference::continuous::EngineState {
    active_inference::continuous::EngineState {
        t: 0.0,
        u: [0.0, 0.0],
        m: [0.0, 0.0],
        p: [[1.0, 0.0], [0.0, 1.0]],
        log_likelihood: 0.0,
    }
}

/// One bounded tool-requested lesson step, matching the frozen `run_lesson`
/// schema's input fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LessonToolStep {
    /// Lesson stage.
    pub stage: u8,
    /// Opaque context identifier supplied by the caller.
    pub context: u32,
    /// Observation emitted by the channel/world.
    pub observation: u16,
    /// World outcome, kept independent from the teacher signal.
    pub world_outcome: u16,
    /// Teacher judgement attached to this step.
    pub teacher_signal: i16,
}

/// Explicit host-supplied reliability metadata for the C7 interface.
#[derive(Clone, Debug, PartialEq)]
pub struct TeacherReliabilityConfig {
    pub error_rate: f64,
    pub sample_count: u64,
    pub provenance: String,
    pub supplies_confidence: bool,
    pub default_tau_opt_in: bool,
}

impl TeacherReliabilityConfig {
    fn validate(&self) -> AgentResult<()> {
        if self.provenance.trim().is_empty() || self.provenance.len() > 128 {
            return Err(AgentError::Model(
                "C7 provenance must be 1..=128 nonblank bytes".into(),
            ));
        }
        let record = TeacherRecord {
            z: true,
            e: self.error_rate,
            n: self.sample_count,
            timing: Timestamp::new(0),
            supplies_confidence: self.supplies_confidence,
        };
        record
            .validate_with_opt_in(self.default_tau_opt_in)
            .and_then(|()| record.half_width(0.05).map(|_| ()))
            .map_err(|error| {
                AgentError::Model(format!("invalid C7 reliability configuration: {error:?}"))
            })
    }
}

/// One step of a lesson, as the caller sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Stage the step ran in.
    pub stage: u8,
    /// Trial number (taken from the durable cursor, §3.4).
    pub trial: u32,
    /// Step within the trial.
    pub step: u32,
    /// The instant of the step.
    pub at_ns: u64,
    /// The observation the environment emitted.
    pub observation: u16,
    /// The action the agent took.
    pub action: u16,
    /// The world outcome the environment produced.
    pub world_outcome: u16,
    /// Whether the step was rewarded (the world's own verdict).
    pub rewarded: bool,
    /// The teacher's judgement, when a teacher signalled.
    pub teacher: Option<i16>,
    /// The teacher's habit delta actually applied.
    pub reinforcement: Option<f64>,
    /// Affect after the loop: `γ̄`.
    pub expected_precision: f64,
    /// Affect after the loop: `γ̂`.
    pub inferred_precision: f64,
    /// Valence.
    pub valence: f64,
    /// Charge (arousal).
    pub charge: f64,
    /// Accumulated observation log evidence.
    pub log_evidence: f64,
    /// The episode key of the step.
    pub episode_key: Vec<u8>,
}

/// A lesson step *before* the teacher judges it (§5.4 step 1).
#[derive(Clone, Debug, PartialEq)]
pub struct PendingStep {
    /// The step, with `teacher`/`reinforcement` empty.
    pub step: StepReport,
    /// The first-action marginal at planning time.
    pub action_distribution: Vec<f64>,
    /// The candidate policies' expected free energy (the §4 affect input).
    pub g_values: Vec<f64>,
    /// `γ̄` used for this step's selection.
    pub expected_precision: f64,
    /// `γ̂` read back for the next step.
    pub inferred_precision: f64,
    /// The filtered belief's most probable state.
    pub belief_mode: u16,
    /// The number of candidates the beam retained.
    pub candidates: usize,
}

/// Private payload retained until the external judgement for this active step
/// has been collected and the same C1–C9 epoch can consume it.
struct PreparedLessonStep {
    pending: PendingStep,
    engine_step: EngineStep,
    previous_precision: f64,
    evidence_mass: f64,
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum ProposalGateFault {
    Ai,
    Emotion,
    C9Stop,
    C9Continue,
}

/// Per-trial telemetry: the trial's first-step planning marginal against its
/// realised action tally.
///
/// This is **not** the §5.3 gate. It needs no probe episode, so it can never
/// answer §5.3's question ("does the taught action's probability rise with the
/// teacher off?"); it only reports how one trial's realised actions compared
/// with the distribution the planner proposed at the trial's first step.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialTelemetry {
    /// The stage.
    pub stage: u8,
    /// The durable trial number.
    pub trial: u32,
    /// The planning marginal at the trial's first step (`probe_baseline`'s
    /// historical reading, kept for accounting only).
    pub planning_marginal: Vec<f64>,
    /// The trial's realised action rates.
    pub realised: Vec<f64>,
    /// The truth value of `realised[i] > planning_marginal[i]` per action.
    pub forwards: Vec<bool>,
}

/// A whole lesson's outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct LessonOutcome {
    /// Stage the lesson ran in.
    pub stage: u8,
    /// The trials' steps, in order.
    pub steps: Vec<StepReport>,
    /// The real teacher-off probe blocks that bounded the teaching block
    /// (§5.3): the pre-teaching baseline first, the post-teaching probe last.
    pub probe_blocks: Vec<ProbeBlock>,
    /// The §5.3 gates over those blocks: exactly one per lesson — baseline
    /// probe → teaching block → post-teaching probe — naming the action the
    /// teaching block comforted. Empty for a lesson with nothing to gate.
    pub probes: Vec<ProbeGate>,
    /// Per-trial telemetry (honest name): the first-step planning marginal
    /// against the trial's realised action tally. This is **not** the §5.3
    /// gate — probes are (`probes` above) — it is only how far the planning
    /// distribution and the realised actions diverged inside a trial.
    pub trial_gate: Vec<TrialTelemetry>,
    /// The teacher judgements applied.
    pub reinforcements: usize,
    /// The episode keys written.
    pub episodes: Vec<Vec<u8>>,
    /// The envelopes emitted by this run.
    pub envelopes: Vec<OpEnvelope>,
}

/// The unified agent (design §1).
pub struct UnifiedAgent {
    config: UnifiedConfig,
    model: SparseGenerativeModel,
    evidence: Option<LearningEvidence>,
    memory: LessonMemory,
    layers: MemoryLayers,
    affect: AffectState,
    text: TextChannel,
    metacognition: Metacognition,
    /// Stateful C1–C9 bridge; restored by ordered journal replay.
    interconnect: Interconnect,
    /// Explicitly registered host reliability metadata; absent means C7 unavailable.
    teacher_reliability: Option<TeacherReliabilityConfig>,
    /// Bounded pre-label signed predictor and its one-way informational latch.
    predictor: super::readiness::SignedPredictor,
    /// Whether the previous C1–C9 proposal passed the combined action gate.
    action_gate_open: bool,
    /// Measured preview work of the most recent staged C1–C9 proposal.
    last_preview_work: PreviewWork,
    /// Measured preview work of the most recent committed C1–C9 step.
    last_commit_work: PreviewWork,
    /// Measured preview work of the most recent detached C7 arrival preview.
    last_c7_preview_work: PreviewWork,
    passive: PassiveState,
    passive_trial: u32,
    passive_step: u32,
    pending_snapshot: Option<EngineSnapshot>,
    /// Set when a *checkpoint's* snapshot is still to be applied at the first
    /// step (distinct from the per-step continuation snapshot).
    restore_pending: bool,
    env_rng: u64,
    next_trial: u32,
    opened_from: Option<PathBuf>,
    report: OpenReport,
    #[cfg(test)]
    proposal_gate_fault: Option<ProposalGateFault>,
    #[cfg(test)]
    proposal_gate_fault_after: usize,
    #[cfg(test)]
    checkpoint_fault: Option<CheckpointFault>,
    #[cfg(test)]
    intent_fault: Option<IntentFault>,
}

impl std::fmt::Debug for UnifiedAgent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedAgent")
            .field("config_digest", &self.config.digest())
            .field("n_states", &self.model.n_states())
            .field("next_trial", &self.next_trial)
            .field("opened_from", &self.opened_from)
            .field("open_report", &self.report)
            .finish_non_exhaustive()
    }
}

impl UnifiedAgent {
    // ================================================================ construction

    /// A fresh, volatile agent with the canonical configuration (§2).
    pub fn new() -> AgentResult<Self> {
        Self::with_config(UnifiedConfig::default())
    }

    /// A fresh, volatile agent with an explicit configuration.
    pub fn with_config(config: UnifiedConfig) -> AgentResult<Self> {
        validate_config(&config)?;
        // A volatile notebook still honours the config's caps: `stage_cap` is an
        // agent property (§2), not something only the persistent open path knows.
        let memory = LessonMemory::open_volatile()?.with_stage_cap(config.stage_cap);
        Self::assemble(
            config,
            lesson_model()?,
            None,
            memory,
            MemoryLayers::volatile()?,
            OpenReport::fresh(0),
            None,
            None,
        )
    }

    /// A **volatile** passive-text agent: the `passive_text_model` with one
    /// action, `capacity` symbols, and the canonical config (§4).
    pub fn passive(capacity: usize, noise: f64) -> AgentResult<Self> {
        let config = UnifiedConfig::passive(capacity, noise);
        validate_config(&config)?;
        let model = active_inference::model::passive_text_model(capacity, noise)?;
        Self::assemble(
            config,
            model,
            None,
            LessonMemory::open_volatile()?,
            MemoryLayers::volatile()?,
            OpenReport::fresh(0),
            None,
            None,
        )
    }

    /// A persistent agent rooted at `dir`: memory stores, layer files, symbols.
    ///
    /// This opens the stores; it does **not** apply a checkpoint (there may not
    /// be one). Use [`Self::resume`] for an exact whole-mind restore; the open
    /// report says `session_only` so the difference is never implicit.
    pub fn open(dir: &Path, config: UnifiedConfig) -> AgentResult<Self> {
        validate_config(&config)?;
        let memory = LessonMemory::open_persistent_with(dir, config.memory_options())?;
        let mut report = OpenReport::fresh(memory.current_epoch());
        report.exact = false;
        report.session_only = true;
        report.next_trial = memory.peek_trial();
        report.notes.push(
            "opened the stores at this root without applying a checkpoint; use resume() for an \
             exact whole-mind restore"
                .to_owned(),
        );
        let layers = MemoryLayers::open(&dir.join("layers"))?;
        let text = TextChannel::load(&dir.join(MODEL_SYMBOLS_FILE), config.text_alphabet_capacity)?;
        let mut agent = Self::assemble(
            config,
            lesson_model()?,
            None,
            memory,
            layers,
            report,
            None,
            None,
        )?;
        if let Some(text) = text {
            agent.text = text;
            agent.report.symbols_loaded = true;
        }
        agent.opened_from = Some(dir.to_path_buf());
        agent.sync_trial_cursor();
        Ok(agent)
    }

    /// Resumes a whole mind from a checkpoint directory (§6.3 order).
    ///
    /// Normative order: parse `AIWM` → `ALPH1` → `EMST` → `ESNP` → open memory →
    /// cross-validate (`eta` equality, belief dimension vs `n_states`, config
    /// equality) → construct the agent. The engine snapshot is applied lazily at
    /// the first step, because engines are per-run (§1 R1).
    pub fn resume(
        dir: &Path,
        config: UnifiedConfig,
        allow_config_change: bool,
    ) -> AgentResult<Self> {
        validate_config(&config)?;
        // 1–4: parse and validate every artifact before anything is built.
        let checkpoint = UnifiedCheckpoint::read(dir)?;
        let manifest_valid = validate_checkpoint_manifest(dir)?;
        let mut notes = Vec::new();
        if !manifest_valid {
            notes.push(
                "checkpoint has no valid whole-directory commit manifest; restore is non-exact"
                    .to_owned(),
            );
        }
        let mut config_override = false;
        if checkpoint.config_digest != 0 && checkpoint.config_digest != config.digest() {
            if !allow_config_change {
                return Err(AgentError::ConfigMismatch {
                    recorded: checkpoint.config_digest,
                    opening: config.digest(),
                });
            }
            config_override = true;
            notes.push(format!(
                "configuration overridden by the caller: checkpoint {:016x}, opening {:016x}",
                checkpoint.config_digest,
                config.digest()
            ));
        }
        // 5: the stores (manifest verify-before-sync happens inside).
        let memory = UnifiedCheckpoint::open_memory(dir, config.memory_options())?;
        let recovered = memory.journal_recovered();
        // Cross-validate before constructing the agent (§6.3 step 4–5).
        let model = SparseGenerativeModel::from_bytes(&checkpoint.factors)?;
        let n_states = model.n_states();
        // The resume must reconstruct the *same shape* the model has: a
        // checkpoint of a passive-text model cannot be resumed under a lesson
        // configuration and vice versa, because the factor dimensions are fixed.
        // A passive-text checkpoint's alphabet must still fit the opening
        // configuration: a symbol id is a state index, so a smaller alphabet would
        // silently truncate the model the checkpoint describes (§4.2's hard bound).
        if model.n_actions() == 1 && config.text_alphabet_capacity < model.n_observations() {
            return Err(AgentError::RestoreMismatch {
                detail: format!(
                    "model holds {} symbols but the configuration's alphabet is {} (the alphabet is never resized)",
                    model.n_observations(),
                    config.text_alphabet_capacity
                ),
            });
        }
        let mut engine_snapshot = None;
        if let Some(episode) = &checkpoint.snapshot {
            let emotion =
                checkpoint
                    .emotion
                    .as_ref()
                    .ok_or_else(|| AgentError::RestoreMismatch {
                        detail:
                            "an episode snapshot without an emotion state is not a v2 checkpoint"
                                .to_owned(),
                    })?;
            engine_snapshot = Some(episode.restore(emotion, n_states)?);
        }
        if let Some(emotion) = &checkpoint.emotion {
            if !emotion.exact {
                notes.push(
                    "emotion state was an EMST v1 file: its config, params and eta were defaulted"
                        .to_owned(),
                );
            }
            if emotion.eta.to_bits() != config.eta.to_bits() {
                return Err(AgentError::RestoreMismatch {
                    detail: format!(
                        "checkpoint eta {} differs from the opening configuration's {}",
                        emotion.eta, config.eta
                    ),
                });
            }
        }
        let evidence = match &checkpoint.evidence {
            Some(bytes) => Some(crate::memory::decode_evidence(bytes)?),
            None => None,
        };
        let text = TextChannel::load(&dir.join(MODEL_SYMBOLS_FILE), config.text_alphabet_capacity)?;
        if text.is_none() {
            notes.push(
                "no symbols.sym beside the checkpoint: the discovered alphabet starts empty"
                    .to_owned(),
            );
        }
        let layers = MemoryLayers::open(&dir.join("layers"))?;
        // Manifest validation happened before opening/synchronizing the stores;
        // do not re-scan it here after `open_memory` may have replayed journal state.
        let exact = checkpoint.snapshot.is_some()
            && checkpoint
                .emotion
                .as_ref()
                .is_some_and(|emotion| emotion.exact)
            && checkpoint.config_digest == config.digest()
            && manifest_valid;
        let mut report = OpenReport {
            exact,
            legacy_emotion: checkpoint
                .emotion
                .as_ref()
                .is_some_and(|emotion| !emotion.exact),
            symbols_loaded: text.is_some(),
            session_only: false,
            clamp_events: 0,
            config_override,
            epoch: memory.current_epoch(),
            next_trial: memory.peek_trial(),
            notes,
        };
        if recovered {
            report
                .notes
                .push("the journal recovered a torn tail on open (bytes dropped)".to_owned());
        }
        let mut agent = Self::assemble(
            config,
            model,
            evidence,
            memory,
            layers,
            report,
            checkpoint.emotion,
            checkpoint.snapshot.clone(),
        )?;
        if let Some(text) = text {
            agent.text = text;
        }
        agent.restore_pending = engine_snapshot.is_some() && !agent.text_enabled();
        agent.pending_snapshot = engine_snapshot;
        agent.env_rng = checkpoint
            .snapshot
            .as_ref()
            .map_or(LESSON_ENV_SEED, |snapshot| snapshot.env_rng);
        if config_override {
            let override_at = agent.memory.now_ns();
            Metacognition::journal_marker(
                agent.memory.journal_mut(),
                OpMarkerKind::ConfigChange,
                Actor::Metacognition,
                override_at,
                None,
                format!(
                    "resume accepted config {:016x} over checkpoint {:016x}",
                    config.digest(),
                    checkpoint.config_digest
                ),
            )?;
            agent.memory.commit()?;
        }
        agent.opened_from = Some(dir.to_path_buf());
        agent.sync_trial_cursor();
        Ok(agent)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        config: UnifiedConfig,
        model: SparseGenerativeModel,
        evidence: Option<LearningEvidence>,
        memory: LessonMemory,
        layers: MemoryLayers,
        mut report: OpenReport,
        affect: Option<EmotionSnapshot>,
        snapshot: Option<EpisodeSnapshot>,
    ) -> AgentResult<Self> {
        let mut state = AffectState::new(config.initial_precision);
        if let Some(snapshot) = affect.as_ref() {
            state.adopt(snapshot);
        }
        let prior = model.initial();
        let next_trial = report.next_trial.min(u64::from(u32::MAX)) as u32;
        // Continue the passive channel exactly where the notebook left it: the
        // previous symbol is the newest stage-2 observation, the step index is
        // the number of passive records already written, and the held belief is
        // the checkpoint's (`ESNP`) when one was supplied. Nothing here is
        // fabricated: every value comes from a stored record.
        let passive_trial = memory.max_trial_in(PASSIVE_STAGE).unwrap_or(0);
        let passive_records = memory.recall_recent(PASSIVE_STAGE, usize::MAX)?;
        let passive_step = u32::try_from(passive_records.len()).unwrap_or(u32::MAX);
        let previous = passive_records
            .first()
            .and_then(|episode| last_symbol(&episode.observation));
        let mut passive = PassiveState::new(prior);
        passive.previous = previous;
        passive.observations = u64::from(passive_step);
        if let Some(snapshot) = snapshot.as_ref()
            && snapshot.belief.dimension() == model.n_states()
        {
            passive.belief = snapshot.belief.clone();
        }
        let mut interconnect_events = Vec::new();
        let mut teacher_reliability = None;
        let mut predictor = super::readiness::SignedPredictor::default();
        let mut saw_readiness_state = false;
        let mut c7_event_ids = std::collections::BTreeSet::new();
        let mut restored_gate = None;
        let mut restored_runtime_state = None;
        let mut pending_teacher_events = std::collections::BTreeMap::new();
        let mut pending_placements = std::collections::BTreeMap::new();
        for entry in memory.journal_entries() {
            if let JournalEntry::OpMarker {
                summary, caused_by, ..
            } = entry
            {
                if summary == "action-gate:v1:open" {
                    restored_gate = Some(true);
                } else if summary.starts_with("action-gate:v1:closed:") {
                    restored_gate = Some(false);
                } else if summary.starts_with("action-gate:") {
                    return Err(AgentError::RestoreMismatch {
                        detail: "unknown action-gate journal version or state".to_owned(),
                    });
                } else if let Some(rest) = summary.strip_prefix("runtime-state:v1:") {
                    let mut fields = rest.split(':');
                    let next_op_id = fields.next().and_then(|value| value.parse::<u64>().ok());
                    let clamp_events = fields.next().and_then(|value| value.parse::<u64>().ok());
                    let halted = fields.next().and_then(|value| match value {
                        "0" => Some(false),
                        "1" => Some(true),
                        _ => None,
                    });
                    if fields.next().is_some() {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed runtime-state checkpoint marker".to_owned(),
                        });
                    }
                    let (Some(next_op_id), Some(clamp_events), Some(halted)) =
                        (next_op_id, clamp_events, halted)
                    else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed runtime-state checkpoint marker".to_owned(),
                        });
                    };
                    restored_runtime_state = Some((next_op_id, clamp_events, halted));
                } else if let Some(rest) = summary.strip_prefix("teacher-event:v1:intent:") {
                    let mut fields = rest.split(':');
                    let id = fields.next().unwrap_or_default();
                    let comfort = fields.next().and_then(|value| value.parse::<i16>().ok());
                    let Some(episode_key) = caused_by.as_ref() else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "teacher intent lacks episode identity".into(),
                        });
                    };
                    if id.len() != 16
                        || u64::from_str_radix(id, 16).is_err()
                        || fields.next().is_some()
                        || comfort.is_none_or(|value| !(-1..=1).contains(&value))
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed teacher event intent".into(),
                        });
                    }
                    if pending_teacher_events
                        .insert(id.to_owned(), (episode_key.clone(), comfort.unwrap()))
                        .is_some()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "duplicate teacher event intent id in journal".to_owned(),
                        });
                    }
                } else if let Some(rest) = summary.strip_prefix("teacher-event:v1:committed:") {
                    let mut fields = rest.split(':');
                    let id = fields.next().unwrap_or_default();
                    let comfort = fields.next().and_then(|value| value.parse::<i16>().ok());
                    let delta = fields
                        .next()
                        .and_then(|value| u64::from_str_radix(value, 16).ok());
                    if id.len() != 16
                        || u64::from_str_radix(id, 16).is_err()
                        || comfort.is_none()
                        || delta.is_none()
                        || fields.next().is_some()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed teacher event completion".to_owned(),
                        });
                    }
                    let Some((intent_key, intent_comfort)) = pending_teacher_events.remove(id)
                    else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "teacher event completion has no matching intent".to_owned(),
                        });
                    };
                    if caused_by.as_ref() != Some(&intent_key) || comfort != Some(intent_comfort) {
                        return Err(AgentError::RestoreMismatch {
                            detail: "teacher event completion identity conflicts with its intent"
                                .to_owned(),
                        });
                    }
                } else if summary.starts_with("teacher-event:")
                    || summary.starts_with("signal_teacher ")
                {
                    return Err(AgentError::RestoreMismatch {
                        detail: "legacy or unknown teacher event lacks replay-safe identity; explicit migration is required".to_owned(),
                    });
                } else if let Some(rest) = summary.strip_prefix("placement-intent:v1:") {
                    let Some((transaction_id, detail)) = rest.split_once(':') else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed placement intent".to_owned(),
                        });
                    };
                    let Some(digest) = detail.split("digest=").nth(1) else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed placement intent".to_owned(),
                        });
                    };
                    let digest = digest.split(':').next().unwrap_or_default();
                    if transaction_id.len() != 16
                        || u64::from_str_radix(transaction_id, 16).is_err()
                        || digest.len() != 16
                        || u64::from_str_radix(digest, 16).is_err()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed placement intent identity or digest".to_owned(),
                        });
                    }
                    if pending_placements
                        .insert(transaction_id.to_owned(), digest.to_owned())
                        .is_some()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "duplicate placement transaction id in journal".to_owned(),
                        });
                    }
                } else if let Some(rest) = summary.strip_prefix("placement-committed:v1:") {
                    let Some((transaction_id, digest)) = rest.split_once(':') else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed placement completion".to_owned(),
                        });
                    };
                    if transaction_id.len() != 16
                        || u64::from_str_radix(transaction_id, 16).is_err()
                        || digest.len() != 16
                        || u64::from_str_radix(digest, 16).is_err()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed placement completion identity or digest".to_owned(),
                        });
                    }
                    if pending_placements.remove(transaction_id).as_deref() != Some(digest) {
                        return Err(AgentError::RestoreMismatch {
                            detail: "placement completion has no matching intent or digest"
                                .to_owned(),
                        });
                    }
                } else if summary.starts_with("placement-") {
                    return Err(AgentError::RestoreMismatch {
                        detail: "unknown placement journal version".to_owned(),
                    });
                } else if let Some(rest) = summary.strip_prefix("teacher-c7-config:v2:") {
                    teacher_reliability = Some(decode_c7_config(rest)?);
                } else if let Some(rest) = summary.strip_prefix("c7-context:v1:") {
                    let mut fields = rest.split(':');
                    let key = decode_hex(fields.next().unwrap_or_default())?;
                    let margin = parse_bits(fields.next().unwrap_or_default())?;
                    if fields.next().is_some()
                        || caused_by.as_deref() != Some(key.as_slice())
                        || !margin.is_finite()
                        || margin < 0.0
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed or misattributed pre-label C7 context".into(),
                        });
                    }
                } else if let Some(rest) = summary.strip_prefix("readiness-prediction:v2:") {
                    let key = caused_by
                        .clone()
                        .ok_or_else(|| AgentError::RestoreMismatch {
                            detail: "readiness prediction lacks episode identity".into(),
                        })?;
                    let record = decode_prediction_marker(rest)?;
                    if !predictor.restore_prediction(key, record) {
                        return Err(AgentError::RestoreMismatch {
                            detail: "duplicate pending prediction key".into(),
                        });
                    }
                    saw_readiness_state = true;
                } else if let Some(rest) = summary.strip_prefix("readiness-label:v1:") {
                    let mut fields = rest.split(':');
                    let event_id = parse_hex_u64(fields.next().unwrap_or_default())?;
                    let key = decode_hex(fields.next().unwrap_or_default())?;
                    let positive = parse_bool_digit(fields.next().unwrap_or_default())?;
                    if fields.next().is_some()
                        || caused_by.as_deref() != Some(key.as_slice())
                        || predictor.score_label(event_id, &key, positive).is_none()
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "orphan, duplicate, or malformed readiness label".into(),
                        });
                    }
                    saw_readiness_state = true;
                } else if summary == "readiness-state:v1:initialized" {
                    saw_readiness_state = true;
                } else if summary == "readiness-latched:v1" {
                    predictor.set_latched();
                    saw_readiness_state = true;
                } else if summary.starts_with("readiness-unavailable:v1:") {
                    validate_event_diagnostic(
                        summary,
                        "readiness-unavailable:v1:",
                        "no-prelabel-prediction",
                    )?;
                    saw_readiness_state = true;
                } else if summary.starts_with("readiness-excluded:v1:") {
                    validate_event_diagnostic(summary, "readiness-excluded:v1:", "neutral")?;
                    saw_readiness_state = true;
                } else if let Some(rest) = summary.strip_prefix("teacher-c7-arrival:v2:") {
                    let (event_id, positive, c6_margin, epoch) = decode_c7_arrival(rest)?;
                    let Some(episode_key) = caused_by.clone() else {
                        return Err(AgentError::RestoreMismatch {
                            detail: "C7 arrival lacks episode identity".into(),
                        });
                    };
                    let config = teacher_reliability.as_ref().ok_or_else(|| {
                        AgentError::RestoreMismatch {
                            detail: "C7 arrival has no preceding host reliability config".into(),
                        }
                    })?;
                    let record = TeacherRecord {
                        z: positive,
                        e: config.error_rate,
                        n: config.sample_count,
                        timing: Timestamp::new(epoch),
                        supplies_confidence: config.supplies_confidence,
                    };
                    let default_tau_opt_in = config.default_tau_opt_in;
                    let provenance = config.provenance.clone();
                    if pending_teacher_events.get(&format!("{event_id:016x}"))
                        != Some(&(episode_key.clone(), if record.z { 1 } else { -1 }))
                        || !c7_event_ids.insert(event_id)
                        || teacher_reliability.as_ref().is_none_or(|config| {
                            config.provenance != provenance
                                || config.error_rate.to_bits() != record.e.to_bits()
                                || config.sample_count != record.n
                                || config.supplies_confidence != record.supplies_confidence
                                || config.default_tau_opt_in != default_tau_opt_in
                        })
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "C7 arrival does not match its configured teacher intent"
                                .into(),
                        });
                    }
                    interconnect_events.push(InterconnectEvent::TeacherLabel {
                        record,
                        c6_margin,
                        default_tau_opt_in,
                    });
                } else if summary.starts_with("teacher-c7-unavailable:v1:") {
                    let reason = summary.split(':').nth(3).unwrap_or_default();
                    if reason != "host-reliability-unconfigured"
                        && reason != "missing-prelabel-c6-context"
                    {
                        return Err(AgentError::RestoreMismatch {
                            detail: "malformed C7-unavailable diagnostic".into(),
                        });
                    }
                    validate_event_diagnostic(summary, "teacher-c7-unavailable:v1:", reason)?;
                } else if summary.starts_with("teacher-c7-excluded:v1:") {
                    validate_event_diagnostic(summary, "teacher-c7-excluded:v1:", "neutral")?;
                } else if summary.starts_with("c1-input:") {
                    let frame = InterconnectFrame::decode(summary).map_err(|error| {
                        AgentError::RestoreMismatch {
                            detail: format!("invalid C1–C9 journal frame: {error:?}"),
                        }
                    })?;
                    if frame.teacher_record().is_some() {
                        return Err(AgentError::RestoreMismatch {
                            detail: "legacy C1 frame embeds a teacher record without event identity; explicit migration is required".to_owned(),
                        });
                    }
                    interconnect_events.push(InterconnectEvent::Frame(frame));
                } else if summary.starts_with("teacher-c7-")
                    || summary.starts_with("c7-context:")
                    || summary.starts_with("readiness-")
                {
                    return Err(AgentError::RestoreMismatch {
                        detail: "unknown or malformed C7/readiness journal marker".into(),
                    });
                }
            }
        }
        if !pending_teacher_events.is_empty() {
            return Err(AgentError::RestoreMismatch {
                detail: "checkpoint contains an uncommitted teacher event; refusing partial state"
                    .to_owned(),
            });
        }
        if !pending_placements.is_empty() {
            return Err(AgentError::RestoreMismatch {
                detail: "checkpoint contains an uncommitted placement; refusing partial state"
                    .to_owned(),
            });
        }
        let runtime_state = if report.session_only {
            None
        } else {
            restored_runtime_state
        };
        if !report.session_only && runtime_state.is_none() {
            report.exact = false;
            report.notes.push(
                "checkpoint lacks the versioned supervisor counter/clamp state; restore is non-exact"
                    .to_owned(),
            );
        }
        if runtime_state.is_some_and(|(_, _, halted)| halted) {
            return Err(AgentError::RestoreMismatch {
                detail: "checkpoint records a supervisor halt; explicit halt recovery is required"
                    .to_owned(),
            });
        }
        let mut metacognition = Metacognition::new(
            config.habit_clamp,
            config.reinforcement_delta,
            config.clamp_burst_threshold,
        );
        for (action, value) in model.factor_e().action_logits().iter().copied().enumerate() {
            if let Ok(action) = u16::try_from(action) {
                metacognition.restore_habit(action, value);
            }
        }
        if let Some((next_op_id, clamp_events, _)) = runtime_state {
            metacognition.restore_next_op_id(next_op_id);
            report.clamp_events = clamp_events;
        }
        if predictor.is_latched() {
            metacognition.latch_handover_readiness();
        }
        let action_gate_open = if report.session_only {
            true
        } else if let Some(open) = restored_gate {
            open
        } else {
            report.exact = false;
            report.notes.push(
                "checkpoint predates versioned action-gate journal state; restored closed (use the explicit host recovery operation after review)"
                    .to_owned(),
            );
            false
        };
        for event in &interconnect_events {
            match event {
                InterconnectEvent::Frame(frame) => {
                    metacognition.note_engine_step();
                    if let Some(record) = frame.teacher_record() {
                        metacognition.note_teacher_record(record);
                    }
                }
                InterconnectEvent::TeacherLabel { record, .. } => {
                    metacognition.note_teacher_record(*record)
                }
            }
        }
        if !report.session_only && !saw_readiness_state {
            report.exact = false;
            report.notes.push("checkpoint predates pre-label predictor state; readiness restored unlatched and non-exact".to_owned());
        }
        let interconnect = Interconnect::restore_events(interconnect_events.iter().copied())
            .map_err(|error| AgentError::RestoreMismatch {
                detail: format!("could not replay C1–C9 journal state: {error:?}"),
            })?;
        Ok(Self {
            config,
            model,
            evidence,
            memory,
            layers,
            affect: state,
            text: TextChannel::new(config.text_alphabet_capacity),
            metacognition,
            interconnect,
            teacher_reliability,
            predictor,
            action_gate_open,
            last_preview_work: PreviewWork::default(),
            last_commit_work: PreviewWork::default(),
            last_c7_preview_work: PreviewWork::default(),
            passive,
            passive_trial,
            passive_step,
            pending_snapshot: None,
            restore_pending: false,
            env_rng: LESSON_ENV_SEED,
            next_trial,
            opened_from: None,
            report,
            #[cfg(test)]
            proposal_gate_fault: None,
            #[cfg(test)]
            proposal_gate_fault_after: 0,
            #[cfg(test)]
            checkpoint_fault: None,
            #[cfg(test)]
            intent_fault: None,
        })
    }

    fn sync_trial_cursor(&mut self) {
        self.next_trial = self
            .memory
            .peek_trial()
            .min(u64::from(u32::MAX))
            .try_into()
            .unwrap_or(u32::MAX);
    }

    // ================================================================ accessors

    /// The canonical configuration (§2).
    pub const fn config(&self) -> &UnifiedConfig {
        &self.config
    }

    /// The model's state count `n`.
    pub fn n_states(&self) -> usize {
        self.model.n_states()
    }

    /// The model's action count `u`.
    pub fn n_actions(&self) -> usize {
        self.model.n_actions()
    }

    /// The model's observation count.
    pub fn n_observations(&self) -> usize {
        self.model.n_observations()
    }

    /// The model (read-only).
    pub const fn model(&self) -> &SparseGenerativeModel {
        &self.model
    }

    /// The model's `AIWM` image.
    pub fn model_weights(&self) -> Vec<u8> {
        self.model.to_bytes()
    }

    /// The durable lesson notebook.
    pub const fn memory(&self) -> &LessonMemory {
        &self.memory
    }

    /// The lesson notebook, mutably (journal and store administration).
    pub const fn memory_mut(&mut self) -> &mut LessonMemory {
        &mut self.memory
    }

    /// The layer kinds (the façade door, design §3 "available on demand").
    pub const fn layers(&self) -> &MemoryLayers {
        &self.layers
    }

    /// The layer kinds, mutably — how an on-demand caller uses them.
    pub const fn layers_mut(&mut self) -> &mut MemoryLayers {
        &mut self.layers
    }

    /// Typed host placement door. Every write routes through `MemoryLayers`;
    /// the frozen JSON teacher surface intentionally remains unchanged.
    pub fn place_teacher_knowledge(
        &mut self,
        actor: Actor,
        request: super::placement::TeacherPlacementRequest,
    ) -> AgentResult<()> {
        if !matches!(actor, Actor::Teacher | Actor::Metacognition) {
            return Err(AgentError::Permission {
                actor,
                tool: "host_teacher_placement".to_owned(),
                permission: "teacher_or_metacognition_host",
            });
        }
        self.require_action_gate("host_teacher_placement")?;
        let limit = super::placement::MAX_PLACEMENT_FIELD_BYTES;
        if request.key.is_empty()
            || request.key.len() > limit
            || request.value.len() > limit
            || (request.kind == super::placement::PlacementKind::Skill && !request.value.is_empty())
        {
            return Err(AgentError::Model(
                "placement key/value exceeds bounds or skill value must be empty".to_owned(),
            ));
        }
        let at_ns = self.memory.tick();
        let digest =
            crate::memory::fnv1a64(&[request.key.as_slice(), request.value.as_slice()].concat());
        let transaction_id = crate::memory::fnv1a64(format!("{at_ns}:{digest:016x}").as_bytes());
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            format!(
                "placement-intent:v1:{transaction_id:016x}:{:?}:key_bytes={}:value_bytes={}:digest={digest:016x}",
                request.kind,
                request.key.len(),
                request.value.len(),
            ),
        )?;
        self.memory.commit()?;
        #[cfg(test)]
        if self.intent_fault == Some(IntentFault::Placement) {
            return Err(std::io::Error::other("injected after placement intent").into());
        }
        super::placement::place(
            &mut self.layers,
            request.kind,
            &request.key,
            &request.value,
            at_ns,
        )?;
        self.layers.commit()?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            format!("placement-committed:v1:{transaction_id:016x}:{digest:016x}"),
        )?;
        self.memory.commit()?;
        Ok(())
    }

    /// Explicit host-only recovery for a closed action gate. This is not part of
    /// the frozen JSON tool catalog; the metacognition actor must authorize it
    /// and supply a nonempty, bounded review rationale.
    pub fn recover_action_gate(&mut self, actor: Actor, rationale: &str) -> AgentResult<()> {
        self.metacognition.authorize(actor, "replay")?;
        if rationale.trim().is_empty() || rationale.len() > 128 {
            return Err(AgentError::Model(
                "gate recovery rationale must be 1..=128 bytes".to_owned(),
            ));
        }
        if self.action_gate_open {
            return Ok(());
        }
        let at_ns = self.memory.tick();
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            format!("action-gate-recovery:v1:{rationale}"),
        )?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            "action-gate:v1:open",
        )?;
        self.memory.commit()?;
        self.action_gate_open = true;
        Ok(())
    }

    /// Read teacher placements through the same MemoryLayers door. Skills
    /// return the procedural strength's little-endian `f64` bits; temporary and
    /// current-task items return their stored value without consuming the item.
    pub fn recall_teacher_placement(
        &self,
        kind: super::placement::PlacementKind,
        key: &[u8],
    ) -> AgentResult<Option<Vec<u8>>> {
        Ok(super::placement::recall_explicit(&self.layers, kind, key)?)
    }

    /// The text channel.
    pub const fn text(&self) -> &TextChannel {
        &self.text
    }

    /// The text channel, mutably.
    pub const fn text_mut(&mut self) -> &mut TextChannel {
        &mut self.text
    }

    /// Register explicitly caller-supplied C7 reliability metadata from an embedding host.
    /// This API is not exposed in the frozen JSON tool catalog; provenance is
    /// recorded but is not independently verified by this agent.
    pub fn configure_teacher_reliability(
        &mut self,
        actor: Actor,
        config: TeacherReliabilityConfig,
    ) -> AgentResult<()> {
        if !matches!(actor, Actor::Teacher | Actor::Metacognition) {
            return Err(AgentError::Permission {
                actor,
                tool: "configure_teacher_reliability".into(),
                permission: "teacher_or_metacognition_host",
            });
        }
        config.validate()?;
        let marker = encode_c7_config_marker(&config);
        let at_ns = self.memory.tick();
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            marker,
        )?;
        self.memory.commit()?;
        self.teacher_reliability = Some(config);
        Ok(())
    }

    /// C7 availability is explicit; absence never fabricates reliability data.
    pub fn c7_admission_status(&self) -> &'static str {
        if self.teacher_reliability.is_some() {
            "configured: caller-supplied reliability"
        } else {
            "unavailable: host reliability not configured"
        }
    }

    /// Number of non-neutral C7 arrivals currently admitted.
    pub fn c7_sample_count(&self) -> u64 {
        self.interconnect.teacher_sample_count()
    }

    /// Counted preview work of the most recent staged C1–C9 proposal.
    pub fn last_preview_work(&self) -> PreviewWork {
        self.last_preview_work
    }

    /// Counted preview work of the most recent committed C1–C9 step.
    pub fn last_commit_work(&self) -> PreviewWork {
        self.last_commit_work
    }

    /// Counted preview work of the most recent detached C7 arrival preview.
    pub fn last_c7_preview_work(&self) -> PreviewWork {
        self.last_c7_preview_work
    }

    pub fn last_c7_arrival_epoch(&self) -> Option<u64> {
        self.metacognition
            .last_teacher_record()
            .map(|record| record.timing.epoch())
    }

    /// Current readiness evidence; the latch is informational only and never transfers authority.
    pub fn handover_readiness(&self) -> String {
        self.predictor.readiness()
    }

    /// Inspect the immutable pre-label prediction retained for an episode.
    pub fn pending_prediction(
        &self,
        episode_key: &[u8],
    ) -> Option<&super::readiness::PredictionRecord> {
        self.predictor.prediction(episode_key)
    }

    pub fn readiness_sample_count(&self) -> usize {
        self.predictor.window().len()
    }

    /// The current signed-readiness latch; this does not authorize tool calls.
    pub const fn handover_latched(&self) -> bool {
        self.metacognition.handover_latched()
    }

    /// The affect state `γ̄`/`γ̂` (design §1 R3).
    pub const fn affect(&self) -> &AffectState {
        &self.affect
    }

    /// The supervisor (§7/§8).
    pub const fn metacognition(&self) -> &Metacognition {
        &self.metacognition
    }

    /// The operation envelopes emitted so far.
    pub fn envelopes(&self) -> &[OpEnvelope] {
        self.metacognition.envelopes()
    }

    /// What the open loaded (§6.1).
    pub const fn open_report(&self) -> &OpenReport {
        &self.report
    }

    /// The directory this agent was opened from, if any.
    pub fn opened_from(&self) -> Option<&Path> {
        self.opened_from.as_deref()
    }

    /// The next trial number the durable cursor will hand out (§3.4).
    pub const fn next_trial(&self) -> u32 {
        self.next_trial
    }

    /// The frozen tool names (§8).
    pub const fn tools(&self) -> [&'static str; 13] {
        TOOL_NAMES
    }

    /// The journal (read-only).
    pub const fn journal(&self) -> &Journal {
        self.memory.journal()
    }

    /// The current lesson clock.
    pub fn at_ns(&self) -> u64 {
        self.memory.now_ns()
    }

    /// The current lesson clock, by value, for use as an argument while another
    /// field of the agent is borrowed mutably.
    fn now(&self) -> u64 {
        self.memory.now_ns()
    }

    /// The derived semantic fold over the live log (§3.5).
    pub fn semantics(&self) -> AgentResult<crate::memory::LessonSemantics> {
        Ok(self.memory.build_semantics()?)
    }

    /// The evidence the agent owns (R2), for reporting.
    pub const fn evidence(&self) -> Option<&LearningEvidence> {
        self.evidence.as_ref()
    }

    // ================================================================ the lesson step (§3, §5.4)

    /// Runs `trials × steps` steps of `stage`'s lesson with no teacher.
    pub fn run_lesson(&mut self, stage: u8, trials: u32, steps: u32) -> AgentResult<LessonOutcome> {
        self.run_lesson_with(stage, trials, steps, |_, _, _| None)
    }

    /// Runs a lesson, letting a teacher judge each step (design §5.4), bounded
    /// by **real** teacher-off probes (§5.3).
    ///
    /// The order is §5.3's, not a per-trial approximation of it:
    ///
    /// 1. a teacher-off **baseline probe block** (`probe_steps` steps through
    ///    the normal step path, no callback, `FLAG_PROBE`, never reinforced);
    /// 2. the teaching block (`trials × steps`), each step judged by `teacher`;
    /// 3. when the block taught something (a `+1` judgement named an action), a
    ///    teacher-off **post-teaching probe block** measured exactly like the
    ///    baseline;
    /// 4. the §5.3 gate over the two blocks: the taught action's probed rate
    ///    must rise by more than `probe_gate_margin`, strictly.
    ///
    /// `teacher` receives `(memory view, pending step, supervisor)` and returns
    /// `Some(comfort)` with `comfort ∈ {-1, 0, +1}` to signal, or `None` to say
    /// nothing. The supervisor is passed **read-only**: the design's trust
    /// boundary is that a teacher only judges (design §2, §5.2), and every
    /// durable write stays inside the agent. The teacher never writes `C` or
    /// `γ̄`: it only judges, and metacognition converts the judgement into a
    /// habit delta on factor `E` (§5.2), journaled with `caused_by` pointing at
    /// the judged episode.
    pub fn run_lesson_with<F>(
        &mut self,
        stage: u8,
        trials: u32,
        steps: u32,
        mut teacher: F,
    ) -> AgentResult<LessonOutcome>
    where
        F: FnMut(&LessonMemory, &PendingStep, &Metacognition) -> Option<i16>,
    {
        self.metacognition.ensure_running()?;
        self.require_action_gate("run_lesson")?;
        if steps == 0 {
            return Err(AgentError::Model(
                "a lesson needs at least one step".to_owned(),
            ));
        }
        let mut outcome = LessonOutcome {
            stage,
            steps: Vec::new(),
            probe_blocks: Vec::new(),
            probes: Vec::new(),
            trial_gate: Vec::new(),
            reinforcements: 0,
            episodes: Vec::new(),
            envelopes: Vec::new(),
        };
        let run = self.metacognition.emit(
            Actor::Baby,
            "run_lesson",
            self.at_ns(),
            None,
            None,
            format!("stage {stage}: {trials} trials x {steps} steps"),
        );
        outcome.envelopes.push(run.clone());
        let opened_at = self.now();
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Teacher,
            opened_at,
            None,
            format!("run_lesson stage {stage} x {trials}x{steps}"),
        )?;

        // §5.3 step 1: the pre-teaching baseline is a real probe block, taken
        // before any teacher judgements exist. Its steps are not "lesson steps";
        // they are a probe, and the outcome says so by listing them under
        // `probe_blocks`, not under `steps`.
        //
        // The gate's reference profile also pools the `FLAG_PROBE` episodes an
        // earlier lesson of this agent already recorded: those steps are
        // teacher-off by construction and predate this teaching block, so the
        // pool is a larger, unbiased pre-teaching measurement (see
        // `ProbeGate::reference`).
        let reference = self.probe_reference_profile();
        let baseline = self.run_probe_block(stage, self.config.probe_steps)?;
        outcome.envelopes.push(self.metacognition.emit(
            Actor::Metacognition,
            "request_probe",
            self.at_ns(),
            Some(run.op_id),
            None,
            format!("baseline {}", baseline.summary()),
        ));
        outcome.probe_blocks.push(baseline);

        for _ in 0..trials {
            // A trial claims the durable cursor (§3.4): never reused, even across
            // restarts, so numbering cannot collide.
            let trial = self.memory.next_trial();
            let trial = u32::try_from(trial).unwrap_or(u32::MAX);
            self.sync_trial_cursor();
            let cursor = self.memory.peek_trial();
            let trial_at = self.now();
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Trial,
                Actor::Metacognition,
                trial_at,
                None,
                format!("trial {trial} opened at cursor {cursor}"),
            )?;
            let trial_op = self.metacognition.emit(
                Actor::Metacognition,
                "run_lesson",
                self.at_ns(),
                Some(run.op_id),
                None,
                format!("trial {trial} opens"),
            );
            outcome.envelopes.push(trial_op.clone());
            let mut planning_marginal: Option<Vec<f64>> = None;
            let mut tally = [0u64; 8];
            let clamp_before_trial = self.report.clamp_events;
            for step in 0..steps {
                let prepared =
                    self.prepare_step_inputs_raw(stage, trial, step, false, None, None, None)?;
                let pending = &prepared.pending;
                // Telemetry only: the trial's first-step planning marginal is
                // compared with its realised tally below. This is not the §5.3
                // gate (which needs a probe block) and it is never reported as one.
                planning_marginal.get_or_insert_with(|| pending.action_distribution.clone());
                let judgement = teacher(&self.memory, pending, &self.metacognition);
                let mut report = pending.step.clone();
                if let Some(comfort) = judgement {
                    let delta = self.signal_teacher(comfort, &report)?;
                    report.teacher = Some(comfort);
                    report.reinforcement = Some(delta);
                    outcome.reinforcements += 1;
                }
                self.feed_interconnect(&prepared, None)?;
                if let Some(slot) = tally.get_mut(usize::from(report.action)) {
                    *slot = slot.saturating_add(1);
                }
                outcome.steps.push(report.clone());
                outcome.episodes.push(report.episode_key.clone());
            }
            self.metacognition
                .check_clamp_burst(self.report.clamp_events.saturating_sub(clamp_before_trial))?;
            if let Some(marginal) = planning_marginal {
                let realised = normalise_tally(&tally);
                let forwards = realised
                    .iter()
                    .zip(marginal.iter())
                    .map(|(realised, planned)| realised > planned)
                    .collect();
                outcome.trial_gate.push(TrialTelemetry {
                    stage,
                    trial,
                    planning_marginal: marginal,
                    realised,
                    forwards,
                });
            }
            // The trial boundary is where §5.2 reinforcement is durable and where
            // the stage cap is applied.
            self.memory.enforce_stage_cap(stage, self.at_ns())?;
            self.memory.commit()?;
        }

        // §5.3 steps 2–3: the post-teaching probe runs with the teacher off and
        // the gate compares the *same* estimator before and after. A lesson that
        // taught nothing has nothing to gate, and says so by returning no gate.
        let taught = teacher_signal_target(&outcome.steps);
        if let Some(taught_action) = taught {
            let after = self.run_probe_block(stage, self.config.probe_steps)?;
            let mut reference = reference;
            let baseline = outcome
                .probe_blocks
                .first()
                .map(|block| block.rates.clone())
                .unwrap_or_default();
            combine_probe_profile(&mut reference, &baseline, 1);
            let gate = Metacognition::probe_gate(
                taught_action,
                &reference,
                &after.rates,
                self.config.probe_gate_margin,
            );
            // `request_probe`'s envelope carries the block it ran and the verdict
            // it produced (§8: "teacher-off probe block; returns gate verdict").
            outcome.envelopes.push(self.metacognition.emit(
                Actor::Metacognition,
                "request_probe",
                self.at_ns(),
                Some(run.op_id),
                None,
                format!("after {}; {}", after.summary(), gate.summary()),
            ));
            let gate_at = self.at_ns();
            let gate_detail = format!("probe gate: {}", gate.summary());
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Probe,
                Actor::Metacognition,
                gate_at,
                None,
                gate_detail,
            )?;
            outcome.probe_blocks.push(after);
            outcome.probes.push(gate);
        }

        outcome.envelopes.push(self.metacognition.emit(
            Actor::Baby,
            "run_lesson",
            self.at_ns(),
            Some(run.op_id),
            None,
            format!(
                "{} steps, {} reinforcements",
                outcome.steps.len(),
                outcome.reinforcements
            ),
        ));
        Ok(outcome)
    }

    /// Execute the exact step records supplied through the frozen schema. Each
    /// step is an independent trial boundary, preserving its own stage/context,
    /// observation, world outcome, and judgement; the latter is routed through
    /// `signal_teacher` and never used as a world outcome.
    pub fn run_lesson_steps(
        &mut self,
        inputs: &[LessonToolStep],
        actor: Actor,
    ) -> AgentResult<LessonOutcome> {
        self.authorize(actor, "run_lesson")?;
        self.metacognition.ensure_running()?;
        self.require_action_gate("run_lesson")?;
        if inputs.len() > 256 {
            return Err(AgentError::Model("lesson block exceeds 256 steps".into()));
        }
        let run_at = self.at_ns();
        let run = self.metacognition.emit(
            actor,
            "run_lesson",
            run_at,
            None,
            None,
            format!("{} explicit lesson step(s)", inputs.len()),
        );
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            run_at,
            None,
            format!("run_lesson explicit block {}", inputs.len()),
        )?;
        let mut outcome = LessonOutcome {
            stage: inputs.first().map_or(0, |input| input.stage),
            steps: Vec::new(),
            probe_blocks: Vec::new(),
            probes: Vec::new(),
            trial_gate: Vec::new(),
            reinforcements: 0,
            episodes: Vec::new(),
            envelopes: vec![run.clone()],
        };
        let first_stage = inputs.first().map_or(0, |input| input.stage);
        let mut reference = self.probe_reference_profile();
        let baseline = self.run_probe_block(first_stage, self.config.probe_steps)?;
        combine_probe_profile(&mut reference, &baseline.rates, 1);
        outcome.probe_blocks.push(baseline.clone());
        outcome.envelopes.push(self.metacognition.emit(
            Actor::Metacognition,
            "request_probe",
            self.at_ns(),
            Some(run.op_id),
            None,
            format!("schema lesson baseline {}", baseline.summary()),
        ));
        for input in inputs {
            let clamp_before_trial = self.report.clamp_events;
            if !(-1..=1).contains(&input.teacher_signal) {
                return Err(AgentError::InvalidTeacherSignal {
                    comfort: input.teacher_signal,
                });
            }
            let trial = u32::try_from(self.memory.next_trial()).unwrap_or(u32::MAX);
            self.sync_trial_cursor();
            let trial_op = self.metacognition.emit(
                Actor::Metacognition,
                "run_lesson",
                self.at_ns(),
                Some(run.op_id),
                None,
                format!("trial {trial} explicit step"),
            );
            outcome.envelopes.push(trial_op);
            let prepared = self.prepare_step_inputs_raw(
                input.stage,
                trial,
                0,
                false,
                Some(input.observation),
                Some(input.world_outcome),
                Some(input.context.to_be_bytes().to_vec()),
            )?;
            let mut report = prepared.pending.step.clone();
            let delta = self.signal_teacher(input.teacher_signal, &report)?;
            self.feed_interconnect(&prepared, None)?;
            report.teacher = Some(input.teacher_signal);
            report.reinforcement = Some(delta);
            outcome.reinforcements = outcome.reinforcements.saturating_add(1);
            outcome.episodes.push(report.episode_key.clone());
            outcome.steps.push(report);
            self.metacognition
                .check_clamp_burst(self.report.clamp_events.saturating_sub(clamp_before_trial))?;
            self.memory.enforce_stage_cap(input.stage, self.at_ns())?;
            self.memory.commit()?;
        }
        if let Some(taught_step) = outcome.steps.iter().find(|step| step.teacher == Some(1)) {
            let after = self.run_probe_block(taught_step.stage, self.config.probe_steps)?;
            let gate = Metacognition::probe_gate(
                taught_step.action,
                &reference,
                &after.rates,
                self.config.probe_gate_margin,
            );
            let at_ns = self.at_ns();
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Probe,
                Actor::Metacognition,
                at_ns,
                Some(taught_step.episode_key.clone()),
                format!("tool run_lesson probe gate: {}", gate.summary()),
            )?;
            outcome.envelopes.push(self.metacognition.emit(
                Actor::Metacognition,
                "request_probe",
                at_ns,
                Some(run.op_id),
                Some(taught_step.episode_key.clone()),
                format!(
                    "schema lesson post-teaching {}; {}",
                    after.summary(),
                    gate.summary()
                ),
            ));
            outcome.probe_blocks.push(after);
            outcome.probes.push(gate);
        }
        outcome.envelopes.push(self.metacognition.emit(
            actor,
            "run_lesson",
            self.at_ns(),
            Some(run.op_id),
            None,
            format!(
                "{} explicit step(s), {} reinforcement(s)",
                outcome.steps.len(),
                outcome.reinforcements
            ),
        ));
        Ok(outcome)
    }

    /// `request_probe(count)` (§8): runs a real teacher-off probe block and
    /// reports it.
    ///
    /// The block is `count` steps of the stage's normal step path with
    /// `teacher_signal = 0`, `FLAG_PROBE | FLAG_NO_TEACHER` episodes written by
    /// `Actor::Baby` with `op = ObserveStep`, and **no reinforcement** at all:
    /// the habit logits are captured before and after and must be identical
    /// (§5.3: probe steps are never reinforced). The block also does not touch
    /// `γ̄` by judgement — the only affect movement is the lesson loop's own,
    /// running exactly as it does in any untaught step.
    ///
    /// The returned [`ProbeBlock`] carries the realised action tally, which is
    /// the measurement the §5.3 gate reads for both the baseline and the
    /// post-teaching probe.
    pub fn request_probe(
        &mut self,
        stage: u8,
        count: u32,
        actor: Actor,
    ) -> AgentResult<ProbeBlock> {
        self.authorize(actor, "request_probe")?;
        self.require_action_gate("request_probe")?;
        let envelope = self.metacognition.emit(
            actor,
            "request_probe",
            self.at_ns(),
            None,
            None,
            format!("stage {stage}: probe block of {count} step(s)"),
        );
        let block = self.run_probe_block(stage, count)?;
        let block_at = self.at_ns();
        let block_detail = format!("request_probe {} -> {}", envelope.op_id, block.summary());
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Probe,
            actor,
            block_at,
            None,
            block_detail,
        )?;
        Ok(block)
    }

    /// The pre-teaching reference profile for the §5.3 gate: the per-action mean
    /// of the `FLAG_PROBE` episodes already recorded, or empty when none exist.
    ///
    /// Only episodes **before** this lesson's teaching block are counted (this
    /// runs before the baseline block), so the profile is a genuine
    /// teacher-off, pre-teaching measurement. A run with no history uses the
    /// lesson's own baseline block alone, which is §5.3's minimal reading.
    pub(crate) fn probe_reference_profile(&self) -> Vec<f64> {
        let mut tally = vec![0u64; self.model.n_actions()];
        for episode in self.memory.all_episodes() {
            if !episode.is_probe() {
                continue;
            }
            if let Some(slot) = tally.get_mut(usize::from(episode.action)) {
                *slot = slot.saturating_add(1);
            }
        }
        normalise_tally(&tally)
    }

    /// The body of a probe block (shared by the tool and the lesson's gate).
    ///
    /// `count == 0` uses the config's `probe_steps`; both zero is a config error
    /// rather than an empty block (an empty block could not measure anything).
    fn run_probe_block(&mut self, stage: u8, count: u32) -> AgentResult<ProbeBlock> {
        self.metacognition.ensure_running()?;
        let steps = if count == 0 {
            self.config.probe_steps
        } else {
            count
        };
        if steps == 0 {
            return Err(AgentError::Model(
                "a probe block needs at least one step".to_owned(),
            ));
        }
        let trial = self.memory.next_trial();
        let trial = u32::try_from(trial).unwrap_or(u32::MAX);
        self.sync_trial_cursor();
        let habit_logits_before = self.model.factor_e().action_logits().to_vec();
        let expected_precision_before = self.affect.expected;
        let mut tally: Vec<u64> = vec![0; self.model.n_actions()];
        let mut episodes = Vec::with_capacity(steps as usize);
        let mut first_observation = None;
        let clamp_before_trial = self.report.clamp_events;
        for step in 0..steps {
            let prepared =
                self.prepare_step_inputs_raw(stage, trial, step, true, None, None, None)?;
            self.feed_interconnect(&prepared, None)?;
            // No teacher callback is ever invoked here: the probe's signal is
            // zero, its episode is flagged, and `signal_teacher` is not called.
            first_observation.get_or_insert(prepared.pending.step.observation);
            if let Some(slot) = tally.get_mut(usize::from(prepared.pending.step.action)) {
                *slot = slot.saturating_add(1);
            }
            episodes.push(prepared.pending.step.episode_key.clone());
        }
        self.metacognition
            .check_clamp_burst(self.report.clamp_events.saturating_sub(clamp_before_trial))?;
        let habit_logits_after = self.model.factor_e().action_logits().to_vec();
        let rates = normalise_tally(&tally);
        let block = ProbeBlock {
            stage,
            trial,
            first_observation: first_observation.unwrap_or(0),
            steps,
            tally,
            rates,
            episodes: episodes.clone(),
            expected_precision_before,
            expected_precision_after: self.affect.expected,
            habit_logits_before,
            habit_logits_after,
        };
        self.memory.commit()?;
        Ok(block)
    }

    /// Performs one step of a lesson **before** the teacher judges it.
    ///
    /// This is §5.4's order made callable: filter → predict → plan → act →
    /// observe → learn → affect → episode, with the teacher's judgement as the
    /// next, separate call ([`Self::signal_teacher`]).
    pub fn prepare_step(&mut self, stage: u8, trial: u32, step: u32) -> AgentResult<PendingStep> {
        self.prepare_step_flags(stage, trial, step, false)
    }

    /// [`Self::prepare_step`] with the probe bit made explicit.
    ///
    /// `probe = true` is §5.3's teacher-off step: the same pipeline with
    /// `FLAG_PROBE` set on the record (alongside `FLAG_NO_TEACHER`). It is used
    /// only by [`Self::run_probe_block`], which never calls a teacher.
    fn prepare_step_flags(
        &mut self,
        stage: u8,
        trial: u32,
        step: u32,
        probe: bool,
    ) -> AgentResult<PendingStep> {
        self.prepare_step_inputs(stage, trial, step, probe, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_step_inputs(
        &mut self,
        stage: u8,
        trial: u32,
        step: u32,
        probe: bool,
        observation_override: Option<u16>,
        world_outcome_override: Option<u16>,
        context_override: Option<Vec<u8>>,
    ) -> AgentResult<PendingStep> {
        let prepared = self.prepare_step_inputs_raw(
            stage,
            trial,
            step,
            probe,
            observation_override,
            world_outcome_override,
            context_override,
        )?;
        self.feed_interconnect(&prepared, None)?;
        Ok(prepared.pending)
    }

    fn captured_c6_margin(&self, episode_key: &[u8]) -> AgentResult<Option<f64>> {
        if let Some(prediction) = self.predictor.prediction(episode_key) {
            return Ok(Some(prediction.c6_margin));
        }
        for entry in self.memory.journal_entries().iter().rev() {
            let JournalEntry::OpMarker {
                summary, caused_by, ..
            } = entry
            else {
                continue;
            };
            if caused_by.as_deref() != Some(episode_key) {
                continue;
            }
            let Some(rest) = summary.strip_prefix("c7-context:v1:") else {
                continue;
            };
            let mut fields = rest.split(':');
            let key = decode_hex(fields.next().unwrap_or_default())?;
            let margin = parse_bits(fields.next().unwrap_or_default())?;
            if fields.next().is_some() || key != episode_key || !margin.is_finite() || margin < 0.0
            {
                return Err(AgentError::RestoreMismatch {
                    detail: "invalid persisted pre-label C7 context".into(),
                });
            }
            return Ok(Some(margin));
        }
        Ok(None)
    }

    fn require_action_gate(&mut self, operation: &str) -> AgentResult<()> {
        if self.action_gate_open {
            return Ok(());
        }
        let at_ns = self.memory.tick();
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            None,
            format!("action-gate:v1:closed:refused:{operation}"),
        )?;
        self.memory.commit()?;
        Err(AgentError::ActionGated)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_step_inputs_raw(
        &mut self,
        stage: u8,
        trial: u32,
        step: u32,
        probe: bool,
        observation_override: Option<u16>,
        world_outcome_override: Option<u16>,
        context_override: Option<Vec<u8>>,
    ) -> AgentResult<PreparedLessonStep> {
        self.metacognition.ensure_running()?;
        self.require_action_gate("step")?;
        let at_ns = self.memory.tick();
        let context = context_override.unwrap_or_else(|| context_bytes(stage));
        // Recall the newest same-context lesson before this active-inference
        // decision. Its recorded valence gently shapes expected precision, the
        // same M-14 modulation used by the SoulModel host.
        let recalled = self.memory.recall_latest(stage, &context)?;
        let previous_precision = self.affect.expected;
        const RECALL_GAIN: f64 = 0.1;
        let recall_precision = recalled.as_ref().and_then(|episode| {
            let modulated = previous_precision * (RECALL_GAIN * episode.valence).exp();
            (modulated.is_finite() && modulated > 0.0).then_some(modulated)
        });
        let config = self.config.engine_config();
        let observation =
            observation_override.unwrap_or_else(|| self.environment_observation(stage, step));
        // Stage the complete active-inference mutation on detached model/evidence
        // state. The authoritative model, evidence, affect, snapshot and RNG are
        // untouched until the proposal and its C1–C9 advisory pass validation.
        let mut staged_model = self.model.clone();
        let mut engine = Engine::new(&mut staged_model, config)?;
        if let Some(snapshot) = self.pending_snapshot.as_ref() {
            engine.restore_snapshot(snapshot)?;
        }
        if let Some(evidence) = &self.evidence {
            engine.learner_mut().restore_evidence(evidence)?;
        }
        if let Some(precision) = recall_precision {
            engine.coupling_mut().set_expected_precision(precision)?;
        }
        let step_report = engine.step(usize::from(observation))?;
        let staged_evidence = engine.learner().export_evidence();
        engine.flush()?;
        let staged_snapshot = engine.snapshot();
        drop(engine);
        let evidence_mass = staged_evidence.total_mass();
        let (meta_output, _) = self
            .interconnect
            .preview(
                &step_report,
                observation,
                previous_precision,
                evidence_mass,
                None,
            )
            .map_err(|error| AgentError::Model(format!("metacognition proposal: {error:?}")))?;
        self.last_preview_work = self.interconnect.last_preview_work();
        let action_index = step_report.action;
        let distribution_sum = step_report.action_marginal.iter().sum::<f64>();
        let action_probability = step_report.action_marginal.get(action_index).copied();
        let ai_allowed = !step_report.action_marginal.is_empty()
            && step_report
                .action_marginal
                .iter()
                .all(|probability| probability.is_finite() && (0.0..=1.0).contains(probability))
            && (distribution_sum - 1.0).abs() <= 1e-9
            && action_index < self.model.n_actions()
            && action_probability.is_some_and(|p| p > 0.0)
            && !step_report.g.is_empty()
            && step_report.g.iter().all(|value| value.is_finite());
        let continuous = staged_snapshot.continuous;
        let emotion_allowed = staged_snapshot.expected_precision.is_finite()
            && staged_snapshot.expected_precision > 0.0
            && staged_snapshot.inferred_precision.is_finite()
            && staged_snapshot.inferred_precision > 0.0
            && step_report.valence.is_finite()
            && step_report.charge.is_finite()
            && continuous.t.is_finite()
            && continuous.u.iter().all(|value| value.is_finite())
            && continuous.m.iter().all(|value| value.is_finite())
            && continuous.p.iter().flatten().all(|value| value.is_finite())
            && continuous.log_likelihood.is_finite();
        let meta_action = meta_output.action.clone();
        #[cfg(test)]
        let (ai_allowed, emotion_allowed, meta_action) = {
            let mut ai_allowed = ai_allowed;
            let mut emotion_allowed = emotion_allowed;
            let mut meta_action = meta_action;
            if self.proposal_gate_fault_after > 0 {
                self.proposal_gate_fault_after -= 1;
            } else {
                match self.proposal_gate_fault.take() {
                    Some(ProposalGateFault::Ai) => ai_allowed = false,
                    Some(ProposalGateFault::Emotion) => emotion_allowed = false,
                    Some(ProposalGateFault::C9Stop) => meta_action.continue_work = false,
                    Some(ProposalGateFault::C9Continue) => meta_action.effort.stop = true,
                    None => {}
                }
            }
            (ai_allowed, emotion_allowed, meta_action)
        };
        let meta_allowed = meta_action.reported_confidence.is_finite()
            && (0.0..=1.0).contains(&meta_action.reported_confidence)
            && meta_action.effort.u.is_finite()
            && meta_action.effort.cost.is_finite()
            && meta_output.telemetry.alarm_rate.is_finite()
            && meta_output.telemetry.glr_statistic.is_finite()
            && meta_output.telemetry.tempo_lambda.is_finite()
            // ECE is undefined until at least one labeled calibration sample
            // exists; it is diagnostic telemetry, not an authorization signal.
            && meta_action.continue_work
            && !meta_action.effort.stop;
        if !action_gate_allows(ai_allowed, emotion_allowed, meta_allowed) {
            let reason = format!(
                "action-gate:v1:closed:proposal-refused ai={ai_allowed} emotion={emotion_allowed} meta={meta_allowed} continue={} stop={} alarm={} change={}",
                meta_action.continue_work,
                meta_action.effort.stop,
                meta_action.alarmed,
                meta_action.change_point,
            );
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Tool,
                Actor::Metacognition,
                at_ns,
                None,
                reason,
            )?;
            self.memory.commit()?;
            self.action_gate_open = false;
            return Err(AgentError::ActionGated);
        }
        // Persist the authorization decision before publishing staged model state.
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            None,
            "action-gate:v1:open",
        )?;
        self.memory.commit()?;
        // The validated staged generation becomes authoritative exactly once.
        self.model = staged_model;
        self.evidence = Some(staged_evidence.clone());
        self.pending_snapshot = Some(staged_snapshot.clone());
        self.restore_pending = false;
        self.affect.expected = staged_snapshot.expected_precision;
        self.affect.inferred = staged_snapshot.inferred_precision;
        self.affect.continuous = staged_snapshot.continuous;
        self.affect.coupled = true;
        self.action_gate_open = true;
        self.apply_engine_step(&step_report);
        let action = step_report.action as u16;
        let world_outcome =
            world_outcome_override.unwrap_or_else(|| self.lesson_world(stage, action, step));
        let rewarded = world_outcome == correct_outcome(stage);
        let mut episode = Episode::new(stage, trial, step, at_ns, context);
        if let Some(previous) = &recalled {
            episode.recalled_key = previous.key();
        }
        episode.actor = Actor::Baby;
        episode.op = EpisodeOp::ObserveStep;
        episode.action = action;
        episode.observation = observation.to_string().into_bytes();
        episode.world_outcome = world_outcome.to_string().into_bytes();
        episode.teacher_signal = 0;
        episode.flags |= FLAG_NO_TEACHER;
        if probe {
            // §5.3: a probe episode is flagged, untaught, and never reinforced.
            episode.flags |= FLAG_PROBE;
        }
        episode.valence = step_report.valence;
        episode.expected_precision = step_report.expected_precision;
        episode.inferred_precision = step_report.inferred_precision;
        episode.charge = step_report.charge;
        episode.success = rewarded;
        let trace = self.memory.sense(
            memory_systems::Sense::Haptic,
            &episode.world_outcome,
            1,
            at_ns,
        )?;
        episode.trace_ids.push(trace.id);
        let key = self.memory.record(&episode)?;
        let c6_margin = meta_output.action.c6_margin;
        let prediction = self
            .predictor
            .capture(key.clone(), stage, action, c6_margin);
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            Some(key.clone()),
            format!(
                "c7-context:v1:{}:{:016x}",
                hex_encode(&key),
                c6_margin.to_bits()
            ),
        )?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            Some(key.clone()),
            encode_prediction_marker(&prediction),
        )?;
        self.memory.commit()?;
        self.memory.review(&key, at_ns)?;

        // The layer kinds stay in step with the lesson (on demand, not
        // critical path): the outcome lands in the long-term episodic layer.
        self.layers
            .remember_episodic(&key, &episode.world_outcome, at_ns)?;
        let pending = PendingStep {
            step: StepReport {
                stage,
                trial,
                step,
                at_ns,
                observation,
                action,
                world_outcome,
                rewarded,
                teacher: None,
                reinforcement: None,
                expected_precision: step_report.expected_precision,
                inferred_precision: step_report.inferred_precision,
                valence: step_report.valence,
                charge: step_report.charge,
                log_evidence: step_report.log_evidence,
                episode_key: key,
            },
            action_distribution: step_report.action_marginal.clone(),
            g_values: step_report.g.clone(),
            expected_precision: step_report.expected_precision,
            inferred_precision: step_report.inferred_precision,
            belief_mode: step_report.belief.argmax().0 as u16,
            candidates: step_report.g.len(),
        };
        Ok(PreparedLessonStep {
            pending,
            engine_step: step_report,
            previous_precision,
            evidence_mass,
        })
    }

    /// Forward the committed AI result (and any same-step judgement) into C1–C9.
    fn feed_interconnect(
        &mut self,
        prepared: &PreparedLessonStep,
        teacher: Option<crate::meta_cognition::teacher::TeacherRecord>,
    ) -> AgentResult<()> {
        let (output, frame) = self
            .interconnect
            .step(
                &prepared.engine_step,
                prepared.pending.step.observation,
                prepared.previous_precision,
                prepared.evidence_mass,
                teacher,
            )
            .map_err(|error| AgentError::Model(format!("metacognition engine: {error:?}")))?;
        self.metacognition.note_engine_step();
        if let Some(record) = teacher {
            self.metacognition.note_teacher_record(record);
        }
        let at_ns = self.memory.now_ns();
        self.memory.journal_mut().append(JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor: Actor::Metacognition,
            at_ns,
            caused_by: Some(prepared.pending.step.episode_key.clone()),
            summary: frame.encode(),
        })?;
        self.last_commit_work = self.interconnect.last_commit_work();
        let telemetry = &output.telemetry;
        let action = &output.action;
        let operations = &output.operations;
        let ai_action = usize::from(prepared.pending.step.action);
        let ai_allowed = prepared
            .pending
            .action_distribution
            .get(ai_action)
            .is_some_and(|probability| probability.is_finite() && *probability > 0.0)
            && prepared
                .pending
                .g_values
                .iter()
                .all(|value| value.is_finite());
        let emotion_allowed = prepared.pending.step.expected_precision.is_finite()
            && prepared.pending.step.expected_precision > 0.0
            && prepared.pending.step.valence.is_finite()
            && prepared.pending.step.charge.is_finite();
        // C9 stop/continue are vetoes; alarm/change-point remain advisory and
        // are observable in the audit detail, not treated as votes.
        let meta_allowed = action.reported_confidence.is_finite()
            && (0.0..=1.0).contains(&action.reported_confidence)
            && action.effort.u.is_finite()
            && action.effort.cost.is_finite()
            && action.continue_work
            && !action.effort.stop;
        let detail = format!(
            "C1-C9 epoch={} gate={}/{}/{}/{} continue={} alarm={} change={} confidence={:.3} alarm_rate={:.3} glr={:.3} lambda={:.4} ece={:.3} effort={:.3}/{:.3}/stop={} ops={}/{}/{} teacher={}",
            action.epoch,
            ai_allowed,
            emotion_allowed,
            meta_allowed,
            self.action_gate_open,
            action.continue_work,
            action.alarmed,
            action.change_point,
            action.reported_confidence,
            telemetry.alarm_rate,
            telemetry.glr_statistic,
            telemetry.tempo_lambda,
            telemetry.ece,
            action.effort.u,
            action.effort.cost,
            action.effort.stop,
            operations.temper_flops,
            operations.estimator_sample_visits,
            operations.effort_scalar_ops,
            teacher.map_or_else(
                || "none".to_owned(),
                |record| format!("z={}e={:.2}n={}", record.z, record.e, record.n),
            ),
        );
        self.metacognition.emit(
            Actor::Metacognition,
            "run_lesson",
            at_ns,
            None,
            Some(prepared.pending.step.episode_key.clone()),
            detail.clone(),
        );
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            Some(prepared.pending.step.episode_key.clone()),
            detail,
        )?;
        Ok(())
    }

    /// Carries one engine step's telemetry into the agent's owned affect state
    /// (§1 R3) and reports non-finite telemetry through the supervisor (§7).
    fn apply_engine_step(&mut self, step: &EngineStep) {
        self.affect.expected = step.expected_precision;
        self.affect.inferred = step.inferred_precision;
        self.affect.coupled = true;
        if step.inferred_precision <= self.config.coupling.precision_floor
            || step.inferred_precision >= self.config.coupling.precision_cap
        {
            self.report.clamp_events = self.report.clamp_events.saturating_add(1);
        }
        // A non-finite scalar halts the supervisor; the step is still recorded
        // (the episode is evidence), and the next operation refuses.
        let _ = self.metacognition.check_finite(&[
            ("expected_precision", step.expected_precision),
            ("inferred_precision", step.inferred_precision),
            ("valence", step.valence),
            ("charge", step.charge),
            ("log_evidence", step.log_evidence),
        ]);
    }

    /// `signal_teacher` (§4): record the judgement, deliver its scalar to the
    /// Emotion core, and let the resulting affect shape the next automatic
    /// active-inference step before metacognition applies the habit delta.
    ///
    /// The teacher supplies only `{-1, 0, +1}`. It cannot write model factors,
    /// precision, or a raw habit value; the E update is derived from the
    /// Emotion posterior and journaled with the judged episode as its cause.
    pub fn signal_teacher(&mut self, comfort: i16, step: &StepReport) -> AgentResult<f64> {
        if !(-1..=1).contains(&comfort) {
            return Err(AgentError::InvalidTeacherSignal { comfort });
        }
        self.require_action_gate("signal_teacher")?;
        let mut identity = step.episode_key.clone();
        identity.push(comfort as u8);
        let event_id = crate::memory::fnv1a64(&identity);
        let expected_intent = format!("teacher-event:v1:intent:{event_id:016x}:{comfort}");
        let mut unresolved_intent = false;
        for entry in self.memory.journal_entries() {
            let JournalEntry::OpMarker {
                summary, caused_by, ..
            } = entry
            else {
                continue;
            };
            if caused_by.as_deref() != Some(step.episode_key.as_slice()) {
                continue;
            }
            if summary.starts_with("signal_teacher ") {
                return Err(AgentError::TeacherEventConflict {
                    episode_key: step.episode_key.clone(),
                });
            }
            if summary.as_str() == expected_intent.as_str() {
                unresolved_intent = true;
            } else if let Some(rest) = summary.strip_prefix("teacher-event:v1:committed:") {
                let mut fields = rest.split(':');
                let stored_id = fields.next().unwrap_or_default();
                let stored_comfort = fields.next().and_then(|field| field.parse::<i16>().ok());
                let delta_bits = fields
                    .next()
                    .and_then(|field| u64::from_str_radix(field, 16).ok());
                if stored_id == format!("{event_id:016x}")
                    && stored_comfort == Some(comfort)
                    && let Some(bits) = delta_bits
                {
                    return Ok(f64::from_bits(bits));
                }
                return Err(AgentError::TeacherEventConflict {
                    episode_key: step.episode_key.clone(),
                });
            } else if summary.starts_with("teacher-event:v1:") {
                return Err(AgentError::TeacherEventConflict {
                    episode_key: step.episode_key.clone(),
                });
            }
        }
        if unresolved_intent {
            return Err(AgentError::TeacherEventConflict {
                episode_key: step.episode_key.clone(),
            });
        }
        let at_ns = self.memory.tick();
        let gate_was_open = self.action_gate_open;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Teacher,
            at_ns,
            Some(step.episode_key.clone()),
            format!("teacher-event:v1:intent:{event_id:016x}:{comfort}"),
        )?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            None,
            "action-gate:v1:closed:teacher-event-in-progress",
        )?;
        self.memory.commit()?;
        self.action_gate_open = false;
        #[cfg(test)]
        if self.intent_fault == Some(IntentFault::Teacher) {
            return Err(std::io::Error::other("injected after teacher intent").into());
        }
        self.metacognition.emit(
            Actor::Teacher,
            "signal_teacher",
            at_ns,
            None,
            Some(step.episode_key.clone()),
            format!("comfort {comfort:+} action {}", step.action),
        );
        // The judgment is persisted on the judged record before the automatic
        // core consumes it, so reads and checkpoint/resume see the same event.
        self.memory
            .update_teacher_signal(&step.episode_key, comfort)?;
        let emotion =
            super::automatic::observe_teacher_signal(&mut self.affect, &self.config, comfort)?;
        self.report.clamp_events = self
            .report
            .clamp_events
            .saturating_add(emotion.clamp_events);
        let charge = emotion.charge;
        // The emotion-shaped snapshot is the input to the next active-inference
        // cycle. Engine/Learner remain per-operation values, never agent fields.
        if let Some(snapshot) = &mut self.pending_snapshot {
            snapshot.continuous = self.affect.continuous;
            snapshot.expected_precision = self.affect.expected;
            snapshot.inferred_precision = self.affect.inferred;
        }
        let _ = self.metacognition.check_finite(&[
            ("teacher_emotion_charge", charge),
            ("teacher_expected_precision", self.affect.expected),
            ("teacher_inferred_precision", self.affect.inferred),
        ]);
        // §5.2: the delta is derived from the Emotion-shaped charge, never
        // supplied by the teacher as a habit value.
        let shaped_comfort = if comfort == 0 {
            0
        } else if charge > 0.0 {
            1
        } else if charge < 0.0 {
            -1
        } else {
            0
        };
        let applied = self
            .metacognition
            .plan_reinforcement(step.action, shaped_comfort)?;
        if applied != 0.0 {
            let mut habits = self.model.factor_e().action_logits().to_vec();
            if let Some(slot) = habits.get_mut(usize::from(step.action)) {
                *slot = (*slot + applied).clamp(-self.config.habit_clamp, self.config.habit_clamp);
            }
            let habit = HabitFactor::with_policy_and_action_logits(
                self.model.factor_e().policy_logits().to_vec(),
                habits,
            )?;
            // `SparseGenerativeModel` exposes no per-factor setter, so factor E is
            // replaced by rebuilding the model around the untouched A–D.
            let (a, b, c, d) = (
                self.model.factor_a().clone(),
                self.model.factor_b().clone(),
                self.model.factor_c().clone(),
                self.model.factor_d().clone(),
            );
            self.model = SparseGenerativeModel::new(a, b, c, d, habit)?;
        }
        Metacognition::journal_reinforcement(
            self.memory.journal_mut(),
            at_ns,
            &step.episode_key,
            step.action,
            applied,
            comfort,
        )?;
        if applied != 0.0 {
            // The procedural layer mirrors the habit channel (the skill is
            // "perform this action when comforted"), on demand.
            self.layers
                .practice(format!("habit/{}", step.action).as_bytes(), at_ns)?;
        }
        self.memory.commit()?;

        // Retain the captured C6 value before scoring consumes the pending prediction.
        let c6_margin_for_label = self.captured_c6_margin(&step.episode_key)?;
        // Readiness consumes only the immutable pre-label record. Neutral labels
        // are not binary outcomes and duplicates already returned above.
        if comfort != 0 {
            let was_latched = self.predictor.is_latched();
            if self
                .predictor
                .score_label(event_id, &step.episode_key, comfort > 0)
                .is_some()
            {
                Metacognition::journal_marker(
                    self.memory.journal_mut(),
                    OpMarkerKind::Tool,
                    Actor::Metacognition,
                    at_ns,
                    Some(step.episode_key.clone()),
                    format!(
                        "readiness-label:v1:{event_id:016x}:{}:{}",
                        hex_encode(&step.episode_key),
                        u8::from(comfort > 0)
                    ),
                )?;
                if !was_latched && self.predictor.is_latched() {
                    Metacognition::journal_marker(
                        self.memory.journal_mut(),
                        OpMarkerKind::Tool,
                        Actor::Metacognition,
                        at_ns,
                        None,
                        "readiness-latched:v1",
                    )?;
                    self.metacognition.latch_handover_readiness();
                }
            } else {
                Metacognition::journal_marker(
                    self.memory.journal_mut(),
                    OpMarkerKind::Tool,
                    Actor::Metacognition,
                    at_ns,
                    Some(step.episode_key.clone()),
                    format!("readiness-unavailable:v1:{event_id:016x}:no-prelabel-prediction"),
                )?;
            }
        } else {
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Tool,
                Actor::Metacognition,
                at_ns,
                Some(step.episode_key.clone()),
                format!("readiness-excluded:v1:{event_id:016x}:neutral"),
            )?;
        }

        if comfort != 0 {
            if let (Some(config), Some(c6_margin)) =
                (self.teacher_reliability.clone(), c6_margin_for_label)
            {
                let timing = Timestamp::new(self.interconnect.next_teacher_arrival_epoch());
                let record = TeacherRecord {
                    z: comfort > 0,
                    e: config.error_rate,
                    n: config.sample_count,
                    timing,
                    supplies_confidence: config.supplies_confidence,
                };
                self.interconnect
                    .preview_teacher_label(record, c6_margin, config.default_tau_opt_in)
                    .map_err(|error| {
                        AgentError::Model(format!("C7 teacher arrival refused: {error:?}"))
                    })?;
                self.last_c7_preview_work = self.interconnect.last_preview_work();
                let marker =
                    encode_c7_arrival_marker(event_id, record.z, c6_margin, record.timing.epoch());
                Metacognition::journal_marker(
                    self.memory.journal_mut(),
                    OpMarkerKind::Tool,
                    Actor::Teacher,
                    at_ns,
                    Some(step.episode_key.clone()),
                    marker,
                )?;
                self.memory.commit()?;
                self.interconnect
                    .observe_teacher_label(record, c6_margin, config.default_tau_opt_in)
                    .map_err(|error| {
                        AgentError::Model(format!("C7 teacher arrival commit failed: {error:?}"))
                    })?;
                self.metacognition.note_teacher_record(record);
            } else {
                let unavailable = if self.teacher_reliability.is_none() {
                    "host-reliability-unconfigured"
                } else {
                    "missing-prelabel-c6-context"
                };
                Metacognition::journal_marker(
                    self.memory.journal_mut(),
                    OpMarkerKind::Tool,
                    Actor::Metacognition,
                    at_ns,
                    Some(step.episode_key.clone()),
                    format!("teacher-c7-unavailable:v1:{event_id:016x}:{unavailable}"),
                )?;
            }
        } else {
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Tool,
                Actor::Metacognition,
                at_ns,
                Some(step.episode_key.clone()),
                format!("teacher-c7-excluded:v1:{event_id:016x}:neutral"),
            )?;
        }
        self.memory.commit()?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Teacher,
            at_ns,
            Some(step.episode_key.clone()),
            format!(
                "teacher-event:v1:committed:{event_id:016x}:{comfort}:{:016x}",
                applied.to_bits()
            ),
        )?;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            Actor::Metacognition,
            at_ns,
            None,
            if gate_was_open {
                "action-gate:v1:open"
            } else {
                "action-gate:v1:closed:prior-state"
            },
        )?;
        self.memory.commit()?;
        self.action_gate_open = gate_was_open;
        // C7 remains unavailable for this schema: the tool carries polarity but
        // no calibrated teacher error-rate sample or C1 epoch. Do not synthesize
        // reliability or queue this label for a later unrelated action.
        Ok(applied)
    }

    // ================================================================ passive text (§4)

    /// `perceive_text`: frame one scalar's bytes and discover its symbol.
    pub fn perceive_text(&mut self, bytes: &[u8], actor: Actor) -> AgentResult<Percept> {
        self.authorize(actor, "perceive_text")?;
        let at_ns = self.memory.tick();
        let perceived = self.text.perceive(bytes, at_ns)?;
        self.text.check_capacity(perceived.symbol)?;
        // The raw bytes land in the iconic store when it is enabled, so the
        // episode can be audited back to what was actually seen (§4.2 step 6).
        let _trace_id = self
            .memory
            .sense(memory_systems::Sense::Iconic, bytes, 0, at_ns)
            .ok()
            .map(|registration| registration.id);
        self.metacognition.emit(
            actor,
            "perceive_text",
            at_ns,
            None,
            None,
            format!(
                "symbol {} ({})",
                perceived.symbol,
                if perceived.novel { "new" } else { "known" }
            ),
        );
        if actor == Actor::Teacher {
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Tool,
                actor,
                at_ns,
                None,
                format!("perceive_text symbol {}", perceived.symbol),
            )?;
        }
        if let Some(root) = self.opened_from.clone() {
            self.text.save(&root.join(MODEL_SYMBOLS_FILE), at_ns)?;
        }
        self.memory.commit()?;
        Ok(Percept {
            symbol: perceived.symbol,
            novel: perceived.novel,
            exposures: perceived.exposures,
            surprise: 0.0,
            predicted_next: 0,
            predicted_probability: 0.0,
            correct: false,
            previous: self.passive.previous,
            belief_mode: self.passive.belief.argmax().0 as u16,
            episode_key: Vec::new(),
            trace_id: None,
            op_id: 0,
        })
    }

    /// `observe_passive`: one passive observation through the text model (§4.2).
    ///
    /// Requires the text model (`n_actions == 1`). The observation is learned
    /// into the likelihood only, recorded as an `EP02` stage-2 episode with
    /// `FLAG_PASSIVE`, and the affect loop is **not** advanced.
    pub fn observe_passive(&mut self, bytes: &[u8], actor: Actor) -> AgentResult<Percept> {
        self.authorize(actor, "observe_passive")?;
        if !self.text_enabled() {
            return Err(AgentError::TextDisabled);
        }
        let at_ns = self.memory.tick();
        let perceived = self.text.perceive(bytes, at_ns)?;
        self.text.check_capacity(perceived.symbol)?;
        // The raw bytes land in the iconic store when it is enabled, so the
        // episode can be audited back to what was actually seen (§4.2 step 6).
        let trace_id = self
            .memory
            .sense(memory_systems::Sense::Iconic, bytes, 0, at_ns)
            .ok()
            .map(|registration| registration.id);
        let learning = self.config.learning_config();
        let (mut percept, exported) = super::passive::observe(
            &mut self.model,
            &mut self.passive,
            self.evidence.as_ref(),
            &learning,
            perceived.symbol,
        )?;
        self.evidence = Some(exported);
        percept.novel = perceived.novel;
        percept.exposures = perceived.exposures;
        percept.trace_id = trace_id;
        let episode = passive_episode(
            percept.symbol,
            percept.previous,
            PASSIVE_STAGE,
            self.passive_trial,
            self.passive_step,
            at_ns,
            self.memory.current_epoch(),
            percept.trace_id,
            percept.surprise,
        );
        self.passive_step = self.passive_step.saturating_add(1);
        let key = self.memory.record(&episode)?;
        percept.episode_key = key;
        let envelope = self.metacognition.emit(
            actor,
            "observe_passive",
            at_ns,
            None,
            Some(percept.episode_key.clone()),
            format!(
                "symbol {} surprise {:.3} predicted {} ({})",
                percept.symbol,
                percept.surprise,
                percept.predicted_next,
                if percept.correct { "hit" } else { "miss" }
            ),
        );
        percept.op_id = envelope.op_id;
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::ObservePassive,
            actor,
            at_ns,
            Some(percept.episode_key.clone()),
            format!("observe_passive symbol {}", percept.symbol),
        )?;
        if let Some(root) = self.opened_from.clone() {
            self.text.save(&root.join(MODEL_SYMBOLS_FILE), at_ns)?;
        }
        self.memory.commit()?;
        Ok(percept)
    }

    /// Whether the model is the passive-text shape (one action).
    pub fn text_enabled(&self) -> bool {
        self.model.n_actions() == 1
    }

    // ================================================================ tools (§8)

    /// `recall_context`: the episodes of one `(stage, context)`, oldest first.
    pub fn recall_context(
        &mut self,
        stage: u8,
        context: &[u8],
        limit: usize,
        actor: Actor,
    ) -> AgentResult<Vec<Episode>> {
        self.authorize(actor, "recall_context")?;
        let at_ns = self.memory.tick();
        let episodes = self.memory.recall_context(stage, context, limit)?;
        self.log_recall(actor, RecallKind::Context, &episodes, at_ns)?;
        Ok(episodes)
    }

    /// The most recent episode of one `(stage, context)`.
    pub fn recall_latest(
        &mut self,
        stage: u8,
        context: &[u8],
        actor: Actor,
    ) -> AgentResult<Option<Episode>> {
        self.authorize(actor, "recall_context")?;
        let at_ns = self.memory.tick();
        let episode = self.memory.recall_latest(stage, context)?;
        let slice: Vec<Episode> = episode.iter().cloned().collect();
        self.log_recall(actor, RecallKind::Context, &slice, at_ns)?;
        Ok(episode)
    }

    /// `recall_recent`: the newest episodes of one stage, newest first.
    pub fn recall_recent(
        &mut self,
        stage: u8,
        limit: usize,
        actor: Actor,
    ) -> AgentResult<Vec<Episode>> {
        self.authorize(actor, "recall_context")?;
        let at_ns = self.memory.tick();
        let episodes = self.memory.recall_recent(stage, limit)?;
        self.log_recall(actor, RecallKind::Recent, &episodes, at_ns)?;
        Ok(episodes)
    }

    /// `recall_by_key`: the exact episode behind a key, tombstones excluded.
    pub fn recall_by_key(&mut self, key: &[u8], actor: Actor) -> AgentResult<Option<Episode>> {
        self.authorize(actor, "recall_by_key")?;
        let at_ns = self.memory.tick();
        let episode = self.memory.recall(key)?;
        let slice: Vec<Episode> = episode.iter().cloned().collect();
        self.log_recall(actor, RecallKind::Key, &slice, at_ns)?;
        Ok(episode)
    }

    fn log_recall(
        &mut self,
        actor: Actor,
        kind: RecallKind,
        episodes: &[Episode],
        at_ns: u64,
    ) -> AgentResult<()> {
        let count = u32::try_from(episodes.len()).unwrap_or(u32::MAX);
        let first = episodes.first().map(Episode::key);
        self.metacognition.emit(
            actor,
            match kind {
                RecallKind::Key => "recall_by_key",
                _ => "recall_context",
            },
            at_ns,
            None,
            first.clone(),
            format!("{count} episodes"),
        );
        // §3.3: teacher/metacognition/tool recalls ARE journaled; the baby's own
        // internal recalls are not (the episode's `recalled_key` records them).
        if actor != Actor::Baby {
            self.memory
                .journal_mut()
                .append(JournalEntry::RecallExternal {
                    kind,
                    count,
                    first,
                    at_ns,
                    actor,
                })?;
        }
        Ok(())
    }

    /// `memory_health`: a full, attributable health report (§3, §7, §8).
    pub fn memory_health(&mut self, actor: Actor) -> AgentResult<HealthReport> {
        self.authorize(actor, "memory_health")?;
        let at_ns = self.memory.tick();
        let stats = self.memory.stats();
        let semantics = self.memory.build_semantics()?;
        let layers = self.layers.digest();
        let report = HealthReport {
            at_ns,
            episodes: stats.episodes,
            journal_entries: stats.journal_entries,
            tombstones: stats.tombstones,
            epoch: stats.epoch,
            next_trial: stats.next_trial,
            semantic_cells: semantics.semantic_len(),
            procedural_cells: semantics.procedural_len(),
            semantic_actions: semantics.cell_len(),
            layers,
            config_digest: self.config.digest(),
            expected_precision: self.affect.expected,
            inferred_precision: self.affect.inferred,
            model_bytes: self.model.to_bytes().len(),
            evidence_mass: self
                .evidence
                .as_ref()
                .map_or(0.0, LearningEvidence::total_mass),
            evidence_rows: self.evidence.as_ref().map_or(0, LearningEvidence::rows),
            evidence_nnz: self.evidence.as_ref().map_or(0, LearningEvidence::nnz),
            exact_open: self.report.exact,
            clamp_events: self.report.clamp_events,
            halted: self.metacognition.halted().map(|reason| reason.code()),
            symbols: self.text.symbol_count(),
            persistent: stats.persistent,
        };
        self.metacognition.emit(
            actor,
            "memory_health",
            at_ns,
            None,
            None,
            format!(
                "{} episodes, {} journal entries, epoch {}",
                report.episodes, report.journal_entries, report.epoch
            ),
        );
        Ok(report)
    }

    /// `checkpoint`: write every artifact (§6.1) and journal the marker.
    pub fn checkpoint(&mut self, dir: &Path, actor: Actor) -> AgentResult<UnifiedCheckpoint> {
        self.authorize(actor, "checkpoint")?;
        let manifest_path = dir.join(super::checkpoint::CHECKPOINT_MANIFEST_FILE);
        if manifest_path.exists() {
            std::fs::remove_file(&manifest_path)?;
        }
        let at_ns = self.memory.tick();
        if !self.memory.journal_entries().iter().any(|entry| matches!(entry,
            JournalEntry::OpMarker { summary, .. } if summary.starts_with("readiness-state:") || summary.starts_with("readiness-prediction:")
        )) {
            Metacognition::journal_marker(self.memory.journal_mut(), OpMarkerKind::Checkpoint,
                Actor::Metacognition, at_ns, None, "readiness-state:v1:initialized")?;
        }
        self.layers.export_to(&dir.join("layers"))?;
        let emotion = Some(self.affect.snapshot(self.config.eta, self.config.coupling));
        let snapshot = self.snapshot_now();
        let checkpoint = UnifiedCheckpoint::capture(
            self.model.to_bytes(),
            self.evidence.as_ref(),
            emotion,
            snapshot,
            Some(dir.to_path_buf()),
            &self.config,
        )?;
        checkpoint.write(dir, Some(&mut self.memory))?;
        // A checkpoint is the **whole mind** (§6.1), so the notebook travels with
        // it: episodes, journal, manifest, and the optional trace store are
        // exported into the same directory that `resume` reopens. Without this a
        // resumed agent would have the model and the affect loop but an empty
        // notebook, which is not what §6.1 composes.
        if self.text.symbol_count() > 0 {
            self.text.save(&dir.join(MODEL_SYMBOLS_FILE), at_ns)?;
        } else {
            match std::fs::remove_file(dir.join(MODEL_SYMBOLS_FILE)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        self.metacognition.emit(
            actor,
            "checkpoint",
            at_ns,
            None,
            None,
            format!("artifacts under {}", dir.display()),
        );
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Checkpoint,
            Actor::Metacognition,
            at_ns,
            None,
            if self.action_gate_open {
                "action-gate:v1:open"
            } else {
                "action-gate:v1:closed:checkpoint"
            },
        )?;
        let runtime_state = format!(
            "runtime-state:v1:{}:{}:{}",
            self.metacognition.next_op_id(),
            self.report.clamp_events,
            u8::from(self.metacognition.halted().is_some()),
        );
        let state_at = self.memory.now_ns();
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Checkpoint,
            Actor::Metacognition,
            state_at,
            None,
            runtime_state,
        )?;
        self.memory.commit()?;
        self.memory.export_to(dir)?;
        if self.memory.stats().stored_traces == 0 {
            let traces = dir
                .join(crate::memory::MEMORY_DIR)
                .join(crate::memory::TRACES_FILE);
            match std::fs::remove_file(traces) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        #[cfg(test)]
        if self.checkpoint_fault == Some(CheckpointFault::Before) {
            return Err(std::io::Error::other("injected before marker").into());
        }
        #[cfg(test)]
        if self.checkpoint_fault == Some(CheckpointFault::During) {
            std::fs::write(&manifest_path, b"interrupted checkpoint marker")?;
            return Err(std::io::Error::other("injected during marker").into());
        }
        write_checkpoint_manifest(dir)?;
        #[cfg(test)]
        if self.checkpoint_fault == Some(CheckpointFault::After) {
            return Err(std::io::Error::other("injected after marker").into());
        }
        Ok(checkpoint)
    }

    /// Restores this runtime in place through the frozen `resume` tool door.
    pub fn resume_in_place(
        &mut self,
        dir: &Path,
        allow_config_change: bool,
        actor: Actor,
    ) -> AgentResult<bool> {
        self.authorize(actor, "resume")?;
        let config = self.config;
        let layer_root = dir.join("layers");
        // The sensory layer owns an exclusive file lock. When resuming in place
        // from the same checkpoint root, park this runtime's layer handle before
        // validating/reopening its replacement; restore it if the resume fails.
        let release_layers = self.layers.root_path() == Some(layer_root.as_path());
        let parked_layers = if release_layers {
            let placeholder = MemoryLayers::volatile()?;
            Some(std::mem::replace(&mut self.layers, placeholder))
        } else {
            None
        };
        drop(parked_layers);
        let mut replacement = match Self::resume(dir, config, allow_config_change) {
            Ok(agent) => agent,
            Err(error) => {
                if release_layers {
                    self.layers = MemoryLayers::open(&layer_root)?;
                }
                if !matches!(error, AgentError::ConfigMismatch { .. }) {
                    self.metacognition
                        .halt_corruption("checkpoint", error.code());
                }
                return Err(error);
            }
        };
        let exact = replacement.open_report().exact;
        let _ = replacement.resume_report(actor)?;
        let at_ns = replacement.memory.now_ns();
        Metacognition::journal_marker(
            replacement.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            format!("resume exact={exact}"),
        )?;
        replacement.memory.commit()?;
        *self = replacement;
        Ok(exact)
    }

    /// `resume`: reports what the lazy restore will apply at the first step.
    pub fn resume_report(&mut self, actor: Actor) -> AgentResult<bool> {
        self.authorize(actor, "resume")?;
        let at_ns = self.memory.tick();
        let pending = self.restore_pending;
        self.metacognition.emit(
            actor,
            "resume",
            at_ns,
            None,
            None,
            if pending {
                "engine snapshot pending the first step".to_owned()
            } else {
                "no engine snapshot to apply".to_owned()
            },
        );
        Ok(pending)
    }

    /// `reinforce` (metacognition only): the §5.2 procedure on a recorded episode.
    pub fn reinforce(&mut self, key: &[u8], comfort: i16, actor: Actor) -> AgentResult<f64> {
        self.authorize(actor, "reinforce")?;
        self.require_action_gate("reinforce")?;
        let episode = self
            .memory
            .recall(key)?
            .ok_or_else(|| AgentError::RestoreMismatch {
                detail: format!(
                    "no live episode behind key {}",
                    crate::memory::hex_encode(key)
                ),
            })?;
        let step = StepReport {
            stage: episode.stage,
            trial: episode.trial,
            step: episode.step,
            at_ns: episode.at_ns,
            observation: 0,
            action: episode.action,
            world_outcome: 0,
            rewarded: episode.success,
            teacher: None,
            reinforcement: None,
            expected_precision: episode.expected_precision,
            inferred_precision: episode.inferred_precision,
            valence: episode.valence,
            charge: episode.charge,
            log_evidence: 0.0,
            episode_key: key.to_vec(),
        };
        self.signal_teacher(comfort, &step)
    }

    /// Schema adapter for `forget`: the tombstone reason enum stays unchanged
    /// while the tool's requested reason is retained in an attributable marker.
    pub fn forget_with_reason(
        &mut self,
        key: &[u8],
        reason: &str,
        actor: Actor,
    ) -> AgentResult<bool> {
        if !matches!(reason, "User" | "Cap" | "TeacherRequest") {
            return Err(AgentError::Model("invalid forget reason".into()));
        }
        self.authorize(actor, "forget")?;
        let removed = self.forget(key, actor)?;
        if removed {
            let at_ns = self.memory.now_ns();
            Metacognition::journal_marker(
                self.memory.journal_mut(),
                OpMarkerKind::Tool,
                actor,
                at_ns,
                Some(key.to_vec()),
                format!("forget reason={reason}; tombstone reason remains User"),
            )?;
            self.memory.commit()?;
        }
        Ok(removed)
    }

    /// `forget` (metacognition only): journaled tombstone (§3.3).
    pub fn forget(&mut self, key: &[u8], actor: Actor) -> AgentResult<bool> {
        self.authorize(actor, "forget")?;
        self.require_action_gate("forget")?;
        let at_ns = self.memory.tick();
        let removed = self.memory.forget_as(key, TombstoneReason::User, actor)?;
        self.metacognition.emit(
            actor,
            "forget",
            at_ns,
            None,
            Some(key.to_vec()),
            if removed { "tombstoned" } else { "absent" },
        );
        if removed {
            let _ = self
                .layers
                .forget(memory_systems::ExplicitKind::Episodic, key, at_ns);
        }
        self.memory.commit()?;
        Ok(removed)
    }

    /// `replay` (metacognition only): re-absorb the live notebook, journaled.
    ///
    /// Replay re-learns each live episode in recording order with the current
    /// model and writes one `Replay`-actor review per episode (§3.3). It invents
    /// no experience: the episodes are the ones already recorded.
    pub fn replay(&mut self, actor: Actor) -> AgentResult<usize> {
        self.authorize(actor, "replay")?;
        self.require_action_gate("replay")?;
        let at_ns = self.memory.tick();
        let episodes = self.memory.all_episodes();
        let config = self.config.learning_config();
        let mut count = 0;
        for episode in &episodes {
            let observation = parse_symbol(&episode.observation);
            let action = usize::from(episode.action);
            if observation >= self.model.n_observations() || action >= self.model.n_actions() {
                continue;
            }
            {
                // Replay is a *perceptual* re-absorption: the episode's
                // observation is filtered against the prior exactly as the
                // lesson did, and the resulting posterior is the source state
                // for the transition update. Using the bare initial prior as
                // the source state would re-learn `A` from a belief that never
                // saw the observation.
                let mut learner = Learner::with_config(&mut self.model, config)?;
                if let Some(evidence) = &self.evidence {
                    learner.restore_evidence(evidence)?;
                }
                let prior = learner.model().initial();
                learner.update_likelihood(&prior, observation)?;
                let filtered = perceive::filter_step(learner.model(), &prior, action, observation)?;
                learner.update_transition(&prior, action, &filtered.posterior)?;
                let exported = learner.export_evidence();
                learner.flush()?;
                self.evidence = Some(exported);
            }
            // `review_as` journals the review, so the replay's own credit is
            // auditable (§3.3).
            self.memory
                .review_as(&episode.key(), at_ns, Actor::Replay)?;
            count += 1;
        }
        self.metacognition.emit(
            actor,
            "replay",
            at_ns,
            None,
            None,
            format!("{count} episodes"),
        );
        Metacognition::journal_marker(
            self.memory.journal_mut(),
            OpMarkerKind::Tool,
            actor,
            at_ns,
            None,
            format!("replay {count} episodes"),
        )?;
        self.memory.commit()?;
        Ok(count)
    }

    /// A teacher's denied attempt: structured error **and** a journaled attempt.
    pub fn journal_denial(
        &mut self,
        actor: Actor,
        tool: &str,
        error: &AgentError,
    ) -> AgentResult<()> {
        let at_ns = self.memory.now_ns();
        let operation = match tool {
            "perceive_text" => "perceive_text",
            "observe_passive" => "observe_passive",
            "run_lesson" => "run_lesson",
            "signal_teacher" => "signal_teacher",
            "request_probe" => "request_probe",
            "recall_context" => "recall_context",
            "recall_by_key" => "recall_by_key",
            "memory_health" => "memory_health",
            "checkpoint" => "checkpoint",
            "resume" => "resume",
            "reinforce" => "reinforce",
            "forget" => "forget",
            "replay" => "replay",
            _ => "unknown_tool",
        };
        let envelope = self.metacognition.emit(
            actor,
            operation,
            at_ns,
            None,
            None,
            format!("permission denied ({})", error.code()),
        );
        Metacognition::journal_denied(
            self.memory.journal_mut(),
            at_ns,
            actor,
            tool,
            &format!("{} op {}", error.code(), envelope.op_id),
        )
    }

    /// Enforces the §8 table.
    pub fn authorize(&self, actor: Actor, tool: &str) -> AgentResult<()> {
        self.metacognition.authorize(actor, tool)
    }

    // ================================================================ internals

    /// The `ESNP` image of the agent's episode state.
    ///
    /// Only what `ESNP` is defined to carry (§6.2): belief, previous action, log
    /// evidence, step counter, both RNG streams, and the mirrored `eta`.
    /// `continuous`/`γ̄`/`γ̂` are **not** here — they live in `EMST`.
    fn snapshot_now(&mut self) -> Option<EpisodeSnapshot> {
        let eta = self.config.eta;
        // Preference: the lesson engine's own snapshot (a step has been taken),
        // then the passive channel's held belief. One file, one running state —
        // an agent is one of the two at a time in practice, and ESNP records
        // whichever is live.
        if let Some(engine) = &self.pending_snapshot {
            return Some(EpisodeSnapshot {
                belief: engine.belief.clone(),
                prev_action: engine.prev_action,
                log_evidence: engine.log_evidence,
                steps: engine.steps,
                engine_rng: engine.rng,
                env_rng: self.env_rng,
                eta,
            });
        }
        Some(EpisodeSnapshot {
            belief: self.passive.belief.clone(),
            prev_action: None,
            log_evidence: 0.0,
            steps: self.passive.observations,
            engine_rng: 0,
            env_rng: self.env_rng,
            eta,
        })
    }

    /// The world's observation for one step of one stage (the lesson's
    /// deterministic curriculum: stage 0 cycles the vowel worlds, stage 1 cycles
    /// the word worlds onto the same observation space).
    fn environment_observation(&self, stage: u8, step: u32) -> u16 {
        let modulus = u32::try_from(self.model.n_observations().max(1)).unwrap_or(1);
        u16::try_from((u32::from(stage) * 2 + step) % modulus).unwrap_or(0)
    }

    /// The world's outcome for one action (deterministic under the seed, so a
    /// lesson is reproducible).
    fn lesson_world(&self, stage: u8, action: u16, step: u32) -> u16 {
        let modulus = u32::try_from(self.model.n_actions().max(1)).unwrap_or(1);
        let target = (u32::from(stage) + step) % modulus;
        if u32::from(action) == target {
            correct_outcome(stage)
        } else {
            1 - correct_outcome(stage)
        }
    }
}

/// The health report `memory_health` returns (§3, §7, §8).
#[derive(Clone, Debug, PartialEq)]
pub struct HealthReport {
    /// The instant of the report.
    pub at_ns: u64,
    /// Live episodes.
    pub episodes: usize,
    /// Journal records.
    pub journal_entries: usize,
    /// Tombstones.
    pub tombstones: usize,
    /// The memory epoch.
    pub epoch: u64,
    /// The durable trial cursor.
    pub next_trial: u64,
    /// Distinct `(stage, context)` cells in the derived fold.
    pub semantic_cells: usize,
    /// Contexts holding a successful action.
    pub procedural_cells: usize,
    /// Distinct `(stage, context, action)` cells.
    pub semantic_actions: usize,
    /// The layer kinds' counts.
    pub layers: LayerDigest,
    /// The active configuration digest.
    pub config_digest: u64,
    /// `γ̄` now.
    pub expected_precision: f64,
    /// `γ̂` now.
    pub inferred_precision: f64,
    /// The model artifact size.
    pub model_bytes: usize,
    /// Evidence total mass (`0.0` before evidence exists).
    pub evidence_mass: f64,
    /// Evidence rows (`0` before evidence exists).
    pub evidence_rows: usize,
    /// Evidence non-zeros (`0` before evidence exists).
    pub evidence_nnz: usize,
    /// Whether the session opened exactly.
    pub exact_open: bool,
    /// γ̂ clamp-saturation events the supervisor has observed (§7).
    pub clamp_events: u64,
    /// The halt code, if halted.
    pub halted: Option<&'static str>,
    /// Discovered text symbols.
    pub symbols: usize,
    /// Whether the stores are on disk.
    pub persistent: bool,
}

/// The lesson's model: 4 states, 3 actions, 4 observations (design §2).
///
/// `A` is identity-dominant with a small uniform leak (`LESSON_LIKELIHOOD_NOISE`),
/// `B` advances the state one step of the cycle for every action, `C`/`D` are
/// uniform, and `E` starts uniform over the three actions.
///
/// Both details are load-bearing, not decoration:
///
/// * `B` **cycles**, because the curriculum's observation advances with the step
///   (`(2·stage + step) mod 4`). An identity `B` would hold the belief on the
///   first state while the world moved on, and the second step would carry zero
///   likelihood (`ZeroLikelihoodEvidence`).
/// * `A` **leaks**, because the belief carried across a resume (or across two
///   `run_lesson` calls, which restart the step counter at 0) can legitimately be
///   anywhere when the next observation arrives. A pure identity `A` would make
///   that a hard zero; the leak keeps surprise finite and learning well-defined
///   while leaving the diagonally-dominant row the thing that gets learned.
pub fn lesson_model() -> AgentResult<SparseGenerativeModel> {
    let n = 4usize;
    let u = 3usize;
    let leak = 0.02;
    let share = leak / (n - 1) as f64;
    let likelihood = LikelihoodFactor::from_rows(
        n,
        n,
        n,
        (0..n)
            .map(|state| {
                (0..n)
                    .map(|observation| {
                        (
                            observation,
                            if observation == state {
                                1.0 - leak
                            } else {
                                share
                            },
                        )
                    })
                    .collect()
            })
            .collect(),
    )?;
    // One kernel per action, each advancing the state by one step of the cycle.
    let shift: Vec<Vec<Vec<(usize, f64)>>> = (0..u)
        .map(|_| (0..n).map(|state| vec![((state + 1) % n, 1.0)]).collect())
        .collect();
    let transitions = TransitionFactor::from_action_rows(n, 1, shift)?;
    let preferences = PreferenceFactor::uniform(n)?;
    let initial = InitialStateFactor::uniform(n)?;
    let habits = HabitFactor::uniform(u, u)?;
    Ok(SparseGenerativeModel::new(
        likelihood,
        transitions,
        preferences,
        initial,
        habits,
    )?)
}

/// The observation that counts as the world's "correct" outcome for a stage.
fn correct_outcome(stage: u8) -> u16 {
    u16::from(stage % 2)
}

/// The episode context the lesson records: which stage, at a readable fixed
/// width, so the derived fold's `(stage, context, action)` cells are stable.
fn context_bytes(stage: u8) -> Vec<u8> {
    format!("lesson:L/stage{stage:02}").into_bytes()
}

/// Normalises an action tally into the realised action distribution.
fn normalise_tally(tally: &[u64]) -> Vec<f64> {
    let total: u64 = tally.iter().sum();
    tally
        .iter()
        .map(|count| {
            if total == 0 {
                0.0
            } else {
                *count as f64 / total as f64
            }
        })
        .collect()
}

/// Folds `more` into a running per-action mean of `blocks` blocks.
///
/// `reference` starts empty (or as an existing mean) and becomes the pooled
/// mean of the blocks it has been given; `blocks` is the number of blocks the
/// mean currently covers (including the one being added).
fn combine_probe_profile(reference: &mut Vec<f64>, more: &[f64], blocks: usize) {
    if more.is_empty() {
        return;
    }
    if reference.is_empty() {
        reference.extend_from_slice(more);
        return;
    }
    let blocks = blocks.max(1) as f64;
    for (slot, value) in reference.iter_mut().zip(more.iter()) {
        *slot = (*slot * (blocks - 1.0) + value) / blocks;
    }
}

/// The action a teaching block's judgements comforted, if any (§5.3's gate
/// target): the last action a `+1` judgement named, in recorded order.
fn teacher_signal_target(steps: &[StepReport]) -> Option<u16> {
    steps
        .iter()
        .rev()
        .find(|step| step.teacher.is_some_and(|comfort| comfort > 0))
        .map(|step| step.action)
}

/// The symbol a passive episode recorded, when its field is a symbol id.
fn last_symbol(bytes: &[u8]) -> Option<u16> {
    let value = parse_symbol(bytes);
    u16::try_from(value).ok()
}

/// Parses a decimal symbol id out of an episode field, saturating on garbage.
fn parse_symbol(bytes: &[u8]) -> usize {
    bytes.iter().fold(0usize, |acc, byte| {
        if byte.is_ascii_digit() {
            acc.saturating_mul(10)
                .saturating_add(usize::from(byte - b'0'))
        } else {
            acc
        }
    })
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let value = *byte;
        out.push(HEX[usize::from(value >> 4)] as char);
        out.push(HEX[usize::from(value & 0x0f)] as char);
    }
    out
}

fn base64url_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        output.push(ALPHABET[usize::from(first >> 2)] as char);
        let second = if chunk.len() > 1 { chunk[1] } else { 0 };
        output.push(ALPHABET[usize::from(((first & 0x03) << 4) | (second >> 4))] as char);
        if chunk.len() > 1 {
            let third = if chunk.len() > 2 { chunk[2] } else { 0 };
            output.push(ALPHABET[usize::from(((second & 0x0f) << 2) | (third >> 6))] as char);
        }
        if chunk.len() > 2 {
            output.push(ALPHABET[usize::from(chunk[2] & 0x3f)] as char);
        }
    }
    output
}

fn base64url_decode(value: &str) -> AgentResult<Vec<u8>> {
    if value.len() % 4 == 1 {
        return Err(AgentError::RestoreMismatch {
            detail: "malformed base64url journal field".into(),
        });
    }
    let mut output = Vec::with_capacity(value.len() * 3 / 4);
    let mut buffer = 0_u32;
    let mut bits = 0_u8;
    for byte in value.bytes() {
        let digit = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => {
                return Err(AgentError::RestoreMismatch {
                    detail: "malformed base64url journal field".into(),
                });
            }
        };
        buffer = (buffer << 6) | u32::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((buffer >> bits) as u8);
            buffer &= (1_u32 << bits) - 1;
        }
    }
    if buffer != 0 {
        return Err(AgentError::RestoreMismatch {
            detail: "nonzero trailing base64url bits".into(),
        });
    }
    Ok(output)
}

fn decode_hex(value: &str) -> AgentResult<Vec<u8>> {
    if !value.len().is_multiple_of(2) {
        return Err(AgentError::RestoreMismatch {
            detail: "odd-length hex journal field".into(),
        });
    }
    let raw = value.as_bytes();
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    for index in (0..raw.len()).step_by(2) {
        let high = decode_hex_digit(raw[index])?;
        let low = decode_hex_digit(raw[index + 1])?;
        bytes.push((high << 4) | low);
    }
    Ok(bytes)
}

fn decode_hex_digit(value: u8) -> AgentResult<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        b'A'..=b'F' => Ok(value - b'A' + 10),
        _ => Err(AgentError::RestoreMismatch {
            detail: "invalid hex journal field".into(),
        }),
    }
}

fn validate_event_diagnostic(summary: &str, prefix: &str, expected: &str) -> AgentResult<()> {
    let rest = summary
        .strip_prefix(prefix)
        .ok_or_else(|| AgentError::RestoreMismatch {
            detail: "malformed event diagnostic".into(),
        })?;
    let mut fields = rest.split(':');
    parse_hex_u64(fields.next().unwrap_or_default())?;
    if fields.next() != Some(expected) || fields.next().is_some() {
        return Err(AgentError::RestoreMismatch {
            detail: "malformed event diagnostic payload".into(),
        });
    }
    Ok(())
}

fn parse_hex_u64(value: &str) -> AgentResult<u64> {
    u64::from_str_radix(value, 16).map_err(|_| AgentError::RestoreMismatch {
        detail: "malformed hexadecimal journal integer".into(),
    })
}
fn parse_bits(value: &str) -> AgentResult<f64> {
    Ok(f64::from_bits(parse_hex_u64(value)?))
}
fn parse_bool_digit(value: &str) -> AgentResult<bool> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(AgentError::RestoreMismatch {
            detail: "malformed boolean journal field".into(),
        }),
    }
}

fn encode_c7_config_marker(config: &TeacherReliabilityConfig) -> String {
    format!(
        "teacher-c7-config:v2:{:016x}:{}:{}:{}:{}",
        config.error_rate.to_bits(),
        config.sample_count,
        u8::from(config.supplies_confidence),
        u8::from(config.default_tau_opt_in),
        base64url_encode(config.provenance.as_bytes())
    )
}
fn decode_c7_config(rest: &str) -> AgentResult<TeacherReliabilityConfig> {
    let mut fields = rest.split(':');
    let error_rate = parse_bits(fields.next().unwrap_or_default())?;
    let sample_count = fields
        .next()
        .unwrap_or_default()
        .parse::<u64>()
        .map_err(|_| AgentError::RestoreMismatch {
            detail: "malformed C7 sample count".into(),
        })?;
    let supplies_confidence = parse_bool_digit(fields.next().unwrap_or_default())?;
    let default_tau_opt_in = parse_bool_digit(fields.next().unwrap_or_default())?;
    let provenance = String::from_utf8(base64url_decode(fields.next().unwrap_or_default())?)
        .map_err(|_| AgentError::RestoreMismatch {
            detail: "C7 provenance is not UTF-8".into(),
        })?;
    if fields.next().is_some() {
        return Err(AgentError::RestoreMismatch {
            detail: "trailing C7 config marker fields".into(),
        });
    }
    let config = TeacherReliabilityConfig {
        error_rate,
        sample_count,
        provenance,
        supplies_confidence,
        default_tau_opt_in,
    };
    config
        .validate()
        .map_err(|error| AgentError::RestoreMismatch {
            detail: format!("invalid persisted C7 config: {error}"),
        })?;
    Ok(config)
}
fn encode_prediction_marker(record: &super::readiness::PredictionRecord) -> String {
    format!(
        "readiness-prediction:v2:{}:{}:{}:{:016x}:{:016x}:{}:{}",
        record.stage,
        record.action,
        u8::from(record.positive),
        record.score.to_bits(),
        record.c6_margin.to_bits(),
        record.version,
        record.ordinal
    )
}
fn decode_prediction_marker(rest: &str) -> AgentResult<super::readiness::PredictionRecord> {
    let mut fields = rest.split(':');
    let stage = fields
        .next()
        .and_then(|x| x.parse::<u8>().ok())
        .ok_or_else(|| AgentError::RestoreMismatch {
            detail: "malformed prediction stage".into(),
        })?;
    let action = fields
        .next()
        .and_then(|x| x.parse::<u16>().ok())
        .ok_or_else(|| AgentError::RestoreMismatch {
            detail: "malformed prediction action".into(),
        })?;
    let positive = parse_bool_digit(fields.next().unwrap_or_default())?;
    let score = parse_bits(fields.next().unwrap_or_default())?;
    let c6_margin = parse_bits(fields.next().unwrap_or_default())?;
    let version = fields
        .next()
        .and_then(|x| x.parse::<u32>().ok())
        .ok_or_else(|| AgentError::RestoreMismatch {
            detail: "malformed prediction version".into(),
        })?;
    let ordinal = fields
        .next()
        .and_then(|x| x.parse::<u64>().ok())
        .ok_or_else(|| AgentError::RestoreMismatch {
            detail: "malformed prediction ordinal".into(),
        })?;
    if fields.next().is_some()
        || !score.is_finite()
        || !(0.0..=1.0).contains(&score)
        || !c6_margin.is_finite()
        || c6_margin < 0.0
        || (positive != (score > 0.5))
        || version != 1
    {
        return Err(AgentError::RestoreMismatch {
            detail: "invalid prediction marker".into(),
        });
    }
    Ok(super::readiness::PredictionRecord {
        stage,
        action,
        positive,
        score,
        c6_margin,
        version,
        ordinal,
    })
}
fn encode_c7_arrival_marker(event_id: u64, positive: bool, margin: f64, epoch: u64) -> String {
    format!(
        "teacher-c7-arrival:v2:{event_id:016x}:{}:{:016x}:{epoch:016x}",
        u8::from(positive),
        margin.to_bits()
    )
}
fn decode_c7_arrival(rest: &str) -> AgentResult<(u64, bool, f64, u64)> {
    let mut fields = rest.split(':');
    let id = parse_hex_u64(fields.next().unwrap_or_default())?;
    let positive = parse_bool_digit(fields.next().unwrap_or_default())?;
    let margin = parse_bits(fields.next().unwrap_or_default())?;
    let epoch = parse_hex_u64(fields.next().unwrap_or_default())?;
    if fields.next().is_some() || !margin.is_finite() || margin < 0.0 {
        return Err(AgentError::RestoreMismatch {
            detail: "invalid C7 arrival marker".into(),
        });
    }
    Ok((id, positive, margin, epoch))
}

fn action_gate_allows(ai_allowed: bool, emotion_allowed: bool, meta_allowed: bool) -> bool {
    ai_allowed && emotion_allowed && meta_allowed
}

fn validate_config(config: &UnifiedConfig) -> AgentResult<()> {
    config
        .validate()
        .map_err(|detail| AgentError::Model(format!("invalid unified configuration: {detail}")))
}

/// The engine configuration the lesson uses, built **explicitly** from
/// `UnifiedConfig` (design §2: never a crate default).
pub fn lesson_engine_config(config: &UnifiedConfig) -> EngineConfig {
    config.engine_config()
}

/// The lesson's learning configuration, explicitly (design §2).
pub fn lesson_learning_config(config: &UnifiedConfig) -> LearningConfig {
    config.learning_config()
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CheckpointFault {
    Before,
    During,
    After,
}
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IntentFault {
    Teacher,
    Placement,
}

#[cfg(test)]
mod gate_checkpoint_tests {
    use super::*;
    use crate::interconnect::PreviewWork;

    /// Every measured proposal reports a real step, never a journal replay.
    fn assert_work_reported(work: PreviewWork, what: &str) {
        assert!(work.engine_steps >= 1, "{what}: no engine step counted");
        assert_eq!(
            work.replayed_frames, 0,
            "{what}: a proposal must not replay the journal"
        );
        assert!(
            work.total() > 1,
            "{what}: only {} counted units reported",
            work.total()
        );
    }

    #[test]
    fn checkpoint_actual_write_failures_are_never_mixed_exact_states() {
        for fault in [
            CheckpointFault::Before,
            CheckpointFault::During,
            CheckpointFault::After,
        ] {
            let root = std::env::temp_dir().join(format!(
                "soul-checkpoint-fault-{}-{fault:?}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            let mut agent = UnifiedAgent::new().unwrap();
            agent.prepare_step(0, 0, 0).unwrap();
            agent.checkpoint_fault = Some(fault);
            assert!(agent.checkpoint(&root, Actor::Metacognition).is_err());
            drop(agent);
            let resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false);
            match (fault, resumed) {
                (CheckpointFault::After, Ok(agent)) => assert!(agent.open_report().exact),
                (CheckpointFault::After, Err(error)) => {
                    panic!("completed marker should reopen: {error}")
                }
                (_, Ok(agent)) => assert!(!agent.open_report().exact),
                (_, Err(_)) => {}
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn actual_teacher_and_placement_intent_failures_refuse_resume() {
        for fault in [IntentFault::Teacher, IntentFault::Placement] {
            let root = std::env::temp_dir().join(format!(
                "soul-intent-fault-{}-{fault:?}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            let mut agent = UnifiedAgent::new().unwrap();
            let pending = agent.prepare_step(0, 0, 0).unwrap();
            agent.intent_fault = Some(fault);
            let result = match fault {
                IntentFault::Teacher => agent.signal_teacher(1, &pending.step).map(|_| ()),
                IntentFault::Placement => agent.place_teacher_knowledge(
                    Actor::Teacher,
                    super::super::placement::TeacherPlacementRequest {
                        kind: super::super::placement::PlacementKind::Fact,
                        key: b"key".to_vec(),
                        value: b"value".to_vec(),
                    },
                ),
            };
            assert!(result.is_err());
            agent.checkpoint(&root, Actor::Metacognition).unwrap();
            drop(agent);
            assert!(matches!(
                UnifiedAgent::resume(&root, UnifiedConfig::default(), false),
                Err(AgentError::RestoreMismatch { .. })
            ));
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn each_proposal_channel_can_veto_the_precommit_gate() {
        assert!(action_gate_allows(true, true, true));
        assert!(!action_gate_allows(false, true, true));
        assert!(!action_gate_allows(true, false, true));
        assert!(!action_gate_allows(true, true, false));
    }

    #[test]
    fn c7_margin_survives_readiness_pending_eviction_in_the_keyed_journal() {
        let mut agent = UnifiedAgent::new().unwrap();
        let pending = agent.prepare_step(0, 0, 0).unwrap();
        let key = pending.step.episode_key.clone();
        let margin = agent.predictor.prediction(&key).unwrap().c6_margin;
        for index in 0_u64..4097 {
            agent
                .predictor
                .capture(index.to_be_bytes().to_vec(), 0, 0, 0.1);
        }
        assert!(agent.pending_prediction(&key).is_none());
        assert_eq!(agent.captured_c6_margin(&key).unwrap(), Some(margin));
    }

    #[test]
    fn actual_staged_action_gate_rejects_ai_emotion_and_both_c9_vetoes_without_publication() {
        for fault in [
            ProposalGateFault::Ai,
            ProposalGateFault::Emotion,
            ProposalGateFault::C9Stop,
            ProposalGateFault::C9Continue,
        ] {
            let mut agent = UnifiedAgent::new().unwrap();
            agent.proposal_gate_fault = Some(fault);
            let factors = agent.model_weights();
            let evidence = format!("{:?}", agent.evidence);
            let affect = agent.affect;
            let snapshot = format!("{:?}", agent.pending_snapshot);
            let rng = agent.env_rng;
            let episodes = agent.memory.stats().episodes;
            let layers = agent.layers.digest();
            let c1 = agent.interconnect.epoch();
            let forwarded = agent.metacognition.engine_stepped_count();
            let journal = agent.journal().len();
            assert!(matches!(
                agent.prepare_step(0, 0, 0),
                Err(AgentError::ActionGated)
            ));
            assert_eq!(agent.model_weights(), factors);
            assert_eq!(format!("{:?}", agent.evidence), evidence);
            assert_eq!(agent.affect, affect);
            assert_eq!(format!("{:?}", agent.pending_snapshot), snapshot);
            assert_eq!(agent.env_rng, rng);
            assert_eq!(agent.memory.stats().episodes, episodes);
            assert_eq!(agent.layers.digest(), layers);
            assert_eq!(agent.interconnect.epoch(), c1);
            assert_eq!(agent.metacognition.engine_stepped_count(), forwarded);
            assert_eq!(agent.journal().len(), journal + 1);
            assert!(!agent.action_gate_open);
        }
    }

    #[test]
    fn staged_gate_refusals_are_exercised_through_probe_and_lesson_callback_paths() {
        let mut probe = UnifiedAgent::new().unwrap();
        probe.proposal_gate_fault = Some(ProposalGateFault::Emotion);
        assert!(matches!(
            probe.request_probe(0, 1, Actor::Teacher),
            Err(AgentError::ActionGated)
        ));
        assert_eq!(probe.memory.stats().episodes, 0);
        assert_eq!(probe.interconnect.epoch(), 0);

        let mut lesson = UnifiedAgent::new().unwrap();
        lesson.proposal_gate_fault = Some(ProposalGateFault::C9Stop);
        lesson.proposal_gate_fault_after = lesson.config.probe_steps as usize;
        let callback_invoked = std::cell::Cell::new(false);
        assert!(matches!(
            lesson.run_lesson_with(0, 1, 1, |_, _, _| {
                callback_invoked.set(true);
                Some(1)
            }),
            Err(AgentError::ActionGated)
        ));
        assert!(!callback_invoked.get());
        assert_eq!(
            lesson.memory.stats().episodes,
            usize::try_from(lesson.config.probe_steps).unwrap()
        );
        assert!(!lesson.action_gate_open);
    }

    #[test]
    fn each_gate_fault_is_rejected_through_probe_callback_and_json_lesson() {
        fn assert_authoritative_state_eq(actual: &UnifiedAgent, expected: &UnifiedAgent) {
            assert_eq!(actual.model_weights(), expected.model_weights());
            assert_eq!(
                format!("{:?}", actual.evidence),
                format!("{:?}", expected.evidence)
            );
            assert_eq!(actual.affect, expected.affect);
            assert_eq!(
                format!("{:?}", actual.pending_snapshot),
                format!("{:?}", expected.pending_snapshot)
            );
            assert_eq!(actual.env_rng, expected.env_rng);
            assert_eq!(
                actual.memory.stats().episodes,
                expected.memory.stats().episodes
            );
            assert_eq!(actual.layers.digest(), expected.layers.digest());
            assert_eq!(actual.interconnect.epoch(), expected.interconnect.epoch());
            assert_eq!(
                actual.metacognition.engine_stepped_count(),
                expected.metacognition.engine_stepped_count()
            );
        }

        for fault in [
            ProposalGateFault::Ai,
            ProposalGateFault::Emotion,
            ProposalGateFault::C9Stop,
            ProposalGateFault::C9Continue,
        ] {
            let mut probe = UnifiedAgent::new().unwrap();
            probe.proposal_gate_fault = Some(fault);
            assert!(matches!(
                probe.request_probe(0, 1, Actor::Teacher),
                Err(AgentError::ActionGated)
            ));
            assert_eq!(probe.memory.stats().episodes, 0);
            assert_eq!(probe.interconnect.epoch(), 0);
            assert!(!probe.action_gate_open);
            assert_authoritative_state_eq(&probe, &UnifiedAgent::new().unwrap());

            let mut baseline = UnifiedAgent::new().unwrap();
            baseline.config.probe_steps = 2;
            baseline.request_probe(0, 2, Actor::Teacher).unwrap();

            let mut callback = UnifiedAgent::new().unwrap();
            callback.config.probe_steps = 2;
            callback.proposal_gate_fault = Some(fault);
            callback.proposal_gate_fault_after = 2;
            let invoked = std::cell::Cell::new(false);
            assert!(matches!(
                callback.run_lesson_with(0, 1, 1, |_, _, _| {
                    invoked.set(true);
                    Some(1)
                }),
                Err(AgentError::ActionGated)
            ));
            assert!(!invoked.get());
            assert_eq!(callback.memory.stats().episodes, 2);
            assert_eq!(callback.interconnect.epoch(), 2);
            assert!(!callback.action_gate_open);
            assert_authoritative_state_eq(&callback, &baseline);

            let mut json = UnifiedAgent::new().unwrap();
            json.config.probe_steps = 2;
            json.proposal_gate_fault = Some(fault);
            json.proposal_gate_fault_after = 2;
            let response = crate::unified::tools::dispatch(
                &mut json,
                Actor::Teacher,
                "run_lesson",
                r#"{"steps":[{"stage":0,"context":0,"observation":0,"world_outcome":0,"teacher_signal":1}]}"#,
            );
            assert!(response.contains("ACTION_GATED"), "{response}");
            assert_eq!(json.memory.stats().episodes, 2);
            assert_eq!(json.interconnect.epoch(), 2);
            assert!(!json.action_gate_open);
            assert_authoritative_state_eq(&json, &baseline);
        }
    }

    #[test]
    fn preview_work_is_measured_end_to_end_for_accepted_and_rejected_proposals() {
        // 1. Accepted proposals: the staged proposal and its committed step are
        //    each measured, and the counted work does not grow with history.
        let mut probe = UnifiedAgent::new().unwrap();
        let mut accepted = Vec::new();
        for _ in 0..6 {
            probe.request_probe(0, 1, Actor::Teacher).unwrap();
            let proposal = probe.last_preview_work();
            assert_work_reported(proposal, "accepted probe proposal");
            accepted.push(proposal.total());
            assert_work_reported(probe.last_commit_work(), "accepted probe commit");
        }
        let first = accepted[0];
        let last = accepted[accepted.len() - 1];
        assert!(
            last <= first * 4,
            "accepted preview work grew with history: {first} -> {last}"
        );

        // 2. A rejected staged proposal through the callback lesson path: the
        //    proposal work is measured and the authoritative state does not move.
        let mut callback = UnifiedAgent::new().unwrap();
        callback.proposal_gate_fault = Some(ProposalGateFault::C9Stop);
        callback.proposal_gate_fault_after = 2;
        let baseline = UnifiedAgent::new().unwrap();
        assert!(matches!(
            callback.run_lesson_with(0, 1, 1, |_, _, _| Some(1)),
            Err(AgentError::ActionGated)
        ));
        let rejected_callback = callback.last_preview_work();
        assert_work_reported(rejected_callback, "rejected callback proposal");
        assert_eq!(
            callback.interconnect.epoch(),
            baseline.interconnect.epoch(),
            "a rejected proposal must not advance the C1 epoch"
        );
        assert!(!callback.action_gate_open);

        // 3. A rejected staged proposal through the frozen JSON tool path.
        let mut json = UnifiedAgent::new().unwrap();
        json.proposal_gate_fault = Some(ProposalGateFault::Ai);
        json.proposal_gate_fault_after = 1;
        let response = crate::unified::tools::dispatch(
            &mut json,
            Actor::Teacher,
            "run_lesson",
            r#"{"steps":[{"stage":0,"context":0,"observation":0,"world_outcome":0,"teacher_signal":1}]}"#,
        );
        assert!(response.contains("ACTION_GATED"), "{response}");
        let rejected_json = json.last_preview_work();
        assert_work_reported(rejected_json, "rejected JSON proposal");
        assert_eq!(json.interconnect.epoch(), 0);

        // 4. A detached C7 arrival preview is measured, and the preview creates
        //    no C1 decision epoch.
        let mut c7 = UnifiedAgent::new().unwrap();
        c7.configure_teacher_reliability(TeacherReliabilityConfig {
            error_rate: 0.1,
            sample_count: 100,
            provenance: "host-supplied calibration".to_owned(),
            supplies_confidence: true,
            default_tau_opt_in: false,
        })
        .unwrap();
        let lesson = c7.run_lesson(0, 1, 1).unwrap();
        let judged = lesson.steps.first().unwrap().clone();
        let epoch_before = c7.interconnect.epoch();
        c7.signal_teacher(1, &judged).unwrap();
        let c7_preview = c7.last_c7_preview_work();
        assert_work_reported(c7_preview, "C7 arrival preview");
        assert_eq!(
            c7.interconnect.epoch(),
            epoch_before,
            "a detached C7 arrival creates no C1 epoch"
        );

        println!(
            "accepted probe proposal totals: {accepted:?}; rejected callback total: {}; \
             rejected JSON total: {}; C7 preview total: {}",
            rejected_callback.total(),
            rejected_json.total(),
            c7_preview.total(),
        );
        assert_eq!(accepted.len(), 6);
    }

    #[test]
    fn explicit_json_lesson_refuses_staged_step_after_its_baseline_probe() {
        let mut agent = UnifiedAgent::new().unwrap();
        agent.proposal_gate_fault = Some(ProposalGateFault::Ai);
        agent.proposal_gate_fault_after = agent.config.probe_steps as usize;
        let response = crate::unified::tools::dispatch(
            &mut agent,
            Actor::Teacher,
            "run_lesson",
            r#"{"steps":[{"stage":0,"context":0,"observation":0,"world_outcome":0,"teacher_signal":1}]}"#,
        );
        assert!(response.contains("ACTION_GATED"), "{response}");
        assert_eq!(
            agent.memory.stats().episodes,
            agent.config.probe_steps as usize
        );
        assert_eq!(
            agent.interconnect.epoch(),
            u64::from(agent.config.probe_steps)
        );
        assert!(!agent.action_gate_open);
    }

    #[test]
    fn closed_action_gate_survives_checkpoint_until_explicit_host_recovery() {
        let root = std::env::temp_dir().join(format!("soul-closed-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut agent = UnifiedAgent::new().unwrap();
        agent.action_gate_open = false;
        agent.checkpoint(&root, Actor::Metacognition).unwrap();
        drop(agent);

        let mut resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false).unwrap();
        assert!(!resumed.action_gate_open);
        let factors_before = resumed.model_weights();
        let affect_before = *resumed.affect();
        let episodes_before = resumed.memory().stats().episodes;
        let layers_before = resumed.layers().digest();
        let epochs_before = resumed.metacognition().engine_stepped_count();
        let journal_before = resumed.journal().len();
        assert!(matches!(
            resumed.prepare_step(0, 0, 0),
            Err(AgentError::ActionGated)
        ));
        assert_eq!(resumed.model_weights(), factors_before);
        assert_eq!(*resumed.affect(), affect_before);
        assert_eq!(resumed.memory().stats().episodes, episodes_before);
        assert_eq!(resumed.layers().digest(), layers_before);
        assert_eq!(
            resumed.metacognition().engine_stepped_count(),
            epochs_before
        );
        assert_eq!(resumed.journal().len(), journal_before + 1);
        assert!(
            resumed
                .recover_action_gate(Actor::Teacher, "reviewed")
                .is_err()
        );
        resumed
            .recover_action_gate(Actor::Metacognition, "reviewed and reset")
            .unwrap();
        assert!(resumed.action_gate_open);
        resumed.prepare_step(0, resumed.next_trial(), 0).unwrap();
        assert!(resumed.action_gate_open);
        drop(resumed);
        let _ = std::fs::remove_dir_all(root);
    }
}
