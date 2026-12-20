//! Adapter from committed active-inference steps into the C1–C9 engine.
//!
//! The adapter stores replayable C1 input frames and accepts separately keyed
//! C7 arrivals, never the borrowed active-inference engine or learner.
//! `UnifiedAgent` journals both event types in order and reconstructs C1–C9
//! state on resume; per-proposal preview clones the validated engine instead.

use std::cell::Cell;

use crate::meta_cognition::{
    LogBelief,
    engine::{Engine, EngineConfig, StepInput, StepOutput},
    teacher::{TeacherRecord, Timestamp},
    types::{LogEvidence, MetaError},
    work::{self, WorkReport},
};
use active_inference::engine::EngineStep;

/// Measured work of a staged proposal, commit, or journal restore.
pub type PreviewWork = WorkReport;

/// Number of bins used by the metacognition evidence belief. The lesson model
/// currently has four hidden states; other model dimensions are deterministically
/// pooled into these bins at this boundary.
const META_STATES: usize = 4;
const FRAME_PREFIX: &str = "c1-input:v1;";

/// Sufficient input to replay one C1–C9 epoch exactly from the journal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterconnectFrame {
    evidence_logits: [f64; META_STATES],
    residual: f64,
    observation: f64,
    increment: f64,
    teacher: Option<TeacherRecord>,
}

/// Ordered replay unit for active C1 frames and detached, keyed C7 labels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InterconnectEvent {
    Frame(InterconnectFrame),
    TeacherLabel {
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    },
}

impl InterconnectFrame {
    /// The same-step teacher record, if one was attached to this epoch.
    pub const fn teacher_record(self) -> Option<TeacherRecord> {
        self.teacher
    }

    /// Encode the frame as a compact journal-safe marker.
    pub fn encode(self) -> String {
        let evidence = self
            .evidence_logits
            .map(|value| format!("{:016x}", value.to_bits()))
            .join(",");
        let teacher = self.teacher.map_or_else(
            || "-".to_owned(),
            |record| {
                format!(
                    "{}:{:016x}:{:016x}:{:016x}:{}",
                    u8::from(record.z),
                    record.e.to_bits(),
                    record.n,
                    record.timing.epoch(),
                    u8::from(record.supplies_confidence),
                )
            },
        );
        format!(
            "{FRAME_PREFIX}{evidence};{:016x};{:016x};{:016x};{teacher}",
            self.residual.to_bits(),
            self.observation.to_bits(),
            self.increment.to_bits(),
        )
    }

    /// Parse a frame emitted by [`Self::encode`]. Unknown versions fail closed.
    pub fn decode(summary: &str) -> Result<Self, MetaError> {
        let body = summary
            .strip_prefix(FRAME_PREFIX)
            .ok_or(MetaError::BadEvidence)?;
        let mut fields = body.split(';');
        let evidence_text = fields.next().ok_or(MetaError::BadEvidence)?;
        let evidence_values = evidence_text
            .split(',')
            .map(parse_f64)
            .collect::<Result<Vec<_>, _>>()?;
        let evidence_logits: [f64; META_STATES] = evidence_values
            .try_into()
            .map_err(|_| MetaError::BadEvidence)?;
        let residual = parse_f64(fields.next().ok_or(MetaError::BadEvidence)?)?;
        let observation = parse_f64(fields.next().ok_or(MetaError::BadEvidence)?)?;
        let increment = parse_f64(fields.next().ok_or(MetaError::BadEvidence)?)?;
        let teacher_text = fields.next().ok_or(MetaError::BadEvidence)?;
        if fields.next().is_some() {
            return Err(MetaError::BadEvidence);
        }
        let teacher = if teacher_text == "-" {
            None
        } else {
            let mut values = teacher_text.split(':');
            let z = parse_bool(values.next().ok_or(MetaError::BadEvidence)?)?;
            let e = parse_f64(values.next().ok_or(MetaError::BadEvidence)?)?;
            let n = parse_u64(values.next().ok_or(MetaError::BadEvidence)?)?;
            let timing = parse_u64(values.next().ok_or(MetaError::BadEvidence)?)?;
            let supplies_confidence = parse_bool(values.next().ok_or(MetaError::BadEvidence)?)?;
            if values.next().is_some() {
                return Err(MetaError::BadEvidence);
            }
            Some(TeacherRecord {
                z,
                e,
                n,
                timing: Timestamp::new(timing),
                supplies_confidence,
            })
        };
        Ok(Self {
            evidence_logits,
            residual,
            observation,
            increment,
            teacher,
        })
    }
}

/// Stateful C1–C9 engine and its deterministic replay support.
#[derive(Clone)]
pub struct Interconnect {
    engine: Engine<META_STATES>,
    frames: Vec<InterconnectFrame>,
    // Retain the original scalar accessor for compatibility.
    last_preview_replayed_frames: Cell<usize>,
    last_preview_work: Cell<PreviewWork>,
    last_commit_work: Cell<PreviewWork>,
    last_restore_work: Cell<PreviewWork>,
}

impl Interconnect {
    /// Construct a fresh metacognition run with the repository's pinned
    /// statistical configuration.
    pub fn new() -> Result<Self, MetaError> {
        let belief = LogBelief::<META_STATES>::from_logits([0.0; META_STATES])?;
        let engine = Engine::new(
            belief,
            EngineConfig {
                q: 1.01e-2,
                r: 1.0001,
                g_max: 1.0e6,
                threshold: 1.0e6,
                alpha: 0.05,
                lambda_e: 0.05,
                s2: 1.0,
                // Keep the first evidence epoch inside the continue-work region;
                // equality at n = 1 would otherwise close the action gate before
                // a teacher can begin a lesson.
                effort: (1.0, 0.5, 1.0),
                delta: 0.1,
            },
        )?;
        Ok(Self {
            engine,
            frames: Vec::new(),
            last_preview_replayed_frames: Cell::new(0),
            last_preview_work: Cell::new(PreviewWork::default()),
            last_commit_work: Cell::new(PreviewWork::default()),
            last_restore_work: Cell::new(PreviewWork::default()),
        })
    }

    /// Rebuild the engine from ordered, journal-restored frames.
    pub fn restore(frames: impl IntoIterator<Item = InterconnectFrame>) -> Result<Self, MetaError> {
        Self::restore_events(frames.into_iter().map(InterconnectEvent::Frame))
    }

    /// Rebuild from the total ordered journal of C1 decisions and detached C7 labels.
    pub fn restore_events(
        events: impl IntoIterator<Item = InterconnectEvent>,
    ) -> Result<Self, MetaError> {
        let mut interconnect = Self::new()?;
        let mut restore_work = PreviewWork::default();
        let mut replayed_frames = 0_usize;
        for event in events {
            match event {
                InterconnectEvent::Frame(frame) => {
                    interconnect.step_frame(frame)?;
                    replayed_frames = replayed_frames.saturating_add(1);
                }
                InterconnectEvent::TeacherLabel {
                    record,
                    c6_margin,
                    default_tau_opt_in,
                } => {
                    interconnect.observe_teacher_label(record, c6_margin, default_tau_opt_in)?;
                }
            }
            restore_work = restore_work.plus(&interconnect.last_commit_work.get());
        }
        // Restore is the one intentionally linear journal operation. Keep its
        // frame count separate from the component work accumulated above.
        restore_work.replayed_frames = replayed_frames;
        interconnect.last_restore_work.set(restore_work);
        Ok(interconnect)
    }

    /// C1 decision epoch; detached C7 labels do not advance this value.
    pub fn epoch(&self) -> u64 {
        self.engine.epoch()
    }

    /// Historical frames replayed by the most recent preview (zero for staged-state preview).
    pub fn last_preview_replayed_frames(&self) -> usize {
        self.last_preview_replayed_frames.get()
    }

    /// Measured work of the most recent staged C1 or detached C7 proposal.
    pub fn last_preview_work(&self) -> PreviewWork {
        self.last_preview_work.get()
    }

    /// Measured work of the most recent committed frame or detached C7 label.
    pub fn last_commit_work(&self) -> PreviewWork {
        self.last_commit_work.get()
    }

    /// Measured work of the most recent successful journal restore.
    pub fn last_restore_work(&self) -> PreviewWork {
        self.last_restore_work.get()
    }

    /// Strictly increasing C7 arrival time independent of AI action creation.
    pub fn next_teacher_arrival_epoch(&self) -> u64 {
        let next_c1 = self.engine.epoch().saturating_add(1);
        let next_c7 = self
            .engine
            .last_teacher_timing()
            .map_or(0, |timestamp| timestamp.epoch().saturating_add(1));
        next_c1.max(next_c7)
    }

    pub fn teacher_sample_count(&self) -> u64 {
        self.engine.teacher_sample_count()
    }

    /// Admit one C7 arrival without creating a C1 frame or decision epoch.
    pub fn observe_teacher_label(
        &mut self,
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        work::reset();
        let result = self
            .engine
            .observe_teacher_label(record, c6_margin, default_tau_opt_in);
        self.last_commit_work.set(measured_work(0));
        result
    }

    /// Fail-before-write validation of a detached C7 arrival.
    pub fn preview_teacher_label(
        &self,
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        work::reset();
        let mut staged = self.engine.clone();
        let result = staged.observe_teacher_label(record, c6_margin, default_tau_opt_in);
        self.last_preview_work.set(measured_work(0));
        self.last_preview_replayed_frames.set(0);
        result
    }

    /// Feed one committed active-inference result into C1–C9 and return the
    /// frame that makes this epoch replayable.
    pub fn step(
        &mut self,
        ai_step: &EngineStep,
        observation: u16,
        previous_precision: f64,
        evidence_mass: f64,
        teacher: Option<TeacherRecord>,
    ) -> Result<(StepOutput, InterconnectFrame), MetaError> {
        let frame = Self::make_frame(
            ai_step,
            observation,
            previous_precision,
            evidence_mass,
            teacher,
        );
        let output = self.step_frame(frame)?;
        Ok((output, frame))
    }

    fn make_frame(
        ai_step: &EngineStep,
        observation: u16,
        previous_precision: f64,
        evidence_mass: f64,
        teacher: Option<TeacherRecord>,
    ) -> InterconnectFrame {
        let posterior = pooled_belief(ai_step);
        let strength = if evidence_mass.is_finite() && evidence_mass > 0.0 {
            1.0 + evidence_mass / (1.0 + evidence_mass)
        } else {
            1.0
        };
        let evidence_logits =
            std::array::from_fn(|index| posterior[index].max(f64::MIN_POSITIVE).ln() * strength);
        let predicted_state = posterior
            .iter()
            .enumerate()
            .map(|(state, probability)| state as f64 * probability)
            .sum::<f64>();
        InterconnectFrame {
            evidence_logits,
            residual: f64::from(observation) - predicted_state,
            observation: f64::from(observation),
            increment: ai_step.expected_precision - previous_precision,
            teacher,
        }
    }

    /// Evaluate one frame against a cloned current engine state without
    /// advancing this interconnect. Hosts use this for pre-commit validation.
    pub fn preview(
        &self,
        ai_step: &EngineStep,
        observation: u16,
        previous_precision: f64,
        evidence_mass: f64,
        teacher: Option<TeacherRecord>,
    ) -> Result<(StepOutput, InterconnectFrame), MetaError> {
        // Clone the already validated live engine. Replaying the complete
        // journal here made every candidate proposal O(number of prior epochs).
        // The cloned state has identical component state; no frame is committed.
        let frame = Self::make_frame(
            ai_step,
            observation,
            previous_precision,
            evidence_mass,
            teacher,
        );
        Ok((self.preview_frame(frame)?, frame))
    }

    /// Evaluate an already formed replay frame on a cloned engine state. This
    /// is also useful for validating replay equivalence without fabricating an
    /// active-inference `EngineStep`.
    pub fn preview_frame(&self, frame: InterconnectFrame) -> Result<StepOutput, MetaError> {
        work::reset();
        let mut engine = self.engine.clone();
        let mut attempted = false;
        let result = match LogEvidence::new(frame.evidence_logits) {
            Ok(evidence) => {
                let input = StepInput {
                    evidence,
                    residual: frame.residual,
                    observation: frame.observation,
                    increment: frame.increment,
                    teacher: frame.teacher,
                };
                let default_tau_opt_in = input.teacher.is_some();
                attempted = true;
                engine.preview_step(input, default_tau_opt_in)
            }
            Err(error) => Err(error),
        };
        self.last_preview_work
            .set(measured_work(usize::from(attempted)));
        self.last_preview_replayed_frames.set(0);
        result
    }

    /// Replay one exact C1–C9 input frame.
    pub fn step_frame(&mut self, frame: InterconnectFrame) -> Result<StepOutput, MetaError> {
        work::reset();
        let mut attempted = false;
        let result = match LogEvidence::new(frame.evidence_logits) {
            Ok(evidence) => {
                let input = StepInput {
                    evidence,
                    residual: frame.residual,
                    observation: frame.observation,
                    increment: frame.increment,
                    teacher: frame.teacher,
                };
                attempted = true;
                if input.teacher.is_some() {
                    self.engine.step_with_default_tau_opt_in(input)
                } else {
                    self.engine.step(input)
                }
            }
            Err(error) => Err(error),
        };
        self.last_commit_work
            .set(measured_work(usize::from(attempted)));
        let output = result?;
        self.frames.push(frame);
        Ok(output)
    }
}

/// Capture the production counters after an operation. Journal replay is
/// added by `restore_events`, never by an individual staged proposal.
fn measured_work(engine_steps: usize) -> PreviewWork {
    let mut report = work::snapshot();
    report.engine_steps = engine_steps;
    report.replayed_frames = 0;
    report
}

fn parse_f64(value: &str) -> Result<f64, MetaError> {
    let bits = u64::from_str_radix(value, 16).map_err(|_| MetaError::BadEvidence)?;
    Ok(f64::from_bits(bits))
}

fn parse_u64(value: &str) -> Result<u64, MetaError> {
    u64::from_str_radix(value, 16).map_err(|_| MetaError::BadEvidence)
}

fn parse_bool(value: &str) -> Result<bool, MetaError> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(MetaError::BadEvidence),
    }
}

fn pooled_belief(ai_step: &EngineStep) -> [f64; META_STATES] {
    let dense = ai_step.belief.to_dense();
    let mut pooled = [0.0; META_STATES];
    if dense.is_empty() {
        return [1.0 / META_STATES as f64; META_STATES];
    }
    for (state, probability) in dense.into_iter().enumerate() {
        let bin = state.saturating_mul(META_STATES) / ai_step.belief.dimension();
        pooled[bin.min(META_STATES - 1)] += probability;
    }
    let total = pooled.iter().sum::<f64>();
    if total.is_finite() && total > 0.0 {
        for probability in &mut pooled {
            *probability /= total;
        }
    } else {
        pooled = [1.0 / META_STATES as f64; META_STATES];
    }
    pooled
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frame(index: u64) -> InterconnectFrame {
        InterconnectFrame {
            evidence_logits: [-0.2, 0.0, 0.1, -0.4],
            residual: (index % 7) as f64 / 10.0,
            observation: (index % 5) as f64,
            increment: 0.0,
            teacher: None,
        }
    }

    fn assert_proposal_work(
        work: PreviewWork,
        history_frames: usize,
        teacher_labels: usize,
        change_point_refit: bool,
    ) {
        let estimator_samples = history_frames.saturating_add(1).min(1000);
        let budget = PreviewWork::proposal_budget(
            history_frames,
            teacher_labels,
            estimator_samples,
            change_point_refit,
            false,
        );
        assert_eq!(work.engine_steps, 1, "one frame-step attempt is counted");
        assert_eq!(
            work.replayed_frames, 0,
            "a proposal never replays the journal"
        );
        assert!(
            work.within_budget(&budget),
            "measured work {work:?} exceeds declared budget {budget:?}"
        );
    }

    #[test]
    fn preview_matches_replay_reference_without_advancing_live_state() {
        let mut operation_counts = Vec::new();
        let mut work_counts = Vec::new();
        for history_len in [2_u64, 80] {
            let history: Vec<_> = (0..history_len).map(test_frame).collect();
            let mut live = Interconnect::restore(history.iter().copied()).unwrap();
            let candidate = test_frame(history_len + 1);

            let preview = live.preview_frame(candidate).unwrap();
            assert_eq!(live.last_preview_replayed_frames(), 0);
            let preview_work = live.last_preview_work();
            work_counts.push((history_len, preview_work));
            assert_proposal_work(preview_work, history_len as usize, 0, false);
            assert_eq!(preview_work.tempo_sample_visits, 0);
            assert_eq!(preview_work.calibrator_sample_visits, 0);
            assert_eq!(preview_work.history_copy_items, 0);
            let mut replay_reference = Interconnect::restore(history.iter().copied()).unwrap();
            let reference = replay_reference.step_frame(candidate).unwrap();
            assert_eq!(preview.action.epoch, reference.action.epoch);
            assert_eq!(preview.operations, reference.operations);
            operation_counts.push(preview.operations);
            assert_eq!(
                preview.action.reported_confidence.to_bits(),
                reference.action.reported_confidence.to_bits()
            );
            assert_eq!(preview.action.continue_work, reference.action.continue_work);

            // Repeating a proposal is observationally identical, and the live
            // state still commits exactly the same next epoch afterwards.
            let repeated = live.preview_frame(candidate).unwrap();
            assert_eq!(preview.action.epoch, repeated.action.epoch);
            assert_eq!(
                preview.action.reported_confidence.to_bits(),
                repeated.action.reported_confidence.to_bits()
            );
            let committed = live.step_frame(candidate).unwrap();
            assert_proposal_work(live.last_commit_work(), history_len as usize, 0, false);
            assert_eq!(preview.action.epoch, committed.action.epoch);
            assert_eq!(
                preview.action.reported_confidence.to_bits(),
                committed.action.reported_confidence.to_bits()
            );
        }
        assert_eq!(
            operation_counts[0], operation_counts[1],
            "preview component work grew with historical frame count"
        );
        println!("ordinary preview work (history, report): {work_counts:?}");
    }

    #[test]
    fn preview_matches_full_replay_across_rejections_and_ordered_label_restore() {
        fn assert_output_eq(left: &StepOutput, right: &StepOutput) {
            // Debug formatting compares all fields including the intentionally
            // undefined NaN ECE before the first teacher label.
            assert_eq!(format!("{:?}", left.action), format!("{:?}", right.action));
            assert_eq!(
                format!("{:?}", left.telemetry),
                format!("{:?}", right.telemetry)
            );
            assert_eq!(left.operations, right.operations);
        }

        let mut live = Interconnect::new().unwrap();
        let mut events = Vec::new();
        for index in 0..96_u64 {
            if index > 0 && index % 11 == 0 {
                let record = TeacherRecord {
                    z: index % 2 == 0,
                    e: 0.1,
                    n: 100,
                    timing: Timestamp::new(live.next_teacher_arrival_epoch()),
                    supplies_confidence: true,
                };
                let margin = (index as f64) / 100.0;
                live.observe_teacher_label(record, margin, false).unwrap();
                events.push(InterconnectEvent::TeacherLabel {
                    record,
                    c6_margin: margin,
                    default_tau_opt_in: false,
                });
            }
            if index == 48 {
                // Equivalent to the ordered C1/C7 journal reconstruction on
                // checkpoint restore; do not reuse the live engine's state.
                live = Interconnect::restore_events(events.iter().copied()).unwrap();
                let restore_work = live.last_restore_work();
                let expected_frames = events
                    .iter()
                    .filter(|event| matches!(event, InterconnectEvent::Frame(_)))
                    .count();
                assert_eq!(restore_work.replayed_frames, expected_frames);
                assert!(restore_work.total_including_replay() >= expected_frames);
            }
            let teacher_labels = events
                .iter()
                .filter(|event| matches!(event, InterconnectEvent::TeacherLabel { .. }))
                .count();
            let mut rejected = test_frame(index);
            rejected.evidence_logits = [0.3, -0.1, -0.2, 0.0];
            let before = live.epoch();
            let rejected_preview = live.preview_frame(rejected).unwrap();
            assert_proposal_work(
                live.last_preview_work(),
                index as usize,
                teacher_labels,
                false,
            );
            let mut rejected_reference =
                Interconnect::restore_events(events.iter().copied()).unwrap();
            let rejected_result = rejected_reference.step_frame(rejected).unwrap();
            assert_output_eq(&rejected_preview, &rejected_result);
            assert_eq!(live.epoch(), before);

            let candidate = test_frame(index);
            let preview = live.preview_frame(candidate).unwrap();
            assert_proposal_work(
                live.last_preview_work(),
                index as usize,
                teacher_labels,
                false,
            );
            let mut reference = Interconnect::restore_events(events.iter().copied()).unwrap();
            let replayed = reference.step_frame(candidate).unwrap();
            assert_output_eq(&preview, &replayed);
            let committed = live.step_frame(candidate).unwrap();
            assert_proposal_work(
                live.last_commit_work(),
                index as usize,
                teacher_labels,
                false,
            );
            assert_output_eq(&preview, &committed);
            events.push(InterconnectEvent::Frame(
                InterconnectFrame::decode(&candidate.encode()).unwrap(),
            ));
        }
        println!(
            "96 accepted and 96 rejected proposal budgets passed; ordered restore work={:?}",
            live.last_restore_work()
        );
    }

    #[test]
    fn staging_counts_real_path_and_history_copies_not_only_replayed_frames() {
        use crate::meta_cognition::{detector, engine};
        let mut live = Interconnect::new().unwrap();
        let mut observed = Vec::new();
        for index in 0..2112_u64 {
            if index % 4 == 0 {
                live.observe_teacher_label(
                    TeacherRecord {
                        z: index % 8 == 0,
                        e: 0.1,
                        n: 100,
                        timing: Timestamp::new(live.next_teacher_arrival_epoch()),
                        supplies_confidence: true,
                    },
                    0.2,
                    false,
                )
                .unwrap();
            }
            if [65, 127, 1025, 2049, 2111].contains(&index) {
                detector::reset_copy_count();
                engine::reset_history_copy_count();
                let preview = live.preview_frame(test_frame(index)).unwrap();
                let nodes = detector::copy_count();
                let items = engine::history_copy_count();
                let work = live.last_preview_work();
                assert_proposal_work(work, index as usize, (index / 4 + 1) as usize, false);
                assert_eq!(work.detector_copy_nodes, nodes);
                assert_eq!(work.history_fork_items, items);
                assert!(work.history_fork_items <= 63);
                let reference = live.step_frame(test_frame(index)).unwrap();
                assert_eq!(preview.action.epoch, reference.action.epoch);
                assert_eq!(
                    preview.action.reported_confidence.to_bits(),
                    reference.action.reported_confidence.to_bits()
                );
                assert!(items <= 63, "unbounded history chunk copy: {items}");
                assert!(nodes <= 1024, "unbounded detector path copy: {nodes}");
                observed.push((index, nodes, items));
                engine::reset_history_copy_count();
                let label = TeacherRecord {
                    z: true,
                    e: 0.1,
                    n: 100,
                    timing: Timestamp::new(live.next_teacher_arrival_epoch()),
                    supplies_confidence: true,
                };
                live.preview_teacher_label(label, 0.2, false).unwrap();
                let teacher_items = engine::history_copy_count();
                let teacher_work = live.last_preview_work();
                // Staging a detached label still clones the bounded C3
                // window, so declare that window size in the budget.
                let window = (live.epoch() as usize).min(1000);
                let teacher_budget = PreviewWork::proposal_budget(0, 0, window, false, true);
                assert!(teacher_work.within_budget(&teacher_budget));
                assert_eq!(teacher_work.engine_steps, 0);
                assert_eq!(teacher_work.replayed_frames, 0);
                assert_eq!(teacher_work.history_fork_items, teacher_items);
                assert!(
                    teacher_items <= 126,
                    "unbounded C7 staging history copy: {teacher_items}"
                );
                live.observe_teacher_label(label, 0.2, false).unwrap();
                assert!(live.last_commit_work().within_budget(&teacher_budget));
            } else {
                live.step_frame(test_frame(index)).unwrap();
            }
        }
        println!("actual staging node and chunk element copies: {observed:?}");
        assert_eq!(observed.len(), 5);
    }

    #[test]
    fn insufficient_label_change_preview_skips_tempo_refit_but_matches_replay_refusal() {
        use crate::meta_cognition::tempo;
        let mut evidence = Vec::new();
        for labels in [0_u64, 99, 100] {
            for history_len in [128_u64, 512] {
                let mut live = Interconnect::new().unwrap();
                let mut events = Vec::new();
                for index in 0..history_len {
                    let mut frame = test_frame(index);
                    frame.residual = 0.0;
                    frame.increment = (index as f64 * 0.37).sin();
                    live.step_frame(frame).unwrap();
                    events.push(InterconnectEvent::Frame(frame));
                }
                for index in 0..labels {
                    let record = TeacherRecord {
                        z: index % 4 != 0,
                        e: 0.1,
                        n: 100,
                        timing: Timestamp::new(live.next_teacher_arrival_epoch()),
                        supplies_confidence: true,
                    };
                    live.observe_teacher_label(record, 0.2, false).unwrap();
                    events.push(InterconnectEvent::TeacherLabel {
                        record,
                        c6_margin: 0.2,
                        default_tau_opt_in: false,
                    });
                }
                let mut candidate = test_frame(history_len);
                candidate.residual = 1500.0;
                candidate.increment = 0.5;
                let refit_samples = history_len as usize + 1;
                tempo::reset_residual_visits();
                let preview = live.preview_frame(candidate);
                let preview_visits = tempo::residual_visits();
                let preview_work = live.last_preview_work();
                if labels >= 100 {
                    assert_eq!(
                        preview_work.tempo_sample_visits,
                        preview_visits + refit_samples
                    );
                } else {
                    assert_eq!(preview_work.tempo_sample_visits, 0);
                }
                assert_proposal_work(
                    preview_work,
                    history_len as usize,
                    labels as usize,
                    labels >= 100,
                );
                assert_eq!(live.epoch(), history_len);

                let mut reference = Interconnect::restore_events(events).unwrap();
                tempo::reset_residual_visits();
                let replayed = reference.step_frame(candidate);
                let reference_visits = tempo::residual_visits();
                let reference_work = reference.last_commit_work();
                assert_eq!(
                    reference_work.tempo_sample_visits,
                    reference_visits + refit_samples
                );
                assert_proposal_work(reference_work, history_len as usize, labels as usize, true);
                assert!(reference_visits >= history_len as usize);
                if labels < 100 {
                    assert!(matches!(preview, Err(MetaError::InsufficientSamples)));
                    assert!(matches!(replayed, Err(MetaError::InsufficientSamples)));
                    assert_eq!(preview_visits, 0);
                    assert_eq!(preview_work.calibrator_sample_visits, 0);
                    assert_eq!(preview_work.history_copy_items, 0);
                    assert!(reference_work.history_copy_items > 0);
                } else {
                    assert_eq!(preview_visits, reference_visits);
                    assert_eq!(
                        preview_work.calibrator_sample_visits,
                        reference_work.calibrator_sample_visits
                    );
                    assert_eq!(
                        preview_work.history_copy_items,
                        reference_work.history_copy_items
                    );
                    assert!(preview_work.tempo_sample_visits > 0);
                    assert!(preview_work.calibrator_sample_visits > 0);
                    assert!(preview_work.history_copy_items > 0);
                    assert!(
                        preview.is_ok(),
                        "100-label case should perform a successful refit"
                    );
                    match (preview, replayed) {
                        (Ok(actual), Ok(expected)) => {
                            assert_eq!(
                                format!("{:?}", actual.action),
                                format!("{:?}", expected.action)
                            );
                            assert_eq!(
                                format!("{:?}", actual.telemetry),
                                format!("{:?}", expected.telemetry)
                            );
                            assert_eq!(actual.operations, expected.operations);
                        }
                        (Err(actual), Err(expected)) => assert_eq!(actual, expected),
                        _ => panic!("preview and reference disagree at the refit threshold"),
                    }
                }
                // Tuples implement Debug only through 12 elements, so preview and
                // reference counters are grouped as nested 5-tuples.
                evidence.push((
                    labels,
                    history_len,
                    preview_visits,
                    reference_visits,
                    (
                        preview_work.total(),
                        preview_work.tempo_sample_visits,
                        preview_work.calibrator_sample_visits,
                        preview_work.history_copy_items,
                        preview_work.detector_search_visits,
                    ),
                    (
                        reference_work.total(),
                        reference_work.tempo_sample_visits,
                        reference_work.calibrator_sample_visits,
                        reference_work.history_copy_items,
                        reference_work.detector_search_visits,
                    ),
                ));
            }
        }
        println!(
            "refit evidence (labels, frames, legacy preview/reference tempo, preview total/tempo/calibration/history/detector, reference total/tempo/calibration/history/detector): {evidence:?}"
        );
    }

    #[test]
    fn preview_counts_actual_detector_search_on_adversarial_histories() {
        use crate::meta_cognition::detector;
        let mut visits = Vec::new();
        for n in [128_u64, 512, 2048] {
            let mut live = Interconnect::new().unwrap();
            for index in 0..n - 1 {
                let mut frame = test_frame(index);
                frame.residual = ((n - index) as f64).sqrt() - ((n - index - 1) as f64).sqrt();
                live.step_frame(frame).unwrap();
            }
            let mut candidate = test_frame(n - 1);
            candidate.residual = 1.0;
            let preview = live.preview_frame(candidate).unwrap();
            let preview_visits = detector::last_maximum_visits();
            let work = live.last_preview_work();
            assert_eq!(work.detector_search_visits, preview_visits);
            assert_proposal_work(work, (n - 1) as usize, 0, false);
            assert_eq!(work.tempo_sample_visits, 0);
            assert_eq!(work.calibrator_sample_visits, 0);
            assert_eq!(work.history_copy_items, 0);
            let committed = live.step_frame(candidate).unwrap();
            assert_proposal_work(live.last_commit_work(), (n - 1) as usize, 0, false);
            assert_eq!(preview.action.epoch, committed.action.epoch);
            assert_eq!(
                preview.telemetry.glr_statistic.to_bits(),
                committed.telemetry.glr_statistic.to_bits()
            );
            visits.push((n, work.total(), work.detector_search_visits));
        }
        // This is a deliberately adverse series: the existing exact/capped
        // detector performs history-dependent search despite cheap staging.
        // The declared budget includes that work; it is not relabelled as
        // sublinear. At t=262144 the pinned t/8 term is exactly 32768 visits.
        let linear_budget = PreviewWork::proposal_budget(262_143, 0, 1000, false, false);
        assert_eq!(linear_budget.detector_search_visits, 32_768);
        println!("actual preview work (frames, total, detector visits): {visits:?}");
        assert!(visits.iter().all(|(_, _, visits)| *visits > 0));
    }

    #[test]
    fn detached_teacher_arrivals_replay_without_c1_decision_epochs() {
        let first = TeacherRecord {
            z: true,
            e: 0.07,
            n: 128,
            timing: Timestamp::new(1),
            supplies_confidence: true,
        };
        let second = TeacherRecord {
            timing: Timestamp::new(2),
            z: false,
            ..first
        };
        let restored = Interconnect::restore_events([
            InterconnectEvent::TeacherLabel {
                record: first,
                c6_margin: 0.2,
                default_tau_opt_in: false,
            },
            InterconnectEvent::Frame(test_frame(0)),
            InterconnectEvent::TeacherLabel {
                record: second,
                c6_margin: 0.3,
                default_tau_opt_in: false,
            },
        ])
        .unwrap();
        assert_eq!(restored.epoch(), 1);
        assert_eq!(restored.teacher_sample_count(), 2);
        assert_eq!(restored.next_teacher_arrival_epoch(), 3);
        let restore_work = restored.last_restore_work();
        assert_eq!(restore_work.replayed_frames, 1);
        assert_eq!(restore_work.engine_steps, 1);
        assert_eq!(restore_work.teacher_label_ops, 2);
        assert!(restore_work.total_including_replay() > 0);
        println!("detached C1/C7 restore work={restore_work:?}");
    }

    #[test]
    fn journal_frame_roundtrips_exact_floating_point_bits() {
        let frame = InterconnectFrame {
            evidence_logits: [-0.1, 0.0, 0.125, -17.25],
            residual: 3.125,
            observation: 1.0,
            increment: -0.5,
            teacher: Some(TeacherRecord {
                z: true,
                e: 0.07,
                n: 128,
                timing: Timestamp::new(19),
                supplies_confidence: true,
            }),
        };
        assert_eq!(InterconnectFrame::decode(&frame.encode()).unwrap(), frame);
    }
}
