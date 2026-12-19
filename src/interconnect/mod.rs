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
};
use active_inference::engine::EngineStep;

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

/// Measured work of the most recent previewed proposal or C7 arrival.
///
/// Every field is a counted visit, copy or heap pop rather than a wall-clock
/// duration, and together they cover the preview work the handoff enumerates:
/// detector search, change-point scans, history copies and replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreviewWork {
    /// C1–C9 engine steps executed while evaluating the proposal.
    pub engine_steps: usize,
    /// C5 maximum-search heap pops during the proposal.
    pub detector_search_visits: usize,
    /// C5 alarm-query node visits during the proposal.
    pub alarm_visits: usize,
    /// C2 residual visits made by a change-point tempo refit.
    pub tempo_sample_visits: usize,
    /// C6 label/margin visits made by a change-point calibration fit.
    pub calibrator_sample_visits: usize,
    /// C3 estimator sample visits made during the proposal.
    pub estimator_sample_visits: usize,
    /// Elements copied out of the append-only change-point histories.
    pub history_copy_items: usize,
    /// Detector nodes copied while forking the staged path-copying tree.
    pub detector_copy_nodes: usize,
    /// History chunk elements copied while appending to a shared tail.
    pub history_fork_items: usize,
    /// Historical frames replayed from the journal (always zero here).
    pub replayed_frames: usize,
}

impl PreviewWork {
    /// Difference of two snapshots, so a `before` snapshot subtracts out.
    pub const fn minus(self, other: &PreviewWork) -> PreviewWork {
        PreviewWork {
            engine_steps: self.engine_steps.saturating_sub(other.engine_steps),
            detector_search_visits: self
                .detector_search_visits
                .saturating_sub(other.detector_search_visits),
            alarm_visits: self.alarm_visits.saturating_sub(other.alarm_visits),
            tempo_sample_visits: self
                .tempo_sample_visits
                .saturating_sub(other.tempo_sample_visits),
            calibrator_sample_visits: self
                .calibrator_sample_visits
                .saturating_sub(other.calibrator_sample_visits),
            estimator_sample_visits: self
                .estimator_sample_visits
                .saturating_sub(other.estimator_sample_visits),
            history_copy_items: self
                .history_copy_items
                .saturating_sub(other.history_copy_items),
            detector_copy_nodes: self
                .detector_copy_nodes
                .saturating_sub(other.detector_copy_nodes),
            history_fork_items: self
                .history_fork_items
                .saturating_sub(other.history_fork_items),
            replayed_frames: self.replayed_frames.saturating_sub(other.replayed_frames),
        }
    }

    /// Total counted visits, copies and pops of this proposal.
    pub const fn total(&self) -> usize {
        self.engine_steps
            + self.detector_search_visits
            + self.alarm_visits
            + self.tempo_sample_visits
            + self.calibrator_sample_visits
            + self.estimator_sample_visits
            + self.history_copy_items
            + self.detector_copy_nodes
            + self.history_fork_items
            + self.replayed_frames
    }
}

/// Stateful C1–C9 engine and its deterministic replay support.
#[derive(Clone)]
pub struct Interconnect {
    engine: Engine<META_STATES>,
    frames: Vec<InterconnectFrame>,
    last_preview_work: Cell<PreviewWork>,
    last_commit_work: Cell<PreviewWork>,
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
            last_preview_work: Cell::new(PreviewWork::default()),
            last_commit_work: Cell::new(PreviewWork::default()),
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
        for event in events {
            match event {
                InterconnectEvent::Frame(frame) => {
                    interconnect.step_frame(frame)?;
                }
                InterconnectEvent::TeacherLabel {
                    record,
                    c6_margin,
                    default_tau_opt_in,
                } => {
                    interconnect.observe_teacher_label(record, c6_margin, default_tau_opt_in)?;
                }
            }
        }
        Ok(interconnect)
    }

    /// C1 decision epoch; detached C7 labels do not advance this value.
    pub fn epoch(&self) -> u64 {
        self.engine.epoch()
    }

    /// Counted work of the most recently previewed proposal.
    pub fn last_preview_work(&self) -> PreviewWork {
        self.last_preview_work.get()
    }

    /// Counted work of the most recently committed proposal or C7 arrival.
    pub fn last_commit_work(&self) -> PreviewWork {
        self.last_commit_work.get()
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
        let before = measure(&self.engine, 0);
        let result = self
            .engine
            .observe_teacher_label(record, c6_margin, default_tau_opt_in);
        let work = measure(&self.engine, 1).minus(&before);
        self.last_commit_work.set(work);
        result
    }

    /// Fail-before-write validation of a detached C7 arrival.
    pub fn preview_teacher_label(
        &self,
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        let before = measure(&self.engine, 0);
        detector::reset_copy_count();
        crate::meta_cognition::engine::reset_history_copy_count();
        let mut staged = self.engine.clone();
        let result = staged.observe_teacher_label(record, c6_margin, default_tau_opt_in);
        let work = measure(&staged, 1).minus(&before);
        self.last_preview_work.set(work);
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
        let mut engine = self.engine.clone();
        let input = StepInput {
            evidence: LogEvidence::new(frame.evidence_logits)?,
            residual: frame.residual,
            observation: frame.observation,
            increment: frame.increment,
            teacher: frame.teacher,
        };
        let default_tau_opt_in = input.teacher.is_some();
        let before = measure(&engine, 0);
        detector::reset_copy_count();
        crate::meta_cognition::engine::reset_history_copy_count();
        let result = engine.preview_step(input, default_tau_opt_in);
        let mut work = measure(&engine, 1).minus(&before);
        work.calibrator_sample_visits = engine.last_calibrator_sample_visits();
        work.estimator_sample_visits = engine.last_estimator_sample_visits();
        work.history_copy_items = engine.last_history_copy_items();
        work.tempo_sample_visits = engine.last_tempo_sample_visits();
        self.last_preview_work.set(work);
        result
    }

    /// Replay one exact C1–C9 input frame.
    pub fn step_frame(&mut self, frame: InterconnectFrame) -> Result<StepOutput, MetaError> {
        let input = StepInput {
            evidence: LogEvidence::new(frame.evidence_logits)?,
            residual: frame.residual,
            observation: frame.observation,
            increment: frame.increment,
            teacher: frame.teacher,
        };
        let before = measure(&self.engine, 0);
        detector::reset_copy_count();
        crate::meta_cognition::engine::reset_history_copy_count();
        let output = if input.teacher.is_some() {
            self.engine.step_with_default_tau_opt_in(input)?
        } else {
            self.engine.step(input)?
        };
        let mut work = measure(&self.engine, 1).minus(&before);
        work.calibrator_sample_visits = self.engine.last_calibrator_sample_visits();
        work.estimator_sample_visits = self.engine.last_estimator_sample_visits();
        work.tempo_sample_visits = self.engine.last_tempo_sample_visits();
        work.history_copy_items = self.engine.last_history_copy_items();
        self.last_commit_work.set(work);
        self.frames.push(frame);
        Ok(output)
    }
}

/// Snapshot the engine's counted instrumentation. `phase` is 0 before the
/// proposal runs and 1 afterwards; only the later snapshot carries visits, and
/// taking the difference of the two isolates the work this proposal performed.
fn measure(engine: &Engine<META_STATES>, phase: u8) -> PreviewWork {
    PreviewWork {
        engine_steps: usize::from(phase == 1),
        detector_search_visits: if phase == 1 {
            engine.detector_search_visits()
        } else {
            0
        },
        alarm_visits: if phase == 1 {
            engine.alarm_visits()
        } else {
            0
        },
        tempo_sample_visits: if phase == 1 {
            engine.tempo_sample_visits()
        } else {
            0
        },
        calibrator_sample_visits: 0,
        estimator_sample_visits: 0,
        history_copy_items: 0,
        detector_copy_nodes: detector::copy_count(),
        history_fork_items: crate::meta_cognition::engine::history_copy_count(),
        replayed_frames: 0,
    }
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

    #[test]
    fn preview_matches_replay_reference_without_advancing_live_state() {
        let mut operation_counts = Vec::new();
        for history_len in [2_u64, 80] {
            let history: Vec<_> = (0..history_len).map(test_frame).collect();
            let mut live = Interconnect::restore(history.iter().copied()).unwrap();
            let candidate = test_frame(history_len + 1);

            let preview = live.preview_frame(candidate).unwrap();
            assert_eq!(live.last_preview_work().replayed_frames, 0);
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
        // No change point occurred, so no history-linear refit or copy ran.
        for count in &operation_counts {
            assert_eq!(count.history_copy_items, 0);
            assert_eq!(count.calibrator_sample_visits, 0);
            assert_eq!(count.tempo_sample_visits, 0);
            assert!(count.detector_search_visits <= 4096);
        }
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
            }
            let mut rejected = test_frame(index);
            rejected.evidence_logits = [0.3, -0.1, -0.2, 0.0];
            let before = live.epoch();
            let rejected_preview = live.preview_frame(rejected).unwrap();
            let mut rejected_reference =
                Interconnect::restore_events(events.iter().copied()).unwrap();
            let rejected_result = rejected_reference.step_frame(rejected).unwrap();
            assert_output_eq(&rejected_preview, &rejected_result);
            assert_eq!(live.epoch(), before);

            let candidate = test_frame(index);
            let preview = live.preview_frame(candidate).unwrap();
            let mut reference = Interconnect::restore_events(events.iter().copied()).unwrap();
            let replayed = reference.step_frame(candidate).unwrap();
            assert_output_eq(&preview, &replayed);
            let committed = live.step_frame(candidate).unwrap();
            assert_output_eq(&preview, &committed);
            events.push(InterconnectEvent::Frame(
                InterconnectFrame::decode(&candidate.encode()).unwrap(),
            ));
        }
    }

    #[test]
    fn staging_counts_real_path_and_history_copies_not_only_replayed_frames() {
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
                let preview = live.preview_frame(test_frame(index)).unwrap();
                let work = live.last_preview_work();
                let reference = live.step_frame(test_frame(index)).unwrap();
                let commit = live.last_commit_work();
                assert_eq!(preview.action.epoch, reference.action.epoch);
                assert_eq!(
                    preview.action.reported_confidence.to_bits(),
                    reference.action.reported_confidence.to_bits()
                );
                // Forking a proposal shares every completed chunk, so only one
                // bounded chunk can be copied per append; the staged detector
                // tree copies a bounded number of path nodes, never the tree.
                assert!(
                    work.history_fork_items <= 63,
                    "unbounded history chunk copy: {}",
                    work.history_fork_items
                );
                assert!(
                    work.detector_copy_nodes <= 1024,
                    "unbounded detector path copy: {}",
                    work.detector_copy_nodes
                );
                assert_eq!(
                    work.replayed_frames, 0,
                    "a proposal must not replay the journal"
                );
                assert!(commit.total() > 0, "the commit counted its own work");
                observed.push((index, work.detector_copy_nodes, work.history_fork_items));
                let label = TeacherRecord {
                    z: true,
                    e: 0.1,
                    n: 100,
                    timing: Timestamp::new(live.next_teacher_arrival_epoch()),
                    supplies_confidence: true,
                };
                live.preview_teacher_label(label, 0.2, false).unwrap();
                let teacher_work = live.last_preview_work();
                assert!(
                    teacher_work.history_fork_items <= 126,
                    "unbounded C7 staging history copy: {}",
                    teacher_work.history_fork_items
                );
                assert_eq!(teacher_work.replayed_frames, 0);
                live.observe_teacher_label(label, 0.2, false).unwrap();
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
                let preview = live.preview_frame(candidate);
                let preview_work = live.last_preview_work();
                let preview_visits = preview_work.tempo_sample_visits;
                assert_eq!(live.epoch(), history_len);

                let mut reference = Interconnect::restore_events(events).unwrap();
                tempo::reset_residual_visits();
                let replayed = reference.step_frame(candidate);
                let reference_visits = tempo::residual_visits();
                assert!(reference_visits >= history_len as usize);
                if labels < 100 {
                    // The refusal is reached from a label count, so no
                    // history-linear change-point scan runs in the preview.
                    assert!(matches!(preview, Err(MetaError::InsufficientSamples)));
                    assert!(matches!(replayed, Err(MetaError::InsufficientSamples)));
                    assert_eq!(preview_visits, 0);
                    assert_eq!(preview_work.calibrator_sample_visits, 0);
                    assert_eq!(preview_work.history_copy_items, 0);
                } else {
                    // A successful refit scans the retained increment history,
                    // and that scan is counted rather than hidden.
                    assert_eq!(preview_visits, reference_visits);
                    assert!(preview_visits >= history_len as usize);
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
                println!(
                    "labels={labels} frames={history_len}: preview={preview_visits}, \
                     reference={reference_visits} tempo visits; \
                     preview work={preview_work:?}"
                );
            }
        }
    }

    #[test]
    fn preview_counts_actual_detector_search_on_adversarial_histories() {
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
            let work = live.last_preview_work();
            let committed = live.step_frame(candidate).unwrap();
            assert_eq!(preview.action.epoch, committed.action.epoch);
            assert_eq!(
                preview.telemetry.glr_statistic.to_bits(),
                committed.telemetry.glr_statistic.to_bits()
            );
            assert_eq!(
                work.detector_search_visits, committed.operations.detector_search_visits,
                "the staged search must count the same pops the commit reports"
            );
            assert!(work.detector_search_visits > 0, "the detector searched");
            assert_eq!(work.replayed_frames, 0, "no journal replay per proposal");
            visits.push((n, work.total(), work.detector_search_visits));
        }
        // The deliberately adverse convex series makes an exact uncapped search
        // visit every candidate, so the bound below is the capped search's own
        // budget: visits may not grow faster than the declared cap, which is
        // O(max(64 log^2 t, t/8)) and therefore sublinear in t.
        println!("total counted preview work: {visits:?}");
        for (n, total, searched) in visits {
            let cap = ((64.0 * (n as f64).log2().powi(2)) as usize).max(n as usize / 8);
            assert!(
                searched <= cap,
                "search visits {searched} exceed the declared cap {cap} at n={n}"
            );
            assert!(
                total <= cap.saturating_add(64),
                "preview work {total} grew past the bounded search plus fixed staging at n={n}"
            );
        }
        // Growing the history 16x must not grow the counted work 16x.
        let (small_n, small_work, _) = visits[0];
        let (large_n, large_work, _) = visits[2];
        assert_eq!(small_n, 128);
        assert_eq!(large_n, 2048);
        assert!(
            large_work < small_work * 4,
            "preview work grew superlinearly: {small_work} at 128 -> {large_work} at 2048"
        );
    }

    #[test]
    fn preview_work_is_instrumented_for_accepted_and_rejected_proposals() {
        // Accepted proposals, rejected proposals, a detached C7 arrival and a
        // journal replay must all report counted work through one envelope.
        let mut live = Interconnect::new().unwrap();
        let mut events = Vec::new();
        let mut accepted_totals = Vec::new();
        let mut rejected_totals = Vec::new();

        for index in 0..96_u64 {
            let mut candidate = test_frame(index);
            // A residual large enough to force a change-point proposal.
            candidate.residual = if index % 16 == 15 { 40.0 } else { 0.05 };
            candidate.increment = (index as f64 * 0.31).sin();

            // The rejected proposal is evaluated first and never committed.
            let mut rejected = candidate;
            rejected.evidence_logits = [0.4, -0.3, -0.1, 0.05];
            let rejected_result = live.preview_frame(rejected);
            let rejected_work = live.last_preview_work();
            assert!(rejected_work.engine_steps >= 1);
            assert_eq!(rejected_work.replayed_frames, 0);
            rejected_totals.push(rejected_work.total());
            if let Ok(output) = &rejected_result {
                assert_eq!(
                    output.action.epoch,
                    live.epoch() + 1,
                    "a discarded proposal must not advance the live epoch"
                );
            }

            let preview = live.preview_frame(candidate).unwrap();
            let preview_work = live.last_preview_work();
            assert!(preview_work.total() > 0, "accepted preview counted work");
            assert_eq!(preview_work.replayed_frames, 0);
            accepted_totals.push(preview_work.total());

            let committed = live.step_frame(candidate).unwrap();
            let commit_work = live.last_commit_work();
            assert_eq!(preview.action.epoch, committed.action.epoch);
            assert_eq!(
                format!("{:?}", preview.action),
                format!("{:?}", committed.action)
            );
            assert!(
                commit_work.total() > 0,
                "a committed step reports its own counted work"
            );
            events.push(InterconnectEvent::Frame(
                InterconnectFrame::decode(&candidate.encode()).unwrap(),
            ));
        }

        // A detached C7 arrival is previewed and then committed, and both
        // report counted work without creating a C1 decision epoch.
        let epoch_before = live.epoch();
        let label = TeacherRecord {
            z: true,
            e: 0.1,
            n: 100,
            timing: Timestamp::new(live.next_teacher_arrival_epoch()),
            supplies_confidence: true,
        };
        live.preview_teacher_label(label, 0.2, false).unwrap();
        let c7_work = live.last_preview_work();
        assert!(c7_work.total() > 0, "C7 preview counted work");
        assert_eq!(c7_work.replayed_frames, 0);
        live.observe_teacher_label(label, 0.2, false).unwrap();
        assert_eq!(live.epoch(), epoch_before, "a C7 label creates no C1 epoch");
        events.push(InterconnectEvent::TeacherLabel {
            record: label,
            c6_margin: 0.2,
            default_tau_opt_in: false,
        });

        // Restoring from the ordered journal is the one linear replay, and it
        // is reported as such rather than being mistaken for preview work.
        let restored = Interconnect::restore_events(events.iter().copied()).unwrap();
        assert_eq!(restored.epoch(), live.epoch());
        assert_eq!(restored.teacher_sample_count(), live.teacher_sample_count());
        assert_eq!(restored.last_preview_work().total(), 0);
        assert_eq!(restored.last_commit_work().total(), 0);

        println!(
            "accepted preview totals: {accepted_totals:?}; \
             rejected preview totals: {rejected_totals:?}"
        );
        assert_eq!(accepted_totals.len(), 96);
        assert_eq!(rejected_totals.len(), 96);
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
