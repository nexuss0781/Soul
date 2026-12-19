//! Adapter from committed active-inference steps into the C1–C9 engine.
//!
//! The adapter stores only replayable input frames, never the borrowed
//! active-inference engine or learner. `UnifiedAgent` journals each frame and
//! reconstructs the C1–C9 state by replay when it resumes a checkpoint.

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
pub struct Interconnect {
    engine: Engine<META_STATES>,
    frames: Vec<InterconnectFrame>,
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
        })
    }

    /// Rebuild the engine from ordered, journal-restored frames.
    pub fn restore(frames: impl IntoIterator<Item = InterconnectFrame>) -> Result<Self, MetaError> {
        let mut interconnect = Self::new()?;
        for frame in frames {
            interconnect.step_frame(frame)?;
        }
        Ok(interconnect)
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
        let frame = InterconnectFrame {
            evidence_logits,
            residual: f64::from(observation) - predicted_state,
            observation: f64::from(observation),
            increment: ai_step.expected_precision - previous_precision,
            teacher,
        };
        let output = self.step_frame(frame)?;
        Ok((output, frame))
    }

    /// Evaluate one frame against a replayed copy of current state without
    /// advancing this interconnect. Hosts use this for pre-commit validation.
    pub fn preview(
        &self,
        ai_step: &EngineStep,
        observation: u16,
        previous_precision: f64,
        evidence_mass: f64,
        teacher: Option<TeacherRecord>,
    ) -> Result<(StepOutput, InterconnectFrame), MetaError> {
        let mut staged = Self::restore(self.frames.iter().copied())?;
        staged.step(
            ai_step,
            observation,
            previous_precision,
            evidence_mass,
            teacher,
        )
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
        let output = if input.teacher.is_some() {
            self.engine.step_with_default_tau_opt_in(input)?
        } else {
            self.engine.step(input)?
        };
        self.frames.push(frame);
        Ok(output)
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
