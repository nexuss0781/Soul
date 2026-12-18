//! Closed automatic-core adapters. No function here is a teacher tool: it
//! composes the public Emotion engine door and the next active-inference
//! snapshot, keeping the teacher's judgement away from model factors.

use active_inference::continuous::{Engine as EmotionEngine, Record};

use super::agent::AffectState;
use super::config::UnifiedConfig;
use super::error::{AgentError, AgentResult};
use crate::meta_cognition::teacher::{TeacherRecord, Timestamp};

/// A teacher's scalar observation after the Emotion filter update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TeacherEmotion {
    pub charge: f64,
    pub clamp_events: u64,
}

/// Convert one validated comfort judgement into C7's exact five-field record.
pub(crate) fn teacher_judgement_to_record(comfort: i16, at_ns: u64) -> AgentResult<TeacherRecord> {
    if !(-1..=1).contains(&comfort) {
        return Err(AgentError::InvalidTeacherSignal { comfort });
    }
    Ok(TeacherRecord {
        z: comfort > 0,
        e: 1.0 - f64::from(comfort.clamp(0, 1)),
        n: 1,
        timing: Timestamp::new(at_ns),
        supplies_confidence: false,
    })
}

/// Deliver the teacher's scalar judgement to the owned Emotion state. The
/// posterior's mean shapes expected precision; covariance shapes inferred
/// precision. The updated state is copied into the next engine snapshot, so the
/// automatic active-inference loop consumes it on its next step.
pub(crate) fn observe_teacher_signal(
    affect: &mut AffectState,
    config: &UnifiedConfig,
    comfort: i16,
) -> AgentResult<TeacherEmotion> {
    if !(-1..=1).contains(&comfort) {
        return Err(AgentError::InvalidTeacherSignal { comfort });
    }
    let params = active_inference::default_affective_params();
    let mut emotion = EmotionEngine::with_state(params, affect.continuous)
        .map_err(|error| AgentError::Model(format!("emotion adapter: {error}")))?;
    let t = affect.continuous.t + config.coupling.dt;
    let valence = affect.expected.ln();
    let input = [config.coupling.valence_gain * valence, 0.0];
    emotion
        .process(Record::set_input(t, input))
        .map_err(|error| AgentError::Model(format!("emotion adapter: {error}")))?;
    let observed = emotion
        .process_detailed(Record::observe(
            t,
            f64::from(comfort),
            [1.0, 0.0],
            config.coupling.measurement_noise,
        ))
        .map_err(|error| AgentError::Model(format!("emotion adapter: {error}")))?;
    let prior_valence = affect.expected.ln();
    let floor = config.coupling.precision_floor.ln();
    let cap = config.coupling.precision_cap.ln();
    let raw_valence = observed.m[0];
    let mut clamp_events = u64::from(raw_valence < floor || raw_valence > cap);
    let shaped_valence = raw_valence.clamp(floor, cap);
    let expected = shaped_valence.exp();
    let raw_inferred = config.coupling.precision_scale / observed.p[0][0].max(1e-12).sqrt();
    if !raw_inferred.is_finite()
        || raw_inferred < config.coupling.precision_floor
        || raw_inferred > config.coupling.precision_cap
    {
        clamp_events = clamp_events.saturating_add(1);
    }
    let inferred = raw_inferred.clamp(
        config.coupling.precision_floor,
        config.coupling.precision_cap,
    );
    affect.expected = expected;
    affect.inferred = inferred;
    affect.continuous = emotion.state();
    affect.coupled = true;
    let charge = shaped_valence - prior_valence;
    Ok(TeacherEmotion {
        charge,
        clamp_events,
    })
}
