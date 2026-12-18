//! Adapter from committed active-inference steps into the C1–C9 engine.
//!
//! The active-inference model and its borrowed `Engine` remain owned by
//! `UnifiedAgent`. This bridge owns only the metacognition engine for the
//! current operation; it is created per lesson/probe call and is never stored
//! alongside the model.

use crate::meta_cognition::{
    LogBelief,
    engine::{Engine, EngineConfig, StepInput, StepOutput},
    teacher::TeacherRecord,
    types::{LogEvidence, MetaError},
};
use active_inference::engine::EngineStep;

/// Number of bins used by the metacognition evidence belief. The lesson model
/// currently has four hidden states; other model dimensions are deterministically
/// pooled into these bins at this boundary.
const META_STATES: usize = 4;

/// A short-lived C1–C9 engine for one lesson or probe operation.
pub struct Interconnect {
    engine: Engine<META_STATES>,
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
                // Keep the default C9 budget above its break-even floor from
                // the first labelled epoch, so a fresh host can take its
                // initial steps before evidence accumulates.
                effort: (2.0, 1.0, 1.0),
                delta: 0.1,
            },
        )?;
        Ok(Self { engine })
    }

    /// Feed one already-committed active-inference result into C1–C9.
    ///
    /// `evidence_mass` is the current A/B Dirichlet concentration mass. The
    /// posterior supplies the evidence shape, while the bounded mass factor
    /// reflects how much accumulated learning supports that shape. `residual`
    /// is observation minus the posterior-expected latent-state index;
    /// `increment` is the change in expected precision since the preceding AI
    /// step. A teacher record, when present, is attached to this same C1–C9
    /// epoch.
    pub fn step(
        &mut self,
        ai_step: &EngineStep,
        observation: u16,
        previous_precision: f64,
        evidence_mass: f64,
        teacher: Option<TeacherRecord>,
    ) -> Result<StepOutput, MetaError> {
        let posterior = pooled_belief(ai_step);
        let strength = if evidence_mass.is_finite() && evidence_mass > 0.0 {
            1.0 + evidence_mass / (1.0 + evidence_mass)
        } else {
            1.0
        };
        let evidence = LogEvidence::new(std::array::from_fn(|index| {
            posterior[index].max(f64::MIN_POSITIVE).ln() * strength
        }))?;
        let predicted_state = posterior
            .iter()
            .enumerate()
            .map(|(state, probability)| state as f64 * probability)
            .sum::<f64>();
        let residual = f64::from(observation) - predicted_state;
        let increment = ai_step.expected_precision - previous_precision;
        let input = StepInput {
            evidence,
            residual,
            observation: f64::from(observation),
            increment,
            teacher,
        };
        if input.teacher.is_some() {
            self.engine.step_with_default_tau_opt_in(input)
        } else {
            self.engine.step(input)
        }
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
