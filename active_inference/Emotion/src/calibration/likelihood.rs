//! Calibration objective: the joint conditional log-likelihood (paper §5.1, Eq. 18).
//!
//! For a fixed admissible parameter set and a predictable observation/forcing
//! schedule, paper §5.1 defines the estimation objective
//!
//! ```text
//! θ̂ ∈ argmax_{θ ∈ Θ} Σᵢ ℓᵢ(θ)
//! ```
//!
//! where each `ℓᵢ(θ)` is the pre-assimilation predictive log-density of the `i`-th
//! scalar record computed by Component II (Thm 7, Eq. 16). Because every
//! objective evaluation is *one streaming pass* of the exact engine
//! (§4.1–4.3), the cost is `Θ(n)` in the number of records.
//!
//! This module evaluates that objective. It is a **definition of an estimation
//! objective**, not a claim that a unique maximum exists, that an optimizer
//! finds it, or that the estimate is unbiased (paper §5.1).

use crate::engine::Engine;
use crate::error::{Error, Result};
use crate::params::ModelParams;
use crate::records::Record;

/// Evaluate the joint conditional log-likelihood `Σᵢ ℓᵢ(θ)` of the supplied
/// observation/forcing record stream under `model` (paper §5.1, Eq. 18).
///
/// Exactly one streaming pass is performed: a fresh [`Engine`] is built from
/// `model` and each record is processed in order, accumulating the
/// pre-assimilation predictive log-densities exactly as Theorem 7 prescribes.
/// Forcing (`set_input`) and read records carry no likelihood but are processed
/// so the forcing schedule and state agree with the training design.
///
/// Returns an error — leaving nothing modified — if any record is malformed or
/// out of order (§6.1 transaction semantics). When this is used as the inner
/// routine of an optimizer, infeasible parameters are best mapped to a penalty
/// rather than propagated as an error; see
/// [`crate::calibration::optimizer`].
pub fn calibration_log_likelihood(model: &ModelParams, records: &[Record]) -> Result<f64> {
    let mut engine = Engine::new(*model)?;
    for &rec in records {
        engine.process_detailed(rec)?;
    }
    let ll = engine.state().log_likelihood;
    if !ll.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "calibration log-likelihood is non-finite".into(),
        });
    }
    Ok(ll)
}

/// Negative log-likelihood (the minimization form an optimizer consumes), or a
/// large positive penalty when the model or record stream is infeasible.
///
/// Returns `+infinity` (as `f64::INFINITY`) for any non-finite or invalid
/// configuration so a derivative-free optimizer is steered away from it without
/// panicking.
pub fn negative_log_likelihood_or_penalty(model: &ModelParams, records: &[Record]) -> f64 {
    match calibration_log_likelihood(model, records) {
        Ok(ll) if ll.is_finite() => -ll,
        _ => f64::INFINITY,
    }
}

/// Number of scalar observations (the terms `ℓᵢ` in Eq. 18) in a record stream.
/// Read and `set_input` records contribute no likelihood term.
pub fn observation_count(records: &[Record]) -> usize {
    records
        .iter()
        .filter(|r| matches!(r.kind, crate::records::RecordKind::Observe { .. }))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{psd_sqrt_lower, Mat2};
    use crate::tolerance::Tolerance;

    fn worked_model() -> ModelParams {
        let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
        let d: Mat2 = [[0.3, 0.08], [0.08, 0.2]];
        let l = psd_sqrt_lower(&d);
        ModelParams::new(
            a,
            [0.1, 0.05],
            l,
            [0.4, -0.1],
            [[0.7, 0.15], [0.15, 0.45]],
            [0.2, -0.12],
            0.0,
        )
    }

    #[test]
    fn log_likelihood_matches_engine_accumulation() {
        let model = worked_model();
        let records = [
            Record::observe(0.5, 0.3, [1.0, 0.4], 0.2),
            Record::set_input(0.5, [0.0, 0.0]),
            Record::read(1.0),
            Record::observe(1.3, -0.2, [0.2, -0.8], 0.4),
        ];
        let ll = calibration_log_likelihood(&model, &records).unwrap();
        // Manual accumulation with a single engine.
        let mut engine = Engine::new(model).unwrap();
        let mut manual = 0.0_f64;
        for &rec in &records {
            let step = engine.process_detailed(rec).unwrap();
            if let Some(innov) = step.innovation {
                manual += innov.log_density;
            }
        }
        assert!((ll - manual).abs() < 1e-15);
        assert_eq!(observation_count(&records), 2);
    }

    #[test]
    fn increasing_noise_cannot_increase_likelihood_monotonic_direction() {
        // For a fixed observation, a larger r widens the predictive variance and
        // (for an inliers) lowers the per-record density; this is a sanity guard
        // that the objective indeed depends on the model.
        let model = worked_model();
        let tol = Tolerance::default();
        let _ = tol;
        let lo = calibration_log_likelihood(&model, &[Record::observe(0.5, 0.3, [1.0, 0.4], 0.05)])
            .unwrap();
        let hi = calibration_log_likelihood(&model, &[Record::observe(0.5, 0.3, [1.0, 0.4], 5.0)])
            .unwrap();
        assert!(lo > hi, "denser predictive should yield higher log-density");
    }
}
