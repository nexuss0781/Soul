//! Component III — calibration, identifiability and empirical testing
//! (paper §5).
//!
//! Component III turns the mathematics of Components I–II into an *estimable and
//! testable* construction. It comprises three sub-problems, each implemented as a
//! dedicated submodule:
//!
//! * **§5.1 Constraint-preserving calibration.** A factor parameterization
//!   ([`encoding`]) guarantees `A ≻ 0`, `D ⪰ 0`, `P₀ ⪰ 0` by construction, and a
//!   documented derivative-free optimizer ([`optimizer`]) maximizes the
//!   streaming joint log-likelihood ([`likelihood`]) over the unconstrained
//!   factor vector. The top-level [`calibrate`] wraps this into a single batch
//!   estimation call and reports standard errors from the observed information
//!   (§5.3 "disclose … uncertainty").
//! * **§5.2 Coordinate ambiguity and observability.** [`identifiability`]
//!   implements Proposition 8 (coordinate non-identifiability), the deterministic
//!   observability rank condition, and a likelihood-invariance check.
//! * **§5.3 A falsifiable validation protocol.** [`empirical`] provides an exact
//!   SDE simulator, a simulation-based parameter-recovery study, held-out
//!   predictive log-density evaluation, standardized-innovation diagnostics, and
//!   a misspecification stressor.
//!
//! No automatic online parameter learning is performed by the core streaming
//! engine (paper §5.1); calibration is an explicit, offline batch operation.

pub mod empirical;
pub mod encoding;
pub mod identifiability;
pub mod likelihood;
pub mod optimizer;

pub use empirical::{
    congruence_aligned_errors, congruence_alignment, eigenvalue_relative_error,
    parameter_recovery_study, predictive_log_density_per_observation, simulate_observation_stream,
    ObservationDesign, ObservationStream, SdeSimulator, StudyConfig, StudyReport,
};
pub use encoding::{model_from_factor_vec, FactorParams, FACTOR_VECTOR_LEN};
pub use identifiability::{
    is_observable, is_observable_schedule, likelihood_invariance_error, observability_matrix,
    CoordinateTransform,
};
pub use likelihood::{
    calibration_log_likelihood, negative_log_likelihood_or_penalty, observation_count,
};
pub use optimizer::{minimize, OptimizeResult, OptimizerConfig};

use crate::error::{Error, Result};
use crate::params::ModelParams;
use crate::records::Record;

/// Outcome of a batch calibration (paper §5.1, Eq. 18).
///
/// Holds the fitted model and its factor representation, the maximized joint
/// log-likelihood, and the full optimizer diagnostics. Standard errors are
/// available on demand via [`CalibrationResult::standard_errors`] (§5.3
/// "disclose … uncertainty").
#[derive(Debug, Clone)]
pub struct CalibrationResult {
    /// Fitted model `θ̂` (the maximizer of the calibration objective).
    pub fitted_model: ModelParams,
    /// Fitted constraint-preserving factor representation of `θ̂`.
    pub fitted_factors: FactorParams,
    /// Maximized joint conditional log-likelihood `Σᵢ ℓᵢ(θ̂)`.
    pub log_likelihood: f64,
    /// Optimizer diagnostics (point, objective, evaluations, convergence).
    pub optimizer: OptimizeResult,
}

impl CalibrationResult {
    /// One-line summary for logs and examples.
    pub fn summary(&self) -> String {
        format!(
            "log_likelihood={:.4} objective={:.4} evals={} iters={} converged={}",
            self.log_likelihood,
            self.optimizer.objective,
            self.optimizer.evaluations,
            self.optimizer.iterations,
            self.optimizer.converged,
        )
    }

    /// Asymptotic standard errors of the fitted factor parameters from the
    /// observed Fisher information (paper §5.3: *"disclose … uncertainty"*).
    ///
    /// The covariance is `Σ = H⁻¹` where `H` is the Hessian of the
    /// negative log-likelihood `−Σᵢ ℓᵢ(θ)` at the optimum, estimated by central
    /// finite differences. Returns `None` when the Hessian is too ill-conditioned
    /// to invert (e.g., near the coordinate-ambiguity singularity of §5.2).
    pub fn standard_errors(&self, dataset: &[Record]) -> Option<Vec<f64>> {
        let n = FACTOR_VECTOR_LEN;
        let t0 = self.fitted_model.t0;
        let tol = self.fitted_model.tolerance;
        // Negative log-likelihood of the model encoded by factor vector v.
        let nll = |v: &[f64]| -> f64 {
            match model_from_factor_vec(v, t0, &tol) {
                Ok(m) => match calibration_log_likelihood(&m, dataset) {
                    Ok(ll) if ll.is_finite() => -ll,
                    _ => f64::INFINITY,
                },
                Err(_) => f64::INFINITY,
            }
        };
        let v = self.fitted_factors.to_vec();
        let mut h = vec![vec![0.0_f64; n]; n];
        let f0 = nll(&v);
        if !f0.is_finite() {
            return None;
        }
        for i in 0..n {
            let step = (1e-3 * v[i].abs()).max(1e-4);
            // Diagonal.
            let mut vp = v.clone();
            vp[i] += step;
            let mut vm = v.clone();
            vm[i] -= step;
            let fp = nll(&vp);
            let fm = nll(&vm);
            if !fp.is_finite() || !fm.is_finite() {
                return None;
            }
            h[i][i] = (fp - 2.0 * f0 + fm) / (step * step);

            // Off-diagonal (symmetric): central cross differences.
            for j in (i + 1)..n {
                let step_j = (1e-3 * v[j].abs()).max(1e-4);
                let mut vpp = v.clone();
                vpp[i] += step;
                vpp[j] += step_j;
                let mut vpm = v.clone();
                vpm[i] += step;
                vpm[j] -= step_j;
                let mut vmp = v.clone();
                vmp[i] -= step;
                vmp[j] += step_j;
                let mut vmm = v.clone();
                vmm[i] -= step;
                vmm[j] -= step_j;
                let fpp = nll(&vpp);
                let fpm = nll(&vpm);
                let fmp = nll(&vmp);
                let fmm = nll(&vmm);
                if ![fpp, fpm, fmp, fmm].iter().all(|x| x.is_finite()) {
                    return None;
                }
                let cross = (fpp - fpm - fmp + fmm) / (4.0 * step * step_j);
                h[i][j] = cross;
                h[j][i] = cross;
            }
        }
        let cov = invert_general(&h)?;
        Some(
            cov.iter()
                .enumerate()
                .map(|(i, row)| (row[i].max(0.0)).sqrt())
                .collect(),
        )
    }
}

/// Invert a general `n × n` matrix by Gauss–Jordan elimination with partial
/// pivoting. Returns `None` if the matrix is (near) singular. No third-party
/// dependencies.
fn invert_general(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    if n == 0 || m.iter().any(|r| r.len() != n) {
        return None;
    }
    // Augmented [A | I].
    let mut a: Vec<Vec<f64>> = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            let mut eye = vec![0.0_f64; n];
            eye[i] = 1.0;
            r.extend(eye);
            r
        })
        .collect();

    for col in 0..n {
        // Partial pivot.
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-14 {
            return None; // singular
        }
        a.swap(col, piv);
        let pivot = a[col][col];
        for v in a[col].iter_mut() {
            *v /= pivot;
        }
        // Copy the normalized pivot row so each elimination step can borrow the
        // target row mutably without aliasing the pivot row.
        let pivot_row = a[col].clone();
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let factor = row[col];
                if factor != 0.0 {
                    for (rv, cv) in row.iter_mut().zip(&pivot_row) {
                        *rv -= factor * cv;
                    }
                }
            }
        }
    }

    Some(a.iter().map(|r| r[n..2 * n].to_vec()).collect())
}

/// Batch calibration of the model parameters from a calibration dataset
/// (paper §5.1, Eq. 18).
///
/// Builds the constraint-preserving factor parameterization of `init`, maximizes
/// the streaming joint log-likelihood over the unconstrained factor vector using
/// the documented Nelder–Mead optimizer, and returns the fitted model together
/// with optimizer diagnostics. Each objective evaluation is one streaming pass
/// over `dataset` (§5.1).
///
/// This is a definition of an estimation objective, not a claim that a unique
/// maximum exists, that the optimizer finds it, or that the estimate is unbiased
/// (paper §5.1). Coordinate ambiguity (§5.2) means the recovered factors are only
/// defined up to an invertible `T`.
pub fn calibrate(
    init: &ModelParams,
    dataset: &[Record],
    config: &OptimizerConfig,
) -> Result<CalibrationResult> {
    let tol = init.tolerance;
    let t0 = init.t0;
    let init_factors = FactorParams::from_model(init)?;
    let init_vec = init_factors.to_vec();

    let objective = |v: &[f64]| -> f64 {
        match model_from_factor_vec(v, t0, &tol) {
            Ok(m) => match calibration_log_likelihood(&m, dataset) {
                Ok(ll) if ll.is_finite() => {
                    let reg = config.regularization * v.iter().map(|x| x * x).sum::<f64>();
                    -ll + reg
                }
                _ => f64::INFINITY,
            },
            Err(_) => f64::INFINITY,
        }
    };

    let opt = minimize(objective, &init_vec, config);
    let fitted = model_from_factor_vec(&opt.x, t0, &tol)?;
    let ll = calibration_log_likelihood(&fitted, dataset)?;
    let factors = FactorParams::from_vec(&opt.x, t0)?;

    if !ll.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "calibrated log-likelihood is non-finite".into(),
        });
    }

    Ok(CalibrationResult {
        fitted_model: fitted,
        fitted_factors: factors,
        log_likelihood: ll,
        optimizer: opt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{psd_sqrt_lower, Mat2};

    fn true_model() -> ModelParams {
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
    fn calibrate_recovers_true_model_on_own_data() {
        // Optimizer effort for deterministic recovery.
        let cfg = OptimizerConfig {
            max_iterations: 6_000,
            max_evaluations: 400_000,
            simplex_rel_tol: 1e-7,
            regularization: 0.0,
            restarts: 6,
            seed: 0xabcd,
            bounds: Some(FactorParams::default_bounds()),
        };
        let model = true_model();
        let design = ObservationDesign::default();
        let stream = simulate_observation_stream(&model, &design, 12345).unwrap();

        let result = calibrate(&model, &stream.records, &cfg).unwrap();
        assert!(result.log_likelihood.is_finite());
        assert!(result.fitted_model.validate().is_ok());

        // The optimizer maximizes the training likelihood: the fitted model's
        // training log-likelihood must be at least the initial (truth) model's.
        let ll_at_truth = calibration_log_likelihood(&model, &stream.records).unwrap();
        assert!(
            result.log_likelihood >= ll_at_truth - 1e-9,
            "fit ll {} < truth ll {}",
            result.log_likelihood,
            ll_at_truth
        );

        // Generalization parity: on a held-out stream from the same process,
        // the fitted model's predictive log-density per observation should be
        // comparable to the truth's (the fit is a valid predictive model).
        // This — not the raw parameter values — is the recovery guarantee of
        // paper §5.1/§5.3 (the MLE is not claimed unbiased).
        let heldout = simulate_observation_stream(&model, &design, 999).unwrap();
        let (fit_held, n) =
            predictive_log_density_per_observation(&result.fitted_model, &heldout.records).unwrap();
        let (truth_held, n2) =
            predictive_log_density_per_observation(&model, &heldout.records).unwrap();
        assert_eq!(n, n2);
        assert!(
            (fit_held - truth_held).abs() < 0.05,
            "held-out predictive density: fit {fit_held} vs truth {truth_held}"
        );

        // The (invariant) spectrum of A is recovered approximately. Use the
        // shared optimal-matching metric (eigenvalues are an unordered set).
        // Paper §5.1 disclaims unbiasedness of the finite-sample MLE and the
        // likelihood is flat in the spectrum direction, so this is a gross-
        // failure guard, not an exactness claim.
        let rel = crate::calibration::empirical::eigenvalue_relative_error(
            &model.a,
            &result.fitted_model.a,
        );
        assert!(rel < 0.5, "A spectrum relative error = {rel}");
    }

    #[test]
    fn standard_errors_are_finite_and_positive_for_well_identified_fit() {
        let model = true_model();
        let design = ObservationDesign::default();
        let stream = simulate_observation_stream(&model, &design, 999).unwrap();
        let cfg = OptimizerConfig {
            max_iterations: 4_000,
            max_evaluations: 300_000,
            simplex_rel_tol: 1e-7,
            regularization: 0.0,
            restarts: 3,
            seed: 0xbeef,
            bounds: Some(FactorParams::default_bounds()),
        };
        let result = calibrate(&model, &stream.records, &cfg).unwrap();
        let se = result.standard_errors(&stream.records);
        assert!(se.is_some(), "standard errors should be computable");
        let se = se.unwrap();
        assert_eq!(se.len(), FACTOR_VECTOR_LEN);
        for &s in &se {
            assert!(s.is_finite() && s >= 0.0, "standard error = {s}");
        }
    }

    #[test]
    fn invert_general_round_trips_identity() {
        let inv = invert_general(&[vec![4.0, 1.0], vec![1.0, 3.0]]).unwrap();
        // A⁻¹ = 1/11 [[3, -1], [-1, 4]].
        assert!((inv[0][0] - 3.0 / 11.0).abs() < 1e-12);
        assert!((inv[0][1] + 1.0 / 11.0).abs() < 1e-12);
        assert!((inv[1][1] - 4.0 / 11.0).abs() < 1e-12);
    }
}
