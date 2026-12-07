//! End-to-end demonstration of Component III: calibration, identifiability
//! and empirical testing (paper §5).
//!
//! The example runs the full protocol on a simulated dataset:
//!
//! 1. **§5.1 batch calibration** — build the constraint-preserving 19-d
//!    factor parameterization, maximize the streaming log-likelihood over
//!    the declared bounded domain with the documented multi-start
//!    Nelder–Mead optimizer, and report asymptotic standard errors.
//! 2. **§5.2 identifiability** — verify Proposition 8 likelihood invariance
//!    under an orthogonal coordinate transform, and the observability
//!    rank-2 condition.
//! 3. **§5.3 empirical testing** — run the simulation-based recovery study
//!    (innovation diagnostics, invariant spectrum error, held-out vs
//!    misspecified predictive density, congruence-aligned errors).
//!
//! Run with:
//!
//! ```sh
//! cargo run --example calibration
//! ```

use emotion_engine::calibration::{
    calibrate, is_observable, likelihood_invariance_error, parameter_recovery_study,
    simulate_observation_stream, CoordinateTransform, FactorParams, ObservationDesign,
    OptimizerConfig, StudyConfig,
};
use emotion_engine::linalg::psd_sqrt_lower;
use emotion_engine::params::ModelParams;

fn main() {
    // The paper §8 worked instance: a genuinely coupled two-coordinate
    // affective-dynamics model.
    let a: [[f64; 2]; 2] = [[0.8, 0.22], [0.22, 0.5]];
    let d: [[f64; 2]; 2] = [[0.3, 0.08], [0.08, 0.2]];
    let l = psd_sqrt_lower(&d);
    let model = ModelParams::new(
        a,
        [0.1, 0.05],                 // μ
        l,                           // L (D = L Lᵀ)
        [0.4, -0.1],                 // m₀
        [[0.7, 0.15], [0.15, 0.45]], // P₀
        [0.2, -0.12],                // u₀
        0.0,                         // t₀
    );

    // ---- §5.1: batch calibration on a generated dataset ---------------------
    println!("=== Component III: batch calibration (§5.1) ===");
    let design = ObservationDesign::default();
    let dataset = simulate_observation_stream(&model, &design, 2026).expect("dataset generated");
    println!(
        "calibration dataset: {} records ({} scalar observations over {:.0} time units)",
        dataset.records.len(),
        emotion_engine::calibration::observation_count(&dataset.records),
        design.horizon
    );

    let config = OptimizerConfig {
        max_iterations: 6_000,
        max_evaluations: 150_000,
        simplex_rel_tol: 1e-7,
        regularization: 0.0,
        restarts: 4,
        seed: 0x5eed,
        bounds: Some(FactorParams::default_bounds()),
    };
    let result = calibrate(&model, &dataset.records, &config).expect("calibration succeeded");
    println!(
        "fitted ∑ℓ = {:.6}  (truth on its own data: {:.6})",
        result.log_likelihood,
        emotion_engine::calibration::calibration_log_likelihood(&model, &dataset.records)
            .expect("truth likelihood")
    );

    match result.standard_errors(&dataset.records) {
        Some(se) => println!("asymptotic SEs over the 19-d factor vector: {se:?}"),
        None => println!("observed information near-singular: standard errors unavailable"),
    }

    // ---- §5.2: coordinate ambiguity and observability ------------------------
    println!("\n=== Component III: identifiability (§5.2) ===");
    let c = 0.7_f64.cos();
    let s = 0.7_f64.sin();
    let transform = CoordinateTransform::new([[c, -s], [s, c]]).expect("invertible T");
    let invariance =
        likelihood_invariance_error(&model, &dataset.records, &transform, &model.tolerance)
            .expect("invariance evaluated");
    println!("Prop. 8 likelihood invariance error under orthogonal T: {invariance:.3e}");

    let observable = is_observable(&model.a, &[1.0, 0.4], &model.tolerance);
    println!(
        "observability rank-2 condition for h = [1, 0.4]: {}",
        if observable {
            "observable"
        } else {
            "NOT observable"
        }
    );

    // ---- §5.3: simulation-based empirical testing ---------------------------
    println!("\n=== Component III: empirical testing (§5.3) ===");
    let report = parameter_recovery_study(&model, &StudyConfig::default())
        .expect("recovery study completed");
    println!("innovation moments under the fit: mean(z) = {:.4}, var(z) = {:.4}, lag-1 = {:.4}, mean(NIS) = {:.4}",
        report.innovation_mean_z,
        report.innovation_variance_z,
        report.innovation_lag1_autocorrelation,
        report.innovation_mean_nis);
    println!(
        "invariant A spectrum relative error: {:.4}",
        report.a_eigenvalue_relative_error
    );
    println!(
        "held-out predictive log density: {:.4}  (misspecified: {:.4})",
        report.test_predictive_log_density_per_obs,
        report.misspecified_predictive_log_density_per_obs
    );
    println!(
        "congruence-aligned errors: |ΔA| = {:.4}, |ΔD| = {:.4}, |Δμ| = {:.4}, |Δm₀| = {:.4}",
        report.aligned_a_frobenius_error,
        report.aligned_d_frobenius_error,
        report.aligned_mu_error,
        report.aligned_m0_error
    );
}
