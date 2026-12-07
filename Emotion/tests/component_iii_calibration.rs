//! Comprehensive Component III verification suite (paper §5.1–5.3, §9).
//!
//! Verifies the constraint-preserving factor parameterization and calibration
//! objective (§5.1), the batch calibration API with asymptotic standard errors,
//! coordinate-ambiguity (Proposition 8) likelihood invariance and the
//! observability rank-2 condition (§5.2), and the end-to-end simulation-based
//! parameter-recovery study with innovation diagnostics and misspecification
//! stress testing (§5.3).
//!
//! The assertions are calibrated to what paper §5.1 explicitly promises: the
//! *objective and its optimization*, not unbiased finite-sample recovery —
//! the MLE is not claimed to be unbiased, and the likelihood is flat in the
//! spectrum direction (§5.1). Predictive-calibration parity is the primary
//! recovery guarantee; parameter-level checks are gross-failure guards.

use emotion_engine::calibration::{
    calibrate, calibration_log_likelihood, is_observable, is_observable_schedule,
    likelihood_invariance_error, observability_matrix, parameter_recovery_study,
    predictive_log_density_per_observation, simulate_observation_stream, FactorParams,
    ObservationDesign, OptimizerConfig, StudyConfig,
};
use emotion_engine::linalg::psd_sqrt_lower;
use emotion_engine::params::ModelParams;
use emotion_engine::records::Record;

/// The canonical worked instance used throughout the paper's examples.
fn worked_model() -> ModelParams {
    let a: [[f64; 2]; 2] = [[0.8, 0.22], [0.22, 0.5]];
    let d: [[f64; 2]; 2] = [[0.3, 0.08], [0.08, 0.2]];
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

/// Deterministic optimizer configuration with a modest budget so the suite
/// stays fast while still finding the likelihood optimum reliably.
fn optimizer_cfg(restarts: usize) -> OptimizerConfig {
    OptimizerConfig {
        max_iterations: 6_000,
        max_evaluations: 150_000,
        simplex_rel_tol: 1e-7,
        regularization: 0.0,
        restarts,
        seed: 0x2026_0404,
        bounds: Some(FactorParams::default_bounds()),
    }
}

// ---------------------------------------------------------------------------
// §5.1 — constraint-preserving factor parameterization and calibration objective
// ---------------------------------------------------------------------------

#[test]
fn factor_vector_is_19d_and_round_trips_exactly() {
    let model = worked_model();
    assert_eq!(emotion_engine::FACTOR_VECTOR_LEN, 19);

    let factors = FactorParams::from_model(&model).unwrap();
    let v = factors.to_vec();
    assert_eq!(v.len(), 19);
    let parsed = FactorParams::from_vec(&v, model.t0).unwrap();
    assert_eq!(factors, parsed);

    let tol = model.tolerance;
    let rebuilt = parsed.to_model(&tol).unwrap();
    assert!(rebuilt.validate().is_ok());
    // Exact reconstruction: A = BB^T + a_min I, D = LL^T, P0 = JJ^T.
    for i in 0..2 {
        for j in 0..2 {
            assert!((rebuilt.a[i][j] - model.a[i][j]).abs() < 1e-12);
            assert!((rebuilt.diffusion()[i][j] - model.diffusion()[i][j]).abs() < 1e-12);
            assert!((rebuilt.p0[i][j] - model.p0[i][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn factor_bounds_are_consistent_and_neutral_point_is_admissible() {
    let model = worked_model();
    let factors = FactorParams::from_model(&model).unwrap();
    let (lo, hi) = FactorParams::default_bounds();
    assert_eq!(lo.len(), 19);
    assert_eq!(hi.len(), 19);
    for i in 0..19 {
        assert!(lo[i] < hi[i], "bounds must be strictly ordered at {i}");
    }
    // a_min > 0 is the strict lower bound that keeps A positive definite, and
    // the extracted factor's a_min lies within the declared bounds.
    assert!(lo[12] > 0.0);
    assert!(factors.a_min >= lo[12] && factors.a_min <= hi[12]);

    let neutral = FactorParams::neutral(0.1, 0.0);
    let tol = model.tolerance;
    let model = neutral.to_model(&tol).unwrap();
    assert!(model.validate().is_ok());
}

#[test]
fn calibration_objective_matches_engine_accumulation() {
    // §5.1 Eq. 18: the calibration objective is one streaming pass over the
    // dataset — it must equal the Engine's accumulated log-likelihood.
    let model = worked_model();
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&model, &design, 7).unwrap();

    let ll = calibration_log_likelihood(&model, &stream.records).unwrap();
    let mut engine = emotion_engine::Engine::new(model).unwrap();
    let mut total = 0.0;
    for &rec in &stream.records {
        let step = engine.process_detailed(rec).unwrap();
        if let Some(innov) = step.innovation {
            total += innov.log_density;
        }
    }
    assert!((ll - total).abs() < 1e-9, "{ll} vs {total}");
}

// ---------------------------------------------------------------------------
// §5.1 — batch calibration API and standard errors
// ---------------------------------------------------------------------------

#[test]
fn calibrate_finds_a_likelihood_optimum_and_admissible_fit() {
    let model = worked_model();
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&model, &design, 12345).unwrap();
    let ll_at_truth = calibration_log_likelihood(&model, &stream.records).unwrap();

    let result = calibrate(&model, &stream.records, &optimizer_cfg(6)).unwrap();

    // The fit is admissible and its training likelihood is at least the
    // initial (truth) model's — the optimizer maximized the objective.
    assert!(result.fitted_model.validate().is_ok());
    assert!(result.log_likelihood.is_finite());
    assert!(
        result.log_likelihood >= ll_at_truth - 1e-9,
        "fit ll {} < truth ll {}",
        result.log_likelihood,
        ll_at_truth
    );

    // The fitted factor vector lives in the declared parameterization.
    let v = result.fitted_factors.to_vec();
    assert_eq!(v.len(), 19);
    let (lo, hi) = FactorParams::default_bounds();
    for i in 0..19 {
        assert!(v[i] >= lo[i] - 1e-9 && v[i] <= hi[i] + 1e-9);
    }
}

#[test]
fn calibrate_standard_errors_are_well_formed() {
    let model = worked_model();
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&model, &design, 999).unwrap();
    let result = calibrate(&model, &stream.records, &optimizer_cfg(4)).unwrap();

    match result.standard_errors(&stream.records) {
        Some(se) => {
            // Standard errors are finite and non-negative; the factor vector
            // dimension determines their count.
            assert_eq!(se.len(), 19);
            assert!(se.iter().all(|x| x.is_finite() && *x >= 0.0));
        }
        None => {
            // A near-singular observed information is reported, not panicked on.
        }
    }
}

// ---------------------------------------------------------------------------
// §5.2 — coordinate ambiguity and observability
// ---------------------------------------------------------------------------

#[test]
fn proposition_8_likelihood_is_coordinate_invariant() {
    let model = worked_model();
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&model, &design, 4242).unwrap();

    // Orthogonal T (rotation by 0.7) — the canonical Prop. 8 transform that
    // stays inside the symmetric-A admissible class.
    let c = 0.7_f64.cos();
    let s = 0.7_f64.sin();
    let t: [[f64; 2]; 2] = [[c, -s], [s, c]];
    let transform = emotion_engine::CoordinateTransform::new(t).unwrap();

    let err =
        likelihood_invariance_error(&model, &stream.records, &transform, &model.tolerance).unwrap();
    // The likelihood is invariant up to floating-point noise only.
    assert!(err < 1e-9, "invariance error = {err}");
}

#[test]
fn non_orthogonal_transform_is_rejected_outside_the_admissible_class() {
    let model = worked_model();
    let transform = emotion_engine::CoordinateTransform::new([[1.3, 0.4], [-0.2, 0.9]]).unwrap();
    assert!(matches!(
        transform.transform_model(&model),
        Err(emotion_engine::Error::InvalidParameters(_))
    ));
}

#[test]
fn observability_rank_two_condition_matches_the_paper() {
    let model = worked_model();
    let tol = model.tolerance;

    // O = [[h^T],[h^T A]] has rank 2 for generic h.
    let obs = observability_matrix(&model.a, &[1.0, 0.0]);
    let det = obs[0][0] * obs[1][1] - obs[0][1] * obs[1][0];
    assert!(det.abs() > 1e-12);
    assert!(is_observable(&model.a, &[1.0, 0.0], &tol));
    assert!(is_observable(&model.a, &[0.0, 1.0], &tol));
    // Zero h excites nothing.
    assert!(!is_observable(&model.a, &[0.0, 0.0], &tol));

    // A time-varying schedule spans R^2 iff the stacked rows [h_i^T; h_i^T A]
    // have rank 2 (equivalently, the Gram matrix is positive definite).
    assert!(is_observable_schedule(
        &model.a,
        &[[1.0, 0.0], [0.0, 1.0], [0.3, 0.7]],
        &tol
    ));
    assert!(!is_observable_schedule(
        &model.a,
        &[[0.0, 0.0], [0.0, 0.0]],
        &tol
    ));
}

// ---------------------------------------------------------------------------
// §5.3 — simulation-based parameter-recovery study (steps 4–6)
// ---------------------------------------------------------------------------

#[test]
fn parameter_recovery_study_end_to_end() {
    let model = worked_model();
    // Use the default excited design (n = 800 over a 20-unit horizon): the
    // transient is well sampled, which is what makes the invariant spectrum
    // of A identifiable at a realistic finite-sample level (§5.3 step 3).
    // §5.1 disclaims unbiasedness of the MLE; the spectrum guard is a
    // gross-failure check, the predictive-calibration checks are primary.
    let config = StudyConfig::default();

    let report = parameter_recovery_study(&model, &config).unwrap();

    // 1. The fitted model is admissible and the training likelihood is finite.
    assert!(report.fitted_model.validate().is_ok());
    assert!(report.train_log_likelihood.is_finite());
    assert_eq!(report.train_n_observations, 800);

    // 2. Innovations under the fit are approximately standardized: mean ~ 0,
    //    variance ~ 1, no lag-1 autocorrelation (§5.3 step 4).
    assert!(
        report.innovation_mean_z.abs() < 0.2,
        "mean z = {}",
        report.innovation_mean_z
    );
    assert!(
        (report.innovation_variance_z - 1.0).abs() < 0.2,
        "var z = {}",
        report.innovation_variance_z
    );
    assert!(
        report.innovation_lag1_autocorrelation.abs() < 0.2,
        "lag1 = {}",
        report.innovation_lag1_autocorrelation
    );
    assert!((report.innovation_mean_nis - 1.0).abs() < 0.2);

    // 3. The (invariant) spectrum of A is recovered approximately. The
    //    likelihood is flat in the spectrum direction, so this is a gross
    //    failure guard, not an exactness claim.
    assert!(
        report.a_eigenvalue_relative_error < 0.6,
        "A eig rel err = {}",
        report.a_eigenvalue_relative_error
    );

    // 4. Held-out predictive density is finite and beats the out-of-distribution
    //    (misspecified) stream — the stress test of §5.3 step 6.
    assert!(report.test_predictive_log_density_per_obs.is_finite());
    assert!(
        report.test_predictive_log_density_per_obs
            > report.misspecified_predictive_log_density_per_obs
    );

    // 5. Congruence-aligned parameter errors are reported and finite.
    assert!(report.aligned_a_frobenius_error.is_finite());
    assert!(report.aligned_d_frobenius_error.is_finite());
    assert!(report.aligned_mu_error.is_finite());
    assert!(report.aligned_m0_error.is_finite());
}

#[test]
fn held_out_predictive_density_is_comparable_to_the_true_model() {
    // The primary §5.3 recovery guarantee: the fitted model predicts the
    // held-out stream about as well as the true model (predictive parity),
    // even though the raw parameters are only defined up to coordinate
    // ambiguity (Prop. 8) and the MLE is not unbiased.
    let model = worked_model();
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&model, &design, 5150).unwrap();

    let result = calibrate(&model, &stream.records, &optimizer_cfg(4)).unwrap();

    let heldout = simulate_observation_stream(&model, &design, 6160).unwrap();
    let (fit_per_obs, n1) =
        predictive_log_density_per_observation(&result.fitted_model, &heldout.records).unwrap();
    let (truth_per_obs, n2) =
        predictive_log_density_per_observation(&model, &heldout.records).unwrap();
    assert_eq!(n1, n2);
    assert!(
        (fit_per_obs - truth_per_obs).abs() < 0.05,
        "held-out predictive density: fit {fit_per_obs} vs truth {truth_per_obs}"
    );
}

#[test]
fn manual_record_stream_scores_finitely() {
    // A hand-built record stream (set_input / observe / read) is calibrated
    // end to end: the batch objective handles arbitrary record kinds.
    let model = worked_model();
    let mut records = Vec::new();
    let mut tau = 0.0;
    for i in 0..60 {
        if i % 3 == 0 {
            records.push(Record::set_input(tau, [0.1, -0.05]));
        }
        if i % 3 == 1 {
            records.push(Record::observe(tau, 0.12, [1.0, 0.5], 0.1));
        } else if i % 3 == 2 {
            records.push(Record::observe(tau, -0.07, [0.5, 1.0], 0.1));
        }
        tau += 0.2;
    }
    let result = calibrate(&model, &records, &optimizer_cfg(2)).unwrap();
    assert!(result.log_likelihood.is_finite());
    assert!(result.fitted_model.validate().is_ok());
}
