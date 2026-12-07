//! Facade parity suite: proves that the unified API space exposes every public
//! capability, that both estimators are interchangeable behind
//! [`emotion_engine::facade::StreamingEngine`] / `NumericalHealth`, and that the
//! previously module-private APIs are reachable from one namespace.

use emotion_engine::calibration::empirical::congruence_alignment;
use emotion_engine::facade::{
    cholesky_spd, identity, MonitorableEngine, NumericalHealth, StreamingEngine, FACTOR_VECTOR_LEN,
    STATE_DIMENSION, VERSION,
};
use emotion_engine::prelude::*;
use emotion_engine::{Engine, SquareRootEngine};

fn worked_instance() -> ModelParams {
    // Paper §8 parameters; `L` is the Cholesky factor of
    // `D = [[0.3, 0.08], [0.08, 0.2]]`.
    let d: Mat2 = [[0.3, 0.08], [0.08, 0.2]];
    let l = emotion_engine::facade::psd_sqrt_lower(&d);
    ModelParams::new(
        [[0.8, 0.22], [0.22, 0.5]],
        [0.1, 0.05],
        l,
        [0.4, -0.1],
        [[0.7, 0.15], [0.15, 0.45]],
        [0.2, -0.12],
        0.0,
    )
}

fn stream() -> Vec<Record> {
    vec![
        Record::set_input(0.0, [0.2, -0.12]),
        Record::observe(0.5, 0.3, [1.0, 0.4], 0.2),
        Record::observe(0.9, -0.1, [0.0, 1.0], 0.25),
        Record::set_input(1.2, [0.0, 0.0]),
        Record::observe(1.6, 0.05, [1.0, 0.5], 0.3),
        Record::read(2.0),
    ]
}

/// Both estimators must agree record-for-record through the trait, so generic
/// downstream code cannot observe which formulation it was handed.
#[test]
fn trait_route_is_formulation_independent() {
    let params = worked_instance();
    let mut joseph = <Engine as StreamingEngine>::new_from_params(params).unwrap();
    let mut sqrt = <SquareRootEngine as StreamingEngine>::new_from_params(params).unwrap();

    for &record in &stream() {
        let a = StreamingEngine::process(&mut joseph, record).unwrap();
        let b = StreamingEngine::process(&mut sqrt, record).unwrap();
        match (a, b) {
            (Some(x), Some(y)) => {
                assert!((x.tau - y.tau).abs() < 1e-15);
                assert!((x.m[0] - y.m[0]).abs() < 1e-13 && (x.m[1] - y.m[1]).abs() < 1e-13);
                for (ra, rb) in x.p.iter().zip(y.p.iter()) {
                    for (u, v) in ra.iter().zip(rb.iter()) {
                        assert!((u - v).abs() < 1e-13);
                    }
                }
            }
            (None, None) => {}
            other => panic!("readings must agree in presence: {other:?}"),
        }

        let sa = StreamingEngine::state(&joseph);
        let sb = StreamingEngine::state(&sqrt);
        assert!((sa.t - sb.t).abs() < 1e-15);
        assert_eq!(sa.u, sb.u);
        assert!((sa.m[0] - sb.m[0]).abs() < 1e-13);
        assert!((sa.m[1] - sb.m[1]).abs() < 1e-13);
        assert!((sa.log_likelihood - sb.log_likelihood).abs() < 1e-12);
        for (ra, rb) in sa.p.iter().zip(sb.p.iter()) {
            for (x, y) in ra.iter().zip(rb.iter()) {
                assert!((x - y).abs() < 1e-13);
            }
        }
    }

    assert_eq!(
        StreamingEngine::observation_count(&joseph),
        StreamingEngine::observation_count(&sqrt)
    );
}

/// `SquareRootEngine` parity gap closure: `tolerance`, `numerical_diagnostics`,
/// `predict_state` and `predictive_distribution` now exist on both engines and
/// agree.
#[test]
fn square_root_engine_matches_joseph_accessors() {
    let params = worked_instance();
    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt = SquareRootEngine::new(params).unwrap();
    joseph
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    sqrt.process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();

    assert_eq!(joseph.tolerance(), sqrt.tolerance());

    let m_j = joseph.numerical_diagnostics();
    let m_s = sqrt.numerical_diagnostics();
    assert_eq!(m_j.checked_covariances, m_s.checked_covariances);
    assert!(m_s.checked_covariances >= 1);
    assert!(m_s.min_eigenvalue_observed.is_finite());

    let state_j = joseph.predict_state(1.4, [0.05, 0.0]).unwrap();
    let state_s = sqrt.predict_state(1.4, [0.05, 0.0]).unwrap();
    assert!((state_j.m[0] - state_s.m[0]).abs() < 1e-13);
    assert!((state_j.m[1] - state_s.m[1]).abs() < 1e-13);
    assert!((state_j.p[0][0] - state_s.p[0][0]).abs() < 1e-13);

    let pred_j = joseph
        .predictive_distribution(1.4, [0.05, 0.0], [1.0, 0.4], 0.2)
        .unwrap();
    let pred_s = sqrt
        .predictive_distribution(1.4, [0.05, 0.0], [1.0, 0.4], 0.2)
        .unwrap();
    assert!((pred_j.mean - pred_s.mean).abs() < 1e-13);
    assert!((pred_j.variance - pred_s.variance).abs() < 1e-13);
    assert!(
        (pred_j.log_density(pred_j.mean).unwrap() - pred_s.log_density(pred_s.mean).unwrap()).abs()
            < 1e-13
    );
}

/// The square-root step outcome now exposes its reconstructed covariances, so a
/// consumer never has to know about `S Sᵀ`.
#[test]
fn sqrt_step_outcome_reconstructs_covariances() {
    let mut sqrt = SquareRootEngine::new(worked_instance()).unwrap();
    let out = sqrt
        .process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let p_minus = out.predicted_covariance();
    let p = out.posterior_covariance();
    assert_eq!(p, sqrt.covariance());
    // The update can only reduce uncertainty in the Loewner order (Thm 6).
    let before = GaussianState::new(out.m_minus, p_minus, sqrt.tolerance()).unwrap();
    let after = GaussianState::new(out.m, p, sqrt.tolerance()).unwrap();
    assert!(before.loewner_dominates(&after, sqrt.tolerance()));
}

/// A dynamically chosen formulation must work: the trait is object safe.
#[test]
fn streaming_engine_is_object_safe() {
    let params = worked_instance();
    let mut boxed: Vec<Box<dyn MonitorableEngine>> = vec![
        Box::new(Engine::new(params).unwrap()),
        Box::new(SquareRootEngine::new(params).unwrap()),
    ];
    for engine in boxed.iter_mut() {
        for &record in &stream() {
            engine.process(record).unwrap();
        }
        assert_eq!(engine.observation_count(), 3);
        assert!(engine.current_time() == 2.0);
        assert!(
            (engine.innovation_diagnostics().log_likelihood() - engine.state().log_likelihood)
                .abs()
                < 1e-12
        );
        assert!(engine.numerical_diagnostics().checked_covariances >= 1);

        assert!(engine.predictive_at_current([1.0, 0.0], 0.1).is_ok());
    }
}

/// Counterfactual branching is part of the contract: `Clone` forks a stream
/// without mutating the primary one.
#[test]
fn counterfactual_branching_through_facade() {
    let mut primary = Engine::new(worked_instance()).unwrap();
    primary
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();

    let mut optimistic = primary.clone();
    let mut pessimistic = primary.clone();
    optimistic
        .process(Record::set_input(1.0, [1.0, 1.0]))
        .unwrap();
    pessimistic
        .process(Record::set_input(1.0, [-1.0, -1.0]))
        .unwrap();

    let a = optimistic.predict_state(3.0, [1.0, 1.0]).unwrap();
    let b = pessimistic.predict_state(3.0, [-1.0, -1.0]).unwrap();
    let unchanged = primary.predict_state(3.0, [1.0, 1.0]).unwrap();

    // Forks diverge in opposite directions; the primary stream is untouched.
    assert!(a.m[0] > b.m[0] && a.m[1] > b.m[1]);
    assert_eq!(primary.current_time(), 0.5);
    assert_eq!(primary.observation_count(), 1);
    assert!(unchanged.m[0].is_finite());

    // A fresh engine that only sees the primary history reproduces `unchanged`
    // exactly: `Clone` forking leaks no state between branches.
    let mut replay = Engine::new(worked_instance()).unwrap();
    replay
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let replay_pred = replay.predict_state(3.0, [1.0, 1.0]).unwrap();
    assert_eq!(replay_pred.m, unchanged.m);
}

/// Everything that used to be reachable only through a deep module path is now
/// also reachable from the crate root and from the facade's grouped namespaces.
#[test]
fn previously_hidden_apis_are_exposed() {
    let model = worked_instance();

    // Linear algebra substrate at the crate root.
    let a: Mat2 = emotion_engine::facade::transpose(&[[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(a, [[1.0, 3.0], [2.0, 4.0]]);
    assert!(emotion_engine::facade::all_finite(&a));
    assert_eq!(emotion_engine::facade::trace(&a), 5.0);
    assert!(cholesky_spd(&model.a).is_some());
    assert_eq!(identity(), [[1.0, 0.0], [0.0, 1.0]]);

    // Component I diagnostics at the crate root.
    let spec = emotion_engine::Spectral::new(&model.a, &model.tolerance).unwrap();
    let reconstructed = emotion_engine::reconstruct(&spec);
    for (ra, rb) in reconstructed.iter().zip(model.a.iter()) {
        for (x, y) in ra.iter().zip(rb.iter()) {
            assert!((x - y).abs() < 1e-15);
        }
    }
    let c = emotion_engine::stationary_covariance(&spec, &model.diffusion());
    let residual = emotion_engine::lyapunov_residual(&model.a, &c, &model.diffusion());
    assert!(residual[0][0].abs() < 1e-12);
    let discrete = emotion_engine::stationary_residual(&spec, &model.diffusion(), 0.75);
    assert!(discrete[0][0].abs() < 1e-12);

    // Calibration protocol helpers at the crate root.
    let v = emotion_engine::calibration::FactorParams::from_model(&model)
        .unwrap()
        .to_vec();
    assert_eq!(v.len(), FACTOR_VECTOR_LEN);
    let round_trip = emotion_engine::model_from_factor_vec(&v, 0.0, &model.tolerance).unwrap();
    assert!(emotion_engine::calibration_log_likelihood(&round_trip, &[]).unwrap() == 0.0);
    let records = stream();
    let nll = emotion_engine::negative_log_likelihood_or_penalty(&model, &records);
    assert!(nll.is_finite());
    assert_eq!(
        emotion_engine::observation_count(&records),
        3,
        "three observe records in the stream"
    );

    // Congruence alignment: previously private, referenced by the README.
    let t = congruence_alignment(&model, &model);
    assert!((t[0][0] - 1.0).abs() < 1e-12 && t[0][1].abs() < 1e-12);
    let (ea, ed, emu, em0) = emotion_engine::congruence_aligned_errors(&model, &model);
    assert!(ea < 1e-12 && ed < 1e-12 && emu < 1e-12 && em0 < 1e-12);
    assert!(emotion_engine::eigenvalue_relative_error(&model.a, &model.a) < 1e-12);

    // Predictive log density per observation.
    let design = emotion_engine::ObservationDesign {
        horizon: 2.0,
        n_observations: 20,
        h_vectors: vec![[1.0, 0.0], [0.0, 1.0]],
        variance: 0.1,
        steady_forcing: [0.0, 0.0],
    };
    let generated = emotion_engine::simulate_observation_stream(&model, &design, 7).unwrap();
    let per_obs =
        emotion_engine::predictive_log_density_per_observation(&model, &generated.records).unwrap();
    assert!(
        per_obs.0.is_finite() && per_obs.1 == emotion_engine::observation_count(&generated.records)
    );
}

/// `NumericalHealth` is the read-only monitoring handle; a health endpoint can
/// depend on it without being able to mutate the stream.
#[test]
fn numerical_health_is_a_read_only_view() {
    fn health<E: NumericalHealth>(engine: &E) -> (u64, f64, [f64; 2]) {
        let diag = engine.innovation_diagnostics();
        (
            engine.numerical_diagnostics().checked_covariances,
            diag.log_likelihood(),
            *engine.drift_center(),
        )
    }

    let params = worked_instance();
    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt = SquareRootEngine::new(params).unwrap();
    joseph
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    sqrt.process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();

    let (jc, jl, jmu) = health(&joseph);
    let (sc, sl, smu) = health(&sqrt);
    assert_eq!(jc, sc);
    assert_eq!(jmu, smu);
    assert!((jl - sl).abs() < 1e-13);
    // `A` is recoverable from the spectral view on either formulation.
    assert_eq!(joseph.drift(), sqrt.drift());
    assert_eq!(joseph.spectral(), sqrt.spectral());
}

/// The facade's constants and version accessor are the documented contract.
#[test]
fn facade_metadata_constants() {
    assert_eq!(STATE_DIMENSION, 2);
    assert_eq!(FACTOR_VECTOR_LEN, 19);
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    assert!(!VERSION.is_empty());
}

/// The prelude is sufficient on its own for a complete streaming workload.
#[test]
fn prelude_is_self_sufficient_for_streaming() {
    let params = worked_instance();
    let mut engine = Engine::new(params).unwrap();
    let mut sqrt_engine = SquareRootEngine::new(params).unwrap();

    for &record in &stream() {
        engine.process(record).unwrap();
        sqrt_engine.process(record).unwrap();
    }

    let reading = engine
        .process(Record::read(2.4))
        .unwrap()
        .expect("read emits a distribution");
    let state = engine.gaussian_state();
    assert_eq!(reading.m, state.m);
    assert_eq!(reading.p, state.p);

    let innov = engine.last_innovation().expect("observations recorded");
    assert!(innov.z.is_finite() && innov.s > 0.0);
    let diag = engine.innovation_diagnostics();
    assert_eq!(diag.count(), 3);
    assert!(diag.mean_z().is_some());

    let planned = engine
        .predict_schedule(&[
            ForcingSegment::new(0.5, [0.0, 0.0]),
            ForcingSegment::new(0.5, [0.25, -0.1]),
        ])
        .unwrap();
    assert!(planned.m[0].is_finite());

    let whitened = WhitenedPair::whiten(
        2.5,
        [0.1, -0.05],
        [[1.0, 0.2], [-0.3, 0.9]],
        [[0.20, 0.06], [0.06, 0.18]],
        &Tolerance::default(),
    )
    .unwrap();
    engine.process_batch_atomic(&whitened.records).unwrap();
}

/// Every `Error` variant is reachable and propagates through the facade instead
/// of being swallowed.
#[test]
fn facade_propagates_transactional_errors() {
    let mut engine = Engine::new(worked_instance()).unwrap();
    engine
        .process(Record::observe(1.0, 0.0, [1.0, 0.0], 0.1))
        .unwrap();
    let before = engine.state();

    let late = StreamingEngine::process(&mut engine, Record::read(0.5));
    assert!(matches!(late, Err(Error::TimestampRegression { .. })));
    assert_eq!(engine.state(), before, "a rejected record must not commit");

    let bad_variance =
        StreamingEngine::process(&mut engine, Record::observe(2.0, 0.0, [1.0, 0.0], 0.0));
    assert!(matches!(bad_variance, Err(Error::InvalidVariance { .. })));
    assert_eq!(engine.state(), before);

    assert!(ModelParams::new(
        [[1.0, 2.0], [2.0, 1.0]], // indefinite A
        [0.0, 0.0],
        [[1.0, 0.0], [0.0, 1.0]],
        [0.0, 0.0],
        [[1.0, 0.0], [0.0, 1.0]],
        [0.0, 0.0],
        0.0,
    )
    .validate()
    .is_err());
}

/// The facade must stay *additive*: every documented module path still resolves.
/// This is a compile-time assertion — the body only needs to type-check.
#[test]
#[allow(unused_imports)]
fn original_module_paths_still_resolve() {
    use emotion_engine::adapter::WhitenedPair as _W;
    use emotion_engine::calibration::empirical::StudyReport as _SR;
    use emotion_engine::calibration::encoding::FactorParams as _FP;
    use emotion_engine::calibration::identifiability::CoordinateTransform as _CT;
    use emotion_engine::calibration::likelihood::observation_count as _oc;
    use emotion_engine::calibration::optimizer::OptimizerConfig as _OC;
    use emotion_engine::diagnostics::sanitize_covariance as _sc;
    use emotion_engine::engine::Engine as _E;
    use emotion_engine::equilibrium::stationary_residual as _sr;
    use emotion_engine::error::Error as _Err;
    use emotion_engine::estimation::ForcingSegment as _FS;
    use emotion_engine::linalg::mul as _mul;
    use emotion_engine::params::ModelParams as _MP;
    use emotion_engine::records::Record as _R;
    use emotion_engine::spectral::reconstruct as _recon;
    use emotion_engine::sqrt_filter::SquareRootEngine as _SQ;
    use emotion_engine::state::GaussianState as _GS;
    use emotion_engine::tolerance::Tolerance as _T;
    use emotion_engine::transition::Transition as _Tr;

    // The facade names the same items, not wrappers.
    let a: emotion_engine::facade::Mat2 = [[1.0, 0.0], [0.0, 1.0]];
    let b: emotion_engine::linalg::Mat2 = a;
    assert_eq!(a, b);
    assert_eq!(
        core::any::type_name::<emotion_engine::facade::Engine>(),
        core::any::type_name::<emotion_engine::engine::Engine>()
    );
}
