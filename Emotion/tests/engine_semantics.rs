//! Engine transaction semantics and streaming behavior (paper §6.1–6.2, §7).
//!
//! Validation rejections, timestamp regression, atomicity (a failed record
//! leaves the state unchanged), forcing-change ordering, read emission,
//! read-only prediction, and a long streaming run cross-checked against a
//! reference loop built from the library's public building blocks.

mod common;

use common::{Rng, cholesky, mv};
use emotion_engine::{
    Engine, Error, Innovation, ModelParams, Reading, Record, Spectral, Tolerance, Transition,
    assimilate,
};

/// The paper §8 parameter set with a valid diffusion factor.
fn worked_params() -> ModelParams {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let l = cholesky(&d).expect("D is positive definite");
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
fn rejects_invalid_parameters() {
    let mut p = worked_params();

    // Non-symmetric A.
    p.a = [[0.8, 0.25], [0.22, 0.5]];
    assert!(matches!(Engine::new(p), Err(Error::InvalidParameters(_))));

    // A not positive definite (det ≤ 0).
    p = worked_params();
    p.a = [[0.8, 0.9], [0.9, 0.5]];
    assert!(matches!(Engine::new(p), Err(Error::InvalidParameters(_))));

    // P0 not positive semidefinite.
    p = worked_params();
    p.p0 = [[1.0, 2.0], [2.0, 1.0]];
    assert!(matches!(Engine::new(p), Err(Error::InvalidParameters(_))));

    // Non-finite entries.
    p = worked_params();
    p.mu = [f64::NAN, 0.0];
    assert!(matches!(Engine::new(p), Err(Error::InvalidParameters(_))));

    p = worked_params();
    p.t0 = f64::INFINITY;
    assert!(matches!(Engine::new(p), Err(Error::InvalidParameters(_))));

    // Valid parameters are accepted.
    assert!(Engine::new(worked_params()).is_ok());
}

#[test]
fn rejects_invalid_records_atomically() {
    let mut engine = Engine::new(worked_params()).unwrap();
    engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let before = engine.state();

    // Timestamp regression.
    let err = engine
        .process(Record::observe(0.4, 0.1, [1.0, 0.0], 0.5))
        .unwrap_err();
    assert!(matches!(err, Error::TimestampRegression { tau: 0.4, .. }));
    assert_eq!(
        engine.state(),
        before,
        "state must be unchanged after rejection"
    );

    // Non-positive observation variance.
    let err = engine
        .process(Record::observe(0.6, 0.1, [1.0, 0.0], 0.0))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidVariance { r: 0.0 }));
    assert_eq!(engine.state(), before);

    let err = engine
        .process(Record::observe(0.6, 0.1, [1.0, 0.0], -1.0))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidVariance { r: -1.0 }));
    assert_eq!(engine.state(), before);

    // Non-finite observation value.
    let err = engine
        .process(Record::observe(0.6, f64::NAN, [1.0, 0.0], 0.5))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidRecord(_)));
    assert_eq!(engine.state(), before);

    // Non-finite measurement vector.
    let err = engine
        .process(Record::observe(0.6, 0.1, [f64::INFINITY, 0.0], 0.5))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidRecord(_)));
    assert_eq!(engine.state(), before);

    // Non-finite timestamp.
    let err = engine.process(Record::read(f64::NAN)).unwrap_err();
    assert!(matches!(err, Error::InvalidRecord(_)));
    assert_eq!(engine.state(), before);

    // Non-finite forcing.
    let err = engine
        .process(Record::set_input(0.6, [f64::NAN, 0.0]))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidRecord(_)));
    assert_eq!(engine.state(), before);

    // The engine still processes valid records correctly afterwards.
    engine
        .process(Record::observe(0.6, 0.1, [1.0, 0.0], 0.5))
        .unwrap();
    assert_eq!(engine.state().t, 0.6);
}

#[test]
fn set_input_applies_after_timestamp_and_read_emits() {
    let mut engine = Engine::new(worked_params()).unwrap();

    // Observation over [0, 0.5) uses the initial forcing u0 (worked instance).
    engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let state = engine.state();
    assert!((state.m[0] - 0.375179).abs() < 5.01e-7);
    assert!((state.m[1] - -0.158927).abs() < 5.01e-7);

    // Forcing change installed at 0.5; applies to the following interval.
    let u2 = [0.0, 0.0];
    engine.process(Record::set_input(0.5, u2)).unwrap();
    assert_eq!(engine.state().u, u2);

    // The change does not retroactively alter the state at 0.5.
    assert!((engine.state().m[0] - 0.375179).abs() < 5.01e-7);

    // Read at 1.0: propagate over [0.5, 1.0) with u2.
    let reading: Reading = engine.process(Record::read(1.0)).unwrap().unwrap();
    assert_eq!(reading.tau, 1.0);

    let tol = Tolerance::default();
    let spec = Spectral::new(engine.drift(), &tol).unwrap();
    let tr = Transition::from_spectral(&spec, engine.diffusion(), 0.5);
    let b = mv(engine.drift(), engine.drift_center()); // A μ + 0
    let expected_m = tr.apply_mean(&state.m, &b);
    let expected_p = tr.apply_cov(&state.p);
    for (got, want) in reading.m.iter().zip(expected_m.iter()) {
        assert!((got - want).abs() < 1e-12, "read mean mismatch");
    }
    for (row_got, row_want) in reading.p.iter().zip(expected_p.iter()) {
        for (got, want) in row_got.iter().zip(row_want.iter()) {
            assert!((got - want).abs() < 1e-12, "read covariance mismatch");
        }
    }
}

#[test]
fn read_does_not_assimilate_and_likelihood_accumulates_only_on_observe() {
    let mut engine = Engine::new(worked_params()).unwrap();
    engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let ll_after_observe = engine.state().log_likelihood;
    assert!((ll_after_observe - -0.733508).abs() < 5.01e-7);

    // A read at a later time changes neither likelihood nor the fact that no
    // measurement was assimilated.
    engine.process(Record::read(1.0)).unwrap();
    assert_eq!(engine.state().log_likelihood, ll_after_observe);

    // An input change also leaves the likelihood untouched.
    engine.process(Record::set_input(1.0, [0.1, 0.1])).unwrap();
    assert_eq!(engine.state().log_likelihood, ll_after_observe);
}

#[test]
fn predict_is_read_only_and_matches_manual_propagation() {
    let mut engine = Engine::new(worked_params()).unwrap();
    engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    let state = engine.state();

    // Prediction at a later time under a specified future forcing.
    let (m_pred, p_pred) = engine.predict(1.0, [0.0, 0.0]).unwrap();
    let tol = Tolerance::default();
    let spec = Spectral::new(engine.drift(), &tol).unwrap();
    let tr = Transition::from_spectral(&spec, engine.diffusion(), 0.5);
    let b = mv(engine.drift(), engine.drift_center());
    let m_manual = tr.apply_mean(&state.m, &b);
    let p_manual = tr.apply_cov(&state.p);
    for (got, want) in m_pred.iter().zip(m_manual.iter()) {
        assert!((got - want).abs() < 1e-12);
    }
    for (row_got, row_want) in p_pred.iter().zip(p_manual.iter()) {
        for (got, want) in row_got.iter().zip(row_want.iter()) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    // predict does not mutate the engine state.
    assert_eq!(engine.state(), state);

    // predict at the current time is the identity.
    let (m_now, p_now) = engine.predict(0.5, [0.0, 0.0]).unwrap();
    assert_eq!(m_now, state.m);
    assert_eq!(p_now, state.p);

    // Predictive parameters for a declared future measurement (§4.4).
    let (mean_y, var_y) = engine
        .predictive_measurement(1.0, [0.0, 0.0], [1.0, 0.4], 0.2)
        .unwrap();
    let h = [1.0, 0.4];
    assert!((mean_y - (h[0] * m_pred[0] + h[1] * m_pred[1])).abs() < 1e-12);
    let ph = mv(&p_pred, &h);
    assert!((var_y - (h[0] * ph[0] + h[1] * ph[1] + 0.2)).abs() < 1e-12);

    // Rejects a regression timestamp and invalid variance.
    assert!(engine.predict(0.4, [0.0, 0.0]).is_err());
    assert!(
        engine
            .predictive_measurement(1.0, [0.0, 0.0], [1.0, 0.0], 0.0)
            .is_err()
    );
}

#[test]
fn long_stream_matches_reference_loop() {
    // 100k records: irregular timestamps, interleaved observations, input
    // changes and reads. The engine result is cross-checked against a
    // reference loop composed from the library's public building blocks.
    let mut rng = Rng::new(20261205);
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let l = cholesky(&d).unwrap();
    let params = ModelParams::new(
        a,
        [0.1, 0.05],
        l,
        [0.4, -0.1],
        [[0.7, 0.15], [0.15, 0.45]],
        [0.2, -0.12],
        0.0,
    );
    let mut engine = Engine::new(params).unwrap();

    // Reference state. The engine's internal diffusion D = L Lᵀ is used so
    // both sides operate on identical matrices.
    let d = *engine.diffusion();
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();
    let mut rt = 0.0;
    let mut ru = [0.2, -0.12];
    let mut rm = [0.4, -0.1];
    let mut rp = [[0.7, 0.15], [0.15, 0.45]];
    let mut rll = 0.0;

    let n = 100_000;
    for i in 0..n {
        let tau = rt + rng.uniform(0.01, 0.2);
        let kind = i % 4;

        // Reference: every record first propagates from rt to tau with the
        // forcing in effect (the engine commits the propagated state for all
        // record kinds), then the kind-specific action is applied.
        let tr = Transition::from_spectral(&spec, &d, tau - rt);
        let b = [
            a[0][0] * 0.1 + a[0][1] * 0.05 + ru[0],
            a[1][0] * 0.1 + a[1][1] * 0.05 + ru[1],
        ];
        let mut m_c = tr.apply_mean(&rm, &b);
        let mut p_c = tr.apply_cov(&rp);

        match kind {
            0 | 1 => {
                let y = rng.uniform(-1.0, 1.0);
                let h = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
                let r = rng.uniform(0.1, 1.0);
                engine.process(Record::observe(tau, y, h, r)).unwrap();

                let innov = Innovation::new(&m_c, &p_c, y, &h, r).unwrap();
                rll += innov.log_density;
                (m_c, p_c) = assimilate(&m_c, &p_c, &innov, &h, r);
            }
            2 => {
                let u_new = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)];
                engine.process(Record::set_input(tau, u_new)).unwrap();
                ru = u_new;
            }
            _ => {
                let out = engine.process(Record::read(tau)).unwrap().unwrap();
                assert_eq!(out.tau, tau);
                assert_eq!(out.m, m_c);
                assert_eq!(out.p, p_c);
            }
        }

        rt = tau;
        rm = m_c;
        rp = p_c;
    }

    let state = engine.state();
    assert_eq!(state.t, rt);
    assert_eq!(state.u, ru);
    assert_eq!(state.m, rm);
    for (row_got, row_want) in state.p.iter().zip(rp.iter()) {
        for (got, want) in row_got.iter().zip(row_want.iter()) {
            assert!((got - want).abs() < 1e-9, "covariance drift");
        }
    }
    assert!((state.log_likelihood - rll).abs() < 1e-9);
    assert!(state.p[0][0] >= 0.0 && state.p[1][1] >= 0.0);
}

#[test]
fn with_state_resumes_exactly_from_a_snapshot() {
    // A checkpointed engine must continue as if it had never stopped: the
    // restored engine's state must equal the snapshot bit-for-bit, and its next
    // record must produce the same outcome as the uninterrupted engine's.
    let params = worked_params();
    let mut straight = Engine::new(params.clone()).unwrap();
    for step in 1..=6 {
        straight
            .process(Record::observe(
                step as f64,
                0.3 * step as f64,
                [1.0, 0.0],
                0.2,
            ))
            .unwrap();
    }
    let snapshot = straight.state();

    let mut resumed = Engine::with_state(params.clone(), snapshot).unwrap();
    assert_eq!(
        resumed.state(),
        snapshot,
        "state survives the restore exactly"
    );
    assert_eq!(resumed.current_time(), straight.current_time());
    assert_eq!(resumed.current_input(), straight.current_input());

    let record = Record::observe(7.0, -0.4, [0.0, 1.0], 0.3);
    let from_straight = straight.process_detailed(record.clone()).unwrap();
    let from_resumed = resumed.process_detailed(record).unwrap();
    assert_eq!(from_resumed.m, from_straight.m);
    assert_eq!(from_resumed.p, from_straight.p);
    assert_eq!(
        from_resumed.log_likelihood, from_straight.log_likelihood,
        "the running log-likelihood continues, it does not restart"
    );
}

#[test]
fn with_state_rejects_an_invalid_snapshot() {
    let params = worked_params();
    let mut engine = Engine::new(params.clone()).unwrap();
    engine
        .process(Record::observe(1.0, 1.0, [1.0, 0.0], 0.2))
        .unwrap();

    let mut bad = engine.state();
    bad.p = [[1.0, 2.0], [2.0, 1.0]]; // indefinite
    assert!(Engine::with_state(params.clone(), bad).is_err());

    let mut bad = engine.state();
    bad.t = -1.0; // before t0
    assert!(Engine::with_state(params.clone(), bad).is_err());

    let mut bad = engine.state();
    bad.m = [f64::NAN, 0.0];
    assert!(Engine::with_state(params, bad).is_err());
}
