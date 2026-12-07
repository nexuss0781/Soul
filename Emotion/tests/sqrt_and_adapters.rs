//! Verification of SquareRootEngine, sensor whitening adapters, atomic
//! multi-record frames, and counterfactual branching (paper §2.2, §4, §6, §9).

mod common;

use common::{add, cholesky, close, cm, mm, mv, tr, Rng};
use emotion_engine::{
    assimilate_standard, linalg::inverse_symmetric, observe_with_offset, Engine, Error, Innovation,
    ModelParams, Record, ScalarObservation, SquareRootEngine, TimestampFrame, Tolerance,
    Transition, WhitenedPair,
};

fn worked_params() -> ModelParams {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let l = cholesky(&d).unwrap();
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
fn sqrt_engine_matches_joseph_on_long_irregular_and_simultaneous_stream() {
    let mut rng = Rng::new(0x5127_2026);
    let params = worked_params();
    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt_eng = SquareRootEngine::new(params).unwrap();

    let mut t = 0.0;
    for i in 0..5_000 {
        // Every 9th step is simultaneous (Δ = 0).
        if i % 9 != 0 {
            t += rng.uniform(0.005, 0.35);
        }
        match i % 5 {
            0..=2 => {
                let rec = Record::observe(
                    t,
                    rng.uniform(-1.5, 1.5),
                    [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
                    rng.uniform(0.05, 0.8),
                );
                let out_j = joseph.process_detailed(rec).unwrap();
                let out_s = sqrt_eng.process_detailed(rec).unwrap();
                assert!(close(
                    out_j.innovation.unwrap().z,
                    out_s.innovation.unwrap().z,
                    1e-12
                ));
            }
            3 => {
                let rec = Record::set_input(t, [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)]);
                joseph.process(rec).unwrap();
                sqrt_eng.process(rec).unwrap();
            }
            _ => {
                let rj = joseph.process(Record::read(t)).unwrap().unwrap();
                let rs = sqrt_eng.process(Record::read(t)).unwrap().unwrap();
                assert!(close(rj.m[0], rs.m[0], 1e-12));
                assert!(close(rj.m[1], rs.m[1], 1e-12));
                assert!(cm(&rj.p, &rs.p, 1e-12));
            }
        }
    }

    let sj = joseph.state();
    let ss = sqrt_eng.state();
    assert!(close(sj.m[0], ss.m[0], 1e-11));
    assert!(close(sj.m[1], ss.m[1], 1e-11));
    assert!(cm(&sj.p, &ss.p, 1e-11));
    assert!(close(sj.log_likelihood, ss.log_likelihood, 1e-11));
    assert_eq!(joseph.observation_count(), sqrt_eng.observation_count());
    assert!(
        (joseph.innovation_diagnostics().mean_z().unwrap()
            - sqrt_eng.innovation_diagnostics().mean_z().unwrap())
        .abs()
            < 1e-12
    );
}

#[test]
fn sqrt_and_joseph_preserve_psd_in_ill_conditioned_and_singular_regimes() {
    // Near-deterministic observation variance r = 1e-13 on a coupled prior.
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let p0 = [[1e4, 1e4 - 1e-4], [1e4 - 1e-4, 1e4]];
    let params = ModelParams::new(
        a,
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]], // D = 0 so conditioning stress is maximal
        [1.0, -1.0],
        p0,
        [0.0, 0.0],
        0.0,
    );
    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt_eng = SquareRootEngine::new(params).unwrap();

    let h = [1.0, 1.0];
    let r = 1e-13;
    let y = 0.25;

    // Naive standard subtraction Eq. 14 suffers severe cancellation here; check
    // that both Joseph and SquareRootEngine remain strictly PSD and agree.
    let innov = Innovation::new(&[1.0, -1.0], &p0, y, &h, r).unwrap();
    let (_m_std, _p_std) = assimilate_standard(&[1.0, -1.0], &p0, &innov, &h);

    joseph.process(Record::observe(0.0, y, h, r)).unwrap();
    sqrt_eng.process(Record::observe(0.0, y, h, r)).unwrap();

    let gj = joseph.gaussian_state();
    let gs = sqrt_eng.gaussian_state();
    assert!(gj.eigenvalues()[1] >= 0.0);
    assert!(gs.eigenvalues()[1] >= 0.0);
    assert!(close(gj.m[0], gs.m[0], 1e-9));
    assert!(close(gj.m[1], gs.m[1], 1e-9));
    assert!(cm(&gj.p, &gs.p, 1e-8));
}

#[test]
fn whitened_sensor_stream_matches_multivariate_kalman_filter() {
    let mut rng = Rng::new(0x6222_2026);
    let tol = Tolerance::default();
    let params = worked_params();
    let a = params.a;
    let mu = params.mu;
    let d = params.diffusion();
    let spec = emotion_engine::Spectral::new(&a, &tol).unwrap();

    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt_eng = SquareRootEngine::new(params).unwrap();

    let mut ref_t = 0.0;
    let mut ref_u = params.u0;
    let mut ref_m = params.m0;
    let mut ref_p = params.p0;
    let mut ref_ll = 0.0;
    let mut jac_sum = 0.0;

    for step in 0..40 {
        let tau = ref_t + rng.uniform(0.05, 0.35);
        let h_mat = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
        ];
        // Build SPD 2×2 correlated sensor covariance R = B Bᵀ + 0.05 I.
        let b_r = [
            [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)],
            [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)],
        ];
        let mut r_cov = mm(&b_r, &tr(&b_r));
        r_cov[0][0] += 0.05;
        r_cov[1][1] += 0.05;

        let offset = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)];
        let raw_y = [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)];

        let wp = WhitenedPair::whiten_with_offset(tau, raw_y, offset, h_mat, r_cov, &tol).unwrap();
        jac_sum += wp.log_jacobian;
        for rec in wp.records {
            joseph.process(rec).unwrap();
            sqrt_eng.process(rec).unwrap();
        }

        // Direct 2×2 multivariate continuous-discrete Kalman step.
        let tr_step = Transition::from_spectral(&spec, &d, tau - ref_t);
        let b_vec = [
            a[0][0] * mu[0] + a[0][1] * mu[1] + ref_u[0],
            a[1][0] * mu[0] + a[1][1] * mu[1] + ref_u[1],
        ];
        let m_minus = tr_step.apply_mean(&ref_m, &b_vec);
        let p_minus = tr_step.apply_cov(&ref_p);

        let y = [raw_y[0] - offset[0], raw_y[1] - offset[1]];
        let hm = mv(&h_mat, &m_minus);
        let nu = [y[0] - hm[0], y[1] - hm[1]];
        let s_mat = add(&mm(&mm(&h_mat, &p_minus), &tr(&h_mat)), &r_cov);
        let s_inv = inverse_symmetric(&s_mat).unwrap();
        let k_mat = mm(&mm(&p_minus, &tr(&h_mat)), &s_inv);
        let k_nu = mv(&k_mat, &nu);
        ref_m = [m_minus[0] + k_nu[0], m_minus[1] + k_nu[1]];

        let kh = mm(&k_mat, &h_mat);
        let i_kh = [[1.0 - kh[0][0], -kh[0][1]], [-kh[1][0], 1.0 - kh[1][1]]];
        ref_p = add(
            &mm(&mm(&i_kh, &p_minus), &tr(&i_kh)),
            &mm(&mm(&k_mat, &r_cov), &tr(&k_mat)),
        );

        let ls = cholesky(&s_mat).unwrap();
        let sinv_nu = mv(&s_inv, &nu);
        let quad = nu[0] * sinv_nu[0] + nu[1] * sinv_nu[1];
        ref_ll += -(2.0 * std::f64::consts::PI).ln() - (ls[0][0].ln() + ls[1][1].ln()) - 0.5 * quad;

        if step % 4 == 0 {
            ref_u = [rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)];
            joseph.process(Record::set_input(tau, ref_u)).unwrap();
            sqrt_eng.process(Record::set_input(tau, ref_u)).unwrap();
        }
        ref_t = tau;
    }

    let sj = joseph.state();
    let ss = sqrt_eng.state();
    assert!(close(sj.m[0], ref_m[0], 1e-12));
    assert!(close(sj.m[1], ref_m[1], 1e-12));
    assert!(cm(&sj.p, &ref_p, 1e-12));
    assert!(close(sj.log_likelihood + jac_sum, ref_ll, 1e-12));
    assert!(close(ss.log_likelihood + jac_sum, ref_ll, 1e-12));

    // Scalar offset helper check.
    let off_rec = observe_with_offset(ref_t + 0.1, 1.25, 1.0, [1.0, 0.4], 0.2).unwrap();
    assert_eq!(off_rec, Record::observe(ref_t + 0.1, 0.25, [1.0, 0.4], 0.2));
}

#[test]
fn transactional_frames_atomic_batches_and_counterfactual_branching() {
    let mut engine = Engine::new(worked_params()).unwrap();

    // Canonical §2.1 Def. 1 frame: propagate -> observations -> set_input -> read.
    let obs = [
        ScalarObservation::new(0.3, [1.0, 0.4], 0.2),
        ScalarObservation::new(-0.1, [-0.3, 0.8], 0.15),
    ];
    let frame = TimestampFrame::new(0.5, &obs, Some([-0.2, 0.3]), true);
    let reading = engine.process_frame(frame).unwrap().unwrap();

    // Compare against manual canonical sequence.
    let mut manual = Engine::new(worked_params()).unwrap();
    manual
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    manual
        .process(Record::observe(0.5, -0.1, [-0.3, 0.8], 0.15))
        .unwrap();
    manual.process(Record::set_input(0.5, [-0.2, 0.3])).unwrap();
    let manual_reading = manual.process(Record::read(0.5)).unwrap().unwrap();
    assert_eq!(reading, manual_reading);
    assert_eq!(engine.state(), manual.state());

    // Atomic batch rollback: valid records followed by a failing record must
    // leave the engine state AND diagnostics 100% unchanged (§6.1).
    let snap_state = engine.state();
    let snap_innov = *engine.innovation_diagnostics();
    let snap_num = *engine.numerical_diagnostics();

    let bad_batch = [
        Record::observe(0.8, 0.2, [1.0, 0.0], 0.3),
        Record::set_input(0.9, [0.1, 0.1]),
        Record::observe(1.0, 0.4, [0.0, 1.0], -0.05), // invalid variance!
    ];
    assert!(matches!(
        engine.process_batch_atomic(&bad_batch),
        Err(Error::InvalidVariance { r: -0.05 })
    ));
    assert_eq!(engine.state(), snap_state);
    assert_eq!(*engine.innovation_diagnostics(), snap_innov);
    assert_eq!(*engine.numerical_diagnostics(), snap_num);

    // Simultaneous batch rollback when 2nd channel has NaN.
    let bad_simul = [
        ScalarObservation::new(0.1, [1.0, 0.0], 0.2),
        ScalarObservation::new(f64::NAN, [0.0, 1.0], 0.2),
    ];
    assert!(engine
        .process_simultaneous_observations(0.7, &bad_simul)
        .is_err());
    assert_eq!(engine.state(), snap_state);

    // Counterfactual Clone branching for AGI rollout planning: two branches
    // apply distinct forcing policies without affecting the base estimator.
    let mut branch_calm = engine.clone();
    let mut branch_drive = engine.clone();
    branch_calm
        .process(Record::set_input(0.5, [0.0, 0.0]))
        .unwrap();
    branch_drive
        .process(Record::set_input(0.5, [1.5, -1.0]))
        .unwrap();
    let r_calm = branch_calm.process(Record::read(2.0)).unwrap().unwrap();
    let r_drive = branch_drive.process(Record::read(2.0)).unwrap().unwrap();
    assert_ne!(r_calm.m, r_drive.m);
    assert_eq!(engine.state(), snap_state);
}

#[test]
fn sqrt_engine_frame_batch_and_missing_observation_match_joseph() {
    // SquareRootEngine must expose the same §6.1 transactional surface as the
    // Joseph Engine (frames, simultaneous batches, atomic batches, optional
    // observations) with identical results and rollback semantics.
    let params = worked_params();

    // --- TimestampFrame parity (propagate -> observations -> input -> read).
    let obs = [
        ScalarObservation::new(0.3, [1.0, 0.4], 0.2),
        ScalarObservation::new(-0.1, [-0.3, 0.8], 0.15),
    ];
    let frame = TimestampFrame::new(0.5, &obs, Some([-0.2, 0.3]), true);
    let mut joseph = Engine::new(params).unwrap();
    let mut sqrt_eng = SquareRootEngine::new(params).unwrap();
    let rj = joseph.process_frame(frame).unwrap().unwrap();
    let rs = sqrt_eng.process_frame(frame).unwrap().unwrap();
    // The Joseph and square-root algebra agree to ~1 ULP, not bitwise.
    assert!(close(rj.m[0], rs.m[0], 1e-13));
    assert!(close(rj.m[1], rs.m[1], 1e-13));
    assert!(cm(&rj.p, &rs.p, 1e-13));
    assert!(close(joseph.state().m[0], sqrt_eng.state().m[0], 1e-14));
    assert!(cm(&joseph.state().p, &sqrt_eng.state().p, 1e-14));
    assert!(close(
        joseph.state().log_likelihood,
        sqrt_eng.state().log_likelihood,
        1e-14
    ));

    // --- Atomic batch parity, including rollback on a failing record.
    let good_batch = [
        Record::observe(0.8, 0.2, [1.0, 0.0], 0.3),
        Record::set_input(0.9, [0.1, 0.1]),
        Record::read(1.0),
    ];
    let rj = joseph.process_batch_atomic(&good_batch).unwrap().unwrap();
    let rs = sqrt_eng.process_batch_atomic(&good_batch).unwrap().unwrap();
    assert!(close(rj.m[0], rs.m[0], 1e-13));
    assert!(close(rj.m[1], rs.m[1], 1e-13));
    assert!(cm(&rj.p, &rs.p, 1e-13));
    assert_eq!(rj.tau, rs.tau);

    let snap_state = sqrt_eng.state();
    let snap_innov = *sqrt_eng.innovation_diagnostics();
    let bad_batch = [
        Record::observe(1.2, 0.1, [1.0, 0.0], 0.3),
        Record::observe(1.4, 0.4, [0.0, 1.0], -0.05), // invalid variance!
    ];
    assert!(matches!(
        sqrt_eng.process_batch_atomic(&bad_batch),
        Err(Error::InvalidVariance { r: -0.05 })
    ));
    assert_eq!(sqrt_eng.state(), snap_state);
    assert_eq!(*sqrt_eng.innovation_diagnostics(), snap_innov);

    // --- Optional (missing) observation parity: prediction only, no update.
    let innov_j = joseph
        .process_optional_observation(1.3, None, [1.0, 0.0], 0.2)
        .unwrap();
    let innov_s = sqrt_eng
        .process_optional_observation(1.3, None, [1.0, 0.0], 0.2)
        .unwrap();
    assert!(innov_j.is_none() && innov_s.is_none());
    assert!(close(joseph.state().m[0], sqrt_eng.state().m[0], 1e-14));
    assert!(close(joseph.state().m[1], sqrt_eng.state().m[1], 1e-14));
    assert!(cm(&joseph.state().p, &sqrt_eng.state().p, 1e-14));

    // Present observation through the optional path still assimilates.
    let innov_j = joseph
        .process_optional_observation(1.5, Some(0.35), [1.0, 0.4], 0.25)
        .unwrap()
        .unwrap();
    let innov_s = sqrt_eng
        .process_optional_observation(1.5, Some(0.35), [1.0, 0.4], 0.25)
        .unwrap()
        .unwrap();
    assert!(close(innov_j.z, innov_s.z, 1e-12));
    assert!(close(innov_j.log_density, innov_s.log_density, 1e-12));

    // --- Simultaneous empty frame still advances time on both engines.
    joseph.process_simultaneous_observations(1.5, &[]).unwrap();
    sqrt_eng
        .process_simultaneous_observations(1.5, &[])
        .unwrap();
    assert_eq!(joseph.current_time(), sqrt_eng.current_time());
    assert!(close(joseph.state().m[0], sqrt_eng.state().m[0], 1e-14));
}
