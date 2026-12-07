//! Comprehensive Component II verification suite (paper §4.1–4.4, §6.1–6.3, §9).
//!
//! Verifies Theorems 5, 6, and 7, equilibrium-shifted prediction, large-gap
//! stationary limits, simultaneous update commutativity, singular covariance /
//! diffusion regimes, 50,000-step standardized innovation normality and
//! misspecification detection, and variable-forcing + missing-observation
//! equivalence against an independent joint-Gaussian Cholesky oracle.

mod common;

use common::{add, cholesky, close, cm, dot, mm, mv, tr, Rng};
use emotion_engine::{
    assimilate_standard, covariance_reduction, equilibrium_point, observe_update,
    predict_mean_equilibrium, predict_step, stationary_covariance, Engine, ForcingSegment,
    GaussianState, ModelParams, Record, Spectral, Tolerance, Transition,
};

/// Solve a general `K × K` symmetric positive-definite linear system `A x = b`
/// via Cholesky factorization (used only by the test batch oracle).
fn cholesky_vec(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            l[i][j] = if i == j {
                (a[i][i] - s).sqrt()
            } else {
                (a[i][j] - s) / l[j][j]
            };
        }
    }
    l
}

fn solve_spd_vec(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let l = cholesky_vec(a);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
        y[i] = (b[i] - s) / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = ((i + 1)..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (y[i] - s) / l[i][i];
    }
    x
}

#[test]
fn theorem5_prediction_identities_and_stationary_limit() {
    let mut rng = Rng::new(0x4105_2026);
    let tol = Tolerance::default();

    for _ in 0..50 {
        let p = rng.uniform(0.3, 1.8);
        let r = rng.uniform(0.3, 1.8);
        let q = rng.uniform(-0.6, 0.6) * (p * r).sqrt();
        let a = [[p, q], [q, r]];
        let l = [
            [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)],
            [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)],
        ];
        let d = mm(&l, &tr(&l));
        let mu = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
        let u = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
        let m0 = [rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)];
        let b_p = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
        ];
        let p0 = mm(&b_p, &tr(&b_p));
        let delta = rng.uniform(0.02, 2.5);

        let spec = Spectral::new(&a, &tol).unwrap();
        let pred = predict_step(&m0, &p0, &spec, &a, &mu, &d, &u, delta).unwrap();
        let eq_mean = predict_mean_equilibrium(&m0, &pred.transition, &a, &mu, &u);
        assert!(close(pred.m_minus[0], eq_mean[0], 1e-13));
        assert!(close(pred.m_minus[1], eq_mean[1], 1e-13));

        // Large-gap limit Δ → ∞ converges to stationary N(x*, C) of Thm 4
        // without exponential underflow producing NaN (§6.3).
        let x_star = equilibrium_point(&a, &mu, &u);
        let c_inf = stationary_covariance(&spec, &d);
        for &big_delta in &[1_000.0, 1e6, 1e100] {
            let asym = predict_step(&m0, &p0, &spec, &a, &mu, &d, &u, big_delta).unwrap();
            assert!(close(asym.m_minus[0], x_star[0], 1e-12));
            assert!(close(asym.m_minus[1], x_star[1], 1e-12));
            assert!(cm(&asym.p_minus, &c_inf, 1e-12));
        }
    }

    // Multi-segment piecewise-constant prediction matches Engine state evolution.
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
    let engine = Engine::new(params).unwrap();
    let segs = [
        ForcingSegment::new(0.35, [0.2, -0.12]),
        ForcingSegment::new(0.45, [-0.3, 0.25]),
        ForcingSegment::new(0.60, [0.05, 0.1]),
    ];
    let predicted = engine.predict_schedule(&segs).unwrap();

    let mut replay = engine.clone();
    replay
        .process(Record::set_input(0.35, [-0.3, 0.25]))
        .unwrap();
    replay
        .process(Record::set_input(0.80, [0.05, 0.1]))
        .unwrap();
    let reading = replay.process(Record::read(1.40)).unwrap().unwrap();
    assert!(close(predicted.m[0], reading.m[0], 1e-14));
    assert!(close(predicted.m[1], reading.m[1], 1e-14));
    assert!(cm(&predicted.p, &reading.p, 1e-14));
}

#[test]
fn theorem6_posterior_optimality_commutativity_and_singular_regimes() {
    let mut rng = Rng::new(0x4206_2026);
    let tol = Tolerance::default();

    // 1. Algebraic equivalence Eq. 14 == Eq. 15, Loewner dominance P⁻ ⪰ P⁺,
    //    and MMSE optimality across 50 randomized prior/measurement pairs.
    for _ in 0..50 {
        let m_minus = [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)];
        let b = [
            [rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)],
            [rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)],
        ];
        let p_minus = mm(&b, &tr(&b));
        let h = [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)];
        let r = rng.uniform(0.05, 1.5);
        let y = rng.uniform(-2.0, 2.0);

        let upd = observe_update(&m_minus, &p_minus, y, &h, r, &tol).unwrap();
        let (m_std, p_std) = assimilate_standard(&m_minus, &p_minus, &upd.innovation, &h);
        assert!(close(upd.m_plus[0], m_std[0], 1e-13));
        assert!(close(upd.m_plus[1], m_std[1], 1e-13));
        assert!(cm(&upd.p_plus, &p_std, 1e-12));

        let red = covariance_reduction(&p_minus, &upd.innovation, &h);
        let reconstructed_prior = add(&upd.p_plus, &red);
        assert!(cm(&reconstructed_prior, &p_minus, 1e-12));

        let prior_state = GaussianState::new(m_minus, p_minus, &tol).unwrap();
        let post_state = upd.posterior_state();
        assert!(prior_state.loewner_dominates(&post_state, &tol));
        assert!(post_state.mmse_trace() <= prior_state.mmse_trace() + 1e-14);

        // MMSE optimality: any displaced candidate has strictly larger conditional MSE.
        let candidate = [upd.m_plus[0] + 0.25, upd.m_plus[1] - 0.15];
        assert!(post_state.expected_squared_error(&candidate) > post_state.mmse_trace() + 0.08);
    }

    // 2. Simultaneous independent scalar updates commute in exact posterior
    //    AND cumulative log-likelihood (paper §4.2, Thm 6 & Thm 7).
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
    let mut eng_ab = Engine::new(params).unwrap();
    let mut eng_ba = Engine::new(params).unwrap();

    let obs_a = Record::observe(0.6, 0.35, [1.0, 0.4], 0.18);
    let obs_b = Record::observe(0.6, -0.22, [-0.3, 0.9], 0.27);

    eng_ab.process(obs_a).unwrap();
    eng_ab.process(obs_b).unwrap();

    eng_ba.process(obs_b).unwrap();
    eng_ba.process(obs_a).unwrap();

    let sab = eng_ab.state();
    let sba = eng_ba.state();
    assert!(close(sab.m[0], sba.m[0], 1e-14));
    assert!(close(sab.m[1], sba.m[1], 1e-14));
    assert!(cm(&sab.p, &sba.p, 1e-14));
    assert!(close(sab.log_likelihood, sba.log_likelihood, 1e-14));

    // 3. Singular P₀ (rank 1 and rank 0) and singular D = 0 (paper §2.1, §4.2).
    let deterministic_params = ModelParams::new(
        a,
        [0.1, 0.05],
        [[0.0, 0.0], [0.0, 0.0]], // L = 0 => D = 0
        [0.4, -0.1],
        [[0.0, 0.0], [0.0, 0.0]], // P₀ = 0
        [0.2, -0.12],
        0.0,
    );
    let mut det_eng = Engine::new(deterministic_params).unwrap();
    let out = det_eng
        .process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();
    // With P₀ = 0 and D = 0, P⁻ = 0, gain k = 0, m⁺ = m⁻, P⁺ = 0, s = r.
    assert_eq!(out.innovation.unwrap().k, [0.0, 0.0]);
    assert_eq!(out.innovation.unwrap().s, 0.2);
    assert_eq!(out.m, out.m_minus);
    assert_eq!(out.p, [[0.0, 0.0], [0.0, 0.0]]);

    // Rank-1 prior covariance with rank-1 diffusion factor.
    let rank1_params = ModelParams::new(
        a,
        [0.1, 0.05],
        [[0.3, 0.0], [0.3, 0.0]],
        [0.4, -0.1],
        [[0.5, 0.5], [0.5, 0.5]],
        [0.0, 0.0],
        0.0,
    );
    let mut rank1_eng = Engine::new(rank1_params).unwrap();
    for step in 1..=20 {
        rank1_eng
            .process(Record::observe(step as f64 * 0.1, 0.1, [1.0, -1.0], 1e-8))
            .unwrap();
    }
    let gs = rank1_eng.gaussian_state();
    assert!(gs.eigenvalues()[1] >= -1e-12);
}

#[test]
fn theorem7_standardized_innovations_and_misspecification_detection() {
    let mut rng = Rng::new(0x4307_2026);
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let mu = [0.1, 0.05];
    let l = cholesky(&d).unwrap();
    let m0 = [0.4, -0.1];
    let p0 = [[0.7, 0.15], [0.15, 0.45]];
    let lp0 = cholesky(&p0).unwrap();
    let u0 = [0.2, -0.12];

    let true_params = ModelParams::new(a, mu, l, m0, p0, u0, 0.0);
    let mut well_specified = Engine::new(true_params).unwrap();

    // Misspecified model: wrong drift center and severely underestimated diffusion.
    let misspecified_params = ModelParams::new(
        [[0.25, 0.0], [0.0, 0.25]],
        [1.2, -0.9],
        [[0.02, 0.0], [0.0, 0.02]],
        m0,
        p0,
        u0,
        0.0,
    );
    let mut misspecified = Engine::new(misspecified_params).unwrap();

    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();

    // Draw initial true state X₀ ~ N(m₀, P₀).
    let z0 = [rng.gauss(), rng.gauss()];
    let mut x = [
        m0[0] + lp0[0][0] * z0[0],
        m0[1] + lp0[1][0] * z0[0] + lp0[1][1] * z0[1],
    ];
    let mut t = 0.0;
    let mut u = u0;

    const STEPS: usize = 50_000;
    for step in 0..STEPS {
        let delta = rng.uniform(0.02, 0.25);
        let tau = t + delta;
        let tr = Transition::from_spectral(&spec, &d, delta);
        let b = [
            a[0][0] * mu[0] + a[0][1] * mu[1] + u[0],
            a[1][0] * mu[0] + a[1][1] * mu[1] + u[1],
        ];
        let mean_next = tr.apply_mean(&x, &b);
        let lq = cholesky(&tr.q).unwrap();
        let w = [rng.gauss(), rng.gauss()];
        x = [
            mean_next[0] + lq[0][0] * w[0],
            mean_next[1] + lq[1][0] * w[0] + lq[1][1] * w[1],
        ];

        // Consistent physical measurement geometry with irregular jitter so
        // dynamic misspecification manifests in lag-1 innovation correlation.
        let h = if step % 2 == 0 {
            [
                1.0 + rng.uniform(-0.1, 0.1),
                0.35 + rng.uniform(-0.05, 0.05),
            ]
        } else {
            [
                0.35 + rng.uniform(-0.05, 0.05),
                0.95 + rng.uniform(-0.1, 0.1),
            ]
        };
        let r = rng.uniform(0.08, 0.45);
        let y = dot(&h, &x) + r.sqrt() * rng.gauss();

        well_specified
            .process(Record::observe(tau, y, h, r))
            .unwrap();
        misspecified.process(Record::observe(tau, y, h, r)).unwrap();

        if step % 7 == 0 {
            u = [rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)];
            well_specified.process(Record::set_input(tau, u)).unwrap();
            misspecified.process(Record::set_input(tau, u)).unwrap();
        }
        t = tau;
    }

    let diag = well_specified.innovation_diagnostics();
    assert_eq!(diag.count(), STEPS as u64);
    assert!(
        diag.mean_z().unwrap().abs() < 0.015,
        "well-specified mean_z = {}",
        diag.mean_z().unwrap()
    );
    assert!(
        (diag.variance_z().unwrap() - 1.0).abs() < 0.025,
        "well-specified var_z = {}",
        diag.variance_z().unwrap()
    );
    assert!(
        diag.skewness_z().unwrap().abs() < 0.05,
        "well-specified skew_z = {}",
        diag.skewness_z().unwrap()
    );
    assert!(
        diag.excess_kurtosis_z().unwrap().abs() < 0.08,
        "well-specified kurt_z = {}",
        diag.excess_kurtosis_z().unwrap()
    );
    assert!(
        diag.lag1_autocorrelation().unwrap().abs() < 0.02,
        "well-specified lag1 = {}",
        diag.lag1_autocorrelation().unwrap()
    );
    assert!(
        (diag.mean_nis().unwrap() - 1.0).abs() < 0.025,
        "well-specified mean_nis = {}",
        diag.mean_nis().unwrap()
    );

    // Misspecified model exhibits higher surprise (worse log-likelihood, NIS >> 1)
    // and nonzero residual autocorrelation (§4.3).
    let bad = misspecified.innovation_diagnostics();
    assert!(bad.mean_nis().unwrap() > 2.0);
    assert!(bad.lag1_autocorrelation().unwrap().abs() > 0.1);
    assert!(diag.log_likelihood() > bad.log_likelihood());
}

#[test]
fn variable_forcing_and_missing_observations_match_joint_gaussian_oracle() {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let l = cholesky(&d).unwrap();
    let mu = [0.1, 0.05];
    let m0 = [0.4, -0.1];
    let p0 = [[0.7, 0.15], [0.15, 0.45]];
    let u0 = [0.2, -0.12];

    let params = ModelParams::new(a, mu, l, m0, p0, u0, 0.0);
    let mut engine = Engine::new(params).unwrap();

    // Event schedule including:
    // - simultaneous observations (t = 0.45 twice),
    // - mid-stream forcing changes (t = 0.20 and t = 0.70),
    // - predictable missing observations (`None` at t = 0.33 and t = 0.95),
    // - final read at t = 1.25.
    #[derive(Clone, Copy)]
    enum Event {
        Obs(f64, Option<f64>, [f64; 2], f64),
        Input(f64, [f64; 2]),
        Read(f64),
    }

    let events = [
        Event::Obs(0.12, Some(0.28), [1.0, 0.4], 0.20),
        Event::Input(0.20, [-0.35, 0.18]),
        Event::Obs(0.33, None, [0.6, -0.5], 0.15), // absent observation!
        Event::Obs(0.45, Some(-0.15), [0.3, -0.8], 0.30),
        Event::Obs(0.45, Some(0.42), [0.9, 0.5], 0.16), // simultaneous!
        Event::Input(0.70, [0.15, 0.05]),
        Event::Obs(0.88, Some(0.09), [-0.4, 1.0], 0.22),
        Event::Obs(0.95, None, [1.0, 0.0], 0.25), // absent observation!
        Event::Obs(1.10, Some(-0.11), [0.2, 0.9], 0.19),
        Event::Read(1.25),
    ];

    // Run streaming engine.
    let mut final_reading = None;
    for ev in events {
        match ev {
            Event::Obs(tau, y_opt, h, r) => {
                engine
                    .process_optional_observation(tau, y_opt, h, r)
                    .unwrap();
            }
            Event::Input(tau, u_new) => {
                engine.process(Record::set_input(tau, u_new)).unwrap();
            }
            Event::Read(tau) => {
                final_reading = engine.process(Record::read(tau)).unwrap();
            }
        }
    }
    let final_reading = final_reading.unwrap();

    // ---- Independent batch joint-Gaussian oracle over the full schedule ----
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();
    let mut prev_t = 0.0;
    let mut cur_u = u0;
    let mut mean_x = m0;
    let mut cov_x = p0;

    let mut step_means = Vec::new();
    let mut step_covs = Vec::new();
    let mut step_fs = Vec::new();
    let mut obs_indices = Vec::new();
    let mut obs_hs = Vec::new();
    let mut obs_rs = Vec::new();
    let mut obs_ys = Vec::new();

    for (idx, ev) in events.iter().enumerate() {
        let tau = match *ev {
            Event::Obs(t, ..) | Event::Input(t, _) | Event::Read(t) => t,
        };
        let tr_step = Transition::from_spectral(&spec, &d, tau - prev_t);
        let b = [
            a[0][0] * mu[0] + a[0][1] * mu[1] + cur_u[0],
            a[1][0] * mu[0] + a[1][1] * mu[1] + cur_u[1],
        ];
        mean_x = tr_step.apply_mean(&mean_x, &b);
        cov_x = tr_step.apply_cov(&cov_x);

        step_means.push(mean_x);
        step_covs.push(cov_x);
        step_fs.push(tr_step.f);

        match *ev {
            Event::Obs(_, Some(y), h, r) => {
                obs_indices.push(idx);
                obs_hs.push(h);
                obs_rs.push(r);
                obs_ys.push(y);
            }
            Event::Obs(_, None, _, _) | Event::Read(_) => {}
            Event::Input(_, u_new) => {
                cur_u = u_new;
            }
        }
        prev_t = tau;
    }

    let m_cnt = obs_indices.len();
    let last_idx = events.len() - 1;
    let mut s_joint = vec![vec![0.0; m_cnt]; m_cnt];
    for a_i in 0..m_cnt {
        for b_j in 0..=a_i {
            let idx_i = obs_indices[a_i];
            let idx_j = obs_indices[b_j];
            let mut cross = step_covs[idx_j];
            for f in &step_fs[(idx_j + 1)..=idx_i] {
                cross = mm(f, &cross);
            }
            let val = dot(&obs_hs[a_i], &mv(&cross, &obs_hs[b_j]))
                + if a_i == b_j { obs_rs[a_i] } else { 0.0 };
            s_joint[a_i][b_j] = val;
            s_joint[b_j][a_i] = val;
        }
    }

    let residuals: Vec<f64> = (0..m_cnt)
        .map(|k| obs_ys[k] - dot(&obs_hs[k], &step_means[obs_indices[k]]))
        .collect();
    let sol = solve_spd_vec(&s_joint, &residuals);

    let mut cross_to_last = Vec::with_capacity(m_cnt);
    for k in 0..m_cnt {
        let idx_k = obs_indices[k];
        let mut cross = step_covs[idx_k];
        for f in &step_fs[(idx_k + 1)..=last_idx] {
            cross = mm(f, &cross);
        }
        cross_to_last.push(mv(&cross, &obs_hs[k]));
    }

    let batch_m = [
        step_means[last_idx][0]
            + (0..m_cnt)
                .map(|k| cross_to_last[k][0] * sol[k])
                .sum::<f64>(),
        step_means[last_idx][1]
            + (0..m_cnt)
                .map(|k| cross_to_last[k][1] * sol[k])
                .sum::<f64>(),
    ];
    let mut batch_p = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let col_i: Vec<f64> = (0..m_cnt).map(|k| cross_to_last[k][i]).collect();
            let col_j: Vec<f64> = (0..m_cnt).map(|k| cross_to_last[k][j]).collect();
            let solved_j = solve_spd_vec(&s_joint, &col_j);
            let corr: f64 = col_i.iter().zip(solved_j.iter()).map(|(x, y)| x * y).sum();
            batch_p[i][j] = step_covs[last_idx][i][j] - corr;
        }
    }

    let l_joint = cholesky_vec(&s_joint);
    let log_det_half: f64 = (0..m_cnt).map(|k| l_joint[k][k].ln()).sum();
    let quad: f64 = residuals.iter().zip(sol.iter()).map(|(x, y)| x * y).sum();
    let batch_ll =
        -0.5 * (m_cnt as f64 * (2.0 * std::f64::consts::PI).ln() + 2.0 * log_det_half + quad);

    assert!(close(final_reading.m[0], batch_m[0], 1e-12));
    assert!(close(final_reading.m[1], batch_m[1], 1e-12));
    assert!(cm(&final_reading.p, &batch_p, 1e-12));
    assert!(close(engine.state().log_likelihood, batch_ll, 1e-12));
    assert_eq!(engine.observation_count(), m_cnt as u64);
}
