//! Worked instance verification (paper §8).
//!
//! All displayed quantities of the worked instance are reproduced from the
//! unrounded inputs, to the paper's rounding precision (5.01e-7), both
//! through the raw kernel and through the end-to-end streaming engine.

mod common;

use common::{cholesky, cm, mm, mv};
use emotion_engine::{Engine, Innovation, ModelParams, Record, Spectral, Tolerance, Transition};

fn approx(a: f64, expected: f64) {
    assert!(
        (a - expected).abs() < 5.01e-7,
        "expected {expected}, got {a}"
    );
}

#[test]
fn transition_matrices_match_paper() {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();
    let tr = Transition::from_spectral(&spec, &d, 0.5);

    let expected_f = [[0.674590, -0.079713], [-0.079713, 0.783290]];
    let expected_g = [[0.412878, -0.022240], [-0.022240, 0.443206]];
    let expected_q = [[0.101085, 0.020627], [0.020627, 0.076299]];

    assert!(cm(&tr.f, &expected_f, 5.01e-7), "F mismatch: {:?}", tr.f);
    assert!(cm(&tr.g, &expected_g, 5.01e-7), "G mismatch: {:?}", tr.g);
    assert!(cm(&tr.q, &expected_q, 5.01e-7), "Q mismatch: {:?}", tr.q);
}

#[test]
fn prediction_and_update_match_paper() {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let mu = [0.1, 0.05];
    let u = [0.2, -0.12];
    let m0 = [0.4, -0.1];
    let p0 = [[0.7, 0.15], [0.15, 0.45]];
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();
    let tr = Transition::from_spectral(&spec, &d, 0.5);

    let b = mv(&a, &mu);
    let b = [b[0] + u[0], b[1] + u[1]];

    let m_minus = tr.apply_mean(&m0, &b);
    approx(m_minus[0], 0.399579);
    approx(m_minus[1], -0.149040);

    let p_minus = tr.apply_cov(&p0);
    approx(p_minus[0][0], 0.406363);
    approx(p_minus[0][1], 0.035101);
    approx(p_minus[1][0], 0.035101);
    approx(p_minus[1][1], 0.338110);

    // Exact Gaussian update for h = (1, 0.4), r = 0.2, y = 0.3.
    let h = [1.0, 0.4];
    let r = 0.2;
    let y = 0.3;
    let innov = Innovation::new(&m_minus, &p_minus, y, &h, r).unwrap();
    let (m_plus, p_plus) = emotion_engine::assimilate(&m_minus, &p_minus, &innov, &h, r);

    approx(m_plus[0], 0.375179);
    approx(m_plus[1], -0.158927);
    approx(p_plus[0][0], 0.149677);
    approx(p_plus[0][1], -0.068907);
    approx(p_plus[1][0], -0.068907);
    approx(p_plus[1][1], 0.295967);
    approx(innov.log_density, -0.733508);
}

#[test]
fn end_to_end_engine_matches_worked_instance() {
    // Same parameters, processed through the streaming engine.
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let l = cholesky(&d).expect("D is positive definite");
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

    engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .unwrap();

    let state = engine.state();
    approx(state.m[0], 0.375179);
    approx(state.m[1], -0.158927);
    approx(state.p[0][0], 0.149677);
    approx(state.p[0][1], -0.068907);
    approx(state.p[1][0], -0.068907);
    approx(state.p[1][1], 0.295967);
    approx(state.log_likelihood, -0.733508);
}

#[test]
fn equilibrium_and_contraction_properties() {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let mu = [0.1, 0.05];
    let u = [0.2, -0.12];
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();

    // Equilibrium: A (x* − μ) = u (paper §3.4).
    let x_star = emotion_engine::equilibrium_point(&a, &mu, &u);
    let shifted = [x_star[0] - mu[0], x_star[1] - mu[1]];
    let au = mv(&a, &shifted);
    for i in 0..2 {
        assert!((au[i] - u[i]).abs() < 1e-12, "equilibrium property failed");
    }

    // Contraction factor e^{−λmin(A)·Δ} with λmin ≈ 0.383975.
    let factor = emotion_engine::contraction_factor(&spec, 0.5);
    let lam_min = 0.5 * (1.3) - (0.15_f64.hypot(0.22));
    assert!((factor - (-lam_min * 0.5).exp()).abs() < 1e-12);

    // Stationary covariance: Lyapunov identity AC + CAᵀ = D.
    let c = emotion_engine::stationary_covariance(&spec, &d);
    let lyap = mm(&a, &c);
    let lyap2 = mm(&c, &[[a[0][0], a[1][0]], [a[0][1], a[1][1]]]);
    let res = [
        lyap[0][0] + lyap2[0][0] - d[0][0],
        lyap[0][1] + lyap2[0][1] - d[0][1],
        lyap[1][0] + lyap2[1][0] - d[1][0],
        lyap[1][1] + lyap2[1][1] - d[1][1],
    ];
    for x in res {
        assert!(x.abs() < 1e-12, "Lyapunov residual {x}");
    }
}
