//! Randomized transition verification (paper §9, verification item 1).
//!
//! For 35 seeded parameter sets, the spectral `F, G, Q` are checked against
//! an independently evaluated matrix Taylor series (for `F`) and Simpson
//! quadrature (for `G, Q`). The semigroup composition, positive
//! semidefiniteness of `Q`, the Lyapunov identity and the stationary
//! covariance propagation are checked numerically. Zero gap, repeated
//! eigenvalues and a tiny gap are included.

mod common;

use common::{add, close, cm, exp_series, mm, mv, simpson_integrals, tr, Rng};
use emotion_engine::{Spectral, Tolerance, Transition};

fn spectral_transition(a: &[[f64; 2]; 2], d: &[[f64; 2]; 2], t: f64) -> Transition {
    let tol = Tolerance::default();
    let spec = Spectral::new(a, &tol).expect("A is admissible");
    Transition::from_spectral(&spec, d, t)
}

#[test]
fn randomized_transitions_match_independent_oracles() {
    let mut rng = Rng::new(843217);

    for _ in 0..35 {
        // Symmetric positive-definite A via |q| < sqrt(p·r).
        let p = rng.uniform(0.25, 1.5);
        let r = rng.uniform(0.25, 1.5);
        let q = rng.uniform(-0.55, 0.55) * (p * r).sqrt();
        let a = [[p, q], [q, r]];

        // D = B Bᵀ is positive semidefinite by construction.
        let b = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
        ];
        let d = mm(&b, &tr(&b));

        let t = rng.uniform(0.01, 1.3);
        let kernel = spectral_transition(&a, &d, t);

        // F against the Taylor series of exp(−A t).
        let f_taylor = exp_series(&a, t);
        assert!(
            cm(&kernel.f, &f_taylor, 2e-12),
            "F mismatch vs Taylor series for a={a:?}, t={t}"
        );

        // G and Q against Simpson quadrature of the defining integrals.
        let (g_simp, q_simp) = simpson_integrals(&a, &d, t, 400);
        assert!(
            cm(&kernel.g, &g_simp, 2e-10),
            "G mismatch vs Simpson for a={a:?}, t={t}"
        );
        assert!(
            cm(&kernel.q, &q_simp, 2e-10),
            "Q mismatch vs Simpson for a={a:?}, t={t}"
        );

        // Q is positive semidefinite.
        assert!(kernel.q[0][0] >= -1e-12);
        assert!(kernel.q[1][1] >= -1e-12);
        let det_q = kernel.q[0][0] * kernel.q[1][1] - kernel.q[0][1] * kernel.q[0][1];
        assert!(det_q >= -1e-11, "Q not PSD: {:?}", kernel.q);

        // Semigroup composition (Thm 3, Eq. 9).
        let t1 = t * 0.37;
        let t2 = t - t1;
        let tr1 = spectral_transition(&a, &d, t1);
        let tr2 = spectral_transition(&a, &d, t2);
        let composed = Transition::compose(&tr2, &tr1);
        assert!(cm(&kernel.f, &composed.f, 1e-14), "F semigroup failed");
        assert!(cm(&kernel.g, &composed.g, 1e-14), "G semigroup failed");
        assert!(cm(&kernel.q, &composed.q, 1e-13), "Q semigroup failed");

        // Stationary covariance: Lyapunov identity AC + CAᵀ = D and the
        // discrete invariance C = F_Δ C F_Δᵀ + Q_Δ (Eq. 11).
        let tol = Tolerance::default();
        let spec = Spectral::new(&a, &tol).unwrap();
        let c = emotion_engine::stationary_covariance(&spec, &d);
        let lyap = add(&mm(&a, &c), &mm(&c, &tr(&a)));
        assert!(cm(&lyap, &d, 2e-10), "Lyapunov identity failed for a={a:?}");
        let tr_full = spectral_transition(&a, &d, t);
        let propagated = mm(&mm(&tr_full.f, &c), &tr(&tr_full.f));
        let residual = add(&propagated, &tr_full.q);
        assert!(
            cm(&c, &residual, 2e-10),
            "stationary propagation identity failed for a={a:?}"
        );
    }
}

#[test]
fn composition_with_changed_forcing() {
    // Thm 3 (last sentence): with a forcing change, the mean contribution is
    // F_t G_s b_s + G_t b_t.
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();

    let s = 0.3;
    let t = 0.7;
    let tr_s = Transition::from_spectral(&spec, &d, s);
    let tr_t = Transition::from_spectral(&spec, &d, t);

    let b_s = [0.2, -0.12];
    let b_t = [-0.1, 0.3];
    let x0 = [0.4, -0.1];

    // Sequential application of the two intervals.
    let x1 = tr_s.apply_mean(&x0, &b_s);
    let x2 = tr_t.apply_mean(&x1, &b_t);

    // Composed kernel with the changed-forcing mean contribution:
    // x_{s+t} = F_{s+t} x0 + F_t G_s b_s + G_t b_t.
    let composed = Transition::compose(&tr_t, &tr_s);
    let fg_s_bs = mv(&tr_t.f, &mv(&tr_s.g, &b_s));
    let g_t_bt = mv(&tr_t.g, &b_t);
    let mean_contrib = [fg_s_bs[0] + g_t_bt[0], fg_s_bs[1] + g_t_bt[1]];
    let x_base = mv(&composed.f, &x0);
    let x_composed = [x_base[0] + mean_contrib[0], x_base[1] + mean_contrib[1]];
    for i in 0..2 {
        assert!(
            close(x2[i], x_composed[i], 1e-14),
            "forcing-change composition mismatch at component {i}"
        );
    }
}

#[test]
fn zero_repeated_and_tiny_gaps() {
    let tol = Tolerance::default();

    // Repeated eigenvalue: A = 0.8 · I. Δ = 0 → F = I, G = Q = 0 exactly.
    let a = [[0.8, 0.0], [0.0, 0.8]];
    let d = [[0.2, 0.1], [0.1, 0.3]];
    let spec = Spectral::new(&a, &tol).unwrap();
    let kernel = Transition::from_spectral(&spec, &d, 0.0);
    assert!(cm(&kernel.f, &[[1.0, 0.0], [0.0, 1.0]], 0.0));
    assert!(cm(&kernel.g, &[[0.0, 0.0], [0.0, 0.0]], 0.0));
    assert!(cm(&kernel.q, &[[0.0, 0.0], [0.0, 0.0]], 0.0));

    // Tiny gap: Q_Δ ≈ D Δ for Δ → 0.
    let tiny = 1e-12;
    let tr_tiny = Transition::from_spectral(&spec, &d, tiny);
    let expected = [
        [d[0][0] * tiny, d[0][1] * tiny],
        [d[1][0] * tiny, d[1][1] * tiny],
    ];
    assert!(
        cm(&tr_tiny.q, &expected, 1e-20),
        "tiny-gap Q mismatch: {:?} vs {:?}",
        tr_tiny.q,
        expected
    );

    // Repeated eigenvalue with Δ > 0: F = e^{−0.8Δ} I, G = φ(0.8, Δ) I.
    let delta = 0.5;
    let tr = Transition::from_spectral(&spec, &d, delta);
    let exp_f = (-0.8 * delta).exp();
    let phi_g = -((-0.8 * delta).exp_m1()) / 0.8;
    assert!(close(tr.f[0][0], exp_f, 1e-15));
    assert!(close(tr.f[1][1], exp_f, 1e-15));
    assert!(close(tr.g[0][0], phi_g, 1e-15));
    assert!(close(tr.g[1][1], phi_g, 1e-15));
    // Off-diagonals vanish for a diagonal A.
    assert!(close(tr.f[0][1], 0.0, 1e-15));
    assert!(close(tr.g[0][1], 0.0, 1e-15));

    // φ limit at c = 0 is exactly Δ.
    assert!(close(Spectral::phi(0.0, delta), delta, 1e-15));
    // φ at Δ = 0 is exactly 0.
    assert!(close(Spectral::phi(0.8, 0.0), 0.0, 1e-15));
    // φ avoids cancellation for small cΔ: compare with the naive form.
    let c = 1e-8;
    let delta_small = 1e-3;
    let phi_robust = Spectral::phi(c, delta_small);
    let phi_naive = (1.0 - (-c * delta_small).exp()) / c;
    assert!(close(phi_robust, delta_small, 1e-12));
    assert!(phi_robust > phi_naive * 0.9999); // robust form is accurate here
}
