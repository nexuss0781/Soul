//! Streaming posterior and log-likelihood verification (paper §9, item 2).
//!
//! A fixed five-observation fixture — including two observations at the same
//! timestamp and an irregular schedule — is assembled as a joint
//! multivariate Gaussian. Its posterior and log density are computed with
//! Cholesky solves (an independent batch oracle, not the streaming
//! architecture) and compared to the engine's sequential scalar recursion.

mod common;

use common::{add, cholesky, close, cm, dot, mm, mv, tr};
use emotion_engine::{Engine, ModelParams, Record};

/// Cholesky factor of a 5×5 symmetric positive-definite matrix.
fn cholesky5(a: &[[f64; 5]; 5]) -> [[f64; 5]; 5] {
    let mut l = [[0.0; 5]; 5];
    for i in 0..5 {
        for j in 0..=i {
            let s = (0..j).fold(0.0, |acc, k| acc + l[i][k] * l[j][k]);
            l[i][j] = if i == j {
                (a[i][j] - s).sqrt()
            } else {
                (a[i][j] - s) / l[j][j]
            };
        }
    }
    l
}

/// Solve `a x = b` for a 5×5 system via Cholesky.
fn solve5(a: &[[f64; 5]; 5], b: &[f64; 5]) -> [f64; 5] {
    let l = cholesky5(a);
    // Forward substitution: y = L⁻¹ b.
    let mut y = [0.0; 5];
    for i in 0..5 {
        y[i] = (b[i] - (0..i).fold(0.0, |acc, k| acc + l[i][k] * y[k])) / l[i][i];
    }
    // Back substitution: x = L⁻ᵀ y.
    let mut x = [0.0; 5];
    for i in (0..5).rev() {
        x[i] = (y[i] - ((i + 1)..5).fold(0.0, |acc, k| acc + l[k][i] * x[k])) / l[i][i];
    }
    x
}

/// Dot product of two 5-vectors.
fn dot5(a: &[f64; 5], b: &[f64; 5]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4]
}

#[test]
fn streaming_posterior_matches_batch_joint_gaussian() {
    // Fixture of paper §9 (identical to verification/verify.py).
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let m0 = [0.4, -0.1];
    let p0 = [[0.7, 0.15], [0.15, 0.45]];
    let mu = [0.1, 0.05];
    let u = [0.2, -0.12];

    let times = [0.0, 0.13, 0.52, 0.52, 1.37];
    let hs = [[1.0, 0.4], [0.2, -0.8], [0.7, 0.6], [-0.4, 1.0], [0.1, 0.9]];
    let rs = [0.2, 0.4, 0.12, 0.25, 0.3];
    let ys = [0.3, -0.2, 0.4, -0.5, 0.1];

    let b = mv(&a, &mu);
    let b = [b[0] + u[0], b[1] + u[1]];

    // ---- Batch joint-Gaussian oracle ----
    // Propagate means/covariances to each observation time.
    let mut means: Vec<[f64; 2]> = Vec::with_capacity(5);
    let mut covs: Vec<[[f64; 2]; 2]> = Vec::with_capacity(5);
    let mut fs: Vec<[[f64; 2]; 2]> = Vec::with_capacity(5);
    let mut prev = 0.0;
    let mut x = m0;
    let mut c = p0;
    for &t in times.iter() {
        let delta = t - prev;
        let kernel = transition(&a, &d, delta);
        x = mv(&kernel.f, &x);
        let gb = mv(&kernel.g, &b);
        x = [x[0] + gb[0], x[1] + gb[1]];
        c = add(&mm(&mm(&kernel.f, &c), &tr(&kernel.f)), &kernel.q);
        means.push(x);
        covs.push(c);
        fs.push(kernel.f);
        prev = t;
    }

    // Joint covariance of the five observations.
    let mut s = [[0.0; 5]; 5];
    for i in 0..5 {
        for j in 0..=i {
            let mut cross = covs[j];
            for f in &fs[(j + 1)..=i] {
                cross = mm(f, &cross);
            }
            let val = dot(&hs[i], &mv(&cross, &hs[j])) + if i == j { rs[i] } else { 0.0 };
            s[i][j] = val;
            s[j][i] = val;
        }
    }
    let res: [f64; 5] = core::array::from_fn(|i| ys[i] - dot(&hs[i], &means[i]));
    let sol = solve5(&s, &res);

    // Posterior at the last time.
    let mut cross_last = [[0.0; 2]; 5];
    for j in 0..5 {
        let mut cross = covs[j];
        for f in &fs[(j + 1)..5] {
            cross = mm(f, &cross);
        }
        cross_last[j] = mv(&cross, &hs[j]);
    }
    let batch_m = [
        means[4][0] + (0..5).fold(0.0, |acc, j| acc + cross_last[j][0] * sol[j]),
        means[4][1] + (0..5).fold(0.0, |acc, j| acc + cross_last[j][1] * sol[j]),
    ];
    let mut batch_p = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let col_i = core::array::from_fn(|k| cross_last[k][i]);
            let col_j = core::array::from_fn(|k| cross_last[k][j]);
            batch_p[i][j] = covs[4][i][j] - dot5(&col_i, &solve5(&s, &col_j));
        }
    }

    let l5 = cholesky5(&s);
    let batch_ll = -0.5
        * (5.0 * (2.0 * std::f64::consts::PI).ln()
            + 2.0 * (0..5).fold(0.0, |acc, i| acc + l5[i][i].ln())
            + dot5(&res, &sol));

    // ---- Streaming engine ----
    let l = cholesky(&d).expect("D is positive definite");
    let params = ModelParams::new(a, mu, l, m0, p0, u, 0.0);
    let mut engine = Engine::new(params).unwrap();
    for (i, &t) in times.iter().enumerate() {
        engine
            .process(Record::observe(t, ys[i], hs[i], rs[i]))
            .unwrap();
    }

    let state = engine.state();
    assert!(
        close(state.m[0], batch_m[0], 1e-12) && close(state.m[1], batch_m[1], 1e-12),
        "posterior mean mismatch: stream {:?} vs batch {:?}",
        state.m,
        batch_m
    );
    assert!(
        cm(&state.p, &batch_p, 1e-12),
        "posterior covariance mismatch: stream {:?} vs batch {:?}",
        state.p,
        batch_p
    );
    assert!(
        close(state.log_likelihood, batch_ll, 1e-12),
        "log likelihood mismatch: stream {} vs batch {}",
        state.log_likelihood,
        batch_ll
    );

    // The posterior is positive semidefinite.
    assert!(state.p[0][0] >= 0.0);
    assert!(state.p[1][1] >= 0.0);
    assert!(state.p[0][0] * state.p[1][1] >= state.p[0][1] * state.p[0][1] - 1e-14);
}

/// Raw kernel helper used by the batch oracle (same mathematics as the
/// library, evaluated through the library's public API).
fn transition(a: &[[f64; 2]; 2], d: &[[f64; 2]; 2], delta: f64) -> emotion_engine::Transition {
    let tol = emotion_engine::Tolerance::default();
    let spec = emotion_engine::Spectral::new(a, &tol).unwrap();
    emotion_engine::Transition::from_spectral(&spec, d, delta)
}
