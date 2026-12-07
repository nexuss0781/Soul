//! Independent numerical oracles for the verification suite.
//!
//! These helpers deliberately **do not** use the library's math modules:
//! the transition kernel is checked against a matrix Taylor series and
//! Simpson quadrature, and the streaming filter is checked against a batch
//! joint-Gaussian conditioning solve. This mirrors the philosophy of
//! `verification/verify.py` (paper §9) in Rust.

// Each integration test includes only the helpers it needs.
#![allow(dead_code)]

/// Deterministic xorshift64* pseudo-random generator (fixed seed, so the
/// verification run is reproducible).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    /// Seed the generator.
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[0, 1)` with 53-bit resolution.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Standard normal via the Box–Muller transform.
    pub fn gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---- free-standing matrix helpers (independent of the library) ----

pub type M2 = [[f64; 2]; 2];
pub type V2 = [f64; 2];

pub fn mm(a: &M2, b: &M2) -> M2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

pub fn tr(a: &M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

pub fn add(a: &M2, b: &M2) -> M2 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}

pub fn mv(a: &M2, x: &V2) -> V2 {
    [
        a[0][0] * x[0] + a[0][1] * x[1],
        a[1][0] * x[0] + a[1][1] * x[1],
    ]
}

pub fn dot(a: &V2, b: &V2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Relative comparison `|a − b| ≤ tol · (1 + |a| + |b|)`.
pub fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs() + b.abs())
}

/// Matrix comparison within a relative tolerance.
pub fn cm(a: &M2, b: &M2, tol: f64) -> bool {
    (0..2).all(|i| (0..2).all(|j| close(a[i][j], b[i][j], tol)))
}

/// Matrix exponential `e^{−A t}` by Taylor series (independent of the
/// spectral implementation).
pub fn exp_series(a: &M2, t: f64) -> M2 {
    let mut z = [[1.0, 0.0], [0.0, 1.0]];
    let mut term = [[1.0, 0.0], [0.0, 1.0]];
    for k in 1..100 {
        let scale = -t / k as f64;
        term = mm(
            &term,
            &[
                [scale * a[0][0], scale * a[0][1]],
                [scale * a[1][0], scale * a[1][1]],
            ],
        );
        z = add(&z, &term);
        let max_abs = term
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        if max_abs < 1e-17 {
            break;
        }
    }
    z
}

/// Direct Simpson quadrature of `G_Δ = ∫₀^Δ e^{−As} ds` and
/// `Q_Δ = ∫₀^Δ e^{−As} D e^{−Aᵀs} ds` (independent of the spectral
/// closed form).
pub fn simpson_integrals(a: &M2, d: &M2, t: f64, steps: usize) -> (M2, M2) {
    let mut g = [[0.0, 0.0], [0.0, 0.0]];
    let mut q = [[0.0, 0.0], [0.0, 0.0]];
    for k in 0..=steps {
        let w = if k == 0 || k == steps {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let e = exp_series(a, t * k as f64 / steps as f64);
        let ed = mm(&mm(&e, d), &tr(&e));
        let h = w * t / (3.0 * steps as f64);
        for i in 0..2 {
            for j in 0..2 {
                g[i][j] += h * e[i][j];
                q[i][j] += h * ed[i][j];
            }
        }
    }
    (g, q)
}

/// Cholesky factor of a 2×2 symmetric positive-definite matrix (lower
/// triangular), or `None` when not factorable.
pub fn cholesky(a: &M2) -> Option<M2> {
    let l00 = a[0][0].sqrt();
    if l00 == 0.0 || !l00.is_finite() {
        return None;
    }
    let l10 = a[1][0] / l00;
    let v = a[1][1] - l10 * l10;
    if v <= 0.0 || !v.is_finite() {
        return None;
    }
    let l11 = v.sqrt();
    Some([[l00, 0.0], [l10, l11]])
}

/// Solve `a x = b` via Cholesky for a 2×2 system.
pub fn solve2(a: &M2, b: &V2) -> V2 {
    let l = cholesky(a).expect("system is positive definite");
    // Forward substitution.
    let y0 = b[0] / l[0][0];
    let y1 = (b[1] - l[1][0] * y0) / l[1][1];
    // Back substitution.
    let x1 = y1 / l[1][1];
    let x0 = (y0 - l[0][1] * x1) / l[0][0];
    [x0, x1]
}
