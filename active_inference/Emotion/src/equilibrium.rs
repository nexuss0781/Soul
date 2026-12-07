//! Equilibrium, contraction and the invariant covariance (paper §3.4, Thm 4).
//!
//! For constant forcing `u`, the deterministic equilibrium is
//! `x* = μ + A⁻¹u`, and the transition mean is
//! `x* + F_Δ(X_t − x*)`. With `α = λmin(A) > 0`, two solutions driven by
//! the same Brownian path and forcing contract as
//! `‖X_t − X′_t‖₂ ≤ e^{−αt} ‖X₀ − X′₀‖₂` (Eq. 10).
//!
//! The invariant distribution for constant `u` is `N(x*, C)` with
//! `AC + CAᵀ = D` and, in the eigenbasis, `C̃ᵢⱼ = D̃ᵢⱼ / (λᵢ + λⱼ)`
//! (Eq. 11).

use crate::linalg::{add, apply, inverse_symmetric, mul, transpose, Mat2, Vec2};
use crate::spectral::Spectral;
use crate::transition::Transition;

/// The deterministic equilibrium `x* = μ + A⁻¹u` of paper §3.4.
///
/// # Panics
/// Panics only if `A` is singular; admissible `A ≻ 0` is validated before
/// this is called, so the inverse always exists in exact arithmetic. The
/// panic is a programming-error guard, not a numerical acceptance path.
pub fn equilibrium_point(a: &Mat2, mu: &Vec2, u: &Vec2) -> Vec2 {
    let a_inv = inverse_symmetric(a).expect("A is positive definite and invertible");
    let au = apply(&a_inv, u);
    [mu[0] + au[0], mu[1] + au[1]]
}

/// The contraction factor `e^{−αΔ}` with `α = λmin(A)` (paper Eq. 10).
///
/// This is the operator norm bound on the homogeneous transition `F_Δ`:
/// `‖F_Δ v‖₂ ≤ e^{−αΔ} ‖v‖₂`.
pub fn contraction_factor(spec: &Spectral, delta: f64) -> f64 {
    (-spec.lam[1] * delta).exp()
}

/// The stationary (invariant) covariance `C` of paper Eq. 11.
///
/// Computed in the eigenbasis as `C̃ᵢⱼ = D̃ᵢⱼ / (λᵢ + λⱼ)` and rotated
/// back: `C = U C̃ Uᵀ`. The eigenvalues are positive, so every denominator
/// is strictly positive.
pub fn stationary_covariance(spec: &Spectral, d: &Mat2) -> Mat2 {
    let u = &spec.u;
    let u_t = transpose(u);
    let d_tilde = mul(&mul(&u_t, d), u);

    let mut c_tilde = [[0.0_f64; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            c_tilde[i][j] = d_tilde[i][j] / (spec.lam[i] + spec.lam[j]);
        }
    }
    mul(&mul(u, &c_tilde), &u_t)
}

/// Discrete invariance identity of Eq. 11: `C = F_Δ C F_Δᵀ + Q_Δ`.
///
/// Returned as the residual `C − (F_Δ C F_Δᵀ + Q_Δ)`; zero in exact
/// arithmetic and a numerical diagnostic otherwise.
#[allow(dead_code)]
pub fn stationary_residual(spec: &Spectral, d: &Mat2, delta: f64) -> Mat2 {
    let c = stationary_covariance(spec, d);
    let tr = Transition::from_spectral(spec, d, delta);
    let propagated = tr.apply_cov(&c);
    crate::linalg::sub(&c, &propagated)
}

/// Continuous Lyapunov residual `AC + CAᵀ − D` (paper Eq. 11).
/// Zero in exact arithmetic; a numerical diagnostic otherwise.
#[allow(dead_code)]
pub fn lyapunov_residual(a: &Mat2, c: &Mat2, d: &Mat2) -> Mat2 {
    let a_t = transpose(a);
    crate::linalg::sub(&add(&mul(a, c), &mul(c, &a_t)), d)
}
