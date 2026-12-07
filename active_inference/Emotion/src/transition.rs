//! Exact transition kernel and its composition (paper §3.1–3.3).
//!
//! For constant forcing over an interval `[t, t+Δ)`, the SDE solution is
//! affine in the initial state (Thm 1, Eq. 5–6):
//!
//! ```text
//! X_{t+Δ} = F_Δ X_t + G_Δ b + ∫ e^{−A(t+Δ−s)} L dW_s,   b = Aμ + u
//! ```
//!
//! with the conditional transition `X_{t+Δ} | X_t ~ N(F_Δ X_t + G_Δ b, Q_Δ)`
//! (Thm 2, Eq. 7). §3.2 evaluates `F, G, Q` exactly through the spectral
//! decomposition — no time stepping, no discretization error. The kernel is
//! the Component I substrate every later filtering step consumes.

use crate::linalg::{add, apply, mul, symmetrize, transpose, zeros, Mat2, Vec2};
use crate::spectral::Spectral;

/// The exact transition kernel `(F_Δ, G_Δ, Q_Δ)` of paper Eq. 5–8.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transition {
    /// State transition matrix `F_Δ = e^{−AΔ}`.
    pub f: Mat2,
    /// Forcing gain `G_Δ = A⁻¹(I − F_Δ)`.
    pub g: Mat2,
    /// Process-noise covariance `Q_Δ = ∫₀^Δ e^{−As} D e^{−Aᵀs} ds`.
    pub q: Mat2,
}

impl Transition {
    /// Build the exact kernel for elapsed time `delta ≥ 0` from the spectral
    /// decomposition of `A` and the diffusion covariance `D` (paper Eq. 8).
    ///
    /// In the eigenbasis, with `D̃ = Uᵀ D U`:
    /// `F = U diag(e^{−λᵢΔ}) Uᵀ`,
    /// `G = U diag(φ(λᵢ, Δ)) Uᵀ`,
    /// `Q̃ᵢⱼ = D̃ᵢⱼ φ(λᵢ + λⱼ, Δ)`, `Q = U Q̃ Uᵀ`.
    ///
    /// At `Δ = 0` the kernel is exactly `F = I`, `G = 0`, `Q = 0`.
    pub fn from_spectral(spec: &Spectral, d: &Mat2, delta: f64) -> Self {
        if delta == 0.0 {
            return Transition {
                f: crate::linalg::identity(),
                g: zeros(),
                q: zeros(),
            };
        }

        let u = &spec.u;
        let u_t = transpose(u);
        // D̃ = Uᵀ D U.
        let d_tilde = mul(&mul(&u_t, d), u);

        // Diagonal factors.
        let decay = spec.decay_factors(delta);
        let phi_diag = spec.phi_factors(delta);

        // F = U diag(decay) Uᵀ (symmetric congruence).
        let f_tilde = [[decay[0], 0.0], [0.0, decay[1]]];
        let f = symmetrize(&mul(&mul(u, &f_tilde), &u_t));

        // G = U diag(phi) Uᵀ (symmetric congruence).
        let g_tilde = [[phi_diag[0], 0.0], [0.0, phi_diag[1]]];
        let g = symmetrize(&mul(&mul(u, &g_tilde), &u_t));

        // Q: in the eigenbasis, (Q̃)ᵢⱼ = D̃ᵢⱼ φ(λᵢ + λⱼ, Δ).
        let mut q_tilde = zeros();
        for i in 0..2 {
            for j in 0..2 {
                let c = spec.lam[i] + spec.lam[j];
                q_tilde[i][j] = d_tilde[i][j] * Spectral::phi(c, delta);
            }
        }
        let q = symmetrize(&mul(&mul(u, &q_tilde), &u_t));

        Transition { f, g, q }
    }

    /// Composition identity of Thm 3 (Eq. 9): for two successive intervals
    /// of lengths `s` (earlier) and `t` (later),
    ///
    /// `F_{s+t} = F_t F_s`, `G_{s+t} = G_t + F_t G_s`,
    /// `Q_{s+t} = Q_t + F_t Q_s F_tᵀ`.
    ///
    /// `later` must be the kernel of the interval that follows `earlier`.
    pub fn compose(later: &Transition, earlier: &Transition) -> Transition {
        let f = mul(&later.f, &earlier.f);
        let g = add(&later.g, &mul(&later.f, &earlier.g));
        let q = add(
            &later.q,
            &mul(&mul(&later.f, &earlier.q), &transpose(&later.f)),
        );
        Transition { f, g, q }
    }

    /// Mean propagation of Eq. 12: `m⁻ = F m + G b`, with `b = Aμ + u`.
    pub fn apply_mean(&self, m: &Vec2, b: &Vec2) -> Vec2 {
        let fm = apply(&self.f, m);
        let gb = apply(&self.g, b);
        [fm[0] + gb[0], fm[1] + gb[1]]
    }

    /// Covariance propagation of Eq. 12: `P⁻ = F P Fᵀ + Q` (preserving
    /// exact structural symmetry of the congruence transform).
    pub fn apply_cov(&self, p: &Mat2) -> Mat2 {
        symmetrize(&add(&mul(&mul(&self.f, p), &transpose(&self.f)), &self.q))
    }
}
