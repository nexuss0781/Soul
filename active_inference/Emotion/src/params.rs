//! Model parameters and their validation (paper §2.1, §6.1).
//!
//! The parameter set is `θ = (A, μ, L, m₀, P₀)` together with the initial
//! forcing `u₀` and initial time `t₀`. The engine accepts only parameters
//! that satisfy the admissibility contract:
//!
//! * every entry finite;
//! * `A = Aᵀ` and `A ≻ 0` (checked scale-aware, per §2.1 via `A₁₁ > 0` and
//!   `det A > 0`, and robustly via eigenvalues);
//! * `D = L Lᵀ ⪰ 0` and symmetric;
//! * `P₀ ⪰ 0` and symmetric.
//!
//! A rejected initialization never produces a partially initialized engine
//! (§6.1).

use crate::error::{Error, Result};
use crate::linalg::{all_finite, mul, transpose, vec_finite, Mat2, Vec2};
use crate::tolerance::Tolerance;

/// The complete, fixed parameter set of the model (paper §2.1).
///
/// The drift `A` and diffusion factor `L` define the SDE
/// `dX = (−A(X − μ) + u) dt + L dW`; `D = L Lᵀ` is the diffusion
/// covariance. `m₀, P₀` is the Gaussian prior of `X₀`, `u₀` the initial
/// forcing rate, and `t₀` the initial time. Time has an explicitly chosen
/// unit; `A` has inverse-time units, `u` state/time units, and `D`
/// state-squared/time units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelParams {
    /// Symmetric positive-definite drift matrix `A`.
    pub a: Mat2,
    /// Drift center `μ`.
    pub mu: Vec2,
    /// Diffusion factor `L`; the diffusion covariance is `D = L Lᵀ`.
    pub l: Mat2,
    /// Prior mean `m₀` of `X₀`.
    pub m0: Vec2,
    /// Prior covariance `P₀ ⪰ 0` of `X₀` (may be singular).
    pub p0: Mat2,
    /// Initial forcing rate `u₀`.
    pub u0: Vec2,
    /// Initial timestamp `t₀`.
    pub t0: f64,
    /// Numerical tolerance policy used by all validation checks.
    pub tolerance: Tolerance,
}

impl ModelParams {
    /// Assemble a parameter set with the default tolerance policy.
    pub fn new(a: Mat2, mu: Vec2, l: Mat2, m0: Vec2, p0: Mat2, u0: Vec2, t0: f64) -> Self {
        ModelParams {
            a,
            mu,
            l,
            m0,
            p0,
            u0,
            t0,
            tolerance: Tolerance::default(),
        }
    }

    /// Assemble a parameter set with an explicit tolerance policy.
    ///
    /// The eight arguments are exactly the paper's parameter set
    /// `θ = (A, μ, L, m₀, P₀, u₀, t₀)` plus the tolerance policy; they are
    /// kept as one flat constructor so the mapping to §2.1 stays explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn with_tolerance(
        a: Mat2,
        mu: Vec2,
        l: Mat2,
        m0: Vec2,
        p0: Mat2,
        u0: Vec2,
        t0: f64,
        tolerance: Tolerance,
    ) -> Self {
        ModelParams {
            a,
            mu,
            l,
            m0,
            p0,
            u0,
            t0,
            tolerance,
        }
    }

    /// The diffusion covariance `D = L Lᵀ` (paper §2.1).
    pub fn diffusion(&self) -> Mat2 {
        mul(&self.l, &transpose(&self.l))
    }

    /// Validate every admissibility constraint of §6.1.
    ///
    /// Returns `Ok(())` when the parameters are admissible, otherwise the
    /// first violated constraint as an [`Error`].
    pub fn validate(&self) -> Result<()> {
        let tol = &self.tolerance;

        if !all_finite(&self.a) {
            return Err(Error::InvalidParameters(
                "A contains non-finite entries".into(),
            ));
        }
        if !all_finite(&self.l) {
            return Err(Error::InvalidParameters(
                "L contains non-finite entries".into(),
            ));
        }
        if !all_finite(&self.p0) {
            return Err(Error::InvalidParameters(
                "P0 contains non-finite entries".into(),
            ));
        }
        if !vec_finite(&self.mu) {
            return Err(Error::InvalidParameters(
                "mu contains non-finite entries".into(),
            ));
        }
        if !vec_finite(&self.m0) {
            return Err(Error::InvalidParameters(
                "m0 contains non-finite entries".into(),
            ));
        }
        if !vec_finite(&self.u0) {
            return Err(Error::InvalidParameters(
                "u0 contains non-finite entries".into(),
            ));
        }
        if !self.t0.is_finite() {
            return Err(Error::InvalidParameters("t0 is not finite".into()));
        }

        if !tol.is_symmetric(&self.a) {
            return Err(Error::InvalidParameters(
                "A must be symmetric within the declared tolerance".into(),
            ));
        }
        if !tol.is_positive_definite(&self.a) {
            return Err(Error::InvalidParameters(
                "A must be positive definite within the declared tolerance".into(),
            ));
        }

        let d = self.diffusion();
        if !tol.is_symmetric(&d) {
            return Err(Error::InvalidParameters(
                "D = L Lᵀ must be symmetric within the declared tolerance".into(),
            ));
        }
        if !tol.is_positive_semidefinite(&d) {
            return Err(Error::InvalidParameters(
                "D = L Lᵀ must be positive semidefinite within the declared tolerance".into(),
            ));
        }

        if !tol.is_symmetric(&self.p0) {
            return Err(Error::InvalidParameters(
                "P0 must be symmetric within the declared tolerance".into(),
            ));
        }
        if !tol.is_positive_semidefinite(&self.p0) {
            return Err(Error::InvalidParameters(
                "P0 must be positive semidefinite within the declared tolerance".into(),
            ));
        }

        Ok(())
    }
}
