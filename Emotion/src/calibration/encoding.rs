//! Constraint-preserving parameterization for calibration (paper §5.1, Eq. 17).
//!
//! Paper §5.1 writes one possible constraint-preserving parameterization of the
//! full parameter set `θ = (A, μ, L, m₀, P₀)`:
//!
//! ```text
//! A = B Bᵀ + a_min I,   a_min > 0,
//! D = L Lᵀ,
//! P₀ = J Jᵀ,
//! ```
//!
//! with `B, L, J ∈ ℝ^{2×2}`. Triangular factors eliminate some redundant
//! factor parameterizations. This construction guarantees the required positive
//! definiteness / positive semidefiniteness of `A`, `D`, `P₀` by construction
//! but — as the paper stresses — does **not** make the model identifiable
//! (see [`crate::calibration::identifiability`]).
//!
//! [`FactorParams`] is the unconstrained factor representation the optimizer
//! searches over (paper §5.1: *"use a declared bounded or regularized parameter
//! domain and a documented optimizer"*). It vectorizes to a fixed 19-element
//! real vector so any derivative-free optimizer can search it.

use crate::error::{Error, Result};
use crate::linalg::{add, identity, mul, psd_sqrt_lower, scale, transpose, Mat2, Vec2};
use crate::params::ModelParams;
use crate::spectral::symmetric_eigenvalues;
use crate::tolerance::Tolerance;

/// Number of free real parameters in the flattened [`FactorParams`] vector:
/// `B (4) + L (4) + J (4) + a_min (1) + μ (2) + m₀ (2) + u₀ (2) = 19`.
pub const FACTOR_VECTOR_LEN: usize = 19;

/// Constraint-preserving factor representation of the model parameters
/// (paper §5.1, Eq. 17).
///
/// The reconstructed model always satisfies `A ≻ 0` (with smallest eigenvalue
/// at least `a_min > 0`), `D ⪰ 0`, and `P₀ ⪰ 0`, so the optimizer never needs
/// to enforce those constraints explicitly — it searches the unconstrained
/// factor vector and reconstruction re-imposes them.
///
/// * `a = B Bᵀ + a_min I`
/// * `D = L Lᵀ`
/// * `P₀ = J Jᵀ`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorParams {
    /// Diffusion-free drift factor `B`; `A = B Bᵀ + a_min I`.
    pub b: Mat2,
    /// Diffusion factor `L`; `D = L Lᵀ`.
    pub l: Mat2,
    /// Prior-covariance factor `J`; `P₀ = J Jᵀ`.
    pub j: Mat2,
    /// Strict positive lower bound `a_min > 0` on the smallest eigenvalue of `A`.
    pub a_min: f64,
    /// Drift center `μ`.
    pub mu: Vec2,
    /// Prior mean `m₀`.
    pub m0: Vec2,
    /// Initial forcing rate `u₀`.
    pub u0: Vec2,
    /// Initial timestamp `t₀`.
    pub t0: f64,
}

impl FactorParams {
    /// Build a factor parameterization directly from its components.
    ///
    /// The caller is responsible for ensuring the reconstructed model is valid;
    /// [`FactorParams::to_model`] re-checks admissibility and fails otherwise.
    // The eight arguments are exactly the fields of the struct; a constructor
    // of this shape is the idiomatic way to build it without a separate
    // options object.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        b: Mat2,
        l: Mat2,
        j: Mat2,
        a_min: f64,
        mu: Vec2,
        m0: Vec2,
        u0: Vec2,
        t0: f64,
    ) -> Self {
        FactorParams {
            b,
            l,
            j,
            a_min,
            mu,
            m0,
            u0,
            t0,
        }
    }

    /// Extract a feasible factor parameterization from an already-admissible
    /// [`ModelParams`] (paper §5.1).
    ///
    /// The strict lower bound is set to `a_min = ½·λmin(A)`, which is strictly
    /// inside `(0, λmin(A))` for every validated `A ≻ 0`, so the deflated
    /// matrix `A − a_min I` is PSD *for any admissible drift, including
    /// near-singular ones*, and the round trip through [`FactorParams::to_model`]
    /// reconstructs the original model exactly. All three factors are taken as
    /// the (lower-triangular) positive-semidefinite square roots, so they handle
    /// rank-deficient `D` and `P₀` correctly. Note the *declared bounded
    /// optimizer domain* ([`FactorParams::default_bounds`]) may clip this start
    /// value upward when `λmin(A) < 2·a_min_bound`; that only moves the
    /// optimizer's starting point, never the objective.
    pub fn from_model(model: &ModelParams) -> Result<Self> {
        model.validate()?;
        let lam = symmetric_eigenvalues(&model.a);
        let lam_min = lam[1];
        // Keep a_min strictly below λmin(A) so the deflated matrix is PSD.
        let a_min = 0.5 * lam_min;
        // NOTE: the factors are lower-triangular square roots (S Sᵀ = M); they
        // must NOT be symmetrized — `to_model` reconstructs via B Bᵀ, L Lᵀ, J Jᵀ.
        let b = psd_sqrt_lower(&subtract_scaled_identity(&model.a, a_min));
        let l = psd_sqrt_lower(&model.diffusion());
        let j = psd_sqrt_lower(&model.p0);
        Ok(FactorParams::new(
            b, l, j, a_min, model.mu, model.m0, model.u0, model.t0,
        ))
    }

    /// A neutral starting point: `B = L = J = I` (lower-triangular) with zero
    /// means, the given lower bound `a_min`, and initial time `t0`.
    ///
    /// Reconstructs `A = (1 + a_min) I`, `D = I`, `P₀ = I` — an admissible
    /// model that the optimizer perturbs. Useful when no informed initialization
    /// is available.
    pub fn neutral(a_min: f64, t0: f64) -> Self {
        let eye = identity();
        FactorParams::new(eye, eye, eye, a_min, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], t0)
    }

    /// Reconstruct the validated [`ModelParams`] (paper §5.1, Eq. 17).
    ///
    /// Fails if `a_min ≤ 0` or if the reconstructed matrices are not admissible
    /// under `tolerance` (which cannot happen for finite, well-formed factors,
    /// but the validation is retained per §6.1 transaction semantics).
    pub fn to_model(&self, tolerance: &Tolerance) -> Result<ModelParams> {
        if !self.a_min.is_finite() || self.a_min <= 0.0 {
            return Err(Error::InvalidParameters(
                "constraint-preserving parameterization requires a_min > 0".into(),
            ));
        }
        let a = add(
            &mul(&self.b, &transpose(&self.b)),
            &scale(&identity(), self.a_min),
        );
        let p0 = mul(&self.j, &transpose(&self.j));
        let model = ModelParams::with_tolerance(
            a, self.mu, self.l, self.m0, p0, self.u0, self.t0, *tolerance,
        );
        model.validate()?;
        Ok(model)
    }

    /// Flatten the factor parameters into the fixed 19-element real vector used
    /// by the optimizer. Layout (row-major factors, then scalars):
    ///
    /// ```text
    /// [ B₀₀ B₀₁ B₁₀ B₁₁ | L₀₀ L₀₁ L₁₀ L₁₁ | J₀₀ J₀₁ J₁₀ J₁₁ |
    ///   a_min | μ₀ μ₁ | m₀₀ m₀₁ | u₀₀ u₀₁ ]
    /// ```
    pub fn to_vec(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(FACTOR_VECTOR_LEN);
        v.extend_from_slice(&self.b[0]);
        v.extend_from_slice(&self.b[1]);
        v.extend_from_slice(&self.l[0]);
        v.extend_from_slice(&self.l[1]);
        v.extend_from_slice(&self.j[0]);
        v.extend_from_slice(&self.j[1]);
        v.push(self.a_min);
        v.push(self.mu[0]);
        v.push(self.mu[1]);
        v.push(self.m0[0]);
        v.push(self.m0[1]);
        v.push(self.u0[0]);
        v.push(self.u0[1]);
        debug_assert_eq!(v.len(), FACTOR_VECTOR_LEN);
        v
    }

    /// Parse a flattened factor vector (see [`FactorParams::to_vec`]) into a
    /// [`FactorParams`]. `t0` is fixed and supplied separately (it is not part
    /// of the optimization vector).
    ///
    /// Fails if the vector has the wrong length or if `a_min` is non-finite or
    /// non-positive (a hard constraint of the parameterization).
    pub fn from_vec(v: &[f64], t0: f64) -> Result<Self> {
        if v.len() != FACTOR_VECTOR_LEN {
            return Err(Error::InvalidParameters(format!(
                "factor vector must have length {FACTOR_VECTOR_LEN}, got {}",
                v.len()
            )));
        }
        let mut i = 0;
        let read_mat = |v: &[f64], i: &mut usize| -> Mat2 {
            let m = [[v[*i], v[*i + 1]], [v[*i + 2], v[*i + 3]]];
            *i += 4;
            m
        };
        let b = read_mat(v, &mut i);
        let l = read_mat(v, &mut i);
        let j = read_mat(v, &mut i);
        let a_min = v[i];
        i += 1;
        let mu = [v[i], v[i + 1]];
        i += 2;
        let m0 = [v[i], v[i + 1]];
        i += 2;
        let u0 = [v[i], v[i + 1]];
        i += 2;
        debug_assert_eq!(i, FACTOR_VECTOR_LEN);
        if !a_min.is_finite() || a_min <= 0.0 {
            return Err(Error::InvalidParameters(
                "constraint-preserving parameterization requires a_min > 0".into(),
            ));
        }
        for &x in v {
            if !x.is_finite() {
                return Err(Error::NonFinite {
                    context: "factor parameter vector",
                    value: x,
                });
            }
        }
        Ok(FactorParams::new(b, l, j, a_min, mu, m0, u0, t0))
    }

    /// Default box bounds for the factor vector (paper §5.1: *"a declared
    /// bounded ... parameter domain"*). Returns `(lower, upper)`, each of length
    /// [`FACTOR_VECTOR_LEN`]. The factor-matrix entries, means and forcing are
    /// bounded to keep the objective well scaled; `a_min` is bounded to a small
    /// positive interval so `A` stays safely positive definite.
    pub fn default_bounds() -> (Vec<f64>, Vec<f64>) {
        let mut lo = vec![-20.0; FACTOR_VECTOR_LEN];
        let mut hi = vec![20.0; FACTOR_VECTOR_LEN];
        // a_min sits at index 12 in the layout of `to_vec`.
        lo[12] = 1e-3;
        hi[12] = 50.0;
        (lo, hi)
    }
}

/// `m − s·I`, used to deflate `A` before taking its square root in
/// [`FactorParams::from_model`].
fn subtract_scaled_identity(m: &Mat2, s: f64) -> Mat2 {
    [[m[0][0] - s, m[0][1]], [m[1][0], m[1][1] - s]]
}

/// Reconstruct the model from a factor vector using an explicit tolerance,
/// returning a detailed error on any infeasibility. Internal convenience used
/// by the calibration objective.
pub fn model_from_factor_vec(v: &[f64], t0: f64, tolerance: &Tolerance) -> Result<ModelParams> {
    FactorParams::from_vec(v, t0)?.to_model(tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worked_model() -> ModelParams {
        let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
        let d: Mat2 = [[0.3, 0.08], [0.08, 0.2]];
        let l = psd_sqrt_lower(&d);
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
    fn from_model_is_exact_round_trip() {
        let model = worked_model();
        let tol = Tolerance::default();
        let factors = FactorParams::from_model(&model).unwrap();
        let rebuilt = factors.to_model(&tol).unwrap();
        for (ra, rb) in model.a.iter().zip(rebuilt.a.iter()) {
            for (a, b) in ra.iter().zip(rb.iter()) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
        for (ra, rb) in model.diffusion().iter().zip(rebuilt.diffusion().iter()) {
            for (a, b) in ra.iter().zip(rb.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        for (ra, rb) in model.p0.iter().zip(rebuilt.p0.iter()) {
            for (a, b) in ra.iter().zip(rb.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        assert!((rebuilt.mu[0] - model.mu[0]).abs() < 1e-12);
        assert!((rebuilt.u0[1] - model.u0[1]).abs() < 1e-12);
    }

    #[test]
    fn vectorization_round_trips_and_bounds_are_feasible() {
        let model = worked_model();
        let factors = FactorParams::from_model(&model).unwrap();
        let v = factors.to_vec();
        assert_eq!(v.len(), FACTOR_VECTOR_LEN);
        let parsed = FactorParams::from_vec(&v, model.t0).unwrap();
        assert_eq!(factors, parsed);

        let (lo, hi) = FactorParams::default_bounds();
        assert_eq!(lo.len(), FACTOR_VECTOR_LEN);
        assert_eq!(hi.len(), FACTOR_VECTOR_LEN);
        for i in 0..FACTOR_VECTOR_LEN {
            assert!(lo[i] < hi[i]);
        }
        assert!(lo[12] > 0.0);
    }

    #[test]
    fn neutral_factor_reconstructs_admissible_model() {
        let tol = Tolerance::default();
        let fac = FactorParams::neutral(0.1, 0.0);
        let model = fac.to_model(&tol).unwrap();
        // A = (1 + a_min) I is positive definite with eigenvalue 1 + a_min.
        assert!((model.a[0][0] - 1.1).abs() < 1e-12);
        assert!((model.a[1][1] - 1.1).abs() < 1e-12);
        assert!(model.a[0][1].abs() < 1e-12);
    }

    #[test]
    fn from_vec_rejects_non_positive_a_min() {
        let mut v = FactorParams::from_model(&worked_model()).unwrap().to_vec();
        v[12] = -0.5;
        assert!(FactorParams::from_vec(&v, 0.0).is_err());
        v[12] = 0.0;
        assert!(FactorParams::from_vec(&v, 0.0).is_err());
    }

    #[test]
    fn near_singular_drift_round_trips_exactly() {
        // Regression: a_min = ½·λmin(A) is strictly inside (0, λmin) for every
        // validated A ≻ 0, so even a near-singular drift round-trips exactly.
        // A previous 1e-3 floor pushed a_min above λmin when λmin < 2e-3 and
        // distorted the reconstructed model.
        let tol = Tolerance::new(1e-12, 1e-12, 1e-12);
        let a_near_singular: Mat2 = [[2.0e-3, 0.0], [0.0, 4.0e-12]];
        let model = ModelParams::new(
            a_near_singular,
            [0.0, 0.0],
            [[0.1, 0.0], [0.0, 0.2]],
            [0.0, 0.0],
            [[1.0, 0.0], [0.0, 1.0]],
            [0.0, 0.0],
            0.0,
        );
        // Sanity: the near-singular drift is admissible under this tolerance.
        model.validate().unwrap();

        let factors = FactorParams::from_model(&model).unwrap();
        let lam_true = symmetric_eigenvalues(&a_near_singular);
        assert!(factors.a_min > 0.0 && factors.a_min < lam_true[1]);
        let rebuilt = factors.to_model(&tol).unwrap();
        let lam = symmetric_eigenvalues(&rebuilt.a);
        for i in 0..2 {
            assert!(
                (lam[i] - lam_true[i]).abs() <= 1e-13 * lam_true[0].abs().max(1.0),
                "eigenvalue {i}: {} vs {}",
                lam[i],
                lam_true[i]
            );
        }
    }
}
