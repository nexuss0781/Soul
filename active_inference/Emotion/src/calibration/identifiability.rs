//! Coordinate ambiguity and observability (paper §5.2).
//!
//! Paper §5.2 establishes that the observable process is invariant under an
//! arbitrary invertible linear change of coordinates `X'_t = T X_t`. For fixed
//! `A` and a fixed scalar observation vector `h`, the *deterministic* pair
//! `(X₀, u)` is observable in two dimensions precisely when the matrix with rows
//! `hᵀ` and `hᵀ A` has rank two — but this is a statement about deterministic
//! recoverability, **not** about statistical identifiability of all parameters
//! from finite noisy data. These facts must be checked before any coordinate
//! anchor is declared (paper §5.2, §5.3).

use crate::error::{Error, Result};
use crate::linalg::{apply, det, inverse, mul, transpose, Mat2, Vec2};
use crate::params::ModelParams;
use crate::records::{Record, RecordKind};
use crate::tolerance::Tolerance;

/// An invertible change of state coordinates `T ∈ ℝ^{2×2}` (paper §5.2, Prop. 8).
///
/// For any invertible `T`, define
///
/// ```text
/// X'_t = T X_t,
/// A'   = T A T⁻¹,   μ' = T μ,   u' = T u,   L' = T L,
/// m₀'  = T m₀,      P₀' = T P₀ Tᵀ,
/// h'   = T^{-T} h,
/// ```
///
/// The transformed model yields exactly the same distribution of the observed
/// `Yᵢ` and the same likelihood (Proposition 8). Fixing a coordinate convention
/// is therefore *not* empirical validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoordinateTransform {
    /// The change-of-basis matrix `T`.
    pub t: Mat2,
}

impl CoordinateTransform {
    /// Construct a coordinate transform, rejecting non-invertible (`det T = 0`)
    /// or non-finite matrices.
    pub fn new(t: Mat2) -> Result<Self> {
        let d = det(&t);
        if !d.is_finite() || d == 0.0 {
            return Err(Error::InvalidParameters(
                "coordinate transform T must be invertible (non-zero determinant)".into(),
            ));
        }
        Ok(CoordinateTransform { t })
    }

    /// The inverse `T⁻¹` of the change-of-basis matrix.
    pub fn inverse_matrix(&self) -> Mat2 {
        inverse(&self.t).expect("T is invertible by construction")
    }

    /// Whether `T` is orthogonal (`Tᵀ T = I`) within the tolerance policy.
    ///
    /// Orthogonal transforms are the canonical case of Proposition 8 that stays
    /// inside the symmetric-`A` admissible class (paper §5.2).
    pub fn is_orthogonal(&self, tol: &Tolerance) -> bool {
        let g = mul(&transpose(&self.t), &self.t);
        let scale = tol.scale(&g).max(1.0);
        (g[0][0] - 1.0).abs() <= tol.positive_definite * scale
            && (g[1][1] - 1.0).abs() <= tol.positive_definite * scale
            && g[0][1].abs() <= tol.positive_definite * scale
            && g[1][0].abs() <= tol.positive_definite * scale
    }

    /// Transform a full model under `X' = T X` (paper §5.2, Prop. 8).
    ///
    /// Reconstructs `A' = T A T⁻¹`, `μ' = T μ`, `u' = T u`, `L' = T L`,
    /// `m₀' = T m₀`, `P₀' = T P₀ Tᵀ`; reports the result as an admissible
    /// [`ModelParams`].
    ///
    /// **Admissibility caveat (paper §5.2):** an arbitrary invertible `T` need
    /// not preserve the symmetric-`A` parameter restriction — `A' = T A T⁻¹` is
    /// symmetric only when `T` is orthogonal (or, more generally, when `T`
    /// commutes with `A` in the appropriate sense). This function therefore
    /// fails with [`Error::InvalidParameters`] when the transformed `A'` is not
    /// symmetric within tolerance; the coordinate ambiguity *within* the
    /// admissible class is already demonstrated by orthogonal `T`.
    pub fn transform_model(&self, params: &ModelParams) -> Result<ModelParams> {
        let tinv = self.inverse_matrix();
        let a_prime = mul(&self.t, &mul(&params.a, &tinv));
        // A' must remain symmetric to stay in the admissible class (paper §5.2).
        let tol = &params.tolerance;
        let scale = tol.scale(&a_prime).max(1.0);
        if (a_prime[0][1] - a_prime[1][0]).abs() > tol.positive_definite * scale {
            return Err(Error::InvalidParameters(
                "coordinate transform does not preserve the symmetric-A parameter class; \
                 only orthogonal T (or T commuting with A) does (paper §5.2, Prop. 8)"
                    .into(),
            ));
        }
        let mu_prime = apply(&self.t, &params.mu);
        let u_prime = apply(&self.t, &params.u0);
        let l_prime = mul(&self.t, &params.l);
        let m0_prime = apply(&self.t, &params.m0);
        let p0_prime = mul(&mul(&self.t, &params.p0), &transpose(&self.t));
        let transformed = ModelParams::new(
            a_prime, mu_prime, l_prime, m0_prime, p0_prime, u_prime, params.t0,
        );
        transformed.validate()?;
        Ok(transformed)
    }

    /// Transform an observation vector under the change of coordinates:
    /// `h' = T^{-T} h` (paper §5.2, Prop. 8), so that
    /// `(h')ᵀ X' = hᵀ X`.
    pub fn transform_observation_vector(&self, h: &Vec2) -> Vec2 {
        let tinv = self.inverse_matrix();
        apply(&transpose(&tinv), h)
    }

    /// Transform a full record stream so that it is the `T`-image of the
    /// original (paper §5.2, Prop. 8). Observations get `h' = T^{-T} h`;
    /// `set_input` records get `u' = T u`; `read` records are unchanged.
    ///
    /// The result, scored under [`CoordinateTransform::transform_model`], yields
    /// the same log-likelihood as the original stream under the original model.
    pub fn transform_records(&self, records: &[Record]) -> Vec<Record> {
        records
            .iter()
            .map(|rec| match rec.kind {
                RecordKind::Observe { y, h, r } => {
                    Record::observe(rec.tau, y, self.transform_observation_vector(&h), r)
                }
                RecordKind::SetInput(u) => Record::set_input(rec.tau, apply(&self.t, &u)),
                RecordKind::Read => Record::read(rec.tau),
            })
            .collect()
    }
}

/// The 2×2 linear-observability matrix for a fixed drift `A` and scalar
/// observation vector `h` (paper §5.2):
///
/// ```text
/// O(h, A) = [ hᵀ     ]
///            [ hᵀ A   ]
/// ```
///
/// With rows `hᵀ` and `hᵀ A`, this has rank two exactly when the deterministic
/// initial state pair is recoverable from a noiseless continuous output.
pub fn observability_matrix(a: &Mat2, h: &Vec2) -> Mat2 {
    let ah = apply(a, h);
    [[h[0], h[1]], [ah[0], ah[1]]]
}

/// Whether `(A, h)` makes the deterministic pair observable: the observability
/// matrix (rows `hᵀ`, `hᵀ A`) has rank two (paper §5.2).
///
/// The test is scale-aware: `|det O|` must exceed `tol · scale(O)²`.
pub fn is_observable(a: &Mat2, h: &Vec2, tol: &Tolerance) -> bool {
    let o = observability_matrix(a, h);
    let scale = tol.scale(&o);
    det(&o).abs() > tol.positive_definite * scale * scale
}

/// Whether a *time-varying* observation schedule `{hᵢ}` makes the deterministic
/// pair observable: the stacked observability rows
/// `[hᵢᵀ; hᵢᵀ A]` (a `2k × 2` matrix) span `ℝ²`.
///
/// This is the rank-two test on the `2 × 2` Gram matrix `Oᵀ O`, which is
/// positive definite exactly when the schedule excites both coordinates.
pub fn is_observable_schedule(a: &Mat2, hs: &[Vec2], tol: &Tolerance) -> bool {
    if hs.is_empty() {
        return false;
    }
    // Accumulate Oᵀ O = Σ_i [[hᵢ·hᵢ, hᵢ·(A hᵢ)], [(A hᵢ)·hᵢ, (A hᵢ)·(A hᵢ)]].
    let mut g = [[0.0_f64; 2]; 2];
    let mut scale = 0.0_f64;
    for h in hs {
        let ah = apply(a, h);
        let hh = h[0] * h[0] + h[1] * h[1];
        let hah = h[0] * ah[0] + h[1] * ah[1];
        let ahah = ah[0] * ah[0] + ah[1] * ah[1];
        g[0][0] += hh;
        g[0][1] += hah;
        g[1][0] += hah;
        g[1][1] += ahah;
        scale = scale.max(hh.abs()).max(ahah.abs());
    }
    // det(Oᵀ O) > 0  ⇔  rank(O) = 2.
    let det_g = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    let scale = if scale > 0.0 { scale } else { 1.0 };
    // det(Oᵀ O) > 0  ⇔  rank(O) = 2, judged scale-aware.
    det_g > tol.positive_definite * (scale * scale)
}

/// Likelihood invariance error under Proposition 8 (paper §5.2).
///
/// Returns `|ℓ(model, records) − ℓ(T·model, T·records)|`. For an exact
/// implementation and finite-precision arithmetic this is the magnitude of the
/// floating-point discrepancy only; it measures the *coordinate non*-
/// *identifiability* of the entire parameter set `θ` (every invertible `T` gives
/// the same likelihood). The function fails only if either model is
/// inadmissible or a record stream is malformed.
pub fn likelihood_invariance_error(
    model: &ModelParams,
    records: &[Record],
    transform: &CoordinateTransform,
    tolerance: &Tolerance,
) -> Result<f64> {
    let ll_original = crate::calibration::likelihood::calibration_log_likelihood(model, records)?;
    let transformed_model = transform.transform_model(model)?;
    let transformed_records = transform.transform_records(records);
    let ll_transformed = crate::calibration::likelihood::calibration_log_likelihood(
        &transformed_model,
        &transformed_records,
    )?;
    let err = (ll_original - ll_transformed).abs();
    if !err.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "Proposition 8 likelihood invariance comparison".into(),
        });
    }
    // `tolerance` is accepted for API symmetry: the invariance is exact and does
    // not depend on the numerical tolerance policy.
    let _ = tolerance;
    Ok(err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::likelihood::calibration_log_likelihood;
    use crate::linalg::{identity, psd_sqrt_lower};

    fn base_model() -> ModelParams {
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

    fn rotation(theta: f64) -> Mat2 {
        let c = theta.cos();
        let s = theta.sin();
        [[c, -s], [s, c]]
    }

    #[test]
    fn proposition8_likelihood_is_coordinate_invariant() {
        let tol = Tolerance::default();
        let model = base_model();
        let records = [
            Record::observe(0.5, 0.3, [1.0, 0.4], 0.2),
            Record::set_input(0.5, [0.0, 0.0]),
            Record::observe(1.3, -0.2, [0.2, -0.8], 0.4),
            Record::observe(2.0, 0.1, [-0.4, 1.0], 0.25),
        ];
        let ll0 = calibration_log_likelihood(&model, &records).unwrap();

        for ang in [0.3_f64, 1.1, 2.4] {
            let t = rotation(ang);
            let ct = CoordinateTransform::new(t).unwrap();
            let ll_t = likelihood_invariance_error(&model, &records, &ct, &tol).unwrap();
            // The two likelihoods must agree to well within float drift.
            assert!(
                ll_t < 1e-9 * ll0.abs().max(1.0),
                "rotation {ang}: invariance error {ll_t} (ll0={ll0})"
            );
        }
    }

    #[test]
    fn transformed_model_reproduces_same_observations() {
        let tol = Tolerance::default();
        let model = base_model();
        // Orthogonal T (rotation) preserves the symmetric-A class (paper §5.2).
        let t = rotation(0.7);
        let ct = CoordinateTransform::new(t).unwrap();
        assert!(ct.is_orthogonal(&tol));
        let tm = ct.transform_model(&model).unwrap();
        // Equilibrium x* = μ + A⁻¹u must also transform by T.
        let xs = crate::equilibrium::equilibrium_point(&model.a, &model.mu, &model.u0);
        let xs_t = crate::equilibrium::equilibrium_point(&tm.a, &tm.mu, &tm.u0);
        let want = apply(&t, &xs);
        assert!((xs_t[0] - want[0]).abs() < 1e-12);
        assert!((xs_t[1] - want[1]).abs() < 1e-12);
        let _ = tol;
    }

    #[test]
    fn observability_rank_two_condition() {
        let tol = Tolerance::default();
        let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
        // h = e1: observability matrix [[1,0],[0.8,0.22]] has det 0.22 ≠ 0 → observable.
        assert!(is_observable(&a, &[1.0, 0.0], &tol));
        // h = [0,0] → zero matrix → not observable.
        assert!(!is_observable(&a, &[0.0, 0.0], &tol));
        // A single h aligned with the null space of hᵀ A? h=[0,1] gives rows
        // [[0,1],[0.22,0.5]] det = -0.22 → still observable.
        assert!(is_observable(&a, &[0.0, 1.0], &tol));

        // A single repeated h = e1 IS observable: the rows [hᵀ; hᵀA] =
        // [[1,0],[0.8,0.22]] already have rank 2 (det = 0.22 ≠ 0).
        let span = is_observable_schedule(&a, &[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], &tol);
        assert!(span);
        // A zero schedule excites nothing → not observable.
        let zero = is_observable_schedule(&a, &[[0.0, 0.0], [0.0, 0.0]], &tol);
        assert!(!zero);
        let full = is_observable_schedule(&a, &[[1.0, 0.0], [0.0, 1.0], [0.3, 0.7]], &tol);
        assert!(full);
    }

    #[test]
    fn non_orthogonal_transform_is_rejected_for_model() {
        // A non-orthogonal T maps A' out of the symmetric class (paper §5.2);
        // transform_model must reject it with a clear error.
        let model = base_model();
        let ct = CoordinateTransform::new([[1.3, 0.4], [-0.2, 0.9]]).unwrap();
        assert!(!ct.is_orthogonal(&Tolerance::default()));
        assert!(matches!(
            ct.transform_model(&model),
            Err(Error::InvalidParameters(_))
        ));
    }

    #[test]
    fn non_invertible_transform_is_rejected() {
        // Singular T (rows proportional) must be rejected.
        let bad = CoordinateTransform::new([[1.0, 2.0], [0.5, 1.0]]);
        assert!(matches!(bad, Err(Error::InvalidParameters(_))));
        // Identity is always valid.
        let id = CoordinateTransform::new(identity());
        assert!(id.is_ok());
    }
}
