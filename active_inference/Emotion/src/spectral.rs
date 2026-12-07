//! Spectral decomposition of the symmetric positive-definite drift `A`
//! (paper §3.2) and the elementary function `φ_c(Δ)` (paper §6.3).
//!
//! Since `A = Aᵀ ≻ 0`, choose orthogonal `U` and positive eigenvalues
//! `λ₁, λ₂` such that `A = U diag(λ₁, λ₂) Uᵀ`. All transition quantities
//! are then evaluated in the eigenbasis with closed-form entries, so no
//! numerical time stepping is used (§3.2). The decomposition is analytic for
//! 2×2 matrices and therefore robust for repeated or nearly repeated
//! eigenvalues.

use crate::error::Result;
use crate::linalg::Mat2;
use crate::tolerance::Tolerance;

/// Spectral decomposition of a symmetric 2×2 matrix.
///
/// Stores the orthogonal eigenbasis `U` (columns are the eigenvectors) and
/// the eigenvalues, sorted in non-increasing order `λ₀ ≥ λ₁`. For a
/// positive-definite `A` both eigenvalues are strictly positive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spectral {
    /// Orthogonal matrix; its columns are the eigenvectors of `A`.
    pub u: Mat2,
    /// Eigenvalues `λ₀ ≥ λ₁`, both positive for admissible `A`.
    pub lam: [f64; 2],
}

impl Spectral {
    /// Decompose a symmetric positive-definite 2×2 matrix.
    ///
    /// Validates symmetry and positive definiteness with the declared
    /// tolerance first (§6.1); a rejected matrix never yields a decomposition.
    pub fn new(a: &Mat2, tolerance: &Tolerance) -> Result<Self> {
        if !tolerance.is_symmetric(a) {
            return Err(crate::error::Error::InvalidParameters(
                "A must be symmetric within the declared tolerance".into(),
            ));
        }
        if !tolerance.is_positive_definite(a) {
            return Err(crate::error::Error::InvalidParameters(
                "A must be positive definite within the declared tolerance".into(),
            ));
        }

        let lam = symmetric_eigenvalues(a);
        // Reconstruct the eigenbasis from the analytic rotation angle on the
        // symmetrized off-diagonal so that a repeated eigenvalue yields an
        // exact, well-conditioned orthonormal basis (any basis of the
        // eigenspace is admissible, §3.2).
        let u = symmetric_eigenbasis(a);
        Ok(Spectral { u, lam })
    }

    /// The exponential decay factors `e^{−λᵢΔ}`, in eigenvalue order.
    pub fn decay_factors(&self, delta: f64) -> [f64; 2] {
        [(-self.lam[0] * delta).exp(), (-self.lam[1] * delta).exp()]
    }

    /// φ factors `φ(λᵢ, Δ)` for the diagonal entries of `G`, in eigenvalue
    /// order.
    pub fn phi_factors(&self, delta: f64) -> [f64; 2] {
        [Self::phi(self.lam[0], delta), Self::phi(self.lam[1], delta)]
    }

    /// The elementary function
    /// `φ_c(Δ) = (1 − e^{−cΔ})/c` for `c > 0`, and `Δ` for `c = 0`
    /// (paper Eq. 3 and §6.3).
    ///
    /// Evaluated as `−expm1(−cΔ)/c` to avoid cancellation for small
    /// `cΔ`; the `c = 0` branch is the exact limit. (In this model the
    /// eigenvalues are positive, so the limit branch is defensive.)
    pub fn phi(c: f64, delta: f64) -> f64 {
        if delta == 0.0 {
            0.0
        } else if c > 0.0 {
            -(-c * delta).exp_m1() / c
        } else {
            delta
        }
    }
}

/// Eigenvalues of a symmetric 2×2 matrix `½(m + mᵀ)`, sorted in
/// non-increasing order `λ₀ ≥ λ₁`.
///
/// Normalizes by the infinity-norm scale to avoid intermediate overflow or
/// underflow across the full `f64` range, evaluates the dominant root without
/// sign cancellation, and recovers the smaller-magnitude root via Kahan's
/// fused-multiply-add 2×2 determinant so extreme eigenvalue ratios preserve
/// full significand accuracy.
pub(crate) fn symmetric_eigenvalues(m: &Mat2) -> [f64; 2] {
    let p = m[0][0];
    let q = 0.5 * (m[0][1] + m[1][0]);
    let r = m[1][1];
    if !p.is_finite() || !q.is_finite() || !r.is_finite() {
        return [f64::NAN, f64::NAN];
    }
    let s = p.abs().max(q.abs()).max(r.abs());
    if s == 0.0 {
        return [0.0, 0.0];
    }

    let ps = p / s;
    let qs = q / s;
    let rs = r / s;

    let half = 0.5 * (ps + rs);
    let off = (0.5 * (ps - rs)).hypot(qs);

    // Kahan's FMA 2×2 determinant on scaled entries: det_s = ps·rs − qs².
    let w = qs * qs;
    let err_w = qs.mul_add(qs, -w);
    let det_s = ps.mul_add(rs, -w) - err_w;

    let (a, b) = if half >= 0.0 {
        let hi = half + off;
        let lo = if hi > 0.0 { det_s / hi } else { 0.0 };
        (hi, lo)
    } else {
        let lo = half - off;
        let hi = if lo < 0.0 { det_s / lo } else { 0.0 };
        (hi, lo)
    };

    let hi = a.max(b) * s;
    let lo = a.min(b) * s;
    [hi, lo]
}

/// Eigenvectors of `½(m + mᵀ)`, as the columns of an orthogonal rotation
/// matrix `U` such that `½(m + mᵀ) = U diag(λ₀, λ₁) Uᵀ`.
pub(crate) fn symmetric_eigenbasis(m: &Mat2) -> Mat2 {
    let p = m[0][0];
    let q = 0.5 * (m[0][1] + m[1][0]);
    let r = m[1][1];
    let ang = 0.5 * (2.0 * q).atan2(p - r);
    let c = ang.cos();
    let s = ang.sin();
    [[c, -s], [s, c]]
}

/// Reconstruct `A = U diag(λ) Uᵀ` from a spectral decomposition (used by
/// tests and diagnostics).
pub fn reconstruct(spec: &Spectral) -> Mat2 {
    let d = [[spec.lam[0], 0.0], [0.0, spec.lam[1]]];
    crate::linalg::mul(
        &crate::linalg::mul(&spec.u, &d),
        &crate::linalg::transpose(&spec.u),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{mul, transpose};

    #[test]
    fn phi_limits_and_stability() {
        // c = 0 limit is exactly Δ.
        assert_eq!(Spectral::phi(0.0, 0.7), 0.7);
        // Δ = 0 is exactly 0 for any c.
        assert_eq!(Spectral::phi(0.8, 0.0), 0.0);
        // φ_c(Δ) → 1/c for large cΔ.
        let large = Spectral::phi(1e6, 10.0);
        assert!((large - 1e-6).abs() < 1e-15);
        // φ is increasing in Δ and bounded by Δ.
        let a = Spectral::phi(0.5, 0.3);
        let b = Spectral::phi(0.5, 0.4);
        assert!(a < b && a <= 0.3 && b <= 0.4);
    }

    #[test]
    fn eigenvalues_sorted_and_decomposition_reconstructs() {
        let tol = Tolerance::default();
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let spec = Spectral::new(&a, &tol).unwrap();
        assert!(spec.lam[0] >= spec.lam[1]);
        assert!(spec.lam[1] > 0.0);
        // A = U diag(λ) Uᵀ.
        let rebuilt = reconstruct(&spec);
        for i in 0..2 {
            for j in 0..2 {
                assert!((rebuilt[i][j] - a[i][j]).abs() < 1e-14);
            }
        }
        // U is orthogonal: U Uᵀ = I.
        let uut = mul(&spec.u, &transpose(&spec.u));
        assert!((uut[0][0] - 1.0).abs() < 1e-14);
        assert!((uut[1][1] - 1.0).abs() < 1e-14);
        assert!(uut[0][1].abs() < 1e-14);
    }

    #[test]
    fn high_aspect_ratio_and_extreme_scale_eigenvalues() {
        // Condition number 1e24: naive `half - off` collapses lam[1] to 0.0,
        // whereas Kahan FMA det / lam[0] recovers 1e-12 to full f64 precision.
        let diag_extreme = symmetric_eigenvalues(&[[1e12, 0.0], [0.0, 1e-12]]);
        assert!((diag_extreme[0] - 1e12).abs() / 1e12 < 1e-15);
        assert!((diag_extreme[1] - 1e-12).abs() / 1e-12 < 1e-15);

        // Coupled ill-conditioned SPD matrix: p = 1e8, r = 2e-8, q = 1.0 -> det = 1.0.
        let coupled = symmetric_eigenvalues(&[[1e8, 1.0], [1.0, 2e-8]]);
        assert!((coupled[0] - 1e8).abs() / 1e8 < 1e-14);
        assert!((coupled[1] - 1e-8).abs() / 1e-8 < 1e-14);

        // Extreme scales do not overflow or underflow intermediate squares.
        let huge = symmetric_eigenvalues(&[[3e250, 1e250], [1e250, 3e250]]);
        assert!((huge[0] - 4e250).abs() / 4e250 < 1e-14);
        assert!((huge[1] - 2e250).abs() / 2e250 < 1e-14);

        let tiny = symmetric_eigenvalues(&[[3e-250, 1e-250], [1e-250, 3e-250]]);
        assert!((tiny[0] - 4e-250).abs() / 4e-250 < 1e-14);
        assert!((tiny[1] - 2e-250).abs() / 2e-250 < 1e-14);
    }

    #[test]
    fn repeated_eigenvalue_gives_identity_basis() {
        let tol = Tolerance::default();
        let a = [[0.8, 0.0], [0.0, 0.8]];
        let spec = Spectral::new(&a, &tol).unwrap();
        assert_eq!(spec.lam[0], spec.lam[1]);
        assert!((spec.u[0][0] - 1.0).abs() < 1e-14);
        assert!((spec.u[1][1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn rejects_non_symmetric_zero_and_non_pd() {
        let tol = Tolerance::default();
        assert!(Spectral::new(&[[0.8, 0.3], [0.2, 0.5]], &tol).is_err());
        assert!(Spectral::new(&[[0.8, 0.9], [0.9, 0.5]], &tol).is_err());
        assert!(Spectral::new(&[[0.0, 0.0], [0.0, 0.0]], &tol).is_err());
    }
}
