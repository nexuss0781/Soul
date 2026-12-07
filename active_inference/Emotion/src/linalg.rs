//! Fixed-size two-dimensional linear algebra.
//!
//! All operations are allocation-free and work on stack arrays, which is the
//! basis of the complexity guarantee in paper §7: constant work and constant
//! working storage per record for dimension `d = 2`.
//!
//! Conventions:
//! * `Vec2` is a column vector `[x₀, x₁]ᵀ`.
//! * `Mat2` is row-major `[[a₀₀, a₀₁], [a₁₀, a₁₁]]`.

use crate::error::{Error, Result};
use crate::spectral::{symmetric_eigenbasis, symmetric_eigenvalues};

/// A two-dimensional real column vector.
pub type Vec2 = [f64; 2];

/// A two-by-two real matrix, row-major.
pub type Mat2 = [[f64; 2]; 2];

/// The 2×2 identity matrix.
pub fn identity() -> Mat2 {
    [[1.0, 0.0], [0.0, 1.0]]
}

/// The 2×2 zero matrix.
pub fn zeros() -> Mat2 {
    [[0.0, 0.0], [0.0, 0.0]]
}

/// Matrix transpose.
pub fn transpose(m: &Mat2) -> Mat2 {
    [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
}

/// Symmetrize a 2×2 matrix as `½(m + mᵀ)`.
pub fn symmetrize(m: &Mat2) -> Mat2 {
    let off = 0.5 * (m[0][1] + m[1][0]);
    [[m[0][0], off], [off, m[1][1]]]
}

/// Matrix product `a · b`.
pub fn mul(a: &Mat2, b: &Mat2) -> Mat2 {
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

/// Matrix sum.
pub fn add(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}

/// Matrix difference.
pub fn sub(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]
}

/// Scalar multiplication of a matrix.
pub fn scale(m: &Mat2, s: f64) -> Mat2 {
    [[m[0][0] * s, m[0][1] * s], [m[1][0] * s, m[1][1] * s]]
}

/// Vector sum `a + b`.
pub fn vec_add(a: &Vec2, b: &Vec2) -> Vec2 {
    [a[0] + b[0], a[1] + b[1]]
}

/// Vector difference `a − b`.
pub fn vec_sub(a: &Vec2, b: &Vec2) -> Vec2 {
    [a[0] - b[0], a[1] - b[1]]
}

/// Scalar multiplication of a vector `s · v`.
pub fn vec_scale(v: &Vec2, s: f64) -> Vec2 {
    [v[0] * s, v[1] * s]
}

/// Matrix applied to a vector, `m · v`.
pub fn apply(m: &Mat2, v: &Vec2) -> Vec2 {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}

/// Euclidean dot product `aᵀ b`.
pub fn dot(a: &Vec2, b: &Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Squared Euclidean norm `‖v‖₂² = vᵀ v`.
pub fn norm_sq(v: &Vec2) -> f64 {
    dot(v, v)
}

/// Overflow-safe Euclidean norm `‖v‖₂`.
pub fn norm(v: &Vec2) -> f64 {
    v[0].hypot(v[1])
}

/// Determinant of a 2×2 matrix: `a₀₀a₁₁ − a₀₁a₁₀`, evaluated via Kahan's
/// fused-multiply-add formula to limit cancellation when `a₀₀a₁₁ ≈ a₀₁a₁₀`.
pub fn det(m: &Mat2) -> f64 {
    let w = m[0][1] * m[1][0];
    let err = m[0][1].mul_add(m[1][0], -w);
    m[0][0].mul_add(m[1][1], -w) - err
}

/// Trace `a₀₀ + a₁₁`.
pub fn trace(m: &Mat2) -> f64 {
    m[0][0] + m[1][1]
}

/// Inverse of a symmetric 2×2 matrix `½(m + mᵀ)`, or `None` when singular
/// or non-finite.
///
/// For `[[a, b], [b, c]]` the inverse is `(1/det)·[[c, −b], [−b, a]]`.
/// Used for `A⁻¹` in the equilibrium point of paper §3.4.
pub fn inverse_symmetric(m: &Mat2) -> Option<Mat2> {
    let sym = symmetrize(m);
    let d = det(&sym);
    if !d.is_finite() || d == 0.0 {
        return None;
    }
    let inv_d = 1.0 / d;
    let out = [
        [sym[1][1] * inv_d, -sym[0][1] * inv_d],
        [-sym[0][1] * inv_d, sym[0][0] * inv_d],
    ];
    if all_finite(&out) {
        Some(out)
    } else {
        None
    }
}

/// Inverse of a general (not necessarily symmetric) 2×2 matrix, or `None` when
/// singular or non-finite. For `m = [[a, b], [c, d]]` the inverse is
/// `(1/det)·[[d, −b], [−c, a]]` with `det = ad − bc`.
///
/// Used by the coordinate-transform code of Component III (paper §5.2), where an
/// arbitrary invertible `T` need not be symmetric.
pub fn inverse(m: &Mat2) -> Option<Mat2> {
    let det = det(m);
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    let out = [
        [m[1][1] * inv_det, -m[0][1] * inv_det],
        [-m[1][0] * inv_det, m[0][0] * inv_det],
    ];
    if all_finite(&out) {
        Some(out)
    } else {
        None
    }
}

/// Outer product `v · vᵀ`.
pub fn outer(v: &Vec2) -> Mat2 {
    [[v[0] * v[0], v[0] * v[1]], [v[1] * v[0], v[1] * v[1]]]
}

/// Stable Givens rotation `(c, s, r)` satisfying
/// `[[c, s], [−s, c]] · [a, b]ᵀ = [r, 0]ᵀ` with `r ≥ 0` and `c² + s² = 1`.
pub fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        if a >= 0.0 {
            (1.0, 0.0, a)
        } else {
            (-1.0, 0.0, -a)
        }
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else {
        let r = a.hypot(b);
        (a / r, b / r, r)
    }
}

/// Exact Cholesky factor `L` (lower triangular, strictly positive diagonal)
/// of a 2×2 symmetric positive-definite matrix `m = L Lᵀ`, or `None` if `m`
/// is singular, indefinite, or non-finite.
pub fn cholesky_spd(m: &Mat2) -> Option<Mat2> {
    if !all_finite(m) {
        return None;
    }
    let sym = symmetrize(m);
    if sym[0][0] <= 0.0 {
        return None;
    }
    let l00 = sym[0][0].sqrt();
    if l00 == 0.0 || !l00.is_finite() {
        return None;
    }
    let l10 = sym[1][0] / l00;
    let schur = sym[1][1] - l10 * l10;
    if schur <= 0.0 || !schur.is_finite() {
        return None;
    }
    let l11 = schur.sqrt();
    if l11 == 0.0 || !l11.is_finite() {
        return None;
    }
    Some([[l00, 0.0], [l10, l11]])
}

/// Lower-triangular positive-semidefinite square-root factor `S` (`S₀₁ = 0`,
/// `S₀₀ ≥ 0`, `S₁₁ ≥ 0`) such that `S Sᵀ = PSD(½(m + mᵀ))`.
///
/// Works uniformly for strictly positive-definite, rank-1 singular (including
/// `m₀₀ = 0`), and zero 2×2 PSD matrices without small-pivot division. Any
/// tiny negative eigenvalue from floating-point rounding is floored at `0`;
/// callers must validate `m` against [`crate::Tolerance`] first so materially
/// indefinite matrices are rejected before factorization (§6.3).
pub fn psd_sqrt_lower(m: &Mat2) -> Mat2 {
    let lam = symmetric_eigenvalues(m);
    let s0 = lam[0].max(0.0).sqrt();
    let s1 = lam[1].max(0.0).sqrt();
    if s0 == 0.0 && s1 == 0.0 {
        return zeros();
    }
    let u = symmetric_eigenbasis(m);
    // B = U diag(s0, s1) satisfies B Bᵀ = PSD(m); R₀ = Bᵀ satisfies R₀ᵀ R₀ = PSD(m).
    let r00 = s0 * u[0][0];
    let r01 = s0 * u[1][0];
    let r10 = s1 * u[0][1];
    let r11 = s1 * u[1][1];

    // Left Givens rotation zeros out r10, turning R₀ into upper-triangular R.
    let (c, s, rho) = givens(r00, r10);
    let top_right = c * r01 + s * r11;
    let bot_right = (-s * r01 + c * r11).abs();

    // S = Rᵀ is lower-triangular with non-negative diagonal and S Sᵀ = Rᵀ R = B Bᵀ.
    [[rho, 0.0], [top_right, bot_right]]
}

/// Check that every entry of a matrix is finite.
pub fn all_finite(m: &Mat2) -> bool {
    m.iter().flatten().all(|x| x.is_finite())
}

/// Check that every component of a vector is finite.
pub fn vec_finite(v: &Vec2) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Require a finite vector, or return [`Error::NonFinite`] describing the
/// exact offending component.
pub(crate) fn require_finite_vec(v: &Vec2, context: &'static str) -> Result<()> {
    v.iter().try_for_each(|&x| {
        if x.is_finite() {
            Ok(())
        } else {
            Err(Error::NonFinite { context, value: x })
        }
    })
}

/// Require a finite matrix, or return [`Error::NonFinite`] describing the
/// first offending entry.
pub(crate) fn require_finite_matrix(m: &Mat2, context: &'static str) -> Result<()> {
    m.iter().flatten().try_for_each(|&x| {
        if x.is_finite() {
            Ok(())
        } else {
            Err(Error::NonFinite { context, value: x })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_symmetric_round_trip() {
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let inv = inverse_symmetric(&a).unwrap();
        let product = mul(&a, &inv);
        let id = identity();
        for (row_p, row_id) in product.iter().zip(id.iter()) {
            for (got, want) in row_p.iter().zip(row_id.iter()) {
                assert!((got - want).abs() < 1e-14);
            }
        }
        // Singular matrix has no inverse.
        assert!(inverse_symmetric(&[[1.0, 1.0], [1.0, 1.0]]).is_none());
    }

    #[test]
    fn det_and_trace() {
        assert_eq!(det(&[[2.0, 3.0], [4.0, 5.0]]), -2.0);
        assert_eq!(trace(&[[1.0, 2.0], [3.0, 4.0]]), 5.0);
    }

    #[test]
    fn vector_operations() {
        let a = [1.0, 2.0];
        let b = [3.0, 4.0];
        assert_eq!(dot(&a, &b), 11.0);
        assert_eq!(vec_add(&a, &b), [4.0, 6.0]);
        assert_eq!(vec_sub(&b, &a), [2.0, 2.0]);
        assert_eq!(vec_scale(&a, 2.5), [2.5, 5.0]);
        assert_eq!(norm_sq(&b), 25.0);
        assert!((norm(&b) - 5.0).abs() < 1e-15);
        assert_eq!(apply(&[[2.0, 0.0], [0.0, 3.0]], &a), [2.0, 6.0]);
        let o = outer(&a);
        assert_eq!(o, [[1.0, 2.0], [2.0, 4.0]]);
    }

    #[test]
    fn psd_sqrt_covers_spd_rank1_and_zero() {
        let cases = [
            [[0.7, 0.15], [0.15, 0.45]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[0.0, 0.0], [0.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ];
        for m in cases {
            let s = psd_sqrt_lower(&m);
            assert_eq!(s[0][1], 0.0, "must be lower triangular");
            assert!(s[0][0] >= 0.0 && s[1][1] >= 0.0);
            let rebuilt = mul(&s, &transpose(&s));
            for i in 0..2 {
                for j in 0..2 {
                    assert!((rebuilt[i][j] - m[i][j]).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn require_finite_vec_reports_exact_component() {
        let err = require_finite_vec(&[1.0, f64::NAN], "state mean").unwrap_err();
        match err {
            Error::NonFinite { context, value } => {
                assert_eq!(context, "state mean");
                assert!(value.is_nan());
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
