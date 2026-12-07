//! Declared numerical tolerance policy (paper §6.3).
//!
//! The mathematical proofs use real arithmetic. In finite precision the engine
//! must check symmetry and positive (semi)definiteness with a *scale-aware*
//! tolerance, and must **fail** — not silently correct — when a negative
//! eigenvalue exceeds the declared tolerance. All tolerances are relative to
//! the entry magnitude of the matrix under test.

use crate::linalg::{all_finite, Mat2};

/// Relative tolerances used by the validation checks.
///
/// Defaults are chosen for binary64 (`f64`) arithmetic; every check scales
/// the tolerance with the infinity-norm of the matrix so the policy is
/// dimensionless with respect to the problem's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    /// Relative tolerance for symmetry: `|mᵢⱼ − mⱼᵢ| ≤ symmetry · scale`.
    pub symmetry: f64,
    /// Relative lower bound on the smallest eigenvalue for a matrix to be
    /// accepted as positive definite: `λmin ≥ positive_definite · scale`
    /// and `λmin > 0`.
    pub positive_definite: f64,
    /// Relative lower bound on the smallest eigenvalue for a matrix to be
    /// accepted as positive semidefinite: `λmin ≥ −positive_semidefinite ·
    /// scale`.
    pub positive_semidefinite: f64,
}

impl Default for Tolerance {
    fn default() -> Self {
        Tolerance {
            symmetry: 1e-12,
            positive_definite: 1e-10,
            positive_semidefinite: 1e-10,
        }
    }
}

impl Tolerance {
    /// Create a policy with explicitly declared relative tolerances.
    ///
    /// # Panics
    /// Panics only if a declared tolerance is negative or non-finite; such a
    /// policy is meaningless and is rejected at construction rather than
    /// producing silently wrong checks.
    pub fn new(symmetry: f64, positive_definite: f64, positive_semidefinite: f64) -> Self {
        assert!(
            symmetry.is_finite()
                && symmetry >= 0.0
                && positive_definite.is_finite()
                && positive_definite >= 0.0
                && positive_semidefinite.is_finite()
                && positive_semidefinite >= 0.0,
            "tolerance values must be finite and non-negative"
        );
        Tolerance {
            symmetry,
            positive_definite,
            positive_semidefinite,
        }
    }

    /// Infinity-norm scale of a matrix: the largest absolute entry.
    pub(crate) fn scale(&self, m: &Mat2) -> f64 {
        m.iter().flatten().map(|&x| x.abs()).fold(0.0_f64, f64::max)
    }

    /// Symmetry check: every entry must be finite and the off-diagonal pair
    /// must agree within `symmetry · scale`.
    pub fn is_symmetric(&self, m: &Mat2) -> bool {
        if !all_finite(m) {
            return false;
        }
        let s = self.scale(m);
        (m[0][1] - m[1][0]).abs() <= self.symmetry * s
    }

    /// Positive-semidefiniteness check: the matrix must pass [`Self::is_symmetric`],
    /// is symmetrized `½(m + mᵀ)`, and its eigenvalues must satisfy
    /// `λmin ≥ −positive_semidefinite · scale`.
    pub fn is_positive_semidefinite(&self, m: &Mat2) -> bool {
        if !self.is_symmetric(m) {
            return false;
        }
        let s = self.scale(m);
        let lam = crate::spectral::symmetric_eigenvalues(m);
        lam[1] >= -self.positive_semidefinite * s
    }

    /// Strict positive-definiteness check: symmetric, non-zero, `λmin > 0`,
    /// and `λmin ≥ positive_definite · scale`.
    pub fn is_positive_definite(&self, m: &Mat2) -> bool {
        if !self.is_symmetric(m) {
            return false;
        }
        let s = self.scale(m);
        if s <= 0.0 {
            return false;
        }
        let lam = crate::spectral::symmetric_eigenvalues(m);
        lam[1] > 0.0 && lam[1] >= self.positive_definite * s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetry_check() {
        let tol = Tolerance::default();
        assert!(tol.is_symmetric(&[[1.0, 2.0], [2.0, 3.0]]));
        assert!(!tol.is_symmetric(&[[1.0, 2.0], [2.1, 3.0]]));
        // Tiny asymmetry within tolerance is accepted.
        let loose = Tolerance::new(1e-9, 1e-10, 1e-10);
        assert!(loose.is_symmetric(&[[1.0, 2.0], [2.0 + 1e-10, 3.0]]));
        // Non-finite entries are always rejected.
        assert!(!tol.is_symmetric(&[[f64::NAN, 0.0], [0.0, 1.0]]));
        assert!(!tol.is_symmetric(&[[f64::INFINITY, 0.0], [0.0, 1.0]]));
    }

    #[test]
    fn definiteness_checks() {
        let tol = Tolerance::default();
        assert!(tol.is_positive_definite(&[[0.8, 0.22], [0.22, 0.5]]));
        assert!(tol.is_positive_semidefinite(&[[0.8, 0.22], [0.22, 0.5]]));
        // Zero matrix is PSD, never PD.
        assert!(!tol.is_positive_definite(&[[0.0, 0.0], [0.0, 0.0]]));
        assert!(tol.is_positive_semidefinite(&[[0.0, 0.0], [0.0, 0.0]]));
        // Zero tolerance still requires strict positivity for PD.
        let zero_tol = Tolerance::new(0.0, 0.0, 0.0);
        assert!(!zero_tol.is_positive_definite(&[[0.0, 0.0], [0.0, 0.0]]));
        // Singular rank-1 matrix is PSD, never PD.
        assert!(!tol.is_positive_definite(&[[1.0, 1.0], [1.0, 1.0]]));
        assert!(tol.is_positive_semidefinite(&[[1.0, 1.0], [1.0, 1.0]]));
        // Indefinite: rejected by both.
        assert!(!tol.is_positive_definite(&[[1.0, 2.0], [2.0, 1.0]]));
        assert!(!tol.is_positive_semidefinite(&[[1.0, 2.0], [2.0, 1.0]]));
    }
}
