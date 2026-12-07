//! Conditional state and predictive Gaussian distributions (paper §4, §4.3–4.4).
//!
//! Under the linear-Gaussian assumptions of paper §2, the conditional law of
//! `X_t` given the processed history `H` is completely represented by its
//! mean `m = E[X_t | H] ∈ ℝ²` and covariance `P = Cov(X_t | H) ∈ ℝ²ˣ²` with
//! `P = Pᵀ ⪰ 0` (singular covariances are explicitly permitted by §2.1).
//!
//! Likewise, the conditional pre-assimilation distribution of a declared
//! scalar measurement `Y = hᵀ X + ε`, `ε ~ N(0, r)` (`r > 0`), is the
//! one-dimensional Gaussian `N(hᵀ m, hᵀ P h + r)` of §4.3 Eq. 16 and §4.4.

use crate::error::{Error, Result};
use crate::linalg::{
    all_finite, apply, cholesky_spd, det, dot, norm_sq, psd_sqrt_lower, require_finite_matrix,
    require_finite_vec, sub, symmetrize, trace, vec_sub, Mat2, Vec2,
};
use crate::spectral::{symmetric_eigenbasis, symmetric_eigenvalues};
use crate::tolerance::Tolerance;

/// Log of `2π`, precomputed in `f64` for predictive and state log-densities.
const LN_2PI: f64 = 1.837_877_066_409_345_6; // ln(2 * pi)

/// Two-dimensional Gaussian conditional state distribution `N(m, P)`
/// (paper §4, §4.4).
///
/// Represents `X_t | H ~ N(m, P)` with `P = Pᵀ ⪰ 0`. The covariance may be
/// singular (rank 1 or rank 0, paper §2.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianState {
    /// Conditional mean `m = E[X_t | H]`.
    pub m: Vec2,
    /// Conditional covariance `P = Cov(X_t | H) ⪰ 0`.
    pub p: Mat2,
}

impl GaussianState {
    /// Validate `(m, p)` against `tolerance` and construct `N(m, P)`.
    ///
    /// Rejects non-finite components and matrices failing the symmetry or
    /// positive-semidefiniteness tolerance check (§6.1, §6.3).
    pub fn new(m: Vec2, p: Mat2, tolerance: &Tolerance) -> Result<Self> {
        require_finite_vec(&m, "Gaussian state mean")?;
        require_finite_matrix(&p, "Gaussian state covariance")?;
        if !tolerance.is_symmetric(&p) || !tolerance.is_positive_semidefinite(&p) {
            return Err(Error::CovarianceNotPsd {
                context: "GaussianState construction".into(),
            });
        }
        Ok(GaussianState { m, p })
    }

    /// Marginal variances `[P₀₀, P₁₁]`, clamped at `0.0` against sub-tolerance
    /// negative rounding on a degenerate coordinate.
    pub fn variances(&self) -> [f64; 2] {
        [self.p[0][0].max(0.0), self.p[1][1].max(0.0)]
    }

    /// Marginal standard deviations `[√P₀₀, √P₁₁]`.
    pub fn std_devs(&self) -> [f64; 2] {
        let v = self.variances();
        [v[0].sqrt(), v[1].sqrt()]
    }

    /// Symmetrized cross-covariance `½(P₀₁ + P₁₀)`.
    pub fn cross_covariance(&self) -> f64 {
        0.5 * (self.p[0][1] + self.p[1][0])
    }

    /// Pearson correlation `P₀₁ / √(P₀₀ P₁₁)` in `[−1, 1]`, or `None` when
    /// either coordinate has zero variance.
    pub fn correlation(&self) -> Option<f64> {
        let [s0, s1] = self.std_devs();
        let denom = s0 * s1;
        if denom <= 0.0 || !denom.is_finite() {
            return None;
        }
        Some((self.cross_covariance() / denom).clamp(-1.0, 1.0))
    }

    /// Minimum conditional expected squared Euclidean error
    /// `tr(P) = E[‖X − m‖₂² | H]` (paper §4.2, Thm 6).
    pub fn mmse_trace(&self) -> f64 {
        trace(&self.p).max(0.0)
    }

    /// Conditional expected squared Euclidean error of an arbitrary candidate
    /// point `a ∈ ℝ²`: `E[‖X − a‖₂² | H] = tr(P) + ‖m − a‖₂²` (Thm 6 proof).
    pub fn expected_squared_error(&self, a: &Vec2) -> f64 {
        let diff = vec_sub(&self.m, a);
        self.mmse_trace() + norm_sq(&diff)
    }

    /// Determinant `det(½(P + Pᵀ))`.
    pub fn det(&self) -> f64 {
        det(&symmetrize(&self.p))
    }

    /// Eigenvalues `λ₀ ≥ λ₁` of `½(P + Pᵀ)`.
    pub fn eigenvalues(&self) -> [f64; 2] {
        symmetric_eigenvalues(&self.p)
    }

    /// Principal uncertainty eigenvalues `λ₀ ≥ λ₁` and orthogonal eigenvector
    /// matrix `U` (columns are unit principal directions).
    pub fn principal_axes(&self) -> ([f64; 2], Mat2) {
        (
            symmetric_eigenvalues(&self.p),
            symmetric_eigenbasis(&self.p),
        )
    }

    /// Lower-triangular positive-semidefinite square-root factor `S` with
    /// `S Sᵀ = PSD(P)`, valid for both positive-definite and singular `P`.
    pub fn sqrt_factor(&self) -> Mat2 {
        psd_sqrt_lower(&self.p)
    }

    /// Loewner PSD dominance check `self.p ⪰ other.p`, i.e.,
    /// `self.p − other.p ⪰ 0` relative to the joint scale of both matrices.
    ///
    /// Used to verify the Theorem 6 covariance-reduction guarantee `P⁻ ⪰ P⁺`.
    pub fn loewner_dominates(&self, other: &GaussianState, tolerance: &Tolerance) -> bool {
        if !all_finite(&self.p) || !all_finite(&other.p) {
            return false;
        }
        let joint_scale = tolerance.scale(&self.p).max(tolerance.scale(&other.p));
        let diff = sub(&symmetrize(&self.p), &symmetrize(&other.p));
        if !all_finite(&diff) {
            return false;
        }
        let lam = symmetric_eigenvalues(&diff);
        lam[1] >= -tolerance.positive_semidefinite * joint_scale
    }

    /// Squared Mahalanobis distance `(x − m)ᵀ P⁻¹ (x − m)`, evaluated via
    /// Cholesky forward substitution. Returns `None` when `P` is singular or
    /// `x` is non-finite.
    pub fn mahalanobis_sq(&self, x: &Vec2) -> Option<f64> {
        if !x[0].is_finite() || !x[1].is_finite() {
            return None;
        }
        let l = cholesky_spd(&self.p)?;
        let dx = vec_sub(x, &self.m);
        let z0 = dx[0] / l[0][0];
        let z1 = (dx[1] - l[1][0] * z0) / l[1][1];
        let d2 = z0 * z0 + z1 * z1;
        if d2.is_finite() {
            Some(d2)
        } else {
            None
        }
    }

    /// Log-density `log N(x; m, P)` on `ℝ²` when `P ≻ 0`, or `None` when `P`
    /// is singular or `x` is non-finite.
    pub fn log_prob(&self, x: &Vec2) -> Option<f64> {
        if !x[0].is_finite() || !x[1].is_finite() {
            return None;
        }
        let l = cholesky_spd(&self.p)?;
        let dx = vec_sub(x, &self.m);
        let z0 = dx[0] / l[0][0];
        let z1 = (dx[1] - l[1][0] * z0) / l[1][1];
        let d2 = z0 * z0 + z1 * z1;
        let lp = -LN_2PI - (l[0][0].ln() + l[1][1].ln()) - 0.5 * d2;
        if lp.is_finite() {
            Some(lp)
        } else {
            None
        }
    }

    /// Differential entropy `½ log((2πe)² det P)` in nats when `P ≻ 0`, or
    /// `None` when `P` is singular.
    pub fn differential_entropy(&self) -> Option<f64> {
        let l = cholesky_spd(&self.p)?;
        let ent = 1.0 + LN_2PI + l[0][0].ln() + l[1][1].ln();
        if ent.is_finite() {
            Some(ent)
        } else {
            None
        }
    }

    /// Mean and variance `(hᵀ m, hᵀ P h)` of the noiseless linear functional
    /// `hᵀ X | H`.
    ///
    /// A sub-tolerance negative quadratic form on a singular nullspace of `P`
    /// is floored at `0` (§6.3); a materially negative one — an indefinite
    /// covariance — is a reported [`Error::CovarianceNotPsd`], never silently
    /// forced to PSD.
    pub fn project(&self, h: &Vec2) -> Result<(f64, f64)> {
        require_finite_vec(h, "projection vector h")?;
        let mean = dot(h, &self.m);
        let sym_p = symmetrize(&self.p);
        let p_scale = sym_p
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let raw_quad = dot(h, &apply(&sym_p, h));
        if !mean.is_finite() || !raw_quad.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "linear state projection".into(),
            });
        }
        let nullspace_slack = 1e-10 * p_scale * norm_sq(h);
        if raw_quad < -nullspace_slack {
            return Err(Error::CovarianceNotPsd {
                context: "negative quadratic form hᵀ P h in linear state projection".into(),
            });
        }
        Ok((mean, raw_quad.max(0.0)))
    }

    /// One-step predictive observation distribution `N(hᵀ m, hᵀ P h + r)` at
    /// the same timestamp (paper §4.4).
    pub fn predictive_observation(&self, h: &Vec2, r: f64) -> Result<PredictiveDistribution> {
        PredictiveDistribution::from_state(&self.m, &self.p, h, r)
    }
}

/// One-dimensional Gaussian predictive distribution `Y | H ~ N(mean, variance)`
/// of a scalar observation before assimilation (paper §4.3 Eq. 16, §4.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictiveDistribution {
    /// Predictive mean `ŷ = hᵀ m⁻`.
    pub mean: f64,
    /// Predictive variance `s = hᵀ P⁻ h + r > 0`.
    pub variance: f64,
}

impl PredictiveDistribution {
    /// Construct a validated scalar Gaussian predictive distribution with
    /// `variance > 0`.
    pub fn new(mean: f64, variance: f64) -> Result<Self> {
        if !mean.is_finite() {
            return Err(Error::NonFinite {
                context: "predictive observation mean",
                value: mean,
            });
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(Error::InvalidVariance { r: variance });
        }
        Ok(PredictiveDistribution { mean, variance })
    }

    /// Construct `N(hᵀ m, hᵀ P h + r)` from state moments `(m, P)` and
    /// measurement parameters `(h, r)` (paper Eq. 13, §4.4).
    pub fn from_state(m: &Vec2, p: &Mat2, h: &Vec2, r: f64) -> Result<Self> {
        require_finite_vec(m, "state mean for predictive distribution")?;
        require_finite_matrix(p, "state covariance for predictive distribution")?;
        require_finite_vec(h, "measurement vector h")?;
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }

        let mean = dot(h, m);
        if !mean.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predictive mean hᵀ m".into(),
            });
        }
        let sym_p = symmetrize(p);
        let p_scale = sym_p
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let raw_quad = dot(h, &apply(&sym_p, h));
        if !raw_quad.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predictive state variance hᵀ P h".into(),
            });
        }
        // Guard tiny negative rounding on a singular nullspace of P while
        // still rejecting genuinely indefinite covariances.
        let nullspace_slack = 1e-10 * p_scale * norm_sq(h);
        if raw_quad < -nullspace_slack {
            return Err(Error::CovarianceNotPsd {
                context: "negative quadratic form hᵀ P h in predictive distribution".into(),
            });
        }
        let variance = raw_quad.max(0.0) + r;
        if !variance.is_finite() || variance <= 0.0 {
            return Err(Error::NumericalOverflow {
                context: "predictive variance s = hᵀ P h + r".into(),
            });
        }
        Ok(PredictiveDistribution { mean, variance })
    }

    /// Predictive standard deviation `√s`.
    pub fn std_dev(&self) -> f64 {
        self.variance.sqrt()
    }

    /// Raw innovation (prediction residual) `ν = y − ŷ` (Eq. 13).
    pub fn innovation(&self, y: f64) -> Result<f64> {
        if !y.is_finite() {
            return Err(Error::NonFinite {
                context: "observed scalar y",
                value: y,
            });
        }
        let nu = y - self.mean;
        if !nu.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "innovation ν = y − hᵀ m⁻".into(),
            });
        }
        Ok(nu)
    }

    /// Standardized innovation `z = ν / √s`, which is conditionally standard
    /// normal `N(0, 1)` under the specified model (paper §4.3, Thm 7).
    pub fn standardized_innovation(&self, y: f64) -> Result<f64> {
        let nu = self.innovation(y)?;
        let z = nu / self.std_dev();
        if !z.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "standardized innovation z = ν / √s".into(),
            });
        }
        Ok(z)
    }

    /// Normalized innovation squared `ν² / s = z²` (`χ²₁` under the model).
    pub fn nis(&self, y: f64) -> Result<f64> {
        let z = self.standardized_innovation(y)?;
        let z2 = z * z;
        if !z2.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "normalized innovation squared ν² / s".into(),
            });
        }
        Ok(z2)
    }

    /// Conditional predictive log-density
    /// `ℓ = −½ [log(2π) + log s + ν² / s]` (paper §4.3, Eq. 16).
    pub fn log_density(&self, y: f64) -> Result<f64> {
        let z2 = self.nis(y)?;
        let ell = -0.5 * (LN_2PI + self.variance.ln() + z2);
        if !ell.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predictive log-density ℓ".into(),
            });
        }
        Ok(ell)
    }

    /// Conditional predictive density
    /// `p(y | H) = (2πs)^{−½} exp(−ν² / (2s))` (paper §4.3, Eq. 16).
    pub fn density(&self, y: f64) -> Result<f64> {
        let ell = self.log_density(y)?;
        let dens = ell.exp();
        if !dens.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predictive density p(y | H)".into(),
            });
        }
        Ok(dens)
    }

    /// Symmetric `k_sigma`-standard-deviation prediction interval
    /// `(ŷ − k √s, ŷ + k √s)` for `k_sigma ≥ 0`.
    pub fn symmetric_interval(&self, k_sigma: f64) -> Result<(f64, f64)> {
        if !k_sigma.is_finite() || k_sigma < 0.0 {
            return Err(Error::InvalidRecord(
                "interval multiplier k_sigma must be finite and non-negative".into(),
            ));
        }
        let half_width = k_sigma * self.std_dev();
        let lo = self.mean - half_width;
        let hi = self.mean + half_width;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predictive interval bounds".into(),
            });
        }
        Ok((lo, hi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_state_moments_mmse_and_density() {
        let tol = Tolerance::default();
        let st = GaussianState::new([0.4, -0.1], [[0.7, 0.15], [0.15, 0.45]], &tol).unwrap();

        assert_eq!(st.variances(), [0.7, 0.45]);
        assert!((st.mmse_trace() - 1.15).abs() < 1e-15);

        // Theorem 6 MMSE identity: E[‖X − a‖² | H] = tr(P) + ‖m − a‖² > tr(P) for a ≠ m.
        assert!((st.expected_squared_error(&st.m) - st.mmse_trace()).abs() < 1e-15);
        assert!(st.expected_squared_error(&[0.0, 0.0]) > st.mmse_trace());

        let corr = st.correlation().unwrap();
        assert!((corr - 0.15 / (0.7_f64 * 0.45).sqrt()).abs() < 1e-15);

        assert_eq!(st.mahalanobis_sq(&st.m).unwrap(), 0.0);
        let lp_mode = st.log_prob(&st.m).unwrap();
        let lp_off = st.log_prob(&[1.0, 0.5]).unwrap();
        assert!(lp_mode > lp_off);
        assert!(st.differential_entropy().unwrap().is_finite());

        // Singular rank-1 covariance is accepted; density/Mahalanobis return None cleanly.
        let sing = GaussianState::new([0.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], &tol).unwrap();
        assert!(sing.mahalanobis_sq(&[0.0, 0.0]).is_none());
        assert!(sing.log_prob(&[0.0, 0.0]).is_none());
        assert!(sing.differential_entropy().is_none());
        assert!((sing.correlation().unwrap() - 1.0).abs() < 1e-15);

        // Zero covariance is accepted; correlation is None.
        let zero = GaussianState::new([1.0, -2.0], [[0.0, 0.0], [0.0, 0.0]], &tol).unwrap();
        assert!(zero.correlation().is_none());
        assert_eq!(zero.mmse_trace(), 0.0);
    }

    #[test]
    fn project_flooring_and_indefinite_rejection() {
        // A sub-tolerance negative quadratic form on a singular nullspace is
        // floored at 0 (§6.3), while a materially indefinite covariance is a
        // reported failure, never silently clamped.
        let tol = Tolerance::default();
        let singular = GaussianState::new([0.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], &tol).unwrap();
        // h = (1, -1) lies in the nullspace: hᵀPh should be 0 + rounding.
        let (_, var) = singular.project(&[1.0, -1.0]).unwrap();
        assert!(var.abs() < 1e-12);

        // A materially indefinite covariance cannot pass validated
        // construction; built directly it must also be rejected by `project`
        // rather than clamped to zero variance.
        let indefinite = GaussianState {
            m: [0.0, 0.0],
            p: [[1.0, 0.0], [0.0, -1e-4]],
        };
        assert!(indefinite.project(&[0.0, 1.0]).is_err());
    }

    #[test]
    fn predictive_distribution_matches_worked_instance() {
        // Worked instance pre-update moments (§8 Eq. 23–24).
        let m_minus = [0.399_578_964_8, -0.149_039_914_4];
        let p_minus = [
            [0.406_363_333_7, 0.035_101_068_7],
            [0.035_101_068_7, 0.338_109_896_4],
        ];
        let pred =
            PredictiveDistribution::from_state(&m_minus, &p_minus, &[1.0, 0.4], 0.2).unwrap();
        let ell = pred.log_density(0.3).unwrap();
        assert!((ell - -0.733_508).abs() < 1e-5);
        assert!((pred.density(0.3).unwrap() - ell.exp()).abs() < 1e-15);
        let (lo, hi) = pred.symmetric_interval(2.0).unwrap();
        assert!(lo < pred.mean && pred.mean < hi);
    }
}
