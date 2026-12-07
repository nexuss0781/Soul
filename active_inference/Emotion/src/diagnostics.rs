//! Streaming innovation diagnostics and numerical health tracking
//! (paper §4.3 Thm 7, §5.3, §6.3, §7 Thm 10).
//!
//! Under the specified linear-Gaussian model and a predictable observation /
//! forcing schedule, Theorem 7 establishes two streaming properties:
//!
//! 1. The joint conditional log-likelihood of observed scalar records is the
//!    running sum `∑ᵢ ℓᵢ` computed immediately before each assimilation.
//! 2. Each standardized innovation `zᵢ = νᵢ / √sᵢ` has conditional standard
//!    normal distribution `N(0, 1)` given the preceding history, so the
//!    sequence `(zᵢ)` has theoretical mean `0`, variance `1`, skewness `0`,
//!    excess kurtosis `0`, mean squared value `E[zᵢ²] = 1`, and zero serial
//!    autocorrelation.
//!
//! Paper §4.3 notes that retaining every raw innovation requires `Θ(n)`
//! storage, whereas the engine's working memory must remain `O(1)` (Thm 10).
//! [`InnovationDiagnostics`] resolves this by maintaining exact one-pass
//! constant-size scalar accumulators (`O(1)` memory, `O(1)` work per
//! observation) for empirical moments and lag-1 serial correlation.
//!
//! [`NumericalDiagnostics`] implements the finite-arithmetic monitoring and
//! recorded sub-tolerance boundary correction policy of paper §6.3.

use crate::error::{Error, Result};
use crate::estimation::Innovation;
use crate::linalg::{mul, require_finite_matrix, symmetrize, transpose, Mat2};
use crate::spectral::{symmetric_eigenbasis, symmetric_eigenvalues};
use crate::tolerance::Tolerance;

/// Constant-memory `O(1)` streaming statistical summary of assimilated scalar
/// observations and their standardized innovations `zᵢ = νᵢ / √sᵢ`
/// (paper §4.3 Thm 7, §5.3, §7 Thm 10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InnovationDiagnostics {
    count: u64,
    log_likelihood: f64,
    nis_sum: f64,
    max_abs_z: f64,
    // Pébay / Terriberry one-pass central-moment accumulators for z_i.
    mean_z: f64,
    m2_z: f64,
    m3_z: f64,
    m4_z: f64,
    // Online bivariate Welford accumulators for consecutive pairs (z_{i-1}, z_i).
    prev_z: Option<f64>,
    pair_count: u64,
    pair_mean_x: f64,
    pair_mean_y: f64,
    pair_m2_x: f64,
    pair_m2_y: f64,
    pair_cov_xy: f64,
}

impl Default for InnovationDiagnostics {
    fn default() -> Self {
        Self::new()
    }
}

impl InnovationDiagnostics {
    /// Create an empty constant-size diagnostic accumulator.
    pub const fn new() -> Self {
        InnovationDiagnostics {
            count: 0,
            log_likelihood: 0.0,
            nis_sum: 0.0,
            max_abs_z: 0.0,
            mean_z: 0.0,
            m2_z: 0.0,
            m3_z: 0.0,
            m4_z: 0.0,
            prev_z: None,
            pair_count: 0,
            pair_mean_x: 0.0,
            pair_mean_y: 0.0,
            pair_m2_x: 0.0,
            pair_m2_y: 0.0,
            pair_cov_xy: 0.0,
        }
    }

    /// Reset all accumulators to the initial empty state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Incorporate one pre-assimilation [`Innovation`] in `O(1)` time and
    /// `O(1)` space.
    pub fn record(&mut self, innov: &Innovation) {
        let z = innov.z;
        let n_prev = self.count;
        let n = n_prev + 1;
        let nf = n as f64;

        let delta = z - self.mean_z;
        let delta_n = delta / nf;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * (n_prev as f64);

        self.m4_z += term1 * delta_n2 * (nf * nf - 3.0 * nf + 3.0) + 6.0 * delta_n2 * self.m2_z
            - 4.0 * delta_n * self.m3_z;
        self.m3_z += term1 * delta_n * (nf - 2.0) - 3.0 * delta_n * self.m2_z;
        self.m2_z += term1;
        self.mean_z += delta_n;

        if let Some(prev) = self.prev_z {
            let m = self.pair_count + 1;
            let mf = m as f64;
            let dx = prev - self.pair_mean_x;
            self.pair_mean_x += dx / mf;
            let dy = z - self.pair_mean_y;
            self.pair_mean_y += dy / mf;
            let dx2 = prev - self.pair_mean_x;
            let dy2 = z - self.pair_mean_y;
            self.pair_m2_x += dx * dx2;
            self.pair_m2_y += dy * dy2;
            self.pair_cov_xy += dx * dy2;
            self.pair_count = m;
        }

        self.prev_z = Some(z);
        self.count = n;
        self.log_likelihood += innov.log_density;
        self.nis_sum += innov.nis;
        self.max_abs_z = self.max_abs_z.max(z.abs());
    }

    /// Number of assimilated scalar observations `n_obs`.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Cumulative conditional log-likelihood `∑ᵢ ℓᵢ` (paper §4.3, Thm 7).
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// Mean predictive log-density `(∑ᵢ ℓᵢ) / n_obs` (paper §5.3), or `None`
    /// when no observations have been recorded.
    pub fn mean_log_density(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.log_likelihood / self.count as f64)
        }
    }

    /// Sample mean of standardized innovations `zᵢ` (target `0.0` under Thm 7),
    /// or `None` when `count == 0`.
    pub fn mean_z(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean_z)
        }
    }

    /// Unbiased sample variance of standardized innovations `zᵢ` (target `1.0`
    /// under Thm 7), or `None` when `count < 2`.
    pub fn variance_z(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2_z / (self.count - 1) as f64).max(0.0))
        }
    }

    /// Sample moment skewness of `zᵢ` (target `0.0` under Gaussianity, paper
    /// §4.3), or `None` when `count < 3` or sample variance is zero.
    pub fn skewness_z(&self) -> Option<f64> {
        if self.count < 3 || self.m2_z <= 0.0 {
            return None;
        }
        let n = self.count as f64;
        Some(n.sqrt() * self.m3_z / self.m2_z.powf(1.5))
    }

    /// Sample excess kurtosis of `zᵢ` (target `0.0` under Gaussianity, paper
    /// §4.3), or `None` when `count < 4` or sample variance is zero.
    pub fn excess_kurtosis_z(&self) -> Option<f64> {
        if self.count < 4 || self.m2_z <= 0.0 {
            return None;
        }
        let n = self.count as f64;
        Some(n * self.m4_z / (self.m2_z * self.m2_z) - 3.0)
    }

    /// Sample lag-1 Pearson autocorrelation of `(zᵢ₋₁, zᵢ)` (target `0.0`
    /// under conditional independence, paper §4.3 & §5.3), or `None` when
    /// `count < 3` or either lag series has zero variance.
    pub fn lag1_autocorrelation(&self) -> Option<f64> {
        if self.pair_count < 2 || self.pair_m2_x <= 0.0 || self.pair_m2_y <= 0.0 {
            return None;
        }
        let denom = (self.pair_m2_x * self.pair_m2_y).sqrt();
        if denom <= 0.0 || !denom.is_finite() {
            return None;
        }
        Some((self.pair_cov_xy / denom).clamp(-1.0, 1.0))
    }

    /// Cumulative normalized innovation squared `∑ᵢ νᵢ² / sᵢ = ∑ᵢ zᵢ²`
    /// (`χ²_{count}` under Thm 7).
    pub fn nis_sum(&self) -> f64 {
        self.nis_sum
    }

    /// Mean normalized innovation squared `(∑ᵢ zᵢ²) / n_obs` (target `1.0`
    /// under Thm 7), or `None` when `count == 0`.
    pub fn mean_nis(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.nis_sum / self.count as f64)
        }
    }

    /// Largest absolute standardized innovation `maxᵢ |zᵢ|` observed so far
    /// (`0.0` when `count == 0`).
    pub fn max_abs_z(&self) -> f64 {
        self.max_abs_z
    }
}

/// Numerical covariance-health counters and recorded sub-tolerance boundary
/// corrections (paper §6.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericalDiagnostics {
    /// Total covariance matrices validated.
    pub checked_covariances: u64,
    /// Number of sub-tolerance off-diagonal asymmetries explicitly symmetrized.
    pub symmetry_corrections: u64,
    /// Number of sub-tolerance negative eigenvalues (`−tol·scale ≤ λmin < 0`
    /// on a singular boundary) projected back to `0.0`.
    pub psd_floor_corrections: u64,
    /// Largest off-diagonal asymmetry `|P₀₁ − P₁₀|` observed on valid matrices.
    pub max_asymmetry_observed: f64,
    /// Smallest eigenvalue `λmin` observed across valid matrices prior to any
    /// sub-tolerance boundary floor (`+∞` when `checked_covariances == 0`).
    pub min_eigenvalue_observed: f64,
}

impl Default for NumericalDiagnostics {
    fn default() -> Self {
        Self::new()
    }
}

impl NumericalDiagnostics {
    /// Initialize fresh numerical health counters.
    pub const fn new() -> Self {
        NumericalDiagnostics {
            checked_covariances: 0,
            symmetry_corrections: 0,
            psd_floor_corrections: 0,
            max_asymmetry_observed: 0.0,
            min_eigenvalue_observed: f64::INFINITY,
        }
    }
}

/// Validate a covariance matrix against `tolerance`, explicitly symmetrizing
/// any sub-tolerance off-diagonal discrepancy and flooring any sub-tolerance
/// negative eigenvalue (`−tol·scale ≤ λmin < 0`), while recording every
/// correction in `diagnostics` (paper §6.3).
///
/// Fails with [`Error::CovarianceNotPsd`] — leaving `diagnostics` unchanged —
/// whenever asymmetry or a negative eigenvalue exceeds `tolerance`. Materially
/// indefinite covariances are **never** silently forced to PSD.
pub fn sanitize_covariance(
    p: &Mat2,
    tolerance: &Tolerance,
    context: &'static str,
    diagnostics: &mut NumericalDiagnostics,
) -> Result<Mat2> {
    validate_covariance_impl(p, tolerance, context, true, diagnostics)
}

/// Engine-internal covariance gate: validates against `tolerance`, leaves
/// already-PSD matrices bit-for-bit untouched, and repairs + records only
/// sub-tolerance negative eigenvalue drift (`−tol·scale ≤ λmin < 0`) on
/// singular boundaries.
pub(crate) fn check_engine_covariance(
    p: &Mat2,
    tolerance: &Tolerance,
    context: &'static str,
    diagnostics: &mut NumericalDiagnostics,
) -> Result<Mat2> {
    validate_covariance_impl(p, tolerance, context, false, diagnostics)
}

fn validate_covariance_impl(
    p: &Mat2,
    tolerance: &Tolerance,
    context: &'static str,
    always_symmetrize: bool,
    diagnostics: &mut NumericalDiagnostics,
) -> Result<Mat2> {
    require_finite_matrix(p, context)?;
    let s = tolerance.scale(p);
    let asym = (p[0][1] - p[1][0]).abs();
    if asym > tolerance.symmetry * s {
        return Err(Error::CovarianceNotPsd {
            context: context.into(),
        });
    }
    let lam = symmetric_eigenvalues(p);
    if lam[1] < -tolerance.positive_semidefinite * s {
        return Err(Error::CovarianceNotPsd {
            context: context.into(),
        });
    }

    diagnostics.checked_covariances += 1;
    diagnostics.max_asymmetry_observed = diagnostics.max_asymmetry_observed.max(asym);
    diagnostics.min_eigenvalue_observed = diagnostics.min_eigenvalue_observed.min(lam[1]);

    if lam[1] < 0.0 {
        let u = symmetric_eigenbasis(p);
        let d_clamped = [[lam[0].max(0.0), 0.0], [0.0, 0.0]];
        let mut repaired = symmetrize(&mul(&mul(&u, &d_clamped), &transpose(&u)));
        repaired[0][0] = repaired[0][0].max(0.0);
        repaired[1][1] = repaired[1][1].max(0.0);
        // Guard 1-ULP rounding in `(u0²)(u1²) < (u0·u1)²` so the repaired
        // matrix is strictly in the IEEE-754 PSD cone (`λmin ≥ 0.0`).
        for _ in 0..4 {
            if symmetric_eigenvalues(&repaired)[1] >= 0.0 {
                break;
            }
            repaired[0][0] = next_up_nonneg(repaired[0][0]);
            repaired[1][1] = next_up_nonneg(repaired[1][1]);
        }
        if symmetric_eigenvalues(&repaired)[1] < 0.0 {
            repaired[0][1] = 0.0;
            repaired[1][0] = 0.0;
        }
        diagnostics.psd_floor_corrections += 1;
        if asym > 0.0 {
            diagnostics.symmetry_corrections += 1;
        }
        return Ok(repaired);
    }

    if always_symmetrize && asym > 0.0 {
        diagnostics.symmetry_corrections += 1;
        return Ok(symmetrize(p));
    }

    Ok(*p)
}

/// Increment a finite non-negative `f64` by 1 ULP (Rust 1.74-compatible
/// equivalent of `f64::next_up`).
fn next_up_nonneg(x: f64) -> f64 {
    let pos = if x <= 0.0 { 0.0 } else { x };
    if pos.is_finite() {
        f64::from_bits(pos.to_bits() + 1)
    } else {
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_moments_and_lag1_match_exact_batch_formulas() {
        let m = [0.0, 0.0];
        let p = [[0.0, 0.0], [0.0, 0.0]];
        let h = [1.0, 0.0];
        // With m = 0, P = 0, r = 1: s = 1, so z_i == y_i exactly!
        let samples = [-1.5, 0.5, 2.0, -0.25, 1.25, -1.0, 0.75, -0.5];
        let mut diag = InnovationDiagnostics::new();
        for &y in &samples {
            let innov = Innovation::new(&m, &p, y, &h, 1.0).unwrap();
            diag.record(&innov);
        }

        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let m2: f64 = samples.iter().map(|x| (x - mean).powi(2)).sum();
        let m3: f64 = samples.iter().map(|x| (x - mean).powi(3)).sum();
        let m4: f64 = samples.iter().map(|x| (x - mean).powi(4)).sum();
        let var = m2 / (n - 1.0);
        let skew = n.sqrt() * m3 / m2.powf(1.5);
        let kurt = n * m4 / (m2 * m2) - 3.0;
        let nis: f64 = samples.iter().map(|x| x * x).sum();

        assert_eq!(diag.count(), samples.len() as u64);
        assert!((diag.mean_z().unwrap() - mean).abs() < 1e-14);
        assert!((diag.variance_z().unwrap() - var).abs() < 1e-14);
        assert!((diag.skewness_z().unwrap() - skew).abs() < 1e-13);
        assert!((diag.excess_kurtosis_z().unwrap() - kurt).abs() < 1e-13);
        assert!((diag.nis_sum() - nis).abs() < 1e-14);
        assert!((diag.mean_nis().unwrap() - nis / n).abs() < 1e-14);
        assert!((diag.max_abs_z() - 2.0).abs() < 1e-15);

        // Exact batch lag-1 correlation on pairs (samples[0..7], samples[1..8]).
        let xs = &samples[..samples.len() - 1];
        let ys = &samples[1..];
        let mx = xs.iter().sum::<f64>() / xs.len() as f64;
        let my = ys.iter().sum::<f64>() / ys.len() as f64;
        let vx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let vy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
        let cxy: f64 = xs
            .iter()
            .zip(ys.iter())
            .map(|(x, y)| (x - mx) * (y - my))
            .sum();
        let rho1 = cxy / (vx * vy).sqrt();
        assert!((diag.lag1_autocorrelation().unwrap() - rho1).abs() < 1e-14);
    }

    #[test]
    fn sanitize_covariance_records_sub_tolerance_and_rejects_indefinite() {
        let tol = Tolerance::default();
        let mut diag = NumericalDiagnostics::new();

        // Sub-tolerance negative eigenvalue and asymmetry are repaired & recorded.
        let near_singular = [[1.0, 5e-14], [0.0, -1e-14]];
        let clean = sanitize_covariance(&near_singular, &tol, "test cov", &mut diag).unwrap();
        assert_eq!(clean[0][1], clean[1][0]);
        assert!(symmetric_eigenvalues(&clean)[1] >= 0.0);
        assert_eq!(diag.checked_covariances, 1);
        assert_eq!(diag.psd_floor_corrections, 1);
        assert_eq!(diag.symmetry_corrections, 1);

        // Materially indefinite covariance fails atomically without altering counters.
        let before = diag;
        let bad = [[1.0, 0.0], [0.0, -1e-4]];
        assert!(matches!(
            sanitize_covariance(&bad, &tol, "bad cov", &mut diag),
            Err(Error::CovarianceNotPsd { .. })
        ));
        assert_eq!(diag, before);
    }
}
