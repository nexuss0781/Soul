//! Component II: exact sequential state estimation (paper §4).
//!
//! Consumes the Component I spectral transition substrate (`F_Δ, G_Δ, Q_Δ`) to
//! maintain the exact conditional Gaussian distribution `X_t | H ~ N(m, P)`:
//!
//! * **§4.1 Prediction between records (Thm 5, Eq. 12):**
//!   `m⁻ = F_Δ m + G_Δ (Aμ + u)`, `P⁻ = F_Δ P F_Δᵀ + Q_Δ`, with exact identity
//!   at `Δ = 0`.
//! * **§4.2 Observation and uncertainty update (Thm 6, Eq. 13–15):**
//!   `ν = y − hᵀ m⁻`, `s = hᵀ P⁻ h + r`, `k = P⁻ h / s`, `m⁺ = m⁻ + k ν`, and
//!   Joseph stabilized covariance `P⁺ = (I − k hᵀ) P⁻ (I − k hᵀ)ᵀ + r k kᵀ`
//!   (algebraically equivalent to `P⁻ − P⁻ h hᵀ P⁻ / s`).
//! * **§4.3 Predictive density and streaming likelihood (Thm 7, Eq. 16):**
//!   `p(y | H) = (2πs)^−½ exp(−ν² / (2s))`,
//!   `ℓ = −½ [log(2π) + log s + ν² / s]`, and standardized innovation
//!   `z = ν / √s ~ N(0, 1)`.
//! * **§4.4 Output and predictive parameters:** `(m, P)` and one-step
//!   predictive observation moments `(hᵀ m, hᵀ P h + r)`.

use crate::equilibrium::equilibrium_point;
use crate::error::{Error, Result};
use crate::linalg::{
    add, apply, dot, identity, mul, norm_sq, outer, require_finite_matrix, require_finite_vec,
    scale, sub, symmetrize, transpose, vec_add, vec_sub, zeros, Mat2, Vec2,
};
use crate::spectral::Spectral;
use crate::state::{GaussianState, PredictiveDistribution};
use crate::tolerance::Tolerance;
use crate::transition::Transition;

/// One constant-forcing interval `[t, t + duration)` with forcing rate `u`
/// (paper §2.1, Def. 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForcingSegment {
    /// Duration `Δ ≥ 0` of the half-open interval.
    pub duration: f64,
    /// Constant forcing rate `u ∈ ℝ²` active over the interval.
    pub u: Vec2,
}

impl ForcingSegment {
    /// Construct a forcing segment `(duration, u)`.
    pub fn new(duration: f64, u: Vec2) -> Self {
        ForcingSegment { duration, u }
    }
}

/// Exact Gaussian prediction result over a single constant-forcing interval
/// (paper §4.1, Thm 5, Eq. 12).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// Predicted mean `m⁻ = F_Δ m + G_Δ (Aμ + u)`.
    pub m_minus: Vec2,
    /// Predicted covariance `P⁻ = F_Δ P F_Δᵀ + Q_Δ`.
    pub p_minus: Mat2,
    /// Elapsed time `Δ ≥ 0`.
    pub delta: f64,
    /// Exact transition kernel `(F_Δ, G_Δ, Q_Δ)` used for the step.
    pub transition: Transition,
}

impl Prediction {
    /// Validate and wrap `(m⁻, P⁻)` as a [`GaussianState`].
    pub fn into_state(self, tolerance: &Tolerance) -> Result<GaussianState> {
        GaussianState::new(self.m_minus, self.p_minus, tolerance)
    }
}

/// Exact one-interval Gaussian prediction (paper §4.1, Thm 5, Eq. 12).
///
/// Evaluates `m⁻ = F_Δ m + G_Δ (Aμ + u)` and `P⁻ = F_Δ P F_Δᵀ + Q_Δ`.
/// At `Δ = 0`, returns `(m, P)` identically unchanged per §4.1.
#[allow(clippy::too_many_arguments)]
pub fn predict_step(
    m: &Vec2,
    p: &Mat2,
    spec: &Spectral,
    a: &Mat2,
    mu: &Vec2,
    d: &Mat2,
    u: &Vec2,
    delta: f64,
) -> Result<Prediction> {
    require_finite_vec(m, "prior mean m")?;
    require_finite_matrix(p, "prior covariance P")?;
    require_finite_vec(u, "forcing rate u")?;
    if !delta.is_finite() {
        return Err(Error::NonFinite {
            context: "prediction elapsed time delta",
            value: delta,
        });
    }
    if delta < 0.0 {
        return Err(Error::InvalidRecord(format!(
            "prediction elapsed time delta must be >= 0, got {delta}"
        )));
    }
    if delta == 0.0 {
        return Ok(Prediction {
            m_minus: *m,
            p_minus: *p,
            delta: 0.0,
            transition: Transition {
                f: identity(),
                g: zeros(),
                q: zeros(),
            },
        });
    }

    let tr = Transition::from_spectral(spec, d, delta);
    let b = vec_add(&apply(a, mu), u);
    let m_minus = tr.apply_mean(m, &b);
    let p_minus = tr.apply_cov(p);
    require_finite_vec(&m_minus, "predicted mean m⁻")?;
    require_finite_matrix(&p_minus, "predicted covariance P⁻")?;

    Ok(Prediction {
        m_minus,
        p_minus,
        delta,
        transition: tr,
    })
}

/// Equilibrium-shifted transition mean `x* + F_Δ (m − x*)` with
/// `x* = μ + A⁻¹ u` (paper §3.4), algebraically identical to Eq. 12.
pub fn predict_mean_equilibrium(
    m: &Vec2,
    transition: &Transition,
    a: &Mat2,
    mu: &Vec2,
    u: &Vec2,
) -> Vec2 {
    let x_star = equilibrium_point(a, mu, u);
    let offset = vec_sub(m, &x_star);
    vec_add(&x_star, &apply(&transition.f, &offset))
}

/// Exact multi-interval Gaussian prediction across a piecewise-constant
/// forcing schedule (paper §2.1 Def. 1, §3.3 Thm 3, §4.1 Thm 5, §4.4).
#[allow(clippy::too_many_arguments)]
pub fn predict_piecewise(
    m: &Vec2,
    p: &Mat2,
    spec: &Spectral,
    a: &Mat2,
    mu: &Vec2,
    d: &Mat2,
    segments: &[ForcingSegment],
    tolerance: &Tolerance,
) -> Result<GaussianState> {
    let initial = GaussianState::new(*m, *p, tolerance)?;
    let mut cur_m = initial.m;
    let mut cur_p = initial.p;
    for seg in segments {
        let step = predict_step(&cur_m, &cur_p, spec, a, mu, d, &seg.u, seg.duration)?;
        let validated = GaussianState::new(step.m_minus, step.p_minus, tolerance)?;
        cur_m = validated.m;
        cur_p = validated.p;
    }
    Ok(GaussianState { m: cur_m, p: cur_p })
}

/// Innovation and predictive-likelihood quantities of a single scalar
/// observation before assimilation (paper §4.2 Eq. 13, §4.3 Thm 7 Eq. 16).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Innovation {
    /// Pre-assimilation predicted observation mean `ŷ = hᵀ m⁻`.
    pub predicted_mean: f64,
    /// Raw innovation (prediction residual) `ν = y − hᵀ m⁻` (Eq. 13).
    pub nu: f64,
    /// Pre-assimilation observation variance `s = hᵀ P⁻ h + r > 0` (Eq. 13).
    pub s: f64,
    /// Kalman gain vector `k = P⁻ h / s` (Eq. 13).
    pub k: Vec2,
    /// Standardized innovation `z = ν / √s`, conditionally `N(0, 1)` given the
    /// preceding history under the specified model (Thm 7).
    pub z: f64,
    /// Normalized innovation squared `ν² / s = z²` (`χ²₁` under the model).
    pub nis: f64,
    /// Conditional predictive log-density `ℓ = −½ [log(2π) + log s + ν²/s]`
    /// (Eq. 16).
    pub log_density: f64,
}

impl Innovation {
    /// Compute the innovation and predictive log-density for a predicted state
    /// `(m, p)` and scalar observation `(y, h, r)` (paper Eq. 13, Eq. 16).
    ///
    /// Because `P⁻ ⪰ 0` and `r > 0`, `s > 0` including `h = 0` and singular
    /// `P⁻ = 0`. Rejects non-finite inputs, `r ≤ 0`, negative quadratic forms
    /// exceeding rounding slack, and numerical overflow (§6.1–6.3).
    pub fn new(m: &Vec2, p: &Mat2, y: f64, h: &Vec2, r: f64) -> Result<Self> {
        require_finite_vec(m, "predicted mean m⁻")?;
        require_finite_matrix(p, "predicted covariance P⁻")?;
        if !y.is_finite() {
            return Err(Error::InvalidRecord(
                "observation value y is not finite".into(),
            ));
        }
        require_finite_vec(h, "observation vector h")?;
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }

        let ph = apply(p, h);
        require_finite_vec(&ph, "cross-covariance P⁻ h")?;

        let raw_quad = dot(h, &ph);
        if !raw_quad.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "observation quadratic form hᵀ P⁻ h".into(),
            });
        }
        let p_scale = p.iter().flatten().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let nullspace_slack = 1e-10 * p_scale * norm_sq(h);
        if raw_quad < -nullspace_slack {
            return Err(Error::CovarianceNotPsd {
                context: "negative hᵀ P⁻ h while computing innovation".into(),
            });
        }
        let s = raw_quad.max(0.0) + r;
        if !s.is_finite() || s <= 0.0 {
            return Err(Error::NumericalOverflow {
                context: "innovation predictive variance s".into(),
            });
        }

        let k = [ph[0] / s, ph[1] / s];
        require_finite_vec(&k, "Kalman gain k")?;

        let predicted_mean = dot(h, m);
        if !predicted_mean.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "predicted observation mean hᵀ m⁻".into(),
            });
        }
        let nu = y - predicted_mean;
        if !nu.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "innovation residual ν = y − hᵀ m⁻".into(),
            });
        }

        let sqrt_s = s.sqrt();
        let z = nu / sqrt_s;
        if !z.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "standardized innovation z = ν / √s".into(),
            });
        }
        let nis = z * z;
        if !nis.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "normalized innovation squared ν² / s".into(),
            });
        }

        let log_density = -0.5 * ((2.0 * std::f64::consts::PI).ln() + s.ln() + nis);
        if !log_density.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "observation predictive log-density ℓ".into(),
            });
        }

        Ok(Innovation {
            predicted_mean,
            nu,
            s,
            k,
            z,
            nis,
            log_density,
        })
    }

    /// Conditional predictive density `p(y | H) = (2πs)^{−½} exp(−ν² / (2s))`
    /// (paper §4.3, Eq. 16).
    pub fn predictive_density(&self) -> f64 {
        self.log_density.exp()
    }

    /// Pre-assimilation scalar predictive distribution `N(ŷ, s)`.
    pub fn predictive_distribution(&self) -> PredictiveDistribution {
        PredictiveDistribution {
            mean: self.predicted_mean,
            variance: self.s,
        }
    }
}

/// Exact Gaussian posterior update in Joseph stabilized covariance form
/// (paper §4.2, Thm 6, Eq. 14–15).
///
/// `m⁺ = m⁻ + k ν`, `P⁺ = (I − k hᵀ) P⁻ (I − k hᵀ)ᵀ + r k kᵀ`.
/// Both terms in `P⁺` are positive semidefinite, limiting loss of PSD in
/// finite precision (§6.3).
pub fn assimilate(m: &Vec2, p: &Mat2, innov: &Innovation, h: &Vec2, r: f64) -> (Vec2, Mat2) {
    let m_plus = [m[0] + innov.k[0] * innov.nu, m[1] + innov.k[1] * innov.nu];

    // T = I − k hᵀ; symmetrize preserves exact structural symmetry of T P Tᵀ.
    let t = [
        [1.0 - innov.k[0] * h[0], -innov.k[0] * h[1]],
        [-innov.k[1] * h[0], 1.0 - innov.k[1] * h[1]],
    ];
    let t_t = transpose(&t);
    let corrected = symmetrize(&add(&mul(&mul(&t, p), &t_t), &scale(&outer(&innov.k), r)));
    (m_plus, corrected)
}

/// Canonical rank-1 downdate form of the posterior update (paper Eq. 14):
/// `m⁺ = m⁻ + k ν`, `P⁺ = P⁻ − (P⁻ h)(P⁻ h)ᵀ / s`.
///
/// Algebraically equivalent to [`assimilate`] (Thm 6), provided for analytic
/// cross-verification; production streaming uses [`assimilate`] (Joseph form)
/// per §6.2–6.3.
pub fn assimilate_standard(m: &Vec2, p: &Mat2, innov: &Innovation, h: &Vec2) -> (Vec2, Mat2) {
    let m_plus = [m[0] + innov.k[0] * innov.nu, m[1] + innov.k[1] * innov.nu];
    let delta_p = covariance_reduction(p, innov, h);
    let p_plus = sub(p, &delta_p);
    (m_plus, p_plus)
}

/// Exact rank-1 positive-semidefinite covariance reduction
/// `ΔP = P⁻ − P⁺ = P⁻ h hᵀ P⁻ / s ⪰ 0` (paper §4.2, Thm 6 proof).
pub fn covariance_reduction(p: &Mat2, innov: &Innovation, h: &Vec2) -> Mat2 {
    let ph = apply(p, h);
    symmetrize(&scale(&outer(&ph), 1.0 / innov.s))
}

/// Complete validated single-observation posterior transition (`(m⁻, P⁻)` to
/// `(m⁺, P⁺)` plus its [`Innovation`], paper §4.2–4.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosteriorUpdate {
    /// Pre-assimilation mean `m⁻`.
    pub m_minus: Vec2,
    /// Pre-assimilation covariance `P⁻`.
    pub p_minus: Mat2,
    /// Posterior mean `m⁺ = E[X_t | H, Y = y]`.
    pub m_plus: Vec2,
    /// Posterior covariance `P⁺ = Cov(X_t | H, Y = y)`.
    pub p_plus: Mat2,
    /// Innovation and predictive likelihood of the assimilated observation.
    pub innovation: Innovation,
}

impl PosteriorUpdate {
    /// Posterior conditional state wrapped as [`GaussianState`].
    pub fn posterior_state(&self) -> GaussianState {
        GaussianState {
            m: self.m_plus,
            p: self.p_plus,
        }
    }
}

/// Validate `(m_minus, p_minus)`, compute [`Innovation`], execute the Joseph
/// update (Eq. 15), and verify the posterior against `tolerance` (§6.1–6.3).
pub fn observe_update(
    m_minus: &Vec2,
    p_minus: &Mat2,
    y: f64,
    h: &Vec2,
    r: f64,
    tolerance: &Tolerance,
) -> Result<PosteriorUpdate> {
    let prior = GaussianState::new(*m_minus, *p_minus, tolerance)?;
    let innovation = Innovation::new(&prior.m, &prior.p, y, h, r)?;
    let (m_plus, p_plus) = assimilate(&prior.m, &prior.p, &innovation, h, r);
    let post = GaussianState::new(m_plus, p_plus, tolerance)?;
    Ok(PosteriorUpdate {
        m_minus: prior.m,
        p_minus: prior.p,
        m_plus: post.m,
        p_plus: post.p,
        innovation,
    })
}

/// Predictive parameters of a declared future measurement at the same
/// timestamp (paper §4.4): `(hᵀ m, hᵀ P h + r)` for mean and variance of
/// the predicted observation.
pub fn predictive_measurement(m: &Vec2, p: &Mat2, h: &Vec2, r: f64) -> (f64, f64) {
    let mean = dot(h, m);
    let var = dot(h, &apply(p, h)) + r;
    (mean, var)
}

/// Validated scalar [`PredictiveDistribution`] `N(hᵀ m, hᵀ P h + r)` at the
/// same timestamp (paper §4.4).
pub fn predictive_distribution(
    m: &Vec2,
    p: &Mat2,
    h: &Vec2,
    r: f64,
) -> Result<PredictiveDistribution> {
    PredictiveDistribution::from_state(m, p, h, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_delta_preserves_state_bit_for_bit() {
        let tol = Tolerance::default();
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let d = [[0.3, 0.08], [0.08, 0.2]];
        let spec = Spectral::new(&a, &tol).unwrap();
        let m = [-0.0_f64, 0.42];
        let p = [[0.7, 0.15], [0.15, 0.45]];
        let pred = predict_step(&m, &p, &spec, &a, &[0.1, 0.05], &d, &[0.2, -0.12], 0.0).unwrap();
        assert_eq!(pred.m_minus[0].to_bits(), m[0].to_bits());
        assert_eq!(pred.m_minus[1].to_bits(), m[1].to_bits());
        assert_eq!(pred.p_minus, p);
    }

    #[test]
    fn equilibrium_shifted_mean_matches_eq12_and_piecewise_composes() {
        let tol = Tolerance::default();
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let d = [[0.3, 0.08], [0.08, 0.2]];
        let mu = [0.1, 0.05];
        let u = [0.2, -0.12];
        let m0 = [0.4, -0.1];
        let p0 = [[0.7, 0.15], [0.15, 0.45]];
        let spec = Spectral::new(&a, &tol).unwrap();

        let pred = predict_step(&m0, &p0, &spec, &a, &mu, &d, &u, 0.5).unwrap();
        let eq_mean = predict_mean_equilibrium(&m0, &pred.transition, &a, &mu, &u);
        for (got, want) in pred.m_minus.iter().zip(eq_mean.iter()) {
            assert!((got - want).abs() < 1e-14);
        }

        let segs = [ForcingSegment::new(0.2, u), ForcingSegment::new(0.3, u)];
        let pw = predict_piecewise(&m0, &p0, &spec, &a, &mu, &d, &segs, &tol).unwrap();
        for (got, want) in pw.m.iter().zip(pred.m_minus.iter()) {
            assert!((got - want).abs() < 1e-14);
        }
        for (row_got, row_want) in pw.p.iter().zip(pred.p_minus.iter()) {
            for (got, want) in row_got.iter().zip(row_want.iter()) {
                assert!((got - want).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn theorem6_joseph_matches_standard_and_reduces_covariance() {
        let tol = Tolerance::default();
        let m = [0.399_578_964_8, -0.149_039_914_4];
        let p = [
            [0.406_363_333_7, 0.035_101_068_7],
            [0.035_101_068_7, 0.338_109_896_4],
        ];
        let h = [1.0, 0.4];
        let r = 0.2;
        let y = 0.3;

        let upd = observe_update(&m, &p, y, &h, r, &tol).unwrap();
        let (m_std, p_std) = assimilate_standard(&m, &p, &upd.innovation, &h);
        assert_eq!(upd.m_plus, m_std);
        for (row_j, row_s) in upd.p_plus.iter().zip(p_std.iter()) {
            for (j, s) in row_j.iter().zip(row_s.iter()) {
                assert!((j - s).abs() < 1e-15);
            }
        }

        // Loewner order P⁻ ⪰ P⁺.
        let prior = GaussianState::new(m, p, &tol).unwrap();
        let post = upd.posterior_state();
        assert!(prior.loewner_dominates(&post, &tol));
        assert!(post.mmse_trace() < prior.mmse_trace());

        // Special case h = 0 (§4.2): s = r > 0, k = 0, state unchanged.
        let zero_h = observe_update(&m, &p, y, &[0.0, 0.0], r, &tol).unwrap();
        assert_eq!(zero_h.innovation.s, r);
        assert_eq!(zero_h.innovation.k, [0.0, 0.0]);
        assert_eq!(zero_h.m_plus, m);
        assert_eq!(zero_h.p_plus, p);

        // Standalone Innovation::new rejects r <= 0 even when hᵀ P h > |r|.
        assert!(matches!(
            Innovation::new(&m, &p, y, &h, -0.1),
            Err(Error::InvalidVariance { r: -0.1 })
        ));
    }
}
