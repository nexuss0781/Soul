//! C2: the identified Riccati tempo (Thm 2.9), its offline optimality audit
//! (Thm 2.13), and log-space composition of adapted tempi (Thm 2.14).
//!
//! `update` only computes the closed form. Estimation and numerical minimisation
//! are explicit offline operations, never hidden work in the production update.
use super::types::MetaError;
use super::work;

thread_local! { static RESIDUAL_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(crate) fn reset_residual_visits() {
    RESIDUAL_VISITS.with(|visits| visits.set(0));
}
#[cfg(test)]
pub(crate) fn residual_visits() -> usize {
    RESIDUAL_VISITS.with(std::cell::Cell::get)
}

/// Maximum number of residual passes in a successful estimate. The finite
/// check, initial moments, 79 golden-section evaluations, and final moments
/// give 82 passes; early refusals perform fewer.
pub const MAX_ESTIMATE_RESIDUAL_PASSES: usize = 82;

/// The design point, its derived gain, and the logarithm of the applied modulus.
///
/// A default estimator has no applied epochs, zero process noise, unit observation
/// noise, and tempo zero. `update` changes the design point; `observe_tempo`
/// records an actually applied epoch. Neither operation implicitly does the other.
#[derive(Debug, Clone)]
pub struct TempoEstimator {
    q_hat: f64,
    r_hat: f64,
    lambda: f64,
    log_modulus: f64,
    n_epochs: u64,
    constant_tempo: Option<f64>,
}

impl Default for TempoEstimator {
    fn default() -> Self {
        Self {
            q_hat: 0.0,
            r_hat: 1.0,
            lambda: 0.0,
            log_modulus: 0.0,
            n_epochs: 0,
            constant_tempo: None,
        }
    }
}

impl TempoEstimator {
    /// Thm 2.9: `s/(s+r)` with `s=(q+sqrt(q*q+4*q*r))/2`, in O(1).
    ///
    /// Refuses negative/non-finite process noise and non-positive/non-finite
    /// observation noise. At zero process noise the limiting optimal gain is zero.
    /// If the literal discriminant overflows or underflows, the dimensionless
    /// square-root ratio evaluates the SAME closed form without either product.
    pub fn lambda_star(q: f64, r: f64) -> Result<f64, MetaError> {
        validate_design(q, r)?;
        if q == 0.0 {
            return Ok(0.0);
        }
        let s = 0.5 * (q + (q * q + 4.0 * q * r).sqrt());
        if s.is_finite() && s > 0.0 && (s + r).is_finite() {
            // Subnormal products have too little relative precision; use the
            // homogeneous form there as well as for overflow and zero products.
            let discriminant = q * q + 4.0 * q * r;
            if discriminant.is_normal() {
                return Ok(s / (s + r));
            }
        }
        let t = q.sqrt() / r.sqrt();
        Ok(if t > 1.0 {
            2.0 / (1.0 + 1.0_f64.hypot(2.0 / t))
        } else {
            2.0 * t / (t + t.hypot(2.0))
        })
    }

    /// Apply the identified tempo directly, without a slew limit or minimiser.
    /// A refusal leaves every field unchanged.
    pub fn update(&mut self, q_hat: f64, r_hat: f64) -> Result<f64, MetaError> {
        let lambda = Self::lambda_star(q_hat, r_hat)?;
        self.q_hat = q_hat;
        self.r_hat = r_hat;
        self.lambda = lambda;
        Ok(lambda)
    }

    /// Record an applied tempo using `ln_1p(-lambda)`, never a running product.
    ///
    /// Out-of-range and non-finite inputs return `BadTempo`. A non-finite proposed
    /// log modulus returns `NonFinite`, including the infinite log at `lambda=1`.
    /// All refusals are transactional: no epoch or partial log sum is committed.
    pub fn observe_tempo(&mut self, lambda: f64) -> Result<(), MetaError> {
        if !(0.0..=1.0).contains(&lambda) {
            return Err(MetaError::BadTempo);
        }
        let next = self.log_modulus + (-lambda).ln_1p();
        if !next.is_finite() {
            return Err(MetaError::NonFinite);
        }
        let n_epochs = self.n_epochs.checked_add(1).ok_or(MetaError::NonFinite)?;
        self.constant_tempo = if self.n_epochs == 0 {
            Some(lambda)
        } else {
            self.constant_tempo.filter(|&first| first == lambda)
        };
        self.log_modulus = next;
        self.n_epochs = n_epochs;
        Ok(())
    }

    /// The log-mean tempo of applied epochs; zero when no epoch was observed.
    /// `-expm1` evaluates `1-exp` without cancellation for very small tempi.
    pub fn effective_tempo(&self) -> f64 {
        // For a constant path the log mean is exactly its sole tempo. Retaining
        // that value avoids a log/exp round trip crossing the singleton range;
        // this is an algebraic identity, not clamping an out-of-range result.
        if let Some(lambda) = self.constant_tempo {
            return lambda;
        }
        if self.n_epochs == 0 {
            0.0
        } else {
            -(self.log_modulus / self.n_epochs as f64).exp_m1()
        }
    }

    /// The accumulated log modulus, without exponentiation or underflow.
    pub fn log_modulus(&self) -> f64 {
        self.log_modulus
    }

    /// The current design-point gain, independent of the applied-epoch log mean.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Offline G2.1 audit: numerically minimise the stationary error variance.
    /// This is not called by `update` or by `lambda_star`.
    pub fn lambda_via_argmin(q: f64, r: f64) -> Result<f64, MetaError> {
        validate_design(q, r)?;
        if q == 0.0 {
            return Ok(0.0);
        }
        let scale = q.max(r);
        let (q, r) = (q / scale, r / scale);
        minimise_unit(|k| ((1.0 - k).powi(2) * q + k * k * r) / (k * (2.0 - k)))
    }

    /// Estimate `(q_hat, r_hat)` by replaying candidate gains and minimising
    /// absolute lag-one residual autocorrelation; no direct AC-to-ratio inversion.
    ///
    /// # Replayable residual contract
    ///
    /// `resid[t]` is the unit-gain predictive residual `y_t-y_{t-1}`, NOT an
    /// innovation from an unknown or varying gain. These increments retain the
    /// observation path up to its irrelevant additive level. For each candidate K
    /// we recompute `e_t(K)=(1-K)e_{t-1}(K)+resid[t]`. Thus the search observes a
    /// FAMILY of residual streams, not the frozen stream forbidden by Prop 2.12.
    /// The initial prediction is the previous observation (`e_{-1}=0`).
    ///
    /// At the white gain, `S=Var(e)=r/(1-K)` and `q=r*K*K/(1-K)` by the Riccati
    /// equation, so `r_hat=S*(1-K)` and `q_hat=S*K*K`. The search precision is
    /// machine resolution, not an environmental tuning parameter. Cost is O(n)
    /// time and O(1) space for fixed machine precision.
    ///
    /// Fewer than 32 samples returns `InsufficientResiduals`; non-finite inputs or
    /// arithmetic return `NonFinite`; zero variance returns `BadDesignPoint`.
    pub fn estimate_from_residuals(resid: &[f64]) -> Result<(f64, f64), MetaError> {
        if resid.len() < 32 {
            return Err(MetaError::InsufficientResiduals);
        }
        for &value in resid {
            RESIDUAL_VISITS.with(|visits| visits.set(visits.get() + 1));
            work::record_tempo_visit();
            if !value.is_finite() {
                return Err(MetaError::NonFinite);
            }
        }
        innovation_moments(resid, 0.5)?;
        let k =
            minimise_unit(|k| innovation_moments(resid, k).map_or(f64::NAN, |(ac, _)| ac.abs()))?;
        let (_, s) = innovation_moments(resid, k)?;
        let (q, r) = (s * k * k, s * (1.0 - k));
        validate_design(q, r)?;
        Ok((q, r))
    }
}

fn validate_design(q: f64, r: f64) -> Result<(), MetaError> {
    if !q.is_finite() || q < 0.0 || !r.is_finite() || r <= 0.0 {
        Err(MetaError::BadDesignPoint)
    } else {
        Ok(())
    }
}

/// Golden-section minimisation to floating-point bracket resolution. The bound
/// is derived from the significand width and golden-ratio interval shrinkage.
fn minimise_unit(mut f: impl FnMut(f64) -> f64) -> Result<f64, MetaError> {
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let iterations = ((f64::MANTISSA_DIGITS as f64 * 2.0_f64.ln()) / -ratio.ln()).ceil() as usize;
    let (mut lo, mut hi) = (0.0, 1.0);
    let (mut a, mut b) = (1.0 - ratio, ratio);
    let (mut fa, mut fb) = (f(a), f(b));
    for _ in 0..iterations {
        if !fa.is_finite() || !fb.is_finite() {
            return Err(MetaError::NonFinite);
        }
        if fa <= fb {
            hi = b;
            b = a;
            fb = fa;
            a = hi - ratio * (hi - lo);
            fa = f(a);
        } else {
            lo = a;
            a = b;
            fa = fb;
            b = lo + ratio * (hi - lo);
            fb = f(b);
        }
    }
    if !fa.is_finite() || !fb.is_finite() {
        return Err(MetaError::NonFinite);
    }
    Ok(if fa <= fb { a } else { b })
}

/// Centred lag-one covariance and variance, accumulated with online means.
fn innovation_moments(resid: &[f64], k: f64) -> Result<(f64, f64), MetaError> {
    let (mut e, mut previous) = (0.0, 0.0);
    let (mut mean, mut m2) = (0.0, 0.0);
    let (mut mx, mut my, mut cov) = (0.0, 0.0, 0.0);
    for (i, &dy) in resid.iter().enumerate() {
        RESIDUAL_VISITS.with(|visits| visits.set(visits.get() + 1));
        work::record_tempo_visit();
        e = (1.0 - k) * e + dy;
        let delta = e - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (e - mean);
        if i > 0 {
            let dx = previous - mx;
            mx += dx / i as f64;
            my += (e - my) / i as f64;
            cov += dx * (e - my);
        }
        previous = e;
    }
    if !m2.is_finite() || !cov.is_finite() {
        return Err(MetaError::NonFinite);
    }
    if m2 <= 0.0 {
        return Err(MetaError::BadDesignPoint);
    }
    Ok((cov / m2, m2 / resid.len() as f64))
}
