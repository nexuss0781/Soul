//! C4: the anytime-valid e-process alarm (Definition 6.1 and Theorem 6.2).
//!
//! The statistic is stored only as `log_e`. Each residual contributes
//! `lambda * (residual - c) - lambda^2 * s2 / 2`, so an observation is O(1),
//! the Ville threshold is compared without exponentiating, and overflow of the
//! e-value itself cannot be mistaken for evidence. The input is the residual
//! stream; prediction-error indicators are not an admissible substitute
//! (Proposition 6.6).

use super::types::MetaError;

/// A log-space e-process for testing the null mean bound `mu <= c`.
///
/// For `t` observations,
/// `log E_t = lambda * sum_s(residual_s - c) - lambda^2 * s2 * t / 2`.
/// The caller supplies a positive variance proxy `s2` and nonnegative `lambda`;
/// under the stated null, Ville's inequality bounds the probability of crossing
/// `1 / alpha` by `alpha` at every horizon without alpha spending.
#[derive(Clone, Debug)]
pub struct EProcess {
    log_e: f64,
    alpha: f64,
    lambda: f64,
    c: f64,
    s2: f64,
}

impl EProcess {
    /// Construct an e-process for the null `E[residual] <= c`.
    ///
    /// `alpha` must be in `(0, 1)`, `s2` must be finite and strictly positive,
    /// and `lambda` must be nonnegative. A non-finite baseline or positive
    /// infinite `lambda` is refused as `NonFinite`, because it cannot produce a
    /// finite statistic. No parameter is silently corrected.
    pub fn new(alpha: f64, lambda: f64, c: f64, s2: f64) -> Result<Self, MetaError> {
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(MetaError::BadAlpha);
        }
        if !s2.is_finite() || s2 <= 0.0 {
            return Err(MetaError::BadVariance);
        }
        if lambda.is_nan() || lambda < 0.0 {
            return Err(MetaError::BadTempo);
        }
        if !lambda.is_finite() || !c.is_finite() {
            return Err(MetaError::NonFinite);
        }
        Ok(Self {
            log_e: 0.0,
            alpha,
            lambda,
            c,
            s2,
        })
    }

    /// Incorporate one residual in O(1), committing only a finite next statistic.
    ///
    /// A refusal leaves the accumulated evidence unchanged; this process has no
    /// reset operation. Only the residual stream is accepted by this interface.
    pub fn observe(&mut self, residual: f64) -> Result<(), MetaError> {
        if !residual.is_finite() {
            return Err(MetaError::NonFinite);
        }

        let centered = residual - self.c;
        let linear = self.lambda * centered;
        let variance_penalty = 0.5 * self.lambda * self.lambda * self.s2;
        let increment = linear - variance_penalty;
        let next_log_e = self.log_e + increment;
        if !centered.is_finite()
            || !linear.is_finite()
            || !variance_penalty.is_finite()
            || !increment.is_finite()
            || !next_log_e.is_finite()
        {
            return Err(MetaError::NonFinite);
        }

        self.log_e = next_log_e;
        Ok(())
    }

    /// Return `log E_t`, the accumulated e-process statistic.
    pub fn log_statistic(&self) -> f64 {
        self.log_e
    }

    /// Whether the current statistic has reached Ville's threshold `1 / alpha`.
    pub fn alarmed(&self) -> bool {
        self.log_e >= -self.alpha.ln()
    }

    /// The current reciprocal e-value, clipped to the unit interval.
    ///
    /// This reports `min(1, 1 / E_t)` using `log E_t`; it never constructs `E_t`.
    /// At the alarm boundary it equals `alpha`, up to floating-point rounding.
    pub fn consumed_level(&self) -> f64 {
        if self.log_e <= 0.0 {
            1.0
        } else {
            (-self.log_e).exp()
        }
    }
}
