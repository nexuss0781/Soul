//! C9: the closed-form effort controller (Def 6.4, Thm 6.5, Rem 6.7).
//!
//! The controller may be built from the C6 calibrator that produced the
//! reported confidence. It reports whether `τ` was fitted or remained at its
//! declared default; the controller never fits `τ` itself.
//!
//! For a reported confidence `p ∈ [0, 1]`, the explicitly documented coupling
//! uses the break-even sample count `n₀ = b/(a*c)` and
//!
//! ```text
//! n_effective = n₀ * (n / n₀)^(1 / (1 + p))
//! ```
//!
//! This is a geometric interpolation between the supplied count and the
//! break-even count. It continuously attenuates the log-distance from break-even
//! by `1/(1+p)`, needs no cutoff, and preserves its sign. Thus
//! `a*c*n <= b`, `u* <= 0`, and `stop == true` remain equivalent. At `p = 0`,
//! `n_effective = n`, recovering Thm 6.5 exactly. The interpolation is computed
//! in log coordinates to avoid overflowing the intermediate ratio.

use super::{calibrator::Calibrator, types::MetaError};

/// The evidence budget and objective value selected by [`EffortController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffortDecision {
    /// The closed-form evidence budget, in nats.
    pub u: f64,
    /// The objective `a*exp(-c*u) + b*u/n_effective` evaluated directly at `u`.
    pub cost: f64,
    /// Whether `a*c*n <= b`; this is derived from the closed-form sign, never
    /// from a confidence cutoff.
    pub stop: bool,
    /// Whether C6 fitted `τ` rather than leaving its declared default of `1`.
    pub confidence_calibrated: bool,
}

/// The three effort constants and the C6 calibration provenance.
///
/// The provenance flag is metadata, not an optimisation constant. A controller
/// made with [`Self::with_calibrator`] snapshots C6's `is_default()` state; make
/// a fresh controller after a C6 refit, then pass C8's corresponding reported
/// confidence to [`Self::decide`].
pub struct EffortController {
    a: f64,
    b: f64,
    c: f64,
    confidence_calibrated: bool,
}

impl EffortController {
    /// Construct a controller with default-`τ` provenance.
    ///
    /// Returns [`MetaError::BadConstants`] if `a`, `b`, or `c` is non-positive
    /// or non-finite. When C6 has fitted `τ`, use [`Self::with_calibrator`] so
    /// each decision reports that calibrated state accurately.
    pub fn new(a: f64, b: f64, c: f64) -> Result<Self, MetaError> {
        if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 || !c.is_finite() || c <= 0.0 {
            return Err(MetaError::BadConstants);
        }
        Ok(Self {
            a,
            b,
            c,
            confidence_calibrated: false,
        })
    }

    /// Construct a controller and derive its provenance flag from the C6
    /// calibrator that produced the reported confidence.
    ///
    /// This adds no control parameter: `confidence_calibrated` is copied from
    /// [`Calibrator::is_default`], and it does not alter the effort calculation.
    /// The effort constants are validated exactly as in [`Self::new`].
    pub fn with_calibrator(
        a: f64,
        b: f64,
        c: f64,
        calibrator: &Calibrator,
    ) -> Result<Self, MetaError> {
        let mut controller = Self::new(a, b, c)?;
        controller.confidence_calibrated = !calibrator.is_default();
        Ok(controller)
    }

    /// Decide the evidence budget with the closed form, without iteration or a
    /// stopping threshold.
    ///
    /// `reported_confidence` is C8's probability in `[0, 1]`. Its only control
    /// coupling is the documented `n_effective` interpolation in this module's
    /// documentation. The decision is
    /// `u* = ln(a*c*n_effective/b)/c`, and `cost` is evaluated directly from
    /// Def 6.4 at that optimum. The stop bit follows the unchanged sign of
    /// `ln(a*c*n/b)`.
    ///
    /// Returns [`MetaError::NoSamples`] when `n` is not positive and finite, and
    /// [`MetaError::BadConfidence`] when the reported confidence is not finite
    /// or is outside `[0, 1]`.
    pub fn decide(&self, n: f64, reported_confidence: f64) -> Result<EffortDecision, MetaError> {
        if !n.is_finite() || n <= 0.0 {
            return Err(MetaError::NoSamples);
        }
        if !reported_confidence.is_finite() || !(0.0..=1.0).contains(&reported_confidence) {
            return Err(MetaError::BadConfidence);
        }

        let log_a = self.a.ln();
        let log_b = self.b.ln();
        let log_c = self.c.ln();
        let log_n = n.ln();
        let log_ratio = log_a + log_c + log_n - log_b;
        let log_ratio_effective = log_ratio / (1.0 + reported_confidence);
        let u = log_ratio_effective / self.c;

        // `ln(n₀) + ln(a*c*n/b)/(1+p)` is the log of
        // n₀ * (n/n₀)^(1/(1+p)); p=0 is kept exact as the supplied n.
        let log_n_effective = log_b - log_a - log_c + log_ratio_effective;
        let n_effective = if reported_confidence == 0.0 {
            n
        } else {
            log_n_effective.exp()
        };

        let cost = self.a * (-self.c * u).exp() + self.b * u / n_effective;
        let stop = log_ratio <= 0.0;

        Ok(EffortDecision {
            u,
            cost,
            stop,
            confidence_calibrated: self.confidence_calibrated,
        })
    }

    /// The marginal value `a*c*exp(-c*u)`, strictly decreasing for `c > 0`
    /// and tending to zero as evidence budget `u` grows.
    pub fn marginal_value(&self, u: f64) -> f64 {
        self.a * self.c * (-self.c * u).exp()
    }
}
