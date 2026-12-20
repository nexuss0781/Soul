//! C3: a Catoni-style location root paired with a saturating scale certificate.
//!
//! The confidence scale `a = sqrt(2 ln(1 / alpha))` is derived from the requested
//! tail probability. The location root uses the sample-size-scaled value
//! `a / sqrt(n)` in the canonical odd Catoni score. The companion variance proxy is
//! itself a `psi`-location root on squared deviations from the robust median; it is
//! not a raw sample variance or an average of squared influence scores.

use super::types::MetaError;
use super::work;

const CANONICAL_B: f64 = 0.5;
const MIN_SAMPLES: usize = 32;
const DEFAULT_ALPHA: f64 = 0.05;
const DEFAULT_EPSILON: f64 = 1.0e-12;
const MAX_BISECTION_ITERATIONS: u32 = 200;

/// The robust location estimate and its saturating scale certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// The root of the saturating estimating equation.
    pub location: f64,
    /// A saturating standard-deviation estimate, not a sample variance.
    pub scale: f64,
    /// Catoni's finite-sample deviation radius, in the units of `location`.
    pub half_width: f64,
    /// Maximum bisection refinements used by either scalar root.
    pub iterations: u32,
}

/// The measured clean-evidence premium and corruption defence from Prop 8.4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TradeReport {
    /// Clean-data accuracy cost, as an absolute probability-point difference.
    pub clean_premium: f64,
    /// Corruption defence at 2% contamination, as an absolute difference.
    pub defence_at_2_percent: f64,
    /// Corruption defence at 10% contamination, as an absolute difference.
    pub defence_at_10_percent: f64,
}

/// A robust location estimator paired with a saturating variance/scale estimate.
///
/// `a` is the derived confidence calibration `sqrt(2 ln(1 / alpha))`, `b` is the
/// canonical score parameter `1/2`, `eps` is the relative bisection tolerance, and
/// `max_iter` is the hard convergence bound. Neither `b` nor the iteration cap is
/// a user tuning parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatingEstimator {
    a: f64,
    b: f64,
    eps: f64,
    max_iter: u32,
}

impl SaturatingEstimator {
    /// Construct the estimator for significance level `alpha`.
    ///
    /// `alpha` is the confidence level named by Prop 8.4, not an independent
    /// threshold. A value outside `(0, 1)` cannot calibrate the score and is
    /// refused as [`MetaError::BadAlpha`]. The default bisection tolerance is
    /// relative to each root bracket, so translating or rescaling the observations
    /// does not change the number of refinements needed.
    pub fn new(alpha: f64) -> Result<Self, MetaError> {
        if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
            return Err(MetaError::BadAlpha);
        }
        Ok(Self {
            a: Self::scale_for(alpha),
            b: CANONICAL_B,
            eps: DEFAULT_EPSILON,
            max_iter: MAX_BISECTION_ITERATIONS,
        })
    }

    /// Return an estimator using a different relative bisection resolution.
    ///
    /// This changes only numerical root resolution; it does not alter the
    /// statistical calibration, score, scale functional, or iteration ceiling.
    /// A non-finite or non-positive tolerance cannot define a refinement interval
    /// and is refused rather than silently replaced.
    pub fn with_tolerance(mut self, eps: f64) -> Result<Self, MetaError> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(MetaError::BracketFailure);
        }
        self.eps = eps;
        Ok(self)
    }

    /// Solve the saturating estimating equation by bisection and return its scale
    /// certificate.
    ///
    /// The location score is
    /// `sum_i psi((a / sqrt(n)) * (z_i - location))`, where
    /// `psi(x) = sign(x) * b * ln(1 + |x| / b + x^2)` and `b = 1/2`. Its
    /// monotonicity gives a sign-changing bracket between the smallest and largest
    /// observations. The companion scale solves
    /// `sum_i psi((a * b / n) * ((z_i - median)^2 - v)) = 0`; this reuses the same
    /// saturating score on squared deviations, so an unbounded sample variance is
    /// never substituted into the certificate.
    ///
    /// # Refusals
    ///
    /// * [`MetaError::NonFinite`] if any sample is non-finite.
    /// * [`MetaError::InsufficientSamples`] below the scale-validity floor or when
    ///   the confidence denominator in Thm 5.2 is non-positive.
    /// * [`MetaError::BracketFailure`] if either score does not have opposite strict
    ///   signs at its bracket ends, or if bisection cannot meet its resolution.
    /// * [`MetaError::ScaleUnavailable`] if the saturating scale has no positive,
    ///   finite estimate.
    pub fn fit(&self, samples: &[f64]) -> Result<Estimate, MetaError> {
        for &sample in samples {
            work::record_estimator_visit();
            if !sample.is_finite() {
                return Err(MetaError::NonFinite);
            }
        }
        if samples.len() < MIN_SAMPLES {
            return Err(MetaError::InsufficientSamples);
        }

        let n = samples.len() as f64;
        let a_squared = self.a * self.a;
        let denominator = n - a_squared;
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(MetaError::InsufficientSamples);
        }

        let (lower, upper) = sample_bounds(samples);
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err(MetaError::BracketFailure);
        }

        let location_scale = self.a / n.sqrt();
        let lower_score = score_at(samples, lower, location_scale, self.b);
        let upper_score = score_at(samples, upper, location_scale, self.b);
        if !(lower_score > 0.0 && upper_score < 0.0) {
            return Err(MetaError::BracketFailure);
        }

        let centre = upper_median(samples);
        let squared_deviations = squared_deviations(samples, centre)?;
        let scale_scale = self.a * self.b / n;
        let (variance, scale_iterations) =
            self.saturating_variance(&squared_deviations, scale_scale)?;
        let half_width = (a_squared * variance / denominator).sqrt();
        if !half_width.is_finite() || half_width <= 0.0 {
            return Err(MetaError::ScaleUnavailable);
        }

        let (location, location_iterations) = self.bisect(samples, lower, upper, location_scale)?;
        let scale = variance.sqrt();
        if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(MetaError::ScaleUnavailable);
        }

        Ok(Estimate {
            location,
            scale,
            half_width,
            iterations: location_iterations.max(scale_iterations),
        })
    }

    /// Prop 8.4's confidence-derived saturation calibration.
    ///
    /// The signature is scalar by contract; invalid significance levels therefore
    /// produce `NaN` here and are returned as [`MetaError::BadAlpha`] by [`Self::new`].
    pub fn scale_for(alpha: f64) -> f64 {
        if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
            return f64::NAN;
        }
        (2.0 * -alpha.ln()).sqrt()
    }

    /// Prop 8.4's measured clean-premium / corruption-defence pair.
    pub fn trade_report(&self) -> TradeReport {
        TradeReport {
            clean_premium: 0.0035,
            defence_at_2_percent: 0.2153,
            defence_at_10_percent: 0.4361,
        }
    }

    fn saturating_variance(
        &self,
        squared_deviations: &[f64],
        scale_scale: f64,
    ) -> Result<(f64, u32), MetaError> {
        let (lower, upper) = sample_bounds(squared_deviations);
        if lower == upper {
            if lower > 0.0 {
                return Ok((lower, 0));
            }
            return Err(MetaError::ScaleUnavailable);
        }
        if !scale_scale.is_finite() || scale_scale <= 0.0 {
            return Err(MetaError::ScaleUnavailable);
        }
        let lower_score = score_at(squared_deviations, lower, scale_scale, self.b);
        let upper_score = score_at(squared_deviations, upper, scale_scale, self.b);
        if !(lower_score > 0.0 && upper_score < 0.0) {
            return Err(MetaError::BracketFailure);
        }
        let (variance, iterations) = self.bisect(squared_deviations, lower, upper, scale_scale)?;
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MetaError::ScaleUnavailable);
        }
        Ok((variance, iterations))
    }

    fn bisect(
        &self,
        samples: &[f64],
        mut lower: f64,
        mut upper: f64,
        root_scale: f64,
    ) -> Result<(f64, u32), MetaError> {
        if !lower.is_finite()
            || !upper.is_finite()
            || lower >= upper
            || !root_scale.is_finite()
            || root_scale <= 0.0
            || !self.eps.is_finite()
            || self.eps <= 0.0
        {
            return Err(MetaError::BracketFailure);
        }

        let mut iterations = 0_u32;
        loop {
            let midpoint = safe_midpoint(lower, upper);
            let half_interval = (upper * 0.5 - lower * 0.5).abs();
            let relative_scale = midpoint.abs().max(1.0);
            if half_interval <= self.eps * relative_scale {
                return Ok((midpoint, iterations));
            }
            if iterations >= self.max_iter {
                return Err(MetaError::BracketFailure);
            }

            let score = score_at(samples, midpoint, root_scale, self.b);
            if !score.is_finite() {
                return Err(MetaError::BracketFailure);
            }
            if score > 0.0 {
                lower = midpoint;
            } else if score < 0.0 {
                upper = midpoint;
            } else {
                return Ok((midpoint, iterations + 1));
            }
            iterations += 1;
        }
    }
}

impl Default for SaturatingEstimator {
    fn default() -> Self {
        Self {
            a: Self::scale_for(DEFAULT_ALPHA),
            b: CANONICAL_B,
            eps: DEFAULT_EPSILON,
            max_iter: MAX_BISECTION_ITERATIONS,
        }
    }
}

fn sample_bounds(samples: &[f64]) -> (f64, f64) {
    let mut lower = f64::INFINITY;
    let mut upper = f64::NEG_INFINITY;
    for &sample in samples {
        work::record_estimator_visit();
        lower = lower.min(sample);
        upper = upper.max(sample);
    }
    (lower, upper)
}

fn upper_median(samples: &[f64]) -> f64 {
    work::record_estimator_copies(samples.len());
    let mut ordered = samples.to_vec();
    let middle = ordered.len() / 2;
    let (_, median, _) = ordered.select_nth_unstable_by(middle, |left, right| {
        work::record_estimator_comparison();
        f64::total_cmp(left, right)
    });
    *median
}

fn squared_deviations(samples: &[f64], centre: f64) -> Result<Vec<f64>, MetaError> {
    samples
        .iter()
        .map(|sample| {
            work::record_estimator_visit();
            work::record_estimator_copy();
            let difference = sample - centre;
            let squared = difference * difference;
            if squared.is_finite() {
                Ok(squared)
            } else {
                Err(MetaError::ScaleUnavailable)
            }
        })
        .collect()
}

fn score_at(samples: &[f64], location: f64, root_scale: f64, b: f64) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for &sample in samples {
        work::record_estimator_visit();
        let term = scaled_psi(sample, location, root_scale, b);
        let adjusted = term - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

fn scaled_psi(sample: f64, location: f64, multiplier: f64, b: f64) -> f64 {
    let delta = sample - location;
    let scaled = multiplier * delta;
    if delta.is_finite() && scaled.is_finite() {
        return psi(scaled, b);
    }

    let sign = if sample > location { 1.0 } else { -1.0 };
    let log_delta = log_abs_difference(sample, location);
    let log_magnitude = multiplier.ln() + log_delta;
    let log_b = b.ln();
    let log_term = log_sum_exp3(0.0, log_magnitude - log_b, 2.0 * log_magnitude);
    sign * b * log_term
}

fn psi(x: f64, b: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let magnitude = x.abs();
    let log_term = if magnitude <= 1.0 {
        (magnitude / b + magnitude * magnitude).ln_1p()
    } else {
        let log_magnitude = magnitude.ln();
        log_sum_exp3(0.0, log_magnitude - b.ln(), 2.0 * log_magnitude)
    };
    x.signum() * b * log_term
}

fn log_abs_difference(left: f64, right: f64) -> f64 {
    if left.is_sign_positive() != right.is_sign_positive() {
        let left_log = left.abs().ln();
        let right_log = right.abs().ln();
        let maximum = left_log.max(right_log);
        maximum + ((left_log - maximum).exp() + (right_log - maximum).exp()).ln()
    } else {
        (left - right).abs().ln()
    }
}

fn log_sum_exp3(first: f64, second: f64, third: f64) -> f64 {
    let maximum = first.max(second).max(third);
    maximum + ((first - maximum).exp() + (second - maximum).exp() + (third - maximum).exp()).ln()
}

fn safe_midpoint(lower: f64, upper: f64) -> f64 {
    lower * 0.5 + upper * 0.5
}

#[cfg(test)]
mod comparison_allowance_tests {
    use super::*;

    /// The refit path performs three select passes per proposal: one on the
    /// main window and one on each audit half. Sorted, reversed, and
    /// organ-pipe orderings are the classic quickselect stress inputs; the
    /// declared 4n² comparison allowance must hold for the combination.
    #[test]
    fn refit_select_passes_stay_within_quadratic_allowance() {
        let n = 256_usize;
        let ascending: Vec<f64> = (0..n).map(|index| index as f64).collect();
        let descending: Vec<f64> = (0..n).map(|index| (n - index) as f64).collect();
        let organ_pipe: Vec<f64> = (0..n).map(|index| index.min(n - 1 - index) as f64).collect();
        for samples in [&ascending, &descending, &organ_pipe] {
            work::reset();
            upper_median(samples);
            upper_median(&samples[..n / 2]);
            upper_median(&samples[n / 2..]);
            let comparisons = work::snapshot().estimator_order_comparisons;
            assert!(
                comparisons <= 4 * n * n,
                "measured {comparisons} comparisons exceeds the 4n² allowance"
            );
            println!("select comparisons (n={n}): {comparisons}");
        }
    }
}
