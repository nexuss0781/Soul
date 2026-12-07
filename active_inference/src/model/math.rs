//! Log-space numerical primitives for variational active inference (`paper.md` §2).
//!
//! All normalization, log-partition, softmax, and entropy evaluations are designed
//! to avoid catastrophic overflow, underflow, `-0.0` artifacts, and silent `NaN`
//! propagation across the full IEEE-754 `f64` exponent range.

use super::error::{ModelError, ModelResult};
use super::types::Prob;

/// Default tolerance when validating user-supplied categorical simplexes.
///
/// Validated distributions are immediately re-normalized to machine precision
/// ($\approx 10^{-16}$) upon construction.
pub const DEFAULT_SIMPLEX_TOLERANCE: Prob = 1e-7;

/// Machine-precision tolerance used for internal invariant assertions.
pub const STRICT_SIMPLEX_TOLERANCE: Prob = 1e-12;

/// Band within which an IEEE-754 simplex is already machine-normalized (`4 * f64::EPSILON`),
/// avoiding 1-ULP oscillation under repeated serialization / re-validation.
pub const IDEMPOTENT_SIMPLEX_BAND: Prob = 4.0 * Prob::EPSILON;

/// Validates that `values` is non-empty and every element is a finite IEEE-754 float.
pub fn validate_finite_slice(context: &'static str, values: &[Prob]) -> ModelResult<()> {
    if values.is_empty() {
        return Err(ModelError::ZeroDimension { context });
    }
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(ModelError::NonFiniteValue {
                context,
                index,
                value,
            });
        }
    }
    Ok(())
}

/// Neumaier compensated summation of non-empty slice for minimal rounding drift.
#[inline]
pub(crate) fn compensated_sum(values: &[Prob]) -> Prob {
    let mut sum = 0.0;
    let mut c = 0.0;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

/// Evaluates $\ln \sum_i \exp(x_i) = m + \ln \sum_i \exp(x_i - m)$ stably (`paper.md` §2).
///
/// Rejects empty slices and any `NaN` or `±Infinity` logit via [`ModelError`].
pub fn logsumexp(context: &'static str, logits: &[Prob]) -> ModelResult<Prob> {
    validate_finite_slice(context, logits)?;
    let max_logit = logits.iter().copied().fold(Prob::NEG_INFINITY, Prob::max);
    let mut sum_exp = 0.0;
    let mut comp = 0.0;
    for &x in logits {
        // When x - max_logit is below -746, exp() cleanly underflows to 0.0 without NaN/Inf.
        let term = (x - max_logit).exp();
        let t = sum_exp + term;
        if sum_exp.abs() >= term.abs() {
            comp += (sum_exp - t) + term;
        } else {
            comp += (term - t) + sum_exp;
        }
        sum_exp = t;
    }
    let total = sum_exp + comp;
    Ok(max_logit + total.ln())
}

/// Evaluates normalized log-probabilities $\ln p_i = x_i - \ln \sum_j \exp(x_j) \le 0$.
///
/// Unlike `softmax(logits)[i].ln()`, this never underflows to $-\infty$ for finite
/// logits, even when logit differences exceed $10^5$.
pub fn log_softmax(context: &'static str, logits: &[Prob]) -> ModelResult<Vec<Prob>> {
    let lse = logsumexp(context, logits)?;
    let mut out = Vec::with_capacity(logits.len());
    for &x in logits {
        let lp = x - lse;
        // Guard against +0.0 or tiny positive 1-ULP rounding when logits has length 1.
        out.push(if lp >= 0.0 { 0.0 } else { lp });
    }
    Ok(out)
}

/// Evaluates the Gibbs / Boltzmann categorical distribution $\mathrm{softmax}(x)_i$.
///
/// Guaranteed to produce finite probabilities in $[0, 1]$ summing to `1.0` within
/// machine precision.
pub fn softmax(context: &'static str, logits: &[Prob]) -> ModelResult<Vec<Prob>> {
    let log_p = log_softmax(context, logits)?;
    let mut probs: Vec<Prob> = log_p.into_iter().map(Prob::exp).collect();
    let total = compensated_sum(&probs);
    if total <= 0.0 || !total.is_finite() {
        return Err(ModelError::ZeroMass { context });
    }
    for p in &mut probs {
        *p /= total;
    }
    Ok(probs)
}

/// Validates that `masses` forms a valid probability simplex within `tolerance`
/// and normalizes in place to machine precision.
pub fn validate_and_normalize_simplex(
    context: &'static str,
    masses: &mut [Prob],
    tolerance: Prob,
) -> ModelResult<()> {
    if masses.is_empty() {
        return Err(ModelError::ZeroDimension { context });
    }
    for (index, &value) in masses.iter().enumerate() {
        if !value.is_finite() {
            return Err(ModelError::NonFiniteValue {
                context,
                index,
                value,
            });
        }
        if value < 0.0 {
            return Err(ModelError::NegativeProbability {
                context,
                index,
                value,
            });
        }
    }
    let sum = compensated_sum(masses);
    if !sum.is_finite() || (sum - 1.0).abs() > tolerance {
        return Err(ModelError::SimplexViolation {
            context,
            sum,
            tolerance,
        });
    }
    if (sum - 1.0).abs() > IDEMPOTENT_SIMPLEX_BAND {
        for m in masses.iter_mut() {
            *m /= sum;
        }
    }
    Ok(())
}

/// Normalizes non-negative finite weights in place and returns the partition function $Z = \sum_i w_i$.
pub fn normalize_weights_in_place(
    context: &'static str,
    weights: &mut [Prob],
) -> ModelResult<Prob> {
    if weights.is_empty() {
        return Err(ModelError::ZeroDimension { context });
    }
    for (index, &value) in weights.iter().enumerate() {
        if !value.is_finite() {
            return Err(ModelError::NonFiniteValue {
                context,
                index,
                value,
            });
        }
        if value < 0.0 {
            return Err(ModelError::NegativeProbability {
                context,
                index,
                value,
            });
        }
    }
    let sum = compensated_sum(weights);
    if sum <= 0.0 || !sum.is_finite() {
        return Err(ModelError::ZeroMass { context });
    }
    for w in weights.iter_mut() {
        *w /= sum;
    }
    Ok(sum)
}

/// Evaluates Shannon entropy $H(p) = -\sum_{p_i > 0} p_i \ln p_i \ge 0$ (`0 ln 0 := 0`).
#[inline]
pub fn shannon_entropy_masses(masses: &[Prob]) -> Prob {
    let mut acc = 0.0;
    let mut comp = 0.0;
    for &p in masses {
        if p > 0.0 {
            let term = -p * p.ln();
            let t = acc + term;
            if acc.abs() >= term.abs() {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
            acc = t;
        }
    }
    let h = acc + comp;
    if h <= 0.0 { 0.0 } else { h }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logsumexp_handles_extreme_exponents_without_overflow_or_underflow() {
        let hi = [1e300, 1e300];
        let lse_hi = logsumexp("test", &hi).unwrap();
        assert!((lse_hi - (1e300 + 2.0_f64.ln())).abs() < 1e-12);

        let lo = [-1e300, -1e300];
        let lse_lo = logsumexp("test", &lo).unwrap();
        assert!((lse_lo - (-1e300 + 2.0_f64.ln())).abs() < 1e-12);

        let wide = [-10_000.0, 10_000.0];
        let lp = log_softmax("test", &wide).unwrap();
        assert_eq!(lp[1], 0.0);
        assert!((lp[0] - (-20_000.0)).abs() < 1e-12);
    }

    #[test]
    fn softmax_sums_to_one_and_preserves_uniform_symmetry() {
        let s = softmax("test", &[1000.0, 1000.0, 1000.0, 1000.0]).unwrap();
        let sum: f64 = s.iter().sum();
        assert!((sum - 1.0).abs() < STRICT_SIMPLEX_TOLERANCE);
        for &p in &s {
            assert!((p - 0.25).abs() < 1e-15);
        }
    }

    #[test]
    fn rejects_nan_inf_empty_and_negative_inputs() {
        assert_eq!(
            logsumexp("L", &[]),
            Err(ModelError::ZeroDimension { context: "L" })
        );
        assert_eq!(
            logsumexp("L", &[0.0, f64::NAN]),
            Err(ModelError::NonFiniteValue {
                context: "L",
                index: 1,
                value: f64::NAN,
            })
        );
        assert_eq!(
            logsumexp("L", &[f64::INFINITY]),
            Err(ModelError::NonFiniteValue {
                context: "L",
                index: 0,
                value: f64::INFINITY,
            })
        );
        let mut bad = [0.5, -0.1, 0.6];
        assert_eq!(
            validate_and_normalize_simplex("S", &mut bad, DEFAULT_SIMPLEX_TOLERANCE),
            Err(ModelError::NegativeProbability {
                context: "S",
                index: 1,
                value: -0.1,
            })
        );
    }

    #[test]
    fn point_mass_entropy_is_positive_zero() {
        let h = shannon_entropy_masses(&[1.0, 0.0, 0.0]);
        assert_eq!(h, 0.0);
        assert!(!h.is_sign_negative());
    }
}
