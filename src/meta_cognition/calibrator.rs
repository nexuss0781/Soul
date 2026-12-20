//! C6: the calibration temperature `τ` that turns a raw margin into a stated
//! confidence.
//!
//! `Papers.md` Thm 7.9 identifies `τ` as the unique minimiser of the convex
//! negative log-likelihood `ℒ_n(τ) = Σ[z_t log σ(τD_t) + (1−z_t) log(1−σ(τD_t))]`.
//! `Thm 7.12` gives the drift-free closed form `τ* = (2−λ)/λ`, and `Cor 7.14`
//! shows drift can only lower it, so the closed form is a computable ceiling.
//! The engine therefore fits `τ` by bisection on the derivative and admits the
//! refit only if it does not exceed the ceiling.

use super::types::MetaError;
use super::work;

/// Absolute bisection resolution. The root is located to this width; the
/// iteration count grows as `log(τ_hi / ε)`, which is what makes the count a
/// logarithmic function of the requested resolution rather than a wall-clock
/// measurement. `Engineering.md` §2.7 asks for the count to be reported. The
/// width is far below the precision at which `τ` affects calibration.
const FIT_ABS_TOL: f64 = 1e-6;

/// Hard convergence bound. At the absolute resolution above, the loop stops
/// far earlier for any bracket of realistic width; the cap is a refusal
/// boundary, not a tuning knob.
const MAX_BISECTION_ITERATIONS: u32 = 200;

/// Upper bracket cap for the derivative search. The logistic derivative is
/// monotone and, when both classes are present, becomes positive as `τ → ∞`;
/// doubling from `1.0` reaches that sign change for any realistic margin scale.
/// The cap only prevents an unbounded loop on a degenerate all-one-class
/// buffer (which the explicit class check below refuses first).
const BRACKET_CAP: f64 = 1e300;

/// Stable logistic sigmoid, evaluated without overflow.
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// The calibration temperature and its buffer.
///
/// `tau_hat` is the fitted temperature; `ceiling` is the drift-free closed form
/// `(2−λ)/λ` computed once at construction; `buffer` holds the `(label, margin)`
/// pairs used by the most recent successful fit; `is_default` records that no
/// teacher labels have been observed, in which case `τ` is held at `1` rather
/// than presented as fitted.
#[derive(Clone, Debug)]
pub struct Calibrator {
    tau_hat: f64,
    ceiling: f64,
    buffer: std::sync::Arc<[(bool, f64)]>,
    is_default: bool,
    /// Bisection refinements used by the most recent successful fit.
    iterations: u32,
}

impl Calibrator {
    /// Construct a calibrator for tempo `λ`.
    ///
    /// The returned calibrator is in the no-teacher state: `τ = 1`,
    /// `is_default() = true`, and an empty buffer. `λ` must be finite and in
    /// `(0, 1]`; outside that interval the closed form is undefined or the
    /// contraction is not a tempo, so `BadTempo` is returned before any state
    /// is stored.
    pub fn new(lambda: f64) -> Result<Self, MetaError> {
        let ceiling = Self::ceiling(lambda)?;
        Ok(Self {
            tau_hat: 1.0,
            ceiling,
            buffer: std::sync::Arc::from([]),
            is_default: true,
            iterations: 0,
        })
    }

    /// The drift-free ceiling `τ* = (2−λ)/λ`.
    ///
    /// The derivation is algebraic: the margin is a stationary AR(1) with signal
    /// mean `±g²/2` and variance `λg²/(2−λ)`, so the true log-odds multiplier is
    /// `2·E[d]/Var[d] = (2−λ)/λ`; the contrast `g²` cancels. `λ` must be finite
    /// and in `(0, 1]`. A value that overflows the closed form is also refused
    /// rather than allowed to become an infinite ceiling.
    pub fn ceiling(lambda: f64) -> Result<f64, MetaError> {
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
            return Err(MetaError::BadTempo);
        }
        let ceiling = (2.0 - lambda) / lambda;
        if !ceiling.is_finite() || ceiling <= 0.0 {
            return Err(MetaError::BadTempo);
        }
        Ok(ceiling)
    }

    /// Fit `τ` by bisection on the convex derivative
    /// `dℒ/dτ = Σ D_t(σ(τD_t) − z_t)`.
    ///
    /// The derivative is monotone in `τ` (Thm 7.9), so a sign-changing bracket
    /// is sufficient and bisection is unconditionally correct. Newton's method
    /// is not used: it can overshoot into `τ < 0`, where `σ(τD)` is meaningless
    /// for `D > 0`.
    ///
    /// # Refusals
    ///
    /// * [`MetaError::NoLabels`] for an empty or misaligned buffer.
    /// * [`MetaError::BelowZero`] for a negative margin (the margin is a
    ///   magnitude; a negative value would invert the confidence direction).
    /// * [`MetaError::BracketFailure`] when the derivative has no strict
    ///   sign-changing bracket in `(0, ∞)` (one class only, or all-zero margins).
    /// * [`MetaError::NonFinite`] for a non-finite margin.
    pub fn fit(&mut self, z: &[bool], d: &[f64]) -> Result<f64, MetaError> {
        if z.len() != d.len() || z.is_empty() {
            return Err(MetaError::NoLabels);
        }
        for &margin in d {
            work::record_calibrator_visit();
            if !margin.is_finite() {
                return Err(MetaError::NonFinite);
            }
        }
        for &margin in d {
            work::record_calibrator_visit();
            if margin < 0.0 {
                return Err(MetaError::BelowZero);
            }
        }
        let mut has_hit = false;
        for &label in z {
            work::record_calibrator_visit();
            if label {
                has_hit = true;
                break;
            }
        }
        let mut has_miss = false;
        for &label in z {
            work::record_calibrator_visit();
            if !label {
                has_miss = true;
                break;
            }
        }
        if !has_hit || !has_miss {
            return Err(MetaError::BracketFailure);
        }

        let score = |tau: f64| -> f64 {
            d.iter()
                .zip(z.iter())
                .map(|(&margin, &label)| {
                    work::record_calibrator_visit();
                    margin * (sigmoid(tau * margin) - if label { 1.0 } else { 0.0 })
                })
                .sum()
        };

        // The lower endpoint is the smallest positive double. At τ → 0+ the
        // derivative tends to ½ΣD − ΣzD; a non-negative value there means the
        // root is at or below zero, which this component refuses.
        let mut lo = f64::MIN_POSITIVE;
        let lo_score = score(lo);
        if !lo_score.is_finite() || lo_score >= 0.0 {
            return Err(MetaError::BracketFailure);
        }

        // Double until the derivative is non-negative. With both classes present
        // the τ → ∞ limit is Σ_{z=0} D > 0, so this terminates unless the data
        // are numerically degenerate; the cap keeps the loop bounded.
        let mut hi = 1.0_f64;
        let mut hi_score = score(hi);
        while hi_score < 0.0 {
            hi *= 2.0;
            if !hi.is_finite() || hi > BRACKET_CAP {
                return Err(MetaError::BracketFailure);
            }
            hi_score = score(hi);
        }
        if !hi_score.is_finite() {
            return Err(MetaError::BracketFailure);
        }

        let mut iterations = 0_u32;
        for _ in 0..MAX_BISECTION_ITERATIONS {
            iterations += 1;
            let mid = lo + (hi - lo) * 0.5;
            if mid <= lo || mid >= hi {
                break;
            }
            let mid_score = score(mid);
            if !mid_score.is_finite() {
                return Err(MetaError::BracketFailure);
            }
            if mid_score > 0.0 {
                hi = mid;
            } else if mid_score < 0.0 {
                lo = mid;
            } else {
                lo = mid;
                hi = mid;
                break;
            }
            if hi - lo <= FIT_ABS_TOL {
                break;
            }
        }
        let tau = if lo == hi { hi } else { lo + (hi - lo) * 0.5 };
        if !tau.is_finite() || tau <= 0.0 {
            return Err(MetaError::BracketFailure);
        }

        self.buffer = z
            .iter()
            .zip(d.iter())
            .map(|(&label, &margin)| {
                work::record_calibrator_visit();
                (label, margin)
            })
            .collect::<Vec<_>>()
            .into();
        self.tau_hat = tau;
        self.is_default = false;
        self.iterations = iterations;
        Ok(tau)
    }

    /// Admit a refitted temperature against the computable ceiling.
    ///
    /// The admission rule is `τ̂ ≤ (2−λ)/λ · (1 + tol)` with `tol ∈ [0, 0.25]`.
    /// It is one-sided: drift may lower `τ`, never raise it, so a fit above the
    /// ceiling is evidence of a recording or margin-scale fault rather than of
    /// a new regime.
    ///
    /// # Refusals
    ///
    /// * [`MetaError::BadTolerance`] for a non-finite `tol` outside `[0, 0.25]`.
    /// * [`MetaError::BelowZero`] for a non-finite or non-positive `tau_hat`.
    /// * [`MetaError::AboveCeiling`] when `tau_hat` exceeds the ceiling by more
    ///   than `tol`.
    pub fn admit(&self, tau_hat: f64, tol: f64) -> Result<f64, MetaError> {
        if !tol.is_finite() || !(0.0..=0.25).contains(&tol) {
            return Err(MetaError::BadTolerance);
        }
        if !tau_hat.is_finite() || tau_hat <= 0.0 {
            return Err(MetaError::BelowZero);
        }
        let limit = self.ceiling * (1.0 + tol);
        if tau_hat > limit {
            return Err(MetaError::AboveCeiling);
        }
        Ok(tau_hat)
    }

    /// The fitted temperature. Before a successful fit this is the declared
    /// default `1`, and [`Self::is_default`] is true.
    pub fn tau(&self) -> f64 {
        self.tau_hat
    }

    /// `(2−λ)/λ − τ̂`. The residual is the drift penalty: it is zero at the
    /// drift-free ceiling and grows as drift lowers the attainable temperature.
    pub fn ceiling_residual(&self) -> f64 {
        self.ceiling - self.tau_hat
    }

    /// Whether `τ` is the declared no-teacher default rather than a fit.
    pub fn is_default(&self) -> bool {
        self.is_default
    }

    /// Number of bisection refinements used by the most recent successful fit.
    /// The count is deterministic and grows logarithmically with the bracket
    /// width; it is reported instead of timing the loop.
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
}
