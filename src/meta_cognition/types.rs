//! The shared numeric types of the meta-cognition engine (C1-owned).
//!
//! `Engineering.md` §2.0 says the engine has **two** numeric types and no third,
//! because §1.2 forbids implicit coercion: the type is part of the interface.
//! This module defines the evidence half of that pair ([`LogEvidence`]) and the
//! single error type every component of the engine returns ([`MetaError`]). The
//! belief half, [`super::LogBelief`], lives in [`super::belief`] so that its
//! fields can stay private to the module that owns its invariant.
//!
//! # Why evidence is a distinct type (D2)
//!
//! `Papers.md` Prop 2.2 reads all `K` coordinates of the prior before writing
//! any, so the prior and the evidence must be provably distinct buffers.
//! `Engineering.md` §1.2 measured the alternative: an aliased call in C++
//! compiled clean under `-O2 -Wall -Wextra` and produced an `L1/2` divergence of
//! `0.840000` — the belief silently wrong, identity (2.1) voided, and every
//! downstream theorem applied to garbage. Here the two are different types, so
//! the aliased call is not a runtime corruption to be tested for; it is a
//! program that cannot be written. [`super::LogBelief::temper`] carries the
//! `compile_fail` doctest that demonstrates this.
//!
//! # One float type
//!
//! Every quantity in this module is `f64`. There is no `f32` anywhere in the
//! crate, and no `mul_add`: `Engineering.md` §1.1 (D1) quantifies the engine's
//! tolerances against the specified evaluation order, and a fused multiply-add
//! changes that order by perturbing the last bit.

use core::fmt;

/// The largest magnitude an evidence coordinate may carry.
///
/// `LogEvidence::new` refuses `|g_i| > EVIDENCE_MAX` with
/// [`MetaError::BadEvidence`], and `LogBelief::from_logits` refuses the belief
/// coordinates that a legitimate evidence stream cannot produce. The constant is
/// the domain over which the type certifies its arithmetic, and `1e6` is not
/// arbitrary: gate G1.4 of the C1 contract exercises the magnitude-independence
/// of Thm 2.6 at evidence of magnitude `1e6`, so the admissible range must
/// contain it. A bound of `1e4` — as the interface sketch suggested — would make
/// the gate's own input inadmissible, i.e. it would make the theorem's
/// magnitude-independence untestable at the magnitude the gate names.
pub const EVIDENCE_MAX: f64 = 1e6;

/// The tolerance to which a [`super::LogBelief`] must satisfy `lse(l) = 0`.
///
/// `Engineering.md` §2.0 states the constructor invariant as `lse(l) = 0` to
/// `<= 1e-12`, and `Papers.md` Prop 2.2 holds exactly only in normalised
/// coordinates. This is the one numerical tolerance in the type, and it is
/// *checked* at construction rather than assumed.
pub const LSE_ZERO_TOL: f64 = 1e-12;

/// Evidence at one epoch: a log-likelihood vector, immutable by construction.
///
/// `Papers.md` §1.3: an evidence function is `g : Y -> R^K`, and its contrast is
/// `osc(g) = max_i g_i - min_i g_i`. A bounded-contrast environment satisfies
/// `osc(g_t) <= G`; that constant `G` is the hypothesis of Thm 4.3 and is passed
/// to [`super::LogBelief::temper`] explicitly, never stored here.
///
/// The type is deliberately opaque and immutable: [`LogEvidence::new`] is the
/// only constructor, and the only accessor is a shared slice. There is no way to
/// build evidence that aliases a belief's buffer, which is what makes D2 a
/// type-system fact rather than a convention.
#[derive(Clone, Debug)]
pub struct LogEvidence<const K: usize>([f64; K]);

impl<const K: usize> LogEvidence<K> {
    /// Construct evidence, enforcing finiteness and the admissible magnitude.
    ///
    /// Returns [`MetaError::BadEvidence`] if any coordinate is non-finite
    /// (`NaN`, `+/-inf`) or has magnitude greater than [`EVIDENCE_MAX`]. Both
    /// conditions are refusals, not corrections: `Engineering.md` §5 says the
    /// engine refuses rather than degrades, and a clipped evidence coordinate
    /// would be a fourth parameter (`Papers.md` Rem 6.7) invented by the
    /// implementation.
    pub fn new(raw: [f64; K]) -> Result<Self, MetaError> {
        for &x in raw.iter() {
            if !x.is_finite() || x.abs() > EVIDENCE_MAX {
                return Err(MetaError::BadEvidence);
            }
        }
        Ok(Self(raw))
    }

    /// The evidence coordinates, borrowed immutably.
    pub fn as_slice(&self) -> &[f64; K] {
        &self.0
    }
}

/// `lse(l) = m + ln sum_j exp(l_j - m)`, the log-sum-exp of a slice.
///
/// The same shifted form the belief's projection uses; it is the residual that
/// [`check_normalised`] measures.
pub fn log_sum_exp(l: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in l {
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut sum = 0.0_f64;
    for &x in l {
        sum += (x - m).exp();
    }
    m + sum.ln()
}

/// The constructor invariant, checked: `lse(l) = 0` to [`LSE_ZERO_TOL`].
///
/// This is the single predicate that decides whether a coordinate vector lies in
/// the projective class `L_K` that `Papers.md` Prop 2.2 is a statement about. Both
/// [`super::LogBelief::from_logits`] and [`super::LogBelief::temper`] route their
/// verification through it, and it is public so that a caller — an auditor, a
/// checkpoint loader, C8's reporter — can verify a candidate vector without
/// constructing a belief. `Engineering.md` §2.0: "A `LogBelief` that is not
/// normalised is a type error."
///
/// # Why this is the reachable form of [`MetaError::Unnormalised`]
///
/// For a finite input the max-shifted projection cannot miss the invariant, so the
/// constructor's own call to this predicate always succeeds; the predicate's
/// *failure* branch is what a corrupted vector, a deserialised state, or a
/// diagnostic probe reaches. Making it a named, public function rather than an
/// inline `if` is what lets the refusal be exercised directly on a vector that
/// genuinely fails it, instead of on a stand-in that re-implements the condition.
pub fn check_normalised(l: &[f64]) -> Result<(), MetaError> {
    if l.iter().any(|x| !x.is_finite()) {
        return Err(MetaError::NonFinite);
    }
    let residual = log_sum_exp(l).abs();
    // `!(x <= tol)` is the refusal form: it also catches `NaN`, which propagates
    // out of the sum should a caller hand in a partially ordered value.
    if residual.is_nan() || residual > LSE_ZERO_TOL {
        return Err(MetaError::Unnormalised);
    }
    Ok(())
}

/// Every refusal the meta-cognition engine makes.
///
/// `Engineering.md` §5 fixes the refusal points; `META_COGNITION_HARNESS.md`
/// Law 6 requires that a failed precondition returns a typed error rather than a
/// silent correction. The five variants below are the whole set for C1, and each
/// is exercised by a test in `tests/meta_cognition_c1_belief.rs` — an
/// unexercised `Err` is an untested path that production will reach first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaError {
    /// The tempo was outside `[0, 1]`, or was `NaN`.
    ///
    /// `Papers.md` Thm 4.3's floor is proved by convexity and needs `lambda` in
    /// `[0, 1]` at *every* epoch independently (Thm 2.14(iv)); a value outside
    /// that interval breaks the induction, so it is refused before any state is
    /// touched.
    BadTempo,

    /// C4: the significance level was not in `(0, 1)`.
    BadAlpha,

    /// C4: the variance proxy was non-positive or non-finite.
    BadVariance,

    /// The post-temper margin left the certified band `|D| <= g_max`.
    ///
    /// The carrier *detects*; it does not clamp. `Engineering.md` §2.1 item 3:
    /// "the clamping is the estimator's job (§2.3); the detection is the
    /// carrier's. This separation is what makes Thm 4.3 auditable: the carrier
    /// proves the invariant held, or reports that it did not." Clamping here
    /// would make a Thm 4.3 violation invisible to the audit.
    FloorViolated,

    /// A coordinate was non-finite.
    ///
    /// A `NaN` belief voids Thm 2.5 outright (the contraction is a statement
    /// about real numbers), and a `+/-inf` coordinate cannot be a probability.
    /// The check after `temper` is an assertion even though the convex-combination
    /// form of the update makes it unreachable for a valid belief and valid
    /// evidence — the cost of the assertion is `K` comparisons per epoch, and the
    /// cost of discovering it is not.
    NonFinite,

    /// The log-sum-exp projection could not be brought to `lse = 0` within
    /// [`LSE_ZERO_TOL`].
    ///
    /// `Engineering.md` §2.0: "A `LogBelief` that is not normalised is a type
    /// error, and the constructor is the only way to make one." The constructor
    /// therefore *verifies* the invariant after normalising instead of assuming
    /// it; this variant is that verification's refusal.
    Unnormalised,

    /// Evidence was non-finite or outside the admissible magnitude.
    BadEvidence,

    /// C2: process noise is negative/non-finite or observation noise is non-positive/non-finite.
    BadDesignPoint,

    /// C2: fewer than 32 replayable residual samples were provided.
    InsufficientResiduals,
    /// C5: window does not cover the delay law.
    WindowTooSmall,
    /// C5: no residual has been observed.
    EmptySeries,
    /// C5: residual or cumulative prefix is non-finite.
    NotMonotonePrefix,
    /// C5: alarm threshold must be positive.
    ThresholdInvalid,

    /// C3: fewer than 32 samples or a non-positive confidence denominator.
    InsufficientSamples,
    /// C3: the saturating scale has no positive finite estimate.
    ScaleUnavailable,
    /// C3: the estimating score has no strict sign-changing bracket.
    BracketFailure,
    /// C3b: a measured Schmidt rank exceeds the requested bond dimension.
    BondTooSmall,
    /// C3b: a tensor allocation exceeds the one-gigabyte refusal boundary.
    MemoryBudget,
    /// C3b: gain row sums differ by more than 1e-12.
    RowSumMismatch,
    /// C3b: an expanding gain was not explicitly declared.
    ExpandingUndeclared,
    /// C3b: an MPS or gain cannot be reparameterised with the supplied dimensions.
    ReparameterisationFailure,
    /// C6: a refitted temperature exceeded the computable ceiling `(2−λ)/λ`.
    ///
    /// `Cor 7.14`: drift can only lower the attainable temperature, so a fit
    /// above the drift-free ceiling is evidence of a recording or margin-scale
    /// fault rather than of a new regime. The admission rule is one-sided.
    AboveCeiling,
    /// C6: a fitted temperature or a margin was not strictly positive.
    ///
    /// For `D > 0`, `τ ≤ 0` inverts the confidence direction and calibrates
    /// nothing; a negative margin likewise reverses the sign of the log-odds.
    /// Both are refused rather than clamped.
    BelowZero,
    /// C6: the calibration buffer is empty or has no aligned label/margin pairs.
    ///
    /// `ℒ_n` is unidentifiable without teacher labels; an empty buffer is not a
    /// zero-temperature fit.
    NoLabels,
    /// C6: the admission tolerance was outside `[0, 0.25]`.
    ///
    /// The tolerance is a numerical admission band, not a free calibration
    /// parameter; a value outside the documented range cannot be interpreted.
    BadTolerance,
    /// C7: a teacher record declares no confidence feedback and the caller did
    /// not record the default-`τ` opt-in.
    ///
    /// Thm 7.4(i): `τ` is identified only from teacher labels; a teacher that
    /// supplies labels but no confidence feedback leaves `τ` at its declared
    /// default of 1 (`Engineering.md` §9.5), and by Thm 7.4(iii) the engine
    /// then spends effort almost always. The refusal makes the deficit visible
    /// at construction instead of as wasted effort.
    NoConfidenceFeedback,
    /// C7: the teacher error rate was outside `[0, 1]`.
    ///
    /// `e = 0` (perfect teacher) and `e = 1` (anti-teacher, still informative)
    /// are both representable; a value outside the interval is not an error
    /// rate.
    BadErrorRate,
    /// C7: a teacher correction timestamp regressed below its predecessor.
    ///
    /// C5 consumes `timing` as a change point, so a non-monotone timestamp is a
    /// detector fault rather than a correction.
    BadTiming,
    /// C7: the channel quality was outside `[0, 1]`.
    ///
    /// `H(a*|o)` is defined for a channel quality `p` in `[0, 1]`; no entropy
    /// exists outside that domain.
    BadChannelQuality,
    /// C9: the effort controller was given no positive, finite sample count.
    ///
    /// Def 6.4 and Thm 6.5 require `n > 0`; at `n = 0` the closed-form optimum
    /// is undefined (`u*` tends to negative infinity), so the controller refuses
    /// instead of clamping the effort to zero.
    NoSamples,
    /// C9: one or more effort constants `a`, `b`, or `c` was non-positive or
    /// non-finite.
    ///
    /// Def 6.4 assumes all three constants are positive finite quantities. The
    /// effort controller refuses a violated hypothesis rather than changing the
    /// objective.
    BadConstants,
    /// C9: the reported confidence was non-finite or outside `[0, 1]`.
    ///
    /// The confidence coupling and C6 calibration-status report are defined only
    /// for a probability in the closed unit interval.
    BadConfidence,
}

impl fmt::Display for MetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::BadTempo => "tempo is outside [0, 1] or is NaN",
            Self::BadAlpha => "significance level is not in (0, 1)",
            Self::BadVariance => "variance proxy is non-positive or non-finite",
            Self::FloorViolated => "post-temper margin violates |D| <= g_max",
            Self::NonFinite => "a coordinate is not finite",
            Self::Unnormalised => "log-sum-exp could not be brought to lse(l) = 0",
            Self::BadEvidence => "evidence is non-finite or outside the admissible range",
            Self::BadDesignPoint => "invalid process/observation noise design point",
            Self::ThresholdInvalid => "alarm threshold must be positive",
            Self::NotMonotonePrefix => "residual or cumulative prefix is non-finite",
            Self::EmptySeries => "no residual has been observed",
            Self::WindowTooSmall => "window does not cover the delay law",
            Self::InsufficientResiduals => "fewer than 32 replayable residual samples",
            Self::InsufficientSamples => {
                "fewer than 32 estimator samples or a non-positive confidence denominator"
            }
            Self::ScaleUnavailable => "the saturating scale has no positive finite estimate",
            Self::BracketFailure => "the estimating score has no strict sign-changing bracket",
            Self::BondTooSmall => "the measured cut rank exceeds the requested bond dimension",
            Self::MemoryBudget => "the tensor allocation exceeds the one-gigabyte budget",
            Self::RowSumMismatch => "gain row sums are not equal within 1e-12",
            Self::ExpandingUndeclared => "an expanding gain was not declared",
            Self::ReparameterisationFailure => {
                "the tensor or gain dimensions cannot be reparameterised"
            }
            Self::AboveCeiling => "the fitted temperature exceeds the (2-lam)/lam ceiling",
            Self::BelowZero => "a fitted temperature or a margin is not strictly positive",
            Self::NoLabels => "the calibration buffer is empty or misaligned",
            Self::BadTolerance => "the admission tolerance is outside [0, 0.25]",
            Self::NoConfidenceFeedback => {
                "the teacher supplies no confidence feedback and default-tau mode was not opted into"
            }
            Self::BadErrorRate => "the teacher error rate is outside [0, 1]",
            Self::BadTiming => "a teacher correction timestamp regresses below its predecessor",
            Self::BadChannelQuality => "the channel quality is outside [0, 1]",
            Self::NoSamples => "the effort controller requires a positive finite sample count",
            Self::BadConstants => "effort constants a, b, and c must be positive and finite",
            Self::BadConfidence => "reported confidence is not in [0, 1] or is non-finite",
        };
        f.write_str(text)
    }
}

impl std::error::Error for MetaError {}
