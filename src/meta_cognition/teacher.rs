//! C7: the Teacher Interface — the boundary between the engine and whatever
//! supplies ground truth.
//!
//! The teacher does not exist yet; C7 specifies precisely what it must provide
//! and makes a missing capability visible at admission rather than discovered
//! as wasted effort later (`Engineering.md` §2.8).
//!
//! # Theorems discharged
//!
//! * **Thm 7.2** — the teacher is necessary, and the bits it must supply are
//!   `H(a*|o)`. [`bits_required`] is that quantity, published to the teacher.
//! * **Thm 7.3** — the teacher-error certificate: `e` is bounded with the
//!   Hoeffding half-width `sqrt(ln(1/delta) / (2n))`. [`TeacherRecord::half_width`]
//!   computes the width from `n` and never accepts it, and
//!   [`TeacherErrorPosterior`] owns the conjugate `Beta(a0, b0)` posterior on
//!   the error rate.
//! * **Thm 7.4** — `tau` is identified only from teacher labels, so a teacher
//!   that supplies labels but no confidence feedback leaves `tau = 1` and the
//!   engine spends effort almost always (Thm 7.4(iii)). [`TeacherRecord::validate`]
//!   refuses such a record unless the caller records the default-`tau` opt-in.
//! * **Cor 7.6** — the teacher's five levers exhaust the interface.
//!   [`TeacherRecord`] has exactly five fields, and a sixth is unrepresentable:
//!   the `compile_fail` doctest below is the theorem in the type system.
//!
//! # A sixth field is unrepresentable (Cor 7.6)
//!
//! ```compile_fail,E0560
//! use soul_model::meta_cognition::teacher::{TeacherRecord, Timestamp};
//!
//! let record = TeacherRecord {
//!     z: true,
//!     e: 0.07,
//!     n: 4000,
//!     timing: Timestamp::new(1),
//!     supplies_confidence: true,
//!     // Cor 7.6: there is no sixth lever, so there is no sixth field.
//!     curriculum: true,
//! };
//! let _ = record;
//! ```
//!
//! # What C7 deliberately does not model
//!
//! A teacher policy, curriculum, or difficulty schedule is outside
//! Thm 7.2–7.4 and would be a fourth knob under `Papers.md` Rem 6.7. C7 is a
//! record plus a certificate: five fields, the admission checks, the
//! posterior's two counts, and the published bit requirement.

use super::types::MetaError;

/// The refusal floor on the calibration sample size `n`.
///
/// `Engineering.md` §5: a calibration bracket requires `n_τ ≥ 100`, and §10
/// lists `n_τ < 100` among the engine's refusal points. Gate G7.3's smallest
/// sample size is exactly this floor, so the floor is inclusive.
const MIN_CALIBRATION_SAMPLES: u64 = 100;

/// The `a0` pseudo-count of the teacher-error Beta prior (Thm 7.3).
///
/// `FINAL_AUDIT.py` FA9.2 fixes `a0 = b0 = 1.0`, the uniform prior on the
/// error rate; after `n` agreement indicators with `k` disagreements the
/// posterior mean is `(1 + k) / (2 + n)`.
const PRIOR_A0: f64 = 1.0;

/// The `b0` pseudo-count of the teacher-error Beta prior (Thm 7.3).
const PRIOR_B0: f64 = 1.0;

/// When a teacher correction arrived: an epoch index.
///
/// C5 consumes `timing` as a change point, and change points are epoch
/// indices, so the timestamp is an exact integer counter. Its order is total
/// and exact — no `NaN`, no rounding, and no comparison tolerance to choose
/// (`META_COGNITION_HARNESS.md` Law 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Timestamp(u64);

impl Timestamp {
    /// The arrival timestamp of a correction at `epoch`.
    pub const fn new(epoch: u64) -> Self {
        Self(epoch)
    }

    /// The epoch index of the correction.
    pub const fn epoch(self) -> u64 {
        self.0
    }
}

/// The teacher's record at one arrival: the five levers of Cor 7.6.
///
/// Cor 7.6: the teacher affects the model only through (i) `e`, the label
/// error rate; (ii) `n`, the calibration sample; (iii) the direction of `z`,
/// which supplies the missing bits of Thm 7.2; (iv) the timing of the
/// correction, which enters C5 as a change point; and (v) the calibration
/// temperature `tau` it identifies (Thm 7.4), which exists only when
/// `supplies_confidence` is true. This exhausts the interface, and a sixth
/// field is a compile error (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TeacherRecord {
    /// Agreement indicator: whether the engine's action matched `a*`.
    /// Consumed by C6 (likelihood) and C9 (ground truth for effort).
    pub z: bool,
    /// The teacher error rate in `[0, 1]`: `0` is a perfect teacher and `1`
    /// an anti-teacher, which is still informative. Consumed by the Thm 7.3
    /// certificate.
    pub e: f64,
    /// The calibration sample size the error rate rests on. Thm 7.3's width
    /// `sqrt(ln(1/delta) / (2n))` shrinks as `n^{-1/2}`.
    pub n: u64,
    /// When the correction arrived; C5 consumes it as a change point, so it
    /// must be monotone in arrival order.
    pub timing: Timestamp,
    /// Whether the teacher supplies confidence feedback (`tau`). A record
    /// with `false` leaves `tau = 1` (Thm 7.4(i),(iii)) and is admitted only
    /// under a recorded default-`tau` opt-in.
    pub supplies_confidence: bool,
}

impl TeacherRecord {
    /// Admit a record: validate its fields and require confidence feedback.
    ///
    /// Returns
    /// * [`MetaError::NonFinite`] if `e` is `NaN` or infinite;
    /// * [`MetaError::BadErrorRate`] if `e` is finite but outside `[0, 1]`;
    /// * [`MetaError::NoConfidenceFeedback`] if `supplies_confidence` is
    ///   `false` and the caller has not recorded the default-`tau` opt-in
    ///   ([`Self::validate_with_opt_in`]).
    ///
    /// `timing` is not checked here: monotonicity is a property of a sequence
    /// of records, and [`Self::validate_after`] checks it in arrival order.
    pub fn validate(&self) -> Result<(), MetaError> {
        self.validate_with_opt_in(false)
    }

    /// Admit a record under the caller's recorded default-`tau` opt-in flag.
    ///
    /// `default_tau_opt_in` is the one way a record with
    /// `supplies_confidence = false` is admitted. It is a flag the caller
    /// passes by name — a silence cannot opt in — and it records that the
    /// engine runs with `tau` at its declared default of `1`, which
    /// Thm 7.4(iii) says makes it spend effort almost always and which
    /// `Engineering.md` §9.5 requires to be reported as such. With the flag
    /// `false` this is [`Self::validate`].
    pub fn validate_with_opt_in(&self, default_tau_opt_in: bool) -> Result<(), MetaError> {
        if !self.e.is_finite() {
            return Err(MetaError::NonFinite);
        }
        if !(0.0..=1.0).contains(&self.e) {
            return Err(MetaError::BadErrorRate);
        }
        if !self.supplies_confidence && !default_tau_opt_in {
            return Err(MetaError::NoConfidenceFeedback);
        }
        Ok(())
    }

    /// Admit a record in arrival order: fields, confidence feedback, and
    /// monotone `timing`.
    ///
    /// C5 consumes `timing` as a change point, so a correction that arrives
    /// before its predecessor is a detector fault, refused as
    /// [`MetaError::BadTiming`]. Equal timestamps are monotone — two parts of
    /// one correction may share an epoch — while a regression is not. Fields
    /// are checked first, so a record whose `e` is invalid reports the field
    /// fault rather than a timing fault.
    pub fn validate_after(
        &self,
        previous: &TeacherRecord,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        self.validate_with_opt_in(default_tau_opt_in)?;
        if self.timing < previous.timing {
            return Err(MetaError::BadTiming);
        }
        Ok(())
    }

    /// Thm 7.3's certificate width `sqrt(ln(1/delta) / (2n))`, computed from
    /// `n` and never accepted from the caller.
    ///
    /// A caller-supplied half-width is a caller-supplied guarantee, which
    /// Thm 7.3 does not permit, so the only arguments are the tail
    /// probability `delta` and the record's own `n`.
    ///
    /// Returns
    /// * [`MetaError::NonFinite`] if `delta` is `NaN` or infinite, or if the
    ///   width itself is not finite;
    /// * [`MetaError::BadAlpha`] if `delta` is finite but not in `(0, 1)` —
    ///   the shared significance-level refusal, since `delta` is the tail
    ///   probability of the certificate;
    /// * [`MetaError::InsufficientSamples`] if `n < 100`, the calibration
    ///   floor of `Engineering.md` §5.
    pub fn half_width(&self, delta: f64) -> Result<f64, MetaError> {
        if !delta.is_finite() {
            return Err(MetaError::NonFinite);
        }
        if !(delta > 0.0 && delta < 1.0) {
            return Err(MetaError::BadAlpha);
        }
        if self.n < MIN_CALIBRATION_SAMPLES {
            return Err(MetaError::InsufficientSamples);
        }
        let width = ((1.0 / delta).ln() / (2.0 * self.n as f64)).sqrt();
        if !width.is_finite() {
            return Err(MetaError::NonFinite);
        }
        Ok(width)
    }
}

/// Thm 7.2: the bits the teacher must supply, `H(a*|o)`, for a symmetric
/// channel of quality `channel_quality`.
///
/// For the symmetric channel of Thm 7.2 — `Pr(o=1|S=1) = q`,
/// `Pr(o=1|S=0) = 1 - q`, uniform `S` — the conditional entropy in bits is
/// the binary entropy
///
/// `h(q) = -q log2 q - (1 - q) log2 (1 - q)`.
///
/// The base is pinned to bits (`log2`), the unit of Thm 7.2. `h(0.5) = H(S)
/// = 1` bit; `h(q)` vanishes exactly at the deterministic channel qualities
/// `0` and `1`, and is strictly positive at every quality strictly between
/// them. As quality approaches perfection, `H(S|O) -> 0` and the teacher
/// becomes unnecessary; the value of the teacher is the residual uncertainty
/// of the body's channel.
///
/// This is a published output: the engine reports it to its teacher
/// (`Engineering.md` §2.8), it does not compute it for itself.
///
/// Returns
/// * [`MetaError::NonFinite`] if `channel_quality` is `NaN` or infinite;
/// * [`MetaError::BadChannelQuality`] if it is finite and outside `[0, 1]`.
pub fn bits_required(channel_quality: f64) -> Result<f64, MetaError> {
    if !channel_quality.is_finite() {
        return Err(MetaError::NonFinite);
    }
    if !(0.0..=1.0).contains(&channel_quality) {
        return Err(MetaError::BadChannelQuality);
    }
    if channel_quality == 0.0 || channel_quality == 1.0 {
        return Ok(0.0);
    }
    let q = channel_quality;
    Ok(-(q * q.log2() + (1.0 - q) * (1.0 - q).log2()))
}

/// The conjugate `Beta(a0, b0)` posterior on the teacher error rate
/// (Thm 7.3), with `a0 = b0 = 1` as `FINAL_AUDIT.py` FA9.2 fixes them.
///
/// Thm 7.3 models the agreement indicators as `z_t ~ Bernoulli(1 - e_t)`.
/// After `n` indicators, `k` of them disagreements, the posterior is
/// `Beta(a0 + k, b0 + n - k)` with mean `(a0 + k) / (a0 + b0 + n)`, a
/// consistent estimator of the average teacher error rate. The type owns the
/// label stream's only sufficient statistic, `(k, n)`, and the prior
/// pseudo-counts; nothing else enters the posterior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TeacherErrorPosterior {
    disagreements: u64,
    n: u64,
}

impl TeacherErrorPosterior {
    /// The posterior before any agreement indicator: the prior mean `1/2`.
    pub const fn new() -> Self {
        Self {
            disagreements: 0,
            n: 0,
        }
    }

    /// Fold one agreement indicator `z = (action == a*)` into the posterior.
    ///
    /// Returns [`MetaError::NonFinite`] if the sample count would overflow
    /// `u64`; the posterior is not modified on refusal.
    pub fn observe(&mut self, z: bool) -> Result<(), MetaError> {
        let n = self.n.checked_add(1).ok_or(MetaError::NonFinite)?;
        let disagreements = if z {
            self.disagreements
        } else {
            self.disagreements
                .checked_add(1)
                .ok_or(MetaError::NonFinite)?
        };
        self.n = n;
        self.disagreements = disagreements;
        Ok(())
    }

    /// The posterior mean `(a0 + k) / (a0 + b0 + n)`.
    pub fn mean(&self) -> f64 {
        (PRIOR_A0 + self.disagreements as f64) / (PRIOR_A0 + PRIOR_B0 + self.n as f64)
    }

    /// The number of agreement indicators observed.
    pub const fn samples(&self) -> u64 {
        self.n
    }
}
