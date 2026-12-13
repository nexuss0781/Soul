//! C1 — the Belief Carrier (layer 1, core state).
//!
//! # What this module discharges
//!
//! | ID | Statement |
//! |---|---|
//! | Prop 2.2 | the tempered update is affine in log-coordinates: `l' = N((1-lambda) l + lambda g)` |
//! | Thm 2.5 | `d_H(Phi(pi), Phi(sigma)) = (1-lambda) d_H(pi, sigma)`, exactly — sharp |
//! | Thm 2.6 | bounded influence: one epoch moves the belief by `lambda d_H(g, l) <= lambda d_H(l0, g)`, whatever the evidence magnitude |
//! | Thm 4.2 | conservation: `sum_t TV_t = (T - (R_T - R_0))/2`, exact at every step |
//! | Thm 4.3 | floor invariant: `D_t >= -G` for every adversarial evidence sequence |
//! | Cor 4.4 | saturation is asymptotic: `D_t/G = 1 - (1-lambda)^t < 1` for every finite `t` |
//!
//! # The load-bearing identity
//!
//! Everything downstream is a corollary of one fact (`Papers.md` Rem 2.3): in
//! normalised log-coordinates the tempered projection is an affine dynamical
//! system with eigenvalue `1 - lambda`,
//!
//! ```text
//! l' = N((1 - lambda) l + lambda g),        N(z) = z - logsumexp(z).
//! ```
//!
//! The normaliser cancels in every ratio, which is why the log-ratio range `d_H`
//! contracts by exactly `1 - lambda` (Thm 2.5) even though the belief itself moves
//! (Thm 2.6). Both facts are measured directly by the gate tests in
//! `tests/meta_cognition_c1_belief.rs`; neither is inferred from the other.
//!
//! # The evaluation order, stated once (D1)
//!
//! `Engineering.md` §1.1 (D1) quantifies every tolerance against the *specified*
//! order of operations, so the order below is part of the contract and is written
//! as it is evaluated:
//!
//! ```text
//! z_i  = (1 - lambda) * l_i + lambda * g_i        for every i
//! m    = max_i z_i
//! S    = sum_i exp(z_i - m)                       in i = 0..K-1
//! lnZ  = ln S
//! l'_i = (z_i - m) - lnZ                          for every i
//! ```
//!
//! The last line is deliberately not the algebraically identical
//! `z_i - (m + lnZ)`. Both are the same number in exact arithmetic; at
//! `max z = 1e6` the parenthesised form rounds `m + lnZ` once and loses the
//! constructor invariant, drifting `lse(l')` to `-4.5e-12` where the two-step form
//! returns `0.0` exactly. Since `|z| = 800` must survive (gate G1.8) and the
//! invariant's tolerance is `1e-12` (gate G1.2), the two-step form is the one that
//! holds. No `mul_add`: a fused multiply-add reassociates the first line.
//!
//! # Two conserved counters, because there are two theorems
//!
//! `Engineering.md` §2.1 item 4 accumulates `R += ln Z_t`. `Papers.md` Def 4.1
//! accumulates `R += 1 - 2 TV_t`. These are *different sequences*, and only the
//! second is the `R` of Thm 4.2's identity. They coincide in degenerate cases only:
//! over 300 epochs of ordinary evidence the two accumulators imply total revisions
//! differing by `63.8`, so reporting the log-normaliser sum as `R_t` fails
//! Thm 4.2 by exactly that amount (measured; gate G1.5's `log_normaliser` variant).
//!
//! The carrier exposes both, each under its own name, neither as a knob:
//!
//! * [`LogBelief::revision_total`] — `R_t` of Def 4.1, `R_0 = 1`, advanced by
//!   `1 - 2 TV_t` per accepted epoch. This is what Thm 4.2 constrains.
//! * [`LogBelief::log_normaliser_total`] — the accumulator of §2.1 item 4,
//!   advancing by `ln Z_t` per accepted epoch: the log mass that `N` removes.
//!
//! # What is deliberately absent
//!
//! No slew limit on the tempo (`Papers.md` Thm 2.14: no invariant refers to
//! `|lambda_{t+1} - lambda_t|`), no clipping band, no epsilon, no leaky integrator,
//! no learning rate, no retry. `Papers.md` Rem 6.7 counts three knobs in the whole
//! engine — `(q, r)` deriving `lambda`, the detector threshold `h`, the effort
//! constants `(a, b, c)` — and none belongs to this module. The carrier's only
//! parameter is `lambda`, passed in from C2 (`Engineering.md` §3: the tempo is
//! written only by C2), and the only other quantity it needs is the environment's
//! own contrast bound `g_max`.

use crate::meta_cognition::types::{EVIDENCE_MAX, LogEvidence, MetaError, check_normalised};

/// A belief in normalised log-coordinates: `lse(l) = 0` to [`LSE_ZERO_TOL`].
///
/// The invariant is enforced by [`LogBelief::from_logits`], the only constructor,
/// and preserved by [`LogBelief::temper`], the only mutator. `Engineering.md` §2.0:
/// a belief that is not normalised is a type error — and because Prop 2.2's affine
/// form and Thm 2.5's exact contraction hold *only* in normalised coordinates, a
/// type error here would silently invalidate every theorem downstream while every
/// downstream test kept passing.
///
/// `K = 1` is legal but degenerate: one hypothesis, margin `0` identically, every
/// update the identity. It is accepted because `Papers.md` §1.1 defines the state
/// on `Delta_K` for `K >= 1`, and because `K = 1` catches a downstream component
/// that assumed `K = 2`.
#[derive(Clone, Debug)]
pub struct LogBelief<const K: usize> {
    /// The state. Private: the only way to change it is [`LogBelief::temper`].
    logits: [f64; K],
    /// `R_t` of `Papers.md` Def 4.1; `R_0 = 1`.
    revision: f64,
    /// The log-normaliser accumulator of `Engineering.md` §2.1 item 4; `0` at
    /// construction.
    log_normaliser: f64,
}

impl<const K: usize> LogBelief<K> {
    /// The only constructor: enforces `lse(l) = 0`, finiteness, and the domain.
    ///
    /// The argument is *logits* — any point of `R^K` in the type's certified domain
    /// — not a normalised vector. Normalisation is the constructor's job precisely
    /// so that no caller has to be trusted with it: the max-shifted projection
    /// below is the same one [`LogBelief::temper`] applies, and applying it is what
    /// places the belief in the projective class Prop 2.2 is a statement about.
    ///
    /// The invariant is *verified* after normalising, not assumed: if the
    /// normalised state's `lse` exceeds [`LSE_ZERO_TOL`] the constructor returns
    /// [`MetaError::Unnormalised`]. Inputs scaled to `+/-1e3` reach the invariant
    /// to `<= 1.6e-13` absolute (gate G1.2); inputs scaled to `+/-1e6`, the largest
    /// the type admits, reach it to `0.0` exactly.
    ///
    /// # Refusals
    ///
    /// * [`MetaError::NonFinite`] for a `NaN` or infinite coordinate.
    /// * [`MetaError::BadEvidence`] for a coordinate outside `|x| <= EVIDENCE_MAX`.
    ///   The name is the caller's: the only large-magnitude input to the belief is
    ///   the evidence stream it is built to consume.
    /// * [`MetaError::Unnormalised`] if the projection misses the invariant.
    pub fn from_logits(raw: [f64; K]) -> Result<Self, MetaError> {
        for &x in raw.iter() {
            if !x.is_finite() {
                return Err(MetaError::NonFinite);
            }
            if x.abs() > EVIDENCE_MAX {
                return Err(MetaError::BadEvidence);
            }
        }
        let (logits, _log_z) = normalise(raw)?;
        let belief = Self {
            logits,
            revision: 1.0,
            log_normaliser: 0.0,
        };
        check_normalised(&belief.logits)?;
        Ok(belief)
    }

    /// Prop 2.2: `l' = N((1 - lambda) l + lambda g)`, guarded by Thm 4.3's floor.
    ///
    /// # The fresh buffer is the precondition, not an optimisation
    ///
    /// `N` reads all `K` coordinates of `z` before writing any, and `z` reads the
    /// whole prior. The signature borrows the belief exclusively (`&mut self`) and
    /// the evidence shared (`&LogEvidence<K>`), so the two are distinct buffers
    /// that the compiler proves disjoint — not a convention a caller can break.
    /// `Engineering.md` §1.2 shows what the alternative costs: the same aliased
    /// call in C++ compiled clean under `-O2 -Wall -Wextra` and scored an `L1/2`
    /// divergence of `0.840000`. The `compile_fail` doctests in
    /// [`crate::meta_cognition`] are the executed form of the refusal.
    ///
    /// # `g_max`
    ///
    /// The environment's bounded-contrast constant `G` of `Papers.md` §1.3
    /// (`osc(g_t) <= G`). It is a property of the world, not a tuning parameter:
    /// Thm 4.3 is stated *for* a bounded-contrast environment, so a carrier that
    /// did not receive the bound could not check the theorem's hypothesis. It is
    /// passed per epoch because the world may declare a different bound at
    /// different times. `Engineering.md` §2.1 item 3 names it `D_max = G`.
    ///
    /// # Refusals, in order, atomically
    ///
    /// 1. [`MetaError::BadTempo`] if `lambda` is `NaN` or outside `[0, 1]`.
    ///    Thm 4.3's proof is a convex-combination induction valid for every
    ///    `lambda_t` in `[0, 1]` (Thm 2.14(iv)); outside that interval the
    ///    induction does not apply, so the epoch is refused before any state moves.
    /// 2. [`MetaError::BadEvidence`] if `g_max` is not a usable bound (`NaN` or
    ///    negative). The variant is the type's single "this argument is not a
    ///    legal domain object" refusal.
    /// 3. [`MetaError::FloorViolated`] if the post-temper margin leaves the
    ///    symmetric band `|D| <= g_max`. `Engineering.md` §2.1 item 3 specifies
    ///    `|D| <= D_max` and the band is symmetric because `Papers.md` Rem 4.6
    ///    proves the model has no believing/disbelieving asymmetry, so a one-sided
    ///    guard would admit a state the symmetric theory does not contain. The
    ///    check *detects*; it never clamps — clamping is the estimator's job
    ///    (§2.3), and a clamp here would make a Thm 4.3 violation invisible.
    /// 4. [`MetaError::NonFinite`] if a coordinate is not finite, and
    ///    [`MetaError::Unnormalised`] if `lse(l') != 0` within [`LSE_ZERO_TOL`].
    ///    Both are asserted although the convex-combination form makes them
    ///    unreachable from a valid state and valid evidence. The assertion costs
    ///    `K` comparisons; an `Err` path with no test is a path whose absence of a
    ///    test nobody would notice, so both variants are also triggered directly
    ///    (gate G1.11).
    ///
    /// Every check runs against a *candidate*, committed only if all pass. A
    /// refused epoch therefore leaves the belief, `R` and the log-normaliser
    /// exactly as they were.
    pub fn temper(
        &mut self,
        evidence: &LogEvidence<K>,
        lambda: f64,
        g_max: f64,
    ) -> Result<(), MetaError> {
        if lambda.is_nan() || !(0.0..=1.0).contains(&lambda) {
            return Err(MetaError::BadTempo);
        }
        if g_max.is_nan() || g_max < 0.0 {
            return Err(MetaError::BadEvidence);
        }

        let mut z = [0.0_f64; K];
        let g = evidence.as_slice();
        for i in 0..K {
            z[i] = (1.0 - lambda) * self.logits[i] + lambda * g[i];
        }

        let (posterior, log_z) = normalise(z)?;

        check_normalised(&posterior)?;

        // Thm 4.3's floor guard. Detection, never correction: a clamp here would
        // make a violation invisible to the audit (`Engineering.md` §2.1 item 3).
        if !band_ok(margin_of(&posterior), g_max) {
            return Err(MetaError::FloorViolated);
        }

        let tv = total_variation(&self.logits, &posterior);
        self.logits = posterior;
        self.revision += 1.0 - 2.0 * tv;
        self.log_normaliser += log_z;
        Ok(())
    }

    /// `D_t`, the log-odds margin of the two-hypothesis case.
    ///
    /// For `K = 2` this is `l_1 - l_0` exactly — `Papers.md` Prop 2.2 eq (2.2), the
    /// scalar whose recursion `D' = (1 - lambda) D + lambda c` drives Thm 4.3's
    /// floor, Thm 4.5's symmetry and Thm 7.12's AR(1) structure.
    ///
    /// For `K != 2` there is no two-hypothesis margin, so this returns the
    /// **spread** `max(l) - min(l)`. That is not a stand-in for a missing number:
    /// the spread is `d_H(l, 0)`, the log-ratio range Thm 2.5 contracts, and it
    /// contracts by `1 - lambda` under the same update. For `K = 1` it is `0`.
    ///
    /// Signed for `K = 2`, non-negative otherwise. Cannot panic for any `K`,
    /// including `K = 0` and `K = 1`.
    pub fn margin(&self) -> f64 {
        margin_of(&self.logits)
    }

    /// Thm 4.3's floor as a predicate: `D_t >= -g_max`.
    ///
    /// Pure and infallible. The *guard* is [`LogBelief::temper`], which refuses an
    /// epoch that would breach the band; a predicate alone could be ignored by a
    /// caller, a guard cannot.
    pub fn floor_ok(&self, g_max: f64) -> bool {
        band_ok(self.margin(), g_max)
    }

    /// `R_t` of `Papers.md` Def 4.1 — the quantity Thm 4.2 constrains.
    ///
    /// `R_{t+1} = R_t + 1 - 2 TV(B_{t+1}, B_t)`, `R_0 = 1`, so `R` decreases exactly
    /// to the extent the belief was revised and `sum_t TV_t = (T - (R_T - R_0))/2`
    /// holds by summation: exactly, at every `T`, not asymptotically (gate G1.5).
    /// Advanced only by [`LogBelief::temper`], only for an epoch it accepted.
    pub fn revision_total(&self) -> f64 {
        self.revision
    }

    /// The log-normaliser accumulator of `Engineering.md` §2.1 item 4:
    /// `sum_t ln Z_t` with `Z_t = sum_j exp(z_j - m_t)`.
    ///
    /// `0` for a constructed belief — a constructor performs no epoch — and
    /// advanced only in [`LogBelief::temper`]. `Z_t >= 1` always, since the maximal
    /// coordinate contributes `exp(0) = 1`, so every increment is `>= 0` and the
    /// accumulator is non-decreasing. It is the log mass the projection `N` removes
    /// at that epoch, which is why it is the natural companion of Prop 2.8's
    /// evidence-contrast bound rather than a second name for `revision_total`.
    pub fn log_normaliser_total(&self) -> f64 {
        self.log_normaliser
    }

    /// Cor 4.4: the exact saturation deficit `g_max (1 - lambda)^t`.
    ///
    /// Under constant maximal helpful contrast the margin obeys
    /// `D_t = G (1 - (1 - lambda)^t)`, so the deficit from saturation is
    /// `G (1 - lambda)^t` — strictly positive for every finite `t`. Saturation is an
    /// asymptote, never a state, and this function returns the exact distance to it.
    ///
    /// # Why `exp(t ln_1p(-lambda))` and never `powi`
    ///
    /// `Papers.md` Cor 4.4's verification record: "In IEEE-754 double precision the
    /// same quantity floats to exactly `1.0` at `t >= 1000` — this is **underflow of
    /// `(1-lambda)^t`, not an attainment of saturation**". The naive form
    /// `G * (1.0 - (1.0 - lambda).powi(t))` reports a full `G` of deficit at
    /// `t = 2000`, where the truth is `1.5892e-87 * G`: a silent factor of `10^86`,
    /// in the direction that makes the theorem look comfortably true everywhere
    /// while destroying the exact number the theorem is about.
    ///
    /// `ln_1p(-lambda)` is the accurate `ln(1 - lambda)` (no cancellation for small
    /// `lambda`), and `exp` of `t` copies of that logarithm *is* the product
    /// `prod_{s<t} (1 - lambda)` accumulated in log space. No intermediate can
    /// underflow: every partial quantity is a logarithm and the only `exp` is on the
    /// final value.
    ///
    /// The endpoints of the theorem's range are limits of the same formula rather
    /// than special cases: `lambda = 1` gives `0` (one epoch saturates),
    /// `lambda = 0` gives `g_max` (no epoch ever moves the belief).
    pub fn saturation_deficit(&self, g_max: f64, lambda: f64, t: u64) -> f64 {
        g_max * ((t as f64) * (-lambda).ln_1p()).exp()
    }

    /// The belief coordinates, borrowed immutably.
    pub fn as_slice(&self) -> &[f64; K] {
        &self.logits
    }
}

/// Thm 4.3's band `|D| <= g_max`, to the resolution of the quantities compared.
///
/// The *mathematics* is exact: Thm 4.3's proof is a convex-combination induction,
/// so `|D_{t+1}| <= max(|D_t|, |c_t|) <= g_max` for every legal epoch. The
/// *arithmetic* is not: `g_max` is a float representing `g_max (1 +/- u)` with
/// `u = f64::EPSILON/2`, `D` is a difference of two log-ratios carrying a few ulps
/// of its own magnitude, and one epoch is three rounded operations per coordinate.
/// An exact comparison therefore refuses legal epochs precisely when the invariant
/// is *attained* — measured in gate G1.6: an epoch accepted at
/// `|D|/g_max = 1 - 1.1e-16` is followed one epoch later by a refusal at
/// `1 + 1.1e-16`, i.e. by one ulp.
///
/// The allowance is `64 * EPSILON` relative to the larger of the two quantities:
/// the resolution of a quantity of size `g_max` in `f64`, times the small constant
/// count of rounded operations one epoch performs. It is computed here, nowhere
/// tuned, and it is the *same expression* for the guard inside [`LogBelief::temper`]
/// and for the read-only [`LogBelief::floor_ok`], so no caller can be shown a state
/// the guard would have refused.
pub(crate) fn band_ok(margin: f64, g_max: f64) -> bool {
    let scale = g_max.max(margin.abs());
    margin.abs() <= g_max + 64.0 * f64::EPSILON * scale
}

/// `D_t` for `K = 2`, the spread for every other `K`. See [`LogBelief::margin`].
fn margin_of<const K: usize>(l: &[f64; K]) -> f64 {
    if K == 2 {
        match (l.first(), l.get(1)) {
            (Some(&a), Some(&b)) => b - a,
            _ => 0.0,
        }
    } else {
        spread(l)
    }
}

/// `N(z) = z - logsumexp(z)`, returning the normalised vector and `ln Z`.
///
/// Evaluated in the order stated in the module documentation:
/// `m = max z`, `S = sum_j exp(z_j - m)`, `ln Z = ln S`, `out_i = (z_i - m) - ln Z`.
///
/// Two properties make this survive the whole certified domain:
///
/// * **The max shift.** `exp(800)` overflows to `inf` and `exp(-800)` underflows to
///   `0`, but `exp(z_j - m)` lies in `(0, 1]` with at least one entry exactly `1`,
///   so `S` is in `[1, K]` and `ln S` in `[0, ln K]` for any finite `z`.
/// * **The two-step subtraction.** `(z_i - m) - ln Z` instead of `z_i - (m + ln Z)`
///   keeps the low-order bits of `z_i - m` when `m` is large; see the module note.
///
/// `Z >= 1` always, hence `ln Z >= 0`, so the returned logarithm cannot be negative
/// through rounding.
fn normalise<const K: usize>(z: [f64; K]) -> Result<([f64; K], f64), MetaError> {
    if K == 0 {
        return Err(MetaError::NonFinite);
    }
    for &x in z.iter() {
        if !x.is_finite() {
            return Err(MetaError::NonFinite);
        }
    }
    let m = max_of(&z);
    let mut sum = 0.0_f64;
    for &x in z.iter() {
        sum += (x - m).exp();
    }
    if !(sum.is_finite() && sum > 0.0) {
        return Err(MetaError::NonFinite);
    }
    let log_z = sum.ln();
    let mut out = [0.0_f64; K];
    for i in 0..K {
        out[i] = (z[i] - m) - log_z;
    }
    Ok((out, log_z))
}

/// `max(z)`, or `-inf` for `K = 0` (which `normalise` refuses first).
fn max_of<const K: usize>(z: &[f64; K]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in z.iter() {
        if x > m {
            m = x;
        }
    }
    m
}

/// `max(l) - min(l)`: the log-ratio range `d_H(l, 0)`.
fn spread<const K: usize>(l: &[f64; K]) -> f64 {
    if K == 0 {
        return 0.0;
    }
    let mut hi = f64::NEG_INFINITY;
    let mut lo = f64::INFINITY;
    for &x in l.iter() {
        if x > hi {
            hi = x;
        }
        if x < lo {
            lo = x;
        }
    }
    hi - lo
}

/// `TV(p, q) = 1/2 sum_i |p_i - q_i|` for `p = exp(l)`, `q = exp(l')`.
///
/// `exp` cannot overflow here, and that follows from the constructor invariant
/// rather than from trusting the inputs: a normalised state satisfies
/// `sum_i exp(l_i) = 1`, which forces `max_i l_i = -ln Z <= 0`, so every coordinate
/// is `<= 0` and `exp(l_i)` lies in `(0, 1]`. A distant coordinate may underflow to
/// `0.0`, which is the right value to the accuracy `TV` needs, because that
/// coordinate's probability is genuinely below `1e-308`. No clamp is applied to any
/// state; the only bound used is the mathematical one, `TV in [0, 1]`.
fn total_variation<const K: usize>(l: &[f64; K], l_next: &[f64; K]) -> f64 {
    let mut tv = 0.0_f64;
    for i in 0..K {
        tv += (l[i].exp() - l_next[i].exp()).abs();
    }
    0.5 * tv
}
