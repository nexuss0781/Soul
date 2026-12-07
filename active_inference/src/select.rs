//! **C5 `PolicySelection`** — precision-weighted softmax over policies and the action marginal.
//!
//! Given a candidate set of policies $\Pi$ (produced by **C8 `CandidateGenerator`**),
//! their expected free energies $G(\pi)$ (the output of **C4 `ExpectedFreeEnergy`**),
//! the habit prior $\ln p(\pi)$ (factor $E$ of **C1 `GenerativeModel`**), and the affective
//! precision $\gamma$ (the valence-modulated inverse temperature of **C6 `EmotionEngine`**),
//! this module builds the Gibbs (softmax) **policy posterior**
//!
//! $$q(\pi) = \mathrm{softmax}\big(E - \gamma\,G(\pi)\big)
//!   = \frac{p(\pi)\,e^{-\gamma G(\pi)}}{\sum_{\pi'} p(\pi')\,e^{-\gamma G(\pi')}},$$
//!
//! (`paper.md` §7, Eq. (5)) and **marginalises the first action** to a single action
//! distribution,
//!
//! $$p(a) = \sum_{\pi\in\Pi,\;\pi_1=a} q(\pi),$$
//!
//! (`paper.md` §11 steps 5–6; `verify/verify_engine.py` `marginal_action`). The selected
//! action is drawn from $p(a)$ (or taken as its mode), closing the active-inference control
//! loop.
//!
//! # Theorem 5 (Habit-Compensated Precision Selection, `paper.md` §7)
//!
//! Let $G_* = \min_\pi G(\pi)$, $\mathcal{M} = \{\pi : G(\pi) = G_*\}$ the minimum set,
//! and $\pi_* \in \mathcal{M}$ the most habitual minimiser
//! ($E_{\pi_*} = \max_{\pi \in \mathcal{M}} E_\pi$). Define the **habit-compensated
//! precision threshold**
//!
//! $$\gamma_{\mathrm{thr}} := \max\!\left(0,\; \max_{\pi:\,G(\pi)>G_*}
//!   \frac{E_\pi - E_{\pi_*}}{G(\pi) - G_*}\right).$$
//!
//! 1. *(Habit limit)* $q(\pi) \to p(\pi)$ as $\gamma\to 0$ — pure habit, no planning drive.
//! 2. *(Sharp limit)* as $\gamma\to+\infty$, $q$ concentrates on $\mathcal{M}$ with the
//!    residual habit weights $q(\pi) \to p(\pi)/\sum_{\pi'\in\mathcal{M}} p(\pi')$;
//!    $q \to \delta_{\pi_*}$ **iff** $\mathcal{M}$ is a singleton (unique minimum).
//! 3. *(Exact finite-precision mode)* for every $\gamma > \gamma_{\mathrm{thr}}$ every mode
//!    of $q$ lies in $\mathcal{M}$; for every $0 \le \gamma < \gamma_{\mathrm{thr}}$ **no**
//!    mode of $q$ lies in $\mathcal{M}$. With a uniform habit $\gamma_{\mathrm{thr}} = 0$ and
//!    every $\gamma>0$ selects a minimum-$G$ policy — the classical claim is exactly the
//!    uniform-habit corollary, and it fails under a nonuniform habit precisely when
//!    $\gamma < \gamma_{\mathrm{thr}}$ (`paper.md` §D).
//! 4. *(Quantitative concentration)* for every $\gamma>0$,
//!    $q(\pi_*) \ge \big[1 + \sum_{\pi\ne\pi_*}
//!    e^{(E_\pi - E_{\pi_*}) - \gamma(G(\pi) - G_*)}\big]^{-1}$, each summand tending to $0$
//!    as $\gamma\to+\infty$ — a finite-$\gamma$ certificate of part 2.
//!
//! Parts 1–4 are audited at runtime (see [`PolicyPosterior::is_concentrated_on_argmin`],
//! [`PolicyPosterior::recovers_habit`], [`PolicyPosterior::argmax_is_argmin_of_g`],
//! [`PolicyPosterior::habit_threshold`], [`PolicyPosterior::theorem_5_holds`]) and locked as
//! regression tests in `tests/c5_policy_selection.rs` (§D) and `tests/verify.rs` (§D).
//!
//! # Numerical contract (`paper.md` §2)
//!
//! The softmax is evaluated in log-space via [`crate::model::math::log_softmax`], never by
//! exponentiating raw scores. The expected free-energy terms are translated by their minimum
//! before scaling by $\gamma$ so that even $\gamma\to+\infty$ resolves to a clean point-mass
//! on the argmin-$G$ policies with **no `+Inf − +Inf` cancellation**: a non-finite intermediate
//! is always an explicit [`SelectionError::NonFinite`], never a silent `NaN` (`paper.md` §13.2).
//!
//! # Complexity (`paper.md` §7, §10)
//!
//! $\mathcal{O}(|\Pi|)$ for the softmax and $\mathcal{O}(|\Pi|\,N_U)$ for the action marginal,
//! $\mathcal{O}(|\Pi|)$ working space. With the candidate count capped at $K=\mathcal{O}(1)$ by
//! the beam search (C8), the per-decision cost is $\mathcal{O}(N_U)\subset\mathcal{O}(n)$.
//!
//! # Module map
//!
//! - [`select`] / [`PolicySelector::select`] — the literal C5 selection:
//!   `(policy posterior, action marginal)`.
//! - [`PolicyPosterior`] — the posterior $q(\pi)$ plus its derived statistics (expected $G$,
//!   entropy) and Theorem-5 audit flags.
//! - [`PolicySelector`] — reusable selection context bound to a model + candidate set $\Pi$
//!   (amortises policy validation and habit-logit precomputation across many decisions).
//! - [`select_catalog`] — the `ENGINEERING.md` §3 C5 literal `(SparseVec, Vec<Prob>)` entry,
//!   evaluated over an explicit candidate set $\Pi$.
//! - [`SelectionOptions`], [`SelectionReport`] — optional precision guard and a self-auditing
//!   one-shot report.
//!
//! # Engine interface note (disciplined deviation from `ENGINEERING.md` §3)
//!
//! The `ENGINEERING.md` sketch `select(model, gammas, g, habit)` omits the candidate set
//! $\Pi$. But the action marginal requires each candidate's *first* action (`paper.md` §11 step 6),
//! which is unavailable from the habit prior alone. Every production entry here therefore takes
//! the explicit candidate set $\Pi$ (`&[Policy]`); the exact `(SparseVec, Vec<Prob>)` return
//! shape is preserved by [`select_catalog`].

use std::error::Error;
use std::fmt;

use crate::model::error::ModelError;
use crate::model::math::softmax;
use crate::model::{Action, GenerativeModel, Policy, Prob, SparseVec};

/// Result alias for **C5 `PolicySelection`** operations.
pub type SelectionResult<T> = Result<T, SelectionError>;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Exhaustive algebraic error type for **C5 `PolicySelection`**.
///
/// Every invalid precision, non-finite score, length mismatch, or empty candidate set is an
/// explicit typed error — never a silent `NaN` (`paper.md` §13.2). Model failures surface through
/// [`SelectionError::Model`].
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionError {
    /// A C1 generative-model / policy-validation failure.
    Model(ModelError),
    /// The candidate policy set $\Pi$ (or the supplied gamma list) is empty.
    EmptyPolicySet,
    /// A scalar precision $\gamma$ was supplied as a negative value.
    NegativePrecision {
        /// The offending (non-finite or negative) precision.
        gamma: Prob,
    },
    /// A non-finite quantity arose (habit logit, expected free energy, or precision).
    NonFinite {
        /// Which quantity became non-finite.
        quantity: &'static str,
        /// The offending value.
        value: Prob,
    },
    /// The expected-free-energy vector, habit-logit vector, and candidate set disagree on length.
    InconsistentLengths {
        /// Calling context.
        context: &'static str,
        /// Length of the habit-logit vector.
        habit: usize,
        /// Length of the expected-free-energy vector.
        g: usize,
        /// Number of candidate policies.
        candidates: usize,
    },
    /// Two cardinalities that must agree did not.
    DimensionMismatch {
        /// Calling context.
        context: &'static str,
        /// Expected cardinality.
        expected: usize,
        /// Actual cardinality.
        actual: usize,
    },
}

impl fmt::Display for SelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(err) => write!(f, "policy selection: {err}"),
            Self::EmptyPolicySet => {
                write!(
                    f,
                    "policy selection: candidate policy set (or gamma list) is empty"
                )
            }
            Self::NegativePrecision { gamma } => {
                write!(
                    f,
                    "policy selection: precision gamma must be >= 0, got {gamma}"
                )
            }
            Self::NonFinite { quantity, value } => {
                write!(f, "policy selection: non-finite {quantity} = {value}")
            }
            Self::InconsistentLengths {
                context,
                habit,
                g,
                candidates,
            } => write!(
                f,
                "policy selection: {context}: length mismatch (habit = {habit}, G = {g}, candidates = {candidates})"
            ),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "policy selection: {context}: dimension mismatch (expected {expected}, got {actual})"
            ),
        }
    }
}

impl Error for SelectionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ModelError> for SelectionError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Selection options (`ENGINEERING.md` §3 C5). All fields are private so every instance is valid
/// by construction; the default reproduces `paper.md` Eq. (5) **bit-faithfully** (no gamma cap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionOptions {
    /// Optional upper bound on the operative precision $\gamma$.
    ///
    /// When `Some(cap)`, any $\gamma > \text{cap}$ is clamped to `cap` before the softmax. This
    /// guards real-time loops against pathological over-commitment while preserving the exact
    /// Eq. (5) semantics for $\gamma \le \text{cap}$. Default: `None` (no clamp — exact
    /// Theorem 5 limits, including $\gamma\to+\infty$).
    max_gamma: Option<Prob>,
}

impl Default for SelectionOptions {
    fn default() -> Self {
        Self::exact()
    }
}

impl SelectionOptions {
    /// The canonical Eq. (5) selection: no precision clamp, exact Theorem 5 limits.
    pub const fn exact() -> Self {
        Self { max_gamma: None }
    }

    /// Enables an upper bound `cap >= 0` on the operative precision $\gamma$.
    ///
    /// # Errors
    ///
    /// [`SelectionError::NonFinite`] if `cap` is not finite; [`SelectionError::NegativePrecision`]
    /// if `cap < 0`.
    pub fn with_max_gamma(mut self, cap: Prob) -> SelectionResult<Self> {
        if !cap.is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "max_gamma",
                value: cap,
            });
        }
        if cap < 0.0 {
            return Err(SelectionError::NegativePrecision { gamma: cap });
        }
        self.max_gamma = Some(cap);
        Ok(self)
    }

    /// Whether an upper precision bound is active.
    #[inline]
    pub fn has_max_gamma(&self) -> bool {
        self.max_gamma.is_some()
    }

    /// The configured upper precision bound, if any.
    #[inline]
    pub fn max_gamma(&self) -> Option<Prob> {
        self.max_gamma
    }

    /// Applies the clamp to `gamma` (identity when no bound is configured).
    #[inline]
    fn clamp(&self, gamma: Prob) -> Prob {
        match self.max_gamma {
            Some(cap) if gamma > cap => cap,
            _ => gamma,
        }
    }
}

// ---------------------------------------------------------------------------
// Precision-weighted softmax kernel
// ---------------------------------------------------------------------------

/// Numerically stable precision-weighted Gibbs posterior $q(\pi)=\mathrm{softmax}(E-\gamma G)$
/// in log-space.
///
/// Returns `(masses over K, raw logits E - gamma*G over K)`. The expected free energies are
/// shifted by their own minimum before scaling by $\gamma$ so that even $\gamma\to+\infty$
/// resolves to a clean point-mass on the argmin-$G$ policies with no `+Inf − +Inf` cancellation.
/// A `gamma` of exactly `0` reproduces the habit prior (Theorem 5 part 1, exact limit).
///
/// # Errors
///
/// [`SelectionError::EmptyPolicySet`] for an empty candidate set; [`SelectionError::NonFinite`]
/// for a non-finite precision, habit logit, or expected free energy; [`SelectionError::NegativePrecision`]
/// for a negative $\gamma$; [`SelectionError::InconsistentLengths`] if `g.len() != habit_logits.len()`.
fn softmax_posterior(
    habit_logits: &[Prob],
    gamma: Prob,
    g: &[Prob],
    options: &SelectionOptions,
) -> SelectionResult<(Vec<Prob>, Vec<Prob>)> {
    let k = habit_logits.len();
    if k == 0 {
        return Err(SelectionError::EmptyPolicySet);
    }
    if g.len() != k {
        return Err(SelectionError::InconsistentLengths {
            context: "softmax_posterior",
            habit: k,
            g: g.len(),
            candidates: k,
        });
    }
    if !gamma.is_finite() {
        return Err(SelectionError::NonFinite {
            quantity: "gamma",
            value: gamma,
        });
    }
    if gamma < 0.0 {
        return Err(SelectionError::NegativePrecision { gamma });
    }
    for (i, &h) in habit_logits.iter().enumerate() {
        if !h.is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "habit logit",
                value: h,
            });
        }
        let gi = g[i];
        if !gi.is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "expected free energy",
                value: gi,
            });
        }
    }

    let gamma = options.clamp(gamma);
    // Stabilise: subtract min G before scaling by gamma (constant shift cancels in softmax).
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    let mut logits = Vec::with_capacity(k);
    for (i, &h) in habit_logits.iter().enumerate() {
        // shift >= 0 and finite; gamma*shift is >= 0 and finite-or(+Inf).
        // h is finite, so h - (+Inf) = -Inf (never Inf-Inf) -> safe in softmax.
        let shift = g[i] - g_min;
        logits.push(h - gamma * shift);
    }
    let mass = softmax("PolicySelection::softmax_posterior", &logits)?;
    Ok((mass, logits))
}

/// Indices of the minimum-$G$ policies (within a tolerant epsilon), for the $\gamma\to\infty$ limit.
fn argmin_indices(g: &[Prob]) -> Vec<usize> {
    if g.is_empty() {
        return Vec::new();
    }
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    let tol = g_min.abs() * 1e-9 + 1e-12;
    g.iter()
        .enumerate()
        .filter(|&(_, v)| (v - g_min).abs() <= tol)
        .map(|(i, _)| i)
        .collect()
}

/// Indices of the minimum-$G$ policies (within a tolerant epsilon), for the $\gamma\to\infty$ limit.
fn argmin_indices_tolerant(g: &[Prob], tol: Prob) -> Vec<usize> {
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    g.iter()
        .enumerate()
        .filter(|&(_, v)| (v - g_min).abs() <= tol)
        .map(|(i, _)| i)
        .collect()
}

/// **Theorem 5 habit-compensated precision threshold** $\gamma_{\mathrm{thr}}$
/// (`paper.md` §7): the exact precision above which every mode of
/// $q=\mathrm{softmax}(E-\gamma G)$ is a minimum-$G$ policy, and below which none is.
///
/// With $G_*=\min_\pi G(\pi)$ and $\pi_*\in\arg\min G$ the most habitual minimiser,
/// $$\gamma_{\mathrm{thr}} = \max\Big(0,\ \max_{\pi:\,G(\pi)>G_*}
///   \tfrac{E_\pi-E_{\pi_*}}{G(\pi)-G_*}\Big).$$
/// A uniform habit gives $\gamma_{\mathrm{thr}}=0$ (the classical uniform-habit corollary);
/// a strong nonuniform habit raises it, and $0<\gamma<\gamma_{\mathrm{thr}}$ is exactly the
/// regime where habit overrides $G$ at finite precision (§D).
///
/// # Errors
///
/// [`SelectionError::EmptyPolicySet`] for an empty candidate set;
/// [`SelectionError::InconsistentLengths`] if `g.len() != habit_logits.len()`;
/// [`SelectionError::NonFinite`] for a non-finite habit logit or expected free energy.
pub fn habit_threshold(g: &[Prob], habit_logits: &[Prob]) -> SelectionResult<Prob> {
    let k = habit_logits.len();
    if k == 0 {
        return Err(SelectionError::EmptyPolicySet);
    }
    if g.len() != k {
        return Err(SelectionError::InconsistentLengths {
            context: "habit_threshold",
            habit: k,
            g: g.len(),
            candidates: k,
        });
    }
    for (i, &h) in habit_logits.iter().enumerate() {
        if !h.is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "habit logit",
                value: h,
            });
        }
        if !g[i].is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "expected free energy",
                value: g[i],
            });
        }
    }
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    let tol = g_min.abs() * 1e-9 + 1e-12;
    // pi*: most habitual minimiser (lowest index on ties).
    let mins = argmin_indices_tolerant(g, tol);
    let mut star = mins[0];
    for &i in mins.iter().skip(1) {
        if habit_logits[i] > habit_logits[star] {
            star = i;
        }
    }
    // gamma_thr = max over non-minimisers of the habit/G trade-off ratio, clipped at 0.
    let mut thr = 0.0;
    for (i, &gi) in g.iter().enumerate() {
        if gi > g_min + tol {
            let ratio = (habit_logits[i] - habit_logits[star]) / (gi - g_min);
            if ratio > thr {
                thr = ratio;
            }
        }
    }
    Ok(thr)
}

/// Converts a normalised habit prior distribution $p(\pi)$ (as a [`SparseVec`]) into the
/// logits $E = \ln p(\pi)$ (`paper.md` §7, Eq. (5)). A zero prior entry becomes $-\infty$
/// (that candidate is excluded from the posterior). The dimension must equal the candidate count.
///
/// # Errors
///
/// [`SelectionError::DimensionMismatch`] if `habit.dimension() != k`.
fn habit_to_logits(habit: &SparseVec, k: usize) -> SelectionResult<Vec<Prob>> {
    if habit.dimension() != k {
        return Err(SelectionError::DimensionMismatch {
            context: "habit_to_logits",
            expected: k,
            actual: habit.dimension(),
        });
    }
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        out.push(habit.log_prob(i));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PolicyPosterior
// ---------------------------------------------------------------------------

/// The precision-weighted policy posterior $q(\pi) = \mathrm{softmax}(E - \gamma G)$
/// (`paper.md` §7, Eq. (5)), together with the quantities the emotion engine (C6) and the action
/// marginal (this module) consume.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyPosterior {
    /// The operative precision (inverse temperature) $\gamma$ used for this posterior.
    pub gamma: Prob,
    /// Number of candidate policies $|\Pi| = K$.
    pub candidates: usize,
    /// Expected free energies $G(\pi)$ over $\Pi$ (the reference scores).
    pub g: Vec<Prob>,
    /// Habit logits $E_\pi = \ln p(\pi)$ over $\Pi$ (the C1 factor $E$; finite by the C5
    /// numerical contract, so every candidate is *accessible*).
    pub habit: Vec<Prob>,
    /// Raw softmax logits $E_\pi - \gamma\,G(\pi)$ (pre-normalisation; may contain $-\infty$
    /// when the posterior saturates under $\gamma\to+\infty$).
    pub logits: Vec<Prob>,
    /// The posterior distribution $q(\pi)$, a [`SparseVec`] over $0..K$.
    pub mass: SparseVec,
    /// Expected free energy under the posterior,
    /// $\phi(\gamma)=\mathbb{E}_{q}\left[G\right]=\sum_\pi q(\pi)\,G(\pi)$ — the inner term of the
    /// affective charge (C6, `paper.md` Eq. (6)).
    pub expected_g: Prob,
    /// Shannon entropy $H(q) \ge 0$.
    pub entropy: Prob,
}

impl PolicyPosterior {
    /// Builds a posterior record from its parts, computing `expected_g` and `entropy`.
    fn new(
        gamma: Prob,
        g: Vec<Prob>,
        habit: Vec<Prob>,
        logits: Vec<Prob>,
        mass: SparseVec,
    ) -> Self {
        // Compensated expected-G (matches the emotion-engine inner product exactly).
        let mut acc = 0.0_f64;
        let mut comp = 0.0_f64;
        for (i, q) in mass.iter() {
            let term = q * g[i];
            let t = acc + term;
            if acc.abs() >= term.abs() {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
            acc = t;
        }
        let expected_g = acc + comp;
        Self {
            gamma,
            candidates: g.len(),
            g,
            habit,
            logits,
            expected_g,
            entropy: mass.entropy(),
            mass,
        }
    }

    /// The mode $(\pi_\text{best}, q(\pi_\text{best}))$ of the posterior (lowest index on ties).
    #[inline]
    pub fn argmax(&self) -> (usize, Prob) {
        self.mass.argmax()
    }

    /// Index of a minimum-expected-free-energy policy $\pi_*$ (lowest index on ties).
    #[inline]
    pub fn argmin_g(&self) -> usize {
        argmin_indices(&self.g).into_iter().next().unwrap_or(0)
    }

    /// Expected free energy under the posterior, $\mathbb{E}_q\!\left[G\right]$ (`paper.md` Eq. (6)).
    #[inline]
    pub fn expected_g(&self) -> Prob {
        self.expected_g
    }

    /// Shannon entropy $H(q)$ of the posterior.
    #[inline]
    pub fn entropy(&self) -> Prob {
        self.entropy
    }

    /// Posterior mass on the minimum-$G$ policy $\pi_*$.
    #[inline]
    pub fn mass_on_argmin(&self) -> Prob {
        self.mass.prob(self.argmin_g())
    }

    /// **Theorem 5 part-2 audit.** Whether the posterior is (numerically) concentrated on the
    /// set of minimum-$G$ policies, i.e. $\gamma\to+\infty$ selects the objective minimiser
    /// set (`paper.md` §D). True iff the argmin set carries (essentially) all posterior mass.
    #[inline]
    pub fn is_concentrated_on_argmin(&self) -> bool {
        let mins = argmin_indices(&self.g);
        if mins.is_empty() {
            return false;
        }
        let total: Prob = mins.iter().map(|&i| self.mass.prob(i)).sum();
        (total - 1.0).abs() < 1e-9
    }

    /// **Theorem 5 part-1 audit.** Total-variation distance between this posterior and the
    /// habit prior $p(\pi)=\mathrm{softmax}(E)$. Small $\iff \gamma\to 0$ recovers pure habit
    /// (`paper.md` §D). Requires `habit_prior` to live on the same $K$ candidates.
    ///
    /// # Errors
    ///
    /// [`SelectionError::DimensionMismatch`] if `habit_prior.dimension() != self.candidates`.
    pub fn recovers_habit(&self, habit_prior: &SparseVec) -> SelectionResult<Prob> {
        if habit_prior.dimension() != self.candidates {
            return Err(SelectionError::DimensionMismatch {
                context: "recovers_habit",
                expected: self.candidates,
                actual: habit_prior.dimension(),
            });
        }
        Ok(0.5 * self.mass.l1_distance(habit_prior).unwrap_or(Prob::INFINITY))
    }

    /// **Theorem 5 mode audit.** Whether $\arg\max_\pi q(\pi)$ is a minimiser of $G$
    /// (`paper.md` §7, part 3). The corrected Theorem 5 guarantees this **iff**
    /// $\gamma \ge \gamma_{\mathrm{thr}}$ (see [`Self::habit_threshold`],
    /// [`Self::theorem_5_holds`]); under a uniform habit $\gamma_{\mathrm{thr}} = 0$, so it
    /// holds for every $\gamma>0$ — the classical claim is the uniform-habit corollary.
    #[inline]
    pub fn argmax_is_argmin_of_g(&self) -> bool {
        let (best, _) = self.argmax();
        let g_min = self.g.iter().copied().fold(Prob::INFINITY, Prob::min);
        (self.g[best] - g_min).abs() < 1e-9
    }

    /// **Theorem 5 habit-compensated precision threshold** $\gamma_{\mathrm{thr}}$ for this
    /// posterior's $(G, E)$ (exact finite-precision mode boundary, `paper.md` §7 part 3).
    ///
    /// # Errors
    ///
    /// As the free [`habit_threshold`] function (cannot fail for a well-formed posterior).
    pub fn habit_threshold(&self) -> SelectionResult<Prob> {
        habit_threshold(&self.g, &self.habit)
    }

    /// **Theorem 5 part-3 audit** — the corrected per-precision guarantee at the operative
    /// `gamma`: for $\gamma > \gamma_{\mathrm{thr}}$ every mode of $q$ is a minimiser of $G$;
    /// for $0 \le \gamma < \gamma_{\mathrm{thr}}$ no mode is; at the boundary
    /// ($|\gamma-\gamma_{\mathrm{thr}}|$ within tolerance) $\pi_*$ remains a mode and ties are
    /// unresolved, so the audit reports `true` without claiming a strict separation.
    /// $\gamma=0$ recovers the habit prior (audited by [`Self::recovers_habit`]).
    ///
    /// # Errors
    ///
    /// As [`Self::habit_threshold`].
    pub fn theorem_5_holds(&self) -> SelectionResult<bool> {
        let thr = self.habit_threshold()?;
        let eps = 1e-12 * (1.0 + thr);
        let mode_is_minimiser = self.argmax_is_argmin_of_g();
        if self.gamma > thr + eps {
            Ok(mode_is_minimiser)
        } else if self.gamma < thr - eps {
            Ok(!mode_is_minimiser)
        } else {
            Ok(true)
        }
    }

    /// **Theorem 5 part-4 audit** — the quantitative concentration bound
    /// $q(\pi_*) \ge [1 + \sum_{\pi\ne\pi_*} e^{(E_\pi-E_{\pi_*})-\gamma(G(\pi)-G_*)}]^{-1}$
    /// at the operative `gamma` (holds for every $\gamma>0$; `paper.md` §7 part 4).
    ///
    /// # Errors
    ///
    /// As [`Self::habit_threshold`].
    pub fn concentration_bound_holds(&self) -> SelectionResult<bool> {
        if self.gamma <= 0.0 {
            // The bound is stated for gamma > 0; at gamma = 0 it degenerates to habit mass.
            return Ok(true);
        }
        let g_min = self.g.iter().copied().fold(Prob::INFINITY, Prob::min);
        let tol = g_min.abs() * 1e-9 + 1e-12;
        let mins = argmin_indices_tolerant(&self.g, tol);
        // pi*: most habitual minimiser (same tie-break as habit_threshold).
        let mut star = mins[0];
        for &i in mins.iter().skip(1) {
            if self.habit[i] > self.habit[star] {
                star = i;
            }
        }
        let mut inv = 1.0;
        for (i, &gi) in self.g.iter().enumerate() {
            if i == star {
                continue;
            }
            let expo = (self.habit[i] - self.habit[star]) - self.gamma * (gi - self.g[star]);
            // Guard: exp of a huge positive number can only weaken the claimed bound if the
            // mode is not pi*; the identity below is exact, so just evaluate it.
            inv += expo.exp();
        }
        let bound = 1.0 / inv;
        Ok(self.mass.prob(star) + 1e-9 >= bound)
    }

    /// **Theorem 5 audit bundle** — `true` when the corrected Theorem 5 holds at the
    /// operative precision: the mode/threshold equivalence (part 3) and, for $\gamma>0$,
    /// the quantitative concentration bound (part 4). The two limit statements
    /// (habit limit, sharp limit) are audited separately by [`Self::recovers_habit`] and
    /// [`PolicySelector::limit_gamma_infinity`] / [`PolicySelector::limit_gamma_zero`].
    ///
    /// Returns `false` (rather than a typed error) if the posterior record was malformed
    /// by an external struct-literal construction; every posterior built through
    /// [`PolicySelector`] validates.
    pub fn satisfies_theorem_5(&self) -> bool {
        self.theorem_5_holds().unwrap_or(false) && self.concentration_bound_holds().unwrap_or(false)
    }
}

// ---------------------------------------------------------------------------
// PolicySelector
// ---------------------------------------------------------------------------

/// Reusable **C5 `PolicySelection`** context bound to a read-only generative model and a fixed
/// candidate set $\Pi$ of policies (`paper.md` §7, §11).
///
/// Construction validates every candidate against the model's action space and precomputes the
/// factorised per-candidate habit logits $\ln p(\pi)=\sum_\tau \ln p_U(a_\tau)$ (factor $E$,
/// `paper.md` §3), so repeated selections within a decision episode pay only $\mathcal{O}(|\Pi|)$
/// per call. Not `Sync` by design (holds the candidate vector); build one per thread.
#[derive(Clone, Debug)]
pub struct PolicySelector<'m, M: GenerativeModel + ?Sized> {
    /// The bound generative model (read-only).
    model: &'m M,
    /// Candidate policy set $\Pi$ (usually from C8 `CandidateGenerator`).
    candidates: Vec<Policy>,
    /// Action cardinality $N_U$.
    n_actions: usize,
    /// Precomputed factorised habit logits $\ln p(\pi)$ per candidate (override-able per call).
    habit_logits: Vec<Prob>,
    /// Selection options (e.g. an optional precision clamp).
    options: SelectionOptions,
}

impl<'m, M: GenerativeModel + ?Sized> PolicySelector<'m, M> {
    /// Builds a selector for `candidates` over `model`, validating every policy and precomputing
    /// factorised habit logits.
    ///
    /// # Errors
    ///
    /// [`SelectionError::EmptyPolicySet`] for an empty candidate set; [`SelectionError::Model`]
    /// for a zero action space or an out-of-range action in a candidate.
    pub fn new(model: &'m M, candidates: Vec<Policy>) -> SelectionResult<Self> {
        let n_actions = model.n_actions();
        if n_actions == 0 {
            return Err(SelectionError::Model(ModelError::ZeroDimension {
                context: "PolicySelector::n_actions",
            }));
        }
        if candidates.is_empty() {
            return Err(SelectionError::EmptyPolicySet);
        }
        for pi in &candidates {
            pi.validate(n_actions).map_err(SelectionError::Model)?;
        }
        let action_log_probs = model.action_habit_log_probs();
        let habit_logits: Vec<Prob> = candidates
            .iter()
            .map(|pi| {
                pi.steps()
                    .iter()
                    .map(|&u| action_log_probs[u])
                    .sum::<Prob>()
            })
            .collect();
        Ok(Self {
            model,
            candidates,
            n_actions,
            habit_logits,
            options: SelectionOptions::exact(),
        })
    }

    /// Attaches `options` (e.g. an upper precision clamp) to this selector, returning the
    /// modified selector. All subsequent [`Self::posterior`] / [`Self::select`] calls honour it.
    #[inline]
    pub fn with_options(mut self, options: SelectionOptions) -> Self {
        self.options = options;
        self
    }

    /// The attached [`SelectionOptions`].
    #[inline]
    pub fn options(&self) -> &SelectionOptions {
        &self.options
    }

    /// The bound generative model.
    #[inline]
    pub fn model(&self) -> &'m M {
        self.model
    }

    /// The candidate policy set $\Pi$.
    #[inline]
    pub fn candidates(&self) -> &[Policy] {
        &self.candidates
    }

    /// Action cardinality $N_U$.
    #[inline]
    pub fn n_actions(&self) -> usize {
        self.n_actions
    }

    /// Precomputed factorised habit logits $\ln p(\pi)$ for the candidate set.
    #[inline]
    pub fn habits(&self) -> &[Prob] {
        &self.habit_logits
    }

    /// Validates that `g` and `habit_logits` are consistent with the candidate set and finite.
    fn check_inputs(&self, g: &[Prob], habit_logits: &[Prob]) -> SelectionResult<()> {
        if g.len() != self.candidates.len() || habit_logits.len() != self.candidates.len() {
            return Err(SelectionError::InconsistentLengths {
                context: "PolicySelector",
                habit: habit_logits.len(),
                g: g.len(),
                candidates: self.candidates.len(),
            });
        }
        for &gi in g {
            if !gi.is_finite() {
                return Err(SelectionError::NonFinite {
                    quantity: "expected free energy",
                    value: gi,
                });
            }
        }
        for &h in habit_logits {
            if !h.is_finite() {
                return Err(SelectionError::NonFinite {
                    quantity: "habit logit",
                    value: h,
                });
            }
        }
        Ok(())
    }

    /// Builds the policy posterior $q(\pi)=\mathrm{softmax}(E-\gamma G)$ at precision `gamma`
    /// (`paper.md` §7, Eq. (5)).
    ///
    /// # Errors
    ///
    /// [`SelectionError::NonFinite`] / [`SelectionError::NegativePrecision`] for an invalid
    /// `gamma`; [`SelectionError::InconsistentLengths`] / [`SelectionError::NonFinite`] for
    /// inconsistent or non-finite `g` / `habit_logits` (also checked here for fast fail).
    pub fn posterior(
        &self,
        gamma: Prob,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> SelectionResult<PolicyPosterior> {
        self.check_inputs(g, habit_logits)?;
        if !gamma.is_finite() {
            return Err(SelectionError::NonFinite {
                quantity: "gamma",
                value: gamma,
            });
        }
        if gamma < 0.0 {
            return Err(SelectionError::NegativePrecision { gamma });
        }
        let (mass, logits) = softmax_posterior(habit_logits, gamma, g, &self.options)?;
        let (mass, _) =
            SparseVec::from_unnormalized_pairs(self.candidates.len(), indexed_pairs(&mass))?;
        Ok(PolicyPosterior::new(
            gamma,
            g.to_vec(),
            habit_logits.to_vec(),
            logits,
            mass,
        ))
    }

    /// Builds the policy posterior at **every** supplied precision (`gammas`), e.g. the inferred
    /// and expected precisions $(\hat\gamma, \bar\gamma)$ consumed by the emotion engine (C6,
    /// `paper.md` Eq. (5)–(6)). Results are returned in input order.
    ///
    /// # Errors
    ///
    /// [`SelectionError::EmptyPolicySet`] for an empty `gammas`; otherwise as [`Self::posterior`].
    pub fn posteriors(
        &self,
        gammas: &[Prob],
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> SelectionResult<Vec<PolicyPosterior>> {
        if gammas.is_empty() {
            return Err(SelectionError::EmptyPolicySet);
        }
        self.check_inputs(g, habit_logits)?;
        gammas
            .iter()
            .map(|&gamma| self.posterior(gamma, g, habit_logits))
            .collect()
    }

    /// Marginalises the first action of every candidate to the action distribution
    /// $p(a)=\sum_{\pi_1=a} q(\pi)$ (`paper.md` §11 step 6). $\mathcal{O}(|\Pi| N_U)$, sums to 1.
    ///
    /// # Errors
    ///
    /// [`SelectionError::Model`] if a candidate's first action is out of range (should not occur
    /// after construction-time validation).
    pub fn action_marginal(&self, posterior: &PolicyPosterior) -> SelectionResult<SparseVec> {
        if posterior.mass.dimension() != self.candidates.len() {
            return Err(SelectionError::DimensionMismatch {
                context: "action_marginal",
                expected: self.candidates.len(),
                actual: posterior.mass.dimension(),
            });
        }
        let mut pairs = Vec::with_capacity(self.candidates.len());
        for (i, q) in posterior.mass.iter() {
            let a = self
                .candidates
                .get(i)
                .and_then(Policy::first_action)
                .ok_or(SelectionError::Model(ModelError::IndexOutOfBounds {
                    context: "PolicySelector::action_marginal(first action)",
                    index: i,
                    bound: self.n_actions,
                }))?;
            pairs.push((a, q));
        }
        let (marginal, _) = SparseVec::from_unnormalized_pairs(self.n_actions, pairs)?;
        Ok(marginal)
    }

    /// The literal C5 selection: the policy posterior and the action marginal at `gamma`
    /// (`paper.md` §11 steps 5–6).
    ///
    /// # Errors
    ///
    /// As [`Self::posterior`] and [`Self::action_marginal`].
    pub fn select(
        &self,
        gamma: Prob,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> SelectionResult<(PolicyPosterior, SparseVec)> {
        let posterior = self.posterior(gamma, g, habit_logits)?;
        let marginal = self.action_marginal(&posterior)?;
        Ok((posterior, marginal))
    }

    /// A self-auditing one-shot report: posterior, action marginal, and the three Theorem-5 flags.
    ///
    /// # Errors
    ///
    /// As [`Self::select`].
    pub fn report(
        &self,
        gamma: Prob,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> SelectionResult<SelectionReport> {
        let (posterior, action_marginal) = self.select(gamma, g, habit_logits)?;
        let argmin_g_index = posterior.argmin_g();
        let habit_prior = SparseVec::from_logits(habit_logits)?;
        let tv_to_habit = posterior.recovers_habit(&habit_prior)?;
        let concentrated_on_argmin = posterior.is_concentrated_on_argmin();
        let argmax_is_argmin_g = posterior.argmax_is_argmin_of_g();
        let habit_threshold = posterior.habit_threshold()?;
        let selected_action = self.argmax_action(&posterior)?;
        let report = SelectionReport {
            gamma,
            posterior,
            action_marginal,
            argmin_g_index,
            concentrated_on_argmin,
            recovers_habit: tv_to_habit < 1e-3,
            argmax_is_argmin_g,
            habit_threshold,
            selected_action,
        };
        Ok(report)
    }

    /// The mode action $(a^*, p(a^*))$ of the action marginal (argmax over $U$).
    ///
    /// # Errors
    ///
    /// [`SelectionError::Model`] if the marginal is malformed.
    pub fn argmax_action(&self, posterior: &PolicyPosterior) -> SelectionResult<(Action, Prob)> {
        let marginal = self.action_marginal(posterior)?;
        Ok(marginal.argmax())
    }

    /// Draws a candidate policy index from the posterior using an inverse-CDF draw on `u01`.
    ///
    /// # Errors
    ///
    /// [`SelectionError::NonFinite`] / [`SelectionError::Model`] for an invalid `u01` or
    /// malformed posterior.
    pub fn sample_policy(&self, posterior: &PolicyPosterior, u01: Prob) -> SelectionResult<usize> {
        posterior.mass.sample(u01).map_err(SelectionError::Model)
    }

    /// Draws an action from the action marginal using an inverse-CDF draw on `u01`
    /// (`paper.md` §11 step 6 "sample first action").
    ///
    /// # Errors
    ///
    /// As [`Self::sample_policy`] plus [`Self::action_marginal`].
    pub fn sample_action(&self, posterior: &PolicyPosterior, u01: Prob) -> SelectionResult<Action> {
        let marginal = self.action_marginal(posterior)?;
        let idx = marginal.sample(u01).map_err(SelectionError::Model)?;
        Ok(idx)
    }

    /// **Theorem 5, part 2 (sharp limit).** The exact $\gamma\to+\infty$ posterior: the
    /// residual habit Gibbs distribution over the set of minimum-$G$ policies,
    /// $q(\pi) = p(\pi)/\sum_{\pi'\in\mathcal{M}} p(\pi')$ for $\pi\in\mathcal{M}$ and $0$
    /// elsewhere. Independent of `gamma`; a point mass $\delta_{\pi_*}$ exactly when the
    /// minimum is unique. Uses only `g` and `habit_logits`.
    pub fn limit_gamma_infinity(
        &self,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> SelectionResult<PolicyPosterior> {
        self.check_inputs(g, habit_logits)?;
        let mins = argmin_indices(g);
        let k = g.len();
        let mut logits = vec![Prob::NEG_INFINITY; k];
        for &i in &mins {
            logits[i] = habit_logits[i]; // finite; residual habit weight of the limit
        }
        // q(pi) ∝ e^{E_pi} over the minimum set (stabilised by the max habit logit).
        let max_h = mins
            .iter()
            .map(|&i| habit_logits[i])
            .fold(Prob::NEG_INFINITY, Prob::max);
        let mut pairs: Vec<(usize, Prob)> = Vec::with_capacity(mins.len());
        let mut total = 0.0;
        for &i in &mins {
            let w = (habit_logits[i] - max_h).exp();
            pairs.push((i, w));
            total += w;
        }
        for entry in &mut pairs {
            entry.1 /= total;
        }
        let mass = SparseVec::from_pairs(k, pairs)?;
        let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
        let mut post = PolicyPosterior::new(
            Prob::INFINITY,
            g.to_vec(),
            habit_logits.to_vec(),
            logits,
            mass,
        );
        // Expected-G of the limit is exactly g_min (entropy comes from the habit weights).
        post.expected_g = g_min;
        Ok(post)
    }

    /// **Theorem 5 part-1 limit.** The exact $\gamma=0$ posterior: the habit prior
    /// $q(\pi)=\mathrm{softmax}(E)$ (no planning drive).
    pub fn limit_gamma_zero(&self, habit_logits: &[Prob]) -> SelectionResult<PolicyPosterior> {
        if habit_logits.len() != self.candidates.len() {
            return Err(SelectionError::InconsistentLengths {
                context: "limit_gamma_zero",
                habit: habit_logits.len(),
                g: self.candidates.len(),
                candidates: self.candidates.len(),
            });
        }
        let g = vec![0.0; self.candidates.len()];
        let (mass, logits) = softmax_posterior(habit_logits, 0.0, &g, &self.options)?;
        let (mass, _) =
            SparseVec::from_unnormalized_pairs(self.candidates.len(), indexed_pairs(&mass))?;
        Ok(PolicyPosterior::new(
            0.0,
            g,
            habit_logits.to_vec(),
            logits,
            mass,
        ))
    }
}

/// Attaches indices to a dense vector (used to build [`SparseVec`]s from softmax output).
#[inline]
fn indexed_pairs(v: &[Prob]) -> Vec<(usize, Prob)> {
    v.iter().enumerate().map(|(i, &m)| (i, m)).collect()
}

// ---------------------------------------------------------------------------
// SelectionReport
// ---------------------------------------------------------------------------

/// A self-auditing one-shot C5 selection report (`paper.md` §7, §11).
///
/// Carries the policy posterior, the action marginal, the optimal action, and the Theorem-5
/// audit flags, so a single call both selects and certifies the selection.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectionReport {
    /// Operative precision $\gamma$.
    pub gamma: Prob,
    /// The policy posterior $q(\pi)$.
    pub posterior: PolicyPosterior,
    /// The action marginal $p(a)$ over $N_U$.
    pub action_marginal: SparseVec,
    /// Index of a minimum-$G$ policy $\pi_*$.
    pub argmin_g_index: usize,
    /// **Theorem 5 part 2:** posterior concentrated on argmin-$G$ (sharp limit).
    pub concentrated_on_argmin: bool,
    /// **Theorem 5 part 1:** posterior ≈ habit prior (no planning drive).
    pub recovers_habit: bool,
    /// **Theorem 5 part 3:** posterior argmax is an argmin of $G$.
    pub argmax_is_argmin_g: bool,
    /// **Theorem 5 part 3:** habit-compensated precision threshold $\gamma_{\mathrm{thr}}$ at
    /// which the mode guarantee flips (exact for the reported $(G, E)$).
    pub habit_threshold: Prob,
    /// Selected action $(a^*, p(a^*))$ (mode of the action marginal).
    pub selected_action: (Action, Prob),
}

impl SelectionReport {
    /// **Theorem 5 audit** — the corrected per-precision guarantee at the reported precision
    /// (mode/threshold equivalence and the concentration bound; see
    /// [`PolicyPosterior::satisfies_theorem_5`]). The limit regimes are the separate
    /// [`Self::concentrated_on_argmin`] / [`Self::recovers_habit`] flags.
    #[inline]
    pub fn satisfies_theorem_5(&self) -> bool {
        self.posterior.satisfies_theorem_5()
    }
}

// ---------------------------------------------------------------------------
// Free-function API
// ---------------------------------------------------------------------------

/// **The literal C5 selection** (`paper.md` §11 steps 5–6) over an explicit candidate set:
/// returns the policy posterior $q(\pi)=\mathrm{softmax}(E-\gamma G)$ and the action marginal
/// $p(a)=\sum_{\pi_1=a}q(\pi)$ at the operative precision `gammas[0]`.
///
/// The candidate set $\Pi$ is required because the action marginal needs each policy's *first*
/// action (`paper.md` §11 step 6). See the module-level note on the `ENGINEERING.md` literal
/// signature.
///
/// Cost: $\mathcal{O}(|\Pi|)$ + $\mathcal{O}(|\Pi|\,N_U) = \mathcal{O}(n)$ with $|\Pi|=K=\mathcal{O}(1)$.
///
/// # Errors
///
/// [`SelectionError::EmptyPolicySet`] for empty `candidates` / `gammas`; otherwise as
/// [`PolicySelector::select`].
///
/// # Example
///
/// ```rust
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::select::select;
///
/// let model = line_world(4, 3, 0.0, 0).unwrap(); // deterministic line world, 2 actions
/// let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
/// let g = vec![0.2_f64, 1.5_f64];            // action 1 has strictly lower EFE
/// let habit = vec![0.0_f64, 0.0_f64];        // uniform habit prior
/// // High precision -> posterior collapses onto the lower-G policy.
/// let (posterior, action_marginal) = select(&model, &candidates, &[50.0], &g, &habit).unwrap();
/// assert!(posterior.mass.prob(0) > 0.99);
/// assert!(posterior.argmax_is_argmin_of_g());
/// let total: f64 = action_marginal.iter().map(|(_, p)| p).sum();
/// assert!((total - 1.0).abs() < 1e-12);
/// ```
pub fn select<M: GenerativeModel + ?Sized>(
    model: &M,
    candidates: &[Policy],
    gammas: &[Prob],
    g: &[Prob],
    habit_logits: &[Prob],
) -> SelectionResult<(PolicyPosterior, SparseVec)> {
    let selector = PolicySelector::new(model, candidates.to_vec())?;
    let gamma = *gammas.first().ok_or(SelectionError::EmptyPolicySet)?;
    selector.select(gamma, g, habit_logits)
}

/// **The `ENGINEERING.md` §3 C5 literal entry**, `(policy posterior, action marginal)`.
///
/// Exactly `select` but returns the posterior as a bare [`SparseVec`] and the action marginal as
/// a dense `Vec<Prob>` (matching the spec sketch), and accepts the habit prior as a
/// [`SparseVec`] $p(\pi)=\mathrm{softmax}(E)$ (converted to logits internally). The explicit
/// candidate set $\Pi$ is the one necessary, documented extension of the spec sketch (the action
/// marginal needs each policy's first action).
///
/// # Errors
///
/// As [`select`]; additionally [`SelectionError::DimensionMismatch`] if `habit.dimension()`
/// disagrees with the candidate count.
pub fn select_catalog<M: GenerativeModel + ?Sized>(
    model: &M,
    candidates: &[Policy],
    gammas: &[Prob],
    g: &[Prob],
    habit: &SparseVec,
) -> SelectionResult<(SparseVec, Vec<Prob>)> {
    let selector = PolicySelector::new(model, candidates.to_vec())?;
    let gamma = *gammas.first().ok_or(SelectionError::EmptyPolicySet)?;
    let habit_logits = habit_to_logits(habit, selector.candidates().len())?;
    let (posterior, marginal) = selector.select(gamma, g, &habit_logits)?;
    Ok((posterior.mass, marginal.to_dense()))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::efe::{EfeOptions, evaluate_policy};
    use crate::model::epistemic_foraging_world;
    use crate::model::sparse_mat::SparseMat;
    use crate::model::types::Policy;
    use crate::model::{SparseGenerativeModel, TransitionFactor};
    use crate::predict::rollout;

    fn trivial_model(n_u: usize) -> SparseGenerativeModel {
        // 2-state, 2-obs, n_u-action fully-connected world; only the action space matters here.
        let n_s = 2;
        let n_o = 2;
        let a_rows = vec![vec![(0usize, 0.5), (1, 0.5)], vec![(0usize, 0.5), (1, 0.5)]];
        let a = SparseMat::new(n_s, n_o, 2, a_rows).unwrap();
        let mut b_kernels = Vec::with_capacity(n_u);
        for _ in 0..n_u {
            b_kernels.push(vec![
                vec![(0usize, 0.5), (1, 0.5)],
                vec![(0usize, 0.5), (1, 0.5)],
            ]);
        }
        let b = TransitionFactor::from_action_rows(n_s, n_u, b_kernels).unwrap();
        SparseGenerativeModel::builder()
            .likelihood_matrix(a)
            .transitions(b)
            .preference_logits(vec![0.0, 0.0])
            .unwrap()
            .initial_distribution(SparseVec::uniform(n_s).unwrap())
            .habit_logits(vec![0.0; n_u])
            .build()
            .unwrap()
    }

    #[test]
    fn precision_weighted_softmax_matches_definition() {
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        let (post, _marg) = sel.select(1.0, &g, &habit).unwrap();
        // softmax([0 - 0.2, 0 - 1.5]) = softmax([-0.2, -1.5])
        let expected = softmax("t", &[-0.2, -1.5]).unwrap();
        assert!((post.mass.prob(0) - expected[0]).abs() < 1e-15);
        assert!((post.mass.prob(1) - expected[1]).abs() < 1e-15);
        assert!((post.expected_g() - (expected[0] * 0.2 + expected[1] * 1.5)).abs() < 1e-14);
    }

    #[test]
    fn theorem_5_high_gamma_concentrates_on_argmin() {
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64]; // argmin at index 0
        let habit = vec![0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();

        // gamma = 50 -> mass on argmin > 0.99 (paper.md §D).
        let (post, _m) = sel.select(50.0, &g, &habit).unwrap();
        assert!(
            post.mass.prob(0) > 0.99,
            "mass_on_argmin = {}",
            post.mass.prob(0)
        );
        assert!(post.is_concentrated_on_argmin());
        assert!(post.argmax_is_argmin_of_g());

        // Exact gamma->infinity limit independently agrees.
        let lim = sel.limit_gamma_infinity(&g, &habit).unwrap();
        assert!(lim.mass.prob(0) > 0.999999);
        assert!((lim.expected_g() - 0.2).abs() < 1e-15);
    }

    #[test]
    fn theorem_5_zero_gamma_recovers_habit() {
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64]; // uniform prior
        let sel = PolicySelector::new(&model, candidates).unwrap();

        let post = sel.limit_gamma_zero(&habit).unwrap();
        assert!((post.mass.prob(0) - 0.5).abs() < 1e-15);
        assert!((post.mass.prob(1) - 0.5).abs() < 1e-15);

        // gamma -> 0 via a tiny positive precision.
        let (post2, _m) = sel.select(1e-9, &g, &habit).unwrap();
        assert!((post2.mass.prob(0) - 0.5).abs() < 1e-6);
        assert!((post2.mass.prob(1) - 0.5).abs() < 1e-6);
        let prior = SparseVec::from_logits(&habit).unwrap();
        assert!(post2.recovers_habit(&prior).unwrap() < 1e-6);
    }

    #[test]
    fn lower_g_policy_always_gets_larger_mass() {
        let model = trivial_model(3);
        let candidates = vec![
            Policy::new(vec![0]).unwrap(),
            Policy::new(vec![1]).unwrap(),
            Policy::new(vec![2]).unwrap(),
        ];
        let g = vec![1.5_f64, 0.2_f64, 0.9_f64]; // argmin at index 1
        let habit = vec![0.0_f64, 0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        let (post, _m) = sel.select(3.0, &g, &habit).unwrap();
        assert!(post.mass.prob(1) > post.mass.prob(0));
        assert!(post.mass.prob(1) > post.mass.prob(2));
        assert!(post.argmax_is_argmin_of_g());
    }

    #[test]
    fn action_marginal_sums_to_one_and_matches_first_actions() {
        let model = trivial_model(3);
        // Three policies with first actions 0, 1, 0 -> marginal[0] = q0+q2, marginal[1] = q1.
        let candidates = vec![
            Policy::new(vec![0, 1]).unwrap(),
            Policy::new(vec![1, 0]).unwrap(),
            Policy::new(vec![0, 2]).unwrap(),
        ];
        let g = vec![0.1_f64, 0.4_f64, 0.7_f64];
        let habit = vec![0.0_f64, 0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        let (post, marg) = sel.select(2.0, &g, &habit).unwrap();
        let total: Prob = marg.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-12);
        let q0 = post.mass.prob(0);
        let q1 = post.mass.prob(1);
        let q2 = post.mass.prob(2);
        assert!((marg.prob(0) - (q0 + q2)).abs() < 1e-14);
        assert!((marg.prob(1) - q1).abs() < 1e-14);
        assert_eq!(marg.prob(2), 0.0); // action 2 never appears as a first action
    }

    #[test]
    fn dual_precision_posteriors_feed_emotion_engine() {
        // C6 consumes posterior at inferred and expected precision; they must be bit-identical
        // to two independent single-gamma calls (paper.md Eq. 5/6 substrate).
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        let gamma_hat = 1.5_f64;
        let gamma_bar = 0.3_f64;
        let both = sel.posteriors(&[gamma_hat, gamma_bar], &g, &habit).unwrap();
        let one_hat = sel.posterior(gamma_hat, &g, &habit).unwrap();
        let one_bar = sel.posterior(gamma_bar, &g, &habit).unwrap();
        assert_eq!(both[0].mass, one_hat.mass);
        assert_eq!(both[1].mass, one_bar.mass);
        // Affective charge inner product E_q[G] depends monotonically on gamma (Theorem 6 substrate).
        assert!(one_hat.expected_g() <= one_bar.expected_g() + 1e-12);
    }

    #[test]
    fn sampling_is_inverse_cdf_and_consistent() {
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        let (post, marg) = sel.select(50.0, &g, &habit).unwrap();
        // At gamma=50 the posterior is ~ point mass on argmin (index 0) -> first action 1.
        let a = sel.sample_action(&post, 0.5).unwrap();
        assert_eq!(a, 1);
        // Marginal mode action equals argmax over U.
        let (mode, _p) = sel.argmax_action(&post).unwrap();
        assert_eq!(mode, marg.argmax().0);
    }

    #[test]
    fn selection_options_clamp_guards_precision() {
        let model = trivial_model(2);
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        // Without clamp, gamma=1e6 collapses to argmin (Theorem 5 part-2 limit).
        let (free, _) = sel.select(1e6, &g, &habit).unwrap();
        assert!(free.mass.prob(0) > 0.99);
        // With a clamp at 2.0, gamma=1e6 is clamped to 2.0, so the result equals the gamma=2.0 run.
        let clamped_sel = sel
            .clone()
            .with_options(SelectionOptions::exact().with_max_gamma(2.0).unwrap());
        assert!(clamped_sel.options().has_max_gamma());
        let (clamped, _) = clamped_sel.select(1e6, &g, &habit).unwrap();
        let (at_two, _) = sel.select(2.0, &g, &habit).unwrap();
        assert!((clamped.mass.prob(0) - at_two.mass.prob(0)).abs() < 1e-15);
    }

    #[test]
    fn errors_are_typed_and_exhaustive() {
        let model = trivial_model(2);
        // Empty candidate set.
        assert!(matches!(
            PolicySelector::new(&model, vec![]),
            Err(SelectionError::EmptyPolicySet)
        ));
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let sel = PolicySelector::new(&model, candidates).unwrap();
        // Negative precision.
        assert!(matches!(
            sel.select(-1.0, &[0.2, 1.5], &[0.0, 0.0]),
            Err(SelectionError::NegativePrecision { .. })
        ));
        // Non-finite G.
        assert!(matches!(
            sel.select(1.0, &[0.2, f64::NAN], &[0.0, 0.0]),
            Err(SelectionError::NonFinite {
                quantity: "expected free energy",
                ..
            })
        ));
        // Length mismatch.
        assert!(matches!(
            sel.select(1.0, &[0.2], &[0.0, 0.0]),
            Err(SelectionError::InconsistentLengths { .. })
        ));
        // select over empty gammas.
        assert!(matches!(
            select(&model, sel.candidates(), &[], &[0.2, 1.5], &[0.0, 0.0]),
            Err(SelectionError::EmptyPolicySet)
        ));
        // Catalog overload with mismatched habit dimension.
        let bad_habit = SparseVec::from_dense(&[0.5, 0.3, 0.2]).unwrap(); // dim 3 != 2
        assert!(matches!(
            select_catalog(&model, sel.candidates(), &[1.0], &[0.2, 1.5], &bad_habit),
            Err(SelectionError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn integrates_with_c4_expected_free_energy() {
        // End-to-end shape: C4 G feeds C5 selection, exactly as the engine does.
        let model = epistemic_foraging_world(0.9).unwrap();
        let q0 = model.initial_ref().clone();
        let pis = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let mut g = Vec::with_capacity(pis.len());
        for pi in &pis {
            g.push(
                evaluate_policy(&model, &q0, pi, &EfeOptions::exact())
                    .unwrap()
                    .g,
            );
        }
        let habit = model.habit_logits().to_vec();
        let sel = PolicySelector::new(&model, pis.clone()).unwrap();
        let (post, marg) = sel.select(1.0, &g, &habit).unwrap();
        assert_eq!(post.candidates, 2);
        let total: Prob = marg.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-12);
        // The lower-G policy must receive the larger posterior mass (Theorem 5 part 3).
        assert!(post.argmax_is_argmin_of_g());
        // Sanity: roll-out from C3 exists (proves the C4 input is well-formed).
        let _ = rollout(&model, &q0, &pis[0]).unwrap();
    }
}
