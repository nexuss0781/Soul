//! **C4 `ExpectedFreeEnergy`** — evaluate $G(\pi)$ (risk + ambiguity) and expose its parts.
//!
//! Given the predictive state marginals $q_\tau(s_\tau \mid \pi)$, $\tau = 1..H$ (the output
//! of **C3 `Prediction`**), this module evaluates the canonical expected free energy of
//! `paper.md` §6, Eq. (3):
//!
//! $$G(\pi) = \sum_{\tau=1}^{H}\Big[\underbrace{\mathrm{KL}\big(q_\tau(o_\tau \mid \pi)\,\big\|\,
//!   p^*(o_\tau)\big)}_{\text{risk}} + \underbrace{\mathbb{E}_{q_\tau(s_\tau \mid \pi)}
//!   \big[H[p(o_\tau \mid s_\tau)]\big]}_{\text{ambiguity}}\Big],$$
//!
//! with the predicted observation $q_\tau(o \mid \pi) = \sum_s A_{os}\, q_\tau(s \mid \pi)$ and
//! the phenotype $p^*(o) = \mathrm{softmax}(C)_o$, and exposes the parts listed by
//! `ENGINEERING.md` §3 C4 (`EfeParts { risk, ambiguity, pragmatic, epistemic, total }`).
//!
//! # Sign convention (Theorem 4)
//!
//! Throughout this crate
//!
//! - **pragmatic value** $:= \mathbb{E}_{q_\tau(o)}[\ln p^*(o)] \le 0$ (rewards preferred outcomes),
//! - **epistemic value** $:= \mathbb{E}_{q_\tau(o)}\big[\mathrm{KL}\big(q_\tau(s \mid o, \pi)\,\|\,
//!   q_\tau(s \mid \pi)\big)\big] = I_{q_\tau}(S; O) \ge 0$ (expected information gain),
//!
//! so that **Theorem 4** reads, for every policy and every $\tau$,
//!
//! $$G_\tau = \text{risk} + \text{ambiguity} = -\,\text{pragmatic} - \text{epistemic},
//!   \qquad \text{risk}, \text{ambiguity}, \text{epistemic} \ge 0,\; \text{pragmatic} \le 0,
//!   \qquad G(\pi) \ge 0 .$$
//!
//! (`paper.md` Eq. (4): $\text{risk}+\text{ambiguity} = -H(q_o) - \mathbb{E}_{q_o}[\ln p^*] +
//! \mathbb{E}_{q_s}[H(A_{\cdot s})]$ and $\text{epistemic} = H(q_o) - \mathbb{E}_{q_s}[H(A_{\cdot s})]$.)
//! The `verify/verify_engine.py` harness stores the *negated* information gain in its
//! `epistemic` field; this crate always reports the positive information gain, matching the
//! interpretation paragraph of `paper.md` §6.
//!
//! # Guarantees (`paper.md` Theorem 4, §10; `ENGINEERING.md` §3 C4, §4)
//!
//! - **Exactness.** All terms are evaluated in log space against the *exact* normalised
//!   log-preferences $\ln p^*$ (never $\ln$ of an underflowed probability) and the cached
//!   per-state conditional entropies $H[A_{\cdot s}]$ of C1, with compensated (Neumaier)
//!   summation. Theorem 4's identity holds to rounding; the opt-in identity audit
//!   ([`EfeOptions::with_identity_audit`]) recomputes the epistemic term from its
//!   *definitional* posterior form and reports the residual as a runtime certificate.
//! - **Time.** One horizon step costs $\mathcal{O}(\mathrm{nnz}(q_\tau) d_A) \le
//!   \mathcal{O}(N_S d_A)$ through a fused, allocation-free kernel (the predicted observation
//!   is accumulated in a stamped sparse scratch, so no step ever pays $\mathcal{O}(N_O)$);
//!   a policy costs $\mathcal{O}(H N_S d)$ including its roll-out, a candidate set
//!   $\mathcal{O}(K H N_S d)$ — or less with shared-prefix memoisation.
//! - **Space.** [`evaluate_policy`] streams the roll-out and folds $G$ per $\tau$:
//!   $\mathcal{O}(N_S + N_O)$ working space, the bound of the `ENGINEERING.md` §4 budget.
//! - **Soundness.** Every failure is a typed [`EfeError`] — never a silent `NaN`
//!   (`paper.md` §13.2). Non-finite intermediate results are rejected, never propagated.
//!   The model is read **read-only**.
//!
//! # Certified error under pruned roll-outs (engineering extension)
//!
//! C3 can prune negligible support with a certified total-variation bound
//! $\mathrm{TV}(\tilde q_\tau, q_\tau) \le \delta_\tau$ (see [`crate::predict`]). Because $A$ is a
//! Markov kernel, $\mathrm{TV}(\tilde q_\tau(o), q_\tau(o)) \le \delta_\tau$ as well. Writing
//! $G_\tau = -H(q_o) - \mathbb{E}_{q_o}[\ln p^*] + \mathbb{E}_{q_s} H_A$ and using
//! $|\mathbb{E}_p f - \mathbb{E}_q f| \le \mathrm{TV}(p,q)\,(\sup f - \inf f)$ together with the
//! sharp entropy-continuity bound for total variation (Audenaert 2007; Sason 2013)
//! $|H(p) - H(q)| \le \delta \ln(N_O - 1) + h_b(\delta)$ for $\delta \le 1 - 1/N_O$ (capped at
//! $\ln N_O$ beyond), every horizon step satisfies
//!
//! $$|\tilde G_\tau - G_\tau| \le \underbrace{\delta\,\mathrm{rng}(\ln p^*) + \delta\ln(N_O-1) +
//!   h_b(\delta)}_{\text{risk}} + \underbrace{\delta\,\mathrm{rng}(H_A)}_{\text{ambiguity}} .$$
//!
//! The bound (weighted like the objective) is accumulated per step and per policy
//! ([`PolicyEfe::error_bound`]); for exact roll-outs it is exactly `0.0`. [`EfeBatch`] uses
//! it to decide whether the minimum-$G$ policy is *certifiably* the minimiser.
//!
//! # Objective options (engineering extension)
//!
//! [`EfeOptions`] adds an optional temporal discount $\lambda \in (0, 1]$ and non-negative
//! risk / ambiguity weights, producing the scalar objective
//! $g(\pi) = \sum_\tau \lambda^{\tau - 1}\big(w_r\,\text{risk}_\tau + w_a\,\text{ambiguity}_\tau\big)
//! \ge 0$ consumed by C5/C6. The defaults ($\lambda = w_r = w_a = 1$) reproduce Eq. (3)
//! **bit-exactly**: $g(\pi) = G(\pi)$. The raw (unweighted, undiscounted) parts are always
//! reported alongside.
//!
//! # Module map
//!
//! - [`evaluate`] — the literal C4 interface: summed [`EfeParts`] of a marginal sequence.
//! - [`evaluate_marginal`] — single-$\tau$ evaluation ([`EfeStep`]).
//! - [`evaluate_policy`] — streaming roll-out + evaluation of one policy → [`PolicyEfe`].
//! - [`evaluate_rollout`] — evaluate a C3 [`PolicyRollout`] report (propagates its bounds).
//! - [`evaluate_policies`] / [`evaluate_policies_parallel`] → [`EfeBatch`] — candidate set
//!   $\Pi$ with shared-prefix memoisation of roll-out *and* per-step EFE; deterministic
//!   multi-threading; argmin / ranking / certified-argmin.
//! - [`EfeEvaluator`] — reusable evaluation context (cached constants + scratch); the
//!   [`EfeEvaluator::extend`] / [`EfeAccumulator`] pair is the C8 beam-search hook (partial
//!   $G$ of a prefix, extended one step in $\mathcal{O}(N_S d)$).
//! - [`entropy_continuity_bound`] — the sharp TV entropy-continuity bound.
//! - [`EfeError`] / [`EfeResult`] — exhaustive algebraic errors.

use std::error::Error;
use std::fmt;
use std::iter::Sum;
use std::num::NonZeroUsize;
use std::ops::{Add, AddAssign};
use std::thread;

use crate::model::{Action, GenerativeModel, ModelError, Policy, Prob, SparseVec};
use crate::predict::{PolicyRollout, PredictionError, RolloutCursor};

/// Result alias for **C4 `ExpectedFreeEnergy`** operations.
pub type EfeResult<T> = Result<T, EfeError>;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Exhaustive algebraic error type for **C4 `ExpectedFreeEnergy`**.
///
/// Wraps every C1 substrate failure ([`ModelError`]) and C3 roll-out failure
/// ([`PredictionError`]) and adds the evaluation-specific failures. Per `paper.md` §13.2 an
/// ill-formed evaluation is always an explicit typed error, never a silent `NaN`.
#[derive(Clone, Debug, PartialEq)]
pub enum EfeError {
    /// A C1 generative-model substrate error (e.g. an out-of-bounds action in a policy).
    Model(ModelError),
    /// A C3 roll-out error (e.g. a belief of the wrong dimension).
    Prediction(PredictionError),
    /// An evaluation over an empty horizon ($H = 0$) was requested.
    EmptyHorizon,
    /// A batch evaluation over an empty candidate set $\Pi = \emptyset$ was requested.
    EmptyPolicySet,
    /// A state marginal does not live on the model's state space.
    DimensionMismatch {
        /// Horizon index $\tau$ (1-based) of the offending marginal.
        tau: usize,
        /// Expected dimension $N_S$.
        expected: usize,
        /// Actual dimension of the marginal.
        actual: usize,
    },
    /// The generative model's factor tables disagree on a cardinality (corrupt model).
    InconsistentModel {
        /// Which table is inconsistent.
        context: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// An option or input scalar is outside its admissible domain.
    InvalidOption {
        /// Name of the option.
        name: &'static str,
        /// The rejected value.
        value: Prob,
    },
    /// A non-finite quantity arose (corrupt factor tables); never propagated silently.
    NonFinite {
        /// The quantity that became non-finite.
        quantity: &'static str,
        /// Horizon index $\tau$ (0 when not step-specific).
        tau: usize,
        /// The offending value.
        value: Prob,
    },
    /// An [`EfeStep`] was pushed into an [`EfeAccumulator`] out of horizon order.
    StepOutOfOrder {
        /// The horizon index the accumulator expected next.
        expected: usize,
        /// The horizon index that was pushed.
        actual: usize,
    },
    /// A roll-out report is internally inconsistent (bound count ≠ horizon).
    MalformedRollout {
        /// Number of state marginals.
        states: usize,
        /// Number of certified TV bounds.
        bounds: usize,
    },
    /// A worker thread of [`evaluate_policies_parallel`] panicked.
    WorkerPanicked,
}

impl fmt::Display for EfeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(err) => write!(f, "expected free energy: {err}"),
            Self::Prediction(err) => write!(f, "expected free energy: {err}"),
            Self::EmptyHorizon => write!(f, "expected free energy: empty horizon (H = 0)"),
            Self::EmptyPolicySet => {
                write!(f, "expected free energy: candidate policy set is empty")
            }
            Self::DimensionMismatch {
                tau,
                expected,
                actual,
            } => write!(
                f,
                "expected free energy: marginal at tau = {tau} has dimension {actual}, expected {expected}"
            ),
            Self::InconsistentModel {
                context,
                expected,
                actual,
            } => write!(
                f,
                "expected free energy: inconsistent model table {context}: length {actual}, expected {expected}"
            ),
            Self::InvalidOption { name, value } => {
                write!(f, "expected free energy: invalid {name} = {value}")
            }
            Self::NonFinite {
                quantity,
                tau,
                value,
            } => write!(
                f,
                "expected free energy: non-finite {quantity} = {value} at tau = {tau}"
            ),
            Self::StepOutOfOrder { expected, actual } => write!(
                f,
                "expected free energy: step tau = {actual} pushed, expected tau = {expected}"
            ),
            Self::MalformedRollout { states, bounds } => write!(
                f,
                "expected free energy: roll-out has {states} marginals but {bounds} TV bounds"
            ),
            Self::WorkerPanicked => {
                write!(
                    f,
                    "expected free energy: a parallel evaluation worker panicked"
                )
            }
        }
    }
}

impl Error for EfeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::Prediction(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ModelError> for EfeError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<PredictionError> for EfeError {
    fn from(err: PredictionError) -> Self {
        Self::Prediction(err)
    }
}

// ---------------------------------------------------------------------------
// Numerical primitives
// ---------------------------------------------------------------------------

/// Neumaier (improved Kahan–Babuška) compensated accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Neumaier {
    sum: Prob,
    comp: Prob,
}

impl Neumaier {
    #[inline]
    fn add(&mut self, x: Prob) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn value(&self) -> Prob {
        self.sum + self.comp
    }
}

#[inline]
fn clamp_nonneg(x: Prob) -> Prob {
    if x <= 0.0 { 0.0 } else { x }
}

#[inline]
fn binary_entropy(t: Prob) -> Prob {
    let mut h = 0.0;
    if t > 0.0 {
        h -= t * t.ln();
    }
    let u = 1.0 - t;
    if u > 0.0 {
        h -= u * u.ln();
    }
    clamp_nonneg(h)
}

/// Sharp entropy-continuity bound for total variation (Audenaert 2007; Sason 2013).
///
/// For distributions $p, q$ on an alphabet of size `alphabet` $= m$ with
/// $\mathrm{TV}(p, q) = \tfrac12\|p - q\|_1 \le \delta$,
///
/// $$|H(p) - H(q)| \le \begin{cases} \delta \ln(m - 1) + h_b(\delta) & \delta \le 1 - 1/m,\\
///   \ln m & \text{otherwise,}\end{cases}$$
///
/// where $h_b$ is the binary entropy (nats). The right-hand side is non-decreasing in
/// $\delta$, so it remains valid when $\delta$ is only an upper bound on the true distance.
/// Returns `0.0` for $\delta \le 0$ or $m \le 1$. $\mathcal{O}(1)$.
///
/// # Errors
///
/// [`EfeError::InvalidOption`] if `delta` is not finite.
///
/// # Example
///
/// ```
/// use active_inference::efe::entropy_continuity_bound;
///
/// assert_eq!(entropy_continuity_bound(0.0, 10).unwrap(), 0.0);
/// // Saturates at ln m for large distances.
/// assert!((entropy_continuity_bound(1.0, 4).unwrap() - 4f64.ln()).abs() < 1e-15);
/// ```
pub fn entropy_continuity_bound(delta: Prob, alphabet: usize) -> EfeResult<Prob> {
    if !delta.is_finite() {
        return Err(EfeError::InvalidOption {
            name: "tv_bound",
            value: delta,
        });
    }
    if delta <= 0.0 || alphabet <= 1 {
        return Ok(0.0);
    }
    let m = alphabet as Prob;
    let knee = 1.0 - 1.0 / m;
    if delta >= knee {
        return Ok(m.ln());
    }
    let bound = delta * (m - 1.0).ln() + binary_entropy(delta);
    Ok(bound.min(m.ln()))
}

// ---------------------------------------------------------------------------
// EfeParts — the literal ENGINEERING.md §3 C4 struct
// ---------------------------------------------------------------------------

/// The expected-free-energy decomposition of `paper.md` Eq. (3) / Theorem 4
/// (`ENGINEERING.md` §3 C4), for one horizon step or summed over a horizon.
///
/// - `risk` $= \mathrm{KL}(q(o) \| p^*(o)) \ge 0$
/// - `ambiguity` $= \mathbb{E}_{q(s)}[H[p(o \mid s)]] \ge 0$
/// - `pragmatic` $= \mathbb{E}_{q(o)}[\ln p^*(o)] \le 0$
/// - `epistemic` $= \mathbb{E}_{q(o)}[\mathrm{KL}(q(s \mid o) \| q(s))] \ge 0$
/// - `total` $= G = \text{risk} + \text{ambiguity} = -\text{pragmatic} - \text{epistemic} \ge 0$
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EfeParts {
    /// Risk $\mathrm{KL}(q(o) \| p^*(o)) \ge 0$.
    pub risk: Prob,
    /// Ambiguity $\mathbb{E}_{q(s)}[H[p(o \mid s)]] \ge 0$.
    pub ambiguity: Prob,
    /// Pragmatic value $\mathbb{E}_{q(o)}[\ln p^*(o)] \le 0$.
    pub pragmatic: Prob,
    /// Epistemic value (expected information gain) $\ge 0$.
    pub epistemic: Prob,
    /// Expected free energy $G = \text{risk} + \text{ambiguity} \ge 0$.
    pub total: Prob,
}

impl EfeParts {
    /// The zero decomposition (empty sum).
    pub const ZERO: Self = Self {
        risk: 0.0,
        ambiguity: 0.0,
        pragmatic: 0.0,
        epistemic: 0.0,
        total: 0.0,
    };

    /// Residual of Theorem 4's second form:
    /// $\big|\,\text{total} - (-\text{pragmatic} - \text{epistemic})\,\big|$ (≈ rounding).
    #[inline]
    pub fn identity_residual(&self) -> Prob {
        (self.total - (-self.pragmatic - self.epistemic)).abs()
    }

    /// Residual of the first form: $|\text{total} - (\text{risk} + \text{ambiguity})|$.
    #[inline]
    pub fn sum_residual(&self) -> Prob {
        (self.total - (self.risk + self.ambiguity)).abs()
    }

    /// Whether all sign constraints of Theorem 4 hold exactly:
    /// risk, ambiguity, epistemic, total $\ge 0$ and pragmatic $\le 0$.
    #[inline]
    pub fn satisfies_sign_constraints(&self) -> bool {
        self.risk >= 0.0
            && self.ambiguity >= 0.0
            && self.epistemic >= 0.0
            && self.pragmatic <= 0.0
            && self.total >= 0.0
    }

    /// Whether every field is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.risk.is_finite()
            && self.ambiguity.is_finite()
            && self.pragmatic.is_finite()
            && self.epistemic.is_finite()
            && self.total.is_finite()
    }

    /// Expected surprise about outcomes under preferences, $-\text{pragmatic} \ge 0$
    /// (the cross-entropy $H(q(o), p^*)$).
    #[inline]
    pub fn expected_cost(&self) -> Prob {
        -self.pragmatic
    }
}

impl Add for EfeParts {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            risk: self.risk + rhs.risk,
            ambiguity: self.ambiguity + rhs.ambiguity,
            pragmatic: self.pragmatic + rhs.pragmatic,
            epistemic: self.epistemic + rhs.epistemic,
            total: self.total + rhs.total,
        }
    }
}

impl AddAssign for EfeParts {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sum for EfeParts {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

impl<'a> Sum<&'a EfeParts> for EfeParts {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, x| acc + *x)
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Evaluation options. Fields are private so every instance is valid by construction.
///
/// Defaults ([`EfeOptions::exact`]) reproduce `paper.md` Eq. (3) bit-exactly: no discount,
/// unit weights, no audit, exact (unpruned) roll-outs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EfeOptions {
    discount: Prob,
    risk_weight: Prob,
    ambiguity_weight: Prob,
    audit_identity: bool,
    prune_threshold: Prob,
}

impl Default for EfeOptions {
    fn default() -> Self {
        Self::exact()
    }
}

impl EfeOptions {
    /// The canonical Eq. (3) objective: $\lambda = w_r = w_a = 1$, exact roll-outs.
    pub const fn exact() -> Self {
        Self {
            discount: 1.0,
            risk_weight: 1.0,
            ambiguity_weight: 1.0,
            audit_identity: false,
            prune_threshold: 0.0,
        }
    }

    /// Sets the temporal discount $\lambda \in (0, 1]$: step $\tau$ is weighted by
    /// $\lambda^{\tau - 1}$ in the objective $g$.
    ///
    /// # Errors
    ///
    /// [`EfeError::InvalidOption`] unless $0 < \lambda \le 1$.
    pub fn with_discount(mut self, discount: Prob) -> EfeResult<Self> {
        if !discount.is_finite() || discount <= 0.0 || discount > 1.0 {
            return Err(EfeError::InvalidOption {
                name: "discount",
                value: discount,
            });
        }
        self.discount = discount;
        Ok(self)
    }

    /// Sets non-negative risk / ambiguity weights $(w_r, w_a)$ of the objective $g$
    /// (e.g. $w_a > 1$ for a more curiosity-driven agent). Non-negativity of $g$ is preserved.
    ///
    /// # Errors
    ///
    /// [`EfeError::InvalidOption`] if a weight is negative or not finite.
    pub fn with_weights(mut self, risk_weight: Prob, ambiguity_weight: Prob) -> EfeResult<Self> {
        if !risk_weight.is_finite() || risk_weight < 0.0 {
            return Err(EfeError::InvalidOption {
                name: "risk_weight",
                value: risk_weight,
            });
        }
        if !ambiguity_weight.is_finite() || ambiguity_weight < 0.0 {
            return Err(EfeError::InvalidOption {
                name: "ambiguity_weight",
                value: ambiguity_weight,
            });
        }
        self.risk_weight = risk_weight;
        self.ambiguity_weight = ambiguity_weight;
        Ok(self)
    }

    /// Enables the Theorem 4 identity audit: the epistemic term is additionally computed
    /// from its definitional posterior form and the residual reported per step
    /// ([`EfeStep::identity_residual`]). Costs one extra $\mathcal{O}(N_S d_A)$ pass per step.
    pub const fn with_identity_audit(mut self, enabled: bool) -> Self {
        self.audit_identity = enabled;
        self
    }

    /// Sets the certified C3 support-pruning threshold $\varepsilon \in [0, 1)$ used when this
    /// module rolls policies out itself ([`evaluate_policy`], [`evaluate_policies`]). The
    /// resulting error in $g$ is certified by [`PolicyEfe::error_bound`].
    ///
    /// # Errors
    ///
    /// [`EfeError::InvalidOption`] unless $0 \le \varepsilon < 1$.
    pub fn with_prune_threshold(mut self, threshold: Prob) -> EfeResult<Self> {
        if !threshold.is_finite() || !(0.0..1.0).contains(&threshold) {
            return Err(EfeError::InvalidOption {
                name: "prune_threshold",
                value: threshold,
            });
        }
        self.prune_threshold = threshold;
        Ok(self)
    }

    /// Temporal discount $\lambda$.
    #[inline]
    pub fn discount(&self) -> Prob {
        self.discount
    }

    /// Risk weight $w_r$.
    #[inline]
    pub fn risk_weight(&self) -> Prob {
        self.risk_weight
    }

    /// Ambiguity weight $w_a$.
    #[inline]
    pub fn ambiguity_weight(&self) -> Prob {
        self.ambiguity_weight
    }

    /// Whether the identity audit is enabled.
    #[inline]
    pub fn audit_identity(&self) -> bool {
        self.audit_identity
    }

    /// Certified pruning threshold $\varepsilon$.
    #[inline]
    pub fn prune_threshold(&self) -> Prob {
        self.prune_threshold
    }

    /// Whether the objective equals Eq. (3) exactly ($\lambda = w_r = w_a = 1$), i.e.
    /// $g(\pi) = G(\pi)$ bit-for-bit.
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.discount == 1.0 && self.risk_weight == 1.0 && self.ambiguity_weight == 1.0
    }

    /// Objective weight $\lambda^{\tau-1}$ of horizon step `tau` (1-based).
    #[inline]
    pub fn step_weight(&self, tau: usize) -> Prob {
        if self.discount == 1.0 || tau <= 1 {
            1.0
        } else {
            let exp = i32::try_from(tau - 1).unwrap_or(i32::MAX);
            self.discount.powi(exp)
        }
    }
}

// ---------------------------------------------------------------------------
// Per-step and per-policy reports
// ---------------------------------------------------------------------------

/// Evaluation of one horizon step $\tau$ of one policy.
#[derive(Clone, Debug, PartialEq)]
pub struct EfeStep {
    /// Horizon index $\tau$ (1-based).
    pub tau: usize,
    /// Raw decomposition $G_\tau$ (unweighted, undiscounted).
    pub parts: EfeParts,
    /// Predicted observation entropy $H[q_\tau(o \mid \pi)]$.
    pub observation_entropy: Prob,
    /// Support size of $q_\tau(o \mid \pi)$.
    pub observation_support: usize,
    /// Objective weight $\lambda^{\tau-1}$.
    pub weight: Prob,
    /// Objective contribution $g_\tau = \lambda^{\tau-1}(w_r\,\text{risk}_\tau + w_a\,\text{ambiguity}_\tau)$.
    pub g: Prob,
    /// Certified TV bound of the input state marginal ($0$ if exact).
    pub tv_bound: Prob,
    /// Certified bound on $|\tilde g_\tau - g_\tau|$ induced by `tv_bound` ($0$ if exact).
    pub error_bound: Prob,
    /// Theorem 4 residual against the definitional posterior form of the epistemic term
    /// (present only when the identity audit is enabled).
    pub identity_residual: Option<Prob>,
}

/// Full evaluation report of one policy (output of [`evaluate_policy`],
/// [`evaluate_rollout`], [`evaluate_policies`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyEfe {
    /// The evaluated policy $\pi$.
    pub policy: Policy,
    /// Raw decomposition summed over the horizon; `parts.total` $= G(\pi)$ of Eq. (3).
    pub parts: EfeParts,
    /// Scalar objective $g(\pi)$ for C5/C6 (equals `parts.total` bit-exactly under
    /// canonical options).
    pub g: Prob,
    /// Per-step breakdown, index `τ - 1`.
    pub steps: Vec<EfeStep>,
    /// Certified bound on $|\tilde g(\pi) - g(\pi)|$ (exactly `0.0` for exact roll-outs).
    pub error_bound: Prob,
}

impl PolicyEfe {
    /// Planning horizon $H$.
    #[inline]
    pub fn horizon(&self) -> usize {
        self.steps.len()
    }

    /// Expected free energy $G(\pi)$ of Eq. (3) (raw, unweighted).
    #[inline]
    pub fn expected_free_energy(&self) -> Prob {
        self.parts.total
    }

    /// Step report for horizon index `tau` (1-based).
    #[inline]
    pub fn step(&self, tau: usize) -> Option<&EfeStep> {
        tau.checked_sub(1).and_then(|i| self.steps.get(i))
    }

    /// Per-step raw $G_\tau$ values.
    pub fn g_per_step(&self) -> Vec<Prob> {
        self.steps.iter().map(|s| s.parts.total).collect()
    }

    /// Largest audited Theorem 4 residual (`None` if the audit was disabled).
    pub fn max_identity_residual(&self) -> Option<Prob> {
        self.steps
            .iter()
            .map(|s| s.identity_residual)
            .try_fold(0.0_f64, |acc, r| r.map(|r| acc.max(r)))
    }

    /// Whether the evaluation is exact (no pruning error).
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.error_bound == 0.0
    }

    /// Certified lower bound of the exact objective, $\max(0, g - \text{err})$.
    #[inline]
    pub fn lower_bound(&self) -> Prob {
        clamp_nonneg(self.g - self.error_bound)
    }

    /// Certified upper bound of the exact objective, $g + \text{err}$.
    #[inline]
    pub fn upper_bound(&self) -> Prob {
        self.g + self.error_bound
    }
}

// ---------------------------------------------------------------------------
// Incremental accumulator (C8 beam-search hook)
// ---------------------------------------------------------------------------

/// Incremental per-$\tau$ fold of expected free energy over a policy prefix.
///
/// Cloneable in $\mathcal{O}(H)$, so a beam search can branch a prefix's partial $G$
/// together with its [`RolloutCursor`] (see [`EfeEvaluator::extend`]). Sums use compensated
/// accumulation; results are identical to whole-policy evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EfeAccumulator {
    risk: Neumaier,
    ambiguity: Neumaier,
    pragmatic: Neumaier,
    epistemic: Neumaier,
    total: Neumaier,
    g: Neumaier,
    error: Neumaier,
    steps: Vec<EfeStep>,
}

impl EfeAccumulator {
    /// Empty accumulator (depth 0, $G = 0$).
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends the evaluation of the next horizon step.
    ///
    /// # Errors
    ///
    /// [`EfeError::StepOutOfOrder`] unless `step.tau == self.depth() + 1`.
    pub fn push(&mut self, step: EfeStep) -> EfeResult<()> {
        let expected = self.steps.len() + 1;
        if step.tau != expected {
            return Err(EfeError::StepOutOfOrder {
                expected,
                actual: step.tau,
            });
        }
        self.risk.add(step.parts.risk);
        self.ambiguity.add(step.parts.ambiguity);
        self.pragmatic.add(step.parts.pragmatic);
        self.epistemic.add(step.parts.epistemic);
        self.total.add(step.parts.total);
        self.g.add(step.g);
        self.error.add(step.error_bound);
        self.steps.push(step);
        Ok(())
    }

    /// Number of accumulated steps.
    #[inline]
    pub fn depth(&self) -> usize {
        self.steps.len()
    }

    /// Whether no step has been accumulated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Summed raw decomposition of the prefix.
    pub fn parts(&self) -> EfeParts {
        EfeParts {
            risk: clamp_nonneg(self.risk.value()),
            ambiguity: clamp_nonneg(self.ambiguity.value()),
            pragmatic: self.pragmatic.value().min(0.0),
            epistemic: clamp_nonneg(self.epistemic.value()),
            total: clamp_nonneg(self.total.value()),
        }
    }

    /// Partial objective $g$ of the prefix.
    #[inline]
    pub fn g(&self) -> Prob {
        clamp_nonneg(self.g.value())
    }

    /// Certified error bound of the prefix objective.
    #[inline]
    pub fn error_bound(&self) -> Prob {
        clamp_nonneg(self.error.value())
    }

    /// The accumulated per-step reports.
    #[inline]
    pub fn steps(&self) -> &[EfeStep] {
        &self.steps
    }

    /// Consumes the accumulator into a [`PolicyEfe`] for `policy`.
    ///
    /// # Errors
    ///
    /// [`EfeError::EmptyHorizon`] if no step was accumulated;
    /// [`EfeError::StepOutOfOrder`] if `policy.horizon() != self.depth()`.
    pub fn finish(self, policy: Policy) -> EfeResult<PolicyEfe> {
        if self.steps.is_empty() {
            return Err(EfeError::EmptyHorizon);
        }
        if policy.horizon() != self.steps.len() {
            return Err(EfeError::StepOutOfOrder {
                expected: policy.horizon(),
                actual: self.steps.len(),
            });
        }
        Ok(PolicyEfe {
            parts: self.parts(),
            g: self.g(),
            error_bound: self.error_bound(),
            policy,
            steps: self.steps,
        })
    }
}

// ---------------------------------------------------------------------------
// Evaluator — cached constants + fused kernel
// ---------------------------------------------------------------------------

/// Model-derived constants, computed once per evaluator in $\mathcal{O}(N_S + N_O)$.
#[derive(Clone, Copy, Debug)]
struct Constants {
    n_states: usize,
    n_observations: usize,
    /// $\max_o \ln p^*(o) - \min_o \ln p^*(o)$.
    log_pref_range: Prob,
    /// $\max_s H[A_{\cdot s}] - \min_s H[A_{\cdot s}]$.
    ambiguity_range: Prob,
}

impl Constants {
    fn from_model<M: GenerativeModel + ?Sized>(model: &M) -> EfeResult<Self> {
        let n_states = model.n_states();
        let n_observations = model.n_observations();
        let a = model.likelihood();
        if a.n_sources() != n_states {
            return Err(EfeError::InconsistentModel {
                context: "likelihood rows (N_S)",
                expected: n_states,
                actual: a.n_sources(),
            });
        }
        if a.n_targets() != n_observations {
            return Err(EfeError::InconsistentModel {
                context: "likelihood columns (N_O)",
                expected: n_observations,
                actual: a.n_targets(),
            });
        }
        let log_pref = model.log_preferences();
        if log_pref.len() != n_observations {
            return Err(EfeError::InconsistentModel {
                context: "log_preferences (N_O)",
                expected: n_observations,
                actual: log_pref.len(),
            });
        }
        let h_a = model.state_entropies();
        if h_a.len() != n_states {
            return Err(EfeError::InconsistentModel {
                context: "state_entropies (N_S)",
                expected: n_states,
                actual: h_a.len(),
            });
        }
        let (mut lo, mut hi) = (Prob::INFINITY, Prob::NEG_INFINITY);
        for &lp in log_pref {
            if !lp.is_finite() {
                return Err(EfeError::NonFinite {
                    quantity: "log preference",
                    tau: 0,
                    value: lp,
                });
            }
            lo = lo.min(lp);
            hi = hi.max(lp);
        }
        let log_pref_range = if n_observations == 0 { 0.0 } else { hi - lo };
        let (mut lo, mut hi) = (Prob::INFINITY, Prob::NEG_INFINITY);
        for &h in h_a {
            if !h.is_finite() || h < 0.0 {
                return Err(EfeError::NonFinite {
                    quantity: "state likelihood entropy",
                    tau: 0,
                    value: h,
                });
            }
            lo = lo.min(h);
            hi = hi.max(h);
        }
        let ambiguity_range = if n_states == 0 { 0.0 } else { hi - lo };
        Ok(Self {
            n_states,
            n_observations,
            log_pref_range,
            ambiguity_range,
        })
    }
}

/// Reusable C4 evaluation context bound to one (read-only) generative model.
///
/// Caches the model constants needed for certified error bounds and owns an
/// $\mathcal{O}(N_O)$ stamped scratch so that each horizon step runs in
/// $\mathcal{O}(\mathrm{nnz}(q_\tau) d_A)$ **without allocation**. Not `Sync` by design
/// (mutable scratch); create one per thread — construction is $\mathcal{O}(N_S + N_O)$.
///
/// # Example — C8 beam-search hook
///
/// ```
/// use active_inference::efe::{EfeAccumulator, EfeEvaluator, EfeOptions};
/// use active_inference::model::{line_world, GenerativeModel};
///
/// let model = line_world(8, 1, 0.1, 0).unwrap(); // goal one step to the right
/// let mut eval = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
/// let root = eval.root_cursor(model.initial_ref()).unwrap();
///
/// // Expand the empty prefix by every action, keep the best partial G.
/// let mut best = None;
/// for u in 0..model.n_actions() {
///     let (cursor, acc) = eval.extend(&root, &EfeAccumulator::new(), u).unwrap();
///     if best.as_ref().is_none_or(|(_, b): &(_, EfeAccumulator)| acc.g() < b.g()) {
///         best = Some((cursor, acc));
///     }
/// }
/// let (cursor, acc) = best.unwrap();
/// assert_eq!(cursor.actions(), &[1]); // moving right, towards the goal, is cheaper
/// assert_eq!(acc.depth(), 1);
/// ```
#[derive(Debug)]
pub struct EfeEvaluator<'m, M: GenerativeModel + ?Sized> {
    model: &'m M,
    options: EfeOptions,
    constants: Constants,
    scratch: Vec<Prob>,
    stamp: Vec<u32>,
    generation: u32,
    touched: Vec<usize>,
}

impl<'m, M: GenerativeModel + ?Sized> EfeEvaluator<'m, M> {
    /// Creates an evaluator for `model` under `options` in $\mathcal{O}(N_S + N_O)$.
    ///
    /// # Errors
    ///
    /// [`EfeError::InconsistentModel`] / [`EfeError::NonFinite`] if the model's factor tables
    /// are corrupt (inconsistent cardinalities, non-finite log-preferences or entropies).
    pub fn new(model: &'m M, options: EfeOptions) -> EfeResult<Self> {
        let constants = Constants::from_model(model)?;
        Ok(Self::with_constants(model, options, constants))
    }

    fn with_constants(model: &'m M, options: EfeOptions, constants: Constants) -> Self {
        Self {
            model,
            options,
            constants,
            scratch: vec![0.0; constants.n_observations],
            stamp: vec![0; constants.n_observations],
            generation: 0,
            touched: Vec::new(),
        }
    }

    /// The bound model.
    #[inline]
    pub fn model(&self) -> &'m M {
        self.model
    }

    /// The evaluation options.
    #[inline]
    pub fn options(&self) -> &EfeOptions {
        &self.options
    }

    /// Certified bound on $|\tilde g_\tau - g_\tau|$ for a step at horizon index `tau` whose
    /// input marginal is within total variation `tv_bound` of the exact one ($\mathcal{O}(1)$).
    ///
    /// # Errors
    ///
    /// [`EfeError::InvalidOption`] if `tv_bound` is negative or not finite.
    pub fn step_error_bound(&self, tau: usize, tv_bound: Prob) -> EfeResult<Prob> {
        if !tv_bound.is_finite() || tv_bound < 0.0 {
            return Err(EfeError::InvalidOption {
                name: "tv_bound",
                value: tv_bound,
            });
        }
        if tv_bound == 0.0 {
            return Ok(0.0);
        }
        let delta = tv_bound.min(1.0);
        let c = &self.constants;
        let risk_bound =
            delta * c.log_pref_range + entropy_continuity_bound(delta, c.n_observations)?;
        let ambiguity_bound = delta * c.ambiguity_range;
        let o = &self.options;
        Ok(
            o.step_weight(tau)
                * (o.risk_weight * risk_bound + o.ambiguity_weight * ambiguity_bound),
        )
    }

    #[inline]
    fn next_generation(&mut self) -> u32 {
        if self.generation == u32::MAX {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.generation = 0;
        }
        self.generation += 1;
        self.generation
    }

    /// Evaluates horizon step `tau` (1-based) for the state marginal `q_s`
    /// $= q_\tau(s \mid \pi)$, whose certified TV distance from the exact marginal is at most
    /// `tv_bound` (`0.0` for exact roll-outs).
    ///
    /// Fused kernel, $\mathcal{O}(\mathrm{nnz}(q_s) d_A)$ time, no allocation:
    /// $q_o = A q_s$ (stamped sparse scratch), ambiguity against cached $H[A_{\cdot s}]$,
    /// risk / pragmatic / $H(q_o)$ in log space against exact $\ln p^*$, epistemic
    /// $= H(q_o) - \text{ambiguity}$ (Eq. (4)). With the identity audit enabled, the
    /// definitional form $\sum_s q_s \sum_o A_{os} \ln(A_{os}/q_o(o)) =
    /// \mathbb{E}_{q_o}\mathrm{KL}(q(s\mid o)\|q(s))$ is computed in a second pass.
    ///
    /// # Errors
    ///
    /// [`EfeError::DimensionMismatch`] if `q_s` is not over $N_S$ states;
    /// [`EfeError::InvalidOption`] for an invalid `tau` (0) or `tv_bound`;
    /// [`EfeError::NonFinite`] if a non-finite quantity arises.
    pub fn step(&mut self, tau: usize, q_s: &SparseVec, tv_bound: Prob) -> EfeResult<EfeStep> {
        if tau == 0 {
            return Err(EfeError::InvalidOption {
                name: "tau",
                value: 0.0,
            });
        }
        let c = self.constants;
        if q_s.dimension() != c.n_states {
            return Err(EfeError::DimensionMismatch {
                tau,
                expected: c.n_states,
                actual: q_s.dimension(),
            });
        }
        let error_bound = self.step_error_bound(tau, tv_bound)?;
        let model = self.model;
        let a = model.likelihood();
        let h_a = model.state_entropies();
        let ln_p = model.log_preferences();

        // Pass 1: predicted observation q_o = A q_s and ambiguity E_{q_s}[H(A_s)].
        let generation = self.next_generation();
        self.touched.clear();
        let mut ambiguity = Neumaier::default();
        for (s, qs) in q_s.iter() {
            ambiguity.add(qs * h_a[s]);
            for &(o, p) in a.row(s) {
                if self.stamp[o] != generation {
                    self.stamp[o] = generation;
                    self.scratch[o] = 0.0;
                    self.touched.push(o);
                }
                self.scratch[o] += qs * p;
            }
        }
        let mut z = Neumaier::default();
        for &o in &self.touched {
            z.add(self.scratch[o]);
        }
        let z = z.value();
        if !(z.is_finite() && z > 0.0) {
            return Err(EfeError::NonFinite {
                quantity: "predicted observation mass",
                tau,
                value: z,
            });
        }

        // Pass 2 (over supp(q_o)): normalise, risk, pragmatic value, H(q_o).
        let mut entropy = Neumaier::default();
        let mut pragmatic = Neumaier::default();
        let mut risk = Neumaier::default();
        let mut support = 0usize;
        for &o in &self.touched {
            let q = self.scratch[o] / z;
            self.scratch[o] = q;
            if q > 0.0 {
                support += 1;
                let lq = q.ln();
                let lp = ln_p[o];
                entropy.add(-q * lq);
                pragmatic.add(q * lp);
                risk.add(q * (lq - lp));
            }
        }
        let observation_entropy = clamp_nonneg(entropy.value());
        let ambiguity = clamp_nonneg(ambiguity.value());
        let risk = clamp_nonneg(risk.value());
        let pragmatic = pragmatic.value().min(0.0);
        let epistemic = clamp_nonneg(observation_entropy - ambiguity);
        let parts = EfeParts {
            risk,
            ambiguity,
            pragmatic,
            epistemic,
            total: risk + ambiguity,
        };

        // Optional pass 3: definitional epistemic form (Theorem 4 audit).
        let identity_residual = if self.options.audit_identity {
            let mut info_gain = Neumaier::default();
            for (s, qs) in q_s.iter() {
                for &(o, p) in a.row(s) {
                    let qo = self.scratch[o];
                    if p > 0.0 && qo > 0.0 {
                        info_gain.add(qs * p * (p.ln() - qo.ln()));
                    }
                }
            }
            let info_gain = info_gain.value();
            Some((parts.total - (-parts.pragmatic - info_gain)).abs())
        } else {
            None
        };

        let o = &self.options;
        let weight = o.step_weight(tau);
        let g = weight * (o.risk_weight * parts.risk + o.ambiguity_weight * parts.ambiguity);
        let step = EfeStep {
            tau,
            parts,
            observation_entropy,
            observation_support: support,
            weight,
            g,
            tv_bound: tv_bound.min(1.0),
            error_bound,
            identity_residual,
        };
        check_finite_step(&step)?;
        Ok(step)
    }

    /// Evaluates an exact marginal sequence $q_1..q_H$ into an [`EfeAccumulator`]
    /// ($\mathcal{O}(H N_S d_A)$).
    ///
    /// # Errors
    ///
    /// [`EfeError::EmptyHorizon`] for an empty slice; otherwise as [`EfeEvaluator::step`].
    pub fn evaluate_marginals(&mut self, marginals: &[SparseVec]) -> EfeResult<EfeAccumulator> {
        if marginals.is_empty() {
            return Err(EfeError::EmptyHorizon);
        }
        let mut acc = EfeAccumulator::new();
        for (i, q_s) in marginals.iter().enumerate() {
            let step = self.step(i + 1, q_s, 0.0)?;
            acc.push(step)?;
        }
        Ok(acc)
    }

    /// Root roll-out cursor at belief `q0` honouring the configured pruning threshold.
    ///
    /// # Errors
    ///
    /// [`EfeError::Prediction`] if `q0` is not a belief over the model's states.
    pub fn root_cursor(&self, q0: &SparseVec) -> EfeResult<RolloutCursor> {
        Ok(RolloutCursor::with_prune_threshold(
            self.model,
            q0.clone(),
            self.options.prune_threshold,
        )?)
    }

    /// **C8 hook.** Extends a prefix (`cursor`, `acc`) by `action`: one C3 transition plus one
    /// C4 step, $\mathcal{O}(N_S d)$. Returns the child cursor and its partial evaluation; the
    /// inputs are left untouched so siblings can branch from the same parent.
    ///
    /// # Errors
    ///
    /// [`EfeError::Prediction`] for an out-of-range action or mismatched cursor;
    /// [`EfeError::StepOutOfOrder`] if `acc.depth() != cursor.depth()`.
    pub fn extend(
        &mut self,
        cursor: &RolloutCursor,
        acc: &EfeAccumulator,
        action: Action,
    ) -> EfeResult<(RolloutCursor, EfeAccumulator)> {
        if acc.depth() != cursor.depth() {
            return Err(EfeError::StepOutOfOrder {
                expected: cursor.depth(),
                actual: acc.depth(),
            });
        }
        let child = cursor.branch(self.model, action)?;
        let step = self.step(child.depth(), child.belief(), child.certified_tv_bound())?;
        let mut next = acc.clone();
        next.push(step)?;
        Ok((child, next))
    }

    /// Streams the roll-out of `policy` from belief `q0` and folds $G$ per $\tau$:
    /// $\mathcal{O}(H N_S d)$ time, $\mathcal{O}(N_S + N_O)$ working space.
    ///
    /// # Errors
    ///
    /// [`EfeError::Model`] for an invalid policy; [`EfeError::Prediction`] for a mismatched
    /// belief; otherwise as [`EfeEvaluator::step`].
    pub fn evaluate_policy(&mut self, q0: &SparseVec, policy: &Policy) -> EfeResult<PolicyEfe> {
        policy.validate(self.model.n_actions())?;
        let mut cursor = self.root_cursor(q0)?;
        let mut acc = EfeAccumulator::new();
        for &action in policy.steps() {
            cursor.advance(self.model, action)?;
            let step = self.step(cursor.depth(), cursor.belief(), cursor.certified_tv_bound())?;
            acc.push(step)?;
        }
        acc.finish(policy.clone())
    }

    /// Evaluates a C3 [`PolicyRollout`] report, propagating its certified TV bounds into
    /// certified objective error bounds ($\mathcal{O}(H N_S d_A)$).
    ///
    /// # Errors
    ///
    /// [`EfeError::MalformedRollout`] if the report's bound count differs from its horizon;
    /// [`EfeError::EmptyHorizon`] for an empty report; otherwise as [`EfeEvaluator::step`].
    pub fn evaluate_rollout(&mut self, rollout: &PolicyRollout) -> EfeResult<PolicyEfe> {
        if rollout.states.is_empty() {
            return Err(EfeError::EmptyHorizon);
        }
        if rollout.tv_bounds.len() != rollout.states.len() {
            return Err(EfeError::MalformedRollout {
                states: rollout.states.len(),
                bounds: rollout.tv_bounds.len(),
            });
        }
        let mut acc = EfeAccumulator::new();
        for (i, (q_s, &tv)) in rollout.states.iter().zip(&rollout.tv_bounds).enumerate() {
            let step = self.step(i + 1, q_s, tv)?;
            acc.push(step)?;
        }
        acc.finish(rollout.policy.clone())
    }

    /// Evaluates a candidate set $\Pi$ from the same belief with shared-prefix memoisation
    /// (see [`evaluate_policies`]).
    ///
    /// # Errors
    ///
    /// As [`evaluate_policies`].
    pub fn evaluate_policies(
        &mut self,
        q0: &SparseVec,
        policies: &[Policy],
    ) -> EfeResult<EfeBatch> {
        let order = prepare_batch(self.model, policies)?;
        let root = self.root_cursor(q0)?;
        let (results, steps_evaluated) = evaluate_sorted_chunk(self, &root, policies, &order)?;
        Ok(assemble_batch(results, policies, steps_evaluated, 1))
    }
}

fn check_finite_step(step: &EfeStep) -> EfeResult<()> {
    let p = &step.parts;
    let checks = [
        ("risk", p.risk),
        ("ambiguity", p.ambiguity),
        ("pragmatic value", p.pragmatic),
        ("epistemic value", p.epistemic),
        ("expected free energy", p.total),
        ("objective", step.g),
        ("error bound", step.error_bound),
    ];
    for (quantity, value) in checks {
        if !value.is_finite() {
            return Err(EfeError::NonFinite {
                quantity,
                tau: step.tau,
                value,
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Batch evaluation over a candidate set
// ---------------------------------------------------------------------------

/// Work accounting of a batch evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EfeBatchStats {
    /// Number of policies $|\Pi|$ evaluated.
    pub policies: usize,
    /// (transition + EFE) steps actually computed — distinct non-empty prefixes per worker.
    pub steps_evaluated: usize,
    /// Steps an independent evaluation would compute, $\sum_\pi H_\pi$.
    pub steps_naive: usize,
    /// Number of worker threads used.
    pub threads: usize,
}

impl EfeBatchStats {
    /// Fraction of work saved by shared-prefix memoisation, in $[0, 1)$.
    pub fn savings(&self) -> Prob {
        if self.steps_naive == 0 {
            0.0
        } else {
            1.0 - self.steps_evaluated as Prob / self.steps_naive as Prob
        }
    }
}

/// Evaluations of a candidate set $\Pi$ in the input order, plus decision helpers for
/// C5 (policy selection) and C6 (affective charge).
#[derive(Clone, Debug, PartialEq)]
pub struct EfeBatch {
    /// One [`PolicyEfe`] per input policy, same order as the input.
    pub evaluations: Vec<PolicyEfe>,
    /// Work accounting.
    pub stats: EfeBatchStats,
}

impl EfeBatch {
    /// Number of evaluated policies.
    #[inline]
    pub fn len(&self) -> usize {
        self.evaluations.len()
    }

    /// Whether the batch is empty (never true for a successfully built batch).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.evaluations.is_empty()
    }

    /// The objective vector $g(\pi)$ over $\Pi$ (input order) — the `G` consumed by C5/C6.
    pub fn g_values(&self) -> Vec<Prob> {
        self.evaluations.iter().map(|e| e.g).collect()
    }

    /// The raw decompositions over $\Pi$ (input order).
    pub fn parts(&self) -> Vec<EfeParts> {
        self.evaluations.iter().map(|e| e.parts).collect()
    }

    /// Certified error bounds over $\Pi$ (input order).
    pub fn error_bounds(&self) -> Vec<Prob> {
        self.evaluations.iter().map(|e| e.error_bound).collect()
    }

    /// Index and value of the minimum objective (lowest index on ties);
    /// `None` only for an empty batch.
    pub fn argmin(&self) -> Option<(usize, Prob)> {
        self.evaluations
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.g))
            .reduce(|best, cur| if cur.1 < best.1 { cur } else { best })
    }

    /// Policy indices sorted by ascending objective (stable: ties keep input order).
    pub fn ranking(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.evaluations.len()).collect();
        idx.sort_by(|&a, &b| self.evaluations[a].g.total_cmp(&self.evaluations[b].g));
        idx
    }

    /// Whether the arg-min policy is *certifiably* the minimiser of the exact objective:
    /// its certified upper bound lies strictly below every other policy's certified lower
    /// bound. Always `true` for a single policy; `false` on exact ties.
    pub fn is_argmin_certified(&self) -> bool {
        let Some((best, _)) = self.argmin() else {
            return false;
        };
        let upper = self.evaluations[best].upper_bound();
        self.evaluations
            .iter()
            .enumerate()
            .all(|(i, e)| i == best || e.g - e.error_bound > upper)
    }

    /// The policy with the minimum objective.
    pub fn best(&self) -> Option<&PolicyEfe> {
        self.argmin().map(|(i, _)| &self.evaluations[i])
    }
}

/// Validates the candidate set and returns its lexicographic visiting order.
fn prepare_batch<M: GenerativeModel + ?Sized>(
    model: &M,
    policies: &[Policy],
) -> EfeResult<Vec<usize>> {
    if policies.is_empty() {
        return Err(EfeError::EmptyPolicySet);
    }
    for policy in policies {
        policy.validate(model.n_actions())?;
    }
    let mut order: Vec<usize> = (0..policies.len()).collect();
    order.sort_by(|&a, &b| policies[a].steps().cmp(policies[b].steps()));
    Ok(order)
}

/// One worker's output: `(input index, evaluation)` pairs plus its step count.
type ChunkOutcome = (Vec<(usize, PolicyEfe)>, usize);

/// Trie walk over `order` (lexicographically sorted indices): each policy reuses the
/// longest common prefix (cursor + partial accumulator) of its predecessor.
/// Working space $\mathcal{O}(H (N_S + H))$.
fn evaluate_sorted_chunk<M: GenerativeModel + ?Sized>(
    eval: &mut EfeEvaluator<'_, M>,
    root: &RolloutCursor,
    policies: &[Policy],
    order: &[usize],
) -> EfeResult<ChunkOutcome> {
    let mut stack: Vec<(RolloutCursor, EfeAccumulator)> = Vec::new();
    let mut prev: &[Action] = &[];
    let mut out = Vec::with_capacity(order.len());
    let mut computed = 0usize;
    for &idx in order {
        let steps = policies[idx].steps();
        let lcp = prev
            .iter()
            .zip(steps)
            .take_while(|(a, b)| a == b)
            .count()
            .min(stack.len());
        stack.truncate(lcp);
        for &action in &steps[lcp..] {
            let (cursor, acc) = match stack.last() {
                Some((parent, parent_acc)) => eval.extend(parent, parent_acc, action)?,
                None => eval.extend(root, &EfeAccumulator::new(), action)?,
            };
            stack.push((cursor, acc));
            computed += 1;
        }
        let acc = stack.last().ok_or(EfeError::EmptyHorizon)?.1.clone();
        out.push((idx, acc.finish(policies[idx].clone())?));
        prev = steps;
    }
    Ok((out, computed))
}

fn assemble_batch(
    results: Vec<(usize, PolicyEfe)>,
    policies: &[Policy],
    steps_evaluated: usize,
    threads: usize,
) -> EfeBatch {
    let mut slots: Vec<Option<PolicyEfe>> = vec![None; policies.len()];
    for (idx, eval) in results {
        slots[idx] = Some(eval);
    }
    let evaluations: Vec<PolicyEfe> = slots.into_iter().flatten().collect();
    EfeBatch {
        stats: EfeBatchStats {
            policies: policies.len(),
            steps_evaluated,
            steps_naive: policies.iter().map(Policy::horizon).sum(),
            threads,
        },
        evaluations,
    }
}

// ---------------------------------------------------------------------------
// Public free-function API
// ---------------------------------------------------------------------------

/// **The literal C4 interface** (`ENGINEERING.md` §3): evaluates
/// $G(\pi) = \sum_\tau[\text{risk} + \text{ambiguity}]$ (Eq. (3)) over the predictive state
/// marginals $q_1..q_H$ (C3 output) and returns the summed [`EfeParts`].
///
/// Cost: $\mathcal{O}(H N_S d_A)$ (Theorem 4 / §10).
///
/// # Errors
///
/// [`EfeError::EmptyHorizon`] for an empty slice; [`EfeError::DimensionMismatch`] if a
/// marginal is not over $N_S$ states; [`EfeError::InconsistentModel`] /
/// [`EfeError::NonFinite`] for a corrupt model.
///
/// # Example — `paper.md` §K epistemic foraging
///
/// ```
/// use active_inference::efe::evaluate;
/// use active_inference::model::{epistemic_foraging_world, GenerativeModel, Policy};
/// use active_inference::predict::rollout;
///
/// let model = epistemic_foraging_world(0.9).unwrap();
/// let q0 = model.initial_ref();
/// let informative = evaluate(&model, &rollout(&model, q0, &Policy::new(vec![1])?)?)?;
/// let ambiguous = evaluate(&model, &rollout(&model, q0, &Policy::new(vec![0])?)?)?;
///
/// assert!((informative.total - 0.3251).abs() < 1e-4);   // G_inf
/// assert!((ambiguous.total - 0.6931).abs() < 1e-4);     // G_amb
/// assert!((informative.epistemic - 0.3681).abs() < 1e-4);
/// assert!(ambiguous.epistemic.abs() < 1e-12);
/// assert!(informative.identity_residual() < 1e-12);     // Theorem 4
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate<M: GenerativeModel + ?Sized>(
    model: &M,
    marginals: &[SparseVec],
) -> EfeResult<EfeParts> {
    let mut eval = EfeEvaluator::new(model, EfeOptions::exact())?;
    Ok(eval.evaluate_marginals(marginals)?.parts())
}

/// Evaluates a single horizon step for the state marginal `q_s` (reported as $\tau = 1$,
/// canonical options, identity audit enabled). $\mathcal{O}(N_S d_A)$ plus the evaluator's
/// $\mathcal{O}(N_S + N_O)$ setup — reuse an [`EfeEvaluator`] in hot loops.
///
/// # Errors
///
/// As [`evaluate`].
pub fn evaluate_marginal<M: GenerativeModel + ?Sized>(
    model: &M,
    q_s: &SparseVec,
) -> EfeResult<EfeStep> {
    let mut eval = EfeEvaluator::new(model, EfeOptions::exact().with_identity_audit(true))?;
    eval.step(1, q_s, 0.0)
}

/// Rolls `policy` out from belief `q0` (C3, streaming) and evaluates it under `options`:
/// $\mathcal{O}(H N_S d)$ time, $\mathcal{O}(N_S + N_O)$ working space.
///
/// # Errors
///
/// As [`EfeEvaluator::evaluate_policy`].
///
/// # Example — goal-directed ordering (`paper.md` §J)
///
/// ```
/// use active_inference::efe::{evaluate_policy, EfeOptions};
/// use active_inference::model::{line_world, GenerativeModel, Policy};
///
/// let model = line_world(6, 2, 0.15, 0).unwrap(); // goal reachable within H = 2
/// let opts = EfeOptions::exact();
/// let toward = evaluate_policy(&model, model.initial_ref(), &Policy::new(vec![1, 1])?, &opts)?;
/// let away = evaluate_policy(&model, model.initial_ref(), &Policy::new(vec![0, 0])?, &opts)?;
/// assert!(toward.g < away.g);
/// assert_eq!(toward.g, toward.parts.total); // canonical options: g == G bit-exactly
/// assert!(toward.is_exact());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate_policy<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    options: &EfeOptions,
) -> EfeResult<PolicyEfe> {
    EfeEvaluator::new(model, *options)?.evaluate_policy(q0, policy)
}

/// Evaluates a C3 [`PolicyRollout`] report under `options`, propagating its certified TV
/// bounds into [`PolicyEfe::error_bound`]. (`options.prune_threshold` is irrelevant here:
/// the roll-out has already been computed.)
///
/// # Errors
///
/// As [`EfeEvaluator::evaluate_rollout`].
pub fn evaluate_rollout<M: GenerativeModel + ?Sized>(
    model: &M,
    rollout: &PolicyRollout,
    options: &EfeOptions,
) -> EfeResult<PolicyEfe> {
    EfeEvaluator::new(model, *options)?.evaluate_rollout(rollout)
}

/// Evaluates every candidate policy of $\Pi$ from the same belief `q0`
/// (`paper.md` §11 step 4: "for $\pi \in \Pi$: $G(\pi)$").
///
/// Policies are visited in lexicographic order and each reuses the longest common prefix of
/// its predecessor — both the C3 roll-out state *and* the partial C4 evaluation — so the
/// work is the number of distinct non-empty prefixes $P \le \sum_\pi H_\pi \le K H$:
/// $\mathcal{O}(P N_S d)$. Results are **bit-identical** to independent
/// [`evaluate_policy`] calls and returned in input order.
///
/// # Errors
///
/// [`EfeError::EmptyPolicySet`] for $\Pi = \emptyset$; [`EfeError::Model`] for an invalid
/// policy; otherwise as [`evaluate_policy`].
///
/// # Example
///
/// ```
/// use active_inference::efe::{evaluate_policies, EfeOptions};
/// use active_inference::model::{line_world, GenerativeModel, Policy};
///
/// let model = line_world(8, 2, 0.1, 0).unwrap();
/// let pis = vec![
///     Policy::new(vec![0, 0])?,
///     Policy::new(vec![1, 1])?,
///     Policy::new(vec![1, 0])?,
/// ];
/// let batch = evaluate_policies(&model, model.initial_ref(), &pis, &EfeOptions::exact())?;
/// assert_eq!(batch.argmin().unwrap().0, 1);     // (right, right) minimises G
/// assert!(batch.is_argmin_certified());
/// assert_eq!(batch.stats.steps_naive, 6);
/// assert_eq!(batch.stats.steps_evaluated, 5);   // prefix (1) shared
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate_policies<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &EfeOptions,
) -> EfeResult<EfeBatch> {
    EfeEvaluator::new(model, *options)?.evaluate_policies(q0, policies)
}

/// Multi-threaded [`evaluate_policies`] for thread-safe (`Sync`) models.
///
/// The lexicographically sorted candidate set is split into contiguous chunks (prefix
/// sharing is preserved inside each chunk) evaluated on scoped threads, each with its own
/// [`EfeEvaluator`]. `threads = 0` uses [`std::thread::available_parallelism`]. Output is in
/// input order and **bit-identical** to the sequential result.
///
/// # Errors
///
/// As [`evaluate_policies`]; [`EfeError::WorkerPanicked`] if a worker panics.
pub fn evaluate_policies_parallel<M: GenerativeModel + Sync + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &EfeOptions,
    threads: usize,
) -> EfeResult<EfeBatch> {
    let constants = Constants::from_model(model)?;
    let order = prepare_batch(model, policies)?;
    let requested = if threads == 0 {
        thread::available_parallelism().map_or(1, NonZeroUsize::get)
    } else {
        threads
    };
    let workers = requested.clamp(1, order.len());
    let mut root_eval = EfeEvaluator::with_constants(model, *options, constants);
    let root = root_eval.root_cursor(q0)?;
    if workers == 1 {
        let (results, steps) = evaluate_sorted_chunk(&mut root_eval, &root, policies, &order)?;
        return Ok(assemble_batch(results, policies, steps, 1));
    }
    let chunk = order.len().div_ceil(workers);
    let outcomes: Vec<EfeResult<ChunkOutcome>> = thread::scope(|scope| {
        let handles: Vec<_> = order
            .chunks(chunk)
            .map(|part| {
                let root = &root;
                let options = *options;
                scope.spawn(move || {
                    let mut eval = EfeEvaluator::with_constants(model, options, constants);
                    evaluate_sorted_chunk(&mut eval, root, policies, part)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Err(EfeError::WorkerPanicked)))
            .collect()
    });
    let used = outcomes.len();
    let mut results = Vec::with_capacity(policies.len());
    let mut steps = 0usize;
    for outcome in outcomes {
        let (part, s) = outcome?;
        results.extend(part);
        steps += s;
    }
    Ok(assemble_batch(results, policies, steps, used))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{epistemic_foraging_world, ergodic_chain_world, line_world};
    use crate::predict::{RolloutOptions, rollout, rollout_with};

    /// Dense reference of Eq. (3) / Theorem 4 straight from the definitions.
    fn dense_reference<M: GenerativeModel + ?Sized>(model: &M, q_s: &SparseVec) -> EfeParts {
        let n_o = model.n_observations();
        let a = model.likelihood();
        let ln_p = model.log_preferences();
        let qs = q_s.to_dense();
        let qo: Vec<Prob> = (0..n_o)
            .map(|o| qs.iter().enumerate().map(|(s, q)| a.prob(s, o) * q).sum())
            .collect();
        let mut risk = 0.0;
        let mut prag = 0.0;
        for (o, &q) in qo.iter().enumerate() {
            if q > 0.0 {
                risk += q * (q.ln() - ln_p[o]);
                prag += q * ln_p[o];
            }
        }
        let row_entropy = |s: usize| -> Prob {
            (0..n_o)
                .map(|o| a.prob(s, o))
                .filter(|&p| p > 0.0)
                .map(|p| -p * p.ln())
                .sum()
        };
        let amb: Prob = qs.iter().enumerate().map(|(s, q)| q * row_entropy(s)).sum();
        // Posterior form: E_{q_o} KL(q(s|o) || q(s)).
        let mut epi = 0.0;
        for (o, &q_o) in qo.iter().enumerate() {
            if q_o <= 0.0 {
                continue;
            }
            for (s, &q) in qs.iter().enumerate() {
                let post = a.prob(s, o) * q / q_o;
                if post > 0.0 {
                    epi += q_o * post * (post / q).ln();
                }
            }
        }
        EfeParts {
            risk,
            ambiguity: amb,
            pragmatic: prag,
            epistemic: epi,
            total: risk + amb,
        }
    }

    fn close(a: &EfeParts, b: &EfeParts, tol: Prob) -> bool {
        (a.risk - b.risk).abs() < tol
            && (a.ambiguity - b.ambiguity).abs() < tol
            && (a.pragmatic - b.pragmatic).abs() < tol
            && (a.epistemic - b.epistemic).abs() < tol
            && (a.total - b.total).abs() < tol
    }

    #[test]
    fn step_matches_dense_definitions_and_theorem_4() {
        let model = ergodic_chain_world(12, 0.3, 0.7).unwrap();
        let q = SparseVec::from_pairs(12, [(0, 0.2), (3, 0.5), (11, 0.3)]).unwrap();
        let step = evaluate_marginal(&model, &q).unwrap();
        let reference = dense_reference(&model, &q);
        assert!(
            close(&step.parts, &reference, 1e-13),
            "{step:?} vs {reference:?}"
        );
        assert!(step.parts.identity_residual() < 1e-13);
        assert!(step.identity_residual.unwrap() < 1e-13);
        assert!(step.parts.satisfies_sign_constraints());
        assert!(step.parts.epistemic > 0.1);
    }

    #[test]
    fn literal_interface_sums_steps() {
        let model = line_world(6, 5, 0.15, 0).unwrap();
        let pi = Policy::new(vec![1, 1, 0]).unwrap();
        let marginals = rollout(&model, model.initial_ref(), &pi).unwrap();
        let parts = evaluate(&model, &marginals).unwrap();
        let manual: EfeParts = marginals.iter().map(|q| dense_reference(&model, q)).sum();
        assert!(close(&parts, &manual, 1e-12));
        assert!(parts.total >= 0.0);
        assert_eq!(evaluate(&model, &[]), Err(EfeError::EmptyHorizon));
    }

    #[test]
    fn epistemic_foraging_numbers_match_paper() {
        let model = epistemic_foraging_world(0.9).unwrap();
        let q0 = model.initial_ref();
        let opts = EfeOptions::exact().with_identity_audit(true);
        let inf = evaluate_policy(&model, q0, &Policy::new(vec![1]).unwrap(), &opts).unwrap();
        let amb = evaluate_policy(&model, q0, &Policy::new(vec![0]).unwrap(), &opts).unwrap();
        assert!((inf.g - 0.325_083).abs() < 1e-6);
        assert!((amb.g - std::f64::consts::LN_2).abs() < 1e-12);
        assert!((inf.parts.epistemic - 0.368_064).abs() < 1e-6);
        assert!(amb.parts.epistemic < 1e-15);
        assert!(inf.max_identity_residual().unwrap() < 1e-13);
    }

    #[test]
    fn accumulator_extend_and_batch_are_bit_identical() {
        let model = ergodic_chain_world(30, 0.25, 0.8).unwrap();
        let q0 = SparseVec::point_mass(30, 4).unwrap();
        let pis: Vec<Policy> = [[0, 1, 1], [1, 1, 0], [1, 1, 1], [0, 1, 0], [1, 1, 1]]
            .iter()
            .map(|s| Policy::new(s.to_vec()).unwrap())
            .collect();
        let opts = EfeOptions::exact();
        let batch = evaluate_policies(&model, &q0, &pis, &opts).unwrap();
        let par = evaluate_policies_parallel(&model, &q0, &pis, &opts, 3).unwrap();
        for (i, pi) in pis.iter().enumerate() {
            let single = evaluate_policy(&model, &q0, pi, &opts).unwrap();
            assert_eq!(batch.evaluations[i], single);
            assert_eq!(par.evaluations[i], single);
            let marg = rollout(&model, &q0, pi).unwrap();
            assert_eq!(evaluate(&model, &marg).unwrap(), single.parts);
        }
        assert!(batch.stats.steps_evaluated < batch.stats.steps_naive);
    }

    #[test]
    fn options_validate_and_canonical_is_bit_exact() {
        assert!(EfeOptions::exact().with_discount(0.0).is_err());
        assert!(EfeOptions::exact().with_discount(1.5).is_err());
        assert!(EfeOptions::exact().with_discount(Prob::NAN).is_err());
        assert!(EfeOptions::exact().with_weights(-1.0, 1.0).is_err());
        assert!(
            EfeOptions::exact()
                .with_weights(1.0, Prob::INFINITY)
                .is_err()
        );
        assert!(EfeOptions::exact().with_prune_threshold(1.0).is_err());
        assert!(EfeOptions::exact().is_canonical());
        let model = line_world(6, 5, 0.15, 0).unwrap();
        let pi = Policy::new(vec![1, 1, 1]).unwrap();
        let canon =
            evaluate_policy(&model, model.initial_ref(), &pi, &EfeOptions::exact()).unwrap();
        assert_eq!(canon.g.to_bits(), canon.parts.total.to_bits());
        let disc = EfeOptions::exact().with_discount(0.5).unwrap();
        let d = evaluate_policy(&model, model.initial_ref(), &pi, &disc).unwrap();
        let expect: Prob = canon
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| 0.5f64.powi(i as i32) * s.parts.total)
            .sum();
        assert!((d.g - expect).abs() < 1e-12);
        assert_eq!(d.parts, canon.parts);
    }

    #[test]
    fn pruned_rollout_error_is_certified() {
        let model = ergodic_chain_world(60, 0.45, 0.6).unwrap();
        let q0 = SparseVec::point_mass(60, 0).unwrap();
        let pi = Policy::new(vec![1; 8]).unwrap();
        let exact = evaluate_policy(&model, &q0, &pi, &EfeOptions::exact()).unwrap();
        let opts = EfeOptions::exact().with_prune_threshold(0.02).unwrap();
        let pruned = evaluate_policy(&model, &q0, &pi, &opts).unwrap();
        assert!(pruned.error_bound > 0.0);
        assert!((pruned.g - exact.g).abs() <= pruned.error_bound);
        assert!(pruned.lower_bound() <= exact.g && exact.g <= pruned.upper_bound());
        // The same report from a C3 PolicyRollout.
        let ropts = RolloutOptions::default()
            .with_prune_threshold(0.02)
            .unwrap();
        let r = rollout_with(&model, &q0, &pi, &ropts).unwrap();
        let from_report = evaluate_rollout(&model, &r, &EfeOptions::exact()).unwrap();
        assert_eq!(from_report.g, pruned.g);
        assert_eq!(from_report.error_bound, pruned.error_bound);
    }

    #[test]
    fn entropy_continuity_bound_is_monotone_and_capped() {
        let m = 7;
        let mut prev = 0.0;
        for k in 0..=100 {
            let d = k as Prob / 100.0;
            let b = entropy_continuity_bound(d, m).unwrap();
            assert!(b + 1e-15 >= prev);
            assert!(b <= (m as Prob).ln() + 1e-15);
            prev = b;
        }
        assert_eq!(entropy_continuity_bound(0.3, 1).unwrap(), 0.0);
        assert!(entropy_continuity_bound(Prob::NAN, 3).is_err());
    }

    #[test]
    fn errors_are_typed() {
        let model = line_world(5, 4, 0.1, 0).unwrap();
        let wrong = SparseVec::point_mass(4, 0).unwrap();
        assert!(matches!(
            evaluate(&model, std::slice::from_ref(&wrong)),
            Err(EfeError::DimensionMismatch {
                tau: 1,
                expected: 5,
                actual: 4
            })
        ));
        let pi = Policy::new(vec![1]).unwrap();
        assert!(matches!(
            evaluate_policy(&model, &wrong, &pi, &EfeOptions::exact()),
            Err(EfeError::Prediction(_))
        ));
        let bad = Policy::new(vec![7]).unwrap();
        assert!(matches!(
            evaluate_policy(&model, model.initial_ref(), &bad, &EfeOptions::exact()),
            Err(EfeError::Model(_))
        ));
        assert_eq!(
            evaluate_policies(&model, model.initial_ref(), &[], &EfeOptions::exact()),
            Err(EfeError::EmptyPolicySet)
        );
        let mut eval = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let q = model.initial_ref().clone();
        assert!(eval.step(0, &q, 0.0).is_err());
        assert!(eval.step(1, &q, -0.1).is_err());
        let mut acc = EfeAccumulator::new();
        let s2 = eval.step(2, &q, 0.0).unwrap();
        assert_eq!(
            acc.push(s2),
            Err(EfeError::StepOutOfOrder {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(acc.finish(pi), Err(EfeError::EmptyHorizon));
    }

    #[test]
    fn stamp_generation_wraparound_is_safe() {
        let model = line_world(5, 4, 0.1, 0).unwrap();
        let mut eval = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let q = SparseVec::uniform(5).unwrap();
        let before = eval.step(1, &q, 0.0).unwrap();
        eval.generation = u32::MAX - 1;
        let a = eval.step(1, &q, 0.0).unwrap();
        let b = eval.step(1, &q, 0.0).unwrap();
        assert_eq!(before, a);
        assert_eq!(before, b);
    }
}
