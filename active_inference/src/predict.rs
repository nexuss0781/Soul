//! **C3 `Prediction`** — policy roll-out (predictive state marginals).
//!
//! Given the current belief $q_0$ (the C2 causal posterior over $s_0$) and a candidate
//! policy $\pi = (a_1, \dots, a_H)$, computes the predictive state marginals by forward
//! propagation through the action-conditioned transitions $B$ — `paper.md` §5, Eq. (2):
//!
//! $$q_\tau(s_\tau \mid \pi) = \sum_{s_{\tau-1}} p(s_\tau \mid s_{\tau-1}, a_\tau)\,
//!   q_{\tau-1}(s_{\tau-1} \mid \pi), \qquad \tau = 1, \dots, H,$$
//!
//! (action $a_\tau$ is the $\tau$-th entry of $\pi$, so $q_1 = B_{a_1} q_0$ — identical to
//! `verify/verify_engine.py` `roll_forward`), together with the predicted observation
//! distributions
//!
//! $$q_\tau(o_\tau \mid \pi) = \sum_s A_{os}\, q_\tau(s_\tau \mid \pi).$$
//!
//! No observation is conditioned on: this is pure prediction, the input that
//! **C4 `ExpectedFreeEnergy`** turns into risk + ambiguity and that **C8
//! `CandidateGenerator`** extends depth-by-depth during beam search.
//!
//! # Guarantees (`paper.md` Theorem 3, §10; `ENGINEERING.md` §3 C3, §4)
//!
//! - **Exactness.** Each step is an exact sparse matrix–vector product; the marginals are
//!   the exact predictive distributions of the generative model (no approximation unless
//!   certified pruning is explicitly requested, see below).
//! - **Time.** All $H$ state marginals cost $\mathcal{O}(H N_S d_B)$; the observation
//!   predictions cost $\mathcal{O}(H N_S d_A)$ — linear in the model support, no dense
//!   $N_S \times N_S$ work, no quadratic term.
//! - **Space.** The streaming paths ([`rollout_fold`], [`RolloutIter`], [`RolloutCursor`])
//!   hold $\mathcal{O}(N_S)$ — the bound of the `ENGINEERING.md` §4 budget. The
//!   materialising paths ([`rollout`], [`rollout_with`]) return all $H$ marginals,
//!   $\mathcal{O}(H N_S)$, by construction of their output.
//! - **Soundness.** Every failure (dimension mismatch, out-of-bounds action, empty
//!   policy, invalid option) is a typed [`PredictionError`] — never a silent `NaN`
//!   (`paper.md` §13.2). The model is read **read-only**.
//!
//! # Certified support pruning (engineering extension)
//!
//! For very large diffusive models the support of $q_\tau$ can grow towards $N_S$. With
//! [`RolloutOptions::with_prune_threshold`]`(ε)`, after each step every state of mass
//! $< ε$ is dropped and the remainder renormalised (the arg-max state is always kept).
//! If $\delta_k$ is the mass removed at step $k$, then exactly
//! $\mathrm{TV}(\mathrm{prune}(q), q) = \delta_k$, and since every Markov kernel is a
//! contraction in total variation (data-processing inequality), by induction
//!
//! $$\mathrm{TV}\big(\tilde q_\tau(\cdot \mid \pi),\, q_\tau(\cdot \mid \pi)\big) \le
//!   \sum_{k=1}^{\tau} \delta_k ,$$
//!
//! and the same bound holds for the predicted observations ($A$ is also a Markov
//! kernel). The bound is accumulated and reported per step
//! ([`PolicyRollout::tv_bounds`]), so downstream components always know the exact
//! worst-case error they are working with. The default ($ε = 0$) is exact.
//!
//! # Module map
//!
//! - [`rollout`] — the literal C3 interface: `Vec` of $H$ state marginals.
//! - [`rollout_with`] + [`RolloutOptions`] → [`PolicyRollout`] — full report (state and
//!   observation marginals, entropies, supports, certified error bounds).
//! - [`predict_observation`] / [`predict_observations`] — Theorem 3 second clause.
//! - [`rollout_fold`] / [`rollout_iter`] ([`RolloutIter`]) — $\mathcal{O}(N_S)$-space
//!   streaming roll-out (C4 can fold $G$ per $\tau$ without materialising).
//! - [`RolloutCursor`] — incremental prefix state with `advance` / `branch` in
//!   $\mathcal{O}(N_S d_B)$, the hook C8 beam search uses to extend top-$K$ prefixes.
//! - [`rollout_batch`] / [`rollout_batch_parallel`] → [`RolloutBatch`] — candidate-set
//!   roll-out with shared-prefix memoisation and deterministic multi-threading.
//! - [`prune_support`] — the certified pruning primitive.
//! - [`PredictionError`] / [`PredictionResult`] — exhaustive algebraic errors.

use std::error::Error;
use std::fmt;
use std::iter::FusedIterator;
use std::num::NonZeroUsize;
use std::thread;

use crate::model::math::compensated_sum;
use crate::model::{Action, GenerativeModel, ModelError, Policy, Prob, SparseVec};

/// Result alias for **C3 `Prediction`** operations.
pub type PredictionResult<T> = Result<T, PredictionError>;

/// Exhaustive algebraic error type for **C3 `Prediction`**.
///
/// Wraps every C1 substrate failure ([`ModelError`]: dimension mismatch, out-of-bounds
/// action, empty policy, …) and adds the prediction-specific failures. Per `paper.md`
/// §13.2, an ill-formed roll-out is always an explicit typed error.
#[derive(Clone, Debug, PartialEq)]
pub enum PredictionError {
    /// A C1 generative-model substrate error.
    Model(ModelError),
    /// A batch roll-out was requested over an empty candidate set $\Pi = \emptyset$.
    EmptyPolicySet,
    /// The certified pruning threshold is not finite or lies outside $[0, 1)$.
    InvalidPruneThreshold {
        /// The rejected threshold value.
        value: Prob,
    },
    /// A worker thread of [`rollout_batch_parallel`] panicked.
    WorkerPanicked,
}

impl fmt::Display for PredictionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(err) => write!(f, "prediction: {err}"),
            Self::EmptyPolicySet => write!(f, "prediction: candidate policy set is empty"),
            Self::InvalidPruneThreshold { value } => write!(
                f,
                "prediction: prune threshold {value} must be finite and lie in [0, 1)"
            ),
            Self::WorkerPanicked => write!(f, "prediction: a parallel roll-out worker panicked"),
        }
    }
}

impl Error for PredictionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::EmptyPolicySet | Self::InvalidPruneThreshold { .. } | Self::WorkerPanicked => {
                None
            }
        }
    }
}

impl From<ModelError> for PredictionError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

// ---------------------------------------------------------------------------
// Validation and the single propagation primitive
// ---------------------------------------------------------------------------

#[inline]
fn validate_belief<M: GenerativeModel + ?Sized>(
    model: &M,
    belief: &SparseVec,
    context: &'static str,
) -> PredictionResult<()> {
    if belief.dimension() != model.n_states() {
        return Err(ModelError::DimensionMismatch {
            context,
            expected: model.n_states(),
            actual: belief.dimension(),
        }
        .into());
    }
    Ok(())
}

#[inline]
fn validate_action<M: GenerativeModel + ?Sized>(
    model: &M,
    action: Action,
    context: &'static str,
) -> PredictionResult<()> {
    if action >= model.n_actions() {
        return Err(ModelError::IndexOutOfBounds {
            context,
            index: action,
            bound: model.n_actions(),
        }
        .into());
    }
    Ok(())
}

#[inline]
fn validate_policy<M: GenerativeModel + ?Sized>(
    model: &M,
    policy: &Policy,
) -> PredictionResult<()> {
    policy.validate(model.n_actions())?;
    Ok(())
}

#[inline]
fn validate_threshold(value: Prob) -> PredictionResult<()> {
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(PredictionError::InvalidPruneThreshold { value })
    }
}

/// Certified support pruning: drops every entry of mass $< ε$ (always keeping the
/// arg-max entry) and renormalises.
///
/// Returns `(pruned, δ)` where $\delta$ is the removed mass; exactly
/// $\mathrm{TV}(\mathrm{pruned}, q) = \delta < 1$. With $ε = 0$ (or when nothing falls
/// below $ε$) the input is returned unchanged with $\delta = 0$. Runs in
/// $\mathcal{O}(\mathrm{nnz}(q))$.
///
/// # Errors
///
/// [`PredictionError::InvalidPruneThreshold`] unless $ε \in [0, 1)$ is finite.
///
/// # Example
///
/// ```
/// use active_inference::model::SparseVec;
/// use active_inference::predict::prune_support;
///
/// let q = SparseVec::from_dense(&[0.6, 0.39, 0.01]).unwrap();
/// let (p, delta) = prune_support(q.clone(), 0.05).unwrap();
/// assert!((delta - 0.01).abs() < 1e-15);
/// assert_eq!(p.nnz(), 2);
/// assert!((p.total_variation(&q).unwrap() - delta).abs() < 1e-12);
/// ```
pub fn prune_support(q: SparseVec, threshold: Prob) -> PredictionResult<(SparseVec, Prob)> {
    validate_threshold(threshold)?;
    Ok(prune_unchecked(q, threshold))
}

fn prune_unchecked(q: SparseVec, threshold: Prob) -> (SparseVec, Prob) {
    if threshold <= 0.0 || q.mass().iter().all(|&m| m >= threshold) {
        return (q, 0.0);
    }
    let (argmax, _) = q.argmax();
    let mut support = Vec::with_capacity(q.nnz());
    let mut mass = Vec::with_capacity(q.nnz());
    let mut dropped = Vec::new();
    for (s, m) in q.iter() {
        if m >= threshold || s == argmax {
            support.push(s);
            mass.push(m);
        } else {
            dropped.push(m);
        }
    }
    let kept = compensated_sum(&mass);
    let delta = compensated_sum(&dropped).clamp(0.0, 1.0);
    for m in &mut mass {
        *m /= kept;
    }
    (
        SparseVec::from_canonical_trusted(q.dimension(), support, mass),
        delta,
    )
}

/// One roll-out step: $q' = \mathrm{prune}_ε(B_u q)$; returns `(q', δ)`.
#[inline]
fn propagate<M: GenerativeModel + ?Sized>(
    model: &M,
    belief: &SparseVec,
    action: Action,
    threshold: Prob,
) -> PredictionResult<(SparseVec, Prob)> {
    let next = model.try_transition(action)?.push_forward(belief)?;
    Ok(prune_unchecked(next, threshold))
}

// ---------------------------------------------------------------------------
// Core interface (ENGINEERING.md §3 C3)
// ---------------------------------------------------------------------------

/// Policy roll-out — the **C3 specification interface** (`ENGINEERING.md` §3 C3,
/// `paper.md` Eq. (2), **Theorem 3**).
///
/// Returns $[q_1(s_1 \mid \pi), \dots, q_H(s_H \mid \pi)]$ with $q_\tau = B_{a_\tau}
/// q_{\tau-1}$, exactly, in $\mathcal{O}(H N_S d_B)$ time. The interface sketch's bare
/// return is upgraded to an algebraic `Result` (`paper.md` §13.2).
///
/// # Errors
///
/// [`PredictionError::Model`] if `q0` does not have dimension $N_S$, the policy is
/// empty, or an action is $\ge N_U$.
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::predict::rollout;
///
/// let model = line_world(6, 5, 0.1, 0).unwrap();
/// let pi = Policy::new(vec![1, 1, 0]).unwrap(); // right, right, left
/// let marginals = rollout(&model, model.initial_ref(), &pi).unwrap();
/// assert_eq!(marginals.len(), 3);
/// assert_eq!(marginals[1].argmax(), (2, 1.0));
/// assert_eq!(marginals[2].argmax(), (1, 1.0));
/// ```
pub fn rollout<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
) -> PredictionResult<Vec<SparseVec>> {
    validate_belief(model, q0, "predict::rollout(q0)")?;
    validate_policy(model, policy)?;
    let mut marginals: Vec<SparseVec> = Vec::with_capacity(policy.horizon());
    for &action in policy.steps() {
        let prev = marginals.last().unwrap_or(q0);
        let (next, _) = propagate(model, prev, action, 0.0)?;
        marginals.push(next);
    }
    Ok(marginals)
}

/// Predicted observation distribution $q(o) = \sum_s A_{os}\, q(s)$
/// (`paper.md` Theorem 3, second clause) in $\mathcal{O}(\mathrm{nnz}(q)\, d_A)$.
///
/// # Errors
///
/// [`PredictionError::Model`] if `state_belief` does not have dimension $N_S$.
///
/// # Example
///
/// ```
/// use active_inference::model::{epistemic_foraging_world, SparseVec};
/// use active_inference::predict::predict_observation;
///
/// let model = epistemic_foraging_world(0.9).unwrap();
/// let q = SparseVec::point_mass(4, 2).unwrap(); // informative modality, cause h0
/// let qo = predict_observation(&model, &q).unwrap();
/// assert!((qo.prob(0) - 0.9).abs() < 1e-12);
/// ```
pub fn predict_observation<M: GenerativeModel + ?Sized>(
    model: &M,
    state_belief: &SparseVec,
) -> PredictionResult<SparseVec> {
    validate_belief(model, state_belief, "predict::predict_observation")?;
    Ok(model.likelihood().push_forward(state_belief)?)
}

/// Predicted observation distributions $[q_1(o \mid \pi), \dots, q_H(o \mid \pi)]$ for a
/// sequence of state marginals, in $\mathcal{O}(H N_S d_A)$ (`paper.md` Theorem 3).
///
/// # Errors
///
/// [`PredictionError::Model`] if any marginal does not have dimension $N_S$.
pub fn predict_observations<M: GenerativeModel + ?Sized>(
    model: &M,
    state_marginals: &[SparseVec],
) -> PredictionResult<Vec<SparseVec>> {
    state_marginals
        .iter()
        .map(|q| predict_observation(model, q))
        .collect()
}

// ---------------------------------------------------------------------------
// Options and the full report
// ---------------------------------------------------------------------------

/// Configuration of a full roll-out ([`rollout_with`], [`rollout_batch`]).
///
/// The [`Default`] is **exact** ($ε = 0$) and predicts observations — the complete input
/// C4 needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RolloutOptions {
    predict_observations: bool,
    prune_threshold: Prob,
}

impl Default for RolloutOptions {
    fn default() -> Self {
        Self::exact()
    }
}

impl RolloutOptions {
    /// Exact roll-out with observation predictions (the default).
    #[inline]
    pub const fn exact() -> Self {
        Self {
            predict_observations: true,
            prune_threshold: 0.0,
        }
    }

    /// Exact roll-out of state marginals only (no $A$ pass).
    #[inline]
    pub const fn states_only() -> Self {
        Self {
            predict_observations: false,
            prune_threshold: 0.0,
        }
    }

    /// Sets whether observation predictions $q_\tau(o \mid \pi)$ are computed.
    #[inline]
    #[must_use]
    pub const fn with_observations(mut self, enabled: bool) -> Self {
        self.predict_observations = enabled;
        self
    }

    /// Enables certified support pruning with threshold $ε \in [0, 1)$ (module docs).
    ///
    /// # Errors
    ///
    /// [`PredictionError::InvalidPruneThreshold`] unless $ε$ is finite and in $[0, 1)$.
    pub fn with_prune_threshold(mut self, threshold: Prob) -> PredictionResult<Self> {
        validate_threshold(threshold)?;
        self.prune_threshold = threshold;
        Ok(self)
    }

    /// Whether observation predictions are computed.
    #[inline]
    pub const fn predicts_observations(&self) -> bool {
        self.predict_observations
    }

    /// The certified pruning threshold $ε$ ($0$ = exact).
    #[inline]
    pub const fn prune_threshold(&self) -> Prob {
        self.prune_threshold
    }

    /// Whether the roll-out is exact (no pruning).
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.prune_threshold == 0.0
    }
}

/// Full roll-out report of one policy (output of [`rollout_with`] / [`rollout_batch`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyRollout {
    /// The rolled-out policy $\pi = (a_1, \dots, a_H)$.
    pub policy: Policy,
    /// Predictive state marginals $q_\tau(s_\tau \mid \pi)$, index `τ - 1` for
    /// $\tau = 1..H$.
    pub states: Vec<SparseVec>,
    /// Predicted observation distributions $q_\tau(o_\tau \mid \pi)$ (index `τ - 1`), when
    /// requested by [`RolloutOptions`].
    pub observations: Option<Vec<SparseVec>>,
    /// Cumulative certified total-variation bounds
    /// $\mathrm{TV}(\tilde q_\tau, q_\tau) \le \sum_{k \le \tau} \delta_k$ (index `τ - 1`);
    /// all exactly `0.0` for an exact roll-out.
    pub tv_bounds: Vec<Prob>,
}

impl PolicyRollout {
    /// Planning horizon $H$.
    #[inline]
    pub fn horizon(&self) -> usize {
        self.states.len()
    }

    /// State marginal $q_\tau(s \mid \pi)$ for $\tau \in 1..=H$ (`None` otherwise).
    #[inline]
    pub fn state(&self, tau: usize) -> Option<&SparseVec> {
        tau.checked_sub(1).and_then(|i| self.states.get(i))
    }

    /// Observation prediction $q_\tau(o \mid \pi)$ for $\tau \in 1..=H$ (`None` if out of
    /// range or not computed).
    #[inline]
    pub fn observation(&self, tau: usize) -> Option<&SparseVec> {
        let i = tau.checked_sub(1)?;
        self.observations.as_ref()?.get(i)
    }

    /// Terminal state marginal $q_H(s \mid \pi)$ (`None` only for a hand-built empty
    /// report; every roll-out produced by this module has $H \ge 1$).
    #[inline]
    pub fn terminal_state(&self) -> Option<&SparseVec> {
        self.states.last()
    }

    /// Shannon entropies $H[q_\tau(s \mid \pi)]$ (nats), $\tau = 1..H$.
    pub fn state_entropies(&self) -> Vec<Prob> {
        self.states.iter().map(SparseVec::entropy).collect()
    }

    /// Support sizes $|\mathrm{supp}\, q_\tau(s \mid \pi)|$, $\tau = 1..H$.
    pub fn support_sizes(&self) -> Vec<usize> {
        self.states.iter().map(SparseVec::nnz).collect()
    }

    /// Certified total-variation error bound of the terminal marginal ($0$ if exact).
    #[inline]
    pub fn certified_tv_bound(&self) -> Prob {
        self.tv_bounds.last().copied().unwrap_or(0.0)
    }

    /// Whether every marginal is exact (no mass was pruned).
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.certified_tv_bound() == 0.0
    }
}

/// Full policy roll-out under `options` (`paper.md` §5, **Theorem 3**): state marginals,
/// optional observation predictions, and certified error bounds.
///
/// Cost: $\mathcal{O}(H N_S d_B)$ (+ $\mathcal{O}(H N_S d_A)$ with observations).
///
/// # Errors
///
/// As [`rollout`].
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::predict::{rollout_with, RolloutOptions};
///
/// let model = line_world(8, 7, 0.1, 0).unwrap();
/// let pi = Policy::new(vec![1, 1]).unwrap();
/// let r = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::exact()).unwrap();
/// assert_eq!(r.horizon(), 2);
/// assert!(r.is_exact());
/// assert!((r.observation(2).unwrap().prob(2) - 0.9).abs() < 1e-12);
/// ```
pub fn rollout_with<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    options: &RolloutOptions,
) -> PredictionResult<PolicyRollout> {
    validate_belief(model, q0, "predict::rollout_with(q0)")?;
    validate_policy(model, policy)?;
    validate_threshold(options.prune_threshold)?;
    extend_rollout(model, q0, policy, options, None)
}

/// Builds a [`PolicyRollout`] for an already-validated `policy`, reusing the first
/// `lcp` steps of `shared` (a roll-out of a policy with the same length-`lcp` prefix).
fn extend_rollout<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    options: &RolloutOptions,
    shared: Option<(&PolicyRollout, usize)>,
) -> PredictionResult<PolicyRollout> {
    let h = policy.horizon();
    let mut states = Vec::with_capacity(h);
    let mut tv_bounds = Vec::with_capacity(h);
    let mut observations = options.predict_observations.then(|| Vec::with_capacity(h));

    if let Some((prefix, lcp)) = shared {
        states.extend_from_slice(&prefix.states[..lcp]);
        tv_bounds.extend_from_slice(&prefix.tv_bounds[..lcp]);
        if let (Some(obs), Some(prev)) = (observations.as_mut(), prefix.observations.as_ref()) {
            obs.extend_from_slice(&prev[..lcp]);
        }
    }

    for &action in &policy.steps()[states.len()..] {
        let prev = states.last().unwrap_or(q0);
        let (next, delta) = propagate(model, prev, action, options.prune_threshold)?;
        let bound = tv_bounds.last().copied().unwrap_or(0.0) + delta;
        tv_bounds.push(bound.min(1.0));
        states.push(next);
    }

    if let Some(obs) = observations.as_mut() {
        for q in &states[obs.len()..] {
            obs.push(model.likelihood().push_forward(q)?);
        }
    }

    Ok(PolicyRollout {
        policy: policy.clone(),
        states,
        observations,
        tv_bounds,
    })
}

// ---------------------------------------------------------------------------
// O(N_S)-space streaming
// ---------------------------------------------------------------------------

/// Streaming roll-out fold in $\mathcal{O}(N_S)$ space (`ENGINEERING.md` §4 space bound).
///
/// Calls `f(acc, τ, &q_τ)` for $\tau = 1..H$ while holding only the current marginal —
/// the path C4 uses to accumulate $G(\pi) = \sum_\tau G_\tau$ without materialising all
/// $H$ marginals. Exact; $\mathcal{O}(H N_S d_B)$ time plus the cost of `f`.
///
/// # Errors
///
/// As [`rollout`], plus any error returned by `f` (which stops the fold).
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::predict::rollout_fold;
///
/// let model = line_world(10, 9, 0.0, 0).unwrap();
/// let pi = Policy::new(vec![1, 1, 1]).unwrap();
/// // Expected position at each step, summed: 1 + 2 + 3.
/// let total = rollout_fold(&model, model.initial_ref(), &pi, 0.0, |acc, _tau, q| {
///     Ok(acc + q.iter().map(|(s, p)| s as f64 * p).sum::<f64>())
/// })
/// .unwrap();
/// assert!((total - 6.0).abs() < 1e-12);
/// ```
pub fn rollout_fold<M, B, F>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    init: B,
    mut f: F,
) -> PredictionResult<B>
where
    M: GenerativeModel + ?Sized,
    F: FnMut(B, usize, &SparseVec) -> PredictionResult<B>,
{
    validate_belief(model, q0, "predict::rollout_fold(q0)")?;
    validate_policy(model, policy)?;
    let mut acc = init;
    let mut current: Option<SparseVec> = None;
    for (i, &action) in policy.steps().iter().enumerate() {
        let (next, _) = propagate(model, current.as_ref().unwrap_or(q0), action, 0.0)?;
        acc = f(acc, i + 1, &next)?;
        current = Some(next);
    }
    Ok(acc)
}

/// Lazy roll-out iterator yielding `(τ, q_τ(s | π))` for $\tau = 1..H$ (see
/// [`rollout_iter`]). Holds one marginal at a time — $\mathcal{O}(N_S)$ space. Fused:
/// after an error or the last step it yields `None`.
#[derive(Debug)]
pub struct RolloutIter<'a, M: GenerativeModel + ?Sized> {
    model: &'a M,
    q0: &'a SparseVec,
    policy: &'a Policy,
    current: Option<SparseVec>,
    next_index: usize,
    failed: bool,
}

/// Creates a validated lazy roll-out iterator ([`RolloutIter`]).
///
/// # Errors
///
/// As [`rollout`] — validation is performed eagerly, so iteration only fails on a
/// substrate error (never for a valid model).
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::predict::rollout_iter;
///
/// let model = line_world(5, 4, 0.0, 0).unwrap();
/// let pi = Policy::new(vec![1, 1]).unwrap();
/// let steps: Vec<_> = rollout_iter(&model, model.initial_ref(), &pi)
///     .unwrap()
///     .collect::<Result<_, _>>()
///     .unwrap();
/// assert_eq!(steps[1].0, 2);
/// assert_eq!(steps[1].1.argmax(), (2, 1.0));
/// ```
pub fn rollout_iter<'a, M: GenerativeModel + ?Sized>(
    model: &'a M,
    q0: &'a SparseVec,
    policy: &'a Policy,
) -> PredictionResult<RolloutIter<'a, M>> {
    validate_belief(model, q0, "predict::rollout_iter(q0)")?;
    validate_policy(model, policy)?;
    Ok(RolloutIter {
        model,
        q0,
        policy,
        current: None,
        next_index: 0,
        failed: false,
    })
}

impl<M: GenerativeModel + ?Sized> Iterator for RolloutIter<'_, M> {
    type Item = PredictionResult<(usize, SparseVec)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let action = *self.policy.steps().get(self.next_index)?;
        let prev = self.current.as_ref().unwrap_or(self.q0);
        match propagate(self.model, prev, action, 0.0) {
            Ok((next, _)) => {
                self.next_index += 1;
                self.current = Some(next.clone());
                Some(Ok((self.next_index, next)))
            }
            Err(err) => {
                self.failed = true;
                Some(Err(err))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.failed {
            return (0, Some(0));
        }
        let remaining = self.policy.horizon() - self.next_index;
        (remaining, Some(remaining))
    }
}

impl<M: GenerativeModel + ?Sized> ExactSizeIterator for RolloutIter<'_, M> {}

impl<M: GenerativeModel + ?Sized> FusedIterator for RolloutIter<'_, M> {}

// ---------------------------------------------------------------------------
// Incremental cursor (C8 beam-search hook)
// ---------------------------------------------------------------------------

/// Incremental roll-out state: the marginal $q_\tau(s \mid a_{1:\tau})$ of an action
/// prefix, extensible one action at a time in $\mathcal{O}(N_S d_B)$.
///
/// This is the hook **C8 `CandidateGenerator`** uses: beam search keeps $K$ cursors,
/// [`branch`](Self::branch)es each over the $N_U$ actions, scores the children (C4), and
/// keeps the top $K$ — so a depth-$H$ search costs $\mathcal{O}(K N_U H N_S d_B)$ with
/// no prefix ever recomputed. The cursor does not borrow the model (beam storage stays
/// lifetime-free); every call validates the model it is given against the cursor's
/// state-space dimension.
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::predict::RolloutCursor;
///
/// let model = line_world(6, 5, 0.0, 0).unwrap();
/// let mut cursor = RolloutCursor::new(&model, model.initial()).unwrap();
/// cursor.advance(&model, 1).unwrap();
/// let left = cursor.branch(&model, 0).unwrap();
/// let right = cursor.branch(&model, 1).unwrap();
/// assert_eq!(left.belief().argmax(), (0, 1.0));
/// assert_eq!(right.belief().argmax(), (2, 1.0));
/// assert_eq!(right.actions(), &[1, 1]);
/// assert_eq!(right.to_policy().unwrap().steps(), &[1, 1]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutCursor {
    belief: SparseVec,
    actions: Vec<Action>,
    prune_threshold: Prob,
    tv_bound: Prob,
}

impl RolloutCursor {
    /// Creates an exact cursor at depth $0$ from the current belief $q_0$.
    ///
    /// # Errors
    ///
    /// [`PredictionError::Model`] if `q0` does not have dimension $N_S$.
    pub fn new<M: GenerativeModel + ?Sized>(model: &M, q0: SparseVec) -> PredictionResult<Self> {
        validate_belief(model, &q0, "predict::RolloutCursor::new(q0)")?;
        Ok(Self {
            belief: q0,
            actions: Vec::new(),
            prune_threshold: 0.0,
            tv_bound: 0.0,
        })
    }

    /// Creates a cursor applying certified pruning with threshold $ε$ at every step.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], plus [`PredictionError::InvalidPruneThreshold`].
    pub fn with_prune_threshold<M: GenerativeModel + ?Sized>(
        model: &M,
        q0: SparseVec,
        threshold: Prob,
    ) -> PredictionResult<Self> {
        validate_threshold(threshold)?;
        let mut cursor = Self::new(model, q0)?;
        cursor.prune_threshold = threshold;
        Ok(cursor)
    }

    /// Advances in place by one action: $q_{\tau+1} = B_u q_\tau$; returns the new marginal.
    ///
    /// # Errors
    ///
    /// [`PredictionError::Model`] if `action >= N_U` or the model's $N_S$ differs from the
    /// cursor's. On error the cursor is unchanged.
    pub fn advance<M: GenerativeModel + ?Sized>(
        &mut self,
        model: &M,
        action: Action,
    ) -> PredictionResult<&SparseVec> {
        let (next, delta) = self.step(model, action)?;
        self.belief = next;
        self.actions.push(action);
        self.tv_bound = (self.tv_bound + delta).min(1.0);
        Ok(&self.belief)
    }

    /// Returns a child cursor extended by `action`, leaving `self` untouched.
    ///
    /// # Errors
    ///
    /// As [`Self::advance`].
    pub fn branch<M: GenerativeModel + ?Sized>(
        &self,
        model: &M,
        action: Action,
    ) -> PredictionResult<Self> {
        let (next, delta) = self.step(model, action)?;
        let mut actions = Vec::with_capacity(self.actions.len() + 1);
        actions.extend_from_slice(&self.actions);
        actions.push(action);
        Ok(Self {
            belief: next,
            actions,
            prune_threshold: self.prune_threshold,
            tv_bound: (self.tv_bound + delta).min(1.0),
        })
    }

    /// Returns all $N_U$ children (one per action), in action order.
    ///
    /// # Errors
    ///
    /// As [`Self::advance`].
    pub fn children<M: GenerativeModel + ?Sized>(&self, model: &M) -> PredictionResult<Vec<Self>> {
        (0..model.n_actions())
            .map(|u| self.branch(model, u))
            .collect()
    }

    fn step<M: GenerativeModel + ?Sized>(
        &self,
        model: &M,
        action: Action,
    ) -> PredictionResult<(SparseVec, Prob)> {
        validate_belief(
            model,
            &self.belief,
            "predict::RolloutCursor(model.n_states)",
        )?;
        validate_action(model, action, "predict::RolloutCursor(action)")?;
        propagate(model, &self.belief, action, self.prune_threshold)
    }

    /// Current marginal $q_\tau(s \mid a_{1:\tau})$ ($q_0$ at depth $0$).
    #[inline]
    pub fn belief(&self) -> &SparseVec {
        &self.belief
    }

    /// Consumes the cursor, returning the current marginal.
    #[inline]
    pub fn into_belief(self) -> SparseVec {
        self.belief
    }

    /// Current depth $\tau$ (number of actions applied).
    #[inline]
    pub fn depth(&self) -> usize {
        self.actions.len()
    }

    /// Action prefix $a_{1:\tau}$.
    #[inline]
    pub fn actions(&self) -> &[Action] {
        &self.actions
    }

    /// Predicted observation distribution at the current depth.
    ///
    /// # Errors
    ///
    /// [`PredictionError::Model`] if the model's $N_S$ differs from the cursor's.
    pub fn predicted_observation<M: GenerativeModel + ?Sized>(
        &self,
        model: &M,
    ) -> PredictionResult<SparseVec> {
        predict_observation(model, &self.belief)
    }

    /// Certified total-variation error bound of the current marginal ($0$ if exact).
    #[inline]
    pub fn certified_tv_bound(&self) -> Prob {
        self.tv_bound
    }

    /// The pruning threshold $ε$ ($0$ = exact).
    #[inline]
    pub fn prune_threshold(&self) -> Prob {
        self.prune_threshold
    }

    /// The action prefix as a [`Policy`].
    ///
    /// # Errors
    ///
    /// [`PredictionError::Model`] (`EmptyPolicy`) at depth $0$.
    pub fn to_policy(&self) -> PredictionResult<Policy> {
        Ok(Policy::new(self.actions.clone())?)
    }
}

// ---------------------------------------------------------------------------
// Candidate-set batch roll-out
// ---------------------------------------------------------------------------

/// Work accounting of a batch roll-out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BatchStats {
    /// Number of policies $|\Pi|$ rolled out.
    pub policies: usize,
    /// Transition steps actually computed (= distinct non-empty prefixes, per worker).
    pub transitions_computed: usize,
    /// Transition steps an independent roll-out would compute ($\sum_\pi H_\pi$).
    pub transitions_naive: usize,
}

impl BatchStats {
    /// Fraction of transition work saved by shared-prefix memoisation, in $[0, 1)$.
    #[inline]
    pub fn savings(&self) -> Prob {
        if self.transitions_naive == 0 {
            0.0
        } else {
            1.0 - self.transitions_computed as Prob / self.transitions_naive as Prob
        }
    }

    fn merge(&mut self, other: Self) {
        self.policies += other.policies;
        self.transitions_computed += other.transitions_computed;
        self.transitions_naive += other.transitions_naive;
    }
}

/// Roll-outs of a candidate set $\Pi$, in the input order, plus work accounting.
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutBatch {
    /// One [`PolicyRollout`] per input policy, same order as the input.
    pub rollouts: Vec<PolicyRollout>,
    /// Work accounting.
    pub stats: BatchStats,
}

fn validate_batch<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &RolloutOptions,
) -> PredictionResult<Vec<usize>> {
    if policies.is_empty() {
        return Err(PredictionError::EmptyPolicySet);
    }
    validate_belief(model, q0, "predict::rollout_batch(q0)")?;
    validate_threshold(options.prune_threshold)?;
    for policy in policies {
        validate_policy(model, policy)?;
    }
    let mut order: Vec<usize> = (0..policies.len()).collect();
    order.sort_by(|&i, &j| policies[i].steps().cmp(policies[j].steps()));
    Ok(order)
}

/// Rolls out `order` (lexicographically sorted indices) sharing common prefixes with
/// the previously rolled-out policy.
fn batch_over<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    order: &[usize],
    options: &RolloutOptions,
) -> PredictionResult<WorkerOutput> {
    let mut out: Vec<(usize, PolicyRollout)> = Vec::with_capacity(order.len());
    let mut stats = BatchStats::default();
    for &i in order {
        let policy = &policies[i];
        let shared = out.last().map(|(_, prev)| {
            let lcp = prev
                .policy
                .steps()
                .iter()
                .zip(policy.steps())
                .take_while(|(a, b)| a == b)
                .count();
            (prev, lcp)
        });
        let reused = shared.map_or(0, |(_, lcp)| lcp);
        let rolled = extend_rollout(model, q0, policy, options, shared)?;
        stats.policies += 1;
        stats.transitions_naive += policy.horizon();
        stats.transitions_computed += policy.horizon() - reused;
        out.push((i, rolled));
    }
    Ok((out, stats))
}

/// One worker's output: `(input index, roll-out)` pairs plus its work accounting.
type WorkerOutput = (Vec<(usize, PolicyRollout)>, BatchStats);

fn reorder(n: usize, parts: Vec<(usize, PolicyRollout)>) -> Vec<PolicyRollout> {
    let mut slots: Vec<Option<PolicyRollout>> = vec![None; n];
    for (i, r) in parts {
        slots[i] = Some(r);
    }
    slots.into_iter().flatten().collect()
}

/// Rolls out every candidate policy of $\Pi$ from the same belief $q_0$ with
/// **shared-prefix memoisation** (§11 step 3: "for $\pi \in \Pi$: RollOut").
///
/// Policies are visited in lexicographic order and each reuses the longest common
/// prefix of its predecessor, so the transition work is the number of distinct
/// non-empty prefixes $P \le \sum_\pi H_\pi \le K H$ — $\mathcal{O}(P N_S d_B)$. Results
/// are **bit-identical** to independent [`rollout_with`] calls and returned in input
/// order.
///
/// # Errors
///
/// [`PredictionError::EmptyPolicySet`] for $\Pi = \emptyset$; otherwise as
/// [`rollout_with`] for any policy.
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel, Policy};
/// use active_inference::predict::{rollout_batch, RolloutOptions};
///
/// let model = line_world(8, 7, 0.1, 0).unwrap();
/// let pis = vec![
///     Policy::new(vec![1, 1, 0]).unwrap(),
///     Policy::new(vec![1, 1, 1]).unwrap(),
///     Policy::new(vec![0, 1, 1]).unwrap(),
/// ];
/// let opts = RolloutOptions::default();
/// let batch = rollout_batch(&model, model.initial_ref(), &pis, &opts).unwrap();
/// assert_eq!(batch.rollouts.len(), 3);
/// assert_eq!(batch.rollouts[1].terminal_state().unwrap().argmax(), (3, 1.0));
/// assert_eq!(batch.stats.transitions_naive, 9);
/// assert_eq!(batch.stats.transitions_computed, 7); // prefix (1, 1) shared
/// ```
pub fn rollout_batch<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &RolloutOptions,
) -> PredictionResult<RolloutBatch> {
    let order = validate_batch(model, q0, policies, options)?;
    let (parts, stats) = batch_over(model, q0, policies, &order, options)?;
    Ok(RolloutBatch {
        rollouts: reorder(policies.len(), parts),
        stats,
    })
}

/// Multi-threaded [`rollout_batch`] for thread-safe (`Sync`) models.
///
/// The lexicographically sorted candidate set is split into contiguous chunks (so
/// prefix sharing is preserved inside each chunk) processed on scoped threads.
/// `threads = 0` uses [`std::thread::available_parallelism`]. Output is in input order
/// and **bit-identical** to the sequential result (every marginal is computed by the
/// same deterministic operation sequence).
///
/// # Errors
///
/// As [`rollout_batch`], plus [`PredictionError::WorkerPanicked`] if a worker panics.
pub fn rollout_batch_parallel<M: GenerativeModel + Sync + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &RolloutOptions,
    threads: usize,
) -> PredictionResult<RolloutBatch> {
    let order = validate_batch(model, q0, policies, options)?;
    let requested = if threads == 0 {
        thread::available_parallelism().map_or(1, NonZeroUsize::get)
    } else {
        threads
    };
    let workers = requested.clamp(1, order.len());
    if workers == 1 {
        let (parts, stats) = batch_over(model, q0, policies, &order, options)?;
        return Ok(RolloutBatch {
            rollouts: reorder(policies.len(), parts),
            stats,
        });
    }
    let chunk = order.len().div_ceil(workers);
    let results: Vec<PredictionResult<WorkerOutput>> = thread::scope(|scope| {
        let handles: Vec<_> = order
            .chunks(chunk)
            .map(|part| scope.spawn(move || batch_over(model, q0, policies, part, options)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Err(PredictionError::WorkerPanicked)))
            .collect()
    });
    let mut all = Vec::with_capacity(policies.len());
    let mut stats = BatchStats::default();
    for result in results {
        let (parts, s) = result?;
        all.extend(parts);
        stats.merge(s);
    }
    Ok(RolloutBatch {
        rollouts: reorder(policies.len(), all),
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ergodic_chain_world, line_world};

    const TOL: Prob = 1e-12;

    /// Independent dense reference: q'(s') = Σ_s B[u][s][s'] q(s).
    fn dense_step<M: GenerativeModel>(model: &M, q: &[Prob], u: Action) -> Vec<Prob> {
        let mut out = vec![0.0; model.n_states()];
        for (s, row) in model.transition(u).rows().iter().enumerate() {
            for &(t, p) in row {
                out[t] += p * q[s];
            }
        }
        out
    }

    fn assert_close(a: &SparseVec, b: &[Prob]) {
        let d = a.to_dense();
        assert_eq!(d.len(), b.len());
        for (x, y) in d.iter().zip(b) {
            assert!((x - y).abs() < TOL, "{x} vs {y}");
        }
    }

    #[test]
    fn rollout_matches_dense_reference() {
        let model = ergodic_chain_world(12, 0.3, 0.8).unwrap();
        let q0 = SparseVec::from_pairs(12, vec![(0, 0.5), (5, 0.5)]).unwrap();
        let pi = Policy::new(vec![0, 1, 1, 0, 1]).unwrap();
        let ms = rollout(&model, &q0, &pi).unwrap();
        let mut dense = q0.to_dense();
        for (m, &u) in ms.iter().zip(pi.steps()) {
            dense = dense_step(&model, &dense, u);
            assert_close(m, &dense);
        }
    }

    #[test]
    fn observation_prediction_matches_dense() {
        let model = ergodic_chain_world(7, 0.4, 0.7).unwrap();
        let q = SparseVec::from_pairs(7, vec![(1, 0.25), (3, 0.75)]).unwrap();
        let qo = predict_observation(&model, &q).unwrap();
        let mut dense = vec![0.0; model.n_observations()];
        for (s, row) in model.likelihood().rows().iter().enumerate() {
            for &(o, p) in row {
                dense[o] += p * q.prob(s);
            }
        }
        assert_close(&qo, &dense);
    }

    #[test]
    fn streaming_paths_agree_with_rollout() {
        let model = ergodic_chain_world(9, 0.25, 0.9).unwrap();
        let q0 = SparseVec::uniform(9).unwrap();
        let pi = Policy::new(vec![1, 0, 0, 1]).unwrap();
        let ms = rollout(&model, &q0, &pi).unwrap();

        let it: Vec<_> = rollout_iter(&model, &q0, &pi)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(it.len(), 4);
        for (i, (tau, q)) in it.iter().enumerate() {
            assert_eq!(*tau, i + 1);
            assert_eq!(q, &ms[i]);
        }

        let folded = rollout_fold(&model, &q0, &pi, Vec::new(), |mut acc, _, q| {
            acc.push(q.clone());
            Ok(acc)
        })
        .unwrap();
        assert_eq!(folded, ms);

        let mut cursor = RolloutCursor::new(&model, q0.clone()).unwrap();
        for (i, &u) in pi.steps().iter().enumerate() {
            assert_eq!(cursor.advance(&model, u).unwrap(), &ms[i]);
        }
        assert_eq!(cursor.depth(), 4);
        assert!(cursor.certified_tv_bound() == 0.0);
    }

    #[test]
    fn batch_is_bit_identical_and_shares_prefixes() {
        let model = ergodic_chain_world(10, 0.3, 0.8).unwrap();
        let q0 = SparseVec::point_mass(10, 3).unwrap();
        let pis: Vec<Policy> = [[1, 1, 0], [0, 0, 0], [1, 1, 1], [1, 0, 1], [1, 1, 0]]
            .iter()
            .map(|s| Policy::new(s.to_vec()).unwrap())
            .collect();
        let opts = RolloutOptions::default();
        let batch = rollout_batch(&model, &q0, &pis, &opts).unwrap();
        for (pi, r) in pis.iter().zip(&batch.rollouts) {
            assert_eq!(r, &rollout_with(&model, &q0, pi, &opts).unwrap());
        }
        // Distinct non-empty prefixes: 0,00,000,1,10,101,11,110,111 = 9 of 15.
        assert_eq!(batch.stats.transitions_naive, 15);
        assert_eq!(batch.stats.transitions_computed, 9);
        let par = rollout_batch_parallel(&model, &q0, &pis, &opts, 3).unwrap();
        assert_eq!(par.rollouts, batch.rollouts);
    }

    #[test]
    fn pruning_bound_is_certified() {
        let model = ergodic_chain_world(40, 0.45, 0.9).unwrap();
        let q0 = SparseVec::point_mass(40, 0).unwrap();
        let pi = Policy::new(vec![1; 12]).unwrap();
        let exact = rollout_with(&model, &q0, &pi, &RolloutOptions::states_only()).unwrap();
        let opts = RolloutOptions::states_only()
            .with_prune_threshold(1e-3)
            .unwrap();
        let pruned = rollout_with(&model, &q0, &pi, &opts).unwrap();
        assert!(!pruned.is_exact());
        for tau in 0..12 {
            let tv = pruned.states[tau]
                .total_variation(&exact.states[tau])
                .unwrap();
            assert!(tv <= pruned.tv_bounds[tau] + TOL);
            assert!(pruned.states[tau].nnz() <= exact.states[tau].nnz());
        }
    }

    #[test]
    fn errors_are_typed() {
        let model = line_world(5, 4, 0.0, 0).unwrap();
        let bad_q = SparseVec::uniform(4).unwrap();
        let pi = Policy::new(vec![1]).unwrap();
        assert!(matches!(
            rollout(&model, &bad_q, &pi),
            Err(PredictionError::Model(ModelError::DimensionMismatch { .. }))
        ));
        let bad_pi = Policy::new(vec![1, 2]).unwrap();
        assert!(matches!(
            rollout(&model, model.initial_ref(), &bad_pi),
            Err(PredictionError::Model(ModelError::IndexOutOfBounds { .. }))
        ));
        assert_eq!(
            rollout_batch(&model, model.initial_ref(), &[], &RolloutOptions::default()),
            Err(PredictionError::EmptyPolicySet)
        );
        assert!(matches!(
            RolloutOptions::exact().with_prune_threshold(1.0),
            Err(PredictionError::InvalidPruneThreshold { .. })
        ));
        assert!(matches!(
            RolloutOptions::exact().with_prune_threshold(Prob::NAN),
            Err(PredictionError::InvalidPruneThreshold { .. })
        ));
        let mut cursor = RolloutCursor::new(&model, model.initial()).unwrap();
        assert!(cursor.advance(&model, 9).is_err());
        assert_eq!(cursor.depth(), 0);
        assert!(cursor.to_policy().is_err());
        let other = line_world(7, 6, 0.0, 0).unwrap();
        assert!(cursor.advance(&other, 0).is_err());
    }
}
