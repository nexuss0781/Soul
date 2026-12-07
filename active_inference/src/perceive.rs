//! **C2 `Perception`** — online variational filtering (state posterior).
//!
//! Produces the causal posterior $q_t(s_t) = p(s_t \mid o_{\le t}, a_{<t})$ from the
//! previous posterior $q_{t-1}$, the executed action, and the fresh observation —
//! the **perception update** of `paper.md` §4.2, Eq. (1):
//!
//! $$q_t(s_t)\;\propto\;p(o_t \mid s_t)\sum_{s_{t-1}} p(s_t \mid s_{t-1}, a_{t-1})\, q_{t-1}(s_{t-1})$$
//!
//! starting from $q_0 = D$ (`paper.md` §4.2). This is exactly the forward pass of a
//! chain-structured factor graph, so the recursion is the **exact** causal filtering
//! posterior — the variational approximation gap is zero (**Theorem 2**), verified
//! against brute-force path enumeration in `verify/verify_engine.py` §B to
//! $\sim 10^{-16}$ and re-locked as a regression gate in `tests/c2_perception.rs`.
//!
//! **Cost** (`paper.md` Theorem 2, §10; `ENGINEERING.md` §3 C2): each step costs
//! $\mathcal{O}(N_S d_B)$ time (sparse push-forward through $B_u$) plus
//! $\mathcal{O}(\mathrm{nnz}(q) + \mathrm{nnz}(\mathrm{col}(o)))$ Bayesian conditioning
//! through $A$, and $\mathcal{O}(N_S)$ space — no dense $N_S \times N_S$ work, no
//! quadratic term. The module reads the C1 [`GenerativeModel`]
//! substrate **read-only**; it never mutates $A$, $B$, $C$, $D$, or $E$ (learning is
//! C7's concern).
//!
//! **Interface** (`ENGINEERING.md` §3 C2, specification sketch upgraded to an
//! algebraic `Result` per `paper.md` §13.2 "soundness by construction"):
//!
//! ```text
//! fn filter(model: &dyn GenerativeModel, q_prev: &SparseVec,
//!           action: Action, obs: Observation) -> PerceptionResult<SparseVec>
//! ```
//!
//! The sketch is realised generically as [`filter`], which accepts any
//! `M: GenerativeModel + ?Sized` — monomorphised for concrete models and
//! object-safe for `&dyn GenerativeModel`.
//!
//! # Module map
//!
//! - [`filter`] / [`filter_step`] / [`predict_step`] — one-shot Equation (1) updates.
//! - [`filter_initial`] / [`filter_initial_step`] — the $t = 0$ base case (no transition).
//! - [`OnlineFilter`] — the production runtime object: persistent belief, observation
//!   counter, and underflow-proof accumulated log-evidence $\ln p(o_{0:t})$ in log space.
//! - [`FilterStep`] — full per-step diagnostic (predicted belief, posterior, log-evidence).
//! - [`PerceptionError`] / [`PerceptionResult`] — exhaustive algebraic error handling.

use std::error::Error;
use std::fmt;

use crate::model::{Action, GenerativeModel, ModelError, Observation, Prob, SparseVec};

/// Result alias for **C2 `Perception`** operations.
pub type PerceptionResult<T> = Result<T, PerceptionError>;

/// Exhaustive algebraic error type for **C2 `Perception`**.
///
/// Wraps every substrate failure of the C1 generative model ([`ModelError`]) and adds
/// the two filter-specific state-machine violations of [`OnlineFilter`]. Per
/// `paper.md` §13.2, an ill-formed update (zero evidence, out-of-bounds index,
/// dimension mismatch) is always an explicit typed error — never a silent `NaN`
/// posterior.
#[derive(Clone, Debug)]
pub enum PerceptionError {
    /// A C1 generative-model substrate error (bounds, dimensions, zero evidence, …).
    Model(ModelError),
    /// [`OnlineFilter::step`] was called before [`OnlineFilter::start`] consumed the
    /// $t = 0$ observation.
    NotStarted,
    /// [`OnlineFilter::start`] was called twice; the ordinary recursion is
    /// [`OnlineFilter::step`].
    AlreadyStarted,
}

impl fmt::Display for PerceptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(err) => write!(f, "perception: {err}"),
            Self::NotStarted => write!(
                f,
                "perception: OnlineFilter::step called before start consumed the t=0 observation"
            ),
            Self::AlreadyStarted => write!(
                f,
                "perception: OnlineFilter::start called twice; use step for subsequent observations"
            ),
        }
    }
}

impl Error for PerceptionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::NotStarted | Self::AlreadyStarted => None,
        }
    }
}

impl From<ModelError> for PerceptionError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

/// Full report of a single perception update (Equation (1)).
///
/// Returned by [`filter_step`], [`filter_initial_step`], and the [`OnlineFilter`]
/// step methods so callers (C3–C9, tests, telemetry) can observe every stage of the
/// update without recomputing it:
///
/// - [`predicted`](Self::predicted) — the prediction stage
///   $p(s_t \mid o_{<t}, a_{\le t}) = \sum_{s_{t-1}} p(s_t \mid s_{t-1}, a_{t-1}) q_{t-1}$;
/// - [`posterior`](Self::posterior) — the causal posterior $q_t(s_t)$ after exact
///   Bayesian conditioning on $o_t$;
/// - [`log_evidence`](Self::log_evidence) — the incremental log-evidence
///   $\ln p(o_t \mid o_{<t}, a_{<t}) = \ln \sum_{s_t} p(o_t \mid s_t)\, \mathrm{pred}(s_t)$,
///   the Theorem 1 tie-in: at the exact posterior the free energy equals
///   $-\texttt{log\_evidence}$ with $\mathrm{KL} = 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterStep {
    /// Predicted belief $p(s_t \mid o_{<t}, a_{\le t})$ before seeing $o_t$
    /// (push-forward of $q_{t-1}$ through $B_u$; for the $t = 0$ base case this is
    /// the prior $D$ itself).
    pub predicted: SparseVec,
    /// Exact causal posterior $q_t(s_t) = p(s_t \mid o_{\le t}, a_{<t})$
    /// (normalized; dimension $N_S$).
    pub posterior: SparseVec,
    /// Incremental log-evidence $\ln p(o_t \mid o_{<t}, a_{<t}) \le 0$.
    pub log_evidence: Prob,
}

/// Validates that `belief` lives on the model's state space ($N_S$ states).
#[inline]
fn validate_belief<M: GenerativeModel + ?Sized>(
    model: &M,
    belief: &SparseVec,
    context: &'static str,
) -> PerceptionResult<()> {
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

/// Validates an observation index against $N_O$.
#[inline]
fn validate_observation<M: GenerativeModel + ?Sized>(
    model: &M,
    obs: Observation,
    context: &'static str,
) -> PerceptionResult<()> {
    if obs >= model.n_observations() {
        return Err(ModelError::IndexOutOfBounds {
            context,
            index: obs,
            bound: model.n_observations(),
        }
        .into());
    }
    Ok(())
}

/// Validates an action index against $N_U$.
#[inline]
fn validate_action<M: GenerativeModel + ?Sized>(
    model: &M,
    action: Action,
    context: &'static str,
) -> PerceptionResult<()> {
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

/// Prediction stage of Equation (1): push $q_{t-1}$ through the transition kernel
/// $B_u$,
///
/// $$\mathrm{pred}(s_t) = \sum_{s_{t-1}} p(s_t \mid s_{t-1}, a)\, q_{t-1}(s_{t-1}),$$
///
/// in $\mathcal{O}(N_S d_B)$ time and $\mathcal{O}(N_S)$ space (`paper.md`
/// Theorem 2). This is the *one-step* prediction internal to filtering; horizon-$H$
/// policy roll-out is C3's concern (`ENGINEERING.md` §3 C3).
///
/// # Errors
///
/// [`PerceptionError::Model`] on a belief whose dimension is not $N_S$, or an action
/// outside $0..N_U$.
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::perceive::predict_step;
///
/// let model = line_world(5, 4, 0.1, 0).unwrap();
/// let predicted = predict_step(&model, model.initial_ref(), 1).unwrap();
/// assert_eq!(predicted.dimension(), model.n_states());
/// // Deterministic "right" action from the point-mass prior at state 0:
/// assert_eq!(predicted.argmax(), (1, 1.0));
/// ```
#[inline]
pub fn predict_step<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prev: &SparseVec,
    action: Action,
) -> PerceptionResult<SparseVec> {
    validate_belief(model, q_prev, "perceive::predict_step(q_prev)")?;
    validate_action(model, action, "perceive::predict_step(action)")?;
    Ok(model.try_transition(action)?.push_forward(q_prev)?)
}

/// One full perception update, Equation (1) — the **C2 specification interface**
/// (`ENGINEERING.md` §3 C2, **Theorem 2**):
///
/// 1. **predict:** $\mathrm{pred} = B_a\, q_{t-1}$ ([`predict_step`]);
/// 2. **condition:** $q_t(s) = p(o \mid s)\, \mathrm{pred}(s) / p(o)$ via exact
///    Bayesian conditioning on the $o$-column of $A$.
///
/// Returns the complete [`FilterStep`] (predicted belief, posterior, incremental
/// log-evidence). Each call costs $\mathcal{O}(N_S d_B)$ time and
/// $\mathcal{O}(N_S)$ space — linear in the generative-model support
/// (`paper.md` Theorem 2, §10).
///
/// For the $t = 0$ base case (no previous action) use [`filter_initial_step`] /
/// [`filter_initial`]; for the stateful runtime object use [`OnlineFilter`].
///
/// # Errors
///
/// [`PerceptionError::Model`] for an out-of-bounds observation or action, a belief
/// whose dimension is not $N_S$, or **zero evidence** $p(o \mid o_{<t}) = 0$
/// ([`ModelError::ZeroLikelihoodEvidence`]) — the filter never fabricates a posterior
/// from impossible evidence (`paper.md` §13.2).
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::perceive::filter_step;
///
/// let model = line_world(5, 4, 0.0, 0).unwrap(); // deterministic observations
/// let step = filter_step(&model, model.initial_ref(), 1, 1).unwrap();
/// assert_eq!(step.posterior.argmax(), (1, 1.0)); // moved right, then saw state 1
/// assert_eq!(step.log_evidence, 0.0);            // p(o=1 | pred) = 1
/// ```
#[inline]
pub fn filter_step<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prev: &SparseVec,
    action: Action,
    obs: Observation,
) -> PerceptionResult<FilterStep> {
    validate_observation(model, obs, "perceive::filter_step(observation)")?;
    validate_action(model, action, "perceive::filter_step(action)")?;
    validate_belief(model, q_prev, "perceive::filter_step(q_prev)")?;

    let predicted = predict_step(model, q_prev, action)?;
    let (posterior, evidence) = model.likelihood().bayesian_update(&predicted, obs)?;
    Ok(FilterStep {
        predicted,
        posterior,
        log_evidence: evidence.ln(),
    })
}

/// Posterior-only façade of Equation (1): the exact causal posterior
/// $q_t(s_t) = p(s_t \mid o_{\le t}, a_{<t})$.
///
/// This is the literal `ENGINEERING.md` §3 C2 interface (the specification's bare
/// `SparseVec` return upgraded to [`PerceptionResult`] per `paper.md` §13.2).
/// Costs $\mathcal{O}(N_S d_B)$ time and $\mathcal{O}(N_S)$ space (Theorem 2).
///
/// # Errors
///
/// Identical to [`filter_step`].
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::perceive::filter;
///
/// let model = line_world(10, 9, 0.15, 0).unwrap();
/// let dyn_model: &dyn GenerativeModel = &model;
/// let q0 = filter(dyn_model, model.initial_ref(), 0, 0).unwrap();
/// assert_eq!(q0.dimension(), model.n_states());
/// ```
#[inline]
pub fn filter<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prev: &SparseVec,
    action: Action,
    obs: Observation,
) -> PerceptionResult<SparseVec> {
    filter_step(model, q_prev, action, obs).map(|step| step.posterior)
}

/// $t = 0$ base case of the recursion (Equation (1) without a transition): starting
/// from the prior $q_{\mathrm{prior}}$ — normally $D$ (`paper.md` §4.2 "Starting from
/// $q_0 = D$"),
///
/// $$q_0(s) \propto p(o_0 \mid s)\, q_{\mathrm{prior}}(s).$$
///
/// The `predicted` field of the returned [`FilterStep`] is the prior itself (the
/// identity "prediction" before the first observation), so downstream diagnostics see
/// a uniform three-stage picture across $t = 0$ and $t \ge 1$.
///
/// # Errors
///
/// [`PerceptionError::Model`] for an out-of-bounds observation, a prior whose
/// dimension is not $N_S$, or zero evidence
/// ([`ModelError::ZeroLikelihoodEvidence`]).
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::perceive::filter_initial;
///
/// let model = line_world(5, 4, 0.0, 0).unwrap(); // D = point mass at 0
/// let q0 = filter_initial(&model, model.initial_ref(), 0).unwrap();
/// assert_eq!(q0.argmax(), (0, 1.0));
/// ```
#[inline]
pub fn filter_initial<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prior: &SparseVec,
    obs: Observation,
) -> PerceptionResult<SparseVec> {
    filter_initial_step(model, q_prior, obs).map(|step| step.posterior)
}

/// $t = 0$ base case of Equation (1) with full [`FilterStep`] diagnostics — see
/// [`filter_initial`].
///
/// # Errors
///
/// Identical to [`filter_initial`].
#[inline]
pub fn filter_initial_step<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prior: &SparseVec,
    obs: Observation,
) -> PerceptionResult<FilterStep> {
    validate_observation(model, obs, "perceive::filter_initial_step(observation)")?;
    validate_belief(model, q_prior, "perceive::filter_initial_step(q_prior)")?;

    let (posterior, evidence) = model.likelihood().bayesian_update(q_prior, obs)?;
    Ok(FilterStep {
        predicted: q_prior.clone(),
        posterior,
        log_evidence: evidence.ln(),
    })
}

/// Production online variational filter — the stateful runtime object of **C2
/// `Perception`** (`paper.md` §4.2, §11 Algorithm 1 step 1; `ENGINEERING.md` §3 C2).
///
/// Owns the perception state of one filtering episode:
///
/// - the current causal posterior `belief` $q_t$ (initialised to the prior $D$),
/// - the observation counter `observations` $t$,
/// - the accumulated log-evidence $\ln p(o_{0:t})$, summed **in log space** so that
///   unbounded horizons can never underflow (a naive product of per-step
///   probabilities would collapse to $0$ after a few hundred steps),
/// - the last [`FilterStep`] diagnostic.
///
/// The lifecycle mirrors Algorithm 1: construct once per episode, call
/// [`start`](Self::start) with the $t = 0$ observation, then [`step`](Self::step)
/// after every executed action/observation pair. The filter borrows the model
/// immutably — many filters (one per agent or hypothesis) can share a single
/// `Arc<SparseGenerativeModel>` across threads.
///
/// # Example
///
/// ```
/// use active_inference::model::{line_world, GenerativeModel};
/// use active_inference::perceive::OnlineFilter;
///
/// let model = line_world(6, 5, 0.0, 0).unwrap(); // deterministic line world
/// let mut filter = OnlineFilter::new(&model);
///
/// filter.start(0)?;                  // t = 0: q_0(s) ∝ p(o_0 | s) D(s)
/// filter.step(1, 1)?;                // action "right", observation 1
/// filter.step(1, 2)?;                // action "right", observation 2
///
/// assert_eq!(filter.observations(), 3);
/// assert_eq!(filter.belief().argmax(), (2, 1.0)); // tracked the movement
/// assert_eq!(filter.log_evidence(), 0.0);         // every observation was certain
/// # Ok::<(), active_inference::perceive::PerceptionError>(())
/// ```
#[derive(Debug)]
pub struct OnlineFilter<'a, M: GenerativeModel + ?Sized> {
    model: &'a M,
    belief: SparseVec,
    observations: u64,
    log_evidence: Prob,
    last_step: Option<FilterStep>,
}

impl<'a, M: GenerativeModel + ?Sized> OnlineFilter<'a, M> {
    /// Creates a fresh filter on the model's initial-state prior $D$: `belief = D`,
    /// `observations = 0`, accumulated log-evidence $= 0$.
    ///
    /// Call [`start`](Self::start) next to consume the $t = 0$ observation.
    pub fn new(model: &'a M) -> Self {
        Self {
            model,
            belief: model.initial_ref().clone(),
            observations: 0,
            log_evidence: 0.0,
            last_step: None,
        }
    }

    /// Creates a filter seeded with an externally supplied `belief` (dimension must
    /// be $N_S$) — for hierarchical hand-off, cross-model belief transfer, or resuming
    /// a filtered trajectory. Counters start at zero; call [`start`](Self::start)
    /// next.
    ///
    /// # Errors
    ///
    /// [`PerceptionError::Model`] if `belief.dimension() != n_states`.
    pub fn with_belief(model: &'a M, belief: SparseVec) -> PerceptionResult<Self> {
        validate_belief(model, &belief, "perceive::OnlineFilter::with_belief")?;
        Ok(Self {
            model,
            belief,
            observations: 0,
            log_evidence: 0.0,
            last_step: None,
        })
    }

    /// Consumes the $t = 0$ observation (Equation (1) base case, [`filter_initial_step`])
    /// and enters the running state.
    ///
    /// # Errors
    ///
    /// - [`PerceptionError::AlreadyStarted`] if an observation was already consumed;
    /// - [`PerceptionError::Model`] for an invalid observation or zero evidence.
    pub fn start(&mut self, obs: Observation) -> PerceptionResult<&FilterStep> {
        if self.observations != 0 {
            return Err(PerceptionError::AlreadyStarted);
        }
        let step = filter_initial_step(self.model, &self.belief, obs)?;
        Ok(self.commit(step))
    }

    /// Advances the filter by one action/observation pair via Equation (1)
    /// ([`filter_step`]): predicts through $B_{a}$, conditions on $o$, accumulates
    /// $\ln p(o_t \mid o_{<t})$ into the episode log-evidence.
    ///
    /// # Errors
    ///
    /// - [`PerceptionError::NotStarted`] if [`start`](Self::start) has not been called;
    /// - [`PerceptionError::Model`] for an invalid action/observation, dimension
    ///   mismatch, or zero evidence.
    pub fn step(&mut self, action: Action, obs: Observation) -> PerceptionResult<&FilterStep> {
        if self.observations == 0 {
            return Err(PerceptionError::NotStarted);
        }
        let step = filter_step(self.model, &self.belief, action, obs)?;
        Ok(self.commit(step))
    }

    /// Commits a completed step: advances the belief, the observation counter, and the
    /// log-space evidence accumulator; stores the diagnostic; returns it borrowed.
    fn commit(&mut self, step: FilterStep) -> &FilterStep {
        self.log_evidence += step.log_evidence;
        self.observations += 1;
        self.belief = step.posterior.clone();
        self.last_step = Some(step);
        self.last_step
            .as_ref()
            .expect("OnlineFilter::commit always stores the step it was given")
    }

    /// Borrows the generative model backing this filter.
    #[inline]
    pub fn model(&self) -> &M {
        self.model
    }

    /// Current causal posterior $q_t$ (dimension $N_S$; always a normalized simplex).
    #[inline]
    pub fn belief(&self) -> &SparseVec {
        &self.belief
    }

    /// Number of observations consumed. `0` until [`start`](Self::start); after
    /// `k ≥ 1` observations the belief is the paper's $q_{k-1}$.
    #[inline]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// `true` once [`start`](Self::start) has consumed the $t = 0$ observation.
    #[inline]
    pub fn is_started(&self) -> bool {
        self.observations != 0
    }

    /// Accumulated episode log-evidence $\ln p(o_{0:t}) = \sum_{k} \ln p(o_k \mid o_{<k})$
    /// (finite for any horizon; $0$ before `start`, $\le 0$ afterwards).
    #[inline]
    pub fn log_evidence(&self) -> Prob {
        self.log_evidence
    }

    /// Episode evidence $p(o_{0:t}) = \exp(\texttt{log\_evidence})$.
    ///
    /// May underflow to `0.0` on very long or unlikely episodes (f64 denormal floor
    /// $\approx 10^{-308}$); prefer [`log_evidence`](Self::log_evidence) for anything
    /// beyond diagnostics.
    #[inline]
    pub fn evidence(&self) -> Prob {
        self.log_evidence.exp()
    }

    /// Negative log-evidence $-\ln p(o_{0:t}) \ge 0$ (the accumulated variational
    /// free-energy floor of Theorem 1 at the exact posterior).
    #[inline]
    pub fn negative_log_evidence(&self) -> Prob {
        -self.log_evidence
    }

    /// Diagnostic for the most recent [`start`](Self::start) / [`step`](Self::step),
    /// or `None` before the first observation.
    #[inline]
    pub fn last_step(&self) -> Option<&FilterStep> {
        self.last_step.as_ref()
    }

    /// Replaces the current belief with a validated external `belief` (dimension must
    /// be $N_S$), leaving the observation counter, the accumulated log-evidence, and
    /// the last-step diagnostic untouched — a mid-episode belief hand-off.
    /// Call [`reset`](Self::reset) first when starting a genuinely fresh episode so
    /// the counters stay consistent with the belief.
    ///
    /// # Errors
    ///
    /// [`PerceptionError::Model`] if `belief.dimension() != n_states`.
    pub fn set_belief(&mut self, belief: SparseVec) -> PerceptionResult<()> {
        validate_belief(self.model, &belief, "perceive::OnlineFilter::set_belief")?;
        self.belief = belief;
        Ok(())
    }

    /// Restores the factory state: `belief = D`, `observations = 0`,
    /// `log_evidence = 0`, `last_step = None`. The model borrow is unchanged.
    pub fn reset(&mut self) {
        self.belief = self.model.initial_ref().clone();
        self.observations = 0;
        self.log_evidence = 0.0;
        self.last_step = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor, SparseGenerativeModel,
        TransitionFactor, line_world,
    };

    /// Minimal 2-state world with a perfectly informative, deterministic likelihood:
    /// $A = [[(0, 1.0)], [(1, 1.0)]]$, identity transitions, $D = \delta_1$.
    fn tiny_model() -> SparseGenerativeModel {
        let a = LikelihoodFactor::from_rows(2, 2, 1, vec![vec![(0, 1.0)], vec![(1, 1.0)]]).unwrap();
        let b =
            TransitionFactor::from_action_rows(2, 1, vec![vec![vec![(0, 1.0)], vec![(1, 1.0)]]])
                .unwrap();
        let c = PreferenceFactor::uniform(2).unwrap();
        let d = InitialStateFactor::point_mass(2, 1).unwrap();
        let e = HabitFactor::uniform(1, 1).unwrap();
        SparseGenerativeModel::new(a, b, c, d, e).unwrap()
    }

    /// Independent dense re-derivation of Equation (1) straight from the raw $A$/$B$
    /// matrices: `pred[s'] = Σ_s q(s) B[s][s']`, `post[s'] ∝ A[s'][o] pred[s']`.
    fn dense_filter_step(
        model: &SparseGenerativeModel,
        q_prev: &SparseVec,
        action: Action,
        obs: Observation,
    ) -> Vec<Prob> {
        let n = model.n_states();
        let b = model.transition(action);
        let a = model.likelihood();

        let mut pred = vec![0.0; n];
        for (s, qs) in q_prev.iter() {
            for &(sp, p) in b.row(s) {
                pred[sp] += qs * p;
            }
        }
        let mut post = vec![0.0; n];
        let mut z = 0.0;
        for (sp, &p) in pred.iter().enumerate() {
            post[sp] = a.prob(sp, obs) * p;
            z += post[sp];
        }
        for p in &mut post {
            *p /= z;
        }
        post
    }

    #[test]
    fn equation_1_matches_independent_dense_reconstruction() {
        let model = line_world(6, 5, 0.3, 1).unwrap();
        let q_prev = SparseVec::from_pairs(6, [(1, 0.5), (2, 0.3), (4, 0.2)]).unwrap();
        let expected = dense_filter_step(&model, &q_prev, 1, 3);

        let step = filter_step(&model, &q_prev, 1, 3).unwrap();
        for (s, want) in expected.iter().enumerate() {
            let got = step.posterior.prob(s);
            assert!(
                (got - want).abs() < 1e-14,
                "posterior mismatch at state {s}: got {got}, want {want}"
            );
        }
        // Simplex invariants and predicted-stage bookkeeping.
        let mass: Prob = step.posterior.iter().map(|(_, p)| p).sum();
        assert!((mass - 1.0).abs() < 1e-14);
        assert!(step.log_evidence <= 0.0 && step.log_evidence.is_finite());
        assert_eq!(step.predicted.dimension(), 6);
        // The posterior-only façade agrees with the full report.
        let q = filter(&model, &q_prev, 1, 3).unwrap();
        assert_eq!(q, step.posterior);
    }

    #[test]
    fn initial_update_matches_posterior_from_prior() {
        let model = line_world(5, 4, 0.2, 0).unwrap();
        let prior = model.initial_ref();
        // D = δ_0 and A[·|0] supports {0, 1}: o = 1 is the informative first observation.
        let step = filter_initial_step(&model, prior, 1).unwrap();

        // Dense: post[s] ∝ D[s] * A[s][o].
        let a = model.likelihood();
        let mut expected = vec![0.0; 5];
        let mut z = 0.0;
        for (s, slot) in expected.iter_mut().enumerate() {
            *slot = prior.prob(s) * a.prob(s, 1);
            z += *slot;
        }
        for p in &mut expected {
            *p /= z;
        }
        for (s, want) in expected.iter().enumerate() {
            assert!((step.posterior.prob(s) - want).abs() < 1e-14);
        }
        assert_eq!(step.predicted, *prior);
        // filter_initial façade agrees.
        assert_eq!(filter_initial(&model, prior, 1).unwrap(), step.posterior);
    }

    #[test]
    fn zero_evidence_is_an_algebraic_error() {
        let model = tiny_model(); // D = δ_1, A[·|1] = δ_1: observing o=0 is impossible.
        let err = filter(&model, model.initial_ref(), 0, 0).unwrap_err();
        assert!(matches!(
            err,
            PerceptionError::Model(ModelError::ZeroLikelihoodEvidence { observation: 0 })
        ));
        // The same holds for the t=0 base case and the stateful filter.
        assert!(matches!(
            filter_initial(&model, model.initial_ref(), 0).unwrap_err(),
            PerceptionError::Model(ModelError::ZeroLikelihoodEvidence { .. })
        ));
        let mut online = OnlineFilter::new(&model);
        assert!(matches!(
            online.start(0).unwrap_err(),
            PerceptionError::Model(ModelError::ZeroLikelihoodEvidence { .. })
        ));
        // The failed start left the filter untouched (no partial commit).
        assert!(!online.is_started());
        assert_eq!(online.log_evidence(), 0.0);
    }

    #[test]
    fn bounds_and_dimension_errors_are_typed() {
        let model = tiny_model();
        let q = SparseVec::uniform(3).unwrap();

        let err = filter(&model, &q, 0, 0).unwrap_err();
        assert!(matches!(
            err,
            PerceptionError::Model(ModelError::DimensionMismatch {
                context: "perceive::filter_step(q_prev)",
                expected: 2,
                actual: 3,
            })
        ));

        let err = filter(&model, model.initial_ref(), 7, 0).unwrap_err();
        assert!(matches!(
            err,
            PerceptionError::Model(ModelError::IndexOutOfBounds {
                context: "perceive::filter_step(action)",
                index: 7,
                bound: 1,
            })
        ));

        let err = filter(&model, model.initial_ref(), 0, 9).unwrap_err();
        assert!(matches!(
            err,
            PerceptionError::Model(ModelError::IndexOutOfBounds {
                context: "perceive::filter_step(observation)",
                index: 9,
                bound: 2,
            })
        ));

        let err = predict_step(&model, &q, 0).unwrap_err();
        assert!(matches!(
            err,
            PerceptionError::Model(ModelError::DimensionMismatch {
                context: "perceive::predict_step(q_prev)",
                ..
            })
        ));
    }

    #[test]
    fn online_filter_state_machine_is_exhaustive() {
        let model = tiny_model();
        let mut online = OnlineFilter::new(&model);

        // step() before start() is a typed state-machine error.
        assert!(matches!(
            online.step(0, 1).unwrap_err(),
            PerceptionError::NotStarted
        ));

        // start() succeeds exactly once, with the valid observation o = 1.
        let step = online.start(1).unwrap();
        assert_eq!(step.posterior.argmax(), (1, 1.0));
        assert!(online.is_started());
        assert_eq!(online.observations(), 1);
        assert!(matches!(
            online.start(1).unwrap_err(),
            PerceptionError::AlreadyStarted
        ));

        // Ordinary recursion from here on (identity B keeps the point mass).
        online.step(0, 1).unwrap();
        assert_eq!(online.observations(), 2);
        assert!(online.log_evidence() <= 0.0 && online.log_evidence().is_finite());
        assert!(online.negative_log_evidence() >= 0.0);
        assert!(online.last_step().is_some());
        assert_eq!(online.model().n_states(), 2);
    }

    #[test]
    fn online_filter_evidence_accumulates_in_log_space() {
        // A model whose every state emits o=0 with probability 0.1: each observation
        // contributes exactly ln(0.1) regardless of the belief.
        let a = LikelihoodFactor::from_rows(
            3,
            3,
            3,
            vec![
                vec![(0, 0.1), (1, 0.45), (2, 0.45)],
                vec![(0, 0.1), (1, 0.45), (2, 0.45)],
                vec![(0, 0.1), (1, 0.45), (2, 0.45)],
            ],
        )
        .unwrap();
        let b = TransitionFactor::stationary_identity(3, 1).unwrap();
        let c = PreferenceFactor::uniform(3).unwrap();
        let d = InitialStateFactor::uniform(3).unwrap();
        let e = HabitFactor::uniform(1, 1).unwrap();
        let model = SparseGenerativeModel::new(a, b, c, d, e).unwrap();

        let mut online = OnlineFilter::new(&model);
        online.start(0).unwrap();
        for _ in 0..9 {
            online.step(0, 0).unwrap();
        }
        // 10 observations × ln(0.1), accumulated without ever forming the product.
        assert!((online.log_evidence() - 10.0 * 0.1_f64.ln()).abs() < 1e-12);
        assert!((online.evidence() - 1e-10).abs() < 1e-23);
        assert!((online.negative_log_evidence() + online.log_evidence()).abs() < 1e-12);

        // reset() restores the factory state exactly.
        online.reset();
        assert_eq!(online.observations(), 0);
        assert_eq!(online.log_evidence(), 0.0);
        assert!(!online.is_started());
        assert!(online.last_step().is_none());
        assert_eq!(online.belief(), model.initial_ref());
    }

    #[test]
    fn set_belief_validates_and_handsoff() {
        let model = tiny_model();
        let mut online = OnlineFilter::new(&model);

        assert!(matches!(
            online
                .set_belief(SparseVec::uniform(4).unwrap())
                .unwrap_err(),
            PerceptionError::Model(ModelError::DimensionMismatch { .. })
        ));

        let handoff = SparseVec::point_mass(2, 0).unwrap();
        online.set_belief(handoff.clone()).unwrap();
        assert_eq!(online.belief(), &handoff);
        // Counters untouched by a belief hand-off.
        assert_eq!(online.observations(), 0);
        assert_eq!(online.log_evidence(), 0.0);

        // The handed-off belief is what the next start conditions from.
        let step = online.start(0).unwrap();
        assert_eq!(step.posterior.argmax(), (0, 1.0));
    }

    #[test]
    fn dyn_generative_model_object_safety() {
        let model = tiny_model();
        let dyn_model: &dyn GenerativeModel = &model;
        let q = filter(dyn_model, dyn_model.initial_ref(), 0, 1).unwrap();
        assert_eq!(q.argmax(), (1, 1.0));
        let mut online = OnlineFilter::new(dyn_model);
        online.start(1).unwrap();
        online.step(0, 1).unwrap();
        assert_eq!(online.observations(), 2);
    }
}
