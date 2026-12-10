//! **Facade** — the single integration interface for AGI substrates (`AIMEE`).
//!
//! This module gathers every public API of the crate behind one clear surface:
//! the [`Aimee`] closed-loop agent (Algorithm 1, C9), its [`AimeeConfig`], the
//! unified [`AimeeError`] / [`AimeeResult`] error algebra, and stateless one-call
//! wrappers for each component's literal interface (C1–C8, C10) that return the
//! unified error. Component modules remain available unchanged for power users;
//! the crate root re-exports every component item flat (see [`crate`]), and
//! [`crate::prelude`] curates the most common imports for glob use.
//!
//! | Facade entry | Component | Theorem |
//! |--------------|-----------|---------|
//! | [`Aimee::step`] / [`Aimee::act`] | C9 `Engine` (Algorithm 1) | Thms 2–9 |
//! | [`perceive`] / [`perceive_initial`] | C2 `Perception` | Thm 2 |
//! | [`predict`] / [`predict_full`] | C3 `Prediction` | Thm 3 |
//! | [`evaluate`] / [`evaluate_policy`] / [`evaluate_policies`] | C4 `ExpectedFreeEnergy` | Thm 4 |
//! | [`select`](self::select) | C5 `PolicySelection` | Thm 5 |
//! | [`Aimee::learn_likelihood`] / [`Aimee::learn_transition`] / [`Aimee::learn`] | C7 `Learner` | Thm 8 |
//! | [`candidates`] / [`generate_candidates`] | C8 `CandidateGenerator` | Thm 9 |
//! | [`affective_charge`] / [`charge_bound`] | C6 `Affect` | Thms 6–7 |
//! | [`checkpoint_model`] / [`restore_model`] | C1 `AIWM` codec | — |
//! | `continuous` | continuous `emotion_engine` substrate | — |
//!
//! # Quick start
//!
//! ```rust
//! use active_inference::facade::{Aimee, AimeeConfig};
//! use active_inference::model::line_world;
//! use active_inference::ActionRule;
//!
//! let mut model = line_world(6, 5, 0.1, 0)?;
//! let config = AimeeConfig::default().action_rule(ActionRule::Argmax);
//! let mut agent = Aimee::new(&mut model, config)?;
//!
//! let mut state = 0usize;
//! for _ in 0..12 {
//!     let decision = agent.step(state)?;
//!     state = if decision.action == 0 {
//!         state.saturating_sub(1)
//!     } else {
//!         (state + 1).min(5)
//!     };
//! }
//! assert_eq!(state, 5);
//!
//! // One more observation at the goal concentrates the belief there.
//! let decision = agent.step(state)?;
//! assert!(decision.belief.prob(5) > 0.5);
//! assert_eq!(agent.steps(), 13);
//!
//! agent.reset();
//! assert_eq!(agent.steps(), 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! For the minimal loop (action only), use [`Aimee::act`]. For component-level
//! work without the closed loop, use the stateless wrappers below or the flat
//! crate-root functions (which return the per-component error types).
//!
//! # Error handling
//!
//! Every facade entry returns [`AimeeResult`]. All component errors convert
//! into [`AimeeError`] via `From`, so `?` works uniformly. Match on
//! [`AimeeError`] variants to recover the originating component error.

use std::io::{Read, Write};

use crate::affect::{Affect, AffectError};
use crate::candidates::{BeamConfig, CandidateError, CandidateSet};
use crate::efe::{EfeBatch, EfeError, EfeOptions, EfeParts, PolicyEfe};
use crate::emotion_coupling::{CouplingConfig, CouplingError, EmotionCoupling};
pub use crate::engine::EngineSnapshot;
use crate::engine::{ActionRule, AgentError, Engine, EngineConfig, EngineError, EngineStep};
use crate::learn::{Learner, LearningConfig, LearningError, LearningOutcome, LearningStats};
use crate::model::{
    Action, GenerativeModel, ModelError, ModelFootprint, MutableGenerativeModel, Observation,
    Policy, Prob, SparseGenerativeModel, SparseVec,
};
use crate::perceive::PerceptionError;
use crate::predict::{PolicyRollout, PredictionError, RolloutOptions};
use crate::select::{PolicyPosterior, SelectionError};
use crate::work::footprint_of;

/// Result alias for facade operations.
pub type AimeeResult<T> = Result<T, AimeeError>;

/// Unified error type for the facade: every component error, wrapped.
///
/// Each variant preserves the originating component error for inspection via
/// [`std::error::Error::source`], so error chains work with `anyhow`/logging.
/// Match on the variant to handle failures by phase (perceive, plan, emote,
/// act, learn).
#[derive(Debug)]
pub enum AimeeError {
    /// A C1 generative-model failure ([`ModelError`]).
    Model(ModelError),
    /// A C2 perception failure ([`PerceptionError`]).
    Perception(PerceptionError),
    /// A C3 prediction failure ([`PredictionError`]).
    Prediction(PredictionError),
    /// A C4 expected-free-energy failure ([`EfeError`]).
    Efe(EfeError),
    /// A C5 policy-selection failure ([`SelectionError`]).
    Selection(SelectionError),
    /// A C6 discrete-affect failure ([`AffectError`]).
    Affect(AffectError),
    /// A C6 cross-connect failure ([`CouplingError`]).
    Coupling(CouplingError),
    /// A C7 learning failure ([`LearningError`]).
    Learning(LearningError),
    /// A C8 candidate-generation failure ([`CandidateError`]).
    Candidate(CandidateError),
    /// A C9 engine failure ([`EngineError`]).
    Engine(EngineError),
    /// A C6 end-to-end agent failure ([`AgentError`]).
    Agent(AgentError),
    /// A continuous-substrate failure (`emotion_engine::Error`).
    Emotion(emotion_engine::Error),
}

impl std::fmt::Display for AimeeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(err) => write!(f, "aimee model: {err}"),
            Self::Perception(err) => write!(f, "aimee perceive: {err}"),
            Self::Prediction(err) => write!(f, "aimee predict: {err}"),
            Self::Efe(err) => write!(f, "aimee evaluate: {err}"),
            Self::Selection(err) => write!(f, "aimee select: {err}"),
            Self::Affect(err) => write!(f, "aimee affect: {err}"),
            Self::Coupling(err) => write!(f, "aimee coupling: {err}"),
            Self::Learning(err) => write!(f, "aimee learn: {err}"),
            Self::Candidate(err) => write!(f, "aimee candidates: {err}"),
            Self::Engine(err) => write!(f, "aimee engine: {err}"),
            Self::Agent(err) => write!(f, "aimee agent: {err}"),
            Self::Emotion(err) => write!(f, "aimee emotion: {err}"),
        }
    }
}

impl std::error::Error for AimeeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::Perception(err) => Some(err),
            Self::Prediction(err) => Some(err),
            Self::Efe(err) => Some(err),
            Self::Selection(err) => Some(err),
            Self::Affect(err) => Some(err),
            Self::Coupling(err) => Some(err),
            Self::Learning(err) => Some(err),
            Self::Candidate(err) => Some(err),
            Self::Engine(err) => Some(err),
            Self::Agent(err) => Some(err),
            Self::Emotion(err) => Some(err),
        }
    }
}

impl From<ModelError> for AimeeError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<PerceptionError> for AimeeError {
    fn from(err: PerceptionError) -> Self {
        Self::Perception(err)
    }
}

impl From<PredictionError> for AimeeError {
    fn from(err: PredictionError) -> Self {
        Self::Prediction(err)
    }
}

impl From<EfeError> for AimeeError {
    fn from(err: EfeError) -> Self {
        Self::Efe(err)
    }
}

impl From<SelectionError> for AimeeError {
    fn from(err: SelectionError) -> Self {
        Self::Selection(err)
    }
}

impl From<AffectError> for AimeeError {
    fn from(err: AffectError) -> Self {
        Self::Affect(err)
    }
}

impl From<CouplingError> for AimeeError {
    fn from(err: CouplingError) -> Self {
        Self::Coupling(err)
    }
}

impl From<LearningError> for AimeeError {
    fn from(err: LearningError) -> Self {
        Self::Learning(err)
    }
}

impl From<CandidateError> for AimeeError {
    fn from(err: CandidateError) -> Self {
        Self::Candidate(err)
    }
}

impl From<EngineError> for AimeeError {
    fn from(err: EngineError) -> Self {
        Self::Engine(err)
    }
}

impl From<AgentError> for AimeeError {
    fn from(err: AgentError) -> Self {
        Self::Agent(err)
    }
}

impl From<emotion_engine::Error> for AimeeError {
    fn from(err: emotion_engine::Error) -> Self {
        Self::Emotion(err)
    }
}

/// Fixed design budgets and component configuration for the [`Aimee`] loop.
///
/// Thin facade over [`EngineConfig`] with builder methods; validation is
/// deferred to [`Self::validate`] / [`Aimee::new`] (following the
/// [`EngineConfig`] convention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimeeConfig {
    inner: EngineConfig,
}

impl Default for AimeeConfig {
    fn default() -> Self {
        Self {
            inner: EngineConfig::default(),
        }
    }
}

impl From<EngineConfig> for AimeeConfig {
    fn from(inner: EngineConfig) -> Self {
        Self { inner }
    }
}

impl From<AimeeConfig> for EngineConfig {
    fn from(config: AimeeConfig) -> Self {
        config.inner
    }
}

impl AimeeConfig {
    /// The default configuration (identical to [`EngineConfig::default`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap an [`EngineConfig`] (see also [`From<EngineConfig>`]).
    #[must_use]
    pub fn from_engine_config(inner: EngineConfig) -> Self {
        Self { inner }
    }

    /// Unwrap into the underlying [`EngineConfig`].
    #[must_use]
    pub fn into_engine_config(self) -> EngineConfig {
        self.inner
    }

    /// Borrow the underlying [`EngineConfig`].
    #[must_use]
    pub fn engine_config(&self) -> &EngineConfig {
        &self.inner
    }

    /// Planning horizon $H$ ($> 0$).
    #[must_use]
    pub fn horizon(mut self, horizon: usize) -> Self {
        self.inner.horizon = horizon;
        self
    }

    /// Maximum retained candidate count $K$ ($> 0$).
    #[must_use]
    pub fn beam(mut self, beam: usize) -> Self {
        self.inner.beam = beam;
        self
    }

    /// Affective update rate $\eta \ge 0$ (distinct from the learning rate).
    #[must_use]
    pub fn eta(mut self, eta: Prob) -> Self {
        self.inner.eta = eta;
        self
    }

    /// Initial expected and inferred precision ($> 0$).
    #[must_use]
    pub fn initial_precision(mut self, initial_precision: Prob) -> Self {
        self.inner.initial_precision = initial_precision;
        self
    }

    /// How ACT turns the policy posterior into an action.
    #[must_use]
    pub fn action_rule(mut self, action_rule: ActionRule) -> Self {
        self.inner.action_rule = action_rule;
        self
    }

    /// C4 evaluation options (exact by default).
    #[must_use]
    pub fn efe(mut self, efe: EfeOptions) -> Self {
        self.inner.efe = efe;
        self
    }

    /// Per-first-action candidate quota ($0$ disables).
    #[must_use]
    pub fn first_action_quota(mut self, first_action_quota: usize) -> Self {
        self.inner.first_action_quota = first_action_quota;
        self
    }

    /// Continuous/discrete emotion cross-connect parameters.
    #[must_use]
    pub fn coupling(mut self, coupling: CouplingConfig) -> Self {
        self.inner.coupling = coupling;
        self
    }

    /// C7 learning parameters.
    #[must_use]
    pub fn learning(mut self, learning: LearningConfig) -> Self {
        self.inner.learning = learning;
        self
    }

    /// Planning horizon $H$.
    #[must_use]
    pub fn get_horizon(&self) -> usize {
        self.inner.horizon
    }

    /// Maximum retained candidate count $K$.
    #[must_use]
    pub fn get_beam(&self) -> usize {
        self.inner.beam
    }

    /// Validate model-independent parameters through the frozen component APIs.
    ///
    /// # Errors
    /// Returns the originating component error for invalid budgets, rates,
    /// precisions, learning settings, or coupling settings. Model-dependent
    /// quota feasibility is checked by [`Aimee::new`].
    pub fn validate(&self) -> AimeeResult<()> {
        Ok(self.inner.validate()?)
    }
}

/// Production Algorithm-1 agent borrowing a mutable generative model via C7.
///
/// [`Aimee`] is the facade over [`Engine`]: it runs
/// *perceive → candidates → predict → evaluate → emotion → select → act → learn*
/// on each [`Self::step`] and returns the full [`EngineStep`] telemetry. No
/// component math is re-implemented here; every method delegates to the frozen
/// component APIs.
///
/// Construction snapshots the initial belief. [`Self::reset`] resets only
/// episode filtering state, not learned parameters, emotion, or the sampling
/// stream. No environment transition is performed here: feed
/// `step(o_t)?.action` (or [`Self::act`]) to the environment and pass its next
/// observation to the next call.
pub struct Aimee<'m, M: MutableGenerativeModel> {
    engine: Engine<'m, M>,
}

impl<'m, M: MutableGenerativeModel> Aimee<'m, M> {
    /// Start at the model's prior $D$.
    ///
    /// # Errors
    /// See [`Self::with_belief`]. No model rows are modified during construction.
    pub fn new(model: &'m mut M, config: AimeeConfig) -> AimeeResult<Self> {
        Ok(Self {
            engine: Engine::new(model, config.into_engine_config())?,
        })
    }

    /// Start from a supplied prior (also used by [`Self::reset`]).
    ///
    /// # Errors
    /// Returns typed errors for invalid component configuration, empty
    /// dimensions, belief dimension mismatch, candidate quota infeasibility,
    /// or learner setup. All configuration checks precede any learning or
    /// environment action.
    pub fn with_belief(
        model: &'m mut M,
        belief: SparseVec,
        config: AimeeConfig,
    ) -> AimeeResult<Self> {
        Ok(Self {
            engine: Engine::with_belief(model, belief, config.into_engine_config())?,
        })
    }

    /// Execute PERCEIVE → CANDIDATES/PREDICT/EVALUATE → EMOTE → ACT → LEARN and
    /// return the full decision telemetry.
    ///
    /// # Errors
    /// Errors retain their component phase in [`AimeeError`]. Filtering and
    /// planning failures leave the agent unchanged. Later phases follow C6/C7
    /// commit semantics: this is **not** a transaction across emotion, RNG,
    /// and learned parameters. Belief, previous action, evidence, and the
    /// episode counter commit only on success; after a late error,
    /// inspect/reconstruct the agent rather than blindly retrying.
    pub fn step(&mut self, observation: Observation) -> AimeeResult<EngineStep> {
        Ok(self.engine.step(observation)?)
    }

    /// Minimal loop: execute one cycle and return only the selected action.
    ///
    /// Equivalent to `self.step(observation).map(|s| s.action)`; use
    /// [`Self::step`] when the telemetry (belief, precisions, work bound) is
    /// needed.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn act(&mut self, observation: Observation) -> AimeeResult<Action> {
        Ok(self.engine.step(observation)?.action)
    }

    /// Restore the constructor's prior and clear episode evidence and action
    /// history. Learning (including deferred counts), emotion, and RNG state
    /// persist.
    pub fn reset(&mut self) {
        self.engine.reset();
    }

    /// Current filtered state belief (the constructor's prior before the first step).
    pub fn belief(&self) -> &SparseVec {
        self.engine.belief()
    }

    /// Replace the current filtered belief (dimension must equal $N_S$).
    ///
    /// Does not reset the evidence accumulator, step counter, or previous
    /// action; the next [`Self::step`] filters from the injected belief
    /// through the previous action.
    ///
    /// # Errors
    /// [`crate::model::ModelError::DimensionMismatch`] if
    /// `belief.dimension() != model.n_states()` (wrapped as [`AimeeError::Model`]).
    pub fn set_belief(&mut self, belief: SparseVec) -> AimeeResult<()> {
        Ok(self.engine.set_belief(belief)?)
    }

    /// Number of successful decisions in the episode.
    pub fn steps(&self) -> u64 {
        self.engine.steps()
    }

    /// Last action, or `None` before the first successful decision / after reset.
    pub fn previous_action(&self) -> Option<Action> {
        self.engine.previous_action()
    }

    /// Accumulated observation log evidence.
    pub fn log_evidence(&self) -> Prob {
        self.engine.log_evidence()
    }

    /// Negative accumulated observation log evidence (observation surprise).
    pub fn negative_log_evidence(&self) -> Prob {
        self.engine.negative_log_evidence()
    }

    /// Expected precision used by the latest successful selection.
    pub fn expected_precision(&self) -> Prob {
        self.engine.expected_precision()
    }

    /// Bottom-up inferred precision.
    pub fn inferred_precision(&self) -> Prob {
        self.engine.inferred_precision()
    }

    /// Current valence $\ln(\text{expected precision})$.
    pub fn valence(&self) -> Prob {
        self.engine.valence()
    }

    /// Read-only C6 emotion cross-connect, for AGI introspection of the
    /// affective state, covariance, and innovation telemetry.
    pub fn coupling(&self) -> &EmotionCoupling {
        self.engine.coupling()
    }

    /// Capture episode state; model factors and learning evidence are separate.
    pub fn snapshot(&self) -> EngineSnapshot {
        self.engine.snapshot()
    }

    /// Restore episode state without changing model factors or learning evidence.
    ///
    /// # Errors
    /// As [`Engine::restore_snapshot`].
    pub fn restore_snapshot(&mut self, snapshot: &EngineSnapshot) -> AimeeResult<()> {
        Ok(self.engine.restore_snapshot(snapshot)?)
    }

    /// Mutable affective coupling, including the recalled-valence precision prior.
    pub fn coupling_mut(&mut self) -> &mut EmotionCoupling {
        self.engine.coupling_mut()
    }

    /// Absorb the likelihood event $(q_t, o_t)$ into $\alpha^{(A)}$ (C7,
    /// Equation (8)) outside the closed loop.
    ///
    /// # Errors
    /// As [`Learner::update_likelihood`].
    pub fn learn_likelihood(
        &mut self,
        s_belief: &SparseVec,
        obs: Observation,
    ) -> AimeeResult<LearningOutcome> {
        Ok(self.engine.learner_mut().update_likelihood(s_belief, obs)?)
    }

    /// Absorb the transition event $(q_{t-1}, u, q_t)$ into $\alpha^{(B)}_u$
    /// (C7, Equation (8)) outside the closed loop.
    ///
    /// # Errors
    /// As [`Learner::update_transition`].
    pub fn learn_transition(
        &mut self,
        s_prev: &SparseVec,
        action: Action,
        s_next: &SparseVec,
    ) -> AimeeResult<LearningOutcome> {
        Ok(self
            .engine
            .learner_mut()
            .update_transition(s_prev, action, s_next)?)
    }

    /// Absorb the Algorithm-1 step-8 events $(q_{t-1}, u, q_t)$ then $(q_t, o)$
    /// in one call (C7 [`Learner::observe`]).
    ///
    /// # Errors
    /// As [`Learner::observe`].
    pub fn learn(
        &mut self,
        s_prev: &SparseVec,
        action: Action,
        obs: Observation,
        s_next: &SparseVec,
    ) -> AimeeResult<(LearningOutcome, LearningOutcome)> {
        Ok(self
            .engine
            .learner_mut()
            .observe(s_prev, action, obs, s_next)?)
    }

    /// Flush deferred parameter counts into the model; no effect on the belief.
    ///
    /// # Errors
    /// Propagates a C7 concentration/commit failure.
    pub fn flush(&mut self) -> AimeeResult<usize> {
        Ok(self.engine.flush()?)
    }

    /// C7 complete-data log likelihood under the accumulated counts.
    ///
    /// # Errors
    /// Propagates a C7 numerical or model failure.
    pub fn complete_data_log_likelihood(&self) -> AimeeResult<Prob> {
        Ok(self.engine.complete_data_log_likelihood()?)
    }

    /// Cumulative parameter-learning work counters (persist across reset).
    pub fn stats(&self) -> &LearningStats {
        self.engine.stats()
    }

    /// Read-only C7 learner, including concentration and likelihood audits.
    pub fn learner(&self) -> &Learner<'m, M> {
        self.engine.learner()
    }

    /// Mutable C7 learner, for driving the C7 interface directly.
    pub fn learner_mut(&mut self) -> &mut Learner<'m, M> {
        self.engine.learner_mut()
    }

    /// Read-only view of the learned model.
    pub fn model(&self) -> &M {
        self.engine.model()
    }

    /// Mutable view of the learned model (homeostatic factor edits).
    pub fn model_mut(&mut self) -> &mut M {
        self.engine.learner_mut().model_mut()
    }

    /// Exact structural sparsity and degree telemetry (C1 footprint).
    pub fn footprint(&self) -> ModelFootprint {
        footprint_of(self.model())
    }

    /// The immutable agent configuration.
    pub fn config(&self) -> &EngineConfig {
        self.engine.config()
    }

    /// Release the mutable model. Deferred callers must [`Self::flush`] first.
    pub fn into_model(self) -> &'m mut M {
        self.engine.into_model()
    }

    /// Unwrap into the underlying [`Engine`] (escape hatch to the component API).
    pub fn into_engine(self) -> Engine<'m, M> {
        self.engine
    }
}

impl<'m> Aimee<'m, SparseGenerativeModel> {
    /// Serialize the learned world model $(A, B, C, D, E)$ into deterministic
    /// `AIWM` v1 bytes (C1 checkpoint codec).
    ///
    /// The checkpoint covers the model factors only, not the learner
    /// concentrations, affective state, or episode counters; see
    /// [`checkpoint_model`] and `Documentation/CHECKPOINTING.md`.
    pub fn checkpoint(&self) -> Vec<u8> {
        self.model().to_bytes()
    }
}

/// One full perception update, Equation (1) — the C2 specification interface
/// ([`crate::perceive::filter`], Theorem 2) with the unified error.
///
/// # Errors
/// As [`crate::perceive::filter`].
pub fn perceive<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prev: &SparseVec,
    action: Action,
    obs: Observation,
) -> AimeeResult<SparseVec> {
    Ok(crate::perceive::filter(model, q_prev, action, obs)?)
}

/// $t = 0$ base case of Equation (1) without a transition
/// ([`crate::perceive::filter_initial`]) with the unified error.
///
/// # Errors
/// As [`crate::perceive::filter_initial`].
pub fn perceive_initial<M: GenerativeModel + ?Sized>(
    model: &M,
    q_prior: &SparseVec,
    obs: Observation,
) -> AimeeResult<SparseVec> {
    Ok(crate::perceive::filter_initial(model, q_prior, obs)?)
}

/// Exact policy roll-out $q_1..q_H$ — the C3 specification interface
/// ([`crate::predict::rollout`], Theorem 3) with the unified error.
///
/// # Errors
/// As [`crate::predict::rollout`].
pub fn predict<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
) -> AimeeResult<Vec<SparseVec>> {
    Ok(crate::predict::rollout(model, q0, policy)?)
}

/// Full roll-out report with predicted observations and certified error bounds
/// ([`crate::predict::rollout_with`]) with the unified error.
///
/// # Errors
/// As [`crate::predict::rollout_with`].
pub fn predict_full<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    options: &RolloutOptions,
) -> AimeeResult<PolicyRollout> {
    Ok(crate::predict::rollout_with(model, q0, policy, options)?)
}

/// Predicted observation distribution $q(o) = \sum_s A_{os}\, q(s)$
/// ([`crate::predict::predict_observation`], Theorem 3) with the unified error.
///
/// # Errors
/// As [`crate::predict::predict_observation`].
pub fn predict_observation<M: GenerativeModel + ?Sized>(
    model: &M,
    state_belief: &SparseVec,
) -> AimeeResult<SparseVec> {
    Ok(crate::predict::predict_observation(model, state_belief)?)
}

/// Expected free energy of a marginal sequence — the C4 specification
/// interface ([`crate::efe::evaluate`], Theorem 4) with the unified error.
///
/// # Errors
/// As [`crate::efe::evaluate`].
pub fn evaluate<M: GenerativeModel + ?Sized>(
    model: &M,
    marginals: &[SparseVec],
) -> AimeeResult<EfeParts> {
    Ok(crate::efe::evaluate(model, marginals)?)
}

/// Roll `policy` out from `q0` and evaluate it under `options`
/// ([`crate::efe::evaluate_policy`]) with the unified error.
///
/// # Errors
/// As [`crate::efe::evaluate_policy`].
pub fn evaluate_policy<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policy: &Policy,
    options: &EfeOptions,
) -> AimeeResult<PolicyEfe> {
    Ok(crate::efe::evaluate_policy(model, q0, policy, options)?)
}

/// Evaluate every candidate policy from the same belief `q0`
/// ([`crate::efe::evaluate_policies`]) with the unified error.
///
/// # Errors
/// As [`crate::efe::evaluate_policies`].
pub fn evaluate_policies<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    policies: &[Policy],
    options: &EfeOptions,
) -> AimeeResult<EfeBatch> {
    Ok(crate::efe::evaluate_policies(model, q0, policies, options)?)
}

/// Precision-weighted policy posterior and first-action marginal — the C5
/// specification interface ([`crate::select::select`], Theorem 5) with the
/// unified error.
///
/// # Errors
/// As [`crate::select::select`].
pub fn select<M: GenerativeModel + ?Sized>(
    model: &M,
    candidates: &[Policy],
    gammas: &[Prob],
    g: &[Prob],
    habit_logits: &[Prob],
) -> AimeeResult<(PolicyPosterior, SparseVec)> {
    Ok(crate::select::select(
        model,
        candidates,
        gammas,
        g,
        habit_logits,
    )?)
}

/// Bounded beam search over policies — the C8 specification interface
/// ([`crate::candidates::candidates`]) with the unified error.
///
/// # Errors
/// As [`crate::candidates::candidates`].
pub fn candidates<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    horizon: usize,
    beam: usize,
) -> AimeeResult<Vec<Policy>> {
    Ok(crate::candidates::candidates(model, q0, horizon, beam)?)
}

/// One-shot full candidate generation under `config`
/// ([`crate::candidates::generate_candidates`]) with the unified error.
///
/// # Errors
/// As [`crate::candidates::generate_candidates`].
pub fn generate_candidates<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    config: BeamConfig,
) -> AimeeResult<CandidateSet> {
    Ok(crate::candidates::generate_candidates(model, q0, config)?)
}

/// Affective charge $\mathrm{AC} = \mathbb{E}_{\hat\gamma}[G] -
/// \mathbb{E}_{\bar\gamma}[G]$ (Theorem 6) for explicit precisions.
///
/// Constructs the discrete [`Affect`] with expected precision `gamma_bar` and
/// inferred precision `gamma_hat`, then evaluates [`Affect::charge`].
///
/// # Errors
/// As [`Affect::charge`] (non-finite $G$, length mismatch, invalid precision).
pub fn affective_charge(
    g: &[Prob],
    habit_logits: &[Prob],
    gamma_hat: Prob,
    gamma_bar: Prob,
) -> AimeeResult<Prob> {
    Ok(Affect::with_precisions(gamma_bar, gamma_hat)?.charge(g, habit_logits)?)
}

/// Popoviciu–Lipschitz bound $|\mathrm{AC}| \le |\hat\gamma - \bar\gamma|\,
/// (G_{\max} - G_{\min})^2 / 4$ (Theorem 6) with the unified error.
///
/// # Errors
/// As [`crate::affect::charge_bound`].
pub fn charge_bound(g: &[Prob], gamma_hat: Prob, gamma_bar: Prob) -> AimeeResult<Prob> {
    Ok(crate::affect::charge_bound(g, gamma_hat, gamma_bar)?)
}

/// Serialize the world model $(A, B, C, D, E)$ into deterministic `AIWM` v1
/// bytes (C1 checkpoint codec).
pub fn checkpoint_model(model: &SparseGenerativeModel) -> Vec<u8> {
    model.to_bytes()
}

/// Deserialize and fully re-validate a world model from `AIWM` v1 bytes.
///
/// # Errors
/// As [`SparseGenerativeModel::from_bytes`].
pub fn restore_model(bytes: &[u8]) -> AimeeResult<SparseGenerativeModel> {
    Ok(SparseGenerativeModel::from_bytes(bytes)?)
}

/// Write the `AIWM` v1 checkpoint to any [`Write`] sink.
///
/// # Errors
/// As [`SparseGenerativeModel::write_to`].
pub fn checkpoint_model_to<W: Write>(
    model: &SparseGenerativeModel,
    writer: W,
) -> AimeeResult<()> {
    Ok(model.write_to(writer)?)
}

/// Read and validate an `AIWM` v1 checkpoint from any [`Read`] source.
///
/// # Errors
/// As [`SparseGenerativeModel::read_from`].
pub fn restore_model_from<R: Read>(reader: R) -> AimeeResult<SparseGenerativeModel> {
    Ok(SparseGenerativeModel::read_from(reader)?)
}
