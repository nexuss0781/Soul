//! **C9 `Engine`** — the production orchestrator implementing **Algorithm 1**
//! (`paper.md` §11 AIMEE-LOOP; `ENGINEERING.md` §3 C9, §4): the closed control loop
//! *perceive → candidates → predict → evaluate → emotion → select → act → learn* that
//! downstream AGI components consume. Each phase is a **frozen component** driven through its
//! public API — no component math is re-implemented here:
//!
//! | Algorithm 1 | Phase | Component / theorem |
//! |-------------|-------|---------------------|
//! | 1 `PERCEIVE` | $q_t \leftarrow \mathrm{Filter}(q_{t-1}, o_t, a_{t-1}; M)$ | C2 [`filter_step`] / [`filter_initial_step`] (**Thm 2**) |
//! | 2 `CANDIDATES` | $\Pi \leftarrow \mathrm{BeamSearch}(K, H; M)$, $\lvert\Pi\rvert \le K$ | C8 [`CandidateGenerator`] (**Thm 9** bound) |
//! | 3 `PREDICT` + 4 `EVALUATE` | $q_\tau(\cdot\mid\pi)$, $G(\pi)$ | folded into C8's cursors; the returned `EfeBatch` is bit-identical to C4 `evaluate_policy` (C3 **Thm 3**, C4 **Thm 4**) |
//! | 5 `EMOTE` | $\hat\gamma$ read-back, $q(\pi)=\mathrm{softmax}(E-\bar\gamma G)$, $\mathrm{AC}$, $\bar\gamma \leftarrow \bar\gamma e^{-\eta\,\mathrm{AC}}$ | C6 [`EmotionCoupling`] (**Thms 5–7**) |
//! | 6 `ACT` | $a_t \leftarrow$ first action of a policy drawn from $q(\pi)$ | C5 [`PolicySelector`] + [`ActionRule`] (**Thm 5**) |
//! | 7 `LEARN` | $A, B$ by Eq. (8) from $(q_{t-1}, a_{t-1}, o_t, q_t)$ | C7 [`Learner`] (**Thm 8**) |
//! | 8 `return` | $(a_t, q_t, \bar\gamma_t)$ + full audit trail | [`EngineStep`] |
//!
//! **Cost.** One [`Engine::step`] is $\mathcal{O}(K N_U H N_S d) = \mathcal{O}(n)$ with
//! $K, H, N_U, d$ design constants (**Theorem 9**, `ENGINEERING.md` §4) — no quadratic term.
//! Every step also returns a machine-independent [`CycleWork`] report: the structural
//! entry-visit counts of the cycle against the closed-form Theorem 9 bound
//! ([`CycleWork::within_theorem9_bound`], `paper.md` §10/§H) — deterministic operation
//! accounting, not wall-clock timing.
//!
//! **As-built refinements over the `ENGINEERING.md` sketch** (stated precisely, no claim the
//! maths does not support):
//!
//! - *The engine owns a mutable model through the C7 [`Learner`].* The sketch's
//!   `Box<dyn GenerativeModel>` cannot learn (step 7 needs `MutableGenerativeModel`);
//!   `Engine<'m, M>` holds `Learner<'m, M>` (which owns `&'m mut M`) and serves immutable
//!   reads through `learner.model()` — the borrow pattern C7 documented for the C2↔C7 loop.
//! - *Emotion runs before selection on the updated precision* — charge under
//!   $(\hat\gamma_{\text{readback}}, \bar\gamma_{t-1})$, commit
//!   $\bar\gamma \leftarrow \bar\gamma e^{-\eta\,\mathrm{AC}}$, then select under $\bar\gamma_t$:
//!   the C6 as-built note *“$\bar\gamma$ is the operative precision gain on C5's posterior”*
//!   (Theorem 7 as a control law). The inferred precision $\hat\gamma$ is read back
//!   bottom-up from the continuous emotion engine — Algorithm 1's `# infer precision` line
//!   realised by the shipped cross-connect.
//! - *ACT is a typed rule* ([`ActionRule`]): spec-literal inverse-CDF sampling from the
//!   action marginal with a deterministic SplitMix64 stream, or the argmax mode for
//!   deterministic consumers.
//! - *Step 7 learns exactly Algorithm 1's events:* `update_likelihood(q_t, o_t)` at $t = 0$
//!   (no previous transition exists), then `observe(q_{t-1}, a_{t-1}, o_t, q_t)` — the C7
//!   one-call hook — thereafter.
//! - *Learning defaults to `PriorSpec::Centered`* (refinement of the shipped factors); a
//!   production engine starts from a hand-built prior model and must not reset it. The §G
//!   `Flat` regime remains available through [`EngineConfig::learning`].
//!
//! The module also retains [`EmotionAgent`], the **C6 end-to-end integration harness**
//! (perceive → predict → EFE → emotion → select → act with the cross-connect live and
//! exhaustive candidates for small horizons) that the C6 tests lock.

use crate::affect::{Affect, AffectError};
use crate::candidates::{BeamConfig, CandidateError, CandidateGenerator};
use crate::efe::{EfeError, EfeOptions, EfeParts, evaluate_policies};
use crate::emotion_coupling::{
    CouplingConfig, CouplingError, CouplingOutcome, EmotionCoupling, default_affective_params,
};
use crate::learn::{
    Learner, LearningConfig, LearningError, LearningOutcome, LearningStats, PriorSpec,
};
use crate::model::{
    Action, GenerativeModel, ModelError, MutableGenerativeModel, Observation, Policy, Prob,
    SparseVec,
};
use crate::perceive::{OnlineFilter, PerceptionError, filter_initial_step, filter_step};
use crate::select::{PolicySelector, SelectionError};
use crate::work::{CycleWork, footprint_of};

/// Result alias for the C6 end-to-end agent.
pub type AgentResult<T> = Result<T, AgentError>;

/// Exhaustive error type for the C6 end-to-end agent.
#[derive(Debug)]
pub enum AgentError {
    /// A perception (filtering) failure.
    Perception(PerceptionError),
    /// An expected-free-energy evaluation failure.
    Efe(EfeError),
    /// A policy-selection failure.
    Selection(SelectionError),
    /// A C6 emotion cross-connect failure.
    Coupling(CouplingError),
    /// A C6 discrete-affect failure.
    Affect(crate::affect::AffectError),
    /// A generative-model contract failure.
    Model(ModelError),
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Perception(err) => write!(f, "emotion agent: {err}"),
            Self::Efe(err) => write!(f, "emotion agent: {err}"),
            Self::Selection(err) => write!(f, "emotion agent: {err}"),
            Self::Coupling(err) => write!(f, "emotion agent: {err}"),
            Self::Affect(err) => write!(f, "emotion agent: {err}"),
            Self::Model(err) => write!(f, "emotion agent: {err}"),
        }
    }
}

impl std::error::Error for AgentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Perception(err) => Some(err),
            Self::Efe(err) => Some(err),
            Self::Selection(err) => Some(err),
            Self::Coupling(err) => Some(err),
            Self::Affect(err) => Some(err),
            Self::Model(err) => Some(err),
        }
    }
}

impl From<PerceptionError> for AgentError {
    fn from(err: PerceptionError) -> Self {
        Self::Perception(err)
    }
}
impl From<EfeError> for AgentError {
    fn from(err: EfeError) -> Self {
        Self::Efe(err)
    }
}
impl From<SelectionError> for AgentError {
    fn from(err: SelectionError) -> Self {
        Self::Selection(err)
    }
}
impl From<CouplingError> for AgentError {
    fn from(err: CouplingError) -> Self {
        Self::Coupling(err)
    }
}
impl From<crate::affect::AffectError> for AgentError {
    fn from(err: crate::affect::AffectError) -> Self {
        Self::Affect(err)
    }
}
impl From<ModelError> for AgentError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

/// Enumerate every `n_actions^horizon` policy (C8-style candidate set for the C6 end-to-end
/// demonstration). Exponential in `horizon`; used only for small horizons.
pub fn enumerate_policies(n_actions: usize, horizon: usize) -> Vec<Policy> {
    if horizon == 0 || n_actions == 0 {
        return Vec::new();
    }
    let mut policies: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..horizon {
        let mut next = Vec::with_capacity(policies.len() * n_actions);
        for prefix in &policies {
            for a in 0..n_actions {
                let mut stepped = prefix.clone();
                stepped.push(a);
                next.push(stepped);
            }
        }
        policies = next;
    }
    policies
        .into_iter()
        .filter_map(|steps| Policy::new(steps).ok())
        .collect()
}

/// Configuration for the end-to-end agent.
#[derive(Clone, Copy, Debug)]
pub struct EmotionAgentConfig {
    /// Planning horizon `H` used to enumerate the candidate set (`paper.md` §3).
    pub horizon: usize,
    /// Affective learning rate `η` for the valence update (`paper.md` Eq. 7).
    pub eta: Prob,
    /// Cross-connect configuration for the continuous emotion engine.
    pub coupling: CouplingConfig,
}

/// Per-decision telemetry emitted by [`EmotionAgent::step`].
#[derive(Clone, Debug)]
pub struct StepReport {
    /// The selected first action `a_t`.
    pub action: usize,
    /// Expected (valence) precision `γ̄` after the emotion update.
    pub expected_precision: Prob,
    /// Valence `v = ln γ̄`.
    pub valence: Prob,
    /// Affective charge `AC` used this step.
    pub charge: Prob,
    /// Inferred precision `γ̂` read back from the continuous engine.
    pub inferred_precision: Prob,
    /// Expected free energies `G(π)` over the candidate set.
    pub g: Vec<Prob>,
    /// Precision-weighted policy posterior `q(π)` at the post-emotion operative precision
    /// `γ̄` — the C5 output shaped by C6 valence (Theorem 7).
    pub posterior: Vec<Prob>,
    /// Action marginal `p(a)` aggregated from `posterior`.
    pub action_marginal: Vec<Prob>,
    /// Full C6 cross-connect outcome (both affective subsystems).
    pub emotion: CouplingOutcome,
}

/// The active-inference agent with the C6 emotion subsystem closed into the control loop.
///
/// # Example
///
/// ```
/// use active_inference::engine::{EmotionAgent, EmotionAgentConfig, enumerate_policies};
/// use active_inference::emotion_coupling::CouplingConfig;
/// use active_inference::model::{line_world, GenerativeModel};
///
/// let model = line_world(6, 5, 0.15, 0).unwrap();
/// let config = EmotionAgentConfig {
///     horizon: 2,
///     eta: 0.5,
///     coupling: CouplingConfig::default(),
/// };
/// let mut agent = EmotionAgent::new(&model, 1.0, &config).unwrap();
/// let report = agent.step(0).unwrap();
/// assert!(report.action < model.n_actions());
/// ```
pub struct EmotionAgent<'m, M: GenerativeModel + ?Sized> {
    model: &'m M,
    filter: OnlineFilter<'m, M>,
    coupling: EmotionCoupling,
    selector: PolicySelector<'m, M>,
    eta: Prob,
    prev_action: Option<usize>,
}

impl<'m, M: GenerativeModel + ?Sized> EmotionAgent<'m, M> {
    /// Build an agent that enumerates all `n_actions^horizon` policies as its candidate set.
    ///
    /// # Errors
    ///
    /// [`AgentError::Model`] for a zero action space; otherwise as the underlying components
    /// (selection, affect, continuous emotion engine).
    pub fn new(
        model: &'m M,
        initial_precision: Prob,
        config: &EmotionAgentConfig,
    ) -> AgentResult<Self> {
        let n_actions = model.n_actions();
        if n_actions == 0 {
            return Err(AgentError::Model(ModelError::ZeroDimension {
                context: "EmotionAgent::new(n_actions)",
            }));
        }
        let candidates = enumerate_policies(n_actions, config.horizon);
        Self::with_candidates(model, candidates, initial_precision, config)
    }

    /// Build an agent from an explicit candidate set (e.g. a C8 beam-search output).
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_candidates(
        model: &'m M,
        candidates: Vec<Policy>,
        initial_precision: Prob,
        config: &EmotionAgentConfig,
    ) -> AgentResult<Self> {
        let selector = PolicySelector::new(model, candidates)?;
        let affect = Affect::new(initial_precision)?;
        let coupling = EmotionCoupling::with_default_dynamics(affect)?;
        let filter = OnlineFilter::new(model);
        Ok(Self {
            model,
            filter,
            coupling,
            selector,
            eta: config.eta,
            prev_action: None,
        })
    }

    /// The current causal posterior `q_t` (dimension `N_S`).
    #[inline]
    pub fn belief(&self) -> &crate::model::SparseVec {
        self.filter.belief()
    }

    /// Borrow the C6 cross-connect (discrete + continuous affect).
    #[inline]
    pub fn coupling(&self) -> &EmotionCoupling {
        &self.coupling
    }

    /// The current expected (valence) precision `γ̄`.
    #[inline]
    pub fn expected_precision(&self) -> Prob {
        self.coupling.expected_precision()
    }

    /// The current valence `v = ln γ̄`.
    #[inline]
    pub fn valence(&self) -> Prob {
        self.coupling.valence()
    }

    /// Advance one control step on observation `o_t` (`paper.md` §11 Algorithm 1).
    ///
    /// At `t = 0` the observation seeds the filter; thereafter the previous action's transition
    /// is applied before conditioning. Returns the selected first action `a_t` plus full
    /// emotion telemetry.
    ///
    /// # Errors
    ///
    /// As the underlying perceive / EFE / emotion / selection components.
    pub fn step(&mut self, observation: Observation) -> AgentResult<StepReport> {
        // C2 — perception (online variational filtering).
        match self.prev_action {
            None => {
                self.filter.start(observation)?;
            }
            Some(action) => {
                self.filter.step(action, observation)?;
            }
        }
        let q = self.filter.belief().clone();

        // C4 — expected free energy over the candidate set.
        let candidates = self.selector.candidates();
        let batch = evaluate_policies(self.model, &q, candidates, &EfeOptions::exact())?;
        let g = batch.g_values();
        let habit = self.selector.habits().to_vec();

        // C6 — emotion: discrete affect + continuous cross-connect. The valence update uses the
        // inferred precision supplied by the continuous engine on the previous step.
        let outcome = self.coupling.step(self.eta, &g, &habit)?;
        let gamma = outcome.expected_precision;

        // C5 — precision-weighted policy posterior, marginalise to the action.
        let (posterior, marginal) = self.selector.select(gamma, &g, &habit)?;
        let (action, _p) = self.selector.argmax_action(&posterior)?;
        self.prev_action = Some(action);

        Ok(StepReport {
            action,
            expected_precision: outcome.expected_precision,
            valence: outcome.valence,
            charge: outcome.charge,
            inferred_precision: outcome.inferred_precision,
            g,
            posterior: posterior.mass.to_dense(),
            action_marginal: marginal.to_dense(),
            emotion: outcome,
        })
    }
}

/// Result of one C9 orchestration operation.
pub type EngineResult<T> = Result<T, EngineError>;

/// Phase-preserving C9 error algebra. EFE failures are nested in `Candidates`.
#[derive(Debug)]
pub enum EngineError {
    /// Observation filtering failed.
    Perception(PerceptionError),
    /// Candidate generation, prediction, or EFE evaluation failed.
    Candidates(CandidateError),
    /// Policy selection failed.
    Selection(SelectionError),
    /// Discrete precision or affective-rate validation failed.
    Affect(AffectError),
    /// The continuous/discrete emotion cross-connect failed.
    Coupling(CouplingError),
    /// Parameter learning failed.
    Learning(LearningError),
    /// The model or initial belief violates a contract.
    Model(ModelError),
    /// A restored snapshot does not match the engine's dimensions.
    Dimension {
        /// What was being restored.
        what: &'static str,
        /// The engine's dimension.
        expected: usize,
        /// The snapshot's dimension.
        found: usize,
    },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Perception(err) => write!(f, "engine perception: {err}"),
            Self::Candidates(err) => write!(f, "engine candidates: {err}"),
            Self::Selection(err) => write!(f, "engine selection: {err}"),
            Self::Affect(err) => write!(f, "engine affect: {err}"),
            Self::Coupling(err) => write!(f, "engine coupling: {err}"),
            Self::Learning(err) => write!(f, "engine learning: {err}"),
            Self::Model(err) => write!(f, "engine model: {err}"),
            Self::Dimension {
                what,
                expected,
                found,
            } => write!(
                f,
                "engine restore: {what} has dimension {found}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Perception(err) => Some(err),
            Self::Candidates(err) => Some(err),
            Self::Selection(err) => Some(err),
            Self::Affect(err) => Some(err),
            Self::Coupling(err) => Some(err),
            Self::Learning(err) => Some(err),
            Self::Model(err) => Some(err),
            Self::Dimension { .. } => None,
        }
    }
}

impl From<PerceptionError> for EngineError {
    fn from(err: PerceptionError) -> Self {
        Self::Perception(err)
    }
}
impl From<CandidateError> for EngineError {
    fn from(err: CandidateError) -> Self {
        Self::Candidates(err)
    }
}
impl From<SelectionError> for EngineError {
    fn from(err: SelectionError) -> Self {
        Self::Selection(err)
    }
}
impl From<AffectError> for EngineError {
    fn from(err: AffectError) -> Self {
        Self::Affect(err)
    }
}
impl From<CouplingError> for EngineError {
    fn from(err: CouplingError) -> Self {
        Self::Coupling(err)
    }
}
impl From<LearningError> for EngineError {
    fn from(err: LearningError) -> Self {
        Self::Learning(err)
    }
}
impl From<ModelError> for EngineError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

/// Reproducible default seed for Algorithm 1's ACT phase.
pub const DEFAULT_ACTION_SEED: u64 = 0x4149_4d45_454c_4f4f;

/// How ACT turns the policy posterior's first-action marginal into an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionRule {
    /// Draw from the marginal (equivalent to drawing a policy then its first action).
    Sample {
        /// SplitMix64 seed; equal seeds and observations give equal trajectories.
        seed: u64,
    },
    /// Choose the marginal mode; ties use C5's deterministic index ordering.
    Argmax,
}

impl Default for ActionRule {
    fn default() -> Self {
        Self::Sample {
            seed: DEFAULT_ACTION_SEED,
        }
    }
}

/// Fixed design budgets and component configuration for the Algorithm-1 loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    /// Planning horizon H (> 0).
    pub horizon: usize,
    /// Maximum retained candidate count K (> 0).
    pub beam: usize,
    /// Affective update rate (>= 0), distinct from the parameter-learning rate.
    pub eta: Prob,
    /// Initial expected and inferred precision (> 0).
    pub initial_precision: Prob,
    /// Continuous/discrete emotion cross-connect parameters.
    pub coupling: CouplingConfig,
    /// C7 learning parameters; defaults to a prior centred on the shipped model.
    pub learning: LearningConfig,
    /// Sampling (default) or deterministic marginal mode.
    pub action_rule: ActionRule,
    /// C4 evaluation options, exact by default.
    pub efe: EfeOptions,
    /// Per-first-action candidate quota (0 disables); quota times actions must fit K.
    pub first_action_quota: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            horizon: 3,
            beam: 8,
            eta: 0.5,
            initial_precision: 1.0,
            coupling: CouplingConfig::default(),
            learning: LearningConfig {
                prior: PriorSpec::Centered { scale: 100.0 },
                ..LearningConfig::default()
            },
            action_rule: ActionRule::default(),
            efe: EfeOptions::exact(),
            first_action_quota: 0,
        }
    }
}

impl EngineConfig {
    /// Validate model-independent parameters through the frozen component APIs.
    ///
    /// # Errors
    /// Returns the originating component error for invalid budgets, rates, precisions,
    /// learning settings, or coupling settings. EFE options are valid by construction.
    /// Model-dependent quota
    /// feasibility is checked by [`Engine::new`].
    pub fn validate(&self) -> EngineResult<()> {
        BeamConfig::new(self.horizon, self.beam)?;
        if !self.eta.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "eta",
                value: self.eta,
            }
            .into());
        }
        if self.eta < 0.0 {
            return Err(AffectError::NegativeEta { eta: self.eta }.into());
        }
        let affect = Affect::new(self.initial_precision)?;
        self.learning.validate()?;
        // C6 validates dt/noise/scale. Guard its public clamp bounds here as well:
        // f64::clamp would otherwise panic for reversed or NaN bounds.
        let c = self.coupling;
        if !c.valence_gain.is_finite() {
            return Err(CouplingError::Config("valence_gain must be finite").into());
        }
        if !c.precision_floor.is_finite()
            || !c.precision_cap.is_finite()
            || c.precision_floor <= 0.0
            || c.precision_floor > c.precision_cap
        {
            return Err(CouplingError::Config(
                "precision bounds must be finite with 0 < floor <= cap",
            )
            .into());
        }
        EmotionCoupling::new(
            affect,
            crate::emotion_coupling::default_affective_params(),
            self.coupling,
        )?;
        Ok(())
    }
}

/// Learning events attributed to the current observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepLearning {
    /// A update using (q_t, o_t).
    pub likelihood: LearningOutcome,
    /// B update using (q_{t-1}, a_{t-1}, q_t); absent on the initial observation.
    pub transition: Option<LearningOutcome>,
}

/// A complete resumable snapshot of the engine's mutable state (not the model,
/// configuration, or learner — those are restored separately).
///
/// Produced by [`Engine::snapshot`] and consumed by [`Engine::restore_snapshot`];
/// the affine loop's continuous state and both discrete precisions are included,
/// so a resumed engine takes the same next decision as an uninterrupted one.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineSnapshot {
    /// Filtered state posterior `q_t`.
    pub belief: SparseVec,
    /// The previous action, if any.
    pub prev_action: Option<u32>,
    /// Accumulated log evidence.
    pub log_evidence: Prob,
    /// Number of steps taken.
    pub steps: u64,
    /// Continuous emotion-engine state `(t, u, m, P, ℓ)`.
    pub continuous: emotion_engine::EngineState,
    /// Discrete expected precision `γ̄`.
    pub expected_precision: Prob,
    /// Discrete inferred precision `γ̂`.
    pub inferred_precision: Prob,
    /// The RNG stream state, so sampling continues identically.
    pub rng: u64,
}

/// Algorithm 1's return triple plus the decision and learning audit trail.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineStep {
    /// Zero-based decision number in the current episode.
    pub step: u64,
    /// Action selected for the environment's next transition.
    pub action: Action,
    /// Filtered state posterior q_t, before parameter learning.
    pub belief: SparseVec,
    /// C8 candidates, in the same order as all policy-indexed telemetry.
    pub policies: Vec<Policy>,
    /// Expected free energy G for each candidate (before learning).
    pub g: Vec<Prob>,
    /// Full C4 decompositions for each candidate.
    pub parts: Vec<EfeParts>,
    /// Policy posterior under the updated expected precision.
    pub posterior: Vec<Prob>,
    /// First-action marginal, indexed by action.
    pub action_marginal: Vec<Prob>,
    /// Updated expected precision, the gain used for selection.
    pub expected_precision: Prob,
    /// Inferred precision read back from the continuous subsystem for the next step.
    pub inferred_precision: Prob,
    /// Updated valence ln(expected precision).
    pub valence: Prob,
    /// Affective charge used for the precision update.
    pub charge: Prob,
    /// Per-event Theorem-8 audits.
    pub learning: StepLearning,
    /// Deterministic work accounting of this cycle (Theorem 9 bound + measured visits,
    /// `crate::work`): machine-independent operation counts, never wall-clock timing.
    pub work: CycleWork,
    /// Accumulated observation log evidence in this episode.
    pub log_evidence: Prob,
    /// Negative accumulated log evidence (observation surprise).
    pub negative_log_evidence: Prob,
}

/// Production Algorithm-1 orchestrator borrowing a mutable generative model via C7.
///
/// Construction snapshots the initial belief. [`Self::reset`] resets only episode
/// filtering state, not learned parameters, emotion, or the sampling stream.
/// No environment transition is performed here: feed `step(o_t)?.action` to the
/// environment and pass its next observation to the next call.
pub struct Engine<'m, M: MutableGenerativeModel> {
    learner: Learner<'m, M>,
    coupling: EmotionCoupling,
    config: EngineConfig,
    beam_cfg: BeamConfig,
    prior: SparseVec,
    belief: SparseVec,
    prev_action: Option<Action>,
    log_evidence: Prob,
    steps: u64,
    rng: SplitMix64,
}

impl<'m, M: MutableGenerativeModel> Engine<'m, M> {
    /// Start at the model's prior D.
    ///
    /// # Errors
    /// See [`Self::with_belief`]. No model rows are modified during construction.
    pub fn new(model: &'m mut M, config: EngineConfig) -> EngineResult<Self> {
        let prior = model.initial();
        Self::with_belief(model, prior, config)
    }

    /// Start from a supplied prior (also used by [`Self::reset`]).
    ///
    /// # Errors
    /// Returns typed errors for invalid component configuration, empty dimensions,
    /// belief dimension mismatch, candidate quota infeasibility, or learner setup.
    /// All configuration checks precede any learning or environment action.
    pub fn with_belief(
        model: &'m mut M,
        belief: SparseVec,
        config: EngineConfig,
    ) -> EngineResult<Self> {
        config.validate()?;
        if model.n_states() == 0 || model.n_observations() == 0 || model.n_actions() == 0 {
            return Err(ModelError::ZeroDimension {
                context: "Engine::with_belief(model)",
            }
            .into());
        }
        if belief.dimension() != model.n_states() {
            return Err(ModelError::DimensionMismatch {
                context: "Engine::with_belief(belief)",
                expected: model.n_states(),
                actual: belief.dimension(),
            }
            .into());
        }
        let beam_cfg = BeamConfig::new(config.horizon, config.beam)?
            .with_efe_options(config.efe)
            .with_first_action_quota(config.first_action_quota);
        // Fail fast on model-dependent C8/EFE contracts; retain no stale model caches.
        CandidateGenerator::new(&*model, beam_cfg)?;
        let learner = Learner::with_config(model, config.learning)?;
        let coupling = EmotionCoupling::new(
            Affect::new(config.initial_precision)?,
            crate::emotion_coupling::default_affective_params(),
            config.coupling,
        )?;
        let seed = match config.action_rule {
            ActionRule::Sample { seed } => seed,
            ActionRule::Argmax => DEFAULT_ACTION_SEED,
        };
        Ok(Self {
            learner,
            coupling,
            config,
            beam_cfg,
            prior: belief.clone(),
            belief,
            prev_action: None,
            log_evidence: 0.0,
            steps: 0,
            rng: SplitMix64(seed),
        })
    }

    /// Execute PERCEIVE → CANDIDATES/PREDICT/EVALUATE → EMOTE → ACT → LEARN.
    ///
    /// # Errors
    /// Errors retain their component phase in [`EngineError`]. Filtering and planning
    /// failures leave the engine unchanged. Later phases follow C6/C7 commit semantics:
    /// this is **not** a transaction across emotion, RNG, and learned parameters.
    /// Belief, previous action, evidence, and the episode counter commit only on success;
    /// after a late error, inspect/reconstruct the engine rather than blindly retrying.
    pub fn step(&mut self, observation: Observation) -> EngineResult<EngineStep> {
        let prev_nnz = self.belief.nnz();
        let filtered = match self.prev_action {
            None => filter_initial_step(self.learner.model(), &self.belief, observation)?,
            Some(action) => filter_step(self.learner.model(), &self.belief, action, observation)?,
        };
        let belief = filtered.posterior;
        let set =
            CandidateGenerator::new(self.learner.model(), self.beam_cfg)?.generate(&belief)?;
        let g = set.g_values();
        let parts = set.evaluations.parts();
        let emotion = self.coupling.step(self.config.eta, &g, &set.habit_logits)?;
        let (action, posterior, marginal) = {
            let selector = PolicySelector::new(self.learner.model(), set.policies.clone())?;
            let (posterior, marginal) =
                selector.select(emotion.expected_precision, &g, &set.habit_logits)?;
            let action = match self.config.action_rule {
                ActionRule::Argmax => selector.argmax_action(&posterior)?.0,
                ActionRule::Sample { .. } => {
                    selector.sample_action(&posterior, self.rng.next_f64())?
                }
            };
            (action, posterior.mass.to_dense(), marginal.to_dense())
        };
        let learning = match self.prev_action {
            None => StepLearning {
                likelihood: self.learner.update_likelihood(&belief, observation)?,
                transition: None,
            },
            Some(previous) => {
                let (transition, likelihood) =
                    self.learner
                        .observe(&self.belief, previous, observation, &belief)?;
                StepLearning {
                    likelihood,
                    transition: Some(transition),
                }
            }
        };
        // Deterministic work accounting (Theorem 9, `crate::work`): structural entry
        // visits measured from this cycle's supports against the closed-form bound.
        let footprint = footprint_of(self.learner.model());
        let n_s = footprint.n_states as u64;
        let d_a = footprint.max_degree_a as u64;
        let d_b = footprint.max_degree_b as u64;
        let n_u = footprint.n_actions as u64;
        let filter_entries = prev_nnz as u64 * d_b + n_s * d_a + 2 * n_s;
        let likelihood_entries = belief.nnz() as u64 * (4 * d_a + 12)
            + learning.likelihood.modified_rows as u64 * (d_a + 4);
        let transition_entries = match &learning.transition {
            None => 0,
            Some(t) => n_s + prev_nnz as u64 * (4 * d_b + 12) + t.modified_rows as u64 * (d_b + 4),
        };
        let work = CycleWork {
            footprint,
            footprint_entries: (footprint.nnz_a + footprint.nnz_b) as u64,
            filter_entries,
            beam_steps: set.stats.kernel_steps(self.beam_cfg.horizon()),
            seed_steps: set.stats.seeds_evaluated as u64 * self.beam_cfg.horizon() as u64,
            beam_entries: set
                .stats
                .kernel_entries_upper(&footprint, self.beam_cfg.horizon()),
            learn_events: u64::from(learning.transition.is_some()) + 1,
            learn_entries: likelihood_entries.saturating_add(transition_entries),
            select_entries: (set.len() as u64).saturating_mul(n_u + 8),
            candidates: set.len(),
            beam: self.beam_cfg.beam(),
            horizon: self.beam_cfg.horizon(),
            refine_budget: self.beam_cfg.refine_budget(),
        };
        let step = self.steps;
        self.belief = belief.clone();
        self.prev_action = Some(action);
        self.log_evidence += filtered.log_evidence;
        self.steps += 1;
        Ok(EngineStep {
            step,
            action,
            belief,
            policies: set.policies,
            g,
            parts,
            posterior,
            action_marginal: marginal,
            expected_precision: emotion.expected_precision,
            inferred_precision: emotion.inferred_precision,
            valence: emotion.valence,
            charge: emotion.charge,
            learning,
            work,
            log_evidence: self.log_evidence,
            negative_log_evidence: -self.log_evidence,
        })
    }

    /// Restore the constructor's prior and clear episode evidence and action history.
    /// Learning (including deferred counts), emotion and RNG state persist.
    pub fn reset(&mut self) {
        self.belief = self.prior.clone();
        self.prev_action = None;
        self.log_evidence = 0.0;
        self.steps = 0;
    }

    /// Current filtered state belief (the constructor's prior before the first step).
    pub fn belief(&self) -> &SparseVec {
        &self.belief
    }

    /// Number of successful decisions in the episode.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Last action, or `None` before the first successful decision / after reset.
    pub fn previous_action(&self) -> Option<Action> {
        self.prev_action
    }

    /// Accumulated observation log evidence.
    pub fn log_evidence(&self) -> Prob {
        self.log_evidence
    }

    /// Negative accumulated observation log evidence.
    pub fn negative_log_evidence(&self) -> Prob {
        -self.log_evidence
    }

    /// Expected precision used by the latest successful selection.
    pub fn expected_precision(&self) -> Prob {
        self.coupling.expected_precision()
    }

    /// Bottom-up inferred precision.
    pub fn inferred_precision(&self) -> Prob {
        self.coupling.inferred_precision()
    }

    /// Current valence ln(expected precision).
    pub fn valence(&self) -> Prob {
        self.coupling.valence()
    }

    /// The immutable engine configuration.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Read-only view of the learned model.
    pub fn model(&self) -> &M {
        self.learner.model()
    }

    /// Read-only C7 learner, including concentration and likelihood audits.
    pub fn learner(&self) -> &Learner<'m, M> {
        &self.learner
    }

    /// Mutable C7 learner, for driving [`Learner::update_likelihood`] /
    /// [`Learner::update_transition`] / [`Learner::observe`] outside the closed loop
    /// (e.g. from the [`crate::facade`]). Symmetric with [`Self::learner`]; the
    /// learned factors are visible through [`Self::model`] in
    /// [`crate::learn::CommitMode::Immediate`] mode.
    pub fn learner_mut(&mut self) -> &mut Learner<'m, M> {
        &mut self.learner
    }

    /// Read-only C6 emotion cross-connect (discrete [`crate::affect::Affect`] coupled
    /// to the continuous `emotion_engine` substrate), for AGI introspection of the
    /// affective state, covariance, and innovation telemetry.
    pub fn coupling(&self) -> &EmotionCoupling {
        &self.coupling
    }

    /// Mutable access to the C6 cross-connect.
    ///
    /// Exposed for host-side precision priors that sit outside Algorithm 1 —
    /// e.g. biasing the next decision's expected precision from a recalled
    /// memory ([`EmotionCoupling::set_expected_precision`]). The loop's own
    /// emotion update still runs inside [`Self::step`].
    pub fn coupling_mut(&mut self) -> &mut EmotionCoupling {
        &mut self.coupling
    }

    /// Take a complete resumable snapshot of the engine's stateful subsystems:
    /// the belief, the previous action, the log-evidence, the step counter, and
    /// the whole affective loop (continuous state + both precisions).
    ///
    /// The fixed configuration is not included; a host restores with the same
    /// [`EngineConfig`] it constructed the engine with.
    ///
    /// # Panics
    ///
    /// Never in practice: `prev_action` is a `usize` by construction, so the
    /// `u32` widening below cannot fail. The `expect` documents that invariant
    /// rather than silently truncating.
    pub fn snapshot(&self) -> EngineSnapshot {
        let (continuous, expected_precision, inferred_precision) = self.coupling.snapshot();
        EngineSnapshot {
            belief: self.belief.clone(),
            prev_action: self
                .prev_action
                .map(|action| u32::try_from(action).expect("an action index always fits u32")),
            log_evidence: self.log_evidence,
            steps: self.steps,
            continuous,
            expected_precision,
            inferred_precision,
            rng: self.rng.state(),
        }
    }

    /// Restore the mutable state captured by [`Self::snapshot`].
    ///
    /// The model, the configuration and the learner are *not* touched: a host
    /// restores those from `AIWM` / `ALPH1` and then applies this snapshot, so the
    /// next [`Self::step`] continues the same trajectory.
    ///
    /// # Errors
    ///
    /// As the affective loop's restore: an inadmissible snapshot or precision.
    pub fn restore_snapshot(&mut self, snapshot: &EngineSnapshot) -> EngineResult<()> {
        if snapshot.belief.dimension() != self.belief.dimension() {
            return Err(EngineError::Dimension {
                what: "restored belief",
                expected: self.belief.dimension(),
                found: snapshot.belief.dimension(),
            });
        }
        self.coupling.restore(
            default_affective_params(),
            snapshot.continuous,
            snapshot.expected_precision,
            snapshot.inferred_precision,
        )?;
        self.belief = snapshot.belief.clone();
        self.prev_action = snapshot.prev_action.map(|action| action as Action);
        self.log_evidence = snapshot.log_evidence;
        self.steps = snapshot.steps;
        self.rng = SplitMix64::from_state(snapshot.rng);
        Ok(())
    }

    /// Replace the current filtered belief (dimension must equal $N_S$).
    ///
    /// This is the mid-episode counterpart of [`Self::with_belief`]: it does not
    /// reset the evidence accumulator, step counter, or previous action (unlike
    /// [`Self::reset`]), so the next [`Self::step`] filters from the injected belief
    /// through the previous action. Use it to hand off beliefs from an external
    /// estimator or to resume an episode from a checkpointed belief.
    ///
    /// # Errors
    /// [`ModelError::DimensionMismatch`] if `belief.dimension() != model.n_states()`.
    pub fn set_belief(&mut self, belief: SparseVec) -> EngineResult<()> {
        if belief.dimension() != self.learner.model().n_states() {
            return Err(ModelError::DimensionMismatch {
                context: "Engine::set_belief(belief)",
                expected: self.learner.model().n_states(),
                actual: belief.dimension(),
            }
            .into());
        }
        self.belief = belief;
        Ok(())
    }

    /// Cumulative parameter-learning work counters (persist across reset).
    pub fn stats(&self) -> &LearningStats {
        self.learner.stats()
    }

    /// Number of learned factor rows awaiting publication to the model.
    pub fn pending_rows(&self) -> usize {
        self.learner.pending_rows()
    }

    /// Whether any learned factor rows await publication.
    pub fn is_dirty(&self) -> bool {
        self.learner.is_dirty()
    }

    /// Flush deferred parameter counts into the model; no effect on the belief.
    ///
    /// # Errors
    /// Propagates a C7 concentration/commit failure.
    pub fn flush(&mut self) -> EngineResult<usize> {
        Ok(self.learner.flush()?)
    }

    /// C7 complete-data log likelihood under the accumulated counts.
    ///
    /// # Errors
    /// Propagates a C7 numerical or model failure.
    pub fn complete_data_log_likelihood(&self) -> EngineResult<Prob> {
        Ok(self.learner.complete_data_log_likelihood()?)
    }

    /// Release the mutable model. Deferred callers must [`Self::flush`] first.
    pub fn into_model(self) -> &'m mut M {
        self.learner.into_model()
    }
}

// Fully specified, platform-independent stream; no dependency or global randomness.
struct SplitMix64(u64);

impl SplitMix64 {
    /// The current 64-bit state, so a checkpoint can resume the exact stream.
    const fn state(&self) -> u64 {
        self.0
    }

    /// Rebuild the generator from a saved state.
    const fn from_state(state: u64) -> Self {
        Self(state)
    }

    fn next_f64(&mut self) -> Prob {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as Prob * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emotion_coupling::CouplingConfig;
    use crate::model::{GenerativeModel, line_world};

    #[test]
    fn splitmix64_known_stream_is_bounded_and_reproducible() {
        let mut rng = SplitMix64(0);
        let expected = [
            0xe220_a839_7b1d_cdafu64,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
        ];
        for word in expected {
            assert_eq!(rng.next_f64(), (word >> 11) as f64 / (1u64 << 53) as f64);
        }
        for _ in 0..10_000 {
            assert!((0.0..1.0).contains(&rng.next_f64()));
        }
    }

    #[test]
    fn enumerate_policies_counts() {
        assert_eq!(enumerate_policies(2, 1).len(), 2);
        assert_eq!(enumerate_policies(2, 3).len(), 8);
        assert_eq!(enumerate_policies(3, 2).len(), 9);
        assert!(enumerate_policies(0, 4).is_empty());
        assert!(enumerate_policies(2, 0).is_empty());
    }

    #[test]
    fn agent_steps_emit_finite_emotion_telemetry() {
        // Start adjacent to the goal; observations consistent with goal-seeking commitment.
        let model = line_world(6, 5, 0.15, 4).unwrap();
        let config = EmotionAgentConfig {
            horizon: 2,
            eta: 0.5,
            coupling: CouplingConfig::default(),
        };
        let mut agent = EmotionAgent::new(&model, 1.0, &config).unwrap();
        for obs in [4usize, 5, 5, 5] {
            let report = agent.step(obs).unwrap();
            assert!(report.action < model.n_actions());
            assert!(report.valence.is_finite());
            assert!(report.charge.is_finite());
            assert!(report.expected_precision > 0.0);
            assert!(report.inferred_precision > 0.0);
            assert!(report.emotion.innovation_z.is_none_or(|z| z.is_finite()));
            assert!(report.emotion.log_likelihood.is_finite());
        }
    }
}
