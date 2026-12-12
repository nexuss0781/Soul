//! Active-Inference Motive–Emotion Engine (`AIMEE`).
//!
//! Formally verified, zero-dependency, $\mathcal{O}(n)$ discrete-state active-inference
//! substrate following `paper.md` and `ENGINEERING.md`.
//!
//! # Scope
//!
//! - [`model`] (**C1 `GenerativeModel`**): Sparse categorical world model comprising
//!   observation likelihood $A = p(o \mid s)$, action-conditioned transitions
//!   $B_u = p(s' \mid s, u)$, phenotypic observation preferences $C_o = \ln p^*(o)$,
//!   initial hidden-state prior $D_s = p(s_0)$, and policy habit prior
//!   $E_\pi = \ln p(\pi)$, together with sparse Dirichlet concentration priors,
//!   factored multi-modality state-space composition, and deterministic binary
//!   checkpointing.
//! - [`perceive`] (**C2 `Perception`**): online variational filtering — the exact
//!   causal state posterior $q_t(s_t) = p(s_t \mid o_{\le t}, a_{<t})$ by Equation (1)
//!   (Theorem 2) in $\mathcal{O}(N_S d_B)$ per step, as one-shot functions
//!   ([`perceive::filter`], [`perceive::filter_initial`]) and the stateful runtime
//!   object [`OnlineFilter`] with underflow-proof log-space evidence accumulation.
//! - [`predict`] (**C3 `Prediction`**): policy roll-out — the predictive state marginals
//!   $q_\tau(s_\tau \mid \pi) = \sum_{s_{\tau-1}} p(s_\tau \mid s_{\tau-1}, a_\tau)\,
//!   q_{\tau-1}(s_{\tau-1} \mid \pi)$ (Equation (2)) and predicted observations
//!   $q_\tau(o \mid \pi) = \sum_s A_{os} q_\tau(s \mid \pi)$ (Theorem 3) in
//!   $\mathcal{O}(H N_S d)$: the literal interface [`predict::rollout`], full reports
//!   ([`PolicyRollout`]), $\mathcal{O}(N_S)$-space streaming ([`predict::rollout_fold`],
//!   [`RolloutIter`]), the beam-search hook [`RolloutCursor`], shared-prefix /
//!   multi-threaded candidate-set roll-out ([`predict::rollout_batch`]), and certified
//!   total-variation-bounded support pruning.
//! - [`efe`] (**C4 `ExpectedFreeEnergy`**): the expected free energy
//!   $G(\pi) = \sum_\tau \big[\mathrm{KL}(q_\tau(o \mid \pi) \,\|\, p^*(o)) +
//!   \mathbb{E}_{q_\tau(s \mid \pi)} H[p(o \mid s)]\big]$ (Equation (3)) with its full
//!   Theorem 4 decomposition (risk, ambiguity, pragmatic, epistemic) in
//!   $\mathcal{O}(H N_S d)$: the literal interface [`efe::evaluate`] → [`EfeParts`],
//!   streaming per-policy reports ([`efe::evaluate_policy`] → [`PolicyEfe`]), a
//!   runtime identity audit, certified objective-error bounds under pruned roll-outs, the
//!   beam-search hook ([`EfeEvaluator::extend`] + [`EfeAccumulator`]), and shared-prefix /
//!   multi-threaded candidate-set evaluation ([`efe::evaluate_policies`] → [`EfeBatch`]).
//! - [`select`](mod@select) (**C5 `PolicySelection`**): the precision-weighted (Gibbs) policy posterior
//!   $q(\pi) = \mathrm{softmax}(E - \gamma\,G(\pi))$ (`paper.md` §7, Eq. (5),
//!   **Theorem 5**) over the candidate set $\Pi$ and its first-action marginal
//!   $p(a) = \sum_{\pi_1=a} q(\pi)$ (`paper.md` §11, steps 5–6) in $\mathcal{O}(|\Pi|)$:
//!   the literal entry [`select::select`] → `(PolicyPosterior, SparseVec)`, the reusable
//!   [`select::PolicySelector`] (Theorem-5 audit flags, per-precision dual posteriors for
//!   C6 action conditioning), and the `ENGINEERING.md` §3 literal [`select::select_catalog`].
//!
//! - [`affect`] (**C6 `EmotionEngine`**): valence as the expected precision of the action model
//!   (`paper.md` §8). Holds the dual-precision affective state `\bar\gamma` (expected) and
//!   `\hat\gamma` (inferred), computes the affective charge
//!   `\mathrm{AC} = \mathbb{E}_{\hat\gamma}[G] - \mathbb{E}_{\bar\gamma}[G]` (**Theorem 6**, the
//!   Sign Lemma) and updates `\bar\gamma_{t+1} = \bar\gamma_t\,\exp(-\eta\,\mathrm{AC}_t)`
//!   (**Theorem 7**, valence modulates action commitment). Developed in isolation per the brief.
//! - [`emotion_coupling`] (**C6 cross-connect**): wires the discrete [`affect`] to the shipped,
//!   verified continuous-state `emotion_engine` crate — valence is fed top-down as forcing and
//!   measurement into the continuous Kalman-filtered SDE, and the continuous *felt precision* is
//!   read back bottom-up as the inferred precision `\hat\gamma`. A genuine two-way bridge.
//! - [`engine`] (**C9 `Engine`**, Algorithm 1): the production closed loop — perceive →
//!   bounded candidates/predict/EFE → emotion → select/act → learn. [`Engine`] borrows
//!   a mutable model through C7, runs C2–C8 through their public APIs in theorem order,
//!   and returns [`EngineStep`] telemetry (action, belief, precision, policy scores,
//!   posterior, evidence, learning audits). [`EngineConfig`] defaults to seeded sampling,
//!   exact EFE, and learning centred on the shipped factors. The legacy [`EmotionAgent`]
//!   remains the small exhaustive C6 demonstration.
//! - [`candidates`](mod@candidates) (**C8 `CandidateGenerator`**): bounded beam search over
//!   policies
//!   (`ENGINEERING.md` §3 C8, `paper.md` §10 **Theorem 9**, §11 step 2): retains the top-$K$
//!   prefixes by partial expected free energy at every depth so $|\Pi| \le K$, in
//!   $\mathcal{O}(K N_U H N_S d)$ via the C3/C4 beam hooks — the literal
//!   [`candidates::candidates`], the reusable [`CandidateGenerator`] returning a
//!   [`CandidateSet`] (policies, bit-exact C4 evaluations, C5 habit logits) with the Beam
//!   Optimality Certificate ([`OptimalityCertificate`]: proof of global optimality or a
//!   valid suboptimality bound), C5-consistent Gibbs scoring, first-action quota, exact
//!   merging, budgeted branch-and-bound refinement, warm start and parallel expansion.
//! - [`learn`] (**C7 `Learner`**): Dirichlet-conjugate parameter learning of the likelihood $A$
//!   and transition $B$ (`paper.md` §9, Eq. (8), **Theorem 8**, §G) in
//!   $\mathcal{O}(N_S d)$ per event (Theorem 9): the literal interface
//!   [`learn::Learner::update_likelihood`] / [`learn::Learner::update_transition`] absorb
//!   $(q_t, o_t)$ and $(q_{t-1}, u, q_t)$ into sparse Dirichlet concentrations on the model's
//!   bounded-degree support and refresh the learned categoricals into the model the other
//!   components read, with the per-event monotone-ascent audit ([`learn::LearningOutcome`]),
//!   prequential stream scoring, flat / centred priors, immediate vs. deferred commit
//!   ([`learn::Learner::flush`]), and the exact §G complete-data log-likelihood audit
//!   ([`learn::Learner::complete_data_log_likelihood`], $-8.047189562170502 \to
//!   -5.493061443336756$).
//! - [`facade`] (**Facade `Aimee`**, Algorithm 1): the single integration interface —
//!   the [`Aimee`] closed-loop agent over [`Engine`], its [`AimeeConfig`], the unified
//!   [`AimeeError`] / [`AimeeResult`] error algebra, and stateless one-call wrappers
//!   ([`facade::perceive`], [`facade::predict`], [`facade::evaluate`], [`facade::select`],
//!   [`facade::candidates`], …) for each component's literal interface. The crate root
//!   re-exports every component item flat (including the literal free functions
//!   [`filter`], [`rollout`], [`evaluate`], [`select`](fn@select), the world presets
//!   [`line_world`], …), [`prelude`] curates the common imports for glob use, and
//!   `continuous` re-exports the shipped continuous-state `emotion_engine` substrate
//!   (`Engine`, `ModelParams`, `Record`, calibration, …) under one namespace.
//!   See `Documentation/` for the AGI integration guides.
//!
//! # Quick Start
//!
//! ```rust
//! use active_inference::model::{line_world, GenerativeModel, Policy};
//!
//! // Build a 100-state sparse 1D world model (nnz(A) = 298, nnz(B) = 200).
//! let model = line_world(100, 99, 0.15, 0).unwrap();
//! assert_eq!(model.n_states(), 100);
//! assert_eq!(model.footprint().nnz_a, 298);
//! assert_eq!(model.footprint().nnz_b, 200);
//!
//! // Push initial prior D through policy pi = (right, right) and predict observations.
//! let pi = Policy::new_checked(vec![1, 1], model.n_actions()).unwrap();
//! let predicted_states = model.factor_b().rollout(model.initial_ref(), &pi).unwrap();
//! let q_obs = model.predict_observation(&predicted_states[1]).unwrap();
//! assert!(model.factor_c().risk(&q_obs).unwrap() >= 0.0);
//! ```
//!
//! C9 closed control loop (Algorithm 1, Theorems 2–9):
//!
//! ```rust
//! use active_inference::{ActionRule, Engine, EngineConfig};
//! use active_inference::model::line_world;
//!
//! let mut model = line_world(6, 5, 0.1, 0)?;
//! let config = EngineConfig {
//!     horizon: 6,
//!     beam: 64,
//!     action_rule: ActionRule::Argmax, // default is reproducible sampling
//!     ..EngineConfig::default()
//! };
//! let mut engine = Engine::new(&mut model, config)?;
//! let mut state = 0usize;
//! for _ in 0..12 {
//!     let decision = engine.step(state)?; // noiseless observations for this example
//!     state = if decision.action == 0 {
//!         state.saturating_sub(1)
//!     } else {
//!         (state + 1).min(5)
//!     };
//! }
//! assert_eq!(state, 5);
//! assert!(engine.step(state)?.belief.prob(5) > 0.5);
//! // Learned A/B and affect persist across episodes; belief/evidence/history reset.
//! engine.reset();
//! assert_eq!(engine.steps(), 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! C2 perception — filter an observation sequence online (Equation (1), Theorem 2):
//!
//! ```rust
//! use active_inference::model::{line_world, GenerativeModel};
//! use active_inference::perceive::OnlineFilter;
//!
//! let model = line_world(10, 9, 0.0, 0).unwrap(); // deterministic line world
//! let mut filter = OnlineFilter::new(&model);
//!
//! filter.start(0)?;   // t = 0 base case: q_0(s) ∝ p(o_0 | s) D(s)
//! filter.step(1, 1)?; // predict through B_right, condition on o_1 = 1
//! filter.step(1, 2)?; // …and again
//!
//! assert_eq!(filter.belief().argmax(), (2, 1.0)); // causal posterior q_2
//! assert!(filter.negative_log_evidence() >= 0.0); // −ln p(o_0, o_1, o_2) ≥ 0
//! # Ok::<(), active_inference::perceive::PerceptionError>(())
//! ```
//!
//! C3 prediction — roll a candidate policy forward from the current belief
//! (Equation (2), Theorem 3):
//!
//! ```rust
//! use active_inference::model::{line_world, GenerativeModel, Policy};
//! use active_inference::predict::{rollout, rollout_with, RolloutOptions};
//!
//! let model = line_world(10, 9, 0.1, 0).unwrap();
//! let pi = Policy::new_checked(vec![1, 1, 1], model.n_actions())?;
//!
//! // Literal C3 interface: q_1..q_H.
//! let marginals = rollout(&model, model.initial_ref(), &pi)?;
//! assert_eq!(marginals[2].argmax(), (3, 1.0));
//!
//! // Full report with predicted observations q_tau(o | pi) for C4.
//! let report = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::exact())?;
//! assert!((report.observation(3).unwrap().prob(3) - 0.9).abs() < 1e-12);
//! assert!(report.is_exact());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! C4 expected free energy — score a candidate set and pick the minimiser
//! (Equation (3), Theorem 4):
//!
//! ```rust
//! use active_inference::efe::{evaluate, evaluate_policies, EfeOptions};
//! use active_inference::model::{line_world, GenerativeModel, Policy};
//! use active_inference::predict::rollout;
//!
//! let model = line_world(10, 2, 0.1, 0).unwrap(); // goal reachable within H = 2
//! let q0 = model.initial_ref();
//!
//! // Literal C4 interface over C3 marginals: G = risk + ambiguity = -pragmatic - epistemic.
//! let parts = evaluate(&model, &rollout(&model, q0, &Policy::new(vec![1, 1])?)?)?;
//! assert!((parts.total - (parts.risk + parts.ambiguity)).abs() < 1e-12);
//! assert!(parts.identity_residual() < 1e-9 && parts.total >= 0.0);
//!
//! // Candidate set with shared-prefix memoisation; G vector for C5/C6.
//! let pis = vec![Policy::new(vec![0, 0])?, Policy::new(vec![1, 1])?];
//! let batch = evaluate_policies(&model, q0, &pis, &EfeOptions::exact())?;
//! assert_eq!(batch.argmin().unwrap().0, 1);
//! assert_eq!(batch.g_values().len(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! C5 policy selection — precision-weighted posterior over policies and the action marginal
//! (Equation (5), Theorem 5):
//!
//! ```rust
//! use active_inference::model::{line_world, GenerativeModel, Policy};
//! use active_inference::select::{select, PolicySelector};
//!
//! let model = line_world(10, 2, 0.1, 0).unwrap();
//! let candidates = vec![Policy::new(vec![0, 0])?, Policy::new(vec![1, 1])?];
//!
//! // Literal C5 entry: q(pi) = softmax(E - gamma * G(pi)) + p(a) = sum_{pi_1 = a} q(pi).
//! let g = vec![1.0_f64, 0.2_f64]; // the "right" policy has strictly lower EFE
//! let habit = vec![0.0_f64, 0.0_f64]; // uniform habit logits
//! let (posterior, action_marginal) = select(&model, &candidates, &[50.0], &g, &habit)?;
//! assert!(posterior.mass.prob(1) > 0.99); // gamma = 50 concentrates on argmin G
//! assert!(posterior.satisfies_theorem_5());
//! assert_eq!(action_marginal.argmax(), (1, posterior.mass.prob(1)));
//!
//! // Reusable selector: dual precisions in one call, plus Theorem-5 audit report.
//! let selector = PolicySelector::new(&model, candidates)?;
//! let both = selector.posteriors(&[50.0, 1e-6], &g, &habit)?;
//! let habit_prior = active_inference::model::SparseVec::from_logits(&habit)?;
//! assert!(both[1].recovers_habit(&habit_prior)? < 1e-5); // gamma -> 0 recovers the habit prior
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! C7 learning — Dirichlet-conjugate updates of A and B from belief-weighted events
//! (Equation (8), Theorem 8):
//!
//! ```rust
//! use active_inference::learn::{CommitMode, Learner, LearningConfig};
//! use active_inference::model::{line_world, SparseVec};
//!
//! let mut model = line_world(5, 4, 0.1, 0).unwrap();
//!
//! // Deferred commit: accumulate an episode of events, then write the batch MAP once.
//! let mut learner = Learner::with_config(
//!     &mut model,
//!     LearningConfig { commit: CommitMode::Deferred, ..LearningConfig::default() },
//! )?;
//!
//! // Algorithm 1 step 8: (q_{t-1}, u, q_t) then (q_t, o) in one call.
//! let (t, l) = learner.observe(
//!     &SparseVec::point_mass(5, 0)?, 1, 1, &SparseVec::point_mass(5, 1)?,
//! )?;
//! assert!(t.log_ascent_delta >= 0.0 && l.log_ascent_delta >= 0.0); // Theorem 8
//!
//! learner.flush()?; // every row of A and B_u refreshed from the concentrations
//! let ll = learner.complete_data_log_likelihood()?; // the §G batch quantity
//! assert!(ll.is_finite() && learner.stats().cumulative_log_ascent >= 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod affect;
pub mod candidates;
pub mod efe;
pub mod emotion_coupling;
pub mod engine;
pub mod evidence;
pub mod facade;
pub mod learn;
pub mod model;
pub mod perceive;
pub mod predict;
pub mod prelude;
pub mod select;
pub mod work;

pub use emotion_engine as continuous;

pub use affect::{
    Affect, AffectError, AffectResult, ExpectedPrecision, ValenceDirection, charge_bound,
};
pub use candidates::{
    BeamConfig, BeamStats, CandidateError, CandidateGenerator, CandidateResult, CandidateSet,
    OptimalityCertificate, ScoreMode, candidates, generate_candidates, shift_policies,
};
pub use efe::{
    EfeAccumulator, EfeBatch, EfeBatchStats, EfeError, EfeEvaluator, EfeOptions, EfeParts,
    EfeResult, EfeStep, PolicyEfe, entropy_continuity_bound, evaluate, evaluate_marginal,
    evaluate_policies, evaluate_policies_parallel, evaluate_policy, evaluate_rollout,
};
pub use emotion_coupling::{
    CouplingConfig, CouplingError, CouplingOutcome, CouplingResult, EmotionCoupling,
    default_affective_params,
};
pub use engine::{
    ActionRule, AgentError, AgentResult, DEFAULT_ACTION_SEED, EmotionAgent, EmotionAgentConfig,
    Engine, EngineConfig, EngineError, EngineResult, EngineSnapshot, EngineStep, StepLearning,
    StepReport, enumerate_policies,
};
pub use evidence::{EvidenceCommit, EvidenceMatrix, LearningEvidence, PriorKind};
pub use facade::{
    Aimee, AimeeConfig, AimeeError, AimeeResult, affective_charge, checkpoint_model,
    checkpoint_model_to, perceive_initial, predict_full, restore_model, restore_model_from,
};
pub use learn::{
    CommitMode, Learner, LearningConfig, LearningError, LearningOutcome, LearningResult,
    LearningStats, PriorSpec,
};
pub use model::{
    Action, DEFAULT_SIMPLEX_TOLERANCE, FactoredSpace, GenerativeModel, GenerativeModelBuilder,
    HabitFactor, IDEMPOTENT_SIMPLEX_BAND, InitialStateFactor, LikelihoodFactor, ModelError,
    ModelFootprint, ModelResult, MutableGenerativeModel, Observation, Policy, PreferenceFactor,
    Prob, STRICT_SIMPLEX_TOLERANCE, SparseDirichlet, SparseGenerativeModel, SparseMat, SparseVec,
    State, TransitionFactor, VfeReport, crc32_ieee, digamma, epistemic_foraging_world,
    ergodic_chain_world, grid_2d_world, kronecker_sparse_mats, line_world, log_softmax, logsumexp,
    normalize_weights_in_place, passive_text_model, shannon_entropy_masses, softmax,
    validate_and_normalize_simplex, validate_finite_slice,
};
pub use perceive::{
    FilterStep, OnlineFilter, PerceptionError, PerceptionResult, filter, filter_initial,
    filter_initial_step, filter_step, predict_step,
};
pub use predict::{
    BatchStats, PolicyRollout, PredictionError, PredictionResult, RolloutBatch, RolloutCursor,
    RolloutIter, RolloutOptions, predict_observation, predict_observations, prune_support, rollout,
    rollout_batch, rollout_batch_parallel, rollout_fold, rollout_iter, rollout_with,
};
pub use select::{
    PolicyPosterior, PolicySelector, SelectionError, SelectionOptions, SelectionReport,
    SelectionResult, habit_threshold, select, select_catalog,
};
pub use work::{CycleWork, child_step_bound, footprint_of, theorem9_bound};
