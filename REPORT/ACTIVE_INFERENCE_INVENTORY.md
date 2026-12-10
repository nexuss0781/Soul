# Inventory 2 of 3 — Active Inference (AIMEE)

Read-only study of the `active_inference` crate and its host `soul-model`.
Every claim cites `path` + symbol. Where documentation and code disagree, code wins and the
discrepancy is flagged. "not found" means not in the tree, not that it cannot exist.

---

## 1. Executive summary

- **What it is.** `active_inference` ("AIMEE") is a zero-external-dependency, discrete-state
  active-inference substrate: a sparse POMDP world model `A,B,C,D,E`
  (`active_inference/src/model.rs`, `SparseGenerativeModel`), an exact causal filter
  (`perceive.rs`), policy roll-out and expected free energy (`predict.rs`, `efe.rs`),
  precision-weighted policy selection (`select.rs`), a scalar affect loop cross-connected to the
  shipped continuous `emotion-engine` crate (`affect.rs`, `emotion_coupling.rs`), Dirichlet
  conjugate learning of `A`/`B` (`learn.rs`), beam candidate generation (`candidates.rs`), and the
  closed loop `Engine` (`engine.rs`, Algorithm 1). `active_inference/tests/verify.rs` calls its own
  gates "numerical evidence, not formal proofs".
- **Core loop in one paragraph.** `Engine::step(o_t)` filters `q_{t-1}` through the previously
  executed action and conditions on `o_t` (`filter_step` / `filter_initial_step`); beam-searches
  `K` candidate policies and evaluates their exact EFE `G(π)` plus `EfeParts`
  (`CandidateGenerator::generate`); passes `G` and the habit logits through the affect loop, which
  computes the charge `AC`, commits `γ̄ ← γ̄·exp(−η·AC)`, then drives and reads back the continuous
  engine to obtain `γ̂` (`EmotionCoupling::step`); forms `q(π) = softmax(E − γ̄·G)` and its
  first-action marginal, then samples (default) or argmaxes an action (`PolicySelector` +
  `ActionRule`); absorbs `(q_{t-1},a,o_t,q_t)` into Dirichlet concentrations and (Immediate mode)
  rewrites the touched `A`/`B` rows (`Learner::observe`); counts structural visits against the
  Theorem-9 closed form (`CycleWork`); and finally commits belief, previous action, cumulative log
  evidence and the step counter, returning `EngineStep`.
- **Core state.** Belief `q_t` (`SparseVec` over `N_S`), previous action, cumulative `log_evidence`,
  `steps`, the affect pair `(γ̄, γ̂)` plus the continuous `(t,u,m,P,ℓ)`, a `u64` SplitMix64 state,
  and — behind a `&mut` borrow — the five model factors and the Dirichlet concentrations
  `α^(A)`, `α^(B)_u`.
- **Main entry points.** `facade::Aimee` (`new`, `with_belief`, `step`, `act`, `reset`,
  `learn_likelihood`, `learn_transition`, `learn`, `flush`, `model_mut`, `learner_mut`,
  `into_model`, `checkpoint`), `engine::Engine`, and the stateless facade wrappers
  (`perceive`, `perceive_initial`, `predict`, `predict_full`, `predict_observation`, `evaluate`,
  `evaluate_policy`, `evaluate_policies`, `select`, `candidates`, `generate_candidates`,
  `affective_charge`, `charge_bound`, `checkpoint_model`, `restore_model`).
- **What persists.** `AIWM` v1 (`model/codec.rs`) holds **only** the five factors. `ALPH1`
  (`src/memory/evidence.rs`, over `active_inference::evidence::LearningEvidence`) holds the
  Dirichlet concentrations plus learning rate / prior kind / commit mode. `EMST`
  (`src/memory/emotion.rs`) holds the affect loop only. Belief, previous action, log evidence, step
  counter and RNG live in `EngineSnapshot`, which has **no** on-wire format — a host must encode it
  itself (and `soul-model` deliberately does not; it resets them per trial).

**Top 5 integration risks**

1. **The learner owns `&mut M` for its whole life** (`learn.rs`,
   `Learner<'a, M> { model: &'a mut M }`). `Engine` holds that learner, so while an engine exists
   nobody else may borrow the model, and `Engine`/`Aimee` cannot be stored next to the model they
   borrow (self-referential type). A unified wrapper must own the model and lend it per call.
2. **No passive / no-action path exists.** Nothing accepts observations without selecting an
   action; no preset has `N_U = 1`; no test runs `Engine` with one action. See §5 and §9.
3. **`restore_snapshot` compares `SparseVec::len()` (support size) instead of `dimension()`**
   (`engine.rs::Engine::restore_snapshot`; `model/sparse_vec.rs::SparseVec::len` → `nnz`). Valid
   snapshots can be rejected, invalid ones accepted. There is also **no test** of
   `snapshot`/`restore_snapshot` anywhere in `active_inference/tests`.
4. **Learning visibility depends on commit mode.** Under `CommitMode::Deferred` the model the
   planner reads is stale until `flush()`; nothing enforces a flush (`Engine::into_model` documents
   "must flush first" with no check).
5. **Reward has no native entry.** `C` is a fixed logit vector; the only write path is
   `MutableGenerativeModel::set_preference_logits` reached via `Aimee::model_mut()`, and no code
   coordinates a reward signal into it. Every shipped lesson *hardcodes* the preference
   (`PreferenceFactor::goal_seeking(...,10.0,-10.0)` in `model/presets.rs`; `6.0,-6.0` in
   `src/lib.rs::reward_world`).

---

## 2. Component inventory

| Component | Responsibility | Key types & functions (exact signatures) | File | Depends on | Used by |
|---|---|---|---|---|---|
| Facade `Aimee` | Single integration surface over C9 + stateless wrappers + unified error | `Aimee::new(model: &'m mut M, config: AimeeConfig) -> AimeeResult<Self>`; `with_belief(model, belief: SparseVec, config)`; `step(&mut self, observation: Observation) -> AimeeResult<EngineStep>`; `act(&mut self, observation) -> AimeeResult<Action>`; `reset(&mut self)`; `set_belief(&mut self, SparseVec) -> AimeeResult<()>`; `learn_likelihood(&mut self, &SparseVec, Observation) -> AimeeResult<LearningOutcome>`; `learn_transition(&mut self, &SparseVec, Action, &SparseVec)`; `learn(&mut self, &SparseVec, Action, Observation, &SparseVec) -> AimeeResult<(LearningOutcome, LearningOutcome)>`; `flush(&mut self) -> AimeeResult<usize>`; `model_mut(&mut self) -> &mut M`; `learner_mut(&mut self) -> &mut Learner<'m, M>`; `into_model(self) -> &'m mut M`; `into_engine(self) -> Engine<'m, M>`; `checkpoint(&self) -> Vec<u8>` (only `Aimee<'m, SparseGenerativeModel>`) | `facade.rs` | `engine`, `learn`, `model`, `predict`, `efe`, `select`, `candidates`, `affect`, `emotion_coupling`, `work` | hosts, `tests/facade.rs` |
| Facade config/errors | Config wrapper; unified error algebra | `AimeeConfig { inner: EngineConfig }` + builders (`horizon`, `beam`, `eta`, `initial_precision`, `action_rule`, `efe`, `first_action_quota`, `coupling`, `learning`), `validate(&self) -> AimeeResult<()>`; `enum AimeeError { Model, Perception, Prediction, Efe, Selection, Affect, Coupling, Learning, Candidate, Engine, Agent, Emotion }` with a `From` per component error | `facade.rs` | all components | `prelude`, hosts |
| Facade stateless wrappers | One call per component with the unified error | `perceive(model,&q_prev,action,obs)`; `perceive_initial(model,&q_prior,obs)`; `predict(model,&q0,&Policy)`; `predict_full(model,&q0,&Policy,&RolloutOptions) -> AimeeResult<PolicyRollout>`; `predict_observation(model,&SparseVec)`; `evaluate(model,&[SparseVec]) -> AimeeResult<EfeParts>`; `evaluate_policy`; `evaluate_policies`; `select(model,&[Policy],&[Prob],&[Prob],&[Prob]) -> AimeeResult<(PolicyPosterior, SparseVec)>`; `candidates(model,&q0,horizon,beam) -> AimeeResult<Vec<Policy>>`; `generate_candidates(model,&q0,BeamConfig) -> AimeeResult<CandidateSet>`; `affective_charge(g,habit,γ̂,γ̄)`; `charge_bound(g,γ̂,γ̄)`; `checkpoint_model(&SparseGenerativeModel)->Vec<u8>`; `restore_model(&[u8])->AimeeResult<SparseGenerativeModel>`; `checkpoint_model_to`; `restore_model_from` | `facade.rs` | C1–C8 | `tests/facade.rs` |
| Engine (C9) | Algorithm-1 orchestrator; owns belief/episode state, learner, affect | `Engine::new(model: &'m mut M, config: EngineConfig) -> EngineResult<Self>`; `with_belief(model, belief, config)`; `step(&mut self, observation: Observation) -> EngineResult<EngineStep>`; `reset(&mut self)`; `snapshot(&self) -> EngineSnapshot`; `restore_snapshot(&mut self, &EngineSnapshot) -> EngineResult<()>`; `set_belief(&mut self, SparseVec)`; `belief(&self) -> &SparseVec`; `steps(&self) -> u64`; `previous_action(&self) -> Option<Action>`; `log_evidence(&self) -> Prob`; `negative_log_evidence(&self) -> Prob`; `expected_precision()`, `inferred_precision()`, `valence()`; `config(&self) -> &EngineConfig`; `model(&self) -> &M`; `learner(&self) -> &Learner<'m, M>`; `learner_mut(&mut self) -> &mut Learner<'m, M>`; `coupling(&self) -> &EmotionCoupling`; `coupling_mut(&mut self) -> &mut EmotionCoupling`; `stats(&self) -> &LearningStats`; `flush(&mut self) -> EngineResult<usize>`; `complete_data_log_likelihood(&self) -> EngineResult<Prob>`; `into_model(self) -> &'m mut M` | `engine.rs` | `learn` (owns `Learner`), `perceive`, `candidates`, `efe`, `select`, `emotion_coupling`, `work`, `model` | `facade`, `soul-model` |
| `EngineConfig` / `ActionRule` | Fixed design budgets; ACT rule | `EngineConfig { horizon: usize, beam: usize, eta: Prob, initial_precision: Prob, coupling: CouplingConfig, learning: LearningConfig, action_rule: ActionRule, efe: EfeOptions, first_action_quota: usize }`; defaults `horizon=3, beam=8, eta=0.5, initial_precision=1.0, learning.prior=PriorSpec::Centered{scale:100.0}, action_rule=Sample{seed=DEFAULT_ACTION_SEED}, efe=EfeOptions::exact(), first_action_quota=0`; `validate(&self) -> EngineResult<()>`; `enum ActionRule { Sample { seed: u64 }, Argmax }`; `const DEFAULT_ACTION_SEED: u64 = 0x4149_4d45_454c_4f4f` | `engine.rs` | `candidates::BeamConfig`, `affect`, `emotion_coupling`, `learn` | hosts, `soul-model::lesson_engine_config` |
| Telemetry types | Step results | `EngineStep { step: u64, action, belief: SparseVec, policies: Vec<Policy>, g: Vec<Prob>, parts: Vec<EfeParts>, posterior: Vec<Prob>, action_marginal: Vec<Prob>, expected_precision, inferred_precision, valence, charge, learning: StepLearning, work: CycleWork, log_evidence, negative_log_evidence }`; `StepLearning { likelihood: LearningOutcome, transition: Option<LearningOutcome> }`; `EngineSnapshot { belief, prev_action: Option<u32>, log_evidence, steps: u64, continuous: emotion_engine::EngineState, expected_precision, inferred_precision, rng: u64 }` | `engine.rs` | `learn`, `efe`, `work`, `emotion_engine` | hosts, `soul-model` |
| `EmotionAgent` (legacy C6 harness) | Exhaustive-candidate loop; always argmax; no learning | `EmotionAgent::new(model: &'m M, initial_precision: Prob, &EmotionAgentConfig) -> AgentResult<Self>`; `with_candidates(model, Vec<Policy>, initial_precision, &EmotionAgentConfig)`; `step(&mut self, Observation) -> AgentResult<StepReport>`; `StepReport { action, expected_precision, valence, charge, inferred_precision, g, posterior, action_marginal, emotion: CouplingOutcome }`; `enumerate_policies(n_actions, horizon) -> Vec<Policy>` | `engine.rs` | `perceive`, `efe`, `select`, `emotion_coupling` | C6 tests only |
| Perception (C2) | Exact causal filter | `filter_step<M>(model: &M, q_prev: &SparseVec, action: Action, obs: Observation) -> PerceptionResult<FilterStep>`; `filter_initial_step<M>(model, q_prior, obs) -> PerceptionResult<FilterStep>`; `filter`, `filter_initial` (posterior only); `predict_step<M>(model, q_prev, action) -> PerceptionResult<SparseVec>`; `OnlineFilter<'a, M>` `{new, with_belief, start, step, belief, observations, log_evidence, evidence, negative_log_evidence, last_step, set_belief, reset}`; `FilterStep { predicted: SparseVec, posterior: SparseVec, log_evidence: Prob }` | `perceive.rs` | `model` (read-only) | `engine`, `facade`, tests |
| Prediction (C3) | Policy roll-out, certified pruning | `rollout<M>(model, q0, policy) -> PredictionResult<Vec<SparseVec>>`; `rollout_with<M>(model, q0, policy, &RolloutOptions) -> PredictionResult<PolicyRollout>`; `predict_observation<M>(model, &SparseVec)`; `predict_observations<M>`; `rollout_fold`, `rollout_iter`, `RolloutCursor::{new, advance, branch, children, to_policy}`, `rollout_batch`, `rollout_batch_parallel`, `prune_support(q, threshold) -> PredictionResult<(SparseVec, Prob)>`; `PolicyRollout { policy, states, observations: Option<Vec<SparseVec>>, tv_bounds }`; `RolloutOptions::exact()` | `predict.rs` | `model` | `efe`, `candidates`, `facade` |
| Expected free energy (C4) | `G(π)` + 4-term decomposition | `evaluate<M>(model, marginals: &[SparseVec]) -> EfeResult<EfeParts>`; `evaluate_policy<M>(model, q0, policy, &EfeOptions) -> EfeResult<PolicyEfe>`; `evaluate_policies`, `evaluate_policies_parallel`, `evaluate_rollout`; `EfeEvaluator::{new, step, evaluate_policy, evaluate_policies, root_cursor, extend}`; `EfeParts { risk, ambiguity, pragmatic, epistemic, total }` with `total = risk + ambiguity = −pragmatic − epistemic`; `EfeOptions::exact()` (λ=1, w_r=w_a=1, no audit, ε=0); `EfeBatch { evaluations, stats }::{g_values, parts, argmin, ranking}` | `efe.rs` | `predict`, `model` | `candidates`; `g` feeds C5/C6; `facade` |
| Candidates (C8) | Bounded beam search over policies | `CandidateGenerator::new(model: &'m M, config: BeamConfig) -> CandidateResult<Self>`; `generate(&mut self, q0: &SparseVec) -> CandidateResult<CandidateSet>`; `generate_seeded`; `generate_parallel`; `candidates(model, q0, horizon, beam) -> CandidateResult<Vec<Policy>>`; `generate_candidates(model, q0, BeamConfig)`; `shift_policies(previous: &[Policy], n_actions) -> CandidateResult<Vec<Policy>>`; `CandidateSet { policies, evaluations: EfeBatch, habit_logits: Vec<Prob>, scores, certificate: OptimalityCertificate, stats: BeamStats }`; `BeamConfig::new(horizon, beam)` + `with_efe_options/with_score_mode/with_first_action_quota/with_merge_equivalent/with_refine_budget/with_threads` | `candidates.rs` | `efe`, `predict`, `model` | `engine` |
| Selection (C5) | Gibbs policy posterior + action marginal | `select<M>(model, candidates: &[Policy], gammas: &[Prob], g: &[Prob], habit_logits: &[Prob]) -> SelectionResult<(PolicyPosterior, SparseVec)>`; `select_catalog`; `PolicySelector::new(model, Vec<Policy>)`, `posterior(gamma, g, habit_logits)`, `select(gamma, g, habit_logits)`, `posteriors(&[Prob], …)`, `action_marginal(&PolicyPosterior)`, `argmax_action(&PolicyPosterior) -> SelectionResult<(Action, Prob)>`, `sample_action(&PolicyPosterior, u01: Prob) -> SelectionResult<Action>`, `sample_policy`, `report`, `limit_gamma_infinity`, `limit_gamma_zero`; `habit_threshold(g, habit_logits) -> SelectionResult<Prob>`; `PolicyPosterior { gamma, candidates, g, habit, logits, mass: SparseVec, expected_g, entropy }` | `select.rs` | `model` | `engine`, `EmotionAgent`, `facade` |
| Affect (C6 discrete) | Valence = ln γ̄; charge = sign lemma | `Affect::{new, with_precisions, expected_precision, inferred_precision, valence, charge(&[Prob],&[Prob]) -> AffectResult<Prob>, commit(eta, ac), update(eta, g, habit), set_inferred, satisfies_sign_lemma, satisfies_strict_sign_lemma, charge_bound, valence_update_direction}`; `ExpectedPrecision::new(gamma)`; free `charge_bound(g, γ̂, γ̄)` | `affect.rs` | `model` (math, errors) | `emotion_coupling`, `engine` |
| Emotion cross-connect | Two-way bridge to the continuous engine | `EmotionCoupling::{new(affect, ModelParams, CouplingConfig), with_default_dynamics, step(eta, g, habit) -> CouplingResult<CouplingOutcome>, snapshot() -> (EngineState, f64, f64), restore(params, state, γ̄, γ̂), set_expected_precision(f64), continuous_state, continuous_cov, affect, expected_precision, inferred_precision, valence, satisfies_sign_lemma}`; `CouplingConfig { dt: 1.0, valence_gain: 0.5, measurement_noise: 0.2, precision_scale: 1.0, precision_floor: 1e-3, precision_cap: 10.0 }`; `CouplingOutcome { valence, charge, expected_precision, inferred_precision, continuous_state, continuous_cov, innovation_z: Option<f64>, log_likelihood }` | `emotion_coupling.rs` | `affect`, `emotion_engine` (path dep `Emotion`) | `engine`, `facade` |
| Learner (C7) | Dirichlet updates of `A`, `B`; evidence I/O | `Learner::new(model: &'a mut M)`, `with_config(model, LearningConfig)`; `update_likelihood(&mut self, &SparseVec, Observation) -> LearningResult<LearningOutcome>`; `update_transition(&mut self, &SparseVec, Action, &SparseVec)`; `observe(&mut self, &SparseVec, Action, Observation, &SparseVec) -> LearningResult<(LearningOutcome, LearningOutcome)>`; `flush(&mut self) -> LearningResult<usize>`; `export_evidence(&self) -> LearningEvidence`; `restore_evidence(&mut self, &LearningEvidence) -> LearningResult<()>`; `complete_data_log_likelihood(&self) -> LearningResult<Prob>`; `alpha_a(&self) -> &SparseDirichlet`; `alpha_b(&self, Action)`; `model(&self) -> &M`; `model_mut(&mut self) -> &mut M`; `into_model(self) -> &'a mut M`; `stats(&self) -> &LearningStats`; `LearningOutcome { log_ascent_delta, predictive_log_likelihood, novel_target_mass, off_support_mass, modified_rows }`; `LearningStats { likelihood_updates, transition_updates, cumulative_log_ascent, cumulative_predictive_log_likelihood, off_support_events, novel_target_events }`; `LearningConfig { learning_rate, prior: PriorSpec, commit: CommitMode }`; `PriorSpec::{Flat{alpha0}, Centered{scale}}`; `CommitMode::{Immediate, Deferred}` | `learn.rs` | `model` (`&mut`), `evidence` | `engine`, `facade`, `soul-model` |
| Evidence (data) | Dependency-free Dirichlet snapshot | `LearningEvidence { learning_rate, prior: PriorKind, commit: EvidenceCommit, alpha_a: EvidenceMatrix, alpha_b: Vec<EvidenceMatrix> }`; `EvidenceMatrix { n_sources, n_targets, max_degree, rows: Vec<Vec<(usize, f64)>> }`; `LearningEvidence::{total_mass, rows, nnz}`; `EvidenceMatrix::{mass, nnz}` | `evidence.rs` | none | `learn`, `soul-model::memory::evidence` |
| Model factors (C1) | Sparse `A,B,C,D,E` | `LikelihoodFactor::{from_rows(n_s,n_o,max_deg,rows), uniform, bayesian_update(&self,&SparseVec,Observation) -> ModelResult<(SparseVec, Prob)>, predict_observation, expected_ambiguity, expected_information_gain, variational_free_energy, set_state_row(s)_batch}`; `TransitionFactor::{from_action_rows(n_s, deg, Vec<Vec<Vec<(State,Prob)>>>), stationary_identity, rollout, predict_step, prob, set_transition_row(s)_batch, set_action_kernel}`; `PreferenceFactor::{from_logits, uniform, goal_seeking(n_o, goal, high, low), from_distribution, risk, pragmatic_value, set_logits}`; `InitialStateFactor::{point_mass, uniform, from_dense, from_pairs, from_logits, distribution, set_distribution}`; `HabitFactor::{uniform(n_policies, n_actions), with_policy_and_action_logits, from_policy_logits, score_dynamic_policy, prior_for_candidates, reinforce_action_habit, set_policy_logits, set_action_logits}` | `model/factor_a.rs` … `factor_e.rs` | `sparse_mat`, `sparse_vec`, `math`, `error` | `model.rs`, all components |
| Model aggregate | Cross-factor validation; dyn-compatible traits | `trait GenerativeModel` (`likelihood`, `transition(u)`, `try_transition`, `preference_ref`, `preference_logits`, `log_preferences`, `initial_ref`, `habit_ref`, `habit_logits`, `log_habits`, `action_habit_log_probs`, `state_entropies`, `n_states/n_observations/n_actions/n_policies`); `trait MutableGenerativeModel` (`set_likelihood_row(s)_batch`, `set_transition_row(s)_batch`, `set_preference_logits`, `set_initial_prior`, `set_habit_logits`, `set_action_habit_logits`); `SparseGenerativeModel::{new(a,b,c,d,e), builder(), factor_a..factor_e, footprint(), predict_observation, predict_next_state, variational_free_energy, trajectory_log_joint}`; `ModelFootprint { n_states, n_observations, n_actions, n_policies, max_degree_a, max_degree_b, nnz_a, nnz_b, nnz_d }`; impls for `&T`, `Box<T>`, `Arc<T>` | `model.rs` | factors | everything |
| Codec | `AIWM` v1 checkpoint | `to_bytes(&self) -> Vec<u8>`, `from_bytes(&[u8]) -> ModelResult<Self>`, `write_to<W: Write>`, `read_from<R: Read>`, `crc32_ieee(&[u8]) -> u32`; `MAGIC = b"AIWM"`, `FORMAT_VERSION = 1` | `model/codec.rs` | factors | `facade`, `soul-model` |
| Factored space | Index arithmetic over factorised cardinalities | `FactoredSpace::{new(Vec<usize>), n_factors, cardinalities, strides, total_cardinality, encode(&[usize]) -> ModelResult<usize>, decode(usize) -> ModelResult<Vec<usize>>, marginalize(&SparseVec, axis), kronecker_distributions, kronecker_logits}`; `kronecker_sparse_mats` | `model/factored.rs` | `sparse_*` | `presets::grid_2d_world` |
| Presets | Canonical worlds | `line_world(n_states, goal_state, noise, start_state)`; `epistemic_foraging_world(accuracy)`; `grid_2d_world(rows, cols, goal, start, obs_noise) -> ModelResult<(FactoredSpace, SparseGenerativeModel)>`; `ergodic_chain_world(n_states, drift_prob, emission_accuracy)` | `model/presets.rs` | factors, `factored` | docs, tests |
| Work accounting | Deterministic visit counts vs Theorem 9 | `CycleWork { footprint, footprint_entries, filter_entries, beam_steps, seed_steps, beam_entries, learn_events, learn_entries, select_entries, candidates, beam, horizon, refine_budget }`; `theorem9_bound(&ModelFootprint, beam, horizon, refine_budget, seed_steps) -> u64`; `child_step_bound(&ModelFootprint) -> u64`; `footprint_of<M>(&M) -> ModelFootprint`; `CycleWork::{total_entries, theorem9_bound, within_theorem9_bound, latency_bound_seconds, visits_per_support_unit}` | `work.rs` | `model` | `engine` |
| Prelude | Curated glob imports | re-exports `Affect`, `BeamConfig`, `CandidateGenerator`, `CandidateSet`, `EfeOptions`, `EfeParts`, `EmotionCoupling`, `ActionRule`, `Engine`, `EngineConfig`, `EngineStep`, `Aimee*`, `Learner`, `LearningConfig`, model types, `OnlineFilter`, `PolicyPosterior`, `PolicySelector` | `prelude.rs` | all | hosts |
| Host `SoulModel` | Owns `SparseGenerativeModel`, borrows it into `Engine` per practice run | `SoulModel { world: SparseGenerativeModel, memory: LessonMemory, semantics, rng: u64, ticks: u64, evidence: Option<LearningEvidence>, emotion: Option<EmotionSnapshot> }`; `practice(episodes, steps_per_episode)` / `practice_with(..., PracticeOptions)`; `restore_evidence(&mut self, &LearningEvidence)`; `snapshot() -> SoulCheckpoint`; `model_weights() -> Vec<u8>`; `learned_outcomes() -> (f64,f64)`; `replay(stage, limit)`; `engine_config_for(&LearningEvidence) -> EngineConfig`; `lesson_engine_config() -> EngineConfig`; `engine_snapshot_from(&EmotionSnapshot) -> SoulResult<EngineSnapshot>`; `reward_world() -> SoulResult<SparseGenerativeModel>` | `src/lib.rs` | `active-inference`, `memory-systems` | `src/main.rs`, `tests/memory_contract.rs` |

---

## 3. The step loop, traced

`Engine::step(&mut self, observation: Observation) -> EngineResult<EngineStep>`
(`active_inference/src/engine.rs`, `impl Engine::step`). Numbering is code order.

| # | Call (exact) | State read | State written | `EngineStep` field produced |
|---|---|---|---|---|
| 0 | `let prev_nnz = self.belief.nnz();` | `self.belief` | — | input to `work.filter_entries` |
| 1a | t=0 (`self.prev_action == None`): `filter_initial_step(self.learner.model(), &self.belief, observation)?` → `SparseMat::bayesian_update` | `self.belief` (= prior), model `A` | none (`FilterStep` is a value) | — |
| 1b | t≥1: `filter_step(self.learner.model(), &self.belief, prev_action, observation)?` → `predict_step` (push-forward through `B_a`) then `bayesian_update` through the `o`-column of `A` | `self.belief`, `self.prev_action`, `B_a`, `A` | none | — |
| 2 | `let belief = filtered.posterior;` | `filtered` | local | `belief` (posterior **before** learning) |
| 3 | `CandidateGenerator::new(self.learner.model(), self.beam_cfg)?.generate(&belief)?` — C8 beam; each retained child is scored by `EfeEvaluator::step` | model `A,B,C`, `state_entropies`, `log_preferences`, `action_habit_log_probs`; `belief` | none (`CandidateSet` is a value) | `policies` (telemetry order), `g` (`set.g_values()`), `parts` (`set.evaluations.parts()`) |
| 4 | `self.coupling.step(self.config.eta, &g, &set.habit_logits)?` — `Affect::charge` → `Affect::commit` (`γ̄ ← γ̄·exp(−η·AC)`), then continuous `process(set_input)` + `process_detailed(observe)` at `time += dt`, then `γ̂ = clamp(precision_scale/√P₀₀)` via `Affect::set_inferred` | `g`, habit logits, `(γ̄, γ̂)`, continuous `(t,u,m,P,ℓ)`, `CouplingConfig` | **`self.coupling`** (affect + continuous engine + internal `time`) | `expected_precision`, `inferred_precision`, `valence`, `charge` |
| 5 | `PolicySelector::new(self.learner.model(), set.policies.clone())?` then `selector.select(emotion.expected_precision, &g, &set.habit_logits)?` → `softmax(E − γ̄G)` + first-action marginal | model `action_habit_log_probs`, `g`, habit | none (selector is local) | `posterior` (`posterior.mass.to_dense()`), `action_marginal` (`marginal.to_dense()`) |
| 6 | `ActionRule::Argmax` → `selector.argmax_action(&posterior)?.0` (marginal `SparseVec::argmax`, tie → smallest index); `ActionRule::Sample{..}` → `selector.sample_action(&posterior, self.rng.next_f64())` (inverse CDF over ascending support) | `posterior`, `self.config.action_rule`, `self.rng` | **`self.rng`** (Sample only, one `u64` step) | `action` |
| 7a | t=0: `self.learner.update_likelihood(&belief, observation)?` | `belief`, `α^(A)` | **`α^(A)`**, and `A` rows under `CommitMode::Immediate`; `Learner::stats` | `learning.likelihood`, `learning.transition = None` |
| 7b | t≥1: `self.learner.observe(&self.belief, prev_action, observation, &belief)?` = `update_transition` then `update_likelihood` | `self.belief`, `prev_action`, `belief`, `α^(B)`, `α^(A)` | **`α^(B)_u`, `α^(A)`**, and `B_u`/`A` rows (Immediate); `stats` | `learning.transition = Some(..)`, `learning.likelihood` |
| 8 | Work accounting: `footprint_of(model)`; `filter_entries = prev_nnz·d_B + N_S·d_A + 2N_S`; `likelihood_entries = belief.nnz·(4d_A+12) + modified_rows·(d_A+4)`; `transition_entries = N_S + prev_nnz·(4d_B+12) + modified_rows·(d_B+4)`; `beam_steps = set.stats.kernel_steps(H)`; `beam_entries = set.stats.kernel_entries_upper(...)`; `select_entries = |Π|·(N_U+8)`; `learn_events = 1` or `2` | model footprint, `set.stats`, `set.len()` | none | `work` |
| 9 | Commit: `self.belief = belief.clone(); self.prev_action = Some(action); self.log_evidence += filtered.log_evidence; self.steps += 1;` | `filtered.log_evidence` | **`self.belief`, `self.prev_action`, `self.log_evidence`, `self.steps`** | `log_evidence`, `negative_log_evidence`, `step` (captured **before** increment → 0-based) |

**Not transactional.** `Engine::step`'s own doc says so: "Filtering and planning failures leave the
engine unchanged… this is **not** a transaction across emotion, RNG, and learned parameters."
Concretely: an error in stage 5/6/7 leaves the affect loop already advanced (stage 4), the RNG
possibly advanced (stage 6), and — inside `observe` — the transition count already absorbed when
the likelihood update fails. Belief / previous action / evidence / counter do not commit.

**`Aimee::step`** (`facade.rs`) is pure delegation: `Ok(self.engine.step(observation)?)`.
`Aimee::act` discards telemetry: `Ok(self.engine.step(observation)?.action)`. The facade adds
nothing to the loop.

**`reset()`** (`Engine::reset`): `belief = self.prior.clone(); prev_action = None;
log_evidence = 0.0; steps = 0;`.
*Survives:* learner (concentrations, pending deferred counts, `LearningStats`), model (learned
rows), the whole affect loop (`γ̄`, `γ̂`, continuous state, internal `time`), the RNG stream
position, and `self.prior` — which is the **constructor-supplied** belief (for `with_belief`, that
belief, not `D`). *Lost:* belief, previous action, episode log evidence, step counter.

**Snapshot** (`Engine::snapshot`): `belief.clone()`, `prev_action` widened to `u32`,
`log_evidence`, `steps`, `coupling.snapshot()` → `(EngineState, γ̄, γ̂)`, `self.rng.state()`.
Not included: model, learner concentrations, config, `self.prior`, beam scratch (rebuilt each
step). `EngineSnapshot` derives `Clone, Debug, PartialEq` only — **no codec, no `serde`, no
dependencies at all**.

**Restore** (`Engine::restore_snapshot`): checks `snapshot.belief.len() != self.belief.len()` →
`EngineError::Dimension { what: "restored belief", .. }`; then
`coupling.restore(default_affective_params(), snapshot.continuous, γ̄, γ̂)` (which re-validates the
covariance through `emotion_engine::Engine::with_state`); then assigns belief, `prev_action`
(`u32 as usize`), `log_evidence`, `steps`, and `SplitMix64::from_state(snapshot.rng)`.

**Defect.** `SparseVec::len()` is `nnz()` (`model/sparse_vec.rs`: `pub fn len(&self) -> usize {
self.support.len() }`), *not* `dimension()`. The guard therefore compares support sizes. Compare
`Engine::set_belief`, which correctly checks `belief.dimension() != model.n_states()`. Effects: a
valid snapshot is rejected whenever the engine's current belief has a different support width, and
a snapshot from a different state space is accepted whenever the widths match (it then fails later
inside `filter_step` with a typed `PerceptionError`). `soul-model` only survives by construction
(`engine_snapshot_from` fabricates a 2-state point mass matching `reward_world`).

**`set_belief`**: dimension-checked against `model.n_states()`; does not touch evidence, counter, or
previous action. Wrong dimension → `EngineError::Model(ModelError::DimensionMismatch)`, engine
unchanged.

---

## 4. State, lifecycle, persistence

### 4.1 Who owns what

| Owner | Fields | Notes |
|---|---|---|
| `SparseGenerativeModel` | `a: LikelihoodFactor`, `b: TransitionFactor`, `c: PreferenceFactor`, `d: InitialStateFactor`, `e: HabitFactor` | private fields; `Clone, Debug, PartialEq`; `Send + Sync` (plain `Vec`s) |
| `Learner<'a, M>` | `model: &'a mut M`, `alpha_a: SparseDirichlet`, `alpha_b: Vec<SparseDirichlet>`, `prior_a`, `prior_b`, `config: LearningConfig`, `stats: LearningStats`, `scratch_next: Vec<Prob>` | `learn.rs`, `pub struct Learner<'a, M: MutableGenerativeModel>` |
| `Engine<'m, M>` | `learner`, `coupling: EmotionCoupling`, `config: EngineConfig`, `beam_cfg: BeamConfig`, `prior: SparseVec`, `belief: SparseVec`, `prev_action: Option<Action>`, `log_evidence: Prob`, `steps: u64`, `rng: SplitMix64` | no `Clone`; borrows `M` for `'m` |
| `EmotionCoupling` | `affect: Affect`, `continuous: emotion_engine::Engine`, `config: CouplingConfig`, `time: f64` | `Debug, Clone` |
| `SoulModel` | `world: SparseGenerativeModel`, `memory: LessonMemory`, `semantics`, `rng: u64`, `ticks: u64`, `evidence: Option<LearningEvidence>`, `emotion: Option<EmotionSnapshot>` | owns the model outright; creates and drops an `Engine` inside `practice_with` |

### 4.2 Lifetime constraints (the important part)

`Learner<'a, M: MutableGenerativeModel> { model: &'a mut M, .. }` (`learn.rs`). While a learner is
alive:

- **No other borrow of `M` may exist** — not `&M`, not `&mut M`. Read via `Learner::model(&self) ->
  &M`; write via `Learner::model_mut(&mut self) -> &mut M`; release via `into_model(self) -> &'a
  mut M`.
- **Components that borrow `M` cannot outlive it.** `OnlineFilter<'a, M>`, `PolicySelector<'m, M>`,
  `CandidateGenerator<'m, M>`, `EfeEvaluator<'m, M>`, `RolloutCursor` all hold `&'m M`. `Engine`
  re-creates `CandidateGenerator` and `PolicySelector` **inside every `step`** because it cannot
  cache them next to its own `Learner`.
- **`Engine`/`Aimee` cannot be stored next to the model** — invariant in `'m`, holds `&'m mut M`
  forever (no method shortens it). A long-lived unified wrapper needs an owning wrapper,
  `Box::leak`, or an engine-per-call protocol.
- **A host cannot hold `&SparseGenerativeModel` for a memory/embedding layer while the engine
  runs**; it must `Engine::model().clone()` or read through the engine.
- Consequence for metacognition: every per-step peek at the model must be a method on the engine's
  owner, never a second borrow.

### 4.3 Persistence trio

| Artifact | Symbol(s) | Holds | Does **not** hold |
|---|---|---|---|
| `AIWM` v1 | `model/codec.rs`: `to_bytes`, `from_bytes`, magic `b"AIWM"`, `FORMAT_VERSION = 1`, CRC-32 | `A` rows, every `B_u` kernel, `C` logits, `D` support+mass, `E` policy + action logits, header dims/degrees/`N_Π` | Dirichlet concentrations, deferred counts, affect, belief, counters, RNG, config |
| `ALPH1` | `src/memory/evidence.rs`: `encode_evidence`, `decode_evidence`, `EVIDENCE_MAGIC = b"ALPH"`, `EVIDENCE_VERSION = 1`; payload = `active_inference::evidence::LearningEvidence` | `learning_rate`, `PriorKind`, `EvidenceCommit`, `alpha_a` rows, `alpha_b[u]` rows | everything else |
| `EMST` | `src/memory/emotion.rs`: `EmotionSnapshot { engine, expected_precision, inferred_precision }`, magic `b"EMST"`, 12 big-endian `f64` | continuous `(t,u,m,P,ℓ)` + `γ̄`, `γ̂` | belief, counters, RNG, learner, model |
| `EngineSnapshot` | `engine.rs` | belief, `prev_action`, `log_evidence`, `steps`, continuous, `γ̄`, `γ̂`, `rng` | **no on-wire format exists in the repo** — the host must encode it |

`AIWM` ↔ `ALPH1`: `AIWM` stores the *probabilities* the α imply; `ALPH1` stores the *mass* behind
them. Stated in `active_inference/src/evidence.rs` module docs ("reloading a model and constructing
a fresh learner rebuilds flat priors: probabilities survive, **evidence mass does not**") and in
`src/memory/evidence.rs`.

**Exact-resume recipe.** `AIWM` → `SparseGenerativeModel::from_bytes`; `ALPH1` → `decode_evidence`
→ `Learner::restore_evidence` (which, in `CommitMode::Immediate`, rewrites every row into the
model); `EMST` → `EmotionCoupling::restore`, surfaced as `EngineSnapshot { continuous,
expected_precision, inferred_precision, .. }`; plus belief, previous action, cumulative log
evidence, step counter and `rng` — for which **no format exists**. `soul-model` deliberately
restores only the affect loop and resets the rest at trial boundaries (`src/lib.rs` doc on
`engine_snapshot_from`).

### 4.4 Determinism and RNG

| Quantity | Deterministic? | Evidence |
|---|---|---|
| Filter, roll-out, EFE, selection, learning | Yes, given the same binary/platform: canonical ascending support iteration (`SparseVec::iter`), per-row sorted entries (`SparseMat`, `SparseDirichlet`), Neumaier compensated sums in EFE (`efe.rs`, `Neumaier`) | `model/sparse_vec.rs`, `efe.rs` |
| RNG | Private `SplitMix64(u64)`; exactly one `next_f64()` per `ActionRule::Sample` action; state captured/restored in `EngineSnapshot.rng`; stream locked against three known words in `engine.rs` tests | `engine.rs` (`SplitMix64`, `splitmix64_known_stream_is_bounded_and_reproducible`) |
| `ActionRule::Argmax` | Fully deterministic; ties → smallest index (`SparseVec::argmax` on the action marginal) | `model/sparse_vec.rs::argmax` |
| Policy ties | `PolicyPosterior::argmax` → `SparseVec::argmax`; the `γ→∞` limit uses `argmin_indices`; beam keep-order deterministic | `select.rs`, `candidates.rs` |
| Work accounting | Deterministic structural counters, never timings (`CycleWork`); the only timing test is `#[ignore]`d (`section_h_wall_clock_smoke`) | `work.rs`, `tests/verify.rs` |
| Episode-relative reproduction | **Not** reproducible across `reset()`: `reset` keeps the RNG stream, so episode *k*'s draws depend on all previous episodes | `Engine::reset` |
| Cross-platform | **Not** bit-guaranteed: `ln`, `exp`, `digamma` (`model/dirichlet.rs::digamma`) are libm-dependent and unspecified by IEEE-754 | `dirichlet.rs` |
| Parallel paths | `rollout_batch_parallel`, `evaluate_policies_parallel`, `generate_parallel` document bit-identical results; `Engine` never uses them (single-threaded `generate`) | `predict.rs`, `efe.rs`, `candidates.rs` |

---

## 5. Couplings to the other two pillars

### 5.1 To Emotion

**Direction:** `active_inference` → `emotion-engine` (Cargo path dependency
`emotion-engine = { path = "Emotion" }`; re-exported as `pub use emotion_engine as continuous`).
There is **no** reverse dependency; making `Emotion/` depend on `active-inference` would create a
cycle.

| Interface | Exact form | File |
|---|---|---|
| Construct | `EmotionCoupling::new(affect: Affect, params: ModelParams, config: CouplingConfig) -> CouplingResult<Self>`; `with_default_dynamics(affect)` | `emotion_coupling.rs` |
| Per step | `EmotionCoupling::step(&mut self, eta: f64, g: &[f64], habit_logits: &[f64]) -> CouplingResult<CouplingOutcome>`: (1) `Affect::charge` + `Affect::commit`; (2) top-down `u = [valence_gain·v, 0]` and measurement `Y = v` with `measurement_noise`; (3) bottom-up `γ̂ = clamp(precision_scale/√max(P₀₀,1e-12))` | `emotion_coupling.rs` |
| Read out | `expected_precision()`, `inferred_precision()`, `valence()`, `affect() -> &Affect`, `continuous_state() -> Vec2`, `continuous_cov() -> Mat2`, `satisfies_sign_lemma(g, habit)` | `emotion_coupling.rs` |
| Host hook | `set_expected_precision(&mut self, gamma: f64) -> CouplingResult<()>` — the only sanctioned external write of `γ̄`; **is used** by `SoulModel::decision` (recalled-valence precision prior) | `emotion_coupling.rs`, `src/lib.rs` |
| Snapshot | `snapshot() -> (emotion_engine::EngineState, f64, f64)`; `restore(params, state, γ̄, γ̂)`; `continuous_state_snapshot()` | `emotion_coupling.rs` |
| Engine exposure | `Engine::coupling()` and `Engine::coupling_mut()`; `Aimee` exposes only `coupling()` (**no `coupling_mut` on the facade**) | `engine.rs`, `facade.rs` |

Only `γ̄` enters selection (the operative precision in `softmax(E − γ̄G)`); `γ̂` feeds the next
step's `AC`. `γ̄` is **not** fed back into `C`, `E`, or the learning rate.

**Circularity risk.** `Affect` (discrete) and `EmotionCoupling` live inside `active_inference`,
while the richer substrate lives in `Emotion/`. The unified model must sit above both (as
`soul-model` does) and read `EngineStep.valence/charge/expected_precision` plus `coupling()`.

### 5.2 To Memory / `SoulModel`

**Direction:** `soul-model` → `active-inference`. `active-inference` has no knowledge of memory,
episodes, or `soul-model`; `memory-systems` is not one of its dependencies either.

| Seam | Exact form | File |
|---|---|---|
| Evidence round trip | `engine.learner().export_evidence() -> LearningEvidence`; `engine.learner_mut().restore_evidence(&LearningEvidence)`; durable container `encode_evidence`/`decode_evidence` (`ALPH1`) | `learn.rs`, `src/memory/evidence.rs` |
| Resume | `practice_with` → `Engine::new(&mut self.world, config)` → `learner_mut().restore_evidence` → `restore_snapshot(&engine_snapshot_from(...))` | `src/lib.rs::practice_with` |
| Practice loop | per episode `engine.reset()`; per step `engine.step(observation)?`; action written into the environment (`state = decision.action`); `observe_site` samples the outcome | `src/lib.rs::practice_with` |
| Replay | `replay_through`: per stored episode `engine.reset(); engine.step(1-outcome)?; engine.step(outcome)?;` then `memory.review(&key, at_ns)` | `src/lib.rs::replay_through` |
| Precision prior | `engine.coupling_mut().set_expected_precision(base * exp(recall_gain·previous.valence))` | `src/lib.rs::SoulModel::decision` |
| Episode fields fed from AIMEE | `valence`, `expected_precision`, `inferred_precision`, `charge`, `decision.belief.argmax()` | `src/lib.rs` (`record.*`) |
| Model access | `engine.model().likelihood().prob(0,1)` → `p_reward_lean`, `(1,1)` → `p_reward_rich`; `self.world.to_bytes()` → `AIWM` | `src/lib.rs::LessonReport`, `model_weights` |

**Circularity risk.** None today (one-way). The risk is a future memory-driven belief injection:
`Engine` has `set_belief` (keeps counters) and `with_belief` (constructor only), but `EngineStep`
has no provenance field, so an injected prior is invisible to an auditor.

---

## 6. Guarantees map (`active_inference/tests/verify.rs`)

The file's own header: "C10: executable regressions for paper.md Appendix A, §A–§K …
These tests are numerical evidence, not formal proofs."

| Gate | Test(s) | What it proves | Component that provides it | Must the unified model preserve it? |
|---|---|---|---|---|
| §A (Thm 1) | `section_a_vfe_bound_and_gap_against_direct_log_joint` | `F(q) = KL(q‖posterior) − ln p(o) ≥ −ln p(o)`, equality at the posterior | `LikelihoodFactor::variational_free_energy`, `VfeReport` | Yes, if VFE/surprise is surfaced | 
| §B (Thm 2/3) | `section_b_filter_and_prediction_against_enumerated_paths` | Filter and roll-out equal brute-force path enumeration | `perceive::filter_step`, `predict::rollout` | Yes — a wrapper that re-implements filtering breaks it |
| §C (Thm 4) | `section_c_efe_identities_against_posterior_information_gain` | `risk`, `ambiguity`, `pragmatic`, `epistemic` equal dense re-derivations; `total = risk+ambiguity = −pragmatic−epistemic`; horizon sum `= g` | `efe::evaluate`, `EfeParts` | Yes if `G` is shown to a teacher |
| §D (Thm 5) | `section_d_policy_limits_and_nonuniform_habit`, `section_d_habit_compensated_precision_threshold` | `γ→∞` concentrates on `argmin G`; `γ→0` recovers the habit prior; `γ_thr = (E₁−E₀)/(G₁−G₀)` | `PolicySelector::{posterior, limit_gamma_*}`, `habit_threshold` | Yes — it defines how a precision change moves behaviour |
| §E | `section_e_ambiguity_penalty` | Ambiguous likelihood costs `ln 2`, informative costs its entropy; `epistemic` shrinks | `efe`, `LikelihoodFactor::state_entropies` | Yes (epistemic drive) |
| §F (Thm 6/7) | `section_f_affective_charge_and_update`, `section_f_sign_lemma_exact_form` | `AC = E_{γ̂}[G] − E_{γ̄}[G]`; variance-integral identity; Popoviciu–Lipschitz bound; only degeneracies are `G≡const` or `γ̂=γ̄` | `Affect::{charge, commit, charge_bound, satisfies_sign_lemma}` | Yes — this is the Emotion seam's core |
| §G (Thm 8) | `section_g_dirichlet_observed_data_fixture`, `section_g_historical_likelihood_is_not_monotone_for_conflicting_data`, `section_g_posterior_mean_is_strongly_consistent` | Per-event ascent `≥ 0`; fixture `−8.047189562170502 → −5.493061443336756`; explicit non-monotonicity of old history; posterior mean → θ | `Learner::{update_likelihood, update_transition, complete_data_log_likelihood}` | Yes — a "punish" must move probabilities predictably |
| §H (Thm 9) | `section_h_bounded_beam_work`, `section_h_cycle_work_bound_is_linear_and_respected` (+ `#[ignore]` `section_h_wall_clock_smoke`) | Measured cycle visits `≤ W`; `W` affine in `N_S` (first differences double exactly); `|Π| ≤ K` | `work::{CycleWork, theorem9_bound}`, `BeamConfig` | **At risk**: any work a unified wrapper adds outside the counted phases makes `within_theorem9_bound()` meaningless or false |
| §I | `section_i_sparse_storage` | `nnz(A) = 3n−2`, `nnz(B) = n·N_U`, `d_A ≤ 3`, `d_B = 1` for `line_world` | `model::{factor_a, factor_b}`, `ModelFootprint` | Yes for the storage budget claims |
| §J | `section_j_closed_loop_goal_model` | 12-step closed loop reaches the goal; trajectory `[0,1,2,3,4,5]` | `Engine` (`Argmax`, `eta = 0.0`) | Yes — canonical end-to-end regression |
| §K | `section_k_epistemic_foraging_model` | Ambiguous-modality `G = ln 2`, informative `G = H`, information gain `ln2 − H`; action 1 chosen | `Engine` + `epistemic_foraging_world` | Yes (epistemic behaviour) |
| §L | `section_l_reward_and_punishment_learning` | With a **hardcoded** `C = goal_seeking(2,1,6,−6)`, likelihood learning raises the late reward rate above 0.8 and foraging beats resting on EFE | `Engine` + `Learner` on `reward_world_verify` | Partly — proves *observation* learning under a fixed preference, **not** taught reward |
| §M | `section_m_causal_transition_learning` | Ignorant `B` learns contingency (`B(1\|0,press) > 0.75`, `B(1\|0,wait) < 0.30`); pressing wins on EFE; late lit rate > 0.7 | `Engine` + `Learner::update_transition` | Yes — the model of "my action caused this" |

Doc/code mismatch: the header claims §A–§K, the file contains §L and §M gates.

---

## 7. Metacognition visibility

### 7.1 Already observable per step (no new code)

| Quantity | Where |
|---|---|
| Filtered posterior `q_t` (support + mass) | `EngineStep::belief`; `Engine::belief()` |
| Pre-learning `G(π)` per candidate | `EngineStep::g` |
| Full C4 decomposition per candidate | `EngineStep::parts` (`risk, ambiguity, pragmatic, epistemic, total`) |
| Candidate policy set, in telemetry order | `EngineStep::policies` |
| Policy posterior and first-action marginal | `EngineStep::posterior`, `EngineStep::action_marginal` |
| Chosen action, step index | `EngineStep::action`, `EngineStep::step` |
| Precision pair, valence, charge | `expected_precision`, `inferred_precision`, `valence`, `charge` |
| Learning outcomes with Theorem-8 audits | `EngineStep::learning.{likelihood, transition}` → `log_ascent_delta`, `predictive_log_likelihood`, `novel_target_mass`, `off_support_mass`, `modified_rows` |
| Cumulative + negative log evidence | `EngineStep::log_evidence`, `negative_log_evidence` |
| Structural work vs Theorem-9 bound | `EngineStep::work` (`total_entries`, `theorem9_bound`, `within_theorem9_bound`, `visits_per_support_unit`, `beam_steps`, `learn_entries`, …) |
| Cumulative learning counters | `Engine::stats() -> &LearningStats` |
| Dirichlet concentrations (whole matrices) | `Engine::learner().alpha_a()`, `alpha_b(u)` |
| Continuous affect mean / covariance | `Engine::coupling().continuous_state()`, `.continuous_cov()` |
| Model factors (post-learning under Immediate), footprint | `Engine::model()`, `.footprint()` |

### 7.2 **Not** observable today

| Missing | Why it matters |
|---|---|
| Predicted belief before conditioning (`FilterStep::predicted`) | `Engine::step` keeps only `filtered.posterior`; the belief-level innovation is discarded |
| Per-step incremental log evidence (`FilterStep::log_evidence`) | Only the episode cumulative sum is returned; surprise cannot be attributed to a step |
| Beam internals: `BeamStats` (expansions, children evaluated, pruned, merged, seeds, refine) and `OptimalityCertificate` (certified / suboptimality bound) | Computed in `CandidateSet::{stats, certificate}` but **never copied into `EngineStep`**; only derived counters survive inside `CycleWork` |
| Per-step `EfeStep` detail (`observation_entropy`, `observation_support`, `weight`, `tv_bound`, `error_bound`, `identity_residual`) | Only horizon-summed `EfeParts` survive; the Theorem-4 audit and error bounds are invisible |
| Sampled policy identity and the variate `u01` | `sample_action` draws the *action* from the marginal; which policy "won" is unrecoverable |
| `CouplingOutcome::innovation_z` and `continuous.log_likelihood` | `Engine` drops the outcome; `EmotionCoupling` exposes no accessor for either. Only `EmotionAgent::StepReport` keeps the whole `CouplingOutcome` |
| The pre-learning `A`/`B` rows | Under `Immediate` the model is already updated when `step` returns; `g`/`parts` refer to the pre-learning model, the rows do not |
| Deferred-count backlog | `flush()` reports rows written only afterwards; no `pending()` |
| Which phase failed and what already committed | `EngineError` is phase-tagged but carries no partial-application report |
| Snapshot serialization | `EngineSnapshot` has no codec; a metacognition wrapper must invent one |

---

## 8. Candidate clean tools for the transformer teacher

Candidate operations only — not a final schema. "Exists" = callable through public API today.

| Tool | Purpose | Inputs | Outputs | Side effects | Exists today? |
|---|---|---|---|---|---|
| `observe(o)` | Perceive without acting (passive/HMM) | `Observation` | new belief, incremental + cumulative log evidence | belief only | **Must be built** — composable from `filter_initial_step` + `filter_step` + `Learner::update_likelihood`; no engine path |
| `act(o)` / `step(o)` | One full cycle | `Observation` | `Action` (minimal) or full `EngineStep` | affect, RNG (Sample), α/model, belief, counters | **Exists** — `Aimee::act` / `Aimee::step` |
| `predict_next(a)` | One-step predicted state / observation distribution | `Action` | `SparseVec`, `SparseVec` | none | **Exists** — `facade::predict_observation`, `perceive::predict_step`, `SparseGenerativeModel::predict_next_state` |
| `predict_policy(π)` | H-step marginals + predicted observations | `Policy` | `PolicyRollout` | none | **Exists** — `facade::predict_full` |
| `score_policy(π)` | `G(π)` with 4-term decomposition | `Policy` | `PolicyEfe` / `EfeParts` | none | **Exists** — `facade::evaluate_policy` |
| `query_belief()` | Current posterior | — | `SparseVec` (+ entropy, argmax) | none | **Exists** — `Aimee::belief` |
| `query_affect()` | `γ̄`, `γ̂`, valence, continuous state | — | `(f64, f64, f64, Vec2, Mat2)` | none | **Exists** — `Aimee::expected_precision/inferred_precision/valence/coupling` |
| `query_evidence()` | Surprise / learning telemetry | — | `LearningStats`, `LearningOutcome`s, `log_evidence` | none | **Exists** — `Aimee::stats`, `EngineStep::learning` |
| `learn(q,o)` / `learn_transition(q,a,q')` | External Dirichlet events | beliefs + action + obs | `LearningOutcome` | α (+ model if Immediate) | **Exists** — `Aimee::learn_likelihood`, `learn_transition`, `learn` |
| `flush()` | Publish deferred counts | — | rows written | model | **Exists** — `Aimee::flush` |
| `export_evidence()` / `import_evidence(e)` | Move the training state | — / `LearningEvidence` | `LearningEvidence` | import rewrites α (+ model) | **Exists** — `learner().export_evidence()`, `learner_mut().restore_evidence` |
| `checkpoint_model()` / `restore_model(bytes)` | Factors | — / bytes | bytes / model | none | **Exists** — `facade::checkpoint_model`, `restore_model` |
| `snapshot()` / `restore_snapshot()` | Episode state | — / `EngineSnapshot` | `EngineSnapshot` | belief, action, evidence, counter, RNG, affect | **Exists but engine-only, defect-bearing, absent from `Aimee`** |
| `reset_episode()` | Restart an episode, keep learning + affect + RNG | — | — | clears belief/action/evidence/counter | **Exists** — `Aimee::reset` |
| `set_precision(γ̄)` | Bias commitment | `f64` | — | overwrites `γ̄` | **Partial** — `Engine::coupling_mut().set_expected_precision`; not on `Aimee` |
| `set_preference(C)` | Write drive logits | `Vec<f64>` | — | mutates `C` | **Raw hook only** — `MutableGenerativeModel::set_preference_logits` via `Aimee::model_mut()`; no validation, no provenance, no loop integration |

**Flags.**

- ⚠ **`query_belief` leaks hidden state.** Exposing `q_t` (and the α behind it) hands the
  transformer the agent's internal state, which the metacognition layer is meant to supervise, not
  surrender. Gate it (coarse summaries) or make it audit-only.
- ⚠ **`set_preference` / `set_precision` hardcode drives.** Writing `C` encodes a preference the
  agent did not learn; writing `γ̄` encodes commitment directly. Both hooks exist
  (`set_preference_logits`, `EmotionCoupling::set_expected_precision`), and `SoulModel` already uses
  the second as a memory prior. Neither should be reachable by the teacher if "no hardcoded
  drives" holds — taught reward should arrive as an *observation* (Lesson L) or through a learned
  habit channel.
- ⚠ `export_evidence`/`import_evidence` move 10⁴-scale float matrices; a teacher tool should expose
  digests (`LearningEvidence::{total_mass, rows, nnz}`) rather than the payload.
- ⚠ `act` is not idempotent (affect, RNG, α all mutate) and `Engine::step` is not transactional; a
  tool layer needs explicit retry semantics.

---

## 9. Gaps, duplications, conflicts

### 9.1 Missing pieces

1. **No passive / no-action mode.** `filter_initial_step` (t=0) is action-free, but `filter_step`
   and `OnlineFilter::step` require an `Action`; `Learner::observe` requires an `Action`;
   `Learner::update_likelihood` alone *is* action-free. No preset or helper builds an `N_U = 1`
   model (`line_world` 2, `epistemic_foraging_world` 2, `grid_2d_world` 5, `ergodic_chain_world`
   2), and **no test runs `Engine` with `N_U = 1`** (1-action models appear only in unit fixtures:
   `perceive.rs` `tiny_model` with `HabitFactor::uniform(1,1)`, and
   `TransitionFactor::stationary_identity(3,1)` in `perceive.rs` tests). What is missing, exactly:
   (a) an `Engine`/`Aimee` entry that consumes an observation without emitting an action and
   without advancing `prev_action`; (b) a supported degenerate-action model or a documented
   dummy-action convention; (c) a decision on whether the affect loop runs in that mode (it is
   driven by `G`, which needs candidates).
2. **`restore_snapshot` guard bug** (§3): `SparseVec::len()` (nnz) instead of `dimension()`;
   plus **no test at all** for `snapshot`/`restore_snapshot` inside `active_inference/tests`
   (grep for `snapshot` in that directory returns nothing). Only `soul-model`'s
   `checkpoint_restores_factors_evidence_and_memory` exercises it indirectly.
3. **No codec for `EngineSnapshot`.** Exact resume needs belief + previous action + log evidence +
   counters + RNG; `AIWM`/`ALPH1`/`EMST` cover none of them. `CHECKPOINTING.md` tells the host to
   "serialize belief + counters yourself" and never mentions `Engine::snapshot`, `ALPH1`, or
   `EMST`.
4. **RNG is not restored by the host.** `src/lib.rs::engine_snapshot_from` hardcodes
   `rng: 0x5EED` (the lesson's `ActionRule::Sample` seed) instead of the checkpointed stream. Since
   `reset()` does not rewind the RNG, a resumed run draws different actions than the uninterrupted
   run — contradicting the comment at the `restore_snapshot` call site ("the first decision is the
   one the interrupted run would have taken"). The affect loop *is* restored exactly; the sampling
   stream is not.
5. **Reward entry** (§7 question): no term, hook, or code path maps a scalar reward/punishment to
   `C`, `E`, or `η`. `SoulModel` stores `teacher_signal: i16` in episodes but never feeds it back.
6. **Flush is unenforced.** `CommitMode::Deferred` + forgotten `flush()` silently loses all learning
   from the planner's view (counts survive, model does not). No `Drop` impl, no `dirty` flag, no
   `Engine::is_dirty()`; `into_model` documents the requirement but cannot check it.
7. **`reset()` restores the constructor belief, not `D`.** `Engine::prior` is the belief passed to
   `Engine::new`/`with_belief`; a host that constructs with an injected belief and later calls
   `reset()` gets that belief back — not the model's `D`. Documented only indirectly
   ("Start from a supplied prior (also used by reset())").
8. **Per-step reconstruction.** `Engine::step` re-creates `CandidateGenerator` (which builds an
   `EfeEvaluator`, `O(N_S + N_O)`) and `PolicySelector` (which recomputes habit logits that the
   engine then ignores, because it passes `set.habit_logits`) on every cycle. This churn is not
   represented in `CycleWork` (which counts only `footprint_entries`, `filter_entries`,
   `beam_entries`, `learn_entries`, `select_entries`); §H still passes, so it is a cost/design
   smell rather than a proven bound violation.
9. **Stale-cache hazard for hosts.** `CandidateGenerator` caches `habits` from
   `GenerativeModel::action_habit_log_probs` at construction, and `PolicySelector` caches habit
   logits too; `EfeEvaluator` caches `log_pref_range` / `ambiguity_range` (`efe.rs::Constants`) even
   though it reads `log_preferences()` live per step. `Engine` is immune only because it rebuilds
   both every step. A host holding a generator across `set_action_habit_logits` gets stale priors.
10. **`N_U` is frozen at construction.** `SparseGenerativeModel` cannot be resized, `SparseDirichlet`
    rows are bound to the model's topology, and `Learner::restore_evidence` fails closed on a
    topology mismatch. A teacher with a growing tool vocabulary cannot grow the action space in
    place.

### 9.2 Duplications

| Duplication | Detail |
|---|---|
| `Engine` vs `EmotionAgent` (both in `engine.rs`) | Two implementations of the same phase order. `EmotionAgent` uses `evaluate_policies` (exhaustive `enumerate_policies`, no beam, no `CandidateSet`), always `argmax_action` (no `ActionRule`), never learns, never accounts work, keeps the whole `CouplingOutcome`. Divergence risk if only one is maintained (only C6 tests lock `EmotionAgent`). |
| `facade` stateless wrappers vs crate-root free functions | e.g. `facade::perceive` wraps `perceive::filter`; `facade::select` wraps `select::select`; `facade::evaluate` wraps `efe::evaluate`. Deliberate (unified error), low risk, but two names per operation. |
| `reward_world` × 3 | `src/lib.rs::reward_world`, `active_inference/examples/prelinguistic_lessons.rs::reward_world`, `active_inference/tests/verify.rs::reward_world_verify` — same 2-state/2-action/`goal_seeking(6,−6)` model, three copies. |
| `lesson_engine_config` × 2 (+ example) | `src/lib.rs::lesson_engine_config`, `active_inference/tests/verify.rs::lesson_engine_config`, `prelinguistic_lessons::engine_config` — same `horizon 3 / beam 8 / Sample{0x5EED} / Flat{1.0}`. |
| Habit logits computed twice per step | `CandidateSet::habit_logits` (from beam nodes) and `PolicySelector::new`'s `habit_logits` (from the model) — the engine uses only the first. |

### 9.3 Dead / latent code (exists, no production caller)

- `HabitFactor::reinforce_action_habit` — unit-test only; a ready-made "taught habit" hook.
- `MutableGenerativeModel::set_preference_logits`, `set_habit_logits`, `set_action_habit_logits`,
  `set_initial_prior` — implemented, only `set_initial_prior` is called (in `tests/c1_generative_model.rs`).
- `TransitionFactor::stationary_identity` — tests only.
- `CandidateGenerator::generate_seeded` / `candidates::shift_policies` — never used by `Engine`
  (no receding-horizon warm start, although `candidates.rs` docs advertise it).
- `PriorSpec::Centered` — reached only through `EngineConfig::default`; `soul-model` uses `Flat`.

### 9.4 Config divergence (one knob, three defaults)

| Constant | Value |
|---|---|
| `LearningConfig::default()` (`learn.rs`) | `learning_rate 1.0`, `PriorSpec::Flat { alpha0: 1.0 }`, `CommitMode::Immediate` |
| `EngineConfig::default()` (`engine.rs`) | `PriorSpec::Centered { scale: 100.0 }`, everything else as above |
| `lesson_engine_config()` (`src/lib.rs`) | `PriorSpec::Flat { alpha0: 1.0 }`, `Sample { seed: 0x5EED }` |

A unified model must pick one explicitly; otherwise "how fast does it learn" depends on which
constructor was used.

### 9.5 Doc / code mismatches

| Doc claim | Code |
|---|---|
| `tests/verify.rs` header: "§A–§K" | File contains §L (`section_l_reward_and_punishment_learning`) and §M (`section_m_causal_transition_learning`) |
| `EngineSnapshot`/`restore_snapshot` doc + `EngineError::Dimension` ("A restored snapshot does not match the engine's dimensions") | Guard compares `SparseVec::len()` = `nnz`, not `dimension()` |
| `EngineSnapshot` doc: "so a resumed engine takes the same next decision as an uninterrupted one" | True only if the learner counts, config and RNG are restored too; `soul-model` restores `rng` as a fixed seed |
| `CHECKPOINTING.md` §1: "If you need exact resume, serialize belief + counters yourself" | `Engine::snapshot`/`restore_snapshot`/`EMST`/`ALPH1` exist and are not mentioned |
| `Todo.md` §12: "`Engine::{snapshot, restore_snapshot}` capture the belief…" | They do, but the guard compares support widths |
| `facade.rs` module table lists `Aimee::step` / `act` as the loop but no snapshot/restore entries | Facade genuinely has no `snapshot`, `restore_snapshot`, or `coupling_mut` |
| `engine.rs` module docs say learning defaults to `PriorSpec::Centered` | True for `EngineConfig::default`; `LearningConfig::default` is `Flat` |

---

## 10. Only-if-needed external patterns

| Gap (from §9) | Pattern | What it would replace or add | Cost |
|---|---|---|---|
| 9.1 #1 — no passive mode | **Passive/hybrid HMM observer mode** (single degenerate action kernel, or an explicit `observe`-only phase) | Adds an `observe` step to `Engine`/`Aimee` (filter + likelihood learning only); replaces the need for a dummy `N_U=1` model | New API + tests, one more mode to keep consistent with Theorem-9 accounting and with the affect loop's dependence on `G` |
| 9.1 #10, 9.1 #8 — frozen action space, no plan reuse | **Hierarchical / deep temporal active inference** (options, temporally abstracted policies, "sophisticated inference") | Replaces the flat `H`-step `Policy` + C8 beam with multi-level policies; could finally use `shift_policies`/`generate_seeded` | Rewrites C8/C4 recursion; the tidy `O(K N_U H N_S d)` bound and §H's affine `W` no longer hold in their current form |
| C1 "factored" space is only index arithmetic | **Truly factorised / multi-modal state spaces** (per-factor `A`/`B`, message passing, Kronecker structure) | Replaces flat `N_S = Π n_i` tables; `FactoredSpace::{encode, decode, marginalize}` stays as the codec | Full rewrite of `model/{factor_a,factor_b}` and every kernel that assumes flat rows; invalidates §I's nnz formulas |
| 9.1 #5 — no reward entry; `γ̄` a fixed scalar | **Learned / hierarchical precision** (precision as a belief with its own prior; context-dependent γ) | Replaces `Affect`'s single scalar + fixed `η` + hard clamps `[1e-3, 10]` | Touches the Emotion pillar (Prompt 1) as much as AIMEE; changes Theorem 6/7's statement (charge must then be computed under a precision *distribution*) |
| Only causal filtering exists (§5.2 replay re-filters from reset) | **Retrospective inference / smoothing** (forward-backward over the episode) | Adds a backward pass so memory replay revises past beliefs jointly instead of re-running the filter | `O(H N_S)` storage and a second pass per episode; conflicts with "one `O(n)` pass per step" framing |

No other external pattern is required by the gaps above.

---

## 11. Minimal first integration slice

**Recommendation: a zero-change "passive percept" seam, composed entirely from existing public API,
owned by the unified crate (not by `active_inference`).**

Why this one: it needs no modification to the verified crate, it exercises the only genuinely
missing capability (observation without action, §9.1 #1), and it gives the other two pillars a
read-only stream (`belief`, `surprise`) that does not touch the action loop, the affect loop, the
RNG, or the preferences.

**Shape (glue only).**

```text
Percept { belief: SparseVec, log_evidence_step: f64, log_evidence_total: f64, surprise: f64 }

observe(&mut self, o: Observation) -> Result<Percept>:
    step = if first { filter_initial_step(self.model(), &self.belief, o)? }
           else     { filter_step(self.model(), &self.belief, /*action*/ self.dummy_action, o)? };
    self.learner_mut().update_likelihood(&step.posterior, o)?;   // A only, no B
    self.belief = step.posterior.clone();
    ...accumulate log evidence...
```

Backed by: `perceive::filter_initial_step`, `perceive::filter_step`,
`model::GenerativeModel::likelihood`/`initial_ref`, `learn::Learner::update_likelihood`
(reachable through `facade::Aimee::{model, learn_likelihood, set_belief}` + `facade::perceive*`;
no new `active_inference` code). Constraint to accept explicitly: transition learning (`B`) is
**not** part of this slice — that is the honest consequence of not acting.

**Acceptance test that proves the seam** (one integration test in the unified crate):

1. **Filter equivalence.** For a fixture model and a fixed observation sequence, the seam's belief
   sequence equals `OnlineFilter::start(o_0)` then repeated `step(dummy_action, o_t)` to `1e-15`
   (which equals the §B gate's exact posterior).
2. **Evidence bookkeeping.** `log_evidence_total` equals `OnlineFilter::log_evidence()` and equals
   the sum of per-step `FilterStep::log_evidence`.
3. **Learning equivalence.** After N observations, the seam's `A` rows equal a standalone
   `Learner::update_likelihood` loop under the same `PriorSpec`, and each step returns
   `log_ascent_delta >= 0` (the §G/Theorem-8 invariant), with `complete_data_log_likelihood()`
   matching the hand-computed Dirichlet MAP value.
4. **No perturbation of the certified loop.** Over the whole run: `preference_logits()`,
   `habit_logits()`, `action_habit_log_probs()` and `initial_ref()` are unchanged; the RNG state is
   unchanged (`snapshot().rng` before == after); `steps() == 0`; `prev_action() == None`;
   `stats().transition_updates == 0`.
5. **Determinism.** Two independent runs from the same checkpoint produce bit-identical beliefs and
   log evidence.

Passing (1)–(5) proves the seam is a *pure observation channel*: it can feed Emotion (belief-level
surprise, valence-independent) and Memory (episodes) without touching any theorem gate of §A–§M.

---

## 12. Open questions

Decisions the unified-model designer must make about Active Inference:

1. **Passive mode shape**: `Engine::observe` inside the crate, a documented dummy-action convention,
   or the out-of-crate composition above? And does the affect loop run in that mode (it needs `G`,
   hence candidates)?
2. **Ownership**: since `Engine<'m, M>` cannot be stored next to its model, choose between (a) an
   owning wrapper that constructs an engine per cycle, (b) `Box::leak`/`'static` model, (c) an
   engine that owns the model (a fork of `Engine`). This determines tool latency and flush cadence.
3. **Does the teacher see `q_t`?** `query_belief` and `alpha_a()` leak hidden state; §8 flags it.
   Decide: full belief, coarse summary, or audit-only.
4. **Where does taught reward enter?** Options visible in code: (i) reward is an *observation* that
   `A` learns (Lesson L style — works today, needs no `C` write); (ii) `HabitFactor` action habits
   (`reinforce_action_habit`, unused) — a genuine prior over actions; (iii) `C` logits
   (`set_preference_logits`, unused, would hardcode a drive unless `C` itself is learned);
   (iv) precision `γ̄` (`set_expected_precision`, already used by memory).
5. **Who owns precision?** `γ̄` is written both by the loop (`Affect::commit`) and by hosts
   (`EmotionCoupling::set_expected_precision`). Emotion (Prompt 1) and metacognition will both want
   it.
6. **Commit mode for online teaching**: `Immediate` (planner sees learning within the same step
   boundary; slower) vs `Deferred` + explicit `flush` (cheaper, planner stale). The Theorem-8 audits
   are identical either way; behaviour is not.
7. **Resume contract**: is trial-boundary resume enough (as `soul-model` assumes), or must belief +
   RNG + counters resume exactly (requires a new snapshot codec and fixing the `len()` guard)?
8. **Is the metacognition layer's own work inside Theorem 9?** If not, the certified bound no longer
   describes the system, and `CycleWork::within_theorem9_bound` should be read as a property of the
   AIMEE sub-loop only.
9. **Is `Action = usize` with `N_U` frozen at model build the right tool vocabulary** for a 135M
   teacher whose tool set may grow? Growing it requires rebuilding `SparseGenerativeModel` and
   re-deriving priors (evidence restore fails closed on topology mismatch).
10. **Is `Observation = usize` with `N_O` frozen the right channel** for factual content? Someone
    must own the observation codebook (Perception/Text?) and the mapping from teacher text to `o`.
11. **Reward units.** `risk = KL(q(o)‖softmax(C))`, so reward must be expressed in logit units;
    who owns the scalar→logit mapping, and how is it kept from becoming a hardcoded drive?
12. **Does teaching "the baby's own operations" need a second generative model** over operations
    (meta-level), or is it encoded as episodes in `memory` with the AIMEE state as payload?

### Coverage checklist

**Files read fully or nearly fully**

`active_inference/src/{lib.rs, prelude.rs, facade.rs, engine.rs, perceive.rs, learn.rs, affect.rs, emotion_coupling.rs, work.rs, evidence.rs, model.rs}`,
`active_inference/src/model/{types.rs, codec.rs, presets.rs}`, `active_inference/tests/verify.rs`,
`Cargo.toml`, `active_inference/Cargo.toml`, `Todo.md` §12–§13, `src/memory/{evidence.rs, emotion.rs}`
and `src/memory/mod.rs` (header + re-exports).

**Read in substantial part (signatures + key bodies)**

`active_inference/src/model/dirichlet.rs` (~first 400 of 491 lines),
`model/{factor_a..factor_e}.rs` (signatures), `model/factored.rs` (signatures + docs),
`model/sparse_vec.rs` (canonicalization, `argmax`, `sample`, accessors), `predict.rs` (module docs,
`rollout`, `RolloutOptions`, `PolicyRollout`), `efe.rs` (`EfeParts`, `EfeOptions`, `EfeEvaluator`,
`EfeBatch`, `Constants`), `select.rs` (`PolicySelector`, `posterior`, `select`, `action_marginal`,
`argmax_action`, `sample_action`), `candidates.rs` (`BeamConfig`, `CandidateSet`,
`CandidateGenerator::new`, result assembly), `examples/prelinguistic_lessons.rs` (first half),
`src/lib.rs` (~70 %: `SoulModel`, `practice_with`, `decision`, `replay_through`,
`lesson_engine_config`, `engine_config_for`, `engine_snapshot_from`, `reward_world`),
`active_inference/Emotion/src/{engine.rs, state.rs}` (state validation only),
`Documentation/{CHECKPOINTING.md, INTEGRATION.md}` (partial), `src/lib.rs` doctest/doc comments.

**Listed only (signatures / test names)**

`model/sparse_mat.rs`, `model/math.rs`, `model/error.rs`, `tests/c1..c9*.rs` (test names for
`c9_engine`/`facade`), other `Documentation/*.md`, `memory/facade/*` (re-export list only).

**Not found (searched, absent)**

Any passive/no-action API; any serializer or wire format for `EngineSnapshot`; any JSON/RPC/tool
schema; any host-supplied-action entry (the engine always selects); any test of `snapshot` /
`restore_snapshot` in `active_inference/tests`; any production caller of `reinforce_action_habit`,
`set_preference_logits`, `set_habit_logits`, `set_action_habit_logits`; any 1-action `Engine` test;
any `Send`/`Sync` assertion for `Engine`; any reward/RPE/value scalar anywhere in the crate.

**Left unknown**

`candidates.rs` beam/refinement internals beyond the assembly path (score monotonicity, quota
mechanics, merge dominance); `select.rs::softmax_posterior` details and `SelectionOptions` clamping;
`predict.rs` pruning implementation internals; full `model/sparse_mat.rs` invariants; the four-layer
`memory/facade` internals (Prompt 3's job); `Emotion/` internals (Prompt 1's job); whether the test
suites are green today (not run — this study was read-only, no builds).
