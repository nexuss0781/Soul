# API — complete inventory

Every public item in the crate, grouped by surface. Component items are reachable
from the **crate root** (`use active_inference::X`) *and* from their module
(`use active_inference::model::X`). Facade wrappers whose name collides with a
component function live under `facade::`; every other facade item is also at the
root (§2). The facade is additive; nothing is hidden.

Legend: `fn` free function · `T` type/trait · `E` error enum · `R` result alias
· `C` const.

---

## 1. Two entry points

| You want | Use |
|----------|-----|
| Run a full agent | `active_inference::facade::{Aimee, AimeeConfig}` |
| One computation, no agent | `facade::{perceive, predict, evaluate, select, candidates, …}` — or the module functions directly |
| Compose your own loop | the component modules `perceive`, `predict`, `efe`, `select`, `learn`, `candidates` |
| Glob import | `use active_inference::prelude::*;` |
| Continuous affect | `active_inference::continuous::*` (re-export of `emotion_engine`) |

---

## 2. Facade — `active_inference::facade`

### The agent

```rust
pub struct Aimee<'m, M: MutableGenerativeModel> { /* private */ }
```

| Method | Signature (abridged) | Purpose |
|--------|---------------------|---------|
| `new` | `(model: &'m mut M, cfg: AimeeConfig) -> AimeeResult<Self>` | start at the model prior $D$ |
| `with_belief` | `(model, belief: SparseVec, cfg) -> AimeeResult<Self>` | start at a supplied prior |
| `step` | `(&mut self, o: Observation) -> AimeeResult<EngineStep>` | one full Algorithm-1 cycle + telemetry |
| `act` | `(&mut self, o: Observation) -> AimeeResult<Action>` | minimal loop, action only |
| `reset` | `(&mut self)` | restore prior, clear episode evidence/counters |
| `belief` | `(&self) -> &SparseVec` | current filtered $q_t$ |
| `set_belief` | `(&mut self, q: SparseVec) -> AimeeResult<()>` | inject a belief mid-episode |
| `steps` | `(&self) -> u64` | decisions this episode |
| `previous_action` | `(&self) -> Option<Action>` | last action |
| `log_evidence` / `negative_log_evidence` | `(&self) -> Prob` | accumulated evidence / surprise |
| `expected_precision` | `(&self) -> Prob` | $\bar\gamma$ used by the last selection |
| `inferred_precision` | `(&self) -> Prob` | $\hat\gamma$ read back from the continuous substrate |
| `valence` | `(&self) -> Prob` | $\ln\bar\gamma$ |
| `coupling` | `(&self) -> &EmotionCoupling` | affective telemetry, covariance, innovations |
| `learn_likelihood` | `(&mut self, s: &SparseVec, o: Observation) -> AimeeResult<LearningOutcome>` | C7 $A$ update |
| `learn_transition` | `(&mut self, s_prev: &SparseVec, u: Action, s_next: &SparseVec) -> AimeeResult<LearningOutcome>` | C7 $B_u$ update |
| `learn` | `(&mut self, s_prev, u, o, s_next) -> AimeeResult<(LearningOutcome, LearningOutcome)>` | both, in Algorithm-1 order |
| `flush` | `(&mut self) -> AimeeResult<usize>` | commit deferred counts |
| `complete_data_log_likelihood` | `(&self) -> AimeeResult<Prob>` | §G audit quantity |
| `stats` | `(&self) -> &LearningStats` | cumulative learning counters |
| `learner` / `learner_mut` | `(&self, …) -> &Learner<'m, M>` | C7 escape hatch |
| `model` / `model_mut` | `(&self, …) -> &M` | C1 escape hatch (homeostatic factor edits) |
| `footprint` | `(&self) -> ModelFootprint` | structural telemetry |
| `config` | `(&self) -> &EngineConfig` | effective configuration |
| `into_model` | `(self) -> &'m mut M` | release the model |
| `into_engine` | `(self) -> Engine<'m, M>` | drop to the component engine |

`impl Aimee<'m, SparseGenerativeModel>` additionally has
`checkpoint(&self) -> Vec<u8>` (AIWM v1 bytes).

### Configuration

```rust
pub struct AimeeConfig { /* thin wrapper over EngineConfig */ }
```

`new`, `default`, `from_engine_config`, `into_engine_config`, `engine_config`,
`From<EngineConfig>`, `From<AimeeConfig> for EngineConfig`, `validate`.

Builders (each `#[must_use]`, chainable, `Copy`):

| Builder | Field | Constraint |
|---------|-------|-----------|
| `horizon(H)` | planning horizon | `> 0` |
| `beam(K)` | candidate cap | `> 0` |
| `eta(η)` | affective update rate | finite, `≥ 0` |
| `initial_precision(γ₀)` | $\bar\gamma = \hat\gamma$ start | finite, `> 0` |
| `action_rule(rule)` | `Sample { seed }` / `Argmax` | — |
| `efe(options)` | C4 options | `EfeOptions` |
| `first_action_quota(q)` | per-action candidate quota | `q · n_actions ≤ K`, `0` disables |
| `coupling(cfg)` | `CouplingConfig` | `0 < floor ≤ cap`, finite |
| `learning(cfg)` | `LearningConfig` | `LearningConfig::validate` |

Readers: `get_horizon()`, `get_beam()`.

### Unified error

```rust
pub type AimeeResult<T> = Result<T, AimeeError>;

pub enum AimeeError {
    Model(ModelError), Perception(PerceptionError), Prediction(PredictionError),
    Efe(EfeError), Selection(SelectionError), Affect(AffectError),
    Coupling(CouplingError), Learning(LearningError), Candidate(CandidateError),
    Engine(EngineError), Agent(AgentError), Emotion(emotion_engine::Error),
}
```

`Display`, `std::error::Error::source`, and `From<…>` for all twelve inner errors.
See [ERRORS.md](ERRORS.md).

### Stateless wrappers

| Facade fn | Delegates to | Returns |
|-----------|-------------|---------|
| `perceive(model, q_prev, u, o)` | `perceive::filter` | `SparseVec` |
| `perceive_initial(model, q_prior, o)` | `perceive::filter_initial` | `SparseVec` |
| `predict(model, q0, π)` | `predict::rollout` | `Vec<SparseVec>` |
| `predict_full(model, q0, π, opts)` | `predict::rollout_with` | `PolicyRollout` |
| `predict_observation(model, q)` | `predict::predict_observation` | `SparseVec` |
| `evaluate(model, marginals)` | `efe::evaluate` | `EfeParts` |
| `evaluate_policy(model, q0, π, opts)` | `efe::evaluate_policy` | `PolicyEfe` |
| `evaluate_policies(model, q0, Π, opts)` | `efe::evaluate_policies` | `EfeBatch` |
| `select(model, Π, γs, g, habit)` | `select::select` | `(PolicyPosterior, SparseVec)` |
| `candidates(model, q0, H, K)` | `candidates::candidates` | `Vec<Policy>` |
| `generate_candidates(model, q0, cfg)` | `candidates::generate_candidates` | `CandidateSet` |
| `affective_charge(g, habit, γ̂, γ̄)` | `Affect::with_precisions(…).charge` | `Prob` |
| `charge_bound(g, γ̂, γ̄)` | `affect::charge_bound` | `Prob` |
| `checkpoint_model(&SparseGenerativeModel)` | `to_bytes` | `Vec<u8>` |
| `restore_model(&[u8])` | `from_bytes` | `SparseGenerativeModel` |
| `checkpoint_model_to(model, w)` | `write_to` | `()` |
| `restore_model_from(r)` | `read_from` | `SparseGenerativeModel` |

Root re-exports of facade items: `Aimee`, `AimeeConfig`, `AimeeError`,
`AimeeResult`, plus the facade-only names `perceive_initial`, `predict_full`,
`affective_charge`, `checkpoint_model`, `checkpoint_model_to`, `restore_model`,
`restore_model_from`. Eight wrappers share a name with a component function and
therefore live only under `facade::` (`perceive`, `predict`, `evaluate`,
`evaluate_policy`, `evaluate_policies`, `select`, `candidates`,
`generate_candidates`, `predict_observation`, `charge_bound`).

Signature equivalence: each wrapper's parameters match its delegate exactly, so
you can swap `facade::perceive` for `perceive::filter` with no other change. This
is asserted by `tests/facade.rs`.

**Name collision policy.** Ten wrappers share a name with a component function
(`perceive`, `predict`, `select`, `evaluate`, `evaluate_policy`, `evaluate_policies`,
`candidates`, `generate_candidates`, `predict_observation`, `charge_bound`). The
crate root re-exports the component versions; the facade versions live only under
`facade::`. The agent types and every non-colliding wrapper are re-exported at the
root. This keeps `prelude` glob-importable with no ambiguity — see
[FACADE.md](FACADE.md#naming-facade-vs-crate-root).

---

## 3. C1 — `active_inference::model`

### Traits

```rust
pub trait GenerativeModel {
    fn likelihood(&self) -> &SparseMat;                     // A: p(o|s)
    fn transition(&self, u: Action) -> &SparseMat;          // B_u (panics if u out of range)
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat>;
    fn preference_ref(&self) -> &SparseVec;                 // p*(o) = softmax(C)
    fn preference_logits(&self) -> &[Prob];                 // C
    fn log_preferences(&self) -> &[Prob];                   // ln p*(o)
    fn initial_ref(&self) -> &SparseVec;                    // D
    fn habit_ref(&self) -> &SparseVec;                      // softmax(E) over catalog
    fn habit_logits(&self) -> &[Prob];                      // E_π
    fn log_habits(&self) -> &[Prob];
    fn action_habit_log_probs(&self) -> &[Prob];            // ln p_U(u)
    fn state_entropies(&self) -> &[Prob];                   // H[p(o|s)]
    fn n_states(&self) -> usize;  fn n_observations(&self) -> usize;
    fn n_actions(&self) -> usize; fn n_policies(&self) -> usize;
    // provided:
    fn preference(&self) -> SparseVec; fn initial(&self) -> SparseVec;
    fn habit(&self) -> SparseVec;      fn support_scale(&self) -> usize;
}
// also implemented for &T, so &dyn GenerativeModel and &&M both satisfy bounds

pub trait MutableGenerativeModel: GenerativeModel {
    fn set_likelihood_row(&mut self, s: State, entries: Vec<(Observation, Prob)>) -> ModelResult<()>;
    // …transition-row setters, factor replacement, etc.
}
```

### World model

`SparseGenerativeModel` — `new(a, b, c, d, e)`, `footprint()`, all factor
accessors (`factor_a()` … `factor_e()`), `to_bytes` / `from_bytes` /
`write_to` / `read_from`, `Clone`, `PartialEq`, `Debug`.

`GenerativeModelBuilder` — fluent construction of a validated model.

`ModelFootprint { n_states, n_observations, n_actions, n_policies,
max_degree_a, max_degree_b, nnz_a, nnz_b, nnz_d }` + `support_scale()`,
`max_degree()`.

### Factors

| Type | Constructor highlights | Key methods |
|------|------------------------|-------------|
| `LikelihoodFactor` | `uniform`, `from_rows` | `rows`, `row`, `prob`, `entropies`, `expected_information_gain`, `risk`, `free_energy` (→ `VfeReport`) |
| `TransitionFactor` | `from_action_rows`, `stationary_identity` | `kernels`, `kernel(u)`, `rollout` helpers |
| `PreferenceFactor` | `uniform`, `goal_seeking(n, goal, +w, −w)` | `logits`, `preference`, `risk(q_o)`, `pragmatic(q_o)` |
| `InitialStateFactor` | `point_mass`, `uniform` | `distribution` |
| `HabitFactor` | `uniform(n_policies, n_actions)` | `policy_logits`, `action_logits` |

### Value types

- `SparseVec` (dimension, support, mass): `new`, `with_tolerance`,
  `new_canonical`, `from_pairs`, `from_unnormalized_pairs`, `from_dense`,
  `from_unnormalized_dense`, `from_logits`, `point_mass`, `uniform`;
  accessors `dimension`, `support`, `mass`, `nnz`, `len`, `is_empty`, `iter`,
  `prob`, `try_prob`, `log_prob`, `to_dense`, `argmax`, `entropy`;
  metrics `kl_divergence(_with_log_probs)`, `cross_entropy(_with_log_probs)`,
  `expectation_dense`, `l1_distance`, `linf_distance`, `total_variation`;
  sampling `sample(u01)`.
- `SparseMat` (bounded-degree row-stochastic): `new`, `from_rows`,
  `with_tolerance`, `identity`; `n_sources`, `n_targets`, `max_degree`,
  `observed_max_degree`, `nnz`, `rows`, `row`, `try_row`, `col`, `try_col`,
  `prob`, `row_entropies`, `row_entropy`, `push_forward`, `bayesian_update`,
  `set_row`, `set_rows_batch`.
- `SparseDirichlet`: `new`, `from_template`, `uniform_on_support`,
  `uniform_full`, `try_row`, `row_concentration_sum`, `expected_log_probs_row`,
  `normalized_row`, `to_sparse_mat`, `accumulate_point_target`,
  `accumulate_transition`, `accumulate_transition_dense`.
- `FactoredSpace`: `new`, `n_factors`, `cardinalities`, `strides`,
  `total_cardinality`, `encode`, `decode`, `marginalize`,
  `kronecker_distributions`, `kronecker_logits`; free `kronecker_sparse_mats`.
- `Policy`: `new`, `new_checked`, `validate(n_actions)`, `steps`, `horizon`,
  `is_empty`, `first_action`, `AsRef<[Action]>`.
- Aliases: `Prob = f64`, `Action = State = Observation = usize`.
- `VfeReport` from `LikelihoodFactor` free-energy evaluation (Theorem 1).

### Math primitives (module-level, also at root)

`logsumexp`, `softmax`, `log_softmax`, `validate_finite_slice`,
`validate_and_normalize_simplex`, `normalize_weights_in_place`,
`shannon_entropy_masses`, `digamma`, `crc32_ieee`;
consts `DEFAULT_SIMPLEX_TOLERANCE`, `STRICT_SIMPLEX_TOLERANCE`,
`IDEMPOTENT_SIMPLEX_BAND`.

### Presets

| Function | Signature | Notes |
|----------|-----------|-------|
| `line_world` | `(n_states, goal_state, noise, start_state) -> ModelResult<SparseGenerativeModel>` | 2 actions, clamped; `noise ∈ [0,1)` |
| `epistemic_foraging_world` | `(accuracy) -> ModelResult<SparseGenerativeModel>` | 4 states, `FactoredSpace [2,2]`; `accuracy ∈ (0.5,1)` |
| `grid_2d_world` | `(rows, cols, goal:(y,x), start:(y,x), obs_noise) -> ModelResult<(FactoredSpace, SparseGenerativeModel)>` | Von Neumann grid |
| `ergodic_chain_world` | `(n_states, drift_prob, emission_accuracy) -> ModelResult<SparseGenerativeModel>` | ring; both `∈ [0,1]` |

---

## 4. C2 — `active_inference::perceive`

```rust
fn predict_step<M>(model: &M, q_prev: &SparseVec, u: Action) -> PerceptionResult<SparseVec>
fn filter_step<M>(model: &M, q_prev: &SparseVec, u: Action, o: Observation) -> PerceptionResult<FilterStep>
fn filter<M>(model: &M, q_prev: &SparseVec, u: Action, o: Observation) -> PerceptionResult<SparseVec>
fn filter_initial_step<M>(model: &M, q_prior: &SparseVec, o: Observation) -> PerceptionResult<FilterStep>
fn filter_initial<M>(model: &M, q_prior: &SparseVec, o: Observation) -> PerceptionResult<SparseVec>
```

`FilterStep { predicted, posterior, log_evidence }` · `OnlineFilter` stateful
runtime (`start`, `step`, `belief`, `observations`, `log_evidence`).
`PerceptionError::{Model, NotStarted, AlreadyStarted}`.

---

## 5. C3 — `active_inference::predict`

```rust
fn rollout<M>(model, q0, π) -> PredictionResult<Vec<SparseVec>>
fn rollout_with<M>(model, q0, π, &RolloutOptions) -> PredictionResult<PolicyRollout>
fn rollout_fold<M, B, F>(model, q0, π, init: B, f: F) -> PredictionResult<B>   // O(N_S) space
fn rollout_iter<'a, M>(model, q0, π) -> PredictionResult<RolloutIter<'a, M>>   // lazy
fn rollout_batch<M>(model, q0, &[Policy], &RolloutOptions) -> PredictionResult<RolloutBatch>
fn rollout_batch_parallel<M: Sync>(model, q0, &[Policy], &RolloutOptions, threads: usize) -> PredictionResult<RolloutBatch>
fn predict_observation<M>(model, &SparseVec) -> PredictionResult<SparseVec>
fn predict_observations<M>(model, &[SparseVec]) -> PredictionResult<Vec<SparseVec>>
fn prune_support(q: SparseVec, threshold: Prob) -> PredictionResult<(SparseVec, Prob)>  // δ = removed mass
```

`RolloutOptions`: `exact()` (default; predicts observations), `states_only()`,
`with_observations(bool)`, `with_prune_threshold(ε)`.
`PolicyRollout`: `states`, `observation(τ)`, `terminal_state`, `state_entropies`,
`support_sizes`, `certified_tv_bound`, `is_exact`.
`RolloutCursor` (beam hook), `RolloutBatch`, `BatchStats`.
`PredictionError::{Model, EmptyPolicySet, InvalidPruneThreshold, WorkerPanicked}`.

---

## 6. C4 — `active_inference::efe`

```rust
fn evaluate<M>(model, marginals: &[SparseVec]) -> EfeResult<EfeParts>
fn evaluate_marginal<M>(model, q_s) -> EfeResult<EfeStep>
fn evaluate_policy<M>(model, q0, π, &EfeOptions) -> EfeResult<PolicyEfe>
fn evaluate_rollout<M>(model, &PolicyRollout, &EfeOptions) -> EfeResult<PolicyEfe>
fn evaluate_policies<M>(model, q0, &[Policy], &EfeOptions) -> EfeResult<EfeBatch>
fn evaluate_policies_parallel<M: Sync>(model, q0, &[Policy], &EfeOptions, threads: usize) -> EfeResult<EfeBatch>
fn entropy_continuity_bound(delta: Prob, alphabet: usize) -> EfeResult<Prob>
```

`EfeParts { risk, ambiguity, pragmatic, epistemic, total }` with
`ZERO`, `identity_residual()`, `Add`/`AddAssign`.
`EfeOptions::exact()` + `with_discount(λ)`, `with_weights(risk, ambiguity)`,
`with_identity_audit(bool)`, `with_prune_threshold(ε)`.
`PolicyEfe { policy, parts, g, steps, error_bound }` + `horizon`,
`expected_free_energy`, `step(τ)`, `g_per_step`, `max_identity_residual`,
`is_exact`, `lower_bound`, `upper_bound`.
`EfeBatch` + `len`, `is_empty`, `g_values`, `argmin`, `ranking`,
`is_argmin_certified`, `error_bounds`.
`EfeEvaluator` (reusable, streaming), `EfeAccumulator` (prefix folding),
`EfeStep`, `EfeBatchStats`.
`EfeError::{Model, EmptyPolicySet, InvalidOption, WorkerPanicked, …}`.

**Key identities** you may assert (both are tested):
`total == risk + ambiguity` and `total ≈ −pragmatic − epistemic`
(`identity_residual()` < 1e-12).

---

## 7. C5 — `active_inference::select`

```rust
fn select<M>(model, Π: &[Policy], gammas: &[Prob], g: &[Prob], habit_logits: &[Prob])
    -> SelectionResult<(PolicyPosterior, SparseVec)>
fn select_catalog<M>(model, Π, gammas, g, habit: &SparseVec)
    -> SelectionResult<(SparseVec, Vec<Prob>)>
fn habit_threshold(g: &[Prob], habit_logits: &[Prob]) -> SelectionResult<Prob>
```

`PolicyPosterior { gamma, candidates, g, habit, logits, mass, expected_g, entropy }`
+ `argmax`, `argmax_is_argmin_of_g`, `satisfies_theorem_5`, `concentration_bound_holds`.
`PolicySelector` (reusable) with `posterior`, `posteriors`, `action_marginal`,
`select`, `report`, `argmax_action`, `sample_policy`, `sample_action`,
`with_options`; `SelectionOptions::exact()` / `with_max_gamma(γ)`,
`SelectionReport`.
`SelectionError::{EmptyPolicySet, DimensionMismatch, InconsistentLengths, NonFinite, …}`.

---

## 8. C6 — `active_inference::affect` + `emotion_coupling`

```rust
// discrete
Affect::new(γ₀) | Affect::with_precisions(γ̄, γ̂)
  .charge(g, habit_logits)      -> AffectResult<Prob>          // AC, Theorem 6
  .commit(η, ac)                -> AffectResult<Prob>          // new valence
  .update(η, g, habit_logits)   -> AffectResult<Prob>          // charge+commit
  .set_inferred(γ̂)              -> AffectResult<()>
  .satisfies_sign_lemma(g, habit) -> AffectResult<bool>
  .expected_precision() / .inferred_precision() / .valence()
fn charge_bound(g, γ̂, γ̄) -> AffectResult<Prob>                 // Popoviciu–Lipschitz
ExpectedPrecision::new(γ) · ValenceDirection

// bridge
EmotionCoupling::new(affect, ModelParams, CouplingConfig)
EmotionCoupling::with_default_dynamics(affect)
  .step(η, g, habit_logits) -> CouplingResult<CouplingOutcome>
  .expected_precision() / .inferred_precision() / .valence() / .affect() / .continuous()
fn default_affective_params() -> ModelParams
```

`CouplingConfig { dt, valence_gain, measurement_noise, precision_scale,
precision_floor, precision_cap }` · `CouplingOutcome { valence, charge,
expected_precision, inferred_precision, continuous_state, continuous_cov,
innovation_z, log_likelihood }`.
`AffectError::{NonFinite, NegativeEta, InconsistentLengths, InvalidPrecision, …}`,
`CouplingError::{Config, Emotion, …}`.

---

## 9. C7 — `active_inference::learn`

```rust
Learner::new(model) | Learner::with_config(model, LearningConfig)
  .update_likelihood(&q_t, o)          -> LearningResult<LearningOutcome>
  .update_transition(&q_prev, u, &q_t) -> LearningResult<LearningOutcome>
  .observe(&q_prev, u, o, &q_t)        -> LearningResult<(LearningOutcome, LearningOutcome)>
  .flush()                             -> LearningResult<usize>
  .complete_data_log_likelihood()      -> LearningResult<Prob>
  .model() / .model_mut() / .into_model()
  .stats() / .alpha_a() / .alpha_b()
```

`LearningOutcome { log_ascent_delta, predictive_log_likelihood,
novel_target_mass, off_support_mass, … }`.
`LearningStats { likelihood_updates, transition_updates, cumulative_log_ascent,
cumulative_predictive_log_likelihood, off_support_events, novel_target_events }`
+ `topology_clean()`.
`LearningConfig { prior, commit, … }`, `PriorSpec::{Flat, Centered{scale}}`,
`CommitMode::{Immediate, Deferred}`.
`LearningError::{Model, Concentration, DimensionMismatch, …}`.

---

## 10. C8 — `active_inference::candidates`

```rust
fn candidates<M>(model, q0, horizon, beam) -> CandidateResult<Vec<Policy>>
fn generate_candidates<M>(model, q0, BeamConfig) -> CandidateResult<CandidateSet>
fn shift_policies(&[Policy], n_actions) -> CandidateResult<Vec<Policy>>
enumerate_policies(n_actions, horizon) -> Vec<Policy>      // engine module
```

`BeamConfig::new(H, K)` + `with_efe_options`, `with_score_mode`, `with_first_action_quota`,
`with_merge_equivalent`, `with_refine_budget`, `with_threads`.
`CandidateSet` (fields `policies`, `evaluations`, `habit_logits`, `scores`,
`certificate`, `stats`) + `len`, `is_empty`, `g_values`, `best`,
`best_evaluation`, `first_actions`, `into_policies`.
`OptimalityCertificate`, `BeamStats`, `ScoreMode`.
`CandidateError::{ZeroHorizon, ZeroBeam, NoActions, …}`.

---

## 11. C9 — `active_inference::engine`

```rust
Engine::new(&mut model, EngineConfig) -> EngineResult<Self>
Engine::with_belief(&mut model, SparseVec, EngineConfig) -> EngineResult<Self>
  .step(o) -> EngineResult<EngineStep>
  .reset() / .belief() / .set_belief(q) / .steps() / .previous_action()
  .log_evidence() / .negative_log_evidence()
  .expected_precision() / .inferred_precision() / .valence()
  .coupling() / .config()
  .learn_likelihood / .learn_transition / .flush / .complete_data_log_likelihood
  .learner() / .learner_mut() / .model() / .into_model() / .stats()
```

`EngineStep { step, action, belief, policies, g, parts, posterior,
action_marginal, expected_precision, inferred_precision, valence, charge,
learning: StepLearning, work: CycleWork, log_evidence, negative_log_evidence }`.

`EngineConfig { horizon, beam, eta, initial_precision, coupling, learning,
action_rule, efe, first_action_quota }` + `validate()`.
`ActionRule::{Sample { seed }, Argmax}`, `DEFAULT_ACTION_SEED`.
`StepLearning { likelihood, transition: Option<…> }`.
`EngineError` (wraps all component errors), `AgentError`.
Legacy: `EmotionAgent`, `EmotionAgentConfig`, `StepReport` (kept for compatibility).

---

## 12. Theorem 9 accounting — `active_inference::work`

```rust
fn footprint_of<M>(&M) -> ModelFootprint
fn theorem9_bound(&ModelFootprint, beam, horizon, refine_budget, seed_steps: u64) -> u64
fn child_step_bound(&ModelFootprint) -> u64
CycleWork { footprint, footprint_entries, filter_entries, beam_steps, seed_steps,
            beam_entries, learn_events, learn_entries, select_entries,
            candidates, beam, horizon, refine_budget }
  .theorem9_bound() .within_theorem9_bound() .total_entries() .latency_bound_seconds(τ)
```

---

## 13. Continuous substrate — `active_inference::continuous`

Re-export of `emotion_engine` v0.2.0:

```rust
Engine::new(ModelParams) -> Result<Engine>
  .process(Record) -> Result<Option<Reading>>
  .process_detailed(Record) -> Result<StepOutcome>
  .process_optional_observation(..) / .process_simultaneous_observations(..)
  .process_frame(..) / .process_batch_atomic(..)

Record::set_input(tau, Vec2) | Record::observe(tau, y, h, r) | Record::read(tau)
Reading { tau, m: Vec2, p: Mat2 }
```

Also: `GaussianState`, `PredictiveDistribution`, `Spectral`, `Transition`,
`Tolerance`, `Mat2`, `Vec2`, `adapter::{observe_with_offset, remove_offset}`,
`estimation::{predict_step, assimilate, observe_update}`,
`sqrt_filter::{SquareRootEngine, sqrt_predict_step, sqrt_assimilate}`,
`equilibrium::{equilibrium_point, stationary_covariance}`,
`diagnostics::{InnovationDiagnostics, NumericalDiagnostics}`,
`calibration::{calibrate, parameter_recovery_study, simulate_observation_stream,
FactorParams, CoordinateTransform, minimize, calibration_log_likelihood}`.

See [EMOTION.md](EMOTION.md).

---

## 14. Prelude

```rust
use active_inference::prelude::*;
// Affect, BeamConfig, CandidateGenerator, CandidateSet, EfeOptions, EfeParts,
// EmotionCoupling, ActionRule, Engine, EngineConfig, EngineStep,
// Aimee, AimeeConfig, AimeeError, AimeeResult,
// Learner, LearningConfig,
// Action, GenerativeModel, MutableGenerativeModel, Observation, Policy, Prob,
// SparseGenerativeModel, SparseVec, State, line_world,
// OnlineFilter, PolicyPosterior, PolicySelector
```
