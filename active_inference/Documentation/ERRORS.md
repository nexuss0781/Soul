# ERRORS — the complete error algebra

AIMEE has no untyped failure path: every component owns an exhaustive error enum,
every enum implements `Display` + `std::error::Error` (+ `source`), and the facade
unifies all of them into `AimeeError`. There are no `unwrap`s on the public path
and no stringly-typed failures.

---

## 1. The layer cake

```text
ModelError                     C1 — 18 variants (bounds, simplex, degree, codec)
 ├── PerceptionError            C2 — +NotStarted, AlreadyStarted
 ├── PredictionError            C3 — +EmptyPolicySet, InvalidPruneThreshold, WorkerPanicked
 ├── EfeError                   C4 — +Prediction, +9 more
 ├── SelectionError            C5 — 6 variants
 ├── AffectError               C6 — 5 variants
 ├── CouplingError             C6 bridge — Affect | Config | Emotion
 ├── LearningError             C7 — 7 variants
 └── CandidateError            C8 — +Efe (nested EfeError)

EngineError                    C9 — wraps C1,C2,C5,C6,C7,C8 (via their enums)
AgentError                     C9 legacy — wraps C2,C4,C5,C6,C1

AimeeError                     facade — wraps all 11 above + emotion_engine::Error
```

`AimeeResult<T> = Result<T, AimeeError>`.

Each inner error is reachable two ways:

```rust
use active_inference::facade::AimeeError;

let err: AimeeError = something()?;
if let AimeeError::Perception(inner) = &err {
    // typed, matchable
}
assert!(std::error::Error::source(&err).is_some());   // &dyn Error for anyhow/log
```

---

## 2. `AimeeError` (facade)

| Variant | Wraps | Phase | Typical cause |
|---------|-------|-------|---------------|
| `Model(ModelError)` | C1 | any | bad dimensions, simplex violation, codec corruption |
| `Perception(PerceptionError)` | C2 | PERCEIVE | impossible/out-of-range observation, zero evidence, filter misuse |
| `Prediction(PredictionError)` | C3 | PREDICT | invalid policy, bad prune threshold, empty set, worker panic |
| `Efe(EfeError)` | C4 | EVALUATE | malformed marginals, invalid option, dimension mismatch |
| `Selection(SelectionError)` | C5 | SELECT | empty candidates, negative precision, length mismatch |
| `Affect(AffectError)` | C6 | EMOTE | non-finite/negative precision, length mismatch |
| `Coupling(CouplingError)` | C6 bridge | EMOTE | invalid coupling config, continuous-engine failure |
| `Learning(LearningError)` | C7 | LEARN | non-positive concentration, OOB observation/action, zero mass |
| `Candidate(CandidateError)` | C8 | CANDIDATES | zero horizon/beam, quota infeasible, seed mismatch |
| `Engine(EngineError)` | C9 | any | orchestration failure (usually a re-wrap) |
| `Agent(AgentError)` | C9 legacy | any | legacy `EmotionAgent` path |
| `Emotion(emotion_engine::Error)` | continuous | EMOTE | continuous SDE/parameter failure |

`Display` renders `aimee <phase>: <inner>`; `source()` returns the inner error.

---

## 3. Per-component variants

### `ModelError` (C1, 18)

`ZeroDimension`, `DimensionMismatch`, `IndexOutOfBounds`, `DuplicateOrUnsortedSupport`,
`NonFiniteValue`, `NegativeProbability`, `InvalidConcentration`, `SimplexViolation`,
`ZeroMass`, `DegreeBoundExceeded`, `InvalidMaxDegree`, `EmptyPolicy`,
`ZeroLikelihoodEvidence`, `SupportMismatch`, `InvalidSampleUniform`,
`MissingBuilderField`, `FactoredCardinalityOverflow`, `CodecError`.

Notable semantics:
- `SimplexViolation { sum, tolerance }` — a distribution did not sum to 1 within
  the documented tolerance. Never silently renormalised on typed constructors.
- `ZeroLikelihoodEvidence` — the observation was *impossible* under the current
  model. The filter refuses to fabricate a posterior (deliberate: §13.2 of
  `paper.md`). Host response: treat as a model/data mismatch, re-learn.
- `CodecError` — `AIWM` frame corrupt (CRC, length, trailing bytes).

### `PerceptionError` (C2)

`Model`, `NotStarted` (`step` before `start`), `AlreadyStarted`
(`start` called twice).

### `PredictionError` (C3)

`Model`, `EmptyPolicySet`, `InvalidPruneThreshold` (must be finite, `[0,1)`),
`WorkerPanicked` (a scoped thread panicked in a `*_parallel` call).

### `EfeError` (C4, 11)

`Model`, `Prediction`, `EmptyHorizon`, `EmptyPolicySet`, `DimensionMismatch`,
`InconsistentModel`, `InvalidOption`, `NonFinite`, `StepOutOfOrder`,
`MalformedRollout`, `WorkerPanicked`.

`MalformedRollout` fires when a `PolicyRollout` was produced under different
options/model than the evaluator expects — always a programming error, never
data-driven.

### `SelectionError` (C5)

`Model`, `EmptyPolicySet`, `NegativePrecision`, `NonFinite`,
`InconsistentLengths` (g vs habit vs candidates), `DimensionMismatch`.

### `AffectError` (C6)

`NonFinite { quantity, value }`, `NonPositivePrecision { gamma }`,
`NegativeEta { eta }`, `InconsistentLengths { g, habit }`, `Model`.

### `CouplingError` (C6 bridge)

`Affect(AffectError)`, `Config(&'static str)` (bad `CouplingConfig`),
`Emotion(String)` (continuous engine).

### `LearningError` (C7)

`NonPositive`, `DimensionMismatch`, `ObservationOutOfBounds`,
`ActionOutOfBounds`, `ZeroMassBelief`, `NonFiniteMass`, `Model`.

### `CandidateError` (C8)

`ZeroHorizon`, `ZeroBeam`, `NoActions`, `InvalidOption`, `QuotaInfeasible`
(`quota·n_actions > K`), `SeedHorizonMismatch`, `Model`, `Efe`.

### `EngineError` (C9)

`Perception`, `Candidates`, `Selection`, `Affect`, `Coupling`, `Learning`,
`Model` — a straight re-wrap so the engine's phases stay typed.

`AgentError` (legacy `EmotionAgent`): `Perception`, `Efe`, `Selection`,
`Coupling`, `Affect`, `Model`.

---

## 4. Which call rejects what

| Call | Rejects | Error |
|------|---------|-------|
| `SparseVec::new(dim, support, mass)` | unsorted/duplicate support, bad sums | `ModelError` |
| `SparseVec::new_canonical(..)` | same, with canonical tolerance | `ModelError` |
| `SparseVec::prob(i)` | — (returns `0.0` off-support) | — |
| `SparseVec::try_prob(i)` | `i >= dim` | `ModelError::IndexOutOfBounds` |
| `SparseVec::sample(u)` | `u ∉ [0,1)` | `ModelError::InvalidSampleUniform` |
| `Policy::new(steps)` | empty | `ModelError::EmptyPolicy` |
| `Policy::new_checked(steps, n)` / `validate(n)` | action `>= n` | `ModelError::IndexOutOfBounds` |
| `model.transition(u)` | `u >= n_actions` | **panics** (documented) — use `try_transition` |
| `filter(.., obs)` | obs OOB, dim mismatch, zero evidence | `PerceptionError::Model` |
| `rollout(.., π)` | π action OOB, q0 dim | `PredictionError::Model` |
| `prune_support(q, ε)` | `ε ∉ [0,1)` or non-finite | `PredictionError::InvalidPruneThreshold` |
| `evaluate(model, marginals)` | empty marginals, dim mismatch | `EfeError::EmptyHorizon` / `DimensionMismatch` |
| `evaluate_policy(..)` | action OOB in π | `EfeError::Model` / `Prediction` |
| `select(model, [], ..)` | empty candidate set / gammas | `SelectionError::EmptyPolicySet` |
| `select(.., γs, g, habit)` | `γ < 0`, length mismatch | `SelectionError::NegativePrecision` / `InconsistentLengths` |
| `Affect::new(γ)` | `γ ≤ 0`, non-finite | `AffectError::NonPositivePrecision` / `NonFinite` |
| `Affect::commit(η, ac)` | `η < 0`, non-finite | `AffectError::NegativeEta` / `NonFinite` |
| `EmotionCoupling::new(..)` | bad `CouplingConfig` | `CouplingError::Config` |
| `Learner::update_likelihood(&q, o)` | `o` OOB, empty/zero-mass `q` | `LearningError::ObservationOutOfBounds` / `ZeroMassBelief` |
| `Learner::update_transition(&q, u, &q')` | `u` OOB, zero mass | `LearningError::ActionOutOfBounds` / `ZeroMassBelief` |
| `BeamConfig::new(0, K)` / `(H, 0)` | zero horizon/beam | `CandidateError::ZeroHorizon` / `ZeroBeam` |
| `BeamConfig::with_first_action_quota(q)` | `q·n_actions > K` | `CandidateError::QuotaInfeasible` |
| `Engine::new/with_belief` | any config error, belief dim | `EngineError` |
| `Engine::set_belief(q)` | `q.dim() != n_states` | `EngineError::Model(DimensionMismatch)` |
| `SparseGenerativeModel::from_bytes` | CRC/length/trailing/row invalid | `ModelError::CodecError` |
| `restore_model(&[…])` (facade) | as above | `AimeeError::Model` |

Only one **documented panic** exists on a hot path: `GenerativeModel::transition`
for an out-of-range action, which the trait documents and which has a fallible
sibling `try_transition`. All engine/component code uses `try_transition`.

---

## 5. Commit semantics

`Aimee::step` is **not** a distributed transaction. What is guaranteed:

| Phase | Failure effect on agent state |
|-------|------------------------------|
| PERCEIVE (C2) | nothing committed: belief, evidence, counter, previous action unchanged |
| CANDIDATES / PREDICT / EVALUATE (C8/C3/C4) | nothing committed (planning is pure) |
| EMOTE (C6) | may have advanced the continuous engine and the discrete affect |
| SELECT (C5) | pure; nothing committed (affect may already have advanced) |
| ACT | pure |
| LEARN (C7) | may have committed the transition event before a likelihood failure |
| ACCOUNT (C1 footprint) | infallible |

**Practical rule:** filter/plan failures are safe to retry; a late (EMOTE/LEARN)
failure is *not* automatically retry-safe. Inspect
`agent.expected_precision()`, `agent.stats()`, and `agent.belief()` to see how far
it got, or rebuild the agent from a checkpointed model + `with_belief`.

`Aimee::step` commits `belief`, `previous_action`, `log_evidence`, and `steps`
only after the whole cycle succeeds.

---

## 6. Recovery recipes

| Error | Host action |
|-------|-------------|
| `PerceptionError::Model(ZeroLikelihoodEvidence)` | observation contradicts the model: log, re-learn or widen likelihood support, resample the frame |
| `PerceptionError::Model(IndexOutOfBounds)` | encoder bug: clamp/validate observation indices at the boundary |
| `PredictionError::Model` | candidate generator produced an out-of-range action: assert `BeamConfig` against `n_actions` |
| `EfeError::EmptyHorizon` | empty marginal list: skipped a roll-out step |
| `SelectionError::NegativePrecision` | `γ` went negative: the affect update diverged; re-clamp via `CouplingConfig` floor/cap |
| `AffectError::NonFinite` | upstream `G` was NaN/∞: check for degenerate preferences (`C` all-equal is fine; `C` = ±∞ is not) |
| `LearningError::ZeroMassBelief` | belief collapsed off the target's sources: increase `SparseVec` tolerance or re-seed the prior |
| `CandidateError::QuotaInfeasible` | lower `first_action_quota` or raise `beam` |
| `ModelError::DegreeBoundExceeded` | the data needs a wider row: rebuild the factor with a larger `max_degree` |
| `ModelError::CodecError` | reject the checkpoint: fall back to the last known-good bytes |
| `Emotion(String)` | continuous substrate refused the record: validate `tau` monotonicity and `r > 0` |

---

## 7. Diagnostics you can assert in production

```rust
// Every step is internally consistent.
assert_eq!(step.negative_log_evidence, -step.log_evidence);
assert!(step.work.within_theorem9_bound());
assert!((step.posterior.iter().sum::<f64>() - 1.0).abs() < 1e-12);
assert!((step.action_marginal.iter().sum::<f64>() - 1.0).abs() < 1e-12);
assert!(step.learning.likelihood.log_ascent_delta >= -1e-12);   // Theorem 8
assert!(step.parts.iter().all(|p| p.total >= 0.0 && p.risk >= 0.0 && p.ambiguity >= 0.0));
assert!(step.expected_precision > 0.0 && step.inferred_precision > 0.0);
```

Every assertion above is a theorem consequence, not an implementation detail, so
a violation means either a bug or numerical catastrophe — never "normal
variation". `tests/verify.rs` and `tests/c9_engine.rs` assert all of them.
