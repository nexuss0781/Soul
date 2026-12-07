# Architecture — end to end

AIMEE is a **closed-loop active-inference agent core**. This page is the complete
structural map: what each component does, what it is allowed to touch, and how
data flows through one decision cycle.

---

## 1. The one diagram that matters

```text
                              ┌──────────────────────────────────────┐
                              │  C1 GenerativeModel  (A, B, C, D, E) │
                              │  sparse · O(n) · validated simplex   │
                              └───────────────┬──────────────────────┘
                                              │ read-only everywhere
        o_t                                   │
         │                                    ▼
         │        ┌────────────────────────────────────────────┐
         ├───────▶│ C2 perceive   q_t ∝ p(o_t|s)·B_{a_{t-1}} q  │  Eq. (1), Thm 1–2
         │        └───────────────┬────────────────────────────┘
         │                        │ q_t
         │                        ▼
         │        ┌────────────────────────────────────────────┐
         │        │ C8 candidates  beam search, |Π| ≤ K         │  Thm 9 budget
         │        └───────────────┬────────────────────────────┘
         │                        │ Π
         │                        ▼
         │        ┌────────────────────────────────────────────┐
         │        │ C3 predict     q_1..q_H per policy          │  Eq. (2), Thm 3
         │        └───────────────┬────────────────────────────┘
         │                        │ marginals
         │                        ▼
         │        ┌────────────────────────────────────────────┐
         │        │ C4 efe         G(π) = risk + ambiguity      │  Eq. (3), Thm 4
         │        └───────────────┬────────────────────────────┘
         │                        │ G(π)
         │                        ▼
         │        ┌────────────────────────────────────────────┐
         │        │ C6 emotion     AC = E_γ̂[G] − E_γ̄[G]        │  Eq. (6), Thm 6
         │        │                γ̄ ← γ̄·exp(−η·AC)             │  Eq. (7), Thm 7
         │        │                ↕ continuous Kalman substrate │
         │        └───────────────┬────────────────────────────┘
         │                        │ γ̄, γ̂
         │                        ▼
         │        ┌────────────────────────────────────────────┐
         │        │ C5 select      q(π) ∝ exp(E − γG(π))        │  Eq. (5), Thm 5
         │        │                p(a) = Σ_{π₁=a} q(π)         │
         │        └───────────────┬────────────────────────────┘
         │                        │ a_t
         │                        ▼
    ┌────┴─────┐          ┌──────────────────────────┐
    │ ENV      │◀─────────│ C9 Engine  (Algorithm 1) │
    │ (host)   │  a_t     │  orchestrates C1–C8      │
    └────┬─────┘          └──────────┬───────────────┘
         │ o_{t+1}                   │ (q_{t-1}, u, q_t), (q_t, o_t)
         │                          ▼
         │                ┌────────────────────────────────────────┐
         └───────────────▶│ C7 learn   Dirichlet α ← α + q·δ       │  Eq. (8), Thm 8
                          │            A, B refreshed in place     │
                          └────────────────────────────────────────┘
```

Everything above is **one crate**. The only external edge is the host's
environment (observation in, action out) and the optional continuous affective
substrate, which lives in the sibling crate `emotion-engine` and is exposed as
`active_inference::continuous`.

---

## 2. Component contract table

| ID | Component | Public module | Core type | Contract | Complexity | Theorem |
|----|-----------|---------------|-----------|----------|------------|---------|
| C1 | `GenerativeModel` | `model` | `SparseGenerativeModel`, `SparseVec`, `SparseMat` | read-only world model; dyn-compatible, `Send + Sync` | $O(n)$ storage | — |
| C2 | `Perception` | `perceive` | `filter`, `filter_step`, `OnlineFilter` | exact causal posterior $q_t$ | $O(N_S d_B)$/step | Thm 2 |
| C3 | `Prediction` | `predict` | `rollout`, `PolicyRollout`, `RolloutIter` | policy marginals + $q(o\mid\pi)$ | $O(H N_S d)$ | Thm 3 |
| C4 | `ExpectedFreeEnergy` | `efe` | `evaluate`, `EfeEvaluator`, `PolicyEfe` | $G$, risk, ambiguity, pragmatic, epistemic | $O(H N_S d)$ | Thm 4 |
| C5 | `PolicySelection` | `select` | `select`, `PolicySelector`, `PolicyPosterior` | Gibbs posterior + action marginal | $O(K N_U)$ | Thm 5 |
| C6 | `EmotionEngine` | `affect`, `emotion_coupling` | `Affect`, `EmotionCoupling` | charge, valence update, sign lemma | $O(K)$ | Thm 6–7 |
| C7 | `Learner` | `learn` | `Learner`, `LearningOutcome` | Dirichlet $A,B$ updates + ascent audit | $O(N_S d)$/event | Thm 8 |
| C8 | `CandidateGenerator` | `candidates` | `candidates`, `CandidateGenerator`, `CandidateSet` | beam search, $|\Pi|\le K$ | $O(K H N_S d)$ | Thm 9 |
| C9 | `Engine` | `engine` | `Engine`, `EngineStep`, `EngineConfig` | Algorithm 1 closed loop | $O(K H N_S d)$ | Thm 9 |
| C10 | `VerificationHarness` | `tests/`, `verify/` | `tests/verify.rs`, `verify_engine.py` | §A–§M regression gates | — | all |

The facade (`facade`) is a **layer above** C1–C9, not a component: it adds no
maths, only ergonomics and a unified error type.

---

## 3. Module map (source tree)

```text
src/
├── lib.rs                 crate root: module declarations, flat re-exports, docs
├── facade.rs              Aimee, AimeeConfig, AimeeError, stateless wrappers
├── prelude.rs             curated glob import
├── model.rs               C1 trait + SparseGenerativeModel + ModelFootprint
│   └── model/
│       ├── types.rs       Prob = f64, Action/State/Observation = usize, Policy
│       ├── error.rs       ModelError, ModelResult
│       ├── math.rs        logsumexp, softmax, log_softmax, simplex validation
│       ├── sparse_vec.rs  SparseVec: canonical simplex distributions
│       ├── sparse_mat.rs  SparseMat: bounded-degree row-stochastic kernels
│       ├── factor_a.rs    LikelihoodFactor (p(o|s), entropies, info gain)
│       ├── factor_b.rs    TransitionFactor (p(s'|s,u), horizon roll-out)
│       ├── factor_c.rs    PreferenceFactor (log p*(o), risk, pragmatic)
│       ├── factor_d.rs    InitialStateFactor (p(s_0))
│       ├── factor_e.rs    HabitFactor (E_π, per-action log-habits)
│       ├── dirichlet.rs   SparseDirichlet, digamma, conjugate updates
│       ├── factored.rs    FactoredSpace, kronecker_sparse_mats
│       ├── presets.rs     line_world, epistemic_foraging_world,
│       │                  grid_2d_world, ergodic_chain_world
│       └── codec.rs       AIWM v1 serialization + CRC32
├── perceive.rs            C2
├── predict.rs             C3
├── efe.rs                 C4
├── select.rs              C5
├── affect.rs              C6 discrete
├── emotion_coupling.rs    C6 ↔ continuous bridge
├── learn.rs               C7
├── candidates.rs          C8
├── engine.rs              C9 (+ legacy EmotionAgent)
└── work.rs                Theorem 9 accounting: CycleWork, theorem9_bound

Emotion/                   sibling crate `emotion-engine` v0.2.0 (continuous SDE)
├── src/lib.rs             flat re-exports
├── src/engine.rs          Engine::process(Record) -> Option<Reading>
├── src/sqrt_filter.rs     square-root Kalman
├── src/estimation.rs      predict/assimilate/observe_update
├── src/equilibrium.rs     equilibrium point, stationary covariance
├── src/diagnostics.rs     innovation + numerical diagnostics
├── src/calibration/       parameter recovery studies, minimisation
└── src/{state,transition,spectral,tolerance,adapter,linalg,records,params,error}.rs

tests/                     c1..c9 + facade + verify (§A–§M)
examples/                  prelinguistic_lessons.rs
verify/                    verify_engine.py (§A–§M independent cross-check)
paper.md                   formal mathematics, Theorems 1–9
ENGINEERING.md             C1–C10 engineering decomposition + budgets
```

---

## 4. One cycle, precisely

`Aimee::step(o_t)` (equivalently `Engine::step`) executes, in order:

| Phase | Call | Produces |
|-------|------|----------|
| 1. PERCEIVE | C2 `filter_step` or `filter_initial_step` at $t=0$ | `belief` $q_t$, `log_evidence` |
| 2. CANDIDATES | C8 `CandidateGenerator::generate` | `policies` $\Pi$, $|\Pi|\le K$ |
| 3. PREDICT | C3 roll-out (shared-prefix, inside C4) | marginals |
| 4. EVALUATE | C4 `evaluate_policy` over $\Pi$ | `g` $G(\pi)$, `parts` |
| 5. EMOTE | C6 `EmotionCoupling::step` | `charge`, `expected_precision`, `inferred_precision`, `valence` |
| 6. SELECT | C5 `PolicySelector::select` at the updated $\gamma$ | `posterior` $q(\pi)$, `action_marginal` |
| 7. ACT | `ActionRule::Sample{seed}` or `Argmax` | `action` |
| 8. LEARN | C7 `update_transition` then `update_likelihood` | `learning`, refreshed $A$, $B_u$ |
| 9. ACCOUNT | C1 footprint + C2/C7 support walks | `work: CycleWork` |

**Commit semantics** (important, and documented on `Aimee::step`): this is *not*
a cross-subsystem transaction. Filtering and planning failures leave the agent
unchanged; failures in C6/C7 commit semantics apply — after a late error, inspect
or reconstruct the agent rather than blindly retrying. See
[ERRORS.md](ERRORS.md#5-commit-semantics).

---

## 5. Data types that cross the boundary

| Type | Meaning | Invariant |
|------|---------|-----------|
| `Prob` | `f64` probability / logit / nat | documented per field; finite where stated |
| `Action`, `State`, `Observation` | `usize` indices | `< n_actions / n_states / n_observations` |
| `SparseVec` | distribution over a dimension | finite, $\ge 0$, $\sum = 1$ within tolerance |
| `SparseMat` | bounded-degree row-stochastic kernel | each row: finite, $\ge 0$, $\sum = 1$ |
| `Policy` | ordered action sequence | `new` for shape, `new_checked`/`validate` for action bounds |
| `ModelFootprint` | structural telemetry | `Copy`, `PartialEq`, `Eq` |
| `CycleWork` | per-cycle work accounting | `within_theorem9_bound()` must hold |

`SparseVec::new` and `Policy::new` validate shape only; dimension/bounds checks
against a specific model happen at use sites (`try_prob`, `validate`, …). This is
deliberate: it keeps the value types model-independent and cheap, and every
consumer validates. [ERRORS.md](ERRORS.md) lists which call rejects what.

---

## 6. Guarantees and where they come from

| Guarantee | Mechanism | Verified by |
|-----------|-----------|-------------|
| Variational bound $\mathcal F \ge -\ln p(o)$ | Theorem 1, exact KL/gap | `tests/verify.rs` §A |
| Filtering is exact | Theorem 2 recursion | §B |
| Prediction cost linear | Theorem 3 | §B, §H |
| $G = \text{risk}+\text{ambiguity} = -\text{pragmatic}-\text{epistemic}$ | Theorem 4 | §C |
| Posterior limits, habit threshold | Theorem 5 | §D |
| Sign lemma, Popoviciu bound | Theorem 6 | §F |
| Valence sharpens commitment | Theorem 7 | §F |
| Per-event ascent $\ge 0$, strong consistency | Theorem 8 | §G |
| Cycle work bounded, affine | Theorem 9 | §H |
| Goal-directed and epistemic behaviour | §J, §K | §J, §K |
| Reward/punishment + contingency learning | §L, §M | §L, §M |

Both the Rust harness (`tests/verify.rs`, 19 gates) and the independent Python
implementation (`verify/verify_engine.py`, §A–§M) exercise these. See
[VERIFICATION.md](VERIFICATION.md).

---

## 7. Where the facade sits

```text
        ┌──────────────────────────────────────────────┐
        │  HOST (AGI runtime / planner / policy layer) │
        └───────────────┬──────────────────────────────┘
                        │ one import
        ┌───────────────▼──────────────────────────────┐
        │  active_inference::prelude / ::facade        │  ← ergonomic layer
        │  Aimee · AimeeConfig · AimeeError            │
        └───────────────┬──────────────────────────────┘
                        │ delegates, no re-implementation
        ┌───────────────▼──────────────────────────────┐
        │  C1..C9 component modules (literal interfaces)│  ← power layer
        └───────────────┬──────────────────────────────┘
                        │
        ┌───────────────▼──────────────────────────────┐
        │  emotion-engine (continuous affective SDE)   │
        └──────────────────────────────────────────────┘
```

You may enter at any layer. The facade is the recommended entry; the component
modules are the escape hatch and are fully public (`Aimee::into_engine`,
`Aimee::model_mut`, `Aimee::learner_mut`).

Next: [API.md](API.md) for the full inventory, [INTEGRATION.md](INTEGRATION.md)
for wiring it up.
