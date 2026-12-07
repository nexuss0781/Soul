# Engineering Decomposition — Core Components

**Subject.** The verified discrete-state active-inference motive–emotion engine
(`paper.md`, Theorems 1–9). This document partitions that engine into **core
engineering components**, each owning one responsibility, exposing a narrow
interface, and carrying a proved $\mathcal{O}(n)$ cost. Interfaces are sketched in
Rust-trait form (the chosen implementation language, §13 of `paper.md`); they are
specification, not yet a compiling build.

Scope remains **active inference only**; nothing outside it is assumed.

---

## 1. Module map

```
                ┌─────────────────────────────────────────────┐
   observation  │                C9  ENGINE (orchestrator)     │  action
 ──────────────▶│  drives, in order, the components below and  │──────────────▶
                │  exposes the closed control loop (Algorithm 1)│
                └─────────────────────────────────────────────┘
                                   │
        ┌──────────┬──────────┬────┴─────┬──────────┬──────────┬──────────┐
        ▼          ▼          ▼           ▼          ▼          ▼          ▼
   C1 MODEL   C2 PERCEIVE  C3 PREDICT  C4 EFE    C5 SELECT  C6 EMOTION  C7 LEARN
        │          ▲          ▲           ▲          ▲          ▲          ▲
        │          │          │           │          │          │          │
        └──────────┴──────────┴───────────┴──────────┴──────────┴──────────┘
                     all read the generative model C1; C8 supplies candidate policies
```

- **C1 GenerativeModel** — sparse factors $A,B,C,D,E$ (the world model).
- **C2 Perception** — online variational filtering (state posterior).
- **C3 Prediction** — policy roll-out (predictive state marginals).
- **C4 ExpectedFreeEnergy** — evaluate $G(\pi)$ (risk + ambiguity).
- **C5 PolicySelection** — precision-weighted softmax over policies; action marginal.
- **C6 EmotionEngine** — valence = expected precision; affective charge; update.
- **C7 Learner** — Dirichlet-conjugate updates of $A,B$.
- **C8 CandidateGenerator** — bounded beam search over policies (caps $|\Pi|$).
- **C9 Engine** — orchestrator implementing Algorithm 1.
- **C10 VerificationHarness** — the §A–§M proofs as regression tests (incl. the
  §L/§M pre-linguistic learning lessons and the deterministic Theorem-9 work bound).

---

## 2. Core data contracts

```rust
type Prob = f64;

/// A distribution over a finite support, stored as (index, mass) pairs.
/// Invariant: masses >= 0 and sum to 1 (within tolerance).
struct SparseVec { support: Vec<usize>, mass: Vec<Prob> }

/// Row-sparse matrix; each row has degree <= d (bounded by construction).
/// models p(target | source) for A (o|s) and B (s'|s,u).
struct SparseMat { rows: Vec<Vec<(usize, Prob)>> }

/// An H-tuple of actions.
struct Policy { steps: Vec<Action> }

struct ExpectedPrecision { gamma: Prob }   // C6 affective state
```

---

## 3. Component specifications

### C1 — GenerativeModel
- **Purpose.** Own the sparse categorical factors and expose them read-only.
- **Interface.**
  ```rust
  trait GenerativeModel {
      fn likelihood(&self) -> &SparseMat;        // A : p(o|s)
      fn transition(&self, u: Action) -> &SparseMat; // B[u] : p(s'|s,u)
      fn preference(&self) -> SparseVec;          // softmax(C) : p*(o)
      fn initial(&self) -> SparseVec;            // D : p(s0)
      fn habit(&self) -> SparseVec;              // softmax(E) : p(pi)
      fn n_states(&self) -> usize;               // N_S  (the scale n)
  }
  ```
- **Cost.** Storage $\mathcal{O}(N_S d + N_O + N_U)$; all access $\mathcal{O}(1)$.
- **Maps to.** §3 (factorisation). No numerical theorem; it is the data substrate.

### C2 — Perception (Filter)
- **Purpose.** Produce the causal posterior $q_t(s_t)$ from $q_{t-1}$, action, observation.
- **Interface.**
  ```rust
  fn filter(model: &dyn GenerativeModel, q_prev: &SparseVec,
            action: Action, obs: usize) -> SparseVec;
  ```
- **Algorithm.** Equation (1): $q_t(s_t)\propto p(o_t|s_t)\sum_{s_{t-1}}p(s_t|s_{t-1},a_{t-1})q_{t-1}(s_{t-1})$.
- **Cost.** $\mathcal{O}(N_S d_B)$ time, $\mathcal{O}(N_S)$ space.
- **Maps to.** **Theorem 2** (exact forward algorithm). Verified §B to $10^{-16}$.

### C3 — Prediction (RollOut)
- **Purpose.** Given current belief and a candidate policy, compute $q_\tau(s_\tau|\pi)$ for $\tau=1..H$.
- **Interface.**
  ```rust
  fn rollout(model: &dyn GenerativeModel, q0: &SparseVec,
             policy: &Policy) -> Vec<SparseVec>;
  ```
- **Cost.** $\mathcal{O}(H\,N_S d_B)$.
- **Maps to.** **Theorem 3**.

### C4 — ExpectedFreeEnergy
- **Purpose.** Evaluate $G(\pi)=\sum_\tau[\mathrm{risk}+\mathrm{ambiguity}]$ and expose the parts.
- **Interface.**
  ```rust
  struct EfeParts { risk: Prob, ambiguity: Prob, pragmatic: Prob, epistemic: Prob, total: Prob }
  fn evaluate(model: &dyn GenerativeModel, marginals: &[SparseVec]) -> EfeParts;
  ```
- **Cost.** $\mathcal{O}(H\,N_S d_A)$ per policy.
- **Maps to.** **Theorem 4** (decomposition; $G\ge 0$). Verified §C, §E.

### C5 — PolicySelection
- **Purpose.** Build the policy posterior and marginalise to a single action.
- **Interface.**
  ```rust
  fn select(model: &dyn GenerativeModel, gammas: &[Prob], g: &[Prob],
            habit: &SparseVec) -> (SparseVec, Vec<Prob>);
  // returns (q(pi) posterior, action-posterior over U)
  ```
- **Cost.** $\mathcal{O}(|\Pi|)$ softmax + $\mathcal{O}(|\Pi| N_U)$ marginalise.
- **Maps to.** **Theorem 5** (habit-compensated threshold $\gamma_{\mathrm{thr}}$:
  mode minimises $G$ iff $\gamma>\gamma_{\mathrm{thr}}$; sharp limit $\delta_{\pi_*}$
  iff unique minimum, habit-weighted share on ties; $\gamma\to0\Rightarrow$ habit;
  exact concentration identity). Verified §D.

### C6 — EmotionEngine (the emotion component, isolated)
- **Purpose.** Hold valence (expected precision $\bar\gamma$), compute affective charge, and update $\bar\gamma$.
- **Interface (as built, `src/affect.rs`).**
  ```rust
  struct Affect { expected: ExpectedPrecision, inferred: ExpectedPrecision }
  impl Affect {
      fn new(expected_gamma: Prob) -> AffectResult<Self>;
      fn with_precisions(expected_gamma: Prob, inferred_gamma: Prob) -> AffectResult<Self>;
      fn charge(&self, g: &[Prob], habit_logits: &[Prob]) -> AffectResult<Prob>; // AC = (q_hat - q_bar) . G
      fn commit(&mut self, eta: Prob, ac: Prob) -> AffectResult<Prob>;           // bar_gamma *= exp(-eta*AC)
      fn update(&mut self, eta: Prob, g: &[Prob], habit: &[Prob]) -> AffectResult<Prob>;
      fn valence(&self) -> Prob;                       // ln bar_gamma
      fn set_inferred(&mut self, gamma: Prob) -> AffectResult<()>;
      fn satisfies_strict_sign_lemma(&self, g: &[Prob], habit: &[Prob]) -> AffectResult<bool>; // Thm 6 exact
      fn valence_update_direction(&self, eta: Prob, g: &[Prob], habit: &[Prob])
          -> AffectResult<ValenceDirection>;           // Thm 7
  }
  ```
  The `habit_logits` argument (C1 factor $E$) is the one disciplined addition over the
  sketch: $q_\gamma(\pi) = \mathrm{softmax}(E - \gamma G)$ needs the habit prior, which the
  spec sketch folded into $G$. `charge` builds both posteriors through the C1 log-space
  softmax kernel and returns their $\mathbb{E}[G]$ difference; `commit` applies the closed
  form. Errors are the exhaustive `AffectError` algebra (never a silent `NaN`).
- **Cost.** $\mathcal{O}(|\Pi|)$ dot product + scalar update.
- **Maps to.** **Theorems 6–7** (sign lemma; valence modulates commitment). Verified §F.
- **Note.** This is the *single* emotion component, developed independently per the brief.
  **Cross-connect (shipped):** `src/emotion_coupling.rs` bridges this discrete affect to
  the continuous-state `emotion-engine` crate (`Emotion/`) — valence drives the continuous
  SDE top-down (forcing + measurement) and the continuous felt precision $1/\sqrt{P_{00}}$
  reads back bottom-up as $\hat\gamma$; `src/engine.rs` runs the closed loop with C6 live
  (Algorithm 1), so $\bar\gamma$ is the operative precision gain on C5's posterior.

### C7 — Learner
- **Purpose.** Update $A,B$ by Dirichlet-conjugate counts from $(\text{obs}, q_t)$.
- **Interface (as built, `src/learn.rs`).**
  ```rust
  impl<'a, M: MutableGenerativeModel> Learner<'a, M> {
      fn new(model: &'a mut M) -> LearningResult<Self>;          // η = 1, Flat α0 = 1, Immediate
      fn with_config(model: &'a mut M, config: LearningConfig) -> LearningResult<Self>;
      fn update_likelihood(&mut self, s_belief: &SparseVec, obs: usize)
          -> LearningResult<LearningOutcome>;                    // literal §3 sketch method
      fn update_transition(&mut self, s_prev: &SparseVec, action: Action, s_next: &SparseVec)
          -> LearningResult<LearningOutcome>;                    // literal §3 sketch method
      fn observe(&mut self, s_prev: &SparseVec, action: Action, obs: usize, s_next: &SparseVec)
          -> LearningResult<(LearningOutcome, LearningOutcome)>; // Algorithm 1 step 8 hook
      fn flush(&mut self) -> LearningResult<usize>;              // Deferred commit point
      fn complete_data_log_likelihood(&self) -> LearningResult<Prob>; // §G batch audit
  }
  ```
  The `Learner` owns the model write-back (the sketch passed no model; the production
  learner holds `&'a mut M` so the conjugate update and the $A$/$B$ refresh are one atomic
  operation — otherwise C2–C5 would read stale factors). Eq. (8) accumulation is the C1
  `SparseDirichlet` conjugate kernel; the refresh writes only the touched rows via
  `MutableGenerativeModel::set_likelihood_rows_batch` / `set_transition_rows_batch`.
  Disciplined additions: `LearningConfig` (soft-count rate $\eta$, `PriorSpec::Flat`/
  `Centered` priors on the support, `CommitMode::{Immediate, Deferred}`), Theorem-8 audit
  telemetry in `LearningOutcome` (`log_ascent_delta ≥ 0` — the updated row's probability
  of the observed target, provably non-decreasing; prequential `predictive_log_likelihood`;
  `novel_target_mass`; honest `off_support_mass` for pairs the bounded-degree topology
  cannot represent), `LearningStats` counters, and `alpha_a()`/`alpha_b(u)` read-only
  pass-through of the C1 digamma API. Errors are the exhaustive `LearningError` algebra;
  validation happens strictly before any mutation.
- **Cost.** $\mathcal{O}(\mathrm{nnz}(q)\,d) \subseteq \mathcal{O}(N_S d)$ per event for
  $A$; for $B$ the pre/post passes iterate row-major over $\mathrm{supp}(q_{\text{prev}})$
  against a dense $q_{\text{next}}$ scratch buffer with $\mathcal{O}(1)$ lookups — total
  $\mathcal{O}(N_S + \mathrm{nnz}(q_{\text{prev}})\,d)$ space/time per event, **no
  quadratic loop over off-support pairs** (the transition-update gap is closed in
  `src/learn.rs` + `src/model/dirichlet.rs::accumulate_transition_dense`).
- **Maps to.** **Theorem 8** (per-event likelihood ascent + almost-sure consistency of
  the posterior mean; explicitly *not* window monotonicity — the conflicting-history
  counterexample is asserted). Verified §G (bit-tight:
  $-8.047189562170502 \to -5.493061443340549$, plus 20 000-sample consistency run).

### C8 — CandidateGenerator (BeamSearch)
- **Purpose.** Produce the candidate set $\Pi$ with $|\Pi|\le K$ by retaining top-$K$ policies by partial $G$ at each depth. This is what keeps the engine $\mathcal{O}(n)$ instead of $\mathcal{O}(N_U^H)$.
- **Interface (as built, `src/candidates.rs`).**
  ```rust
  fn candidates<M: GenerativeModel + ?Sized>(model: &M, q0: &SparseVec,
                horizon: usize, beam: usize) -> CandidateResult<Vec<Policy>>; // literal sketch
  impl<'m, M: GenerativeModel + ?Sized> CandidateGenerator<'m, M> {
      fn new(model: &'m M, config: BeamConfig) -> CandidateResult<Self>;
      fn generate(&mut self, q0: &SparseVec) -> CandidateResult<CandidateSet>;
      fn generate_seeded(&mut self, q0: &SparseVec, seeds: &[Policy])
          -> CandidateResult<CandidateSet>;              // receding-horizon warm start
  }
  impl<'m, M: GenerativeModel + Sync + ?Sized> CandidateGenerator<'m, M> {
      fn generate_parallel(&mut self, q0: &SparseVec, seeds: &[Policy])
          -> CandidateResult<CandidateSet>;              // bit-identical for any thread count
  }
  fn shift_policies(previous: &[Policy], n_actions: usize) -> CandidateResult<Vec<Policy>>;
  ```
  Each child is one C3 `RolloutCursor` transition plus one C4 `EfeEvaluator::extend` step
  (no prefix recomputed; no model/roll-out/EFE math re-implemented). `CandidateSet` carries
  the policies best-first, their C4 `EfeBatch` (bit-identical to `evaluate_policy`, so C9
  need not re-evaluate $\Pi$), C5 factorised habit logits, scores, `BeamStats` and the
  `OptimalityCertificate`. The sketch's infallible signature becomes a `CandidateResult`
  (typed `CandidateError`, never a panic or an empty set). Disciplined additions in
  `BeamConfig`: `ScoreMode::{ExpectedFreeEnergy, Gibbs{gamma}}` (C5 energy
  $\gamma g - \sum\ln p_U(a)$, still prefix-monotone), first-action quota
  ($\text{quota}\cdot N_U \le K$, so C5's action marginal sees every first move), exact
  belief-equivalence dominance merging, budgeted branch-and-bound refinement, certified
  pruned roll-outs via `EfeOptions`, worker threads.
- **Cost.** $\mathcal{O}(K\,N_U\,H\,N_S d)$ ($=\mathcal{O}(K\,H\,N_S d)$ with $N_U$ constant) plus the optional refinement budget; **guarantees $|\mathcal{B}_\tau|\le K$ at every depth, hence $|\Pi|\le K=\mathcal{O}(1)$**.
- **Caveat — resolved by certification.** Beam search is *bounded* but not optimal in general (`paper.md` §10). C8 now ships what *is* provable: since every step of Eq. (3) adds $\ge 0$ (Theorem 4; $\lambda, w_r, w_a, \gamma \ge 0$, $-\ln p_U \ge 0$), partial scores are lower bounds on every completion (**prefix monotonicity**). With $L$ the minimum certified lower bound over all discarded prefixes, $S(\pi_b)+\varepsilon_b \le L$ **proves** $\pi_b$ is the global argmin over $\mathcal{U}^H$, and always $S(\pi_b) - S^* \le \max(\varepsilon_b, S(\pi_b) - L, 0)$ (**Beam Optimality Certificate**, reported on every call). Budgeted best-first branch-and-bound over the discarded frontier turns an uncertified result into a proven one (or a strictly tighter bound) within a fixed work budget.
- **Maps to.** **Theorem 9** (bounded candidate set). Verified §H (children evaluated independent of $N_S$; sub-quadratic time) and brute-force soundness of the certificate (`tests/c8_candidate_generator.rs`). `BeamStats::kernel_steps(horizon)` / `kernel_entries_upper(footprint, horizon)` expose the beam's structural work to the C9 `CycleWork` accounting (Theorem 9).

### C9 — Engine (Orchestrator) — as built
- **Purpose.** Implement Algorithm 1: perceive → candidates → predict → EFE → emotion → select → act → learn.
- **Public interface** (`src/engine.rs`, re-exported at crate root):
  ```rust,ignore
  struct Engine<'m, M: MutableGenerativeModel> { /* C7 Learner, C6 coupling, filter state */ }
  impl<'m, M: MutableGenerativeModel> Engine<'m, M> {
      fn new(model: &'m mut M, config: EngineConfig) -> EngineResult<Self>;
      fn with_belief(model: &'m mut M, prior: SparseVec, config: EngineConfig) -> EngineResult<Self>;
      fn step(&mut self, observation: Observation) -> EngineResult<EngineStep>;
      fn reset(&mut self);
      fn flush(&mut self) -> EngineResult<usize>;
      fn into_model(self) -> &'m mut M;
  }
  ```
- **Configuration.** `EngineConfig` fixes H/K (default 3/8), affective rate `eta`
  (0.5, distinct from C7's learning rate), initial precision (1), `CouplingConfig`,
  `LearningConfig`, `EfeOptions`, optional first-action quota, and
  `ActionRule::Sample { seed }` (default) or `Argmax`. A fully specified SplitMix64
  stream samples C5's first-action marginal, distributionally identical to sampling a
  policy then its first action. No global RNG or external dependency. All independent
  config validation is eager; quota feasibility is checked against the model. C9 also
  rejects non-finite valence gain and invalid precision clamp bounds before C6 can panic.
- **Phase wiring.** C2 `filter_initial_step` consumes the initial observation without
  a fictitious transition; later calls use `filter_step` with the previous action.
  C8 `CandidateGenerator` runs C3/C4 and returns scores and decompositions without
  re-evaluation. Its caches are rebuilt each decision so immediate C7 updates cannot
  leave stale model-derived values. C6 updates emotion, C5 selects, C7 learns last:
  only A at t=0, then `observe(q_prev, a_prev, obs, q_t)` updates B and A.
- **Precise refinements of the sketch.** The engine borrows `&mut M` through `Learner`
  rather than owning `Box<dyn GenerativeModel>` (the latter cannot learn). Following
  the C6 as-built control convention, selection uses **updated expected precision**
  `γ̄_t`; `γ̂` is the bottom-up continuous read-back used on the next charge calculation.
  Learning defaults to `PriorSpec::Centered { scale: 100 }` so the first event refines
  rather than replaces the shipped factors. Flat priors remain configurable for §G.
- **Return and lifecycle.** `EngineStep` contains `(action, belief, expected_precision)`
  plus candidate policies, G/decompositions, policy posterior, action marginal, valence,
  charge, inferred precision, cumulative log/negative-log observation evidence and
  Theorem-8 learning audits (`StepLearning`). Accessors expose the belief, counters,
  model, learner and likelihood audit. `reset` restores the constructor's prior and
  clears evidence/action history; parameters, deferred counts, affect and RNG persist.
  `flush` commits deferred counts; `into_model` releases the mutable borrow.
- **Failure semantics.** `EngineError` preserves Perception / Candidates (including
  nested EFE) / Selection / Affect / Coupling / Learning / Model causes with `source()`.
  Filtering/planning failures change nothing. Late phases retain C6/C7's commit
  semantics, **not** an all-phase rollback; on a late failure inspect/reconstruct rather
  than retrying blindly. Belief/history/evidence commit only after all phases succeed.
- **Cost per call.** Sum of C2–C8: $\mathcal{O}(K N_U H N_S d)$; by Theorem 9,
  $\mathcal{O}(n)$ for fixed K, H, action count and sparse degree. Every call also
  returns `EngineStep.work: CycleWork` (`src/work.rs`) — measured structural entry
  visits (footprint, filter, beam seeds/children, learning events, selection) against
  the closed-form bound $W(n)$, with `within_theorem9_bound()` asserted in §H.
  Telemetry adds only $\mathcal{O}(N_S + K H + N_U)$ storage; no dense
  state-transition matrix is built.
- **Regression gates.** `tests/c9_engine.rs`: §J reaches and remains at the goal under
  fixed and live affect, §K informative-first action and vanishing epistemic value
  with known cause, bit-exact explicit-component conformance, seeded reproducibility,
  statistical marginal sampling, error/no-mutation checks, learning/reset/flush
  lifecycle, and a 16× state-growth sub-quadratic timing smoke test. `EmotionAgent`
  remains the backwards-compatible exhaustive C6-only harness, not the production loop.

### C10 — VerificationHarness — as built
- **Purpose.** `tests/verify.rs` ports §A–§M to black-box regression tests against the shipped Rust APIs, with independent dense and analytic oracles, explicit tolerances, bounded beam/storage checks, four production-engine test models, and the two pre-linguistic learning lessons (§L reward/punishment, §M causality) on the full `Engine` loop. CI runs `cargo test --locked --test verify` as a named gate, in addition to the complete test suite, the Python reference (§A–§M) and the runnable `examples/prelinguistic_lessons.rs`.
- **Coverage and limitations.** See `verify/README.md` for the section-to-test matrix and optional §H wall-clock experiment. The paper's statements now match what the harness asserts (Theorem 5 threshold form, Theorem 6 exact form, Theorem 8 per-event + consistency, Theorem 9 deterministic work bound); the remaining qualifications are scoping statements (finite examples are not universal proofs; the timing smoke is opt-in and never the complexity evidence). Passing finite regression tests is not a mathematical proof or a production/AGI certification.
- **Cost.** Fixed small fixtures in the CI gate; dense reference calculations are intentionally limited to tiny models and are not production kernels.

---

## 4. Complexity budget (single `Engine::step`)

| Component | Time | Space | Theorem |
|-----------|------|-------|---------|
| C2 Perception | $\mathcal{O}(N_S d)$ | $\mathcal{O}(N_S)$ | 2 |
| C3 Prediction | $\mathcal{O}(H N_S d)$ | $\mathcal{O}(N_S)$ | 3 |
| C4 EFE ($\times K$) | $\mathcal{O}(K H N_S d)$ | $\mathcal{O}(N_S)$ | 4 |
| C5 Selection | $\mathcal{O}(K)$ | $\mathcal{O}(K)$ | 5 |
| C6 Emotion | $\mathcal{O}(K)$ | $\mathcal{O}(1)$ | 6–7 |
| C7 Learn | $\mathcal{O}(N_S d)$ | $\mathcal{O}(N_S d)$ | 8 |
| **Total** | **$\mathcal{O}(K H N_S d)=\mathcal{O}(n)$** | **$\mathcal{O}(n)$** | **9** |

With $K,H,d$ fixed design constants, the per-decision cost is linear in the
generative-model support — **no quadratic term** (Theorem 9).

---

## 5. Suggested Rust layout

```
src/
  model.rs        // C1  GenerativeModel, SparseVec, SparseMat
  perceive.rs     // C2  filter
  predict.rs      // C3  rollout
  efe.rs          // C4  evaluate (+ EfeParts)
  select.rs       // C5  policy posterior / action marginal
  affect.rs       // C6  Affect, valence, charge (discrete, in isolation)
  emotion_coupling.rs // C6  cross-connect: Affect <-> emotion-engine crate
  learn.rs        // C7  Dirichlet updates
  candidates.rs   // C8  beam search
  engine.rs       // C9  Engine::step (Algorithm 1)
  work.rs         // Theorem 9 CycleWork bound (per-cycle accounting)
  facade.rs       // integration facade: Aimee, AimeeConfig, AimeeError + wrappers
  prelude.rs      // curated glob import
examples/
  prelinguistic_lessons.rs // §L/§M pre-linguistic learning demo
tests/
  verify.rs       // C10 §A–§M regression suite
  c1..c9, facade.rs // per-component + facade integration gates
Documentation/    // AGI integration contract (architecture, API, facade, errors,
                  // checkpointing, performance, verification, emotion, guide, FAQ)
```

### C11 — Facade (added after C1–C10)

`facade.rs` is not a new mathematical component: it is the **single integration
interface** over C1–C9. It adds no math and delegates every call to a frozen
component API.

| Item | Contract |
|------|----------|
| `Aimee<'m, M>` | the Algorithm-1 closed loop over `Engine`; `step`, `act`, `reset`, `set_belief`, telemetry getters, C7 driving, `model`/`learner` escape hatches |
| `AimeeConfig` | `Copy` builder over `EngineConfig`; validation deferred to `Aimee::new` |
| `AimeeError` / `AimeeResult` | unified error algebra over all 12 component error types, with `From` + `source` |
| stateless wrappers | `perceive`, `predict`, `evaluate(_policy/_policies)`, `select`, `candidates`, `affective_charge`, `charge_bound`, `checkpoint_model`/`restore_model` (+ streaming) |

Supporting surface changes in the same release: the crate root re-exports **every**
public item flat (the literal free functions, math primitives, presets, and
`charge_bound`, `child_step_bound`, `default_affective_params`, `crc32_ieee`,
`kronecker_sparse_mats`); `prelude` curates the common imports; `continuous`
re-exports the `emotion-engine` substrate; and three introspection gaps were
filled (`Learner::model_mut`, `Engine::learner_mut`, `Engine::coupling`,
`Engine::set_belief`).

Name policy: eight facade wrappers share a name with a component function
(`select`, `evaluate`, `evaluate_policy`, `evaluate_policies`, `candidates`,
`generate_candidates`, `predict_observation`, `charge_bound`). The crate root
re-exports the **component** versions and the agent types; the wrappers live under
`facade::`. See `Documentation/FACADE.md`.

This isolates the emotion component (`affect.rs`) as a single, independently
testable unit, matching the brief's requirement to develop the emotion component
in isolation.

---

## 6. Recommended build order

1. `model.rs` + `SparseVec`/`SparseMat` (data substrate, no math risk).
2. `perceive.rs` (Theorem 2) — verify against §B.
3. `predict.rs` + `efe.rs` (Theorems 3–4) — verify against §C/§E.
4. `select.rs` (Theorem 5) — verify against §D.
5. `affect.rs` (Theorems 6–7) — verify against §F, **in isolation first**.
6. `candidates.rs` (beam) — verify §H/§I bounds.
7. `learn.rs` (Theorem 8) — verify against §G.
8. `engine.rs` (orchestrator) — verify end-to-end against §J/§K.
9. `work.rs` + `EngineStep.work` — lock the Theorem-9 bound (§H).
10. `tests/verify.rs` — lock all theorems and the §L/§M lessons as CI gates.

Each step is independently verifiable, preserving the "one component at a time"
discipline used to build the mathematics.
