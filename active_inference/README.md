# Active-Inference Motive–Emotion Engine (AIMEE)

A mathematically rigorous, formally verified architecture and production Rust
implementation for a discrete-state active-inference engine with a valence
(emotion) sub-module.

## Documentation (AGI integration)

`Documentation/` is the integration contract: start at
[`Documentation/README.md`](Documentation/README.md). It covers the architecture
end to end, the complete API inventory, the unified `Aimee` facade, host
integration, the error algebra, checkpointing, performance/work accounting,
verification, the continuous affect substrate, AGI placement guidance, versioning,
and an FAQ.

```rust
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::model::line_world;

let mut model = line_world(6, 5, 0.1, 0)?;
let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;   // Algorithm 1
let step = agent.step(0)?;                                        // perceive→plan→emote→act→learn
println!("action={} valence={}", step.action, step.valence);
```

Every public item is re-exported flat at the crate root, `active_inference::prelude`
curates the common imports, and `active_inference::continuous` exposes the
`emotion-engine` substrate under one namespace.

## Deliverables

- **`paper.md`** — the formal mathematics paper. Contains nine theorems
  (free-energy bound, filtering exactness, prediction cost, EFE decomposition,
  policy-posterior limits with the habit-compensated precision threshold,
  affective-charge sign lemma in exact integral form with strictness and the
  Popoviciu bound, valence update, per-event likelihood ascent with strong
  consistency, engine complexity with the operational work bound) plus
  end-to-end guarantees — including the pre-linguistic reward/punishment and
  causality learning lessons (§L/§M) — and a Rust-vs-C++ implementation verdict.
- **`ENGINEERING.md`** — engineering decomposition into 10 core $\mathcal{O}(n)$
  components (`C1`–`C10`) with narrow Rust trait contracts and complexity budgets.
- **`src/model.rs` (`src/model/*`)** — production-ready, zero-dependency Rust
  implementation of **C1 `GenerativeModel`** (the sparse categorical world model):
  - `SparseVec` & `SparseMat`: canonical simplex distributions and bounded-degree
    ($\le d$) row-stochastic Markov kernels with $\mathcal{O}(1)$ CSC column transpose,
    log-space KL/entropy/softmax, and hybrid output-sensitive / $\mathcal{O}(N_S d)$
    push-forward propagation.
  - **Factor $A$** (`LikelihoodFactor`): sparse observation likelihood $p(o \mid s)$,
    cached per-state conditional entropies $H(p(o \mid s))$, mutual information
    gain, and exact Variational Free Energy $\mathcal{F}(q)$ evaluation (Theorem 1).
  - **Factor $B$** (`TransitionFactor`): action-conditioned sparse state transitions
    $p(s' \mid s, u)$ with one-step and horizon-$H$ policy roll-out (Theorem 3).
  - **Factor $C$** (`PreferenceFactor`): phenotypic observation preference logits
    $C_o = \ln p^*(o)$ with underflow-proof log-space risk and pragmatic evaluators.
  - **Factor $D$** (`InitialStateFactor`): sparse initial hidden-state prior $p(s_0)$.
  - **Factor $E$** (`HabitFactor`): catalog policy habits $E_\pi = \ln p(\pi)$ plus
    factorized per-action habits $E^{(U)}_u$ for $\mathcal{O}(N_U)$-space scoring of
    beam-searched policies.
  - **AGI Substrate Extensions**: `MutableGenerativeModel` trait, bounded-degree
    `SparseDirichlet` conjugate priors ($\alpha^{(A)}, \alpha^{(B)}$ with exact
    digamma novelty, Theorem 8), `FactoredSpace` Kronecker-sparse multi-modality
    composition, canonical verified world presets (`line_world`,
    `epistemic_foraging_world`, `grid_2d_world`, `ergodic_chain_world`), and a
    corruption-hardened deterministic binary checkpoint codec (`AIWM` v1 + CRC-32).
- **`src/perceive.rs`** — production-ready, zero-dependency Rust implementation of
  **C2 `Perception`** (online variational filtering, state posterior):
  - Exact perception update $q_t(s_t) \propto p(o_t \mid s_t)\sum_{s_{t-1}}
    p(s_t \mid s_{t-1}, a_{t-1}) q_{t-1}(s_{t-1})$ (`paper.md` Eq. 1) as the narrow
    one-shot façade `filter` (the literal `ENGINEERING.md` C2 interface) plus
    `filter_step` / `predict_step` / `filter_initial` with full `FilterStep`
    diagnostics (predicted belief, posterior, incremental log-evidence) —
    **Theorem 2**, $\mathcal{O}(N_S d_B)$ time / $\mathcal{O}(N_S)$ space per step.
  - `OnlineFilter` — the stateful runtime object: persistent causal posterior,
    observation counter, underflow-proof **log-space** evidence accumulation
    $\ln p(o_{0:t})$, algebraic state machine (`NotStarted` / `AlreadyStarted`),
    validated belief hand-off and episode reset.
  - `PerceptionError` / `PerceptionResult` — exhaustive algebraic error handling
    wrapping C1's `ModelError` (zero-evidence observations never fabricate a
    posterior; `paper.md` §13.2).
- **`src/predict.rs`** — production-ready, zero-dependency Rust implementation of
  **C3 `Prediction`** (policy roll-out, predictive state marginals):
  - Exact roll-out $q_\tau(s_\tau \mid \pi) = \sum_{s_{\tau-1}} p(s_\tau \mid
    s_{\tau-1}, a_\tau)\, q_{\tau-1}(s_{\tau-1} \mid \pi)$ (`paper.md` Eq. 2) as the
    literal `ENGINEERING.md` C3 interface `rollout`, plus predicted observations
    $q_\tau(o \mid \pi) = \sum_s A_{os} q_\tau(s \mid \pi)$ — **Theorem 3**,
    $\mathcal{O}(H N_S d_B)$ + $\mathcal{O}(H N_S d_A)$.
  - `rollout_with` + `RolloutOptions` → `PolicyRollout` full report (state and
    observation marginals, entropies, supports, certified error bounds).
  - $\mathcal{O}(N_S)$-space streaming (`rollout_fold`, `RolloutIter`) for C4, and the
    incremental `RolloutCursor` (`advance` / `branch` / `children`) for C8 beam search.
  - `rollout_batch` (shared-prefix memoisation: work = distinct prefixes) and
    `rollout_batch_parallel` (scoped threads, bit-identical to sequential).
  - Certified support pruning: $\mathrm{TV}(\tilde q_\tau, q_\tau) \le
    \sum_{k \le \tau} \delta_k$ by TV-contraction of Markov kernels, reported per step.
  - `PredictionError` / `PredictionResult` — exhaustive algebraic error handling.
- **`src/efe.rs`** — production-ready, zero-dependency Rust implementation of
  **C4 `ExpectedFreeEnergy`** (evaluate $G(\pi)$ = risk + ambiguity):
  - Eq. (3) $G(\pi) = \sum_\tau [\mathrm{KL}(q_\tau(o \mid \pi) \| p^*(o)) +
    \mathbb{E}_{q_\tau(s \mid \pi)} H[p(o \mid s)]]$ as the literal `ENGINEERING.md` C4
    interface `evaluate(model, marginals) -> EfeParts { risk, ambiguity, pragmatic,
    epistemic, total }` — **Theorem 4**, $\mathcal{O}(H N_S d_A)$.
  - Sign convention: pragmatic $= \mathbb{E}_{q_o}[\ln p^*] \le 0$, epistemic $=$
    expected information gain $\ge 0$, so $G_\tau = \text{risk} + \text{ambiguity} =
    -\text{pragmatic} - \text{epistemic} \ge 0$.
  - Fused, allocation-free kernel (`EfeEvaluator`): log-space risk against exact
    $\ln p^*$, cached $H[A_{\cdot s}]$, stamped sparse scratch
    ($\mathcal{O}(\mathrm{nnz}(q) d_A)$ per step, never $\mathcal{O}(N_O)$), compensated
    summation; opt-in runtime **Theorem 4 identity audit** against the definitional
    posterior form $\mathbb{E}_{q_o}\mathrm{KL}(q(s \mid o) \| q(s))$.
  - `evaluate_policy` ($\mathcal{O}(N_S)$-space streaming), `evaluate_rollout` (consumes a
    C3 `PolicyRollout`), `PolicyEfe` reports with per-τ `EfeStep`s.
  - `EfeOptions`: temporal discount and risk/ambiguity weights (defaults reproduce Eq. (3)
    bit-exactly: $g = G$), certified pruning threshold.
  - **Certified objective error** under pruned roll-outs: $|\tilde G_\tau - G_\tau| \le
    \delta\,\mathrm{rng}(\ln p^*) + \delta\,\mathrm{rng}(H_A) + \delta\ln(N_O - 1) +
    h_b(\delta)$ (sharp TV entropy continuity), reported per step and per policy.
  - `evaluate_policies` / `evaluate_policies_parallel` → `EfeBatch` (shared-prefix
    memoisation of roll-out *and* EFE, bit-identical to independent evaluation; `g_values`,
    `argmin`, `ranking`, `is_argmin_certified` for C5/C6).
  - `EfeEvaluator::extend` + `EfeAccumulator` — the C8 beam-search hook (partial $G$ of a
    prefix, extended one step in $\mathcal{O}(N_S d)$).
  - `EfeError` / `EfeResult` — exhaustive algebraic error handling (never a silent `NaN`).
- **`src/select.rs`** — production-ready, zero-dependency Rust implementation of
  **C5 `PolicySelection`** (precision-weighted softmax over policies; action marginal):
  - Eq. (5) $q(\pi) = \mathrm{softmax}(E - \gamma\,G(\pi))$ (`paper.md` §7) as the literal
    `ENGINEERING.md` C5 entry `select` → `(PolicyPosterior, SparseVec)` and the
    `select_catalog` variant `(SparseVec, Vec<Prob>)` with the habit prior as a
    `SparseVec` — **Theorem 5**, $\mathcal{O}(|\Pi|)$ + $\mathcal{O}(|\Pi| N_U)$.
  - Log-space kernel with min-$G$ shift stabilisation ($\gamma\to+\infty$ never forms
    `+Inf − +Inf`), exact $\gamma = 0$ habit recovery, and tolerant argmin detection for the
    $\gamma\to\infty$ point-mass limit; `SelectionOptions` clamps for a bounded effective
    precision.
  - `PolicyPosterior` — the C6 consumption record: mass, raw logits, compensated
    $\mathbb{E}_{q}[G]$ (affective-charge inner term) and Shannon entropy, plus the
    Theorem-5 audit methods (`argmax_is_argmin_of_g`, `is_concentrated_on_argmin`,
    `recovers_habit` TV, `habit_threshold`, `theorem_5_holds`,
    `concentration_bound_holds`, `satisfies_theorem_5`) covering the corrected
    threshold equivalence ($\gamma > \gamma_{\mathrm{thr}}$ iff the mode minimises
    $G$), the habit-weighted tie limit, and the exact concentration identity.
  - `PolicySelector` — reusable context over a validated candidate set $\Pi$ with
    precomputed factorised habit logits $\ln p(\pi) = \sum_\tau \ln p_U(a_\tau)$:
    `posterior` / `posteriors` (dual-precision $\hat\gamma, \bar\gamma$ in one call,
    bit-identical to independent calls), `action_marginal`
    $p(a) = \sum_{\pi_1=a} q(\pi)$ (`paper.md` §11 step 6), `select`, `report` (self-auditing
    one-shot), `argmax_action`, inverse-CDF `sample_policy` / `sample_action`, and the exact
    limit constructions `limit_gamma_infinity` / `limit_gamma_zero`.
  - `SelectionError` / `SelectionResult` — exhaustive algebraic error handling
    (empty candidate set, negative/non-finite precision, non-finite $G$/habit logits,
    inconsistent lengths, dimension mismatch; never a silent `NaN`).
- **`src/affect.rs`** — production Rust implementation of **C6 `EmotionEngine`**
  (valence as the expected precision of the action model, developed in isolation):
  - Dual-precision affective state `Affect { expected: γ̄, inferred: γ̂ }` with valence
    $v = \ln\bar\gamma$ (`paper.md` §8 Eq. 8.1) — **Theorems 6–7**.
  - Affective charge $\mathrm{AC} = \mathbb{E}_{\hat\gamma}[G] - \mathbb{E}_{\bar\gamma}[G]$
    (`paper.md` §8 Eq. 6) computed through the C1 habit prior and the exact log-space
    softmax, and the valence update $\bar\gamma \leftarrow \bar\gamma\,e^{-\eta\,\mathrm{AC}}$
    (Eq. 7) — verified bit-for-bit against `verify/verify_engine.py` §F
    ($\mathrm{AC} = -0.0738 \to 0.3113$; $\mathrm{AC} = +2.4497 \to 0.0881$).
  - Sign-Lemma audits in the corrected exact form: the variance integral
    representation $\mathrm{AC} = -\int\mathrm{Var}_{q_s}(G)\,ds$, the Popoviciu
    bound `charge_bound`, strictness with both degeneracies
    (`satisfies_strict_sign_lemma`), and `valence_update_direction`, plus typed
    `AffectError` handling.
- **`src/emotion_coupling.rs`** — the **C6 cross-connect** between the two shipped
  affective subsystems: the discrete `Affect` and the continuous-state **`emotion-engine`
  crate** (in-repo `Emotion/`, an exact Kalman-filtered SDE latent $X_t \in \mathbb{R}^2$):
  - **Top-down:** valence $v = \ln\bar\gamma$ drives the continuous engine as forcing
    $u = [\kappa v, 0]$ and as the scalar interoceptive measurement $Y = v$.
  - **Bottom-up:** the continuous felt precision $1/\sqrt{P_{00}}$ (clamped) is read back
    as the inferred precision $\hat\gamma$ for the next affective charge — a genuine
    two-way bridge, with per-step telemetry (`CouplingOutcome`: state, covariance,
    standardised innovation, conditional log-likelihood).
- **`src/engine.rs`** — production **C9 `Engine`**, implementing `paper.md` §11
  **Algorithm 1** end to end: perceive → bounded candidates/predict/EFE → **emotion**
  → precision-weighted selection/act → **learn**. The engine borrows a mutable world
  model through C7 and uses C2–C8's public APIs, without duplicating their mathematics.
  - `EngineConfig`: fixed horizon/beam budgets, affective rate, initial precision,
    coupling, exact/pruned EFE, learning, first-action quota, and
    `ActionRule::Sample { seed }` (default; reproducible SplitMix64) or `Argmax`.
  - `step(observation)?` returns `EngineStep`: action, belief, expected/inferred
    precision, valence/charge, candidate policies and G decompositions, posterior,
    action marginal, cumulative observation evidence, Theorem-8 learning audits,
    and the deterministic `work: CycleWork` report (measured structural entry
    visits vs the closed-form Theorem-9 bound, `src/work.rs`).
    Selects under post-emotion expected precision (C6's control convention); learns
    A only on the first observation, then A/B using the previous action and belief.
  - Centred learning prior by default (refine the shipped model, not replace it).
    `reset()` clears episode filtering state, preserving learning, emotion and RNG;
    `flush()` commits deferred learning; `into_model()` releases the mutable borrow.
    Typed errors preserve phase and cause. Filtering/planning errors are side-effect
    free; late errors follow component commit semantics, not full rollback.
  - **Theorem 9:** linear per-decision work for fixed H/K/action count/degree,
    backed by the machine-independent `CycleWork` bound (`src/work.rs`):
    `tests/verify.rs` §H asserts measured visits $\le W(n)$ on every cycle and
    that $W$ is exactly affine in $N_S$.
    `tests/c9_engine.rs` gates §J goal-directed behaviour, §K epistemic foraging,
    component-order conformance, sampling, lifecycle, typed failures and scaling.
    `EmotionAgent` / `StepReport` remain the backwards-compatible exhaustive C6 demo.
- **`src/learn.rs`** — production-ready, zero-dependency Rust implementation of
  **C7 `Learner`** (Dirichlet-conjugate updates of $A$, $B$; `paper.md` §9 Eq. 8,
  **Theorem 8**, §G):
  - The literal `ENGINEERING.md` §3 C7 interface — `update_likelihood(s_belief, obs)`
    and `update_transition(s_prev, action, s_next)` — absorbing $(q_t, o_t)$ and
    $(q_{t-1}, u, q_t)$ into sparse Dirichlet concentrations
    $\alpha^{(A)}\in\mathbb{R}^{N_S\times N_O}_+$, $\alpha^{(B)}_u\in
    \mathbb{R}^{N_S\times N_S}_+$ on the model's bounded-degree support via the C1
    conjugate kernels, and refreshing the learned MAP categoricals
    $A_{os} = \alpha^{(A)}_{so}/\sum_{o'}\alpha^{(A)}_{so'}$ into the model the other
    components read (`MutableGenerativeModel` batch row writes, entropy caches
    recomputed) — $\mathcal{O}(\mathrm{nnz}(q)\,d) \subseteq \mathcal{O}(N_S d)$ per
    event (**Theorem 9** row of §4).
  - `LearningConfig`: soft-count learning rate $\eta$ ($1.0$ = Eq. 8 exactly),
    `PriorSpec::Flat { alpha0 }` (maximally-uncertain prior on the support — the paper's
    proof and §G regime) or `PriorSpec::Centered { scale }` (prior centred on the shipped
    factors — learning as refinement), and `CommitMode::Immediate` (harness semantics) vs
    `Deferred` + `flush()` (batch MAP on accumulated statistics; idempotent).
  - **Theorem 8 audits** per event: `log_ascent_delta ≥ 0` (the updated row's probability
    of the observed target never decreases — provably, via the convex-combination form
    $p' = (p + x\,\tilde q)/(1 + x)$ and Jensen/Gibbs:
    $\Delta \ge \frac{x}{1+x}\,\mathrm{KL}(\cdot\|\cdot) \ge 0$), the prequential
    `predictive_log_likelihood` (scored before absorption), first-evidence
    `novel_target_mass`, and honest `off_support_mass` for pairs the bounded-degree
    topology cannot represent (never silently dropped).
  - `complete_data_log_likelihood()` — the §G batch quantity over accumulated soft
    counts $c = \alpha - \pi$, extracted exactly from frozen priors;
    `observe(q_prev, action, obs, q_next)` — the one-call Algorithm 1 step 8 hook;
    `alpha_a()` / `alpha_b(u)` expose the C1 `SparseDirichlet` API (digamma novelty,
    expected log-probabilities) read-only; `LearningStats` telemetry; typed
    `LearningError` (validation strictly before mutation — a rejected event touches
    nothing).
  - Verified bit-tight against `verify/verify_engine.py` §G: five $(s, o{=}s)$ events
    from a flat uniform $A$ lift the complete-data log-likelihood
    $-8.047189562170502 \to -5.493061443340549$ with $A(s,s) = 2/6$; soft-count
    arithmetic, $\eta$-scaling, deferred ≡ immediate parity, and convergence of
    emissions/transitions to the empirical truth are all regression-gated.
- **`src/candidates.rs`** — production-ready, zero-dependency Rust implementation of
  **C8 `CandidateGenerator`** (bounded beam search over policies; `ENGINEERING.md` §3 C8,
  `paper.md` §10 **Theorem 9**, §11 Algorithm 1 step 2, §H):
  - The literal `ENGINEERING.md` §3 interface `candidates(model, q0, horizon, beam)` (accepts
    `&dyn GenerativeModel`) and the reusable `CandidateGenerator` runtime object:
    $\mathcal{B}_\tau = \operatorname{top}_K\{p \Vert u\}$ by partial expected free energy,
    **$|\Pi| \le K$ guaranteed at every depth**, $\mathcal{O}(K N_U H N_S d)$ — each child is
    one C3 `RolloutCursor` transition + one C4 `EfeEvaluator::extend` step, no prefix ever
    recomputed.
  - Returns a `CandidateSet`: policies best-first, their C4 `EfeBatch` (bit-identical to
    `evaluate_policy`, so C9 need not re-evaluate), C5 factorised habit logits, scores,
    `BeamStats`, and the **Beam Optimality Certificate** — closing the `paper.md` §10
    caveat: by Theorem 4 every step adds $\ge 0$, so partial $G$ is a lower bound on every
    completion; if $G(\pi_b)+\varepsilon_b \le L$ (min lower bound over discarded prefixes)
    $\pi_b$ is *proven* the global argmin over $\mathcal{U}^H$, and always
    $G(\pi_b) - G^* \le \max(\varepsilon_b, G(\pi_b) - L, 0)$.
  - `BeamConfig`: `ScoreMode::{ExpectedFreeEnergy, Gibbs{gamma}}` (C5 energy
    $\gamma g - \ln p(\pi)$), first-action quota (C5 action-marginal coverage), exact
    belief-equivalence dominance merging, budgeted best-first **branch-and-bound refinement**
    (proves or improves optimality), certified pruned roll-outs via `EfeOptions`, scoped
    multi-threaded expansion (`generate_parallel`, bit-identical for any thread count), and
    receding-horizon warm start (`shift_policies` + `generate_seeded`; never worse than the
    best seed). Typed `CandidateError`.
- **`src/work.rs`** — deterministic **per-cycle work accounting** for Theorem 9:
  `CycleWork` (footprint walk, filter, beam seeds/children, learning events,
  selection — measured structural entry visits), the closed-form `theorem9_bound`
  $W(n)$ (exactly affine in $N_S$ for fixed design constants),
  `within_theorem9_bound`, `footprint_of`, and the optional
  `latency_bound_seconds(wcet)` corollary (engineering translation, never a
  real-time claim). Re-exported at the crate root.
- **`examples/prelinguistic_lessons.rs`** — runnable pre-linguistic learning
  demo (paper §L/§M): Lesson L reward/punishment (ignorant likelihood model
  learns which site is good: $A$ separation $0.500/0.500 \to 0.116/0.929$, EFE
  gap $0 \to +9.75$, reward rate $82.5\% \to 92.5\%$) and Lesson M causality
  (ignorant transition model learns that pressing causes the light: causal
  contrast $0 \to 0.661$, EFE gap $0 \to +1.72$, lit rate $97.5\%$ late).
  Run with `cargo run --release --example prelinguistic_lessons`; asserted in
  CI via `tests/verify.rs` §L/§M.
- **`tests/c7_learner.rs`** — C7 regression gates: the §G fixture bit-tight, Theorem 8
  per-event ascent $\ge 0$ over 200-step seeded streams on $A$ and both $B_u$ kernels
  with the closed-form Jensen/Gibbs KL lower bound, exact soft-count closed forms
  (fractional beliefs, $\eta = 0.5$), $\eta$-scaling law ($\alpha(\eta{=}1) - \pi =
  4\,(\alpha(\eta{=}0.25) - \pi)$), convergence of emissions ($A(s,s) > 0.95$) and
  transitions ($B(s{+}1|s) > 0.98$) to the empirical truth, the **C2 composition** —
  `OnlineFilter` beliefs absorbed per episode with immediate commit, bootstrapping the
  wrong 50/50 model to the true 0.9 kernel while re-filtering the same evidence strictly
  better — deferred ≡ immediate parity (with `flush()` row counts and idempotence),
  topology honesty (saturated-row suppression reported exactly, novel-target absorption
  within the degree budget), typed error algebra with atomicity, the `observe` hook ≡
  literal calls, digamma-novelty pass-through, exact soft-count batch LL, and
  `PriorSpec::Centered` refinement semantics.
- **`tests/c8_candidate_generator.rs`** — C8 regression gates: $|\Pi| \le K$ on every
  preset/horizon/beam, exhaustive regime ($K \ge N_U^H$ ⇒ $\Pi = \mathcal{U}^H$ sorted),
  bit-identity of returned evaluations with C4, certificate soundness and the
  suboptimality bound against brute force on random stochastic models (incl. pruned
  roll-outs), branch-and-bound recovering the global argmin within its budget, Gibbs score
  ≡ C5 MAP ranking and habits, quota coverage, merging soundness, warm-start monotonicity,
  thread determinism, §H work independent of $N_S$ and sub-quadratic time, §J closed loop
  (C2 → C8 → C5) reaching the goal.
- **`Emotion/` (`emotion-engine` v0.2.0)** — the pre-existing, verified continuous-state
  emotion engine (label-free affective dynamics, diffusion, admissibility validation,
  NIS / whiteness diagnostics), now consumed as a path dependency of `active-inference`.
- **`tests/c1_generative_model.rs`** — Rust integration, theorem, concurrency,
  $\mathcal{O}(n)$ scaling, and deterministic fuzzing suite.
- **`tests/c2_perception.rs`** — C2 regression gates: §B filtering vs. independent
  brute-force causal posteriors ($<10^{-12}$), joint log-evidence vs. state-path
  enumeration, Theorem 1 VFE saturation at the filter posterior, empirical linear
  $\mathcal{O}(N_S d)$ scaling, `Arc` + threads bit-identity, deterministic line-world
  trajectory, epistemic-foraging belief concentration, and 5000-step log-space
  underflow integrity.
- **`tests/c3_prediction.rs`** — C3 regression gates: Eq. (2) vs. brute-force state-path
  enumeration and the `verify_engine.py` `roll_forward` port ($<10^{-12}$),
  Chapman–Kolmogorov composition, Theorem 3 observation clause, bit-identity of every
  roll-out path with C1 and C2, linear scaling in $N_S$ and $H$, certified pruning
  bounds, `Arc` + threads bit-identity, §J/§K behavioural checks, error paths.
- **`tests/c4_expected_free_energy.rs`** — C4 regression gates: §C Theorem 4 identity and
  sign constraints on every policy/τ (including diffuse beliefs with a non-trivial
  epistemic term), §E / §K published numbers, exactness vs. a dense brute-force reference
  on random sparse models ($<10^{-11}$), bit-identity of every evaluation path (literal,
  streaming, C3 report, beam hook, batch, parallel, `&dyn`, `Arc` + threads), certified
  pruning-error bounds, discount/weight semantics, linear scaling in $N_S$ and $H$, error
  paths.
- **`tests/c5_policy_selection.rs`** — C5 regression gates: §D Theorem-5 verification
  ($\gamma=50$ concentrates on argmin-$G$, $\gamma\to0$ recovers the habit prior with
  linear-in-$\gamma$ TV convergence, $\arg\max q = \arg\min G$ across seven decades of
  $\gamma$), action marginal vs. hand-computed first-action aggregation (sums to one),
  bit-identity of dual-precision posteriors vs. independent calls, exact equivalence of
  `select` / `select_catalog` / `PolicySelector`, softmax vs. the hand-computed Gibbs
  definition ($<10^{-14}$), typed error paths, report audit consistency, precision-clamp
  semantics, and the end-to-end C4 → C5 pipeline on the epistemic-foraging world.
- **`tests/c6_emotion.rs`** — C6 regression gates: exact §F numbers for the affective
  charge and valence update ($-0.0738 \to 0.3113$, $+2.4497 \to 0.0881$), Theorem 6
  Sign Lemma in both directions, Theorem 7 valence direction, one-shot ≡ charge-then-commit
  equivalence, **cross-connect** proofs (continuous Kalman uncertainty shrinks, bottom-up
  felt precision $\to \hat\gamma$ wire, top-down valence forcing moves the continuous
  state, Sign Lemma holds every coupled step, typed config errors), and **end-to-end**
  closed-loop agent runs with the §F line world — including the proof that the policy
  posterior is exactly the C5 softmax at C6's post-emotion precision and that
  $\bar\gamma_{t+1} = \bar\gamma_t e^{-\eta\,\mathrm{AC}_t}$ holds every step.
- **`verify/verify_engine.py`** — stdlib-only Python numerical reference harness
  proving every theorem (§A–§M), including the corrected Theorem-5 habit
  threshold, the Theorem-6 integral form/Popoviciu bound/degeneracies, the
  Theorem-8 conflicting-history counterexample and strong-consistency run, and
  fixture-level §L/§M learning lessons.

## Build & Verification

Zero external dependencies (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`); the
only crate dependency is the in-repo `Emotion/` path dependency (`emotion-engine`):

```bash
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
python3 verify/verify_engine.py
```

## Scope

Discrete-state active inference only. Complexity is $\mathcal{O}(n)$ in time and
storage with no quadratic blow-up (Theorem 9, verified §H–§I).

## Closed-loop quick start (C9)

```rust
use active_inference::{ActionRule, Engine, EngineConfig};
use active_inference::model::line_world;

let mut model = line_world(6, 5, 0.1, 0)?;
let config = EngineConfig {
    horizon: 6,
    beam: 64,
    action_rule: ActionRule::Argmax,
    ..EngineConfig::default()
};
let mut engine = Engine::new(&mut model, config)?;
let decision = engine.step(0)?;
// Apply decision.action in your environment, then feed its next observation back.
assert_eq!(decision.action, 1); // right, toward the goal
```

See the crate-level doctest for a complete environment loop, and `ENGINEERING.md`
§3 C9 for phase ordering, complexity, configuration and failure semantics.

## C10 theorem regression harness

Run `cargo test --locked --test verify` for the §A–§M Rust regression gate —
including §L (reward/punishment learning) and §M (causality learning) on the
production `Engine`, plus the deterministic Theorem-9 work bound (§H).
See [verify/README.md](verify/README.md) for the coverage matrix, optional
performance smoke test, assumptions and mathematical limitations. These tests
provide regression evidence, not a proof or an AGI readiness certification.

The two pre-linguistic lessons are also runnable directly:

```bash
cargo run --release --example prelinguistic_lessons
```
