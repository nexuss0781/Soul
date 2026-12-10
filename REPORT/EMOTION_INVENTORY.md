# Emotion — subsystem study and inventory (read-only)

Scope: the **Emotion** pillar of the `Soul` repository as it exists on branch
`arena/572cb238-soul`. Every claim cites `path` + symbol. Where documentation and
code disagree, code wins and the discrepancy is flagged. "not found" means not
found in the code.

---

### 1. Executive summary (max 30 lines)

- **What it is.** Two coupled affect engines: (a) a label-free **continuous** 2-D
  linear-SDE state `X_t` tracked by an exact Kalman-style filter
  (`Emotion/src/engine.rs::Engine`, `Emotion/src/lib.rs` doc: `dX = (−A(X−μ)+u)dt + L dW`),
  and (b) a **discrete** dual-precision affect where valence `v = ln γ̄`
  (`active_inference/src/affect.rs::Affect`), wired together by the bidirectional
  bridge `active_inference/src/emotion_coupling.rs::EmotionCoupling`.
- **Core loop.** Per decision: compute expected free energies `G` →
  `EmotionCoupling::step(eta, g, habit_logits)`: `AC = E_{γ̂}[G] − E_{γ̄}[G]`,
  `γ̄ ← γ̄·e^{−η·AC}`, then valence drives the continuous engine top-down
  (`u = [gain·v, 0]`, measurement `Y = v`), and the continuous posterior variance
  reads back bottom-up as `γ̂ = clamp(scale/√P₀₀)` for the *next* step. `γ̄` then
  sharpens/flattens policy selection `q(π) = softmax(E − γ̄·G)`
  (`active_inference/src/engine.rs::Engine::step`, `active_inference/src/select.rs::PolicySelector::select`).
- **Core state.** Continuous `(t, u, m, P, ℓ)` (`Emotion/src/engine.rs::EngineState`);
  discrete `(γ̄, γ̂)` (`active_inference/src/affect.rs::Affect`).
- **Main entry points.** `EmotionCoupling::step`, `EmotionCoupling::{snapshot,restore,set_expected_precision}`,
  `Engine::process_detailed` (continuous records), `Affect::{charge,commit,set_inferred}`,
  `SoulModel::practice_with` (host loop, `src/lib.rs`).
- **What persists.** `EMST` file `soul-model.emotion`: 12 big-endian f64 scalars
  `(t, u[2], m[2], P[4], ℓ, γ̄, γ̂)` (`src/memory/emotion.rs::EmotionSnapshot`).
  Perception/learning persist separately (`AIWM`/`ALPH1`).
- **Top 5 integration risks.** (1) Two diverging copies of the engine crate; the
  compiled product uses `active_inference/Emotion`, the richer API lives in root
  `Emotion/`. (2) Reward is hardcoded (C-preference ±6.0, `src/lib.rs::reward_world`)
  and `teacher_signal` never reaches the affect loop. (3) Restore silently swaps in
  `default_affective_params()` and drops diagnostics
  (`Emotion/src/engine.rs::Engine::with_state`). (4) The coupling's physics is fixed
  (dt=1.0, `h=[1,0]`, γ̂ clamp [1e-3, 10], `CouplingConfig` not persisted). (5) The
  continuous engine's health diagnostics are unreachable through `EmotionCoupling`
  (private field), so metacognition cannot see filter health today.

---

### 2. Component inventory

| component | responsibility | key types & functions (exact signatures) | file | depends on | used by |
|---|---|---|---|---|---|
| Model parameters | admissibility of θ = (A, μ, L, m₀, P₀, u₀, t₀) + tolerance | `ModelParams::new(a: Mat2, mu: Vec2, l: Mat2, m0: Vec2, p0: Mat2, u0: Vec2, t0: f64) -> Self`; `validate(&self) -> Result<()>`; `diffusion(&self) -> Mat2` | `Emotion/src/params.rs::ModelParams` | `linalg`, `tolerance` | `Engine`, `SquareRootEngine`, calibration, `EmotionCoupling` |
| Tolerance policy | scale-aware symmetry/PD/PSD checks | `Tolerance { symmetry: f64, positive_definite: f64, positive_semidefinite: f64 }`, defaults `1e-12 / 1e-10 / 1e-10`; `is_symmetric`, `is_positive_definite`, `is_positive_semidefinite` | `Emotion/src/tolerance.rs::Tolerance` | `linalg` | everything validating |
| Spectral decomposition | exact `F_Δ, G_Δ, Q_Δ` basis; `φ(c,Δ) = −expm1(−cΔ)/c` | `Spectral::new(a: &Mat2, tolerance: &Tolerance) -> Result<Self>`; `decay_factors`, `phi_factors`, `phi(c: f64, delta: f64) -> f64`; `reconstruct(spec: &Spectral) -> Mat2` | `Emotion/src/spectral.rs::Spectral` | `linalg`, `tolerance` | `Transition`, `equilibrium`, engines |
| Transition kernel | exact affine SDE transition (Thm 1–3) | `Transition { f: Mat2, g: Mat2, q: Mat2 }`; `from_spectral(spec: &Spectral, d: &Mat2, delta: f64) -> Self`; `compose(later: &Transition, earlier: &Transition) -> Transition`; `apply_mean(&self, m: &Vec2, b: &Vec2) -> Vec2`; `apply_cov(&self, p: &Mat2) -> Mat2` | `Emotion/src/transition.rs::Transition` | `spectral`, `linalg` | `estimation`, `sqrt_filter`, `equilibrium` |
| Equilibrium / coupling theory | `x* = μ + A⁻¹u`, contraction, stationary covariance | `equilibrium_point(a: &Mat2, mu: &Vec2, u: &Vec2) -> Vec2`; `contraction_factor(spec: &Spectral, delta: f64) -> f64`; `stationary_covariance(spec: &Spectral, d: &Mat2) -> Mat2`; `stationary_residual`, `lyapunov_residual` (both `#[allow(dead_code)]`) | `Emotion/src/equilibrium.rs` | `spectral`, `transition`, `linalg` | `estimation::predict_mean_equilibrium`; root re-exports |
| Estimation (Component II) | exact predict / assimilate / densities | `predict_step(m: &Vec2, p: &Mat2, spec: &Spectral, a: &Mat2, mu: &Vec2, d: &Mat2, u: &Vec2, delta: f64) -> Result<Prediction>`; `Innovation::new(m: &Vec2, p: &Mat2, y: f64, h: &Vec2, r: f64) -> Result<Self>`; `assimilate(m, p, innov, h, r) -> (Vec2, Mat2)` (Joseph form); `assimilate_standard(...)`; `observe_update(m_minus, p_minus, y, h, r, tolerance) -> Result<PosteriorUpdate>`; `predict_piecewise(..., segments: &[ForcingSegment], ...)`; `covariance_reduction` | `Emotion/src/estimation.rs` | `transition`, `equilibrium`, `state`, `linalg` | `engine`, `sqrt_filter` |
| Gaussian state / predictive | conditional `N(m,P)`, `N(ŷ, s)`, entropy, Mahalanobis | `GaussianState { m: Vec2, p: Mat2 }` (+ `mmse_trace`, `correlation`, `loewner_dominates`, `project`); `PredictiveDistribution { mean: f64, variance: f64 }` (+ `log_density`, `nis`, `standardized_innovation`) | `Emotion/src/state.rs` | `linalg`, `spectral`, `tolerance` | engines, tests |
| Streaming engine (Joseph) | transactional record loop `(t, u, m, P, ℓ)` | `Engine::new(params: ModelParams) -> Result<Self>`; `Engine::with_state(params: ModelParams, state: EngineState) -> Result<Self>`; `process(&mut self, record: Record) -> Result<Option<Reading>>`; `process_detailed(&mut self, record: Record) -> Result<StepOutcome>`; `process_optional_observation(&mut self, tau: f64, y: Option<f64>, h: Vec2, r: f64) -> Result<Option<Innovation>>`; `process_frame`, `process_batch_atomic`, `predict(&self, tau: f64, u_next: Vec2) -> Result<(Vec2, Mat2)>`, `state(&self) -> EngineState` | `Emotion/src/engine.rs::Engine`, `EngineState`, `StepOutcome`, `TimestampFrame`, `ScalarObservation` | estimation, diagnostics, spectral | `EmotionCoupling` (via `emotion-engine` dep), tests, benches |
| Square-root engine | same math with `P = S Sᵀ`, Givens-QR | `SquareRootEngine::new(params: ModelParams) -> Result<Self>`; `sqrt_predict_step(m, s_factor, spec, a, mu, d, u, delta) -> Result<(Vec2, Mat2)>`; `sqrt_assimilate(m_minus, s_minus, y, h, r) -> Result<(Vec2, Mat2, Innovation)>`; `SqrtStepOutcome` | `Emotion/src/sqrt_filter.rs` | estimation, linalg | facade traits, tests (not used by coupling) |
| Record language | input stream `set_input` / `observe` / `read` | `Record { tau: f64, kind: RecordKind }`; `RecordKind::{SetInput(Vec2), Observe{y,h,r}, Read}`; `Reading { tau, m, p }`; `Record::validate_payload(&self) -> Result<()>` | `Emotion/src/records.rs` | linalg | engines, adapter |
| Sensor adapters | offset removal, 2-channel whitening | `remove_offset(raw_y: f64, offset: f64) -> Result<f64>`; `observe_with_offset(...)`; `WhitenedPair::whiten(...)`, `whiten_with_offset(...)` | `Emotion/src/adapter.rs` | linalg | facade; not used in the lesson loop |
| Diagnostics | O(1) innovation stats; covariance health | `InnovationDiagnostics` (`record(&mut self, innov: &Innovation)`, `count`, `mean_z`, `variance_z`, `skewness_z`, `excess_kurtosis_z`, `lag1_autocorrelation`, `mean_nis`, `max_abs_z`, `reset`); `NumericalDiagnostics { checked_covariances, symmetry_corrections, psd_floor_corrections, max_asymmetry_observed, min_eigenvalue_observed }`; `sanitize_covariance(p, tolerance, context, diagnostics) -> Result<Mat2>`; `check_engine_covariance` (crate-internal) | `Emotion/src/diagnostics.rs` | estimation, tolerance | `Engine`, `SquareRootEngine` |
| Calibration (Component III) | factor parameterization, MLE, identifiability, simulation | `FactorParams`, `FACTOR_VECTOR_LEN`, `model_from_factor_vec(v: &[f64], t0: f64, tolerance: &Tolerance) -> Result<ModelParams>` (`calibration/encoding.rs`); `calibrate`, `calibration_log_likelihood`, `negative_log_likelihood_or_penalty`, `observation_count` (`calibration/likelihood.rs`); `minimize`, `OptimizerConfig` (`calibration/optimizer.rs`); `CoordinateTransform`, `likelihood_invariance_error`, `observability_matrix`, `is_observable`, `is_observable_schedule` (`calibration/identifiability.rs`); `SdeSimulator`, `simulate_observation_stream`, `parameter_recovery_study`, `StudyReport`, `eigenvalue_relative_error` (`calibration/empirical.rs`) | `Emotion/src/calibration.rs` + `Emotion/src/calibration/*` | engine, estimation | calibration examples/tests; not used by the lesson loop |
| Facade traits (root copy only) | object-safe estimator/monitor views | `StreamingEngine` (15 methods incl. `new_from_params`, `process`, `predict_state`), `NumericalHealth` (`tolerance`, `numerical_diagnostics`, `innovation_diagnostics`, `drift`, `diffusion`, `drift_center`, `spectral`), `MonitorableEngine: StreamingEngine + NumericalHealth` (blanket impl) | `Emotion/src/facade.rs::traits` | engine, sqrt_filter | `Emotion/tests/facade_parity.rs`; nothing in `active_inference` uses it |
| Discrete affect (C6) | valence = expected precision; charge; valence update | `ExpectedPrecision::new(gamma: Prob) -> AffectResult<Self>`, `valence(&self) -> Prob`; `Affect::new(expected_gamma: Prob) -> AffectResult<Self>`, `Affect::with_precisions(expected_gamma: Prob, inferred_gamma: Prob) -> AffectResult<Self>`, `charge(&self, g: &[Prob], habit_logits: &[Prob]) -> AffectResult<Prob>`, `commit(&mut self, eta: Prob, ac: Prob) -> AffectResult<Prob>`, `update(&mut self, eta, g, habit_logits) -> AffectResult<Prob>`, `set_inferred(&mut self, gamma: Prob) -> AffectResult<()>`, `satisfies_sign_lemma`, `satisfies_strict_sign_lemma`, `charge_bound(&self, g: &[Prob]) -> AffectResult<Prob>`, `valence_update_direction`; free fn `charge_bound(g: &[Prob], gamma_hat: Prob, gamma_bar: Prob) -> AffectResult<Prob>` | `active_inference/src/affect.rs::Affect`, `ExpectedPrecision`, `ValenceDirection`, `AffectError` | `model::math::softmax`, `Prob = f64` (`active_inference/src/model/types.rs`) | `EmotionCoupling`, `verify.rs` §F |
| Cross-connect bridge | bidirectional discrete ⇄ continuous loop | `EmotionCoupling::new(affect: Affect, params: ModelParams, config: CouplingConfig) -> CouplingResult<Self>`; `with_default_dynamics(affect: Affect) -> CouplingResult<Self>`; `step(&mut self, eta: f64, g: &[f64], habit_logits: &[f64]) -> CouplingResult<CouplingOutcome>`; `snapshot(&self) -> (emotion_engine::EngineState, f64, f64)`; `restore(&mut self, params: ModelParams, state: emotion_engine::EngineState, expected_precision: f64, inferred_precision: f64) -> CouplingResult<()>`; `set_expected_precision(&mut self, gamma: f64) -> CouplingResult<()>`; `continuous_state(&self) -> Vec2`; `continuous_cov(&self) -> Mat2`; `affect(&self) -> &Affect`; `satisfies_sign_lemma(...)`; `CouplingConfig { dt, valence_gain, measurement_noise, precision_scale, precision_floor, precision_cap }` (defaults 1.0, 0.5, 0.2, 1.0, 1e-3, 10.0); `CouplingOutcome`; `default_affective_params() -> ModelParams` | `active_inference/src/emotion_coupling.rs` | `affect`, embedded `emotion_engine` | `active_inference::engine::{Engine, EmotionAgent}` |
| Algorithm-1 orchestrator | perceive→candidates→EFE→emote→select→act→learn | `Engine::step(&mut self, observation: Observation) -> EngineResult<EngineStep>`; `reset(&mut self)`; `snapshot(&self) -> EngineSnapshot`; `restore_snapshot(&mut self, snapshot: &EngineSnapshot) -> EngineResult<()>`; `coupling(&self) -> &EmotionCoupling`; `coupling_mut(&mut self) -> &mut EmotionCoupling`; `set_belief(&mut self, belief: SparseVec) -> EngineResult<()>` | `active_inference/src/engine.rs::Engine`, `EngineSnapshot`, `EngineStep`, `EngineConfig`, `ActionRule` | all C1–C8 + `EmotionCoupling` | `src/lib.rs::SoulModel` |
| Legacy agent | pre-learner loop with the same coupling | `EmotionAgent::step(&mut self, observation: Observation) -> AgentResult<StepReport>`; `EmotionAgentConfig { horizon, eta, coupling }` | `active_inference/src/engine.rs::EmotionAgent` | perceive/efe/select + `EmotionCoupling` | `active_inference/tests/c6_emotion.rs`; not used by `SoulModel` |
| EMST persistence | durable affective-loop state | `EmotionSnapshot { engine: EngineState, expected_precision: f64, inferred_precision: f64 }`; `encode/decode/write/read`; consts `EMOTION_MAGIC = b"EMST"`, `EMOTION_VERSION = 1`, `EMOTION_HEADER_LEN = 16`, `EMOTION_PAYLOAD_LEN = 96`, `EMOTION_ENCODED_LEN = 112` | `src/memory/emotion.rs::EmotionSnapshot` | `active_inference::continuous::EngineState`, `memory::format` | `src/lib.rs::SoulModel` (checkpoint/export) |
| Host lesson (Lesson L) | reward/penalty challenge wiring | `SoulModel::practice_with(&mut self, episodes: usize, steps_per_episode: usize, options: PracticeOptions) -> SoulResult<LessonReport>`; private `SoulModel::decision(...)`; `engine_snapshot_from(snapshot: &EmotionSnapshot) -> SoulResult<active_inference::EngineSnapshot>`; `reward_world() -> SoulResult<SparseGenerativeModel>`; `observe_site(state: usize, rng: &mut u64) -> usize` | `src/lib.rs` | `active-inference`, `memory-systems` | `src/main.rs`, `tests/memory_contract.rs` |

---

### 3. Signals and quantities

`Prob = f64` (`active_inference/src/model/types.rs`). Continuous scalars are `f64`
in arbitrary, explicitly chosen units (`Emotion/src/params.rs::ModelParams` doc:
`A` inverse-time, `u` state/time, `D` state²/time).

| quantity | exact meaning | computed where | range / units | consumed by | stored in memory? (episode fields) |
|---|---|---|---|---|---|
| Valence `v` | `v = ln γ̄`, log of expected precision | `active_inference/src/affect.rs::ExpectedPrecision::valence` / `Affect::valence` | ℝ (log-precision, dimensionless) | `EmotionCoupling::step` (top-down forcing `u = [gain·v, 0]` and observation `Y = v`); `LessonEvent.valence` | yes — `Episode.valence: f64` (`src/memory/episode.rs::Episode`) |
| Expected precision `γ̄` | prior confidence in the action model; the operative gain of `q(π) = softmax(E − γ̄·G)` | owned by `Affect.expected` (`affect.rs::Affect::expected_precision`); updated `γ̄ ← γ̄·e^{−η·AC}` (`Affect::commit`) | `(0, ∞)`, dimensionless | `PolicySelector::select(gamma, ...)` (`active_inference/src/select.rs::PolicySelector::select`, called at `active_inference/src/engine.rs::Engine::step`) | yes — `Episode.expected_precision` |
| Inferred precision `γ̂` | posterior confidence after the current policy evaluation; fed by continuous felt precision | default `= γ̄` (`Affect::new`); overwritten by `Affect::set_inferred`; in the loop: `γ̂ = clamp(precision_scale / √(max(P₀₀,1e-12)), precision_floor, precision_cap)` on the post-assimilation `P` (`active_inference/src/emotion_coupling.rs::EmotionCoupling::step`, step 3) | clamped to `[1e-3, 10.0]` with defaults (`CouplingConfig::default`) | `Affect::charge` of the **next** `step` call | yes — `Episode.inferred_precision` |
| Affective charge `AC` | `AC = E_{γ̂}[G] − E_{γ̄}[G]`, where `E_γ[G] = Σ_π softmax(E − γ(G−G_min))(π)·G(π)` | `active_inference/src/affect.rs::Affect::charge` (private helper `expected_g_under_precision`) | ℝ; bounded by `|AC| ≤ |γ̂−γ̄|·(G_max−G_min)²/4` (`Affect::charge_bound`); `AC = 0` iff `γ̂ = γ̄` or `G` constant (Thm 6, `affect.rs` doc) | `Affect::commit` → γ̄ update; returned in `CouplingOutcome.charge` | yes — `Episode.charge` |
| Continuous state `X_t` | latent affective dynamics `X_t ∈ ℝ²` | maintained as `(m, P)` by `Emotion/src/engine.rs::Engine` | `m ∈ ℝ²`, `P ∈ ℝ²ˣ²`, `P = Pᵀ ⪰ 0` (singular allowed, `Emotion/src/state.rs::GaussianState`) | coupling read-back (`1/√P₀₀`); `CouplingOutcome.continuous_state/continuous_cov` | only in `EMST` (`EmotionSnapshot.engine.m/p`), not per-episode |
| Engine tuple `(t, u, m, P, ℓ)` | processed timestamp, active forcing rate, conditional mean/cov, running conditional log-likelihood | `Emotion/src/engine.rs::EngineState` fields | `t ∈ ℝ`, `u ∈ ℝ²`, `ℓ ∈ ℝ` cumulative | `EmotionCoupling::snapshot`, `EMST` | `EMST` only |
| Innovation `z` / `NIS` / `ℓ_obs` | standardized innovation `z = ν/√s ~ N(0,1)`, `ν = y − hᵀm⁻`, `s = hᵀP⁻h + r`; `ℓ = −½[log 2π + log s + ν²/s]` | `Emotion/src/estimation.rs::Innovation::new` | `z ∈ ℝ`, `s > 0`, `ℓ < 0` typically | `InnovationDiagnostics`; `CouplingOutcome.innovation_z`; cumulative `ℓ` in `EngineState.log_likelihood` | no (only aggregate `ℓ` in EMST) |
| EFE vector `G` | per-candidate expected free energy `G = risk + ambiguity` with `EfeParts { risk, ambiguity, pragmatic, epistemic, total }` | `active_inference/src/efe.rs::EfeParts`; per-set `CandidateSet::g_values()` (`active_inference/src/candidates.rs`) | `G ∈ ℝ` (doc: `G = risk + ambiguity ≥ 0`; pragmatic value `≤ 0` rewards preferred outcomes, `efe.rs` module doc) | `EmotionCoupling::step(eta, g, habit_logits)`; `PolicySelector::select` | no (only downstream valence/charge) |
| Habit logits `E` | prior log-probabilities of policies, `q(π) ∝ exp(E − γ̄G)` | `CandidateSet.habit_logits` (`active_inference/src/candidates.rs`); `PolicySelector::habits` | ℝ per policy | `Affect::charge`, `PolicySelector::select` | no |
| Teacher signal | teacher's non-linguistic comfort/discomfort code | `src/lib.rs::SoulModel::decision`: `teacher_signal: i16 = if rewarded {1} else {-1}`; also written as an Echoic sensory trace `"comfort"/"discomfort"` | `{-1, +1}` in this lesson | **nothing in the engine** — stored and reported only (`LessonEvent.recalled_teacher_signal`, `Episode.teacher_signal`) | yes — `Episode.teacher_signal: i16`, `Episode.teacher_trace_id` |
| World outcome / reward | environment observation `o_t ∈ {0,1}` ("bad"/"good") | `src/lib.rs::observe_site` (90% good at rich site, 10% at lean); reported as `LessonEvent.rewarded`, `Episode.world_outcome`, `Episode.success` | `{0, 1}` | belief filtering (C2), Dirichlet learning (C7), EFE via preferences C | yes — `Episode.world_outcome`, `Episode.success` |
| Recall-modulated precision | host prior `γ̄ ← γ̄·exp(κ·v_recalled)` before a decision | `src/lib.rs::SoulModel::decision` via `EmotionCoupling::set_expected_precision` (`PracticeOptions.recall_gain`) | `(0, ∞)` | next `EmotionCoupling::step` | no (only `LessonEvent.recall_modulated_precision`) |

---

### 4. State, lifecycle, persistence

**Owned state**

| owner | fields | source |
|---|---|---|
| `Emotion/src/engine.rs::Engine` | `t, u, m, p, log_likelihood` + fixed `spec: Spectral, d, a, mu, tolerance` + `innov_diag: InnovationDiagnostics, num_diag: NumericalDiagnostics, last_innovation: Option<Innovation>` | `Emotion/src/engine.rs::Engine` struct |
| `active_inference/src/affect.rs::Affect` | private `expected: ExpectedPrecision`, `inferred: ExpectedPrecision` | `Affect` struct |
| `active_inference/src/emotion_coupling.rs::EmotionCoupling` | private `affect: Affect`, `continuous: ContinuousEngine`, `config: CouplingConfig`, `time: f64` | `EmotionCoupling` struct |
| `active_inference/src/engine.rs::Engine` | `learner, coupling, config, beam_cfg, prior, belief, prev_action, log_evidence, steps, rng: SplitMix64` | `Engine` struct |
| `src/lib.rs::SoulModel` | `world, memory, semantics, rng: u64 = 0xD00D, ticks, evidence: Option<LearningEvidence>, emotion: Option<EmotionSnapshot>` | `SoulModel` struct |

**Initialisation.** Continuous: `Engine::new(ModelParams)` validates θ (`ModelParams::validate`: finiteness, `A = Aᵀ ≻ 0`, `D = LLᵀ ⪰ 0`, `P₀ ⪰ 0`), precomputes `Spectral::new`, sanitizes `P₀` (`check_engine_covariance`). The coupling is always built from `Affect::new(γ₀)` with `γ₀ = EngineConfig.initial_precision` (default `1.0`, `active_inference/src/engine.rs::EngineConfig::default`) and `EmotionCoupling::new(affect, default_affective_params(), config)` which validates `dt > 0`, `measurement_noise > 0`, `precision_scale > 0` (`EmotionCoupling::new`). `default_affective_params()` hardcodes the paper §8 worked instance: `A = [[0.8,0.22],[0.22,0.5]]`, `μ = [0.1,0.05]`, `L = [[0.5477,0],[0.1461,0.4227]]`, `m₀ = [0,0]`, `P₀ = [[0.7,0.15],[0.15,0.45]]`, `u₀ = 0`, `t₀ = 0` (`active_inference/src/emotion_coupling.rs::default_affective_params`).

**Reset semantics.** `active_inference/src/engine.rs::Engine::reset` resets only `belief` (to prior), `prev_action`, `log_evidence`, `steps`; its doc: "Learning (including deferred counts), emotion and RNG state persist". The continuous engine and `Affect` have no reset; `InnovationDiagnostics::reset` exists but is only used by tests. `SoulModel::practice_with` creates a fresh `Engine` per run and calls `engine.reset()` per trial, so valence/γ̄ **accumulate across trials** of one run but restart per `practice_with` call unless restored.

**Snapshot / EMST format.** `src/memory/emotion.rs::EmotionSnapshot::encode`:
`magic "EMST" | version u16 = 1 | flags u16 = 0 | FNV-1a-64 checksum u64 | 12 × f64 (big-endian IEEE-754 bit patterns): t, u[0], u[1], m[0], m[1], P[0][0], P[0][1], P[1][0], P[1][1], log_likelihood, expected_precision, inferred_precision` (order in `EmotionSnapshot::scalars`). Total `112` bytes (`EMOTION_ENCODED_LEN`). `decode` rejects bad magic/version/length/checksum; `validate` requires all values finite, both precisions `> 0`, covariance diagonal `> 0`. Written atomically via `memory::format::write_atomic`; file name `soul-model.emotion` (`src/lib.rs::MODEL_EMOTION_FILE`).

**Restore path.** `src/lib.rs::SoulModel::from_soul_checkpoint` stores `checkpoint.emotion`; `practice_with` then calls `engine.restore_snapshot(&engine_snapshot_from(snapshot)?)` where `engine_snapshot_from` (`src/lib.rs`) builds an `active_inference::EngineSnapshot` with **fabricated** perception state (`belief: SparseVec::point_mass(2, 0)`, `log_evidence: 0.0`, `steps: 0`, `rng: 0x5EED`) and the affective loop from EMST. `Engine::restore_snapshot` (`active_inference/src/engine.rs`) checks belief dimension and calls `EmotionCoupling::restore(default_affective_params(), state, γ̄, γ̂)`, which re-creates the continuous engine via `Engine::with_state` (re-validating `P` against `Tolerance`) and re-installs `Affect::with_precisions(γ̄, γ̂)`; `self.time = state.t`. `Engine::with_state` also enforces `state.t ≥ params.t0` and finite `ℓ` (`Emotion/src/engine.rs::Engine::with_state`).

**Determinism.** No clocks or RNG in `Emotion/` — timestamps come from `Record.tau`; the math is pure `f64` (`Emotion/src/lib.rs` "No third-party dependencies; `#![forbid(unsafe_code)]`"). Discrete-side RNG: `SplitMix64` seeded from `ActionRule::Sample { seed }` (`lesson_engine_config` in `src/lib.rs` uses `0x5EED`; `DEFAULT_ACTION_SEED` for defaults) and `EngineSnapshot.rng` carries its state. Host RNG: `SoulModel.rng` (`splitmix` seeded `0xD00D`, `src/lib.rs`) drives `observe_site`; it is **not** part of any checkpoint. Memory clock is synthetic: `LessonMemory::tick` advances `step_ns` (default `DEFAULT_STEP_NS = 1_000_000_000`, `src/memory/mod.rs`). EMST round-trip is bit-exact (`src/memory/emotion.rs::EmotionSnapshot::decode` uses `f64::from_bits`; test `snapshot_roundtrips_bit_exactly`).

**Numerical-health behaviour.** `Tolerance::default` = `symmetry 1e-12, positive_definite 1e-10, positive_semidefinite 1e-10`, all relative to the matrix infinity-norm (`Emotion/src/tolerance.rs`). `check_engine_covariance` (via `Emotion/src/diagnostics.rs::validate_covariance_impl`) repairs and records only sub-tolerance boundary rounding (`symmetry_corrections`, `psd_floor_corrections` in `NumericalDiagnostics`); materially invalid covariances are hard failures `Error::CovarianceNotPsd`. Failure modes (`Emotion/src/error.rs::Error`): `InvalidParameters`, `InvalidRecord`, `TimestampRegression`, `InvalidVariance`, `NonFinite`, `CovarianceNotPsd`, `NumericalOverflow`. Rejected records leave state untouched (transactional, `Engine::process_detailed` stages then commits; tested by `Emotion/tests/engine_semantics.rs::rejects_invalid_records_atomically`).

**What survives a restart / what does not.** Survives: `(t, u, m, P, ℓ, γ̄, γ̂)` (EMST). Does **not**: `InnovationDiagnostics` and `NumericalDiagnostics` and `last_innovation` (reset to fresh in `Engine::with_state`, `Emotion/src/engine.rs`), `CouplingConfig` (dt, gain, noise, clamps) and `eta` (never serialized), the continuous `ModelParams` (restore always passes `default_affective_params()`), belief/prev_action/log_evidence/steps/RNG (not in EMST — `engine_snapshot_from` fabricates them; its doc comment states only the affective loop crosses the checkpoint).

---

### 5. Couplings to the other two pillars

**Crate-level dependency direction (acyclic):** `soul-model` (`src/lib.rs`) → `active-inference` (`active_inference/`) → `emotion-engine` (`active_inference/Emotion`, path dep `active_inference/Cargo.toml: emotion-engine = { path = "Emotion" }`); `soul-model` → `memory-systems` (`memory/facade`). `active_inference` re-exports the engine as `pub use emotion_engine as continuous` (`active_inference/src/lib.rs:276`). `src/memory/emotion.rs` imports `active_inference::continuous::EngineState` — i.e. the **embedded** copy's type. The `memory` workspace has no dependency on Emotion.

**Call sites into the emotion subsystem (who calls whom):**

| caller | call | direction | file + symbol |
|---|---|---|---|
| policy loop | `self.coupling.step(self.config.eta, &g, &set.habit_logits)?` | active inference → emotion | `active_inference/src/engine.rs::Engine::step` |
| legacy agent | `self.coupling.step(self.eta, &g, &habit)?` | active inference → emotion | `active_inference/src/engine.rs::EmotionAgent::step` |
| selection feedback | `selector.select(emotion.expected_precision, &g, &set.habit_logits)` — `γ̄` is the gain of `softmax(E − γ̄G)` | emotion → active inference (same step) | `active_inference/src/engine.rs::Engine::step`; `active_inference/src/select.rs::PolicySelector::select` |
| bottom-up feedback | `felt = 1/√P₀₀`, `hat = clamp(precision_scale·felt, floor, cap)`, `self.affect.set_inferred(hat)` — used by the **next** charge | emotion continuous → discrete | `active_inference/src/emotion_coupling.rs::EmotionCoupling::step` (step 3) |
| host memory prior | `engine.coupling_mut().set_expected_precision(γ̄·exp(κ·v_recalled))` | memory (episode valence) → emotion | `src/lib.rs::SoulModel::decision` |
| checkpoint | `engine.restore_snapshot(&engine_snapshot_from(snapshot)?)` | memory (EMST) → emotion | `src/lib.rs::SoulModel::practice_with`; `src/lib.rs::engine_snapshot_from` |
| checkpoint capture | `let snapshot = engine.snapshot(); self.emotion = Some(EmotionSnapshot::new(snapshot.continuous, snapshot.expected_precision, snapshot.inferred_precision))` | emotion → memory | `src/lib.rs::SoulModel::practice_with` |
| persistence | `emotion.write(&directory.join(MODEL_EMOTION_FILE))` | emotion state → disk | `src/lib.rs::SoulModel::export_knowledge_with_evidence` |
| episode recording | `record.valence = decision.valence; record.expected_precision = …; record.inferred_precision = …; record.charge = decision.charge` | emotion telemetry → memory | `src/lib.rs::SoulModel::decision`; `src/memory/episode.rs::Episode` |

**Circularity.** No crate-level cycles. Within one `step` there is an intentional one-step-delayed feedback loop: `γ̂(t−1)` → `AC(t)` → `γ̄(t)` → `q(π)(t)` → action; `P₀₀(t)` → `γ̂(t)` (see ordering comment at `active_inference/src/engine.rs::Engine::step`, "Emotion runs before selection on the updated precision", `active_inference/src/engine.rs` module doc). `EmotionCoupling::step` documents the same order (steps 1–3 in its doc).

**Lifetime / borrow constraints.** `Engine<'m, M: MutableGenerativeModel>` holds `learner: Learner<'m, M>` borrowing `&'m mut M` (the `SparseGenerativeModel` inside `SoulModel`), so `SoulModel::practice_with` builds `Engine::new(&mut self.world, config)` per run and cannot touch `self.world` while the engine lives. `EmotionCoupling` owns its `Affect` and `ContinuousEngine` (no borrows), which is what allows `coupling_mut()` to be handed out (`active_inference/src/engine.rs::Engine::coupling_mut`). `Affect` fields are private; the only mutable handles are `commit`, `update`, `set_inferred` (`active_inference/src/affect.rs`), and through the coupling only `set_expected_precision` and the internal `step`. `EmotionCoupling`'s `continuous: ContinuousEngine` field is **private** with no accessor returning `&ContinuousEngine`.

---

### 6. The two copies — divergence report

`diff -rq Emotion/ active_inference/Emotion/` (excluding `Documentation/`, which exists only in the root copy):

| file | root `Emotion/` | embedded `active_inference/Emotion/` | semantic impact |
|---|---|---|---|
| `src/facade.rs` | **present** (553 lines) | **absent** | root adds `facade::*` namespace, `StreamingEngine`, `NumericalHealth`, `MonitorableEngine` traits + impls for `Engine`/`SquareRootEngine`, `constants::STATE_DIMENSION`, `VERSION`; embedded has none of it |
| `src/lib.rs` | adds `pub mod facade`, `pub mod prelude`; re-exports `congruence_aligned_errors`, `congruence_alignment`, `eigenvalue_relative_error`, `model_from_factor_vec`, `negative_log_likelihood_or_penalty`, `observation_count`, `lyapunov_residual`, `stationary_residual`, `reconstruct` | no `facade`/`prelude`; fewer root re-exports | API surface only; runtime math identical. Anything doing `use emotion_engine::prelude::*` or `emotion_engine::facade::…` compiles only against the root copy |
| `src/calibration.rs` | re-exports `congruence_aligned_errors, congruence_alignment, eigenvalue_relative_error` from `empirical` | does not re-export those three (but `eigenvalue_relative_error` is still reachable as `calibration::empirical::eigenvalue_relative_error`) | API surface only |
| `src/calibration/empirical.rs` | new `pub fn congruence_alignment(true_model: &ModelParams, fitted: &ModelParams) -> Mat2`; `congruence_aligned_errors` promoted to `pub` with docs | `congruence_aligned_errors` is private `fn`; no `congruence_alignment` | API surface only; identical error math (root refactored the private fn to call the new public one) |
| `src/sqrt_filter.rs` | `SqrtStepOutcome::{predicted_covariance, posterior_covariance}`; `SquareRootEngine` gains `num_diag: NumericalDiagnostics` + `tolerance()`, `numerical_diagnostics()`, `predict_state()`, `predictive_distribution()`; records health telemetry per commit | none of the above (no `NumericalDiagnostics` in the sqrt engine) | root `SquareRootEngine` implements `NumericalHealth` and can feed monitors; embedded cannot (its facade-less world never needed it) |
| `tests/facade_parity.rs` | present (`trait_route_is_formulation_independent`, `square_root_engine_matches_joseph_accessors`, `sqrt_step_outcome_reconstructs_covariances`, `streaming_engine_is_object_safe`) | absent | test coverage only (root 100 tests vs embedded 86 per `Todo.md`) |
| `README.md` | documents the facade/prelude | does not | documentation only (consistent with each copy's code) |
| all other files (`engine.rs`, `state.rs`, `estimation.rs`, `transition.rs`, `spectral.rs`, `equilibrium.rs`, `tolerance.rs`, `diagnostics.rs`, `adapter.rs`, `records.rs`, `linalg.rs`, `error.rs`, `params.rs`, `calibration/{encoding,identifiability,likelihood,optimizer}.rs`, all tests except `facade_parity.rs`, benches, examples) | byte-identical | byte-identical | — |

**What is compiled today.** `active_inference/Cargo.toml` points at `path = "Emotion"` (relative to `active_inference/`), so the **embedded** copy is the one in every build: `EmotionCoupling` (`use emotion_engine::{Engine as ContinuousEngine, …}` at `active_inference/src/emotion_coupling.rs`), `active_inference::continuous` (`active_inference/src/lib.rs:276`), and `src/memory/emotion.rs::EmotionSnapshot`'s `EngineState` type are all the embedded type.

**Recommendation: the root `Emotion/` copy should be authoritative.** Rationale: it is a strict superset (same math byte-for-byte in all runtime-relevant files except the additive sqrt telemetry), it carries the monitoring surface the future metacognition wrapper needs (`facade::traits::MonitorableEngine`, `NumericalHealth`), and its test suite is larger. **What breaks if the wrong (embedded) copy is chosen:** (a) `StreamingEngine`/`NumericalHealth`/`MonitorableEngine`, `prelude`, `facade::*` do not exist — any unified-model code written against them fails to compile; (b) `SquareRootEngine` cannot report `NumericalHealth` (no `numerical_diagnostics()`); (c) the public congruence/recovery diagnostics (`congruence_alignment`, `congruence_aligned_errors`) are missing from the API. **What breaks if the root copy is adopted carelessly:** the two are distinct crate instances with identical names — `Emotion::EngineState` and `active_inference::continuous::EngineState` are *different types*; `src/memory/emotion.rs` would need its import re-pointed, or `active_inference/Cargo.toml` switched to `path = "../Emotion"` so `pub use emotion_engine as continuous` resolves to the root crate; otherwise `EMST` encode/decode will not type-check against the root engine's state.

---

### 7. Metacognition visibility

**Observable today** (a future metacognition wrapper can read these without new plumbing):

| what | how | source |
|---|---|---|
| per-step full telemetry: `g`, `EfeParts`, posterior, action marginal, `expected_precision`, `inferred_precision`, `valence`, `charge`, learning audit, work accounting, `log_evidence` | `active_inference/src/engine.rs::EngineStep` returned by `Engine::step` | `Engine::step` |
| per-step affect report: `valence, charge, expected_precision, inferred_precision, continuous_state (m), continuous_cov (P), innovation_z, log_likelihood` | `active_inference/src/emotion_coupling.rs::CouplingOutcome` (also nested in `EngineStep.emotion`) | `EmotionCoupling::step` |
| current affect values | `Engine::{expected_precision, inferred_precision, valence}`, `EmotionCoupling::{expected_precision, inferred_precision, valence, continuous_state, continuous_cov, affect}` | `active_inference/src/engine.rs`, `emotion_coupling.rs` |
| Theorem-6/7 audits (sign lemma, strictness, charge bound, valence direction) | `Affect::{satisfies_sign_lemma, satisfies_strict_sign_lemma, charge_bound, valence_update_direction}`; `EmotionCoupling::satisfies_sign_lemma` | `active_inference/src/affect.rs`, `emotion_coupling.rs` |
| resumable state snapshots | `Engine::snapshot() -> EngineSnapshot` (includes `continuous: EngineState`, both precisions, belief, rng); `EmotionCoupling::{snapshot, continuous_state_snapshot}`; `EmotionSnapshot`/EMST | `engine.rs`, `emotion_coupling.rs`, `src/memory/emotion.rs` |
| host-level per-step events incl. recall/modulation | `src/lib.rs::LessonEvent` (21 fields) and `src/memory/episode.rs::Episode` records | `src/lib.rs`, `src/memory/episode.rs` |
| continuous filter diagnostics **if** you construct a continuous `Engine` yourself | `Engine::{innovation_diagnostics, numerical_diagnostics, last_innovation, state, gaussian_state, spectral, tolerance, observation_count}` | `Emotion/src/engine.rs` |

**Not observable — would need a new read path:**

1. **Continuous engine health through the coupling.** `EmotionCoupling.continuous` is private with no `&ContinuousEngine` accessor (`active_inference/src/emotion_coupling.rs`), so `InnovationDiagnostics`, `NumericalDiagnostics`, `last_innovation`, `observation_count` of the live filter are unreachable from `Engine::coupling()`. Only `CouplingOutcome.innovation_z`/`log_likelihood` surface per step.
2. **Per-record continuous telemetry.** `Emotion/src/engine.rs::StepOutcome` (`m_minus`, `p_minus`, `Innovation`, `Reading`) is produced per record inside `EmotionCoupling::step` but only its summary is kept (`CouplingOutcome`); no event stream/hook exists.
3. **The live `CouplingConfig` and `eta`.** `EmotionCoupling.config` and `Engine.config.eta` are reachable (`Engine::config()` exists; `EmotionCoupling` has **no** config getter) — the clamp bounds/`dt`/gain are not readable from the coupling.
4. **Pre-charge inputs.** The `g`/`habit_logits` vectors seen by the charge are only visible at the `EngineStep` level (`g` is exposed; `set.habit_logits` is **not** in `EngineStep` — "not found" as a reported field).
5. **History.** Nothing retains past `CouplingOutcome`s or the η/charge time series; memory keeps only the per-episode scalars (`valence`, `charge`, precisions) in `Episode`.
6. **No metacognition module exists** in the repository ("metacognition" not found in code; only "monitor"-adjacent wording in `Emotion/src/facade.rs::traits::NumericalHealth` doc).

---

### 8. Candidate clean tools for the transformer teacher

Candidate operations only. "Exists" = callable today via a public API (possibly with adapter code); "must be built" = no path exists.

| candidate tool | purpose | inputs | outputs | side effects | exists today? | notes |
|---|---|---|---|---|---|---|
| `read_affect_state` | teacher/metasystem observes the full affect state | none | `{valence, γ̄, γ̂, last_charge, m, P, innovation_z, log_likelihood}` | none | **exists** (compose `EmotionCoupling::{valence, expected_precision, inferred_precision, continuous_state, continuous_cov}` + `CouplingOutcome`/`EngineStep.emotion`) | needs one aggregate struct; charge is not stored — keep the last `CouplingOutcome` |
| `read_health` | numerical/innovation health of the continuous filter | none | `InnovationDiagnostics` + `NumericalDiagnostics` summary | none | **must be built** | blocked by gap 1 in §7 (no accessor through `EmotionCoupling`); a `continuous(&self) -> &ContinuousEngine` getter would fix it |
| `apply_outcome` | deliver a reward/punishment outcome to the affect loop | `outcome` (or teacher signal) | updated affect state | advances the loop | **must be built** | **FLAG: reward would be hardcoded rather than taught** if this maps reward directly to `AC` or `γ̄`. Today reward enters only as (a) world observation `o_t` (filtering/learning) and (b) the *preference* structure `C` — `PreferenceFactor::goal_seeking(2, 1, 6.0, -6.0)` is hardcoded in `src/lib.rs::reward_world`, and `teacher_signal` is derived from the outcome (`SoulModel::decision`) and never touches the engine. A teachable design must let the teacher shape `G` (e.g. `C` preferences / habit logits) or supply outcomes as observations, not patch `AC` |
| `step_emotion` | run one affect update given a plan evaluation | `eta, g[], habit_logits[]` | `CouplingOutcome` | advances continuous clock by `config.dt`, updates `γ̄`, `γ̂` | **exists** (`EmotionCoupling::step`) | exposes internal `G` units; the unified model may prefer `step_with_policies(model, policies)` wrapping `evaluate_policies` |
| `set_precision_prior` | host/teacher biases `γ̄` before a decision (e.g. recalled valence) | `gamma > 0` | ok | overwrites `γ̄` (preserves `γ̂`) | **exists** (`EmotionCoupling::set_expected_precision`) | documented as outside Algorithm 1 |
| `set_inferred_precision` | override the bottom-up read (ablations, teaching) | `gamma > 0` | ok | overwrites `γ̂` | **exists on `Affect` only** (`Affect::set_inferred`); **must be built** on the coupling | `EmotionCoupling` does not forward it |
| `commit_charge` | apply `γ̄ ← γ̄e^{−η·AC}` with a supplied `AC` (teacher-computed) | `eta, ac` | new valence | updates `γ̄` | **exists** (`Affect::commit`) | reachable via `EmotionCoupling::affect()`… actually `affect()` returns `&Affect` (immutable) — a `&mut Affect` or forwarding method **must be built** |
| `snapshot_state` / `restore_state` | checkpoint/restore the whole affective loop | — / `(EngineState, γ̄, γ̂)` (+ config?) | `EmotionSnapshot` / ok | restore re-creates the continuous engine | **exists** (`EmotionCoupling::{snapshot,restore}`, `EmotionSnapshot`, `EMST`, `EngineSnapshot`) | restore does not carry `CouplingConfig`/`eta` (see §9) |
| `predict_affect` | read-only forking/counterfactual of the affect trajectory | future `g`, horizon | projected `(γ̄, v)` trajectory | none | **partially exists** | `Engine: Clone` (doc: "fork counterfactual state trajectories", `Emotion/src/engine.rs::Engine`) + `Affect: Clone` make a pure `preview` cheap to build on `EmotionCoupling` (clone is not currently exposed on the coupling — it derives `Clone`, so it is) |
| `calibrate_engine` | fit `(A, μ, L, …)` from a recorded stream | `ObservationStream`, `OptimizerConfig` | `CalibrationResult` (with `standard_errors`) | none (pure) | **exists** (`Emotion/src/calibration.rs::calibrate`, `CalibrationResult::standard_errors`) | unused by the lesson loop today; the natural way to stop hardcoding `default_affective_params()` |

---

### 9. Gaps, duplications, conflicts

**Duplications**
1. Two byte-near-identical `emotion-engine` crates (see §6). `Todo.md` ("Test the emotion engine (both copies)") shows this is deliberate today, but it doubles maintenance and forks the type identity of `EngineState`.
2. Two orchestrators with the same coupling: `EmotionAgent` (legacy, `active_inference/src/engine.rs`) and `Engine` (Algorithm 1). `SoulModel` uses only `Engine`.
3. `Affect::update` (`affect.rs`) duplicates the charge+commit sequence that `EmotionCoupling::step` performs inline; unused by production code.

**Conflicts / correctness traps**
4. **Restore parameter swap.** `Engine::restore_snapshot` passes `default_affective_params()` to `EmotionCoupling::restore` (`active_inference/src/engine.rs::restore_snapshot`), so a coupling built with non-default `ModelParams` silently reverts to defaults on resume. Also `EmotionCoupling::restore` replaces `self.continuous` *before* validating the restored precisions — an invalid precision returns `Err` after the continuous engine has already been swapped (partial mutation on error path).
5. **Diagnostics vanish on restore.** `Emotion/src/engine.rs::Engine::with_state` restarts `InnovationDiagnostics`, drops `last_innovation`, and starts `NumericalDiagnostics` fresh — a resumed run's health counters are not the uninterrupted run's.
6. **EMST omits `CouplingConfig` and `eta`.** dt=1.0, gain=0.5, noise=0.2, γ̂ clamps are construction-time config not in the snapshot; a resume with different config diverges while claiming "exact resume" (`EmotionCoupling::restore` doc: "the loop's next step behaves exactly as the un-interrupted loop's would" — true only for identical config).
7. **"Exact resume" is scoped to the affect loop only.** `src/lib.rs::engine_snapshot_from` fabricates belief/`log_evidence`/`steps`/`rng` (`point_mass(2,0)`, `0.0`, `0`, `0x5EED`); `SoulModel.rng` (environment draws) restarts at `0xD00D` on resume. The acceptance test `the_affect_loop_survives_a_checkpoint_exactly` (`src/lib.rs` tests) asserts equal *action sequences* across different environment draws — it passes for this lesson but is not a general exact-resume guarantee for the full trajectory.
8. **Teacher signal is inert.** `Episode.teacher_signal` / the Echoic `"comfort"/"discomfort"` trace (`SoulModel::decision`) are recorded but consumed by nothing; the affect update sees only `G`. The doc in `src/lib.rs` acknowledges they are "separately addressable even though this first lesson correlates them" — but no code path lets them differ in influence.
9. **γ̂ clamp saturation.** `precision_cap = 10.0` (`CouplingConfig::default`) bounds `1/√P₀₀`; once `P₀₀` is small the bottom-up signal saturates and `AC` can only move through `G`, silently limiting Theorem-7 dynamics (no diagnostic for clamp hits).

**Missing pieces**
10. No reward/teacher input channel into the affect loop (see §8 `apply_outcome` flag).
11. No read path from metacognition to continuous health diagnostics (§7 item 1).
12. `habit_logits` are not reported in `EngineStep` (only `g` and posteriors) although they enter the charge.
13. `active_inference/tests/verify.rs` has an affect section (`section_f_affective_charge_and_update`) but **no coupling section** — cross-connect guarantees live in `active_inference/tests/c6_emotion.rs` and `emotion_coupling.rs` unit tests instead (coverage note, not a bug).

**Doc/code observations**
14. No contradiction found inside the studied surface: root `Emotion/README.md` + `Emotion/Documentation/*` document the root copy's facade, which the embedded copy indeed lacks; `src/lib.rs`'s claims about P1 recall modulation match `PracticeOptions.recall_modulates_precision`. Flag: `Emotion/src/lib.rs`'s crate doc links "the mathematics specification in `paper.md`" and `paper.md` exists only in each crate dir — fine — but `Emotion/Documentation/API_REFERENCE.md` etc. exist only for the root copy, so documentation of the *compiled* engine is effectively absent (its README points at root-only modules in the root copy only).

---

### 10. Only-if-needed external patterns

**None needed.** The gaps above are seam/plumbing gaps (an outcome channel, a diagnostics read path, snapshot completeness), not missing affect architectures: the shipped design already instantiates the dual-precision affective-filter architecture of Hesp et al. (2021) — cited as the basis in `active_inference/src/affect.rs` module doc — plus a label-free continuous SDE substrate. Adding an external emotion architecture (e.g. categorical appraisal or PAD-style dimensional models) would conflict with the label-free contract (`Emotion/src/lib.rs`: "no emotional categories, no classifiers, no thresholds"). If the designer later wants teacher-taught rather than hardcoded reward, the enabling pattern is *learned preferences* (learning the `C` factor), which is a learning-scheme decision for the unified model, not an emotion architecture.

---

### 11. Minimal first integration slice

**Seam.** Give the future unified model exactly one Emotion port — a thin trait wrapping the existing `EmotionCoupling` (no new math):

```text
trait AffectPort {
    fn read(&self) -> CouplingOutcome;                     // §8 read_affect_state
    fn step(&mut self, eta, g, habits) -> CouplingOutcome; // EmotionCoupling::step
    fn set_precision_prior(&mut self, gamma: f64);         // EmotionCoupling::set_expected_precision
    fn snapshot(&self) -> EmotionSnapshot;                 // existing EMST payload
    fn restore(&mut self, s: &EmotionSnapshot) -> Result<()>;
}
```

Implement it over `EmotionCoupling` (single copy after §6 resolution: re-point `active_inference/Cargo.toml` to root `Emotion/` and re-point `src/memory/emotion.rs`'s `EngineState` import). Reuse `EMST` unchanged for persistence; do **not** add an outcome tool in this slice (keeps reward semantics out of the first seam).

**Acceptance test.** Extend `the_affect_loop_survives_a_checkpoint_exactly` (`src/lib.rs` tests) to the trait surface: run `k` `(g, habit)` steps through `AffectPort`, `EmotionSnapshot::encode/decode` round-trip, `restore`, then `m` more steps; assert the sequences of `(valence, charge, γ̄, γ̂, m, P, ℓ)` are **bit-identical** (`to_bits` equality, as `snapshot_roundtrips_bit_exactly` does in `src/memory/emotion.rs` tests) to an uninterrupted run with the same inputs, and that `read()` before and after the round-trip matches. This proves the seam preserves the exact-resume guarantee the pillar already claims (`EmotionCoupling::restore` doc).

---

### 12. Open questions

1. **Copy unification.** Adopt root `Emotion/` as authoritative (§6) — but decide how: switch the `active_inference` path dep to `../Emotion`, or move the root crate into the workspace members (it is currently `exclude`d in `Cargo.toml` `[workspace]`)? Type identity of `EngineState`/`ModelParams` depends on this.
2. **Reward ownership.** Should the teacher's reward/penalty enter as (a) outcomes learned through `A`/likelihood (today), (b) preferences `C` (today, hardcoded ±6.0 in `reward_world`), or (c) a new affect input? If (c), the "taught, not hardcoded" constraint of §8 applies — who computes `AC`, the baby or the teacher?
3. **`γ̂` semantics.** Keep `clamp(scale/√P₀₀, 1e-3, 10.0)`? Learn `precision_scale`/bounds? Surface clamp saturation? (`CouplingConfig`, `EmotionCoupling::step`.)
4. **Snapshot completeness.** Should `EMST` v2 carry `CouplingConfig`, `eta`, and/or the continuous `ModelParams` so "exact resume" is config-independent? (gaps 5–6.)
5. **Clock policy.** The coupling advances its own `time += dt` (default 1.0) while the lesson uses a synthetic ns clock (`LessonMemory::tick`). Should the unified model drive `Record.tau` from the lesson clock / transformer token time instead? (`EmotionCoupling::step`, `src/memory/mod.rs::DEFAULT_STEP_NS`.)
6. **Observation geometry.** Valence is measured with fixed `h = [1.0, 0.0]`, `r = measurement_noise` (`EmotionCoupling::step`). Should the second continuous coordinate be given meaning (e.g. arousal/effort) and more sensors (`ScalarObservation`, `TimestampFrame`) exposed to the teacher?
7. **Diagnostics retention.** Do metacognition/teacher need `InnovationDiagnostics` continuity across restores, and should `Engine::with_state` accept them? (`Emotion/src/engine.rs::Engine::with_state`.)
8. **Orchestrator choice.** Fold `EmotionAgent` into `Engine` or keep both? Which one does the transformer teacher call? (`active_inference/src/engine.rs`.)
9. **RNG resume.** Is exact environmental replay required (persist `SoulModel.rng` / `SplitMix64` state in the checkpoint), or is affect-loop-only resume the contract? (gap 7.)

**Coverage checklist**

- *Files actually read (full or substantive sections):* `Emotion/src/{lib,engine,state,params,estimation,transition,facade}.rs` (full); `Emotion/src/{tolerance,diagnostics,equilibrium,records,sqrt_filter,error,spectral}.rs` (substantial sections); `Emotion/src/adapter.rs`, `Emotion/src/linalg.rs`, `Emotion/src/calibration.rs`, `Emotion/src/calibration/empirical.rs` (signature-level + diff); `active_inference/src/{affect,emotion_coupling}.rs` (full); `active_inference/src/engine.rs` (full); `active_inference/src/lib.rs` (exports section); `active_inference/src/select.rs` (`PolicySelector::select` region); `active_inference/src/efe.rs` (`EfeParts`), `active_inference/src/candidates.rs` (signature level); `src/lib.rs` (full); `src/memory/emotion.rs` (full); `src/memory/episode.rs` (schema); `src/memory/mod.rs` (exports); `Emotion/tests/engine_semantics.rs` (identical in both copies; all 9 tests surveyed); `Emotion/tests/facade_parity.rs` (test names + assertions); `active_inference/tests/verify.rs` (affect §F, selection §D, surrounding sections); `active_inference/tests/c6_emotion.rs` (grep-level); Cargo manifests (`Cargo.toml`, `Emotion/Cargo.toml`, `active_inference/Cargo.toml`, `active_inference/Emotion/Cargo.toml`); `Todo.md` (header); full `diff -rq` + targeted `diff -u` of the two copies.
- *Files not found:* none of the named study files were missing. (`facade.rs` in `active_inference/Emotion/src/` — expected absent, confirmed; no `metacognition` module anywhere; `EmotionAgent` is real; "not found": `habit_logits` in `EngineStep`, any reward/teacher input to the affect loop, any config getter on `EmotionCoupling`.)
- *Areas left unknown (deliberately):* internals of `calibration/{optimizer,likelihood,encoding,identifiability}.rs`, `linalg.rs` algorithm bodies, `sqrt_filter.rs` Givens details beyond signatures, `Emotion/benches`/`examples`, `Emotion/Documentation/*` body text, `Perception/Text`, the `memory` workspace crates (`Long-Term-Memory` etc.), `active_inference/src/facade.rs`, `active_inference/src/work.rs`, non-affect sections of `verify.rs`, `src/main.rs`, `tests/memory_contract.rs`.
