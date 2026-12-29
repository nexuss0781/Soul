# Vision v0 Foundation: A Bounded, Streamed Low-Level Visual-Token Learning Layer for the Soul Active-Inference Child

**Document:** `PERCEPTION/VISION/SPEC/PAPER.md`
**Status:** Formal design specification (source of truth; docs-only, no implementation)
**Subordinate plan:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`
**Repository base:** `nexuss0781/Soul` (branch merge-base `main` @ `2ab2b2a`; `main` tip also carries the review harnesses under `PERCEPTION/VISION/HARNESS/`)
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` are unchanged.

> **Scope statement.** This document specifies the **Vision v0 foundation**: a bounded, real-time, self-supervised layer that turns a raw RGB camera stream into a small, stable set of discrete visual observation tokens and a principled learning-input gate, prior to and feeding the existing discrete-state active-inference core (`active_inference`). It is a *low-level visual tokenizer / first-perception building block*, not a complete human-level vision system. Long-term human-quality vision is the stated intent (§1.2), and an explicit, evidence-triggered upgrade path (§10) is defined; no v0 acceptance gate asserts human-quality perception.

---

## 1. Intent, Scope, and Boundaries

### 1.1 Fixed intent (do not change)

Design the grounded, streamed **vision perception layer** for the Soul child's small learning room: raw camera frames → learned visual representation → stable discrete observation tokens → learning input gate → first vision learning → clean interface to the existing discrete-state active-inference core and future multimodal fusion. Learning must be real and self-supervised, not hand-coded object labels, if/else perception rules, or teacher-supplied world truth.

### 1.2 Long-term intent vs. v0 deliverable

- **v0 deliverable (this document):** a streamed, bounded-memory, bounded-latency, deterministic low-level visual tokenizer that (a) learns its representation, codebook, temporal predictor, and input-gate threshold from raw experience; (b) emits a stable discrete observation index `o_t` and structured metadata; (c) runs an autonomous first-vision-learning sequence before the child consumes tokens; (d) defines a principled learning-input gate free of hard-coded if/else perception rules.
- **Long-term intent (aspirational, not claimed here):** richer perception with view/translation invariance, object-centric or slot-based representations, motion and depth reasoning. Reached only via the upgrade path (§10) when v0 evidence triggers it.

### 1.3 Hard constraints and boundaries

1. **Docs-only.** No implementation, tests, benchmarks, fixtures, workflows, dependencies, or other repo files are changed by this document.
2. **Frozen surface.** The 13 JSON teacher tools (`perceive_text`, `observe_passive`, `run_lesson`, `signal_teacher`, `request_probe`, `recall_context`, `recall_by_key`, `memory_health`, `checkpoint`, `resume`, `reinforce`, `forget`, `replay`) are unchanged. Perception never writes raw `A`/`B`/`C`/`D`/`E` factors.
3. **Self-supervised only.** No hand-coded object labels, no if-else perception rules, no teacher world truth. Probe labels `Y_t` used only for evaluation (held out from the algorithm; §9.2, §8.4).
4. **No quadratic bottleneck.** Time and memory are linear in stream length `T`, pixels `P`, and vocabulary `V` (Theorem 2, §6).
5. **Honesty contract (`Curriculum.md` §0–§2).** Provenance, held-out evaluation, control conditions, improving model evidence, and persistence across checkpoint/resume are preserved.

### 1.4 Grounding in the existing repository

- `ROADMAP.md` Phase 1 Vision: RGB frames (v0: 64×64) at 10–20 Hz compressed into a small discrete vocabulary (16–64 codes); raw frames retained only in a bounded sensory buffer for encoder replay.
- `active_inference/src/model/types.rs`: `Observation = usize`, `Action = usize`, `State = usize` — the core consumes discrete observation indices, not pixels.
- `active_inference/src/model/factored.rs`: `FactoredSpace::new(cardinalities)` composes discrete modalities via row-major strides with checked cardinality overflow. Used here to compose the vision observation modality with future modalities.
- `SPECS/UNIFIED_DESIGN.md` / `INTERCONNECTION.md`: `UnifiedAgent` owns the generative model; engines/learners borrow `&mut M`; perception must not hold or mutate `C`/`E`.
- The `active_inference` crate internally labels its own components `C1–C9`; this vision document uses the disjoint label set **VP-1 … VP-9** to avoid any name clash.

---

## 2. Measurable Acceptance Properties (v0 floor gates)

"Quality" is defined as falsifiable acceptance properties. These are **v0 floor gates for a visual tokenizer**, not claims of human-level perception. Estimators are defined in §7.2.1 and §9; CIs are Wilson score intervals (§9.2).

| ID | Criterion | Operational metric | v0 target | Classification |
|---|---|---|---|---|
| **HQ-1** | Temporal token stability | Frame-to-frame agreement `Pr[z_t = z_{t−1}]` on the held-out **jitter arm** (§9.2–§9.3): consecutive structurally-valid frame pairs, `ABSTAIN` counted as a token value | per-seed Wilson 95% lower bound ≥ 0.90 on ≥ 4/5 seeds | Empirical test |
| **HQ-2** | Nuisance invariance | Token flip rate vs the untransformed baseline pairing under brightness `g∈[0.75,1.25]`, offset `b∈[−0.1,0.1]`, noise `σ=0.03` (§9.2) | per-seed Wilson 95% upper bound ≤ 0.15 on ≥ 4/5 seeds | Empirical test |
| **HQ-3** | Behaviourally-relevant sensitivity | Held-out mutual information `I(Z_t; Y_t)` (James–Stein-shrunk, §9.3) where `Y_t` are probe-only labels never seen by the encoder | shrunk `Î ≥ 0.60·Ĥ(Y_t)` and above the 95th-percentile pairing-shuffle null, ≥ 4/5 seeds | Empirical test |
| **HQ-4** | Codebook efficiency & diversity | Seeded-vocabulary utilization `U = |{k: usage_k ≥ 1}| / K_seeded` at `READY`; plug-in normalized entropy `H(Z_t)/ln K_seeded` over held-out eligible eval tokens (§9.3) | `U ≥ 0.75` and `H/ln K ≥ 0.60` (requires `K_seeded ≥ 2`), ≥ 4/5 seeds | Empirical test |
| **HQ-5** | Predictive sample efficiency | Held-out 1-step surprisal reduction `ΔS = ln V − S_learned` of the **frozen READY predictor** over held-out eligible pairs (§7.2.1, §8.4) | `ΔS ≥ 0.35·ln V`, ≥ 4/5 seeds; token-order-shuffle sanity `ΔS_shuf ≤ 0.05·ln V` reported | Empirical test |
| **HQ-6** | Bounded streaming cost | Per-frame **operation count** (hardware-independent) and incremental **data-structure footprint** over VP-1…VP-9 (§6, §9.4) | op-count `≤ 2.5·10^5`/frame; footprint `≤ 4 MB` | Proven bound + budget |
| **HQ-7** | Token semantic identity across lifecycle | Post-`READY` drift over an operational V3 trajectory (§5.3, §9.5): frozen-set fields bitwise invariant, eval-pass token replay equality, bit-identical resume, saturation mapping | drift = 0 exactly on the frozen set; replay/resume exact | Empirical test (of a proven freeze) |

Any property not mathematically proven is explicitly **Empirical test** (or **Engineering hypothesis** where a convergence/learning claim is involved). No property is presented as proven unless accompanied by a complete proof in §4–§6.

---

## 3. System Architecture

### 3.1 Component decomposition (VP-1 … VP-9)

```text
Raw RGB Stream (x_t ∈ [0,1]^{H×W_px×C}, τ_t ns)
  │
[VP-1] Stream Ingest & Quality Gate
  │  Dims, finiteness, range [0,1], monotonic τ_t, gap Δt_t; emit AbstainReason on failure
  ▼
[VP-2] Bounded Temporal Ring Buffer  (raw [0,1] f32 frames + timestamps, capacity B_ring)
  │  Stores-and-forwards each frame; retains recent raw frames for replay/calibration
  │  (the predictive path uses the cached h_prev, see §4.3 — never ring replay)
  ▼
[VP-3] Divisive Contrast Normalization + Patch Summaries (DCN)  — global per-channel standardization
  │  x̃_t = (x_t − μ_c) / sqrt(σ²_c + ε0)  (output in R, unbounded); emits u_t (§4.1)
  ▼
[VP-4] Online Predictive Linear Encoder  — h_t = L2( (W u_t − μ_W)/sqrt(σ²_W+ε0) )
  │  u_t: per-patch mean+var summary (M-dim); W ∈ R^{D×M}; diagonal predictor p
  ▼
[VP-5] EMA Vector Quantizer & Codebook Manager  — z_t ∈ {0,…,V−1} (Active codes only)
  │  Nearest prototype + distance-margin hysteresis; seeding/recycle pre-READY only;
  │  codebook frozen at READY (§5); owns the residual cache used by recycling (§4.4)
  ▼
[VP-6] Bounded-Degree Dirichlet Markov Predictor  — outputs P̂_t = P̂(z_t | z_prev) over V tokens
  │  (ABSTAIN is not a Markov state — §4.5) Bounded-degree tracked weights +
  │  explicit residual mass + uniform escape α0; owns counters N_i
  ▼
[VP-7] Surprisal, Residual & Epistemic Estimator
  │  s_t = −ln P̂_t (sentinel without context), standardized residual u_t^res, I_t, r_t
  ▼
[VP-8] Learning Input Gate (LIG)
  │  Score φ_t (surprisal, residual, epistemic, persistence), token bucket, dual-ascent τ_t
  ▼
[VP-9] Output Adapter (owns the VisionObservationSink trait; std-only — host-owned `FactoredSpace` composition per §8.2)
  │  Emits VisionTokenEvent → active_inference Observation o_t ∈ {0..V}; ABSTAIN = V
```

Ownership is singular: VP-3 computes `u_t`; VP-6 outputs probabilities only (`s_t` is computed by VP-7); VP-5 owns the residual cache (fed `r_t` by VP-7 via the orchestrator, WP-11).

### 3.2 Design alternatives evaluated (honest grounds)

| Candidate | Role | Verdict | Reason |
|---|---|---|---|
| **Vision Transformer (ViT) self-attention** | Encoder | Rejected | `O(N²)` pairwise attention in patch count `N=G=64` → `O(4096)` attention pairs per frame and high sample complexity; prohibitive on a CPU stream at 20 Hz. This rejects *attention* specifically, not local architectures. |
| **Deep CNN + Backprop-through-time** | Encoder | Rejected (v0) | Online streaming gradient stability risk without large replay buffers; heavy dependencies; not required for the v0 floor. **Considered as Vision v1 upgrade (§10).** |
| **Streaming local-conv / hierarchical predictive coding** | Encoder | **Deferred (v1)** | Linear-time `O(P)` and a legitimate candidate; deferred only because v0 prioritizes minimal dependency-free scope; triggered by HQ-3 failure (§10). |
| **Full-stream PCA / whitening (`D×D` Gram)** | Encoder | Rejected | `O(D³)` eigen-decomposition or `O(T·D²)` incremental Gram → quadratic in `D`. |
| **All-pairs affinity / Hungarian tracking** | Identity | Rejected | `O(N²)`–`O(N³)` pairwise matching violates the no-quadratic constraint. |
| **Rule-based color/blob thresholding** | Encoder | Rejected | Hand-coded heuristics violate the real-learning requirement (§1.3.3). |
| **DCN + Online predictive linear encoder + EMA-VQ + sparse Dirichlet Markov + adaptive LIG** | End-to-end v0 | **Selected** | Strictly `O(P + D·M + V·D)` per frame, fully self-supervised, deterministic per seed, bounded memory, zero external ML-framework dependencies. |

---

## 4. Formal Mathematics and Derivations

### 4.1 Spaces, notation, and defaults (canonical representation)

Frame geometry uses `W_px` for pixel width; the encoder weight is `W ∈ R^{D×M}`. The two never share a symbol. `MB` throughout means 10^6 bytes. **Statistics policy (single rule, used everywhere):** the encoder statistics `(μ_W, σ²_W)` and residual statistics `(μ_r, σ²_r)` are updated **only in phases V0/V1** and are **frozen (bitwise) throughout V2/V3** (§7.2). Every statement below about statistic updates carries this qualification.

| Symbol | Meaning | Value (v0) | Units / domain |
|---|---|---|---|
| `t` | Stream frame index | `0…T−1` | integer |
| `τ_t` | Frame timestamp | non-decreasing | ns |
| `H=64, W_px=64, C=3` | Frame height, width, channels | — | px |
| `P = H·W_px` | Pixel count | 4096 | — |
| `p_patch = 8` | Patch side (non-overlapping) | — | px (divides H, W_px) |
| `G = (H/p)·(W_px/p)` | Patch count | 64 | — |
| `6` | Per-patch summary dim (3 means + 3 variances) | — | — |
| `M = 6·G` | Summary descriptor dim | 384 | — |
| `D` | Representation dim | 32 | — |
| `V` | Codebook slot count (internal) | 64 | — |
| `N_O = V+1` | Public observation cardinality (incl. `ABSTAIN=V`) | 65 | — |
| `W ∈ R^{D×M}` | Encoder weight | learned, init `W_0` (§4.3) | ‖W‖_F ≤ W_max |
| `p ∈ R^D` | Diagonal temporal predictor | learned, `p_0 = 0` | `[-1,1]^D` |
| `s_W0 = W_max / (2·sqrt(D·M)) ≈ 0.0451` | `W_0` entry scale | derived | > 0 |
| `seed` | Pipeline RNG seed (`config.seed`) | `0` (any `u64` valid) | `u64` |
| `ε0 = 1e-4` | Numerical stabilizer (all divisions floored) | — | > 0 |
| `β_w = 0.999` | EMA-Welford decay (encoder + residual stats) | — | ∈ (0,1) |
| `λ_w = 1e-4` | Weight-decay coefficient | — | ≥ 0 |
| `norm_floor = 1e-3` | L2-norm floor below which frame is `BelowNormFloor` | — | > ε0 |
| `W_max = 10` | Encoder F-norm projection radius | — | > 0 |
| `η_p = 0.01` | Predictor learning rate (V1 only) | — | per admitted update |
| `η_W = 0.005` | Encoder learning rate (V1 only) | — | per admitted update |
| `γ = 0.99` | EMA codebook decay | — | ∈ (0,1) |
| `n_dead = 1e-3` | Dormancy EMA-mass threshold (pre-READY only) | — | ∈ (0, 1−γ) |
| `N_warm = 100` | Admitted-frame warm-up **within V1** before recycling is eligible | — | integer ≥ 1 |
| `δ_h = 0.05` | VQ distance-margin hysteresis | — | ≥ 0 |
| `k_max = 8` | Markov tracked-transition degree (invariant `k_max < V`) | — | integer ≥ 0 |
| `α0 = 0.1` | Dirichlet pseudo-count (escape mass) | — | > 0 |
| `λ = 0.999` | Markov forgetting factor, **strictly `∈ (0,1)`** | — | — |
| `s_floor = ln V ≈ 4.16` | Uniform-surprisal sentinel (no eligible context) | — | nats |
| `s_max = ln(1/(α0(1−λ)) + V) ≈ 9.22` | Surprisal upper bound (constant for `λ<1`) | — | nats |
| `B_ring = 16` | Ring-buffer capacity (raw f32 frames + metadata) | — | frames |
| `B_cap = 200` | LIG token-bucket capacity | — | tokens |
| `ρ* = 0.25` | LIG target admission rate **per eligible frame** (§4.8) | — | ∈ (0,1] |
| `η_τ = 0.01` | Dual-ascent threshold step (per eligible frame, V2 only) | — | per update |
| `τ_min=0.05, τ_max=0.95` | Threshold clip bounds | — | 0 ≤ τ_min < τ_max ≤ 1 |
| `β_c = 0.95` | Persistence EMA decay (over eligible frames) | — | ∈ (0,1) |
| `κ = 0.5` | Consistency coefficient: `s_t ≤ κ·s_max` counts as low-surprise | §4.8 | ∈ (0,1] |
| `w_s=0.35, w_r=0.25, w_I=0.15, w_c=0.25` | LIG weights (`w_s+w_r+w_I+w_c = 1`, each ≥ 0) | — | — |
| `W_win = 2000` | Sliding window for admission-rate calibration `ρ̂` | — | eligible frames |
| `Δt_max = 500 ms` | Max frame gap before context reset | — | ns |
| `N_stream = 18000` | Fixture stream length per seed (70/30 split) | — | frames |
| `d²_max = 4` | Max squared distance between unit vectors (seeding normalization) | derived | — |
| `guard_ns = 60 s` | Stream-time starvation guard before `DEGRADED` overlay flags (§7.2–7.3) | — | ns, > 0 |
| `cap_mult = 4` | Valid-frame phase caps = `cap_mult` × eligible-frame caps (§7.2) | — | integer ≥ 1 |

**Config validation (single rule).** Every `VisionConfig` — at boot and when adopted live on checkpoint resume (WP-13) — must satisfy all domains in the table above plus `B_cap ≥ 1`, `η_W, η_p, η_τ, λ_w, δ_h ≥ 0`, `α0 > 0`, `Δt_max > 0` (incl. `norm_floor > ε0`, `n_dead ∈ (0, 1−γ)`, `τ_min < τ_max`, `k_max < V`, weights ≥ 0 summing to 1); any violation → `VisionError::ConfigInvalid` with **no state mutation**. Resume additionally requires the persisted encoder to satisfy `‖W‖_F ≤ W_max` under the live `W_max` (state-dependent check, WP-13); `allow_config_change` never waives validation.

The **consistency rule**: `consistent_t ≡ (z_prev exists) ∧ ((z_t = z_prev) ∨ (s_t ≤ κ·s_max))`, where `z_prev` is the most recent *eligible* token (§4.8). `κ=0.5` gives threshold `κ·s_max ≈ 4.61` nats, just above the uniform surprisal `s_floor = ln 64 ≈ 4.16`: transitions at least as predictable as uniform count as low-surprise. `κ` is a declared default with domain `(0,1]`, validated by WP-01 — not a hidden constant.

**Canonical feature map.** After VP-3 DCN produces `x̃_t ∈ R^{H×W_px×C}` (standardized values; *not* confined to `[0,1]`):
- Partition into `G=64` non-overlapping `8×8` patches in row-major order. No overlap, no boundary padding (frame divisible by 8).
- Per patch `g`: channel means `μ_{g,c} = mean_{px∈g} x̃_{px,c}` and variances `σ²_{g,c} = var_{px∈g} x̃_{px,c}` for `c∈{0,1,2}`, both **population** statistics (divide by the 64 pixels of the patch; no Bessel correction anywhere in v0).
- Patch summary `s_g = [μ_{g,0}, μ_{g,1}, μ_{g,2}, σ²_{g,0}, σ²_{g,1}, σ²_{g,2}] ∈ R^6`.
- **`u_t = concat_{g=0..G−1} s_g ∈ R^{6G} = R^{384}`** — the single canonical descriptor, computed by VP-3. The encoder is `W ∈ R^{D×M} = R^{32×384}`. There is exactly one descriptor definition; no separate "global/quadrant" composition exists in v0.
- Flattening order: patch-major outer (row-major patches), channel-inner within `[mean₀,mean₁,mean₂,var₀,var₁,var₂]`. Storage: row-major `f64` throughout except ring-buffer frames (`f32`).

### 4.2 Divisive Contrast Normalization — VP-3 (DCN)

Per channel `c`, `μ_c = mean x_{t,·,c}`, `σ²_c = var x_{t,·,c}` (population variance over `P=H·W_px` pixels; input guaranteed finite and in `[0,1]` by VP-1 range validation, §4.7):

$$ \tilde{x}_{t,i,c} = \frac{x_{t,i,c} - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon_0}} $$

The output lives in `R` (values may be negative or exceed 1); well-definedness follows from the `ε0 > 0` floor in the denominator.

**Lemma 1 (Affine lighting invariance).** For any gain `a_c>0` and offset `b_c` applied uniformly to channel `c` (`x'_{i,c}=a_c x_{i,c}+b_c`), with `σ_c>0`, `lim_{ε0→0} x̃'_{i,c} = x̃_{i,c}` identically.

*Proof.* `μ' = a_c μ + b_c`, `σ'² = a_c² σ_c²`; substituting, `x̃' = a_c(x−μ)/sqrt(a_c²σ² + ε0) = (x−μ)/sqrt(σ² + ε0/a_c²) → (x−μ)/sqrt(σ²)` as `ε0→0`. ∎

### 4.3 Deterministic RNG (normative) and Online Predictive Linear Encoder — VP-4

**SplitMix64 (exact).** State `s: u64`. `next()`: `s ← s + 0x9E3779B97F4A7C15` (wrapping); `z ← s`; `z ← (z ⊕ (z≫30)) · 0xBF58476D1CE4E5B9`; `z ← (z ⊕ (z≫27)) · 0x94D049BB133111EB`; return `z ⊕ (z≫31)` (all arithmetic wrapping `u64`). The finalizer `finalize(z)` is the last three operations without the increment. **Uniform:** `u = (word ≫ 11) · 2^-53 ∈ [0,1)` (exact in `f64`). **Stream seeds (domain-separated):** `stream_seed(seed, domain, ctr) = finalize(seed ⊕ (domain · 0x9E3779B97F4A7C15) ⊕ (ctr · 0xBF58476D1CE4E5B9))` (wrapping). Pipeline domains: `0` = `W_0` initialization, `1` = V0 seeding draws, `2` = estimator permutations (WP-12 only, §7.2.1); `ctr` is `reset_count` (§5.4). At boot `reset_count=0`. On `VISION_RESET`, `reset_count` increments and both pipeline streams are **recreated fresh** from `stream_seed(seed, domain, reset_count)` (continuation is discarded). Fixture streams use domains `16/17/18` (§9.2).

**Gaussian entries for `W_0` (exact, platform-independent).** Each standard “Gaussian” draw is `g = (Σ_{i=1}^{12} u_i) − 6` over 12 sequential uniforms (Irwin–Hall; mean 0, variance 1; sums accumulated left-to-right in `f64` — only additions and a power-of-two scaling are involved, so results are bit-identical on any IEEE-754 platform). Only mean/variance/boundedness (`|g| ≤ 6`) are load-bearing for the proofs; no exact-normality claim is made.

**Test vectors (normative; WP-01/WP-05 assert these).** `finalize(0)=0x0000000000000000`; `stream_seed(0,0,0)=0x0000000000000000`, `stream_seed(0,1,0)=0xe220a8397b1dcdaf`, `stream_seed(0,0,1)=0xf2fea5823ed3a667`; SplitMix64 from state `0` yields `0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x6c45d188009454f`; spawn-stream uniforms for `seed=0`: `0.6524484863740322, 0.7012121095215252, 0.3871241409757855`; first four pre-projection `W_0` entries for `seed=0, reset_count=0`: `0.002095757596037107, 0.06237844631625943, 0.006186163663903806, −0.07631438454909403`.

**Initialization (complete; nothing left to guess).**
- `W_0`: row-major entries `s_W0 · g` (§4.3 RNG, `domain=0`, `12·D·M` draws), then `W_0 ← Π_{F,max}(W_0)`, so `‖W_0‖_F ≤ W_max` holds by construction (expected `‖W_0‖_F ≈ W_max/2`). Validation: `0 < ‖W_0‖_F ≤ W_max` asserted at init (WP-05).
- `p_0 = 0 ∈ [-1,1]^D` (satisfies the clip invariant from the first step).
- Encoder statistics: `μ_{W,0} = 0`, `σ²_{W,0} = 0`. Residual statistics: `μ_{r,0} = 0`, `σ²_{r,0} = 0` (§4.6).
- Codebook slots (§4.4, §5.2): every slot starts `Unseeded` with `c_k = 0`, `m_k = 0`, `n_k = 0`, `usage_k = 0`, `generation_k = 0`, no `z_prev`/`h_prev` cached; residual cache empty (`present=false`, §4.4); all phase rings/counters/overlay flags/timestamps cleared (§5.4).

**EMA-Welford statistics (exact equations).** Both the encoder standardization statistics and the residual statistics use the West exponentially-weighted Welford recursion, updated **only in phases V0/V1** (§4.1 policy). Given pre-update `(μ, σ²)` and observation `z ∈ R^D` (encoder) or `r ∈ R` (residual):

$$ \delta = z - \mu,\qquad \mu' = \mu + (1-\beta_w)\,\delta = \beta_w\mu + (1-\beta_w)z,\qquad \sigma^{2\prime} = \beta_w\sigma^2 + (1-\beta_w)\,\delta\,(z-\mu') = \beta_w\sigma^2 + \beta_w(1-\beta_w)\,\delta^{\odot 2} $$

(element-wise `⊙²` for the vector case). This is an exponentially weighted **population** variance estimator (no Bessel correction). Since `z−μ' = β_w δ`, the increment `(1−β_w)δ(z−μ') = β_w(1−β_w)δ² ≥ 0`; with `σ²_0 = 0 ≥ 0` and `β_w ∈ (0,1)`, induction gives `σ²_t ≥ 0` for all `t`. Ordering is pinned in the consolidated pseudocode (§4.8): the forward pass standardizes with the **pre-update** statistics; the residual `u^res` uses **pre-update** residual statistics; updates happen afterwards, only on the qualifying rows of §4.7.

**Forward pass — exact operation order per frame (encoder part):**

1. Raw projection with current weights: `z_raw_t = W_t u_t ∈ R^D`.
2. Standardize with the **current (pre-update)** Welford statistics: `ẑ_t = (z_raw_t − μ_{W,t}) / sqrt(σ²_{W,t} + ε0)` (element-wise).
3. L2 projection: `h_t = ẑ_t / max(‖ẑ_t‖_2, ε0)`.
4. If `‖ẑ_t‖_2 < norm_floor`: the frame is a `BelowNormFloor` abstention — structurally valid, `token = ABSTAIN`, excluded from eligibility and learning this step (§4.7). Otherwise `h_t` is unit-norm and VP-5 assigns `z_t`.
5. The Welford statistics are updated with `z_raw_t` on **every structurally valid frame in phases V0/V1 only** (frozen in V2/V3; an inference-path statistic, independent of gate admission — see §4.8 step 4 for its position). They initialize at zero, so the first frame gives `ẑ = z_raw/sqrt(ε0)` — large but finite, with `h` the unit direction of `z_raw` (valid unless `z_raw ≈ 0`); V0 seeding therefore works from the first eligible frame.
6. If the LIG admits frame `t` (`g_t = 1`) **and the phase table (§7.2) enables encoder updates** (V1 only): update `W` and `p` per the updates below, both computed from **pre-update snapshots** (`W_t`, `p_t`, statistics `(μ_{W,t}, σ²_{W,t})`, `h_t`, `h_prev`). Application order between the two updates is arithmetically irrelevant because neither reads the other's result; implementations must not read post-update `p` when forming `ŷ`. If `h_prev` does not exist (first eligible frame after boot/context-reset/`VISION_RESET`), both updates are skipped for this frame — there is no prediction target — while the codebook EMA (§4.4) still applies.

**`h_prev` provenance (exact):** `h_prev` denotes the representation **cached** from the most recent eligible frame's forward pass (computed with then-current parameters). It is updated only on eligible frames (§4.8 step 11) and is never recomputed from ring-buffer contents — replaying a stored raw frame through the *updated* encoder would yield a different, inconsistent target. The ring buffer (VP-2) exists for bounded raw-frame replay/auxiliary calibration, not for the predictive path. `z_prev` (most recent eligible token) is cached alongside it; both are cleared together on context reset (§4.7) and `VISION_RESET` (§5.4).

**Objectives and updates — exact, with all detaching explicit.** The predictive residual is viewed from two sides, each side detaching the other (prevents oscillation; no hidden Jacobians):

- **Encoder sub-objective.** Map the detached target back to raw projection space:
  `ŷ_t = μ_{W,t} + sqrt(σ²_{W,t} + ε0) ⊙ sg(p_t ⊙ h_prev)`,
  where `sg(·)` is stop-gradient, `p_t` is the **pre-update** predictor, and the statistics are treated as constants. The encoder optimizes

  $$ \mathcal{L}^W_t = \tfrac12 \big\| z_{raw,t} - \hat{y}_t \big\|_2^2 + \tfrac{\lambda_w}{2}\|W_t\|_F^2, $$

  for which the gradient is **exact**: `∂L^W_t/∂W = e^raw_t u_t^T + λ_w W_t` with `e^raw_t = z_raw_t − ŷ_t`. The implemented update is exact projected gradient descent:

  $$ W_{t+1} = \Pi_{F,max}\!\big( (1-\eta_W\lambda_w) W_t - \eta_W\, e^{raw}_t\, u_t^\top \big),\quad \Pi_{F,max}(X) = X \cdot \min\!\big(1, W_{max}/\|X\|_F\big). $$

  *Equivalence note (corrected).* Write `s_d = sqrt(σ²_{W,t,d} + ε0)` and `e^W_t = ẑ_t − sg(p_t⊙h_prev)`, so `e^raw_{t,d} = s_d · e^W_{t,d}`. The gradient of the standardized-space objective `½‖ẑ_t − sg(p_t⊙h_prev)‖²` w.r.t. `W` is `(e^raw_t / s²) u_t^T` (row `d` scaled by `1/s_d²`). The implemented raw-space update therefore equals **preconditioned** gradient descent on the standardized objective with diagonal preconditioner `diag(s²)` — it is *not* the same update. The implemented arithmetic is exact gradient descent on `L^W_t` as written; no equivalence beyond this preconditioning statement is claimed.

- **Predictor sub-objective.** `L^p_t = ½‖p_t ⊙ h_prev − sg(h_t)‖²`; with the **pre-update** residual `e^p_t = p_t ⊙ h_prev − sg(h_t)`, the exact gradient is `∂L^p_t/∂p = e^p_t ⊙ h_prev`:

  $$ p_{t+1} = \mathrm{clip}\!\left(p_t - \eta_p\, e^p_t \odot h_{prev},\ [-1,1]^D\right). $$

**Lemma 2 (Bounded, well-defined output).**
(i) If `‖ẑ_t‖_2 ≥ norm_floor`, then `‖h_t‖_2 = 1` exactly (unit sphere) and `h_t` is well-defined. (ii) If `‖ẑ_t‖_2 < norm_floor` the frame is a `BelowNormFloor` abstention and excluded from eligibility. (iii-a) **Static-scene decay — proven only under the explicit configuration (StaticUpdatingStats):** `W` constant, identical structurally valid frames `u_t = u*` for all `t`, **and statistics updated on every frame** (operationally: V0/V1 operation, or the StaticDecay test configuration of §9.3 which forces statistic updates with learning disabled). Then `z_raw_t = z*` is constant, `μ_{W,t} → z*` geometrically (exact recursion `μ_{t} − z* = β_w(μ_{t−1} − z*)` from the West update), `σ²_{W,t} → 0` geometrically (homogeneous decay `β_w` plus forcing `O(β_w^{2t})`), hence `‖ẑ_t‖₂ ≤ ‖z* − μ_{W,t−1}‖₂/sqrt(ε0) → 0` and the stream crosses `norm_floor` in finitely many steps, reaching a stable `BelowNormFloor`/`ABSTAIN` state (intended — nothing left to learn). **Under frozen statistics (V2/V3) the antecedent fails and (iii-a) asserts nothing:** with `(μ_W, σ²_W)` fixed, `ẑ_t` is identical on every repeated frame, so no decay toward `BelowNormFloor` occurs. (iii-b) Under V1 learning (`W` updating on admitted frames, statistics updating) the eventual token behavior on a static scene is **not** asserted; it is an empirical hypothesis tested by the StaticLearning control (§9.3).

*Proof.* (i) `norm_floor = 1e-3 > ε0 = 1e-4`, so for `‖ẑ‖ ≥ norm_floor` the denominator `max(‖ẑ‖, ε0) = ‖ẑ‖` and `‖h‖ = ‖ẑ‖/‖ẑ‖ = 1`. (ii) By the step-4 rule. (iii-a) `μ_t − z* = β_w μ_{t−1} + (1−β_w)z* − z* = β_w(μ_{t−1} − z*)`, so `|μ_t − z*| = β_w^t |μ_0 − z*|`. For the variance, `σ²_t = β_w σ²_{t−1} + β_w(1−β_w)(z*−μ_{t−1})²` with `(z*−μ_{t−1})² = β_w^{2(t−1)}(z*−μ_0)²`; unrolling gives `σ²_t = β_w^t σ²_0 + Σ_{j≤t} β_w^{t−j+1}(1−β_w)β_w^{2(j−1)}(z*−μ_0)² ≤ β_w^t σ²_0 + β_w^t (z*−μ_0)² → 0`. Finally `‖ẑ_t‖₂² = Σ_d (z*_d − μ_{t−1,d})²/(σ²_{t−1,d}+ε0) ≤ ‖z*−μ_{t−1}‖₂²/ε0 → 0`; a geometrically decaying nonnegative sequence crosses any positive floor in finite steps. ∎

Note: no claim of `Var(h_{t,d})=1` or of collapse-resistance is made anywhere; running standardization does not enforce unit marginal variance (that would require batch z-scoring).

**Lemma 2′ (`W` boundedness by projection — proven).** If `‖W_0‖_F ≤ W_max` and every update is followed by `Π_{F,max}`, then `‖W_t‖_F ≤ W_max` for all `t`.

*Proof.* `Π_{F,max}` maps its argument onto the closed ball `{‖W‖_F ≤ W_max}` (for `‖X‖_F ≤ W_max` it is the identity; otherwise it rescales to the boundary). After projection, every iterate lies in the ball; induction from `W_0` in the ball (guaranteed by the §4.3 initialization). ∎

**Lemma 4 (Bounded canonical features — proven).** For `x ∈ [0,1]^{H×W_px×C}` (enforced by VP-1 range validation, §4.7) and DCN output `x̃`: `|x̃_{i,c}| ≤ 1/sqrt(ε0)` (since `|x−μ_c| ≤ 1` and `sqrt(σ²_c+ε0) ≥ sqrt(ε0)`). Hence per-patch means satisfy `|μ_{g,c}| ≤ 1/sqrt(ε0)`, per-patch variances satisfy `σ²_{g,c} ≤ 1/ε0` (values confined to an interval of length `2/sqrt(ε0)`), every entry of `u_t` is bounded by `1/ε0`, and

$$ \|u_t\|_2 \le \tfrac{\sqrt{M}}{\varepsilon_0} \;(\text{v0: } \approx 1.96\cdot 10^5). \qquad\blacksquare $$

**Corollary (All pipeline quantities finite — proven).** Assume every frame passes VP-1 (finite pixels in `[0,1]`). Then for all `t`: (i) `‖u_t‖_2 ≤ sqrt(M)/ε0` (Lemma 4); (ii) `|z_{raw,d}| ≤ W_max·sqrt(M)/ε0` (operator norm of `W` under Lemma 2′); (iii) `|μ_{W,d}| ≤ W_max·sqrt(M)/ε0` (EMA of bounded values: `μ` is a convex combination of `μ_0=0` and past `z_raw` values, inductively bounded — this holds whether or not updates continue in V2/V3); (iv) `σ²_{W,d} ≤ (2·W_max·sqrt(M)/ε0)²` (the West recursion keeps `σ²` a decayed average of squared deviations `≤ (range)²`); (v) `‖e^raw_t‖_2 ≤ 4·W_max·sqrt(M)/ε0 + sqrt(ε0)` (from `‖z_raw‖ ≤ W_max‖u‖`, `‖μ_W‖ ≤ W_max‖u‖`, `sqrt(max σ²_{W,d}² + ε0) ≤ 2·W_max·sqrt(M)/ε0 + sqrt(ε0)`, `‖p⊙h_prev‖ ≤ 1` by the `[-1,1]` clip and `‖h_prev‖=1`); (vi) `‖h_t‖_2 ∈ {1} ∪ [0, norm_floor)` (Lemma 2); (vii) `‖c_k‖_2 ≤ 1` (Proposition 1); (viii) `s_t ∈ [0, s_max] ∪ {s_floor}` (Lemma 3). Every division in the pipeline has an `ε0 > 0` floor, so no NaN/Inf can be produced from valid input and all emitted event fields are finite.

**Invariant (proven).** `‖p_t‖_∞ ≤ 1` for all `t` (the clip maps `[-1,1]^D` into itself and `p_0 = 0` is inside it).

**Engineering hypotheses (not proved; monitored):** that the learned `W`, `p`, and EMA-VQ converge to a *useful* tokenizer is an empirical claim verified by HQ-3/HQ-4/HQ-5; `‖W_t‖_F`, codebook utilization, and held-out surprisal are monitored, and regression flags the upgrade path (§10).

### 4.4 EMA Vector Quantizer & Codebook Manager — VP-5

Each of the `V` slots carries: state ∈ {`Unseeded`, `Active`, `Dormant`, `Retired`} (§5.2), prototype `c_k`, EMA accumulators `m_k, n_k`, admission-assignment counter `usage_k`, and generation `generation_k`. Invariant (maintained by every update below): **`c_k = m_k / max(n_k, ε0)` whenever `n_k ≥ ε0`**, and `c_k` is stored explicitly so the ratio is never recomputed from decayed accumulators.

**Assignment** is computed for every structurally valid, non-`BelowNormFloor` frame that has at least one `Active` code: candidate `z^cand_t = argmin_{k: Active} ‖h_t − c_k‖²` (lowest index breaks ties — deterministic). **Assignment searches Active codes only** (never `Unseeded`/`Dormant`/`Retired`), in every phase. Distance-margin hysteresis with `δ_h`: retain `z_prev` if it is still `Active` and `‖h_t − c_{z_prev}‖² ≤ ‖h_t − c_{z^cand_t}‖² + δ_h`, else `z_t = z^cand_t`. The assignment-time distortion `D_t = ‖h_t − c_{z_t}‖²` (pre-update prototype) is recorded into the V1 distortion ring (§7.2.1). `usage_{z_t}` increments at assignment **in phases V1/V2 only** (frozen from `READY`, §5.3; V0 seeding assignments do not increment).

**Seeding (V0 only, §7.1)** sets a slot directly: `state=Active`, `m_k=(1−γ)h_t`, `n_k=1−γ`, `c_k=h_t` (so `c_k=m_k/n_k` exactly), `usage_k=0`.

**EMA update (V1 only, admitted frames `g_t=1`).** For the selected code `k*=z_t`:
`n_{k*} ← γ n_{k*} + (1−γ)`, `m_{k*} ← γ m_{k*} + (1−γ) h_t`, `c_{k*} ← m_{k*}/n_{k*}`.
For every other **Active** code `j≠k*`: `n_j ← γ n_j`, `m_j ← γ m_j` (the ratio `m_j/n_j` — hence `c_j` — is unchanged; only the mass decays). If after decay `n_j < n_dead`, slot `j` transitions `Active → Dormant` and its `(m_j, n_j, c_j)` are frozen as-is. The selected code satisfies `n_{k*} ≥ 1−γ = 0.01 > n_dead`, so it never becomes dormant on its own update. Dormancy is therefore reachable, with `ε0 = 1e-4 < n_dead = 1e-3` ensuring the `max(n_k, ε0)` guard never binds for an Active code.

**Dead-code recycling (V1 only, pre-`READY`; permanently disabled from V2 onward — §7.2).** Eligibility: the **within-V1 admitted counter** `v1_admitted` (reset to 0 on V1 entry; incremented on admitted V1 frames only — V0 admissions do not count) is `≥ N_warm`, at least one `Dormant` slot exists, and the residual cache is present (below). The **highest-residual cache** (owned by VP-5, single bounded slot `O(D)` memory) holds `(h_best, r_best, frame_id_best, present)`, initialized at V1 entry to `present=false` (`r_best` undefined until then). On each V1 admitted frame with defined `r_t` (§4.6): if `¬present ∨ r_t > r_best` (strict), replace with `(h_t, r_t, t, true)`; ties keep the earlier frame (deterministic). Recycle action (evaluated after the current frame's assignment and EMA update, with `v1_admitted` already incremented for the current frame — pseudocode step 9 order, so recycling is first eligible **on** the `N_warm`-th admitted V1 frame and takes effect from the next frame; the cache already includes the current frame): choose the **lowest-index** `Dormant` slot and reset it consistently — `m_k=(1−γ)h_best`, `n_k=1−γ`, `c_k=h_best`, `usage_k=0`, `state=Active` — preserving the invariant `c_k=m_k/n_k` and `‖c_k‖=1` (Proposition 1 unaffected: the generation bump `generation_k` is *not* incremented by recycling, which is a pre-`READY` construction step invisible to the host). The cache is cleared (`present=false`) after a recycle; if no `Dormant` slot exists, recycling is a no-op and the cache is retained.

**V1-exit invariant (≥ 1 Active code).** Dormancy must never strand the pipeline with zero `Active` codes: at the V1→V2 transition, if no slot is `Active`, the lowest-index `Dormant` slot is revived (`m=(1−γ)h`, `n=1−γ`, `c=h`, `usage=0`, `state=Active`) with `h` = residual-cache `h_best` if present, else the most recent eligible `h` (`h_prev` at transition time). (V0→V1 guarantees `K ≥ 1` seeded by the first-spawn rule whenever V1 is entered with `K ≥ 1`, §7.2; V2/V3 cannot change slot states, so the invariant persists to `READY`.)

**Proposition 1 (Bounded codebook norms).** If `‖h_t‖_2 ≤ 1` for all `t` and `‖c_k^{(0)}‖_2 ≤ 1` for every seeded slot, then `‖c_k^{(t)}‖_2 ≤ 1` for all `k,t`.

*Proof.* Seeding sets `c_k=h_t` with `‖h_t‖≤1`. The selected-code EMA sets `c_{k*}` to a convex combination `(γ n_{k*} c_{k*}^{old} + (1−γ) h_t)/(γ n_{k*} + 1−γ)` of `c_{k*}^{old}` and `h_t`, both in the unit ball `B^D`, which is convex. Non-selected codes keep `c_j` unchanged (common scaling of `m_j,n_j`). Recycling/revival sets `c_k` to a unit vector. `Unseeded` slots have `c_k=0`. Induction over updates completes the proof. ∎

### 4.5 Bounded-Degree Dirichlet Markov Predictor — VP-6

**State space `S = {0,…,V−1}` (size `V`) — eligible tokens only.** `ABSTAIN` (public ID `V`) is **not** a Markov state: transitions into `ABSTAIN` are never admitted (§4.8 admission requires `z_t ≠ ABSTAIN`), and transitions out of `ABSTAIN` are never eligible, so neither direction can be learned, and `ABSTAIN` carries no probability mass in `P̂`. Its surprisal is the sentinel `s_floor` (§4.6–§4.7). The Markov chain is over the eligible-token subsequence; the source for frame `t` is `z_prev` (most recent eligible token), regardless of intervening abstaining frames. VP-6 outputs probabilities only: `P̂_t = P̂(z_t | z_prev)` (and row reads); the surprisal `s_t` is computed by VP-7 (§4.6).

For each source `i ∈ S`, maintain a **tracked** map `w_{i,j} ≥ 0` for `j ∈ tracked_i ⊆ S` plus an explicit **residual mass** `ρ_i ≥ 0` spread uniformly over all untracked destinations. Define `W_i = Σ_{j∈tracked_i} w_{i,j}` (stored, decayed in lockstep) and `N_i` = number of admitted transitions with source `i` since last reset (persisted counter; increments by 1 on each Markov update with source `i`; used by `I_t`, §4.6). The predictive distribution over **all** `V` destinations is:

$$ \hat{P}(j \mid i) = \frac{w_{i,j} + \alpha_0}{Z_i}\ \ (j\in tracked_i),\qquad \hat{P}(j \mid i) = \frac{\rho_i/(V-|tracked_i|) + \alpha_0}{Z_i}\ \ (j\notin tracked_i) $$

with normalizer `Z_i = W_i + \rho_i + V\alpha_0`.

**Invariant (proven, by induction).** `|tracked_i| ≤ k_max < V` at all times: entries are added only when `|tracked_i| < k_max` (update rule below) and no operation adds entries otherwise; hence the untracked denominator `V−|tracked_i|` is always positive. Because `k_max = 8` is fixed and no removal operation exists, memory is `O(V·k_max)` and **no eviction step exists to break normalization**: a destination, once tracked, remains tracked with geometrically decayed weight; when its weight underflows to ~0 it receives `α_0` mass — the same mass an untracked destination receives — so sticky tracking is harmless and the distribution stays exact.

**Normalization identity (proves Σ_j P̂(j|i)=1 for every tracked-set state, after decay and increment in any order):**

$$ \sum_j \hat{P}(j\mid i) = \frac{W_i + |tracked_i|\alpha_0 + \rho_i + (V-|tracked_i|)\alpha_0}{Z_i} = \frac{W_i+\rho_i+V\alpha_0}{Z_i} = 1. $$

**Update on observing transition `i→j` (order: decay, then increment; initial values all zero; only on admitted frames `g_t=1` in V2/V3 — §7.2):**
- **Decay:** `w_{i,j'} ← λ w_{i,j'}` for all tracked `j'`; `ρ_i ← λ ρ_i`; `W_i ← λ W_i` (`λ ∈ (0,1)`).
- **Increment:** if `j ∈ tracked_i`, `w_{i,j} ← w_{i,j}+1` and `W_i ← W_i+1`. Else if `|tracked_i| < k_max`, add `j` with `w_{i,j}=1` and `W_i ← W_i+1`. Else (degree full, `j` unseen): `ρ_i ← ρ_i + 1`.
- `N_i ← N_i + 1`.

Fresh state: all `w, ρ, N_i` zero and all `tracked_i` empty ⇒ `Z_i = Vα_0` and `P̂` uniform — the correct no-evidence prior.

**Lemma 3 (Strict positivity & finite surprisal).** For `λ ∈ (0,1)`, the total tracked+residual mass `M_i = W_i + ρ_i` satisfies `M_i^{(t+1)} ≤ λ M_i^{(t)} + 1` (decay multiplies all mass by `λ`; the increment adds exactly 1), so `M_i ≤ 1/(1−λ)` from zero start. Hence `Z_i ≤ 1/(1−λ) + Vα_0` and

$$ \hat{P}(j\mid i) \ge \frac{\alpha_0}{1/(1-\lambda) + V\alpha_0} > 0,\quad s_t = -\ln\hat{P}(z_t\mid z_{prev}) \le s_{\max} = \ln\!\Big(\tfrac{1}{\alpha_0(1-\lambda)} + V\Big). $$

For `λ = 1` (no forgetting), `M_i(t) ≤ t+1`, giving `P̂(j|i) ≥ α_0/((t+1)+Vα_0) > 0` at every finite `t` (finite per step, not constant-bounded). The v0 configuration uses `λ = 0.999 < 1`, so `s_max ≈ 9.22` nats is the constant bound. Note `s_floor = ln V < s_max` since `1/(α0(1−λ)) > 0`.

*Proof.* The decay-increment recurrence is a linear contraction with additive forcing `1`; the positivity bound follows from `α_0 > 0` and the normalizer bound. ∎

**Interaction with token lifecycle (§5).** Rows for `Retired` sources persist and decay (the Lemma 3 bound still applies). **Mass accounting (corrected):** normalization is over all `V` destinations, so `Retired`/`Unseeded` destinations *do* receive escape-plus-residual mass (`α_0` plus `ρ_i/(V−|tracked_i|)` when untracked) even though they are never emitted post-`READY`; that mass is simply unattainable by emitted tokens, i.e. `Σ_{j Active} P̂(j|i) ≤ 1` with the deficit exactly the unreachable mass. Emitted-token surprisals use the full normalized `P̂` above, so Lemma 3 is unaffected. On `VISION_RESET` all Markov tables and `N_i` counters are cleared to the fresh state.

### 4.6 Surprisal, Residual, and Epistemic Gain — VP-7

All quantities are defined for **eligible** frames; abstaining/invalid frames take the sentinel values of §4.7 (still finite). VP-7 owns `s_t` (from VP-6's `P̂_t`), `u^res_t`, `I_t`, and `r_t`.

- **Surprisal:** `s_t = −ln P̂_t ∈ [0, s_max]` when a prior eligible token exists; `s_floor = ln V ≈ 4.16` nats when no eligible context exists (first eligible frame, post-context-reset, post-`VISION_RESET`) or the token is `ABSTAIN`/invalid.
- **Prediction residual:** `r_t = ‖h_t − p_t⊙h_prev‖_2 ∈ [0, 2]` (both vectors have norm ≤ 1), defined when `h_prev` is cached; otherwise `r_t` is undefined and `u^res_t := 0` (sentinel, §4.7).
- **Standardized residual:** `u_t^res = max(0, (r_t − μ_{r,t})/sqrt(σ²_{r,t}+ε0))` using **pre-update** residual statistics (§4.3 West recursion with decay `β_w`, init `(0,0)`). Residual statistics are updated with `r_t` **only on eligible frames where `r_t` is defined and phase ∈ {V0,V1}** (frozen in V2/V3, §4.1 policy) — never on abstaining/invalid frames, which have no meaningful residual. The update position is §4.8 step 8 (after `u^res` is computed from pre-update stats).
- **Epistemic uncertainty:** `I_t = 1/(N_{z_prev}+1) ∈ (0,1]`, where `N_i` is the admitted-transition source counter of §4.5 (read from VP-6). When no `z_prev` exists, `N` is treated as 0 and `I_t = 1`. High when `z_prev` is rarely a learned-transition source, → 0 as evidence accumulates.

### 4.7 Edge-case and adversarial-input table (every emitted event is finite)

`valid` denotes **structural** validity (VP-1 passed). An **eligible** frame is structurally valid with `token ≠ ABSTAIN` (unit-norm `h_t`, at least one `Active` code). Eligibility is the single timebase for the bucket, `τ`, `c_t`, residual statistics, phase counters, and `ρ̂` (§4.8). `z_prev`/`h_prev` update **iff** the frame is eligible. Context reset (clearing `z_prev`/`h_prev`) occurs on: any invalid frame, frame gap, non-monotonic timestamp, and `VISION_RESET`. `BelowNormFloor` stretches do **not** clear context (temporally continuous valid frames; the next eligible frame's transition is measured from the last eligible token). **VP-1 check precedence (first match wins):** `DimensionMismatch` → `NonFinitePixel` → `PixelOutOfRange` → `CorruptFrame` (non-monotonic `τ_t`) → `FrameGapExceeded`. **Statistics columns are phase-qualified:** “Enc↓” = `(μ_W,σ²_W)` update; “Res↓” = `(μ_r,σ²_r)` update; both occur **only in V0/V1** (§4.1 policy).

| Condition | `valid` | `token` | `s_t` | `u^res_t` | `I_t` | `c_t` / bucket / `τ` | `h_prev`,`z_prev` | Enc↓ / Res↓ |
|---|---|---|---|---|---|---|---|---|
| Normal eligible, prior exists | true | `z_t` | `−ln P̂_t ∈ [0,s_max]` | from `r_t`, pre-update stats | `1/(N_{z_prev}+1)` | updated per §4.8 | set to `h_t`,`z_t` | Enc↓ iff V0/V1; Res↓ iff V0/V1∧`r_t` defined |
| Eligible, no prior (first / post-reset / post-gap) | true | `z_t` | `s_floor` | `r_t` if cache exists else `0` sentinel | `1` | updated per §4.8 (`consistent=false`) | set | as above |
| Unseen context / zero-count source | true | `z_t` | `ln V = s_floor` (uniform) | normal | `1/(N_i+1)` | per §4.8 | set | as above; Markov on admission (V2/V3) |
| Eligible computed, pre-READY phase (V0/V1/V2) | true | `z_t`, `abstain_reason=NotReady` | per formula | per formula | per formula | per phase mode (§4.8) | set | as above; host withholds by **status**, not token (§7.3) |
| No `Active` code (non-V0; unreachable after seeding under §4.4/§5.2 invariants, defined for totality) | true | `ABSTAIN`, `NotReady` | `s_floor` | `0` sentinel | `1` | frozen; `g_t=0` | unchanged | Enc↓ iff V0/V1; Res↓ **never** (no `r_t` is computed on this path) |
| `BelowNormFloor` | true | `ABSTAIN` | `s_floor` | `0` sentinel | `1/(N_{z_prev}+1)` if `z_prev` else `1` | **frozen** (ineligible) | unchanged | Enc↓ iff V0/V1 (valid frame); Res↓ never; `g_t=0` |
| `ResetHold` (reset unacknowledged; freeze sub-state of V0, §5.4) | per VP-1 | `ABSTAIN` | `s_floor` | `0` sentinel | `1` | frozen; `g_t=0`; **no phase counter increments** (`valid_in_phase` unchanged — hold frames count toward no cap) | unchanged (cleared at reset) | Enc↓ **never**; Res↓ **never** (all statistics frozen during hold; only timestamp bookkeeping updates — §4.8 step 2) |
| Invalid: `DimensionMismatch`/`NonFinitePixel`/`PixelOutOfRange`/non-monotonic `τ_t`/gap `Δt_t > Δt_max` | **false** | `ABSTAIN` | `s_floor` | `0` sentinel | `1` | frozen | **cleared** (context reset) | none; `g_t=0` |
| Duplicate/equal timestamps | true | `z_t` | normal | normal | normal | per §4.8 | set | normal (monotonicity is non-strict) |
| Long-static scene | true | stable `ABSTAIN` **only** under (StaticUpdatingStats) (Lemma 2(iii-a)); constant token-or-ABSTAIN behavior under V1 learning is empirical (iii-b); under frozen V2/V3 stats the token is constant (no decay asserted) | `s_floor` / normal | defined when eligible | per formula | frozen while abstaining | unchanged while abstaining | Enc↓ continues on valid frames **in V0/V1 only**; frozen in V2/V3 |
| Extreme gain/contrast (`x' = a·x+b`, kept in `[0,1]`) | true | `z_t` | finite | finite | finite | per §4.8 | set | finite (Lemma 1 up to `ε0`) |
| Noise burst (adversarial) | true | varies | finite | finite | finite | per §4.8 | set on eligible | **Theorem 1 bound applies only in the bucket-governed regime (V2/V3)**; in V0/V1 bypass admissions = eligible count (control arm (g) runs post-`READY`, §9.3) |
| Saturation (no `Unseeded` slots; post-`READY` always) | true | nearest `Active` code | finite | finite | finite | per §4.8 | set | no new POID ever (§5) |
| Duplicate patches (identical `s_g`) | true | `z_t` | finite | finite | finite | per §4.8 | set | `u_t` has repeated blocks; no special path |

For abstaining/invalid frames the emitted `gate_score φ_t` is computed from the sentinel row (`s_floor/s_max`, `0`, `I_t` as above, frozen `c_t`) so every emitted field is finite and in range; `g_t = 0` is forced by eligibility, not by `φ_t`. All `surprisal`, `gate_score`, `residual_z` (= `u^res_t`), and `epistemic_uncertainty` fields are finite by the Corollary of §4.3 and Lemma 3.

### 4.8 Learning Input Gate — VP-8

**Single rate timebase.** `ρ*` is measured **per eligible frame**. The bucket refills, `τ` updates, `c_t` updates, residual statistics update (eligible frames in V0/V1 only, §4.6), and phase counters count **only on eligible frames**; abstaining and invalid frames leave all gate state untouched. This one choice aligns the pseudocode, Theorem 1, the dual-ascent metric `ρ̂`, WP-09 acceptance, and the control expectations. In particular, `BelowNormFloor` stretches (e.g. a long static scene decaying to stable `ABSTAIN`) **cannot ratchet `τ`**: representation abstentions are excluded from `τ` updates by construction, so recovery after a static stretch resumes from the pre-stretch threshold. This exclusion is the decided behavior (rationale: `τ` calibrates admission *among learnable frames*; abstention is an encoder/quantizer outcome, not gate evidence).

**Persistence factor (over eligible frames):** `c_t = β_c·c_{t−1} + (1−β_c)·1[consistent_t]`, updated only on eligible frames (frozen otherwise), where `consistent_t = (z_prev exists) ∧ ((z_t = z_prev) ∨ (s_t ≤ κ·s_max))`. At the first eligible frame `c_0 = 0` and `consistent = false`, so `c` stays 0 until evidence arrives. `c_t ∈ [0,1]` for all `t` (convex EMA of `0` and indicators in `{0,1}`).

**Gate score (all four defined variables used; computed on every eligible frame in both gate modes):**

$$ \phi_t = w_s \frac{s_t}{s_{\max}} + w_r \tanh(u_t^{res}) + w_I I_t + w_c\, c_t, \qquad w_s+w_r+w_I+w_c = 1. $$

**Lemma (score range).** `φ_t ∈ [0,1]` for every frame. *Proof.* Weights are nonnegative and sum to 1; `s_t/s_max ∈ [0,1]` (`s_t ∈ [0,s_max] ∪ {s_floor}`, `s_floor < s_max` by Lemma 3); `tanh(u^res) ∈ [0,1)` since `u^res ≥ 0`; `I_t ∈ (0,1]`; `c_t ∈ [0,1]` (above). A convex combination of values in `[0,1]` lies in `[0,1]`. ∎

**Exact per-frame operation order (whole pipeline, VP-1…VP-9; authoritative):**

```
Inputs: frame (x_t, τ_t); persisted pipeline state (§5.4); phase Φ ∈ {V0,V1,V2,V3};
reset_unacked flag. Every outcome flows through the shared TAIL (step T) — no early
return skips cap/overlay bookkeeping. Within a frame, the VisionTokenEvent is emitted
before any VisionReadyEvent produced by TAIL.

1. frame_id ← next_frame_id; next_frame_id += 1.                    # every ARRIVED frame
   VP-1 validate against τ_prev_arrived (COMPARE BEFORE WRITE; precedence §4.7);
   then τ_prev_arrived ← τ_t.                                       # every arrived frame
   If invalid: emit sentinel event (§4.7); clear z_prev/h_prev; → TAIL(INVALID).
2. Valid frame: STARVE_VALID ← (τ_last_valid set ∧ τ_t − τ_last_valid > guard_ns)
   [compare BEFORE write; false when τ_last_valid unset]; τ_last_valid ← τ_t.
   If reset_unacked: outcome RESETHOLD — emit ResetHold event (§4.7); caches unchanged;
   NO phase counter, statistic, ring, or overlay flag (other than STARVE_VALID above)
   changes; valid_in_phase is NOT incremented during hold; → TAIL(RESETHOLD).
   Else: valid_in_phase += 1; VP-2 store raw frame; VP-3 DCN + summaries → u_t.
3. VP-4 forward with PRE-update stats → ẑ_t, h_t (§4.3 steps 1–3).
4. Encoder stats update with z_raw_t  IFF Φ ∈ {V0,V1}.   (valid non-hold frames only,
   reached only past step 2's hold branch; frozen in V2/V3.)
5. Outcome dispatch for valid non-hold frames:
   a. ‖ẑ_t‖ < norm_floor → BELOWFLOOR: STARVE_ELIGIBLE raise-check (below); emit
      BelowNormFloor event (§4.7); caches unchanged; → TAIL(BELOWFLOOR).
   b. VP-5: if Φ = V0: consume exactly ONE spawn-stream uniform u (unconditional);
      d² = min over Active codes of ‖h_t−c_k‖² (d² := d²_max if none);
      p_spawn = min(1, d²/d²_max); if u < p_spawn ∧ ∃ Unseeded slot ∧ codes_seeded < V:
      seed lowest-index Unseeded slot (§4.4). Then assignment over Active codes
      (hysteresis vs z_prev) → z_t. If no Active code (non-V0 only) → NOACTIVE:
      STARVE_ELIGIBLE raise-check; emit NotReady-noActive event (§4.7); → TAIL(NOACTIVE).
      STARVE_ELIGIBLE raise-check (outcomes a/b, valid-but-ineligible):
        if τ_last_eligible unset ∨ τ_t − τ_last_eligible > guard_ns: SET STARVE_ELIGIBLE.
   c. ELIGIBLE (assignment produced z_t): τ_last_eligible ← τ_t; CLEAR STARVE_ELIGIBLE;
      record D_t = ‖h_t − c_{z_t}‖² into distortion ring IFF Φ = V1;
      usage_{z_t} += 1 IFF Φ ∈ {V1,V2}. Continue at step 6.
6. VP-7: P̂_t ← VP-6 prob (pre-update distribution); s_t (s_floor if no z_prev);
   r_t if h_prev exists else undefined; u^res_t from PRE-update residual stats
   (0 sentinel if undefined); I_t ← 1/(N_{z_prev}+1) (N:=0 if no z_prev).
   scored := (Φ = V2 ∧ z_prev existed)   # scored-transition predicate (§7.2.1)
7. Residual stats update with r_t  IFF Φ ∈ {V0,V1} ∧ r_t defined.
8. VP-8: c_t update (consistent_t per §4.8); φ_t computed (both modes).
   bypass (Φ ∈ {V0,V1}): g_t = 1; b ← min(B_cap, b + ρ*) (refill-track, no consume);
     τ unchanged (τ_min). Emitted gate_threshold = τ_t (= τ_min).
   bucket-governed (Φ ∈ {V2,V3}):
     b' ← min(B_cap, b + ρ*); admit ← (φ_t ≥ τ_t) ∧ (b' ≥ 1); g_t ← admit ? 1 : 0;
     b ← b' − g_t;  IFF Φ = V2: τ ← clip(τ + η_τ·(g_t − ρ*), [τ_min, τ_max])  (V3: τ frozen).
9. If g_t = 1: phase-table updates (§7.2) —
   V1: codebook EMA + dormancy decay; v1_admitted += 1 (increment BEFORE the recycle
       check, so recycling is first eligible on the N_warm-th admitted V1 frame —
       §4.4); residual-cache update (r_t defined; §4.4); recycle check (§4.4);
       p/W updates from PRE-update snapshots IFF h_prev exists (pre-step-10 cache).
   V2/V3: Markov decay/increment + N_i  IFF z_prev exists (else no transition to learn).
   V0: nothing further (spawning applied at step 5b).
10. h_prev ← h_t; z_prev ← z_t.                        # eligible frames only
11. Counters/rings: eligible_in_phase += 1; admission ring push g_t (Φ ∈ {V2,V3});
    if scored: surprisal ring push s_t; scored_in_V2 += 1 (§7.2.1). Emit VisionTokenEvent
    (abstain_reason per §8.1 truth table). → TAIL(ELIGIBLE).

TAIL(outcome):   # reached by EVERY outcome; INVALID/RESETHOLD change no counter → no-op
  if outcome ∈ {BELOWFLOOR, NOACTIVE, ELIGIBLE}:
     normal_exit := (outcome = ELIGIBLE ∧ Φ's §7.2.1 criteria met on current windows)
     cap_exit    := (valid_in_phase ≥ cap_mult · eligible_cap(Φ))
                    ∨ (outcome = ELIGIBLE ∧ eligible_in_phase ≥ eligible_cap(Φ))
     Precedence: normal-exit criteria are evaluated BEFORE caps — if both trigger on
     the same frame, the exit is NORMAL. At most one phase transition per frame.
     Apply the §7.2 transition for Φ (normal or cap path, incl. V0 K=0 hold and
     estimator-availability recording §7.2.1); set/clear overlay flags (§7.3);
     perform READY freeze when entering V3.
  Emit VisionReadyEvent iff (status, phase, overlay_flags) changed during TAIL.
```

**Initial gate state:** `b_0 = B_cap`, `τ_0 = τ_min`, `c_0 = 0` (fractional bucket levels are permitted; admission consumes exactly 1).

**Theorem 1 (Token-bucket bounded work / anti-flooding — bucket-governed regime).** Whenever the bucket governs `g_t` (phases V2 and V3), letting `E` be the number of eligible frames and `A` the number of admissions over any eligible subsequence, `A ≤ B_cap + ρ*·E`. Consequently `A ≤ B_cap + ρ*·T` over the whole stream (`E ≤ T`).

*Proof.* Index eligible frames `e = 0…E−1`; let `b_e` be the bucket after eligible frame `e` and `A_e` admissions up to `e`. On each eligible frame, `b_{e+1} + A_{e+1} = min(B_cap, b_e+ρ*) − g_e + A_e + g_e = min(B_cap, b_e+ρ*) + A_e ≤ b_e + ρ* + A_e`. Induction: `b_e + A_e ≤ b_0 + ρ*·e`. Since `b_e ≥ 0` (admission requires `b' ≥ 1` before consuming 1) and `b_0 ≤ B_cap`, `A ≤ B_cap + ρ*·E ≤ B_cap + ρ*·T`. Ineligible frames change neither side. The bound holds for any stream, including adversarial noise bursts, and all allowed `B_cap, ρ*, τ`. ∎

**Bypass regime (V0/V1).** The gate runs in bypass: `g_t = 1` on every eligible frame, bucket refill-tracked but not consumed, `φ_t` still computed and emitted, `τ` held at `τ_min`. Then `A = E_T ≤ T` — the trivial linear bound; Theorem 1 does **not** apply in bypass (any “admissions bounded by Theorem 1” claim is scoped to V2/V3). Theorem 2 (§6) is unaffected.

**Dual-ascent threshold — engineering hypothesis (not proved; labelled empirical).** Over eligible frames the recurrence `τ ← clip(τ + η_τ(g−ρ*), …)` drives `τ` toward the `ρ*`-quantile of `φ_t` over eligible frames: raising `τ` lowers `E[g] = P(φ_t ≥ τ_t)` over eligible frames, so mean drift `η_τ(E[g]−ρ*)` vanishes near `τ*` with `P(φ_t ≥ τ* | eligible) ≈ ρ*`. This is a *stochastic-adaptation* claim, not a convergence proof.
- **Metric:** `ρ̂` = mean of the admission ring over the trailing `W_win = 2000` **eligible** frames (§7.2.1); defined only when the ring is full.
- **Acceptance:** whenever `ρ̂` is defined (§7.2.1 — at normal V2 exit the ≥2000-eligible minimum guarantees this; on cap paths or in V3 it may be unavailable), `ρ̂ ∈ [0.5ρ*, 1.5ρ*]` is checked: out-of-band sets the `RHO_BAND` overlay (§7.3) — it does **not** block the READY transition (the bucket bound guarantees anti-flooding regardless of `τ` calibration), but `DEGRADED` status withholds tokens until the band is met again in V3. Unavailable `ρ̂` neither raises nor clears `RHO_BAND`. On the **static control** (§9.3) eligible frames decay to (near) zero and admissions are 0 — the expectation is "no spurious admission", not a `ρ̂` value on an empty window.
- If the band is not met, `η_τ` or `ρ*` is recalibrated (still adaptive, never a hard-coded rule).

**Gate state across phases:** V0/V1 — bypass (bucket refill-tracked to `B_cap`, `τ` held at `τ_min`, `φ_t` computed, `c_t` updated per eligible frame); V2 — bucket-governed, `τ` adapting; V3 — bucket-governed, `τ` frozen at its calibrated value. `b_t`, `τ_t`, `c_t` are part of persisted state (§7.3, WP-13).

---

## 5. Token Identity Lifecycle

### 5.1 Two-level ID scheme

- **Internal code slot** `k ∈ {0,…,V−1}`: indexes learned prototype `c_k`, its EMA state, and its lifecycle state (§5.2).
- **Public observation ID (POID)** `o_t ∈ {0,…,N_O−1}`, `N_O=V+1=65`: the value consumed by `active_inference` (`FactoredSpace`/`Observation`). For an `Active` code `k`, `POID = k`; `ABSTAIN` is `POID = V`. A slot's POID is its index for the whole life of a lifecycle `version` (§5.4); unused POIDs (slots never seeded, or `Retired` before first emission) are simply never emitted.
- **Generation** `generation_k`: per-slot counter incremented on every `VISION_RESET` (§5.4); part of persisted identity. A token's full meaning is identified by `(POID, version, generation_k)`.
- **Lifecycle version** `version`: pipeline-wide counter incremented on every `VISION_RESET`; carried in every `VisionTokenEvent`. Semantic-identity guarantees (§5.3) are stated *within a fixed version*. (Distinct from the checkpoint schema version, §5.4/WP-13.)

### 5.2 Slot state machine (complete)

States: `Unseeded → Active ⇄ Dormant → (recycled) Active`; at `READY`, `Dormant → Retired` and `Unseeded → Retired` while `Active` stays `Active` (frozen); any state `→ Unseeded` only via `VISION_RESET` (with `generation_k += 1`).

| State | Meaning | Assignment-eligible? | Reachable transitions |
|---|---|---|---|
| `Unseeded` | Never spawned in this version; `c=m=n=usage=0` | No | → `Active` by V0 spawning (§7.1); → `Retired` at `READY` |
| `Active` | Seeded prototype; may be assigned | **Yes (only state searched)** | → `Dormant` when EMA mass decays `< n_dead` (V1, §4.4); stays `Active` at `READY` (then frozen, §5.3) |
| `Dormant` | Seeded but starved (`n_k < n_dead`); `(m,n,c)` frozen | No | → `Active` by dead-code recycling (V1, §4.4, lowest-index first) or V1-exit revival (§4.4); → `Retired` at `READY` |
| `Retired` | Identity reserved forever within this version; never assigned/assigned-eligible after `READY` | No | → `Unseeded` only via `VISION_RESET` |

Pre-`READY` (V0/V1) recycling/spawning/dormancy are construction steps: the host does not consume tokens until `READY` (§7.3), so no public meaning exists to violate. **At `READY`** the freeze of §5.3 applies: `Dormant` and `Unseeded` slots become `Retired` (POIDs reserved, `N_O` unchanged so `FactoredSpace` dimensions never change), `Active` slots stay `Active`, and no further spawning, recycling, dormancy, or retirement transitions occur within the version. **Lemma 2′ note:** the `Active`-set is nonempty at `READY` whenever V1 was entered with `K ≥ 1` (V1-exit invariant, §4.4; V2/V3 perform no slot transitions).

### 5.3 Post-`READY` freeze (Option A — decided) and Proposition 2

**Freeze policy.** On entering V3 (`READY`), everything that determines token identity is frozen, permanently within the version:

- **Frozen (bitwise):** encoder `W`; predictor `p`; encoder statistics `(μ_W, σ²_W)`; residual statistics `(μ_r, σ²_r)`; every prototype `c_k` and its accumulators `(m_k, n_k)`; `usage_k`; slot states; residual cache `(h_best, r_best, frame_id_best, present)`; `τ` (at its V2-calibrated value); spawning/recycling/dormancy (disabled, not merely idle); hysteresis coefficient `δ_h` (config constant in all phases).
- **May still update post-`READY`:** Markov tables `w, ρ, N_i` (prediction over tokens — does not change which token a frame maps to); LIG bucket `b` and persistence `c_t` (runtime gate state); caches `h_prev`, `z_prev` (ephemeral runtime state, §9.5). Nothing else.

**Proposition 2 (Post-`READY` token-identity invariance — proven).** Within a fixed `version` after `READY`, the assignment function is time-invariant: for any unit-norm `h` and any runtime `z_prev`, `z = A_{READY}(h, z_prev)` where `A_{READY}` depends only on the frozen `(W*, μ_W*, σ²_W*, {c_k* : Active}, δ_h)`. In particular every POID's nearest-neighbor region is fixed, and hysteresis can only retain `z_prev` within the fixed margin `δ_h` of that frozen partition.

*Proof.* Post-`READY` token assignment (§4.4) is `argmin` over the frozen Active prototypes with hysteresis against frozen `δ_h`; `h` itself is produced by the frozen encoder/statistics (statistics frozen from V2 onward per §4.1, hence in particular at `READY`). No quantity on the right-hand side changes after the freeze (updates permitted post-`READY` touch only Markov/gate/cache state, none of which enters `A`). Hence the map `(h, z_prev) ↦ z` is a fixed function for the remainder of the version. ∎

**Guarantee.** "0 old IDs change meaning during normal operation; the only meaning change is an explicit, counted `VISION_RESET` (§5.4)." Verified by **HQ-7** (§2, §9.5), which now measures drift on a normal post-`READY` trajectory (drift must be exactly 0 on the frozen set) — not merely resume equality.

### 5.4 `VISION_RESET` event and handshake (exact schema)

Trigger: host calls `request_reset()` on the pipeline (host API, WP-11/WP-16; perception never initiates factor writes). Effects, atomically before the next frame is processed (full clear list):

1. `version += 1`, `reset_count += 1`; every slot: `state=Unseeded`, `c=m=n=usage=0`, `generation_k += 1`; `codes_seeded=0`.
2. `W ← W_0` redrawn from the `domain=0` stream seeded `stream_seed(seed, 0, reset_count)` (§4.3); spawn stream recreated from `stream_seed(seed, 1, reset_count)`; `p ← 0`; `(μ_W,σ²_W) ← (0,0)`; `(μ_r,σ²_r) ← (0,0)`; residual cache cleared (`present=false`).
3. Markov tables cleared (`w,ρ,N_i,W_i = 0`, tracked sets empty); gate re-initialized (`b=B_cap`, `τ=τ_min`, `c=0`); `z_prev`/`h_prev` cleared; phase `:= V0`; status `:= RESET` (unacknowledged); overlay flags `:= 0`; phase rings (distortion/surprisal/admissions) cleared; all counters (eligible/valid per phase and total, `v1_admitted`, `v0_hold_count`) `:= 0`; `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` `:= None`. **Not reset:** `next_frame_id` (monotonic across versions), `seed`/`config`.
4. Ring buffer contents cleared (all slots invalidated).
5. Set `reset_unacked := true`. Emit `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}` via `VisionObservationSink::on_reset` and `VisionReadyEvent{status: RESET, …}` (§7.3); `frame_id` is the current `next_frame_id`. Both are counted in `reset_count` and persisted.

**Hold semantics (single rule).** `phase := V0` takes effect at request time (item 3), *not* at acknowledgement; `reset_unacked` is a freeze sub-state of V0. While `reset_unacked`, arrived frames perform **timestamp bookkeeping only** (`frame_id`/`next_frame_id`, `τ_prev_arrived`, `τ_last_valid` and the `STARVE_VALID` flag — §4.8 steps 1–2): statistics, codebook, Markov, gate, rings, phase counters (`valid_in_phase` is **not** incremented, so hold frames count toward no cap), overlay flags (other than `STARVE_VALID`), and caches are all frozen; valid frames emit `ResetHold` abstentions (§4.7) and the host must keep feeding `ABSTAIN`. The host calls `acknowledge_reset(version)` (must match the current `version`; stale acknowledgements are rejected with `StreamStateInvalid`): on acknowledgement `reset_unacked := false`, status `:= NOT_READY` (phase is already V0 with zeroed counters — acknowledgement starts no phase transition), and a `VisionReadyEvent` is emitted. The host (not perception) resets vision-dependent model state upon `on_reset` — perception never writes `A`/`B`/`C`/`D`/`E` (§8.3). A second `request_reset()` while unacknowledged is a no-op error (`StreamStateInvalid`) — resets never stack.

**Persistence** (§7.3, WP-13) includes every lifecycle field: per-slot `state`, `c_k, m_k, n_k, usage_k, generation_k`; pipeline `phase`, overlay flags, lifecycle `version`, `reset_count`, unacknowledged-reset flag; `codes_seeded`; `z_prev`, `h_prev`; residual cache; Markov tables + `N_i` + `W_i`; LIG `b, τ, c`; distortion/surprisal/admission rings + fill counts; all phase/total counters (incl. `scored_in_V2`); `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible`; `next_frame_id`; all statistics; `W`, `p`; both RNG stream states; ring contents; full config; checkpoint schema version (distinct from lifecycle `version`, §8.1/WP-13).

---

## 6. Complexity Analysis (no quadratic bottleneck — Theorem 2)

All storage is `f64` except ring frames (`f32`, 4 B/value). DCN output is `f64`: `P·C` values × 8 B. Byte figures below are logical field sums (types as stated in §4–§5/WP-13 schema); `MB` = 10^6 B.

| Component | Time/frame | Total (`T`) | Memory (space) | v0 numeric |
|---|---|---|---|---|
| **VP-1** Ingest & quality | `O(P)` | `O(T·P)` | `O(1)` (+ timestamp state) | < 1 KB |
| **VP-2** Ring buffer | `O(P)` | `O(T·P)` | `O(B_ring·(P·C·4 + 16))` B | 16·(49152+16) = 786,688 B ≈ 0.79 MB |
| **VP-3** DCN + summaries | `O(P)` | `O(T·P)` | `O(P·C·8)` B (f64 output) | 4096·3·8 = 98,304 B ≈ 0.098 MB |
| **VP-4** Encoder | `O(P + D·M)` | `O(T(P+D·M))` | `O(D·M + D)` f64 (+ stats) | W 98,304 + p/μ/σ² 768 ≈ 99 KB |
| **VP-5** EMA-VQ (+ dormancy, seeding, cache) | `O(V·D)` | `O(T·V·D)` | per slot `c`256+`m`256+`n`8+`usage`8+`gen`8+`state`1 = 537 B; cache 273 B | 537·64 = 34,368 B ≈ 34 KB |
| **VP-6** Markov | `O(k_max)` | `O(T·k_max)` | per source ≤ k_max·12+25 = 121 B (entries: dest `u32` + `w` f64; `ρ`, `W_i` f64; `N_i` u64; count `u8`) | 121·64 = 7,744 B ≈ 8 KB |
| **VP-7** Stats (+ residual cache feed) | `O(D + k_max)` | `O(T(D+k_max))` | `O(D)` | < 1 KB |
| **VP-8** LIG | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **VP-9** Adapter | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **Phase rings/counters/RNG** | `O(1)` | `O(T)` | distortion 1000·8 + surprisal 1000·8 + admissions 2000·1 + 3 fill counts·4 | 18,012 B |
| **Persistence (WP-13)** | `O(B_ring·(P·C·4+16) + D·M·8 + V·D·16 + V·(k_max·12+25) + rings)` per save (transient) | — | per-field table below (ring 786,688 + `W` 98,304 + stats/`p` 784 + codebook 34,368 + Markov 7,744 + rings 18,012 + caches/counters/timestamps/RNG/header/checksum 978) | 946,878 B ≈ 0.95 MB during save, not resident |
| **Total resident** | **`O(P + D·M + V·D)`** | **`O(T(P + D·M + V·D))`** | **`O(B_ring·P·C + D·M + V·D + V·k_max + windows)`** | **786,688+99,072+34,368+7,744+18,012+714 = 946,598 B ≈ 0.95 MB** (budget ≤ 4 MB, HQ-6) |

**Persisted state — one per-field size table (normative; WP-13 `VISION-CHK-v1`, big-endian).** These widths define both the serialized form and the resident logical sums above (header/config/checksum rows are serialization-only and excluded from the resident total):

| Field group | Layout | Bytes (v0) |
|---|---|---|
| Header | `schema_version` u32 (4) + 11 dims (`H,W_px,C,p_patch,D,V,M,G,k_max,B_ring,W_win`) u32 (44) | 48 |
| `VisionConfig` mutable group | 28 fields big-endian (23×f64 + `N_warm,guard_ns,Δt_max,cap_mult,seed` u64) | 224 |
| Ring buffer | 16 × (4096·3 f32 frames + `τ_t` u64 + `frame_id` u64) | 786,688 |
| Encoder `W` | `D·M` f64 | 98,304 |
| Predictor `p` / stats | `p` 256 + `(μ_W,σ²_W)` 512 + `(μ_r,σ²_r)` 16 | 784 |
| Codebook | per slot (`state` u8 1 + `c_k` 256 + `m_k` 256 + `n_k` 8 + `usage_k` u64 8 + `generation_k` u64 8 = 537) × 64 | 34,368 |
| Residual cache | `present` u8 1 + `h_best` 256 + `r_best` f64 8 + `frame_id_best` u64 8 | 273 |
| Ephemeral caches | `h_prev` (exists u8 + 256) + `z_prev` (exists u8 + token u32) | 262 |
| Markov | per source (`count` u8 1 + `ρ_i` 8 + `W_i` 8 + `N_i` u64 8 + ≤8×(dest u32 4 + `w` f64 8)) ≤ 121 × 64 | 7,744 |
| LIG state | `b`, `τ`, `c_t` (3×f64) | 24 |
| Phase rings | distortion (1000×f64 + fill u32) + surprisal (1000×f64 + fill u32) + admissions (2000×u8 + fill u32) | 18,012 |
| Counters/flags | u64 counters (`next_frame_id, version, reset_count, v0_hold_count, valid_in_phase, eligible_in_phase, v1_admitted, scored_in_V2`, totals×3) + `codes_seeded` u32 + `phase` u8 + `overlay_flags` u16 + `reset_unacked` u8 | 96 |
| Timestamps | `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` (3×(u64 + tag u8)) | 27 |
| RNG states | both SplitMix64 stream states (domains 0/1), 2×u64 | 16 |
| Checksum | trailing FNV-1a64 (repo convention, `src/memory/format.rs`), big-endian u64 | 8 |
| **Total persisted** | | **946,878 B ≈ 0.95 MB** (resident excl. header/config/checksum: 946,598 B) |

The operation-count budget (HQ-6) is consistent with these rows: ≈12k (ingest) + ≈50k (DCN + patch summaries) + ≈12k (`W u_t`) + ≈2k (VQ) + `O(k_max)` (Markov) + `O(V)` (dormancy decay, V1 admitted frames) + `O(1)` (gate, seeding draw, ring pushes) ≈ `8·10^4` operations per frame, under the `2.5·10^5` budget with margin for the `p`-update and Welford passes. Dormancy decay touches `O(V)` scalars on admitted V1 frames — dominated by the `O(V·D)` assignment already counted; the residual cache update is `O(D)` on admitted V1 frames, dominated by the encoder row; distortion recording reuses the assignment distance (`O(1)` extra).

**Theorem 2 (No quadratic bottleneck).** Total runtime and peak resident memory contain no `O(T²)`, `O(P²)`, `O(G²)`, `O(D²)`, `O(V²)`, or `O(k_max²)` term. With fixed architectural constants, runtime is `O(T)` and resident memory is `O(1)`.

*Proof.* By inspection of every row: no pairwise pixel/patch/token attention, no Gram/covariance matrix, no full-history sort, no all-pairs affinity. The Markov table stores `≤ k_max` destinations per source (`O(V·k_max)`, no eviction scans). Seeding (§7.1) uses streaming k-means++ over incoming frames with `O(V·D)` nearest-distance recomputation and `O(V·D)` code storage. Dormancy decay, the residual cache, and the fixed-size phase rings are `O(V)`/`O(D)`/`O(1)` per frame. Persistence is a bounded one-shot serialization per save, not accumulated per frame. The fixture generator (WP-14) is `O(T·P)` per stream and streams frames on the fly without materializing the full stream. ∎

---

## 7. First Vision-Learning Sequence V0–V3

### 7.1 Seeding without a large buffer (streaming k-means++, exact probability)

The ring buffer (`B_ring=16`) is for 1-step replay only; it is **not** the seed source. Seeding is **streaming k-means++ over incoming eligible frames** with bounded state: the codebook (`O(V·D)`) only — the nearest-code distance is recomputed per frame — **no large buffer is required**.

Algorithm (V0 only; `domain=1` SplitMix64 stream, §4.3; exactly one uniform draw per eligible V0 frame, consumed unconditionally):
- Let `d² = min_{k Active} ‖h_t − c_k‖² ∈ [0,4]` (unit vectors; `d²_max = 4`). If no `Active` code exists, `d² := d²_max`. Spawn at the lowest-index `Unseeded` slot with probability

$$ p_{spawn} = \min\!\big(1,\ d^2 / d^2_{max}\big) = \min\!\big(1,\ d^2/4\big), $$

drawn against the frame's uniform `u` (spawn iff `u < p_spawn`, an `Unseeded` slot exists, and `codes_seeded < V`). Edge cases: zero codes ⇒ `p_spawn = 1` and `u < 1` always, so the **first eligible frame always seeds slot 0**; `d²=0` (identical to an existing code) ⇒ `p_spawn=0`, never spawns a duplicate; near-antipodal `d²→4` ⇒ `p_spawn→1`. Stop spawning permanently once `V` codes exist or V0 exits (§7.2). Seeding a slot sets the §4.4 seeding state; assignment on the same frame then proceeds over the (possibly newly extended) Active set.

*Expected behavior (engineering hypothesis, not a proof):* the normalized `d²/4` rule is the streaming k-means++ heuristic — uncovered regions (large `d²`) spawn preferentially, so codes spread over the `h` distribution. Reaching all `V` codes within the frame caps is **empirical**: WP-11/WP-12 acceptance requires the room fixture (§9.2) to seed `V` codes within cap on ≥ 4 of 5 seeds; failure exercises the bounded `DEGRADED` paths of §7.2 (proceed with the seeded subset `K ≥ 1`; the `K=0` starvation hold is defined in §7.2). Seeding is deterministic per seed.

### 7.2 Phase table (exact per-component updates, caps, exits)

Stream assumptions for all phases: nominal 10–20 Hz with `Δt_t ≤ Δt_max` enforced by VP-1; **all caps and windows count eligible frames**, with parallel **valid-frame caps** (`cap_mult ×` eligible caps) guaranteeing termination on never-eligible streams (§7.2.1); **starvation guards** on stream timestamps (§7.3). Learning rates `η_W, η_p` apply **only in V1** — there is no annealing schedule and no partial-rate phase; every component is either updating at its §4.1 rate or frozen, per this table. **Statistics (both families) update in V0/V1 only and are frozen in V2/V3** — this is what makes the V2 token process stationary (representation *and* standardization fixed), as required by the V2 exit estimator.

| Component | **V0 Seed** | **V1 Emerge** | **V2 Calibrate** | **V3 Ready (post-`READY`)** |
|---|---|---|---|---|
| `W`, `p` | frozen (`W_0`, `0`) | **update** on admitted (bypass ⇒ every eligible) at `η_W`, `η_p` | frozen | frozen |
| Welford `(μ_W,σ²_W)`, residual `(μ_r,σ²_r)` | **update** (valid / eligible resp.) | **update** | frozen | frozen |
| Codebook `c/m/n` EMA | off (spawning sets state) | **update** on admitted + dormancy decay | frozen | frozen |
| Spawning | **on** (§7.1) | off | off | off |
| Dormancy / recycle | off | **on** (after `N_warm` within-V1 admitted; §4.4) | off | off (permanently) |
| Markov `w, ρ, N_i` | off (uniform prior) | off | **update** on admitted | **update** on admitted |
| Bucket `b` | refill-track (no consume) | refill-track | governs (refill/consume) | governs |
| `τ` | held `τ_min` | held `τ_min` | adapts (dual ascent) | frozen at calibrated value |
| `c_t`, `h_prev`, `z_prev` | update on eligible | update on eligible | update on eligible | update on eligible |
| Gate mode | bypass | bypass | bucket-governed (calibrating) | bucket-governed (active) |

| Phase | Goal | Entry (state resets) | Exit criterion (eligible caps; valid caps in parentheses) | On cap-not-met |
|---|---|---|---|---|
| **V0 Seed** | Build `V` distinct codes (§7.1) | stream start / post-reset ack (all counters/rings zero) | `codes_seeded = V`, or 300 eligible without `V` codes → log warning (internal trace; no status change) and extend to hard cap 600 eligible (2400 valid) | proceed to V1 with seeded subset `K` (`1 ≤ K ≤ V`): set `CAP_V0` overlay, log; subset codes are the vocabulary (unused POIDs never emitted; §5.2 freeze at `READY`). If `K = 0` when the valid cap (2400) binds: **starvation hold** — reset `eligible_in_V0 = valid_in_phase = 0` (spawn stream state is *not* reset), `v0_hold_count += 1`, remain in V0 (status `DEGRADED` via `STARVE_ELIGIBLE`); the hold repeats indefinitely while `K=0` and resumes automatically: the next eligible frame seeds slot 0 (§7.1) and counters accumulate from 0 |
| **V1 Emerge** | Encoder/predictor + codebook learning | V0 done (`CAP_V0` carried; distortion ring cleared, `v1_admitted=0`, residual cache cleared) | `eligible_in_V1 ≥ 1000` ∧ `U ≥ 0.75` ∧ distortion plateau (§7.2.1) — the distortion ring holds exactly one value per eligible V1 frame, so ≥1000 eligible ⟺ ring full — or cap: 3000 eligible / 12000 valid | at cap (either kind sets the same `CAP_V1` flag): proceed to V2; V1-exit invariant (§4.4) applied on either path. **Any** V1 exit clears `CAP_V0` (§7.3) |
| **V2 Calibrate** | Markov predictor + dual-ascent `τ` on a **stationary** token process (representation and statistics frozen — hence the freeze column above) | V1 done (`CAP_V1` carried; surprisal + admission rings cleared, `scored_in_V2=0`) | normal: `eligible_in_V2 ≥ 2000` ∧ `scored_in_V2 ≥ 1000` ∧ `ΔS_win ≥ 0.35·ln V` (§7.2.1 — explicit scored count guarantees the surprisal ring is full; ≥2000 eligible guarantees the admission ring is full, so `ρ̂` is defined and band-checked at exit: out-of-band sets `RHO_BAND`). Cap: 3000 eligible / 12000 valid | at cap (either kind): set `CAP_V2` marker; `ΔS_win`/`ρ̂` are **evaluated iff their rings are full, else recorded unavailable** (§7.2.1 — never a mean over partial data); proceed to `READY` freeze with current `τ`. **Any** V2 exit clears `CAP_V1` |
| **V3 Ready** | Consolidated operation (§5.3 freeze) | V2 done ⇒ `READY` freeze + `VisionReadyEvent` | — (terminal until reset/checkpoint). `RHO_BAND` clears when `ρ̂` is defined and in band; `CAP_V2` marker clears under the same condition but never affects status (§7.3) | — |

**Exit precedence and caps.** On any frame, normal-exit criteria are evaluated before caps (TAIL, §4.8): if both trigger, the exit is normal. Eligible-cap exits are evaluated on eligible frames; valid-cap exits on every valid non-hold outcome (TAIL is reached on `BelowNormFloor`/`NOACTIVE`/`ELIGIBLE` outcomes) — so an all-`BelowNormFloor` stream reaches the V0 hold / V1 / V2 valid caps in bounded valid frames. Eligible-cap and valid-cap exits set the **same** `CAP_V*` flag for that phase.

**Termination.** Every phase transition is reachable from the shared TAIL on any valid non-hold stream: each phase exits on its normal criteria, its eligible cap, or its valid cap (all finite), except the V0 `K=0` hold (host/stream-paced: it persists only while zero eligible frames arrive, and resumes on the first eligible frame) and the reset-hold sub-state (exits only on host acknowledgement, §5.4). Estimator availability (§7.2.1) never blocks a transition — unavailable estimators are recorded, not compared. Worst-case eligible training frames to `READY`: 6600 (HQ-5 budget). The train split provides 12600 stream frames (§9.2); WP-12 acceptance requires ≥ 60% eligible on the train split (≥ 7560), per split, so caps are reachable on the fixture. No phase rollback except `VISION_RESET` or the defined V0 hold.

#### 7.2.1 Phase-exit and monitoring estimators (normative)

Availability rule (applies to every estimator below): an estimator is **defined only when its ring is full**; otherwise it is *unavailable* and is never compared to a threshold (no means over partial data). Availability is a pure function of the persisted fill counts, so any observer can recompute it; cap exits record availability implicitly through those counts (and WP-11 logs it).

- **Distortion (V1).** `D_e = ‖h_e − c_{z_e}‖²` at assignment time (pre-update prototype), recorded for eligible frames in V1 into a ring of the last 1000 values (`D_e ≥ 0` always; finite by the Corollary). `mean_recent` = mean of the last 500 ring values, `mean_prev` = mean of the preceding 500. **Plateau (two-sided, total):** `Plateau ⟺ (mean_prev = 0 ∧ mean_recent = 0) ∨ (mean_prev > 0 ∧ mean_recent ≤ mean_prev ∧ (mean_prev − mean_recent)/mean_prev ≤ 0.01)`. Worsening distortion (`mean_recent > mean_prev`) therefore yields **false** always, including the zero branch (zero→positive is not a plateau); equal positive means yield true (relative change 0). Evaluated on each eligible V1 frame once the ring is full (1000 values ⟺ `eligible_in_V1 ≥ 1000`, since exactly one value is recorded per eligible V1 frame); the first evaluation is on the frame that fills the ring.
- **Utilization.** `usage_k` increments at assignment in V1/V2 only (§4.4). `U(t) = |{k : usage_k ≥ 1}| / K_seeded` (`K_seeded ≥ 1` whenever V1 is entered; if `K_seeded = 0` the pipeline is in the V0 hold and `U` is undefined/not evaluated). HQ-4 uses the same definition at `READY`.
- **Scored surprisal & `ΔS` (V2).** A **scored transition** is an eligible V2 frame with a prior eligible token (`z_prev` exists at pseudocode step 6; invalid frames and context resets clear `z_prev`, so invalid/gap stretches reduce scored counts — counters make this explicit). The **prequential** score `s^pre = −ln P̂_{pre}(z_t | z_prev)` (predictor distribution *before* this frame's Markov update — step 6 precedes step 9) is pushed to the surprisal ring (last 1000 scored values, wrapping) and `scored_in_V2` increments (persisted; reset at V2 entry). `ΔS_win` is **defined iff the ring is full (`scored_in_V2 ≥ 1000`)**, with `S_learned = mean(ring)`, `S_uniform := ln V`, `ΔS_win = ln V − S_learned`. Normal V2 exit requires `eligible_in_V2 ≥ 2000 ∧ scored_in_V2 ≥ 1000 ∧ ΔS_win ≥ 0.35·ln V` — the scored minimum, not the eligible minimum, guarantees fullness on streams with invalid-frame context resets.
- **Token-order-shuffle control (estimator).** Defined iff `ΔS_win` is defined, over the same 1000-token scored window: permute the window tokens (Fisher–Yates: for `i = n−1 downto 1`, draw `u`, `j = ⌊u·(i+1)⌋`, swap positions `i,j`; stream `stream_seed(seed, 2, reset_count)`, fresh per invocation), score prequentially against a **fresh** predictor (zero state, §4.5 updates on every shuffled transition), giving `S_shuf`, `ΔS_shuf = ln V − S_shuf`. Logged at V2 exit (or recorded unavailable with the window) and in HQ-5 evaluation; acceptance sanity: `ΔS_shuf ≤ 0.05·ln V` (a working predictor/scoring path must collapse under shuffling).
- **Admission rate `ρ̂`.** Mean of the admission ring (last `W_win=2000` eligible frames' `g` values, recorded in V2/V3 only; ring cleared at V2 entry, continuous across V2→V3). **Defined iff the ring is full** (2000 recorded admissions ⟺ ≥2000 eligible frames since V2 entry). Band `[0.5ρ*, 1.5ρ*]` per §4.8. On cap exits or in V3 before the ring fills, `ρ̂` is unavailable: `RHO_BAND` is then neither raised nor cleared by it (§7.3); once defined, the band check applies at V2-exit evaluation and on each eligible V3 frame.

### 7.3 Vision status mapping, overlay flags, and ready/reset handshake

`VisionPhase ∈ {V0Seed, V1Emerge, V2Calibrate, V3Ready}` (persisted; internal). The host-visible `VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}` is derived with precedence: `RESET` (unacknowledged reset) > `DEGRADED` (withholding condition below) > phase status (V0/V1 → `NOT_READY`; V2 → `CALIBRATING`; V3 → `READY`). While status ≠ `READY` the host withholds tokens (feeds `ABSTAIN`); token events still carry their computed `token_id` and `abstain_reason` (§8.1) for logging/evaluation.

**Overlay flags** (`overlay_flags: u16`, persisted; bit values normative). Lifetime policy (decided): every flag has a reachable clear; `CAP_V0`/`CAP_V1` are phase-scoped (they exist only during the next phase and clear at that phase's exit **on either path**); `CAP_V2` is a non-withholding quality marker in V3; only the transient flags and in-phase `CAP_V0`/`CAP_V1` withhold.

| Bit | Flag | Raised when | Cleared when | Withholds? |
|---|---|---|---|---|
| 1 | `STARVE_VALID` | valid frame with `τ_t − τ_last_valid(prev) > guard_ns` (compare-before-write) | next valid frame with gap ≤ `guard_ns` (re-evaluated per valid frame) | Yes (any phase) |
| 2 | `STARVE_ELIGIBLE` | valid-ineligible frame (`BelowNormFloor`/`NOACTIVE`) with `τ_last_eligible` unset ∨ `τ_t − τ_last_eligible > guard_ns` | next eligible frame | Yes (any phase) |
| 4 | `CAP_V0` | V0 exits by cap with `1 ≤ K < V` | at V1 exit (normal **or** cap) | Yes, during V1 only (its whole lifetime) |
| 8 | `CAP_V1` | V1 exits by cap (eligible or valid) | at V2 exit (normal **or** cap) | Yes, during V2 only |
| 16 | `CAP_V2` | V2 exits by cap (eligible or valid) | in V3 when `ρ̂` is defined and in band; may persist for the rest of the version as a marker | **No** — quality marker only; `READY` with this flag set is consumable |
| 32 | `RHO_BAND` | when `ρ̂` is defined (V2-exit evaluation, or in V3 once the ring fills) and out of `[0.5ρ*,1.5ρ*]` | when `ρ̂` is defined and in band (checked per eligible frame) | Yes (any phase) |

Flags persist across phase boundaries only within their stated lifetimes; `VISION_RESET` clears all (§5.4). **Status rule:** `DEGRADED` iff not `RESET` and (`STARVE_VALID ∨ STARVE_ELIGIBLE ∨ RHO_BAND ∨ CAP_V0 ∨ CAP_V1`) — by construction `CAP_V0` is set only during V1 and `CAP_V1` only during V2, and `CAP_V2` never contributes. Hence every reachable cap path reaches a consumable `READY` in V3 (with the `CAP_V2` marker possibly set, reported in `overlay_flags`), and no flag can become permanently sticky: cap flags clear at the next phase exit, transient flags clear on their stream conditions, and `CAP_V2` is non-blocking.

`VisionReadyEvent{status, phase, version, reset_count, codes_seeded, codes_active, overlay_flags, frame_id, timestamp_ns}` is emitted on **every** status, phase, or overlay-flags transition (including `READY`, each flag raise/clear, `RESET`, and reset acknowledgement). On `READY` with a reduced vocabulary (`codes_seeded < V`, §7.2 V0 cap path) the event reports the reduced counts; `N_O` is unchanged.

Checkpoint/resume preserves **all** vision state (§5.4 schema: phases, overlay flags, lifecycle fields, Markov + `N_i` + `W_i`, LIG `b/τ/c`, caches, residual cache, rings + fill counts, counters, timestamps, statistics, `W`, `p`, RNG states, ring contents, `next_frame_id`) so post-resume behavior is bit-identical within the same lifecycle `version`.

---

## 8. Interface Contract (active inference & future fusion)

### 8.1 Output record: `VisionTokenEvent`

| Field | Type | Invariant |
|---|---|---|
| `frame_id` | `u64` | monotonic arrival index (persisted `next_frame_id` sequence) |
| `timestamp_ns` | `u64` | non-decreasing, = `τ_t` |
| `token_id` | `usize` | `∈ {0,…,V}`; `V`=`ABSTAIN` |
| `valid` | `bool` | structural validity (VP-1) |
| `abstain_reason` | `Option<AbstainReason>` | per truth table below |
| `surprisal` | `f64` | finite, `∈ [0, s_max] ∪ {s_floor}` |
| `residual_z` | `f64` | finite, `≥ 0` (= `u^res_t`, sentinel `0` when undefined) |
| `epistemic_uncertainty` | `f64` | finite, `∈ (0,1]` |
| `gate_score` | `f64` | finite, `∈ [0,1]`; `φ_t` on eligible frames (computed in **both** gate modes, incl. bypass), sentinel formula on ineligible frames (§4.7) |
| `gate_threshold` | `f64` | finite, `∈ [τ_min, τ_max]`; current `τ_t` (`τ_min` while in bypass) |
| `admitted_to_learning` | `bool` | `g_t` |
| `event_boundary` | `bool` | eligible ∧ `z_prev` existed ∧ `z_t ≠ z_prev` ∧ `consistent_t` |
| `version` | `u64` | token-lifecycle version (§5.1) |

**Event semantics (single rule):** `abstain_reason` describes the **emitted token event**; host consumption is governed separately by `VisionStatus` (§7.3) and is never inferred from the reason alone. In particular an eligible token in phase V3 carries `reason = None` whether the current status is `READY` or `DEGRADED` (host withholds by status in the latter case).

**`abstain_reason` truth table (unique; rows are exhaustive and disjoint):**

| Case | `valid` | `token_id` | `abstain_reason` | `admitted_to_learning` |
|---|---|---|---|---|
| Invalid frame (any phase) | false | `V` | ∈ {`CorruptFrame`, `DimensionMismatch`, `NonFinitePixel`, `PixelOutOfRange`, `FrameGapExceeded`} | false |
| ResetHold (valid frame, unacknowledged reset) | true | `V` | `ResetHold` | false |
| `BelowNormFloor` | true | `V` | `BelowNormFloor` | false |
| No `Active` code (valid, above floor) | true | `V` | `NotReady` | false |
| Eligible, phase V0/V1/V2 | true | `z_t` | `NotReady` | per gate (phase table) |
| Eligible, phase V3 (status `READY` **or** `DEGRADED`) | true | `z_t` | `None` | per bucket |
| Eval-mode event (§8.4) | per row above with reported phase V3 | per row above | per row above (`None` for eligible) | **false always** (pass-local `frame_id`) |

Equivalently: `valid = false` ⟺ reason ∈ invalid set; `token_id = V` ⟺ reason ∈ {`BelowNormFloor`, `ResetHold`, `NotReady`-noActive, invalid set}; reason `None` ⟺ eligible ∧ phase V3 (operational or eval).

`AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, PixelOutOfRange, FrameGapExceeded}`. `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected_schema, found_schema}, StreamStateInvalid}` (schema-version mismatch vs state/config incompatibility distinguished in WP-13). `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}` (§5.4) and `VisionReadyEvent{…}` (§7.3) are emitted through the sink, not as token events.

### 8.2 Mapping to `active_inference` and `FactoredSpace` (host-owned; vision crate is dependency-free)

- Vision exposes observation cardinality `N_O = V+1 = 65` (`V` reserved for `ABSTAIN`) as plain `usize` token ids. **The `vision-perception` crate has zero dependencies (std only) and never imports `active_inference`** in production code or tests.
- The **host** (WP-16 contract, §8.3) maps `o_t = event.token_id` to `active_inference::model::Observation` (`pub type Observation = usize`, `types.rs:17`) and, for multimodal composition, constructs the factored space host-side, e.g. `FactoredSpace::new(vec![V+1, N_intero, N_proprio, N_touch])` (verified signature `pub fn new(cardinalities: Vec<usize>) -> ModelResult<Self>`, `factored.rs:26` in the `active_inference` crate), handling its `Result` in host code. This composition lives outside the vision crate and does not alter the vision encoder.
- **Boundary guarantee:** Vision never writes `A`/`B`/`C`/`D`/`E` in `SparseGenerativeModel`, never invokes or alters the 13 frozen JSON teacher tools.

### 8.3 Host integration boundary (deferred delivery; contract defined)

The conversion of `VisionTokenEvent` → `active_inference::Observation` and its injection into the `UnifiedAgent` passive-perception/`Learner` path is a **host/runtime responsibility** (deferred to a later host increment, WP-16 in `ENGINEERING.md`). This document defines the seam: a `VisionObservationSink` trait — **owned by VP-9 (`adapter.rs`, WP-10)** — with `fn emit(&mut self, event: &VisionTokenEvent)` and `fn on_reset(&mut self, event: &VisionResetEvent)` (default no-op `on_reset` permitted for sinks that never reset), plus the reset acknowledgement handshake of §5.4 (`acknowledge_reset(version)`). The orchestrator (WP-11) passes status/phase/version/overlay values to the adapter as plain arguments; the adapter does not import the orchestrator (no dependency cycle, WP-10/WP-11). Implementation of that seam does **not** modify the 13 tool schemas.

### 8.4 Frozen-model evaluation mode (read-only; normative)

`FrozenModelEvaluation` (§7.1) scores frame sequences against trained state with **zero mutation**: persistent state is bitwise unchanged by a pass (WP-12 asserts snapshot-hash equality before/after). Mechanically it is a **lightweight mutable view**: a working copy derived from a snapshot temporarily replaces the model's working fields, the pass runs on the view, and the fields are restored byte-identically (restore-and-verify on an in-memory copy). A pass is a **replay** of a recorded sequence, not a continuation of the operational stream; no (informal, not normative) equivalence is claimed between replay outputs and any continuously-run model.

**Snapshot object (normative).** A snapshot is a deep copy of the **entire persistent model state** (§6 per-field table; WP-13 schema): hyper-parameters, codebook/encoder, Markov predictor tables `(w, ρ, N_i, W_i)`, gate state `b`, `τ`, `c_t`, statistics `(μ_W,σ²_W)`, `(μ_r,σ²_r)`, counters/rings incl. fill counts, `overlay_flags`, `phase`, `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` (with unset bits), `next_frame_id`, and ephemeral caches `h_prev`/`z_prev` with existence flags. Capture points (declared; either may be used): **(a) at READY** — immediately after the V2-exit frame's TAIL commits V3 and emits `VisionReadyEvent{READY}` (§7.3); **(b) at end of train** — after the operational run's last train-split frame (§9.2), in whatever phase it reached. Both captures have this shape; the operational model is never written by the pass.

**Pass initialization (normative).** The view starts from the snapshot **copies**: codebook/encoder/predictor/`τ`/`b`/`c_t` frozen at snapshot values; ephemeral caches `h_prev`/`z_prev`, `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` := snapshot copies (**non-empty passes carry the copies** — never empty-initialized; absent in snapshot ⟹ absent in pass); `reset_unacked := false` in the view (a pass has no host handshake). Pass-local fresh state: `frame_id`/`next_frame_id` := 0 (the snapshot's operational `next_frame_id` is provenance only, never used); phase counters, `v1_admitted`, `scored_in_V2`, ring fill counts := 0 (snapshot counters are not carried into pass decisions and are restored untouched); reported phase := V3 for `abstain_reason` regardless of snapshot phase (eligible ⟹ `reason = None`, §8.1 truth table — including when copied `overlay_flags` would make operational status `DEGRADED`; withholding is by status, never encoded in the reason); `λ` fixed at its snapshot value.

**Per-frame algorithm (normative).** Both modes replay the **identical frames with identical timestamps** in stream order (strided batches of 64 change grouping only, never order; sequential within and across batches), differing only in the admission switch (item 3). Non-time-ordered replay input is undefined behavior.

1. Run the §4.8 pseudocode on the view with snapshot hyper-parameters and the full §5.3 freeze (reported Φ = V3): VP-1 validation, forward, assignment, Montrer/residual reads exactly as operationally; statistic updates (steps 4, 7) suppressed as in V3; no spawning (step 5b is V0-only); no phase transitions (TAIL performs pass-local overlay bookkeeping only; the pass emits token events only — no `VisionReadyEvent`/`VisionResetEvent`).
2. **Ephemeral machine runs (never cancelled):** step-10 cache update (`h_prev ← h_t`, `z_prev ← z_t`, eligible frames only) and step-8 `c_t`/`φ_t` computation execute pass-locally from the snapshot copies, exactly as operationally. Suppressed (V3 freeze): step-9 learning (codebook/encoder/predictor updates), dual-ascent `τ` update, bucket refill/consume. Counters/rings (step 11) update pass-locally; `scored` (step-6 predicate, Φ = V2) is false throughout (reported V3). `admitted_to_learning = false` in every pass event (§8.1).
3. **Admission switch:** (a) *bucket mode* — pass-local admission ⟺ `φ_t ≥ τ_snap ∧ b_snap ≥ 1`, with `τ`/`b` read-only (no refill, no consume); (b) *bypass mode* — admission unconditional on eligible frames (`g_t = 1`, as in operational bypass; `φ_t` still computed and emitted). The pass-local decision is recorded as `FrameOutcome.admitted`; it never mutates the model.
4. STARVE bookkeeping (§4.8 steps 2/5, §7.3) runs pass-locally from the snapshot copies of `τ_last_valid`/`τ_last_eligible`; `τ_prev_arrived` for frame *k* is frame *k−1*'s replayed `τ_t` (snapshot copy before the first). Gap/monotonicity comparisons always use replayed-stream timestamps, never operational ones.
5. `FrameOutcome::from_snapshot` is defined as this algorithm: fresh pass-local `FrameOutcome` store + fresh counters (above), snapshot-frozen parameters, per-frame records (`valid`, `token_id`, `abstain_reason`, `admitted`, `eligible`, `D_e`, `code_distance`, `surprisal`, `score`, `ρ̂`, `g_t`, timestamp). Observation rings start empty unless §9.3 states otherwise. Restore-and-verify after each batch and at pass end (checksum, §6/WP-13).

**Use:** capture (a) + replay of the post-`READY` operational sequence reproduces its `token_id` stream exactly (HQ-7, §9.5; Proposition 2 made executable — the cache copies are the reason). Capture (b) is the held-out scoring snapshot for HQ-1…HQ-6. Training uses train-split frames only; held-out frames are presented **only** via this mode.

---

## 9. Verification Plan and Statistical Rigor

### 9.1 Proof-vs-empirical matrix

| Claim | Status | Evidence |
|---|---|---|
| Lemma 1 affine invariance | **Proven** | §4.2 proof |
| Lemma 2(i)(ii) bounded/well-defined output | **Proven** | §4.3 proof |
| Lemma 2(iii-a) static decay **under (StaticUpdatingStats): constant `W`, identical valid frames, statistics updated every frame** | **Proven (conditional)** | §4.3 proof; executed by StaticDecay control (§9.3); explicitly **not** asserted under frozen V2/V3 stats |
| Lemma 2(iii-b) static-scene eventual constancy under V1 learning | **Empirical hypothesis** | StaticLearning control (§9.3) |
| Lemma 2′ `W` boundedness by projection | **Proven** | §4.3 (projection; `W_0` init in ball) |
| Lemma 4 bounded canonical features (domain `[0,1]` enforced by VP-1 range validation) | **Proven** | §4.3 proof + §4.7 precedence |
| Corollary: all quantities finite | **Proven** | §4.3 (composed bounds) |
| `‖p_t‖_∞ ≤ 1` invariant | **Proven** | clip; `p_0=0` |
| West-recursion `σ²_t ≥ 0` | **Proven** | §4.3 (nonnegative increment, induction) |
| Proposition 1 codebook norms | **Proven** | §4.4 convex combination (+ consistent recycle reset) |
| Proposition 2 post-`READY` identity invariance | **Proven** | §5.3 (freeze incl. V2-onward stats ⇒ fixed assignment function) |
| Lemma 3 positivity/finite surprisal (`λ∈(0,1)`; `λ=1` per-step) | **Proven** | §4.5 contraction |
| Markov `|tracked_i| ≤ k_max` invariant; normalization identity | **Proven** | §4.5 induction + algebra |
| Theorem 1 token-bucket bound (bucket-governed regime V2/V3; per eligible frame) | **Proven** | §4.8 proof |
| Bypass-regime work bound `A = E_T ≤ T` | **Proven** | §4.8 |
| `φ_t ∈ [0,1]` (both gate modes; `φ_t` computed in bypass) | **Proven** | §4.8 lemma |
| Theorem 2 no quadratic bottleneck | **Proven** | §6 operation inspection |
| Phase termination (eligible/valid caps; V0 `K=0` hold semantics) | **Proven** (finite caps; hold progress conditional on eligible frames existing) | §7.2 |
| Tokenizer usefulness (HQ-3/4/5) | **Empirical** | held-out/control tests §9.3 |
| Dual-ascent τ tracking ρ* (eligible timebase; `ρ̂` window §7.2.1) | **Empirical hypothesis** | §4.8 band check + WP-12 test |
| W/p/VQ convergence to useful representation; seeding reaches `V` codes in cap | **Empirical hypothesis** | monitors §4.3; fixture acceptance §7.1/§9.2 |
| Reduced-vocabulary `READY` adequacy when V0 cap binds | **Empirical hypothesis** | `CAP_V0` path exercised in WP-12 tests |

### 9.2 Room fixture, labels `Y_t`, splits, and transforms (exact deterministic specification)

**Scene generator (deterministic per seed; implemented by WP-14, scored by WP-12).** Canvas `64×64`, frames emitted as RGB bytes (`u8` per channel; the harness converts to `f32` as `byte/255`). Background: rows above the boundary are wall `(128,128,128)`, rows at/below are floor `(80,80,80)`; boundary row `b_row = 42 + j`, `j = ⌊u·5⌋ − 2 ∈ {−2,…,2}` from the **first** scene-stream draw (`stream_seed(fixture_seed, 16, 0)`, §4.3). Objects drawn in fixed order A, B, C (later draws overwrite), pixel-center coverage, no antialiasing:

| Object | Shape (pixel-center rule) | Colour (bytes) | Motion |
|---|---|---|---|
| A (target) | disk radius 5: `(px+0.5−cx)² + (py+0.5−cy)² ≤ 25` | (200, 40, 40) | Lissajous: `cx = 32 + 22·sin(2π t/311)`, `cy = 32 + 18·sin(2π t/197 + φ)`, `t` = frame index from 0; `φ = 2π·u` = second scene-stream draw |
| B | square: `|px+0.5−cx| ≤ 4.5 ∧ |py+0.5−cy| ≤ 4.5` | (40, 80, 200) | constant velocity + bbox reflection (below) |
| C | bar: `|px+0.5−cx| ≤ 2.5 ∧ |py+0.5−cy| ≤ 7` | (40, 180, 80) | constant velocity + bbox reflection (below) |

B/C initial state (scene-stream draws 3…, in order B then C): `cx = 10 + 44u`, `cy = 10 + 44u`, `vx = −1.5 + 3u`, `vy = −1.5 + 3u`, with rejection: while `|vx| < 0.3` redraw `vx` (each redraw consumes a draw); likewise `vy`. Reflection per component (independent; corners handled componentwise): half-extents B `(4.5, 4.5)`, C `(2.5, 7)`; `lo = h`, `hi = 64 − h`; `c += v`; if `c < lo` then `c = 2·lo − c`, `v = −v`; if `c > hi` then `c = 2·hi − c`, `v = −v` (single reflection suffices: `|v| ≤ 1.5` ≪ range). Per-frame object displacement ≤ 2 px by construction (A: max derivative `2π·22/311 ≈ 0.44` px/frame horizontally).

**Probe labels.** `Y_t ∈ {0,1,2,3}` = quadrant of object A's centre `(cx, cy)` at time `t`: `x < 32` = left else right; `y < 32` = top else bottom; `Y = 0` top-left, `1` top-right, `2` bottom-left, `3` bottom-right (boundary `=32` counts as right/bottom). `Y_t` is produced by the generator from ground-truth object state on a **separate channel**: the fixture API returns `(VisionFrame, Y_t)` only to the harness (WP-12); the pipeline API accepts frames only (§8.4 eval mode included) — there is no `Y_t` parameter anywhere in the algorithm path. Isolation is *tested*: the **label-permutation invariance test** (WP-12) replays a stream with the `Y_t` channel permuted and requires a bit-identical `VisionTokenEvent` stream.

**Splits (single protocol for HQ-1…HQ-7).** Per seed: `N_stream = 18000` frames; train `t ∈ [0,12600)`, held-out `t ∈ [12600,18000)` (5400 frames); 5 fixed seeds `{1,2,3,4,5}`. Training (V0–V3) runs **only** on train-split frames; held-out metrics run **only** via read-only evaluation mode (§8.4). **Acceptance (asserted by WP-12 on produced streams, per split):** operational eligible fraction ≥ 60% in **each** split separately (train ≥ 7560 eligible — above the 6600 worst case to `READY`; held-out ≥ 3240, and ≥ 2000 eligible in the §8.4 eval pass for HQ-3/4/5/7 denominators); label balance: each `Y` class proportion ∈ `[0.20,0.30]` over the full stream and ∈ `[0.15,0.35]` per split (WP-14 fixture test). Statistical pass rules: HQ-1/HQ-2 by per-seed Wilson bounds (§2 table); HQ-3/4/5 majority ≥ 4/5 seeds.

**Timing.** Timing stream `stream_seed(fixture_seed, 18, 0)`: `period_t = round(50_000_000 · (1 + 0.1·(2u_t − 1)))` ns (one draw per frame index, shared across arms); `τ_0 = 0`, `τ_t = τ_{t−1} + period_t`. Nominal 20 Hz ±10%.

**Arms and transforms (exact).** Transform stream per arm: `stream_seed(fixture_seed, 17, arm_id)`, arm ids: base=0 (no per-frame draws), jitter=1, nuisance=2, burst=3. Scene stream (domain 16) is shared: identical scene init across arms.
- *Jitter (HQ-1 arm):* per frame draw `Δx = ⌊u·3⌋−1`, `Δy = ⌊u·3⌋−1` (in that order); translate base bytes by `(Δx,Δy)` with zero fill. (Generator motion ≤2 px/frame is already in the base frames.)
- *Nuisance (HQ-2 arm):* per frame draws `g = 0.75 + 0.5u`, `b = −0.1 + 0.2u` (per frame, all channels), then per-pixel-channel Gaussian noise `σ=0.03` via Box–Muller over the flattened (pixel, channel) sequence in row-major/channel order (pairs from consecutive uniforms: `z0 = sqrt(−2·ln(1−u1))·cos(2πu2)`, `z1 = sqrt(−2·ln(1−u1))·sin(2πu2)`; an odd tail value generates a pair and discards the second). Pipeline: `x' = clamp(byte/255 · g + b, 0, 1)`, add `σ·z`, clamp `[0,1]`, emit byte `⌊x·255 + 0.5⌋`.
- *Burst (control (g) only; §9.3(g)):* applied to the 3000-frame **control segment** at segment-relative positions `p ∈ [1000,1200)`: `σ=0.5` Box–Muller noise added to `byte/255` (Gaussian draws consumed from the arm-3 transform stream `stream_seed(fixture_seed, 17, 3)` in segment order, only on burst positions), clamped and re-quantized as above; other segment positions are base bytes.
- *Static arms:* §9.3 (no transform draws).
**Determinism scope:** scene init, jitter, timing, and labels use only exact integer/`f64` arithmetic; object A's path and Box–Muller noise use `sin/cos/ln` — byte-identical per seed for a fixed binary/platform (CI `ubuntu-latest`); recorded hashes are per-platform test vectors (last-ulp libm differences across platforms may flip boundary pixels; WP-14's determinism test is within-platform).

**HQ-1/HQ-2 pairing and CIs (exact).** *HQ-1 (jitter arm):* over the held-out jitter-arm sequence, consider consecutive structurally-valid frame pairs (an invalid frame breaks the pairing; first frame has no pair); agreement indicator `1[z_t = z_{t−1}]` with `ABSTAIN` as a token value; denominator = number of such pairs (≈5399). *HQ-2 (nuisance arm):* pair each held-out nuisance frame with the untransformed baseline frame at the same `t` (both evaluated in §8.4 eval mode from the same `READY` snapshot); flip indicator `1[token_nuisance ≠ token_baseline]`; denominator = pairs where the baseline frame is structurally valid (transforms preserve validity). *CI:* Wilson score interval with `z = 1.959964`: `p̂ = x/n`, `denom = 1 + z²/n`, `centre = (p̂ + z²/(2n))/denom`, `half = z·sqrt(p̂(1−p̂)/n + z²/(4n²))/denom`, interval `[centre−half, centre+half] ∩ [0,1]`. HQ-1 passes per seed iff lower bound ≥ 0.90; HQ-2 iff upper bound ≤ 0.15 (§2).

### 9.3 Held-out and control protocol (anti-fake-success, `Curriculum.md` §0)

- **Controls** (generated from the §9.2 fixture by WP-14, scored by WP-12; operational controls (a),(b),(g) run on train-split frames unless stated):
  (a) **StaticDecay (Lemma 2(iii-a) configuration, exactly):** fresh pipeline in the test configuration `StaticDecay`: `W = W_0` and `p = 0` held fixed (encoder/predictor updates disabled), codebook capped at the single first-seeded code (spawning disabled after slot 0; assignment active), Markov/gate learning disabled (bypass test mode, `g_t` recorded but no updates), **statistics updated on every valid frame** (test-mode override of the V2/V3 freeze — this configuration is *not* an operational phase). Input: one fixed valid frame (fixture seed's `t=0` base frame) repeated 30000 times, `Δτ = 50 ms`. Assertions: token is the seeded code for an initial segment, then `ABSTAIN` from some crossing frame ≤ 30000 onward, with no eligible frame after crossing (the executable form of Lemma 2(iii-a); if statistics were frozen the arm would *not* decay and the test would fail).
  (b) **StaticLearning (Lemma 2(iii-b) hypothesis):** fresh pipeline in normal operational mode presented with the same repeated frame for 30000 frames. Empirical assertion: zero token changes over the final 5000 frames (trajectory becomes constant — either stable `ABSTAIN` or a single repeated code). Labelled hypothesis, not a proof obligation.
  (c) **Token-order shuffle:** §7.2.1 estimator; `ΔS_shuf ≤ 0.05·ln V` required for HQ-5 validity (reported every seed).
  (d) **(Z,Y) pairing shuffle (HQ-3 null):** 200 permutations of the held-out `Y` sequence (Fisher–Yates per §7.2.1; **one** `domain=2` stream seeded `stream_seed(seed, 2, reset_count)`, shuffles consumed sequentially); null threshold = 190th smallest of the 200 null Î values (95th percentile order statistic).
  (e) **Nuisance arm:** HQ-2 (§9.2).
  (f) **Jitter arm:** HQ-1 (§9.2). (The static arms (a),(b) are *controls*, not HQ-1's scene.)
  (g) **Noise-burst arm (Theorem 1 regime; train-only control segment):** the operational model is driven to `READY` on the train split and the capture-(b) snapshot taken (§8.4); the control then continues **operationally** in V3 (Markov learning active — control-only mutation after snapshotting) on a **3000-frame train-only segment**: the last 3000 train frames (fixture `t ∈ [9600, 12600)`) re-presented with **segment-local monotonic timestamps** `τ_p = p·50 ms` (`p` = segment position) — no fixture timestamp is ever replayed backward into the live model and no held-out frame is presented operationally. Burst transform (§9.2) applies at segment positions `[1000,1200)`. Let `E_seg`/`A_seg` be eligible/admitted counts over the whole segment, `E_burst`/`A_burst` over positions `[1000,1200)`, `E_pre` over `[0,1000)`. **Assertions (Theorem 1, V3 bucket regime):** `A_seg ≤ B_cap + ρ*·E_seg` and `A_burst ≤ B_cap + ρ*·(E_pre + E_burst)`; burst-window admission rate `A_burst/max(E_burst,1)` reported. (In V0/V1 bypass the same stream admits every eligible frame by design; the control is defined post-`READY` only.)
- **MI estimator (HQ-3, exact):** over held-out pairs `(Z_t, Y_t)` with `Z_t` eligible (eval-mode tokens, §8.4), counts `n_{zy}`, `n = Σ n_{zy}`, `p̂_{zy} = n_{zy}/n`, marginals `p̂_z, p̂_y`. James–Stein-type shrinkage toward independence with moment intensity `λ̂ = min(1, [Σ_{zy} p̂_{zy}(1−p̂_{zy})/n] / Σ_{zy} (p̂_{zy} − p̂_z p̂_y)²)` (if the denominator is 0, `λ̂ = 1`); shrunk joint `p̃_{zy} = (1−λ̂)·p̂_{zy} + λ̂·p̂_z·p̂_y`; marginals `q_z, q_y` from `p̃`. `Î = Σ_{zy} p̃_{zy} · ln(p̃_{zy}/(q_z q_y))` (natural log; terms with `p̃_{zy}=0` contribute 0); `Ĥ(Y_t) = −Σ_y q_y ln q_y`. **Decision rule:** `Î ≥ 0.60·Ĥ(Y_t)` and `Î` above the control-(d) null threshold, on ≥ 4/5 seeds.
- **HQ-4 estimators:** `U` per §7.2.1 at `READY` (operational run); entropy = plug-in `Ĥ(Z) = −Σ_k (n_k/n) ln(n_k/n)` over held-out eligible eval tokens (`n_k` = eval-pass assignment counts), normalized by `ln K_seeded` (undefined/failing if `K_seeded < 2`); both conditions on ≥ 4/5 seeds.

### 9.4 HQ-6 measurement method

- **Primary (enforced):** deterministic **operation-count** budget per frame = sum of the per-component operation counts of §6 (≈ `8·10^4` for v0 sizes); target `≤ 2.5·10^5` FLOP-equivalents. Hardware-independent, CI-enforced by a counting harness over a fixed 2000-frame fixture segment.
- **Secondary (reported, not gated):** wall-clock p99 over `≥ 2000` frames after a 50-frame warm-up on the CI runner class (`ubuntu-latest`), covering VP-1…VP-9 excluding I/O.
- **Memory:** incremental **resident data-structure footprint** = sum of the §6 space column (946,598 B ≈ 0.95 MB for v0; budget `≤ 4 MB`), measured as the sum of allocated component buffers; whole-process RSS (Rust runtime baseline) is explicitly excluded from the budget and not gated.

### 9.5 HQ-7 semantic-identity test

**Frozen set F** (bitwise invariant after `READY` within a version): `W`, `p`, `(μ_W,σ²_W)`, `(μ_r,σ²_r)`, ∀k (`c_k, m_k, n_k, usage_k, state_k`, generations unchanged unless reset), residual cache, `τ`. **Ephemeral set** (expected to evolve, replay-checked): `h_prev`, `z_prev`, Markov `(w,ρ,N_i,W_i)`, bucket `b`, persistence `c_t`, counters/rings.

Over a normal post-`READY` operational trajectory (the remainder of the train split after `READY`, V3 with Markov learning active), assert all of:
1. **Frozen-set drift = 0:** at sampled checkpoints (every 500 eligible frames and at trajectory end), every field of F is bitwise equal to its `READY` snapshot (`max` drift metric = 0 exactly — enforced, not sampled statistically). Slot states equal ⇒ spawn/recycle/dormancy code paths never exercised post-`READY` (additionally asserted via unchanged `codes_seeded` and slot-state equality).
2. **Eval-pass replay equality:** a §8.4 evaluation pass over the same post-`READY` frame sequence (ephemeral caches initialized from the snapshot copies) reproduces the operational `token_id` stream exactly (Proposition 2 made executable), and the trained-state snapshot hash is identical before/after the eval pass.
3. **Resume identity:** checkpoint/resume mid-trajectory (including saturated/dormant/retired slot mixes and unacked-reset state where applicable) reproduces the exact pre-save continuation (tokens + full state hash, §7.3 schema).
4. **Saturation:** novel patterns (burst-arm frames) presented post-`READY` map to `Active` POIDs only; no new POID appears; F unchanged.
5. **Reset-boundary sensitivity (deterministic):** after `VISION_RESET`, assert `version` incremented, all slots `Unseeded`, and `W` bitwise equal to the computed `W_0` for `(seed, reset_count=1)` (WP-12 vector check) and bitwise **unequal** to the pre-reset `W` for the canonical fixture seeds 1–5 (computed constants in the test) — proving the test detects identity change across a reset boundary.

All deterministic per seed.

---

## 10. Upgrade Path and Non-Claims

**Explicit non-claims for v0:** no object labels, no view/translation invariance, no motion or depth reasoning, no object-centric/slot representations. The v0 layer is a low-level visual tokenizer. A further accepted limitation (R-10): the post-`READY` representation is frozen, so slow environmental drift cannot be tracked within a version; adaptation requires an explicit `VISION_RESET` and re-run of V0–V2.

**Trigger-gated upgrade (Vision v1+):** if HQ-3 fails on a majority of seeds (`I(Z_t;Y_t) < 0.60·H(Y_t)`) after V2, or behavioural probes show missing spatial discrimination, upgrade the encoder (VP-4) to a **linear-time local/hierarchical predictive-coding** or **streaming local-convolution** architecture (both `O(P)` per frame, no attention). The token interface (`VisionTokenEvent`, `N_O`, lifecycle) is unchanged, so the upgrade is localized to VP-4 and does not alter downstream contracts.

---

## 11. References

1. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: A synthesis. *Journal of Mathematical Psychology*, 99, 102447.
2. Van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30.
3. Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
4. West, D. H. D. (1979). Updating mean and variance estimates: An improved method. *Communications of the ACM*, 22(9), 532–535.
5. Carandini, M., & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience*, 13(1), 51–62.
6. `active_inference/src/model/types.rs`, `active_inference/src/model/factored.rs` — `Observation`/`FactoredSpace` APIs (`nexuss0781/Soul`, `2ab2b2a`).
7. `ROADMAP.md`, `Curriculum.md`, `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md` — scope, honesty contract, runtime boundaries.
8. `src/unified/tool-catalog.json` — frozen 13-tool surface (unchanged).
motion or depth reasoning, no object-centric/slot representations. The v0 layer is a low-level visual tokenizer. A further accepted limitation (R-10): the post-`READY` representation is frozen, so slow environmental drift cannot be tracked within a version; adaptation requires an explicit `VISION_RESET` and re-run of V0–V2.

**Trigger-gated upgrade (Vision v1+):** if HQ-3 fails on a majority of seeds (`I(Z_t;Y_t) < 0.60·H(Y_t)`) after V2, or behavioural probes show missing spatial discrimination, upgrade the encoder (VP-4) to a **linear-time local/hierarchical predictive-coding** or **streaming local-convolution** architecture (both `O(P)` per frame, no attention). The token interface (`VisionTokenEvent`, `N_O`, lifecycle) is unchanged, so the upgrade is localized to VP-4 and does not alter downstream contracts.

---

## 11. References

1. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: A synthesis. *Journal of Mathematical Psychology*, 99, 102447.
2. Van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30.
3. Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
4. West, D. H. D. (1979). Updating mean and variance estimates: An improved method. *Communications of the ACM*, 22(9), 532–535.
5. Carandini, M., & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience*, 13(1), 51–62.
6. `active_inference/src/model/types.rs`, `active_inference/src/model/factored.rs` — `Observation`/`FactoredSpace` APIs (`nexuss0781/Soul`, `2ab2b2a`).
7. `ROADMAP.md`, `Curriculum.md`, `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md` — scope, honesty contract, runtime boundaries.
8. `src/unified/tool-catalog.json` — frozen 13-tool surface (unchanged).
