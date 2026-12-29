# Vision v0 Foundation: A Bounded, Streamed Low-Level Visual-Token Learning Layer for the Soul Active-Inference Child

**Document:** `PERCEPTION/VISION/SPEC/PAPER.md`
**Status:** Formal design specification (source of truth; docs-only, no implementation)
**Subordinate plan:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`
**Repository base:** `nexuss0781/Soul` (`main` @ `2ab2b2a`)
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
3. **Self-supervised only.** No hand-coded object labels, no if-else perception rules, no teacher world truth. Probe labels `Y_t` used only for evaluation (held out from the algorithm; §9.2).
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

"Quality" is defined as falsifiable acceptance properties. These are **v0 floor gates for a visual tokenizer**, not claims of human-level perception.

| ID | Criterion | Operational metric | v0 target | Classification |
|---|---|---|---|---|
| **HQ-1** | Temporal token stability | Frame-to-frame agreement `Pr[z_t = z_{t−1}]` on structurally valid frames of a static-or-mild-jitter scene (§9.2); `ABSTAIN` counts as a token value, so a scene that decays to stable `ABSTAIN` is stable | lower 95% CI bound ≥ 0.90 | Empirical test |
| **HQ-2** | Nuisance invariance | Token flip rate under brightness `g∈[0.75,1.25]`, contrast offset `b∈[-0.1,0.1]`, Gaussian noise `σ=0.03` (§9.2) | upper 95% CI bound ≤ 0.15 | Empirical test |
| **HQ-3** | Behaviourally-relevant sensitivity | Held-out mutual information `I(Z_t; Y_t)` vs. random/shuffled control, where `Y_t` are probe-only labels never seen by the encoder (§9.2–§9.3) | shrunk `I(Z_t;Y_t) ≥ 0.60·H(Y_t)` and above the pairing-shuffle null | Empirical test |
| **HQ-4** | Codebook efficiency & diversity | Active utilization `U = |{k: state_k = Active ∧ usage_k ≥ 1}| / V` at `READY`; normalized entropy `H(Z_t)/ln V` on held-out eligible tokens | `U ≥ 0.75`, `H/ln V ≥ 0.60` | Empirical test |
| **HQ-5** | Predictive sample efficiency | Held-out 1-step token surprisal reduction `ΔS = S_uniform − S_learned` after the V0–V2 sequence (≤ 6600 eligible training frames, §7.2) | `ΔS ≥ 0.35·ln V` | Empirical test |
| **HQ-6** | Bounded streaming cost | Per-frame **operation count** (hardware-independent) and incremental **data-structure footprint** over VP-1…VP-9 (§6, §9.4) | op-count `≤ 2.5·10^5`/frame; footprint `≤ 4 MB` | Proven bound + budget |
| **HQ-7** | Token semantic identity across lifecycle | Post-`READY` prototype/encoder drift (§5.3, §9.5): exact-zero drift metric, replay equality, bit-identical resume, saturation mapping | drift = 0 exactly; replay/resume exact | Empirical test (of a proven freeze) |

Any property not mathematically proven is explicitly **Empirical test** (or **Engineering hypothesis** where a convergence/learning claim is involved). No property is presented as proven unless accompanied by a complete proof in §4–§6.

---

## 3. System Architecture

### 3.1 Component decomposition (VP-1 … VP-9)

```text
Raw RGB Stream (x_t ∈ [0,1]^{H×W_px×C}, τ_t ns)
  │
[VP-1] Stream Ingest & Quality Gate
  │  Validate dims, finiteness, monotonic τ_t, gap Δt_t; emit AbstainReason on failure
  ▼
[VP-2] Bounded Temporal Ring Buffer  (raw [0,1] f32 frames + timestamps, capacity B_ring)
  │  Stores-and-forwards each frame; retains recent raw frames for replay/calibration
  │  (the predictive path uses the cached h_prev, see §4.3 — never ring replay)
  ▼
[VP-3] Divisive Contrast Normalization (DCN)  — global per-channel standardization
  │  x̃_t = (x_t − μ_c) / sqrt(σ²_c + ε0)   (output in R, unbounded)
  ▼
[VP-4] Online Predictive Linear Encoder  — h_t = L2( (W u_t − μ_W)/sqrt(σ²_W+ε0) )
  │  u_t: per-patch mean+var summary (M-dim); W ∈ R^{D×M}; diagonal predictor p
  ▼
[VP-5] EMA Vector Quantizer & Codebook Manager  — z_t ∈ {0,…,V−1} (Active codes only)
  │  Nearest prototype + distance-margin hysteresis; seeding/recycle pre-READY only;
  │  codebook frozen at READY (§5)
  ▼
[VP-6] Bounded-Degree Dirichlet Markov Predictor  — P̂(z_t | z_prev) over V tokens
  │  (ABSTAIN is not a Markov state — §4.5) Bounded-degree tracked weights +
  │  explicit residual mass + uniform escape α0
  ▼
[VP-7] Surprisal, Residual & Epistemic-Gain Estimator
  │  s_t, standardized residual u_t^res, uncertainty I_t
  ▼
[VP-8] Learning Input Gate (LIG)
  │  Score φ_t (surprisal, residual, epistemic, persistence), token bucket, dual-ascent τ_t
  ▼
[VP-9] Output Adapter & FactoredSpace Bridge
  │  Emits VisionTokenEvent → active_inference Observation o_t ∈ {0..V}; ABSTAIN = V
```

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

Frame geometry uses `W_px` for pixel width; the encoder weight is `W ∈ R^{D×M}`. The two never share a symbol. `MB` throughout means 10^6 bytes.

| Symbol | Meaning | Value (v0) | Units / domain |
|---|---|---|---|
| `t` | Stream frame index | `0…T−1` | integer |
| `τ_t` | Frame timestamp | non-decreasing | ns |
| `H=64, W_px=64, C=3` | Frame height, width, channels | — | px |
| `P = H·W_px` | Pixel count | 4096 | — |
| `p_patch = 8` | Patch side (non-overlapping) | — | px |
| `G = (H/p)·(W_px/p)` | Patch count | 64 | — |
| `6` | Per-patch summary dim (3 means + 3 variances) | — | — |
| `M = 6·G` | Summary descriptor dim | 384 | — |
| `D` | Representation dim | 32 | — |
| `V` | Codebook slot count (internal) | 64 | — |
| `N_O = V+1` | Public observation cardinality (incl. `ABSTAIN=V`) | 65 | — |
| `W ∈ R^{D×M}` | Encoder weight | learned, init `W_0` (§4.3) | ‖W‖_F ≤ W_max |
| `p ∈ R^D` | Diagonal temporal predictor | learned, `p_0 = 0` | `[-1,1]^D` |
| `s_W0 = W_max / (2·sqrt(D·M)) ≈ 0.0451` | `W_0` entry scale (Gaussian) | derived | > 0 |
| `ε0 = 1e-4` | Numerical stabilizer (all divisions floored) | — | — |
| `β_w = 0.999` | EMA-Welford decay (encoder + residual stats) | — | ∈ (0,1) |
| `λ_w = 1e-4` | Weight-decay coefficient | — | ≥ 0 |
| `norm_floor = 1e-3` | L2-norm floor below which frame is `BelowNormFloor` | — | > ε0 |
| `W_max = 10` | Encoder F-norm projection radius | — | > 0 |
| `η_p = 0.01` | Predictor learning rate (V1 only) | — | per admitted update |
| `η_W = 0.005` | Encoder learning rate (V1 only) | — | per admitted update |
| `γ = 0.99` | EMA codebook decay | — | ∈ (0,1) |
| `n_dead = 1e-3` | Dormancy EMA-mass threshold (pre-READY only) | — | ∈ (0, 1−γ) |
| `N_warm = 100` | Admitted-frame warm-up before dead-code recycling is eligible | — | integer ≥ 1 |
| `δ_h = 0.05` | VQ distance-margin hysteresis | — | ≥ 0 |
| `k_max = 8` | Markov tracked-transition degree (invariant `k_max < V`) | — | integer ≥ 0 |
| `α0 = 0.1` | Dirichlet pseudo-count (escape mass) | — | > 0 |
| `λ = 0.999` | Markov forgetting factor, **strictly `∈ (0,1)`** | — | — |
| `s_floor = ln V ≈ 4.16` | Uniform-surprisal sentinel (no eligible context) | — | nats |
| `s_max = ln(1/(α0(1−λ)) + V) ≈ 9.22` | Surprisal upper bound (constant for `λ<1`) | — | nats |
| `B_ring = 16` | Ring-buffer capacity (raw f32 frames + metadata) | — | frames |
| `B_cap = 200` | LIG token-bucket capacity | — | tokens |
| `ρ* = 0.25` | LIG target admission rate **per eligible frame** (§4.8) | — | ∈ (0,1] |
| `η_τ = 0.01` | Dual-ascent threshold step (per eligible frame) | — | per update |
| `τ_min=0.05, τ_max=0.95` | Threshold clip bounds | — | 0 ≤ τ_min < τ_max ≤ 1 |
| `β_c = 0.95` | Persistence EMA decay (over eligible frames) | — | ∈ (0,1) |
| `κ = 0.5` | Consistency coefficient: `s_t ≤ κ·s_max` counts as low-surprise | §4.8 | ∈ (0,1] |
| `w_s=0.35, w_r=0.25, w_I=0.15, w_c=0.25` | LIG weights (`w_s+w_r+w_I+w_c = 1`, each ≥ 0) | — | — |
| `W_win = 2000` | Sliding window for admission-rate calibration | — | eligible frames |
| `Δt_max = 500 ms` | Max frame gap before context reset | — | ns |
| `N_stream = 18000` | Fixture stream length per seed (70/30 split) | — | frames |
| `d²_max = 4` | Max squared distance between unit vectors (seeding normalization) | derived | — |
| `guard_ns = 60 s` | Stream-time no-valid-frame guard before `DEGRADED` overlay | — | ns |

The **consistency rule**: `consistent_t ≡ (z_prev exists) ∧ ((z_t = z_prev) ∨ (s_t ≤ κ·s_max))`, where `z_prev` is the most recent *eligible* token (§4.8). `κ=0.5` gives threshold `κ·s_max ≈ 4.61` nats, just above the uniform surprisal `s_floor = ln 64 ≈ 4.16`: transitions at least as predictable as uniform count as low-surprise. `κ` is a declared default with domain `(0,1]`, validated by WP-01 — not a hidden constant.

**Canonical feature map.** After VP-3 DCN produces `x̃_t ∈ R^{H×W_px×C}` (standardized values; *not* confined to `[0,1]`):
- Partition into `G=64` non-overlapping `8×8` patches in row-major order. No overlap, no boundary padding (frame divisible by 8).
- Per patch `g`: channel means `μ_{g,c} = mean_{px∈g} x̃_{px,c}` and variances `σ²_{g,c} = var_{px∈g} x̃_{px,c}` for `c∈{0,1,2}`, both **population** statistics (divide by the 64 pixels of the patch; no Bessel correction anywhere in v0).
- Patch summary `s_g = [μ_{g,0}, μ_{g,1}, μ_{g,2}, σ²_{g,0}, σ²_{g,1}, σ²_{g,2}] ∈ R^6`.
- **`u_t = concat_{g=0..G−1} s_g ∈ R^{6G} = R^{384}`** — the single canonical descriptor. The encoder is `W ∈ R^{D×M} = R^{32×384}`. There is exactly one descriptor definition; no separate "global/quadrant" composition exists in v0.
- Flattening order: patch-major outer (row-major patches), channel-inner within `[mean₀,mean₁,mean₂,var₀,var₁,var₂]`. Storage: row-major `f64` throughout except ring-buffer frames (`f32`).

### 4.2 Divisive Contrast Normalization — VP-3 (DCN)

Per channel `c`, `μ_c = mean x_{t,·,c}`, `σ²_c = var x_{t,·,c}` (population variance over `P=H·W_px` pixels):

$$ \tilde{x}_{t,i,c} = \frac{x_{t,i,c} - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon_0}} $$

The output lives in `R` (values may be negative or exceed 1); well-definedness follows from the `ε0 > 0` floor in the denominator.

**Lemma 1 (Affine lighting invariance).** For any gain `a_c>0` and offset `b_c` applied uniformly to channel `c` (`x'_{i,c}=a_c x_{i,c}+b_c`), with `σ_c>0`, `lim_{ε0→0} x̃'_{i,c} = x̃_{i,c}` identically.

*Proof.* `μ' = a_c μ + b_c`, `σ'² = a_c² σ_c²`; substituting, `x̃' = a_c(x−μ)/sqrt(a_c²σ² + ε0) = (x−μ)/sqrt(σ² + ε0/a_c²) → (x−μ)/sqrt(σ²)` as `ε0→0`. ∎

### 4.3 Online Predictive Linear Encoder — VP-4

**Initialization (complete; nothing left to guess).**
- `W_0`: entries i.i.d. `N(0, s_W0²)`, `s_W0 = W_max/(2·sqrt(D·M))`, drawn from the pipeline's dedicated SplitMix64 stream seeded by `mix(config.seed, reset_count)` (`reset_count=0` at first boot; §5.4). Then `W_0 ← Π_{F,max}(W_0)`, so `‖W_0‖_F ≤ W_max` holds by construction (expected `‖W_0‖_F ≈ W_max/2`, concentration `±1.3%` for `D·M=12288` entries). Validation: `0 < ‖W_0‖_F ≤ W_max` asserted at init (WP-05); a zero draw has probability zero under this continuous distribution and the projection guarantees the bound deterministically regardless of draw.
- `p_0 = 0 ∈ [-1,1]^D` (satisfies the clip invariant from the first step).
- Encoder statistics: `μ_{W,0} = 0`, `σ²_{W,0} = 0`. Residual statistics: `μ_{r,0} = 0`, `σ²_{r,0} = 0` (§4.6).
- Codebook slots (§4.4, §5.2): every slot starts `Unseeded` with `c_k = 0`, `m_k = 0`, `n_k = 0`, `usage_k = 0`, `generation_k = 0`, no `z_prev`/`h_prev` cached.

**EMA-Welford statistics (exact equations).** Both the encoder standardization statistics and the residual statistics use the West exponentially-weighted Welford recursion. Given pre-update `(μ, σ²)` and observation `z ∈ R^D` (encoder) or `r ∈ R` (residual):

$$ \delta = z - \mu,\qquad \mu' = \mu + (1-\beta_w)\,\delta = \beta_w\mu + (1-\beta_w)z,\qquad \sigma^{2\prime} = \beta_w\sigma^2 + (1-\beta_w)\,\delta\,(z-\mu') = \beta_w\sigma^2 + \beta_w(1-\beta_w)\,\delta^{\odot 2} $$

(element-wise `⊙²` for the vector case). This is an exponentially weighted **population** variance estimator (no Bessel correction). Since `z−μ' = β_w δ`, the increment `(1−β_w)δ(z−μ') = β_w(1−β_w)δ² ≥ 0`; with `σ²_0 = 0 ≥ 0` and `β_w ∈ (0,1)`, induction gives `σ²_t ≥ 0` for all `t`. Ordering is pinned: the forward pass standardizes with the **pre-update** statistics `(μ_t, σ²_t)`; the update with `z_raw_t` happens afterwards (§4.3 step 5, consolidated order in §4.8).

**Forward pass — exact operation order per frame (encoder part):**

1. Raw projection with current weights: `z_raw_t = W_t u_t ∈ R^D`.
2. Standardize with the **current (pre-update)** Welford statistics: `ẑ_t = (z_raw_t − μ_{W,t}) / sqrt(σ²_{W,t} + ε0)` (element-wise).
3. L2 projection: `h_t = ẑ_t / max(‖ẑ_t‖_2, ε0)`.
4. If `‖ẑ_t‖_2 < norm_floor`: the frame is a `BelowNormFloor` abstention — structurally valid, `token = ABSTAIN`, excluded from eligibility and learning this step (§4.7). Otherwise `h_t` is unit-norm and VP-5 assigns `z_t`.
5. The Welford statistics are updated with `z_raw_t` on **every structurally valid frame in V0/V1** (an inference-path statistic, independent of gate admission); they are frozen in V2/V3 per the phase table (§7.2). They initialize at zero, so the first frame gives `ẑ = z_raw/sqrt(ε0)` — large but finite, with `h` the unit direction of `z_raw` (valid unless `z_raw ≈ 0`); V0 seeding therefore works from the first frame.
6. If the LIG admits frame `t` (`g_t = 1`) **and the phase table (§7.2) enables encoder updates** (V1 only): update `W` and `p` per the updates below, both computed from **pre-update snapshots** (`W_t`, `p_t`, statistics `(μ_{W,t}, σ²_{W,t})`, `h_t`, `h_prev`). Application order between the two updates is arithmetically irrelevant because neither reads the other's result; implementations must not read post-update `p` when forming `ŷ`.

**`h_prev` provenance (exact):** `h_prev` denotes the representation **cached** from the most recent eligible frame's forward pass (computed with then-current parameters). It is updated only on eligible frames (§4.8 step 11) and is never recomputed from ring-buffer contents — replaying a stored raw frame through the *updated* encoder would yield a different, inconsistent target. The ring buffer (VP-2) exists for bounded raw-frame replay/auxiliary calibration, not for the predictive path. `z_prev` (most recent eligible token) is cached alongside it; both are cleared together on context reset (§4.7) and `VISION_RESET` (§5.4).

**Objectives and updates — exact, with all detaching explicit.** The predictive residual is viewed from two sides, each side detaching the other (prevents oscillation; no hidden Jacobians):

- **Encoder sub-objective.** Map the detached target back to raw projection space:
  `ŷ_t = μ_{W,t} + sqrt(σ²_{W,t} + ε0) ⊙ sg(p_t ⊙ h_prev)`,
  where `sg(·)` is stop-gradient, `p_t` is the **pre-update** predictor, and the statistics are treated as constants. The encoder optimizes

  $$ \mathcal{L}^W_t = \tfrac12 \big\| z_{raw,t} - \hat{y}_t \big\|_2^2 + \tfrac{\lambda_w}{2}\|W_t\|_F^2, $$

  for which the gradient is **exact**: `∂L^W_t/∂W = e^raw_t u_t^T + λ_w W_t` with `e^raw_t = z_raw_t − ŷ_t`. The implemented update is exact projected gradient descent:

  $$ W_{t+1} = \Pi_{F,max}\!\big( (1-\eta_W\lambda_w) W_t - \eta_W\, e^{raw}_t\, u_t^\top \big),\quad \Pi_{F,max}(X) = X \cdot \min\!\big(1, W_{max}/\|X\|_F\big). $$

  *Equivalence note (corrected).* Write `s_d = sqrt(σ²_{W,t,d} + ε0)` and `e^W_t = ẑ_t − sg(p_t⊙h_prev)`, so `e^raw_{t,d} = s_d · e^W_{t,d}`. The gradient of the standardized-space objective `½‖ẑ_t − sg(p_t⊙h_prev)‖²` w.r.t. `W` is `(e^raw_t / s²) u_t^T` (row `d` scaled by `1/s_d²`). The implemented raw-space update therefore equals **preconditioned** gradient descent on the standardized objective with diagonal preconditioner `diag(s²)` — it is *not* the same update. The implemented arithmetic is exact gradient descent on `L^W_t` as written; no equivalence beyond this preconditioning statement is claimed.

- **Predictor sub-objective.** `L^p_t = ½‖p_t ⊙ h_prev − sg(h_t)‖²`; exact gradient `∂L^p_t/∂p = e_t ⊙ h_prev` with `e_t = p_t ⊙ h_prev − sg(h_t)`:

  $$ p_{t+1} = \mathrm{clip}\!\left(p_t - \eta_p\, e_t \odot h_{prev},\ [-1,1]^D\right). $$

**Lemma 2 (Bounded, well-defined output).**
(i) If `‖ẑ_t‖_2 ≥ norm_floor`, then `‖h_t‖_2 = 1` exactly (unit sphere) and `h_t` is well-defined. (ii) If `‖ẑ_t‖_2 < norm_floor` the frame is a `BelowNormFloor` abstention and excluded from eligibility. (iii-a) **Static-scene decay — proven under explicit assumption (StaticFrozen):** `W` constant, identical structurally valid frames `u_t = u*` for all `t`, statistics updated per step 5. Then `z_raw_t = z*` is constant, `μ_{W,t} → z*` geometrically (exact recursion `μ_{t} − z* = β_w(μ_{t−1} − z*)` from the West update), `σ²_{W,t} → 0` geometrically (homogeneous decay `β_w` plus forcing `O(β_w^{2t})`), hence `‖ẑ_t‖₂ ≤ ‖z* − μ_{W,t−1}‖₂/sqrt(ε0) → 0` and the stream crosses `norm_floor` in finitely many steps, reaching a stable `BelowNormFloor`/`ABSTAIN` state (intended — nothing left to learn). (iii-b) Under V1 learning (`W` updating on admitted frames) the decay is **not** asserted; it is an empirical hypothesis tested by the static control arm (§9.3, HQ-1).

*Proof.* (i) `norm_floor = 1e-3 > ε0 = 1e-4`, so for `‖ẑ‖ ≥ norm_floor` the denominator `max(‖ẑ‖, ε0) = ‖ẑ‖` and `‖h‖ = ‖ẑ‖/‖ẑ‖ = 1`. (ii) By the step-4 rule. (iii-a) `μ_t − z* = β_w μ_{t−1} + (1−β_w)z* − z* = β_w(μ_{t−1} − z*)`, so `|μ_t − z*| = β_w^t |μ_0 − z*|`. For the variance, `σ²_t = β_w σ²_{t−1} + β_w(1−β_w)(z*−μ_{t−1})²` with `(z*−μ_{t−1})² = β_w^{2(t−1)}(z*−μ_0)²`; unrolling gives `σ²_t = β_w^t σ²_0 + Σ_{j≤t} β_w^{t−j+1}(1−β_w)β_w^{2(j−1)}(z*−μ_0)² ≤ β_w^t σ²_0 + β_w^t (z*−μ_0)² → 0`. Finally `‖ẑ_t‖₂² = Σ_d (z*_d − μ_{t−1,d})²/(σ²_{t−1,d}+ε0) ≤ ‖z*−μ_{t−1}‖₂²/ε0 → 0`; a geometrically decaying nonnegative sequence crosses any positive floor in finite steps. ∎

Note: (iii-a) holds in phases where `W` is frozen and frames repeat (e.g. V0 seeding, V2, V3, or the controlled static arm with learning disabled). No claim of `Var(h_{t,d})=1` or of collapse-resistance is made anywhere; running standardization does not enforce unit marginal variance (that would require batch z-scoring).

**Lemma 2′ (`W` boundedness by projection — proven).** If `‖W_0‖_F ≤ W_max` and every update is followed by `Π_{F,max}`, then `‖W_t‖_F ≤ W_max` for all `t`.

*Proof.* `Π_{F,max}` maps its argument onto the closed ball `{‖W‖_F ≤ W_max}` (for `‖X‖_F ≤ W_max` it is the identity; otherwise it rescales to the boundary). After projection, every iterate lies in the ball; induction from `W_0` in the ball (guaranteed by the §4.3 initialization). ∎

**Lemma 4 (Bounded canonical features — proven).** For `x ∈ [0,1]^{H×W_px×C}` and DCN output `x̃`: `|x̃_{i,c}| ≤ 1/sqrt(ε0)` (since `|x−μ_c| ≤ 1` and `sqrt(σ²_c+ε0) ≥ sqrt(ε0)`). Hence per-patch means satisfy `|μ_{g,c}| ≤ 1/sqrt(ε0)`, per-patch variances satisfy `σ²_{g,c} ≤ 1/ε0` (values confined to an interval of length `2/sqrt(ε0)`), every entry of `u_t` is bounded by `1/ε0`, and

$$ \|u_t\|_2 \le \tfrac{\sqrt{M}}{\varepsilon_0} \;(\text{v0: } \approx 1.96\cdot 10^5). \qquad\blacksquare $$

**Corollary (All pipeline quantities finite — proven).** Assume every frame passes VP-1 (finite pixels in `[0,1]`). Then for all `t`: (i) `‖u_t‖_2 ≤ sqrt(M)/ε0` (Lemma 4); (ii) `|z_{raw,d}| ≤ W_max·sqrt(M)/ε0` (operator norm of `W` under Lemma 2′); (iii) `|μ_{W,d}| ≤ W_max·sqrt(M)/ε0` (EMA of bounded values: `μ` is a convex combination of `μ_0=0` and past `z_raw` values, inductively bounded); (iv) `σ²_{W,d} ≤ (2·W_max·sqrt(M)/ε0)²` (the West recursion keeps `σ²` a decayed average of squared deviations `≤ (range)²`); (v) `‖e^raw_t‖_2 ≤ 4·W_max·sqrt(M)/ε0 + sqrt(ε0)` (from `‖z_raw‖ ≤ W_max‖u‖`, `‖μ_W‖ ≤ W_max‖u‖`, `sqrt(max σ²_{W,d}² + ε0) ≤ 2·W_max·sqrt(M)/ε0 + sqrt(ε0)`, `‖p⊙h_prev‖ ≤ 1` by the `[-1,1]` clip and `‖h_prev‖=1`); (vi) `‖h_t‖_2 ∈ {1} ∪ [0, norm_floor)` (Lemma 2); (vii) `‖c_k‖_2 ≤ 1` (Proposition 1); (viii) `s_t ∈ [0, s_max] ∪ {s_floor}` (Lemma 3). Every division in the pipeline has an `ε0 > 0` floor, so no NaN/Inf can be produced from valid input and all emitted event fields are finite.

**Invariant (proven).** `‖p_t‖_∞ ≤ 1` for all `t` (the clip maps `[-1,1]^D` into itself and `p_0 = 0` is inside it).

**Engineering hypotheses (not proved; monitored):** that the learned `W`, `p`, and EMA-VQ converge to a *useful* tokenizer is an empirical claim verified by HQ-3/HQ-4/HQ-5; `‖W_t‖_F`, codebook utilization, and held-out surprisal are monitored, and regression flags the upgrade path (§10).

### 4.4 EMA Vector Quantizer & Codebook Manager — VP-5

Each of the `V` slots carries: state ∈ {`Unseeded`, `Active`, `Dormant`, `Retired`} (§5.2), prototype `c_k`, EMA accumulators `m_k, n_k`, admission counter `usage_k`, and generation `generation_k`. Invariant (maintained by every update below): **`c_k = m_k / max(n_k, ε0)` whenever `n_k ≥ ε0`**, and `c_k` is stored explicitly so the ratio is never recomputed from decayed accumulators.

**Assignment** is computed for every structurally valid, non-`BelowNormFloor` frame that has at least one `Active` code: candidate `z^cand_t = argmin_{k: Active} ‖h_t − c_k‖²` (lowest index breaks ties — deterministic). **Assignment searches Active codes only** (never `Unseeded`/`Dormant`/`Retired`), in every phase. Distance-margin hysteresis with `δ_h`: retain `z_prev` if it is still `Active` and `‖h_t − c_{z_prev}‖² ≤ ‖h_t − c_{z^cand_t}‖² + δ_h`, else `z_t = z^cand_t`.

**Seeding (V0 only, §7.1)** sets a slot directly: `state=Active`, `m_k=(1−γ)h_t`, `n_k=1−γ`, `c_k=h_t` (so `c_k=m_k/n_k` exactly), `usage_k=0`.

**EMA update (V1 only, admitted frames `g_t=1`).** For the selected code `k*=z_t`:
`n_{k*} ← γ n_{k*} + (1−γ)`, `m_{k*} ← γ m_{k*} + (1−γ) h_t`, `c_{k*} ← m_{k*}/n_{k*}`, `usage_{k*} += 1`.
For every other **Active** code `j≠k*`: `n_j ← γ n_j`, `m_j ← γ m_j` (the ratio `m_j/n_j` — hence `c_j` — is unchanged; only the mass decays). If after decay `n_j < n_dead`, slot `j` transitions `Active → Dormant` and its `(m_j, n_j, c_j)` are frozen as-is. The selected code satisfies `n_{k*} ≥ 1−γ = 0.01 > n_dead`, so it never becomes dormant on its own update. Dormancy is therefore reachable, with `ε0 = 1e-4 < n_dead = 1e-3` ensuring the `max(n_k, ε0)` guard never binds for an Active code.

**Dead-code recycling (V1 only, pre-`READY`; permanently disabled from V2 onward — §7.2).** Eligibility: total admitted-frame count `≥ N_warm` (warm-up), at least one `Dormant` slot, and a cached candidate (below). The **highest-residual cache** is a single bounded slot `(h_cache^best, r_best, frame_id_best)` (`O(D)` memory), updated on V1 admitted frames where the residual `r_t` is defined (§4.6): if `r_t > r_best` (strict), replace the cache with `(h_t, r_t, t)`; ties keep the earlier frame (deterministic). Recycle action (evaluated after the current frame's assignment and EMA update; takes effect next frame): choose the **lowest-index** `Dormant` slot and reset it consistently — `m_k=(1−γ)h_cache^best`, `n_k=1−γ`, `c_k=h_cache^best`, `usage_k=0`, `state=Active` — preserving the invariant `c_k=m_k/n_k` and `‖c_k‖=1` (Proposition 1 unaffected: the generation bump `generation_k` is *not* incremented by recycling, which is a pre-`READY` construction step invisible to the host). The cache is cleared after a recycle. If no `Dormant` slot exists, recycling is a no-op and the cache is retained.

**V1-exit invariant (≥ 1 Active code).** Dormancy must never strand the pipeline with zero `Active` codes: at the V1→V2 transition, if no slot is `Active`, the lowest-index `Dormant` slot is revived with `(m,n,c)` reset consistently to the residual-cache `h` if present, else to the most recent eligible `h`. (V0→V1 guarantees `K ≥ 1` seeded by the first-spawn rule, §7.1; V2/V3 cannot change slot states, so the invariant persists to `READY`.)

**Proposition 1 (Bounded codebook norms).** If `‖h_t‖_2 ≤ 1` for all `t` and `‖c_k^{(0)}‖_2 ≤ 1` for every seeded slot, then `‖c_k^{(t)}‖_2 ≤ 1` for all `k,t`.

*Proof.* Seeding sets `c_k=h_t` with `‖h_t‖≤1`. The selected-code EMA sets `c_{k*}` to a convex combination `(γ n_{k*} c_{k*}^{old} + (1−γ) h_t)/(γ n_{k*} + 1−γ)` of `c_{k*}^{old}` and `h_t`, both in the unit ball `B^D`, which is convex. Non-selected codes keep `c_j` unchanged (common scaling of `m_j,n_j`). Recycling sets `c_k = h_cache^best`, a unit vector. `Unseeded` slots have `c_k=0`. Induction over updates completes the proof. ∎

### 4.5 Bounded-Degree Dirichlet Markov Predictor — VP-6

**State space `S = {0,…,V−1}` (size `V`) — eligible tokens only.** `ABSTAIN` (public ID `V`) is **not** a Markov state: transitions into `ABSTAIN` are never admitted (§4.8 admission requires `z_t ≠ ABSTAIN`), and transitions out of `ABSTAIN` are never eligible, so neither direction can be learned, and `ABSTAIN` carries no probability mass in `P̂`. Its surprisal is the sentinel `s_floor` (§4.6–§4.7). The Markov chain is over the eligible-token subsequence; the source for frame `t` is `z_prev` (most recent eligible token), regardless of intervening abstaining frames.

For each source `i ∈ S`, maintain a **tracked** map `w_{i,j} ≥ 0` for `j ∈ tracked_i ⊆ S` plus an explicit **residual mass** `ρ_i ≥ 0` spread uniformly over all untracked destinations. Define `W_i = Σ_{j∈tracked_i} w_{i,j}` and `N_i` = number of admitted transitions with source `i` since last reset (persisted counter; increments by 1 on each Markov update with source `i`; used by `I_t`, §4.6). The predictive distribution over **all** `V` destinations is:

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

**Interaction with token lifecycle (§5).** Rows for `Retired` sources persist and decay (the Lemma 3 bound still applies); `Retired`/`Unseeded` destinations are never emitted post-`READY`, so no probability mass is consumed by unreachable tokens in emitted predictions (the full distribution over `S` remains normalized as above); on `VISION_RESET` all Markov tables and `N_i` counters are cleared to the fresh state.

### 4.6 Surprisal, Residual, and Epistemic Gain — VP-7

All quantities are defined for **eligible** frames; abstaining/invalid frames take the sentinel values of §4.7 (still finite).

- **Surprisal:** `s_t = −ln P̂(z_t | z_prev) ∈ [0, s_max]` when a prior eligible token exists; `s_floor = ln V ≈ 4.16` nats when no eligible context exists (first eligible frame, post-context-reset, post-`VISION_RESET`) or the token is `ABSTAIN`/invalid.
- **Prediction residual:** `r_t = ‖h_t − p_t⊙h_prev‖_2 ∈ [0, 2]` (both vectors have norm ≤ 1), defined when `h_prev` is cached; otherwise `r_t` is undefined and `u^res_t := 0` (sentinel, §4.7).
- **Standardized residual:** `u_t^res = max(0, (r_t − μ_{r,t})/sqrt(σ²_{r,t}+ε0))` using **pre-update** residual statistics (§4.3 West recursion with decay `β_w`, init `(0,0)`). Residual statistics are updated with `r_t` **only on eligible frames where `r_t` is defined and the phase table enables it (V0/V1; frozen V2/V3, §7.2)** — never on abstaining/invalid frames, which have no meaningful residual.
- **Epistemic uncertainty:** `I_t = 1/(N_{z_prev}+1) ∈ (0,1]`, where `N_i` is the admitted-transition source counter of §4.5. When no `z_prev` exists, `N` is treated as 0 and `I_t = 1`. High when `z_prev` is rarely a learned-transition source, → 0 as evidence accumulates.

### 4.7 Edge-case and adversarial-input table (every emitted event is finite)

`valid` denotes **structural** validity (VP-1 passed). An **eligible** frame is structurally valid with `token ≠ ABSTAIN` (unit-norm `h_t`, at least one `Active` code). Eligibility is the single timebase for the bucket, `τ`, `c_t`, residual statistics, phase counters, and `ρ̂` (§4.8). `z_prev`/`h_prev` update **iff** the frame is eligible. Context reset (clearing `z_prev`/`h_prev`) occurs on: any invalid frame, frame gap, non-monotonic timestamp, and `VISION_RESET`. `BelowNormFloor` stretches do **not** clear context (temporally continuous valid frames; the next eligible frame's transition is measured from the last eligible token).

| Condition | `valid` | `token` | `s_t` | `u^res_t` | `I_t` | `c_t` / bucket / `τ` | `h_prev`,`z_prev` | Stats updates |
|---|---|---|---|---|---|---|---|---|
| Normal eligible, prior exists | true | `z_t` | `−ln P̂(z_t\|z_prev) ∈ [0,s_max]` | from `r_t`, pre-update stats | `1/(N_{z_prev}+1)` | updated per §4.8 | set to `h_t`,`z_t` | Welford (W); residual if `r_t` defined |
| Eligible, no prior (first / post-reset / post-gap) | true | `z_t` | `s_floor` | `r_t` if cache exists else `0` sentinel | `1` | updated per §4.8 (`consistent=false`) | set | Welford; residual if defined |
| Unseen context / zero-count source | true | `z_t` | `ln V = s_floor` (uniform) | normal | `1/(N_i+1)` | per §4.8 | set | Markov on admission |
| `BelowNormFloor` | true | `ABSTAIN` | `s_floor` | `0` sentinel | `1/(N_{z_prev}+1)` if `z_prev` else `1` | **frozen** (ineligible) | unchanged | Welford (W) only; `g_t=0` |
| `NotReady` (no `Active` code yet) | true | `ABSTAIN` | `s_floor` | `0` sentinel | `1` | frozen | unchanged | Welford (W) only; `g_t=0` |
| `ResetHold` (reset unacknowledged) | true | `ABSTAIN` | `s_floor` | `0` sentinel | `1` | frozen | unchanged (cleared at reset) | Welford (W) only; `g_t=0` |
| Invalid / corrupt / NaN / dim mismatch / non-monotonic `τ_t` / gap `Δt_t > Δt_max` | **false** | `ABSTAIN` | `s_floor` | `0` sentinel | `1` | frozen | **cleared** (context reset) | none; `g_t=0` |
| Duplicate/equal timestamps | true | `z_t` | normal | normal | normal | per §4.8 | set | normal (monotonicity is non-strict) |
| Long-static scene | true | stable `ABSTAIN` after decay (iii-a) or constant token (iii-b, empirical) | `s_floor` / normal | defined when eligible | per formula | frozen while abstaining | unchanged while abstaining | Welford continues (valid frames) |
| Extreme gain/contrast (`x' = a·x+b`) | true | `z_t` | finite | finite | finite | per §4.8 | set | finite (Lemma 1 up to `ε0`) |
| Noise burst (adversarial) | true | varies | finite | finite | finite | per §4.8 | set on eligible | admissions bounded by Theorem 1 |
| Saturation (no `Unseeded` slots; post-`READY` always) | true | nearest `Active` code | finite | finite | finite | per §4.8 | set | no new POID ever (§5) |
| Duplicate patches (identical `s_g`) | true | `z_t` | finite | finite | finite | per §4.8 | set | `u_t` has repeated blocks; no special path |

For abstaining/invalid frames the emitted `gate_score φ_t` is computed from the sentinel row (`s_floor/s_max`, `0`, `I_t` as above, frozen `c_t`) so every emitted field is finite and in range; `g_t = 0` is forced by eligibility, not by `φ_t`. All `surprisal`, `gate_score`, `residual_z` (= `u^res_t`), and `epistemic_uncertainty` fields are finite by the Corollary of §4.3 and Lemma 3.

### 4.8 Learning Input Gate — VP-8

**Single rate timebase (resolves F3).** `ρ*` is measured **per eligible frame**. The bucket refills, `τ` updates, `c_t` updates, residual statistics update, and phase counters count **only on eligible frames**; abstaining and invalid frames leave all gate state untouched. This one choice aligns the pseudocode, Theorem 1, the dual-ascent metric `ρ̂`, WP-09 acceptance, and the control expectations. In particular, `BelowNormFloor` stretches (e.g. a long static scene decaying to stable `ABSTAIN`) **cannot ratchet `τ`**: representation abstentions are excluded from `τ` updates by construction, so recovery after a static stretch resumes from the pre-stretch threshold. This exclusion is the decided behavior (rationale: `τ` calibrates admission *among learnable frames*; abstention is an encoder/quantizer outcome, not gate evidence).

**Persistence factor (over eligible frames):** `c_t = β_c·c_{t−1} + (1−β_c)·1[consistent_t]`, updated only on eligible frames (frozen otherwise), where `consistent_t = (z_prev exists) ∧ ((z_t = z_prev) ∨ (s_t ≤ κ·s_max))`. At the first eligible frame `c_0 = 0` and `consistent = false`, so `c` stays 0 until evidence arrives. `c_t ∈ [0,1]` for all `t` (convex EMA of `0` and indicators in `{0,1}`).

**Gate score (all four defined variables used):**

$$ \phi_t = w_s \frac{s_t}{s_{\max}} + w_r \tanh(u_t^{res}) + w_I I_t + w_c\, c_t, \qquad w_s+w_r+w_I+w_c = 1. $$

**Lemma (score range).** `φ_t ∈ [0,1]` for every frame. *Proof.* Weights are nonnegative and sum to 1; `s_t/s_max ∈ [0,1]` (`s_t ∈ [0,s_max] ∪ {s_floor}`, `s_floor < s_max` by Lemma 3); `tanh(u^res) ∈ [0,1)` since `u^res ≥ 0`; `I_t ∈ (0,1]`; `c_t ∈ [0,1]` (above). A convex combination of values in `[0,1]` lies in `[0,1]`. ∎

**Exact per-frame operation order (whole pipeline, VP-1…VP-9):**

```
1. VP-1 validate frame. If invalid: emit event (sentinels, §4.7), clear z_prev/h_prev, done.
2. VP-2 store raw frame. VP-3 DCN → x̃; patch summaries → u_t.
3. VP-4 forward with pre-update stats → ẑ_t, h_t (§4.3 steps 1–3).
4. Welford update with z_raw_t (valid frames; skipped post-READY — stats frozen).
5. If ‖ẑ_t‖ < norm_floor: BelowNormFloor event (§4.7), done (cache unchanged).
6. VP-5: in V0 (reset acknowledged), first apply the spawning draw of §7.1 (with zero
   Active codes, d² := d²_max so p_spawn = 1 — the first eligible frame always seeds
   slot 0); the spawned code, if any, is Active immediately. Then assignment over
   Active codes (hysteresis vs z_prev) → z_t. [eligible]
   If no Active code exists and spawning did not apply (non-V0 phase, or ResetHold):
   NotReady/ResetHold event (§4.7), done. Spawning never occurs during ResetHold.
7. VP-7: s_t (vs z_prev; s_floor if none), r_t/u^res_t (pre-update residual stats; sentinel 0 if undefined), I_t.
8. VP-8 gate (mode per §7.2):
   bypass (V0/V1): g_t = 1; b ← min(B_cap, b + ρ*)   # refill-track, no consume
                   c_t updated; τ unchanged (held at τ_min until V2)
   bucket-governed (V2/V3):
     b' ← min(B_cap, b + ρ*)                          # refill (eligible frames only)
     c_t ← β_c·c_{t-1} + (1−β_c)·1[consistent_t]
     φ_t ← w_s·(s_t/s_max) + w_r·tanh(u^res_t) + w_I·I_t + w_c·c_t
     admit ← (φ_t ≥ τ_t) ∧ (b' ≥ 1);  g_t ← admit ? 1 : 0
     b ← b' − g_t                                     # consume
     V2 only: τ ← clip(τ + η_τ·(g_t − ρ*), [τ_min, τ_max])   # V3: τ frozen
9. If g_t = 1: phase-table updates (§7.2) — V1: codebook EMA + dormancy decay +
   residual-cache update + recycle check, and p/W (pre-update snapshots) **only if
   h_prev exists** (first eligible frame / post-context-reset: W/p update skipped,
   codebook EMA still applies); V2/V3: Markov decay/increment + N_i **only if z_prev
   exists** (no transition to learn otherwise). V0: spawning already applied at step 6.
10. h_prev ← h_t; z_prev ← z_t.                        # eligible frames only
11. Phase exit checks (eligible-frame counters/windows, §7.2); possible transitions,
    READY freeze, DEGRADED overlay changes, VisionReadyEvent emission.
12. Emit VisionTokenEvent.
```

**Initial gate state:** `b_0 = B_cap`, `τ_0 = τ_min`, `c_0 = 0` (fractional bucket levels are permitted; admission consumes exactly 1).

**Theorem 1 (Token-bucket bounded work / anti-flooding — bucket-governed regime).** Whenever the bucket governs `g_t` (phases V2 and V3), letting `E` be the number of eligible frames and `A` the number of admissions over any eligible subsequence, `A ≤ B_cap + ρ*·E`. Consequently `A ≤ B_cap + ρ*·T` over the whole stream (`E ≤ T`).

*Proof.* Index eligible frames `e = 0…E−1`; let `b_e` be the bucket after eligible frame `e` and `A_e` admissions up to `e`. On each eligible frame, `b_{e+1} + A_{e+1} = min(B_cap, b_e+ρ*) − g_e + A_e + g_e = min(B_cap, b_e+ρ*) + A_e ≤ b_e + ρ* + A_e`. Induction: `b_e + A_e ≤ b_0 + ρ*·e`. Since `b_e ≥ 0` (admission requires `b' ≥ 1` before consuming 1) and `b_0 ≤ B_cap`, `A ≤ B_cap + ρ*·E ≤ B_cap + ρ*·T`. Ineligible frames change neither side. The bound holds for any stream, including adversarial noise bursts, and all allowed `B_cap, ρ*, τ`. ∎

**Bypass regime (V0/V1).** The gate runs in bypass: `g_t = 1` on every eligible frame, bucket refill-tracked but not consumed. Then `A = E_T ≤ T` — the trivial linear bound; Theorem 2 (§6) is unaffected. Theorem 1 is asserted only for the bucket-governed regime (V2, V3), where the bucket governs.

**Dual-ascent threshold — engineering hypothesis (not proved; labelled empirical).** Over eligible frames the recurrence `τ ← clip(τ + η_τ(g−ρ*), …)` drives `τ` toward the `ρ*`-quantile of `φ_t` over eligible frames: raising `τ` lowers `E[g] = P(φ_t ≥ τ_t)` over eligible frames, so mean drift `η_τ(E[g]−ρ*)` vanishes near `τ*` with `P(φ_t ≥ τ* | eligible) ≈ ρ*`. This is a *stochastic-adaptation* claim, not a convergence proof.
- **Metric:** sliding-window admission rate `ρ̂` over the trailing `W_win = 2000` **eligible** frames.
- **Acceptance:** after V2 calibration, `ρ̂ ∈ [0.5ρ*, 1.5ρ*]` whenever the window contains `≥ W_win` eligible frames; on the **static control** (§9.3) eligible frames decay to (near) zero and admissions are 0 — the expectation is "no spurious admission", not a `ρ̂` value on an empty window.
- If the band is not met, `η_τ` or `ρ*` is recalibrated (still adaptive, never a hard-coded rule).

**Gate state across phases:** V0/V1 — bypass (bucket refill-tracked to `B_cap`, `τ` held at `τ_min`, `c_t` updated per eligible frame); V2 — bucket-governed, `τ` adapting; V3 — bucket-governed, `τ` frozen at its calibrated value. `b_t`, `τ_t`, `c_t` are part of persisted state (§7.3, WP-13).

---

## 5. Token Identity Lifecycle

### 5.1 Two-level ID scheme

- **Internal code slot** `k ∈ {0,…,V−1}`: indexes learned prototype `c_k`, its EMA state, and its lifecycle state (§5.2).
- **Public observation ID (POID)** `o_t ∈ {0,…,N_O−1}`, `N_O=V+1=65`: the value consumed by `active_inference` (`FactoredSpace`/`Observation`). For an `Active` code `k`, `POID = k`; `ABSTAIN` is `POID = V`. A slot's POID is its index for the whole life of a `version` (§5.4); unused POIDs (slots never seeded, or `Retired` before first emission) are simply never emitted.
- **Generation** `generation_k`: per-slot counter incremented on every `VISION_RESET` (§5.4); part of persisted identity. A token's full meaning is identified by `(POID, version, generation_k)`.
- **Lifecycle version** `version`: pipeline-wide counter incremented on every `VISION_RESET`; carried in every `VisionTokenEvent`. Semantic-identity guarantees (§5.3) are stated *within a fixed version*.

### 5.2 Slot state machine (complete)

States: `Unseeded → Active ⇄ Dormant → (recycled) Active`; `Active/Dormant/Unseeded → Retired` only at the `READY` transition; any state `→ Unseeded` only via `VISION_RESET` (with `generation_k += 1`).

| State | Meaning | Assignment-eligible? | Reachable transitions |
|---|---|---|---|
| `Unseeded` | Never spawned in this version; `c=m=n=usage=0` | No | → `Active` by V0 spawning (§7.1) |
| `Active` | Seeded prototype; may be assigned | **Yes (only state searched)** | → `Dormant` when EMA mass decays `< n_dead` (V1, §4.4); stays `Active` at `READY` (then frozen, §5.3) |
| `Dormant` | Seeded but starved (`n_k < n_dead`); `(m,n,c)` frozen | No | → `Active` by dead-code recycling (V1, §4.4, lowest-index first); → `Retired` at `READY` |
| `Retired` | Identity reserved forever within this version; never emitted if retired before/at `READY` without prior emission, and never assigned after `READY` | No | → `Unseeded` only via `VISION_RESET` |

Pre-`READY` (V0/V1) recycling/spawning/dormancy are construction steps: the host does not consume tokens until `READY` (§7.3), so no public meaning exists to violate. **At `READY`** the freeze of §5.3 applies: `Dormant` and `Unseeded` slots become `Retired` (POIDs reserved, `N_O` unchanged so `FactoredSpace` dimensions never change), `Active` slots stay `Active`, and no further spawning, recycling, dormancy, or retirement transitions occur within the version.

### 5.3 Post-`READY` freeze (Option A — decided) and Proposition 2

**Freeze policy.** On entering V3 (`READY`), everything that determines token identity is frozen, permanently within the version:

- **Frozen:** encoder `W`; predictor `p`; encoder statistics `(μ_W, σ²_W)`; residual statistics `(μ_r, σ²_r)`; every prototype `c_k` and its accumulators `(m_k, n_k)`; `usage_k`; slot states; `τ` (at its V2-calibrated value); spawning/recycling/dormancy (disabled, not merely idle); hysteresis coefficient `δ_h` (config constant in all phases).
- **May still update post-`READY`:** Markov tables `w, ρ, N_i` (prediction over tokens — does not change which token a frame maps to); LIG bucket `b` and persistence `c_t` (runtime gate state); caches `h_prev`, `z_prev` (runtime state). Nothing else.

**Proposition 2 (Post-`READY` token-identity invariance — proven).** Within a fixed `version` after `READY`, the assignment function is time-invariant: for any unit-norm `h` and any runtime `z_prev`, `z = A_{READY}(h, z_prev)` where `A_{READY}` depends only on the frozen `(W*, μ_W*, σ²_W*, {c_k* : Active}, δ_h)`. In particular every POID's nearest-neighbor region is fixed, and hysteresis can only retain `z_prev` within the fixed margin `δ_h` of that frozen partition.

*Proof.* Post-`READY` token assignment (§4.4) is `argmin` over the frozen Active prototypes with hysteresis against frozen `δ_h`; `h` itself is produced by the frozen encoder/statistics. No quantity on the right-hand side changes after the freeze (updates permitted post-`READY` touch only Markov/gate/cache state, none of which enters `A`). Hence the map `(h, z_prev) ↦ z` is a fixed function for the remainder of the version. ∎

**Guarantee.** "0 old IDs change meaning during normal operation; the only meaning change is an explicit, counted `VISION_RESET` (§5.4)." Verified by **HQ-7** (§2, §9.5), which now measures drift on a normal post-`READY` trajectory (drift must be exactly 0) — not merely resume equality.

### 5.4 `VISION_RESET` event and handshake (exact schema)

Trigger: host calls `request_reset()` on the pipeline (host API, WP-11/WP-16; perception never initiates factor writes). Effects, atomically before the next frame is processed:

1. `version += 1`, `reset_count += 1`; every slot: `state=Unseeded`, `c=m=n=usage=0`, `generation_k += 1`.
2. `W ← W_0` redrawn from the SplitMix64 stream seeded `mix(config.seed, reset_count)` (§4.3); `p ← 0`; `(μ_W,σ²_W) ← (0,0)`; `(μ_r,σ²_r) ← (0,0)`; residual cache cleared.
3. Markov tables cleared (`w,ρ,N_i = 0`, tracked sets empty); gate re-initialized (`b=B_cap`, `τ=τ_min`, `c=0`); `z_prev`/`h_prev` cleared; phase `:= V0`; status `:= RESET` (unacknowledged).
4. Emit `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}` via `VisionObservationSink::on_reset` and `VisionReadyEvent{status: RESET, …}` (§7.3). Both are counted in `reset_count` and persisted.

Until the host calls `acknowledge_reset(version)` (must match the current `version`; stale acknowledgements are rejected with `StreamStateInvalid`), valid frames emit `ResetHold` abstentions (§4.7) and the host must keep feeding `ABSTAIN`. On acknowledgement: status `:= NOT_READY`, phase V0 begins. The host (not perception) resets vision-dependent model state upon `on_reset` — perception never writes `A`/`B`/`C`/`D`/`E` (§8.3).

**Persistence** (§7.3, WP-13) includes every lifecycle field: per-slot `state`, `c_k, m_k, n_k, usage_k, generation_k`; pipeline `phase`, degraded flag, `version`, `reset_count`, unacknowledged-reset flag; seeded-code count; `z_prev`, `h_prev`; residual cache; Markov tables + `N_i`; LIG `b, τ, c`; all statistics; `W`, `p`; RNG state; ring contents; full config.

---

## 6. Complexity Analysis (no quadratic bottleneck — Theorem 2)

All storage is `f64` except ring frames (`f32`, 4 B/value). DCN output is `f64`: `P·C` values × 8 B.

| Component | Time/frame | Total (`T`) | Memory (space) | v0 numeric |
|---|---|---|---|---|
| **VP-1** Ingest & quality | `O(P)` | `O(T·P)` | `O(1)` | — |
| **VP-2** Ring buffer | `O(P)` | `O(T·P)` | `O(B_ring·(P·C·4 + 16))` B | 16·(49152+16) = 786,688 B ≈ 0.79 MB |
| **VP-3** DCN | `O(P)` | `O(T·P)` | `O(P·C·8)` B (f64) | 4096·3·8 = 98,304 B ≈ 0.098 MB |
| **VP-4** Encoder | `O(P + D·M)` | `O(T(P+D·M))` | `O(D·M + D)` f64 | 32·384·8 ≈ 98 KB |
| **VP-5** EMA-VQ (+ dormancy decay, seeding) | `O(V·D)` | `O(T·V·D)` | `O(V·D + V·D + V)` f64/i64 (c, m, n, state/usage/generation) | ≈ 33 KB |
| **VP-6** Markov | `O(k_max)` | `O(T·k_max)` | `O(V·k_max)` | 64·8·16 ≈ 8 KB |
| **VP-7** Stats (+ residual cache) | `O(D + k_max)` | `O(T(D+k_max))` | `O(D)` (+ `O(D)` cache) | < 2 KB |
| **VP-8** LIG | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **VP-9** Adapter | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **Persistence (WP-13)** | `O(B_ring·P + D·M + V·D + V·k_max)` per save (transient) | — | ≤ 0.93 MB during save (ring 786,688 B + W 98,304 B + codebook ≈33 KB + Markov ≈9 KB + lifecycle/misc ≈2 KB) | not resident |
| **Total resident** | **`O(P + D·M + V·D)`** | **`O(T(P + D·M + V·D))`** | **`O(B_ring·P + D·M + V·D + V·k_max)`** | **≈ 1.04 MB resident** (budget ≤ 4 MB, HQ-6) |

The operation-count budget (HQ-6) is consistent with these rows: ≈12k (ingest) + ≈50k (DCN + patch summaries) + ≈12k (`W u_t`) + ≈2k (VQ) + `O(k_max)` (Markov) + `O(V)` (dormancy decay, V1 admitted frames) + `O(1)` (gate, seeding draw) ≈ `8·10^4` operations per frame, under the `2.5·10^5` budget with margin for the `p`-update and Welford passes. Dormancy decay touches `O(V)` scalars on admitted V1 frames — dominated by the `O(V·D)` assignment already counted; the residual cache update is `O(D)` on admitted V1 frames, dominated by the encoder row.

**Theorem 2 (No quadratic bottleneck).** Total runtime and peak resident memory contain no `O(T²)`, `O(P²)`, `O(G²)`, `O(D²)`, `O(V²)`, or `O(k_max²)` term. With fixed architectural constants, runtime is `O(T)` and resident memory is `O(1)`.

*Proof.* By inspection of every row: no pairwise pixel/patch/token attention, no Gram/covariance matrix, no full-history sort, no all-pairs affinity. The Markov table stores `≤ k_max` destinations per source (`O(V·k_max)`, no eviction scans). Seeding (§7.1) uses streaming k-means++ over incoming frames with `O(V)` nearest-distance tracking and `O(V·D)` code storage. Dormancy decay and the residual cache are `O(V)`/`O(D)` per admitted frame. Persistence is a bounded one-shot serialization per save, not accumulated per frame. The fixture generator (WP-14) is `O(T·P)` per stream and streams frames on the fly without materializing the full stream. ∎

---

## 7. First Vision-Learning Sequence V0–V3

### 7.1 Seeding without a large buffer (streaming k-means++, exact probability)

The ring buffer (`B_ring=16`) is for 1-step replay only; it is **not** the seed source. Seeding is **streaming k-means++ over incoming eligible frames** with bounded state: the codebook (`O(V·D)`) plus the residual cache of §4.4 — **no large buffer is required**.

Algorithm (V0 only; `config.seed`-derived SplitMix64 stream, one uniform draw per eligible frame):
- First eligible frame: spawn slot 0 with `c_0 = h_t` (§4.4 seeding state).
- Each subsequent eligible frame: let `d² = min_{k Active} ‖h_t − c_k‖² ∈ [0,4]` (unit vectors; `d²_max = 4`). Spawn a new code at the lowest-index `Unseeded` slot with probability

$$ p_{spawn} = \min\!\big(1,\ d^2 / d^2_{max}\big) = \min\!\big(1,\ d^2/4\big), $$

drawn against a uniform `U ∈ [0,1)` from the seeded stream (spawn iff `U < p_spawn`). Edge cases: `d²=0` (identical to an existing code) ⇒ `p_spawn=0`, never spawns a duplicate; near-antipodal `d²→4` ⇒ `p_spawn→1`. Stop spawning permanently once `V` codes exist or V0 exits (§7.2).

*Expected behavior (engineering hypothesis, not a proof):* the normalized `d²/4` rule is the streaming k-means++ heuristic — uncovered regions (large `d²`) spawn preferentially, so codes spread over the `h` distribution. Reaching all `V` codes within the frame cap is **empirical**: WP-11/WP-12 acceptance requires the room fixture (§9.2) to seed `V` codes within cap on ≥ 4 of 5 seeds; failure exercises the bounded `DEGRADED` path of §7.2 (proceed with the seeded subset `K ≥ 1`; `K=0` is impossible once any eligible frame has arrived, and with zero eligible frames the 60 s stream-time guard holds the pipeline in `DEGRADED`/`NOT_READY` until frames arrive). Seeding is deterministic per seed.

### 7.2 Phase table (exact per-component updates)

Stream assumptions for all phases: nominal 10–20 Hz with `Δt_t ≤ Δt_max` enforced by VP-1; **all caps and windows count eligible frames** (§4.8 timebase); **60 s stream-time guard**: if `τ_t − τ_last_valid > guard_ns` (stream timestamps, hence deterministic per seed), the `DEGRADED` overlay (§7.3) is raised and held until the next structurally valid frame. Learning rates `η_W, η_p` apply **only in V1** — there is no annealing schedule and no partial-rate phase; every component is either updating at its §4.1 rate or frozen, per this table.

| Component | **V0 Seed** | **V1 Emerge** | **V2 Calibrate** | **V3 Ready (post-`READY`)** |
|---|---|---|---|---|
| `W`, `p` | frozen (`W_0`, `0`) | **update** on admitted (bypass ⇒ every eligible) at `η_W`, `η_p` | frozen | frozen |
| Welford `(μ_W,σ²_W)`, residual `(μ_r,σ²_r)` | update (valid / eligible resp.) | update | frozen | frozen |
| Codebook `c/m/n` EMA | off (spawning sets state) | **update** on admitted + dormancy decay | frozen | frozen |
| Spawning | **on** (§7.1) | off | off | off |
| Dormancy / recycle | off | **on** (after `N_warm` admitted; §4.4) | off | off (permanently) |
| Markov `w, ρ, N_i` | off (uniform prior) | off | **update** on admitted | **update** on admitted |
| Bucket `b` | refill-track (no consume) | refill-track | governs (refill/consume) | governs |
| `τ` | held `τ_min` | held `τ_min` | adapts (dual ascent) | frozen at calibrated value |
| `c_t`, `h_prev`, `z_prev` | update on eligible | update on eligible | update on eligible | update on eligible |
| Gate mode | bypass | bypass | bucket-governed (calibrating) | bucket-governed (active) |

| Phase | Goal | Entry | Exit criterion (cap, eligible frames) | On cap-not-met |
|---|---|---|---|---|
| **V0 Seed** | Build `V` distinct codes (§7.1) | stream start / post-reset ack | `V` codes seeded, or 300 eligible without `V` codes → log warning (internal trace; no status change) and extend to hard cap 600 eligible | proceed to V1 with seeded subset `K` (`1 ≤ K ≤ V`), log + `DEGRADED` overlay until V1 exit criteria are evaluated; subset codes are the vocabulary (unused POIDs never emitted; §5.2 freeze at `READY`) |
| **V1 Emerge** | Encoder/predictor + codebook learning | V0 done | `U ≥ 0.75` (§2) **and** distortion plateau (relative Δ ≤ 1% over trailing 500 eligible frames), or 3000 eligible | stay in V1 is not unbounded: at cap, log `DEGRADED`, proceed to V2 with best current state |
| **V2 Calibrate** | Markov predictor + dual-ascent `τ` on a **stationary** token process (representation frozen — hence the freeze column above) | V1 done | `ΔS ≥ 0.35·ln V` on trailing 1000 eligible frames vs uniform baseline (same-window token-order-shuffled control logged; §9.3), or 3000 eligible | at cap, log `DEGRADED`, proceed to `READY` freeze with current `τ` |
| **V3 Ready** | Consolidated operation (§5.3 freeze) | V2 done ⇒ `READY` freeze + `VisionReadyEvent` | — (terminal until reset/checkpoint) | — |

Worst-case eligible training frames to `READY`: 600 + 3000 + 3000 = 6600 (HQ-5 budget). The train split provides 12600 stream frames (§9.2); the fixture acceptance requires ≥ 60% eligible on the room stream (WP-14), i.e. ≥ 7560 eligible — comfortably above 6600, so caps are reachable on the fixture. All phases are bounded by eligible-frame caps plus the stream-time guard; failure paths emit `DEGRADED` and continue; no silent stall, no phase rollback except `VISION_RESET`.

### 7.3 Vision status mapping and ready/reset handshake

`VisionPhase ∈ {V0Seed, V1Emerge, V2Calibrate, V3Ready}` (persisted; internal). `VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}` is the host-visible status, derived with precedence `RESET (unacknowledged) > DEGRADED (guard/cap overlay active) > phase status`, where phase status is: V0/V1 → `NOT_READY`, V2 → `CALIBRATING`, V3 → `READY`. The `DEGRADED` overlay clears when its trigger clears (a structurally valid frame arrives after a guard trip; a cap-not-met phase proceeds past its exit evaluation). `DEGRADED` therefore never wedges the pipeline: while overlaid, phases still advance per §7.2 and the host withholds tokens (feeds `ABSTAIN`) exactly as for `NOT_READY`/`CALIBRATING`.

`VisionReadyEvent{status, phase, version, reset_count, codes_seeded, codes_active, frame_id, timestamp_ns}` is emitted on **every** status or phase transition (including `READY`, `DEGRADED` raise/clear, `RESET`, and reset acknowledgement). Token events during `NOT_READY`/`CALIBRATING`/`DEGRADED` carry `abstain_reason = NotReady` when the cause is "host must withhold" but an eligible token was nonetheless computed internally — the field distinguishes *why the host must not consume* from representation abstentions (`BelowNormFloor`) and faults (§4.7); `ResetHold` is used only while a reset is unacknowledged. On `READY` the host begins consuming `o_t`. On `READY` with a reduced vocabulary (`codes_seeded < V`, §7.2 V0 cap path) the event reports the reduced counts; `N_O` is unchanged.

Checkpoint/resume preserves **all** vision state (§5.4 schema: phases, status inputs, lifecycle fields, Markov + `N_i`, LIG `b/τ/c`, caches, residual cache, statistics, `W`, `p`, RNG state, ring contents) so post-resume behavior is bit-identical within the same `version`.

---

## 8. Interface Contract (active inference & future fusion)

### 8.1 Output record: `VisionTokenEvent`

| Field | Type | Invariant |
|---|---|---|
| `frame_id` | `u64` | monotonic |
| `timestamp_ns` | `u64` | non-decreasing, = `τ_t` |
| `token_id` | `usize` | `∈ {0,…,V}`; `V`=`ABSTAIN` |
| `valid` | `bool` | structural validity (VP-1) |
| `abstain_reason` | `Option<AbstainReason>` | `None` iff token active **and consumable-phase token was eligible**; `NotReady` marks eligible tokens computed pre-`READY` (§7.3) |
| `surprisal` | `f64` | finite, `∈ [0, s_max] ∪ {s_floor}` |
| `residual_z` | `f64` | finite, `≥ 0` (= `u^res_t`, sentinel `0` when undefined) |
| `epistemic_uncertainty` | `f64` | finite, `∈ (0,1]` |
| `gate_score` | `f64` | finite, `∈ [0,1]` |
| `gate_threshold` | `f64` | finite, `∈ [τ_min, τ_max]` |
| `admitted_to_learning` | `bool` | `g_t` |
| `event_boundary` | `bool` | eligible ∧ `z_prev` existed ∧ `z_t ≠ z_prev` ∧ `consistent_t` |
| `version` | `u64` | token-lifecycle version (§5.1) |

`AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`; `valid = false` exactly for `{CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`. `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected, found}, StreamStateInvalid}`. `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}` (§5.4) and `VisionReadyEvent{…}` (§7.3) are emitted through the sink, not as token events.

### 8.2 Mapping to `active_inference` and `FactoredSpace`

- Vision exposes observation cardinality `N_O = V+1 = 65` (`V` reserved for `ABSTAIN`).
- Single-modality room: `o_t = event.token_id` satisfies `active_inference::model::Observation` (`usize`).
- Multimodal room: `FactoredSpace::new(vec![V+1, N_intero, N_proprio, N_touch])` composes modalities without altering the vision encoder.
- **Boundary guarantee:** Vision never writes `A`/`B`/`C`/`D`/`E` in `SparseGenerativeModel`, never invokes or alters the 13 frozen JSON teacher tools.

### 8.3 Host integration boundary (deferred delivery; contract defined)

The conversion of `VisionTokenEvent` → `active_inference::Observation` and its injection into the `UnifiedAgent` passive-perception/`Learner` path is a **host/runtime responsibility** (deferred to a later host increment, WP-16 in `ENGINEERING.md`). This document defines the seam: a `VisionObservationSink` trait with `fn emit(&mut self, event: &VisionTokenEvent)` and `fn on_reset(&mut self, event: &VisionResetEvent)` (default no-op `on_reset` permitted for sinks that never reset), plus the reset acknowledgement handshake of §5.4 (`acknowledge_reset(version)`). Implementation of that seam does **not** modify the 13 tool schemas.

---

## 9. Verification Plan and Statistical Rigor

### 9.1 Proof-vs-empirical matrix

| Claim | Status | Evidence |
|---|---|---|
| Lemma 1 affine invariance | **Proven** | §4.2 proof |
| Lemma 2(i)(ii) bounded/well-defined output | **Proven** | §4.3 proof |
| Lemma 2(iii-a) static decay **under (StaticFrozen)** | **Proven (conditional)** | §4.3 proof (frozen `W`, identical frames, per-frame stats updates) |
| Lemma 2(iii-b) static decay under V1 learning | **Empirical hypothesis** | static control arm, §9.3 (HQ-1) |
| Lemma 2′ `W` boundedness by projection | **Proven** | §4.3 (projection argument; `W_0` init in ball) |
| Lemma 4 bounded canonical features | **Proven** | §4.3 proof |
| Corollary: all quantities finite | **Proven** | §4.3 (composed bounds) |
| `‖p_t‖_∞ ≤ 1` invariant | **Proven** | clip; `p_0=0` |
| West-recursion `σ²_t ≥ 0` | **Proven** | §4.3 (nonnegative increment, induction) |
| Proposition 1 codebook norms | **Proven** | §4.4 convex combination (+ consistent recycle reset) |
| Proposition 2 post-`READY` identity invariance | **Proven** | §5.3 (freeze ⇒ fixed assignment function) |
| Lemma 3 positivity/finite surprisal (`λ∈(0,1)`; `λ=1` per-step) | **Proven** | §4.5 contraction |
| Markov `|tracked_i| ≤ k_max` invariant; normalization identity | **Proven** | §4.5 induction + algebra |
| Theorem 1 token-bucket bound (bucket-governed regime; per eligible frame) | **Proven** | §4.8 proof |
| Bypass-regime work bound `A = E_T ≤ T` | **Proven** | §4.8 |
| `φ_t ∈ [0,1]` | **Proven** | §4.8 lemma |
| Theorem 2 no quadratic bottleneck | **Proven** | §6 operation inspection |
| Tokenizer usefulness (HQ-3/4/5) | **Empirical** | held-out/control tests §9.3 |
| Dual-ascent τ tracking ρ* (eligible timebase) | **Empirical hypothesis** | §4.8 metric + control |
| W/p/VQ convergence to useful representation; seeding reaches `V` codes in cap | **Empirical hypothesis** | monitors §4.3; fixture acceptance §7.1/§9.2 |
| Reduced-vocabulary `READY` adequacy when V0 cap binds | **Empirical hypothesis** | `DEGRADED` path exercised in WP-12 tests |

### 9.2 Room fixture, labels `Y_t`, splits, and transforms (concrete specification)

**Scene generator (deterministic per seed; implemented by WP-14, scored by WP-12).** Canvas `64×64`. Background: two-tone room — back wall (rows `0..42`) flat mid-grey, floor (rows `42..64`) darker, with the boundary row jittered by the fixture RNG per seed (±2 px, fixed within a stream). Three objects, drawn in fixed order A, B, C (overlaps allowed; later draws overwrite):

| Object | Shape | Colour (RGB) | Motion |
|---|---|---|---|
| A (target) | filled disk, radius 5 px | (200, 40, 40) | Lissajous path `x = 32 + 22·sin(2π t/T1)`, `y = 32 + 18·sin(2π t/T2 + φ)` with incommensurate periods `T1=311`, `T2=197` frames and per-seed phase `φ`; centre clamped to `[8,56]×[8,56]` |
| B | filled square 9×9 px | (40, 80, 200) | constant velocity, specular reflection at room bounds `[6,58]` |
| C | filled vertical bar 5×14 px | (40, 180, 80) | constant velocity (different seed-drawn velocity), reflection at bounds |

Per-frame object displacement ≤ 2 px by construction (A: max derivative `2π·22/311 ≈ 0.44` px/frame horizontally). Rendering is flat-colour shapes on the two-tone background, then the nuisance pipeline below. Noise/nuisance are applied **only** in the arms that call for them (below), never baked into the base stream.

**Probe labels.** `Y_t ∈ {0,1,2,3}` = quadrant of object A's centre at time `t` (`0`=top-left, `1`=top-right, `2`=bottom-left, `3`=bottom-right; centre `(32,32)`). The Lissajous motion covers all quadrants approximately uniformly; WP-14 acceptance (fixture determinism test) requires each class proportion within ±10% of 0.25 over a full 18000-frame stream. `Y_t` is produced by the generator from ground-truth object state on a **separate channel**: the fixture API returns `(VisionFrame, Y_t)` only to the harness (WP-12); the pipeline API (WP-11) accepts frames only — there is no `Y_t` parameter anywhere in the algorithm path. Isolation is *tested*, not just asserted: the **label-permutation invariance test** (WP-12) replays a stream with the `Y_t` channel permuted and requires a bit-identical `VisionTokenEvent` stream.

**Splits (single protocol for HQ-1…HQ-7).** Per seed: `N_stream = 18000` frames; first 70% (12600) = train (V0–V3 run here; worst case 6600 eligible to `READY`, §7.2), last 30% (5400) = held-out (all HQ metrics). Contiguous temporal split, 5 fixed seeds `{1,2,3,4,5}`. Statistical pass rules: HQ-1/HQ-2 by 95% CI bounds (table §2) on ≥ 5000 held-out frames (5400 available); HQ-3/HQ-4/HQ-5 majority rule ≥ 4/5 seeds. HQ-5's "after V0–V2" replaces any fixed frame-count budget: training is phase-bounded (§7.2), and the held-out `ΔS` is evaluated after `READY` with the Markov predictor as trained on the train split (V3 Markov learning occurs only on train-split frames presented during the run; held-out frames are never presented to the pipeline during training — they feed evaluation passes only).

**Operational transforms (HQ-1/HQ-2).** Pixel scale `[0,1]` (`byte/255`). Brightness/contrast: `x' = clamp(x·g + b, 0, 1)`, `g∈[0.75,1.25]`, `b∈[−0.1,0.1]`, sampled per frame from the seeded RNG. Mild jitter (HQ-1 scene): whole-frame translation `Δx,Δy∈{−1,0,1}` px (zero-padded) plus the generator's ≤2 px/frame object motion. Noise: additive `N(0, σ²)`, `σ = 0.03` in `[0,1]` pixel units, clipped. Timing: nominal 10–20 Hz, period jitter `±10%` (fixture). **Flip-rate** = fraction of held-out frames whose emitted token differs from the token for the corresponding untransformed baseline frame (`ABSTAIN` compared as a token value); report 95% binomial CI; **HQ-2 passes iff the CI upper bound ≤ 0.15**; **HQ-1 passes iff the CI lower bound ≥ 0.90**.

### 9.3 Held-out and control protocol (anti-fake-success, `Curriculum.md` §0)

- **Controls** (all generated from the §9.2 fixture by WP-14, scored by WP-12):
  (a) **static arm** — object states frozen at their `t=0` values, nuisance off, identical frame repeated: eligible frames must decay away (Lemma 2(iii-a) with learning frozen in the control configuration; Lemma 2(iii-b) hypothesis under V1 learning), token stream eventually constant, admissions 0 while abstaining; HQ-1 semantics measured here.
  (b) **token-order shuffle** — held-out token sequence permuted before surprisal scoring: `ΔS` must collapse (≈ 0); used in V2 exit logging and HQ-5 sanity.
  (c) **(Z,Y) pairing shuffle** — `Y_t` permuted against `Z_t` (200 permutations): MI null distribution for HQ-3.
  (d) **nuisance-only arm** — base stream + §9.2 transforms: flip rate ≤ 0.15 (HQ-2).
  (e) **adversarial noise-burst arm** — base stream with `σ=0.5` noise bursts (200-frame windows): admissions bounded by Theorem 1 (`A ≤ B_cap + ρ*·E`).
- **MI estimator (HQ-3):** empirical histogram MI over `(Z_t, Y_t)` on held-out eligible frames with James–Stein shrinkage of the joint cell probabilities toward the product of marginals (shrinkage intensity from the standard James–Stein risk estimate on cell counts); `Ĥ(Y_t)` likewise shrunk. **Decision rule:** shrunk `I(Z_t;Y_t) ≥ 0.60·Ĥ(Y_t)` **and** shrunk MI above the 95th percentile of the pairing-shuffle null (c), on ≥ 4 of 5 seeds.

### 9.4 HQ-6 measurement method

- **Primary (enforced):** deterministic **operation-count** budget per frame = sum of the per-component operation counts of §6 (≈ `8·10^4` for v0 sizes); target `≤ 2.5·10^5` FLOP-equivalents. Hardware-independent, CI-enforced by a counting harness over a fixed 2000-frame fixture segment.
- **Secondary (reported, not gated):** wall-clock p99 over `≥ 2000` frames after a 50-frame warm-up on the CI runner class (`ubuntu-latest`), covering VP-1…VP-9 excluding I/O.
- **Memory:** incremental **resident data-structure footprint** = sum of the §6 space column (≈ 1.04 MB for v0; budget `≤ 4 MB`), measured as the sum of allocated component buffers; whole-process RSS (Rust runtime baseline) is explicitly excluded from the budget and not gated.

### 9.5 HQ-7 semantic-identity test

Over a normal post-`READY` trajectory (≥ 5000 held-out eligible frames presented in V3, Markov learning active), assert all of:
1. **Prototype drift = 0:** `max_k ‖c_k(t) − c_k(READY)‖₂ = 0` exactly for every sampled `t` (bitwise state comparison at checkpoints), and `‖W(t) − W(READY)‖_F = 0`, statistics likewise — the §5.3 freeze is enforced, not sampled.
2. **Replay equality:** re-running assignment on the recorded post-`READY` `h`-sequence (with recorded `z_prev` sequence) reproduces the emitted token stream exactly (Proposition 2 made executable).
3. **Resume identity:** checkpoint/resume (including mid-V3 and saturated states) reproduces the exact pre-save trajectory (§7.3 schema, incl. generations and slot states).
4. **Saturation:** novel `h` patterns post-`READY` map to the nearest `Active` code; no new POID appears; `Recycle`/`Spawn` code paths are never exercised post-`READY` (assertions).
5. **Control sensitivity:** repeating (1)–(2) across a `VISION_RESET` boundary must *detect* identity change (`version` differs, prototypes differ) — proving the test would fail if semantics silently drifted.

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
