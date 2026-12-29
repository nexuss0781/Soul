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
3. **Self-supervised only.** No hand-coded object labels, no if-else perception rules, no teacher world truth. Probe labels `Y_t` used only for evaluation (held out from the algorithm).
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
| **HQ-1** | Temporal token stability | Frame-to-frame agreement `Pr[z_t = z_{t-1}]` on structurally valid frames of a static-or-mild-jitter scene (§9.2); `ABSTAIN` counts as a token value, so a scene that decays to stable `ABSTAIN` is stable | ≥ 0.90 | Empirical test |
| **HQ-2** | Nuisance invariance | Token flip rate under brightness `g∈[0.75,1.25]`, contrast offset `b∈[-0.1,0.1]`, Gaussian noise `σ=0.03` (§9.2) | ≤ 0.15 | Empirical test |
| **HQ-3** | Behaviourally-relevant sensitivity | Held-out mutual information `I(Z_t; Y_t)` vs. random/shuffled control, where `Y_t` are probe-only labels never seen by the encoder (§9.3) | `I(Z_t;Y_t) ≥ 0.60·H(Y_t)` and above shuffled control | Empirical test |
| **HQ-4** | Codebook efficiency & diversity | Active utilization `U = |{k: n_k>0}|/V`, normalized entropy `H(Z_t)/ln V` | `U ≥ 0.75`, `H/ln V ≥ 0.60` | Empirical test |
| **HQ-5** | Predictive sample efficiency | Held-out 1-step token surprisal reduction `ΔS = S_uniform − S_learned` after `N_cal = 5000` streamed training frames | `ΔS ≥ 0.35·ln(V+1)` | Empirical test |
| **HQ-6** | Bounded streaming cost | Per-frame **operation count** (hardware-independent) and incremental **data-structure footprint** over VP-1…VP-9 (§6, §9.4) | op-count `≤ 2.5·10^5`/frame; footprint `≤ 4 MB` | Proven bound + budget |
| **HQ-7** | Token semantic identity across lifecycle | No public observation ID changes meaning without an explicit `VISION_RESET`; resume is bit-identical; saturation maps to nearest active code (§5, §9.5) | 0 silent reuses post-`READY`; bit-identical resume | Empirical test |

Any property not mathematically proven is explicitly **Empirical test** (or **Engineering hypothesis** where a convergence/learning claim is involved). No property is presented as proven unless accompanied by a complete proof in §4–§6.

---

## 3. System Architecture

### 3.1 Component decomposition (VP-1 … VP-9)

```text
Raw RGB Stream (x_t ∈ [0,1]^{H×W×C}, τ_t ns)
  │
[VP-1] Stream Ingest & Quality Gate
  │  Validate dims, finiteness, monotonic τ_t, gap Δt_t; emit AbstainReason on failure
  ▼
[VP-2] Bounded Temporal Ring Buffer  (raw [0,1] f32 frames + timestamps, capacity B_ring)
  │  Stores-and-forwards each frame; retains recent raw frames for 1-step replay /
  │  contrastive calibration (the predictive path uses cached h_{t-1}, see §4.3)
  ▼
[VP-3] Divisive Contrast Normalization (DCN)  — global per-channel standardization
  │  x̃_t = (x_t − μ_c) / sqrt(σ²_c + ε0)   (output in R, unbounded)
  ▼
[VP-4] Online Predictive Linear Encoder  — h_t = L2( (W u_t − μ_W)/sqrt(σ²_W+ε0) )
  │  u_t: per-patch mean+var summary (M-dim); W ∈ R^{D×M}; diagonal predictor p_t
  ▼
[VP-5] EMA Vector Quantizer & Codebook Manager  — z_t ∈ {0,…,V−1}
  │  Nearest prototype + distance-margin hysteresis + (pre-READY only) dead-code recycle
  ▼
[VP-6] Bounded-Degree Dirichlet Markov Predictor  — P̂(z_t | z_{t-1}) over V+1 tokens
  │  Bounded-degree tracked weights + explicit residual mass + uniform escape α0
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

| Symbol | Meaning | Value (v0) | Units / domain |
|---|---|---|---|
| `t` | Stream frame index | `0…T−1` | integer |
| `τ_t` | Frame timestamp | non-decreasing | ns |
| `H=W=64, C=3` | Frame height, width, channels | — | px |
| `P = H·W` | Pixel count | 4096 | — |
| `p_patch = 8` | Patch side (non-overlapping) | — | px |
| `G = (H/p)·(W/p)` | Patch count | 64 | — |
| `6` | Per-patch summary dim (3 means + 3 variances) | — | — |
| `M = 6·G` | Summary descriptor dim | 384 | — |
| `D` | Representation dim | 32 | — |
| `V` | Active codebook size (internal slots) | 64 | — |
| `N_O = V+1` | Public observation cardinality (incl. `ABSTAIN`) | 65 | — |
| `W ∈ R^{D×M}` | Encoder weight | learned | ‖W‖_F ≤ W_max |
| `p ∈ R^D` | Diagonal temporal predictor | learned | `[-1,1]^D` |
| `ε0 = 1e-4` | Numerical stabilizer (all divisions floored) | — | — |
| `β_w = 0.999` | Welford standardization EMA decay | — | — |
| `λ_w = 1e-4` | Weight-decay coefficient | — | — |
| `norm_floor = 1e-3` | L2-norm floor below which frame is `BelowNormFloor` | — | — |
| `W_max = 10` | Encoder F-norm projection radius | — | — |
| `η_p = 0.01` | Predictor learning rate | — | per update |
| `η_W = 0.005` | Encoder learning rate | — | per update |
| `η_0 = 0.01` | Base LR; phase annealing referenced as multiples of `η_0` | — | — |
| `γ = 0.99` | EMA codebook decay | — | — |
| `n_dead = 1e-3` | Dead-code EMA-mass threshold (pre-READY only) | — | — |
| `δ_h = 0.05` | VQ distance-margin hysteresis | — | — |
| `k_max = 8` | Markov tracked-transition degree (invariant `k_max < V+1`) | — | — |
| `α0 = 0.1` | Dirichlet pseudo-count (escape mass) | — | — |
| `λ = 0.999` | Markov forgetting factor, **strictly `∈ (0,1)`** | — | — |
| `s_floor = ln(V+1) ≈ 4.17` | Uniform-surprisal sentinel (no context) | — | nats |
| `s_max = ln(1/(α0(1−λ)) + (V+1)) ≈ 9.22` | Surprisal upper bound (constant for `λ<1`) | — | nats |
| `B_ring = 16` | Ring-buffer capacity (raw f32 frames + metadata) | — | frames |
| `B_cap = 200` | LIG token-bucket capacity | — | tokens |
| `ρ* = 0.25` | LIG target admission rate | — | per valid frame |
| `η_τ = 0.01` | Dual-ascent threshold step | — | per valid frame |
| `τ_min=0.05, τ_max=0.95` | Threshold clip bounds | — | — |
| `β_c = 0.95` | Persistence EMA decay | — | — |
| `w_s=0.35, w_r=0.25, w_I=0.15, w_c=0.25` | LIG weights (`w_s+w_r+w_I+w_c = 1`) | — | — |
| `W_win = 2000` | Sliding window for admission-rate calibration | — | valid frames |
| `Δt_max = 500 ms` | Max frame gap before context reset | — | — |
| `N_stream = 18000` | Fixture stream length per seed (70/30 split) | — | frames |

The **consistency rule** (no tunable parameter): `consistent_t ≡ (z_t = z_{t−1}) ∨ (s_t ≤ 0.5·s_max)`.

**Canonical feature map (resolves B3).** After VP-3 DCN produces `x̃_t ∈ R^{H×W×C}` (standardized values; *not* confined to `[0,1]`):
- Partition into `G=64` non-overlapping `8×8` patches in row-major order. No overlap, no boundary padding (frame divisible by 8).
- Per patch `g`: channel means `μ_{g,c} = mean_{px∈g} x̃_{px,c}` and variances `σ²_{g,c} = var_{px∈g} x̃_{px,c}` for `c∈{0,1,2}`.
- Patch summary `s_g = [μ_{g,0}, μ_{g,1}, μ_{g,2}, σ²_{g,0}, σ²_{g,1}, σ²_{g,2}] ∈ R^6`.
- **`u_t = concat_{g=0..G−1} s_g ∈ R^{6G} = R^{384}`** — the single canonical descriptor. The encoder is `W ∈ R^{D×M} = R^{32×384}`. There is exactly one descriptor definition; no separate "global/quadrant" composition exists in v0.
- Flattening order: patch-major outer (row-major patches), channel-inner within `[mean₀,mean₁,mean₂,var₀,var₁,var₂]`. Storage: row-major `f64` throughout except ring-buffer frames (`f32`).

### 4.2 Divisive Contrast Normalization — VP-3 (DCN)

Per channel `c`, `μ_c = mean x_{t,·,c}`, `σ²_c = var x_{t,·,c}`:

$$ \tilde{x}_{t,i,c} = \frac{x_{t,i,c} - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon_0}} $$

The output lives in `R` (values may be negative or exceed 1); well-definedness follows from the `ε0 > 0` floor in the denominator.

**Lemma 1 (Affine lighting invariance).** For any gain `a_c>0` and offset `b_c` applied uniformly to channel `c` (`x'_{i,c}=a_c x_{i,c}+b_c`), with `σ_c>0`, `lim_{ε0→0} x̃'_{i,c} = x̃_{i,c}` identically.

*Proof.* `μ' = a_c μ + b_c`, `σ'² = a_c² σ_c²`; substituting, `x̃' = a_c(x−μ)/sqrt(a_c²σ² + ε0) = (x−μ)/sqrt(σ² + ε0/a_c²) → (x−μ)/sqrt(σ²)` as `ε0→0`. ∎

### 4.3 Online Predictive Linear Encoder — VP-4 (resolves B1)

**Forward pass — exact operation order per frame:**

1. Raw projection with current weights: `z_raw_t = W_t u_t ∈ R^D`.
2. Standardize with the **current (pre-update)** Welford statistics: `ẑ_t = (z_raw_t − μ_{W,t}) / sqrt(σ²_{W,t} + ε0)` (element-wise).
3. L2 projection: `h_t = ẑ_t / max(‖ẑ_t‖_2, ε0)`.
4. If `‖ẑ_t‖_2 < norm_floor`: the frame is a `BelowNormFloor` abstention — structurally valid, `token = ABSTAIN`, and it takes no further part in learning this step. Otherwise VP-5 assigns `z_t`.
5. The Welford statistics `μ_W, σ²_W` are updated with `z_raw_t` on **every structurally valid frame** (standardization is an inference-path statistic, independent of gate admission); they initialize at zero, so early frames produce large-but-finite `ẑ_t` (covered by the Corollary below).
6. If the LIG admits frame `t` (`g_t = 1`): update `p`, then `W` (with projection), per the updates below.

**`h_{t−1}` provenance (exact):** `h_{t−1}` denotes the representation **cached** from the previous frame's forward pass (computed at `t−1` with then-current parameters, stored as `D` f64 values by the pipeline). It is never recomputed from ring-buffer contents — replaying a stored raw frame through the *updated* encoder would yield a different, inconsistent target. The ring buffer (VP-2) exists for bounded raw-frame replay/auxiliary calibration, not for the predictive path.

**Objectives and updates — exact, with all detaching explicit (resolves B1).** The predictive residual is viewed from two sides, each side detaching the other (prevents oscillation; no hidden Jacobians):

- **Encoder sub-objective.** Map the detached target back to raw projection space:
  `ŷ_t = μ_{W,t} + sqrt(σ²_{W,t} + ε0) ⊙ sg(p_t ⊙ h_{t−1})`,
  where `sg(·)` is stop-gradient and the statistics are treated as constants. The encoder optimizes

  $$ \mathcal{L}^W_t = \tfrac12 \big\| z_{raw,t} - \hat{y}_t \big\|_2^2 + \tfrac{\lambda_w}{2}\|W_t\|_F^2, $$

  for which the gradient is **exact**: `∂L^W_t/∂W = e^raw_t u_t^T + λ_w W_t` with `e^raw_t = z_raw_t − ŷ_t`. The implemented update is exact projected gradient descent:

  $$ W_{t+1} = \Pi_{F,max}\!\big( (1-\eta_W\lambda_w) W_t - \eta_W\, e^{raw}_t\, u_t^\top \big),\quad \Pi_{F,max}(X) = X \cdot \min\!\big(1, W_{max}/\|X\|_F\big). $$

  *Equivalence note:* `e^raw_t = sqrt(σ²_{W,t} + ε0) ⊙ e^W_t` with `e^W_t = ẑ_t − sg(p_t⊙h_{t−1})`; the same update therefore coincides with per-coordinate normalized gradient descent on the standardized-space objective `½‖ẑ_t − sg(p⊙h_{t−1})‖²`, the positive per-coordinate scale being absorbed into the effective step size. Both forms are stated so the implemented arithmetic is unambiguous.

- **Predictor sub-objective.** `L^p_t = ½‖p_t ⊙ h_{t−1} − sg(h_t)‖²`; exact gradient `∂L^p_t/∂p = e_t ⊙ h_{t−1}` with `e_t = p_t ⊙ h_{t−1} − sg(h_t)`:

  $$ p_{t+1} = \mathrm{clip}\!\left(p_t - \eta_p\, e_t \odot h_{t-1},\ [-1,1]^D\right). $$

**Lemma 2 (Bounded, well-defined output).**
(i) If `‖ẑ_t‖_2 ≥ norm_floor`, then `‖h_t‖_2 = 1` exactly (unit sphere) and `h_t` is well-defined. (ii) If `‖ẑ_t‖_2 < norm_floor` the frame is a `BelowNormFloor` abstention and excluded from learning. (iii) No claim of `Var(h_{t,d})=1` or of collapse-resistance is made; running standardization does not enforce unit marginal variance (that would require batch z-scoring). For a static valid scene `h_t` is a *constant* unit vector, and `ẑ_t → 0` as the statistics absorb the constant, so a long-static scene deterministically decays to a stable `BelowNormFloor`/`ABSTAIN` state (bounded, intended behavior — nothing left to learn).

*Proof.* (i) `norm_floor = 1e-3 > ε0 = 1e-4`, so for `‖ẑ‖ ≥ norm_floor` the denominator `max(‖ẑ‖, ε0) = ‖ẑ‖` and `‖h‖ = ‖ẑ‖/‖ẑ‖ = 1`. (ii) By the step-4 rule. (iii) Direct from the EMA definition; the static-scene limit follows since `μ_{W,d} → z_{raw,d}` geometrically (rate `β_w`) and `σ²_{W,d} → 0`, giving `‖ẑ_t‖ → 0`. ∎

**Lemma 2′ (`W` boundedness by projection — proven).** If `‖W_0‖_F ≤ W_max` and every update is followed by `Π_{F,max}`, then `‖W_t‖_F ≤ W_max` for all `t`.

*Proof.* `Π_{F,max}` maps its argument onto the closed ball `{‖W‖_F ≤ W_max}` (for `‖X‖_F ≤ W_max` it is the identity; otherwise it rescales to the boundary). After projection, every iterate lies in the ball; induction from `W_0` in the ball. ∎

**Lemma 4 (Bounded canonical features — proven).** For `x ∈ [0,1]^{H×W×C}` and DCN output `x̃`: `|x̃_{i,c}| ≤ 1/sqrt(ε0)` (since `|x−μ_c| ≤ 1` and `sqrt(σ²_c+ε0) ≥ sqrt(ε0)`). Hence per-patch means satisfy `|μ_{g,c}| ≤ 1/sqrt(ε0)`, per-patch variances satisfy `σ²_{g,c} ≤ 1/ε0` (values confined to an interval of length `2/sqrt(ε0)`), every entry of `u_t` is bounded by `1/ε0`, and

$$ \|u_t\|_2 \le \tfrac{\sqrt{M}}{\varepsilon_0} \;(\text{v0: } \approx 1.96\cdot 10^5). \qquad\blacksquare $$

**Corollary (All pipeline quantities finite — proven).** Assume every frame passes VP-1 (finite pixels in `[0,1]`). Then for all `t`: (i) `‖u_t‖_2 ≤ sqrt(M)/ε0` (Lemma 4); (ii) `|z_{raw,d}| ≤ W_max·sqrt(M)/ε0` (operator norm of `W` under Lemma 2′); (iii) `|μ_{W,d}| ≤ W_max·sqrt(M)/ε0` (EMA of bounded values); (iv) `σ²_{W,d} ≤ (2·W_max·sqrt(M)/ε0)²`; (v) `‖e^raw_t‖_2 ≤ 4·W_max·sqrt(M)/ε0 + sqrt(ε0)` (from `‖z_raw‖ ≤ W_max‖u‖`, `‖μ_W‖ ≤ W_max‖u‖`, `sqrt(max σ²_{W,d}² + ε0) ≤ 2·W_max·sqrt(M)/ε0 + sqrt(ε0)`, `‖p⊙h_{t−1}‖ ≤ 1` by the `[-1,1]` clip and `‖h_{t−1}‖=1`); (vi) `‖h_t‖_2 ∈ {1} ∪ [0, norm_floor)` (Lemma 2); (vii) `‖c_k‖_2 ≤ 1` (Proposition 1); (viii) `s_t ∈ [0, s_max] ∪ {s_floor}` (Lemma 3). Every division in the pipeline has an `ε0 > 0` floor, so no NaN/Inf can be produced from valid input and all emitted event fields are finite.

**Invariant (proven).** `‖p_t‖_∞ ≤ 1` for all `t` (the clip maps `[-1,1]^D` into itself and initialization is within it).

**Engineering hypotheses (not proved; monitored):** that the learned `W`, `p`, and EMA-VQ converge to a *useful* tokenizer is an empirical claim verified by HQ-3/HQ-4/HQ-5; `‖W_t‖_F`, codebook utilization, and held-out surprisal are monitored, and regression flags the upgrade path (§10).

### 4.4 EMA Vector Quantizer & Codebook Manager — VP-5

Code **assignment** `z_t` is computed for every valid non-abstaining frame; parameter updates occur only for admitted frames. Given `h_t` (unit norm), candidate code `z^cand_t = argmin_k ‖h_t − c_k‖²` (lowest index breaks ties — deterministic). Distance-margin hysteresis with `δ_h`: retain the **last active assignment** `z_ref` (the most recent non-`ABSTAIN` token) if `‖h_t − c_{z_ref}‖² ≤ ‖h_t − c_{z^cand_t}‖² + δ_h`, else `z_t = z^cand_t`.

When the LIG admits frame `t` (`g_t=1`), update the selected prototype by EMA with decay `γ`:

$$ n_{z_t} \leftarrow \gamma n_{z_t} + (1-\gamma),\quad m_{z_t} \leftarrow \gamma m_{z_t} + (1-\gamma) h_t,\quad c_{z_t} \leftarrow m_{z_t}/\max(n_{z_t},\varepsilon_0). $$

**Dead-code recycling (pre-`READY` only; disabled post-`READY`, see §5).** If `n_k < n_dead` after warm-up and the system is pre-`READY`, re-initialize `c_k` to the `h_t` of the highest-residual admitted frame and reset `n_k = 1−γ`.

**Proposition 1 (Bounded codebook norms).** If `‖h_t‖_2 ≤ 1` for all `t` and `‖c_k^{(0)}‖_2 ≤ 1`, then `‖c_k^{(t)}‖_2 ≤ 1` for all `k,t`.

*Proof.* `c_k^{(t+1)}` is a convex combination of `c_k^{(t)}` and `h_t`, both in the unit ball `B^D`, which is convex. ∎

### 4.5 Bounded-Degree Dirichlet Markov Predictor — VP-6 (resolves B2)

State space `S = {0,…,V}` (size `V+1`; index `V` = `ABSTAIN`). For each source `i`, maintain a **tracked** map `w_{i,j} ≥ 0` for `j ∈ tracked_i ⊆ S` plus an explicit **residual mass** `ρ_i ≥ 0` spread uniformly over all untracked destinations. Define `W_i = Σ_{j∈tracked_i} w_{i,j}`. The predictive distribution over **all** `V+1` destinations is:

$$ \hat{P}(j \mid i) = \frac{w_{i,j} + \alpha_0}{Z_i}\ \ (j\in tracked_i),\qquad \hat{P}(j\mid i) = \frac{\rho_i/(V+1-|tracked_i|) + \alpha_0}{Z_i}\ \ (j\notin tracked_i) $$

with normalizer `Z_i = W_i + \rho_i + (V+1)\alpha_0`.

**Invariant (proven, by induction).** `|tracked_i| ≤ k_max < V+1` at all times: entries are added only when `|tracked_i| < k_max` (update rule below) and no operation adds entries otherwise; hence the untracked denominator `V+1−|tracked_i|` is always positive. Because `k_max = 8` is fixed and no removal operation exists, memory is `O(V·k_max)` and **no eviction step exists to break normalization**: a destination, once tracked, remains tracked with geometrically decayed weight; when its weight underflows to ~0 it receives `α_0` mass — the same mass an untracked destination receives — so sticky tracking is harmless and the distribution stays exact.

**Normalization identity (proves Σ_j P̂(j|i)=1 for every tracked-set state, after decay and increment in any order):**

$$ \sum_j \hat{P}(j\mid i) = \frac{W_i + |tracked_i|\alpha_0 + \rho_i + (V+1-|tracked_i|)\alpha_0}{Z_i} = \frac{W_i+\rho_i+(V+1)\alpha_0}{Z_i} = 1. $$

**Update on observing transition `i→j` (order: decay, then increment; initial values all zero):**
- **Decay:** `w_{i,j'} ← λ w_{i,j'}` for all tracked `j'`; `ρ_i ← λ ρ_i`; `W_i ← λ W_i` (`λ ∈ (0,1)`).
- **Increment:** if `j ∈ tracked_i`, `w_{i,j} ← w_{i,j}+1` and `W_i ← W_i+1`. Else if `|tracked_i| < k_max`, add `j` with `w_{i,j}=1` and `W_i ← W_i+1`. Else (degree full, `j` unseen): `ρ_i ← ρ_i + 1`.

Fresh state: all `w, ρ` zero and all `tracked_i` empty ⇒ `Z_i = (V+1)α_0` and `P̂` uniform — the correct no-evidence prior.

**Lemma 3 (Strict positivity & finite surprisal).** For `λ ∈ (0,1)`, the total tracked+residual mass `M_i = W_i + ρ_i` satisfies `M_i^{(t+1)} ≤ λ M_i^{(t)} + 1` (decay multiplies all mass by `λ`; the increment adds exactly 1), so `M_i ≤ 1/(1−λ)` from zero start. Hence `Z_i ≤ 1/(1−λ) + (V+1)α_0` and

$$ \hat{P}(j\mid i) \ge \frac{\alpha_0}{1/(1-\lambda) + (V+1)\alpha_0} > 0,\quad s_t = -\ln\hat{P}(z_t\mid z_{t-1}) \le s_{\max} = \ln\!\Big(\tfrac{1}{\alpha_0(1-\lambda)} + (V+1)\Big). $$

For `λ = 1` (no forgetting), `M_i(t) ≤ t+1`, giving `P̂(j|i) ≥ α_0/((t+1)+(V+1)α_0) > 0` at every finite `t` (finite per step, not constant-bounded). The v0 configuration uses `λ = 0.999 < 1`, so `s_max ≈ 9.22` nats is the constant bound.

*Proof.* The decay-increment recurrence is a linear contraction with additive forcing `1`; the positivity bound follows from `α_0 > 0` and the normalizer bound. ∎

**Interaction with token lifecycle (§5).** Rows for retired sources persist and decay (the Lemma 3 bound still applies); retired destinations are never emitted post-`READY`, so no probability mass is consumed by unreachable tokens; on `VISION_RESET` all Markov tables are cleared to the fresh state above.

### 4.6 Surprisal, Residual, and Epistemic Gain — VP-7

- **Surprisal:** `s_t = −ln P̂(z_t | z_{t−1}) ∈ [0, s_max]`, or `s_floor = ln(V+1) ≈ 4.17` nats when no valid context exists (§4.7).
- **Prediction residual:** `r_t = ‖h_t − p_t⊙h_{t−1}‖_2 ∈ [0, 2]` (both vectors have norm ≤ 1).
- **Standardized residual:** `u_t^res = max(0, (r_t − μ_{r,t})/sqrt(σ²_{r,t}+ε0))` via Welford (updated on every structurally valid frame, as in §4.3 step 5).
- **Epistemic uncertainty:** `I_t = 1/(N_{z_{t−1}}+1) ∈ (0,1]`, where `N_{z_{t−1}}` counts prior admissions with source `z_{t−1}`; high when `z_{t−1}` is rarely observed, → 0 as evidence accumulates.

### 4.7 Edge-case and adversarial-input table (resolves B2.3; every emitted event is finite)

`valid` denotes **structural** validity (VP-1 passed). Two abstention flavors exist and are distinguished by `abstain_reason`: *invalid frames* (`valid=false`: corrupt/dimension/NaN/gap) and *representation abstentions* (`valid=true`, `token=ABSTAIN`: `BelowNormFloor`, `NotReady`, `ResetHold`).

| Condition | `valid` | `token` | `surprisal` | `admitted` | Notes |
|---|---|---|---|---|---|
| Normal valid frame | true | `z_t` | `−ln P̂(z_t|z_{t−1}) ∈ [0,s_max]` | per LIG | standard path |
| `t=0` / no prior valid token / post-gap reset | true | `z_t` | `s_floor ≈ 4.17` | per LIG (no Markov update) | no transition to learn |
| Unseen context / zero-count source `i` | true | `z_t` | `ln(V+1) = s_floor` (uniform) | per LIG | `W_i=ρ_i=0` ⇒ uniform |
| `ABSTAIN` as source or destination | true | per formula (index `V`) | finite by Lemma 3 | per LIG | tracked like any token |
| Invalid / corrupt / NaN / dim mismatch | **false** | `ABSTAIN` | `s_floor` (record finite) | **false** | `abstain_reason` set; no updates of any kind |
| Frame gap `Δt_t > Δt_max` | **false** | `ABSTAIN` | `s_floor` | **false** | temporal context reset; `FrameGapExceeded` |
| Non-monotonic `τ_t` (`τ_t < τ_{t−1}`) | **false** | `ABSTAIN` | `s_floor` | **false** | treated as corrupt; context reset |
| Duplicate/equal timestamps | true | `z_t` | normal | per LIG | monotonicity is non-strict |
| `BelowNormFloor` (blank/static/zero-norm) | true | `ABSTAIN` | `s_floor` | **false** (reason blocks admission) | representation abstention; stats still update |
| Long-static scene (repeated frames) | true | `ABSTAIN` after decay | `s_floor` | false | deterministic stable state (Lemma 2(iii)); bounded |
| Extreme gain/contrast (`x' = a·x+b`) | true | `z_t` | finite | per LIG | DCN invariance (Lemma 1) up to `ε0` |
| Noise burst (adversarial) | true | varies | finite | **bounded by Theorem 1** | admission ≤ `B_cap + ρ*·t` |
| Vocabulary saturation (all codes committed) | true | nearest active code | finite | per LIG | coarser quantization, never a meaning change (§5) |
| Duplicate patches (identical `s_g`) | true | `z_t` | finite | per LIG | `u_t` simply has repeated blocks; no special path |

All `surprisal`, `gate_score`, `residual_z`, and `epistemic_uncertainty` fields are finite by the Corollary of §4.3 and Lemma 3.

### 4.8 Learning Input Gate — VP-8 (resolves B5)

**Persistence factor (used in the score):** `c_t = β_c·c_{t−1} + (1−β_c)·1[valid_t ∧ consistent_t]`, where `consistent_t = (z_t = z_{t−1}) ∨ (s_t ≤ 0.5·s_max)`. It encodes temporal consistency (prior-token match or a low-surprise transition) and enters the gate score with weight `w_c`.

**Gate score (all four defined variables used):**

$$ \phi_t = w_s \frac{s_t}{s_{\max}} + w_r \tanh(u_t^{res}) + w_I I_t + w_c\, c_t, \qquad w_s+w_r+w_I+w_c = 1. $$

**Exact per-frame operation order (pseudocode):**

```
# inputs: valid_t, abstain_t (token==ABSTAIN), s_t, u_res_t, I_t, z_t, z_{t-1}, c_{t-1}, τ_t, b_t
b_prime ← min(B_cap, b_t + ρ*)                       # 1. refill (capped)
sn      ← s_t / s_max                                #    normalized surprisal
c_t     ← β_c·c_{t-1} + (1−β_c)·1[valid_t ∧ ((z_t=z_{t-1}) ∨ (s_t ≤ 0.5·s_max))]
φ_t     ← w_s·sn + w_r·tanh(u_res_t) + w_I·I_t + w_c·c_t
admit   ← valid_t ∧ (z_t ≠ ABSTAIN) ∧ (φ_t ≥ τ_t) ∧ (b_prime ≥ 1)   # 2. admission test
g_t     ← admit ? 1 : 0
b_{t+1} ← b_prime − g_t                             # 3. consume
if g_t = 1:                                          # 4. learning updates (VP-4..VP-6)
    update p, then W (with projection), codebook EMA, Markov counts
else:
    no learning update
if valid_t:                                          # 5. dual-ascent, valid frames only
    τ_{t+1} ← clip(τ_t + η_τ·(g_t − ρ*), [τ_min, τ_max])
else:
    τ_{t+1} ← τ_t                                    #    invalid frames do not bias τ
```

Invalid frames (`valid=false`) and representation abstentions (`z_t = ABSTAIN`) are never admitted; the bucket still refills (capped) on every frame; `τ` updates only on structurally valid frames (so corrupt/gap stretches cannot drag the threshold toward `τ_min`; `BelowNormFloor` frames do update `τ` with `g_t=0`, but can never be admitted because `z_t = ABSTAIN` blocks step 2). **Initial gate state:** `b_0 = B_cap`, `τ_0 = τ_min`, `c_0 = 0` (fractional bucket levels are permitted; admission consumes exactly 1).

**Theorem 1 (Token-bucket bounded work / anti-flooding — LIG-active regime).** Whenever the admission test of the pseudocode governs `g_t` (V2-calibrated onward, including all of V3), total admitted updates satisfy `A_T = Σ_{t<T} g_t ≤ B_cap + ρ*·T`.

*Proof.* Let `b_t` be the bucket after frame `t` and `A_t = Σ_{k<t} g_k`. From the pseudocode, `b_{t+1} + A_{t+1} = min(B_cap, b_t+ρ*) − g_t + A_t + g_t = min(B_cap, b_t+ρ*) + A_t ≤ b_t + ρ* + A_t`. By induction, `b_t + A_t ≤ b_0 + ρ*·t`. Since `b_t ≥ 0` (admission requires `b_prime ≥ 1` before consuming 1) and `b_0 ≤ B_cap`, `A_T ≤ B_cap + ρ*·T`. The bound holds for **any** frame stream, including adversarial noise bursts, and all allowed `B_cap, ρ*, τ`. ∎

**Bypass regime (V0/V1, and V2 before τ activation).** The gate runs in bypass: `g_t := 1[valid_t ∧ z_t ≠ ABSTAIN]`, bucket not consumed. Then `A_T = #\{valid, non-abstaining\} ≤ T` — the trivial linear bound; Theorem 2 (§6) is unaffected. Theorem 1 is asserted only for the LIG-active regime, where the bucket governs.

**Dual-ascent threshold — engineering hypothesis (not proved; labelled empirical).** The recurrence `τ_{t+1} = clip(τ_t + η_τ(g_t−ρ*), …)` drives `τ_t` toward the `ρ*`-quantile of `φ_t` over valid, non-abstaining frames: raising `τ` lowers `E[g_t] = P(φ_t ≥ τ_t ∧ z_t ≠ ABSTAIN)`, so the mean drift `η_τ(E[g_t] − ρ*)` vanishes near `τ*` with `P(φ_t ≥ τ* | valid) ≈ ρ*`. Consequently the **empirical admission rate among valid non-abstaining frames** tracks `ρ*` up to sampling error. This is a *stochastic-adaptation* claim, not a convergence proof.
- **Metric:** sliding-window admission rate `ρ̂_t` over `W_win = 2000` valid non-abstaining frames.
- **Acceptance:** after V2 calibration, `ρ̂_t ∈ [0.5ρ*, 1.5ρ*]`; and on a **static-frame control**, `ρ̂_t` decays to `≤ ρ*` (no spurious admission).
- If the band is not met, `η_τ` or `ρ*` is recalibrated (still adaptive, never a hard-coded rule).

**Gate state across phases (resolves B5.5):** V0/V1 — bypass, `τ` unused, `c_t` still updated; V2 — `τ` active and adapting, `ρ*`/`η_τ` fixed, encoder LR annealed; V3 — `τ` frozen at the calibrated value, bucket active. `b_t`, `τ_t`, `c_t` are part of the persisted state (§7.3, WP-13).

---

## 5. Token Identity Lifecycle (resolves B4)

### 5.1 Two-level ID scheme

- **Internal code slot** `k ∈ {0,…,V−1}`: indexes learned prototype `c_k` and its EMA state.
- **Public observation ID (POID)** `o_t ∈ {0,…,N_O−1}`, `N_O=V+1=65`: the value consumed by `active_inference` (`FactoredSpace`/`Observation`). For an active code `k`, `POID = k`; `ABSTAIN` is `POID = V`.
- **Generation** `g_k`: incremented only on an explicit `VISION_RESET`.

### 5.2 Lifecycle rules (no silent semantic reuse)

1. **Pre-`READY` (V0/V1 phases):** the codebook is built via streaming k-means++ seeding and EMA-VQ; codes may be recycled (dead-code rule, §4.4). Active inference does **not** yet consume tokens, so no inconsistency arises.
2. **At `READY`:** the POID↔internal-slot mapping is frozen; `o_t = z_t` for active codes; **dead-code recycling is disabled**; dormant codes retain identity but are never assigned (new patterns map to the nearest active code).
3. **Normal operation:** no POID ever changes meaning. Saturation (all `V` codes committed) maps new patterns to the nearest active code via the VQ nearest-neighbor rule — coarser quantization, never a meaning change.
4. **Retirement:** a code may be *retired* (never emitted) but its POID is **never** reused; `N_O` stays fixed so `FactoredSpace` dimensions never change silently. Markov rows of retired codes persist and decay (§4.5).
5. **Explicit reset:** the only way a POID changes meaning is a counted, logged `VISION_RESET` event (`version` bumps, host notified). The host (not perception) resets vision-dependent model state via the host API (§8.3). Perception never writes `A`/`B`/`C`/`D`/`E`.

**Guarantee (replaces silent reuse).** "0 old IDs change meaning during normal operation; reset events are explicit and counted." Verified by **HQ-7** (§2, §9.5).

---

## 6. Complexity Analysis (no quadratic bottleneck — Theorem 2)

| Component | Time/frame | Total (`T`) | Memory (space) | v0 numeric |
|---|---|---|---|---|
| **VP-1** Ingest & quality | `O(P)` | `O(T·P)` | `O(1)` | — |
| **VP-2** Ring buffer | `O(P)` | `O(T·P)` | `O(B_ring·(P·C·4 + 16))` B | 16·(49152+16) ≈ 0.79 MB |
| **VP-3** DCN | `O(P)` | `O(T·P)` | `O(P·C·4)` B | ≈ 48 KB |
| **VP-4** Encoder | `O(P + D·M)` | `O(T(P+D·M))` | `O(D·M + D)` | 32·384·8 ≈ 98 KB |
| **VP-5** EMA-VQ | `O(V·D)` | `O(T·V·D)` | `O(V·D)` | 64·32·8 ≈ 16 KB |
| **VP-6** Markov | `O(k_max)` | `O(T·k_max)` | `O(V·k_max)` | 65·8·16 ≈ 8 KB |
| **VP-7** Stats | `O(D + k_max)` | `O(T(D+k_max))` | `O(D)` | < 1 KB |
| **VP-8** LIG | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **VP-9** Adapter | `O(1)` | `O(T)` | `O(1)` | < 1 KB |
| **Persistence (WP-13)** | `O(V·D + D·M + V·k_max)` per save (transient) | — | ≈ 0.15 MB during save | not resident |
| **Total** | **`O(P + D·M + V·D)`** | **`O(T(P + D·M + V·D))`** | **`O(B_ring·P + D·M + V·D + V·k_max)`** | **≈ 1.0 MB resident** |

The operation-count budget (HQ-6) is consistent with these rows: ≈12k (ingest) + ≈50k (DCN + patch summaries) + ≈12k (`W u_t`) + ≈2k (VQ) + `O(k_max)` (Markov) + `O(1)` (gate) ≈ `8·10^4` operations per frame, under the `2.5·10^5` budget with margin for the `p`-update and Welford passes.

**Theorem 2 (No quadratic bottleneck).** Total runtime and peak resident memory contain no `O(T²)`, `O(P²)`, `O(G²)`, `O(D²)`, `O(V²)`, or `O(k_max²)` term. With fixed architectural constants, runtime is `O(T)` and resident memory is `O(1)`.

*Proof.* By inspection of every row: no pairwise pixel/patch/token attention, no Gram/covariance matrix, no full-history sort, no all-pairs affinity. The Markov table stores `≤ k_max` destinations per source (`O(V·k_max)`, no eviction scans). Seeding (§7.1) uses streaming k-means++ over incoming frames with `O(V)` nearest-distance tracking and `O(V·D)` code storage. Persistence is a bounded one-shot serialization per save, not accumulated per frame. The fixture generator (WP-14) is `O(T·P)` per stream and streams frames on the fly without materializing the full stream. ∎

---

## 7. First Vision-Learning Sequence V0–V3 (resolves B7)

### 7.1 Seeding without a large buffer (resolves the B_ring/V seeding contradiction)

The ring buffer (`B_ring=16`) is for 1-step replay only; it is **not** the seed source. Seeding uses **streaming k-means++ over incoming frames** with a bounded accumulator: start with one code = first valid non-abstaining frame's `h`; for each subsequent such frame, spawn a new code (= that frame's `h`) with probability proportional to its squared distance to the nearest existing code (drawn from the run's seeded SplitMix64 stream); stop at `V` codes. Memory = `O(V·D)` (codebook) + `O(V)` (nearest-distance tracking); **no large buffer is required**. Bounded and deterministic per seed.

### 7.2 Phase table

Stream assumptions for all phases: nominal 10–20 Hz with `Δt_t ≤ Δt_max` enforced by VP-1; **phase frame caps count structurally valid frames only**; if no valid frame arrives for 60 s of wall-clock time in any phase, the pipeline emits `DEGRADED` and holds state (no unbounded hang).

| Phase | Goal | Active updates | Frozen | LIG state | Entry | Exit criterion (cap) | On cap-not-met | Output |
|---|---|---|---|---|---|---|---|---|
| **V0 Seed** | Build `V` distinct codes via streaming k-means++ | Code spawning (§7.1) only | All else | **bypass** (`g=1[valid∧¬abstain]`) | stream start | `V` codes exist OR 300 valid frames | extend to 600, then force-stop with `DEGRADED` | seeded codebook |
| **V1 Emerge** | EMA-VQ + encoder/predictor learning | `W`, `p`, codebook EMA, dead-code recycle | Markov, gate τ | **bypass** | V0 done | `U ≥ 0.75` and distortion plateau (≤1% Δ over trailing 500 valid frames) OR 3000 valid frames | stay, log `DEGRADED`, proceed | stable codes |
| **V2 Calibrate** | Markov predictor + dual-ascent τ calibration | Markov + LIG τ (encoder LR annealed to `0.05·η_0`) | codebook structure (recycle off) | **calibrating** (τ active, adapts to ρ*) | V1 done | `ΔS ≥ 0.35·ln(V+1)` on the trailing 1000-valid-frame window vs the uniform baseline (and vs the same window with token order shuffled) OR 3000 valid frames | stay, log `DEGRADED` | calibrated gate |
| **V3 Ready** | Consolidated low-rate learning under LIG | slow EMA (`0.05·η_0`) under LIG | — | **active** (τ frozen at calibrated value; Theorem 1 regime) | V2 done | `READY` emitted on entering V3 | — | `VisionTokenEvent` stream to child |

All phases are bounded by valid-frame caps plus the 60 s wall-clock guard; failure paths emit `DEGRADED` status and continue; no silent stall.

### 7.3 Vision-ready handshake (resolves B7.4)

`VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}`. The host polls `status()` or consumes `VisionReadyEvent{status, version}`. While `NOT_READY`/`CALIBRATING`/`DEGRADED`, the host **withholds tokens** (feeds `ABSTAIN` to active inference); events still carry `abstain_reason = NotReady` so the host can log them. On `READY`, the host begins consuming `o_t`. On `RESET`, the host resets vision-dependent model state (explicit, counted; perception never writes factors). Checkpoint/resume preserves **all** vision state per the WP-13 schema (§7.2 phases, `status`, `version`, codebook + generations, Markov tables, LIG `b/τ/c`, Welford statistics, RNG state, ring contents) so post-resume behavior is bit-identical.

---

## 8. Interface Contract (active inference & future fusion)

### 8.1 Output record: `VisionTokenEvent`

| Field | Type | Invariant |
|---|---|---|
| `frame_id` | `u64` | monotonic |
| `timestamp_ns` | `u64` | non-decreasing, = `τ_t` |
| `token_id` | `usize` | `∈ {0,…,V}`; `V`=`ABSTAIN` |
| `valid` | `bool` | structural validity (VP-1) |
| `abstain_reason` | `Option<AbstainReason>` | `None` iff token active |
| `surprisal` | `f64` | finite, `∈ [0, s_max] ∪ {s_floor}` |
| `residual_z` | `f64` | finite, `≥ 0` |
| `epistemic_uncertainty` | `f64` | finite, `∈ (0,1]` |
| `gate_score` | `f64` | finite, `∈ [0,1]` |
| `gate_threshold` | `f64` | finite, `∈ [τ_min, τ_max]` |
| `admitted_to_learning` | `bool` | `g_t` |
| `event_boundary` | `bool` | `z_t ≠ z_{t−1}` and consistency holds |
| `version` | `u64` | token-lifecycle schema version |

`AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`; `valid = false` exactly for `{CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`. `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected, found}, StreamStateInvalid}`.

### 8.2 Mapping to `active_inference` and `FactoredSpace`

- Vision exposes observation cardinality `N_O = V+1 = 65` (`V` reserved for `ABSTAIN`).
- Single-modality room: `o_t = event.token_id` satisfies `active_inference::model::Observation` (`usize`).
- Multimodal room: `FactoredSpace::new(vec![V+1, N_intero, N_proprio, N_touch])` composes modalities without altering the vision encoder.
- **Boundary guarantee:** Vision never writes `A`/`B`/`C`/`D`/`E` in `SparseGenerativeModel`, never invokes or alters the 13 frozen JSON teacher tools.

### 8.3 Host integration boundary (deferred delivery; contract defined — E2d)

The conversion of `VisionTokenEvent` → `active_inference::Observation` and its injection into the `UnifiedAgent` passive-perception/`Learner` path is a **host/runtime responsibility** (deferred to a later host increment, WP-16 in `ENGINEERING.md`). This document defines the seam: a `VisionObservationSink` trait `fn emit(&mut self, event: &VisionTokenEvent)` implemented by the host, plus the `VISION_RESET` handshake. Implementation of that seam does **not** modify the 13 tool schemas.

---

## 9. Verification Plan and Statistical Rigor (resolves Q1–Q2, cross-cutting §4)

### 9.1 Proof-vs-empirical matrix (resolves Q5)

| Claim | Status | Evidence |
|---|---|---|
| Lemma 1 affine invariance | **Proven** | §4.2 proof |
| Lemma 2 bounded/well-defined output; static-scene decay | **Proven** | §4.3 proof |
| Lemma 2′ `W` boundedness by projection | **Proven** | §4.3 (projection argument) |
| Lemma 4 bounded canonical features | **Proven** | §4.3 proof |
| Corollary: all quantities finite | **Proven** | §4.3 (composed bounds) |
| `‖p_t‖_∞ ≤ 1` invariant | **Proven** | clip |
| Proposition 1 codebook norms | **Proven** | §4.4 convex combination |
| Lemma 3 positivity/finite surprisal (`λ∈(0,1)`; `λ=1` per-step) | **Proven** | §4.5 contraction |
| Markov `|tracked_i| ≤ k_max` invariant; normalization identity | **Proven** | §4.5 induction + algebra |
| Theorem 1 token-bucket bound (LIG-active regime) | **Proven** | §4.8 proof |
| Bypass-regime work bound `A_T ≤ T` | **Proven** | §4.8 |
| Theorem 2 no quadratic bottleneck | **Proven** | §6 operation inspection |
| Tokenizer usefulness (HQ-3/4/5) | **Empirical** | held-out/control tests §9.3 |
| Dual-ascent τ tracking ρ* | **Empirical hypothesis** | §4.8 metric + control |
| W/p/VQ convergence to useful representation | **Empirical hypothesis** | monitors, §4.3 |

### 9.2 Operational transforms for HQ-1/HQ-2 (resolves Q2)

Pixel scale `[0,1]` (`byte/255`). Brightness/contrast: `x' = clamp(x·g + b, 0,1)`, `g∈[0.75,1.25]`, `b∈[−0.1,0.1]`, sampled per frame from the seeded RNG. Mild jitter: whole-frame translation `Δx,Δy∈{−1,0,1}` px (zero-padded) plus object displacement `≤2` px/frame. Noise: additive `N(0, σ²)`, `σ = 0.03` in `[0,1]` pixel units, clipped. Timing: nominal 10–20 Hz with per-frame period jitter `±10%` modeled by the fixture. **Flip-rate** = fraction of held-out frames whose emitted token differs from the token emitted for the corresponding untransformed baseline frame (`ABSTAIN` compared as a token value). Sample: `≥ 5000` held-out frames per seed; report 95% binomial CI; pass iff the CI lies within the band.

### 9.3 Held-out and control protocol (anti-fake-success, `Curriculum.md` §0)

- **Fixture stream:** `N_stream = 18000` frames per seed, generated on the fly (never materialized); **split:** first 70% (12600) for learning, last 30% (5400 ≥ 5000) held out — temporal split; 5 fixed seeds. Probe labels `Y_t` are produced by the fixture generator (WP-14) and **never** passed to the algorithm (enforced by a static input-path assertion, WP-12).
- **Controls:** (a) static frames (LIG admission rate decays to `≤ ρ*`; encoder decays to stable `ABSTAIN`); (b) shuffled frames (held-out surprisal must not beat the sequential stream); (c) nuisance-only (flip rate `≤ 0.15`); (d) adversarial noise burst (admitted updates bounded by Theorem 1).
- **MI estimator:** histogram MI with James–Stein shrinkage of `(Z_t, Y_t)` on held-out frames; decision rule `I(Z_t;Y_t) ≥ 0.60·H(Y_t)` and above the shuffled control; pass requires the rule to hold on **≥ 4 of 5 seeds** (majority across seeds, no single-seed tuning).

### 9.4 HQ-6 measurement method (resolves Q1)

- **Primary (enforced):** deterministic **operation-count** budget per frame = sum of the per-component operation counts of §6 (≈ `8·10^4` for v0 sizes); target `≤ 2.5·10^5` FLOP-equivalents. Hardware-independent, CI-enforced by a counting harness over a fixed 2000-frame fixture segment.
- **Secondary (reported, not gated):** wall-clock p99 over `≥ 2000` frames after a 50-frame warm-up on the CI runner class (`ubuntu-latest`), covering VP-1…VP-9 excluding I/O.
- **Memory:** incremental **resident data-structure footprint** = sum of the §6 space column (≈ 1.0 MB for v0; budget `≤ 4 MB`), measured as the sum of allocated component buffers; whole-process RSS (Rust runtime baseline) is explicitly excluded from the budget and not gated.

### 9.5 HQ-7 semantic-identity test (resolves B4)

Across checkpoint/resume and a saturation stress, assert: (1) every POID active across a resume boundary has **bit-identical** `c_k` and nearest-neighbor set before/after; (2) no POID that was meaningful before becomes a different cluster after resume without a `VISION_RESET`; (3) post-`READY`, the dead-code recycle path is never exercised (assertion); (4) saturation maps new patterns to the nearest active code (no new POID); (5) resume mid-phase, mid-LIG, and with a saturated codebook all reproduce the exact pre-save trajectory. All deterministic per seed.

---

## 10. Upgrade Path and Non-Claims (resolves B6)

**Explicit non-claims for v0:** no object labels, no view/translation invariance, no motion or depth reasoning, no object-centric/slot representations. The v0 layer is a low-level visual tokenizer.

**Trigger-gated upgrade (Vision v1+):** if HQ-3 fails on a majority of seeds (`I(Z_t;Y_t) < 0.60·H(Y_t)`) after V2, or behavioural probes show missing spatial discrimination, upgrade the encoder (VP-4) to a **linear-time local/hierarchical predictive-coding** or **streaming local-convolution** architecture (both `O(P)` per frame, no attention). The token interface (`VisionTokenEvent`, `N_O`, lifecycle) is unchanged, so the upgrade is localized to VP-4 and does not alter downstream contracts.

---

## 11. References

1. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: A synthesis. *Journal of Mathematical Psychology*, 99, 102447.
2. Van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30.
3. Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
4. Carandini, M., & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience*, 13(1), 51–62.
5. `active_inference/src/model/types.rs`, `active_inference/src/model/factored.rs` — `Observation`/`FactoredSpace` APIs (`nexuss0781/Soul`, `2ab2b2a`).
6. `ROADMAP.md`, `Curriculum.md`, `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md` — scope, honesty contract, runtime boundaries.
7. `src/unified/tool-catalog.json` — frozen 13-tool surface (unchanged).
