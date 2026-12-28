# Grounded Streamed Vision Perception for the Soul Active-Inference Child

**Document:** `PERCEPTION/VISION/SPEC/PAPER.md`  
**Status:** Formal design specification (source of truth; docs-only, no implementation)  
**Subordinate plan:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`  
**Repository base:** `nexuss0781/Soul` (`main` @ `2ab2b2a`)  
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` are unchanged.

---

## Abstract

This paper specifies the vision perception layer for the Soul grounded learning room: a continuous, timestamped, real-time visual stream pipeline that transforms raw camera frames into stable, discrete observation tokens and a principled learning-input gate for the existing discrete-state active-inference core (`active_inference`). All representations, discrete codes, temporal predictors, and gate thresholds are learned or statistically adapted from raw visual experience without hand-coded object labels, rule-based perception heuristics, or teacher-supplied world truth. We derive the complete mathematical formulation—divisive contrast normalization, diagonalized online predictive coding, exponential-moving-average vector quantization (EMA-VQ), bounded-degree Dirichlet Markov prediction, and a dual-controlled Learning Input Gate (LIG)—along with worst-case time and memory complexity bounds showing strict linearity in stream length $T$, frame pixels $P$, and vocabulary size $V$ (no quadratic bottlenecks). We specify the exact output contract for downstream active inference (`FactoredSpace` and `SparseGenerativeModel`) and future multimodal fusion, the initial self-supervised vision-learning curriculum prior to action learning, numerical edge-case guarantees, and a falsifiable verification protocol aligned with `Curriculum.md` §0.

---

## 1. Intent, Scope, and Boundaries

### 1.1 Fixed Intent

The intent of this specification is fixed; individual parameters and algorithmic choices may be revised if later empirical evidence falsifies them, without altering the intent:

1. **Streamed, grounded, real-time vision:** Consume continuous, timestamped RGB frames with variable frame timing, motion, lighting/contrast shifts, occlusion, and missing/noisy frames under bounded latency, bounded memory, and deterministic per-seed execution.
2. **Real learning, no rules:** Learn visual representations, discrete token codes, temporal dynamics, and input-gate thresholds from experience. No hand-coded object labels, no if-else perception rules, and no teacher-supplied world truth.
3. **First learning in perception:** Establish an autonomous initial vision-learning phase (prior to any action or reward task) in which stable discrete codes emerge before feeding the active-inference learner.
4. **Strong learning input gate:** Filter visual events entering learning using a principled, mathematically defined statistical gate that controls novelty, prediction error, epistemic gain, temporal stability, capacity, flooding, and catastrophic forgetting.
5. **Clean, exact interface:** Emit a bounded discrete observation index $o_t$ and structured metadata compatible with the existing discrete active-inference core and extensible to future modalities (interoception, proprioception, touch).

### 1.2 In Scope and Out of Scope

| In scope | Out of scope |
|---|---|
| Raw RGB frame ingest, quality checks, bounded temporal ring buffer | Audio, touch, interoception, proprioception encoder designs |
| Online learned visual representation encoder and EMA-VQ tokenizer | World simulator rules and rendering engine |
| Bounded-degree temporal token transition predictor and surprisal estimator | Teacher LLM training (SmolLM-135M) |
| Statistical Learning Input Gate (LIG) with dual-ascent rate control | Any edit to the frozen 13 JSON tool schemas (`src/unified/tool-catalog.json`) |
| Vocabulary lifecycle (emergence, utilization, dead-code recycling, eviction) | Direct writes to active-inference factors `A`, `B`, `C`, `D`, `E` |
| First vision-learning curriculum (V0 → V3) | AGI claims or autonomous authority transfer |
| Exact output contract for active inference and future multimodal fusion | Dependencies on `Perception/Text` demo crate |

### 1.3 Grounding in the Existing Repository

The repository facts constraining this design are:

- `ROADMAP.md` specifies Phase 1 Vision as RGB frames (v0: $64 \times 64$) at $10\text{–}20\text{ Hz}$ compressed into a small discrete vocabulary ($16\text{–}64$ codes), with raw frames retained only in a bounded sensory buffer for encoder learning/replay.
- `active_inference/src/engine.rs` implements a discrete-state active-inference loop consuming integer observation indices `Observation = usize` (`active_inference/src/model/types.rs`). Factors `A` (likelihood), `B` (action-conditioned transition), `C` (preference), `D` (initial prior), and `E` (habit logits) live inside `SparseGenerativeModel`. Raw pixel gradients into this core do not exist.
- `active_inference/src/model/factored.rs` provides `FactoredSpace`, which composes discrete observation modalities $O = O^{(0)} \times \dots \times O^{(G-1)}$ via row-major strides with checked cardinality overflow.
- `SPECS/UNIFIED_DESIGN.md` and `SPECS/INTERCONNECTION.md` establish that `UnifiedAgent` owns the generative model; perception must not hold `&mut` references to core factors or mutate `C`/`E` directly.
- `Curriculum.md` §0 defines the honesty contract: grounded provenance, held-out evaluation, teacher-off measurement, control conditions (shuffled/static/nuisance-only), improving model evidence, and persistence across checkpoint/resume.

---

## 2. Measurable Definition of "Human-Quality Vision Perception"

"Human-quality" is defined here strictly as six falsifiable, measurable acceptance properties (no qualitative hype):

| Property ID | Criterion | Operational Metric | v0 Target Threshold | Classification |
|---|---|---|---|---|
| **HQ-1** | **Temporal token stability** | Same-scene consecutive frame token agreement $\Pr[z_t = z_{t-1} \mid \text{static or mild jitter}]$ | $\ge 0.90$ | Empirical test |
| **HQ-2** | **Nuisance invariance** | Token flip rate under brightness ($\pm 25\%$), contrast ($\pm 25\%$), and i.i.d. sensor noise ($\sigma = 0.03$) | $\le 0.15$ | Empirical test |
| **HQ-3** | **Behavioral sensitivity** | Mutual information $I(Z_t; Y_t)$ (held-out) between discrete token $Z_t$ and true room state $Y_t$ (probe-only, never seen by encoder) vs. random/shuffled baseline | $\ge 0.60 \cdot H(Y_t)$ and significantly above shuffled control | Empirical test |
| **HQ-4** | **Codebook efficiency & diversity** | Active code utilization $U = |\{k : n_k > 0\}| / V$ and normalized entropy $H(Z_t) / \ln V$ | $U \ge 0.75$, $H(Z_t)/\ln V \ge 0.60$ | Empirical test |
| **HQ-5** | **Predictive sample efficiency** | Held-out 1-step token surprisal reduction $\Delta S = S_{\text{uniform}} - S_{\text{learned}}$ after $N_{\text{cal}} = 5000$ streamed frames | $\Delta S \ge 0.35 \ln V$ | Empirical test |
| **HQ-6** | **Bounded streaming latency & memory** | Per-frame processing time $t_{\text{frame}}$ and peak RSS memory $M_{\text{peak}}$ at $64 \times 64$, 20 Hz | $t_{\text{frame}} \le 5\text{ ms}$ (p99), $M_{\text{peak}} \le 8\text{ MB}$ | Budget + proof |

Any property not yet proven mathematically is explicitly classified above as an **Empirical test**.

---

## 3. System Architecture

### 3.1 Component Decomposition and Data Flow

```text
Raw RGB Stream (x_t, at_ns)
  │
  ▼
[C1] Stream Ingest & Quality Gate
  │  Validates dimensions, finiteness, monotonic timestamps, gap Δt_t
  │  Detects corrupt/empty/clipped frames → AbstainReason
  ▼
[C2] Bounded Temporal Ring Buffer (capacity B_ring frames)
  │  Stores recent normalized frames for 1-step predictive update & replay
  ▼
[C3] Divisive Contrast Normalization (DCN)
  │  Local gain control, luminance/contrast nuisance suppression
  ▼
[C4] Online Predictive Representation Encoder (h_t = f_W(x̃_t) ∈ ℝ^D)
  │  Strided patch flattening → learned linear projection W → L2/Welford norm
  ▼
[C5] EMA Vector Quantizer & Codebook Manager (z_t ∈ {0, ..., V-1})
  │  Nearest prototype assignment, EMA update, dead-code recycling, hysteresis
  ▼
[C6] Bounded-Degree Dirichlet Markov Predictor (P̂(z_t | z_{t-1}))
  │  Sparse top-k transitions + uniform escape mass per state
  ▼
[C7] Surprisal, Residual & Epistemic Gain Estimator
  │  Exact surprisal s_t, standardized residual e_t, uncertainty I_t
  ▼
[C8] Learning Input Gate (LIG)
  │  Statistical score g_t, persistence filter, token-bucket, dual-ascent τ_t
  ▼
[C9] Output Contract & Fusion Adapter
  │  Emits VisionTokenEvent → active_inference Observation o_t ∈ {0..V}
  │  Provides ModalityAdapter interface for future multimodal fusion
```

### 3.2 Design Alternatives Evaluated and Rejected

| Candidate Method | Role | Verdict | Reason |
|---|---|---|---|
| **Vision Transformer (ViT) / Self-Attention** | Encoder | **Rejected** | $O(N^2)$ token pairwise attention; prohibitive CPU/memory cost and high sample complexity for v0 streamed room. |
| **Deep CNN + Backprop through Time** | Encoder | **Rejected** | Unbounded gradient stability risk in online streaming without replay buffers; high latency and heavy dependencies. |
| **Full-stream PCA / Whitening (`D×D` Gram)** | Encoder | **Rejected** | Full covariance matrix inversion is $O(D^3)$ and incremental Gram updates risk quadratic cost and drift. |
| **All-pairs Affinity / Hungarian Tracking** | Identity | **Rejected** | $O(N^2)$–$O(N^3)$ pairwise matching violates the strict no-quadratic constraint. |
| **Rule-based Color/Blob Thresholding** | Encoder | **Rejected** | Hand-coded heuristics violate the real-learning requirement (§1.1.2). |
| **DCN + Online Predictive Linear Encoder + EMA-VQ + Sparse Markov** | End-to-end | **Selected** | Strictly $O(P + G\cdot D + V\cdot D)$ per frame, fully self-supervised, deterministic per seed, bounded memory, zero external ML framework dependencies. |

---

## 4. Formal Mathematics and Derivations

### 4.1 Spaces and Notation

- Stream index $t \in \{0, 1, \dots, T-1\}$ with monotonic timestamp $\tau_t \in \mathbb{N}_0$ (nanoseconds).
- Raw frame $X_t \in [0, 1]^{H \times W \times C}$ with pixel count $P = H \cdot W$ (v0: $H = W = 64, C = 3, P = 4096$).
- Strided non-overlapping patch grid: patch side $p = 8$, giving $G = (H/p)(W/p) = 64$ patches, each of dimension $m = p^2 C = 192$.
- Latent representation per patch or pooled frame: we use a **global pooled descriptor** concatenated with **spatial quadrant descriptors** ($Q = 4$ quadrants + $1$ global = $5$ regions, each projected from $m_r$ summary channels to feature vector $h_t \in \mathbb{R}^D$, v0: $D = 32$).
  - Let $M = G \cdot c_s$ be the raw compressed patch-summary dimension (mean and local variance of normalized RGB per patch: $c_s = 6$, so $M = 64 \times 6 = 384$).
- Discrete visual codebook $\mathcal{C} = \{\mathbf{c}_0, \dots, \mathbf{c}_{V-1}\} \subset \mathbb{R}^D$, v0: $V = 64$.
- Observation index exported to active inference: $o_t \in \{0, \dots, V\}$ where $o_t = V$ is the explicit `ABSTAIN` sentinel. Thus $N_O = V + 1 \le 65$.

### 4.2 Divisive Contrast Normalization (DCN)

For each channel $c$ and pixel $i = (r, j)$, let $\mu_{\text{global}, c}$ and $\sigma_{\text{global}, c}$ be the frame mean and standard deviation:

$$\tilde{X}_{t, i, c} = \frac{X_{t, i, c} - \mu_{\text{global}, c}}{\sqrt{\sigma_{\text{global}, c}^2 + \epsilon_0}}$$

with stabilizer $\epsilon_0 = 10^{-4}$ to prevent division by zero on constant/blank frames.

**Lemma 1 (Affine Lighting Invariance).** For any positive gain $a_c > 0$ and offset $b_c \in \mathbb{R}$ applied uniformly to channel $c$, $X'_{t, i, c} = a_c X_{t, i, c} + b_c$, in the limit $\epsilon_0 \to 0$ with $\sigma_{\text{global}, c} > 0$, $\tilde{X}'_{t, i, c} = \tilde{X}_{t, i, c}$ identically.

*Proof.* $\mu' = a_c \mu + b_c$ and $\sigma' = a_c \sigma$. Substituting yields $\frac{(a_c X + b_c) - (a_c \mu + b_c)}{\sqrt{a_c^2 \sigma^2 + \epsilon_0}} = \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon_0/a_c^2}} \to \tilde{X}$. $\square$

### 4.3 Online Predictive Representation Encoder

From $\tilde{X}_t$, extract the patch-summary vector $\mathbf{u}_t \in \mathbb{R}^M$ (per-patch channel mean and variance, $M = 6G$). Compute the raw projection:

$$\mathbf{z}^{\text{raw}}_t = W_t \mathbf{u}_t \in \mathbb{R}^D, \quad W_t \in \mathbb{R}^{D \times M}$$

Normalize each coordinate via running Welford mean $\boldsymbol{\mu}_t \in \mathbb{R}^D$ and variance $\boldsymbol{\sigma}_t^2 \in \mathbb{R}^D$ (decay factor $\beta_w \in (0, 1)$), followed by $L_2$ projection onto the unit sphere:

$$\hat{h}_{t, d} = \frac{z^{\text{raw}}_{t, d} - \mu_{t, d}}{\sqrt{\sigma_{t, d}^2 + \epsilon_0}}, \qquad \mathbf{h}_t = \frac{\hat{\mathbf{h}}_t}{\max(\|\hat{\mathbf{h}}_t\|_2, \epsilon_0)}$$

**Predictive Objective.** Given the previous frame's representation $\mathbf{h}_{t-1}$ and a diagonal linear predictor $\mathbf{p}_t \in \mathbb{R}^D$ (representing $\hat{\mathbf{h}}_{t|t-1} = \mathbf{p}_t \odot \mathbf{h}_{t-1}$), minimize the one-step **normalized predictive residual** plus weight decay:

$$\mathcal{L}_t(W, \mathbf{p}) = \frac{1}{2} \left\| \mathbf{h}_t - \mathrm{sg}(\mathbf{p}_t \odot \mathbf{h}_{t-1}) \right\|_2^2 + \frac{\lambda_w}{2} \|W\|_F^2$$

where $\mathrm{sg}(\cdot)$ is stop-gradient (preventing simultaneous collapse into trivial constants alongside the Welford variance normalization). Updating $W$ by projected stochastic gradient descent with learning rate $\eta_W(t)$:

$$W_{t+1} = (1 - \eta_W \lambda_w) W_t - \eta_W \mathbf{e}^{\text{pred}}_t \mathbf{u}_t^\top, \qquad \mathbf{e}^{\text{pred}}_t = \mathbf{h}_t - \mathbf{p}_t \odot \mathbf{h}_{t-1}$$

and updating $\mathbf{p}_t$ by:

$$\mathbf{p}_{t+1} = \mathrm{clip}\!\left(\mathbf{p}_t + \eta_p (\mathbf{h}_t - \mathbf{p}_t \odot \mathbf{h}_{t-1}) \odot \mathbf{h}_{t-1},\; [-1, 1]\right)$$

**Lemma 2 (Collapse Resistance — Conditional Bound).** Because each coordinate of $\hat{\mathbf{h}}_t$ is standardized by its running Welford variance whenever $\sigma_{t, d}^2 \ge \epsilon_0$, any non-constant input feature maps to unit marginal variance per coordinate ($\mathrm{Var}(\hat{h}_{t, d}) = 1$), so the trivial zero-representation collapse $\mathbf{h}_t \equiv \mathbf{0}$ is excluded on non-degenerate streams.

*Proof.* Immediate from the standardization denominator $\sqrt{\sigma_{t, d}^2 + \epsilon_0}$ and $L_2$ normalization $\|\mathbf{h}_t\|_2 = 1$ for any $\hat{\mathbf{h}}_t$ with norm $\ge \epsilon_0$. $\square$

### 4.4 EMA Vector Quantizer (EMA-VQ)

Given $\mathbf{h}_t \in \mathbb{S}^{D-1}$, assign the candidate code:

$$z^{\text{cand}}_t = \arg\min_{k \in \{0, \dots, V-1\}} \|\mathbf{h}_t - \mathbf{c}_k\|_2^2$$

To suppress single-frame flicker without hand-coded object rules, apply **distance-margin hysteresis** with margin $\delta_h \ge 0$: retain $z_{t-1}$ if

$$\|\mathbf{h}_t - \mathbf{c}_{z_{t-1}}\|_2^2 \le \|\mathbf{h}_t - \mathbf{c}_{z^{\text{cand}}_t}\|_2^2 + \delta_h$$

Otherwise set $z_t = z^{\text{cand}}_t$.

When the Learning Input Gate admits frame $t$ ($g^{\text{admit}}_t = 1$), update the selected prototype using EMA with decay $\gamma \in (0, 1)$ (v0: $\gamma = 0.99$):

$$n_{z_t} \leftarrow \gamma n_{z_t} + (1 - \gamma), \qquad \mathbf{m}_{z_t} \leftarrow \gamma \mathbf{m}_{z_t} + (1 - \gamma) \mathbf{h}_t, \qquad \mathbf{c}_{z_t} \leftarrow \frac{\mathbf{m}_{z_t}}{\max(n_{z_t}, \epsilon_0)}$$

**Dead-code recycling.** If a code $k$ has EMA mass $n_k < n_{\text{dead}}$ (v0: $10^{-3}$) after warmup, it is re-initialized to the representation $\mathbf{h}_t$ of the highest-residual admitted frame, resetting $n_k = 1 - \gamma$.

**Proposition 1 (Bounded Codebook Norms).** If $\|\mathbf{h}_t\|_2 \le 1$ for all $t$ and initial prototypes satisfy $\|\mathbf{c}_k^{(0)}\|_2 \le 1$, then $\|\mathbf{c}_k^{(t)}\|_2 \le 1$ for all $k, t$.

*Proof.* By induction, $\mathbf{c}_k^{(t+1)}$ is a convex combination of $\mathbf{c}_k^{(t)}$ and $\mathbf{h}_t$, both in the unit ball $\mathbb{B}^D$, which is convex. $\square$

### 4.5 Bounded-Degree Dirichlet Markov Predictor

Maintain for each source token $i \in \{0, \dots, V-1\}$ a sparse map of at most $k_{\max}$ destination counts (v0: $k_{\max} = 8$), plus total mass $N_i$ and uniform escape mass $\alpha_0 > 0$:

$$\hat{P}(z_t = j \mid z_{t-1} = i) = \begin{cases} \dfrac{n_{i,j} + \alpha_0}{N_i + V \alpha_0} & \text{if } j \in \mathcal{N}_i \text{ (tracked top-}k_{\max}\text{)} \\ \dfrac{\alpha_0}{N_i + V \alpha_0} & \text{otherwise} \end{cases}$$

When updating with an observed transition $(i, j)$ and exponential forgetting factor $\lambda \in (0, 1]$:
- Decay existing counts for source $i$: $n_{i, \cdot} \leftarrow \lambda n_{i, \cdot}$, $N_i \leftarrow \lambda N_i$.
- Increment $n_{i, j} \leftarrow n_{i, j} + 1$, $N_i \leftarrow N_i + 1$.
- If $|\mathcal{N}_i| > k_{\max}$, evict the entry with minimum count (folding its mass into the un-tracked residual so normalization remains exact).

**Lemma 3 (Strict Positivity & Finite Surprisal).** For all $i, j$, $\hat{P}(j \mid i) \ge \frac{\alpha_0}{N_i^{\max} + V \alpha_0} > 0$, where $N_i^{\max} = \frac{1}{1 - \lambda}$ for $\lambda < 1$. Therefore surprisal $s_t = -\ln \hat{P}(z_t \mid z_{t-1})$ is strictly finite and bounded above by $\ln(N_i^{\max}/\alpha_0 + V)$.

*Proof.* Every step multiplies $N_i$ by $\lambda$ and adds at most $1$, so by geometric series $N_i \le \frac{1}{1-\lambda}$ if $N_i^{(0)} = 0$. Positivity of the numerator $\alpha_0 > 0$ gives the lower bound. $\square$

### 4.6 Surprisal, Standardized Residual, and Epistemic Gain

At each valid frame $t$:
- **Surprisal:** $s_t = -\ln \hat{P}(z_t \mid z_{t-1}) \in [0, s_{\max}]$.
- **Prediction residual:** $r_t = \|\mathbf{h}_t - \mathbf{p}_t \odot \mathbf{h}_{t-1}\|_2 \in [0, 2]$.
- **Standardized residual z-score:** $u_t = \max\!\left(0,\; \frac{r_t - \mu_{r, t}}{\sqrt{\sigma_{r, t}^2 + \epsilon_0}}\right)$ using Welford statistics.
- **Epistemic uncertainty proxy:** $I_t = \frac{1}{N_{z_{t-1}} + 1} \in (0, 1]$, which is high when token $z_{t-1}$ has been rarely observed and decays toward $0$ as evidence accumulates.

---

## 5. Learning Input Gate (LIG)

The gate decides whether frame $t$ is admitted to update the encoder, codebook, and Markov predictor ($g_t = 1$) or filtered out ($g_t = 0$). It is a statistical, adaptive mechanism with no hard-coded if-else object rules.

### 5.1 Decision Score

Define the composite bounded statistical gate score:

$$\phi_t = w_s \cdot \frac{s_t}{s_{\max}} + w_r \cdot \tanh(u_t) + w_I \cdot I_t, \qquad w_s, w_r, w_I \ge 0,\; w_s + w_r + w_I = 1$$

Default weights (v0, revisable): $w_s = 0.45, w_r = 0.35, w_I = 0.20$.

### 5.2 Temporal Stability (Anti-Flicker) and Token-Bucket Capacity (Anti-Flooding)

1. **Persistence factor:** Track $c_t \in [0, 1]$ as the EMA of whether frame $t$ is non-corrupt and consistent with either the prior token or a 2-frame transition: $c_t = \beta_c c_{t-1} + (1 - \beta_c) \mathbb{I}[\text{valid}_t]$.
2. **Token bucket:** Maintain integer/float tokens $b_t \in [0, B_{\text{cap}}]$ refilled at target admission rate $\rho^* \in (0, 1)$ per frame ($b_t \leftarrow \min(B_{\text{cap}}, b_{t-1} + \rho^*)$) and decremented by $1$ on each admission. If $b_t < 1$, admission is blocked (`CAPACITY_THROTTLE`).

### 5.3 Dual-Ascent Adaptive Threshold

Admission occurs iff $\phi_t \ge \tau_t$ and $b_t \ge 1$ and the frame is valid. After each frame, update $\tau_t$ via projected dual ascent to track the target admission rate $\rho^*$:

$$\tau_{t+1} = \mathrm{clip}\!\left(\tau_t + \eta_\tau \left(g_t - \rho^*\right),\; [\tau_{\min}, \tau_{\max}]\right)$$

with v0 defaults $\rho^* = 0.25$, $\eta_\tau = 0.01$, $\tau_{\min} = 0.05$, $\tau_{\max} = 0.95$.

**Theorem 1 (Bounded Work & Anti-Flooding Guarantee).** Under the token bucket with capacity $B_{\text{cap}}$ and refill rate $\rho^*$, for any sequence of length $T$ and any adversarial frame stream (including maximally noisy or flashing frames), the total number of admitted learning updates $A_T = \sum_{t=0}^{T-1} g_t$ satisfies:

$$A_T \le B_{\text{cap}} + \rho^* T$$

*Proof.* Each admission consumes $1$ unit from $b_t$, each frame adds at most $\rho^*$ units, and $b_t \ge 0$ is invariant. Thus $0 \le b_T \le b_0 + \rho^* T - A_T \le B_{\text{cap}} + \rho^* T - A_T$. Rearranging yields $A_T \le B_{\text{cap}} + \rho^* T$. $\square$

---

## 6. Complexity Analysis (No Quadratic Bottleneck)

Every component is analyzed in worst-case time and space as a function of stream length $T$, pixels $P$, patches $G$, summary dimension $M = 6G$, latent dimension $D$, codebook size $V$, sparse transition degree $k_{\max}$, and ring buffer size $B_{\text{ring}}$.

| Component | Time per frame | Total time ($T$ frames) | Memory (space) | v0 numeric budget |
|---|---|---|---|---|
| **C1** Ingest & quality check | $O(P)$ | $O(T \cdot P)$ | $O(1)$ | $P=4096$ |
| **C2** Temporal ring buffer | $O(P)$ | $O(T \cdot P)$ | $O(B_{\text{ring}} \cdot P)$ | $B_{\text{ring}}=16$ (~768 KB) |
| **C3** DCN normalization | $O(P)$ | $O(T \cdot P)$ | $O(P)$ | ~48 KB |
| **C4** Patch summary + linear encoder + Welford | $O(P + D \cdot M)$ | $O(T(P + D \cdot M))$ | $O(D \cdot M + D)$ | $D=32, M=384$ (~98 KB) |
| **C5** EMA-VQ assignment + update | $O(V \cdot D)$ | $O(T \cdot V \cdot D)$ | $O(V \cdot D)$ | $V=64, D=32$ (~16 KB) |
| **C6** Sparse Markov predictor | $O(k_{\max})$ | $O(T \cdot k_{\max})$ | $O(V \cdot k_{\max})$ | $k_{\max}=8$ (~8 KB) |
| **C7** Surprisal, residual, epistemic gain | $O(D + k_{\max})$ | $O(T(D + k_{\max}))$ | $O(D)$ | < 1 KB |
| **C8** Learning Input Gate (LIG) | $O(1)$ | $O(T)$ | $O(1)$ | < 1 KB |
| **C9** Output adapter | $O(1)$ | $O(T)$ | $O(1)$ | < 1 KB |
| **Total** | **$O(P + D \cdot M + V \cdot D)$** | **$O(T(P + D \cdot M + V \cdot D))$** | **$O(B_{\text{ring}} \cdot P + D \cdot M + V \cdot D + V \cdot k_{\max})$** | **< 2 MB data (~8 MB RSS cap)** |

**Theorem 2 (Absence of Quadratic Bottlenecks).** The total runtime and peak memory contain no $O(T^2)$, $O(P^2)$, $O(G^2)$, $O(D^2)$, or $O(V^2)$ term. With fixed architectural constants $(P, G, D, V, k_{\max}, B_{\text{ring}})$, total runtime is $O(T)$ and memory is $O(1)$.

*Proof.* By inspection of every row above: no pairwise pixel/patch/token attention, no Gram/covariance matrix, no full-history sort, and no all-pairs affinity matrix exist. The Markov table stores at most $k_{\max}$ destinations per source state ($O(V \cdot k_{\max})$). $\square$

---

## 7. First Vision Learning Sequence (Prior to Action Learning)

Before any action/reward task begins, vision runs an autonomous four-phase curriculum:

| Phase | Frames (v0) | Active Updates | Exit Criterion |
|---|---|---|---|
| **V0 — Calibration** | $0 \dots 199$ | Welford statistics, frame quality baseline, codebook seeding from diverse buffered frames | Codebook initialized with $V$ finite unit-norm vectors |
| **V1 — Code Emergence** | $200 \dots 1999$ | Encoder $W$, predictor $\mathbf{p}$, EMA-VQ + dead-code recycling | Codebook utilization $U \ge 0.75$ and distortion plateau |
| **V2 — Predictive & Gate Calibration** | $2000 \dots 4999$ | Sparse Markov predictor + dual-ascent LIG threshold $\tau_t$ (encoder LR annealed) | Held-out surprisal beats uniform & shuffled controls (HQ-5) |
| **V3 — Active-Inference Ready** | $\ge 5000$ | Low-rate plasticity (consolidated LR $\eta_{\text{slow}} = 0.05 \eta_0$) under LIG | Emits stable discrete $o_t \in \{0, \dots, V\}$ to child runtime |

---

## 8. Interface Contract (Active Inference & Future Fusion)

### 8.1 Output Record: `VisionTokenEvent`

Each frame produces exactly one immutable record:

- `frame_id: u64` — monotonic stream counter.
- `timestamp_ns: u64` — source frame timestamp (monotonic).
- `token_id: usize` — discrete code $o_t \in \{0, \dots, V-1\}$ if valid, or `V` if abstaining.
- `valid: bool` — `false` on corrupt/empty/gap-exceeded/not-ready states.
- `abstain_reason: Option<AbstainReason>` — enum `{ NotReady, InvalidPixel, EmptyFrame, FrameGapExceeded, ClippedSensor }`.
- `surprisal: f64` — finite $s_t \ge 0$.
- `residual_z: f64` — finite standardized predictive residual $u_t \ge 0$.
- `epistemic_uncertainty: f64` — $I_t \in (0, 1]$.
- `gate_score: f64` — $\phi_t \in [0, 1]$.
- `gate_threshold: f64` — $\tau_t \in [\tau_{\min}, \tau_{\max}]$.
- `admitted_to_learning: bool` — $g_t \in \{0, 1\}$.
- `event_boundary: bool` — `true` iff $z_t \ne z_{t-1}$ and persistence holds.

### 8.2 Mapping to `active_inference` and `FactoredSpace`

- Vision exposes observation cardinality $N_{O,\text{vis}} = V + 1$ (v0: $65$, reserving index $V$ for `ABSTAIN`).
- In a single-modality room, `o_t = event.token_id` directly satisfies `active_inference::model::Observation`.
- In a multimodal room, `FactoredSpace::new(vec![V+1, N_intero, N_proprio, N_touch])` composes modalities cleanly without altering the vision encoder.
- **Boundary guarantee:** Vision never writes `A`, `B`, `C`, `D`, or `E` in `SparseGenerativeModel`. It never invokes or alters any of the 13 frozen JSON teacher tools.

### 8.3 Numerical and Edge-Case Guarantees

- **NaN/Inf pixels:** Rejected immediately in C1 (`InvalidPixel`); internal state untouched.
- **Constant / black / white frames:** DCN denominator $\sqrt{\sigma^2 + \epsilon_0}$ prevents division by zero; emitted as `EmptyFrame` if global variance $< 10^{-8}$.
- **Timestamp regression / large gap:** Non-monotonic timestamps clamp $\Delta t = 0$ and flag warning; gaps $> \Delta t_{\max}$ (v0: $500\text{ ms}$) reset the temporal filter state and emit `FrameGapExceeded`.
- **Determinism:** Given identical frame stream, config, and RNG seed (SplitMix64), all outputs, tokens, gate decisions, and learned parameters are bit-identical.

---

## 9. Verification Plan and Falsifiability

### 9.1 Proof vs. Empirical Verification Matrix

- **Proven mathematically:** Lemma 1 (affine lighting invariance), Lemma 2 (collapse resistance), Proposition 1 (bounded codebook norms), Lemma 3 (finite surprisal), Theorem 1 (token-bucket bounded work), Theorem 2 (no quadratic bottlenecks).
- **Planned empirical checks (not yet run):** HQ-1 through HQ-5 on rendered seeded room streams, using held-out temporal splits (`70%` learn / `30%` held-out test).
- **Mandatory control conditions:** (a) static-frame stream (admission rate must decay to $\le \rho^*$), (b) shuffled-frame stream (held-out surprisal must not beat learned sequential stream), (c) nuisance-only stream (brightness/contrast jitter must keep flip rate $\le 0.15$), (d) adversarial noise burst (total admitted updates must satisfy Theorem 1).

### 9.2 Falsification Conditions

This design must be revised (while keeping intent §1.1 fixed) if any of the following occurs in empirical evaluation:
1. HQ-3 fails ($I(Z_t; Y_t) < 0.60 H(Y_t)$) after V2, indicating the global patch-summary linear encoder lacks sufficient spatial discrimination.
2. HQ-2 fails (nuisance flip rate $> 0.15$), indicating DCN alone is insufficient for local lighting/shadow variation.
3. Codebook utilization $U < 0.75$ persists despite dead-code recycling, indicating EMA decay or initialization needs revision.
4. Per-frame p99 latency exceeds $5\text{ ms}$ on target CPU, requiring reduced $D$ or $M$.

---

## 10. References

1. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: A synthesis. *Journal of Mathematical Psychology*, 99, 102447.
2. Van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
3. Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
4. Carandini, M., & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience*, 13(1), 51–62.
5. `active_inference/src/engine.rs`, `active_inference/src/model/factored.rs`, `active_inference/src/model/types.rs`, `ROADMAP.md`, `Curriculum.md`, `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md` — Soul repository (commit `2ab2b2a`).
