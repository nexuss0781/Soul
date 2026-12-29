# Vision v0 Foundation — Engineering Decomposition

**Document:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`
**Status:** Subordinated execution plan (docs-only; no implementation yet)
**Source of truth:** `PERCEPTION/VISION/SPEC/PAPER.md`
**Repository base:** `nexuss0781/Soul` (`main` @ `2ab2b2a`)
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` remain unchanged.

Components in this document are labelled **VP-1 … VP-9** (Vision Pipeline stages) to avoid collision with the `active_inference` crate's internal `C1–C9` labels.

---

## 1. Execution Overview & Conventions

- **Crate root:** `PERCEPTION/VISION/` (package name `vision-perception`, edition `2024`, `rust-version = "1.89"`, `lints.rust.unsafe_code = "forbid"`, `lints.rust.missing_docs = "deny"`, `lints.clippy.all = "warn"` — lint table mirroring `active_inference`). **Version basis (corrected):** `1.89` is the **root workspace** MSRV (`Cargo.toml` at repo root declares `rust-version = "1.89"`); the `active_inference` crate itself declares `rust-version = "1.85"`. `vision-perception` follows the root-workspace floor because it joins the root workspace as a member (below); CI pins toolchain `1.89.0`, exactly as the existing `text-perception` job does.
- **Module tree:**
  ```
  PERCEPTION/VISION/
    Cargo.toml
    src/
      lib.rs            types.rs   config.rs   error.rs
      ingest.rs  (VP-1)  ring.rs      (VP-2)  dcn.rs    (VP-3)
      encoder.rs (VP-4)  vq.rs        (VP-5)  markov.rs (VP-6)
      stats.rs   (VP-7)  gate.rs      (VP-8)  adapter.rs(VP-9)
      pipeline.rs (WP-11) persistence.rs (WP-13) sink.rs (WP-16 trait)
    tests/  (WP-12 verification harness)
    benches/ (operation-count budget, WP-15)
  ```
  `SPEC/` and `HARNESS/` are documentation siblings of the crate root and are **not** crate modules; no source file lives under them.
- **Workspace fit (implementation step, not in this docs PR):** mirror `Perception/Text` — add `"PERCEPTION/VISION"` to the root `Cargo.toml` `members` array (this is what makes `--package vision-perception` CI commands work from the repo root, as they do for `text-perception`). **No `soul-model` dependency is added in v0:** host integration is explicitly deferred (WP-16), so a `soul-model → vision-perception` dependency would be unused; the future host-integration WP adds it when the `UnifiedAgent` seam is implemented. No edit to the 13 tool schemas either way.
- **No dependency on `Perception/Text`** beyond shared intent; vision is an independent crate with zero external dependencies (std only).
- **No edits to `active_inference` internals:** integration uses only the public `Observation` (`usize`) and `FactoredSpace` APIs.

---

## 2. Work-Package Contracts (full template)

Each WP includes: objective, scope, I/O & interfaces, math to implement, file, deps, complexity, test plan, CI gates, acceptance/DoD.

### WP-01 — Core Types, Config & Error Contracts
- **Objective:** Define `VisionFrame`, `VisionConfig`, `VisionTokenEvent`, `AbstainReason`, `VisionStatus`, `VisionPhase`, `CodeState`, `VisionReadyEvent`, `VisionResetEvent`, `VisionError`, the deterministic RNG (SplitMix64 + `mix` derivation), and all error variants; lock every symbol and default in PAPER §4.1.
- **In-scope:** type definitions, config defaults table with validation, determinism seeding. **Out-of-scope:** any algorithm.
- **I/O:** input `VisionConfig` (every §4.1 symbol); output the above types. **Interfaces:** consumed by every other WP.
- **Types/enums (exact):** `AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`; `VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}`; `VisionPhase ∈ {V0Seed, V1Emerge, V2Calibrate, V3Ready}`; `CodeState ∈ {Unseeded, Active, Dormant, Retired}`; `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected, found}, StreamStateInvalid}`; `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}`; `VisionReadyEvent{status, phase, version, reset_count, codes_seeded, codes_active, frame_id, timestamp_ns}`.
- **Invariants to encode:** `token_id ∈ 0..=V`; `surprisal ∈ [0, s_max] ∪ {s_floor}` with `s_floor = ln V`, `s_max = ln(1/(α0(1−λ)) + V)`; `k_max < V`; `τ_min < τ_max`; `w_s+w_r+w_I+w_c = 1` (each ≥ 0); `λ ∈ (0,1)` strictly; `ε0, norm_floor > 0` with `norm_floor > ε0`; `κ ∈ (0,1]`; `s_W0 > 0`; `N_warm ≥ 1`; `n_dead ∈ (0, 1−γ)`; `ρ* ∈ (0,1]`; `β_w, β_c, γ ∈ (0,1)`; `guard_ns > 0`; config validation rejects any out-of-range value with `ConfigInvalid`.
- **File:** `types.rs`, `config.rs`, `error.rs`. **Deps:** none. **Complexity:** `O(1)`.
- **Test plan:** unit (invariant assertions on construction); property (validation rejects every out-of-range field, incl. every new F1–F4 default); determinism (fixed seed → fixed RNG stream). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every PAPER §4.1 symbol present with documented domain and default; `cargo test` green; `missing_docs` satisfied.

### WP-02 — Stream Ingest & Quality Gate (VP-1)
- **Objective:** Validate raw frame `x_t ∈ [0,1]^{H×W_px×C}`, finiteness, dimension, timestamp monotonicity and gap; emit `AbstainReason`; signal context reset on invalid frames.
- **I/O:** `VisionFrame` in; `Result<ValidFrame, AbstainReason>` out. **Interfaces:** to WP-03 (ring), WP-11 (context-reset signal clearing `z_prev`/`h_prev`), WP-13 (persist meta).
- **Math/rules (exact):** dimension check `H=W_px=64, C=3`; NaN/Inf → `NonFinitePixel`; wrong dims → `DimensionMismatch`; **timestamp rule:** `τ_t ≥ τ_{t−1}` required (non-strict — equal timestamps are valid); `τ_t < τ_{t−1}` → `CorruptFrame` + context reset; `τ_t − τ_{t−1} > Δt_max` → `FrameGapExceeded` + context reset. **Uniform context rule:** every invalid outcome clears temporal context (`z_prev`/`h_prev`) — one rule, no per-reason exceptions (PAPER §4.7).
- **File:** `ingest.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(1)` mem.
- **Test plan:** unit (valid/invalid/corrupt/NaN/empty/gap/non-monotonic/duplicate-timestamp; every invalid row clears context, no `BelowNormFloor`/valid row does); property (never emits a learning update on invalid); determinism (same bytes → same decision). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** all rows of PAPER §4.7 ingest-related entries satisfied; zero panic on adversarial input.

### WP-03 — Bounded Temporal Ring Buffer (VP-2)
- **Objective:** Store raw frames + metadata, capacity `B_ring=16`, for replay/contrastive calibration. (Stores **raw f32 `[0,1]` frames**, DCN computed on read.)
- **Element type (exact):** per slot: `frame: [f32; 4096·3]` (48 KB) + `timestamp_ns: u64` + `frame_id: u64` (16 B metadata) = 49,168 B/slot; 16 slots = 786,688 B ≈ **0.79 MB** — matches PAPER §6.
- **I/O:** `ValidFrame` in; `RingSlot` stored; `get(t−1)` out. **Interfaces:** to WP-11 (runtime store-and-forward wiring), WP-13 (ring contents persisted). Note: DCN (WP-04) is a pure per-frame transform with **no dependency on this WP**; the ring sits on the runtime dataflow path (VP-1 → VP-2 → VP-3) wired by WP-11. The predictive path never reads the ring for `h_prev` (PAPER §4.3 provenance rule).
- **Math:** fixed-capacity ring; no growth; index modulo `B_ring`.
- **File:** `ring.rs`. **Deps:** WP-01. **Complexity:** `O(P)` read/write, `O(B_ring·(P·C·4+16))` mem.
- **Test plan:** unit (wrap-around, capacity bound, metadata round-trip); property (allocation never exceeds bound); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** memory formula matches PAPER §6; no heap realloc after init.

### WP-04 — Divisive Contrast Normalization (VP-3)
- **Objective:** Global per-channel standardization (PAPER §4.2, Lemma 1), **population** mean/variance.
- **I/O:** raw frame in; `x̃_t ∈ R^{H×W_px×C}` (f64, **unbounded**) out to WP-05. **Interfaces:** from WP-01 only (pure per-frame transform; runtime frame supply wired by WP-11); to WP-05.
- **Math:** `x̃ = (x−μ_c)/sqrt(σ²_c+ε0)` with population `σ²_c` (divide by `P`); affine-invariance Lemma 1; output well-definedness from the `ε0` floor. Patch summaries (means + population variances, divide by 64) are computed here or in WP-05 per PAPER §4.1 canonical map — exactly one owner (WP-05 consumes `u_t`); this WP exposes the per-patch summary helper used by WP-05.
- **File:** `dcn.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(P·C·8)` mem (f64 output: 4096·3·8 = 98,304 B ≈ 0.098 MB — matches PAPER §6).
- **Test plan:** unit (Lemma 1 invariance within `1e-3` for gains `a∈[0.5,2]`, offsets `b∈[−0.25,0.25]`); edge (constant channel → `ε0` floor path, finite output); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** Lemma 1 test passes; memory `O(P·C·8)`; no range claim on `x̃` beyond finiteness.

### WP-05 — Online Predictive Linear Encoder (VP-4)
- **Objective:** Implement initialization, forward pass, EMA-Welford statistics, and exact updates of PAPER §4.3 in the exact stated order.
- **I/O:** `u_t` (from WP-04 summaries) and cached `h_prev` (per PAPER §4.3 provenance — never recomputed from the ring) in; `h_t`, `z_raw_t`, `BelowNormFloor` flag, updated stats out. **Interfaces:** from WP-04 (frame supply wired at runtime by WP-11); to WP-06 (VQ input), WP-08 (residual), WP-13 (`W`, stats, `p`).
- **Initialization (exact):** `W_0`: Gaussian entries scale `s_W0 = W_max/(2·sqrt(D·M))` from the SplitMix64 stream seeded `mix(config.seed, reset_count)`, then `Π_{F,max}`; assert `0 < ‖W_0‖_F ≤ W_max` at init. `p_0 = 0`. `(μ_W, σ²_W) = (0, 0)`.
- **Math (exact order):** (1) `z_raw = W u_t`; (2) `ẑ = (z_raw − μ_W)/sqrt(σ²_W+ε0)` with **pre-update** West stats; (3) `h = ẑ/max(‖ẑ‖, ε0)`; (4) `‖ẑ‖ < norm_floor` → `BelowNormFloor`, excluded from eligibility; (5) West update `μ ← β_w μ + (1−β_w) z_raw`; `σ² ← β_w σ² + β_w(1−β_w)(z_raw−μ_old)²` on every valid frame (pre-READY; frozen post-READY); (6) if admitted **and phase = V1**: encoder/predictor updates from **pre-update snapshots** (`W_t`, `p_t`, stats, `h_t`, `h_prev`): `p ← clip(p − η_p e⊙h_prev, [−1,1])`, `e = p⊙h_prev − sg(h_t)`; `W ← Π_{F,max}((1−η_Wλ_w)W − η_W e^raw u^T)`, `e^raw = z_raw − ŷ`, `ŷ = μ_W + sqrt(σ²_W+ε0)⊙sg(p_t⊙h_prev)`.
- **Proof obligations implemented as tests:** Lemma 2(i)(ii) both branches; Lemma 2(iii-a) under (StaticFrozen) in the control configuration (W frozen, identical frames → finite-step `BelowNormFloor` crossing); Lemma 2′ (projection keeps `‖W‖_F ≤ W_max` from the initialized ball); West `σ² ≥ 0`; Lemma 4 (`‖u‖₂ ≤ sqrt(M)/ε0` property test over adversarial frames); Corollary (all outputs finite); `‖p‖_∞ ≤ 1`.
- **File:** `encoder.rs`. **Deps:** WP-01, WP-04. **Complexity:** `O(P + D·M)` time, `O(D·M+D)` mem.
- **Test plan:** (a) **split numeric gradient-check**: (i) data-gradient — finite differences of `½‖z_raw − ŷ‖²` w.r.t. sampled `W` entries vs `−η_W e^raw u^T` direction (exact derivative claim); (ii) full-gradient — finite differences of `L^W_t` **including** the `λ_w/2‖W‖²` term vs the implemented `(1−η_Wλ_w)W − η_W e^raw u^T` step; both within `1e-4` (planned verification); (b) unit (Lemma 2 branches, init invariants incl. `‖W_0‖_F` bound over many seeds); (c) property (Lemma 2′, Lemma 4, Corollary, `p`-invariant, West `σ²≥0`); (d) edge (initialized-stats first frame finite + valid direction; zero-`z_raw` → `BelowNormFloor`; zero-variance patch; extreme gain; static-frozen decay per (iii-a)); (e) determinism (same seed → bit-identical `W_0` and trajectory).
- **CI gates:** fmt, clippy, test (incl. gradient-check tests).
- **Acceptance/DoD:** both gradient checks pass within `1e-4`; initialization/order/denominators exactly as PAPER §4.3; preconditioned-gradient wording (no "same update" claim); no false `Var=1`/collapse/convergence claims anywhere.

### WP-06 — EMA Vector Quantizer & Codebook Manager (VP-5)
- **Objective:** Assignment over **Active codes only** for every eligible frame; hysteresis; V1 EMA + dormancy decay; consistent dead-code recycling via the bounded residual cache; READY freeze enforcement.
- **I/O:** `h_t`, `g_t`, phase, `z_prev` in; `z_t`, slot states out. **Interfaces:** from WP-05; to WP-09 (`z_t`), WP-10 (`token_id`), WP-11 (spawning/recycle triggers), WP-13.
- **Math (exact):** `z^cand = argmin_{k Active}‖h−c_k‖²` (lowest index breaks ties); hysteresis `δ_h` against `z_prev` iff still `Active`. Seeding state: `m=(1−γ)h`, `n=1−γ`, `c=h`, `usage=0`, `state=Active`. EMA (V1 admitted): selected-code update + `usage+=1`; other Active codes decay `m,n ← γ·(·)` (ratio/`c` unchanged); crossing `n < n_dead` → `Dormant` (freeze `m,n,c`). Recycle (V1, **within-V1** admitted count `≥ N_warm`, lowest-index `Dormant`): residual cache `(h_best, r_best)` — single slot, strict-`>` replacement, earlier frame wins ties — reset `m=(1−γ)h_best`, `n=1−γ`, `c=h_best`, `usage=0`, `state=Active`, cache cleared; invariant `c=m/max(n,ε0)` preserved; `generation_k` untouched by recycle. READY transition: `Dormant`/`Unseeded → Retired`; post-READY all codebook mutation paths unreachable (asserted in tests). V1-exit invariant: ≥1 `Active` guaranteed (revive lowest-index `Dormant` with cache/last eligible `h` if dormancy left none). Proposition 1 (`‖c_k‖ ≤ 1`).
- **File:** `vq.rs`. **Deps:** WP-01, WP-05. **Complexity:** `O(V·D)` time (assignment dominates the `O(V)` dormancy decay), `O(V·D)` mem.
- **Test plan:** unit (Proposition 1 norm bound incl. after recycle; hysteresis reduces flicker; dormancy trigger + frozen dormant state; recycle fires only in V1 after warm-up, lowest-index + tie-break deterministic, consistent `c/m/n` reset; assignment never returns `Dormant`/`Retired`/`Unseeded`); property (post-READY: `c`, `m`, `n`, `usage`, states bitwise frozen over a long V3 trajectory — HQ-7 ingredient; saturation → nearest Active, no new POID); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** state machine of PAPER §5.2 exactly implemented; post-READY freeze assertion holds; HQ-4 utilization reachable in V1.

### WP-07 — Bounded-Degree Dirichlet Markov Predictor (VP-6)
- **Objective:** Implement the normalized bounded-degree predictor over the `V` eligible tokens (`ABSTAIN` excluded as a state) with explicit residual mass (no eviction step exists).
- **I/O:** `(z_prev, z_t, g_t)` in; `P̂`, `s_t` out. **Interfaces:** from WP-06; to WP-08, WP-13.
- **Math:** PAPER §4.5 — state space `S = {0,…,V−1}`; tracked map per source (degree ≤ `k_max`), residual mass `ρ_i` over untracked destinations, escape `α_0`, normalizer `Z_i = W_i + ρ_i + Vα_0`; update **only on admitted frames in V2/V3**, order decay → increment; `N_i` source counters increment per update; **invariant `|tracked_i| ≤ k_max < V` (induction)**; Lemma 3 (`s_floor = ln V`, `s_max = ln(1/(α0(1−λ)) + V)`; `λ∈(0,1)` constant bound, `λ=1` per-step); lifecycle (retired rows decay; `VISION_RESET` clears tables + `N_i`).
- **File:** `markov.rs`. **Deps:** WP-01. **Complexity:** `O(k_max)` time, `O(V·k_max)` mem.
- **Test plan:** unit (normalization `Σ_j P̂ = 1` (over `V` destinations) after decay+increment in randomized orders and tracked-set states; Lemma 3 positivity/finite surprisal incl. `λ=1` branch; degree invariant; uniform prior on fresh state; `ABSTAIN` index `V` never enters tables and `s_floor` sentinel path when no `z_prev`); property (every PAPER §4.7 row finite); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** algebraic normalization identity encoded as a property test; no `ABSTAIN`-transition learning path exists; no eviction code path exists.

### WP-08 — Surprisal, Residual & Epistemic Estimator (VP-7)
- **Objective:** Compute `s_t`, `u_t^res`, `I_t` and maintain residual Welford statistics, with the §4.7 sentinel rules.
- **I/O:** `h_t`, `p_t`, `h_prev`(cache), Markov `P̂`, context-validity in; `s_t, u_t^res, I_t, r_t` out. **Interfaces:** from WP-05, WP-07; to WP-09; residual `r_t` also feeds WP-06's recycle cache (via WP-11 wiring).
- **Math:** PAPER §4.6 — `s_floor` sentinel when no `z_prev` or token is `ABSTAIN`; `r_t` defined only with cached `h_prev`; `u^res` from **pre-update** West residual stats (`β_w`, init `(0,0)`); residual stats update **only on eligible frames with defined `r_t`**; `I_t = 1/(N_{z_prev}+1)}` (`N:=0` → `I=1` when no `z_prev`).
- **File:** `stats.rs`. **Deps:** WP-01, WP-05, WP-07. **Complexity:** `O(D+k_max)` time, `O(D)` mem.
- **Test plan:** unit (`s_floor` at first-eligible/post-gap/post-reset; sentinel zeros on abstaining/invalid rows; residual stats untouched by abstentions — property test over mixed streams); property (uncertainty decays with `N_i`; residual_z ≥ 0; all fields finite per Corollary/Lemma 3). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every emitted event has finite `surprisal`, `residual_z`, `epistemic_uncertainty`; sentinel behavior matches PAPER §4.7 row-for-row.

### WP-09 — Learning Input Gate (VP-8)
- **Objective:** Implement persistence `c_t` (with `κ`), score `φ_t`, token bucket, and dual-ascent `τ` on the **single eligible-frame timebase** (PAPER §4.8); support bypass (refill-track) and bucket-governed regimes.
- **I/O:** `s_t, u_t^res, I_t, z_t, z_prev?(exists), eligible_t` + bucket/τ/c state in; `g_t`, updated `b, τ, c` out. **Interfaces:** from WP-08; to WP-10 (`admitted_to_learning`), WP-13 (`b, τ, c_t` persisted).
- **Math (exact order, eligible frames only; ineligible frames leave gate state untouched and `g=0`):** bypass: `g=1`, `b ← min(B_cap, b+ρ*)`, `c_t` update, `τ` held. Bucket-governed: refill `b' = min(B_cap, b+ρ*)` → `c_t ← β_c c + (1−β_c)·1[(z_prev exists) ∧ (z_t=z_prev ∨ s_t ≤ κ·s_max)]` → `φ_t` → admission `(φ_t ≥ τ_t) ∧ (b' ≥ 1)` → consume `b ← b' − g_t` → `τ` dual-ascent **only in V2** (V3 frozen). `φ_t ∈ [0,1]` lemma. Theorem 1: `A ≤ B_cap + ρ*·E` (eligible count `E`); bypass: `A = E_T ≤ T`. Initial state `b_0=B_cap, τ_0=τ_min, c_0=0`. `BelowNormFloor` stretches do not move `τ` (decided exclusion, PAPER §4.8).
- **File:** `gate.rs`. **Deps:** WP-01, WP-08. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (Theorem 1 under adversarial noise burst on the eligible subsequence; bucket never negative; refill capped; ineligible stretches — invalid **and** `BelowNormFloor` — leave `b/τ/c` bitwise unchanged; `ABSTAIN` never admitted; first-eligible `consistent=false`, `c=0`); property (static control → eligible count → 0, admissions 0; `φ∈[0,1]` over randomized streams); **empirical hypothesis test** (dual-ascent tracks `ρ*` within `[0.5ρ*, 1.5ρ*]` over trailing `W_win=2000` **eligible** frames — labelled hypothesis, not proof); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** one timebase everywhere (pseudocode/theorem/metric/tests agree); Theorem 1 holds in its stated regime; unproved "converges" claims absent from acceptance wording.

### WP-10 — Output Adapter & FactoredSpace Bridge (VP-9)
- **Objective:** Emit `VisionTokenEvent`; map `o_t` to `active_inference::Observation`; expose `VisionObservationSink` (`emit` + `on_reset`); emit `VisionReadyEvent`/`VisionResetEvent` passthrough.
- **I/O:** `z_t`, gate outputs, `version`, status inputs in; `VisionTokenEvent` out; `o_t` to sink. **Interfaces:** from WP-06, WP-09, WP-11 (status/version); to WP-11, WP-16.
- **Math:** `N_O = V+1`; `o_t = z_t` (active) or `V` (`ABSTAIN`); `FactoredSpace::new(vec![V+1, …])` composition example; `event_boundary` per PAPER §8.1 (eligible ∧ prior existed ∧ `z_t ≠ z_prev` ∧ `consistent_t`); `abstain_reason` incl. `NotReady` for pre-READY eligible tokens (§7.3).
- **File:** `adapter.rs`. **Deps:** WP-01, WP-06, WP-09. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (`token_id ∈ 0..=V`; `ABSTAIN` sentinel; `AbstainReason` ↔ `valid` consistency: `valid=false` exactly for `{CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`; version propagation); integration (adapter feeds a mock sink incl. `on_reset` delivery without touching `A/B/C/D/E`). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** zero raw factor writes; frozen 13-tool hash unchanged by this crate.

### WP-11 — First-Learning Curriculum Orchestrator (V0–V3)
- **Objective:** Drive V0 seed → V1 emerge → V2 calibrate → V3 ready exactly per PAPER §7.2 component table: streaming k-means++ seeding with the exact probability, phase exit criteria, `DEGRADED` overlay, READY freeze, ready/reset handshake; wire VP-1…VP-9 at runtime.
- **I/O:** frame stream in; `VisionTokenEvent` + `VisionStatus`/`VisionReadyEvent`/`VisionResetEvent` out; `request_reset()` / `acknowledge_reset(version)` host API. **Interfaces:** **directly composes WP-02..WP-10** (calls ingest, ring, DCN/summaries, encoder, VQ, Markov, stats, gate, adapter — every edge is a direct import/composition, see §3); to WP-12, WP-16.
- **Math:** PAPER §7 — seeding `p_spawn = min(1, d²/4)`, `d² = min_{Active}‖h−c_k‖²`, one seeded draw per eligible frame, lowest-index `Unseeded` slot; phase table §7.2 (caps/windows count **eligible** frames: V0 300→600, V1 3000, V2 3000; V0 cap-not-met → proceed with subset `K≥1`; V1 plateau+`U`; V2 `ΔS` window); status derivation with precedence `RESET > DEGRADED > phase` (§7.3); **60 s stream-time guard** (`τ_t − τ_last_valid > guard_ns` → `DEGRADED` overlay until next valid frame; stream timestamps keep tests deterministic); READY freeze action (§5.3: freeze params, `Dormant`/`Unseeded → Retired`, `τ` frozen, emit `READY`).
- **File:** `pipeline.rs`. **Deps:** WP-01 (types/config/events imported directly), WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (all direct — the orchestrator imports each stage; none is merely transitive). **Complexity:** per-frame `O(P+D·M+V·D)`; bounded phases.
- **Test plan:** unit (phase transitions incl. every cap-not-met path; seeding: `d²=0 → never spawns`, probability formula unit-checked against the seeded stream, `V` codes within 600 eligible on the fixture ≥4/5 seeds (empirical hypothesis), subset-`K` path produces `READY` with reduced counts; stream-time guard raise/clear; status precedence; reset/ack handshake incl. stale-ack rejection → `StreamStateInvalid`); integration (end-to-end deterministic per seed; `READY` only after V2 exit; `DEGRADED` host-visible behavior = withhold; post-READY freeze bitwise — HQ-7 ingredients); determinism (replay bit-identical). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** V0–V3 state machine executable without hidden choices (PAPER §7.2 table row-for-row); failure paths bounded and tested; no unbounded hang path exists.

### WP-12 — Verification, Control & Complexity Harness
- **Objective:** Implement HQ-1..HQ-7 tests, the five control arms, held-out/MI protocol, operation-count budget, determinism and label-isolation checks.
- **I/O:** fixture streams (WP-14) + implementation in; evidence artifacts + hashes out. **Interfaces:** from WP-11, WP-13, WP-14.
- **Math:** PAPER §9 — operation-count `≤ 2.5e5`/frame (CI counting harness over a fixed 2000-frame segment); footprint `≤ 4 MB`; HQ-1 lower-CI ≥ 0.90 / HQ-2 upper-CI ≤ 0.15 (95% binomial); histogram MI with James–Stein shrinkage + pairing-shuffle null (95th pct, 200 permutations) + `Ĥ(Y)` rule; majority decision (`≥ 4 of 5 seeds`); HQ-7 drift metrics (§9.5).
- **File:** `tests/` + `benches/`. **Deps:** WP-11, WP-13, WP-14. **Complexity:** `O(T·(P+D·M+V·D))` per run, amortized `O(1)`/frame.
- **Test plan:** all HQ properties; five control arms (static / token-order shuffle / (Z,Y) pairing shuffle / nuisance-only / adversarial burst); 5-seed determinism; operation-count + footprint budgets; proof-vs-empirical matrix audit against PAPER §9.1; **label-permutation invariance test** (replay with permuted `Y_t` channel → bit-identical event stream — the leakage/isolation proof, replacing a mere static assertion) plus the static API-surface assertion that `Y_t` appears in no pipeline input; HQ-7 controls incl. reset-boundary sensitivity check. **CI gates:** fmt, clippy, test, `cargo test --release`, evidence artifact upload.
- **Acceptance/DoD:** all gates green; proof matrix matches PAPER §9.1; frozen-tool hash invariant checked.

### WP-13 — Vision State Persistence / Checkpoint–Resume
- **Objective:** Versioned, checksummed, deterministic save/restore of **all** vision state, including every lifecycle and initialization field added by PAPER §5.4.
- **State schema (exact):** header (`VISION-CHK-v1`, version, dims, full `VisionConfig`); encoder `W` + Welford `(μ_W, σ²_W)`; predictor `p`; residual stats `(μ_r, σ²_r)`; codebook per slot: `state`, `c_k`, `m_k`, `n_k`, `usage_k`, `generation_k`; pipeline: `phase`, degraded-overlay flag, `version`, `reset_count`, unacknowledged-reset flag, seeded-code count; caches `h_prev`, `z_prev`, residual cache `(h_best, r_best, frame_id_best)`; Markov tracked sets + weights + residuals `ρ_i` + counters `N_i`; LIG `b`, `τ`, `c_t`; admitted/eligible counters (phase windows); RNG state (SplitMix64 streams); ring contents (all 16 slots with metadata).
- **I/O:** live state in; byte stream out; restore. **Interfaces:** from WP-02..WP-10 (state owned by each stage, serialized here); to WP-12 (resume tests). **Deps:** WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct: each stage's state is (de)serialized here).
- **Format:** `VISION-CHK-v1`, big-endian fields, length-prefixed vectors, trailing CRC32 (mirrors the repo's hand-written checkpoint convention, `SPECS/UNIFIED_DESIGN.md` §3.2 "whole mind"). Resume refuses version mismatch with `PersistenceVersionMismatch{expected, found}` unless `allow_config_change`; CRC failure → `PersistenceCorrupt`; neither mutates state.
- **Complexity/size:** `O(B_ring·P + D·M + V·D + V·k_max)` bytes/time per save; ≈ 0.93 MB total (ring 786,688 B + `W` 98,304 B + codebook ≈33 KB + Markov ≈9 KB + lifecycle/misc ≈2 KB) — matches PAPER §6; `O(1)` steady-state/frame.
- **Test plan:** mid-V0/V1/V2/V3 save/resume; mid-LIG; saturated + dormant/retired slots; **fresh-run vs resume bit-identical** (event streams, checkpoints, incl. ring contents, generations, unacked-reset flag); corrupt/mismatched-version → safe refusal; post-READY resume preserves freeze (HQ-7). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** exact resume including ring contents and all lifecycle fields; no silent field drift; corruption handled without state mutation.

### WP-14 — Seeded Room-Stream Fixture & Ground-Truth/Eval Generator
- **Objective:** Deterministic seeded room stream exactly per PAPER §9.2 + controlled variants + probe-only `Y_t` (never leaked to the algorithm).
- **In-scope (exact):** two-tone room (wall/floor boundary row 42 ± per-seed jitter); object A (red disk r=5, Lissajous `T1=311/T2=197`, centre clamped `[8,56]²`), object B (blue 9×9 square, constant velocity + reflection), object C (green 5×14 bar, constant velocity + reflection), fixed draw order A,B,C; `Y_t` = quadrant of A's centre ∈ `{0,1,2,3}` on a separate channel returned only to WP-12; fixture acceptance: each `Y` class within ±10% of uniform over 18000 frames, eligible-frame fraction ≥ 60% on the base stream; transforms (brightness `g∈[0.75,1.25]`, offset `b∈[−0.1,0.1]`, jitter `Δ∈{−1,0,1}` px, noise `N(0,0.03²)`, burst noise `σ=0.5`); arms: base / static (frozen states) / nuisance / noise-burst (shuffles are WP-12 post-processing of token/label sequences, not generator arms); splits 12600 train / 5400 held-out per seed, seeds `{1..5}`; bounded generation cost (streams frames on the fly; only hashes/metrics persisted). **Out-of-scope:** the algorithm under test (WP-01..WP-11); evaluation logic (WP-12).
- **Ownership split:** WP-14 owns *generation* of streams and labels; WP-12 owns *evaluation* (incl. both shuffle controls) against them — no requirement orphaned.
- **I/O:** seed + params in; frame stream + `Y_t` + control variants + hashes out. **Interfaces:** to WP-12. The pipeline-facing API takes frames only — `Y_t` has no path into WP-11 (tested in WP-12).
- **File:** `fixtures.rs` (test-support module, feature-gated `fixtures`). **Deps:** WP-01. **Complexity:** `O(T·P)` per stream, generated on the fly, bounded.
- **Test plan:** determinism (same seed → identical bytes/hash); `Y_t` balance + eligible-fraction acceptance above; control variants reproduce PAPER §9.2 transforms exactly; label channel physically separate (API-surface check feeding WP-12's permutation test). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** fixture implements every HQ/control definition exactly; hashes stable across runs.

### WP-15 — Workspace & CI Wiring
- **Objective:** Fit crate into repo conventions; define CI job (implementation PR adds the lines).
- **In-scope:** document the `Cargo.toml` workspace-member addition and the CI job replicating the `text-perception` job step-for-step. **Explicitly out:** any `soul-model` dependency edge (deferred to the future host-integration WP — WP-16 — since an unused dependency now would be dead weight). **Out-of-scope:** executing the edits (docs PR).
- **Facts (verified against repo):** root `Cargo.toml` declares `rust-version = "1.89"` (the workspace MSRV `vision-perception` follows); `active_inference/Cargo.toml` declares `"1.85"` — the earlier "1.89 matching active_inference" wording was wrong and is removed here and in PAPER-adjacent text. `.github/workflows/ci.yml` already contains a dedicated `text-perception` job (toolchain `1.89.0` via `dtolnay/rust-toolchain`, then fmt/clippy/test with `--package text-perception` from the repo root, which works because `Perception/Text` is a root workspace member).
- **CI commands (exact mirror, `vision-perception` substituted):** `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings`; `cargo test --package vision-perception`; `cargo test --release --package vision-perception --tests`. Add a `vision-perception` job to **`.github/workflows/ci.yml`** (same file as `text-perception`, toolchain `1.89.0`) as an implementation step, together with adding `"PERCEPTION/VISION"` to root `members` (mirroring `Perception/Text`). Evidence artifacts (metrics + hashes) uploaded via the existing artifact-upload convention.
- **Deps:** none. **Complexity:** `O(1)` config.
- **Test plan:** CI dry-run on a fork; frozen-tool hash invariance gate (`src/unified/tool-catalog.json` byte-identical). **CI gates:** the job above.
- **Acceptance/DoD:** CI enforces fmt/clippy/test on the package from the repo root; zero new dependencies; no unused `soul-model` edge.

### WP-16 — Host Integration Boundary (Deferred delivery; contract defined)
- **Objective:** Define (and later implement, out of this delivery) the `VisionObservationSink` seam, the `VISION_RESET` handshake, and reset acknowledgement.
- **In-scope (this doc):** interface contract (`emit`, `on_reset`, `acknowledge_reset(version)`), host responsibilities, reset semantics, cardinality stability. **Out-of-scope (future):** runtime implementation inside `UnifiedAgent`, incl. the future `soul-model → vision-perception` dependency edge.
- **I/O:** host provides `impl VisionObservationSink { fn emit(&mut self, &VisionTokenEvent); fn on_reset(&mut self, &VisionResetEvent) }`; maps `o_t`→`Observation` and feeds the `UnifiedAgent` passive/`Learner` path; calls `acknowledge_reset(version)` after resetting vision-dependent state.
- **Contract:** `o_t ∈ 0..=V` with fixed cardinality `N_O = V+1`; while `status ∉ {READY}` the host feeds `ABSTAIN`; on `on_reset` the host resets vision-dependent `A`/`B` rows for the vision modality and acknowledges (perception never writes factors; until ack, pipeline emits `ResetHold`); stale ack → `StreamStateInvalid`; no change to the 13 tool schemas.
- **File:** `sink.rs` (trait + doc). **Deps:** WP-01, WP-10. **Complexity:** `O(1)` per event.
- **Test plan (contract):** mock sink receives only valid `o_t`; reset event delivery + ack handshake exercised against a mock host (events withheld as `ResetHold` pre-ack in the future integration test). **CI gates:** fmt, clippy, doctest.
- **Acceptance/DoD (this delivery):** contract complete and traced; implementation explicitly deferred to a future host WP (permitted deferral per harness §5, Gate A).

---

## 3. Dependency DAG, Parallel Waves & Critical Path

### Dependency edges (exhaustive **direct** edges — every import/composition in §2 appears here, and vice versa)
- WP-02 → WP-01; WP-03 → WP-01; WP-04 → WP-01; WP-07 → WP-01; WP-14 → WP-01
- WP-05 → WP-01, WP-04
- WP-06 → WP-01, WP-05
- WP-08 → WP-01, WP-05, WP-07
- WP-09 → WP-01, WP-08
- WP-10 → WP-01, WP-06, WP-09
- WP-11 → WP-01, WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct composition of every runtime stage + direct type imports — WP-02/WP-03 are *not* transitive via WP-10)
- WP-13 → WP-01, WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct: serializes each stage's state)
- WP-16 → WP-01, WP-10
- WP-12 → WP-11, WP-13, WP-14
- WP-15 → (none)

(Runtime dataflow order VP-1 → VP-2 → VP-3 → … is wiring performed by WP-11; module dependencies above are the implementation-level DAG. WP-11's and WP-13's direct edges to WP-02..WP-10 were added in this revision to match their contracts' composition lists exactly.)

### Waves (every member's direct dependencies lie strictly in earlier waves — recomputed from the corrected edges)
| Wave | WPs | Exit gate |
|---|---|---|
| 0 | WP-01 | types/config compile; fmt+clippy clean; invariant validation tests (incl. all new defaults) |
| 1 | WP-02, WP-03, WP-04, WP-07, WP-14 | unit tests for ingest (all §4.7 invalid rows + uniform context rule), ring, DCN (Lemma 1, f64 size), Markov (Lemma 3 + normalization + degree invariant, V-state space), fixture determinism + `Y_t` balance |
| 2 | WP-05 | encoder tests: split gradient-check, init invariants, Lemma 2/2′/4, West `σ²≥0`, Corollary, static-frozen decay |
| 3 | WP-06, WP-08 | VQ state machine (Prop. 1, dormancy, consistent recycle, freeze assertions) + stats sentinel/eligible-only tests |
| 4 | WP-09 | LIG eligible-timebase tests (Theorem 1 regime, bypass bound, ineligible-freeze property, dual-ascent hypothesis) |
| 5 | WP-10 | adapter `FactoredSpace` + zero-factor-write + reset-event delivery tests |
| 6 | WP-11, WP-13, WP-16 | pipeline V0→V3 + seeding probability + cap paths + handshake deterministic; persistence resume bit-identical (incl. ring + lifecycle); sink contract doctest. (WP-11's earliest wave is 6: direct dep WP-10 is wave 5. WP-13 likewise.) |
| 7 | WP-12, WP-15 | all HQ-1..HQ-7 + controls (incl. label-permutation) + operation-count/footprint budgets + frozen-tool hash; CI job green |

**Critical path:** WP-01 → WP-04 → WP-05 → WP-08 → WP-09 → WP-10 → WP-11 → WP-12 = **8 WPs across waves 0–7** (WP-01→WP-04→WP-05→WP-08→WP-09→WP-10→WP-13→WP-12 is an equally long alternative ending). Verified against the corrected edge list: the longest other chains (via WP-06: WP-01→WP-04→WP-05→WP-06→WP-10→WP-11→WP-12, 7 nodes; via WP-03→WP-11, shorter) do not exceed 8, and no WP sits in the same or a later wave than any of its direct dependents. The graph is acyclic (a topological ordering is the wave order).

---

## 4. End-to-End Milestones

| Milestone | Scope | Gate / Evidence |
|---|---|---|
| **M1 — Stream Skeleton** | WP-01..WP-04, WP-07, WP-14 | deterministic ingest/ring/DCN (Lemma 1) + Markov (Lemma 3, normalization, degree invariant) + fixture determinism + `Y_t` balance/eligible-fraction acceptance |
| **M2 — Learned Representation & Codes** | WP-05, WP-06 | split gradient-check pass; init/West/Lemma 2/2′/4 + Corollary tests; V0→V1 seeded run log (`U ≥ 0.75`, seeding-in-cap rate per seed) |
| **M3 — Predictive Gate** | WP-08, WP-09 | V2 run log (Theorem 1 under adversarial burst on eligible subsequence; bypass bound; `BelowNormFloor` τ-freeze property), dual-ascent band test over eligible frames (hypothesis) |
| **M4 — Active-Inference Interface** | WP-10, WP-16 | `FactoredSpace` integration + sink/reset-ack contract; zero writes to `A/B/C/D/E` |
| **M5 — Persistence & Full Acceptance** | WP-11, WP-13, WP-12, WP-15 | resume bit-identical (incl. ring + lifecycle fields); all HQ-1..HQ-7 (incl. exact-zero post-READY drift + label-permutation invariance) + five controls + budgets; frozen-tool hash; CI green |

---

## 5. Verification & CI Strategy (mirrors existing workflows)

1. **Formatting & lint:** `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings` (in the `vision-perception` job of `.github/workflows/ci.yml`, mirroring `text-perception`, WP-15).
2. **Math-invariant tests:** Lemma 1, Lemma 2(i)(ii)(iii-a)/2′/4, West `σ²≥0`, Corollary, Proposition 1, Lemma 3, Markov normalization + degree invariant, Theorem 1 (eligible regime) + bypass bound, `φ∈[0,1]`, Proposition 2 freeze assertions — direct deterministic assertions. (Lemma 2(iii-b) is tested via the static control arm as an empirical hypothesis, never asserted as a proof obligation.)
3. **Operation-count & footprint budget:** `benches/` counting harness over a fixed 2000-frame fixture segment (`≤ 2.5e5` ops/frame) and allocated-buffer accounting (`≤ 4 MB`; expected ≈1.04 MB) — CI-enforced (PAPER §9.4).
4. **Determinism gate:** two runs, same seed → bit-identical `VisionTokenEvent` streams and checkpoints (WP-13); fresh-run vs resume equality.
5. **Anti-fake-success controls (`Curriculum.md` §0):** static (eligible → 0, admissions 0 while abstaining, stable token), token-order shuffle (`ΔS` collapses), (Z,Y) pairing shuffle (MI null), nuisance-only (flip upper-CI ≤ 0.15), adversarial burst (admitted ≤ `B_cap + ρ*·E`); majority rule over 5 fixed seeds; label-permutation invariance (bit-identical events under permuted `Y_t`).
6. **Frozen boundary check:** CI verifies `src/unified/tool-catalog.json` hash unchanged and no `A/B/C/D/E` mutation paths exist in the vision crate.

---

## 6. Risks & Open Decisions (R-3 closed)

| ID | Risk / Open Decision | Resolution Path / Trigger |
|---|---|---|
| **R-1** | Linear encoder may under-discriminate small objects (HQ-3 risk) | Measure on seeded room; if `I(Z_t;Y_t) < 0.60·H(Y_t)` on a majority of seeds, upgrade VP-4 to linear-time local/hierarchical predictive coding (PAPER §10); token interface unchanged. |
| **R-2** | Global DCN may fail under local shadows/spotlights (HQ-2 risk) | Add `8×8` local DCN (still `O(P)`) if nuisance flip upper-CI > 0.15; localized to VP-3. |
| **R-3** | Vision state persistence schema/codec | **Closed in WP-13**: `VISION-CHK-v1` big-endian + CRC32, full-state schema incl. ring contents + all lifecycle fields, exact resume, corruption refusal. No longer deferred. |
| **R-4** | Token lifecycle reset semantics | POID never silently reused (PAPER §5); slot state machine + §5.3 freeze; explicit counted `VISION_RESET` + ack handshake; host resets factors (WP-16). HQ-7 verifies (drift = 0). |
| **R-5** | Dual-ascent τ may not track ρ* | Empirical band test on the **eligible-frame** timebase (PAPER §4.8, `W_win = 2000` eligible); if out of band, recalibrate `η_τ`/`ρ*`; `BelowNormFloor` stretches cannot ratchet τ (decided exclusion). |
| **R-6** | Persistence format compatibility | Schema `version` field; resume refuses mismatch (`PersistenceVersionMismatch`); migration path documented in WP-13. |
| **R-7** | Fixture realism / probe leakage | WP-14 deterministic generator with exact PAPER §9.2 scene/`Y_t`/transforms; WP-12 label-permutation invariance test (bit-identical events) + API-surface assertion. |
| **R-8** | Static scenes decay to stable `ABSTAIN` (HQ-1 semantics) | Accepted and specified: `ABSTAIN` counted as a token value in HQ-1; decay **proven** only under (StaticFrozen) (Lemma 2(iii-a)); under V1 learning it is an empirical hypothesis checked by the static control arm (Lemma 2(iii-b)). |
| **R-9** | Seeding may not reach `V` codes within the 600-eligible V0 cap on some seeds | Bounded `DEGRADED` path (§7.2): proceed with seeded subset `K ≥ 1`, `READY` reports reduced counts, unused POIDs never emitted. Empirical acceptance: fixture seeds `V` within cap on ≥4/5 seeds (WP-11/WP-12 monitors) — if systematically short, revisit `p_spawn` normalization/cap as a config change, never silently. |
| **R-10** | Frozen post-`READY` representation cannot track environmental drift within a version | Accepted v0 limitation (PAPER §10): adaptation requires explicit `VISION_RESET` + V0–V2 re-run. Documented non-claim; HQ-7 blank-drift guarantee is the compensating safety property. |

---

## 7. Bidirectional Traceability Matrix

**PAPER → WP:**
- §1 intent/scope → all WPs (constraint), WP-16 (boundary)
- §2 HQ-1..HQ-7 → WP-12 (tests), WP-05/06/07/09 (mechanisms), WP-14 (fixtures)
- §3 architecture VP-1..VP-9 → WP-02..WP-10 respectively
- §4.1 symbols/defaults (incl. `W_px`, `W_0` scale, `κ`, `N_warm`, `d²_max`, `guard_ns`) → WP-01 (config + validation invariants)
- §4.2 Lemma 1 → WP-04
- §4.3 init, West equations, Lemma 2/2′/4, Corollary, exact updates, preconditioned note → WP-05
- §4.4 Proposition 1, hysteresis, dormancy decay, residual cache + consistent recycle → WP-06, WP-08 (`r_t`)
- §4.5 Lemma 3, normalization, degree invariant, `N_i`, ABSTAIN-excluded state space → WP-07
- §4.6 stats + sentinel rules → WP-08
- §4.7 edge/adversarial table → WP-02 (invalid rows + context rule), WP-06, WP-07, WP-08, WP-09 (eligibility), WP-11 (timebase wiring)
- §4.8 eligible timebase, Theorem 1 + bypass bound, `φ∈[0,1]`, dual-ascent → WP-09; phase gating → WP-11
- §5 lifecycle (state machine, freeze, Proposition 2, reset schema) → WP-06, WP-10, WP-11, WP-13, WP-16; HQ-7 → WP-12
- §6 complexity/memory (f64 DCN, persistence size) → WP-04, WP-13, WP-12 (budgets), all VP WPs
- §7 curriculum, exact seeding probability, phase table, status mapping, handshake → WP-11; seeding fixture acceptance → WP-12, WP-14
- §8 interface (`VisionTokenEvent`, `VisionReadyEvent`, `VisionResetEvent`, `AbstainReason`, `VisionError`, sink + ack) → WP-01, WP-10, WP-11, WP-16
- §9 verification/fixture/`Y_t`/proof-matrix → WP-12, WP-14, WP-15
- §10 upgrade + R-10 limitation → R-1/R-2 (future WP)
- §11 refs → all

**WP → PAPER:**
- WP-01 → §4.1, §8.1; WP-02 → §4.7, VP-1; WP-03 → §6, VP-2; WP-04 → §4.1–4.2, VP-3; WP-05 → §4.3, VP-4; WP-06 → §4.4, §5, VP-5; WP-07 → §4.5, VP-6; WP-08 → §4.6, §4.7, VP-7; WP-09 → §4.8, VP-8; WP-10 → §8, VP-9; WP-11 → §7, §5.4, VP-1..9 wiring; WP-12 → §9, HQ-1..7; WP-13 → §5.4, §6, §7.3; WP-14 → §9.2; WP-15 → §1 conventions, E2c; WP-16 → §8.3, §5.4.

No orphan requirement and no orphan WP. Every rule added for findings F1–F8 has an owning WP, test, and CI gate above (F1→WP-06/11/13+HQ-7; F2→WP-01/05/06; F3→WP-08/09; F4→WP-11/12/14; F5→WP-12/14; F6→WP-04/13 + PAPER §6; F7→§1/§3/WP-15; F8→WP-05/07/12 proof-matrix audit).

---

## 8. Delivery Definition (Yes/No Acceptance Checklist)

Vision v0 foundation is **finished** only when every box is **YES**:

- [ ] All WPs WP-01..WP-16 merged with green CI (fmt, clippy, test; release tests) via the `vision-perception` job in `ci.yml`.
- [ ] All proven bounds (Lemma 1, Lemma 2(i)(ii)(iii-a), Lemma 2′/4, West `σ²≥0`, Corollary, Proposition 1, Proposition 2 freeze, Lemma 3, Markov normalization + degree invariant, Theorem 1 eligible regime + bypass bound, `φ∈[0,1]`, Theorem 2) verified by automated tests; Lemma 2(iii-b) and the dual-ascent/seeding claims verified only as labelled empirical hypotheses.
- [ ] HQ-1 through HQ-7 measured and passing on held-out seeded room streams with controls (CI-bound criteria for HQ-1/HQ-2; majority rule over 5 seeds where statistical; exact-zero drift for HQ-7).
- [ ] Five control conditions (static, token-order shuffle, (Z,Y) pairing shuffle, nuisance-only, adversarial burst) pass; label-permutation invariance holds bit-identically.
- [ ] Deterministic per-seed replay bit-identical (fresh run, checkpoint/resume incl. ring contents + lifecycle fields, mid-phase, mid-LIG, saturated/dormant/retired codebook, unacked-reset state).
- [ ] Seeding reaches `V` codes within cap on ≥4/5 fixture seeds, or the bounded subset-`K` `DEGRADED`→`READY` path is exercised and logged in tests.
- [ ] Operation-count `≤ 2.5e5`/frame and resident footprint `≤ 4 MB` (PAPER §6/§9.4; expected ≈1.04 MB).
- [ ] `src/unified/tool-catalog.json` (13 tools) byte-for-byte unchanged.
- [ ] Zero raw writes from vision to `active_inference` factors `A/B/C/D/E`.
- [ ] Token lifecycle: 0 silent POID meaning changes post-`READY` (drift exactly 0 over a normal V3 trajectory); explicit counted `VISION_RESET` with ack handshake.
- [ ] Host integration contract (WP-16) defined; implementation deferred with no schema change to frozen tools and no unused `soul-model` dependency edge.
