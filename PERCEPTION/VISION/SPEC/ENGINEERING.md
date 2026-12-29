# Vision v0 Foundation — Engineering Decomposition

**Document:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`
**Status:** Subordinated execution plan (docs-only; no implementation yet)
**Source of truth:** `PERCEPTION/VISION/SPEC/PAPER.md`
**Repository base:** `nexuss0781/Soul` (branch merge-base `main` @ `2ab2b2a`; `main` tip also carries the review harnesses — see WP-15 for verified repo facts)
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` remain unchanged.

Components in this document are labelled **VP-1 … VP-9** (Vision Pipeline stages) to avoid collision with the `active_inference` crate's internal `C1–C9` labels.

---

## 1. Execution Overview & Conventions

- **Crate root:** `PERCEPTION/VISION/` (package name `vision-perception`, edition `2024`, `rust-version = "1.89"`, `lints.rust.unsafe_code = "forbid"`, `lints.rust.missing_docs = "deny"`, `lints.clippy.all = "warn"` — lint table mirroring `active_inference`). **Version basis:** `1.89` is the **root workspace** MSRV (`Cargo.toml` at repo root declares `rust-version = "1.89"`); the `active_inference` crate itself declares `rust-version = "1.85"`. `vision-perception` follows the root-workspace floor because it joins the root workspace as a member (below); CI pins toolchain `1.89.0`, exactly as the existing `text-perception` job does.
- **Module tree:**
  ```
  PERCEPTION/VISION/
    Cargo.toml
    src/
      lib.rs            types.rs   config.rs   error.rs
      ingest.rs  (VP-1)  ring.rs      (VP-2)  dcn.rs    (VP-3)
      encoder.rs (VP-4)  vq.rs        (VP-5)  markov.rs (VP-6)
      stats.rs   (VP-7)  gate.rs      (VP-8)  adapter.rs(VP-9, owns sink trait)
      pipeline.rs (WP-11) persistence.rs (WP-13) sink.rs (WP-16 mock/host helper)
    tests/  (WP-12 verification harness)
    benches/ (operation-count budget, WP-15)
  ```
  `SPEC/` and `HARNESS/` are documentation siblings of the crate root and are **not** crate modules; no source file lives under them.
- **Workspace fit (implementation step, not in this docs PR):** mirror `Perception/Text` — add `"PERCEPTION/VISION"` to the root `Cargo.toml` `members` array (this is what makes `--package vision-perception` CI commands work from the repo root, as they do for `text-perception`). **No `soul-model` dependency is added in v0:** host integration is explicitly deferred (WP-16), so a `soul-model → vision-perception` dependency would be unused; the future host-integration WP adds it when the `UnifiedAgent` seam is implemented. No edit to the 13 tool schemas either way.
- **Determinism:** all randomness flows through the PAPER §4.3 SplitMix64 streams (`config.seed`, domains 0/1 in-pipeline, 2 in WP-12 estimators, 16/17/18 in WP-14 fixtures); no other entropy source exists in the crate.
- **No dependency on `Perception/Text`** beyond shared intent; vision is an independent crate with zero external dependencies (std only).
- **No edits to `active_inference` internals:** integration uses only the public `Observation` (`usize`) and `FactoredSpace` APIs.

---

## 2. Work-Package Contracts (full template)

Each WP includes: objective, scope, I/O & interfaces, math to implement, file, deps, complexity, test plan, CI gates, acceptance/DoD.

### WP-01 — Core Types, Config & Error Contracts
- **Objective:** Define `VisionFrame`, `VisionConfig`, `VisionTokenEvent`, `AbstainReason`, `VisionStatus`, `VisionPhase`, `CodeState`, overlay-flag constants, `VisionReadyEvent`, `VisionResetEvent`, `VisionError`, the deterministic RNG (SplitMix64, `finalize`, `stream_seed`, uniform mapping — PAPER §4.3 normative), and all error variants; lock every symbol and default in PAPER §4.1.
- **In-scope:** type definitions, config defaults table with validation, determinism seeding. **Out-of-scope:** any algorithm.
- **I/O:** input `VisionConfig` (every §4.1 symbol, incl. `seed: u64` default `0` and `cap_mult` default `4`); output the above types. **Interfaces:** consumed by every other WP.
- **Types/enums (exact):** `AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, PixelOutOfRange, FrameGapExceeded}`; `VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}`; `VisionPhase ∈ {V0Seed, V1Emerge, V2Calibrate, V3Ready}`; `CodeState ∈ {Unseeded, Active, Dormant, Retired}`; overlay flags `STARVE_VALID=1, STARVE_ELIGIBLE=2, CAP_V0=4, CAP_V1=8, CAP_V2=16, RHO_BAND=32` (`u16`); `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected_schema, found_schema}, StreamStateInvalid}`; `VisionResetEvent{version, reset_count, frame_id, timestamp_ns}`; `VisionReadyEvent{status, phase, version, reset_count, codes_seeded, codes_active, overlay_flags, frame_id, timestamp_ns}`. Two distinct version fields: checkpoint `schema_version: u32` (WP-13) vs token-lifecycle `version: u64` (events) — never conflated.
- **RNG constants (exact):** increment/γ `0x9E3779B97F4A7C15`, multipliers `0xBF58476D1CE4E5B9`, `0x94D049BB133111EB`; domains `0=W0, 1=spawn, 2=estimator permutations, 16=fixture scene, 17=fixture transforms, 18=fixture timing`.
- **Invariants to encode:** `token_id ∈ 0..=V`; `surprisal ∈ [0, s_max] ∪ {s_floor}` with `s_floor = ln V`, `s_max = ln(1/(α0(1−λ)) + V)`; `k_max < V`; `τ_min < τ_max`; `w_s+w_r+w_I+w_c = 1` (each ≥ 0); `λ ∈ (0,1)` strictly; `ε0, norm_floor > 0` with `norm_floor > ε0`; `κ ∈ (0,1]`; `s_W0 > 0` (derived, not configurable); `N_warm ≥ 1`; `n_dead ∈ (0, 1−γ)`; `ρ* ∈ (0,1]`; `β_w, β_c, γ ∈ (0,1)`; `guard_ns > 0`; `cap_mult ≥ 1`; `B_cap ≥ 1`; `η_W, η_p, η_τ, λ_w, δ_h ≥ 0`; `α0 > 0`; `Δt_max > 0`; `seed` any `u64` (no constraint); config validation rejects any out-of-range value with `ConfigInvalid` (the identical validation is reused for resume-adopted live config in WP-13, plus its state-dependent `‖W‖_F ≤ W_max` check).
- **File:** `types.rs`, `config.rs`, `error.rs`. **Deps:** none. **Complexity:** `O(1)`.
- **Test plan:** unit (invariant assertions on construction); property (validation rejects every out-of-range field, incl. every F/R-round default); **test vectors** (PAPER §4.3: `stream_seed(0,0,0)=0`, `stream_seed(0,1,0)=0xe220a8397b1dcdaf`, `stream_seed(0,0,1)=0xf2fea5823ed3a667`; SplitMix64-from-0 first three words; spawn uniforms for seed 0); determinism (fixed seed → fixed streams). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every PAPER §4.1 symbol present with documented domain and default; RNG vectors pass; `cargo test` green; `missing_docs` satisfied.

### WP-02 — Stream Ingest & Quality Gate (VP-1)
- **Objective:** Validate raw frame `x_t ∈ [0,1]^{H×W_px×C}`, finiteness, **range**, dimension, timestamp monotonicity and gap; emit `AbstainReason` with fixed precedence; own the previous-arrival timestamp state; signal context reset on invalid frames.
- **I/O:** `VisionFrame` + `τ_prev_arrived: Option<u64>` (state owned here, persisted by WP-13) in; `Result<ValidFrame, AbstainReason>` + updated `τ_prev_arrived` out. **Interfaces:** to WP-03 (ring), WP-11 (context-reset signal clearing `z_prev`/`h_prev`), WP-13 (persist meta + `τ_prev_arrived`).
- **Math/rules (exact, precedence first-match):** (1) wrong dims → `DimensionMismatch`; (2) any NaN/Inf pixel → `NonFinitePixel`; (3) any finite pixel `< 0` or `> 1` → `PixelOutOfRange` (this is what licenses Lemma 4's `[0,1]` domain); (4) `τ_t < τ_prev_arrived` → `CorruptFrame` + context reset (non-strict — equal timestamps valid); (5) `τ_t − τ_prev_arrived > Δt_max` → `FrameGapExceeded` + context reset. `τ_prev_arrived ← τ_t` after checks on **every** arrived frame. ResetHold/no-Active are pipeline-level reasons (WP-11), never produced here.
- **File:** `ingest.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(1)` mem.
- **Test plan:** unit (valid/invalid/corrupt/NaN/Inf/out-of-range-above/out-of-range-below/gap/non-monotonic/duplicate-timestamp; precedence pairs e.g. NaN+out-of-range → `NonFinitePixel`, wrong-dims+NaN → `DimensionMismatch`; every invalid row clears context, no valid row does); property (never emits a learning update on invalid; range validation precedes all downstream math); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** all rows of PAPER §4.7 ingest-related entries satisfied incl. `PixelOutOfRange`; zero panic on adversarial input.

### WP-03 — Bounded Temporal Ring Buffer (VP-2)
- **Objective:** Store raw frames + metadata, capacity `B_ring=16`, for replay/contrastive calibration. (Stores **raw f32 `[0,1]` frames**, DCN computed on read.)
- **Element type (exact):** per slot: `frame: [f32; 4096·3]` (48 KB) + `timestamp_ns: u64` + `frame_id: u64` (16 B metadata) = 49,168 B/slot; 16 slots = 786,688 B ≈ **0.79 MB** — matches PAPER §6.
- **I/O:** `ValidFrame` in; `RingSlot` stored; `get(t−1)` out. **Interfaces:** to WP-11 (runtime store-and-forward wiring), WP-13 (ring contents persisted; cleared on `VISION_RESET`). Note: DCN (WP-04) is a pure per-frame transform with **no dependency on this WP**; the ring sits on the runtime dataflow path (VP-1 → VP-2 → VP-3) wired by WP-11. The predictive path never reads the ring for `h_prev` (PAPER §4.3 provenance rule).
- **Math:** fixed-capacity ring; no growth; index modulo `B_ring`.
- **File:** `ring.rs`. **Deps:** WP-01. **Complexity:** `O(P)` read/write, `O(B_ring·(P·C·4+16))` mem.
- **Test plan:** unit (wrap-around, capacity bound, metadata round-trip, reset-clear); property (allocation never exceeds bound); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** memory formula matches PAPER §6; no heap realloc after init.

### WP-04 — Divisive Contrast Normalization + Patch Summaries (VP-3)
- **Objective:** Global per-channel standardization (PAPER §4.2, Lemma 1, **population** mean/variance) **and sole ownership of the canonical patch-summary map** producing `u_t` (PAPER §4.1). One owner: summaries are computed here; WP-05 consumes `u_t`.
- **I/O:** raw frame in; `x̃_t ∈ R^{H×W_px×C}` (f64, **unbounded**) and `u_t ∈ R^M` out to WP-05. **Interfaces:** from WP-01 only (pure per-frame transform; runtime frame supply wired by WP-11); to WP-05.
- **Math:** `x̃ = (x−μ_c)/sqrt(σ²_c+ε0)` with population `σ²_c` (divide by `P`); per-patch means + population variances (divide by 64) concatenated patch-major/channel-inner per PAPER §4.1; affine-invariance Lemma 1; output well-definedness from the `ε0` floor.
- **File:** `dcn.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(P·C·8)` mem (f64 output: 4096·3·8 = 98,304 B ≈ 0.098 MB — matches PAPER §6).
- **Test plan:** unit (Lemma 1 invariance within `1e-3` for gains `a∈[0.5,2]`, offsets `b∈[−0.25,0.25]`); canonical-map golden test (fixed input frame → exact `u_t` vector, incl. patch order and population denominators); edge (constant channel → `ε0` floor path, finite output); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** Lemma 1 test passes; golden `u_t` matches PAPER §4.1; memory `O(P·C·8)`; no range claim on `x̃` beyond finiteness.

### WP-05 — Online Predictive Linear Encoder (VP-4)
- **Objective:** Implement initialization, forward pass, EMA-Welford statistics, and exact updates of PAPER §4.3 in the exact §4.8 order, **phase-gated** (statistics and encoder updates frozen in V2/V3).
- **I/O:** `u_t` (WP-04), cached `h_prev`, **`phase: VisionPhase`** in; `h_t`, `z_raw_t`, `BelowNormFloor` flag, updated stats out. (No ring access — cached `h_prev` per provenance rule.) **Interfaces:** from WP-04 (frame supply wired at runtime by WP-11); to WP-06 (VQ input), WP-08 (residual inputs), WP-13 (`W`, stats, `p`).
- **Initialization (exact):** `W_0`: row-major entries `s_W0 · (Σ_{12} u − 6)` (sum-of-12-uniforms, PAPER §4.3) from SplitMix64 seeded `stream_seed(seed, 0, reset_count)`, then `Π_{F,max}`; assert `0 < ‖W_0‖_F ≤ W_max`. `p_0 = 0`. `(μ_W, σ²_W) = (0, 0)`.
- **Math (exact order, pre-update snapshots throughout):** (1) `z_raw = W_t u_t`; (2) `ẑ = (z_raw − μ_{W,t})/sqrt(σ²_{W,t}+ε0)` with **pre-update** West stats; (3) `h = ẑ/max(‖ẑ‖, ε0)`; (4) `‖ẑ‖ < norm_floor` → `BelowNormFloor`; (5) West update `μ ← β_w μ + (1−β_w) z_raw`; `σ² ← β_w σ² + β_w(1−β_w)(z_raw−μ_old)²` **iff phase ∈ {V0,V1}** (valid frames; bitwise frozen in V2/V3); (6) **iff phase = V1 ∧ admitted ∧ `h_prev` exists**: with pre-update snapshots `p_t, W_t, (μ_{W,t},σ²_{W,t})`: `e^p_t = p_t⊙h_prev − sg(h_t)` (defined **before** use, always pre-update `p_t`); `p ← clip(p_t − η_p e^p_t⊙h_prev, [−1,1])`; `ŷ = μ_{W,t} + sqrt(σ²_{W,t}+ε0)⊙sg(p_t⊙h_prev)`; `e^raw = z_raw − ŷ`; `W ← Π_{F,max}((1−η_Wλ_w)W_t − η_W e^raw u^T)`.
- **Proof obligations implemented as tests:** Lemma 2(i)(ii) both branches; Lemma 2(iii-a) under (StaticUpdatingStats) via the WP-12 StaticDecay configuration (constant `W`, identical frames, stats updating → finite-step `BelowNormFloor` crossing); Lemma 2′; West `σ² ≥ 0`; Lemma 4 (domain enforced by WP-02 range rule); Corollary; `‖p‖_∞ ≤ 1`; **bitwise freeze of `(μ_W,σ²_W)` across V2/V3 frames** (state-hash equality over a V2/V3 run).
- **File:** `encoder.rs`. **Deps:** WP-01, WP-04. **Complexity:** `O(P + D·M)` time, `O(D·M+D)` mem.
- **Test plan:** (a) **split numeric gradient-check**: (i) data-gradient — finite differences of `½‖z_raw − ŷ‖²` w.r.t. sampled `W` entries vs `−η_W e^raw u^T` direction; (ii) full-gradient — finite differences of `L^W_t` **including** `λ_w/2‖W‖²` vs the implemented step; both within `1e-4` (planned verification); (b) unit (Lemma 2 branches, init invariants, **W_0 test vectors**: first four pre-projection entries for seed 0 per PAPER §4.3, `‖W_0‖_F ≤ W_max` over many seeds); (c) property (Lemma 2′, Lemma 4, Corollary, `p`-invariant, West `σ²≥0`, **V2/V3 stats-freeze bitwise**); (d) edge (initialized-stats first frame finite+valid direction; zero-`z_raw` → `BelowNormFloor`; zero-variance patch; extreme gain); (e) determinism (same seed → bit-identical `W_0`/trajectory; reset reproducibility: `W_0(reset_count=1)` equals vector for `stream_seed(seed,0,1)`). **CI gates:** fmt, clippy, test (incl. gradient-check + vector tests).
- **Acceptance/DoD:** both gradient checks pass within `1e-4`; initialization/order/phase-gating exactly as PAPER §4.3/§4.8; preconditioned-gradient wording (no "same update" claim); no false `Var=1`/collapse/convergence claims anywhere.

### WP-06 — EMA Vector Quantizer & Codebook Manager (VP-5)
- **Objective:** Assignment over **Active codes only** for every eligible frame; hysteresis; V1 EMA + dormancy decay; consistent dead-code recycling via the bounded residual cache (owned here); READY freeze enforcement; within-V1 admitted counter.
- **I/O:** `h_t`, `g_t`, `phase`, `z_prev?`, detector-freeze signal, **`r_t: Option<f64>` (from WP-08)** in; `z_t`, distortion `D_t`, slot states out. **Interfaces:** from WP-05, WP-08 (`r_t`); to WP-09, WP-10, WP-11, WP-13.
- **Math (exact):** `z^cand = argmin_{k Active}‖h−c_k‖²` (lowest index breaks ties); hysteresis `δ_h` against `z_prev` iff still `Active`; `D_t = ‖h_t − c_{z_t}‖²` (pre-update) recorded by WP-11 into the V1 ring; `usage_{z_t} += 1` **iff phase ∈ {V1,V2}** (frozen at READY). Seeding state: `m=(1−γ)h`, `n=1−γ`, `c=h`, `usage=0`, `state=Active`. EMA (V1 admitted): selected-code update; other Active codes decay `m,n ← γ·(·)` (ratio/`c` unchanged); crossing `n < n_dead` → `Dormant` (freeze `m,n,c`). Residual cache (owned here; cleared at V1 entry; `present=false` initially, `r_best` undefined while absent): on V1 admitted frames with `r_t` defined, strict-`>` replacement (earlier frame wins ties). Recycle (V1, `v1_admitted ≥ N_warm` — counter owned here, reset at V1 entry, incremented on admitted V1 frames only — lowest-index `Dormant`): reset `m=(1−γ)h_best`, `n=1−γ`, `c=h_best`, `usage=0`, `state=Active`, cache cleared; invariant `c=m/max(n,ε0)`; `generation_k` untouched. V1-exit invariant: ≥1 `Active` (revive lowest-index `Dormant` from cache/`h_prev` if none). READY transition: `Dormant`/`Unseeded → Retired`, `Active` stays; post-READY all mutation paths unreachable (asserted). Proposition 1 (`‖c_k‖ ≤ 1`).
- **File:** `vq.rs`. **Deps:** WP-01, WP-05, WP-08. **Complexity:** `O(V·D)` time (assignment dominates the `O(V)` dormancy decay), `O(V·D)` mem.
- **Test plan:** unit (Proposition 1 incl. after recycle; hysteresis; dormancy trigger + frozen dormant state; recycle only in V1 after within-V1 warm-up — V0 admissions do not count (regression test); cache present-flag semantics incl. empty-cache no-op; assignment never returns `Dormant`/`Retired`/`Unseeded`; usage increments in V1/V2, frozen in V3); property (post-READY: `c,m,n,usage,states`, cache bitwise frozen over a long V3 trajectory — HQ-7 ingredient; saturation → nearest Active, no new POID); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** state machine of PAPER §5.2 exactly implemented; post-READY freeze assertion holds; HQ-4 utilization reachable in V1.

### WP-07 — Bounded-Degree Dirichlet Markov Predictor (VP-6)
- **Objective:** Implement the normalized bounded-degree predictor over the `V` eligible tokens (`ABSTAIN` excluded as a state) with explicit residual mass (no eviction step exists). **Outputs probabilities only** — surprisal `s_t` is owned by WP-08.
- **I/O:** `(z_prev?, z_t, g_t, phase)` in; `P̂_t` (probability of the actual `z_t` under the pre-update distribution) and row/`N_{z_prev}` reads out. **Interfaces:** from WP-06 (tokens via WP-11); to WP-08 (`P̂_t`, `N_i`), WP-13.
- **Math:** PAPER §4.5 — state space `S = {0,…,V−1}`; tracked map per source (degree ≤ `k_max`), residual mass `ρ_i` over untracked destinations, escape `α_0`, normalizer `Z_i = W_i + ρ_i + Vα_0`; update **only on admitted frames in V2/V3 ∧ `z_prev` exists**, order decay → increment; `N_i` increments per update; **invariant `|tracked_i| ≤ k_max < V` (induction)**; Lemma 3 (`s_floor = ln V`, `s_max = ln(1/(α0(1−λ)) + V)`); **mass accounting:** normalization over all `V` — `Retired`/`Unseeded` destinations receive escape+residual mass but are never emitted (PAPER §4.5 corrected statement); lifecycle (`VISION_RESET` clears tables + `N_i` + `W_i`).
- **File:** `markov.rs`. **Deps:** WP-01. **Complexity:** `O(k_max)` time, `O(V·k_max)` mem.
- **Test plan:** unit (normalization `Σ_j P̂ = 1` over `V` destinations after decay+increment in randomized orders/tracked-set states; mass-on-unreachable-set quantification matching the corrected statement; Lemma 3 positivity/finite surprisal incl. `λ=1` branch; degree invariant; uniform prior on fresh state; no update in V0/V1 or without `z_prev`; `ABSTAIN` index `V` never enters tables); property (every PAPER §4.7 row finite via WP-08 composition); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** algebraic normalization identity encoded as a property test; single owner of probabilities (no `s_t` here, no duplicate with WP-08); no eviction code path exists.

### WP-08 — Surprisal, Residual & Epistemic Estimator (VP-7)
- **Objective:** Compute `s_t`, `u_t^res`, `I_t`, `r_t` and maintain residual Welford statistics, with the §4.7 sentinel rules and V0/V1-only residual-stats updates.
- **I/O:** `h_t, p_t, h_prev?` (WP-05), `P̂_t, N_{z_prev}, has_prev` (WP-07), **`eligible: bool, phase: VisionPhase`** in; `s_t, u_t^res, I_t, r_t: Option<f64>` out. **Interfaces:** from WP-05, WP-07; to WP-09; `r_t` forwarded to WP-06's cache (via WP-11 wiring).
- **Math:** PAPER §4.6 — `s_t = −ln P̂_t` (sentinel `s_floor` when no `z_prev`); `r_t = ‖h_t − p_t⊙h_prev‖` when `h_prev` exists else `None` (`u^res=0` sentinel); `u^res` from **pre-update** West residual stats (`β_w`, init `(0,0)`); residual stats update **iff phase ∈ {V0,V1} ∧ eligible ∧ `r_t` defined** (bitwise frozen in V2/V3); `I_t = 1/(N_{z_prev}+1)` (`N:=0` → `I=1` when no `z_prev`).
- **File:** `stats.rs`. **Deps:** WP-01, WP-05, WP-07. **Complexity:** `O(D+k_max)` time, `O(D)` mem.
- **Test plan:** unit (`s_floor` at first-eligible/post-gap/post-reset; sentinel zeros on abstaining/invalid rows; residual stats untouched by abstentions **and** bitwise frozen across V2/V3 — property tests over mixed-phase streams); property (uncertainty decays with `N_i`; residual_z ≥ 0; all fields finite per Corollary/Lemma 3). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** sole owner of `s_t`; every emitted event has finite `surprisal`, `residual_z`, `epistemic_uncertainty`; sentinel behavior matches PAPER §4.7 row-for-row.

### WP-09 — Learning Input Gate (VP-8)
- **Objective:** Implement persistence `c_t` (with `κ`), score `φ_t` (**computed on every eligible frame in both modes**), token bucket, and dual-ascent `τ` on the **single eligible-frame timebase** (PAPER §4.8), mode selected by phase input.
- **I/O:** `s_t, u_t^res, I_t, z_t, z_prev?, eligible_t, phase` + bucket/τ/c state in; `g_t`, `φ_t`, `gate_threshold = τ_t`, updated `b, τ, c` out. **Interfaces:** from WP-08; to WP-10 (`admitted_to_learning`, `gate_score`, `gate_threshold`), WP-13 (`b, τ, c_t` persisted).
- **Math (exact order, eligible frames only; ineligible frames leave gate state untouched and `g=0`):** `c_t` update (`consistent_t` per PAPER §4.8) → `φ_t` → mode branch: bypass (V0/V1): `g=1`, `b ← min(B_cap, b+ρ*)`, `τ` held at `τ_min` (φ still computed/emitted); bucket-governed (V2/V3): refill → admission `(φ_t ≥ τ_t) ∧ (b' ≥ 1)` → consume → `τ` dual-ascent **only in V2** (V3 frozen). `φ_t ∈ [0,1]` lemma. Theorem 1: `A ≤ B_cap + ρ*·E` (eligible count `E`, bucket-governed only); bypass: `A = E_T ≤ T`. Initial state `b_0=B_cap, τ_0=τ_min, c_0=0`. `BelowNormFloor` stretches do not move `τ` (decided exclusion, PAPER §4.8).
- **File:** `gate.rs`. **Deps:** WP-01, WP-08. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (Theorem 1 under adversarial noise burst on the eligible subsequence **in governed mode**; bypass admits all eligible and still emits finite `φ_t ∈ [0,1]` with threshold `τ_min`; bucket never negative; refill capped; ineligible stretches — invalid **and** `BelowNormFloor` — leave `b/τ/c` bitwise unchanged; `ABSTAIN` never admitted; first-eligible `consistent=false`, `c=0`); property (static control → eligible count → 0, admissions 0; `φ∈[0,1]` over randomized streams); **empirical hypothesis test** (dual-ascent tracks `ρ*` within `[0.5ρ*, 1.5ρ*]` over trailing `W_win=2000` **eligible** frames — labelled hypothesis, not proof). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** one timebase everywhere; `φ_t` defined in both modes; Theorem 1 holds in its stated regime (never claimed in bypass); unproved "converges" claims absent from acceptance wording.

### WP-10 — Output Adapter (VP-9) — owns `VisionObservationSink`
- **Objective:** Emit `VisionTokenEvent` (plain `usize` token ids); **define and own the `VisionObservationSink` trait** (`emit` + `on_reset`); pass through `VisionReadyEvent`/`VisionResetEvent`. **Zero dependencies (std only): this crate never imports `active_inference`** — mapping `o_t` to `active_inference::Observation` and host-side `FactoredSpace` composition are host-owned (WP-16; PAPER §8.2).
- **I/O:** token/gate values (WP-06/WP-09), **`status, phase, version, reset_count, codes_seeded, codes_active, overlay_flags` as plain value arguments supplied by the orchestrator (WP-11)** in; `VisionTokenEvent` out; `o_t` + events to sink. **No import of WP-11** (values only — the WP-10↔WP-11 cycle is dissolved by construction). **Interfaces:** from WP-06, WP-09; to WP-11 (called by), WP-16 (trait consumer).
- **Math:** `N_O = V+1`; `o_t = z_t` (active) or `V` (`ABSTAIN`); host-side `FactoredSpace` composition is **not** performed here (PAPER §8.2); `event_boundary` per PAPER §8.1; `abstain_reason` truth table (PAPER §8.1 incl. `NotReady` computed-token case and `PixelOutOfRange` in the invalid set); `gate_score` from WP-09 in both modes.
- **File:** `adapter.rs` (trait defined here). **Deps:** WP-01, WP-06, WP-09. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (`token_id ∈ 0..=V`; `ABSTAIN` sentinel; full §8.1 truth-table combinations incl. bypass-mode eligible events with finite `gate_score` and pre-READY `NotReady` computed tokens; version/overlay propagation); integration (adapter feeds a mock sink incl. `on_reset` delivery without touching `A/B/C/D/E`). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** zero raw factor writes; frozen 13-tool hash unchanged by this crate; trait has exactly one defining owner (this WP).

### WP-11 — First-Learning Curriculum Orchestrator (V0–V3) + Eval Mode
- **Objective:** Drive V0 seed → V1 emerge → V2 calibrate → V3 ready exactly per PAPER §7.2 component table and the §4.8 pseudocode order: streaming k-means++ seeding (exact probability, `domain=1`), phase exit estimators (§7.2.1), valid-frame caps and V0 starvation hold, overlay flags, READY freeze, ready/reset handshake; wire VP-1…VP-9 at runtime; provide the read-only evaluation mode (PAPER §8.4).
- **I/O:** frame stream in (timestamp state via WP-02); `VisionTokenEvent` + `VisionStatus`/`VisionReadyEvent`/`VisionResetEvent` out; `request_reset()` / `acknowledge_reset(version)` host API; `run_eval(frames) -> Vec<VisionTokenEvent>` (snapshot-based, §8.4; mutates no trained state). **Interfaces:** **directly composes WP-02..WP-10** (calls ingest, ring, DCN/summaries, encoder, VQ, Markov, stats, gate, adapter — every edge is a direct import/composition, see §3); forwards `r_t` WP-08→WP-06; passes status/version values **into** WP-10; to WP-12, WP-16 (sink registration uses WP-10's trait — no WP-16 import).
- **Math:** PAPER §7/§4.8 — seeding `p_spawn = min(1, d²/4)` (one unconditional `domain=1` draw per eligible V0 frame; zero-code `p=1`); estimator rings (distortion 1000, surprisal 1000, admissions 2000) with §7.2.1 formulas; caps (eligible 600/3000/3000; valid ×`cap_mult`); V0 `K=0` hold (counter reset + `v0_hold_count`); overlay raise/clear per §7.3 table (`STARVE_*` guards on `τ_last_valid`/`τ_last_eligible`); status precedence `RESET > DEGRADED > phase`; READY freeze action (§5.3).
- **File:** `pipeline.rs`. **Deps:** WP-01 (types/config/events imported directly), WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (all direct — the orchestrator imports each stage; none is merely transitive). **Complexity:** per-frame `O(P+D·M+V·D)`; bounded phases.
- **Test plan:** unit (phase transitions incl. every cap-not-met path and the V0 `K=0` hold on an all-`BelowNormFloor` valid stream — bounded, `DEGRADED`, resumes when eligible frames arrive; seeding (`d²=0` never spawns; probability vs seeded stream; draw consumption = 1/eligible frame incl. first); distortion-plateau/`U`/`ΔS`/`ρ̂` computations vs hand-computed sequences; overlay raise/clear per flag; status precedence; reset/ack handshake incl. stale-ack rejection → `StreamStateInvalid`; eval mode leaves snapshot hash unchanged); integration (end-to-end deterministic per seed; `READY` only after V2 exit **or** its cap path with `CAP_V2` reported; post-READY freeze bitwise — HQ-7 ingredients); determinism (replay bit-identical). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** V0–V3 state machine executable without hidden choices (PAPER §7.2/§7.2.1 row-for-row); failure/starvation paths bounded and tested; no undefined state on any input stream.

### WP-12 — Verification, Control & Complexity Harness
- **Objective:** Implement HQ-1..HQ-7 with the exact estimators of PAPER §7.2.1/§9, the control arms, label-isolation and eval-mode invariance checks.
- **I/O:** fixture streams (WP-14) + implementation in; evidence (test output/metrics) out. **Interfaces:** from WP-11, WP-13, WP-14.
- **Math:** PAPER §9 — operation-count `≤ 2.5e5`/frame (CI counting harness over a fixed 2000-frame segment); footprint `≤ 4 MB` (expected 946,598 B ≈ 0.95 MB); Wilson 95% CIs (formula PAPER §9.2) for HQ-1 (jitter-arm temporal agreement, lower ≥ 0.90) / HQ-2 (baseline flip, upper ≤ 0.15), per seed, ≥4/5 seeds; MI with the exact James–Stein-type shrinkage formula + 200-permutation `domain=2` null (190th order statistic) for HQ-3; plug-in entropy/`ln K_seeded` + `U` for HQ-4; frozen-predictor held-out `ΔS` + shuffle sanity for HQ-5; HQ-7 frozen-set drift (§9.5).
- **File:** `tests/` + `benches/`. **Deps:** WP-11, WP-13, WP-14. **Complexity:** `O(T·(P+D·M+V·D))` per run, amortized `O(1)`/frame.
- **Test plan:** all HQ properties; control arms: **StaticDecay** (Lemma 2(iii-a) exact configuration — asserts decay; would fail under frozen stats), **StaticLearning** (iii-b empirical constancy), token-order shuffle (`ΔS_shuf`), (Z,Y) pairing shuffle (HQ-3 null), nuisance-only (HQ-2), jitter (HQ-1), noise-burst post-`READY` (Theorem 1 segment bound); per-split eligible-fraction + label-balance assertions; **label-permutation invariance** (bit-identical events) + API-surface assertion; **eval-mode snapshot-hash invariance** (trained state unchanged by `run_eval`); HQ-7 incl. deterministic reset-sensitivity vectors for seeds 1–5; 5-seed determinism; operation-count + footprint budgets; proof-vs-empirical matrix audit against PAPER §9.1. **CI gates:** fmt, clippy, test, `cargo test --release` (release step specified in WP-15 as an addition, not a mirror claim); artifact upload likewise specified there (no pre-existing upload step exists in `ci.yml` today — see WP-15).
- **Acceptance/DoD:** all gates green; proof matrix matches PAPER §9.1; frozen-tool hash invariant checked.

### WP-13 — Vision State Persistence / Checkpoint–Resume
- **Objective:** Versioned, checksummed, deterministic save/restore of **all** vision state (PAPER §5.4), sufficient for exact mid-phase/mid-window resume.
- **State schema (exact):** header (`schema_version: u32 = 1` — distinct from lifecycle `version: u64`; dims; full `VisionConfig` incl. `seed`); encoder `W` + Welford `(μ_W, σ²_W)`; predictor `p`; residual stats `(μ_r, σ²_r)`; codebook per slot: `state`, `c_k`, `m_k`, `n_k`, `usage_k`, `generation_k`; pipeline: `phase`, `overlay_flags`, lifecycle `version`, `reset_count`, unacknowledged-reset flag, `codes_seeded`, `v0_hold_count`; caches `h_prev` (+exists), `z_prev` (+exists), residual cache (`present, h_best, r_best, frame_id_best`); Markov per source: tracked entries (dest+weight), `ρ_i`, `W_i`, `N_i`; LIG `b`, `τ`, `c_t`; **rings**: distortion (1000×f64 + fill), surprisal (1000×f64 + fill), admissions (2000×u8 + fill); **counters**: `next_frame_id`, total/eligible/admitted, per-phase eligible/valid counts, `v1_admitted`, `scored_in_V2` (V2 scored-transition count, PAPER §7.2.1); **timestamps**: `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` (each Option); RNG states (both SplitMix64 stream states, domains 0/1); ring contents (all 16 slots with metadata).
- **I/O:** live state in; byte stream out; restore. **Interfaces:** from WP-02..WP-10 (state owned by each stage, serialized here); to WP-12 (resume tests). **Deps:** WP-01 (schema types), WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct: each stage's state is (de)serialized here).
- **Format & refusal semantics:** `VISION-CHK-v1`, big-endian fields, length-prefixed vectors, trailing **FNV-1a64 checksum** (8 B big-endian u64 over every preceding byte — header + body in file order) — the repo's hand-written checkpoint convention (`src/memory/format.rs` `fnv1a64`: offset `0xcbf29ce484222325`, prime `0x100000001b3`; vectors `""→0xcbf29ce484222325`, `"a"→0xaf63dc4c8601ec8c`, `"foobar"→0x85944171f73967e8`; whole-mind checkpoint `SPECS/UNIFIED_DESIGN.md` §6). Resume validation order — **every failure leaves persisted state untouched (no mutation)**: (1) header `schema_version` mismatch → `PersistenceVersionMismatch{expected_schema, found_schema}`; (2) FNV-1a64 verify → `PersistenceCorrupt`; (3) immutable-group difference vs live config → `StreamStateInvalid`; (4) live-config validation (full WP-01/PAPER §4.1 domain set incl. `norm_floor > ε0`, `n_dead ∈ (0,1−γ)`, `τ_min < τ_max`, `k_max < V`, weights ≥ 0 summing to 1, `B_cap ≥ 1`) **plus** the state-dependent `‖W_persisted‖_F ≤ W_max(live)` check → `ConfigInvalid`; (5) apply. **`allow_config_change`:** when true, resume accepts differing config in the *mutable* group {`η_W, η_p, λ_w, γ, n_dead, N_warm, δ_h, β_w, β_c, λ, α0, η_τ, ρ*, B_cap, τ_min, τ_max, κ, w_s/w_r/w_I/w_c, norm_floor, ε0, W_max, guard_ns, Δt_max, cap_mult, seed`} (live values adopted for those fields; persisted RNG states retained, so a `seed` change affects only future resets/`W_0` redraws); any difference in the *immutable* group {`H, W_px, C, p_patch, D, V, M, G, k_max, B_ring, W_win`} → `StreamStateInvalid` (no mutation), regardless of `allow_config_change`. `allow_config_change` never waives validation steps (1)–(4) — an invalid live config is rejected with `ConfigInvalid` even when adoption is permitted.
- **Complexity/size:** `O(B_ring·(P·C·4+16) + D·M·8 + V·(2·D·8+25) + V·(k_max·12+25) + windows)` bytes/time per save; 946,878 B total ≈ 0.95 MB (ring 786,688 B + `W` 98,304 B + stats/`p` 784 B + codebook 34,368 B + Markov 7,744 B + rings 18,012 B + caches/counters/timestamps/RNG/header/checksum 978 B) — per-field table in PAPER §6; `O(1)` steady-state/frame.
- **Test plan:** mid-V0/V1/V2/V3 save/resume (identical continuation incl. partially-filled rings); mid-LIG; mid-window (distortion/surprisal/admission rings partially filled); saturated + dormant/retired slots; unacked-reset state; **fresh-run vs resume bit-identical** (event streams, checkpoints, incl. ring contents, generations, timestamps, overlay flags); corrupt/schema-mismatch/immutable-config-change → safe refusal without mutation; mutable-group change with `allow_config_change` resumes with live rates; FNV-1a64 test vectors (`""`, `"a"`, `"foobar"` per `src/memory/format.rs`) and tamper refusal (`PersistenceCorrupt`, no mutation); invalid-live-config resume (`norm_floor ≤ ε0`, `n_dead ≥ 1−γ`, `τ_min ≥ τ_max`, `k_max ≥ V`, weights ≠ 1, `W_max < ‖W_persisted‖_F`) → `ConfigInvalid` without mutation even under `allow_config_change`. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** exact resume including ring contents, windows, timestamps, and all lifecycle fields; no silent field drift; corruption/incompatibility handled without state mutation.

### WP-14 — Seeded Room-Stream Fixture & Ground-Truth/Eval Generator
- **Objective:** Deterministic seeded room stream exactly per PAPER §9.2 + controlled variants + probe-only `Y_t` (never leaked to the algorithm).
- **In-scope (exact, PAPER §9.2 normative):** two-tone room (wall `(128,128,128)` / floor `(80,80,80)`, boundary `42 + j`, `j∈{−2,…,2}` = first scene-stream (`domain=16`) draw); object A (red disk r=5, Lissajous periods 311/197, `φ` = second draw), B (blue square, pixel-center rule), C (green bar), fixed draw order A,B,C; B/C init draws in stated order with `|v|≥0.3` rejection redraws; componentwise bbox reflection (`lo=h, hi=64−h`); `Y_t` quadrant inequalities (`<32` else right/bottom) on a separate channel returned only to WP-12; timing stream (domain 18, shared across arms); arms: base (no draws), jitter (domain 17, `arm_id=1`: `Δx,Δy` then zero-fill translate), nuisance (`arm_id=2`: `g,b` per frame + Box–Muller `σ=0.03`, clamp order and byte quantization per PAPER §9.2), burst (`arm_id=3`: `σ=0.5` on control-segment positions `[1000,1200)` only, PAPER §9.2/§9.3(g)); static inputs are WP-12 harness constructions (single repeated frame), not generator arms (shuffles are WP-12 post-processing); splits 12600 train / 5400 held-out, seeds `{1..5}`; label balance per PAPER §9.2 (full-stream and per-split ranges); bounded generation cost (streams frames on the fly; only hashes/metrics persisted). **Out-of-scope:** the algorithm under test (WP-01..WP-11); evaluation logic (WP-12).
- **Ownership split:** WP-14 owns *generation* of streams and labels; WP-12 owns *evaluation* (incl. both shuffle controls and the static-arm harnesses) against them — no requirement orphaned.
- **I/O:** seed + params in; frame stream + `Y_t` + control variants + hashes out. **Interfaces:** to WP-12. The pipeline-facing API takes frames only — `Y_t` has no path into WP-01..WP-11, incl. eval mode (tested in WP-12).
- **File:** `fixtures.rs` (test-support module, feature-gated `fixtures`). **Deps:** WP-01. **Complexity:** `O(T·P)` per stream, generated on the fly, bounded.
- **Test plan:** determinism (same seed → identical bytes/hash within platform; recorded per-platform vectors, scope per PAPER §9.2); `Y_t` balance (full + per-split ranges); golden-frame checks (first frame bytes for seed 1); transform reproduction (jitter/g/b/noise draw order vs PAPER §9.2); label channel physically separate (API-surface check feeding WP-12's permutation test). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** fixture implements every HQ/control definition exactly; hashes stable across runs on the CI platform.

### WP-15 — Workspace & CI Wiring
- **Objective:** Fit crate into repo conventions; define CI job (implementation PR adds the lines).
- **In-scope:** document the `Cargo.toml` workspace-member addition and the CI job. **Explicitly out:** any `soul-model` dependency edge (deferred to the future host-integration WP — WP-16). **Out-of-scope:** executing the edits (docs PR).
- **Facts (verified against repo at `da96b9f` + `main` harness commits):** root `Cargo.toml` declares `rust-version = "1.89"` and `members = ["Perception/Text"]` (the workspace MSRV/pattern `vision-perception` follows); `active_inference/Cargo.toml` declares `"1.85"`. `.github/workflows/ci.yml` jobs (verified by grep): a `verify` job (toolchain `1.99.1`) that **does** run a release test — `cargo test --release --package soul-model --tests`; and a dedicated `text-perception` job (toolchain `1.89.0` via `dtolnay/rust-toolchain`: `cargo fmt --package text-perception -- --check`, `cargo clippy --package text-perception --all-targets -- -D warnings`, `cargo test --package text-perception`) with **no `--release` step**; **no `actions/upload-artifact` step exists anywhere in the file**.
- **CI job (in `.github/workflows/ci.yml`, mirroring `text-perception`):** job `vision-perception`, `ubuntu-latest`, `dtolnay/rust-toolchain@1.89.0` with rustfmt+clippy components, then exactly: `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings`; `cargo test --package vision-perception`. **Steps beyond the `text-perception` mirror (labelled):** (i) `cargo test --release --package vision-perception --tests` (WP-12 release-mode budget checks) — **new for this job** (release-mode testing is an existing repo convention via the `verify` job's `soul-model` release test @ `1.99.1`); (ii) an `actions/upload-artifact` step for evidence artifacts (metrics + hashes) — **new to the repo** (no upload step exists in `ci.yml` today; added by the implementation PR). Together with adding `"PERCEPTION/VISION"` to root `members` (mirroring `Perception/Text`).
- **Deps:** none. **Complexity:** `O(1)` config.
- **Test plan:** CI dry-run on a fork; frozen-tool hash invariance gate (`src/unified/tool-catalog.json` byte-identical). **CI gates:** the job above.
- **Acceptance/DoD:** CI enforces fmt/clippy/test on the package from the repo root; every step beyond the `text-perception` mirror is labelled (release step: new-for-this-job with `verify`-job precedent; upload step: new-to-repo); zero new dependencies (std-only crate); no unused `soul-model` edge; no claim of a pre-existing artifact-upload convention; the former 'no `--release` test anywhere' claim is corrected — the `verify` job runs release tests for `soul-model`.

### WP-16 — Host Integration Boundary (Deferred delivery; contract defined)
- **Objective:** Define (and later implement, out of this delivery) the host side of the `VisionObservationSink` seam, the `VISION_RESET` handshake, and reset acknowledgement. (The trait itself is defined and owned by WP-10 in `adapter.rs`; this WP owns `sink.rs`: reference/mock sink + host contract.)
- **In-scope (this doc):** host responsibilities, reset semantics, cardinality stability, mock-sink contract tests. **Out-of-scope (future):** runtime implementation inside `UnifiedAgent`, incl. the future `soul-model → vision-perception` dependency edge.
- **I/O:** host provides `impl VisionObservationSink { fn emit(&mut self, &VisionTokenEvent); fn on_reset(&mut self, &VisionResetEvent) }` (trait from WP-10); maps `o_t`→`Observation`, feeds the `UnifiedAgent` passive/`Learner` path; calls `acknowledge_reset(version)` after resetting vision-dependent state.
- **Contract:** `o_t ∈ 0..=V` with fixed cardinality `N_O = V+1`; while `status ∉ {READY}` the host feeds `ABSTAIN`; on `on_reset` the host resets vision-dependent `A`/`B` rows for the vision modality and acknowledges (perception never writes factors; until ack, pipeline emits `ResetHold`); stale ack → `StreamStateInvalid`; no change to the 13 tool schemas.
- **File:** `sink.rs` (mock/reference sink + contract doc; trait imported from WP-10). **Deps:** WP-01, WP-10. **Complexity:** `O(1)` per event.
- **Test plan (contract):** mock sink receives only valid `o_t`; reset event delivery + ack handshake exercised against a mock host (events withheld as `ResetHold` pre-ack in the future integration test). **CI gates:** fmt, clippy, doctest.
- **Acceptance/DoD (this delivery):** contract complete and traced; exactly one trait owner (WP-10); implementation explicitly deferred to a future host WP (permitted deferral per harness §5, Gate A).

---

## 3. Dependency DAG, Parallel Waves & Critical Path

### Dependency edges (exhaustive **direct** edges — every import/composition in §2 appears here, and vice versa)
- WP-02 → WP-01; WP-03 → WP-01; WP-04 → WP-01; WP-07 → WP-01; WP-14 → WP-01
- WP-05 → WP-01, WP-04
- WP-08 → WP-01, WP-05, WP-07
- WP-06 → WP-01, WP-05, WP-08 (`r_t` input from WP-08 — direct edge, no same-wave shortcut)
- WP-09 → WP-01, WP-08
- WP-10 → WP-01, WP-06, WP-09 (trait owner; receives status/version as values — **no** WP-11 edge, no cycle)
- WP-11 → WP-01, WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct composition of every runtime stage + direct type imports — WP-02/WP-03 are *not* transitive via WP-10)
- WP-13 → WP-01, WP-02, WP-03, WP-04, WP-05, WP-06, WP-07, WP-08, WP-09, WP-10 (direct: serializes each stage's state)
- WP-16 → WP-01, WP-10 (imports the WP-10-owned trait; WP-11 has no WP-16 edge — sink registration goes through WP-10's trait)
- WP-12 → WP-11, WP-13, WP-14
- WP-15 → (none)

(Runtime dataflow order VP-1 → VP-2 → VP-3 → … is wiring performed by WP-11; module dependencies above are the implementation-level DAG.)

### Waves (every member's direct dependencies lie strictly in earlier waves — recomputed from the corrected edges)
| Wave | WPs | Exit gate |
|---|---|---|
| 0 | WP-01 | types/config/RNG compile; fmt+clippy clean; invariant validation + RNG test vectors |
| 1 | WP-02, WP-03, WP-04, WP-07, WP-14 | ingest (all §4.7 invalid rows incl. range + precedence), ring, DCN+summaries (Lemma 1 + golden `u_t`), Markov (Lemma 3 + normalization + degree invariant, V-state probabilities), fixture determinism + `Y_t` balance |
| 2 | WP-05 | encoder tests: split gradient-check, init vectors, Lemma 2/2′/4, West `σ²≥0`, Corollary, V2/V3 stats-freeze bitwise |
| 3 | WP-08 | stats tests: sentinel rows, eligible-only + phase-gated residual updates, `s_t` ownership |
| 4 | WP-06, WP-09 | VQ state machine (Prop. 1, dormancy, consistent recycle, `r_t` cache, freeze) + LIG (both modes, Theorem 1 governed regime, bypass φ, dual-ascent hypothesis) |
| 5 | WP-10 | adapter truth tables + `FactoredSpace` + zero-factor-write + trait/reset delivery tests |
| 6 | WP-11, WP-13, WP-16 | pipeline V0→V3 + estimators/caps/overlay/hold + eval mode deterministic; persistence resume bit-identical (incl. rings/timestamps/lifecycle); sink mock contract doctest |
| 7 | WP-12, WP-15 | all HQ-1..HQ-7 + controls (StaticDecay/StaticLearning/shuffles/arms) + budgets + frozen-tool hash; CI job green |

**Critical path:** WP-01 → WP-04 → WP-05 → WP-08 → WP-06 → WP-10 → WP-11 → WP-12 = **8 WPs across waves 0–7** (WP-01→WP-04→WP-05→WP-08→WP-09→WP-10→WP-11→WP-12 is an equally long alternative). Verified against the corrected edge list: WP-06 sits in wave 4 (after WP-08 in wave 3 — the `r_t` edge is respected, no same-wave dependency); WP-10 in wave 5 depends only on waves ≤4; no WP shares a wave with any direct dependent. The graph is acyclic (wave order is a topological ordering); the former WP-10↔WP-11 cycle is dissolved by value-passing (WP-10 imports no orchestrator types).

---

## 4. End-to-End Milestones

| Milestone | Scope | Gate / Evidence |
|---|---|---|
| **M1 — Stream Skeleton** | WP-01..WP-04, WP-07, WP-14 | deterministic ingest (incl. range/precedence)/ring/DCN+summaries (Lemma 1, golden `u_t`) + Markov probabilities (Lemma 3, normalization, degree invariant) + fixture determinism + `Y_t` balance |
| **M2 — Learned Representation & Codes** | WP-05, WP-06, WP-08 | split gradient-check + RNG/`W_0` vectors; Lemma 2/2′/4 + West + Corollary tests; V2/V3 stats-freeze bitwise; V0→V1 seeded run log (`U ≥ 0.75`, seeding-in-cap rate per seed) |
| **M3 — Predictive Gate** | WP-09 (with WP-08) | V2 run log (Theorem 1 under adversarial burst in governed mode; bypass φ/finiteness; `BelowNormFloor` τ-freeze property), dual-ascent band test over eligible frames (hypothesis) |
| **M4 — Active-Inference Interface** | WP-10, WP-16 | `FactoredSpace` integration + sink/reset-ack contract (single trait owner); zero writes to `A/B/C/D/E` |
| **M5 — Persistence & Full Acceptance** | WP-11, WP-13, WP-12, WP-15 | resume bit-identical (incl. rings/counters/timestamps/lifecycle); all HQ-1..HQ-7 (Wilson bounds, exact MI/shuffle protocol, eval-mode isolation, exact-zero frozen-set drift) + seven controls + budgets; frozen-tool hash; CI green (mirror + labelled new steps) |

---

## 5. Verification & CI Strategy (mirrors existing workflows; additions labelled)

1. **Formatting & lint:** `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings` — in the `vision-perception` job of `.github/workflows/ci.yml`, mirroring `text-perception` step-for-step (WP-15).
2. **Math-invariant tests:** Lemma 1, Lemma 2(i)(ii)(iii-a)/2′/4, West `σ²≥0`, Corollary, Proposition 1, Proposition 2 freeze assertions, Lemma 3, Markov normalization + degree invariant, Theorem 1 (governed regime) + bypass bound, `φ∈[0,1]` in both modes — direct deterministic assertions, incl. RNG/`W_0` test vectors and V2/V3 statistic-freeze bitwise checks. (Lemma 2(iii-b), dual-ascent band, and seeding reachability are tested only as labelled empirical hypotheses via the §9.3 controls.)
3. **Operation-count & footprint budget:** `benches/` counting harness over a fixed 2000-frame fixture segment (`≤ 2.5e5` ops/frame) and allocated-buffer accounting (`≤ 4 MB`; expected 946,598 B ≈ 0.95 MB) — CI-enforced (PAPER §9.4).
4. **Determinism gate:** two runs, same seed → bit-identical `VisionTokenEvent` streams and checkpoints (WP-13); fresh-run vs resume equality (incl. mid-window rings).
5. **Anti-fake-success controls (`Curriculum.md` §0):** StaticDecay (iii-a exact config), StaticLearning (iii-b hypothesis), token-order shuffle (`ΔS_shuf` collapse), (Z,Y) pairing shuffle (MI null), jitter arm (HQ-1), nuisance-only (HQ-2 upper-CI), adversarial burst post-`READY` (Theorem 1 segment bound); majority rule over 5 fixed seeds; label-permutation invariance + eval-mode snapshot-hash invariance (no held-out mutation, no label path).
6. **Frozen boundary check:** CI verifies `src/unified/tool-catalog.json` hash unchanged and no `A/B/C/D/E` mutation paths exist in the vision crate.

---

## 6. Risks & Open Decisions (R-3 closed)

| ID | Risk / Open Decision | Resolution Path / Trigger |
|---|---|---|
| **R-1** | Linear encoder may under-discriminate small objects (HQ-3 risk) | Measure on seeded room; if `I(Z_t;Y_t) < 0.60·H(Y_t)` on a majority of seeds, upgrade VP-4 to linear-time local/hierarchical predictive coding (PAPER §10); token interface unchanged. |
| **R-2** | Global DCN may fail under local shadows/spotlights (HQ-2 risk) | Add `8×8` local DCN (still `O(P)`) if nuisance flip upper-CI > 0.15; localized to VP-3. |
| **R-3** | Vision state persistence schema/codec | **Closed in WP-13**: `VISION-CHK-v1` big-endian + FNV-1a64 checksum (repo convention, `src/memory/format.rs`), full-state schema incl. ring contents, windows, timestamps, lifecycle fields, exact resume, corruption/incompatibility refusal. No longer deferred. |
| **R-4** | Token lifecycle reset semantics | POID never silently reused (PAPER §5); slot state machine + §5.3 freeze; explicit counted `VISION_RESET` + ack handshake; host resets factors (WP-16). HQ-7 verifies (drift = 0 on the frozen set). |
| **R-5** | Dual-ascent τ may not track ρ* | Empirical band test on the **eligible-frame** timebase (PAPER §4.8/§7.2.1, `W_win = 2000`, V2 minimum length 2000 eligible reconciles the window with V2 exit); out-of-band sets `RHO_BAND` overlay (withholds via `DEGRADED`, never blocks the anti-flood bound); recalibrate `η_τ`/`ρ*` if persistent. `BelowNormFloor` stretches cannot ratchet τ (decided exclusion). |
| **R-6** | Persistence format compatibility | `schema_version` (≠ lifecycle `version`); resume refuses schema mismatch (`PersistenceVersionMismatch`); dimension/group mismatches → `StreamStateInvalid`; `allow_config_change` mutable-group semantics in WP-13. |
| **R-7** | Fixture realism / probe leakage / held-out mutation | WP-14 deterministic generator with exact PAPER §9.2 scene/`Y_t`/transforms; WP-12 label-permutation invariance (bit-identical events) + API-surface assertion; held-out scoring only via §8.4 read-only eval mode (snapshot-hash invariance asserted). |
| **R-8** | Static scenes: token behavior depends on configuration | Decay to stable `ABSTAIN` **proven only** under (StaticUpdatingStats) (Lemma 2(iii-a), StaticDecay control); under V1 learning it is an empirical hypothesis (StaticLearning control); under frozen V2/V3 stats no decay occurs (constant token) — all three stated, none conflated. HQ-1 is measured on the jitter arm, not the static arms. |
| **R-9** | Seeding may not reach `V` codes within the 600-eligible V0 cap on some seeds | Bounded path (§7.2): proceed with seeded subset `K ≥ 1` (`CAP_V0` overlay until V1 exit on either path; `CAP_V2` non-withholding marker ⇒ consumable `READY` on every cap path, PAPER §7.3), `READY` reports reduced counts, unused POIDs never emitted. Empirical acceptance: fixture seeds `V` within cap on ≥4/5 seeds (WP-11/WP-12 monitors) — if systematically short, revisit `p_spawn` normalization/cap as a config change, never silently. |
| **R-10** | Frozen post-`READY` representation cannot track environmental drift within a version | Accepted v0 limitation (PAPER §10): adaptation requires explicit `VISION_RESET` + V0–V2 re-run. Documented non-claim; HQ-7 zero-drift guarantee is the compensating safety property. |
| **R-11** | Adversarial/degenerate streams that are structurally valid but never eligible (e.g. permanent `BelowNormFloor`) | Defined semantics (§7.2): valid-frame caps (`cap_mult`) bound every phase; V0 `K=0` starvation hold keeps the pipeline in `DEGRADED` (no tokens, no wedge — state machine total) and resumes automatically when eligible frames arrive. Tested in WP-11 with an all-below-floor stream. |

---

## 7. Bidirectional Traceability Matrix

**PAPER → WP:**
- §1 intent/scope → all WPs (constraint), WP-16 (boundary)
- §2 HQ-1..HQ-7 → WP-12 (tests), WP-05/06/07/09 (mechanisms), WP-14 (fixtures)
- §3 architecture VP-1..VP-9 → WP-02..WP-10 respectively (VP-3 includes summaries; VP-9 owns the sink trait)
- §4.1 symbols/defaults (incl. `W_px`, `seed`, `cap_mult`, `κ`, `N_warm`, `guard_ns`) → WP-01 (config + validation invariants)
- §4.2 Lemma 1 → WP-04
- §4.3 RNG/init/West/Lemma 2/2′/4/Corollary/updates/preconditioned note → WP-01 (RNG), WP-05
- §4.4 Proposition 1, hysteresis, dormancy decay, residual cache + consistent recycle, `v1_admitted` → WP-06 (cache owner), WP-08 (`r_t` producer)
- §4.5 Lemma 3, normalization, degree invariant, `N_i`/`W_i`, probability-only output, mass accounting → WP-07
- §4.6 stats + sentinel rules, phase-gated residual updates → WP-08
- §4.7 edge/adversarial table (incl. range rule + precedence, phase-qualified stats) → WP-02 (invalid/range rows), WP-06, WP-07, WP-08, WP-09 (eligibility), WP-11 (timebase wiring)
- §4.8 eligible timebase, Theorem 1 + bypass bound, `φ∈[0,1]` both modes, dual-ascent/`ρ̂` → WP-09; phase gating → WP-11
- §5 lifecycle (state machine, freeze, Proposition 2, reset schema incl. full clear list) → WP-06, WP-10, WP-11, WP-13, WP-16; HQ-7 → WP-12
- §6 complexity/memory (f64 DCN, exact byte accounting) → WP-04, WP-06, WP-07, WP-13, WP-12 (budgets), all VP WPs
- §7 curriculum, seeding probability/draws, phase table, estimators (§7.2.1), overlay flags, status mapping, handshake → WP-11; seeding fixture acceptance → WP-12, WP-14
- §8 interface (`VisionTokenEvent` truth table, `VisionReadyEvent`, `VisionResetEvent`, sink trait + ack, §8.4 eval mode) → WP-01, WP-10, WP-11 (`run_eval`), WP-16
- §9 verification/fixture/`Y_t`/proof-matrix/controls → WP-12, WP-14, WP-15
- §10 upgrade + R-10 limitation → R-1/R-2 (future WP)
- §11 refs → all

**WP → PAPER:**
- WP-01 → §4.1, §4.3 (RNG), §8.1; WP-02 → §4.7, VP-1; WP-03 → §6, VP-2; WP-04 → §4.1–4.2, VP-3; WP-05 → §4.3, VP-4; WP-06 → §4.4, §5, VP-5; WP-07 → §4.5, VP-6; WP-08 → §4.6, §4.7, VP-7; WP-09 → §4.8, VP-8; WP-10 → §8, VP-9; WP-11 → §7, §5.4, §8.4, VP-1..9 wiring; WP-12 → §9, HQ-1..7; WP-13 → §5.4, §6, §7.3; WP-14 → §9.2; WP-15 → §1 conventions, E2c; WP-16 → §8.3, §5.4.

No orphan requirement and no orphan WP. Every rule added for findings R1–R8 has an owning WP, test, and CI gate above (R1→WP-05/08/11; R2→WP-12/05/09 + PAPER §4.3/§9.3; R3→WP-01/05/11/14 vectors; R4→WP-11/12 estimators; R5→WP-11 `run_eval`/WP-12/14; R6→WP-06/09/10/11; R7→§3/WP-02/04/10/13/15/16; R8→§5/§7/§8 audit). Prior closures B1–B7, E1–E5, Q1–Q5, F1–F8 remain in force and were re-verified against this candidate (regression matrix in the PR review packet).

---

## 8. Delivery Definition (Yes/No Acceptance Checklist)

Vision v0 foundation is **finished** only when every box is **YES**:

- [ ] All WPs WP-01..WP-16 merged with green CI (fmt, clippy, test; release tests as the labelled WP-15 addition) via the `vision-perception` job in `ci.yml`.
- [ ] All proven bounds (Lemma 1, Lemma 2(i)(ii)(iii-a under StaticUpdatingStats)/2′/4, West `σ²≥0`, Corollary, Proposition 1, Proposition 2 freeze, Lemma 3, Markov normalization + degree invariant, Theorem 1 governed regime + bypass bound, `φ∈[0,1]`, Theorem 2, phase termination) verified by automated tests incl. RNG/`W_0` vectors and V2/V3 stats-freeze bitwise checks; Lemma 2(iii-b) and the dual-ascent/seeding claims verified only as labelled empirical hypotheses.
- [ ] HQ-1 through HQ-7 measured and passing on held-out data with exact estimators (Wilson bounds for HQ-1/HQ-2; shrunk MI + permutation null for HQ-3; `U`/`H` for HQ-4; frozen-predictor `ΔS` for HQ-5; exact-zero frozen-set drift for HQ-7), majority rule over 5 seeds where statistical.
- [ ] Seven controls pass: StaticDecay, StaticLearning, token-order shuffle, (Z,Y) pairing shuffle, jitter arm, nuisance-only, noise-burst post-`READY`; label-permutation invariance and eval-mode snapshot invariance hold bit-identically.
- [ ] Deterministic per-seed replay bit-identical (fresh run, checkpoint/resume incl. ring contents + windows + counters + timestamps + lifecycle fields, mid-phase, mid-LIG, mid-window, saturated/dormant/retired codebook, unacked-reset state).
- [ ] Seeding reaches `V` codes within cap on ≥4/5 fixture seeds, or the bounded subset-`K` `CAP_V0`→`READY` path is exercised and logged in tests; never-eligible starvation streams follow the defined hold semantics (WP-11 test).
- [ ] Operation-count `≤ 2.5e5`/frame and resident footprint `≤ 4 MB` (PAPER §6/§9.4; expected 946,598 B ≈ 0.95 MB).
- [ ] `src/unified/tool-catalog.json` (13 tools) byte-for-byte unchanged.
- [ ] Zero raw writes from vision to `active_inference` factors `A/B/C/D/E`.
- [ ] Token lifecycle: 0 silent POID meaning changes post-`READY` (frozen-set drift exactly 0 over a normal V3 trajectory); explicit counted `VISION_RESET` with ack handshake.
- [ ] Host integration contract (WP-16, trait owned by WP-10) defined; implementation deferred with no schema change to frozen tools and no unused `soul-model` dependency edge.
