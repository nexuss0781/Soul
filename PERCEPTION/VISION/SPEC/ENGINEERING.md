# Vision v0 Foundation — Engineering Decomposition

**Document:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`  
**Status:** Subordinated execution plan (docs-only; no implementation yet)  
**Source of truth:** `PERCEPTION/VISION/SPEC/PAPER.md`  
**Repository base:** `nexuss0781/Soul` (`main` @ `2ab2b2a`)  
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` remain unchanged.

Components in this document are labelled **VP-1 … VP-9** (Vision Pipeline stages) to avoid collision with the `active_inference` crate's internal `C1–C9` labels.

---

## 1. Execution Overview & Conventions (resolves E3)

- **Crate root:** `PERCEPTION/VISION/` (package name `vision-perception`, edition `2024`, `rust-version = "1.89"`, `lints.rust.unsafe_code = "forbid"`, `lints.rust.missing_docs = "deny"`, `lints.clippy.all = "warn"` — matching `active_inference`).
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
- **Workspace fit (implementation step, not in this docs PR):** mirror `Perception/Text` — add `"PERCEPTION/VISION"` to the root `Cargo.toml` `members` array and add `vision-perception = { path = "PERCEPTION/VISION" }` to the `soul-model` dependencies. This mirrors the existing `Perception/Text` member convention; no edit to the 13 tool schemas.
- **No dependency on `Perception/Text`** beyond shared intent; vision is an independent crate with zero external dependencies (std only).
- **No edits to `active_inference` internals:** integration uses only the public `Observation` (`usize`) and `FactoredSpace` APIs.

---

## 2. Work-Package Contracts (full E4 template)

Each WP includes: objective, scope, I/O & interfaces, math to implement, file, deps, complexity, test plan, CI gates, acceptance/DoD.

### WP-01 — Core Types, Config & Error Contracts
- **Objective:** Define `VisionFrame`, `VisionConfig`, `VisionTokenEvent`, `AbstainReason`, `VisionStatus`, `VisionReadyEvent`, `VisionError`, the deterministic RNG (SplitMix64), and all error variants; lock every symbol and default in PAPER §4.1.
- **In-scope:** type definitions, config defaults table with validation, determinism seeding. **Out-of-scope:** any algorithm.
- **I/O:** input `VisionConfig` (every §4.1 symbol); output the above types. **Interfaces:** consumed by every other WP.
- **Types/enums (exact):** `AbstainReason ∈ {NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`; `VisionStatus ∈ {NOT_READY, CALIBRATING, READY, DEGRADED, RESET}`; `VisionError ∈ {ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch{expected, found}, StreamStateInvalid}`.
- **Invariants to encode:** `token_id ∈ 0..=V`; `surprisal ∈ [0, s_max] ∪ {s_floor}`; `k_max < V+1`; `τ_min < τ_max`; `w_s+w_r+w_I+w_c = 1`; `λ ∈ (0,1)` strictly; `ε0, norm_floor > 0`; config validation rejects any out-of-range value with `ConfigInvalid`.
- **File:** `types.rs`, `config.rs`, `error.rs`. **Deps:** none. **Complexity:** `O(1)`.
- **Test plan:** unit (invariant assertions on construction); property (validation rejects every out-of-range field). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every §4.1 symbol present with documented domain and default; `cargo test` green; `missing_docs` satisfied.

### WP-02 — Stream Ingest & Quality Gate (VP-1)
- **Objective:** Validate raw frame `x_t ∈ [0,1]^{H×W×C}`, finiteness, dimension, timestamp monotonicity and gap; emit `AbstainReason`.
- **I/O:** `VisionFrame` in; `Result<ValidFrame, AbstainReason>` out. **Interfaces:** to WP-03 (ring), WP-09 (gate inputs), WP-13 (persist meta).
- **Math/rules (exact):** dimension check `H=W=64, C=3`; NaN/Inf → `NonFinitePixel`; wrong dims → `DimensionMismatch`; **timestamp rule:** `τ_t ≥ τ_{t−1}` required (non-strict — equal timestamps are valid); `τ_t < τ_{t−1}` → `CorruptFrame` + context reset; `τ_t − τ_{t−1} > Δt_max` → `FrameGapExceeded` + context reset.
- **File:** `ingest.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(1)` mem.
- **Test plan:** unit (valid/invalid/corrupt/NaN/empty/gap/non-monotonic/duplicate-timestamp); property (never emits a learning update on invalid); determinism (same bytes → same decision). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** all rows of PAPER §4.7 satisfied; zero panic on adversarial input.

### WP-03 — Bounded Temporal Ring Buffer (VP-2)
- **Objective:** Store raw frames + metadata, capacity `B_ring=16`, for 1-step replay/contrastive calibration. (Resolves Q3: stores **raw f32 `[0,1]` frames**, DCN computed on read.)
- **Element type (exact):** per slot: `frame: [f32; 4096·3]` (48 KB) + `timestamp_ns: u64` + `frame_id: u64` (16 B metadata) = 49,168 B/slot; 16 slots ≈ **0.79 MB** — matches PAPER §6.
- **I/O:** `ValidFrame` in; `RingSlot` stored; `get(t−1)` out. **Interfaces:** to WP-11 (runtime store-and-forward wiring), WP-13 (ring contents persisted). Note: DCN (WP-04) is a pure per-frame transform with **no dependency on this WP**; the ring sits on the runtime dataflow path (VP-1 → VP-2 → VP-3) wired by WP-11.
- **Math:** fixed-capacity ring; no growth; index modulo `B_ring`.
- **File:** `ring.rs`. **Deps:** WP-01. **Complexity:** `O(P)` read/write, `O(B_ring·(P·C·4+16))` mem.
- **Test plan:** unit (wrap-around, capacity bound, metadata round-trip); property (allocation never exceeds bound); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** memory formula matches PAPER §6; no heap realloc after init.

### WP-04 — Divisive Contrast Normalization (VP-3)
- **Objective:** Global per-channel standardization (PAPER §4.2, Lemma 1).
- **I/O:** raw frame in; `x̃_t ∈ R^{H×W×C}` (f64, **unbounded**) out to WP-05. **Interfaces:** from WP-01 only (pure per-frame transform; runtime frame supply wired by WP-11); to WP-05.
- **Math:** `x̃ = (x−μ_c)/sqrt(σ²_c+ε0)`; affine-invariance Lemma 1; output well-definedness from the `ε0` floor.
- **File:** `dcn.rs`. **Deps:** WP-01. **Complexity:** `O(P)` time, `O(P·C·4)` mem.
- **Test plan:** unit (Lemma 1 invariance within `1e-3` for gains `a∈[0.5,2]`, offsets `b∈[−0.25,0.25]`); edge (constant channel → `ε0` floor path, finite output); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** Lemma 1 test passes; no range claim on `x̃` beyond finiteness.

### WP-05 — Online Predictive Linear Encoder (VP-4)  [resolves B1]
- **Objective:** Implement the forward pass and exact updates of PAPER §4.3 in the exact stated order.
- **I/O:** `x̃_t` and cached `h_{t−1}` (per PAPER §4.3 provenance rule — never recomputed from the ring) in; `h_t`, `z_raw_t`, `abstain(BelowNormFloor)` flag, Welford stats out. **Interfaces:** from WP-04 (frame supply wired at runtime by WP-11); to WP-06 (VQ input), WP-08 (residual), WP-13 (W, stats, p).
- **Math (exact order):** (1) `z_raw = W u_t`; (2) `ẑ = (z_raw − μ_W)/sqrt(σ²_W+ε0)` with **pre-update** stats; (3) `h = ẑ/max(‖ẑ‖, ε0)`; (4) `‖ẑ‖ < norm_floor` → `BelowNormFloor` abstention, excluded from learning; (5) Welford stats update **every valid frame** (inference path, gate-independent); (6) if admitted: predictor update `p ← clip(p − η_p e⊙h_{t−1}, [−1,1])` with `e = p⊙h_{t−1} − sg(h_t)`; encoder update `W ← Π_{F,max}((1−η_Wλ_w)W − η_W e^raw u^T)` with `e^raw = z_raw − ŷ`, `ŷ = μ_W + sqrt(σ²_W+ε0)⊙sg(p⊙h_{t−1})` (pre-update stats and detached target), `Π_{F,max}` the F-norm projection to `W_max`.
- **Proof obligations implemented as tests:** Lemma 2 (`‖h‖=1` above floor; `BelowNormFloor` below), Lemma 2′ (projection keeps `‖W‖_F ≤ W_max`), Lemma 4 (`‖u‖₂ ≤ sqrt(M)/ε0` property test over adversarial frames), Corollary (all outputs finite under finite input), `‖p‖_∞ ≤ 1` invariant.
- **File:** `encoder.rs`. **Deps:** WP-01, WP-04. **Complexity:** `O(P + D·M)` time, `O(D·M+D)` mem.
- **Test plan:** (a) **numeric gradient-check**: finite-difference verification that `−η_W e^raw u^T` and `−η_p e⊙h_{t−1}` match the numerical gradients of `L^W_t` and `L^p_t` within `1e-4` (planned verification of the exact-derivative claim); (b) unit (Lemma 2 both branches); (c) property (Lemma 2′, Lemma 4, Corollary, `p`-invariant); (d) edge (static scene → deterministic `BelowNormFloor` decay; zero-variance patch; extreme gain); (e) determinism.
- **CI gates:** fmt, clippy, test (incl. gradient-check test).
- **Acceptance/DoD:** gradient-check passes within `1e-4`; every displayed update is exactly the implemented arithmetic; no false `Var=1`/collapse/convergence claims anywhere.

### WP-06 — EMA Vector Quantizer & Codebook Manager (VP-5)  [resolves B4]
- **Objective:** Nearest-code **assignment for every valid non-abstaining frame**; hysteresis; EMA update only for admitted frames; pre-`READY` dead-code recycle; post-`READY` freeze.
- **I/O:** `h_t`, `g_t`, `status` in; `z_t`, codebook state out. **Interfaces:** from WP-05; to WP-09 (`z_t`), WP-10 (`token_id`), WP-13.
- **Math:** `z^cand = argmin_k‖h−c_k‖²` (lowest index breaks ties); hysteresis `δ_h` against the **last active assignment** `z_ref`; EMA `γ` on admitted frames; dead-code recycle pre-`READY` only; Proposition 1 (`‖c_k‖ ≤ 1`).
- **File:** `vq.rs`. **Deps:** WP-01, WP-05. **Complexity:** `O(V·D)` time, `O(V·D)` mem.
- **Test plan:** unit (Proposition 1 norm bound; hysteresis reduces flicker; recycle fires only pre-`READY`; tie-breaking deterministic); property (no POID meaning change post-`READY` — asserts recycle disabled and no new codes post-saturation); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** HQ-4 utilization reachable; post-`READY` freeze assertion holds (HQ-7 ingredient).

### WP-07 — Bounded-Degree Dirichlet Markov Predictor (VP-6)  [resolves B2]
- **Objective:** Implement the normalized bounded-degree predictor with explicit residual mass (no eviction step exists).
- **I/O:** `(z_{t−1}, z_t, g_t)` in; `P̂`, `s_t` out. **Interfaces:** from WP-06; to WP-08, WP-13.
- **Math:** PAPER §4.5 — tracked map per source (degree ≤ `k_max`), residual mass `ρ_i` spread over untracked destinations, escape `α_0`, normalizer `Z_i`; update order **decay → increment**; add-below-cap else residual; **invariant `|tracked_i| ≤ k_max < V+1` (induction)**; Lemma 3 (`λ ∈ (0,1)` strict ⇒ constant `s_max`; `λ=1` ⇒ per-step finite); lifecycle interaction (retired rows decay; `VISION_RESET` clears tables).
- **File:** `markov.rs`. **Deps:** WP-01. **Complexity:** `O(k_max)` time, `O(V·k_max)` mem.
- **Test plan:** unit (normalization `Σ_j P̂ = 1` after decay+increment in randomized orders and tracked-set states; Lemma 3 positivity/finite surprisal incl. `λ=1` branch; degree invariant; uniform prior on fresh state); property (every §4.7 row finite); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** algebraic normalization identity encoded as a property test; `ABSTAIN` index `V` handled as any token; no eviction code path exists.

### WP-08 — Surprisal, Residual & Epistemic Estimator (VP-7)
- **Objective:** Compute `s_t`, `u_t^res`, `I_t` with Welford stats.
- **I/O:** `h_t`, `p_t`, Markov `P̂`, context-validity flag in; `s_t, u_t^res, I_t` out. **Interfaces:** from WP-05, WP-07; to WP-09.
- **Math:** PAPER §4.6; `s_floor` sentinel when no valid context; residual Welford updated every valid frame.
- **File:** `stats.rs`. **Deps:** WP-01, WP-05, WP-07. **Complexity:** `O(D+k_max)` time, `O(D)` mem.
- **Test plan:** unit (`s_floor` at `t=0`/post-gap; finite under degenerate input per Corollary); property (uncertainty decays with evidence; residual_z ≥ 0). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every emitted event has finite `surprisal`, `residual_z`, `epistemic_uncertainty`.

### WP-09 — Learning Input Gate (VP-8)  [resolves B5]
- **Objective:** Implement persistence factor, score, token bucket, dual-ascent threshold in the exact PAPER §4.8 order; support bypass and LIG-active regimes.
- **I/O:** `s_t, u_t^res, I_t, z_t, z_{t−1}, valid_t, abstain_t` + bucket/τ/c state in; `g_t`, updated `b, τ, c` out. **Interfaces:** from WP-08; to WP-10 (`admitted_to_learning`), WP-13 (`b, τ, c_t` persisted).
- **Math (exact order):** refill `b' = min(B_cap, b+ρ*)` → `c_t` update → `φ_t` → admission `valid ∧ z≠ABSTAIN ∧ φ≥τ ∧ b'≥1` → consume `b ← b' − g_t` → learning updates iff `g_t=1` → **`τ` update only when `valid_t`**. Bypass regime (V0/V1): `g = 1[valid ∧ ¬abstain]`, bucket not consumed (work bound `A_T ≤ T`); LIG-active regime (V2 calibrated onward): Theorem 1 bound `A_T ≤ B_cap + ρ*·T`.
- **File:** `gate.rs`. **Deps:** WP-01, WP-08. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (Theorem 1 under adversarial noise burst; bucket never negative; refill capped; `ABSTAIN` never admitted; invalid stretch leaves `τ` unchanged); property (static-frame control → admission decays ≤ ρ*); **empirical hypothesis test** (dual-ascent tracks ρ* within `[0.5ρ*, 1.5ρ*]` over a `W_win=2000` window — labelled hypothesis, not proof); determinism. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** every §4.1 gate symbol used or removed; Theorem 1 holds in its stated regime for all allowed parameters; unproved "converges" claims absent from acceptance wording.

### WP-10 — Output Adapter & FactoredSpace Bridge (VP-9)
- **Objective:** Emit `VisionTokenEvent`; map `o_t` to `active_inference::Observation`; expose `VisionObservationSink` trait.
- **I/O:** `z_t`, gate outputs, `version` in; `VisionTokenEvent` out; `o_t` to sink. **Interfaces:** from WP-06, WP-09; to WP-11, WP-16.
- **Math:** `N_O = V+1`; `o_t = z_t` (active) or `V` (`ABSTAIN`); `FactoredSpace::new(vec![V+1, …])` composition example.
- **File:** `adapter.rs`. **Deps:** WP-01, WP-06, WP-09. **Complexity:** `O(1)` time, `O(1)` mem.
- **Test plan:** unit (`token_id ∈ 0..=V`; `ABSTAIN` sentinel; `AbstainReason` ↔ `valid` consistency: `valid=false` exactly for `{CorruptFrame, DimensionMismatch, NonFinitePixel, FrameGapExceeded}`); integration (adapter feeds a mock sink without touching `A/B/C/D/E`). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** zero raw factor writes; frozen 13-tool hash unchanged by this crate.

### WP-11 — First-Learning Curriculum Orchestrator (V0–V3)  [resolves B7]
- **Objective:** Drive V0 seed → V1 emerge → V2 calibrate → V3 ready with streaming k-means++ seeding, exit criteria, ready handshake.
- **I/O:** frame stream in; `VisionTokenEvent` + `VisionStatus`/`VisionReadyEvent` out. **Interfaces:** composes WP-02..WP-10; to WP-12, WP-16.
- **Math:** PAPER §7 — seeding §7.1 (`O(V·D)` memory, seeded RNG draws), phase table §7.2 (caps count **valid frames**; exit criteria with windowed statistics; bypass vs calibrating vs active LIG states), handshake §7.3; **60 s wall-clock guard** in every phase (no valid frame for 60 s → `DEGRADED`, hold state).
- **File:** `pipeline.rs`. **Deps:** WP-10. **Complexity:** per-frame `O(P+D·M+V·D)`; bounded phases.
- **Test plan:** unit (phase transitions; seeding completes within `O(V·D)` memory from ≥ `V` valid frames; cap-not-met → extended cap → `DEGRADED`; wall-clock guard); integration (end-to-end deterministic per seed; `READY` only after V2 exit; `DEGRADED` host behavior = withhold); determinism (replay bit-identical). **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** V0–V3 state machine complete, bounded, deterministic per seed; ready handshake emits explicit status; no unbounded hang path exists.

### WP-12 — Verification, Control & Complexity Harness  [resolves Q1–Q2, §9]
- **Objective:** Implement HQ-1..HQ-7 tests, controls, held-out/MI protocol, operation-count budget, determinism checks.
- **I/O:** fixture streams (WP-14) + implementation in; evidence artifacts + hashes out. **Interfaces:** from WP-11, WP-13, WP-14.
- **Math:** PAPER §9 — operation-count `≤ 2.5e5`/frame (CI counting harness over a fixed 2000-frame segment); footprint `≤ 4 MB`; flip-rate with 95% binomial CI; histogram MI with James–Stein shrinkage; majority decision rule (`≥ 4 of 5 seeds`).
- **File:** `tests/` + `benches/`. **Deps:** WP-11, WP-13, WP-14. **Complexity:** `O(T·(P+D·M+V·D))` per run, amortized `O(1)`/frame.
- **Test plan:** all HQ properties; four control arms (static / shuffled / nuisance-only / adversarial burst); 5-seed determinism; operation-count + footprint budgets; proof-vs-empirical matrix audit against PAPER §9.1; static assertion that `Y_t` never enters the algorithm input path. **CI gates:** fmt, clippy, test, `cargo test --release`, evidence artifact upload.
- **Acceptance/DoD:** all gates green; proof matrix matches PAPER §9.1; frozen-tool hash invariant checked.

### WP-13 — Vision State Persistence / Checkpoint–Resume  [E2a, resolves R-3]
- **Objective:** Versioned, checksummed, deterministic save/restore of **all** vision state.
- **State schema (exact):** encoder `W` + Welford `μ_W, σ²_W`; predictor `p`; codebook `c, n, m` + per-code generations `g_k` + retirement flags; Markov tracked sets + weights + residuals `ρ_i`; LIG bucket `b`, threshold `τ`, persistence `c_t`; phase + `VisionStatus` + POID `version`; RNG state (SplitMix64); ring contents (all 16 slots with metadata); full `VisionConfig`/dimensions; residual Welford `μ_r, σ²_r`.
- **I/O:** live state in; byte stream out; restore. **Interfaces:** from WP-02..WP-10; to WP-12 (resume tests).
- **Format:** `VISION-CHK-v1`, big-endian fields, length-prefixed vectors, trailing CRC32 (mirrors the repo's hand-written checkpoint convention, `SPECS/UNIFIED_DESIGN.md` §3.2 "whole mind"). Resume refuses version mismatch with `PersistenceVersionMismatch{expected, found}` unless `allow_config_change`; CRC failure → `PersistenceCorrupt`; neither mutates state.
- **File:** `persistence.rs`. **Deps:** WP-02..WP-10. **Complexity:** `O(V·D + D·M + V·k_max + B_ring·P)` per save; `O(1)` steady-state/frame; ≈ 0.95 MB transient.
- **Test plan:** mid-phase save/resume; mid-LIG save/resume; saturated/recycled codebook; **fresh-run vs resume bit-identical** (event streams and checkpoints); corrupt/mismatched-version → safe refusal. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** exact resume including ring contents; no silent field drift; corruption handled without state mutation.

### WP-14 — Seeded Room-Stream Fixture & Ground-Truth/Eval Generator  [E2b]
- **Objective:** Deterministic seeded room stream + controlled variants + probe-only `Y_t` (never leaked to the algorithm).
- **In-scope:** frame/timebase format (10–20 Hz, ±10% period jitter), scene/object/motion/nuisance parameterization per PAPER §9.2 (brightness `g∈[0.75,1.25]`, offset `b∈[−0.1,0.1]`, jitter `Δ∈{−1,0,1}` px, noise `N(0, 0.03²)`), held-out 70/30 temporal split of `N_stream = 18000` frames/seed, `Y_t` labels, static/shuffled/nuisance/noise-burst controls, fixed seeds {1..5}, bounded generation cost (streams frames on the fly; only hashes/metrics persisted). **Out-of-scope:** the algorithm under test (WP-01..WP-11); evaluation logic (WP-12).
- **Ownership split:** WP-14 owns *generation* of streams and labels; WP-12 owns *evaluation* against them — no requirement orphaned.
- **I/O:** seed + params in; frame stream + `Y_t` + control variants + hashes out. **Interfaces:** to WP-12.
- **File:** `fixtures.rs` (test-support module, feature-gated `fixtures`). **Deps:** WP-01. **Complexity:** `O(T·P)` per stream, generated on the fly, bounded.
- **Test plan:** determinism (same seed → identical bytes/hash); control variants reproduce §9.2 transforms exactly; label path isolation asserted in WP-12. **CI gates:** fmt, clippy, test.
- **Acceptance/DoD:** fixture implements every HQ/control definition exactly; hashes stable across runs.

### WP-15 — Workspace & CI Wiring  [E2c]
- **Objective:** Fit crate into repo conventions; define CI job (implementation PR adds the lines).
- **In-scope:** document the `Cargo.toml` member addition, `vision-perception` dependency, and CI job replicating the `text-perception` job. **Out-of-scope:** executing the edits (docs PR).
- **I/O:** repo config in; documented commands out. **Interfaces:** wraps all packages.
- **CI commands (exact, mirror `text-perception` job):** `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings`; `cargo test --package vision-perception`; `cargo test --release --package vision-perception --tests`. Add a `vision-perception` job to `.github/workflows/ci.yml` (implementation step). Evidence artifacts (metrics + hashes) uploaded via the existing artifact-upload convention.
- **Deps:** none. **Complexity:** `O(1)` config.
- **Test plan:** CI dry-run on a fork; frozen-tool hash invariance gate (`src/unified/tool-catalog.json` byte-identical). **CI gates:** the job above.
- **Acceptance/DoD:** CI enforces fmt/clippy/test on the package; no local-build assumption; zero new dependencies.

### WP-16 — Host Integration Boundary (Deferred delivery; contract defined)  [E2d]
- **Objective:** Define (and later implement, out of this delivery) the `VisionObservationSink` seam and `VISION_RESET` handshake.
- **In-scope (this doc):** interface contract, host responsibilities, reset semantics, cardinality stability. **Out-of-scope (future):** runtime implementation inside `UnifiedAgent`.
- **I/O:** host provides `impl VisionObservationSink { fn emit(&mut self, &VisionTokenEvent) }`; maps `o_t`→`Observation` and feeds the `UnifiedAgent` passive/`Learner` path. **Interfaces:** from WP-10.
- **Contract:** `o_t ∈ 0..=V` with fixed cardinality `N_O = V+1`; while `status ∉ {READY}` the host feeds `ABSTAIN`; on `VISION_RESET` the host resets vision-dependent `A`/`B` rows for the vision modality (perception never writes factors); no change to the 13 tool schemas.
- **File:** `sink.rs` (trait + doc). **Deps:** WP-10. **Complexity:** `O(1)` per event.
- **Test plan (contract):** mock sink receives only valid `o_t`; reset event triggers host-side reset in the future integration test. **CI gates:** fmt, clippy, doctest.
- **Acceptance/DoD (this delivery):** contract complete and traced; implementation explicitly deferred to a future host WP (permitted deferral per harness §5, Gate A).

---

## 3. Dependency DAG, Parallel Waves & Critical Path (resolves E1)

### Dependency edges (exhaustive direct edges, from the WP contracts)
- WP-02 → WP-01; WP-03 → WP-01; WP-04 → WP-01; WP-07 → WP-01; WP-14 → WP-01
- WP-05 → WP-01, WP-04
- WP-06 → WP-01, WP-05
- WP-08 → WP-01, WP-05, WP-07
- WP-09 → WP-01, WP-08
- WP-10 → WP-01, WP-06, WP-09
- WP-11 → WP-10
- WP-13 → WP-02..WP-10 (all of)
- WP-16 → WP-10
- WP-12 → WP-11, WP-13, WP-14
- WP-15 → (none)

(Runtime dataflow order VP-1 → VP-2 → VP-3 → … is wiring performed by WP-11; module dependencies above are the implementation-level DAG.)

### Waves (every member's direct dependencies lie strictly in earlier waves)
| Wave | WPs | Exit gate |
|---|---|---|
| 0 | WP-01 | types/config compile; fmt+clippy clean; invariant validation tests |
| 1 | WP-02, WP-03, WP-04, WP-07, WP-14 | unit tests for ingest (all §4.7 invalid rows), ring, DCN (Lemma 1), Markov (Lemma 3 + normalization + degree invariant), fixture determinism |
| 2 | WP-05 | encoder tests: gradient-check, Lemma 2/2′/4, Corollary, static-scene decay |
| 3 | WP-06, WP-08 | VQ (Prop. 1, post-READY freeze) + stats (§4.7 finiteness) tests |
| 4 | WP-09 | LIG (Theorem 1 regime, bypass bound, dual-ascent hypothesis test) |
| 5 | WP-10 | adapter `FactoredSpace` + zero-factor-write test |
| 6 | WP-11, WP-13, WP-16 | pipeline V0→V3 deterministic; persistence resume bit-identical (incl. ring); sink contract doctest |
| 7 | WP-12, WP-15 | all HQ-1..HQ-7 + controls + operation-count/footprint budgets + frozen-tool hash; CI job green |

**Critical path:** WP-01 → WP-04 → WP-05 → WP-08 → WP-09 → WP-10 → WP-11 → WP-12 = **8 WPs across 8 waves (0–7)**; it is the longest dependency chain (verified: every other chain is shorter — e.g. WP-01→WP-05→WP-06→WP-10→WP-11→WP-12 has 6). No two WPs with a dependency share a wave; a topological sort of the edge list exists (acyclic).

---

## 4. End-to-End Milestones (updated for new WPs)

| Milestone | Scope | Gate / Evidence |
|---|---|---|
| **M1 — Stream Skeleton** | WP-01..WP-04, WP-07, WP-14 | deterministic ingest/ring/DCN (Lemma 1) + Markov (Lemma 3, normalization, degree invariant) + fixture determinism |
| **M2 — Learned Representation & Codes** | WP-05, WP-06 | gradient-check pass; Lemma 2/2′/4 + Corollary tests; V0→V1 seeded run log (`U ≥ 0.75`) |
| **M3 — Predictive Gate** | WP-08, WP-09 | V2 run log (Theorem 1 under adversarial burst; bypass bound), dual-ascent band test (hypothesis) |
| **M4 — Active-Inference Interface** | WP-10, WP-16 | `FactoredSpace` integration + sink contract; zero writes to `A/B/C/D/E` |
| **M5 — Persistence & Full Acceptance** | WP-11, WP-13, WP-12, WP-15 | resume bit-identical (incl. ring contents); all HQ-1..HQ-7 + controls + budgets; frozen-tool hash; CI green |

---

## 5. Verification & CI Strategy (mirrors existing workflows)

1. **Formatting & lint:** `cargo fmt --package vision-perception -- --check`; `cargo clippy --package vision-perception --all-targets -- -D warnings`.
2. **Math-invariant tests:** Lemma 1, Lemma 2/2′/4, Corollary, Proposition 1, Lemma 3, Markov normalization + degree invariant, Theorem 1 — direct deterministic assertions.
3. **Operation-count & footprint budget:** `benches/` counting harness over a fixed 2000-frame fixture segment (`≤ 2.5e5` ops/frame) and allocated-buffer accounting (`≤ 4 MB`); CI-enforced (PAPER §9.4).
4. **Determinism gate:** two runs, same seed → bit-identical `VisionTokenEvent` streams and checkpoints (WP-13); fresh-run vs resume equality.
5. **Anti-fake-success controls (`Curriculum.md` §0):** static (admission decays ≤ ρ*; stable `ABSTAIN`), shuffled (held-out surprisal worse), nuisance-only (flip ≤ 0.15), adversarial burst (admitted ≤ `B_cap + ρ*·T`); majority rule over 5 fixed seeds; probe labels never in the algorithm input path.
6. **Frozen boundary check:** CI verifies `src/unified/tool-catalog.json` hash unchanged and no `A/B/C/D/E` mutation paths exist in the vision crate.

---

## 6. Risks & Open Decisions (resolves E5; R-3 closed)

| ID | Risk / Open Decision | Resolution Path / Trigger |
|---|---|---|
| **R-1** | Linear encoder may under-discriminate small objects (HQ-3 risk) | Measure on seeded room; if `I(Z_t;Y_t) < 0.60·H(Y_t)` on a majority of seeds, upgrade VP-4 to linear-time local/hierarchical predictive coding (PAPER §10); token interface unchanged. |
| **R-2** | Global DCN may fail under local shadows/spotlights (HQ-2 risk) | Add `8×8` local DCN (still `O(P)`) if nuisance flip > 0.15; localized to VP-3. |
| **R-3** | Vision state persistence schema/codec | **Closed in WP-13**: `VISION-CHK-v1` big-endian + CRC32, full-state schema incl. ring contents, exact resume, corruption refusal. No longer deferred. |
| **R-4** | Token lifecycle reset semantics | POID never silently reused (PAPER §5); explicit `VISION_RESET` + `version` bump; host resets factors (WP-16). HQ-7 verifies. |
| **R-5** | Dual-ascent τ may not track ρ* | Empirical band test (PAPER §4.8, `W_win = 2000`); if out of band, recalibrate `η_τ`/`ρ*`; never a hard-coded rule. |
| **R-6** | Persistence format compatibility | Schema `version` field; resume refuses mismatch (`PersistenceVersionMismatch`); migration path documented in WP-13. |
| **R-7** | Fixture realism / probe leakage | WP-14 deterministic generator with exact §9.2 transforms; WP-12 static assertion that `Y_t` never reaches the algorithm. |
| **R-8** | Static scenes decay to stable `ABSTAIN` (HQ-1 semantics) | Accepted and specified: `ABSTAIN` counted as a token value in HQ-1 (PAPER §9.2); bounded deterministic behavior (Lemma 2(iii)). |

---

## 7. Bidirectional Traceability Matrix (E4)

**PAPER → WP:**
- §1 intent/scope → all WPs (constraint), WP-16 (boundary)
- §2 HQ-1..HQ-7 → WP-12 (tests), WP-05/06/07/09 (mechanisms), WP-14 (fixtures)
- §3 architecture VP-1..VP-9 → WP-02..WP-10 respectively
- §4.1 symbols/defaults → WP-01 (config + validation invariants)
- §4.2 Lemma 1 → WP-04
- §4.3 Lemma 2/2′/4, Corollary, exact updates → WP-05
- §4.4 Proposition 1, hysteresis, recycle → WP-06
- §4.5 Lemma 3, normalization, degree invariant → WP-07
- §4.6 stats → WP-08
- §4.7 edge/adversarial table → WP-02 (invalid rows), WP-07, WP-08, WP-09 (abstain blocking)
- §4.8 Theorem 1 + bypass bound + dual-ascent → WP-09; phase gating → WP-11
- §5 lifecycle → WP-06, WP-10, WP-16; HQ-7 → WP-12
- §6 complexity → WP-12 (budgets), all VP WPs
- §7 curriculum → WP-11; seeding → WP-11 + WP-14
- §8 interface (`VisionTokenEvent`, `AbstainReason`, `VisionError`, sink) → WP-01, WP-10, WP-16
- §9 verification/proof-matrix → WP-12, WP-14, WP-15
- §10 upgrade → R-1/R-2 (future WP)
- §11 refs → all

**WP → PAPER:**
- WP-01 → §4.1, §8.1; WP-02 → §4.7, VP-1; WP-03 → §6, Q3, VP-2; WP-04 → §4.2, VP-3; WP-05 → §4.3, B1, VP-4; WP-06 → §4.4, §5, B4, VP-5; WP-07 → §4.5, B2, VP-6; WP-08 → §4.6, §4.7, VP-7; WP-09 → §4.8, B5, VP-8; WP-10 → §8, VP-9; WP-11 → §7, B7; WP-12 → §9, Q1, Q2, HQ-1..7; WP-13 → E2a, R-3, §6, §7.3; WP-14 → E2b, §9.2–9.3; WP-15 → E2c, E3; WP-16 → E2d, §8.3.

No orphan requirement and no orphan WP.

---

## 8. Delivery Definition (Yes/No Acceptance Checklist)

Vision v0 foundation is **finished** only when every box is **YES**:

- [ ] All WPs WP-01..WP-16 merged with green CI (fmt, clippy, test; release tests).
- [ ] All proven bounds (Lemma 1–4, Corollary, Proposition 1, Theorems 1–2, Markov normalization + degree invariant) verified by automated tests.
- [ ] HQ-1 through HQ-7 measured and passing on held-out seeded room streams with controls (majority rule over 5 seeds where statistical).
- [ ] Four control conditions (static, shuffled, nuisance-only, adversarial burst) pass.
- [ ] Deterministic per-seed replay bit-identical (fresh run, checkpoint/resume incl. ring contents, mid-phase, mid-LIG, saturated codebook).
- [ ] Operation-count `≤ 2.5e5`/frame and resident footprint `≤ 4 MB` (PAPER §6/§9.4).
- [ ] `src/unified/tool-catalog.json` (13 tools) byte-for-byte unchanged.
- [ ] Zero raw writes from vision to `active_inference` factors `A/B/C/D/E`.
- [ ] Token lifecycle: 0 silent POID meaning changes post-`READY`; explicit counted `VISION_RESET`.
- [ ] Host integration contract (WP-16) defined; implementation deferred with no schema change to frozen tools.
