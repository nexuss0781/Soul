# Vision Perception Engineering Decomposition

**Document:** `PERCEPTION/VISION/SPEC/ENGINEERING.md`  
**Status:** Subordinated execution plan (docs-only; no implementation yet)  
**Source of truth:** `PERCEPTION/VISION/SPEC/PAPER.md`  
**Repository base:** `nexuss0781/Soul` (`main` @ `2ab2b2a`)  
**Frozen contract:** The 13 JSON teacher tools in `src/unified/tool-catalog.json` remain unchanged.

---

## 1. Execution Overview & Conventions

- **Proposed implementation crate:** `PERCEPTION/VISION` (Rust edition 2024, `rust-version = "1.89"`, matching root `Cargo.toml`, zero external ML dependencies).
- **No dependency on `Perception/Text`:** Vision is an independent perception crate.
- **No edits to `active_inference` internals:** Integration uses only the existing public `Observation` (`usize`) and `FactoredSpace` APIs.
- **No edits to `src/unified/tool-catalog.json`:** All 13 teacher tool schemas stay frozen.

---

## 2. Work Packages & Traceability Matrix

| WP | Name | `PAPER.md` Trace | Proposed Module | Dependencies | Complexity Budget |
|---|---|---|---|---|---|
| **WP-01** | Core Types, Config & Error Contracts | §4.1, §8.1, §8.3 | `vision/src/types.rs`, `config.rs`, `error.rs` | None | $O(1)$ |
| **WP-02** | Stream Ingest & Quality Gate (C1) | §3.1, §8.3 | `vision/src/ingest.rs` | WP-01 | $O(P)$ time, $O(1)$ mem |
| **WP-03** | Bounded Temporal Ring Buffer (C2) | §3.1, §6 | `vision/src/ring.rs` | WP-01 | $O(P)$ time, $O(B_{\text{ring}} P)$ mem |
| **WP-04** | Divisive Contrast Normalization (C3) | §4.2, Lemma 1 | `vision/src/dcn.rs` | WP-01 | $O(P)$ time, $O(P)$ mem |
| **WP-05** | Online Predictive Linear Encoder (C4) | §4.3, Lemma 2 | `vision/src/encoder.rs` | WP-01, WP-04 | $O(P + D\cdot M)$ time, $O(D\cdot M)$ mem |
| **WP-06** | EMA Vector Quantizer & Codebook (C5) | §4.4, Prop. 1 | `vision/src/vq.rs` | WP-01, WP-05 | $O(V\cdot D)$ time, $O(V\cdot D)$ mem |
| **WP-07** | Sparse Dirichlet Markov Predictor (C6) | §4.5, Lemma 3 | `vision/src/markov.rs` | WP-01 | $O(k_{\max})$ time, $O(V\cdot k_{\max})$ mem |
| **WP-08** | Surprisal, Residual & Epistemic Estimator (C7) | §4.6 | `vision/src/stats.rs` | WP-01, WP-05, WP-07 | $O(D + k_{\max})$ time, $O(D)$ mem |
| **WP-09** | Learning Input Gate (C8) | §5, Thm. 1 | `vision/src/gate.rs` | WP-01, WP-08 | $O(1)$ time, $O(1)$ mem |
| **WP-10** | Output Adapter & `FactoredSpace` Bridge (C9) | §8.1–§8.2 | `vision/src/adapter.rs` | WP-01, WP-06, WP-09 | $O(1)$ time, $O(1)$ mem |
| **WP-11** | First-Learning Curriculum Orchestrator (V0–V3) | §7 | `vision/src/pipeline.rs` | WP-02..WP-10 | $O(P + D\cdot M + V\cdot D)$ per frame |
| **WP-12** | Verification, Control & Complexity Harness | §2, §6, §9, Thm. 2 | `vision/tests/` | WP-11 | Bounded CI budget |

### Acceptance Criteria per Work Package (Summary)

- **WP-01:** Exact `VisionFrame`, `VisionTokenEvent`, `AbstainReason`, `VisionConfig`, `SplitMix64` RNG contracts; compile-time dimension checks; zero `unsafe`.
- **WP-02:** Rejects NaN/Inf, constant/empty frames, and timestamp gaps $> \Delta t_{\max}$ without mutating downstream state.
- **WP-03:** Ring buffer strictly bounded to `B_ring` slots; zero heap reallocations after init.
- **WP-04:** Verified Lemma 1 test (brightness/contrast affine invariance within tolerance $10^{-3}$).
- **WP-05:** Verified Lemma 2 (unit-norm, non-zero output on non-degenerate stream); no $D\times D$ covariance allocation.
- **WP-06:** Verified Proposition 1 ($\|\mathbf{c}_k\|_2 \le 1$), dead-code recycling works, hysteresis reduces flicker.
- **WP-07:** Verified Lemma 3 (strictly positive probability, finite bounded surprisal, eviction preserves exact normalization).
- **WP-08:** Finite `s_t`, `u_t`, `I_t`; Welford variance non-negative under degenerate/constant inputs.
- **WP-09:** Verified Theorem 1 ($A_T \le B_{\text{cap}} + \rho^* T$) under adversarial noise burst; dual-ascent threshold converges toward $\rho^*$.
- **WP-10:** Emits `o_t in 0..=V`; integrates with `active_inference::model::FactoredSpace`; never mutates core factors.
- **WP-11:** Runs V0→V3 end-to-end deterministically per seed; identical outputs on replay.
- **WP-12:** Passes HQ-1..HQ-6 checks, control arms (static/shuffled/nuisance/noise-burst), and checkpoint/resume bit-exactness.

---

## 3. Dependency DAG, Parallel Waves & Critical Path

### Dependency DAG

```text
WP-01 (types/config)
 ├── WP-02 (ingest) ───────────────────────────────┐
 ├── WP-03 (ring buffer) ──────────────────────────┤
 ├── WP-04 (DCN) ──► WP-05 (encoder) ──► WP-06 (VQ) ──► WP-10 (adapter) ──► WP-11 (pipeline) ──► WP-12 (verify)
 │                        │                                    ▲                 ▲
 │                        └──► WP-08 (stats) ──► WP-09 (gate) ─┘                 │
 └── WP-07 (sparse Markov) ───────┘                                              │
                                                                                 └── (all upstream)
```

### Parallel Execution Waves

| Wave | Work Packages | Exit Gate |
|---|---|---|
| **Wave 0** | WP-01 | Types/config compile cleanly; `cargo fmt` + `clippy` pass |
| **Wave 1** (parallel) | WP-02, WP-03, WP-04, WP-07 | Unit tests pass for ingest, ring, DCN (Lemma 1), Markov (Lemma 3) |
| **Wave 2** (parallel) | WP-05, WP-08 | Encoder (Lemma 2) and stats tests pass; zero quadratic allocation check |
| **Wave 3** (parallel) | WP-06, WP-09 | VQ (Prop. 1) and LIG (Thm. 1) unit/property tests pass |
| **Wave 4** | WP-10, WP-11 | Full V0→V3 pipeline compiles and runs deterministically per seed |
| **Wave 5** | WP-12 | All HQ-1..HQ-6, control arms, complexity and determinism gates pass |

**Critical path:** `WP-01 → WP-04 → WP-05 → WP-08 → WP-09 → WP-10 → WP-11 → WP-12` (8 sequential stages; Wave 1–3 overlap maximizes parallelism).

---

## 4. End-to-End Milestones

| Milestone | Scope | Gate / Evidence Artifact |
|---|---|---|
| **M1 — Stream Skeleton** | WP-01..WP-04 | Deterministic ingest, ring buffer, DCN invariance test report |
| **M2 — Learned Representation & Codes** | WP-05..WP-06 | V0→V1 run log showing code utilization $U \ge 0.75$ and Prop. 1 norm bound |
| **M3 — Predictive Gate** | WP-07..WP-09 | V2 run log verifying Lemma 3 and Theorem 1 under adversarial noise burst |
| **M4 — Active-Inference Interface** | WP-10..WP-11 | `FactoredSpace` integration test; zero writes to `A`/`B`/`C`/`D`/`E` |
| **M5 — Full Acceptance** | WP-12 | Complete HQ-1..HQ-6 + control-arm report + determinism diff (0 bytes) |

---

## 5. Verification & CI Strategy

Follow existing repository workflow conventions (`.github/workflows/ci.yml`, `.github/workflows/unified-ci.yml`):

1. **Formatting & lint:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.
2. **Unit & math-invariant tests:** Verify Lemma 1, Lemma 2, Prop. 1, Lemma 3, Thm. 1 directly via deterministic assertions.
3. **Complexity & memory accounting:** Operation-count instrumentation per frame asserting exact match against the `PAPER.md` §6 closed-form bounds (no quadratic growth as $T, P, V$ scale).
4. **Determinism gate:** Two independent runs with identical seed produce bit-identical `VisionTokenEvent` streams and checkpoints.
5. **Anti-fake-success controls (`Curriculum.md` §0):**
   - Static-frame control (admission rate decays to $\le \rho^*$).
   - Shuffled-frame control (held-out surprisal worse than sequential stream).
   - Nuisance-only control (brightness/contrast jitter flip rate $\le 0.15$).
   - Adversarial burst control (admitted updates bounded by $B_{\text{cap}} + \rho^* T$).
6. **Frozen boundary check:** CI verifies `src/unified/tool-catalog.json` hash is unchanged.

---

## 6. Risks & Open Decisions

| ID | Risk / Open Decision | Resolution Path |
|---|---|---|
| **R-1** | Global patch-summary linear encoder may under-discriminate small moving objects (HQ-3 risk) | Measure on rendered room stream in M5; if $I(Z_t; Y_t) < 0.60 H(Y_t)$, upgrade C4 to a 2-layer fixed-stride local patch encoder without changing C5–C9. |
| **R-2** | Local shadows/spotlights may defeat global DCN (HQ-2 risk) | Add $8\times 8$ local divisive normalization (still $O(P)$) if nuisance flip rate exceeds $0.15$. |
| **R-3** | Exact checkpoint serialization format for vision state | Reuse the repository's hand-written big-endian versioned checksum codec style (`SPECS/UNIFIED_DESIGN.md` §3.2) in implementation PR. |

---

## 7. Delivery Definition (Yes/No Acceptance Checklist)

Vision perception implementation is **finished** only when every box below is **YES**:

- [ ] All work packages WP-01..WP-12 merged with green CI (`fmt`, `clippy`, `test`).
- [ ] All proven bounds (Lemma 1–3, Prop. 1, Thm. 1–2) verified by automated unit tests.
- [ ] HQ-1 through HQ-6 measured and passing on held-out seeded room streams.
- [ ] All 4 control conditions (static, shuffled, nuisance-only, adversarial burst) pass.
- [ ] Deterministic per-seed replay is bit-identical across fresh runs and checkpoint/resume.
- [ ] Complexity operation counts match `PAPER.md` §6 (no quadratic term).
- [ ] `src/unified/tool-catalog.json` (13 tools) is byte-for-byte unchanged.
- [ ] Zero raw writes from vision to `active_inference` factors `A`/`B`/`C`/`D`/`E`.
