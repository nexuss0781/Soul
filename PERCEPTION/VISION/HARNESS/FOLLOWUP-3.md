# Vision Perception Design — Round-4 Follow-Up Revision Harness

> Paste this entire file into the coding agent that owns PR #61.
> This is the **third follow-up / fourth design pass**: it closes the blocking defects
> found in independent review of commit `da96b9f`. It is still **docs-only**, still
> exactly two delivered files.

You are the **vision-perception design lead / reviser** for the Soul child AGI.

## Current baseline and review verdict

- Repository: `nexuss0781/Soul`.
- PR: **#61** — `docs(vision): perception design paper and engineering decomposition`.
- Branch: `arena/d87e132e-soul`.
- Current PR head: **`da96b9f`** (`docs(vision): round-3 revision closing findings F1-F8`), parent `2bed739`.
- Delivered files (only these two):
  - `PERCEPTION/VISION/SPEC/PAPER.md` (653 lines at `da96b9f`)
  - `PERCEPTION/VISION/SPEC/ENGINEERING.md` (296 lines at `da96b9f`)
- Branch merge-base with `main`: `2ab2b2a`; `main` also contains the review harnesses
  `HARNESS.md`, `FOLLOWUP.md`, and `FOLLOWUP-2.md` under `PERCEPTION/VISION/HARNESS/`.
- Earlier harnesses: `PERCEPTION/VISION/HARNESS/HARNESS.md` (original review bar),
  `FOLLOWUP.md` (round-2 findings B1–B7/E1–E5/Q1–Q5 and Gates A–H), and
  `FOLLOWUP-2.md` (round-3 findings F1–F8 and Gates A–H).

The independent review of `da96b9f` returned **CHANGES REQUESTED — not approved for
implementation**. The round-3 revision made substantial improvements (honest v0 scope,
exact West/Welford equations, corrected DCN f64 memory, corrected CI/MSRV facts,
bounded-degree Markov update, candidate fixture, explicit freeze policy Option A,
conditional proof labels), and the two-file branch diff was verified. However, the
round-3 report claiming all F1–F8 closed and all gates passing is **not accepted**.
Gates B, D, E, F, and H fail as written on the final candidate. The round-3 findings
below are the authoritative defects now to close.

### Fixed intent (do not change)

Grounded, streamed **Vision v0 foundation** for the Soul child's small learning room:
raw RGB frames → learned representation → stable discrete observation tokens → learning
input gate → first vision learning → clean interface to `active_inference` and future
multimodal fusion. Self-supervised only; no hand-coded object labels, no if/else
perception rules, no teacher world truth. Preserve `Curriculum.md` §0–§2 honesty contract
and `ROADMAP.md` scope. Human-quality vision remains long-term aspiration, not a v0
claim.

### Hard constraints

1. **Docs-only:** no code, tests, fixtures, workflows, `Cargo.toml`, dependencies, or
   other repo files.
2. **Exactly two files changed:** `PERCEPTION/VISION/SPEC/PAPER.md` and
   `PERCEPTION/VISION/SPEC/ENGINEERING.md`. Do not edit or add anything under
   `PERCEPTION/VISION/HARNESS/`, other `SPEC/` files, `ROADMAP.md`, `Curriculum.md`,
   workflows, or the frozen tool catalog.
3. **Frozen surface:** 13 JSON teacher tools in `src/unified/tool-catalog.json` remain
   byte-identical in intent; perception never writes raw `A`/`B`/`C`/`D`/`E` factors.
4. **Real learning:** no fake-success shortcuts, no leakage of probe-only labels, no
   hand-coded rules, no unproved “proven” claims. Every claim is labelled proved,
   empirical, or engineering hypothesis with a test.
5. **No quadratic bottleneck:** re-audit all time/memory bounds after edits.
6. **Decide, do not ask**; justify every design choice. Flag only a true blocker.
7. **Git:** fetch `origin/arena/d87e132e-soul`, work on that branch, commit only the two
   spec files, push new commit(s) to update PR #61. Do not force-push, do not open a
   duplicate PR, do not self-merge. If git access is unavailable, write files and report
   their paths. Branch diff against its merge-base must remain exactly two files.
8. **Final-form academic writing** in `PAPER.md`: no diary, no “I tried”, no filler, no
   invented benchmark numbers.

### Mandatory reading before editing

- The current both files at `da96b9f` (and current branch head if newer).
- `PERCEPTION/VISION/HARNESS/HARNESS.md`, `FOLLOWUP.md`, and `FOLLOWUP-2.md` — original
  review bar, round-2 findings, and round-3 mandatory findings.
- `ROADMAP.md`, `Curriculum.md` (especially §0–§2).
- `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md`.
- `active_inference/src/model/types.rs`, `factored.rs`, and `engine.rs` — verify stated
  API facts.
- `src/unified/tool-catalog.json`, `src/unified/tools.rs`, `.github/workflows/ci.yml`,
  root `Cargo.toml`, `active_inference/Cargo.toml`.

Line numbers below refer to commit `da96b9f`; relocate after edits.

---

## Blocking findings to close (R1–R8)

These R1–R8 are the round-3 review findings and are distinct from the earlier
FOLLOWUP-2 labels F1–F8. Every R item is blocking. “Resolved” means the document contains
a precise, consistent, implementable rule or proof, and every matching engineering
WP/test/CI gate and traceability entry is updated. Patching one sentence while leaving a
contradiction elsewhere is not a resolution. Previous fixes B1–B7, E1–E5, Q1–Q5, and
FOLLOWUP-2 F1–F8 must remain closed and regressions must be reported explicitly.

### R1 — Statistics freeze contradicts pseudocode, edge table, and WP-05/WP-08

**Evidence at `da96b9f`:**

- `PAPER.md` §4.3 line 205 and §4.6 line 308, and the phase table `PAPER.md` line 497,
  say encoder and residual statistics are updated in V0/V1 and **frozen in V2/V3**.
- `PAPER.md` §4.8 pseudocode step 4 (line 351) says the Welford update is skipped
  **“post-READY”**, which implies it still runs throughout V2.
- `ENGINEERING.md` WP-05 line 79 likewise says Welford updates on every valid frame
  **“pre-READY; frozen post-READY”**, implying V2 updates.
- `PAPER.md` §4.7 edge table lines 317–322 and 325 list “Welford (W)” updates on
  valid/eligible rows without phase qualification; the long-static row line 325 says
  “Welford continues (valid frames)”.
- Residual statistics are declared frozen in V2/V3 (`PAPER.md` line 308), but
  `ENGINEERING.md` WP-08 lines 103–105 has no phase input or phase gate and says residual
  stats update on eligible frames with defined `r_t`; the consolidated pseudocode
  (lines 347–379) never places the residual-statistics update at all.
- WP-05 line 77 has no phase/mode input, and WP-08 line 104 has no phase input, so the
  engineering contracts cannot implement the stated V2/V3 freeze.

**Required resolution:**

1. Choose one policy and apply it everywhere. Recommended: freeze **both** encoder and
   residual statistics from the V1→V2 boundary onward (consistent with the V2
   stationarity rationale and phase table), OR if they continue updating in V2, change
   the phase table, retract the V2 stationarity claim, and re-derive every guarantee
   that depends on frozen tokenization.
2. State exact ordering of all statistics operations relative to forward pass, gate,
   codebook, Markov, and cache updates in the consolidated §4.8 pseudocode:
   forward uses pre-update stats; residual `u^res` uses pre-update residual stats; then
   the chosen update schedule runs on the exact qualifying rows (valid vs eligible,
   V0/V1 only or chosen policy).
3. Qualify every row of the §4.7 edge table by phase/mode, including long-static,
   BelowNormFloor, `NotReady`, and `ResetHold` rows.
4. Add the needed phase/mode input to WP-05 and WP-08 (and any caller contracts), update
   WP-11 orchestration, and add tests for bitwise freeze of both statistic families
   throughout V2/V3 and exact pre-update use in V0/V1.

**Acceptance:** No sentence anywhere says stats update in V2 while another says they are
frozen in V2; an implementer can reproduce every stats value and its update timing from
the paper alone.

### R2 — Lemma 2(iii-a) and static control use a configuration the phase table forbids

**Evidence at `da96b9f`:**

- Lemma 2(iii-a) (`PAPER.md` lines 229–231) proves static-scene decay to
  `BelowNormFloor`/`ABSTAIN` only under the explicit assumptions: `W` constant,
  identical valid frames, **and statistics updated every step** (the proof uses
  `β_w^t` decay of `μ_W` and `σ²_W`).
- The note at line 233 nevertheless claims (iii-a) holds in **V2, V3**, or the controlled
  static arm with “learning disabled”. Under the phase table line 497, Welford
  statistics are frozen in V2/V3; with frozen nonzero statistics, repeated frames do not
  decay to `BelowNormFloor`.
- §9.3(a) line 610 defines the static arm as “learning frozen in the control
  configuration” without saying whether `W`/`p`/codebook/Markov/gate or Welford
  statistics are frozen or updated, and does not state the starting phase/state. If
  statistics are frozen, the claimed decay does not follow; if they update, the control
  configuration must say so explicitly and cannot be identified with ordinary V2/V3
  operation.
- HQ-1 is defined on a “static-or-mild-jitter scene” (`PAPER.md` line 47), then §9.2 line
  605 calls the HQ-1 scene “mild jitter … plus the generator's ≤2 px/frame object
  motion”, while §9.3 line 610 says “HQ-1 semantics measured here” on the static arm.
- `PAPER.md` §9.1 proof matrix line 569, `ENGINEERING.md` WP-05 line 80, WP-09 line 115,
  WP-12 line 139, and risk R-8 line 247 inherit the imprecise configuration.

**Required resolution:**

1. Restrict Lemma 2(iii-a) to its exact prerequisite: `W` constant, identical valid
   frames, and statistics updated every step. Delete the V2/V3 examples (and any other
   example where stats are frozen). State explicitly that under frozen V2/V3 stats the
   lemma does **not** assert decay to `BelowNormFloor`.
2. Define the static-control configuration completely and separately from operational
   phases: exact initial state/reset point, which components are frozen (`W`, `p`,
   codebook, Markov, gate) and which are updated (statistics if relying on (iii-a)),
   phase label/overrides, input frame sequence, expected token/admission trajectory, and
   how the test starts. Align §9.3, HQ-1, WP-05/WP-09/WP-12 tests, proof matrix, and R-8.
3. Resolve HQ-1’s scene definition: state exactly whether HQ-1 is measured on the
   static arm, a mild-jitter arm, or both as separately named metrics, and define the
   exact frame stream, pairing, and denominator. Do not use “static-or-mild-jitter” as
   an undefined disjunction.
4. Label (iii-b) under V1 learning as empirical hypothesis with the exact static/control
   test that evaluates it; never call it proven.

**Acceptance:** Every proof/test/control claim matches one explicit configuration; static
arm would fail if stats were frozen while the test claims decay.

### R3 — RNG, initialization, and update ordering are still not deterministically defined

**Evidence at `da96b9f`:**

- `PAPER.md` line 188 and §5.4 line 438 refer to `mix(config.seed, reset_count)` and a
  dedicated SplitMix64 stream, but `mix` has no defining formula; WP-01 line 41 only
  names “SplitMix64 + `mix` derivation”.
- Gaussian sampling for `W_0` is unspecified (no algorithm, constants, mapping from
  SplitMix64 bits to `N(0,1)`).
- Stream separation is undefined: `W_0` uses a SplitMix64 stream seeded by
  `mix(config.seed, reset_count)` (PAPER line 188) while V0 seeding uses a “`config.seed`-
  derived SplitMix64 stream” (PAPER line 480). Is there one shared stream or separate
  domain-separated streams? What is the draw order? Does the first eligible frame consume
  a uniform draw when `d² := d²_max` / `p_spawn = 1` (PAPER lines 353–356, 481–486)?
- `config.seed` is absent from the §4.1 defaults table (PAPER lines 118–162) and has no
  default/type/domain/validation entry in WP-01 line 45.
- `r_best` has no initial value, empty-cache sentinel, or first-comparison rule (PAPER
  line 261; WP-13 line 144); whether the cache is empty or initialized to a numeric
  value changes recycle behavior.
- WP-05 line 79 writes `e = p⊙h_prev − sg(h_t)` after writing `p ← clip(p − η_p e⊙h_prev,
  [−1,1])`, so the order and whether `p` means pre-update or post-update are ambiguous.
- The consolidated pseudocode never shows the residual-statistics update or the
  residual-cache update order; step 9 references the residual-cache update but not where
  `r_t`/`r_best` are injected.
- `VISION_RESET` (§5.4 lines 437–444) does not specify RNG state reset/redraw semantics
  beyond saying `W` is redrawn from `mix(config.seed, reset_count)`: stream creation vs
  continuation, whether reset clears ring/phase histories, and exact state persisted are
  unclear.

**Required resolution:**

1. Specify the `mix` function bit-for-bit (input widths, constants/operations or exact
   finalizer formula), SplitMix64 state width/update/output, conversion of words to
   uniforms (`[0,1)` mapping), and the exact Gaussian algorithm for `W_0` (all constants
   and rejection/transform steps). If using transcendental operations whose bit pattern
   is platform-dependent, state the determinism scope and supplied test vectors.
2. Define stream allocation with domain separation: separate seeds/streams for `W_0`,
   V0 seeding, and any other deterministic draw; state exact draw consumption by first
   eligible frame and every subsequent frame; state what `VISION_RESET` reseeds/restarts
   and how `reset_count` enters the derivation; define initial boot with `reset_count=0`.
3. Add `config.seed` to the defaults/symbol table with type, default (or required input),
   domain, validation, and persistence; add `r_best`/cache emptiness initialization and
   the strict-`>` tie rule. Specify the exact update order for Welford stats, residual
   stats, `u^res`, `r_t`, residual cache, `p`, and `W` in one authoritative pseudocode
   block; fix WP-05’s `e`/`p` notation to use explicit pre-update snapshots.
4. Add fixed test vectors in WP-01/WP-05 (and fixture/WP-14 if fixture RNG shares
   conventions): exact `mix` output(s), first SplitMix64 words, first Gaussian `W_0`
   entries/check value, and seeding draw sequence; add reset bit-reproducibility tests.

**Acceptance:** Two independent implementations following only PAPER and ENGINEERING
produce identical bytes for `W_0`, first seed, first reset, and first V0/V1 trajectory;
no initialization/order/draw is guessed.

### R4 — Phase-exit criteria and statistical estimators are undefined

**Evidence at `da96b9f`:**

- V1 exit (`PAPER.md` line 510; WP-11 line 129) requires “distortion plateau (relative
  Δ ≤ 1% over trailing 500 eligible frames)”, but distortion is never defined: no
  distance, average, window split, pre/post-update parameters, or comparison formula.
- `U` is defined at READY as `|{k: Active ∧ usage_k ≥ 1}| / V` (PAPER line 51), but is
  also used as a V1 exit criterion (line 510). It is unclear whether the denominator is
  `V` or the seeded subset `K` (especially on the reduced-vocabulary path), when
  `usage_k` is incremented/counted, and whether V0 seeded codes have usage 0 until
  selected in V1.
- V2 exit line 511 uses `ΔS ≥ 0.35·ln V` on a trailing 1000 eligible-frame window,
  while HQ-5 line 52 defines only `ΔS = S_uniform − S_learned`. Neither document defines
  `S_uniform`, `S_learned`, the surprisal to use, treatment of first/no-prior tokens
  and abstentions, whether Markov updates occur before or after scoring, log base, the
  exact token-order-shuffled baseline, or the estimator for the trailing window. Line
  511 calls the baseline “uniform” and “same-window token-order-shuffled control”
  without defining which quantity drives the threshold.
- HQ-4 line 51 defines `H(Z_t)/ln V` on held-out eligible tokens without specifying the
  estimator (plug-in vs bias-corrected), sample set, or majority rule; HQ-1/HQ-2 lines
  47–49 require 95% binomial CIs without specifying the CI method (Wilson,
  Clopper–Pearson, normal, etc.), denominator, or whether pass/fail is per seed or
  pooled across seeds.
- HQ-1 line 47 defines `Pr[z_t = z_{t−1}]` (frame-to-frame agreement) on structurally
  valid frames, while §9.2 line 605 defines “Flip-rate = fraction of held-out frames
  whose emitted token differs from the token for the corresponding untransformed
  baseline frame” and says “HQ-1 passes iff the CI lower bound ≥ 0.90”. These are
  different metrics (agreement vs flip, temporal pairing vs baseline pairing); the
  contradiction must be removed.
- HQ-3 line 615 names James–Stein shrinkage but does not give the exact cell/shrinkage
  formula, zero-count handling, deterministic permutation RNG/seed, or tie rule; HQ-5
  line 611 says token-order shuffle is “≈ 0” but lacks an exact acceptance estimator.
- Dual-ascent acceptance: line 390 uses a trailing `W_win = 2000` eligible-frame window
  and line 391 assesses `ρ̂` after V2 calibration, but V2 can exit after a 1000-frame
  `ΔS` window (line 511) and `τ` is frozen in V3 (line 503); V3 continues Markov
  learning (line 501) changing the φ distribution. When `ρ̂` is actually evaluated,
  whether it gates READY, and what happens if it fails after READY are undefined.
- WP-09 line 115, WP-11 line 129, WP-12 line 137, WP-14 line 153, and §9.4/§9.5 inherit
  these gaps.

**Required resolution:**

1. Define the V1 distortion metric and plateau rule with exact formulas, windows,
   eligible-frame counts, pre/post-update parameter snapshots, normalization/denominator,
   and tie behavior. Define `U` for V1 exit unambiguously (including reduced-vocab
   denominator and usage counting), and make §2 HQ-4 and §7.2 agree at READY.
2. Define `S_uniform`, `S_learned`, `ΔS`, the scored token subsequence, no-prior/ABSTAIN
   handling, update-before/after-scoring order, windowing, token-order-shuffle
   estimator, and exact V2 exit rule (which baseline and threshold are actually tested;
   how the logged shuffle controls relate). Specify whether HQ-5 uses the same estimator
   on held-out data and how it differs if at all.
3. Specify HQ-1 and HQ-2 exactly: temporal-agreement definition and pairing rules for
   HQ-1, untransformed-baseline flip definition for HQ-2, denominators incl. invalid/
   ABSTAIN frames and first frame/log gaps, CI method and formula, per-seed vs pooled
   aggregation, and majority rule where applicable. Remove the line 47 vs line 605
   agreement/flip contradiction.
4. Specify the entropy estimator and HQ-4 aggregation; give the exact James–Stein / MI
   estimator formulas, permutation protocol and RNG, null threshold, and seed rule for
   HQ-3.
5. Reconcile `W_win = 2000` dual-ascent acceptance with V2 exit at 1000 and V3 freeze:
   define when `ρ̂` is computed, minimum eligible sample, whether V2/READY waits for it,
   how `DEGRADED`/cap paths handle missing windows, and what happens if the band fails.
   Update phase table, WP-09/WP-11/WP-12 tests, and HQ documentation. Make thresholds
   exactly testable, not prose placeholders.

**Acceptance:** Every phase exit and HQ pass/fail can be computed deterministically from
written formulas; V2 cannot exit/READY on an undefined or impossible sample window.

### R5 — Fixture, `Y_t`, splits, held-out protocol, and sample counts remain incomplete

**Evidence at `da96b9f`:**

- The §9.2 fixture (PAPER lines 589–605; WP-14 line 153) still lacks deterministic
  definitions for: numeric RGB values of the wall (“mid-grey”) and floor (“darker”);
  wall-boundary jitter sampling distribution and RNG stream; A’s per-seed phase `φ`
  distribution; B/C initial positions, velocity ranges/distributions, fixed-point or
  continuous state representation, and exact reflection rule (center vs bounding box,
  boundary inequality, simultaneous/diagonal corner behavior); pixel-center/render
  antialias/rounding convention; and the exact order of all RNG draws.
- Transform details are incomplete: brightness/contrast `g,b` sampling distribution and
  whether sampled per frame or per channel; jitter `Δx,Δy` distribution and padding
  convention; Gaussian noise channel independence/clipping order; timing period
  distribution and timestamp rounding; adversarial burst placement/start/duration and
  whether noise replaces or adds to base frames.
- `Y_t` quadrant boundary behavior at exactly `x=32` or `y=32` is unspecified
  (inequality convention for each of the four quadrants).
- Fixture acceptance says “eligible-frame fraction ≥ 60% on the base stream” (WP-14
  line 153), while `PAPER.md` line 514 converts this to ≥ 7560 eligible in the 12600-frame
  train split. That conversion only follows if 60% is required **on the train split**;
  full-stream 60% does not guarantee train-split 60%. No acceptance requirement is stated
  for the held-out split.
- HQ-7 requires `≥ 5000 held-out eligible` frames presented in V3 (`PAPER.md` lines
  625–626), but the held-out split has only 5400 total frames (line 603), and WP-14
  only promises ≥ 60% eligible (expected 3240); meeting 5000 eligible requires ≥ 92.6%
  eligibility, which is neither guaranteed nor required. HQ-1/HQ-2 similarly say “on
  ≥ 5000 held-out frames (5400 available)” (line 603), while held-out eligible counts
  may be much smaller.
- Held-out evaluation conflicts with post-READY learning: line 603 says held-out frames
  are “never presented to the pipeline during training — they feed evaluation passes
  only”, but V3 Markov learning is active (line 501) and line 625 explicitly says
  `≥ 5000 held-out eligible frames presented in V3, Markov learning active`. There is
  no defined read-only/snapshot evaluation mode; evaluation passes would mutate Markov,
  `N_i`, gate state, and caches, making scores order-dependent and leaking held-out
  information back into the predictor inside the evaluation pass.
- HQ-1 is measured on the “static-or-mild-jitter scene” (line 47), “mild jitter …
  plus … object motion” (line 605), and “static arm … HQ-1 semantics measured here”
  (line 610) — three different scenes.
- HQ-7 control sensitivity line 630 says prototypes “must differ” across a
  `VISION_RESET` boundary, but without an explicit deterministic assertion/protocol that
  statement is not a check; clarify what is asserted and why it is guaranteed for the
  seeded RESET vector.

**Required resolution:**

1. Write an exact deterministic fixture specification (all constants, pixel/render
   conventions, RNG streams/draw order, distributions, reflection/tie/boundary rules,
   transforms, timing, arms, burst definition, label quadrant inequalities), and ensure
   WP-14 implements that spec without hidden choices.
2. State eligibility and label-balance acceptance per split where metrics are computed
   (train and held-out separately), or explicitly guarantee the required counts. Reconcile
   line 514’s 7560 figure with the exact split acceptance. Fix HQ-7’s impossible
   ≥ 5000 held-out eligible requirement (revise sample count/split/fixture guarantee or
   make the requirement contingent on a guaranteed minimum), and make HQ-1/HQ-2/HQ-5/HQ-7
   sample sizes and denominators exact and feasible.
3. Define a read-only evaluation mode or frozen snapshot for held-out scoring:
   specify which state is copied/frozen, whether Markov `w/ρ/N_i`, LIG `b/τ/c`,
   caches, and counters are updated during scoring, exact scoring order (pre/post
   update), and how HQ-3/HQ-4/HQ-5/HQ-7 runs are made independent and reproducible. Keep
   the training stream strictly train-split for all learning.
4. Resolve HQ-1 scene/pairing/denominator (see R4), distinguish any static vs mild-jitter
   measurements, and state exact event/frame inclusion rules. Make reset-boundary
   sensitivity an explicit deterministic test with expected fields, not a vague “must
   differ” claim.
5. Ensure `Y_t` isolation tests (permutation invariance + API boundary) cover the
   read-only evaluation path and all fixture arms; confirm no `Y_t` path enters WP-01..WP-11.

**Acceptance:** A reader can regenerate byte-identical streams and labels for all 5
seeds and all arms, every held-out metric has a guaranteed enough eligible sample, and
no held-out frame mutates learned state during evaluation.

### R6 — LIG, lifecycle, and edge-case contradictions remain

**Evidence at `da96b9f`:**

- **Zero-eligible deadlock:** `PAPER.md` line 488 says with zero eligible frames the
  60 s stream-time guard holds the pipeline in `DEGRADED`/`NOT_READY` until frames
  arrive, but line 492 defines the guard as `τ_t − τ_last_valid > guard_ns` over
  structurally valid frames (line 162 “no-valid-frame guard”). A stream of structurally
  valid frames that are all `BelowNormFloor` keeps `τ_last_valid` advancing (if updated
  on valid frames), never increments an eligible-frame cap, never seeds a code, and V0
  never exits. `τ_last_valid` is also never defined as a persisted field or update rule,
  and line 518’s clearing rule is ambiguous for cap-not-met overlays.
- **Bypass gate score missing:** the bypass branch in `PAPER.md` §4.8 lines 360–362 and
  WP-09 line 113 never computes `φ_t`, although every emitted `VisionTokenEvent` must
  have finite `gate_score ∈ [0,1]` (§8.1 line 540) and line 331 only gives the sentinel
  rule for abstaining/invalid frames. Eligible V0/V1 events have no defined
  `gate_score` (or `gate_threshold` behavior) in bypass.
- **`NotReady` has two incompatible meanings:** §4.7 line 321 uses `NotReady` for the
  no-Active-code case with `token=ABSTAIN` and frozen gate state (`g_t=0`); §7.3 line
  520 uses `NotReady` for pre-READY eligible tokens “computed internally” while the host
  withholds them; §8.1 line 536 says `abstain_reason = None iff token active and
  consumable-phase token was eligible` and says `NotReady` marks eligible tokens
  computed pre-READY. The `token_id`, `abstain_reason`, `valid`, `event_boundary`,
  gate fields, and `admitted_to_learning` combinations for no-Active-code vs pre-READY
  computed token vs `CALIBRATING`/`DEGRADED` vs `ResetHold` vs `BelowNormFloor` vs
  invalid are not uniquely defined; WP-10 line 121 and WP-16 line 173 inherit this.
- **Noise-burst bound overclaim:** §4.7 line 327 and control arm (e) line 614 state
  admissions are bounded by Theorem 1 `A ≤ B_cap + ρ*·E`, but Theorem 1 line 383
  applies only when the bucket governs (`V2/V3`, line 387 explicitly says bypass
  `A = E_T ≤ T`). In V0/V1 bypass `A = E_T` can exceed the theorem bound. Qualify the
  claim by phase/regime and define the phase in which the noise-burst control runs.
- **Markov mass claim is false:** line 300 says Retired/Unseeded destinations “no
  probability mass is consumed by unreachable tokens in emitted predictions”, but the
  formula at lines 275–277 normalizes over all `V` destinations; every untracked/
  Retired/Unseeded destination receives `α0` plus residual `ρ_i/(V−|tracked_i|)` mass.
  Those tokens do consume probability mass and reduce mass assigned to Active tokens.
  Correct the statement or redefine the state support/normalization and redo Lemma 3,
  `s_max`, and all related claims.
- **State-machine typo:** line 409 says `Active/Dormant/Unseeded → Retired` only at
  READY, while table line 414 and text line 418 say `Active` stays `Active` at READY and
  only `Dormant`/`Unseeded` become `Retired`. Clarify the exact transition table and
  the state of an `Unseeded` slot at READY.
- **`N_warm` scope conflict:** §4.4 line 261 says recycling eligibility uses “total
  admitted-frame count ≥ N_warm”, while WP-06 line 89 says “within-V1 admitted count ≥
  N_warm”. Since V0 bypass counts admissions, these produce different recycle timing.
  Define the counter, reset/phase start, and whether V0 admissions count.
- **HQ-7 freeze assertions incomplete:** §5.3 line 424 freezes `W`, `p`, both statistic
  families, `c_k`, `m_k`, `n_k`, `usage_k`, slot states, `τ`, spawning/recycling/
  dormancy, and `δ_h`, but §9.5 lines 625–631 only explicitly asserts prototypes, `W`,
  and “statistics likewise” (and in WP-06 line 91 only `c,m,n,usage,states`). Explicitly
  assert bitwise invariance of `p`, `m_k`, `n_k`, `usage_k`, `τ`, stats, slot states,
  cache/gate semantics, and unreachable spawn/recycle paths; define what is ephemeral
  `h_prev`/`z_prev` and not frozen.
- **DEGRADED overlay lifetime:** line 518 says `DEGRADED` clears when its trigger
  clears / cap-not-met phase proceeds past its exit evaluation; V0 line 509 says
  overlay until V1 exit criteria are evaluated; V1 line 510 says at cap log `DEGRADED`
  and proceed to V2. Specify the exact raise/clear conditions, status precedence, and
  whether the overlay persists into the next phase, with events/tests.

**Required resolution:** adopt exact rules for every bullet above, update all affected
sections, tables, WPs, tests, and persistence fields, and add adversarial/edge tests
(e.g. valid frames permanently BelowNormFloor at V0, bypass event finite gate score,
host-withhold token schema, noise burst in bypass vs governed phases, retired/unseeded
mass, phase overlay lifetime).

**Acceptance:** Every state/reason combination has one complete event rule; no deadlock
on structurally valid but never-eligible frames; theorem scopes match claims; lifecycle
state machine and mass accounting are consistent.

### R7 — Engineering contracts, DAG, persistence, CI facts, and validation gaps

**Evidence at `da96b9f`:**

- **WP-10/WP-11 direction:** WP-10 line 120 lists input/interface “from WP-11
  (status/version)”, but the DAG line 188 has WP-10 → only WP-01/WP-06/WP-09 and WP-11
  line 189 depends on WP-10; wave table line 205–206 puts WP-10 in wave 5 and WP-11 in
  wave 6. This is a cycle if implemented as an import; clarify whether status/version
  are values passed through WP-01 types/orchestrated calls and remove the contradiction
  (or add/redo edges, waves, critical path).
- **WP-16 sink ownership:** WP-10 line 119 says it “exposes `VisionObservationSink`”
  and its interface line 120 points to WP-16, while WP-16 lines 169–174 defines the
  trait in `sink.rs` and declares `Deps: WP-01, WP-10`; WP-11 line 128 also lists
  WP-16 interface but DAG line 189 has no WP-11 → WP-16 edge. Choose one owner and fix
  imports/DAG/waves/tests.
- **Missing stage inputs/ownership:**
  - WP-05 line 77 has no phase/mode input for its V2/V3 statistics freeze; WP-08 line
    104 has no phase input and no `g_t`/eligible input, and its I/O passes `P̂` but not
    `N_i` needed for `I_t = 1/(N_{z_prev}+1)`; WP-07 line 96 lists `s_t` as output while
    WP-08 line 104 also computes `s_t` (PAPER §3.1 assigns VP-6 predictor and VP-7
    estimator); reconcile the owner/interface.
  - WP-09 line 112 lacks phase/mode input needed to choose bypass vs bucket-governed
    and V2 dual-ascent vs V3 frozen τ; add it and update tests/orchestration.
  - WP-06 line 88 I/O lacks residual `r_t`/cache input from WP-08 while line 89 uses
    residual cache/recycling; its deps line 90 have no WP-08 edge. WP-08 line 104 says
    `r_t` feeds WP-06 “via WP-11 wiring”; decide exact ownership/dependency/waves
    (avoid same-wave dependency) and update DAG.
  - WP-04 line 70 says patch summaries are “computed here or in WP-05 … exactly one
    owner (WP-05 consumes `u_t`); this WP exposes the per-patch summary helper used by
    WP-05” — make one owner and state it in contracts/DAG/tests.
- **Persistence schema incomplete for bit-identical resume:** WP-13 line 144 omits the
  guard `τ_last_valid`/last timestamp, next/previous `frame_id`, `τ_t` monotonicity
  state, failed/reset/overlay details, and concrete storage for phase windows needed by
  V1 distortion plateau (trailing 500), V2 `ΔS` (trailing 1000), dual-ascent `ρ̂`
  (trailing 2000), seeding/recycle counters, `N_warm` counter, and any history buffers.
  “admitted/eligible counters (phase windows)” is not a schema for window contents.
  Distinguish checkpoint schema `version` from token-lifecycle `version` (both called
  `version` in line 144); define `allow_config_change` semantics (line 146) including
  which fields may change and effect on resume; `VISION_RESET` §5.4 lines 437–444 does
  not explicitly clear/reset ring contents, phase windows/counters, RNG/stream state,
  guard timestamps, or overlay state. Specify full reset and persisted schema for exact
  mid-phase resume.
- **CI artifact claim is false:** WP-12 line 139 requires “evidence artifact upload”
  and WP-15 line 164 says “uploaded via the existing artifact-upload convention”, but
  `.github/workflows/ci.yml` has no `actions/upload-artifact` step anywhere; `text-
  perception` job lines 94–105 only runs fmt/clippy/test. Remove the false claim or
  specify a new implementation step. WP-15 says “exact mirror” but adds
  `cargo test --release --package vision-perception --tests`, which the existing
  `text-perception` job does not run; correct the claim/commands or mark the addition
  as new.
- **Raw-frame range validation missing:** WP-02 line 51 says input
  `x_t ∈ [0,1]`, but exact rules line 53 only handle dimensions, NaN/Inf, timestamps,
  gaps; finite values outside `[0,1]` have no rejection reason/handling, while Lemma 4
  line 239 and Corollary rely on `x ∈ [0,1]`. Add an explicit range rule/reason,
  validation before DCN, tests, and contract updates. Clarify invalid reason precedence
  for ResetHold/no-Active/etc.
- **Complexity/persistence arithmetic:** PAPER line 463 and WP-13 line 147 write
  persistence/RNG size as `O(B_ring·P + ...)` omitting the channel factor `C` on ring
  storage (line 455 and WP-03 line 60 include `P·C·4+16`) and metadata; update formulas.
  Recompute exact codebook/Markov/resident/persistence byte approximations from the
  actual field schema and types (`f64`/`f32`/counters) — current approximations
  (`≈33 KB` codebook at lines 458/463 vs field sums; `≈8 KB` Markov line 459 vs `≈9 KB`
  line 463; `≤0.93 MB` line 463 vs WP-13 line 147) must be derived consistently and
  match total/resident numbers. Re-run Theorem 2 and HQ-6 budget accounting after all
  new persisted fields.
- **Stale repository fact:** `ENGINEERING.md` line 6 says repository base `main @
  2ab2b2a`; main now has later harness commits. Update base reference or state branch
  merge-base accurately. Verify all CI/MSRV/workspace facts against the actual repo
  (root `Cargo.toml` `rust-version = "1.89"` / members; `active_inference` MSRV 1.85;
  `ci.yml` jobs) and do not reintroduce removed false claims.

**Required resolution:** make every contract’s I/O/path/owner match the DAG and wave
ordering; fix all persistence/reset fields and formulas; add raw-frame range validation
and tests; correct CI/repo facts; recompute all memory/size/complexity numbers from the
schema; ensure WP-12/WP-15 tests/CI descriptions match actual workflow capabilities or
explicitly specify implementation changes that will add them. Update traceability,
milestones, risks, and delivery checklist accordingly.

**Acceptance:** Dependency graph is acyclic with every runtime import/wiring justified;
no missing phase/input/owner or duplicate output; exact resume mid-phase/mid-window is
possible; all memory formulas/numbers agree; CI claims are true against the repo or
clearly marked implementation additions.

### R8 — Cross-document consistency, proof labels, traceability, and claim calibration

**Evidence at `da96b9f`:**

- Several proof labels depend on the defects above: Lemma 2(iii-a) proof matrix row
  (`PAPER.md` line 569) must state its exact configuration; V2 stationarity, freeze,
  and `Proposition 2` inputs must match the chosen stats policy; Theorem 1/noise-burst
  claims must be phase-qualified; Markov lifecycle/mass claims and `s_max` must match
  the chosen normalization; `Lemma 4`/Corollary depend on raw range validation; every
  newly introduced symbol/default/estimator (guard timestamps, RNG constants/streams,
  fixture constants, statistical definitions, window histories) must appear in §4.1/
  contracts with domains and validation.
- `PAPER.md` §9.1 proof-vs-empirical matrix, §9.5 HQ-7, §9.3 controls, R-8, WP-05/09/12
  proof obligations and tests, and the delivery checklist must all reflect the revised
  R1–R8 rules, not just be patched in one section.
- `ENGINEERING.md` traceability line 278 says “Every rule added for findings F1–F8 has
  an owning WP, test, and CI gate above”; update for R1–R8 and confirm every requirement
  maps bidirectionally (PAPER → WP → test/CI, WP → PAPER) with no orphan. Update
  milestones M1–M5, risks R-1..R-10, and delivery checklist for new fields/tests.
- The round-3 report claimed two complete A–H cycles, 35 attacks, and final A–H pass
  despite contradictions in this list; do not repeat a claim without an explicit
  evidence matrix and a fresh verification of the final candidate. Do not claim previous
  F1–F8 are closed by reference; provide fresh exact evidence for every prior finding
  and every R1–R8 item.
- Check all arithmetic/symbol textual typos and stale values after edits (e.g. WP-08
  line 105 unmatched brace in `I_t = 1/(N_{z_prev}+1)}`, stale phase/freeze wording,
  `N_warm` wording, `W`/`W_px` usage, `ΔS` formulas, lifecycle version naming).

**Required resolution:**

1. After implementing R1–R7, do a full cross-document grep/audit of every affected
   symbol, default, equation, table, phase, lifecycle field, proof label, risk, milestone,
   traceability row, and CI/test claim. Re-audit proof validity after changes; downgrade
   any claim lacking a complete proof/assumptions to empirical/hypothesis with a test.
2. Add all new defaults/symbols/terms to the symbol/default tables and WP-01 validation
   invariants; ensure `config.seed`, RNG/mix constants, guard timestamps, fixture
   constants/distributions, statistical formulas/CI methods, windows, and reset rules
   have explicit domains and owners.
3. Update traceability, milestones, risks, delivery checklist, and final response with
   exact new commit line/section references; ensure no stale claim remains and report
   Gate A–H evidence honestly.

**Acceptance:** Final two files are internally consistent, every proof assumption and
label is accurate, every rule has an owner/test/CI gate, and the final report's claims
match the final diff.

---

## Cross-cutting checks

1. All new symbols/defaults/equations/phases/lifecycle fields/statistical estimators
   appear in both documents and in WP-01/WP-11/WP-13 contracts; no stale values remain.
2. Preserve every prior fixed item B1–B7, E1–E5, Q1–Q5, and FOLLOWUP-2 F1–F8; do not
   regress the frozen 13-tool boundary, two-file diff, docs-only rule, or honest v0
   scope.
3. Update `ENGINEERING.md` risks, milestones M1–M5, traceability matrix, and delivery
   checklist to reflect every R1–R8 change; verify no orphan requirement/WP and no false
   CI/repo claim.
4. Re-audit time/memory/byte formulas and numeric sums after adding persistence state,
   RNG streams, fixture/window histories; no quadratic bottleneck.
5. Keep all proof-vs-empirical classifications honest; label conditional results with
   their exact assumptions; never claim empirical hypotheses as proved.
6. If a requirement genuinely cannot be proved, label it empirical/hypothesis with a
   concrete test; do not weaken the fixed intent or fake a proof.

---

## Mandatory assessment gates — repeat until all pass

Use the full **Gates A–H** from `PERCEPTION/VISION/HARNESS/FOLLOWUP.md`, plus the
targeted checks below. Do not claim completion from one pass. Run at least **two
complete A–H cycles from the final candidate**, and for every mathematical change re-run
Gates B and C; for every interface/lifecycle change re-run D; for every LIG/phase
change re-run E; for every WP/DAG change re-run F. Fix any failure and restart the full
cycle. Perform at least **35 concrete hostile attacks** and record resolutions.

### Gate A — Finding coverage

Build a matrix for every R1–R8 with exact section/equation/WP/test evidence. Also build a
fresh matrix for previous B1–B7, E1–E5, Q1–Q5, and FOLLOWUP-2 F1–F8 proving they remain
closed. No row may be “partially addressed”, “already fine”, or deferred (except the
explicitly deferred WP-16 host implementation contract). Confirm all new defaults appear
in symbol tables and WP-01.

### Gate B — Mathematical proof audit

For every definition/update/lemma/proposition/theorem:
- Check initial states, domains, denominators, normalizations, limits, clipped/
  normalized updates, Welford/EMA formulas, frozen-stat cases, lifecycle transitions,
  and mass accounting.
- Construct counterexamples: zero `W`, static scene with frozen stats vs updated stats,
  all structurally valid frames BelowNormFloor, `ABSTAIN` as source/destination,
  retired/unseeded mass, empty codebook, seeding cap, reduced-vocabulary path,
  saturation, bypass gate score, post-READY updates, invalid timestamps, gaps, reset
  mid-window, exact boundary `Y_t`.
- Verify every “proven” item has assumptions and valid proof; downgrade unproved
  dynamic claims to empirical/hypothesis with tests.

### Gate C — Complexity/memory audit

Re-derive operations and bytes from actual equations/types (`f32` vs `f64`, counters,
metadata, RNG streams, persistence/window histories, fixtures, CI). Recompute exact
codebook/Markov/resident/persistence figures and ring formula with `C`; confirm no
quadratic bottleneck and budgets consistent after R3/R7.

### Gate D — Representation, interface, lifecycle audit

Confirm one feature map; no symbol clash; exact `u_t`/shapes; initialization; stats
freeze; token-ID lifecycle frozen/bounded post-READY; active/dormant/retired/unseeded/
reset schemas; complete `VisionTokenEvent`/`VisionReadyEvent`/`VisionResetEvent`/
`VisionObservationSink` semantics (including `NotReady` vs no-Active vs ResetHold vs
BelowNormFloor); `FactoredSpace` cardinality; no factor writes/frozen tools; exact
move/tie semantics.

### Gate E — Learning, LIG, phase, fixture audit

Confirm gate timebase/theorem/pseudocode/metric match; bypass `φ_t` and `gate_score`;
ABSTAIN/edge rows complete; seeding probability exact; phase update table exact;
distortion/U/dual-ascent/READY timing exact; `Y_t` and fixture fully deterministic;
split/sample sizes feasible; held-out read-only evaluation; statistics/CI/MI rules
executable; no leakage/fake success; static control config matches Lemma 2(iii-a).

### Gate F — Engineering plan audit

Recompute DAG/waves/critical path from corrected edges; every WP has full contract and
owning tests/CI; fix WP-05/06/07/08/09/10/11/16 contracts and ownership; WP-13 schema
covers all new fields/windows/reset; WP-12/WP-15 CI claims match actual repo or state
new steps; traceability bidirectional and complete; milestones/risks/checklist current;
raw-frame range validation included.

### Gate G — Hostile red-team review

Act as a fresh hostile reviewer; list and answer at least **35 concrete attacks** across
math, initialization, Welford, stats freeze, lifecycle, LIG rates, abstain/NotReady,
seeding, phase transitions, distortion/ΔS/U/dual-ascent, fixture/labels, held-out
evaluation, complexity, DAG/CI, persistence, and frozen boundary. Resolve every attack
in the documents or label limitation with a planned empirical test. Any genuine hole
restarts affected gates.

### Gate H — Final consistency and repo compliance

- `git diff --name-only <merge-base>..HEAD` shows only `PAPER.md` and `ENGINEERING.md`.
- No stale symbols/values/old phase claims/lifecycle contradictions across both docs;
  grep for stale phrases and corrected values (`post-READY`, `pre-READY`, `V2`, `V3`,
  Welford, residual, `N_warm`, `within-V1`, `total admitted`, `NotReady`, `ΔS`,
  `distortion`, `mix`, `r_best`, `τ_last_valid`, `upload-artifact`, `B_ring·P`,
  `0.15 MB`, `4 bytes`/`P·C·4`, `W=64`, etc.) and confirm each occurrence is correct or
  intentionally historical.
- References real/verified; final-form prose; proof labels accurate.
- Commit only two files; push to update PR #61; do not merge.

---

## Final response format

Report:

1. **Delivery:** branch/commit/PR, file paths, base/merge-base, confirmation diff
   touches exactly two spec files, docs-only, frozen 13-tool catalog untouched.
2. **R1–R8 resolution matrix:** each item → exact revised sections/equations/WPs/tests.
   Also include a regression matrix for previous B1–B7/E1–E5/Q1–Q5 and FOLLOWUP-2 F1–F8.
3. **Gate verdicts:** cycles run, final A–H status (all pass simultaneously on final
   candidate), red-team attack count and resolutions, any residual risks (none blocking).
4. **Explicit statement:** fixed intent intact; every claim properly classified; no
   blocking issue remains.

Do not declare success if any R item or gate fails. Keep revising until the final two
documents are internally consistent, mathematically honest, and implementable end to end.
