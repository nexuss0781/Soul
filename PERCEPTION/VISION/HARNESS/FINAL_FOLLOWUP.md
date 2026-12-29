# Vision Perception Design — FINAL Reinforced Follow-Up (End-to-End Completion Mandate)

> Paste this entire file into the coding agent that owns PR #61.
> This is the **final consolidated follow-up / final design completion pass**: it
> closes every blocking defect found in independent review of commit `289e389`,
> carries forward every still-binding requirement from all earlier harnesses, and
> mandates an explicit TODO-and-evidence closure before merge. It is **docs-only**,
> still exactly two delivered files.
>
> **No further design follow-up will be issued after this pass.** The reviewer will
> verify this pass and merge PR #61 once every TODO item, every S1–S10 condition,
> every R1–R8/B/E/Q/F regression, and Gates A–H pass. Do not ask for another design
> round; address everything below end to end in this revision.

You are the **vision-perception design lead / reviser** for the Soul child AGI.

## Current baseline and review verdict

- Repository: `nexuss0781/Soul`.
- PR: **#61** — `docs(vision): perception design paper and engineering decomposition`.
- Branch: `arena/d87e132e-soul`.
- Current PR head: **`289e389566591de77f50e074eb60ba8f8efd35b4`**
  (`docs(vision): round-4 revision closing findings R1-R8`), parent `da96b9f`.
- Delivered files (only these two):
  - `PERCEPTION/VISION/SPEC/PAPER.md` (722 lines at `289e389`, SHA-256
    `14b36eb32bc5cb2ca537440ce4698a533b96068dfabe4cdf68b21b8d9eeb7221`)
  - `PERCEPTION/VISION/SPEC/ENGINEERING.md` (298 lines at `289e389`, SHA-256
    `a5e38b4358784b2b634ea32a3171885f774c5e2e4a55b06b239d6a474fadf61a`)
- Branch merge-base with `main`: `2ab2b2ad4da7fc214a2e29460d5105c03e336a75`; `main`
  also carries the review harnesses under `PERCEPTION/VISION/HARNESS/`.
- Earlier harnesses: `HARNESS.md` (original review bar), `FOLLOWUP.md` (round-2
  findings B1–B7/E1–E5/Q1–Q5 and Gates A–H), `FOLLOWUP-2.md` (round-3 findings
  F1–F8), `FOLLOWUP-3.md` (round-4 findings R1–R8), and `FOLLOWUP-4.md`
  (round-5 findings S1–S10). All are mandatory reading; this file is the final
  consolidated, self-contained reinforced mandate.

The independent review of `289e389` returned **CHANGES REQUESTED — not approved for
implementation**. The round-4 revision made substantial, genuine improvements:
statistics are now consistently phase-gated in the operational phase table and the
authoritative pseudocode; Lemma 2(iii-a) is restricted to its exact prerequisite;
the SplitMix64/`stream_seed`/sum-of-12 Gaussian construction has explicit test
vectors that were independently recomputed and matched; the distortion/U/`ΔS`/Wilson/
MI/`ρ̂` definitions are far more concrete; the fixture, splits, label rules, and
read-only evaluation intent are specified; and persistence/reset schemas and raw-frame
range validation improved. The two-file branch diff was verified, and the frozen
13-tool catalog was untouched.

The round-4 report claiming all R1–R8 closed and all gates passing is **not accepted**.
Concrete blocking defects remain, and several previously closed items regressed or
were only partially wired. **Gates B, D, E, F, and H fail as written**; Gate A cannot
be accepted where its R1–R8 closure matrix repeats claims contradicted by S1–S10
below; Gate C must be re-derived because S10's persistence byte accounting disagrees
between PAPER §6 and WP-13. The findings below are the authoritative defects now to
close.

### Mandatory TODO-first working contract (enforced)

This contract is part of acceptance, not optional advice.

1. **Write the TODO roadmap first, before editing either spec file.** Create a
   structured working TODO (in your response/work notes; do **not** add or modify a
   repository `TODO.md`, because the branch diff must remain exactly the two spec
   files) with one explicit item for:
   - every numbered required-resolution bullet of S1–S10 (including every sub-bullet
     and every acceptance condition);
   - every R1–R8 regression row;
   - every prior B1–B7, E1–E5, Q1–Q5, and F1–F8 regression group;
   - Gates A–H, repo compliance, diff/two-file verification, and the final response
     checklist.
   Each TODO row must name: **ID, target file(s)/section(s), exact change/confirmation
   required, and the verification evidence you will provide**.
2. **Work the TODO to completion.** Mark an item complete only after the exact rule,
   formula, table/pseudocode, WP contract, test/acceptance text, risk/traceability
   update, and cross-document consistency it touches are all updated. Do not collapse
   multiple findings into a vague “audited” row. If a genuine blocker cannot be
   resolved, stop and report it explicitly; do not claim completion.
3. **Final response must start with the completed TODO table.** Every row must be
   checked/completed with precise final section/line/WP/test evidence. Any unchecked
   row, “partial”, “already fine”, “by reference”, or unverified claim fails Gate A and
   blocks merge. After the TODO table provide the delivery, S1–S10/R1–R8/prior
   matrices, A–H gate results, hostile-attack count, and explicit final statement
   required below.
4. **Finality/merge contract.** This is the last design pass: fix all described
   contradictions in the existing two files rather than proposing another follow-up or
   deferring items. On successful independent verification of the completed TODO,
   matrices, and Gates A–H, the reviewer will **merge PR #61** (no further design
   round) and the project will finalize the spec phase and begin implementation from
   WP-01 in dependency-wave order. Do not merge PR #61 yourself, force-push, or alter
   the frozen 13-tool catalog.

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

- The current both files at `289e389` (and current branch head if newer).
- `PERCEPTION/VISION/HARNESS/HARNESS.md`, `FOLLOWUP.md`, `FOLLOWUP-2.md`, and
  `FOLLOWUP-3.md` — original review bar and every prior mandatory finding.
- `ROADMAP.md`, `Curriculum.md` (especially §0–§2).
- `SPECS/UNIFIED_DESIGN.md` (especially §3.2 episode record and §6 whole-mind
  checkpoint), `SPECS/INTERCONNECTION.md`, and `src/memory/format.rs`.
- `active_inference/src/model/types.rs`, `factored.rs`, `engine.rs`,
  `active_inference/Cargo.toml`; root `Cargo.toml`.
- `src/unified/tool-catalog.json`, `src/unified/tools.rs`,
  `.github/workflows/ci.yml`.

Line numbers below refer to commit `289e389`; relocate after edits.

---

## Blocking findings to close (S1–S10)

These S1–S10 are new round-4 review findings and are distinct from FOLLOWUP-3's
R1–R8 (which must remain closed). Every S item is blocking. “Resolved” means the
document contains a precise, consistent, implementable rule and every matching
engineering WP/test/CI/risk/traceability entry is updated. Patching one sentence while
leaving a contradiction elsewhere is not a resolution.

### S1 — Valid-cap, overlay, starvation, and reset-hold logic is unreachable or self-defeating in the authoritative pseudocode

**Evidence at `289e389`:**

- PAPER §4.8 pseudocode (`PAPER.md` lines 365–400) increments `valid_in_phase` at
  step 2 (line 365), refreshes `STARVE_VALID`, and updates `τ_last_valid ← τ_t`.
  But step 5 (lines 369–370) returns `done` for **every** `ResetHold` or
  `BelowNormFloor` valid frame, and step 6 (line 377) returns `done` when no `Active`
  code exists. All phase-exit checks, valid-cap checks, `STARVE_ELIGIBLE` clear,
  overlay updates, and transition handling occur only at step 12 (lines 396–399),
  after those early returns.
- There is **no valid-cap check anywhere in the pseudocode**. The valid caps promised
  in PAPER line 515 (`cap_mult ×` eligible caps) and in the phase table lines
  532–535, plus WP-11 line 132, risk R-11 (`ENGINEERING.md` line 251), and the
  termination proof at PAPER line 537–538, cannot execute. On an all-`BelowNormFloor`
  or all-no-`Active` stream, step 5/6 returns forever: V0 never reaches the 2400-valid
  `K=0` starvation hold, V1/V2 never reach their 12000-valid caps, and the stream
  state is not bounded as claimed.
- `STARVE_ELIGIBLE` is defined to be raised on a valid-but-ineligible frame (PAPER
  line 556) and cleared on the next eligible frame (line 398), but the pseudocode
  never raises it. `τ_last_eligible` is read conceptually by that rule but is **never
  assigned** anywhere in the pseudocode (including step 12).
- `STARVE_VALID` refresh at step 2 (line 365) is placed after `τ_last_valid ← τ_t`;
  if “refresh” compares the new arrival to the just-overwritten timestamp, the gap is
  always zero and the flag can never raise. The exact compare-before-write ordering is
  not stated.
- Reset-hold bookkeeping is contradictory: §5.4 line 461 sets `phase := V0` at
  `VISION_RESET`, while line 465 says “On acknowledgement: … phase V0 begins”. The
  pseudocode step 4 updates encoder statistics on every valid frame when `Φ ∈ {V0,V1}`
  before checking `ResetHold` at step 5, and step 2 increments `valid_in_phase`; the
  edge table line 333 says `Enc↓ iff phase V0 (reset sets phase V0) ∧ valid`, so
  `ResetHold` frames can mutate encoder statistics and phase counters before the host
  acknowledges reset. Depending on which sentence is read, the same ResetHold frame
  either updates or does not update encoder state.

**Required resolution:**

1. Rewrite the §4.8 authoritative pseudocode with explicit control flow such that no
   frame outcome can bypass required bookkeeping. State exactly, per arrived frame:
   when `frame_id` and `τ_prev_arrived` update; when the old timestamp is compared;
   which valid-frame counters/flags update for valid eligible, `BelowNormFloor`,
   no-`Active`, and `ResetHold` frames; and which outcomes proceed to a shared tail
   containing valid-cap checks, eligible-cap/estimator checks, overlay raises/clears,
   and phase transitions.
2. Specify compare-before-write order for both starvation guards: `STARVE_VALID`
   evaluates `τ_t − τ_last_valid > guard_ns` against the previous valid timestamp
   before overwriting `τ_last_valid`; `STARVE_ELIGIBLE` evaluates
   `(τ_last_eligible unset) ∨ (τ_t − τ_last_eligible > guard_ns)` on a valid-ineligible
   frame, updates/maintains `τ_last_eligible ← τ_t` on each eligible frame, and clears
   `STARVE_ELIGIBLE` on eligibility. Define `τ_last_eligible` initialization and
   persistence.
3. Define reachable valid-cap behavior for every phase and every outcome class. Make
   explicit: V0 `K=0` valid-cap hold (reset counter scope, `v0_hold_count`, repeat
   behavior, status/overlay, what makes it resume); V1 and V2 valid-cap exits with
   insufficient eligible/estimator samples (tie to S3); whether a valid-cap exit sets
   the same `CAP_V*` overlay as an eligible cap; and exact precedence if an eligible
   exit criterion and a valid/eligible cap both trigger on the same frame.
4. Resolve `ResetHold` state semantics in one place: whether `phase` remains a
   pre-reset/staging phase until acknowledgement or becomes V0 at request; freeze all
   statistics, counters, rings, flags, and caches during hold (or state exact updates
   if not); define timestamp/frame_id handling during hold; and state whether hold
   frames count toward any cap. Align PAPER §5.4, §4.7 line 333, §4.8 steps 2–5,
   WP-11, and tests.
5. Update phase table, termination paragraph, WP-11 test plan/acceptance, R-11, the
   proof-vs-empirical matrix (phase termination), and add adversarial streams:
   all-valid/all-`BelowNormFloor`; valid stream that never yields `Active`; sparse
   eligible frames with gaps; reset held indefinitely across valid frames; V0 `K=0`
   hold followed by recovery; V1/V2 valid-cap bind with partial windows.

**Acceptance:** Every claimed cap, hold, overlay, and transition is reachable in the
written algorithm on every valid stream class; no early-return path skips a cap or
overlay obligation; ResetHold has one explicit state/update rule; pseudocode, table,
edge table, WPs, and tests agree line-for-line.

### S2 — Distortion plateau accepts worsening distortion and has an undefined zero-mean branch

**Evidence at `289e389`:**

- PAPER §7.2.1 line 541 defines:
  `Plateau ⟺ mean_prev = 0, or (mean_prev − mean_recent)/mean_prev ≤ 0.01`.
  If `mean_recent > mean_prev`, the ratio is negative and therefore `≤ 0.01`, so a
  distortion increase of arbitrary size is classified as a plateau and permits V1 to
  exit. The criterion is one-sided and does not require non-increasing distortion.
- When `mean_prev = 0`, the definition declares plateau regardless of `mean_recent`
  (including `mean_recent > 0`), and the fallback branch is presented as an
  unconditional disjunct rather than a defined non-increasing case. `0/0` relative
  change is not defined.

**Required resolution:**

1. Define plateau as a two-sided non-increase test, e.g.
   `Plateau ⟺ (mean_prev = 0 ∧ mean_recent = 0 [or explicitly defined absolute
   tolerance δ_abs]) ∨ (mean_prev > 0 ∧ mean_recent ≤ mean_prev ∧
   (mean_prev − mean_recent)/mean_prev ≤ 0.01)`.
   If an absolute tolerance for the zero branch is chosen, add it to §4.1 with
   domain/validation and use it consistently; otherwise require exact zero.
   Worsening (`mean_recent > mean_prev`) must always yield false.
2. State how ties, non-finite/zero values (none should occur), and the first frame on
   which the 1000-entry ring is full are handled; retain eligible-only updates.
3. Update V1 exit table, §7.2.1, proof matrix (empirical status), WP-11 tests/acceptance,
   and add counterexamples: rising distortion sequence, zero-to-positive sequence,
   equal means, and a genuinely decreasing sequence.

**Acceptance:** A sequence with increasing distortion can never satisfy V1's plateau;
the zero-mean branch is total and exact; a deterministic unit test covers each branch.

### S3 — V2 `ΔS` and `ρ̂` ring-full assumptions are false on legal streams and cap exits

**Evidence at `289e389`:**

- PAPER §7.2 line 534 requires `eligible_in_V2 ≥ 2000` on normal exit and claims
  “`ρ̂` (2000-ring, necessarily full)”. The admission ring is cleared at V2 entry
  (line 534/entry) and counts eligible V2 frames, so normal exit does fill it; but the
  same row allows exit at 3000 eligible or the **valid cap 12000** (lines 534–535).
  A valid stream can hit 12000 valid frames with fewer than 2000 eligible frames
  (e.g., mostly `BelowNormFloor` or invalid), so the admission ring can be partial or
  empty. Line 545 itself says `ρ̂` is defined iff the ring is full. The cap-path
  instruction “evaluate `ρ̂` likewise” (line 534) is therefore undefined.
- PAPER §7.2.1 line 543 says the V2 normal-exit minimum of 2000 eligible frames makes
  the 1000-value surprisal ring “full and non-stale”. This is false: the surprisal
  ring receives a value only on **scored transitions** (`z_prev existed at step 7`),
  and any invalid frame clears `z_prev` (§4.7 line 323, pseudocode step 1). A legal
  stream with many invalid frames can contain 2000 eligible V2 frames but fewer than
  1000 scored transitions (or almost none), leaving the surprisal ring partial or
  empty. `S_learned = mean(ring)` and `ΔS_win` are then undefined, yet the normal exit
  inequality is written as if evaluable.
- `ρ̂` at V2 exit is also used at PAPER §4.8 line 413 and R-5 (`ENGINEERING.md` line
  245) as if always defined; the same gap affects V3 trailing-`ρ̂` clear checks and
  `RHO_BAND`/`CAP_V2` transitions.

**Required resolution:**

1. Define explicit counts (`scored_in_V2` or equivalent) and ring-fill predicates.
   State exact conditions under which `S_learned` and `ΔS_win` are defined (full
   1000 scored samples), and under which `ρ̂` is defined (full 2000 admission
   samples). Required normal-exit minimums must guarantee both rings are full; cap
   exits need explicit “estimator unavailable” semantics rather than `mean(ring)` on
   partial data.
2. Specify the exact V2 valid-cap path: which overlays are raised, whether `ΔS_win`
   is computed/reported, whether `ρ̂` is evaluated now or deferred, and how V3 handles
   a partial admission ring (when `ρ̂` first becomes defined; whether `RHO_BAND` is
   raised/cleared then; how this interacts with S4 and `CAP_V2` clearing).
3. Define scored-transition inclusion precisely for normal and cap paths, including
   first eligible frame, invalid resets, gaps, `BelowNormFloor`, no-`Active`, and
   whether the ring wraps. State exact minimum sample counts for the shuffle control
   associated with `ΔS_shuf` and V2 logging (and what is logged if the threshold is
   not met).
4. Update PAPER §4.8/§7.2/§7.2.1, phase table, R-5, WP-11/WP-12 tests/math,
   persistence fill counts, and add streams with alternating valid/invalid,
   all-invalid-then-eligible, and valid-cap-with-sparse-eligible.

**Acceptance:** No undefined `mean`/`ρ̂` can be compared to a threshold on any
reachable path; normal V2 exit guarantees full estimator windows; cap exits report an
explicit, deterministic availability state and transition cleanly.

### S4 — Sticky CAP overlays can permanently withhold tokens on reachable paths

**Evidence at `289e389`:**

- PAPER §7.3 overlay table lines 557–559 clears `CAP_V0` only when “V1 exits
  normally”, `CAP_V1` only when “V2 exits normally”, and `CAP_V2` only when the
  trailing-2000 `ρ̂` enters band in V3. `CAP_V1` is raised at V1 cap exit (line 533)
  and `CAP_V2` at V2 cap exit (line 535). `CAP_V0` is raised at V0 cap exit (line
  532).
- If V0 exits by cap and V1 later exits by cap, `CAP_V0` and `CAP_V1` are both set;
  `CAP_V0` can no longer clear because V1's normal exit never occurs, and `CAP_V1`
  remains unless V2 exits normally. If V2 also exits by cap, `CAP_V1` can never clear
  because V2's normal exit never occurs. In V3, status precedence (line 549) makes
  any non-cleared flag `DEGRADED`, and while status ≠ `READY` the host withholds
  tokens (feeds `ABSTAIN`). Thus a reachable cap path can enter V3/READY with
  un-clearable overlays and permanently withhold all tokens. This also contradicts
  line 535's stated V3 recovery for `RHO_BAND`/`CAP_V2`, WP-11's acceptance that
  READY can follow a cap path with `CAP_V2` reported, and fixture acceptance paths
  that expect reduced-vocabulary tokens after cap recovery.

**Required resolution:**

1. Choose and state one coherent overlay lifetime semantics: either every CAP flag
   has a reachable clear condition in later phases/V3, or cap-path entry into V3 is
   explicitly a terminal `DEGRADED`/withheld state (then remove/qualify any wording
   that promises tokens or recovery on that path and add tests/acceptance for the
   terminal behavior).
2. For the chosen policy, give exact raise/clear conditions and phase scope for all
   six flags, including when a flag is raised on an eligible cap vs valid cap, what
   happens on transition through multiple phases, and when `VisionReadyEvent` is
   emitted. `CAP_V0`/`CAP_V1` must not retain a clear condition that can only occur
   in a phase already passed. If recovery in V3 is chosen, define exact windows/
   conditions and interaction with the S3 ring-fill availability.
3. Ensure status precedence and host withholding behavior are consistent: state
   whether `READY` with overlays is possible, what status is emitted, and whether
   token events still carry computed IDs while host feeds `ABSTAIN`. Update §7.3,
   WP-11/WP-16 tests, risk R-9, and traceability.
4. Add transition tests: cap at V0 only; cap at V0+V1; cap at V1+V2; cap at V2 with
   partial `ρ̂` ring; recovery to band; reset clearing overlays.

**Acceptance:** Every reachable flag/phase combination has an explicit clear rule or
an explicit terminal policy with no contradictory READY claim; no path silently traps
the pipeline in `DEGRADED` while another section says it reaches usable READY tokens.

### S5 — WP-13's CRC32 claim misstates the repository convention

**Evidence at `289e389`:**

- `ENGINEERING.md` WP-13 line 147 specifies trailing **CRC32** “(mirrors the repo's
  hand-written checkpoint convention, `SPECS/UNIFIED_DESIGN.md` §3.2 'whole mind')”,
  and R-3 line 243 repeats `VISION-CHK-v1 ... + CRC32` as closed.
- Repository facts at the reviewed base: `SPECS/UNIFIED_DESIGN.md` §3.2 (line 125) is
  **Episode record v2 (`EP02` inside `LEP2`)** — it is not the whole-mind checkpoint
  section. The whole-mind checkpoint is §6 (line 303, "Checkpoint v2 — whole-mind
  pause/resume (D4)"); its formats use an **FNV-1a checksum `u64`** (e.g. `EMST` v2
  line 316, `ESNP` v1 line 329), matching the reference implementation
  `src/memory/format.rs::fnv1a64` (lines 21–28, with reference vectors lines
  119–124). No CRC32 convention is stated there.
- WP-13 does not specify CRC32's polynomial, init value, final XOR, reflected input/
  output flags, width/layout, endianness, or what byte range is checksummed; “trailing
  CRC32” is therefore not an implementable codec contract and cannot guarantee exact
  cross-implementation compatibility.

**Required resolution:**

1. Either adopt the repository's actual checksum convention — **FNV-1a 64-bit** with
   exact offset/prime/reference vectors and specified byte coverage/field position —
   or explicitly declare CRC32 a **new** vision format (not a mirror) and give its
   complete parameters (standard name/polynomial, init, xorout, reflection, width,
   endianness, coverage including whether the checksum field itself is covered) and
   test vectors. Fix the §3.2 citation to the real whole-mind checkpoint section (§6)
   if claiming repo precedent.
2. State validation order and no-mutation guarantee for magic/version/checksum/
   config/state failures (which error wins), and specify length-prefix/encoding
   rules sufficiently for an independent reader/writer to exchange checkpoints.
3. Update WP-13 format/acceptance/tests, R-3, PAPER persistence references, and the
   delivery checklist; remove “mirrors §3.2” if not literally true.

**Acceptance:** Every persistence-format claim matches the actual repo files or is
clearly labelled a new vision convention; checksum algorithm and coverage are
unambiguous; a second implementation can compute the checksum byte-for-byte.

### S6 — WP-15's CI facts are false against `.github/workflows/ci.yml`

**Evidence at `289e389`:**

- `ENGINEERING.md` WP-15 line 164 asserts the `text-perception` job and then states
  “**no `--release` test step and no `actions/upload-artifact` step anywhere in the
  file**; verified by grep”.
- Actual `.github/workflows/ci.yml`: the `verify` job (toolchain `1.99.1` at line 17)
  contains `cargo test --release --package soul-model --tests` at line 66. The
  `text-perception` job uses toolchain `1.89.0` at line 98 and has fmt/clippy/test at
  lines 103–105. No `actions/upload-artifact` step exists anywhere (that half is
  true). Thus a release test **does** exist in `ci.yml` today (for `soul-model`); a
  release test in the new `vision-perception` job is new only relative to the
  `text-perception` mirror, not new to the file.
- WP-15 line 165 correctly labels the vision release step and artifact upload as
  additions, but its preceding “no `--release` test step … anywhere” claim and the
  WP-12 line 140 “release step specified in WP-15 as an addition, not a mirror claim”
  wording must be reconciled with the real workflow; WP-15 line 168's “zero new
  dependencies” also conflicts with S8 if a path dependency/dev-dependency is added.

**Required resolution:**

1. Correct the verified-facts paragraph to state exactly: root workspace MSRV/members,
   `text-perception` toolchain `1.89.0` and fmt/clippy/test steps, `verify` toolchain
   `1.99.1` and its existing `soul-model` release test, and absence of
   `actions/upload-artifact`; cite file and line numbers or commands accurately.
2. Distinguish “mirrors the `text-perception` job” from “not present anywhere in the
   file”; mark vision-specific additions (release tests, artifact upload) explicitly
   and update WP-12/WP-15/milestones/checklist. Ensure no release-test or dependency
   claim is contradicted by the actual repo.

**Acceptance:** Every CI/MSRV/workspace statement in both documents is true against
the repo at delivery; additions are labelled as additions for the new job, not as
previously absent repo features.

### S7 — §8.4 evaluation mode is not a complete, replayable, read-only algorithm

**Evidence at `289e389`:**

- PAPER §8.4 line 611 says an evaluation pass “runs pseudocode steps 1–7”, maintains
  only ephemeral `z_prev`, `h_prev` “initialized empty at pass start”, emits events
  with `g_t = 0`, and leaves all trained state/counters/rings unchanged. Steps 1–7 do
  **not** update `z_prev`/`h_prev` (that is step 11, line 395). Without an explicit
  ephemeral step-11 update, every evaluation frame has no prior context: hysteresis
  is impossible, `s_t = s_floor` for all frames, `r_t` is undefined, and the claimed
  exact `token_id` replay (line 611; HQ-7 line 696) cannot hold.
- §8.4 line 611 says ephemeral caches are initialized **empty** at pass start, while
  HQ-7 line 696 says they are initialized “from the snapshot copies”. The snapshot
  set listed at line 611 contains no `h_prev`/`z_prev` copies, so these two statements
  contradict each other; operational post-READY replay starts with whatever caches
  V2/V3 carried, while an empty-start pass does not in general reproduce it.
- Emitted events require fields defined outside steps 1–7: `gate_score` (`φ_t`) and
  `gate_threshold` need step 9's `c_t`/`τ`; `event_boundary` needs `consistent_t`;
  `frame_id`/`timestamp`/counter behavior is unspecified even though counters may not
  be mutated; and `abstain_reason`/status (including V3 `DEGRADED`) is not defined for
  eval events. `c_t` and bucket state are absent from the snapshot list, so `φ_t`
  has no defined eval value.
- Snapshot timing/contents are incomplete. “frozen-at-READY parameter set … plus the
  Markov distribution tables” (line 611) does not say whether the Markov tables are
  captured at READY or after post-READY training on the rest of the train split (V3
  continues Markov learning, line 524/692–694); the held-out HQ-5 predictor therefore
  has two possible tables. The snapshot also omits the timestamp-monotonicity state:
  with `Δt_max = 500 ms` and held-out (or later) frames far from the snapshot's last
  train timestamp, carrying the stale `τ_prev_arrived` would emit `FrameGapExceeded`
  for the first held-out frame, while initializing it empty changes first-frame
  validation/gap semantics. `τ_prev_arrived`, `next_frame_id`, `b`, `c_t`, and the
  phase/status reported by eval events are not specified.
- The truth table §8.1 line 594 says `abstain_reason = None` iff `token_id ≠ V` and
  phase = V3 (`READY`), but phase V3 can be `DEGRADED` (host withholds tokens by
  status, line 549), and eval passes over a READY snapshot have `g_t = 0`; the
  event's token/reason/status semantics for eval and V3-DEGRADED are consequently
  ambiguous (see also S10).

**Required resolution:**

1. Write a self-contained normative evaluation algorithm with exact ordering:
   ephemeral timestamp/frame-id state initialization; validation/gap handling;
   DCN/forward using snapshot statistics (no updates); VQ assignment using ephemeral
   `z_prev` hysteresis; Markov probability read from the chosen snapshot tables;
   `s_t`, `r_t`, `u^res`, `I_t`; ephemeral gate computation (`φ_t`, threshold,
   `event_boundary`, and why `g_t = 0`); ephemeral step-11 cache updates; event
   emission; and explicit non-mutation of every trained/counter/ring field.
2. Define the snapshot object and capture point(s): exact fields (including or
   excluding `b`, `c_t`, timestamp state, `z_prev`/`h_prev`, Markov tables,
   `N_i`/`W_i`), when each is captured (READY vs end-of-train), whether multiple
   snapshots are allowed, and which snapshot each HQ-3/HQ-4/HQ-5/HQ-7 pass uses.
   Resolve the empty-cache vs snapshot-copy contradiction and make exact replay
   equality true by construction, or explicitly state the limited replay domain.
3. Define eval pass initialization for held-out sequences (empty timestamp state or
   an exact offset rule), frame_id allocation, reported phase/version/status, and the
   complete `VisionTokenEvent` field rules including `abstain_reason` for
   invalid/BelowNormFloor/no-Active/V3-DEGRADED cases. Ensure paired nuisance/base
   passes start from identical ephemeral state, and held-out timestamps do not
   spuriously fail `FrameGapExceeded` against a stale train timestamp.
4. Update PAPER §8.1/§8.4/§9.3/§9.5, WP-10/WP-11/WP-12/WP-14 contracts and tests
   (snapshot hash invariance, exact token replay, invalid/gap frames, paired passes,
   V3 overlays), and the final claims.

**Acceptance:** Evaluation mode is executable from the paper alone, produces all
required finite event fields, does not mutate trained state, passes exact replay
tests it claims, and does not conflate snapshot/current Markov or timestamp state.

### S8 — “Std-only / zero dependencies” contradicts the `FactoredSpace` integration requirement

**Evidence at `289e389`:**

- `ENGINEERING.md` §1 line 32 says vision is an independent crate with **zero external
  dependencies (std only)**; line 33 says integration uses only the public
  `Observation` (`usize`) and `FactoredSpace` APIs; line 30 says no `soul-model`
  dependency in v0 and WP-16 handles future `soul-model → vision-perception`.
- WP-10 (lines 119–125, especially line 122) requires `FactoredSpace::new(vec![V+1, …])`
  composition and mapping to `active_inference::Observation`; M4 line 221 requires
  `FactoredSpace` integration; WP-10 deps line 123 and DAG line 189 list only WP-01,
  WP-06, WP-09, with no `active_inference` edge. `FactoredSpace` and `Observation`
  live in the separate `active_inference` crate, which the root `Cargo.toml` excludes
  from the workspace and whose `Cargo.toml` declares MSRV `1.85`. No path dependency
  or dev-dependency is declared anywhere in the engineering plan.
- WP-15 line 168 acceptance says “zero new dependencies”, which cannot coexist with
  compiling code/tests that call `FactoredSpace::new` unless the dependency is
  host-owned and explicitly outside the crate.

**Required resolution:**

1. Choose one ownership boundary and make it consistent everywhere:
   - **Host-owned std-only vision crate:** vision exposes only `usize` token IDs and
     data types; it does not import `active_inference` in production or tests. Move
     `FactoredSpace` construction/mapping examples/tests to the deferred WP-16 host
     contract (or describe them as host pseudocode), update WP-10 objective/math/tests,
     M4, DAG, and PAPER §8.2 wording to make clear the vision crate itself is
     std-only; or
   - **Declared dependency:** add the exact path dependency (or dev-dependency, if
     only tests/examples use it) in the implementation Cargo contract, update WP-10
     deps, DAG/waves/critical path, CI/build plan, MSRV/workspace compatibility
     (root 1.89 vs active_inference 1.85), and remove/qualify every “zero external
     dependencies / zero new dependencies” claim as appropriate.
2. Verify and state the actual `active_inference` public API facts used (`FactoredSpace`
   constructor/validation, `Observation` type) without inventing methods, and state
   whether `soul-model` remains absent for v0.
3. Update WP-15/WP-16, M4, traceability, and tests consistent with the chosen option.

**Acceptance:** No sentence claims std-only/zero dependencies while the crate or its
tests call another crate; every dependency edge appears in WP deps, DAG, Cargo/CI
plan, and MSRV notes; `FactoredSpace` integration has exactly one owner.

### S9 — Burst control (g) has no consistent frame source, timestamp continuation, or split compliance

**Evidence at `289e389`:**

- Fixture split PAPER line 658: per seed frames `t ∈ [0,12600)` train, `[12600,18000)`
  held-out; training runs only on train and held-out frames are presented only via
  read-only eval mode. Timing line 660 fixes `τ_0 = 0`, cumulative `τ_t` from the
  shared timing stream. Burst transform line 665 defines noise only on frames with
  `(t mod 3000) ∈ [1000,1200)` of the burst arm (`arm_id=3`).
- Control (g) line 680 says the pipeline is driven to `READY` on the train split,
  then “burst-arm frames (3000) presented operationally in V3”. It does not identify
  which 3000 burst-arm frame indices: the first 3000 frames `t=0..2999` are train
  frames already consumed and have timestamps starting at `τ_0=0` (re-presenting them
  after the train stream is non-monotonic; restarting a fresh timing state conflicts
  with the persisted post-READY state), whereas the next held-out 3000 frames
  `t=12600..15599` are held-out data that line 658 forbids presenting operationally
  (only eval mode). The burst condition also differs by segment (e.g. `t=0..2999`
  contains burst frames `1000..1199`; `t=12600..15599` contains `t=13000..13199`),
  so `E_burst` and admissions over the burst segment are not determined.
- WP-14 line 154 claims the fixture implements the burst arm and control definitions
  exactly; WP-12 line 140 requires the noise-burst post-READY test.

**Required resolution:**

1. Define the exact 3000-frame burst-control sequence: source seed/arm stream,
   frame-index mapping (which `t`/local index drives scene/transform/burst), which
   frames are train-only (never held-out operational data), and exact timestamps
   monotonic from the trained state (or explicitly define a permitted fresh timing
   offset/state and prove the pipeline begins in V3/READY as intended).
2. State whether control (g) runs on a dedicated train-only control segment appended
   to or separate from the 12600-frame train split, and update split definitions,
   fixture acceptance, WP-14 generation, and WP-12 streaming so no held-out frame is
   used operationally. Define exactly how `E_burst` is computed and the expected
   burst/no-burst frame set.
3. Update PAPER §9.2/§9.3, WP-12/WP-14 tests/acceptance, and any traceability entry.

**Acceptance:** A reader can identify every frame (bytes, timestamps, split membership,
burst positions) used by control (g), `E_burst` is deterministic, timestamps are
monotonic from the READY state, and no held-out frame is presented operationally.

### S10 — Persistence accounting, config-change validation, recycle timing, edge rows, naming, and status truth-table gaps

**Evidence at `289e389`:**

- **Persistence/resident byte mismatch.** `ENGINEERING.md` WP-13 line 148 gives
  Markov persistence `V·(k_max·12+25) = 7,744 B`, while PAPER §6 line 482 gives
  resident `V·(8·16+24) = 9,728 B` (152 B/source). The field/encoding type for a
  tracked entry is therefore different between the two accounting derivations with
  no stated reason. WP-13 line 148 and PAPER line 487 list `stats/p 1,280 B`, which
  does not reconcile with the schema/§4.1 numbers: `p` is `D=32` f64 = 256 B, encoder
  Welford `(μ_W,σ²_W)` is `2·D` f64 = 512 B, and residual `(μ_r,σ²_r)` is 16 B
  (= 784 B total, before caches), while PAPER line 480 shows W 98,304 + p/μ/σ² 768.
  The codebook `V·(2·D·8+25)=34,368 B` does match 537 B/slot, but the Markov/stats/
  cache/total numbers and the “≈0.95 MB / ≈1.05 MB” totals need one reconciled
  per-field derivation.
- **`allow_config_change` accepts state-breaking configs.** WP-13 line 147 allows
  changing `W_max`, `norm_floor`, `ε0`, `γ`, `n_dead`, `N_warm`, `δ_h`, `λ`, `α0`,
  `η_τ`, `ρ*`, `B_cap`, `τ_min`, `τ_max`, `κ`, weights, `guard_ns`, `Δt_max`,
  `cap_mult`, and `seed` on resume, but specifies no validation of §4.1 invariants
  or live-state invariants: e.g. lowering `W_max` below the persisted `‖W‖_F`,
  adopting `norm_floor ≤ ε0`, `n_dead ∉ (0,1−γ)`, `τ_min ≥ τ_max`, `k_max ≥ V`,
  non-normalized weights, or invalid `λ/β/γ` ranges. It also does not state whether
  changes that alter post-READY frozen behavior are rejected or allowed.
- **Recycle threshold off-by-one ambiguity.** §4.8 pseudocode step 10 (lines
  389–392) performs the recycle check before `v1_admitted += 1`, while WP-06 line 90
  says recycle iff `v1_admitted ≥ N_warm` with the counter reset/incremented on
  admitted V1 frames and §7.2 line 523 says “after `N_warm` within-V1 admitted”.
  It is ambiguous whether recycling becomes eligible on the `N_warm`-th or
  `(N_warm+1)`-th admitted frame.
- **Incomplete edge row.** The no-`Active` row PAPER line 331 has no `Res↓` cell
  (other rows have both Enc↓/Res↓ columns); whether residual statistics update on
  that valid-but-ineligible frame is unstated (pseudocode returns at step 6 before
  residual computation/update at steps 7–8).
- **Misleading static-configuration name.** PAPER lines 239, 336, 623, 674,
  `ENGINEERING.md` WP-05 line 82 and R-8 line 248 use the label
  `(StaticFrozenStats)` for the configuration that requires statistics to be
  **updated on every valid frame** (constant W, repeated frames, updates enabled).
  The name says the opposite of the required behavior and invites a contradictory
  implementation/test.
- **V3 DEGRADED `abstain_reason` ambiguity.** PAPER §8.1 line 594 says
  `abstain_reason = None` iff active token and phase = V3 (`READY`), while §7.3 line
  549 says any non-`READY` status (including V3 with overlays → `DEGRADED`) makes the
  host withhold tokens (feed `ABSTAIN`). Thus in V3-DEGRADED it is unclear whether
  the emitted event carries an active `token_id` with `reason=None` (host withholding
  separately) or `token_id=V` with `NotReady`, and the equation confuses phase V3
  with status READY.

**Required resolution:**

1. Produce one per-field resident/persistence encoding table (type widths, counts,
   metadata/header/ring fill, caches, gate/RNG/timestamps) and derive every formula
   and total from it; make PAPER §6 and WP-13 line 148, test budgets, and complexity
   claims agree. If resident and persisted encodings differ (e.g. `usize` vs compact
   IDs), state both widths and show both sums.
2. Define `allow_config_change` validation exactly: validate all §4.1 domains and
   cross-field invariants plus live-state constraints (`‖W‖_F ≤ W_max`, slot/code
   ranges, any frozen-set/config relation) before adopting; reject invalid changes
   with the specified error and no mutation (or give a complete deterministic rule,
   never silent repair). State immutable vs mutable grouping and effect on resumed
   behavior/freeze.
3. Fix recycle ordering in one authoritative statement: specify whether the counter
   increment occurs before or after the recycle check and give the exact first
   admitted-frame index when recycling is allowed; align §4.4, §4.8, §7.2, WP-06
   tests, and acceptance.
4. Fill every edge-table cell including `Res↓` on no-`Active` (state explicitly
   never/condition) and verify `ResetHold`, `BelowNormFloor`, invalid, duplicate-
   timestamp, long-static, and no-`Active` rows against the rewritten S1 pseudocode.
5. Rename `(StaticFrozenStats)` consistently to an accurate label (e.g.
   `StaticDecay` / `StaticUpdatingStats`) throughout PAPER, ENGINEERING, proof
   matrix, R-8, WP-05/WP-12, and checklist, with the same exact configuration.
6. Define one unique `VisionTokenEvent` truth table for `(valid, phase, status,
   token_id, abstain_reason, gate/admission)` covering V3 READY, V3 with overlays
   (DEGRADED), V0/V1/V2, ResetHold, BelowNormFloor, no-Active, invalid, and eval-mode
   events; state whether `abstain_reason` describes the emitted event or host
   consumption and update §7.3/§8.1/WP-10/WP-16 tests.

**Acceptance:** All memory totals are derived from the stated schema and agree across
documents; no accepted config change can violate an invariant or silently mutate
frozen state; recycle frame is unambiguous; every edge-table cell and event truth-table
row has exactly one definition; the static configuration's name matches its exact
behavior.

---

## Cross-cutting checks and mandatory regression protection

1. **Every S1–S10 resolution must be propagated across both documents.** Re-grep all
   affected symbols, phase rules, caps, overlay lifetimes, ring fill counts,
   persistence fields/encodings, config validation, fixture/timing, CI/MSRV facts,
   dependency claims, proof labels, risks, milestones, traceability, and the delivery
   checklist. A rule fixed in PAPER but contradicted in WP text is still open.
2. **R1–R8 and all earlier findings must remain closed.** Fixing S1–S10 must not
   reopen B1–B7, E1–E5, Q1–Q5, F1–F8, or R1–R8. In particular, the round-4 fixes that
   currently stand (statistics phase-gating, conditional Lemma 2(iii-a), exact RNG/
   `stream_seed`/sum-of-12 Gaussian vectors, raw-frame range validation, exact fixture
   scene/transforms, label isolation, read-only intent, corrected DAG/trait ownership)
   must be preserved while repairing S1–S10.
3. **Honest proof labels after repair.** Do not promote any empirical or conditional
   claim because a new formula was written. `ΔS`/dual-ascent/seeding/static-learning
   claims remain empirical hypotheses with concrete tests. Phase termination is
   “proven” only after the reachable cap/hold rules and estimator-availability rules
   actually support its assumptions. State every prerequisite (e.g. statistic update
   configuration) explicitly.
4. **No false repo/CI/format claims.** Verify every file/line/command claim against
   the actual repo surface listed in Mandatory Reading; if a format or CI step is a
   new vision convention, label it new rather than “mirrors”, “existing”, or “repo
   convention”.
5. **No hidden dependency or unreachable guarantee.** Dependency ownership,
   `FactoredSpace` integration, valid caps, overlay clear rules, and eval read-only
   replay must all be executable from the documents alone, with matching WP
   contracts/tests and no “assumed” owner.
6. **Time/memory budget re-derivation.** Recompute resident and checkpoint bytes from
   the exact field schema/encodings after all fixes; update PAPER §6, WP-13, WP-12
   budgets, HQ-6/§9.4, milestones, and checklist so every total and asymptotic term
   agrees. Re-check that no change introduces a quadratic path.
7. **Frozen intent and boundary.** Preserve the streamed RGB → learned rep → discrete
   token → LIG → first learning → interface intent; never add hard-coded perception
   rules, teacher truth, probe-label leakage, raw factor writes, or changes to the
   13-tool catalog. Keep per-frame semantics deterministic and v0-scoped.

### Mandatory fresh regression matrices

Provide fresh evidence for every row; do not write “already closed” or rely only on
round-4 wording.

**R1–R8 (FOLLOWUP-3) — all must remain closed simultaneously:**

| ID | Regression focus after S-rework |
|---|---|
| **R1** | Statistics update/freeze matches every phase table, pseudocode step, edge row, WP-05/WP-08 contract, and pre-update ordering. Re-check ResetHold (S1) does not silently update/reset stats inconsistently. |
| **R2** | Lemma 2(iii-a) retains exact prerequisites and the static control configuration is explicit and testable; updated name (S10) and no conflation with V2/V3/frozen stats or HQ-1. |
| **R3** | SplitMix64/`stream_seed`/Gaussian/test vectors, stream domains/draw consumption, reset reseeding, residual cache init/tie, exact update ordering and pre-update snapshots remain fully specified and match the vectors. |
| **R4** | All phase-exit estimators (`D`, `U`, `ΔS`, `ρ̂`, shuffle, Wilson, MI, entropy) have exact domains/windows/availability rules; after S2/S3/S7 every threshold is computable and no undefined/partial sample comparison exists. |
| **R5** | Fixture constants/draw order/transforms/`Y_t`/splits/sample sizes/held-out evaluation are deterministic, feasible, and leak-free; after S7/S9 evaluation snapshot/timestamp rules and burst control comply with split isolation. |
| **R6** | LIG timebase/bucket/bypass score, edge rows, lifecycle/state machine, theorem scoping, starvation/caps, reset, and overlay behavior are complete; S1/S4/S10 fixes must preserve and reconcile these. |
| **R7** | Every WP contract/DAG/wave/owner/interface matches; persistence/resume schema, checksum, size accounting, and config validation are exact (S5/S10); CI/MSRV/workspace facts and dependency boundary are true (S6/S8). |
| **R8** | Cross-document consistency, proof-vs-empirical labels, traceability, risks, milestones, checklist, and final response claims match the final diff; recheck all stale numbers/labels/claims introduced by S-rework and no claim is unsupported. |

**Earlier findings — fresh closure evidence required (definitions in `HARNESS.md`,
`FOLLOWUP.md`, `FOLLOWUP-2.md`, `FOLLOWUP-3.md`):**

| Group | Required fresh rows |
|---|---|
| **B1–B7** | One row per B finding: exact current sections/equations/WPs/tests evidencing closure; note any intentional superseding wording. |
| **E1–E5** | One row per E finding: exact current engineering/DAG/persistence/CI evidence. |
| **Q1–Q5** | One row per Q finding: exact current math/terminology/proof-label evidence. |
| **F1–F8** | One row per F finding: exact current PAPER/ENGINEERING/test evidence; confirm no regression from S1–S10 fixes. |

---

## Mandatory assessment gates — repeat until all pass

Use the full **Gates A–H** definitions from `PERCEPTION/VISION/HARNESS/FOLLOWUP.md`
(and the targeted checks below). Do not claim completion from one pass. Run at least
**two complete A–H cycles from the final candidate**; for every mathematical change
re-run Gates B and C, for every interface/lifecycle change re-run D, for every
LIG/phase change re-run E, and for every WP/DAG/CI/persistence change re-run F. Fix
any failure and restart the full cycle. Perform at least **35 concrete hostile
attacks** and record resolutions.

### Gate A — Finding coverage

Build one matrix for S1–S10 with exact current section/equation/WP/test evidence, plus
fresh matrices for R1–R8 and all prior B1–B7/E1–E5/Q1–Q5/F1–F8 groups. No row may be
“partially addressed”, “already fine”, or deferred except the explicitly deferred
WP-16 host implementation contract. Confirm every new/changed default, symbol, flag,
field, or formula is in symbol tables, WP-01 validation, and persistence schema.

### Gate B — Mathematical proof audit

For every definition/update/lemma/proposition/theorem:
- Check initial states, domains, denominators, normalizations, limits, clipped/
  normalized updates, Welford/EMA formulas, frozen-stat cases, lifecycle transitions,
  and mass accounting.
- Specifically attack S1–S4/S10 math: all-valid never-eligible streams reaching valid
  caps/holds; all-`BelowNormFloor`/no-Active/ResetHold bookkeeping; cap-exit partial
  rings and undefined `mean`/`ρ̂`; rising/zero-mean distortion plateau; cap overlay
  lifetimes into V3; starvation compare-before-write order; recycle threshold index;
  `allow_config_change` invariant counterexamples.
- Construct counterexamples also for zero `W`, static scene with updated vs frozen
  stats, `ABSTAIN` source/destination, retired/unseeded mass, empty codebook, seeding
  cap, reduced vocabulary, saturation, bypass `φ_t`, post-READY updates, invalid
  timestamps/gaps, reset mid-window, and boundary `Y_t`.
- Verify every “proven” item has complete assumptions and a valid proof; downgrade
  unproved dynamic claims to empirical/hypothesis with a test. Check phase termination
  only after S1/S3 rules make every exit reachable and estimator thresholds defined.

### Gate C — Complexity/memory audit

Re-derive operations and bytes from actual equations/types/encodings (`f32`, `f64`,
IDs, counters, metadata, RNG, rings, caches, persistence fields, fixture). Recompute
codebook, stats/p, Markov source/entry, resident, checkpoint, and ring totals from
one schema; itemize any resident-vs-persisted width differences. Confirm S10 totals
and formulas match PAPER §6, WP-13, WP-12/HQ-6 budgets, and no quadratic bottleneck
was introduced. Re-run theorem 2 and budget accounting after adding any fixed fields.

### Gate D — Representation, interface, lifecycle, and identity audit

Confirm one feature map; exact `u_t`/shapes; initialization; stats freeze; token-ID
lifecycle frozen/bounded post-READY; active/dormant/retired/unseeded/reset schemas;
complete `VisionTokenEvent`/`VisionReadyEvent`/`VisionResetEvent`/
`VisionObservationSink` truth tables (including V3-DEGRADED, ResetHold, BelowNormFloor,
no-Active, invalid, and eval mode); `FactoredSpace`/`Observation` ownership and
dependency boundary (S8); no raw factor writes/frozen tool changes; exact move/tie
semantics. Verify eval mode (§8.4) produces real finite event fields, exact replay
where claimed, no trained-state mutation, and no stale timestamp rejection (S7).

### Gate E — Learning, LIG, phase, estimator, fixture audit

Confirm gate timebase/theorem/pseudocode/metric match; bypass `φ_t` and `gate_score`;
ABSTAIN/edge rows complete; seeding probability exact; phase update table exact;
valid caps, starvation flags, V0 hold, cap overlay lifetime, and reset hold all
reachable and consistent (S1/S4); distortion/U/ΔS/dual-ascent/READY timing exact and
total including partial rings (S2/S3); `Y_t` and fixture fully deterministic;
split/sample sizes feasible; held-out read-only evaluation initialization exact (S7);
burst control split/timestamp consistent (S9); statistics/CI/MI rules executable; no
leakage/fake success; static control config matches renamed Lemma 2(iii-a)
configuration (S10).

### Gate F — Engineering plan audit

Recompute DAG/waves/critical path from corrected edges; every WP has full contract and
owning tests/CI; WP-05/06/07/08/09/10/11/16 contracts and ownership consistent; WP-13
schema covers all new fields/windows/reset/config validation and exact checksum/byte
accounting (S5/S10); WP-12/WP-15 CI descriptions match actual repo or clearly state
new job additions (S6); `FactoredSpace` dependency/ownership resolved (S8);
WP-12/WP-14 burst control exact (S9); traceability bidirectional and complete;
milestones/risks/checklist current; raw-frame range validation remains; no false
“zero dependency” or “no release step anywhere” claims.

### Gate G — Hostile red-team review

Act as a fresh hostile reviewer; list and answer at least **35 concrete attacks**
across math, initialization, RNG, Welford/stats freeze, valid caps, starvation/reset
hold, lifecycle, LIG rates, abstain/NotReady/V3-DEGRADED, seeding, overlay lifetimes,
phase transitions, plateau/ΔS/U/dual-ascent/partial rings, fixture/labels/burst
timing, held-out eval snapshot/timestamps, dependency boundary, complexity/memory,
persistence/config change, DAG/CI, and frozen boundary. Resolve every attack in the
documents or label the limitation with a planned empirical test and owner. Any genuine
hole restarts affected gates.

### Gate H — Final consistency and repo compliance

- `git diff --name-only <merge-base>..HEAD` shows only `PERCEPTION/VISION/SPEC/PAPER.md`
  and `PERCEPTION/VISION/SPEC/ENGINEERING.md`; docs-only.
- No stale symbols/values/old phase claims/lifecycle contradictions across both docs.
  Grep and inspect at least: `post-READY`, `pre-READY`, `V2`, `V3`, `ResetHold`,
  `BelowNormFloor`, `NotReady`, `DEGRADED`, `CAP_V0`, `CAP_V1`, `CAP_V2`, `RHO_BAND`,
  `STARVE_ELIGIBLE`, `STARVE_VALID`, `valid cap`, `cap_mult`, `2400`, `12000`,
  `plateau`, `mean_prev`, `mean_recent`, `1000`, `2000`, `ρ̂`, `ΔS_win`, `scored`,
  `allow_config_change`, `v1_admitted`, `Recycle`, `StaticFrozenStats`, `CRC32`,
  `FNV`, `§3.2`, `whole mind`, `--release`, `upload-artifact`, `FactoredSpace`,
  `zero external`, `zero new dependencies`, `1,280`, `7,744`, `9,728`, `152`,
  `30,000`/`30000`, `burst`, `3000`, `12600`, `eval`, `snapshot`, and every numeric
  budget/total. Confirm every occurrence is correct or intentionally historical.
- References real/verified; final-form prose; proof labels accurate; no contradiction
  between current code/repo facts and claims.
- Commit only the two spec files; push to update PR #61; do not self-merge.

---

## Definition of Done (all required simultaneously for merge)

The revision is accepted and PR #61 will be merged only when all of the following are
true on the final candidate, with no exceptions or deferred items beyond the stated
WP-16 host-implementation contract:

- [ ] The completed TODO table covers and evidences every S1–S10 bullet, every
  R1–R8 row, every prior B1–B7/E1–E5/Q1–Q5/F1–F8 group, and Gates A–H.
- [ ] Every S1–S10 acceptance condition is met in `PAPER.md` and `ENGINEERING.md`;
  no stale contradictory sentence, value, formula, label, CI claim, or dependency
  claim remains.
- [ ] All prior findings remain closed; fixed intent and frozen boundary are intact.
- [ ] At least two complete fresh A–H cycles and at least 35 hostile attacks are
  recorded with resolutions; final Gates A–H pass simultaneously.
- [ ] `git diff --name-only <merge-base>..HEAD` is exactly the two spec files; worktree
  clean; commit pushed to update PR #61; no force-push/merge by the responder.
- [ ] The final response provides the delivery, full matrices, gate verdicts, and
  explicit statement in the required format below.

After merge, the spec phase is finalized and implementation starts from WP-01 in the
declared dependency-wave order; no additional design-harness loop is planned.

---

## Final response format

Report, in this order:

1. **Completed TODO table (first):** every TODO row from the mandatory contract with
   status, target file/section, exact change, and verification evidence; no unchecked
   row.
2. **Delivery:** branch/commit/PR, file paths, line counts/SHA-256, base/merge-base,
   confirmation `git diff --name-only` touches exactly the two spec files, docs-only,
   frozen 13-tool catalog untouched.
3. **S1–S10 resolution matrix:** each item → exact revised sections/equations/WPs/
   tests and how each explicit acceptance condition is met. Also include fresh
   regression matrices for R1–R8, B1–B7/E1–E5/Q1–Q5, and F1–F8.
4. **Gate verdicts:** cycles run, final Gates A–H status (all pass simultaneously on
   the final candidate), red-team attack count and resolutions, command/line evidence
   for verified repo facts, any residual risks (none blocking).
5. **Explicit statement:** fixed intent intact; every claim properly classified
   (proven/conditional/empirical/engineering hypothesis); no blocking issue remains;
   no held-out operational use or probe-label leakage; no false CI/format/dependency
   claim.

Do not declare success if any TODO row, S item, R item, prior finding, or gate fails.
This is the final completion pass: resolve everything in the existing two files in
one coherent revision so the reviewer can merge PR #61 and finalize the spec phase to
begin WP-01 implementation; do not request another follow-up.

