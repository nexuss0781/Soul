# Vision Perception Design — Round-3 Follow-Up Revision Harness

> Paste this entire file into the coding agent that owns PR #61.
> This is the **second follow-up / third design pass**: it closes the remaining defects
> found in independent review of commit `2bed739`. It is still **docs-only**, still
> exactly two delivered files.

You are the **vision-perception design lead / reviser** for the Soul child AGI.

## Current baseline and review verdict

- Repository: `nexuss0781/Soul`.
- PR: **#61** — `docs(vision): perception design paper and engineering decomposition`.
- Branch: `arena/d87e132e-soul`.
- Current PR head: **`2bed739`** (`docs(vision): revision closing review findings B1-B7, E1-E5, Q1-Q5`), on top of round-1 `9ac700f`.
- Delivered files (only these two):
  - `PERCEPTION/VISION/SPEC/PAPER.md` (511 lines at `2bed739`)
  - `PERCEPTION/VISION/SPEC/ENGINEERING.md` (292 lines at `2bed739`)
- Earlier harnesses on `main`: `PERCEPTION/VISION/HARNESS/HARNESS.md` and `PERCEPTION/VISION/HARNESS/FOLLOWUP.md`.

The independent re-review of `2bed739` returned **CHANGES REQUESTED — not approved for
implementation**. The revision fixed many earlier issues (honest v0 scope, raw-space
encoder objective, Markov residual normalization and degree invariant, canonical feature
map, LIG theorem scoping, new work packages, naming cleanup, two-file compliance), but
the claim that all eight assessment gates passed is **not accepted**. Treat Gates B, D,
E, and F as failed until the findings below are fully closed.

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
   `PERCEPTION/VISION/HARNESS/`, `SPEC/` (other files), `ROADMAP.md`, `Curriculum.md`,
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

- The current both files at `2bed739` (and current branch head if newer).
- `PERCEPTION/VISION/HARNESS/HARNESS.md` and `FOLLOWUP.md` — original review bar and
  round-1 findings.
- `ROADMAP.md`, `Curriculum.md` (especially §0–§2).
- `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md`.
- `active_inference/src/model/types.rs`, `factored.rs`, and `engine.rs` — verify stated
  API facts.
- `src/unified/tool-catalog.json`, `src/unified/tools.rs`, `.github/workflows/ci.yml`,
  root `Cargo.toml`, `active_inference/Cargo.toml`.

Line numbers below refer to commit `2bed739`; relocate after edits.

---

## Blocking findings to close (F1–F8)

Every F item is blocking. “Resolved” means the document contains a precise, consistent,
implementable rule or proof, and the matching engineering WP/tests/CI gates are updated.
Patching a sentence while leaving the contradiction elsewhere is not a resolution.

### F1 — Post-`READY` token semantics still drift; lifecycle is incomplete (B4 still open)

**Evidence at `2bed739`:**

- `PAPER.md` §4.4 (lines 229–233) updates the selected prototype `c_k` by EMA whenever
  the LIG admits a frame, with no post-`READY` freeze.
- §7.2 V3 (line 406) says V3 continues `slow EMA (0.05·η_0) under LIG`.
- Yet §5.2 (lines 355–363) claims the POID↔slot mapping is frozen at `READY` and
  “no POID ever changes meaning”, while `HQ-7` (§9.5, lines 489–491) tests only resume
  equality, recycle-disabled/saturation, not semantic stability during normal V3 updates.
- Codebook prototypes, encoder `W`, and assignment boundaries still move after `READY`,
  so token meaning / nearest-neighbor partition changes with no bound or test.
- `active` / `dormant` / `retired` codes are referenced but never operationally defined;
  `g_k` generations are defined but unused; `VISION_RESET` has no concrete event/API
  schema; `nearest active code` contradicts §4.4 `argmin` over all `k`.

**Required resolution:**

1. Choose and document a coherent policy:
   - **Option A (preferred simple):** freeze everything that determines token identity at
     `READY` (prototypes `c_k`, encoder `W`, quantizer mapping; state exactly which
     components may still update if any), OR
   - **Option B:** allow specified continued updates with a proven/derived bound on
     semantic drift and a measurable test; if you cannot prove it, label empirical with
     explicit acceptance bounds.
2. Define the code state machine: `active`, `dormant`, `retired`, transitions/triggers,
   whether assignment searches all codes or active codes only, saturation behavior,
   unused-POID handling, generation/version semantics, and the exact `VISION_RESET`
   event/handshake (fields, trigger, host actions, counted/logged).
3. Make phase tables (§4.4, §5, §7.2, WP-06, WP-11, WP-13) agree on which parameters
   update in V3 and after `READY`.
4. Upgrade `HQ-7` to test semantic identity over a normal post-`READY` trajectory (not
   only resume/recycle/saturation): measurable drift metric, threshold, and controls.
5. Persistence schema must include every lifecycle field (active/dormant flags,
   generations, reset version, mapping).

**Acceptance:** No claim of unchanged token meaning is contradicted by learning rules;
an implementer can determine exactly what changes after `READY`; HQ-7 would fail if
semantic identity were violated.

### F2 — Encoder initialization, Welford update equations, ordering, and recycling are incomplete

**Evidence at `2bed739`:**

- `PAPER.md` §4.3 specifies `z_raw = W u`, standardization, `h`, and updates, but never
  gives **`W_0` initialization**. If `W_0 = 0`, `z_raw = 0` and all frames fall below
  `norm_floor`, so V0 seeding never obtains a valid frame. If random, distribution, scale,
  RNG/seed use, and norm check `||W_0||_F ≤ W_max` must be stated.
- **`p_0`** initialization is absent, although the clip invariant assumes initialization
  is inside `[-1,1]`.
- No exact **Welford/EMA update equations** for `μ_W, σ²_W` or residual `μ_r, σ²_r`:
  decay factor `β_w`, order of decay vs observation, variance formula/denominator, and
  initialization are not written down. The text only says “updated with `z_raw_t`” and
  “via Welford”.
- Step 6 says “update `p`, then `W`”, while `ŷ` uses `p_t ⊙ h_{t−1}`; specify whether
  `W` uses pre-update or post-update `p`.
- §4.4 dead-code recycling (line 235): “after warm-up” is undefined; “highest-residual
  admitted frame” has no bounded storage/tracking rule or tie-break; and resetting
  `n_k = 1−γ` without resetting `m_k` breaks the EMA invariant (`c_k = m_k/n_k`) and can
  invalidate Proposition 1 / subsequent updates. Codebook `m_k, n_k` initialization
  after seeding is not specified.
- Per-patch variance and DCN variance definitions must pin population vs sample
  denominator and exact order of operations.
- `PAPER.md` §4.3 equivalence note (line 202): the standardized-space objective gradient
  is `(e^raw / s²) u^T`, not `e^raw u^T`; call it a preconditioned/rescaled gradient or
  remove the “same update” claim.
- `ENGINEERING.md` WP-05 test plan (line 81) compares `−η_W e^raw u^T` to numerical
  gradient of `L^W_t`, but `L^W_t` includes `λ_w/2 ||W||²`; test data gradient and
  weight-decay term separately (or the full gradient/update).

**Required resolution:**

1. Add complete initialization defaults/equations to §4.1 and §4.3: `W_0`, `p_0`,
   codebook `c/m/n`, Welford and residual stats, RNG seed/streams, and validation of
   `||W_0||_F ≤ W_max`.
2. Write exact update equations/pseudocode for all EMA-Welford statistics and pin update
   ordering (statistics pre/post update; `p` vs `W`; VQ assignment vs codebook update;
   gate admission timing).
3. Fix dead-code recycling fully: warm-up definition, bounded highest-residual cache
   and tie-break, reset `c_k, m_k, n_k` consistently, interaction with selected code
   assignment/Proposal 1, and post-`READY` policy per F1.
4. Correct the equivalence note and WP-05 gradient-check test wording.
5. Keep all proofs valid after these changes (re-check Proposition 1 and Corollary).

**Acceptance:** A reader can implement VP-4/VP-5 deterministically from the paper alone;
no initialization/order/denominator is guessed; static/gradient/property tests match the
stated equations.

### F3 — LIG rate definitions, `ABSTAIN` semantics, and consistency rule are inconsistent

**Evidence at `2bed739`:**

- §4.1 line 147 defines `ρ*` **per valid frame**. §4.8 pseudocode refills the bucket on
  **every frame** (`b_prime ← min(B_cap, b_t + ρ*)`, lines 313 and 330), Theorem 1 (line
  332) sums over all `T` frames, and the acceptance metric `ρ̂` (line 339) is over
  **valid non-abstaining** frames. `τ` updates only on structurally valid frames. These
  are different timebases/denominators; the target rate, theorem, and empirical band do
  not agree.
- §4.7 edge table (line 287) says `ABSTAIN` as **source or destination** is “tracked like
  any token”, but §4.8 admission excludes `z_t = ABSTAIN` and Markov updates happen only
  when `g_t = 1`. A destination `ABSTAIN` transition can never be updated. Also the
  `BelowNormFloor` row (line 292) mandates `s_floor`, while the `ABSTAIN` row says “per
  formula”; `invalid` rows set `s_floor`; define exact surprisal and Markov behavior for
  every abstention reason.
- §4.1 line 156 declares the consistency rule `consistent_t ≡ (z_t = z_{t−1}) ∨
  (s_t ≤ 0.5·s_max)` “no tunable parameter”, but `0.5` is a fixed coefficient absent
  from the defaults table; `z_{t−1}` is undefined at `t=0`/after reset/post-gap.
- §4.8 line 330 notes `BelowNormFloor` frames update `τ` with `g_t=0`; on a long static
  image that silently ratchets `τ` toward `τ_max` (possibly starving recovery). State
  explicitly whether that is intended; if not, exclude representation abstentions from
  `τ` updates and align the theorem/metric.

**Required resolution:**

1. Choose one exact admission-rate timebase: define units of `ρ*` (per stream frame vs
   per valid frame vs per valid non-abstaining frame), choose which frames refill the
   bucket and which frames update `τ`, align the pseudocode, symbol table, Theorem 1
   proof, dual-ascent metric, WP-09 acceptance, and control expectations. Re-prove
   Theorem 1 under the chosen rule with any bypass/active regime boundaries.
2. Define `ABSTAIN` / invalid / gap / `BelowNormFloor` / `NotReady` / `ResetHold`
   semantics completely:
   - Is `ABSTAIN` part of Markov state? When can transitions into/out of `V` be learned?
     If destination `ABSTAIN` cannot be admitted, remove contradictory “tracked like any
     token” text and specify probability/surprisal for it.
   - Exact `s_t`, residual `r_t`/`u_res`, `I_t`, `c_t`, `φ_t`, `g_t`, bucket/τ updates
     for each row of the edge table.
   - Cached `h_t` behavior for below-floor/abstaining frames (needed for next residual).
3. Define `z_{t−1}`/consistent behavior for first frame and post-reset, add the `0.5`
   coefficient to config/defaults table (with rationale/domain), and ensure `φ_t ∈ [0,1]`
   proof remains valid.
4. Update the edge-case table and WP-02/WP-07/WP-08/WP-09 tests.

**Acceptance:** One rate definition everywhere; every emitted event type has a complete,
finite, consistent rule; pseudocode and theorems agree; no hidden exception.

### F4 — Seeding probability and phase-update table still not implementable

**Evidence at `2bed739`:**

- §7.1 line 395: streaming k-means++ spawns with “probability proportional to its squared
  distance to the nearest existing code” but gives no normalization/cap. For unit-norm
  `h`, squared distance lies in `[0,4]`; a raw value can exceed 1 and the expected
  spawning rate/guarantee reaching `V` codes in the 300/600-frame cap is undefined.
  Also spawning needs `h_t`, which depends on missing `W_0`/Welford init from F2.
- §7.2 phase table: V2 active updates list “Markov + LIG τ (encoder LR annealed to
  `0.05·η_0`)”, without specifying whether predictor `p`, codebook `c/m/n`, or recycling
  update; V3 says “slow EMA (`0.05·η_0`) under LIG” — mixing EMA/learning-rate units and
  not naming the parameters. `V0` active updates “Code spawning only” vs F2 initial state;
  V1 has dead-code recycle; V2 says codebook structure frozen/recycle off but ambiguous
  about actual codebook EMA.
- V0 force-stop `DEGRADED` path: whether V1 starts with fewer than `V` codes, what nearest
  active code means, and whether host withholds all tokens indefinitely is unclear.
- `VisionStatus` mapping to phases V0/V1/V2/V3, `DEGRADED` recovery, and the
  `abstain_reason = NotReady` while status `DEGRADED` are not fully specified.

**Required resolution:**

1. Specify the exact spawning probability formula (normalization, cap, parameter(s) in
   defaults table, edge cases d=0, d large), proof/expected behavior for reaching `V`
   codes, and failure behavior if cap is hit (how many codes exist, does V1 proceed,
   what DEGRADED means).
2. Provide an exact per-phase parameter table: each of `W`, `p`, Welford stats, `c/m/n`,
   recycle, Markov, `τ`, bucket, `c_t`, gate mode; exact update equations and rate
   schedules; what is frozen; entry/exit windows/criteria; failure/retry transitions.
   No ambiguous “slow EMA (0.05·η_0)”.
3. Define status/phase mapping, `DEGRADED` behavior and recovery, `VisionReadyEvent`
   fields, and reset handling; align `VisionStatus`/`AbstainReason` with every phase.
4. Update WP-11/WP-13/WP-14 and milestones/tests.

**Acceptance:** Seeding algorithm is fully specified and deterministic per seed; phase
state machine is executable without hidden choices; failure paths bounded.

### F5 — `Y_t` and the room fixture are still undefined (E2b incomplete)

**Evidence at `2bed739`:**

- `PAPER.md` §9.2–§9.3 and `ENGINEERING.md` WP-14 refer to a “seeded room stream” and
  probe-only labels `Y_t`, but never define:
  - the room/scene/object generator (what exists, positions/motion/appearance/dynamics);
  - what `Y_t` is (label space/semantics, cardinality, distribution/class balance,
    how it relates to behavior/scene);
  - how `Y_t` is produced independently and kept out of the algorithm (beyond a planned
    static assertion);
  - how control arms (static/shuffled/nuisance/noise-burst) are generated from fixtures;
  - exact held-out split consistency across HQ-1..HQ-7.
- HQ-3 requires `I(Z_t;Y_t)` and shuffled comparison; without a defined `Y_t` the metric,
  entropy target, majority rule, and upgrade trigger (R-1) are not evaluable.
- `HQ-2`/§9.2 says “pass iff the CI lies within the band” without stating whether the 95%
  upper bound must be ≤ threshold; `HQ-4`/`HQ-5` decision windows vs phase windows
  (`N_cal=5000` vs 12600 training/5400 held-out frames) should be reconciled.

**Required resolution:**

1. Write a concrete fixture/evaluation specification in `PAPER.md` §9 and WP-14:
   deterministic scene generation, objects/attributes/motion, rendering, noise/nuisance
   parameterization, temporal timing, exact `Y_t` definition/classes/generation,
   train/held-out split protocol (temporal and/or scene-level), five seeds, control-arm
   construction, and label isolation/leakage guarantee test.
2. Define sample sizes, estimators, CI/decision rules for HQ-1..HQ-7 (including HQ-2
   upper-bound criterion, HQ-3 MI/shrinkage/seed rule, HQ-4/HQ-5 windows vs fixture
   splits), and ensure no self-validating/leaky labels.
3. Ensure `Y_t` appears in no algorithm input path and WP-12 implements the static
   assertion.

**Acceptance:** HQ-3 and every control can be implemented and independently judged from
the written spec; no undefined label/scene.

### F6 — Memory/complexity table inconsistencies and symbol clash

**Evidence at `2bed739`:**

- `PAPER.md` §4.1 line 163 says storage is **f64** except ring frames (f32); WP-04 output
  is f64. Yet `PAPER.md` §6 line 373 and `ENGINEERING.md` WP-04 line 71 count DCN memory
  as `O(P·C·4)` / ≈48 KB — it is 8 bytes per value, ≈96 KB for `P·C = 12,288` values.
- `PAPER.md` §6 line 380 says persistence is `O(V·D + D·M + V·k_max)` per save and
  ≈0.15 MB transient, omitting ring contents; WP-13 line 146 includes `B_ring·P` and
  says ≈0.95 MB. Reconcile formula and numeric budget with full state schema (including
  new F1–F2 fields).
- Symbol clash in §4.1: frame width `H=W=64` uses `W`, encoder weight is `W ∈ R^{D×M}`,
  and calibration window is `W_win`. Rename frame width (e.g. `W_px`) wherever `P=H·W`
  is defined; check all cross references.
- Re-audit total resident footprint vs HQ-6 budget (`≈1.0 MB`/4 MB) after correcting
  DCN and new state; ensure operation count examples and regime assumptions remain
  accurate.

**Required resolution:** Fix every byte formula, memory table row, total, and
complexity statement in both documents; define units (bytes/f64/f32) consistently.
Update Theorem 2 proof and WP-04/WP-13/WP-15 tests/budgets. Rename `W` width symbol.

**Acceptance:** No numerical contradiction between PAPER §4/§6/§9.4 and ENGINEERING
WP-03/WP-04/WP-13/WP-15; footprint still within budgets or budget revised honestly.

### F7 — Engineering DAG, contracts, and traceability still inconsistent

**Evidence at `2bed739`:**

- `ENGINEERING.md` WP-11 contracts say “composes WP-02..WP-10” (line 127), but WP-11
  dependency line is only `WP-11 → WP-10` (line 188) and its contract `Deps: WP-10`
  (line 129). WP-02 (ingest) and WP-03 (ring) are not transitive dependencies of WP-10,
  and the edge list is claimed “exhaustive direct edges”. Fix direct deps (or restructure
  the orchestrator boundary), and recheck waves/critical path after any edge additions.
- `WP-15` line 30 proposes adding `vision-perception` as a `soul-model` dependency even
  though WP-16 explicitly defers host integration; justify why it is needed now or remove
  from the implementation plan (avoid unused dependency).
- `ENGINEERING.md` §1 line 15 says rust-version `1.89` “matching `active_inference`” —
  `active_inference/Cargo.toml` is `rust-version = "1.85"` (root `Cargo.toml` is 1.89);
  correct the factual basis/version choice.
- `WP-15` CI job should be checked against actual `.github/workflows/ci.yml` conventions;
  define whether job goes in `ci.yml` or another workflow and ensure exact commands
  (including package/manifest path if workspace membership differs).
- Update WP-13 state schema/complexity for new lifecycle/initialization state; ensure
  every new rule from F1–F8 has an owning WP, test, CI gate, and traceability entry.

**Required resolution:** Make dependency edges match every WP’s actual imports/composition;
update wave table and critical path; complete every WP contract affected by F1–F8; ensure
bidirectional traceability matrix has no missing requirements; fix wording/facts above.

**Acceptance:** Dependency graph passes topological check with no missing direct edges;
every `PAPER.md` requirement maps to a WP/test/CI gate; no orphan WP/requirement.

### F8 — Proof-label and definition precision

**Evidence at `2bed739`:**

- `Lemma 2(iii)` (lines 209–211) is labelled **Proven** and says a static scene decays
  geometrically to `BelowNormFloor`/`ABSTAIN`. The proof assumes `μ_W → z_raw` at fixed
  rate `β_w`, which assumes `z_raw` is constant; under V1 admitted updates, `W` changes
  every frame, so `z_raw` is not constant. Restrict the lemma/proof to a stated
  assumption (e.g. frozen `W`) or provide a rigorous argument; otherwise label the
  dynamic behavior empirical/hypothesis.
- `I_t = 1/(N_{z_{t−1}}+1)` in §4.6 uses `N_i` without defining it (Markov state uses
  `W_i`, `ρ_i`; define admitted-count or probability-mass semantics explicitly).
- Any new/revised proof must state all assumptions and remain valid after F1–F8; update
  the proof-vs-empirical matrix in §9.1 and the ENGINEERING acceptance list. Do not
  label a conditional statement “proven” without its condition.
- Check all defaults added for F1–F8 are in the symbol/default table with domains and
  validation invariants in WP-01.

**Acceptance:** Proof audit finds no unstated assumptions in “proven” items; every symbol
used is defined; empirical/hypothesis items have metric + acceptance test.

---

## Cross-cutting checks

1. All new symbols/defaults/equations/phases/lifecycle fields appear in both documents
   and in WP-01/WP-11/WP-13 contracts; no stale values remain.
2. Update `ENGINEERING.md` risks R-1..R-8 (and add any new risk from F1–F8), milestones
   M1–M5, traceability matrix, and delivery checklist to reflect every change.
3. Keep all previous findings B1–B7, E1–E5, Q1–Q5 closed; do not regress them.
4. Re-verify frozen 13-tool list matches `TOOL_NAMES`; no raw factor writes; docs-only
   two-file branch diff.
5. If a requirement genuinely cannot be proved, label it empirical/hypothesis with a
   concrete test; do not weaken the fixed intent or fake a proof.

---

## Mandatory assessment gates — repeat until all pass

Use the full **Gates A–H** from `PERCEPTION/VISION/HARNESS/FOLLOWUP.md`, plus the
following targeted checks. **Do not claim completion from one pass.** Run at least
**two complete A–H cycles from the final candidate**, and for every mathematical change
re-run Gates B and C; for every interface/lifecycle change re-run D; for every LIG/phase
change re-run E; for every WP/DAG change re-run F. Fix any failure and restart the full
cycle.

### Gate A — Finding coverage

Build a matrix for every F1–F8 with exact section/equation/WP/test evidence. No row may
be “partially addressed”, “already fine”, or deferred (except host integration already
explicitly deferred with contract in WP-16). Confirm all previous findings remain closed.

### Gate B — Mathematical proof audit

For every definition/update/lemma/proposition/theorem:
- Check initial states, domains, denominators, normalizations, limits, clipped/normalized
  updates, Welford/EMA formulas.
- Construct counterexamples: zero `W`, static scene under learning, zero-variance patch,
  `ABSTAIN` as source/destination, `λ=1`, eviction/tracked degree, empty codebook, seed
  cap, saturation, post-`READY` updates, invalid timestamps, gap reset.
- Verify every “proven” item has assumptions and valid proof; downgrade unproved dynamic
  claims to empirical/hypothesis with tests.

### Gate C — Complexity/memory audit

Re-derive operations and bytes from actual equations/types (f32 vs f64), including new
state fields, persistence, seeding, lifecycle, fixtures, and CI. Confirm no quadratic
bottleneck and budgets consistent after F6/F2/F1.

### Gate D — Representation, interface, lifecycle audit

Confirm one feature map; noding symbol clash; exact `u_t`/shapes; initialization;
token-ID lifecycle frozen or bounded post-`READY`; active/dormant/retired/reset schemas;
`VisionTokenEvent`/`VisionReadyEvent`/`VisionObservationSink`; `FactoredSpace` cardinality;
no factor writes/frozen tools.

### Gate E — Learning, LIG, phase, fixture audit

Confirm gate timebase/theorem/pseudocode/metric match; ABSTAIN edge cases complete;
seeding probability exact; phase update table exact; ready handshake; `Y_t` and fixture
defined; held-out/statistical rules executable; no leakage/fake success.

### Gate F — Engineering plan audit

Recompute DAG/waves/critical path from corrected edges; every WP has full contract and
owning tests/CI; WP-11 deps fixed; WP-13 schema covers new fields; WP-15 facts/workspace
consistent; traceability bidirectional and complete; milestones/risks/checklist current.

### Gate G — Hostile red-team review

Act as a fresh hostile reviewer; list and answer at least **30 concrete attacks** across
math, initialization, Welford, lifecycle, LIG rates, abstain, seeding, phase transitions,
fixture/labels, complexity, DAG/CI, and frozen boundary. Resolve every attack in the
documents or label limitation with planned empirical test. Any genuine hole restarts
affected gates.

### Gate H — Final consistency and repo compliance

- `git diff --name-only <merge-base>..HEAD` shows only `PAPER.md` and `ENGINEERING.md`.
- No stale symbols/values/old phase claims/lifecycle contradictions across both docs;
  grep for `W=64`, `0.15 MB`, `4 bytes`/`P·C·4` DCN, `0.05·η_0`, `slow EMA`, old
  `WP-11 → WP-10`, etc., and confirm each is corrected.
- References real/verified; final-form prose; proof labels accurate.
- Commit only two files; push to update PR #61; do not merge.

---

## Final response format

Report:

1. **Delivery:** branch/commit/PR, file paths, confirmation diff touches exactly two spec
   files, docs-only, frozen 13-tool catalog untouched.
2. **F1–F8 resolution matrix:** each item → exact revised sections/equations/WPs/tests.
3. **Gate verdicts:** Cycles run, final A–H status (all pass simultaneously on final
   candidate), red-team count, any residual risks (none blocking).
4. **Explicit statement:** fixed intent intact; every claim properly classified; no
   blocking issue remains.

Do not declare success if any F item or gate fails. Keep revising until the final two
documents are internally consistent, mathematically honest, and implementable end to end.
