# Vision Perception Design — Follow-Up Revision & Verification Harness

> Paste this entire file into the coding agent that owns the vision specification work.
> This is a **revision-and-hardening** harness: resolve every review finding, re-derive
> the mathematics, strengthen the engineering decomposition, and run all assessment gates.
> It is still **docs-only** and still delivers exactly two files.

You are the **vision-perception design lead / reviser** for the Soul child AGI.

The first round delivered:

- `PERCEPTION/VISION/SPEC/PAPER.md`
- `PERCEPTION/VISION/SPEC/ENGINEERING.md`

on branch `arena/d87e132e-soul` (commit `9ac700f`, PR #61, base `main` @ `2ab2b2a`).

The independent review verdict was **CHANGES REQUESTED — not approved**. The first draft is
not ready to authorise implementation. Your job is to **close every blocking finding,
resolve every quality finding, re-derive the affected mathematics from scratch where
needed, and prove the two documents are mutually consistent and end-to-end implementable**
before resubmitting.

**Budget your effort for multiple full revision cycles.** Quick sentence-level patching is
not acceptable. If a finding exposes a deeper inconsistency, propagate the correction
through the whole paper and engineering plan, then re-run the assessment gates. Do not
stop at the first plausible fix.

The delivery remains exactly two files:

- `PERCEPTION/VISION/SPEC/PAPER.md` (revision)
- `PERCEPTION/VISION/SPEC/ENGINEERING.md` (revision)

Nothing else in the repository may be changed.

---

## 0. Fixed intent, hard constraints, and delivery rules

### Fixed intent (do not change)

Design the grounded, streamed **vision perception layer** for the Soul child's small
learning room: raw camera frames → learned visual representation → stable discrete
observation tokens → learning input gate → first vision learning → clean interface to the
existing discrete-state active-inference core (`active_inference`) and future multimodal
fusion. Learning must be real and self-supervised, not hand-coded object labels, if/else
perception rules, or teacher-supplied world truth. Nothing in this revision may weaken the
honesty contract in `Curriculum.md` §0–§2 or the roadmap in `ROADMAP.md`.

### Hard constraints

1. **Docs-only.** Do not implement code, tests, benchmarks, fixtures, workflows, or
   dependencies. Do not edit `Cargo.toml`, `Cargo.lock`, `active_inference/`, `src/`,
   `tests/`, `.github/`, or any other file.
2. **Frozen surface.** Never change the 13 JSON teacher tools in
   `src/unified/tool-catalog.json` or propose changing them. Perception must not write raw
   `A`/`B`/`C`/`D`/`E` factors.
3. **Only two files.** Modify only `PERCEPTION/VISION/SPEC/PAPER.md` and
   `PERCEPTION/VISION/SPEC/ENGINEERING.md`. Do not add a third repo file (no separate
   response matrix or assessment log file — put those in the final reply / PR comment).
4. **No fake proofs.** Every "proved" claim must have explicit assumptions and a complete
   proof. Anything not proved must be labelled an engineering hypothesis with a planned
   empirical test and acceptance criterion. Never convert an unproven claim into "proven"
   by vague wording.
5. **No quadratic bottleneck.** After all revisions, re-derive time and memory complexity
   for every component and every new work package. No hidden `O(T²)`, `O(P²)`, `O(N²)`,
   `O(G²)`, `O(D²)`, `O(V²)` term; check actual algebraic operations, loops, sorting,
   matrix dimensions, statistics, lifecycle scans, checkpointing, and fixtures.
6. **Decide, do not ask.** Make every technical choice and justify it in the documents.
   Flag only a genuine blocker.
7. **Final-form academic prose.** `PAPER.md` is the source-of-truth formal specification:
   no diary, no "I tried / it failed", no filler jargon, no invented benchmark results.
   Label planned tests as planned and proved results as proved.
8. **Git rules.** Preferred: fetch `origin/arena/d87e132e-soul`, revise on that branch, and
   push new commit(s) to update PR #61. Do not force-push, do not self-merge, do not open
   a duplicate PR. Only the two spec files may appear in the branch diff against `main`.
   If git access is unavailable, write the two files and report their paths.

### Mandatory reading before editing

- `PERCEPTION/VISION/HARNESS/HARNESS.md` — the original design harness and review bar.
- The current `PAPER.md` and `ENGINEERING.md` at the PR #61 head (`9ac700f` or newer).
- `ROADMAP.md` and `Curriculum.md` — learning-room scope, real-learning honesty contract,
  first perceptions, host bridge boundaries.
- `SPECS/UNIFIED_DESIGN.md` and `SPECS/INTERCONNECTION.md` — runtime facts and boundaries.
- `active_inference/src/engine.rs` and `active_inference/src/model/` — actual
  `Observation`/`Action`/state types, `SparseGenerativeModel`, `GenerativeModelBuilder`,
  `FactoredSpace` APIs. Check every fact you state about the engine against the code.
- `src/unified/tool-catalog.json` and `src/unified/tools.rs` — frozen 13-tool surface.
- `.github/workflows/` and root `Cargo.toml` — actual workspace/CI conventions before
  proposing crate placement and CI wiring.

Line references in this harness refer to the reviewed commit `9ac700f`; re-locate the
sections after your edits.

---

## 1. Blocking `PAPER.md` findings — all must be fully resolved

Each finding below is **blocking**. "Addressed" means the document has been rewritten so
that a hostile reviewer cannot reproduce the defect, and the corresponding engineering
acceptance criteria/tests are updated to match.

### B1 — Encoder update derivation and Lemma 2 are invalid as stated (blocking)

**Where reviewed:** `PAPER.md` §4.3 (approx. lines 151–169), Lemma 2; `ENGINEERING.md`
WP-05 acceptance (`verified Lemma 2`).

**Review findings to resolve:**

- Running/EMA Welford standardization does **not** guarantee `Var(h_{t,d}) = 1`; it is not
  batch z-scoring. For a static or near-constant valid scene, `z_raw` can be close to the
  running mean, giving `\hat h_t ≈ 0` and hence `h_t = 0`. The claim that zero
  representation collapse is excluded is false as stated.
- The stated update `W_{t+1} = (1 - ηλ)W_t - η e_pred u_tᵀ` is **not** the gradient of the
  stated loss: `h_t` depends on `W` through standardization and L2 normalization, and the
  temporal target depends on the previous frame. The Jacobians are missing; stop-gradient
  is applied only to the target, not clearly to the previous-frame path.
- There is no boundedness/consistency/convergence argument for `W`, predictor `p`, or the
  EMA-VQ beyond the false `Lemma 2`.

**Required resolution:**

1. Either derive the exact update for the stated objective (all Jacobians / stop-gradient
   / straight-through conventions explicit), or replace the objective/update with a
   clearly stated algorithm whose update is exactly derived and state what is optimized or
   approximated. If an auxiliary loss, detached normalization, norm clipping, or
   straight-through estimator is used, write the exact forward and update equations and
   state which paths are differentiated.
2. Fix the normalization analysis honestly. Define exact behavior for zero-variance,
   near-zero-norm, constant, and static inputs (deterministic bounded fallback/abstain or
   conditional guarantee with stated assumptions). Do not claim `Var = 1` from running
   statistics unless proved for an appropriate quantity.
3. Provide boundedness/stability guarantees (or explicit empirical hypotheses with
   monitors and tests) for `W`, `p`, and EMA-VQ under stated learning-rate, decay, clip,
   and initialization assumptions. Any convergence statement needs a proof; otherwise
   label it empirical with a metric and acceptance test.
4. Correct or remove `Lemma 2`. If a weaker true statement survives (e.g. bounded output
   norm, conditional nondegeneracy under explicit assumptions), state and prove it.
5. Update `ENGINEERING.md` WP-05 (and WP-06 if EMA-VQ math changes) acceptance criteria,
   tests, and traceability to match the corrected math.

**Acceptance check:**

- Every displayed equation matches the stated objective and derivative/update convention.
- Symbolic/numeric gradient-check test is specified as planned verification if gradients
  are claimed.
- Static/constant/near-zero-variance/repeated-frame edge cases are specified and tested.
- No false variance, collapse-resistance, or convergence claims remain.

### B2 — Sparse Markov predictor normalization, domain, and edge definiteness (blocking)

**Where reviewed:** `PAPER.md` §4.5–§4.6, Lemma 3 (approx. lines 195–214);
`ENGINEERING.md` WP-07/WP-08.

**Review findings to resolve:**

- Top-`k` truncation plus eviction: the displayed formula does **not** sum to 1 once
  entries are evicted; "folding mass into the un-tracked residual" is asserted but not
  represented in the probability formula. The residual mass is undefined.
- `λ ∈ (0, 1]` is stated, but `N_i^max = 1/(1 - λ)` requires `λ < 1`; `λ = 1` breaks the
  bound.
- `t = 0`, abstain/invalid tokens, and frame gaps have no defined surprisal, yet every
  emitted record requires finite `surprisal` and `gate_score`.

**Required resolution:**

1. Define an explicit tracked table plus an explicit un-tracked/residual mass (or
   equivalent exact sparse representation) and write the probability formula over **all**
   `V` destinations so `Σ_j P̂(j | i) = 1` at all times. Give the exact update equations
   for decay, increment, eviction, and residual mass, and prove normalization by
   induction after every operation order.
2. Fix the domain: use `λ ∈ (0, 1)` for the geometric bound; either exclude `λ = 1` or
   give a separate correct bound. State the decay/update order and all initial values.
3. Define a complete edge-case table for: `t = 0`/warm-up, unseen context, zero-count
   source, `ABSTAIN` token, invalid/corrupt frame, frame gap/reset, and any event emitted
   before a transition exists. State exact finite values or defined sentinel semantics for
   `surprisal` and all gate inputs, and ensure the `VisionTokenEvent` contract holds for
   every emitted event.
4. Align surprisal bounds (`s_max`, strict positivity, finite) with the corrected formula,
   and define how token lifecycle/retirement (B4) affects contexts and counts.
5. Update WP-07/WP-08 proofs, tests, and estimates.

**Acceptance check:**

- Normalization proof is algebraic and valid after eviction and decay.
- The λ domain and all bounds are correct for every allowed configuration.
- The edge-case table covers every emitted event state.

### B3 — Contradictory/unimplementable input representation (blocking)

**Where reviewed:** `PAPER.md` §4.1 vs §4.3, §3.1–§3.2; `ENGINEERING.md` WP-04/WP-05.

**Review findings to resolve:**

- §4.1 describes a "global pooled descriptor concatenated with 4 quadrant descriptors
  (5 regions)", while §4.3 defines `u_t ∈ R^M`, `M = 6G = 384`, `W ∈ R^{D×M}` with `G = 64`
  patches. These are different feature maps.
- Architecture prose says local gain control / strided patch flattening while the math is
  global per-channel standardization of patch summaries.
- Normalization order and tensor shapes are not locked.

**Required resolution:**

1. Choose **one** exact canonical representation: frame format, color space/pixel scale,
   DCN step, patch grid/layout (overlap, stride, boundary handling), descriptor
   composition (mean/variance/other), exact definition of `u_t`, `D`, `M`, `W` shape,
   flattening order, and memory layout.
2. Make every equation, architecture description, diagram, complexity bound, and
   engineering work package match that one representation. Either implement local gain
   control with its own mathematics or describe global standardization accurately.
3. Add a single symbol/dimension table that resolves all shapes and per-frame tensors.
   Re-derive complexity after sizing changes.

**Acceptance check:**

- Searching both documents finds no conflicting region/patch counts, dimensions, or
  normalization claims.
- The feature pipeline is order-exact and implementable without guessing.

### B4 — Token identity is not stable across vocabulary lifecycle (blocking)

**Where reviewed:** `PAPER.md` §4.4 dead-code recycling, §8.1–§8.2; `ENGINEERING.md`
WP-06, WP-10, HQ-1.

**Review findings to resolve:**

- Dead-code recycling re-initializes an existing code ID. Active inference `A` rows and
  memory traces previously associated with that observation index now mean something
  different. `HQ-1` only measures frame-to-frame stability, not semantic stability across
  recycling.

**Required resolution:**

1. Define a complete token-ID lifecycle protocol: public observation IDs, internal code
   slots, generation/versioning, retirement, never-silently-reuse rule, and what happens
   when capacity is exhausted. If recycling is permitted, define an explicit downstream
   reset/invalidation handshake (host-level; no raw factor writes by perception) and how
   active inference observation cardinality remains fixed and meaningful.
2. Define how `ABSTAIN` and invalid frames map to observation indices, and how retired IDs
   are treated by memory/episodes/checkpoints.
3. Specify the stability guarantee that replaces silent reuse (e.g. `0` old IDs change
   meaning during normal operation; reset events are explicit and counted) and add an HQ
   test/protocol that measures semantic identity across recycling, eviction, resume, and
   vocabulary saturation.
4. Update WP-06/WP-10/WP-11/WP-12 and the `FactoredSpace` interface description
   accordingly.

**Acceptance check:**

- Lifecycle state machine/table is complete and unambiguous.
- No path can silently change the meaning of an existing observation index consumed by
  active inference.
- A measurable identity test (not frame jitter) exists in the verification plan.

### B5 — Learning Input Gate is incomplete and one guarantee is unproven (blocking)

**Where reviewed:** `PAPER.md` §5 (approx. lines 218–248), Theorem 1; `ENGINEERING.md`
WP-09 acceptance.

**Review findings to resolve:**

- Persistence factor `c_t` is defined but never used in `φ_t` or the admission condition,
  while the text/picture promise a persistence filter.
- Defaults/config missing for `B_cap`, `β_c`, `λ`, `γ`, `β_w`, `η_W`, `η_p`, `Δmax`,
  `s_max` construction, and related constants.
- WP-09 says "dual-ascent threshold converges toward `ρ*`" with no proof, convergence
  metric, or tolerance; the discontinuous feedback
  `τ_{t+1} = clip(τ_t + η(g_t - ρ*), ...)` needs a real theorem or an explicit empirical
  label.
- Exact token-bucket refill/consume order and interaction with abstain/invalid frames are
  unspecified.

**Required resolution:**

1. Use `c_t` in the gate score/decision with exact equations (or remove it and retract
   the persistence-filter claim and update C8 architecture/description). Define whether
   temporal consistency means prior token match, a 2-frame transition, validity, or all
   of them.
2. Provide a complete defaults/configuration table with ranges, units, and role for every
   symbol used in the gate, encoder, quantizer, Markov predictor, and phase controller.
   Explain how each is chosen or calibrated.
3. Write exact gate pseudocode/operation order: bucket refill → score → admission test →
   bucket consume → threshold update (or your chosen consistent order). Specify behavior
   for valid, invalid, `ABSTAIN`, suppressed, and gap events. Ensure Theorem 1's proof
   hypotheses and invariant match the exact algorithm (initial bucket, fractional tokens,
   clipping, every update step).
4. Either prove convergence/tracking of the projected dual-ascent threshold under stated
   boundedness/step-size assumptions, or mark it explicitly as an empirical adaptive
   mechanism with a concrete convergence/tracking metric, tolerance band, observation
   window, and planned test. Remove unproved "converges" from WP-09 acceptance.
5. Define gate state/calibration across V0–V3 (when the gate is active, when τ/ρ* are
   calibrated, what is frozen during warm-up).
6. Update WP-08/WP-09 and all downstream references.

**Acceptance check:**

- Every defined symbol is used or removed; defaults table is complete.
- Theorem 1 matches the exact pseudocode and holds for all allowed parameters.
- Threshold adaptation is honestly labelled proven or empirical with a measurable test.

### B6 — "Human-quality vision" is overclaimed (blocking)

**Where reviewed:** `PAPER.md` §2 and §3.2, abstract/intro; `ENGINEERING.md` scope/HQ
gates.

**Review findings to resolve:**

- The selected design is a 32-dim linear projection of per-patch color mean/variance +
  64-code online k-means + first-order Markov predictor. That is a legitimate **v0
  low-level visual tokenizer**, but it is not human-quality vision: no local receptive
  fields, spatial hierarchy, motion/temporal invariance, object-centric representation,
  or view/translation stability. Mutually validating HQ-1..HQ-6 on that representation
  does not establish human-quality perception.
- Rejecting ViT (quadratic attention) is valid, but rejecting all CNN/neural encoders
  because of ViT's `O(N²)` attention is not a valid reason to reject linear-time local
  architectures.

**Required resolution — choose and execute one honest path:**

- **Option A (recommended if keeping the current linear encoder scope):** explicitly
  rescope the document to **Vision v0 foundation** — a bounded, streamed low-level
  visual-token learning layer / first perception building block. Keep human-quality
  vision as the long-term intent, define the capability precisely, list explicit
  non-claims (objects, view invariance, motion reasoning, etc.), keep HQ-1..HQ-6 as v0
  floor gates, and define a concrete evidence-driven upgrade path with stable interfaces.
- **Option B (stronger architecture):** design a stronger linear-time architecture
  (e.g. local/hierarchical predictive coding, streaming local convolutions, object-slot
  / temporal invariance mechanism) with full math, first-learning sequence, gap-free
  proofs, complexity analysis, and empirical criteria. Do not claim it is human-quality
  unless the measurable properties actually support it.

In either path:

1. Rewrite title/abstract/intent wording so no unqualified "human-quality" claim remains
   unless operationally earned. Separate immediate v0 acceptance from aspirational
   long-term targets.
2. Revisit the design-alternatives table so candidates are rejected on honest grounds
   (complexity, sample efficiency, streaming constraints, resource budget), not a
   strawman conflation of ViT with all local architectures.
3. Make HQ properties non-circular: include external/held-out predictive gain vs controls,
   nuisance invariance, behaviourally relevant sensitivity, sample efficiency, and bounded
   latency/memory. State what evidence would falsify the design and trigger upgrade.

**Acceptance check:**

- Capability claims match the actual mechanism; no overclaim remains in abstract, intro,
  HQ section, or engineering gates.
- Upgrade trigger/criteria are concrete and measurable.

### B7 — First-learning curriculum V0–V3 is underspecified/inconsistent (blocking)

**Where reviewed:** `PAPER.md` §7 (and §8.1 `NotReady`); `ENGINEERING.md` WP-11, M1–M5.

**Review findings to resolve:**

- V0 says "codebook seeding from diverse buffered frames", but `B_ring = 16` and `V = 64`;
  there is no defined method to seed 64 distinct vectors from a 16-frame buffer.
- It is unclear whether LIG is active during V0/V1 (threshold calibration is in V2), what
  updates in each phase, whether phases are fixed-frame or exit-criterion driven, and
  what happens if an exit criterion fails.
- No explicit "vision ready" signal/handshake to the child runtime before active
  inference consumes `o_t`.

**Required resolution:**

1. Define a complete, implementable phase table for V0–V3 with columns: phase/goal,
   active updates, frozen components, stream assumptions, entry condition, exit
   criterion (window sizes, thresholds, statistical rule), LIG state, failure/retry path,
   outputs/artifacts.
2. Resolve seeding within bounded memory/time: define exactly how codes are initialized
   (e.g. bounded reservoir/stream seeding, growing codebook, k-means++ over a bounded
   sketch) and prove/report the memory/complexity bound. Reconcile `B_ring`, `V`, and
   any phase durations.
3. Specify phase durations as caps plus exit criteria, not unexplained arbitrary frame
   counts. If an exit criterion is not met after the cap, define whether the system stays
   in phase, retries with changed schedule, emits a failure status, or transitions with
   degraded status. No unbounded hang.
4. Define the **vision-ready handshake/status**: exact status fields, readiness criteria,
   what the child runtime does while `NotReady` (e.g. tokens withheld or `ABSTAIN`),
   transition signal, reset/crash recovery. Keep active-inference compatibility.
5. Align phases with `ENGINEERING.md` WP-11 and milestones M1–M5, and with the LIG
   calibration timing from B5.

**Acceptance check:**

- Phase state machine is complete, bounded, deterministic per seed, and testable.
- No contradiction between buffer size, vocabulary size, seeding, and phase budgets.
- Ready handshake is explicit for the host/runtime implementer.

---

## 2. Blocking `ENGINEERING.md` findings — all must be fully resolved

### E1 — Dependency/wave/critical-path errors (blocking)

**Where reviewed:** `ENGINEERING.md` §2 table, §3 DAG/waves/critical path.

**Review findings to resolve:**

- WP-08 depends on WP-05 and WP-07 in the table, yet Wave 2 lists WP-05 and WP-08 in
  parallel.
- WP-11 depends on WP-10 in the table, yet Wave 4 lists WP-10 and WP-11 in parallel.
- With those dependencies the serial chain is at least 8 work packages; the wave plan and
  parallelism/critical-path claims must be corrected (or scopes recombined to genuinely
  shorten depth, with justification).

**Required resolution:**

1. Redraw the dependency DAG from the actual table. Assign every WP to a wave strictly
   after all its dependencies. If a wave is claimed parallel, every member must be
   pairwise independent.
2. Recompute and state the critical path and its length accurately. You may recombine
   small WPs or split scopes to improve parallelism, but the resulting DAG, waves, table,
   and critical path must all agree. Exit gate per wave required.
3. Place all new WPs from E2/E4 into the DAG and wave plan with correct dependencies.

**Acceptance check:**

- A topological check of every dependency edge passes.
- No two WPs with a dependency share a parallel wave.
- Critical path length matches the longest dependency chain.

### E2 — Missing work packages (blocking)

The plan promises capabilities that no work package owns. Add fully specified work
packages (new IDs; update table, DAG, waves, milestones, traceability, delivery
checklist) for at least:

- **E2a — Vision state persistence / checkpoint–resume.** Exact state schema that must
  persist (encoder `W`, standardization stats, predictor `p`, codebook + token lifecycle
  generations, Markov counts/residuals, LIG state/bucket/threshold, phase/readiness,
  RNG state, ring buffer policy, config/dimensions); versioning and checksum/codec choice
  following existing repo conventions (see `SPECS/UNIFIED_DESIGN.md` §3.2 and existing
  memory/checkpoint codec style); deterministic save/restore; bit-identical replay;
  behavior on corrupt/mismatched-version input; tests for mid-phase, mid-LIG,
  saturated/recycled codebook, and fresh-run equality. Resolve R-3 here instead of
  deferring vaguely.
- **E2b — Seeded room-stream fixture and ground-truth/evaluation generator.** A
  deterministic seeded room stream and controlled test streams matching the HQ/control
  requirements: frame/timebase format, scene/object/motion/nuisance parameterization,
  held-out split protocol, probe-only labels `Y_t` (must not leak to the algorithm),
  static/shuffled/nuisance/noise-burst controls, fixed RNG seeds, bounded generation
  cost for CI, and expected evidence artifacts/hashes. Clarify ownership split between
  fixture generator and the evaluation/verification harness so no requirement is orphaned.
- **E2c — Workspace and CI wiring.** Choose and document crate location/package name and
  workspace membership (inspect root `Cargo.toml` and existing workflows; note the root
  workspace currently has `Perception/Text` while `active_inference` and `memory` are
  excluded/separate — fit the plan to actual repo conventions, do not assume). Add exact
  CI job(s) and commands for fmt, clippy, tests, determinism/seed checks,
  complexity/memory budget checks, frozen-tool hash invariance, and evidence artifact
  upload/reporting. No local-build assumption; no new dependencies without justification.
- **E2d — Explicit host integration boundary.** State whether ingesting the vision stream
  into `UnifiedAgent`/host runtime is inside this implementation delivery or deferred to
  a later host integration increment. If inside, specify the exact host API/seam (how
  `o_t` enters the agent loop, no raw factor writes, no 13-tool changes). If deferred,
  specify the interface contract, what the host must provide, and create/trace the future
  integration work package. Eliminate the ambiguity of the current WP-10
  "FactoredSpace bridge" alone.

For each new WP, follow the full contract template in E4.

**Acceptance check:**

- Every capability promised in `PAPER.md` or the delivery checklist has an owning WP.
- Persistence, fixtures, CI, and host boundary are all covered with tests and acceptance
  criteria.

### E3 — Crate path/layout inconsistency (blocking)

**Where reviewed:** `ENGINEERING.md` §1 says proposed crate `PERCEPTION/VISION`, while
modules are listed as `vision/src/types.rs`, etc.

**Required resolution:**

1. Choose one unambiguous crate root and layout (e.g. crate at `PERCEPTION/VISION/` with
   `src/...`, or at `PERCEPTION/VISION/vision/` with `src/...` — pick one and justify
   briefly). State package name, edition/rust-version, workspace membership, and a
   complete module/file tree.
2. Use that path consistently in the WP table, module columns, CI wiring, tests,
   fixtures, persistence paths, and milestones. Ensure `SPEC/` and `HARNESS/` docs are
   not confused with crate sources.

**Acceptance check:**

- No conflicting path appears anywhere. An implementer can create the crate exactly as
  written.

### E4 — Per-WP contracts are too summary-level (blocking)

**Where reviewed:** `ENGINEERING.md` §2 "Acceptance Criteria per Work Package (Summary)".

**Review findings to resolve:**

- The harness required per-WP inputs/outputs/interfaces/evidence; current file gives only
  one-line acceptance bullets, insufficient for an implementation agent to work without
  guessing.

**Required resolution:**

Give **every** WP (existing and new) a full contract containing at least:

- ID, name, objective/purpose, in-scope and out-of-scope;
- inputs, outputs, public types/enums/config/error variants, units/ranges/invariants,
  and interfaces with adjacent WPs (enough type-level detail to implement without
  guessing);
- exact math formulas/algorithms to implement and proof obligations / property tests to
  check;
- proposed file/module location;
- dependencies;
- complexity (time/memory) and resource/latency budgets;
- test plan across classes: unit, property/invariant, numerical/edge, integration,
  statistical/held-out/control, determinism/seed, checkpoint/resume (where applicable);
- mapping to CI gates and evidence artifacts;
- acceptance criteria and definition of done.

Also provide a bidirectional traceability matrix: every `PAPER.md` requirement, equation,
proof obligation, HQ property, phase requirement, and interface contract maps to at least
one WP/test/CI gate; every WP points back to exact `PAPER.md` sections. No orphan
requirements or orphan WPs.

**Acceptance check:**

- An implementer could pick any wave and start without unresolved interface questions.
- Traceability is bidirectional and complete.
- All acceptance bullets reference exact testable criteria.

### E5 — Naming clash, risks, and milestone consistency (blocking)

**Where reviewed:** Pipeline components are named `C1–C9`, colliding with the repo's
existing metacognition components `C1–C9` (`src/meta_cognition`,
`SPECS/UNIFIED_DESIGN.md`). Milestones/risks also need updating.

**Required resolution:**

1. Rename all vision pipeline components to an unambiguous scheme (e.g. `VP-1..VP-9` or
   similar) throughout `PAPER.md` and `ENGINEERING.md`, including diagrams, tables, WP
   names, risks, milestones, and traceability. Search both documents for stale `C1–C9`
   vision references and remove them.
2. Update milestones M1–M5 for all new WPs (persistence, fixtures, CI, host boundary),
   revised phases, evidence artifacts, and wave exit gates; each milestone must have a
   clear CI/verification gate.
3. Update risks R-1–R-3 and add any newly identified risks (e.g. token lifecycle reset,
   LIG threshold tracking, persistence compatibility, fixture realism); each with a
   concrete resolution path/trigger. R-3 must no longer be deferred vaguely.
4. Update the delivery definition yes/no checklist to enumerate all WPs, revised
   proofs/gates, persistence, determinism, frozen-tool byte-invariance, and zero raw
   writes.

**Acceptance check:**

- No vision component uses the reserved metacognition names.
- Milestones, risks, waves, WPs, and delivery checklist are mutually consistent.

---

## 3. Quality findings — resolve all

### Q1 — HQ-6 performance budget is underspecified

**Finding:** "p99 ≤ 5 ms, peak RSS ≤ 8 MB" lacks target CPU/hardware, measurement method,
warm-up definition, and incremental-vs-process memory definition (a Rust process baseline
can exceed 8 MB RSS).

**Required resolution:** Define the measurement environment (reference hardware/CI runner
class or clearly state hardware-independent operation-count budget plus reference
machine), warm-up procedure, sample size, latency metric (which stages included, p99
method), and memory metric (incremental heap/data footprint vs whole-process RSS, and how
measured). Remove or qualify claims you cannot guarantee; state how CI reports/enforces
them. Do not invent benchmark numbers.

### Q2 — HQ-1/HQ-2 lack operational definitions

**Finding:** Exact meaning of "mild jitter", brightness/contrast transform parameterization,
and noise `σ = 0.03` pixel scale is missing.

**Required resolution:** Specify reproducible transforms and thresholds: pixel/color scale,
affine brightness/contrast parameter ranges, jitter mechanics/sampling, noise standard
deviation units and distribution, occlusion/motion parameters, frame rate/variable timing,
and exact metrics (e.g. flip-rate definition, MI estimator, sample size, confidence
interval/decision rule). Ensure test fixtures (E2b) implement these exact definitions.

### Q3 — Ring buffer content is ambiguous

**Finding:** C2 is described as storing "normalized frames", but DCN is C3 after it.

**Required resolution:** State exactly what the ring buffer stores (raw frames vs
normalized frames vs summary descriptors), timestamps/metadata, element type/bytes,
capacity bound, and whether/when DCN is computed. Make the memory formula match the
actual stored representation and operation order.

### Q4 — Abstract/overclaim wording

**Finding:** Abstract says "complete mathematical formulation" while the draft had gaps.

**Required resolution:** Rewrite abstract/title/intro/headers so they accurately reflect
the final revised scope and content. Remove filler and hype. Keep final-form formal
prose; update only after all mathematical gaps are genuinely closed.

### Q5 — Proof labelling and references

**Finding:** "proven" labels attached to unproven/heuristic claims; ensure all claims are
classified and referencing is accurate.

**Required resolution:** Maintain an explicit proof-vs-empirical matrix (or equivalent)
updated for every lemma/proposition/theorem and every engineering gate. "Proven"
reserved for complete proofs with assumptions; unproven/threshold adaptation/empirical
claims clearly labelled hypothesis or planned test with metric/acceptance. Verify every
reference is real and correctly cited; no fabricated citations or "it is known that"
without derivation/citation.

---

## 4. Cross-cutting end-to-end requirements (minimum is not enough)

The listed findings are the **minimum** to fix, not the whole job. While revising, audit
the whole design end-to-end for hidden inconsistencies and cover these additional
requirements:

1. **Formal completeness.** Every symbol used in an equation, algorithm, config, or
   interface is defined with domain/units. Every default has a value and rationale.
   Provide algorithm boxes/pseudocode where operation order matters (gate, seeding,
   lifecycle, phase transitions, checkpoint/resume, Markov update/eviction).
2. **Interface precision.** `VisionFrame`, `VisionConfig`, `VisionTokenEvent`,
   `AbstainReason`, phase/readiness status, token lifecycle events, error types, and the
   `FactoredSpace`/active-inference adapter contract must be concrete enough to implement
   and test. State observation cardinality, sentinel handling, reset semantics, and
   compatibility with future modalities (no design of those modalities).
3. **Statistical rigor for empirical gates.** For HQ tests and controls, give split
   protocol (how held-out is separated temporally/by scene/seed), sample sizes, metric
   definitions, confidence intervals/decision rules, number of seeds, and what counts as
   pass/fail. Avoid self-validating thresholds; include controls from `Curriculum.md` §0.
4. **Determinism and recovery.** Define bit-exact determinism per seed for all outputs and
   state, including fresh run vs checkpoint/resume, phase mid-run, recycled/saturated
   codebook, gate state, RNG, and corruption/error handling.
5. **Adversarial/failure model.** Enumerate degenerate/adversarial inputs: NaN/Inf,
   constant/blank frames, repeated frames, extreme gain/contrast, noise bursts, clock
   jumps/non-monotonic timestamps, missing/late frames, vocabulary saturation, duplicate
   patches, zero-norm features, overflow, config mixing, corrupt checkpoint, etc. State
   exact bounded behavior for each.
6. **End-to-end traceability.** Verify every `PAPER.md` section/equation/property is
   implemented by a WP, verified by a test/CI gate, and appears in a milestone and the
   delivery checklist. Nothing should live only in prose.
7. **No fake-success shortcuts.** Keep the real-learning contract: self-supervised
   objectives, probe-only labels not leaked, held-out evaluation, control arms,
   threshold calibration honest, no teacher world truth, no rule-based object labels.

---

## 5. Mandatory multi-pass assessment protocol (do not skip)

You must assess your own revision repeatedly, as a hostile reviewer would. **Do not
submit after the first draft of the fixes.** Run the eight gates below. If any gate fails,
fix the documents and re-run the affected gates; if the fix changes mathematics,
algorithms, interfaces, lifecycle, or work-package structure, re-run **all** gates so no
regression slips in. Finish only when **all gates A–H pass simultaneously** on the final
candidate, after at least **two complete A–H cycles** from the final design state.

Record each gate verdict and the final finding-response matrix in your final reply (and
PR description/comment if using git). Do **not** create a repo file for the log.

### Gate A — Finding coverage and traceability

- Build a matrix for every finding ID `B1–B7`, `E1–E5` (including E2a–E2d), `Q1–Q5`:
  finding → exact revised section/equation/WP → verification evidence.
- No row may be "partially addressed", "already fine", or "future work" unless the
  harness explicitly permits deferral (only the host integration boundary may be
  explicitly declared out-of-delivery if the contract and future WP are defined).
- Confirm fixed intent, scope, frozen tool boundary, and two-file delivery rule intact.

**Pass:** every finding closed with concrete document evidence.

### Gate B — Mathematical proof audit

- For every definition, lemma, proposition, theorem: restate assumptions/domains, check
  proof line by line, check normalization/duality/limits/identities, check for circular
  reasoning or omitted Jacobians/edge cases.
- Try to construct counterexamples for every claim using: static/constant frame,
  zero-variance patch, all-black/white, repeated frames, extreme brightness, `λ = 1`,
  `λ → 0`, eviction, `t = 0`, `ABSTAIN`, invalid frame, gap reset, empty context,
  saturated codebook, dead-code recycling, token retirement, resume mid-state.
- Ensure every assertion is labelled proved vs empirical hypothesis; no false "variance",
  "collapse-free", "converges", or "complete" claims.
- Verify gradient/update equations match stated objectives and stop-gradient convention.

**Pass:** zero false or unlabeled claims; math agrees across both documents.

### Gate C — Complexity and memory audit

- Re-derive operation counts and space from the actual revised equations/pseudocode,
  including new seeding, lifecycle, persistence, fixtures, evaluation, and CI helpers.
- Verify dimensions/matrix shapes; check hidden quadratic operations (all-pairs,
  covariance/Gram, full sorts, repeated scans of growing histories, vocabulary quadratic
  scans if scaling, etc.); show `O(1)`/`O(log)`/linear per frame or justified bounds.
- Check hard numeric budgets are internally consistent with representation choices and
  memory formulas; update total bounds after changes.

**Pass:** no quadratic bottleneck; all complexity claims proved from operations; budgets
match memory calculations.

### Gate D — Representation, interface, and token lifecycle audit

- Confirm one canonical feature representation and shape table; all references align.
- Confirm token-ID lifecycle prevents silent semantic reuse; `ABSTAIN`/invalid/reset
  semantics defined; observation cardinality and `FactoredSpace` mapping exact; future
  fusion interface concrete.
- Confirm no raw factor writes and no frozen 13-tool changes; facts about
  `active_inference` verified against code.
- Check checkpoint schema covers all state needed for exact restore.

**Pass:** interface and lifecycle contracts complete, consistent, implementable.

### Gate E — Learning, gate, and curriculum audit

- Confirm `φ_t` uses every defined variable (or explain removal); defaults/config table
  complete; bucket/update ordering exact; Theorem 1 proof matches pseudocode.
- Dual-ascent convergence either proven with assumptions or clearly empirical with
  metric/tolerance/test; no unproven acceptance claim.
- V0–V3 table complete: updates/frozen state, seeding within bounded `B_ring`, entry/exit
  criteria with caps and failure handling, LIG state, ready handshake to host.
- Verify HQ properties, split protocol, statistical decisions, controls, and
  anti-fake-success rules are explicit and non-circular.

**Pass:** first-learning sequence and gate are formally defined, bounded, honest, and
measurable.

### Gate F — Engineering plan audit

- Reconstruct the dependency graph from the WP table; check a topological order exists;
  verify every wave contains only WPs whose dependencies are in earlier waves; recompute
  critical path and wave count.
- Confirm all new WPs (persistence, fixtures/eval labels, workspace/CI, host boundary) are
  present, contracted, placed in DAG/waves/milestones, and traced to paper requirements.
- Confirm every WP has the full E4 contract; traceability is bidirectional and complete;
  crate path/layout consistent everywhere; CI commands match repo conventions and do not
  assume local builds; risks updated; delivery checklist updated.
- Simulate implementation: pick each wave and verify an implementer has exact inputs,
  interfaces, math, tests, and definition of done.

**Pass:** no dependency error, missing WP, dangling requirement, or ambiguous contract.

### Gate G — Adversarial red-team review

Act as a hostile external reviewer with no sympathy for the draft. Write down and answer
at least **25 concrete attack questions/counterexamples** spanning:

- math edge cases and counterexamples (static scene, zero variance, eviction,
  `λ=1`, `t=0`, `ABSTAIN`, reset);
- normalization/representation contradictions and shape mismatches;
- token recycling/identity, reset, active-inference `A` row semantics, `FactoredSpace`;
- LIG gaming, noise bursts, threshold oscillation/non-convergence, bucket invariants;
- phase transitions, seeding impossibility, ready handshake, crash/resume;
- determinism, seed handling, checkpoint corruption/versioning;
- held-out leakage, probe-only labels, control design, statistical power;
- complexity hidden in loops/sorts/checkpoint/fixtures;
- engineering DAG/waves/critical path, missing WP, CI feasibility, dependency creep;
- frozen 13-tool invariance and no raw factor writes;
- claim labels / overclaim wording / citation correctness.

For every attack, either point to the exact revised text/proof that defeats it or add it
as an explicit limitation/assumption with a planned empirical test. Fix any genuine hole
found and re-run affected gates.

**Pass:** all attacks answered; no unhandled blocking issue.

### Gate H — Final consistency and repository compliance audit

- Diff check: relative to `main`, the branch changes only the two SPEC files (plus the
  existing PR files if this is the same branch); no other repo file touched. No code,
  tests, workflows, dependencies, tools changed.
- Cross-document grep: no stale old components (`C1–C9` vision name), no old contradictory
  dims/regions, no old formula (`(1−ηλ)W_t`), no unqualified "converges toward ρ*", no
  "complete mathematical formulation" if not true, no stale waves/dependencies, no
  stale WP references/milestones/risks, no leftover "8 MB" ambiguity, no mismatched
  defaults/thresholds/symbols/phase names.
- Both documents use identical symbol/default/dimension tables and traceability IDs.
- References are real and properly cited; format clean; final-form tone; delivery
  checklist accurately reflects final state.
- Commit only the two files; push to update PR #61 without merging; or report paths if
  git unavailable.

**Pass:** two-file compliance, zero stale/conflicting claims, ready for re-review.

---

## 6. Final response format

Your final reply (and PR description/comment if applicable) must include:

1. **Delivery:** paths of the two revised files, branch/commit/PR status, confirmation
   only those two spec files changed and no code/frozen tools/workflows/deps changed.
2. **Finding response matrix:** each finding ID `B1–B7`, `E1–E5` (incl. `E2a–E2d`),
   `Q1–Q5` → concise description of the fix + exact section/WP reference.
3. **Assessment gate results:** verdict for Gates A–H, cycles run, confirmation all pass
   on the final candidate. Mention the adversarial red-team count and any residual risks.
4. **Explicit statement:** fixed intent preserved, frozen 13-tool surface untouched,
   no raw factor writes, docs-only, two-file delivery; no blocking issue remains.

Do not declare success while any gate fails or any finding is only partially addressed.
Keep working until the final two documents pass every gate above.

---

## 7. Reviewer acceptance bar (the standard you are re-submitting against)

The next review approves the design only if all of the following are YES:

- [ ] Delivery is exactly the two spec files (revised), no other repo changes.
- [ ] Every blocking finding B1–B7 resolved with corrected derivations/proofs/algorithms/
      scope/phase protocol; no false claims.
- [ ] Every engineering finding E1–E5 resolved: valid DAG/waves/critical path, complete
      new WPs (persistence, fixture/eval generator, workspace/CI, host boundary), single
      crate layout, full per-WP contracts, renamed components, updated risks/milestones/
      delivery checklist.
- [ ] Every quality finding Q1–Q5 resolved.
- [ ] All claims are classified accurately as proven vs empirical/planned; all references
      real.
- [ ] Complexity re-audited; no quadratic bottleneck anywhere; memory/latency budgets
      defined and consistent.
- [ ] Token lifecycle prevents silent ID meaning changes; active-inference interface and
      ready handshake concrete; no raw factor writes; frozen 13 JSON tools unchanged.
- [ ] LIG complete, defaults defined, exact operation order, theorem matches algorithm,
      threshold adaptation honestly proven or labelled empirical with test.
- [ ] First-learning V0–V3 complete, bounded, seeded validly, failure paths defined.
- [ ] Engineering plan is implementable wave-by-wave with exact interfaces, tests, CI
      gates, evidence artifacts, and traceability.
- [ ] All eight self-assessment gates A–H passed on the final documents, with at least
      two complete cycles and a resolved adversarial red-team pass.
- [ ] Formal academic final-form writing; no diary, filler, hype, or overclaim.
