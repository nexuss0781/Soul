# Integration Prompt — interconnect everything present into the UnifiedAgent

Copy this whole file as the prompt for the integration agent.

---

You are the **integration agent** for the `Soul` repository. Your job is to
**interconnect everything that already exists** into one unified agent, exactly
as designed in `SPECS/UNIFIED_DESIGN.md`, plus the complete architecture map
in §3 below.

**You are NOT the metacognition architect.** Metacognition is already fully
designed (design §5 reward procedure, §7 operation envelope, §8 permission
table and tool names). Do not invent, redesign, or "improve" any part of it.
Implement it as written. If a detail is genuinely ambiguous, choose the
narrowest option consistent with §7/§8, flag it in the PR body as a decision
you made, and continue — do not stop to re-architect.

Base: latest `main` (≥ `5d738b7`). Read, in this order:

1. `SPECS/UNIFIED_DESIGN.md` — the design you are executing (all of it).
2. `REPORT/EMOTION_INVENTORY.md`, `REPORT/ACTIVE_INFERENCE_INVENTORY.md`,
   `REPORT/memory-inventory.md` — what exists today, component by component.
3. This prompt's §3 map — the complete component list you must interconnect.

Already fixed on this base — do NOT redo: single root Emotion crate, atomic
coupling restore + health getters + clamp counter, `restore_snapshot`
dimension guard, facade snapshot/coupling parity, deferred pending tracking,
manifest verify-before-sync, `LTR1` torn-tail repair, persisted `step_ns`,
deduplicated `power_retention`.

**No half integration.** Done means every item in the §6 definition-of-done
checklist is implemented, tested, formatted, linted, and green in CI — or
explicitly reported as a blocker with the exact file/symbol that blocks it.
A component left unwired without a blocker note is a failed integration.

Commit on your given arena branch, push, open ONE PR (base `main`, title
`feat(unified): interconnect Emotion, Active Inference, and Memory into
UnifiedAgent`). **Do not merge your own PR.** If there is no Rust toolchain
in your sandbox, say so in the PR body and let CI verify — tests are still
required, not optional.

---

## 1. Hard constraints

- **Ownership (design §1 R1–R3):** `UnifiedAgent` owns the
  `SparseGenerativeModel`, `LessonMemory`, `TextPerception` (when enabled),
  authoritative `LearningEvidence`, and `UnifiedConfig`. It must **never
  store** an `Engine` or `Learner` as a field (they borrow `&mut model`).
  Engines are created per run; learners per passive call with
  evidence export/import bridging (§4.2 of the design).
- **No forking the verified crates.** No logic changes in `Emotion/**`,
  `memory/**`, `active_inference/src/{engine,learn,facade,perceive,predict,
  candidates,efe,select,affect,emotion_coupling}.rs`. The ONLY permitted
  `active_inference` edits: the additive `passive_text_model` preset in
  `src/model/presets.rs` (+ its unit tests) and a re-export in `src/lib.rs`
  if needed. If you believe a forbidden edit is unavoidable, stop and report
  it as a blocker with evidence — do not edit first and explain later.
- **Metacognition is implemented, not designed** (§2 below).
- **No new crates, no external dependencies** (design rule since text
  perception: hand-written codecs only).
- Existing public behaviour of `SoulModel`, Lesson L, and all current tests
  must stay green. Additive APIs only in pillars; behaviour changes only
  where the design explicitly specifies them (EP02 writer, EMST v2 writer,
  derived-semantics fold).

You MAY edit: new unified module under `src/unified/**` (or a single
`src/unified.rs` — your choice, state it), `src/lib.rs` (wiring/exports and
the `SoulCheckpoint` v2 composition), `src/memory/**` (EP02/JRN1/manifest
fields/derived-semantics fold per design §3), `active_inference/src/model/
presets.rs` (additive preset only), `active_inference/src/lib.rs`
(re-export only, if needed), and new tests under `tests/`.

## 2. Metacognition — implement exactly as designed, do not architect it

Use design §5, §7, §8 verbatim:

- **Envelope (§7):** `OpEnvelope { op_id, actor, operation, at_ns, cause,
  episode_key, detail }`, monotonic `op_id`, emitted for every agent
  operation on behalf of an actor; mutating operations journaled (§3).
- **Reward procedure (§5.2):** metacognition applies habit reinforcement at
  trial boundaries (engine flushed → dropped → habit delta applied to the
  owned model → engine recreated → snapshot restored). Deltas +0.25 / 0 /
  −0.25, clamped [−4, +4], from `UnifiedConfig`. Journaled
  `OpMarker/Reinforcement` with `actor=Metacognition`, `caused_by=episode`.
  Teacher never writes habits, `C`, or precision directly.
- **Permissions (§8 table):** teacher-allowed tools vs metacognition-only
  tools (`reinforce`, `forget`, `replay`) enforced in code — a teacher call
  to a metacognition-only tool returns a structured permission error AND is
  journaled as an attempt.
- **Probes (§5.3)** and halt conditions (corruption on open, clamp-saturation
  burst, non-finite telemetry): implement as specified. Halt = structured
  error returned to the caller, never panic, never silent corruption.

Anything in metacognition not covered above does not get invented. Period.

## 3. The complete map — interconnect ALL of this

Nothing is excluded for being "not everyday". Parts used on demand (short-term,
working, long-term kinds) must be reachable through the unified agent's memory
routing whenever a lesson/teacher needs them. Parts inside a box (engine
internals, emotion math, sparse storage) must be reached through their box's
public door. Shelf parts (legacy agent, preset worlds, priming, conditioning,
loader) must remain reachable as designed — wired or explicitly door'd, never
deleted, never silently dropped.

**Outside:** Teacher (later the 135M model; your tools are §8 of the design) ·
Environment/text stream · framing (one scalar = one signal) · TextPerception
symbol discovery (`SYM1`).

**Metacognition:** per §2 above. Every arrow below that mutates memory or
learning passes through it.

**UnifiedAgent** (owns model, evidence, config, memory, counters/RNGs;
succeeds `SoulModel` as lesson host without breaking it).

**Active Inference (all 10):** GenerativeModel A–E + AIWM codec · Perception
filter · Prediction/roll-outs · EFE scoring · Candidate beam search ·
Selection · Learner + Dirichlet evidence · Engine loop + EngineStep telemetry
+ EngineSnapshot · Facade `Aimee` (step/act, snapshot/restore, coupling_mut,
learn/flush) · one-call wrappers and `OnlineFilter` as direct doors · work
accounting inside `EngineStep` · sparse storage, factored-space counter, math
helpers, model validation inside the box · legacy `EmotionAgent` and preset
worlds on the shelf (reachable, untouched).

**Emotion (all):** Discrete Affect (`γ̄`, `γ̂`, valence, charge) · Coupling
bridge (top-down valence forcing, bottom-up `γ̂` read-back) · CouplingConfig ·
continuous Engine (settings, time-step math, state readings, resting point,
tolerances, matrix helpers, input records inside the box) · health diagnostics
via `continuous_engine()` · square-root engine, sensor adapters, calibration
kit, facade traits as available doors/shelf · `EMST` persistence.

**Memory (all kinds):** sensory ring · short-term (hold/rehearse) · working
(focus/bind/block/coordinate/executive) · long-term episodic · long-term
semantic facts · long-term procedural skills · priming · conditioning ·
lesson episodes (main notebook) · raw-trace mirror · symbol store · affect
snapshot (`EMST`) · evidence container (`ALPH1`) · manifest ·
`MemorySystems` façade as the door to the layer kinds · multi-model loader
for separate minds. Teacher storage routes through metacognition permissions:
facts → semantic, skills → procedural, events → episodic/lesson, temporary →
short-term, current task → working.

**Saved forms:** AIWM · ALPH1 · EMST v2 · ESNP snapshot · LEP episodes ·
JRN1 journal · LTR1 traces · SYM1 symbols · MANIFEST · layer files
(`.smem/.stmem/.wmem/.ltm`) when those layers persist.

## 4. What to build (design sections are normative)

1. **Config + skeleton (§2, §1):** `UnifiedConfig` with the §2 table pinned
   by test; `UnifiedAgent` owning model/memory/evidence/config with
   engine-per-run construction. No behaviour change to existing `SoulModel`.
2. **Passive text mode (§4):** `passive_text_model` preset (uniform leakage,
   `N_U=1`, uniform C/D); `observe_passive` evidence bridge (learner rebuilt
   + evidence restored/exported per call, belief held by the agent); affect
   loop NOT advanced (assert by coupling-snapshot equality); stage-2
   episodes with `FLAG_PASSIVE`; alphabet capacity = hard error, never resize.
3. **Checkpoint v2 (§6):** `EMST` v2 (38 f64 payload, v1 readable,
   `exact=false` legacy path), `ESNP` v1 codec (belief/prev_action/
   log_evidence/steps/engine_rng/env_rng/eta — continuous+precisions NOT
   duplicated, they live in EMST), `SoulCheckpoint` v2 composition, restore
   order §6.3, config-equality refusal (§2) with journaled override.
   Zero fabricated fields on the v2 path.
4. **Provenance memory (§3):** `EP02` writer (v1 readable, legacy defaults
   actor=System/op=ObserveStep), `JRN1` journal (Review/Tombstone/
   RecallExternal/OpMarker; reviews rebuilt on open; tombstoned episodes
   excluded from reads but auditable), manifest `epoch` + `next_trial`
   (trial numbering never repeats across restarts), derived semantics as a
   deterministic fold over episodes (§3.5 — retire the volatile string
   container from the lesson path).
5. **Reward channel (§5):** independent `teacher_signal` (may diverge from
   `success`), metacognition habit reinforcement at trial boundaries (§5.2
   procedure exactly), divergence probes with the §5.3 gate.
6. **Metacognition + tools (§7, §8):** envelopes on every operation,
   permission table enforced, frozen tool names
   (`perceive_text`, `observe_passive`, `run_lesson`, `signal_teacher`,
   `request_probe`, `recall_context`, `recall_by_key`, `memory_health`,
   `checkpoint`, `resume`, + metacognition-only `reinforce`, `forget`,
   `replay`). No raw belief/matrix payloads to teacher tools.

Where design §3.1/D5 says a layer is "off the critical path", implement it as
**available on demand through the façade door** (§3 above governs) — off the
everyday path does not mean unwired or deleted.

## 5. Testing — required evidence, no exceptions

Add tests (new `tests/unified_contract.rs` or per-module tests; state where):

- **Passive diary:** `ball ball cup ball …` per scalar — surprise falls on
  repeats, spikes on first `cup`, next-symbol prediction > chance; affect
  snapshot identical before/after; resume continues stream identically.
- **Checkpoint exactness:** k steps → checkpoint → reopen → m steps ≡
  uninterrupted (actions, beliefs bitwise, precisions, counters, env
  outcomes same seed). Corrupt each artifact in turn → open fails naming
  that store. Legacy v1 checkpoint opens with `exact=false`.
- **Provenance:** review → restart → retention unchanged. Forget → restart:
  reads miss, audit shows tombstone (actor+reason). Semantics after restart
  == manual fold. Trial numbers never repeat across restarts. V1 episode
  files still open.
- **Reward:** divergence block (outcome fixed, teacher signal flipped) →
  probe distribution flips to comforted action with teacher OFF; `C` logits
  and `γ̄` provably unchanged by teacher calls; reinforcement journaled with
  causation.
- **Permissions:** teacher call to `forget`/`reinforce`/`replay` → structured
  permission error + journaled attempt; every mutating operation in the
  tests has a matching envelope/journal entry.
- **Ownership:** compile-level (no stored Engine/Learner fields — the design
  must be *expressible*; if your structure needs one, that's a blocker to
  report, not work around by leaking).

Run and report: `cargo fmt` (check), `cargo clippy -D warnings` on touched
packages, `cargo test --package soul-model`, `cargo test --package
active-inference`, `cargo test --manifest-path Emotion/Cargo.toml`,
`cargo test --manifest-path memory/Cargo.toml`,
`cargo test --manifest-path Perception/Text/Cargo.toml`.
All must pass in CI. Existing tests you believe encode a bug: do not weaken
them silently — name them in the PR body with justification (designer
adjudicates; see the flush-contract precedent in PR #7's review).

## 6. Definition of done — PR body must contain this checklist, filled in

For EVERY component in §3: `component | reached in UnifiedAgent via … |
everyday / on-demand / inside-box / shelf`. No row left blank, no "N/A"
without a blocker explanation.

Plus: task-by-task summary keyed to design sections (§2 config, §4 passive,
§6 checkpoint, §3 provenance, §5 reward, §7/§8 metacognition+tools); test
names and results per gate in §5 above; every deviation from the design
listed explicitly with reason (deviations are allowed only where §2's
ambiguity rule applies — metacognition architecture is never a deviation
you may make); blockers caused by §1 path constraints, stated precisely;
confirmation that `Emotion/**` and `memory/**` were not edited.

## 7. Explicitly out of scope

- Designing or redesigning metacognition (see §2 — implement as designed)
- Training/fine-tuning the 135M teacher; its system prompt (later spec;
  your frozen §8 tool names are its training target)
- Body/vision hardware, multi-agent, language production
- Learned-`C` reward research (habit channel only, §5.2 limitation stands)
- Alphabet auto-expansion; canonical-default changes inside
  `active_inference` crates; deleting dormant components
- Merging your own PR
