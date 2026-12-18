# Soul AGI-child — comprehensive wiring audit (engineer-grade, evidence-backed)

**Date:** 2026-12-18 · **Branch:** `arena/423c3937-soul` @ `f216693db4383f3fd5d1615c3ee839f87e57bc0b` (base `main`)
**Scope:** entire repository — `src/` (root crate `soul-model`), `active_inference/`, `Emotion/`, `Perception/Text/`, `memory/` (façade + 4 layer crates), `src/meta_cognition/`, `src/unified/`, `src/memory/`, `tests/`, `DIAGRAMS/`, `SPECS/`, `HARTNESS/`, `.github/workflows/`.
**Method:** static source audit. Every verdict cites `file:line` + symbol. Search evidence (grep counts) is in Appendix A. No Rust toolchain exists in this sandbox (`cargo: command not found`), so tests were **not executed here** — test/CI evidence is by test-name + workflow inspection, and CI is the authority (see §7). Nothing in this audit changes behaviour; the teacher surface is left frozen for the future teacher LLM (see §8).
**Reviewers:** higher body — §9 lists decisions required from you; §10 lists the ordered build breaks.

---

## 1. Executive summary

**One-line verdict:** the child is **two half-joined runtimes sharing one notebook**, not one child yet. The automatic core (Emotion → active inference → lesson memory → supervisor → teacher tools) is genuinely wired and tested. The C1–C9 metacognition engine, the teacher placement router, and the handover latch are **built but unwired** — exactly the five pieces `SPECS/INTERCONNECTION.md` tables as "components to add". The AGI diagram (`DIAGRAMS/agi-system.html`) is honest about the handover edge (dashed) but overstates two solid edges (placement, "actions shaped by active inference").

| Question | Answer | Evidence |
|---|---|---|
| Is Emotion a single core? | **Yes.** | `active_inference/Cargo.toml:18` → `../Emotion`; `active_inference/src/emotion_coupling.rs:26`; `active_inference/src/lib.rs:276` |
| Is active inference automatic (no teacher writes to the model)? | **Yes, in `UnifiedAgent`.** | `src/unified/agent.rs:1356-1454` (`signal_teacher` order); `src/unified/automatic.rs:1-74` |
| Is the teacher surface frozen and LLM-ready? | **Yes.** | `src/unified/tool-catalog.json` (13) ≡ `TOOL_NAMES` ≡ dispatch arms; `src/unified/metacognition.rs:105-117` |
| Is metacognition (C1–C9) connected? | **No.** Zero production callers. | Appendix A.1: `StepInput`/`TeacherRecord` only in `src/meta_cognition/` |
| Is there one child runtime? | **No.** `SoulModel` (CLI) + `UnifiedAgent` (tools) run in parallel. | `src/main.rs:1-3` vs `src/unified/agent.rs:240-260` |
| Is hierarchical memory (STM/WM/semantic) on the lesson path? | **No.** 3 of ~29 `MemoryLayers` doors are called. | Appendix A.2 |
| Is the handover gate built? | **No.** | Appendix A.3: `handover` absent from `src/` |

**What this audit recommends (ordered):** (1) interconnect adapter — the single wire that wakes C1–C9; (2) teacher-judge adapter; (3) placement router; (4) action gate; (5) handover latch; (6) one host (retire/bridge `SoulModel`); (7) recall-before-step parity. Teacher surface stays frozen throughout (§8).

---

## 2. System inventory (measured)

| Break | Crate / path | Files | Lines | Owns |
|---|---|---|---|---|
| Emotion (continuous core) | `Emotion/` (`emotion-engine`) | 22 | 7,704 | SDE `(m,P)`, exact filter, calibration |
| Active inference (automatic core) | `active_inference/` (`active-inference`) | 29 | 18,684 | C1 model A–E → C9 `Engine::step` |
| Lesson memory (notebook) | `src/memory/` | 14 | 8,995 | `LessonMemory`: `LEP2/EP02` + `JRN1` + `MANIFEST` + `LTR1` + semantics fold |
| Memory façade (4 layers) | `memory/facade/` (`memory-systems`) | 14 | 7,191 | Sensory/STM/WM/LTM + loader |
| Text perception (input door) | `Perception/Text/` (`text-perception`) | 4 | 285 | Opaque bytes → `u16` symbol, `SYM1` |
| Rule supervisor | `src/unified/metacognition.rs` | 1 | 828 | Envelopes, permissions, probe gate, halts |
| Unified runtime | `src/unified/` | 8 | 5,732 | `UnifiedAgent` + dispatch + checkpoint + passive |
| Legacy runtime | `src/lib.rs` + `src/main.rs` | 2 | ~1,250 | `SoulModel` CLI (`demo/resume/recall`) |
| C1–C9 math engine | `src/meta_cognition/` | 21 | 4,267 | Belief/tempo/estimator/tensor/alarm/detector/calibrator/teacher/affect/effort |

Dependency graph (from `Cargo.toml` files — no other edges exist):

```
soul-model (src/)
├── active-inference (active_inference/)
│   └── emotion-engine (Emotion/)          ← single copy, path ../Emotion
├── memory-systems (memory/facade/)
│   ├── sensory-memory, short-term-memory, working-memory, long-term-memory (+ integrations)
└── text-perception (Perception/Text/)     ← zero dependencies
```

`src/meta_cognition/` and `src/unified/` are **modules inside `soul-model`**, not crates — they can only be reached through `soul_model::` paths. `Emotion`, `active_inference`, `memory` are `exclude`d from the root workspace (`Cargo.toml:15-17`) and tested via `--manifest-path` in CI.

---

## 3. Wiring matrix (component × reached via × verdict)

| # | Component | Reached via | Everyday / on-demand / shelf / automatic | Verdict |
|---|---|---|---|---|
| 1 | Teacher tool catalog (13) | `tools.rs::dispatch` | everyday (teacher) | ✅ wired, frozen |
| 2 | Emotion engine + coupling + EMST | `signal_teacher` → `automatic.rs` + `Engine::step` → `coupling.step` | automatic | ✅ wired |
| 3 | Active inference A–E, filter, EFE, select, learner, `Engine` loop, facade, presets | `run_lesson` / `observe_passive` → `Engine::new`/`step` per op | automatic | ✅ wired |
| 4 | Lesson notebook (`LessonMemory`) | `tick/sense/record/review/commit/recall` | everyday | ✅ wired (both runtimes) |
| 5 | Journal `JRN1` + manifest + `LTR1` | `LessonMemory` internals + `checkpoint`/`resume` | everyday | ✅ wired |
| 6 | Sensory ring (volatile façade) | `LessonMemory::sense` → `SensoryBuffer` | everyday | ✅ wired |
| 7 | STM / WM / semantic / priming / conditioning | `MemoryLayers` doors | shelf (reachable, uncalled) | ⚠️ door exists, lesson uncalled |
| 8 | Text perception + `SYM1` | `perceive_text` / `observe_passive` → `TextChannel` | everyday (UnifiedAgent) | ✅ wired (UnifiedAgent only) |
| 9 | Rule supervisor (envelopes/permissions/probe/halts) | `authorize` + `emit` + `probe_gate` + `check_*` | everyday | ✅ wired |
| 10 | C1–C9 engine (`meta_cognition::Engine`) | — (no caller) | shelf | ❌ unwired |
| 11 | `TeacherRecord` (C7 interface) | — (no caller) | shelf | ❌ unwired |
| 12 | Placement router | — (no tool) | — | ❌ not built |
| 13 | Action gate (AI+Emotion allow) | — (permissions only) | — | ❌ not built |
| 14 | Handover latch (≥90%) | — | — | ❌ not built |
| 15 | `SoulModel` CLI host | `main.rs` | everyday (CLI) | ⚠️ second host, see §4.1 |
| 16 | `UnifiedAgent` tool host | `dispatch` | everyday (teacher) | ⚠️ second host, see §4.1 |

---

## 4. Break-by-break findings

### 4.1 The two-runtimes problem (headline finding)

**Evidence — `UnifiedAgent` fields** (`src/unified/agent.rs:240-260`): `config, model, evidence, memory, layers, affect, text, metacognition, passive, passive_trial, passive_step, pending_snapshot, restore_pending, env_rng, next_trial, opened_from, report`. **No `Engine`/`Learner` field** (R1–R2 hold; tested by `the_agent_holds_no_engine_or_learner_only_data`).

**Evidence — `SoulModel` fields** (`src/lib.rs:232-244`): `world, memory, semantics, rng, ticks, evidence, emotion`. **No `UnifiedAgent`, no `TextChannel`, no `Metacognition`, no `MemoryLayers`.**

**Evidence — CLI host** (`src/main.rs:1-3`): `use soul_model::{PracticeOptions, SoulCheckpoint, SoulModel};` — `UnifiedAgent` and `dispatch` never appear in `main.rs` (verified by search). Commands are `demo|resume|recall` only.

**Evidence — tool host** (`src/unified/tools.rs:17`): `pub fn dispatch(agent: &mut UnifiedAgent, actor: Actor, tool: &str, arguments: &str) -> String` — the only JSON route into `UnifiedAgent`.

**Consequence:** "the child" is whichever runtime you drive. The CLI child has no teacher tools, no text door, no supervisor, no passive mode. The tool child has no CLI. They share `LessonMemory`, the `AIWM/ALPH1/EMST` codecs, and the `LearningEvidence` type — but their lesson loops, teaching paths (§4.9), and checkpoints (§4.10) differ. `HARTNESS/Unfied-model.md §3.9` already states this: *"UnifiedAgent is exported but never constructed by main.rs or SoulModel. Making it the lesson host while keeping the SoulModel paths green is part of this unification."* **Still true — this is decision D-1 for the higher body (§9).**

### 4.2 Emotion — ✅ WIRED (single core)

- **Single copy:** `active_inference/Cargo.toml:18` → `emotion-engine = { path = "../Emotion" }`. There is no `active_inference/Emotion/` directory (verified absent). `active_inference/src/emotion_coupling.rs:26`: `use emotion_engine::{Engine as ContinuousEngine, Mat2, ModelParams, Record, Vec2};`. `active_inference/src/lib.rs:276`: `pub use emotion_engine as continuous;`.
- **Bridge, not a second engine:** `active_inference/src/affect.rs` (`Affect`: γ̄/γ̂/valence/charge) is the discrete precision bridge. `src/memory/emotion.rs::EmotionSnapshot` stores the same `EngineState { t, u, m, p, log_likelihood }`. `EMOTION_VERSION = 2` (`src/memory/emotion.rs:95` area), v1 readable.
- **Automatic path (every step):** `active_inference/src/engine.rs:736-751` — `filter_initial_step`/`filter_step` → `CandidateGenerator` → `coupling.step(eta, g, habit)` → `PolicySelector::select`. Both runtimes call `Engine::step`, so Emotion shapes every decision.
- **Teacher path (`UnifiedAgent` only):** `src/unified/automatic.rs:observe_teacher_signal` — `EmotionEngine::with_state(params, affect.continuous)` → `process(set_input)` → `process_detailed(observe(comfort))` → posterior mean → γ̄, covariance → γ̂, clamped to `[floor, cap]` with `clamp_events` counted. Caller copies the result into `pending_snapshot` (`src/unified/agent.rs:1394-1398`) so the next `Engine::step` consumes it.
- **Passive path:** affect is **not** advanced (needs real `G` values). Tested: `a_passive_stream_never_advances_the_affect_loop`.

### 4.3 Active inference — ✅ WIRED (closed automatic core)

- **Loop order** (`active_inference/src/engine.rs:736-777`): filter → candidates → EFE (`evaluate_policies`) → `coupling.step` → `select` → `update_likelihood`/`update_transition` → `flush`. `Engine` struct (`:650-652`): `learner: Learner<'m, M>, coupling: EmotionCoupling` — borrows `&mut model` for its lifetime, which is why hosts must not store it.
- **Host pattern (both runtimes):** create `Engine`/`Learner` per operation, seed from owned `LearningEvidence` (`restore_evidence`), export back (`export_evidence`), drop. `UnifiedAgent::prepare_step_inputs` (`src/unified/agent.rs:1231-1256`): `Engine::new(&mut self.model, config)` → `restore_snapshot` → `restore_evidence` → `step` → `flush` → `export_evidence` → `snapshot` → `pending_snapshot = Some(snapshot)`.
- **Passive preset:** `active_inference/src/model/presets.rs:320` `passive_text_model(n_symbols, noise)` — identity + uniform leakage, one action, uniform C/D/E. `src/unified/passive.rs:212` `observe` — `filter_initial_step`/`filter_step`, surprise `−ln p(symbol)`, likelihood-only learning (`B` not learned without actions — stated limitation).

### 4.4 Lesson memory (notebook) — ✅ WIRED (both runtimes)

- **Doors** (`src/memory/mod.rs`): `open_volatile/open_persistent(_with), tick, sense(_now), record, next_trial, recall, update_teacher_signal, recall_context/recall_recent/recall_latest, review(_as), retention(_at), forget(_as), replay_into, enforce_cap/enforce_stage_cap, build_semantics, commit, checkpoint, stats, export_to, verify_manifest`.
- **Every step writes one `EP02` episode** with provenance (`actor`, `op`, `epoch`, `caused_by`, `recalled_key`), affect fields, and sensory trace ids. Journal records reviews/tombstones/external recalls/op markers **before** applying them.
- **Difference (material):** `SoulModel::decision` (`src/lib.rs:477+`) calls `recall_latest` **before** stepping and can modulate precision (`γ̄ ← γ̄·exp(κ·v)`, M-14, behind `PracticeOptions::with_recall_modulation`). `UnifiedAgent::prepare_step_inputs` (`src/unified/agent.rs:1210+`) has **zero** recall calls (Appendix A.2) — it senses, records, reviews, but never recalls before stepping. Memory influences its lesson only via the probe reference profile (pooled `FLAG_PROBE` episodes, `src/unified/agent.rs:1126+`) and `replay`. **In `UnifiedAgent`, memory is write + tool-read, not step-influencing.**

### 4.5 Memory façade (4 layers) — ⚠️ DOOR EXISTS, LESSON USES 3 OF ~29 DOORS

- **Door:** `src/memory/layers.rs::MemoryLayers` wraps `MemorySystems`. `facade()`/`facade_mut()` expose the full 57-op surface, so nothing is deleted. Doors (29 `pub fn`): `volatile, open, facade(_mut), advance_to, sense, trace, short_term_push/pop, rehearse, working_speak/observe/bind/focus/inhibit, executive, remember_semantic/episodic, recall, review, forget, keys, practice, procedure_strength, prime, condition, consolidate, commit, digest`.
- **Actually called from the lesson path** (`src/unified/agent.rs`): `remember_episodic` (`:1297`, result discarded with `let _`), `practice` (`:1449`, mirrors habit E on reinforcement), `forget` (`:1901`), `digest` (`:1692`, health). **Never called:** `short_term_push/pop`, `rehearse`, all `working_*`, `remember_semantic`, layer `recall/review`, `prime`, `condition`, `consolidate`, `layers.commit()`. `tools.rs` has **zero** `layers` mentions (Appendix A.2).
- **Durability gap:** `MemoryLayers::open(&dir.join("layers"))` (`src/unified/agent.rs:335,447`) uses `Persistence::dir_every_write`, so layer files (`memory.smem/.stmem/.wmem/.ltm`) are written per op — but `checkpoint()` (`:1735+`) never exports the `layers/` dir; it survives only because it lives under the same artifact root. Checkpointing to a **new** dir silently drops layer state. **Risk R-2 (§8).**

### 4.6 Text perception — ✅ WIRED (UnifiedAgent only)

- `TextChannel` (`src/unified/passive.rs:77-170`): `perceive` (frame one scalar's bytes → `Signal` → `TextPerception::perceive`), `check_capacity` (hard error, never resize), `to_bytes/from_bytes/save/load` (`SYM1`). `perceive_text` (`src/unified/agent.rs:1459+`) and `observe_passive` (`:1518+`) both sense to the iconic store, journal, and persist `symbols.sym` when opened from a root.
- `SoulModel` does **not** use it (README: *"not yet wired into SoulModel"*). The input door exists only in the tool runtime.

### 4.7 Rule supervisor — ✅ WIRED

- **Frozen names:** `TOOL_NAMES` (`src/unified/metacognition.rs`, 13) ≡ `tool-catalog.json` (13) ≡ dispatch arms (13) — verified by extraction (Appendix A.4). `FORBIDDEN_TOOLS` (13: `set_precision, set_preference, set_inferred_precision, commit_charge, query_belief, query_affect, export_evidence, import_evidence, observe, step_emotion, learn, act, reset_episode`) matches `HARTNESS §2.1` exactly.
- **Permissions** (`:105-117`): `perceive_text/observe_passive → TeacherOrBaby`; `run_lesson/signal_teacher/request_probe/memory_health → Anyone`; `recall_*/checkpoint/resume → TeacherOrMetacognition`; `reinforce/forget/replay → MetacognitionOnly`. `effect_of`: reads (`recall_context/recall_by_key/memory_health`) vs mutates (rest).
- **Halts:** `HaltReason::{Corruption, ClampBurst, NonFinite}` (`:270-298`). Wired: `ensure_running` at lesson/probe/step entry (`src/unified/agent.rs:740,936,1134,1220`), `check_clamp_burst` at trial boundaries (`:846,1015,1165`), `check_finite` after steps (`:1340,1399`), `halt_corruption` on resume failure (`:1784`). Tested: `a_halted_agent_refuses_further_work`.
- **Provenance:** `OpEnvelope { op_id, actor, operation, at_ns, cause, episode_key, detail }` emitted per operation; every mutating tool emits envelope + journal entry (tested: `every_mutating_tool_emits_an_envelope_and_a_journal_entry`).

### 4.8 C1–C9 math engine — ❌ BUILT BUT UNWIRED (biggest gap)

- **What it is:** `src/meta_cognition/engine.rs::Engine::step(StepInput) → StepOutput` composes C1 `LogBelief`, C2 `TempoEstimator`, C3 `SaturatingEstimator` + `tensor/` (`AdmittedGain`, `Mps`), C4 `EProcess`, C5 `Detector`, C6 `Calibrator`, C7 `TeacherErrorPosterior`/`TeacherRecord`, C8 `Affect`/`Telemetry`, C9 `EffortController`. `StepInput { evidence, residual, observation, increment, teacher }` (`:30-40`).
- **Proof of isolation:** search for `StepInput`/`TeacherRecord`/`meta_cognition::Engine` across `src/` returns **only** `src/meta_cognition/engine.rs` + `src/meta_cognition/teacher.rs` (Appendix A.1). `UnifiedAgent`, `SoulModel`, `tools.rs` never import them. `TeacherRecord` (exactly five fields, sixth unrepresentable by construction) has no caller.
- **Tests prove the maths, not the wiring:** 12 test files (`meta_cognition_c1…c9`, `stage8_acceptance`, `negative_affect`) exercise the engine directly. The diagram's "C1–C9 engine" box is therefore **shelf**.
- `SPECS/INTERCONNECTION.md` lists the missing bridge verbatim: *"one owned bridge: UnifiedAgent step → meta_cognition::Engine::step(StepInput)"* — it does not exist. **This is break #1 (§10).**

### 4.9 Canonical reward path — ⚠️ SPLIT

- **`UnifiedAgent` (canonical, ✅):** `signal_teacher` (`src/unified/agent.rs:1356-1454`) in order: (1) envelope + journal `OpMarker/Tool` (`:1368-1382`), (2) `update_teacher_signal` on the judged episode (`:1384`), (3) `observe_teacher_signal` → Emotion filter (`:1386`), (4) shaped γ̄/γ̂/continuous into `pending_snapshot` (`:1394-1398`), (5) `shaped_comfort` from Emotion `charge` sign (`:1405-1413`), (6) `plan_reinforcement` → habit-E rebuild with A–D untouched (`:1417-1435`), (7) `journal_reinforcement` with `caused_by` (`:1437+`), (8) procedural mirror `layers.practice` (`:1449`), (9) `commit`. Teacher cannot write A/B/C/D/E or γ directly. Tested: `teacher_judgements_preserve_c_and_flow_through_emotion_before_habit`, `teaching_moves_the_probe_distribution_with_the_teacher_off`.
- **`SoulModel` (no teacher path, ❌):** `let teacher_signal: i16 = if rewarded { 1 } else { -1 };` (`src/lib.rs:520`) — the world outcome **is** the teacher signal. No Emotion adapter (`observe_teacher` count 0), no `plan_reinforcement` (0), no `factor_e` update (0). It learns A/B only. **The two runtimes teach differently — decision D-2 (§9).**

### 4.10 Checkpoint (whole mind) — ⚠️ TWO FORMATS

- **`UnifiedAgent` (v2, exact):** `checkpoint()` (`src/unified/agent.rs:1735+`) captures `model.to_bytes()` (AIWM) + `encode_evidence` (ALPH1) + `affect.snapshot(eta, coupling)` (EMST v2) + `snapshot_now()` (ESNP) + config digest/canonical text. `UnifiedCheckpoint::write` (`src/unified/checkpoint.rs:169-185`): `soul-model.aiwm`, `soul-model.alpha`, `soul-model.emotion`, `soul-model.snapshot`, `soul-model.config`. Plus `memory.export_to(dir)` (episodes/journal/manifest/traces) and `symbols.sym` when symbols exist. `read` (`:212-247`) validates each store **before** constructing anything, naming the failing store. Restore order is normative: parse all → cross-validate (eta, belief dim, config equality) → construct → install evidence → lazy snapshot at first step. Config mismatch refuses unless `allow_config_change` (journaled). Tested: `checkpoint_resume_is_action_identical_to_uninterrupted`, `corrupting_each_artifact_aborts_the_open_naming_the_store`, `resume_refuses_a_different_config_unless_overridden`.
- **`SoulModel` (partial):** `export_knowledge_with_evidence` (`src/lib.rs`) writes `soul-model.aiwm`, `soul-model.alpha`, `soul-model.emotion`, `memory/`, `lesson-knowledge.json` — **no ESNP** (belief resets per trial by design), **no SYM1**, **no config artifact**. Resume continues evidence + affect loop + notebook, but not the episode belief.

---

## 5. Diagram vs code (the AGI graph)

`DIAGRAMS/agi-system.html` labels, checked one by one against source:

| Diagram edge | Code truth | Verdict |
|---|---|---|
| Teacher judges one action → Emotion | `signal_teacher` → `observe_teacher_signal` (UnifiedAgent) | ✅ solid, wired |
| Emotion → shaped precision → active inference | `pending_snapshot` → next `Engine::step` | ✅ solid, wired |
| Active inference → shaped actions → metacognition | Supervisor reads only action tallies (probe blocks, `src/unified/agent.rs:1150-1174`); C1–C9 engine never runs | ⚠️ half-true (tallies only) |
| Teacher places knowledge → named layer | No placement tool; `remember_semantic`/STM/WM unreachable from tools | ❌ drawn solid, not built |
| Lived experience → hierarchical memory | Episodes → `LessonMemory` ✅; layers get episodic mirror + practice only | ⚠️ notebook yes, hierarchy mostly no |
| Bytes in → text perception | `perceive_text`/`observe_passive` | ✅ solid, wired (UnifiedAgent) |
| Handover gate (dashed) → teacher↔metacognition | No latch, no 90% tracker, no journaled marker | ✅ honestly dashed, not built |
| "UnifiedAgent owns the parts" | True for tool runtime; `main.rs` runs `SoulModel` | ⚠️ one of two owners |

`SPECS/INTERCONNECTION.md` (status: *"specification, not yet implemented"*) is the honest spec. Read the diagram with that file, not alone. `DIAGRAMS/SYSTEM_MAP_README.md` panels 6–9 already mark dashed = "not built or not wired".

---

## 6. Test & CI evidence

**Test inventory** (`tests/`, 15 files):

| File | Tests | Proves |
|---|---|---|
| `unified_contract.rs` | 23 | Passive diary, exact resume, corruption per artifact, probe pass/fail, Emotion-before-habit, permission denials, envelopes+journal, layer reachability, no-stored-engine, halt refusal |
| `teacher_end_to_end.rs` | 1 (smoke) | Tool-only health → perceive → passive → lesson+signal → probe → denials → checkpoint/resume |
| `memory_contract.rs` | 16 | `SoulModel` memory contract (episodes, recall, retention, manifest, replay, modulation) |
| `meta_cognition_c1…c9` + `stage8` + `negative` | 12 files | C1–C9 maths + stage-8 acceptance (direct engine calls, not wiring) |

**Key test names (verbatim):** `passive_diary_surprise_falls_and_resume_continues_the_stream`, `a_passive_stream_never_advances_the_affect_loop`, `checkpoint_resume_is_action_identical_to_uninterrupted`, `corrupting_each_artifact_aborts_the_open_naming_the_store`, `teaching_moves_the_probe_distribution_with_the_teacher_off`, `teacher_judgements_preserve_c_and_flow_through_emotion_before_habit`, `teacher_calls_to_metacognition_tools_are_refused_and_journaled`, `every_mutating_tool_emits_an_envelope_and_a_journal_entry`, `the_agent_holds_no_engine_or_learner_only_data`.

**CI:** `.github/workflows/ci.yml` (fmt → clippy `-D warnings` → `cargo test --package soul-model` → release tests → stage-8/negative notices → `active-inference` → `Emotion` → `memory` → `demo 40 8` → `resume` → `text-perception`) and `.github/workflows/unified-ci.yml` (pins Rust 1.99.0 / rustfmt 1.10.0 / clippy 0.1.99, asserts versions, runs all five manifest-scoped test commands). Latest `main` runs (50354109265, 50354109349) are green. **Not executed in this audit** (no toolchain in sandbox) — CI is the authority.

**Coverage gap:** HARTNESS §7's 11-step teacher curriculum is smoke-covered in `teacher_end_to_end.rs`; placement (step 7) and handover (step 10) have no tests because the features don't exist. Divergence/exactness/corruption proofs live in `unified_contract.rs`.

---

## 7. Teacher surface — frozen for the future teacher LLM (left as-is)

Per instruction, the teacher surface is **not modified** by this audit. State for the higher body:

- **13 frozen names** (`TOOL_NAMES` ≡ catalog ≡ dispatch): `perceive_text, observe_passive, run_lesson, signal_teacher, request_probe, recall_context, recall_by_key, memory_health, checkpoint, resume, reinforce, forget, replay`.
- **Catalog:** `src/unified/tool-catalog.json` — hand-authored JSON Schema, `additionalProperties: false`, `errors`/`side_effects`/`enveloped` per tool. `tools.rs::validate_schema` enforces it before dispatch.
- **Permissions:** §4.7 table. Denied calls return structured `PERMISSION_DENIED` **and** journal the attempt. Error mapping (`tools.rs:558-589`): `agent.permission → PERMISSION_DENIED`, `agent.unknown_tool → UNKNOWN_TOOL`, `agent.halt.corruption → STORE_CORRUPT`, etc. No raw Rust error leaks to the teacher.
- **Forbidden (13):** §4.7 list — no tool writes C/γ/precision/raw habit. `memory_health` returns digests only (tested: no `factor_a`/`matrix` in output).
- **LLM-ready:** a tool-calling LLM can be handed the catalog as-is; the agent-as-teacher test (`teacher_end_to_end.rs`) completes health → symbols → passive → teach → probe → checkpoint/resume using **only** `dispatch`. No new tool names will appear after handover (§5.3 exception: same 13 schemas, direct channel).

---

## 8. Risk register

| ID | Risk | Severity | Evidence | Mitigation |
|---|---|---|---|---|
| R-1 | Two hosts diverge (teaching/checkpoint/perception differ) | **High** | §4.1, §4.9, §4.10 | Decision D-1: pick one host; bridge or retire the other |
| R-2 | `layers/` state lost on checkpoint to a new dir | Medium | §4.5 (`checkpoint()` never exports `layers/`) | Export `layers/` in `checkpoint()` or document as volatile |
| R-3 | Diagram overstates placement/shaping edges | Medium | §5 | Re-dash those edges or build the features |
| R-4 | C1–C9 shelf rots (maths tested, wiring absent) | Medium | §4.8 | Build interconnect adapter next (§10 break 1) |
| R-5 | `SoulModel` teacher==outcome conflation taught as "reward" | Medium | §4.9 (`src/lib.rs:520`) | Align to canonical path or rename the field's meaning |
| R-6 | `UnifiedAgent` memory doesn't influence steps (only probes/replay) | Low | §4.4 | Recall-before-step parity if intended |
| R-7 | No local toolchain → audit is static only | Low | §7 | CI is authority; re-run gates on the PR |

---

## 9. Decisions required from the higher body

- **D-1 (one host):** Make `UnifiedAgent` the lesson host (bridge `SoulModel` → `UnifiedAgent`, keep `SoulModel` paths green as regression), or formally keep two hosts with separate contracts. *Recommendation: `UnifiedAgent` as host; `SoulModel` becomes a thin CLI over it.*
- **D-2 (reward path):** Confirm the canonical Emotion-first path (`INTERCONNECTION.md` decision (a): keep habit E + add Emotion shaping) is locked, and `SoulModel`'s `teacher_signal == outcome` is retired or explicitly scoped to Lesson L only.
- **D-3 (placement): RESOLVED.** The follow-up authorizes completing the integration while leaving the teacher's full external interface for later implementation. The router is therefore a typed host-side API only, and all placement writes go through `MemoryLayers`; the frozen 13-tool JSON surface remains unchanged.
- **D-4 (handover metric): RESOLVED for this implementation.** A sample is one non-neutral teacher-labelled C1–C9 prediction. C6 `reported_confidence >= 0.5` predicts `z=true`; lower confidence predicts `z=false`. Use the latest 64 samples, excluding neutral teacher judgements; latch once at least 58/64 (90.625%) agree. The transition is journaled once and restored from the journal.

---

## 10. Ordered build breaks (next actions)

1. **Interconnect adapter** (`src/interconnect/`): `UnifiedAgent` step → `meta_cognition::Engine::step(StepInput)`. Derive `evidence/residual/observation/increment` from the AI step; consume `StepOutput` (gate/telemetry/effort). *Unblocks 2–5.*
2. **Teacher-judge adapter:** `signal_teacher ±1` → `TeacherRecord` (C7) for the metacognition engine.
3. **Placement router:** teacher-declared kinds → `MemoryLayers` door (new tool or `run_lesson` extension). *Teacher surface change — requires higher-body approval (frozen 13).*
4. **Action gate:** refuse proposed action/tool unless AI + Emotion allow it.
5. **Handover latch:** single journaled transition at ≥90% (metric per D-4).
6. **One host:** per D-1. Unify checkpoints; export `layers/` (fixes R-2).
7. **Recall-before-step parity** in `UnifiedAgent` (if memory should influence decisions).

Each break = one PR, CI green, no new dependencies, teacher surface frozen unless D-3 approves a change.

---

## Appendix A. Search evidence (reproducible)

### A.1 C1–C9 isolation

```
$ grep -rn "StepInput\|TeacherRecord\|meta_cognition::Engine" src/ --include="*.rs"
src/meta_cognition/engine.rs:11,30,40,168
src/meta_cognition/teacher.rs:13,19,22,28,30,99,119,168
# → zero hits in src/unified/, src/memory/, src/lib.rs, src/main.rs
```

### A.2 Layers + recall

```
$ grep -n "\.layers" src/unified/agent.rs
622,627 (accessors), 1297 (remember_episodic), 1449 (practice), 1692 (digest), 1901 (forget)
$ grep -c "layers\|remember_semantic\|short_term\|working_" src/unified/tools.rs  → 0,0,0,0
$ grep -c "recall_latest\|recall_context\|recall_recent" <prepare_step_inputs>  → 0,0,0
$ grep -c "recall_latest\|set_expected_precision" <SoulModel::decision>  → 1,1
```

### A.3 Absent pieces

```
$ grep -rni "handover\|placement router\|action gate" src/  → ABSENT (all three)
```

### A.4 Tool surface triple-match

```
catalog (13): perceive_text, observe_passive, run_lesson, signal_teacher, request_probe,
  recall_context, recall_by_key, memory_health, checkpoint, resume, reinforce, forget, replay
TOOL_NAMES (13): identical (src/unified/metacognition.rs)
dispatch arms (13): identical (src/unified/tools.rs)
FORBIDDEN_TOOLS (13): set_precision, set_preference, set_inferred_precision, commit_charge,
  query_belief, query_affect, export_evidence, import_evidence, observe, step_emotion,
  learn, act, reset_episode  ≡ HARTNESS §2.1
```

### A.5 Reward-path order (`src/unified/agent.rs`)

```
1384 update_teacher_signal → 1386 observe_teacher_signal → 1394 pending_snapshot
→ 1417 plan_reinforcement → 1419 factor_e rebuild → 1437 journal_reinforcement → 1449 layers.practice
SoulModel: src/lib.rs:520 teacher_signal = if rewarded {1} else {-1}; factor_e/plan_reinforcement = 0
```

---

*End of audit. Teacher surface left frozen for the teacher LLM. Next action: higher-body decisions D-1…D-4, then break 1 (interconnect adapter).*
