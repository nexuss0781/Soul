# HARTNESS — Unified Model / Teacher-Ready Interconnection Prompt

> **Status disclaimer (2026-12-18):** This is a historical target/design prompt, not a statement of current runtime behavior. The external teacher LLM is not attached; C7 reliability admission is withheld without calibrated inputs; the binary handover predictor/latch is disabled (`not_ready`); learned metacognitive placement does not exist. The 13-tool JSON catalog remains frozen. See `AUDIT.md` and `SPECS/INTERCONNECTION.md` for implementation evidence and deferred work.
>
> **Paste this entire file into a cloud coding agent that has git access.** It is a
> self-contained execution prompt. Do not ask the designer to restate anything in
> this document; everything needed to execute is here, with source citations.
>
> The agent works on its **own branch**, implements the unification, exposes the
> **frozen structured tool schemas** to the teacher, and proves the whole loop
> **end to end by acting as the teacher** using only those tool schemas.

---

## 0. Role, mission, and ground rules

You are the **unification agent** for the `Soul` repository at
`/home/nexuss0781/Desktop/Nex/Soul` (or its cloud clone). Your mission is to turn
the already-built subsystems into **one child system** with one owning runtime, one
automatic core, one memory hierarchy, and one teacher-facing **tool-schema** surface.

You are **not** the architect. The topology, the locked decisions, the tool names and
the permission table below are fixed. Implement them exactly. Where a detail is
genuinely ambiguous, choose the narrowest option consistent with this file, record
the decision in the PR body, and continue. Do not stop to redesign.

Ground rules:

1. **One child system.** `UnifiedAgent` is the single owner. Everything is reached
   through it or through a declared door inside it.
2. **Teacher is external.** It is a caller of tool schemas, never a module, never a
   field, never a trait object inside the child.
3. **The automatic core is closed.** Active inference and the continuous Emotion
   engine run themselves. There is **no teacher tool** that writes `A/B/C/D/E`,
   precision, or raw habit values. Only the read-only digests and the specific
   teaching tools in §5 exist for the teacher.
4. **One causal path.** Teacher judgement enters Emotion; Emotion shapes active
   inference; active inference shapes metacognition. Do not leave a second,
   independent teacher→habit path running in parallel with it.
5. **No forking the verified pillars.** No logic edits in `Emotion/**`,
   `memory/**`, or the verified active-inference algorithm files. Additive doors
   only, as listed in §7.
6. **No new dependencies.** Hand-written codecs only, as the existing crates do.
7. **Frozen tool names.** The 13 names in §5 never change. Schemas may gain optional
   fields only where this file says so; no renames, no aliases, no removals.

---

## 1. The one unified picture

This is the final overview. It must be the shape of the finished system, matching
`DIAGRAMS/agi-system.html`.

```
                            OUTSIDE THE CHILD
  ┌───────────────────────────────────────┐ ┌────────────────────────────┐
  │ TEACHER — external LLM, NOT a module  │ │ TEACHER PLACES KNOWLEDGE   │
  │ judges ONE action: +1 / 0 / -1        │ │ facts · skills · events    │
  │ never writes A / B / C / D / E / γ     │ │ temporary · current task   │
  └──────────────────┬────────────────────┘ └─────────────┬──────────────┘
                     │ tool schema only                   │ named layer
 ═════════════════════╪══════ SYSTEM BOUNDARY ═════════════╪══════════════════
  ┌──────────────────▼────────────────────┐ ┌─────────────▼──────────────┐
  │ 1  EMOTION — the single core driver  │ │ HIERARCHICAL MEMORY        │
  │ settings · state & forecast · dt     │ │ FACTS    → semantic        │
  │ observation update · filter · calib  │ │ SKILLS   → procedural      │
  │ affect bridge lives in active infer. │ │ EVENTS   → episodic        │
  └──────────────────┬────────────────────┘ │ TEMP     → short-term      │
                     │ shaped precision     │ TASK     → working         │
  ┌──────────────────▼────────────────────┐ │ one door: MemoryLayers     │
  │ 2  ACTIVE INFERENCE — AUTOMATIC CORE │ │ teacher now; metacog later │
  │ perceive→plan→score G→select→act→learn│ └─────────────┬──────────────┘
  │ minimises free energy by itself      │◄──────────────┘ lived experience
  │ NO teacher tool enters this box      │
  └──────────────────┬────────────────────┘
                     │ shapes actions
  ┌──────────────────▼────────────────────┐
  │ 3  META-COGNITION — downstream       │
  │ rule supervisor (perm/envelope/probe/halt)
  │ C1–C9 engine (belief, estimate, alarm, confidence, effort)
  └──────────────────┬────────────────────┘
  ┌──────────────────▼────────────────────┐
  │ HANDOVER GATE — 90–100% accuracy     │
  │ only after this latch: teacher ↔ metacognition
  └───────────────────────────────────────┘
  ┌───────────────────────────────────────┐
  │ INPUT DOOR — text perception         │
  │ opaque bytes → permanent symbol id   │
  │ no tokenizer, no alphabet, no images │
  └───────────────────────────────────────┘
```

Legend: solid = designed chain / wired; dashed (in the rendered diagram) = gated
or later. The single dashed edge is teacher↔metacognition, closed until handover.

---

## 2. The boundary: automatic core vs teacher surface

This is the **clear API** requirement. There are two different kinds of API and
they must never be confused.

### 2.1 Closed automatic core (internal Rust API — never a teacher tool)

These are real, wired APIs. They are called by `UnifiedAgent`, **never** by the
teacher. Do not create a tool schema that names or exposes any of them.

| Closed door | What it is | Teacher route instead |
|---|---|---|
| `Engine::step(observation)` | one full active-inference cycle | `run_lesson` / `observe_passive` |
| `Engine::snapshot()` / `restore_snapshot` | episode state | `checkpoint` / `resume` |
| `Learner::update_likelihood`, `learn_transition`, `flush` | Dirichlet learning | `run_lesson` only |
| `Learner::export_evidence` / `restore_evidence` | training-state transfer | `memory_health` digest only |
| `facade::evaluate_policy`, `predict_full`, `predict_observation` | policy scoring / rollout | none — internal only |
| `Aimee::act`, `Aimee::step`, `Aimee::belief` | one-call façade / hidden state | none — internal only |
| `EmotionEngine::process`, `predict`, `step` | continuous filter update | `signal_teacher` → Emotion adapter |
| `Affect::commit`, `set_inferred` | precision/valence internals | none — internal only |
| `MemoryLayers::sense/speak/remember/prime/condition` | one door to all layer kinds | `recall_*`, knowledge placement via `run_lesson` |
| `meta_cognition::Engine::step(StepInput)` | C1–C9 inference | `request_probe` summaries only |

Explicitly forbidden as tool names (do not add them, do not alias them):
`set_precision`, `set_preference`, `set_inferred_precision`, `commit_charge`,
`query_belief`, `query_affect`, `export_evidence`, `import_evidence`, `observe`
(raw episode write), `step_emotion`, `learn`, `act`, `reset_episode`.
`src/unified/metacognition.rs::FORBIDDEN_TOOLS` already pins
`set_preference`, `set_precision`, `query_belief`; extend that constant to the full
list and assert it in the schema test. `effect_of` already marks
`recall_context`/`recall_by_key`/`memory_health` as `Effect::Read` and all others
as `Effect::Mutate` — keep that split.

### 2.2 Teacher surface (structured tool schemas)

The teacher reaches the child **only** through the 13 schemas in §5. Every call is
enveloped and permission-checked by the rule supervisor before it touches anything.
The teacher can enumerate all 13 schemas; three of them are supervisor-only and
return a structured `PERMISSION_DENIED` when the teacher calls them.

### 2.3 What "ready for teacher" means

- A tool catalog can be handed to a tool-calling LLM as-is (name, description,
  JSON Schema parameters, returns, errors).
- The agent playing teacher can complete the full curriculum in §8 using **only**
  those tools — no direct Rust calls, no filesystem access to the model, no env
  var shortcuts.
- Every effect is attributable: actor, operation, cause, and run identity.

---

## 3. Complete map — every subsystem, technique and API

Conventions used in the reachability table:
**everyday** = on the normal lesson path; **on-demand** = reachable when a lesson or
teacher needs it; **inside-box** = reached through its subsystem's public door;
**shelf** = kept reachable, untouched; **automatic** = closed core, no teacher tool.

### 3.1 Teacher (outside)

Not in the architecture. It judges one action, places knowledge, and later — only
after handover — talks to metacognition. Its complete capability set is §5. It has
no state inside the child and no direct path to the automatic core.

### 3.2 Emotion — one continuous core (automatic)

Source: `Emotion/src/`, `REPORT/EMOTION_INVENTORY.md`.

Techniques:
- Continuous Gaussian-ish state `(m[2], P[4])` advanced by a fixed `dt` time step.
- Observation update from a scalar; resting point `(mu, L)`; tolerances.
- `CouplingConfig { dt, valence_gain, measurement_noise, precision_scale,
  precision_floor, precision_cap }`.
- Discrete bridge `Affect { γ̄ (expected precision), γ̂ (inferred precision),
  valence = ln γ̄, charge }`; top-down valence forcing, bottom-up γ̂ read-back.
- Streaming engine and square-root engine (same maths, better numerics).
- Sensor adapters (known-offset removal, two-channel whitening).
- Diagnostics: innovation z, numerical/covariance health.
- Calibration `calibrate(ObservationStream, OptimizerConfig)` →
  `CalibrationResult::standard_errors`.
- `ModelParams { A[4], mu[2], L[4], m0[2], P0[4], u0[2], t0 }` + `validate()`.
- Persistence `EMST` (v1 readable, v2 written).

Public doors: `Engine::new/process/predict/step`, state getters, `ModelParams::validate`,
`calibrate`, `EmotionCoupling::{step, snapshot, restore, valence,
expected_precision, inferred_precision, continuous_state, continuous_cov}`,
`continuous_engine()` getter, `EmotionSnapshot`.

Single-core proof: `active_inference/Cargo.toml` depends on `Emotion/`;
`active_inference/src/emotion_coupling.rs` imports `emotion_engine::Engine as
ContinuousEngine`; `active_inference/src/lib.rs` re-exports it as `continuous`;
`src/memory/emotion.rs::EmotionSnapshot` stores the same `EngineState`.
`Affect` is the precision bridge, **not** a second engine. Do not add one.

### 3.3 Active inference — automatic core (closed to teacher)

Source: `active_inference/src/`, `active_inference/paper.md`,
`REPORT/ACTIVE_INFERENCE_INVENTORY.md`.

One objective: minimise variational free energy `G` over perception, action and
learning. Nothing else drives it.

| Technique | Real component | API door |
|---|---|---|
| Generative model A–E | `SparseGenerativeModel`: A likelihood, B transition, C preference, D prior, E habit | model constructors / `MutableGenerativeModel` |
| Belief filtering | `perceive::{filter_initial_step, filter_step}` | engine, facade |
| Prediction / rollouts | `predict::{predict_step, predict_observation}`, `PolicyRollout` | `facade::predict_full` |
| Candidate generation | bounded beam of action plans | `candidates.rs`, engine |
| Plan scoring | `efe::{evaluate_policy, EfeParts}` 4-term decomposition | `facade::evaluate_policy` |
| Action choice | `select.rs`, `Sample { seed }` or argmax | `EngineConfig` |
| Dirichlet learning | `learn::{Learner, LearningOutcome, LearningStats, LearningEvidence}` | `update_likelihood`, `learn_transition`, `export/restore_evidence`, `flush` |
| Engine loop | `Engine::new/step/snapshot/restore_snapshot`, `EngineStep` telemetry | `Aimee::step/act` |
| Emotion coupling | `EmotionCoupling` (above) | `step_with_policies`, getters |
| Sparse storage / maths / validation | sparse vectors, factored-space counter, `model::validate` | inside-box |
| Checkpoint | `facade::{checkpoint_model, restore_model}`, `AIWM` codec | `checkpoint`/`resume` tools |
| Passive preset | `model::presets::passive_text_model` (additive) | `observe_passive` |
| Shelf | legacy `EmotionAgent`, preset worlds, `OnlineFilter`, one-call wrappers | reachable, untouched |

`Engine`/`Learner` borrow `&mut SparseGenerativeModel` for their whole lifetime.
`UnifiedAgent` therefore **never stores** them; it creates them per run/per call and
drops them before returning. Authoritative state lives in the agent.

### 3.4 Memory — hierarchical persistence

Source: `src/memory/`, `memory/`, `REPORT/memory-inventory.md`.

| Kind / store | Technique | Door |
|---|---|---|
| Sensory: iconic / echoic / haptic | fading percept ring | `MemoryLayers::sense` |
| Short-term | hold, rehearse, decay recall | `MemoryLayers::speak` / short-term layer |
| Working | speak, bind, focus, inhibit | working layer |
| Long-term episodic | durable events with retention | `LessonMemory`, `EP01/EP02` |
| Long-term semantic | facts and contingencies | derived fold / placement tool |
| Long-term procedural | skills by practice strength | `power_retention` fold |
| Priming / conditioning | exposure and outcome association | `prime` / `condition` |
| Lesson notebook | `record / recall / recall_context / recall_recent / review / forget / export_to` | `LessonMemory` |
| Journal `JRN1` | `Review`, `Tombstone`, `RecallExternal`, `OpMarker` | append-only, actor-tagged |
| Manifest | `epoch`, `next_trial`, `step_ns`, store stats | verify-before-sync |
| Traces `LTR1`, symbols `SYM1`, evidence `ALPH1`, factors `AIWM`, affect `EMST`, snapshot `ESNP` | versioned hand-written codecs, torn-tail repair, atomic write | `checkpoint` / `resume` |

Placement (teacher now, metacognition later):

| Taught | Persisted in |
|---|---|
| facts | semantic memory |
| skills | procedural memory |
| events | episodic / lesson memory |
| temporary | short-term memory |
| current task | working memory |

Unforgettable = written to the right layer under the right owner, **not** a bigger
corpus. Metacognition learns placement and takes over only after handover.

### 3.5 Meta-cognition — downstream

Source: `src/unified/metacognition.rs`, `src/meta_cognition/`.

- **Rule supervisor (built):** permissions, operation envelopes, teacher-off
  probes, halts on corruption / clamp saturation / non-finite telemetry.
- **C1–C9 engine (built, isolated):** belief, rate of change, robust estimate,
  alarm, change detector, confidence calibration, teacher feedback (interface
  only), self-report, effort control. `Engine::step(StepInput) → StepOutput
  { action, telemetry }`.
- **Teacher feedback:** `TeacherRecord` fields correct/wrong, error rate, sample
  count, timing, confidence feedback. Interface only: no policy, no curriculum,
  no caller until this unification.
- **Handover gate:** single latched transition when teacher confirms ≥90% correct
  metacognition predictions; journaled marker. Before it, teacher↔engine link is
  closed.

### 3.6 Text perception — input door only

Source: `Perception/Text/`, `SPECS/TEXT_PERCEPTION.md`.

- `Signal { bytes }` — exactly one field, no type, no decoding, no alphabet.
- `TextPerception::perceive(signal, at_ns) → Perceived { symbol, novel, exposures }`.
- Exact-identity bijection, first-seen monotone `u16` ids, never reused.
- Bounds: 0..=64 bytes per signal; symbol ids 0..=65_535; declared errors only.
- `SYM1` persistence: atomic write, bijection validation, stable across restart.
- `symbol_count`, `signal_of` (logs only), `id_of`, `to_bytes`, `from_bytes`.
- No tokenizer, no case folding, no normalization, no byte-value branches.

### 3.7 Runtime — `UnifiedAgent`

Source: `src/unified/agent.rs`, `src/unified/checkpoint.rs`, `SPECS/UNIFIED_DESIGN.md`.

Owns: `SparseGenerativeModel`, `LessonMemory` (+journal), `TextPerception`,
authoritative `LearningEvidence`, `UnifiedConfig`, counters, both RNG streams,
emotion snapshot + config/params, episode snapshot.

`UnifiedConfig` defaults (pin by test): `horizon=3`, `beam=8`, `eta=0.5`,
`initial_precision=1.0`, `action_rule=Sample{seed:0x5EED}`, `learning_rate=1.0`,
`prior=Flat{alpha0:1.0}`, `commit=Immediate`, `CouplingConfig::default()`,
`step_ns=1_000_000_000`, `trace_store=off`, `stage_cap=0`.

Provenance `OpEnvelope { op_id, actor, operation, at_ns, cause, episode_key,
detail }` — monotonic, every operation, mutations journaled. Actors: System,
Baby, Teacher, Metacognition, Replay, External.

Checkpoint v2 = `AIWM` + `ALPH1` + `EMST` v2 + `ESNP` + manifest (+ optional
`LTR1`/`SYM1`). Restore order is normative: parse all → cross-validate (eta
equality, belief dimension, config equality) → construct agent → install evidence
→ restore snapshot lazily at first step. No fabricated fields on the v2 path.

### 3.8 Full reachability checklist (fill in the PR body)

For every row, write `component | reached via | everyday/on-demand/inside-box/shelf/automatic`:

1. Teacher tool catalog (§5) — tool schemas.
2. Emotion engine + coupling + calibration + EMST — `signal_teacher` → Emotion adapter.
3. Active inference A–E, filter, planner, EFE, selection, learner, engine loop,
   facade, presets, sparse storage — **automatic**, reached by `run_lesson`/
   `observe_passive`.
4. Memory: sensory, short-term, working, episodic, semantic, procedural, priming,
   conditioning, lesson notebook, journal, manifest, traces, symbols, evidence,
   factors, snapshot — `MemoryLayers` door + `checkpoint`/`resume`.
5. Meta-cognition: rule supervisor, C1–C9 engine, `TeacherRecord`, handover latch —
   supervisor tools + `request_probe`.
6. Text perception: signal, inventory, SYM1 — `perceive_text`.
7. Runtime: config, ownership, envelopes, counters/RNGs, checkpoint composition —
   `UnifiedAgent`.
8. Shelf: legacy agent, preset worlds, multi-model loader, one-call wrappers —
   reachable, untouched.

No row may be blank. "N/A" requires a named blocker.

### 3.9 Exact API index (source-checked — use this, not the old reports)

**Active inference.** Modules at `active_inference/src/lib.rs:261-274`:
`affect, candidates, efe, emotion_coupling, engine, evidence, facade, learn, model,
perceive, predict, prelude, select, work`; `:276` `pub use emotion_engine as continuous`.
Factors at `model.rs:8-13`: `A=p(o|s)`, `B_u=p(s'|s,u)`, `C_o=ln p*(o)`,
`D_s=p(s_0)`, `E_π=ln p(π)` + action habits. Objective at `efe.rs:7-9`:
`G(π)=Στ[KL(qτ(o|π)‖p*(o)) + E H[p(o|s)]]`; `EfeParts { risk, ambiguity,
pragmatic, epistemic, total }`; weighted `g(π)=Στ λ^(τ-1)(w_r·risk+w_a·ambiguity)`.
Action rule at `select.rs:7-15`: `q(π)=softmax(E − γG(π))`; doors `select::select`,
`select_catalog`, `PolicySelector`. Affect: `γ̄`, `γ̂`, `AC=E_γ̂[G]−E_γ̄[G]`,
`γ̄←γ̄ exp(−η·AC)`. C9 loop `engine.rs:736-829`: filter → candidates →
`coupling.step(eta, g, habit_logits)` → select → learner → `CycleWork` → commit.
Types: `EngineConfig` (:484), `EngineSnapshot` (:587), `EngineStep` (:608),
`LearningOutcome`, `LearningStats`, `LearningEvidence`. Doors: `Aimee::{step, act,
belief, snapshot, restore, flush, learn_likelihood, learn_transition, coupling_mut,
reset}` and `facade::{checkpoint_model, restore_model, evaluate_policy,
predict_full, predict_observation}`. There is **no** `active_inference/Emotion/`
directory; `active_inference/Cargo.toml:18` depends on `../Emotion`.

**Emotion.** Modules at `Emotion/src/lib.rs:115-130`:
`adapter, calibration, diagnostics, engine, equilibrium, error, estimation, facade,
linalg, params, records, spectral, sqrt_filter, state, tolerance, transition`.
`EngineState { t, u, m, p, log_likelihood }`; `ModelParams { a, mu, l, m0, p0, u0,
t0, tolerance }`; SDE `dX=(−A(X−μ)+u)dt+L dW`. Doors:
`Engine::{new, with_state, process, process_detailed, process_optional_observation,
process_simultaneous_observations, process_frame, process_batch_atomic, predict,
predict_holding_input, predict_state, predict_schedule, predictive_at_current,
predictive_distribution, predictive_measurement, state, gaussian_state, current_time,
current_input, observation_count, innovation_diagnostics, numerical_diagnostics,
last_innovation}` — `process_detailed` clones then commits atomically
(`engine.rs:425-436`), so on error the engine is unchanged. `SquareRootEngine::{new,
sqrt_covariance, process_detailed, …}`. `calibrate(&ModelParams, &[Record],
&OptimizerConfig) → CalibrationResult { fitted_model, fitted_factors,
log_likelihood, optimizer }`; `standard_errors`, `summary`. Sensors
`observe_with_offset`, `remove_offset`, `WhitenedPair`; diagnostics
`InnovationDiagnostics`, `NumericalDiagnostics`, `sanitize_covariance`.

**Memory.** `LessonMemory` doors (`src/memory/mod.rs`): `open_volatile`,
`open_persistent(_with)`, `now_ns`, `is_persistent`, `is_enabled`, `tick`,
`advance_to`, `sense(_now)`, `record`, `next_trial`, `journal_mut`, `recall`,
`recall_context`, `recall_recent`, `recall_latest`, `review(_as)`, `retention(_at)`,
`forget(_as)`, `replay_into`, `enforce_cap`, `enforce_stage_cap`, `build_semantics`,
`with_stage_cap`, `commit`, `checkpoint`, `stats`, `export_to`, `verify_manifest`.
`MemoryLayers` doors (`layers.rs`): `volatile`, `open`, `facade(_mut)`, `advance_to`,
`sense`, `short_term_push/pop`, `rehearse`, `working_speak/observe/bind/focus/
inhibit`, `executive`, `remember_semantic/episodic`, `recall/review/forget`,
`practice`, `prime`, `condition`, `consolidate`, `commit`, `digest`. `JournalEntry`
kinds: `Review`, `Tombstone`, `RecallExternal`, `OpMarker` with `TombstoneReason`,
`RecallKind`, `OpMarkerKind`. `EpisodeSnapshot`, `EmotionSnapshot`, `EvidenceHeader`,
`TraceStore`, `SensoryBuffer`, `MemoryManifest`, `LessonSemantics::{rebuild, observe,
contingency, cell, procedure}`.

**Meta-cognition (C1–C9 — a different numbering from the active-inference crate's
description; do not conflate them).** `src/meta_cognition/`: C1 `belief.rs::LogBelief`,
C2 `tempo.rs::TempoEstimator`, C3 `estimator.rs::SaturatingEstimator` +
`tensor/` (`AdmittedGain`, `Mps`, `SiteTensor`), C4 `alarm.rs::EProcess`, C5
`detector/mod.rs::Detector` (`ExactMaximum`, `Windowed`), C6
`calibrator.rs::Calibrator`, C7 `teacher.rs::TeacherRecord { z, e, n, timing,
supplies_confidence }`, C8 `affect.rs::Affect` + `telemetry.rs::Telemetry`, C9
`effort.rs::EffortController`. Door: `Engine<const K>::step(StepInput { evidence,
residual, observation, increment, teacher }) → StepOutput { action, telemetry,
operations }`. `TeacherRecord` has exactly five fields — do not add a sixth.

**Text perception.** `SymbolId = u16`, `MAX_SYMBOLS = 65_536`,
`MAX_SAMPLE_BYTES = 64`; `Signal { bytes }` (one field),
`Perceived { symbol, novel, exposures }`; `TextPerception::{perceive, symbol_count,
signal_of, id_of, to_bytes, from_bytes, save, load}`; `SYM1` codec with structural
validation and temp-file atomic save. Framing: one Unicode scalar's UTF-8 bytes;
all decode happens at the channel boundary, never inside this module.

**Runtime today.** `src/main.rs` runs `demo | resume | recall` through `SoulModel`
(`src/lib.rs:231-244`), which owns `world`, `memory`, `semantics`, `rng`, `ticks`,
`evidence`, `emotion`. `UnifiedAgent` is exported at `soul_model::unified::UnifiedAgent`
but is **never constructed by `main.rs` or `SoulModel`**. Making it the lesson host
while keeping the existing `SoulModel` paths green is part of this unification.

**Reports are hints, not truth.** Three stale claims are disproved by source:
the embedded `active_inference/Emotion` copy (does not exist),
"no `SPECS/` directory" (it exists), and "`UnifiedAgent` is the shipped runtime"
(it is not). When a report and source disagree, follow source.

---

## 4. Canonical reward path (resolve the old conflict once)

There was a historical split: the locked design applied reinforcement directly to
habit factor E, while the target topology routes judgement through Emotion first.
**Exactly one path is canonical from now on:**

```
signal_teacher(±1)
  → teacher_signal written to the judged episode (actor=Teacher, enveloped)
  → the same judgement is delivered to the Emotion core as a scalar observation
  → Emotion produces shaped precision (γ̄/γ̂) and a charge change
  → active inference commits with that precision (automatic)
  → at trial boundary metacognition derives the habit delta from the
    Emotion-shaped affect, applies it, and journals OpMarker/Reinforcement
  → active inference's resulting action/telemetry constrains metacognition
```

Rules:

- **Current code is the old path:** `agent.rs::signal_teacher` calls
  `metacognition.plan_reinforcement` and writes factor E directly; it does not
  touch Emotion and does not call `authorize` (permission is `Anyone`). This is the
  single behaviour the unification must change. Insert the Emotion adapter before
  the habit delta so the same `±1` judgement produces the same externally visible
  teaching effect through Emotion-shaped precision. Keep `signal_teacher(comfort)`
  callable by `Anyone` and keep its `f64` return (applied delta).
- The teacher never calls `reinforce`. `reinforce` is supervisor-only; when the
  test harness plays teacher it must go through `signal_teacher` and observe the
  resulting behaviour, not call `reinforce` directly.
- `C` logits, `A/B/D/E` matrices and γ are **provably unchanged by teacher calls**
  except through the Emotion→active-inference→trial-boundary chain. Assert this.
- The existing contract test that expects a habit change after teaching stays
  green; its internal route changes. Do not weaken or delete it. If a test encodes
  the old direct-write path, name it in the PR body and rewrite it to assert the
  canonical path with the same externally visible outcome.
- Divergence probes must show the effect with the teacher OFF: world outcome fixed,
  teacher signal flipped → probe action distribution flips toward the comforted
  action.

---

## 5. Teacher tool schemas — frozen 13

### 5.0 Schema shape

Every entry uses this shape (function-calling / JSON-Schema style, like a
`create_file` tool). `parameters` is always an object with
`additionalProperties: false`. `errors` is the closed set of structured error
codes. All calls are synchronous and enveloped.

```json
{
  "name": "tool_name",
  "description": "plain-language purpose, one sentence",
  "actor": ["teacher", "baby"],
  "parameters": {
    "type": "object",
    "properties": { "...": { "type": "...", "description": "..." } },
    "required": ["..."],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "...": {} } },
  "errors": ["PERMISSION_DENIED", "HALTED", "..."],
  "side_effects": ["... or []"],
  "enveloped": true
}
```

1. `perceive_text` — frame one signal's bytes into a discovered symbol id.

```json
{
  "name": "perceive_text",
  "description": "Turn one channel signal (raw bytes) into a permanent discovered symbol id. No tokenizer, no alphabet.",
  "actor": ["teacher", "baby"],
  "parameters": {
    "type": "object",
    "properties": {
      "bytes": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 255 }, "minItems": 0, "maxItems": 64, "description": "Exactly one signal, as delivered by the channel" },
      "at_ns": { "type": "integer", "minimum": 0, "description": "Optional channel timestamp" }
    },
    "required": ["bytes"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "symbol": { "type": "integer" }, "novel": { "type": "boolean" }, "exposures": { "type": "integer" } } },
  "errors": ["HALTED", "TEXT_CAPACITY", "SAMPLE_TOO_LARGE"],
  "side_effects": ["memory/symbols.sym on commit", "OpMarker when called by Teacher"],
  "enveloped": true
}
```

2. `observe_passive` — perceive a symbol without acting or advancing affect.

```json
{
  "name": "observe_passive",
  "description": "Filter one symbol as a passive observation; no action is selected and the affect loop is not advanced.",
  "actor": ["teacher", "baby"],
  "parameters": {
    "type": "object",
    "properties": {
      "bytes": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 255 }, "minItems": 0, "maxItems": 64, "description": "Exactly one channel signal; perceived before filtering" },
      "at_ns": { "type": "integer", "minimum": 0 }
    },
    "required": ["bytes"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "symbol": { "type": "integer" }, "novel": { "type": "boolean" }, "surprise": { "type": "number" }, "predicted_next": { "type": "integer" }, "correct": { "type": "boolean" } } },
  "errors": ["HALTED", "TEXT_CAPACITY", "BELIEF_DIMENSION"],
  "side_effects": ["stage-2 EP02 episode with FLAG_PASSIVE", "A likelihood evidence only"],
  "enveloped": true
}
```

3. `run_lesson` — one or more active-inference trials with teacher signals attached.

```json
{
  "name": "run_lesson",
  "description": "Run a bounded block of active-inference trials; each step is recorded with full provenance.",
  "actor": ["teacher", "baby", "metacognition", "anyone"],
  "parameters": {
    "type": "object",
    "properties": {
      "steps": {
        "type": "array",
        "maxItems": 256,
        "items": {
          "type": "object",
          "properties": {
            "stage": { "type": "integer", "minimum": 0 },
            "context": { "type": "integer", "minimum": 0 },
            "observation": { "type": "integer", "minimum": 0 },
            "world_outcome": { "type": "integer", "minimum": 0 },
            "teacher_signal": { "type": "integer", "enum": [-1, 0, 1] }
          },
          "required": ["stage", "context", "observation", "world_outcome", "teacher_signal"],
          "additionalProperties": false
        }
      }
    },
    "required": ["steps"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "episode_keys": { "type": "array", "items": { "type": "string" } }, "affect_summary": { "type": "object" }, "trial": { "type": "integer" } } },
  "errors": ["HALTED", "NON_FINITE_TELEMETRY", "CLAMP_SATURATION", "STORE_CORRUPT"],
  "side_effects": ["EP02 episodes", "Emotion-shaped active-inference steps", "evidence update", "journaled reinforcement at trial boundary"],
  "enveloped": true
}
```

4. `signal_teacher` — attach a judgement to the pending step and feed Emotion.

```json
{
  "name": "signal_teacher",
  "description": "Judge one specific action as comfort/neutral/discomfort. The only teacher write into affect; never writes precision or drives directly.",
  "actor": ["teacher", "baby", "metacognition", "anyone"],
  "parameters": {
    "type": "object",
    "properties": {
      "comfort": { "type": "integer", "enum": [-1, 0, 1], "description": "+1 reward, 0 neutral, -1 punishment" },
      "episode_key": { "type": "string", "description": "Optional target episode; defaults to the pending step" }
    },
    "required": ["comfort"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "accepted": { "type": "boolean" }, "op_id": { "type": "integer" } } },
  "errors": ["HALTED", "NO_PENDING_STEP", "UNKNOWN_EPISODE"],
  "side_effects": ["teacher_signal on episode", "Emotion scalar observation → shaped precision", "OpMarker/Teaching"],
  "enveloped": true
}
```

5. `request_probe` — teacher-off probe block with a gate verdict.

```json
{
  "name": "request_probe",
  "description": "Run teacher-off probe steps and compare against the pre-teaching baseline.",
  "actor": ["teacher", "baby", "metacognition", "anyone"],
  "parameters": {
    "type": "object",
    "properties": {
      "count": { "type": "integer", "minimum": 1, "maximum": 256 },
      "stage": { "type": "integer", "minimum": 0 }
    },
    "required": ["count", "stage"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "gate": { "type": "string", "enum": ["pass", "fail"] }, "baseline": { "type": "object" }, "probe": { "type": "object" }, "samples": { "type": "integer" } } },
  "errors": ["HALTED", "NO_BASELINE"],
  "side_effects": ["FLAG_PROBE episodes with teacher_signal=0, actor=Baby, never reinforced"],
  "enveloped": true
}
```

6. `recall_context` — read episodes of one stage+context.

```json
{
  "name": "recall_context",
  "description": "Read-only recall of episodes for a stage and context, oldest first. Journaled as an external recall.",
  "actor": ["teacher", "metacognition"],
  "parameters": {
    "type": "object",
    "properties": {
      "stage": { "type": "integer", "minimum": 0 },
      "context": { "type": "integer", "minimum": 0 },
      "limit": { "type": "integer", "minimum": 1, "maximum": 256 }
    },
    "required": ["stage", "context", "limit"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "episodes": { "type": "array", "items": { "type": "object" } } } },
  "errors": ["HALTED", "STORE_CORRUPT"],
  "side_effects": ["JRN1 RecallExternal entry"],
  "enveloped": true
}
```

7. `recall_by_key` — exact episode lookup.

```json
{
  "name": "recall_by_key",
  "description": "Read-only exact episode lookup by key. Journaled as an external recall.",
  "actor": ["teacher", "metacognition"],
  "parameters": {
    "type": "object",
    "properties": { "key": { "type": "string" } },
    "required": ["key"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "episode": { "type": ["object", "null"] } } },
  "errors": ["HALTED", "STORE_CORRUPT"],
  "side_effects": ["JRN1 RecallExternal entry"],
  "enveloped": true
}
```

8. `memory_health` — read-only diagnostics and digests.

```json
{
  "name": "memory_health",
  "description": "Read-only counts, clock, store presence, clamp events, config digest and evidence digest. No raw matrices or hidden state.",
  "actor": ["anyone"],
  "parameters": { "type": "object", "properties": {}, "additionalProperties": false },
  "returns": { "type": "object", "properties": {
    "counts": { "type": "object" }, "clock_ns": { "type": "integer" },
    "stores": { "type": "object" }, "clamp_events": { "type": "integer" },
    "config_digest": { "type": "string" },
    "evidence_digest": { "type": "object", "properties": { "total_mass": { "type": "number" }, "rows": { "type": "integer" }, "nnz": { "type": "integer" } } }
  } },
  "errors": ["HALTED", "STORE_CORRUPT"],
  "side_effects": [],
  "enveloped": true
}
```

9. `checkpoint` — whole-mind save.

```json
{
  "name": "checkpoint",
  "description": "Save the whole mind: factors, evidence, emotion, snapshot, memory and manifest.",
  "actor": ["teacher", "metacognition"],
  "parameters": {
    "type": "object",
    "properties": {
      "dir": { "type": "string", "description": "Artifact root" },
      "reason": { "type": "string", "maxLength": 256 }
    },
    "required": ["dir"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "checkpoint_id": { "type": "string" }, "artifacts": { "type": "array", "items": { "type": "string" } }, "exact": { "type": "boolean" } } },
  "errors": ["HALTED", "STORE_CORRUPT", "NON_FINITE_TELEMETRY"],
  "side_effects": ["AIWM", "ALPH1", "EMST v2", "ESNP", "MANIFEST", "OpMarker/Checkpoint"],
  "enveloped": true
}
```

10. `resume` — whole-mind restore.

```json
{
  "name": "resume",
  "description": "Reopen a checkpoint; refuses a config mismatch unless explicitly allowed, and never fabricates v2 fields.",
  "actor": ["teacher", "metacognition"],
  "parameters": {
    "type": "object",
    "properties": {
      "dir": { "type": "string" },
      "allow_config_change": { "type": "boolean", "default": false }
    },
    "required": ["dir"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "exact": { "type": "boolean" }, "open_report": { "type": "object" } } },
  "errors": ["HALTED", "STORE_CORRUPT", "CONFIG_MISMATCH", "ARTIFACT_MISSING"],
  "side_effects": ["agent state replaced", "OpMarker/Resume"],
  "enveloped": true
}
```

11. `reinforce` — **supervisor only**.

```json
{
  "name": "reinforce",
  "description": "Apply one metacognition-owned habit delta at a trial boundary. The delta is derived from comfort by the canonical config, never supplied raw. Teacher calls are denied and journaled.",
  "actor": ["metacognition"],
  "parameters": {
    "type": "object",
    "properties": {
      "episode_key": { "type": "string" },
      "comfort": { "type": "integer", "enum": [-1, 0, 1] }
    },
    "required": ["episode_key", "comfort"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "habit_delta_applied": { "type": "number" }, "op_id": { "type": "integer" } } },
  "errors": ["PERMISSION_DENIED", "HALTED", "UNKNOWN_EPISODE"],
  "side_effects": ["habit logit clamped to [-4, +4]", "JRN1 OpMarker/Reinforcement caused_by episode"],
  "enveloped": true
}
```

12. `forget` — **supervisor only**.

```json
{
  "name": "forget",
  "description": "Tombstone one episode with actor and reason. Reads exclude it; audit still lists it.",
  "actor": ["metacognition"],
  "parameters": {
    "type": "object",
    "properties": {
      "key": { "type": "string" },
      "reason": { "type": "string", "enum": ["User", "Cap", "TeacherRequest"] }
    },
    "required": ["key", "reason"],
    "additionalProperties": false
  },
  "returns": { "type": "object", "properties": { "tombstoned": { "type": "boolean" }, "op_id": { "type": "integer" } } },
  "errors": ["PERMISSION_DENIED", "HALTED", "UNKNOWN_EPISODE"],
  "side_effects": ["JRN1 Tombstone entry", "episode excluded from all reads"],
  "enveloped": true
}
```

13. `replay` — **supervisor only**.

```json
{
  "name": "replay",
  "description": "Re-experience the configured stage's bounded episode block; mutates the world model and review counters, journaled.",
  "actor": ["metacognition"],
  "parameters": { "type": "object", "properties": {}, "additionalProperties": false },
  "returns": { "type": "object", "properties": { "replayed": { "type": "integer" }, "op_id": { "type": "integer" } } },
  "errors": ["PERMISSION_DENIED", "HALTED", "STORE_CORRUPT"],
  "side_effects": ["world-model and review-counter mutation", "JRN1 OpMarker/Replay"],
  "enveloped": true
}
```

### 5.1 Permission matrix (enforced in code, not by prompt)

| Group | Tools |
|---|---|
| Any actor | `run_lesson`, `signal_teacher`, `request_probe`, `memory_health` |
| Teacher or Baby | `perceive_text`, `observe_passive` |
| Teacher or Supervisor | `recall_context`, `recall_by_key`, `checkpoint`, `resume` |
| Supervisor only | `reinforce`, `forget`, `replay` |

A denied call returns `PERMISSION_DENIED` **and** journals the attempt. Never panic.

### 5.2 Standard error object

```json
{
  "error": {
    "code": "PERMISSION_DENIED",
    "message": "actor Teacher may not call reinforce",
    "op_id": 42,
    "actor": "Teacher",
    "operation": "reinforce",
    "cause": null
  }
}
```

The dispatch layer maps the existing internal codes to these external codes:
`agent.permission` → `PERMISSION_DENIED`, `agent.unknown_tool` → `UNKNOWN_TOOL`,
`agent.halt.corruption` → `STORE_CORRUPT`, `agent.halt.clamp_burst` →
`CLAMP_SATURATION`, `agent.halt.non_finite` → `NON_FINITE_TELEMETRY`,
`agent.text_capacity` → `TEXT_CAPACITY`, `agent.config_mismatch` →
`CONFIG_MISMATCH`. Never leak a raw Rust error string to the teacher.

**There is no JSON schema generator and no `serde` dependency in this repo.** Do
not add one. Check in a hand-authored `src/unified/tool-catalog.json` containing
the 13 schemas above, and add a test that parses it with a tiny local reader (or
compares it as text) against `TOOL_NAMES`, `permission_of` and `effect_of`. It is
the future teacher's training target; drift is a failure.

### 5.3 Handover exception

After the handover latch closes (teacher-confirmed ≥90% accuracy), metacognition
gains a direct channel to the teacher for the **same 13 schemas**; no new tool names
appear. Journal the latch transition as a marker.

### 5.4 Dispatch mapping — schema to today's Rust API

The schemas are the **external contract**. They are not the current Rust
signatures. Build one dispatch function that parses the JSON arguments, calls
`UnifiedAgent::authorize(actor, tool)` first, then maps to these existing doors
(source: `src/unified/agent.rs`). Do not ask the teacher to call Rust directly.

| Tool schema | Current Rust door | Adaptation needed |
|---|---|---|
| `perceive_text` | `perceive_text(&[u8], Actor) -> Percept` | none; bytes pass through |
| `observe_passive` | `observe_passive(&[u8], Actor) -> Percept` | none; returns symbol + surprise via `Percept` |
| `run_lesson` | `run_lesson(stage, trials, steps)` / `run_lesson_with(...)` | use the `_with` form to attach per-step `teacher_signal` |
| `signal_teacher` | `signal_teacher(i16, &StepReport) -> f64` | resolve `episode_key`/pending step to `StepReport` |
| `request_probe` | `request_probe(stage: u8, count: u32, Actor) -> ProbeBlock` | none |
| `recall_context` | `recall_context(...)`, `recall_latest`, `recall_recent` | none |
| `recall_by_key` | `recall_by_key(&[u8], Actor) -> Option<Episode>` | decode the hex/base64 key to bytes |
| `memory_health` | `memory_health(Actor) -> HealthReport` | add evidence/config digests to the report |
| `checkpoint` | `checkpoint(&Path, Actor) -> UnifiedCheckpoint` | none |
| `resume` | `resume(...)`, `resume_report(Actor) -> bool` | honour `allow_config_change`, return `open_report` |
| `reinforce` | `reinforce(&[u8], i16, Actor) -> f64` | resolve key, pass `comfort`; delta from `UnifiedConfig::reinforcement_for` (±0.25, clamp ±4) |
| `forget` | `forget(&[u8], Actor) -> bool` | today it hardwires `TombstoneReason::User`; journal the schema's `reason` in the `OpMarker` detail and state in the PR body that the tombstone enum is unchanged |
| `replay` | `replay(Actor) -> usize` | none; it replays every live episode |

All 13 already exist behind `authorize`; the missing piece is the schema-level
dispatch plus the JSON catalog. Verify against `TOOL_NAMES`, `permission_of` and
`effect_of` in `src/unified/metacognition.rs` before writing any adapter.

---

## 6. What to build (file-by-file, in this order)

Base every phase on the latest branch tip. One phase = one commit (or one PR if the
cloud workflow requires it). Never merge your own PR.

1. **Canonical config + ownership skeleton**
   - `src/unified/config.rs`: `UnifiedConfig` with §3.7 defaults, pinned by test.
   - `src/unified/agent.rs`: `UnifiedAgent` owning model, evidence, config, memory,
     counters, RNGs. **No `Engine` or `Learner` fields.**
   - Engine-per-run / learner-per-call construction with evidence export/import.

2. **Closed automatic core adapter**
   - `src/unified/automatic.rs`: internal-only bridge from `signal_teacher` to the
     Emotion core and from Emotion-shaped precision into `Engine::step`.
   - No public tool names. This is the implementation of §4.
   - Keep `Emotion/**` and algorithm files untouched; compose public doors only.

3. **Passive text path**
   - Additive `passive_text_model` preset in `active_inference/src/model/presets.rs`.
   - `perceive_text` + `observe_passive`; stage-2 `EP02` with `FLAG_PASSIVE`;
     affect loop NOT advanced (assert coupling-snapshot equality).

4. **Checkpoint v2**
   - `EMST` v2 (38 f64 payload, v1 readable, `exact=false` legacy),
     `ESNP` v1, `SoulCheckpoint` v2, normative restore order, config-equality refusal.

5. **Provenance memory**
   - `EP02` writer, `JRN1` journal, manifest `epoch`/`next_trial`, derived semantics
     fold over episodes. Tombstones excluded from reads but auditable.

6. **Reward/probe path**
   - Canonical §4 route; divergence probes; probe gate; reinforcement journaled with
     causation. Do not weaken the existing habit-contract test.

7. **Metacognition + tool schemas**
   - `OpEnvelope` emission, permission table, the 13 schemas in §5, handover latch.
   - Wire the halt conditions that exist but are currently **defined and unit-tested
     yet never called from `agent.rs`/`checkpoint.rs`**: `halt_corruption(store,
     detail)` on every open/restore failure and `check_clamp_burst(events)` at trial
     boundaries. `check_finite` is already wired; keep it.
   - Check in the hand-authored `src/unified/tool-catalog.json` (§5.2) and the
     schema snapshot test. No new dependency.
   - `TOOL_NAMES`, `permission_of`, `effect_of`, `FORBIDDEN_TOOLS`,
     `AgentError::Permission`, `AgentError::UnknownTool` already exist — reuse them,
     never redefine them.

8. **Registration**
   - Wire the module exports in `src/lib.rs`. `SoulModel` behaviour stays green.

Permitted edits: `src/unified/**`, `src/lib.rs`, `src/memory/**` (EP02/JRN1/manifest/
fold per spec), `active_inference/src/model/presets.rs` (additive),
`active_inference/src/lib.rs` (re-export only), new tests under `tests/`, and the
generated tool catalog. Anything else requires stopping and reporting a blocker.

---

## 7. End-to-end test — you are the teacher

Write a new `tests/teacher_end_to_end.rs`. It must use **only** the §5 tool schemas
through one dispatch function (e.g. `dispatch(tool_name, json_args) -> json_result`).
No direct Rust calls into `Engine`, `Learner`, `EmotionEngine`, `LessonMemory`, or
`UnifiedAgent` fields from the teacher test. If a tool call is needed, call the tool.

Sequence (the full curriculum):

1. **Health** — `memory_health()` returns store presence, clock, digests. No raw
   state. Assert `evidence_digest` has no matrix payload.
2. **Frame symbols** — `perceive_text` on `b"ball"` bytes per scalar, then `ball`
   again, then `cup`. Assert stable ids, `novel` only on first sight, exposures rise.
3. **Passive diary** — `observe_passive` over `ball ball cup ball …`. Assert surprise
   falls on repeats, spikes on first `cup`, predicted-next accuracy > chance, and
   the affect digest is identical before/after (affect untouched).
4. **Teach one action** — `run_lesson` with a step whose `teacher_signal=+1`, then
   `signal_teacher(+1)`. Assert `teacher_signal` on the episode and an
   `OpMarker/Teaching` with actor=Teacher. Assert `C/A/B/D/E` and γ unchanged
   except via the Emotion route (compare digests before/after the tool call).
5. **Divergence block** — same world outcome, flip `teacher_signal` to `-1` for a
   different action. `request_probe(64)` with teacher OFF. Assert the probe
   distribution flips toward the comforted action.
6. **Permission gate** — call `reinforce`, `forget`, `replay` as Teacher. Assert
   `PERMISSION_DENIED` for each and a journaled attempt for each.
7. **Memory placement** — teach a fact, a skill, an event, a temporary item and a
   current task. Assert each is retrievable from its named layer via `recall_*`
   after `checkpoint` → `resume`.
8. **Whole-mind exactness** — `checkpoint`, run more steps, `resume`, continue;
   assert equality of actions, beliefs (bitwise), precisions, counters and env
   outcomes under the same seed with an uninterrupted run.
9. **Corruption** — corrupt each artifact in turn; `resume` fails naming that store.
10. **Handover** — drive teacher-confirmed accuracy to ≥90%; assert single latched
    marker and that teacher↔metacognition was closed before it.
11. **Schema snapshot test** — assert the 13 names, permission matrix and parameter
    keys verbatim against a checked-in JSON file. This is the future teacher's
    training target; it must not drift.

Also run and report (in CI, not by weakening tests):
`cargo fmt --check`; `cargo clippy -D warnings` on touched packages;
`cargo test --package soul-model`; `cargo test --package active-inference`;
`cargo test --manifest-path Emotion/Cargo.toml`;
`cargo test --manifest-path memory/Cargo.toml`;
`cargo test --manifest-path Perception/Text/Cargo.toml`.
Every gate must pass. Existing tests that encode the old direct-write path are
rewritten to assert the canonical path with the same external outcome, and named
in the PR body.

### 7.1 Temporary local Rust toolchain from npm

If the sandbox blocks `rustup`, apt, or a system Rust install, **do not install
into the repo and do not add Cargo dependencies**. npm is allowed. Download these
exact prebuilt Linux x64 packages with `npm pack` (or `npm install` into a scratch
prefix) and assemble the toolchain **only under `/tmp/rust-toolchain`**:

| Binary | npm package | Package version | Binary must report |
|---|---|---|---|
| `rustc` | `@toolchain-bin/rustc-1.99.0-x86_64-unknown-linux-gnu` | `1.99.0` | `rustc 1.99.0` |
| stdlib | `@toolchain-bin/rust-std-1.99.0-x86_64-unknown-linux-gnu` | `1.99.0-1` | used by `rustc`/`cargo` |
| `cargo` | `@toolchain-bin/cargo-1.99.0-x86_64-unknown-linux-gnu` | `0.100.0` | `cargo 1.99.0` |
| `rustfmt` | `@toolchain-bin/rustfmt-1.99.0-x86_64-unknown-linux-gnu` | `1.10.0` | `rustfmt 1.10.0` |
| `clippy` | `@toolchain-bin/clippy-1.99.0-x86_64-unknown-linux-gnu` | `0.1.99` | `clippy 0.1.99` |

Do **not** use the generic `rust`/`rustup` npm installers here — they do not pin
these versions. Extract the tarballs into the normal Rust toolchain layout under
`/tmp/rust-toolchain` (`bin/`, `lib/rustlib/`, `libexec/` as applicable). Then run:

```bash
export PATH=/tmp/rust-toolchain/bin:$PATH
export CARGO_HOME=/tmp/rust-toolchain/cargo
export RUSTUP_HOME=/tmp/rust-toolchain/rustup

rustc --version          # rustc 1.99.0 (...)
cargo --version          # cargo 1.99.0 (...)
rustfmt --version        # rustfmt 1.10.0 (...)
cargo clippy --version   # clippy 0.1.99 (...)
```

The `cargo` npm **package** version is `0.100.0`, but the `cargo` **binary**
must report `1.99.0` — do not treat that as a mismatch. If any version check
fails, stop and report the exact error in the PR body; do not silently use a
different toolchain.

Use this temporary toolchain to run the §7 gates locally. If assembly is not
possible in the sandbox, say exactly why in the PR body and let GitHub Actions
verify — the tests remain mandatory. Never commit the toolchain, tarballs, or
`/tmp/rust-toolchain` paths into the repository.

### 7.2 GitHub Actions verification (required)

Add `.github/workflows/unified-ci.yml` in the implementation branch. It must:

- Run on `push` and `pull_request` for `main` and all feature branches.
- Use `ubuntu-latest`.
- Install Rust `1.99.0` with components `rustfmt` and `clippy` (e.g.
  `dtolnay/rust-toolchain@master` with `toolchain: 1.99.0` and
  `components: rustfmt, clippy`).
- Assert the exact binary versions shown in §7.1 before running gates.
- Run every §7 gate, including all five manifest-scoped test commands and the
  `fmt`/`clippy -D warnings` checks.
- Fail the job on any gate failure; no `continue-on-error` for these gates.
- Keep the workflow dependency-free at the Cargo level — this is CI tooling,
  not a new Rust dependency.

The PR body must paste the CI run link and confirm the four version lines. CI
is the authority even when the temporary local toolchain succeeds.

---

## 8. Execution protocol (git / cloud)

1. Read `SPECS/UNIFIED_DESIGN.md`, `SPECS/INTERCONNECTION.md`,
   `SPECS/PROMPT_UNIFIED_INTEGRATION.md`, `SPECS/TEXT_PERCEPTION.md`, and the three
   files in `REPORT/` before editing. They are the evidence base.
2. Create a new branch from current `main` (name it however your environment
   requires, e.g. `feat/unified-teacher-tools`). Do not commit to `main`.
3. Implement §6 in order. Commit per phase with a plain message.
4. Run §7. Use §7.1 for the temporary npm toolchain when the agent sandbox has no
   Rust toolchain; add the §7.2 workflow in the same branch. Fix failures on the
   branch. Do not merge your own PR.
5. Push the branch and open **one PR** titled
   `feat(unified): one child system with teacher tool schemas`, base `main`, with
   the §9 checklist filled in, the four toolchain version lines, and the CI link.
6. If the temporary toolchain cannot be assembled, say exactly why in the PR body
   and let CI verify — tests are still required, not optional.

---

## 9. Definition of done (paste into the PR body, filled)

- [ ] §3.8 reachability table filled for every component, no blank rows.
- [ ] All 13 tool schemas present, frozen names, valid JSON Schema, checked-in catalog.
- [ ] Permission matrix enforced in code; denied teacher calls journaled.
- [ ] No forbidden tool names exist (§2.1 list).
- [ ] Closed automatic core has no teacher tool; `C/A/B/D/E` and γ provably not
      directly teacher-writable.
- [ ] One canonical reward path (§4); no parallel habit path; existing contract test
      green through the new route.
- [ ] Passive diary, checkpoint exactness, corruption, provenance, divergence probe,
      placement, handover all pass in `tests/teacher_end_to_end.rs` using tools only.
- [ ] `Emotion/**` and the active-inference algorithm files were not edited.
- [ ] No new dependencies.
- [ ] `.github/workflows/unified-ci.yml` exists, pins Rust 1.99.0 with rustfmt
      1.10.0 and clippy 0.1.99, asserts the four version lines, and is green.
- [ ] fmt / clippy / all crate tests green in CI; local temporary toolchain result
      or exact blocker recorded in the PR body.
- [ ] Ownership rule holds: no stored `Engine`/`Learner` fields in `UnifiedAgent`.
- [ ] Deviations and blockers listed explicitly with file/symbol and reason.

---

## 10. Source index (for verification, not for re-derivation)

| Topic | File |
|---|---|
| Locked design D1–D6, config, memory, reward, checkpoint, tools | `SPECS/UNIFIED_DESIGN.md` |
| Target topology, prerequisite, gates | `SPECS/INTERCONNECTION.md` |
| Prior complete-map prompt | `SPECS/PROMPT_UNIFIED_INTEGRATION.md` |
| Text invariants and API | `SPECS/TEXT_PERCEPTION.md` |
| Emotion component inventory and candidate tools | `REPORT/EMOTION_INVENTORY.md` |
| Active-inference component inventory and candidate tools | `REPORT/ACTIVE_INFERENCE_INVENTORY.md` |
| Memory inventory and candidate tools | `REPORT/memory-inventory.md` |
| Unified overview diagram | `DIAGRAMS/agi-system.html`, `DIAGRAMS/agi-system.png` |
| Single Emotion core proof | `active_inference/Cargo.toml`, `active_inference/src/emotion_coupling.rs`, `active_inference/src/lib.rs` |
| Runtime ownership | `src/unified/agent.rs`, `src/unified/checkpoint.rs` |
| Frozen tool surface | `src/unified/metacognition.rs` |
| C1–C9 engine and teacher interface | `src/meta_cognition/engine.rs`, `src/meta_cognition/teacher.rs` |
| Memory door | `src/memory/layers.rs` |

End of prompt. Execute it as written.
