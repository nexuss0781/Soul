# HARTNESS unified-runtime follow-up — final implementation audit

**Date:** 2026-12-18
**Branch:** `arena/33c02dc1-soul` (branched from merged PR #53, `db9174d`)
**Scope:** C1–C9 interconnect, five-field teacher records, MemoryLayers placement, action gate, handover latch, checkpoint/resume, recall-before-step parity, and production host selection.
**Validation policy:** no local builds or tests were run. `git diff --check` was run; GitHub Actions formatting, lint, and test workflows are the code validation authority.
**Surface/dependency constraints:** all 13 teacher tool names/schemas remain frozen; no new dependency; no edits to `Emotion/`, active-inference algorithm files, or metacognition math files.

---

## 1. Final verdict

The seven requested HARTNESS breaks are integrated through `UnifiedAgent`, and the two previously open follow-ups are closed: the production CLI now uses `UnifiedAgent`, and its simulated teacher judgements enter the same Emotion-first path as the teacher tool adapter. C1–C9 state persists across lesson/probe operations and is reconstructed from journaled input frames on resume. The single production checkpoint contains the model, learner evidence, Emotion state, episode snapshot, config, lesson notebook, symbols, and all four MemoryLayers stores.

`SoulModel` remains a source-compatible library API for existing Lesson L callers and contract tests. It is no longer the executable host or a teacher-tool host; its historical simulated feedback semantics are explicitly scoped to that compatibility API. The production CLI and frozen tool dispatcher share `UnifiedAgent`.

| Finding | Final state | Evidence in source/tests |
|---|---|---|
| C1–C9 was unwired | Connected to active-inference lesson, probe, and explicit-step flows; replayable input frames are journaled and restored | `src/interconnect/mod.rs`; `UnifiedAgent::feed_interconnect`; `interconnect_step_wakes_metacognition_and_resumes_from_its_journal` |
| Teacher signal did not create a C7 record | Adapter creates the exact five-field `TeacherRecord`; records are consumed by the same C1–C9 epoch | `unified::automatic::teacher_judgement_to_record`; `teacher_signal_produces_teacher_record` |
| Placement was absent/incomplete | All five placement kinds route through `MemoryLayers` and have readback appropriate to each layer | `src/unified/placement.rs`; `src/memory/layers.rs`; placement checkpoint/resume assertions |
| Action gate absent | Invalid AI, Emotion, or metacognitive proposals are refused before the proposed step is committed | `action_gate_open`; `AgentError::ActionGated`; journaled refusal path |
| Handover absent | Rolling latest 64 non-neutral predictions; latch at 58 correct; transition/sample journaled and restored | `Metacognition::observe_handover_prediction`; threshold unit test; restore from journal |
| Layer stores omitted from checkpoint | `MemoryLayers::export_to` writes a detached checkpoint image; resume reopens the four native stores | `UnifiedAgent::checkpoint` / `resume`; checkpoint/resume placement test |
| Recall did not shape the next step | Latest same-context lesson is recalled before `Engine::step`, then M-14 precision modulation is applied | `prepare_step_inputs_raw`; `lesson_recall_is_attached_before_the_next_same_context_step` |
| Two production hosts / split CLI path | CLI `demo`, `resume`, and `recall` all use `UnifiedAgent`; `SoulModel` is compatibility-only | `src/main.rs`; crate/type documentation; CI demo-then-resume workflow |
| Outcome/teacher conflation in the CLI | CLI simulation labels its feedback source explicitly and passes it through the Emotion-first teacher adapter; no separate CLI-side factor-E path | `src/main.rs`; `UnifiedAgent::signal_teacher` |

There are **no unresolved implementation breaks** in the accepted scope below. Decisions D-1 through D-4 are recorded in this file and `SPECS/INTERCONNECTION.md`.

---

## 2. Locked decisions and boundaries

- **D-1 — one production host:** `UnifiedAgent` is the single executable and teacher-tool host. `SoulModel` stays source-compatible so its existing public Lesson L behavior and tests are not deleted or weakened; it is not used by the CLI and is not an alternate tool endpoint.
- **D-2 — reward path:** select Emotion-first with bounded habit-E reinforcement downstream. A judgment shapes Emotion, then the resulting comfort signal may update E; teachers still cannot write A/B/C/D/E, precision, or raw habit values.
- **D-3 — placement:** typed host placement writes go only through `MemoryLayers`. The external JSON catalog stays at the frozen 13 names and gains no schema fields. This is the authorized integration boundary, not an open implementation defect.
- **D-4 — handover:** a sample is a non-neutral teacher-labelled C1–C9 prediction; `reported_confidence >= 0.5` predicts true. Use the rolling latest 64 samples, latch at 58 correct, and journal the transition once.
- **No dependency/pillar changes:** handwritten journal-frame encoding is used. `Emotion/`, active-inference algorithm files, and metacognition math remain untouched.

The frozen JSON surface remains exactly: `perceive_text`, `observe_passive`, `run_lesson`, `signal_teacher`, `request_probe`, `recall_context`, `recall_by_key`, `memory_health`, `checkpoint`, `resume`, `reinforce`, `forget`, `replay`.

---

## 3. Runtime and causal flow

Production path:

```text
CLI / frozen tool dispatcher
              │
              ▼
       UnifiedAgent (owner)
        ├─ teacher judgement → Emotion adapter → shaped affect → bounded E update
        ├─ active-inference step → C1–C9 adapter → gate / telemetry / effort
        ├─ recall-before-step → precision modulation → next active-inference step
        ├─ placement door → MemoryLayers (all writes and readback)
        └─ whole-mind checkpoint + journal-replayed C1–C9 state
```

`src/main.rs` now opens or resumes `UnifiedAgent` for all three CLI commands. Its demonstration teacher is explicitly a deterministic toy simulation that judges the observed consequence; it calls `run_lesson_with`, so that signal takes the production Emotion-first path rather than directly modifying the model. Real external teacher use remains through the same 13 tool schemas.

`SoulModel` and `PracticeOptions` remain available to avoid breaking existing integrations. Their historical Lesson L field semantics are scoped to that compatibility API; no production command or teacher tool dispatches through them.

---

## 4. C1–C9 continuity and checkpoint lifecycle

`InterconnectFrame` is a compact, versioned journal record containing the exact four-bin log-evidence vector, residual, observation, precision increment, and optional five-field teacher record. Floating-point values are stored by their bit patterns, not rounded decimal renderings.

Each C1–C9 step appends its input frame to the lesson journal. `UnifiedAgent::assemble` parses frames in journal order, reconstructs the engine by replay, and restores the supervisor's engine-step and teacher-record counters. Therefore state is continuous across lesson, probe, and explicit-step calls, and a whole-mind checkpoint resumes the same C1–C9 trajectory without adding a separate state file or dependency. Invalid frame versions or malformed frames fail restore closed.

The active-inference `Engine`/`Learner` ownership rule is unchanged: they are still operation-scoped borrows. Only serializable input evidence is retained.

---

## 5. Placement behavior

All kinds use `MemoryLayers`:

| Kind | Layer | Readback |
|---|---|---|
| Fact | semantic | stored value |
| Skill | procedural | exact little-endian `f64` bits of current practice strength |
| Event | episodic | stored value |
| Temporary | short-term | newest matching key's value, without consuming the queue |
| CurrentTask | phonological working memory | newest matching key's value, without consuming the item |

The typed host door is deliberately separate from the frozen JSON tool contract. Checkpoint tests cover persistence and readback of all five types.

---

## 6. Action gate and handover

The action gate validates the proposed AI action distribution and G values, Emotion precision/valence/charge, and C1–C9 confidence/effort before committing the proposed lesson step. Refusals are journaled and returned as a typed `ActionGated` error. Existing tool permissions continue to govern non-action operations; the gate does not replace the supervisor.

Handover uses the latest 64 non-neutral labels and the locked 58/64 threshold. Samples and the one-time transition marker are journaled; resume rebuilds the rolling window and latch from that journal. Neutral judgments do not count toward either the denominator or prediction.

---

## 7. Whole-mind persistence and recall-before-step

The unified checkpoint writes factors (`AIWM`), evidence (`ALPH1`), Emotion state (`EMST`), active episode snapshot (`ESNP`), canonical config, memory episodes/journal/manifest/optional traces, symbols when present, and `layers/memory.smem`, `.stmem`, `.wmem`, `.ltm`. Layer export is detached from the currently running owner so a checkpoint can be reopened without a stale sensory-store lock. In-place resume parks and restores the layer handle on failure.

Before each lesson step, `UnifiedAgent` recalls the latest same-context episode and applies the configured M-14 exponential precision modulation with gain `0.1`; the recalled episode key is attached to the resulting record. The same route is used for normal lesson and probe step preparation.

---

## 8. Test and CI coverage

The changed/retained tests cover the frozen teacher surface, five-field teacher records, all five placement kinds and checkpoint readback, action gating, handover threshold/latch, interconnect activation and journal replay, same-context recall-before-step, exact checkpoint resume, and the existing `SoulModel` memory contract. No test was removed or weakened.

The repository CI remains authoritative. The latest branch push must pass both `unified-teacher-tools` and `unified-model-ci`, including the CLI `demo` → `resume` continuation proof. Local validation is limited to formatting and `git diff --check`, per the standing constraint.

---

## 9. Closure register

| Risk | Status | Closure |
|---|---|---|
| Two production hosts diverge | **Closed** | CLI and JSON host now both use `UnifiedAgent`; legacy library API is explicitly non-host compatibility surface |
| CLI teacher reward path diverges | **Closed** | Demo judgement uses `run_lesson_with` and the Emotion-first adapter |
| C1–C9 resets at operation boundaries | **Closed** | Agent-owned adapter persists across calls; input frames are journaled and replayed on restore |
| MemoryLayers state lost at checkpoint | **Closed** | Detached full layer export, all-kind readback after resume |
| Placement values not recallable | **Closed** | Non-destructive readback covers semantic, procedural-strength, episodic, short-term, and working-memory values |
| Action gate absent | **Closed** | Gate is enforced before each proposed lesson action; tool permissions remain independently enforced |
| Handover lost on restore | **Closed** | Latest-window samples and latch are reconstructed from journal markers |
| Recall not used by next decision | **Closed** | Recall and modulation occur before active-inference step |

**Implementation status:** complete for the authorized scope. No schema change, new dependency, pillar algorithm edit, local test run, or test weakening was made.
