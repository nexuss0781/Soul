# Full interconnection — implemented topology

Status: **implemented and CI-verified on the unified runtime.** The CLI and the
frozen teacher-tool surface both use `UnifiedAgent`; C1–C9 state is carried across
operations and rebuilt from journaled input frames on checkpoint resume. The
legacy `SoulModel` API remains source-compatible for existing Lesson L callers,
but it is not an executable host or teacher-tool path.

## Prerequisite check (cleared)

There is no duplicate Emotion engine. `active_inference/Cargo.toml:18` depends on
`Emotion/` directly; `active_inference/src/emotion_coupling.rs:26` imports
`emotion_engine::Engine` as `ContinuousEngine`; `active_inference/src/lib.rs:276`
re-exports it as `continuous`. `active_inference/src/affect.rs::Affect` is the
**discrete precision bridge** (γ̄, γ̂, valence = ln γ̄), not a second engine.
`src/memory/emotion.rs::EmotionSnapshot` stores that same `EngineState`.
No unification work is required before interconnection.

## The one causal chain

```
TEACHER (external LLM, not architecture)
   ├── judges one specific action ──► EMOTION (core) ──► ACTIVE INFERENCE (automatic)
   ├── places knowledge ─────────────► MEMORY HIERARCHY
   └── (later, after handover) ──────► META-COGNITION

ACTIVE INFERENCE ──constrains/shapes──► META-COGNITION actions
META-COGNITION (later) ──learns──────► where to put knowledge in memory
```

1. **Teacher is external.** It manipulates the architecture only through the
   13 frozen tool names. It does not become a module.
2. **Active inference is automatic.** The teacher never writes A/B/C/D/E or γ.
   It runs perceive → plan → score G → select → act → learn by itself.
3. **Reward/punishment goes through Emotion.** Judging a specific action changes
   the affective state; Emotion shapes the precision with which active inference
   minimises free energy.
4. **Meta-cognition is downstream.** Its proposed actions are shaped by active
   inference; the teacher does not interface with it until the handover gate.
5. **Knowledge is made unforgettable by placement, not corpus size.** The teacher
   writes to the named layer; later metacognition learns placement itself.

## Memory placement (teacher now, metacognition later)

| What is taught | Where it is persisted |
|---|---|
| facts | semantic memory |
| skills | procedural memory |
| events | episodic / lesson memory |
| temporary items | short-term memory |
| current task | working memory |

## Integrated components

| Component | Implementation responsibility and status |
|---|---|
| `src/interconnect/` adapter | **Implemented:** maps active-inference steps to C1–C9 frames; exact input frames are journaled and replayed on restore |
| teacher judge adapter | **Implemented:** converts the callback's `±1` into the exact five-field `TeacherRecord` and routes it through C7 |
| memory placement router | **Implemented:** maps all five typed placement kinds through `MemoryLayers`; no JSON tool/schema was added |
| metacognition action gate | **Implemented:** rejects invalid AI, Emotion, or C1–C9 action proposals before a step is committed; supervisor permissions remain separate |
| handover gate | **Implemented:** rolling 64 non-neutral predictions, latch at 58 correct, one journaled transition restored from the journal |
| production host | **Implemented:** CLI and teacher dispatch share `UnifiedAgent`; `SoulModel` remains a compatibility library API, not an executable host |

## Locked implementation decisions

- **D-2:** select (a). A non-neutral teacher judgement enters the Emotion adapter
  first; the shaped result then supplies the bounded habit-E reinforcement. The
  teacher cannot write A/B/C/D/E or precision directly.
- **D-3:** placement writes go only through `MemoryLayers`. The five-kind typed
  host door is implemented without changing the frozen 13 JSON tool schemas.
- **D-1:** `UnifiedAgent` is the only production host. The CLI uses its lesson,
  feedback, memory, and checkpoint paths. `SoulModel` remains source-compatible
  for existing Lesson L library callers and tests, not as a second executable or
  teacher host.
- **D-4:** handover evaluates the rolling latest 64 non-neutral, teacher-labelled
  C1–C9 predictions, with C6 confidence `>= 0.5` predicting true; it latches at
  58 correct and journals/restores the transition.

## Verified acceptance gates

1. `Emotion` remains a single core; no new continuous engine is introduced.
2. No teacher call can write C, γ, precision or raw habit values — tested.
3. Every subsystem API is reachable from one runtime; the 13 tools remain frozen.
4. Active inference still minimises G under Emotion-shaped precision; probe gate
   unchanged.
5. Knowledge written by the teacher is retrievable from the layer it named after
   checkpoint/resume.
6. Metacognition's proposed actions are checked by the gate before any effect.
7. Handover is a single latched transition with a journaled marker.
8. Formatting/lint clean; CI green on the PR. No local builds or tests.
