# Full interconnection — target topology

Status: **specification, not yet implemented.** This describes the single system
the child is meant to become, drawn from the subsystems already built.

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

## Components to add in code

| New piece | Responsibility |
|---|---|
| `src/interconnect/` adapter | one owned bridge: `UnifiedAgent` step → `meta_cognition::Engine::step(StepInput)` |
| teacher judge adapter | converts the callback's `±1` into a `TeacherRecord` (C7) for the metacognition engine |
| memory placement router | maps teacher-declared kinds to the named `MemoryLayers` door |
| metacognition action gate | refuses a proposed action/tool unless active inference + Emotion allow it |
| handover gate | latched only when teacher confirms ≥90% correct metacognition predictions |

## Decisions to confirm before code

- The locked design routes reward as teacher → `metacognition` → habit delta on
  factor E. The topology above routes reward through **Emotion** first. Code must
  not silently do both. Choose: (a) keep habit E and add Emotion shaping, or
  (b) change the locked reward path to Emotion-first and update `UNIFIED_DESIGN.md`.
- Whether the teacher's placement router may write to semantic/procedural stores
  directly, or only through `MemoryLayers` (recommended: only through the door).

## Acceptance gates (when implemented)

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
