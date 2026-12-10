# Prompt 2 of 3 — Active Inference: study and inventory for unified integration

Copy this whole file as the prompt.

---

You are studying **one subsystem only** in the `Soul` repository:
**Active Inference (AIMEE)**.
This is a READ-ONLY study. Do not modify any code. Do not build a design.
Do not run long builds or test suites. Read the code and report what exists.

## Why you are studying this

Later, the user will gather three inventories (Emotion, Active Inference,
Memory) and design **one unified model** connecting all three pillars, wrapped
by a metacognition component that sees every operation. A fine-tuned 135M
transformer will then act as teacher, calling a **clean, simple tool schema**
exposed by that unified model; it will teach both factual content and the
baby's own internal operations, rewarding and punishing through Emotion.

Your inventory is the input to that design. It must therefore be **exact about
what exists today**, not imaginative about what could exist.

## Study these files first

- `active_inference/src/facade.rs` — the `Aimee` / `AimeeConfig` public wrapper.
- `active_inference/src/engine.rs` — `Engine`, `EmotionAgent`, `EngineStep`,
  `EngineSnapshot`, `ActionRule`, the Algorithm-1 `step()` loop.
- `active_inference/src/perceive.rs` — `filter_step`, `filter_initial_step`,
  `OnlineFilter`, `FilterStep`.
- `active_inference/src/predict.rs` — `predict_step`, `predict_observation(s)`,
  policy roll-out, support pruning.
- `active_inference/src/candidates.rs`, `efe.rs`, `select.rs` — candidate
  generation, expected free energy, policy selection.
- `active_inference/src/learn.rs` — `Learner`, Dirichlet updates, deferred
  learning, `flush`, evidence export/restore, `LearningStats`.
- `active_inference/src/evidence.rs`, `model/dirichlet.rs` — evidence counts.
- `active_inference/src/affect.rs`, `emotion_coupling.rs` — the Emotion seam
  (inventory the interface only; the Emotion internals are Prompt 1's job).
- `active_inference/src/work.rs` — deterministic work accounting.
- `active_inference/src/model/` — `types.rs` (`Observation = usize`),
  `factored.rs` / `FactoredSpace`, `factor_a.rs` … `factor_e.rs`,
  `sparse_mat.rs`, `sparse_vec.rs`, `codec.rs` (`AIWM`), `presets.rs`
  (`line_world`, `grid_2d_world`, `epistemic_foraging_world`,
  `ergodic_chain_world`), `math.rs`, `error.rs`.
- `active_inference/src/prelude.rs`, `lib.rs`, `model.rs` — public surface.
- `active_inference/examples/prelinguistic_lessons.rs` — Lesson L/M behaviour.
- `active_inference/tests/verify.rs` — map each theorem gate (§A–§M) to the
  component that guarantees it.
- `src/lib.rs` — how `SoulModel` owns the model and borrows it into `Engine`,
  restores evidence, and runs `practice`.

## Questions you must answer from code

1. **The step loop, exactly.** Trace `Engine::step(observation)` and
   `Aimee::step` call by call (C2 filter → C8 candidates → coupling → C4/C5
   selection → C7 learning → work accounting → commit). What state is read,
   what is mutated, what is returned in `EngineStep`?
2. **The model.** Factors A–E: shapes, sparsity, who owns them, what `AIWM`
   checkpointing does and does **not** persist (hint: Dirichlet counts live
   elsewhere — find where, and how `ALPH1` relates).
3. **Learning.** `Learner` ownership and lifetimes: it holds `&mut` model —
   what does that forbid an external owner (unified wrapper, metacognition,
   teacher tools) from doing while a learner is alive? How does deferred
   learning + `flush` behave, and what is lost if `flush` is never called?
4. **Determinism.** RNG use, `ActionRule::Argmax` vs `Sample`, tie-breaking,
   work accounting — what is bit-reproducible and what is not?
5. **Action-free operation.** Is there any supported way to perceive/learn
   **without** selecting an action (passive/HMM mode: `filter_initial_step` +
   `Learner::observe`, or a one-action model)? Does any preset provide a
   1-action model? If not, state exactly what is missing.
6. **Snapshot/resume.** `EngineSnapshot`, `reset()` semantics (what survives a
   reset: belief? emotion? RNG? evidence?), `set_belief`, error behaviour.
7. **Where would reward enter natively?** Preference factor C is part of the
   model; Emotion coupling modulates precision. From the code only: through
   which existing quantities could a taught reward/punish signal influence
   behaviour **without** hardcoding drives? Flag dead ends honestly.

## Required output format

Use exactly these headings, in this order. Prefer tables over prose.
Every factual claim must cite `path` + symbol name. If documentation and code
disagree, code wins — flag the discrepancy. Write "not found" rather than guessing.

### 1. Executive summary (max 30 lines)
What this pillar is, its core loop in one paragraph, its core state, its main
entry points, what persists, and the **top 5 integration risks**.

### 2. Component inventory
Table: component | responsibility | key types & functions (exact signatures)
| file | depends on | used by. Cover facade, engine, perceive, predict, candidates,
efe, select, learn, evidence, model factors, codec, presets, work.

### 3. The step loop, traced
Numbered trace of one `step()` call with the exact functions invoked, state
reads/writes at each stage, and which `EngineStep` fields each stage produces.
Then: `reset()`, snapshot, and restore semantics in the same detail.

### 4. State, lifecycle, persistence
Everything the engine/model/learner own; lifetimes and borrow constraints
(especially `Learner<'a, M>` holding `&mut M`); `AIWM` vs `ALPH1` vs snapshot
contents; determinism and RNG; what a restart must restore for exact resume.

### 5. Couplings to the other two pillars
Exact interfaces to Emotion (`EmotionCoupling`, affect quantities, snapshot)
and to memory/`SoulModel` (evidence restore, practice loop). Direction of
dependency and circularity risks.

### 6. Guarantees map
Each `verify.rs` theorem gate (§A–§M): what it proves, which component
provides it, and whether the unified model must preserve it.

### 7. Metacognition visibility
Which per-step values are already observable for an auditor (belief, policies,
`g`, parts, marginals, precisions, valence, charge, learning outcomes, work,
log evidence)? What is not observable today?

### 8. Candidate clean tools for the transformer teacher
Candidate tool operations only (not a final schema): e.g. observe, act/step,
predict-next, query belief, learn/flush, export/import evidence,
snapshot/restore, reset episode. For each: purpose, inputs, outputs, side
effects, exists today or must be built. **Flag any candidate that would leak
hidden state or hardcode a preference.**

### 9. Gaps, duplications, conflicts
Missing pieces (including the passive/no-action path), duplicated logic
between `Engine` and `EmotionAgent` or facade and engine, dead code,
lifetime hazards, doc/code mismatches.

### 10. Only-if-needed external patterns
Name at most 5 external active-inference architectures or patterns (e.g.
hierarchical/factorised extensions), **only** where a concrete gap above
requires one. For each: the gap it solves, what it would replace or add, and
its cost. If none are needed, write "none needed".

### 11. Minimal first integration slice
The smallest safe seam connecting Active Inference into the future unified
model first, plus the acceptance test that would prove that seam.

### 12. Open questions
Decisions the unified-model designer must make about Active Inference. End
with a coverage checklist: files actually read, files not found, areas left
unknown.
