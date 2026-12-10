# Prompt 1 of 3 — Emotion: study and inventory for unified integration

Copy this whole file as the prompt.

---

You are studying **one subsystem only** in the `Soul` repository: **Emotion**.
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

- `Emotion/src/` — the standalone root crate: `lib.rs`, `facade.rs`, `engine.rs`,
  `state.rs`, `transition.rs`, `estimation.rs`, `sqrt_filter.rs`, `linalg.rs`,
  `spectral.rs`, `equilibrium.rs`, `tolerance.rs`, `params.rs`, `records.rs`,
  `diagnostics.rs`, `adapter.rs`, `error.rs`, `calibration.rs`,
  `calibration/empirical.rs`
- `active_inference/Emotion/src/` — the embedded copy. **Diff it against the
  root copy** and report every divergence (known starting point: `facade.rs`
  exists only in the root; `calibration.rs`, `calibration/empirical.rs`,
  `sqrt_filter.rs`, `lib.rs` differ).
- `active_inference/src/affect.rs` — the discrete-side affect computations.
- `active_inference/src/emotion_coupling.rs` — the bridge into active inference.
- `src/memory/emotion.rs` — the `EMST` persistence of the continuous state.
- `src/lib.rs` — how `SoulModel` snapshots and restores the emotion state
  (exact resume).
- `Emotion/tests/engine_semantics.rs` and
  `active_inference/Emotion/tests/engine_semantics.rs` — what is guaranteed.
- Relevant sections of `active_inference/tests/verify.rs` (affect / coupling).

## Questions you must answer from code

1. **What is the continuous engine, really?** State variables, dimensions,
   update equations (Kalman/SDE?), parameters and who sets them, numerical
   methods (sqrt filter, spectral, equilibrium), tolerances and failure modes.
2. **What are the discrete-side quantities?** `valence`, expected precision
   `γ̄`, inferred precision `γ̂`, affective charge `AC` — exact definitions,
   units/ranges, where each is computed, and who owns each value.
3. **How does the coupling work?** Trace `EmotionCoupling::step(eta, g, habit_logits)`
   (or the actual signature) call by call: inputs, outputs, feedback into
   policy selection, snapshot/restore (`EngineSnapshot`).
4. **Where does reward/punishment actually enter today?** Trace Lesson L in
   `src/lib.rs`: what is the "reward", who computes it, is it an observation,
   a teacher signal, or an internal quantity? Separate these three cleanly.
5. **Which Emotion copy is authoritative** for the future unified model, and
   what breaks if the wrong one is chosen? What does the root-only `facade.rs`
   (`StreamingEngine`, `NumericalHealth`, `MonitorableEngine`) add?
6. **State lifecycle:** initialisation, reset, snapshot/`EMST` encode/decode,
   determinism, calibration data/records — what survives a restart and what
   does not?

## Required output format

Use exactly these headings, in this order. Prefer tables over prose.
Every factual claim must cite `path` + symbol name. If documentation and code
disagree, code wins — flag the discrepancy. Write "not found" rather than guessing.

### 1. Executive summary (max 30 lines)
What this pillar is, its core loop in one paragraph, its core state, its main
entry points, what persists, and the **top 5 integration risks**.

### 2. Component inventory
Table: component | responsibility | key types & functions (exact signatures)
| file | depends on | used by.

### 3. Signals and quantities
Table: quantity | exact meaning | computed where | range/units | consumed by
| stored in memory? (episode fields). Cover at minimum: valence, expected
precision, inferred precision, charge, and the continuous state vector.

### 4. State, lifecycle, persistence
Owned state, initialisation, reset semantics, snapshot/`EMST` format fields,
restore path, determinism (clocks, RNG), numerical-health behaviour.

### 5. Couplings to the other two pillars
Exact call sites into active inference and into memory: direction of
dependency, who calls whom, any circularity, and the lifetime/borrow
constraints involved.

### 6. The two copies — divergence report
File-by-file diff summary of `Emotion/` vs `active_inference/Emotion/`,
semantic impact of each difference, and a justified recommendation for the
authoritative copy.

### 7. Metacognition visibility
Which operations and values can metacognition observe today (per-step
reports, snapshots, diagnostics)? What is **not** observable and would need a
new read path?

### 8. Candidate clean tools for the transformer teacher
Candidate tool operations only (not a final schema): e.g. read affect state,
apply outcome/reward signal, snapshot/restore. For each: purpose, inputs,
outputs, side effects, and whether it exists today or must be built.
**Flag any candidate where reward would be hardcoded rather than taught.**

### 9. Gaps, duplications, conflicts
Missing pieces, duplicated logic, dead code, doc/code mismatches, and anything
that must be resolved before integration.

### 10. Only-if-needed external patterns
Name at most 5 external emotion/affect architectures or patterns, **only**
where a concrete gap above requires one. For each: the gap it solves, what it
would replace or add, and its cost. If none are needed, write "none needed".

### 11. Minimal first integration slice
The smallest safe seam connecting Emotion into the future unified model
first, plus the acceptance test that would prove that seam.

### 12. Open questions
Decisions the unified-model designer must make about Emotion. End with a
coverage checklist: files actually read, files not found, areas left unknown.
