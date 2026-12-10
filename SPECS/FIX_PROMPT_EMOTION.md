# Fix Prompt — Emotion agent (parallel fix 1 of 3)

Copy this whole file as the prompt.

---

You are fix agent **1 of 3**, working **in parallel** with two other agents on
the Active Inference and Memory pillars of the `Soul` repository. Your pillar
is **Emotion only**. The other agents cannot see your work and you cannot see
theirs, so strict path ownership is mandatory (below).

Base: latest `main` (contains the merged inventories under `REPORT/`).
Read `REPORT/EMOTION_INVENTORY.md` sections 4, 6, 7, 8, 9 first — your tasks
come from there. **No half fixes:** every task is done only when the code, the
regression tests, formatting, lint, and the relevant test suites are all green.
If the sandbox has no Rust toolchain, say so in the PR body and rely on CI —
do not skip tests because of it.

Commit on your given arena branch, push, and open a PR (base `main`, title
`fix(emotion): ...`). **Do not merge your own PR.**

## Path ownership — STRICT

You may edit ONLY:

- `Emotion/**`
- `active_inference/Emotion/**` (deletion only, task E1)
- `active_inference/Cargo.toml` (the `emotion-engine` path dependency only)
- `.github/workflows/ci.yml` (only the emotion test step, task E1)
- `active_inference/src/emotion_coupling.rs` (tasks E2–E4)
- tests under `active_inference/tests/` **only if** a coupling restore/getter
  test cannot live in `emotion_coupling.rs` unit tests

You must NOT edit anything else — in particular not `src/memory/**`,
`src/lib.rs`, `active_inference/src/engine.rs`, or `active_inference/src/facade.rs`.
If a task proves impossible inside these paths, stop and report the blocker in
the PR body instead of editing outside them.

## Tasks

### E1 — One Emotion crate: root copy becomes authoritative

Evidence: `REPORT/EMOTION_INVENTORY.md` §6. The two copies' runtime math is
byte-identical in all engine-relevant files; the root `Emotion/` is a strict
superset (adds `facade.rs` traits `StreamingEngine`/`NumericalHealth`/
`MonitorableEngine`, `prelude`, sqrt-engine health telemetry). The embedded
copy being deleted is `active_inference/Emotion/`.

1. In `active_inference/Cargo.toml`, change
   `emotion-engine = { path = "Emotion" }` to `path = "../Emotion"`.
2. Delete `active_inference/Emotion/` entirely (`git rm -r`).
3. In `.github/workflows/ci.yml`, update the "Test the emotion engine" step:
   remove the `active_inference/Emotion/Cargo.toml` invocation and rename the
   step to the single-copy reality. Touch nothing else in that file.
4. Search build/workflow/config files for remaining references to
   `active_inference/Emotion` (e.g. `path = "Emotion"`); update build-affecting
   ones inside your owned paths. Historical prose in `Todo.md`/`README.md`
   may stay — list what you left and why in the PR body.
5. Expected: **no change needed** in `src/memory/emotion.rs`, because it
   imports `active_inference::continuous::EngineState` and that re-export will
   now resolve to the root crate. If it does need a change, that file is
   outside your ownership — report it as a blocker, do not edit it.

Acceptance: `cargo test --manifest-path Emotion/Cargo.toml` green;
`cargo test --package active-inference` green (includes C6 coupling tests);
`cargo test --package soul-model` green (EMST round-trip against the root
crate's `EngineState` types).

### E2 — `EmotionCoupling::restore` must be atomic (no partial mutation)

Evidence: inventory §9 item 4. Current order in
`active_inference/src/emotion_coupling.rs::restore` replaces
`self.continuous` via `ContinuousEngine::with_state(...)` **before** validating
the precisions, so an invalid precision returns `Err` after the continuous
engine was already swapped.

Rewrite `restore` so that **every** validation and construction happens into
locals first, and `self` is assigned only after all of them succeed:

validate precisions (finite, > 0) → construct `Affect::with_precisions(...)`
→ construct the replacement continuous engine → assign `affect`, `continuous`,
`time` last.

Acceptance tests (add to the coupling's existing unit tests):

- restore with a non-finite or non-positive expected precision returns `Err`
  **and** `snapshot()` before/after the failed call is identical;
- same for inferred precision;
- restore with inadmissible params/state returns `Err` and leaves state
  identical;
- a valid restore still behaves exactly as before (existing tests green).

### E3 — Metacognition read paths: continuous engine + config getters

Evidence: inventory §7 items 1 and 3. `EmotionCoupling.continuous` and
`.config` are private with no accessors, so filter health
(`innovation_diagnostics()`, `numerical_diagnostics()`) and the live
`CouplingConfig` are unreachable through the coupling.

Add two immutable getters with doc comments (the crate denies missing docs):

```rust
pub fn continuous_engine(&self) -> &ContinuousEngine
pub fn config(&self) -> &CouplingConfig
```

Acceptance test: through `continuous_engine()` a caller can read
`innovation_diagnostics()` / `numerical_diagnostics()` / `state()` of the live
engine after a `step(...)`, and `config()` returns the values the coupling was
constructed with. Read-only only — do **not** add a `&mut` accessor.

### E4 — γ̂ clamp saturation diagnostic

Evidence: inventory §9 item 9 and §3. `step()` computes
`hat = clamp(precision_scale / sqrt(P₀₀), floor, cap)` silently; once clamped,
the bottom-up signal saturates with no observable trace.

Add a session-local counter to `EmotionCoupling`:

- field `clamp_events: u64`, starting at 0 in every constructor;
- in `step()`, increment it whenever the **pre-clamp** value is outside
  `[precision_floor, precision_cap]`;
- `pub fn clamp_events(&self) -> u64` with doc comment stating explicitly
  that this is a runtime diagnostic and is **not** persisted in `EMST`
  (changing snapshot formats is out of scope for this fix round).

Acceptance test: construct a coupling with a `CouplingConfig` whose
`precision_scale` is huge (e.g. `1e9`, other fields valid), run one `step`
with a non-constant `g`, assert `clamp_events() >= 1`; with the default config
and the same inputs assert the counter matches the pre-clamp computation
(0 if inside bounds). Existing coupling tests stay green.

## Explicitly out of scope (design phase — do not touch)

- Reward/teacher entry channel into the affect loop (no `apply_outcome` tool)
- `EMST` format changes (no v2, no config/params persistence)
- Reward semantics of any kind; `default_affective_params()` values
- `Engine`/`EmotionAgent` in `engine.rs`; the Memory pillar; metacognition
- Public API removals or renames beyond E1's dependency switch

## Verification (must all pass, locally or in CI)

```sh
cargo fmt --manifest-path Emotion/Cargo.toml -- --check   # plus touched files
cargo clippy --manifest-path Emotion/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path Emotion/Cargo.toml
cargo test --package active-inference
cargo test --package soul-model
```

## PR body must include

- Task-by-task summary (E1–E4) with the files changed per task
- Test names added per task and their results
- Leftover `active_inference/Emotion` references you intentionally left (E1.4)
- Any blocker caused by path ownership, stated precisely
- Explicit statement of what was NOT done (out-of-scope list above)
