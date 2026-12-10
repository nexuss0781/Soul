# Fix Prompt — Active Inference agent (parallel fix 2 of 3)

Copy this whole file as the prompt.

---

You are fix agent **2 of 3**, working **in parallel** with two other agents on
the Emotion and Memory pillars of the `Soul` repository. Your pillar is
**Active Inference only**. The other agents cannot see your work and you
cannot see theirs, so strict path ownership is mandatory (below). Note: the
Emotion agent is simultaneously switching `active_inference`'s `emotion-engine`
dependency to the root `Emotion/` crate — you must not touch that dependency
or `Emotion/**`; your code must compile against either copy (their relevant
types are identical).

Base: latest `main` (contains the merged inventories under `REPORT/`).
Read `REPORT/ACTIVE_INFERENCE_INVENTORY.md` sections 3, 4, 7, 8, 9 first —
your tasks come from there. **No half fixes:** every task is done only when
the code, the regression tests, formatting, lint, and the relevant test
suites are all green. If the sandbox has no Rust toolchain, say so in the PR
body and rely on CI — do not skip tests because of it.

Commit on your given arena branch, push, and open a PR (base `main`, title
`fix(active-inference): ...`). **Do not merge your own PR.**

## Path ownership — STRICT

You may edit ONLY:

- `active_inference/src/engine.rs`
- `active_inference/src/facade.rs`
- `active_inference/src/learn.rs` (task A3 only)
- `active_inference/tests/**` (new regression tests for A1–A3)
- `src/lib.rs` (tasks A3.3 and A4 only — the specific call sites named there)

You must NOT edit anything else — in particular not `Emotion/**`,
`active_inference/Emotion/**`, `active_inference/Cargo.toml`,
`active_inference/src/emotion_coupling.rs`, `active_inference/src/affect.rs`,
`active_inference/src/model/**`, `src/memory/**`, or `.github/**`.
If a task proves impossible inside these paths, stop and report the blocker
in the PR body instead of editing outside them.

## Tasks

### A1 — Fix the `restore_snapshot` dimension guard (real bug)

Evidence: `REPORT/ACTIVE_INFERENCE_INVENTORY.md` §3 "Defect" and §9.1 item 2.
In `active_inference/src/engine.rs::Engine::restore_snapshot` the guard
compares `snapshot.belief.len()` with `self.belief.len()`, but
`SparseVec::len()` is the **support size** (`nnz`), not the dimension
(`active_inference/src/model/sparse_vec.rs`). `set_belief` already checks
`dimension()` correctly — match it.

Change the guard and its `EngineError::Dimension` fields to compare
`snapshot.belief.dimension()` against `self.belief.dimension()`.

Acceptance regression tests (new test file under `active_inference/tests/`,
or extend the existing engine tests — your choice, state it in the PR):

- a snapshot whose belief has the same **dimension** but a different support
  size (`nnz`) restores successfully;
- a snapshot with a different **dimension** is rejected with
  `EngineError::Dimension`, and the engine's belief/prev_action/counters are
  unchanged after the rejected call;
- snapshot → mutate via a real `step` → restore → next-step behaviour matches
  the pre-mutation engine on the same next observation (deterministic setup:
  `ActionRule::Argmax`, fixed `eta`).

### A2 — Facade parity: snapshot/restore and coupling_mut on `Aimee`

Evidence: inventory §5.1 and §9.5. `Engine` has `snapshot()`,
`restore_snapshot(...)`, and `coupling_mut()`, but the `Aimee` facade in
`active_inference/src/facade.rs` exposes none of them — hosts using the facade
cannot checkpoint episode state or apply the recalled-valence precision prior.

Add forwarding methods on `Aimee` with the same signatures/semantics as
`Engine`'s: `snapshot(&self) -> EngineSnapshot`,
`restore_snapshot(&mut self, &EngineSnapshot) -> AimeeResult<()>`,
`coupling_mut(&mut self) -> &mut EmotionCoupling`. Re-export `EngineSnapshot`
from the facade/prelude if needed for callers (check what `lib.rs` already
re-exports; stay inside your owned paths).

Acceptance test: through `Aimee` (not `Engine` directly) — step, snapshot,
step differently, restore, step — assert the restored run reproduces the
first run's action and precision values; assert `coupling_mut()` followed by
`set_expected_precision` is observable via `expected_precision()`.

### A3 — Deferred learning must not fail silently

Evidence: inventory §9.1 item 6. Under `CommitMode::Deferred` the planner
reads stale model rows until `flush()`; nothing reports pending work, and
`Learner::into_model` just returns the model (doc says "must flush first"
with no check). `active_inference/src/learn.rs` has no dirty tracking.

1. Add exact dirty-row tracking to `Learner`: record which A rows and which
   B rows (per action) have absorbed counts since the last `flush`.
2. Add public queries with doc comments:
   `Learner::pending_rows(&self) -> usize` (A rows + all B rows not yet
   written; always 0 under `CommitMode::Immediate`),
   `Learner::is_dirty(&self) -> bool` (equivalent to `pending_rows() > 0`),
   and `Engine::pending_rows` / `Engine::is_dirty` delegating to the learner.
   `flush()` must clear the tracking exactly for the rows it writes.
3. In `src/lib.rs` (**only these call sites**): in `SoulModel::practice_with`,
   flush the engine's learner before the run's results are read — concretely
   before `learned_outcomes()`/report construction and before any snapshot/
   evidence capture at run end — on both the memory-on and memory-off paths;
   and in `SoulModel::replay_through`, flush after its step loop. Do not
   restructure `practice_with` beyond inserting these flush calls. Do **not**
   change `Learner::into_model`'s signature.

Acceptance tests:

- unit/integration in `active_inference/tests/` (or `learn.rs` tests):
  deferred learner — after updates, `pending_rows() > 0` and `is_dirty()`;
  the model's rows are unchanged before `flush()`; after `flush()`,
  `pending_rows() == 0`, rows match an `Immediate` learner fed the same
  events, and a second `flush()` writes 0 pending (idempotent);
  immediate learner reports `pending_rows() == 0` throughout;
- existing deferred-after-flush equivalence test stays green unchanged.

### A4 — Atomic `AIWM` export in `SoulModel`

Evidence: inventory §4.3 and Memory inventory §4. `SoulModel::
export_knowledge_with_evidence` in `src/lib.rs` writes the model factors file
(`MODEL_FACTORS_FILE`, `AIWM` bytes from `model_weights()`) with a plain
`fs::write` — a crash mid-write corrupts the checkpoint, unlike every other
store. The lesson summary JSON write may stay as is.

Replace that one write with the existing atomic helper
(`crate::memory::format::write_atomic` — verify its visibility; if it is
private to the memory module, use the narrowest visibility change **inside
`src/lib.rs`'s existing imports only**, and if that is impossible, report it
as a blocker instead of editing `src/memory/**`).

Acceptance test: export to a temp dir; assert no `.tmp` sibling remains and
the factors file round-trips through `SparseGenerativeModel::from_bytes`
(existing export tests green is necessary but not sufficient — add one
asserting the written file equals `model_weights()` byte-for-byte and reopens).

## Explicitly out of scope (design phase — do not touch)

- Passive/no-action `observe` mode; one-action presets
- `EngineSnapshot` wire codec (new format); RNG persistence in checkpoints;
  removing the `0x5EED` fabrication in `engine_snapshot_from` (that changes
  `SoulCheckpoint` — design phase)
- Reward entry of any kind; preference writes; `set_preference_logits` exposure
- Canonicalising config defaults (three-defaults divergence stays for design)
- `EmotionAgent` removal/fold; model factor changes; `src/memory/**`
- Signature changes to `into_model`, `step`, or any existing public API
  (additive APIs only)

## Verification (must all pass, locally or in CI)

```sh
cargo fmt --package active-inference -- --check
cargo fmt --package soul-model -- --check
cargo clippy --package active-inference --all-targets -- -D warnings
cargo clippy --package soul-model --all-targets -- -D warnings
cargo test --package active-inference
cargo test --package soul-model
```

## PR body must include

- Task-by-task summary (A1–A4) with the exact files/lines changed per task
- Test names added per task and their results
- Confirmation that the `emotion-engine` dependency and `Emotion/**` were
  not touched (parallel agent owns them)
- Any blocker caused by path ownership, stated precisely
- Explicit statement of what was NOT done (out-of-scope list above)
