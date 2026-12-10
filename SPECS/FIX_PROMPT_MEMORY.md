# Fix Prompt — Memory agent (parallel fix 3 of 3)

Copy this whole file as the prompt.

---

You are fix agent **3 of 3**, working **in parallel** with two other agents on
the Emotion and Active Inference pillars of the `Soul` repository. Your pillar
is **Memory only**. The other agents cannot see your work and you cannot see
theirs, so strict path ownership is mandatory (below).

Base: latest `main` (contains the merged inventories under `REPORT/`).
Read `REPORT/memory-inventory.md` sections 4, 5, 6 and risk table R2/R4/R5
first — your tasks come from there. **No half fixes:** every task is done only
when the code, the regression tests, formatting, lint, and the relevant test
suites are all green. If the sandbox has no Rust toolchain, say so in the PR
body and rely on CI — do not skip tests because of it.

Commit on your given arena branch, push, and open a PR (base `main`, title
`fix(memory): ...`). **Do not merge your own PR.**

## Path ownership — STRICT

You may edit ONLY:

- `src/memory/**` (all four tasks live here)
- `tests/memory_contract.rs` (new regression tests only; do not weaken or
  delete existing tests except where a task explicitly says a test encodes
  the bug — if so, say which and why in the PR body)

You must NOT edit anything else — in particular not `src/lib.rs` (the Active
Inference agent owns it in this round, including the atomic-`AIWM` export),
not `memory/**` (the four-layer workspace; task M4 only *reads* one function
from it), not `active_inference/**`, not `Emotion/**`, not `Perception/**`.
If a task proves impossible inside these paths, stop and report the blocker
in the PR body instead of editing outside them.

## Tasks

### M1 — Manifest verification must happen before the sync that erases discrepancies

Evidence: `REPORT/memory-inventory.md` risk 4. In
`src/memory/mod.rs::open_persistent_with` the open sequence is
`sync_manifest_stores()` (rewrites manifest store entries from live store
stats) **then** `verify_manifest()?` — so for present stores the comparison
compares the manifest against itself and can never fail on open.

Required behaviour after your fix, on opening an existing artifact directory:

1. If a manifest file **exists on disk**, verify it against the just-loaded
   stores **before** any sync rewrites its entries. A mismatch (record count,
   byte length, checksum for `episodes`; same for `traces` when present) is a
   hard `MemoryError` — the open fails and the manifest file on disk is left
   byte-for-byte untouched.
2. Only after successful verification may sync proceed (it legitimately
   updates `present` flags and the optional-traces entry).
3. If **no manifest exists** (fresh or synthesized-manifest path), keep
   today's behaviour: synthesize, sync, no verification failure. Track
   "manifest existed on disk" explicitly — do not infer it from entry values.
4. `verify_manifest()`'s later uses (e.g. `src/main.rs::resume` calling it
   after external changes, and `commit()`'s sync at `mod.rs:556`-area) keep
   working unchanged. Do not change `commit()` ordering.

Acceptance tests (in `src/memory/mod.rs` tests or `tests/memory_contract.rs`):

- commit a persistent memory; tamper the manifest JSON on disk (e.g. change
  the episodes entry's record count, keeping valid JSON); reopening must
  return `Err` and the tampered manifest bytes must be unchanged afterwards;
- tamper the traces entry similarly with a trace store enabled → reopen errs;
- delete the manifest entirely → reopen succeeds (synthesis path preserved);
- untampered reopen still succeeds and `verify_manifest()` still passes
  (existing contract tests green).

### M2 — `LTR1` torn-tail repair (mirror `LEP1`, no more bricked directories)

Evidence: inventory risk 4 and §4. `src/memory/traces.rs::TraceStore::open`
rejects the whole file on any truncation: the header check
(`bytes.len() != HEADER_LEN + payload_len`) fires first, and the record loop
errors on a truncated final record. One partial write makes the whole memory
directory unopenable in trace mode, unlike `episodes.lep` which repairs a
truncated final record.

Required behaviour:

1. A file truncated **inside the final record** (incomplete record header or
   payload at EOF) opens successfully with all complete records before it.
2. On such a repair, the store records how many bytes were dropped
   (`recovered_bytes` — name it consistently with `EpisodeStore`'s recovery
   reporting if a matching getter exists) and the file is rewritten
   atomically to the valid prefix (corrected header length + checksum) before
   `open` returns, so a second open sees a clean file.
3. Corruption that is **not** a torn tail still fails closed: checksum
   mismatch over a complete-length payload, bad magic/version, and corrupt
   record framing in a non-final record all return `Err` as today.
4. In-memory (non-persistent) trace stores are unaffected.

Implement by following the existing `LEP1` recovery pattern in
`src/memory/episodes.rs` (find its truncated-final-record repair and mirror
its shape inside `traces.rs`). Stay inside `src/memory/**`.

Acceptance tests (in `traces.rs` tests or the contract tests):

- write N traces persistently, truncate the file inside the last record,
  reopen → succeeds, recovered record count == N−1 (or the complete-prefix
  count), `recovered_bytes > 0`, file on disk now parses cleanly and a second
  open reports no recovery;
- flip a byte in the middle record's payload (complete length, bad checksum)
  → open still errs;
- intact file → opens with `recovered_bytes == 0` (existing behaviour).

### M3 — Persist `step_ns`: a resumed run keeps its clock step

Evidence: inventory §5. `LessonMemory.step_ns` (default
`DEFAULT_STEP_NS = 1_000_000_000`) is never persisted; `MANIFEST.json` stores
`clock_ns` but not the step, so reopening with default options silently
changes what `at_ns` increments mean after resume.

Required behaviour:

1. `MemoryManifest` gains a `step_ns` field: always serialized on write;
   parsed leniently — a legacy manifest **without** the field yields `0`
   meaning "unspecified" (do not fail old files).
2. `sync_manifest_stores` (or the manifest update path it belongs to) sets
   `manifest.step_ns = self.step_ns` whenever the manifest is synced, so
   `commit()` persists the live value.
3. Precedence on open, highest first: an **explicitly set**
   `MemoryOpenOptions::with_step_ns(...)` → persisted manifest value (when
   non-zero) → `DEFAULT_STEP_NS`. To distinguish explicit from default, add
   an internal flag on `MemoryOpenOptions` set by `with_step_ns` (and
   `set_step_ns` is runtime-only, unchanged). Document the precedence in the
   `with_step_ns` doc comment.
4. `MemoryManifest::new(clock_ns)` keeps working for existing callers
   (field defaults to 0/unspecified there).

Acceptance tests:

- open with `with_step_ns(250_000_000)`, tick/commit, reopen with **default**
  options → `step_ns() == 250_000_000` and the next `tick()` advances by it;
- reopen with explicit `with_step_ns(500_000_000)` → explicit wins;
- a hand-written legacy manifest JSON without `step_ns` still opens, with the
  default step;
- existing manifest/contract tests green.

### M4 — One `power_retention`: delete the duplicated law

Evidence: inventory §3. The identical formula exists twice:
`src/memory/episodes.rs::power_retention` (lesson copy, live) and
`memory/Long-Term-Memory/src/memory.rs::power_retention` (engine copy).
Two copies of one law will drift.

Replace the lesson copy's body with a delegation to the engine's single
implementation, keeping the lesson module's public name/signature stable for
existing callers:

```rust
pub use memory_systems::engines::long_term_memory::power_retention;
```

or an equivalent one-line wrapper if a `pub use` creates a visibility/doc
problem — state which you chose and why. Touch **only**
`src/memory/episodes.rs` (plus its call sites inside `src/memory/**` if the
import path changes); do not edit `memory/**`.

Acceptance: existing retention/review tests green unchanged; `grep -rn
"fn power_retention" src/memory/` shows no second definition; a spot test (or
existing ones) confirms identical values for representative
`(elapsed_ns, reviews)` incl. `reviews = 0` and large elapsed.

## Explicitly out of scope (design phase — do not touch)

- Review/retention persistence across restart (needs the schema decision)
- Actor/provenance envelope, tombstones for `forget`, episode schema v2
- Persisting or rebuilding semantic/procedural views; consolidation jobs
- `trial`/`step` continuation across runs; run/epoch identity
- Faithful replay changes; any new teacher tool surface
- `src/lib.rs` (including the atomic-`AIWM` fix — the AI agent owns it here)
- Façade crates under `memory/**`; `Perception/Text` wiring

## Verification (must all pass, locally or in CI)

```sh
cargo fmt --package soul-model -- --check
cargo clippy --package soul-model --all-targets -- -D warnings
cargo test --package soul-model
cargo test --manifest-path memory/Cargo.toml
```

## PR body must include

- Task-by-task summary (M1–M4) with files changed per task
- Test names added per task and their results; any existing test you changed
  and why it encoded the bug
- Confirmation that `src/lib.rs` and `memory/**` were not touched
- Any blocker caused by path ownership, stated precisely
- Explicit statement of what was NOT done (out-of-scope list above)
