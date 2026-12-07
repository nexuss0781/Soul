# Long-Term Memory delivery plan

Scope: `papers/04_long_term_memory.md`, read completely. Leave shipped sensory,
short-term and working implementations untouched; consult only their public
integration boundaries. Rust 1.89+, standard library only; no research prototype
or placeholder components.

- [x] 1. Read paper and language verdict; resolve capacity/complexity ambiguities.
- [x] 2. Implement bounded keys/values, explicit episodic/semantic stores,
  power-law retention, spacing-effect review, ordered range/prefix retrieval.
  (verified: 4 paper-equation tests + 10 engine tests green)
- [x] 3. Implement consolidation (labile → consolidated) with bounded work.
  (verified: 5 consolidation tests green)
- [x] 4. Implement implicit stores: procedural power-law of practice, priming
  facilitation, Rescorla–Wagner conditioning; branch independence.
  (verified: 6 implicit tests green)
- [x] 5. Implement versioned `.ltm` append-log durable transactions, checksums,
  locking, torn-tail recovery, checkpoint compaction, semantic validation and
  bounded hostile-input decoding.
  (verified: 4 codec unit tests + 19 durability tests green; fixed a
  wholesale-replacement journal bug found while writing the tests)
- [x] 6. Deliver operational CLI (`ltm`) with theorems protocol and benchmark.
  (verified: 5 CLI end-to-end tests green; read-only vs transactional commands
  separated; exit codes 0/1/2/3/4)
- [x] 7. Deliver WM→LTM consolidation integration using public APIs.
  (verified: 4 integration tests + executable handoff example green)
- [x] 8. Verify equations, model invariants, errors, concurrency, durability,
  corruption/torn writes, CLI and million-operation scaling; measure actual code.
  (verified: 5 scale tests including 1M mixed ops, bounded commit bytes,
  checkpoint compaction, deterministic recovery, flat lookup scaling)
- [x] 9. Finish architecture/format/integration/operations docs and official-toolchain CI.
  (docs/ARCHITECTURE.md, docs/FORMAT.md, docs/OPERATIONS.md,
  docs/VERIFICATION.md; .github/workflows/long-term-memory.yml mirrors the
  shipped pattern: stable 3-OS + MSRV 1.89.0 + release/measurement)
- [x] 10. Local verification, review, commit/push current branch, open PR, inspect CI,
  repair any failures and report actual shipping status.

## Delivery result

- `Long-Term-Memory/` is a self-contained Cargo workspace: `long-term-memory`
  (library: engine + `.ltm` persistence + `ltm` CLI) and
  `long-term-memory-integration` (WM→LTM episodic consolidation + executable
  handoff). Standard library only, `#![forbid(unsafe_code)]`, edition 2021,
  MSRV 1.89.
- 64 tests green locally (63 integration/unit + 1 doctest), debug and release;
  `cargo fmt --check`, `cargo clippy -D warnings`, `cargo doc -D warnings` all
  clean; shipped Working-Memory suite still passes (23 tests) untouched.
- Measured: 1,000,000 mixed ops on the real engine; lookup ns/op grows slowly
  across 1,000x store growth (O(log n) measured, not assumed); one-record
  durable commit appends < 512 bytes regardless of store size; checkpoint
  compacted a 2,667-commit log to 88,181 bytes; torn commits at every prefix
  length recover to the highest valid generation; mid-log corruption refused.
- CI: `.github/workflows/long-term-memory.yml` — official stable
  Linux/macOS/Windows (fmt/build/test/doc/clippy + handoff), official MSRV
  1.89.0, release + benchmark job. Local authoring used the nightly 1.92
  @rusttonpm toolchain; nothing nightly is used in code.
- PR: https://github.com/nexuss0781/memory/pull/5 — all CI checks green
  (official stable Linux/macOS/Windows, official MSRV 1.89.0, release and
  measurements, Devin review). One real Windows-only defect was found by CI
  and fixed: checkpoint's non-Unix path reopened+locked the compacted file
  while the renamed temp handle still held the exclusive file lock, yielding
  `Busy`; the temp handle is now dropped before reopening. Final CI run:
  https://github.com/nexuss0781/memory/actions/runs/47377340176 (green).


## Engineering decisions

- RAM primary: five `BTreeMap` stores (episodic, semantic, procedural, priming,
  conditioning) give worst-case `O(log n)` lookup and ordered range queries;
  no hash-only index, no linear scans, no pairwise structures. Keys are opaque
  bounded byte strings (1..=256 bytes); values are bounded (0..=1024 bytes).
  Host owns tokenization, embeddings and feature schemas.
- Explicit time is monotonic nanoseconds (like WM/STM). Retention is
  `R = (1 + elapsed_days)^-c` with `c = 0.5 * 0.7^reviews`; elapsed runs from
  last review (or creation). Retention is a score, never an automatic deletion.
  `retrieve` is read-only; `review` explicitly resets the clock and shrinks `c`.
- Consolidation is explicit and bounded: records created ≥7 days ago promote
  from labile to consolidated via `consolidate(now, max_items)`. No background
  threads, timers or autonomous replay. Consolidated records keep the same
  retention law; the stage is observable state for host policy.
- Implicit updates are `O(1)` single-record arithmetic: procedural strength
  `1-(1+n)^-0.4` with predicted time `1+10*n^-0.4` s; priming subtracts a fixed
  50 ms when exposed; conditioning applies `V += 0.15*(lambda-V)` for
  `lambda` in [0,1]. Branches share only the clock high-water mark.
- Persistence is an append-only `.ltm` log, not a full-snapshot rewrite:
  each durable transaction appends one checksummed batch record (`O(delta)`
  bytes, not `O(n)`), so commit cost does not violate the `O(log n)` RAM bound.
  `checkpoint()` compacts the log to a snapshot via temp-file + rename.
  Torn tails truncate on open with `degraded` health; uncertain I/O poisons
  the handle. Rust safety alone does not prove runtime complexity or AGI
  capability; disk latency, locks and host copying are not hard-real-time.

## Delivery result

- (to be filled on completion)
