# Sensory Memory — Engineering Plan (Vol. I → production)

Scope: **Sensory Memory only** ([`../papers/01_sensory_memory.md`](../papers/01_sensory_memory.md)). Language: **Rust** (Vol. V verdict).
Rule: one component at a time; each one is implemented, unit-tested and committed before the next.

## Spec → component map

| Spec item | Component | Status |
|---|---|---|
| — | Workspace skeleton, error model, lint policy | [x] |
| Def 2.1, Axiom 3.3, Thm 4.4, canonical (C, τ, ε) | `modality` — modality ids, parameters, validation | [x] |
| Def 2.2, Axiom 3.2/3.4, Thm 4.1/4.2/4.3/4.6 | `decay` — exponential decay law, half-life, persistence, deadlines | [x] |
| (engineering) | `time` — timestamps, monotone system clock, manual clock | [x] |
| Def 2.4, Thm 4.5/4.7 | `ring` — O(1) ring cursor (head/len arithmetic) | [x] |
| (input/output units) | `trace` — stimulus, trace id/meta/flags, views | [x] |
| Def 2.1 | `store` — one modality store: ring + slot arena + decay | [x] |
| (integrity) | `persist::crc32c` — CRC-32C (HW SSE4.2 + slicing-by-8) | [x] |
| (persistence) | `persist::format` — `.smem` binary format: superblock + slot codec | [x] |
| (persistence) | `persist::file` — create/open/lock/recover, positional slot writes, durability | [x] |
| Def 2.3, Axiom 3.1 | `system` — `SensoryMemory`: canonical tri-modal system, per-modality locks | [x] |
| (Sperling partial report) | `attention` — cues, recency/salience selection, transfer sinks → STM | [x] |
| (operations) | `stats` — counters per modality + persistence | [x] |
| §6 verification | Integration tests: every theorem 4.1–4.7 re-verified in Rust | [x] |
| (robustness) | Crash/torn-write/truncation/corruption recovery tests | [x] |
| Axiom 3.1 | Concurrency tests (parallel modalities, many threads) | [x] |
| (ops tooling) | `smem` CLI: create / inspect / verify / push / theorems / bench | [x] |
| Vol. V §3.6 | C ABI (`sensory-memory-ffi`) + header + C smoke test | [x] |
| §5 complexity | Benchmark: per-op time constant over n = 10³…10⁶, footprint constant | [x] |
| — | Docs: architecture & traceability matrix, binary format spec, README | [x] |
| — | CI workflow (build, test, clippy, FFI smoke) | [x] |
| — | Final verification pass + PR | [x] |

## Design decisions (locked)

- **Zero third-party dependencies** (std only): minimal supply-chain surface for an AGI substrate.
- **On-disk image mirrors the ring buffers.** The `.smem` file has a constant size
  (Thm 4.7 extended to disk). An insert is exactly **one positional write** of one slot.
  No head pointer is persisted: recovery rebuilds the ring from per-slot sequence numbers
  in O(C) = O(1). Every slot is self-validating (header CRC + payload CRC), so a torn
  write loses at most the single slot being written.
- **Deadline precomputation**: retrievability `A(t) ≥ ε` ⇔ `t ≤ t₀ + τ·ln(A₀/ε)`; the deadline
  is computed once at insert, so every read check is a single integer compare.
- **Extension (documented):** initial activation `A₀ ∈ [ε, 1]` (stimulus intensity), default 1
  exactly as in the paper; stimuli with `A₀ < ε` are sub-threshold and rejected.
- **Extension (documented):** Sperling partial-report attention as the transfer interface to STM.
- **Extension (documented):** recovery policies `RealTime` (decay continues while offline) and
  `Resume` (time frozen while offline, for checkpoint/restart of an agent).
