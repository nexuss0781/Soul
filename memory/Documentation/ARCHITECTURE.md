# Architecture — end to end

## 1. What this repository is

A complete, shipped implementation of a four-store human-memory architecture, in
four formalised volumes plus one integration layer:

```
papers/                      five formal papers (the mathematics)
verification/                executable protocols that verified every theorem
Sensory-Memory/              Vol. I    → crate `sensory-memory`     (.smem)
Short-Term-Memory/           Vol. II   → crate `short-term-memory`  (.stmem)
Working-Memory/              Vol. III  → crate `working-memory`     (.wmem)
Long-Term-Memory/            Vol. IV   → crate `long-term-memory`   (.ltm)
facade/                      integration layer → crate `memory-systems` + `memctl`
Documentation/               this integration contract (AGI-facing)
```

Each engine is a **self-contained Cargo workspace** with its own README, docs,
tests, CI workflow and durable format specification. None of them was modified to
create this facade except one additive, documented method
(`working_memory::Memory::advance_clock`, see §9).

The facade is a **fifth workspace** at the repository root (`Cargo.toml` +
`facade/`) that depends on all four engines and their three bridges by path.

## 2. The four layers

| Layer | Model | Capacity | Time law | Retrieval | Store |
|---|---|---|---|---|---|
| sensory | iconic / echoic / haptic ring buffers | 12 / 5 / 6 slots | `A(t) = A₀·e^(−t/τ)`, τ = 0.25 s / 1.5 s / 0.8 s, ε = 0.01 | `O(1)` by recency index | fixed-slot arena, `.smem` |
| short-term | bounded FIFO of chunks | 4–9 (Miller/Cowan) | `e^(−at −bI)` (Peterson or combined) | `O(1)` head/tail, `O(C)` inspect | double-bank snapshot, `.stmem` |
| working | phonological loop + sketchpad + executive + episodic buffer | 4 items per store, 4 bindings, ≤ 2 s articulation | two-second articulatory window, no deletion threshold | `O(1)` | fixed-size double-bank checkpoint, `.wmem` |
| long-term | episodic, semantic, procedural, priming, conditioning | unbounded, bounded records (key ≤ 256 B, value ≤ 1024 B) | `R = (1 + t_days)^(−c)`, `c = 0.5·0.7^reviews` | `O(log n)` `BTreeMap` range | append log with checksums, `.ltm` |

The papers (`papers/01…04`) prove the bounds; `verification/` re-derives them with
executable protocols; the engines implement them with measured benchmarks. The
facade **does not change any of those numbers**, and [COMPLEXITY.md](COMPLEXITY.md)
records them per operation.

## 3. The three bridges (already shipped, now re-exported)

```
Sensory-Memory ──attention──▶ Short-Term-Memory ──promote──▶ Working-Memory ──consolidate──▶ Long-Term-Memory
     (.smem)     SensoryToStm          (.stmem)      WM bridge            (.wmem)    LTM bridge       (.ltm)
```

* **`short_term_memory_integration::SensoryToStm`** implements the sensory
  engine's `TransferSink` and admits attended traces into STM, one chunk per
  trace or `k` traces per chunk. Provenance is packed losslessly into the
  chunk's 128-bit `source` token by `SensoryProvenance`
  (trace id, channel, kind, modality, tag).
* **`working_memory_integration::promote`** copies a chunk (≤ 4 items, ≤ 256
  bytes each) into a working-memory payload, losslessly or not at all: oversize
  is rejected, never truncated, and nothing is mutated on failure.
* **`long_term_memory_integration::consolidate_episodic`** derives a
  deterministic episodic key from provenance (`u128` big-endian) plus leading
  content, and writes the whole payload as the value; re-consolidation updates
  rather than duplicates. `consolidate_episodic_transaction` performs the whole
  consolidation as one durable `.ltm` transaction.

Before this facade, a host had to discover four crates, three bridges, four
error types, four time conventions and four durability stories. That is the gap
filled here.

## 4. The facade's contract

`memory_systems::MemorySystems` owns one engine per layer and exposes:

```
lifecycle      open(config, clock) · new() · new_live() · store_paths() · catalog()
sensory        sense · sense_at · last_trace · retrievable · snapshot · attend
               forget_trace · forget_expired
short-term     enqueue · dequeue · short_term_chunks · short_term_status
               rehearse · record_distractors · recall · transfer_recall
               clear_short_term
working        speak · observe_visual · rehearse_item · manipulate · bind · unbind
               bindings · focus · coordinate · inhibit · working_items
               working_item · executive · retention · promote_chunk
long-term      remember(_episodic/_semantic) · recall · recall_episodic_or_semantic
               review · forget · scan · records · retention_long_term
               consolidate · consolidate_episodes
               practice · expose · condition · procedure · priming
               conditioning · prime_latency
durability     commit · checkpoint · flush
observability  stats · health · inspect_working · inspect_long_term
engines        sensory_engine · short_term_engine · working_engine · long_term_engine
```

That is the whole API space. It is enumerated mechanically in
[API-REFERENCE.md](API-REFERENCE.md) and in `memctl catalog`, and it is the same
list that generates [openapi.json](openapi.json).

### What "one API space" means concretely

| Concern | Before | After (the facade) |
|---|---|---|
| Open | four builders, four file extensions, four recovery policies | `MemorySystems::open(config, clock)` |
| Time | sensory samples a `Clock`; STM/WM/LTM take `now: u64` | one clock; mutations at `max(now, layer high-water)` |
| Errors | four enums (`SensoryError`, `Error`×3) with different codes | one `MemoryError` with `code()`, `layer()`, `retryable()` |
| Values | `Trace`, `Chunk`, `Item`, `ExplicitRecord` | `TraceReport`, `ChunkReport`, `WorkingItemReport`, `RecordReport` |
| Durability | flush / commit / transaction / checkpoint, per engine | `commit()`, `checkpoint()`, `flush()`, plus per-layer transactions |
| Pipeline | three bridges, three signatures | `pulse()`, `observe()`, `consolidate_episodes()` |
| Discovery | four READMEs | one registry, one CLI, one OpenAPI document |

## 5. Runtime shape of one call

`observe(stimulus, articulation_ns)` is the compact illustration; every arrow is
an individually callable operation:

```
              ┌─────────────── façade clock (one timeline) ───────────────┐
Stimulus ──▶ sense ──▶ sensory ring (O(1) write, decay scheduled)
                     │
                     ▼
                 pulse ──▶ attention survey (per-modality locks)
                     │         │ salience/recency order, cue filter, limit
                     │         ▼
                     │      SensoryToStm sink ──▶ STM chunk (provenance packed)
                     │         │ FIFO insert / evict oldest (O(1))
                     ▼         ▼
                mark attended (persisted flag)
                     │
                     ▼
              promote_chunk ──▶ working memory payload (≤ 4 atoms × 256 B)
                     │           articulation budget checked
                     ▼
                  item resident (two-second window)
                     │
   (later)  consolidate_episodes ──▶ LTM episodic record (derived key, whole value)
                                       one durable transaction
```

Nothing in that chain runs on its own. There is no scheduler, no thread, no
timer: the host drives every step, which is what makes the architecture testable
and replayable.

## 6. Persistence and recovery

`Persistence::Persistent { dir, durability }` opens or creates four files:
`memory.smem`, `memory.stmem`, `memory.wmem`, `memory.ltm`. Each recovers with
its engine's own, already-documented policy:

| Layer | Creator | Recovery |
|---|---|---|
| sensory | superblock + per-modality slot regions, CRC32C | torn slots dropped and counted, truncation repaired, optional time re-basing (`RecoveryPolicy::Resume`) |
| short-term | immutable header + two banks | highest **valid** bank wins; the other bank's state is reported; a corrupt inactive bank is observable |
| working | 64-byte header + two 16 KiB banks | highest consecutive valid generation; degraded state reported |
| long-term | header + checksummed append batches | replay every valid batch; a **torn tail** is truncated and reported; corruption followed by a valid batch is refused, not silently dropped |

The facade adds nothing to those formats and never rewrites them. It does add a
**recovery handshake** (§9) and one explicit commit surface (§7).

## 7. Durability semantics in one table

| Operation | Volatile | Persistent `Cached` | Persistent `EveryWrite` |
|---|---|---|---|
| `sense` / `pulse` | RAM | written, `fdatasync` on `commit`/`flush`/close | `fdatasync` per write |
| `enqueue` / `rehearse` | RAM | RAM until `commit()` writes the next bank | RAM until `commit()` |
| `speak` / `observe` / `bind` / `focus` … | RAM | one bank commit per call | one bank commit per call |
| `remember` / `review` / `forget` / `practice` / `expose` / `condition` / `consolidate*` | RAM | one delta batch per call | one delta batch per call |
| `commit()` | no-op | STM bank + sensory sync | same |
| `checkpoint()` | no-op | compacts `.ltm` | same |

Working and long-term memory only expose a durable mutation interface (a
transaction), so their writes are durable **when the call returns** in every
persistent configuration; `Persistence::Cached` affects sensory and short-term
only. This is stated again, with the crash matrix, in [DURABILITY.md](DURABILITY.md).

## 8. Concurrency

* `SensoryMemory` is `Send + Sync`, internally shared: one `Mutex` per modality,
  so the three modalities evolve fully in parallel and no operation on one
  modality waits for another.
* the short-term, working and long-term engines are `&mut self`. The facade owns
  them and is therefore `Send` but not `Sync`.
* **Sharing model**: one `MemorySystems` per thread, or one behind a `Mutex`.
  Both are correct; neither needs a global lock, and no engine allocates a
  background worker.
* **Within** a call the facade never holds two engine locks at once. The one
  place that touches two layers (`pulse`) splits the borrows: the sink borrows
  the short-term engine while the sensory engine is borrowed immutably. The
  sensory engine's own attention procedure guarantees at most one modality lock
  is held at any moment, so the facade introduces no lock-ordering hazard.

## 9. The one additive change made to a shipped engine

Cross-layer clock consistency needs a single primitive: "move a layer's clock
high-water mark forward without touching its content".

`working_memory::Memory::advance_clock(at_ns)` does exactly that, documented in
the engine's own documentation style: it raises `now` (the mutation high-water
mark used by the engine's `ClockRegression` guard) to `at_ns` when that is later,
and changes nothing else — not items, not bindings, not identities, not
telemetry, not activation times. It returns `Result<()>` like every other mutator.

Why it is needed: working memory and long-term memory both persist a monotonic
clock and both refuse to go backwards. If a process restarts with a long-term
store that is *ahead* of the working store (for example: LTM writes happened with
explicit future instants, or an earlier run was killed between the two commits),
then the first working-memory write after the restart would fail with
`wm.clock_regression` even though nothing is wrong. On open, the facade performs
a **no-op transaction** that applies `advance_clock` to the working store, so the
handshake is itself durable (one bank commit) and visible in the working store's
generation. No other engine was changed.

## 10. Failure behaviour

* **Validation failures** touch nothing: every engine validates before mutating,
  and the facade validates keys, payloads, atom counts and bounds before calling
  in.
* **Durable I/O failure** poisons the affected handle (`Poisoned`); the committed
  state on disk is authoritative and reopening recovers the highest valid
  generation. The facade surfaces that as `MemoryError::Poisoned { layer }`.
* **Lock contention** yields `MemoryError::Locked`, the only `retryable()` error;
  the file locks are held for the lifetime of a handle, so a second process must
  wait for the first to drop or be stopped.
* **Corruption** is reported, not repaired silently: torn tails are truncated and
  reported `degraded`, mid-log damage is refused, and every recovery outcome is
  visible in `health()`.

## 11. Why a facade (and not a fifth engine)

The papers define four stores; they do not define how an AGI composes them.
Composition is where integration bugs live: clocks that disagree, provenance that
gets lost between layers, "durable" writes that silently are not, error codes
that change meaning per crate, and pipelines that exist only in examples. The
facade makes those choices once, explicitly, in code and in this document, while
leaving every engine and every bridge reachable and unchanged.

The facade's cost is O(1) per call — one clone of a bounded snapshot where the
engines already require one, one clock read, one high-water compare. It adds no
allocation proportional to history and no background work.
