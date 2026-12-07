# API Reference — the complete API space

Normative. Every operation below exists in the shipped crate `memory-systems`
(`facade/`), is listed in the capability registry
(`memory_systems::OPERATIONS`), and appears in the generated
[openapi.json](openapi.json). Most also have a `memctl` command; `memctl catalog`
prints the registry with the exact surface list per operation, including the ones
that are library-only (`snapshot`, `flush`, `forget_trace`, `forget_expired`,
`dequeue`, `record_distractors`, `transfer_recall`, `clear_short_term`,
`manipulate`, `unbind`, `inhibit`, `retention`) and the `_at` variants, which
exist so a host can supply its own instants.

Legend: **K** = kind (`read`, `write`, `durable_write`, `maintenance`, `admin`,
`lifecycle`), **D** = durability (`volatile`, `process-crash`, `power-loss`),
**C** = cost class (`O(1)`, `O(log n)`, `O(C)`, `O(request)`).

---

## 0. Lifecycle, clock, configuration

### `MemorySystems::open(config: MemoryConfig, clock: ClockMode) -> Result<MemorySystems>`
**K** lifecycle · **D** power-loss (it opens durable files) · **C** `O(1)`

Opens, or creates, all four layers. `Persistence::Volatile` opens RAM engines and
writes nothing; `Persistence::Persistent { dir, durability }` opens or creates
`memory.smem`, `memory.stmem`, `memory.wmem`, `memory.ltm` inside `dir`.

Validation before any file is touched: attention policy (`chunk_size` within
`1..=max_items`, `limit ≥ 1`), sensory parameters (capacity bounds, τ, ε, slot
size, region size). The short-term configuration of an existing `.stmem` file
wins over the request, because the file records the configuration it was created
with.

After opening, the facade runs the **recovery handshake** (§ARCHITECTURE 9) and
initialises per-layer high-water marks from the recovered content.

Errors: `sensory.invalid_config`, `facade.invalid`, plus every open/recovery error
of the four engines (`sensory.corrupt`, `sensory.locked`, `sensory.already_exists`,
`sensory.not_found`, `sensory.incompatible_parameters`, `stm.corrupt`,
`stm.locked`, `wm.corrupt`, `wm.locked`, `ltm.corrupt`, `ltm.locked`, …).

### `MemorySystems::new() -> Result<Self>`
Volatile, canonical parameters, **manual clock at 0**. The default for tests,
simulations, replay and examples.

### `MemorySystems::new_live() -> Result<Self>`
Volatile, canonical parameters, monotone **system clock**.

### `clock(&self) -> &ClockMode` · `now_ns(&self) -> u64`
**K** read · **C** `O(1)`. The clock the system was opened with and the current
instant on the shared timeline. The open configuration is not retained as a whole;
the parts that affect behaviour are queried through `is_persistent()`,
`store_paths()` and `attention()`.

### `persistence(&self) -> &Persistence` · `attention(&self) -> &AttentionPolicy`
**K** read · **C** `O(1)`. The persistence policy the system was opened with and the
attention policy `pulse()` uses (request shape, chunking, transfer switch,
attended flag).

### `advance_ns(&self, delta_ns: u64) -> bool`
**K** admin · **C** `O(1)`. Advances a **manual** clock; returns `false` and does
nothing for a system clock. This is how simulations and tests drive time.

### `is_persistent(&self) -> bool` · `store_paths(&self) -> Vec<(Layer, PathBuf)>`
**K** read · **C** `O(1)` / `O(4)`.

### `catalog() -> &'static [Operation]`
**K** read · **C** `O(C)`. The registry itself: every operation, layer, kind,
durability, cost and reachable surfaces.

### `sensory_engine() -> &sensory_memory::SensoryMemory`
`short_term_engine() -> &short_term_memory::Memory`
`working_engine() -> &working_memory::Memory`
`long_term_engine() -> &long_term_memory::Memory`

**K** read. The shipped engines, for **read-only** access beyond the facade's
DTOs (`params`, `law`, `with_trace`, `decompose`, `decay_exponent`,
`full_entries`, …). The facade is never a ceiling. Mutations stay on the facade so
that one clock and one commit story apply.

### `inspect_working<T>(&self, f: impl FnOnce(&working_memory::Memory) -> T) -> T`
`inspect_long_term<T>(&self, f: impl FnOnce(&long_term_memory::Memory) -> T) -> T`

**K** read · **C** `O(1)` + `f`. Explore committed state with the engine's own API
without the facade noticing.

---

## 1. Sensory layer (Vol. I)

Types: [`Stimulus`](DATA-MODEL.md#stimulus), [`RegistrationReport`](DATA-MODEL.md#registrationreport),
[`TraceReport`](DATA-MODEL.md#tracereport), [`AttentionReport`](DATA-MODEL.md#attentionreport),
`Sense` (`Iconic`, `Echoic`, `Haptic`).

### `sense(&mut self, stimulus: &Stimulus<'_>) -> Result<RegistrationReport>`
**K** write · **D** process-crash · **C** `O(1)`

Registers one percept in its modality at the current instant. The trace decays as
`A(t) = A₀·e^(−(t−t₀)/τ_m)` from `A₀ = intensity`; it is retrievable while
`A(t) ≥ ε = 0.01`. On a full ring the **oldest slot is overwritten** and the
evicted identity is reported in `RegistrationReport::evicted` (never silently).

Validation: `0 < intensity ≤ 1` (`sensory.invalid_intensity`), payload within the
modality slot size — 64 KiB iconic / 16 KiB echoic / 4 KiB haptic by default
(`sensory.payload_too_large`), onset non-decreasing per modality
(`sensory.time_regression`).

### `sense_at(&mut self, stimulus: &Stimulus<'_>, at_ns: u64) -> Result<RegistrationReport>`
As `sense`, with an explicit onset (sensor timestamps, replay). The instant is
raised to the sensory high-water mark if the host passes something earlier.

### `last_trace(&self, modality: Sense, k: usize) -> Option<TraceReport>`
**K** read · **C** `O(1)` (Theorem 4.5). The `k`-th most recent retrievable trace
(`k = 0` newest). `None` when the slot is empty or already below `ε`.

### `retrievable(&self, modality: Sense) -> Vec<TraceReport>`
**K** read · **C** `O(C_m)` (`C_m ≤ 12`). All retrievable traces, newest first.

### `snapshot(&self) -> Vec<TraceReport>`
**K** read · **C** `O(C_total)` (`C_total = 23`). Every retrievable trace of every
modality, grouped by modality in canonical order.

### `attend(&mut self) -> Result<AttentionReport>`
**K** write (only the attended flag is a possible write; with `mark_attended =
false` nothing changes) · **C** `O(C_total·log C_total)`

Attentional selection using the configured `AttentionPolicy::request`:
modalities, cue (channel / channel range / kind / maximum age / minimum
activation), limit (default 4 — Cowan's focus capacity), priority (salience or
recency), and re-inclusion of already-attended traces. **Returns** the traces;
it does **not** write to short-term memory. Use [`pulse`](#pulse-mut-self---resultpulsereport)
for the transfer.

### `forget_trace(&mut self, modality: Sense, id: u64) -> Result<bool>`
**K** admin · **D** process-crash · **C** `O(C_m)`. Tombstones one trace. Returns
whether it was still stored. `id = 0` is rejected (`sensory.*`: `TraceId` is
nonzero).

### `forget_expired(&mut self) -> Result<usize>`
**K** admin · **D** process-crash · **C** `O(C_total)`. Erases every trace already
below `ε`, from memory and from the `.smem` region. Returns the count.

---

## 2. Short-term layer (Vol. II)

Types: [`ChunkReport`](DATA-MODEL.md#chunkreport).

### `enqueue(&mut self, items: &[&[u8]], source: u128) -> Result<u64>`
**K** write · **D** process-crash · **C** `O(1)` queue update (`O(request)` for the
payload copy)

Binds `1..=max_items` raw items into **one** chunk and appends it to the FIFO
queue; returns the chunk id. When the queue is full the oldest chunk is displaced
in `O(1)` (reported by `pulse`, observable through `short_term_chunks`). Each
accepted chunk counts as one intervening exposure for older chunks (the
interference term of the decay law).

Bounds: capacity `3..=9`, encoded bytes `4..=65536` (including 4-byte
little-endian item prefixes), `1..=256` raw items (`stm.invalid_chunk`,
`stm.invalid_config`).

### `enqueue_at(&mut self, items: &[&[u8]], source: u128, at_ns: u64) -> Result<u64>`
As `enqueue`, with an explicit instant.

### `dequeue(&mut self) -> Result<Option<ChunkReport>>`
**K** admin · **D** process-crash · **C** `O(1)`. Removes and returns the oldest
chunk, with the status it had *before* removal. `Ok(None)` when empty.

### `short_term_chunks(&self) -> Result<Vec<ChunkReport>>`
`short_term_status(&self) -> Result<Vec<ChunkReport>>`
**K** read · **C** `O(C)` (`C ≤ 9`). Resident chunks in FIFO order, each with
`age_ns`, `elapsed_ns` (since last activation), `intervening_exposures` and the
retention score at the current instant. `short_term_status` is the engine's name
for the same report.

### `short_term_peek(&self) -> Result<Option<ChunkReport>>`
**K** read · **C** `O(1)`. The FIFO head with its status, without removing it —
the read-only counterpart of `dequeue`, and the only head inspection available on
a store opened with `--read-only`. `None` when the queue is empty.

### `rehearse(&mut self, chunk_id: u64) -> Result<()>`
### `rehearse_at(&mut self, chunk_id: u64, at_ns: u64) -> Result<()>`
**K** write · **D** process-crash · **C** `O(C)`. Explicit maintenance rehearsal:
resets the decay clock and the interference baseline, preserving FIFO order and the
original insertion time. Unknown id → `stm.not_found`.

### `record_distractors(&mut self, exposures: u64) -> Result<u64>`
**K** write · **D** process-crash · **C** `O(1)`. Registers external distractor
events without enqueueing chunks. Under the `combined` decay model this reduces
retention of resident chunks (`R = e^(−at−bI)`); under pure Peterson decay it has
no effect, by definition. Returns the cumulative exposure counter.

### `recall_short_term(&self, min_retention: f64) -> Result<Vec<ChunkReport>>`
**K** read · **C** `O(C)`. Non-destructive recall of every resident chunk whose
retention is `≥ min_retention` (`0.0..=1.0`), FIFO order.

> The name is deliberately layer-qualified. The short-term engine calls this
> `recall`, but the long-term engine also has a `recall`, and one type cannot
> carry two inherent methods of the same name. `recall` therefore means
> *long-term lookup by key* in this façade; short-term threshold recall is
> `recall_short_term`. The catalog id `short_term.recall` and the HTTP surface
> `GET /short-term/recall` are unchanged, and `memctl recall-chunks
> --min-retention <f>` is the matching CLI verb.

### `transfer_recall<S: DownstreamSink>(&self, min_retention: f64, limit: usize, sink: &mut S) -> Result<Vec<u64>>`
**K** read · **C** `O(C)`. Threshold-gated, non-destructive readout into a
caller-supplied sink (implement `short_term_memory::DownstreamSink`). Returns the
accepted chunk ids. Reads are never rehearsed automatically.

### `clear_short_term(&mut self) -> Result<usize>`
**K** admin · **D** process-crash · **C** `O(C)`. Removes every resident chunk while
preserving identity and exposure lineage (stale ids can never revive). Returns the
count.

---

## 3. Working layer (Vol. III)

Types: [`WorkingItemReport`](DATA-MODEL.md#workingitemreport),
[`AdmissionReport`](DATA-MODEL.md#admissionreport),
[`BindingReport`](DATA-MODEL.md#bindingreport),
[`ExecutiveReport`](DATA-MODEL.md#executivereport), `WorkingModality`
(`Phonological`, `Visual`), [`Manipulation`](DATA-MODEL.md#manipulation).

### `speak(&mut self, atoms: &[&[u8]], articulation_ns: u64, source: u128) -> Result<AdmissionReport>`
**K** write · **D** process-crash in RAM / **power-loss** with a `.wmem` store
(one bank commit) · **C** `O(1)`

Admits one phonological chunk: `1..=4` atoms of `≤ 256` bytes each. Two limits
apply simultaneously: four slots, and a **two-second sum of articulation
durations** (mixed-word generalisation). Evicted identities are returned oldest
first. `articulation_ns` must be in `1..=2_000_000_000` (`wm.invalid`).

### `observe_visual(&mut self, atoms: &[&[u8]], source: u128) -> Result<AdmissionReport>`
**K** write · **D** as `speak` · **C** `O(1)`. Admits one visual feature bundle
(the visuospatial sketchpad). No articulation budget; content does not decay.

### `rehearse_item(&mut self, item_id: u64) -> Result<()>`
**K** write · **C** `O(1)`. Refreshes a phonological item's two-second window.
Unknown item → `wm.not_found`. Inhibited → `wm.inhibited`.

### `manipulate(&mut self, modality: WorkingModality, item_id: u64, op: Manipulation) -> Result<()>`
**K** write · **C** `O(1)`. Allocation-free in-place transformation:
`Reverse`, `RotateLeft(n)` (reduced modulo atom count), `Swap(a, b)` (bounds
checked → `wm.invalid`). Identity, provenance, articulation and activation are
untouched: manipulation is **not** rehearsal.

### `bind(&mut self, phonological: Option<u64>, visual: Option<u64>, long_term: Option<u128>) -> Result<u64>`
**K** write · **C** `O(1)`. Creates an episodic-buffer record from live items
and/or an opaque long-term token. At least one reference is required and a
`long_term` token must be nonzero (`wm.invalid`). Unresolved references →
`wm.not_found`. The buffer holds four records; the oldest is displaced. Binding
never copies source payloads.

### `unbind(&mut self, binding_id: u64) -> Result<()>`
**K** write · **C** `O(1)`. Removes one episodic record; sources are unaffected.

### `bindings(&self) -> Vec<BindingReport>`
**K** read · **C** `O(C)`. Episodic-buffer records, oldest first.

### `focus(&mut self, task_id: u64, modality: WorkingModality) -> Result<()>`
**K** write · **C** `O(1)`. Sets the single executive focus; clears any
coordinated partner. `task_id` must be nonzero (`wm.invalid`).

### `coordinate(&mut self, focus: (u64, WorkingModality), partner: (u64, WorkingModality)) -> Result<()>`
**K** write · **C** `O(1)`. Admits a second task **only** on a disjoint modality
and a different identity; otherwise `wm.conflict`, atomically.

### `inhibit(&mut self, modality: Option<WorkingModality>, blocked: bool) -> Result<()>`
**K** write · **C** `O(1)`. Blocks or releases writes in one modality; `None`
addresses the episodic buffer (source-safety invalidations still run when the
buffer is inhibited — inhibition never creates stale links).

### `working_items(&self, modality: WorkingModality) -> Vec<WorkingItemReport>`
### `working_item(&self, modality: WorkingModality, item_id: u64) -> Option<WorkingItemReport>`
**K** read · **C** `O(C)` / `O(C)`. Resident items, oldest first, with atoms,
provenance, articulation and activation times.

### `executive(&self) -> ExecutiveReport`
**K** read · **C** `O(1)`. Focus task, coordinated partner, and the three
inhibition flags.

### `retention(&self, item_id: u64) -> Result<f64>`
**K** read · **C** `O(1)`. Phonological retention `exp(−elapsed / 2 s)`; after two
seconds it is `e^−1 ≈ 0.368`, never zero — no deletion threshold is invented.

### `promote_chunk(&mut self, chunk_id: u64, modality: WorkingModality, articulation_ns: u64) -> Result<AdmissionReport>`
**K** write · **D** as `speak` · **C** `O(1)`

The shipped STM→WM bridge as an operation: promotes one resident short-term chunk
losslessly. `Phonological` requires `1 ≤ articulation_ns ≤ 2 s`; `Visual`
requires `0`. More than four raw items or an atom above 256 bytes is **rejected**,
never truncated. Absent chunk → `facade.not_found` (layer `short-term`).

---

## 4. Long-term layer (Vol. IV)

Types: [`RecordReport`](DATA-MODEL.md#recordreport),
[`ProcedureReport`](DATA-MODEL.md#procedurereport),
[`PrimingReport`](DATA-MODEL.md#primingreport),
[`ConditioningReport`](DATA-MODEL.md#conditioningreport),
[`ScanQuery`](DATA-MODEL.md#scanquery),
[`ConsolidationReport`](DATA-MODEL.md#consolidationreport), `ExplicitKind`
(`Episodic`, `Semantic`), `ImplicitKind` (`Procedural`, `Priming`,
`Conditioning`).

Durability note: with a `.ltm` store every mutation is **one appended, checksummed
delta batch**, synced before it returns (`power-loss`). Without one, mutations are
RAM-only (`volatile`).

### `remember(&mut self, kind: ExplicitKind, key: &[u8], value: &[u8], at_ns: Option<u64>) -> Result<()>`
### `remember_episodic(&mut self, key: &[u8], value: &[u8], at_ns: Option<u64>) -> Result<()>`
### `remember_semantic(&mut self, key: &[u8], value: &[u8], at_ns: Option<u64>) -> Result<()>`
**K** durable_write · **D** power-loss · **C** `O(log n)`

Stores an explicit record. Key `1..=256` bytes, value `0..=1024` bytes (both
opaque; `ltm.invalid` otherwise). Re-storing a key **overwrites the value and
keeps the review history**. `at_ns` is optional; when `None` the facade's layer
instant is used.

### `recall(&self, kind: ExplicitKind, key: &[u8]) -> Result<Option<RecordReport>>`
**K** read · **C** `O(log n)`. One record with its power-law retention score.
Read-only: never advances the clock, never reviews. `None` when absent.

### `recall_episodic_or_semantic(&self, key: &[u8]) -> Result<Option<RecordReport>>`
Episodic store first, then semantic — for hosts that keep one key space.

### `review(&mut self, kind: ExplicitKind, key: &[u8], at_ns: Option<u64>) -> Result<()>`
**K** durable_write · **D** power-loss · **C** `O(log n)`. Resets the forgetting
clock and shrinks the decay exponent (`c = 0.5·0.7^reviews`, the spacing effect).
The **only** operation that improves retention. Absent → `ltm.not_found`.

### `forget(&mut self, kind: ExplicitKind, key: &[u8], at_ns: Option<u64>) -> Result<bool>`
**K** durable_write · **D** power-loss · **C** `O(log n)`. Idempotent: returns
whether a record was removed. Re-storing the key starts fresh.

### `scan(&self, kind: ExplicitKind, query: &ScanQuery) -> Result<Vec<RecordReport>>`
**K** read · **C** `O(log n + k)`

Ordered retrieval over the contiguous `BTreeMap` range. With
`ScanQuery::prefix(p, limit)` returns keys starting with `p`; with
`ScanQuery::range(start, end, limit)` returns keys in `[start, end)`. `limit`
bounds the result. Records come back in lexicographic key order. `prefix` wins if
both are supplied.

### `records(&self, kind: ExplicitKind, limit: usize) -> Vec<RecordReport>`
**K** read · **C** `O(k)`. The first `limit` records in key order.

### `retention_long_term(&self, kind: ExplicitKind, key: &[u8]) -> Result<f64>`
**K** read · **C** `O(log n)`. `R = (1 + elapsed_days)^(−c)` without retrieving
the record. Absent → `ltm.not_found`.

### `consolidate(&mut self, max_items: usize) -> Result<usize>`
**K** maintenance · **D** power-loss · **C** `O(n)` scan, bounded to `max_items`
promotions

Systems consolidation: explicit records whose age is `≥ 7 days` are promoted from
*labile* to *consolidated*, oldest-creation first, at most `max_items` per call.
Idempotent (consolidated records are never revisited). Returns how many were
promoted. Consolidated records keep the same retention law; the stage is
observable state for host policy.

### `consolidate_episodes(&mut self) -> Result<ConsolidationReport>`
**K** durable_write · **D** power-loss · **C** `O(4)` (at most 4 + 4 WM items)

Working → long-term memory through the shipped per-item bridge, as **one**
durable transaction: either every item is written or none is. The key is derived
deterministically (16-byte big-endian provenance + first 240 bytes of the first
atom), so re-consolidation updates instead of duplicating. Non-destructive to
working memory.

### `practice(&mut self, key: &[u8], at_ns: Option<u64>) -> Result<()>`
**K** durable_write · **D** power-loss · **C** `O(log n)`. One procedural
repetition: strength `1 − (1+n)^(−0.4)`, predicted time `1 + 10·n^(−0.4)` s.

### `expose(&mut self, key: &[u8], at_ns: Option<u64>) -> Result<()>`
**K** durable_write · **D** power-loss · **C** `O(log n)`. One priming exposure;
each subsequent retrieval of that stimulus is facilitated by a fixed 50 ms.

### `condition(&mut self, key: &[u8], lambda: f64, at_ns: Option<u64>) -> Result<()>`
**K** durable_write · **D** power-loss · **C** `O(log n)`. One Rescorla–Wagner
trial: `V ← V + 0.15·(λ − V)`, `λ ∈ [0, 1]` (`1.0` reinforced, `0.0`
extinction). `lambda` outside the range → `ltm.invalid`.

### `procedure(&self, key: &[u8]) -> Result<Option<ProcedureReport>>`
### `priming(&self, key: &[u8]) -> Result<Option<PrimingReport>>`
### `conditioning(&self, key: &[u8]) -> Result<Option<ConditioningReport>>`
**K** read · **C** `O(log n)`. One implicit record.

### `prime_latency(&self, key: &[u8], base_ms: u64) -> Result<u64>`
**K** read · **C** `O(log n)`. `base_ms − 50` when primed, saturating at zero;
`base_ms` otherwise or when never exposed.

---

## 5. Pipeline and system operations

### `pulse(&mut self) -> Result<PulseReport>`
**K** write (attention flags + short-term queue) · **D** process-crash ·
**C** `O(C_total·log C_total)`

One perceptual step: attention selects traces out of sensory memory and admits
them into short-term memory using the shipped `SensoryToStm` sink.

* `chunk_size` traces are bound per chunk (`AttentionPolicy::chunk_size`);
* provenance is packed into every chunk's 128-bit source token
  (`SensoryProvenance`: trace id, channel, kind, modality);
* transferred traces are flagged *attended* inside sensory memory (persisted) so
  the next pulse does not re-deliver them;
* with `AttentionPolicy::transfer_to_short_term = false` the traces are returned
  and nothing is written;
* with `AttentionPolicy::mark_attended = false` the selection is repeatable.

FIFO evictions from the short-term queue are reported in
`PulseReport::evicted_chunks`.

### `observe(&mut self, stimulus: &Stimulus<'_>, articulation_ns: u64) -> Result<ObserveReport>`
**K** write · **D** process-crash · **C** as `sense + pulse + promote_chunk`

One-call ingestion: `sense` → `pulse` → `promote_chunk` of the newest admitted
chunk (phonologically when `articulation_ns > 0`, visually when `0`). Every step
remains individually reachable; this is composition, not a new model.

### `commit(&mut self) -> Result<CommitReport>`
**K** maintenance · **D** power-loss · **C** `O(request)`

Makes pending changes durable: commits the short-term store's next generation (if
persistent and writable) and `fdatasync`s the sensory log (if persistent). Working
and long-term mutations are already durable when they returned, so they are not
re-committed. Volatile systems: a no-op that reports `None` generations.

### `checkpoint(&mut self) -> Result<bool>`
**K** maintenance · **D** power-loss · **C** `O(n)` rewrite of the `.ltm` log

Compacts the long-term append log into a snapshot (temp file + atomic rename);
generations never rewind. Returns `false` when there is no durable long-term
store.

### `flush(&self) -> Result<()>`
**K** maintenance · **D** power-loss · **C** `O(request)`. `fdatasync` of the
sensory log. No-op unless persistent.

### `stats(&self) -> StatsReport`
**K** read · **C** `O(C)`. Counters, occupancy and generations of every layer, plus
the per-layer high-water marks. See [DATA-MODEL.md](DATA-MODEL.md#statsreport).

### `health(&self) -> HealthReport`
**K** read · **C** `O(C)`. Version, storage description, store paths, the recovery
report of every persistent layer, and `durable_handles_usable`. The shape a
`/health` probe needs.

---

## 6. Types the host needs

See [DATA-MODEL.md](DATA-MODEL.md) for every field and its JSON form:

`MemoryConfig`, `Persistence`, `StoreDurability`, `AttentionPolicy`, `ClockMode`,
`Layer`, `Sense`, `WorkingModality`, `ExplicitKind`, `ImplicitKind`, `Stimulus`,
`ScanQuery`, `Manipulation`, `MemoryError`, and the reports:
`RegistrationReport`, `TraceReport`, `AttentionReport`, `ChunkReport`,
`WorkingItemReport`, `AdmissionReport`, `BindingReport`, `ExecutiveReport`,
`RecordReport`, `ProcedureReport`, `PrimingReport`, `ConditioningReport`,
`PulseReport`, `ObserveReport`, `ConsolidationReport`, `CommitReport`,
`StatsReport`, `ShortTermStats`, `HealthReport`.

## 7. Errors

Every operation returns `Result<T, MemoryError>`. Codes, layers and retry policy
are specified in [ERRORS.md](ERRORS.md). Two rules are worth repeating here:

* a rejected mutating call leaves the layer **unchanged** (validated before
  mutation, or applied as a transaction that either commits or discards);
* only `MemoryError::Locked` (and its engine-level equivalents) is
  `retryable()`; `Poisoned` and `Io` require reopening the durable handle.

## 8. Surfaces

| Surface | How to reach it | Contract |
|---|---|---|
| Rust | this document | normative |
| CLI | `memctl` ([CLI.md](CLI.md)) | one command per operation, exit codes 0/1/2 |
| OpenAPI 3.1 | [openapi.json](openapi.json) | generated from the registry |
| C ABI | shipped headers: `Sensory-Memory/crates/sensory-ffi/include/sensory_memory.h`, `Short-Term-Memory/include/short_term_memory.h` | the engines' own ABI, unchanged |
