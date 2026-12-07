# Durability

Exactly what is on disk, when, and what survives what. The facade introduces no
format of its own; it composes each engine's documented guarantees and states
them in one place.

## Three durability classes

| Class | Meaning |
|---|---|
| `volatile` | lives only while the process lives |
| `process-crash` | reached the OS and survives a process death; a power cut may lose it |
| `power-loss` | the subsystem synced before returning; survives a power cut |

Every operation's class is recorded in the registry
(`OPERATIONS[i].durability`) and printed by `memctl catalog`.

## Per-layer behaviour

### Sensory (`.smem`)

* Slot writes go to the file through the OS page cache immediately.
* `Durability::Buffered` (the `Cached` policy): `fdatasync` happens on `commit()`,
  `flush()` and close → writes are `process-crash` durable, and become
  `power-loss` durable at those points.
* `Durability::EveryWrite` (the `EveryWrite` policy): `fdatasync` after every
  write → every registered trace is `power-loss` durable when `sense` returns.
* The file is a fixed-slot arena: capacity × slot stride, with a superblock,
  per-region descriptors and CRC32C per slot. Torn slots are detected and dropped.

### Short-term (`.stmem`)

* RAM is authoritative between commits; `enqueue`/`rehearse`/`clear` are
  `process-crash`-only in the sense that they are **not on disk at all until a
  commit**.
* `commit()` writes the next generation into the **inactive bank**, `sync_all`s
  it, and only then publishes it → `power-loss` durable.
* Two banks mean a torn commit leaves the previous complete generation intact;
  `open()` selects the highest **valid consecutive** generation and reports the
  other bank's state (`Valid`, `UnusedZero`, `Corrupt`).

### Working (`.wmem`)

* The only durable mutation interface is `Store::transaction`: a private
  candidate is mutated, validated (identities, lineage high-water marks) and
  written as a complete bank, synced, then published.
* Therefore every façade working-memory mutation is `power-loss` durable **when
  it returns**, in every persistent configuration. `Persistence::Cached` does not
  weaken this layer; it only avoids re-committing.
* Cost: one 16 KiB bank write + sync per mutation. If a workflow performs many
  working-memory mutations per tick, batch them into one closure via an engine
  handle, or accept the cost — the façade will not silently drop durability.

### Long-term (`.ltm`)

* The only durable mutation interface is `Store::transaction`: the diff against
  the committed state is encoded as **one checksummed batch** and appended, then
  `sync_all`ed. Commit cost is `O(delta)` bytes, not `O(n)`.
* Every façade long-term mutation is `power-loss` durable when it returns.
* Recovery replays every valid batch; a **torn tail** (the last, incomplete batch)
  is truncated, reported as `degraded` with `truncated_bytes`, and the highest
  valid generation stays committed. Damage followed by any later valid batch is
  **refused** (`ltm.corrupt`) because truncation would destroy data.
* `checkpoint()` rewrites the log as a header plus full-state snapshot batches via
  a temp file and an atomic rename; generations never rewind.

## The crash matrix

| Event | Sensory | Short-term | Working | Long-term |
|---|---|---|---|---|
| `SIGKILL`, no sync yet (Cached) | writes since last sync lost | mutations since last `commit()` lost | nothing lost (each write synced) | nothing lost (each write synced) |
| Power loss right after a call returns | `EveryWrite`: nothing lost / `Cached`: writes since last sync lost | lost unless `commit()` returned | nothing lost | nothing lost |
| Torn write mid-commit | torn slot dropped and counted `corrupt` | previous bank still complete | previous bank still complete | torn tail truncated, `degraded = true` |
| Bit rot inside the store | affected slots dropped | bank rejected, other bank used | bank rejected, other bank used | **refused** (`ltm.corrupt`) |
| Two processes open the same dir | `sensory.locked` | `stm.locked` | `wm.locked` | `ltm.locked` |

## Recovery on open

`MemorySystems::open` opens each layer with its own recovery and then:

1. read every layer's high-water mark;
2. run the **recovery handshake** — if the working store is behind the long-term
   store, apply a no-op transaction that advances the working clock
   (`Memory::advance_clock`), so the first working-memory write after the restart
   cannot fail with `wm.clock_regression`;
3. initialise the façade's per-layer high-water marks.

Every outcome is reported rather than hidden:

```text
health().sensory_recovery     created=1 loaded=12 corrupt=0 repaired_truncation=0 rebased_ns=0
health().short_term_recovery  active_bank=1 generation=7 degraded=false inactive=Valid { generation: 6 }
health().working_recovery     active_bank=0 generation=3 degraded=false
health().long_term_recovery   generation=42 replayed=1 degraded=false truncated_bytes=0
health().durable_handles_usable  true
```

Hosts should treat `degraded = true` (or any non-zero `corrupt` / `truncated_bytes`)
according to their own policy: the state is valid, but something was lost.

## Commit surfaces

| Call | Effect |
|---|---|
| `commit()` | short-term: next generation (if persistent and writable); sensory: `fdatasync`; working/long-term: report current generations |
| `checkpoint()` | long-term: compact the append log to a snapshot (atomic rename) |
| `flush()` | sensory: `fdatasync` |
| *drop* | close every handle, releasing the exclusive file locks; buffered sensory writes are flushed on close |

## Locks

All four stores take an **exclusive** file lock for the lifetime of the handle
(sensory may be opened with a shared lock when `read_only`). A second handle
in the same process or in another process gets `*locked` — a `retryable()` error.
This is deliberate: two writers on one log cannot be made safe after the fact.

## Poisoning

If a durable write fails **after** the point where its outcome is uncertain,
the engine marks the handle poisoned and refuses further durable work
(`Poisoned`). The committed state on disk is authoritative: drop the handle,
reopen, and check `health()`. Do not attempt to "repair" a poisoned handle in
place.

## What the facade never does

* it never rewrites a store file itself (only `checkpoint()` asks the engine to);
* it never weakens a layer's durability to make a call appear cheaper;
* it never retries a durable write silently — retry is the host's decision,
  informed by `retryable()`;
* it never deletes data to "recover". The only truncation that exists is the
  long-term torn-tail truncation, which is reported.
