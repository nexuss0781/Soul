# Integration, operations and recovery

## Linking

```toml
[dependencies]
long-term-memory = { path = "../Long-Term-Memory" }
```

The crate is standard-library-only Rust 1.89+, `#![forbid(unsafe_code)]`,
no build scripts, no third-party dependencies. The WM→LTM adapter is a
separate `long-term-memory-integration` crate inside the same workspace
(path dependencies only).

## Two usage modes

- **RAM only:** construct `Memory`, call its methods with explicit `now`.
  Nothing touches a filesystem. Use for simulations, tests, ephemeral agents.
- **Durable:** `Store::create(path)` or `Store::open(path)`. All mutations go
  through `store.transaction(|candidate| ...)?`; read the committed snapshot
  through `store.memory()`. A successful transaction return means the batch
  was appended and `sync_all`ed. Checkpoint regularly (see below).

```rust
let mut store = Store::create("agent.ltm")?;
store.transaction(|m| {
    let now = long_term_memory::unix_now()?;
    m.store_semantic(Key::new(b"paris")?, Value::new(b"capital of France")?, now)?;
    m.review_semantic(&Key::new(b"paris")?, now)?;
    Ok(())
})?;
```

## Clock discipline

- Supply a monotonic nanosecond time per operation. `unix_now()` maps the
  host wall clock; across restarts the persisted clock must not rewind, so
  hosts whose wall clock can go backwards must persist a floor or use a
  monotonic epoch source. The engine rejects any operation whose `now` is
  below the last accepted mutation (atomic rejection, RAM and durable alike).
- Reads at stale clocks are also rejected: a retention score evaluated at a
  time before the record's last review is not a meaningful answer.
- Batch commit order is the persisted clock order; recovery enforces
  monotonicity and refuses `Corrupt` on regression.

## Concurrency

- `Store` holds an exclusive OS file lock for its lifetime. A second handle
  in any process gets `Busy`. There is exactly one writer per `.ltm` file.
- Share one `Store` between host threads with a host-provided `Mutex`
  (the engine itself has no global locks and no background threads).
- `checkpoint()` on Unix keeps the exclusive lock across the rename; on
  Windows the handle is briefly released — quiesce other writers there.

## Durability, recovery and errors

| Error | Meaning | Host action |
| --- | --- | --- |
| `Invalid` | bound or protocol violation (bad key/value/lambda, diff > 16 MiB, lineage regression in transaction) | fix the call; nothing changed |
| `ClockRegression` | `now` below last mutation | fix clock supply |
| `NotFound` | absent identity for a read that requires it | expected path |
| `Exhausted` | u64 counter/generation exhausted | restart identity space |
| `Busy` | another handle owns the file | retry later |
| `Corrupt` | header/log damage that truncation would worsen | restore from backup; do not edit by hand |
| `Poisoned` | this handle saw an uncertain durable write | drop it; reopen recovers |
| `Io` | OS error | inspect environment |

Recovery health after open:

```rust
let r = store.recovery(); // { generation, replayed, degraded, truncated_bytes }
```

`degraded=true` means a torn tail was truncated; the highest complete commit
is committed and the store is immediately writable. `degraded=false` with
`truncated_bytes=0` is a clean open. Health never hides corruption: mid-log
damage with valid data after it refuses to open (`Corrupt`).

## Checkpoint policy

The append log grows by one batch per transaction. Checkpoint to bound file
size and reopen time:

- after N transactions (batch count is `store.recovery().generation`),
- or when file size exceeds a host budget,
- on graceful shutdown.

Checkpoint is atomic (temp file + rename) and never rewinds generations.
A crash leaves either the old or the new file; stale `*.tmp-*` files in the
store directory are orphans from interrupted checkpoints and may be deleted
by operators when no `Store` is open.

## CLI quick reference

Read-only: `retrieve range prefix latency strength associative inspect verify`.
Transactional: `store-episodic store-semantic review forget consolidate
practice expose condition clear checkpoint`. `NOW` is nanoseconds or `now`.
Keys/values/prefixes are UTF-8 arguments; `inspect` prints hex to avoid
terminal-control injection. Exit codes: 0 success, 1 usage/model/I/O,
2 corrupt, 3 busy, 4 poisoned. `ltm --help` is authoritative.

## Capacity planning and limits

- Per-record RAM: key 258 B + value 1026 B fixed inline + record fields
  (~100 B) + `BTreeMap` node overhead. Roughly 1.5 KB per max-size record.
- Per-commit file bytes: one batch header (76 B) + encoded diff. One
  max-size explicit record encodes to ≤ 1,325 B.
- `MAX_BATCH` = 16 MiB per transaction diff (~12k max-size records). Split
  larger changes across transactions or checkpoint between them.
- There is no record-count cap: hosts bound growth with explicit
  `forget`/`clear` policy and checkpointing. The engine reports counts;
  it does not silently evict.

## Host responsibilities

- Clock supply and monotonicity across restarts.
- Backups (copy the file while no handle is open; or copy after `checkpoint`
  and keep the WAL until the next checkpoint).
- Tokenization, embeddings, feature schemas; the engine stores opaque bytes.
- Forgetting policy: retention scores feed host decisions; `forget` executes.
- Cross-platform quiesce around `checkpoint` on Windows.
