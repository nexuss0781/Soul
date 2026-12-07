# Long-Term Memory 1.0

A complete long-term-memory component implementing the five subsystems of
[`papers/04_long_term_memory.md`](../papers/04_long_term_memory.md). Rust 1.89+,
standard library only, safe Rust throughout. It is a memory engine for host agents,
not an AGI, language model, perception system, or autonomous reasoning service.

## Delivered components

- **Explicit memory:** episodic and semantic `BTreeMap` stores with worst-case
  `O(log n)` key lookup, ordered range/prefix retrieval, power-law retention
  `R = (1 + elapsed_days)^-c`, and spacing-effect review `c = 0.5 * 0.7^reviews`.
- **Consolidation:** explicit bounded promotion from labile to consolidated
  stage after seven days; no background threads or autonomous replay.
- **Implicit memory:** procedural power-law of practice, priming facilitation
  (fixed 50 ms), and Rescorla–Wagner conditioning, each `O(1)` per update.
- **Persistence:** versioned `.ltm` append-log with checksummed batch records,
  exclusive locking, torn-tail recovery, and checkpoint compaction.
- **Operations:** `ltm` executable; Rust substrate API; separately packaged
  WM→LTM consolidation adapter and an executable persistent handoff example.

No background threads, hidden rehearsal, network access, unbounded event log,
third-party crates, build scripts, unfinished methods, or runtime model downloads.

## Build and verify

```sh
cd Long-Term-Memory
cargo build --release --workspace --locked
cargo test --workspace --all-targets --locked
cargo test --workspace --doc --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo doc --workspace --no-deps --locked
cargo run --release --locked --example benchmark
```

Official stable Linux/macOS/Windows and official 1.89 MSRV are covered by the
long-term-memory workflow. This does not rerun the shipped sensory/STM/WM suites.
The adapter links WM as a local dependency and tests only its LTM handoff.

## Rust API

```rust
use long_term_memory::{Key, Memory, Value};
let mut ltm = Memory::new();
let key = Key::new(b"paris")?;
ltm.store_semantic(key, Value::new(b"capital of France")?, 0)?;
assert_eq!(ltm.retention_semantic(&key, 0)?, 1.0);
let day = long_term_memory::DAY_NS;
assert!((ltm.retention_semantic(&key, day)? - 2f64.powf(-0.5)).abs() < 1e-14);
ltm.review_semantic(&key, day)?;
assert_eq!(ltm.retrieve_semantic(&key, day)?.unwrap().value().bytes(), b"capital of France");
# Ok::<(), long_term_memory::Error>(())
```

Use a Cargo path dependency on `long-term-memory`. For durable operation,
`Store::create(path)` or `Store::open(path)`, then
`store.transaction(|candidate| { /* checked Memory calls */ Ok(result) })`.
A returned success means the batch was appended and synced; a RAM `Memory`
mutation alone never promises durability. Read the committed snapshot through
`store.memory()`. See [integration and operations](docs/OPERATIONS.md) for
clock, identity, concurrency, error handling and crash-consistency contracts.

## Real command-line flow

```sh
L=target/release/ltm
$L create /tmp/agent.ltm
$L store-semantic /tmp/agent.ltm 0 paris "capital of France"
$L retrieve /tmp/agent.ltm 0 semantic paris
$L review /tmp/agent.ltm 86400000000000 semantic paris
$L inspect /tmp/agent.ltm 86400000000000
$L verify /tmp/agent.ltm
$L checkpoint /tmp/agent.ltm
cargo run --locked -p long-term-memory-integration -- /tmp/handoff.ltm
```

Paths must be new for creation. `ltm --help` lists every operation. CLI keys
and values are UTF-8 arguments; Rust accepts arbitrary bytes. Inspection
outputs hex to avoid terminal-control injection from stored content.

## Explicit limits and scientific interpretation

Keys are **1–256 bytes**; values are **0–1024 bytes**. Total storage is `O(n)`
with `O(log n)` lookup; no capacity cap is imposed, so hosts must bound growth
with explicit `forget`/`clear` and checkpoint policy. Retention is a score,
not a random survival event or an automatic deletion threshold. Consolidation
uses a seven-day engineering threshold; the paper specifies only days–weeks.
Procedural strength and priming latency are deterministic functions of counts,
not measured human performance. `BTreeMap` ordering and algorithms establish
history-independent work; Rust ownership alone does **not** prove complexity.
File I/O, host callbacks and mutex waits are not hard-real-time. Model
limitations do not prevent use as a deterministic systems component, but do
not establish biological fidelity or AGI competence.

- [Architecture and paper traceability](docs/ARCHITECTURE.md)
- [Binary format](docs/FORMAT.md)
- [Integration, recovery and operations](docs/OPERATIONS.md)
- [Verification and measurements](docs/VERIFICATION.md)
