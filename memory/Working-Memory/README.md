# Working Memory 1.0

A complete bounded working-memory component implementing the four subsystems of
[`papers/03_working_memory.md`](../papers/03_working_memory.md). Rust 1.89+,
standard library only, safe Rust throughout. It is a memory engine for host agents,
not an AGI, language model, perception system, or autonomous reasoning service.

## Delivered components

- **Phonological loop:** four bounded chunks, two-second exponential retention,
  explicit rehearsal, mixed-word articulation budget, FIFO displacement.
- **Visuospatial sketchpad:** four independent integrated feature bundles. Host
  perception encodes features; WM does not invent a vision representation.
- **Central executive:** single attentional focus, disjoint-modality coordination,
  enforced inhibition, identity-preserving update and bounded manipulation.
- **Episodic buffer:** four multimodal reference bindings with automatic source
  invalidation and optional opaque host long-term-memory tokens.
- **Persistence:** fixed 32,832-byte `.wmem` files, versioned little-endian format,
  two checksummed banks, exclusive process locking, durable transactions, recovery
  health reporting, and bounded semantic validation of untrusted input.
- **Operations:** `wmem` executable; Rust substrate API; separately packaged,
  lossless STM promotion adapter and an executable persistent handoff example.

No background threads, hidden rehearsal, network access, unbounded event log,
third-party crates, build scripts, unfinished methods, or runtime model downloads.

## Build and verify

```sh
cd Working-Memory
cargo build --release --workspace --locked
cargo test --workspace --all-targets --locked
cargo test --workspace --doc --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo doc --workspace --no-deps --locked
cargo run --release --locked --example benchmark
```

Official stable Linux/macOS/Windows and official 1.89 MSRV are covered by the
working-memory workflow. This does not rerun the shipped STM/sensory test suites.
The adapter links STM as a local dependency and tests only its WM handoff.

## Rust API

```rust
use working_memory::{Memory, Modality, Payload, Task};
let mut wm = Memory::new();
let spoken = wm.speak(Payload::single(b"turn left")?, 500_000_000, 42, 0)?.id;
let seen = wm.observe(Payload::single(b"object:17;x:3;y:2")?, 99, 0)?.id;
wm.coordinate(Task { id: 1, modality: Modality::Phonological },
              Task { id: 2, modality: Modality::Visual }, 0)?;
let episode = wm.bind(Some(spoken), Some(seen), Some(1234), 0)?;
assert!((wm.retention(spoken, 2_000_000_000)? - (-1f64).exp()).abs() < 1e-14);
wm.rehearse(spoken, 2_000_000_000)?;
assert_eq!(wm.retention(spoken, 2_000_000_000)?, 1.0);
assert_eq!(wm.binding(episode).unwrap().visual(), Some(seen));
# Ok::<(), working_memory::Error>(())
```

Use a Cargo path dependency on `working-memory`. For durable operation,
`Store::create(path)` or `Store::open(path)`, then
`store.transaction(|candidate| { /* checked Memory calls */ Ok(result) })`.
A returned success means the checkpoint was synced; a RAM `Memory` mutation alone
never promises durability. Read the committed snapshot through `store.memory()`.
See [integration and operations](docs/OPERATIONS.md) for clock, identity, concurrency,
error handling and crash-consistency contracts.

## Real command-line flow

```sh
W=target/release/wmem
$W create /tmp/agent.wmem
$W speak /tmp/agent.wmem 0 500000000 42 move left
$W observe /tmp/agent.wmem 0 99 red square
$W bind /tmp/agent.wmem 0 1 2 1234
$W inspect /tmp/agent.wmem 1000000000
$W rehearse /tmp/agent.wmem 1000000000 1
$W reverse /tmp/agent.wmem 1000000000 pl 1
$W verify /tmp/agent.wmem
cargo run --locked -p working-memory-integration -- /tmp/handoff.wmem
```

Paths must be new for creation. `wmem --help` lists every operation. CLI atoms are
UTF-8 arguments, maximum four at 256 bytes each; Rust accepts arbitrary bytes.
Inspection outputs hex to avoid terminal-control injection from stored content.

## Explicit limits and scientific interpretation

Each payload contains **1–4 atoms, at most 256 bytes each**; every store has four
slots and the whole engine has at most twelve resident chunks. The paper's
uncapped `floor(2s / articulation)` formula returns six for 0.3s, contradicting its
four-slot architecture. `word_capacity` exposes that formula; admission enforces
both the four-slot limit and the two-second sum of resident articulation durations.
Articulation applies to the entire admitted chunk, not to each feature atom.

PL retention is a score, not a random survival event or an automatic two-second
expiry. VSSP and EB have no invented decay laws. Same-modality coordination is a
resource conflict; this is not a claim to have measured human dual-task cost.
Bounded arrays and algorithms establish history-independent work; Rust ownership
alone does **not** prove complexity. File I/O, host callbacks and mutex waits are
not hard-real-time. Model limitations do not prevent use as a deterministic
systems component, but do not establish biological fidelity or AGI competence.

- [Architecture and paper traceability](docs/ARCHITECTURE.md)
- [Binary format](docs/FORMAT.md)
- [Integration, recovery and operations](docs/OPERATIONS.md)
- [Verification and measurements](docs/VERIFICATION.md)
