# memory-systems — the façade

One stable API space over the four shipped memory engines of this repository.

| Layer | Crate it wraps | Durable format | Core guarantee |
|---|---|---|---|
| sensory | `sensory-memory` | `.smem` | `O(1)` ring access, exponential decay, crash-safe slots |
| short-term | `short-term-memory` | `.stmem` | `O(1)` FIFO, decay + interference, double-bank commits |
| working | `working-memory` | `.wmem` | bounded Baddeley engine, atomic bank transactions |
| long-term | `long-term-memory` | `.ltm` | `O(log n)` retrieval, power-law forgetting, append log |

The engines stay exactly as shipped. This crate adds what an integrator needs and
none of them had on their own:

* **one lifecycle** — `MemorySystems::open(config, clock)` opens four volatile
  engines or the four native files, recovers each with its documented policy and
  then runs a cross-layer handshake so the four clocks share one timeline;
* **many models** — `MemoryLoader` creates, loads, unloads and forks named
  directories of all four native formats without inventing another file format;
* **one clock discipline** — a mutation for a layer happens at
  `max(clock_now, layer high-water mark)`, so restarting with an earlier wall
  clock still makes progress instead of failing with `clock_regression`;
* **one error type** — `MemoryError` with a stable `code()`, a `layer()`, a
  compatibility `layer_code()` and `retryable()`;
* **one set of DTOs** — `TraceReport`, `ChunkReport`, `WorkingItemReport`,
  `RecordReport`, … with JSON projections that hex-encode opaque bytes;
* **one pipeline** — `pulse()` (attention → short-term) and
  `observe()` (sense → attention → short-term → working memory), plus
  `consolidate_episodes()` (working → long-term episodic) as **one** durable
  transaction;
* **one registry** — `OPERATIONS` lists all 57 capabilities with their layer, kind,
  durability, cost and the surfaces that reach them (Rust, CLI, OpenAPI);
  `memctl catalog` prints it and `Documentation/openapi.json` is generated from it.

## Quick start

```rust
use memory_systems::{ClockMode, MemorySystems, Sense, Stimulus};

let mut mem = MemorySystems::new()?;                    // volatile, manual clock
mem.sense(&Stimulus::new(Sense::Iconic, b"frame", 1))?;
mem.pulse()?;                                           // → short-term
mem.speak(&[b"hello", b"memory"], 400_000_000, 42)?;    // → phonological loop
mem.remember_semantic(b"agent/name", b"atlas", None)?;  // → long-term
assert_eq!(mem.recall_episodic_or_semantic(b"agent/name")?.unwrap().value, b"atlas");
```

Durable deployment:

```rust
use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence};

let config = MemoryConfig { persistence: Persistence::dir_every_write("/var/lib/agent"), ..MemoryConfig::default() };
let mut mem = MemorySystems::open(config, ClockMode::system())?;
mem.remember_episodic(b"episode/1", b"...", None)?;      // one synced transaction
mem.commit()?;                                          // short-term bank + sensory sync
assert!(mem.health().durable_handles_usable);
```

## `memctl`

```console
cargo run -p memory-systems --bin memctl -- catalog
cargo run -p memory-systems --bin memctl -- --dir /tmp/agent demo --json
cargo run -p memory-systems --bin memctl -- --dir /tmp/agent inspect
cargo run -p memory-systems --bin memctl -- openapi --write   # Documentation/openapi.json
```

## Documentation

The integration contract lives under [`Documentation/`](../Documentation/README.md):
architecture, API reference, data model, CLI, errors, durability, costs, the
OpenAPI document, and the AGI integration guide.

## Design rules

1. No new memory model — composition only, no fifth decay law, no hidden thread.
2. No hidden work — every durable write is an explicit documented transaction.
3. The engines remain reachable (`sensory_engine()`, `short_term_engine()`,
   `working_engine()`, `long_term_engine()`), so the façade is never a ceiling.
4. Everything is registered and machine-checkable; tests assert that the
   registry, the Rust surface, the CLI and `Documentation/openapi.json` agree.

## Standards

`#![forbid(unsafe_code)]`, standard library only, edition 2021, MSRV 1.89 —
the same bar as the four engines. `cargo fmt --check`, `cargo clippy -D warnings`
and `cargo doc -D warnings` are enforced in CI.
