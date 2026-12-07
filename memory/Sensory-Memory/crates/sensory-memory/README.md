# sensory-memory

Production sensory memory for AGI systems. This crate implements
**Vol. I — A Canonical Mathematical Architecture for Sensory Memory**
([`papers/01_sensory_memory.md`](../../../papers/01_sensory_memory.md)).

- **Three independent modalities** with the canonical parameters:

  | modality | C | τ | t½ = τ ln 2 | T(ε=0.01) = −τ ln ε |
  |---|---|---|---|---|
  | iconic (visual) | 12 | 0.25 s | 0.1733 s | 1.1513 s |
  | echoic (auditory) | 5 | 1.50 s | 1.0397 s | 6.9078 s |
  | haptic (tactile) | 6 | 0.80 s | 0.5545 s | 3.6841 s |

- **Exponential decay** `A(t) = A₀ e^{−(t−t₀)/τ}`, retrievable iff `A(t) ≥ ε`.
- **O(1)** register and retrieval, with eviction by overwrite (ring buffer,
  Def 2.4).
- **Constant footprint**, in memory *and on disk*.
- **Crash-safe persistence** in the `.smem` binary format. One `pwrite` per
  insert, and no log or index to grow. A crash loses at most the one trace
  that was being evicted anyway. See [`docs/sensory/FORMAT.md`](../../docs/sensory/FORMAT.md).
- **Attentional transfer** (Sperling partial report) to downstream components
  through the `TransferSink` trait.
- **Zero dependencies**, `#![deny(unsafe_code)]`, `Send + Sync`, with one lock
  per modality (Axiom 3.1).

## Usage

```rust
use sensory_memory::{AttentionRequest, Cue, Modality, SensoryMemory, Stimulus};

let mem = SensoryMemory::builder().open("agent.smem")?;          // create or recover

mem.register(Modality::Iconic, &Stimulus::new(&frame).channel(cam))?;
mem.register(Modality::Echoic, &Stimulus::new(&pcm).intensity(0.6))?;

let newest = mem.get(Modality::Iconic, 0);                        // k-th most recent, O(1)
let to_stm = mem.attend_collect(&AttentionRequest::new().limit(4))?; // most salient 4
let cued   = mem.partial_report(Modality::Iconic, 2);             // Sperling cue: channel 2
mem.close()?;
```

Builder options:

| Option | Values |
|---|---|
| storage | `.open(path)` (persistent) / `.in_memory()` |
| `durability` | `Buffered`, `Periodic(d)` (default 100 ms), `EveryWrite` |
| `open_mode` | `OpenOrCreate` (default), `CreateNew`, `OpenExisting` |
| `recovery` | `RealTime` (default: decay continues while offline), `Resume` (time frozen) |
| `param_policy` | `Strict` (default), `AdoptStored` |
| `read_only` | shared-lock view that never writes |
| `clock` | `SystemClock` (default) or `ManualClock` for simulation |
| `max_payload(m, bytes)` | slot payload size per modality (defaults 64 / 16 / 4 KiB) |
| `capacity_policy` | `Specification` (enforces Thm 4.4) / `Extended` (research) |

A complete program feeding a 7-chunk STM is in
[`examples/sensor_to_stm.rs`](examples/sensor_to_stm.rs):
`cargo run -p sensory-memory --example sensor_to_stm`.

## Tooling

- `smem` CLI (`crates/sensory-cli`) provides `create`, `push`, `dump`, `stats`,
  lock-free `inspect`/`verify` (text or JSON), `theorems` (the §6 verification
  protocol run against this implementation), and `bench`.
- C ABI (`crates/sensory-ffi`) ships `libsensory_memory_ffi` and
  `include/sensory_memory.h`. Run `scripts/ffi-smoke.sh` to build it and test
  it with a C program.

## Documentation

- [Architecture, traceability matrix, theory extensions](../../docs/sensory/ARCHITECTURE.md)
- [`.smem` binary format specification](../../docs/sensory/FORMAT.md)
- [Benchmark results](../../docs/sensory/BENCHMARKS.md)
