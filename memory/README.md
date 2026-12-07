# Memory Systems — Complete Mathematical Papers (Verified)

## Contents

This archive contains five formal mathematics papers covering the complete human memory architecture, each verified computationally before formalization.

### Papers (`papers/`)

| File | Title | Coverage |
|------|-------|----------|
| `01_sensory_memory.md` | Canonical Sensory Memory | Iconic, echoic, haptic — exponential decay, ring buffer, O(1) |
| `02_short_term_memory.md` | Short-Term Memory | Miller 7±2 / Cowan 4±1, Peterson decay, rehearsal, chunking, O(1) FIFO |
| `03_working_memory.md` | Working Memory | Baddeley model (PL, VSSP, CE, EB), O(1) manipulation |
| `04_long_term_memory.md` | Long-Term Memory | Explicit (episodic/semantic) + Implicit (procedural/priming/conditioning), power-law forgetting, O(log n) retrieval |
| `05_verdict_implementation_language.md` | Implementation Verdict | Rust vs C++ — **Verdict: Rust** (69 vs 53) |

### Verification (`verification/`)

Each paper's theorems were verified by executable protocols before writing:

- `verify_sensory.py` → `sensory_output.txt` (6 theorems)
- `verify_stm.py` → `stm_output.txt` (7 theorems)
- `verify_wm.py` → `wm_output.txt` (8 theorems)
- `verify_ltm.py` → `ltm_output.txt` (9 theorems)

All protocols passed. Complexity constraints ($O(n)$ / $O(1)$ / $O(\log n)$, no quadratic bloat) confirmed empirically across $10^3$–$10^6$ operations.

## Constraints Satisfied

- ✅ Every operation is $O(1)$ or $O(\log n)$ (subset of $O(n)$/$O(1)$/$O(\log n)$)
- ✅ No quadratic ($O(n^2)$) structures or operations
- ✅ Each theory verified end-to-end before formalization
- ✅ Cross-referenced against academic literature (Sperry, Miller, Cowan, Baddeley, Tulving, Squire, Ebbinghaus, Wickelgren, Peterson, Rescorla–Wagner)
- ✅ Formal academic style throughout

## Verdict

**Implementation language: Rust** — unconditional. See `05_verdict_implementation_language.md`.

## Implementation

**Vol. I (Sensory Memory) is implemented** as a production Rust component in
[`Sensory-Memory/`](Sensory-Memory/). That directory is a self-contained
Cargo workspace:

| Path | What it is |
|---|---|
| `Sensory-Memory/crates/sensory-memory` | the library: tri-modal decay ring buffers, `.smem` persistence, attention, with zero dependencies |
| `Sensory-Memory/crates/sensory-ffi` | C ABI (`libsensory_memory_ffi` + `include/sensory_memory.h`) |
| `Sensory-Memory/crates/sensory-cli` | `smem` operations tool (`inspect`, `verify`, `theorems`, `bench`, …) |
| `Sensory-Memory/docs/sensory/` | architecture and traceability, the `.smem` format spec, benchmarks |

```console
cd Sensory-Memory
cargo test --workspace            # 80+ tests: theorems, persistence, crash recovery, concurrency
cargo run --release -p sensory-cli -- theorems   # §6 protocol on the real implementation
```

**Vol. III (Working Memory)** is implemented in
[`Working-Memory/`](Working-Memory/): a bounded four-component Baddeley engine,
explicit phonological rehearsal/decay, independent visual storage, executive
controls, multimodal binding, a durable `.wmem` format and an operations CLI.
It includes an optional adapter from the shipped [STM](Short-Term-Memory/) API.
See its README for installation, mathematical interpretations, limits and usage.

```console
cd Working-Memory
cargo test --workspace --all-targets --locked
cargo run --release --locked --example benchmark
```

**Vol. IV (Long-Term Memory)** is implemented in
[`Long-Term-Memory/`](Long-Term-Memory/): the five subsystems of the paper —
explicit episodic and semantic stores with power-law forgetting
`R=(1+t)^-c`, spacing-effect review and bounded systems consolidation; and
implicit procedural (power law of practice), priming and Rescorla–Wagner
conditioning stores — behind an `O(log n)` retrieval engine with a durable,
append-log `.ltm` format, an operations CLI and a WM→LTM consolidation
adapter. See its README for the mathematical interpretations, limits and usage.

```console
cd Long-Term-Memory
cargo test --workspace --all-targets --locked
cargo run --release --locked --example benchmark
cargo run --locked -p long-term-memory-integration -- /tmp/handoff.ltm
```

## Integration façade — one API space for AGI hosts

The four engines above are complete on their own. [`facade/`](facade/) is the
**fifth workspace** of the repository: one stable API space over all of them,
shipped as the crate `memory-systems` plus the `memctl` operations console.

| It gives you | Instead of |
|---|---|
| `MemorySystems::open(config, clock)` | four builders, four files, four recovery policies |
| one clock discipline (never regresses a layer) | a sensory clock plus three explicit `now` arguments |
| one `MemoryError` with stable codes and `retryable()` | four unrelated error enums |
| one set of DTOs (`TraceReport`, `ChunkReport`, `WorkingItemReport`, `RecordReport`, …) | four layer-specific structs |
| one pipeline: `pulse()`, `observe()`, `consolidate_episodes()` | three bridges and three signatures |
| one registry (`OPERATIONS`) + generated OpenAPI + `memctl catalog` | four READMEs to reconcile by hand |

```console
cargo test --workspace                      # façade: unit, integration and doc tests
cargo run --release -p memory-systems --bin memctl -- catalog
cargo run --release -p memory-systems --bin memctl -- demo --json
```

For hosts managing several agents or experimental branches, the façade also
ships `MemoryLoader`: it creates and loads as many named, independent model
directories as needed, validates all four native store formats, and can fork a
loaded model into a separate durable directory. See
[`Documentation/MODEL-LOADER.md`](Documentation/MODEL-LOADER.md).

```rust
use memory_systems::{ClockMode, MemorySystems, Sense, Stimulus};

let mut mem = MemorySystems::new()?;                        // volatile, deterministic clock
mem.sense(&Stimulus::new(Sense::Iconic, b"frame", 1))?;      // sense
mem.pulse()?;                                                // attend → short-term
mem.speak(&[b"hello"], 400_000_000, 7)?;                     // working memory
mem.remember_semantic(b"agent/name", b"atlas", None)?;       // long-term, durable
# Ok::<(), memory_systems::MemoryError>(())
```

### Integration documentation (`Documentation/`)

Everything an AGI integration needs, written against shipped code and checked by
tests and CI:

| Document | Contents |
|---|---|
| [`Documentation/README.md`](Documentation/README.md) | the index, conventions, and what is exposed vs. intentionally not |
| [`ARCHITECTURE.md`](Documentation/ARCHITECTURE.md) | the whole system end to end: layers, bridges, façade contract, recovery, concurrency |
| [`API-REFERENCE.md`](Documentation/API-REFERENCE.md) | **normative**: every operation with signature, semantics, errors, cost, durability, surfaces |
| [`AGI-INTEGRATION.md`](Documentation/AGI-INTEGRATION.md) | recipes, tool-calling mapping, capacity planning, clock discipline, anti-patterns |
| [`DATA-MODEL.md`](Documentation/DATA-MODEL.md) | every DTO and JSON shape, hex/byte conventions, identities, bounds |
| [`CLI.md`](Documentation/CLI.md) | `memctl` commands, flags, exit codes, worked examples |
| [`ERRORS.md`](Documentation/ERRORS.md) | stable error codes per layer, numeric compatibility, retry policy |
| [`DURABILITY.md`](Documentation/DURABILITY.md) | what is durable when, the crash matrix, locks, poison handling |
| [`COMPLEXITY.md`](Documentation/COMPLEXITY.md) | per-operation costs, capacity bounds, measured engine results |
| [`openapi.json`](Documentation/openapi.json) | OpenAPI 3.1, generated from the capability registry |

CI: [`.github/workflows/memory-systems.yml`](.github/workflows/memory-systems.yml)
— stable Linux/macOS/Windows (fmt, build, test, doc-test, clippy `-D warnings`,
doc), MSRV 1.89.0, `memctl` end-to-end runs across processes, and
`memctl openapi --check` so the committed OpenAPI document can never drift from
the capability registry.
