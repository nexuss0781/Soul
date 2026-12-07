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
