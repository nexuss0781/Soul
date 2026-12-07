# Short-Term Memory (Vol. II)

Bounded, engineered short-term memory with exponential decay, explicit
rehearsal, chunking, stable IDs and crash-recoverable `.stmem` snapshots.
This is a faithful Rust implementation of the *short-term memory* design, **not**
working memory, long-term memory, or an AGI.

The component is self-contained with **no external runtime or build dependencies**
beyond the Rust standard library. It ships as a Cargo workspace with three crates
plus a `.stmem` operations CLI:

| Crate | Path | Role |
|---|---|---|
| `short-term-memory` | `src/` | Core engine: `Memory`, `Store`, `Config`, `Chunk`, `Decay` |
| `short-term-memory-ffi` | `ffi/` | C ABI (`extern "C"`) + public C header |
| `short-term-memory-integration` | `integration/` | Sensory Memory (Vol. I) → STM → downstream adapter |
| `stmem` (binary) | `src/bin/stmem.rs` | `.stmem` operations tool (create/enqueue/…) |

The `Sensory-Memory` (Vol. I) library is **unchanged**. The integration crate
implements its existing `TransferSink` trait against the real STM library.

## Design in one paragraph

A `Memory` is a fixed-capacity FIFO ring (3–9 slots, default Miller 7) holding
owned, length-prefixed chunks of 1–256 raw items. Each chunk carries a stable
nonzero `u64` ID (monotonic, never reused, including across `clear`), an insertion
timestamp, a rehearsal timestamp, and an exposure baseline. Retention is a
**deterministic score in [0, 1]** computed from the selected decay model
(Peterson `exp(-λt)` or combined Waugh–Norman `exp(-at-b·I)`) — it is never a
random deletion event or a TTL. FIFO displacement, explicit `dequeue`, and
`clear` are the only removal mechanisms. Rehearsal is an **explicit** host action
that resets both the temporal clock and interference baseline for a chunk; there
is no background rehearsal during downtime. A `Store` wraps a `Memory` with an
exclusive OS advisory file lock and a dual-bank, CRC32-checksummed `.stmem` file;
RAM mutations become durable only when `commit()` returns success.

## Quick start

### Rust

```rust
use short_term_memory::{Config, Decay, Memory};

let cfg = Config::miller();                       // capacity 7, Peterson λ=0.10/s
let mut mem = Memory::new(cfg);

// Bind raw items into one chunk; each accepted chunk counts as one exposure.
mem.enqueue_single(b"attended trace", 1, 0).unwrap();

// Explicit rehearsal resets the chunk's clock.
mem.rehearse(1, 1_000_000_000).unwrap();

// Recall above a host-chosen retention threshold.
let recalled = mem.recall_above(0.5, 2_000_000_000).unwrap();
assert!(recalled.iter().any(|c| c.id() == 1));
```

### CLI

```sh
stmem create /tmp/demo.stmem --capacity 7
stmem enqueue /tmp/demo.stmem --item "frame-1" --now 0
stmem enqueue /tmp/demo.stmem --item "frame-2" --now 1000000000
stmem inspect /tmp/demo.stmem --now 2000000000 --json | python3 -m json.tool
stmem verify /tmp/demo.stmem
stmem rehearse /tmp/demo.stmem --all --now 2000000000
stmem theorems      # §6 verification protocol on the production engine
```

Exit codes: `0` success, `1` configuration/operational/usage error,
`2` `Error::Corrupt` (or `verify --strict` on a degraded store).

### C ABI

```c
#include "short_term_memory.h"

stm_config_t cfg;
stm_config_miller(&cfg);                 // STM_OK

stm_memory_t *mem = NULL;
stm_memory_new(&cfg, &mem);              // STM_OK

uint8_t payload[] = {0x41, 0x42};
stm_slice_t slice = {payload, sizeof(payload)};
uint64_t id = 0;
stm_memory_enqueue(mem, &slice, 1, 1, 0, 100, &id, NULL);   // STM_OK
stm_memory_rehearse(mem, id, 1000);                            // STM_OK
stm_memory_free(mem);
```

See `include/short_term_memory.h` and `scripts/ffi-smoke.sh` (compiled C smoke
test with `-Wall -Wextra -Werror`).

## Mathematical models

The paper's two numeric defaults are **separate, selectable** models — they are
not multiplied together silently:

| Model | Retention | Coefficients |
|---|---|---|
| Peterson | `exp(-λ·t)` | `λ = 0.10 /s` (half-life ≈ 6.93 s) |
| Combined (Waugh–Norman) | `exp(-a·t - b·I)` | `a = 0.05 /s`, `b = 0.08 /exposure` |

Custom finite nonnegative coefficients (including zero) are accepted. `t` is
elapsed time in seconds since the chunk's last rehearsal; `I` is the number of
intervening exposures (each accepted chunk counts as one for older chunks).
Retention is a deterministic score; chunks decayed to near zero **remain resident**
until displaced, dequeued, or cleared — underflow to zero is legitimate.

## Resource bounds

| Limit | Range | Default |
|---|---|---|
| Queue capacity `C` | 3–9 | 7 (Miller) / 4 (core) |
| Raw items per chunk `k` | 1–256 | 256 |
| Encoded bytes per chunk `B` | 4–65,536 | 4,096 |

RAM content is bounded by `C·(B + metadata)`, independent of input history.
FIFO pointer work is **O(1)**; chunk encode/copy is O(B + k). Enforced hard
bounds mean the engine cannot grow without bound. See `BENCHMARKS.md` for
measured latency and footprint.

## Durability (`.stmem`)

- `Store::create` uses create-new (never truncates an existing path).
- `Store::open` takes an **exclusive OS advisory file lock** for the handle's
  lifetime; a second cooperating opener fails with `Error::Busy`.
- RAM mutations are **not** durable until `commit()` returns success. A commit
  writes only the inactive fixed-size bank, then `sync_all()`.
- Reopen verifies each bank separately (CRC32 + structural invariants), selecting
  the highest valid generation. A torn/corrupt bank falls back to its predecessor
  and reports **degraded** recovery; no valid bank is an error.
- `verify --strict` exits `2` when the store recovered in a degraded state.
- CRC32 detects accidental corruption, **not** malicious rewriting or
  authentication. See `docs/FORMAT.md` for the exact wire layout and
  `docs/ARCHITECTURE.md` for the full engineering contract.

## Verification

The §6 verification protocol is implemented as an executable check on the real
production engine:

```sh
stmem theorems
# ALL 7 SHORT-TERM MEMORY THEOREMS VERIFIED ON PRODUCTION ENGINE
```

## Continuous integration

`.github/workflows/short-term-memory.yml` runs on every change to this component:
a matrix of `test` jobs across ubuntu/macos/windows (build, test, clippy, rustdoc,
`-p`-scoped `cargo fmt`), an MSRV (1.89) job, a C ABI smoke job (ubuntu/macos),
and a CLI end-to-end job (create/enqueue/inspect/verify/dump, corruption
detection, rehearsal/distraction/clear, bench). `RUSTFLAGS=-D warnings` and
`RUSTDOCFLAGS=-D warnings` are enforced throughout. The format check is scoped
to the STM packages so it never traverses the Sensory-Memory path dependency.

Theorems cover capacity bounds (4.1), Peterson decay / half-life (4.2), rehearsal
maintenance (4.3), chunking effective capacity (4.4), decay–interference (4.5),
and constant-time FIFO + bounded footprint (4.6, 4.7).

### Tests

| Suite | File | What it proves |
|---|---|---|
| Core invariants | `tests/core_invariants.rs` | FIFO order, capacity bounds, stable IDs, retention determinism, no panic |
| Persistence | `tests/persistence.rs` | Round trips, hostile/forged banks, torn commits, locking |
| Stress | `tests/stress.rs` | Model-based randomized invariants, concurrency, eviction churn, lock contention |
| CLI e2e | `tests/cli.rs` | Full lifecycle, JSON validity, corruption → exit 2, usage errors |
| FFI (Rust) | `ffi/tests/ffi.rs` | C ABI status codes, lifecycle, store recovery, `Busy` |
| FFI (C) | `ffi/tests/c/smoke.c` | Compiled C99 consumer of the ABI |
| Integration | `integration/tests/pipeline.rs` | Sensory → STM → downstream end-to-end |

Run everything locally:

```sh
RUSTFLAGS="-D warnings" cargo test --workspace --all-targets
RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
sh scripts/ffi-smoke.sh
```

## Honesty and scope

- Retention is a deterministic score, **not** random deletion. FIFO displacement
  and explicit `dequeue`/`clear` remove chunks; there is no unspecified automatic
  expiry threshold.
- Rehearsal is an explicit host action; no fictitious background rehearsal during
  process downtime. Exact unity holds only at reset instants, not forever.
- Fixed queue capacity alone does not bound payload memory: raw-item count and
  bytes per chunk are capped too. Rust does not automatically prove algorithmic
  complexity; the O(1) / bounded claims are engineered and measured, not assumed.
- Verification is evidence for this engineered component, not a claim of AGI or
  biological fidelity.

## License

MIT OR Apache-2.0.
