# Benchmarks

Non-gating performance measurement on the **production engine** (release build).
These numbers are illustrative of the engineered complexity claims (Thm 4.6/4.7);
they are not correctness assertions. Measurements are from the local nightly
Rust toolchain (1.92.0) on the CI-equivalent release profile (`lto = "thin"`,
`codegen-units = 1`).

## Latency: RAM FIFO enqueue + peek

Capacity 7, 32-byte chunks. `stmem bench` drives `enqueue_single` + `peek` and
reports wall time. Per-op cost is **constant** (O(1)) — it does not grow with the
number of operations performed, because the queue spine is a fixed `[Option<Chunk>; 9]`
ring with no per-operation heap allocation.

| Ops | Total | Per op | Resident | Encoded bytes |
|---|---|---|---|---|
| 10³ | 0.020 ms | 20.3 ns | 7/7 | 140 |
| 10⁴ | 0.194 ms | 19.4 ns | 7/7 | 140 |
| 10⁵ | 1.994 ms | 19.9 ns | 7/7 | 140 |
| 10⁶ | 20.126 ms | 20.1 ns | 7/7 | 140 |

The flat ~20 ns/op across four orders of magnitude confirms O(1) enqueue and
peek, and the resident footprint stays at exactly 7 chunks / 140 bytes regardless
of how many items flow through the ring.

Reproduce:

```sh
stmem bench --max-exp 6 --dir /tmp
```

## Footprint: bounded resident bytes

For each capacity, the store is filled with 256-byte chunks past capacity and the
encoded resident bytes are measured. The footprint never exceeds the configured
`payload_bound` (`C × max_bytes`).

| Capacity | Resident chunks | Encoded bytes | Bound |
|---|---|---|---|
| 3 | 3/3 | 780 | 12,288 |
| 4 | 4/4 | 1,040 | 16,384 |
| 7 | 7/7 | 1,820 | 28,672 |
| 9 | 9/9 | 2,340 | 36,864 |

The resident bytes scale linearly with capacity and stay far below the bound; the
gap is unused slot capacity and fixed per-chunk framing overhead. Because `C` and
`B` have enforced hard bounds, RAM content is bounded independent of input history.

Reproduce:

```sh
cargo run --release --example benchmark
```

## Durability: dual-bank `.stmem` commit

`stmem bench` also measures durable commit throughput: writing the inactive bank
and `sync_all()`ing the file. This is I/O-bound and depends on the storage medium
and filesystem; it is **not** a CPU-complexity claim.

| Metric | Value |
|---|---|
| 64 commits | 11.841 ms total |
| Per commit | 0.185 ms |

Each commit writes a complete bounded bank and calls `sync_all()`, giving a
durable point-in-time snapshot. There is no per-operation journal or unbounded
history.

## What these benchmarks do and do not show

- **Show:** the FIFO ring operations are O(1) and the resident footprint is bounded
  by `C·B`, on the real implementation.
- **Do not show:** any claim of AGI or biological fidelity. Algorithmic complexity
  is engineered (fixed-size ring, bounded slots) and measured, not assumed by the
  language.
- Hardware, OS, and filesystem differences will shift absolute numbers; the
  complexity-class conclusions (flat per-op cost, bounded footprint) are what matter.
