# Sensory Memory — Benchmark results

Reproduce with:

```console
cargo build --release -p sensory-cli
target/release/smem bench --max-exp 6 --payload 64   --dir /tmp
target/release/smem bench --max-exp 5 --payload 4096 --dir /tmp --durability periodic
target/release/smem theorems
```

**Environment:** 2 vCPU Intel Xeon @ 2.60 GHz (shared cloud sandbox), Linux,
release profile (`lto = "thin"`, `codegen-units = 1`), rustc 1.92. The numbers
are indicative. What matters is that they **don't change with n**.

## Thm 4.5 / 4.7: per-operation cost and footprint are independent of n

Payload 64 B, modalities round-robin. Each "read" is `get(k)` with a
retrievability check.

| n | in-memory register | in-memory read | persistent¹ register | persistent¹ read | RSS | `.smem` size |
|---:|---:|---:|---:|---:|---:|---:|
| 10³ | 108 ns | 65 ns | 493 ns | 69 ns | 1.2 MiB | 6.9 KiB |
| 10⁴ | 80 ns | 65 ns | 525 ns | 68 ns | 1.2 MiB | 6.9 KiB |
| 10⁵ | 73 ns | 68 ns | 465 ns | 67 ns | 1.2 MiB | 6.9 KiB |
| 10⁶ | 72 ns | 68 ns | 466 ns | 67 ns | 1.2 MiB | 6.9 KiB |

¹ `Durability::Buffered`: one `pwrite` per insert into the page cache.

- Per-op spread (n ≥ 10⁴) is ×1.11 in memory and ×1.13 persistent. Constant
  time: **Thm 4.5 holds**.
- RSS growth from 10⁴ to 10⁶ inserts is **0 bytes**. File size is constant:
  **Thm 4.7 holds, in memory and on disk**.
- Persistent throughput is about **2.1 M inserts/s** on one thread. 10⁶
  inserts issued 1 111 000 writes (142 MB) to a file that never grew.

Payload 4 KiB, `Durability::Periodic(100 ms)`:

| n | in-memory register | persistent register | read | `.smem` size |
|---:|---:|---:|---:|---:|
| 10³ | 140 ns | 1 423 ns | 65 ns | 97.4 KiB |
| 10⁴ | 144 ns | 1 247 ns | 69 ns | 97.4 KiB |
| 10⁵ | 147 ns | 1 272 ns | 77 ns | 97.4 KiB |

That's about 3 GB/s of sensory payload ingested durably, with constant memory.

## §6 protocol on the real implementation (`smem theorems`)

Theorem S3's empirical timing check (register + read):

| n | per-op |
|---:|---:|
| 10³ | 51.8 ns |
| 10⁴ | 54.0 ns |
| 10⁵ | 53.0 ns |
| 10⁶ | 53.5 ns |

Theorem S4: the stored-item count stays at 12 with a 787 776-byte arena from
100 to 100 000 pushes. The canonical `.smem` file stays at 898 496 bytes
across 100 000 inserts.

All checks of the reference protocol ([`verification/verify_sensory.py`](../../../verification/verify_sensory.py)) pass
against the production code.
