# Complexity and capacity

The papers prove them, the engines measure them, the façade preserves them. This
page lists the guarantee per operation and the bounds that make it true.

## Cost model

| Class | Definition | Where |
|---|---|---|
| `O(1)` | work independent of history | sensory slots, STM FIFO, WM arrays |
| `O(log n)` | ordered lookup in a balanced tree | long-term stores (`BTreeMap`) |
| `O(C)` | over a constant capacity (`C_m`, `C_total = 23`, STM `C ≤ 9`, WM 4+4+4) | scans of bounded stores |
| `O(request)` | proportional to bytes/items the caller supplied | payload copies, durable batch size |

`n` is the number of long-term records. Nothing is `O(n²)`, nothing scans an
unbounded store on a hot path, and nothing allocates proportionally to history.

## Per-operation guarantees

| Operation | Cost | Bound it relies on |
|---|---|---|
| `sense` / `sense_at` | `O(1)` | fixed ring + slot arena (Theorem 4.5) |
| `last_trace` | `O(1)` | recency index |
| `retrievable`, `snapshot` | `O(C_total)` | `C_iconic ≤ 12`, `C_echoic ≤ 5`, `C_haptic ≤ 6` |
| `attend`, `pulse` | `O(C_total·log C_total)` | bounded candidate list, one lock per modality |
| `forget_trace` | `O(C_m)` | ring scan |
| `forget_expired` | `O(C_total)` | ring scan |
| `enqueue`, `dequeue` | `O(1)` queue + `O(request)` copy | ring slots |
| `short_term_chunks`, `recall` | `O(C)` | `C ≤ 9` |
| `rehearse` | `O(C)` | ring scan for the identity |
| `speak`, `observe_visual`, `manipulate`, `bind`, `unbind`, `focus`, `coordinate`, `inhibit` | `O(1)` | fixed arrays of 4 |
| `working_items`, `bindings`, `executive` | `O(C)` | 4 + 4 + 4 |
| `remember`, `recall`, `review`, `forget`, `practice`, `expose`, `condition` | `O(log n)` | `BTreeMap` point operations |
| `scan`, `records` | `O(log n + k)` | ordered range, `k ≤ limit` |
| `consolidate(max_items)` | `O(n)` scan, `O(max_items)` promotions | explicit, bounded pass |
| `consolidate_episodes` | `O(4)` | working memory holds ≤ 8 items |
| `commit` (short-term) | `O(request)` | fixed bank size |
| `commit` (sensory) | `O(request)` | sync of written slots |
| `checkpoint` | `O(n)` | full-state rewrite, explicit |
| long-term transaction | `O(delta)` bytes | append log, not a snapshot |
| `stats`, `health` | `O(C)` | bounded snapshots |

## The façade's own overhead

* one clock read per call (`O(1)`);
* one high-water comparison per call (`O(1)`);
* one `Memory::clone()` per working/long-term mutation — the engines already
  require a candidate snapshot for transactional safety, so this is their cost,
  not an added one (working memory is fixed-size; long-term is a `BTreeMap` clone,
  which is the engine's documented transactional design);
* DTO construction proportional to the result the caller asked for.

No allocation proportional to history, no unbounded buffer, no background work.

## Capacity by layer

| Layer | Bound | Default | Overflow behaviour |
|---|---|---|---|
| sensory iconic | `C ≤ 12` (spec) or `Extended` policy up to 65 536 | 12 slots × 64 KiB stride | oldest slot overwritten, `evicted` reported |
| sensory echoic | `C ≤ 5` | 5 × 16 KiB | same |
| sensory haptic | `C ≤ 6` | 6 × 4 KiB | same |
| short-term | `3 ≤ C ≤ 9`, 4 B–64 KiB encoded, 1–256 items/chunk | 7, 4 KiB, 256 | oldest chunk displaced, `evictions` counter |
| working phonological | 4 items, ≤ 2 s articulation sum | 4 | oldest displaced, `evicted` reported |
| working visual | 4 items | 4 | oldest displaced |
| working bindings | 4 records | 4 | oldest record displaced |
| long-term | unbounded records | — | never evicts; retention decays |
| long-term record | key 1–256 B, value 0–1024 B | — | rejected (`ltm.invalid`) |

**Memory footprint (canonical):** sensory ≈ 12×64 KiB + 5×16 KiB + 6×4 KiB
(≈ 900 KiB) plus superblock/descriptors; short-term ≤ 9 chunks × ≤ 4 KiB;
working ≤ 12 × 1 KiB payload bytes in two 16 KiB banks; long-term is
`records × (key + value + ~100 B)` in RAM plus the append log on disk.

## Measured behaviour (from the engines' own benchmarks)

The engines ship benchmarks and CI measurement jobs; the numbers they publish are
the authoritative measurements:

| Engine | Measurement | Where |
|---|---|---|
| sensory | `O(1)` access across ring sizes; constant file size | `Sensory-Memory/docs/sensory/BENCHMARKS.md` |
| short-term | FIFO/decay across 10³–10⁶ ops | `Short-Term-Memory/BENCHMARKS.md` |
| working | engine operations, atomic checkpoint cost | `Working-Memory/examples/benchmark.rs`, CI |
| long-term | 1 000 000 mixed ops; lookup growth across 1000× store growth; one durable commit appends < 512 B regardless of store size; checkpoint compacted a 2 667-commit log to 88 181 bytes | `Long-Term-Memory/docs/VERIFICATION.md`, `todo.md` delivery report |

## Pre-allocation guidance

* sense with payloads sized to your slot configuration, not to your frame buffer;
* keep long-term keys short (they are the `BTreeMap` key and the log's index);
* call `checkpoint()` when the append log has grown well beyond a full snapshot;
* the short-term and working layers are fixed-size: budget them once, they never
  grow.
