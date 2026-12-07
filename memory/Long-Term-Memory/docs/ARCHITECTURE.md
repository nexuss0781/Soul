# Long-Term Memory architecture

Paper of record: [`papers/04_long_term_memory.md`](../../papers/04_long_term_memory.md)
(Vol. IV). Every section below names the specification clauses it implements
and the engineering decisions that bind them to a production system.

## Substrate view

```
host agent (owns clocks, tokenization, feature schemas, policies)
   │  Rust API: Memory (RAM) / Store (durable) / unix_now()
   ▼
┌──────────────────────── Long-Term-Memory ────────────────────────┐
│ value.rs   Key/Value: bounded opaque byte strings (1..=256 /     │
│            0..=1024), lexicographic order                        │
│ memory.rs  five BTreeMap stores + equations + change journal +   │
│            diff (Entry/Branch, pub(crate))                       │
│            explicit  : episodic, semantic (shared record type)   │
│            implicit  : procedural, priming, conditioning         │
│ persistence.rs  .ltm append log, Store, CRC-32/IEEE, recovery,   │
│            checkpoint, host-facing durable transactions          │
│ bin/ltm.rs  operational CLI over the same public API             │
└──────────────────────────────────────────────────────────────────┘
   │  integration crate: working-memory → LTM episodic consolidation
   ▼
later AGI substrate components (read back via Store::memory())
```

## Paper traceability

| Paper clause (Vol. IV) | Implementation | Notes |
| --- | --- | --- |
| 4.2 Explicit episodic `(event,time,context,affect)` | `store_episodic`, `ExplicitRecord` | `(event,value)` are opaque bytes; time is the commit clock; context is the key; affect is host-encoded payload. Keys/values bounded, documented. |
| 4.3 Explicit semantic `(concept,relation,fact)` | `store_semantic` | Same record type, separate store: context-free facts. |
| 4.2/4.4 Power-law forgetting `R=(1+t)^-c`, `c≈0.5` | `power_retention`, `decay_exponent` | Exact equation; t in days from last review. Retention is a score; nothing is auto-deleted. |
| 4.5 Spacing effect `c_k=c0·d^k` | `review_*` | `reviews` counter drives `c=0.5·0.7^reviews`; review resets the clock. |
| 4.5 Consolidation (days–weeks) | `consolidate(now, max_items)` | Explicit, bounded, oldest-first, seven-day threshold; no background threads. |
| 4.6 Procedural `T(n)=a+b·n^-c` | `practice`, `predicted_time_secs` | `1+10·n^-0.4` s; strength `1-(1+n)^-0.4`. |
| 4.7 Priming latency reduction | `expose`, `prime_latency` | Fixed 50 ms facilitation, saturating at zero. |
| 4.8 Rescorla–Wagner `ΔV=αβ(λ−V)` | `condition(key, lambda, now)` | `αβ=0.15`; `lambda` per trial in `[0,1]` (0 = unrewarded decay). |
| O(log n) retrieval | `BTreeMap` per branch; `retrieve_*`, `*_range`, `*_prefix` | Worst-case logarithmic lookup; ordered scans are `O(log n + window)`. |
| O(1) implicit updates | `practice`/`expose`/`condition` | Single-record arithmetic; no scan. |

The exact decimal values from the paper (R(1)=0.7071, R(10)=0.3015,
R(100)=0.0995, R(1000)=0.0316; R30 spacing gains; T(1)=11 s … T(10000)=1.25 s;
V10=0.8031) are asserted against the compiled functions in `tests/model.rs`.

## Engineering decisions

- **RAM primary, durable overlay.** `Memory` is the complete engine;
  `Store` adds an append-log with checksummed batch commits. A RAM mutation
  never promises durability; `Store::transaction` does.
- **Bounded payloads.** Keys 1..=256 bytes, values 0..=1024 bytes, fixed-size
  inline storage (no heap per record). Hosts own tokenization/embeddings;
  larger content goes through host-level summarization (see OPERATIONS).
- **No autonomous processes.** Consolidation, review and forgetting are
  explicit calls. There is no background thread, timer, network or model.
- **Time discipline.** Every mutation takes `now` (monotonic ns). Regression
  is rejected atomically; reads at stale clocks are rejected as inconsistent
  views. The engine never invents time.
- **Retention ≠ deletion.** Forgetting is a retrieval-probability score.
  Removal (`forget`, `clear`) is always an explicit host decision.
- **Identity-free records.** Unlike WM (bounded 12-slot window with stable
  IDs), LTM is unbounded; records are addressed by content keys. Stats are
  telemetry only and never semantic identity.
- **Complexity honesty.** `BTreeMap` gives history-independent logarithmic
  lookup. A transaction whose diff overflows the change journal falls back
  to a whole-store comparison (same `O(n)` bound a full encode would pay);
  commits stay `O(delta)` bytes. The per-op cost is measured, not assumed
  (see VERIFICATION).

## What this component is not

Not an AGI, language model, embedding service, perception system, knowledge
graph, or autonomous consolidation daemon. It is the deterministic long-term
store other substrate components call. Biological fidelity is approximated by
the equations, not claimed as neural plausibility.
