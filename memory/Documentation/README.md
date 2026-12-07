# Documentation — the memory architecture's integration contract

This directory is the **normative, AGI-facing documentation** of the repository.
It describes the four shipped memory engines as one architecture, exposes their
public surfaces in one API space, and states precisely what a host may call, what
it may rely on, and what is deliberately left to the host.

Everything here describes code that ships in this repository. Nothing here is a
proposal, a roadmap or a research prototype:

| Engines (unchanged, each independently verified) | Facade (new, this layer) | Generated artifacts |
|---|---|---|
| `Sensory-Memory/` — Vol. I | `facade/` → crate `memory-systems` | `openapi.json` |
| `Short-Term-Memory/` — Vol. II | `memctl` operations console | — |
| `Working-Memory/` — Vol. III | three shipped bridges, re-exported | — |
| `Long-Term-Memory/` — Vol. IV | | |

## Read in this order

| Document | What it answers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | What the system is, end to end: papers, engines, bridges, facade, surfaces, data flow, recovery, concurrency, and why a facade exists. |
| [API-REFERENCE.md](API-REFERENCE.md) | The complete API space: every operation, its Rust signature, semantics, parameters, returns, errors, cost, durability and CLI/HTTP surface. **Normative.** |
| [AGI-INTEGRATION.md](AGI-INTEGRATION.md) | How an AGI host wires its cognitive loop to this system: recipes, tool-calling mapping, concurrency, capacity planning, anti-patterns. |
| [DATA-MODEL.md](DATA-MODEL.md) | Every DTO and JSON shape, byte/hex conventions, identities, clocks, bounds, and the durable formats. |
| [CLI.md](CLI.md) | `memctl` — one binary over the whole architecture: commands, flags, exit codes, worked examples. |
| [ERRORS.md](ERRORS.md) | One error model: stable codes, layers, retry policy, numeric compatibility with the shipped C ABI. |
| [DURABILITY.md](DURABILITY.md) | Exactly what is durable when: per-layer commit semantics, crash matrix, recovery policies, locks, poison handling. |
| [MODEL-LOADER.md](MODEL-LOADER.md) | Production lifecycle for many named, independently persisted systems, native-format loading and safe disk-backed forks. |
| [COMPLEXITY.md](COMPLEXITY.md) | The cost model the papers prove and the engines measure, plus the facade's own overhead (none asymptotically). |
| [openapi.json](openapi.json) | OpenAPI 3.1 description of the same operations, **generated** from the capability registry. |

## The API space in one paragraph

`MemorySystems` is one type with one lifecycle (`open`), one clock, one error
type, one set of DTOs and five groups of operations: **sensory** (register,
read, attend, forget), **short-term** (enqueue, inspect, rehearse, recall,
commit), **working** (speak, observe, rehearse, manipulate, bind, executive
control), **long-term** (explicit episodic/semantic, implicit
procedural/priming/conditioning, ordered scans, consolidation), and
**system/pipeline** (one-call `observe`, `pulse`, `consolidate_episodes`,
`commit`, `checkpoint`, `stats`, `health`, `catalog`). Every one of those
operations is listed in the registry (`OPERATIONS`) with its layer, kind,
durability, cost and the surfaces that can reach it; the registry is the single
source of truth from which the OpenAPI document, the `memctl catalog` output and
the tests are derived.

## What is exposed, and what is not

**Exposed** (documented, stable, tested):

* all four engines behind one facade, including their full read surface;
* the read-only engine handles themselves
  (`sensory_engine()`, `short_term_engine()`, `working_engine()`,
  `long_term_engine()`), so no capability of an engine is hidden;
* the three bridges — sensory→short-term (`SensoryToStm`, `SensoryProvenance`),
  short-term→working (`promote`), working→long-term (`consolidate_episodic`,
  `consolidate_episodic_transaction`);
* durable open/recover/commit/checkpoint/flush for all four layers;
* observability (`stats`, `health`) and self-description (`catalog`, OpenAPI);
* the operations console (`memctl`) and the C ABI that the sensory and
  short-term engines already ship (see their headers under
  `Sensory-Memory/crates/sensory-ffi/include/` and `Short-Term-Memory/include/`).

**Not exposed, by design** (documented here so integrators stop looking):

* no embeddings, vector search, tokenization, ranking or schemas — keys and
  values are **opaque bytes** and the host owns models and features;
* no network server, async runtime, background thread or timer anywhere in the
  workspace (standard library only; `#![forbid(unsafe_code)]` in the facade and
  all four engines except the two FFI crates, which isolate `unsafe`);
* no autonomous forgetting — a retention score is data; deletion is an explicit
  operation (`forget`, `clear`, `forget_expired`, `dequeue`);
* no fifth memory model, no hidden cache, no implicit paging: the facade adds
  composition and discipline, never another decay law;
* no facade-owned on-disk format — the four native formats
  (`.smem`, `.stmem`, `.wmem`, `.ltm`) are the durable contract.

## Keeping this documentation true

The documentation is not maintained by hand against hopes; it is checked:

1. `facade/src/catalog.rs` is the registry. It cannot drift from the API because
   the OpenAPI document is generated from it and the tests compare the two.
2. `facade/tests/api_space.rs` asserts: unique ids, every layer covered, every
   operation reachable from at least one surface, every operation present in the
   OpenAPI document, and `Documentation/openapi.json` byte-identical to the
   generator output.
3. `facade/tests/architecture.rs` exercises every documented behaviour
   end-to-end (39 tests: decay arithmetic, FIFO bounds, articulation budgets,
   spacing effect, the three implicit laws, consolidation, restart recovery,
   restart-with-an-earlier-clock, lock contention, read-only stores, the clock
   bookkeeping, and the read-only engine handles), and `facade/tests/cli.rs`
   spawns the real `memctl` binary to assert exit codes, the JSON envelope and
   state written by one process being read by the next.
4. The CI workflow `.github/workflows/memory-systems.yml` runs a persistent
   end-to-end job (`memctl demo`, `health`, `inspect`, `memory`, `checkpoint`)
   so the CLI examples in these pages are executed on every change.

Regenerate the OpenAPI document with:

```console
cargo run -p memory-systems --bin memctl -- openapi --write   # regenerate
cargo run -p memory-systems --bin memctl -- openapi --check    # verify, non-zero if stale
```

## Conventions used throughout

* **Time** — `u64` nanoseconds on one monotonic timeline. Every instant in every
  document and payload is in that unit unless a field name says otherwise
  (`*_ms`, `*_secs`).
* **Opaque bytes** — keys, values, atoms, percepts and items are byte strings.
  In JSON they are **lower-case hex** (`*_hex`), never lossy UTF-8.
* **Identities** — nonzero `u64` per layer, never reused in a lineage.
  Provenance tokens are `u128` and are rendered as 32 hex digits.
* **Scores** — `f64` in `[0, 1]`. They are observations, not deletion decisions.
* **Costs** — `O(1)`, `O(log n)`, `O(C)` (bounded capacity), `O(request)`.
* **Durability** — `volatile`, `process-crash`, `power-loss`, defined in
  [DURABILITY.md](DURABILITY.md).
