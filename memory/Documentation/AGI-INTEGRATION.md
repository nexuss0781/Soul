# AGI Integration Guide

How an AGI host — an agent loop, a robot controller, a simulation, an LLM
tool-calling runtime, a symbolic reasoner — uses this memory architecture.
Everything below is executable against the shipped crate; every operation named
here is in [API-REFERENCE.md](API-REFERENCE.md).

---

## 1. The mental model in five sentences

1. **Sensory memory is a decaying buffer, not a log.** You push percepts in; they
   are retrievable for a few hundred milliseconds (up to ~1.5 s for echoic); then
   they are gone unless attention selected them.
2. **Attention is the only door out of sensory memory.** `pulse()` is that door:
   it transfers the most salient traces into short-term memory with their
   provenance intact.
3. **Short-term memory is a bounded FIFO with a retention score.** It holds at
   most 9 chunks (7 by default); the oldest is displaced on overflow; rehearsal
   is explicit and resets the decay clock.
4. **Working memory is where thinking happens.** Four items per store, a
   two-second articulatory window, four bindings, and an executive that decides
   what is focused, what runs in parallel and what is inhibited.
5. **Long-term memory is durable and never forgets by itself.** Retention is a
   power law you can read (`retention`, `retention_long_term`); deletion is
   always an explicit `forget`/`clear`.

---

## 2. Choosing a storage configuration

| Deployment | Configuration | Rationale |
|---|---|---|
| unit tests, replay, simulation | `MemorySystems::new()` (volatile, manual clock) | fully deterministic; time is driven by `advance_ns` |
| single-process agent, best-effort durability | `Persistence::dir(path)` | sensory and short-term batch their syncs; WM/LTM commit per mutation |
| agent that must survive power loss | `Persistence::dir_every_write(path)` | every sensory write and STM commit syncs |
| inspection / audit tooling | `Persistence::dir(path)` + `short_term_read_only: true` | read a live agent's stores without mutating them |
| multi-process | one **process** owns the directory | file locks are exclusive for the life of a handle |

```rust
use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence, StoreDurability};

let config = MemoryConfig {
    persistence: Persistence { dir: "/var/lib/agent".into(), durability: StoreDurability::Cached },
    ..MemoryConfig::default()
};
let mut mem = MemorySystems::open(config, ClockMode::system())?;   // durable, cached syncs
# Ok::<(), memory_systems::MemoryError>(())
```

---

## 3. The standard cognitive loop

A tick of an agent, top to bottom. Every line is one documented operation.

```rust
use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence, Sense, Stimulus, ExplicitKind};

# let mut mem = MemorySystems::new()?;
# let percept: &[u8] = b"frame-0042";
// ── 1. perceive ───────────────────────────────────────────────────────────────
mem.sense(&Stimulus::new(Sense::Iconic, percept, 0).kind(1))?;   // camera 0, kind 1

// ── 2. attend + move into short-term memory (one call) ────────────────────────
let pulse = mem.pulse()?;            // salience order, limit 4, provenance packed
for chunk in mem.recall_short_term(0.2)? {  // what is still retrievable
    let _ = chunk.items;              // opaque bytes: your decoder owns meaning
}

// ── 3. think: working memory ──────────────────────────────────────────────────
let token = mem.speak(&[b"parse", b"input"], 350_000_000, 0)?;    // 350 ms word
mem.observe_visual(&[b"goal:reach-door"], 1)?;                     // sketchpad
mem.focus(7, memory_systems::WorkingModality::Visual)?;            // executive
let episode = mem.bind(Some(token.id), None, None)?;               // episodic buffer

// ── 4. remember: long-term memory ─────────────────────────────────────────────
mem.remember_episodic(b"episode/42", b"reached door", None)?;      // durable now
mem.practice(b"skill/navigate", None)?;                            // procedural
mem.expose(b"prompt/hint", None)?;                                 // priming

// ── 5. consolidate what working memory holds ─────────────────────────────────
let consolidation = mem.consolidate_episodes()?;                   // one transaction
# let _ = (pulse, episode, consolidation);
# Ok::<(), memory_systems::MemoryError>(())
```

**Cadence.** `sense` and `pulse` run at sensor rate (milliseconds). Working-memory
operations run at thought rate. Long-term writes run at decision rate — each one
is a synced transaction, so batch what you can into one `observe`/`pulse` cycle
rather than writing per percept. `consolidate_episodes` and `checkpoint` are
housekeeping: call them between episodes, not inside a tight loop.

---

## 4. Mapping the API space onto LLM tool calls

An LLM tool-calling host should expose **few, well-typed tools** rather than the
whole API. The registry in [openapi.json](openapi.json) gives you the operations
and their parameters; this is a recommended tool schema:

| Tool name | Façade operations | When the model should call it |
|---|---|---|
| `memory_observe` | `observe` (or `sense` + `pulse`) | a new percept or message arrived |
| `memory_recall` | `recall_episodic_or_semantic`, `scan`, `records` | it needs a known fact or a set of them |
| `memory_search_prefix` | `scan` with `ScanQuery::prefix` | it needs "everything about X" |
| `memory_remember` | `remember_episodic`, `remember_semantic` | something must persist past this episode |
| `memory_review` | `review` | a recalled fact turned out to be used/verified |
| `memory_forget` | `forget` | the host decided a fact is wrong or must be removed |
| `memory_attend` | `attend` / `pulse` | it wants to inspect what is currently salient |
| `memory_think` | `speak`, `observe_visual`, `bind`, `focus` | it composes an internal working set |
| `memory_skills` | `practice`, `procedure` | procedural knowledge is trained or queried |
| `memory_health` | `health`, `stats` | diagnostics, budget checks |

Two rules for tool bindings:

* **hex in, hex out.** Every byte field is hex-encoded in JSON (see
  [DATA-MODEL.md](DATA-MODEL.md)). Do not let a model invent bytes; let it
  reference host-owned keys.
* **never expose raw retention as a delete.** A retention score is information for
  the *host's* policy. Models must not be able to destroy long-term records by
  writing a low score; deletion is a separate, explicit tool.

---

## 5. Provenance: keeping the thread

Every hop preserves provenance without a side table:

```
sensory Trace.id ──packed──▶ STM chunk.source (u128) ──copied──▶ WM item.source ──prefix──▶ LTM key
```

* `short_term_memory_integration::SensoryProvenance::decode(chunk.source)`
  recovers `{ trace_id, modality, channel, kind }` from any STM chunk.
* working memory copies that `u128` verbatim into `Item::source`.
* `long_term_memory_integration::event_key` derives the LTM key from that `u128`
  (16 bytes big-endian) plus the first 240 bytes of the first atom.

Consequence: given any long-term episodic record you can key back to the WM item,
the STM chunk, and — if the sensory ring still holds it — the original percept.
That chain is what makes an agent's decisions auditable.

---

## 6. Capacity planning

| Layer | Bound | Default | What happens at the bound |
|---|---|---|---|
| sensory | per modality | 12 iconic / 5 echoic / 6 haptic slots | oldest slot overwritten; `evicted` reported |
| short-term | configured | 7 chunks, 4 KiB encoded, 256 items per chunk | oldest chunk displaced; `evictions` counter |
| working | fixed by the model | 4 + 4 items, 4 bindings | oldest item/record displaced; `evictions`/`invalidations` |
| long-term | unbounded records | key ≤ 256 B, value ≤ 1024 B | never evicts; retention decays, records remain |

Rules of thumb:

* keep sensory payloads small — the slot size *is* the memory footprint
  (capacity × slot stride); the canonical configuration is a few hundred KiB;
* the short-term queue is a **working set**, not an archive: if you need more than
  7 chunks, you need long-term memory;
* working memory is deliberately tiny (Miller/Cowan); treat `evicted` as a signal
  that the host tried to hold too much at once;
* the long-term store is a `BTreeMap` in RAM plus an append log on disk: plan RAM
  as `records × (key + value + ~100 B)` and disk as `records × delta bytes`, with
  `checkpoint()` to compact.

---

## 7. Clock discipline

* **Use one clock.** `ClockMode::system()` for real deployments,
  `ClockMode::manual()` for simulations. Never mix: an agent whose senses use the
  wall clock while its memory is driven by a manual clock writes records dated in
  the past or future of its own percepts.
* **The façade never regresses a layer.** A mutation happens at
  `max(clock_now, layer high-water mark)`. Restarting with a slower clock is safe.
* **Explicit instants are honoured when they are ahead.** Pass `at_ns` /
  `Some(at_ns)` when replaying recorded sessions — this reproduces the original
  ordering, including decay and the spacing effect.
* **Timers are the host's job.** There is no scheduler. If your policy is
  "rehearse every second", call `rehearse` per chunk from your loop; the engine
  also offers `rehearse_all` and `due_for_rehearsal` through
  `short_term_engine()` for read-only inspection of what is due.

---

## 8. Concurrency and lifetime

* One `MemorySystems` per process/thread, or one behind a `Mutex`. It is `Send`.
* The sensory engine alone is internally parallel (one lock per modality) and is
  safe to share **by reference** through `sensory_engine()` for reads.
* **Never** open the same directory twice in one process: the stores are
  exclusively locked, so the second open returns `MemoryError::Locked`
  (`retryable() == true`). That is a feature — it prevents two writers from
  corrupting one log.
* Drop order matters only in that the handles release file locks on drop; a
  clean shutdown should `commit()` first, then drop.

```rust
use std::sync::Mutex;
# use memory_systems::MemorySystems;
# let mem = MemorySystems::new()?;
let shared = Mutex::new(mem);
{
    let mut guard = shared.lock().expect("no poisoning in this design");
    guard.remember_semantic(b"k", b"v", None)?;
}
# Ok::<(), memory_systems::MemoryError>(())
```

---

## 9. Recovery: what happens after a crash

Open the same configuration again; each layer recovers by its own documented
policy and the facade reports it:

| Crash point | Sensory | Short-term | Working | Long-term |
|---|---|---|---|---|
| process killed, no sync | last buffered writes lost (Cached) | RAM-only mutations lost since last `commit()` | last committed bank | every committed transaction is present |
| power loss | writes since last `fdatasync` lost | same | same | same |
| torn write mid-commit | torn slot dropped, counted `corrupt` | other bank still valid | other bank still valid | torn **tail** truncated, `degraded = true` |
| bit rot mid-log | affected slots dropped | bank rejected | bank rejected | **refused** (`ltm.corrupt`) — truncation would destroy data |

Check `health()` at start-up and refuse to serve if `durable_handles_usable` is
false or a layer reports `degraded` when your policy forbids it. Details in
[DURABILITY.md](DURABILITY.md).

---

## 10. Anti-patterns

| Anti-pattern | Why it fails | Do instead |
|---|---|---|
| Treating sensory memory as a queue with a backlog | it is a fixed ring with decay; old percepts are gone | `pulse()` into STM at sensor rate |
| Using STM as an archive | 7 chunks; FIFO displacement | write episodes/records to LTM |
| Storing the model's raw strings as "semantics" | keys/values are opaque; nothing interprets them | the host owns tokenization and meaning |
| Assuming a low retention score deletes | retention is a score | call `forget` explicitly |
| Opening the same store from two processes | exclusive locks | one owner; share through the API |
| Calling `commit()` after every `sense` | that is what `EveryWrite` is for | choose the durability policy, not the call pattern |
| Driving a manual clock halfway | one timeline only | one `ClockMode` for the whole architecture |
| Expecting background consolidation | there is no scheduler | call `consolidate`/`consolidate_episodes` from your loop |

---

## 11. Minimal checklist for a new integration

- [ ] Choose `Persistence` and `StoreDurability`; create the directory.
- [ ] Choose one `ClockMode`; if manual, own the `advance_ns` cadence.
- [ ] At start-up: `health()`, verify `durable_handles_usable`, log recovery flags.
- [ ] Wire the loop: `sense`/`pulse` → working-memory ops → `remember*`.
- [ ] Decide your retention thresholds; keep them in host policy, not in calls.
- [ ] Map tools/CLI commands from the registry, not from guesses.
- [ ] Add housekeeping: `consolidate_episodes()` and `checkpoint()` between
  episodes, `consolidate(max_items)` on a timer.
- [ ] Handle `MemoryError::retryable() == false` as a hard stop for that layer.
