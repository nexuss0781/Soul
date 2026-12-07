# Error model

One error type for four engines: `MemoryError`. It keeps the subsystem, a stable
string code, a numeric compatibility code, the retry decision, and the subsystem's
own message.

```rust
match mem.remember_semantic(key, value, None) {
    Ok(()) => {}
    Err(error) if error.retryable() => { /* transient: lock contention */ }
    Err(error) => {
        eprintln!("{} {} {}", error.code(), error.layer(), error.raw_message());
        // error.layer_code() for numeric transports
    }
}
```

## Structure

| Accessor | Type | Meaning |
|---|---|---|
| `code()` | `&'static str` | stable machine-readable code (see the tables) |
| `layer()` | `Layer` | subsystem that failed: `sensory`, `short-term`, `working`, `long-term` |
| `layer_code()` | `i32` | numeric compatibility code; sensory errors use the shipped C ABI values |
| `retryable()` | `bool` | `true` only for lock contention |
| `raw_message()` | `String` | the failing subsystem's own rendering |
| `source()` | `Option<&dyn Error>` | the original engine error, for logs |

JSON envelope (used by `memctl --json` and every OpenAPI error response):

```json
{ "code": "ltm.not_found", "layer": "long-term", "layer_code": -11, "retryable": false, "message": "long-term: identity not found" }
```

## Codes

### Sensory layer

| Code | Numeric | Cause | Remedy |
|---|---|---|---|
| `sensory.invalid_config` | -1 | capacity, τ, ε or slot size outside the model | fix `SensoryConfig` |
| `sensory.invalid_intensity` | -1 | `intensity` outside `(0, 1]` | offer `A₀ ∈ [ε, 1]` |
| `sensory.payload_too_large` | -5 | percept above the modality slot size | encode smaller / raise `max_payload` |
| `sensory.below_threshold` | -6 | `intensity < ε` — would never be retrievable | raise intensity |
| `sensory.time_regression` | -8 | onset earlier than the last accepted onset | use non-decreasing sensor times |
| `sensory.io` | -2 | durable write/read failed | check the device; reopen |
| `sensory.corrupt` | -3 | file fails magic/checksum/geometry validation | restore from backup |
| `sensory.unsupported_version` | -3 | file written by an incompatible version | open with the matching version |
| `sensory.incompatible_parameters` | -9 | file parameters differ from the request | `ParamPolicy::AdoptStored` or match them |
| `sensory.locked` | -4 | another handle holds the exclusive lock | wait / one owner — `retryable` |
| `sensory.already_exists` | -10 | `CreateNew` on an existing path | reopen existing |
| `sensory.not_found` | -11 | `OpenExisting` on a missing path | create it |
| `sensory.read_only` | -12 | mutation on a read-only system | open read-write |
| `sensory.other` | -1 | catch-all: `SensoryError` is `#[non_exhaustive]` and gained a variant this façade does not map yet | update the façade |

### Short-term layer

| Code | Numeric | Cause | Remedy |
|---|---|---|---|
| `stm.invalid_config` | -1 | capacity/byte/item bounds or decay coefficients | fix `Config` |
| `stm.invalid_chunk` | -1 | chunk violates the encoded bound or framing | rechunk |
| `stm.clock_regression` | -8 | `now` predates the last mutation | use the façade's clock |
| `stm.not_found` | -11 | no resident chunk with that id | re-read `short_term_chunks` |
| `stm.exhausted` | -14 | id/exposure counter would overflow | start a new lineage |
| `stm.locked` | -4 | store is exclusively locked | `retryable` |
| `stm.corrupt` | -3 | bank/header validation failed | restore |
| `stm.poisoned` | -15 | an earlier commit had an uncertain outcome | drop and reopen |
| `stm.io` | -2 | OS failure during commit | reopen and inspect |

### Working layer

| Code | Numeric | Cause | Remedy |
|---|---|---|---|
| `wm.invalid` | -1 | payload/atom bounds, articulation, zero identity, empty binding | fix the request |
| `wm.clock_regression` | -8 | `now` predates the last mutation | use the façade's clock |
| `wm.not_found` | -11 | unknown item or binding | refresh from `working_items` |
| `wm.inhibited` | -16 | the modality (or episodic buffer) is inhibited | release the inhibition |
| `wm.conflict` | -17 | coordinated tasks share a modality/identity | choose disjoint modalities |
| `wm.exhausted` | -14 | identity/generation counter overflow | new lineage |
| `wm.locked` | -4 | store exclusively locked | `retryable` |
| `wm.corrupt` | -3 | bank/header validation failed | restore |
| `wm.poisoned` | -15 | uncertain durable write | drop and reopen |
| `wm.io` | -2 | OS failure during a transaction | reopen and inspect |

### Long-term layer

| Code | Numeric | Cause | Remedy |
|---|---|---|---|
| `ltm.invalid` | -1 | key > 256 B or empty, value > 1024 B, `lambda ∉ [0,1]` | fix the request |
| `ltm.clock_regression` | -8 | transaction would rewind the clock | use the façade's clock |
| `ltm.not_found` | -11 | absent record (review/retention) | check `recall` first |
| `ltm.exhausted` | -14 | counter/generation overflow | new lineage |
| `ltm.locked` | -4 | store exclusively locked | `retryable` |
| `ltm.corrupt` | -3 | mid-log damage or invalid header | restore; do **not** truncate |
| `ltm.poisoned` | -15 | uncertain durable write | drop and reopen |
| `ltm.io` | -2 | OS failure during a batch append | reopen and inspect |

### Façade level

| Code | Numeric | Cause | Remedy |
|---|---|---|---|
| `facade.invalid` | -1 | validation that belongs to the façade: read-only short-term store, chunk promotion of an absent chunk, bad payload arity | fix the request |
| `facade.not_found` | -11 | addressed item absent (for example the chunk passed to `promote_chunk`) | refresh state |
| `facade.locked` | -4 | lock contention, normalised | `retryable` |
| `facade.poisoned` | -15 | durable handle unusable | reopen the store |
| `facade.corrupt` | -3 | store failed validation | restore |
| `facade.io` | -2 | durable write failure, normalised | reopen |

## Retry policy

| Situation | `retryable()` | Correct action |
|---|---|---|
| `*.locked`, `facade.locked` | **true** | back off and retry; the lock is held for the handle's lifetime |
| `*.poisoned`, `facade.poisoned` | false | drop the handle, reopen, re-check `health()`, re-apply only what was not committed |
| `*.io` | false | treat the device as suspect; reopen and validate before proceeding |
| `*.corrupt` | false | operator action: restore from backup or a checkpoint |
| validation codes (`*.invalid*`, `*.not_found`, `*.conflict`, `*.inhibited`, `*.below_threshold`, `*.payload_too_large`, `*.time_regression`) | false | change the request or the state; retrying is pointless |

## Invariants

1. **A rejected mutation changes nothing.** Every engine validates before mutating;
   transactional layers apply to a private candidate and publish only on success.
2. **Errors never truncate data.** Oversized payloads are rejected, not clipped
   (`promote_chunk`, `speak`, `enqueue`, `remember`).
3. **Corruption is reported, not repaired silently.** A torn tail is the only
   state that is truncated, it is reported `degraded`, and mid-log damage is
   refused instead of destroyed.
4. **Codes are stable.** The strings above are part of the public contract; they
   are covered by tests (`facade/tests/api_space.rs`).
