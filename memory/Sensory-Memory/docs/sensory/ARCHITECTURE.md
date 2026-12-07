# Sensory Memory — Architecture

This document explains how [`papers/01_sensory_memory.md`](../../../papers/01_sensory_memory.md) (Vol. I) becomes a
production component. It covers the engineering extensions made to the theory,
with justifications, and the contract that downstream AGI components consume.

```text
                 sensors (camera, microphone, touch arrays, …)
                        │  register(m, Stimulus{payload, channel, kind, A₀})   O(1)
                        ▼
 ┌──────────────────────────── SensoryMemory ─────────────────────────────┐
 │   Mutex ─ iconic  store  C=12 τ=0.25s  ─┐                              │
 │   Mutex ─ echoic  store  C=5  τ=1.50s  ─┼─ ModalityStore = RingCursor  │
 │   Mutex ─ haptic  store  C=6  τ=0.80s  ─┘   + DecayLaw + slot arena    │
 │                                   │ one pwrite per insert              │
 │   Clock (System / Manual)         ▼                                    │
 │                        StoreFile ── agent.smem (constant size, CRC'd)  │
 └────────────────────────────────────────────────────────────────────────┘
                        │  attend(AttentionRequest, &mut impl TransferSink)
                        ▼
              Short-term memory (Vol. II), or any other consumer
```

## 1. Crates

| Crate | Kind | Purpose |
|---|---|---|
| `sensory-memory` | lib (`rlib`) | The component. Zero third-party dependencies, `#![deny(unsafe_code)]`. |
| `sensory-memory-ffi` | `cdylib` + `staticlib` | Stable C ABI (`include/sensory_memory.h`) for non-Rust consumers. |
| `sensory-cli` | bin `smem` | Operations: create, inspect, verify, push, dump, stats, theorems, bench. |

## 2. Module map

| Module | Responsibility |
|---|---|
| `modality` | `Modality` ids, `ModalityParams (C, τ, ε, max_payload)`, canonical values, `CapacityPolicy`, validation |
| `decay` | `DecayLaw`: `A(t)`, half-life, persistence, deadlines, `R(t)`. Precomputes `1/τ` and `T(ε)` in ns. |
| `time` | `Timestamp` (u64 ns), `Clock` trait, `SystemClock` (monotone-anchored wall clock), `ManualClock` (simulation/tests) |
| `ring` | `RingCursor`: `(h, len)` arithmetic of Def 2.4, pure and `O(1)` |
| `trace` | `Stimulus` (input), `TraceId`, `TraceMeta`, `TraceView` (zero-copy), `Trace` (owned), `Registration`, `Eviction` |
| `store` | `ModalityStore`: one sensory store `S = (B, τ, C, ε)`. Its slot arena is byte-identical to the on-disk region. |
| `persist::crc32c` | CRC-32C. Hardware SSE4.2 when available, slicing-by-8 fallback. |
| `persist::format` | `.smem` codec (see [FORMAT.md](FORMAT.md)) |
| `persist::file` | atomic creation, locking, positional I/O, durability policies |
| `system` | `SensoryMemory`: the canonical tri-modal system (Def 2.3), builder, recovery |
| `attention` | Sperling partial report / attentional transfer: `Cue`, `Priority`, `TransferSink` |
| `stats` | per-modality counters and persistence statistics |

## 3. Specification traceability

| Vol. I item | Statement | Implementation | Verified by |
|---|---|---|---|
| Def 2.1 | store `S = (B, τ, C, ε)` | `ModalityStore`, `ModalityParams` | unit tests in `store.rs`, `modality.rs` |
| Def 2.2 | `A(t) = A₀e^{−(t−t₀)/τ}` | `DecayLaw::activation{,_ns}` | `tests/theorems.rs::theorem_4_1_*` |
| Def 2.3 | canonical system, three modalities | `SensoryMemory`, `SensoryConfig::canonical()` | `tests/system.rs`, `smem theorems` (S5) |
| Def 2.4 | ring insert at `h`, `h ← (h+1) mod C`, k-th recent at `(h−1−k) mod C` | `RingCursor::{advance, kth_recent}` | `ring.rs` exhaustive tests |
| Axiom 3.1 | modality independence | one `Mutex` per modality. No operation holds two. | `tests/concurrency.rs`, `system.rs` |
| Axiom 3.2 | exponential decay | `DecayLaw` | `theorem_4_1_*` |
| Axiom 3.3 | finite capacity | `ModalityParams::validate`, `CapacityPolicy::Specification` | `theorem_4_4_*` |
| Axiom 3.4 | retrievable iff `A(t) ≥ ε` | precomputed deadline (§4.1 below) | `decay.rs::deadline_is_consistent_with_axiom_3_4` |
| Thm 4.1 | decay values | `DecayLaw` | `theorem_4_1_*`, `smem theorems` |
| Thm 4.2 | `t½ = τ ln 2` | `DecayLaw::half_life` | `theorem_4_2_*` |
| Thm 4.3 | `T = −τ ln ε` | `DecayLaw::persistence`, deadlines | `theorem_4_3_*` (retrievable at `T`, gone at `T + 1 ns`) |
| Thm 4.4 | `C ≤ 12 / 5 / 6`, total 23 | `Modality::capacity_bound`, `CANONICAL_TOTAL_CAPACITY` | `theorem_4_4_*` |
| Thm 4.5 | O(1) operations | ring arithmetic, single slot write | `theorem_4_5_*`, `smem bench` |
| Thm 4.6 | `R(t) = C e^{−t/τ}` | `DecayLaw::expected_retrievable`, observed `Σ A_i` | `theorem_4_6_*` |
| Thm 4.7 | bounded footprint | fixed arena. **Constant-size file.** | `theorem_4_7_bounded_footprint`, `persistence.rs::theorem_4_7_on_disk_file_size_is_constant` |
| §6 | verification protocol | `smem theorems` reproduces `verify_sensory.py` on the real implementation | CLI and CI |

## 4. Extensions to the theory

The paper's model is kept exactly. Where production needs more, the model is
extended **conservatively**: every extension reduces to the paper's model under
its default setting.

### 4.1 Deadline form of Axiom 3.4

**Proposition E1.** For `A₀ ∈ (0, 1]`, `A(t) ≥ ε  ⇔  t − t₀ ≤ T(A₀) := τ·ln(A₀/ε)`.

*Proof.* `A₀e^{−Δ/τ} ≥ ε ⇔ −Δ/τ ≥ ln(ε/A₀) ⇔ Δ ≤ τ ln(A₀/ε)`. The exponential
is strictly monotone. ∎

The implementation stores `deadline = t₀ + ⌊T(A₀)·10⁹⌋` ns, computed once per
insert. Every retrievability check (on reads, attention, and stats) is then a
single integer comparison, with no transcendental function on the hot path.
Flooring guarantees `A(deadline) ≥ ε`, so Thm 4.3 holds at the nanosecond:
retrievable at `T`, gone at `T + 1 ns`. With `A₀ = 1`, `T(1) = −τ ln ε` is
Thm 4.3.

### 4.2 Stimulus intensity `A₀ ∈ [ε, 1]`

The paper fixes `A₀ = 1`. Real sensors have varying salience (a loud tone, a dim
flash), so `Stimulus::intensity` sets `A₀`. The default is `1.0`, which is
exactly the paper's model.

- `A₀ < ε` is **sub-threshold**. By E1, `T(A₀) < 0`, so the trace would never be
  retrievable. Registration is rejected with `BelowThreshold` instead of
  silently evicting a live trace.
- Generalised Thm 4.6: `R(t) = Σᵢ A₀,ᵢ e^{−(t−t₀,ᵢ)/τ} ≤ C e^{−t/τ}` for a batch
  registered at `t₀ = 0`. This is the paper's bound, with equality iff every
  `A₀,ᵢ = 1`.

### 4.3 Attentional transfer (Sperling partial report)

The paper ends at retrieval. In the five-volume architecture, sensory content
reaches STM (Vol. II) through attention. `SensoryMemory::attend` implements
the transfer:

1. Select candidates across a `ModalitySet` matching a `Cue` (channel or
   channel range, kind, maximum age, minimum activation). The candidates are
   retrievable traces, skipping already-attended ones unless requested.
2. Order them by `Priority::Salience` (current `A(t)`, ties broken by recency)
   or `Priority::Recency`.
3. Deliver at most `limit` of them (default **4**, Cowan's limit) to a
   `TransferSink`. Accepted traces are flagged `ATTENDED`, and the flag is
   persisted.

**Complexity.** `O(Σ_{m∈set} C_m · log C_m)` is bounded by `O(23 log 12)`, which
is a constant independent of input size. The modality locks are taken one at a
time, so Axiom 3.1 holds during attention.

`partial_report(m, channel)` is the classic Sperling cued recall: all
retrievable traces of one modality from one channel.

### 4.4 Persistence — Thm 4.7 extended to durable storage

**Proposition E2 (constant file size).** The `.smem` file size is
`4096 + Σ_m C_m · align₆₄(64 + P_m)`. This depends only on the parameters, so
it stays constant over any input sequence.

**Proposition E3 (crash loss bound).** If the process or machine fails at any
point, recovery loses **at most one trace per modality**, and that trace is
the oldest in its ring, the one being evicted by the interrupted insert. Under
`Durability::EveryWrite`, nothing else is lost. Under `Periodic(d)`, traces
newer than the last sync, at most `d` old, can additionally be lost on *power*
failure (not on process failure).

*Sketch.* An insert writes exactly one slot, at the head. That slot held the
oldest trace. Header and payload are sealed by independent CRCs, so any
partial write fails classification and reads as empty. No other slot is
written, and no shared metadata exists. ∎ The proof is exercised by
`tests/crash_recovery.rs`, including a real `abort()` of a writer process.

### 4.5 Offline time: recovery policies

The paper's dynamics assume continuous time. A persisted store also has to
define what happened while the agent was down:

- `RealTime` (default): decay continued. `A(t)` is evaluated against wall time.
  After a pause longer than `T(ε)` (≤ 6.9 s), sensory memory is empty, which is
  exactly the biological behaviour.
- `Resume`: the agent's subjective time was frozen (for example,
  checkpoint/restart of a simulated agent). All onsets and deadlines shift by
  `now − max t₀`. Relative ages, and therefore all activations, are preserved
  exactly.

### 4.6 Ordering

Within a modality, onsets must be non-decreasing (`TimeRegression` otherwise).
This keeps the ring in age order, so the k-th most recent trace is also the
k-th youngest, and `get(k)` satisfies Def 2.4's semantics. Across modalities
there's no ordering constraint, which follows from Axiom 3.1.

## 5. Concurrency model

- `SensoryMemory: Send + Sync`. Share it with `Arc`.
- Each modality is guarded by its own `Mutex`. Concurrent producers on
  different modalities never contend, which is Axiom 3.1 made operational.
- Trace ids come from one `AtomicU64`, so ids are globally unique and
  increasing within each modality.
- Lock poisoning is tolerated. The store's state is updated before I/O, so it
  is always consistent.
- `with_trace` / `for_each_retrievable` lend zero-copy `TraceView`s under the
  lock. `get` / `retrievable` return owned `Trace`s.

## 6. Error model

`SensoryError` (non-exhaustive) maps to stable integer codes, which are shared
with the C ABI:

| Code | Variant | Typical cause |
|---|---|---|
| −1 | `InvalidConfig` / invalid argument | bad parameters, `A₀` not finite or > 1 |
| −2 | `Io` | file system |
| −3 | `Corrupt` | bad magic, superblock CRC, unsupported major version |
| −4 | `Locked` | another writer holds the store |
| −5 | `PayloadTooLarge` | payload > `max_payload` |
| −6 | `BelowThreshold` | `A₀ < ε` |
| −8 | `TimeRegression` | onset before the modality's latest onset |
| −9 | `IncompatibleParameters` | stored ≠ requested params under `Strict` |
| −10 | `AlreadyExists` | `OpenMode::CreateNew` on an existing path |
| −11 | `NotFound` | `OpenMode::OpenExisting` on a missing path |
| −12 | `ReadOnly` | mutation through a read-only handle |

Corrupt *slots* are never errors. They're counted in `RecoveryReport` and
treated as empty.

## 7. Integration contract for downstream components

A downstream component (STM, working memory, a perception pipeline, a logger)
needs exactly three things:

```rust
let mem = Arc::new(SensoryMemory::builder().open("agent.smem")?);   // or .in_memory()
mem.register(Modality::Echoic, &Stimulus::new(frame).channel(mic))?; // producers
mem.attend(&AttentionRequest::new().limit(4), &mut my_stm)?;         // consumer: impl TransferSink
```

See `crates/sensory-memory/examples/sensor_to_stm.rs` for a complete program
feeding a Vol. II–style 7-chunk STM. Non-Rust components use the C ABI with
the same semantics (`smem_register`, `smem_attend` with a callback).

**Guarantees to consumers.** Views passed to a sink are retrievable
(`A(t) ≥ ε`) at the evaluation instant. Payload bytes are CRC-verified when
loaded from disk. A sink sees each trace at most once per `attend` call, and
across calls too unless `include_attended(true)` is set.
