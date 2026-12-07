# Data Model

Every type the host sees, its fields, its bounds, and its JSON projection. The
JSON shapes are produced by `memory_systems::render` and are the shapes described
in [openapi.json](openapi.json).

## Conventions

| Convention | Rule |
|---|---|
| Time | `u64` nanoseconds on one monotonic timeline; fields end in `_ns` (or are explicitly `_secs` / `_ms`) |
| Opaque bytes | lower-case **hex** in JSON, field names end in `_hex`; raw `&[u8]` in Rust |
| Identities | nonzero `u64` per layer, never reused inside a lineage |
| Provenance tokens | `u128`, rendered as 32 hex digits (not `0x`-prefixed) |
| Scores | `f64` in `[0, 1]`; observations, never deletion decisions |
| Optional values | JSON `null` rather than an omitted member, so schemas stay stable |

---

## Configuration types

### `MemoryConfig`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `persistence` | `Persistence` | `Volatile` | where state lives |
| `sensory` | `SensoryConfig` | canonical | per-modality `(C, τ, ε, slot bytes)` |
| `short_term` | `short_term_memory::Config` | `miller()` | 7 chunks, 4 KiB encoded, 256 items, Peterson decay |
| `attention` | `AttentionPolicy` | see below | the sensory → short-term edge |
| `recovery` | `RecoveryPolicy` | `RealTime` | how sensory treats offline time |
| `short_term_read_only` | `bool` | `false` | open the `.stmem` store for inspection only |

### `Persistence`

```rust
enum Persistence {
    Volatile,                                                   // RAM only
    Persistent { dir: PathBuf, durability: StoreDurability },    // four files in dir
}
```

Helpers: `Persistence::dir(path)` (cached) and `Persistence::dir_every_write(path)`.
Files: `memory.smem`, `memory.stmem`, `memory.wmem`, `memory.ltm`.

### `StoreDurability`

| Variant | Sensory | Short-term | Working / long-term |
|---|---|---|---|
| `Cached` (default) | `fdatasync` on `commit`/`flush`/close | next generation on `commit()` | one synced transaction per mutation |
| `EveryWrite` | `fdatasync` per write | next generation on `commit()` | one synced transaction per mutation |

### `AttentionPolicy`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `request` | `AttentionRequest` | all modalities, salience, limit 4, no cue | the selection used by `pulse`/`observe` |
| `chunk_size` | `usize` | `1` | attended traces bound per short-term chunk (`1..=max_items`) |
| `transfer_to_short_term` | `bool` | `true` | whether `pulse` writes into STM |
| `mark_attended` | `bool` | `true` | whether transferred traces are flagged (persisted) |

`AttentionRequest` (from the sensory engine): `modalities`
(`ModalitySet`), `cue` (`Cue`: `channel`, `channels`, `kind`, `max_age`,
`min_activation`), `limit`, `priority` (`Salience` | `Recency`),
`include_attended`, `mark_attended`.

### `ClockMode`

| Variant | Constructor | Behaviour |
|---|---|---|
| `System(Arc<SystemClock>)` | `ClockMode::system()` | UNIX nanoseconds, monotone within the process |
| `Manual(Arc<ManualClock>)` | `ClockMode::manual()`, `ClockMode::manual_at(ns)` | driven by `MemorySystems::advance_ns`; nothing reads the wall clock |

---

## Enumerations

### `Layer`
`Sensory`, `ShortTerm`, `Working`, `LongTerm` — `name()` gives `sensory`,
`short-term`, `working`, `long-term`; `file_extension()` gives `smem`, `stmem`,
`wmem`, `ltm`; `FromStr` accepts aliases (`stm`, `wm`, `ltm`, …).

### `Sense`
`Iconic`, `Echoic`, `Haptic`; `parse` accepts `visual`/`vision`, `auditory`/
`audio`, `tactile`/`touch`.

### `WorkingModality`
`Phonological` (`phon`, `pl`, `verbal`), `Visual` (`vssp`, `sketchpad`,
`spatial`).

### `ExplicitKind`
`Episodic` (`episode`, `epi`), `Semantic` (`fact`, `sem`).

### `ImplicitKind`
`Procedural` (`procedure`, `skill`), `Priming` (`prime`), `Conditioning`
(`conditioned`).

### `Manipulation`
`Reverse`, `RotateLeft(usize)`, `Swap(usize, usize)`.

---

## Inputs

### `Stimulus`

| Field | Type | Constraint |
|---|---|---|
| `modality` | `Sense` | — |
| `payload` | `&[u8]` | ≤ slot size: 64 KiB iconic, 16 KiB echoic, 4 KiB haptic |
| `channel` | `u32` | producer-defined source id |
| `kind` | `u16` | producer-defined encoding tag |
| `intensity` | `f32` | `ε ≤ intensity ≤ 1` |

Constructor: `Stimulus::new(modality, payload, channel)` plus `.kind(u16)` and
`.intensity(f32)`.

JSON:
```json
{ "modality": "iconic", "payload_hex": "65646765", "channel": 0, "kind": 0, "intensity": 1.0, "payload_len": 4 }
```

### `ScanQuery`

| Field | Type | Meaning |
|---|---|---|
| `start` | `Option<Vec<u8>>` | inclusive lower bound (lexicographic) |
| `end` | `Option<Vec<u8>>` | exclusive upper bound |
| `prefix` | `Option<Vec<u8>>` | key prefix; wins over `start`/`end` |
| `limit` | `usize` | maximum records returned |

Constructors: `ScanQuery::prefix(p, limit)`, `ScanQuery::range(start, end, limit)`.

---

## Outputs

### `RegistrationReport`
`sensory.register` receipt.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | assigned trace identity |
| `modality` | `Sense` | receiving modality |
| `onset_ns` | `u64` | registration instant |
| `deadline_ns` | `u64` | last retrievable instant (`A(t) ≥ ε`) |
| `evicted` | `Option<u64>` | identity displaced from a full ring |

### `TraceReport`
A retrievable sensory trace.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | trace identity |
| `modality` | `Sense` | — |
| `onset_ns` | `u64` | registration instant |
| `deadline_ns` | `u64` | last retrievable instant |
| `channel` / `kind` | `u32` / `u16` | producer tags |
| `activation` | `f64` | `A(t) = A₀·e^(−(t−t₀)/τ)`, in `[ε, 1]` |
| `age_ns` | `u64` | `t − onset` |
| `attended` | `bool` | already transferred downstream |
| `payload` | `Vec<u8>` | the percept (`payload_hex` in JSON) |

### `AttentionReport`
Selection result (returned by `attend` and embedded in `ObserveReport`).

| Field | Type | Meaning |
|---|---|---|
| `at_ns` | `u64` | evaluation instant |
| `considered` | `usize` | number of traces transferred/selected |
| `transferred` | `Vec<TraceReport>` | in transfer order |

### `ChunkReport`
A short-term chunk with its status.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | chunk identity |
| `fifo_index` | `usize` | `0` = oldest |
| `source` | `u128` | provenance token (`SensoryProvenance` when produced by `pulse`) |
| `inserted_ns` / `rehearsed_ns` | `u64` | insertion and last activation |
| `age_ns` | `u64` | since insertion |
| `elapsed_ns` | `u64` | since last activation |
| `intervening_exposures` | `u64` | interference term |
| `retention` | `f64` | `e^(−a·t − b·I)` (Peterson or combined) |
| `items` | `Vec<Vec<u8>>` | bound raw items (`items` as hex strings in JSON) |

### `WorkingItemReport`
A resident working-memory item.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | item identity |
| `modality` | `WorkingModality` | which store holds it |
| `source` | `u128` | provenance token |
| `created_ns` / `refreshed_ns` | `u64` | insertion / last rehearsal |
| `articulation_ns` | `u64` | `0` for visual items |
| `atoms` | `Vec<Vec<u8>>` | 1–4 atoms of ≤ 256 bytes (hex in JSON) |

### `AdmissionReport`
Working-memory admission.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | new item identity |
| `evicted` | `Vec<u64>` | displaced identities, oldest first |

### `BindingReport`
Episodic-buffer record.

| Field | Type | Meaning |
|---|---|---|
| `id` | `u64` | binding identity |
| `created_ns` | `u64` | creation instant |
| `phonological` / `visual` | `Option<u64>` | live source items |
| `long_term` | `Option<u128>` | opaque host token (32 hex digits) |

### `ExecutiveReport`

| Field | Type | Meaning |
|---|---|---|
| `focus` / `focus_modality` | `Option<u64>` / `Option<WorkingModality>` | current focus |
| `partner` / `partner_modality` | `Option<u64>` / `Option<WorkingModality>` | coordinated task |
| `phonological_inhibited`, `visual_inhibited`, `binding_inhibited` | `bool` | inhibition masks |

### `RecordReport`
One explicit long-term record.

| Field | Type | Meaning |
|---|---|---|
| `key` / `value` | `Vec<u8>` | opaque (`key_hex` / `value_hex` in JSON) |
| `kind` | `ExplicitKind` | which store |
| `created_ns` | `u64` | store instant |
| `last_review_ns` | `u64` | last review (creation if never reviewed) |
| `reviews` | `u64` | drives the spacing effect |
| `consolidated` | `bool` | systems-consolidation stage |
| `retention` | `f64` | `(1 + elapsed_days)^(−c)`, `c = 0.5·0.7^reviews` |
| `elapsed_ns` | `u64` | since last review or creation |

### `ProcedureReport`

| Field | Type | Meaning |
|---|---|---|
| `key` | `Vec<u8>` | skill key |
| `practices` | `u64` | repetitions |
| `strength` | `f64` | `1 − (1+n)^(−0.4)` |
| `predicted_time_secs` | `f64` | `1 + 10·n^(−0.4)` seconds |
| `created_ns` / `last_practice_ns` | `u64` | timestamps |

### `PrimingReport`

| Field | Type | Meaning |
|---|---|---|
| `key` | `Vec<u8>` | stimulus key |
| `exposures` | `u64` | exposure count |
| `primed` | `bool` | facilitated |
| `created_ns` / `last_prime_ns` | `u64` | timestamps |

### `ConditioningReport`

| Field | Type | Meaning |
|---|---|---|
| `key` | `Vec<u8>` | conditioned-stimulus key |
| `strength` | `f64` | associative strength `V ∈ [0, 1]` |
| `trials` | `u64` | trial count |
| `created_ns` / `last_trial_ns` | `u64` | timestamps |

### `PulseReport`

| Field | Type | Meaning |
|---|---|---|
| `at_ns` | `u64` | pulse instant |
| `attended` | `Vec<TraceReport>` | traces transferred |
| `admitted_chunks` | `Vec<u64>` | chunk ids created |
| `evicted_chunks` | `Vec<u64>` | chunk ids displaced by FIFO capacity |

### `ObserveReport`

| Field | Type | Meaning |
|---|---|---|
| `registered` | `Option<RegistrationReport>` | sensory receipt |
| `attention` | `AttentionReport` | what attention moved |
| `admitted_chunks` | `Vec<u64>` | chunks created |
| `admitted_items` | `Vec<u64>` | working-memory items created |

### `ConsolidationReport`

| Field | Type | Meaning |
|---|---|---|
| `at_ns` | `u64` | consolidation instant |
| `promoted` | `usize` | working items written as episodic records |
| `generation` | `Option<u64>` | durable generation after the commit |

### `CommitReport`

| Field | Type | Meaning |
|---|---|---|
| `short_term_generation` | `Option<u64>` | new `.stmem` generation |
| `working_generation` | `Option<u64>` | current `.wmem` generation |
| `long_term_generation` | `Option<u64>` | current `.ltm` generation |

### `StatsReport`

| Field | Type | Meaning |
|---|---|---|
| `now_ns` | `u64` | snapshot instant |
| `high_water` | `HighWater` | per-layer mutation high-water marks |
| `sensory` | `SensoryStats` | per-modality counters, occupancy, retrievable |
| `short_term` | `ShortTermStats` | `len`, `capacity`, `full`, `encoded_bytes`, `raw_items`, `counters` |
| `working` | `Stats` | `admissions`, `evictions`, `rehearsals`, `updates`, `invalidations` |
| `long_term` | `Stats` | `explicit_stores`, `reviews`, `consolidations`, `forgets`, `practices`, `primes`, `trials` |
| `*_generation` | `Option<u64>` | durable generations |

### `HealthReport`

| Field | Type | Meaning |
|---|---|---|
| `version` | `String` | façade version |
| `storage` | `String` | `volatile` or `persistent <dir> (<durability>)` |
| `paths` | `Vec<(String, String)>` | layer → store path |
| `sensory_recovery` | `Option<String>` | created / loaded / corrupt / repaired / rebased |
| `short_term_recovery` | `Option<String>` | active bank / generation / degraded / inactive state |
| `working_recovery` | `Option<String>` | active bank / generation / degraded |
| `long_term_recovery` | `Option<String>` | generation / replayed / degraded / truncated bytes |
| `durable_handles_usable` | `bool` | no poisoned handle |
| `sensory_version` | `String` | engine version |

### `MemoryError`

| Field | Type | Meaning |
|---|---|---|
| `code` | `&'static str` | stable code, e.g. `ltm.not_found` |
| `layer` | `Layer` | subsystem that failed |
| `layer_code` | `i32` | numeric compatibility code (sensory matches the C ABI) |
| `retryable` | `bool` | only lock contention |
| `message` | `String` | the subsystem's own rendered message |

---

## Identities and namespaces

| Identity | Type | Space | Reuse |
|---|---|---|---|
| sensory trace | `u64` | one `.smem` store | never |
| STM chunk | `u64` | one `.stmem` lineage | never (monotonic counter) |
| WM item | `u64` | one `.wmem` lineage | never |
| WM binding | `u64` | separate WM namespace | never |
| LTM key | bytes ≤ 256 | per explicit/implicit store | reused on overwrite (intended) |
| provenance token | `u128` | host-owned | — |

Copying or forking a checkpoint forks the identity namespace: hosts must namespace
lineages (the engines document this in their own READMEs).

---

## Durable formats

The facade owns no format. The four native formats are specified by each engine
and are unchanged:

* `.smem` — `Sensory-Memory/docs/sensory/FORMAT.md`
* `.stmem` — `Short-Term-Memory/docs/FORMAT.md`
* `.wmem` — `Working-Memory/docs/FORMAT.md`
* `.ltm` — `Long-Term-Memory/docs/FORMAT.md`

All four use a magic + version header, checksummed records, exclusive file locks,
and a documented recovery procedure for torn writes. Nothing in this repository
requires reading them outside the engines.
