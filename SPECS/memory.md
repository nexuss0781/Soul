# Memory Specification — First Pre-Linguistic Lessons

**Status:** Draft implementation contract  
**Scope:** `soul-model` Stage 0 (feeling) and Stage 1 (1D contingency/value)  
**Depends on:** `memory-systems`, `active-inference`, `Emotion`  
**Last updated:** 2026-12-08

---

## 1. Purpose

This document defines the minimum memory capability required to start teaching the
infant. It is deliberately smaller than the full four-layer memory architecture.

The first lessons need an **episodic memory** that can answer:

- What happened?
- When did it happen?
- In which context?
- What did the agent do?
- What did the world do?
- What did the teacher signal?
- How did the agent feel?
- Can the agent recall it later?
- Does recalling it change behavior or reporting?

The existing `memory-systems` façade already provides the storage primitives. The
gap is the **lesson-level contract**: episode schema, time, recall, persistence,
affect tagging, and proof that memory is used.

---

## 2. Scope

### In scope

- Stage 0: feeling, safe/unsafe discrimination, habituation.
- Stage 1: one hidden cause, one action, one outcome, reward/punishment,
  contingency learning, reversal.
- One agent.
- One process.
- Episodic records per decision step.
- A per-store persistence decision: each persistent data class has its own
  versioned format, manifest entry, and durability policy (§9).
- Recall by exact key, context, and recency.
- Storage of valence and precision with each episode.
- Tests proving retention, persistence, and a read path.

### Out of scope

- Short-term memory, working memory, attention, and cross-modal binding.
- Semantic and procedural memory.
- Multi-agent memory.
- Replay and systems consolidation.
- Prioritized replay by affect.
- Vector search, embeddings, ranking, or schemas.
- Automatic forgetting.
- Background threads, timers, or async runtimes.
- Distributed or concurrent memory.
- Language.
- Depending on the façade's `.smem` / `.ltm` files as the lesson's persistence
  contract. Those files may still back volatile behaviour, but lesson data has
  its own formats.

These can be added after Stage 1 is stable.

---

## 3. Definitions

| Term | Meaning |
|---|---|
| **Step** | One `Engine::step` decision. |
| **Trial** | A short teaching unit: one context, one or more steps, one teacher consequence. |
| **Episode** | The memory record of one step. |
| **Context** | The cue or condition that identifies the current lesson situation. Stored as opaque bytes. |
| **World outcome** | The observation produced by the environment. |
| **Teacher signal** | A non-linguistic comfort/discomfort or approval/disapproval code delivered by the teacher. Stored verbatim. |
| **Valence** | `ln(expected_precision)` from `Emotion`/AIMEE affect. |
| **Retention** | The long-term engine's power-law score at the reporting instant, in `(0, 1]`. |

The teacher signal and the world outcome are separate fields even when they are
correlated in the first lesson.

---

## 4. Current state and gaps

Current root flow (`src/lib.rs`):

```rust
memory.sense(&Stimulus::new(Sense::Haptic, outcome, 0).kind(1))?;
memory.remember_episodic(key.as_bytes(), value.as_bytes(), None)?;
```

Current limitations:

1. `MemorySystems::new()` uses a manual clock at zero and the lesson never
   advances it.
2. Episodes are opaque strings: `"action=1;outcome=good"`.
3. Nothing is ever recalled.
4. Valence and precision are not stored in memory.
5. The teacher signal is conflated with the world outcome.
6. The sensory trace id returned by `sense` is discarded.
7. Memory is volatile; no `commit`, `checkpoint`, or persistence.
8. The AIWM checkpoint stores model factors but not Dirichlet evidence counts.
9. There are no memory-specific tests.
10. Keys are `lesson/{episode}/{step}` and cannot be queried by context.

### Gap-to-requirement map

| Gap | Requirement |
|---|---|
| Frozen clock | M-01 |
| No episode schema | M-02 |
| No recall path | M-04 |
| No affect in memory | M-05 |
| Teacher/outcome conflated | M-06 |
| Trace id discarded | M-07 |
| No persistence | M-08 |
| Evidence counts lost | M-09 |
| No memory tests | M-10 |
| Unqueryable keys | M-03 |
| No proof of influence | M-11 |

---

## 5. Requirements

### P0 — required before the first lesson

#### M-01 — Advance the clock

The lesson must advance the memory clock at least once per step.

- `LessonMemory::tick` owns the lesson clock; it may delegate to
  `MemorySystems::advance_ns` for the volatile sensory buffer.
- Use one timestamp for the sensory trace and the episode in the same step.
- Timestamps must be non-decreasing.
- Persist the cursor in `MANIFEST.json` on commit.
- Default simulation step: `1_000_000_000` ns (1 second), configurable.

**Acceptance:** after two steps, episode timestamps strictly increase; an old
record's retention is `< 1.0` after enough simulated time.

#### M-02 — Define and encode an episode

Every step writes one `Episode` record. The schema is defined in §6.

**Acceptance:** an episode round-trips through encode/decode with all fields
equal.

#### M-03 — Use queryable keys

Episode keys must encode stage, context, time, trial, and step. See §6.3.

**Acceptance:** exact lookup, context-prefix scan, and recent retrieval work
without scanning unrelated stages.

#### M-04 — Add a read path

The lesson must recall at least one episode and expose the result.

Minimum P0 read path:

- at the start of each step, recall the most recent episode for the current
  context;
- store `recalled_key`, `recalled_outcome`, `recalled_retention`, and
  `recalled_age_ns` in `LessonEvent`;
- expose a memory-on/memory-off flag for tests.

**Acceptance:** the second step in a context reports the first step's episode;
memory-off reports `None`.

#### M-05 — Store affect with the episode

Store:

- `valence`;
- `expected_precision`;
- `inferred_precision`;
- `charge`.

**Acceptance:** values in the recalled episode match the `EngineStep` values
within `1e-12`.

#### M-06 — Separate teacher signal from world outcome

Store both:

- `world_outcome` — what the environment produced;
- `teacher_signal` — what the teacher delivered.

For Stage 0/1 they may be correlated, but they must be independently addressable.

**Acceptance:** a test can write an episode where the world outcome is “bad” and
the teacher signal is “comfort,” and both survive round-trip.

#### M-07 — Link sensory traces to the episode

Store the `RegistrationReport::id` returned by `sense`.

- Support up to 8 trace ids per episode.
- Store `teacher_trace_id` separately when the teacher signal has a trace.

**Acceptance:** the trace id in the episode resolves via `last_trace` or
`snapshot` while the trace is still retrievable.

#### M-08 — Persist only what must survive, with one format per store

Persistence is a per-store decision, not a blanket "use `.smem` / `.ltm`" rule.
Support both:

- volatile mode for unit tests;
- persistent mode for development runs.

In persistent mode, each data class that must survive gets its own file, magic,
version, schema, and durability policy. The façade's `.smem` / `.ltm` files are
not the lesson's persistence contract and are not required.

Required persistent stores:

| Store | File | Magic | Owner |
|---|---|---|---|
| Episodes | `memory/episodes.lep` | `LEP1` | `EpisodeStore` |
| Model factors | `soul-model.aiwm` | `AIWM` v1 | `SparseGenerativeModel` |
| Learning evidence | `soul-model.alpha` | `ALPH1` | `LearningEvidenceStore` |
| Manifest | `memory/MANIFEST.json` | JSON | `MemoryManifest` |

Optional persistent store:

| Store | File | Magic | Condition |
|---|---|---|---|
| Sensory traces | `memory/traces.ltr` | `LTR1` | only when trace replay is required |

Affect and teacher signals are stored inside the episode. They must not get a
second file, because that would create two sources of truth.

Call `commit()` at trial boundaries and `checkpoint()` at stage boundaries.

**Acceptance:** write, commit, drop, reopen; episodes and manifest match; an
optional trace store either restores exactly or is explicitly absent.

#### M-09 — Preserve learning evidence across checkpoints

The AIWM checkpoint currently preserves the factors but not the Dirichlet
concentrations. This is a cross-cutting requirement.

Choose one:

- **Option A:** extend the checkpoint with `alpha_a` / `alpha_b`.
- **Option B:** write a separate `soul-model.alpha` file next to
  `soul-model.aiwm`, with magic `ALPH1`, version, sparse row records, learning
  rate, prior spec, and commit mode.
- **Option C:** explicitly declare the checkpoint inference-only and document
  that resume resets evidence strength.

For the first lessons, Option B is recommended: it preserves AIWM v1, gives the
evidence its own format and lifecycle, and keeps the learning state visible.

**Acceptance:** train, save, reload, continue training; evidence mass either
survives or the inference-only limitation is asserted by a test.

#### M-10 — Add memory tests

At minimum:

1. episode round-trip;
2. key format stability;
3. clock advancement and retention decay;
4. context recall isolation;
5. recent-order recall;
6. persistence across reopen;
7. forgetting;
8. value-size limit;
9. memory-on vs memory-off reporting;
10. checkpoint evidence behavior.

#### M-11 — Prove memory influences behavior or reporting

P0 accepts reporting influence:

- `LessonEvent` contains the recalled episode metadata;
- `LessonReport` contains a memory summary;
- memory-off produces a different report.

P1 requires behavioral influence:

- recalled valence modulates exploration precision; or
- stored episodes are replayed through the learner.

---

### P1 — after the first lesson works

| ID | Requirement |
|---|---|
| M-12 | Replay the last `N` episodes through the learner at trial or stage boundaries. |
| M-13 | Bound episodic growth: cap records per stage and forget or consolidate the oldest. |
| M-14 | Use recalled valence to modulate `expected_precision` on the next trial. |
| M-15 | Add semantic memory for stable contingencies after repeated episodes. |
| M-16 | Add procedural memory for repeated successful action sequences. |

---

## 6. Episode record

### 6.1 Fields

```rust
pub struct Episode {
    pub schema_version: u8,          // 1
    pub stage: u8,                   // 0 = feeling, 1 = 1D
    pub flags: u16,                  // bit 0 = probe, bit 1 = no_teacher
    pub trial: u32,
    pub step: u32,
    pub at_ns: u64,
    pub context: Vec<u8>,            // <= 64 bytes
    pub observation: Vec<u8>,        // <= 64 bytes
    pub action: u16,
    pub world_outcome: Vec<u8>,      // <= 64 bytes
    pub teacher_signal: i16,         // opaque: -1, 0, +1 for first lessons
    pub teacher_trace_id: Option<u64>,
    pub valence: f64,
    pub expected_precision: f64,
    pub inferred_precision: f64,
    pub charge: f64,
    pub success: bool,
    pub trace_ids: Vec<u64>,         // <= 8
}
```

### 6.2 Encoding

Use a small, deterministic, versioned binary encoding. Do not add a serialization
dependency for the first lesson.

All integers are big-endian. Byte strings are length-prefixed with `u16`.

```text
magic[4]        = b"EP01"
u8              schema_version
u8              stage
u16             flags
u32             trial
u32             step
u64             at_ns
u16 + bytes     context
u16 + bytes     observation
u16             action
u16 + bytes     world_outcome
i16             teacher_signal
u64             teacher_trace_id        (0 = none)
f64             valence
f64             expected_precision
f64             inferred_precision
f64             charge
u8              success
u8              trace_count
u64[trace_count] trace_ids
```

Limits:

- encoded value `<= 1024` bytes (the long-term engine's value limit);
- `context`, `observation`, `world_outcome` each `<= 64` bytes;
- `trace_count <= 8`;
- key `<= 256` bytes (the long-term engine's key limit).

### 6.3 Key format

```text
stage/{stage:02}/ctx/{context_hex}/t/{at_ns:020}/trial/{trial:08}/step/{step:06}
```

- `context_hex` is lowercase hex; empty context is `-`.
- `at_ns` is zero-padded to 20 digits so lexical order equals time order.
- `trial` and `step` are zero-padded for stable ordering.
- The full key is the episode identity.

Query prefixes:

| Query | Prefix |
|---|---|
| Exact | full key |
| Context | `stage/{stage:02}/ctx/{context_hex}/` |
| Stage | `stage/{stage:02}/` |
| Recent | stage prefix, then sort by `at_ns` descending |

`MemorySystems::scan` returns lexicographic key order. `recall_recent` must sort
the bounded result by `at_ns` descending.

---

## 7. Memory API contract

Implement this as a root-level wrapper in `src/memory.rs`. The wrapper is split
into stores with one owner and one format per store. A store must never write
another store's file. Cross-store consistency is recorded in the manifest.

```rust
pub struct LessonMemory {
    sensory: SensoryBuffer,          // volatile by default; optional .ltr backing
    episodes: EpisodeStore,          // required .lep store
    manifest: MemoryManifest,        // required MANIFEST.json in persistent mode
    step_ns: u64,
}

impl LessonMemory {
    pub fn open_volatile() -> SoulResult<Self>;
    pub fn open_persistent(dir: &Path) -> SoulResult<Self>;

    pub fn now_ns(&self) -> u64;
    pub fn tick(&mut self) -> u64;                    // advance by step_ns

    pub fn sense(
        &mut self,
        modality: Sense,
        payload: &[u8],
        kind: u16,
        at_ns: u64,
    ) -> SoulResult<u64>;

    pub fn record(&mut self, episode: &Episode) -> SoulResult<Vec<u8>>;
    pub fn recall(&self, key: &[u8]) -> SoulResult<Option<Episode>>;
    pub fn recall_context(
        &self,
        stage: u8,
        context: &[u8],
        limit: usize,
    ) -> SoulResult<Vec<Episode>>;
    pub fn recall_recent(
        &self,
        stage: u8,
        limit: usize,
    ) -> SoulResult<Vec<Episode>>;

    pub fn review(&mut self, key: &[u8], at_ns: u64) -> SoulResult<()>;
    pub fn retention(&self, key: &[u8]) -> SoulResult<f64>;
    pub fn forget(&mut self, key: &[u8]) -> SoulResult<bool>;

    pub fn commit(&mut self) -> SoulResult<()>;
    pub fn checkpoint(&mut self) -> SoulResult<bool>;

    pub fn stats(&self) -> MemoryStats;
}
```

Store ownership:

| Store | Responsibility | Persistence |
|---|---|---|
| `SensoryBuffer` | current percepts and trace ids | volatile; optional `traces.ltr` |
| `EpisodeStore` | typed episode records, keys, retrieval | required `episodes.lep` |
| `TraceStore` | raw trace payloads for replay | optional `traces.ltr` |
| `MemoryManifest` | store index, versions, counts, clock, checksums | required `MANIFEST.json` |
| `SparseGenerativeModel` | `A/B/C/D/E` factors | `soul-model.aiwm` |
| `LearningEvidenceStore` | Dirichlet evidence and learning config | `soul-model.alpha` |

`open_persistent(dir)` treats `dir` as the artifact root and creates `dir/memory/`
for lesson stores. The façade may back `SensoryBuffer` in volatile mode. It is
not the owner of episode persistence.

Operation ownership:

| `LessonMemory` operation | Owner |
|---|---|
| `sense` | `SensoryBuffer` |
| `record` | `EpisodeStore` |
| `recall` | `EpisodeStore` |
| `recall_context` | `EpisodeStore` |
| `recall_recent` | `EpisodeStore` |
| `review` | `EpisodeStore` |
| `retention` | `EpisodeStore` |
| `forget` | `EpisodeStore` |
| `commit` | `EpisodeStore` + `SensoryBuffer` + `MemoryManifest` |
| `checkpoint` | `EpisodeStore` + `MemoryManifest` |
| `stats` | all stores |

---

## 8. Clock and time

- Default `step_ns = 1_000_000_000`.
- Call `tick()` once per decision step, before sensing and recording.
- Use `now_ns()` for `sense`, `record`, and `review`.
- Always pass an explicit timestamp to the stores; never rely on an implicit
  clock inside a store.
- Persist the clock cursor in `MANIFEST.json` on every commit so a restart
  resumes time monotonically.
- At trial end, call `commit()` if persistent.
- At stage end, call `checkpoint()` if persistent.

Invariants:

- time is monotonic;
- every episode has a timestamp;
- old episodes have lower retention than new ones;
- `review` increases retention;
- memory-off mode does not advance or write.

---

## 9. Persistence and durability

### 9.1 Decision rule

Persist a data class only if losing it changes behaviour, evaluation, or
reproducibility. Everything else stays volatile. Each persisted class gets its
own file, magic, version, schema, checksum, and durability policy.

No shared mega-format. No store writes another store's file.

| Data class | Persist? | File | Format | Reason |
|---|---|---|---|---|
| Episodes | yes, P0 | `memory/episodes.lep` | `LEP1` append log | core lesson memory |
| Model factors | yes | `soul-model.aiwm` | AIWM v1 | learned world model |
| Learning evidence | yes, P0 | `soul-model.alpha` | `ALPH1` | Dirichlet counts and learning config |
| Manifest | yes, P0 | `memory/MANIFEST.json` | JSON | index, versions, counts, clock, checksums |
| Sensory traces | optional | `memory/traces.ltr` | `LTR1` ring log | only if trace replay or raw-trace inspection is required |
| Affect samples | no separate file | — | embedded in episode | avoid duplicate source of truth |
| Teacher signals | no separate file | — | embedded in episode | avoid duplicate source of truth |
| Short-term memory | no | — | — | out of scope for Stage 0–1 |
| Working memory | no | — | — | out of scope for Stage 0–1 |
| Episode checkpoints | optional | `memory/checkpoints/episodes.stage{N}.{seq}.lep` | `LEP1` | compaction and stage snapshots |

### 9.2 Directory layout

```text
artifacts/
  soul-model.aiwm
  soul-model.alpha
  memory/
    MANIFEST.json
    episodes.lep
    traces.ltr                 # optional
    checkpoints/
      episodes.stage0.0001.lep # optional
      episodes.stage1.0001.lep
```

The model artifacts stay outside the memory directory. The manifest records
their relative paths.

### 9.3 Per-store file format rules

Every persistent store must satisfy:

1. **Unique magic and version** — first 4 bytes are the magic; the next `u16` is
   the version.
2. **Self-describing header** — `magic`, `version`, `flags`, `created_ns`,
   `updated_ns`, `record_count`, `checksum`.
3. **Length-prefixed records** — append-only logs use `u32` length + payload.
4. **Checksum** — FNV-1a 64 over the payload region, verified on open.
5. **Recovery** — an incomplete final record is truncated to the last complete
   record and reported; earlier corruption fails closed.
6. **One writer** — one store owns one file. No cross-store writes.
7. **Atomic replacement** — manifest and checkpoints use temp file + fsync +
   rename. Append logs use append + fsync at commit.
8. **Version policy** — an unknown major version fails closed; optional stores
   may be absent only when the manifest marks them optional.

`LEP1` payloads are the `EP01` episode records defined in §6.2. The store header
is separate from the record magic, so a raw record can still be validated.

`LTR1` payloads are trace records:

```text
u64 trace_id
u16 modality
u16 kind
u64 onset_ns
u32 payload_len + payload bytes
```

`ALPH1` payloads are sparse Dirichlet rows plus the learning configuration. The
exact row encoding belongs to the learning-evidence spec, but the file must
carry its own magic, version, and checksum.

### 9.4 Manifest

`MANIFEST.json` is the single index. It is human-readable and must contain:

```json
{
  "format": "soul-memory-manifest-v1",
  "created_ns": 0,
  "updated_ns": 0,
  "clock_ns": 0,
  "stage": 0,
  "trial": 0,
  "step": 0,
  "stores": [
    {
      "name": "episodes",
      "path": "episodes.lep",
      "magic": "LEP1",
      "version": 1,
      "records": 0,
      "bytes": 0,
      "checksum": "0000000000000000",
      "required": true
    }
  ],
  "model": {
    "factors": "../soul-model.aiwm",
    "evidence": "../soul-model.alpha"
  }
}
```

Rules:

- the manifest is written atomically after every commit;
- it never contains episode payloads;
- it records the clock cursor so time resumes monotonically;
- it records optional-store absence explicitly;
- it is the only cross-store index.

### 9.5 Commit, checkpoint, and durability

| Operation | Action |
|---|---|
| `commit()` | append/flush episodes, flush optional traces, atomically rewrite manifest |
| `checkpoint()` | compact `episodes.lep` into `checkpoints/`, update manifest generation, keep the live log |
| `flush()` | flush optional trace buffer only |

Durability levels:

- **volatile** — unit tests; no files.
- **process-crash** — append logs are fsynced at commit; manifest is atomic.
- **power-loss** — same as process-crash plus filesystem barriers; the manifest
  checksum detects a torn store.

The lesson must not claim stronger durability than the store provides.

### 9.6 Compatibility

- `.smem` / `.ltm` are façade-internal. The lesson may use the façade in
  volatile mode for sensory behaviour, but those files are not required and are
  not part of the lesson persistence contract.
- Adding a new persistent class requires a new magic, version, manifest entry,
  and tests.
- Changing a record schema requires a version bump and a migration or rejection
  path.
- The model (`AIWM` + `ALPH1`) and memory (`LEP1` + `MANIFEST.json`) evolve
  independently.

---

## 10. Affect coupling

Every episode stores the affect values already produced by `EngineStep`:

- `expected_precision` — `γ̄`;
- `inferred_precision` — `γ̂`;
- `valence` — `ln(γ̄)`;
- `charge` — `AC`.

P0 uses these for reporting and retrieval. P1 uses `|valence|` or `|charge|` as a
salience score for replay.

Do not store the full continuous covariance in the first lesson. It is not
needed for Stage 0/1 and would exceed the small-scope budget.

---

## 11. Model checkpoint and learning evidence

The AIWM codec serializes `A, B, C, D, E`. It does not serialize the Dirichlet
concentrations used by `Learner`.

On reload, `Learner::with_config` rebuilds `Flat { alpha0: 1.0 }` priors from the
restored factors. Probabilities survive; evidence mass does not.

For the first lessons:

- recommended: write `soul-model.alpha` beside `soul-model.aiwm`;
- include `alpha_a`, `alpha_b`, learning rate, prior spec, and commit mode;
- `SoulModel::from_checkpoint` should accept both files or a checkpoint struct;
- add a test that continues training after reload and asserts evidence mass.

If this is not implemented, the spec must state that checkpoint/resume is
**inference-only**, not training continuation.

---

## 12. `SoulModel` integration

Changes to `src/lib.rs`:

1. Replace `memory: MemorySystems` with `memory: LessonMemory`.
2. In `practice`:
   - `let at = self.memory.tick();`
   - sense the outcome at `at`;
   - capture the trace id;
   - build and record an `Episode`;
   - recall the previous episode for the current context;
   - add recall metadata to `LessonEvent`.
3. Add `memory_on: bool` to `LessonReport` or a practice option.
4. Add `memory_stats()` and `memory_summary()` to `SoulModel`.
5. In `export_knowledge`, write:
   - `soul-model.aiwm`;
   - `soul-model.alpha` (if M-09 is implemented);
   - `lesson-knowledge.json`;
   - `memory/MANIFEST.json`;
   - `memory/episodes.lep`;
   - `memory/traces.ltr` (only if the optional trace store is enabled).
6. In `from_checkpoint`, restore the model and optional alpha; memory starts
   empty unless a `memory/` directory is supplied. Prefer a explicit checkpoint
   struct over parallel optional arguments:

   ```rust
   pub struct SoulCheckpoint {
       pub factors: Vec<u8>,             // AIWM v1
       pub evidence: Option<Vec<u8>>,    // ALPH1
       pub memory_dir: Option<PathBuf>,  // MANIFEST.json + episodes.lep
   }
   ```

`LessonEvent` additions:

```rust
pub recalled_key: Option<Vec<u8>>,
pub recalled_world_outcome: Option<Vec<u8>>,
pub recalled_teacher_signal: Option<i16>,
pub recalled_retention: Option<f64>,
pub recalled_age_ns: Option<u64>,
```

`LessonReport` additions:

```rust
pub memory_episodes: usize,
pub memory_retrievable_traces: usize,
pub memory_clock_ns: u64,
pub memory_persistent: bool,
```

---

## 13. Tests and acceptance criteria

### Unit tests

| Test | Assertion |
|---|---|
| `episode_roundtrip` | encode/decode equality for all fields |
| `episode_rejects_oversize` | context/observation/outcome/value limits enforced |
| `key_format_stable` | exact key string for a known episode |
| `clock_advances` | timestamps strictly increase across steps |
| `retention_decays` | old record retention `< 1.0` after time |
| `review_improves_retention` | reviewed retention `>` unreviewed |
| `recall_context_isolated` | only matching context returns |
| `recall_recent_ordered` | newest first |
| `episodes_reopen` | same episode after drop/reopen |
| `manifest_matches_store` | manifest counts, bytes, and checksum match `episodes.lep` |
| `store_magic_and_version` | wrong magic or major version fails closed |
| `corrupt_tail_truncated` | incomplete final record is truncated and reported |
| `optional_trace_store` | `traces.ltr` restores when enabled and is explicitly absent otherwise |
| `no_smem_ltm_dependency` | lesson episodes persist without `.smem` or `.ltm` |
| `forget_removes` | recall returns `None` |
| `memory_off_is_empty` | no writes, no recalls |

### Integration tests

| Test | Assertion |
|---|---|
| `practice_writes_episodes` | `events.len() == episodes * steps` |
| `practice_recalls_previous` | second step recalls first step in context |
| `memory_ablation_changes_report` | on/off reports differ |
| `clock_is_monotone` | all event timestamps non-decreasing |
| `checkpoint_preserves_evidence` | alpha mass survives or explicit inference-only test |
| `export_includes_memory` | `MANIFEST.json` and `episodes.lep` exist and match |
| `restart_resumes_clock` | manifest cursor resumes time monotonically |

### Acceptance gate

The first lesson is memory-complete only when:

- every step writes a typed episode with a timestamp;
- every episode can be recalled by exact key;
- context and recent queries work;
- retention changes with time;
- every required store survives reopen through its own format;
- the manifest matches the stores after reopen;
- optional trace persistence is either present and valid, or explicitly absent;
- memory-on vs memory-off changes the report;
- `cargo test --package soul-model` passes.

---

## 14. Implementation plan

1. Add `src/memory.rs`:
   - `Episode`, encode/decode, key builder;
   - `EpisodeStore` with `LEP1` header, append, scan, checksum, recovery;
   - `MemoryManifest` with atomic JSON rewrite;
   - optional `TraceStore` with `LTR1`;
   - `SensoryBuffer` (volatile façade or in-memory);
   - `LessonMemory` facade over the owned stores.
2. Add unit tests for encoding, keys, clock, retention, recall, each store's
   format, manifest consistency, corruption recovery, and persistence.
3. Integrate into `SoulModel::practice`:
   - tick, sense, record, recall, report fields.
4. Add `memory/MANIFEST.json` and `memory/episodes.lep` to `export_knowledge`.
5. Add `soul-model.alpha` (`ALPH1`) and checkpoint support (M-09).
6. Add integration tests and a memory-off mode.
7. P1: replay last `N` episodes; salience from `|valence|`.
8. P1: cap episodes per stage and forget/consolidate oldest.

The `memory/facade` crate may back the volatile `SensoryBuffer`, but it is not
the owner of lesson persistence. Do not make lesson data depend on `.smem` or
`.ltm`.

---

## 15. Open decisions

1. Is an episode per **step** or per **trial**? This spec uses per step, grouped
   by trial.
2. Is `teacher_signal` a signed code (`-1/0/+1`) or an opaque token? This spec
   uses `i16` with `-1/0/+1` for the first lessons.
3. Should `review` run on every teacher repetition, or only on probes? Default:
   only on repetition and probe.
4. Should persistent memory live under `artifacts/memory/` by default? Proposed:
   yes.
5. Should `recall_recent` scan all stage records or use a time-range query?
   Proposed: scan the stage prefix with a bounded limit; optimize later.
6. Should the alpha checkpoint be a separate file or an AIWM v2? Proposed:
   separate `soul-model.alpha` for v1 compatibility.
7. Should `episodes.lep` be one global log or one log per stage? Proposed: one
   global log, with stage in the key and per-stage checkpoints for compaction.
8. Should `MANIFEST.json` stay JSON or become binary once the store grows?
   Proposed: JSON for inspectability; revisit only if manifest size becomes a
   problem.
9. Should `traces.ltr` be enabled by default? Proposed: no for Stage 0–1; enable
   only when trace replay or raw-trace inspection is actually needed.
10. Should extensions be `.lep`, `.ltr`, and `.alpha`? Proposed: yes, one
    extension per store, plus the existing `.aiwm`.

---

## 16. Out of scope for this spec

- Full four-layer memory integration.
- Working-memory context binding.
- Short-term attention pipeline.
- Semantic/procedural consolidation.
- Multi-agent memory.
- Cross-modal binding.
- Replay scheduling.
- Automatic forgetting.
- Vector search or embeddings.
- Language grounding.
