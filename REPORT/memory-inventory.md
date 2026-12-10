# Memory — study and inventory for unified integration

Read-only study of `nexuss0781/Soul` @ `0d5657c`. No program code was modified; this
document is the study's only artifact.

| Field | Value |
|---|---|
| Subsystem studied | **Memory** (pillar 3 of 3: Emotion, Active Inference, Memory) |
| Scope | the four-layer `memory/` workspace, the `memory/facade` crate, and the root lesson memory `src/memory/` used by `SoulModel` |
| Method | reading code and contract tests; **no build, no test suite, no design** |
| Rule applied | where documentation and code disagree, code wins and the disagreement is flagged |

---

### 1. Executive summary

- **Two memory systems exist, and only one is the model's memory.** `memory/` is a shipped four-layer engine + façade (`memory-systems` crate, 57 registered operations). Root `src/memory/` is a *separate, smaller* lesson contract (`LessonMemory`) that **reuses only two pieces** of the façade: the volatile sensory ring and the volatile long-term `Memory` struct.
- **What actually persists from `SoulModel`** is a set of five independent single-writer files plus one index: `memory/episodes.lep` (`LEP1`), `memory/MANIFEST.json`, optional `memory/traces.ltr` (`LTR1`), `soul-model.aiwm` (`AIWM`), `soul-model.alpha` (`ALPH1`), `soul-model.emotion` (`EMST`), plus `lesson-knowledge.json`. **No `.smem`, `.stmem`, `.wmem`, `.ltm` file is ever created by `SoulModel`** — proven by `src/memory/mod.rs::tests::no_smem_ltm_dependency`.
- **Core state** is a typed episode per decision step (`src/memory/episode.rs::Episode`, schema 1, ≤1024 B) keyed `stage/{ss}/ctx/{hex}/t/{ns:020}/trial/{t:08}/step/{s:06}`, append-only in an in-memory `BTreeMap` and on disk via `EpisodeStore`.
- **Main entry points**: `SoulModel::{open_with, practice_with, decision, replay, snapshot, checkpoint, from_soul_checkpoint, export_knowledge}` (`src/lib.rs`); `LessonMemory::{tick, sense, record, recall*, review, retention, forget, replay_into, enforce_cap, commit, checkpoint, export_to, verify_manifest}` (`src/memory/mod.rs`).
- **Time is manual and simulated**: `LessonMemory` owns a `u64` nanosecond clock advanced by `tick()` (default 1 s) or `advance_to()`, persisted only as `MANIFEST.json::clock_ns`; the façade's own clock is pushed forward by `SensoryBuffer::advance`.

**Top 5 integration risks**

| # | Risk | Evidence |
|---|---|---|
| 1 | **No actor/provenance anywhere.** Nothing records whether the baby, a teacher, or a replay wrote an episode; `teacher_signal` is computed as `if rewarded {1} else {-1}` — the teacher is the environment. | `src/lib.rs::SoulModel::decision`; `src/memory/episode.rs::Episode` (18 fields, none attributive) |
| 2 | **Memory strength does not survive restart.** Review counts and last-review instants live only in an in-memory index and are reset to `reviews: 0, last_review_ns: header.created_ns` on recovery, so retention jumps back to ~1.0 after every reopen and all replay/review credit is lost. | `src/memory/episodes.rs::EpisodeStore::recover` (the `self.index.insert` in recovery); `::review` |
| 3 | **Two overlapping episode models and two retention laws.** `EP01`/`LEP1` vs `long_term_memory::ExplicitRecord`; `power_retention` is duplicated verbatim in `src/memory/episodes.rs::power_retention` and `long_term_memory::memory::power_retention`. Semantic/procedural views are volatile and re-created empty on every resume. | `src/memory/semantic.rs::LessonSemantics`; `src/lib.rs::from_soul_checkpoint` (`semantics: LessonSemantics::new()`) |
| 4 | **The manifest cannot detect disagreement.** On open, `sync_manifest_stores()` rewrites the entries from live store stats *before* `verify_manifest()` compares them, so the comparison is tautological for present stores; and `traces.rs::open` has **no torn-tail repair**, so one partial trace write makes the whole memory directory unopenable in trace mode. | `src/memory/mod.rs::open_persistent_with`; `src/memory/traces.rs::TraceStore::open` |
| 5 | **Fragile identity across resume.** `step_ns` is never persisted; `trial`/`step` restart at 0 in each `practice_with` call; trace ids come from a per-process counter (`next_id = max_seq + 1` at open) so `Episode::trace_ids` dangle unless the `LTR1` mirror is enabled (off by default); `forget` leaves no tombstone. | `src/memory/mod.rs::MemoryOpenOptions`; `sensory-memory/src/system.rs` (`next_id`); `src/lib.rs::decision`; `EpisodeStore::forget` |

---

### 2. Architecture inventory — all memory kinds present

| Kind / layer | Crate & key files | Responsibility | Live / façade-only / dormant | Persistence | Read path |
|---|---|---|---|---|---|
| **Sensory** (iconic/echoic/haptic ring, exp. decay) | `memory/Sensory-Memory/crates/sensory-memory/src/{system,store,ring,decay,attention,modality,trace,time,stats,persist/*}.rs` | register percepts, decay `A(t)=A₀e^{−t/τ}`, retrievability window `A≥ε`, attention/transfer sink | **Live but volatile-only** inside `SoulModel` (`src/memory/sensory.rs::SensoryBuffer`) | `.smem` exists and is tested, but `SoulModel` opens with `Persistence::Volatile` | `snapshot()`, `get/get_at(k)`, `retrievable`; trace id resolution via `SensoryBuffer::payload` |
| **Short-term** (bounded FIFO chunks, decay+interference) | `memory/Short-Term-Memory/src/{memory,chunk,config,persistence}.rs` | `C∈3..=9` chunk FIFO, rehearsal, distractor interference, `recall_above` | **Dormant w.r.t. `SoulModel`** (fully implemented & tested in its own crate) | `.stmem` (header `STMEM001`, banks `STMBANK1`) | `Memory::{peek,at_fifo,retention,inspect,recall_above}` |
| **Working** (phonological loop, sketchpad, executive, episodic buffer) | `memory/Working-Memory/src/{memory,executive,value,persistence}.rs` | 4 items/modality, 4 bindings, 2 s articulation window, focus/partner/inhibit | **Dormant w.r.t. `SoulModel`** | `.wmem` (`WMEM0001`/`WMBANK01`, 32 832 B) | `items`, `binding`, `executive`, `retention` |
| **Long-term explicit episodic** | `memory/Long-Term-Memory/src/{memory,value,persistence}.rs` | `Kind::Episodic` records, power-law retention, review, consolidation | **Dormant** as an episodic store; `SoulModel` keeps episodes in `LEP1` instead | `.ltm` (`LTMMEM01`, v1, append batches) | `retrieve_episodic`, `episodic_prefix`, `episodic_range` |
| **Long-term explicit semantic** | same | `Kind::Semantic` facts, context-free | **Live but volatile** — used *as the container* for lesson contingencies | none (always `Memory::new()`, no `Store`) | `src/memory/semantic.rs::recall_semantic` → `retrieve_semantic` |
| **Long-term procedural** | same (`ProcedureRecord`, `practice`, `procedure_strength`) | power law of practice `1−(1+n)^−0.4` | **Live but volatile** — `LessonSemantics::practice` | none | `recall_procedure` → `procedural` |
| **Long-term priming** | same (`PrimingRecord`, `expose`) | 50 ms latency facilitation | **Dormant** (no call site in `SoulModel`) | `.ltm` only if a Store were used | `priming`, `prime_latency` |
| **Long-term conditioning** | same (`ConditioningRecord`, Rescorla–Wagner) | associative strength | **Dormant** | `.ltm` only | `conditioning` |
| **Lesson episodic (the real one)** | `src/memory/{episode,episodes,mod}.rs` | typed `EP01` record per decision step, `LEP1` log, 3 query paths, retention, cap, replay | **Live** — the only memory `SoulModel` persists | `memory/episodes.lep` (`LEP1`) + `MANIFEST.json` | `recall`, `recall_context`, `recall_recent`, `recall_latest`, `EpisodeStore::iter` |
| **Raw-trace mirror** | `src/memory/traces.rs` | bounded ring of raw percept payloads so ids stay resolvable past decay | **Live only when enabled** (`MemoryOpenOptions::with_trace_store`; off by default) | `memory/traces.ltr` (`LTR1`) | `trace_payload[_any]` |
| **Affect snapshot (stored inside memory module)** | `src/memory/emotion.rs` | `(t,u,m,P,ℓ)+γ̄,γ̂`, bit-exact | **Live** (checkpoint half) | `soul-model.emotion` (`EMST`, 112 B) | `EmotionSnapshot::read` |
| **Learning evidence container** | `src/memory/evidence.rs` | durable `ALPH1` wrapper around `active_inference::evidence::LearningEvidence` | **Live** | `soul-model.alpha` | `read_evidence`, `decode_evidence` |
| **Discovered-symbol store** | `Perception/Text/src/{inventory,codec}.rs` | first-seen contiguous `u16` symbols, exposure counters | **Dormant / not wired** — README: "not wired into SoulModel … no symbols manifest entry yet" | `memory/symbols.sym` (`SYM1`) if a host calls `save` | `TextPerception::{id_of, signal_of, symbol_count}` |
| **Multi-model loader** | `memory/facade/src/loader.rs` | namespaced model dirs, `.memory-loader.lock`, fork | **Façade-only** (never used by `SoulModel`) | 4 native files per model dir | `MemoryLoader::{load, duplicate}` |

**Documented but not implemented / not true**

| Claim | Location | Reality |
|---|---|---|
| `SPECS/memory.md` §9 "per-store persistence rules" | cited by the study brief and by `src/memory/*` doc comments (`memory spec §9.3`) | **Not found.** No `SPECS/` directory exists in the tree. The cited normative spec is absent; only the doc comments encode it. |
| Canonical capacities 12 / 5 / 6 for sensory | `memory/Documentation/ARCHITECTURE.md` §2 | Overridden in lesson mode: `src/memory/sensory.rs::SENSORY_CAPACITY = 1024` with `CapacityPolicy::Extended` for all three modalities |
| "14 integration tests" | `Todo.md` §10 | Actual file has **16** `#[test]` fns; `README.md` says 16 |
| Test counts (78 vs 86) | `Todo.md` §10 vs `README.md` | Contradictory; not re-run here (built as a study, not a test run) |
| Façade is "the integration surface" for the model | `memory/facade/src/lib.rs` | The model uses 3 types from it, no façade lifecycle |

---

### 3. The two systems — overlap map

| Concept | `memory/` (façade + engines) | `src/memory/` (lesson) | `SoulModel` at runtime |
|---|---|---|---|
| Sensory register | `SensoryMemory` + `.smem`, 3 modalities, canonical τ/ε | `SensoryBuffer` wrapping `MemorySystems` **volatile**, capacity 1024 | **Uses façade** — `src/memory/sensory.rs::SensoryBuffer::volatile` → `MemorySystems::open(config, ClockMode::manual())` with `Persistence::Volatile` |
| Short-term queue | `short_term_memory::Memory` / `.stmem` | *absent* | **Unused** (grep: no `short_term` reference outside `src/memory/semantic.rs` comments) |
| Working memory | `working_memory::Memory` / `.wmem` | *absent* | **Unused** |
| Episode | `ExplicitRecord` (`Kind::Episodic`) / `.ltm` | `Episode` (`EP01`) / `LEP1` | **Uses lesson `Episode`**; `LEP1` is the episodic store |
| Semantic | `ExplicitRecord` (`Kind::Semantic`) / `.ltm` | `LessonSemantics` over `long_term_memory::Memory` (volatile) | **Uses façade *engine type*** (`memory_systems::engines::long_term_memory::Memory`), not the façade's persistence |
| Procedural | `ProcedureRecord` / `.ltm` | `LessonSemantics::practice` into the same volatile `Memory` | same as above |
| Retention law | `long_term_memory::power_retention` `R=(1+days)^{−0.5·0.7^reviews}` | `src/memory/episodes.rs::power_retention` — **identical formula, duplicated code** | lesson copy |
| Clock | `ClockMode::{manual,system}`, `Call`/`HighWater` per layer | `LessonMemory::{clock_ns, step_ns}`, `tick/advance_to` | lesson clock is authoritative; pushes façade clock (`SensoryBuffer::advance`) |
| Persistence ownership | 4 native formats + `MemoryLoader` | 1 log + 1 index + 1 optional ring | lesson files only |

**Call-site evidence for what is really used**

- `src/memory/sensory.rs::SensoryBuffer` — `MemorySystems::open(...)`, `facade.sense_at`, `facade.snapshot`, `facade.advance_ns`, `facade.now_ns`.
- `src/memory/semantic.rs::LessonSemantics` — `Memory::new()`, `store_semantic`, `retrieve_semantic`, `practice`, `procedural`.
- Everything else in `memory/facade` (short-term, working, bridges, `commit`, `checkpoint`, `health`, `catalog`, `openapi`, `render`, `json`, `memctl`, `MemoryLoader`) has **no call site** in `src/` or `tests/` (grep for `memory_systems::` returns only 9 hits, all `Sense`/`Stimulus`/engine imports).

**Keep / merge / drop for a unified model**

| Action | Item | Why |
|---|---|---|
| **Keep** | `Episode` + `LEP1` + `MANIFEST.json` + `EP01` codec | only durable, contract-tested, atomically written, fail-closed record of what happened |
| **Keep** | `SensoryBuffer` (volatile ring) + `LTR1` mirror | only way a trace id stays resolvable; `LTR1` is the difference between dangling and resolvable ids |
| **Merge** | `LessonSemantics` → a *persisted* semantic/procedural store | today it is a volatile scratchpad re-created empty on resume; the `.ltm` `Store` already exists and is tested |
| **Merge** | lesson `power_retention` → re-export from `long_term_memory` | two copies of one law will drift |
| **Drop or archive** | façade short-term + working layers *from the unified model's critical path* | no call site, no consumer; they are a parallel architecture, not a component of `SoulModel` |
| **Do not adopt** | façade `MemoryLoader`/`memctl`/`openapi` as the tool surface | 57 operations is far larger than a 135M teacher can use; see §9 |

---

### 4. Persistence catalogue — what is saved where

| Data class | Store file (rel. to artifact root) | Format & version | Owner (single writer) | Written when | Atomicity | Required? | Consequence of absence / corruption |
|---|---|---|---|---|---|---|---|
| Typed episodes | `memory/episodes.lep` | `LEP1` hdr 56 B: magic, `u16` v1, flags, created, updated, records, payload_len, generation, checksum; payload = `u32`-length-framed `EP01` records | `src/memory/episodes.rs::EpisodeStore` | `LessonMemory::commit()` → append (`write_atomic`) or header-only fsync; forced full rewrite after a `forget` | temp-file + fsync + rename + dir sync (`format::write_atomic`) | **Required** | Absent → created empty. Bad magic/major version/tail-checksum → `MemoryError::{Corrupt,Version}` (fail closed). Truncated **final** record → repaired, `RecoveryReport{truncated_bytes,header_rebuilt}`, file rewritten. Mid-log damage → error |
| Cross-store index + clock | `memory/MANIFEST.json` | `"soul-memory-manifest-v1"` JSON: created/updated/clock_ns, stage/trial/step, generation, `stores[]` (name, path, magic, version, records, bytes, checksum, required, present), `model.{factors,evidence}` | `src/memory/manifest.rs::MemoryManifest` | every `commit()` and `checkpoint()` | `write_atomic` | **Required** (implied) | Absent → a fresh manifest is synthesised with `clock = episodes.updated_ns` (**silently**). Malformed/wrong format → `Corrupt` (fail closed) |
| Raw percepts | `memory/traces.ltr` | `LTR1` hdr 56 B (**created/updated/generation written as 0**), records `trace_id,modality,kind,onset,payload_len,payload` | `src/memory/traces.rs::TraceStore` | `LessonMemory::commit()` when enabled | `write_atomic`, whole file | **Optional** (off by default; manifest records `present:false`) | Absent → ids unresolvable after decay. Any corruption (incl. torn record) → `Corrupt`, **no repair**, memory dir cannot open in trace mode |
| Stage checkpoints | `memory/checkpoints/episodes.stage{N}.{seq:04}.lep` | `LEP1` with `FLAG_COMPACTED`, `generation+1` | `EpisodeStore::compact_to` (via `LessonMemory::checkpoint`) | `LessonMemory::checkpoint()` only | `write_atomic` | Optional (never read back by any code path) | Absent → `stats.checkpoints` recomputed by directory count (`count_checkpoints`); loss is cosmetic today |
| Model factors | `soul-model.aiwm` | `AIWM` v1 (magic `AIWM`, `u32` v1, CRC-32 IEEE) | `active_inference::model::codec` | `export_knowledge_with_evidence` | **plain `fs::write` — not atomic** | Required for resume | Absent → `SoulModel::open` still works (empty learner); `from_soul_checkpoint` fails. Bad magic/CRC → error |
| Learning evidence | `soul-model.alpha` | `ALPH` + `u16` v1, 56 B hdr (created/updated/rows/generation/payload_len/FNV-1a), literal Dirichlet rows | `src/memory/evidence.rs` | `export_knowledge_with_evidence`; `write_evidence` keeps created + bumps generation | `write_atomic` | Optional (`SoulCheckpoint::evidence: Option`) | Absent → evidence restarts at prior (documented). Corruption → fail closed (`a_corrupt_store_fails_closed`) |
| Affect loop | `soul-model.emotion` | `EMST` magic, `u16` v1, flags, 12 × `f64` BE, FNV-1a → 112 B | `src/memory/emotion.rs::EmotionSnapshot` | `export_knowledge_with_evidence` | `write_atomic` | Optional | Absent → affect restarts from prior (`engine_snapshot_from` reconstructs only the loop). Non-finite → rejected on encode **and** decode |
| Lesson summary | `lesson-knowledge.json` | hand-formatted JSON v2 | `SoulModel::export_knowledge_with_evidence` | export | **plain `fs::write`** | Optional, **never read** | Any corruption is harmless; nothing parses it |
| Discovered symbols | `memory/symbols.sym` | `SYM1`, 20 B header + 24 B records LE, exposure/onset counters | `Perception/Text` (`save`) | host-driven; **no call site in `SoulModel`** | sibling `.tmp` + rename (no dir fsync — README states this is not power-loss durable) | Optional, not in the manifest | Absent → symbol ids restart at 0. Corruption never repaired |
| Façade stores | `memory.smem`, `memory.stmem`, `memory.wmem`, `memory.ltm` | `.smem` (magic `\x89SMEM\r\n\x1a`, v1.0, 4 KiB superblock, CRC32C slots); `.stmem` (`STMEM001`/`STMBANK1` v1); `.wmem` (`WMEM0001`/`WMBANK01`, 64+2×16384); `.ltm` (`LTMMEM01` v1, 96 B hdr, CRC-32 batches) | each engine | façade `commit`/transactions | per-engine (double bank / append+CRC / fixed arena) | **Not present in `SoulModel` artifacts** | Never created by `SoulModel` (`no_smem_ltm_dependency`) |

Arithmetic worth flagging: if a future model naively flips sensory persistence on with `SENSORY_CAPACITY = 1024`, `.smem` becomes ≈ 64 MiB (iconic, 1024 × 65 600 B) + ≈ 16 MiB (echoic) + ≈ 4 MiB (haptic) ≈ **84 MiB**, from `slot_stride(max_payload)` × capacity with the default `max_payload` 64/16/4 KiB.

---

### 5. Time, identity, and keys

| Aspect | Today | Citation |
|---|---|---|
| Clock modes | `ClockMode::Manual(Arc<ManualClock>)` / `ClockMode::System(Arc<SystemClock>)`. `MemorySystems::new()` = volatile + **manual at 0**; `new_live()` = volatile + **system** (UNIX ns). `SoulModel` always uses the manual one. | `memory/facade/src/system.rs::{new,new_live}`; `time.rs::ClockMode`; `src/memory/sensory.rs::volatile` |
| Who advances time | `LessonMemory::tick()` (`clock_ns += step_ns`), `advance_to(ns)` (never backwards), and `record()` implicitly (`if episode.at_ns > clock_ns`). Sensory façade is dragged along by `SensoryBuffer::advance`. | `src/memory/mod.rs::{tick,advance_to,record}`; `src/memory/sensory.rs::advance` |
| Step size | `DEFAULT_STEP_NS = 1_000_000_000`; `MemoryOpenOptions::with_step_ns` / `set_step_ns` (rejects 0). **Not persisted in any file.** | `src/memory/mod.rs` |
| Façade clock discipline | one `Call` per operation; per-layer `HighWater`; mutation instant = `max(clock, layer high-water)`; `mark()` also pushes the clock forward | `memory/facade/src/call.rs::{Call::for_layer,HighWater}`; `system.rs::mark` |
| Timestamps across resume | `clock_ns = max(manifest.clock_ns, episodes.updated_ns)`; sensory ring is re-sensed at original onsets, then `advance(clock_ns)`; `LTR1` re-registers at stored `onset_ns` | `mod.rs::open_persistent_with`; `sensory.rs::restored` |
| Monotonicity guarantees | episode log: `updated_ns` only ever `max`-ed; `LEP1` header carries generation; façade layers refuse clock regression (`ClockRegression`) and are repaired by the open-time handshake (`advance_clock` no-op transaction); STM/WM/LTM engines each guard their own high-water | `episodes.rs::commit`; `memory/Documentation/ARCHITECTURE.md` §9; `memory/facade/tests/architecture.rs::reopening_with_an_earlier_clock_still_makes_progress` |
| Episode key | `stage/{stage:02}/ctx/{hex|-}/t/{at_ns:020}/trial/{trial:08}/step/{step:06}` — zero padding makes lexical order = time order within stage/context | `episode.rs::Episode::key`, `stage_prefix`, `context_prefix` |
| Stage / trial / step addressing | `stage: u8` (0 = feeling, 1 = 1D), `trial: u32` = `episode` loop index of the *current* `practice_with` call, `step: u32` = inner loop index. **Both restart at 0 on every run and are not restored.** `MANIFEST.json` stores the last `stage/trial/step` but nothing reads them back. | `src/lib.rs::practice_with`, `::decision`; `mod.rs::record` writes `manifest.stage/trial/step`; no reader |
| Trace ids | global, monotone, non-zero, allocated by an `AtomicU64` seeded at `max_seq + 1` on open → **new ids after restart**, so an `Episode::trace_ids` entry resolves only through the `LTR1` mirror (`TraceStore::get(trace_id)` keeps the original id) | `sensory-memory/src/system.rs` (`next_id`, `allocate_id`); `sensory.rs::payload`; `traces.rs::get` |
| Symbol ids | first-seen contiguous `u16` 0..65 536, order = discovery order, stable across restart via `SYM1` | `Perception/Text/src/{inventory,codec}.rs`; README §"SYM1 persistence" |
| Identity of the model / run | **none.** No epoch, run id, agent id, actor id, or parent-pointer in any store or record. | absence across `episode.rs`, `manifest.rs`, `episodes.rs` |

---

### 6. Read paths and derived views

| Path | Real mechanism or report-only | Notes / limits | Proving test |
|---|---|---|---|
| Exact key | **Real** — `BTreeMap<Vec<u8>, Episode>::get`, O(log n) | key is content-derived, so a byte-identical step is a duplicate-key error | `tests/memory_contract.rs::recall_by_exact_key_roundtrips_the_record` |
| Context recall | **Real** — ordered range scan over the context prefix, oldest-first, `limit` | O(log n + k) | `::context_and_recent_queries_answer_correctly` |
| Recency recall | **Real but O(n log n) per stage** — collects the whole stage then sorts by `at_ns` desc | "bounded scan" claim is about the stage prefix, not the sort | same test; `src/memory/episodes.rs::tests::clock_advances` |
| Latest in context | **Real** — `recall_recent_context(..,1)` | one episode | `::the_second_step_recalls_the_first` (`src/lib.rs`) |
| Retention score | **Derived, not stored** — `R=(1+days)^{−0.5·0.7^reviews}` from an **in-memory** index | resets to ~1.0 on reopen (risk 2) | `::retention_decays_with_time_and_reviews_strengthen_it` |
| Review | **Real mutation of volatile state only** — `reviews+=1`, `last_review_ns=at`; not encoded into `EP01`, not in `LEP1`, not rebuilt on open | nothing in the file changes | same test; `episodes.rs::tests::review_improves_retention` |
| Forget | **Real** — removes from map + index, rebuilds payload, forces full-file atomic rewrite; **no tombstone** | an auditor cannot tell "forgotten" from "never existed" | `::bounded_growth_keeps_the_newest_episodes`; `mod.rs::tests::forget_and_retention` |
| Stage cap / bounded growth | **Real** — `enforce_cap` forgets oldest until `≤ cap`; also applied per-record when `MemoryOpenOptions::with_stage_cap` | two independent caps exist (option + `PracticeOptions`) | `::bounded_growth_keeps_the_newest_episodes`; `mod.rs::tests::episodes_cap_is_bounded` |
| Replay | **Real and mutating** — `SoulModel::replay` builds a *fresh* `Engine` from `lesson_engine_config()` (flat prior, ignores restored evidence), and `replay_through` feeds a **synthesised** 2-step sequence `engine.step(1−success); engine.step(success)` per episode. The learned world model is updated; each replayed episode is reviewed. | not faithful re-experiencing: the stored `observation`/`action` are not replayed, only `success` | `::replay_feeds_stored_episodes_back_through_the_learner`; `mod.rs::tests::replay_serves_the_bounded_slice` |
| Semantic view | **Real query over a volatile store** — `retrieve_semantic(key)` then parse `"v1;s;{succ};{trials};{p:.17}"` | rebuilt only by folding episodes again; **no rebuild API exists**, so after resume it is empty until new episodes arrive | `::recall_modulation_and_derived_semantics_are_observable`; `src/memory/semantic.rs::tests::contingencies_track_success_rate` |
| Procedural view | **Real query over a volatile store** with a volatile `practiced: BTreeSet<(stage,ctx,action)>` index; reports `attempts == successes == practices` | `write_procedural` ignores its `_successes` parameter | `src/memory/semantic.rs::tests::procedures_track_repeated_successes` |
| Rejected-outcome / recency-weighted ranking | **not found** — no scoring, no TTL sweep, no embeddings (explicitly out of scope in `Todo.md` §13) | | — |
| Memory on/off ablation | **Real** — `LessonMemory::set_enabled(false)` makes `tick` a no-op, `sense`/`record` error, every recall empty; `practice_with` skips all memory ops and synthesises `at_ns` for reporting only | environment and learning are identical | `::memory_on_and_off_produce_different_reports`; `src/lib.rs::tests::memory_ablation_changes_the_report`; `mod.rs::tests::memory_off_is_empty` |
| Cross-store consistency | **Weak** — see risk 4 | `verify_manifest` is only meaningful if called *after* an external file change, as `src/main.rs::resume` does | `::every_store_reopens_from_its_own_format_and_the_manifest_agrees` |

---

### 7. Couplings to the other two pillars

**To Active Inference** (`active_inference`)

| Interface | Direction | Citation |
|---|---|---|
| `Engine::step(observation) -> EngineStep` supplies `action, belief, valence, charge, expected_precision, inferred_precision` — the affect columns of every episode | AI → Memory | `src/lib.rs::decision`; `active_inference/src/engine.rs::EngineStep` |
| `Learner::{export_evidence, restore_evidence}` ↔ `ALPH1` container — exactly one definition of the counts | bidirectional, via `src/memory/evidence.rs` | `src/memory/evidence.rs`; `active_inference/src/learn.rs` |
| `Engine::{snapshot, restore_snapshot}` ↔ `EMST` (loop only: `belief` is re-injected as `point_mass(2,0)`, `rng` hard-coded `0x5EED`) | bidirectional | `src/lib.rs::engine_snapshot_from` |
| `EmotionCoupling::set_expected_precision` is called by memory (recalled-valence prior `γ̄ ← γ̄·exp(κ·v_recalled)`) | **Memory → AI** (the only memory→inference write path) | `src/lib.rs::decision` (`recall_modulates_precision`) |
| `SparseGenerativeModel::to_bytes/from_bytes` ↔ `AIWM` | bidirectional | `active_inference/src/model/codec.rs` |

**To Emotion**

| Interface | Direction | Citation |
|---|---|---|
| `emotion_engine::EngineState (t,u,m,P,ℓ)` + `γ̄,γ̂` stored verbatim in `EMST` | Emotion → Memory (adds nothing new to memory) | `src/memory/emotion.rs::EmotionSnapshot` |
| Per-episode affect columns `valence, expected_precision, inferred_precision, charge` come from `EngineStep` | AI/Emotion → Memory | `episode.rs::Episode`; `src/lib.rs::decision` |
| `teacher_signal` is a function of the *world outcome*, not of Emotion (even though the comment says "comfort/discomfort code") | — | `src/lib.rs::decision`: `let teacher_signal: i16 = if rewarded { 1 } else { -1 };` |

**Dependency graph** — acyclic today: `active_inference → emotion_engine`; `soul-model → {active_inference, memory-systems}`; `src/memory/* → memory-systems` (sensory + long-term engine types only). Memory never calls back into AI except through the coupling setter.

**Circularity risks for the unified model**

1. Recalled valence → `γ̄` → next decision → new episode → next recall is already a **closed loop through memory**; a metacognition layer that reads episodes and adjusts `γ̄` would make a second loop over the same variable with no attribution of which loop caused which change.
2. `replay` mutates the *shared* `world` model through `&mut self.world` — memory writes can change the learner, so "memory read" and "learning" are not separable (see §6).
3. `EMST` restores only the loop; if metacognition later mutates precision, `EMST` and `EP01` can disagree about `γ̄` at the same instant.

---

### 8. Metacognition visibility

**Can an auditor reconstruct who did what and when, today?** Partially — and *who* is entirely missing.

| Question | Answer | Evidence |
|---|---|---|
| **When** | **Yes**, for episodes: `Episode::at_ns` (lesson clock), plus `MANIFEST.json::clock_ns/created_ns/updated_ns`, `LEP1` header `created_ns/updated_ns/generation`, `ALPH1` generation, `EMST` (no timestamp at all). | `episode.rs`; `episodes.rs::Header`; `manifest.rs`; `emotion.rs` (no time field) |
| **What** (the operation) | **Yes** for the decision step: 18 typed fields. **No** for `review`, `forget`, `replay`, `checkpoint`, `commit`, `export`. | `Episode`; `mod.rs::{review,forget,replay_into,checkpoint}` return `()` or a counter |
| **Who** (baby vs teacher vs metacognition vs replay) | **No.** No actor/role/source field anywhere. `teacher_signal` is derived from `success`, so the teacher is indistinguishable from the environment; `teacher_trace_id` is an echoic trace of `b"comfort"`/`b"discomfort"` written by the same code path as the outcome trace. `FLAG_PROBE`/`FLAG_NO_TEACHER` exist but are **never set** by `SoulModel` (only re-exported). | `lib.rs::decision`; `episode.rs::{FLAG_PROBE,FLAG_NO_TEACHER}` (grep: no `.probe(`/`.no_teacher(` call site) |

**Operations that leave no trace**

| Operation | Evidence left | Gap |
|---|---|---|
| `recall*` (all four paths) | **none** — reads are `&self` and write nothing | a curriculum cannot tell what the baby "thought about" |
| `review` | volatile `reviews`/`last_review_ns`, lost on restart | no audit of strengthening |
| `forget` (and `enforce_cap`) | episode simply disappears; `payload` rebuilt, `write_atomic` replaces the file | **no tombstone** → deletion is invisible |
| `replay` | only the review counter (which is also volatile) | nothing records that episode X was replayed at time T, nor the ordering used |
| `checkpoint` | a new `LEP1` file + `generation+1` in the manifest | no record of *why* or of who triggered it |
| `commit`/`export_to` | rewritten manifest (`updated_ns`, `generation`) | no actor, no operation log |
| Semantic/procedural folding | nothing persisted at all | derived views vanish |
| Teacher writing anything | not expressible | there is no teacher write path |

**Envelope fields a metacognition layer needs that do not exist yet**

1. `actor` — `{Baby, Teacher, Metacognition, Replay, External}`.
2. `op` — the operation that produced the record (`Observed`, `Taught`, `Recalled`, `Reviewed`, `Forgotten`, `Replayed`).
3. `caused_by` — parent key / causal id (e.g. the episode a recall was served from, the key a review targeted).
4. `epoch` / `run_id` — so a resumed run is distinguishable from the one it continued (`trial` restarts at 0 today).
5. `schema`/`format` version of the *store*, not just `EP01`'s (currently `LEP1` v1 only).
6. `confidence`/`source` on semantic facts (today `Contingency` has counts but no provenance).
7. `deletion_reason` + tombstone for `forget`.
8. A `clock_source {Manual, System}` tag, since `step_ns` is not persisted and the same `at_ns` can mean different durations in different processes.

---

### 9. Candidate clean tools for the transformer teacher

Candidates only, deliberately small. Nothing here is a schema; the point is which ones already exist.

| Tool | Purpose | Inputs | Outputs | Side effects | Exists today? | Fabrication risk |
|---|---|---|---|---|---|---|
| `observe` | record one decision step | `stage, trial, step, context, observation, action, world_outcome, teacher_signal, affect…` | `key`, `at_ns` | appends an `EP01`; may `sense` 1–2 traces; may forget via cap | **yes** — `LessonMemory::record` + `sense`; envelope must be assembled by the caller today | ⚠️ **HIGH** — a teacher calling this writes any episode it likes, with `teacher_signal` unverifiable; nothing marks it as teacher-authored |
| `recall_by_key` | exact lookup | `key` | episode or null | none | **yes** — `LessonMemory::recall` | low |
| `recall_context` | all episodes of one stage+context, oldest first | `stage, context, limit` | episode list | none | **yes** — `recall_context` | low |
| `recall_recent` | newest N of a stage | `stage, limit` | episode list | none | **yes** — `recall_recent` | low |
| `review` | strengthen one episode | `key, at_ns` | ok | mutates volatile retention index | **yes** — `review` | ⚠️ medium — self-review can inflate retention; and it silently vanishes on restart |
| `forget` | delete one episode | `key` | `bool` | **irreversible, tombstone-free rewrite** | **yes** — `forget`, `enforce_cap` | ⚠️ **HIGH** — a teacher can erase a learner's history with no audit trail |
| `retention` | read decayed strength | `key` | `f64` | none | **yes** — `retention`/`retention_at` | low (but misleading after restart) |
| `checkpoint` | compact the log into a stage file | — | `bool` | writes `checkpoints/*.lep`, bumps manifest generation | **yes** — `LessonMemory::checkpoint` | low |
| `export` | copy stores to another root | `dir` | written file list | writes into a second tree | **yes** — `export_to` | medium (can clone false history) |
| `restore` | reopen from an artifact root | `dir` | stats | reads all stores | partly — `LessonMemory::open_persistent`, `SoulModel::from_soul_checkpoint` | medium |
| `learned_fact` / `contingency` | `P(success\|context)` | `stage, context` | counts + probability | none | **yes but volatile** — `SoulModel::contingency` | ⚠️ medium — reads a scratchpad, not a store; indistinguishable from "no data" after resume |
| `replay` | re-experience newest N | `stage, limit` | count | **mutates the world model and review counters** | **yes** — `SoulModel::replay` | ⚠️ **HIGH** — a teacher could "replay" fabricated content to reinforce it, and the effect on the learner is not attributable |
| `health` / `stats` | diagnostics | — | counts, clock, persistence flags | none | **yes** — `memory_stats`, `memory_summary`, `verify_manifest` | low; should be the *only* tool with no attestation requirement |
| `remember_fact` (persisted semantic) | durable fact with source | `key, value, source` | ok | new store needed | **no** — `LessonSemantics` is volatile | ⚠️ needs `source` from day one |
| `forget_trace` | drop a percept | `key` | ok | tombstone | **no** | as `forget` |

**Flagged for the design:** `observe`, `forget`, `replay` and `review` are the four candidates that let a teacher write, erase, reinforce or re-weight memory **without metacognition being able to see it**, because no record carries an actor, no deletion leaves a tombstone, and review state is not even persisted. Any tool schema that exposes them to the teacher must route them through an envelope that metacognition observes and counter-signs.

---

### 10. Only-if-needed external patterns

| Gap (from above) | Pattern | What it would replace / add | Cost |
|---|---|---|---|
| Review history and retention reset on every restart (§5, risk 2); `EP01` has no room for it | **Append-only review/event log** (event sourcing): every `review`, `forget`, `replay` becomes its own small record with `(key, actor, at_ns)` | Adds a second side-store `memory/reviews.…` or bumps the log to record types; replaces the in-memory `index` in `EpisodeStore` | Medium: new format + versioning + manifest entry + recovery rules; must stay one-writer |
| `forget` leaves no tombstone; auditor cannot distinguish deletion from absence (§8) | **Tombstones** (already a solved problem inside this repo: `.ltm` writes delete tags `TAG_EPI_DELETE`) | Reuses the `TAG_*` idea from `long_term_memory::persistence`; replaces the payload rebuild in `EpisodeStore::forget` | Low–medium: payload growth bounded by a compaction rule (`.ltm` has `checkpoint`) |
| No actor/role/cause anywhere (§8) | **Provenance envelope** on the record (W3C-PROV-style *shape*, not its RDF stack) | Adds `actor`, `op`, `caused_by`, `epoch` to `EP01` → schema v2 | Medium: version bump + migration + every reader updated; the codec is hand-written and version-strict (`Version` error) so old files would be rejected — needs an explicit v1→v2 path |
| Semantic memory is a derived volatile scratchpad with no source (§6) | **Bitemporal fact tuples** `(fact, source, confidence, valid_from, recorded_at)` | Replaces the `"v1;s;…"` string in `LessonSemantics` | Medium: new persisted semantic store; the `.ltm` semantic `Store` already exists and is tested — cheapest place to put it |
| Episodic knowledge never becomes semantic; there is no scheduled consolidation | **Complementary learning systems** consolidation job (episodic → semantic, offline) | Would give `LessonSemantics` a rebuild path from `LEP1` (currently impossible after resume) | Low for a bounded batch over `EpisodeStore::iter`; the job itself must be explicit (the repo has no scheduler by design) |

Nothing else is needed. No vector search, no embeddings, no graph memory: `Todo.md` §13 explicitly excludes them, and no gap above requires them.

---

### 11. Minimal first integration slice

**Seam: a read-only `memory_recall` tool bound to `LessonMemory`'s existing three query paths, plus a `memory_health` tool — no new persistence, no schema change.**

Why this one: it is the smallest surface that (a) gives the future unified model and the 135M teacher real memory access, (b) cannot create false memories, (c) is already fully implemented and contract-tested, and (d) forces the clock/key discipline (`stage`, `context`, `limit`, key bytes) to be decided before any write tool exists.

Concretely:

```rust
// three existing calls, one envelope, no new file
recall_by_key(key: &[u8])                  -> Option<Episode>   // LessonMemory::recall
recall_context(stage: u8, ctx, limit)      -> Vec<Episode>      // LessonMemory::recall_context
recall_recent(stage: u8, limit)            -> Vec<Episode>      // LessonMemory::recall_recent
memory_health()                            -> MemoryStats + manifest summary // stats(), verify_manifest()
```

The envelope should be emitted *by the tool layer, not stored*: `{op, at_ns: LessonMemory::now_ns(), hits, latency}` returned alongside the payload, so metacognition observes every recall without a new format.

**Acceptance test that would prove the seam** (`tests/memory_tool.rs`, one test):

1. Open `SoulModel::open_with(dir, ..)`; run `practice(2, 3)`; `commit()`.
2. Call each of the four tools in-process; capture `(keys, at_ns, world_outcome, success, teacher_signal)` per hit.
3. Drop the model; reopen with `SoulModel::open(dir)`; call the same four tools again.
4. Assert:
   - identical key sets and identical episode field values across the restart (this is the thing that *cannot* be assumed today for anything derived);
   - `recall_by_key` on a forgotten key returns `None` **and** the health envelope reports a different record count (a probe that currently would pass silently — it forces the tombstone question early);
   - the envelope reports `op` and `at_ns` for every call, and `at_ns` is non-decreasing across the whole session including the restart;
   - no new file appears in `memory/` (`std::fs::read_dir` snapshot equality) — proving the seam added zero persistence.

That test is small, fails today on exactly the points in risks 2 and 4, and does not commit the design to any write tool.

---

### 12. Open questions

1. **One episode model or two?** Does the unified model keep `EP01`/`LEP1` (rewriting the semantics into `EP02` with an actor) or move episodes into the already-durable `.ltm` episodic store and drop `LEP1`? The `.ltm` store already has tombstones, generations, torn-tail recovery and a checkpoint compaction — `LEP1` has none of those except atomic rewrite.
2. **Where does review history live** if it must survive restart — new side file, `EP02` extension, or the `.ltm` review path?
3. **Who is allowed to write?** Is the teacher a writer of episodes, a separate "taught" record type, or only a reward/punishment signal routed through Emotion?
4. **Is `teacher_signal` allowed to diverge from `success`?** Today it cannot (`if rewarded {1} else {-1}`), which makes the teacher unobservable; the field exists and is documented as independent (M-06) but is never exercised independently.
5. **What is the epoch/run identity** of a resumed model, and does `trial`/`step` restart or continue?
6. **Does replay need to be faithful** (replay the stored `observation` and `action`) or is the synthetic 2-step sequence the intended contract? Replay currently also mutates the shared world model.
7. **Do semantic/procedural views get persisted**, and what is their source-of-truth rule when episodes are forgotten or capped?
8. **Should `step_ns` and `clock_source` be persisted** so a resumed run's `at_ns` keeps meaning the same duration?
9. **Do we keep the façade's short-term and working layers** in the unified model at all, or archive them? They have no consumer today and their formats would add three more stores.
10. **Is `symbols.sym` part of memory?** It is dormant and unlisted in the manifest; if the transformer teacher needs token identity, `SYM1` is the natural anchor and would need a manifest entry.

---

### Coverage checklist

**Files actually read** (all, or the relevant full sections):

- `src/lib.rs`; `src/main.rs`; `Cargo.toml`; `README.md`; `Todo.md`; `tests/memory_contract.rs`
- `src/memory/{mod,episode,episodes,format,error,traces,sensory,emotion,manifest,semantic,evidence}.rs`
- `memory/README.md`; `memory/Documentation/{ARCHITECTURE,DURABILITY}.md`
- `memory/facade/src/{lib,system,time,config,call,layer,loader}.rs`; `{openapi,render,json}.rs` (headers only); `memory/facade/Cargo.toml`; `memory/facade/bin/memctl.rs` (command list + usage)
- `memory/Sensory-Memory/.../src/{system,store,attention,decay,modality,trace,time,persist/format}.rs` (heads and key symbols)
- `memory/Short-Term-Memory/src/{lib,config,memory,chunk,persistence}.rs`; `memory/Working-Memory/src/{lib,executive,value,memory,persistence}.rs`; `memory/Long-Term-Memory/src/{lib,memory,value,persistence}.rs`
- `active_inference/src/{engine,learn,evidence}.rs` (relevant symbols); `active_inference/src/model/codec.rs` (head); `active_inference/Cargo.toml`; `Emotion/Cargo.toml`; `Emotion/src/engine.rs::EngineState`
- `Perception/Text/{README.md,src/codec.rs,src/inventory.rs,src/lib.rs}` — boundary section only

**Files not found**

- `SPECS/memory.md` (no `SPECS/` directory at all — the "memory spec §…" citations in code point at an absent document)
- any actor/provenance/epoch field
- any persisted review index
- any tombstone in `LEP1`
- any rebuild API for `LessonSemantics`
- any vector/embedding store

**Areas left unknown / deliberately not opened**

- full bodies of `memory/facade/src/{catalog,openapi,render,loader}.rs` (only signatures, counts and doc headers); `memctl` command implementations
- `memory/papers/01…05`, `memory/verification/*`
- `memory/Documentation/{API-REFERENCE,DATA-MODEL,CLI,ERRORS,COMPLEXITY,AGI-INTEGRATION,MODEL-LOADER}.md` beyond §4 of `AGI-INTEGRATION.md`
- FFI/CLI crates of each engine; `Perception/Text` beyond its `SYM1` boundary

**Not run:** no build, no test suite (per the read-only instruction), so every test count above is read from source, not observed.
