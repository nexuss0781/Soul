# Todo — First Pre-Linguistic Lessons: Memory Contract

Implementation checklist for the **Memory Specification — First Pre-Linguistic
Lessons** (`soul-model` Stage 0 feeling, Stage 1 1D contingency/value),
dated 2026-12-08.

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done and tested.

Everything below is implemented inside this repository; no new crate
dependency is introduced for serialization, hashing, or JSON.

**Verified state — GitHub Actions, run `48032794019`, job `verify`: success,
zero annotations.** Every step green:

| Step | Result |
| --- | --- |
| Check formatting (`cargo fmt --package soul-model -- --check`) | success |
| Test unified model | success |
| Test active inference | success |
| Test the emotion engine (both copies) | success |
| Test the memory workspace | success |
| Run reward-and-penalty lesson and export model knowledge | success |
| Prove that a resume continues the lesson | success |

**Verified locally, whole workspaces (doctests included):**

| Crate | Tests |
| --- | --- |
| `soul-model` | 86 passed, 0 failed (69 unit + 16 contract + 1 doctest) |
| `active-inference` | 278 passed, 0 failed |
| `emotion-engine` (`Emotion/`) | 100 passed, 0 failed |
| `emotion-engine` (`active_inference/Emotion/`) | 86 passed, 0 failed |
| `memory` workspace | 66 passed, 0 failed |

`cargo build --release --package soul-model` → clean, zero warnings.
`cargo fmt --check` clean on every file this branch touches.

_History:_ earlier runs on this branch (for example `48020899141`) failed
before executing anything — the annotation read *"The job was not started
because recent account payments have failed or your spending limit needs to be
increased."* Once the repository's Actions quota was cleared, run `48032794019`
executed every step and passed.

---

## 0. Groundwork

- [x] Baseline checkout builds and the two shipped tests pass.
- [x] Record the *actual* local state of the tree so the plan is grounded:
      the memory façade (`memory/facade`) failed to compile on modern rustc
      because `MemoryLoader::load` borrowed `self.loaded` twice (`E0499`/`E0502`).
      Root workspace CI was red on `main` for that reason.
- [x] Repair `MemoryLoader::load` (borrow-scope fix, no API change) so the
      façade — the lesson's volatile sensory backend — compiles again.

## 1. `src/memory/episode.rs` — episode record (M-02)

- [x] `Episode` struct with exactly the §6.1 fields:
      `schema_version, stage, flags, trial, step, at_ns, context, observation,
      action, world_outcome, teacher_signal, teacher_trace_id, valence,
      expected_precision, inferred_precision, charge, success, trace_ids`.
- [x] Flag helpers over `u16` (`FLAG_PROBE`, `FLAG_NO_TEACHER`), with
      `teacher_trace_id = None` implying the no-teacher flag.
- [x] Deterministic big-endian binary codec `EP01` with `u16`-prefixed byte
      strings and a `u8` trace count.
- [x] Encode limits enforced: `MAX_ENCODED_BYTES = 1024`,
      `MAX_FIELD_BYTES = 64`, `MAX_TRACES = 8`, `MAX_KEY_BYTES = 256`.
- [x] `Episode::key()`:
      `stage/{stage:02}/ctx/{hex|-}/t/{at_ns:020}/trial/{trial:08}/step/{step:06}`.
- [x] Query-prefix helpers: `stage_prefix`, `context_prefix`, `age_ns`.
- [x] Unit tests: round trip, defaults, oversize rejection, bad magic,
      unknown schema, key stability, key bound.

## 2. `src/memory/episodes.rs` — required `LEP1` log (M-03, M-08)

- [x] 56-byte header: magic `LEP1`, version `u16`, flags, created/updated ns,
      record count, payload length, FNV-1a 64 checksum of the payload region.
- [x] Length-prefixed (`u32`) `EP01` records, append-only, fsync on commit.
- [x] Index `BTreeMap<Vec<u8>, Entry>` giving exact lookup, lexicographic
      context scanning, and bounded recent-order retrieval.
- [x] Recovery: an incomplete/garbled *final* record is truncated to the last
      good record and **reported** (`RecoveryReport`); earlier corruption and a
      bad header checksum fail closed.
- [x] Unknown magic / unknown major version fails closed.
- [x] `record`, `recall`, `recall_context`, `recall_recent`, `latest_in_context`,
      `review`, `retention`, `forget`, `compact_to`, `len`, `stats`,
      `checksum_hex`, `is_dirty`.
- [x] Commit strategy: full atomic rewrite when the payload grew or a record was
      forgotten, otherwise frame append + header rewrite + fsync.
- [x] Power-law retention identical to the long-term engine:
      `R = (1 + days)^(-0.5 * 0.7^reviews)`, `DAY_NS = 86_400_000_000_000`.
- [x] Unit tests: retention decay, review strengthening, context isolation,
      recent ordering, forget, reopen, corrupt-tail repair, corrupt-prefix
      failure.

## 3. `src/memory/manifest.rs` — `MANIFEST.json` (M-08 §9.4)

- [x] Purpose-built JSON writer + parser (`JsonValue`), no serde.
- [x] Contents: `format: "soul-memory-manifest-v1"`, `created_ns`, `updated_ns`,
      `clock_ns`, `stage`, `trial`, `step`, `generation`, `stores[]`
      (name, path, magic, version, records, bytes, checksum, required, present),
      `model.factors` / `model.evidence` paths.
- [x] The optional trace store is **declared even when off**, with
      `present: false` — absence is explicit, not silent.
- [x] Atomic rewrite (`write_atomic` + `sync_directory`).
- [x] `verify_manifest` re-checks every present store against its entry on open
      and after export; mismatch is an error.
- [x] Clock cursor persisted every commit; restart resumes time monotonically.
- [x] Unit tests: manifest matches store, store magic/version, reopen,
      clock resume, export copies every store.

## 4. `src/memory/traces.rs` — optional `LTR1` ring (M-07)

- [x] `LTR1` log of `u64 trace_id, u16 modality, u16 kind, u64 onset_ns,
      u32 len + payload`, bounded capacity (default 256), checksummed header.
- [x] Disabled by default; `MemoryOpenOptions::with_trace_store()` enables it.
- [x] `LessonMemory::sense` registers in the volatile sensory façade
      (memory-systems), returns the trace id, and mirrors the raw trace into
      `traces.ltr` when the optional store is on.
- [x] Trace id resolves through the façade ring first, then the `LTR1` mirror;
      `trace_payload(Modality, id)` / `trace_payload_any(id)`.
- [x] On reopen with the store enabled the volatile register is *restored* from
      `LTR1` at original onsets, so trace ids stay resolvable across a restart
      while still obeying decay (`SensoryBuffer::restored`).
- [x] Unit/integration tests: ring drops the oldest, payload limit enforced,
      corrupt store fails closed, reopen, present-or-explicitly-absent.

## 5. `src/memory/sensory.rs` + `mod.rs` — the façade (M-01, §7)

- [x] `open_volatile()` / `open_persistent(dir)` (artifact root; creates
      `dir/memory/`) / `open_persistent_with(dir, options)`.
- [x] Clock: `step_ns` default `1_000_000_000`; `now_ns`, `tick`, `advance_to`;
      monotone, persisted cursor adopted on reopen.
- [x] `sense(modality, payload, kind, at_ns)`, `sense_now`, `record`, `recall`,
      `recall_context`, `recall_recent`, `recall_latest`, `review`, `retention`,
      `retention_at`, `forget`, `commit`, `checkpoint`, `export_to`,
      `verify_manifest`, `stats`, `manifest`, `episodes`, `sensory`.
- [x] `MemoryStats` (episodes, payload bytes, retrievable/stored traces, clock,
      persistence flags, checkpoints, dirty).
- [x] Memory-off mode: `set_enabled(false)` makes `tick`/`sense`/`record` no-ops
      and every recall return empty/`None`; nothing is written or advanced.
- [x] `checkpoint()` compacts into
      `memory/checkpoints/episodes.stage{N}.{seq:04}.lep` and bumps the manifest
      generation; the checkpoint count is recovered on reopen.
- [x] `export_to(root)` copies `episodes.lep`, `MANIFEST.json` and (when present)
      `traces.ltr` into `root/memory/` without moving or closing the source.
- [x] Sensory ring capacity raised to 1024 per modality under the extended-capacity
      policy, so a full lesson's traces are a real working set; τ/ε stay canonical.
- [x] Tests: memory off is empty, no `.smem`/`.ltm` dependency, sense→trace-id
      links, bounded cap, checkpoint compaction, replay slice.

## 6. `ALPH1` learning evidence (M-09, Option B)

- [x] The evidence **data type** is
      `active_inference::evidence::LearningEvidence` (single definition), produced
      by `Learner::export_evidence()` and consumed by
      `Learner::restore_evidence(&ev)`.
- [x] `src/memory/evidence.rs` adds only the durable container `ALPH1`:
      magic `ALPH`, version `u16`, flags, created/updated ns, rows, generation,
      payload length, FNV-1a 64 checksum; payload = learning rate, prior tag +
      value, commit tag, action count, `alpha_a`, then `alpha_b[u]`.
- [x] Rows are `(u32 target, f64 alpha)`, alpha strictly positive, sorted by
      target; dims are checked against `n_sources/n_targets/max_degree`.
- [x] Files: `soul-model.alpha` beside the `AIWM` factors. `AIWM` stays v1.
- [x] `restore_evidence` validates dims against the *current* model and fails
      closed on a foreign model; non-positive concentrations are rejected.
- [x] `SoulCheckpoint { factors, evidence, memory_dir }` is the checkpoint form.
      `SoulModel::from_soul_checkpoint` restores factors, then evidence, then
      reopens `memory/`.
- [x] Tests: exact mass round trip (`active-inference` learn suite), `ALPH1`
      encode/decode round trip, corruption rejection, foreign-model rejection.

## 7. `SoulModel` integration (§12)

- [x] `memory: MemorySystems` replaced by `memory: LessonMemory` (the façade is
      still used *inside* the sensory buffer, volatile only).
- [x] `practice`/`practice_with`: `tick` → recall previous episode of the
      context → `engine.step` → sense outcome + teacher traces → build `Episode`
      → `record` → (optional) derive semantics.
- [x] `LessonEvent` additions: `at_ns`, `tick`, `trace_id`, `recalled_key`,
      `recalled_world_outcome`, `recalled_teacher_signal`, `recalled_retention`,
      `recalled_age_ns`, `recall_modulated_precision`, `key`.
- [x] `LessonReport` additions: `memory_episodes`, `memory_retrievable_traces`,
      `memory_clock_ns`, `memory_persistent`, `evidence`.
      Helpers: `recalled_events()`, `modulated_events()`.
- [x] `PracticeOptions`: `stage`, `memory_on`, `commit_each_trial`,
      `recall_modulates_precision` + `recall_gain`, `max_episodes_per_stage`,
      `replay_last_n`, `derive_semantics`; builders `memory_off()`,
      `with_recall_modulation`, `with_stage_cap`, `with_replay`, `with_semantics`.
- [x] Commit at every trial boundary when persistent (spec §8); `checkpoint()`
      at stage boundaries.
- [x] `export_knowledge` writes `soul-model.aiwm`, `lesson-knowledge.json`,
      `memory/MANIFEST.json`, `memory/episodes.lep`
      (+ `memory/traces.ltr` only when enabled);
      `export_knowledge_with_evidence` also writes `soul-model.alpha`.
- [x] `from_checkpoint(bytes)` keeps its original signature; memory starts empty.
- [x] `memory_stats()`, `memory_summary()`, `memory()`, `memory_mut()`,
      `learned_outcomes()`, `model_weights()`, `contingency()`, `checkpoint()`.
- [x] CLI: `demo` (persistent lesson + checkpoint + export), `resume`
      (reopen and prove the manifest agrees), `recall` (newest remembered steps).

## 8. M-11 — proof that memory influences reporting (P0)

- [x] `LessonEvent` carries the recalled episode metadata (key, outcome, teacher
      signal, retention, age).
- [x] `LessonReport` carries the memory summary and a recalled-event count.
- [x] Memory-on vs memory-off produce a different report *with identical
      learning*; contract tests `memory_on_and_off_produce_different_reports`
      and unit test `memory_ablation_changes_the_report` assert it.

## 9. P1 upgrades (behavioural influence, bounded growth)

- [x] **M-12** replay: `SoulModel::replay(stage, limit)` and in-loop
      `replay_through` re-perceive and re-learn the newest `N` episodes oldest
      first at trial boundaries, and review each one.
- [x] **M-13** bounded episodic growth: `LessonMemory::enforce_cap` (also applied
      per record when `MemoryOpenOptions::with_stage_cap` is set) forgets the
      oldest episodes of a stage beyond the cap.
- [x] **M-14** recalled valence modulates precision:
      `γ̄ ← γ̄ · exp(κ · v_recalled)` applied through
      `EmotionCoupling::set_expected_precision` before the step, reported in
      `LessonEvent::recall_modulated_precision`.
- [x] **M-15** semantic memory: `LessonSemantics` folds each episode into a
      per-context contingency `P(success | context)` in the shipped long-term
      engine's semantic branch (`stage/{s}/sem/{ctx}`).
- [x] **M-16** procedural memory: each repeated successful action strengthens
      through the long-term engine's `practice()` bookkeeping
      (`stage/{s}/proc/{ctx}/act/{action:04}`), and `recall_procedure` reports the
      strongest action with the engine's own `practices` count (skill curve
      `1 - (1+n)^-0.4`). Lookups go through a bounded
      `(stage, context, action)` index rather than a scan.

## 10. Tests and acceptance (§13)

- [x] Unit tests inside `src/memory/` (per-format codecs, recovery, retention,
      caps, checkpoints, manifest agreement, memory-off).
- [x] `tests/memory_contract.rs` — 14 integration tests, one per clause:
      1. `every_step_writes_a_typed_timestamped_episode`
      2. `recall_by_exact_key_roundtrips_the_record`
      3. `context_and_recent_queries_answer_correctly`
      4. `retention_decays_with_time_and_reviews_strengthen_it`
      5. `every_store_reopens_from_its_own_format_and_the_manifest_agrees`
      6. `the_optional_trace_store_is_valid_or_explicitly_absent`
      7. `memory_on_and_off_produce_different_reports`
      8. `checkpoint_restores_factors_evidence_and_memory`
      9. `bounded_growth_keeps_the_newest_episodes`
      10. `replay_feeds_stored_episodes_back_through_the_learner`
      11. `recall_modulation_and_derived_semantics_are_observable`
      12. `a_corrupt_store_fails_closed`
      13. `the_contract_run_is_deterministic`
      14. `evidence_rows_survive_encoding`
- [x] `cargo test --package soul-model` green
      (**78 passed, 0 failed**: 63 lib + 14 integration + 1 doctest).
- [x] `cargo fmt --check` clean on `src/`, `src/memory/`, `tests/`,
      `active_inference/src/`.
- [x] The demo step in CI (`cargo run --release --package soul-model -- demo 40 8
      artifacts`) exercises persistence, checkpointing and export end to end.

## 11. Documentation

- [x] `README.md`: memory contract summary, artifact layout with formats,
      memory-on/off, resume semantics, retention, limitations.
- [x] `Todo.md` (this file): implemented checklist, formats, tests, deviations.

## 12. Exact resume across all three stateful subsystems

- [x] `emotion-engine` gained `Engine::with_state(params, state)`: restore the
      maintained tuple `(t, u, m, P, ℓ)` with the same validation a processed
      record gets (finite values, SPD covariance to the declared tolerance,
      `t >= t₀`). `Emotion/src/engine.rs` and the copy `active_inference` builds
      (`active_inference/Emotion/`) both carry it, and both test suites prove a
      restored engine produces bit-identical next outcomes.
- [x] `active_inference::Engine::{snapshot, restore_snapshot}` capture the
      belief, previous action, log-evidence, step counter, RNG stream, and the
      whole affective loop (continuous state + both precisions).
      `EngineSnapshot` is the resumable value type.
- [x] `EmotionCoupling::{snapshot, restore}` expose the loop alone.
- [x] New store `soul-model.emotion` (`EMST`, 112 B): magic, version, 12
      big-endian scalars, FNV-1a checksum; `EmotionSnapshot` rejects non-finite
      values on encode *and* decode.
- [x] `SoulCheckpoint` gained `emotion`; `from_soul_checkpoint` restores it;
      `export_knowledge` writes `EMST`; `SoulModel::emotion_state()` reports it.
- [x] A resumed `practice_with` installs the restored evidence into the live
      learner and restores the affect loop into the live engine, so the run
      *continues*: integration test `training_continues_the_evidence_after_a_resume`
      asserts the mass grows past the checkpoint instead of restarting.
- [x] CI-parity run of `demo` then `resume` shows
      `evidence 308.0 -> 323.0, episodes 160 -> 168`.

## 13. Known deviations / explicit limitations

- [x] `traces.ltr` is **off by default** (spec §15 decision 9); when off the
      manifest records `present: false` for that store.
- [x] `memory/checkpoints/` is written only by `checkpoint()` (stage boundary),
      not by `commit()` (trial boundary) — the live log stays authoritative.
- [x] Teacher signal is a signed `i16` (`-1/0/+1`) for the first lessons; the
      field is opaque to memory (any `i16` round-trips).
- [x] Episode granularity is per **step** (grouped by trial).
- [x] `soul-model.alpha` is a separate file; `AIWM` stays v1 and is unchanged.
- [x] `SoulModel::evidence()` returns the snapshot retained from the last
      training run (or `None` before any training); `LessonReport::evidence` is
      the same snapshot taken from the live learner at the end of a run.
- [x] ~~No restore-from-`EngineState` constructor for the continuous
      `emotion-engine`.~~ **Resolved:** `Engine::with_state` exists in both copies
      of the crate and `EMST` carries the loop; a resumed run continues the
      exact continuous and discrete affect state.
- [x] The `EMST` checkpoint carries the *affective loop*, not the perceptual
      filter. That is not a limitation of the lesson: `practice_with` resets the
      engine at every trial boundary by design, so there is no across-trial
      belief to resume.
- [x] `memory-systems` has no test target run by this crate (it is a path
      dependency built as part of `soul-model`).
- [x] No vector search / embeddings / automatic forgetting beyond the explicit
      cap (out of scope).
