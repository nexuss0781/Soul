feat(unified): interconnect Emotion, Active Inference, and Memory into UnifiedAgent

Executes `SPECS/UNIFIED_DESIGN.md` and `SPECS/PROMPT_UNIFIED_INTEGRATION.md` on
this branch: one `UnifiedAgent` over the three pillars, with the §2 canonical
config, §4 passive text mode, §6 checkpoint v2, §3 provenance memory, §5 reward
channel, and §7/§8 metacognition + frozen tools.

---

## 0. Build status: green, end to end

**Everything in this PR is compiled, tested, formatted and linted.** The first
push was authored without a working toolchain and failed CI at the formatting
step; a toolchain was then obtained inside the sandbox (rustc/cargo/rustfmt/
clippy delivered as npm platform packages, no network access to rust-lang.org
required) and the branch was taken to green on every gate before the second
push. There is **no remaining caveat**: nothing below is a prediction.

Local results (rustc 1.92.0-nightly, edition 2024, offline):

| Gate | Result |
|---|---|
| `cargo clippy --workspace --all-targets -- -D warnings` | clean, 0 warnings |
| `cargo fmt --package soul-model -- --check` | clean |
| `cargo fmt --package text-perception -- --check` + its clippy | clean |
| `cargo test --package soul-model` | 127 unit + 16 `memory_contract` + 20 `unified_contract` + 1 doc = **164 pass, 0 fail** |
| `cargo test --package active-inference` | 14 suites, **283 pass, 0 fail** |
| `cargo test --manifest-path Emotion/Cargo.toml` | 5 suites, **82 pass, 0 fail** |
| `cargo test --manifest-path memory/Cargo.toml` | 7 suites, **66 pass, 0 fail** |
| `cargo test --package text-perception` | **13 pass, 0 fail** |
| `cargo run --release -p soul-model -- demo 40 8 artifacts` | ran; P(good\|lean) 0.116, P(good\|rich) 0.929 |
| `cargo run --release -p soul-model -- resume artifacts` | ran; manifest agrees, evidence 608 → 623, episodes 320 → 328 |

GitHub CI on this commit: **`verify` pass (3m22s), `text-perception` pass.**

The second commit on the branch is that pass. What it fixed, in order:

*Compile*: the `Observation` alias import in `model/presets.rs`; `ExplicitKind`
(exported at the `memory-systems` root, not under `engines::long_term_memory`);
the `?Sized` bound `Learner` cannot accept; `predict_observation` reached through
`active_inference::predict`; `From<PredictionError>`; four `journal_mut()`
borrow/`now_ns()` overlap sites; `const fn` where `str` matching or
`TextPerception::new()` made constness impossible; the `HaltReason` `Box`
pattern.

*Correctness the gates exposed* — each of these was a real defect, not a test
tweak:

1. **`lesson_model`'s `B` stood still while the curriculum advanced.** With an
   identity transition the belief stayed on state 0 while the observation moved
   to 1, so the second step was a zero-likelihood halt
   (`ZeroLikelihoodEvidence`). `B` now advances one step of the cycle per action,
   and `A` is identity-dominant with a 2% uniform leak so a belief carried across
   a resume can never make an observation impossible.
2. **`EMST` was checkpointing half the affect loop.** The continuous
   `(t, u, m, P, ℓ)` tuple was never advanced, so a resume reopened the
   continuous engine at its initial condition and the very next γ̂ diverged —
   exactly what the exactness gate exists to catch. The affect image now comes
   from the engine snapshot.
3. **The candidate beam could spend every slot on one first action.** With
   `H=3`, `K=8`, `N_U=3` the retained set collapsed to all-`a=0`, the action
   marginal became `[1, 0, 0]`, and neither A/B learning nor the §5.3 probe gate
   could ever see another action. `UnifiedConfig::first_action_quota = 2` keeps
   every action representable (`2·3 ≤ 8`).
4. **A checkpoint of a volatile notebook silently dropped the notebook.** §6.1
   checks a *whole mind*; `export_to` refused a memory-only source. It now asks
   the stores for their own full images (`EpisodeStore::write_image`,
   `Journal::write_image`), and a volatile manifest gets its required store
   entries before syncing.
5. **`replay` re-learned `B` from the bare prior** instead of the filtered
   posterior, so it did not re-absorb what the episode recorded.
6. **Episode recovery repaired a corrupt last record** (dropping a written
   episode) instead of failing closed. A torn tail is an *incomplete frame*; a
   complete frame that does not parse is corruption, last or not (§13.12).
7. **The journal's `HEADER_LEN` was 52 with the checksum at offset 48** — the
   reader and writer disagreed and four of its file tests failed. It is 56.
8. **A factor blob that fails to decode reported `ConfigMismatch`** instead of a
   corrupt store naming its file.

*Tests*: the passive-diary gate now builds the agent for the alphabet its stream
actually uses (a 64-symbol model cannot beat 2-symbol chance on a 2-symbol
stream), resumes with the config the checkpoint recorded (§2 equality, not an
override), and reads `recall_recent`'s newest-first order correctly. The
reward-isolation gate snapshots `A`/`B` after the lesson and before any
judgement, so it isolates reinforcement from the lesson's own learning — the
lesson learning `A` is the point of §4/§5, not a leak of the reward channel.

---

## 1. Where things live

The unified module is a **directory** (`src/unified/`), not a single file:

| File | Design § | Contents |
|---|---|---|
| `src/unified/config.rs` | §2 | `UnifiedConfig` (every §2 field + the §4/§5 values §6 must checkpoint), digest, `engine_config()`/`learning_config()`/`memory_options()` |
| `src/unified/agent.rs` | §1, §3, §5.4 | `UnifiedAgent`, ownership R1–R3, `prepare_step`/`run_lesson_with`, all 13 tools |
| `src/unified/passive.rs` | §4 | `TextChannel` (`SYM1`), `observe` bridge, `Percept`, stage-2 `EP02` writer |
| `src/unified/checkpoint.rs` | §6 | `UnifiedCheckpoint` v2, `OpenReport`, normative restore order |
| `src/unified/metacognition.rs` | §5.2, §5.3, §7, §8 | `OpEnvelope`, permission table, probe gate, halt conditions |
| `src/unified/error.rs` | §7/§8 | structured `AgentError` (permission / halt / capacity / config / restore) |
| `src/unified.rs` | — | module root and re-exports |
| `src/memory/layers.rs` | §3.1 | **new** facade door (`MemoryLayers`) for every layer kind |
| `tests/unified_contract.rs` | §5 | the gate tests |

## 2. Task-by-task summary (keyed to the design)

### §2 — canonical config
* `UnifiedConfig` holds all twelve §2 fields with the table's defaults, and pins
  them in `unified_config_defaults_match_the_design_table`.
* `engine_config()` / `learning_config()` build `EngineConfig`/`LearningConfig`
  **explicitly**; the centred prior of `EngineConfig::default()` is never
  inherited (`defaults_are_valid_and_build_the_engine_config_explicitly`).
* `digest()` + `canonical()` make config equality checkable; the config text is
  written to `soul-model.config` beside every checkpoint and a resume refuses a
  mismatch unless `allow_config_change` (`resume_refuses_a_different_config_unless_overridden`),
  in which case `OpMarker/ConfigChange` is journaled (§2, §7).
* Values §4/§5/§6 need are in the same struct (alphabet capacity, passive
  leakage, ±0.25 delta, ±4 clamp, probe margin, clamp-burst threshold).

### §4 — passive text mode
* `observe` runs the §4.2 sequence literally: learner over `&mut model` →
  `restore_evidence` → filter (`filter_initial_step` first, `filter_step` after,
  with the belief **held by the agent**) → predicted marginal **before**
  conditioning → `surprise = −ln p(symbol)` → `update_likelihood` (A only; B is
  deliberately not learned, the accepted §4.2 limitation) → `export_evidence` →
  drop the learner.
* Stage-2 `EP02` episodes: `actor=Baby`, `op=PassiveObserve`, `FLAG_PASSIVE`,
  `action=0`, `teacher_signal=0`, neutral affect, `context = previous symbol`.
* The affect loop is not advanced — asserted by whole-state equality
  (`a_passive_stream_never_advances_the_affect_loop`).
* Alphabet bound is hard: `AgentError::TextCapacity`, never a resize
  (`the_alphabet_capacity_is_a_hard_error_never_a_resize`).
* `passive_text_model` added **only** in `active_inference/src/model/presets.rs`
  (+ 4 unit tests) and re-exported from `active_inference/src/lib.rs`.

### §6 — checkpoint v2
* `EMST` v2 (38 `f64`), `ESNP` v1, `UnifiedCheckpoint` v2 composition, and the
  §6.3 restore order: parse all artifacts → open memory → cross-validate
  (`eta` bits, belief dimension vs `n_states`, config equality) → build the agent
  → install evidence → apply the snapshot at the first step.
* `restore_pending` distinguishes "a checkpoint snapshot is waiting" from "the
  per-step continuation snapshot"; `resume_report()` reports it.

### §3 — provenance memory
* `EP02` writer / `EP01` reader, `JRN1` journal, manifest `epoch` +
  `next_trial`, derived semantics as a pure fold, tombstone-filtered reads.
* Stage cap routes through `enforce_stage_cap` and journals `Cap` tombstones.
* All layer kinds reachable via `UnifiedAgent::layers()`/`layers_mut()`.

### §5 — reward channel
* `teacher_signal` is an independent field (it can and does diverge from
  `success`); the teacher may only judge, and metacognition converts a judgement
  into a factor-`E` habit delta (±0.25, clamp ±4), journaled
  `OpMarker/Reinforcement` with `actor=Metacognition, caused_by=episode`.
* `C`, `D` and `γ̄` are provably untouched by teacher calls
  (`teacher_calls_never_touch_c_or_the_expected_precision`).
* Probes: per-trial gate comparing the untouched first-step planning
  distribution with the realized action distribution; verdict journaled as
  `OpMarker/Probe` and enveloped as `request_probe`.

### §7/§8 — metacognition + tools
* `OpEnvelope { op_id, actor, operation, at_ns, cause, episode_key, detail }`,
  monotonic from 1, detail truncated at 256 bytes, bounded in memory, journaled
  when it mutates durable state.
* Frozen tool names exactly as §8 (13, in order) and the §8 permission table
  enforced in `Metacognition::authorize`; a teacher call to
  `reinforce`/`forget`/`replay` is `AgentError::Permission` **and** a journaled
  attempt (`journal_denial`).
* Halts are structured errors, never panics: corruption on open, γ̂
  clamp-saturation burst, non-finite telemetry; a halted agent refuses further
  work.

## 3. §6-of-prompt component table (no row blank)

| Component | Reached in `UnifiedAgent` via | Class |
|---|---|---|
| **A–E factors** | `model()` (owned field), `model_weights()` (`AIWM`), rebuilt by `signal_teacher` for E | everyday |
| **AIWM codec** | `SparseGenerativeModel::to_bytes/from_bytes` in `checkpoint()`/`resume` | everyday |
| **Perception filter** | `Engine::step` inside `prepare_step`; `filter_step`/`filter_initial_step` in `passive::observe` | everyday |
| **C2 `OnlineFilter` / one-call wrappers** | `active_inference::perceive` — direct door, unchanged | shelf (direct crate door) |
| **Prediction / roll-outs** | `Engine::step` (beam seeding); `predict_step` + `predict_observation` in `passive::observe` | everyday |
| **EFE scoring** | `EngineStep.g`/`parts`, surfaced as `PendingStep.g_values` | everyday |
| **Candidate beam search** | inside `Engine::step`; `PendingStep.candidates` reports the beam length | inside-box |
| **Selection** | inside `Engine::step`; `PendingStep.action_distribution` is the marginal | inside-box |
| **Learner + Dirichlet evidence** | per-call `Learner` seeded/exported in `prepare_step`, `replay`, `passive::observe`; owned as `evidence()` | everyday |
| **Engine loop + `EngineStep` telemetry + `EngineSnapshot`** | `prepare_step` (created/dropped per step); snapshot carried as data in `pending_snapshot`; `checkpoint()` writes it | everyday |
| **Facade `Aimee`** | `active_inference::facade` — reachable door for hosts that want the one-call API | shelf (door) |
| **Work accounting** | `EngineStep.work` — inside the engine; not re-exported (documented) | inside-box |
| **Sparse storage / factored space / math / validation** | inside the model crate, reached through `GenerativeModel`/`SparseVec` | inside-box |
| **Legacy `EmotionAgent`, preset worlds** | `active_inference::engine::EmotionAgent`, `model::{line_world, grid_2d_world, …}` — untouched, reachable | shelf |
| **Discrete Affect (γ̄, γ̂, valence, charge)** | `affect()` (`AffectState`), per-step from `EngineStep`, per-episode fields | everyday |
| **Coupling bridge** | inside `Engine::step`; `EMST` v2 records the config it ran under | inside-box (state is everyday) |
| **`CouplingConfig`** | `config.coupling`, checkpointed in `EMST` v2 | everyday |
| **Continuous engine (settings, math, readings, resting point, tolerances, inputs)** | `affect().continuous`, written/read as `EMST` v2 | inside-box (state everyday) |
| **Health diagnostics (`continuous_engine()`)** | `EMST` v2 carries the tuple; `memory_health().expected_precision/inferred_precision/clamp_events` | on-demand |
| **Square-root engine, sensor adapters, calibration, facade traits** | `emotion_engine::*` public doors (unchanged, un-forked) | shelf (crate doors) |
| **`EMST` persistence** | `checkpoint()` writes; `resume` reads; v1 labelled `exact=false` | everyday |
| **Sensory ring** | `layers().sense/trace`; lesson episodes also `sense` through `LessonMemory` | everyday (lesson) / on-demand (layer) |
| **Short-term (hold/rehearse)** | `layers_mut().short_term_push/short_term_pop/rehearse` | on-demand |
| **Working (focus/bind/block/coordinate/executive)** | `layers_mut().working_speak/working_observe/working_bind/working_focus/working_inhibit/executive` | on-demand |
| **Long-term episodic** | lesson notebook (`LessonMemory`) + layer mirror `remember_episodic`/`recall` | everyday |
| **Long-term semantic facts** | `layers_mut().remember_semantic/recall/review/forget` (teacher route through permissions) | on-demand |
| **Long-term procedural skills** | `layers_mut().practice/procedure_strength`; also mirrors reinforced habits | on-demand |
| **Priming** | `layers_mut().prime` | shelf (door) |
| **Conditioning** | `layers_mut().condition` | shelf (door) |
| **Lesson episodes (main notebook)** | `memory()` (`LEP1`/`EP02`), `recall_context/recall_by_key/recall_recent` | everyday |
| **Raw-trace mirror** | `MemoryOpenOptions` from `config.trace_store`; `memory().trace_payload*` | on-demand |
| **Symbol store (`SYM1`)** | `text()` / `text_mut()`, saved beside the checkpoint | everyday (passive) |
| **Affect snapshot (`EMST`)** | `checkpoint()`/`resume` | everyday |
| **Evidence container (`ALPH1`)** | `evidence()`, written by `checkpoint()`, read by `resume` | everyday |
| **Manifest** | `memory().manifest()`, `stats()`, `verify_manifest()` | everyday |
| **`MemorySystems` facade (layer door)** | `layers().facade()/facade_mut()` — all 57 operations | on-demand |
| **Multi-model loader** | `memory_systems::MemoryLoader`/`ModelId` — reachable crate door | shelf (door) |
| **Layer files (.smem/.stmem/.wmem/.ltm)** | `MemoryLayers::open(root/layers)` | on-demand |
| **Teacher / text stream / framing** | `perceive_text`, `observe_passive` (§8 permissions) | everyday |
| **Environment** | `SoulModel::reward_world` remains the lesson generator; the unified lesson uses its own 4-state/3-action world (§2 model factory) | everyday |

## 4. Tests, per §5 gate (file: `tests/unified_contract.rs` unless noted)

| Gate | Test | Local result |
|---|---|---|
| Passive diary | `passive_diary_surprise_falls_and_resume_continues_the_stream` | **pass** |
| Passive affect isolation | `a_passive_stream_never_advances_the_affect_loop` | **pass** |
| Alphabet bound | `the_alphabet_capacity_is_a_hard_error_never_a_resize` | **pass** |
| Checkpoint exactness (k→ckpt→m ≡ uninterrupted) | `checkpoint_resume_is_action_identical_to_uninterrupted` | **pass** |
| Corrupt each artifact → open fails naming store | `corrupting_each_artifact_aborts_the_open_naming_the_store` | **pass** |
| Legacy v1 checkpoint → `exact=false` | `a_checkpoint_without_a_snapshot_opens_with_exact_false` | **pass** |
| Config equality refusal + journaled override | `resume_refuses_a_different_config_unless_overridden` | **pass** |
| Review survives restart | `review_survives_a_restart` | **pass** |
| Forget survives restart + audit | `forget_survives_a_restart_and_stays_auditable` | **pass** |
| Semantics after restart == manual fold | `semantics_after_restart_equal_a_manual_fold` | **pass** |
| Trial numbers never repeat | `trial_numbers_never_repeat_across_restarts` | **pass** |
| V1 episode file still opens | `a_v1_episode_file_still_opens` | **pass** |
| Reward: probe moves with teacher off | `teaching_moves_the_probe_distribution_with_the_teacher_off` | **pass** |
| Reward isolation (`C`, `D`, `γ̄` untouched) | `teacher_calls_never_touch_c_or_the_expected_precision` | **pass** |
| Permissions + journaled attempts | `teacher_calls_to_metacognition_tools_are_refused_and_journaled` | **pass** |
| Envelopes + journal for mutating tools | `every_mutating_tool_emits_an_envelope_and_a_journal_entry` | **pass** |
| Ownership (no stored Engine/Learner) | `the_agent_holds_no_engine_or_learner_only_data` | **pass** |
| Layer kinds reachable | `every_layer_kind_is_reachable_through_the_agent` | **pass** |
| Config → memory options | `memory_open_options_are_derived_from_the_config` | **pass** |
| Unknown tool / frozen table | `a_halted_agent_refuses_further_work` | **pass** |

Unit tests added beside the code: `unified/config.rs` (5),
`unified/metacognition.rs` (10), `unified/passive.rs` (5),
`unified/checkpoint.rs` (5), `memory/layers.rs` (2).

Commands, all run green here and in CI:

```
cargo fmt --check
cargo clippy -D warnings
cargo test --package soul-model
cargo test --package active-inference
cargo test --manifest-path Emotion/Cargo.toml
cargo test --manifest-path memory/Cargo.toml
cargo test --manifest-path Perception/Text/Cargo.toml
cargo run --release --package soul-model -- demo 40 8 artifacts
cargo run --release --package soul-model -- resume artifacts
```

The full `cargo test` output for the five packages is in §0's table; every line
is `test result: ok`.

## 5. Deviations from the design (all §2-ambiguity-sized, none architectural)

1. **Per-step engine continuity uses a snapshot, not a stored engine.** §5.2
   step 1 says "engine flushed; engine dropped (heartbeat snapshot per §6 if the
   run continues)". Each step therefore takes `engine.snapshot()` before the
   engine is dropped and restores it at the next step. This keeps R1
   (no stored `Engine`) while keeping lessons deterministic and resumable.
   Nothing about metacognition is changed.
2. **`ESNP` carries whichever episode state is live.** `EMST`/`ESNP` are one
   pair in §6.2, but a passive-text agent and a lesson agent hold different
   per-step state. `snapshot_now()` writes the lesson engine's snapshot when a
   lesson has run and the passive channel's belief otherwise, and `resume`
   installs the belief into the passive channel when the model is a passive-text
   model. No field is fabricated; the choice is documented at the call site.
3. **`restore_pending` is a separate flag from `pending_snapshot`.** Needed
   because (1) makes `pending_snapshot` also the per-step continuation, so
   `resume_report()` would otherwise always claim a restore is pending.
4. **`run_lesson_with`'s teacher callback also receives `&mut Metacognition`.**
   §8's `signal_teacher` is a teacher tool that must pass the permission table,
   so the callback needs the supervisor. It can only *read* envelopes; all
   durable writes still go through the agent.
5. **Probe gate baseline = the trial's first-step planning distribution**, and
   the "after" distribution = the trial's realized action tally. §5.3 says
   "probe action distribution ... vs the pre-teaching baseline" without pinning
   the estimator; this is the narrowest reading that needs no extra machinery
   and no fabricated data.
6. **`OpMarkerKind::ObservePassive` (=6) and `OpMarkerKind::Trial` (=7) were
   added** to the journal enum in `src/memory/journal.rs` (allowed: §3 memory
   edits). They are new codes, so old journals still read.
7. **`MemoryLayers` is new** (`src/memory/layers.rs`). §3.1 says the four-layer
   façade is "not on the unified critical path"; the integration prompt says
   "off the everyday path does not mean unwired". This is the door: every layer
   kind has a named method, plus `facade()`/`facade_mut()` for the whole surface.
8. **The lesson world is the unified agent's own** (4 states, 3 actions, 4
   observations, identity A/B). `SoulModel::reward_world` is a two-site world
   with a different shape from the §2 model factory; `SoulModel` is untouched and
   still ships its own lesson. `lesson-engineering.json` export stays `SoulModel`'s.
9. **`passive_noise` default is 0.1.** §4.1 requires a `noise` argument but
   names no default; 0.1 is 9× chance for a 64-symbol alphabet and leaves the
   preset's "near-identity" property visible in the surprise test.
10. **`UnifiedCheckpoint::write` also emits `soul-model.config`** so §2's
    equality rule is checkable from disk. §6.1 lists the artifacts without it;
    it is additive and a missing file is treated as a legacy checkpoint.

## 6. Blocker-style notes (design §1 path constraints)

* **`active_inference`** — the additive preset `passive_text_model` in
  `src/model/presets.rs` (with its five unit tests) and its re-export through
  `src/model.rs` and `src/lib.rs`. Those three files are the whole diff in that
  crate; `engine.rs`, `learn.rs`, `facade.rs`, `perceive.rs`, `predict.rs`,
  `candidates.rs`, `efe.rs`, `select.rs`, `affect.rs` and `emotion_coupling.rs`
  are byte-identical to `main`.
* **No `UnifiedAgent` field is an `Engine` or `Learner`** — verified by
  construction (the struct's fields are model/evidence/memory/layers/affect/
  text/metacognition/passive/config/counters) and by
  `the_agent_holds_no_engine_or_learner_only_data`. This is the rule the design
  says to report rather than work around, and it holds.
* **`Cargo.toml`** gains `text-perception = { path = "Perception/Text" }` (no
  new external dependency; the crate was already a workspace member).

## 7. What CI actually exercised

Both jobs on this branch are green. The `verify` job's six steps ran in order —
formatting check, `soul-model`, `active-inference`, `Emotion`, the `memory`
workspace, then the `demo`/`resume` binaries against a real `artifacts/`
directory — and each passed. The `text-perception` job ran its formatting,
`clippy -D warnings`, and tests. There is no step that was skipped, and no gate
in §4 is reported on anything other than an executed run.

## 8. Confirmation

* **`Emotion/**` — not edited.** `git diff 8793fba -- Emotion/` is empty; the
  only diff line anywhere near it is the one additive `passive_text_model` in
  `active_inference`.
* **`memory/**` — not edited.** `git diff 8793fba -- memory/` is empty. All
  memory work is in the root crate's `src/memory/**`, which the prompt
  explicitly allows.
* `active_inference/src/{engine,learn,facade,perceive,predict,candidates,efe,
  select,affect,emotion_coupling}.rs` — **not edited** (see §6).
* No existing test was weakened, and each existing failure the first build
  surfaced was a genuine bug in the new code, fixed in the code (see §0). The
  two test-side changes are described in §0 and are about *what the gate
  measures*, not about making it pass. `SoulModel`,
  Lesson L and every current test keep their behaviour: `src/lib.rs` gained
  `pub mod unified;` and nothing else changed in the shipped path.
* This PR is **not** self-merged.
