# Unified Model Design — One Coherent Baby AGI from the Three Pillars

**Status:** Execution-ready design. The six decisions in §0 are LOCKED.
**Base:** `main` @ `5d738b7` (all three fix PRs merged; combined CI green)
**Evidence:** `REPORT/EMOTION_INVENTORY.md`, `REPORT/ACTIVE_INFERENCE_INVENTORY.md`,
`REPORT/memory-inventory.md` — every finding cited below traces to these.
**Execution:** §9. One phase = one PR. No half fixes: a phase is done only
when its acceptance tests (§9) pass in CI.

---

## 0. Locked decisions (the six wants)

| # | Decision | Rule |
|---|---|---|
| D1 | **Provenance everywhere** | Every stored record and every external operation carries actor, operation, cause, and run identity. Review history persists. Deletion leaves a tombstone. |
| D2 | **Reward is taught, never hardcoded** | The teacher's comfort signal is a first-class input, recorded separately from the world outcome, and it *changes learning* (habit channel, §5). Nobody writes preferences `C` or precision by hand as a teaching shortcut. |
| D3 | **Passive observation + single model ownership** | The baby can perceive/learn without acting. The unified agent owns the generative model; engines/learners are created per run or per operation and never stored beside the model they borrow. |
| D4 | **Checkpoint = whole mind** | Pause/resume saves factors + evidence + belief + previous action + counters + both RNG streams + full emotion state *and* its config/params. No fabricated fields on the v2 path. |
| D5 | **One durable notebook** | Episodes (`LEP1` successor) are the single durable episodic store. Semantic/procedural views are deterministic rebuilds from episodes. Short-term/working layers stay off the critical path. |
| D6 | **One canonical config** | One `UnifiedConfig` with lesson-proven defaults (§3), recorded in every checkpoint. No constructor-dependent defaults inside the unified model. |

Out of scope for this design's implementation phases: body/vision hardware,
multi-agent worlds, language production, and training the 135M teacher
(teacher training gets its own spec after the tool schema is frozen in §8).

---

## 1. Architecture

```
                        ┌────────────────────────────────────────────┐
  (later) 135M teacher  │  Metacognition supervisor (this design, §8)│
  via tool schema  ───► │  - authorizes every external operation     │
                        │  - applies reward/punishment (§5)          │
                        │  - runs teacher-off probes (§5.3)          │
                        │  - halts on corruption / saturation        │
                        └───────────────┬────────────────────────────┘
                                        │ owns, per operation
                        ┌───────────────▼────────────────────────────┐
                        │  UnifiedAgent (root crate, new module)     │
                        │  owns: SparseGenerativeModel               │
                        │        LessonMemory (+ journal)            │
                        │        TextPerception (when text enabled)  │
                        │        LearningEvidence (authoritative)    │
                        │        UnifiedConfig, counters, RNGs       │
                        └──────┬───────────────┬─────────────────────┘
                       creates │               │ creates per run /
                               ▼               ▼ per observe-call
                  ┌────────────────┐  ┌──────────────────────────────┐
                  │ Engine (active)│  │ Learner bridge (passive, §4) │
                  │  + Emotion-    │  │  filter + likelihood only    │
                  │    Coupling    │  │  evidence exported/imported  │
                  └────────────────┘  └──────────────────────────────┘
```

Ownership rules (hard constraints, from the inventories):

- **R1.** `Engine<'m, M>` and `Learner<'a, M>` borrow `&mut M` for their whole
  lifetime. `UnifiedAgent` therefore **never stores** an `Engine` or `Learner`
  as a field. It creates them inside operations and drops them before returning.
- **R2.** Between operations, the authoritative copies live in `UnifiedAgent`:
  model factors (in the model), Dirichlet counts (in `LearningEvidence`,
  exported after every engine/learner use), emotion loop (in `EMST` v2 state
  held by the agent), episode state (in the snapshot store, §6).
- **R3.** `active_inference` is **not forked**. All new behaviour (passive mode,
  orchestration, metacognition) lives in the root crate's new unified module,
  composed from existing public API. The single exception is one additive
  preset function (Phase 1, §4.1).

---

## 2. Canonical config (D6)

`UnifiedConfig` (new, root crate) — the ONLY config the unified model reads.
Defaults are the lesson-proven values, written once:

| Field | Default | Source of truth today |
|---|---|---|
| `horizon` | 3 | `src/lib.rs::lesson_engine_config` |
| `beam` | 8 | same |
| `eta` | 0.5 | `EngineConfig::default` |
| `initial_precision` | 1.0 | same |
| `action_rule` | `Sample { seed: 0x5EED }` | lesson config (exploration is required for lessons) |
| `learning_rate` | 1.0 | `LearningConfig::default` |
| `prior` | `Flat { alpha0: 1.0 }` | lesson config (overrides `EngineConfig::default`'s `Centered`) |
| `commit` | `Immediate` | `LearningConfig::default` |
| `coupling` | `CouplingConfig::default()` (dt 1.0, gain 0.5, noise 0.2, scale 1.0, floor 1e-3, cap 10.0) | `emotion_coupling.rs` |
| `step_ns` | 1_000_000_000 | `LessonMemory` default |
| `trace_store` | off | `MemoryOpenOptions` default |
| `stage_cap` | unbounded (0) | `MemoryOpenOptions` default |

Rules: the unified layer **constructs `EngineConfig`/`LearningConfig`
explicitly from `UnifiedConfig`** — it never relies on the three divergent
crate defaults. The full config is written into every checkpoint (§6) and a
resume **refuses** a checkpoint whose recorded config differs from the
opening config unless the caller passes `allow_config_change = true`
(recorded as a journal operation, §7). Crate-level defaults in
`active_inference` are not changed by this design (verified tests depend on
them).

---

## 3. Memory design (D1, D5)

### 3.1 Stores after this design

| Store | File | Format | Owner | Required |
|---|---|---|---|---|
| Episodes + journal | `memory/episodes.lep` + `memory/journal.jrn` | `LEP2` / `JRN1` (below) | `LessonMemory` | episodes required; journal required once §3.3 lands |
| Manifest | `memory/MANIFEST.json` | v1 JSON + new fields (§3.4) | `LessonMemory` | required |
| Raw traces | `memory/traces.ltr` | `LTR1` (torn-tail repair shipped) | `TraceStore` | optional, explicit when absent |
| Symbols | `memory/symbols.sym` | `SYM1` | `TextPerception` via agent | required **when text channel enabled**; manifest entry mandatory then |
| Factors | `soul-model.aiwm` | `AIWM` v1 (unchanged) | model codec | required for checkpoint |
| Evidence | `soul-model.alpha` | `ALPH1` (unchanged) | `evidence.rs` | optional (absent = priors) |
| Emotion loop | `soul-model.emotion` | **`EMST` v2** (§6.2) | `EmotionSnapshot` | optional; v1 readable |
| Episode snapshot | `soul-model.snapshot` | **`ESNP` v1** (§6.2) | unified agent | required for exact resume |
| Lesson summary | `lesson-knowledge.json` | v2 JSON (unchanged, write-only report) | `SoulModel` export | optional |

The four-layer façade (`memory/**`) is **not** on the unified critical path:
`SoulModel` today uses only its sensory engine (volatile) and long-term
`Memory` type; short-term/working layers remain dormant library code. No new
façade store is adopted. (Decision recorded; revisiting requires a new spec.)

### 3.2 Episode record v2 (`EP02` inside `LEP2`)

`LEP1` payload framing is unchanged (length-prefixed records). Record payload
version bumps `EP01` → `EP02`; the reader accepts **both** (v1 defaults:
`actor=System`, `op=ObserveStep`, `epoch=0`, `caused_by=∅`, `recalled_key=∅`).
Writer always emits v2. Compaction rewrites to v2.

New fields appended after the v1 fields (exact names are the spec; binary
layout follows the existing hand-written codec style — big-endian, versioned,
checksumed, no external crates):

| Field | Type | Meaning |
|---|---|---|
| `actor` | `u8` enum | 0 System, 1 Baby, 2 Teacher, 3 Metacognition, 4 Replay, 5 External |
| `op` | `u8` enum | 1 ObserveStep, 2 PassiveObserve, 3 TaughtStep, 4 ReplayStep |
| `epoch` | `u64` | open-session counter (§3.4) |
| `caused_by` | `Option<Vec<u8>>` episode key | the record this one responds to (probe ← lesson, reinforcement ← episode) |
| `recalled_key` | `Option<Vec<u8>>` episode key | the episode recalled before acting (replaces report-only telemetry) |
| `flags` bit 2 | — | `FLAG_PASSIVE` (new): no action was selected |

Existing fields keep their meanings — in particular `world_outcome` and
`teacher_signal` stay **separate** (memory spec M-06). `teacher_signal`
**may diverge** from `success` starting in Phase 5; storage already supports
it, and no code may assume `teacher_signal == if success {1} else {-1}`
outside the current Lesson L generator.

### 3.3 Journal (`JRN1`) — reviews, tombstones, external ops

Append-only framed log, one record per entry, torn-tail repair mirroring
`LTR1`. Record kinds:

| Kind | Payload | Effect on open |
|---|---|---|
| `Review` | episode key, at_ns, actor | rebuilds retention index (`reviews`, `last_review_ns`) — **review state now survives restart** |
| `Tombstone` | episode key, at_ns, actor, reason (`User` / `Cap` / `TeacherRequest`) | episode excluded from all reads; listed by audit queries |
| `RecallExternal` | query kind (key/context/recent), resulting keys digest (count + first key), at_ns, actor | audit only |
| `OpMarker` | op name id, actor, at_ns, free-form ≤256 B summary | audit only (checkpoint, config change, reinforcement — §5) |

Rules: `LessonMemory::review/forget` append BEFORE applying in-memory.
`forget` via stage cap writes one tombstone per evicted episode with
reason `Cap`. Tombstones are dropped only by compaction past a checkpoint
generation (compaction records the generation in the manifest; journal
entries ≤ that generation may be truncated). Internal baby recalls during a
step are **not** journaled (the episode's `recalled_key` records them);
teacher/metacognition/tool recalls **are** journaled as `RecallExternal`.

### 3.4 Manifest additions

`MemoryManifest` gains: `epoch: u64` (incremented on every persistent open,
persisted on commit), `next_trial: u64` (monotonic trial counter — trial
numbering **continues across restarts**; fixes the restart-at-0 defect),
`step_ns` (shipped). Legacy manifests parse with `epoch=0`, `next_trial`
derived as `max existing trial + 1` at open.

### 3.5 Derived semantics (no second store)

`LessonSemantics` becomes a **pure fold** over episodes: `rebuild(&EpisodeStore)`
computes, per `(stage, context, action)`: attempts, successes
(`Episode.success`), and `P(success|context,action)`. Called on open and
after replay. The volatile `long_term_memory::Memory` container and its
`"v1;s;…"` string encoding are retired from the lesson path. Procedural
strength = existing `power_retention`-style practice law applied to the
folded counts. Deterministic: same episodes ⇒ same views, always.

---

## 4. Passive observation mode (D3)

### 4.1 Preset: `passive_text_model` (additive, Phase 1)

New preset in `active_inference/src/model/presets.rs` (additive only):

```rust
pub fn passive_text_model(n_symbols: usize, noise: Prob)
    -> ModelResult<SparseGenerativeModel>
```

- States = observations = `0..n_symbols` (symbol ids from `TextPerception`).
- **A**: near-identity with **uniform leakage** — `p(o=s|s) = 1−noise`,
  `p(o≠s|s) = noise/(n_symbols−1)`. No neighbour structure: symbol indices
  have no geometry, and this design invents none.
- **B**: one action (`N_U=1`), stationary identity kernel.
- **C**: uniform (no preference — nothing is good or bad yet).
- **D**: uniform. **E**: `HabitFactor::uniform(1, 1)`.

### 4.2 The observe bridge (root crate, no engine changes)

`UnifiedAgent::observe_passive(symbol) -> Percept` executes, per call:

1. Build `Learner` over `&mut self.world` with the canonical `LearningConfig`;
   `restore_evidence(&self.evidence)` (authoritative counts live in the agent).
2. Filter: first call `filter_initial_step`, later calls
   `filter_step(model, &belief, 0, symbol)` — belief lives in the agent
   between calls (not in any engine).
3. Predicted marginal = `predict_observation(model, predict_step(belief, 0))`
   computed **before** conditioning; `surprise = −ln p(symbol)`.
4. `learner.update_likelihood(&posterior, symbol)` (A only — B is not learned
   without actions; this limitation is accepted and stated).
5. `export_evidence()` back into the agent; drop the learner.
6. Append an `EP02` episode: stage **2** (passive text), `actor=Baby`,
   `op=PassiveObserve`, `action=0` + `FLAG_PASSIVE`, `world_outcome=symbol`,
   `teacher_signal=0`, affect fields neutral (`valence=0`,
   precisions `1.0`, `charge=0`), `context=previous symbol`.

The affect loop does **not** advance in passive mode (it needs candidate `G`
values; fabricating them would corrupt `γ̄`). This is asserted by test:
`snapshot` equality of the coupling before/after a passive stream.

Alphabet bound: `n_symbols` is fixed at agent construction from
`UnifiedConfig::text_alphabet_capacity` (default 64). A symbol id
`>= capacity` is a hard error (`TextCapacity`), never a resize. Growing the
alphabet = new agent from a checkpoint with a larger model rebuilt around
preserved evidence — a documented limitation, revisited only if a curriculum
needs >64 symbols in one stage.

---

## 5. Teaching protocol and reward channel (D2)

### 5.1 Signal separation (already stored, now enforced)

- `world_outcome` — what the environment produced (evidence for A/B learning).
- `teacher_signal ∈ {-1, 0, +1}` — comfort / neutral / discomfort from the
  teacher. Independent of `success` (which remains a reporting derivation
  from the world's preferred outcome).
- Lesson generators MAY correlate them (current Lesson L does); probes in
  §5.3 MUST diverge them to prove the channel works.

### 5.2 The reward path (metacognition applies it, teacher never writes drives)

Reinforcement is applied **by metacognition**, at trial boundaries, through
the existing (currently dormant) habit hook
`HabitFactor::reinforce_action_habit(action, delta)` — never by writing
preference factor `C`, never by writing `γ̄` directly (the one existing
exception, the internal recalled-valence prior, stays internal and is
journaled as `OpMarker/PrecisionPrior`).

Procedure per judged step (inside a run, at trial end):

1. Engine flushed; engine dropped (heartbeat snapshot per §6 if the run
   continues — affect/RNG/belief restore exactly).
2. Metacognition reads the episode: `teacher_signal` for the action taken.
3. Delta table (locked constants, in `UnifiedConfig`):
   `+1 → +0.25`, `0 → 0.0`, `−1 → −0.25` added to that action's habit logit,
   clamped to `[−4.0, +4.0]`.
4. Journal `OpMarker/Reinforcement { episode_key, action, delta }` with
   `actor=Metacognition`, `caused_by=episode key`.
5. Engine recreated from the canonical config; snapshot restored; run
   continues. Habits now bias candidate generation toward comforted actions.

Known limitation, accepted for Stage 1: habit logits are a **global action
prior**, not context-conditional. Context-specific value still comes from
A/B learning under the world's `C`. Learned-`C` is a later research phase,
explicitly not a silent shortcut here.

### 5.3 Probes (how we know teaching worked)

After any teaching block, the curriculum runs **teacher-off probes**:
`FLAG_PROBE` episodes with `teacher_signal=0`, `actor=Baby`, never reinforced.
Gate: probe action distribution must shift toward the taught-comfort action
vs the pre-teaching baseline, **including in divergence blocks** where
teacher signal contradicted world outcome during teaching. If the gate fails,
the design escalates (habit channel insufficient) — by new spec, never by
quietly writing `C`.

### 5.4 Lesson loop (normative order)

1. Teacher delivers lesson → steps run through the agent; every step is an
   episode with full envelope (§3.2).
2. Metacognition judges each step from its recorded signals (§5.2).
3. Emotion loop runs inside the engine as today (charge → `γ̄` → selection);
   its per-step values land in the episode.
4. Teacher tests (probe trigger) → baby attempts → outcome + teacher signal
   recorded → reinforcement applied at trial end → all of it in memory.
5. Stage advancement requires the probe gate (§5.3), not episode counts.

---

## 6. Checkpoint v2 — whole-mind pause/resume (D4)

### 6.1 Composition

Resume = `AIWM` (factors) + `ALPH1` (evidence) + `EMST` v2 (emotion loop +
its config/params + `eta`) + `ESNP` (episode snapshot) + manifest (clock,
`step_ns`, `epoch`, `next_trial`, store stats) + optional `LTR1`/`SYM1`.
All artifacts are loaded and validated **before** the agent is constructed;
any failure aborts the open with the store named. No field is fabricated on
the v2 path.

### 6.2 Formats

**`EMST` v2** — header as v1 (magic, version=2, flags, FNV-1a checksum),
payload = 38 big-endian `f64`, in order:
v1's 12 (`t, u[2], m[2], P[4], ℓ, γ̄, γ̂`), then `eta`,
then `CouplingConfig` 6 (`dt, valence_gain, measurement_noise,
precision_scale, precision_floor, precision_cap`),
then `ModelParams` 19 (`A[4], mu[2], L[4], m0[2], P0[4], u0[2], t0`).
Reader accepts v1 (12 payload): config/params/`eta` default from the
canonical config and the checkpoint is marked `exact=false` in the open
report. Writer always emits v2. Validation: all finite, precisions > 0,
covariance diagonal > 0 (as v1), plus config admissibility and
`ModelParams::validate`.

**`ESNP` v1** (`soul-model.snapshot`) — magic `ESNP`, version `u16=1`,
flags `u16`, FNV-1a checksum `u64`, then:

| Field | Type |
|---|---|
| belief dimension / nnz | `u32` / `u32` |
| belief support+mass pairs | nnz × (`u32`, `f64` BE) |
| prev_action present / value | `u8` / `u32` |
| log_evidence | `f64` BE |
| steps | `u64` |
| engine_rng | `u64` |
| env_rng (`SoulModel.rng`) | `u64` |
| eta | `f64` BE (mirrors EMST v2; cross-checked on restore) |

`continuous/γ̄/γ̂` are **not** duplicated here — they live in EMST v2.
Restore composes `EngineSnapshot { belief, prev_action, log_evidence, steps,
continuous, γ̄, γ̂, rng }` from the two stores and calls
`Engine::restore_snapshot` (dimension guard already fixed). Mismatch between
ESNP `eta` and EMST `eta` is corruption → hard error.

**`SoulCheckpoint` v2** (in-memory struct, `src/lib.rs` successor in the
unified module): `factors, evidence, emotion: Option<EmotionSnapshot>,
snapshot: Option<EpisodeSnapshot>, memory_dir`. Legacy v1 checkpoints
(no snapshot store) open with `exact=false` and fabricated episode state —
the old behaviour, now explicitly labelled instead of silent.

### 6.3 Restore order (normative)

parse AIWM → parse ALPH1 → parse EMST v2 → parse ESNP → open memory
(manifest verify-before-sync already shipped) → cross-validate
(eta equality, belief dimension vs model `n_states`, config equality per §2)
→ construct agent → install evidence (`restore_evidence`, which in
Immediate mode rewrites rows) → restore snapshot into the first engine
lazily at first step (engines are per-run, §1 R1/R2).

---

## 7. Metacognition operation envelope

Every operation the unified agent performs on behalf of an actor produces an
envelope (in memory; journaled when it mutates durable state per §3.3):

```rust
pub struct OpEnvelope {
    pub op_id: u64,            // monotonic per agent, starts at 1
    pub actor: Actor,          // §3.2 enum
    pub operation: &'static str, // stable snake_case name, §8
    pub at_ns: u64,
    pub cause: Option<u64>,    // parent op_id
    pub episode_key: Option<Vec<u8>>,
    pub detail: String,        // ≤256 B human summary, no raw matrices
}
```

Metacognition is a struct **inside the unified agent** (not a trait object,
not a callback): it owns the emission of envelopes, the §5.2 reinforcement
procedure, probe gating (§5.3), and halt conditions (corrupt store on open,
clamp saturation burst > threshold from the E4 counter, non-finite telemetry).
Teacher-facing calls (§8) are wrapped: metacognition stamps the envelope,
checks the permission table, executes, journals mutations.

---

## 8. Teacher tool surface — clean schema (frozen names, Phase 6 implements)

Principles: snake_case imperative names · bounded inputs · structured errors ·
no raw `SparseVec`/matrix payloads to the teacher (summaries and digests) ·
every call enveloped (§7) · permissions enforced by metacognition, not by
the teacher's prompt.

| Tool | Actor allowed | Effect |
|---|---|---|
| `perceive_text(bytes)` | Teacher, Baby(internal) | frames one scalar's UTF-8 bytes → `Signal` → symbol id; journals `RecallExternal`-class OpMarker only when called by Teacher |
| `observe_passive(symbol)` | Teacher(trigger), Baby | §4.2; returns `{symbol, surprise, predicted_next, correct}` |
| `run_lesson(steps)` | Teacher | one active-inference trial per §5.4 with teacher signals attached per step; returns episode keys + affect summary |
| `signal_teacher(comfort)` | Teacher | attaches `teacher_signal` to the pending step (divergence-capable, §5.1) |
| `request_probe(count)` | Teacher | teacher-off probe block (§5.3); returns gate verdict |
| `recall_context(stage, context, limit)` | Teacher, Metacognition | read-only; journaled (§3.3) |
| `recall_by_key(key)` | Teacher, Metacognition | read-only; journaled |
| `memory_health()` | any actor | counts, clock, store presence, clamp_events, config digest |
| `checkpoint()` / `resume()` | Metacognition, Teacher | §6 whole-mind save/restore |
| `reinforce(action, delta)` | **Metacognition only** | §5.2 procedure; teacher calling this is a permission error |
| `forget(key, reason)` | **Metacognition only** | journaled tombstone (§3.3) |
| `replay(stage, limit)` | **Metacognition only** | mutating; journaled with ordering |

Explicitly **not** exposed: `set_preference`, `set_precision`, raw episode
writing, raw belief/evidence export. (Digest forms — `evidence_digest()`
returning `{total_mass, rows, nnz}` — may be added under `memory_health`.)

The 135M teacher is fine-tuned against exactly this table in a later spec;
this design freezes the names/permissions so that training target is stable.

---

## 9. Implementation phases (execution order — one PR per phase)

Base for every phase: latest `main`. Each phase: code + tests + fmt/clippy
green in CI, PR opened, **not** self-merged. Phase N+1 starts from merged N.

### Phase 1 — Canonical config + ownership skeleton + passive preset
- Add `UnifiedConfig` (§2) and the `UnifiedAgent` struct owning model +
  `LessonMemory` + `LearningEvidence` + counters (§1), with engine-per-run
  construction mirroring `SoulModel::practice_with` (no behaviour change to
  existing `SoulModel` paths — agent is additive).
- Add `passive_text_model` preset (§4.1) + unit tests (dims, `N_U=1`, A rows
  sum to 1, uniform C/D/E).
- **Gate:** existing suites green; new unit tests green; `UnifiedConfig`
  default test pins every value in the §2 table.

### Phase 2 — Passive text lessons end-to-end
- Wire `TextPerception` into the agent (`perceive_text` framing: one scalar
  per signal, §4 alphabet capacity), `observe_passive` (§4.2), stage-2
  episodes with `FLAG_PASSIVE`.
- Symbols store gets its manifest entry when text is enabled (§3.1);
  `save` on commit.
- **Gate (the diary test):** stream `ball ball cup ball …` framed per scalar:
  assert surprise falls on repeats, spikes on first `cup`, predicted-next
  accuracy > chance; assert coupling snapshot identical before/after the
  stream (affect untouched); assert resume continues the stream identically.

### Phase 3 — Checkpoint v2 (whole mind)
- `EMST` v2 writer/reader (+v1 compat, `exact` flag), `ESNP` v1 codec,
  `SoulCheckpoint` v2 composition, restore order §6.3, config-equality rule (§2).
- Remove fabrication from the v2 path in the unified agent (legacy
  `SoulModel` path unchanged).
- **Gate:** run k steps → checkpoint → reopen → continue m steps ≡
  uninterrupted run: actions, beliefs (bitwise), precisions, `γ̄/γ̂`,
  counters, env outcomes under same seed — all equal. Corrupt any artifact →
  open fails naming that store. Legacy v1 checkpoint opens with `exact=false`.

### Phase 4 — Provenance: EP02 + journal + derived semantics
- `LEP2`/`EP02` codec (v1 readable), envelope fields (§3.2), `JRN1` journal
  (§3.3: reviews persist, tombstones, external-recall logging), manifest
  `epoch`/`next_trial` (§3.4), `LessonSemantics` as episode fold (§3.5).
- **Gate:** review a record, restart, retention unchanged; forget a record,
  restart — reads miss it, audit lists its tombstone with actor/reason;
  semantics after restart equal semantics rebuilt from episodes manually;
  trial numbers never repeat across restarts; v1 files still open.

### Phase 5 — Reward channel + divergence probes
- Teacher-signal independence in lesson generation (§5.1), metacognition
  reinforcement procedure (§5.2: trial-boundary, habit deltas, journaled),
  probe blocks + gate (§5.3).
- **Gate:** divergence curriculum — world outcome fixed, teacher signal
  flipped → probe action distribution flips toward comforted action;
  reinforcement events all journaled with actor/causation; `C` logits and
  `γ̄` provably unchanged by teacher calls (assert in test).

### Phase 6 — Metacognition envelope + tool schema freeze
- `OpEnvelope` emission on every agent operation (§7), permission table
  enforcement (§8), tool functions with the frozen names (§8), halt
  conditions wired (corruption, clamp burst, non-finite telemetry).
- **Gate:** teacher-actor call to `forget`/`reinforce` returns permission
  error and journals the attempt; every mutating test operation has a
  matching journal entry; schema snapshot test (tool names/permission table)
  pins §8 verbatim for the future 135M fine-tune.

---

## 10. Traceability (finding → decision)

| Inventory finding | Decision |
|---|---|
| No actor/provenance anywhere (Memory §8) | D1, §3.2, §3.3, §7 |
| Review state volatile; retention resets (Memory R2) | D1, §3.3 `Review` |
| Forget leaves no tombstone (Memory §6) | D1, §3.3 `Tombstone` |
| Trial/step restart; `step_ns` unpersisted (Memory §5) | §3.4 (step_ns already shipped) |
| Semantic/procedural volatile scratchpads (Memory §6) | D5, §3.5 |
| Manifest sync-before-verify (Memory R4) | shipped fix; §6.3 ordering |
| No passive/no-action path; no 1-action preset (AI §9.1.1) | D3, §4 |
| `Learner`/`Engine` `&mut` lifetime trap (AI §4.2) | D3, §1 R1–R2 |
| `EngineSnapshot` has no codec; RNG fabricated at resume (AI §9.1.3–4) | D4, §6.2 `ESNP` |
| EMST omits config/params/`eta` (Emotion §9.6) | D4, §6.2 `EMST` v2 |
| Reward hardcoded in `C`; `teacher_signal` inert (all three) | D2, §5 |
| Three divergent config defaults (AI §9.4) | D6, §2 |
| Two memory systems; façade mostly dormant (Memory §3) | D5, §3.1 |
| `query_belief`/`set_preference` leak & hardcode risks (AI §8, Memory §9) | §8 permission table |
| Continuous health unreachable (Emotion §7.1) | shipped getters; §7 halt conditions |

## 11. Remaining open questions (designer-owned, not blockers)

1. Habit channel is context-free (§5.2 limitation). Escape hatch if the
   Phase 5 gate fails: context-conditioned habits need a model change — new
   spec, never a silent `C` write.
2. Alphabet expansion beyond capacity (§4.2) — deferred until a curriculum
   actually needs it.
3. Journal volume: external recalls are journaled; if a future teacher
   recalls at high frequency, add digest-only sampling by amendment.
4. Legacy v1 checkpoint support (§6.2) retires after the first curriculum
   completes on v2 — removal is a separate PR with a migration note.
