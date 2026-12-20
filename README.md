# Soul unified model — one production runtime

The `soul-model` executable and frozen teacher-tool surface use `unified::UnifiedAgent` as the single production runtime. Lesson steps, keyed teacher feedback, Emotion, active inference, C1–C9 lesson/probe frames, the supervisor, MemoryLayers, and checkpoint/resume run through that owner. The embedding host may explicitly register caller-supplied C7 reliability metadata; absent configuration, C7 remains visibly unavailable and no reliability is inferred from polarity. A bounded pre-label signed predictor can latch modest operational readiness only; it never transfers authority. Passive text remains its own path and is not claimed to feed C1–C9.

`SoulModel` remains as a source-compatible Lesson L library API for existing callers and contract tests. Its legacy simulated feedback semantics are not used by the executable or teacher tools.

Staged C1–C9 previews clone validated state rather than replaying the journal. `UnifiedAgent` and `Interconnect` expose deterministic preview, commit, and restore work reports with declared per-proposal budgets. These reports include detector searches, refit scans, and copy work; linear detector/refit worst cases and one-time restore replay are reported honestly, not described as universally sublinear. Numerical outputs, errors, frozen tools, and safety behavior are unchanged.

The root crate connects the repository's **already shipped** systems; it does not replace or redesign them:

- `active_inference`: perception → planning → affect → action → model learning;
- `Emotion`: already cross-connected inside active inference's C6 loop, supplying the continuous-state affect estimate;
- `memory`: the four-layer memory architecture. The sensory layer receives each symbolic percept and returns a trace id; the episodic layer is the lesson's own typed, timestamped record.

The demonstration is the repository's existing **Lesson L** (`active_inference/examples/prelinguistic_lessons.rs`), integrated with memory: the agent chooses between two sites, receives noisy good/bad outcome observations, and learns which site yields preferred outcomes from experience. No natural-language instruction about the good site is supplied. It is one reward/penalty lesson, not an added curriculum.

The penalty is a simulated, symbolic negative outcome in a toy environment—not pain, coercion, or real-world punishment. This model is not evidence of AGI, self-awareness, sentience, open-ended self-improvement, or a neural language model. Its exported weights are the active-inference generative factors, not neural-network parameters.

## Run

```sh
cargo run --release -- demo 40 8 artifacts   # train, checkpoint, export
cargo run --release -- resume artifacts      # reopen and verify the stores
cargo run --release -- recall artifacts      # newest remembered steps
```

`demo` runs 40 trials × 8 decisions through `UnifiedAgent::run_lesson_with`, sends each simulated episode-keyed teacher judgement through the Emotion-first path, and writes a checkpoint (AIWM, evidence, EMST, ESNP, config, notebook, symbols, MemoryLayers, and a whole-directory commit manifest). `resume` validates the committed inventory before continuing. The CLI exercises the same unified host used by the frozen teacher tools; its teacher is a deterministic toy callback, not an external LLM.

## Lesson memory contract

Each decision writes an episode (`EP01`, ≤ 1024 B) carrying:

| Field | Meaning |
| --- | --- |
| `stage`, `trial`, `step`, `at_ns` | where and when, on a monotone lesson clock |
| `context`, `observation`, `world_outcome` | non-linguistic scene, percept, and consequence |
| `action`, `teacher_signal` (`i16` −1/0/+1), `teacher_trace_id` | what was done and what the teacher's comfort/discomfort said |
| `valence`, `expected_precision`, `inferred_precision`, `charge` | the affect values the decision was made under |
| `trace_ids` | sensory traces the step produced (outcome and teacher channels) |
| `success` | whether the outcome was the preferred one |

The key is deterministic and queryable:
`stage/{ss}/ctx/{hex|-}/t/{at_ns:020}/trial/{tttttttt}/step/{ssssss}`.

Recall paths: exact key, per-context scan (`recall_context`), and bounded
newest-first stage scan (`recall_recent`). Retention is the shipped long-term
engine's power law, `R = (1 + days)^(-0.5 · 0.7^reviews)`, so it decays with time
and a review slows the decay.

### Unified checkpoint format and resume

The executable uses the whole-mind `UnifiedAgent` checkpoint. Its files include:

| File | Format | Role |
| --- | --- | --- |
| `soul-model.aiwm` | `AIWM` | generative factors |
| `soul-model.alpha` | `ALPH1` | training-resumable learner evidence |
| `soul-model.emotion` | `EMST` | continuous and discrete affect state |
| `soul-model.snapshot` | `ESNP` | episode belief and continuation state |
| `soul-model.config` | versioned text | exact unified configuration identity |
| `memory/episodes.lep`, `journal.jrn`, `MANIFEST.json` | `LEP1`, `JRN1`, manifest | lesson records, audit trail, and cursors |
| `memory/traces.ltr` | `LTR1` | optional trace store |
| `layers/memory.smem`, `.stmem`, `.wmem`, `.ltm` | native MemoryLayers stores | sensory, short-term, working, and long-term state |
| `symbols.sym` | `SYM1` | symbol table when text perception has been used |

Core artifacts are validated before restore. The `UNIFIED-CHECKPOINT.v1` commit manifest inventories every file beneath the checkpoint root; missing manifests yield a non-exact legacy restore, and a changed/mixed inventory is rejected rather than reported exact. This marker detects inconsistent output but does not retain a previous generation or provide multi-store rollback. The CLI resume command validates the inventory, continues the lesson, and writes a new committed checkpoint.

```rust
use soul_model::memory::Actor;
use soul_model::unified::{UnifiedAgent, UnifiedConfig};

let mut agent = UnifiedAgent::resume("artifacts".as_ref(), UnifiedConfig::default(), false)?;
let continuation = agent.run_lesson(0, 1, 8)?;
agent.checkpoint("artifacts".as_ref(), Actor::Metacognition)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

#### Readiness and integration boundaries

- Handover readiness is reported by a signed pre-label predictor: it collects up to 64 unique labeled samples and latches only at 58/64 correct with at least 16 labels of each class. C6 confidence is not treated as a binary accuracy prediction; the latch is informational and never authorizes an automatic takeover.
- The frozen teacher payload provides polarity but no calibrated teacher error rate, calibration sample size, or C1 arrival epoch. An embedding host can register bounded, explicitly caller-supplied C7 reliability metadata with provenance and opt into declared default-τ behavior. Without that registration, judgments retain the ordinary Emotion/habit behavior and C7 is visibly unavailable; unconfigured labels are never admitted retroactively. The host values are not independently verified.
- Configured non-neutral labels are associated with their original episode/event and a monotone C7 arrival sequence; a detached C7 operation updates label statistics without creating an unrelated active-inference action. Neutral labels do not enter C7 or signed readiness.
- A transparent per-stage/action Laplace predictor captures its score before the label. Up to 4096 unlabelled readiness predictions are retained; the oldest is evicted at capacity and a later label is excluded from readiness rather than misattributed. The separate keyed C7 context remains in the journal, so this limit does not drop a configured C7 arrival. Its balanced 58-of-64 latch is readiness telemetry only, not scientific calibration, generalization evidence, authority transfer, or an AGI claim.
- Typed placement is available only through the embedding-host `TeacherPlacementRequest` API, not through the 13 frozen JSON tools. Skill entries store practice strength, not procedure descriptions; short-term and working memory can evict entries.
- No external teacher LLM is attached. `SoulModel` remains a compatibility API with distinct historical behavior; the demo's callback is a toy simulation.

A pre-unification `SoulModel` artifact directory may still be read through the
legacy checkpoint reader, but is marked non-exact when required unified stores
or the versioned whole-directory manifest are absent. See [the interconnection
spec](SPECS/INTERCONNECTION.md) for the full implemented/deferred matrix.

### Source-compatible Lesson L API

The older `SoulModel` and `PracticeOptions` library surface remains supported for
existing integrations and its contract tests. Its memory-on/off ablations,
replay, stage cap, and recall-modulation options describe that compatibility
surface; production CLI commands and teacher tools use `UnifiedAgent` and its
single checkpoint/feedback path.

## Verify

The repository's GitHub Actions workflows are the validation authority for the current change. Check formatting, strict Clippy, tests, optimized tests, the CLI demo/resume continuation, and supporting subsystem suites on the current commit. Do not inherit green status from an earlier PR as proof for a later change. Under the standing repository constraint, no local Rust builds or tests are run; record the actual workflow ids and conclusions in `AUDIT.md` before claiming validation.

## Standalone sample identity discovery

[`Perception/Text`](Perception/Text/README.md) is a dependency-free workspace crate
for discovering stable symbol ids from opaque, already-framed byte samples. It
includes its own `SYM1` store and acceptance tests (`cargo test -p text-perception`).
It is not yet wired into `SoulModel` or its memory manifest.
