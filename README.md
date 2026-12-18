# Soul unified model — one production runtime

The `soul-model` executable and frozen teacher-tool surface use `unified::UnifiedAgent` as the single production runtime. Lesson steps, teacher feedback, Emotion, active inference, C1–C9, the supervisor, MemoryLayers, and whole-mind checkpoint/resume all run through that owner.

`SoulModel` remains as a source-compatible Lesson L library API for existing callers and contract tests. Its legacy simulated feedback semantics are not used by the executable or teacher tools.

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

`demo` runs 40 trials × 8 decisions through `UnifiedAgent::run_lesson_with`, sends each simulated teacher judgement through the canonical Emotion-first path, and writes a whole-mind checkpoint (AIWM, evidence, EMST, ESNP, config, notebook, symbols, and MemoryLayers). `resume` reopens that checkpoint through `UnifiedAgent::resume`, verifies the memory manifest, continues training, and reports evidence and episode growth. The CLI therefore exercises the same host and checkpoint implementation used by the frozen teacher tools.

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

Each artifact is validated before restore; corruption fails closed with the
failing store named. The CLI resume command restores the complete agent, verifies
the manifest, runs another judged lesson, and checkpoints the continued state.

```rust
use soul_model::memory::Actor;
use soul_model::unified::{UnifiedAgent, UnifiedConfig};

let mut agent = UnifiedAgent::resume("artifacts".as_ref(), UnifiedConfig::default(), false)?;
let continuation = agent.run_lesson(0, 1, 8)?;
agent.checkpoint("artifacts".as_ref(), Actor::Metacognition)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

A pre-unification `SoulModel` artifact directory can still be read through the
legacy checkpoint reader and is marked non-exact when it lacks the unified
snapshot/config stores; the next CLI checkpoint writes the complete format.

### Source-compatible Lesson L API

The older `SoulModel` and `PracticeOptions` library surface remains supported for
existing integrations and its contract tests. Its memory-on/off ablations,
replay, stage cap, and recall-modulation options describe that compatibility
surface; production CLI commands and teacher tools use `UnifiedAgent` and its
single checkpoint/feedback path.

## Verify

```sh
cargo test --package soul-model
```

86 `soul-model` tests: 69 unit tests across the memory stores, the episode codec,
recovery, retention, caps, checkpoints, the affect-loop snapshot and manifest
agreement, 16 contract integration tests in `tests/memory_contract.rs`, and 1
doctest. The supporting crates are green too: `active-inference` (91 unit + 120
integration tests), `emotion-engine` (both the root crate and the copy
`active_inference` builds), and the `memory` workspace (66 tests). The tests check that practice
learns to distinguish the rich and lean sites from consequence observations, that
factors *and* evidence survive a checkpoint, that every store reopens through its
own format with a manifest that still agrees, that the optional trace store is
valid or explicitly absent, that corrupted stores fail closed, and that memory on
vs off changes the report.

## Standalone sample identity discovery

[`Perception/Text`](Perception/Text/README.md) is a dependency-free workspace crate
for discovering stable symbol ids from opaque, already-framed byte samples. It
includes its own `SYM1` store and acceptance tests (`cargo test -p text-perception`).
It is not yet wired into `SoulModel` or its memory manifest.
