# Soul unified model — pre-linguistic reward / penalty lesson with lesson memory

This root crate connects the repository's **already shipped** systems; it does not replace or redesign them:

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

`demo` runs 40 episodes × 8 decisions, reports the learned good-outcome likelihoods and early/late reward rates, uses the existing Engine → Emotion integration for every decision, and **writes one typed memory episode per decision step**. `resume` reopens the artifacts and checks that `MANIFEST.json` still agrees with the stores.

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

### One format per store

| File | Magic | Role |
| --- | --- | --- |
| `artifacts/memory/episodes.lep` | `LEP1` | required episodic append log, checksummed, fsync on commit |
| `artifacts/memory/traces.ltr` | `LTR1` | **optional** raw-trace ring (off by default; declared `present: false` when off) |
| `artifacts/memory/MANIFEST.json` | — | store index, clock cursor, generation, record/byte/checksum per store |
| `artifacts/memory/checkpoints/episodes.stage{N}.{seq}.lep` | `LEP1` | compacted stage-boundary checkpoint |
| `artifacts/soul-model.aiwm` | `AIWM` v1 | learned generative factors `A/B/C/D/E` |
| `artifacts/soul-model.alpha` | `ALPH1` | Dirichlet evidence mass `α_a`, `α_b[u]` (training-resumable half of the checkpoint) |
| `artifacts/soul-model.emotion` | `EMST` | the continuous emotion loop: `(t, u, m, P, ℓ)` plus both discrete precisions `γ̄`, `γ̂` |
| `artifacts/lesson-knowledge.json` | — | readable lesson summary |

Every store is independent: bad magic, an unknown major version, or a checksum
mismatch fails closed rather than silently truncating. Only an incomplete *final*
record is repaired, and the repair is reported. Lesson data never depends on the
façade's `.smem` / `.stm` / `.wmem` / `.ltm` files.

### Resume

```rust
use soul_model::{SoulModel, SoulCheckpoint};

let checkpoint = SoulCheckpoint {
    factors: std::fs::read("artifacts/soul-model.aiwm")?.into(),
    evidence: Some(std::fs::read("artifacts/soul-model.alpha")?),
    memory_dir: Some("artifacts".into()),
};
let mut model = SoulModel::from_soul_checkpoint(&checkpoint)?;
```

`AIWM` restores the model probabilities; `ALPH1` restores the concentrations, so
training continues instead of restarting from flat priors; `EMST` restores the
continuous affective loop; `memory/` restores the episode log and the lesson
clock. `cargo run --release -- resume artifacts` proves it end to end: it reports
the restored evidence and affect state, then trains one more trial and prints the
mass and episode count *growing* from the checkpoint (for example
`evidence 308.0 -> 323.0, episodes 160 -> 168`).

The continuous engine gained `Engine::with_state` specifically for this: it
re-validates the restored covariance against the declared tolerance, so a
corrupted `EMST` is a reported failure rather than a fabricated posterior.

### Memory on vs off

`PracticeOptions::memory_off()` runs the identical environment and learning with
every memory operation suppressed (no tick, no sense, no recall, no write). The
reports differ in `memory_episodes`, `recalled_events`, `memory_clock_ns`, and
per-event `trace_id` / `recalled_*` fields, while the learned policy is unchanged:
memory changes what is *carried*, not what is *learned from* the immediate
consequence. `PracticeOptions::default()` is memory on.

P1 additions behind `PracticeOptions`: `with_replay(n)` (re-learn the newest `n`
episodes at trial boundaries), `with_stage_cap(n)` (bounded growth), and
`with_recall_modulation(gain)` (the recalled valence scales the expected precision,
`γ̄ ← γ̄ · exp(κ·v)`). Semantic contingencies and procedural strengths are derived
from the episodes into the shipped long-term engine's semantic/procedural
branches, so disabling them changes speed of access, never the record.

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
