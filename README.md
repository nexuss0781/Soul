# Soul unified model — pre-linguistic reward / penalty lesson

This root crate connects the repository's **already shipped** systems; it does not replace or redesign them:

- `active_inference`: perception → planning → affect → action → model learning;
- `Emotion`: already cross-connected inside active inference's C6 loop, supplying the continuous-state affect estimate;
- `memory`: receives each symbolic sensory outcome and stores the action/consequence episode through its façade.

The demonstration is the repository's existing **Lesson L** (`active_inference/examples/prelinguistic_lessons.rs`), integrated with memory: the agent chooses between two sites, receives noisy good/bad outcome observations, and learns which site yields preferred outcomes from experience. No natural-language instruction about the good site is supplied. It is one reward/penalty lesson, not an added curriculum.

The penalty is a simulated, symbolic negative outcome in a toy environment—not pain, coercion, or real-world punishment. This model is not evidence of AGI, self-awareness, sentience, open-ended self-improvement, or a neural language model. Its exported weights are the active-inference generative factors, not neural-network parameters.

## Run

```sh
cargo run --release -- demo 40 8 artifacts
```

That runs 40 episodes × 8 decisions, reports the learned good-outcome likelihoods and early/late reward rates, and uses the existing Engine → Emotion integration for each decision. Memory stores each outcome episode.

Artifacts:

- `artifacts/soul-model.aiwm` — native checksummed AIWM checkpoint containing the learned A/B/C/D/E world-model factors.
- `artifacts/lesson-knowledge.json` — readable lesson sample count, learned good-outcome probabilities, and reward rates.

Resume the model using `SoulModel::from_checkpoint(&bytes)`. The checkpoint contains model factors; the volatile runtime memory begins empty on resume. For durable memory, use the memory façade's existing persistence configuration and formats.

## Verify

```sh
cargo test --workspace
```

The tests check that practice learns to distinguish the rich and lean sites from consequence observations, that learned factors survive checkpoint save/load, and that both deliverable artifacts are produced.
