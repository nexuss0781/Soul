# COOKBOOK — recipes an AGI host actually needs

Short, complete, signature-checked recipes. Each snippet carries its own imports,
so you can paste it into a `fn` that returns
`Result<(), Box<dyn std::error::Error>>`. When a snippet relies on the curated
glob, it says so explicitly:

```rust
use active_inference::prelude::*;   // agent + common types + line_world
```

Anything outside the prelude is imported per snippet.

---

## 1. Smallest working agent

```rust
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::model::line_world;

let mut model = line_world(6, 5, 0.1, 0)?;
let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;

let mut obs = 0usize;
for _ in 0..10 {
    let action = agent.act(obs)?;
    // host applies `action`, then produces the next observation
    obs = if action == 0 { obs.saturating_sub(1) } else { (obs + 1).min(5) };
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 2. Deterministic reproducibility

```rust
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::{ActionRule, DEFAULT_ACTION_SEED};

let cfg = AimeeConfig::default().action_rule(ActionRule::Sample { seed: 42 });
// identical seed + model + observation stream ⇒ identical trajectory
let _ = DEFAULT_ACTION_SEED;   // the crate default
```

For an assertion in your own tests: build two agents with the same seed and model,
feed the same observation vector, and compare `step.action` sequences element by
element. `tests/c9_engine.rs` does exactly this.

---

## 3. Exploration pressure (epistemic drive)

The agent explores because plans that resolve uncertainty have **lower** $G$.
You do not add noise; you lower the precision.

```rust
use active_inference::facade::AimeeConfig;

// Exploratory: low precision flattens q(π)
let explorer = AimeeConfig::default().initial_precision(0.1).eta(0.0);

// Committed: high precision sharpens q(π) onto argmin G
let exploiter = AimeeConfig::default().initial_precision(10.0).eta(0.0);
```

With `eta = 0.0` the precision is frozen at the configured value ($\bar\gamma$
never updates), which makes A/B comparisons clean.

To *measure* whether a plan is exploratory, read the decomposition:

```rust
// inside a step:
//   step.parts[i].epistemic  — expected information gain of candidate i
//   step.parts[i].ambiguity  — expected observation entropy under q(s)
// A plan with high epistemic and low ambiguity is "go look".
```

---

## 4. Goal-directed behaviour with a custom goal

```rust
use active_inference::model::{MutableGenerativeModel, PreferenceFactor, line_world};

let mut model = line_world(10, 9, 0.1, 0)?;

// Build the preference logits you want: +10 at the goal, −10 elsewhere.
let c = PreferenceFactor::goal_seeking(10, 3, 10.0, -10.0)?;
model.set_preference_logits(c.logits().to_vec())?;   // MutableGenerativeModel

let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;
```

The mutable factor setters (all `ModelResult`) are:
`set_likelihood_row`, `set_likelihood_rows_batch`, `set_transition_row`,
`set_transition_rows_batch`, `set_preference_logits`, `set_initial_prior`,
`set_habit_logits`, `set_action_habit_logits`.
`Aimee::model_mut()` gives you the same access through a live agent.

For a 2-D goal use `grid_2d_world(rows, cols, goal, start, noise)`, which returns
`(FactoredSpace, SparseGenerativeModel)` so you can encode/decode
`(row, col) ↔ State`.

---

## 5. Multi-modal observations (factored state)

```rust
use active_inference::model::{FactoredSpace, kronecker_sparse_mats};

let space = FactoredSpace::new(vec![2, 2])?;        // (modality, cause)
let idx   = space.encode(&[1, 0])?;
let parts = space.decode(idx)?;
assert_eq!(parts, vec![1, 0]);

// Compose per-factor kernels into one sparse kernel without densifying
let composed = kronecker_sparse_mats(&space, &space, &[&k0, &k1])?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

This is how `epistemic_foraging_world` builds its 4-state model from a `[2,2]`
space, and it stays $O(n)$: the Kronecker product is *never* materialised densely.

---

## 6. Pure inference, no actions

```rust
use active_inference::perceive::{filter_initial, filter};

let model = line_world(8, 7, 0.05, 0)?;
let mut belief = filter_initial(&model, model.initial_ref(), 0)?;
for obs in [1usize, 2, 3, 3] {
    belief = filter(&model, &belief, 1, obs)?;   // pretend we always acted "right"
}
println!("most likely state: {} ({:.3})", belief.argmax().0, belief.argmax().1);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 7. Score a plan without acting

```rust
use active_inference::efe::{evaluate_policy, EfeOptions, EfeParts};
use active_inference::model::Policy;

let plan = Policy::new(vec![1, 1, 0])?;
let report = evaluate_policy(&model, model.initial_ref(), &plan, &EfeOptions::exact())?;

println!("G = {:.4}", report.g);
println!("risk={:.4} ambiguity={:.4} epistemic={:.4} pragmatic={:.4}",
         report.parts.risk, report.parts.ambiguity,
         report.parts.epistemic, report.parts.pragmatic);
assert!(report.is_exact());
assert_eq!(report.g, report.parts.total);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 8. Rank many plans, with certificates

```rust
use active_inference::efe::{evaluate_policies, EfeOptions};

let plans = vec![Policy::new(vec![1, 1])?, Policy::new(vec![0, 1])?, Policy::new(vec![1, 0])?];
let batch = evaluate_policies(&model, model.initial_ref(), &plans, &EfeOptions::exact())?;

let (best_index, best_g) = batch.argmin().expect("non-empty");
println!("best plan #{best_index} with G={best_g:.4}");
assert!(batch.is_argmin_certified());        // no tie ambiguity, exact mode
for i in batch.ranking() { println!("#{i}: {:.4}", batch.g_values()[i]); }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`is_argmin_certified()` uses certified bounds, so under approximate evaluation it
tells you whether the winner is *provably* the winner.

---

## 9. Approximate planning with a known error budget

```rust
use active_inference::{EfeOptions, RolloutOptions};

// Prune roll-out support below 1e-4 mass; the discarded mass is certified.
let rollout_opts = RolloutOptions::exact().with_prune_threshold(1e-4)?;
let efe_opts = EfeOptions::exact().with_prune_threshold(1e-4)?;

let report = evaluate_policy(&model, model.initial_ref(), &plan, &efe_opts)?;
println!("G ∈ [{:.6}, {:.6}]", report.lower_bound(), report.upper_bound());
assert!(report.error_bound >= 0.0);
# Ok::<(), Box<dyn std::error::Error>>(())
```

You never lose track of the approximation: `PolicyEfe::error_bound` and
`PolicyRollout::certified_tv_bound` are always populated.

---

## 10. Drive the emotion layer explicitly

```rust
use active_inference::affect::Affect;
use active_inference::emotion_coupling::EmotionCoupling;

let mut coupling = EmotionCoupling::with_default_dynamics(Affect::new(1.0)?)?;
let g = vec![0.4, 0.9, 1.7];           // candidate objectives
let habit = vec![0.0, 0.0, 0.0];       // uniform habit logits

for _ in 0..20 {
    let out = coupling.step(0.5, &g, &habit)?;
    // out.valence, out.charge, out.expected_precision, out.inferred_precision
    // out.continuous_state, out.continuous_cov, out.innovation_z
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 11. Learn offline from logged events

```rust
use active_inference::learn::{Learner, LearningConfig, CommitMode};

let mut model = line_world(20, 19, 0.1, 0)?;
let cfg = LearningConfig { commit: CommitMode::Deferred, ..LearningConfig::default() };
let mut learner = Learner::with_config(&mut model, cfg)?;

for event in logged_events {
    // event.belief_before, event.action, event.observation, event.belief_after
    let (transition, likelihood) =
        learner.observe(&event.belief_before, event.action, event.observation, &event.belief_after)?;
    assert!(transition.log_ascent_delta >= 0.0);
    assert!(likelihood.log_ascent_delta >= 0.0);
}
let committed = learner.flush()?;
println!("committed {committed} counts; clean topology = {}", learner.stats().topology_clean());
# Ok::<(), Box<dyn std::error::Error>>(())
```

`logged_events` is your own struct; only the four fields matter.

---

## 12. Catch a model/data mismatch

```rust
use active_inference::facade::AimeeError;
use active_inference::model::ModelError;

match agent.step(observation) {
    Err(AimeeError::Perception(active_inference::PerceptionError::Model(
        ModelError::ZeroLikelihoodEvidence
    ))) => {
        // The observation is impossible under the current model.
        // Do NOT invent a posterior. Log, then either re-learn or re-seed.
    }
    Err(e) => return Err(e),
    Ok(step) => { /* … */ }
}
```

---

## 13. Freeze the model, keep planning

```rust
// Option A: rebuild the agent without a learner driven by the loop —
// simplest is to keep the loop but ignore the model's updated factors.
let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;
```

There is no `learn = false` flag because learning is Algorithm 1 step 8 — by
design, the loop learns. To plan without learning, use the components:
`perceive` → `generate_candidates` → `PolicySelector::select`. Or snapshot the
model first and restore it periodically:

```rust
use active_inference::facade::{checkpoint_model, restore_model};

let frozen = checkpoint_model(agent.model());     // snapshot before the run
// …run…
// periodically: let model = restore_model(&frozen)?;  (then rebuild the agent)
```

---

## 14. Hand over a belief to another agent

```rust
let belief = agent.belief().clone();
let mut other = Aimee::new(&mut other_model, AimeeConfig::default())?;
other.set_belief(belief)?;
```

Dimension must match (`n_states`); mismatch is
`AimeeError::Engine(ModelError::DimensionMismatch)`, not a panic.

---

## 15. Parallel evaluation of a large candidate set

```rust
use active_inference::efe::evaluate_policies_parallel;

let batch = evaluate_policies_parallel(&model, model.initial_ref(), &plans, &EfeOptions::exact(), 0)?;
// `0` = available parallelism. Result is bit-identical to the sequential call.
let sequential = evaluate_policies(&model, model.initial_ref(), &plans, &EfeOptions::exact())?;
assert_eq!(batch.g_values(), sequential.g_values());
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 16. Budget a cycle before running it

```rust
use active_inference::work::{footprint_of, theorem9_bound};

let fp = footprint_of(&model);
let worst_case_visits = theorem9_bound(&fp, 8, 3, 0, 0);   // K=8, H=3
println!("bound W = {worst_case_visits} visits");

// After a real cycle:
let step = agent.step(0)?;
assert!(step.work.total_entries() <= worst_case_visits);
assert!(step.work.within_theorem9_bound());
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 17. Log everything a debugging session needs

```rust
let step = agent.step(obs)?;
eprintln!(
    "t={} a={} | belief: argmax={:?} H={:.3} | G={:?} | q(π)={:?} | \
     γ̄={:.4} γ̂={:.4} v={:.4} AC={:.4} | NLL={:.4} | W={}/{}",
    step.step, step.action,
    step.belief.argmax(), step.belief.entropy(),
    step.g,
    step.posterior,
    step.expected_precision, step.inferred_precision, step.valence, step.charge,
    step.negative_log_evidence,
    step.work.total_entries(), step.work.theorem9_bound(),
);
```

Everything in that line is a field of `EngineStep`; no additional API calls needed.

---

## 18. Validate a checkpoint before trusting it

```rust
use active_inference::facade::{checkpoint_model, restore_model};

let bytes = checkpoint_model(agent.model());
let restored = restore_model(&bytes)?;                 // full revalidation inside
assert_eq!(restored.to_bytes(), bytes);                // determinism guard
assert_eq!(restored.footprint(), agent.model().footprint());
# Ok::<(), Box<dyn std::error::Error>>(())
```

A `CodecError` means the bytes are corrupt; do not attempt repair, fall back to the
previous generation.
