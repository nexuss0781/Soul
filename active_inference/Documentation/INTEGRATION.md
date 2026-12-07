# INTEGRATION — wiring AIMEE into a host

This is the practical guide: how an AGI runtime hosts an AIMEE agent, in the
order you will actually do it.

---

## 0. Dependency

```toml
[dependencies]
active-inference = { path = "../active-inference" }   # or git / registry
```

There are **no transitive dependencies** to audit. `Cargo.toml` pulls in one
workspace path crate (`emotion-engine`) and nothing from crates.io.

`edition = "2024"`, `rust-version` per `Cargo.toml`. Lints:
`unsafe_code = "forbid"`, `missing_docs = "deny"` — the crate cannot regress into
undocumented public API or `unsafe` without failing its own build.

---

## 1. Choose your world model

### Use a shipped preset (fastest path)

| Preset | Shape | Use for |
|--------|-------|---------|
| `line_world(n, goal, noise, start)` | 2 actions, clamped 1-D | goal-seeking smoke test, tutorials |
| `epistemic_foraging_world(accuracy)` | 4 states, `[2,2]` factored | exploration / ambiguity resolution |
| `grid_2d_world(rows, cols, goal, start, noise)` | Von Neumann grid | navigation |
| `ergodic_chain_world(n, drift, accuracy)` | ring | stationary-dynamics tests |

### Build your own

```rust
use active_inference::model::{
    HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor,
    SparseGenerativeModel, TransitionFactor,
};

let a = LikelihoodFactor::from_rows(n_states, n_obs, max_deg_a, a_rows)?;
let b = TransitionFactor::from_action_rows(n_states, n_actions, b_rows_per_action)?;
let c = PreferenceFactor::goal_seeking(n_obs, goal_obs, 10.0, -10.0)?;
let d = InitialStateFactor::point_mass(n_states, start)?;
let e = HabitFactor::uniform(n_policies, n_actions)?;
let mut model = SparseGenerativeModel::new(a, b, c, d, e)?;
```

Alternatively `GenerativeModelBuilder` threads the same construction with
validation at each step. All rows must be finite, non-negative, and sum to 1
within the model tolerance; a malformed row is a `ModelError`, not a silent
renormalisation.

**Mapping your domain onto it:**

| Your concept | AIMEE slot | Note |
|--------------|-----------|------|
| hidden world state | `State` (`0..n_states`) | must be discrete and enumerable |
| what the agent senses | `Observation` | discrete; use `FactoredSpace` for multi-modal |
| what it can do | `Action` | discrete; one `B_u` per action |
| what it wants | `PreferenceFactor` logits $C$ | $p^*(o) \propto \exp(C)$; higher $C$ = preferred |
| what it expects initially | `InitialStateFactor` $D$ | sparse; a point mass is legal |
| its habits / priors over plans | `HabitFactor` $E$ | per-policy and per-action logits |
| its dynamics knowledge | `TransitionFactor` $B_u$ | sparse; bounded row degree |

If your state is continuous or your action space is high-dimensional and smooth,
AIMEE is the wrong layer: discretise upstream, or use it as a symbolic planner
above a continuous controller (see [AGI_GUIDE.md](AGI_GUIDE.md#2-boundaries)).

---

## 2. Configure the loop

```rust
use active_inference::facade::AimeeConfig;
use active_inference::{ActionRule, EfeOptions};

let config = AimeeConfig::default()
    .horizon(3)                       // lookahead depth H
    .beam(8)                          // candidate cap K
    .eta(0.5)                         // how fast valence adapts
    .initial_precision(1.0)           // commitment level at t = 0
    .action_rule(ActionRule::Argmax)  // deterministic for tests/reproducibility
    .efe(EfeOptions::exact());
```

Sizing guidance:

| Knob | Low | Default | High | Cost |
|------|-----|---------|------|------|
| `horizon` H | 1 (reactive) | 3 | 8–16 | linear in H |
| `beam` K | 2 (greedy) | 8 | 64+ | linear in K |
| `eta` η | 0 (frozen affect) | 0.5 | 1.0 | free |
| `initial_precision` γ₀ | 0.1 (exploratory) | 1.0 | 10 (committed) | free |

Work scales as $O(K H N_S d)$: doubling both H and K quadruples per-cycle work.
`EngineStep.work.within_theorem9_bound()` is your runtime check that the budget
held.

For reproducible runs use `ActionRule::Sample { seed }`; equal seeds, models,
and observation streams give identical trajectories. `Argmax` is fully
deterministic.

---

## 3. The host loop

```rust
use active_inference::facade::{Aimee, AimeeConfig, AimeeError};
use active_inference::model::{GenerativeModel, line_world};

fn run() -> Result<(), AimeeError> {
    let mut model = line_world(6, 5, 0.1, 0)?;
    let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;

    let mut observation = 0usize;               // host-provided: what the agent senses now
    for _ in 0..100 {
        let step = agent.step(observation)?;    // full telemetry

        // Host acts on `step.action`...
        let next_state = transition_in_host(step.action);

        // ...and supplies the next observation.
        observation = observe_in_host(next_state);
    }
    Ok(())
}

fn transition_in_host(_action: usize) -> usize { 0 }
fn observe_in_host(state: usize) -> usize { state }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Three contracts to respect:

1. **One observation per `step`, in order.** No batching, no reordering. The
   filter is causal.
2. **Actions are indices.** `step.action < model.n_actions()` always holds; the
   host maps indices to effects.
3. **The engine does not mutate the environment.** The host owns transitions and
   observations; AIMEE only decides.

### Non-`Aimee` loops

If the host wants to drive phases itself (custom ordering, external planner,
distributed evaluation), use the components directly:

```rust
use active_inference::affect::Affect;
use active_inference::candidates::{generate_candidates, BeamConfig};
use active_inference::emotion_coupling::EmotionCoupling;
use active_inference::perceive::{filter_initial_step, filter_step};
use active_inference::select::PolicySelector;

let mut belief = model.initial();
let mut coupling = EmotionCoupling::with_default_dynamics(Affect::new(1.0)?)?;
let mut prev: Option<usize> = None;
let mut evidence = 0.0;

for obs in observations {
    let filtered = match prev {
        None => filter_initial_step(&model, &belief, obs)?,
        Some(u) => filter_step(&model, &belief, u, obs)?,
    };
    evidence += filtered.log_evidence;
    belief = filtered.posterior;

    let set = generate_candidates(&model, &belief, BeamConfig::new(3, 8)?)?;
    let g = set.g_values();
    let emotion = coupling.step(0.5, &g, &set.habit_logits)?;
    let selector = PolicySelector::new(&model, set.policies.clone())?;
    let posterior = selector.posterior(emotion.expected_precision, &g, &set.habit_logits)?;
    let action = selector.argmax_action(&posterior)?.0;

    prev = Some(action);
    // …environment step, then next observation
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

This is exactly what `Engine` does internally; the difference is only that you
own the ordering and the state.

---

## 4. Reading the decision

`EngineStep` is designed for a host that logs and inspects:

```rust
let step = agent.step(observation)?;

// Act
let action = step.action;

// Why? Decompose the objective of each candidate.
for ((pi, g), parts) in step.policies.iter().zip(&step.g).zip(&step.parts) {
    println!("{pi:?}  G={g:.4}  risk={:.4} amb={:.4} epi={:.4}",
             parts.risk, parts.ambiguity, parts.epistemic);
}

// How committed? (posterior entropy → exploration pressure)
println!("valence={:.4} charge={:.4} γ̄={:.4} γ̂={:.4}",
         step.valence, step.charge, step.expected_precision, step.inferred_precision);

// How much work? (Theorem 9)
assert!(step.work.within_theorem9_bound());
```

Interpretation cheatsheet:

| Observation | Reading |
|-------------|---------|
| high `valence` ($\ln\bar\gamma$) | committed, exploitative posture |
| low `valence` | exploratory, cautious posture |
| `charge < 0` | inferred precision exceeded expected → confidence rose (Theorem 6) |
| `charge > 0` | world less predictable than expected → confidence fell |
| high `parts.epistemic` | this plan is chosen to *learn* |
| high `parts.ambiguity` | this plan leads somewhere inherently uncertain |
| `negative_log_evidence` rising | model is being surprised; consider re-learning |
| `belief.entropy()` high | perception is not yet decisive |

---

## 5. Learning in a live system

By default the loop learns every cycle (`LearningConfig` centred on the current
model). Three modes matter operationally:

| Goal | Setting |
|------|---------|
| learn online, commit immediately | `CommitMode::Immediate` (default) |
| accumulate evidence, commit in batches | `CommitMode::Deferred` + `agent.flush()` |
| freeze the model (inference only) | `eta`/learning untouched, but skip `learn_*` calls; or use the components directly |
| learn from a curated dataset, offline | `Aimee::with_belief` (or `Learner::with_config`) + `learn_likelihood`/`learn_transition` per event |

Recommended operational pattern: run `flush()` at episode boundaries so a crash
loses at most one episode of counts, and checkpoint the model after each flush
(§6).

`LearningStats::topology_clean()` is the health signal: it is false when the
bounded-degree support could not represent some observed mass
(`off_support_mass > 0`). A host seeing this should widen the row degree budget
at rebuild time rather than expect the learner to invent support.

---

## 6. Persistence

```rust
use active_inference::facade::{checkpoint_model, restore_model};

// Save (deterministic bytes, AIWM v1, CRC32-trailed)
let bytes = checkpoint_model(agent.model());

// Load (fully re-validated: dims, simplex, degree, CRC)
let model = restore_model(&bytes)?;
```

What is saved: the five factors $A,B,C,D,E$ and their structure.
What is **not** saved: learner concentrations, affective state, episode counters,
RNG position, current belief. Rebuild those from `AimeeConfig` and re-run, or
serialize them yourself. Full detail and the wire format:
[CHECKPOINTING.md](CHECKPOINTING.md).

---

## 7. Multi-agent and concurrency

- `SparseGenerativeModel` is `Send + Sync`; `GenerativeModel` is implemented for
  `&T`, so shared read-only models across threads need no locking.
- Parallel batch APIs are **bit-identical** to sequential ones:
  `rollout_batch_parallel(model, q0, Π, opts, threads)`,
  `evaluate_policies_parallel(model, q0, Π, opts, threads)`.
  `threads = 0` means "available parallelism".
- `Aimee`/`Engine` takes `&mut M` and holds it exclusively for its lifetime. One
  agent per model instance. To run $n$ agents over one shared world, give each
  agent its own `SparseGenerativeModel` (they are cheap: $O(n)$, and `Clone`).
- Migration between agents: `agent.model().to_bytes()` → `restore_model` in the
  other agent (factors only), or `agent.set_belief(q)` to hand over the belief.

---

## 8. Failure handling

```rust
match agent.step(obs) {
    Ok(step) => step,
    Err(AimeeError::Perception(e)) => {
        // The observation was impossible or out of range.
        // Filtering rejected it; belief, evidence, counter are unchanged.
        // Host policy: drop the frame, substitute a prior-based belief, or reset.
        return Err(AimeeError::Perception(e));
    }
    Err(AimeeError::Engine(e)) => {
        // Orchestration failure (quota infeasibility, learner setup, …).
        // Construction-time errors are recoverable by rebuilding config.
        return Err(AimeeError::Engine(e));
    }
    Err(e) => return Err(e),
}
```

Full phase-by-phase recovery rules, including what is committed when:
[ERRORS.md](ERRORS.md).

---

## 9. Deployment checklist

- [ ] Model validated at startup (`SparseGenerativeModel::new` or a preset) and
      checkpointed once as a known-good baseline.
- [ ] `AimeeConfig` validated; invalid configs fail at boot, not at step 10⁶.
- [ ] Action mapping table (index → effect) lives **outside** AIMEE and is
      versioned with the model checkpoint.
- [ ] Observation encoding is stable and discrete; unknown observations mapped to
      a designated "unknown" index, not dropped silently.
- [ ] `step.work.within_theorem9_bound()` asserted in debug/staging builds.
- [ ] `flush()` + checkpoint at episode boundaries.
- [ ] `LearningStats::topology_clean()` monitored; alert on `false`.
- [ ] Error policy defined per `AimeeError` variant (§8).
- [ ] Reproducibility test: same seed + same stream ⇒ identical trajectory
      (see `tests/c9_engine.rs`).
- [ ] Latency budget derived from `theorem9_bound` and your measured per-visit
      WCET ([PERFORMANCE.md](PERFORMANCE.md#5-latency-corollary)).
