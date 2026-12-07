# FACADE — the single integration interface

`active_inference::facade` gathers the whole crate behind one surface with a
clear API space. It **adds no mathematics**: every method delegates to a frozen
component API. It exists so an AGI host can depend on one module and one error
type.

```rust
use active_inference::prelude::*;        // or: use active_inference::facade::*;
```

---

## 1. Shape of the API space

```text
facade
├── Aimee<'m, M>        the closed loop (Algorithm 1)          ← stateful
├── AimeeConfig         builder over EngineConfig              ← configuration
├── AimeeError          all 12 component errors, one enum      ← error algebra
├── AimeeResult<T>      Result<T, AimeeError>                  ← result alias
└── stateless wrappers  one call, one computation per component ← pure functions

  perceive · perceive_initial · predict · predict_full · predict_observation
  evaluate · evaluate_policy · evaluate_policies
  select · candidates · generate_candidates
  affective_charge · charge_bound
  checkpoint_model · restore_model · checkpoint_model_to · restore_model_from
```

Four rules make the space predictable:

1. **State lives in `Aimee`.** Free functions are pure: same inputs, same outputs.
2. **One error type.** `AimeeResult<T>` everywhere in the facade; every inner
   error is recoverable via the matching variant.
3. **Signature parity.** Each wrapper takes exactly its component's parameters,
   so migrating from `facade::perceive` to `perceive::filter` is a rename.
4. **No hidden defaults.** Options objects (`EfeOptions`, `RolloutOptions`,
   `BeamConfig`) are passed explicitly; constructors named `exact()` or `new(..)`
   are the canonical ones.

### Naming: facade vs crate root

Ten wrapper names also exist as component functions (`perceive`, `predict`,
`select`, `evaluate`, `evaluate_policy`, `evaluate_policies`, `candidates`,
`generate_candidates`, `predict_observation`, `charge_bound`). To keep one
unambiguous name per concept, the crate root re-exports the **component**
functions, the agent types, and the non-colliding wrappers:

| Path | Item |
|------|------|
| `active_inference::select` | C5 free function (component error) |
| `active_inference::facade::select` | same computation, `AimeeResult` |
| `active_inference::Aimee` | the agent (re-exported at root) |
| `active_inference::perceive_initial` | facade-only wrapper (root-safe) |
| `active_inference::facade::*` | the whole facade surface |

So `use active_inference::prelude::*` (agent + types + `line_world`) and
`use active_inference::facade::{select, evaluate, …}` (unified-error wrappers) never
collide, and glob imports stay unambiguous.

---

## 2. `Aimee` — the closed loop

### Construct

```rust
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::model::{line_world, GenerativeModel, SparseVec};
use active_inference::ActionRule;

let mut model = line_world(6, 5, 0.1, 0)?;

// From the model's prior D:
let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;

// Or from an explicit belief:
let mut model = line_world(6, 5, 0.1, 0)?;
let prior = SparseVec::point_mass(6, 2)?;
let mut agent = Aimee::with_belief(&mut model, prior, AimeeConfig::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`Aimee` **borrows the model mutably** for its whole lifetime (`<'m, M>`). That is
the C7 learning contract: the engine refreshes $A$ and $B_u$ in place, and the
host reads the learned model through the same borrow.

### Step

```rust
let decision = agent.step(observation)?;      // full telemetry
let action   = agent.act(observation)?;       // action only
```

`step` returns `EngineStep`, whose fields are the complete record of the cycle:

| Field | Meaning |
|-------|---------|
| `step` | zero-based decision index in this episode |
| `action` | action chosen for the environment's next transition |
| `belief` | filtered $q_t$ **before** learning |
| `policies`, `g`, `parts` | candidates and their EFE decompositions |
| `posterior` | policy posterior $q(\pi)$ |
| `action_marginal` | $p(a) = \sum_{\pi_1=a} q(\pi)$ |
| `expected_precision`, `inferred_precision`, `valence`, `charge` | affect |
| `learning` | per-event Theorem-8 audits |
| `work` | Theorem-9 accounting (`within_theorem9_bound()`) |
| `log_evidence`, `negative_log_evidence` | evidence accumulated this episode |

### The loop

The engine never touches the environment. You do:

```rust
let mut state = 0usize;
for _ in 0..12 {
    let decision = agent.step(state)?;
    state = if decision.action == 0 {
        state.saturating_sub(1)
    } else {
        (state + 1).min(5)
    };
}
assert_eq!(state, 5);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Episode control

```rust
agent.reset();                    // back to the constructor prior; keeps learning, affect, RNG
agent.set_belief(q)?;             // inject a belief mid-episode (dimension checked)
agent.steps();                    // decisions this episode
agent.previous_action();          // Option<Action>
```

`reset()` clears filtering state and episode evidence. It does **not** undo
learning, affective state, or the sampling stream — those are episode-independent
by design.

### Learning control

The loop learns automatically (Algorithm 1 step 8). The C7 methods let a host
learn **outside** the loop, or from a different data ordering:

```rust
let q0 = SparseVec::point_mass(5, 0)?;
let q1 = SparseVec::point_mass(5, 1)?;

let (transition, likelihood) = agent.learn(&q0, 1, 1, &q1)?;  // both, in loop order
let likelihood = agent.learn_likelihood(&q1, 1)?;            // A only
let transition = agent.learn_transition(&q0, 1, &q1)?;       // B_u only
let committed  = agent.flush()?;                             // deferred mode
let audit      = agent.complete_data_log_likelihood()?;      // §G quantity
# Ok::<(), Box<dyn std::error::Error>>(())
```

Every `LearningOutcome` exposes `log_ascent_delta >= 0` (Theorem 8). If it were
ever negative, that is a bug: the audit is part of the contract.

### Introspection

```rust
agent.belief();               // &SparseVec
agent.expected_precision();   // γ̄
agent.inferred_precision();   // γ̂ from the continuous substrate
agent.valence();              // ln γ̄
agent.coupling();             // &EmotionCoupling: continuous state, covariance, innovations
agent.stats();                // &LearningStats
agent.footprint();            // ModelFootprint
agent.config();               // &EngineConfig
```

### Escape hatches

```rust
agent.model();       agent.model_mut();     // C1
agent.learner();     agent.learner_mut();   // C7
let engine = agent.into_engine();           // C9
let model: &mut M = agent.into_model();     // release (flush first if deferred)
```

`into_model` consumes the agent; if the learner is in deferred commit mode, call
`flush()` first or the pending counts are dropped.

---

## 3. `AimeeConfig`

A thin, `Copy` builder over `EngineConfig`; invalid combinations are rejected by
`validate()` / `Aimee::new`, never by panicking inside `Aimee`.

```rust
let config = AimeeConfig::default()
    .horizon(6)                    // H  > 0
    .beam(64)                      // K  > 0
    .eta(0.5)                      // η  ≥ 0
    .initial_precision(2.0)        // γ₀ > 0
    .action_rule(ActionRule::Argmax)   // or Sample { seed }
    .first_action_quota(0)         // 0 disables; quota·n_actions ≤ K
    .efe(EfeOptions::exact())
    .coupling(CouplingConfig::default())
    .learning(LearningConfig::default());
config.validate()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Method | Effect | Rejection |
|--------|--------|-----------|
| `horizon(H)` | planning depth | `H = 0` |
| `beam(K)` | candidate cap $|\Pi| \le K$ | `K = 0` |
| `eta(η)` | affective update rate | non-finite, `< 0` |
| `initial_precision(γ₀)` | starting $\bar\gamma=\hat\gamma$ | non-finite, `≤ 0` |
| `action_rule(..)` | `Sample { seed }` (reproducible) or `Argmax` | — |
| `efe(opts)` | C4 options | validated on construction of `opts` |
| `first_action_quota(q)` | per-first-action quota | `q·n_actions > K` |
| `coupling(cfg)` | continuous bridge | `!(0 < floor ≤ cap)`, non-finite |
| `learning(cfg)` | C7 settings | `LearningConfig::validate` |

Interop: `AimeeConfig::from_engine_config(c)`, `.into_engine_config()`,
`.engine_config()`, and `From` in both directions.

---

## 4. Stateless wrappers by task

### Perceive

```rust
use active_inference::facade::{perceive, perceive_initial};
use active_inference::model::{line_world, GenerativeModel};

let model = line_world(5, 4, 0.0, 0)?;
let q = perceive_initial(&model, model.initial_ref(), 0)?;   // t = 0
let q = perceive(&model, &q, 1, 1)?;                         // t ≥ 1
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Predict

```rust
use active_inference::facade::{predict, predict_full, predict_observation};
use active_inference::model::Policy;
use active_inference::RolloutOptions;

let pi = Policy::new(vec![1, 1])?;
let marginals = predict(&model, model.initial_ref(), &pi)?;      // Vec<SparseVec>
let report = predict_full(&model, model.initial_ref(), &pi, &RolloutOptions::exact())?;
assert!(report.is_exact());
let q_o = predict_observation(&model, &marginals[1])?;           // predicted observation
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Evaluate

```rust
use active_inference::facade::{evaluate, evaluate_policy, evaluate_policies};
use active_inference::EfeOptions;

let opts = EfeOptions::exact();
let toward = evaluate_policy(&model, model.initial_ref(), &Policy::new(vec![1, 1])?, &opts)?;
let parts  = evaluate(&model, &marginals)?;                 // EfeParts
assert_eq!(toward.g, toward.parts.total);
assert!((parts.total - (parts.risk + parts.ambiguity)).abs() < 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Select

```rust
use active_inference::facade::select;
use active_inference::model::Policy;

let pis = vec![Policy::new(vec![0, 0])?, Policy::new(vec![1, 1])?];
let g = vec![3.0, 0.5];                 // from evaluate_policies(...).g_values()
let habit = vec![0.0, 0.0];             // uniform habit prior (logits)
let (posterior, marginal) = select(&model, &pis, &[50.0], &g, &habit)?;
assert!(posterior.mass.prob(1) > 0.99); // high precision → commit
assert!(posterior.satisfies_theorem_5());
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Generate candidates

```rust
use active_inference::facade::{candidates, generate_candidates};
use active_inference::BeamConfig;

let found = candidates(&model, model.initial_ref(), 2, 4)?;    // H = 2, K = 4
let set   = generate_candidates(&model, model.initial_ref(), BeamConfig::new(2, 4)?)?;
assert_eq!(set.len(), found.len());
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Affect

```rust
use active_inference::facade::{affective_charge, charge_bound};

let g = vec![0.2, 1.5];
let habit = vec![0.0, 0.0];
let ac = affective_charge(&g, &habit, 50.0, 1.0)?;   // γ̂ = 50, γ̄ = 1
assert!(ac <= 0.0);                                   // Theorem 6 sign lemma
assert!(charge_bound(&g, 50.0, 1.0)? >= ac.abs());    // Popoviciu bound
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Checkpoint

```rust
use active_inference::facade::{checkpoint_model, restore_model};

let bytes = checkpoint_model(agent.model());
let restored = restore_model(&bytes)?;
assert_eq!(restored.footprint(), agent.model().footprint());
# Ok::<(), Box<dyn std::error::Error>>(())
```

Streaming variants: `checkpoint_model_to(model, &mut writer)`,
`restore_model_from(reader)`. The bytes are identical to the in-memory codec.
See [CHECKPOINTING.md](CHECKPOINTING.md).

---

## 5. Error handling in the facade

```rust
use active_inference::facade::AimeeError;

match agent.step(observation) {
    Ok(step) => { /* use telemetry */ }
    Err(AimeeError::Perception(e)) => { /* bad observation; agent unchanged */ }
    Err(AimeeError::Prediction(e)) => { /* bad policy / dimension */ }
    Err(e) => eprintln!("{e}"),      // Display: "aimee <phase>: <inner>"
}
```

`AimeeError::source()` returns the inner component error, so
`anyhow`/`thiserror`-style chains work out of the box. The full variant list and
per-phase recovery policy: [ERRORS.md](ERRORS.md).

---

## 6. Facade vs components — when to use which

| Task | Use |
|------|-----|
| Ship an agent | `Aimee` |
| Unit-test one formula | the component function (no wrapper needed) |
| Reuse a hot-loop evaluator | `EfeEvaluator`, `PolicySelector`, `CandidateGenerator`, `OnlineFilter` directly |
| Parallel batch evaluation | `efe::evaluate_policies_parallel`, `predict::rollout_batch_parallel` |
| Custom loop with a different phase order | components: `filter` → `candidates` → `evaluate_policies` → `coupling.step` → `select` → `learn` |
| Host needs the raw model | `Aimee::model` / `into_model` |

The facade never forbids the components; there is no private "secret sauce" that
only the facade can reach. That is a deliberate design property: the facade is a
convenience layer over a fully public, fully documented component API.

---

## 7. What the facade guarantees

- Every wrapper returns `AimeeResult` — one error type, no `unwrap` required.
- Every wrapper's parameters match its delegate exactly (checked by
  `tests/facade.rs::facade_stateless_wrappers_agree_with_components`).
- `Aimee` construction validates the whole configuration **before** any learning
  or environment action.
- `Aimee::step` commits belief/evidence/counter only on success.
- No maths is duplicated: a behavioural difference between the facade and the
  components would be a defect, and the integration tests assert equality.
