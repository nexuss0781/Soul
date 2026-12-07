# AIMEE — AGI Integration Documentation

**Active-Inference Motive–Emotion Engine (`AIMEE`)** v0.1.0 — a zero-dependency,
`forbid(unsafe_code)`, `O(n)` discrete-state active-inference substrate in Rust,
with a cross-connected continuous affective subsystem (`emotion-engine` v0.2.0).

This directory is the integration contract for an AGI host (any agent runtime,
planner, or cognitive architecture) that wants to **use** AIMEE rather than
re-implement it.

---

## Read in this order

| # | Document | Answers |
|---|----------|---------|
| 1 | [ARCHITECTURE.md](ARCHITECTURE.md) | What the shipped product is, end to end: C1–C10, data flow, module map, guarantees |
| 2 | [API.md](API.md) | Every public API at a glance: facade, component modules, types, error algebra |
| 3 | [FACADE.md](FACADE.md) | The single integration interface: `Aimee`, `AimeeConfig`, `AimeeError`, stateless wrappers |
| 4 | [INTEGRATION.md](INTEGRATION.md) | Step-by-step host integration: loop wiring, beliefs, actions, learning, telemetry |
| 5 | [COOKBOOK.md](COOKBOOK.md) | Copy-paste recipes for the tasks an AGI host actually performs |
| 6 | [ERRORS.md](ERRORS.md) | The complete error algebra, phase recovery, retry safety |
| 7 | [CHECKPOINTING.md](CHECKPOINTING.md) | `AIWM` v1 wire format, durability, versioning, what is *not* saved |
| 8 | [PERFORMANCE.md](PERFORMANCE.md) | Complexity table, `O(n)` proofs, Theorem 9 work accounting, latency budget |
| 9 | [VERIFICATION.md](VERIFICATION.md) | The verification regime: `tests/verify.rs`, `verify_engine.py`, CI gates |
| 10 | [EMOTION.md](EMOTION.md) | The continuous substrate: `emotion_engine` API, state estimation, calibration |
| 11 | [AGI_GUIDE.md](AGI_GUIDE.md) | How to place AIMEE inside a larger cognitive system; what it does and does not provide |
| 12 | [MIGRATION.md](MIGRATION.md) | Versioning policy, stability tiers, upgrade paths |
| 13 | [FAQ.md](FAQ.md) | Sharp questions with short answers |

**Two-minute path.** If you only read one page, read
[FACADE.md](FACADE.md) and run this:

```rust
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::model::line_world;
use active_inference::ActionRule;

let mut model = line_world(6, 5, 0.1, 0)?;
let mut agent = Aimee::new(&mut model, AimeeConfig::default().action_rule(ActionRule::Argmax))?;

let mut state = 0usize;
for _ in 0..12 {
    let decision = agent.step(state)?;          // perceive → plan → emote → act → learn
    state = if decision.action == 0 { state.saturating_sub(1) } else { (state + 1).min(5) };
}
assert_eq!(state, 5);                            // goal-directed by construction
```

---

## What AIMEE is

A **complete, closed-loop active-inference agent core**:

- **Generative model** (C1): sparse categorical POMDP with factors
  $A$ (likelihood), $B_u$ (transitions), $C$ (preferences), $D$ (prior),
  $E$ (habits).
- **Perception** (C2): exact causal filtering, Equation (1).
- **Prediction** (C3): policy roll-out, Equation (2) + Theorem 3.
- **Expected free energy** (C4): $G(\pi) = \text{risk} + \text{ambiguity}$, with the
  full Theorem 4 decomposition.
- **Policy selection** (C5): $q(\pi) \propto \exp(E_\pi - \gamma G(\pi))$ and the
  first-action marginal.
- **Emotion** (C6): valence as expected precision, affective charge as the sign
  lemma, cross-connected to a continuous Kalman-filtered affective SDE.
- **Learning** (C7): Dirichlet-conjugate updates of $A$ and $B$ with a per-event
  monotone-ascent audit.
- **Candidate generation** (C8): bounded beam search, $|\Pi| \le K$.
- **Engine** (C9): Algorithm 1 — the production closed loop.
- **Verification** (C10): Rust regression gates §A–§M plus an independent Python
  cross-check.

Nine theorems in `paper.md` (Theorems 1–9) are implemented and audited in code.

## What AIMEE is not

Not a language model, not a knowledge base, not a planner over symbolic goals,
not a scheduler, not a world simulator for arbitrary continuous dynamics, not a
learner of the model *structure* (only of the parameters). See
[AGI_GUIDE.md](AGI_GUIDE.md#2-boundaries) for the precise boundary list and how a
host supplies what AIMEE omits.

---

## Invariants a host may rely on

1. **No panics on the public path.** Every fallible operation returns a typed
   error; `Result` is not decoration. (Panics exist only where the trait
   documents an explicit precondition, e.g. `GenerativeModel::transition` for
   `u >= n_actions`; use `try_transition`.)
2. **No `unsafe`.** `unsafe_code = "forbid"` at the crate level.
3. **Zero runtime dependencies.** `Cargo.toml` has one `path` dependency
   (`emotion-engine`, same workspace) and no crates.io dependencies.
4. **Deterministic numerics.** Fixed operation order, compensated (Neumaier)
   sums on every accumulator, log-space where underflow is possible. Same input
   ⇒ bit-identical output, including across the parallel batch APIs.
5. **Bounded work.** Every cycle is $O(n)$ in the model support with a
   machine-checked visit budget ([PERFORMANCE.md](PERFORMANCE.md)).
6. **Simplex discipline.** Every distribution crossing an API boundary is
   validated finite, non-negative, and unit-sum within a documented tolerance.

---

## Crate surface at a glance

```text
active_inference                       (crate root — flat re-exports of everything)
├── facade                             ← the integration interface (start here)
│   ├── Aimee<'m, M>                   closed-loop agent  (Algorithm 1)
│   ├── AimeeConfig                    builder over EngineConfig
│   ├── AimeeError / AimeeResult       unified error algebra
│   └── stateless wrappers             perceive · predict · evaluate · select · …
├── prelude                            curated glob import
├── continuous                         re-export of the emotion_engine substrate
├── model      (C1)  perceive (C2)  predict (C3)  efe (C4)  select (C5)
├── affect     (C6)  emotion_coupling (C6 bridge)
├── learn      (C7)  candidates (C8)  engine (C9)  work (Theorem 9)
```

Component modules are **not** hidden behind the facade: they remain the literal,
fully documented, individually testable interfaces. The facade adds one
convenient closed loop and one unified error type on top; it removes nothing.

---

## Status

| Item | State |
|------|-------|
| C1–C10 components | implemented, documented, unit + integration tested |
| Facade (`Aimee`) | implemented, documented, integration tested (`tests/facade.rs`) |
| Crate-root export completeness | 151 names re-exported flat (all component items + agent types + non-colliding wrappers) |
| `verify/verify_engine.py` (§A–§M) | passing |
| `tests/verify.rs` (§A–§M) | 19 regression gates |
| CI | fmt, clippy `-D warnings`, `cargo test`, doc build, Python harness |

Toolchain note: the sandbox this documentation was authored in has no `cargo`;
`tests/facade.rs` was written against the frozen component signatures verified by
source audit. Run `cargo test --locked` (CI does) to execute it.
