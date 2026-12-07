# AGI_GUIDE — placing AIMEE inside a cognitive system

AIMEE is one **decision-theoretic core**, not a whole mind. This page says what it
contributes, what the host must supply, and how the pieces usually fit.

---

## 1. The role AIMEE plays

AIMEE answers exactly one question, extremely well, on every cycle:

> Given my sparse world model, my current belief, and my preferences — **which
> action minimizes expected free energy over the next H steps**, and how
> committed should I be to it?

That is the *motive* half of the engine's name. The *emotion* half answers a
second question:

> How well is my world model doing relative to what I expected, and how should
> that change my commitment?

Both are computed, bounded ($O(n)$), and audited. Nothing else is.
In particular AIMEE does **not** choose its own goals, invent new abstractions,
compose plans across problem domains, or learn structure.

---

## 2. Boundaries

### What AIMEE provides

| Capability | Where |
|------------|-------|
| Exact Bayesian state estimation from discrete observations | C2 |
| Finite-horizon planning under a known model | C3, C4, C8 |
| Exploration driven by expected information gain (not noise) | C4 epistemic term |
| Commitment modulation by precision (valence) | C5, C6 |
| Online parameter learning (likelihood + transitions) | C7 |
| Bounded, machine-checked per-cycle work | C9, `work` |
| Deterministic, portable checkpointing | C1 codec |
| Contract-checked numerics (every public call returns typed errors) | all |

### What AIMEE does not provide

| Missing capability | Consequence | Host supplies |
|--------------------|-------------|---------------|
| Structure learning | $N_S, N_O, N_U$, factor graphs, and degrees are fixed at build time | an outer loop that rebuilds models, or a discrete abstraction layer |
| Symbolic/relational reasoning | no notion of objects, relations, or compositionality | a symbolic layer that maps its state into `Observation` indices |
| Continuous control | actions are a finite enumerable set | a discrete macro-action set over a continuous controller |
| Language / semantics | observations are opaque integers | encoders producing stable observation indices |
| Goals | preferences $C$ are supplied | a value system that sets $C$ and revises it |
| Long-horizon or hierarchical planning | horizon $H$ is small and fixed; cost is linear in $H$ | options/sub-goal decomposition feeding macro-actions |
| Memory beyond the model | no episodic store | external memory keyed by observation/action history |
| Metacognition over abstractions | valence is a scalar precision | a monitoring layer reading `EngineStep` telemetry |

The dividing line: **AIMEE owns inference and decision under a given model.
The host owns the model's origin, its abstraction level, and its goals.**

---

## 3. The three standard placements

### A. Reflex/decision layer (lowest)

```text
perception encoder ──▶ AIMEE ──▶ action index ──▶ actuator mapping
                          ▲
                          └── preferences C from a value system
```

Use when the environment is already discretised and the horizon is short. This is
the deployment the crate is tuned for: `horizon 3–6`, `beam 8–64`.

### B. Deliberation layer inside a cognitive architecture

```text
                 ┌──────────────────────────────────────────┐
   goal/values ─▶│  value system: writes C, E, D            │
                 └───────────────┬──────────────────────────┘
                                 ▼
 abstract state ──▶  AIMEE  ──▶  macro-action  ──▶  scheduler
                     │
 telemetry ──────────┴──▶ monitor: valence, charge, surprise, W
                                 │
                                 ▼
                      (may rewrite C, reset D, rebuild model)
```

Here AIMEE is the "deliberate policy" of a two-level system: a fast reactive layer
handles the common case, AIMEE is invoked when the reactive layer reports high
surprise (`negative_log_evidence`) or low valence. The monitor reads
`EngineStep` fields — this is why the telemetry is a stable public struct rather
than a debug log.

### C. Simulated/sandboxed planner

AIMEE's model is explicit, so you can *plan in imagination* without moving:
use `predict` + `evaluate` on candidate plans, and only call `Aimee::step` when
you commit. Because evaluation is pure and deterministic, sandboxed evaluation is
free of side effects.

---

## 4. Mapping a host ontology onto AIMEE

Six decisions you must make explicitly, because AIMEE refuses to make them for you:

1. **State discretisation.** What are the `N_S` hidden states? A rule of thumb:
   the state should be the coarsest partition that makes transitions
   approximately Markov. If it is not, the learner will fight the model.
2. **Observation alphabet.** Stable integer indices. Reserve one index for
   "unknown/unclassified" — do **not** drop unrecognised observations, or the
   filter silently loses evidence.
3. **Action set.** Enumerable macro-actions. Each needs its own $B_u$. If you have
   a continuous controller, discretise it into a small set of macro-actions rather
   than trying to make AIMEE continuous.
4. **Preferences.** $C_o = \ln p^*(o)$ up to a constant; only differences matter.
   Setting $C$ is goal specification. Changing $C$ mid-flight is legal (via
   `set_preference_logits`) and is how a host changes goals.
5. **Prior.** $D$ over initial states. A point mass is legal and common at boot.
6. **Budget.** $H$ and $K$ from the latency budget, not from taste
   ([PERFORMANCE.md](PERFORMANCE.md#5-latency-corollary)).

A worked example: `grid_2d_world` maps $(row, col)$ to a `FactoredSpace` and uses
Von Neumann neighbours as transitions; `epistemic_foraging_world` maps
(modality, hidden cause) the same way. Both are ~20 lines in
`src/model/presets.rs` — read them as templates for your own domain.

---

## 5. Reading the agent's state (for a monitor)

| Signal | Source | Use |
|--------|--------|-----|
| belief entropy | `step.belief.entropy()` | is perception converging? |
| surprise | `step.negative_log_evidence` | model/environment mismatch alarm |
| valence | `step.valence` | commitment level |
| charge | `step.charge` | direction & size of the commitment change |
| posterior entropy | `step.posterior` (Shannon) | remaining plan ambiguity |
| epistemic share | `step.parts[*].epistemic / step.g[*]` | is it exploring or exploiting? |
| work | `step.work` | budget compliance |
| learning ascent | `step.learning.*.log_ascent_delta` | is learning making progress? |
| topology health | `agent.stats().topology_clean()` | is the sparse support adequate? |

Two composite heuristics that work well in practice:

- **Stuck**: `negative_log_evidence` monotonically rising while `belief.entropy()`
  stays high ⇒ the model cannot explain the stream; rebuild or widen support.
- **Over-committed**: `valence` very high (precision saturated) and
  `step.posterior` near one-hot for many cycles ⇒ the agent has stopped
  considering alternatives; lower `initial_precision`/`eta` or increase `beam`.

---

## 6. Integration anti-patterns

| Anti-pattern | Why it breaks | Instead |
|--------------|---------------|---------|
| Feeding a batch of observations as one step | breaks causality; filter assumes one observation per step | one `step` per observation, in order |
| Reordering/dropping observations silently | evidence loss, biased beliefs | explicit "unknown" observation index |
| Continuous state squeezed into 1000 bins | $O(n)$ still holds but learning becomes data-starved | hierarchical discrete abstraction |
| Changing $C$ every step from noisy reward | the agent chases noise; $G$ becomes non-stationary | change preferences at episode boundaries, or low-pass |
| Treating `charge` as a reward signal to optimise | it is a *diagnostic* of precision mismatch | use it to tune `eta`, not as an objective |
| Ignoring `topology_clean()` | off-support mass is silently unrepresented | rebuild with a larger degree budget |
| Assuming `step` is transactional | late-phase failures may have committed affect/learning | see [ERRORS.md](ERRORS.md#5-commit-semantics) |
| Parallelising a single small evaluation | overhead, no gain | parallelise over candidates, or not at all |

---

## 7. Scaling notes

- **State space**: linear. 10³–10⁵ states are ordinary; the constraint is your
  observation/action design, not the engine.
- **Actions**: linear in $N_U$ per kernel; keep $N_U$ small (≤ 16 is comfortable,
  ≤ 4 is typical) because beam work is $O(K H N_U d)$.
- **Horizon**: linear. Beyond ~16 steps the model's assumptions (stationary $B$,
  fixed preferences) usually break before the compute does — use options instead.
- **Agents**: one model per agent (each is $O(n)$ and `Clone`); share nothing
  mutable. Cross-agent transfer = checkpoint bytes + `set_belief`.
- **Threads**: parallel batch APIs give bit-identical results, so you can scale
  evaluation without changing behaviour.

---

## 8. A checklist for "is AIMEE the right tool here?"

- [ ] The world can be described by a finite state set with approximately Markov
      transitions.
- [ ] Observations are discrete or discretisable, and the mapping is stable.
- [ ] Actions are enumerable macro-actions.
- [ ] There is a preference structure over observations (not over states, not over
      reward streams).
- [ ] Per-cycle bounded latency matters (this is where AIMEE's Theorem 9 pays).
- [ ] You can tolerate an explicit model (you are willing to specify $A, B, C, D$,
      or learn them from events).

If two or more are false, AIMEE is being used outside its design envelope — use it
as a component inside a larger system rather than as the whole decision layer.
