# PERFORMANCE — complexity, work accounting, latency

AIMEE's performance story is not "it benchmarks well"; it is **Theorem 9**: a
closed-form, machine-checked upper bound on the work of one decision cycle, with
runtime verification that the bound held.

---

## 1. Complexity table

Let $N_S$ states, $N_O$ observations, $N_U$ actions, $d_A$/$d_B$ bounded row
degrees, $H$ horizon, $K$ beam width, $N_\Pi$ catalogued policies.

| Operation | Time | Space | Note |
|-----------|------|-------|------|
| Model storage | — | $O(N_S d_A + N_U N_S d_B + N_S + N_O + N_U)$ | sparse, degree-bounded |
| C2 `filter_step` | $O(N_S d_B + N_S d_A)$ | $O(N_S)$ | Theorem 2 |
| C2 `OnlineFilter::step` | same | $O(N_S)$ | log-space evidence |
| C3 `rollout` (H steps) | $O(H N_S d_B)$ | $O(H N_S)$ | Theorem 3 |
| C3 `rollout_fold` / `rollout_iter` | $O(H N_S d_B)$ | $O(N_S)$ | streaming |
| C3 `predict_observation` | $O(N_S d_A)$ | $O(N_O)$ | |
| C4 `evaluate` (H marginals) | $O(H N_S d_A)$ | $O(N_S + N_O)$ | Theorem 4 |
| C4 `evaluate_policy` | $O(H N_S d)$ | $O(N_S + N_O)$ | streaming |
| C4 `evaluate_policies` (K policies) | $O(P N_S d)$, $P \le KH$ distinct prefixes | $O(N_S+N_O)$ | prefix sharing |
| C5 `select` | $O(K + K N_U)$ | $O(K + N_U)$ | Theorem 5 |
| C6 `charge` / `commit` | $O(K)$ | $O(K)$ | |
| C7 `update_likelihood` | $O(N_S d_A)$ | $O(1)$ amortised | Theorem 8 |
| C7 `update_transition` | $O(N_S d_B)$ | $O(1)$ amortised | |
| C8 `candidates` (beam) | $O(K H N_U d)$ | $O(K H)$ | shares prefixes |
| C9 `Engine::step` | $O(K H N_S d)$ | $O(N_S + K H)$ | Theorem 9 |
| `AIWM` codec | $O(n)$ bytes | $O(\text{size})$ | |

With $K, H, N_U, d$ fixed, everything is **linear in $n = N_S + N_O + N_U$**. There
is no quadratic term anywhere; the crate never materialises a dense $N_S \times N_S$
matrix, and `SparseMat` keeps column access $O(1)$ via CSC with hybrid
output-sensitive push-forward.

---

## 2. Theorem 9 work accounting

Every `EngineStep` carries `work: CycleWork` — measured structural visits, not
wall-clock time:

| Field | Counts |
|-------|--------|
| `footprint_entries` | $\mathrm{nnz}(A) + \mathrm{nnz}(B)$ telemetry walk |
| `filter_entries` | C2 bound on structural visits |
| `beam_steps` / `seed_steps` | C8 kernel steps (children + refinement + seed) |
| `beam_entries` | measured steps × per-step bound |
| `learn_events` / `learn_entries` | C7 events and their visit bound |
| `select_entries` | C5/C6 candidate + marginal + audit visits |
| `candidates`, `beam`, `horizon`, `refine_budget` | the design budgets used |

and the closed-form bound:

```rust
pub fn theorem9_bound(fp: &ModelFootprint, beam: usize, horizon: usize,
                      refine_budget: usize, seed_steps: u64) -> u64
```

which expands to

```
W = nnz(A)+nnz(B)                       // C1 walk
  + N_S·(d_A + d_B + 2)                 // C2 filter
  + steps·child_step_bound(fp)          // C8 beam, steps = K·N_U·H + seed + refine
  + N_S·(5(d_A + d_B) + 33)             // C7 two conjugate events
  + K·(N_U + 8)                         // C5/C6 select + audits
child_step_bound(fp) = N_S·(2d_A + d_B + 2) + N_O
```

All arithmetic is saturating — the bound cannot wrap on absurd inputs.

**Runtime check:**

```rust
let step = agent.step(observation)?;
assert!(step.work.within_theorem9_bound());     // total_entries() <= theorem9_bound()
let w = step.work.theorem9_bound();
```

`tests/verify.rs` §H and `tests/c9_engine.rs` assert this across sizes; §H also
checks that `total_entries / support_scale` is a size-independent constant for a
fixed design (the empirical shape of linearity).

**Why this matters for an AGI host:** you can bound a cycle *before* running it.
Call `theorem9_bound(footprint, K, H, refine, seed)` at configuration time, and
you have a worst-case visit count for any future model of that shape — no
benchmarking required, no dependence on data.

---

## 3. Reproducible numerics

Determinism is a performance property too: it removes the need for
reproducibility debugging.

- **Fixed operation order** everywhere (support order is canonical and sorted).
- **Compensated summation** (Neumaier) on every accumulator: evidence, risk,
  ambiguity, expected $G$, KL, entropies.
- **Log-space** for evidence and any product of many probabilities.
- **No fused-multiply-add dependence**, no `-ffast-math`-style reassociation; the
  crate compiles identically under default settings.
- **Parallel == sequential, bit for bit.** `rollout_batch_parallel` and
  `evaluate_policies_parallel` partition the *sorted* candidate set into
  contiguous chunks, so prefix sharing is preserved and each marginal is computed
  by the same operation sequence. The tests assert byte equality with the
  sequential result, not approximate equality.
- **Seeded sampling**: `ActionRule::Sample { seed }` is a self-contained
  SplitMix64; equal seeds and streams give identical trajectories.

---

## 4. Memory

- Persistent: the sparse model, $O(n)$ entries; plus learner concentrations on the
  same support, so still $O(n)$.
- Per cycle: $O(N_S)$ beliefs, $O(K H)$ candidate policies, $O(N_S + N_O)$
  evaluator scratch reused across candidates.
- No allocation in the inner loops of `SparseVec::iter`/`SparseMat::row`; the
  evaluator and selector are reusable objects (`EfeEvaluator`, `PolicySelector`,
  `CandidateGenerator`, `OnlineFilter`) precisely so hot loops avoid re-setup.
- The codec never allocates from attacker-controlled counts before validating
  them against the remaining byte length.

---

## 5. Latency corollary

`CycleWork::latency_bound_seconds(τ)` returns $\tau \cdot W$ where $W$ is the
Theorem-9 bound. $\tau$ is **your** measured worst-case cost per primitive visit
on **your** hardware — AIMEE deliberately does not claim a number it cannot
measure. The recipe:

1. Build the model shape you will deploy; get `footprint`.
2. Compute `W = theorem9_bound(&footprint, K, H, refine, 0)`.
3. Measure $\tau$ = WCET of one primitive visit (a row walk) on the target.
4. Budget $= \tau \cdot W$ per cycle; multiply by your control rate.

Because $W$ is affine in $N_S$ for fixed $K, H, N_U, d$, scaling the state space
scales the budget linearly — you can size the deployment from the model shape
alone.

---

## 6. Tuning

| Symptom | Knob | Effect |
|---------|------|--------|
| cycle too slow | ↓ `beam` K | linear reduction in beam work |
| cycle too slow | ↓ `horizon` H | linear reduction in beam work |
| planning too shallow | ↑ H | linear cost, better lookahead |
| too few candidates survive | ↑ K, or set `first_action_quota` | better coverage, linear cost |
| model too big | ↓ `max_degree` at rebuild | smaller $d$, cheaper everything |
| evaluator setup dominates | reuse `EfeEvaluator`/`PolicySelector` | avoid per-call setup |
| many policies per step | prefix-shared `evaluate_policies` (default in C8) | $P \le KH$ instead of $KH$ |

The default `horizon = 3`, `beam = 8` is a conservative balance for interactive
control; §J of the paper uses `horizon = 6`, `beam = 64` for the goal-directed
demonstration.

---

## 7. What AIMEE will not do

- It will not go sub-linear in $n$: the model must be read.
- It will not trade exactness for speed silently: approximate modes
  (`with_prune_threshold`, `with_refine_budget`) carry a **certified** error bound
  (`PolicyEfe::error_bound`, `PolicyRollout::certified_tv_bound`), so you always
  know what you gave up.
- It will not parallelise a single small evaluation: parallelism is over
  candidates, and the parallel APIs fall back to sequential for one worker.
