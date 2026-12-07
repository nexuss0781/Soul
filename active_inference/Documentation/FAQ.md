# FAQ

---

**What exactly is shipped?**
A Rust crate implementing a complete discrete-state active-inference agent:
generative model, exact filtering, policy roll-out, expected free energy, policy
selection, valence/affect, Dirichlet learning, beam search, and the closed-loop
engine — plus a facade, a continuous affective subcrate, 157 tests, an independent
Python verification harness, and the mathematics in `paper.md`.

**Do I need to read `paper.md` to use it?**
No. `Documentation/FACADE.md` plus the examples is enough to run an agent. Read
the paper when you need to know *why* a number is what it is, or when you are
tuning the objective.

**Is it a neural network / LLM?**
No. It is a decision-theoretic core over an explicit sparse categorical model.
There are no weights to train by gradient descent; learning is Dirichlet-conjugate
and closed-form.

**Zero dependencies — really?**
One `path` dependency (`emotion-engine`, same repo). No crates.io dependencies.

**Why sparse?**
So that cost is $O(n)$ in the *support*, not $O(N_S^2)$. `SparseMat` keeps rows
degree-bounded ($\le d_A$, $\le d_B$) and columns $O(1)$ via CSC. `tests/verify.rs`
§I asserts storage stays linear.

**Can I change the world model at runtime?**
Yes, safely, through `MutableGenerativeModel` (`set_likelihood_row`,
`set_transition_row`, `set_preference_logits`, `set_initial_prior`,
`set_habit_logits`, …) or via `Aimee::model_mut()`. Each setter revalidates the
row (simplex, degree, dimension). Changing dimensions requires rebuilding the
model.

**Does the agent explore on its own?**
Yes — because exploratory plans have lower expected free energy. The epistemic
term (expected information gain) is part of $G$, not an added noise term. Lower
`initial_precision` widens the policy posterior (more exploration); higher
`eta` lets valence adapt faster.

**What is "valence" numerically?**
$\ln\bar\gamma$, the log of the expected precision of the action model. Higher =
more committed/confident. `charge` is the per-cycle change signal; its sign is a
theorem (Theorem 6), not a heuristic.

**Can emotion override a decision?**
No. The affective subsystem outputs a scalar precision that modulates the
temperature of the policy posterior. It can make the agent more or less committed;
it cannot choose the action. That separation is intentional.

**Is `Aimee::step` transactional?**
No. Filtering and planning failures leave state untouched; failures in the
emotion/learning phases may have committed. See
[ERRORS.md §5](ERRORS.md#5-commit-semantics) for the exact table.

**How do I freeze learning?**
Learning is Algorithm 1 step 8, so the loop always learns. To plan without
learning, compose components (`perceive` → `generate_candidates` →
`PolicySelector::select`), or snapshot the model with `checkpoint_model` and
restore periodically.

**How big can the state space be?**
Linear scaling; 10³–10⁵ states are ordinary. The practical limits are your
discretisation quality and the number of observations you can learn $A$ from.

**Why is my agent not reaching the goal?**
Check in this order: (1) is $C$ actually peaked at the goal observation, (2) is
the goal reachable within $H$ steps, (3) is `beam` large enough to retain the
goal-directed plan, (4) is `belief` concentrating (entropy falling), (5) is the
likelihood noisy enough that the goal observation is unrecognisable. `§J` in
`tests/c9_engine.rs` is a working reference.

**Why does `PredictionError::Model` fire on my policy?**
An action index exceeds `n_actions`. `Policy::new` validates only that the
sequence is non-empty; use `Policy::new_checked(steps, n_actions)` or
`policy.validate(n_actions)` for bounds.

**`ModelError::ZeroLikelihoodEvidence` — what does it mean?**
The observation is impossible under the current model ($p(o\mid s) = 0$ for all
$s$ with mass). The filter deliberately refuses to fabricate a posterior. Treat it
as a model/data mismatch: re-learn, widen the likelihood support, or change the
observation encoding.

**Can I run many agents in parallel?**
Yes, one model per agent. Models are `Clone` and `Send + Sync`; the parallel batch
APIs are bit-identical to sequential ones. `Aimee` holds `&mut M` exclusively, so
one agent per model instance.

**Determinism: is it bit-exact?**
Yes for the same inputs, same seed, same build flags. Compensated summation and
fixed operation order make results reproducible; parallel batch functions are
bit-identical to sequential. Cross-platform, `f64` transcendental functions may
differ by ULPs between libm implementations — the crate's tolerances account for
that.

**How do I bound worst-case latency?**
`theorem9_bound(&footprint, K, H, refine, 0)` gives visits per cycle; multiply by
your measured per-visit WCET. `CycleWork::latency_bound_seconds(τ)` does the
multiplication. You never need to benchmark a new model shape to know its budget.

**What is `topology_clean()` telling me?**
If false, some observed mass fell outside the bounded-degree support and was not
represented. The learner is honest about it rather than silently renormalising.
The fix is to rebuild the factor with a larger `max_degree`, not to ignore it.

**Can I checkpoint mid-episode?**
Yes, but the checkpoint contains only the model factors. Belief, counters,
affect, and RNG position are not saved. Serialize those yourself if you need exact
resume ([CHECKPOINTING.md §1](CHECKPOINTING.md#1-what-is-in-the-checkpoint)).

**Is there a `no_std` mode?**
Not currently. The crate uses `std` (threads for the parallel APIs, `io` for the
codec).

**Does it support continuous states or actions?**
Not in the decision core: states, observations, and actions are finite and
enumerated. The *affective* subsystem is continuous (2-D linear SDE), and that is
deliberate — emotion is a control signal, not the decision variable.

**How do I add a new environment?**
Write a constructor returning `SparseGenerativeModel` with validated factors (read
`src/model/presets.rs` — each preset is ~20–40 lines). Then it works with every
component and the facade with no further changes.

**Where is the proof that this is correct?**
`paper.md` (Theorems 1–9) plus two independent implementations agreeing
(`tests/verify.rs`, `verify/verify_engine.py`). "Verified" here means
proof-plus-numerical-agreement, not machine-checked formal verification — stated
explicitly in [VERIFICATION.md §6](VERIFICATION.md#6-what-verified-means-here-precisely).

**What is the intended AGI use?**
A bounded, auditable motive/decision core inside a larger architecture: it owns
inference and action selection under a given model; the host owns abstraction,
goals, memory, and structure. See [AGI_GUIDE.md](AGI_GUIDE.md).

**Where do I start reading the code?**
`src/engine.rs` (Algorithm 1 in one place) → `src/facade.rs` (the public wrapper) →
`src/learn.rs` and `src/efe.rs` for the two most subtle components.
