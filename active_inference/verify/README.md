# C10 — mathematical regression harness

The CI gate is `cargo test --locked --test verify` (`tests/verify.rs`), on the
production Rust APIs. `cargo test` also includes it automatically. Each named
section corresponds to the reference harness `verify_engine.py` (which mirrors
§A–§M) and Appendix A of `paper.md`. The suite has no external test dependencies, uses fixed fixtures,
and compares floating-point values with absolute/relative tolerance `1e-11`
(unless a behavioral threshold is explicitly stated). Assertions reject NaN and
infinity where numerical equality is expected. The dense oracle calculations
are intentionally independent from the production algorithms.

| Section | Regression |
| --- | --- |
| A | VFE directly from the log joint, posterior KL, evidence bound and equality. |
| B | Initial and two-observation filtering versus path enumeration, evidence, and a two-step prediction versus path enumeration (Theorems 2 and 3). |
| C | Every step of four two-action policies, three beliefs: independently calculated risk, ambiguity, pragmatic value, posterior KL information gain, both identities, signs, and horizon sum. |
| D | Corrected Theorem 5: habit-compensated precision threshold $\gamma_{\mathrm{thr}}$ (counterexample below, guarantee above, uniform-habit corollary, habit-weighted tie limit, point mass iff unique minimum, concentration identity). |
| E | Informative versus ambiguous emissions against analytic binary entropy. |
| F | Corrected Theorem 6: charge against independent Gibbs expectations; exact integral identity $-\int\mathrm{Var}_{q_s}(G)\,ds$ (quadrature); Popoviciu–Lipschitz bound; strictness; equal-precision and constant-energy degeneracies; valence update. |
| G | Flat Dirichlet five-state fixture and independent likelihood; per-event ascent; the conflicting-history counterexample to window monotonicity; strong consistency (20 000 i.i.d. samples: posterior mean within 0.02 of $\theta^\circ$, $\mathrm{KL}<10^{-3}$). |
| H | Bounded beam layer width and child evaluation counts on sizes 50–800, fixed H=3/K=8; the deterministic Theorem-9 work bound (measured structural visits $\le W(n)$ every cycle, $W$ exactly affine in $N_S$). An optional wall-clock smoke test evaluates eight full-support policies on the same sizes. |
| I | Exact nonzero counts and degree bounds counted from actual sparse rows at multiple sizes. |
| J | Production `Engine` with the six-state closed-loop line-world test environment; deterministic argmax action, live learning and fixed affect. |
| K | Production `Engine` with the four-state epistemic-foraging model; analytic EFE/information gain, action, and known-cause collapse. |
| L | Reward and punishment: production `Engine`, ignorant likelihood model, preference-driven closed loop learns $A$ separation ($0.500/0.500\to0.116/0.929$), EFE gap $0\to+9.75$, reward rate $82.5\%\to92.5\%$. |
| M | Causality: production `Engine`, ignorant transition model, contingency closed loop learns the causal contrast $0\to0.661$ ($B(\text{press})=0.911$ vs $B(\text{wait})=0.250$), EFE gap $0\to+1.72$, lit rate $97.5\%$ late. |

For the §H timing experiment on an otherwise idle machine, run:

```sh
cargo test --release --locked --test verify section_h_wall_clock_smoke -- --ignored --nocapture
```

The timing threshold is a **smoke test**, not a complexity proof or a latency
SLA: scheduler noise, machine characteristics, allocator and build settings
matter. It is intentionally excluded from the mandatory C10 gate. The
deterministic §H work bound counts *structural entry visits* (footprint, filter,
beam, learning, selection) against the closed-form $W(n)$ — not instructions
inside each component, and not wall-clock. Sparse-row checks do not measure
every allocation. The paper's Python reference also contains a separate timing
assertion and remains in the existing CI workflow; it can be sensitive to host
load.

The two §L/§M lessons are also runnable directly (same fixed seeds, same
assertions in the example):

```sh
cargo run --release --example prelinguistic_lessons
```

## Mathematical and operational limits

The former theorem caveats (habit-dominated finite precision in §D,
non-strict sign lemma in §G-era wording, per-fixture-only likelihood monotonicity
in §G, timing-as-complexity in §H) are **resolved**: `paper.md` now states
Theorem 5 with the habit-compensated threshold $\gamma_{\mathrm{thr}}$, Theorem 6
in its exact integral form with explicit strictness and the Popoviciu bound,
Theorem 8 as per-event ascent **plus** almost-sure consistency (explicitly not
window monotonicity), and §10 with the deterministic per-cycle work bound
$W(n)$. The harnesses assert exactly those statements.

Remaining scoping statements (what the evidence does and does not cover):

* Tests of finite examples do not prove universal statements, establish safety
  or real-time bounds, or certify an AGI system. The §J deterministic trajectory
  is not a guarantee for stochastic actions, noise, other models or parameters.
* §D's equivalence is exact arithmetic on the audited fixture; the threshold
  $\gamma_{\mathrm{thr}}$ is computed from the same $(G, E)$ the posterior uses,
  and the boundary case ($\gamma$ within tolerance of the threshold) is reported
  as unresolved rather than claimed.
* §F strictness requires nonzero energy variance over the supported policies at
  almost every precision in the interval; the two degeneracies (constant
  energies, equal precisions) yield $\mathrm{AC}=0$ and are asserted as such.
* §G consistency is an almost-sure statement over i.i.d. streams (finite
  simplex interior); a conflicting finite history can still lower earlier
  observation likelihoods — the counterexample is asserted, not hidden.
* §H's deterministic bound counts structural entry visits against $W(n)$; the
  wall-clock smoke test remains opt-in and is never the complexity evidence.
* The Rust EFE `epistemic` field is **positive** information gain, unlike the
  Python parts dictionary which stores its negative. The identity tested is
  `G = risk + ambiguity = -pragmatic - epistemic`.
* The repository's path dependency `emotion-engine` is local; there are no
  third-party Rust crates. Toolchain provenance is separate: CI uses the
  official stable Rust toolchain. A locally installed unofficial compiler is
  not evidence that official CI has passed.
