# VERIFICATION — how every claim is checked

AIMEE's correctness claim rests on **two independent implementations** agreeing
with the mathematics, plus a CI gate that refuses regressions. This page tells you
what is verified, how to run it, and what to do when a gate fails.

---

## 1. Three layers

| Layer | Artifact | What it proves |
|-------|----------|----------------|
| Mathematics | `paper.md` | Theorems 1–9 with proofs |
| Rust regression gates | `tests/verify.rs` (19 gates, §A–§M) | The shipped code satisfies each theorem numerically |
| Independent reference | `verify/verify_engine.py` (stdlib-only Python, §A–§M) | A *separate* implementation reproduces the same numbers |
| Per-component suites | `tests/c1_…` … `tests/c9_…` + `tests/facade.rs` | Every public entry point, error path, and invariant |

The Python harness is deliberately a **reimplementation**, not a port: it shares
no code with the crate. Agreement between them is evidence about the mathematics,
not just about the code.

---

## 2. The §A–§M gate map

| Gate | Claim | Rust (`tests/verify.rs`) | Python (`verify_engine.py`) |
|------|-------|--------------------------|----------------------------|
| §A | Variational free-energy bound $\mathcal F \ge -\ln p(o)$, gap vs direct log-joint | `section_a_vfe_bound_and_gap_against_direct_log_joint` | §A |
| §B | Filtering exactness + prediction vs enumerated paths | `section_b_filter_and_prediction_against_enumerated_paths` | §B |
| §C | EFE decomposition identities, $G \ge 0$ | `section_c_efe_identities_against_posterior_information_gain` | §C |
| §D | Policy-posterior limits, habit-compensated threshold | `section_d_policy_limits_and_nonuniform_habit`, `section_d_habit_compensated_precision_threshold` | §D |
| §E | Ambiguity penalty / epistemic preference | `section_e_ambiguity_penalty` | §E |
| §F | Affective charge, sign lemma (exact integral form), valence update | `section_f_affective_charge_and_update`, `section_f_sign_lemma_exact_form` | §F |
| §G | Dirichlet conjugate learning, ascent, strong consistency | `section_g_dirichlet_observed_data_fixture`, `…_historical_likelihood_is_not_monotone_for_conflicting_data`, `…_posterior_mean_is_strongly_consistent` | §G |
| §H | Bounded beam work, linear scaling, Theorem-9 bound respected, wall-clock smoke | `section_h_bounded_beam_work`, `section_h_cycle_work_bound_is_linear_and_respected`, `section_h_wall_clock_smoke` | §H |
| §I | Sparse storage $O(N_S + N_O)$ | `section_i_sparse_storage` | §I |
| §J | End-to-end goal-directed closed loop | `section_j_closed_loop_goal_model` | §J |
| §K | End-to-end epistemic foraging resolves ambiguity first | `section_k_epistemic_foraging_model` | §K |
| §L | Pre-linguistic reward/punishment value learning | `section_l_reward_and_punishment_learning` | §L |
| §M | Causality: contingency learning of action → effect | `section_m_causal_transition_learning` | §M |

---

## 3. Run it

```bash
cargo test --locked --test verify      # the C10 gate (§A–§M)
cargo test --locked --verbose          # all unit, integration, doc tests
cargo run --release --example prelinguistic_lessons   # §L/§M demo
python3 verify/verify_engine.py        # independent reference harness
cargo doc --no-deps                    # docs must build without warnings
```

Expected tail of the Python harness:

```
=== ALL VERIFICATIONS COMPLETE ===
```

CI (`.github/workflows/ci.yml`) runs, in order: `cargo fmt --check`, `cargo clippy
--all-targets -- -D warnings`, `cargo test --test verify`, the lessons example,
the full test suite, `cargo build --release`, `cargo doc --no-deps`, then the
Python harness. `RUSTDOCFLAGS=-D warnings` means a broken doc link fails the
build — documentation is part of the contract.

---

## 4. Representative asserted numbers

These are the paper's published values and they are asserted in code:

| Quantity | Value | Where |
|----------|-------|-------|
| Complete-data log-likelihood, §G fixture, before → after | $-8.047189562170502 \to -5.493061443336756$ | C7 tests, §G |
| Epistemic foraging: $G(\text{informative})$ | $\approx 0.3251$ (`accuracy = 0.9`) | §K, `tests/c9_engine.rs` |
| Epistemic foraging: $G(\text{ambiguous})$ | $\ln 2$ | §K |
| Information gain, informative action | $\approx 0.3681$ | §K |
| Line-world closed loop, deterministic | reaches goal state in exactly 6 steps from 0 to 5 | §J, `tests/facade.rs` |
| Reward learning, $A(\text{good}\mid\text{rich})$ | $0.500 \to 0.929$ | §L |
| Reward learning, $A(\text{good}\mid\text{lean})$ | $0.500 \to 0.116$ | §L |
| EFE gap $G(\text{rest}) - G(\text{forage})$ | $0 \to +9.75$ | §L |
| Theorem 4 identity residual | $< 10^{-12}$ | §C, every C4 test |
| Theorem 8 per-event ascent | $\ge -10^{-12}$ | §G, every C7/§J step |

---

## 5. Per-component suites

| File | Tests | Focus |
|------|-------|-------|
| `tests/c1_generative_model.rs` | 8 | simplex/degree validation, codec round-trip, factored spaces, VFE |
| `tests/c2_perception.rs` | 8 | exactness vs brute force, zero-evidence rejection, `OnlineFilter` misuse |
| `tests/c3_prediction.rs` | 17 | roll-out vs enumeration, streaming vs owned, pruning certificates, parallel equality |
| `tests/c4_expected_free_energy.rs` | 15 | Theorem 4 identities, sign clauses, published numbers, batch prefix sharing |
| `tests/c5_policy_selection.rs` | 12 | Theorem 5 limits, habit thresholds, posterior ↔ marginal consistency |
| `tests/c6_emotion.rs` | 17 | sign lemma, Popoviciu bound, valence update, continuous coupling |
| `tests/c7_learner.rs` | 14 | ascent, strong consistency, commit modes, support topology |
| `tests/c8_candidate_generator.rs` | 21 | beam optimality certificate, quotas, refinement, determinism |
| `tests/c9_engine.rs` | 13 | §J/§K behaviour, error boundaries, reproducibility, Theorem-9 scaling |
| `tests/facade.rs` | 13 | root export completeness, wrapper ↔ component equality, error unification, prelude, checkpoints |
| `tests/verify.rs` | 19 | the §A–§M gate |

Total: **157 tests** across 11 files (§A–§M gated).

---

## 6. What "verified" means here, precisely

**Established:**

- The Rust implementation computes the documented quantity to floating-point
  accuracy, checked against (a) enumeration over explicit paths/distributions,
  (b) an independent Python implementation, and (c) closed-form identities.
- Every documented inequality (bound, non-negativity, monotone ascent) holds on
  every tested configuration, including randomized/noisy streams.
- Every public function's error contract is exercised: the tests provoke the
  failure and assert the *specific* variant.
- Structural guarantees (sparsity, degree, $O(n)$ storage) are asserted on
  footprints and visit counts, not inferred from timing.
- Determinism and parallel equality are asserted bit-exactly.

**Not established by this suite (and not claimed):**

- Formal machine-checked proof (no Coq/Lean/kani artifacts). Correctness rests on
  proofs in `paper.md` plus numerical agreement.
- Behaviour on adversarial floating-point extremes beyond the validated
  tolerances; the crate rejects non-finite input rather than extrapolating.
- Performance on specific hardware; only *work counts* are bounded, never
  wall-clock, except the explicit smoke test.

That boundary is stated so integrators do not over-read the badge.

---

## 7. When a gate fails

| Failing gate | Most likely cause | First thing to check |
|--------------|-------------------|----------------------|
| §A | free-energy accumulator order changed | Neumaier sums in `factor_a` VFE path |
| §B | filter normalisation or evidence sign | `filter_step` evidence $\ln p(o)$, simplex tolerance |
| §C | EFE assembly clamps | `clamp_nonneg` on `risk`/`ambiguity`, `total = risk + ambiguity` |
| §D | softmax temperature handling | `SelectionOptions::max_gamma`, habit logit handling |
| §F | affect sign convention | `charge = E_{γ̂}[G] − E_{γ̄}[G]`, `commit` exponent sign |
| §G | Dirichlet accumulation support | `SparseDirichlet::accumulate_*`, degree budget |
| §H | a new allocation/loop in a hot path | `CycleWork` counters vs `theorem9_bound` |
| §I | dense materialisation crept in | any `Vec<Vec<…>>` sized by $N_S^2$ |
| §J/§K | policy ordering or beam width | `BeamConfig`, `EfeOptions::exact()` |
| §L/§M | learning commit timing | `CommitMode`, `flush()` |
| `facade.rs` | export drift | `src/lib.rs` re-export block vs module `pub` items |

Do **not** relax a tolerance to make a gate pass. Every tolerance in the suite is
derived (rounding-scale), not tuned; a failure means a real numerical or
structural change.

---

## 8. Adding a component or theorem

1. Prove it in `paper.md` (or state it as an engineering invariant).
2. Implement it in its own module with typed errors and `missing_docs` satisfied.
3. Re-export it at the crate root (flat) — `Documentation/API.md` is the checklist.
4. Add a per-component test file section that asserts the contract *and* one
   failure mode per error variant.
5. Add a §-gate to `tests/verify.rs` and the matching section to
   `verify/verify_engine.py` if it is a mathematical claim.
6. Update `CycleWork`/`theorem9_bound` if it adds per-cycle structural visits.
7. Update this page's gate map and `API.md`.
