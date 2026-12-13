# Prompt — Stage 8, Assembly and Acceptance

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the **assembly agent**. All ten components exist and are merged. Your job
is to prove they **compose** — not to make them pass.

You are the only agent permitted to declare the harness complete, and you may not
declare it complete unless all twelve items below pass, including the three
negative tests firing in the correct direction.

**You do not open a pull request until every item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§3** (acyclicity), **§4** (execution trace), **§5** (refusal
   points), **§7** (build order), **§8** (telemetry), **§9.6** (theorem→instrument)
3. `instruments/END_TO_END.py` — the nine-clause audit in reference form
4. `instruments/verify_paper.py` — the standard your tests are held to

```sh
python3 meta_cognition/Verifications/instruments/END_TO_END.py
python3 meta_cognition/Verifications/instruments/verify_paper.py
```

## 2. Paths

```
src/meta_cognition/engine.rs                       (create — the assembly)
src/meta_cognition/telemetry.rs                    (create — §8's report)
tests/meta_cognition_stage8_acceptance.rs          (create)
tests/meta_cognition_negative_affect.rs            (create)
meta_cognition/Verifications/rust_conformance.md   (create — your report)
src/meta_cognition/mod.rs                          (add two lines)
```

**You may not edit any component implementation.** If a component fails its gate,
your PR body is **BLOCKED**, naming the component and the item — not a patch to
that component. At stage 8 the value is the *independent* observation, and an
assembly agent that fixes what it measures destroys the independence that makes the
measurement worth having.

This is the one place where Law 1 and Law 5 appear to conflict. They do not: Law 5
says debug your own work, and here your work is the *measurement*. A component bug
found at stage 8 is reported, then fixed by a follow-up PR that re-runs you.

---

## 3. The assembly — one epoch, in order

Implement `Engine::step` exactly as `Engineering.md` §4 traces it. The order is
specification, not detail: Thm 7.1's composite contraction at modulus `1−λ` is a
statement about **one** application of the map, so a reordering that calls the tempo
twice per epoch changes the object the theorem is about.

```
epoch t:
  1. body -> g_t : LogEvidence<K>          (immutable, borrowed)
  2. C5 residual e_t = z_t - mu_hat_{a_t}  (Prop 6.6 stream)
  3. C4 updates log E_t; may raise alarm   (Thm 6.2, O(1))
  4. C5 updates exact GLR; may raise cp    (Thm 6.10/6.11)
  5. if change point: C2 re-estimates      (Thm 2.13)
                      C6 refits tau         (Thm 7.5)
  6. C1.temper(&g_t, lambda)               (Prop 2.2; fresh buffer)
       |- floor guard |D| <= G? else Err    (Thm 4.3)
       |- accumulate R_t                    (Thm 4.2)
  7. C3 solves mu_hat (bisection)          (Thm 5.2)
  8. C8 computes (v_t, rho_t)              (Def 7.7)
  9. C6 emits tau_hat; C8 emits sigma(tau_hat*D_t)  (Thm 7.9)
 10. C9 decides u and whether to continue  (Thm 6.5)
 11. action a_t; C7 records z_t when the teacher arrives
```

`Engine::step` returns the action **and** that step's telemetry, together. A caller
who wants the action without the evidence must discard it explicitly.

## 4. Acyclicity — verify it, do not assume it

§3 of `Engineering.md` proves the graph acyclic and the proof is load-bearing: a
cycle would let a component feed the tempo *within* an epoch. Prove it mechanically,
three ways, in tests that parse the sources:

1. **Module graph.** Parse `use` edges over `src/meta_cognition/**`, assert a DAG.
   A future edit that creates a cycle must fail CI.
2. **Tempo write isolation.** Grep assignments to the tempo field; allow exactly the
   writes inside `tempo.rs`.
3. **Reported-confidence isolation.** Grep writes to `tau_hat`; allow exactly
   `calibrator.rs`.

These are **text** criteria, not behavioural ones, and that is deliberate: the
properties are structural, so the tests must be too.

## 5. Telemetry — every row of §8

Implement `telemetry.rs` so every row of `Engineering.md` §8 is a field with a
documented tolerance, and add **one test per row** asserting it on a real run. A row
with no test is a row you have not implemented.

§8's last line is the conformance definition, and you implement it as code:

> A run is **conformant** iff every row is within its stated tolerance *and* the
> negative test of §7 Stage 6 holds.

```rust
pub fn is_conformant(&self) -> Result<(), Vec<Violation>>;
```

## 6. The three negative tests — all three must fire

A negative test that passes on the first attempt has not been understood. Each
asserts a **failure**:

| # | Must show |
|---|---|
| **N1** | Fixed Riccati `0.0956` beats arousal-scaled `0.1766` and `\|e\|`-proportional `0.1209` |
| **N2** | Birkhoff as the general modulus **fails** on `>3%` of random non-positive matrices |
| **N3** | Error-stream monitoring **alarms by `t=30`** on a healthy slow learner; residual-stream stays silent past `1500` |

If any of the three **passes**, that is a finding that the upstream component has a
bug. Do not adjust the test.

## 7. Gate — twelve items, all before the PR

| # | Assertion | Required |
|---|---|---|
| **A1** | all ten component gates green on `main` | re-run each test file; 10/10 |
| **A2** | `use` graph acyclic | DAG; a synthetic cycle is rejected by the test |
| **A3** | tempo written only by C2 | grep-based, exactly the C2 writes |
| **A4** | `tau_hat` written only by C6 | grep-based |
| **A5** | nine end-to-end clauses | 9/9 at reference tolerances |
| **A6** | telemetry: every §8 row present and in tolerance | all rows tested |
| **A7** | N1 fires | ordering reproduced |
| **A8** | N2 fires | `>3%` failure rate |
| **A9** | N3 fires | both halves |
| **A10** | per-epoch cost | `O(K + n log(1/ε))`, dominated by the estimator — **counted, not timed** |
| **A11** | all seven §5 refusal points trigger | each returns its typed error |
| **A12** | `is_conformant()` | `Ok` on a clean run; `Err` with the specific violation on a seeded one |

**A11 needs care.** `Engineering.md` §5 lists seven refusals: `χ < max rank_k`,
expanding gain undeclared, `W` below the delay law, non-finite `log E_t`,
`n_τ < 100` for a `τ` bracket, non-finite log accumulator, MPS memory over 1 GB.
Exercise each deliberately. An unexercised refusal is a path reached in production
and not in CI.

**A10 must be a counted operation count, never wall clock.** The suite's standard 6
forbids timing as evidence, and the reference instruments count nodes and flops.

## 8. Your report

Write `meta_cognition/Verifications/rust_conformance.md`:

- the twelve items, each with required, measured, pass;
- the three negative-test outcomes;
- a statement of anything you could not test, and why — but note that "no Rust
  toolchain" is not an excuse: install it (`HARNESS.md` §5). If CI is the only place
  it can run, say so and **do not mark the item passed**.

## 9. If an item will not pass

Because you may not edit components, the ladder for you is:

1. **Rung 1 applies to your own code** — the assembly, telemetry, and tests are
   yours; debug those first. Most A-item failures are your test being wrong.
2. If the failure is genuinely in a component, your PR body is **BLOCKED** with the
   component, the gate item, the measured value, and a minimal reproducer.
3. If the failure is in the *specification* — a §8 row that no component can produce,
   a refusal point with no owner — that is rung 3: implement what the mathematics
   requires, prove it, and record the proposal in the PR body.

## 10. Pre-PR

Complete `HARNESS.md` §4 in full. Then open the PR titled
`feat(meta-cognition): stage 8 assembly and acceptance`, containing the six sections
plus the `rust_conformance.md` summary inline.

Sign off **CONFORMANT**, or **BLOCKED** naming the component and item. Nothing else
is valid.
