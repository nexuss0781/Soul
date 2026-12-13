# Prompt — Stage 8, Harness Acceptance (the assembly)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the **assembly agent**. Every component exists; your job is to prove they
compose. You are the only agent who may declare the harness complete, and you may
not declare it complete unless all nine component gates pass **and** the negative
test fails as it must.

Base: `main`, with all nine components merged. PR title
`feat(meta-cognition): stage 8 harness acceptance`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md` — build order, gate chain, and §5 conformance
   language.
2. `meta_cognition/Verifications/Engineering.md` **§3** (acyclicity), **§4**
   (execution trace), **§5** (refusal points), **§7** (build order), **§8**
   (telemetry), **§9.6** (theorem→instrument map).
3. `meta_cognition/Verifications/instruments/END_TO_END.py` — the nine-clause end-to-end audit
   in its reference form. Your Rust assembly must reproduce it.
4. `meta_cognition/Verifications/instruments/verify_paper.py` — the paper's own integrity
   instrument, for the standard your tests are held to.

## What you own

```
src/meta_cognition/engine.rs                        (NEW — the assembly)
src/meta_cognition/telemetry.rs                     (NEW — §8's report)
tests/meta_cognition_stage8_acceptance.rs           (NEW)
tests/meta_cognition_negative_affect.rs             (NEW)
meta_cognition/Verifications/rust_conformance.md    (NEW — your report)
mod.rs — your module line only
```

You may **not** edit any component implementation. If a component fails its gate,
your output is **BLOCKED** naming the component and the failed item — not a patch
to that component. This is deliberate: at stage 8 the value is in the *independent*
observation, and an assembly agent who fixes what they measure destroys the
independence that makes the measurement worth having.

## §1. The assembly: one epoch, in order

Implement `Engine::step` exactly as `Engineering.md` §4 traces it. The order is
part of the specification, not an implementation detail — Thm 7.1's composite
contraction at modulus `1−λ` is a statement about *one* application of the map, so
a reordering that calls the tempo twice in an epoch changes the object the theorem
is about.

```
epoch t:
  1. body -> g_t : LogEvidence<K>          (immutable, borrowed)
  2. C5 computes residual e_t = z_t - mu_hat_{a_t}       (Prop 6.6 stream)
  3. C4 updates log E_t; may raise alarm                 (Thm 6.2, O(1))
  4. C5 updates exact GLR; may raise change point        (Thm 6.10/6.11)
  5. if change point: C2 re-estimates -> lambda*         (Thm 2.13)
                      C6 refits tau on post-change window (Thm 7.5)
  6. C1.temper(&g_t, lambda)                             (Prop 2.2; fresh buffer)
       |- floor guard: |D| <= G? else Err                 (Thm 4.3)
       |- accumulate R_t                                  (Thm 4.2)
  7. C3 solves for mu_hat (bisection, saturating)         (Thm 5.2)
  8. C8 computes (v_t, rho_t)                             (Def 7.7)
  9. C6 emits tau_hat; C8 emits sigma(tau_hat*D_t)        (Thm 7.9)
 10. C9 decides u and whether to continue                (Thm 6.5)
 11. action a_t emitted; C7 records z_t when teacher arrives
```

`Engine::step` returns a struct carrying the action **and** the telemetry for that
step. A caller that wants the action without the evidence has to discard it
explicitly.

## §2. Acyclicity — verify it, do not assume it

`Engineering.md` §3 proves the interface graph acyclic, and the proof is load
bearing: a cycle would let a component feed back into the tempo *within an epoch*,
destroying the single-application structure Thm 7.1 governs.

Prove it mechanically, three ways:

1. **Module graph.** Compute the `use` graph over `src/meta_cognition/**` and assert
   it is a DAG. Write it as a test that parses the sources, so a future edit that
   creates a cycle fails CI.
2. **Tempo write isolation.** Assert that `lambda` is written only from
   `tempo.rs`: grep for assignments to the tempo field across the tree, allow
   exactly the writes in C2.
3. **Reported-confidence write isolation.** Assert `tau_hat` is written only from
   `calibrator.rs`.

Each of these is a gate item below, and each fails on a *text* criterion rather
than a behavioural one. That is intentional: the properties are structural, so the
test should be too.

## §3. The nine-clause end-to-end audit

Reproduce `instruments/END_TO_END.py`'s nine clauses in Rust. Each clause is one `#[test]`,
each asserts to the same tolerance as the reference, and each reports its measured
residual.

## §4. The telemetry contract

`Engineering.md` §8 lists the quantities the engine must expose. Implement
`telemetry.rs` so that **every row of that table is a field with a documented
tolerance**, and add one test per row asserting the field is within tolerance on a
real run. A row with no test is a row you have not implemented.

The table's last line is the conformance definition and you must implement it as
code:

> A run is **conformant** iff every row is within its stated tolerance *and* the
> negative test of §7 Stage 6 holds.

So `Telemetry::is_conformant()` returns a `Result<(), Vec<Violation>>`, and one
violation is the negative test failing in the wrong direction.

## §5. The negative tests — three of them, and all three must fire

A negative test that passes on the first attempt has not been understood. Each of
these asserts a **failure**:

| # | Negative test | Must show |
|---|---|---|
| **N1** | Affect modulation as a control gain | fixed Riccati `0.0956` beats arousal-scaled `0.1766` and `\|e\|`-proportional `0.1209` |
| **N2** | Birkhoff constant as the general modulus | fails on `>3%` of random non-positive matrices (so Thm 8.6 alone is insufficient) |
| **N3** | Error-stream monitoring | alarms by `t = 30` on a healthy slow learner, while residual-stream stays silent past `1500` |

If any of the three **passes**, that is a **NON-CONFORMANT** result and the
component upstream of it has a bug. Do not adjust the test.

## §6. Gate

| # | Assertion | Required |
|---|---|---|
| **A1** | all nine component gates green on `main` | re-run each component's test file; 9/9 |
| **A2** | `use` graph acyclic | DAG; a synthetic cycle is rejected |
| **A3** | tempo written only by C2 | grep-based, exactly the C2 writes |
| **A4** | `tau_hat` written only by C6 | grep-based |
| **A5** | nine end-to-end clauses | 9/9 at reference tolerances |
| **A6** | telemetry: every §8 row present and in tolerance | 22/22 rows tested |
| **A7** | N1 fires (affect loses) | reproduced ordering |
| **A8** | N2 fires (Birkhoff insufficient) | `>3%` failure rate |
| **A9** | N3 fires (error-stream alarms) | both halves |
| **A10** | per-epoch cost `O(K + n log(1/ε))` | dominated by the estimator, measured and reported |
| **A11** | refusal points: all seven from §5 of Engineering.md trigger | each returns its typed error |
| **A12** | `Telemetry::is_conformant()` | returns `Ok` on a full clean run and `Err` with the specific violation on a seeded one |

A11 is worth care: `Engineering.md` §5 lists seven refusals (`χ < max rank_k`,
expanding gain undeclared, `W` below the delay law, non-finite `log E_t`, `n_τ < 100`
for a `τ` bracket, non-finite log accumulator, MPS memory over 1 GB). Exercise each
one deliberately. An unexercised refusal is an untested code path that will be
reached in production and not in CI.

## §7. Your report

Write `meta_cognition/Verifications/rust_conformance.md`: a table of the twelve
gate items with required value, measured value, and pass/fail, plus the three
negative-test outcomes, plus a statement of anything you could not test in this
sandbox (e.g. no Rust toolchain available — in which case say so and rely on CI,
and do **not** mark the item passed).

Sign off **CONFORMANT**, **NON-CONFORMANT** (naming the item and its measured
value), or **BLOCKED** (naming the component and the failed gate item). Nothing
else is a valid sign-off.
