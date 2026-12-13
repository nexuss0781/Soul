# Prompt — C8 Affect / Reporter (stage 6, parallel with C9)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C8, Affect / Reporter**. C8 exists **because a negative
theorem holds**: affect cannot be a control gain. Your component is the
constructive consequence of a prohibition, and its gate contains the test that
keeps the prohibition true.

**Depends on C6 and C7.** C9 runs in parallel with you; you share one negative test
which stage 8 re-runs.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md` — especially §1 Law 4 and §2 rung 2
2. `Engineering.md` **§2.9** and **§3** (the acyclic graph and the tempo-write rule)
3. `Papers.md` §7 — Def 7.7, **Thm 7.8**, Thm 7.9, Cor 7.10
4. `instruments/SPEC_01_REQUIREMENTS.py` R2 and `FINAL_AUDIT.py` FA2.2

## 2. Paths

```
src/meta_cognition/affect.rs             (create)
tests/meta_cognition_c8_affect.rs        (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Def 7.7 | The two affect scalars |
| **Thm 7.8** | Affect **cannot** be a control gain: every modulation is dominated by the fixed Riccati gain |
| Thm 7.9 | The correct locus of affect is *reported* confidence |
| Cor 7.10 | The separation is what makes the guarantee hold |

## 4. Interface — two scalars, **no parameters**

```rust
/// C8 may READ the belief. It may not WRITE the tempo.
pub struct Affect {
    pub valence: f64,    // v_t   = tanh(D_t / D_ref)
    pub arousal: f64,    // rho_t = min(1, L_t / ln(1/alpha0))
}

impl Affect {
    /// The ONLY constructor. Immutable borrow; no tempo argument; no setter.
    pub fn report<const K: usize>(belief: &LogBelief<K>, alarm: &EProcess) -> Affect;
}
```

Note what is **missing**: no `&mut`, no tempo parameter, no setter. That is the
design.

## 5. Implementation — four requirements

1. **Valence is signed confidence.** `v = tanh(D_t / D_ref)`, `D_ref` a *declared*
   normaliser. `v ∈ (−1,1)`, strictly increasing in the margin.

2. **Arousal is Ville-calibrated alarm evidence.** `ϱ = min(1, L_t / ln(1/α₀))`
   where `L_t` is the alarm's log statistic. `ϱ = 1` exactly when the alarm fires
   at `α₀` — which is why arousal is readable without a tuning constant.

3. **No parameter of its own.** `D_ref` and `α₀` are declared, not tuned. A
   smoothing factor, an affect gain, or a saturation constant beyond `min(1,·)` is
   the thing Thm 7.8 forbids.

4. **The firewall is structural.** No `set_lambda`, no `&mut` reachable to C2, no
   function taking `&mut LogBelief` or `&mut TempoEstimator`. Module privacy plus
   immutable borrows make tempo modification *unrepresentable* from here. This is
   the cleanest case in the engine of a negative theorem shaping an interface.

## 6. The negative test — the most important gate in the engine

Thm 7.8 measured, four designs, **all harmful**:

| Design | MSE |
|---|---|
| Fixed Riccati gain | **0.0956** |
| Arousal-scaled gain | 0.1766 |
| `\|e\|`-proportional gain | 0.1209 |
| fourth modulation | harmful |

**A build that "passes" by making affect help has failed.** It means the modulation
is reaching the tempo through a path Thm 7.8 says does not exist, and there is a
real bug upstream. Test the failure; do not merely assert the success.

## 7. Refusals

C8 has **no** error variants, and that is a design property: `report` cannot fail.
If you find yourself writing `Result<Affect, _>`, you have added a precondition
that Thm 7.8 does not have. Note in the PR body that the absence is intentional.

## 8. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G8.1** | valence bounds and monotonicity, 5000 margins | `v ∈ (−1,1)`; strictly increasing |
| **G8.2** | arousal is Ville-calibrated | `ϱ = 1` exactly at `α₀`; `ϱ ∈ [0,1]` always |
| **G8.3** | **negative test: modulation loses** | fixed `0.0956` beats arousal `0.1766` and `\|e\|` `0.1209`; all four orderings reproduced |
| **G8.4** | no tempo write path | `compile_fail` doctest: C8 cannot obtain `&mut TempoEstimator` or `&mut LogBelief` |
| **G8.5** | no parameters | `Affect` has exactly two fields; `compile_fail` for a third |
| **G8.6** | `report` is pure in its arguments | two calls, bit-identical output |
| **G8.7** | no `Result` return | `compile_fail` doctest asserting `report` is infallible |

**G8.3 must be written so it would fail if someone later wired arousal into the
tempo.** Assert the numbers, not a boolean, so the regression is caught by
arithmetic rather than by review.

## 9. If a gate item will not pass

`HARNESS.md` §2. G8.3 failing — that is, affect *winning* — is not a test bug. It
is a finding that the Riccati baseline in your harness is wrong, most often because
the simulation applies the gain twice per step or normalises after the update. Fix
the harness; the theorem stands.

## 10. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C8 affect reporter`. Six sections.
Sign off **CONFORMANT**.
