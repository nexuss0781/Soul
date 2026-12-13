# Prompt — C8 Affect / Reporter (stage 6 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C8, Affect / Reporter**. C8 is **layer 4 — supervision**,
and it exists because a *negative* theorem holds: affect cannot be a control gain.
Your component is the constructive consequence of a prohibition, and its gate
contains the negative test that keeps the prohibition true.

You are stage 6, blocked on C6 and C7. **C9 is also stage 6** and runs in parallel
with you; you and C9 own different paths but share one negative test, which the
stage-10 assembly re-runs.

Base: `main`. PR title `feat(meta-cognition): C8 affect reporter`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md` — especially §3, the note on the negative test.
2. `meta_cognition/Verifications/Engineering.md` **§2.9** and **§3** (the acyclic
   graph, and the tempo-write rule).
3. `Papers.md` §7 — Def 7.7, **Thm 7.8**, Thm 7.9, Cor 7.10.
4. `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` checks `FA2.2`, and
   `instruments/SPEC_01_REQUIREMENTS.py` R2.

## What you own

```
src/meta_cognition/affect.rs       (NEW)
tests/meta_cognition_c8_affect.rs  (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Def 7.7 | The two affect scalars |
| **Thm 7.8** | Affect **cannot** be a control gain: every modulation is dominated by the fixed Riccati gain |
| Thm 7.9 | The correct locus of affect is *reported* confidence |
| Cor 7.10 | The separation is what makes the engine's guarantee hold |

## Interface — two derived scalars and **no parameters**

```rust
/// C8 may READ the belief. It may not WRITE the tempo.
pub struct Affect {
    pub valence: f64,    // v_t  = tanh(D_t / D_ref)
    pub arousal: f64,    // rho_t = min(1, L_t / ln(1/alpha0))
}

impl Affect {
    /// The ONLY constructor. Takes an immutable belief borrow and an alarm.
    pub fn report<K: const_>(belief: &LogBelief<K>, alarm: &EProcess) -> Affect;
}
```

Note what is **missing from that signature**: there is no `&mut` anywhere, no
tempo argument, and no setter. That is the point.

## Implementation specification

1. **Valence is signed confidence.** `v_t = tanh(D_t / D_ref)`, `D_ref` a declared
   normaliser. `v ∈ (−1,1)`, monotone in the margin.

2. **Arousal is Ville-calibrated alarm evidence.** `ϱ_t = min(1, L_t / ln(1/α₀))`
   where `L_t` is the alarm's log statistic. `ϱ ∈ [0,1]`, and `ϱ = 1` exactly when
   the alarm fires at level `α₀`. This is why arousal is readable as "how alarmed
   are we" without a tuning constant.

3. **Neither scalar has a parameter of its own.** `D_ref` and `α₀` are *declared*,
   not tuned. If you find yourself adding a smoothing factor, a gain, or a
   saturation constant beyond `min(1, ·)`, stop — you have re-introduced the thing
   Thm 7.8 forbids.

4. **The architectural firewall is enforced by the type system, and you must make
   it structural.** There is **no** `set_lambda` on C8, no `&mut` reachable to C2,
   and no function in your module that takes a `&mut LogBelief` or a
   `&mut TempoEstimator`. Module privacy plus immutable borrows make tempo
   modification physically impossible from here. This is the cleanest example in
   the engine of a negative theorem shaping an interface: because Thm 7.8 forbids
   the obvious design, the obvious design is *unrepresentable*.

## The negative test — the most important gate in the engine

Thm 7.8 measured, four designs tested, **all harmful**:

| Design | MSE |
|---|---|
| Fixed Riccati gain | **0.0956** |
| Arousal-scaled gain | 0.1766 |
| `\|e\|`-proportional gain | 0.1209 |
| (a fourth modulation) | harmful |

Your gate must reproduce this ordering. **A build that "passes" by making affect
help has failed**: it means the modulation is reaching the tempo through a path
Thm 7.8 says does not exist, and there is a real bug upstream. Test the failure, do
not merely assert the success.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G8.1** | valence bounds and monotonicity | `v ∈ (−1,1)` over 5000 random margins; strictly increasing in `D` |
| **G8.2** | arousal is Ville-calibrated | `ϱ = 1` exactly when the alarm fires at `α₀`; `ϱ ∈ [0,1]` always |
| **G8.3** | **negative test: modulation loses** | fixed `0.0956` beats arousal-scaled `0.1766` and `\|e\|`-proportional `0.1209` — all four orderings reproduced |
| **G8.4** | no tempo write path | a `compile_fail` doctest showing C8 cannot obtain a `&mut TempoEstimator` or a `&mut LogBelief` |
| **G8.5** | no parameters | `Affect` has exactly two fields; a `compile_fail` doctest showing a third is not constructible |
| **G8.6** | `report` is pure in its arguments | calling it twice on the same inputs returns bit-identical output |

G8.3 must be a test that **would fail** if someone later wired arousal into the
tempo. Write it as the measured comparison, with the numbers asserted, so the
regression is caught by arithmetic rather than by review.

## What is deliberately absent

No tempo write. No smoothing. No affect gain. No third field. No `&mut` in the
interface. State all five.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
