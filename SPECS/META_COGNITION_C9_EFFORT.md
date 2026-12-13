# Prompt — C9 Effort Controller (stage 6, parallel with C8)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C9, the Effort Controller**. C9 decides how hard the
engine works before it acts. It is the smallest component and the easiest to
over-engineer, so its requirement is mostly a **prohibition**: no threshold.

**Depends on C6 and C7.** C8 runs in parallel with you.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.10**
3. `Papers.md` §6 — Def 6.4, Thm 6.5, Rem 6.7 (no fourth knob)
4. `instruments/FINAL_AUDIT.py` check `FA5.1`

## 2. Paths

```
src/meta_cognition/effort.rs             (create)
tests/meta_cognition_c9_effort.rs        (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Def 6.4 | The effort objective `a·e^{−cu} + b·u/n` |
| **Thm 6.5** | Closed form `u* = (1/c)·ln(acn/b)`, `J(u*) = (b/cn)(1 + ln(acn/b))` |
| Rem 6.7 | Three knobs and no fourth |

## 4. Interface

```rust
pub struct EffortController { /* a, b, c */ }

pub struct EffortDecision {
    pub u: f64,           // nats of evidence to buy
    pub cost: f64,        // J(u)
    pub stop: bool,       // derived, not decided
    pub confidence_calibrated: bool,  // was tau fitted or defaulted?
}

impl EffortController {
    /// Closed form. No iteration, no threshold.
    pub fn decide(&self, n: f64, reported_confidence: f64) -> Result<EffortDecision, MetaError>;
    /// Exposed so the stopping property is observable.
    pub fn marginal_value(&self, u: f64) -> f64;   // a*c*exp(-c*u)
}
```

## 5. Implementation — six requirements

1. **Closed form only.** `u* = (1/c)·ln(a·c·n/b)`. Measured `7.82, 17.03, 30.85,
   44.67` nats at `n = 10², 10⁴, 10⁷, 10¹⁰` — the `Θ(log n)` law, `≈13` nats per
   decade.

2. **The stopping property is the elegance.** `−∂_u ε = a·c·e^{−cu}` is strictly
   decreasing and tends to 0, so the system **automatically stops as it becomes
   confident**. Nothing to tune. A threshold is a free parameter Rem 6.7 says does
   not exist, and its behaviour is indistinguishable from correct on easy inputs
   and wrong on hard ones — the worst kind of bug.

3. **`stop` is derived.** `stop = (a·c·n ≤ b)`, equivalently `u* ≤ 0`. No
   confidence cutoff. If reported confidence is high, implement the coupling
   explicitly through `n_effective` and **document the formula you use**.

4. **Report whether the confidence was calibrated.** The rule consults C8's output,
   which depends on C6's `τ̂`. If `τ` is stale or defaulted the rule consults a
   *wrong* confidence and spends effort on the wrong epochs — the measured `9.9%`
   saving (`75%` closed-loop) is exactly the value of fixing `τ`. You do not fix
   `τ`; you make the saving attributable.

5. **Validate.** `a,b,c,n > 0`. `n = 0` → `Err(NoSamples)`. `u* = −∞` there, and
   clamping to 0 would claim "do nothing is optimal", a different statement.

6. **`cost` must equal the objective at `u*`.** Assert against a direct evaluation
   of `a·e^{−cu} + b·u/n`. This catches an algebra slip that `u*` alone hides,
   because `u*` looks plausible when it is wrong.

## 6. Refusals

`NoSamples` · `BadConstants` (`a,b,c ≤ 0` or non-finite) · `BadConfidence`
(outside `[0,1]`).

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G9.1** | `u*` vs numeric argmin over `u ∈ [0,80]`, `n ∈ {10²,10⁴,10⁷,10¹⁰}` | `≤ 1e-4` relative; reference `9.6e-5` |
| **G9.2** | `Θ(log n)` law | `≈13` nats/decade, slope constant to `1e-3` |
| **G9.3** | `J(u*)` vs direct objective evaluation | `≤ 1e-12` |
| **G9.4** | marginal value strictly decreasing, `→ 0` | monotone on `[0,80]`; `≤ 1e-9` at `u=80` |
| **G9.5** | **no threshold** | `stop` follows from `a·c·n ≤ b` alone; exhaustive over 3 decades of `n` |
| **G9.6** | defaulted vs calibrated `τ` reported | flag correct on both paths |
| **G9.7** | all three `Err` variants reachable | each triggered |

**G9.5 is the prohibition test.** Write it by asserting `decide` returns the same
`u` for two calls differing only in a quantity no theorem mentions. If it changes, a
hidden threshold has appeared.

## 8. If a gate item will not pass

`HARNESS.md` §2. G9.2's slope is `1/(c·ln10)`; a slope that drifts means `b` or `c`
is being recomputed per call instead of held fixed.

## 9. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C9 effort controller`. Six
sections. Sign off **CONFORMANT**.
