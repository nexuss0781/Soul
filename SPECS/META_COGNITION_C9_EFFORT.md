# Prompt — C9 Effort Controller (stage 6 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C9, the Effort Controller**. C9 is **layer 4 —
supervision**, and it decides how hard the engine works before it acts. It is the
smallest component in the engine and the easiest to over-engineer, so its
requirement is mostly a prohibition: no threshold.

You are stage 6, blocked on C6 and C7. C8 runs in parallel with you.

Base: `main`. PR title `feat(meta-cognition): C9 effort controller`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.10**.
3. `Papers.md` §6 — Def 6.4, Thm 6.5, Rem 6.7 (no fourth knob).
4. `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` check `FA5.1`.

## What you own

```
src/meta_cognition/effort.rs       (NEW)
tests/meta_cognition_c9_effort.rs  (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Def 6.4 | The effort objective `a·e^{−cu} + b·u/n` |
| **Thm 6.5** | The closed-form optimum `u* = (1/c)·log(acn/b)`, `J(u*) = (b/cn)(1 + log(acn/b))` |
| Rem 6.7 | The engine has three knobs and no fourth |

## Interface

```rust
pub struct EffortController { /* a, b, c */ }

pub struct EffortDecision {
    pub u: f64,          // nats of evidence to buy
    pub cost: f64,       // J(u)
    pub stop: bool,      // whether to stop investing
}

impl EffortController {
    /// Closed form. No iteration, no threshold.
    pub fn decide(&self, n: f64, reported_confidence: f64) -> Result<EffortDecision, MetaError>;

    /// The marginal value, exposed so the stopping property is observable.
    pub fn marginal_value(&self, u: f64) -> f64;   // -d/du eps = a*c*exp(-c*u)
}
```

## Implementation specification

1. **Closed form only.** `u* = (1/c)·ln(a·c·n/b)`. No iteration, no threshold, no
   search. Measured: `u* = 7.82, 17.03, 30.85, 44.67` nats at `n = 10², 10⁴, 10⁷,
   10¹⁰` — the `Θ(log n)` law, `≈13` nats per decade.

2. **The stopping property is the elegance, and it must not be broken.** The
   marginal value `−∂_u ε = a·c·e^{−cu}` is strictly decreasing and tends to 0, so
   the system **automatically stops investing as it becomes confident**. There is
   nothing to tune. Any implementation that adds a threshold has re-introduced a
   free parameter that Rem 6.7 says does not exist — and the resulting behaviour is
   indistinguishable from correct on easy inputs and wrong on hard ones, which is
   the worst kind of bug.

3. **`stop` is derived, not decided.** `stop = (u* == 0)` or equivalently
   `a·c·n ≤ b`. Do not add a confidence cutoff. If `reported_confidence` is above
   the target, `u*` naturally goes to zero because `n_effective` shrinks; implement
   that coupling explicitly and document the formula you use.

4. **The coupling to C6 is easy to miss and it matters.** The stopping rule
   consults **reported** confidence — C8's calibrated output, which depends on C6's
   `τ̂`. If `τ` is stale or defaulted, the rule consults a *wrong* confidence and
   spends effort on the wrong epochs. The measured `9.9%` saving (`75%` closed-loop)
   is exactly the value of fixing `τ`. Your component does not fix `τ`; it must
   **report** whether the confidence it consumed was calibrated or defaulted, so the
   saving is attributable.

5. **Validate.** `a, b, c, n > 0`. `n = 0` returns `Err(MetaError::NoSamples)`;
   `u*` is `−∞` there and clamping it to 0 would silently claim "do nothing is
   optimal", which is a different statement.

6. **Cost must equal the objective at `u*`.** Assert `J(u*)` against a direct
   evaluation of `a·e^{−cu} + b·u/n` to `1e-12`. This catches an algebra slip in the
   closed form that would otherwise be invisible, because `u*` looks plausible.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G9.1** | `u*` vs numeric argmin over `u ∈ [0, 80]` at `n ∈ {10²,10⁴,10⁷,10¹⁰}` | `≤ 1e-4` relative; reference `9.6e-5` |
| **G9.2** | the `Θ(log n)` law | `≈13` nats per decade, slope constant to `1e-3` |
| **G9.3** | `J(u*)` vs direct evaluation of the objective | `≤ 1e-12` |
| **G9.4** | marginal value strictly decreasing, `→ 0` | monotone over `u ∈ [0,80]`, `≤ 1e-9` at `u=80` |
| **G9.5** | no threshold: `stop` follows from `a·c·n ≤ b` alone | exhaustive over 3 decades of `n`; no confidence cutoff present |
| **G9.6** | defaulted vs calibrated `τ` is reported | flag set correctly on both paths |

G9.5 is the prohibition test. Write it by asserting that `decide` returns the same
`u` for two calls that differ only in a quantity no theorem mentions — if it
changes, a hidden threshold has appeared.

## What is deliberately absent

No threshold. No iteration. No confidence cutoff. No effort schedule. No clamp.
State all five.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
