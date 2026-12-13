# Prompt — C6 Calibrator (stage 5 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C6, the Calibrator**. C6 is **layer 3 — calibration**, and
it owns the temperature `τ` that turns a raw margin into a stated confidence. It is
the component where a plausible-looking formula is *false*, and where the true one
is simpler than the falsification it replaced.

You are stage 5, blocked on C1 and C5.

Base: `main`. PR title `feat(meta-cognition): C6 calibrator`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.7** and **§9.2**.
3. `Papers.md` §7 — Lemma 7.11, **Thm 7.12**, Rem 7.13, **Cor 7.14**, Thm 7.9,
   Thm 7.5, Thm 7.4.
4. `meta_cognition/Verifications/instruments/SPEC_03_CALIBRATION.py` — the executable form,
   including the `γ`-independence experiment.

## What you own

```
src/meta_cognition/calibrator.rs      (NEW)
tests/meta_cognition_c6_calibrator.rs (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Lemma 7.11 | The two-hypothesis margin is a stationary AR(1) |
| **Thm 7.12** | The closed form: `τ* = (2 − λ)/λ`, **independent of `γ`** |
| Rem 7.13 | Why the `γ`-dependent forms are false |
| **Cor 7.14** | Drift lowers `τ` and **only** lowers it: `(2−λ)/λ` is a computable **ceiling** |
| Thm 7.9 | `ℒ_n` is convex in `τ` — bisection is unconditionally correct |
| Thm 7.5 | Refit on detection |

## Interface

```rust
pub struct Calibrator { /* tau_hat, ceiling, buffer, is_default */ }

impl Calibrator {
    /// The closed form. A formula, not a constant.
    pub fn ceiling(lambda: f64) -> Result<f64, MetaError>;   // (2 - lambda)/lambda

    /// Convex 1-D MLE by bisection on dL/dtau, guaranteed bracket.
    pub fn fit(&mut self, z: &[bool], d: &[f64]) -> Result<f64, MetaError>;

    /// Admit the refit only if tau_hat <= ceiling*(1+tol). tol handled by caller.
    pub fn admit(&self, tau_hat: f64, tol: f64) -> Result<f64, MetaError>;

    pub fn tau(&self) -> f64;
    /// (2-lambda)/lambda - tau_hat. This residual IS the drift penalty.
    pub fn ceiling_residual(&self) -> f64;
    /// true when no teacher labels exist and tau is the declared default of 1
    pub fn is_default(&self) -> bool;
}
```

## Implementation specification

1. **The closed form is `τ* = (2 − λ)/λ`, and it is independent of the contrast.**
   The margin's signal mean is `±g²/2` and its variance is `λg²/(2−λ)`, so the
   true log-odds multiplier is `2·E[d]/Var[d] = (2−λ)/λ`: the `g²` **cancels**. At
   `λ* = 0.0951` this is `20.025`.

2. **Why the alternatives are false, and how to know.** Any candidate of the form
   `f(λ, γ)` that divides by `γ` — notably `(1−λ)/(λγ)` — can only be right at the
   single contrast where the spurious factor equals one. That coincidence is what
   made it look validated on two anchors; held out, it failed `50.6/49.2/55.0%` of
   the time. **Do not implement it, and do not implement a search over `γ`.** The
   correct statement contains no `γ` at all, which is *simpler*, not more complex.

3. **Fit by bisection on the derivative.** `dℒ/dτ = Σ D_t(σ(τD_t) − z_t)` is monotone
   in `τ` with a guaranteed sign change on `[τ_lo, τ_hi]`. Newton converges in 8–12
   iterations but can overshoot into `τ < 0`, where `σ(τD)` is meaningless for
   `D > 0`. Use bisection and report the iteration count.

4. **The ceiling is computable and one-sided.** `Cor 7.14`: drift destroys the
   accuracy the margin claims, so the calibrated multiplier **shrinks**. It never
   grows. Therefore:

   ```rust
   if tau_hat > ceiling * (1.0 + tol) { return Err(MetaError::AboveCeiling); }
   ```

   This is a *falsifiable* check on a fitted temperature with no extra data. It
   catches over-claimed hit-recording (`τ̂ = 27.8`) and margin-normaliser bugs
   (`τ̂ = 154.1`).

5. **Without a teacher, `τ` is unidentifiable** (Thm 7.4(i)). You must then hold
   `τ = 1`, set `is_default() = true`, and **report it** — a default of `1` is known
   to be miscalibrated and will cause C9 to spend near-maximal effort. Do not
   silently substitute, and do not pretend the default is fitted.

6. **`τ` must be non-negative; refuse `τ ≤ 0`.** `σ(τD)` for negative `τ` inverts
   the confidence direction, which is not a calibration of anything.

7. **`τ̂` is never hardcoded.** `20.025` is `ceiling(0.095125)`; if `λ` moves, the
   ceiling moves. Telemetry `tau_is_hardcoded` must be permanently `false`.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G6.1** | `γ`-independence: `τ̂` over a 15-fold contrast range | between-contrast sd / within-contrast sd `≤ 1.2`; reference `0.678/0.588 = 1.15` |
| **G6.2** | pooled `τ̂` over 5 contrasts × 6 seeds vs the ceiling | within `5%`; reference `19.71` vs `20.03` |
| **G6.3** | drift monotonicity: `τ̂` at `γ = 1.5`, drift `0 → 1e-2` | strictly decreasing; reference `20.06 → 3.68` |
| **G6.4** | the ceiling **rejects** known-bad fits | `27.8` and `154.1` both `Err`; `19.27` admitted |
| **G6.5** | **negative test: `(1−λ)/(λγ)`** | fails on held-out contrasts in `≥ 40%` of trials — assert it fails |
| **G6.6** | ECE of the fitted `τ` vs the `γ`-dependent form and vs a hardcoded `19` | fitted wins `6/6`; reference ECE `0.0020` |
| **G6.7** | bisection bracket always holds; `τ` never leaves `(0, τ_hi]` | 500 random buffers, no exception |
| **G6.8** | no-teacher path | `is_default()` true, `Err` not returned, `τ = 1` |
| **G6.9** | refit-on-detection improvement | stale `τ` `6.75×` worse in ECE after a shift (`0.0054` vs `0.0008`) |

G6.5 is mandatory. It is the only test that distinguishes "the formula is right"
from "the formula happened to fit the two anchors I looked at first". A calibration
component that cannot fail its own falsification test has not been tested.

## What is deliberately absent

No `γ` in the formula. No search over `γ`. No Newton step. No hardcoded `τ`. No
silent default. State all five.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
