# Prompt — C6 Calibrator (stage 5, depends on C5)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C6, the Calibrator**. C6 owns the temperature `τ` that
turns a raw margin into a stated confidence. This is where a plausible-looking
formula is *false*, and where the true one is **simpler** than the falsification it
replaced.

**Depends on C1 and C5.** C7 runs in parallel with you.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.7** and **§9.2**
3. `Papers.md` §7 — Lemma 7.11, **Thm 7.12**, Rem 7.13, **Cor 7.14**, Thm 7.9,
   Thm 7.5, Thm 7.4
4. `instruments/SPEC_03_CALIBRATION.py` — run it:

```sh
python3 meta_cognition/Verifications/instruments/SPEC_03_CALIBRATION.py
```

## 2. Paths

```
src/meta_cognition/calibrator.rs         (create)
tests/meta_cognition_c6_calibrator.rs    (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Lemma 7.11 | The two-hypothesis margin is a stationary AR(1) |
| **Thm 7.12** | `τ* = (2 − λ)/λ`, **independent of `γ`** |
| Rem 7.13 | Why the `γ`-dependent forms are false |
| **Cor 7.14** | Drift lowers `τ` and **only** lowers it: `(2−λ)/λ` is a computable **ceiling** |
| Thm 7.9 | `ℒ_n` is convex in `τ` — bisection is unconditionally correct |
| Thm 7.5 | Refit on detection |

## 4. Interface

```rust
pub struct Calibrator { /* tau_hat, ceiling, buffer, is_default */ }

impl Calibrator {
    pub fn ceiling(lambda: f64) -> Result<f64, MetaError>;      // (2 - lambda)/lambda
    /// Convex 1-D MLE by bisection on dL/dtau, guaranteed bracket.
    pub fn fit(&mut self, z: &[bool], d: &[f64]) -> Result<f64, MetaError>;
    pub fn admit(&self, tau_hat: f64, tol: f64) -> Result<f64, MetaError>;
    pub fn tau(&self) -> f64;
    /// (2-lambda)/lambda - tau_hat. This residual IS the drift penalty.
    pub fn ceiling_residual(&self) -> f64;
    pub fn is_default(&self) -> bool;
}
```

## 5. Implementation — seven requirements

1. **The closed form is `τ* = (2−λ)/λ`, independent of the contrast.** Signal mean
   `±g²/2`, variance `λg²/(2−λ)`, so the multiplier is `2·E[d]/Var[d] = (2−λ)/λ`
   and `g²` **cancels**. At `λ* = 0.0951` this is `20.025`.

2. **The alternatives are false because they divide by `γ`.** Any `f(λ,γ)` that
   divides by `γ` — notably `(1−λ)/(λγ)` — is right only at the single contrast
   where the spurious factor equals one. Held out it failed `50.6/49.2/55.0%`.
   **Do not implement it and do not search over `γ`.** The correct statement
   contains no `γ`, which is simpler, not more complex.

3. **Bisection on the derivative.** `dℒ/dτ = Σ D_t(σ(τD_t) − z_t)`, monotone, with
   a guaranteed sign change. Newton overshoots into `τ < 0` where `σ(τD)` is
   meaningless for `D > 0`.

4. **The ceiling is computable and one-sided.** Drift shrinks `τ`, never grows it:
   `if tau_hat > ceiling*(1+tol) { return Err(AboveCeiling) }`. This is a
   *falsifiable* check with no extra data — it catches over-claimed hit-recording
   (`27.8`) and margin-normaliser bugs (`154.1`).

5. **Without a teacher, `τ` is unidentifiable** (Thm 7.4(i)). Hold `τ = 1`, set
   `is_default() = true`, and **report it**. A default of `1` is known to be
   miscalibrated and will make C9 spend near-maximal effort. Do not pretend it was
   fitted.

6. **Refuse `τ ≤ 0`.** For `D > 0`, negative `τ` inverts the confidence direction,
   which calibrates nothing.

7. **`τ̂` is never hardcoded.** `20.025` is `ceiling(0.095125)`. If `λ` moves, the
   ceiling moves.

## 6. Refusals

`AboveCeiling` · `BelowZero` · `NoLabels` (empty buffer) · `BracketFailure` ·
`BadTolerance` (`tol` outside `[0, 0.25]`) · `BadTempo`.

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G6.1** | `γ`-independence over a 15-fold contrast range | between/within sd ratio `≤ 1.2`; reference `0.678/0.588 = 1.15` |
| **G6.2** | pooled `τ̂` over 5 contrasts × 6 seeds vs ceiling | within `5%`; reference `19.71` vs `20.03` |
| **G6.3** | drift monotonicity, `γ=1.5`, drift `0 → 1e-2` | strictly decreasing; reference `20.06 → 3.68` |
| **G6.4** | ceiling **rejects** bad fits | `27.8` and `154.1` → `Err`; `19.27` admitted |
| **G6.5** | **negative test: `(1−λ)/(λγ)`** | fails held out in `≥40%` of trials |
| **G6.6** | ECE fitted vs `γ`-form vs hardcoded `19` | fitted wins `6/6`; reference ECE `0.0020` |
| **G6.7** | bracket holds, `τ` never leaves `(0, τ_hi]`, 500 buffers | no exception |
| **G6.8** | no-teacher path | `is_default()` true, `τ = 1`, no error |
| **G6.9** | refit-on-detection: stale `τ` after a shift | `6.75×` worse ECE (`0.0054` vs `0.0008`) |
| **G6.10** | iteration count counted, not timed | grows as `log(1/ε)` |
| **G6.11** | all six `Err` variants reachable | each triggered |

**G6.5 is mandatory.** It is the only test that distinguishes "the formula is
right" from "the formula happened to fit the two anchors I looked at first". A
calibration component that cannot fail its own falsification test has not been
tested.

## 8. If a gate item will not pass

`HARNESS.md` §2. G6.1 failing means either the harness generates contrasts
incorrectly (check the signal is `±g²/2`, not `±g`) or `τ̂` carries a `γ` term that
should have cancelled. **Do not widen G6.1** — a genuine `γ`-dependence would
falsify Thm 7.12, and that requires rung 3 with a proof, not a tolerance.

## 9. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C6 calibrator`. Six sections.
Sign off **CONFORMANT**.
