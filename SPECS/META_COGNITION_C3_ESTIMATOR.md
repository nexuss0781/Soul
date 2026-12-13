# Prompt — C3 Saturating Estimator (stage 4)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C3, the Saturating Estimator**. C3 owns the robust
location estimate and the saturating scale that lets the estimator survive heavy
tails.

**Depends on C1.** C2, C4, C5 and C3b run in parallel with you and own other paths.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.3** — your specification
3. `Papers.md` §5 — Def 5.1, Thm 5.2, 5.3, 5.4; §8 Prop 8.4
4. `instruments/FINAL_AUDIT.py` checks `FA3.1`, `FA3.2`

```sh
python3 meta_cognition/Verifications/instruments/FINAL_AUDIT.py
```

## 2. Paths

```
src/meta_cognition/estimator.rs          (create)
tests/meta_cognition_c3_estimator.rs     (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Def 5.1 | The `ψ`-estimator: solve `Σ_i ψ(a(z_i − m̂)) = 0` |
| Thm 5.2 | Deviation control under heavy tails: violation `≤ 2δ` at `δ` contamination |
| Thm 5.3 | The rate ladder |
| Thm 5.4 | Sample complexity |
| Prop 8.4 | The saturation trade: clean-evidence premium against corruption defence |

## 4. Interface

```rust
pub struct SaturatingEstimator { /* a, b, eps, max_iter */ }

pub struct Estimate {
    pub location: f64,
    pub scale: f64,        // saturating, NOT a sample variance
    pub half_width: f64,
    pub iterations: u32,
}

impl SaturatingEstimator {
    /// Canonical psi = b*ln(1 + x/b + x^2) at b = 1/2, by BISECTION.
    pub fn fit(&self, samples: &[f64]) -> Result<Estimate, MetaError>;
    /// Prop 8.4: a = sqrt(2 ln(1/alpha)) ~ 2.
    pub fn scale_for(alpha: f64) -> f64;
    /// The premium/defence pair, reported rather than hidden.
    pub fn trade_report(&self) -> TradeReport;
}
```

## 5. Implementation — five requirements

1. **Bisection, not Newton.** `ψ(x) = b·ln(1 + x/b + x²)` at `b = ½` is monotone,
   so the estimating function is monotone and a bracket is guaranteed. Bisection is
   unconditionally convergent; Newton can leave the bracket on heavy tails. The
   guarantee is over the *root*, so this is the only conforming choice.
   Contract `O(n log(1/ε))`.

2. **The scale must saturate too — this is the item most likely to be got wrong.**
   With a data-driven *variance* proxy on `Pareto(2.5)` the certificate was
   violated in **≈99%** of runs; with the true variance, **0.00%**. So pair `m̂`
   with a **saturating scale estimate**, never `s²`. If you cannot produce one,
   return `Err(ScaleUnavailable)` rather than substituting a sample variance.

3. **Scale calibration.** `a ≈ √(2 ln(1/α)) ≈ 2`. Expose the resulting
   **premium/defence pair** as data: premium `≤ 0.5 pp` clean, defence `> 40 pp`
   corrupt. This is the one place the paper trades rather than wins; report it.

4. **`n` validity.** Below the variance-estimate validity floor return
   `Err(InsufficientSamples)`. Do not emit a half-width you cannot justify.

5. **Report iterations.** The bisection count is telemetry: evidence that the
   contract is `O(log(1/ε))` per solve and not accidentally linear.

## 6. Refusals

`InsufficientSamples` · `ScaleUnavailable` · `BracketFailure` (ψ has the same sign
at both bracket ends) · `NonFinite` (any sample non-finite) · `BadAlpha`.

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G3.1** | violation rate at 2% contamination, `n=800`, `δ=0.05` | `≤ 2δ`; reference `0.0027` |
| **G3.2** | bounded influence: append a `1e6`-scale outlier | bounded; reference `≤ 0.2666` |
| **G3.3** | breakdown at contamination 5/10/20/40% | monotone decreasing coverage (`99.0/94.8/74.0/49.0%` shape) |
| **G3.4** | saturating scale on `Pareto(2.5)` | violation `≤ 2δ`; **and** a sample-variance variant violates `>90%` of runs — assert both |
| **G3.5** | bisection always brackets and converges, 500 random starts | iterations `≤ 200` |
| **G3.6** | `a = √(2 ln(1/α))`, `α ∈ {0.01,0.05,0.1}` | `≤ 1e-12` |
| **G3.7** | `trade_report` premium and defence reproduce Prop 8.4 | `≤ 1e-3` |
| **G3.8** | iteration count grows as `log(1/ε)`, not linearly | doubling precision adds a fixed count |
| **G3.9** | all five `Err` variants reachable | each triggered |

**G3.4's second half is a negative test.** It asserts the *wrong* design fails.
Keep it: it is the only evidence that your scale choice was necessary rather than
merely sufficient.

**G3.8 is a counted check, not a timer.** One extra bisection step per halving of
tolerance, no more.

## 8. If a gate item will not pass

`HARNESS.md` §2. The likely failure is G3.1 or G3.4, both of which point at the
**scale**, not the location. If the certificate is violated, the scale is not
saturating — check that it is computed from the same `ψ`-criterion and not from a
second-moment estimate.

## 9. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C3 saturating estimator`. Six
sections. Sign off **CONFORMANT**.
