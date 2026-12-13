# Prompt — C3 Saturating Estimator (stage 4 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C3, the Saturating Estimator**. C3 is **layer 1 — core
state**, and it owns the robust location estimate and the saturating scale that
makes the estimator survive heavy tails.

You are stage 4, blocked only on C1. Stage 3 (C4/C5) and stage 7 (C3b) are
running in parallel with you and own different paths — do not read or edit them.

Base: `main`. PR title `feat(meta-cognition): C3 saturating estimator`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.3** — your specification.
3. `Papers.md` §5 — Def 5.1, Thm 5.2, Thm 5.3, Thm 5.4; and §8 Prop 8.4.
4. `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` checks `FA3.1`, `FA3.2` — the
   executable statements.

## What you own

```
src/meta_cognition/estimator.rs      (NEW)
tests/meta_cognition_c3_estimator.rs (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Def 5.1 | The `ψ`-estimator: solve `Σ_i ψ(a(z_i − m̂)) = 0` |
| Thm 5.2 | Deviation control under heavy tails: violation rate `≤ 2δ` at `δ` contamination |
| Thm 5.3 | The rate ladder — how the certificate tightens with `n` |
| Thm 5.4 | Sample complexity |
| Prop 8.4 | The saturation trade: a clean-evidence premium in exchange for corruption defence |

## Interface

```rust
pub struct SaturatingEstimator { /* a, b, eps, max_iter */ }

pub struct Estimate {
    pub location: f64,
    pub scale: f64,          // saturating, NOT a sample variance
    pub half_width: f64,     // the certificate
    pub iterations: u32,
}

impl SaturatingEstimator {
    /// Canonical psi = b*ln(1 + x/b + x^2) at b = 1/2, by BISECTION.
    pub fn fit(&self, samples: &[f64]) -> Result<Estimate, MetaError>;

    /// Prop 8.4's calibrated rule: a = sqrt(2 ln(1/alpha)) ~ 2.
    pub fn scale_for(alpha: f64) -> f64;

    /// The premium/defence pair, reported rather than hidden (Prop 8.4).
    pub fn trade_report(&self) -> TradeReport;
}
```

## Implementation specification

1. **Use bisection, not Newton.** The canonical `ψ(x) = b·ln(1 + x/b + x²)` at
   `b = ½` is monotone, so the estimating function is monotone and a bracket is
   guaranteed. Bisection is unconditionally convergent; Newton can leave the
   bracket on heavy tails. The paper's guarantee is over the *root*, so an
   unconditionally convergent method is the only conforming choice. Contract
   `O(n log(1/ε))`. Measured reference: `1.04 / 4.41 / 119.8` ms at
   `n = 10³ / 10⁴ / 10⁵`.

2. **The scale estimate must be saturating too.** This is a derived requirement and
   it is the thing most likely to be got wrong. With a data-driven *variance*
   proxy on `Pareto(2.5)`, the certificate was violated in ≈99% of runs; with the
   true variance, `0.00%`. So pair `m̂` with a **saturating scale estimate**, never
   a sample variance. If you cannot produce a saturating scale, return
   `Err(MetaError::ScaleUnavailable)` rather than substituting `s²`.

3. **Scale calibration.** `a ≈ √(2 ln(1/α)) ≈ 2` (Prop 8.4). Expose the resulting
   **premium/defence pair** as data. This is the one place the paper trades rather
   than wins, and the engine reports it: premium `≤ 0.5 pp` when clean, defence
   `> 40 pp` when corrupt. Do not hide the premium.

4. **`n` validity.** The certificate requires `n` above the variance-estimate
   validity floor. Below it return `Err(MetaError::InsufficientSamples)`; do not
   emit a half-width you cannot justify.

5. **Report iterations.** The bisection count is telemetry: it is the evidence that
   the contract is `O(log(1/ε))` per solve and not accidentally linear.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G3.1** | violation rate at 2% contamination, `n = 800`, `δ = 0.05` | `≤ 2δ`; reference measurement `0.0027` |
| **G3.2** | bounded influence: append a `1e6`-scale outlier | estimate moves by a bounded amount; reference `≤ 0.2666` |
| **G3.3** | breakdown curve at contamination `5/10/20/40%` | monotonically decreasing coverage (`99.0/94.8/74.0/49.0%` shape) — the breakdown is *visible*, not hidden |
| **G3.4** | saturating scale on `Pareto(2.5)` | certificate violation rate `≤ 2δ`; and a sample-variance variant violates in `>90%` of runs — assert both |
| **G3.5** | bisection always brackets and converges | from 500 random starts, iteration count `≤ 200` |
| **G3.6** | `a` matches `√(2 ln(1/α))` | `≤ 1e-12` for `α ∈ {0.01, 0.05, 0.1}` |
| **G3.7** | `trade_report` premium and defence | reproduce the Prop 8.4 numbers to `1e-3` |

G3.4's second half is a **negative test**. It asserts that the wrong design fails.
Keep it: it is the only evidence that your scale choice was necessary rather than
merely sufficient.

## What is deliberately absent

No Newton refine step. No sample-variance fallback. No hidden premium. State all
three.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
