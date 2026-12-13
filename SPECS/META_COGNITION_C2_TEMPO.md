# Prompt — C2 Tempo Estimator (stage 2 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C2, the Tempo Estimator**, of the meta-cognition engine.
C2 is **layer 1 — core state**, and it owns the single most consequential number in
the system: `λ`, the tempo at which evidence is admitted at all.

You are stage 2, blocked only on C1. Do not start until C1's `LogBelief` and
`LogEvidence` are on `main`.

Base: `main`. PR title `feat(meta-cognition): C2 tempo estimator`. Do not merge.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.2** — your specification.
3. `meta_cognition/Verifications/Engineering.md` **§9.1** — why there is no slew limit.
4. `Papers.md` §2 — Thm 2.9, Thm 2.13, Cor 2.10, Prop 2.12, Thm 2.14, Rem 2.15, Cor 2.16.
5. `meta_cognition/Verifications/instruments/SPEC_02_TEMPO.py` — the executable form.

## What you own

```
src/meta_cognition/tempo.rs          (NEW)
tests/meta_cognition_c2_tempo.rs     (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Thm 2.9 | The tempo **is** the Riccati gain: `K* = s/(s+r)`, `s = ½(q + √(q²+4qr))` |
| Thm 2.13 | `K*` is the unique minimiser of `V(K) = ((1−K)²q + K²r)/(1 − (1−K)²)` — the tempo is *identified* |
| Prop 2.12 | `q/r` is **not** identifiable from residuals of a frozen-gain filter — so do not try |
| Thm 2.14 | The `T`-step modulus is multiplicative: `∏(1−λ_t) = (1−λ̄_T)^T` |
| Cor 2.16 | `λ̄_T = λ* + O(T^{−1/2})` |

## Interface

```rust
pub struct TempoEstimator { /* q_hat, r_hat, lambda, log_modulus, n_epochs */ }

impl TempoEstimator {
    /// Reference design point (q, r) -> the identified tempo. O(1), no iteration.
    pub fn lambda_star(q: f64, r: f64) -> Result<f64, MetaError>;

    /// Production path: recompute from the current estimates.
    pub fn update(&mut self, q_hat: f64, r_hat: f64) -> Result<f64, MetaError>;

    /// Thm 2.14: accumulate log1p(-lambda). NOT modulus *= (1-lambda).
    pub fn observe_tempo(&mut self, lambda: f64) -> Result<(), MetaError>;

    /// The effective tempo over the run: 1 - exp(log_modulus / T).
    pub fn effective_tempo(&self) -> f64;

    pub fn log_modulus(&self) -> f64;
    pub fn lambda(&self) -> f64;

    /// Whiteness criterion (Prop 2.12's legitimate route): the K whose
    /// lag-1 residual autocorrelation is smallest.
    pub fn estimate_from_residuals(resid: &[f64]) -> Result<(f64, f64), MetaError>;
}
```

## Implementation specification

1. **Production path is the closed form**, `O(1)`, no iteration, no tuning:
   `s = 0.5*(q + (q*q + 4.0*q*r).sqrt())`, `lambda = s/(s + r)`.

2. **The numerical minimiser is an audit path, not the production path.** Provide
   `lambda_star_via_argmin(q, r)` behind a `#[cfg(test)]` or a `pub` audit
   function whose only purpose is G2.1. Thm 2.13's role is to *justify* the closed
   form and to be a cross-check; the engine must never run a minimiser in the loop.

3. **Estimate `r̂` from the residual variance at the current gain.** Legitimate,
   since the residual variance depends on both `r` and `K`.

4. **Estimate `q̂` from the residual's *whiteness* defect, not its variance.**
   Prop 2.12 forbids the direct route: inverting `ρ₁ = −r/(q+2r)` is badly
   conditioned and mislabels the ratio. The working route is
   `argmin_K |AC₁(residuals)|`, measured to recover `K*` to ±0.002 across six
   regimes. Implement `estimate_from_residuals` this way.

5. **There is no slew limit, and this is a theorem, not a preference.** Do not
   write `lambda = lambda + clip(target − lambda, ±δ)`. `Thm 2.14` shows the
   modulus is *multiplicative*: for any adapted sequence,
   `∏(1−λ_t) = (1−λ̄_T)^T`, so Thm 2.5 holds verbatim with `λ̄_T` in place of `λ`.
   No invariant anywhere refers to `|λ_{t+1} − λ_t|`, so a slew limit protects
   nothing and would be a fourth knob the mathematics does not authorise.

6. **Accumulate the effective tempo in log space. This is refusal-grade.**
   `log_modulus += (-lambda).ln_1p()`, then `λ̄ = 1 − exp(log_modulus / T)`.
   The naive product **underflows**: at `T = 4000`, `λ ≈ 0.4`, the product hits `0`
   in `f64` and the formula reports `λ̄ = 1` — total credulity — where the truth is
   `0.378`. An error of `0.62` in the tempo is a factor `e^{0.62T}` in the implied
   modulus. Refuse the product path outright: if `log_modulus` is non-finite,
   return `Err(MetaError::NonFinite)`, and do not offer a product-form API at all.

7. **Bounds.** `q ≥ 0`, `r > 0`. `r = 0` is a division by zero in a system with no
   noise; return `Err(MetaError::BadDesignPoint)`. `q = 0` is legal (`λ* = 0`,
   no adaptation).

## Gate

| # | Assertion | Required |
|---|---|---|
| **G2.1** | closed form vs numerical argmin of `V(K)` over `q/r ∈ [1e-6, 1e2]` | `≤ 1e-7`; argmin agrees on the minimiser |
| **G2.2** | `K*` attracts from every `P₀` under Riccati iteration | monotone to `1e-12` from 100 random `P₀` |
| **G2.3** | asymptotic law `K* ~ √(q/r)` as `q/r → 0` | `\|K*/√(q/r) − 1\| ≤ 5e-2` for `q/r ≤ 1e-2` |
| **G2.4** | whiteness criterion recovers `K*` | `±0.002` across six regimes, and it beats direct `ρ₁` inversion |
| **G2.5** | modulus identity `∏(1−λ_t) = (1−λ̄_T)^T` | `≤ 1e-14` relative over 5000 random adapted sequences |
| **G2.6** | floor invariant unbroken over 3000 arbitrary tempo paths (any `λ_t ∈ [0,1]`) | never breached — this is the slew-limit proof |
| **G2.7** | log-space accumulation at `T = 4000, λ ≈ 0.4` | gives `0.378`; the product form gives exactly `1.0` — assert both, then assert the product form is not exposed |
| **G2.8** | `λ* = 0.095125` at the reference `(q, r)` | `≤ 1e-6` |
| **G2.9** | `effective_tempo` lies in `[min λ_t, max λ_t]` | always |

G2.6 is the important one. It is not testing your code; it is testing that the
*absence* of a slew limit is safe, which is the whole content of §9.1. If it ever
fails, the paper is wrong, not the test.

## What is deliberately absent

No slew limit. No clipped update. No product-form accumulator. No gain
scheduling. No learning rate. State all four in the PR body.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
