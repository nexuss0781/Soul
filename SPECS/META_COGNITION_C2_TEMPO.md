# Prompt — C2 Tempo Estimator (stage 2)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you; its §2 ladder
is how you handle difficulty.

---

You are the agent for **C2, the Tempo Estimator**. C2 owns the single most
consequential number in the engine: `λ`, the rate at which evidence is admitted at
all.

**Depends on C1.** Do not start until `src/meta_cognition/types.rs` and
`LogBelief` are on `main`.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.2** — your specification
3. `Engineering.md` **§9.1** — why there is no slew limit
4. `Papers.md` §2 — Thm 2.9, Thm 2.13, Cor 2.10, Prop 2.12, Thm 2.14, Rem 2.15, Cor 2.16
5. `instruments/SPEC_02_TEMPO.py` — the executable form. Run it:

```sh
python3 meta_cognition/Verifications/instruments/SPEC_02_TEMPO.py
```

## 2. Paths

```
src/meta_cognition/tempo.rs              (create)
tests/meta_cognition_c2_tempo.rs         (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Thm 2.9 | The tempo **is** the Riccati gain: `K* = s/(s+r)`, `s = ½(q + √(q²+4qr))` |
| Thm 2.13 | `K*` is the unique minimiser of `V(K)` — the tempo is *identified* |
| Prop 2.12 | `q/r` is **not** identifiable from frozen-gain residuals — do not try |
| Thm 2.14 | The `T`-step modulus is multiplicative: `∏(1−λ_t) = (1−λ̄_T)^T` |
| Cor 2.16 | `λ̄_T = λ* + O(T^{−1/2})` |

## 4. Interface

```rust
pub struct TempoEstimator { /* q_hat, r_hat, lambda, log_modulus, n_epochs */ }

impl TempoEstimator {
    /// Reference design point -> identified tempo. O(1), no iteration.
    pub fn lambda_star(q: f64, r: f64) -> Result<f64, MetaError>;

    /// Production path.
    pub fn update(&mut self, q_hat: f64, r_hat: f64) -> Result<f64, MetaError>;

    /// Thm 2.14: accumulate ln_1p(-lambda). NEVER modulus *= (1-lambda).
    pub fn observe_tempo(&mut self, lambda: f64) -> Result<(), MetaError>;

    pub fn effective_tempo(&self) -> f64;      // 1 - exp(log_modulus / T)
    pub fn log_modulus(&self) -> f64;
    pub fn lambda(&self) -> f64;

    /// Prop 2.12's legitimate route: the K whose lag-1 residual AC is smallest.
    pub fn estimate_from_residuals(resid: &[f64]) -> Result<(f64, f64), MetaError>;
}
```

## 5. Implementation — five requirements

1. **Production is the closed form.** `s = 0.5*(q + (q*q + 4.0*q*r).sqrt())`,
   `lambda = s/(s + r)`. `O(1)`, no iteration, no tuning.

2. **The minimiser is an audit path.** Expose `lambda_via_argmin(q, r)` for G2.1
   only. Thm 2.13 justifies the closed form and cross-checks it; the engine must
   never run a minimiser in the loop.

3. **`r̂` from residual variance; `q̂` from residual *whiteness*.**
   `argmin_K |AC₁(residuals)|` recovers `K*` to ±0.002 across six regimes.
   Inverting `ρ₁ = −r/(q+2r)` directly is badly conditioned and mislabels the
   ratio — Prop 2.12 forbids it. Implement the whiteness route.

4. **No slew limit.** Do not write `lambda + clip(target − lambda, ±δ)`.
   Thm 2.14 shows the modulus is multiplicative, so no invariant anywhere refers
   to `|λ_{t+1} − λ_t|`; a slew limit protects nothing and is a fourth knob.

5. **Log-space accumulation, refusal-grade.** `log_modulus += (-lambda).ln_1p()`.
   The product form **underflows**: at `T = 4000, λ ≈ 0.4` it hits `0.0` and
   reports `λ̄ = 1` (total credulity) where the truth is `0.378`. Do not expose a
   product-form API at all.

## 6. Refusals

| Variant | Condition |
|---|---|
| `BadDesignPoint` | `q < 0`, `r ≤ 0`, or either non-finite |
| `NonFinite` | `log_modulus` becomes non-finite |
| `BadTempo` | `λ ∉ [0,1]` passed to `observe_tempo` |
| `InsufficientResiduals` | fewer than 32 samples for the whiteness estimate |

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G2.1** | closed form vs numerical argmin of `V(K)`, `q/r ∈ [1e-6, 1e2]` | `≤ 1e-7`, same minimiser |
| **G2.2** | Riccati iteration attracts from 100 random `P₀` | `≤ 1e-12` |
| **G2.3** | `K* ~ √(q/r)` as `q/r → 0` | `\|K*/√(q/r) − 1\| ≤ 5e-2` for `q/r ≤ 1e-2` |
| **G2.4** | whiteness criterion recovers `K*` | `±0.002` across six regimes |
| **G2.5** | modulus identity `∏(1−λ_t) = (1−λ̄_T)^T`, 5000 adapted sequences | `≤ 1e-14` relative |
| **G2.6** | floor invariant unbroken over 3000 arbitrary tempo paths | never breached |
| **G2.7** | at `T = 4000, λ ≈ 0.4`: log-space gives `0.378`, product gives `1.0` | both asserted; product form not exposed |
| **G2.8** | `λ* = 0.095125` at the reference `(q, r)` | `≤ 1e-6` |
| **G2.9** | `effective_tempo ∈ [min λ_t, max λ_t]` | always |
| **G2.10** | all four `Err` variants reachable | each triggered |

**G2.6 is not testing your code.** It tests that the *absence* of a slew limit is
safe — the entire content of §9.1. If it fails, that is a genuine finding about the
mathematics: go to ladder rung 3 and prove it, do not delete the test.

**G2.7 is the trap.** The product form passes at `T = 100` and fails at `T = 4000`.
Write the test at the large `T`.

## 8. If a gate item will not pass

`HARNESS.md` §2. The likely C2 failure is G2.4: the whiteness estimate is sensitive
to the search grid. If `±0.002` is missed, the fix is a finer bracket or a
parabolic refine on the AC₁ minimum — **not** a wider tolerance. If a genuinely
better estimator exists that meets all five rung-2 conditions, ship it and prove
it; that is an upgrade, not a deviation.

## 9. Pre-PR

Complete `HARNESS.md` §4. PR title `feat(meta-cognition): C2 tempo estimator`.
Six sections. Sign off **CONFORMANT**.
