# Prompt — C4 Alarm, the e-process (stage 3 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C4, the Alarm**. C4 is **layer 2 — monitoring**, and it is
the component that decides whether a change has happened at all, at a false-alarm
rate that must hold at *every* horizon with *no* correction term.

You are stage 3, blocked on C1. C5 runs in parallel with you and shares the
residual stream but not your paths.

Base: `main`. PR title `feat(meta-cognition): C4 alarm e-process`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.5** — your specification.
3. `Papers.md` §6 — Def 6.1, Thm 6.2, and Prop 6.6 (which stream you watch).
4. `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` checks `FA4.1`, `FA4.2`.

## What you own

```
src/meta_cognition/alarm.rs      (NEW)
tests/meta_cognition_c4_alarm.rs (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Def 6.1 | The e-process statistic |
| Thm 6.2 | Ville: `P(sup_t E_t ≥ 1/α) ≤ α` for **every** horizon, with no alpha-spending |
| Prop 6.6 | Watch **residuals**, never errors |

## Interface

```rust
pub struct EProcess { /* log_e, alpha, lambda, c, s2 */ }

impl EProcess {
    pub fn new(alpha: f64, lambda: f64, c: f64, s2: f64) -> Result<Self, MetaError>;

    /// O(1). Carries log E_t, never E_t.
    pub fn observe(&mut self, residual: f64) -> Result<(), MetaError>;

    pub fn log_statistic(&self) -> f64;
    /// Alarm fires when log E_t >= -ln(alpha).
    pub fn alarmed(&self) -> bool;

    /// Telemetry: the level actually consumed so far.
    pub fn consumed_level(&self) -> f64;
}
```

## Implementation specification

1. **The statistic.** `E_t = exp(λ Σ(g_s − c) − ½λ²s²t)`; alarm at the first `t`
   with `E_t ≥ 1/α`. `O(1)` per sample. Ville then gives false-alarm probability
   `≤ α` at every horizon **with no correction** — which is the whole reason the
   engine needs no alpha-spending schedule and no Bonferroni factor.

2. **Carry `log E_t`, never `E_t`.** `E_t` overflows `f64` after roughly 709
   accumulations of a positive drift. The alarm test becomes `log E_t ≥ −ln α`.
   Without this the alarm fires spuriously *at the overflow point* — a false alarm
   caused by the number representation, indistinguishable in the telemetry from a
   real one.

3. **Refuse on non-finite.** If `log E_t` becomes non-finite, return
   `Err(MetaError::NonFinite)`. Do not reset the statistic to zero: a reset is a
   silent claim that no evidence has accumulated, and it re-arms the detector
   without anyone deciding to.

4. **Watch the residual stream only** (Prop 6.6). Accept a residual, not an error.
   Measured consequence of getting this wrong: a GLR at `h = 10` on the **error**
   stream fires at `t = 30` on a healthy slow learner, because the error rate has a
   monotone transient mean. The same detector on the **residual** stream stays
   silent for 1500 epochs across two regime switches (best statistic `6.97 < 12`).

5. **Validate inputs.** `α ∈ (0,1)`, `s² ≥ 0`, `λ ≥ 0`. `s² = 0` is a degenerate
   noiseless channel; return `Err(MetaError::BadVariance)` because the statistic's
   normalisation is undefined.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G4.1** | empirical false-alarm rate under `H₀`, 3000 runs × 3000 steps | `≤ α`; reference `0.0440 ≤ 0.05` |
| **G4.2** | **opportunistic repeated testing** across `λ ∈ {0.05, 0.2, 0.5}` | max empirical `≤ α`; reference `0.0450` |
| **G4.3** | detection delay for a shift of size `δ` | follows the `δ²·delay ≈ 16` law; `δ=0.5→≈64`, `1.0→16`, `2.0→4` |
| **G4.4** | log-space survival at 5000 positive-drift epochs | finite; the direct-`E_t` variant overflows to `inf` — assert both |
| **G4.5** | error-stream vs residual-stream on a healthy slow learner | error-stream alarms by `t = 30`; residual-stream silent past 1500 — assert both |
| **G4.6** | non-finite statistic | returns `Err`, does not reset |

G4.2 is not optional. A Ville bound tested **once** is not evidence of
anytime-validity; the bound's content is that *optional stopping* is allowed. Test
it the way an adversary would: re-test at many levels and keep the maximum.

G4.5 is a **negative test**. Keep both halves.

## What is deliberately absent

No alpha-spending schedule. No Bonferroni factor. No reset-on-overflow. No linear
statistic. State all four.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
