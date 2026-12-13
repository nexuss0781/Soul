# Prompt — C4 Alarm, the e-process (stage 3, parallel with C5)

Paste this whole file. `SPECS/META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C4, the Alarm**. C4 decides whether a change has happened
at all, at a false-alarm rate that must hold at **every** horizon with **no**
correction term.

**Depends on C1.** C5 runs in parallel; you share the residual stream but not paths.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `SPECS/META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.5** — your specification
3. `Papers.md` §6 — Def 6.1, Thm 6.2, Prop 6.6
4. `instruments/FINAL_AUDIT.py` checks `FA4.1`, `FA4.2`. Run it.

## 2. Paths

```
src/meta_cognition/alarm.rs          (create)
tests/meta_cognition_c4_alarm.rs     (create)
src/meta_cognition/mod.rs            (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Def 6.1 | `E_t = exp(λ Σ(g_s − c) − ½λ²s²t)` |
| **Thm 6.2** | Ville: `P(sup_t E_t ≥ 1/α) ≤ α` at **every** horizon, no alpha-spending |
| Prop 6.6 | Watch **residuals**, never errors |

## 4. Interface

```rust
pub struct EProcess { /* log_e, alpha, lambda, c, s2 */ }

impl EProcess {
    pub fn new(alpha: f64, lambda: f64, c: f64, s2: f64) -> Result<Self, MetaError>;
    /// O(1). Carries log E_t, never E_t.
    pub fn observe(&mut self, residual: f64) -> Result<(), MetaError>;
    pub fn log_statistic(&self) -> f64;
    pub fn alarmed(&self) -> bool;            // log E_t >= -ln(alpha)
    pub fn consumed_level(&self) -> f64;
}
```

## 5. Implementation — five requirements

1. **`O(1)` per sample.** Alarm at the first `t` with `log E_t ≥ −ln α`.

2. **Carry `log E_t`, never `E_t`.** `E_t` overflows `f64` after ~709 positive-drift
   accumulations. Without log space the alarm fires spuriously **at the overflow
   point** — indistinguishable in telemetry from a real one.

3. **Refuse on non-finite; never reset.** A reset is a silent claim that no
   evidence has accumulated, and it re-arms the detector without anyone deciding.
   Return `Err(MetaError::NonFinite)`.

4. **Residual stream only.** The measured consequence of getting this wrong: a GLR
   at `h = 10` on the **error** stream fires at `t = 30` on a healthy slow learner,
   because the error rate has a monotone transient mean. Same detector on
   **residuals** stays silent for 1500 epochs across two regime switches (best
   statistic `6.97 < 12`).

5. **Validate.** `α ∈ (0,1)`, `s² ≥ 0`, `λ ≥ 0`. `s² = 0` is a noiseless channel
   whose normalisation is undefined: `Err(BadVariance)`.

## 6. Refusals

`BadAlpha` (`α ∉ (0,1)` or NaN) · `BadVariance` (`s² ≤ 0` or non-finite) ·
`BadTempo` (`λ < 0` or NaN) · `NonFinite` (statistic becomes non-finite).

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G4.1** | false-alarm rate under `H₀`, 3000 runs × 3000 steps | `≤ α`; reference `0.0440 ≤ 0.05` |
| **G4.2** | **opportunistic repeated testing** across `λ ∈ {0.05, 0.2, 0.5}` | max empirical `≤ α`; reference `0.0450` |
| **G4.3** | detection delay for shift `δ` follows `δ²·delay ≈ 16` | `δ=0.5→≈64`, `1.0→16`, `2.0→4`, each `±25%` |
| **G4.4** | 5000 positive-drift epochs in log space survive | finite; the direct-`E_t` variant overflows to `inf` — assert both |
| **G4.5** | error-stream vs residual-stream on a healthy slow learner | error alarms by `t=30`; residual silent past `1500` — assert both |
| **G4.6** | non-finite statistic returns `Err`, does not reset | `Ok` state unchanged after the error |
| **G4.7** | all four `Err` variants reachable | each triggered |

**G4.2 is not optional.** A Ville bound tested **once** is not evidence of
anytime-validity; the bound's content is that *optional stopping is allowed*.
Test it as an adversary would: re-test at many levels and keep the maximum.

**G4.5 is a negative test.** Both halves are required.

## 8. If a gate item will not pass

`HARNESS.md` §2. The likely failure is G4.1 marginally above `α` from too few
runs — that is sampling noise, and the fix is **more runs**, never a larger `α`.
G4.3 misses usually mean the drift term is `λ(g−c)` rather than `λ(g−c) − ½λ²s²`;
check the second-order term is applied per step, not once.

## 9. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C4 alarm e-process`. Six sections.
Sign off **CONFORMANT**.
