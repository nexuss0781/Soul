# Prompt — C7 Teacher Interface (stage 5 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C7, the Teacher Interface**. C7 is **layer 3 —
calibration**, and it owns the boundary between the engine and the thing that
supplies ground truth. The teacher does not exist yet; C7's job is to specify
precisely what it must provide.

You are stage 5, blocked on C1 and C5.

Base: `main`. PR title `feat(meta-cognition): C7 teacher interface`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.8**.
3. `Papers.md` §7 — Thm 7.2 (necessity and exactly how many bits), Thm 7.3
   (calibration certificate), Thm 7.4 (reinforcement), Cor 7.6 (the five levers).
4. `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` checks `FA9.1`, `FA9.2`, `FA9.3`.

## What you own

```
src/meta_cognition/teacher.rs      (NEW)
tests/meta_cognition_c7_teacher.rs (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Thm 7.2 | The teacher is **necessary**, and the number of bits it must supply is `H(a*\|o)` |
| Thm 7.3 | Certificate: the teacher error rate is bounded with Hoeffding half-width `√(log(1/δ)/2n)` |
| Thm 7.4 | Reinforcement: `τ` is identified **only** from teacher labels |
| Cor 7.6 | The five levers — "this exhausts the interface" |

## Interface — five fields and nothing else

```rust
/// Cor 7.6: this exhausts the interface. Adding a sixth field requires a
/// theorem, not a use case.
pub struct TeacherRecord {
    pub z: bool,                   // agreement indicator  -> C6 likelihood, C9 truth
    pub e: f64,                    // teacher error rate, with Hoeffding half-width
    pub n: u64,                    // calibration sample size
    pub timing: Timestamp,         // when the correction arrived -> C5 change point
    pub supplies_confidence: bool, // whether tau feedback is available -> C6 activation
}

impl TeacherRecord {
    pub fn validate(&self) -> Result<(), MetaError>;
    /// Thm 7.3: the certificate half-width. Computed from n, never passed in.
    pub fn half_width(&self, delta: f64) -> f64;
}

/// Thm 7.2: the bits the engine requires from its teacher. A published
/// requirement, not an internal estimate.
pub fn bits_required(channel_quality: f64) -> Result<f64, MetaError>;
```

## Implementation specification

1. **`supplies_confidence` is mandatory and must be checked at construction.** A
   teacher that supplies labels but no confidence feedback leaves `τ = 1`, and by
   Thm 7.4(iii) the engine then spends effort almost always. The interface makes
   the deficit **visible at construction** instead of discovered later as wasted
   effort. If it is `false`, `validate` returns `Err(MetaError::NoConfidenceFeedback)`
   unless the caller explicitly opts into the default-`τ` mode — and that opt-in is
   recorded as a flag, not a silence.

2. **`half_width` is computed, never accepted.** `√(ln(1/δ)/(2n))` from `n`. A
   caller-supplied half-width is a caller-supplied guarantee, which is precisely
   what Thm 7.3 does not permit. Return `Err(MetaError::InsufficientSamples)` below
   the `n` floor at which the Hoeffding bound is meaningful.

3. **`bits_required` is a published quantity.** `H(a*|o)` — measured `0.4688` bits
   at channel quality `0.9`, against `H(S) = 1` bit and `H(S|o) = 0.4688`. This is
   the engine telling its teacher what it must supply *before* the teacher exists.
   Treat it as an output of the component, in the telemetry, not as documentation.

4. **Validate `e`.** `0 ≤ e ≤ 1`; `e = 0` is legal (a perfect teacher) and `e = 1`
   is legal (an anti-teacher, which carries information) but both must be
   representable. Reject `e` outside `[0,1]` and non-finite values.

5. **`timing` is a `Timestamp`, monotone in the stream.** C5 consumes it as a change
   point; a non-monotone timestamp is a detector fault, so reject it with
   `Err(MetaError::BadTiming)`.

6. **Do not model the teacher's internals.** C7 is a record plus a certificate. If
   you find yourself writing a teacher policy, a curriculum, or a difficulty
   schedule, stop: none of that is in Thm 7.2–7.4, and each one is a fourth knob.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G7.1** | `H(a*\|o)` at channel quality `0.9` | `0.4688` to `1e-4`; and `bits_required` is monotone in quality |
| **G7.2** | `H(a*\|o) = 0` iff the channel is deterministic | `≤ 1e-12` at quality `1.0` |
| **G7.3** | certificate half-widths at `n = 10², 10³, 10⁴` | scales as `n^{−1/2}`: `0.1224, 0.0387, 0.0122` |
| **G7.4** | posterior-mean teacher error estimate vs truth at `n = 4000` | error `≤ 2e-4` |
| **G7.5** | `supplies_confidence = false` | `Err` unless the default-`τ` opt-in flag is set; both paths tested |
| **G7.6** | a sixth field is rejected | the struct is exhaustive; a `compile_fail` doctest showing construction with an extra field fails |
| **G7.7** | bad inputs | `e = 1.5`, `e = NaN`, non-monotone `timing` all return distinct errors |

G7.6 is the form of Cor 7.6 in code. "This exhausts the interface" is a theorem, so
it belongs in the type system where a reviewer can see it.

## What is deliberately absent

No teacher policy. No curriculum. No difficulty schedule. No caller-supplied
half-width. No silent default-`τ`. State all five.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
