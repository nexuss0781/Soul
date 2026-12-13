# Prompt — C1 Belief Carrier (stage 1 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first;
it is your contract and §1 of it binds you.

---

You are the agent for **C1, the Belief Carrier**, of the meta-cognition engine in
the `Soul` repository. C1 is **layer 1 — core state**, and it is the component every
other component is downstream of. You are stage 1 of 8; nothing else can start
until your gate is green, so your correctness is load-bearing for ten agents.

Base: latest `main`. Branch: your arena branch. Open a PR titled
`feat(meta-cognition): C1 belief carrier`. Do not merge it.

## Read first, in this order

1. `SPECS/META_COGNITION_HARNESS.md` — the contract, the gate discipline, and §2
   which defines the two types you must write.
2. `meta_cognition/Verifications/Engineering.md` **§2.1** — your full
   specification. Read it twice; every numbered item in it is a gate item below.
3. `meta_cognition/Verifications/Engineering.md` **§1.1–§1.2** — D1–D5, and the two
   verified C++ failure demonstrations. They explain *why* your interface has the
   shape it has.
4. `meta_cognition/Verifications/Papers.md` **§2** and **§4** — Prop 2.2, Thm 2.5,
   Thm 2.6, Thm 4.2, Thm 4.3, Cor 4.4.
5. `meta_cognition/Verifications/instruments/SPEC_01_REQUIREMENTS.py` — the executable
   statements of these theorems. It is Python, but the assertions are the ones you
   must reproduce in Rust.

## What you own

```
src/meta_cognition/types.rs            (NEW — yours exclusively)
src/meta_cognition/belief.rs           (NEW)
src/meta_cognition/mod.rs              (add your module lines only)
tests/meta_cognition_c1_belief.rs      (NEW)
```

`src/meta_cognition/` does not exist yet: you create it. Register it in
`src/lib.rs` with exactly one added line, `pub mod meta_cognition;`, and say so in
your PR body. Nothing else in `src/lib.rs` changes.

## Theorems you discharge

| ID | Statement, in one line |
|---|---|
| Prop 2.2 | The tempered update is affine in log-coordinates: `l' = 𝒩((1−λ)l + λg)` |
| Thm 2.5 | `d_H(Φ_λ(π), Φ_λ(σ)) ≤ λ·d_H(π, σ)` with `d_H` the log-ratio range — **sharp**, ratio exactly `λ` |
| Thm 2.6 | Bounded influence: one epoch moves the belief by at most `λ·d_H`, independent of evidence size |
| Thm 4.2 | Conservation: `Σ_t TV_t = (T − (R_T − R_0))/2`, **exact at every step** |
| Thm 4.3 | Floor invariant: `D_t ≥ −G` for **every** adversarial evidence sequence |
| Cor 4.4 | Saturation is asymptotic: `D_t/G = 1 − (1−λ)^t < 1` for every finite `t` |

## Interface — the whole public surface

```rust
pub struct LogBelief<const K: usize> { /* private */ }

impl<const K: usize> LogBelief<K> {
    /// The only constructor. Enforces lse(l) == 0 to <= 1e-12, all finite.
    pub fn from_logits(raw: [f64; K]) -> Result<Self, MetaError>;

    /// Prop 2.2: l' = N((1-lam)l + lam*g). Fresh buffer is the precondition.
    pub fn temper(&mut self, evidence: &LogEvidence<K>, lambda: f64)
        -> Result<(), MetaError>;

    /// Thm 4.3: the saturating guard on the margin. Cannot be bypassed.
    pub fn margin(&self) -> f64;                 // D_t
    pub fn floor_ok(&self, g_max: f64) -> bool;  // D_t >= -g_max

    /// Thm 4.2: the conserved quantity, exposed read-only.
    pub fn revision_total(&self) -> f64;         // R_t

    /// Cor 4.4: true saturation is asymptotic; this reports the exact deficit.
    pub fn saturation_deficit(&self, g_max: f64) -> f64;  // G - D_t, always > 0

    /// Read access to the normalised coordinates (immutable borrow only).
    pub fn as_slice(&self) -> &[f64; K];
}
```

`LogEvidence<K>` is an immutable newtype over `[f64; K]`; you define it in
`types.rs`. It exists so that evidence and belief cannot be the same buffer.

## Implementation specification

1. **Temper into a fresh buffer.** Compute `z_i = (1−λ)·l_i + λ·g_i` for all `i`
   into scratch storage, *then* normalise `l ← 𝒩(z)`. The fresh buffer is not an
   optimisation detail: it is the precondition of Prop 2.2, because `𝒩` reads all
   `K` coordinates before writing any. The signature `(&mut self, &LogEvidence)`
   makes aliasing a borrow-checker error — that is the point of the type, and it is
   the single most important decision in this component.

2. **Normalise with the max shift.** `m = max z`; `l_i = z_i − (m + ln Σ exp(z_j − m))`.
   The shift is **mandatory**: without it `exp` overflows at `|z| > 709`, the
   belief becomes `NaN`, and Thm 2.5 is void. Test it at `|z| = 800` explicitly.

3. **`f64` everywhere, one float type.** No `f32` anywhere in the crate. Do not use
   `mul_add` unless you enable it per call site and record it in the PR body,
   because D1's tolerance is quantified against the specified evaluation order.

4. **Floor guard returns an error, never clamps.** If `|D| > g_max`, return
   `Err(MetaError::FloorViolated)`. Clamping is C3's job (§2.3 of Engineering.md);
   detection is yours. This separation is what makes Thm 4.3 auditable: the carrier
   proves the invariant held or reports that it did not.

5. **Conservation accounting.** Accumulate `R_t += log Z_t` where `Z_t = Σ_j exp(z_j − m)`.
   Expose `revision_total()`. `R` starts at **0 for a constructed belief** and only
   `temper` advances it. Use `ln_1p` where it applies; never form `1 − (1−λ)^t`
   directly for large `t` — compute `saturation_deficit` as `g_max·exp(t·ln_1p(−λ))`.

6. **Validate `lambda`.** `0.0 ≤ λ ≤ 1.0`; `Err(MetaError::BadTempo)` otherwise.
   `λ = 0` is legal and must be a no-op (identity); `λ = 1` is legal and must be
   exactly `𝒩(g)`.

## Refusals you must implement

| Error | Condition |
|---|---|
| `BadTempo` | `λ ∉ [0, 1]`, or `λ` is NaN |
| `FloorViolated` | post-temper `|D| > g_max` |
| `NonFinite` | any coordinate non-finite after temper (should be unreachable; assert it anyway) |
| `Unnormalised` | `from_logits` cannot reach `lse ≤ 1e-12` |

## Gate — the assertions that define "done"

Write each of these as a `#[test]` in `tests/meta_cognition_c1_belief.rs`, print
the measured value, and paste measured values into the PR body.

| # | Assertion | Required |
|---|---|---|
| **G1.1** | log-affinity residual of `l' = 𝒩((1−λ)l + λg)`, 2000 random `(K≤40, λ, l, g)` | `≤ 1e-9` relative |
| **G1.2** | constructor invariant: `lse(l) = 0` after `from_logits`, including wildly scaled inputs (`±1e3`) | `≤ 1e-12` absolute |
| **G1.3** | contraction ratio `d_H(Φ(π),Φ(σ)) / d_H(π,σ)` over 2000 trials | `= 1−λ` to `1e-12`, and **attained** (sup ratio `1.000000000`) |
| **G1.4** | bounded influence: one epoch moves the belief by at most `λ·d_H`, even for `‖g‖ = 1e6` | holds, no exception |
| **G1.5** | conservation `Σ_t TV_t = (T − ΔR)/2`, 300 epochs × 100 runs | `≤ 1e-12` |
| **G1.6** | floor invariant `D_t ≥ −g_max` under 1500 adversarial sequences × 800 epochs | never breached; `min(D_t + g_max) ≥ 0` |
| **G1.7** | saturation deficit in exact form: `deficit/(g_max·exp(t·ln_1p(−λ)))` at `t = 2000` | `= 1.0` to `1e-12`; and it is `> 0` for every `t` |
| **G1.8** | max-shift survives `|z| = 800` | result finite, no `NaN`; without the shift the test would fail |
| **G1.9** | `λ = 0` is the identity and `λ = 1` is exactly `𝒩(g)` | `≤ 1e-15` |
| **G1.10** | aliasing is a **compile error** | a `compile_fail` doctest demonstrating it |

**G1.10 is not a formality.** It is the empirical form of D2, and the `g++`
demonstration in Engineering.md §1.2 shows the alternative: an aliased C++ call
scored `0.84` L1/2 divergence with no warning. Your doctest is the proof that the
same call cannot be written here.

## Reporting

Your PR body must contain the six sections from `META_COGNITION_HARNESS.md` §4.
In section 5 ("what is deliberately absent") state: no slew limit, no clamping, no
`f32`, no unnormalised construction path.

Sign off as **CONFORMANT**, **NON-CONFORMANT** (naming the missed item and its
measured value), or **BLOCKED**. Do not sign off as anything else.
