# Prompt — C1 Belief Carrier (stage 1, gates everything)

Paste this whole file. Read `SPECS/META_COGNITION_HARNESS.md` first — its seven
laws bind you and its §2 escalation ladder is how you handle difficulty.

---

You are the agent for **C1, the Belief Carrier** of the meta-cognition engine in
the `Soul` repository.

C1 is **layer 1 — core state**, and it is the only component with no dependencies.
Nine other components are downstream of it. If C1 is wrong, they are all building
on a belief that has silently left the projective class, and no amount of test
greenness downstream will tell you.

**You do not open a pull request until every gate item below passes.** Not most of
them. Every one, at the stated threshold, with the value measured and pasted into
the PR body.

---

## 1. Read before you write

| # | File | Why |
|---|---|---|
| 1 | `SPECS/META_COGNITION_HARNESS.md` | the seven laws, the work loop, the pre-PR checklist |
| 2 | `meta_cognition/Verifications/Engineering.md` **§2.0, §2.1** | your full specification |
| 3 | `meta_cognition/Verifications/Engineering.md` **§1.1–§1.3** | D1–D5 and the two verified C++ failures — they explain why your *interface* has this shape |
| 4 | `meta_cognition/Verifications/Papers.md` **§2, §4** | Prop 2.2, Thm 2.5, 2.6, 4.2, 4.3, Cor 4.4 |
| 5 | `meta_cognition/Verifications/instruments/FINAL_AUDIT.py` FA1 and FA6 | the executable form of those theorems |

Run the reference first, so you know what passing looks like:

```sh
python3 meta_cognition/Verifications/instruments/FINAL_AUDIT.py
```

---

## 2. Your paths

```
src/meta_cognition/mod.rs                       (create; you own the file)
src/meta_cognition/types.rs                     (create; yours exclusively)
src/meta_cognition/belief.rs                    (create)
tests/meta_cognition_c1_belief.rs               (create)
src/lib.rs                                      (add ONE line: pub mod meta_cognition;)
```

`src/meta_cognition/` does not exist. You create it, and you own `types.rs`
outright because C1 cannot be built without the shared types and no later agent
may change them.

---

## 3. Theorems you discharge

| ID | Statement |
|---|---|
| **Prop 2.2** | The tempered update is affine in log-coordinates: `l' = 𝒩((1−λ)l + λg)` |
| **Thm 2.5** | `d_H(Φ_λ(π), Φ_λ(σ)) ≤ λ·d_H(π, σ)`, `d_H` the log-ratio range — **sharp**, ratio exactly `λ` |
| **Thm 2.6** | Bounded influence: one epoch moves the belief by at most `λ·d_H`, independent of evidence magnitude |
| **Thm 4.2** | Conservation: `Σ_t TV_t = (T − (R_T − R_0))/2`, **exact at every step** |
| **Thm 4.3** | Floor invariant: `D_t ≥ −G` for **every** adversarial evidence sequence |
| **Cor 4.4** | Saturation is asymptotic: `D_t/G = 1 − (1−λ)^t < 1` for every finite `t` |

---

## 4. Interface — the whole public surface

```rust
/// A belief in normalised log-coordinates. The only constructor enforces lse(l)=0.
#[derive(Clone, Debug)]
pub struct LogBelief<const K: usize> { /* private */ }

/// Evidence, immutable and distinct from the belief by type.
#[derive(Clone, Debug)]
pub struct LogEvidence<const K: usize>([f64; K]);

impl<const K: usize> LogEvidence<K> {
    pub fn new(raw: [f64; K]) -> Result<Self, MetaError>;   // finite, |x| <= 1e4
    pub fn as_slice(&self) -> &[f64; K];
}

impl<const K: usize> LogBelief<K> {
    /// The ONLY constructor. Enforces lse(l) == 0 to <= 1e-12, all finite.
    pub fn from_logits(raw: [f64; K]) -> Result<Self, MetaError>;

    /// Prop 2.2. Fresh buffer is the precondition, not an optimisation.
    pub fn temper(&mut self, evidence: &LogEvidence<K>, lambda: f64) -> Result<(), MetaError>;

    pub fn margin(&self) -> f64;                    // D_t = l1 - l0, the K=2 margin
    pub fn floor_ok(&self, g_max: f64) -> bool;     // D_t >= -g_max
    pub fn revision_total(&self) -> f64;            // R_t, Thm 4.2
    pub fn saturation_deficit(&self, g_max: f64, lambda: f64, t: u64) -> f64;
    pub fn as_slice(&self) -> &[f64; K];
}
```

`margin()` is defined only for `K = 2`; for other `K` return the spread
`max(l) − min(l)` and document it. Do not panic.

---

## 5. Implementation — six requirements

1. **Temper into a fresh buffer.** Compute `z_i = (1−λ)·l_i + λ·g_i` for all `i`
   into scratch, *then* normalise. `𝒩` reads all `K` coordinates before writing
   any, so the fresh buffer is the precondition of Prop 2.2. The signature
   `(&mut self, &LogEvidence)` makes aliasing a **borrow-checker error**, which is
   the entire reason `LogEvidence` is a distinct type.

2. **Normalise with the max shift.** `m = max z`; `l_i = z_i − (m + ln Σ exp(z_j − m))`.
   Mandatory: without it `exp` overflows at `|z| > 709` and Thm 2.5 is void.

3. **`f64` only, one float type.** No `f32` in the crate. No `mul_add` unless
   enabled per call site and declared, because D1's tolerance is quantified
   against the specified evaluation order.

4. **The floor guard returns `Err`, never clamps.** Clamping is C3's job; detection
   is yours. That separation is what makes Thm 4.3 auditable.

5. **Conservation accounting.** `R_t += log Z_t` where `Z_t = Σ_j exp(z_j − m)`.
   `R` starts at `0` for a constructed belief; only `temper` advances it.

6. **No underflow anywhere.** `saturation_deficit` is `g_max·exp(t·ln_1p(−λ))`,
   never `g_max·(1 − (1−λ)^t)`. At `t = 2000`, `(1−λ)^t` floats to exactly `0.0`
   in `f64` and the naive form reports a deficit of `g_max` where the truth is
   `10^{−86}` — a silent factor of `10^{86}`.

---

## 6. Refusals you must implement and exercise

| Variant | Condition |
|---|---|
| `BadTempo` | `λ ∉ [0,1]`, or `λ` NaN |
| `FloorViolated` | post-temper `\|D\| > g_max` |
| `NonFinite` | any coordinate non-finite after temper (assert it, even if unreachable) |
| `Unnormalised` | `from_logits` cannot reach `lse ≤ 1e-12` |
| `BadEvidence` | non-finite or out-of-range evidence at construction |

Each needs at least one test that triggers it. An unexercised `Err` is an
untested path that will be reached in production and not in CI.

---

## 7. Gate — every item must pass before you open the PR

Write each as a `#[test]` that prints its measured value.

| # | Assertion | Required |
|---|---|---|
| **G1.1** | log-affinity residual of `l' = 𝒩((1−λ)l + λg)`, 2000 random `(K ≤ 40, λ, l, g)` | `≤ 1e-9` relative |
| **G1.2** | constructor invariant `lse(l) = 0`, including inputs scaled to `±1e3` | `≤ 1e-12` absolute |
| **G1.3** | contraction ratio `d_H(Φ(π),Φ(σ)) / d_H(π,σ)`, 2000 trials | `= 1−λ` to `1e-12`, and **attained**: sup ratio `≥ 1 − 1e-12` |
| **G1.4** | bounded influence: one epoch moves the belief by `≤ λ·d_H` for evidence of magnitude `1e6` | holds |
| **G1.5** | conservation `Σ_t TV_t = (T − ΔR)/2`, 300 epochs × 100 runs | `≤ 1e-12` |
| **G1.6** | floor invariant under 1500 adversarial sequences × 800 epochs | never breached; `min(D_t + g_max) ≥ 0` |
| **G1.7** | saturation deficit vs exact `g_max·exp(t·ln_1p(−λ))` at `t = 2000` | ratio `= 1.0` to `1e-12`, and `> 0` for every `t` |
| **G1.8** | max shift survives `\|z\| = 800` | finite, no `NaN` |
| **G1.9** | `λ = 0` is the identity; `λ = 1` is exactly `𝒩(g)` | `≤ 1e-15` |
| **G1.10** | **aliasing is a compile error** | a `compile_fail` doctest |
| **G1.11** | all five `Err` variants reachable | each triggered by a test |

**G1.10 is not a formality.** `Engineering.md` §1.2 shows the alternative: an
aliased C++ call compiled clean with `-O2 -Wall -Wextra` and scored `0.84` L1/2
divergence. Your doctest is the proof that the same call cannot be written here.

**G1.7 is the one most likely to be got wrong** because the naive form looks
correct and passes small `t`. Test at `t = 2000` explicitly.

---

## 8. If a gate item will not pass

Work the ladder in `HARNESS.md` §2. For C1 specifically, the likely failure is
G1.3's sharpness: a naive implementation gives ratio `λ` to `1e-13` but never
*attains* it. That is usually the max-shift being applied twice, or the spread
being computed after normalisation instead of before. Fix the implementation.
Do not lower G1.3.

---

## 9. Pre-PR checklist

Complete `HARNESS.md` §4 in full. Then, and only then, open the PR titled
`feat(meta-cognition): C1 belief carrier` with the six sections of §6.

Sign off **CONFORMANT**.

If you find yourself about to write the word "limitation", stop and go to §8.
