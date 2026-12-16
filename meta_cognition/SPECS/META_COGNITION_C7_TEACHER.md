# Prompt — C7 Teacher Interface (stage 5, parallel with C6)

Paste this whole file. `META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C7, the Teacher Interface**. C7 owns the boundary between
the engine and whatever supplies ground truth. The teacher does not exist yet;
C7's job is to specify **precisely what it must provide**, and to make a missing
capability visible at construction rather than discovered as wasted effort.

**Depends on C1 and C5.** C6 runs in parallel with you.

**You do not open a pull request until every gate item passes.**

---

## 1. Read before you write

1. `META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.8**
3. `Papers.md` §7 — Thm 7.2, 7.3, 7.4, Cor 7.6
4. `instruments/FINAL_AUDIT.py` checks `FA9.1`, `FA9.2`, `FA9.3`

```sh
python3 ../Verifications/instruments/FINAL_AUDIT.py
```

## 2. Paths

```
src/meta_cognition/teacher.rs            (create)
tests/meta_cognition_c7_teacher.rs       (create)
src/meta_cognition/mod.rs                (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Thm 7.2 | The teacher is **necessary**, and the bits it must supply are `H(a*\|o)` |
| Thm 7.3 | Certificate: error rate bounded with Hoeffding half-width `√(ln(1/δ)/2n)` |
| Thm 7.4 | `τ` is identified **only** from teacher labels |
| Cor 7.6 | The five levers — "this exhausts the interface" |

## 4. Interface — five fields, nothing else

```rust
/// Cor 7.6: this exhausts the interface. A sixth field needs a theorem,
/// not a use case.
pub struct TeacherRecord {
    pub z: bool,                   // agreement indicator  -> C6, C9
    pub e: f64,                    // teacher error rate
    pub n: u64,                    // calibration sample size
    pub timing: Timestamp,         // when the correction arrived -> C5
    pub supplies_confidence: bool, // tau feedback available -> C6 activation
}

impl TeacherRecord {
    pub fn validate(&self) -> Result<(), MetaError>;
    /// Thm 7.3. Computed from n, never accepted from the caller.
    pub fn half_width(&self, delta: f64) -> Result<f64, MetaError>;
}

/// Thm 7.2: the bits the engine requires from its teacher — published,
/// not internal.
pub fn bits_required(channel_quality: f64) -> Result<f64, MetaError>;
```

## 5. Implementation — six requirements

1. **`supplies_confidence` is mandatory and checked at construction.** A teacher
   supplying labels but no confidence feedback leaves `τ = 1`, and by Thm 7.4(iii)
   the engine then spends effort almost always. Return
   `Err(NoConfidenceFeedback)` unless the caller explicitly opts into default-`τ`
   mode — and that opt-in is a recorded flag, not a silence.

2. **`half_width` is computed, never accepted.** `√(ln(1/δ)/(2n))`. A
   caller-supplied half-width is a caller-supplied guarantee, which Thm 7.3 does
   not permit. Below the `n` floor, `Err(InsufficientSamples)`.

3. **`bits_required` is a published output.** `H(a*|o)` at channel quality `0.9` is
   exactly `h(0.1) = 0.4689955935892812…` bits, against `H(S) = 1`. `FA9.1`'s
   `0.4688` is its 400 000-draw plug-in estimate — `1.99e-4` low — and is evidence,
   not the value. It goes in telemetry, not in a comment.

4. **Validate `e`.** `0 ≤ e ≤ 1`. `e = 0` (perfect teacher) and `e = 1`
   (anti-teacher, still informative) are both representable. Reject outside `[0,1]`
   and non-finite.

5. **`timing` is monotone.** C5 consumes it as a change point; a non-monotone
   timestamp is a detector fault, so `Err(BadTiming)`.

6. **Do not model the teacher's internals.** C7 is a record plus a certificate. A
   teacher policy, curriculum, or difficulty schedule is outside Thm 7.2–7.4 and is
   a fourth knob under Law 7. If you find yourself writing one, stop.

## 6. Refusals

`NoConfidenceFeedback` · `InsufficientSamples` · `BadErrorRate` · `BadTiming` ·
`NonFinite` · `BadChannelQuality`.

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G7.1** | `H(a*\|o)` at quality `0.9` | `0.4690` to `1e-4`; monotone in quality |
| **G7.2** | `H(a*\|o) = 0` iff the channel is deterministic | `≤ 1e-12` at quality `1.0` |
| **G7.3** | half-widths at `n = 10², 10³, 10⁴` | `n^{−1/2}`: `0.1224, 0.0387, 0.0122` |
| **G7.4** | posterior-mean error estimate vs truth at `n=4000` | `ê = 281/4002`, hence `|ê − 0.07| = 43/200100 = 2.1489255372313844e-4`, to `1e-15` |
| **G7.5** | `supplies_confidence = false` | `Err` unless opt-in; **both** paths tested |
| **G7.6** | a sixth field is unrepresentable | `compile_fail` doctest |
| **G7.7** | bad inputs | `e = 1.5`, `e = NaN`, non-monotone `timing` → three distinct errors |
| **G7.8** | all six `Err` variants reachable | each triggered |

**G7.6 is Cor 7.6 in code.** "This exhausts the interface" is a theorem, so it
belongs in the type system where a reviewer can see it, not in a comment.

## 8. If a gate item will not pass

`HARNESS.md` §2. G7.1 missing `1e-4` is almost always `H(a*|o)` computed with log
base 2 in one place and natural log in another. Pin the base explicitly: at quality
`0.9` the natural-log value is `0.3250829733914482`, which is `0.1439` from the
anchor — over three orders of magnitude outside the band, so the check still bites.

Reproduce the **arithmetic**, never the rounding. Both anchors are closed forms and
both were originally copied out of `FINAL_AUDIT.py` as rounded Monte-Carlo draws:

| anchor | exact value | wrong (draw) | corrected |
|---|---|---|---|
| G7.1 | `h(0.1) = 0.4689955935892812…` | `0.4688` (FA9.1, 400 000 draws) | `0.4690` to `1e-4` |
| G7.4 | `43/200100 = 2.1489255372313844e-4` | `≤ 2e-4` (FA9.2, 3000 replicates) | exact to `1e-15` |

G7.1's corrected band is `[0.4689, 0.4691]` and the exact value sits `9.56e-5`
inside it; G7.4's deviation is a **deterministic prior bias**,
`(a0(1−p) − b0·p)/(a0+b0+n)` with `a0=b0=1`, so no number of replicates can move
it below `2e-4`.

## 9. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C7 teacher interface`. Six
sections. Sign off **CONFORMANT**.
