# SPEC 02 — Gap G2: A Closed Form for τ\*

**Parent:** `SPEC_00_MASTER.md` (read first; standards, numbering, §6 trap apply).
**Allocated numbers:** `Papers.md` §7.8, `Thm 7.11`, optionally `Prop 7.12` (negative).
**Instrument to create:** `SPEC_G2_TAU.py`.

---

## 1. The gap, stated honestly

`Thm 7.9` proves `τ*` is **identifiable** — a convex 1-D MLE, consistent at `n^{-1/2}`. It does **not** give a formula. `Papers.md` says so explicitly:

> **Note on the magnitude of τ\*.** `τ̂ ≈ 19` is far larger than any power of `1/λ`; it depends on the evidence channel's contrast (`γ = 0.5`) and on the prior, and is **not** a universal constant. This paper therefore claims no closed form for `τ*` — only that it is one-dimensional, identifiable, and learned from labels.

`Engineering.md` §9.2 then says `τ̂` must never be hard-coded. Both are honest, but both leave a hole: **the engine has no way to sanity-check a learned `τ̂`**, and no way to predict it from first principles, which means a wild `τ̂` cannot be distinguished from a correct one.

---

## 2. The data you must explain (all measured, all reproducible)

| Regime | contrast `γ` | `λ*` | `τ̂` | ECE (fitted) | accuracy |
|---|---|---|---|---|---|
| A | 0.5 | 0.0951 | **18.95** | 0.0027 | 0.8598 |
| B | 1.5 | 0.0951 | **6.45** | 0.0008 | 0.9929 |

Additional measured facts from `GAP_CLOSURE.py` G3: at `γ = 0.5`, `τ̂` converges `44.3 → 16.4 → 18.4 → 19.0` for `n = 10² → 10⁵`. The raw posterior is **under-confident**: accuracy `0.946` at stated `0.564`. And the **tested-and-failed** candidates were `1/(1−λ) = 1.11` and `λ/(1−λ) = 0.105`.

**The central quantitative clue.** `τ̂` *decreases* as `γ` *increases* (18.95 → 6.45), while accuracy *increases* (0.860 → 0.993). That is the opposite of a "temperature that sharpens when confident" story: as the belief becomes *more accurate*, the needed temperature becomes *smaller*. This strongly suggests `τ̂` is compensating for a **margin-scale mismatch**, not a confidence deficit — i.e. `τ* D_t` should approximate the *log-odds in the well-calibrated parameterisation*, and `D_t` under the tempered update is systematically **shrunk** relative to it.

---

## 3. The leading candidate derivation — pursue this first

**Hypothesis H1 (margin-shrinkage).** The tempered belief's log-odds margin `D_t` is, by (2.2), a *geometrically weighted sum* of evidence contrasts with weights summing to `1−(1−λ)^t`, whereas the **fully accumulated** log-odds would be the unweighted sum. So `D_t` systematically under-represents the accumulated evidence by a factor related to `λ`. The correct temperature should undo that shrinkage.

Test whether `τ*` is a function of the **stationary shrinkage factor**. Candidates to evaluate *analytically, then* compare to the data:

1. `τ* = 1/(1−λ)` — already refuted (1.11).
2. `τ* = λ/(1−λ)` — already refuted (0.105).
3. `τ* = 1/λ` — gives 10.5 at both regimes; **fails to distinguish A from B** (both have the same `λ`), so it cannot be the whole story. But note: it is *close* to 18.95 and *not* 6.45 — so it cannot be it.
4. **`τ*` depending on `γ`**: since `λ` is the same in A and B but `τ̂` differs by 2.9×, **`τ*` must depend on something other than `λ*`**. This is the key deduction and you must state it as a theorem-level observation:

> **Observation (forced by the data).** `τ*` is **not** a function of `λ*` alone, because regimes A and B share `λ* = 0.0951` and differ in `τ̂` by a factor 2.9. Any proposed closed form must include the evidence contrast `γ` (or an equivalent).

5. **A candidate with the right structure:** if `D_t` is shrunk by `s(λ)` and the true calibrated log-odds scale is proportional to `γ` in the unit-variance regime, then `τ* ∝ 1/(s(λ)·γ^k)`. Check whether `τ̂_A/τ̂_B = 18.95/6.45 = 2.94 ≈ (1.5/0.5)^k` ⟹ `3^k = 2.94` ⟹ `k ≈ 0.98 ≈ 1`. **That is a striking fit: `τ* ∝ 1/γ`.** Test whether `τ̂·γ` is constant: `18.95·0.5 = 9.48`; `6.45·1.5 = 9.68`. **These agree to 2.1%.** That is very likely the law.

**Pursue this:** if `τ* ∝ 1/γ` up to a `λ`-dependent factor, derive that factor from the tempered update and check whether the constant `≈9.5` is `1/(1−λ)`-family, `1/s(λ)`, or something expressible in closed form. `9.58/1.11 ≈ 8.6`; `9.58·0.0951 ≈ 0.91`; `λ/(1−λ)·something`… you must derive, not search blindly.

**Strong test of any candidate:** it must predict `τ̂` at a **third** contrast (e.g. `γ = 0.25` and `γ = 3.0`) *before* you measure them. Compute the prediction, write it down, then measure. Report both. If the prediction is right, you have a theorem plus a verified law; if wrong, report the refutation.

---

## 4. The three closure types — one of these is your answer

### Closure type A — A derived closed form (best outcome)
> **Theorem 7.11 (Calibration temperature).** *Under [stated assumptions on the evidence channel — e.g. symmetric, unit-variance, margin γ], the calibration temperature is* `τ* = F(λ, γ, K, prior)` *[your formula]. Consequently the engine may predict τ\*, sanity-check a learned `τ̂` against it, and initialise the 1-D MLE at it.*

Requirements: assumptions stated; derivation, not fit; prediction at a held-out contrast verified.

### Closure type B — A proved impossibility / non-existence
> **Prop 7.12 (No closed form in the required class).** *τ\* is not determined by `(λ, K, prior)` alone [proved by the A/B counterexample: same λ, different τ*]; moreover [stronger statement you can prove — e.g. that `τ*` depends on the full evidence distribution, not just its first two moments]. Consequently the engine's *only* correct procedure is the learned MLE, and the sanity check must be a **consistency check on `τ̂` over time**, not a comparison to a constant.*

This is a *complete* answer if you can prove `τ*` depends on more than the summary statistics — e.g. by constructing two channels with identical `(λ, γ, K)` but different `τ*`. **That construction is achievable**: `τ*` depends on the *shape* of the margin distribution, and you can build two channels with the same mean margin and different shapes. If you do this, you have a genuine impossibility theorem, which is more valuable than a fragile formula.

### Closure type C — A scaling law, not a closed form
> **Thm 7.11 (Scaling law for τ\*).** *τ\* obeys the scaling `τ* = c(λ)·γ^{-1}(1+o(1))`, with `c(λ)` measured and bounded [give bounds], and the constant is not expressible in closed form from the current theory. The engine may therefore use the scaling for interpolation across contrast, and must learn `c`.*

Weaker than A, stronger than nothing. Only claim this if A and B both fail.

---

## 5. Instrument: `SPEC_G2_TAU.py`

Must do all of the following:

1. **Reproduce regimes A and B** exactly as `GAP_CLOSURE.py` G8 does (same generator, `γ = 0.5` and `1.5`, `λ = λ*(1e-2, 1)`), and recover `τ̂ ≈ 18.95` and `≈ 6.45`. If you cannot reproduce them, your environment differs and you must say so before proceeding.
2. **Test the `1/γ` law**: measure `τ̂` at `γ ∈ {0.25, 0.5, 1.0, 1.5, 2.0, 3.0}`, fit `τ̂ ∝ γ^{-k}`, report `k` with a confidence interval. **Report `τ̂·γ` for each** — if constant, say so and give the spread.
3. **Pre-registered prediction test**: using only `γ ∈ {0.5, 1.5}`, derive the formula; then predict `τ̂` at `γ = 0.25` and `3.0`; *then* measure. Print prediction, measurement, and relative error side by side. This is the single most important output of the instrument.
4. **Dependence on λ**: hold `γ = 1` fixed, vary `q` so `λ* ∈ {0.03, 0.095, 0.27, 0.62}`, measure `τ̂`. Determine whether `c(λ)` in the scaling law is constant, `1/(1−λ)`, or something else. **Another hard test**: two different `λ` at the same `γ` — if `τ̂` differs, `λ`-dependence is real and must be in the formula.
5. **The impossibility construction (for closure type B)**: build two channels with matched `(λ, γ)` and different margin shape; measure whether `τ̂` differs. If it does by more than the CI, you have Prop 7.12.
6. **Report the number of digits you trust.** With `n = 10⁵` samples and `n^{-1/2}` convergence, `τ̂` has roughly 1% standard error in the best case; do not report 4 significant figures of a 1%-precision quantity.
7. **Verdict line**: `G2 VERDICT: <closure type> — <formula or impossibility statement>`.

---

## 6. Edits to make

**In `Papers.md`:**
- Insert **§7.8** after the existing §7.7 (affect) block, with `Thm 7.11` (+ `Prop 7.12`).
- **Rewrite the "Note on the magnitude of τ\*"** in §7.7 — it currently says "no closed form is claimed". Replace with a pointer to the new theorem and the correct claim.
- Update **Thm 7.9's** verification record if the new prediction confirms or contradicts it.
- Update **§10 ledger**: move `τ*` from *Observed* to *Proved* (or add a *Refuted* entry for the closed-form search if type B).

**In `Engineering.md`:**
- Rewrite **§2.7** to give the calibrator either (a) a predicted `τ̂` for initialisation and sanity-checking, or (b) the **consistency check over time** that replaces it (type B).
- Rewrite **§9.2** from a confession into a resolution.
- If the engine gains a `τ̂` sanity bound, add it to **§5 refusal conditions** and **§8 telemetry**.

---

## 7. Failure modes to avoid

- **Do not fit `18.95`.** Any formula that reproduces `18.95` by construction is worthless. Derive, then predict, then measure.
- **Do not ignore regime B.** `τ̂ = 6.45` at the *same* `λ` is the single most informative data point in the whole problem — it kills every `τ*(λ)`-only hypothesis.
- **Do not report more precision than you have.** `τ̂` from `10⁵` samples at `n^{-1/2}` is a 1% quantity.
- **Do not call a scaling law a closed form.** If you have `τ* ∝ γ^{-1}` with an unexplained constant, say exactly that.
- **A clean impossibility is a win.** If `τ*` genuinely depends on the full margin distribution, proving that is more rigorous than a formula that happens to fit two regimes.
