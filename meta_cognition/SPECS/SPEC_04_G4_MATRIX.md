# SPEC 04 — Gap G4: The General Matrix Tempo

**Parent:** `SPEC_00_MASTER.md` (read first; standards, numbering, §6 trap apply).
**Allocated numbers:** `Papers.md` §8.4, `Thm 8.7`, optionally `Cor 8.8`.
**Instrument to create:** `SPEC_G4_MATRIX.py`.

---

## 1. The gap, stated honestly

`Thm 8.6` proves the tensor tempo contracts at the **Birkhoff constant** `ρ(Λ) = tanh(Δ(Λ)/4)` when `Λ` is a **positive** operator, and reports that for general matrices the contraction **can fail** (measured: 69/2000 random matrices exceed the optimistic bound). `§8.3` item 1 leaves open the exact contraction modulus for a non-positive `Λ` whose image stays positive.

`Engineering.md` therefore restricts the engine to diagonal/positive gains and refuses general matrices. That is safe but incomplete: an implementation that needs a *coupling* gain (a matrix that mixes log-coordinates — e.g. a learned rotation of the evidence basis) is simply forbidden, and the paper cannot say whether it is forbidden *necessarily* or merely *for now*.

---

## 2. Why this is subtle, and the exact question to answer

There are two different objects in play, and confusing them is the classic error:

1. **The Birkhoff constant** `ρ(Λ) = tanh(Δ(Λ)/4)` with `Δ(Λ) = max_{i,j,k,l} log(Λ_ik Λ_jl / (Λ_il Λ_jk))`. This is a *contraction modulus for one application* on the Hilbert metric, valid **only for positive `Λ`**.
2. **The induced operator seminorm on the oscillation seminorm.** For log-coordinates, the natural norm is the **oscillation** `osc(z) = max_i z_i − min_i z_i`, and `d_H` is exactly `osc` of the log-ratio vector. The one-step change is `osc(Λz)`. So the **true one-step modulus** is
$$\rho_\star(\Lambda)=\sup_{z:\ \mathrm{osc}(z)>0}\frac{\mathrm{osc}(\Lambda z)}{\mathrm{osc}(z)},$$
which is the operator seminorm of `Λ` on the quotient space of `ℝ^K` by constants, measured in the **range seminorm** — *not* the Hilbert/Birkhoff constant.

**The key mathematical fact to establish (or refute):** these two moduli are **different**, and for a matrix that keeps the image in the positive orthant, `ρ_⋆(Λ) ≤ ρ(Λ)` may or may not hold, and the *n-step* modulus may not be `ρ_⋆(Λ)^n` at all. Establish which:

- If `ρ_⋆(Λ^n) = ρ_⋆(Λ)^n`, then `ρ_⋆` **is** a genuine contraction modulus and the result is a clean theorem generalising Thm 8.6.
- If `ρ_⋆(Λ^n) < ρ_⋆(Λ)^n` strictly (submultiplicative decay), then the true asymptotic modulus is the **joint spectral radius** of the semigroup, `ρ_⋆^∞ = inf_n ρ_⋆(Λ^n)^{1/n}`, and the one-step bound is merely conservative. That is also a clean (and more interesting) theorem.
- If `ρ_⋆(Λ^n) > ρ_⋆(Λ)^n`, then `ρ_⋆` is **not** a modulus, and a different function (e.g. a jointly-invariant norm) is needed.

**This trichotomy is the whole problem.** Resolve it and the gap is closed.

---

## 3. The three candidate closures

### Candidate A — The true modulus is the range-seminorm operator norm (best if submultiplicative)
> **Thm 8.7 (General matrix tempo via the oscillation seminorm).** *Let `Λ` be any real `K×K` matrix. Define `ρ_⋆(Λ) = sup_{osc(z)>0} osc(Λz)/osc(z)`. Then (i) `ρ_⋆(Λ)` admits the closed form [**derive it** — likely `max_{j} { ... }` involving the maximum over pairs of rows of `Σ_k |Λ_{ik} − Λ_{jk}|`, since `osc(Λz) = max_{i,j}(Λz)_i − (Λz)_j = max_{i,j} Σ_k (Λ_ik − Λ_jk) z_k`]; (ii) `d_H(Λ^n x, Λ^n y) ≤ ρ_⋆(Λ^n) d_H(x,y)`; (iii) the asymptotic contraction modulus is the joint spectral radius `inf_n ρ_⋆(Λ^n)^{1/n}`.*

**The closed form for `ρ_⋆` is the crux and it is elementary in the right coordinates.** Since `osc(w) = max_{i,j}(w_i − w_j)`, you have `osc(Λz) = max_{i,j} Σ_k (Λ_ik − Λ_jk) z_k`, and the supremum over `osc(z) = 1` is a **linear programming problem** whose dual gives the answer. Work it out: `sup{ Σ_k a_k z_k : max z − min z ≤ 1 }` equals `½ Σ_k |a_k − ā|`-type expressions depending on the constraints. Derive it properly.

**Critical check:** you must **verify numerically** that `ρ_⋆(Λ^n) ≤ ρ_⋆(Λ)^n` (or report the violation). The existing paper's error mode was assuming the Birkhoff constant applies; do not repeat it by assuming submultiplicativity. **Measure `ρ_⋆(Λ^n)/(ρ_⋆(Λ))^n` for many random `Λ` and many `n`.** If it exceeds 1, your theorem is false.

### Candidate B — Impossibility: no uniform modulus exists
> **Cor 8.8 (No uniform contraction constant for non-normal gains).** *There is no function `ρ(Λ)` depending only on `Λ`'s entries such that `d_H(Λ^n x, Λ^n y) ≤ ρ(Λ)^n d_H(x,y)` for all `x,y`, for the class of [specified] matrices. Proof: [construct a non-normal `Λ` where transient growth exceeds any power of the eventual rate — i.e. `‖Λ^n‖ > ‖Λ‖^n` for some `n`, which happens for any non-normal matrix with `ρ(Λ) < ‖Λ‖`].*

**This is achievable and important.** Non-normal matrices have **transient growth**: the spectral radius under-estimates the norm at finite `n`. If the log-coordinate gain is non-normal, the oscillation can *grow* before it decays, so no one-step modulus describes the n-step behaviour. **This would explain the 69/2000 failures and would be a genuine impossibility result** — the operational rule becomes "use normal or positive gains", which is *sharper* than "use positive gains".

**Construct it explicitly:** take `Λ = [[1, M],[0, 1]]` for large `M`. Compute `ρ_⋆(Λ)`, then `ρ_⋆(Λ^n)` — the transient growth should be visible. This is the cleanest possible demonstration.

### Candidate C — The positive case is optimal (no generalisation needed)
> **Thm 8.7 (Positive is sharp).** *For every `ε > 0` and every non-positive `Λ`, there is a `z` with `osc(Λz)/osc(z) > ρ(Λ) − ε` or a violation of positivity of the image; hence positivity is not merely sufficient but **necessary** for the Birkhoff modulus to apply, and the engineering restriction to positive gains is optimal.*

Weaker, but clean.

---

## 4. The answer the engineering document actually needs

Whichever you prove, `Engineering.md` needs a **precise admission rule**: given a proposed gain `Λ`, decide *in `O(K²)` or `O(K³)`* whether it is admissible. Candidates:

- `Λ` positive (all entries `> 0`): admissible, modulus `ρ(Λ)`;
- `Λ` non-negative with a positive diagonal (M-matrix-like): admissible?
- `Λ` orthogonal (a rotation): **`osc` is preserved** — `osc(Rz)` may not be, but check; if `ρ_⋆(R) = 1` for all rotations, a rotation gain is *admissible but non-contracting*, which is exactly what one wants for a basis change;
- `Λ` with mixed signs: reject.

**Investigate the rotation case specifically** — it is the most likely real use (a learned basis change), and it may be admissible with modulus exactly 1, which would be a useful positive result and would let the engine support learned basis transforms safely.

---

## 5. Instrument: `SPEC_G4_MATRIX.py`

1. **Implement `ρ_⋆` by numerical supremum** (many random `z`, plus LP if `scipy` allows), and **compare to your closed form**. Report max discrepancy.
2. **Implement `ρ(Λ)` (Birkhoff) and compare to `ρ_⋆`.** Report which is smaller, over many random matrix classes (positive, non-negative, rotation, symmetric, non-normal, ill-conditioned). Generate a table.
3. **The submultiplicativity test — the decisive experiment.** For each matrix class, compute `ρ_⋆(Λ^n)` for `n = 1..20` and plot/print `ρ_⋆(Λ^n)^{1/n}`. Report whether it is `≤`, `=`, or `> ρ_⋆(Λ)`. **Print the transient-growth factor `max_n ρ_⋆(Λ^n)^{1/n}`.** If any class exceeds its one-step modulus, you have Candidate B and must report it.
4. **The explicit non-normal construction:** `Λ = [[1,M],[0,1]]` for `M ∈ {2, 10, 100}`; compute `ρ_⋆(Λ^n)`. Show the transient growth. This is the counterexample for Cor 8.8.
5. **The rotation test:** random orthogonal `R`; measure `ρ_⋆(R)`. Report whether it is exactly 1.
6. **Re-check the 69/2000 claim:** reproduce it (matrices exceeding the Birkhoff bound), and characterise *which* matrices fail (sign pattern? non-normality?). A classification is more useful than a count.
7. **Admission-rule validation:** state your proposed rule, then test it against all generated matrices — zero false accepts required.
8. **Verdict line**: `G4 VERDICT: <closure type> — <statement>`.

---

## 6. Edits to make

**In `Papers.md`:**
- Insert **§8.4** after §8.3, with `Thm 8.7` (+ `Cor 8.8`), proof and verification record.
- **Revise Thm 8.6**: it currently says "the contraction can fail" for general matrices — if you have a precise result, forward-reference it and replace vague language with the sharp statement.
- **§8.3 item 1 must go** — either resolved or converted to a proved impossibility. It cannot remain a conjecture.
- Update **§10 ledger** accordingly.

**In `Engineering.md`:**
- Rewrite **§2.4**'s positive-gain restriction into the **admission rule** with its complexity (`O(K²)` positivity check, or `O(K³)` for the spectral condition).
- Rewrite **§9.4** from a confession into a resolution.
- Update **§5 refusal conditions** with the precise rule and **§8 telemetry** with the measured modulus.

---

## 7. Failure modes to avoid

- **`ρ = max_{x,y} d_H(Λx,Λy)/d_H(x,y)` is a definition, not a theorem.** The theorem is that *iterating* it gives the n-step bound. **Check submultiplicativity or your theorem is false.** This is the exact trap named in `SPEC_00` §6.3.
- **Do not conflate the Birkhoff constant with the operator seminorm.** They are different objects; the whole gap exists because the paper used the former for a class where only the latter could apply.
- **Do not assume `ρ_⋆(Λ^n) = ρ_⋆(Λ)^n`.** Non-normal matrices have transient growth; that is likely the source of the 69 failures. Measure it.
- **Do not "fix" the 69/2000 by changing the random matrix distribution.** That would be fitting the instrument to the claim. Characterise the failures instead.
- **An admission rule must have no false accepts.** Test it exhaustively on the generated families.
