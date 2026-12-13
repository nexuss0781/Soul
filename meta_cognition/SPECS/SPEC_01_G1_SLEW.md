# SPEC 01 — Gap G1: The λ Slew Limit

**Parent:** `SPEC_00_MASTER.md` (read it first; all standards, numbering, and the §6 trap apply).
**Allocated numbers:** `Papers.md` §2.6′, `Thm 2.14`, `Cor 2.15`.
**Instrument to create:** `SPEC_G1_SLEW.py`.

---

## 1. The gap, stated honestly

`Engineering.md` §2.2 introduces a **slew limit** on the tempo:

> `λ ← λ + clip(λ* − λ, ±δ_λ)`, with `δ_λ` set so a single epoch changes the tempo by at most one decade of horizon.

and §9.1 confesses:

> **The slew limit on `λ` (§2.2) is engineering, not mathematics.** It has no theorem and must be reported as such in any conformance claim.

This is a genuine blemish: `Rem 6.7` states the model has **no fourth knob**, yet `δ_λ` is a fourth knob introduced by the implementation. Either it is derivable, or it is unnecessary, or it must be acknowledged as an irreducible engineering choice — but that last option requires proof that no derivation exists.

---

## 2. Why the problem is real (do not skip this)

`λ` is not a free parameter: `Thm 2.9` pins it as `λ* = K*(q,r)`. But the engine **estimates** `(q̂, r̂)` online, so the applied `λ_t` is a random process, not the constant `λ*` of the theorems. Three things break if `λ_t` moves too fast:

1. **Contraction (Thm 2.5) is stated for constant λ.** `d_H(Φ_λ^n(π), Φ_λ^n(σ)) = (1−λ)^n d_H(π,σ)` uses a fixed λ. With `λ_t` varying, the n-step modulus becomes `∏(1−λ_t)`, and the *rate* is no longer expressible as `(1−λ)^n` unless λ is bounded in a window.
2. **The floor invariant (Thm 4.3) is `inf_t D_t ≥ −G`.** A drop in λ does not directly threaten the floor, but a *spike* in λ driven by a spurious `q̂` does — it moves the belief faster than the bounded-contrast guarantee anticipates.
3. **The conservation law (Thm 4.2)** is `Σ TV = (T − (R_T − R_0))/2`. A time-varying λ changes the per-step revision budget, so the constant in the identity must be re-derived.

Your job is to determine which, if any, of these forces a bound, and to derive it.

---

## 3. The three candidate closures — investigate all three, then choose

### Candidate A — A derived bound from contraction uniformity

**Route.** Thm 2.5 gives the n-step modulus `∏_{t<n}(1−λ_t)`. Define the *effective tempo* `λ̄` by
$$\prod_{t<n}(1-\lambda_t) = (1-\bar\lambda_n)^n .$$
The theorems then apply with `λ̄_n` in place of λ, and `λ̄_n` is a time average in the log domain. **The question becomes: does anything require `λ_t` to be individually bounded, or only `λ̄_n` to converge?**

If only the average matters, then **no slew limit is needed** — the engineering concern is misplaced, and the correct closure is a *theorem that the engine may run λ_t freely provided the log-average converges*, plus a corollary that a slew limit is a sufficient-but-unnecessary safety device. **This would be the cleanest closure and you should test it first**, because it would *delete* a knob from the engineering document rather than justify one.

**What to check.** Compute `λ̄_n` for an engine with `λ_t` driven by a noisy estimate of `K*(q̂,r̂)`, and verify:
- `∏(1−λ_t)` vs `(1−λ̄_n)^n` agree (trivially, by definition);
- the **estimated** `λ̄_n` converges to `λ*` at the rate of the `(q̂,r̂)` estimator;
- the deviation `|λ̄_n − λ*|` is `O(n^{-1/2})` (or whatever the estimator rate is), which then propagates into a `1 + O(n^{-1/2})` inflation of the contraction modulus.

If that holds, the theorem is: **the effective tempo converges, the contraction rate is inherited up to `1+O(n^{-1/2})`, and no slew limit is required.** Strong closure.

### Candidate B — A derived slew limit from the floor invariant

**Route.** Suppose `λ_t` may jump. Thm 4.3's floor is proved by induction over the maximal admissible move. If `λ_t ≤ λ_max` for all t, the induction carries a constant `λ_max`. Derive `λ_max` from `G` and the evidence contrast:

The one-epoch log-odds move is `ΔD = λ(c − D)` (from (2.2) with `c = g₁−g₀`). The worst case is `|c| ≤ G`. For the floor `D ≥ −G` to be preserved under an adversarial epoch, you need the move to be bounded by the available margin. Derive the constraint on `λ` and check whether it is a constraint on `λ` alone or on the **rate** `|λ_{t+1} − λ_t|`.

**Key insight to test:** the floor depends on `λ` *at the epoch of the adversarial input*, not on how fast λ moved. If so, the constraint is `λ ≤ λ_max(G)`, not on the slew rate — and a **rate** limit is unnecessary while a **level** limit is required. That is a different (and more useful) theorem, and it would replace `δ_λ` with a derived `λ_max`.

### Candidate C — An impossibility: no bound is needed, or no bound suffices

**Route.** Two sub-cases:
- **C1:** prove that *no* finite slew limit is necessary — i.e. all four invariants are preserved for arbitrary `λ_t ∈ (0,1)`. If true, delete `δ_λ` entirely.
- **C2:** prove that *no* slew limit *suffices* — i.e. exhibit a `(λ_t)` sequence with `|λ_{t+1}−λ_t|` arbitrarily small that nonetheless violates an invariant. Then the slew limit is provably the wrong instrument and must be replaced.

C2 would be a valuable negative result. **Adversarial construction to try:** let `λ_t` decrease very slowly but monotonically to an extremely small value while adversarial evidence accumulates; the belief retains a large stale margin, and a later epoch with a tiny λ cannot expel it. Check whether the *cumulative* revision budget (Thm 4.2) is the binding constraint rather than the slew rate.

---

## 4. The theorem you should be able to state

Depending on which candidate wins, the shape of the result is one of:

**If A (preferred):**
> **Theorem 2.14 (Tempo averaging; no slew limit required).** *Let `λ_t ∈ [λ_min, λ_max] ⊂ (0,1)` be any adapted tempo sequence and define the effective tempo `λ̄_n` by `∏_{t<n}(1−λ_t) = (1−λ̄_n)^n`. Then (i) `λ̄_n` is the log-mean of `λ_t`, hence `λ_min ≤ λ̄_n ≤ λ_max`; (ii) the n-step contraction modulus is exactly `(1−λ̄_n)^n`, so Thm 2.5 holds with `λ̄_n`; (iii) if `λ_t = λ* + O(t^{-1/2})` then `λ̄_n = λ* + O(n^{-1/2})` and the modulus is `(1−λ*)^n(1+O(n^{-1/2}))`. Consequently no slew limit is required for the invariants; a slew limit changes only the transient.*

> **Corollary 2.15.** *A slew limit `δ_λ` is a sufficient but not necessary safety device; its only effect is to slow the approach of `λ̄_n` to `λ*` by at most `O(λ*/δ_λ)` epochs.*

**If B:**
> **Theorem 2.14 (Tempo level bound).** *The floor invariant (Thm 4.3) is preserved for every adapted `λ_t` satisfying `λ_t ≤ λ_max := f(G, ...)`, independently of `|λ_{t+1}−λ_t|`. A slew-rate limit is therefore neither necessary nor sufficient; the correct engineering constraint is a level bound, and `δ_λ` should be replaced by `λ_max`.*

**If C2:**
> **Theorem 2.14 (Slew limits are the wrong instrument).** *For every `δ_λ > 0` there exists a tempo sequence with `|λ_{t+1}−λ_t| ≤ δ_λ` that violates the floor invariant (Thm 4.3), while a level bound `λ_t ≤ λ_max` suffices. Hence no slew limit can certify the invariants.*

Whichever you prove, the **engineering consequence must be stated concretely**: what replaces `δ_λ` in `Engineering.md` §2.2, and what the new refusal/telemetry is.

---

## 5. Instrument: `SPEC_G1_SLEW.py`

Write a script that:

1. **Simulates the engine** with `λ_t` driven by a noisy estimate `K*(q̂_t, r̂_t)` where `q̂_t` is itself estimated from a short window (this is the realistic case — a per-epoch re-estimation, not a clean constant).
2. **Measures** `λ̄_n` and compares the actual n-step contraction `∏(1−λ_t)` against `(1−λ*)^n` and against `(1−λ̄_n)^n`. Report all three and the relative deviation.
3. **Tests the floor** under an adversarial evidence stream, with (a) no slew limit, (b) slew limits of `δ_λ ∈ {1e-3, 1e-2, 1e-1}`, (c) a level bound. Report how many floor violations each produces.
4. **Tests Candidate C2's adversarial construction**: slow monotone λ decay with accumulating stale margin; check the conservation budget against Thm 4.2.
5. **Searches for the worst case**: over random `(λ_t)` paths, find the maximum observed violation of each of {contraction modulus, floor, conservation} and report the sup.
6. **Prints a verdict line**, e.g. `G1 VERDICT: <closure type> — <one-line statement>`.

Include an explicit **instrument self-test** first (as `FINAL_AUDIT.py` and `STRESS.py` do): verify the instrument detects a *deliberately wrong* claim (e.g. a fake modulus) before trusting it on real claims. The existing `STRESS.py` S-section style is the model.

---

## 6. Edits to make

**In `Papers.md`:**
- Insert **§2.6′** after §2.5 (the Riccati material) and before §3, containing the new theorem, its proof, and its verification record.
- Update **Rem 6.7 / no-fourth-knob**: state explicitly whether `δ_λ` survives as a knob. If it does not, say the knob count is confirmed at three/four *with a citation to Thm 2.14*; if it does, say the model has exactly one engineering-side parameter and name it.
- Update **Cor 2.10** if the design equation's statement needs the effective-tempo qualification.
- Update **§10 ledger**: add the new theorem to *Proved*, and if you refuted the necessity of a slew limit, add that to *Refuted* (item 13).

**In `Engineering.md`:**
- Rewrite **§2.2**'s slew-limit paragraph to cite `Thm 2.14` and give the derived rule (or state that the limit is removable and delete the parameter).
- Rewrite **§9.1** from a confession into a resolution.
- If a new parameter or refusal is introduced, update **§5** (resource budgets) and **§8** (telemetry).

---

## 7. Failure modes to avoid

- **Do not assert `λ̄_n → λ*` without a rate.** The rate is the whole content; "converges" alone is not a theorem.
- **Do not confuse level bounds with rate bounds.** They constrain different things and the paper's invariants care about different ones. Be explicit which you proved.
- **Do not silently assume `λ_t` independent.** It is adapted to the history (it depends on `q̂_t`, which depends on past data), so the averaging statement must be for adapted sequences.
- **If you find that no slew limit is needed, say so plainly and delete it.** Removing a knob is a better outcome than justifying one. The author would prefer it.
