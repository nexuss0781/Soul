# SPEC 03 — Gap G3: The Exact O(log T) GLR

**Parent:** `SPEC_00_MASTER.md` (read first; standards, numbering, §6 trap apply).
**Allocated numbers:** `Papers.md` §6.4, `Thm 6.10` (algorithm) and/or `Prop 6.11` (lower bound).
**Instrument to create:** `SPEC_G3_GLR.py`.

---

## 1. The gap, stated honestly

`Papers.md` §8.3 item 2 and `Engineering.md` §9.3 both state that an exact `O(log T)` algorithm for the unbounded-window GLR is unproved, and that the windowed detector (Prop 6.8) is exact only inside its window.

The statistic is
$$S_t^\star=\max_{0\le\tau<t}\ \frac{\big(P_t-P_\tau\big)^2}{2\,(t-\tau)},\qquad P_t=\sum_{s<t}x_s .$$

**Two honest closures are available and both are valuable.** One is an algorithm; the other is a *lower bound proving the algorithm cannot exist*, which would convert a frustrating open item into a permanent, citable negative result — and would justify the windowed detector as **optimal** rather than merely convenient.

---

## 2. What is already known (do not re-derive)

- The maximiser over `τ` is always a **suffix minimum** of the `P` walk (Thm 6.3). The candidate set is the running-minimum stack.
- The stack has size `Θ(T)` in the worst case (measured: 98, 421, 2301 for `T = 200, 1000, 5000`).
- **Four** candidate reductions were already tried and rejected: lower convex hull (86% hit rate), simple running minimum (37%), naive scan (exact but `Θ(T)`), and a Fenwick-tree variant. Do not re-propose these.
- The windowed detector is exact for changes inside the window (Prop 6.8) and `O(1)`/sample.

---

## 3. The structural question — analyse this before coding

Write the statistic in terms of a **point** and **slope**:
$$S_t(\tau)=\frac{(P_t-P_\tau)^2}{2(t-\tau)}= \frac{(t-\tau)}{2}\Big(\frac{P_t-P_\tau}{t-\tau}\Big)^2 .$$

So `S_t(τ)` is `(length)/2 × (mean of x over (τ,t])²`. The maximisation is over all **suffixes** ending at `t`.

**The key decomposition question.** For two candidate start points `τ₁ < τ₂`, we compare
`S_t(τ₁) = (P_t−P_{τ₁})²/(2(t−τ₁))` vs `S_t(τ₂) = (P_t−P_{τ₂})²/(2(t−τ₂))`.

Neither dominates in general. But suppose you maintain the set of candidate `τ` in a **convex-hull-like structure in the (τ, P_τ) plane**. `S_t(τ)` is the squared vertical deviation from the chord `(τ,P_τ)→(t,P_t)`, scaled by `1/(2(t−τ))`. This is a *squared* geometric quantity, not linear — which is exactly why the lower hull failed (it is the right structure for *linear* functionals).

**Investigate these three directions:**

### Direction 1 — Reduce to a sequence of linear problems (parametric search)
The quantity is `(P_t−P_τ)²/(2(t−τ))`. Its **superlevel sets** `{τ : S_t(τ) ≥ h}` are, for fixed `h`, the set where `(P_t−P_τ)² ≥ 2h(t−τ)` — i.e. outside an **ellipse-like region** in the `(τ,P)` plane. If the candidate set is convex-monotone (it is: suffix minima form a monotone staircase), the superlevel sets may be intervals, and finding the maximum reduces to a bounded number of **binary searches** on the staircase. Binary search on a staircase of size `σ` costs `O(log σ)` — and if the staircase can be queried for `min P_τ` over a prefix in `O(1)`, you have your `O(log T)`.

**The obstruction to test:** is `S_t(τ)` **unimodal** along the staircase? If yes, binary search is exact and the problem is solved. If no, count the number of local maxima — if it is bounded by a constant, you still get `O(log T)`.

### Direction 2 — Amortised maintenance with a monotone priority
Observe that `S_t(τ)` increases with `t` for a *sustained* positive drift. Maintain candidates in a heap keyed by current `S_t(τ)`; lazily update keys. **Test:** how many key updates are needed per epoch, and can the lazy update be made `O(1)` amortised? The danger is that all `Θ(T)` keys change every epoch (they do, since `P_t` is common), which is the reason a naive heap fails. But the *ordering* may be stable, which would allow a lazy heap with `O(log T)` amortised.

### Direction 3 — The lower bound (this may be the better answer)
If neither works, prove the problem is hard. **You must specify the computational model first** — this is non-negotiable:

- **Algebraic decision tree** (the natural model for a numerical statistic): state is `T` reals `P_0..P_{T−1}`; each query is a comparison/arithmetic operation; count the depth to determine `argmax`.
- **Cell-probe / word RAM**: state in memory, count probes.

Then attempt a reduction from a known-hard problem. Natural candidates:

- **Prefix-sum maximum / range maximum query lower bounds.** The GLR couples a maximum over `τ` with a *ratio* involving `t−τ`, which is a "range maximum of a rational function" — related to **fractional cascading** style problems.
- **3SUM-hardness or convolution-hardness.** The `(P_t−P_τ)²/(t−τ)` form resembles a **max-plus / min-plus convolution** with a convex kernel. If the statistic at time `T` requires evaluating a max-plus convolution of two length-`T` sequences, and max-plus convolution has known conditional lower bounds (e.g. under APSP conjectures, or strong exponential time hypotheses), you get a conditional `Ω(T^{2−ε})` type statement for exact *all-times* computation.
- **A weaker but unconditional bound:** prove `Ω(log T)` per query or `Ω(T)` total for the *first* query in a comparison model, which is enough to show no `O(1)`-per-sample exact detector exists (already evidenced by the four failed reductions).

**A crucial distinction to make explicit:** the question is about computing `S_t^⋆` **for each t online**, not just at one `t`. An ammortised lower bound for the *sequence* of queries is the right object, and a bound for a single query is not sufficient.

---

## 4. The two acceptable closures

**If you find an algorithm:**
> **Thm 6.10 (Exact online GLR in O(log T) per epoch).** *There is an algorithm maintaining `S_t^⋆` exactly in `O(log T)` time and `O(T)` space per epoch, using [structure]. Proof: [unimodality / interval argument / amortised potential]. Verification: exact agreement with the `Θ(T²)` reference on 10⁴ random series, including adversarial and heavy-tailed inputs, with timing showing `log` rather than linear scaling.*

**Requirements:** exactness proven (not approximate), comparison against the `Θ(T²)` reference on adversarial inputs, timing scaling reported across at least three decades of `T`. **An `O(log T)` claim supported only by timing is not a theorem.**

**If you prove hardness:**
> **Prop 6.11 (No O(1)-per-epoch exact GLR).** *In the [named] model, computing `S_t^⋆` exactly for every `t ≤ T` requires `Ω(f(T))` total work. Proof: reduction from [problem]. Consequence: the windowed detector of Prop 6.8 is optimal up to the window-width factor, and the suffix-minimum scan is the correct exact algorithm.*

**Requirements:** the model stated precisely; the reduction written out; the consequence for the architecture stated (this *promotes* Prop 6.8 from "operationally sufficient" to "provably optimal").

---

## 5. Instrument: `SPEC_G3_GLR.py`

1. **Reference implementation** of the exact `Θ(T²)` statistic (already in `END_TO_END.py`-style code; rewrite it cleanly).
2. **Candidate algorithm** (or, for the lower bound, the empirical hardness demonstration).
3. **Exactness check**: candidate vs reference on 10⁴ series including (a) i.i.d. Gaussian, (b) heavy-tailed (Cauchy), (c) adversarial monotone, (d) a staircase that maximises the suffix-minimum stack size. Report **max absolute discrepancy** — must be `0.0` or `< 1e-12`.
4. **Timing scaling**: measure per-epoch cost at `T ∈ {10², 10³, 10⁴, 10⁵}`; fit the exponent; report whether it matches `log T`, `constant`, or `T`. **Report the fit and the residual, not just the conclusion.**
5. **Unimodality test** (decisive for Direction 1): for many `t`, count the number of local maxima of `τ ↦ S_t(τ)` restricted to the suffix-minimum staircase. If it is always ≤ 1, report that with confidence; if not, report the distribution and the maximum observed.
6. **Stack-size distribution**: how large is the candidate set in practice vs worst case. This determines whether a `Θ(σ)` scan is acceptable engineering even if the theory says `Θ(T)`.
7. **Verdict line**: `G3 VERDICT: <algorithm or lower bound> — <statement>`.

---

## 6. Edits to make

**In `Papers.md`:**
- Insert **§6.4** after §6.3 (effort economy material is §6.3; place the new section so the GLR material stays contiguous — you may need to renumber lightly; **check for collisions**).
- Add `Thm 6.10` or `Prop 6.11` with proof and verification record.
- Update **§8.3** — item 2 either disappears (algorithm found) or becomes a *proved negative* (hardness). **§8.3 must not still list it as conjectured.**
- Update **Prop 6.8 / Cor 6.9** to reference the new result: if hardness is proved, state that the windowed detector is **optimal**, not merely sufficient.
- Update **§10 ledger**: remove the item from *Conjectured*; add to *Proved* (algorithm) or *Refuted* (if you refute the existence of `O(log T)`).

**In `Engineering.md`:**
- Rewrite **§2.6**'s detector-mode table: if an algorithm exists, the windowed mode becomes a memory-constrained fallback rather than the production choice.
- Rewrite **§9.3** from a confession into a resolution.
- Update **§5** GLR budget rows and **§8** telemetry.

---

## 7. Failure modes to avoid

- **A lower bound without a model is not a lower bound.** State the model before the bound. This is the single most common way this result is faked.
- **Timing is not a complexity proof.** If your argument for `O(log T)` is "it got faster", you have nothing. The structure must be proved.
- **Do not re-propose the four rejected reductions** (lower hull, running minimum, naive scan, Fenwick). They are documented failures. If your idea reduces to one of them, say so and stop.
- **Single-query bounds are the wrong object.** The problem is online, per-epoch. A bound for one `t` does not bound the sequence.
- **If unimodality fails, that is a finding.** Report the count of local maxima; it tells the next attempt exactly why binary search does not work.
