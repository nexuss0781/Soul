# SPECS — Closing the Four Engineering Gaps

These four specifications define the work required to close the four items that `Engineering.md` §9 currently records as **having no theorem**, and to propagate the closures back into `Papers.md` and `Engineering.md` so that both are complete.

**Execution order:** `SPEC_00_MASTER.md` first (it is self-contained and contains every standard, the numbering map, and the trap that will invalidate the work if missed), then 01 → 04 in any order (they are independent).

| Spec | Gap | Allocated theorem numbers | Instrument |
|---|---|---|---|
| `SPEC_00_MASTER.md` | Standards, numbering, integration map, definition of done, report format | — | — |
| `SPEC_01_G1_SLEW.md` | **CLOSED** — λ slew limit (`Engineering.md` §2.2, §9.1) | `Thm 2.14`, `Cor 2.16` | `SPEC_G1_SLEW.py` 10/10 |
| `SPEC_02_G2_TAU.md` | **CLOSED** — closed form `τ* = (2−λ)/λ`, `γ`-independent (`Engineering.md` §2.7, §9.2) | `Lemma 7.11`, `Thm 7.12`, `Cor 7.14` | `SPEC_G2_TAU.py` 9/9 |
| `SPEC_03_G3_GLR.md` | **CLOSED** — exact `O(log² T)` GLR: alarm, maximum and localiser, no window (§2.6, §9.3) | `Thm 6.10`, `Thm 6.11`, `Rem 6.12` | `SPEC_G3_GLR.py` 7/7 |
| `SPEC_04_G4_MATRIX.md` | **CLOSED** — general matrix tempo (`Engineering.md` §2.4, §9.4) | `Thm 8.7`, `Cor 8.8` | `SPEC_G4_MATRIX.py` 12/12 |

---

## The premise these specs are built on

All four gaps closed with **constructions**, not refutations:

- **G1** — a slew limit is not merely unnecessary but *harmful*; the remedy is an exact modulus identity plus log-space accumulation (`λ̄_T = 1−exp((1/T)Σlog(1−λ_t))`), with the naive product underflowing at `T=4000`.
- **G2** — `τ*` *does* have a closed form: `(2−λ)/λ`, `γ`-independent by cancellation of the contrast between signal mean and signal variance. Drift lowers it, which makes the formula a computable ceiling.
- **G3** — an exact `O(log² T)` GLR *does* exist: the alarm is `S_t ≥ h ⟺ Q_t ≥ min_τ L_τ(P_t)`, a minimum-of-lines query; the maximum and the localiser come from a segment tree of prefix extremes with a rigorous, exact-pruning block bound. Window-free.
- **G4** — a uniform modulus *does* exist: the oscillation seminorm `ρ_⋆(Λ)=½max_{i,j}Σ_k|Λ_ik−Λ_jk|`, exact and submultiplicative with no positivity hypothesis.

**A gap is closed by a better construction, never by an impossibility.** An impossibility removes the question; a construction answers it. Where a negative result appears (Refutations 1–17), it is recorded because it *was wrong and taught something* — never as a closure.

`Papers.md` §10 records **seventeen** claims that were refuted during this work. They were found because every instrument was written to break the paper. Note in particular that `τ*` was *first* "closed" by claiming no closed form existed, and that claim was itself wrong: the formula is `(2−λ)/λ`. An impossibility is the easiest thing to believe and the hardest to check.

---

## What the executing model must not do

1. Do not fit a formula to a measured constant (especially `τ̂ = 18.95`).
2. Do not claim a lower bound without naming the computational model.
3. Do not call a one-step modulus a contraction modulus without checking submultiplicativity.
4. Do not present timing as a complexity proof.
5. Do not leave any of the four items listed as "conjectured" — each must become *proved*, *refuted*, or an explicitly labelled *empirical law*, or be reported as **not closed** with the reason.
5a. **Do not close a gap by proving impossibility.** If a construction is not yet found, the correct report is "not closed", with the obstruction named. Proving that a formula *cannot* exist has twice been the wrong answer here (`τ*` and the `O(log T)` GLR both have explicit solutions).
6. Do not use programming-process language ("tests pass", "CI green") in the documents.

---

## Definition of done

1. Four gaps closed, each labelled: **Theorem** / **Impossibility** / **Empirical law** / **Refuted conjecture**.
2. `Papers.md` extended: new sections and theorems per the master numbering map, each with proof and verification record.
3. `Papers.md` §8.3 and §10 updated — nothing remains "conjectured" unless newly and explicitly labelled as such with a reason.
4. `Engineering.md` §9 rewritten as resolutions, plus a CHANGELOG table (gap → closure type → theorem → evidence).
5. Four new instruments, each printing a verdict line; all pre-existing instruments still pass.
6. `verify_paper.py` passes and its theorem inventory includes the new numbers.
7. Consistency: every cross-reference in both documents resolves; no numbering collisions; no stale claim that a now-proved item is open, or vice versa.
