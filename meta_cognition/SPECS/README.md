# SPECS — Closing the Four Engineering Gaps

These four specifications define the work required to close the four items that `Engineering.md` §9 currently records as **having no theorem**, and to propagate the closures back into `Papers.md` and `Engineering.md` so that both are complete.

**Execution order:** `SPEC_00_MASTER.md` first (it is self-contained and contains every standard, the numbering map, and the trap that will invalidate the work if missed), then 01 → 04 in any order (they are independent).

| Spec | Gap | Allocated theorem numbers | Instrument |
|---|---|---|---|
| `SPEC_00_MASTER.md` | Standards, numbering, integration map, definition of done, report format | — | — |
| `SPEC_01_G1_SLEW.md` | **CLOSED** — λ slew limit (`Engineering.md` §2.2, §9.1) | `Thm 2.14`, `Cor 2.16` | `SPEC_G1_SLEW.py` 10/10 |
| `SPEC_02_G2_TAU.md` | **CLOSED** — no closed form for `τ*` (`Engineering.md` §2.7, §9.2) | `Thm 7.13`, `Prop 7.12` | `SPEC_G2_TAU.py` 7/7 |
| `SPEC_03_G3_GLR.md` | No exact `O(log T)` GLR (§2.6, §9.3) | `Thm 6.10` / `Prop 6.11` | `SPEC_G3_GLR.py` |
| `SPEC_04_G4_MATRIX.md` | **CLOSED** — general matrix tempo (`Engineering.md` §2.4, §9.4) | `Thm 8.7`, `Cor 8.8` | `SPEC_G4_MATRIX.py` 12/12 |

---

## The premise these specs are built on

Three of the four gaps close by **proving something**, and two of those closures are likely to be **negative results**:

- A slew limit may not be needed at all (remove the parameter).
- `τ*` may provably have no closed form (an impossibility is stronger than a fragile formula).
- An `O(log T)` GLR may provably not exist (which makes the windowed detector *optimal* rather than merely convenient).
- The general matrix tempo may provably admit **no uniform modulus** (non-normal transient growth), which sharpens the design rule from "use positive gains" to "use normal or positive gains".

**A refutation that permanently removes a gap is a complete answer.** The executing model is explicitly authorised — indeed instructed — to return impossibility results. What it must not return is a theorem-shaped guess.

`Papers.md` §10 records **twelve** claims that were refuted during the original work. They were found because every instrument was written to break the paper. The thirteenth would be found too.

---

## What the executing model must not do

1. Do not fit a formula to a measured constant (especially `τ̂ = 18.95`).
2. Do not claim a lower bound without naming the computational model.
3. Do not call a one-step modulus a contraction modulus without checking submultiplicativity.
4. Do not present timing as a complexity proof.
5. Do not leave any of the four items listed as "conjectured" — each must become *proved*, *refuted*, or an explicitly labelled *empirical law*, or be reported as **not closed** with the reason.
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
