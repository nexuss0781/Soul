# SPEC 00 — Master Harness: Closing the Four Gaps

**You are the executing model. Read this file completely, then execute SPEC 01–04 in order.**

This file is self-contained. You do not need any conversation history. Everything you must know about the existing work, the standards it is held to, and the trap that will destroy your output if you fall into it is in this file.

---

## 1. Your assignment in one paragraph

Two documents exist in `meta_cognition/Verifications/`:

- **`Papers.md`** — a mathematical paper (~10,150 words, 24 theorems, all with proofs and verification records) defining a formal architecture for meta-cognition.
- **`Engineering.md`** — a build specification (~6,000 words) decomposing that paper into nine components, with a Rust language verdict.

At the end of `Engineering.md`, §9 honestly lists **four items that currently have no theorem**. Your job is to close all four, then propagate the results back into both documents so they are complete and mutually consistent. You work in four focused passes (SPEC 01–04), one per gap.

**Your output is not "a discussion of" these gaps.** It is: theorems with proofs, or impossibility results with proofs, or measured empirical laws with stated precision, each labelled with its epistemic status. Prose that gestures at an answer is a failed submission.

---

## 2. The four gaps, and the *only* acceptable closures

Read this table before anything else. It tells you what a passing answer looks like. Note carefully that **three of the four gaps close by proving something, and two of those closures are negative results** — a refutation that forever removes the gap is a complete answer, and is strictly preferable to a hand-wave that pretends the gap is gone.

| Gap | Location | What "closed" looks like | Trap |
|---|---|---|---|
| **G1 — λ slew limit** | `Engineering.md` §2.2, §9.1 | A **theorem** bounding how fast `λ` may move without violating Thm 2.5 / Thm 4.3, giving `δ_λ` a *derived* value and removing it from the free-parameter list. | The obvious move is "assert a slew limit is safe". That is not a theorem. You must *derive* the constraint from the contraction and floor invariants, or **prove no such limit is needed** (which is also a closure). |
| **G2 — τ\* has no closed form** | `Papers.md` §7.7 note; `Engineering.md` §2.7, §9.2 | Either a **derivation** of `τ*` from primitive quantities (`λ`, `γ`, `K`, prior), or a **proof that no closed form exists** in the required class / that `τ*` is *not* identifiable beyond the 1-D MLE — with the consequence stated. | You have already measured `τ̂ ≈ 18.95` at `γ=0.5` and `τ̂ ≈ 6.45` at `γ=1.5`, and you know `1/(1−λ)=1.11` and `λ/(1−λ)=0.105` **do not** fit. Do not force a fit to 18.95. That number is one sample from one regime; a formula tuned to it is worthless. |
| **G3 — no exact O(log T) GLR** | `Papers.md` §8.3 item 2; `Engineering.md` §2.6, §9.3 | Either an **exact O(log T)** algorithm with proof, or a **lower bound** proving `Ω(T)` (or `Ω(T/log T)`, etc.) is necessary — i.e. the conjecture is *false* and the windowed detector is optimal. | Suspicion: the `(ΔP)²/(2Δt)` form looks non-decomposable, and a lower bound in the algebraic-decision-tree or cell-probe sense is the natural route. **Do not claim O(log T) unless you have a real algorithm** — the current paper already records *four* failed GLR reductions. A fifth guess would be worse than the honest bound. |
| **G4 — general matrix tempo** | `Papers.md` §8.3 item 1, Thm 8.6; `Engineering.md` §2.4, §9.4 | Either the **exact contraction modulus** for a non-positive gain `Λ` whose image stays positive, or a **proof that no single modulus exists** (i.e. the contraction constants are not attainable/uniform), reducing the design rule to the proved positive case. | You already know the Birkhoff constant fails (69/2000 trials exceed it). The question is *what replaces it*. The Hilbert metric is a Finsler metric with a known contraction theory; the induced operator seminorm of `Λ` on the log-coordinate **oscillation seminorm** is the natural candidate — investigate before concluding. |

**Standing rule for all four:** if the mathematics genuinely does not close a gap, your closure is the **impossibility proof plus the operational substitute**, clearly labelled. That is a complete answer. Fabricating a theorem is the only disqualifying outcome.

---

## 3. The standards you must meet (read `Papers.md` §1.5 and §10 first)

You are writing into a document with an established and unusually strict culture. Violating it produces output that will be rejected even if the mathematics is correct.

### 3.1 Epistemic labelling is mandatory

Every statement must carry exactly one of these labels, used as the existing documents use them:

- **Proved** — a theorem with a complete proof.
- **Derived** — a design equation following from a theorem, not a claim about nature.
- **Observed / Empirically established** — a measurement with a stated finite-precision bound; never called a theorem.
- **Conjectured** — explicitly open, with the reason it is open.
- **Refuted** — tried, measured, and false. Recorded *because* it failed.

### 3.2 Evidence discipline

- Every equality-type claim asserts a **relative tolerance ≤ 10⁻⁹** and **reports the observed residual**.
- Every theorem carries a **verification record**: what was measured, at what size, and the number obtained.
- If an identity is exact in exact arithmetic but shows a floating-point residual, say so and state the magnitude. (Precedent: Cor 4.4 was verified in **exact rational arithmetic** because `1−(1−λ)^t` underflows to exactly `1.0` in `f64` at `t ≥ 1000`. Verify in exact arithmetic when the quantity is exact; do not let double-precision underflow masquerade as a theorem being false.)
- Never cite a number you did not compute in this run, unless you recompute it.

### 3.3 Prohibited language

The document's author forbids programming-process expressions. **Do not write**: "tests pass", "CI green", "all tests pass", "the build succeeded", "ship it". Write instead: "verified", "the instrument reports", "the measured residual is", "the audit records".

Also prohibited: calling a measurement a theorem; calling a conjecture proved; presenting a fitted constant as a derivation.

### 3.4 Style

- Pure mathematics: definitions, assumptions, propositions, lemmas, theorems, proofs, remarks, verification records.
- LaTeX for all mathematics (`$...$` inline, `$$...$$` display). Markdown tables for rate/complexity/comparison tables.
- Theorem numbering continues each document's existing scheme (see the numbering map in §4 below).
- Bold lead-ins: `**Theorem 8.7 (short name).** *italic statement.*` followed by a blockquote proof `> **Proof.** ... $\square$` and a blockquote verification record.
- Do not use emoji, exclamation marks, or rhetorical flourish.

---

## 4. Numbering map — do not collide

**`Papers.md` currently ends at:** Thm 8.6, Prop 8.4, Cor 7.10, Def 7.7, Lem 2.4.

| New material | Allocate |
|---|---|
| G1 (slew limit) | `Papers.md` **§2.6′**, `Thm 2.14`, `Cor 2.15` — it belongs with the tempo, not with engineering |
| G2 (τ\*) | `Papers.md` **§7.8**, `Thm 7.11` (+ `Prop 7.12` if you need a negative) |
| G3 (GLR) | `Papers.md` **§6.4**, `Thm 6.10` (algorithm) and/or `Prop 6.11` (lower bound) |
| G4 (matrix tempo) | `Papers.md` **§8.4**, `Thm 8.7` (+ `Cor 8.8` if needed) |

`verify_paper.py` auto-discovers numbered theorems, so new numbers will be picked up. **Check that no number you add already exists.**

---

## 5. Existing structure you must integrate with

### 5.1 `Papers.md` section map

```
§0  Problem + requirement table
§1  Notation, Axiom A, falsifiability note (§1.5 — the evidence standard)
§2  Tempered projection: Prop 2.2 (log-affinity), Thm 2.5 (contraction),
    Thm 2.6 (bounded influence), Prop 2.8 (Hölder), Thm 2.9 (tempo=Riccati),
    Prop 2.12 (residual non-identifiability), Thm 2.13 (identifiability)
§3  Tensor belief: Prop 3.1, Thm 3.2 (synergy=KL), Thm 3.3, Thm 3.4 (MPS)
§4  Conservation, no-collapse, repair: Thm 4.2, Thm 4.3, Cor 4.4, Thm 4.5
§5  Learning: Thm 5.2 (Catoni), Thm 5.3 (rate ladder), Thm 5.4
§6  Monitoring: Thm 6.2 (Ville), Thm 6.3 (GLR suffix-min), Prop 6.6
    (monitor residuals not errors), Prop 6.8, Cor 6.9 (windowed exactness),
    Thm 6.5 (effort), Rem 6.7 (no fourth knob)
§7  Composite + teacher: Thm 7.1 (joint contraction), Thm 7.2 (necessity),
    Thm 7.3 (calibration cert), Thm 7.4 (reinforcement), Thm 7.5 (drift),
    Cor 7.6 (five levers), Def 7.7, Thm 7.8 (affect≠gain), Thm 7.9 (τ* identifiable)
§8  Limits: Prop 8.1–8.4 (negative results), Thm 8.5 (no adaptive gain),
    Thm 8.6 (tensor tempo, positive gains), §8.3 open items
§9  End-to-end audit (§9.0 gap-closure table, §9.1 closed loop)
§10 Proved / Derived / Conjectured / Observed / Refuted ledger
§11 Conclusion
Appendix A: instruments; Appendix B: provenance
```

### 5.2 `Engineering.md` section map

```
§1  Language verdict (D1–D5) — Rust
§2  Nine components C1..C9 (+C3b), each: discharges / owns / interface /
    spec / failure modes prevented
     §2.2 C2 Tempo — contains the λ slew limit (G1 lives here)
     §2.4 C3b Tensor — contains the positive-gain restriction (G4 lives here)
     §2.6 C5 Detector — contains window sizing (G3 lives here)
     §2.7 C6 Calibrator — contains the τ̂ no-closed-form note (G2 lives here)
§3  Interface graph (acyclic, justified by Thm 7.1)
§4  Per-epoch execution trace
§5  Resource budgets + REFUSAL points
§6  The one unsafe region (MPS)
§7  Build order (8 stages; Stage 6 has a mandatory negative test)
§8  Telemetry table
§9  Honest limits — THE FOUR ITEMS YOU ARE CLOSING
§10 Summary
```

---

## 6. The specific trap that will destroy your output

**The four gaps were left open deliberately, by an author who had already refuted twelve of his own claims.** `Papers.md` §10 lists twelve refutations. They were found because every instrument was written *to break the paper*, not to confirm it.

If you produce four plausible-sounding theorems that fit the existing numbers, you will have produced the thirteenth, fourteenth, fifteenth and sixteenth refutations — and someone will find them.

Before you submit any closure, run this check on yourself:

1. **Did I prove it, or did I fit it?** If your formula for `τ*` is calibrated to reproduce `18.95`, delete it. A formula must be derived from `(λ, γ, K, prior)` and *then* compared to `18.95` as a prediction — and if it predicts `19.0`, say so as a prediction; if it predicts `2.1`, say the prediction fails and investigate why.
2. **Is my lower bound a real lower bound?** For G3 you must specify the **computational model** (algebraic decision tree? cell probe? pointer machine? word RAM?) before claiming `Ω(·)`. A "lower bound" with no model is not a result.
3. **Does my modulus actually bound the ratio?** For G4, `ρ = max_{x,y} d_H(Λx,Λy)/d_H(x,y)` is a *definition*, not a theorem. A theorem says the modulus is *attained* and that *iterating* it gives `ρ^n`. Check whether `d_H(Λⁿx, Λⁿy) = ρ^n d_H(x,y)` — if not, `ρ` is not a contraction modulus and your theorem is false.
4. **Did I check the exact-arithmetic case?** For G1, the slew limit interacts with `(1−λ)^t` underflow (see Cor 4.4). Verify in rationals where relevant.
5. **Would the author's own audit break this?** Write, for each new theorem, the single most likely counterexample, and test it.

---

## 7. Environment and tooling

- Python 3 with `numpy` and `scipy` are available (`pip install --break-system-packages numpy scipy` if missing). `g++` is available for any language-behaviour checks.
- Work in `/home/user/Soul/meta_cognition/Verifications/`.
- Instruments are plain Python scripts that print a verdict and optionally write JSON. Follow the existing style exactly:
  - `FINAL_AUDIT.py` — 26 checks, prints `[PASS]`/`[FAIL]`, ends `ALL CLAIMS VERIFIED`
  - `STRESS.py` — 12 stress blocks, ends with a pass count
  - `GAP_CLOSURE.py` — 8 checks, ends `ALL GAPS CLOSED`
  - `END_TO_END.py` — 9 contract clauses, ends `VERDICT: ALL CLAUSES SATISFIED END-TO-END`
  - `verify_paper.py` — structural audit of `Papers.md`, ends `ALL INTEGRITY CHECKS PASS`
- **Create a new instrument per gap**: `SPEC_G1_SLEW.py`, `SPEC_G2_TAU.py`, `SPEC_G3_GLR.py`, `SPEC_G4_MATRIX.py`. Each must print a clear verdict line.

---

## 8. Definition of done (all must hold)

1. Four gaps closed, each with an explicit label (theorem / impossibility / empirical law / refuted conjecture).
2. `Papers.md` extended with the new sections and theorems, numbered per §4, each with proof + verification record.
3. `Engineering.md` §9 **rewritten**: no longer "these have no theorem" but "these are resolved; here is what changed", plus a new honest-limits list for anything genuinely still open (which may now be empty, or may contain new smaller items — do not hide them).
4. `Papers.md` §10 ledger updated: items move from *Conjectured* to *Proved* or *Refuted*; new refutations recorded.
5. Four new instruments created, each with a verdict line; all existing instruments still pass.
6. `verify_paper.py` passes; new theorems appear in its inventory.
7. A short **CHANGELOG** section at the end of `Engineering.md` §9 summarising, in one table, gap → closure type → theorem number → measured evidence.

---

## 9. Report format when you finish

Print, in this order:

1. A table: gap, closure type (Theorem / Impossibility / Empirical / Refuted), new theorem number, one-line statement, verification number.
2. The output of each of the four new instruments (verdict lines).
3. The output of `verify_paper.py` (final lines only).
4. Anything you **could not** close, stated plainly with the reason.
5. A list of every claim you refuted along the way.

Now read **SPEC 01** and begin.
