# Follow-up — C2 Tempo Estimator: two blockers resolved, proceed

Paste this whole file into the **same agent** that reported BLOCKED. It supersedes
nothing; it answers the two items and clears you to build.

---

Your report was correct on both counts. Both are now fixed in the contract, and one
of them was a defect in the prompt rather than in your work. Re-read only the two
changed sections, then build.

## 1. G2.5 — your numerical argument was right; the gate was wrong

Your finding reproduces exactly. On the adapted path `[0.1, 0.9] × 100`:

| Construction | relative error of the exponentiated form |
|---|---:|
| exact effective tempo, best `f64` carrier | `2.1588e-14` |
| other bracket end | `5.2427e-14` |
| G2.5 as originally written | **`≤ 1e-14`** |

Since `(1−λ)^n` is strictly decreasing in `λ`, every other `f64` return is worse, so
the bound was unattainable through the interface by a factor of ~2. That is a
**proof from representation**, not an accumulation problem, and you were right to
escalate rather than widen it.

The defect was mine, and there is a receipt: `Engineering.md` §9.6 already records
the achieved modulus figure as **`6.3e-14`**. A `1e-14` requirement sat below the
specification's own measurement, which is how a gate becomes impossible.

**G2.5 is now tested in log space:**

```
n · ln_1p(−λ̄_T)  =  Σ_t ln_1p(−λ_t)          ≤ 1e-14 relative on the log modulus
```

Measured on your same path with the reference accumulation: relative difference
**`0.0`**, because `ln_1p` is the correctly-rounded primitive for exactly this
quantity. The identity is exact in `ℝ` and representable in `f64` in this form.

**G2.7 carries the other half:**

- `(a)` the underflow criterion — `T = 4000, λ ≈ 0.4`: log-space `0.378484`, product
  form `1.0`, product form not exposed in the API.
- `(b)` the exponentiated criterion — `(1−λ̄_T)^T` vs `exp(Σ ln_1p(−λ_t))`,
  `≤ 1e-13` relative, over **≥ 200 000** epochs total, where the direct power
  degrades and a longer horizon makes the degradation visible rather than
  case-dependent.

So: the modulus identity is verified where it is representable, and the
exponentiation is verified where *that* is representable. Neither gate is weakened —
each moved to the form in which the claim can actually be measured.

**Do not** attempt to meet `1e-14` on the exponentiated form with more careful
arithmetic. Your table already shows the ceiling is `2.16e-14`; the obstruction is
the return type, not the summation.

## 2. `MetaError` — you may extend it, additively

`BadDesignPoint` and `InsufficientResiduals` are not in C1's enum. `HARNESS.md` §1
Law 1 now carries a **purely additive extension** exception, and it covers exactly
this case. All four conditions must hold:

1. **Additive only.** Append the variants; remove, rename, or alter nothing. Do not
   touch the existing `Display` arms.
2. **Yours alone.** Each new variant is your component's refusal, named in your
   prompt's refusal table, unreachable from any other component.
3. **Nothing else changes** in `types.rs`. Quote the added lines **verbatim** in the
   PR body so the diff is auditable without opening the file.
4. **The crate still builds** and every existing test still passes, including
   `tests/memory_contract.rs`, `tests/unified_contract.rs` and
   `tests/meta_cognition_c1_belief.rs`.

What you may **not** do — and this is the reason the exception exists rather than a
blanket permission:

- reuse `BadTempo` for a bad design point; a caller reading the error would be told
  the tempo is out of range when the tempo was never the problem;
- reuse `BadEvidence` for a short residual buffer; same fault, different meaning;
- add a **new public parameter, function, field, or constant** to `types.rs`. That is
  Law 7 territory and needs a theorem, not an exception.

An `Err` whose documented meaning is false is worse than no `Err`, because it sends
the next agent to the wrong file.

## 3. Proceed

Everything else in `META_COGNITION_C2_TEMPO.md` stands unchanged. In particular:

- **G2.6 stays as written.** The floor invariant over 3000 arbitrary tempo paths is
  not a test of your code; it is a test that the *absence* of a slew limit is safe,
  which is the whole content of `Engineering.md` §9.1. If it ever fails, go to
  `HARNESS.md` §2 rung 3 with a proof — that would be a finding about the
  mathematics, and it is the one gate in this component that is allowed to surprise
  you.
- **G2.2, G2.3, G2.4, G2.8, G2.9** are unchanged and all attainable: the reference
  instrument passes 10/10.
- **No slew limit, no product-form accumulator, no `γ`.** Law 7.

Do not open the PR until all ten gate items pass at these thresholds, with measured
values pasted into the PR body. Then the six sections of `HARNESS.md` §6, and sign
off **CONFORMANT**.

Your escalation was the right call: the gate was impossible, you proved it, and you
did not quietly widen it or claim a pass. That is exactly the behaviour Law 4 is
supposed to produce. Now build it.
