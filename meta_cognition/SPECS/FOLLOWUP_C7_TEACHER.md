# Follow-up — C7 Teacher Interface: both anchors were rounded draws, corrected in closed form, finish the sign-off

Paste this whole file into the **same agent** that reported BLOCKED on G7.1 and
G7.4. It re-anchors both gates and clears you to open the conformance PR.

---

Your report is correct in every number. I reproduced all four of them and both
fresh-seed pass rates. **The gates were wrong, not your implementation** — the same
defect class as G2.5 (PR #25), and it now has a standing rule in `HARNESS.md`.

Both anchors were copied out of `FINAL_AUDIT.py` as **rounded Monte-Carlo draws**
and then used as if they were exact values. `audit.json` still shows them that way:

```text
FA9.1 -> [True, 'H(S|O)=0.4688 bits']
FA9.2 -> [True, '|posterior mean - true| = 0.0002']
```

`0.4688` is `0.4687964720561333` written to four decimals. `0.0002` is
`0.00015059137098116793` written to one significant figure. Neither is the quantity
the gate names.

## 1. G7.1 — the exact value is `h(0.1)`, and `0.4690` is its correct rounding

Channel quality `q = 0.9`, uniform prior, so `Pr(o=1) = ½`, `Pr(S=1|o=1) = q`,
`Pr(S=1|o=0) = 1−q`. Therefore

```
H(a*|o) = ½·h(q) + ½·h(1−q) = h(1−q) = h(0.1) = 0.4689955935892812…
```

| | value |
|---|---|
| exact | `0.4689955935892812` |
| FA9.1 plug-in (400 000 draws) | `0.4687964720561333` — low by `1.99e-4` |
| old band `0.4688 ± 1e-4` | `[0.4687, 0.4689]` — **exact value outside by `9.5594e-5`** |
| fresh seeds landing in the old band | **5.5 %** (400 independent runs, measured) |

Your `9.56e-5` and your `5.5 %` both reproduce exactly.

**G7.1 now reads `0.4690` to `1e-4`.** `0.4690` is `h(0.1)` correctly rounded to
four decimals — the old `0.4688` was `FA9.1` correctly rounded to four decimals. Same
precision, same `1e-4` tolerance, anchor moved from the draw to the value.

- `|h(0.1) − 0.4690| = 4.4064e-6`, inside `1e-4` with **22× margin**
- band `[0.4689, 0.4691]`, exact value `9.5594e-5` above the lower edge and
  `1.0441e-4` below the upper — inside on both sides
- **the base-mismatch check still bites:** the natural-log value at `q = 0.9` is
  `0.3250829733914482`, `0.1439` from the anchor, over three orders outside the band.
  Your §8 diagnostic is preserved and now states the number

## 2. G7.4 — the deviation is a deterministic prior bias, and `2e-4` is below it

With `Beta(a0, b0) = Beta(1, 1)` as `FA9.2` fixes, `n = 4000`, `p = 0.07`:

```
E[ê] − p = (a0(1−p) − b0·p) / (a0+b0+n) = (0.93 − 0.07)/4002 = 0.86/4002 = 43/200100
         = 2.1489255372313844e-4
```

| | value |
|---|---|
| exact deviation | `43/200100 = 2.1489255372313844e-4` |
| old requirement | `≤ 2e-4` |
| excess | `1.4893e-5` — **1.074× the limit** |
| FA9.2 plug-in (3000 replicates) | `0.00015059137098116793` |
| fresh seeds landing at `≤ 2e-4` | **41 %** (400 independent runs, measured; your ≤42 %) |

This is the decisive point: your test feeds **exactly** `k = 280` errors, so the
deviation is a *fixed rational*, not an estimate. Nothing stochastic remains to
average away. `E[ê] = 281/4002` exactly, and `(ê − 0.07)` is `43/200100` exactly, in
the infinite-replicate limit and in any finite one.

**G7.4 now reads: `ê = 281/4002`, hence `|ê − 0.07| = 43/200100 =
2.1489255372313844e-4`, to `1e-15`.**

That is a **strengthening, not a widening.** The old `≤ 2e-4` accepted any value in
`[0, 2e-4]` — including a wrong estimate that happened to land there — and accepted
none that a conforming implementation could produce. The new form pins one exact
rational to `1e-15`; measured in `f64` the deviation differs from `43/200100` by
`7.35e-18`, so `1e-15` has 136× headroom while still rejecting anything but the
correct arithmetic. **No threshold was relaxed to admit a value** — `HARNESS.md`
Law 6 forbids that, and this gate does not do it.

Your test already asserts `(estimate − expectation).abs() <= 1e-15`, which is the
same statement. Only the second assertion changes.

## 3. What changed in the contract

| File | Change |
|---|---|
| `META_COGNITION_C7_TEACHER.md` §7 | **G7.1** → `0.4690` to `1e-4`; **G7.4** → exact rational to `1e-15` |
| `META_COGNITION_C7_TEACHER.md` §4 item 3 | prose now quotes `h(0.1)` exactly and labels `0.4688` as evidence |
| `META_COGNITION_C7_TEACHER.md` §8 | anchor table with exact vs draw, plus the corrected `0.3250829733914482` log-base figure |
| `Papers.md` Thm 7.2 quantitative form | exact `h(0.1)` derived; `0.4688` retained **only** in the verification record, labelled as FA9.1's plug-in estimate |
| `Engineering.md` §2.8 | same correction |
| `META_COGNITION_HARNESS.md` Law 7 | **new corollary: a gate anchor is the exact value of the quantity the gate names, never a rounded measurement of it** |

`FA9.1` and `FA9.2` themselves are untouched — their tolerances (`> 0.4`,
`< 0.01`) are correct for what they check. Only the act of copying their formatted
output into a gate was wrong.

`FINAL_AUDIT.py` re-run here: **ALL CLAIMS VERIFIED**. `verify_paper.py` re-run:
**ALL INTEGRITY CHECKS PASS**, 30 theorems, 740 lines.

## 4. What to do now

1. Re-read `META_COGNITION_C7_TEACHER.md` §7 and §8 as amended.
2. In `tests/meta_cognition_c7_teacher.rs`:
   - `g7_1_…`: assert `(h - 0.4690).abs() <= 1e-4`, and update the printed
     requirement text. Keep the monotonicity and symmetry assertions as they are —
     they pass.
   - `g7_4_…`: keep the `expectation` assertion; replace
     `deviation <= 2e-4` with an assertion that `deviation` equals
     `43.0 / 200100.0` to `1e-15`, and update the printed requirement text.
   - Do **not** touch the other six gate tests or the six refusals. They pass.
3. Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, the debug
   suite, and the release suite. Paste every result — including the two gates you
   are fixing, with their measured values.
4. Open `feat(meta-cognition): C7 teacher interface` with the six sections of
   `HARNESS.md` §6 and sign off **CONFORMANT**. The earlier BLOCKED sign-off is
   superseded by this file; quote the two new measured values in the body.

`cargo` is unavailable in this sandbox, so the suite runs are yours. Everything
above is arithmetic I reproduced independently; where I could not run your toolchain
I say so rather than assume it.

## 5. Standing rules for this chain

- **Reproduce the arithmetic, never the rounding.** A number formatted by an
  instrument is evidence about a quantity, not the quantity. Derive gate anchors in
  closed form and state them to full precision — this is now Law 7 in
  `HARNESS.md`.
- **A gate that no conforming implementation can meet is a specification defect.**
  Prove it, quote both conflicting lines, escalate. Do not widen it, do not hedge,
  do not return a partial pass. You did exactly that here and on G2.5 and G4.5.
- **A `≤` bound replaced by an exact pin is a strengthening.** Say which one you
  are doing and show the numbers, so nobody has to guess whether a threshold moved.
