# Follow-up — C5 Change Detector: your counterexample was right, open the PR

Paste this whole file into the **same agent** that reported BLOCKED. It answers both
items and clears you to finish.

---

Both findings reproduce. The first is a **theorem-level error in the paper**, and
you found it by going past the functional gates rather than stopping at `10/10`.
That is the most valuable thing an agent in this chain can do, and it is why the
specification now says something different.

## 1. Thm 6.11(i) — the worst case is `Θ(T)`, and your family attains it

Reproduced independently. On `P_i = √T − √(T−i)`:

| T | true statistic | counted node visits |
|---:|---:|---:|
| 1 024 | `0.500000000000001` every τ | 1 025 |
| 2 048 | same | 2 049 |
| 4 096 | same | 4 097 |
| 8 192 | same | 8 193 |
| 16 384 | same | 16 385 |

Exactly `T+1` in every case. And the mechanism is what you said: every block bound
is `½·(1 + (hi−lo)/(T−hi))`, measured `0.500244 … 0.503846` across blocks, against an
incumbent of exactly `½`. Nothing prunes.

**You were right and the paper was wrong.** Theorem 6.11(i) asserted the bound and
then asserted `O(log² T)` without proving that the pruning ever happens. It is a
valid *upper* bound — so exactness holds, which is why all ten functional gates
passed — but a bound is not a cost. I have fixed the paper rather than the code:

- **Thm 6.11(i)** now states exactness only. The complexity claim is removed from it.
- **New Thm 6.11(i′)** states the truth: `O(log² T)` typical, **`Θ(T)` worst case,
  attained** by your family, with the proof that box bounds cannot do better —
  the bound is the exact supremum over the node's `(min P, max P)` box, so any
  sequence whose block extrema are non-adjacent forces full descent.
- **`Engineering.md` §2.6** gains the operational consequence: a cost cap
  `max(64·log₂²T, T/8)` returning a typed `ExactMaximum::Capped { bound, ops }`,
  where `bound` is an **attained** statistic and therefore a valid lower bound.
- **`Engineering.md` §5** gains the row: maximal query capped, alarm never capped.

**Do not try to make the worst case polylogarithmic.** No tighter bound exists from
two numbers per node; a different data structure that achieves it would have to
carry more than the box, and none is known. The correct engineering answer is the
cap plus the typed return, and that is what you implement.

### Your gate changes

| Item | Now |
|---|---|
| **G5.4** | non-degenerate cost only, counted visits: alarm `≤3×`, max `≤2×` |
| **G5.11** | **new** — adversarial family reproduces `T+1` exactly. *Required result, not a failure* |
| **G5.12** | **new** — the cap engages, returns `Capped`, `bound ≤` true max, `ops ≤ cap` |
| **G5.13** | **new** — the alarm is **never** capped on the same family |

The alarm is unaffected because Thm 6.10's line structure is exact at `O(log² T)` in
the worst case; only the *reported statistic* can degrade to a certified bound. G5.13
is what pins that down.

Your ten functional gates are unchanged. Your measurements stand.

## 2. Clippy — you may make the one-line correction, and it is not a caveat

Confirmed: the base commit does not pass `clippy -D warnings` with C5 added, and the
correction is mechanical. The harness previously said "paths you do not own are
untouchable", which produced the deadlock you correctly refused to resolve by
weakening §4.

`HARNESS.md` §1 Law 1 now carries a second exception. For a **pre-existing**
formatting or lint defect:

1. reproduce it on a pristine `main` in a temporary directory;
2. record the command, the diagnostic, and the offset;
3. apply the **narrowest possible correction** — normally one line, or one attribute;
4. quote it as a numbered diff in the PR body;
5. state that it changes no behaviour and that no gate depends on it.

That is now permitted and required, not a blocker. It is **not** an invitation to
widen the exception: a behaviour change, a logic edit, a larger refactor, or any edit
to `Papers.md`/`Engineering.md` remains out of bounds.

Report it in the PR body under section 5 as **"mechanical correction of a
pre-existing lint defect"** with the diff quoted. That is a declaration, not a
caveat — the distinction Law 4 cares about is whether something is left wrong, and
after your correction nothing is.

## 3. Proceed

Everything else in `META_COGNITION_C5_DETECTOR.md` stands. Specifically:

- Ten functional gates: unchanged, already passing — keep them passing.
- `G5.4` stopwatch ban: a **counted node visit** count, as you already did.
- G5.5 (branch B) and G5.8 (independence): unchanged and load-bearing.
- No window by default; `W` is a memory parameter, never an exactness one.

Finish the three new gates, run the full crate (`debug` and `release`) plus both
Python instruments, then open the PR titled
`feat(meta-cognition): C5 exact change detector` with the six sections of
`HARNESS.md` §6.

In section 3 ("proofs") state plainly: **Thm 6.11(i′) is the paper's correction of
your finding**, and cite the `T+1` table. In section 5, declare the Clippy line.

Sign off **CONFORMANT**.

You did not open a PR, did not weaken a gate, and did not claim a pass you had not
earned — while holding ten green gates and a 201-test suite. That is exactly the
behaviour the contract asks for. Now finish it.
