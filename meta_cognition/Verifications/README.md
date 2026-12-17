# Verifications — Meta-Cognition

Two documents state what the engine must be and how to build it. Twelve
instruments prove the statements. Seven transcripts record what the instruments
measured. Nothing here is aspirational: every claim in `Papers.md` has a named
instrument, and every instrument writes a transcript you can diff.

```
Verifications/
├── README.md                  this file — the index and the standards
├── Papers.md                  the mathematics: 30 theorems, 61 labelled statements
├── Engineering.md             the build: 9 components, interfaces, budgets, gates
├── instruments/               the twelve executables
├── results/                   their transcripts (generated; do not hand-edit)
└── language_check/            the C++ aliasing and UB demonstrations of §1.2
```

---

## The two documents

**`Papers.md`** — the mathematics. Definitions, assumptions, propositions,
theorems with proofs, complexity, feasibility, and the refuted-alternatives list.
It emits numbers; it does not describe code.

**`Engineering.md`** — the build. §1 the language verdict on mathematical grounds,
§2 the nine components, §3 the acyclic interface graph, §4 one epoch traced, §5
resource budgets and refusal points, §6 the single `unsafe` region, §7 the
dependency-correct build order, §8 the telemetry contract, §9 guarantees and
boundaries, §10 summary.

Read `Engineering.md` §2 alongside `Papers.md` §2–§8: the components are numbered
to match the theorem blocks they discharge.

---

## Instruments

Run any instrument from any directory — each one resolves its own paths and writes
its transcript into `results/`.

| Instrument | Verifies | Transcript |
|---|---|---|
| `SPEC_01_REQUIREMENTS.py` | The eight requirement-level propositions of `Papers.md` §9.0, checked against the requirements themselves rather than against the paper's own theorems | `results/spec_01_requirements.json` |
| `SPEC_02_TEMPO.py` | Tempo averaging: the modulus identity `∏(1−λ_t) = (1−λ̄_T)^T`, the floor invariant under arbitrary tempo sequences, and the log-space accumulation rule (`Thm 2.14`, `Cor 2.16`) | `results/spec_02_tempo.json` |
| `SPEC_03_CALIBRATION.py` | `τ* = (2−λ)/λ`, its independence of the evidence contrast, the drift ceiling, and the admission test (`Lemma 7.11`, `Thm 7.12`, `Cor 7.14`) | `results/spec_03_calibration.json` |
| `SPEC_04_DETECTION.py` | Exact detection: alarm, maximum statistic and change-point localiser, all in `O(log² T)` per epoch with no window (`Thm 6.10`, `Thm 6.11`) | `results/spec_04_detection.json` |
| `SPEC_05_TENSOR_TEMPO.py` | The exact oscillation-seminorm modulus `ρ(Λ) = ½ max_{i,j} ‖Λ_i − Λ_j‖₁` and the `O(K²)` admission rule (`Thm 8.7`, `Cor 8.8`) | `results/spec_05_tensor_tempo.json` |
| `SPEC_06_INDEPENDENT.py` | A second implementation of `Thm 6.10`, `6.11`, `7.12` that shares no code with `SPEC_03` or `SPEC_04` | — |
| `FINAL_AUDIT.py` | The 26 claims behind `Papers.md` §2–§8, grouped `FA1`–`FA9` by subject; the source of the numbers quoted in the paper's verification records | `results/audit.json` |
| `STRESS.py` | Ten adversarial probes: underflow, shock epochs, model-aware adversaries, repeated opportunistic testing | — |
| `END_TO_END.py` | The nine-clause whole-engine audit of `Engineering.md` §9.6 | `results/end_to_end.json` |
| `COMPLEXITY2.py` | The exact flop table (`χ³`), the hull-restriction failure rate, and the Li Chao detector against exact GLR | — |
| `verify_paper.py` | Integrity of `Papers.md` itself: 30 theorems, label uniqueness, §10 status separation, no revision vocabulary, every numeric claim traceable to `results/audit.json` | — |
| `audit_count.py` | The split-sample estimator audit behind §8's `estimator_violations` row: it re-derives the trial count and every violation decision from `AcceptanceRng(77)` and `estimator.rs` in IEEE-754 doubles, so the reported `0 / 49` does not rest on a Rust toolchain being available, and it prints the tightest decision's margin so a reader can see no verdict sits near the threshold | — |

**`instruments/verify_paper.py` is the gate on the paper.** It fails if a theorem
count changes, a label duplicates, a §10 status class disappears, a banned word
appears, or a quoted number has no instrument record behind it. Treat a failure as
a paper defect, never as a test to relax.

---

## Running everything

```sh
cd meta_cognition/Verifications

for f in instruments/SPEC_0*.py; do python3 "$f" || echo "FAILED: $f"; done
python3 instruments/FINAL_AUDIT.py      # expect  ALL CLAIMS VERIFIED
python3 instruments/STRESS.py           # expect  S10 conservation residual <= 1e-12
python3 instruments/END_TO_END.py       # expect  ALL CLAUSES SATISFIED END-TO-END
python3 instruments/COMPLEXITY2.py      # expect  the exact flop table
python3 instruments/verify_paper.py     # expect  ALL INTEGRITY CHECKS PASS
python3 instruments/audit_count.py      # expect  violations=0, trials=49, margin -0.0818

git -C ../.. status --short results/    # expect  empty: transcripts are reproducible
```

`FINAL_AUDIT.py` must run **before** `verify_paper.py`, because the paper's
verification records quote `results/audit.json`. A stale transcript is the one way
to make a passing suite meaningless, which is why the last line checks that the
working tree is clean after a full run.

---

## The six standards the suite holds to

1. **Every claim has an instrument.** A statement in `Papers.md` with no
   corresponding check is not yet a result.
2. **Every instrument searches for the worst case.** Each block states the claim
   and then searches for the input that breaks it, rather than demonstrating a
   case that works.
3. **Tolerances are measured, not chosen.** `1e-16` where the arithmetic is exact
   in rationals; `1e-9` where a floating-point identity is claimed; `2δ` where the
   bound is statistical. No tolerance has been widened to make a test pass.
4. **Negative results are tests.** Where a plausible alternative is false —
   `(1−λ)/(λγ)`, the product-form tempo, the error-stream detector, the hull
   restriction — the suite asserts that it *fails*. A negative theorem is only as
   strong as the test that guards it.
5. **Reproducible.** Seeds are fixed integers, never floats. Two runs produce
   byte-identical transcripts.
6. **No wall clock as evidence.** Timing appears only where the claim is about
   complexity and the counter that matters is a flop count or an operation count,
   not seconds.

---

## `language_check/`

The two C++ demonstrations that decide `Engineering.md` §1, kept because the
language verdict rests on observed compiler behaviour rather than on argument:

- `alias_demo.cpp` — an aliased tempering call compiles with `-O2 -Wall -Wextra`
  and emits **no diagnostic**, producing a belief `0.84` L1/2 away from correct.
  The same call cannot be written in Rust (D2).
- `ub_demo.cpp` — a conservation predicate is **optimised away** at `-O2` and
  reports success unconditionally (`a + b` cannot overflow, so `sum >= a` is
  constant-true). The per-step identity of `Thm 4.2` is checked by exactly this
  kind of predicate (D3).

`run.sh` rebuilds and runs both. This directory is evidence, not part of the
build.
