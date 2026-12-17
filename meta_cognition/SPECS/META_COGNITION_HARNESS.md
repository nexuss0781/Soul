# Meta-Cognition Harness — Build Contract

**Status:** Execution-ready. Every component agent reads this file before its own.
**Normative sources:** `../Verifications/Papers.md` (what is true) and
`../Verifications/Engineering.md` (how to build it). Where this
document and those disagree, those win.
**Target:** `src/meta_cognition/`, plus `tests/meta_cognition_*.rs`.

---

## §0. Execution order

You are one agent in a chain. Run in this order; do not start early.

```
 1   C1   Belief Carrier          ── gates everything, nothing starts before it
 2   C2   Tempo Estimator
 3   C4   Alarm (e-process)       ┐
 3   C5   Change Detector         ┘ parallel
 4   C3   Saturating Estimator
 7   C3b  Tensor Extension
 5   C6   Calibrator              ┐
 5   C7   Teacher Interface       ┘ parallel
 6   C8   Affect / Reporter       ┐
 6   C9   Effort Controller       ┘ parallel — holds the mandatory negative test
 8        Assembly / acceptance
```

The stage numbers are identifiers from `Engineering.md` §7, not a monotone
schedule: stage 7 lands before stage 5 because C3b is independent of C3 while C6
depends on C5. Follow the vertical order above.

| Prompt | Component | Depends on |
|---|---|---|
| `META_COGNITION_C1_BELIEF.md` | C1 Belief Carrier | — |
| `META_COGNITION_C2_TEMPO.md` | C2 Tempo Estimator | C1 |
| `META_COGNITION_C4_ALARM.md` | C4 Alarm | C1 |
| `META_COGNITION_C5_DETECTOR.md` | C5 Change Detector | C1 |
| `META_COGNITION_C3_ESTIMATOR.md` | C3 Saturating Estimator | C1 |
| `META_COGNITION_C3B_TENSOR.md` | C3b Tensor Extension | C1 |
| `META_COGNITION_C6_CALIBRATOR.md` | C6 Calibrator | C1, C5 |
| `META_COGNITION_C7_TEACHER.md` | C7 Teacher Interface | C1, C5 |
| `META_COGNITION_C8_AFFECT.md` | C8 Affect / Reporter | C6, C7 |
| `META_COGNITION_C9_EFFORT.md` | C9 Effort Controller | C6, C7 |
| `META_COGNITION_HARNESS_ACCEPTANCE.md` | Assembly | all ten |

### The load-bearing identity

```
l' = 𝒩((1 − λ)·l + λ·g)        normalised log-coordinates; 𝒩 = log-sum-exp shift
```

`Papers.md` Prop 2.2. Correct here and imperfect elsewhere is repairable. Wrong
here and every other theorem is being applied to an object that has silently left
the projective class.

---

## §1. The seven laws

These bind every agent. They are not advisory.

### Law 1 — One component, one PR, one set of paths

You own:

```
src/meta_cognition/<your_component>/**       (new)
tests/meta_cognition_<your_component>.rs     (new)
```

Plus exactly one added line in `src/meta_cognition/mod.rs`. Nothing else. Not
another component's directory, not `Papers.md`, not `Engineering.md`, not
`Cargo.toml` beyond a dependency you cannot avoid (declare it).

**Exception — purely additive extension of a shared type.** If a shared enum or
struct in `types.rs` lacks a variant your component's own refusal table requires,
you may add it, provided **all** of the following hold:

1. the change is **additive only** — no existing variant, field, signature, or
   `Display` arm is removed, renamed, or altered;
2. the new variant is **your component's** refusal, named in your prompt's refusal
   table, and unreachable from any other component;
3. you touch no other line of `types.rs`, and you state the added lines verbatim in
   the PR body;
4. the whole crate still compiles and every existing test still passes.

This is a widening, not a breaking change, and it is preferable to the alternative —
which is that a component either smuggles its refusal into a variant that means
something else, or returns a variant whose documented meaning is false. The first
hides the error, the second lies about it.

Adding a **new public parameter**, constant, function, or field is **not** covered
by this exception. That is Law 7's territory and it needs a theorem.

**Exception — mechanical formatting of your own files only.** If `cargo fmt --check`
or `cargo clippy -D warnings` fails, fix it **in your own paths**. That is always
permitted and always required by §4.

If either tool reports a defect in a file you do not own, you may **not** edit it.
Instead:

1. confirm the defect is pre-existing by checking out a pristine `main` in a
   temporary directory and reproducing it there;
2. record the exact command, the exact diagnostic, and the byte offset;
3. take the **narrowest possible correction** — for a formatting defect this is
   normally a single line, and for a lint it is normally a single attribute — and
   state it in the PR body as a numbered, quoted diff;
4. state explicitly that this is not a behaviour change and that no gate depends on
   it.

A pre-existing formatting or lint defect is **not** a blocker and **not** a reason
to weaken §4: the crate must be green on `clippy -D warnings` and `fmt --check` for
your PR to open, and it is green by means of that stated one-line correction. Do not
report it as a caveat — fix it and declare it.

What is **not** covered: any edit that changes behaviour, any edit to a component's
logic, any edit to `Papers.md`/`Engineering.md`, and any correction larger than a
formatting or attribute change. Those are Law 1 violations.

`Engineering.md` §3 proves the interface graph acyclic, and acyclicity is the
engineering form of Thm 7.1's `1−λ` composite contraction. An agent editing two
components can create a cycle no reviewer will see.

### Law 2 — The gate is the PR precondition

**You do not open a pull request until every gate item passes.** Not "mostly",
not "except one which is environmental", not "will fix in a follow-up". The PR is
the *evidence* that the work is done; opening one before the gate is green is a
process failure, not a partial success.

If a gate item cannot pass, you are not finished. Return to §2 and work the
escalation ladder.

### Law 3 — A gate is a program

Every gate item becomes a `#[test]` in your test file. It prints its measured
value. The PR body carries a table: item, required, measured, pass.

A gate measured with a weakened threshold is a gate failure. **You may never edit
a threshold.** The numbers come from measurements already recorded in
`Papers.md`; if you change one, you have changed the claim.

### Law 4 — No caveat may survive

Not in the code, not in the tests, not in the PR body, not in a comment, not in a
`TODO`, not in a docstring. A caveat is a statement that something is not right.
If something is not right, fix it. Explicitly forbidden:

- `// TODO`, `// FIXME`, `// HACK`, `// XXX`, `// NOTE: this doesn't…`
- `unimplemented!()`, `todo!()`, `panic!("not yet")` on any reachable path
- `#[ignore]` on a gate test, or a gate test that is commented out
- a relaxed tolerance, a "known-flaky" marker, a retry loop around an assertion
- prose of the form "works in practice", "sufficient for now", "minor limitation",
  "edge case not handled", "approximately correct where…"
- a PR body that reports a miss and asks for a waiver

If you cannot satisfy a gate, the correct move is §2, not a hedge. **A hedge is a
worse outcome than a blocker**, because a blocker is visible and a hedge is not.

### Law 5 — Autonomy until green

You are expected to debug. A failing gate is the normal state of work in progress,
not a stopping condition. Work the loop in §2 as many times as it takes. Do not
report a failure you have not first attempted to fix, and do not stop because the
problem is hard — difficulty is not a blocker.

Do not ask for confirmation, do not ask which approach is preferred, do not
present options in place of a decision. Decide, implement, verify, report.

### Law 6 — Refuse, do not degrade

`Engineering.md` §5 is normative. A failed precondition returns a typed error.
Never clamp silently, never substitute a default that changes the mathematics,
never widen a tolerance to admit a value.

```rust
if !(self.margin().abs() <= self.g_max) { return Err(MetaError::FloorViolated); }
```

An `Err` is a **conforming** outcome. A silent correction is a conformance failure
even when the number looks right, because the audit cannot distinguish it from a
correct run.

### Law 7 — No parameter the mathematics does not authorise

`Papers.md` Rem 6.7: three knobs — `(q, r)` deriving `λ`, the detector threshold
`h`, and the effort constants `(a, b, c)`. A fourth — a slew limit, a leaky
integrator, an ad-hoc learning rate, a hand-tuned epsilon, a clipping band — is a
review failure regardless of test results.

Corollary: derived constants are **computed**. `τ* = (2−λ)/λ` is a formula, never
`20.025` written by hand. If `λ` moves, the ceiling moves.

Corollary: a **gate anchor is the exact value of the quantity the gate names**, never
a rounded measurement of it. `FINAL_AUDIT.py` reports plug-in estimates from finite
Monte-Carlo draws, and a draw copied into a gate becomes unsatisfiable the moment the
exact value differs from it — G7.1's `0.4688` sat `9.56e-5` below `h(0.1)`, and G7.4's
`2e-4` sat below the deterministic prior bias `43/200100`. Derive the anchor in closed
form, state it to full precision, and keep the audit's figure only as labelled
evidence.

---

## §2. The escalation ladder for a real blocker

Law 5 says do not stop. This section says what to do instead. Climb in order.
**You may not skip a rung, and the top rung requires a proof.**

### Rung 1 — Fix the implementation

Default. Your code is wrong until proven otherwise. The gate numbers in
`Papers.md` were measured on working code, so they are attainable; a miss means
your implementation differs from the specification. Debug the mathematics, not the
test.

Before escalating, you must have: a minimal reproducer, the exact failing value,
and a statement of which line of `Engineering.md` your implementation deviates
from.

### Rung 2 — Find a construction that still discharges the theorem

Sometimes the specified *implementation* is not the strongest way to discharge the
*theorem*. That is a legitimate and expected outcome: `Papers.md` records several
such upgrades. You may substitute a construction if and only if:

1. it discharges the same theorem, with the same or stronger constant;
2. you prove the substitution in the PR body, in the paper's own style — statement,
   argument, and where the original bound is recovered as a special case;
3. every gate item still passes at its stated threshold, unmodified;
4. it introduces **no** new parameter (Law 7);
5. it does not add cost to the asymptotic budget in `Engineering.md` §5.

A substitution meeting all five is **better than the plan**, not a deviation from
it. Say so plainly and ship it.

### Rung 3 — Strengthen the specification where it is genuinely insufficient

If the spec's own interface cannot express a correct implementation — a signature
that makes an invariant unenforceable, a bound stated for the wrong object, a
theorem whose hypothesis is not checkable at the boundary — then the spec is
wrong. You may:

1. implement the stronger construction;
2. prove in the PR body that the theorem is still discharged, and that the gate
   numbers are still met;
3. record the interface change as a **proposal**, in a dedicated PR-body section,
   with the exact signatures before and after.

You may not edit `Papers.md` or `Engineering.md`. The proposal goes in the PR
body; the human merges the documents.

### Rung 4 — Prove impossibility

Only if rungs 1–3 have all been attempted and documented. And then:

**"I could not do it" is not a blocker. A proved impossibility is.** A rung-4
report requires a mathematical argument that *no* construction inside the owned
paths discharges the theorem — not that yours did not, not that it was hard, not
that the sandbox lacked a tool. If a tool is missing, install it (see §5).

`Papers.md` never closes a claim by impossibility, and neither may you.

---

## §3. The work loop

Run this until the gate is green. It is not a suggestion.

```
    ┌─────────────────────────────────────────────┐
    │ 1. READ the spec section for your component │
    │    and the theorems it discharges           │
    ├─────────────────────────────────────────────┤
    │ 2. WRITE the gate tests FIRST, from the     │
    │    table. Failing is expected and correct.  │
    ├─────────────────────────────────────────────┤
    │ 3. IMPLEMENT until tests pass               │
    ├─────────────────────────────────────────────┤
    │ 4. RUN the full suite, not only your file   │
    ├─────────────────────────────────────────────┤
    │ 5. any RED? -> diagnose -> go to 3          │
    │    any CAVEAT? -> it is RED, go to 3        │
    ├─────────────────────────────────────────────┤
    │ 6. all GREEN and no caveat -> §4 review     │
    └─────────────────────────────────────────────┘
```

Step 2 matters: writing the tests first is what makes a gate a gate. A gate
written after the implementation tends to encode what the code does.

Step 4 matters: your component is not correct in isolation. Run
`cargo test` for the whole crate, including `tests/memory_contract.rs` and
`tests/unified_contract.rs`, and confirm you broke nothing.

---

## §4. The pre-PR checklist

Do not open the PR until **every** line is true. This is the sign-off.

- [ ] Every gate item in my prompt passes at its **stated** threshold, unmodified.
- [ ] Each gate item is a `#[test]` that prints its measured value.
- [ ] `cargo test` is green for the **whole crate**, not only my file.
- [ ] `cargo test --release` is green (numerical claims must hold optimised).
- [ ] `cargo clippy --package soul-model --all-targets -- -D warnings` is clean.
- [ ] `cargo fmt --check --package soul-model` is clean.

Both are scoped to `--package soul-model`, which contains every component and every
test this harness names. The workspace also members `Perception/Text`, which no
component prompt places under any agent's ownership; a gate requiring an edit that
Law 1 forbids every agent from making is unsatisfiable by construction — the same
defect class as G4.5. This is a scope correction, not a threshold change: no
tolerance moves, and `Perception/Text` is reported as out of harness scope rather
than passed.
- [ ] `grep -rn "TODO\|FIXME\|HACK\|XXX\|unimplemented!\|todo!"` over my paths is empty.
- [ ] No `#[ignore]` anywhere in my test file.
- [ ] Every `Err` variant I define is exercised by at least one test.
- [ ] No new public parameter, constant, or tuning knob exists that Law 7 forbids.
- [ ] The PR body has all six sections from §6, with measured values pasted from a
      real run.
- [ ] I have re-read my own diff and can defend every line.

If any box is unchecked, the work is not done. Return to §3.

---

## §5. Environment

The sandbox may reset. `numpy`, `scipy`, and a Rust toolchain may be missing at
the start of a session.

```sh
pip install --break-system-packages -q numpy scipy    # if a Python instrument is needed
rustc --version || (curl -sSf https://sh.rustup.rs | sh -s -- -y && . "$HOME/.cargo/env")
```

A missing tool is **never** a rung-4 blocker and never a reason to report a gate
item as unpassed. Install it.

The Python instruments under
`../Verifications/instruments/` run without a Rust toolchain and are
the reference for what "passing" looks like. Read the one matching your component
before writing Rust:

| Component | Reference instrument |
|---|---|
| C1 | `FINAL_AUDIT.py` FA1, FA6; `SPEC_01_REQUIREMENTS.py` R5 |
| C2 | `SPEC_02_TEMPO.py` |
| C3 | `FINAL_AUDIT.py` FA3 |
| C3b | `SPEC_05_TENSOR_TEMPO.py` |
| C4 | `FINAL_AUDIT.py` FA4 |
| C5 | `SPEC_04_DETECTION.py`, `SPEC_06_INDEPENDENT.py` |
| C6 | `SPEC_03_CALIBRATION.py` |
| C7 | `FINAL_AUDIT.py` FA9 |
| C8 | `SPEC_01_REQUIREMENTS.py` R2; `FINAL_AUDIT.py` FA2.2 |
| C9 | `FINAL_AUDIT.py` FA5 |

Run one with `python3 ../Verifications/instruments/<name>.py` from
anywhere; they write into `results/`.

---

## §6. What the PR body must contain

Six sections. A PR missing one is not reviewable and will be sent back.

1. **Scope** — component, layer, theorems discharged, exact paths touched.
2. **Gate table** — every item: assertion, required value, **measured value pasted
   from a real run**. Not estimated, not rounded to look better.
3. **Proofs** — for every rung-2 or rung-3 decision: the statement, the argument,
   and where the original bound is recovered. If you used no substitution, state
   that in one line.
4. **Refusals** — every typed error, and the test that triggers it.
5. **What is deliberately absent** — the parameters and shortcuts your prompt
   forbade. This section exists because a reviewer's first question is "where is
   the tuning parameter", and the answer must be "there is not one".
6. **Conformance** — exactly one of the three words below.

Title: `feat(meta-cognition): C<n> <component name>`.

---

## §7. Conformance vocabulary

Use these three words and no other.

**CONFORMANT** — every gate item met at its stated threshold, every refusal
exercised, no unauthorised parameter, no caveat anywhere. This is the only state
in which a PR may be opened.

**NON-CONFORMANT** — reserved for reporting a *previously merged* component found
broken while working on a later one. Names the item and the measured value. It is
never the state of your own PR, because you do not open one in that state.

**BLOCKED** — rung 4 reached, with the impossibility proved. Says exactly which
theorem no construction inside the owned paths can discharge, and why. This is a
legitimate terminal state and it is never resolved by weakening anything.

There is no fourth word. There is no "passing with notes".
