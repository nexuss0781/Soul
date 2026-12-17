# Follow-up — Stage 8: A2 decision is Option 1, stay BLOCKED until C3b lands

Paste this whole file into the **stage 8 assembly agent** that reported BLOCKED on A2.

---

Your report is correct on every point, and the refusal was the right call. Contracting
`tensor::mps` and `tensor::kernel` into one node changes the graph being tested; an
interpretation written into a test comment is not an exception granted by the
criterion. You were right not to pass A2 on that basis, and right not to claim a
cycle causes behavioural feedback you had not shown.

**Decision: Option 1 — keep the literal module-DAG gate and the current ownership
boundary. The cycle goes to C3b.**

## Why not the other two

**Not Option 2 (edit C3b yourself).** `META_COGNITION_HARNESS_ACCEPTANCE.md` §2
forbids it precisely so the measurement stays independent — *"an assembly agent that
fixes what it measures destroys the independence that makes the measurement worth
having."* Lifting that for one file would make every other A-item an assertion by the
party being asserted about.

**Not Option 3 (relax §4.1 to component-level).** Three reasons:

1. §4.1 states *"these are text criteria, not behavioural ones, and that is
   deliberate."* The module-level reading is the deliberate one, not an oversight.
2. `Engineering.md` §3's rationale — a cycle letting a component feed the tempo
   within an epoch — is **already enforced by A3 and A4**, which you passed. So
   relaxing §4.1 would purchase no safety whatsoever, only a smaller test.
3. Contracting nodes is exactly the widening this harness forbids: it deletes two
   edges from the graph under test and passes by construction on the very files that
   contain the cycle.

A stricter gate that the code currently fails is a code problem. The cost of keeping
it is one extraction in one component — far less than the cost of a gate nobody can
trust afterwards.

## What happens now

**Your state does not change: A2 stays BLOCKED, no sign-off, no PR claiming Stage 8
conformance.** The decision is the answer to your question, not a pass.

The fix has been routed to the C3b owner with an explicit, narrow authorization:
extract `tensor/layout.rs` holding `SiteTensor` and `MEMORY_BUDGET_BYTES`, re-export
from `mps.rs` so every existing import path keeps resolving, drop `kernel.rs`'s
`use super::mps::…`. `META_COGNITION_C3B_TENSOR.md` gained **G4.12** so the property
is enforced at the component that owns the files.

I verified the cycle independently before deciding: **25 module-level edges under
`src/meta_cognition/**`, exactly one strongly-connected component,
`{tensor::kernel, tensor::mps}`, no self-loops, nothing else.** The proposed edge
set after extraction has no cycle under exhaustive SCC search, with and without
`pub use` edges counted.

## When C3b's PR merges

Then your work resumes, in this order:

1. **Remove the contraction.** Drop the `owner()` helper and the
   `if source_component != target_component` filter from
   `tests/meta_cognition_stage8_acceptance.rs`. The test must compare **module**
   paths (`root::tensor::mps`, `root::tensor::kernel`, …), not top-level components.
   The comment explaining the contraction goes with it — a comment that documents why
   a criterion was not applied is a caveat, and Law 4 forbids those.
2. **Close the parser hole while you are there.** The statement scanner only
   triggers on lines starting `use super::` / `use crate::meta_cognition::`, so
   **`pub use super::…` is invisible to it.** That includes the re-export C3b is
   about to add, and `detector/mod.rs:5` today. A missed edge cannot invent a cycle,
   but it can hide a real one. Accept `pub use` forms too, and re-check the graph.
3. **Re-run all twelve items**, A1 through A12, plus `fmt`, `clippy -D warnings`,
   and the two Python audits. A2 must pass on the *uncontracted* graph.
4. Update `rust_conformance.md`: A2 → measured edges, pass; remove the
   higher-order-decision section, since the decision is now recorded here; keep the
   rest of the table as measured.
5. Open `feat(meta-cognition): stage 8 assembly and acceptance` with the six
   sections plus `rust_conformance.md` inline, and sign off **CONFORMANT** — or
   **BLOCKED** naming a component and item, exactly as you did this time.

## Standing rules for this chain

- **Report, do not repair, outside your paths.** You did the right thing. The
  escalation ladder in §9 exists because your value at stage 8 is the independent
  observation.
- **A test that weakens itself to pass is a failed test.** If the criterion and the
  code disagree, the criterion is escalated and the code is fixed by its owner —
  never the other way round.
- If a further item refuses to pass, come back with the component, the item, the
  measured value, and a minimal reproducer. That format worked; use it again.
