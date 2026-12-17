# Stage 8 Rust conformance report — BLOCKED

The report is an evidence snapshot for the current branch. **No sign-off is claimed.**
The assembly work remains in progress; the report is intentionally not a PR attestation.

| Item | Required | Measured | Pass |
|---|---|---|---|
| A1 | All ten component gates green | The 129-unit/full integration result in the prior report predates the assembly commit; retained as pre-assembly component evidence only. Not re-run in this checkout. | Prior evidence only |
| A2 | Parsed `use` graph over `src/meta_cognition/**` is a DAG; synthetic cycle rejected | Literal graph contains `tensor::mps -> tensor::kernel -> tensor::mps`; component-contracted test is weaker than the requirement. | No — BLOCKED on C3b cycle / scope decision |
| A3 | Tempo field writes confined to C2 | Not re-run after the compile unblock. | Unverified |
| A4 | `tau_hat` writes confined to C6 | Not re-run after the compile unblock. | Unverified |
| A5 | Nine end-to-end clauses pass | Re-ran `END_TO_END.py`: all nine reference clauses satisfied (Python reference only; not a Rust engine run). | Yes (reference instrument only) |
| A6 | Every Engineering §8 telemetry row present and tested on a real run | Previous engine measurements are invalidated by the compile error. Implemented split-sample half-window audit at `delta/2`; no Rust run available to measure violations/trials or test conformance. | Unverified — do not count as passed |
| A7 / N1 | Fixed Riccati MSE 0.0956 beats affect modulation 0.1766 and absolute-error modulation 0.1209 | The former Rust measurements were not reproduced in this checkout. | Unverified |
| A8 / N2 | Birkhoff is inadmissible for more than 3% of random non-positive matrices | The former Rust measurements were not reproduced in this checkout. | Unverified |
| A9 / N3 | Error-stream alarm by t=30 on a healthy slow learner; residual stream silent past 1500 | The former Rust measurements were not reproduced in this checkout. | Unverified |
| A10 | Counted per-epoch operations show O(K + n log(1/ε)), estimator-dominated; no timing | Old value 256 is stale: audits now add two counted half-window fits per audit. New maximum not measurable without running Rust. | Unverified |
| A11 | All seven §5 refusals return typed errors | Not re-run after the compile unblock. | Unverified |
| A12 | Clean run returns `Ok`; seeded violating run returns named `Err` | Not re-run after the compile unblock; the earlier claim relied on uncompilable source. | Unverified |

## Negative-test outcomes

The prior Rust simulation outcomes (N1: 0.0958 / 0.1776 / 0.1223; N2: 400/400; N3: alarm at t=20 and residual silent through 1500) have not been reproduced after establishing that the assembly source as merged did not compile. They are historical evidence only, not current gate passes. Python `END_TO_END.py` still reports all nine reference clauses satisfied.

## Split-sample estimator audit now implemented (measurement pending)

The engine counts cumulative audits and cumulative disagreements separately. On each 100-epoch audit boundary, when the retained window has at least 64 samples, it splits that window into disjoint halves, fits both halves with `SaturatingEstimator::new(delta / 2.0)`, and records a violation exactly when `abs(m1 - m2) > h1 + h2`. No audit below 64 samples is counted as a trial. Telemetry reports `estimator_violations / estimator_audit_trials`; the conformance threshold remains exactly `2 * delta`. The acceptance test now requires a nonzero trial count and prints the observed rate and limit. Operation counting includes the main fit plus both half-window fits on audit epochs. This implementation has not been compiled or measured yet; no measured rate or updated A10 maximum is available.

## Toolchain and formatting scope

This checkout has no `cargo`, `rustc`, or `rustfmt` binary (`command -v` and filesystem search found none). Rust commands therefore could not be run after PR A. The Python paper-integrity audit passes; the Python end-to-end instrument passes after installing its dependencies in an ignored local virtual environment. Harness formatting/lint gates are scoped to the package governed by the harness: `cargo fmt --check --package soul-model` and `cargo clippy --package soul-model --all-targets -- -D warnings`. `Perception/Text` is outside the meta-cognition harness scope and is not an authorized edit target. These package-scoped Rust checks also remain unrun here.

## Blocking issue and decision needed

**Status: BLOCKED on A2; this is a scope/acceptance conflict, not a test-infrastructure problem.** No Stage 8 sign-off is claimed.

### Exact failure

The acceptance criterion in `META_COGNITION_HARNESS_ACCEPTANCE.md` §4.1 says to parse `use` edges over `src/meta_cognition/**` and assert that the **module graph** is a DAG. Parsing imports at module granularity gives this cycle in the existing C3b tensor implementation:

```text
src/meta_cognition/tensor/mps.rs:     use super::kernel;
                                      tensor::mps -> tensor::kernel
src/meta_cognition/tensor/kernel.rs:  use super::mps::{MEMORY_BUDGET_BYTES, SiteTensor};
                                      tensor::kernel -> tensor::mps
```

The cycle is therefore not a synthetic-test artifact. The test also verifies that a deliberately introduced synthetic cycle is rejected. However, those facts do not make the real graph acyclic.

### Why the apparent passing test is not sufficient

The current acceptance test contracts nested modules to their owning top-level component before cycle detection. That maps both `tensor::mps` and `tensor::kernel` to the same `tensor` node, suppressing the within-component cycle. The resulting **component graph** passes, but the acceptance text explicitly requests a **module graph** over all source paths. Contracting nodes changes the graph being tested and makes this a weaker assertion; it cannot be reported as A2 passing. The test comment calling the helper cycle outside the theorem's component graph is an interpretation, not an exception granted by the acceptance criterion.

### Why this work did not repair the imports

`META_COGNITION_HARNESS_ACCEPTANCE.md` §2 says the assembly agent may not edit any component implementation and must report component gate failures for a follow-up instead. Both files in the cycle are C3b component implementation files. Changing either import, extracting shared types/constants, or moving kernel/MPS responsibilities would cross that scope boundary. Conversely, leaving the component unchanged means the literal module-DAG assertion fails. No evidence currently proves that the cycle causes a runtime feedback path; the block is specifically that the required structural/text gate fails, not a demonstrated behavioral failure or a proven impossibility of repair.

### Requested higher-order decision

Please choose the governing follow-up action before implementation proceeds:

1. **Keep the literal module-DAG gate and current ownership boundary.** Route the cycle to the C3b owner for a separately authorized component change. Then rerun the module-level A2 test and the full Stage 8 checks. Until that lands, Stage 8 remains blocked.
2. **Authorize a scoped C3b dependency refactor as part of this work.** Explicitly lift §2's no-component-edits restriction for the necessary files, define acceptable ownership for shared MPS/kernel interfaces, then change the dependency structure and prove the full source-module graph is acyclic. Do not merely contract the graph in the test.
3. **Change the acceptance contract at the governing level.** If the intended invariant is component-level acyclicity rather than module-level acyclicity, revise §4.1 and its rationale (including the claim that a cycle could feed tempo within an epoch), define the graph nodes/edge rules precisely, and update tests/report to that approved criterion. This would be a specification decision, not a test-only workaround.

A2 is **not passed**. Separately, the merged PR A removed the two nonexistent-field initializers, but its compilation could not be re-verified in this checkout because no Rust toolchain is installed. PR B's split-sample audit implementation is present in the working tree but remains uncompiled and unmeasured; its A6/A10 outcomes are explicitly unverified above. The package-scoped format/clippy decision is recorded in the toolchain section; neither Rust command could be run. Only the Python end-to-end and paper-integrity audits were rerun successfully. Do not open or merge a PR claiming PR B conformance until a Rust-capable environment has compiled the changes and the measured gates have been filled in.
