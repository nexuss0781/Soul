# Stage 8 Rust conformance report — BLOCKED

The report is an evidence snapshot for the current branch. **No sign-off is claimed.**
The assembly work remains in progress; the report is intentionally not a PR attestation.

| Item | Required | Measured | Pass |
|---|---|---|---|
| A1 | All ten component gates green | `cargo test --package soul-model --tests` before assembly: 129 unit tests plus all C1–C9, C3b, memory, and unified integration suites passed | Yes |
| A2 | Parsed `use` graph over `src/meta_cognition/**` is a DAG; synthetic cycle rejected | The literal module-level graph contains `tensor::mps -> tensor::kernel -> tensor::mps`. Contracting nested modules to component owners makes the test pass, but does not satisfy the prompt's explicit module-level DAG criterion. | No — BLOCKED; the cycle is in the existing C3b component, which Stage 8 may not edit |
| A3 | Tempo field writes confined to C2 | Source scan found `self.lambda =` only in `tempo.rs` | Yes |
| A4 | `tau_hat` writes confined to C6 | Source scan found `self.tau_hat =` only in `calibrator.rs` | Yes |
| A5 | Nine end-to-end clauses pass | `END_TO_END.py`: all clauses satisfied; false alarm 0.0488, estimator violations 0.0462, residual GLR maximum 6.97, fitted tau 23.80 | Yes (reference instrument) |
| A6 | Every Engineering §8 telemetry row present and tested on a real run | All 21 §8 rows have individual integration tests against one seeded 5,000-epoch teacher-labelled engine run; measured ECE is 0.002057, and the report passes every tolerance, including the independent N1 negative check inside `is_conformant()` | Yes |
| A7 / N1 | Fixed Riccati MSE 0.0956 beats affect modulation 0.1766 and absolute-error modulation 0.1209 | Rust simulation: 0.0958, 0.1776, 0.1223 (T=200,000) | Yes |
| A8 / N2 | Birkhoff is inadmissible for more than 3% of random non-positive matrices | 400/400 in current independent random-matrix run; existing C3b gate also passed 400 cases | Yes |
| A9 / N3 | Error-stream alarm by t=30 on a healthy slow learner; residual stream silent past 1500 | Seeded K=3 learner, two switches at 500/1000: error GLR alarm t=20; residual GLR maximum 7.3969, silent through 1500 | Yes |
| A10 | Counted per-epoch operations show O(K + n log(1/ε)), estimator-dominated; no timing | For K=3 the measured temper count is 21 flops, maximum estimator sample visits are 256, and effort scalar ops are 9; estimator visits are counted as n·(2·iterations+6) on refit epochs; no wall-clock values are used | Yes |
| A11 | All seven §5 refusals return typed errors | Stage 8 gate exercises MPS rank and memory, undeclared expansion, undersized window, non-finite log E, insufficient teacher calibration samples, and non-finite tempo accumulator; engine-level calibration refusal also returns `InsufficientSamples` | Yes |
| A12 | Clean run returns `Ok`; seeded violating run returns named `Err` | The 5,000-epoch teacher-labelled run returns `Ok(())`; the seeded `alarm_rate > alpha` report returns a `Violation { field: "alarm_rate", ... }` | Yes |

## Negative-test outcomes

- **N1:** fires in the required direction; measured fixed gain is lower than both tested modulations.
- **N2:** fires in the required direction; Birkhoff's coefficient is unavailable for the sampled non-positive gains and the exact oscillation bound remains active.
- **N3:** fires both behaviors in the seeded healthy slow-learner simulation: signed error stream alarms at t=20; centered residual stream remains silent through 1500 epochs and two switches.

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

Until one of those decisions is made, A2 is **not passed**, and no PR/sign-off should claim Stage 8 conformance. The contracted-graph test currently passes (synthetic cross-component cycle rejected), as do the full debug and release Rust suites, `cargo fmt --check`, Clippy with `-D warnings`, and the two Python audits. Those results do not resolve A2's mismatch with the stated acceptance criterion.
