# Stage 8 Rust conformance report — BLOCKED

The report is an evidence snapshot for the current branch. **No sign-off is claimed.**
The assembly work remains in progress; the report is intentionally not a PR attestation.

| Item | Required | Measured | Pass |
|---|---|---|---|
| A1 | All ten component gates green | GitHub Actions run `50064306574`: `cargo test --package soul-model` passed, including component and Stage 8 integration suites. | Yes (CI) |
| A2 | Parsed `use` graph over `src/meta_cognition/**` is a DAG; synthetic cycle rejected | Literal graph contains `tensor::mps -> tensor::kernel -> tensor::mps`; component-contracted test is weaker than the requirement. | No — BLOCKED on C3b cycle / scope decision |
| A3 | Tempo field writes confined to C2 | `cargo test --package soul-model` passed its source-ownership acceptance test in CI run `50064306574`. | Yes (CI) |
| A4 | `tau_hat` writes confined to C6 | `cargo test --package soul-model` passed its source-ownership acceptance test in CI run `50064306574`. | Yes (CI) |
| A5 | Nine end-to-end clauses pass | Re-ran `END_TO_END.py`: all nine reference clauses satisfied (Python reference only; not a Rust engine run). | Yes (reference instrument only) |
| A6 | Every Engineering §8 telemetry row present and tested on a real run | GitHub Actions run `50064306574`: split-sample audit measured `0` violations / `21` trials = `0.000000`; limit `2δ = 0.200000`. The seeded engine/conformance and per-row tests passed. | Yes (CI) |
| A7 / N1 | Fixed Riccati MSE 0.0956 beats affect modulation 0.1766 and absolute-error modulation 0.1209 | CI run `50064306574`: fixed `0.0958`, arousal `0.1776`, absolute-error `0.1223` | Yes |
| A8 / N2 | Birkhoff is inadmissible for more than 3% of random non-positive matrices | CI run `50064306574`: `400/400` matrices (`1.000`), required `>0.03` | Yes |
| A9 / N3 | Error-stream alarm by t=30 on a healthy slow learner; residual stream silent past 1500 | CI run `50064306574`: error alarm at epoch `20`; residual maximum `7.3969`, silent through 1,500 epochs and two switches | Yes |
| A10 | Counted per-epoch operations show O(K + n log(1/ε)), estimator-dominated; no timing | GitHub Actions run `50064306574`: K=3 temper flops `21`, maximum estimator sample visits `13,168`, effort scalar ops `9`. Audit epochs count the main fit plus two half-window fits; no timing is used. | Yes (CI) |
| A11 | All seven §5 refusals return typed errors | Stage 8 refusal tests passed as part of `cargo test --package soul-model` in CI run `50064306574`. | Yes (CI) |
| A12 | Clean run returns `Ok`; seeded violating run returns named `Err` | CI run `50064306574`: clean ECE `0.002057`, tau `0.991655`, alarm rate `0.000000`, GLR `12.002400`, revision `0.155569`; clean report `Ok(())` and seeded alarm-rate violation named. | Yes |

## Negative-test outcomes

All three negative-test assertions passed and their exact values were surfaced as GitHub Actions notices in run `50064306574`: N1 fixed/arousal/absolute-error MSE `0.0958 / 0.1776 / 0.1223`; N2 inadmissible Birkhoff cases `400/400`; N3 error alarm at epoch `20`, residual maximum `7.3969` and silent through 1,500 epochs. Python `END_TO_END.py` also reports all nine reference clauses satisfied.

## Split-sample estimator audit measurement

The engine counts cumulative audits and cumulative disagreements separately. On each 100-epoch audit boundary, when the retained window has at least 64 samples, it splits that window into disjoint halves, fits both halves with `SaturatingEstimator::new(delta / 2.0)`, and records a violation exactly when `abs(m1 - m2) > h1 + h2`. No audit below 64 samples is counted as a trial. Telemetry reports `estimator_violations / estimator_audit_trials`; the conformance threshold remains exactly `2 * delta`. CI run `50064306574` compiled and exercised this implementation: `0/21 = 0.000000` versus the unchanged limit `0.200000`. Operation counting includes the main fit plus both half-window fits on audit epochs; the measured maximum is `13,168` sample visits.

## Toolchain and formatting scope

This checkout has no local `cargo`, `rustc`, or `rustfmt` binary. GitHub Actions run `50064306574` supplied Rust 1.99.1 and passed package formatting, `cargo clippy --package soul-model --all-targets -- -D warnings`, `cargo test --package soul-model`, the Stage 8 nocapture acceptance run, and the negative-affect nocapture run. The Python paper-integrity and end-to-end audits pass. A release-mode Stage 8 rerun is required by the harness checklist; a `cargo test --release --package soul-model --tests` workflow step has just been added and is pending validation. Harness formatting/lint scope is the `soul-model` package; `Perception/Text` is outside the meta-cognition harness scope and is not an authorized edit target. CI emits Stage 8 and negative-affect measurements as workflow notices for reviewer visibility.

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

A2 is **not passed**. PR A removed the nonexistent-field initializers; PR B compiles, formats, and passes the package test suite in GitHub Actions run `50059832708`. The split-sample estimator assertion passes, but exact A6 rate, A10 maximum visits, and negative-test outputs were not captured from the CI logs; those numerical evidence requirements remain incomplete. Package-scoped Clippy is also unverified. Do not claim Stage 8 conformance or merge PR B until A2 receives the required higher-order resolution and the remaining measured evidence / Clippy gate is completed.
