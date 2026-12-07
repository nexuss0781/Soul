# Verification Record

What is verified, by what, and how to reproduce it. The claim of this document is
deliberately narrow and matches paper §9: the crate is verified against the
*mathematical specification* by independent oracles, not against empirical data
by claims of validity.

---

## 1. Gates

| Gate | Command | Status |
|---|---|---|
| Formatting | `cargo fmt --all -- --check` | clean |
| Lints (deny warnings) | `cargo clippy --all-targets --all-features -- -D warnings` | clean |
| Unit + integration tests | `cargo test --all-targets` | 48 unit + 46 integration tests across 9 suites, all passing |
| Doc examples | `cargo test --doc` | 4 doc-tests passing |
| Documentation build | `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` | clean |
| Independent numerical artifact | `python3 verification/verify.py` | all checks pass |
| Throughput / O(1) memory | `cargo bench` | see §6 |

CI (`.github/workflows/ci.yml`) runs exactly these on every push to `main` and on
every pull request, using the official stable toolchain with the `rustfmt` and
`clippy` components.

```sh
# Reproduce locally
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets
cargo test --doc
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
python3 verification/verify.py
```

---

## 2. Test inventory

### Unit tests (inside `src/`, 48 tests)

| Module | What is checked |
|---|---|
| `linalg` | matrix/vector identities, inverses, Cholesky, PSD square root including rank deficiency, Givens rotations, finiteness predicates |
| `spectral` | `φ` limits/stability (`c → 0`, `Δ → 0`, large `cΔ`), monotonicity, eigen-decomposition reconstruction, extreme eigenvalue ratios |
| `transition` | exact kernel values, `Δ = 0` identity, semigroup composition, stationarity |
| `equilibrium` | equilibrium, contraction bound, stationary covariance, residuals |
| `state` | moment identities, MMSE, Loewner order, singular handling, density/entropy, predictive distribution, intervals |
| `estimation` | `Δ = 0` bit-for-bit preservation, equilibrium-shifted mean, piecewise composition, Joseph vs. standard equivalence, covariance reduction PSD |
| `engine` | transactional semantics, frame ordering, batch atomicity, optional observations, diagnostics |
| `sqrt_filter` | square-root path vs. Joseph to machine precision, singular priors and diffusion, conditioning |
| `diagnostics` | online moments equal exact batch formulas; sub-tolerance repair recorded; indefinite covariance rejected without counter changes |
| `calibration::{encoding, likelihood, optimizer, identifiability, empirical}` | round trips, bounds, objective = streaming pass, optimizer behaviour, Prop. 8 invariance, observability, simulator reproducibility, congruence alignment |

### Integration suites (`tests/`, 9 files, 46 tests)

| File | Coverage |
|---|---|
| `component_ii_estimation.rs` (4) | Thm 5 identities and stationary limit; Joseph ≡ standard; Loewner dominance; MMSE optimality; simultaneity commutativity; singular and ill-conditioned regimes; `z` calibration on a long simulated path; misspecification detection; irregular streams vs. a full joint-Gaussian oracle |
| `component_iii_calibration.rs` (11) | 19-d factor round trip and bounds; objective equals a streaming `Engine` pass; batch `calibrate` optimality and admissibility; asymptotic standard errors; Prop. 8 invariance; non-orthogonal rejection; observability; end-to-end recovery study; predictive parity |
| `sqrt_and_adapters.rs` (5) | square-root vs. Joseph on long irregular streams and singular/ill-conditioned regimes; whitened 2-channel sensors vs. a direct multivariate Kalman filter; transactional frames; atomic batches; counterfactual `Clone` branching |
| `filter_oracle.rs` (1) | streaming posterior vs. joint Gaussian conditioning over the whole history |
| `innovation.rs` (1) | innovation statistics against exact batch formulas |
| `engine_semantics.rs` (6) | §6.1 transaction semantics: rejection leaves state untouched; frames and batches atomic; ordering enforced |
| `transition_checks.rs` (3) | randomized transitions vs. independent oracles (Taylor series exponential, Simpson quadrature of `Q`), semigroup, stationarity, PSD; zero/repeated/tiny gaps |
| `worked_instance.rs` (4) | paper §8 displayed quantities to rounding precision; prediction/update values; equilibrium and contraction |
| `facade_parity.rs` (11) | **this release**: both engines interchangeable through `StreamingEngine`; `SquareRootEngine` accessor parity; reconstructed step covariances; object safety; counterfactual branching; every previously hidden API reachable; prelude sufficiency; error propagation |

---

## 3. The independent verification artifact

`verification/verify.py` is a **standard-library-only** Python program that
re-derives the paper's results without using any Rust code. It is the
cross-implementation check: a bug that both the Rust and its own tests share
would still have to agree with an independent derivation.

| Check | Method | Result |
|---|---|---|
| 35 randomized transitions | Taylor-series matrix exponential, Simpson quadrature of `Q_Δ`, semigroup composition, stationarity, PSD | PASS |
| Streaming posterior and log-likelihood | versus independent five-observation joint Gaussian conditioning, including simultaneous observations | PASS |
| Innovation moments | seeded 100 000-sample mean/covariance check (absolute tolerances 0.01 / 0.005) | PASS |
| §5.1 Eq. 17 factorization | `A = BBᵀ + a_min I`, `D = LLᵀ`, `P₀ = JJᵀ`, exact reconstruction | PASS |
| §5.2 Proposition 8 | orthogonal `T` preserves the admissible class, maps equilibrium by `T`, `hᵀx` invariant | PASS |
| §5.2 observability | rank-2 condition `[hᵀ; hᵀA]`, singular-`T` rejection | PASS |
| §8 worked instance | displayed quantities to rounding precision | PASS |

Its own closing line states the epistemic limit, and it applies to this whole
document: *numerical checks are not proofs or empirical validation.*

---

## 4. What each guarantee rests on

| Claim | Kind of evidence |
|---|---|
| The transition kernel is exact, not a discretization | closed-form evaluation of Eq. 8 + independent Taylor/Simpson oracles (`transition_checks.rs`, `verify.py`) |
| Filtering is exact Bayesian conditioning | Gaussian conjugacy + comparison to full joint conditioning (`filter_oracle.rs`, `verify.py`) |
| Joseph and standard forms agree | algebraic identity + `loewner_dominance` and equality tests (`component_ii_estimation.rs`) |
| The square-root form is numerically equivalent | machine-precision agreement on long irregular streams (`sqrt_and_adapters.rs`) |
| Records, frames and batches are atomic | direct state comparison before/after rejected calls (`engine_semantics.rs`, `facade_parity.rs`) |
| Per-record work and memory are `O(1)` | fixed-size stack arrays + throughput benchmark (`benches/stream.rs`) |
| No indefinite covariance is silently repaired | unit test asserting rejection without counter mutation (`diagnostics.rs`), plus construction-level reasoning |
| Identifiability is disclosed, not assumed | Prop. 8 invariance test + observability rank test (`component_iii_calibration.rs`, `verify.py`) |
| Calibration recovers a usable model | end-to-end recovery study with held-out and misspecified predictive density (`component_iii_calibration.rs`) |
| The facade exposes the whole API | compile-time + runtime assertions over every re-export (`facade_parity.rs`) |

---

## 5. Epistemic status (paper §1, §9)

Read this before making claims about the crate:

- **The mathematics is specified and implemented.** The theorems, equations and
  finite-arithmetic rules in `paper.md` are realised and checked.
- **The model is not empirically validated as a theory of human affect.** No
  dataset in this repository establishes that the SDE describes any population.
  That is Component III's job, and it provides the *protocol*, not the result.
- **Calibration is an objective, not a truth.** The MLE is not claimed to be
  unique, to be found, or to be unbiased (§5.1).
- **Parameters are coordinates.** They are defined only up to an invertible `T`
  (Prop. 8). Report invariants, not raw matrices.
- **Numerical checks are not proofs.** `verify.py` is an independent
  implementation, not a formal proof.

The correct claim for an integrating system is: *"we embed a mathematically
specified, exactly computable, verified implementation of a continuous-state
affective dynamics model"* — not *"we measure emotion"*.

---

## 6. Performance snapshot

`cargo bench` (`benches/stream.rs`, 1 000 000 mixed records, `opt-level = 3`,
LTO, `codegen-units = 1`) reports:

- records/second for the Joseph form,
- records/second for the square-root form,
- the agreement between the two final states,
- the calibration-objective throughput (one streaming pass per evaluation).

A debug-profile run of the same harness (as executed by
`cargo test --all-targets`, since the bench is a `harness = false` binary) gives
the order of magnitude and the agreement check:

```text
records processed     : 1000000
Joseph Engine         : ~1.9 µs/record   (~0.5 M records/s, debug)
SquareRootEngine      : ~2.8 µs/record   (~0.4 M records/s, debug)
final Sqrt agreement  : |Δm| ≈ 2e-16, |Δℓ| = 0
calibration dataset   : 20000 records, 50 objective evaluations
Calibration objective : ~3.3 µs/record
```

The important number is not the absolute rate but the shape: both engines hold
`|Δm| ≈ 2·10⁻¹⁶` (one ULP of the state scale) after a million records, which is
the strongest available evidence that the two formulations compute the same
mathematics.

---

## 7. Continuous integration

```yaml
- uses: dtolnay/rust-toolchain@stable        # with rustfmt, clippy
- cargo fmt --all -- --check
- cargo clippy --all-targets --all-features -- -D warnings
- cargo test --all-targets
- cargo test --doc
- RUSTDOCFLAGS=-D warnings cargo doc --no-deps
- python3 verification/verify.py
```

Any regression in formatting, lints, tests, doc examples, documentation links or
the independent numerical artifact fails the build. `tests/facade_parity.rs`
additionally fails if a facade re-export, a trait method or the two engines'
parity is broken — so the integration surface cannot silently rot.
