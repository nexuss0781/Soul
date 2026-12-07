# TODO — Component III: Calibration, Identifiability and Empirical Testing

Production-ready, end-to-end **Rust** implementation of **Component III:
calibration, identifiability and empirical testing** (paper §5), built atop the
Component I transition/coupling substrate (§3) and Component II sequential
estimation engine (§4). Language: **Rust**, `#![forbid(unsafe_code)]`, zero
third-party dependencies, matching the existing crate. Local toolchain is the
`@rusttonpm` prebuilt Rust components; CI at the upstream repository uses the
official 1.99 stable toolchain (which includes `rustfmt`), so `cargo fmt
--check` is enforced there.

Workflow: implement and verify **one spec at a time** in strict dependency
order. Legend: `[ ]` pending · `[~]` in progress · `[x]` complete & tested.

---

## 0. Environment & Toolchain (done)
- [x] Install `@rusttonpm` prebuilt Rust components (rustc/cargo/clippy +
      rust-std) and `rustfmt` from npm tarballs (npm install is blocked in the
      sandbox, so tarballs were fetched via curl and assembled into a sysroot).
- [x] Confirm baseline: `cargo build`, `cargo test --all-targets`, and
      `cargo clippy --all-targets --all-features -- -D warnings` all pass on
      the existing Component I + II code before adding Component III.

## 1. Constraint-preserving parameterization (§5.1, Eq. 17) — `src/calibration/encoding.rs`
- [x] `FactorParams { B, L, J, a_min, μ, m₀, u₀, t₀ }` reconstructing
      `A = B Bᵀ + a_min I` (a_min > 0 hard lower bound), `D = L Lᵀ`,
      `P₀ = J Jᵀ`; triangular factors used to remove redundant parameters.
- [x] `from_model` (factor extraction via PSD square roots, handling singular
      `D`/`P₀`), `to_model` (validated reconstruction), and round-trip test.
- [x] Vectorization `to_vec` / `from_vec` (19-d factor vector) and
      `default_bounds` for the declared bounded parameter domain.

## 2. Calibration objective / likelihood (§5.1, Eq. 18) — `src/calibration/likelihood.rs`
- [x] `calibration_log_likelihood(model, dataset)` performing exactly one
      streaming pass over the record stream (one `Engine` per evaluation).
- [x] Documented as a definition of an estimation objective (no claim of
      unique maximum, convergence, or unbiasedness per §5.1).

## 3. Documented dependency-free optimizer (§5.1) — `src/calibration/optimizer.rs`
- [x] `OptimizerConfig` (iterations, evaluations, restarts, regularization,
      bounds, seed) and `OptimizeResult` (point, objective, diagnostics).
- [x] Multi-start Nelder–Mead simplex (derivative-free) over the unconstrained
      factor vector, with box bounds and optional ridge regularization.

## 4. Coordinate ambiguity & observability (§5.2) — `src/calibration/identifiability.rs`
- [x] `CoordinateTransform` (invertible `T`) and Proposition 8:
      `transform_model` (`A' = T A T⁻¹`, `μ' = Tμ`, `u' = Tu`, `L' = TL`,
      `m₀' = T m₀`, `P₀' = T P₀ Tᵀ`) and `transform_observation_vector`
      (`h' = T^{-T} h`) + record-stream transform.
- [x] `observability_matrix` / `is_observable` (rank-2 test for fixed `A, h`)
      and time-varying schedule observability.
- [x] `likelihood_invariance_error` proving the same likelihood for the
      transformed model + transformed data (Proposition 8).

## 5. Falsifiable validation protocol & empirical testing (§5.3) — `src/calibration/empirical.rs`
- [x] `SdeSimulator`: exact forward simulation of the latent SDE (spectral
      transition + `N(0, Q)` increments) and `generate_dataset` producing a
      calibration record stream (scalar observations + forcing schedule).
- [x] Simulation-based **parameter recovery** (§5.3 step 4): fit on a
      simulated training set, compare recovered vs true via rotation-invariant
      spectrum error and congruence-aligned error; disclose standard errors.
- [x] Held-out **predictive log density** and **innovation diagnostics**
      (§5.3 step 5): standardized `z ~ N(0,1)`, lag-1 autocorrelation ≈ 0.
- [x] **Stress / misspecification** checks (§5.3 step 6): a misspecified
      model yields worse predictive log density (assumption rejection).

## 6. Top-level calibration API & uncertainty (§5.1, §5.3) — `src/calibration.rs`
- [x] `calibrate(model_init, dataset, config) -> CalibrationResult` (fitted
      model + factors + log-likelihood + optimizer diagnostics).
- [x] Observed-information covariance / standard errors via finite-difference
      Hessian of the log-likelihood (§5.3 "disclose ... uncertainty").

## 7. Product completion, examples, benchmarks, docs & CI gate
- [x] Wire `pub mod calibration;` into `lib.rs` with full re-exports and a
      Component III spec-to-code table.
- [x] `examples/calibration.rs` demonstrating fitting, identifiability
      (Prop. 8) and a simulation-based parameter-recovery study end to end
      (plus a Component III section in `examples/stream.rs`).
- [x] `tests/component_iii_calibration.rs`: extraction round-trip, likelihood
      objective correctness vs the streaming `Engine` pass, batch `calibrate`
      optimality/admissibility, asymptotic standard errors, Proposition 8
      invariance, non-orthogonal rejection, observability, and the §5.3
      empirical protocol (innovation moments, spectrum, held-out vs
      misspecified predictive density, congruence-aligned errors).
- [x] Extend `verification/verify.py` with independent pure-Python Component
      III checks (§5.1 factorization, §5.2 Prop. 8 + observability).
- [x] Update `Cargo.toml`, `README.md`, `todo.md`; extend `benches/stream.rs`
      with the calibration-objective throughput benchmark.
- [x] Pass the full gate: `cargo clippy --all-targets --all-features -- -D
      warnings`, `cargo test --all-targets`, `cargo test --doc`,
      `cargo doc --no-deps` (zero warnings), `cargo bench`, and
      `python3 verification/verify.py`.

---

## Completion notes (implementation decisions & corrections)

* **Factor extraction must keep lower-triangular factors lower-triangular.**
  `FactorParams::from_model` initially symmetrized the PSD square roots; since
  reconstruction is `B Bᵀ` (not `B²`), symmetrization broke the exact
  round-trip. Fixed by removing the symmetrization.
* **Proposition 8 admissibility caveat (paper §5.2).** An arbitrary
  invertible `T` need not preserve the symmetric-`A` parameter class;
  `CoordinateTransform::transform_model` now rejects non-symmetric `A' =
  T A T⁻¹` with a clear error, and `is_orthogonal` documents the canonical
  class-preserving case. The Prop. 8 invariance claim holds within the
  admissible class.
* **Spectrum recovery metric is unordered.** `eigenvalue_relative_error`
  uses the optimal (minimum) matching between the two eigenvalue pairs —
  eigenvalues are a set, and pairing fast-with-slow fabricated ~15× error.
* **`predictive_log_density_per_observation` returns the per-observation
  density**, so callers compare like with like.
* **Finite-sample recovery calibration (paper §5.1).** The MLE is not
  unbiased and the likelihood is flat in the spectrum direction; the
  recovery tests therefore assert the robust guarantees (likelihood
  optimality, held-out predictive parity, standardized-innovation moments,
  misspecified-density rejection) with the invariant spectrum as a
  gross-failure guard. The default `ObservationDesign` (20-unit horizon,
  800 observations) is sized so the transient — the part of the data that
  carries information about `A` — is well excited.
* **Test-budget note.** Full-strength calibration/recovery runs are
  inherently slow in debug builds (tens of seconds each); the integration
  suite keeps the protocol's assertions at realistic finite-sample levels
  rather than exact recovery.

---

## Hardening pass (v0.2.0) — audit fixes and upgrades

Full source audit against the paper found two real defects and several
limitations. All fixed; every gate re-verified (fmt/clippy/tests/doc-tests/
doc-build/bench/verify.py).

- [x] **Fix: `SdeSimulator` prior draw dropped the cross-covariance (§5.3).**
      The `X₀ ~ N(m₀, P₀)` draw called the PSD square root twice with two
      independent Gaussian pairs, so sampled priors had zero correlation
      regardless of `P₀`'s off-diagonal. Now one pair through one `apply`:
      `Cov(X₀) = S₀S₀ᵀ = P₀` exactly. Regression test samples 60 000 draws and
      checks the full covariance including the cross term.
- [x] **Fix: multi-start optimizer starved restarts ≥ 2 (§5.1).** The
      per-restart budget was compared against the *cumulative* evaluation
      counter, so once the first start consumed its share every later restart
      broke out of the loop immediately after its initial simplex (zero
      iterations). Each restart now owns the window
      `[entry, entry + max_evaluations/restarts)` of the shared counter, still
      capped by the global `max_evaluations`. Regression test uses a never-
      converging oscillatory objective and asserts both restarts receive their
      shares; verified to fail under the pre-fix logic.
- [x] **Fix: `FactorParams::from_model` round trip broke for near-singular
      `A` (§5.1).** The `max(1e-3, ½·λmin)` floor pushed `a_min` *above*
      `λmin(A)` whenever `λmin < 2e-3`, silently distorting the reconstructed
      drift. Now `a_min = ½·λmin(A)` — strictly inside `(0, λmin)` for every
      validated `A ≻ 0` — so the documented exact round trip always holds; the
      declared optimizer bounds still bound the *search* domain.
      `verification/verify.py` mirrored accordingly. Near-singular regression
      test added.
- [x] **Upgrade: `SquareRootEngine` transactional parity (§6.1).** Added
      `process_frame`, `process_simultaneous_observations`,
      `process_batch_atomic`, `process_optional_observation`, `current_time`,
      `current_input` — the same all-or-nothing §6.1 surface as the Joseph
      `Engine` (staged-`clone` commit, rollback on any failure). Parity and
      rollback tests added (`tests/sqrt_and_adapters.rs`).
- [x] **Upgrade: `GaussianState::project` follows the §6.3 policy.** A
      sub-tolerance negative quadratic form on a singular nullspace is floored
      at 0; a materially negative one is now a reported
      [`Error::CovarianceNotPsd`] instead of being silently clamped.
- [x] **Upgrade: Nelder–Mead initial simplex no longer duplicates a vertex**
      when the start sits exactly on a box bound (the perturbation is reflected
      toward the interior instead of clipping back onto the base point).
- [x] **Upgrade: CI also gates `cargo test --doc` and `cargo doc` with
      `-D warnings`** (the README already listed doc tests as part of the
      suite; the workflow now enforces both).
- [x] Re-baselined formatting with rustfmt 1.99 (the CI toolchain): the
      Component III files were formatted by a different rustfmt and failed the
      `cargo fmt --check` gate on CI.
