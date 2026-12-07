# Emotion-Engine

A production-ready **Rust** implementation of the mathematics specification
in [`paper.md`](paper.md): *A Label-Free Continuous-State Engine for Affective
Dynamics*. The crate implements:

* **Component I: existence, transition and coupling** (paper §3),
* **Component II: exact sequential state estimation** (paper §4), and
* **Component III: calibration, identifiability and empirical testing**
  (paper §5.1–5.3),

end to end, together with the streaming execution and finite-arithmetic
specification (§6) that makes the mathematics a usable substrate for
downstream AGI components.

The latent state `X_t ∈ ℝ²` follows the SDE

```text
dX_t = ( −A (X_t − μ) + u_t ) dt + L dW_t,      A = Aᵀ ≻ 0,  D = L Lᵀ ⪰ 0
```

and is observed through scalar linear-Gaussian measurements
`Y = hᵀ X + ε, ε ~ N(0, r), r > 0` (§2.2). The engine keeps real numbers — no
emotional categories, no classifiers, no thresholds. Its outputs are the
exact conditional state distribution `N(m, P)` and predictive distributions,
not categorical labels (paper §1).

## Unified API — one facade, one import

Every public capability is gathered into one curated namespace,
`emotion_engine::facade`, organised by paper component and by role, plus an
ergonomic prelude. The facade is **additive**: all module paths keep working.

```rust
use emotion_engine::prelude::*;   // streaming consumers: one import, nothing else
// use emotion_engine::facade::*; // full space: Component I substrate, linear algebra, study types
```

| Facade module | Contents |
|---|---|
| `facade::parameters` | `ModelParams`, `Tolerance` |
| `facade::records` | `Record`, `RecordKind`, `Reading`, `ScalarObservation`, `TimestampFrame` |
| `facade::component_i` | `Spectral`, `Transition`, equilibrium/coupling functions |
| `facade::component_ii` | `GaussianState`, `PredictiveDistribution`, `Innovation`, both engines, prediction/update functions |
| `facade::sensors` | offset removal and `WhitenedPair` whitening (§2.2) |
| `facade::diagnostics_api` | `InnovationDiagnostics`, `NumericalDiagnostics`, `sanitize_covariance` |
| `facade::calibration_api` | calibration, factor encoding, optimizer, identifiability, empirical study |
| `facade::linear_algebra` | the full fixed-size `[f64; 2]` substrate |
| `facade::traits` | `StreamingEngine`, `NumericalHealth`, `MonitorableEngine` |

What the facade adds beyond re-exporting:

* **One engine trait.** `StreamingEngine` is implemented by `Engine` and
  `SquareRootEngine`, so generic or runtime-selected code (`Box<dyn
  MonitorableEngine>`) works with either formulation.
* **Parity.** `SquareRootEngine` now exposes `tolerance()`,
  `numerical_diagnostics()`, `predict_state()` and
  `predictive_distribution()`, matching `Engine`; `SqrtStepOutcome` reconstructs
  its covariances.
* **Previously hidden APIs.** `stationary_residual`, `lyapunov_residual`,
  `reconstruct`, `model_from_factor_vec`, `negative_log_likelihood_or_penalty`,
  `observation_count`, `predictive_log_density_per_observation`,
  `eigenvalue_relative_error` and the full `linalg` substrate are now reachable
  from one place; `congruence_aligned_errors` is now `pub`, and
  `congruence_alignment` is new.
* **Metadata.** `facade::VERSION`, `facade::STATE_DIMENSION`.

Full integration documentation lives in [`Documentation/`](Documentation/README.md),
including architecture, complete API reference, AGI integration recipes,
migration map and verification record.

## Why Rust

Paper §10 gives the implementation-language verdict: **Rust** over C++. The
state and matrices are fixed-size, so both languages can express the same
`Θ(n)`-time, `O(1)`-working-memory algorithm, but Rust's safe subset provides
strong memory- and data-race-safety guarantees while allowing fixed-size,
allocation-free state updates. The crate is `#![forbid(unsafe_code)]` and has
**no third-party dependencies**.

## Build and test

Requires a Rust toolchain (CI uses the official stable one):

```sh
cargo build                   # library
cargo test --all-targets      # unit + integration verification suite
cargo test --doc              # documentation examples
cargo run --example stream    # end-to-end Component II demonstration
cargo bench                   # Joseph vs square-root streaming throughput
python3 verification/verify.py  # independent numerical verification artifact
```

CI (`.github/workflows/ci.yml`) gates on `cargo fmt --all -- --check`,
`cargo clippy --all-targets --all-features -- -D warnings`,
`cargo test --all-targets`, `cargo test --doc`, `cargo doc` (warnings denied),
and `python3 verification/verify.py`.

## Architecture — Component II spec-to-code mapping

| Paper specification | Implementation |
| --- | --- |
| §4, §4.4 Conditional Gaussian state, MMSE identity `E[‖X−a‖² \| H] = tr P + ‖m−a‖²` | `state::GaussianState` (moments, density, Loewner order, MMSE) |
| §4.1 Thm 5, Eq. 12: exact prediction `m⁻ = x* + F(m − x*)`, `P⁻ = F P Fᵀ + Q` | `estimation::{predict_step, predict_mean_equilibrium, Prediction}` |
| §4.4 multi-step forecasts under piecewise-constant forcing | `estimation::{predict_piecewise, ForcingSegment}`, `Engine::predict_schedule` |
| §4.2 Thm 6, Eq. 13–14: exact posterior, gain `k = P⁻h / s` | `estimation::{observe_update, assimilate_standard, PosteriorUpdate}` |
| §4.2 Eq. 15 / §6.3: Joseph covariance form | `estimation::assimilate` (default update path) |
| §4.2 covariance reduction `P⁻ − P⁺ = P⁻hhᵀP⁻ / s ⪰ 0` | `estimation::covariance_reduction` |
| §4.3 Thm 7, Eq. 16: predictive density, log-likelihood, standardized innovation `z` | `estimation::{Innovation, predictive_measurement, predictive_distribution}`, `state::PredictiveDistribution` |
| §4.3 streaming calibration diagnostics (constant memory) | `diagnostics::InnovationDiagnostics` (mean/variance/skewness/kurtosis of `z`, lag-1 autocorrelation, NIS, log-likelihood) |
| §2.1 Def. 1 intra-timestamp ordering, simultaneous observations | `engine::{TimestampFrame, ScalarObservation}`, `Engine::process_frame`, `Engine::process_simultaneous_observations` |
| §2.2 missing observations (prediction only) | `Engine::process_optional_observation` |
| §2.2 offsets and correlated vector sensors (pre-core whitening adapter) | `adapter::{remove_offset, observe_with_offset, WhitenedPair}` |
| §6.1 initialization and transactional semantics | `Engine::new`, `Engine::process_detailed`, `Engine::process_batch_atomic`, `Clone` branching; identical all-or-nothing frame/batch surface on `SquareRootEngine` (`process_frame`, `process_simultaneous_observations`, `process_batch_atomic`, `process_optional_observation`) |
| §6.2 end-to-end record loop | `Engine::process`, `engine::StepOutcome` (prior, posterior, innovation) |
| §6.3 scale-aware tolerance, recorded symmetry corrections | `tolerance::Tolerance`, `diagnostics::{NumericalDiagnostics, sanitize_covariance}` |
| §6.3 optional square-root covariance filtering `P = S Sᵀ` | `sqrt_filter::{SquareRootEngine, sqrt_predict_step, sqrt_assimilate}` (Givens QR) |
| §7 Thm 10: `Θ(n)` time, `O(1)` working memory | allocation-free `Engine` / `SquareRootEngine`; see `cargo bench` |
| §8 worked instance | `tests/worked_instance.rs`, `examples/stream.rs` |
| §9 verification record | `tests/` and `verification/verify.py` |

### Component I substrate

| Paper specification | Implementation |
| --- | --- |
| §2.1 parameters, `D = L Lᵀ` | `params::ModelParams` |
| §2.2 input records | `records::{Record, RecordKind, Reading}` |
| §3.1 Thm 1–2: exact conditional transition (Eq. 5–7) | `transition::Transition` (`F_Δ, G_Δ, Q_Δ`) |
| §3.2 fixed-size spectral evaluation (Eq. 8) | `spectral::Spectral` (analytic 2×2 eigendecomposition, `φ` via `expm1`) |
| §3.3 Thm 3: composition (Eq. 9) | `Transition::compose` |
| §3.4 Thm 4: equilibrium, contraction, stationary covariance | `equilibrium::{equilibrium_point, contraction_factor, stationary_covariance}` |

### Component III — calibration, identifiability and empirical testing

| Paper specification | Implementation |
| --- | --- |
| §5.1 Eq. 17: constraint-preserving factor parameterization `A = BBᵀ + a_min I`, `D = LLᵀ`, `P₀ = JJᵀ`, 19-d factor vector | `calibration::encoding::FactorParams` (`to_vec`/`from_vec`, `from_model`/`to_model`, `FACTOR_VECTOR_LEN`) |
| §5.1 Eq. 18: calibration objective `θ̂ = argmax Σᵢ ℓᵢ(θ)` as one streaming `Engine` pass | `calibration::likelihood::calibration_log_likelihood` |
| §5.1 declared bounded/regularized parameter domain, documented optimizer (multi-start Nelder–Mead, dependency-free) | `calibration::optimizer::{minimize, OptimizerConfig, OptimizeResult}` (box bounds + optional ridge) |
| §5.1 batch calibration API; no online learning | `calibration::calibrate`, `CalibrationResult` (fitted model, factors, log-likelihood, optimizer diagnostics) |
| §5.1/§5.3 asymptotic standard errors from the observed information (finite-difference Hessian, Gauss–Jordan inverse) | `CalibrationResult::standard_errors` |
| §5.2 Prop. 8 coordinate ambiguity `X' = T X` (orthogonal `T` preserves the symmetric-`A` class) | `calibration::identifiability::CoordinateTransform` (`transform_model`, `transform_records`, `transform_observation_vector`, `is_orthogonal`) |
| §5.2 likelihood invariance under Prop. 8 | `calibration::identifiability::likelihood_invariance_error` |
| §5.2 observability rank-2 condition `rank[[hᵀ],[hᵀA]] = 2`, schedules | `calibration::identifiability::{observability_matrix, is_observable, is_observable_schedule}` |
| §5.3 simulation-based protocol: exact spectral SDE latent simulation, observation design, recovery study | `calibration::empirical::{SdeSimulator, ObservationDesign, ObservationStream, parameter_recovery_study, StudyConfig, StudyReport}` |
| §5.3 steps 4–6: invariant spectrum error, congruence-aligned parameter errors, standardized-innovation moments, held-out vs misspecified predictive log density | `StudyReport` fields and `calibration::empirical::{eigenvalue_relative_error, congruence_aligned_errors}` |

### Verification suite

| File | Coverage |
| --- | --- |
| `tests/component_ii_estimation.rs` | Thm 5 identities and stationary limit; Thm 6 Joseph ≡ standard, Loewner dominance, MMSE optimality, simultaneous-update commutativity, singular and ill-conditioned regimes; Thm 7 calibration of `z` on a long simulated SDE path and misspecification detection; irregular variable-forcing/missing-observation stream vs a full joint-Gaussian oracle |
| `tests/component_iii_calibration.rs` | §5.1 19-d factor parameterization round trip and bounds, calibration objective = streaming `Engine` pass, batch `calibrate` optimality/admissibility, asymptotic standard errors; §5.2 Prop. 8 likelihood invariance, non-orthogonal rejection, observability rank-2 conditions; §5.3 end-to-end recovery study (innovation moments, spectrum, held-out vs misspecified predictive density, congruence-aligned errors), predictive parity vs the true model |
| `tests/sqrt_and_adapters.rs` | `SquareRootEngine` vs Joseph `Engine` on long irregular streams and ill-conditioned/singular regimes; whitened 2-channel sensors vs a direct multivariate Kalman filter; transactional frames, atomic batches, counterfactual `Clone` branching |
| `tests/worked_instance.rs`, `tests/filter_oracle.rs`, `tests/innovation.rs`, `tests/engine_semantics.rs`, `tests/transition_checks.rs` | paper §8–9 oracles |

## Streaming usage

```rust
use emotion_engine::{Engine, ForcingSegment, ModelParams, Record, SquareRootEngine};

let params = ModelParams::new(
    [[0.8, 0.22], [0.22, 0.5]],        // A (symmetric positive definite)
    [0.1, 0.05],                       // μ
    [[0.5477, 0.0], [0.1461, 0.4227]], // L with L Lᵀ = D
    [0.4, -0.1],                       // m₀
    [[0.7, 0.15], [0.15, 0.45]],       // P₀
    [0.2, -0.12],                      // u₀
    0.0,                               // t₀
);
let mut engine = Engine::new(params)?;
let mut sqrt_engine = SquareRootEngine::new(params)?; // §6.3 square-root form

// Assimilate a scalar measurement; inspect prior, posterior and innovation.
let step = engine.process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;
let innov = step.innovation.unwrap();
println!("z = {}, log p(y | H) = {}", innov.z, innov.log_density);
sqrt_engine.process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;

engine.process(Record::set_input(1.0, [0.0, 0.0]))?;       // forcing change
let reading = engine.process(Record::read(1.0))?.unwrap(); // emit (m, P)

// Read-only forecasts (§4.4).
let (m_pred, p_pred) = engine.predict(2.0, [0.0, 0.0])?;
let planned = engine.predict_schedule(&[
    ForcingSegment::new(0.5, [0.0, 0.0]),
    ForcingSegment::new(0.5, [0.25, -0.1]),
])?;
let y_pred = engine.predictive_at_current([1.0, 0.4], 0.2)?;

// Constant-memory calibration diagnostics (Thm 7).
let diag = engine.innovation_diagnostics();
println!("n = {}, Σℓ = {}", diag.count(), diag.log_likelihood());
# let _ = (reading, m_pred, p_pred, planned, y_pred);
# Ok::<(), emotion_engine::Error>(())
```

## Batch calibration (Component III)

Calibration is a *batch* operation: build a constraint-preserving 19-d factor
vector from an initial admissible model, maximize the streaming log-likelihood
over the declared bounded domain, and report the fit with asymptotic standard
errors (paper §5.1). A simulation-based recovery study validates the protocol
end to end (§5.3).

```rust
use emotion_engine::calibration::{
    calibrate, simulate_observation_stream, CalibrationResult, ObservationDesign, OptimizerConfig,
};
use emotion_engine::{ModelParams, Record};

let model = ModelParams::new(/* … as above … */);
let design = ObservationDesign::default();
let dataset: Vec<Record> = simulate_observation_stream(&model, &design, seed)?.records;

let config = OptimizerConfig {
    max_iterations: 6_000,
    max_evaluations: 300_000,
    simplex_rel_tol: 1e-7,
    regularization: 0.0,       // §5.1: optional ridge on the factor vector
    restarts: 4,
    seed: 0x5eed,
    bounds: Some(emotion_engine::FactorParams::default_bounds()),
};

let result: CalibrationResult = calibrate(&model, &dataset, &config)?;
println!("fitted Σℓ = {}", result.log_likelihood);
if let Some(se) = result.standard_errors(&dataset) {
    println!("asymptotic SEs over the 19-d factor vector: {se:?}");
}
```

Coordinate ambiguity (§5.2) means the recovered factors are defined only up to
an orthogonal `T`; the invariant spectrum of `A`, the predictive log-density
and the standardized innovations are the observable recovery quantities. The
optimizer is a definition of the objective, not a claim of unbiased finite-
sample recovery (paper §5.1).

## Design guarantees

* **Exact transitions, no time stepping.** `F_Δ, G_Δ, Q_Δ` are evaluated
  through the spectral decomposition of `A` — exact for the mathematical
  model, no discretization error.
* **Exact Bayesian filtering.** Under the model, the streamed `N(m, P)` *is*
  the conditional law of `X_t` given the history (Thm 5–6); `m` is the MMSE
  estimator and the summed log-densities are the exact log-likelihood
  (Thm 7).
* **Two covariance representations.** The Joseph form (default) and a
  Givens-QR square-root filter (`P = S Sᵀ`, PSD by construction) agree to
  machine precision on well-conditioned streams.
* **Transactional streaming.** A rejected record or batch (bad timestamp,
  `r ≤ 0`, non-finite value, failed covariance check) leaves the state
  completely unchanged; failures are reported, never fabricated.
* **Scale-aware numerics.** Symmetry and PSD are checked with declared
  tolerances; sub-tolerance corrections are recorded in
  `NumericalDiagnostics`, and an indefinite covariance is a reported failure,
  never silently forced to PSD.
* **Constant cost per record.** `Θ(n)` total work, `O(1)` working memory and
  zero heap allocation per record (paper Thm 10).

## Scope and epistemic status

This repository implements the mathematical engine of the paper. It is a
precise, testable candidate construction — not a claim that two coordinates
exhaust emotion, and not an empirically validated account of any individual.
Component III implements the paper's calibration, identifiability and
empirical-testing machinery, but the *application* of calibration to a
specific dataset — coordinate anchoring, design choices and validation —
remains a separate obligation of the study design (paper §5.3); no
human-subject dataset is included. The calibration objective defines an
estimation target and its optimization, not a guarantee of unbiased
finite-sample recovery (paper §5.1).
