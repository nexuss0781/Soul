# API Migration Guide

Everything in this release is **additive**. No item was renamed, moved or
removed: every import that compiled against v0.2.0 before this change still
compiles unchanged. This document exists so that new code can adopt the facade
deliberately, and so that the *newly reachable* items are discoverable.

---

## 1. Do nothing — and still get everything

```rust
use emotion_engine::Engine;                                    // still valid
use emotion_engine::calibration::empirical::StudyReport;       // still valid
use emotion_engine::linalg::mul;                               // still valid
```

Module paths are permanent (see [FACADE.md §5](FACADE.md#stability-rules)).

---

## 2. Recommended: one import

| Before | After |
|---|---|
| `use emotion_engine::{Engine, ModelParams, Record, Reading, Error};` | `use emotion_engine::prelude::*;` |
| `use emotion_engine::{SquareRootEngine, ScalarObservation, TimestampFrame, Tolerance};` | `use emotion_engine::prelude::*;` |
| `use emotion_engine::{GaussianState, PredictiveDistribution, Innovation, ForcingSegment, InnovationDiagnostics};` | `use emotion_engine::prelude::*;` |

For the full space (Component I substrate, linear algebra, study types):

```rust
use emotion_engine::facade::*;
```

---

## 3. Path map — old → facade

### Parameters, records, errors

| Old path | Facade path |
|---|---|
| `emotion_engine::ModelParams` | `facade::ModelParams` / `facade::parameters::ModelParams` |
| `emotion_engine::Tolerance` | `facade::Tolerance` / `facade::parameters::Tolerance` |
| `emotion_engine::Record` | `facade::Record` / `facade::records::Record` |
| `emotion_engine::RecordKind` | `facade::RecordKind` / `facade::records::RecordKind` |
| `emotion_engine::Reading` | `facade::Reading` / `facade::records::Reading` |
| `emotion_engine::ScalarObservation` | `facade::ScalarObservation` / `facade::records::ScalarObservation` |
| `emotion_engine::TimestampFrame` | `facade::TimestampFrame` / `facade::records::TimestampFrame` |
| `emotion_engine::Error`, `Result` | `facade::Error`, `facade::Result` / `facade::error_api::*` |

### Component I

| Old path | Facade path |
|---|---|
| `emotion_engine::Spectral` | `facade::Spectral` / `facade::component_i::Spectral` |
| `emotion_engine::Transition` | `facade::Transition` / `facade::component_i::Transition` |
| `emotion_engine::equilibrium_point` | `facade::equilibrium_point` / `facade::component_i::equilibrium_point` |
| `emotion_engine::contraction_factor` | `facade::contraction_factor` |
| `emotion_engine::stationary_covariance` | `facade::stationary_covariance` |
| `emotion_engine::equilibrium::stationary_residual` | **`facade::stationary_residual`** (new at root) |
| `emotion_engine::equilibrium::lyapunov_residual` | **`facade::lyapunov_residual`** (new at root) |
| `emotion_engine::spectral::reconstruct` | **`facade::reconstruct`** (new at root) |

### Component II

| Old path | Facade path |
|---|---|
| `emotion_engine::Engine` | `facade::Engine` / `facade::component_ii::Engine` |
| `emotion_engine::EngineState` | `facade::EngineState` |
| `emotion_engine::StepOutcome` | `facade::StepOutcome` |
| `emotion_engine::SquareRootEngine` | `facade::SquareRootEngine` |
| `emotion_engine::SqrtStepOutcome` | `facade::SqrtStepOutcome` |
| `emotion_engine::GaussianState` | `facade::GaussianState` |
| `emotion_engine::PredictiveDistribution` | `facade::PredictiveDistribution` |
| `emotion_engine::Innovation` | `facade::Innovation` |
| `emotion_engine::ForcingSegment` | `facade::ForcingSegment` |
| `emotion_engine::Prediction` | `facade::Prediction` |
| `emotion_engine::PosteriorUpdate` | `facade::PosteriorUpdate` |
| `emotion_engine::predict_step` and friends | `facade::{predict_step, predict_piecewise, predict_mean_equilibrium, assimilate, assimilate_standard, covariance_reduction, observe_update, predictive_measurement, predictive_distribution, sqrt_predict_step, sqrt_assimilate}` |

### Sensors and diagnostics

| Old path | Facade path |
|---|---|
| `emotion_engine::WhitenedPair` | `facade::WhitenedPair` / `facade::sensors::WhitenedPair` |
| `emotion_engine::remove_offset` | `facade::remove_offset` |
| `emotion_engine::observe_with_offset` | `facade::observe_with_offset` |
| `emotion_engine::InnovationDiagnostics` | `facade::InnovationDiagnostics` / `facade::diagnostics_api::*` |
| `emotion_engine::NumericalDiagnostics` | `facade::NumericalDiagnostics` |
| `emotion_engine::sanitize_covariance` | `facade::sanitize_covariance` |

### Linear algebra

All 25 operators are grouped rather than flattened, to avoid collisions with
common names (`apply`, `dot`, `norm`, `det`, `mul`, `add`, `sub`, `scale`, …):

| Old path | Facade path |
|---|---|
| `emotion_engine::Mat2`, `Vec2` | `facade::Mat2`, `facade::Vec2` (also `facade::constants::*`) |
| `emotion_engine::linalg::{mul, add, apply, dot, norm, det, trace, inverse, inverse_symmetric, cholesky_spd, psd_sqrt_lower, givens, outer, identity, zeros, transpose, symmetrize, scale, sub, vec_add, vec_sub, vec_scale, norm_sq, all_finite, vec_finite}` | `facade::linear_algebra::{…}` — same names, one namespace |

```rust
// Recommended import style for the substrate:
use emotion_engine::facade::linear_algebra::{psd_sqrt_lower, mul, transpose};
```

### Component III

| Old path | Facade path |
|---|---|
| `emotion_engine::calibrate` | `facade::calibrate` / `facade::calibration_api::calibrate` |
| `emotion_engine::CalibrationResult` | `facade::CalibrationResult` |
| `emotion_engine::FactorParams` | `facade::FactorParams` |
| `emotion_engine::FACTOR_VECTOR_LEN` | `facade::FACTOR_VECTOR_LEN` |
| `emotion_engine::OptimizerConfig`, `OptimizeResult`, `minimize` | `facade::{OptimizerConfig, OptimizeResult, minimize}` |
| `emotion_engine::CoordinateTransform` | `facade::CoordinateTransform` |
| `emotion_engine::observability_matrix`, `is_observable`, `is_observable_schedule`, `likelihood_invariance_error` | `facade::{…}` |
| `emotion_engine::SdeSimulator`, `ObservationDesign`, `ObservationStream`, `StudyConfig`, `StudyReport` | `facade::{…}` |
| `emotion_engine::calibration_log_likelihood` | `facade::calibration_log_likelihood` |
| `emotion_engine::simulate_observation_stream` | `facade::simulate_observation_stream` |
| `emotion_engine::parameter_recovery_study` | `facade::parameter_recovery_study` |
| `emotion_engine::calibration::likelihood::negative_log_likelihood_or_penalty` | **`facade::negative_log_likelihood_or_penalty`** (new at root) |
| `emotion_engine::calibration::likelihood::observation_count` | **`facade::observation_count`** (new at root) |
| `emotion_engine::calibration::encoding::model_from_factor_vec` | **`facade::model_from_factor_vec`** (new at root) |
| `emotion_engine::calibration::empirical::predictive_log_density_per_observation` | **`facade::predictive_log_density_per_observation`** (new at root) |
| `emotion_engine::calibration::empirical::eigenvalue_relative_error` | **`facade::eigenvalue_relative_error`** (new at root) |
| *(not public before)* `congruence_aligned_errors` | **`facade::congruence_aligned_errors`** — now `pub`, signature unchanged |
| *(did not exist)* — | **`facade::congruence_alignment`** — the alignment `T` on its own |

---

## 4. New capabilities, not just new paths

| Capability | How |
|---|---|
| Write code once for either formulation | bound on `facade::StreamingEngine` |
| Hold an engine whose formulation is a runtime choice | `Box<dyn facade::MonitorableEngine>` |
| Depend on read-only health without mutation ability | `facade::NumericalHealth` |
| Query `tolerance()` on the square-root engine | `SquareRootEngine::tolerance` |
| Query `numerical_diagnostics()` on the square-root engine | `SquareRootEngine::numerical_diagnostics` |
| Get a validated forecast from the square-root engine | `SquareRootEngine::predict_state` |
| Get a full predictive law from the square-root engine | `SquareRootEngine::predictive_distribution` |
| Reconstruct covariances from square-root telemetry | `SqrtStepOutcome::{predicted_covariance, posterior_covariance}` |
| Report the crate version from code | `facade::VERSION` |
| State the model dimension symbolically | `facade::STATE_DIMENSION` |

---

## 5. `SquareRootEngine` parity status

Before this release the two estimators differed on the accessors listed in
[FACADE.md §3.3](FACADE.md#33-parity-gap-closures-on-squarerootengine). They now
match. The only intentional remaining difference is representation-specific:

| `Engine` only | `SquareRootEngine` only | Both |
|---|---|---|
| explicit `P` in telemetry | `sqrt_covariance()`, `covariance()` | `state`, `gaussian_state`, `predict*`, `predictive_*`, `tolerance`, `innovation_diagnostics`, `numerical_diagnostics`, `drift`, `diffusion`, `drift_center`, `spectral`, `observation_count`, `last_innovation`, `process*` |

`process_detailed` returns a different telemetry type on each
(`StepOutcome` vs. `SqrtStepOutcome`) because the natural per-step quantity
differs (`P⁻` vs. `S⁻`). Both types are `Copy` and carry the same semantic
fields; use the covariance helpers to compare them.

---

## 6. Migration checklist

- [ ] Replace ad-hoc import lists with `use emotion_engine::prelude::*;` where a streaming loop is all you need.
- [ ] Replace `use emotion_engine::linalg::…` with `use emotion_engine::facade::linear_algebra::…`.
- [ ] Replace direct `calibration::likelihood` / `calibration::encoding` /
      `calibration::empirical` paths with the root re-exports.
- [ ] If you held a concrete `&Engine` in a signature only for call-site
      flexibility, consider `&dyn StreamingEngine`.
- [ ] If you special-cased the square-root engine to access volatility or
      diagnostics, drop the special case — both engines now answer.
- [ ] Re-run `cargo test --all-targets` — `tests/facade_parity.rs` asserts the
      whole contract above.
