# The Unified Facade

`emotion_engine::facade` is the single, curated namespace for the whole crate.
This document explains what it contains, why it is shaped that way, what it adds
to the shipped API, and the rules that keep it stable.

---

## 1. Why a facade

The shipped crate is a set of focused modules: `params`, `records`, `spectral`,
`transition`, `equilibrium`, `state`, `estimation`, `engine`, `sqrt_filter`,
`diagnostics`, `adapter`, `calibration::{encoding, likelihood, optimizer,
identifiability, empirical}`, `linalg`, `error`. That decomposition is right for
implementation — each module owns one theorem — but it is the wrong shape for a
consumer, which has to answer three questions before it can write a line:

1. *Which of the twenty modules do I `use` for a streaming loop?*
2. *Which types are the public contract and which are internals?*
3. *How do I write code that works with either numeric formulation?*

The facade answers all three. It is **additive**: it re-exports, it never hides,
and every original path keeps working.

---

## 2. Shape

```text
emotion_engine::facade
├── parameters          ModelParams, Tolerance                     (§2.1, §6.1, §6.3)
├── records             Record, RecordKind, Reading,
│                       ScalarObservation, TimestampFrame          (§2.1 Def. 1, §2.2)
├── constants           Vec2, Mat2, STATE_DIMENSION
├── component_i         Spectral, Transition, equilibrium/coupling  (§3)
├── component_ii        GaussianState, PredictiveDistribution,
│                       Innovation, Engine, SquareRootEngine, …     (§4)
├── sensors             remove_offset, observe_with_offset,
│                       WhitenedPair                               (§2.2)
├── diagnostics_api     InnovationDiagnostics, NumericalDiagnostics,
│                       sanitize_covariance                        (§4.3, §6.3)
├── linear_algebra      all 25 fixed-size operators
├── calibration_api     calibrate, FactorParams, OptimizerConfig,
│                       CoordinateTransform, StudyReport, …         (§5)
├── error_api           Error, Result                              (§6.1)
├── traits              StreamingEngine, NumericalHealth,
│                       MonitorableEngine
├── VERSION             env!("CARGO_PKG_VERSION")
└── *                   flat re-exports of every group above, with no collisions
```

and, at the crate root:

```rust
emotion_engine::prelude       // the one-line import for streaming consumers
```

The table below is the whole namespace in one page.

| Group | Items |
|---|---|
| `parameters` | `ModelParams`, `Tolerance` |
| `records` | `Record`, `RecordKind`, `Reading`, `ScalarObservation`, `TimestampFrame` |
| `constants` | `Vec2`, `Mat2`, `STATE_DIMENSION` |
| `component_i` | `Spectral`, `Transition`, `equilibrium_point`, `contraction_factor`, `stationary_covariance`, `stationary_residual`, `lyapunov_residual`, `reconstruct` |
| `component_ii` | `GaussianState`, `PredictiveDistribution`, `Innovation`, `Prediction`, `PosteriorUpdate`, `ForcingSegment`, `Engine`, `EngineState`, `StepOutcome`, `SquareRootEngine`, `SqrtStepOutcome`, `predict_step`, `predict_mean_equilibrium`, `predict_piecewise`, `assimilate`, `assimilate_standard`, `covariance_reduction`, `observe_update`, `predictive_measurement`, `predictive_distribution`, `sqrt_predict_step`, `sqrt_assimilate` |
| `sensors` | `remove_offset`, `observe_with_offset`, `WhitenedPair` |
| `diagnostics_api` | `InnovationDiagnostics`, `NumericalDiagnostics`, `sanitize_covariance` |
| `linear_algebra` | `identity`, `zeros`, `transpose`, `symmetrize`, `mul`, `add`, `sub`, `scale`, `vec_add`, `vec_sub`, `vec_scale`, `apply`, `dot`, `norm_sq`, `norm`, `det`, `trace`, `inverse_symmetric`, `inverse`, `outer`, `givens`, `cholesky_spd`, `psd_sqrt_lower`, `all_finite`, `vec_finite` |
| `calibration_api` | `calibrate`, `calibration_log_likelihood`, `negative_log_likelihood_or_penalty`, `observation_count`, `FactorParams`, `model_from_factor_vec`, `FACTOR_VECTOR_LEN`, `OptimizerConfig`, `OptimizeResult`, `minimize`, `CalibrationResult`, `CoordinateTransform`, `observability_matrix`, `is_observable`, `is_observable_schedule`, `likelihood_invariance_error`, `SdeSimulator`, `ObservationDesign`, `ObservationStream`, `simulate_observation_stream`, `predictive_log_density_per_observation`, `StudyConfig`, `StudyReport`, `parameter_recovery_study`, `eigenvalue_relative_error`, `congruence_alignment`, `congruence_aligned_errors` |
| `error_api` | `Error`, `Result` |

---

## 3. What the facade actually adds

### 3.1 Exposures that were missing from the crate root

These were `pub` inside their modules but not reachable as
`emotion_engine::*`. They now are, and are grouped in the facade:

| Item | Was | Now |
|---|---|---|
| `negative_log_likelihood_or_penalty` | `calibration::likelihood::…` | root + `calibration_api` |
| `observation_count` | `calibration::likelihood::…` | root + `calibration_api` |
| `model_from_factor_vec` | `calibration::encoding::…` | root + `calibration_api` |
| `predictive_log_density_per_observation` | `calibration::empirical::…` | root + `calibration_api` |
| `eigenvalue_relative_error` | `calibration::empirical::…` | root + `calibration_api` |
| `congruence_aligned_errors` | **private** (`fn`) | `pub`, root + `calibration_api` |
| `congruence_alignment` | **did not exist** | new public helper, root + `calibration_api` |
| `stationary_residual` | `equilibrium::…` | root + `component_i` |
| `lyapunov_residual` | `equilibrium::…` | root + `component_i` |
| `reconstruct` (spectral) | `spectral::…` | root + `component_i` |
| The 23 `linalg` free functions | `linalg::…` (only `Mat2`/`Vec2` re-exported) | `linear_algebra` namespace |

The 23 linear-algebra operators are available in the dedicated
`facade::linear_algebra` namespace rather than as bare root names, to avoid
colliding with common identifiers such as `apply`, `dot`, `norm`, `det`, `mul`,
`add`, `sub` and `scale` in consumer crates.

### 3.2 A common trait surface

There was no way to write code against "an engine" without naming a concrete
type. Now:

```rust
pub trait StreamingEngine { /* 17 methods: construction, stream, prediction */ }
pub trait NumericalHealth  { /* 7 methods: tolerance, diagnostics, model views */ }
pub trait MonitorableEngine: StreamingEngine + NumericalHealth {}  // blanket
```

All three are object safe and implemented for both `Engine` and
`SquareRootEngine`. Two consequences:

- **Generic code** with a `E: StreamingEngine` bound monomorphises and keeps all
  zero-cost properties (no boxing, no dynamic dispatch, no allocation).
- **Runtime selection** via `Box<dyn MonitorableEngine>` / `&dyn MonitorableEngine`
  is available when the formulation is a configuration choice.

```rust
use emotion_engine::facade::*;

fn energy<E: StreamingEngine>(engine: &E, horizon: f64) -> Result<f64> {
    let forecast = engine.predict_state(engine.current_time() + horizon, [0.0, 0.0])?;
    Ok(forecast.mmse_trace())
}
# Ok::<(), Error>(())
```

### 3.3 Parity gap closures on `SquareRootEngine`

`SquareRootEngine` lagged `Engine` on four methods. All four now exist with
matching semantics, verified in `tests/facade_parity.rs`:

| Method | Before | Now |
|---|---|---|
| `tolerance()` | missing | present |
| `numerical_diagnostics()` | missing | present (counters updated per committed record, like `Engine`) |
| `predict_state(tau, u_next)` | missing | present |
| `predictive_distribution(tau, u, h, r)` | missing | present |
| `SqrtStepOutcome::predicted_covariance()` | missing | present (`S⁻(S⁻)ᵀ`) |
| `SqrtStepOutcome::posterior_covariance()` | missing | present (`S Sᵀ`) |

The square-root form still does not expose `symmetry_corrections` or
`psd_floor_corrections` as *nonzero* counts, by design: it constructs `P = S Sᵀ`
exactly, so those repairs cannot occur.

### 3.4 A prelude

```rust
use emotion_engine::prelude::*;
```

brings in: `ModelParams`, `Tolerance`, `Record`, `RecordKind`, `Reading`,
`ScalarObservation`, `TimestampFrame`, `Engine`, `EngineState`, `StepOutcome`,
`SquareRootEngine`, `GaussianState`, `PredictiveDistribution`, `Innovation`,
`ForcingSegment`, `InnovationDiagnostics`, `NumericalDiagnostics`, `WhitenedPair`,
`remove_offset`, `observe_with_offset`, `calibrate`, `FactorParams`,
`OptimizerConfig`, `FACTOR_VECTOR_LEN`, `Mat2`, `Vec2`, `Error`, `Result`,
`StreamingEngine`, `VERSION`.

Deliberately excluded from the prelude (use `facade` for these): Component I
substrate, linear algebra, empirical study types. They are not needed by a
streaming consumer and the linear-algebra names are collision-prone.

---

## 4. Usage patterns, by consumer type

### A streaming agent loop

```rust
use emotion_engine::prelude::*;
```

Enough for the entire record → belief → prediction loop.

### A monitoring or health service

```rust
use emotion_engine::facade::{NumericalHealth, InnovationDiagnostics};
```

Depend on the read-only trait only; you cannot mutate the stream even by accident.

### A planner that branches

```rust
use emotion_engine::prelude::*;   // Clone-based counterfactuals
```

### An offline calibration pipeline

```rust
use emotion_engine::facade::calibration_api::*;
```

Everything protocol-related: encoding, objective, optimizer, identifiability,
empirical study.

### A numerical or mathematical consumer

```rust
use emotion_engine::facade::{component_i::*, linear_algebra::*};
```

The substrate: exact transitions, equilibrium and the `[f64; 2]` operators.

---

## 5. Stability rules

1. **Additive only.** Within a minor version the facade gains items; it never
   removes or renames one. Anything reachable through a module path stays
   reachable.
2. **Module paths are permanent.** `emotion_engine::engine::Engine`,
   `emotion_engine::calibration::empirical::SdeSimulator`-style paths are part of
   the API. The facade is the recommended route, not a replacement.
3. **Two names for the same item are the same item.** `facade::Engine` *is*
   `engine::Engine`; `facade::calibration_api::FactorParams` *is*
   `calibration::FactorParams`. No wrapper newtypes, no conversions, no cost.
4. **Traits are the contract for substitutability.** If a method is on
   `StreamingEngine`, every estimator in the crate implements it with identical
   semantics. Adding a method there is a breaking change; adding an inherent
   method is not.
5. **Grouped namespaces before flat names.** New names go in their component
   namespace first and are flattened only when the name is unambiguous.
6. **No dependencies, no unsafe.** The facade introduces neither.

---

## 6. Design rationale worth knowing

**Why component grouping rather than capability grouping?** The paper is
organised by component, every module doc-comment cites the component, and the
guarantees are component-specific (existence vs. filtering vs. identifiability).
A consumer reasoning about correctness reasons in those units.

**Why traits in addition to inherent methods?** Inherent methods remain the
primary, allocation-free API — `engine.process(record)` is what you should write.
The traits exist for (a) generic algorithms, (b) runtime selection, (c)
read-only capability separation (`NumericalHealth` cannot mutate). They are opt-in
by construction: nothing forces dynamic dispatch.

**Why is `new_from_params` on `StreamingEngine` rather than a separate
constructor trait?** Because a generic function that owns its engine needs to
build it (`fn run<E: StreamingEngine>(params: ModelParams)`) and splitting the
bound would force every such signature to name two traits for no benefit.

**Why no `serde`/`FFI` bindings?** The crate's guarantee is zero third-party
dependencies. The state types are plain `Copy` `f64` arrays, so serialising them
in the host is trivial and is the host's policy decision (endianness, framing,
schema). See [AGI_INTEGRATION.md §13–14](AGI_INTEGRATION.md#13-threading-and-ownership)
for the determinism and threading properties that make this safe.
