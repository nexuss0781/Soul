# Error Taxonomy and Recovery Policy

The crate's failure model follows paper §6.1: **a rejected input is a reported
failure, never a fabricated result**. Every variant below corresponds to a
condition the specification requires to be rejected explicitly.

```rust
use emotion_engine::prelude::*;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    InvalidParameters(String),
    InvalidRecord(String),
    TimestampRegression { tau: f64, current: f64 },
    InvalidVariance { r: f64 },
    NonFinite { context: &'static str, value: f64 },
    CovarianceNotPsd { context: String },
    NumericalOverflow { context: String },
}

impl std::fmt::Display for Error { /* human message per variant */ }
impl std::error::Error for Error {}
```

`Error` is `Clone + PartialEq`, so it can be stored, compared in tests and sent
across channels. It implements `std::error::Error`, so `?`, `Box<dyn Error>` and
`anyhow`-style crates interoperate.

---

## 1. The one invariant

```text
Ok(…)   ⇒ the record was applied (or the query answered).
Err(e)  ⇒ nothing was applied; the engine is bit-identical to before the call.
```

This holds for every fallible method on `Engine` / `SquareRootEngine`, including
`process_frame`, `process_batch_atomic`, `process_simultaneous_observations` and
`process_optional_observation`. There is no partial application and no
"mostly applied" state.

Two corollaries:

- **Retrying a deterministic rejection is pointless.** Every validation is a pure
  function of the inputs; the same record will be rejected identically.
- **A retry after changing configuration is meaningful** — e.g. fixing `r > 0` in
  the sensor configuration, or resampling a malformed payload.

---

## 2. Variants

### `InvalidParameters(String)`

Model parameters violate paper §2.1 / §6.1.

Typical causes: `A` not symmetric, `A` not positive definite, `D = L Lᵀ` not PSD,
`P₀` not PSD, a non-finite entry in `μ`, `m₀`, `u₀` or `L`, a coordinate
transform `T` with zero determinant, or a factor vector out of the declared
domain.

Where: `ModelParams::validate`, `Engine::new`, `SquareRootEngine::new`,
`Spectral::new`, `CoordinateTransform::new`, `FactorParams::to_model`,
`model_from_factor_vec`.

Policy: **never retry the same parameters.** Fix the model. Note that `L` is a
*factor*: the constraint is on `D = L Lᵀ`, so many valid `L` exist — use
`psd_sqrt_lower` when in doubt.

### `InvalidRecord(String)`

A record payload is malformed.

Typical causes: non-finite timestamp, non-finite `y`, non-finite `h`, wrong
slice lengths in a simulation call, a forcing vector with non-finite entries,
a `WhitenedPair` source whose `R` is not symmetric positive definite, a
prediction request with negative elapsed time.

Where: `Record::validate_payload`, every `process*` method, `predict*`,
`WhitenedPair::whiten*`, `SdeSimulator::generate_dataset`.

Policy: reject the record, log the context string, and fix upstream. This is a
producer bug, not a numerical condition.

### `TimestampRegression { tau, current }`

The record's timestamp precedes the engine's current time (§6.1).

```rust
Error::TimestampRegression { tau: 0.5, current: 1.0 }
```

Why it is rejected rather than clamped: silently applying an old measurement at
a later time is mathematically wrong (it would condition the present on a datum
collected under a different forcing).

Policy: **never reorder inside the engine.** Either drop the record, or re-buffer
upstream and re-drive a fresh engine in correct order. If a whole batch must be
atomic, `process_batch_atomic` rejects the batch as a unit.

### `InvalidVariance { r }`

An observation variance must be strictly positive (§2.2).

Policy: a configuration error. Fix `r` in the sensor specification. Note that
`process_optional_observation` validates `r` even when `y` is `None`, so a
misconfigured sensor is caught before the data arrives.

### `NonFinite { context, value }`

A finite value was expected; `NaN` or `±∞` was supplied or produced (§6.1, §6.3).

`context` is a `&'static str` naming the quantity (e.g. `"predicted mean m⁻"`,
`"innovation predictive variance s"`). `value` is the offending number.

Two distinct readings:

- produced internally → the model is numerically pathological (extreme scales,
  units many orders of magnitude apart). Consider rescaling the state units.
- supplied by the caller → payload bug, same policy as `InvalidRecord`.

### `CovarianceNotPsd { context }`

A covariance failed the declared symmetry/PSD tolerance check (§6.1, §6.3).

The engine **never** silently forces a materially indefinite covariance to PSD.
Sub-tolerance rounding on a singular boundary is corrected and *counted* in
`NumericalDiagnostics`, and is not an error. Anything beyond tolerance is this
error.

Policy: this is a real numerical or model failure. Investigate:

- Was a covariance assembled by hand rather than propagated? Use
  `sanitize_covariance` to see whether it is within tolerance.
- Is the drift/diffusion parameter pair admissible (`A ≻ 0`, `D ⪰ 0`)?
- In an ill-conditioned regime, switch to `SquareRootEngine`, which cannot
  produce a non-PSD `P` by construction.

### `NumericalOverflow { context }`

A candidate quantity overflowed (§6.3). Reported, never corrected silently.

Policy: usually a units/scale problem (`‖A‖`, `‖μ‖`, `r` spanning many orders of
magnitude). It can also signal a diverging prediction far into the future — check
that the requested `τ` and forcing are sane.

---

## 3. Where each variant can appear

| Operation | Possible errors |
|---|---|
| `ModelParams::validate` | `InvalidParameters` |
| `Engine::new` / `SquareRootEngine::new` | `InvalidParameters`, `CovarianceNotPsd` (prior `P₀`), `NonFinite` |
| `process` / `process_detailed` | `InvalidRecord`, `InvalidVariance`, `TimestampRegression`, `CovarianceNotPsd`, `NonFinite`, `NumericalOverflow` |
| `process_frame` / `process_batch_atomic` / `process_simultaneous_observations` | same as `process`, applied to the whole transaction |
| `process_optional_observation` | `InvalidRecord`, `InvalidVariance`, `TimestampRegression`, plus the update-path errors when `y` is `Some` |
| `predict` / `predict_state` / `predict_schedule` | `InvalidRecord` (bad `τ`, `u`, negative duration), `TimestampRegression`, `CovarianceNotPsd`, `NonFinite` |
| `predictive_*` | `InvalidRecord` (bad `h`), `InvalidVariance`, `TimestampRegression`, `NonFinite`, `NumericalOverflow` |
| `Innovation::new`, `observe_update`, `GaussianState::new`, `PredictiveDistribution::*` | `InvalidRecord`, `InvalidVariance`, `CovarianceNotPsd`, `NonFinite`, `NumericalOverflow` |
| `WhitenedPair::whiten*` | `InvalidRecord` (malformed input or non-SPD `R`), `NonFinite` |
| `calibrate` / `calibration_log_likelihood` | `InvalidParameters`, `NumericalOverflow`, plus any record error from the dataset |
| `CoordinateTransform::*` | `InvalidParameters` (singular `T`, or `T A T⁻¹` not symmetric) |
| `likelihood_invariance_error` | any of the above, per model |
| `SdeSimulator::*` | `InvalidParameters`, `InvalidRecord` (length mismatch, bad `r`) |
| `minimize` | **infallible** — pathological points are scored `f64::INFINITY` |

---

## 4. Patterns

### Classify and decide

```rust
use emotion_engine::prelude::*;

fn classify(err: &Error) -> &'static str {
    match err {
        Error::InvalidVariance { .. } => "sensor configuration — fix, do not retry",
        Error::InvalidRecord(_) | Error::InvalidParameters(_) => "producer bug — reject and log",
        Error::TimestampRegression { .. } => "stream ordering — re-buffer upstream",
        Error::NonFinite { .. } => "numerical or payload — investigate scale",
        Error::CovarianceNotPsd { .. } => "numerical/model failure — consider square-root form",
        Error::NumericalOverflow { .. } => "scale problem — check units and horizon",
    }
}
```

### Quarantine instead of dropping

Because `Err` leaves the state untouched, the safe recovery is: keep the belief,
route the offending record to a quarantine queue for offline inspection, and
continue with the next valid record.

```rust
use emotion_engine::prelude::*;

fn ingest(engine: &mut Engine, record: Record) -> Result<()> {
    match engine.process(record) {
        Ok(_) => Ok(()),
        Err(e) => {
            quarantine(record, &e);
            Ok(())          // the belief is unchanged; the stream can continue
        }
    }
}

fn quarantine(_record: Record, _err: &Error) { /* persist for analysis */ }
# Ok::<(), Error>(())
```

### Never do this

```rust
// WRONG: retrying a deterministic rejection loops forever.
loop {
    if engine.process(record).is_ok() { break; }
}

// WRONG: reordering to "fix" a timestamp regression changes the mathematics.
// Let the failure surface; the ordering is the host's responsibility.
```

---

## 5. Warnings versus errors

Some conditions are *not* errors and are surfaced as counters instead (paper
§6.3):

| Condition | Surfaced as | Is it an error? |
|---|---|---|
| Sub-tolerance off-diagonal asymmetry | `numerical_diagnostics().symmetry_corrections` | No — symmetrized and recorded |
| Sub-tolerance negative eigenvalue on a singular boundary | `numerical_diagnostics().psd_floor_corrections` | No — floored and recorded |
| Materially indefinite covariance | `Error::CovarianceNotPsd` | **Yes** |
| Insufficient data for a statistic | `Option::None` from the accessor | No — "not yet" |
| Optimizer did not converge | `OptimizeResult::converged == false` | No — reported in the result |
| Near-singular observed information | `CalibrationResult::standard_errors → None` | No — uncertainty unavailable, say so |

The rule: a *legal numerical adjustment* is a counted warning; a *violation of
the specification* is an error.
