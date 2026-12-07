# AGI Integration Guide

How to embed `emotion-engine` in an autonomous system. Every recipe below is
complete, compiles against the shipped crate, and is exercised by the test suite
or by the doc-examples (indicated per recipe).

**Mental model.** The engine is a *state estimator*, not a policy. It maintains an
exact Gaussian belief about a two-dimensional latent affective state and tells
you, at any moment: the current belief `N(m, P)`, the distribution of the next
measurement, and how surprising the measurements you just gave it were. Everything
else — what to do with that belief — belongs to your system.

**What you get per record:**

| Output | Where | Use it for |
|---|---|---|
| posterior `N(m, P)` | `Reading`, `state()`, `gaussian_state()` | the belief your planner consumes |
| prior and posterior of the step | `StepOutcome::{m_minus, p_minus, m, p}` | attribution: how much did this datum move the belief |
| innovation `(ν, s, z, ℓ)` | `StepOutcome.innovation`, `last_innovation()` | surprise, anomaly scoring, likelihood |
| predictive distribution | `predictive_at_current`, `predictive_distribution` | expected next measurement, planning |
| streaming statistics | `innovation_diagnostics()` | calibration monitoring, drift detection |
| covariance health | `numerical_diagnostics()` | numerical-fault detection |

---

## 0. The invariant to design around

```text
engine state after a call = state before the call, or state after one fully
validated record. Never anything in between.
```

That single property (paper §6.1) lets you treat the engine as a transactional
store: submit a record, check `Result`, and on `Err` keep operating on the
unchanged belief. No rollback logic is needed in the host.

---

## 1. Choose a formulation

```rust
use emotion_engine::prelude::*;

let params = ModelParams::new(/* … */);
let mut engine = Engine::new(params)?;            // Joseph form: default choice
// or
let mut engine = SquareRootEngine::new(params)?;  // P = S Sᵀ: better conditioned
```

Decide by regime:

- Observation noise `r` comparable to or larger than the state variance → either.
- `r` many orders of magnitude below `‖P‖`, or `P₀`/`D` exactly singular over long
  streams → `SquareRootEngine` (it halves the conditioning number and is PSD by
  construction).
- You want the reconstructed covariance in telemetry → both; the square-root form
  additionally exposes `sqrt_covariance()`.

To defer the decision to runtime:

```rust
use emotion_engine::facade::MonitorableEngine;

fn make(formulation: &str, params: ModelParams) -> Result<Box<dyn MonitorableEngine>> {
    Ok(match formulation {
        "sqrt" => Box::new(SquareRootEngine::new(params)?),
        _ => Box::new(Engine::new(params)?),
    })
}
```

*(covered by `tests/facade_parity.rs::streaming_engine_is_object_safe`)*

---

## 2. The streaming loop

The normal operating pattern: one record at a time, in timestamp order.

```rust
use emotion_engine::prelude::*;

fn drive(engine: &mut Engine, batch: &[Record]) -> Result<()> {
    for &record in batch {
        match engine.process(record)? {
            Some(reading) => {
                // A `read` record: publish the belief to the rest of the system.
                let belief = GaussianState::new(reading.m, reading.p, engine.tolerance())?;
                publish(&belief);
            }
            None => { /* observe / set_input: belief updated, nothing to emit */ }
        }
    }
    Ok(())
}

fn publish(_belief: &GaussianState) { /* your transport: channels, shared memory, … */ }
# Ok::<(), Error>(())
```

Rules:

1. **Never reorder records.** Timestamps must be non-decreasing; a late record is
   `Error::TimestampRegression` and is *not* applied.
2. **Within a timestamp, observations come before the forcing change** (paper
   §2.1 Def. 1). `TimestampFrame` exists precisely to encode this; use it rather
   than hand-ordering.
3. **A `read` is free of information** — it emits the current belief and adds
   nothing to the likelihood. Use it as the sampling point for your control loop.

### Per-timestamp frames

When several measurements share a timestamp (multi-sensor tick):

```rust
use emotion_engine::prelude::*;

fn tick(engine: &mut Engine, tau: f64, obs: &[ScalarObservation], u_next: Option<Vec2>)
    -> Result<Option<Reading>>
{
    engine.process_frame(TimestampFrame::new(tau, obs, u_next, true))
}
# Ok::<(), Error>(())
```

`process_frame` is atomic: if any observation is rejected, none of them, and not
the forcing change, is applied.

### Batches

`process_batch_atomic(&[Record])` applies a whole slice or nothing. Use it when a
transport hands you a chunk and you cannot tolerate a partially applied chunk.
For unbounded streams prefer the per-record loop: memory stays `O(1)`.

---

## 3. Reading the belief

```rust
let state = engine.state();                 // EngineState { t, u, m, p, log_likelihood }
let belief = engine.gaussian_state();       // GaussianState { m, p }

let [sd0, sd1] = belief.std_devs();         // marginal uncertainties
let corr = belief.correlation();            // coupling of the two coordinates
let (lam, axes) = belief.principal_axes();  // dominant direction of uncertainty
let tr = belief.mmse_trace();               // E‖X − m‖² = total uncertainty
let entropy = belief.differential_entropy();// Option<f64>: None if singular
```

**Uncertainty-aware decisions.** `mmse_trace()`, `std_devs()` and `correlation()`
are the three cheap scalars most planners need: *how uncertain*, *along which
coordinate*, *how coupled*. `loewner_dominates` answers "is this belief strictly
less uncertain than that one", which is what a planner comparing branches wants
rather than a scalar norm.

---

## 4. Prediction, planning, counterfactuals

### One-step and multi-step forecasts

```rust
use emotion_engine::prelude::*;

let (m1, p1) = engine.predict(engine.current_time() + 0.5, [0.0, 0.0])?;
let planned  = engine.predict_schedule(&[
    ForcingSegment::new(0.5, [0.0, 0.0]),
    ForcingSegment::new(1.5, [0.25, -0.1]),   // planned intervention
])?;
let next_obs = engine.predictive_at_current([1.0, 0.4], 0.2)?;  // N(ŷ, s)
let (lo, hi) = next_obs.symmetric_interval(1.96)?;              // 95% interval
# let _ = (m1, p1, planned);
# Ok::<(), Error>(())
```

Predictions are read-only: they never mutate the engine, so a planner can probe
any number of futures per tick.

### Counterfactual branching

The engine is a value (`Clone` in constant space), so branching is `clone()`:

```rust
use emotion_engine::prelude::*;

fn compare(engine: &Engine) -> Result<(Vec2, Vec2)> {
    let mut calm = engine.clone();
    let mut excited = engine.clone();

    calm.process(Record::set_input(engine.current_time(), [0.0, 0.0]))?;
    excited.process(Record::set_input(engine.current_time(), [0.8, 0.6]))?;

    let horizon = engine.current_time() + 2.0;
    let a = calm.predict_state(horizon, [0.0, 0.0])?;
    let b = excited.predict_state(horizon, [0.8, 0.6])?;
    Ok((a.m, b.m))
}
# Ok::<(), Error>(())
```

*(covered by `tests/facade_parity.rs::counterfactual_branching_through_facade`)*

This is the intended planning primitive: fork the belief, apply a candidate
intervention, forecast, compare, drop the fork. The primary stream is untouched
because clones share nothing.

### Choosing an intervention

Two distinct questions, two distinct tools:

- *Which forcing `u` should I apply?* — `predict(tau, u_candidate)` /
  `predict_state` for as many candidates as you can afford.
- *What will I observe if I apply it?* — `predictive_distribution(tau, u, h, r)`,
  which returns the full predictive law `N(hᵀm⁻, hᵀP⁻h + r)` at that future time.
  Use its `log_density(y)` to score candidate observations, or
  `symmetric_interval(k)` to get an expected-range for a monitor.

---

## 5. Surprise, anomaly and likelihood

Every observation produces an innovation with a known distribution under the
model:

```rust
let step = engine.process_detailed(record)?;
if let Some(innov) = step.innovation {
    // innov.z  ~ N(0, 1) under the model
    // innov.nis = z²  ~ χ²₁
    // innov.log_density = ℓ
    if innov.z.abs() > 3.0 { flag_anomaly(innov); }
}

let diag = engine.innovation_diagnostics();
assert_eq!(diag.count(), engine.observation_count());
```

What the streaming statistics mean (paper §4.3, Thm 7):

| Reading | Healthy value | Interpretation when it drifts |
|---|---|---|
| `mean_z()` | ≈ 0 | persistent sign → systematic bias in `μ`, `m₀` or `h` |
| `variance_z()` | ≈ 1 | > 1 → noise underestimated; < 1 → overestimated |
| `skewness_z()` | ≈ 0 | asymmetry → non-Gaussian or nonlinear measurement |
| `excess_kurtosis_z()` | ≈ 0 | heavy tails → outliers or model misspecification |
| `lag1_autocorrelation()` | ≈ 0 | ≠ 0 → dynamics `A` or forcing schedule wrong |
| `mean_nis()` | ≈ 1 | the single best scalar health check |
| `log_likelihood()` | monotone in data | the objective calibration maximizes |

These are exact `O(1)`-memory summaries — no window, no buffer, no history. A
monitor can query them every tick forever.

**Statistical test.** `nis_sum()` is `χ²` with `count()` degrees of freedom under
correct specification. Use it for a formal goodness-of-fit gate.

---

## 6. Missing and irregular observations

Real sensors skip. There are three correct patterns; choose deliberately:

```rust
use emotion_engine::prelude::*;

// (a) The slot was scheduled but the sensor returned nothing: predict only,
//     no measurement, no likelihood increment (paper §2.2, §4.1).
engine.process_optional_observation(tau, None, h, r)?;

// (b) The slot was scheduled and returned a value.
let innov = engine.process_optional_observation(tau, Some(y), h, r)?;

// (c) You know the data are missing-not-at-random and want to ignore the whole
//     interval: simply submit the next record with the later timestamp. The
//     engine propagates over the whole gap in one exact transition.
engine.process(Record::observe(tau_late, y, h, r))?;
# Ok::<(), Error>(())
```

Never skip a timestamp by "carrying forward" a belief you computed yourself: the
engine's exact transition over the gap is the correct operation and costs the same.

`process_optional_observation` still validates `h` and `r` even when `y` is
absent, so a malformed sensor configuration is caught rather than silently
ignored.

---

## 7. Multi-channel and offset sensors

The core measurement contract is scalar (`hᵀX`). Two adapters cover the common
richer cases without touching the core.

### Known scalar offset

```rust
use emotion_engine::prelude::*;

let y = remove_offset(raw_y, sensor_bias)?;          // y = raw_y − bias
let record = observe_with_offset(tau, raw_y, sensor_bias, h, r)?;  // same, as a Record
# let _ = (y, record);
# Ok::<(), Error>(())
```

### Correlated 2-channel sensor

A sensor that reports `Y = offset + H X_τ + ε`, `ε ~ N(0, R)`, is whittened into
two conditionally independent unit-variance records:

```rust
use emotion_engine::prelude::*;

let pair = WhitenedPair::whiten_with_offset(
    tau,
    y,            // [f64; 2] raw reading
    offset,       // [f64; 2]
    h_mat,        // 2×2 measurement matrix H
    r_cov,        // 2×2 SPD noise covariance R
    &Tolerance::default(),
)?;
engine.process_batch_atomic(&pair.records)?;   // atomic: both or neither

// Exact 2-D joint predictive log-density contribution:
let joint_ll = pair.records.iter().map(|_| 0.0).sum::<f64>() + pair.log_jacobian;
# Ok::<(), Error>(())
```

`log_jacobian = −½ log det R` restores the change-of-variables factor, so
`ℓ₀ + ℓ₁ + log_jacobian` is the exact multivariate predictive log-density. If you
use the whitened records for calibration, include it.

*(covered by `tests/sqrt_and_adapters.rs` against a direct multivariate Kalman
filter)*

---

## 8. Calibration — the offline loop

The streaming engine **never** learns. Parameters are fixed at construction.
Calibration is a separate, batch, offline operation that produces new
`ModelParams`, after which you construct a new engine.

```rust
use emotion_engine::prelude::*;
use emotion_engine::facade::{
    calibrate, calibration_log_likelihood, FactorParams, OptimizerConfig,
};

fn calibrate_now(init: &ModelParams, dataset: &[Record]) -> Result<ModelParams> {
    let config = OptimizerConfig {
        max_iterations: 6_000,
        max_evaluations: 150_000,
        simplex_rel_tol: 1e-7,
        regularization: 0.0,
        restarts: 4,
        seed: 0x5eed,
        bounds: Some(FactorParams::default_bounds()),
    };

    let result = calibrate(init, dataset, &config)?;
    println!("{}", result.summary());                       // ⟨ll, objective, evals, iters⟩
    println!("truth-on-data ℓ = {}", calibration_log_likelihood(init, dataset)?);

    if let Some(se) = result.standard_errors(dataset) {
        // 19 asymptotic standard errors: publish them with the parameters.
        println!("SEs: {se:?}");
    } else {
        // Ill-conditioned observed information: report "unavailable", do not invent.
    }
    Ok(result.fitted_model)
}
# Ok::<(), Error>(())
```

**Discipline (§5.1, §5.3).**

- Calibration is a *definition of an objective*, not a guarantee of a unique or
  unbiased maximum. Always report `OptimizeResult` diagnostics and, when
  available, standard errors. Never present a point estimate without them.
- Parameters are identifiable only up to an invertible coordinate transform `T`
  (Proposition 8). Recovered factors are **coordinates**, not physical
  quantities. See [§9](#9-identifiability-what-you-may-and-may-not-claim).
- Bounded domain by default (`FactorParams::default_bounds`), optional ridge
  regularization. Both are declared, both are reported.
- Cost: one `Θ(n)` streaming pass per objective evaluation. Budget accordingly;
  `max_evaluations` is a hard cap.

### Validating a calibration before trusting it

Two independent checks, both cheap:

```rust
use emotion_engine::facade::{is_observable, predictive_log_density_per_observation};

// (1) Deterministic: is the schedule informative at all?
assert!(is_observable(&model.a, &[1.0, 0.4], &model.tolerance));

// (2) Predictive: held-out log-density per observation, fit vs prior model.
let (ll_fit, n) = predictive_log_density_per_observation(&fitted, &heldout)?;
println!("held-out ℓ/obs = {:.4} over {n} observations", ll_fit / n as f64);
# Ok::<(), Error>(())
```

`parameter_recovery_study` runs the complete protocol (fit → held-out →
innovation moments → spectrum error → misspecification stress) in one call.

---

## 9. Identifiability: what you may and may not claim

Under `X' = T X` with invertible `T`, the observation distribution is unchanged
(Proposition 8). Therefore:

**Invariant — safe to report and compare:**

- eigenvalues of `A` (`eigenvalue_relative_error` compares them optimally matched),
- predictive log-density per observation,
- standardized innovation moments and lag-1 autocorrelation,
- any function of the predictive distribution.

**Congruence-aligned — inspection only:**

- `‖ΔA‖`, `‖ΔD‖`, `‖Δμ‖`, `‖Δm₀‖` after the best-fit orthogonal alignment
  (`congruence_aligned_errors`, `congruence_alignment`). The alignment `T` is not
  unique (eigenvector signs), so these numbers are not a metric space.

**Not identifiable at all:** the individual entries of `A`, `μ`, `D` without a
stated coordinate convention. Fixing a convention is a reporting choice, never
empirical validation.

**Observability.** `is_observable(a, h, tol)` (rank `[[hᵀ],[hᵀA]] = 2`) and
`is_observable_schedule(a, &hs, tol)` are deterministic preconditions. Check them
before calibrating: no optimizer can recover what the schedule cannot see.

---

## 10. Monitoring a live system

A production integration should expose five things per tick. All are `O(1)`:

```rust
let health = (
    engine.current_time(),
    engine.gaussian_state().mmse_trace(),          // total uncertainty
    engine.innovation_diagnostics().mean_nis(),    // ≈ 1 when well specified
    engine.innovation_diagnostics().max_abs_z(),   // worst recent surprise
    engine.numerical_diagnostics().psd_floor_corrections, // numerical repairs
);
# let _ = health;
```

Alarm policy suggested by the mathematics:

| Signal | Threshold | Meaning |
|---|---|---|
| `mean_nis()` | outside `1 ± 3√(2/n)` | likelihood calibration is off |
| `max_abs_z()` | `> 4–5` | an individual measurement is very unlikely; check sensor |
| `variance_z()` | outside `1 ± 3√(2/n)` | noise level or dynamics mismatched |
| `lag1_autocorrelation()` | `> 0.2` at large `n` | model dynamics wrong |
| `psd_floor_corrections` increasing | any growth | numerical stress; switch to `SquareRootEngine` |
| `checked_covariances` | should equal records + 1 | sanity check on the stream |

`NumericalDiagnostics` is pure accounting: nothing is repaired silently. Growth in
`psd_floor_corrections` means sub-tolerance negative eigenvalues were floored on a
singular boundary — legal, but a signal that the square-root form would be more
comfortable.

---

## 11. Error policy

```text
Err(e)  ⇒  the record was NOT applied; the belief is exactly as before.
```

Recommended policy per class (full detail in [ERRORS.md](ERRORS.md)):

| Error | Typical cause | Host action |
|---|---|---|
| `InvalidVariance` | `r ≤ 0` from a sensor config | reject the record; fix config; do not retry |
| `InvalidRecord` / `InvalidParameters` | malformed payload / model | reject; log with context; do not retry |
| `TimestampRegression` | out-of-order stream | drop or re-buffer *upstream*; never reorder internally |
| `NonFinite` | `NaN`/∞ in input or produced value | reject; investigate source |
| `CovarianceNotPsd` | materially indefinite covariance | reject; this is a real numerical/model failure |
| `NumericalOverflow` | overflow in a computed quantity | reject; consider rescaling units |

Retrying an identical rejected record will fail identically: every check is
deterministic. A retry only makes sense after the input changes.

---

## 12. Performance and resource envelope

- Constructing an engine: `O(1)` — one spectral decomposition and one square root.
- Per record: constant work, no heap allocation, `O(1)` memory.
- `n` records: `Θ(n)` time total. There is no growing buffer anywhere.
- Predictions: constant work per forecast interval; a schedule of `k` segments is
  `O(k)`.
- Calibration: `Θ(n)` per objective evaluation, times the optimizer budget.
- Benchmarks: `cargo bench` (`benches/stream.rs`) reports records/second for both
  forms, their agreement, and the calibration objective throughput.

A single engine can therefore be embedded per agent without a resource budget
concern; thousands are realistic in one process, and each is a plain value.

---

## 13. Threading and ownership

- `Engine` and `SquareRootEngine` are `Send + Sync` (they contain only `f64`
  arrays and plain enums) and can be moved between threads freely.
- They are **not** internally synchronised. Give each stream an owner; share
  snapshots (`EngineState`, `GaussianState`, `Reading`, `Innovation` — all `Copy`)
  across threads instead.
- `Clone` is the concurrency primitive for counterfactuals; it does not alias.
- No global state, no statics, no interior mutability: two engines never interact.

---

## 14. Determinism

Given the same parameters and the same record sequence, the engine produces
bit-identical states on the same platform. There is no randomness in filtering,
prediction or diagnostics. Randomness exists only in:

- `SdeSimulator` / `simulate_observation_stream` (seeded, reproducible),
- the optimizer's restart perturbations (seeded via `OptimizerConfig::seed`).

This makes golden-file testing and replay debugging straightforward: persist the
record stream, replay it, compare `EngineState` and `InnovationDiagnostics`.

---

## 15. Integration checklist

- [ ] `ModelParams` validated once at startup (`validate()`), not per tick.
- [ ] One engine per stream; `Clone` for branches; snapshots for cross-thread sharing.
- [ ] Records produced in non-decreasing time order; `TimestampFrame` for multi-sensor ticks.
- [ ] Missing slots sent as `process_optional_observation(tau, None, h, r)`.
- [ ] Offsets removed (`remove_offset`) and correlated channels whitened (`WhitenedPair`) *before* the core.
- [ ] `Result` handled per [ERRORS.md](ERRORS.md); no retry of deterministic failures.
- [ ] `innovation_diagnostics()` and `numerical_diagnostics()` exported to monitoring.
- [ ] Calibration treated as offline batch, with optimizer diagnostics and SEs reported.
- [ ] Claims restricted to invariants (spectrum, predictive density, innovation moments).
- [ ] Formulation chosen deliberately; `SquareRootEngine` under ill-conditioning.
