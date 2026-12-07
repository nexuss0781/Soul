# Architecture — end to end

This document describes the shipped system as it is: the mathematical object, how
it decomposes into modules, how a record flows through the engine, what is
guaranteed, and which decisions a host system must make. It is a map of the code
as it exists on `main` plus the facade (`src/facade.rs`) and prelude added in
this release.

---

## 1. The mathematical object

Paper §2.1. The latent affective state is a two-dimensional diffusion

```text
dX_t = ( −A (X_t − μ) + u_t ) dt + L dW_t
```

with

| Symbol | Meaning | Constraint |
|---|---|---|
| `A` | drift (relaxation) matrix | symmetric, positive definite (`A = Aᵀ ≻ 0`) |
| `μ` | drift center | finite vector |
| `L` | diffusion factor | finite matrix, `D = L Lᵀ ⪰ 0` (PSD, may be singular) |
| `u_t` | exogenous forcing rate | piecewise constant, set by records |
| `m₀, P₀` | prior mean and covariance | `P₀ ⪰ 0` (may be singular) |
| `t₀` | initial time | finite |

Observations are scalar and linear-Gaussian (paper §2.2):

```text
Y = hᵀ X_τ + ε,     ε ~ N(0, r),  r > 0
```

The engine's job is the *conditional law* of `X_t` given the processed record
history, and the *predictive law* of the next measurement. Because everything is
linear and Gaussian, both are exactly representable by finite statistics:

- conditional state: `N(m, P)`,
- predictive measurement: `N(hᵀm, hᵀPh + r)`,
- predictive log-density `ℓ = −½[log 2π + log s + ν²/s]` with `ν = y − hᵀm⁻`,
  `s = hᵀP⁻h + r`.

No step of the implementation discretizes time. The transition kernel over an
interval `Δ` is evaluated in closed form from the spectral decomposition of `A`.

---

## 2. Component map

```text
                     ┌──────────────────────────── parameters ───────────────────────────┐
                     │  ModelParams { A, μ, L, m₀, P₀, u₀, t₀, Tolerance }               │
                     └───────────────────────────────┬───────────────────────────────────┘
                                                     │ validate → Spectral::new(A)
   ┌─────────────── Component I ───────────────┐     │      ┌──────── Component II ────────┐
   │ spectral.rs   Spectral { U, λ }           │◀────┴─────▶│ state.rs   GaussianState     │
   │ transition.rs Transition { F_Δ, G_Δ, Q_Δ }│             │            PredictiveDistr.  │
   │ equilibrium.rs x*, e^{−λmin Δ}, C         │             │ estimation.rs predict/update │
   └───────────────────────────────────────────┘             │ engine.rs  Engine (Joseph)   │
                                                             │ sqrt_filter.rs SquareRoot    │
                                                             │ diagnostics.rs accumulators  │
                                                             └──────────────┬───────────────┘
                                                                            │  records
   ┌─────────────── Component III ──────────────┐                          │
   │ encoding.rs   FactorParams (19-d)          │                          │
   │ likelihood.rs ℓ(θ) over a dataset          │◀──── scores ─────────────┘
   │ optimizer.rs  multi-start Nelder–Mead      │
   │ identifiability.rs T, observability, Prop.8│
   │ empirical.rs  simulator + recovery study   │
   └────────────────────────────────────────────┘
```

### Module inventory (implementation)

| Module | Responsibility | Public surface |
|---|---|---|
| `params` | `ModelParams`, admissibility validation (§2.1, §6.1) | `ModelParams::{new, with_tolerance, diffusion, validate}` |
| `tolerance` | scale-aware symmetry/PD/PSD policy (§6.3) | `Tolerance::{new, is_symmetric, is_positive_semidefinite, is_positive_definite}` |
| `records` | record language (§2.2) | `Record`, `RecordKind`, `Reading`, `validate_payload` |
| `error` | failure taxonomy (§6.1, §6.3) | `Error` (7 variants), `Result<T>` |
| `linalg` | fixed-size `f64` substrate | `Vec2`, `Mat2`, 25 operators/decompositions |
| `spectral` | analytic 2×2 eigendecomposition | `Spectral`, `phi`, `reconstruct` |
| `transition` | exact kernel `(F_Δ, G_Δ, Q_Δ)` | `Transition::{from_spectral, compose, apply_mean, apply_cov}` |
| `equilibrium` | equilibrium, contraction, stationary law | `equilibrium_point`, `contraction_factor`, `stationary_covariance`, `stationary_residual`, `lyapunov_residual` |
| `state` | conditional and predictive Gaussian laws | `GaussianState` (17 methods), `PredictiveDistribution` (8 methods) |
| `estimation` | Component II free functions | `predict_step`, `predict_mean_equilibrium`, `predict_piecewise`, `Innovation`, `assimilate`, `assimilate_standard`, `covariance_reduction`, `observe_update`, `predictive_measurement`, `predictive_distribution`, `ForcingSegment`, `Prediction`, `PosteriorUpdate` |
| `engine` | transactional streaming estimator (Joseph form) | `Engine` (25 methods), `EngineState`, `StepOutcome`, `ScalarObservation`, `TimestampFrame` |
| `sqrt_filter` | square-root estimator `P = S Sᵀ` (Givens-QR) | `SquareRootEngine` (26 methods), `SqrtStepOutcome`, `sqrt_predict_step`, `sqrt_assimilate` |
| `diagnostics` | constant-memory statistics + covariance health | `InnovationDiagnostics`, `NumericalDiagnostics`, `sanitize_covariance` |
| `adapter` | offsets and correlated 2-channel sensors (§2.2) | `remove_offset`, `observe_with_offset`, `WhitenedPair` |
| `calibration` | Component III entry point | `calibrate`, `CalibrationResult` |
| `calibration::encoding` | constraint-preserving parameterization (§5.1 Eq. 17) | `FactorParams`, `model_from_factor_vec`, `FACTOR_VECTOR_LEN = 19` |
| `calibration::likelihood` | streaming objective (§5.1 Eq. 18) | `calibration_log_likelihood`, `negative_log_likelihood_or_penalty`, `observation_count` |
| `calibration::optimizer` | documented, dependency-free optimizer | `minimize`, `OptimizerConfig`, `OptimizeResult` |
| `calibration::identifiability` | coordinate ambiguity + observability (§5.2) | `CoordinateTransform`, `observability_matrix`, `is_observable`, `is_observable_schedule`, `likelihood_invariance_error` |
| `calibration::empirical` | exact simulation + validation protocol (§5.3) | `SdeSimulator`, `ObservationDesign`, `ObservationStream`, `simulate_observation_stream`, `predictive_log_density_per_observation`, `parameter_recovery_study`, `StudyConfig`, `StudyReport`, `eigenvalue_relative_error`, `congruence_alignment`, `congruence_aligned_errors` |
| `facade` | **new**: the unified, grouped API space | component namespaces, `traits`, `VERSION` |
| `prelude` | **new**: the ergonomic single import | curated subset of `facade` |

---

## 3. The record flow (paper §6.2)

`Engine::process_detailed` is the canonical path; every convenience method
(`process`, `process_frame`, `process_batch_atomic`, `process_optional_observation`,
`process_simultaneous_observations`) is a thin wrapper with transactional
semantics.

```text
record (τ, kind, payload)
   │
   ├─ 1. validate payload (finite y, h, τ; r > 0)          → Error::InvalidRecord / InvalidVariance
   ├─ 2. check τ ≥ t                                       → Error::TimestampRegression
   ├─ 3. Δ = τ − t;  (F_Δ, G_Δ, Q_Δ) = Transition::from_spectral
   ├─ 4. m⁻ = F m + G (Aμ + u);   P⁻ = F P Fᵀ + Q           (Thm 5, Eq. 12)
   ├─ 5. if observe:  Innovation::new (ν, s, k, z, ℓ)       (Eq. 13, 16)
   │                  m⁺, P⁺ = assimilate  (Joseph form)    (Thm 6, Eq. 13–15)
   ├─ 6. if set_input: u ← u_new (applies after τ)
   ├─ 7. covariance gate + finite checks                    → Error::CovarianceNotPsd / NonFinite / NumericalOverflow
   ├─ 8. commit state, accumulators, log-likelihood         (atomic; nothing above has been committed)
   └─ 9. if read: emit Reading { τ, m, P }
```

Steps 3–7 run against a staged copy; a failure at any point discards it. This is
why `Clone` is part of the design rather than an incidental derive: the engine
is a value, and a transaction is a copy that is either committed or dropped.

**Intra-timestamp ordering** (paper §2.1 Definition 1) is fixed and enforced by
`TimestampFrame`: propagate → assimilate all observations → install new forcing →
emit reading. A host that needs a different order must submit separate records.

---

## 4. Two formulations of the same mathematics

| | `Engine` | `SquareRootEngine` |
|---|---|---|
| Covariance representation | `P` explicitly | `P = S Sᵀ`, `S` lower triangular |
| Time update | `F P Fᵀ + Q` | Givens-QR on a 4×2 pre-array |
| Measurement update | Joseph form `(I−khᵀ)P(I−khᵀ)ᵀ + krkᵀ` | Givens-QR on a 3×3 pre-array (Potter/array form) |
| PSD by construction | no (checked and recorded) | yes (no subtraction downdates) |
| Conditioning | `κ(P)` | `κ(S) = √κ(P)` |
| Extra accessors | `numerical_diagnostics` | `sqrt_covariance`, `covariance` |
| Same results | Yes — agreement bounded by floating-point rounding, covered by `tests/sqrt_and_adapters.rs` and `tests/facade_parity.rs` | |

Both implement `facade::StreamingEngine` and `facade::NumericalHealth`, so a host
can select the formulation at runtime (`Box<dyn MonitorableEngine>`) or at
compile time (generic bound) without changing call sites.

**Which to choose.** Use `Engine` unless the observation noise is many orders of
magnitude smaller than the state covariance, or `P₀`/`D` are exactly singular and
long streams are expected. Then the square-root form's doubled effective
precision and unconditional PSD invariance are worth its slightly higher cost per
record (measured in `benches/stream.rs`).

---

## 5. Guarantees

| Guarantee | Where it comes from | How it is checked |
|---|---|---|
| Unique, nonexplosive solution | `A ≻ 0` validated at construction (§3.1 Thm 1) | `ModelParams::validate`, `tests/worked_instance.rs` |
| Exact transitions, no time stepping | closed-form `F, G, Q` from `Spectral` (§3.2 Eq. 8) | `tests/transition_checks.rs` vs independent oracles, `verification/verify.py` |
| Semigroup composition | `Transition::compose` (Thm 3 Eq. 9) | `tests/transition_checks.rs` |
| Exact Bayesian filtering | Gaussian conjugacy (Thm 5–6) | `tests/filter_oracle.rs` vs a full joint-Gaussian oracle |
| Joseph ≡ standard ≡ square-root | algebraic identity | `tests/component_ii_estimation.rs`, `tests/sqrt_and_adapters.rs` |
| All-or-nothing records, frames, batches | staged copy + commit (§6.1) | `tests/engine_semantics.rs`, `tests/facade_parity.rs` |
| `Θ(n)` time, `O(1)` memory, zero alloc/record | fixed-size stack arrays (§7 Thm 10) | `benches/stream.rs` |
| No silent repair of indefinite covariances | `sanitize_covariance` / `check_engine_covariance` (§6.3) | `src/diagnostics.rs` tests |
| Identifiability is disclosed, not assumed | Prop. 8 + observability rank test (§5.2) | `tests/component_iii_calibration.rs` |
| The validation protocol actually separates fits | §5.3 protocol | `parameter_recovery_study`, `tests/component_iii_calibration.rs` |

---

## 6. Complexity

Per record: a constant number of `f64` operations on `[f64; 2]` /
`[[f64; 2]; 2]` stack arrays. No heap allocation, no history retained, no loops
over past data.

- `n` records: `Θ(n)` total time, `O(1)` working memory.
- The innovation summary (`InnovationDiagnostics`) is a fixed set of
  accumulators: mean/variance/skewness/excess-kurtosis of `z`, lag-1
  autocorrelation, Σℓ, ΣNIS, max|z|.
- Calibration is the only super-linear-looking surface, and only because it is
  *batch*: each objective evaluation is one streaming pass, `Θ(n)`; the optimizer
  budget is bounded and reported (`OptimizeResult`).

---

## 7. Decisions a host system must make

1. **Formulation** — `Engine` or `SquareRootEngine`. See §4.
2. **Tolerance policy** — the default `Tolerance` (1e-12 symmetry, 1e-10
   definiteness) is calibrated for `f64` and dimensionless. Change it only if
   the host's state units make the infinity-norm scaling inappropriate; see
   [ERRORS.md](ERRORS.md).
3. **Calibration cadence** — offline. Parameters are `ModelParams`; the streaming
   engine is immutable with respect to them. Rebuilding an engine after an
   offline calibration is the intended pattern (and is `O(1)` to construct).
4. **Record ordering** — the host is responsible for producing non-decreasing
   timestamps and, within a timestamp, observations before the forcing change.
   `TimestampFrame` encodes the canonical order.
5. **Failure policy** — every rejection is a value, not a panic. A host should
   treat `Err` as "this record was not accepted; state is unchanged" and decide
   whether to drop, retry or quarantine (see [ERRORS.md](ERRORS.md)).

---

## 8. Where the mathematics is specified

[`paper.md`](../paper.md) is the normative specification: §2 objects and
admissible inputs, §3 Component I, §4 Component II, §5 Component III, §6
execution and finite arithmetic, §7 complexity, §8 worked instance, §9
verification record. Every module doc-comment names the section and equation it
implements, and `Documentation/API_REFERENCE.md` repeats the mapping per type.

## Quick start

```rust
use emotion_engine::prelude::*;

let params = ModelParams::new(
    [[0.8, 0.22], [0.22, 0.5]],        // A
    [0.1, 0.05],                       // μ
    [[0.5477, 0.0], [0.1461, 0.4227]], // L, D = L Lᵀ
    [0.4, -0.1],                       // m₀
    [[0.7, 0.15], [0.15, 0.45]],       // P₀
    [0.2, -0.12],                      // u₀
    0.0,                               // t₀
);

let mut engine = Engine::new(params)?;

// Assimilate one scalar observation and read its innovation.
let step = engine.process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;
let innov = step.innovation.expect("observe emits an innovation");
println!("z = {:.4}, ℓ = {:.4}", innov.z, innov.log_density);

// Ask for the current distribution (a `read` record emits a `Reading`).
let reading = engine.process(Record::read(1.0))?.expect("read emits");
println!("m = {:?}, P = {:?}", reading.m, reading.p);

// Forecast 2 units ahead under a planned forcing.
let (m_future, p_future) = engine.predict(2.0, [0.0, 0.0])?;
# let _ = (m_future, p_future);
# Ok::<(), Error>(())
```
