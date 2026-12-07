# API Reference

Complete reference for the public API of `emotion-engine` v0.2.0 as exposed
through the unified facade (`emotion_engine::facade`) and the prelude
(`emotion_engine::prelude`). Every item listed here exists in the shipped crate;
signatures are copied from the source.

Conventions used below:

- `Vec2 = [f64; 2]`, `Mat2 = [[f64; 2]; 2]`.
- `Result<T> = std::result::Result<T, Error>`; all fallible calls validate their
  inputs (see [ERRORS.md](ERRORS.md)).
- "§x" refers to the normative specification in [`paper.md`](../paper.md).
- Types are `Debug + Clone`; `Copy` where marked; `PartialEq` where marked.

---

## Cheat sheet

```rust
use emotion_engine::prelude::*;

// construct
let params = ModelParams::new(a, mu, l, m0, p0, u0, t0);   // L, D = L Lᵀ
let mut engine = Engine::new(params)?;                     // or SquareRootEngine::new(params)?

// stream
engine.process(Record::observe(tau, y, h, r))?;            // assimilate
engine.process(Record::set_input(tau, u))?;                // change forcing
let reading = engine.process(Record::read(tau))?;           // emit N(m, P)

// inspect / predict
let step   = engine.process_detailed(Record::observe(tau, y, h, r))?;  // m⁻, P⁻, m, P, innovation
let (m, p) = engine.predict(tau_future, u_next)?;
let gauss  = engine.predict_state(tau_future, u_next)?;
let pred   = engine.predictive_at_current(h, r)?;          // N(ŷ, s)
let diag   = engine.innovation_diagnostics();              // constant-memory stats

// calibrate (offline, batch)
let fitted = calibrate(&init_model, &records, &OptimizerConfig::default())?;
```

---

## 1. Model parameters — `facade::parameters`

### `ModelParams` (Clone, Copy, PartialEq)

```rust
pub struct ModelParams {
    pub a: Mat2,          // drift A = Aᵀ ≻ 0
    pub mu: Vec2,         // drift center μ
    pub l: Mat2,          // diffusion factor L, D = L Lᵀ ⪰ 0
    pub m0: Vec2,         // prior mean m₀
    pub p0: Mat2,         // prior covariance P₀ ⪰ 0
    pub u0: Vec2,         // initial forcing rate u₀
    pub t0: f64,          // initial time t₀
    pub tolerance: Tolerance,
}
```

| Method | Signature | Notes |
|---|---|---|
| `new` | `(a: Mat2, mu: Vec2, l: Mat2, m0: Vec2, p0: Mat2, u0: Vec2, t0: f64) -> Self` | Default tolerance policy. Does **not** validate; engines do. |
| `with_tolerance` | `(…, tolerance: Tolerance) -> Self` | Same, explicit policy. |
| `diffusion` | `() -> Mat2` | `D = L Lᵀ`. |
| `validate` | `() -> Result<()>` | Enforces §2.1/§6.1: all entries finite, `A` symmetric and positive definite, `L` finite, `P₀` symmetric PSD, `t₀` finite. |

`L` is a **factor**, not the covariance: any `L` with `D = L Lᵀ` is equivalent.
Use `facade::psd_sqrt_lower(&d)` to obtain a lower-triangular one (a Cholesky
factor when `D` is positive definite).

### `Tolerance` (Clone, Copy, PartialEq)

```rust
pub struct Tolerance {
    pub symmetry: f64,             // |m_ij − m_ji| ≤ symmetry · scale
    pub positive_definite: f64,    // λmin ≥ positive_definite · scale (and > 0)
    pub positive_semidefinite: f64,// λmin ≥ −positive_semidefinite · scale
}
```

| Item | Signature | Notes |
|---|---|---|
| `Default` | `symmetry = 1e-12`, `positive_definite = 1e-10`, `positive_semidefinite = 1e-10` | Scale-aware: every check multiplies by the matrix infinity norm. |
| `new` | `(symmetry: f64, positive_definite: f64, positive_semidefinite: f64) -> Self` | **Panics** on negative or non-finite values (programming error, not a data condition). |
| `is_symmetric` | `(&self, m: &Mat2) -> bool` | Rejects non-finite entries unconditionally. |
| `is_positive_semidefinite` | `(&self, m: &Mat2) -> bool` | Implies symmetry. |
| `is_positive_definite` | `(&self, m: &Mat2) -> bool` | Implies symmetry, requires non-zero scale. |

---

## 2. Records — `facade::records`

### `Record` (Clone, Copy, PartialEq)

```rust
pub struct Record { pub tau: f64, pub kind: RecordKind }
```

| Constructor | Signature | Semantics |
|---|---|---|
| `set_input` | `(tau: f64, u: Vec2) -> Self` | Installs forcing `u` for the half-open interval after `tau`. |
| `observe` | `(tau: f64, y: f64, h: Vec2, r: f64) -> Self` | Assimilates scalar `y` with known `h` and `r > 0`. |
| `read` | `(tau: f64) -> Self` | Propagates to `tau` and emits a `Reading`; no likelihood increment. |
| `validate_payload` | `(&self) -> Result<()>` | State-independent payload check (finite values, `r > 0`). |

### `RecordKind` (Clone, Copy, PartialEq)

```rust
pub enum RecordKind {
    SetInput(Vec2),
    Observe { y: f64, h: Vec2, r: f64 },
    Read,
}
```

### `Reading` (Clone, Copy, PartialEq)

```rust
pub struct Reading { pub tau: f64, pub m: Vec2, pub p: Mat2 }
```

### `ScalarObservation` (Clone, Copy, PartialEq)

```rust
pub struct ScalarObservation { pub y: f64, pub h: Vec2, pub r: f64 }
impl ScalarObservation { pub const fn new(y: f64, h: Vec2, r: f64) -> Self }
```

### `TimestampFrame<'a>` (Clone, Copy, PartialEq)

```rust
pub struct TimestampFrame<'a> {
    pub tau: f64,
    pub observations: &'a [ScalarObservation],
    pub next_input: Option<Vec2>,
    pub emit_read: bool,
}
impl<'a> TimestampFrame<'a> {
    pub const fn new(tau: f64, observations: &'a [ScalarObservation],
                     next_input: Option<Vec2>, emit_read: bool) -> Self;
}
```

Enforces the canonical order of §2.1 Definition 1: propagate → assimilate all
observations → install `next_input` → emit reading.

---

## 3. Component I — `facade::component_i`

### `Spectral` (Clone, Copy, PartialEq)

```rust
pub struct Spectral { pub u: Mat2 /* eigenvectors, columns */, pub lam: [f64; 2] /* λ₀ ≥ λ₁ */ }
```

| Method | Signature | Notes |
|---|---|---|
| `new` | `(a: &Mat2, tolerance: &Tolerance) -> Result<Self>` | Validates symmetry and positive definiteness. |
| `decay_factors` | `(&self, delta: f64) -> [f64; 2]` | `e^{−λᵢΔ}`. |
| `phi_factors` | `(&self, delta: f64) -> [f64; 2]` | `φ_{λᵢ}(Δ)`. |
| `phi` | `(c: f64, delta: f64) -> f64` | `φ_c(Δ) = (1 − e^{−cΔ})/c` evaluated as `−expm1(−cΔ)/c`; exact at `c = 0` (`= Δ`). |

### `Transition` (Clone, Copy, PartialEq)

```rust
pub struct Transition { pub f: Mat2 /* F_Δ */, pub g: Mat2 /* G_Δ */, pub q: Mat2 /* Q_Δ */ }
```

| Method | Signature | Notes |
|---|---|---|
| `from_spectral` | `(spec: &Spectral, d: &Mat2, delta: f64) -> Self` | Exact §3.2 Eq. 8 kernel; `Δ = 0` gives `(I, 0, 0)`. |
| `compose` | `(later: &Transition, earlier: &Transition) -> Transition` | Semigroup composition (Thm 3, Eq. 9). |
| `apply_mean` | `(&self, m: &Vec2, b: &Vec2) -> Vec2` | `F m + G b`. |
| `apply_cov` | `(&self, p: &Mat2) -> Mat2` | `F P Fᵀ + Q`. |

### Free functions

| Function | Signature | Notes |
|---|---|---|
| `equilibrium_point` | `(a: &Mat2, mu: &Vec2, u: &Vec2) -> Vec2` | `x* = μ + A⁻¹u` (Eq. 10). Panics only on a singular `A` (programming error). |
| `contraction_factor` | `(spec: &Spectral, delta: f64) -> f64` | `e^{−λmin(A)Δ}`. |
| `stationary_covariance` | `(spec: &Spectral, d: &Mat2) -> Mat2` | Solution `C` of `AC + CAᵀ = D` (Eq. 11). |
| `stationary_residual` | `(spec: &Spectral, d: &Mat2, delta: f64) -> Mat2` | `C − (F_Δ C F_Δᵀ + Q_Δ)`; a numerical diagnostic, zero in exact arithmetic. |
| `lyapunov_residual` | `(a: &Mat2, c: &Mat2, d: &Mat2) -> Mat2` | `AC + CAᵀ − D`. |
| `reconstruct` | `(spec: &Spectral) -> Mat2` | `U diag(λ) Uᵀ`. |

---

## 4. Component II — `facade::component_ii` and `facade::traits`

### `GaussianState` (Clone, Copy, PartialEq)

```rust
pub struct GaussianState { pub m: Vec2, pub p: Mat2 }
```

| Method | Signature | Meaning |
|---|---|---|
| `new` | `(m: Vec2, p: Mat2, tolerance: &Tolerance) -> Result<Self>` | Validates symmetry/PSD. |
| `variances` | `() -> [f64; 2]` | `[P₀₀, P₁₁]`, clamped at 0. |
| `std_devs` | `() -> [f64; 2]` | Marginal standard deviations. |
| `cross_covariance` | `() -> f64` | `P₀₁`. |
| `correlation` | `() -> Option<f64>` | `P₀₁/√(P₀₀P₁₁)`; `None` when degenerate. |
| `mmse_trace` | `() -> f64` | `tr P = E‖X − m‖²` (Thm 6). |
| `expected_squared_error` | `(&self, a: &Vec2) -> f64` | `tr P + ‖m − a‖²`. |
| `det` | `() -> f64` | `det P`. |
| `eigenvalues` | `() -> [f64; 2]` | `λ₀ ≥ λ₁`. |
| `principal_axes` | `() -> ([f64; 2], Mat2)` | Eigenvalues and eigenvector matrix. |
| `sqrt_factor` | `() -> Mat2` | Lower-triangular `S` with `S Sᵀ = P`. |
| `loewner_dominates` | `(&self, other: &GaussianState, tolerance: &Tolerance) -> bool` | `P ⪰ P_other` within tolerance. |
| `mahalanobis_sq` | `(&self, x: &Vec2) -> Option<f64>` | `(x−m)ᵀP⁻¹(x−m)`; `None` if singular. |
| `log_prob` | `(&self, x: &Vec2) -> Option<f64>` | Log density; `None` if singular. |
| `differential_entropy` | `() -> Option<f64>` | `½ log det(2πe P)`; `None` if singular. |
| `project` | `(&self, h: &Vec2) -> Result<(f64, f64)>` | `(hᵀm, hᵀPh)`. |
| `predictive_observation` | `(&self, h: &Vec2, r: f64) -> Result<PredictiveDistribution>` | `N(hᵀm, hᵀPh + r)`. |

### `PredictiveDistribution` (Clone, Copy, PartialEq)

```rust
pub struct PredictiveDistribution { pub mean: f64, pub variance: f64 /* s > 0 */ }
```

| Method | Signature | Meaning |
|---|---|---|
| `new` | `(mean: f64, variance: f64) -> Result<Self>` | Requires finite, `variance > 0`. |
| `from_state` | `(m: &Vec2, p: &Mat2, h: &Vec2, r: f64) -> Result<Self>` | `N(hᵀm, hᵀPh + r)` (Eq. 13). |
| `std_dev` | `() -> f64` | `√s`. |
| `innovation` | `(&self, y: f64) -> Result<f64>` | `ν = y − mean`. |
| `standardized_innovation` | `(&self, y: f64) -> Result<f64>` | `z = ν/√s`, conditionally `N(0,1)`. |
| `nis` | `(&self, y: f64) -> Result<f64>` | `z²`, `χ²₁` under the model. |
| `log_density` | `(&self, y: f64) -> Result<f64>` | `−½[log 2π + log s + ν²/s]` (Eq. 16). |
| `density` | `(&self, y: f64) -> Result<f64>` | `(2πs)^{−½} e^{−ν²/2s}`. |
| `symmetric_interval` | `(&self, k_sigma: f64) -> Result<(f64, f64)>` | Prediction interval `mean ± k√s`. |

### `Innovation` (Clone, Copy, PartialEq)

```rust
pub struct Innovation {
    pub predicted_mean: f64, // ŷ = hᵀ m⁻
    pub nu: f64,             // ν = y − hᵀ m⁻
    pub s: f64,              // s = hᵀ P⁻ h + r > 0
    pub k: Vec2,             // Kalman gain P⁻h/s
    pub z: f64,              // ν/√s, N(0,1) under the model
    pub nis: f64,            // z²
    pub log_density: f64,    // ℓ
}
```

| Method | Signature | Meaning |
|---|---|---|
| `new` | `(m: &Vec2, p: &Mat2, y: f64, h: &Vec2, r: f64) -> Result<Self>` | Rejects non-finite input, `r ≤ 0`, materially negative `hᵀP⁻h`, overflow. |
| `predictive_density` | `() -> f64` | `p(y | H)` in the linear scale. |
| `predictive_distribution` | `() -> PredictiveDistribution` | `N(predicted_mean, s)`. |

### Estimation free functions

| Function | Signature | Notes |
|---|---|---|
| `predict_step` | `(m, p, spec, a, mu, d, u, delta) -> Result<Prediction>` | Eq. 12; returns `(m⁻, P⁻, Δ, Transition)`. `Δ = 0` returns the input bit-for-bit. |
| `predict_mean_equilibrium` | `(m, transition, a, mu, u) -> Vec2` | `x* + F(m − x*)`. |
| `predict_piecewise` | `(m, p, spec, a, mu, d, segments, tolerance) -> Result<GaussianState>` | Composition over `&[ForcingSegment]`. |
| `observe_update` | `(m_minus, p_minus, y, h, r, tolerance) -> Result<PosteriorUpdate>` | Joseph-form posterior + innovation, all validated. |
| `assimilate` | `(m, p, innov, h, r) -> (Vec2, Mat2)` | Joseph form `(I−khᵀ)P(I−khᵀ)ᵀ + krkᵀ` (Eq. 15). |
| `assimilate_standard` | `(m, p, innov, h) -> (Vec2, Mat2)` | `P − P h hᵀ P / s` (Eq. 14). |
| `covariance_reduction` | `(p, innov, h) -> Mat2` | `P⁻hhᵀP⁻/s ⪰ 0`. |
| `predictive_measurement` | `(m, p, h, r) -> (f64, f64)` | `(hᵀm, hᵀPh + r)`; infallible. |
| `predictive_distribution` | `(m, p, h, r) -> Result<PredictiveDistribution>` | Validated form. |

### `ForcingSegment` (Clone, Copy, PartialEq)

```rust
pub struct ForcingSegment { pub duration: f64, pub u: Vec2 }
impl ForcingSegment { pub fn new(duration: f64, u: Vec2) -> Self }
```

### `Prediction` (Clone, Copy, PartialEq)

```rust
pub struct Prediction { pub m_minus: Vec2, pub p_minus: Mat2, pub delta: f64, pub transition: Transition }
impl Prediction { pub fn into_state(self, tolerance: &Tolerance) -> Result<GaussianState> }
```

### `PosteriorUpdate` (Clone, Copy, PartialEq)

```rust
pub struct PosteriorUpdate { pub m_minus: Vec2, pub p_minus: Mat2, pub m_plus: Vec2, pub p_plus: Mat2, pub innovation: Innovation }
impl PosteriorUpdate { pub fn posterior_state(&self) -> GaussianState }
```

### `EngineState` (Clone, Copy, PartialEq)

```rust
pub struct EngineState { pub t: f64, pub u: Vec2, pub m: Vec2, pub p: Mat2, pub log_likelihood: f64 }
impl EngineState { pub fn gaussian_state(&self) -> GaussianState }
```

### `StepOutcome` (Clone, Copy, PartialEq)

```rust
pub struct StepOutcome {
    pub tau: f64, pub m_minus: Vec2, pub p_minus: Mat2,
    pub m: Vec2, pub p: Mat2,
    pub innovation: Option<Innovation>, pub reading: Option<Reading>,
    pub log_likelihood: f64,
}
```

### `Engine` — Joseph-form streaming estimator (Clone)

| Method | Signature | Notes |
|---|---|---|
| `new` | `(params: ModelParams) -> Result<Self>` | Validates, precomputes spectrum, sanitizes `P₀`. |
| `process` | `(&mut self, record: Record) -> Result<Option<Reading>>` | Canonical loop; `Some` only for `read`. |
| `process_detailed` | `(&mut self, record: Record) -> Result<StepOutcome>` | Full telemetry. |
| `process_optional_observation` | `(&mut self, tau: f64, y: Option<f64>, h: Vec2, r: f64) -> Result<Option<Innovation>>` | `None` predicts without updating. |
| `process_simultaneous_observations` | `(&mut self, tau: f64, observations: &[ScalarObservation]) -> Result<()>` | Atomic multi-channel. |
| `process_frame` | `(&mut self, frame: TimestampFrame<'_>) -> Result<Option<Reading>>` | §2.1 Def. 1 order. |
| `process_batch_atomic` | `(&mut self, records: &[Record]) -> Result<Option<Reading>>` | All-or-nothing batch; returns last reading. |
| `predict` | `(&self, tau: f64, u_next: Vec2) -> Result<(Vec2, Mat2)>` | Read-only forecast. |
| `predict_holding_input` | `(&self, tau: f64) -> Result<(Vec2, Mat2)>` | Forecast under the active `u`. |
| `predict_state` | `(&self, tau: f64, u_next: Vec2) -> Result<GaussianState>` | Validated forecast. |
| `predict_schedule` | `(&self, segments: &[ForcingSegment]) -> Result<GaussianState>` | Piecewise forecasts. |
| `predictive_at_current` | `(&self, h: Vec2, r: f64) -> Result<PredictiveDistribution>` | Predicted next measurement at `t`. |
| `predictive_distribution` | `(&self, tau, u_next, h, r) -> Result<PredictiveDistribution>` | At a future timestamp. |
| `predictive_measurement` | `(&self, tau, u_next, h, r) -> Result<(f64, f64)>` | Mean/variance only. |
| `state` | `(&self) -> EngineState` | `(t, u, m, P, ℓ)`. |
| `gaussian_state` | `(&self) -> GaussianState` | `N(m, P)`. |
| `current_time` / `current_input` | `(&self) -> f64` / `(&self) -> Vec2` | Present `t`, `u`. |
| `observation_count` | `(&self) -> u64` | Assimilated records. |
| `last_innovation` | `(&self) -> Option<Innovation>` | Most recent. |
| `innovation_diagnostics` | `(&self) -> &InnovationDiagnostics` | Streaming statistics. |
| `numerical_diagnostics` | `(&self) -> &NumericalDiagnostics` | Covariance health. |
| `spectral` / `drift` / `diffusion` / `drift_center` / `tolerance` | accessors | Model substrate. |

### `SquareRootEngine` — Givens-QR square-root estimator (Clone)

Same surface as `Engine`, plus:

| Method | Signature | Notes |
|---|---|---|
| `sqrt_covariance` | `(&self) -> &Mat2` | The factor `S`, `P = S Sᵀ`. |
| `covariance` | `(&self) -> Mat2` | Reconstructed `P = S Sᵀ ⪰ 0`. |
| `process_detailed` | `(&mut self, record: Record) -> Result<SqrtStepOutcome>` | Square-root telemetry. |

Parity with `Engine` (added in this release): `tolerance`, `numerical_diagnostics`,
`predict_state`, `predictive_distribution`. Enforced by
`tests/facade_parity.rs`.

### `SqrtStepOutcome` (Clone, Copy, PartialEq)

```rust
pub struct SqrtStepOutcome {
    pub tau: f64, pub m_minus: Vec2, pub s_minus: Mat2,
    pub m: Vec2, pub s_factor: Mat2,
    pub innovation: Option<Innovation>, pub reading: Option<Reading>,
    pub log_likelihood: f64,
}
```

| Method | Signature | Notes |
|---|---|---|
| `predicted_covariance` | `() -> Mat2` | `S⁻ (S⁻)ᵀ`. |
| `posterior_covariance` | `() -> Mat2` | `S Sᵀ`. |

### Square-root free functions

| Function | Signature |
|---|---|
| `sqrt_predict_step` | `(m, s_factor, spec, a, mu, d, u, delta) -> Result<(Vec2, Mat2)>` |
| `sqrt_assimilate` | `(m_minus, s_minus, y, h, r) -> Result<(Vec2, Mat2, Innovation)>` |

### Traits — `facade::traits`

```rust
pub trait StreamingEngine {
    fn new_from_params(params: ModelParams) -> Result<Self> where Self: Sized;
    fn current_time(&self) -> f64;
    fn current_input(&self) -> Vec2;
    fn state(&self) -> EngineState;
    fn gaussian_state(&self) -> GaussianState;
    fn observation_count(&self) -> u64;
    fn last_innovation(&self) -> Option<Innovation>;
    fn process(&mut self, record: Record) -> Result<Option<Reading>>;
    fn process_batch_atomic(&mut self, records: &[Record]) -> Result<Option<Reading>>;
    fn process_frame(&mut self, frame: TimestampFrame<'_>) -> Result<Option<Reading>>;
    fn process_optional_observation(&mut self, tau: f64, y: Option<f64>, h: Vec2, r: f64)
        -> Result<Option<Innovation>>;
    fn predict(&self, tau: f64, u_next: Vec2) -> Result<(Vec2, Mat2)>;
    fn predict_holding_input(&self, tau: f64) -> Result<(Vec2, Mat2)>;
    fn predict_state(&self, tau: f64, u_next: Vec2) -> Result<GaussianState>;
    fn predict_schedule(&self, segments: &[ForcingSegment]) -> Result<GaussianState>;
    fn predictive_at_current(&self, h: Vec2, r: f64) -> Result<PredictiveDistribution>;
    fn predictive_measurement(&self, tau: f64, u_next: Vec2, h: Vec2, r: f64) -> Result<(f64, f64)>;
}

pub trait NumericalHealth {
    fn tolerance(&self) -> &Tolerance;
    fn numerical_diagnostics(&self) -> &NumericalDiagnostics;
    fn innovation_diagnostics(&self) -> &InnovationDiagnostics;
    fn drift(&self) -> &Mat2;
    fn diffusion(&self) -> &Mat2;
    fn drift_center(&self) -> &Vec2;
    fn spectral(&self) -> &Spectral;
}

pub trait MonitorableEngine: StreamingEngine + NumericalHealth {}   // blanket impl
```

All three are object safe: `Box<dyn MonitorableEngine>` is the runtime-selected
handle.

---

## 5. Sensors — `facade::sensors`

| Item | Signature | Notes |
|---|---|---|
| `remove_offset` | `(raw_y: f64, offset: f64) -> Result<f64>` | Validates finiteness. |
| `observe_with_offset` | `(tau: f64, raw_y: f64, offset: f64, h: Vec2, r: f64) -> Result<Record>` | Convenience `Record::observe(tau, raw_y − offset, h, r)`. |
| `WhitenedPair` (Clone, Copy, PartialEq) | `{ pub records: [Record; 2], pub log_jacobian: f64 }` | Two conditionally independent unit-variance records for `Y = offset + HX + ε`, `ε ~ N(0,R)`. |
| `WhitenedPair::whiten` | `(tau, y: Vec2, h_mat: Mat2, r_cov: Mat2, tolerance: &Tolerance) -> Result<Self>` | Zero offset. |
| `WhitenedPair::whiten_with_offset` | `(tau, y: Vec2, offset: Vec2, h_mat: Mat2, r_cov: Mat2, tolerance: &Tolerance) -> Result<Self>` | Requires `R` symmetric positive definite. |

`log_jacobian = −½ log det R`. Add it to `ℓ₀ + ℓ₁` for the exact 2-D joint
predictive log-density.

---

## 6. Diagnostics — `facade::diagnostics_api`

### `InnovationDiagnostics` (Clone, Copy, PartialEq)

Constant-memory (`O(1)`) summary of standardized innovations (§4.3, Thm 7).

| Method | Signature | Target value |
|---|---|---|
| `new` | `const fn new() -> Self` | empty |
| `reset` | `(&mut self)` | clear |
| `record` | `(&mut self, innov: &Innovation)` | accumulate |
| `count` | `(&self) -> u64` | — |
| `log_likelihood` | `(&self) -> f64` | Σℓ |
| `mean_log_density` | `(&self) -> Option<f64>` | Σℓ/n |
| `mean_z` | `(&self) -> Option<f64>` | `0` |
| `variance_z` | `(&self) -> Option<f64>` | `1` (unbiased) |
| `skewness_z` | `(&self) -> Option<f64>` | `0` |
| `excess_kurtosis_z` | `(&self) -> Option<f64>` | `0` |
| `lag1_autocorrelation` | `(&self) -> Option<f64>` | `0` |
| `nis_sum` | `(&self) -> f64` | `χ²ₙ` |
| `mean_nis` | `(&self) -> Option<f64>` | `1` |
| `max_abs_z` | `(&self) -> f64` | — |

`None` signals "not enough data yet" (e.g. `variance_z` needs `count ≥ 2`), never
an error.

### `NumericalDiagnostics` (Clone, Copy, PartialEq)

```rust
pub struct NumericalDiagnostics {
    pub checked_covariances: u64,
    pub symmetry_corrections: u64,
    pub psd_floor_corrections: u64,
    pub max_asymmetry_observed: f64,
    pub min_eigenvalue_observed: f64,   // +∞ before any check
}
impl NumericalDiagnostics { pub const fn new() -> Self }
```

### `sanitize_covariance`

```rust
pub fn sanitize_covariance(p: &Mat2, tolerance: &Tolerance, context: &'static str,
                           diagnostics: &mut NumericalDiagnostics) -> Result<Mat2>
```

Validates and, only within tolerance, symmetrizes and floors negative
eigenvalues to zero, recording each correction. Anything beyond tolerance is
`Error::CovarianceNotPsd` and leaves `diagnostics` untouched.

---

## 7. Linear algebra — `facade::linear_algebra`

```rust
pub type Vec2 = [f64; 2];
pub type Mat2 = [[f64; 2]; 2];

pub fn identity() -> Mat2;
pub fn zeros() -> Mat2;
pub fn transpose(m: &Mat2) -> Mat2;
pub fn symmetrize(m: &Mat2) -> Mat2;
pub fn mul(a: &Mat2, b: &Mat2) -> Mat2;
pub fn add(a: &Mat2, b: &Mat2) -> Mat2;
pub fn sub(a: &Mat2, b: &Mat2) -> Mat2;
pub fn scale(m: &Mat2, s: f64) -> Mat2;
pub fn vec_add(a: &Vec2, b: &Vec2) -> Vec2;
pub fn vec_sub(a: &Vec2, b: &Vec2) -> Vec2;
pub fn vec_scale(v: &Vec2, s: f64) -> Vec2;
pub fn apply(m: &Mat2, v: &Vec2) -> Vec2;
pub fn dot(a: &Vec2, b: &Vec2) -> f64;
pub fn norm_sq(v: &Vec2) -> f64;
pub fn norm(v: &Vec2) -> f64;
pub fn det(m: &Mat2) -> f64;
pub fn trace(m: &Mat2) -> f64;
pub fn inverse_symmetric(m: &Mat2) -> Option<Mat2>;
pub fn inverse(m: &Mat2) -> Option<Mat2>;
pub fn outer(v: &Vec2) -> Mat2;
pub fn givens(a: f64, b: f64) -> (f64, f64, f64);   // (cos, sin, r)
pub fn cholesky_spd(m: &Mat2) -> Option<Mat2>;
pub fn psd_sqrt_lower(m: &Mat2) -> Mat2;            // works for singular PSD
pub fn all_finite(m: &Mat2) -> bool;
pub fn vec_finite(v: &Vec2) -> bool;
```

`psd_sqrt_lower` is the recommended way to build `L` from `D` and `S` from `P`;
it handles rank-deficient inputs (needed for singular diffusion/priors).

---

## 8. Component III — `facade::calibration_api`

### Entry point

```rust
pub fn calibrate(init: &ModelParams, dataset: &[Record], config: &OptimizerConfig)
    -> Result<CalibrationResult>
```

Maximizes the streaming joint log-likelihood over the bounded 19-d factor domain,
starting from `init`. One streaming pass per objective evaluation.

### `CalibrationResult` (Clone)

```rust
pub struct CalibrationResult {
    pub fitted_model: ModelParams,
    pub fitted_factors: FactorParams,
    pub log_likelihood: f64,          // Σℓ(θ̂)
    pub optimizer: OptimizeResult,
}
impl CalibrationResult {
    pub fn summary(&self) -> String;
    pub fn standard_errors(&self, dataset: &[Record]) -> Option<Vec<f64>>; // 19 asymptotic SEs
}
```

`standard_errors` returns `None` when the observed information is too
ill-conditioned to invert (e.g. near the §5.2 coordinate ambiguity).

### `FactorParams` (Clone, Copy, PartialEq)

```rust
pub struct FactorParams {
    pub b: Mat2, pub l: Mat2, pub j: Mat2, pub a_min: f64,
    pub mu: Vec2, pub m0: Vec2, pub u0: Vec2, pub t0: f64,
}
```

`A = B Bᵀ + a_min I`, `D = L Lᵀ`, `P₀ = J Jᵀ` (§5.1 Eq. 17).

| Method | Signature | Notes |
|---|---|---|
| `new` | `(b, l, j, a_min, mu, m0, u0, t0) -> Self` | No validation; `to_model` re-checks. |
| `from_model` | `(model: &ModelParams) -> Result<Self>` | Extracts factors; `a_min = ½λmin(A)`; round-trips exactly. |
| `neutral` | `(a_min: f64, t0: f64) -> Self` | `B = L = J = I`, zero means: reconstructs `A = (1+a_min)I`, `D = I`, `P₀ = I`. |
| `to_model` | `(&self, tolerance: &Tolerance) -> Result<ModelParams>` | Validated reconstruction. |
| `to_vec` | `(&self) -> Vec<f64>` | Flattened 19-vector. |
| `from_vec` | `(v: &[f64], t0: f64) -> Result<Self>` | Inverse of `to_vec` (length-checked). |
| `default_bounds` | `() -> (Vec<f64>, Vec<f64>)` | Declared box domain; `a_min ∈ [1e-3, 50]`, others `[−20, 20]`. |

```rust
pub const FACTOR_VECTOR_LEN: usize = 19;  // B(4) + L(4) + J(4) + a_min(1) + μ(2) + m₀(2) + u₀(2)
```

### Objective

| Function | Signature | Notes |
|---|---|---|
| `calibration_log_likelihood` | `(model: &ModelParams, records: &[Record]) -> Result<f64>` | One streaming pass; Σℓ over observations. |
| `negative_log_likelihood_or_penalty` | `(model: &ModelParams, records: &[Record]) -> f64` | Infallible form; `+∞` on infeasibility. |
| `observation_count` | `(records: &[Record]) -> usize` | Number of `observe` records. |
| `model_from_factor_vec` | `(v: &[f64], t0: f64, tolerance: &Tolerance) -> Result<ModelParams>` | Encode → validate. |

### Optimizer

```rust
pub struct OptimizerConfig {
    pub max_iterations: usize,   // per start
    pub max_evaluations: usize,  // total
    pub simplex_rel_tol: f64,
    pub regularization: f64,     // ridge λ on ‖θ_factor‖²
    pub restarts: usize,
    pub seed: u64,
    pub bounds: Option<(Vec<f64>, Vec<f64>)>,
}
impl Default for OptimizerConfig;                     // 4000 iters, 200k evals, 1e-8, 1 start
impl OptimizerConfig { pub fn with_bounds(lower: Vec<f64>, upper: Vec<f64>) -> Self }

pub struct OptimizeResult {
    pub x: Vec<f64>, pub objective: f64,
    pub iterations: usize, pub evaluations: usize,
    pub converged: bool, pub restarts_run: usize,
}
impl OptimizeResult { pub fn evaluations_per_restart(&self) -> f64 }

pub fn minimize<F: Fn(&[f64]) -> f64>(f: F, init: &[f64], config: &OptimizerConfig)
    -> OptimizeResult;
```

Multi-start Nelder–Mead, derivative-free, deterministic given `seed`. `f` may
return `f64::INFINITY` to mark infeasible points.

### Identifiability (§5.2)

```rust
pub struct CoordinateTransform { pub t: Mat2 }
impl CoordinateTransform {
    pub fn new(t: Mat2) -> Result<Self>;                       // requires det T ≠ 0
    pub fn inverse_matrix(&self) -> Mat2;
    pub fn is_orthogonal(&self, tol: &Tolerance) -> bool;
    pub fn transform_model(&self, params: &ModelParams) -> Result<ModelParams>;
    pub fn transform_observation_vector(&self, h: &Vec2) -> Vec2;
    pub fn transform_records(&self, records: &[Record]) -> Vec<Record>;
}

pub fn observability_matrix(a: &Mat2, h: &Vec2) -> Mat2;           // [[hᵀ], [hᵀA]]
pub fn is_observable(a: &Mat2, h: &Vec2, tol: &Tolerance) -> bool; // rank 2
pub fn is_observable_schedule(a: &Mat2, hs: &[Vec2], tol: &Tolerance) -> bool;
pub fn likelihood_invariance_error(model: &ModelParams, records: &[Record],
                                   transform: &CoordinateTransform,
                                   tolerance: &Tolerance) -> Result<f64>;
```

`transform_model` rejects a non-symmetric `T A T⁻¹` (a non-orthogonal `T` leaves
the symmetric-`A` admissible class). `likelihood_invariance_error` is exact
(floating-point level) and tolerance-independent.

### Empirical protocol (§5.3)

```rust
pub struct ObservationDesign {
    pub horizon: f64,       // total span from t₀
    pub n_observations: usize,
    pub h_vectors: Vec<Vec2>,
    pub variance: f64,          // r > 0
    pub steady_forcing: Vec2,
}
impl Default for ObservationDesign;   // horizon 20, 800 obs, 4 h-vectors, r = 0.1

pub struct ObservationStream {
    pub records: Vec<Record>, pub latent: Vec<Vec2>, pub times: Vec<f64>,
    pub hs: Vec<Vec2>, pub rs: Vec<f64>, pub forcing: Vec<Vec2>,
}

pub struct SdeSimulator;
impl SdeSimulator {
    pub fn new(model: &ModelParams, seed: u64) -> Result<Self>;
    pub fn simulate_latent(&mut self, times: &[f64], forcing: &[Vec2]) -> Result<Vec<Vec2>>;
    pub fn generate_dataset(&mut self, times: &[f64], hs: &[Vec2], rs: &[f64],
                            forcing: &[Vec2]) -> Result<ObservationStream>;
}

pub fn simulate_observation_stream(model: &ModelParams, design: &ObservationDesign,
    seed: u64) -> Result<ObservationStream>;
pub fn predictive_log_density_per_observation(model: &ModelParams, records: &[Record])
    -> Result<(f64, usize)>;

pub struct StudyConfig { pub design, n_train, n_test, optimizer, train_seed, test_seed,
                         shift_seed, shift_magnitude }
impl Default for StudyConfig;

pub struct StudyReport {
    pub fitted_model, train_log_likelihood, train_n_observations,
    pub test_predictive_log_density_per_obs, test_n_observations,
    pub misspecified_predictive_log_density_per_obs,
    pub innovation_mean_z, innovation_variance_z, innovation_lag1_autocorrelation,
        innovation_mean_nis,
    pub a_eigenvalue_relative_error,
    pub aligned_a_frobenius_error, aligned_d_frobenius_error,
        aligned_mu_error, aligned_m0_error,
    pub calibration_objective, optimizer_evaluations, optimizer_iterations,
        optimizer_converged,
}
impl StudyReport { pub fn summary(&self) -> String }

pub fn parameter_recovery_study(true_model: &ModelParams, config: &StudyConfig)
    -> Result<StudyReport>;
pub fn eigenvalue_relative_error(a_true: &Mat2, a_fit: &Mat2) -> f64;
pub fn congruence_alignment(true_model: &ModelParams, fitted: &ModelParams) -> Mat2;
pub fn congruence_aligned_errors(true_model: &ModelParams, fitted: &ModelParams)
    -> (f64, f64, f64, f64);
```

`congruence_alignment` and `congruence_aligned_errors` were module-private before
this release (referenced by the README) and are now public.

---

## 9. Errors — `facade::error_api`

```rust
pub type Result<T> = std::result::Result<T, Error>;

pub enum Error {
    InvalidParameters(String),
    InvalidRecord(String),
    TimestampRegression { tau: f64, current: f64 },
    InvalidVariance { r: f64 },
    NonFinite { context: &'static str, value: f64 },
    CovarianceNotPsd { context: String },
    NumericalOverflow { context: String },
}
impl std::error::Error for Error {}
```

Full recovery policy: [ERRORS.md](ERRORS.md).

---

## 10. Facade constants

```rust
pub const VERSION: &str = env!("CARGO_PKG_VERSION");  // facade
pub const STATE_DIMENSION: usize = 2;                // facade::constants
pub const FACTOR_VECTOR_LEN: usize = 19;             // facade::calibration_api
```
