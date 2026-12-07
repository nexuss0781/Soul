# Glossary

Symbols, terms and the exact API item that carries each one. Section references
are to [`paper.md`](../paper.md).

---

## 1. Model symbols

| Symbol | Name | Meaning | API |
|---|---|---|---|
| `X_t` | latent state | the two-dimensional affective state at time `t`; `X_t ∈ ℝ²` | `GaussianState` |
| `A` | drift matrix | relaxation operator; symmetric positive definite; larger eigenvalues = faster return to equilibrium | `ModelParams::a`, `Spectral` |
| `λ₀ ≥ λ₁` | spectrum of `A` | eigenvalues; `λ₁ = λmin(A) > 0` sets the slowest timescale `1/λ₁` | `Spectral::lam` |
| `U` | eigenbasis | orthogonal matrix whose columns are eigenvectors of `A` | `Spectral::u` |
| `μ` | drift center | the point the state relaxes toward in the absence of forcing | `ModelParams::mu` |
| `L` | diffusion factor | any matrix with `D = L Lᵀ`; not unique | `ModelParams::l` |
| `D` | diffusion covariance | process-noise covariance, PSD, may be singular | `ModelParams::diffusion()` |
| `u_t` | forcing rate | exogenous input, piecewise constant, set by `set_input` records | `Engine::current_input` |
| `m₀, P₀` | prior | mean and covariance of `X_{t₀}`; `P₀ ⪰ 0`, may be singular | `ModelParams::{m0, p0}` |
| `t₀` | initial time | | `ModelParams::t0` |
| `W_t` | Wiener process | standard Brownian motion driving the diffusion | — |
| `θ` | parameter set | `θ = (A, μ, L, m₀, P₀, u₀, t₀)` | `ModelParams` |
| `Δ` | elapsed time | `Δ = τ − t ≥ 0` | `Transition::from_spectral` |

## 2. Transition quantities (Component I, §3)

| Symbol | Meaning | API |
|---|---|---|
| `F_Δ` | state transition `e^{−AΔ}` | `Transition::f` |
| `G_Δ` | forcing gain `A⁻¹(I − F_Δ)` | `Transition::g` |
| `Q_Δ` | process-noise covariance `∫₀^Δ e^{−As} D e^{−Aᵀs} ds` | `Transition::q` |
| `φ_c(Δ)` | `(1 − e^{−cΔ})/c` | `Spectral::phi` |
| `x*` | equilibrium `μ + A⁻¹u` | `equilibrium_point` |
| `e^{−λmin(A)Δ}` | contraction factor | `contraction_factor` |
| `C` | stationary covariance, solving `AC + CAᵀ = D` | `stationary_covariance` |

## 3. Estimation quantities (Component II, §4)

| Symbol | Meaning | API |
|---|---|---|
| `m, P` | conditional mean and covariance given the processed history | `GaussianState::{m, p}` |
| `m⁻, P⁻` | one-step prediction (prior for the incoming record) | `StepOutcome::{m_minus, p_minus}` |
| `m⁺, P⁺` | posterior after assimilation | `StepOutcome::{m, p}` |
| `ŷ` | predicted observation `hᵀm⁻` | `Innovation::predicted_mean` |
| `ν` | innovation (residual) `y − ŷ` | `Innovation::nu` |
| `s` | predictive variance `hᵀP⁻h + r > 0` | `Innovation::s` |
| `k` | Kalman gain `P⁻h/s` | `Innovation::k` |
| `z` | standardized innovation `ν/√s`; `N(0,1)` under the model | `Innovation::z` |
| `NIS` | normalized innovation squared `z²`; `χ²₁` | `Innovation::nis` |
| `ℓ` | predictive log-density of the datum | `Innovation::log_density` |
| `Σℓ` | cumulative conditional log-likelihood | `EngineState::log_likelihood` |
| `S` | lower-triangular square-root factor, `P = S Sᵀ` | `SquareRootEngine::sqrt_covariance` |
| `h` | measurement vector (a row of `H` when multi-channel) | `Record::observe` |
| `r` | observation variance `> 0` | `Record::observe` |
| `H, R` | 2-channel measurement and noise covariance (whitening) | `WhitenedPair::whiten` |

## 4. Calibration quantities (Component III, §5)

| Symbol | Meaning | API |
|---|---|---|
| `θ̂` | maximizer of the calibration objective | `CalibrationResult::fitted_model` |
| `B` | drift factor, `A = BBᵀ + a_min I` | `FactorParams::b` |
| `J` | prior factor, `P₀ = JJᵀ` | `FactorParams::j` |
| `a_min` | strict lower bound on `λmin(A)`, `> 0` | `FactorParams::a_min` |
| factor vector | flattened 19-d unconstrained parameterization | `FACTOR_VECTOR_LEN`, `FactorParams::to_vec` |
| `T` | coordinate transform `X' = T X` | `CoordinateTransform::t` |
| observable | `rank[[hᵀ],[hᵀA]] = 2` | `is_observable` |
| invariant | unchanged under `X' = T X` (spectrum, predictive density, `z`) | `eigenvalue_relative_error` |

---

## 5. Terms

**Admissible parameters.** A `ModelParams` satisfying §2.1/§6.1: finite entries,
`A` symmetric positive definite, `P₀` symmetric PSD, `t₀` finite. Checked by
`ModelParams::validate` and by both engine constructors.

**Assimilation.** The Bayesian measurement update: turning the prior `N(m⁻, P⁻)`
and an observation `(y, h, r)` into the posterior `N(m⁺, P⁺)` and an innovation.

**Atomic (transactional).** A record, frame or batch is applied completely or not
at all. On `Err` the engine is bit-identical to its prior state (§6.1).
Guaranteed for `process*`, `process_frame`, `process_batch_atomic`,
`process_simultaneous_observations`.

**Component I / II / III.** The three parts of the specification: existence and
transition (§3), exact sequential estimation (§4), calibration and validation
(§5). The facade groups the API along exactly these lines.

**Congruence alignment.** The best-fit orthogonal `T` that maps the true
eigenbasis of `A` onto a fitted one, used to make parameter errors comparable
across the Prop. 8 non-identifiability. Non-unique, inspection-only.
`congruence_alignment`, `congruence_aligned_errors`.

**Counterfactual branching.** `engine.clone()` produces an independent copy of the
belief; apply a candidate intervention to the copy and forecast without touching
the primary stream. `O(1)` in time and space.

**Facade.** The curated, grouped namespace `emotion_engine::facade` that exposes
the whole crate in one place. Additive: no path was removed.

**Formulation.** The numeric representation of the covariance: explicit `P`
(`Engine`, Joseph form) or its square root `S` (`SquareRootEngine`, Givens-QR).

**Innovation.** The residual of a datum against the prediction, together with all
its distributional quantities (`ν, s, k, z, ℓ`). The instrument for surprise,
anomaly scoring and calibration monitoring.

**Invariant.** A quantity unchanged by any coordinate transform `T` (Prop. 8).
The only kind of quantity that may be compared across fits: spectrum of `A`,
predictive log-density, standardized-innovation moments.

**Joseph form.** The covariance update `(I − khᵀ)P(I − khᵀ)ᵀ + krkᵀ`, numerically
stable and structurally symmetric. `assimilate`.

**Loewner order.** `P ⪰ Q` meaning `P − Q` is PSD; the correct way to say "this
belief is less uncertain". `GaussianState::loewner_dominates`.

**MMSE.** Minimum mean-square error, `E[‖X − m‖²] = tr P`.
`GaussianState::mmse_trace`.

**MonitorableEngine.** Blanket trait combining `StreamingEngine` and
`NumericalHealth`; the object-safe handle for runtime formulation choice.

**NaN-safe failure.** Every non-finite condition is a reported `Error`, never a
propagated `NaN` in state.

**Prelude.** `emotion_engine::prelude` — the one-line import for streaming
consumers.

**PSD / PD.** Positive semidefinite (`λmin ≥ 0`, allows singular) and positive
definite (`λmin > 0`). `Tolerance::is_positive_semidefinite` /
`is_positive_definite`.

**Record.** The unit of input: `set_input`, `observe`, or `read`, with a
timestamp. Ordered, validated, transactional.

**Reading.** The distribution emitted by a `read` record: `(τ, m, P)`.

**Sanitize.** To validate a covariance and, only within the declared tolerance,
symmetrize and floor negative eigenvalues, counting every correction. Anything
beyond tolerance is an error. `sanitize_covariance`.

**Scale-aware tolerance.** Every check multiplies its threshold by the matrix
infinity norm, making the policy dimensionless regardless of the problem's units.
`Tolerance`.

**Square-root form.** Maintaining `S` with `P = S Sᵀ`. Doubles effective
precision and is PSD by construction (no subtraction downdates).

**Standardized innovation.** `z = ν/√s`, exactly `N(0,1)` under the model — the
statistic all streaming diagnostics are built on.

**Streaming.** Processing one record at a time with `O(1)` memory and `Θ(1)` work
per record, retaining no history.

**TimestampFrame.** The structured multi-channel event at one timestamp, encoding
the canonical order: propagate → observations → `set_input` → `read`.

**Whitening.** Transforming a correlated 2-channel observation with noise `R` into
two conditionally independent unit-variance scalar records; the log-Jacobian
`−½ log det R` restores the exact joint density. `WhitenedPair`.

---

## 6. Fast index: concept → first call

| I want to… | Call |
|---|---|
| create a model | `ModelParams::new(...)` then `.validate()` |
| create an engine | `Engine::new(params)?` |
| feed an observation | `engine.process(Record::observe(τ, y, h, r))?` |
| change forcing | `engine.process(Record::set_input(τ, u))?` |
| get the current belief | `engine.process(Record::read(τ))?` or `engine.gaussian_state()` |
| see the step's prior/posterior/innovation | `engine.process_detailed(record)?` |
| forecast | `engine.predict(τ, u_next)?` / `predict_state` / `predict_schedule` |
| predict the next measurement | `engine.predictive_at_current(h, r)?` |
| test a future measurement | `engine.predictive_distribution(τ, u, h, r)?` |
| score surprise | `engine.last_innovation()?.z` |
| monitor calibration | `engine.innovation_diagnostics().mean_nis()` |
| monitor numerics | `engine.numerical_diagnostics().psd_floor_corrections` |
| branch a counterfactual | `engine.clone()` |
| handle a missing datum | `engine.process_optional_observation(τ, None, h, r)?` |
| handle a 2-channel sensor | `WhitenedPair::whiten(...)?` then `process_batch_atomic` |
| fit parameters offline | `calibrate(&init, &records, &config)?` |
| validate a fit | `parameter_recovery_study(&model, &config)?` |
| prove invariance | `likelihood_invariance_error(&model, &records, &t, &tol)?` |
| check observability | `is_observable(&a, &h, &tol)` |
