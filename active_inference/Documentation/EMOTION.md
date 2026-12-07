# EMOTION — the continuous affective substrate

AIMEE has **two** affect layers, and they are formally coupled:

1. **Discrete** (`active_inference::affect`, C6): valence as the expected
   precision $\bar\gamma$ of the action model, affective charge as the sign lemma,
   valence update as multiplicative precision control. Theorems 6–7.
2. **Continuous** (`emotion_engine`, re-exported as `active_inference::continuous`):
   a 2-D Kalman-filtered linear SDE for the affective state, with a square-root
   filter, calibration, and identifiability analysis.

The bridge (`active_inference::emotion_coupling`) feeds the discrete valence
top-down as forcing **and** measurement into the continuous SDE, then reads the
continuous felt precision $1/\sqrt{P_{00}}$ back as $\hat\gamma$. That closed
top-down/bottom-up loop is the "motive–emotion engine" of the name.

---

## 1. Discrete affect (C6)

```rust
use active_inference::affect::Affect;

let mut affect = Affect::with_precisions(1.0, 2.0)?;   // (γ̄ expected, γ̂ inferred)
let ac = affect.charge(&g, &habit_logits)?;            // AC = E_γ̂[G] − E_γ̄[G]
let v  = affect.commit(0.5, ac)?;                      // γ̄ ← γ̄·exp(−η·AC); returns ln γ̄
assert_eq!(v, affect.valence());
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Concept | Symbol | Code |
|---------|--------|------|
| expected precision (valence) | $\bar\gamma$, $v = \ln\bar\gamma$ | `Affect::expected_precision`, `.valence()` |
| inferred precision (bottom-up) | $\hat\gamma$ | `Affect::inferred_precision`, `.set_inferred()` |
| affective charge | $\mathrm{AC} = \mathbb E_{\hat\gamma}[G] - \mathbb E_{\bar\gamma}[G]$ | `.charge(g, habit)` |
| valence update | $\bar\gamma_{t+1} = \bar\gamma_t e^{-\eta\,\mathrm{AC}_t}$ | `.commit(η, ac)` |
| sign lemma (Thm 6) | $\hat\gamma > \bar\gamma \Rightarrow \mathrm{AC} \le 0$ | `.satisfies_sign_lemma(g, habit)` |
| Popoviciu bound | $|\mathrm{AC}| \le |\hat\gamma-\bar\gamma|(G_{\max}-G_{\min})^2/4$ | `affect::charge_bound(g, γ̂, γ̄)` |

Two invariants worth internalising:

- **Precision is strictly positive.** $\gamma \le 0$ is rejected
  (`AffectError::NonPositivePrecision`), never clamped silently. The coupling
  layer is the one place clamping happens, and it is bounded by
  `CouplingConfig::precision_floor`/`precision_cap` — explicit, configurable,
  validated.
- **Charge sign is a theorem, not a heuristic.** If $\hat\gamma > \bar\gamma$
  (world more predictable than expected) then $\mathrm{AC} \le 0$ and the valence
  *rises*. A violation is a numerical bug.

---

## 2. The continuous substrate (`emotion_engine`)

### Model

$$dX_t = \big(-A(X_t - \mu) + u_t\big)\,dt + L\,dW_t,\qquad
Y_t = h^\top X_t + \varepsilon_t,\ \ \varepsilon_t \sim N(0, r)$$

- $A$ symmetric positive-definite (drift), $\mu$ drift centre, $L$ diffusion
  factor ($D = LL^\top$), $u_t$ forcing, $X_t \in \mathbb R^2$.
- Observations are **scalar** and possibly intermittent; multiple channels at one
  timestamp are assimilated as a frame.
- The engine is a **record-driven state machine**: you feed `Record`s in
  non-decreasing time and it advances, assimilates, or emits.

### Records

```rust
use active_inference::continuous::{Engine, Record};

let params = active_inference::default_affective_params();
let mut engine = Engine::new(params)?;

engine.process(Record::set_input(1.0, [0.0, 0.0]))?;   // forcing, no measurement
let reading = engine.process(Record::read(1.0))?;      // emit Reading (mean + covariance)
let detailed = engine.process(Record::observe(2.0, 0.3, [1.0, 0.0], 0.05))?;  // scalar obs
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Record | Meaning |
|--------|---------|
| `Record::set_input(tau, u: Vec2)` | set the forcing rate from `tau` onward |
| `Record::observe(tau, y, h: Vec2, r)` | scalar measurement `y` with row `h` and noise `r > 0` |
| `Record::read(tau)` | emit the current distribution without changing it |

Time must be non-decreasing (`Error::TimestampRegression` otherwise), and `r > 0`
(check `Record::validate_payload`).

### Readings and telemetry

```rust
Reading { tau, m: Vec2, p: Mat2 }                 // mean + covariance
StepOutcome { tau, m_minus, p_minus, m, p, innovation, reading, log_likelihood }
```

`StepOutcome` is the full §4–§6 telemetry: predicted `(m⁻, P⁻)`, posterior
`(m, P)`, the pre-assimilation `Innovation`, the emitted `Reading`, and the
running conditional log-likelihood (Theorem 7 of the emotion paper).

### Prediction and diagnostics

| API | Purpose |
|-----|---------|
| `predict(tau, u_next) -> (Vec2, Mat2)` | closed-form prediction to `tau` under a new forcing |
| `predict_holding_input(tau)` | prediction keeping the current forcing |
| `predict_state(tau, u)` / `predict_schedule(&[ForcingSegment])` | `GaussianState` / piecewise-constant schedule |
| `predictive_at_current(h, r)` / `predictive_distribution(..)` / `predictive_measurement(..)` | measurement-space predictive |
| `innovation_diagnostics()` | running innovation statistics |
| `numerical_diagnostics()` | conditioning / symmetry / covariance health |
| `last_innovation()` | most recent `Innovation` |
| `gaussian_state()` / `state()` | snapshot |
| `process_batch_atomic(&[Record])` | all-or-nothing batch (staged clone) |

`process_batch_atomic` is the transaction you want around a multi-record frame: if
any record fails, the engine is untouched.

### Square-root filter

```rust
use active_inference::continuous::sqrt_filter::SquareRootEngine;
```

`SquareRootEngine` propagates a Cholesky factor instead of `P`, which keeps
covariance positive-definite under long streams. `sqrt_predict_step`,
`sqrt_assimilate` expose the primitives. Use it for long-running deployments where
`P` drift is a concern.

---

## 3. The bridge

```rust
use active_inference::affect::Affect;
use active_inference::emotion_coupling::{CouplingConfig, EmotionCoupling};

let mut coupling = EmotionCoupling::new(
    Affect::new(1.0)?,
    active_inference::default_affective_params(),
    CouplingConfig::default(),
)?;

let outcome = coupling.step(0.5, &g, &habit_logits)?;
println!("v={} AC={} γ̄={} γ̂={} z={:?}",
         outcome.valence, outcome.charge,
         outcome.expected_precision, outcome.inferred_precision,
         outcome.innovation_z);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`EmotionCoupling::with_default_dynamics(affect)` is the shortcut the engine uses.

Per step, the bridge:

1. Advances the continuous engine by `dt` with forcing `u = [valence_gain · v, 0]`
   (top-down: how you feel steers the affective state).
2. Assimilates the valence as a scalar measurement `Y = v` with noise
   `measurement_noise` (top-down again: valence is observed).
3. Reads the continuous felt precision `1/√P₀₀`, scales by `precision_scale`,
   clamps to `[precision_floor, precision_cap]` → $\hat\gamma$ (bottom-up).
4. Injects $\hat\gamma$ into the discrete `Affect`, computes the charge, commits
   the valence update at rate `η`.

`CouplingOutcome` reports both subsystems in one struct: valence, charge,
precisions, continuous mean/covariance, standardised innovation `z`, and the
running continuous log-likelihood.

### `CouplingConfig`

| Field | Default | Meaning | Constraint |
|-------|---------|---------|-----------|
| `dt` | 1.0 | continuous time step per loop cycle | `> 0` |
| `valence_gain` | 0.5 | valence → forcing gain | finite |
| `measurement_noise` | 0.2 | `r` for the valence observation | `> 0` |
| `precision_scale` | 1.0 | felt-precision → $\hat\gamma$ multiplier | finite |
| `precision_floor` | 1e-3 | lower clamp on $\hat\gamma$ | `> 0` |
| `precision_cap` | 10.0 | upper clamp | `≥ floor` |

`EngineConfig::validate` enforces `0 < floor ≤ cap` and finiteness, so a reversed
or NaN bound fails at construction rather than inside `f64::clamp`.

---

## 4. Parameter choice and calibration

`default_affective_params()` returns a vetted parameter set

```
A = [[0.8, 0.22], [0.22, 0.5]]   μ = [0.1, 0.05]
L = [[0.5477, 0.0], [0.1461, 0.4227]]
m₀ = [0, 0]   P₀ = [[0.7, 0.15], [0.15, 0.45]]   u₀ = [0, 0]
```

which is stable, admissible, and used by every integration test. For your own
dynamics you have three routes:

| Route | When | API |
|-------|------|-----|
| Set `ModelParams` directly | you know the SDE | `ModelParams::new(a, mu, l, m0, p0, u0, t0)` |
| Fit to observed streams | you have data | `calibration::calibrate(...)`, `calibration_log_likelihood` |
| Recover from simulation | validate identifiability | `parameter_recovery_study(StudyConfig)`, `simulate_observation_stream` |

Calibration support: `FactorParams` (Cholesky-style factor vectorisation,
`FACTOR_VECTOR_LEN`), `CoordinateTransform`, `OptimizerConfig` + `minimize`,
`observability_matrix` / `is_observable` / `is_observable_schedule` (can you even
identify the parameters from your observation schedule?), and
`likelihood_invariance_error`.

**Read the identifiability check before trusting a fit.** If your measurement row
`h` and schedule do not excite the drift modes, the parameters are not
identifiable and calibration will produce confident nonsense. That is a property
of the schedule, not of the optimiser.

---

## 5. Admissibility rules (enforced, not documented-only)

`Engine::new(params)` (continuous substrate) rejects:

- any non-finite entry;
- `A` not symmetric;
- `A` not positive definite (scale-aware, with an eigenvalue cross-check);
- `L Lᵀ` not symmetric PSD;
- `P₀` not symmetric PSD;
- non-finite `t₀`;
- tolerance policy violations.

A rejected initialisation never yields a partially initialised engine.

Runtime rejections: `TimestampRegression`, `InvalidRecord` (non-finite payload,
`r ≤ 0`), and covariance health failures surfaced through
`numerical_diagnostics()`.

---

## 6. When to use which layer

| Need | Layer |
|------|-------|
| decide actions | discrete `Aimee` / `Engine` |
| log affect as a number | `Aimee::valence`, `step.charge` |
| continuous affective trajectory, covariance, innovations | `EmotionCoupling::coupling()`, `CouplingOutcome` |
| longer-horizon affective prediction | `continuous::Engine::predict_*` |
| fit affect dynamics to data | `continuous::calibration::*` |
| long streams, covariance stability | `sqrt_filter::SquareRootEngine` |
| pure inference, no closed loop | components: `perceive` + `select` directly |

The discrete layer is what selects actions. The continuous layer is what tells you
*how the agent is doing* — and it feeds back only through a scalar precision, so
it can never override the decision-theoretic core. That separation is deliberate:
emotion modulates commitment, it does not make decisions.
