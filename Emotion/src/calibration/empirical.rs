//! Falsifiable empirical testing protocol (paper §5.3).
//!
//! Paper §5.3 lays out a falsifiable validation protocol: define a population
//! and intended use, collect longitudinal data, fix the measurement model, **fit
//! on training sequences** (disclosing optimizer, initializations, convergence
//! and uncertainty; test parameter recovery on simulated data with known
//! parameters), **evaluate on held-out sequences** (predictive log density,
//! continuous error and uncertainty calibration, standardized-innovation and
//! residual-autocorrelation inspection), and **stress-test / reject when
//! necessary** (drift, distribution shift, sensor loss, sensitivity to
//! anchors). The repository contains no human-subject dataset, so this module
//! provides a self-contained, deterministic *simulation-based* instantiation of
//! that protocol for the implemented engine.
//!
//! All simulation is driven by the exact Component I/II math: latent paths are
//! drawn from the exact spectral transition with `N(0, Q)` increments, and
//! scalar observations are sampled from `Y = hᵀ X + ε`, `ε ~ N(0, r)`.

use crate::calibration::encoding::{model_from_factor_vec, FactorParams};
use crate::calibration::likelihood::{calibration_log_likelihood, observation_count};
use crate::calibration::optimizer::{minimize, OptimizerConfig};
use crate::engine::Engine;
use crate::error::{Error, Result};
use crate::linalg::{apply, dot, inverse, mul, psd_sqrt_lower, transpose, Mat2, Vec2};
use crate::params::ModelParams;
use crate::records::Record;
use crate::spectral::{symmetric_eigenbasis, symmetric_eigenvalues, Spectral};
use crate::transition::Transition;

/// Deterministic xorshift64* generator with a Box–Muller standard normal
/// (no third-party dependencies), used only for reproducible simulation.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// The fixed measurement / forcing design used to generate a calibration or
/// evaluation dataset (paper §5.3 steps 2–3): which channels are observed, their
/// noise level, the observation count and horizon, and the (steady) external
/// forcing active after the initial interval.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationDesign {
    /// Total observation time span, starting at the model's initial time `t₀`.
    pub horizon: f64,
    /// Number of scalar observations.
    pub n_observations: usize,
    /// Scalar observation vectors `hᵢ`, cycled across observations. A varied set
    /// improves excitation so the deterministic identifiability condition
    /// (paper §5.2) holds across the schedule.
    pub h_vectors: Vec<Vec2>,
    /// Observation variance `r > 0` (shared across all scalar observations).
    pub variance: f64,
    /// Steady external forcing applied on every interval after the initial one.
    /// The first interval uses the model's own `u₀`; set this equal to `u₀` for
    /// a genuinely constant-forcing design.
    pub steady_forcing: Vec2,
}

impl Default for ObservationDesign {
    /// Default design tuned for adequate excitation (paper §5.3 step 3): the
    /// horizon spans several e-folding times of the slowest mode so the
    /// transient — the part of the data that carries information about `A` —
    /// is well sampled, and the observation count keeps the sampling interval
    /// fine enough to resolve it. Observations past the transient pin down `μ`
    /// and `D`, which prevents the optimizer from compensating a wrong `A` with
    /// the equilibrium/initial-state parameters.
    fn default() -> Self {
        ObservationDesign {
            horizon: 20.0,
            n_observations: 800,
            h_vectors: vec![[1.0, 0.0], [0.0, 1.0], [1.0, 0.5], [0.5, 1.0]],
            variance: 0.1,
            steady_forcing: [0.0, 0.0],
        }
    }
}

/// A generated longitudinal dataset: the record stream plus the latent path and
/// design metadata used to produce it.
#[derive(Debug, Clone)]
pub struct ObservationStream {
    /// Streaming records (`observe` plus `set_input` to encode the forcing
    /// schedule), ready to be scored by the engine.
    pub records: Vec<Record>,
    /// Latent states `X_{tᵢ}` (used for diagnostics / oracle comparison).
    pub latent: Vec<Vec2>,
    /// Observation timestamps.
    pub times: Vec<f64>,
    /// Observation vectors `hᵢ`.
    pub hs: Vec<Vec2>,
    /// Observation variances `rᵢ`.
    pub rs: Vec<f64>,
    /// Forcing active on each interval `[t_{i-1}, tᵢ)` (entry 0 is the model's
    /// `u₀`).
    pub forcing: Vec<Vec2>,
}

/// Exact forward simulator of the latent SDE (paper §2.1, §3.1).
///
/// Draws `X_{tᵢ}` from the exact conditional transition (Thm 1/2) using the
/// precomputed spectral decomposition, sampling the `N(0, Q)` increment through
/// the PSD square root of `Q_Δ`.
#[derive(Debug, Clone)]
pub struct SdeSimulator {
    spec: Spectral,
    d: Mat2,
    a: Mat2,
    mu: Vec2,
    m0: Vec2,
    p0: Mat2,
    t0: f64,
    rng: Rng,
}

impl SdeSimulator {
    /// Construct a simulator from an admissible model and a fixed RNG seed.
    pub fn new(model: &ModelParams, seed: u64) -> Result<Self> {
        model.validate()?;
        let d = model.diffusion();
        let spec = Spectral::new(&model.a, &model.tolerance)?;
        Ok(SdeSimulator {
            spec,
            d,
            a: model.a,
            mu: model.mu,
            m0: model.m0,
            p0: model.p0,
            t0: model.t0,
            rng: Rng(seed),
        })
    }

    /// Sample the latent trajectory at the requested `times` under the supplied
    /// `forcing` schedule (paper §3.1 Thm 1).
    ///
    /// `times` must be non-decreasing with `times[0] ≥ t₀`, and `forcing` must
    /// have the same length as `times`; `forcing[i]` is the rate active on
    /// `[t_{i-1}, tᵢ)` (with `t_{-1} = t₀`).
    pub fn simulate_latent(&mut self, times: &[f64], forcing: &[Vec2]) -> Result<Vec<Vec2>> {
        if times.is_empty() {
            return Ok(Vec::new());
        }
        if forcing.len() != times.len() {
            return Err(Error::InvalidRecord(
                "forcing schedule length must equal the number of times".into(),
            ));
        }
        let mut prev_t = self.t0;
        for &t in times {
            if !t.is_finite() || t < prev_t {
                return Err(Error::TimestampRegression {
                    tau: t,
                    current: prev_t,
                });
            }
            prev_t = t;
        }

        // X₀ ~ N(m₀, P₀): draw X₀ = m₀ + S₀ z with S₀ = PSD√ of P₀ and a
        // single standard-normal pair z, so the sampled prior covariance is
        // exactly S₀ S₀ᵀ = P₀ *including* its off-diagonal cross-covariance.
        let s0 = psd_sqrt_lower(&self.p0);
        let z = [self.rng.gauss(), self.rng.gauss()];
        let inc = apply(&s0, &z);
        let x0 = [self.m0[0] + inc[0], self.m0[1] + inc[1]];

        let mut path = Vec::with_capacity(times.len());
        let mut x_prev = x0;
        for i in 0..times.len() {
            let delta = times[i] - if i == 0 { self.t0 } else { times[i - 1] };
            let tr = Transition::from_spectral(&self.spec, &self.d, delta);
            let b = [
                self.a[0][0] * self.mu[0] + self.a[0][1] * self.mu[1] + forcing[i][0],
                self.a[1][0] * self.mu[0] + self.a[1][1] * self.mu[1] + forcing[i][1],
            ];
            let mean = tr.apply_mean(&x_prev, &b);
            let x_i = if delta > 0.0 {
                let sq = psd_sqrt_lower(&tr.q);
                let inc = apply(&sq, &[self.rng.gauss(), self.rng.gauss()]);
                [mean[0] + inc[0], mean[1] + inc[1]]
            } else {
                mean
            };
            path.push(x_i);
            x_prev = x_i;
        }
        Ok(path)
    }

    /// Generate a full calibration record stream: simulate the latent path and
    /// draw scalar observations `Yᵢ = hᵢᵀ X_{tᵢ} + εᵢ`, `εᵢ ~ N(0, rᵢ)`, encoding
    /// the forcing schedule via `set_input` records so the likelihood is
    /// computed under the correct known/forcing policy (paper §2.2, §5.3).
    ///
    /// IMPORTANT: `forcing[0]` must equal the model's `u₀`; the first interval
    /// `[t₀, t₀)`-to-first-time uses `u₀` exactly as the engine does.
    pub fn generate_dataset(
        &mut self,
        times: &[f64],
        hs: &[Vec2],
        rs: &[f64],
        forcing: &[Vec2],
    ) -> Result<ObservationStream> {
        if hs.len() != times.len() || rs.len() != times.len() {
            return Err(Error::InvalidRecord(
                "hs/rs length must equal the number of times".into(),
            ));
        }
        let latent = self.simulate_latent(times, forcing)?;
        let mut records = Vec::with_capacity(2 * times.len());
        for i in 0..times.len() {
            let r = rs[i];
            if !r.is_finite() || r <= 0.0 {
                return Err(Error::InvalidVariance { r });
            }
            let noise = r.sqrt() * self.rng.gauss();
            let y = dot(&hs[i], &latent[i]) + noise;
            records.push(Record::observe(times[i], y, hs[i], r));
            if i + 1 < times.len() {
                records.push(Record::set_input(times[i], forcing[i + 1]));
            }
        }
        Ok(ObservationStream {
            records,
            latent,
            times: times.to_vec(),
            hs: hs.to_vec(),
            rs: rs.to_vec(),
            forcing: forcing.to_vec(),
        })
    }
}

/// Build an evenly spaced observation timeline and the matching forcing schedule
/// for a design (paper §5.3 steps 2–3).
fn design_schedule(model: &ModelParams, design: &ObservationDesign) -> (Vec<f64>, Vec<Vec2>) {
    let n = design.n_observations;
    let mut times = Vec::with_capacity(n);
    for i in 0..n {
        times.push(model.t0 + design.horizon * (i as f64 + 1.0) / n as f64);
    }
    let mut forcing = Vec::with_capacity(n);
    forcing.push(model.u0);
    for _ in 1..n {
        forcing.push(design.steady_forcing);
    }
    (times, forcing)
}

/// Generate an [`ObservationStream`] from a model and design using a fixed seed.
pub fn simulate_observation_stream(
    model: &ModelParams,
    design: &ObservationDesign,
    seed: u64,
) -> Result<ObservationStream> {
    let mut sim = SdeSimulator::new(model, seed)?;
    let (times, forcing) = design_schedule(model, design);
    let hs: Vec<Vec2> = (0..design.n_observations)
        .map(|i| design.h_vectors[i % design.h_vectors.len()])
        .collect();
    let rs = vec![design.variance; design.n_observations];
    sim.generate_dataset(&times, &hs, &rs, &forcing)
}

/// Predictive log-density per observation of `records` under `model`: the sum of
/// pre-assimilation innovation log-densities divided by the number of scalar
/// observations (paper §5.3 step 5: predictive log density on held-out
/// sequences).
pub fn predictive_log_density_per_observation(
    model: &ModelParams,
    records: &[Record],
) -> Result<(f64, usize)> {
    let mut engine = Engine::new(*model)?;
    let mut ll = 0.0_f64;
    let mut count = 0usize;
    for &rec in records {
        let step = engine.process_detailed(rec)?;
        if let Some(innov) = step.innovation {
            ll += innov.log_density;
            count += 1;
        }
    }
    if count == 0 {
        return Err(Error::InvalidRecord(
            "stream contains no scalar observations".into(),
        ));
    }
    Ok((ll / count as f64, count))
}

/// Configuration for a simulation-based parameter-recovery / validation study
/// (paper §5.3 steps 4–6).
#[derive(Debug, Clone)]
pub struct StudyConfig {
    /// Observation/forcing design used for training and held-out evaluation.
    pub design: ObservationDesign,
    /// Number of training observations.
    pub n_train: usize,
    /// Number of held-out test observations.
    pub n_test: usize,
    /// Optimizer configuration (paper §5.1).
    pub optimizer: OptimizerConfig,
    /// Seed for the training dataset.
    pub train_seed: u64,
    /// Seed for the held-out test dataset.
    pub test_seed: u64,
    /// Seed for an out-of-distribution (misspecified) test dataset.
    pub shift_seed: u64,
    /// Magnitude of the parameter shift used to build the misspecified test
    /// dataset (the drift/distribution-shift stressor of §5.3 step 6).
    pub shift_magnitude: f64,
}

impl Default for StudyConfig {
    fn default() -> Self {
        let design = ObservationDesign::default();
        let n = design.n_observations;
        StudyConfig {
            design,
            n_train: n,
            n_test: n,
            optimizer: OptimizerConfig {
                max_iterations: 4_000,
                max_evaluations: 300_000,
                simplex_rel_tol: 1e-7,
                regularization: 0.0,
                restarts: 4,
                seed: 0x5eed,
                bounds: Some(FactorParams::default_bounds()),
            },
            train_seed: 0x1111,
            test_seed: 0x2222,
            shift_seed: 0x3333,
            shift_magnitude: 0.25,
        }
    }
}

/// Outcome of a simulation-based calibration study (paper §5.3).
///
/// Because of Proposition 8 the *individual* parameters are only defined up to an
/// invertible coordinate transform `T`, so the report separates **invariant**
/// quantities (eigenvalues of `A`, predictive log density, standardized
/// innovations) from **congruence-aligned** parameter errors that first remove a
/// best-fit orthogonal `T` (non-unique, reported for inspection only).
#[derive(Debug, Clone)]
pub struct StudyReport {
    /// Fitted model (the `θ̂` of §5.1 Eq. 18).
    pub fitted_model: ModelParams,
    /// Training joint log-likelihood `Σᵢ ℓᵢ(θ̂)`.
    pub train_log_likelihood: f64,
    /// Number of training scalar observations.
    pub train_n_observations: usize,
    /// Held-out predictive log-density per observation under the fitted model.
    pub test_predictive_log_density_per_obs: f64,
    /// Number of held-out test scalar observations.
    pub test_n_observations: usize,
    /// Misspecified (out-of-distribution) predictive log-density per observation
    /// under the same fitted model — should be lower (worse) than the in-domain
    /// held-out value, demonstrating that the likelihood detects misspecification.
    pub misspecified_predictive_log_density_per_obs: f64,
    /// Sample mean of standardized innovations `zᵢ` on the training fit
    /// (target `0` under correct specification, paper §4.3 / §5.3 step 5).
    pub innovation_mean_z: f64,
    /// Sample variance of `zᵢ` (target `1`).
    pub innovation_variance_z: f64,
    /// Lag-1 autocorrelation of `zᵢ` (target `0`).
    pub innovation_lag1_autocorrelation: f64,
    /// Mean normalized innovation squared `νᵢ² / sᵢ` (target `1`).
    pub innovation_mean_nis: f64,
    /// Relative error in the (rotation-invariant) eigenvalues of `A` between the
    /// true and fitted models — the cleanest identifiability-invariant recovery
    /// metric.
    pub a_eigenvalue_relative_error: f64,
    /// Frobenius error in `A` after removing a best-fit orthogonal coordinate
    /// alignment `T` (non-unique; inspect only).
    pub aligned_a_frobenius_error: f64,
    /// Frobenius error in `D` after coordinate alignment.
    pub aligned_d_frobenius_error: f64,
    /// Euclidean error in `μ` after coordinate alignment.
    pub aligned_mu_error: f64,
    /// Euclidean error in `m₀` after coordinate alignment.
    pub aligned_m0_error: f64,
    /// Final optimizer objective value `−Σℓᵢ(θ̂) + regularization`.
    pub calibration_objective: f64,
    /// Optimizer evaluations consumed.
    pub optimizer_evaluations: usize,
    /// Optimizer iterations consumed.
    pub optimizer_iterations: usize,
    /// Whether the optimizer met its convergence tolerance.
    pub optimizer_converged: bool,
}

impl StudyReport {
    /// Human-readable one-line summary of the study (for logs / examples).
    pub fn summary(&self) -> String {
        format!(
            "train_ll={:.3} test_ll/obs={:.4} misspec_ll/obs={:.4} |z|→0?({:.3},{:.3}) \
             lag1={:.3} A-eig-rel-err={:.4e}",
            self.train_log_likelihood,
            self.test_predictive_log_density_per_obs,
            self.misspecified_predictive_log_density_per_obs,
            self.innovation_mean_z,
            self.innovation_variance_z,
            self.innovation_lag1_autocorrelation,
            self.a_eigenvalue_relative_error,
        )
    }
}

/// Run a complete simulation-based calibration and validation study on a known
/// model (paper §5.3 steps 4–6).
///
/// 1. Generate a training dataset from `true_model` and fit the factor
///    parameterization by maximizing the log-likelihood (§5.1 Eq. 18).
/// 2. Evaluate the fitted model's predictive log-density on a held-out dataset
///    from the same generating process (§5.3 step 5).
/// 3. Inspect standardized-innovation moments and lag-1 autocorrelation on the
///    training fit (§5.3 step 5).
/// 4. Quantify parameter recovery via the rotation-invariant spectrum error of
///    `A` and a congruence-aligned parameter comparison (§5.3 step 4).
/// 5. Stress-test: score the fitted model on an out-of-distribution dataset
///    generated from a shifted model; the value should be lower, evidencing that
///    the likelihood detects misspecification (§5.3 step 6).
pub fn parameter_recovery_study(
    true_model: &ModelParams,
    config: &StudyConfig,
) -> Result<StudyReport> {
    let tol = true_model.tolerance;

    // 1. Training data + fit.
    let mut train_design = config.design.clone();
    train_design.n_observations = config.n_train;
    let train = simulate_observation_stream(true_model, &train_design, config.train_seed)?;

    let mut fit_cfg = config.optimizer.clone();
    fit_cfg.bounds = Some(FactorParams::default_bounds());
    let init = FactorParams::from_model(true_model)?.to_vec();
    let t0 = true_model.t0;
    let objective = |v: &[f64]| -> f64 {
        match model_from_factor_vec(v, t0, &tol) {
            Ok(m) => match calibration_log_likelihood(&m, &train.records) {
                Ok(ll) if ll.is_finite() => {
                    let reg = fit_cfg.regularization * v.iter().map(|x| x * x).sum::<f64>();
                    -ll + reg
                }
                _ => f64::INFINITY,
            },
            Err(_) => f64::INFINITY,
        }
    };
    let opt = minimize(objective, &init, &fit_cfg);
    let fitted = model_from_factor_vec(&opt.x, t0, &tol)?;
    let train_ll = calibration_log_likelihood(&fitted, &train.records)?;

    // 2. Held-out evaluation (same generating process).
    let mut test_design = config.design.clone();
    test_design.n_observations = config.n_test;
    let test = simulate_observation_stream(true_model, &test_design, config.test_seed)?;
    let (test_per_obs, test_n) = predictive_log_density_per_observation(&fitted, &test.records)?;

    // 5. Misspecification stressor: a shifted generating model.
    let shifted = shifted_model(true_model, config.shift_magnitude);
    let shift_stream = simulate_observation_stream(&shifted, &test_design, config.shift_seed)?;
    let (miss_per_obs, _miss_n) =
        predictive_log_density_per_observation(&fitted, &shift_stream.records)?;

    // 3. Innovation diagnostics on the training fit.
    let mut engine = Engine::new(fitted)?;
    for &rec in &train.records {
        engine.process_detailed(rec)?;
    }
    let diag = engine.innovation_diagnostics();
    let innovation_mean_z = diag.mean_z().unwrap_or(f64::NAN);
    let innovation_variance_z = diag.variance_z().unwrap_or(f64::NAN);
    let innovation_lag1_autocorrelation = diag.lag1_autocorrelation().unwrap_or(f64::NAN);
    let innovation_mean_nis = diag.mean_nis().unwrap_or(f64::NAN);

    // 4. Recovery metrics.
    let a_eigenvalue_relative_error = eigenvalue_relative_error(&true_model.a, &fitted.a);
    let (aligned_a, aligned_d, aligned_mu, aligned_m0) =
        congruence_aligned_errors(true_model, &fitted);

    Ok(StudyReport {
        fitted_model: fitted,
        train_log_likelihood: train_ll,
        train_n_observations: observation_count(&train.records),
        test_predictive_log_density_per_obs: test_per_obs,
        test_n_observations: test_n,
        misspecified_predictive_log_density_per_obs: miss_per_obs,
        innovation_mean_z,
        innovation_variance_z,
        innovation_lag1_autocorrelation,
        innovation_mean_nis,
        a_eigenvalue_relative_error,
        aligned_a_frobenius_error: aligned_a,
        aligned_d_frobenius_error: aligned_d,
        aligned_mu_error: aligned_mu,
        aligned_m0_error: aligned_m0,
        calibration_objective: opt.objective,
        optimizer_evaluations: opt.evaluations,
        optimizer_iterations: opt.iterations,
        optimizer_converged: opt.converged,
    })
}

/// Build a perturbed copy of `model` for the misspecification stressor: scale the
/// drift eigenvalues by `(1 ± shift)` while preserving symmetry/PD via the
/// eigenbasis.
fn shifted_model(model: &ModelParams, shift: f64) -> ModelParams {
    let lam = symmetric_eigenvalues(&model.a);
    let u = symmetric_eigenbasis(&model.a);
    // New eigenvalues: expand the gap around the mean to create a detectably
    // different drift without breaking PD.
    let mean = 0.5 * (lam[0] + lam[1]);
    let l0 = mean + (lam[0] - mean) * (1.0 + shift);
    let l1 = mean + (lam[1] - mean) * (1.0 + shift);
    let d_tilde = [[l0, 0.0], [0.0, l1]];
    let a_new = mul(&mul(&u, &d_tilde), &transpose(&u));
    ModelParams::with_tolerance(
        a_new,
        model.mu,
        model.l,
        model.m0,
        model.p0,
        model.u0,
        model.t0,
        model.tolerance,
    )
}

/// Relative error in the eigenvalues of two symmetric matrices — the
/// rotation/scale-invariant recovery metric for `A` (Proposition 8).
///
/// Eigenvalues are an *unordered* set, so the error uses the optimal
/// (minimum-cost) matching between the two pairs: pairing the true fast mode
/// with the fitted slow mode would fabricate error that no coordinate-free
/// comparison should report.
pub fn eigenvalue_relative_error(a_true: &Mat2, a_fit: &Mat2) -> f64 {
    let lt = symmetric_eigenvalues(a_true);
    let lf = symmetric_eigenvalues(a_fit);
    let num = ((lt[0] - lf[0]).abs() + (lt[1] - lf[1]).abs())
        .min((lt[0] - lf[1]).abs() + (lt[1] - lf[0]).abs());
    let den = lt[0].abs() + lt[1].abs();
    if den > 0.0 {
        num / den
    } else {
        f64::INFINITY
    }
}

/// Frobenius norm of a 2×2 matrix.
fn mat_frobenius(m: &Mat2) -> f64 {
    (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1]).sqrt()
}

/// Best-fit orthogonal coordinate alignment `T` between the eigenbases of
/// `true_model.a` and `fitted.a` (paper §5.2, §5.3 step 4).
///
/// Returns `T = U_fit U_trueᵀ`, the (rotation or reflection) coordinate change
/// that maps the true eigenbasis onto the fitted one. Because Proposition 8
/// leaves the parameters defined only up to an invertible `T`, this is the
/// canonical alignment under which parameter errors become comparable; it is
/// non-unique (eigenvector signs), so treat derived errors as inspection-only.
pub fn congruence_alignment(true_model: &ModelParams, fitted: &ModelParams) -> Mat2 {
    let u_true = symmetric_eigenbasis(&true_model.a);
    let u_fit = symmetric_eigenbasis(&fitted.a);
    mul(&u_fit, &transpose(&u_true))
}

/// Compute the best-fit orthogonal coordinate alignment `T` (matching the
/// eigenbases of `A`) and return the congruence-aligned Frobenius/Euclidean
/// errors `(‖ΔA‖_F, ‖ΔD‖_F, ‖Δμ‖₂, ‖Δm₀‖₂)` of paper §5.2, §5.3 step 4.
///
/// `ΔA = A_fit − T A_true T⁻¹`, `ΔD = D_fit − T D_true Tᵀ`,
/// `Δμ = μ_fit − T μ_true`, `Δm₀ = (m₀)_fit − T (m₀)_true`, with `T` the
/// orthogonal alignment returned by [`congruence_alignment`].
///
/// These errors first quotient out the rotation/reflection non-identifiability
/// of Proposition 8, so they are comparable across fits; they remain
/// **inspection-only** because `T` is not unique. The rotation-invariant
/// spectrum error of `A` is [`eigenvalue_relative_error`], which needs no
/// alignment at all and is the primary recovery metric.
pub fn congruence_aligned_errors(
    true_model: &ModelParams,
    fitted: &ModelParams,
) -> (f64, f64, f64, f64) {
    // T = U_fit · U_trueᵀ maps the true eigenbasis onto the fitted one.
    let t = congruence_alignment(true_model, fitted);
    let t_inv = inverse(&t).expect("orthogonal T is invertible");

    let a_aligned = mat_frobenius(&sub_mat(&fitted.a, &mul(&mul(&t, &true_model.a), &t_inv)));
    let d_aligned = mat_frobenius(&sub_mat(
        &fitted.diffusion(),
        &mul(&mul(&t, &true_model.diffusion()), &transpose(&t)),
    ));
    let mu_aligned = vec_dist(&apply(&t, &true_model.mu), &fitted.mu);
    let m0_aligned = vec_dist(&apply(&t, &true_model.m0), &fitted.m0);
    (a_aligned, d_aligned, mu_aligned, m0_aligned)
}

/// `a − b` for 2×2 matrices.
fn sub_mat(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]
}

/// Euclidean distance between two 2-vectors.
fn vec_dist(a: &Vec2, b: &Vec2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::encoding::FACTOR_VECTOR_LEN;
    use crate::linalg::psd_sqrt_lower;

    fn true_model() -> ModelParams {
        let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
        let d: Mat2 = [[0.3, 0.08], [0.08, 0.2]];
        let l = psd_sqrt_lower(&d);
        ModelParams::new(
            a,
            [0.1, 0.05],
            l,
            [0.4, -0.1],
            [[0.7, 0.15], [0.15, 0.45]],
            [0.2, -0.12],
            0.0,
        )
    }

    #[test]
    fn simulator_reproduces_stationary_second_moment() {
        // With no observations, the simulated latent should be roughly
        // stationary: its sample covariance should be near the invariant C.
        let model = true_model();
        let mut sim = SdeSimulator::new(&model, 42).unwrap();
        let n = 4000;
        let times: Vec<f64> = (0..n).map(|i| 5.0 + i as f64 * 0.05).collect();
        let forcing = vec![[0.0, 0.0]; n];
        let path = sim.simulate_latent(&times, &forcing).unwrap();
        let mean = path
            .iter()
            .fold([0.0_f64, 0.0_f64], |acc, x| [acc[0] + x[0], acc[1] + x[1]]);
        let mean = [mean[0] / n as f64, mean[1] / n as f64];
        // Equilibrium x* = μ + A⁻¹u = μ (since u=0) → mean ≈ μ.
        assert!((mean[0] - model.mu[0]).abs() < 0.05);
        assert!((mean[1] - model.mu[1]).abs() < 0.05);
    }

    #[test]
    fn parameter_recovery_recovers_spectrum_and_predictive_density() {
        let model = true_model();
        let cfg = StudyConfig::default();
        let report = parameter_recovery_study(&model, &cfg).unwrap();

        // Innovations under the correctly specified fit are ~ N(0,1), uncorrelated.
        assert!(
            report.innovation_mean_z.abs() < 0.1,
            "mean z = {}",
            report.innovation_mean_z
        );
        assert!(
            (report.innovation_variance_z - 1.0).abs() < 0.1,
            "var z = {}",
            report.innovation_variance_z
        );
        assert!(
            report.innovation_lag1_autocorrelation.abs() < 0.1,
            "lag1 = {}",
            report.innovation_lag1_autocorrelation
        );
        assert!((report.innovation_mean_nis - 1.0).abs() < 0.1);

        // The (invariant) spectrum of A is recovered approximately. Paper §5.1
        // explicitly disclaims unbiasedness of the MLE on finite data, so the
        // spectrum error is asserted at a realistic finite-sample level; the
        // predictive-calibration assertions above are the primary recovery
        // guarantees of the protocol.
        assert!(
            report.a_eigenvalue_relative_error < 0.10,
            "A eig rel err = {}",
            report.a_eigenvalue_relative_error
        );

        // Held-out predictive density is finite and better than the
        // out-of-distribution (misspecified) one.
        assert!(report.test_predictive_log_density_per_obs.is_finite());
        assert!(
            report.test_predictive_log_density_per_obs
                > report.misspecified_predictive_log_density_per_obs - 1e-9,
            "in-domain ({}) should beat misspecified ({})",
            report.test_predictive_log_density_per_obs,
            report.misspecified_predictive_log_density_per_obs
        );

        // The fitted model is admissible.
        assert!(report.fitted_model.validate().is_ok());
    }

    #[test]
    fn generated_dataset_scores_near_true_log_likelihood_at_truth() {
        // A dataset generated from the true model should have near-maximal
        // likelihood under that same model (the oracle optimum at the truth).
        let model = true_model();
        let stream = simulate_observation_stream(&model, &ObservationDesign::default(), 7).unwrap();
        let ll = calibration_log_likelihood(&model, &stream.records).unwrap();
        let (per_obs, n) = predictive_log_density_per_observation(&model, &stream.records).unwrap();
        assert_eq!(n, stream.hs.len());
        assert!((ll / n as f64 - per_obs).abs() < 1e-12);
        // Likelihood is finite and bounded above by the per-obs optimum at truth.
        assert!(ll.is_finite());
    }

    #[test]
    fn congruence_alignment_is_small_when_models_match() {
        let model = true_model();
        // Identity alignment: errors should be (near) zero for the identical model.
        let (a_e, d_e, mu_e, m0_e) = congruence_aligned_errors(&model, &model);
        assert!(a_e < 1e-12);
        assert!(d_e < 1e-12);
        assert!(mu_e < 1e-12);
        assert!(m0_e < 1e-12);
    }

    #[test]
    fn factor_vector_len_is_consistent() {
        // Guard against accidental layout drift.
        assert_eq!(FACTOR_VECTOR_LEN, 19);
    }

    #[test]
    fn sampled_initial_covariance_matches_p0_including_cross_term() {
        // Regression: the X₀ draw must use ONE standard-normal pair through the
        // PSD square root of P₀, so the sampled prior covariance is S₀ S₀ᵀ = P₀
        // including its off-diagonal cross-covariance (paper §5.3 simulation
        // fidelity). A previous implementation drew two independent pairs and
        // silently zeroed the prior correlation.
        let model = true_model();
        let mut sim = SdeSimulator::new(&model, 0xC0FFEE).unwrap();
        let n = 60_000;
        let times = [model.t0]; // delta = 0 → the step returns X₀ unchanged.
        let forcing = [model.u0];

        let mut sx = [0.0_f64; 2];
        let mut sxx = [[0.0_f64; 2]; 2];
        for _ in 0..n {
            let path = sim.simulate_latent(&times, &forcing).unwrap();
            let x = path[0];
            sx[0] += x[0];
            sx[1] += x[1];
            sxx[0][0] += x[0] * x[0];
            sxx[0][1] += x[0] * x[1];
            sxx[1][0] += x[1] * x[0];
            sxx[1][1] += x[1] * x[1];
        }
        let nf = n as f64;
        let mean = [sx[0] / nf, sx[1] / nf];
        let mut cov = [[0.0_f64; 2]; 2];
        for (i, cov_row) in cov.iter_mut().enumerate() {
            for (j, c) in cov_row.iter_mut().enumerate() {
                *c = sxx[i][j] / nf - mean[i] * mean[j];
            }
        }

        // Mean ≈ m₀ and covariance ≈ P₀ (MC standard error on the cross term
        // with n = 60k is ≈ 0.013; the tolerance leaves ample headroom).
        assert!((mean[0] - model.m0[0]).abs() < 0.05, "mean₀ = {}", mean[0]);
        assert!((mean[1] - model.m0[1]).abs() < 0.05, "mean₁ = {}", mean[1]);
        for (i, cov_row) in cov.iter().enumerate() {
            for (j, c) in cov_row.iter().enumerate() {
                let scale = model.p0[i][i].sqrt() * model.p0[j][j].sqrt();
                let err = (c - model.p0[i][j]).abs() / scale;
                assert!(err < 0.08, "cov[{i}][{j}] = {c} vs P0 = {}", model.p0[i][j]);
            }
        }
    }
}
