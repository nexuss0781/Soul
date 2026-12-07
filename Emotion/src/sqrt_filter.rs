//! Square-root covariance sequential state estimator (paper §6.3, §4.1–4.4).
//!
//! Paper §6.3 notes: *"A square-root covariance implementation may improve
//! conditioning but needs its own implementation and tests."*
//!
//! [`SquareRootEngine`] implements the exact Component II streaming estimator
//! in lower-triangular square-root covariance form `P = S Sᵀ` (`S₀₁ = 0`,
//! `S₀₀ ≥ 0`, `S₁₁ ≥ 0`), using fixed-size stack Givens-QR arrays:
//!
//! * **Conditioning:** `κ₂(S) = √κ₂(P)`, doubling effective precision in
//!   ill-conditioned observation regimes (`r ≪ ‖P‖`).
//! * **Exact PSD invariance:** `P = S Sᵀ ⪰ 0` holds by construction in IEEE 754
//!   arithmetic without subtraction downdates, including singular priors
//!   (`P₀ = 0` or rank-1 `P₀`) and singular diffusion (`D = 0` or rank-1 `D`).
//! * **Complexity (§7 Thm 10):** `O(1)` scalar operations and `O(1)` working
//!   memory per record, zero heap allocations.

use crate::diagnostics::{InnovationDiagnostics, NumericalDiagnostics};
use crate::engine::EngineState;
use crate::error::{Error, Result};
use crate::estimation::{ForcingSegment, Innovation};
use crate::linalg::{
    apply, dot, givens, mul, psd_sqrt_lower, require_finite_matrix, require_finite_vec, transpose,
    vec_add, vec_finite, Mat2, Vec2,
};
use crate::params::ModelParams;
use crate::records::{Reading, Record, RecordKind};
use crate::spectral::{symmetric_eigenvalues, Spectral};
use crate::state::{GaussianState, PredictiveDistribution};
use crate::tolerance::Tolerance;
use crate::transition::Transition;

/// Detailed outcome of processing a single [`Record`] in [`SquareRootEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SqrtStepOutcome {
    /// Timestamp `τ` committed by the step.
    pub tau: f64,
    /// Predicted mean `m⁻` immediately before assimilation.
    pub m_minus: Vec2,
    /// Predicted lower-triangular square-root factor `S⁻` (`P⁻ = S⁻ (S⁻)ᵀ`).
    pub s_minus: Mat2,
    /// Committed mean `m` after the record.
    pub m: Vec2,
    /// Committed lower-triangular square-root factor `S` (`P = S Sᵀ`).
    pub s_factor: Mat2,
    /// Innovation quantities when the record was `observe`.
    pub innovation: Option<Innovation>,
    /// Emitted reading `(τ, m, P)` when the record was `read`.
    pub reading: Option<Reading>,
    /// Running conditional log-likelihood after the record (Thm 7).
    pub log_likelihood: f64,
}

impl SqrtStepOutcome {
    /// Predicted covariance `P⁻ = S⁻ (S⁻)ᵀ` reconstructed from the predicted
    /// square-root factor (Eq. 12).
    pub fn predicted_covariance(&self) -> Mat2 {
        mul(&self.s_minus, &transpose(&self.s_minus))
    }

    /// Committed posterior covariance `P = S Sᵀ` reconstructed from the
    /// committed square-root factor.
    pub fn posterior_covariance(&self) -> Mat2 {
        mul(&self.s_factor, &transpose(&self.s_factor))
    }
}

/// Exact Givens-QR square-root time prediction over elapsed time `delta ≥ 0`
/// (paper §4.1, Thm 5, Eq. 12).
///
/// Propagates `(m, S)` with `P = S Sᵀ` to `(m⁻, S⁻)` such that
/// `S⁻ (S⁻)ᵀ = F_Δ P F_Δᵀ + Q_Δ`. Leaves `(m, S)` identically unchanged at
/// `Δ = 0`.
#[allow(clippy::too_many_arguments)]
pub fn sqrt_predict_step(
    m: &Vec2,
    s_factor: &Mat2,
    spec: &Spectral,
    a: &Mat2,
    mu: &Vec2,
    d: &Mat2,
    u: &Vec2,
    delta: f64,
) -> Result<(Vec2, Mat2)> {
    require_finite_vec(m, "square-root prior mean m")?;
    require_finite_matrix(s_factor, "square-root prior factor S")?;
    require_finite_vec(u, "forcing rate u")?;
    if !delta.is_finite() {
        return Err(Error::NonFinite {
            context: "square-root prediction delta",
            value: delta,
        });
    }
    if delta < 0.0 {
        return Err(Error::InvalidRecord(format!(
            "prediction elapsed time delta must be >= 0, got {delta}"
        )));
    }
    if delta == 0.0 {
        return Ok((*m, *s_factor));
    }

    let tr = Transition::from_spectral(spec, d, delta);
    let b = vec_add(&apply(a, mu), u);
    let m_minus = tr.apply_mean(m, &b);
    require_finite_vec(&m_minus, "square-root predicted mean m⁻")?;

    let fs = mul(&tr.f, s_factor);
    let sq = psd_sqrt_lower(&tr.q);

    // 4×2 pre-array W = [(F S)ᵀ; S_Qᵀ] satisfying Wᵀ W = F P Fᵀ + Q.
    let mut w: [[f64; 2]; 4] = [
        [fs[0][0], fs[1][0]],
        [fs[0][1], fs[1][1]],
        [sq[0][0], sq[1][0]],
        [sq[0][1], sq[1][1]],
    ];

    // Zero column 0 below row 0.
    for row in 1..4 {
        let (c, s, r0) = givens(w[0][0], w[row][0]);
        let top1 = c * w[0][1] + s * w[row][1];
        let bot1 = -s * w[0][1] + c * w[row][1];
        w[0][0] = r0;
        w[0][1] = top1;
        w[row][0] = 0.0;
        w[row][1] = bot1;
    }

    // Zero column 1 below row 1.
    for row in 2..4 {
        let (_, _, r1) = givens(w[1][1], w[row][1]);
        w[1][1] = r1;
        w[row][1] = 0.0;
    }

    let s_minus = [[w[0][0], 0.0], [w[0][1], w[1][1].abs()]];
    require_finite_matrix(&s_minus, "square-root predicted factor S⁻")?;
    Ok((m_minus, s_minus))
}

/// Exact Givens-QR square-root scalar observation update (Potter / QR array
/// form of paper §4.2 Thm 6, Eq. 13–16).
///
/// Forms the `3×3` pre-array `M = [[√r, 0, 0], [S⁻ᵀ h, S⁻ᵀ]]` satisfying
/// `Mᵀ M = [[s, hᵀ P⁻], [P⁻ h, P⁻]]` and triangularizes `M` with 3 orthogonal
/// Givens rotations to obtain `√s`, Kalman gain `k`, `m⁺`, and lower-triangular
/// `S⁺` with `S⁺ (S⁺)ᵀ = P⁺ ⪰ 0` without forming `P⁻` or subtracting matrices.
pub fn sqrt_assimilate(
    m_minus: &Vec2,
    s_minus: &Mat2,
    y: f64,
    h: &Vec2,
    r: f64,
) -> Result<(Vec2, Mat2, Innovation)> {
    require_finite_vec(m_minus, "square-root predicted mean m⁻")?;
    require_finite_matrix(s_minus, "square-root predicted factor S⁻")?;
    if !y.is_finite() {
        return Err(Error::InvalidRecord(
            "observation value y is not finite".into(),
        ));
    }
    require_finite_vec(h, "observation vector h")?;
    if !r.is_finite() || r <= 0.0 {
        return Err(Error::InvalidVariance { r });
    }

    let sqrt_r = r.sqrt();
    // f = (S⁻)ᵀ h; note S⁻ is lower-triangular so s_minus[0][1] == 0 in normal
    // operation, but the full transpose product handles general factors too.
    let f0 = s_minus[0][0] * h[0] + s_minus[1][0] * h[1];
    let f1 = s_minus[0][1] * h[0] + s_minus[1][1] * h[1];

    let mut arr: [[f64; 3]; 3] = [
        [sqrt_r, 0.0, 0.0],
        [f0, s_minus[0][0], s_minus[1][0]],
        [f1, s_minus[0][1], s_minus[1][1]],
    ];

    // Zero column 0 in rows 1 and 2.
    for row in 1..3 {
        let (c, s, r0) = givens(arr[0][0], arr[row][0]);
        arr[0][0] = r0;
        arr[row][0] = 0.0;
        let top1 = c * arr[0][1] + s * arr[row][1];
        let bot1 = -s * arr[0][1] + c * arr[row][1];
        arr[0][1] = top1;
        arr[row][1] = bot1;
        let top2 = c * arr[0][2] + s * arr[row][2];
        let bot2 = -s * arr[0][2] + c * arr[row][2];
        arr[0][2] = top2;
        arr[row][2] = bot2;
    }

    // Zero arr[2][1] into arr[1][1] so the bottom-right 2×2 block is upper-triangular.
    {
        let (c, s, r1) = givens(arr[1][1], arr[2][1]);
        arr[1][1] = r1;
        arr[2][1] = 0.0;
        let top = c * arr[1][2] + s * arr[2][2];
        let bot = -s * arr[1][2] + c * arr[2][2];
        arr[1][2] = top;
        arr[2][2] = bot.abs();
    }

    let sqrt_s = arr[0][0];
    let s_var = sqrt_s * sqrt_s;
    if !sqrt_s.is_finite() || sqrt_s <= 0.0 || !s_var.is_finite() || s_var <= 0.0 {
        return Err(Error::NumericalOverflow {
            context: "square-root predictive variance s".into(),
        });
    }

    let k = [arr[0][1] / sqrt_s, arr[0][2] / sqrt_s];
    require_finite_vec(&k, "square-root Kalman gain k")?;

    let predicted_mean = dot(h, m_minus);
    if !predicted_mean.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "predicted observation mean hᵀ m⁻".into(),
        });
    }
    let nu = y - predicted_mean;
    if !nu.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "innovation residual ν".into(),
        });
    }
    let z = nu / sqrt_s;
    if !z.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "standardized innovation z".into(),
        });
    }
    let nis = z * z;
    if !nis.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "normalized innovation squared".into(),
        });
    }
    let log_density = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 2.0 * sqrt_s.ln() + nis);
    if !log_density.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "square-root observation log-density ℓ".into(),
        });
    }

    let m_plus = [m_minus[0] + k[0] * nu, m_minus[1] + k[1] * nu];
    require_finite_vec(&m_plus, "square-root posterior mean m⁺")?;

    let s_plus = [[arr[1][1], 0.0], [arr[1][2], arr[2][2]]];
    require_finite_matrix(&s_plus, "square-root posterior factor S⁺")?;

    let innov = Innovation {
        predicted_mean,
        nu,
        s: s_var,
        k,
        z,
        nis,
        log_density,
    };

    Ok((m_plus, s_plus, innov))
}

/// Allocation-free streaming estimator maintaining the posterior covariance in
/// lower-triangular square-root form `P = S Sᵀ` (paper §6.3, §4, §6.1–6.2).
///
/// Supports constant-time `Clone` for counterfactual branching in downstream
/// AGI planners.
#[derive(Debug, Clone)]
pub struct SquareRootEngine {
    t: f64,
    u: Vec2,
    m: Vec2,
    s_factor: Mat2,
    log_likelihood: f64,
    spec: Spectral,
    d: Mat2,
    a: Mat2,
    mu: Vec2,
    tolerance: Tolerance,
    innov_diag: InnovationDiagnostics,
    num_diag: NumericalDiagnostics,
    last_innovation: Option<Innovation>,
}

impl SquareRootEngine {
    /// Initialize a validated square-root streaming estimator from `params`
    /// (paper §6.1, §6.3).
    pub fn new(params: ModelParams) -> Result<Self> {
        params.validate()?;
        let d = params.diffusion();
        let spec = Spectral::new(&params.a, &params.tolerance)?;
        let s0 = psd_sqrt_lower(&params.p0);
        // Mirror `Engine::new`'s covariance-health telemetry: the prior `P₀` is
        // validated once at initialization (§6.1, §6.3).
        let mut num_diag = NumericalDiagnostics::new();
        num_diag.checked_covariances = 1;
        num_diag.max_asymmetry_observed = (params.p0[0][1] - params.p0[1][0]).abs();
        num_diag.min_eigenvalue_observed = symmetric_eigenvalues(&params.p0)[1];
        Ok(SquareRootEngine {
            t: params.t0,
            u: params.u0,
            m: params.m0,
            s_factor: s0,
            log_likelihood: 0.0,
            spec,
            d,
            a: params.a,
            mu: params.mu,
            tolerance: params.tolerance,
            innov_diag: InnovationDiagnostics::new(),
            num_diag,
            last_innovation: None,
        })
    }

    /// Lower-triangular square-root covariance factor `S` (`P = S Sᵀ`).
    pub fn sqrt_covariance(&self) -> &Mat2 {
        &self.s_factor
    }

    /// Reconstructed conditional covariance `P = S Sᵀ ⪰ 0`.
    pub fn covariance(&self) -> Mat2 {
        mul(&self.s_factor, &transpose(&self.s_factor))
    }

    /// Present timestamp `t`.
    pub fn current_time(&self) -> f64 {
        self.t
    }

    /// Currently active forcing rate `u` on `[t, next)`.
    pub fn current_input(&self) -> Vec2 {
        self.u
    }

    /// Snapshot of the maintained engine state `(t, u, m, P = S Sᵀ, ℓ)`.
    pub fn state(&self) -> EngineState {
        EngineState {
            t: self.t,
            u: self.u,
            m: self.m,
            p: self.covariance(),
            log_likelihood: self.log_likelihood,
        }
    }

    /// Present conditional distribution wrapped as [`GaussianState`].
    pub fn gaussian_state(&self) -> GaussianState {
        GaussianState {
            m: self.m,
            p: self.covariance(),
        }
    }

    /// Precomputed spectral decomposition of `A`.
    pub fn spectral(&self) -> &Spectral {
        &self.spec
    }

    /// Declared numerical tolerance policy (§6.3).
    pub fn tolerance(&self) -> &Tolerance {
        &self.tolerance
    }

    /// Diffusion covariance `D = L Lᵀ`.
    pub fn diffusion(&self) -> &Mat2 {
        &self.d
    }

    /// Drift matrix `A`.
    pub fn drift(&self) -> &Mat2 {
        &self.a
    }

    /// Drift center `μ`.
    pub fn drift_center(&self) -> &Vec2 {
        &self.mu
    }

    /// Constant-size `O(1)` streaming innovation diagnostics (§4.3 Thm 7).
    pub fn innovation_diagnostics(&self) -> &InnovationDiagnostics {
        &self.innov_diag
    }

    /// Numerical covariance-health counters (§6.3), updated on every committed
    /// record exactly as [`crate::Engine::numerical_diagnostics`] does.
    pub fn numerical_diagnostics(&self) -> &NumericalDiagnostics {
        &self.num_diag
    }

    /// Most recently assimilated [`Innovation`], if any.
    pub fn last_innovation(&self) -> Option<Innovation> {
        self.last_innovation
    }

    /// Number of assimilated `observe` records.
    pub fn observation_count(&self) -> u64 {
        self.innov_diag.count()
    }

    /// Process one [`Record`] with full §6.1–6.2 transaction semantics,
    /// returning `Ok(Some(reading))` on `read` and `Ok(None)` otherwise.
    pub fn process(&mut self, record: Record) -> Result<Option<Reading>> {
        Ok(self.process_detailed(record)?.reading)
    }

    /// Process one [`Record`] atomically and return the full step telemetry
    /// [`SqrtStepOutcome`]. On `Err`, engine state is guaranteed unchanged.
    pub fn process_detailed(&mut self, record: Record) -> Result<SqrtStepOutcome> {
        record.validate_payload()?;
        if record.tau < self.t {
            return Err(Error::TimestampRegression {
                tau: record.tau,
                current: self.t,
            });
        }

        let delta = record.tau - self.t;
        let (m_minus, s_minus) = sqrt_predict_step(
            &self.m,
            &self.s_factor,
            &self.spec,
            &self.a,
            &self.mu,
            &self.d,
            &self.u,
            delta,
        )?;

        let mut m_c = m_minus;
        let mut s_c = s_minus;
        let mut ll_c = self.log_likelihood;
        let mut u_c = self.u;
        let mut step_innov = None;

        if let RecordKind::Observe { y, h, r } = record.kind {
            let (m_plus, s_plus, innov) = sqrt_assimilate(&m_c, &s_c, y, &h, r)?;
            ll_c += innov.log_density;
            m_c = m_plus;
            s_c = s_plus;
            step_innov = Some(innov);
        }

        if let RecordKind::SetInput(u_new) = record.kind {
            u_c = u_new;
        }

        if !ll_c.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "square-root running log-likelihood".into(),
            });
        }
        let p_c = mul(&s_c, &transpose(&s_c));
        require_finite_matrix(&p_c, "square-root reconstructed covariance")?;
        if !self.tolerance.is_symmetric(&p_c) || !self.tolerance.is_positive_semidefinite(&p_c) {
            return Err(Error::CovarianceNotPsd {
                context: "square-root covariance after record".into(),
            });
        }

        // Record covariance-health telemetry on the staged commit (§6.3); the
        // square-root form constructs `P = S Sᵀ ⪰ 0` exactly, so the counters
        // only ever observe already-valid covariances.
        self.num_diag.checked_covariances += 1;
        let asym = (p_c[0][1] - p_c[1][0]).abs();
        self.num_diag.max_asymmetry_observed = self.num_diag.max_asymmetry_observed.max(asym);
        let lam = symmetric_eigenvalues(&p_c);
        self.num_diag.min_eigenvalue_observed = self.num_diag.min_eigenvalue_observed.min(lam[1]);

        // Atomic commit.
        self.t = record.tau;
        self.u = u_c;
        self.m = m_c;
        self.s_factor = s_c;
        self.log_likelihood = ll_c;
        if let Some(ref innov) = step_innov {
            self.innov_diag.record(innov);
            self.last_innovation = Some(*innov);
        }

        let reading = if record.kind == RecordKind::Read {
            Some(Reading {
                tau: self.t,
                m: m_c,
                p: p_c,
            })
        } else {
            None
        };

        Ok(SqrtStepOutcome {
            tau: self.t,
            m_minus,
            s_minus,
            m: m_c,
            s_factor: s_c,
            innovation: step_innov,
            reading,
            log_likelihood: ll_c,
        })
    }

    /// Assimilate a slice of simultaneous independent scalar observations at
    /// timestamp `tau` in an **all-or-nothing** transaction (paper §2.2, §4.2,
    /// §6.1). Semantics mirror [`crate::Engine::process_simultaneous_observations`].
    ///
    /// If `observations` is empty, advances the state to `tau` with no
    /// measurement update. If any element fails validation or numerical checks,
    /// the entire call rolls back leaving the engine untouched.
    pub fn process_simultaneous_observations(
        &mut self,
        tau: f64,
        observations: &[crate::engine::ScalarObservation],
    ) -> Result<()> {
        let frame = crate::engine::TimestampFrame::new(tau, observations, None, false);
        self.process_frame(frame)?;
        Ok(())
    }

    /// Execute a [`crate::engine::TimestampFrame`] at `frame.tau` in the
    /// canonical §2.1 Definition 1 order
    /// (`propagate -> observations -> set_input -> read`) as a single
    /// all-or-nothing transaction (§6.1). Semantics mirror
    /// [`crate::Engine::process_frame`].
    pub fn process_frame(
        &mut self,
        frame: crate::engine::TimestampFrame<'_>,
    ) -> Result<Option<Reading>> {
        if !frame.tau.is_finite() {
            return Err(Error::InvalidRecord("frame timestamp is not finite".into()));
        }
        if frame.tau < self.t {
            return Err(Error::TimestampRegression {
                tau: frame.tau,
                current: self.t,
            });
        }

        let mut staged = self.clone();
        let mut did_step_to_tau = false;

        for obs in frame.observations {
            staged.process_detailed(Record::observe(frame.tau, obs.y, obs.h, obs.r))?;
            did_step_to_tau = true;
        }

        if let Some(u_new) = frame.next_input {
            staged.process_detailed(Record::set_input(frame.tau, u_new))?;
            did_step_to_tau = true;
        }

        let reading = if frame.emit_read {
            staged.process(Record::read(frame.tau))?
        } else {
            if !did_step_to_tau {
                // Frame at `tau` with no observations, no input change, and
                // `emit_read == false`: still propagate to `tau`.
                staged.process(Record::read(frame.tau))?;
            }
            None
        };

        *self = staged;
        Ok(reading)
    }

    /// Process an ordered slice of [`Record`]s as a single all-or-nothing
    /// transaction, returning the last emitted [`Reading`] (if any). If any
    /// record fails, the engine remains in its exact state prior to the call
    /// (§6.1). Semantics mirror [`crate::Engine::process_batch_atomic`].
    pub fn process_batch_atomic(&mut self, records: &[Record]) -> Result<Option<Reading>> {
        let mut staged = self.clone();
        let mut last_reading = None;
        for &rec in records {
            if let Some(r) = staged.process(rec)? {
                last_reading = Some(r);
            }
        }
        *self = staged;
        Ok(last_reading)
    }

    /// Process a scheduled scalar measurement slot at `tau` whose observation
    /// `y` may be absent (`None`) under a predictable missingness mechanism
    /// (paper §2.2, §4.1, §4.3). Semantics mirror
    /// [`crate::Engine::process_optional_observation`]: an absent observation
    /// propagates to `tau` with no measurement update and no log-likelihood
    /// increment.
    pub fn process_optional_observation(
        &mut self,
        tau: f64,
        y: Option<f64>,
        h: Vec2,
        r: f64,
    ) -> Result<Option<Innovation>> {
        if !tau.is_finite() {
            return Err(Error::InvalidRecord(
                "record timestamp is not finite".into(),
            ));
        }
        if !vec_finite(&h) {
            return Err(Error::InvalidRecord(
                "observation vector h contains non-finite entries".into(),
            ));
        }
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }
        match y {
            Some(val) => {
                let out = self.process_detailed(Record::observe(tau, val, h, r))?;
                Ok(out.innovation)
            }
            None => {
                self.process_detailed(Record::read(tau))?;
                Ok(None)
            }
        }
    }

    /// Read-only prediction to `tau ≥ t` under specified future forcing
    /// `u_next` (paper §4.4).
    pub fn predict(&self, tau: f64, u_next: Vec2) -> Result<(Vec2, Mat2)> {
        if !tau.is_finite() {
            return Err(Error::InvalidRecord(
                "prediction timestamp is not finite".into(),
            ));
        }
        if tau < self.t {
            return Err(Error::TimestampRegression {
                tau,
                current: self.t,
            });
        }
        if !vec_finite(&u_next) {
            return Err(Error::InvalidRecord(
                "prediction forcing contains non-finite entries".into(),
            ));
        }
        let (m, s) = sqrt_predict_step(
            &self.m,
            &self.s_factor,
            &self.spec,
            &self.a,
            &self.mu,
            &self.d,
            &u_next,
            tau - self.t,
        )?;
        let p = mul(&s, &transpose(&s));
        require_finite_matrix(&p, "square-root predicted covariance")?;
        Ok((m, p))
    }

    /// Read-only prediction to `tau ≥ t` holding the currently installed
    /// forcing `self.u` constant on `[t, tau)`.
    pub fn predict_holding_input(&self, tau: f64) -> Result<(Vec2, Mat2)> {
        self.predict(tau, self.u)
    }

    /// Read-only prediction to `tau ≥ t` under `u_next`, returned as a
    /// validated [`GaussianState`] (§4.4).
    pub fn predict_state(&self, tau: f64, u_next: Vec2) -> Result<GaussianState> {
        let (m, p) = self.predict(tau, u_next)?;
        Ok(GaussianState { m, p })
    }

    /// Read-only multi-interval prediction across a piecewise-constant forcing
    /// schedule without mutating estimator state (§4.4).
    pub fn predict_schedule(&self, segments: &[ForcingSegment]) -> Result<GaussianState> {
        let mut cur_m = self.m;
        let mut cur_s = self.s_factor;
        for seg in segments {
            let (nm, ns) = sqrt_predict_step(
                &cur_m,
                &cur_s,
                &self.spec,
                &self.a,
                &self.mu,
                &self.d,
                &seg.u,
                seg.duration,
            )?;
            cur_m = nm;
            cur_s = ns;
        }
        let p = mul(&cur_s, &transpose(&cur_s));
        GaussianState::new(cur_m, p, &self.tolerance)
    }

    /// One-step predictive observation distribution at the current processed
    /// timestamp `t` (§4.4).
    pub fn predictive_at_current(&self, h: Vec2, r: f64) -> Result<PredictiveDistribution> {
        let p = self.covariance();
        PredictiveDistribution::from_state(&self.m, &p, &h, r)
    }

    /// Validated [`PredictiveDistribution`] `N(hᵀ m⁻, hᵀ P⁻ h + r)` of a
    /// declared future measurement at timestamp `tau ≥ t` under forcing
    /// `u_next` (§4.4).
    pub fn predictive_distribution(
        &self,
        tau: f64,
        u_next: Vec2,
        h: Vec2,
        r: f64,
    ) -> Result<PredictiveDistribution> {
        require_finite_vec(&h, "predictive measurement vector h")?;
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }
        let (m, p) = self.predict(tau, u_next)?;
        PredictiveDistribution::from_state(&m, &p, &h, r)
    }

    /// One-step predictive observation parameters `(hᵀ m⁻, hᵀ P⁻ h + r)` at
    /// timestamp `tau ≥ t` under forcing `u_next` (§4.4).
    pub fn predictive_measurement(
        &self,
        tau: f64,
        u_next: Vec2,
        h: Vec2,
        r: f64,
    ) -> Result<(f64, f64)> {
        require_finite_vec(&h, "predictive measurement vector h")?;
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }
        let (m, p) = self.predict(tau, u_next)?;
        let dist = PredictiveDistribution::from_state(&m, &p, &h, r)?;
        Ok((dist.mean, dist.variance))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::cholesky_spd;

    #[test]
    fn sqrt_engine_matches_worked_instance_to_machine_precision() {
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let d = [[0.3, 0.08], [0.08, 0.2]];
        let l = cholesky_spd(&d).unwrap();
        let params = ModelParams::new(
            a,
            [0.1, 0.05],
            l,
            [0.4, -0.1],
            [[0.7, 0.15], [0.15, 0.45]],
            [0.2, -0.12],
            0.0,
        );
        let mut sq = SquareRootEngine::new(params).unwrap();
        let mut joseph = crate::Engine::new(params).unwrap();

        let out = sq
            .process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
            .unwrap();
        joseph
            .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
            .unwrap();

        let s_sq = sq.state();
        let s_jo = joseph.state();
        for (a, b) in s_sq.m.iter().zip(s_jo.m.iter()) {
            assert!((a - b).abs() < 1e-15);
        }
        for (ra, rb) in s_sq.p.iter().zip(s_jo.p.iter()) {
            for (a, b) in ra.iter().zip(rb.iter()) {
                assert!((a - b).abs() < 1e-15);
            }
        }
        assert!((s_sq.log_likelihood - s_jo.log_likelihood).abs() < 1e-15);
        assert!(out.innovation.is_some());
    }
}
