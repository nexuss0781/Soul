//! The transactional streaming state-estimation engine
//! (paper §4.1–4.4, §6.1–6.3, §7).
//!
//! The engine maintains the constant-size state `(t, u, m, P, ℓ)` together
//! with the fixed parameters, their precomputed spectral decomposition, and
//! constant-size streaming innovation and numerical health accumulators
//! (§4.3, §6.1, §6.3). Each record executes the exact loop of §6.2:
//!
//! ```text
//! for each record (tau, kind, payload) in nondecreasing timestamp order:
//!     validate complete record and tau >= t
//!     compute F, G, Q for Delta = tau - t using (8)
//!     m_candidate = F m + G (A mu + u)
//!     P_candidate = F P F^T + Q
//!     if kind == observe:  assimilate (y, h, r), add its log density
//!     if kind == set_input: u applies after tau
//!     check finite values and covariance validity to declared tolerance
//!     atomically commit
//!     if kind == read: emit (tau, m, P)
//! ```
//!
//! **Transaction semantics (§6.1):** a rejected record or rejected multi-record
//! frame leaves the engine completely unchanged; partial updates never occur.
//! Numerical overflow or a failed covariance check is a reported failure, not a
//! fabricated result.
//!
//! **Complexity (§7 Thm 10):** every single-record operation executes a
//! constant number of scalar operations on stack arrays of dimension two — zero
//! heap allocations and no loops over history — achieving `Θ(n)` total work
//! and `O(1)` working memory for `n` records.

use crate::diagnostics::{InnovationDiagnostics, NumericalDiagnostics, check_engine_covariance};
use crate::error::{Error, Result};
use crate::estimation::{
    ForcingSegment, Innovation, assimilate, predict_piecewise, predict_step,
    predictive_measurement as predictive_of,
};
use crate::linalg::{Mat2, Vec2, require_finite_matrix, require_finite_vec, vec_finite};
use crate::params::ModelParams;
use crate::records::{Reading, Record, RecordKind};
use crate::spectral::Spectral;
use crate::state::{GaussianState, PredictiveDistribution};
use crate::tolerance::Tolerance;

/// A snapshot of the maintained engine state (paper §6.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineState {
    /// Present processed timestamp `t`.
    pub t: f64,
    /// Forcing rate `u` in effect on `[t, next)`.
    pub u: Vec2,
    /// Conditional mean `m = E[X_t | H]`.
    pub m: Vec2,
    /// Conditional covariance `P = Cov(X_t | H)`.
    pub p: Mat2,
    /// Running conditional log-likelihood of observed records (Thm 7).
    pub log_likelihood: f64,
}

impl EngineState {
    /// View the conditional moments `(m, P)` as a [`GaussianState`].
    pub fn gaussian_state(&self) -> GaussianState {
        GaussianState {
            m: self.m,
            p: self.p,
        }
    }
}

/// Complete telemetry emitted by [`Engine::process_detailed`] for one record
/// (paper §4.1–4.4, §6.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepOutcome {
    /// Committed timestamp `τ`.
    pub tau: f64,
    /// Predicted mean `m⁻` immediately before any assimilation at `τ` (Eq. 12).
    pub m_minus: Vec2,
    /// Predicted covariance `P⁻` immediately before any assimilation at `τ`
    /// (Eq. 12).
    pub p_minus: Mat2,
    /// Committed posterior mean `m` after the record.
    pub m: Vec2,
    /// Committed posterior covariance `P` after the record.
    pub p: Mat2,
    /// Pre-assimilation [`Innovation`] when the record was `observe` (§4.2–4.3).
    pub innovation: Option<Innovation>,
    /// Emitted [`Reading`] when the record was `read` (§4.4, §6.2).
    pub reading: Option<Reading>,
    /// Cumulative conditional log-likelihood after the record (Thm 7).
    pub log_likelihood: f64,
}

/// One conditionally independent scalar observation `(y, h, r)` within a
/// simultaneous multi-channel frame at a shared timestamp (paper §2.2, §4.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarObservation {
    /// Observed scalar value `y`.
    pub y: f64,
    /// Known measurement vector `h ∈ ℝ²`.
    pub h: Vec2,
    /// Known strictly positive noise variance `r > 0`.
    pub r: f64,
}

impl ScalarObservation {
    /// Construct a scalar observation `(y, h, r)`.
    pub const fn new(y: f64, h: Vec2, r: f64) -> Self {
        ScalarObservation { y, h, r }
    }
}

/// Structured event bundle at a single timestamp `tau` enforcing the canonical
/// intra-timestamp ordering of paper §2.1 Definition 1:
///
/// 1. Propagate `(m, P)` from `t` to `tau` under the preceding forcing;
/// 2. Assimilate all `observations` sequentially at `Δ = 0`;
/// 3. Install `next_input` (if `Some`) for the half-open interval after `tau`;
/// 4. Emit `(tau, m, P)` when `emit_read` is `true`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimestampFrame<'a> {
    /// Timestamp `τ ≥ t` of the frame.
    pub tau: f64,
    /// Independent scalar observations at `τ` (may be empty).
    pub observations: &'a [ScalarObservation],
    /// Optional new forcing rate `u` taking effect strictly after `τ`.
    pub next_input: Option<Vec2>,
    /// Whether to emit the updated [`Reading`] at the end of the frame.
    pub emit_read: bool,
}

impl<'a> TimestampFrame<'a> {
    /// Construct a frame at `tau`.
    pub const fn new(
        tau: f64,
        observations: &'a [ScalarObservation],
        next_input: Option<Vec2>,
        emit_read: bool,
    ) -> Self {
        TimestampFrame {
            tau,
            observations,
            next_input,
            emit_read,
        }
    }
}

/// The production streaming engine for Component I + Component II sequential
/// state estimation.
///
/// Implements `Clone` in constant stack space (`O(1)`, zero heap allocation)
/// so downstream AGI planners and world models can fork counterfactual state
/// trajectories without mutating the primary stream.
#[derive(Debug, Clone)]
pub struct Engine {
    t: f64,
    u: Vec2,
    m: Vec2,
    p: Mat2,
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

impl Engine {
    /// Initialize a validated engine from a parameter set (paper §6.1).
    ///
    /// Validates `θ = (A, μ, L, m₀, P₀, u₀, t₀)`, precomputes the spectral
    /// decomposition of `A`, checks and sanitizes any sub-tolerance singular
    /// boundary rounding on `P₀`, and installs the prior as the initial state.
    /// Returns an error — and no engine — when any constraint is violated.
    pub fn new(params: ModelParams) -> Result<Self> {
        params.validate()?;
        let d = params.diffusion();
        let spec = Spectral::new(&params.a, &params.tolerance)?;
        let mut num_diag = NumericalDiagnostics::new();
        let p0 = check_engine_covariance(
            &params.p0,
            &params.tolerance,
            "initial prior covariance P0",
            &mut num_diag,
        )?;
        Ok(Engine {
            t: params.t0,
            u: params.u0,
            m: params.m0,
            p: p0,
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

    /// Re-initialize an engine from validated parameters **and** an explicit
    /// maintained state, so a checkpointed engine resumes exactly instead of
    /// restarting from the prior.
    ///
    /// This is the restore half of [`Engine::state`]: the parameters supply the
    /// fixed `(A, μ, L)` and the tolerance policy, while `state` supplies the
    /// whole transactional tuple `(t, u, m, P, ℓ)`. The state is validated
    /// exactly like a processed record would be — finite values, `P` positive
    /// definite to the declared tolerance — so a corrupted snapshot is a
    /// reported failure rather than a fabricated posterior.
    ///
    /// # Errors
    ///
    /// [`Error`] if `params` is inadmissible or `state` is not a valid engine
    /// state for those parameters (non-finite entries, a covariance that fails
    /// the SPD check, or a non-finite log-likelihood).
    pub fn with_state(params: ModelParams, state: EngineState) -> Result<Self> {
        params.validate()?;
        let d = params.diffusion();
        let spec = Spectral::new(&params.a, &params.tolerance)?;
        let mut num_diag = NumericalDiagnostics::new();
        let p = check_engine_covariance(
            &state.p,
            &params.tolerance,
            "restored covariance P",
            &mut num_diag,
        )?;
        require_finite_vec(&state.u, "restored input u")?;
        require_finite_vec(&state.m, "restored mean m")?;
        if !state.t.is_finite() {
            return Err(Error::NonFinite {
                context: "restored state t",
                value: state.t,
            });
        }
        if !state.log_likelihood.is_finite() {
            return Err(Error::NonFinite {
                context: "restored state log-likelihood",
                value: state.log_likelihood,
            });
        }
        if state.t < params.t0 {
            // The maintained clock can never run before the declared initial
            // instant; refusing keeps `predict` monotone after the restore.
            return Err(Error::NonFinite {
                context: "restored state t precedes t0",
                value: state.t,
            });
        }
        Ok(Engine {
            t: state.t,
            u: state.u,
            m: state.m,
            p,
            log_likelihood: state.log_likelihood,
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

    /// The fixed spectral decomposition of `A` (diagnostics).
    pub fn spectral(&self) -> &Spectral {
        &self.spec
    }

    /// The fixed diffusion covariance `D = L Lᵀ` (diagnostics).
    pub fn diffusion(&self) -> &Mat2 {
        &self.d
    }

    /// The fixed drift matrix `A` (diagnostics).
    pub fn drift(&self) -> &Mat2 {
        &self.a
    }

    /// The fixed drift center `μ` (diagnostics).
    pub fn drift_center(&self) -> &Vec2 {
        &self.mu
    }

    /// The declared numerical tolerance policy (§6.3).
    pub fn tolerance(&self) -> &Tolerance {
        &self.tolerance
    }

    /// Present timestamp `t`.
    pub fn current_time(&self) -> f64 {
        self.t
    }

    /// Currently active forcing rate `u` on `[t, next)`.
    pub fn current_input(&self) -> Vec2 {
        self.u
    }

    /// Snapshot of the maintained state `(t, u, m, P, ℓ)`.
    pub fn state(&self) -> EngineState {
        EngineState {
            t: self.t,
            u: self.u,
            m: self.m,
            p: self.p,
            log_likelihood: self.log_likelihood,
        }
    }

    /// Present conditional state distribution `X_t | H ~ N(m, P)` (§4, §4.4).
    pub fn gaussian_state(&self) -> GaussianState {
        GaussianState {
            m: self.m,
            p: self.p,
        }
    }

    /// Number of assimilated scalar `observe` records so far.
    pub fn observation_count(&self) -> u64 {
        self.innov_diag.count()
    }

    /// Constant-memory `O(1)` streaming innovation diagnostics (§4.3 Thm 7).
    pub fn innovation_diagnostics(&self) -> &InnovationDiagnostics {
        &self.innov_diag
    }

    /// Numerical covariance-health counters and recorded sub-tolerance
    /// boundary corrections (§6.3).
    pub fn numerical_diagnostics(&self) -> &NumericalDiagnostics {
        &self.num_diag
    }

    /// Most recently assimilated [`Innovation`], if at least one `observe`
    /// record has been processed.
    pub fn last_innovation(&self) -> Option<Innovation> {
        self.last_innovation
    }

    /// Process one record, executing the §6.2 loop with transaction semantics.
    ///
    /// Returns `Ok(Some(reading))` for a `read` record (the emitted
    /// `(tau, m, P)`), `Ok(None)` for `set_input`/`observe` records. On
    /// `Err` the engine state is guaranteed unchanged.
    #[inline]
    pub fn process(&mut self, record: Record) -> Result<Option<Reading>> {
        Ok(self.process_detailed(record)?.reading)
    }

    /// Process one record atomically and return full Component II telemetry
    /// ([`StepOutcome`], including `(m⁻, P⁻)` and [`Innovation`] on `observe`).
    ///
    /// On `Err`, every field of the engine (including diagnostic counters) is
    /// guaranteed unchanged (§6.1).
    pub fn process_detailed(&mut self, record: Record) -> Result<StepOutcome> {
        // §6.1: validate complete record and tau >= t.
        record.validate_payload()?;
        if record.tau < self.t {
            return Err(Error::TimestampRegression {
                tau: record.tau,
                current: self.t,
            });
        }

        // §4.1 & §6.2: exact Gaussian prediction over Delta = tau - t.
        let delta = record.tau - self.t;
        let pred = predict_step(
            &self.m, &self.p, &self.spec, &self.a, &self.mu, &self.d, &self.u, delta,
        )?;
        let m_minus = pred.m_minus;
        let p_minus = pred.p_minus;

        let mut m_c = m_minus;
        let mut p_c = p_minus;
        let mut ll_c = self.log_likelihood;
        let mut u_c = self.u;
        let mut step_innov = None;

        // §4.2–4.3: assimilate scalar observation in Joseph form and accumulate ℓ.
        if let RecordKind::Observe { y, h, r } = record.kind {
            // Stage covariance check on P⁻ if delta > 0 so singular boundary
            // drift never enters Innovation::new.
            let mut tmp_diag = self.num_diag;
            p_c = check_engine_covariance(
                &p_c,
                &self.tolerance,
                "predicted covariance before observation",
                &mut tmp_diag,
            )?;
            let innov = Innovation::new(&m_c, &p_c, y, &h, r)?;
            ll_c += innov.log_density;
            (m_c, p_c) = assimilate(&m_c, &p_c, &innov, &h, r);
            step_innov = Some(innov);
        }

        // §2.1 Def. 1 & §6.2: forcing change applies strictly after tau.
        if let RecordKind::SetInput(u_new) = record.kind {
            u_c = u_new;
        }

        // §6.1 & §6.3: check finite values and covariance validity to declared
        // tolerance before any commit. Stage diagnostics so failures roll back.
        require_finite_vec(&m_c, "propagated mean")?;
        if !ll_c.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "running log likelihood".into(),
            });
        }
        let mut next_num_diag = self.num_diag;
        let checked_p = check_engine_covariance(
            &p_c,
            &self.tolerance,
            "state covariance after record",
            &mut next_num_diag,
        )?;

        // Atomic commit: only now does any state or diagnostic change take effect.
        self.t = record.tau;
        self.u = u_c;
        self.m = m_c;
        self.p = checked_p;
        self.log_likelihood = ll_c;
        self.num_diag = next_num_diag;
        if let Some(ref innov) = step_innov {
            self.innov_diag.record(innov);
            self.last_innovation = Some(*innov);
        }

        let reading = if record.kind == RecordKind::Read {
            Some(Reading {
                tau: self.t,
                m: self.m,
                p: self.p,
            })
        } else {
            None
        };

        Ok(StepOutcome {
            tau: self.t,
            m_minus,
            p_minus,
            m: self.m,
            p: self.p,
            innovation: step_innov,
            reading,
            log_likelihood: self.log_likelihood,
        })
    }

    /// Process a scheduled scalar measurement slot at `tau` whose observation
    /// `y` may be absent (`None`) under a predictable missingness mechanism
    /// (paper §2.2, §4.1, §4.3, §5.3).
    ///
    /// Validates `tau`, `h`, and `r > 0` regardless of whether `y` is present:
    /// * When `y` is `Some(val)`, assimilates `(val, h, r)` and returns
    ///   `Ok(Some(innovation))`.
    /// * When `y` is `None`, propagates `(m, P)` to `tau` via Theorem 5 with
    ///   **no** measurement update and **no** log-likelihood increment (§4.1),
    ///   returning `Ok(None)`.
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

    /// Assimilate a slice of simultaneous independent scalar observations at
    /// timestamp `tau` in an **all-or-nothing** transaction (paper §2.2, §4.2,
    /// §6.1).
    ///
    /// If `observations` is empty, advances the state to `tau` with no
    /// measurement update. If any element fails validation or numerical checks,
    /// the entire call rolls back leaving the engine untouched.
    pub fn process_simultaneous_observations(
        &mut self,
        tau: f64,
        observations: &[ScalarObservation],
    ) -> Result<()> {
        let frame = TimestampFrame::new(tau, observations, None, false);
        self.process_frame(frame)?;
        Ok(())
    }

    /// Execute a [`TimestampFrame`] at `frame.tau` in the canonical §2.1
    /// Definition 1 order (`propagate -> observations -> set_input -> read`)
    /// as a single all-or-nothing transaction.
    pub fn process_frame(&mut self, frame: TimestampFrame<'_>) -> Result<Option<Reading>> {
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
    /// transaction, returning the last emitted [`Reading`] (if any).
    ///
    /// If any record in `records` fails, the engine remains in its exact state
    /// prior to the call (§6.1).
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

    /// Read-only one-step prediction to a later time `tau ≥ t` under a
    /// specified future forcing `u_next` (paper §4.1 Thm 5, §4.4).
    ///
    /// Returns `(m⁻, P⁻)` of Eq. 12 without mutating engine state.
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

        let delta = tau - self.t;
        let pred = predict_step(
            &self.m, &self.p, &self.spec, &self.a, &self.mu, &self.d, &u_next, delta,
        )?;
        require_finite_matrix(&pred.p_minus, "predicted covariance")?;
        if !self.tolerance.is_symmetric(&pred.p_minus)
            || !self.tolerance.is_positive_semidefinite(&pred.p_minus)
        {
            return Err(Error::CovarianceNotPsd {
                context: "predicted covariance".into(),
            });
        }
        Ok((pred.m_minus, pred.p_minus))
    }

    /// Read-only prediction to `tau ≥ t` holding the currently active forcing
    /// `self.u` constant over `[t, tau)` (§4.1, §4.4).
    pub fn predict_holding_input(&self, tau: f64) -> Result<(Vec2, Mat2)> {
        self.predict(tau, self.u)
    }

    /// Read-only prediction to `tau ≥ t` under `u_next`, returned as a
    /// validated [`GaussianState`] (§4.4).
    pub fn predict_state(&self, tau: f64, u_next: Vec2) -> Result<GaussianState> {
        let (m, p) = self.predict(tau, u_next)?;
        Ok(GaussianState { m, p })
    }

    /// Read-only multi-interval prediction across a piecewise-constant future
    /// forcing schedule without mutating engine state (§2.1 Def. 1, §3.3
    /// Thm 3, §4.1 Thm 5, §4.4).
    pub fn predict_schedule(&self, segments: &[ForcingSegment]) -> Result<GaussianState> {
        predict_piecewise(
            &self.m,
            &self.p,
            &self.spec,
            &self.a,
            &self.mu,
            &self.d,
            segments,
            &self.tolerance,
        )
    }

    /// One-step predictive observation distribution `N(hᵀ m, hᵀ P h + r)` for
    /// a declared measurement `(h, r)` at the **present** processed timestamp
    /// `t` (paper §4.4).
    pub fn predictive_at_current(&self, h: Vec2, r: f64) -> Result<PredictiveDistribution> {
        if !vec_finite(&h) {
            return Err(Error::InvalidRecord(
                "predictive measurement vector contains non-finite entries".into(),
            ));
        }
        PredictiveDistribution::from_state(&self.m, &self.p, &h, r)
    }

    /// Validated [`PredictiveDistribution`] `N(hᵀ m⁻, hᵀ P⁻ h + r)` of a
    /// declared future measurement at timestamp `tau ≥ t` under forcing
    /// `u_next` (paper §4.4).
    pub fn predictive_distribution(
        &self,
        tau: f64,
        u_next: Vec2,
        h: Vec2,
        r: f64,
    ) -> Result<PredictiveDistribution> {
        if !vec_finite(&h) {
            return Err(Error::InvalidRecord(
                "predictive measurement vector contains non-finite entries".into(),
            ));
        }
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }
        let (m, p) = self.predict(tau, u_next)?;
        PredictiveDistribution::from_state(&m, &p, &h, r)
    }

    /// One-step predictive parameters `(hᵀ m⁻, hᵀ P⁻ h + r)` of a declared
    /// future measurement at timestamp `tau` under forcing `u_next`
    /// (paper §4.4).
    pub fn predictive_measurement(
        &self,
        tau: f64,
        u_next: Vec2,
        h: Vec2,
        r: f64,
    ) -> Result<(f64, f64)> {
        if !vec_finite(&h) {
            return Err(Error::InvalidRecord(
                "predictive measurement vector contains non-finite entries".into(),
            ));
        }
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidVariance { r });
        }
        let (m, p) = self.predict(tau, u_next)?;
        Ok(predictive_of(&m, &p, &h, r))
    }
}
