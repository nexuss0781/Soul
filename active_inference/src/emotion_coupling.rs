//! Cross-connecting the discrete C6 emotion engine to the shipped continuous `emotion_engine`.
//!
//! [`crate::affect`] develops the *discrete* affective component (valence = expected precision)
//! in isolation, exactly as the brief requires. The repository also ships a sophisticated,
//! verified **continuous-state** emotion engine — the `emotion_engine` crate (Hesp-style
//! label-free affective dynamics: an exact Kalman-filtered SDE latent `X_t ∈ ℝ²`). This module
//! is the **cross-connect**: it wires the two subsystems into one closed affective loop.
//!
//! # The bidirectional coupling
//!
//! * **Top-down (discrete → continuous).** The active-inference **valence**
//!   `v = ln γ̄` is fed into the continuous engine both as a *forcing* rate
//!   `u = [gain · v, 0]` and as the scalar *measurement* `Y = v` (affective interoception).
//!   The continuous substrate therefore tracks the agent's own confidence as a smooth 2-D
//!   affective state.
//! * **Bottom-up (continuous → discrete).** The continuous engine's posterior mean `m` and
//!   covariance `P` give its **felt precision** of the valence coordinate as `1 / √P₀₀`. That
//!   felt precision is read back as the discrete **inferred precision** `γ̂` for the *next*
//!   step's affective charge. A confident continuous read (small `P₀₀`) ⇒ large `γ̂` ⇒ (by the
//!   Sign Lemma) `AC < 0` ⇒ valence rises.
//!
//! The result is a genuine two-way bridge: the motive engine's planning confidence drives the
//! continuous affect, and the continuous affect's felt confidence feeds back into the motive
//! engine's action commitment.

use emotion_engine::{Engine as ContinuousEngine, Mat2, ModelParams, Record, Vec2};

use crate::affect::{Affect, AffectError, AffectResult};

/// Result alias for the C6 cross-connect.
pub type CouplingResult<T> = Result<T, CouplingError>;

/// Exhaustive error type for the C6 emotion cross-connect.
#[derive(Debug)]
pub enum CouplingError {
    /// A failure in the discrete [`Affect`] (e.g. non-finite precision).
    Affect(AffectError),
    /// An invalid [`CouplingConfig`] value (must be finite and positive where required).
    Config(&'static str),
    /// A failure surfaced by the continuous `emotion_engine` crate (e.g. an inadmissible
    /// parameter set or a non-finite record).
    Emotion(String),
}

impl std::fmt::Display for CouplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Affect(err) => write!(f, "emotion cross-connect: {err}"),
            Self::Config(reason) => write!(f, "emotion cross-connect: invalid config: {reason}"),
            Self::Emotion(reason) => write!(f, "emotion cross-connect: {reason}"),
        }
    }
}

impl std::error::Error for CouplingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Affect(err) => Some(err),
            _ => None,
        }
    }
}

impl From<AffectError> for CouplingError {
    fn from(err: AffectError) -> Self {
        Self::Affect(err)
    }
}

impl From<emotion_engine::Error> for CouplingError {
    fn from(err: emotion_engine::Error) -> Self {
        Self::Emotion(format!("{err:?}"))
    }
}

/// Configuration for the emotion cross-connect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingConfig {
    /// Time step advanced on the continuous engine each [`EmotionCoupling::step`].
    pub dt: f64,
    /// Gain mapping valence to the continuous forcing rate `u = [gain · v, 0]`.
    pub valence_gain: f64,
    /// Scalar measurement noise `r > 0` on the valence observation `Y = v`.
    pub measurement_noise: f64,
    /// Multiplier turning the continuous felt precision `1 / √P₀₀` into `γ̂`.
    pub precision_scale: f64,
    /// Lower clamp on the inferred precision `γ̂`.
    pub precision_floor: f64,
    /// Upper clamp on the inferred precision `γ̂`.
    pub precision_cap: f64,
}

impl Default for CouplingConfig {
    fn default() -> Self {
        Self {
            dt: 1.0,
            valence_gain: 0.5,
            measurement_noise: 0.2,
            precision_scale: 1.0,
            precision_floor: 1e-3,
            precision_cap: 10.0,
        }
    }
}

/// Per-step telemetry emitted by the cross-connect (both subsystems, one report).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingOutcome {
    /// Valence `v = ln γ̄` (discrete).
    pub valence: f64,
    /// Affective charge `AC` (`paper.md` Eq. 6) used this step.
    pub charge: f64,
    /// Expected (valence) precision `γ̄` after the update.
    pub expected_precision: f64,
    /// Inferred precision `γ̂` read back from the continuous engine.
    pub inferred_precision: f64,
    /// Continuous affective state mean `m` (the Kalman-filtered `X_t`).
    pub continuous_state: Vec2,
    /// Continuous affective state covariance `P`.
    pub continuous_cov: Mat2,
    /// Standardised innovation `z` of the valence observation (`None` if no observation was
    /// assimilated this step), conditionally `N(0, 1)` under the model.
    pub innovation_z: Option<f64>,
    /// Running conditional log-likelihood of the continuous stream (`paper.md` Thm 7).
    pub log_likelihood: f64,
}

/// The cross-connected emotion subsystem: a discrete [`Affect`] coupled to a continuous
/// `emotion_engine::Engine` over the valence signal.
#[derive(Debug, Clone)]
pub struct EmotionCoupling {
    affect: Affect,
    continuous: ContinuousEngine,
    config: CouplingConfig,
    time: f64,
    /// Session-local count of γ̂ clamp saturations observed in [`Self::step`]
    /// (a runtime diagnostic; deliberately not persisted in `EMST`).
    clamp_events: u64,
}

impl EmotionCoupling {
    /// Build a coupling from an initial discrete [`Affect`] and an explicit continuous-engine
    /// parameter set.
    ///
    /// # Errors
    ///
    /// [`CouplingError::Config`] for a non-finite / non-positive `dt`, `measurement_noise`, or
    /// `precision_scale`; [`CouplingError::Emotion`] if `params` is inadmissible;
    /// [`CouplingError::Affect`] for a non-finite initial precision.
    pub fn new(
        affect: Affect,
        params: ModelParams,
        config: CouplingConfig,
    ) -> CouplingResult<Self> {
        if !config.dt.is_finite() || config.dt <= 0.0 {
            return Err(CouplingError::Config("dt must be finite and > 0"));
        }
        if !config.measurement_noise.is_finite() || config.measurement_noise <= 0.0 {
            return Err(CouplingError::Config(
                "measurement_noise must be finite and > 0",
            ));
        }
        if !config.precision_scale.is_finite() || config.precision_scale <= 0.0 {
            return Err(CouplingError::Config(
                "precision_scale must be finite and > 0",
            ));
        }
        let continuous = ContinuousEngine::new(params)?;
        Ok(Self {
            affect,
            continuous,
            config,
            time: 0.0,
            clamp_events: 0,
        })
    }

    /// Convenience constructor with standard continuous affective dynamics and the default
    /// [`CouplingConfig`].
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_default_dynamics(affect: Affect) -> CouplingResult<Self> {
        Self::new(
            affect,
            default_affective_params(),
            CouplingConfig::default(),
        )
    }

    /// The continuous engine's current affective state mean `m` (`X_t`).
    #[inline]
    pub fn continuous_state(&self) -> Vec2 {
        self.continuous.state().m
    }

    /// The continuous engine's current affective state covariance `P`.
    #[inline]
    pub fn continuous_cov(&self) -> Mat2 {
        self.continuous.state().p
    }

    /// Immutable access to the live continuous engine driving this coupling.
    ///
    /// This is the read path a metacognition layer needs for filter health:
    /// through the returned engine a caller can read `state()`,
    /// `innovation_diagnostics()`, `numerical_diagnostics()`, and
    /// `last_innovation()` of the very filter [`Self::step`] drives. Read-only
    /// by design — there is deliberately no `&mut` accessor, so callers cannot
    /// disturb the loop.
    #[inline]
    pub fn continuous_engine(&self) -> &ContinuousEngine {
        &self.continuous
    }

    /// The [`CouplingConfig`] this coupling was constructed with.
    ///
    /// Exposes the live loop's `dt`, valence gain, measurement noise, and the
    /// γ̂ clamp bounds (`precision_scale`, `precision_floor`, `precision_cap`).
    /// The config is construction-time state and is not part of
    /// [`Self::snapshot`].
    #[inline]
    pub fn config(&self) -> &CouplingConfig {
        &self.config
    }

    /// Borrow the discrete [`Affect`].
    #[inline]
    pub fn affect(&self) -> &Affect {
        &self.affect
    }

    /// The current expected (valence) precision `γ̄`.
    #[inline]
    pub fn expected_precision(&self) -> f64 {
        self.affect.expected_precision()
    }

    /// The current inferred precision `γ̂`.
    #[inline]
    pub fn inferred_precision(&self) -> f64 {
        self.affect.inferred_precision()
    }

    /// The current valence `v = ln γ̄`.
    #[inline]
    pub fn valence(&self) -> f64 {
        self.affect.valence()
    }

    /// Number of times a [`Self::step`] found the pre-clamp felt precision
    /// `precision_scale / √P₀₀` outside `[precision_floor, precision_cap]`
    /// (γ̂ clamp saturation).
    ///
    /// This is a **runtime diagnostic**: the counter is session-local, starts
    /// at 0 in every constructor, and is deliberately **not persisted in
    /// `EMST`** snapshots — changing snapshot formats is out of scope for this
    /// fix round.
    #[inline]
    pub fn clamp_events(&self) -> u64 {
        self.clamp_events
    }

    /// Overwrites the expected (valence) precision `γ̄` while preserving the
    /// inferred precision `γ̂` and the continuous engine's state.
    ///
    /// This is the host hook for *precision priors* that are not produced by the
    /// previous step's charge update — for example a recalled-valence bias
    /// applied before the next decision, or a Homeostat clamping exploration.
    /// It is not part of Algorithm 1; the loop's own update remains
    /// `γ̄ ← γ̄ e^{-η·AC}` ([`Self::step`]).
    ///
    /// # Errors
    ///
    /// [`CouplingError::Affect`] if `gamma` is not finite and positive.
    pub fn set_expected_precision(&mut self, gamma: f64) -> CouplingResult<()> {
        self.affect = Affect::with_precisions(gamma, self.affect.inferred_precision())?;
        Ok(())
    }

    /// Take a complete snapshot of the affective loop: the continuous engine's
    /// maintained tuple `(t, u, m, P, ℓ)` plus the discrete precision pair.
    ///
    /// Pair with [`Self::restore`] to resume the loop exactly. The snapshot is
    /// plain data, so a host can persist it in whatever container it owns (the
    /// lesson host uses the `EMST` format in `soul-model`).
    pub fn snapshot(&self) -> (emotion_engine::EngineState, f64, f64) {
        (
            self.continuous.state(),
            self.affect.expected_precision(),
            self.affect.inferred_precision(),
        )
    }

    /// The continuous engine's full state, for a host-owned checkpoint.
    pub fn continuous_state_snapshot(&self) -> emotion_engine::EngineState {
        self.continuous.state()
    }

    /// Restore the affective loop from a snapshot taken by [`Self::snapshot`].
    ///
    /// The continuous engine is re-created with `with_state`, which re-validates
    /// the covariance to the declared tolerance, and the discrete precisions are
    /// installed as-is. After this call the loop's next [`Self::step`] behaves
    /// exactly as the un-interrupted loop's would.
    ///
    /// The restore is **atomic**: every validation and construction completes
    /// into locals first (`validate precisions → Affect::with_precisions →
    /// ContinuousEngine::with_state`), and `self` is assigned only after all of
    /// them succeed — a rejected restore leaves the coupling exactly as it was,
    /// with no partial mutation.
    ///
    /// # Errors
    ///
    /// [`CouplingError::Config`] if a precision is not finite and positive;
    /// [`CouplingError::Emotion`] if `params` or the snapshot is inadmissible.
    /// On any error the coupling is left unchanged.
    pub fn restore(
        &mut self,
        params: ModelParams,
        state: emotion_engine::EngineState,
        expected_precision: f64,
        inferred_precision: f64,
    ) -> CouplingResult<()> {
        // 1. Validate the restored precisions (finite, > 0) before anything is built.
        if !expected_precision.is_finite()
            || expected_precision <= 0.0
            || !inferred_precision.is_finite()
            || inferred_precision <= 0.0
        {
            return Err(CouplingError::Config(
                "restored precisions must be finite and > 0",
            ));
        }
        // 2. Construct the replacement discrete affect and continuous engine into
        //    locals; either may fail without touching `self`.
        let affect = Affect::with_precisions(expected_precision, inferred_precision)?;
        let continuous = ContinuousEngine::with_state(params, state)?;
        // 3. Everything succeeded — commit the new state atomically.
        self.affect = affect;
        self.continuous = continuous;
        self.time = state.t;
        Ok(())
    }

    /// One cross-coupled emotion step (`paper.md` §11, emotion phase — C6 end to end).
    ///
    /// Order: (1) compute the discrete affective charge under the *current* inferred precision
    /// (set last step) and commit the valence update; (2) drive the continuous engine with the
    /// new valence (top-down); (3) read the continuous felt precision back as the inferred
    /// precision `γ̂` for the next step (bottom-up).
    ///
    /// # Errors
    ///
    /// [`CouplingError::Affect`] for a non-finite expected free energy / precision / learning
    /// rate; [`CouplingError::Emotion`] if a continuous record is rejected.
    pub fn step(
        &mut self,
        eta: f64,
        g: &[f64],
        habit_logits: &[f64],
    ) -> CouplingResult<CouplingOutcome> {
        // 1. Discrete charge + valence update (uses the inferred precision set last step).
        let charge = self.affect.charge(g, habit_logits)?;
        self.affect.commit(eta, charge)?;
        let valence = self.affect.valence();

        // 2. Top-down: drive the continuous engine with the new valence.
        self.time += self.config.dt;
        let u: Vec2 = [self.config.valence_gain * valence, 0.0];
        self.continuous.process(Record::set_input(self.time, u))?;
        let outcome = self.continuous.process_detailed(Record::observe(
            self.time,
            valence,
            [1.0, 0.0],
            self.config.measurement_noise,
        ))?;

        // 3. Bottom-up: continuous felt precision -> discrete inferred precision γ̂.
        let p00 = outcome.p[0][0];
        let felt = 1.0 / p00.max(1e-12).sqrt();
        let pre_clamp = self.config.precision_scale * felt;
        // Session-local saturation diagnostic: count every γ̂ clamp hit
        // (pre-clamp value outside `[precision_floor, precision_cap]`).
        if !pre_clamp.is_finite()
            || pre_clamp < self.config.precision_floor
            || pre_clamp > self.config.precision_cap
        {
            self.clamp_events += 1;
        }
        let hat = pre_clamp.clamp(self.config.precision_floor, self.config.precision_cap);
        self.affect.set_inferred(hat)?;

        Ok(CouplingOutcome {
            valence,
            charge,
            expected_precision: self.affect.expected_precision(),
            inferred_precision: hat,
            continuous_state: outcome.m,
            continuous_cov: outcome.p,
            innovation_z: outcome.innovation.map(|i| i.z),
            log_likelihood: outcome.log_likelihood,
        })
    }

    /// Whether the Sign Lemma (`paper.md` Thm 6) currently holds for the supplied plan: the
    /// inferred-precision ordering agrees with the sign of the affective charge.
    ///
    /// # Errors
    ///
    /// [`CouplingError::Affect`] for a non-finite expected free energy or length mismatch.
    pub fn satisfies_sign_lemma(&self, g: &[f64], habit_logits: &[f64]) -> AffectResult<bool> {
        self.affect.satisfies_sign_lemma(g, habit_logits)
    }
}

/// Standard admissible continuous affective-dynamics parameters (paper §8 worked-instance
/// style): a stable, contractive 2-D SDE with a diffuse initial prior. Used by
/// [`EmotionCoupling::with_default_dynamics`].
pub fn default_affective_params() -> ModelParams {
    let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
    let mu: Vec2 = [0.1, 0.05];
    let l: Mat2 = [[0.5477, 0.0], [0.1461, 0.4227]];
    let m0: Vec2 = [0.0, 0.0];
    let p0: Mat2 = [[0.7, 0.15], [0.15, 0.45]];
    let u0: Vec2 = [0.0, 0.0];
    ModelParams::new(a, mu, l, m0, p0, u0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affect::Affect;
    use crate::model::{GenerativeModel, Policy, line_world};

    #[test]
    fn coupling_steps_are_finite_and_in_bounds() {
        let affect = Affect::new(1.0).unwrap();
        let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
        let model = line_world(6, 5, 0.15, 0).unwrap();
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let g = crate::efe::evaluate_policies(
            &model,
            model.initial_ref(),
            &candidates,
            &crate::efe::EfeOptions::exact(),
        )
        .unwrap()
        .g_values();
        let habit = vec![0.0_f64, 0.0_f64];

        for _ in 0..12 {
            let out = coupling.step(0.5, &g, &habit).unwrap();
            assert!(out.valence.is_finite(), "valence must stay finite");
            assert!(out.charge.is_finite(), "charge must stay finite");
            assert!(out.expected_precision > 0.0 && out.expected_precision.is_finite());
            assert!(
                out.inferred_precision >= coupling.config.precision_floor
                    && out.inferred_precision <= coupling.config.precision_cap,
                "inferred precision must stay clamped"
            );
            assert!(out.continuous_state[0].is_finite() && out.continuous_state[1].is_finite());
            assert!(out.continuous_cov[0][0].is_finite() && out.continuous_cov[0][0] > 0.0);
            assert!(out.innovation_z.is_none_or(|z| z.is_finite()));
            assert!(out.log_likelihood.is_finite());
        }
    }

    #[test]
    fn continuous_filter_reduces_valence_uncertainty() {
        // Feeding a constant valence repeatedly must shrink the continuous posterior variance
        // of the valence coordinate (the Kalman filter converges).
        let affect = Affect::new(1.0).unwrap();
        let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let p0 = coupling.continuous_cov()[0][0];
        let mut last_p = p0;
        for _ in 0..30 {
            let out = coupling.step(0.5, &g, &habit).unwrap();
            // Variance cannot increase under a Kalman update (Joseph form is PSD-non-increasing).
            assert!(out.continuous_cov[0][0] <= last_p + 1e-9, "P must not grow");
            last_p = out.continuous_cov[0][0];
        }
        assert!(
            last_p < p0,
            "continuous filter should reduce valence uncertainty: {last_p} < {p0}"
        );
    }

    #[test]
    fn cross_connect_respects_sign_lemma_each_step() {
        let affect = Affect::new(0.3).unwrap();
        let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        for _ in 0..6 {
            let out = coupling.step(0.5, &g, &habit).unwrap();
            // At the moment of the charge, inferred > expected => AC <= 0; inferred < expected
            // => AC >= 0. The coupling sets `inferred` after committing, so we re-derive the
            // relationship from the reported values against the new expected precision.
            if out.inferred_precision > out.expected_precision {
                assert!(out.charge <= 1e-9, "inferred > expected must give AC <= 0");
            } else if out.inferred_precision < out.expected_precision {
                assert!(out.charge >= -1e-9, "inferred < expected must give AC >= 0");
            }
        }
    }

    // -----------------------------------------------------------------------
    // E2 — `restore` is atomic: no partial mutation on any error path
    // -----------------------------------------------------------------------

    /// Build a coupling that has already advanced a few steps, so a partial
    /// mutation would be observable in `snapshot()`.
    fn stepped_coupling() -> EmotionCoupling {
        let mut coupling =
            EmotionCoupling::with_default_dynamics(Affect::new(1.0).unwrap()).unwrap();
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        coupling.step(0.5, &g, &habit).unwrap();
        coupling.step(0.5, &g, &habit).unwrap();
        coupling
    }

    #[test]
    fn restore_rejects_bad_expected_precision_without_mutation() {
        let mut coupling = stepped_coupling();
        let before = coupling.snapshot();
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let state = coupling.continuous_state_snapshot();
            let result = coupling.restore(default_affective_params(), state, bad, 1.0);
            assert!(result.is_err(), "expected Err for expected precision {bad}");
            assert_eq!(
                coupling.snapshot(),
                before,
                "failed restore must leave the coupling untouched (expected precision {bad})"
            );
        }
    }

    #[test]
    fn restore_rejects_bad_inferred_precision_without_mutation() {
        let mut coupling = stepped_coupling();
        let before = coupling.snapshot();
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let state = coupling.continuous_state_snapshot();
            let result = coupling.restore(default_affective_params(), state, 1.0, bad);
            assert!(result.is_err(), "expected Err for inferred precision {bad}");
            assert_eq!(
                coupling.snapshot(),
                before,
                "failed restore must leave the coupling untouched (inferred precision {bad})"
            );
        }
    }

    #[test]
    fn restore_rejects_inadmissible_params_or_state_without_mutation() {
        let mut coupling = stepped_coupling();
        let before = coupling.snapshot();

        // Inadmissible parameter set: non-finite drift matrix `A`.
        let bad_params = ModelParams::new(
            [[f64::NAN, 0.0], [0.0, 1.0]],
            [0.1, 0.05],
            [[0.5, 0.0], [0.0, 0.5]],
            [0.0, 0.0],
            [[0.7, 0.0], [0.0, 0.45]],
            [0.0, 0.0],
            0.0,
        );
        let state = coupling.continuous_state_snapshot();
        assert!(
            coupling.restore(bad_params, state, 1.0, 1.0).is_err(),
            "inadmissible params must be rejected"
        );
        assert_eq!(
            coupling.snapshot(),
            before,
            "failed restore must leave the coupling untouched (bad params)"
        );

        // Inadmissible snapshot state: non-finite conditional mean `m`.
        let mut bad_state = coupling.continuous_state_snapshot();
        bad_state.m[0] = f64::NAN;
        assert!(
            coupling
                .restore(default_affective_params(), bad_state, 1.0, 1.0)
                .is_err(),
            "inadmissible state must be rejected"
        );
        assert_eq!(
            coupling.snapshot(),
            before,
            "failed restore must leave the coupling untouched (bad state)"
        );
    }

    #[test]
    fn valid_restore_resumes_the_loop_exactly() {
        let mut live = stepped_coupling();
        let mut resumed =
            EmotionCoupling::with_default_dynamics(Affect::new(1.0).unwrap()).unwrap();
        let (state, expected, inferred) = live.snapshot();
        resumed
            .restore(default_affective_params(), state, expected, inferred)
            .expect("a valid snapshot must restore");
        assert_eq!(
            resumed.snapshot(),
            live.snapshot(),
            "restored snapshot must equal the live one"
        );

        // The next step of the resumed loop is bit-identical to the live one's.
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let out_live = live.step(0.5, &g, &habit).unwrap();
        let out_resumed = resumed.step(0.5, &g, &habit).unwrap();
        assert_eq!(out_live, out_resumed, "resumed step must match");
        assert_eq!(resumed.snapshot(), live.snapshot());
    }

    // -----------------------------------------------------------------------
    // E3 — metacognition read paths: continuous engine + config getters
    // -----------------------------------------------------------------------

    #[test]
    fn metacognition_reads_filter_health_and_config_through_the_coupling() {
        let affect = Affect::new(1.0).unwrap();
        let config = CouplingConfig {
            precision_scale: 2.5,
            ..CouplingConfig::default()
        };
        let mut coupling =
            EmotionCoupling::new(affect, default_affective_params(), config).unwrap();
        assert_eq!(
            *coupling.config(),
            config,
            "config() must return the values the coupling was constructed with"
        );

        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        coupling.step(0.5, &g, &habit).unwrap();

        // Through `continuous_engine()` the caller sees the *live* filter.
        let engine = coupling.continuous_engine();
        let state = engine.state();
        assert!(state.t.is_finite() && state.p[0][0].is_finite());
        assert_eq!(
            state,
            coupling.continuous_state_snapshot(),
            "continuous_engine() must expose the live engine's state"
        );
        let innov = engine.innovation_diagnostics();
        assert!(
            innov.count() >= 1,
            "the step's valence observation must be visible in the innovation diagnostics"
        );
        assert!(innov.mean_z().is_some());
        let numerical = engine.numerical_diagnostics();
        assert!(
            numerical.checked_covariances >= 1,
            "covariance checks must be visible in the numerical diagnostics"
        );
        assert_eq!(
            coupling.config().precision_scale,
            2.5,
            "config() must stay readable alongside the engine"
        );
    }

    // -----------------------------------------------------------------------
    // E4 — γ̂ clamp saturation diagnostic (`clamp_events`)
    // -----------------------------------------------------------------------

    #[test]
    fn clamp_counter_reports_gamma_hat_saturation() {
        let affect = Affect::new(1.0).unwrap();
        let config = CouplingConfig {
            // Huge scale: the pre-clamp felt precision is far above `precision_cap`.
            precision_scale: 1e9,
            ..CouplingConfig::default()
        };
        let mut coupling =
            EmotionCoupling::new(affect, default_affective_params(), config).unwrap();
        assert_eq!(
            coupling.clamp_events(),
            0,
            "every constructor must start the counter at 0"
        );

        // Non-constant g (so the charge actually moves valence).
        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        coupling.step(0.5, &g, &habit).unwrap();
        assert!(
            coupling.clamp_events() >= 1,
            "a saturated γ̂ must be counted (got {})",
            coupling.clamp_events()
        );

        let after_first = coupling.clamp_events();
        coupling.step(0.5, &g, &habit).unwrap();
        assert!(
            coupling.clamp_events() >= after_first,
            "the counter must never decrease"
        );
    }

    #[test]
    fn clamp_counter_matches_pre_clamp_computation_with_default_config() {
        let affect = Affect::new(1.0).unwrap();
        let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
        assert_eq!(coupling.clamp_events(), 0);

        let g = vec![0.2_f64, 1.5_f64];
        let habit = vec![0.0_f64, 0.0_f64];
        let out = coupling.step(0.5, &g, &habit).unwrap();

        // Reproduce the pre-clamp computation exactly as `step` performs it:
        // felt = 1/√P₀₀ (with the 1e-12 guard), pre-clamp = scale · felt.
        let felt = 1.0 / out.continuous_cov[0][0].max(1e-12).sqrt();
        let pre_clamp = coupling.config().precision_scale * felt;
        let expected = u64::from(
            !pre_clamp.is_finite()
                || pre_clamp < coupling.config().precision_floor
                || pre_clamp > coupling.config().precision_cap,
        );
        assert_eq!(
            coupling.clamp_events(),
            expected,
            "counter must match the pre-clamp computation (pre-clamp {pre_clamp})"
        );
    }
}
