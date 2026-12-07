//! # Unified facade: one clear API space for the whole engine
//!
//! This module is the **single curated entry point** into the crate. It gathers
//! every public capability the implementation offers into one namespace,
//! organised by paper component and by role, so downstream consumers (AGI
//! planners, world models, monitoring services) need only ever `use
//! emotion_engine::facade::*` — or the ergonomic [`crate::prelude`] — instead of
//! reaching into a dozen implementation modules.
//!
//! The modules themselves remain public and stable: the facade is *additive*.
//! It re-exports, it does not hide. Anything reachable through the crate root is
//! reachable here, plus the APIs that previously lived only inside deep module
//! paths (see [`diagnostics_api`], [`linear_algebra`], [`calibration_api`]).
//!
//! ## The API space in one picture
//!
//! ```text
//!                        ┌──────────────────────────────┐
//!   parameters ─────────▶│  StreamingEngine (trait)     │
//!   ModelParams          │    Engine (Joseph form)      │──▶ GaussianState
//!                        │    SquareRootEngine (S Sᵀ)   │──▶ Reading
//!   records ────────────▶│                              │──▶ Innovation
//!   Record               └──────────────────────────────┘──▶ StepOutcome
//!                               │            │
//!            diagnostics ───────┘            └─────── prediction
//!            InnovationDiagnostics                   predict / predict_schedule
//!            NumericalDiagnostics                   predictive_distribution
//!            NumericalHealth (trait)
//! ```
//!
//! ## Layering
//!
//! | Facade module | Paper | What it is for |
//! |---|---|---|
//! | [`parameters`] | §2.1, §6.1 | Admissible model parameters and tolerance policy |
//! | [`records`] | §2.1 Def. 1, §2.2 | The input stream language and its transactional frames |
//! | [`constants`] | §3 | The model's fixed shape: `2`-dimensional state, `[f64; 2]` / `[[f64; 2]; 2]` |
//! | [`component_i`] | §3 | Existence, exact transition kernel, equilibrium and coupling |
//! | [`component_ii`] | §4 | Exact sequential estimation: prediction, update, densities, engines |
//! | [`calibration_api`] | §5 | Constrained calibration, identifiability, empirical validation |
//! | [`sensors`] | §2.2 | Offsets and correlated multi-channel sensors (whitening) |
//! | [`diagnostics_api`] | §4.3, §6.3 | Innovation statistics, numerical health, covariance sanitizing |
//! | [`linear_algebra`] | §3–§4 | The fixed-size `f64` linear-algebra substrate |
//! | [`calibration_api`] | §5 | Calibration types and protocol helpers (incl. previously hidden ones) |
//! | [`traits`] | — | Object-safe views: [`traits::StreamingEngine`], [`traits::NumericalHealth`] |
//! | [`prelude`](crate::prelude) | — | The one-line import a consumer normally needs |
//!
//! ## Canonical streaming loop
//!
//! ```
//! use emotion_engine::prelude::*;
//!
//! // Paper §8 worked-instance parameters.
//! let params = ModelParams::new(
//!     [[0.8, 0.22], [0.22, 0.5]],    // A = Aᵀ ≻ 0
//!     [0.1, 0.05],                   // μ
//!     [[0.5477, 0.0], [0.1461, 0.4227]], // L, D = L Lᵀ
//!     [0.4, -0.1],                   // m₀
//!     [[0.7, 0.15], [0.15, 0.45]],   // P₀
//!     [0.2, -0.12],                  // u₀
//!     0.0,                           // t₀
//! );
//!
//! let mut engine = Engine::new(params)?;
//! let step = engine.process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;
//! assert!(step.innovation.is_some());
//!
//! // The same stream through the square-root formulation (§6.3).
//! let mut sqrt = SquareRootEngine::new(params)?;
//! sqrt.process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;
//! # Ok::<(), emotion_engine::Error>(())
//! ```
//!
//! ## Driving either engine through one type
//!
//! [`StreamingEngine`] is implemented by both estimators, so generic code can be
//! written once and run on either numeric formulation:
//!
//! ```
//! use emotion_engine::facade::*;
//!
//! fn ingest<E: StreamingEngine>(engine: &mut E, records: &[Record]) -> Result<f64> {
//!     for &record in records {
//!         engine.process(record)?;
//!     }
//!     Ok(engine.state().log_likelihood)
//! }
//!
//! let params = ModelParams::new(
//!     [[0.8, 0.22], [0.22, 0.5]],
//!     [0.1, 0.05],
//!     [[0.5477, 0.0], [0.1461, 0.4227]],
//!     [0.4, -0.1],
//!     [[0.7, 0.15], [0.15, 0.45]],
//!     [0.2, -0.12],
//!     0.0,
//! );
//! let records = [Record::observe(0.5, 0.3, [1.0, 0.4], 0.2), Record::read(1.0)];
//!
//! let joseph = ingest(&mut Engine::new(params)?, &records)?;
//! let sqrt = ingest(&mut SquareRootEngine::new(params)?, &records)?;
//! assert!((joseph - sqrt).abs() < 1e-12); // identical mathematics
//! # Ok::<(), emotion_engine::Error>(())
//! ```

// ---------------------------------------------------------------------------
// Parameters, tolerance and errors
// ---------------------------------------------------------------------------

/// Admissible model parameters `θ = (A, μ, L, m₀, P₀, u₀, t₀)` and the declared
/// numerical tolerance policy (paper §2.1, §6.1, §6.3).
pub mod parameters {
    pub use crate::params::ModelParams;
    pub use crate::tolerance::Tolerance;
}

/// The input stream language: ordered `set_input` / `observe` / `read` records,
/// the emitted [`Reading`], and the transactional frame types that impose the
/// intra-timestamp ordering of paper §2.1 Definition 1.
pub mod records {
    pub use crate::engine::{ScalarObservation, TimestampFrame};
    pub use crate::records::{Reading, Record, RecordKind};
}

/// The fixed shape of the model. The state is two-dimensional by construction,
/// so matrices and vectors are plain stack arrays — no allocation, no dynamic
/// dimension, `O(1)` working memory (paper §7, Thm 10).
pub mod constants {
    pub use crate::linalg::{Mat2, Vec2};

    /// Dimension of the latent state `X_t ∈ ℝ²` (paper §2.1).
    pub const STATE_DIMENSION: usize = 2;
}

// ---------------------------------------------------------------------------
// Component I — existence, transition, coupling
// ---------------------------------------------------------------------------

/// **Component I** (paper §3): existence of the solution, the exact transition
/// kernel `(F_Δ, G_Δ, Q_Δ)`, semigroup composition, equilibrium, contraction and
/// the stationary covariance.
pub mod component_i {
    pub use crate::equilibrium::{
        contraction_factor, equilibrium_point, lyapunov_residual, stationary_covariance,
        stationary_residual,
    };
    pub use crate::spectral::{reconstruct, Spectral};
    pub use crate::transition::Transition;
}

// ---------------------------------------------------------------------------
// Component II — exact sequential estimation
// ---------------------------------------------------------------------------

/// **Component II** (paper §4): the exact Gaussian state, one-step prediction,
/// the Joseph and standard update forms, predictive densities, and the two
/// streaming estimators.
pub mod component_ii {
    pub use crate::engine::{Engine, EngineState, StepOutcome};
    pub use crate::estimation::{
        assimilate, assimilate_standard, covariance_reduction, observe_update,
        predict_mean_equilibrium, predict_piecewise, predict_step, predictive_distribution,
        predictive_measurement, ForcingSegment, Innovation, PosteriorUpdate, Prediction,
    };
    pub use crate::sqrt_filter::{
        sqrt_assimilate, sqrt_predict_step, SqrtStepOutcome, SquareRootEngine,
    };
    pub use crate::state::{GaussianState, PredictiveDistribution};
}

// ---------------------------------------------------------------------------
// Sensors — pre-core adapters (paper §2.2)
// ---------------------------------------------------------------------------

/// **Sensor adapters**: offset removal and whitening of correlated 2-channel
/// observations into the scalar measurement contract of paper §2.2.
pub mod sensors {
    pub use crate::adapter::{observe_with_offset, remove_offset, WhitenedPair};
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// **Diagnostics** (paper §4.3, §6.3): constant-memory innovation statistics,
/// numerical covariance-health counters, and the explicit covariance sanitizer.
///
/// This module also restores the two accumulators' full surface — `reset`,
/// `record`, and every moment accessor — which the crate root only exposed as
/// opaque types.
pub mod diagnostics_api {
    pub use crate::diagnostics::{
        sanitize_covariance, InnovationDiagnostics, NumericalDiagnostics,
    };
}

// ---------------------------------------------------------------------------
// Linear algebra substrate
// ---------------------------------------------------------------------------

/// The fixed-size `f64` linear-algebra substrate: plain-array matrix and vector
/// operations, preconditioned decompositions, and finiteness predicates.
///
/// These were public in [`crate::linalg`] but only `Mat2`/`Vec2` were re-exported
/// at the crate root; the facade makes the whole substrate visible in one place.
pub mod linear_algebra {
    pub use crate::linalg::{
        add, all_finite, apply, cholesky_spd, det, dot, givens, identity, inverse,
        inverse_symmetric, mul, norm, norm_sq, outer, psd_sqrt_lower, scale, sub, symmetrize,
        trace, transpose, vec_add, vec_finite, vec_scale, vec_sub, zeros, Mat2, Vec2,
    };
}

// ---------------------------------------------------------------------------
// Component III — calibration, identifiability, empirical testing
// ---------------------------------------------------------------------------

/// **Component III** (paper §5): the constraint-preserving factor
/// parameterization, the calibration objective, the documented optimizer,
/// identifiability diagnostics, and the simulation-based validation protocol.
///
/// Every protocol helper is reachable here, including the ones that previously
/// lived only at `emotion_engine::calibration::empirical::*`.
pub mod calibration_api {
    pub use crate::calibration::{
        calibrate, calibration_log_likelihood, congruence_aligned_errors, congruence_alignment,
        eigenvalue_relative_error, is_observable, is_observable_schedule,
        likelihood_invariance_error, minimize, model_from_factor_vec,
        negative_log_likelihood_or_penalty, observability_matrix, observation_count,
        parameter_recovery_study, predictive_log_density_per_observation,
        simulate_observation_stream, CalibrationResult, CoordinateTransform, FactorParams,
        ObservationDesign, ObservationStream, OptimizeResult, OptimizerConfig, SdeSimulator,
        StudyConfig, StudyReport, FACTOR_VECTOR_LEN,
    };
}

// ---------------------------------------------------------------------------
// Errors and version
// ---------------------------------------------------------------------------

/// The crate's error taxonomy and `Result` alias (paper §6.1: a rejected input
/// is a reported failure, never a fabricated result).
pub mod error_api {
    pub use crate::error::{Error, Result};
}

/// Crate version, as reported by Cargo.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// Object-safe, formulation-independent views of the two streaming estimators.
///
/// They exist so downstream code can be written once and instantiated on either
/// numeric formulation, and so an AGI component can hold a `&dyn StreamingEngine`
/// / `Box<dyn StreamingEngine>` when the choice of formulation is a runtime
/// decision. The inherent methods on [`Engine`] and [`SquareRootEngine`] remain
/// the richer, allocation-free API and are always preferable when the type is
/// statically known.
pub mod traits {
    use crate::records::{Reading, Record};
    use crate::state::GaussianState;

    /// The transactional streaming surface shared by every estimator in the
    /// crate (paper §4.1–4.4, §6.1–6.2).
    ///
    /// Every method here has identical semantics on both implementations: a
    /// rejected record leaves the engine **completely unchanged** (§6.1), and a
    /// `read` record is the only thing that produces a [`Reading`].
    pub trait StreamingEngine {
        /// Initialize a validated estimator from an admissible parameter set.
        ///
        /// Provided so the trait can serve as a bound for constructors without
        /// exposing a `where Self: Sized` split in consumer code.
        fn new_from_params(params: crate::params::ModelParams) -> crate::error::Result<Self>
        where
            Self: Sized;

        /// Present processed timestamp `t`.
        fn current_time(&self) -> f64;

        /// Forcing rate `u` currently in effect on `[t, next)`.
        fn current_input(&self) -> crate::linalg::Vec2;

        /// Snapshot of the maintained engine state `(t, u, m, P, ℓ)`.
        fn state(&self) -> crate::engine::EngineState;

        /// Present conditional distribution `X_t | H ~ N(m, P)` (paper §4.4).
        fn gaussian_state(&self) -> GaussianState;

        /// Number of assimilated scalar observations so far.
        fn observation_count(&self) -> u64;

        /// Most recently assimilated innovation, if any (paper §4.2–4.3).
        fn last_innovation(&self) -> Option<crate::estimation::Innovation>;

        /// Process one record atomically (§6.1–6.2), returning a reading exactly
        /// when the record is `read`.
        fn process(&mut self, record: Record) -> crate::error::Result<Option<Reading>>;

        /// Process an ordered slice as one all-or-nothing transaction (§6.1).
        fn process_batch_atomic(
            &mut self,
            records: &[Record],
        ) -> crate::error::Result<Option<Reading>>;

        /// Execute a canonical intra-timestamp frame (paper §2.1 Def. 1).
        fn process_frame(
            &mut self,
            frame: crate::engine::TimestampFrame<'_>,
        ) -> crate::error::Result<Option<Reading>>;

        /// Score one scheduled observation slot that may be absent (paper §2.2):
        /// an absent observation predicts only, with no likelihood increment.
        fn process_optional_observation(
            &mut self,
            tau: f64,
            y: Option<f64>,
            h: crate::linalg::Vec2,
            r: f64,
        ) -> crate::error::Result<Option<crate::estimation::Innovation>>;

        /// Read-only one-step prediction `(m⁻, P⁻)` to `tau ≥ t` under a future
        /// forcing `u_next` (paper §4.1 Thm 5).
        fn predict(
            &self,
            tau: f64,
            u_next: crate::linalg::Vec2,
        ) -> crate::error::Result<(crate::linalg::Vec2, crate::linalg::Mat2)>;

        /// Read-only prediction holding the active forcing constant (§4.4).
        fn predict_holding_input(
            &self,
            tau: f64,
        ) -> crate::error::Result<(crate::linalg::Vec2, crate::linalg::Mat2)>;

        /// Read-only prediction to `tau ≥ t` as a validated [`GaussianState`].
        fn predict_state(
            &self,
            tau: f64,
            u_next: crate::linalg::Vec2,
        ) -> crate::error::Result<GaussianState>;

        /// Read-only multi-interval prediction under a piecewise-constant
        /// forcing schedule (§4.4).
        fn predict_schedule(
            &self,
            segments: &[crate::estimation::ForcingSegment],
        ) -> crate::error::Result<GaussianState>;

        /// One-step predictive observation distribution at the present
        /// timestamp (paper §4.4).
        fn predictive_at_current(
            &self,
            h: crate::linalg::Vec2,
            r: f64,
        ) -> crate::error::Result<crate::state::PredictiveDistribution>;

        /// One-step predictive observation parameters `(mean, variance)` for a
        /// declared future measurement (paper §4.4).
        fn predictive_measurement(
            &self,
            tau: f64,
            u_next: crate::linalg::Vec2,
            h: crate::linalg::Vec2,
            r: f64,
        ) -> crate::error::Result<(f64, f64)>;
    }

    /// Monitoring surface shared by both estimators: numerical covariance health
    /// (paper §6.3) and the streaming innovation summary (paper §4.3, Thm 7).
    ///
    /// Kept separate from [`StreamingEngine`] so a monitoring-only consumer (a
    /// health endpoint, a dashboard) can depend on the read-only surface alone.
    pub trait NumericalHealth {
        /// Declared tolerance policy used by every validation check.
        fn tolerance(&self) -> &crate::tolerance::Tolerance;

        /// Cumulative numerical covariance-health counters (§6.3).
        fn numerical_diagnostics(&self) -> &crate::diagnostics::NumericalDiagnostics;

        /// Constant-memory innovation statistics (§4.3).
        fn innovation_diagnostics(&self) -> &crate::diagnostics::InnovationDiagnostics;

        /// Drift matrix `A`.
        fn drift(&self) -> &crate::linalg::Mat2;

        /// Diffusion covariance `D = L Lᵀ`.
        fn diffusion(&self) -> &crate::linalg::Mat2;

        /// Drift center `μ`.
        fn drift_center(&self) -> &crate::linalg::Vec2;

        /// Precomputed spectral decomposition of `A`.
        fn spectral(&self) -> &crate::spectral::Spectral;
    }

    /// The combined surface: an estimator that is both driveable and observable.
    ///
    /// Blanket-implemented for every `T: StreamingEngine + NumericalHealth`, so
    /// `Box<dyn MonitorableEngine>` is the one object-safe handle that offers the
    /// record loop, the predictions and the health counters together — the handle
    /// an AGI runtime normally holds when the formulation is chosen at runtime.
    pub trait MonitorableEngine: StreamingEngine + NumericalHealth {}

    impl<T: StreamingEngine + NumericalHealth> MonitorableEngine for T {}
}

pub use traits::{MonitorableEngine, NumericalHealth, StreamingEngine};

// ---------------------------------------------------------------------------
// Re-export everything at facade level
// ---------------------------------------------------------------------------

pub use calibration_api::*;
pub use component_i::*;
pub use component_ii::*;
pub use constants::*;
pub use diagnostics_api::*;
pub use error_api::*;
pub use linear_algebra::*;
pub use parameters::*;
pub use records::*;
pub use sensors::*;

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

// The glob re-exports above already place every one of these names in scope;
// the trait implementations refer to them through that public namespace so no
// private `use` can shadow a public re-export.

macro_rules! impl_streaming_engine {
    ($engine:ty) => {
        impl StreamingEngine for $engine {
            fn new_from_params(params: ModelParams) -> Result<Self> {
                <$engine>::new(params)
            }

            fn current_time(&self) -> f64 {
                <$engine>::current_time(self)
            }

            fn current_input(&self) -> Vec2 {
                <$engine>::current_input(self)
            }

            fn state(&self) -> crate::engine::EngineState {
                <$engine>::state(self)
            }

            fn gaussian_state(&self) -> GaussianState {
                <$engine>::gaussian_state(self)
            }

            fn observation_count(&self) -> u64 {
                <$engine>::observation_count(self)
            }

            fn last_innovation(&self) -> Option<Innovation> {
                <$engine>::last_innovation(self)
            }

            fn process(&mut self, record: Record) -> Result<Option<Reading>> {
                <$engine>::process(self, record)
            }

            fn process_batch_atomic(&mut self, records: &[Record]) -> Result<Option<Reading>> {
                <$engine>::process_batch_atomic(self, records)
            }

            fn process_frame(&mut self, frame: TimestampFrame<'_>) -> Result<Option<Reading>> {
                <$engine>::process_frame(self, frame)
            }

            fn process_optional_observation(
                &mut self,
                tau: f64,
                y: Option<f64>,
                h: Vec2,
                r: f64,
            ) -> Result<Option<Innovation>> {
                <$engine>::process_optional_observation(self, tau, y, h, r)
            }

            fn predict(&self, tau: f64, u_next: Vec2) -> Result<(Vec2, Mat2)> {
                <$engine>::predict(self, tau, u_next)
            }

            fn predict_holding_input(&self, tau: f64) -> Result<(Vec2, Mat2)> {
                <$engine>::predict_holding_input(self, tau)
            }

            fn predict_state(&self, tau: f64, u_next: Vec2) -> Result<GaussianState> {
                <$engine>::predict_state(self, tau, u_next)
            }

            fn predict_schedule(&self, segments: &[ForcingSegment]) -> Result<GaussianState> {
                <$engine>::predict_schedule(self, segments)
            }

            fn predictive_at_current(&self, h: Vec2, r: f64) -> Result<PredictiveDistribution> {
                <$engine>::predictive_at_current(self, h, r)
            }

            fn predictive_measurement(
                &self,
                tau: f64,
                u_next: Vec2,
                h: Vec2,
                r: f64,
            ) -> Result<(f64, f64)> {
                <$engine>::predictive_measurement(self, tau, u_next, h, r)
            }
        }

        impl NumericalHealth for $engine {
            fn tolerance(&self) -> &crate::tolerance::Tolerance {
                <$engine>::tolerance(self)
            }

            fn numerical_diagnostics(&self) -> &crate::diagnostics::NumericalDiagnostics {
                <$engine>::numerical_diagnostics(self)
            }

            fn innovation_diagnostics(&self) -> &crate::diagnostics::InnovationDiagnostics {
                <$engine>::innovation_diagnostics(self)
            }

            fn drift(&self) -> &Mat2 {
                <$engine>::drift(self)
            }

            fn diffusion(&self) -> &Mat2 {
                <$engine>::diffusion(self)
            }

            fn drift_center(&self) -> &Vec2 {
                <$engine>::drift_center(self)
            }

            fn spectral(&self) -> &crate::spectral::Spectral {
                <$engine>::spectral(self)
            }
        }
    };
}

impl_streaming_engine!(Engine);
impl_streaming_engine!(SquareRootEngine);
