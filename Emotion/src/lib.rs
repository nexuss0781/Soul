//! # Emotion Engine — a label-free continuous-state engine for affective
//! dynamics
//!
//! A production-ready Rust implementation of the mathematics specification in
//! [`paper.md`](https://github.com/nexuss0781/Emotion-Engine/blob/main/paper.md).
//! The crate implements **Component I: existence, transition and coupling**
//! (paper §3), **Component II: exact sequential state estimation** (paper §4),
//! and **Component III: calibration, identifiability and empirical testing**
//! (paper §5) end to end, together with the streaming execution and
//! finite-arithmetic specification (§6) that turns the mathematics into a usable
//! substrate for downstream AGI components.
//!
//! The latent state `X_t ∈ ℝ²` follows the SDE
//!
//! ```text
//! dX_t = ( −A (X_t − μ) + u_t ) dt + L dW_t,      A = Aᵀ ≻ 0,  D = L Lᵀ ⪰ 0
//! ```
//!
//! observed through scalar linear-Gaussian measurements
//! `Y = hᵀ X + ε, ε ~ N(0, r)` (§2.2). The engine keeps real numbers — no
//! emotional categories, no classifiers, no thresholds. Its outputs are a
//! conditional state distribution and predictive distributions (paper §1).
//!
//! ## Component I: existence, transition and coupling
//!
//! * **Existence** — admissible parameters `(A, μ, L, m₀, P₀)` (validated
//!   per §6.1) define a unique nonexplosive strong solution with the exact
//!   affine transition (Thm 1, Eq. 5–6).
//! * **Transition** — `F_Δ, G_Δ, Q_Δ` are evaluated *exactly* through the
//!   spectral decomposition of `A` (§3.2, Eq. 8) — [`Transition`],
//!   [`Spectral`]. `φ_c(Δ)` is evaluated as `−expm1(−cΔ)/c` (§6.3).
//! * **Coupling** — semigroup composition (Thm 3, Eq. 9), equilibrium
//!   `x* = μ + A⁻¹u`, contraction `e^{−λmin(A)t}` and stationary covariance
//!   `AC + CAᵀ = D` (Thm 4, Eq. 10–11) — [`equilibrium_point`],
//!   [`contraction_factor`], [`stationary_covariance`].
//!
//! ## Component II: exact sequential state estimation
//!
//! | Paper | Specification | Implementation |
//! |---|---|---|
//! | §4, §4.4 | Gaussian conditional state `N(m, P)`, MMSE `E‖X−a‖² = tr P + ‖m−a‖²` | [`GaussianState`] |
//! | Thm 5, Eq. 12 | Exact prediction `m⁻ = x* + F(m − x*)`, `P⁻ = F P Fᵀ + Q` | [`predict_step`], [`predict_mean_equilibrium`], [`predict_piecewise`], [`ForcingSegment`] |
//! | Thm 6, Eq. 13–15 | Exact posterior; standard and Joseph covariance forms | [`assimilate`], [`assimilate_standard`], [`observe_update`], [`covariance_reduction`], [`PosteriorUpdate`] |
//! | Thm 7, Eq. 16 | Predictive density, log-likelihood, standardized innovation | [`Innovation`], [`predictive_measurement`], [`predictive_distribution`], [`PredictiveDistribution`] |
//! | Thm 7 (diagnostics) | Constant-memory innovation calibration statistics | [`InnovationDiagnostics`] |
//! | §2.1 Def. 1, §6.1–6.2 | Transactional record stream, intra-timestamp ordering | [`Engine`], [`TimestampFrame`], [`ScalarObservation`], [`StepOutcome`] |
//! | §6.3 | Scale-aware tolerance, recorded symmetry corrections | [`Tolerance`], [`NumericalDiagnostics`], [`sanitize_covariance`] |
//! | §6.3 (optional) | Square-root covariance filtering `P = S Sᵀ` | [`SquareRootEngine`], [`sqrt_predict_step`], [`sqrt_assimilate`] |
//! | §2.2 | Offsets and correlated vector sensors via explicit whitening | [`remove_offset`], [`observe_with_offset`], [`WhitenedPair`] |
//! | §7, Thm 10 | `Θ(n)` time, `O(1)` working memory | allocation-free `Engine` / `SquareRootEngine` |
//!
//! ## Component III: calibration, identifiability and empirical testing
//!
//! | Paper | Specification | Implementation |
//! |---|---|---|
//! | §5.1, Eq. 17 | Constraint-preserving parameterization `A = B Bᵀ + a_min I`, `D = L Lᵀ`, `P₀ = J Jᵀ` | [`FactorParams`] (module [`calibration::encoding`]) |
//! | §5.1, Eq. 18 | Calibration objective `θ̂ ∈ argmax Σᵢ ℓᵢ(θ)`, one streaming pass each | [`calibration_log_likelihood`], [`calibrate`] (module [`calibration::likelihood`]) |
//! | §5.1 | Documented dependency-free optimizer over bounded/regularized factor domain | [`minimize`], [`OptimizerConfig`] (module [`calibration::optimizer`]) |
//! | §5.2, Prop. 8 | Coordinate non-identifiability `X' = T X`; likelihood invariance | [`CoordinateTransform`], [`likelihood_invariance_error`] (module [`calibration::identifiability`]) |
//! | §5.2 | Observability rank condition `rank[[hᵀ],[hᵀA]] = 2` | [`observability_matrix`], [`is_observable`], [`is_observable_schedule`] |
//! | §5.3 | Exact SDE simulation + dataset generation for empirical testing | [`SdeSimulator`], [`simulate_observation_stream`] (module [`calibration::empirical`]) |
//! | §5.3 | Simulation-based parameter recovery, held-out predictive density, innovation diagnostics, misspecification stress | [`parameter_recovery_study`], [`StudyReport`], [`StudyConfig`] |
//! | §5.3 | Disclose optimizer / convergence / uncertainty | [`CalibrationResult`], [`CalibrationResult::standard_errors`] |
//!
//! ## Streaming usage
//!
//! ```
//! use emotion_engine::{Engine, ModelParams, Record, Mat2};
//!
//! // Paper §8 worked instance parameters.
//! let a: Mat2 = [[0.8, 0.22], [0.22, 0.5]];
//! let l: Mat2 = [[0.55, 0.0], [0.1458, 0.3354]]; // any L with L Lᵀ = D
//! let params = ModelParams::new(
//!     a,
//!     [0.1, 0.05],                   // μ
//!     l,
//!     [0.4, -0.1],                   // m₀
//!     [[0.7, 0.15], [0.15, 0.45]],   // P₀
//!     [0.2, -0.12],                  // u₀
//!     0.0,                           // t₀
//! );
//! let mut engine = Engine::new(params).expect("admissible parameters");
//!
//! // Detailed observation step: prior, posterior and innovation (Thm 5–7).
//! let step = engine
//!     .process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
//!     .unwrap();
//! let innov = step.innovation.expect("observations emit an innovation");
//! assert!(innov.log_density.is_finite() && innov.s > 0.0);
//!
//! // Forcing change and read emission at the same timestamp (§2.1 Def. 1).
//! engine.process(Record::set_input(1.0, [0.0, 0.0])).unwrap();
//! let reading = engine.process(Record::read(1.0)).unwrap().unwrap();
//! println!("m = {:?}, P = {:?}", reading.m, reading.p);
//!
//! // Constant-memory calibration diagnostics (Thm 7).
//! assert_eq!(engine.innovation_diagnostics().count(), 1);
//! ```
//!
//! ## Design guarantees
//!
//! * Fixed-size state, allocation-free record processing: `Θ(n)` total work,
//!   `O(1)` working memory for `n` records (Thm 10).
//! * Transactional record semantics: rejected records and rejected batches
//!   leave the state unchanged (§6.1).
//! * Scale-aware tolerance policy; sub-tolerance asymmetry is corrected and
//!   recorded, indefinite covariances are reported failures, never silently
//!   forced to PSD (§6.3).
//! * No third-party dependencies; `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

pub mod adapter;
pub mod calibration;
pub mod diagnostics;
pub mod engine;
pub mod equilibrium;
pub mod error;
pub mod estimation;
pub mod facade;
pub mod linalg;
pub mod params;
pub mod records;
pub mod spectral;
pub mod sqrt_filter;
pub mod state;
pub mod tolerance;
pub mod transition;

pub use adapter::{observe_with_offset, remove_offset, WhitenedPair};
pub use calibration::{
    calibrate, calibration_log_likelihood, congruence_aligned_errors, congruence_alignment,
    eigenvalue_relative_error, is_observable, is_observable_schedule, likelihood_invariance_error,
    minimize, model_from_factor_vec, negative_log_likelihood_or_penalty, observability_matrix,
    observation_count, parameter_recovery_study, predictive_log_density_per_observation,
    simulate_observation_stream, CalibrationResult, CoordinateTransform, FactorParams,
    ObservationDesign, ObservationStream, OptimizeResult, OptimizerConfig, SdeSimulator,
    StudyConfig, StudyReport, FACTOR_VECTOR_LEN,
};
pub use diagnostics::{sanitize_covariance, InnovationDiagnostics, NumericalDiagnostics};
pub use engine::{Engine, EngineState, ScalarObservation, StepOutcome, TimestampFrame};
pub use equilibrium::{
    contraction_factor, equilibrium_point, lyapunov_residual, stationary_covariance,
    stationary_residual,
};
pub use error::{Error, Result};
pub use estimation::{
    assimilate, assimilate_standard, covariance_reduction, observe_update,
    predict_mean_equilibrium, predict_piecewise, predict_step, predictive_distribution,
    predictive_measurement, ForcingSegment, Innovation, PosteriorUpdate, Prediction,
};
pub use linalg::{Mat2, Vec2};
pub use params::ModelParams;
pub use records::{Reading, Record, RecordKind};
pub use spectral::{reconstruct, Spectral};
pub use sqrt_filter::{sqrt_assimilate, sqrt_predict_step, SqrtStepOutcome, SquareRootEngine};
pub use state::{GaussianState, PredictiveDistribution};
pub use tolerance::Tolerance;
pub use transition::Transition;

/// The ergonomic import for downstream consumers.
///
/// One line — `use emotion_engine::prelude::*;` — brings in the model
/// parameters, the record language, both streaming estimators, the prediction
/// and diagnostics surface, the calibration entry points and the error type.
/// It is a curated subset of [`facade`], chosen so that a *streaming* consumer
/// never needs a second import while staying free of name collisions.
///
/// Use [`facade`] directly when you also need the Component I substrate, the
/// linear-algebra helpers or the empirical-study types.
///
/// ```
/// use emotion_engine::prelude::*;
///
/// let params = ModelParams::new(
///     [[0.8, 0.22], [0.22, 0.5]],
///     [0.1, 0.05],
///     [[0.5477, 0.0], [0.1461, 0.4227]],
///     [0.4, -0.1],
///     [[0.7, 0.15], [0.15, 0.45]],
///     [0.2, -0.12],
///     0.0,
/// );
/// let mut engine = Engine::new(params)?;
/// engine.process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))?;
/// let reading = engine.process(Record::read(1.0))?.expect("read emits");
/// assert!(reading.tau == 1.0);
/// # Ok::<(), Error>(())
/// ```
pub mod prelude {
    pub use crate::adapter::{observe_with_offset, remove_offset, WhitenedPair};
    pub use crate::calibration::{calibrate, FactorParams, OptimizerConfig, FACTOR_VECTOR_LEN};
    pub use crate::diagnostics::{InnovationDiagnostics, NumericalDiagnostics};
    pub use crate::engine::{Engine, EngineState, ScalarObservation, StepOutcome, TimestampFrame};
    pub use crate::error::{Error, Result};
    pub use crate::estimation::{ForcingSegment, Innovation};
    pub use crate::facade::{StreamingEngine, VERSION};
    pub use crate::linalg::{Mat2, Vec2};
    pub use crate::params::ModelParams;
    pub use crate::records::{Reading, Record, RecordKind};
    pub use crate::sqrt_filter::SquareRootEngine;
    pub use crate::state::{GaussianState, PredictiveDistribution};
    pub use crate::tolerance::Tolerance;
}
