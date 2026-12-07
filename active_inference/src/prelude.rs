//! Prelude — curated glob imports for AGI substrates.
//!
//! ```rust
//! use active_inference::prelude::*;
//! ```
//!
//! The prelude gathers the facade entry points ([`Aimee`], [`AimeeConfig`],
//! [`AimeeError`], [`AimeeResult`]), the common component types, and the
//! `line_world` preset, so a single glob import covers the closed loop, the world
//! model, and the per-component runtime objects. For the complete API surface,
//! use the flat crate-root re-exports or the [`crate::facade`] wrappers; for the
//! continuous emotion substrate, use `active_inference::continuous`.

pub use crate::affect::Affect;
pub use crate::candidates::{BeamConfig, CandidateGenerator, CandidateSet};
pub use crate::efe::{EfeOptions, EfeParts};
pub use crate::emotion_coupling::EmotionCoupling;
pub use crate::engine::{ActionRule, Engine, EngineConfig, EngineStep};
pub use crate::facade::{Aimee, AimeeConfig, AimeeError, AimeeResult};
pub use crate::learn::{Learner, LearningConfig};
pub use crate::model::{
    Action, GenerativeModel, MutableGenerativeModel, Observation, Policy, Prob,
    SparseGenerativeModel, SparseVec, State, line_world,
};
pub use crate::perceive::OnlineFilter;
pub use crate::select::{PolicyPosterior, PolicySelector};
