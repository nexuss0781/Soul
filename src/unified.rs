//! The unified module: one agent over the three pillars (design §1).
//!
//! Layout (a directory, not a single file — stated in the PR body as required):
//!
//! | File | Design section | Contents |
//! |---|---|---|
//! | `config.rs` | §2 | `UnifiedConfig`, the one canonical configuration |
//! | `agent.rs` | §1, §3, §5.4 | `UnifiedAgent`, the lesson loop, ownership R1–R3 |
//! | `passive.rs` | §4 | `TextChannel`, `observe`, `Percept`, stage-2 episodes |
//! | `checkpoint.rs` | §6 | `UnifiedCheckpoint` v2 composition + restore order |
//! | `metacognition.rs` | §5.2, §5.3, §7, §8 | envelopes, permissions, probes, halts |
//! | `error.rs` | §7/§8 | structured errors (permission, halt, capacity, config) |
//!
//! The pillars are **not forked**: `Emotion/**`, `memory/**` (the crates),
//! and every frozen `active_inference` module are untouched. The only
//! `active_inference` change is the additive `passive_text_model` preset
//! (§4.1) and its re-export.

pub mod agent;
mod automatic;
pub mod checkpoint;
pub mod config;
pub mod error;
pub mod metacognition;
pub mod passive;
mod placement;
pub mod readiness;
pub use placement::{MAX_PLACEMENT_FIELD_BYTES, PlacementKind, TeacherPlacementRequest};
pub mod tools;

pub use agent::{
    AffectState, HealthReport, LESSON_ENV_SEED, LESSON_STAGES, LessonOutcome, LessonToolStep,
    PendingStep, StepReport, TeacherReliabilityConfig, UnifiedAgent,
};
pub use checkpoint::{MODEL_SNAPSHOT_FILE, MODEL_SYMBOLS_FILE, OpenReport, UnifiedCheckpoint};
pub use config::UnifiedConfig;
pub use error::{AgentError, AgentResult};
pub use metacognition::{
    Effect, FORBIDDEN_TOOLS, HaltReason, Metacognition, OpEnvelope, Permission, ProbeGate,
    TOOL_NAMES,
};
pub use passive::{PASSIVE_STAGE, Percept, TextChannel, passive_episode};
pub use tools::{TOOL_CATALOG, dispatch};
