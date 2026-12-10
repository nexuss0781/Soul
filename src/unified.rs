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
pub mod checkpoint;
pub mod config;
pub mod error;
pub mod metacognition;
pub mod passive;

pub use agent::{
    AffectState, HealthReport, LessonOutcome, PendingStep, StepReport, UnifiedAgent,
    LESSON_ENV_SEED, LESSON_STAGES,
};
pub use checkpoint::{OpenReport, UnifiedCheckpoint, MODEL_SNAPSHOT_FILE, MODEL_SYMBOLS_FILE};
pub use config::UnifiedConfig;
pub use error::{AgentError, AgentResult};
pub use metacognition::{
    Effect, HaltReason, Metacognition, OpEnvelope, Permission, ProbeGate, FORBIDDEN_TOOLS,
    TOOL_NAMES,
};
pub use passive::{passive_episode, Percept, TextChannel, PASSIVE_STAGE};
