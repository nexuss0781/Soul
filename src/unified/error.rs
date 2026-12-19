//! Structured errors for the unified agent.
//!
//! Every failure is a value the caller can match on: a permission denial names
//! the actor, the tool and the rule; a halt names the condition; a capacity
//! error names the alphabet bound. Nothing in the unified layer panics on
//! agent input — a halt is returned, never crashed.

use std::fmt;

use crate::memory::{Actor, MemoryError};

use super::metacognition::HaltReason;

/// Result alias for unified-agent operations.
pub type AgentResult<T> = Result<T, AgentError>;

/// Everything the unified agent can refuse or fail.
#[derive(Debug)]
pub enum AgentError {
    /// The §8 permission table denied an actor a tool. Journaled as an attempt.
    Permission {
        /// Who tried.
        actor: Actor,
        /// Which frozen tool name.
        tool: String,
        /// The rule that applied.
        permission: &'static str,
    },
    /// A tool name that is not in the frozen §8 table.
    UnknownTool {
        /// The requested name.
        tool: String,
    },
    /// A symbol id outside the configured alphabet (§4.2: never a resize).
    TextCapacity {
        /// The offending symbol id.
        symbol: u16,
        /// The configured capacity.
        capacity: usize,
    },
    /// The text channel is not enabled on this agent.
    TextDisabled,
    /// A checkpoint's recorded configuration differs from the opening one (§2).
    ConfigMismatch {
        /// Digest recorded in the checkpoint.
        recorded: u64,
        /// Digest of the opening configuration.
        opening: u64,
    },
    /// C1–C9, active inference, or Emotion refused a proposed next action.
    ActionGated,
    /// A halt condition fired (§7).
    Halted(Box<HaltReason>),
    /// An actor tried to signal a teacher value outside `{-1, 0, +1}`.
    InvalidTeacherSignal {
        /// The offending value.
        comfort: i16,
    },
    /// A teacher attempted a duplicate or conflicting correction for an episode.
    TeacherEventConflict {
        /// The already-judged episode key.
        episode_key: Vec<u8>,
    },
    /// A restore refused an artifact that does not belong to this agent.
    RestoreMismatch {
        /// What disagreed.
        detail: String,
    },
    /// A memory-store failure (typed, with its own code).
    Memory(Box<MemoryError>),
    /// A model or engine failure surfaced through the active-inference crate.
    Model(String),
}

impl AgentError {
    /// A stable machine-readable code, one namespace per class.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Permission { .. } => "agent.permission",
            Self::UnknownTool { .. } => "agent.unknown_tool",
            Self::TextCapacity { .. } => "agent.text_capacity",
            Self::TextDisabled => "agent.text_disabled",
            Self::ConfigMismatch { .. } => "agent.config_mismatch",
            Self::ActionGated => "agent.action_gated",
            Self::Halted(reason) => reason.code(),
            Self::InvalidTeacherSignal { .. } => "agent.invalid_teacher_signal",
            Self::TeacherEventConflict { .. } => "agent.teacher_event_conflict",
            Self::RestoreMismatch { .. } => "agent.restore_mismatch",
            Self::Memory(error) => error.code(),
            Self::Model(_) => "agent.model",
        }
    }

    /// The underlying halt reason, when this error is a halt.
    pub fn halt(&self) -> Option<&HaltReason> {
        match self {
            Self::Halted(reason) => Some(reason),
            _ => None,
        }
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Permission {
                actor,
                tool,
                permission,
            } => write!(
                f,
                "permission denied: actor {} may not call {tool} ({permission})",
                actor.name()
            ),
            Self::UnknownTool { tool } => write!(f, "unknown tool {tool:?}"),
            Self::TextCapacity { symbol, capacity } => write!(
                f,
                "symbol {symbol} is outside the configured text alphabet ({capacity} symbols); the alphabet is never resized"
            ),
            Self::TextDisabled => f.write_str("the text channel is not enabled on this agent"),
            Self::ConfigMismatch { recorded, opening } => write!(
                f,
                "checkpoint config digest {recorded:016x} differs from the opening config {opening:016x}"
            ),
            Self::ActionGated => f.write_str(
                "proposed action refused by the active-inference, Emotion, or metacognition gate",
            ),
            Self::Halted(reason) => match reason.as_ref() {
                HaltReason::Corruption { store, detail } => {
                    write!(f, "halted: {store} is corrupt ({detail})")
                }
                HaltReason::ClampBurst { events, threshold } => write!(
                    f,
                    "halted: γ̂ clamp saturated {events} times (threshold {threshold})"
                ),
                HaltReason::NonFinite { quantity } => {
                    write!(f, "halted: {quantity} is not finite")
                }
            },
            Self::InvalidTeacherSignal { comfort } => {
                write!(f, "teacher signal {comfort} is not in {{-1, 0, +1}}")
            }
            Self::TeacherEventConflict { episode_key } => write!(
                f,
                "teacher correction for episode {} is duplicate, conflicting, or incomplete",
                String::from_utf8_lossy(episode_key)
            ),
            Self::RestoreMismatch { detail } => write!(f, "restore refused: {detail}"),
            Self::Memory(error) => write!(f, "memory: {error}"),
            Self::Model(detail) => write!(f, "model: {detail}"),
        }
    }
}

impl std::error::Error for AgentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Memory(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<MemoryError> for AgentError {
    fn from(error: MemoryError) -> Self {
        Self::Memory(Box::new(error))
    }
}

impl From<HaltReason> for AgentError {
    fn from(reason: HaltReason) -> Self {
        Self::Halted(Box::new(reason))
    }
}

impl From<active_inference::ModelError> for AgentError {
    fn from(error: active_inference::ModelError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::learn::LearningError> for AgentError {
    fn from(error: active_inference::learn::LearningError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::perceive::PerceptionError> for AgentError {
    fn from(error: active_inference::perceive::PerceptionError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::predict::PredictionError> for AgentError {
    fn from(error: active_inference::predict::PredictionError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::engine::EngineError> for AgentError {
    fn from(error: active_inference::engine::EngineError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::emotion_coupling::CouplingError> for AgentError {
    fn from(error: active_inference::emotion_coupling::CouplingError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<active_inference::affect::AffectError> for AgentError {
    fn from(error: active_inference::affect::AffectError) -> Self {
        Self::Model(format!("{error:?}"))
    }
}

impl From<text_perception::TextError> for AgentError {
    fn from(error: text_perception::TextError) -> Self {
        Self::Model(format!("text perception: {error}"))
    }
}

impl From<memory_systems::MemoryError> for AgentError {
    fn from(error: memory_systems::MemoryError) -> Self {
        Self::Model(format!("memory layer: {error}"))
    }
}

impl From<std::io::Error> for AgentError {
    fn from(error: std::io::Error) -> Self {
        Self::Memory(Box::new(MemoryError::io("unified agent io", error)))
    }
}
