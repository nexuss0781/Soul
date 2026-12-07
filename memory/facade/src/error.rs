//! Error model for the façade.
//!
//! Every subsystem has its own error type. Hosts integrating an AGI should not
//! have to match four unrelated enums, so the façade normalises all of them into
//! one [`MemoryError`] that keeps the *source subsystem*, the *stable error code*,
//! the *layer* and — wherever the subsystem exposes one — its **raw code**, so
//! that callers can still branch on the original detail.
//!
//! Stable contract for machine callers:
//!
//! * every error has a [`MemoryError::code`] (a stable `&'static str`);
//! * every error has an [`MemoryError::layer`] naming the subsystem that failed;
//! * [`MemoryError::retryable`] is `true` only for transient lock contention and
//!   for a poisoned handle whose durable state may still be recovered by reopening;
//! * a rejected mutating call leaves the subsystem unchanged (this is a property
//!   of the four engines, not of the façade).
//!
//! The numeric [`MemoryError::layer_code`] keeps compatibility with the shipped
//! C ABI (`sensory_memory.h`), where sensory errors carry negative codes.

use std::fmt;

use crate::layer::Layer;

/// Everything the façade can fail with.
#[derive(Debug)]
pub enum MemoryError {
    /// The sensory subsystem rejected the call.
    Sensory(sensory_memory::SensoryError),
    /// The short-term subsystem rejected the call.
    ShortTerm(short_term_memory::Error),
    /// The working-memory subsystem rejected the call.
    Working(working_memory::Error),
    /// The long-term subsystem rejected the call.
    LongTerm(long_term_memory::Error),
    /// A façade-level validation failed before any subsystem was touched.
    Invalid {
        /// The façade layer the request targeted.
        layer: Layer,
        /// Human-readable reason. Never contains payload bytes.
        reason: &'static str,
    },
    /// The durable handle is unusable until it is reopened (a previous commit
    /// had an uncertain outcome). The committed state on disk is authoritative.
    Poisoned {
        /// The façade layer whose handle must be reopened.
        layer: Layer,
    },
    /// Another handle holds the exclusive store lock.
    Locked {
        /// The façade layer whose store is locked.
        layer: Layer,
    },
    /// The durable store is structurally invalid or failed integrity checks.
    Corrupt {
        /// The façade layer of the damaged store.
        layer: Layer,
        /// What failed validation.
        detail: &'static str,
    },
    /// A durable write of the working or long-term subsystem failed. The store
    /// must be reopened before further durable use.
    Io {
        /// The façade layer that failed.
        layer: Layer,
        /// What the subsystem was doing.
        detail: &'static str,
        /// The underlying operating-system error, if the subsystem kept it.
        source: Option<std::io::Error>,
    },
    /// The addressed item does not exist (or no longer exists).
    NotFound {
        /// The façade layer that was addressed.
        layer: Layer,
    },
}

impl MemoryError {
    /// Builds a façade validation error for `layer`.
    pub(crate) const fn invalid(layer: Layer, reason: &'static str) -> Self {
        Self::Invalid { layer, reason }
    }

    /// The subsystem that produced the failure.
    pub const fn layer(&self) -> Layer {
        match self {
            Self::Sensory(e) => Layer::from_sensory_error(e),
            Self::ShortTerm(_) => Layer::ShortTerm,
            Self::Working(_) => Layer::Working,
            Self::LongTerm(_) => Layer::LongTerm,
            Self::Invalid { layer, .. }
            | Self::Poisoned { layer }
            | Self::Locked { layer }
            | Self::Corrupt { layer, .. }
            | Self::Io { layer, .. }
            | Self::NotFound { layer } => *layer,
        }
    }

    /// Stable machine-readable code. This string is part of the public API
    /// contract documented in `Documentation/API-REFERENCE.md`.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Sensory(e) => match e {
                sensory_memory::SensoryError::InvalidConfig(_) => "sensory.invalid_config",
                sensory_memory::SensoryError::InvalidIntensity(_) => "sensory.invalid_intensity",
                sensory_memory::SensoryError::PayloadTooLarge { .. } => "sensory.payload_too_large",
                sensory_memory::SensoryError::BelowThreshold { .. } => "sensory.below_threshold",
                sensory_memory::SensoryError::TimeRegression { .. } => "sensory.time_regression",
                sensory_memory::SensoryError::Io { .. } => "sensory.io",
                sensory_memory::SensoryError::Corrupt(_) => "sensory.corrupt",
                sensory_memory::SensoryError::UnsupportedVersion { .. } => {
                    "sensory.unsupported_version"
                }
                sensory_memory::SensoryError::IncompatibleParameters(_) => {
                    "sensory.incompatible_parameters"
                }
                sensory_memory::SensoryError::Locked(_) => "sensory.locked",
                sensory_memory::SensoryError::AlreadyExists(_) => "sensory.already_exists",
                sensory_memory::SensoryError::NotFound(_) => "sensory.not_found",
                sensory_memory::SensoryError::ReadOnly => "sensory.read_only",
                // `SensoryError` is `#[non_exhaustive]`: a future variant must not
                // break the façade, so it degrades to one stable catch-all code.
                _ => "sensory.other",
            },
            Self::ShortTerm(e) => match e {
                short_term_memory::Error::Config(_) => "stm.invalid_config",
                short_term_memory::Error::Chunk(_) => "stm.invalid_chunk",
                short_term_memory::Error::ClockRegression => "stm.clock_regression",
                short_term_memory::Error::NotFound => "stm.not_found",
                short_term_memory::Error::Exhausted => "stm.exhausted",
                short_term_memory::Error::Busy => "stm.locked",
                short_term_memory::Error::Corrupt(_) => "stm.corrupt",
                short_term_memory::Error::Poisoned => "stm.poisoned",
                short_term_memory::Error::Io(_) => "stm.io",
            },
            Self::Working(e) => match e {
                working_memory::Error::Invalid(_) => "wm.invalid",
                working_memory::Error::ClockRegression => "wm.clock_regression",
                working_memory::Error::NotFound => "wm.not_found",
                working_memory::Error::Inhibited => "wm.inhibited",
                working_memory::Error::Conflict => "wm.conflict",
                working_memory::Error::Exhausted => "wm.exhausted",
                working_memory::Error::Busy => "wm.locked",
                working_memory::Error::Corrupt(_) => "wm.corrupt",
                working_memory::Error::Poisoned => "wm.poisoned",
                working_memory::Error::Io(_) => "wm.io",
            },
            Self::LongTerm(e) => match e {
                long_term_memory::Error::Invalid(_) => "ltm.invalid",
                long_term_memory::Error::ClockRegression => "ltm.clock_regression",
                long_term_memory::Error::NotFound => "ltm.not_found",
                long_term_memory::Error::Exhausted => "ltm.exhausted",
                long_term_memory::Error::Busy => "ltm.locked",
                long_term_memory::Error::Corrupt(_) => "ltm.corrupt",
                long_term_memory::Error::Poisoned => "ltm.poisoned",
                long_term_memory::Error::Io(_) => "ltm.io",
            },
            Self::Invalid { .. } => "facade.invalid",
            Self::Poisoned { .. } => "facade.poisoned",
            Self::Locked { .. } => "facade.locked",
            Self::Corrupt { .. } => "facade.corrupt",
            Self::Io { .. } => "facade.io",
            Self::NotFound { .. } => "facade.not_found",
        }
    }

    /// Numeric code for transports that predate the string codes. Sensory codes
    /// follow the shipped C ABI (`sensory_memory.h`); the other subsystems share
    /// a common negative range.
    pub fn layer_code(&self) -> i32 {
        match self {
            Self::Sensory(e) => e.code(),
            Self::ShortTerm(e) => match e {
                short_term_memory::Error::Config(_) | short_term_memory::Error::Chunk(_) => -1,
                short_term_memory::Error::ClockRegression => -8,
                short_term_memory::Error::NotFound => -11,
                short_term_memory::Error::Exhausted => -14,
                short_term_memory::Error::Busy => -4,
                short_term_memory::Error::Corrupt(_) => -3,
                short_term_memory::Error::Poisoned => -15,
                short_term_memory::Error::Io(_) => -2,
            },
            Self::Working(e) => match e {
                working_memory::Error::Invalid(_) => -1,
                working_memory::Error::ClockRegression => -8,
                working_memory::Error::NotFound => -11,
                working_memory::Error::Inhibited => -16,
                working_memory::Error::Conflict => -17,
                working_memory::Error::Exhausted => -14,
                working_memory::Error::Busy => -4,
                working_memory::Error::Corrupt(_) => -3,
                working_memory::Error::Poisoned => -15,
                working_memory::Error::Io(_) => -2,
            },
            Self::LongTerm(e) => match e {
                long_term_memory::Error::Invalid(_) => -1,
                long_term_memory::Error::ClockRegression => -8,
                long_term_memory::Error::NotFound => -11,
                long_term_memory::Error::Exhausted => -14,
                long_term_memory::Error::Busy => -4,
                long_term_memory::Error::Corrupt(_) => -3,
                long_term_memory::Error::Poisoned => -15,
                long_term_memory::Error::Io(_) => -2,
            },
            Self::Invalid { .. } => -1,
            Self::Poisoned { .. } => -15,
            Self::Locked { .. } => -4,
            Self::Corrupt { .. } => -3,
            Self::Io { .. } => -2,
            Self::NotFound { .. } => -11,
        }
    }

    /// Whether a retry of the same call can succeed without operator action.
    ///
    /// Lock contention is transient. Everything else needs a state change
    /// first: `poisoned` and `io` require reopening the durable handle,
    /// `corrupt` requires operator repair, and validation errors require
    /// different input.
    pub const fn retryable(&self) -> bool {
        matches!(self, Self::Locked { .. })
            || matches!(self, Self::ShortTerm(short_term_memory::Error::Busy))
            || matches!(self, Self::Working(working_memory::Error::Busy))
            || matches!(self, Self::LongTerm(long_term_memory::Error::Busy))
            || matches!(self, Self::Sensory(sensory_memory::SensoryError::Locked(_)))
    }

    /// The raw error produced by the underlying subsystem, rendered with its own
    /// `Display` implementation. Useful for logs and for the `memctl` CLI.
    pub fn raw_message(&self) -> String {
        match self {
            Self::Sensory(e) => e.to_string(),
            Self::ShortTerm(e) => e.to_string(),
            Self::Working(e) => e.to_string(),
            Self::LongTerm(e) => e.to_string(),
            Self::Invalid { layer, reason } => format!("{layer}: {reason}"),
            Self::Poisoned { layer } => {
                format!("{layer}: durable handle poisoned; reopen the store")
            }
            Self::Locked { layer } => format!("{layer}: store is exclusively locked"),
            Self::Corrupt { layer, detail } => format!("{layer}: corrupt store: {detail}"),
            Self::Io { layer, detail, source } => match source {
                Some(e) => format!("{layer}: I/O failure during {detail}: {e}"),
                None => format!("{layer}: I/O failure during {detail}"),
            },
            Self::NotFound { layer } => format!("{layer}: item not found"),
        }
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}: {}", self.code(), self.layer(), self.raw_message())
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sensory(e) => Some(e),
            Self::ShortTerm(e) => Some(e),
            Self::Working(e) => Some(e),
            Self::LongTerm(e) => Some(e),
            Self::Io { source, .. } => {
                source.as_ref().map(|e| e as &(dyn std::error::Error + 'static))
            }
            _ => None,
        }
    }
}

impl From<sensory_memory::SensoryError> for MemoryError {
    fn from(e: sensory_memory::SensoryError) -> Self {
        Self::Sensory(e)
    }
}

impl From<short_term_memory::Error> for MemoryError {
    fn from(e: short_term_memory::Error) -> Self {
        Self::ShortTerm(e)
    }
}

impl From<working_memory::Error> for MemoryError {
    fn from(e: working_memory::Error) -> Self {
        Self::Working(e)
    }
}

impl From<long_term_memory::Error> for MemoryError {
    fn from(e: long_term_memory::Error) -> Self {
        Self::LongTerm(e)
    }
}

/// Façade result alias.
pub type Result<T> = std::result::Result<T, MemoryError>;
