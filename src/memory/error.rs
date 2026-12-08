//! Typed errors for the lesson memory contract.
//!
//! Every failure carries the store that raised it and a stable, human-readable
//! detail string. The error type is deliberately small: it is converted to a
//! boxed [`std::error::Error`] at the `SoulModel` boundary so the integration
//! host keeps its existing `SoulResult<T>` shape.

use std::fmt;

/// Result alias for lesson-memory operations.
pub type MemoryResult<T> = Result<T, MemoryError>;

/// Everything that can go wrong inside [`crate::memory`].
#[derive(Debug)]
pub enum MemoryError {
    /// An operating-system failure with the operation that failed.
    Io {
        /// Short description of the failed operation.
        operation: &'static str,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A store's bytes failed integrity, magic, or semantic validation.
    Corrupt {
        /// Store name (`episode`, `episodes`, `traces`, `manifest`).
        store: &'static str,
        /// What was wrong, in words.
        detail: String,
    },
    /// An unknown major version; the store fails closed.
    Version {
        /// Store name.
        store: &'static str,
        /// Version found in the file.
        found: u16,
        /// Version this build supports.
        supported: u16,
    },
    /// A documented size limit was exceeded.
    Limit {
        /// What exceeded its bound.
        what: &'static str,
        /// The bound.
        limit: usize,
        /// The observed size.
        found: usize,
    },
    /// An episode key has an unrecoverable shape.
    Key(String),
    /// The manifest and the stores it indexes disagree.
    Manifest(String),
    /// A caller supplied an argument the contract rejects.
    Invalid(&'static str),
    /// The volatile sensory façade rejected an operation.
    Sensory(String),
}

impl MemoryError {
    /// Wraps an operating-system failure.
    pub fn io(operation: &'static str, source: std::io::Error) -> Self {
        Self::Io { operation, source }
    }

    /// A corruption report for `store`.
    pub fn corrupt(store: &'static str, detail: impl Into<String>) -> Self {
        Self::Corrupt {
            store,
            detail: detail.into(),
        }
    }

    /// Stable machine-readable code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Io { .. } => "memory.io",
            Self::Corrupt { store, .. } => match *store {
                "episode" => "memory.episode_corrupt",
                "episodes" => "memory.episodes_corrupt",
                "traces" => "memory.traces_corrupt",
                "manifest" => "memory.manifest_corrupt",
                _ => "memory.corrupt",
            },
            Self::Version { .. } => "memory.unsupported_version",
            Self::Limit { .. } => "memory.limit",
            Self::Key(_) => "memory.key",
            Self::Manifest(_) => "memory.manifest",
            Self::Invalid(_) => "memory.invalid",
            Self::Sensory(_) => "memory.sensory",
        }
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { operation, source } => write!(f, "{operation}: {source}"),
            Self::Corrupt { store, detail } => write!(f, "{store} store corrupt: {detail}"),
            Self::Version {
                store,
                found,
                supported,
            } => write!(
                f,
                "{store} store version {found} is not supported (this build reads version {supported})"
            ),
            Self::Limit { what, limit, found } => {
                write!(f, "{what} is {found} bytes, limit is {limit} bytes")
            }
            Self::Key(detail) => write!(f, "invalid episode key: {detail}"),
            Self::Manifest(detail) => write!(f, "manifest mismatch: {detail}"),
            Self::Invalid(detail) => write!(f, "invalid memory operation: {detail}"),
            Self::Sensory(detail) => write!(f, "sensory buffer: {detail}"),
        }
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
