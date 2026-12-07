//! Error model.
//!
//! Every fallible operation in the crate returns [`Result<T>`]. Errors are
//! structured (callers can match on the variant to recover programmatically)
//! and carry enough context to be actionable in logs.

use std::fmt;
use std::io;
use std::path::PathBuf;

use crate::modality::Modality;
use crate::time::Timestamp;

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, SensoryError>;

/// All errors produced by the sensory memory system.
#[derive(Debug)]
#[non_exhaustive]
pub enum SensoryError {
    /// A configuration parameter violates the specification or engineering limits.
    InvalidConfig(String),

    /// The stimulus payload exceeds the modality's configured slot payload size.
    PayloadTooLarge {
        /// Target modality.
        modality: Modality,
        /// Offered payload length in bytes.
        len: usize,
        /// Maximum payload length accepted by this modality.
        max: usize,
    },

    /// The stimulus intensity is not a finite number in `(0, 1]`.
    InvalidIntensity(f32),

    /// The stimulus initial activation `A₀` is below the retrievability threshold
    /// `ε` (Axiom 3.4): it would never be retrievable, so it is not registered.
    BelowThreshold {
        /// Target modality.
        modality: Modality,
        /// Offered initial activation.
        intensity: f32,
        /// Threshold of the modality.
        epsilon: f64,
    },

    /// An onset timestamp precedes the latest onset already registered in the
    /// modality. Ring order is arrival order; onsets must be non-decreasing.
    TimeRegression {
        /// Target modality.
        modality: Modality,
        /// Offered onset.
        onset: Timestamp,
        /// Latest onset already registered.
        last: Timestamp,
    },

    /// An I/O operation on the backing store failed.
    Io {
        /// What the system was doing.
        context: &'static str,
        /// Underlying OS error.
        source: io::Error,
    },

    /// The backing file is structurally invalid (bad magic, checksum, geometry).
    Corrupt(String),

    /// The backing file uses an unsupported format version.
    UnsupportedVersion {
        /// Major version found in the file.
        major: u16,
        /// Minor version found in the file.
        minor: u16,
    },

    /// The backing file's parameters differ from the requested configuration
    /// and the open policy forbids adopting them.
    IncompatibleParameters(String),

    /// Another process (or another handle in this process) holds the store lock.
    Locked(PathBuf),

    /// `create_new` was requested but the file already exists.
    AlreadyExists(PathBuf),

    /// The file does not exist and creation was not requested.
    NotFound(PathBuf),

    /// A mutation was attempted on a system opened read-only.
    ReadOnly,
}

impl SensoryError {
    pub(crate) fn io(context: &'static str, source: io::Error) -> Self {
        SensoryError::Io { context, source }
    }

    /// Stable machine-readable error code (used by the C ABI and the CLI).
    pub fn code(&self) -> i32 {
        match self {
            SensoryError::InvalidConfig(_) => -1,
            SensoryError::InvalidIntensity(_) => -1,
            SensoryError::Io { .. } => -2,
            SensoryError::Corrupt(_) => -3,
            SensoryError::UnsupportedVersion { .. } => -3,
            SensoryError::Locked(_) => -4,
            SensoryError::PayloadTooLarge { .. } => -5,
            SensoryError::BelowThreshold { .. } => -6,
            SensoryError::TimeRegression { .. } => -8,
            SensoryError::IncompatibleParameters(_) => -9,
            SensoryError::AlreadyExists(_) => -10,
            SensoryError::NotFound(_) => -11,
            SensoryError::ReadOnly => -12,
        }
    }
}

impl fmt::Display for SensoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SensoryError::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            SensoryError::PayloadTooLarge { modality, len, max } => write!(
                f,
                "{modality} payload of {len} bytes exceeds the slot payload limit of {max} bytes"
            ),
            SensoryError::InvalidIntensity(v) => {
                write!(f, "stimulus intensity {v} is not a finite value in (0, 1]")
            }
            SensoryError::BelowThreshold {
                modality,
                intensity,
                epsilon,
            } => write!(
                f,
                "{modality} stimulus intensity {intensity} is below the retrievability threshold {epsilon}"
            ),
            SensoryError::TimeRegression {
                modality,
                onset,
                last,
            } => write!(
                f,
                "{modality} onset {} ns precedes the latest registered onset {} ns",
                onset.as_nanos(),
                last.as_nanos()
            ),
            SensoryError::Io { context, source } => write!(f, "I/O error while {context}: {source}"),
            SensoryError::Corrupt(msg) => write!(f, "corrupt sensory store: {msg}"),
            SensoryError::UnsupportedVersion { major, minor } => {
                write!(f, "unsupported .smem format version {major}.{minor}")
            }
            SensoryError::IncompatibleParameters(msg) => {
                write!(f, "store parameters are incompatible with the configuration: {msg}")
            }
            SensoryError::Locked(p) => write!(f, "sensory store {} is locked by another handle", p.display()),
            SensoryError::AlreadyExists(p) => write!(f, "sensory store {} already exists", p.display()),
            SensoryError::NotFound(p) => write!(f, "sensory store {} does not exist", p.display()),
            SensoryError::ReadOnly => f.write_str("sensory memory was opened read-only"),
        }
    }
}

impl std::error::Error for SensoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SensoryError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
