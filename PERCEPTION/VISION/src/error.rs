//! Error contracts shared by all Vision work packages.

use std::fmt;

/// Errors reported by vision configuration, persistence, and stream-state APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisionError {
    /// A configuration field violates its declared domain.
    ///
    /// The string names the offending field (or the weight-sum group).
    ConfigInvalid(String),
    /// Persisted bytes are malformed or fail their integrity check.
    PersistenceCorrupt,
    /// The persisted checkpoint schema differs from the expected schema.
    PersistenceVersionMismatch {
        /// Schema version required by the implementation.
        expected_schema: u32,
        /// Schema version found in the checkpoint.
        found_schema: u32,
    },
    /// The requested operation is incompatible with the current stream state.
    StreamStateInvalid,
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigInvalid(field) => write!(f, "invalid configuration field `{field}`"),
            Self::PersistenceCorrupt => f.write_str("vision persistence data is corrupt"),
            Self::PersistenceVersionMismatch {
                expected_schema,
                found_schema,
            } => write!(
                f,
                "vision persistence schema mismatch: expected {expected_schema}, found {found_schema}"
            ),
            Self::StreamStateInvalid => f.write_str("vision stream state is invalid"),
        }
    }
}

impl std::error::Error for VisionError {}

#[cfg(test)]
mod tests {
    use super::VisionError;

    #[test]
    fn display_and_error_trait_cover_every_variant() {
        let errors = [
            VisionError::ConfigInvalid("H".to_owned()),
            VisionError::PersistenceCorrupt,
            VisionError::PersistenceVersionMismatch {
                expected_schema: 1,
                found_schema: 2,
            },
            VisionError::StreamStateInvalid,
        ];

        for error in errors {
            let _: &dyn std::error::Error = &error;
            assert!(!error.to_string().is_empty());
        }
        assert!(
            VisionError::ConfigInvalid("H".to_owned())
                .to_string()
                .contains('H')
        );
    }
}
