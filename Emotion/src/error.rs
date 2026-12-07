//! Error types for the emotion engine.
//!
//! The engine follows the transaction semantics of paper §6.1: a rejected
//! record or a rejected initialization is a **reported failure**, never a
//! fabricated result. Every variant here corresponds to a condition the
//! specification requires to be rejected explicitly.

use std::fmt;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong during validation or record processing.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Model parameters violate §2.1 / §6.1 (non-finite, non-symmetric,
    /// non-positive-definite `A`, non-PSD `D` or `P₀`, ...).
    InvalidParameters(String),
    /// A record payload is malformed (non-finite components, `r ≤ 0`, ...).
    InvalidRecord(String),
    /// A record timestamp precedes the current engine time. Per §6.1 late
    /// records must be rejected or ordered upstream; silently applying an old
    /// measurement is incorrect.
    TimestampRegression {
        /// Timestamp supplied by the record.
        tau: f64,
        /// Timestamp currently held by the engine.
        current: f64,
    },
    /// An observation variance must be strictly positive (§2.2).
    InvalidVariance {
        /// The rejected value.
        r: f64,
    },
    /// A finite value was expected but a non-finite (`NaN` or `±∞`) value was
    /// produced or supplied (§6.1, §6.3).
    NonFinite {
        /// What the value is used for.
        context: &'static str,
        /// The offending value.
        value: f64,
    },
    /// A covariance failed the declared symmetry/PSD tolerance check
    /// (§6.1, §6.3). The engine does not silently force an indefinite
    /// covariance to PSD.
    CovarianceNotPsd {
        /// Context of the rejected covariance.
        context: String,
    },
    /// A candidate quantity overflowed numerically (§6.3). Reported as a
    /// failure, not corrected silently.
    NumericalOverflow {
        /// Context of the overflowed quantity.
        context: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidParameters(msg) => write!(f, "invalid model parameters: {msg}"),
            Error::InvalidRecord(msg) => write!(f, "invalid record: {msg}"),
            Error::TimestampRegression { tau, current } => write!(
                f,
                "timestamp regression: record at tau={tau} precedes current time t={current}"
            ),
            Error::InvalidVariance { r } => {
                write!(f, "observation variance must be > 0, got r={r}")
            }
            Error::NonFinite { context, value } => {
                write!(f, "non-finite value {value} in {context}")
            }
            Error::CovarianceNotPsd { context } => {
                write!(
                    f,
                    "covariance failed the PSD/symmetry tolerance check: {context}"
                )
            }
            Error::NumericalOverflow { context } => {
                write!(f, "numerical overflow while computing {context}")
            }
        }
    }
}

impl std::error::Error for Error {}
