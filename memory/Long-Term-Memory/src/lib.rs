//! Long-term memory: explicit episodic/semantic and implicit
//! procedural/priming/conditioning stores with power-law forgetting.
//! Time is explicit in nanoseconds. RAM changes are immediate;
//! [`Store::transaction`] adds durable append-log commits.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod memory;
mod persistence;
mod value;

pub use memory::{
    decay_exponent, power_retention, predicted_time_secs, procedure_strength, ConditioningRecord,
    ExplicitRecord, Kind, Memory, PrimingRecord, ProcedureRecord, Stats, BASE_DECAY,
    CONSOLIDATION_NS, DAY_NS, PRACTICE_A, PRACTICE_B, PRACTICE_C, PRIME_DELTA_MS, RW_ALPHA,
    RW_BETA, RW_RATE, SPACING_D,
};
pub use persistence::{Recovery, Store, MAX_BATCH};
pub use value::{Key, Value, KEY_BYTES, VALUE_BYTES};

/// Engine errors. Rejected RAM operations leave all state unchanged.
#[derive(Debug)]
pub enum Error {
    /// Invalid value or operation.
    Invalid(&'static str),
    /// Mutation or read time precedes the last accepted mutation.
    ClockRegression,
    /// Identity is absent.
    NotFound,
    /// A non-reusable counter or generation is exhausted.
    Exhausted,
    /// Another cooperating handle owns the file lock.
    Busy,
    /// Persistent bytes fail integrity, version or semantic validation.
    Corrupt(&'static str),
    /// Uncertain durable write: drop and reopen before use.
    Poisoned,
    /// Operating system error.
    Io(std::io::Error),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "invalid input: {s}"),
            Self::ClockRegression => f.write_str("clock regression"),
            Self::NotFound => f.write_str("identity not found"),
            Self::Exhausted => f.write_str("counter/generation exhausted"),
            Self::Busy => f.write_str("store busy"),
            Self::Corrupt(s) => write!(f, "corrupt long-term memory: {s}"),
            Self::Poisoned => f.write_str("uncertain write; reopen store"),
            Self::Io(e) => write!(f, "I/O: {e}"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
/// Engine result.
pub type Result<T> = std::result::Result<T, Error>;

/// Current Unix nanoseconds, checked for overflow. Persisted deployments should
/// supply a host clock with a nondecreasing epoch across restarts.
pub fn unix_now() -> Result<u64> {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| Error::ClockRegression)?;
    u64::try_from(d.as_nanos()).map_err(|_| Error::Exhausted)
}
