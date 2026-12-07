//! Bounded FIFO short-term memory: explicit time, decay, interference and rehearsal.
//!
//! This crate implements Vol. II (*A Mathematical Architecture for Short-Term Memory*).
//! RAM mutations on [`Memory`] are immediate; durable `.stmem` snapshots are added
//! through explicit commit operations.
#![forbid(unsafe_code)]

mod chunk;
mod config;
mod memory;
mod persistence;

pub use chunk::{Chunk, Items};
pub use config::{Config, Decay};
pub use memory::{Admission, ChunkStatus, DownstreamSink, FifoIter, Memory, Stats};
pub use persistence::{BankState, Recovery, Store};

use std::fmt;

/// Errors leave [`Memory`] unchanged without exposing partially validated data.
#[derive(Debug)]
pub enum Error {
    /// Invalid model, capacity or resource bound.
    Config(&'static str),
    /// A chunk violates an enforced bound or encoding invariant.
    Chunk(&'static str),
    /// Time predates the last accepted mutation.
    ClockRegression,
    /// No resident chunk has this identity.
    NotFound,
    /// A semantic ID, exposure count or generation would overflow.
    Exhausted,
    /// Another cooperating handle holds the exclusive file lock.
    Busy,
    /// Invalid or unsupported persistent data.
    Corrupt(&'static str),
    /// A previous commit failed; drop and reopen to resolve durable state.
    Poisoned,
    /// Operating system I/O failure.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(s) => write!(f, "invalid configuration: {s}"),
            Self::Chunk(s) => write!(f, "invalid chunk: {s}"),
            Self::ClockRegression => f.write_str("clock regressed behind last mutation"),
            Self::NotFound => f.write_str("chunk not found"),
            Self::Exhausted => f.write_str("semantic counter exhausted"),
            Self::Busy => f.write_str("store is exclusively locked"),
            Self::Corrupt(s) => write!(f, "corrupt store: {s}"),
            Self::Poisoned => f.write_str("uncertain commit: close and reopen store"),
            Self::Io(e) => write!(f, "I/O: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Component result type.
pub type Result<T> = std::result::Result<T, Error>;

/// Current Unix nanoseconds; fails rather than truncating or wrapping.
pub fn unix_now() -> Result<u64> {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| Error::ClockRegression)?;
    u64::try_from(d.as_nanos()).map_err(|_| Error::Exhausted)
}
