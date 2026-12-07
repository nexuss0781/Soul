//! Bounded working memory: phonological loop, visuospatial sketchpad,
//! executive control and episodic binding. Time is explicit in nanoseconds.
//! RAM changes are immediate; [`Store::transaction`] adds durable atomic snapshots.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod executive;
mod memory;
mod persistence;
mod value;

pub use executive::{Executive, Modality, Task};
pub use memory::{Admission, Binding, BindingId, Item, ItemId, Manipulation, Memory, Stats};
pub use persistence::{Recovery, Store, BANK_SIZE, FILE_SIZE};
pub use value::{Atom, Payload, ATOM_BYTES, CAPACITY};

/// Two-second phonological articulation/decay window, in nanoseconds.
pub const WINDOW_NS: u64 = 2_000_000_000;

/// Engine errors. Rejected RAM operations leave all state unchanged.
#[derive(Debug)]
pub enum Error {
    /// Invalid value or operation.
    Invalid(&'static str),
    /// Mutation or read time precedes the last accepted mutation.
    ClockRegression,
    /// Identity is absent or stale.
    NotFound,
    /// Executive has inhibited this subsystem.
    Inhibited,
    /// Two tasks require the same modality.
    Conflict,
    /// A non-reusable identity or generation is exhausted.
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
            Self::Inhibited => f.write_str("subsystem inhibited"),
            Self::Conflict => f.write_str("same-modality task conflict"),
            Self::Exhausted => f.write_str("identity/generation exhausted"),
            Self::Busy => f.write_str("store busy"),
            Self::Corrupt(s) => write!(f, "corrupt working memory: {s}"),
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

/// Uncapped word-length formula from the paper. Physical capacity remains four.
pub fn word_capacity(articulation_ns: u64) -> Result<u64> {
    if articulation_ns == 0 {
        return Err(Error::Invalid("zero articulation time"));
    }
    Ok(WINDOW_NS / articulation_ns)
}
