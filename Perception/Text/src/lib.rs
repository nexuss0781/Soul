//! Discovers permanent handles for exact, opaque sample identities.
mod codec;
mod inventory;
mod signal;

pub use signal::Signal;
use std::collections::HashMap;
use std::fmt;

pub type SymbolId = u16;
pub const MAX_SYMBOLS: usize = 65_536;
pub const MAX_SAMPLE_BYTES: usize = 64;

#[derive(Debug)]
pub enum TextError {
    SampleTooLarge,
    CapacityExceeded,
    Corrupt(&'static str),
    Io(std::io::Error),
}

impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SampleTooLarge => f.write_str("sample exceeds capacity"),
            Self::CapacityExceeded => f.write_str("inventory exceeds capacity"),
            Self::Corrupt(reason) => write!(f, "corrupt inventory: {reason}"),
            Self::Io(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for TextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}
impl From<std::io::Error> for TextError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Perceived {
    pub symbol: SymbolId,
    pub novel: bool,
    /// Saturates at u32::MAX, never wraps.
    pub exposures: u32,
}

#[derive(Debug)]
struct Record {
    bytes: Vec<u8>,
    exposures: u32,
    first_ns: u64,
    last_ns: u64,
}

#[derive(Debug, Default)]
pub struct TextPerception {
    mapping: HashMap<Vec<u8>, SymbolId>,
    records: Vec<Record>,
    created_ns: Option<u64>,
}
