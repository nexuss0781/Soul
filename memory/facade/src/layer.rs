//! The four cognitive layers of the architecture and their capability notes.
//!
//! The repository ships four independently verified engines. The façade keeps
//! them as four explicit layers rather than one opaque blob, because hosts need
//! to reason about *where* a fact lives and *how long* it survives:
//!
//! | Layer | Paper | Persisted by | Lifetime of a record |
//! |---|---|---|---|
//! | [`Layer::Sensory`] | Vol. I | `.smem` (fixed-slot ring) | exponential decay `A(t)=A₀e^{-t/τ}` |
//! | [`Layer::ShortTerm`] | Vol. II | `.stmem` (double bank) | Peterson/combined decay + interference |
//! | [`Layer::Working`] | Vol. III | `.wmem` (double bank) | two-second articulation window, no decay of content |
//! | [`Layer::LongTerm`] | Vol. IV | `.ltm` (append log) | power-law retention `R=(1+t)^-c` |

use std::fmt;
use std::str::FromStr;

/// One cognitive layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    /// Vol. I — iconic, echoic and haptic sensory buffers.
    Sensory,
    /// Vol. II — bounded FIFO short-term memory.
    ShortTerm,
    /// Vol. III — Baddeley working memory (phonological loop, sketchpad,
    /// executive, episodic buffer).
    Working,
    /// Vol. IV — explicit (episodic, semantic) and implicit (procedural,
    /// priming, conditioning) long-term memory.
    LongTerm,
}

impl Layer {
    /// Every layer, in pipeline order.
    pub const ALL: [Layer; 4] = [Layer::Sensory, Layer::ShortTerm, Layer::Working, Layer::LongTerm];

    /// Stable lower-case name, used in error codes, reports and CLI arguments.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sensory => "sensory",
            Self::ShortTerm => "short-term",
            Self::Working => "working",
            Self::LongTerm => "long-term",
        }
    }

    /// File extension of the layer's durable format, if it has one.
    pub const fn file_extension(self) -> Option<&'static str> {
        match self {
            Self::Sensory => Some("smem"),
            Self::ShortTerm => Some("stmem"),
            Self::Working => Some("wmem"),
            Self::LongTerm => Some("ltm"),
        }
    }

    /// Position of the layer in the sensory → long-term pipeline (`0..4`).
    pub const fn index(self) -> usize {
        match self {
            Self::Sensory => 0,
            Self::ShortTerm => 1,
            Self::Working => 2,
            Self::LongTerm => 3,
        }
    }

    /// Builds a layer from its [`Layer::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "sensory" | "sensory-memory" | "smem" => Some(Self::Sensory),
            "short-term" | "short" | "stm" | "stmem" => Some(Self::ShortTerm),
            "working" | "wm" | "wmem" => Some(Self::Working),
            "long-term" | "long" | "ltm" | "ltmem" => Some(Self::LongTerm),
            _ => None,
        }
    }
}

impl fmt::Display for Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Returned when a string does not name a layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseLayerError(pub String);

impl fmt::Display for ParseLayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown memory layer {:?} (expected one of: sensory, short-term, working, long-term)",
            self.0
        )
    }
}

impl std::error::Error for ParseLayerError {}

impl Layer {
    /// Maps a raw sensory error onto the layer that produced it.
    ///
    /// Every sensory engine error is raised by the sensory layer, so this is the
    /// identity; it exists so that the error normalisation in
    /// [`crate::MemoryError::layer`] reads as data flow rather than a constant.
    pub(crate) const fn from_sensory_error(_e: &sensory_memory::SensoryError) -> Self {
        Self::Sensory
    }
}

impl FromStr for Layer {
    type Err = ParseLayerError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| ParseLayerError(s.to_owned()))
    }
}
