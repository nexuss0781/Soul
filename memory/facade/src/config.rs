//! Configuration of the whole memory system.

use std::path::{Path, PathBuf};

use sensory_memory::Durability as SenseDurability;
use sensory_memory::{AttentionRequest, RecoveryPolicy, SensoryConfig};

use crate::layer::Layer;

/// Durability selection for the layers that commit durably.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StoreDurability {
    /// Mutations live in RAM and are committed when the host asks
    /// ([`crate::MemorySystems::commit`]).
    ///
    /// * sensory: `fdatasync` on flush/close only (`Durability::Buffered`);
    /// * short-term: a `.stmem` commit writes the next generation only when
    ///   asked;
    /// * working and long-term: **every mutation is still durable**, because
    ///   their only durable interface is a synchronous transaction. Nothing is
    ///   lost, but each mutation pays one sync.
    #[default]
    Cached,
    /// Every mutation is followed by a synchronous commit where the layer
    /// supports one (sensory `Durability::EveryWrite`; short-term bank commit;
    /// working and long-term transactions). Lowest latency exposure, highest
    /// cost per call.
    EveryWrite,
}

/// Where the memory system keeps its durable state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Persistence {
    /// Everything lives in RAM. Nothing is written to disk; a process restart
    /// starts from an empty architecture.
    #[default]
    Volatile,
    /// Every layer is backed by its native durable format inside `dir`:
    /// `memory.smem`, `memory.stmem`, `memory.wmem`, `memory.ltm`.
    Persistent {
        /// Directory that holds the four store files.
        dir: PathBuf,
        /// Commit policy for the layers that support one.
        durability: StoreDurability,
    },
}

impl Persistence {
    /// A durable configuration rooted at `dir` with cached commits.
    pub fn dir(dir: impl Into<PathBuf>) -> Self {
        Self::Persistent { dir: dir.into(), durability: StoreDurability::Cached }
    }

    /// A durable configuration whose every mutation is synced.
    pub fn dir_every_write(dir: impl Into<PathBuf>) -> Self {
        Self::Persistent { dir: dir.into(), durability: StoreDurability::EveryWrite }
    }

    /// Whether the system writes to disk.
    pub const fn is_persistent(&self) -> bool {
        matches!(self, Self::Persistent { .. })
    }

    /// The directory, if persistent.
    pub fn dir_path(&self) -> Option<&Path> {
        match self {
            Self::Volatile => None,
            Self::Persistent { dir, .. } => Some(dir),
        }
    }

    /// Durability policy, if persistent.
    pub const fn durability(&self) -> StoreDurability {
        match self {
            Self::Volatile => StoreDurability::Cached,
            Self::Persistent { durability, .. } => *durability,
        }
    }

    /// Path of one layer's store file.
    pub fn path(&self, layer: Layer) -> Option<PathBuf> {
        let dir = self.dir_path()?;
        let name = match layer {
            Layer::Sensory => "memory.smem",
            Layer::ShortTerm => "memory.stmem",
            Layer::Working => "memory.wmem",
            Layer::LongTerm => "memory.ltm",
        };
        Some(dir.join(name))
    }

    /// The sensory engine's own durability selector for this policy.
    ///
    /// The façade maps [`StoreDurability::Cached`] onto the engine's buffered
    /// mode and [`StoreDurability::EveryWrite`] onto its sync-per-write mode, so
    /// the two vocabularies never diverge.
    pub const fn sensory_durability(&self) -> SenseDurability {
        match self.durability() {
            StoreDurability::Cached => SenseDurability::Buffered,
            StoreDurability::EveryWrite => SenseDurability::EveryWrite,
        }
    }
}

/// How sensory traces become short-term chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionPolicy {
    /// The attentional request used by [`crate::MemorySystems::pulse`] and
    /// [`crate::MemorySystems::observe`]. Defaults to canonical salience
    /// selection across all modalities, limited to Cowan's 4.
    pub request: AttentionRequest,
    /// How many attended traces are bound into one short-term chunk
    /// (1 = one chunk per trace). Must be within `1..=max_items` of the STM
    /// configuration (256 by default).
    pub chunk_size: usize,
    /// Whether this pipeline edge exists at all. When `false`, attention results
    /// are returned to the caller but nothing is written into short-term memory.
    pub transfer_to_short_term: bool,
    /// Whether attended traces are flagged as attended inside sensory memory.
    pub mark_attended: bool,
}

impl Default for AttentionPolicy {
    fn default() -> Self {
        Self {
            request: AttentionRequest::new(),
            chunk_size: 1,
            transfer_to_short_term: true,
            mark_attended: true,
        }
    }
}

impl AttentionPolicy {
    /// Validates the policy against the short-term configuration.
    pub fn validate(&self, max_items: usize) -> Result<(), &'static str> {
        if self.chunk_size == 0 || self.chunk_size > max_items {
            return Err("chunk_size must be within 1..=max_items");
        }
        if self.request.limit == 0 {
            return Err("attention limit must be at least 1");
        }
        Ok(())
    }
}

/// Complete configuration of a [`crate::MemorySystems`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MemoryConfig {
    /// Storage location and durability.
    pub persistence: Persistence,
    /// Sensory parameters (capacities, τ, ε, slot sizes) per modality.
    pub sensory: SensoryConfig,
    /// Short-term configuration (capacity 3..=9, byte and item bounds, decay model).
    pub short_term: short_term_memory::Config,
    /// Sensory → short-term pipeline policy.
    pub attention: AttentionPolicy,
    /// How sensory memory treats time that passed while the process was down.
    pub recovery: RecoveryPolicy,
    /// Whether the short-term store is opened read-only (inspection only).
    pub short_term_read_only: bool,
}
