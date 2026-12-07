//! Operational counters.
//!
//! Counters are plain integers owned by each modality store (mutated under
//! that store's lock, so no atomics are needed on the hot path) and are
//! snapshotted on demand.

use crate::modality::Modality;
use crate::persist::FileStats;

/// Counters of one modality store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModalityCounters {
    /// Stimuli successfully registered.
    pub registered: u64,
    /// Stimuli rejected (too large, sub-threshold, invalid, time regression, I/O).
    pub rejected: u64,
    /// Bytes of payload registered.
    pub payload_bytes: u64,
    /// Evictions of traces that were still retrievable (capacity displacement).
    pub displaced: u64,
    /// Evictions of traces that had already decayed below `ε`.
    pub decayed_evictions: u64,
    /// Indexed reads (`get`).
    pub reads: u64,
    /// Reads that returned a retrievable trace.
    pub hits: u64,
    /// Reads that found an empty or decayed slot.
    pub misses: u64,
    /// Traces transferred downstream by attention.
    pub attended: u64,
    /// Traces explicitly forgotten (tombstoned).
    pub forgotten: u64,
    /// Persistence write failures.
    pub write_errors: u64,
}

/// Snapshot of one modality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModalityStats {
    /// Modality.
    pub modality: Modality,
    /// Capacity `C`.
    pub capacity: usize,
    /// Occupied slots (retrievable or not).
    pub occupied: usize,
    /// Slots retrievable at snapshot time.
    pub retrievable: usize,
    /// Counters.
    pub counters: ModalityCounters,
}

/// Snapshot of the whole system.
#[derive(Debug, Clone, PartialEq)]
pub struct SensoryStats {
    /// Per-modality snapshots, indexed by [`Modality::index`].
    pub modalities: [ModalityStats; Modality::COUNT],
    /// Persistence counters (`None` for in-memory systems).
    pub file: Option<FileStats>,
    /// Next trace id to be assigned.
    pub next_id: u64,
}

impl SensoryStats {
    /// Snapshot of modality `m`.
    pub fn modality(&self, m: Modality) -> &ModalityStats {
        &self.modalities[m.index()]
    }

    /// Total registered stimuli across modalities.
    pub fn total_registered(&self) -> u64 {
        self.modalities.iter().map(|s| s.counters.registered).sum()
    }

    /// Total retrievable traces across modalities.
    pub fn total_retrievable(&self) -> usize {
        self.modalities.iter().map(|s| s.retrievable).sum()
    }
}
