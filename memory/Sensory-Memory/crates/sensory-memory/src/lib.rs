//! # sensory-memory
//!
//! Production implementation of **Vol. I — A Canonical Mathematical
//! Architecture for Sensory Memory** (`papers/01_sensory_memory.md` at the repository root): three
//! independent fixed-capacity ring buffers — iconic, echoic and haptic —
//! governed by exponential decay, with O(1) operations, a constant memory
//! footprint, and crash-safe persistence in the `.smem` binary format.
//!
//! ## Specification traceability
//!
//! | Specification | Implementation |
//! |---|---|
//! | Def. 2.1 sensory store `(B, τ, C, ε)` | [`ModalityStore`], [`ModalityParams`] |
//! | Def. 2.2 activation, Thm. 4.1 decay law | [`DecayLaw::activation`] |
//! | Def. 2.3 canonical tri-modal system | [`SensoryMemory`] |
//! | Def. 2.4 ring buffer | [`ring::RingCursor`] |
//! | Axiom 3.1 modality independence | one lock per modality in [`SensoryMemory`] |
//! | Axiom 3.2 exponential decay | [`DecayLaw`] |
//! | Axiom 3.3 finite capacity | [`ModalityParams::validate`], [`CapacityPolicy`] |
//! | Axiom 3.4 threshold retrievability | [`DecayLaw::deadline`] |
//! | Thm. 4.2 half-life | [`DecayLaw::half_life`] |
//! | Thm. 4.3 persistence | [`DecayLaw::persistence`] |
//! | Thm. 4.4 capacity bounds | [`Modality::capacity_bound`] |
//! | Thm. 4.5 O(1) access | [`ModalityStore::register`], [`ModalityStore::get`] |
//! | Thm. 4.6 expected retrievable items | [`DecayLaw::expected_retrievable`] |
//! | Thm. 4.7 bounded footprint | fixed slot arena; constant-size `.smem` file |
//!
//! Engineering extensions (documented in `docs/sensory/ARCHITECTURE.md`):
//! stimulus intensity `A₀ ∈ [ε, 1]`, attentional transfer ([`attention`]),
//! durable persistence ([`persist`]), recovery policies ([`RecoveryPolicy`]).
//!
//! ## Quick start
//!
//! ```no_run
//! use sensory_memory::{AttentionRequest, Cue, Modality, SensoryMemory, Stimulus};
//!
//! // Persistent, crash-safe store with canonical parameters.
//! let mem = SensoryMemory::builder().open("agent.smem")?;
//!
//! // Sensors register raw impressions (O(1)).
//! mem.register(Modality::Iconic, &Stimulus::new(&[0u8; 1024]).channel(0))?;
//! mem.register(Modality::Echoic, &Stimulus::new(b"pcm-frame").channel(1))?;
//!
//! // Attention transfers the most salient traces downstream (e.g. to STM).
//! let selected = mem.attend_collect(&AttentionRequest::new().limit(4))?;
//! for t in &selected {
//!     println!("{} {} A={:.3}", t.meta.modality, t.meta.id, t.activation);
//! }
//! mem.close()?;
//! # Ok::<(), sensory_memory::SensoryError>(())
//! ```
#![deny(unsafe_code)]

pub mod attention;
pub mod decay;
pub mod error;
pub mod modality;
pub mod persist;
pub mod ring;
pub mod stats;
pub mod store;
pub mod system;
pub mod time;
pub mod trace;

pub use attention::{AttentionReport, AttentionRequest, Cue, ModalitySet, Priority, TransferSink};
pub use decay::DecayLaw;
pub use error::{Result, SensoryError};
pub use modality::{CapacityPolicy, Modality, ModalityParams, CANONICAL_EPSILON, CANONICAL_TOTAL_CAPACITY};
pub use persist::{Durability, FILE_EXTENSION};
pub use stats::{ModalityCounters, ModalityStats, SensoryStats};
pub use store::{ModalityStore, RegionRecovery};
pub use system::{
    OpenMode, ParamPolicy, RecoveryPolicy, RecoveryReport, SensoryConfig, SensoryMemory, SensoryMemoryBuilder,
    SensorySnapshot,
};
pub use time::{Clock, ManualClock, SystemClock, Timestamp};
pub use trace::{Eviction, Registration, Stimulus, Trace, TraceFlags, TraceId, TraceMeta, TraceView};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod send_sync {
    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn sensory_memory_is_send_and_sync() {
        assert_send_sync::<super::SensoryMemory>();
        assert_send_sync::<super::ModalityStore>();
    }
}
