//! # memory-systems — one façade over the complete memory architecture
//!
//! This crate is the **integration surface** of the repository. The four papers
//! in `papers/` specify four memory systems, and four independent, verified
//! Rust engines implement them:
//!
//! | Layer | Crate | Store | Guarantee |
//! |---|---|---|---|
//! | sensory | [`sensory_memory`] | `.smem` | `O(1)` ring access, exponential decay, crash-safe |
//! | short-term | [`short_term_memory`] | `.stmem` | `O(1)` FIFO, decay + interference, double-bank |
//! | working | [`working_memory`] | `.wmem` | bounded Baddeley engine, atomic checkpoints |
//! | long-term | [`long_term_memory`] | `.ltm` | `O(log n)` retrieval, power-law forgetting, append log |
//!
//! Each engine is shipped and tested on its own. What did not exist is a single
//! place that exposes them **as one API space**: one lifecycle, one clock, one
//! error type, one set of DTOs, one durable commit story, one pipeline, and one
//! machine-readable registry of everything that can be called. That is what this
//! crate provides, and it is the contract documented under `Documentation/` for
//! AGI host integration.
//!
//! ## The API space in one screen
//!
//! ```text
//! MemorySystems::open(config, clock)        lifecycle: volatile or 4 native files
//!   ├─ sense / sense_at                     sensory: register a percept (O(1))
//!   ├─ last_trace / retrievable / snapshot  sensory: read (O(1) / O(C))
//!   ├─ attend                               sensory: selection without transfer
//!   ├─ forget_trace / forget_expired        sensory: administration
//!   ├─ enqueue / dequeue / short_term_chunks short-term: FIFO queue
//!   ├─ rehearse / record_distractors        short-term: maintenance + interference
//!   ├─ recall / transfer_recall             short-term: threshold readout
//!   ├─ speak / observe_visual               working: admit phonological / visual
//!   ├─ rehearse_item / manipulate           working: refresh and transform
//!   ├─ bind / unbind / bindings             working: episodic buffer
//!   ├─ focus / coordinate / inhibit         working: executive control
//!   ├─ working_items / executive / retention working: inspection
//!   ├─ promote_chunk                        pipeline: short-term → working memory
//!   ├─ remember_* / recall / review / forget long-term: explicit memory
//!   ├─ scan / records / retention_long_term  long-term: ordered retrieval
//!   ├─ practice / expose / condition        long-term: implicit memory
//!   ├─ procedure / priming / conditioning   long-term: implicit inspection
//!   ├─ consolidate / consolidate_episodes   long-term: systems consolidation
//!   ├─ pulse / observe                      façade: documented pipeline steps
//!   ├─ commit / checkpoint / flush          durability: explicit, reported
//!   └─ stats / health / catalog             observability and self-description
//! ```
//!
//! ## Persistence and durability
//!
//! ```no_run
//! use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence};
//!
//! let config = MemoryConfig {
//!     persistence: Persistence::dir_every_write("/var/lib/agent"),
//!     ..MemoryConfig::default()
//! };
//! let mut mem = MemorySystems::open(config, ClockMode::system())?;
//! mem.remember_episodic(b"episode/1", b"...", None)?;   // one synced delta batch
//! mem.commit()?;                                        // short-term bank + sensory sync
//! assert!(mem.health().durable_handles_usable);
//! # Ok::<(), memory_systems::MemoryError>(())
//! ```
//!
//! For many independent persisted instances (agents, trials, or model forks),
//! [`MemoryLoader`] manages one native-format directory per validated model ID.
//! It can create, load, unload and duplicate model directories without adding a
//! fifth on-disk format; see `Documentation/MODEL-LOADER.md` for the lifecycle
//! and consistency contract.
//!
//! ## Design rules (why the façade looks like this)
//!
//! 1. **No new memory model.** The façade adds composition, a clock discipline,
//!    error normalisation and DTOs — never a fifth decay law, never a hidden
//!    thread, never an autonomous timer.
//! 2. **No hidden work.** Every durable write is an explicit, documented
//!    transaction. `commit` commits what the layers do not commit themselves.
//! 3. **One clock, monotone per layer.** See [`call`]. A mutation happens at
//!    `max(clock, layer high-water mark)`, so a host can restart with a wall
//!    clock behind the store and still make progress.
//! 4. **The engines stay reachable.** [`MemorySystems::sensory_engine`],
//!    [`MemorySystems::short_term_engine`], [`MemorySystems::working_engine`]
//!    and [`MemorySystems::long_term_engine`] hand back the shipped types for
//!    read-only use, so the façade can never be a ceiling.
//! 5. **Everything is registered.** [`catalog::OPERATIONS`] lists every
//!    operation with its layer, cost, durability and the surfaces that reach it
//!    (Rust, CLI, OpenAPI). Tests assert the registry matches reality.
//!
//! ## Quick start
//!
//! ```
//! use memory_systems::{ClockMode, MemorySystems, Sense, Stimulus};
//!
//! let mut mem = MemorySystems::new()?;                       // volatile, manual clock at 0
//! let receipt = mem.sense(&Stimulus::new(Sense::Iconic, b"frame", 1))?;
//! assert!(receipt.id > 0);
//! assert!(mem.last_trace(Sense::Iconic, 0).is_some());
//!
//! mem.advance_ns(1_000_000_000);                             // one second later
//! mem.expose(b"prompt/hint", None)?;                          // implicit: priming
//! assert_eq!(mem.prime_latency(b"prompt/hint", 300)?, 250);    // 50 ms facilitation
//!
//! mem.remember_semantic(b"agent/name", b"atlas", None)?;
//! let record = mem.recall_episodic_or_semantic(b"agent/name")?.unwrap();
//! assert_eq!(record.value, b"atlas");
//! assert!(record.retention > 0.0 && record.retention <= 1.0);
//! # Ok::<(), memory_systems::MemoryError>(())
//! ```
//!
//! ## Persistence
//!
//! ```
//! use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence};
//!
//! let base = std::env::temp_dir();
//! let dir = base.join(format!("memory-systems-doc-{}", std::process::id()));
//! let _ = std::fs::remove_dir_all(&dir);
//! std::fs::create_dir_all(&dir).expect("temporary directory");
//! let config = MemoryConfig { persistence: Persistence::dir(&dir), ..MemoryConfig::default() };
//!
//! let mut mem = MemorySystems::open(config.clone(), ClockMode::manual_at(1))?;
//! mem.remember_semantic(b"fact", b"durable", None)?;
//! mem.commit()?;
//! drop(mem);                                                  // releases the locks
//!
//! let recovered = MemorySystems::open(config, ClockMode::manual_at(2))?;
//! assert_eq!(recovered.recall_episodic_or_semantic(b"fact")?.unwrap().value, b"durable");
//! # let _ = std::fs::remove_dir_all(&dir);
//! # Ok::<(), memory_systems::MemoryError>(())
//! ```
//!
//! ## Threading
//!
//! [`MemorySystems`] is `Send`: move it between threads or guard it with a
//! `Mutex`. It is deliberately not `Sync` without a guard, because three of the
//! four engines expose `&mut self` mutation and the façade serialises them so
//! that the clock and the pipeline order stay coherent. The sensory engine alone
//! is internally parallel (one lock per modality), which is why
//! [`MemorySystems::sensory_engine`] can be shared by reference.
//!
//! ## What is intentionally *not* here
//!
//! * no embeddings, tokenization, vector search or ranking — the host owns
//!   models, features and schemas; keys and values are opaque bytes;
//! * no network, no async runtime, no background threads, no timers;
//! * no autonomous forgetting: a retention score is data, never a deletion;
//! * no serialisation format of the façade's own: the four native formats are
//!   the durable contract and are specified in each engine's `docs/FORMAT.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod call;
pub mod catalog;
pub mod config;
pub mod dto;
pub mod error;
pub mod json;
pub mod layer;
pub mod loader;
pub mod render;
pub mod time;

mod system;

#[cfg(feature = "api-docs")]
pub mod openapi;

// The public names of the API space, re-exported at the crate root so a host
// never needs a module path to reach them.
pub use call::{Call, HighWater};
pub use catalog::{
    operation, operations_of, Cost, Durability, Operation, OperationKind, Surfaces, OPERATIONS,
};
pub use config::{AttentionPolicy, MemoryConfig, Persistence, StoreDurability};
pub use dto::{
    AdmissionReport, AttentionReport, BindingReport, ChunkReport, ConditioningReport,
    ConsolidationReport, ExecutiveReport, ExplicitKind, HealthReport, ImplicitKind, ObserveReport,
    PrimingReport, ProcedureReport, PulseReport, RecordReport, RegistrationReport, Sense, Stimulus,
    TraceReport, WorkingItemReport, WorkingModality,
};
pub use error::{MemoryError, Result};
pub use layer::{Layer, ParseLayerError};
pub use loader::{LoaderError, MemoryLoader, ModelId};
pub use system::{
    CommitReport, Manipulation, MemorySystems, ScanQuery, ShortTermStats, StatsReport,
};
pub use time::ClockMode;

/// Re-export of the four engines, so a host needs one dependency and full depth.
pub mod engines {
    pub use long_term_memory;
    pub use sensory_memory;
    pub use short_term_memory;
    pub use working_memory;

    /// The three shipped bridges between the layers.
    pub mod bridges {
        pub use long_term_memory_integration as long_term;
        pub use short_term_memory_integration as sensory_to_short_term;
        pub use working_memory_integration as short_term_to_working;
    }
}

/// Façade crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod send_sync {
    fn assert_send<T: Send>() {}

    #[test]
    fn facade_is_send() {
        assert_send::<super::MemorySystems>();
        assert_send::<super::MemoryConfig>();
        assert_send::<super::MemoryError>();
        assert_send::<super::MemoryLoader>();
    }
}
