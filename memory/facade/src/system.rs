//! The façade itself: one type, four layers, one API space.
//!
//! ```no_run
//! use memory_systems::{ClockMode, MemoryConfig, MemorySystems, Persistence, Sense, Stimulus};
//!
//! let mut mem = MemorySystems::open(
//!     MemoryConfig {
//!         persistence: Persistence::dir("/var/lib/agent"),
//!         ..MemoryConfig::default()
//!     },
//!     ClockMode::system(),
//! )?;
//!
//! // Sense → attend → short-term → working memory, in one call.
//! let receipt = mem.observe(&Stimulus::new(Sense::Iconic, b"edge-map", 3), 0)?;
//! assert!(receipt.registered.is_some());
//!
//! // Explicit thought: a word in the phonological loop.
//! let word = mem.speak(&[b"session", b"token"], 400_000_000, 7)?;
//!
//! // A durable fact.
//! mem.remember_semantic(b"agent/language", b"rust", None)?;
//! let record = mem.recall_episodic_or_semantic(b"agent/language")?;
//! assert_eq!(record.unwrap().value, b"rust");
//!
//! mem.commit()?;
//! # Ok::<(), memory_systems::MemoryError>(())
//! ```

use std::path::PathBuf;

use long_term_memory_integration as ltm_bridge;
use short_term_memory_integration::SensoryToStm;
use working_memory_integration as wm_bridge;

use crate::call::{Call, HighWater};
use crate::config::{AttentionPolicy, MemoryConfig, Persistence, StoreDurability};
use crate::dto::{
    AdmissionReport, AttentionReport, BindingReport, ChunkReport, ConditioningReport,
    ConsolidationReport, ExecutiveReport, ExplicitKind, HealthReport, ObserveReport, PrimingReport,
    ProcedureReport, PulseReport, RecordReport, RegistrationReport, Sense, Stimulus, TraceReport,
    WorkingItemReport, WorkingModality,
};
use crate::error::{MemoryError, Result};
use crate::layer::Layer;
use crate::time::ClockMode;

/// Which durable handles this system owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Backing {
    sensory: bool,
    short_term: bool,
    working: bool,
    long_term: bool,
}

impl Backing {
    fn bump(&mut self, layer: Layer) {
        let slot = match layer {
            Layer::Sensory => &mut self.sensory,
            Layer::ShortTerm => &mut self.short_term,
            Layer::Working => &mut self.working,
            Layer::LongTerm => &mut self.long_term,
        };
        *slot = true;
    }

    const fn has(&self, layer: Layer) -> bool {
        match layer {
            Layer::Sensory => self.sensory,
            Layer::ShortTerm => self.short_term,
            Layer::Working => self.working,
            Layer::LongTerm => self.long_term,
        }
    }
}

/// A transfer sink that both admits traces into short-term memory and records
/// them for the caller's report.
struct RecordingSink<'a> {
    inner: SensoryToStm<'a>,
    seen: Vec<TraceReport>,
}

impl sensory_memory::TransferSink for RecordingSink<'_> {
    fn accept(&mut self, trace: &sensory_memory::TraceView<'_>) -> bool {
        let accepted = self.inner.accept(trace);
        if accepted {
            self.seen.push(TraceReport::from_view(trace));
        }
        accepted
    }
}

/// The four-layer memory system of an AGI host.
///
/// Owns one engine per layer and the three documented bridges between them.
/// Reads are `&self`; mutations are `&mut self`. The type is `Send`; share it
/// across threads behind a `Mutex` (or use one instance per thread, which costs
/// nothing extra because no engine needs a global lock).
///
/// Every public method maps to exactly one [`crate::Operation`] in the
/// [`crate::catalog`], which is the source of truth for the API space.
pub struct MemorySystems {
    clock: ClockMode,
    persistence: Persistence,
    attention: AttentionPolicy,
    short_term_read_only: bool,
    high_water: HighWater,
    backing: Backing,
    sensory: sensory_memory::SensoryMemory,
    short_term: Option<short_term_memory::Store>,
    short_term_ram: Option<short_term_memory::Memory>,
    working: working_memory::Memory,
    working_store: Option<working_memory::Store>,
    long_term: long_term_memory::Memory,
    long_term_store: Option<long_term_memory::Store>,
}

impl std::fmt::Debug for MemorySystems {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemorySystems")
            .field("clock", &self.clock)
            .field("persistent", &self.persistence.is_persistent())
            .field("high_water", &self.high_water)
            .finish_non_exhaustive()
    }
}

impl MemorySystems {
    // ================================================================ lifecycle

    /// Opens (or creates) the whole architecture with `config` and `clock`.
    ///
    /// * [`Persistence::Volatile`] opens four RAM engines; nothing touches disk.
    /// * [`Persistence::Persistent`] opens or creates the four native files in
    ///   the configured directory and recovers each with its own documented
    ///   policy: sensory replays its fixed-slot ring (torn slots are dropped,
    ///   `Resume` can re-base time), short-term and working select the highest
    ///   valid bank, and long-term replays its append log, truncating a torn
    ///   tail. Every recovery report is surfaced by [`Self::health`].
    ///
    /// The short-term configuration of an existing `.stmem` file wins over
    /// `config.short_term`, because the file records the configuration it was
    /// created with; the façade reports the file's bounds from then on.
    pub fn open(config: MemoryConfig, clock: ClockMode) -> Result<Self> {
        Self::open_with_mode(config, clock, false)
    }

    /// Opens a persistent architecture only when all four native stores already
    /// exist. Unlike [`Self::open`], this never creates a missing store. It is
    /// used by [`crate::MemoryLoader`] to avoid silently turning an incomplete
    /// model directory into a new, partly empty model.
    pub(crate) fn open_existing(config: MemoryConfig, clock: ClockMode) -> Result<Self> {
        Self::open_with_mode(config, clock, true)
    }

    fn open_with_mode(
        config: MemoryConfig,
        clock: ClockMode,
        existing_only: bool,
    ) -> Result<Self> {
        config
            .attention
            .validate(config.short_term.max_items())
            .map_err(|reason| MemoryError::invalid(Layer::Sensory, reason))?;
        let sensory_config = config.sensory;
        sensory_config.validate()?;

        let mut builder = sensory_memory::SensoryMemory::builder()
            .config(sensory_config)
            .clock(clock.as_clock())
            .recovery(config.recovery)
            .open_mode(if existing_only {
                sensory_memory::OpenMode::OpenExisting
            } else {
                sensory_memory::OpenMode::OpenOrCreate
            });
        if let Persistence::Persistent { durability, .. } = &config.persistence {
            builder = builder.durability(match durability {
                StoreDurability::Cached => sensory_memory::Durability::Buffered,
                StoreDurability::EveryWrite => sensory_memory::Durability::EveryWrite,
            });
        }

        let mut backing = Backing::default();
        let sensory = match config.persistence.path(Layer::Sensory) {
            None => builder.in_memory()?,
            Some(path) => {
                backing.bump(Layer::Sensory);
                builder.open(path)?
            }
        };

        let (short_term, short_term_ram) = match config.persistence.path(Layer::ShortTerm) {
            None => (None, Some(short_term_memory::Memory::new(config.short_term))),
            Some(path) => {
                backing.bump(Layer::ShortTerm);
                let store = if existing_only {
                    short_term_memory::Store::open(&path)?
                } else {
                    open_short_term(&path, config.short_term)?
                };
                (Some(store), None)
            }
        };

        let (long_term, long_term_store) = match config.persistence.path(Layer::LongTerm) {
            None => (long_term_memory::Memory::new(), None),
            Some(path) => {
                backing.bump(Layer::LongTerm);
                let store = if existing_only {
                    long_term_memory::Store::open(&path)?
                } else {
                    open_long_term(&path)?
                };
                let memory = store.memory().clone();
                (memory, Some(store))
            }
        };

        // The working-memory layer is opened last on purpose: its recovery is
        // checked against the long-term clock it must never precede (see
        // `connect`), so an earlier long-term high-water mark can be honoured
        // instead of failing with `wm.clock_regression`.
        let (working, mut working_store) = match config.persistence.path(Layer::Working) {
            None => (working_memory::Memory::new(), None),
            Some(path) => {
                backing.bump(Layer::Working);
                let store = if existing_only {
                    working_memory::Store::open(&path)?
                } else {
                    open_working(&path)?
                };
                let memory = store.memory().clone();
                (memory, Some(store))
            }
        };

        // One timeline: every layer starts at or after the newest recovered one.
        let mut high_water = Self::connect(&working, long_term_store.as_ref(), &mut working_store)?;
        let working = working_store.as_ref().map_or(working, |store| store.memory().clone());
        high_water.advance(Layer::Sensory, sensory.now().as_nanos());
        if let Some(memory) = short_term.as_ref().map(short_term_memory::Store::memory) {
            high_water.advance(Layer::ShortTerm, memory.last_mutation_at());
        }
        if let Some(ram) = &short_term_ram {
            high_water.advance(Layer::ShortTerm, ram.last_mutation_at());
        }

        Ok(Self {
            clock,
            persistence: config.persistence.clone(),
            attention: config.attention.clone(),
            short_term_read_only: config.short_term_read_only,
            high_water,
            backing,
            sensory,
            short_term,
            short_term_ram,
            working,
            working_store,
            long_term,
            long_term_store,
        })
    }

    /// A volatile system with canonical parameters and a manual clock at zero —
    /// the default construction for tests, simulations and examples.
    pub fn new() -> Result<Self> {
        Self::open(MemoryConfig::default(), ClockMode::manual())
    }

    /// A volatile system with canonical parameters and the system clock.
    pub fn new_live() -> Result<Self> {
        Self::open(MemoryConfig::default(), ClockMode::system())
    }

    /// The shared clock.
    pub const fn clock(&self) -> &ClockMode {
        &self.clock
    }

    /// The persistence policy the system was opened with.
    pub const fn persistence(&self) -> &Persistence {
        &self.persistence
    }

    /// The attention policy `pulse` applies.
    pub const fn attention(&self) -> &AttentionPolicy {
        &self.attention
    }

    /// Current instant on the shared timeline, nanoseconds.
    pub fn now_ns(&self) -> u64 {
        self.clock.now_ns()
    }

    /// Advances a manual clock by `delta_ns`. Returns `false` for a system clock.
    pub fn advance_ns(&self, delta_ns: u64) -> bool {
        self.clock.advance_ns(delta_ns)
    }

    /// Whether the architecture persists to disk.
    pub const fn is_persistent(&self) -> bool {
        self.persistence.is_persistent()
    }

    /// Store paths by layer, when persistent.
    pub fn store_paths(&self) -> Vec<(Layer, PathBuf)> {
        Layer::ALL
            .iter()
            .filter_map(|&layer| self.persistence.path(layer).map(|p| (layer, p)))
            .collect()
    }

    /// The registry: every operation this façade exposes, with its layer, cost,
    /// durability and reachable surfaces.
    pub const fn catalog() -> &'static [crate::Operation] {
        crate::catalog::OPERATIONS
    }

    /// Re-establishes cross-layer clock consistency after recovery and returns
    /// each layer's high-water mark.
    ///
    /// Two durable layers record a monotonic clock in their files: working
    /// memory refuses a mutation whose time precedes the last accepted one, and
    /// long-term memory refuses a transaction that would rewind its clock. A
    /// process that restarts after a *shorter* run can therefore find the
    /// working store behind the long-term store. The façade fixes this instead
    /// of failing: it advances the working store to the long-term instant with
    /// a **no-op transaction** (one bank commit, no content change: identity
    /// high-water marks, telemetry and items are preserved by the engine's own
    /// transition validation).
    ///
    /// This is the only place where the façade writes on open, it happens only
    /// for persisted working memory, and it is reported through
    /// [`Self::health`] like any other recovery outcome.
    fn connect(
        working: &working_memory::Memory,
        long_term: Option<&long_term_memory::Store>,
        working_store: &mut Option<working_memory::Store>,
    ) -> Result<HighWater> {
        let mut marks = HighWater::default();
        marks.advance(Layer::Working, working.last_mutation_ns());
        let Some(long_term_store) = long_term else {
            return Ok(marks);
        };
        let target = long_term_store.memory().last_mutation_ns();
        marks.advance(Layer::LongTerm, target);
        if working.last_mutation_ns() < target {
            if let Some(store) = working_store.as_mut() {
                let mut advanced = working.clone();
                advanced.advance_clock(target)?;
                let ready = advanced;
                store.transaction(|candidate| {
                    *candidate = ready.clone();
                    Ok(())
                })?;
            }
        }
        marks.advance(Layer::Working, target.max(working.last_mutation_ns()));
        Ok(marks)
    }

    // ================================================================ internals

    fn call(&self) -> Call {
        Call::at(self.clock.now_ns())
    }

    fn at(&self, call: Call, layer: Layer) -> u64 {
        call.for_layer(layer, &self.high_water.0)
    }

    fn mark(&mut self, layer: Layer, at_ns: u64) {
        self.high_water.advance(layer, at_ns);
        self.clock.advance_to(at_ns);
    }

    fn at_or(&self, call: Call, layer: Layer, at_ns: Option<u64>) -> u64 {
        match at_ns {
            Some(ns) => self.at(call, layer).max(ns),
            None => self.at(call, layer),
        }
    }

    fn short_term_memory(&self) -> &short_term_memory::Memory {
        match (&self.short_term, &self.short_term_ram) {
            (Some(store), _) => store.memory(),
            (None, Some(ram)) => ram,
            (None, None) => unreachable!("a short-term memory always exists"),
        }
    }

    fn short_term_memory_mut(&mut self) -> Result<&mut short_term_memory::Memory> {
        if self.short_term.is_some() {
            if self.short_term_read_only {
                return Err(MemoryError::invalid(
                    Layer::ShortTerm,
                    "short-term store is read-only",
                ));
            }
            match &mut self.short_term {
                Some(store) => Ok(store.memory_mut()),
                None => unreachable!("checked above"),
            }
        } else {
            match &mut self.short_term_ram {
                Some(ram) => Ok(ram),
                None => unreachable!("a short-term memory always exists"),
            }
        }
    }

    /// The instant to use when reading short-term state: the clock, but never
    /// behind the last mutation recorded in the queue.
    fn short_term_instant(&self) -> u64 {
        self.clock.now_ns().max(self.short_term_memory().last_mutation_at())
    }

    fn long_term_instant(&self) -> u64 {
        self.clock.now_ns().max(self.long_term.last_mutation_ns())
    }

    // ================================================================ sensory

    /// The sensory engine, for read-only access beyond the façade's DTOs
    /// (`params`, `law`, `with_trace`, `stats`, ...). Mutations stay in the
    /// façade so that one clock and one API space apply.
    pub const fn sensory_engine(&self) -> &sensory_memory::SensoryMemory {
        &self.sensory
    }

    /// Registers one stimulus in its modality, at the current instant, `O(1)`.
    ///
    /// The trace starts at activation `A₀ = intensity` and decays as
    /// `A(t) = A₀·e^{-(t-t₀)/τ}`; it stays retrievable until `A(t) ≥ ε`. On a
    /// full ring the oldest slot is overwritten and reported in
    /// [`RegistrationReport::evicted`].
    pub fn sense(&mut self, stimulus: &Stimulus<'_>) -> Result<RegistrationReport> {
        let call = self.call();
        let at = self.at(call, Layer::Sensory);
        self.sense_at(stimulus, at)
    }

    /// [`Self::sense`] at an explicit instant (sensor timestamps, replay).
    /// Onsets must be non-decreasing per modality.
    pub fn sense_at(&mut self, stimulus: &Stimulus<'_>, at_ns: u64) -> Result<RegistrationReport> {
        let at = self.at(Call::at(at_ns), Layer::Sensory);
        let registration = self
            .sensory
            .register_at(
                stimulus.modality.native(),
                &stimulus.native(),
                sensory_memory::Timestamp::from_nanos(at),
            )
            .map_err(sensory_write_error)?;
        self.mark(Layer::Sensory, at);
        Ok(RegistrationReport {
            id: registration.id.get(),
            modality: registration.modality.into(),
            onset_ns: registration.onset.as_nanos(),
            deadline_ns: registration.deadline.as_nanos(),
            evicted: registration.evicted.map(|e| e.id.get()),
        })
    }

    /// The `k`-th most recent retrievable trace of `modality` (`k = 0` is the
    /// newest), `O(1)`. `None` when the slot is empty or has decayed below `ε`.
    pub fn last_trace(&self, modality: Sense, k: usize) -> Option<TraceReport> {
        self.sensory.get(modality.native(), k).as_ref().map(TraceReport::from_trace)
    }

    /// Every retrievable trace of `modality`, newest first.
    pub fn retrievable(&self, modality: Sense) -> Vec<TraceReport> {
        self.sensory.retrievable(modality.native()).iter().map(TraceReport::from_trace).collect()
    }

    /// Every retrievable trace of every modality at one instant.
    pub fn snapshot(&self) -> Vec<TraceReport> {
        let snapshot = self.sensory.snapshot();
        let mut out = Vec::with_capacity(snapshot.len());
        for modality in Sense::ALL {
            out.extend(snapshot.modality(modality.native()).iter().map(TraceReport::from_trace));
        }
        out
    }

    /// Erases one trace by identity. Returns whether it was still stored.
    pub fn forget_trace(&mut self, modality: Sense, id: u64) -> Result<bool> {
        let trace_id = sensory_memory::TraceId::new(id)
            .ok_or_else(|| MemoryError::invalid(Layer::Sensory, "trace id must be nonzero"))?;
        let call = self.call();
        let at = self.at(call, Layer::Sensory);
        let removed =
            self.sensory.forget(modality.native(), trace_id).map_err(sensory_write_error)?;
        self.mark(Layer::Sensory, at);
        Ok(removed)
    }

    /// Erases every trace that has already decayed below `ε`. Returns the count.
    pub fn forget_expired(&mut self) -> Result<usize> {
        let call = self.call();
        let at = self.at(call, Layer::Sensory);
        let removed = self.sensory.forget_expired().map_err(sensory_write_error)?;
        self.mark(Layer::Sensory, at);
        Ok(removed)
    }

    /// Attentional selection over sensory memory **without** transferring to
    /// short-term memory: returns the traces the configured
    /// [`AttentionPolicy`](crate::AttentionPolicy) would move (Sperling's partial
    /// report, salience or recency order, bounded by the request's limit).
    pub fn attend(&mut self) -> Result<AttentionReport> {
        let request = self.attention.request.clone().mark_attended(false).include_attended(true);
        let call = self.call();
        let at = self.at(call, Layer::Sensory);
        let traces = self.sensory.attend_collect(&request)?;
        Ok(AttentionReport {
            at_ns: at,
            considered: traces.len(),
            transferred: traces.iter().map(TraceReport::from_trace).collect(),
        })
    }

    // ================================================================ pipeline

    /// One step of the perceptual pipeline: attention selects the most salient
    /// traces out of sensory memory and admits them into short-term memory.
    ///
    /// * traces are bound `chunk_size` per chunk (see
    ///   [`AttentionPolicy`](crate::AttentionPolicy));
    /// * each admitted chunk carries the originating sensory trace id, channel,
    ///   kind and modality packed into its 128-bit provenance token, so
    ///   provenance is recoverable from any chunk with no side table;
    /// * transferred traces are flagged as attended inside sensory memory (the
    ///   flag is persisted) so the next pulse does not re-deliver them;
    /// * FIFO eviction from the short-term queue is reported, never silent.
    pub fn pulse(&mut self) -> Result<PulseReport> {
        let call = self.call();
        let at = self.at(call, Layer::Sensory);
        let policy = self.attention.clone();
        let request = if policy.mark_attended {
            policy.request.clone().mark_attended(true)
        } else {
            policy.request.clone().mark_attended(false).include_attended(true)
        };

        if !policy.transfer_to_short_term {
            let traces = self.sensory.attend_collect(&request)?;
            return Ok(PulseReport {
                at_ns: at,
                attended: traces.iter().map(TraceReport::from_trace).collect(),
                admitted_chunks: Vec::new(),
                evicted_chunks: Vec::new(),
            });
        }
        if policy.mark_attended && self.sensory.is_read_only() {
            return Err(MemoryError::invalid(Layer::Sensory, "sensory store is read-only"));
        }
        let read_only = self.short_term_read_only;
        let report = {
            // Field-level split: the sink borrows the short-term engine while the
            // sensory engine is borrowed immutably. Disjoint fields, no aliasing.
            let Self { sensory, short_term, short_term_ram, .. } = self;
            let memory = match (short_term.as_mut(), short_term_ram.as_mut()) {
                (Some(store), _) => {
                    if read_only {
                        return Err(MemoryError::invalid(
                            Layer::ShortTerm,
                            "short-term store is read-only",
                        ));
                    }
                    store.memory_mut()
                }
                (None, Some(ram)) => ram,
                (None, None) => unreachable!("a short-term memory always exists"),
            };
            let mut sink = RecordingSink {
                inner: SensoryToStm::new(memory, at, policy.chunk_size)?,
                seen: Vec::new(),
            };
            let attention = sensory.attend(&request, &mut sink)?;
            let RecordingSink { inner, seen } = sink;
            let admissions = inner.finish()?;
            (attention.at.as_nanos(), seen, admissions)
        };
        let (reported_at, attended, admissions) = report;

        let mut evicted_chunks = Vec::new();
        let mut admitted_chunks = Vec::with_capacity(admissions.len());
        for admission in admissions {
            admitted_chunks.push(admission.id);
            if let Some(evicted) = admission.evicted {
                evicted_chunks.push(evicted.id());
            }
        }
        self.mark(Layer::Sensory, reported_at);
        self.mark(Layer::ShortTerm, at);
        Ok(PulseReport { at_ns: at, attended, admitted_chunks, evicted_chunks })
    }

    /// One-call ingestion: sense → attention → short-term → working memory.
    ///
    /// The stimulus is registered; the configured attention policy moves the
    /// most salient traces into short-term memory; the newest admitted chunk is
    /// then promoted into working memory — phonologically when
    /// `articulation_ns > 0`, visually when it is `0`.
    ///
    /// This is a convenience composition of documented operations, not a fifth
    /// memory model: every step is individually reachable and individually
    /// testable.
    pub fn observe(
        &mut self,
        stimulus: &Stimulus<'_>,
        articulation_ns: u64,
    ) -> Result<ObserveReport> {
        let registered = self.sense(stimulus)?;
        let pulse = self.pulse()?;
        let mut admitted_items = Vec::new();
        if let Some(&chunk_id) = pulse.admitted_chunks.last() {
            let modality = if articulation_ns == 0 {
                WorkingModality::Visual
            } else {
                WorkingModality::Phonological
            };
            let admission = self.promote_chunk(chunk_id, modality, articulation_ns)?;
            admitted_items.push(admission.id);
        }
        Ok(ObserveReport {
            registered: Some(registered),
            attention: AttentionReport {
                at_ns: pulse.at_ns,
                considered: pulse.attended.len(),
                transferred: pulse.attended,
            },
            admitted_chunks: pulse.admitted_chunks,
            admitted_items,
        })
    }

    // ================================================================ short-term

    /// The short-term engine, for read-only access beyond the façade's DTOs.
    pub fn short_term_engine(&self) -> &short_term_memory::Memory {
        self.short_term_memory()
    }

    /// Binds `items` (`1..=max_items`) into one chunk and enqueues it at the
    /// current instant. Returns the chunk id. When the FIFO queue is full the
    /// oldest chunk is displaced.
    pub fn enqueue(&mut self, items: &[&[u8]], source: u128) -> Result<u64> {
        let call = self.call();
        let at = self.at(call, Layer::ShortTerm);
        self.enqueue_at(items, source, at)
    }

    /// [`Self::enqueue`] at an explicit instant.
    pub fn enqueue_at(&mut self, items: &[&[u8]], source: u128, at_ns: u64) -> Result<u64> {
        let at = self.at(Call::at(at_ns), Layer::ShortTerm);
        let memory = self.short_term_memory_mut()?;
        let admission = memory.enqueue(items, source, at)?;
        self.mark(Layer::ShortTerm, at);
        Ok(admission.id)
    }

    /// Removes and returns the oldest chunk with its status at the current
    /// instant, if any.
    pub fn dequeue(&mut self) -> Result<Option<ChunkReport>> {
        let call = self.call();
        let at = self.at(call, Layer::ShortTerm);
        let report = match self.short_term_memory().peek() {
            Some(chunk) => Some(status_report(&self.short_term_memory().inspect(chunk.id(), at)?)),
            None => None,
        };
        let memory = self.short_term_memory_mut()?;
        memory.dequeue(at)?;
        self.mark(Layer::ShortTerm, at);
        Ok(report)
    }

    /// All resident chunks in FIFO order, with their retention at the current
    /// instant.
    pub fn short_term_chunks(&self) -> Result<Vec<ChunkReport>> {
        let at = self.short_term_instant();
        let statuses = self.short_term_memory().inspect_all(at)?;
        Ok(statuses.iter().map(status_report).collect())
    }

    /// Full timing, interference and retention status of every resident chunk.
    /// Alias of [`Self::short_term_chunks`], named after the engine's `inspect`.
    pub fn short_term_status(&self) -> Result<Vec<ChunkReport>> {
        self.short_term_chunks()
    }

    /// The oldest resident chunk (the FIFO head) with its status, without
    /// removing it. `None` when the queue is empty. This is the read-only
    /// counterpart of [`Self::dequeue`], and the only way to look at the head
    /// of a read-only store.
    pub fn short_term_peek(&self) -> Result<Option<ChunkReport>> {
        let at = self.short_term_instant();
        match self.short_term_memory().peek() {
            Some(chunk) => {
                let status = self.short_term_memory().inspect(chunk.id(), at)?;
                Ok(Some(status_report(&status)))
            }
            None => Ok(None),
        }
    }

    /// Explicit maintenance rehearsal of one chunk: resets its decay clock and
    /// interference baseline while preserving FIFO order and insertion time.
    pub fn rehearse(&mut self, chunk_id: u64) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::ShortTerm);
        self.rehearse_at(chunk_id, at)
    }

    /// [`Self::rehearse`] at an explicit instant.
    pub fn rehearse_at(&mut self, chunk_id: u64, at_ns: u64) -> Result<()> {
        let at = self.at(Call::at(at_ns), Layer::ShortTerm);
        let memory = self.short_term_memory_mut()?;
        memory.rehearse(chunk_id, at)?;
        self.mark(Layer::ShortTerm, at);
        Ok(())
    }

    /// Records `exposures` external distractor events (interference without
    /// enqueueing chunks). Returns the cumulative exposure counter.
    pub fn record_distractors(&mut self, exposures: u64) -> Result<u64> {
        let call = self.call();
        let at = self.at(call, Layer::ShortTerm);
        let memory = self.short_term_memory_mut()?;
        let total = memory.record_distractors(exposures, at)?;
        self.mark(Layer::ShortTerm, at);
        Ok(total)
    }

    /// Non-destructive recall: every resident chunk whose retention is at least
    /// `min_retention` (`0.0..=1.0`), in FIFO order.
    pub fn recall_short_term(&self, min_retention: f64) -> Result<Vec<ChunkReport>> {
        let at = self.short_term_instant();
        let statuses = self.short_term_memory().recall_above(min_retention, at)?;
        Ok(statuses.iter().map(status_report).collect())
    }

    /// Threshold-gated, non-destructive readout of at most `limit` chunks into a
    /// caller-supplied sink, in FIFO order. Returns the accepted chunk ids.
    pub fn transfer_recall<S: short_term_memory::DownstreamSink + ?Sized>(
        &self,
        min_retention: f64,
        limit: usize,
        sink: &mut S,
    ) -> Result<Vec<u64>> {
        let at = self.short_term_instant();
        Ok(self.short_term_memory().transfer_recall(min_retention, limit, at, sink)?)
    }

    /// Removes every resident chunk, preserving identity lineage. Returns the
    /// number of chunks removed.
    pub fn clear_short_term(&mut self) -> Result<usize> {
        let call = self.call();
        let at = self.at(call, Layer::ShortTerm);
        let memory = self.short_term_memory_mut()?;
        let removed = memory.clear(at)?;
        self.mark(Layer::ShortTerm, at);
        Ok(removed)
    }

    // ================================================================ working

    /// The working-memory engine, for read-only access beyond the façade's DTOs.
    pub const fn working_engine(&self) -> &working_memory::Memory {
        &self.working
    }

    /// Admits one phonological chunk. Both limits apply: four slots, and a
    /// two-second sum of articulation durations. Displaced items are reported.
    pub fn speak(
        &mut self,
        atoms: &[&[u8]],
        articulation_ns: u64,
        source: u128,
    ) -> Result<AdmissionReport> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let payload = payload_of(atoms)?;
        let apply = |memory: &mut working_memory::Memory| -> Result<AdmissionReport> {
            let admission = memory.speak(payload, articulation_ns, source, at)?;
            Ok(admission_report(&admission))
        };
        let report = self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(report)
    }

    /// Admits one visual integrated feature bundle (up to four atoms).
    pub fn observe_visual(&mut self, atoms: &[&[u8]], source: u128) -> Result<AdmissionReport> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let payload = payload_of(atoms)?;
        let apply = |memory: &mut working_memory::Memory| -> Result<AdmissionReport> {
            let admission = memory.observe(payload, source, at)?;
            Ok(admission_report(&admission))
        };
        let report = self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(report)
    }

    /// Rehearses a resident phonological item, resetting its two-second window.
    pub fn rehearse_item(&mut self, item_id: u64) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            memory.rehearse(working_memory::ItemId(item_id), at)?;
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Bounded, allocation-free manipulation of a resident payload.
    pub fn manipulate(
        &mut self,
        modality: WorkingModality,
        item_id: u64,
        op: Manipulation,
    ) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let native = match op {
            Manipulation::Reverse => working_memory::Manipulation::Reverse,
            Manipulation::RotateLeft(n) => working_memory::Manipulation::RotateLeft(n),
            Manipulation::Swap(a, b) => working_memory::Manipulation::Swap(a, b),
        };
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            memory.manipulate(modality.native(), working_memory::ItemId(item_id), native, at)?;
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Binds live items and/or an opaque long-term token into an episodic
    /// record. `long_term` must be nonzero when present.
    pub fn bind(
        &mut self,
        phonological: Option<u64>,
        visual: Option<u64>,
        long_term: Option<u128>,
    ) -> Result<u64> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let apply = |memory: &mut working_memory::Memory| -> Result<u64> {
            let id = memory.bind(
                phonological.map(working_memory::ItemId),
                visual.map(working_memory::ItemId),
                long_term,
                at,
            )?;
            Ok(id.0)
        };
        let id = self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(id)
    }

    /// Removes one episodic record without affecting its sources.
    pub fn unbind(&mut self, binding_id: u64) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            memory.unbind(working_memory::BindingId(binding_id), at)?;
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Switches the executive focus to a single task.
    pub fn focus(&mut self, task_id: u64, modality: WorkingModality) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let task = working_memory::Task { id: task_id, modality: modality.native() };
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            memory.switch(task, at)?;
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Coordinates two tasks on disjoint modalities. Same-modality pairs are
    /// rejected atomically with `wm.conflict`.
    pub fn coordinate(
        &mut self,
        focus: (u64, WorkingModality),
        partner: (u64, WorkingModality),
    ) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let focus_task = working_memory::Task { id: focus.0, modality: focus.1.native() };
        let partner_task = working_memory::Task { id: partner.0, modality: partner.1.native() };
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            memory.coordinate(focus_task, partner_task, at)?;
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Inhibits or releases writes in one modality, or in the episodic buffer
    /// (`None`).
    pub fn inhibit(&mut self, modality: Option<WorkingModality>, blocked: bool) -> Result<()> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let apply = |memory: &mut working_memory::Memory| -> Result<()> {
            match modality {
                Some(m) => memory.inhibit(m.native(), blocked, at)?,
                None => memory.inhibit_binding(blocked, at)?,
            }
            Ok(())
        };
        self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(())
    }

    /// Resident items of one modality, oldest first.
    pub fn working_items(&self, modality: WorkingModality) -> Vec<WorkingItemReport> {
        self.working
            .items(modality.native())
            .map(|item| working_item_report(item, modality))
            .collect()
    }

    /// One resident item by identity.
    pub fn working_item(
        &self,
        modality: WorkingModality,
        item_id: u64,
    ) -> Option<WorkingItemReport> {
        self.working
            .get(modality.native(), working_memory::ItemId(item_id))
            .map(|item| working_item_report(item, modality))
    }

    /// The executive registers.
    pub fn executive(&self) -> ExecutiveReport {
        let executive = self.working.executive();
        ExecutiveReport {
            focus: executive.focus().map(|t| t.id),
            focus_modality: executive.focus().map(|t| t.modality.into()),
            partner: executive.partner().map(|t| t.id),
            partner_modality: executive.partner().map(|t| t.modality.into()),
            phonological_inhibited: executive.is_inhibited(working_memory::Modality::Phonological),
            visual_inhibited: executive.is_inhibited(working_memory::Modality::Visual),
            binding_inhibited: executive.binding_inhibited(),
        }
    }

    /// Phonological retention `exp(-elapsed / 2s)` of a resident item.
    pub fn retention(&self, item_id: u64) -> Result<f64> {
        let at = self.clock.now_ns().max(self.working.last_mutation_ns());
        Ok(self.working.retention(working_memory::ItemId(item_id), at)?)
    }

    /// Episodic bindings of the working-memory episodic buffer, oldest first.
    pub fn bindings(&self) -> Vec<BindingReport> {
        self.working
            .bindings()
            .map(|b| BindingReport {
                id: b.id().0,
                created_ns: b.created_at(),
                phonological: b.phonological().map(|i| i.0),
                visual: b.visual().map(|i| i.0),
                long_term: b.ltm(),
            })
            .collect()
    }

    /// Promotes one short-term chunk into working memory through the shipped,
    /// lossless adapter (`working_memory_integration::promote`).
    ///
    /// * `Phonological` requires `1 ≤ articulation_ns ≤ 2 s`;
    /// * `Visual` requires `articulation_ns == 0`;
    /// * more than four raw items, or an atom larger than 256 bytes, is
    ///   rejected — never truncated. The caller decides how to rechunk.
    pub fn promote_chunk(
        &mut self,
        chunk_id: u64,
        modality: WorkingModality,
        articulation_ns: u64,
    ) -> Result<AdmissionReport> {
        let call = self.call();
        let at = self.at(call, Layer::Working);
        let chunk = self
            .short_term_memory()
            .get(chunk_id)
            .cloned()
            .ok_or(MemoryError::NotFound { layer: Layer::ShortTerm })?;
        let apply = |memory: &mut working_memory::Memory| -> Result<AdmissionReport> {
            let admission =
                wm_bridge::promote(memory, &chunk, modality.native(), articulation_ns, at)?;
            Ok(admission_report(&admission))
        };
        let report = self.mutate_working(apply)?;
        self.mark(Layer::Working, at);
        Ok(report)
    }

    /// Applies `apply` to working memory: through the durable store when one is
    /// open (one atomic bank commit), directly in RAM otherwise.
    fn mutate_working<T>(
        &mut self,
        apply: impl FnOnce(&mut working_memory::Memory) -> Result<T>,
    ) -> Result<T> {
        match &mut self.working_store {
            Some(store) => {
                let value =
                    store.transaction(|candidate| apply(candidate).map_err(to_working_error))?;
                self.working = store.memory().clone();
                Ok(value)
            }
            None => apply(&mut self.working),
        }
    }

    // ================================================================ long-term

    /// The long-term engine, for read-only access beyond the façade's DTOs.
    pub const fn long_term_engine(&self) -> &long_term_memory::Memory {
        &self.long_term
    }

    /// Stores an episodic record (personal event bound to time and context).
    pub fn remember_episodic(
        &mut self,
        key: &[u8],
        value: &[u8],
        at_ns: Option<u64>,
    ) -> Result<()> {
        self.remember(ExplicitKind::Episodic, key, value, at_ns)
    }

    /// Stores a semantic record (general fact, context-free).
    pub fn remember_semantic(
        &mut self,
        key: &[u8],
        value: &[u8],
        at_ns: Option<u64>,
    ) -> Result<()> {
        self.remember(ExplicitKind::Semantic, key, value, at_ns)
    }

    /// Stores one explicit record. Keys are 1..=256 opaque bytes, values
    /// 0..=1024; re-storing a key overwrites it and keeps its review history.
    pub fn remember(
        &mut self,
        kind: ExplicitKind,
        key: &[u8],
        value: &[u8],
        at_ns: Option<u64>,
    ) -> Result<()> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        let value = long_term_memory::Value::new(value)?;
        self.mutate_long_term(|memory| {
            memory.store_explicit(kind.native(), key, value, at)?;
            Ok(())
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(())
    }

    /// Retrieves one explicit record with its retention score.
    pub fn recall(&self, kind: ExplicitKind, key: &[u8]) -> Result<Option<RecordReport>> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        let record = self.long_term.retrieve_explicit(kind.native(), &key, at)?;
        Ok(record.map(|record| record_report(record, kind, at)))
    }

    /// Retrieves one record from the episodic store, then the semantic store if
    /// it is absent there. A convenience for hosts that keep one key space.
    pub fn recall_episodic_or_semantic(&self, key: &[u8]) -> Result<Option<RecordReport>> {
        if let Some(record) = self.recall(ExplicitKind::Episodic, key)? {
            return Ok(Some(record));
        }
        self.recall(ExplicitKind::Semantic, key)
    }

    /// Reviews one explicit record: resets the forgetting clock and shrinks the
    /// decay exponent (spacing effect). The only operation that improves
    /// retention.
    pub fn review(&mut self, kind: ExplicitKind, key: &[u8], at_ns: Option<u64>) -> Result<()> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        self.mutate_long_term(|memory| {
            memory.review_explicit(kind.native(), &key, at)?;
            Ok(())
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(())
    }

    /// Forgets one explicit record. Returns whether a record was removed.
    pub fn forget(&mut self, kind: ExplicitKind, key: &[u8], at_ns: Option<u64>) -> Result<bool> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        let removed = self.mutate_long_term(|memory| {
            let removed = memory.forget_explicit(kind.native(), &key, at)?;
            Ok(removed)
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(removed)
    }

    /// Ordered scan: records whose keys lie in `[start, end)` (either bound may
    /// be absent) or that start with `prefix`, at most `limit` records, in
    /// lexicographic key order. When both are supplied, `prefix` wins because it
    /// is the narrower query.
    pub fn scan(&self, kind: ExplicitKind, query: &ScanQuery) -> Result<Vec<RecordReport>> {
        let at = self.long_term_instant();
        if let Some(prefix) = &query.prefix {
            let records = match kind {
                ExplicitKind::Episodic => self.long_term.episodic_prefix(prefix, query.limit),
                ExplicitKind::Semantic => self.long_term.semantic_prefix(prefix, query.limit),
            };
            return Ok(records.iter().map(|record| record_report(record, kind, at)).collect());
        }
        let start = query.start.as_deref().map(long_term_memory::Key::new).transpose()?;
        let end = query.end.as_deref().map(long_term_memory::Key::new).transpose()?;
        let records = self.long_term.explicit_range(kind.native(), start, end, query.limit);
        Ok(records.iter().map(|record| record_report(record, kind, at)).collect())
    }

    /// Bounded systems consolidation of labile explicit records older than seven
    /// days. At most `max_items` records are touched; returns how many were
    /// promoted.
    pub fn consolidate(&mut self, max_items: usize) -> Result<usize> {
        let call = self.call();
        let at = self.at(call, Layer::LongTerm);
        let promoted = self.mutate_long_term(|memory| {
            let promoted = memory.consolidate(at, max_items)?;
            Ok(promoted)
        })?;
        if promoted > 0 {
            self.mark(Layer::LongTerm, at);
        }
        Ok(promoted)
    }

    /// Consolidates every working-memory item (both modalities) into durable
    /// long-term episodic memory through the shipped per-item adapter, as **one**
    /// durable transaction: either every item is written or none is.
    pub fn consolidate_episodes(&mut self) -> Result<ConsolidationReport> {
        let call = self.call();
        let at = self.at(call, Layer::LongTerm);
        let working = self.working.clone();
        let promoted = match &mut self.long_term_store {
            Some(store) => {
                let count = ltm_bridge::consolidate_episodic_transaction(store, &working, at)?;
                self.long_term = store.memory().clone();
                count
            }
            None => ltm_bridge::consolidate_episodic(&mut self.long_term, &working, at)?,
        };
        self.mark(Layer::LongTerm, at);
        Ok(ConsolidationReport {
            at_ns: at,
            promoted,
            generation: self.long_term_store.as_ref().map(|s| s.recovery().generation),
        })
    }

    /// One practice repetition of a production rule (power law of practice).
    pub fn practice(&mut self, key: &[u8], at_ns: Option<u64>) -> Result<()> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        self.mutate_long_term(|memory| {
            memory.practice(key, at)?;
            Ok(())
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(())
    }

    /// One priming exposure of a stimulus.
    pub fn expose(&mut self, key: &[u8], at_ns: Option<u64>) -> Result<()> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        self.mutate_long_term(|memory| {
            memory.expose(key, at)?;
            Ok(())
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(())
    }

    /// One conditioning trial. `lambda` is the trial asymptote in `[0, 1]`
    /// (`1.0` = fully reinforced, `0.0` = extinction).
    pub fn condition(&mut self, key: &[u8], lambda: f64, at_ns: Option<u64>) -> Result<()> {
        let call = self.call();
        let at = self.at_or(call, Layer::LongTerm, at_ns);
        let key = long_term_memory::Key::new(key)?;
        self.mutate_long_term(|memory| {
            memory.condition(key, lambda, at)?;
            Ok(())
        })?;
        self.mark(Layer::LongTerm, at);
        Ok(())
    }

    /// Reads one procedural record.
    pub fn procedure(&self, key: &[u8]) -> Result<Option<ProcedureReport>> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        Ok(self.long_term.procedural(&key, at)?.map(|record| ProcedureReport {
            key: record.key().bytes().to_vec(),
            practices: record.practices(),
            strength: record.strength(),
            predicted_time_secs: record.predicted_time_secs(),
            created_ns: record.created_at(),
            last_practice_ns: record.last_practice_at(),
        }))
    }

    /// Reads one priming record.
    pub fn priming(&self, key: &[u8]) -> Result<Option<PrimingReport>> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        Ok(self.long_term.priming(&key, at)?.map(|record| PrimingReport {
            key: record.key().bytes().to_vec(),
            exposures: record.exposures(),
            primed: record.is_primed(),
            created_ns: record.created_at(),
            last_prime_ns: record.last_prime_at(),
        }))
    }

    /// Reads one conditioning record.
    pub fn conditioning(&self, key: &[u8]) -> Result<Option<ConditioningReport>> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        Ok(self.long_term.conditioning(&key, at)?.map(|record| ConditioningReport {
            key: record.key().bytes().to_vec(),
            strength: record.strength(),
            trials: record.trials(),
            created_ns: record.created_at(),
            last_trial_ns: record.last_trial_at(),
        }))
    }

    /// Facilitated retrieval latency: `base_ms - 50` when primed, else `base_ms`.
    pub fn prime_latency(&self, key: &[u8], base_ms: u64) -> Result<u64> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        Ok(self.long_term.prime_latency(&key, base_ms, at)?)
    }

    /// Power-law retention of one explicit record, read without retrieving it.
    pub fn retention_long_term(&self, kind: ExplicitKind, key: &[u8]) -> Result<f64> {
        let at = self.long_term_instant();
        let key = long_term_memory::Key::new(key)?;
        Ok(self.long_term.retention_explicit(kind.native(), &key, at)?)
    }

    /// Ordered records of one explicit store, up to `limit`, in key order.
    pub fn records(&self, kind: ExplicitKind, limit: usize) -> Vec<RecordReport> {
        let at = self.long_term_instant();
        self.long_term
            .explicit_iter(kind.native())
            .take(limit)
            .map(|record| record_report(record, kind, at))
            .collect()
    }

    /// Applies `apply` to long-term memory: through the durable store when one is
    /// open (one appended, checksummed delta batch), directly in RAM otherwise.
    fn mutate_long_term<T>(
        &mut self,
        apply: impl FnOnce(&mut long_term_memory::Memory) -> Result<T>,
    ) -> Result<T> {
        match &mut self.long_term_store {
            Some(store) => {
                let value =
                    store.transaction(|candidate| apply(candidate).map_err(to_long_term_error))?;
                self.long_term = store.memory().clone();
                Ok(value)
            }
            None => apply(&mut self.long_term),
        }
    }

    // ================================================================ durability

    /// Makes every pending change durable and reports the resulting generations.
    ///
    /// * persistent short-term store: commits the next `.stmem` generation;
    /// * persistent sensory system: `fdatasync` of the `.smem` log;
    /// * working and long-term mutations are already durable when they return
    ///   (each was one synchronous transaction), so they are not re-committed;
    /// * volatile configuration: nothing happens and every generation is `None`.
    pub fn commit(&mut self) -> Result<CommitReport> {
        let mut short_term_generation = None;
        if self.short_term.is_some() && !self.short_term_read_only {
            if let Some(store) = &mut self.short_term {
                short_term_generation = Some(store.commit()?);
            }
        }
        if self.backing.has(Layer::Sensory) {
            self.sensory.flush()?;
        }
        Ok(CommitReport {
            short_term_generation,
            working_generation: self.working_store.as_ref().map(|s| s.recovery().generation),
            long_term_generation: self.long_term_store.as_ref().map(|s| s.recovery().generation),
        })
    }

    /// Compacts the long-term append log into a snapshot (temp file + atomic
    /// rename). Generations never rewind. Returns `false` when there is no
    /// durable long-term store to compact.
    pub fn checkpoint(&mut self) -> Result<bool> {
        match &mut self.long_term_store {
            Some(store) => {
                store.checkpoint()?;
                self.long_term = store.memory().clone();
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Flushes the sensory log to stable storage (no-op unless persistent).
    pub fn flush(&self) -> Result<()> {
        if self.backing.has(Layer::Sensory) {
            self.sensory.flush()?;
        }
        Ok(())
    }

    // ================================================================ telemetry

    /// Counters of every layer, plus occupancy and durable generations.
    pub fn stats(&self) -> StatsReport {
        let memory = self.short_term_memory();
        StatsReport {
            now_ns: self.clock.now_ns(),
            high_water: self.high_water,
            sensory: self.sensory.stats(),
            short_term: ShortTermStats {
                len: memory.len(),
                capacity: memory.capacity(),
                full: memory.is_full(),
                encoded_bytes: memory.encoded_bytes(),
                raw_items: memory.raw_item_count(),
                counters: memory.stats(),
            },
            working: self.working.stats(),
            long_term: self.long_term.stats(),
            working_generation: self.working_store.as_ref().map(|s| s.recovery().generation),
            long_term_generation: self.long_term_store.as_ref().map(|s| s.recovery().generation),
            short_term_generation: self
                .short_term
                .as_ref()
                .map(short_term_memory::Store::generation),
        }
    }

    /// Liveness and identity of the whole system, for `/health`-style probes.
    pub fn health(&self) -> HealthReport {
        let paths = self
            .store_paths()
            .into_iter()
            .map(|(layer, path)| (layer.to_string(), path.display().to_string()))
            .collect();
        let sensory_recovery = self.sensory.recovery_report().map(|report| {
            format!(
                "created={} loaded={} corrupt={} repaired_truncation={} rebased_ns={}",
                report.created,
                report.loaded(),
                report.corrupt(),
                report.repaired_truncation,
                report.rebased_ns
            )
        });
        let short_term_recovery = self.short_term.as_ref().map(|store| {
            let recovery = store.recovery();
            format!(
                "active_bank={} generation={} degraded={} inactive={:?}",
                recovery.active_bank,
                recovery.generation,
                recovery.degraded,
                recovery.inactive_state
            )
        });
        let working_recovery = self.working_store.as_ref().map(|store| {
            let recovery = store.recovery();
            format!(
                "active_bank={} generation={} degraded={}",
                recovery.active_bank, recovery.generation, recovery.degraded
            )
        });
        let long_term_recovery = self.long_term_store.as_ref().map(|store| {
            let recovery = store.recovery();
            format!(
                "generation={} replayed={} degraded={} truncated_bytes={}",
                recovery.generation, recovery.replayed, recovery.degraded, recovery.truncated_bytes
            )
        });
        let durable_handles_usable =
            !self.short_term.as_ref().is_some_and(short_term_memory::Store::is_poisoned);
        HealthReport {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            storage: match &self.persistence {
                Persistence::Volatile => "volatile".to_owned(),
                Persistence::Persistent { dir, durability } => {
                    format!("persistent {} ({durability:?})", dir.display())
                }
            },
            paths,
            sensory_recovery,
            short_term_recovery,
            working_recovery,
            long_term_recovery,
            durable_handles_usable,
            sensory_version: sensory_memory::VERSION.to_owned(),
        }
    }

    /// Runs `apply` against committed long-term state without durability or
    /// visibility changes. The closure receives a borrow of the live engine.
    pub fn inspect_long_term<T>(&self, apply: impl FnOnce(&long_term_memory::Memory) -> T) -> T {
        apply(&self.long_term)
    }

    /// Runs `apply` against committed working-memory state without mutating it.
    pub fn inspect_working<T>(&self, apply: impl FnOnce(&working_memory::Memory) -> T) -> T {
        apply(&self.working)
    }
}

/// Statistic snapshot of the whole architecture.
#[derive(Debug, Clone, PartialEq)]
pub struct StatsReport {
    /// Instant of the snapshot, nanoseconds.
    pub now_ns: u64,
    /// Per-layer mutation high-water marks.
    pub high_water: HighWater,
    /// Sensory counters.
    pub sensory: sensory_memory::SensoryStats,
    /// Short-term counters and occupancy.
    pub short_term: ShortTermStats,
    /// Working-memory counters.
    pub working: working_memory::Stats,
    /// Long-term counters.
    pub long_term: long_term_memory::Stats,
    /// Working-memory durable generation, if persistent.
    pub working_generation: Option<u64>,
    /// Long-term durable generation, if persistent.
    pub long_term_generation: Option<u64>,
    /// Short-term durable generation, if persistent.
    pub short_term_generation: Option<u64>,
}

/// Short-term counters and occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortTermStats {
    /// Resident chunk count.
    pub len: usize,
    /// Configured capacity (`C`, 3..=9).
    pub capacity: usize,
    /// Whether the queue is at capacity.
    pub full: bool,
    /// Encoded payload bytes across resident chunks.
    pub encoded_bytes: usize,
    /// Bound raw items across resident chunks.
    pub raw_items: usize,
    /// Telemetry counters.
    pub counters: short_term_memory::Stats,
}

/// Result of [`MemorySystems::commit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitReport {
    /// New short-term generation, if a durable short-term store was committed.
    pub short_term_generation: Option<u64>,
    /// Working-memory generation after the commit.
    pub working_generation: Option<u64>,
    /// Long-term generation after the commit.
    pub long_term_generation: Option<u64>,
}

/// A range or prefix query over an explicit long-term store.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScanQuery {
    /// Inclusive lower bound (lexicographic); `None` = unbounded.
    pub start: Option<Vec<u8>>,
    /// Exclusive upper bound; `None` = unbounded.
    pub end: Option<Vec<u8>>,
    /// Key prefix; takes precedence over `start`/`end` when present.
    pub prefix: Option<Vec<u8>>,
    /// Maximum number of records returned.
    pub limit: usize,
}

impl ScanQuery {
    /// A prefix query returning at most `limit` records.
    pub fn prefix(prefix: impl Into<Vec<u8>>, limit: usize) -> Self {
        Self { prefix: Some(prefix.into()), limit, ..Self::default() }
    }

    /// A range query `[start, end)` returning at most `limit` records.
    pub fn range(start: impl Into<Vec<u8>>, end: impl Into<Vec<u8>>, limit: usize) -> Self {
        Self { start: Some(start.into()), end: Some(end.into()), limit, ..Self::default() }
    }
}

/// A bounded, in-place transformation of a working-memory payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Manipulation {
    /// Reverse atom order.
    Reverse,
    /// Rotate atoms left (reduced modulo atom count).
    RotateLeft(usize),
    /// Swap two checked atom positions.
    Swap(usize, usize),
}

// ==================================================================== helpers

fn open_short_term(
    path: &std::path::Path,
    config: short_term_memory::Config,
) -> Result<short_term_memory::Store> {
    if path.exists() {
        Ok(short_term_memory::Store::open(path)?)
    } else {
        Ok(short_term_memory::Store::create(path, config)?)
    }
}

fn open_working(path: &std::path::Path) -> Result<working_memory::Store> {
    if path.exists() {
        Ok(working_memory::Store::open(path)?)
    } else {
        Ok(working_memory::Store::create(path)?)
    }
}

fn open_long_term(path: &std::path::Path) -> Result<long_term_memory::Store> {
    if path.exists() {
        Ok(long_term_memory::Store::open(path)?)
    } else {
        Ok(long_term_memory::Store::create(path)?)
    }
}

fn sensory_write_error(error: sensory_memory::SensoryError) -> MemoryError {
    match error {
        sensory_memory::SensoryError::ReadOnly => {
            MemoryError::invalid(Layer::Sensory, "sensory store is read-only")
        }
        other => MemoryError::Sensory(other),
    }
}

fn to_working_error(error: MemoryError) -> working_memory::Error {
    match error {
        MemoryError::Working(e) => e,
        MemoryError::ShortTerm(e) => {
            working_memory::Error::Io(std::io::Error::other(format!("short-term adapter: {e}")))
        }
        other => working_memory::Error::Invalid(match other {
            MemoryError::Invalid { reason, .. } => reason,
            _ => "façade adapter error",
        }),
    }
}

fn to_long_term_error(error: MemoryError) -> long_term_memory::Error {
    match error {
        MemoryError::LongTerm(e) => e,
        MemoryError::Working(e) => long_term_memory::Error::Io(std::io::Error::other(format!(
            "working-memory adapter: {e}"
        ))),
        other => long_term_memory::Error::Invalid(match other {
            MemoryError::Invalid { reason, .. } => reason,
            _ => "façade adapter error",
        }),
    }
}

fn payload_of(atoms: &[&[u8]]) -> Result<working_memory::Payload> {
    let mut built = [working_memory::Atom::default(); working_memory::CAPACITY];
    if atoms.is_empty() || atoms.len() > built.len() {
        return Err(MemoryError::invalid(Layer::Working, "payload requires 1..=4 atoms"));
    }
    for (slot, bytes) in built.iter_mut().zip(atoms) {
        *slot = working_memory::Atom::new(bytes)?;
    }
    Ok(working_memory::Payload::new(&built[..atoms.len()])?)
}

fn admission_report(admission: &working_memory::Admission) -> AdmissionReport {
    AdmissionReport {
        id: admission.id.0,
        evicted: admission.evicted.iter().flatten().map(|id| id.0).collect(),
    }
}

fn working_item_report(
    item: &working_memory::Item,
    modality: WorkingModality,
) -> WorkingItemReport {
    WorkingItemReport {
        id: item.id().0,
        modality,
        source: item.source(),
        created_ns: item.created_at(),
        refreshed_ns: item.refreshed_at(),
        articulation_ns: item.articulation_ns(),
        atoms: item.payload().atoms().iter().map(|atom| atom.bytes().to_vec()).collect(),
    }
}

fn status_report(status: &short_term_memory::ChunkStatus<'_>) -> ChunkReport {
    let chunk = status.chunk;
    ChunkReport {
        id: chunk.id(),
        fifo_index: status.fifo_index,
        source: chunk.source(),
        inserted_ns: chunk.inserted_at(),
        rehearsed_ns: chunk.rehearsed_at(),
        age_ns: status.age_ns,
        elapsed_ns: status.elapsed_ns,
        intervening_exposures: status.intervening_exposures,
        retention: status.retention,
        items: chunk.items().map(<[u8]>::to_vec).collect(),
    }
}

fn record_report(
    record: &long_term_memory::ExplicitRecord,
    kind: ExplicitKind,
    at: u64,
) -> RecordReport {
    RecordReport {
        key: record.key().bytes().to_vec(),
        value: record.value().bytes().to_vec(),
        kind,
        created_ns: record.created_at(),
        last_review_ns: record.last_review_at(),
        reviews: record.reviews(),
        consolidated: record.is_consolidated(),
        retention: record.retention(at),
        elapsed_ns: at.saturating_sub(record.last_review_at()),
    }
}
