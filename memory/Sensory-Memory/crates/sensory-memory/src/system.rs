//! The canonical sensory system `S_can = {S_iconic, S_echoic, S_haptic}`
//! (Definition 2.3).
//!
//! [`SensoryMemory`] is the component other AGI subsystems embed. It is
//! `Send + Sync`; share it with `Arc`. Each modality store sits behind its own
//! lock, so the three modalities evolve and are accessed fully in parallel —
//! the concurrency-level realisation of Axiom 3.1 (modality independence):
//! no operation on one modality ever waits for, or interferes with, another.
//!
//! ```
//! use sensory_memory::{Modality, SensoryMemory, Stimulus};
//!
//! let mem = SensoryMemory::builder().in_memory()?;
//! let r = mem.register(Modality::Iconic, &Stimulus::new(b"edge map").channel(1))?;
//! let latest = mem.get(Modality::Iconic, 0).expect("just registered");
//! assert_eq!(latest.meta.id, r.id);
//! assert!(latest.activation > 0.99);
//! # Ok::<(), sensory_memory::SensoryError>(())
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::decay::DecayLaw;
use crate::error::{Result, SensoryError};
use crate::modality::{CapacityPolicy, Modality, ModalityParams};
use crate::persist::{Durability, StoreFile, Superblock};
use crate::stats::{ModalityStats, SensoryStats};
use crate::store::{ModalityStore, RegionRecovery};
use crate::time::{Clock, SystemClock, Timestamp};
use crate::trace::{Registration, Stimulus, Trace, TraceId, TraceView};

/// Parameters of the whole system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensoryConfig {
    /// Per-modality parameters, indexed by [`Modality::index`].
    pub params: [ModalityParams; Modality::COUNT],
    /// Capacity validation policy.
    pub capacity_policy: CapacityPolicy,
}

impl Default for SensoryConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl SensoryConfig {
    /// The paper's canonical parameters (Theorems 4.1, 4.4; Axiom 3.4).
    pub const fn canonical() -> Self {
        SensoryConfig {
            params: [
                ModalityParams::canonical(Modality::Iconic),
                ModalityParams::canonical(Modality::Echoic),
                ModalityParams::canonical(Modality::Haptic),
            ],
            capacity_policy: CapacityPolicy::Specification,
        }
    }

    /// Parameters of `m`.
    #[inline]
    pub fn params(&self, m: Modality) -> &ModalityParams {
        &self.params[m.index()]
    }

    /// Mutable parameters of `m`.
    #[inline]
    pub fn params_mut(&mut self, m: Modality) -> &mut ModalityParams {
        &mut self.params[m.index()]
    }

    /// Validates every modality.
    pub fn validate(&self) -> Result<()> {
        Modality::ALL
            .iter()
            .try_for_each(|&m| self.params(m).validate(m, self.capacity_policy))
    }
}

/// How an existing store file is located/created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenMode {
    /// Open the file if it exists, otherwise create it. Default.
    #[default]
    OpenOrCreate,
    /// Fail if the file exists.
    CreateNew,
    /// Fail if the file does not exist.
    OpenExisting,
}

/// What to do when an existing file's parameters differ from the configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParamPolicy {
    /// Refuse to open ([`SensoryError::IncompatibleParameters`]). Default.
    #[default]
    Strict,
    /// Use the parameters stored in the file.
    AdoptStored,
}

/// How time elapsed while the system was offline is treated on recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RecoveryPolicy {
    /// Decay continued in real time while offline: traces whose deadline
    /// passed are no longer retrievable. Physically faithful. Default.
    #[default]
    RealTime,
    /// Time is frozen while offline: all onsets/deadlines are shifted so the
    /// most recent onset coincides with the reopen instant. Suited to
    /// checkpoint/restart of a simulated agent. The shift is persisted.
    Resume,
}

/// Outcome of opening a persistent system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecoveryReport {
    /// Whether a new file was created (no recovery performed).
    pub created: bool,
    /// Per-region recovery, indexed by [`Modality::index`].
    pub regions: [RegionRecovery; Modality::COUNT],
    /// The file was shorter than declared and was repaired.
    pub repaired_truncation: bool,
    /// Nanoseconds added to every timestamp under [`RecoveryPolicy::Resume`].
    pub rebased_ns: u64,
}

impl RecoveryReport {
    /// Total traces loaded.
    pub fn loaded(&self) -> usize {
        self.regions.iter().map(|r| r.loaded).sum()
    }

    /// Total slots discarded as corrupt.
    pub fn corrupt(&self) -> usize {
        self.regions.iter().map(|r| r.corrupt).sum()
    }
}

/// Builder for [`SensoryMemory`].
#[derive(Debug, Clone, Default)]
pub struct SensoryMemoryBuilder {
    config: SensoryConfig,
    clock: Option<Arc<dyn Clock>>,
    durability: Durability,
    open_mode: OpenMode,
    param_policy: ParamPolicy,
    recovery: RecoveryPolicy,
    read_only: bool,
}

impl SensoryMemoryBuilder {
    /// Replaces the whole configuration.
    #[must_use]
    pub fn config(mut self, config: SensoryConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets the parameters of one modality.
    #[must_use]
    pub fn params(mut self, m: Modality, params: ModalityParams) -> Self {
        self.config.params[m.index()] = params;
        self
    }

    /// Sets the slot payload size of one modality.
    #[must_use]
    pub fn max_payload(mut self, m: Modality, bytes: usize) -> Self {
        self.config.params[m.index()].max_payload = bytes;
        self
    }

    /// Sets the capacity validation policy.
    #[must_use]
    pub fn capacity_policy(mut self, policy: CapacityPolicy) -> Self {
        self.config.capacity_policy = policy;
        self
    }

    /// Uses a custom clock (default: [`SystemClock`]).
    #[must_use]
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Durability policy for persistent systems.
    #[must_use]
    pub fn durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// File open mode.
    #[must_use]
    pub fn open_mode(mut self, mode: OpenMode) -> Self {
        self.open_mode = mode;
        self
    }

    /// Parameter-mismatch policy.
    #[must_use]
    pub fn param_policy(mut self, policy: ParamPolicy) -> Self {
        self.param_policy = policy;
        self
    }

    /// Offline-time policy on recovery.
    #[must_use]
    pub fn recovery(mut self, policy: RecoveryPolicy) -> Self {
        self.recovery = policy;
        self
    }

    /// Opens persistent stores read-only (shared lock; all mutations fail
    /// with [`SensoryError::ReadOnly`]).
    #[must_use]
    pub fn read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    fn take_clock(&mut self) -> Arc<dyn Clock> {
        self.clock.take().unwrap_or_else(|| Arc::new(SystemClock::new()))
    }

    /// Builds a volatile, in-memory system.
    pub fn in_memory(mut self) -> Result<SensoryMemory> {
        self.config.validate()?;
        let clock = self.take_clock();
        let mut stores = Vec::with_capacity(Modality::COUNT);
        for m in Modality::ALL {
            stores.push(ModalityStore::new(m, *self.config.params(m), self.config.capacity_policy)?);
        }
        Ok(SensoryMemory::assemble(stores, clock, None, None, 1, false))
    }

    /// Opens (or creates) a persistent system backed by the `.smem` file at `path`.
    pub fn open(mut self, path: impl AsRef<Path>) -> Result<SensoryMemory> {
        let path = path.as_ref();
        let clock = self.take_clock();
        if self.read_only && self.open_mode == OpenMode::CreateNew {
            return Err(SensoryError::InvalidConfig("cannot create a store read-only".into()));
        }
        let exists = path.exists();
        match (self.open_mode, exists) {
            (OpenMode::CreateNew, true) => return Err(SensoryError::AlreadyExists(path.to_path_buf())),
            (OpenMode::OpenExisting, false) => return Err(SensoryError::NotFound(path.to_path_buf())),
            (_, false) if self.read_only => return Err(SensoryError::NotFound(path.to_path_buf())),
            _ => {}
        }
        if !exists {
            match self.create(path, clock.clone()) {
                Err(SensoryError::AlreadyExists(_)) if self.open_mode == OpenMode::OpenOrCreate => {}
                other => return other,
            }
        }
        self.open_existing(path, clock)
    }

    fn create(&self, path: &Path, clock: Arc<dyn Clock>) -> Result<SensoryMemory> {
        self.config.validate()?;
        let file = Arc::new(StoreFile::create(path, &self.config.params, self.durability)?);
        let mut stores = Vec::with_capacity(Modality::COUNT);
        for m in Modality::ALL {
            stores.push(ModalityStore::new_backed(m, file.clone())?);
        }
        let report = RecoveryReport {
            created: true,
            ..RecoveryReport::default()
        };
        Ok(SensoryMemory::assemble(stores, clock, Some(file), Some(report), 1, false))
    }

    fn open_existing(&self, path: &Path, clock: Arc<dyn Clock>) -> Result<SensoryMemory> {
        let (file, open_report) = StoreFile::open(path, self.durability, self.read_only)?;
        if self.param_policy == ParamPolicy::Strict {
            check_params(file.superblock(), &self.config)?;
        }
        let file = Arc::new(file);
        let now = clock.now();
        let mut report = RecoveryReport {
            created: false,
            repaired_truncation: open_report.repaired_truncation,
            ..RecoveryReport::default()
        };
        let mut stores = Vec::with_capacity(Modality::COUNT);
        for m in Modality::ALL {
            let (store, rec) = ModalityStore::recover(m, file.clone(), now)?;
            report.regions[m.index()] = rec;
            stores.push(store);
        }
        let max_onset = report.regions.iter().map(|r| r.max_onset).max().unwrap_or(0);
        if self.recovery == RecoveryPolicy::Resume && report.loaded() > 0 {
            let shift = now.as_nanos().saturating_sub(max_onset);
            for (i, s) in stores.iter_mut().enumerate() {
                s.rebase(shift)?;
                if shift > 0 {
                    report.regions[i].expired = s.occupied() - s.retrievable_count(now);
                }
            }
            report.rebased_ns = shift;
            file.sync()?;
        }
        let next_id = report.regions.iter().map(|r| r.max_seq).max().unwrap_or(0) + 1;
        Ok(SensoryMemory::assemble(
            stores,
            clock,
            Some(file),
            Some(report),
            next_id,
            self.read_only,
        ))
    }
}

fn check_params(sb: &Superblock, cfg: &SensoryConfig) -> Result<()> {
    let mut diffs = Vec::new();
    for m in Modality::ALL {
        let have = sb.region(m).params();
        let want = cfg.params(m);
        if have.capacity != want.capacity {
            diffs.push(format!("{m}.capacity file={} config={}", have.capacity, want.capacity));
        }
        if have.max_payload != want.max_payload {
            diffs.push(format!("{m}.max_payload file={} config={}", have.max_payload, want.max_payload));
        }
        if have.tau.to_bits() != want.tau.to_bits() {
            diffs.push(format!("{m}.tau file={} config={}", have.tau, want.tau));
        }
        if have.epsilon.to_bits() != want.epsilon.to_bits() {
            diffs.push(format!("{m}.epsilon file={} config={}", have.epsilon, want.epsilon));
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(SensoryError::IncompatibleParameters(diffs.join(", ")))
    }
}

/// Every retrievable trace of every modality at one instant (whole report).
#[derive(Debug, Clone, PartialEq)]
pub struct SensorySnapshot {
    /// Evaluation instant.
    pub at: Timestamp,
    /// Retrievable traces per modality (newest first), indexed by [`Modality::index`].
    pub traces: [Vec<Trace>; Modality::COUNT],
}

impl SensorySnapshot {
    /// Traces of modality `m`.
    pub fn modality(&self, m: Modality) -> &[Trace] {
        &self.traces[m.index()]
    }

    /// Total traces.
    pub fn len(&self) -> usize {
        self.traces.iter().map(Vec::len).sum()
    }

    /// Whether no trace is retrievable.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The canonical tri-modal sensory memory.
#[derive(Debug)]
pub struct SensoryMemory {
    stores: [Mutex<ModalityStore>; Modality::COUNT],
    next_id: AtomicU64,
    clock: Arc<dyn Clock>,
    file: Option<Arc<StoreFile>>,
    recovery: Option<RecoveryReport>,
    read_only: bool,
}

impl SensoryMemory {
    /// Starts building a system with canonical parameters.
    pub fn builder() -> SensoryMemoryBuilder {
        SensoryMemoryBuilder::default()
    }

    /// A volatile system with canonical parameters and the system clock.
    pub fn canonical() -> Result<SensoryMemory> {
        Self::builder().in_memory()
    }

    fn assemble(
        stores: Vec<ModalityStore>,
        clock: Arc<dyn Clock>,
        file: Option<Arc<StoreFile>>,
        recovery: Option<RecoveryReport>,
        next_id: u64,
        read_only: bool,
    ) -> SensoryMemory {
        let mut it = stores.into_iter().map(Mutex::new);
        let stores = [(); Modality::COUNT].map(|()| it.next().expect("one store per modality"));
        SensoryMemory {
            stores,
            next_id: AtomicU64::new(next_id),
            clock,
            file,
            recovery,
            read_only,
        }
    }

    #[inline]
    pub(crate) fn lock(&self, m: Modality) -> MutexGuard<'_, ModalityStore> {
        // Store invariants are re-established before any call that could
        // panic, so a poisoned lock still guards a consistent store.
        self.stores[m.index()].lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(crate) fn ensure_writable(&self) -> Result<()> {
        if self.read_only {
            Err(SensoryError::ReadOnly)
        } else {
            Ok(())
        }
    }

    // ------------------------------------------------------------ metadata

    /// Current time on the sensory timeline.
    #[inline]
    pub fn now(&self) -> Timestamp {
        self.clock.now()
    }

    /// The clock driving this system.
    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// Parameters of modality `m`.
    pub fn params(&self, m: Modality) -> ModalityParams {
        *self.lock(m).params()
    }

    /// Decay law of modality `m`.
    pub fn law(&self, m: Modality) -> DecayLaw {
        *self.lock(m).law()
    }

    /// Whether the system is backed by a `.smem` file.
    pub fn is_persistent(&self) -> bool {
        self.file.is_some()
    }

    /// Whether the system was opened read-only.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Path of the backing file.
    pub fn path(&self) -> Option<PathBuf> {
        self.file.as_ref().map(|f| f.path().to_path_buf())
    }

    /// Store identifier of the backing file (UUID string).
    pub fn store_id(&self) -> Option<String> {
        self.file.as_ref().map(|f| f.superblock().uuid_string())
    }

    /// Recovery report of a persistent system.
    pub fn recovery_report(&self) -> Option<&RecoveryReport> {
        self.recovery.as_ref()
    }

    /// Runs `f` with shared access to the store of `m` (holding its lock).
    pub fn with_store<R>(&self, m: Modality, f: impl FnOnce(&ModalityStore) -> R) -> R {
        f(&self.lock(m))
    }

    // ------------------------------------------------------------ insertion

    /// Registers a stimulus in modality `m` at the current time. O(1).
    pub fn register(&self, m: Modality, stimulus: &Stimulus<'_>) -> Result<Registration> {
        self.ensure_writable()?;
        let mut store = self.lock(m);
        // Time is sampled under the modality lock so onsets are ordered
        // consistently with ring order.
        let now = self.clock.now();
        store.register(stimulus, now, || self.allocate_id())
    }

    /// Registers a stimulus with an explicit onset (sensor timestamp, replay).
    /// Onsets must be non-decreasing per modality.
    pub fn register_at(&self, m: Modality, stimulus: &Stimulus<'_>, onset: Timestamp) -> Result<Registration> {
        self.ensure_writable()?;
        self.lock(m).register(stimulus, onset, || self.allocate_id())
    }

    fn allocate_id(&self) -> TraceId {
        let raw = self.next_id.fetch_add(1, Ordering::Relaxed);
        TraceId::new(raw).expect("ids start at 1")
    }

    // ------------------------------------------------------------ retrieval

    /// Owned copy of the `k`-th most recent trace of `m` (`k = 0` newest), if
    /// retrievable now. O(1) (Theorem 4.5).
    pub fn get(&self, m: Modality, k: usize) -> Option<Trace> {
        let now = self.clock.now();
        self.get_at(m, k, now)
    }

    /// [`get`](Self::get) evaluated at instant `at`.
    pub fn get_at(&self, m: Modality, k: usize, at: Timestamp) -> Option<Trace> {
        self.lock(m).get(k, at).map(|v| v.to_owned_trace())
    }

    /// Zero-copy access to the `k`-th most recent trace of `m`. `f` runs while
    /// the modality lock is held; keep it short.
    pub fn with_trace<R>(&self, m: Modality, k: usize, f: impl FnOnce(&TraceView<'_>) -> R) -> Option<R> {
        let now = self.clock.now();
        let mut store = self.lock(m);
        store.get(k, now).map(|v| f(&v))
    }

    /// Looks up a trace by id in modality `m`, if still retrievable. O(C).
    pub fn find(&self, m: Modality, id: TraceId) -> Option<Trace> {
        let now = self.clock.now();
        self.lock(m).find(id, now).map(|v| v.to_owned_trace())
    }

    /// Retrievable traces of `m`, newest first.
    pub fn retrievable(&self, m: Modality) -> Vec<Trace> {
        let now = self.clock.now();
        self.lock(m).iter_retrievable(now).map(|v| v.to_owned_trace()).collect()
    }

    /// Visits retrievable traces of `m` (newest first) without copying.
    pub fn for_each_retrievable(&self, m: Modality, mut f: impl FnMut(&TraceView<'_>)) {
        let now = self.clock.now();
        let store = self.lock(m);
        store.iter_retrievable(now).for_each(|v| f(&v));
    }

    /// Number of traces of `m` retrievable now.
    pub fn retrievable_count(&self, m: Modality) -> usize {
        let now = self.clock.now();
        self.lock(m).retrievable_count(now)
    }

    /// Whole report: every retrievable trace of every modality at one instant.
    pub fn snapshot(&self) -> SensorySnapshot {
        let at = self.clock.now();
        self.snapshot_at(at)
    }

    /// [`snapshot`](Self::snapshot) at instant `at`.
    pub fn snapshot_at(&self, at: Timestamp) -> SensorySnapshot {
        SensorySnapshot {
            at,
            traces: Modality::ALL.map(|m| self.lock(m).iter_retrievable(at).map(|v| v.to_owned_trace()).collect()),
        }
    }

    // ------------------------------------------------------------ mutation

    /// Marks trace `id` of `m` as attended. Returns whether it was stored.
    pub fn mark_attended(&self, m: Modality, id: TraceId) -> Result<bool> {
        self.ensure_writable()?;
        self.lock(m).mark_attended(id)
    }

    /// Erases trace `id` of `m`. Returns whether it was stored.
    pub fn forget(&self, m: Modality, id: TraceId) -> Result<bool> {
        self.ensure_writable()?;
        self.lock(m).forget(id)
    }

    /// Erases all decayed traces from memory and disk. Returns the count.
    pub fn forget_expired(&self) -> Result<usize> {
        self.ensure_writable()?;
        let now = self.clock.now();
        let mut n = 0;
        for m in Modality::ALL {
            n += self.lock(m).forget_expired(now)?;
        }
        Ok(n)
    }

    /// Erases every trace of `m`.
    pub fn clear(&self, m: Modality) -> Result<()> {
        self.ensure_writable()?;
        self.lock(m).clear()
    }

    /// Erases every trace of every modality.
    pub fn clear_all(&self) -> Result<()> {
        Modality::ALL.iter().try_for_each(|&m| self.clear(m))
    }

    // ------------------------------------------------------------ operations

    /// Operational snapshot.
    pub fn stats(&self) -> SensoryStats {
        let now = self.clock.now();
        SensoryStats {
            modalities: Modality::ALL.map(|m| {
                let s = self.lock(m);
                ModalityStats {
                    modality: m,
                    capacity: s.capacity(),
                    occupied: s.occupied(),
                    retrievable: s.retrievable_count(now),
                    counters: s.counters(),
                }
            }),
            file: self.file.as_ref().map(|f| f.stats()),
            next_id: self.next_id.load(Ordering::Relaxed),
        }
    }

    /// Forces all written traces to stable storage. No-op for in-memory systems.
    pub fn flush(&self) -> Result<()> {
        match &self.file {
            Some(f) => f.sync(),
            None => Ok(()),
        }
    }

    /// Flushes and closes the system, reporting any final I/O error
    /// (dropping also flushes, but silently).
    pub fn close(self) -> Result<()> {
        self.flush()
    }
}
