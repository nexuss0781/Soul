//! # Lesson memory — the P0/P1 episodic contract for the first lessons
//!
//! This module is the root-level wrapper the memory specification asks for
//! (memory spec §7). It is deliberately smaller than the shipped four-layer
//! architecture: it owns **typed episodes**, a **lesson clock**, three **query
//! paths**, **affect tagging**, **persistence with one format per store**, and a
//! manifest that is the only cross-store index.
//!
//! ```text
//! LessonMemory
//!   ├─ SensoryBuffer   volatile memory-systems façade (+ optional LTR1 mirror)
//!   ├─ EpisodeStore    required  memory/episodes.lep   LEP1 / EP02 records
//!   ├─ Journal         required  memory/journal.jrn    JRN1
//!   ├─ TraceStore      optional  memory/traces.ltr     LTR1
//!   ├─ LessonSemantics derived fold over episodes (no store)
//!   └─ MemoryManifest  required  memory/MANIFEST.json  JSON
//! ```
//!
//! ## Provenance (unified design §3, D1)
//!
//! Every record carries `actor` and `op`; every mutation is journaled *before*
//! it is applied — a `Review` so retention survives a restart, a `Tombstone` so
//! a deletion is auditable, an `OpMarker` for checkpoints/config changes/
//! reinforcement. Forgetting hides an episode from every read while keeping its
//! audit record. Semantic and procedural views are a deterministic fold over
//! the live episodes, never a second store.
//!
//! `soul-model.aiwm` (model factors) and `soul-model.alpha` (learning evidence)
//! live beside the memory directory and are owned by [`crate::SoulModel`].
//!
//! ## Design rules
//!
//! 1. **One owner per file.** A store never writes another store's file; the
//!    manifest records cross-store consistency.
//! 2. **Explicit time.** Every store takes an instant; nothing reads a hidden
//!    clock. The lesson clock is persisted so a restart resumes monotonically.
//! 3. **Fail closed.** Unknown magic or an unknown major version is an error,
//!    never a silent reinterpretation. Only an incomplete *final* record is
//!    repaired, and the repair is reported.
//! 4. **Affect lives in the episode.** Valence and precision are stored once,
//!    inside the record — never in a second file that could disagree.
//!
//! ## Example
//!
//! ```
//! use soul_model::memory::{Episode, LessonMemory, MemoryOpenOptions};
//! use memory_systems::Sense;
//!
//! let mut memory = LessonMemory::open_volatile()?;
//! let at = memory.tick();
//! let trace = memory.sense(Sense::Haptic, b"good", 1, at)?;
//! let mut episode = Episode::new(0, 0, 0, at, b"cue:red");
//! episode.trace_ids.push(trace.id);
//! episode.world_outcome = b"good".to_vec();
//! episode.teacher_signal = 1;
//! let key = memory.record(&episode)?;
//! assert_eq!(memory.recall(&key)?.as_ref(), Some(&episode));
//! assert_eq!(memory.recall_context(0, b"cue:red", 8)?.len(), 1);
//! assert!(memory.retention(&key)? <= 1.0);
//! # Ok::<(), soul_model::memory::MemoryError>(())
//! ```

mod emotion;
mod episode;
mod episodes;
mod error;
mod evidence;
mod format;
mod journal;
mod layers;
mod manifest;
mod semantic;
mod sensory;
mod snapshot;
mod traces;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub use emotion::{
    EMOTION_ENCODED_LEN, EMOTION_ENCODED_LEN_V1, EMOTION_HEADER_LEN, EMOTION_MAGIC,
    EMOTION_PAYLOAD_LEN_V1, EMOTION_VERSION, EMOTION_VERSION_V1, EmotionSnapshot, decode_emotion,
    encode_emotion,
};
pub use episode::{
    Actor, EPISODE_MAGIC, EPISODE_MAGIC_V1, Episode, EpisodeOp, FLAG_NO_TEACHER, FLAG_PASSIVE,
    FLAG_PROBE, MAX_ENCODED_BYTES, MAX_FIELD_BYTES, MAX_KEY_BYTES, MAX_REF_BYTES, MAX_TRACES,
    SCHEMA_VERSION, SCHEMA_VERSION_V1, hex_decode, hex_encode,
};
pub use episodes::{
    EPISODES_MAGIC, EPISODES_VERSION, EpisodeStore, RecoveryReport, StoreStats, power_retention,
};
pub use error::{MemoryError, MemoryResult};
pub use evidence::{
    EVIDENCE_VERSION, EvidenceCommit, EvidenceHeader, EvidenceMatrix, LearningEvidence, PriorKind,
    decode_evidence, encode_evidence, read_evidence, read_evidence_header, write_evidence,
    write_evidence_at,
};
pub use format::{checksum_hex, fnv1a64, write_atomic};
pub use journal::{
    JOURNAL_MAGIC, JOURNAL_VERSION, Journal, JournalEntry, MAX_SUMMARY_BYTES, OpMarkerKind,
    RecallKind, TombstoneReason,
};
pub use layers::{LayerDigest, MemoryLayers};
pub use manifest::{JsonValue, MANIFEST_FILE, MANIFEST_FORMAT, MemoryManifest, StoreEntry};
pub use semantic::{
    Cell, Contingency, LessonSemantics, Procedure, procedural_key, procedure_strength,
    repeated_action_key, semantic_key,
};
pub use sensory::{Registration, SensoryBuffer, modality_code, modality_from_code};
pub use snapshot::{EpisodeSnapshot, SNAPSHOT_MAGIC, SNAPSHOT_VERSION};
pub use traces::{
    DEFAULT_CAPACITY as DEFAULT_TRACE_CAPACITY, MAX_PAYLOAD as MAX_TRACE_PAYLOAD, TRACES_MAGIC,
    TRACES_VERSION, TraceRecord, TraceStore,
};

/// Directory (under the artifact root) that holds the lesson stores.
pub const MEMORY_DIR: &str = "memory";
/// Live episode log file name.
pub const EPISODES_FILE: &str = "episodes.lep";
/// Optional raw-trace file name.
pub const TRACES_FILE: &str = "traces.ltr";
/// Provenance journal file name (`JRN1`).
pub const JOURNAL_FILE: &str = "journal.jrn";
/// Stage-checkpoint directory name.
pub const CHECKPOINTS_DIR: &str = "checkpoints";

/// Default simulated step: one second.
pub const DEFAULT_STEP_NS: u64 = 1_000_000_000;

/// Options for [`LessonMemory::open_persistent_with`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryOpenOptions {
    /// Whether the optional `traces.ltr` raw-trace store is enabled.
    pub enable_trace_store: bool,
    /// Ring capacity of the trace store.
    pub trace_capacity: usize,
    /// Simulated step length, nanoseconds.
    pub step_ns: u64,
    /// Maximum episodes per stage before the oldest are forgotten (0 = unbounded).
    pub max_episodes_per_stage: usize,
    /// Whether `step_ns` was explicitly set by the caller (used to
    /// distinguish "caller pinned the step" from "use default/manifest").
    step_ns_explicit: bool,
}

impl Default for MemoryOpenOptions {
    fn default() -> Self {
        Self {
            enable_trace_store: false,
            trace_capacity: DEFAULT_TRACE_CAPACITY,
            step_ns: DEFAULT_STEP_NS,
            max_episodes_per_stage: 0,
            step_ns_explicit: false,
        }
    }
}

impl MemoryOpenOptions {
    /// Enables the optional raw-trace store.
    #[must_use]
    pub const fn with_trace_store(mut self) -> Self {
        self.enable_trace_store = true;
        self
    }

    /// Bounds episodic growth per stage (P1, M-13).
    #[must_use]
    pub const fn with_stage_cap(mut self, cap: usize) -> Self {
        self.max_episodes_per_stage = cap;
        self
    }

    /// Overrides the simulated step length.
    ///
    /// Precedence on open (highest first): an explicitly set `with_step_ns(...)`
    /// value, then the persisted manifest `step_ns` when it is non-zero, then
    /// [`DEFAULT_STEP_NS`]. Call this only when the caller wants to pin the step
    /// regardless of what the manifest recorded.
    #[must_use]
    pub const fn with_step_ns(mut self, step_ns: u64) -> Self {
        self.step_ns = step_ns;
        self.step_ns_explicit = true;
        self
    }
}

/// Aggregate memory statistics, for `LessonReport` and `SoulModel::memory_summary`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Live episodes.
    pub episodes: usize,
    /// Payload bytes of the live episode log.
    pub episode_bytes: u64,
    /// Traces still retrievable in the volatile sensory ring.
    pub retrievable_traces: usize,
    /// Raw traces held by the optional store.
    pub stored_traces: usize,
    /// The lesson clock.
    pub clock_ns: u64,
    /// Whether any lesson store is on disk.
    pub persistent: bool,
    /// Whether the optional raw-trace store is on disk.
    pub trace_store_persistent: bool,
    /// Stage checkpoints written so far.
    pub checkpoints: u64,
    /// Editable store state not yet committed.
    pub dirty: bool,
    /// Live journal entries (audit trail length).
    pub journal_entries: usize,
    /// Forgotten (tombstoned) episodes.
    pub tombstones: usize,
    /// The open-session counter.
    pub epoch: u64,
    /// The next trial number.
    pub next_trial: u64,
}

/// What to export after a practice run (memory spec §12.5).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportReport {
    /// Files written, relative to the export root.
    pub written: Vec<String>,
}

impl ExportReport {
    /// Records one written file.
    fn push(&mut self, path: &Path) {
        self.written.push(path.display().to_string());
    }
}

/// Counts the compacted stage checkpoints on disk, so a reopened store reports
/// the same generation history it wrote.
fn count_checkpoints(memory_dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(memory_dir.join(CHECKPOINTS_DIR)) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "lep")
        })
        .count() as u64
}

/// The lesson's memory façade: one clock, typed episodes, three query paths,
/// affect tagging, and per-store persistence.
#[derive(Debug)]
pub struct LessonMemory {
    sensory: SensoryBuffer,
    episodes: EpisodeStore,
    journal: Journal,
    manifest: MemoryManifest,
    root: Option<PathBuf>,
    step_ns: u64,
    clock_ns: u64,
    enabled: bool,
    stage_cap: usize,
    checkpoints: u64,
    /// Keys forgotten at some point; every read path consults it together with
    /// the store (a tombstoned key must miss even if the record is still there).
    tombstones: BTreeSet<Vec<u8>>,
    /// Next trial number to hand out; persists in the manifest so numbering
    /// never repeats across restarts (design §3.4).
    next_trial: u64,
}

impl LessonMemory {
    /// A purely in-memory memory for unit tests and deterministic simulations.
    pub fn open_volatile() -> MemoryResult<Self> {
        Ok(Self {
            sensory: SensoryBuffer::volatile()?,
            episodes: EpisodeStore::volatile(),
            journal: Journal::volatile(),
            manifest: MemoryManifest::new(0),
            root: None,
            step_ns: DEFAULT_STEP_NS,
            clock_ns: 0,
            enabled: true,
            stage_cap: 0,
            checkpoints: 0,
            tombstones: BTreeSet::new(),
            next_trial: 0,
        })
    }

    /// A persistent memory rooted at `dir` (the artifact root).
    ///
    /// Creates `dir/memory/` and opens `episodes.lep` there, repairing an
    /// incomplete tail if one is found. The optional trace store is off.
    pub fn open_persistent(dir: &Path) -> MemoryResult<Self> {
        Self::open_persistent_with(dir, MemoryOpenOptions::default())
    }

    /// A persistent memory with explicit options.
    ///
    /// When `MANIFEST.json` is present its clock cursor and step are adopted, so
    /// the lesson clock resumes where the last commit left it (memory spec §8).
    /// Precedence for `step_ns`: an explicitly set
    /// [`MemoryOpenOptions::with_step_ns`] value, then the persisted manifest
    /// value when non-zero, then [`DEFAULT_STEP_NS`].
    pub fn open_persistent_with(dir: &Path, options: MemoryOpenOptions) -> MemoryResult<Self> {
        let memory_dir = dir.join(MEMORY_DIR);
        std::fs::create_dir_all(&memory_dir)
            .map_err(|source| MemoryError::io("creating memory directory", source))?;
        let (episodes, episodes_recovery) = EpisodeStore::open(&memory_dir.join(EPISODES_FILE))?;
        // The journal opens before anything is applied: it is the authority on
        // reviews and tombstones, and a torn tail is repaired here exactly like
        // the episode log's.
        let journal = Journal::open(&memory_dir.join(JOURNAL_FILE))?;
        let (traces, traces_recovery) = if options.enable_trace_store {
            let (store, recovery) =
                TraceStore::open(&memory_dir.join(TRACES_FILE), options.trace_capacity)?;
            (Some(store), Some(recovery))
        } else {
            (None, None)
        };
        // Restore the volatile register from the raw-trace mirror first, so the
        // sensory clock already sits at the earliest surviving trace.
        let sensory = SensoryBuffer::restored(traces)?;
        let manifest_path = memory_dir.join(MANIFEST_FILE);
        let manifest_on_disk = MemoryManifest::read(&manifest_path)?;
        let manifest_existed = manifest_on_disk.is_some();
        let manifest = manifest_on_disk.unwrap_or_else(|| {
            let mut manifest = MemoryManifest::new(episodes.updated_ns());
            manifest.stores.push(StoreEntry::required(
                "episodes",
                EPISODES_FILE,
                "LEP1",
                EPISODES_VERSION,
            ));
            // The optional trace store is declared even when it is off: the
            // manifest then says "not present" instead of staying silent.
            let mut traces = StoreEntry::optional("traces", TRACES_FILE, "LTR1", TRACES_VERSION);
            traces.present = false;
            manifest.stores.push(traces);
            manifest
        });
        let clock_ns = manifest.clock_ns.max(episodes.updated_ns());
        // Trial numbering continues across restarts (§3.4). A legacy manifest has
        // no cursor, so it is derived from the newest recorded trial.
        let next_trial = match manifest.next_trial {
            manifest::NEXT_TRIAL_DERIVE => u64::from(
                episodes
                    .max_trial()
                    .map_or(0, |trial| trial.saturating_add(1)),
            ),
            recorded => recorded.max(u64::from(
                episodes
                    .max_trial()
                    .map_or(0, |trial| trial.saturating_add(1)),
            )),
        };
        let tombstones: BTreeSet<Vec<u8>> =
            journal.tombstones().map(|(key, ..)| key.to_vec()).collect();
        let step_ns = if options.step_ns_explicit {
            options.step_ns.max(1)
        } else if manifest.step_ns != 0 {
            manifest.step_ns
        } else {
            DEFAULT_STEP_NS
        };
        let mut memory = Self {
            sensory,
            episodes,
            journal,
            manifest,
            root: Some(dir.to_path_buf()),
            step_ns,
            clock_ns,
            enabled: true,
            stage_cap: options.max_episodes_per_stage,
            checkpoints: count_checkpoints(&memory_dir),
            tombstones,
            next_trial,
        };
        // When a manifest existed on disk, verify it against the just-loaded
        // stores BEFORE syncing. Sync rewrites entries from live stats, so
        // verifying after sync would compare the manifest against itself and
        // could never detect tampering. A store that was repaired on open is
        // exempt: the repair already rewrote that store file to a valid prefix,
        // so its manifest entry is legitimately stale and will be resynced below.
        if manifest_existed {
            memory.verify_manifest_inner(
                episodes_recovery.repaired(),
                traces_recovery
                    .as_ref()
                    .is_some_and(|report| report.repaired()),
            )?;
        }
        memory.sync_manifest_stores();
        // Retention is rebuilt from the journal, so review credit survives the
        // restart (design §3.3). A review entry for a key that no longer exists
        // (forgotten, or compacted away) is simply skipped.
        let mut tallies: BTreeMap<Vec<u8>, (u64, u64)> = BTreeMap::new();
        for (key, at_ns, _) in memory.journal.reviews() {
            let entry = tallies.entry(key.to_vec()).or_insert((0, at_ns));
            entry.0 = entry.0.saturating_add(1);
            entry.1 = at_ns;
        }
        for (key, (count, last_review_ns)) in tallies {
            memory.episodes.restore_review(&key, count, last_review_ns);
        }
        // Escape hatch for a crash between a journal append and the store
        // commit: a tombstoned record still present on disk is dropped now.
        let tombstoned = memory.tombstones.clone();
        if memory.episodes.apply_tombstones(&tombstoned) > 0 {
            memory.episodes.commit(memory.clock_ns)?;
        }
        // Every persistent open takes a new epoch (§3.4) and publishes it with
        // the first commit; the bump is recorded in the manifest immediately so
        // a crash before the first commit cannot repeat the epoch.
        memory.manifest.epoch = memory.manifest.epoch.saturating_add(1);
        memory.manifest.next_trial = memory.next_trial;
        memory.manifest.legacy = false;
        memory.manifest.write(&memory_dir.join(MANIFEST_FILE))?;
        // Put the restored register on the lesson clock, so trace decay is
        // evaluated "now" rather than at the newest surviving trace.
        memory.sensory.advance(memory.clock_ns);
        // A store that was repaired on open is rewritten through a normal commit
        // so the manifest and the log agree again. The store's own open() may
        // have already cleared its dirty flag after repairing the file, so also
        // commit when recovery happened.
        if episodes_recovery.repaired()
            || traces_recovery
                .as_ref()
                .is_some_and(|report| report.repaired())
            || memory.episodes.is_dirty()
        {
            memory.commit()?;
        }
        Ok(memory)
    }

    /// The lesson clock.
    pub const fn now_ns(&self) -> u64 {
        self.clock_ns
    }

    /// The artifacts root, when persistent.
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// The memory directory, when persistent.
    pub fn memory_dir(&self) -> Option<PathBuf> {
        self.root.as_ref().map(|root| root.join(MEMORY_DIR))
    }

    /// Whether any lesson store persists to disk.
    pub const fn is_persistent(&self) -> bool {
        self.root.is_some()
    }

    /// Whether memory is switched on (memory-off mode is a test ablation).
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Switches memory on or off. Off means: no tick, no sense, no record, and
    /// every recall returns empty (memory spec §8 invariant).
    pub const fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Simulated step length, nanoseconds.
    pub const fn step_ns(&self) -> u64 {
        self.step_ns
    }

    /// Overrides the simulated step length.
    pub fn set_step_ns(&mut self, step_ns: u64) -> MemoryResult<()> {
        if step_ns == 0 {
            return Err(MemoryError::Invalid("step_ns must be positive"));
        }
        self.step_ns = step_ns;
        Ok(())
    }

    /// Advances the lesson clock by one simulated step and returns the new instant.
    pub fn tick(&mut self) -> u64 {
        if self.enabled {
            self.clock_ns = self.clock_ns.saturating_add(self.step_ns);
            self.sensory.advance(self.clock_ns);
        }
        self.clock_ns
    }

    /// Advances the lesson clock to `at_ns` (never backwards) and returns it.
    pub fn advance_to(&mut self, at_ns: u64) -> u64 {
        if self.enabled && at_ns > self.clock_ns {
            self.clock_ns = at_ns;
            self.sensory.advance(self.clock_ns);
        }
        self.clock_ns
    }

    /// Registers one percept at `at_ns` and returns its receipt.
    pub fn sense(
        &mut self,
        modality: memory_systems::Sense,
        payload: &[u8],
        kind: u16,
        at_ns: u64,
    ) -> MemoryResult<Registration> {
        if !self.enabled {
            return Err(MemoryError::Invalid("memory is off"));
        }
        self.sensory.sense(modality, payload, kind, at_ns)
    }

    /// Registers one percept on the lesson clock's current instant.
    pub fn sense_now(
        &mut self,
        modality: memory_systems::Sense,
        payload: &[u8],
        kind: u16,
    ) -> MemoryResult<Registration> {
        self.sense(modality, payload, kind, self.clock_ns)
    }

    /// Writes one episode and returns its key.
    ///
    /// The record's `actor` and `op` are whatever the caller set (they default to
    /// `System` / `ObserveStep`, the pre-provenance meaning). A record whose
    /// `epoch` is 0 is stamped with the memory's own epoch, so no live record is
    /// ever ambiguous about the session that wrote it (design §3.2/§3.4).
    pub fn record(&mut self, episode: &Episode) -> MemoryResult<Vec<u8>> {
        if !self.enabled {
            return Err(MemoryError::Invalid("memory is off"));
        }
        if episode.at_ns > self.clock_ns {
            self.advance_to(episode.at_ns);
        }
        let mut episode = episode.clone();
        if episode.epoch == 0 {
            episode.epoch = self.current_epoch();
        }
        let key = self.episodes.record(&episode, episode.at_ns)?;
        self.manifest.stage = episode.stage;
        self.manifest.trial = episode.trial;
        self.manifest.step = episode.step;
        if self.stage_cap > 0 {
            self.enforce_cap(episode.stage, self.stage_cap, episode.at_ns)?;
        }
        Ok(key)
    }

    /// The open-session counter every record written now carries (§3.4).
    pub const fn current_epoch(&self) -> u64 {
        self.manifest.epoch
    }

    /// The next trial number, and a bump. Trial numbering is monotonic across
    /// restarts, so two runs never share a trial number (design §3.4).
    pub fn next_trial(&mut self) -> u64 {
        let trial = self.next_trial;
        self.next_trial = self.next_trial.saturating_add(1);
        self.manifest.next_trial = self.next_trial;
        trial
    }

    /// The trial number the next call to [`Self::next_trial`] would return.
    pub const fn peek_trial(&self) -> u64 {
        self.next_trial
    }

    /// Pins the next trial number (never backwards).
    ///
    /// This is the one seam the **legacy** `SoulModel::practice_with` uses to keep
    /// its documented per-run trial numbering (`0..episodes` inside a run) while
    /// the unified agent consumes the durable cursor through
    /// [`Self::next_trial`], so numbering still never repeats across restarts on
    /// the unified path (design §3.4).
    pub fn align_trial(&mut self, next: u64) {
        self.next_trial = self.next_trial.max(next);
        self.manifest.next_trial = self.next_trial;
    }

    /// The provenance journal (read-only).
    pub const fn journal(&self) -> &Journal {
        &self.journal
    }

    /// The provenance journal (mutable): append audit entries.
    pub const fn journal_mut(&mut self) -> &mut Journal {
        &mut self.journal
    }

    /// Whether `key` was forgotten (a tombstone exists for it).
    pub fn is_tombstoned(&self, key: &[u8]) -> bool {
        self.tombstones.contains(key)
    }

    /// Every tombstoned key, in key order — the audit of what memory no longer
    /// reads.
    pub fn tombstones(&self) -> impl Iterator<Item = &[u8]> {
        self.tombstones.iter().map(Vec::as_slice)
    }

    /// Keeps only the tombstoned episodes of a slice.
    fn drop_tombstoned(&self, episodes: Vec<Episode>) -> Vec<Episode> {
        if self.tombstones.is_empty() {
            return episodes;
        }
        episodes
            .into_iter()
            .filter(|episode| !self.tombstones.contains(&episode.key()))
            .collect()
    }

    /// Exact lookup by episode key. A tombstoned key always misses.
    pub fn recall(&self, key: &[u8]) -> MemoryResult<Option<Episode>> {
        if !self.enabled || self.tombstones.contains(key) {
            return Ok(None);
        }
        Ok(self.episodes.recall(key).cloned())
    }

    /// Store a teacher judgement on the exact live episode. The record file is
    /// atomically rewritten on commit so the judgement survives restart.
    pub fn update_teacher_signal(&mut self, key: &[u8], comfort: i16) -> MemoryResult<()> {
        if !self.enabled || self.tombstones.contains(key) {
            return Err(MemoryError::Key("unknown episode key".to_owned()));
        }
        self.episodes.update_teacher_signal(key, comfort)
    }

    /// The `limit` oldest episodes of one context, in key (time) order.
    pub fn recall_context(
        &self,
        stage: u8,
        context: &[u8],
        limit: usize,
    ) -> MemoryResult<Vec<Episode>> {
        if !self.enabled {
            return Ok(Vec::new());
        }
        // Read one extra slot per tombstone so a filtered result still fills the
        // caller's limit.
        let wanted = limit.saturating_add(self.tombstones.len());
        let episodes = self
            .episodes
            .recall_context(stage, context, wanted)
            .into_iter()
            .cloned()
            .collect();
        let mut filtered = self.drop_tombstoned(episodes);
        filtered.truncate(limit);
        Ok(filtered)
    }

    /// The `limit` newest episodes of one stage, newest first.
    pub fn recall_recent(&self, stage: u8, limit: usize) -> MemoryResult<Vec<Episode>> {
        if !self.enabled {
            return Ok(Vec::new());
        }
        let wanted = limit.saturating_add(self.tombstones.len());
        let episodes = self
            .episodes
            .recall_recent(stage, wanted)
            .into_iter()
            .cloned()
            .collect();
        let mut filtered = self.drop_tombstoned(episodes);
        filtered.truncate(limit);
        Ok(filtered)
    }

    /// The most recent episode of one context.
    pub fn recall_latest(&self, stage: u8, context: &[u8]) -> MemoryResult<Option<Episode>> {
        if !self.enabled {
            return Ok(None);
        }
        let mut contexted = self.recall_context(stage, context, usize::MAX)?;
        // Newest first, then the first live one.
        contexted.sort_by(|a, b| b.at_ns.cmp(&a.at_ns).then_with(|| b.key().cmp(&a.key())));
        Ok(contexted.into_iter().next())
    }

    /// Marks one episode as reviewed at `at_ns`, strengthening retention.
    ///
    /// The journal entry is appended **before** the in-memory index moves, so a
    /// crash cannot lose the audit of a review that happened. Returns
    /// [`MemoryError::Key`] for a tombstoned or unknown key.
    pub fn review(&mut self, key: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.review_as(key, at_ns, Actor::System)
    }

    /// [`Self::review`] attributed to an actor.
    pub fn review_as(&mut self, key: &[u8], at_ns: u64, actor: Actor) -> MemoryResult<()> {
        if !self.enabled {
            return Err(MemoryError::Invalid("memory is off"));
        }
        if self.tombstones.contains(key) {
            return Err(MemoryError::Key(
                "episode was forgotten; review refused".to_owned(),
            ));
        }
        if self.episodes.recall(key).is_none() {
            return Err(MemoryError::Key("unknown episode key".to_owned()));
        }
        self.journal.append(JournalEntry::Review {
            key: key.to_vec(),
            at_ns,
            actor,
        })?;
        self.episodes.review(key, at_ns)
    }

    /// Power-law retention of one episode at the current clock, in `(0, 1]`.
    ///
    /// A forgotten episode has no retention to report.
    pub fn retention(&self, key: &[u8]) -> MemoryResult<f64> {
        if self.tombstones.contains(key) {
            return Err(MemoryError::Key(
                "episode was forgotten; no retention".to_owned(),
            ));
        }
        self.episodes.retention(key, self.clock_ns)
    }

    /// Power-law retention of one episode at an explicit instant.
    pub fn retention_at(&self, key: &[u8], at_ns: u64) -> MemoryResult<f64> {
        if self.tombstones.contains(key) {
            return Err(MemoryError::Key(
                "episode was forgotten; no retention".to_owned(),
            ));
        }
        self.episodes.retention(key, at_ns)
    }

    /// Removes one episode and journals a tombstone (`reason = User`).
    ///
    /// Returns whether the episode existed. The tombstone is written even when
    /// the record was already gone, so the deletion stays auditable.
    pub fn forget(&mut self, key: &[u8]) -> MemoryResult<bool> {
        self.forget_as(key, TombstoneReason::User, Actor::System)
    }

    /// [`Self::forget`] with an explicit reason and actor (the metacognition
    /// `forget` tool and the cap both route here).
    pub fn forget_as(
        &mut self,
        key: &[u8],
        reason: TombstoneReason,
        actor: Actor,
    ) -> MemoryResult<bool> {
        if !self.enabled {
            return Ok(false);
        }
        // Journal first: the tombstone is the authority if the store commit below
        // never happens (it is re-applied on open).
        self.journal.append(JournalEntry::Tombstone {
            key: key.to_vec(),
            at_ns: self.clock_ns,
            actor,
            reason,
        })?;
        self.tombstones.insert(key.to_vec());
        let existed = self.episodes.forget(key, self.clock_ns)?;
        if !existed {
            // The record was already absent; rebuild nothing, but keep the audit.
            return Ok(false);
        }
        Ok(true)
    }

    /// Replays the newest `limit` episodes of one stage through `apply`, newest first.
    ///
    /// This is the P1 (M-12) hook: the caller decides what "through the learner"
    /// means; memory only serves the bounded, ordered slice and reviews what it
    /// replayed.
    pub fn replay_into<F>(&mut self, stage: u8, limit: usize, mut apply: F) -> MemoryResult<usize>
    where
        F: FnMut(&Episode),
    {
        let episodes = self.recall_recent(stage, limit)?;
        let at = self.clock_ns;
        for episode in &episodes {
            apply(episode);
            let key = episode.key();
            // Replay reviews what it replays, and the review is journaled so the
            // credit survives a restart (design §3.3).
            self.journal.append(JournalEntry::Review {
                key: key.clone(),
                at_ns: at,
                actor: Actor::Replay,
            })?;
            let _ = self.episodes.review(&key, at);
        }
        Ok(episodes.len())
    }

    /// Forgets the oldest episodes of `stage` until at most `cap` remain (P1, M-13).
    ///
    /// Returns the number forgotten. `cap == 0` disables the bound.
    pub fn enforce_cap(&mut self, stage: u8, cap: usize, at_ns: u64) -> MemoryResult<usize> {
        if cap == 0 {
            return Ok(0);
        }
        let total = self.episodes.recall_recent(stage, usize::MAX).len();
        let overflow = total.saturating_sub(cap);
        if overflow == 0 {
            return Ok(0);
        }
        let oldest: Vec<Vec<u8>> = self
            .episodes
            .recall_recent(stage, usize::MAX)
            .into_iter()
            .rev()
            .take(overflow)
            .map(Episode::key)
            .collect();
        let mut forgotten = 0;
        for key in oldest {
            // One tombstone per evicted episode, reason `Cap` (design §3.3).
            self.journal.append(JournalEntry::Tombstone {
                key: key.clone(),
                at_ns,
                actor: Actor::Metacognition,
                reason: TombstoneReason::Cap,
            })?;
            self.tombstones.insert(key.clone());
            if self.episodes.forget(&key, at_ns)? {
                forgotten += 1;
            }
        }
        Ok(forgotten)
    }

    /// Every live episode, in key (time) order, tombstones excluded.
    ///
    /// This is the whole log as one slice: the deterministic fold that derives
    /// semantic/procedural views (design §3.5) needs exactly this, and so do
    /// audit queries. It is a full scan by construction and is documented as
    /// such — the lesson's hot path uses the keyed queries instead.
    pub fn all_episodes(&self) -> Vec<Episode> {
        self.drop_tombstoned(self.episodes.iter().cloned().collect())
    }

    /// Rebuilds the derived semantic/procedural fold from the live log.
    ///
    /// Idempotent and order-independent, so a restart reproduces the session's
    /// views bit-for-bit (design §3.5).
    pub fn build_semantics(&self) -> MemoryResult<LessonSemantics> {
        LessonSemantics::rebuild(self.episodes.iter(), &self.tombstones)
    }

    /// The highest trial number recorded in one stage, tombstones excluded.
    pub fn max_trial_in(&self, stage: u8) -> Option<u32> {
        self.episodes
            .recall_recent(stage, usize::MAX)
            .into_iter()
            .filter(|episode| !self.tombstones.contains(&episode.key()))
            .map(|episode| episode.trial)
            .max()
    }

    /// Applies this stage's episode bound now, if one is configured.
    ///
    /// `record` already enforces the bound after every write; this entry point
    /// exists for callers (the unified agent, a teacher tool) that want to cap
    /// explicitly at a trial boundary.
    pub fn enforce_stage_cap(&mut self, stage: u8, at_ns: u64) -> MemoryResult<usize> {
        self.enforce_cap(stage, self.stage_cap, at_ns)
    }

    /// The journal's live entries, oldest first (used to restore one-way
    /// supervisor state from auditable markers).
    pub fn journal_entries(&self) -> &[JournalEntry] {
        self.journal.entries()
    }

    /// Whether the journal recovered a torn tail on the last open.
    pub fn journal_recovered(&self) -> bool {
        self.journal.truncated_bytes() != 0 || self.journal.header_rebuilt()
    }

    /// Applies an agent-level growth policy to an already-open notebook.
    ///
    /// `open_persistent_with` takes the cap through `MemoryOpenOptions`; a
    /// volatile notebook (and any notebook whose cap the agent owns) needs the
    /// same bound applied after the fact. `0` keeps it unbounded.
    #[must_use]
    pub fn with_stage_cap(mut self, cap: usize) -> Self {
        self.stage_cap = cap;
        self
    }

    /// The number of live episodes in one stage.
    pub fn stage_len(&self, stage: u8) -> usize {
        self.episodes.recall_recent(stage, usize::MAX).len()
    }

    /// Makes pending changes durable.
    ///
    /// Appends episodes, flushes the optional trace store, and atomically
    /// rewrites `MANIFEST.json` with the clock cursor and the store index.
    pub fn commit(&mut self) -> MemoryResult<()> {
        let Some(root) = self.root.clone() else {
            return Ok(());
        };
        let generation = self.episodes.commit(self.clock_ns)?;
        self.sensory.flush(self.clock_ns)?;
        self.sync_manifest_stores();
        self.manifest.clock_ns = self.clock_ns;
        self.manifest.updated_ns = self.clock_ns;
        if self.manifest.created_ns == 0 {
            self.manifest.created_ns = self.clock_ns;
        }
        self.manifest.generation = generation;
        self.manifest.next_trial = self.next_trial;
        self.manifest.legacy = false;
        // Journal entries are already durable (each append syncs), so a commit
        // only has to record the epoch and the trial cursor.
        self.manifest
            .write(&root.join(MEMORY_DIR).join(MANIFEST_FILE))?;
        Ok(())
    }

    /// Compacts the live log into `memory/checkpoints/episodes.stage{N}.{seq}.lep`
    /// and bumps the manifest generation (memory spec §9.5).
    ///
    /// Returns `true` when a checkpoint was written (persistent stores only).
    pub fn checkpoint(&mut self) -> MemoryResult<bool> {
        let Some(root) = self.root.clone() else {
            return Ok(false);
        };
        let memory_dir = root.join(MEMORY_DIR);
        let checkpoints = memory_dir.join(CHECKPOINTS_DIR);
        std::fs::create_dir_all(&checkpoints)
            .map_err(|source| MemoryError::io("creating checkpoint directory", source))?;
        self.commit()?;
        self.checkpoints = self.checkpoints.saturating_add(1);
        let stage = self.manifest.stage;
        let path = checkpoints.join(format!("episodes.stage{stage}.{:04}.lep", self.checkpoints));
        self.episodes.compact_to(&path, self.clock_ns)?;
        self.manifest.generation = self.manifest.generation.saturating_add(1);
        self.manifest.updated_ns = self.clock_ns;
        self.manifest.write(&memory_dir.join(MANIFEST_FILE))?;
        Ok(true)
    }

    /// Aggregate statistics for reporting.
    pub fn stats(&self) -> MemoryStats {
        let stats = self.episodes.stats();
        MemoryStats {
            episodes: self.episodes.len(),
            episode_bytes: stats.payload_bytes,
            retrievable_traces: self.sensory.retrievable_count(),
            stored_traces: self.sensory.stored_traces(),
            clock_ns: self.clock_ns,
            persistent: self.root.is_some(),
            trace_store_persistent: self.sensory.traces_are_persistent(),
            checkpoints: self.checkpoints,
            dirty: self.episodes.is_dirty(),
            journal_entries: self.journal.len(),
            tombstones: self.tombstones.len(),
            epoch: self.manifest.epoch,
            next_trial: self.next_trial,
        }
    }

    /// The manifest as currently recorded (after the last commit/open).
    pub const fn manifest(&self) -> &MemoryManifest {
        &self.manifest
    }

    /// Borrow the episode store (read-only) for inspection and tests.
    pub const fn episodes(&self) -> &EpisodeStore {
        &self.episodes
    }

    /// Borrow the sensory buffer (read-only).
    pub const fn sensory(&self) -> &SensoryBuffer {
        &self.sensory
    }

    /// Resolve a trace id through the volatile ring and the optional mirror.
    pub fn trace_payload(&self, modality: memory_systems::Sense, trace_id: u64) -> Option<Vec<u8>> {
        self.sensory.payload(modality, trace_id)
    }

    /// Resolve a trace id in any modality (outcome or teacher channel).
    pub fn trace_payload_any(&self, trace_id: u64) -> Option<Vec<u8>> {
        [
            memory_systems::Sense::Iconic,
            memory_systems::Sense::Echoic,
            memory_systems::Sense::Haptic,
        ]
        .into_iter()
        .find_map(|modality| self.sensory.payload(modality, trace_id))
    }

    /// Exports the lesson stores as independent files under `export_root/memory/`.
    ///
    /// Commits first, then copies the manifest, the episode log and — only when
    /// the optional store is enabled — the raw-trace log. Each store keeps its
    /// own format; this is a copy, never a move, and the source stays open.
    pub fn export_to(&mut self, export_root: &Path) -> MemoryResult<ExportReport> {
        self.commit()?;
        let mut report = ExportReport::default();
        let memory_dir = export_root.join(MEMORY_DIR);
        std::fs::create_dir_all(&memory_dir)
            .map_err(|source| MemoryError::io("creating export memory directory", source))?;
        match self.memory_dir() {
            // Persisted notebook: each store already has its own file, so the
            // export is a copy of exactly those bytes.
            Some(source_dir) => {
                for name in [EPISODES_FILE, JOURNAL_FILE, MANIFEST_FILE, TRACES_FILE] {
                    let from = source_dir.join(name);
                    if !from.is_file() {
                        continue;
                    }
                    let to = memory_dir.join(name);
                    let bytes = std::fs::read(&from)
                        .map_err(|source| MemoryError::io("reading store for export", source))?;
                    write_atomic(&to, &bytes)?;
                    report.push(&to);
                }
            }
            // Volatile notebook: there is nothing to copy, but a checkpoint that
            // silently dropped the episodes would not be the whole mind (§6.1).
            // The stores are asked for their own full images instead, so the same
            // readers open the export.
            None => {
                let episodes = memory_dir.join(EPISODES_FILE);
                self.episodes.write_image(&episodes)?;
                report.push(&episodes);
                let journal = memory_dir.join(JOURNAL_FILE);
                self.journal.write_image(&journal)?;
                report.push(&journal);
                let manifest = memory_dir.join(MANIFEST_FILE);
                write_atomic(&manifest, self.manifest.to_json().as_bytes())?;
                report.push(&manifest);
                // A volatile notebook has no trace mirror to copy, and the
                // manifest therefore lists none: the absent store is explicit.
            }
        }
        Ok(report)
    }

    /// Checks that every required store present on disk matches the manifest.
    pub fn verify_manifest(&self) -> MemoryResult<()> {
        self.verify_manifest_inner(false, false)
    }

    fn verify_manifest_inner(&self, skip_episodes: bool, skip_traces: bool) -> MemoryResult<()> {
        let Some(root) = self.root.as_ref() else {
            return Ok(());
        };
        let memory_dir = root.join(MEMORY_DIR);
        for entry in &self.manifest.stores {
            let path = memory_dir.join(&entry.path);
            let exists = path
                .try_exists()
                .map_err(|source| MemoryError::io("probing store for manifest check", source))?;
            if entry.required && !exists {
                return Err(MemoryError::Manifest(format!(
                    "required store {} ({}) is missing",
                    entry.name,
                    path.display()
                )));
            }
            if !exists {
                continue;
            }
            if entry.name == "episodes" {
                if skip_episodes {
                    continue;
                }
                let stats = self.episodes.stats();
                if entry.records != stats.records as u64
                    || entry.bytes != stats.file_bytes
                    || entry.checksum != self.episodes.checksum_hex()
                {
                    return Err(MemoryError::Manifest(format!(
                        "episodes.lep has {} records / {} bytes / {}, manifest records {} / {} / {}",
                        stats.records,
                        stats.file_bytes,
                        self.episodes.checksum_hex(),
                        entry.records,
                        entry.bytes,
                        entry.checksum
                    )));
                }
            }
            if entry.name == "traces" {
                if skip_traces {
                    continue;
                }
                if let Some(traces) = self.sensory.trace_store() {
                    // A manifest that was synced while the trace store was not
                    // loaded records the "absent" sentinel; the on-disk trace
                    // store may still be valid. Skip the comparison in that case
                    // and let sync restore the real stats.
                    let manifest_absent_sentinel = !entry.present
                        && entry.records == 0
                        && entry.bytes == 0
                        && entry.checksum == "0000000000000000";
                    if manifest_absent_sentinel {
                        continue;
                    }
                    if entry.records != traces.len() as u64
                        || entry.bytes != traces.bytes_on_disk()
                        || entry.checksum != traces.checksum_hex()
                    {
                        return Err(MemoryError::Manifest(
                            "traces.ltr does not match the manifest".to_owned(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn sync_manifest_stores(&mut self) {
        self.manifest.step_ns = self.step_ns;
        // A volatile notebook starts with no store index at all; describe the
        // required stores before syncing them, so a checkpoint export of a
        // memory-only session still records what it wrote.
        if self.manifest.store("episodes").is_none() {
            self.manifest.stores.insert(
                0,
                StoreEntry::required("episodes", EPISODES_FILE, "LEP2", EPISODES_VERSION),
            );
        }
        if self.manifest.store("journal").is_none() {
            self.manifest.stores.insert(
                1,
                StoreEntry::required("journal", JOURNAL_FILE, "JRN1", JOURNAL_VERSION),
            );
        }
        let episodes = &self.episodes;
        let stats = episodes.stats();
        let entry = self
            .manifest
            .store_mut("episodes")
            .expect("episodes entry exists");
        entry.records = stats.records as u64;
        entry.bytes = stats.file_bytes;
        entry.checksum = episodes.checksum_hex();
        entry.present = self.root.is_some() || stats.file_bytes > 0;
        if let Some(traces) = self.sensory.trace_store() {
            if self.manifest.store("traces").is_none() {
                self.manifest.stores.push(StoreEntry::optional(
                    "traces",
                    TRACES_FILE,
                    "LTR1",
                    TRACES_VERSION,
                ));
            }
            let entry = self
                .manifest
                .store_mut("traces")
                .expect("traces entry exists");
            entry.records = traces.len() as u64;
            entry.bytes = traces.bytes_on_disk();
            entry.checksum = traces.checksum_hex();
            entry.present = traces.is_persistent();
        } else if let Some(entry) = self.manifest.store_mut("traces") {
            // The optional store is explicitly absent, not silently missing.
            entry.present = false;
            entry.records = 0;
            entry.bytes = 0;
            entry.checksum = "0000000000000000".to_owned();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_systems::Sense;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "soul-lesson-memory-{}-{}-{}",
            name,
            std::process::id(),
            fnv1a64(name.as_bytes()) % 100_000
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn episode(
        memory: &mut LessonMemory,
        stage: u8,
        trial: u32,
        step: u32,
        context: &[u8],
    ) -> Episode {
        let at = memory.tick();
        let mut episode = Episode::new(stage, trial, step, at, context.to_vec());
        episode.action = (step % 2) as u16;
        episode.world_outcome = if step.is_multiple_of(2) {
            b"good".to_vec()
        } else {
            b"bad".to_vec()
        };
        episode.success = step.is_multiple_of(2);
        episode
    }

    #[test]
    fn clock_advances_once_per_tick() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        assert_eq!(memory.now_ns(), 0);
        let first = memory.tick();
        let second = memory.tick();
        assert_eq!(first, DEFAULT_STEP_NS);
        assert_eq!(second, 2 * DEFAULT_STEP_NS);
        memory.set_step_ns(5).unwrap();
        assert_eq!(memory.tick(), 2 * DEFAULT_STEP_NS + 5);
        assert!(memory.set_step_ns(0).is_err());
    }

    #[test]
    fn memory_off_is_empty() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        memory.set_enabled(false);
        assert_eq!(memory.tick(), 0);
        let mut episode = Episode::new(0, 0, 0, 0, b"a");
        episode.trace_ids.clear();
        assert!(memory.record(&episode).is_err());
        assert!(memory.sense(Sense::Haptic, b"x", 1, 0).is_err());
        assert!(memory.recall(&episode.key()).unwrap().is_none());
        assert!(memory.recall_context(0, b"a", 8).unwrap().is_empty());
        assert!(memory.recall_recent(0, 8).unwrap().is_empty());
        assert_eq!(memory.stats().episodes, 0);
        assert_eq!(memory.now_ns(), 0);
        memory.set_enabled(true);
        let at = memory.tick();
        assert_eq!(at, DEFAULT_STEP_NS);
    }

    #[test]
    fn sense_links_trace_ids_into_episodes() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        let at = memory.tick();
        let trace = memory.sense(Sense::Haptic, b"good", 1, at).unwrap();
        let mut episode = Episode::new(0, 0, 0, at, b"cue");
        episode.trace_ids.push(trace.id);
        episode.world_outcome = b"good".to_vec();
        memory.record(&episode).unwrap();
        assert!(memory.sensory().retrievable(Sense::Haptic, trace.id));
        assert_eq!(
            memory.trace_payload(Sense::Haptic, trace.id).as_deref(),
            Some(b"good".as_slice())
        );
    }

    #[test]
    fn recall_paths_are_isolated_and_ordered() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        for step in 0..4 {
            let episode = episode(&mut memory, 0, 0, step, b"red");
            memory.record(&episode).unwrap();
        }
        for step in 0..2 {
            let episode = episode(&mut memory, 0, 1, step, b"blue");
            memory.record(&episode).unwrap();
        }
        let red = memory.recall_context(0, b"red", 8).unwrap();
        assert_eq!(red.len(), 4);
        assert!(red.iter().all(|e| e.context == b"red"));
        let recent = memory.recall_recent(0, 2).unwrap();
        assert_eq!(recent.len(), 2);
        assert!(recent[0].at_ns > recent[1].at_ns);
        assert!(memory.recall_recent(1, 2).unwrap().is_empty());
        assert_eq!(memory.stage_len(0), 6);
    }

    #[test]
    fn forget_and_retention() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        let episode = episode(&mut memory, 0, 0, 0, b"red");
        let key = memory.record(&episode).unwrap();
        assert!(memory.retention(&key).unwrap() <= 1.0);
        memory.advance_to(86_400_000_000_000);
        assert!(memory.retention(&key).unwrap() < 1.0);
        assert!(memory.forget(&key).unwrap());
        assert!(memory.recall(&key).unwrap().is_none());
    }

    #[test]
    fn episodes_cap_is_bounded() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        memory.stage_cap = 3;
        for step in 0..6 {
            let episode = episode(&mut memory, 0, 0, step, b"red");
            memory.record(&episode).unwrap();
        }
        assert_eq!(memory.stage_len(0), 3);
        let recent = memory.recall_recent(0, 8).unwrap();
        assert_eq!(recent[0].at_ns, 6 * DEFAULT_STEP_NS);
        assert_eq!(recent[2].at_ns, 4 * DEFAULT_STEP_NS);
    }

    #[test]
    fn checkpoint_writes_a_compacted_copy() {
        let dir = scratch("checkpoint");
        let mut memory = LessonMemory::open_persistent(&dir).unwrap();
        for step in 0..3 {
            let episode = episode(&mut memory, 0, 0, step, b"red");
            memory.record(&episode).unwrap();
        }
        memory.commit().unwrap();
        assert!(memory.checkpoint().unwrap());
        let checkpoint = dir
            .join(MEMORY_DIR)
            .join(CHECKPOINTS_DIR)
            .join("episodes.stage0.0001.lep");
        assert!(checkpoint.is_file());
        let (store, report) = EpisodeStore::open(&checkpoint).unwrap();
        assert_eq!(report.records, 3);
        assert_eq!(store.len(), 3);
        assert_eq!(memory.stats().checkpoints, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn volatile_checkpoint_is_a_no_op() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        assert!(!memory.checkpoint().unwrap());
    }

    #[test]
    fn reopen_resumes_the_clock() {
        let dir = scratch("clock-reopen");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..3 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
            assert_eq!(memory.now_ns(), 3 * DEFAULT_STEP_NS);
        }
        let mut reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.now_ns(), 3 * DEFAULT_STEP_NS);
        assert_eq!(reopened.stats().episodes, 3);
        let at = reopened.tick();
        assert!(at > 3 * DEFAULT_STEP_NS);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_smem_ltm_dependency() {
        let dir = scratch("no-facade-files");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            let episode = episode(&mut memory, 0, 0, 0, b"red");
            memory.record(&episode).unwrap();
            memory.commit().unwrap();
        }
        assert!(!dir.join("memory.smem").exists());
        assert!(!dir.join("memory.ltm").exists());
        assert!(!dir.join("memory.stmem").exists());
        assert!(!dir.join("memory.wmem").exists());
        assert!(dir.join(MEMORY_DIR).join(EPISODES_FILE).is_file());
        assert!(dir.join(MEMORY_DIR).join(MANIFEST_FILE).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_matches_store_after_reopen() {
        let dir = scratch("manifest");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..4 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
        }
        let memory = LessonMemory::open_persistent(&dir).unwrap();
        memory.verify_manifest().unwrap();
        let entry = memory.manifest().store("episodes").unwrap();
        assert_eq!(entry.records, 4);
        assert!(entry.present);
        assert_eq!(entry.bytes, memory.episodes().stats().file_bytes);
        assert_eq!(entry.checksum, memory.episodes().checksum_hex());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn optional_trace_store_restores_or_is_absent() {
        let dir = scratch("traces");
        {
            let options = MemoryOpenOptions::default().with_trace_store();
            let mut memory = LessonMemory::open_persistent_with(&dir, options).unwrap();
            let at = memory.tick();
            let trace = memory.sense(Sense::Haptic, b"good", 1, at).unwrap();
            let mut episode = Episode::new(0, 0, 0, at, b"red");
            episode.trace_ids.push(trace.id);
            memory.record(&episode).unwrap();
            memory.commit().unwrap();
            assert!(memory.stats().trace_store_persistent);
        }
        let reopened = LessonMemory::open_persistent(&dir).unwrap();
        // The trace store is off in this configuration; whatever the manifest
        // retains of it is explicitly marked absent, never half-present.
        if let Some(entry) = reopened.manifest().store("traces") {
            assert!(!entry.present);
            assert_eq!(entry.records, 0);
        }
        assert!(reopened.sensory().trace_store().is_none());
        // The file written by the earlier run is still there; a fresh root has none.
        let fresh_dir = scratch("traces-absent");
        let fresh = LessonMemory::open_persistent(&fresh_dir).unwrap();
        let fresh_entry = fresh.manifest().store("traces").unwrap();
        assert!(
            !fresh_entry.present,
            "a fresh root declares the store absent"
        );
        assert_eq!(fresh_entry.records, 0);
        assert!(!fresh_dir.join(MEMORY_DIR).join(TRACES_FILE).exists());
        let _ = std::fs::remove_dir_all(&fresh_dir);

        let with_traces = LessonMemory::open_persistent_with(
            &dir,
            MemoryOpenOptions::default().with_trace_store(),
        )
        .unwrap();
        let entry = with_traces.manifest().store("traces").unwrap();
        assert!(entry.present);
        assert!(!entry.required);
        assert_eq!(entry.records, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_serves_the_bounded_slice() {
        let mut memory = LessonMemory::open_volatile().unwrap();
        for step in 0..5 {
            let episode = episode(&mut memory, 0, 0, step, b"red");
            memory.record(&episode).unwrap();
        }
        let mut seen = Vec::new();
        let replayed = memory
            .replay_into(0, 3, |episode| seen.push(episode.step))
            .unwrap();
        assert_eq!(replayed, 3);
        assert_eq!(seen, vec![4, 3, 2]);
        let latest = memory.recall_recent(0, 1).unwrap();
        let key = latest[0].key();
        assert_eq!(memory.episodes().reviews(&key), Some(1));
    }

    #[test]
    fn export_copies_every_store() {
        let source_dir = scratch("export-src");
        let export_dir = scratch("export-dst");
        let mut memory = LessonMemory::open_persistent(&source_dir).unwrap();
        for step in 0..2 {
            let episode = episode(&mut memory, 0, 0, step, b"red");
            memory.record(&episode).unwrap();
        }
        let report = memory.export_to(&export_dir).unwrap();
        assert!(report.written.len() >= 2);
        assert!(export_dir.join(MEMORY_DIR).join(EPISODES_FILE).is_file());
        assert!(export_dir.join(MEMORY_DIR).join(MANIFEST_FILE).is_file());
        let exported = LessonMemory::open_persistent(&export_dir).unwrap();
        assert_eq!(exported.stats().episodes, 2);
        let _ = std::fs::remove_dir_all(&source_dir);
        let _ = std::fs::remove_dir_all(&export_dir);
    }

    #[test]
    fn tampered_manifest_record_count_is_rejected_and_left_untouched() {
        let dir = scratch("manifest-tamper-records");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..3 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
        }
        let manifest_path = dir.join(MEMORY_DIR).join(MANIFEST_FILE);
        let original = std::fs::read(&manifest_path).unwrap();
        let mut manifest = MemoryManifest::read(&manifest_path).unwrap().unwrap();
        let entry = manifest.store_mut("episodes").unwrap();
        entry.records += 99;
        manifest.write(&manifest_path).unwrap();
        let tampered = std::fs::read(&manifest_path).unwrap();
        assert_ne!(tampered, original);

        let err = LessonMemory::open_persistent(&dir).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("manifest") || msg.contains("episodes"),
            "unexpected error: {msg}"
        );
        let after = std::fs::read(&manifest_path).unwrap();
        assert_eq!(
            after, tampered,
            "failed open must not rewrite the tampered manifest"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_traces_manifest_entry_is_rejected_when_trace_store_enabled() {
        let dir = scratch("manifest-tamper-traces");
        {
            let options = MemoryOpenOptions::default().with_trace_store();
            let mut memory = LessonMemory::open_persistent_with(&dir, options).unwrap();
            let at = memory.tick();
            let trace = memory.sense(Sense::Haptic, b"good", 1, at).unwrap();
            let mut ep = Episode::new(0, 0, 0, at, b"red");
            ep.trace_ids.push(trace.id);
            memory.record(&ep).unwrap();
            memory.commit().unwrap();
        }
        let manifest_path = dir.join(MEMORY_DIR).join(MANIFEST_FILE);
        let mut manifest = MemoryManifest::read(&manifest_path).unwrap().unwrap();
        let entry = manifest.store_mut("traces").unwrap();
        entry.records += 7;
        manifest.write(&manifest_path).unwrap();
        let tampered = std::fs::read(&manifest_path).unwrap();

        let err = LessonMemory::open_persistent_with(
            &dir,
            MemoryOpenOptions::default().with_trace_store(),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("manifest") || msg.contains("trace"),
            "unexpected error: {msg}"
        );
        let after = std::fs::read(&manifest_path).unwrap();
        assert_eq!(after, tampered, "tampered manifest must remain untouched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_manifest_reopens_via_synthesis() {
        let dir = scratch("manifest-missing");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..2 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
        }
        let manifest_path = dir.join(MEMORY_DIR).join(MANIFEST_FILE);
        assert!(manifest_path.is_file());
        std::fs::remove_file(&manifest_path).unwrap();
        assert!(!manifest_path.exists());

        let reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.stats().episodes, 2);
        reopened.verify_manifest().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn untampered_reopen_verifies_manifest() {
        let dir = scratch("manifest-untampered");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..4 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
        }
        let reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.stats().episodes, 4);
        reopened.verify_manifest().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_episode_tail_reopens_and_manifest_resyncs() {
        let dir = scratch("torn-tail-reopen");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            for step in 0..3 {
                let episode = episode(&mut memory, 0, 0, step, b"red");
                memory.record(&episode).unwrap();
            }
            memory.commit().unwrap();
        }
        let episode_path = dir.join(MEMORY_DIR).join(EPISODES_FILE);
        let mut bytes = std::fs::read(&episode_path).unwrap();
        let original_len = bytes.len();
        // Append an incomplete final record (torn tail).
        bytes.extend_from_slice(&[0, 0, 0, 200, 1, 2, 3]);
        std::fs::write(&episode_path, &bytes).unwrap();

        let reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.stats().episodes, 3);
        reopened.verify_manifest().unwrap();
        let repaired_len = std::fs::read(&episode_path).unwrap().len();
        assert_eq!(repaired_len, original_len);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_ns_persists_across_reopen() {
        let dir = scratch("step-ns-persist");
        {
            let options = MemoryOpenOptions::default().with_step_ns(250_000_000);
            let mut memory = LessonMemory::open_persistent_with(&dir, options).unwrap();
            let at = memory.tick();
            assert_eq!(at, 250_000_000);
            let ep = Episode::new(0, 0, 0, at, b"cue");
            memory.record(&ep).unwrap();
            memory.commit().unwrap();
        }
        let mut reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.step_ns(), 250_000_000);
        let next = reopened.tick();
        assert_eq!(next, 250_000_000 + 250_000_000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_step_ns_overrides_persisted_value() {
        let dir = scratch("step-ns-explicit");
        {
            let options = MemoryOpenOptions::default().with_step_ns(250_000_000);
            let mut memory = LessonMemory::open_persistent_with(&dir, options).unwrap();
            memory.tick();
            memory.commit().unwrap();
        }
        let reopened = LessonMemory::open_persistent_with(
            &dir,
            MemoryOpenOptions::default().with_step_ns(500_000_000),
        )
        .unwrap();
        assert_eq!(reopened.step_ns(), 500_000_000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_manifest_without_step_ns_opens_with_default() {
        let dir = scratch("step-ns-legacy");
        {
            let mut memory = LessonMemory::open_persistent(&dir).unwrap();
            let at = memory.tick();
            let ep = Episode::new(0, 0, 0, at, b"cue");
            memory.record(&ep).unwrap();
            memory.commit().unwrap();
        }
        let manifest_path = dir.join(MEMORY_DIR).join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&manifest_path).unwrap();
        assert!(text.contains("\"step_ns\""));
        let legacy = text
            .lines()
            .filter(|line| !line.contains("\"step_ns\""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!legacy.contains("\"step_ns\""));
        std::fs::write(&manifest_path, legacy).unwrap();

        let reopened = LessonMemory::open_persistent(&dir).unwrap();
        assert_eq!(reopened.step_ns(), DEFAULT_STEP_NS);
        reopened.verify_manifest().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
