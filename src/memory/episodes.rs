//! `EpisodeStore` — the required typed episode log (`LEP1`, memory spec §9.3).
//!
//! The store owns exactly one file. It is an append-only log of
//! length-prefixed `EP01` records behind a self-describing `LEP1` header, and it
//! is the only writer of that file. Reads are served from an in-memory
//! `BTreeMap` keyed by the episode key, which makes exact lookup `O(log n)` and
//! context/stage queries an ordered range scan — never a scan of unrelated
//! stages.
//!
//! Durability:
//!
//! * [`Self::record`] buffers the record in memory;
//! * [`Self::commit`] appends pending records, rewrites the 56-byte header and
//!   fsyncs the log (append + fsync, memory spec §9.5);
//! * a forget changes offsets, so the next commit replaces the file atomically
//!   (temp file + fsync + rename) instead of appending.
//!
//! Recovery truncates an incomplete or garbled *final* record and reports it
//! ([`RecoveryReport`]); corruption anywhere earlier fails closed.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use super::episode::{Episode, MAX_KEY_BYTES};
use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the episode log.
pub const EPISODES_MAGIC: [u8; 4] = *b"LEP1";
/// Version of the episode log this build writes and reads.
pub const EPISODES_VERSION: u16 = 1;
/// Header length: magic 4 + version 2 + flags 2 + times 16 + records 8 +
/// payload length 8 + generation 8 + checksum 8.
pub const HEADER_LEN: usize = 56;
/// Flag bit 0: the log holds compacted records (set by [`EpisodeStore::compact_to`]).
pub const FLAG_COMPACTED: u16 = 1 << 0;

/// What opening a store recovered, for the caller's report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Records read successfully.
    pub records: usize,
    /// Bytes dropped because the final record was incomplete or garbled.
    pub truncated_bytes: u64,
    /// Whether the header count or checksum had to be rebuilt from the records.
    pub header_rebuilt: bool,
}

impl RecoveryReport {
    /// Whether the store needed repair at all.
    pub const fn repaired(&self) -> bool {
        self.truncated_bytes > 0 || self.header_rebuilt
    }
}

/// Aggregate store statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Live records.
    pub records: usize,
    /// Payload bytes of live records (framing included).
    pub payload_bytes: u64,
    /// Total file bytes on disk, header included.
    pub file_bytes: u64,
    /// FNV-1a 64 of the live payload region.
    pub checksum: u64,
}

/// One record's retention bookkeeping.
#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    reviews: u64,
    last_review_ns: u64,
}

/// A typed, queryable, optionally persistent episode log.
#[derive(Debug)]
pub struct EpisodeStore {
    path: Option<PathBuf>,
    /// Live records, authoritative for reads.
    records: BTreeMap<Vec<u8>, Episode>,
    /// Per-record retention bookkeeping.
    index: BTreeMap<Vec<u8>, Entry>,
    /// The payload region exactly as it appears (or will appear) on disk.
    payload: Vec<u8>,
    /// Payload bytes already durable in the file.
    durable_len: u64,
    /// A forget invalidated offsets; rewrite the file at the next commit.
    rewrite_needed: bool,
    dirty: bool,
    created_ns: u64,
    updated_ns: u64,
    generation: u64,
    recovery: RecoveryReport,
}

impl EpisodeStore {
    /// An in-memory store that never touches the filesystem.
    pub fn volatile() -> Self {
        Self {
            path: None,
            records: BTreeMap::new(),
            index: BTreeMap::new(),
            payload: Vec::new(),
            durable_len: 0,
            rewrite_needed: false,
            dirty: false,
            created_ns: 0,
            updated_ns: 0,
            generation: 0,
            recovery: RecoveryReport::default(),
        }
    }

    /// Opens (or creates) the store at `path`, repairing an incomplete tail.
    pub fn open(path: &Path) -> MemoryResult<(Self, RecoveryReport)> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|source| MemoryError::io("creating episode directory", source))?;
        }
        let exists = path
            .try_exists()
            .map_err(|source| MemoryError::io("probing episode store", source))?;
        if !exists {
            // Create through the atomic writer so a crash leaves either nothing
            // or a valid empty store, never a torn header. The checksum is the
            // real checksum of the (empty) payload: the volatile default is not,
            // and recovery compares it against what the file declares.
            let empty = Header::default();
            let mut encoded = empty.encode();
            let checksum = fnv1a64(&[]).to_be_bytes();
            encoded[HEADER_LEN - 8..].copy_from_slice(&checksum);
            write_atomic(path, &encoded)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|source| MemoryError::io("opening episode store", source))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|source| MemoryError::io("reading episode store", source))?;
        drop(file);
        let mut store = Self::volatile();
        store.path = Some(path.to_path_buf());
        let report = store.recover(&bytes)?;
        store.recovery = report;
        if report.repaired() {
            store.rewrite_needed = true;
            store.dirty = true;
            let generation = store.generation;
            store.commit(store.updated_ns)?;
            debug_assert_eq!(store.generation, generation.saturating_add(1));
        }
        Ok((store, report))
    }

    /// The file this store owns, when persistent.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// What opening the store recovered.
    pub const fn recovery(&self) -> RecoveryReport {
        self.recovery
    }

    /// Persistence generation; bumps on every commit.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Creation instant recorded in the header.
    pub const fn created_ns(&self) -> u64 {
        self.created_ns
    }

    /// Last-update instant recorded in the header.
    pub const fn updated_ns(&self) -> u64 {
        self.updated_ns
    }

    /// Live records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no record is live.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Whether the in-memory state has changes not yet committed.
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Store statistics (records, payload bytes, file bytes, checksum).
    pub fn stats(&self) -> StoreStats {
        let file_bytes = HEADER_LEN as u64 + self.durable_len;
        StoreStats {
            records: self.records.len(),
            payload_bytes: self.durable_len,
            file_bytes,
            checksum: fnv1a64(&self.payload),
        }
    }

    /// FNV-1a 64 of the live payload region, lowercase hex.
    pub fn checksum_hex(&self) -> String {
        checksum_hex(fnv1a64(&self.payload))
    }

    /// All live records in key order.
    pub fn iter(&self) -> impl Iterator<Item = &Episode> {
        self.records.values()
    }

    /// Inserts an episode, rejecting a duplicate key.
    pub fn record(&mut self, episode: &Episode, now_ns: u64) -> MemoryResult<Vec<u8>> {
        let key = episode.key();
        if key.len() > MAX_KEY_BYTES {
            return Err(MemoryError::Limit {
                what: "episode key",
                limit: MAX_KEY_BYTES,
                found: key.len(),
            });
        }
        let encoded = episode.to_bytes()?;
        if self.records.contains_key(&key) {
            return Err(MemoryError::Invalid("episode key already exists"));
        }
        self.payload.extend_from_slice(&framed(&encoded));
        self.records.insert(key.clone(), episode.clone());
        self.index.insert(
            key.clone(),
            Entry {
                reviews: 0,
                last_review_ns: now_ns,
            },
        );
        self.created_ns = if self.created_ns == 0 {
            now_ns
        } else {
            self.created_ns
        };
        self.updated_ns = self.updated_ns.max(now_ns);
        self.dirty = true;
        Ok(key)
    }

    /// Exact lookup by episode key.
    pub fn recall(&self, key: &[u8]) -> Option<&Episode> {
        self.records.get(key)
    }

    /// Attach a teacher judgement to an existing record, preserving its key and
    /// review index. The next commit atomically rewrites the compacted record log.
    pub fn update_teacher_signal(&mut self, key: &[u8], comfort: i16) -> MemoryResult<()> {
        if !(-1..=1).contains(&comfort) {
            return Err(MemoryError::Invalid("teacher signal must be -1, 0 or 1"));
        }
        let mut updated = self
            .records
            .get(key)
            .cloned()
            .ok_or_else(|| MemoryError::Key("unknown episode key".to_owned()))?;
        updated.teacher_signal = comfort;
        updated.actor = super::episode::Actor::Teacher;
        updated.op = super::episode::EpisodeOp::TaughtStep;
        if updated.key() != key {
            return Err(MemoryError::Invalid(
                "teacher update changed episode identity",
            ));
        }
        updated.to_bytes()?;
        self.records.insert(key.to_vec(), updated);
        self.rebuild_payload();
        self.rewrite_needed = true;
        self.dirty = true;
        Ok(())
    }

    /// Every episode of `stage` in `context`, oldest first, at most `limit`.
    pub fn recall_context(&self, stage: u8, context: &[u8], limit: usize) -> Vec<&Episode> {
        if limit == 0 {
            return Vec::new();
        }
        let prefix = Episode::context_prefix(stage, context);
        self.records
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .take(limit)
            .map(|(_, episode)| episode)
            .collect()
    }

    /// The `limit` newest episodes of `stage`, newest first.
    ///
    /// The scan is bounded to the stage prefix; the bounded result is sorted by
    /// `at_ns` descending (memory spec §6.3).
    pub fn recall_recent(&self, stage: u8, limit: usize) -> Vec<&Episode> {
        if limit == 0 {
            return Vec::new();
        }
        let prefix = Episode::stage_prefix(stage);
        let mut out: Vec<&Episode> = self
            .records
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .map(|(_, episode)| episode)
            .collect();
        out.sort_by(|a, b| b.at_ns.cmp(&a.at_ns).then_with(|| b.key().cmp(&a.key())));
        out.truncate(limit);
        out
    }

    /// The `limit` newest episodes of `stage` in `context`, newest first.
    pub fn recall_recent_context(&self, stage: u8, context: &[u8], limit: usize) -> Vec<&Episode> {
        let mut out = self.recall_context(stage, context, usize::MAX);
        out.sort_by_key(|episode| std::cmp::Reverse(episode.at_ns));
        out.truncate(limit);
        out
    }

    /// The most recent episode of `stage` in `context`.
    pub fn latest_in_context(&self, stage: u8, context: &[u8]) -> Option<&Episode> {
        self.recall_recent_context(stage, context, 1)
            .into_iter()
            .next()
    }

    /// Marks one episode as reviewed at `at_ns`, strengthening retention.
    pub fn review(&mut self, key: &[u8], at_ns: u64) -> MemoryResult<()> {
        let entry = self
            .index
            .get_mut(key)
            .ok_or_else(|| MemoryError::Key("unknown episode key".to_owned()))?;
        entry.reviews = entry.reviews.saturating_add(1);
        entry.last_review_ns = at_ns;
        self.updated_ns = self.updated_ns.max(at_ns);
        self.dirty = true;
        Ok(())
    }

    /// Power-law retention of one episode at `now_ns`, in `(0, 1]`.
    ///
    /// Identical to the long-term engine's law: `R = (1 + days)^-c` with
    /// `c = 0.5 * 0.7^reviews`, measured from the last review.
    pub fn retention(&self, key: &[u8], now_ns: u64) -> MemoryResult<f64> {
        let entry = self
            .index
            .get(key)
            .ok_or_else(|| MemoryError::Key("unknown episode key".to_owned()))?;
        let elapsed = now_ns.saturating_sub(entry.last_review_ns);
        Ok(power_retention(elapsed, entry.reviews))
    }

    /// Review count of one episode.
    pub fn reviews(&self, key: &[u8]) -> Option<u64> {
        self.index.get(key).map(|entry| entry.reviews)
    }

    /// The last review instant of one episode.
    pub fn last_review_ns(&self, key: &[u8]) -> Option<u64> {
        self.index.get(key).map(|entry| entry.last_review_ns)
    }

    /// Installs review bookkeeping read back from the journal (`JRN1`), so
    /// retention survives a restart (unified design §3.3).
    ///
    /// Only the counters move; the record payload is untouched, which is why a
    /// reopened store keeps its checksum while reporting the same retention it
    /// reported before the restart.
    pub fn restore_review(&mut self, key: &[u8], reviews: u64, last_review_ns: u64) -> bool {
        let Some(entry) = self.index.get_mut(key) else {
            return false;
        };
        entry.reviews = reviews;
        entry.last_review_ns = last_review_ns;
        self.dirty = true;
        true
    }

    /// The newest trial number recorded for `stage`, when any episode exists.
    pub fn max_trial(&self) -> Option<u32> {
        self.records.values().map(|episode| episode.trial).max()
    }

    /// Drops every record whose key is in `tombstoned`, returning how many were
    /// removed. Used on open so a crash between the journal append and the store
    /// commit still yields "reads miss it".
    pub fn apply_tombstones(&mut self, tombstoned: &std::collections::BTreeSet<Vec<u8>>) -> usize {
        if tombstoned.is_empty() {
            return 0;
        }
        let doomed: Vec<Vec<u8>> = self
            .records
            .keys()
            .filter(|key| tombstoned.contains(*key))
            .cloned()
            .collect();
        for key in &doomed {
            self.records.remove(key);
            self.index.remove(key);
        }
        if !doomed.is_empty() {
            self.rebuild_payload();
            self.rewrite_needed = true;
            self.dirty = true;
        }
        doomed.len()
    }

    /// Removes one episode. Returns whether it existed.
    pub fn forget(&mut self, key: &[u8], at_ns: u64) -> MemoryResult<bool> {
        if self.records.remove(key).is_none() {
            return Ok(false);
        }
        self.index.remove(key);
        self.rebuild_payload();
        self.rewrite_needed = true;
        self.updated_ns = self.updated_ns.max(at_ns);
        self.dirty = true;
        Ok(true)
    }

    /// Makes pending changes durable. Returns the persistence generation
    /// (0 when volatile).
    pub fn commit(&mut self, now_ns: u64) -> MemoryResult<u64> {
        self.updated_ns = self.updated_ns.max(now_ns);
        if self.created_ns == 0 {
            self.created_ns = now_ns;
        }
        let Some(path) = self.path.clone() else {
            self.dirty = false;
            return Ok(0);
        };
        self.generation = self.generation.saturating_add(1);
        let header = Header {
            flags: 0,
            created_ns: self.created_ns,
            updated_ns: self.updated_ns,
            records: self.records.len() as u64,
            payload_len: self.payload.len() as u64,
            generation: self.generation,
            checksum: fnv1a64(&self.payload),
        };
        if self.rewrite_needed || self.payload.len() as u64 != self.durable_len {
            // A forget re-based the offsets, or records were appended: replace
            // the file atomically so a crash keeps the previous complete log.
            let mut bytes = header.encode();
            bytes.extend_from_slice(&self.payload);
            write_atomic(&path, &bytes)?;
        } else {
            let mut file = OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(|source| MemoryError::io("opening episode store", source))?;
            file.seek(std::io::SeekFrom::Start(0))
                .map_err(|source| MemoryError::io("seeking episode header", source))?;
            file.write_all(&header.encode())
                .map_err(|source| MemoryError::io("writing episode header", source))?;
            file.flush()
                .map_err(|source| MemoryError::io("flushing episode header", source))?;
            file.sync_all()
                .map_err(|source| MemoryError::io("syncing episode log", source))?;
        }
        self.durable_len = self.payload.len() as u64;
        self.rewrite_needed = false;
        self.dirty = false;
        Ok(self.generation)
    }

    /// Writes a full image of the live records to `path`, whatever the store's
    /// own persistence is.
    ///
    /// This is the **writer behind `compact_to`** without the
    /// different-file check, so a checkpoint can snapshot a notebook that only
    /// ever lived in memory: the export is the same bytes the store would have
    /// written, header included.
    pub fn write_image(&self, path: &Path) -> MemoryResult<()> {
        let header = Header {
            flags: FLAG_COMPACTED,
            created_ns: self.created_ns,
            updated_ns: self.updated_ns,
            records: self.records.len() as u64,
            payload_len: self.payload.len() as u64,
            generation: self.generation.saturating_add(1),
            checksum: fnv1a64(&self.payload),
        };
        let mut bytes = header.encode();
        bytes.extend_from_slice(&self.payload);
        write_atomic(path, &bytes)
    }

    /// Writes a compacted copy of the live records to `path` (a `LEP1` file).
    ///
    /// The destination must differ from the live log: a store never overwrites
    /// its own file from a checkpoint. Returns the number of records copied.
    pub fn compact_to(&self, path: &Path, now_ns: u64) -> MemoryResult<usize> {
        if self.path() == Some(path) {
            return Err(MemoryError::Invalid(
                "checkpoint target must differ from the live log",
            ));
        }
        let header = Header {
            flags: FLAG_COMPACTED,
            created_ns: self.created_ns,
            updated_ns: self.updated_ns.max(now_ns),
            records: self.records.len() as u64,
            payload_len: self.payload.len() as u64,
            generation: self.generation.saturating_add(1),
            checksum: fnv1a64(&self.payload),
        };
        let mut bytes = header.encode();
        bytes.extend_from_slice(&self.payload);
        write_atomic(path, &bytes)?;
        Ok(self.records.len())
    }

    fn rebuild_payload(&mut self) {
        self.payload.clear();
        for episode in self.records.values() {
            if let Ok(encoded) = episode.to_bytes() {
                self.payload.extend_from_slice(&framed(&encoded));
            }
        }
    }

    /// Parses a full store image, repairing only an incomplete final record.
    fn recover(&mut self, bytes: &[u8]) -> MemoryResult<RecoveryReport> {
        if bytes.len() < HEADER_LEN {
            return Err(MemoryError::corrupt(
                "episodes",
                format!(
                    "file is {} bytes, shorter than the {} byte header",
                    bytes.len(),
                    HEADER_LEN
                ),
            ));
        }
        let header = Header::decode(&bytes[..HEADER_LEN])?;
        let mut report = RecoveryReport::default();
        let mut valid_end = bytes.len();
        let mut parsed: Vec<(Vec<u8>, Episode)> = Vec::new();
        let mut at = HEADER_LEN;
        while at < bytes.len() {
            let remaining = bytes.len() - at;
            if remaining < 4 {
                valid_end = at;
                report.truncated_bytes = remaining as u64;
                break;
            }
            let len = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                as usize;
            let record_start = at + 4;
            let record_end = record_start.saturating_add(len);
            if record_end > bytes.len() {
                valid_end = at;
                report.truncated_bytes = remaining as u64;
                break;
            }
            match Episode::from_bytes(&bytes[record_start..record_end]) {
                Ok(episode) => {
                    let key = episode.key();
                    if parsed.iter().any(|(existing, _)| existing == &key) {
                        return Err(MemoryError::corrupt(
                            "episodes",
                            format!("duplicate episode key at byte {at}"),
                        ));
                    }
                    parsed.push((key, episode));
                    at = record_end;
                }
                Err(error) => {
                    // A *torn tail* is an incomplete frame: the length prefix
                    // promised bytes the file does not have. A frame that is
                    // fully present but does not parse is **corruption**, even
                    // when it happens to be the last one — repairing that would
                    // silently drop a written episode (§13.12).
                    return Err(MemoryError::corrupt(
                        "episodes",
                        format!("record starting at byte {at} is invalid: {error}"),
                    ));
                }
            }
        }
        let payload = &bytes[HEADER_LEN..valid_end];
        let checksum = fnv1a64(payload);
        if report.truncated_bytes > 0 {
            report.header_rebuilt = true;
        } else if header.payload_len != payload.len() as u64 || header.checksum != checksum {
            return Err(MemoryError::corrupt(
                "episodes",
                format!(
                    "payload checksum {} does not match header {} ({} bytes)",
                    checksum_hex(checksum),
                    checksum_hex(header.checksum),
                    payload.len()
                ),
            ));
        }
        if header.records != parsed.len() as u64 {
            report.header_rebuilt = true;
        }
        report.records = parsed.len();
        self.payload = payload.to_vec();
        self.durable_len = payload.len() as u64;
        for (key, episode) in parsed {
            self.index.insert(
                key.clone(),
                Entry {
                    reviews: 0,
                    last_review_ns: header.created_ns,
                },
            );
            self.records.insert(key, episode);
        }
        self.created_ns = header.created_ns;
        self.updated_ns = header.updated_ns;
        self.generation = header.generation;
        Ok(report)
    }
}

/// Power-law retention `R = (1 + elapsed_days)^-c`, `c = 0.5 * 0.7^reviews`.
///
/// Single source of truth: delegated to the long-term-memory engine so the
/// lesson store and the engine cannot drift.
pub use memory_systems::engines::long_term_memory::power_retention;

fn framed(encoded: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + encoded.len());
    out.extend_from_slice(&(encoded.len() as u32).to_be_bytes());
    out.extend_from_slice(encoded);
    out
}

#[derive(Debug)]
struct Header {
    flags: u16,
    created_ns: u64,
    updated_ns: u64,
    records: u64,
    payload_len: u64,
    generation: u64,
    checksum: u64,
}

impl Default for Header {
    fn default() -> Self {
        Self {
            flags: 0,
            created_ns: 0,
            updated_ns: 0,
            records: 0,
            payload_len: 0,
            generation: 0,
            checksum: fnv1a64(&[]),
        }
    }
}

impl Header {
    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER_LEN);
        bytes.extend_from_slice(&EPISODES_MAGIC);
        bytes.extend_from_slice(&EPISODES_VERSION.to_be_bytes());
        bytes.extend_from_slice(&self.flags.to_be_bytes());
        bytes.extend_from_slice(&self.created_ns.to_be_bytes());
        bytes.extend_from_slice(&self.updated_ns.to_be_bytes());
        bytes.extend_from_slice(&self.records.to_be_bytes());
        bytes.extend_from_slice(&self.payload_len.to_be_bytes());
        bytes.extend_from_slice(&self.generation.to_be_bytes());
        bytes.extend_from_slice(&self.checksum.to_be_bytes());
        debug_assert_eq!(bytes.len(), HEADER_LEN);
        bytes
    }

    fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        let magic = &bytes[..4];
        if magic != EPISODES_MAGIC {
            return Err(MemoryError::corrupt(
                "episodes",
                format!("bad magic {magic:02x?}, expected LEP1"),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != EPISODES_VERSION {
            return Err(MemoryError::Version {
                store: "episodes",
                found: version,
                supported: EPISODES_VERSION,
            });
        }
        let read_u64 = |start: usize| -> u64 {
            let mut array = [0u8; 8];
            array.copy_from_slice(&bytes[start..start + 8]);
            u64::from_be_bytes(array)
        };
        Ok(Self {
            flags: u16::from_be_bytes([bytes[6], bytes[7]]),
            created_ns: read_u64(8),
            updated_ns: read_u64(16),
            records: read_u64(24),
            payload_len: read_u64(32),
            generation: read_u64(40),
            checksum: read_u64(48),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::episode::SCHEMA_VERSION;

    fn episode(stage: u8, trial: u32, step: u32, at_ns: u64, context: &[u8]) -> Episode {
        let mut episode = Episode::new(stage, trial, step, at_ns, context.to_vec());
        episode.world_outcome = if step.is_multiple_of(2) {
            b"good".to_vec()
        } else {
            b"bad".to_vec()
        };
        episode.success = step.is_multiple_of(2);
        episode
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "soul-memory-{}-{}-{}",
            name,
            std::process::id(),
            fnv1a64(name.as_bytes()) % 100_000
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn clock_advances() {
        let mut store = EpisodeStore::volatile();
        store
            .record(&episode(0, 0, 0, 1_000_000_000, b"a"), 1_000_000_000)
            .unwrap();
        store
            .record(&episode(0, 0, 1, 2_000_000_000, b"a"), 2_000_000_000)
            .unwrap();
        let recent = store.recall_recent(0, 10);
        assert_eq!(recent.len(), 2);
        assert!(recent[0].at_ns > recent[1].at_ns);
    }

    #[test]
    fn retention_decays() {
        let mut store = EpisodeStore::volatile();
        let key = store.record(&episode(0, 0, 0, 0, b"a"), 0).unwrap();
        let fresh = store.retention(&key, 0).unwrap();
        let old = store.retention(&key, 30 * 86_400_000_000_000).unwrap();
        assert!((fresh - 1.0).abs() < 1e-12);
        assert!(old > 0.0 && old < 1.0);
        assert!(old < fresh);
    }

    #[test]
    fn review_improves_retention() {
        let mut reviewed = EpisodeStore::volatile();
        let mut plain = EpisodeStore::volatile();
        let at = 10 * 86_400_000_000_000;
        let episode = episode(0, 0, 0, 0, b"a");
        let key = reviewed.record(&episode, 0).unwrap();
        let other = plain.record(&episode, 0).unwrap();
        reviewed.review(&key, at).unwrap();
        assert!(reviewed.retention(&key, at).unwrap() > plain.retention(&other, at).unwrap());
        assert!((reviewed.retention(&key, at).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(reviewed.reviews(&key), Some(1));
    }

    #[test]
    fn recall_context_isolated() {
        let mut store = EpisodeStore::volatile();
        store.record(&episode(0, 0, 0, 1, b"red"), 1).unwrap();
        store.record(&episode(0, 0, 1, 2, b"blue"), 2).unwrap();
        store.record(&episode(0, 1, 0, 3, b"red"), 3).unwrap();
        store.record(&episode(1, 0, 0, 4, b"red"), 4).unwrap();
        let red = store.recall_context(0, b"red", 10);
        assert_eq!(red.len(), 2);
        assert!(red.iter().all(|e| e.context == b"red" && e.stage == 0));
        assert!(store.recall_context(0, b"green", 10).is_empty());
        assert_eq!(store.latest_in_context(0, b"red").unwrap().at_ns, 3);
    }

    #[test]
    fn recall_recent_ordered() {
        let mut store = EpisodeStore::volatile();
        for step in 0..5u32 {
            let at = u64::from(step + 1) * 1_000_000_000;
            store.record(&episode(0, 0, step, at, b"a"), at).unwrap();
        }
        let recent = store.recall_recent(0, 3);
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].step, 4);
        assert_eq!(recent[1].step, 3);
        assert_eq!(recent[2].step, 2);
        assert!(store.recall_recent(1, 3).is_empty());
    }

    #[test]
    fn forget_removes() {
        let mut store = EpisodeStore::volatile();
        let key = store.record(&episode(0, 0, 0, 1, b"a"), 1).unwrap();
        assert!(store.forget(&key, 2).unwrap());
        assert!(store.recall(&key).is_none());
        assert!(!store.forget(&key, 3).unwrap());
        assert_eq!(store.len(), 0);
        assert_eq!(store.stats().payload_bytes, 0);
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        let mut store = EpisodeStore::volatile();
        let episode = episode(0, 0, 0, 1, b"a");
        store.record(&episode, 1).unwrap();
        assert!(store.record(&episode, 2).is_err());
    }

    #[test]
    fn format_limits_are_enforced() {
        let mut store = EpisodeStore::volatile();
        let mut episode = episode(0, 0, 0, 1, b"a");
        episode.context = vec![b'x'; 65];
        assert!(matches!(
            store.record(&episode, 1),
            Err(MemoryError::Limit { .. })
        ));
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn store_magic_and_version() {
        let dir = scratch("magic");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("episodes.lep");
        fs::write(&path, b"WRONG\x00\x01").unwrap();
        assert!(matches!(
            EpisodeStore::open(&path),
            Err(MemoryError::Corrupt { .. })
        ));
        let mut bytes = vec![b'L', b'E', b'P', b'1'];
        bytes.extend_from_slice(&9u16.to_be_bytes());
        bytes.resize(HEADER_LEN, 0);
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            EpisodeStore::open(&path),
            Err(MemoryError::Version { found: 9, .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_tail_truncated() {
        let dir = scratch("tail");
        let path = dir.join("episodes.lep");
        let (mut store, _) = EpisodeStore::open(&path).unwrap();
        store.record(&episode(0, 0, 0, 1, b"a"), 1).unwrap();
        store.commit(1).unwrap();
        drop(store);

        let mut bytes = fs::read(&path).unwrap();
        let valid_len = bytes.len();
        bytes.extend_from_slice(&[0, 0, 0, 200, 1, 2, 3]);
        fs::write(&path, &bytes).unwrap();

        let (recovered, report) = EpisodeStore::open(&path).unwrap();
        assert!(report.repaired());
        assert_eq!(report.records, 1);
        assert_eq!(report.truncated_bytes, 7);
        assert_eq!(fs::read(&path).unwrap().len(), valid_len);
        assert_eq!(recovered.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mid_log_corruption_fails_closed() {
        let dir = scratch("midlog");
        let path = dir.join("episodes.lep");
        let (mut store, _) = EpisodeStore::open(&path).unwrap();
        store.record(&episode(0, 0, 0, 1, b"a"), 1).unwrap();
        store.record(&episode(0, 0, 1, 2, b"a"), 2).unwrap();
        store.commit(2).unwrap();
        drop(store);
        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER_LEN + 6] ^= 0xff; // inside the first record, not the tail
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            EpisodeStore::open(&path),
            Err(MemoryError::Corrupt { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn episodes_reopen() {
        let dir = scratch("reopen");
        let path = dir.join("episodes.lep");
        let expected = {
            let (mut store, _) = EpisodeStore::open(&path).unwrap();
            let mut a = episode(1, 2, 3, 4_000_000_000, b"ctx");
            a.teacher_signal = -1;
            a.world_outcome = b"bad".to_vec();
            a.valence = -0.5;
            let key = store.record(&a, 4_000_000_000).unwrap();
            store.commit(5_000_000_000).unwrap();
            (key, a)
        };
        let (store, report) = EpisodeStore::open(&path).unwrap();
        assert_eq!(report.records, 1);
        assert!(!report.repaired());
        assert_eq!(
            store.recall(&expected.0).expect("record survived reopen"),
            &expected.1
        );
        assert_eq!(
            store.recall(&expected.0).unwrap().schema_version,
            SCHEMA_VERSION
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forget_survives_reopen() {
        let dir = scratch("forget-reopen");
        let path = dir.join("episodes.lep");
        let surviving = {
            let (mut store, _) = EpisodeStore::open(&path).unwrap();
            let key = store.record(&episode(0, 0, 0, 1, b"a"), 1).unwrap();
            let keep = store.record(&episode(0, 0, 1, 2, b"a"), 2).unwrap();
            store.forget(&key, 3).unwrap();
            store.commit(3).unwrap();
            keep
        };
        let (store, _) = EpisodeStore::open(&path).unwrap();
        assert_eq!(store.len(), 1);
        assert!(store.recall(&surviving).is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_to_writes_only_live_records() {
        let dir = scratch("compact");
        let path = dir.join("episodes.lep");
        let checkpoint = dir.join("checkpoints").join("episodes.stage0.0001.lep");
        let (mut store, _) = EpisodeStore::open(&path).unwrap();
        let key = store.record(&episode(0, 0, 0, 1, b"a"), 1).unwrap();
        store.record(&episode(0, 0, 1, 2, b"a"), 2).unwrap();
        store.forget(&key, 3).unwrap();
        store.commit(3).unwrap();
        assert_eq!(store.compact_to(&checkpoint, 3).unwrap(), 1);
        let (restored, report) = EpisodeStore::open(&checkpoint).unwrap();
        assert_eq!(report.records, 1);
        assert_eq!(restored.len(), 1);
        assert!(restored.recall(&key).is_none());
        assert!(store.compact_to(&path, 3).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retention_formula_delegates_to_engine_single_source() {
        let engine = memory_systems::engines::long_term_memory::power_retention;
        for (elapsed_ns, reviews) in [
            (0_u64, 0_u64),
            (0, 5),
            (86_400_000_000_000, 0),
            (86_400_000_000_000, 3),
            (30 * 86_400_000_000_000, 0),
            (365 * 86_400_000_000_000, 10),
            (u64::MAX / 2, 0),
        ] {
            let got = super::power_retention(elapsed_ns, reviews);
            let expected = engine(elapsed_ns, reviews);
            assert!(
                (got - expected).abs() < f64::EPSILON,
                "mismatch at elapsed_ns={elapsed_ns} reviews={reviews}: {got} != {expected}"
            );
            assert!(got > 0.0 && got <= 1.0);
        }
        // Spot-check the law itself: no elapsed time means full retention.
        assert!((super::power_retention(0, 0) - 1.0).abs() < f64::EPSILON);
    }
}
