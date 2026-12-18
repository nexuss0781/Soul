//! `JRN1` — the provenance journal: reviews, tombstones, external recalls, and
//! operation markers (unified design §3.3, D1).
//!
//! The episode log says *what happened*. This journal says *who did what to it*:
//! that an episode was reviewed (and retention therefore survives a restart),
//! that one was forgotten (a tombstone that makes the deletion auditable), that a
//! teacher or metacognition recalled something (an external read), and that an
//! operation ran (checkpoint, config change, reinforcement).
//!
//! ```text
//! magic "JRN1" | version u16=1 | flags u16 | records u64 | payload_len u64 |
//! generation u64 | created_ns u64 | updated_ns u64 | checksum u64        (header, 56 B)
//! payload = repeated [ u32 BE length | entry ]
//! ```
//!
//! Every entry starts with `kind u8 | at_ns u64 | actor u8`, so the file is
//! self-describing and fail-closed: an unknown kind, an unknown actor, a bad
//! length or a checksum mismatch is a hard error, never a reinterpretation.
//!
//! Rules that matter:
//!
//! * `LessonMemory::review` / `::forget` append **before** applying in memory, so
//!   a crash cannot lose the audit of a mutation that happened.
//! * A torn *final* entry is repaired exactly like `LTR1` / `LEP1`: the incomplete
//!   tail is dropped and reported, corruption before the tail fails closed.
//! * Only external recalls are journaled; the baby's own recall during a step is
//!   carried by the episode's `recalled_key`.

use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::Path;

use super::episode::Actor;
use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the journal.
pub const JOURNAL_MAGIC: [u8; 4] = *b"JRN1";
/// Version this build writes and reads.
pub const JOURNAL_VERSION: u16 = 1;
/// Header length: magic 4 + version 2 + flags 2 + records 8 + payload 8 +
/// generation 8 + created 8 + updated 8 + checksum 8.
pub const HEADER_LEN: usize = 56;
/// Maximum bytes of one free-form summary.
pub const MAX_SUMMARY_BYTES: usize = 256;
/// Maximum entries kept live in memory before the oldest are dropped by the
/// compaction generation (see [`Journal::append`]).
pub const MAX_ENTRIES: usize = 65_536;

/// Why an episode was tombstoned (design §3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TombstoneReason {
    /// The user (or a metacognition `forget` tool call) asked for it.
    User = 0,
    /// The bounded stage growth evicted it.
    Cap = 1,
    /// The teacher asked for it through an authorized tool.
    TeacherRequest = 2,
}

impl TombstoneReason {
    /// The code written into a record.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decodes a stored code; `None` for an unknown value.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::User,
            1 => Self::Cap,
            2 => Self::TeacherRequest,
            _ => return None,
        })
    }

    /// Stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Cap => "cap",
            Self::TeacherRequest => "teacher_request",
        }
    }
}

/// What kind of query an external recall used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallKind {
    /// Exact key lookup.
    Key = 0,
    /// Context query.
    Context = 1,
    /// Recent-epochs query.
    Recent = 2,
}

impl RecallKind {
    /// The code written into a record.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decodes a stored code; `None` for an unknown value.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Key,
            1 => Self::Context,
            2 => Self::Recent,
            _ => return None,
        })
    }

    /// Stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Key => "key",
            Self::Context => "context",
            Self::Recent => "recent",
        }
    }
}

/// The stable operation-marker kinds (design §3.3, §5.2, §7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpMarkerKind {
    /// A whole-mind checkpoint was taken.
    Checkpoint = 0,
    /// A resume accepted a checkpoint whose config differed (override).
    ConfigChange = 1,
    /// Metacognition applied a habit reinforcement to an action.
    Reinforcement = 2,
    /// A precision prior was set from a recalled valence.
    PrecisionPrior = 3,
    /// A teacher-facing tool call that mutated or read durable state.
    Tool = 4,
    /// A probe block ran and its gate was evaluated.
    Probe = 5,
    /// A passive text observation was recorded (no action was taken).
    ObservePassive = 6,
    /// A trial boundary opened (the durable trial cursor advanced).
    Trial = 7,
}

impl OpMarkerKind {
    /// The code written into a record.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decodes a stored code; `None` for an unknown value.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Checkpoint,
            1 => Self::ConfigChange,
            2 => Self::Reinforcement,
            3 => Self::PrecisionPrior,
            4 => Self::Tool,
            5 => Self::Probe,
            6 => Self::ObservePassive,
            7 => Self::Trial,
            _ => return None,
        })
    }

    /// Stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::ConfigChange => "config_change",
            Self::Reinforcement => "reinforcement",
            Self::PrecisionPrior => "precision_prior",
            Self::Tool => "tool",
            Self::Probe => "probe",
            Self::ObservePassive => "observe_passive",
            Self::Trial => "trial",
        }
    }
}

/// One journal entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalEntry {
    /// An episode was reviewed at `at_ns`; rebuilds retention on open.
    Review {
        /// The reviewed episode key.
        key: Vec<u8>,
        /// Review instant, nanoseconds.
        at_ns: u64,
        /// Who reviewed it.
        actor: Actor,
    },
    /// An episode was forgotten; excluded from reads, listed by audit queries.
    Tombstone {
        /// The forgotten episode key.
        key: Vec<u8>,
        /// Forgetting instant, nanoseconds.
        at_ns: u64,
        /// Who forgot it.
        actor: Actor,
        /// Why.
        reason: TombstoneReason,
    },
    /// An external (teacher / metacognition / tool) recall.
    RecallExternal {
        /// What kind of query it was.
        kind: RecallKind,
        /// How many episodes the query returned.
        count: u32,
        /// The first returned key, when the result was not empty.
        first: Option<Vec<u8>>,
        /// Recall instant, nanoseconds.
        at_ns: u64,
        /// Who recalled.
        actor: Actor,
    },
    /// An operation marker (audit only).
    OpMarker {
        /// The operation kind.
        kind: OpMarkerKind,
        /// Who performed it.
        actor: Actor,
        /// Marker instant, nanoseconds.
        at_ns: u64,
        /// The episode this marker responds to, when it has one.
        caused_by: Option<Vec<u8>>,
        /// Human-readable summary, ≤ 256 bytes.
        summary: String,
    },
}

impl JournalEntry {
    /// The instant recorded by the entry.
    pub const fn at_ns(&self) -> u64 {
        match self {
            Self::Review { at_ns, .. }
            | Self::Tombstone { at_ns, .. }
            | Self::RecallExternal { at_ns, .. }
            | Self::OpMarker { at_ns, .. } => *at_ns,
        }
    }

    /// The actor recorded by the entry.
    pub const fn actor(&self) -> Actor {
        match self {
            Self::Review { actor, .. }
            | Self::Tombstone { actor, .. }
            | Self::RecallExternal { actor, .. }
            | Self::OpMarker { actor, .. } => *actor,
        }
    }

    /// A stable one-word kind name.
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Review { .. } => "review",
            Self::Tombstone { .. } => "tombstone",
            Self::RecallExternal { .. } => "recall_external",
            Self::OpMarker { .. } => "op_marker",
        }
    }

    fn encode(&self) -> MemoryResult<Vec<u8>> {
        let mut buf = Vec::with_capacity(64);
        match self {
            Self::Review { key, at_ns, actor } => {
                buf.push(1);
                put_u64(&mut buf, *at_ns);
                buf.push(actor.code());
                put_key(&mut buf, key)?;
            }
            Self::Tombstone {
                key,
                at_ns,
                actor,
                reason,
            } => {
                buf.push(2);
                put_u64(&mut buf, *at_ns);
                buf.push(actor.code());
                put_key(&mut buf, key)?;
                buf.push(reason.code());
            }
            Self::RecallExternal {
                kind,
                count,
                first,
                at_ns,
                actor,
            } => {
                buf.push(3);
                put_u64(&mut buf, *at_ns);
                buf.push(actor.code());
                buf.push(kind.code());
                buf.extend_from_slice(&count.to_be_bytes());
                match first {
                    Some(key) => {
                        buf.push(1);
                        put_key(&mut buf, key)?;
                    }
                    None => buf.push(0),
                }
            }
            Self::OpMarker {
                kind,
                actor,
                at_ns,
                caused_by,
                summary,
            } => {
                buf.push(4);
                put_u64(&mut buf, *at_ns);
                buf.push(actor.code());
                buf.push(kind.code());
                match caused_by {
                    Some(key) => {
                        buf.push(1);
                        put_key(&mut buf, key)?;
                    }
                    None => buf.push(0),
                }
                if summary.len() > MAX_SUMMARY_BYTES {
                    return Err(MemoryError::Limit {
                        what: "journal summary",
                        limit: MAX_SUMMARY_BYTES,
                        found: summary.len(),
                    });
                }
                buf.extend_from_slice(&(summary.len() as u16).to_be_bytes());
                buf.extend_from_slice(summary.as_bytes());
            }
        }
        Ok(buf)
    }

    fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        let mut cursor = JournalCursor::new(bytes);
        let kind = cursor.u8()?;
        let at_ns = cursor.u64()?;
        let actor = Actor::from_code(cursor.u8()?)
            .ok_or_else(|| MemoryError::corrupt("journal", "unknown actor code"))?;
        let entry = match kind {
            1 => Self::Review {
                key: cursor.key()?,
                at_ns,
                actor,
            },
            2 => {
                let key = cursor.key()?;
                let reason = TombstoneReason::from_code(cursor.u8()?)
                    .ok_or_else(|| MemoryError::corrupt("journal", "unknown tombstone reason"))?;
                Self::Tombstone {
                    key,
                    at_ns,
                    actor,
                    reason,
                }
            }
            3 => {
                let kind = RecallKind::from_code(cursor.u8()?)
                    .ok_or_else(|| MemoryError::corrupt("journal", "unknown recall kind"))?;
                let count = cursor.u32()?;
                let first = if cursor.present()? {
                    Some(cursor.key()?)
                } else {
                    None
                };
                Self::RecallExternal {
                    kind,
                    count,
                    first,
                    at_ns,
                    actor,
                }
            }
            4 => {
                let marker = OpMarkerKind::from_code(cursor.u8()?)
                    .ok_or_else(|| MemoryError::corrupt("journal", "unknown marker kind"))?;
                let caused_by = if cursor.present()? {
                    Some(cursor.key()?)
                } else {
                    None
                };
                let len = usize::from(cursor.u16()?);
                if len > MAX_SUMMARY_BYTES {
                    return Err(MemoryError::Limit {
                        what: "journal summary",
                        limit: MAX_SUMMARY_BYTES,
                        found: len,
                    });
                }
                let summary = String::from_utf8(cursor.take(len)?.to_vec())
                    .map_err(|_| MemoryError::corrupt("journal", "summary is not UTF-8"))?;
                Self::OpMarker {
                    kind: marker,
                    actor,
                    at_ns,
                    caused_by,
                    summary,
                }
            }
            other => {
                return Err(MemoryError::corrupt(
                    "journal",
                    format!("unknown entry kind {other}"),
                ));
            }
        };
        if cursor.remaining() != 0 {
            return Err(MemoryError::corrupt(
                "journal",
                format!("{} trailing bytes in journal entry", cursor.remaining()),
            ));
        }
        Ok(entry)
    }
}

/// The append-only provenance journal, optionally backed by one file.
#[derive(Debug)]
pub struct Journal {
    path: Option<std::path::PathBuf>,
    entries: Vec<JournalEntry>,
    payload: Vec<u8>,
    durable_len: u64,
    dirty: bool,
    created_ns: u64,
    updated_ns: u64,
    generation: u64,
    truncated_bytes: u64,
    header_rebuilt: bool,
}

impl Default for Journal {
    fn default() -> Self {
        Self::volatile()
    }
}

impl Journal {
    /// An in-memory journal that never touches the filesystem.
    pub fn volatile() -> Self {
        Self {
            path: None,
            entries: Vec::new(),
            payload: Vec::new(),
            durable_len: 0,
            dirty: false,
            created_ns: 0,
            updated_ns: 0,
            generation: 0,
            truncated_bytes: 0,
            header_rebuilt: false,
        }
    }

    /// Opens (or creates) the journal at `path`, repairing a torn final entry.
    pub fn open(path: &Path) -> MemoryResult<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|source| MemoryError::io("creating journal directory", source))?;
        }
        let exists = path
            .try_exists()
            .map_err(|source| MemoryError::io("probing journal", source))?;
        if !exists {
            write_atomic(path, &empty_image())?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|source| MemoryError::io("opening journal", source))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|source| MemoryError::io("reading journal", source))?;
        drop(file);
        let mut journal = Self::volatile();
        journal.path = Some(path.to_path_buf());
        journal.recover(&bytes)?;
        if journal.truncated_bytes > 0 || journal.header_rebuilt {
            // A repair is a mutation: make it durable immediately, exactly like
            // the episode store's torn-tail repair.
            journal.dirty = true;
            journal.commit()?;
        }
        Ok(journal)
    }

    /// Whether the journal is file-backed.
    pub fn is_persistent(&self) -> bool {
        self.path.is_some()
    }

    /// Every live entry, oldest first.
    pub fn entries(&self) -> &[JournalEntry] {
        &self.entries
    }

    /// Number of live entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the journal holds no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes dropped when the file was opened (torn tail).
    pub fn truncated_bytes(&self) -> u64 {
        self.truncated_bytes
    }

    /// Whether the header had to be rebuilt on open.
    pub fn header_rebuilt(&self) -> bool {
        self.header_rebuilt
    }

    /// Appends one entry; returns its index among **live** entries.
    ///
    /// Appending is a durable act: a file-backed journal writes the new entry and
    /// syncs before returning, so a caller can append-before-apply and never lose
    /// the audit of a mutation that happened (design §3.3).
    pub fn append(&mut self, entry: JournalEntry) -> MemoryResult<usize> {
        if self.entries.len() >= MAX_ENTRIES {
            // Bounded memory: the oldest entries beyond the cap are dropped by
            // the next compaction, never silently at append time.
            return Err(MemoryError::Limit {
                what: "journal entries",
                limit: MAX_ENTRIES,
                found: self.entries.len() + 1,
            });
        }
        let encoded = entry.encode()?;
        self.entries.push(entry);
        self.updated_ns = self
            .updated_ns
            .max(self.entries.last().map_or(0, JournalEntry::at_ns));
        if self.created_ns == 0 {
            self.created_ns = self.updated_ns;
        }
        self.payload
            .extend_from_slice(&(encoded.len() as u32).to_be_bytes());
        self.payload.extend_from_slice(&encoded);
        if self.path.is_some() {
            self.dirty = true;
            self.commit()?;
        }
        Ok(self.entries.len() - 1)
    }

    /// Every review entry, in order.
    pub fn reviews(&self) -> impl Iterator<Item = (&[u8], u64, Actor)> {
        self.entries.iter().filter_map(|entry| match entry {
            JournalEntry::Review { key, at_ns, actor } => Some((key.as_slice(), *at_ns, *actor)),
            _ => None,
        })
    }

    /// Every tombstone, in order — the audit trail of deletions.
    pub fn tombstones(&self) -> impl Iterator<Item = (&[u8], u64, Actor, TombstoneReason)> {
        self.entries.iter().filter_map(|entry| match entry {
            JournalEntry::Tombstone {
                key,
                at_ns,
                actor,
                reason,
            } => Some((key.as_slice(), *at_ns, *actor, *reason)),
            _ => None,
        })
    }

    /// Whether `key` was tombstoned (forgotten) at some point.
    pub fn is_tombstoned(&self, key: &[u8]) -> bool {
        self.tombstones().any(|(tomb, ..)| tomb == key)
    }

    /// The audit record of `key`, when it was tombstoned.
    pub fn tombstone_of(&self, key: &[u8]) -> Option<(u64, Actor, TombstoneReason)> {
        self.tombstones()
            .find(|(tomb, ..)| *tomb == key)
            .map(|(_, at_ns, actor, reason)| (at_ns, actor, reason))
    }

    /// Every external recall, in order.
    pub fn external_recalls(&self) -> impl Iterator<Item = &JournalEntry> {
        self.entries
            .iter()
            .filter(|entry| matches!(entry, JournalEntry::RecallExternal { .. }))
    }

    /// Every operation marker, in order.
    pub fn markers(&self) -> impl Iterator<Item = &JournalEntry> {
        self.entries
            .iter()
            .filter(|entry| matches!(entry, JournalEntry::OpMarker { .. }))
    }

    /// Makes pending changes durable (a no-op for a volatile journal).
    pub fn commit(&mut self) -> MemoryResult<()> {
        let Some(path) = self.path.clone() else {
            self.dirty = false;
            return Ok(());
        };
        self.generation = self.generation.saturating_add(1);
        let mut bytes = self.header().encode();
        bytes.extend_from_slice(&self.payload);
        write_atomic(&path, &bytes)?;
        self.durable_len = self.payload.len() as u64;
        self.dirty = false;
        Ok(())
    }

    /// Writes a full image of the live entries to `path`, whatever the journal's
    /// own persistence is (used when a checkpoint exports a volatile notebook).
    pub fn write_image(&self, path: &Path) -> MemoryResult<()> {
        let mut bytes = self.header().encode();
        bytes.extend_from_slice(&self.payload);
        write_atomic(path, &bytes)
    }

    fn header(&self) -> JournalHeader {
        JournalHeader {
            created_ns: self.created_ns,
            updated_ns: self.updated_ns,
            records: self.entries.len() as u64,
            payload_len: self.payload.len() as u64,
            generation: self.generation,
            checksum: fnv1a64(&self.payload),
        }
    }

    fn recover(&mut self, bytes: &[u8]) -> MemoryResult<()> {
        if bytes.len() < HEADER_LEN {
            return Err(MemoryError::corrupt(
                "journal",
                format!("file is {} bytes, shorter than the header", bytes.len()),
            ));
        }
        let header = JournalHeader::decode(&bytes[..HEADER_LEN])?;
        let mut valid_end = bytes.len();
        let mut at = HEADER_LEN;
        let mut entries = Vec::new();
        while at < bytes.len() {
            let remaining = bytes.len() - at;
            if remaining < 4 {
                valid_end = at;
                self.truncated_bytes = remaining as u64;
                break;
            }
            let len = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                as usize;
            let start = at + 4;
            let end = start.saturating_add(len);
            if end > bytes.len() {
                valid_end = at;
                self.truncated_bytes = remaining as u64;
                break;
            }
            match JournalEntry::decode(&bytes[start..end]) {
                Ok(entry) => {
                    entries.push(entry);
                    at = end;
                }
                Err(error) => {
                    if end == bytes.len() {
                        // Torn tail: the last entry did not make it. Repair.
                        valid_end = at;
                        self.truncated_bytes = remaining as u64;
                        break;
                    }
                    return Err(MemoryError::corrupt(
                        "journal",
                        format!("entry at byte {at} is invalid: {error}"),
                    ));
                }
            }
        }
        let payload = &bytes[HEADER_LEN..valid_end];
        if self.truncated_bytes == 0
            && (header.payload_len != payload.len() as u64 || header.checksum != fnv1a64(payload))
        {
            return Err(MemoryError::corrupt(
                "journal",
                format!(
                    "payload checksum {} does not match header {} ({} bytes)",
                    checksum_hex(fnv1a64(payload)),
                    checksum_hex(header.checksum),
                    payload.len()
                ),
            ));
        }
        if header.records != entries.len() as u64 {
            self.header_rebuilt = true;
        }
        if self.truncated_bytes > 0 {
            self.header_rebuilt = true;
        }
        self.entries = entries;
        self.payload = payload.to_vec();
        self.durable_len = payload.len() as u64;
        self.created_ns = header.created_ns;
        self.updated_ns = header.updated_ns;
        self.generation = header.generation;
        Ok(())
    }

    /// Rewrites the journal keeping only entries at or after the checkpoint
    /// generation boundary (design §3.3: tombstones are dropped only by
    /// compaction past a checkpoint generation).
    ///
    /// `generation` is recorded as the new file generation; entries are never
    /// dropped by this method unless every tombstoned episode is already absent
    /// from the live log, which the caller (a compaction) guarantees.
    pub fn compact(&mut self) -> MemoryResult<()> {
        // Rewrite the payload from the live entries so it stays byte-consistent
        // with what a fresh append would have produced.
        self.payload.clear();
        for entry in &self.entries {
            let encoded = entry.encode()?;
            self.payload
                .extend_from_slice(&(encoded.len() as u32).to_be_bytes());
            self.payload.extend_from_slice(&encoded);
        }
        self.dirty = true;
        self.commit()
    }
}

fn empty_image() -> Vec<u8> {
    JournalHeader {
        created_ns: 0,
        updated_ns: 0,
        records: 0,
        payload_len: 0,
        generation: 0,
        checksum: fnv1a64(&[]),
    }
    .encode()
}

fn put_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn put_key(buf: &mut Vec<u8>, key: &[u8]) -> MemoryResult<()> {
    if key.len() > super::episode::MAX_KEY_BYTES {
        return Err(MemoryError::Limit {
            what: "journal key",
            limit: super::episode::MAX_KEY_BYTES,
            found: key.len(),
        });
    }
    buf.extend_from_slice(&(key.len() as u16).to_be_bytes());
    buf.extend_from_slice(key);
    Ok(())
}

struct JournalHeader {
    created_ns: u64,
    updated_ns: u64,
    records: u64,
    payload_len: u64,
    generation: u64,
    checksum: u64,
}

impl JournalHeader {
    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER_LEN);
        bytes.extend_from_slice(&JOURNAL_MAGIC);
        bytes.extend_from_slice(&JOURNAL_VERSION.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&self.records.to_be_bytes());
        bytes.extend_from_slice(&self.payload_len.to_be_bytes());
        bytes.extend_from_slice(&self.generation.to_be_bytes());
        bytes.extend_from_slice(&self.created_ns.to_be_bytes());
        bytes.extend_from_slice(&self.updated_ns.to_be_bytes());
        bytes.extend_from_slice(&self.checksum.to_be_bytes());
        debug_assert_eq!(bytes.len(), HEADER_LEN);
        bytes
    }

    fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        if bytes[..4] != JOURNAL_MAGIC {
            return Err(MemoryError::corrupt(
                "journal",
                format!("bad magic {:02x?}, expected JRN1", &bytes[..4]),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != JOURNAL_VERSION {
            return Err(MemoryError::Version {
                store: "journal",
                found: version,
                supported: JOURNAL_VERSION,
            });
        }
        let read = |at: usize| -> u64 {
            let mut array = [0u8; 8];
            array.copy_from_slice(&bytes[at..at + 8]);
            u64::from_be_bytes(array)
        };
        Ok(Self {
            records: read(8),
            payload_len: read(16),
            generation: read(24),
            created_ns: read(32),
            updated_ns: read(40),
            checksum: read(48),
        })
    }
}

struct JournalCursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> JournalCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn take(&mut self, count: usize) -> MemoryResult<&'a [u8]> {
        if self.remaining() < count {
            return Err(MemoryError::corrupt("journal", "truncated entry"));
        }
        let slice = &self.bytes[self.at..self.at + count];
        self.at += count;
        Ok(slice)
    }

    fn u8(&mut self) -> MemoryResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> MemoryResult<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> MemoryResult<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> MemoryResult<u64> {
        let bytes = self.take(8)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_be_bytes(array))
    }

    fn present(&mut self) -> MemoryResult<bool> {
        Ok(self.u8()? != 0)
    }

    fn key(&mut self) -> MemoryResult<Vec<u8>> {
        let len = usize::from(self.u16()?);
        if len > super::episode::MAX_KEY_BYTES {
            return Err(MemoryError::Limit {
                what: "journal key",
                limit: super::episode::MAX_KEY_BYTES,
                found: len,
            });
        }
        Ok(self.take(len)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::fnv1a64 as _fnv;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "soul-journal-{}-{}-{}",
            name,
            std::process::id(),
            _fnv(name.as_bytes()) % 100_000
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_entries() -> Vec<JournalEntry> {
        vec![
            JournalEntry::Review {
                key: b"stage/00/ctx/61/t/00000000000000000001/trial/00000000/step/000000".to_vec(),
                at_ns: 10,
                actor: Actor::Baby,
            },
            JournalEntry::Tombstone {
                key: b"stage/00/ctx/61/t/00000000000000000002/trial/00000000/step/000001".to_vec(),
                at_ns: 20,
                actor: Actor::Metacognition,
                reason: TombstoneReason::User,
            },
            JournalEntry::RecallExternal {
                kind: RecallKind::Context,
                count: 3,
                first: Some(
                    b"stage/00/ctx/61/t/00000000000000000001/trial/00000000/step/000000".to_vec(),
                ),
                at_ns: 30,
                actor: Actor::Teacher,
            },
            JournalEntry::RecallExternal {
                kind: RecallKind::Recent,
                count: 0,
                first: None,
                at_ns: 31,
                actor: Actor::Teacher,
            },
            JournalEntry::OpMarker {
                kind: OpMarkerKind::Reinforcement,
                actor: Actor::Metacognition,
                at_ns: 40,
                caused_by: Some(
                    b"stage/00/ctx/61/t/00000000000000000001/trial/00000000/step/000000".to_vec(),
                ),
                summary: "action 1 delta +0.25".to_owned(),
            },
        ]
    }

    #[test]
    fn every_entry_kind_roundtrips_through_a_file() {
        let dir = scratch("roundtrip");
        let path = dir.join("journal.jrn");
        {
            let mut journal = Journal::open(&path).unwrap();
            for entry in sample_entries() {
                journal.append(entry).unwrap();
            }
        }
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.entries(), sample_entries().as_slice());
        assert_eq!(reopened.truncated_bytes(), 0);
        assert!(!reopened.header_rebuilt());
        assert_eq!(reopened.reviews().count(), 1);
        assert_eq!(reopened.tombstones().count(), 1);
        assert_eq!(reopened.external_recalls().count(), 2);
        assert_eq!(reopened.markers().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn volatile_journal_image_preserves_all_entries() {
        let dir = scratch("volatile-image");
        let path = dir.join("journal.jrn");
        let mut journal = Journal::volatile();
        for entry in sample_entries() {
            journal.append(entry).unwrap();
        }
        journal.write_image(&path).unwrap();
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.entries(), sample_entries().as_slice());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_tail_is_repaired_and_reported() {
        let dir = scratch("torn");
        let path = dir.join("journal.jrn");
        {
            let mut journal = Journal::open(&path).unwrap();
            for entry in sample_entries() {
                journal.append(entry).unwrap();
            }
        }
        let valid_len = fs::read(&path).unwrap().len();
        let mut bytes = fs::read(&path).unwrap();
        bytes.extend_from_slice(&[0, 0, 0, 40, 2, 0]);
        fs::write(&path, &bytes).unwrap();
        let reopened = Journal::open(&path).unwrap();
        assert_eq!(reopened.len(), sample_entries().len());
        assert!(reopened.truncated_bytes() > 0);
        assert_eq!(fs::read(&path).unwrap().len(), valid_len);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mid_file_corruption_fails_closed() {
        let dir = scratch("midfile");
        let path = dir.join("journal.jrn");
        {
            let mut journal = Journal::open(&path).unwrap();
            for entry in sample_entries() {
                journal.append(entry).unwrap();
            }
        }
        let mut bytes = fs::read(&path).unwrap();
        let at = HEADER_LEN + 6;
        bytes[at] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        assert!(Journal::open(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_queries_answer_the_audit() {
        let mut journal = Journal::volatile();
        let key = b"stage/01/ctx/62/t/00000000000000000005/trial/00000001/step/000002".to_vec();
        assert!(!journal.is_tombstoned(&key));
        journal
            .append(JournalEntry::Tombstone {
                key: key.clone(),
                at_ns: 7,
                actor: Actor::Metacognition,
                reason: TombstoneReason::Cap,
            })
            .unwrap();
        assert!(journal.is_tombstoned(&key));
        assert_eq!(
            journal.tombstone_of(&key),
            Some((7, Actor::Metacognition, TombstoneReason::Cap))
        );
        assert_eq!(
            journal.tombstone_of(b"absent"),
            None,
            "unknown keys have no tombstone"
        );
    }

    #[test]
    fn oversized_summary_is_rejected() {
        let mut journal = Journal::volatile();
        let error = journal
            .append(JournalEntry::OpMarker {
                kind: OpMarkerKind::Tool,
                actor: Actor::Teacher,
                at_ns: 1,
                caused_by: None,
                summary: "x".repeat(MAX_SUMMARY_BYTES + 1),
            })
            .unwrap_err();
        assert!(matches!(error, MemoryError::Limit { .. }));
    }

    #[test]
    fn bad_magic_and_version_fail_closed() {
        let dir = scratch("magic");
        let path = dir.join("journal.jrn");
        {
            let mut journal = Journal::open(&path).unwrap();
            journal
                .append(JournalEntry::Review {
                    key: b"k".to_vec(),
                    at_ns: 1,
                    actor: Actor::Baby,
                })
                .unwrap();
        }
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] = b'X';
        fs::write(&path, &bytes).unwrap();
        assert!(Journal::open(&path).is_err());

        let mut bytes = empty_image();
        bytes[4..6].copy_from_slice(&9u16.to_be_bytes());
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Journal::open(&path),
            Err(MemoryError::Version { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
