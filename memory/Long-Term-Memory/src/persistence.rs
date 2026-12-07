use crate::memory::Entry;
use crate::{Error, Kind, Memory, Result, Stats, KEY_BYTES, VALUE_BYTES};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Maximum encoded bytes of one batch payload. A durable transaction whose
/// diff exceeds this bound is rejected; `checkpoint` splits the full snapshot
/// into several batches below this limit.
pub const MAX_BATCH: usize = 16 * 1024 * 1024;
/// Target payload size per checkpoint chunk (one record per chunk above it).
const CHUNK_TARGET: usize = 8 * 1024 * 1024;
/// Fixed header size.
const HEADER_SIZE: usize = 96;
/// Magic signature with format version baked in.
const MAGIC: &[u8; 8] = b"LTMMEM01";
/// Format version.
const VERSION: u32 = 1;
/// Batch record tag.
const BATCH_TAG: u8 = b'B';
/// Bound on resynchronization attempts when locating valid data after a
/// damaged batch, so hostile corruption cannot drive quadratic recovery.
const RESYNC_LIMIT: usize = 4096;
/// Bound on how far past a damaged batch recovery looks for valid data.
const RESYNC_WINDOW: u64 = 64 * 1024 * 1024;

const TAG_EPI_UPSERT: u8 = 1;
const TAG_SEM_UPSERT: u8 = 2;
const TAG_PRO_UPSERT: u8 = 3;
const TAG_PRI_UPSERT: u8 = 4;
const TAG_CON_UPSERT: u8 = 5;
const TAG_EPI_DELETE: u8 = 6;
const TAG_SEM_DELETE: u8 = 7;
const TAG_PRO_DELETE: u8 = 8;
const TAG_PRI_DELETE: u8 = 9;
const TAG_CON_DELETE: u8 = 10;

/// Recovery health of an opened store. Corruption inside the log is
/// observable, not silently hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recovery {
    /// Generation of the last durable batch (0 for a freshly created file).
    pub generation: u64,
    /// Number of batch records applied on top of the last checkpoint header.
    pub replayed: u64,
    /// True when a damaged tail was truncated during recovery.
    pub degraded: bool,
    /// Bytes removed by tail truncation.
    pub truncated_bytes: u64,
}

/// Exclusively locked `.ltm` durable append log. RAM mutations are possible
/// only through [`Store::transaction`]; use [`Memory`] directly for
/// RAM-only operation. One commit appends one checksummed batch: `O(delta)`
/// bytes, not `O(n)`.
#[derive(Debug)]
pub struct Store {
    file: Option<File>,
    path: PathBuf,
    memory: Memory,
    recovery: Recovery,
    end_offset: u64,
    poisoned: bool,
    #[cfg(test)]
    fail_after: Option<usize>,
}
impl Store {
    /// Create without overwriting an existing path. The header records a
    /// zero generation; the first batch commit becomes generation 1. The
    /// complete file and, on Unix, the parent directory are synced before
    /// success. Failed creation may leave a file for operator inspection; it
    /// is never silently removed or reused.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path)?;
        lock(&file)?;
        file.write_all(&encode_header(0, 0, 0))?;
        file.sync_all()?;
        sync_parent(&path)?;
        let memory = Memory::new();
        Ok(Self {
            file: Some(file),
            path,
            memory,
            recovery: Recovery {
                generation: 0,
                replayed: 0,
                degraded: false,
                truncated_bytes: 0,
            },
            end_offset: HEADER_SIZE as u64,
            poisoned: false,
            #[cfg(test)]
            fail_after: None,
        })
    }
    /// Lock and recover committed state: replay every valid batch in order.
    /// A damaged tail (torn commit) is truncated, reported as degraded, and
    /// the highest valid generation stays committed. Damage followed by any
    /// later valid batch is refused as `Corrupt` because truncation would
    /// destroy data. Exact header checks, checksums, canonical ordering,
    /// semantic validation and monotonic clock/telemetry precede publication.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
        lock(&file)?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_SIZE as u64 {
            return Err(Error::Corrupt("file shorter than header"));
        }
        let mut header = [0u8; HEADER_SIZE];
        file.read_exact(&mut header)?;
        let (generation, header_batches, last_mutation) = decode_header(&header)?;
        let mut memory = Memory::with_clock(last_mutation);
        let mut prev_gen = generation
            .checked_sub(header_batches)
            .ok_or(Error::Corrupt("header generation below batch count"))?;
        let mut prev_now = last_mutation;
        let mut prev_stats = Stats::default();
        let mut replayed: u64 = 0;
        let mut good_end: u64 = HEADER_SIZE as u64;
        let mut pos: u64 = HEADER_SIZE as u64;
        let mut damaged_tail = false;
        loop {
            let mut head = [0u8; 5];
            let peek = read_up_to(&mut file, &mut head)?;
            if peek == 0 {
                break; // clean EOF at a batch boundary
            }
            if peek < head.len() {
                damaged_tail = true;
                break;
            }
            let payload_len = u32::from_le_bytes([head[1], head[2], head[3], head[4]]) as usize;
            let total = 5 + payload_len + 4;
            if payload_len > MAX_BATCH {
                if resync_has_valid_batch(&mut file, pos, file_len)? {
                    return Err(Error::Corrupt("oversized batch mid-log"));
                }
                damaged_tail = true;
                break;
            }
            let mut rest = vec![0u8; payload_len + 4];
            if read_up_to(&mut file, &mut rest)? != rest.len() {
                damaged_tail = true;
                break;
            }
            let mut bytes = Vec::with_capacity(total);
            bytes.extend_from_slice(&head);
            bytes.extend_from_slice(&rest);
            match decode_batch(&bytes) {
                Ok(batch) => {
                    if batch.generation
                        != prev_gen
                            .checked_add(1)
                            .ok_or(Error::Corrupt("generation exhausted"))?
                    {
                        return Err(Error::Corrupt("nonconsecutive batch generation"));
                    }
                    if batch.now < prev_now {
                        return Err(Error::Corrupt("batch clock regression"));
                    }
                    if !stats_grew(&prev_stats, &batch.stats) {
                        return Err(Error::Corrupt("batch telemetry regression"));
                    }
                    memory.apply_entries(&batch.entries);
                    memory.set_clock(batch.now);
                    memory.set_stats(batch.stats);
                    prev_gen = batch.generation;
                    prev_now = batch.now;
                    prev_stats = batch.stats;
                    replayed += 1;
                    pos += total as u64;
                    good_end = pos;
                }
                Err(_) => {
                    // Damaged batch: refuse to destroy data that may follow.
                    if resync_has_valid_batch(&mut file, pos, file_len)? {
                        return Err(Error::Corrupt("damaged batch mid-log"));
                    }
                    damaged_tail = true;
                    break;
                }
            }
        }
        let mut truncated_bytes = 0;
        if damaged_tail && file_len > good_end {
            file.set_len(good_end)?;
            file.sync_all()?;
            truncated_bytes = file_len - good_end;
        }
        let recovery = Recovery {
            generation: prev_gen,
            replayed,
            degraded: truncated_bytes > 0,
            truncated_bytes,
        };
        Ok(Self {
            file: Some(file),
            path,
            memory,
            recovery,
            end_offset: good_end,
            poisoned: false,
            #[cfg(test)]
            fail_after: None,
        })
    }
    /// The committed memory snapshot. Read-only view; mutate only through
    /// [`Store::transaction`].
    pub fn memory(&self) -> &Memory {
        &self.memory
    }
    /// Recovery health of the last open.
    pub fn recovery(&self) -> Recovery {
        self.recovery
    }
    /// Apply a bounded host transaction to a private candidate and commit the
    /// diff as one durable checksummed batch. Closure errors and panics leave
    /// committed RAM and disk untouched. I/O failure may have written some or
    /// all bytes: this handle poisons and must be dropped; reopening recovers
    /// the highest valid generation. A no-change transaction commits nothing.
    /// The closure's complexity is the host's responsibility, not an O(1)
    /// promise; its diff must fit [`MAX_BATCH`].
    pub fn transaction<T>(
        &mut self,
        operation: impl FnOnce(&mut Memory) -> Result<T>,
    ) -> Result<T> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let mut candidate = self.memory.clone();
        let value = operation(&mut candidate)?;
        validate_transition(&self.memory, &candidate)?;
        let entries = candidate.diff_since(&self.memory);
        if entries.is_empty()
            && candidate.stats == self.memory.stats
            && candidate.now == self.memory.now
        {
            return Ok(value);
        }
        let generation = self
            .recovery
            .generation
            .checked_add(1)
            .ok_or(Error::Exhausted)?;
        let bytes = encode_batch(generation, candidate.now, candidate.stats, &entries)?;
        self.poisoned = true;
        let file = self.file.as_mut().ok_or(Error::Poisoned)?;
        file.seek(SeekFrom::Start(self.end_offset))?;
        #[cfg(test)]
        if let Some(n) = self.fail_after.take() {
            file.write_all(&bytes[..n.min(bytes.len())])?;
            file.sync_all()?;
            return Err(Error::Io(std::io::Error::other("injected write failure")));
        }
        file.write_all(&bytes)?;
        file.sync_all()?;
        self.memory = candidate;
        self.memory.reset_journal();
        self.recovery.generation = generation;
        self.recovery.replayed += 1;
        self.end_offset += bytes.len() as u64;
        self.poisoned = false;
        Ok(value)
    }
    /// Compact the append log: rewrite the file as a header plus a full-state
    /// snapshot split into [`MAX_BATCH`]-bounded batches, via temp file and
    /// atomic rename. On Unix the exclusive lock travels with the temp file
    /// through rename. On Windows the live handle is released for the rename;
    /// a cooperating-writer quiesce is the host's responsibility there.
    /// Generations never rewind: the snapshot batches continue the sequence.
    pub fn checkpoint(&mut self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let entries = self.memory.full_entries();
        let mut chunks: Vec<Vec<Entry>> = Vec::new();
        let mut current: Vec<Entry> = Vec::new();
        let mut size = 0usize;
        for entry in &entries {
            let entry_size = encoded_entry_len(entry);
            if size > 0 && size + entry_size > CHUNK_TARGET {
                chunks.push(std::mem::take(&mut current));
                size = 0;
            }
            current.push(*entry);
            size += entry_size;
        }
        chunks.push(current);
        let mut next_gen = self.recovery.generation;
        let mut payloads = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            next_gen = next_gen.checked_add(1).ok_or(Error::Exhausted)?;
            payloads.push(encode_batch(
                next_gen,
                self.memory.now,
                self.memory.stats,
                chunk,
            )?);
        }
        let header = encode_header(next_gen, payloads.len() as u64, self.memory.now);
        self.poisoned = true;
        let temp_path = temp_path(&self.path);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut temp = options.open(&temp_path)?;
        lock(&temp)?;
        temp.write_all(&header)?;
        for payload in &payloads {
            temp.write_all(payload)?;
        }
        temp.sync_all()?;
        sync_parent(&temp_path)?;
        #[cfg(unix)]
        {
            // The lock is held on the temp inode and follows the rename.
            std::fs::rename(&temp_path, &self.path)?;
            let old = self.file.replace(temp);
            drop(old);
        }
        #[cfg(not(unix))]
        {
            // Windows cannot rename over an open file: release the live
            // handle, rename, then release the temp handle before reopening.
            // The temp handle still holds the exclusive file lock after the
            // rename, and a second lock on the same file object would fail
            // with `Busy` unless it is dropped first.
            let old = self.file.take();
            drop(old);
            if let Err(e) = std::fs::rename(&temp_path, &self.path) {
                drop(temp);
                self.poisoned = true;
                return Err(Error::Io(e));
            }
            drop(temp);
            let file = OpenOptions::new().read(true).write(true).open(&self.path)?;
            lock(&file)?;
            self.file = Some(file);
        }
        self.recovery = Recovery {
            generation: next_gen,
            replayed: payloads.len() as u64,
            degraded: false,
            truncated_bytes: 0,
        };
        self.end_offset =
            HEADER_SIZE as u64 + payloads.iter().map(|p| p.len()).sum::<usize>() as u64;
        self.poisoned = false;
        Ok(())
    }
}

/// Exclusively lock the file for the lifetime of the handle.
fn lock(file: &File) -> Result<()> {
    file.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => Error::Busy,
        TryLockError::Error(e) => Error::Io(e),
    })
}

/// On Unix, sync the parent directory so a new path survives power loss.
fn sync_parent(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        File::open(
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?
        .sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn temp_path(path: &Path) -> PathBuf {
    let unique = crate::unix_now().unwrap_or(0);
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| "memory.ltm".into());
    name.push(format!(".tmp-{}-{}", std::process::id(), unique));
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .join(name)
}

/// Read up to `buf.len()` bytes; returns how many were read (0 = clean EOF).
fn read_up_to(file: &mut File, buf: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(filled)
}

/// Whether any valid parseable batch exists strictly after `pos` (bounded
/// resynchronization scan). Only executed on the corruption path.
fn resync_has_valid_batch(file: &mut File, pos: u64, file_len: u64) -> Result<bool> {
    let end = file_len.min(pos.saturating_add(RESYNC_WINDOW));
    if end <= pos + 1 {
        return Ok(false);
    }
    file.seek(SeekFrom::Start(pos + 1))?;
    let window = usize::try_from(end - pos - 1).unwrap_or(usize::MAX);
    let mut bytes = Vec::new();
    file.take(window as u64).read_to_end(&mut bytes)?;
    let mut attempts = 0;
    for i in 0..bytes.len() {
        if bytes[i] != BATCH_TAG || attempts >= RESYNC_LIMIT {
            continue;
        }
        attempts += 1;
        if bytes.len() - i >= 5 {
            let payload_len =
                u32::from_le_bytes([bytes[i + 1], bytes[i + 2], bytes[i + 3], bytes[i + 4]])
                    as usize;
            if payload_len <= MAX_BATCH && bytes.len() - i >= 5 + payload_len + 4 {
                let candidate = &bytes[i..i + 5 + payload_len + 4];
                if decode_batch(candidate).is_ok() {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

struct DecodedBatch {
    generation: u64,
    now: u64,
    stats: Stats,
    entries: Vec<Entry>,
}

fn decode_header(header: &[u8; HEADER_SIZE]) -> Result<(u64, u64, u64)> {
    if &header[0..8] != MAGIC {
        return Err(Error::Corrupt("header/version"));
    }
    if u32::from_le_bytes([header[8], header[9], header[10], header[11]]) != VERSION {
        return Err(Error::Corrupt("header/version"));
    }
    if u32::from_le_bytes([header[12], header[13], header[14], header[15]]) != HEADER_SIZE as u32 {
        return Err(Error::Corrupt("header length"));
    }
    if header[40..92].iter().any(|b| *b != 0) {
        return Err(Error::Corrupt("header reserved bytes"));
    }
    let stored = u32::from_le_bytes([header[92], header[93], header[94], header[95]]);
    if crc32(&header[0..92]) != stored {
        return Err(Error::Corrupt("header checksum"));
    }
    let generation = u64::from_le_bytes(header[16..24].try_into().expect("16..24"));
    let batches = u64::from_le_bytes(header[24..32].try_into().expect("24..32"));
    let last_mutation = u64::from_le_bytes(header[32..40].try_into().expect("32..40"));
    Ok((generation, batches, last_mutation))
}

fn encode_header(generation: u64, batches: u64, last_mutation: u64) -> [u8; HEADER_SIZE] {
    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    header[16..24].copy_from_slice(&generation.to_le_bytes());
    header[24..32].copy_from_slice(&batches.to_le_bytes());
    header[32..40].copy_from_slice(&last_mutation.to_le_bytes());
    let crc = crc32(&header[0..92]);
    header[92..96].copy_from_slice(&crc.to_le_bytes());
    header
}

fn decode_batch(bytes: &[u8]) -> Result<DecodedBatch> {
    if bytes.len() < 5 + 4 {
        return Err(Error::Corrupt("batch too short"));
    }
    if bytes[0] != BATCH_TAG {
        return Err(Error::Corrupt("batch tag"));
    }
    let payload_len = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
    if bytes.len() != 5 + payload_len + 4 {
        return Err(Error::Corrupt("batch length"));
    }
    let payload = &bytes[5..5 + payload_len];
    let stored_crc = u32::from_le_bytes(bytes[5 + payload_len..].try_into().expect("crc"));
    if crc32(&bytes[..5 + payload_len]) != stored_crc {
        return Err(Error::Corrupt("batch checksum"));
    }
    if payload.len() < 8 + 8 + 56 + 4 {
        return Err(Error::Corrupt("batch payload"));
    }
    let mut at = 0usize;
    let generation = u64::from_le_bytes(payload[at..at + 8].try_into().expect("gen"));
    at += 8;
    let now = u64::from_le_bytes(payload[at..at + 8].try_into().expect("now"));
    at += 8;
    let mut fields = [0u64; 7];
    for field in &mut fields {
        *field = u64::from_le_bytes(payload[at..at + 8].try_into().expect("stat"));
        at += 8;
    }
    let stats = Stats {
        explicit_stores: fields[0],
        reviews: fields[1],
        consolidations: fields[2],
        forgets: fields[3],
        practices: fields[4],
        primes: fields[5],
        trials: fields[6],
    };
    let entry_count = u32::from_le_bytes(payload[at..at + 4].try_into().expect("count")) as usize;
    at += 4;
    if entry_count > payload.len() {
        return Err(Error::Corrupt("batch entry count"));
    }
    let mut entries = Vec::with_capacity(entry_count);
    let mut prev_order: Option<(u8, Vec<u8>)> = None;
    for _ in 0..entry_count {
        let entry = decode_entry(payload, &mut at, now)?;
        let order = entry.order();
        if let Some(prev) = &prev_order {
            if order <= (prev.0, prev.1.as_slice()) {
                return Err(Error::Corrupt("noncanonical batch order"));
            }
        }
        prev_order = Some((order.0, order.1.to_vec()));
        entries.push(entry);
    }
    if at != payload.len() {
        return Err(Error::Corrupt("batch trailing bytes"));
    }
    Ok(DecodedBatch {
        generation,
        now,
        stats,
        entries,
    })
}

fn encode_batch(generation: u64, now: u64, stats: Stats, entries: &[Entry]) -> Result<Vec<u8>> {
    let mut payload = Vec::with_capacity(76 + entries.len() * 64);
    payload.extend_from_slice(&generation.to_le_bytes());
    payload.extend_from_slice(&now.to_le_bytes());
    payload.extend_from_slice(&stats.explicit_stores.to_le_bytes());
    payload.extend_from_slice(&stats.reviews.to_le_bytes());
    payload.extend_from_slice(&stats.consolidations.to_le_bytes());
    payload.extend_from_slice(&stats.forgets.to_le_bytes());
    payload.extend_from_slice(&stats.practices.to_le_bytes());
    payload.extend_from_slice(&stats.primes.to_le_bytes());
    payload.extend_from_slice(&stats.trials.to_le_bytes());
    payload.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        encode_entry(&mut payload, entry);
    }
    if payload.len() > MAX_BATCH {
        return Err(Error::Invalid("transaction diff exceeds batch bound"));
    }
    let mut bytes = Vec::with_capacity(9 + payload.len());
    bytes.push(BATCH_TAG);
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&payload);
    let crc = crc32(&bytes);
    bytes.extend_from_slice(&crc.to_le_bytes());
    Ok(bytes)
}

fn encoded_entry_len(entry: &Entry) -> usize {
    match entry {
        Entry::UpsertExplicit(_, r) => {
            1 + 2 + usize::from(r.key.len) + 2 + usize::from(r.value.len) + 8 * 3 + 1
        }
        Entry::UpsertProcedural(r) => 1 + 2 + usize::from(r.key.len) + 8 * 3,
        Entry::UpsertPriming(r) => 1 + 2 + usize::from(r.key.len) + 8 * 3,
        Entry::UpsertConditioning(r) => 1 + 2 + usize::from(r.key.len) + 8 * 4,
        Entry::DeleteExplicit(_, k)
        | Entry::DeleteProcedural(k)
        | Entry::DeletePriming(k)
        | Entry::DeleteConditioning(k) => 1 + 2 + usize::from(k.len),
    }
}

fn encode_entry(out: &mut Vec<u8>, entry: &Entry) {
    let write_key = |out: &mut Vec<u8>, k: &crate::Key| {
        out.extend_from_slice(&(k.len).to_le_bytes());
        out.extend_from_slice(k.bytes());
    };
    match entry {
        Entry::UpsertExplicit(kind, r) => {
            out.push(if matches!(kind, Kind::Episodic) {
                TAG_EPI_UPSERT
            } else {
                TAG_SEM_UPSERT
            });
            write_key(out, &r.key);
            out.extend_from_slice(&(r.value.len).to_le_bytes());
            out.extend_from_slice(r.value.bytes());
            out.extend_from_slice(&r.created.to_le_bytes());
            out.extend_from_slice(&r.last_review.to_le_bytes());
            out.extend_from_slice(&r.reviews.to_le_bytes());
            out.push(u8::from(r.consolidated));
        }
        Entry::UpsertProcedural(r) => {
            out.push(TAG_PRO_UPSERT);
            write_key(out, &r.key);
            out.extend_from_slice(&r.practices.to_le_bytes());
            out.extend_from_slice(&r.created.to_le_bytes());
            out.extend_from_slice(&r.last_practice.to_le_bytes());
        }
        Entry::UpsertPriming(r) => {
            out.push(TAG_PRI_UPSERT);
            write_key(out, &r.key);
            out.extend_from_slice(&r.exposures.to_le_bytes());
            out.extend_from_slice(&r.created.to_le_bytes());
            out.extend_from_slice(&r.last_prime.to_le_bytes());
        }
        Entry::UpsertConditioning(r) => {
            out.push(TAG_CON_UPSERT);
            write_key(out, &r.key);
            out.extend_from_slice(&r.strength.to_bits().to_le_bytes());
            out.extend_from_slice(&r.trials.to_le_bytes());
            out.extend_from_slice(&r.created.to_le_bytes());
            out.extend_from_slice(&r.last_trial.to_le_bytes());
        }
        Entry::DeleteExplicit(kind, k) => {
            out.push(if matches!(kind, Kind::Episodic) {
                TAG_EPI_DELETE
            } else {
                TAG_SEM_DELETE
            });
            write_key(out, k);
        }
        Entry::DeleteProcedural(k) => {
            out.push(TAG_PRO_DELETE);
            write_key(out, k);
        }
        Entry::DeletePriming(k) => {
            out.push(TAG_PRI_DELETE);
            write_key(out, k);
        }
        Entry::DeleteConditioning(k) => {
            out.push(TAG_CON_DELETE);
            write_key(out, k);
        }
    }
}

fn decode_entry(payload: &[u8], at: &mut usize, now: u64) -> Result<Entry> {
    let tag = *payload.get(*at).ok_or(Error::Corrupt("entry tag"))?;
    *at += 1;
    let read_key = |payload: &[u8], at: &mut usize| -> Result<crate::Key> {
        if *at + 2 > payload.len() {
            return Err(Error::Corrupt("entry key length"));
        }
        let len = u16::from_le_bytes([payload[*at], payload[*at + 1]]) as usize;
        *at += 2;
        if len == 0 || len > KEY_BYTES || *at + len > payload.len() {
            return Err(Error::Corrupt("entry key"));
        }
        let key = crate::Key::new(&payload[*at..*at + len])?;
        *at += len;
        Ok(key)
    };
    let read_u64 = |payload: &[u8], at: &mut usize| -> Result<u64> {
        if *at + 8 > payload.len() {
            return Err(Error::Corrupt("entry field"));
        }
        let v = u64::from_le_bytes(payload[*at..*at + 8].try_into().expect("u64"));
        *at += 8;
        Ok(v)
    };
    match tag {
        TAG_EPI_UPSERT | TAG_SEM_UPSERT => {
            let kind = if tag == TAG_EPI_UPSERT {
                Kind::Episodic
            } else {
                Kind::Semantic
            };
            let key = read_key(payload, at)?;
            if *at + 2 > payload.len() {
                return Err(Error::Corrupt("entry value length"));
            }
            let vlen = u16::from_le_bytes([payload[*at], payload[*at + 1]]) as usize;
            *at += 2;
            if vlen > VALUE_BYTES || *at + vlen > payload.len() {
                return Err(Error::Corrupt("entry value"));
            }
            let value = crate::Value::new(&payload[*at..*at + vlen])?;
            *at += vlen;
            let created = read_u64(payload, at)?;
            let last_review = read_u64(payload, at)?;
            let reviews = read_u64(payload, at)?;
            if *at >= payload.len() {
                return Err(Error::Corrupt("entry flag"));
            }
            let flag = payload[*at];
            *at += 1;
            if flag > 1 {
                return Err(Error::Corrupt("entry flag value"));
            }
            let consolidated = flag == 1;
            if created > last_review || last_review > now {
                return Err(Error::Corrupt("record clock field"));
            }
            if reviews == 0 && last_review != created {
                return Err(Error::Corrupt("unreviewed record history"));
            }
            Ok(Entry::UpsertExplicit(
                kind,
                crate::ExplicitRecord {
                    key,
                    value,
                    created,
                    last_review,
                    reviews,
                    consolidated,
                },
            ))
        }
        TAG_PRO_UPSERT => {
            let key = read_key(payload, at)?;
            let practices = read_u64(payload, at)?;
            let created = read_u64(payload, at)?;
            let last_practice = read_u64(payload, at)?;
            if practices == 0 || created > last_practice || last_practice > now {
                return Err(Error::Corrupt("procedural record"));
            }
            Ok(Entry::UpsertProcedural(crate::ProcedureRecord {
                key,
                practices,
                created,
                last_practice,
            }))
        }
        TAG_PRI_UPSERT => {
            let key = read_key(payload, at)?;
            let exposures = read_u64(payload, at)?;
            let created = read_u64(payload, at)?;
            let last_prime = read_u64(payload, at)?;
            if exposures == 0 || created > last_prime || last_prime > now {
                return Err(Error::Corrupt("priming record"));
            }
            Ok(Entry::UpsertPriming(crate::PrimingRecord {
                key,
                exposures,
                created,
                last_prime,
            }))
        }
        TAG_CON_UPSERT => {
            let key = read_key(payload, at)?;
            let bits = read_u64(payload, at)?;
            let strength = f64::from_bits(bits);
            if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                return Err(Error::Corrupt("conditioning strength"));
            }
            let trials = read_u64(payload, at)?;
            let created = read_u64(payload, at)?;
            let last_trial = read_u64(payload, at)?;
            if trials == 0 || created > last_trial || last_trial > now {
                return Err(Error::Corrupt("conditioning record"));
            }
            Ok(Entry::UpsertConditioning(crate::ConditioningRecord {
                key,
                strength,
                trials,
                created,
                last_trial,
            }))
        }
        TAG_EPI_DELETE | TAG_SEM_DELETE => {
            let key = read_key(payload, at)?;
            let kind = if tag == TAG_EPI_DELETE {
                Kind::Episodic
            } else {
                Kind::Semantic
            };
            Ok(Entry::DeleteExplicit(kind, key))
        }
        TAG_PRO_DELETE | TAG_PRI_DELETE | TAG_CON_DELETE => {
            let key = read_key(payload, at)?;
            Ok(match tag {
                TAG_PRO_DELETE => Entry::DeleteProcedural(key),
                TAG_PRI_DELETE => Entry::DeletePriming(key),
                _ => Entry::DeleteConditioning(key),
            })
        }
        _ => Err(Error::Corrupt("entry tag")),
    }
}

/// Whether telemetry never decreases (saturating counters only grow).
fn stats_grew(old: &Stats, new: &Stats) -> bool {
    new.explicit_stores >= old.explicit_stores
        && new.reviews >= old.reviews
        && new.consolidations >= old.consolidations
        && new.forgets >= old.forgets
        && new.practices >= old.practices
        && new.primes >= old.primes
        && new.trials >= old.trials
}

/// Publish-time semantic gate between committed and candidate memory.
fn validate_transition(old: &Memory, new: &Memory) -> Result<()> {
    if new.now < old.now {
        return Err(Error::Invalid("transaction rewinds memory lineage"));
    }
    if !stats_grew(&old.stats, &new.stats) {
        return Err(Error::Invalid("transaction decreases telemetry"));
    }
    let silent_replace = !new.cleared
        && new.journal.as_ref().map(|j| j.is_empty()).unwrap_or(false)
        && !new.stores_equal(old);
    if silent_replace {
        return Err(Error::Invalid(
            "transaction replaced memory without journal",
        ));
    }
    Ok(())
}

/// CRC-32/IEEE (poly 0xEDB88320), table-driven.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        table
    });
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = table[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn header_roundtrip_and_rejects() {
        let header = encode_header(7, 3, 123);
        assert_eq!(decode_header(&header).unwrap(), (7, 3, 123));
        let mut bad = header;
        bad[5] ^= 0x40;
        assert!(decode_header(&bad).is_err());
        let mut bad_crc = header;
        bad_crc[95] ^= 0x80;
        assert!(decode_header(&bad_crc).is_err());
        assert!(decode_header(&[0u8; 96]).is_err());
    }

    #[test]
    fn batch_roundtrip_all_entry_kinds() {
        let key = crate::Key::new(b"k1").unwrap();
        let entries = vec![
            // Canonical order: (branch, key) strictly increasing.
            Entry::DeleteExplicit(Kind::Episodic, crate::Key::new(b"k0").unwrap()),
            Entry::UpsertExplicit(
                Kind::Episodic,
                crate::ExplicitRecord {
                    key,
                    value: crate::Value::new(b"hello").unwrap(),
                    created: 10,
                    last_review: 20,
                    reviews: 2,
                    consolidated: true,
                },
            ),
            Entry::UpsertExplicit(
                Kind::Semantic,
                crate::ExplicitRecord {
                    key: crate::Key::new(b"k2").unwrap(),
                    value: crate::Value::new(b"").unwrap(),
                    created: 1,
                    last_review: 1,
                    reviews: 0,
                    consolidated: false,
                },
            ),
            Entry::UpsertProcedural(crate::ProcedureRecord {
                key: crate::Key::new(b"k3").unwrap(),
                practices: 7,
                created: 5,
                last_practice: 9,
            }),
            Entry::DeleteProcedural(crate::Key::new(b"k6").unwrap()),
            Entry::UpsertPriming(crate::PrimingRecord {
                key: crate::Key::new(b"k4").unwrap(),
                exposures: 3,
                created: 4,
                last_prime: 8,
            }),
            Entry::UpsertConditioning(crate::ConditioningRecord {
                key: crate::Key::new(b"k5").unwrap(),
                strength: 0.5,
                trials: 4,
                created: 2,
                last_trial: 6,
            }),
        ];
        let bytes = encode_batch(11, 30, Stats::default(), &entries).unwrap();
        let decoded = decode_batch(&bytes).unwrap();
        assert_eq!(decoded.generation, 11);
        assert_eq!(decoded.now, 30);
        assert_eq!(decoded.entries, entries);
    }

    #[test]
    fn batch_detects_bitflip_and_order_violation() {
        let entries = vec![Entry::UpsertProcedural(crate::ProcedureRecord {
            key: crate::Key::new(b"k").unwrap(),
            practices: 1,
            created: 0,
            last_practice: 1,
        })];
        let bytes = encode_batch(1, 5, Stats::default(), &entries).unwrap();
        let mut flipped = bytes.clone();
        let last = flipped.len() - 3;
        flipped[last] ^= 0x10;
        assert!(decode_batch(&flipped).is_err());
        // Noncanonical order: descending keys.
        let bad = vec![
            Entry::UpsertProcedural(crate::ProcedureRecord {
                key: crate::Key::new(b"z").unwrap(),
                practices: 1,
                created: 0,
                last_practice: 1,
            }),
            Entry::UpsertProcedural(crate::ProcedureRecord {
                key: crate::Key::new(b"a").unwrap(),
                practices: 1,
                created: 0,
                last_practice: 1,
            }),
        ];
        let bytes = encode_batch(1, 5, Stats::default(), &bad).unwrap();
        assert!(decode_batch(&bytes).is_err());
    }

    /// Inject torn and complete-but-uncertain writes at every prefix length.
    #[test]
    fn torn_and_uncertain_commits_recover() {
        let bytes = encode_batch(
            1,
            3,
            Stats::default(),
            &[Entry::UpsertProcedural(crate::ProcedureRecord {
                key: crate::Key::new(b"skill").unwrap(),
                practices: 1,
                created: 0,
                last_practice: 3,
            })],
        )
        .expect("small batch");
        for written in [0usize, 1, 7, 40, bytes.len() - 1, bytes.len()] {
            let path = std::env::temp_dir()
                .join(format!("ltm-fault-{}-{written}.ltm", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let mut s = Store::create(&path).unwrap();
            s.fail_after = Some(written);
            let result = s.transaction(|m| {
                m.practice(crate::Key::new(b"skill").unwrap(), 3)?;
                Ok(())
            });
            if written < bytes.len() {
                assert!(result.is_err(), "written={written}");
                assert!(s.memory().procedural_len() == 0, "RAM unchanged on error");
                assert!(matches!(s.transaction(|_| Ok(())), Err(Error::Poisoned)));
            } else {
                // Complete bytes hit the disk before the injected failure:
                // the commit is durable, only the handle is uncertain.
                assert!(result.is_err());
                assert!(matches!(s.transaction(|_| Ok(())), Err(Error::Poisoned)));
            }
            drop(s);
            let recovered = Store::open(&path).unwrap();
            assert_eq!(
                recovered.memory().procedural_len(),
                usize::from(written == bytes.len()),
                "written={written}"
            );
            assert_eq!(
                recovered.recovery().generation,
                u64::from(written == bytes.len())
            );
            if written > 0 && written < bytes.len() {
                assert!(recovered.recovery().degraded, "written={written}");
            }
            drop(recovered);
            std::fs::remove_file(path).unwrap();
        }
    }
}
