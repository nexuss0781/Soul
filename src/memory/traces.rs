//! Optional `TraceStore` — raw sensory payloads for replay (`LTR1`, memory spec §9.3).
//!
//! Disabled by default. When enabled, every `sense` call mirrors its raw payload
//! here so a trace id can still be resolved after the volatile sensory buffer has
//! decayed or been evicted. The store is a bounded ring log: old records are
//! dropped when capacity is reached, and the file is rewritten atomically on
//! commit. It never owns a lesson's episodic data.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use super::episodes::RecoveryReport;
use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the trace log.
pub const TRACES_MAGIC: [u8; 4] = *b"LTR1";
/// Version this build writes and reads.
pub const TRACES_VERSION: u16 = 1;
/// Header length: magic 4 + version 2 + flags 2 + times 16 + records 8 +
/// payload length 8 + generation 8 + checksum 8.
pub const HEADER_LEN: usize = 56;
/// Default ring capacity in records.
pub const DEFAULT_CAPACITY: usize = 256;
/// Maximum payload bytes of one trace.
pub const MAX_PAYLOAD: usize = 4096;

/// One raw sensory trace.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceRecord {
    /// The sensory registration id (`RegistrationReport::id`).
    pub trace_id: u64,
    /// Modality code: 0 iconic, 1 echoic, 2 haptic.
    pub modality: u16,
    /// Producer-defined encoding tag.
    pub kind: u16,
    /// Registration instant, nanoseconds.
    pub onset_ns: u64,
    /// The encoded percept.
    pub payload: Vec<u8>,
}

impl TraceRecord {
    fn encode(&self) -> MemoryResult<Vec<u8>> {
        if self.payload.len() > MAX_PAYLOAD {
            return Err(MemoryError::Limit {
                what: "trace payload",
                limit: MAX_PAYLOAD,
                found: self.payload.len(),
            });
        }
        let mut bytes = Vec::with_capacity(24 + self.payload.len());
        bytes.extend_from_slice(&self.trace_id.to_be_bytes());
        bytes.extend_from_slice(&self.modality.to_be_bytes());
        bytes.extend_from_slice(&self.kind.to_be_bytes());
        bytes.extend_from_slice(&self.onset_ns.to_be_bytes());
        bytes.extend_from_slice(&(self.payload.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&self.payload);
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        if bytes.len() < 24 {
            return Err(MemoryError::corrupt(
                "traces",
                "record shorter than its header",
            ));
        }
        let read_u64 = |start: usize| -> u64 {
            let mut array = [0u8; 8];
            array.copy_from_slice(&bytes[start..start + 8]);
            u64::from_be_bytes(array)
        };
        let payload_len = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        if bytes.len() != 24 + payload_len {
            return Err(MemoryError::corrupt(
                "traces",
                format!(
                    "record declares {payload_len} payload bytes but carries {}",
                    bytes.len() - 24
                ),
            ));
        }
        Ok(Self {
            trace_id: read_u64(0),
            modality: u16::from_be_bytes([bytes[8], bytes[9]]),
            kind: u16::from_be_bytes([bytes[10], bytes[11]]),
            onset_ns: read_u64(12),
            payload: bytes[24..].to_vec(),
        })
    }
}

/// A bounded, optionally persistent ring of raw sensory traces.
#[derive(Debug)]
pub struct TraceStore {
    path: Option<std::path::PathBuf>,
    capacity: usize,
    records: VecDeque<TraceRecord>,
    dirty: bool,
    recovery: RecoveryReport,
}

impl TraceStore {
    /// An in-memory ring with the default capacity.
    pub fn volatile(capacity: usize) -> Self {
        Self {
            path: None,
            capacity: capacity.max(1),
            records: VecDeque::new(),
            dirty: false,
            recovery: RecoveryReport::default(),
        }
    }

    /// Opens (or creates) the trace log at `path`.
    ///
    /// A truncated *final* record is repaired by dropping it and rewriting the
    /// file atomically to the valid prefix (corrected header length/checksum),
    /// mirroring the `LEP1` episode-store recovery. Corruption that is not a
    /// torn tail (bad magic/version, checksum mismatch over a complete-length
    /// payload, or corrupt framing in a non-final record) fails closed.
    pub fn open(path: &Path, capacity: usize) -> MemoryResult<(Self, RecoveryReport)> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|source| MemoryError::io("creating trace directory", source))?;
        }
        let mut store = Self::volatile(capacity);
        store.path = Some(path.to_path_buf());
        if !path
            .try_exists()
            .map_err(|source| MemoryError::io("probing trace store", source))?
        {
            store.commit(0)?;
            return Ok((store, RecoveryReport::default()));
        }
        let bytes =
            fs::read(path).map_err(|source| MemoryError::io("reading trace store", source))?;
        let report = store.recover(&bytes)?;
        store.recovery = report;
        if report.repaired() {
            // Rewrite atomically to the valid prefix so a second open sees a
            // clean file with no stale tail bytes.
            store.commit(0)?;
        }
        Ok((store, report))
    }

    /// What opening the store recovered.
    pub const fn recovery(&self) -> RecoveryReport {
        self.recovery
    }

    /// Bytes dropped from a truncated final record during the last open.
    pub const fn recovered_bytes(&self) -> u64 {
        self.recovery.truncated_bytes
    }

    fn recover(&mut self, bytes: &[u8]) -> MemoryResult<RecoveryReport> {
        if bytes.len() < HEADER_LEN {
            return Err(MemoryError::corrupt(
                "traces",
                format!(
                    "file is {} bytes, shorter than the {} byte header",
                    bytes.len(),
                    HEADER_LEN
                ),
            ));
        }
        let magic = &bytes[..4];
        if magic != TRACES_MAGIC {
            return Err(MemoryError::corrupt(
                "traces",
                format!("bad magic {magic:02x?}, expected LTR1"),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != TRACES_VERSION {
            return Err(MemoryError::Version {
                store: "traces",
                found: version,
                supported: TRACES_VERSION,
            });
        }
        let read_u64 = |start: usize| -> u64 {
            let mut array = [0u8; 8];
            array.copy_from_slice(&bytes[start..start + 8]);
            u64::from_be_bytes(array)
        };
        let declared_payload_len = read_u64(32) as usize;
        let declared_checksum = read_u64(48);
        let declared_records = read_u64(24) as usize;

        let mut report = RecoveryReport::default();
        let payload = &bytes[HEADER_LEN..];
        let mut at = 0usize;
        while at < payload.len() {
            let remaining = payload.len() - at;
            if remaining < 24 {
                // Incomplete record header at the tail.
                report.truncated_bytes = remaining as u64;
                break;
            }
            let len = u32::from_be_bytes([
                payload[at + 20],
                payload[at + 21],
                payload[at + 22],
                payload[at + 23],
            ]) as usize;
            let end = at + 24 + len;
            if end > payload.len() {
                // Incomplete record payload at the tail.
                report.truncated_bytes = remaining as u64;
                break;
            }
            match TraceRecord::decode(&payload[at..end]) {
                Ok(record) => {
                    self.records.push_back(record);
                    at = end;
                }
                Err(error) => {
                    if end == payload.len() {
                        // Garbled final record reaching EOF: treat as a torn tail.
                        report.truncated_bytes = remaining as u64;
                        break;
                    }
                    return Err(MemoryError::corrupt(
                        "traces",
                        format!("record starting at payload offset {at} is invalid: {error}"),
                    ));
                }
            }
        }

        if report.truncated_bytes == 0 {
            let actual_checksum = fnv1a64(&bytes[HEADER_LEN..HEADER_LEN + at]);
            if bytes.len() != HEADER_LEN + declared_payload_len || declared_payload_len != at {
                return Err(MemoryError::corrupt(
                    "traces",
                    "payload length does not match the header",
                ));
            }
            if actual_checksum != declared_checksum {
                return Err(MemoryError::corrupt(
                    "traces",
                    format!(
                        "payload checksum {} does not match header {}",
                        checksum_hex(actual_checksum),
                        checksum_hex(declared_checksum)
                    ),
                ));
            }
            if declared_records != self.records.len() {
                return Err(MemoryError::corrupt(
                    "traces",
                    format!(
                        "header record count {declared_records} does not match parsed {}",
                        self.records.len()
                    ),
                ));
            }
        } else {
            // A truncation was detected. Only a non-complete-length file can be a
            // torn tail; a complete-length file with any parsing failure is
            // corruption (the checksum/length check must still fail closed).
            if bytes.len() == HEADER_LEN + declared_payload_len {
                let actual_checksum =
                    fnv1a64(&bytes[HEADER_LEN..HEADER_LEN + declared_payload_len]);
                if actual_checksum != declared_checksum {
                    return Err(MemoryError::corrupt(
                        "traces",
                        format!(
                            "payload checksum {} does not match header {}",
                            checksum_hex(actual_checksum),
                            checksum_hex(declared_checksum)
                        ),
                    ));
                }
                return Err(MemoryError::corrupt(
                    "traces",
                    "record framing is corrupt in a complete-length payload",
                ));
            }
            report.header_rebuilt = true;
        }

        report.records = self.records.len();
        while self.records.len() > self.capacity {
            self.records.pop_front();
        }
        Ok(report)
    }

    /// Whether the store persists to disk.
    pub const fn is_persistent(&self) -> bool {
        self.path.is_some()
    }

    /// The file this store owns, when persistent.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Records currently held.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no record is held.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Ring capacity.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Adds one trace, dropping the oldest when the ring is full.
    pub fn record(&mut self, trace: TraceRecord) -> MemoryResult<()> {
        trace.encode()?;
        if self.records.len() == self.capacity {
            self.records.pop_front();
        }
        self.records.push_back(trace);
        self.dirty = true;
        Ok(())
    }

    /// Resolves one trace id.
    pub fn get(&self, trace_id: u64) -> Option<&TraceRecord> {
        self.records
            .iter()
            .rev()
            .find(|record| record.trace_id == trace_id)
    }

    /// All records, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &TraceRecord> {
        self.records.iter()
    }

    /// FNV-1a 64 of the payload region, lowercase hex.
    pub fn checksum_hex(&self) -> String {
        checksum_hex(fnv1a64(&self.payload()))
    }

    /// Bytes the store occupies on disk (header included) when persistent.
    pub fn bytes_on_disk(&self) -> u64 {
        HEADER_LEN as u64 + self.payload().len() as u64
    }

    /// Rewrites the file atomically. A no-op for a volatile store.
    pub fn commit(&mut self, _now_ns: u64) -> MemoryResult<()> {
        let Some(path) = self.path.clone() else {
            self.dirty = false;
            return Ok(());
        };
        let payload = self.payload();
        let mut bytes = Vec::with_capacity(HEADER_LEN + payload.len());
        bytes.extend_from_slice(&TRACES_MAGIC);
        bytes.extend_from_slice(&TRACES_VERSION.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&(self.records.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&fnv1a64(&payload).to_be_bytes());
        bytes.extend_from_slice(&payload);
        write_atomic(&path, &bytes)?;
        self.dirty = false;
        Ok(())
    }

    /// Whether there are unsaved changes.
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    fn payload(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        for record in &self.records {
            if let Ok(bytes) = record.encode() {
                payload.extend_from_slice(&bytes);
            }
        }
        payload
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(id: u64) -> TraceRecord {
        TraceRecord {
            trace_id: id,
            modality: 2,
            kind: 1,
            onset_ns: id * 1_000_000_000,
            payload: if id.is_multiple_of(2) {
                b"good".to_vec()
            } else {
                b"bad".to_vec()
            },
        }
    }

    #[test]
    fn ring_drops_the_oldest() {
        let mut store = TraceStore::volatile(2);
        for id in 1..=3 {
            store.record(trace(id)).unwrap();
        }
        assert_eq!(store.len(), 2);
        assert!(store.get(1).is_none());
        assert_eq!(store.get(3).unwrap().payload, b"bad");
    }

    #[test]
    fn trace_store_reopens() {
        let dir = std::env::temp_dir().join(format!("soul-traces-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("traces.ltr");
        {
            let (mut store, report) = TraceStore::open(&path, 8).unwrap();
            assert_eq!(report.records, 0);
            assert_eq!(store.recovered_bytes(), 0);
            store.record(trace(7)).unwrap();
            store.commit(0).unwrap();
        }
        let (store, report) = TraceStore::open(&path, 8).unwrap();
        assert_eq!(report.records, 1);
        assert!(!report.repaired());
        assert_eq!(store.recovered_bytes(), 0);
        assert_eq!(store.len(), 1);
        assert_eq!(store.get(7).unwrap().payload, b"bad");
        assert_eq!(store.get(7).unwrap().modality, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_trace_store_fails_closed() {
        let dir = std::env::temp_dir().join(format!("soul-traces-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("traces.ltr");
        fs::write(&path, b"XXXX").unwrap();
        assert!(TraceStore::open(&path, 8).is_err());
        let mut bytes = vec![b'L', b'T', b'R', b'1'];
        bytes.extend_from_slice(&2u16.to_be_bytes());
        bytes.resize(HEADER_LEN, 0);
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            TraceStore::open(&path, 8),
            Err(MemoryError::Version { found: 2, .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn payload_limit_is_enforced() {
        let mut store = TraceStore::volatile(4);
        let mut trace = trace(1);
        trace.payload = vec![0; MAX_PAYLOAD + 1];
        assert!(matches!(
            store.record(trace),
            Err(MemoryError::Limit { .. })
        ));
    }

    #[test]
    fn torn_tail_is_repaired_and_rewritten() {
        let dir = std::env::temp_dir().join(format!("soul-traces-torn-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("traces.ltr");
        {
            let (mut store, _) = TraceStore::open(&path, 8).unwrap();
            for id in 1..=3 {
                store.record(trace(id)).unwrap();
            }
            store.commit(0).unwrap();
        }
        let mut bytes = fs::read(&path).unwrap();
        let original_len = bytes.len();
        // Truncate inside the last record's payload.
        bytes.truncate(original_len - 2);
        fs::write(&path, &bytes).unwrap();

        let (recovered, report) = TraceStore::open(&path, 8).unwrap();
        assert!(report.repaired());
        assert_eq!(report.records, 2);
        assert!(recovered.recovered_bytes() > 0);
        assert_eq!(recovered.len(), 2);
        assert_eq!(recovered.get(1).unwrap().payload, b"bad");
        assert_eq!(recovered.get(2).unwrap().payload, b"good");
        assert!(recovered.get(3).is_none());

        // File was rewritten atomically to the valid prefix: a second open is clean.
        let (clean, report2) = TraceStore::open(&path, 8).unwrap();
        assert!(!report2.repaired());
        assert_eq!(report2.records, 2);
        assert_eq!(clean.recovered_bytes(), 0);
        assert_eq!(clean.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mid_record_corruption_fails_closed() {
        let dir =
            std::env::temp_dir().join(format!("soul-traces-midcorrupt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("traces.ltr");
        {
            let (mut store, _) = TraceStore::open(&path, 8).unwrap();
            for id in 1..=3 {
                store.record(trace(id)).unwrap();
            }
            store.commit(0).unwrap();
        }
        let mut bytes = fs::read(&path).unwrap();
        // Flip a byte inside the middle record's payload (not the tail).
        // Record 1: 24-byte header + 3-byte payload = 27 bytes.
        // Record 2 starts at HEADER_LEN + 27; its payload starts at +24.
        let mid_payload = HEADER_LEN + 27 + 24;
        assert!(mid_payload < bytes.len() - 10);
        bytes[mid_payload] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            TraceStore::open(&path, 8),
            Err(MemoryError::Corrupt { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
