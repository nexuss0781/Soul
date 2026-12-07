use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::memory::MAX_CAPACITY;
use crate::{Chunk, Config, Decay, Error, Memory, Result, Stats};

const FILE_MAGIC: &[u8; 8] = b"STMEM001";
const BANK_MAGIC: &[u8; 8] = b"STMBANK1";
const FORMAT_VERSION: u32 = 1;
const FILE_HEADER_LEN: usize = 64;
const BANK_HEADER_LEN: usize = 128;
const SLOT_HEADER_LEN: usize = 64;
const BANK_CRC_LEN: usize = 4;
const NEG_ZERO_BITS: u64 = 0x8000_0000_0000_0000;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

pub(crate) fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Validation status of the non-selected bank during store open or verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankState {
    /// Inactive bank holds a valid older snapshot with this generation.
    Valid {
        /// Generation number of the older valid bank.
        generation: u64,
    },
    /// Inactive bank 1 is all zeros following initial `Store::create` (generation 1).
    UnusedZero,
    /// Inactive bank failed integrity or invariant checks (torn write or bit rot).
    Corrupt(&'static str),
}

/// Summary of `.stmem` bank selection and integrity checks on open or verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recovery {
    /// Selected active bank index (`0` or `1`).
    pub active_bank: u8,
    /// Monotonic commit generation of the selected active bank (`>= 1`).
    pub generation: u64,
    /// Whether recovery fell back past a corrupt or torn inactive bank.
    pub degraded: bool,
    /// Detailed status of the non-selected bank.
    pub inactive_state: BankState,
}

/// Crash-recoverable `.stmem` handle owning an exclusive file lock and an in-RAM [`Memory`].
///
/// Mutations to [`Store::memory_mut`] remain strictly in RAM until [`Store::commit`]
/// returns `Ok`. If [`Store::commit`] returns an I/O error, the handle becomes poisoned
/// and must be dropped and reopened before further commits.
#[derive(Debug)]
pub struct Store {
    file: File,
    memory: Memory,
    bank_size: usize,
    active_bank: u8,
    generation: u64,
    recovery: Recovery,
    poisoned: bool,
    #[cfg(test)]
    fail_next_commit_io: bool,
}

impl Store {
    /// Create and initialize a new `.stmem` file at `path` (fails if `path` already exists).
    ///
    /// Writes the immutable header, Bank 0 at generation 1 (empty), and zeroed Bank 1,
    /// then syncs the file and (on Unix) its parent directory.
    pub fn create<P: AsRef<Path>>(path: P, cfg: Config) -> Result<Self> {
        let path = path.as_ref();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        lock_exclusive(&file)?;

        let bank_size = compute_bank_size(cfg);
        let header = encode_file_header(cfg, bank_size);
        let memory = Memory::new(cfg);
        let bank0 = encode_bank(&memory, 1, bank_size);
        let bank1 = vec![0u8; bank_size];

        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.write_all(&bank0)?;
        file.write_all(&bank1)?;
        file.sync_all()?;
        sync_parent_dir(path)?;

        let recovery = Recovery {
            active_bank: 0,
            generation: 1,
            degraded: false,
            inactive_state: BankState::UnusedZero,
        };

        Ok(Self {
            file,
            memory,
            bank_size,
            active_bank: 0,
            generation: 1,
            recovery,
            poisoned: false,
            #[cfg(test)]
            fail_next_commit_io: false,
        })
    }

    /// Open an existing `.stmem` store with an exclusive advisory lock and recover
    /// the newest valid bank into RAM.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        lock_exclusive(&file)?;

        let (_, bank_size, recovery, memory) = read_and_recover(&mut file)?;
        Ok(Self {
            file,
            memory,
            bank_size,
            active_bank: recovery.active_bank,
            generation: recovery.generation,
            recovery,
            poisoned: false,
            #[cfg(test)]
            fail_next_commit_io: false,
        })
    }

    /// Read and verify an existing `.stmem` store under a shared lock without mutating it.
    pub fn verify_path<P: AsRef<Path>>(path: P) -> Result<(Config, Recovery, Memory)> {
        let mut file = OpenOptions::new().read(true).open(path.as_ref())?;
        lock_shared(&file)?;
        let (cfg, _, recovery, memory) = read_and_recover(&mut file)?;
        Ok((cfg, recovery, memory))
    }

    /// Shared reference to the in-RAM short-term memory state.
    pub const fn memory(&self) -> &Memory {
        &self.memory
    }

    /// Mutable reference to the in-RAM short-term memory state.
    ///
    /// Changes made here are not durable until [`Store::commit`] succeeds.
    pub fn memory_mut(&mut self) -> &mut Memory {
        &mut self.memory
    }

    /// Recovery report captured when this handle was created or opened, updated on commit.
    pub const fn recovery(&self) -> Recovery {
        self.recovery
    }

    /// Currently active durable bank (`0` or `1`).
    pub const fn active_bank(&self) -> u8 {
        self.active_bank
    }

    /// Latest known durable commit generation (`>= 1`).
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Fixed byte size of each on-disk bank.
    pub const fn bank_size(&self) -> usize {
        self.bank_size
    }

    /// Whether a prior commit failed with uncertain durable state.
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Write a complete checksummed snapshot of [`Store::memory`] to the inactive bank
    /// and call `sync_all()`. Returns the newly committed generation number.
    pub fn commit(&mut self) -> Result<u64> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let next_gen = self.generation.checked_add(1).ok_or(Error::Exhausted)?;
        let target_bank = 1 - self.active_bank;
        let bank_bytes = encode_bank(&self.memory, next_gen, self.bank_size);
        let offset = FILE_HEADER_LEN as u64 + u64::from(target_bank) * self.bank_size as u64;

        let io_res = self.write_and_sync_bank(offset, &bank_bytes);
        if let Err(err) = io_res {
            self.poisoned = true;
            return Err(Error::Io(err));
        }

        let prev_gen = self.generation;
        self.active_bank = target_bank;
        self.generation = next_gen;
        self.recovery = Recovery {
            active_bank: target_bank,
            generation: next_gen,
            degraded: false,
            inactive_state: BankState::Valid {
                generation: prev_gen,
            },
        };
        Ok(next_gen)
    }

    fn write_and_sync_bank(&mut self, offset: u64, bank_bytes: &[u8]) -> std::io::Result<()> {
        #[cfg(test)]
        if self.fail_next_commit_io {
            self.fail_next_commit_io = false;
            return Err(std::io::Error::other("simulated commit I/O failure"));
        }
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(bank_bytes)?;
        self.file.sync_all()
    }
}

fn lock_exclusive(file: &File) -> Result<()> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(TryLockError::WouldBlock) => Err(Error::Busy),
        Err(TryLockError::Error(e)) => Err(Error::Io(e)),
    }
}

fn lock_shared(file: &File) -> Result<()> {
    match file.try_lock_shared() {
        Ok(()) => Ok(()),
        Err(TryLockError::WouldBlock) => Err(Error::Busy),
        Err(TryLockError::Error(e)) => Err(Error::Io(e)),
    }
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dir = File::open(parent)?;
    dir.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> Result<()> {
    Ok(())
}

pub(crate) const fn compute_bank_size(cfg: Config) -> usize {
    BANK_HEADER_LEN + cfg.capacity * (SLOT_HEADER_LEN + cfg.max_bytes) + BANK_CRC_LEN
}

fn canonical_f64_bits(val: f64) -> u64 {
    if val == 0.0 {
        0
    } else {
        val.to_bits()
    }
}

fn decode_canonical_f64(bytes: &[u8]) -> Result<f64> {
    let bits = u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
    if bits == NEG_ZERO_BITS {
        return Err(Error::Corrupt("non-canonical negative zero coefficient"));
    }
    let val = f64::from_bits(bits);
    if !val.is_finite() || val < 0.0 {
        return Err(Error::Corrupt("invalid decay coefficient in header"));
    }
    Ok(val)
}

fn encode_file_header(cfg: Config, bank_size: usize) -> [u8; FILE_HEADER_LEN] {
    let mut buf = [0u8; FILE_HEADER_LEN];
    let (model, a, b) = cfg.decay.coefficients();
    buf[0..8].copy_from_slice(FILE_MAGIC);
    buf[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&(cfg.capacity as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(cfg.max_bytes as u32).to_le_bytes());
    buf[20..24].copy_from_slice(&(cfg.max_items as u32).to_le_bytes());
    buf[24..28].copy_from_slice(&model.to_le_bytes());
    // 28..32 reserved zero
    buf[32..40].copy_from_slice(&canonical_f64_bits(a).to_le_bytes());
    buf[40..48].copy_from_slice(&canonical_f64_bits(b).to_le_bytes());
    buf[48..56].copy_from_slice(&(bank_size as u64).to_le_bytes());
    // 56..60 reserved zero
    let crc = crc32_ieee(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn decode_file_header(buf: &[u8; FILE_HEADER_LEN]) -> Result<(Config, usize)> {
    if &buf[0..8] != FILE_MAGIC {
        return Err(Error::Corrupt("bad file magic"));
    }
    let stored_crc = u32::from_le_bytes(buf[60..64].try_into().expect("4 bytes"));
    if crc32_ieee(&buf[0..60]) != stored_crc {
        return Err(Error::Corrupt("file header checksum mismatch"));
    }
    let version = u32::from_le_bytes(buf[8..12].try_into().expect("4 bytes"));
    if version != FORMAT_VERSION {
        return Err(Error::Corrupt("unsupported format version"));
    }
    let reserved_a = u32::from_le_bytes(buf[28..32].try_into().expect("4 bytes"));
    let reserved_b = u32::from_le_bytes(buf[56..60].try_into().expect("4 bytes"));
    if reserved_a != 0 || reserved_b != 0 {
        return Err(Error::Corrupt("nonzero header reserved field"));
    }

    let capacity = u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes")) as usize;
    let max_bytes = u32::from_le_bytes(buf[16..20].try_into().expect("4 bytes")) as usize;
    let max_items = u32::from_le_bytes(buf[20..24].try_into().expect("4 bytes")) as usize;
    let model = u32::from_le_bytes(buf[24..28].try_into().expect("4 bytes"));
    let a = decode_canonical_f64(&buf[32..40])?;
    let b = decode_canonical_f64(&buf[40..48])?;

    let decay = match model {
        0 => {
            if b.to_bits() != 0 {
                return Err(Error::Corrupt(
                    "nonzero interference coefficient for Peterson",
                ));
            }
            Decay::Peterson { lambda: a }
        }
        1 => Decay::Combined { a, b },
        _ => return Err(Error::Corrupt("unknown decay model discriminant")),
    };

    let cfg = Config::new(capacity, max_bytes, max_items, decay)
        .map_err(|_| Error::Corrupt("header bounds violate configuration limits"))?;
    let expected_bank_size = compute_bank_size(cfg);
    let stored_bank_size = u64::from_le_bytes(buf[48..56].try_into().expect("8 bytes"));
    if stored_bank_size != expected_bank_size as u64 {
        return Err(Error::Corrupt("header bank size mismatch"));
    }
    Ok((cfg, expected_bank_size))
}

fn encode_bank(mem: &Memory, generation: u64, bank_size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; bank_size];
    buf[0..8].copy_from_slice(BANK_MAGIC);
    buf[8..16].copy_from_slice(&generation.to_le_bytes());
    buf[16..24].copy_from_slice(&mem.next_id.to_le_bytes());
    buf[24..32].copy_from_slice(&mem.total_exposures.to_le_bytes());
    buf[32..40].copy_from_slice(&mem.last_mutation_ns.to_le_bytes());
    buf[40..44].copy_from_slice(&(mem.len as u32).to_le_bytes());
    // 44..48 reserved zero
    buf[48..56].copy_from_slice(&mem.stats.admissions.to_le_bytes());
    buf[56..64].copy_from_slice(&mem.stats.evictions.to_le_bytes());
    buf[64..72].copy_from_slice(&mem.stats.dequeues.to_le_bytes());
    buf[72..80].copy_from_slice(&mem.stats.rehearsals.to_le_bytes());
    buf[80..88].copy_from_slice(&mem.stats.external_exposures.to_le_bytes());
    buf[88..96].copy_from_slice(&mem.stats.clears.to_le_bytes());
    // 96..128 reserved zero

    let stride = SLOT_HEADER_LEN + mem.cfg.max_bytes;
    for (idx, chunk) in mem.iter().enumerate() {
        let base = BANK_HEADER_LEN + idx * stride;
        let slot = &mut buf[base..base + stride];
        slot[0..8].copy_from_slice(&chunk.id.to_le_bytes());
        slot[8..16].copy_from_slice(&chunk.inserted.to_le_bytes());
        slot[16..24].copy_from_slice(&chunk.rehearsed.to_le_bytes());
        slot[24..32].copy_from_slice(&chunk.baseline.to_le_bytes());
        slot[32..48].copy_from_slice(&chunk.source.to_le_bytes());
        slot[48..52].copy_from_slice(&(chunk.count as u32).to_le_bytes());
        slot[52..56].copy_from_slice(&(chunk.data.len() as u32).to_le_bytes());
        // 56..64 reserved zero
        slot[SLOT_HEADER_LEN..SLOT_HEADER_LEN + chunk.data.len()].copy_from_slice(&chunk.data);
    }

    let crc_offset = bank_size - BANK_CRC_LEN;
    let crc = crc32_ieee(&buf[..crc_offset]);
    buf[crc_offset..].copy_from_slice(&crc.to_le_bytes());
    buf
}

enum ParsedBank {
    Valid {
        generation: u64,
        memory: Box<Memory>,
    },
    Zero,
    Invalid(&'static str),
}

fn all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn decode_bank(buf: &[u8], cfg: Config) -> ParsedBank {
    if all_zero(buf) {
        return ParsedBank::Zero;
    }
    let crc_offset = buf.len() - BANK_CRC_LEN;
    let stored_crc = u32::from_le_bytes(buf[crc_offset..].try_into().expect("4 bytes"));
    if crc32_ieee(&buf[..crc_offset]) != stored_crc {
        return ParsedBank::Invalid("bank checksum mismatch");
    }
    if &buf[0..8] != BANK_MAGIC {
        return ParsedBank::Invalid("bad bank magic");
    }
    let generation = u64::from_le_bytes(buf[8..16].try_into().expect("8 bytes"));
    let next_id = u64::from_le_bytes(buf[16..24].try_into().expect("8 bytes"));
    let total_exposures = u64::from_le_bytes(buf[24..32].try_into().expect("8 bytes"));
    let last_mutation_ns = u64::from_le_bytes(buf[32..40].try_into().expect("8 bytes"));
    let len = u32::from_le_bytes(buf[40..44].try_into().expect("4 bytes")) as usize;
    let reserved_hdr = u32::from_le_bytes(buf[44..48].try_into().expect("4 bytes"));

    if generation == 0 || next_id == 0 {
        return ParsedBank::Invalid("zero generation or next_id");
    }
    if len > cfg.capacity {
        return ParsedBank::Invalid("bank length exceeds capacity");
    }
    if reserved_hdr != 0 || !all_zero(&buf[96..128]) {
        return ParsedBank::Invalid("nonzero bank header reserved bytes");
    }

    let stats = Stats {
        admissions: u64::from_le_bytes(buf[48..56].try_into().expect("8 bytes")),
        evictions: u64::from_le_bytes(buf[56..64].try_into().expect("8 bytes")),
        dequeues: u64::from_le_bytes(buf[64..72].try_into().expect("8 bytes")),
        rehearsals: u64::from_le_bytes(buf[72..80].try_into().expect("8 bytes")),
        external_exposures: u64::from_le_bytes(buf[80..88].try_into().expect("8 bytes")),
        clears: u64::from_le_bytes(buf[88..96].try_into().expect("8 bytes")),
    };

    let stride = SLOT_HEADER_LEN + cfg.max_bytes;
    let mut slots: [Option<Chunk>; MAX_CAPACITY] = std::array::from_fn(|_| None);
    let mut prev_id = 0u64;
    let mut prev_inserted = 0u64;

    for (idx, dst_slot) in slots.iter_mut().enumerate().take(cfg.capacity) {
        let base = BANK_HEADER_LEN + idx * stride;
        let slot = &buf[base..base + stride];
        if idx >= len {
            if !all_zero(slot) {
                return ParsedBank::Invalid("nonzero unoccupied slot");
            }
            continue;
        }

        let id = u64::from_le_bytes(slot[0..8].try_into().expect("8 bytes"));
        let inserted = u64::from_le_bytes(slot[8..16].try_into().expect("8 bytes"));
        let rehearsed = u64::from_le_bytes(slot[16..24].try_into().expect("8 bytes"));
        let baseline = u64::from_le_bytes(slot[24..32].try_into().expect("8 bytes"));
        let source = u128::from_le_bytes(slot[32..48].try_into().expect("16 bytes"));
        let count = u32::from_le_bytes(slot[48..52].try_into().expect("4 bytes")) as usize;
        let encoded_len = u32::from_le_bytes(slot[52..56].try_into().expect("4 bytes")) as usize;

        if !all_zero(&slot[56..64]) {
            return ParsedBank::Invalid("nonzero slot reserved bytes");
        }
        if id == 0 || id <= prev_id || id >= next_id {
            return ParsedBank::Invalid("slot ID order or next_id invariant violated");
        }
        if idx > 0 && inserted < prev_inserted {
            return ParsedBank::Invalid("slot insertion timestamps regressed");
        }
        if inserted > rehearsed || rehearsed > last_mutation_ns {
            return ParsedBank::Invalid("slot timestamp ordering invariant violated");
        }
        if baseline > total_exposures {
            return ParsedBank::Invalid("slot baseline exceeds total exposures");
        }
        if count == 0 || count > cfg.max_items {
            return ParsedBank::Invalid("slot item count out of bounds");
        }
        if encoded_len < 4 || encoded_len > cfg.max_bytes {
            return ParsedBank::Invalid("slot encoded length out of bounds");
        }

        let payload_end = SLOT_HEADER_LEN + encoded_len;
        let payload = &slot[SLOT_HEADER_LEN..payload_end];
        if !all_zero(&slot[payload_end..]) {
            return ParsedBank::Invalid("nonzero trailing slot padding");
        }
        if !Chunk::valid_encoding(payload, count) {
            return ParsedBank::Invalid("corrupt raw item framing in slot");
        }

        prev_id = id;
        prev_inserted = inserted;
        *dst_slot = Some(Chunk {
            id,
            inserted,
            rehearsed,
            baseline,
            source,
            count,
            data: payload.to_vec().into_boxed_slice(),
        });
    }

    ParsedBank::Valid {
        generation,
        memory: Box::new(Memory {
            cfg,
            slots,
            head: 0,
            len,
            next_id,
            total_exposures,
            last_mutation_ns,
            stats,
        }),
    }
}

fn read_and_recover(file: &mut File) -> Result<(Config, usize, Recovery, Memory)> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(Error::Corrupt("path is not a regular file"));
    }
    if meta.len() < FILE_HEADER_LEN as u64 {
        return Err(Error::Corrupt("file shorter than 64-byte header"));
    }

    file.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; FILE_HEADER_LEN];
    file.read_exact(&mut hdr)?;
    let (cfg, bank_size) = decode_file_header(&hdr)?;

    let expected_len = FILE_HEADER_LEN as u64 + 2 * bank_size as u64;
    if meta.len() != expected_len {
        return Err(Error::Corrupt("exact file size mismatch"));
    }

    let mut raw0 = vec![0u8; bank_size];
    let mut raw1 = vec![0u8; bank_size];
    file.read_exact(&mut raw0)?;
    file.read_exact(&mut raw1)?;

    let b0 = decode_bank(&raw0, cfg);
    let b1 = decode_bank(&raw1, cfg);

    let (active_bank, generation, memory, degraded, inactive_state) = match (b0, b1) {
        (
            ParsedBank::Valid {
                generation: g0,
                memory: m0,
            },
            ParsedBank::Valid {
                generation: g1,
                memory: m1,
            },
        ) => {
            if g0 == g1 {
                return Err(Error::Corrupt("both banks valid with identical generation"));
            } else if g0 > g1 {
                (0, g0, *m0, false, BankState::Valid { generation: g1 })
            } else {
                (1, g1, *m1, false, BankState::Valid { generation: g0 })
            }
        }
        (ParsedBank::Valid { generation, memory }, ParsedBank::Zero) => {
            if generation == 1 {
                (0, 1, *memory, false, BankState::UnusedZero)
            } else {
                (
                    0,
                    generation,
                    *memory,
                    true,
                    BankState::Corrupt("unexpected zero bank after generation 1"),
                )
            }
        }
        (ParsedBank::Zero, ParsedBank::Valid { generation, memory }) => (
            1,
            generation,
            *memory,
            true,
            BankState::Corrupt("unexpected zero bank 0"),
        ),
        (ParsedBank::Valid { generation, memory }, ParsedBank::Invalid(reason)) => {
            (0, generation, *memory, true, BankState::Corrupt(reason))
        }
        (ParsedBank::Invalid(reason), ParsedBank::Valid { generation, memory }) => {
            (1, generation, *memory, true, BankState::Corrupt(reason))
        }
        _ => return Err(Error::Corrupt("no valid bank available for recovery")),
    };

    let recovery = Recovery {
        active_bank,
        generation,
        degraded,
        inactive_state,
    };
    Ok((cfg, bank_size, recovery, memory))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee_crc32_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn commit_io_error_poisons_handle_until_reopen() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("stm-poison-{}.stmem", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let mut store = Store::create(&path, Config::core()).unwrap();
        store
            .memory_mut()
            .enqueue_single(b"item-1", 7, 100)
            .unwrap();
        assert_eq!(store.commit().unwrap(), 2);

        store
            .memory_mut()
            .enqueue_single(b"uncommitted", 8, 200)
            .unwrap();
        store.fail_next_commit_io = true;
        assert!(matches!(store.commit(), Err(Error::Io(_))));
        assert!(store.is_poisoned());
        assert!(matches!(store.commit(), Err(Error::Poisoned)));
        drop(store);

        let reopened = Store::open(&path).unwrap();
        assert_eq!(reopened.generation(), 2);
        assert_eq!(reopened.memory().len(), 1);
        assert_eq!(
            reopened.memory().peek().unwrap().items().next().unwrap(),
            b"item-1"
        );
        drop(reopened);
        let _ = std::fs::remove_file(&path);
    }
}
