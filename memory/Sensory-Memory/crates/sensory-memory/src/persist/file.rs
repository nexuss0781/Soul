//! The on-disk store: creation, locking, positional slot I/O and durability.
//!
//! ## Crash-safety argument
//!
//! 1. **Creation is atomic.** The superblock is written to a temporary file,
//!    `fsync`ed, then published under the final name (link/rename) and the
//!    directory is `fsync`ed. A crash leaves either no store or a complete one.
//! 2. **The superblock is immutable** after creation, so it can never be torn.
//! 3. **Each insert is one positional write** of one slot (header ‖ payload).
//!    The header and payload are independently CRC-sealed. A crash mid-write
//!    can only damage the slot being written — the oldest trace of that ring,
//!    which was being evicted anyway. Recovery classifies it as corrupt and
//!    treats it as empty; every other slot is unaffected.
//! 4. **No mutable index exists.** Ring heads are reconstructed from per-slot
//!    sequence numbers, so there is no pointer that could disagree with data.
//!
//! An exclusive advisory lock (`flock`/`LockFileEx`) prevents two writers.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::format::{Superblock, SUPERBLOCK_SIZE};
use crate::error::{Result, SensoryError};
use crate::modality::{Modality, ModalityParams};

/// When written slots are forced to stable storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Writes reach the OS page cache immediately; `fdatasync` happens only on
    /// [`flush`](crate::SensoryMemory::flush) and on close. Highest throughput;
    /// survives process crashes, not power loss.
    Buffered,
    /// `fdatasync` at most once per interval, piggy-backed on writes, plus on
    /// flush/close. Bounds power-loss exposure to the interval. (Default: 100 ms.)
    Periodic(Duration),
    /// `fdatasync` after every write. Strongest guarantee, lowest throughput.
    EveryWrite,
}

impl Default for Durability {
    fn default() -> Self {
        Durability::Periodic(Duration::from_millis(100))
    }
}

/// Counters of the persistence layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FileStats {
    /// Positional writes issued.
    pub writes: u64,
    /// Bytes written (including headers).
    pub bytes_written: u64,
    /// `fdatasync` calls completed.
    pub syncs: u64,
}

/// An open, locked `.smem` store file.
#[derive(Debug)]
pub struct StoreFile {
    file: File,
    path: PathBuf,
    superblock: Superblock,
    durability: Durability,
    read_only: bool,
    epoch: Instant,
    last_sync_ns: AtomicU64,
    dirty: AtomicBool,
    writes: AtomicU64,
    bytes_written: AtomicU64,
    syncs: AtomicU64,
    /// Serialises seek+write on platforms without positional I/O.
    #[cfg(not(any(unix, windows)))]
    io_lock: std::sync::Mutex<()>,
}

/// Outcome of opening an existing file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenReport {
    /// The file was shorter than its declared size and was extended (writable
    /// opens) or zero-filled in memory (read-only opens).
    pub repaired_truncation: bool,
}

impl StoreFile {
    /// Creates a new store at `path` laid out for `params`.
    ///
    /// Fails with [`SensoryError::AlreadyExists`] if `path` exists.
    pub fn create(path: &Path, params: &[ModalityParams; Modality::COUNT], durability: Durability) -> Result<StoreFile> {
        if path.exists() {
            return Err(SensoryError::AlreadyExists(path.to_path_buf()));
        }
        let superblock = Superblock::new(params);
        let tmp = temp_path(path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| SensoryError::io("creating temporary store file", e))?;
        let cleanup = |e: SensoryError| {
            let _ = std::fs::remove_file(&tmp);
            e
        };
        lock_exclusive(&file, &tmp).map_err(cleanup)?;
        file.set_len(superblock.file_size)
            .map_err(|e| cleanup(SensoryError::io("sizing store file", e)))?;
        write_all_at(&file, &superblock.encode(), 0)
            .map_err(|e| cleanup(SensoryError::io("writing superblock", e)))?;
        file.sync_all()
            .map_err(|e| cleanup(SensoryError::io("syncing new store file", e)))?;
        publish(&tmp, path).map_err(cleanup)?;
        sync_parent_dir(path);
        Ok(StoreFile::from_parts(file, path.to_path_buf(), superblock, durability, false))
    }

    /// Opens an existing store. Read-only opens take a shared lock and never
    /// modify the file.
    pub fn open(path: &Path, durability: Durability, read_only: bool) -> Result<(StoreFile, OpenReport)> {
        let file = OpenOptions::new()
            .read(true)
            .write(!read_only)
            .open(path)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::NotFound {
                    SensoryError::NotFound(path.to_path_buf())
                } else {
                    SensoryError::io("opening store file", e)
                }
            })?;
        if read_only {
            lock_shared(&file, path)?;
        } else {
            lock_exclusive(&file, path)?;
        }
        let len = file
            .metadata()
            .map_err(|e| SensoryError::io("reading store metadata", e))?
            .len();
        if len < SUPERBLOCK_SIZE as u64 {
            return Err(SensoryError::Corrupt(format!(
                "file is {len} bytes, smaller than the {SUPERBLOCK_SIZE}-byte superblock"
            )));
        }
        let mut sb = vec![0u8; SUPERBLOCK_SIZE];
        read_exact_at(&file, &mut sb, 0).map_err(|e| SensoryError::io("reading superblock", e))?;
        let superblock = Superblock::decode(&sb)?;
        let mut report = OpenReport::default();
        if len < superblock.file_size {
            report.repaired_truncation = true;
            if !read_only {
                file.set_len(superblock.file_size)
                    .map_err(|e| SensoryError::io("repairing truncated store", e))?;
                file.sync_all().map_err(|e| SensoryError::io("syncing repaired store", e))?;
            }
        }
        Ok((
            StoreFile::from_parts(file, path.to_path_buf(), superblock, durability, read_only),
            report,
        ))
    }

    fn from_parts(file: File, path: PathBuf, superblock: Superblock, durability: Durability, read_only: bool) -> Self {
        StoreFile {
            file,
            path,
            superblock,
            durability,
            read_only,
            epoch: Instant::now(),
            last_sync_ns: AtomicU64::new(0),
            dirty: AtomicBool::new(false),
            writes: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            syncs: AtomicU64::new(0),
            #[cfg(not(any(unix, windows)))]
            io_lock: std::sync::Mutex::new(()),
        }
    }

    /// The (immutable) superblock.
    #[inline]
    pub fn superblock(&self) -> &Superblock {
        &self.superblock
    }

    /// Path of the store.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Durability policy.
    #[inline]
    pub fn durability(&self) -> Durability {
        self.durability
    }

    /// Whether the store was opened read-only.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Reads the full region of `m`. Bytes beyond the physical end of file
    /// are returned as zeros (i.e. empty slots).
    pub fn read_region(&self, m: Modality) -> Result<Vec<u8>> {
        let r = self.superblock.region(m);
        let len = usize::try_from(r.region_len())
            .map_err(|_| SensoryError::Corrupt(format!("{m} region too large for this platform")))?;
        let mut buf = vec![0u8; len];
        read_at_zero_fill(self, &mut buf, r.region_offset).map_err(|e| SensoryError::io("reading region", e))?;
        Ok(buf)
    }

    /// Writes `bytes` (slot header ‖ payload) at slot `index` of region `m`,
    /// then applies the durability policy.
    pub fn write_slot(&self, m: Modality, index: usize, bytes: &[u8]) -> Result<()> {
        if self.read_only {
            return Err(SensoryError::io(
                "writing slot",
                io::Error::new(io::ErrorKind::PermissionDenied, "store opened read-only"),
            ));
        }
        let r = self.superblock.region(m);
        debug_assert!(index < r.capacity as usize);
        debug_assert!(bytes.len() <= r.slot_stride as usize);
        self.pwrite(bytes, r.slot_offset(index))
            .map_err(|e| SensoryError::io("writing slot", e))?;
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.bytes_written.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Release);
        match self.durability {
            Durability::Buffered => Ok(()),
            Durability::EveryWrite => self.sync(),
            Durability::Periodic(interval) => {
                let now = self.elapsed_ns();
                let last = self.last_sync_ns.load(Ordering::Acquire);
                let due = now.saturating_sub(last) >= u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX);
                // Only one thread performs a given periodic sync.
                if due
                    && self
                        .last_sync_ns
                        .compare_exchange(last, now, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    self.sync()
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Forces all written slots to stable storage (`fdatasync`).
    pub fn sync(&self) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        if self.dirty.swap(false, Ordering::AcqRel) {
            if let Err(e) = self.file.sync_data() {
                self.dirty.store(true, Ordering::Release);
                return Err(SensoryError::io("syncing store file", e));
            }
            self.syncs.fetch_add(1, Ordering::Relaxed);
            self.last_sync_ns.store(self.elapsed_ns(), Ordering::Release);
        }
        Ok(())
    }

    /// Persistence counters.
    pub fn stats(&self) -> FileStats {
        FileStats {
            writes: self.writes.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            syncs: self.syncs.load(Ordering::Relaxed),
        }
    }

    fn elapsed_ns(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    #[cfg(any(unix, windows))]
    fn pwrite(&self, bytes: &[u8], offset: u64) -> io::Result<()> {
        write_all_at(&self.file, bytes, offset)
    }

    #[cfg(not(any(unix, windows)))]
    fn pwrite(&self, bytes: &[u8], offset: u64) -> io::Result<()> {
        let _g = self.io_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        write_all_at(&self.file, bytes, offset)
    }
}

impl Drop for StoreFile {
    fn drop(&mut self) {
        let _ = self.sync();
    }
}

// ---------------------------------------------------------------- helpers

fn temp_path(path: &Path) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".tmp-{}-{nanos}", std::process::id()));
    path.with_file_name(name)
}

/// Publishes `tmp` under `path` without clobbering an existing file when the
/// filesystem supports hard links; falls back to rename otherwise.
fn publish(tmp: &Path, path: &Path) -> Result<()> {
    match std::fs::hard_link(tmp, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(tmp);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(SensoryError::AlreadyExists(path.to_path_buf())),
        Err(_) => std::fs::rename(tmp, path).map_err(|e| SensoryError::io("publishing store file", e)),
    }
}

fn sync_parent_dir(path: &Path) {
    #[cfg(unix)]
    {
        let dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn lock_exclusive(file: &File, path: &Path) -> Result<()> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => Err(SensoryError::Locked(path.to_path_buf())),
        Err(std::fs::TryLockError::Error(e)) => Err(SensoryError::io("locking store file", e)),
    }
}

fn lock_shared(file: &File, path: &Path) -> Result<()> {
    match file.try_lock_shared() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => Err(SensoryError::Locked(path.to_path_buf())),
        Err(std::fs::TryLockError::Error(e)) => Err(SensoryError::io("locking store file", e)),
    }
}

fn read_at_zero_fill(f: &StoreFile, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match read_at(&f.file, &mut buf[done..], offset + done as u64) {
            Ok(0) => {
                buf[done..].fill(0);
                return Ok(());
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match read_at(file, &mut buf[done..], offset + done as u64) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

#[cfg(windows)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match std::os::windows::fs::FileExt::seek_write(file, buf, offset) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(n) => {
                buf = &buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_at(mut file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read(buf)
}

#[cfg(not(any(unix, windows)))]
fn write_all_at(mut file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persist::format::{SlotHeader, SlotState, SLOT_HEADER_SIZE};

    pub(crate) fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "smem-unit-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn params() -> [ModalityParams; 3] {
        Modality::ALL.map(|m| ModalityParams {
            max_payload: 100,
            ..ModalityParams::canonical(m)
        })
    }

    #[test]
    fn create_write_reopen_read() {
        let dir = tmpdir("cwr");
        let path = dir.join("a.smem");
        let f = StoreFile::create(&path, &params(), Durability::EveryWrite).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), f.superblock().file_size);
        let mut slot = vec![0u8; SLOT_HEADER_SIZE + 3];
        slot[SLOT_HEADER_SIZE..].copy_from_slice(b"abc");
        let h = SlotHeader {
            modality: Modality::Haptic,
            seq: 5,
            onset: 1,
            deadline: 2,
            channel: 0,
            kind: 0,
            flags: 0,
            intensity: 1.0,
            payload_len: 3,
            payload_crc: crate::persist::format::payload_crc(b"abc"),
        };
        h.encode_into(&mut slot);
        f.write_slot(Modality::Haptic, 4, &slot).unwrap();
        assert_eq!(f.stats().writes, 1);
        assert!(f.stats().syncs >= 1);
        drop(f);

        let (f, rep) = StoreFile::open(&path, Durability::Buffered, false).unwrap();
        assert!(!rep.repaired_truncation);
        let region = f.read_region(Modality::Haptic).unwrap();
        let stride = f.superblock().region(Modality::Haptic).slot_stride as usize;
        let s = &region[4 * stride..];
        assert_eq!(SlotHeader::decode(s, Modality::Haptic, 100), SlotState::Occupied(h));
        assert!(h.payload_matches(&s[SLOT_HEADER_SIZE..SLOT_HEADER_SIZE + 3]));
        // No temp files are left behind.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exclusive_lock_and_create_new() {
        let dir = tmpdir("lock");
        let path = dir.join("b.smem");
        let f = StoreFile::create(&path, &params(), Durability::Buffered).unwrap();
        assert!(matches!(StoreFile::open(&path, Durability::Buffered, false), Err(SensoryError::Locked(_))));
        assert!(matches!(StoreFile::open(&path, Durability::Buffered, true), Err(SensoryError::Locked(_))));
        assert!(matches!(
            StoreFile::create(&path, &params(), Durability::Buffered),
            Err(SensoryError::AlreadyExists(_))
        ));
        drop(f);
        let (r1, _) = StoreFile::open(&path, Durability::Buffered, true).unwrap();
        let (r2, _) = StoreFile::open(&path, Durability::Buffered, true).unwrap();
        assert!(r1.write_slot(Modality::Iconic, 0, &[0u8; 64]).is_err());
        drop((r1, r2));
        assert!(matches!(
            StoreFile::open(&dir.join("missing.smem"), Durability::Buffered, false),
            Err(SensoryError::NotFound(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn truncated_file_is_repaired() {
        let dir = tmpdir("trunc");
        let path = dir.join("c.smem");
        let size = StoreFile::create(&path, &params(), Durability::Buffered)
            .unwrap()
            .superblock()
            .file_size;
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(SUPERBLOCK_SIZE as u64 + 10).unwrap();
        drop(f);
        let (f, rep) = StoreFile::open(&path, Durability::Buffered, true).unwrap();
        assert!(rep.repaired_truncation);
        assert!(f.read_region(Modality::Haptic).unwrap().iter().all(|&b| b == 0));
        drop(f);
        let (_f, rep) = StoreFile::open(&path, Durability::Buffered, false).unwrap();
        assert!(rep.repaired_truncation);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_non_store_files() {
        let dir = tmpdir("junk");
        let path = dir.join("junk.smem");
        std::fs::write(&path, vec![7u8; 10_000]).unwrap();
        assert!(matches!(StoreFile::open(&path, Durability::Buffered, false), Err(SensoryError::Corrupt(_))));
        std::fs::write(&path, b"tiny").unwrap();
        assert!(matches!(StoreFile::open(&path, Durability::Buffered, false), Err(SensoryError::Corrupt(_))));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
