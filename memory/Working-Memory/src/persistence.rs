use crate::{
    Atom, Binding, BindingId, Error, Executive, Item, ItemId, Memory, Modality, Payload, Result,
    Stats, Task, CAPACITY, WINDOW_NS,
};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Fixed bank size, including header, payload, zero padding and checksum.
pub const BANK_SIZE: usize = 16_384;
/// Exact file size: immutable 64-byte header and two independent banks.
pub const FILE_SIZE: usize = 64 + 2 * BANK_SIZE;
const MAGIC: &[u8; 8] = b"WMEM0001";
const BANK_MAGIC: &[u8; 8] = b"WMBANK01";

/// Recovery health; corruption of one bank is observable, not silently hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recovery {
    /// Selected bank, zero or one.
    pub active_bank: u8,
    /// Selected complete commit generation.
    pub generation: u64,
    /// Other bank is neither a valid snapshot nor an unused all-zero bank.
    pub degraded: bool,
}
/// Exclusively locked `.wmem` checkpoint. Mutations are possible only through
/// durable transactions; use [`Memory`] directly for RAM-only operation.
#[derive(Debug)]
pub struct Store {
    file: File,
    memory: Memory,
    recovery: Recovery,
    poisoned: bool,
    #[cfg(test)]
    fail_after: Option<usize>,
}
impl Store {
    /// Create without overwriting an existing path. Sync the complete file and,
    /// on Unix, parent directory before success. Failed creation may leave a file
    /// for operator inspection; it is never silently removed or reused.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path)?;
        lock(&file)?;
        let memory = Memory::new();
        file.write_all(&header())?;
        file.write_all(&encode_bank(&memory, 1))?;
        file.write_all(&vec![0; BANK_SIZE])?;
        file.sync_all()?;
        #[cfg(unix)]
        File::open(
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?
        .sync_all()?;
        Ok(Self {
            file,
            memory,
            recovery: Recovery {
                active_bank: 0,
                generation: 1,
                degraded: false,
            },
            poisoned: false,
            #[cfg(test)]
            fail_after: None,
        })
    }
    /// Lock and recover the highest complete valid generation. Exact-length,
    /// checksum, canonical-encoding and semantic checks precede publication.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        lock(&file)?;
        if file.metadata()?.len() != FILE_SIZE as u64 {
            return Err(Error::Corrupt("file length"));
        }
        let mut bytes = vec![0; FILE_SIZE];
        file.read_exact(&mut bytes)?;
        if bytes[..64] != header() {
            return Err(Error::Corrupt("header/version"));
        }
        let a = decode_bank(&bytes[64..64 + BANK_SIZE]);
        let b = decode_bank(&bytes[64 + BANK_SIZE..]);
        let (active_bank, generation, memory, degraded) = match (a, b) {
            (Ok((ga, ma)), Ok((gb, mb))) => {
                if ga.abs_diff(gb) != 1 {
                    return Err(Error::Corrupt("nonconsecutive bank generations"));
                }
                if ga > gb {
                    (0, ga, ma, false)
                } else {
                    (1, gb, mb, false)
                }
            }
            (Ok((g, m)), Err(_)) => (
                0,
                g,
                m,
                g != 1 || bytes[64 + BANK_SIZE..].iter().any(|b| *b != 0),
            ),
            (Err(_), Ok((g, m))) => (1, g, m, true),
            _ => return Err(Error::Corrupt("no valid bank")),
        };
        Ok(Self {
            file,
            memory,
            recovery: Recovery {
                active_bank,
                generation,
                degraded,
            },
            poisoned: false,
            #[cfg(test)]
            fail_after: None,
        })
    }
    /// Read the last committed RAM snapshot. After uncertain I/O this snapshot
    /// is still the old one; reopen to learn whether the new bank reached disk.
    pub fn memory(&self) -> &Memory {
        &self.memory
    }
    /// Current checkpoint generation and health.
    pub fn recovery(&self) -> Recovery {
        self.recovery
    }
    /// Apply a bounded host transaction to a private candidate and checkpoint it.
    /// Closure errors and panics leave committed RAM untouched. I/O failure may
    /// have written a complete bank, poisons this handle and requires reopening.
    /// The closure's complexity is the host's responsibility, not an O(1) promise.
    pub fn transaction<T>(
        &mut self,
        operation: impl FnOnce(&mut Memory) -> Result<T>,
    ) -> Result<T> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let generation = self
            .recovery
            .generation
            .checked_add(1)
            .ok_or(Error::Exhausted)?;
        let mut candidate = self.memory.clone();
        let value = operation(&mut candidate)?;
        validate_transition(&self.memory, &candidate)?;
        let bank = encode_bank(&candidate, generation);
        let active = 1 - self.recovery.active_bank;
        self.poisoned = true;
        self.file
            .seek(SeekFrom::Start(64 + u64::from(active) * BANK_SIZE as u64))?;
        #[cfg(test)]
        if let Some(n) = self.fail_after.take() {
            self.file.write_all(&bank[..n])?;
            self.file.sync_all()?;
            return Err(Error::Io(std::io::Error::other("injected write failure")));
        }
        self.file.write_all(&bank)?;
        self.file.sync_all()?;
        self.memory = candidate;
        self.recovery = Recovery {
            active_bank: active,
            generation,
            degraded: false,
        };
        self.poisoned = false;
        Ok(value)
    }
}
// A host closure can replace the entire Memory value, not just call its methods.
// Enforce lineage high-water marks and prevent resurrecting displaced identities.
fn validate_transition(old: &Memory, new: &Memory) -> Result<()> {
    if new.now < old.now || new.next_item < old.next_item || new.next_binding < old.next_binding {
        return Err(Error::Invalid("transaction rewinds memory lineage"));
    }
    for modality in [Modality::Phonological, Modality::Visual] {
        for item in new.items(modality) {
            if item.id.0 < old.next_item {
                let prior = old
                    .get(modality, item.id)
                    .ok_or(Error::Invalid("resurrected item identity"))?;
                if item.source != prior.source
                    || item.created != prior.created
                    || item.articulation != prior.articulation
                    || item.refreshed < prior.refreshed
                {
                    return Err(Error::Invalid("rewritten item identity metadata"));
                }
            }
        }
    }
    for binding in new.bindings() {
        if binding.id.0 < old.next_binding && old.binding(binding.id) != Some(binding) {
            return Err(Error::Invalid("rewritten/resurrected binding identity"));
        }
    }
    Ok(())
}

fn lock(file: &File) -> Result<()> {
    file.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => Error::Busy,
        TryLockError::Error(e) => Error::Io(e),
    })
}
fn crc(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for b in bytes {
        c ^= u32::from(*b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb8_8320u32 & (0u32.wrapping_sub(c & 1)));
        }
    }
    !c
}
fn header() -> Vec<u8> {
    let mut bytes = vec![0; 64];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..16].copy_from_slice(&(BANK_SIZE as u32).to_le_bytes());
    let c = crc(&bytes[..60]);
    bytes[60..].copy_from_slice(&c.to_le_bytes());
    bytes
}
struct Writer(Vec<u8>);
impl Writer {
    fn u8(&mut self, n: u8) {
        self.0.push(n);
    }
    fn u16(&mut self, n: u16) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn u64(&mut self, n: u64) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn u128(&mut self, n: u128) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn task(&mut self, task: Option<Task>) {
        self.u8(u8::from(task.is_some()));
        if let Some(t) = task {
            self.u64(t.id);
            self.u8(t.modality.index() as u8);
        }
    }
}
fn encode_memory(m: &Memory) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(BANK_SIZE));
    for n in [
        m.now,
        m.next_item,
        m.next_binding,
        m.stats.admissions,
        m.stats.evictions,
        m.stats.rehearsals,
        m.stats.updates,
        m.stats.invalidations,
    ] {
        w.u64(n);
    }
    w.u8(m.executive.inhibited);
    w.task(m.executive.focus);
    w.task(m.executive.partner);
    for store in &m.stores {
        for item in store {
            w.u8(u8::from(item.is_some()));
            if let Some(i) = item {
                w.u64(i.id.0);
                w.u128(i.source);
                w.u64(i.created);
                w.u64(i.refreshed);
                w.u64(i.articulation);
                w.u8(i.payload.count);
                for atom in i.payload.atoms() {
                    w.u16(atom.len);
                    w.0.extend_from_slice(atom.bytes());
                }
            }
        }
    }
    for binding in &m.bindings {
        w.u8(u8::from(binding.is_some()));
        if let Some(b) = binding {
            w.u64(b.id.0);
            w.u64(b.created);
            w.u64(b.phonological.map_or(0, |x| x.0));
            w.u64(b.visual.map_or(0, |x| x.0));
            w.u128(b.ltm.unwrap_or(0));
        }
    }
    w.0
}
fn encode_bank(m: &Memory, generation: u64) -> Vec<u8> {
    let payload = encode_memory(m);
    let mut b = vec![0; BANK_SIZE];
    b[..8].copy_from_slice(BANK_MAGIC);
    b[8..16].copy_from_slice(&generation.to_le_bytes());
    b[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    b[24..24 + payload.len()].copy_from_slice(&payload);
    let c = crc(&b[..BANK_SIZE - 4]);
    b[BANK_SIZE - 4..].copy_from_slice(&c.to_le_bytes());
    b
}
struct Reader<'a> {
    bytes: &'a [u8],
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.bytes.len() {
            return Err(Error::Corrupt("truncated payload"));
        }
        let (a, b) = self.bytes.split_at(n);
        self.bytes = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("checked slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("checked slice"),
        ))
    }
    fn u128(&mut self) -> Result<u128> {
        Ok(u128::from_le_bytes(
            self.take(16)?.try_into().expect("checked slice"),
        ))
    }
    fn present(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::Corrupt("presence tag")),
        }
    }
    fn task(&mut self) -> Result<Option<Task>> {
        if !self.present()? {
            return Ok(None);
        }
        let id = self.u64()?;
        let modality = match self.u8()? {
            0 => Modality::Phonological,
            1 => Modality::Visual,
            _ => return Err(Error::Corrupt("modality")),
        };
        Ok(Some(Task { id, modality }))
    }
}
fn decode_bank(b: &[u8]) -> Result<(u64, Memory)> {
    if &b[..8] != BANK_MAGIC {
        return Err(Error::Corrupt("bank magic"));
    }
    if crc(&b[..BANK_SIZE - 4])
        != u32::from_le_bytes(b[BANK_SIZE - 4..].try_into().expect("fixed bank"))
    {
        return Err(Error::Corrupt("bank checksum"));
    }
    let generation = u64::from_le_bytes(b[8..16].try_into().expect("fixed bank"));
    let len = u32::from_le_bytes(b[16..20].try_into().expect("fixed bank")) as usize;
    if generation == 0 || len > BANK_SIZE - 28 {
        return Err(Error::Corrupt("bank bounds"));
    }
    let mut r = Reader {
        bytes: &b[24..24 + len],
    };
    let now = r.u64()?;
    let next_item = r.u64()?;
    let next_binding = r.u64()?;
    let stats = Stats {
        admissions: r.u64()?,
        evictions: r.u64()?,
        rehearsals: r.u64()?,
        updates: r.u64()?,
        invalidations: r.u64()?,
    };
    let executive = Executive {
        inhibited: r.u8()?,
        focus: r.task()?,
        partner: r.task()?,
    };
    let mut m = Memory {
        now,
        next_item,
        next_binding,
        stats,
        executive,
        stores: [[None; CAPACITY]; 2],
        bindings: [None; CAPACITY],
    };
    for store in &mut m.stores {
        for item in store {
            if !r.present()? {
                continue;
            }
            let id = ItemId(r.u64()?);
            let source = r.u128()?;
            let created = r.u64()?;
            let refreshed = r.u64()?;
            let articulation = r.u64()?;
            let count = r.u8()?;
            if !(1..=4).contains(&count) {
                return Err(Error::Corrupt("atom count"));
            }
            let mut atoms = [Atom::default(); CAPACITY];
            for atom in atoms.iter_mut().take(usize::from(count)) {
                let len = usize::from(r.u16()?);
                *atom = Atom::new(r.take(len)?).map_err(|_| Error::Corrupt("atom bytes"))?;
            }
            *item = Some(Item {
                id,
                source,
                created,
                refreshed,
                articulation,
                payload: Payload::new(&atoms[..usize::from(count)])
                    .map_err(|_| Error::Corrupt("payload"))?,
            });
        }
    }
    for binding in &mut m.bindings {
        if !r.present()? {
            continue;
        }
        let id = BindingId(r.u64()?);
        let created = r.u64()?;
        let p = r.u64()?;
        let v = r.u64()?;
        let l = r.u128()?;
        *binding = Some(Binding {
            id,
            created,
            phonological: (p != 0).then_some(ItemId(p)),
            visual: (v != 0).then_some(ItemId(v)),
            ltm: (l != 0).then_some(l),
        });
    }
    if !r.bytes.is_empty() {
        return Err(Error::Corrupt("trailing payload"));
    }
    validate(&m)?;
    if encode_bank(&m, generation) != b {
        return Err(Error::Corrupt("noncanonical padding/encoding"));
    }
    Ok((generation, m))
}
fn validate(m: &Memory) -> Result<()> {
    let invalid = || Error::Corrupt("semantic invariant");
    if m.next_item == 0 || m.next_binding == 0 || m.executive.inhibited > 7 {
        return Err(invalid());
    }
    for t in [m.executive.focus, m.executive.partner]
        .into_iter()
        .flatten()
    {
        if t.id == 0 || m.executive.is_inhibited(t.modality) {
            return Err(invalid());
        }
    }
    if let Some(b) = m.executive.partner {
        let a = m.executive.focus.ok_or_else(invalid)?;
        if a.id == b.id || a.modality == b.modality {
            return Err(invalid());
        }
    }
    for (index, store) in m.stores.iter().enumerate() {
        let mut gap = false;
        let mut previous = 0;
        let mut budget = 0u64;
        for value in store {
            if let Some(i) = value {
                if gap
                    || i.id.0 <= previous
                    || i.id.0 >= m.next_item
                    || i.created > i.refreshed
                    || i.refreshed > m.now
                {
                    return Err(invalid());
                }
                previous = i.id.0;
                if index == 0 {
                    if i.articulation == 0 || i.articulation > WINDOW_NS {
                        return Err(invalid());
                    }
                    budget += i.articulation;
                } else if i.articulation != 0 {
                    return Err(invalid());
                }
            } else {
                gap = true;
            }
        }
        if budget > WINDOW_NS {
            return Err(invalid());
        }
    }
    for p in m.items(Modality::Phonological) {
        if m.get(Modality::Visual, p.id).is_some() {
            return Err(invalid());
        }
    }
    let mut gap = false;
    let mut previous = 0;
    for value in &m.bindings {
        if let Some(b) = value {
            if gap
                || b.id.0 <= previous
                || b.id.0 >= m.next_binding
                || b.created > m.now
                || (b.phonological.is_none() && b.visual.is_none() && b.ltm.is_none())
            {
                return Err(invalid());
            }
            previous = b.id.0;
            for (modality, id) in [
                (Modality::Phonological, b.phonological),
                (Modality::Visual, b.visual),
            ] {
                if let Some(id) = id {
                    let i = m.get(modality, id).ok_or_else(invalid)?;
                    if i.created > b.created {
                        return Err(invalid());
                    }
                }
            }
        } else {
            gap = true;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc_standard_vector() {
        assert_eq!(crc(b"123456789"), 0xcbf4_3926);
    }
    #[test]
    fn decoder_semantics_and_canonical_encoding() {
        let mut m = Memory::new();
        let p = m.speak(Payload::single(b"x").unwrap(), 1, 0, 1).unwrap().id;
        m.bind(Some(p), None, None, 1).unwrap();
        assert_eq!(decode_bank(&encode_bank(&m, 1)).unwrap().1, m);
        let mut bad = m.clone();
        bad.next_item = 1;
        assert!(decode_bank(&encode_bank(&bad, 1)).is_err());
        bad = m.clone();
        bad.bindings[0].as_mut().unwrap().phonological = Some(ItemId(999));
        assert!(decode_bank(&encode_bank(&bad, 1)).is_err());
        let mut bank = encode_bank(&m, 1);
        bank[BANK_SIZE - 5] = 1;
        let c = crc(&bank[..BANK_SIZE - 4]);
        bank[BANK_SIZE - 4..].copy_from_slice(&c.to_le_bytes());
        assert!(decode_bank(&bank).is_err());
    }
    #[test]
    fn torn_commit_and_uncertain_complete_commit() {
        for written in [0, 1, 100, BANK_SIZE - 1, BANK_SIZE] {
            let path = std::env::temp_dir()
                .join(format!("wm-fault-{}-{written}.wmem", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let mut s = Store::create(&path).unwrap();
            s.fail_after = Some(written);
            assert!(s
                .transaction(|m| m.observe(Payload::single(b"new")?, 0, 1))
                .is_err());
            assert!(s.memory().is_empty());
            assert!(matches!(s.transaction(|_| Ok(())), Err(Error::Poisoned)));
            drop(s);
            let recovered = Store::open(&path).unwrap();
            assert_eq!(recovered.memory().len(), usize::from(written == BANK_SIZE));
            drop(recovered);
            std::fs::remove_file(path).unwrap();
        }
    }
    #[test]
    fn identity_exhaustion_is_atomic() {
        let mut m = Memory::new();
        m.next_item = u64::MAX;
        let before = m.clone();
        assert!(matches!(
            m.observe(Payload::single(b"x").unwrap(), 0, 1),
            Err(Error::Exhausted)
        ));
        assert_eq!(m, before);
        m.next_binding = u64::MAX;
        let before = m.clone();
        assert!(matches!(
            m.bind(None, None, Some(1), 1),
            Err(Error::Exhausted)
        ));
        assert_eq!(m, before);
    }
}
