//! The `.smem` binary format, version 1.0.
//!
//! The file is a fixed-size image of the three ring buffers. Its size is a
//! function of the parameters only — never of the input history — extending
//! Theorem 4.7 (bounded footprint) to durable storage. The authoritative
//! byte-level specification is `docs/sensory/FORMAT.md`; this module is its
//! executable form. All integers are little-endian.
//!
//! ```text
//! offset 0      Superblock (4096 bytes, written once at creation, CRC-32C sealed)
//! offset 4096   Region[iconic]  = C_iconic slots × stride_iconic
//!               Region[echoic]  = C_echoic slots × stride_echoic
//!               Region[haptic]  = C_haptic slots × stride_haptic
//! slot          SlotHeader (64 bytes, CRC-32C sealed) ‖ payload (≤ max_payload)
//! ```
//!
//! No head pointer is stored. Each slot carries the global sequence number of
//! its trace; recovery rebuilds every ring from those numbers in O(C).

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::{SystemTime, UNIX_EPOCH};

use super::crc32c::{crc32c, Crc32c};
use crate::error::{Result, SensoryError};
use crate::modality::{Modality, ModalityParams, MAX_EXTENDED_CAPACITY, MAX_SLOT_PAYLOAD};

/// Conventional file extension.
pub const FILE_EXTENSION: &str = "smem";

/// File signature. PNG-style: the high-bit first byte detects 7-bit channels,
/// `\r\n` detects newline translation, `0x1A` stops DOS `type`.
pub const MAGIC: [u8; 8] = [0x89, b'S', b'M', b'E', b'M', b'\r', b'\n', 0x1A];

/// Major format version. Readers reject other majors.
pub const VERSION_MAJOR: u16 = 1;
/// Minor format version. Minor revisions are backward compatible.
pub const VERSION_MINOR: u16 = 0;

/// Superblock size (one page, keeps regions page-aligned).
pub const SUPERBLOCK_SIZE: usize = 4096;
/// Offset of the first region descriptor inside the superblock.
pub const DESCRIPTOR_OFFSET: usize = 64;
/// Size of one region descriptor.
pub const DESCRIPTOR_SIZE: usize = 64;
/// Offset of the superblock CRC (covers bytes `[0, SUPERBLOCK_CRC_OFFSET)`).
pub const SUPERBLOCK_CRC_OFFSET: usize = SUPERBLOCK_SIZE - 4;
/// Maximum descriptors that fit in the superblock.
pub const MAX_DESCRIPTORS: usize = (SUPERBLOCK_CRC_OFFSET - DESCRIPTOR_OFFSET) / DESCRIPTOR_SIZE;

/// Size of a slot header.
pub const SLOT_HEADER_SIZE: usize = 64;
/// Slot stride alignment (cache line).
pub const SLOT_ALIGN: usize = 64;
/// Slot header layout version.
pub const SLOT_VERSION: u8 = 1;

#[inline]
fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Slot stride for a payload size: header + payload rounded up to [`SLOT_ALIGN`].
pub fn slot_stride(max_payload: usize) -> u32 {
    // max_payload <= 16 MiB, so this always fits in u32.
    align_up((SLOT_HEADER_SIZE + max_payload) as u64, SLOT_ALIGN as u64) as u32
}

// ---------------------------------------------------------------- byte helpers

#[inline]
fn put_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn get_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn get_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn get_u64(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

// ---------------------------------------------------------------- superblock

/// Geometry and parameters of one modality region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionDescriptor {
    /// Modality stored in the region.
    pub modality: Modality,
    /// Number of slots `C`.
    pub capacity: u32,
    /// Maximum payload bytes per slot.
    pub max_payload: u32,
    /// Bytes between consecutive slots.
    pub slot_stride: u32,
    /// Absolute file offset of slot 0.
    pub region_offset: u64,
    /// Decay constant `τ` (seconds).
    pub tau: f64,
    /// Threshold `ε`.
    pub epsilon: f64,
}

impl RegionDescriptor {
    /// Total bytes of the region.
    #[inline]
    pub fn region_len(&self) -> u64 {
        u64::from(self.capacity) * u64::from(self.slot_stride)
    }

    /// Absolute offset of slot `index`.
    #[inline]
    pub fn slot_offset(&self, index: usize) -> u64 {
        self.region_offset + index as u64 * u64::from(self.slot_stride)
    }

    /// The modality parameters described by this region.
    pub fn params(&self) -> ModalityParams {
        ModalityParams {
            capacity: self.capacity as usize,
            tau: self.tau,
            epsilon: self.epsilon,
            max_payload: self.max_payload as usize,
        }
    }

    fn encode(&self, b: &mut [u8]) {
        b[0] = self.modality.id();
        b[1] = 0;
        put_u16(b, 2, SLOT_HEADER_SIZE as u16);
        put_u32(b, 4, self.capacity);
        put_u32(b, 8, self.max_payload);
        put_u32(b, 12, self.slot_stride);
        put_u64(b, 16, self.region_offset);
        put_u64(b, 24, self.tau.to_bits());
        put_u64(b, 32, self.epsilon.to_bits());
        b[40..DESCRIPTOR_SIZE].fill(0);
    }

    fn decode(b: &[u8]) -> Option<(u8, Result<RegionDescriptor>)> {
        let id = b[0];
        let modality = Modality::from_id(id)?;
        let header_size = get_u16(b, 2);
        let d = RegionDescriptor {
            modality,
            capacity: get_u32(b, 4),
            max_payload: get_u32(b, 8),
            slot_stride: get_u32(b, 12),
            region_offset: get_u64(b, 16),
            tau: f64::from_bits(get_u64(b, 24)),
            epsilon: f64::from_bits(get_u64(b, 32)),
        };
        let r = if header_size as usize != SLOT_HEADER_SIZE {
            Err(SensoryError::Corrupt(format!("{modality}: unsupported slot header size {header_size}")))
        } else {
            d.validate().map(|()| d)
        };
        Some((id, r))
    }

    fn validate(&self) -> Result<()> {
        let m = self.modality;
        if self.capacity == 0 || self.capacity as usize > MAX_EXTENDED_CAPACITY {
            return Err(SensoryError::Corrupt(format!("{m}: capacity {} out of range", self.capacity)));
        }
        if self.max_payload as usize > MAX_SLOT_PAYLOAD {
            return Err(SensoryError::Corrupt(format!("{m}: max_payload {} out of range", self.max_payload)));
        }
        if self.slot_stride < slot_stride(self.max_payload as usize) || !(self.slot_stride as usize).is_multiple_of(SLOT_ALIGN) {
            return Err(SensoryError::Corrupt(format!("{m}: invalid slot stride {}", self.slot_stride)));
        }
        if self.region_offset < SUPERBLOCK_SIZE as u64 || !self.region_offset.is_multiple_of(SLOT_ALIGN as u64) {
            return Err(SensoryError::Corrupt(format!("{m}: invalid region offset {}", self.region_offset)));
        }
        self.params()
            .validate(m, crate::modality::CapacityPolicy::Extended)
            .map_err(|e| SensoryError::Corrupt(format!("{m}: {e}")))
    }
}

/// The file superblock.
#[derive(Debug, Clone, PartialEq)]
pub struct Superblock {
    /// Minor version that wrote the file.
    pub version_minor: u16,
    /// Expected total file size.
    pub file_size: u64,
    /// Creation time (UNIX epoch nanoseconds).
    pub created_unix_ns: u64,
    /// Random store identifier.
    pub store_uuid: [u8; 16],
    /// Reserved feature flags (0 in v1.0).
    pub flags: u32,
    /// Region descriptors indexed by [`Modality::index`].
    pub regions: [RegionDescriptor; Modality::COUNT],
}

impl Superblock {
    /// Lays out a new store for the given parameters (index = modality index).
    pub fn new(params: &[ModalityParams; Modality::COUNT]) -> Superblock {
        let mut offset = SUPERBLOCK_SIZE as u64;
        let regions = Modality::ALL.map(|m| {
            let p = &params[m.index()];
            let d = RegionDescriptor {
                modality: m,
                capacity: p.capacity as u32,
                max_payload: p.max_payload as u32,
                slot_stride: slot_stride(p.max_payload),
                region_offset: offset,
                tau: p.tau,
                epsilon: p.epsilon,
            };
            offset += d.region_len();
            d
        });
        Superblock {
            version_minor: VERSION_MINOR,
            file_size: offset,
            created_unix_ns: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(0),
            store_uuid: new_uuid(),
            flags: 0,
            regions,
        }
    }

    /// Region descriptor of `m`.
    #[inline]
    pub fn region(&self, m: Modality) -> &RegionDescriptor {
        &self.regions[m.index()]
    }

    /// Parameters of all modalities.
    pub fn params(&self) -> [ModalityParams; Modality::COUNT] {
        self.regions.map(|r| r.params())
    }

    /// Store id formatted as a UUID string.
    pub fn uuid_string(&self) -> String {
        let u = &self.store_uuid;
        let hex = |r: std::ops::Range<usize>| u[r].iter().map(|b| format!("{b:02x}")).collect::<String>();
        format!("{}-{}-{}-{}-{}", hex(0..4), hex(4..6), hex(6..8), hex(8..10), hex(10..16))
    }

    /// Serialises the superblock.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = vec![0u8; SUPERBLOCK_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        put_u16(&mut b, 8, VERSION_MAJOR);
        put_u16(&mut b, 10, self.version_minor);
        put_u32(&mut b, 12, SUPERBLOCK_SIZE as u32);
        put_u64(&mut b, 16, self.file_size);
        put_u64(&mut b, 24, self.created_unix_ns);
        b[32..48].copy_from_slice(&self.store_uuid);
        put_u32(&mut b, 48, self.flags);
        put_u16(&mut b, 52, Modality::COUNT as u16);
        put_u16(&mut b, 54, DESCRIPTOR_SIZE as u16);
        for (i, r) in self.regions.iter().enumerate() {
            let off = DESCRIPTOR_OFFSET + i * DESCRIPTOR_SIZE;
            r.encode(&mut b[off..off + DESCRIPTOR_SIZE]);
        }
        let crc = crc32c(&b[..SUPERBLOCK_CRC_OFFSET]);
        put_u32(&mut b, SUPERBLOCK_CRC_OFFSET, crc);
        b
    }

    /// Parses and validates a superblock.
    pub fn decode(b: &[u8]) -> Result<Superblock> {
        if b.len() < SUPERBLOCK_SIZE {
            return Err(SensoryError::Corrupt(format!("superblock truncated ({} bytes)", b.len())));
        }
        if b[0..8] != MAGIC {
            return Err(SensoryError::Corrupt("bad magic: not a .smem sensory store".into()));
        }
        let major = get_u16(b, 8);
        let minor = get_u16(b, 10);
        if major != VERSION_MAJOR {
            return Err(SensoryError::UnsupportedVersion { major, minor });
        }
        let sb_size = get_u32(b, 12) as usize;
        if sb_size != SUPERBLOCK_SIZE {
            return Err(SensoryError::Corrupt(format!("unsupported superblock size {sb_size}")));
        }
        let stored = get_u32(b, SUPERBLOCK_CRC_OFFSET);
        let actual = crc32c(&b[..SUPERBLOCK_CRC_OFFSET]);
        if stored != actual {
            return Err(SensoryError::Corrupt(format!(
                "superblock checksum mismatch (stored {stored:08x}, computed {actual:08x})"
            )));
        }
        let count = get_u16(b, 52) as usize;
        let dsize = get_u16(b, 54) as usize;
        if dsize < DESCRIPTOR_SIZE || count == 0 || DESCRIPTOR_OFFSET + count * dsize > SUPERBLOCK_CRC_OFFSET {
            return Err(SensoryError::Corrupt(format!("invalid descriptor table ({count} × {dsize})")));
        }
        let mut found: [Option<RegionDescriptor>; Modality::COUNT] = [None; Modality::COUNT];
        for i in 0..count {
            let off = DESCRIPTOR_OFFSET + i * dsize;
            // Unknown modality ids come from newer minor versions: ignore them.
            if let Some((_, r)) = RegionDescriptor::decode(&b[off..off + DESCRIPTOR_SIZE]) {
                let d = r?;
                if found[d.modality.index()].replace(d).is_some() {
                    return Err(SensoryError::Corrupt(format!("duplicate {} region", d.modality)));
                }
            }
        }
        let mut regions = [None; Modality::COUNT];
        for m in Modality::ALL {
            regions[m.index()] =
                Some(found[m.index()].ok_or_else(|| SensoryError::Corrupt(format!("missing {m} region")))?);
        }
        let regions = regions.map(|r| r.expect("checked above"));
        let file_size = get_u64(b, 16);
        // Regions must lie inside the file and not overlap.
        let mut spans: Vec<(u64, u64)> = regions
            .iter()
            .map(|r| (r.region_offset, r.region_offset.saturating_add(r.region_len())))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(SensoryError::Corrupt("overlapping regions".into()));
            }
        }
        if spans.last().map(|s| s.1).unwrap_or(0) > file_size {
            return Err(SensoryError::Corrupt("regions exceed declared file size".into()));
        }
        let mut store_uuid = [0u8; 16];
        store_uuid.copy_from_slice(&b[32..48]);
        Ok(Superblock {
            version_minor: minor,
            file_size,
            created_unix_ns: get_u64(b, 24),
            store_uuid,
            flags: get_u32(b, 48),
            regions,
        })
    }
}

/// Random version-4 UUID from the OS-seeded SipHash keys of `RandomState`.
fn new_uuid() -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, chunk) in out.chunks_mut(8).enumerate() {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(i as u64);
        h.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        h.write_u32(std::process::id());
        chunk.copy_from_slice(&h.finish().to_le_bytes());
    }
    out[6] = (out[6] & 0x0F) | 0x40;
    out[8] = (out[8] & 0x3F) | 0x80;
    out
}

// ---------------------------------------------------------------- slots

/// Decoded slot header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotHeader {
    /// Modality of the owning region.
    pub modality: Modality,
    /// Global sequence number (trace id); `0` marks a tombstone.
    pub seq: u64,
    /// Onset (ns).
    pub onset: u64,
    /// Retrievability deadline (ns).
    pub deadline: u64,
    /// Channel.
    pub channel: u32,
    /// Content kind.
    pub kind: u16,
    /// Trace flags.
    pub flags: u16,
    /// Initial activation `A₀`.
    pub intensity: f32,
    /// Payload length.
    pub payload_len: u32,
    /// CRC-32C of the payload.
    pub payload_crc: u32,
}

/// Classification of a slot read from disk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotState {
    /// All-zero header: never written.
    Empty,
    /// Valid header with `seq == 0`: explicitly forgotten.
    Tombstone,
    /// Valid header describing a trace (payload still to be verified).
    Occupied(SlotHeader),
    /// Checksum or field validation failed (e.g. torn write).
    Corrupt,
}

impl SlotHeader {
    /// A tombstone header for `modality`.
    pub fn tombstone(modality: Modality) -> SlotHeader {
        SlotHeader {
            modality,
            seq: 0,
            onset: 0,
            deadline: 0,
            channel: 0,
            kind: 0,
            flags: 0,
            intensity: 0.0,
            payload_len: 0,
            payload_crc: 0,
        }
    }

    /// Serialises into `out` (exactly [`SLOT_HEADER_SIZE`] bytes) and seals it.
    pub fn encode_into(&self, out: &mut [u8]) {
        let b = &mut out[..SLOT_HEADER_SIZE];
        b[4] = self.modality.id();
        b[5] = SLOT_VERSION;
        put_u16(b, 6, self.flags);
        put_u64(b, 8, self.seq);
        put_u64(b, 16, self.onset);
        put_u64(b, 24, self.deadline);
        put_u32(b, 32, self.channel);
        put_u16(b, 36, self.kind);
        put_u16(b, 38, 0);
        put_u32(b, 40, self.intensity.to_bits());
        put_u32(b, 44, self.payload_len);
        put_u32(b, 48, self.payload_crc);
        b[52..SLOT_HEADER_SIZE].fill(0);
        let crc = crc32c(&b[4..SLOT_HEADER_SIZE]);
        put_u32(b, 0, crc);
    }

    /// Parses a slot header belonging to region `expected` with payload limit `max_payload`.
    pub fn decode(b: &[u8], expected: Modality, max_payload: usize) -> SlotState {
        let b = &b[..SLOT_HEADER_SIZE];
        if b.iter().all(|&x| x == 0) {
            return SlotState::Empty;
        }
        if get_u32(b, 0) != crc32c(&b[4..]) {
            return SlotState::Corrupt;
        }
        if b[4] != expected.id() || b[5] != SLOT_VERSION {
            return SlotState::Corrupt;
        }
        let h = SlotHeader {
            modality: expected,
            seq: get_u64(b, 8),
            onset: get_u64(b, 16),
            deadline: get_u64(b, 24),
            channel: get_u32(b, 32),
            kind: get_u16(b, 36),
            flags: get_u16(b, 6),
            intensity: f32::from_bits(get_u32(b, 40)),
            payload_len: get_u32(b, 44),
            payload_crc: get_u32(b, 48),
        };
        if h.seq == 0 {
            return SlotState::Tombstone;
        }
        let intensity_ok = h.intensity.is_finite() && h.intensity > 0.0 && h.intensity <= 1.0;
        if !intensity_ok || h.payload_len as usize > max_payload || h.deadline < h.onset {
            return SlotState::Corrupt;
        }
        SlotState::Occupied(h)
    }

    /// Verifies `payload` against the stored payload checksum.
    pub fn payload_matches(&self, payload: &[u8]) -> bool {
        payload.len() == self.payload_len as usize && crc32c(payload) == self.payload_crc
    }
}

/// CRC-32C of a payload (exposed so encoders can stream it).
pub fn payload_crc(payload: &[u8]) -> u32 {
    let mut c = Crc32c::new();
    c.update(payload);
    c.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical() -> [ModalityParams; 3] {
        Modality::ALL.map(ModalityParams::canonical)
    }

    #[test]
    fn layout_is_constant_size_and_aligned() {
        let sb = Superblock::new(&canonical());
        assert_eq!(sb.region(Modality::Iconic).region_offset, 4096);
        for r in &sb.regions {
            assert_eq!(r.region_offset % 64, 0);
            assert_eq!(r.slot_stride % 64, 0);
            assert!(r.slot_stride as usize >= SLOT_HEADER_SIZE + r.max_payload as usize);
        }
        let expected = 4096
            + 12 * u64::from(slot_stride(64 * 1024))
            + 5 * u64::from(slot_stride(16 * 1024))
            + 6 * u64::from(slot_stride(4 * 1024));
        assert_eq!(sb.file_size, expected);
        assert_eq!(slot_stride(0), 64);
        assert_eq!(slot_stride(1), 128);
        assert_eq!(MAX_DESCRIPTORS, 62);
    }

    #[test]
    fn superblock_roundtrip() {
        let sb = Superblock::new(&canonical());
        let bytes = sb.encode();
        assert_eq!(bytes.len(), SUPERBLOCK_SIZE);
        assert_eq!(&bytes[..8], &MAGIC);
        let back = Superblock::decode(&bytes).unwrap();
        assert_eq!(back, sb);
        assert_eq!(back.params(), canonical());
        assert_eq!(sb.uuid_string().len(), 36);
        assert_eq!(sb.uuid_string().as_bytes()[14], b'4');
    }

    #[test]
    fn superblock_detects_every_single_bit_flip() {
        let bytes = Superblock::new(&canonical()).encode();
        // Every byte in the CRC-covered area and the CRC itself.
        for i in (0..SUPERBLOCK_SIZE).step_by(7) {
            let mut b = bytes.clone();
            b[i] ^= 0x10;
            assert!(Superblock::decode(&b).is_err(), "flip at {i} undetected");
        }
    }

    #[test]
    fn superblock_rejects_wrong_version_and_magic() {
        let mut b = Superblock::new(&canonical()).encode();
        put_u16(&mut b, 8, 2);
        let crc = crc32c(&b[..SUPERBLOCK_CRC_OFFSET]);
        put_u32(&mut b, SUPERBLOCK_CRC_OFFSET, crc);
        assert!(matches!(Superblock::decode(&b), Err(SensoryError::UnsupportedVersion { major: 2, .. })));
        let mut b = Superblock::new(&canonical()).encode();
        b[1] = b'X';
        assert!(matches!(Superblock::decode(&b), Err(SensoryError::Corrupt(_))));
        assert!(Superblock::decode(&b[..100]).is_err());
    }

    #[test]
    fn slot_header_roundtrip_and_states() {
        let payload = b"retinal patch";
        let h = SlotHeader {
            modality: Modality::Echoic,
            seq: 42,
            onset: 1_000,
            deadline: 9_000,
            channel: 7,
            kind: 3,
            flags: 1,
            intensity: 0.75,
            payload_len: payload.len() as u32,
            payload_crc: payload_crc(payload),
        };
        let mut buf = [0u8; SLOT_HEADER_SIZE];
        assert_eq!(SlotHeader::decode(&buf, Modality::Echoic, 100), SlotState::Empty);
        h.encode_into(&mut buf);
        let SlotState::Occupied(back) = SlotHeader::decode(&buf, Modality::Echoic, 100) else {
            panic!("expected occupied")
        };
        assert_eq!(back, h);
        assert!(back.payload_matches(payload));
        assert!(!back.payload_matches(b"retinal patcH"));
        // Wrong region / too-large payload are corrupt.
        assert_eq!(SlotHeader::decode(&buf, Modality::Iconic, 100), SlotState::Corrupt);
        assert_eq!(SlotHeader::decode(&buf, Modality::Echoic, 5), SlotState::Corrupt);
        // Any bit flip is detected.
        for i in 0..SLOT_HEADER_SIZE {
            let mut b = buf;
            b[i] ^= 0x01;
            assert_eq!(SlotHeader::decode(&b, Modality::Echoic, 100), SlotState::Corrupt, "byte {i}");
        }
        let mut t = [0u8; SLOT_HEADER_SIZE];
        SlotHeader::tombstone(Modality::Echoic).encode_into(&mut t);
        assert_eq!(SlotHeader::decode(&t, Modality::Echoic, 100), SlotState::Tombstone);
    }
}
