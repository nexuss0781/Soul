//! Learning evidence (`ALPH1`) — the Dirichlet counts that `AIWM` does not carry.
//!
//! `AIWM` v1 serializes the five generative factors `A, B, C, D, E` only. The
//! C7 `Learner`'s Dirichlet concentrations live beside the model, so a
//! checkpoint/resume that restored factors alone would restart *evidence mass*
//! at the prior. This module gives the evidence its own file, magic, version,
//! checksum, and lifecycle (memory spec M-09, Option B).
//!
//! The *data* type is [`active_inference::evidence::LearningEvidence`], produced
//! by `Learner::export_evidence` and consumed by `Learner::restore_evidence`, so
//! there is exactly one definition of what a training checkpoint contains. This
//! module adds only the durable container: magic `ALPH1`, version, header,
//! checksum, and atomic replacement.
//!
//! The encoding is deliberately literal: learning rate, prior spec, commit
//! mode, then every sparse row of `alpha_a` and of each `alpha_b[u]`. Nothing is
//! inferred from the model at load time, so probabilities and evidence mass both
//! survive a round trip.

use std::path::Path;

pub use active_inference::evidence::{EvidenceCommit, EvidenceMatrix, LearningEvidence, PriorKind};

use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the learning-evidence file.
pub const EVIDENCE_MAGIC: [u8; 4] = *b"ALPH";
/// Magic tag written in the first four bytes; the version follows as `u16`.
pub const EVIDENCE_FILE_MAGIC: [u8; 4] = *b"ALPH";
/// Version of the file this build writes and reads.
pub const EVIDENCE_VERSION: u16 = 1;
/// Fixed header length: magic 4 + version 2 + flags 2 + created 8 + updated 8 +
/// rows 8 + generation 8 + payload length 8 + checksum 8.
pub const HEADER_LEN: usize = 56;

/// Encodes evidence as `ALPH1` bytes.
pub fn encode_evidence(evidence: &LearningEvidence) -> MemoryResult<Vec<u8>> {
    encode_evidence_at(evidence, 0, 0, 0)
}

/// [`encode_evidence`] with explicit header bookkeeping (`created_ns`,
/// `updated_ns`, `generation`), so a rewritten file keeps its history.
pub fn encode_evidence_at(
    evidence: &LearningEvidence,
    created_ns: u64,
    updated_ns: u64,
    generation: u64,
) -> MemoryResult<Vec<u8>> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&evidence.learning_rate.to_bits().to_be_bytes());
    match evidence.prior {
        PriorKind::Flat { alpha0 } => {
            payload.push(0);
            payload.extend_from_slice(&alpha0.to_bits().to_be_bytes());
        }
        PriorKind::Centered { scale } => {
            payload.push(1);
            payload.extend_from_slice(&scale.to_bits().to_be_bytes());
        }
    }
    payload.push(match evidence.commit {
        EvidenceCommit::Immediate => 0,
        EvidenceCommit::Deferred => 1,
    });
    payload.extend_from_slice(&(evidence.alpha_b.len() as u32).to_be_bytes());
    encode_matrix(&mut payload, &evidence.alpha_a)?;
    for matrix in &evidence.alpha_b {
        encode_matrix(&mut payload, matrix)?;
    }
    let header = EvidenceHeader {
        created_ns,
        updated_ns,
        rows: evidence.rows() as u64,
        generation,
        payload_len: payload.len() as u64,
        checksum: fnv1a64(&payload),
    };
    let mut bytes = header.encode();
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

/// Decodes `ALPH1` bytes, rejecting bad magic, unknown versions, and truncation.
pub fn decode_evidence(bytes: &[u8]) -> MemoryResult<LearningEvidence> {
    if bytes.len() < HEADER_LEN {
        return Err(MemoryError::corrupt(
            "evidence",
            format!(
                "file is {} bytes, shorter than the {} byte header",
                bytes.len(),
                HEADER_LEN
            ),
        ));
    }
    let header = EvidenceHeader::decode(&bytes[..HEADER_LEN])?;
    let payload = &bytes[HEADER_LEN..];
    if payload.len() as u64 != header.payload_len {
        return Err(MemoryError::corrupt(
            "evidence",
            "payload length does not match the header",
        ));
    }
    if fnv1a64(payload) != header.checksum {
        return Err(MemoryError::corrupt(
            "evidence",
            format!(
                "payload checksum {} does not match header {}",
                checksum_hex(fnv1a64(payload)),
                checksum_hex(header.checksum)
            ),
        ));
    }
    let mut cursor = Cursor::new(payload);
    let learning_rate = cursor.f64("learning_rate")?;
    let prior = match cursor.u8("prior kind")? {
        0 => PriorKind::Flat {
            alpha0: cursor.f64("alpha0")?,
        },
        1 => PriorKind::Centered {
            scale: cursor.f64("scale")?,
        },
        other => {
            return Err(MemoryError::corrupt(
                "evidence",
                format!("unknown prior kind {other}"),
            ));
        }
    };
    let commit = match cursor.u8("commit mode")? {
        0 => EvidenceCommit::Immediate,
        1 => EvidenceCommit::Deferred,
        other => {
            return Err(MemoryError::corrupt(
                "evidence",
                format!("unknown commit mode {other}"),
            ));
        }
    };
    let actions = cursor.u32("action count")? as usize;
    let alpha_a = decode_matrix(&mut cursor)?;
    let mut alpha_b = Vec::with_capacity(actions);
    for _ in 0..actions {
        alpha_b.push(decode_matrix(&mut cursor)?);
    }
    if cursor.remaining() != 0 {
        return Err(MemoryError::corrupt(
            "evidence",
            format!("{} trailing bytes", cursor.remaining()),
        ));
    }
    let evidence = LearningEvidence {
        learning_rate,
        prior,
        commit,
        alpha_a,
        alpha_b,
    };
    if !evidence.learning_rate.is_finite() || evidence.learning_rate <= 0.0 {
        return Err(MemoryError::corrupt(
            "evidence",
            "learning rate must be finite and positive",
        ));
    }
    if header.rows != evidence.rows() as u64 {
        return Err(MemoryError::corrupt(
            "evidence",
            format!(
                "header declares {} rows, payload carries {}",
                header.rows,
                evidence.rows()
            ),
        ));
    }
    Ok(evidence)
}

/// Writes evidence to `path` atomically, preserving the file's generation line.
///
/// A rewrite of an existing file keeps its creation instant and increments its
/// generation; a first write starts generation `1`.
pub fn write_evidence(path: &Path, evidence: &LearningEvidence) -> MemoryResult<()> {
    write_evidence_at(path, evidence, 0, 0, 0)
}

/// Writes evidence at an explicit instant and generation.
///
/// `created_ns`, `updated_ns` and `generation` of an existing file are read
/// back first, so a rewrite continues the file's history instead of resetting
/// it. Passing explicit values through `write_evidence_at` overrides that for
/// import/export paths.
pub fn write_evidence_at(
    path: &Path,
    evidence: &LearningEvidence,
    created_ns: u64,
    updated_ns: u64,
    generation: u64,
) -> MemoryResult<()> {
    let previous = read_evidence_header(path);
    let created_ns = match &previous {
        Some(header) if header.created_ns() != 0 => header.created_ns(),
        _ => created_ns,
    };
    // A first write is generation 1 unless the caller names one explicitly.
    let generation = previous.as_ref().map_or_else(
        || generation.max(1),
        |header| header.generation().saturating_add(1),
    );
    write_atomic(
        path,
        &encode_evidence_at(evidence, created_ns, updated_ns, generation)?,
    )
}

/// Reads evidence from `path`; `None` when the file is absent.
pub fn read_evidence(path: &Path) -> MemoryResult<Option<LearningEvidence>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(decode_evidence(&bytes)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(MemoryError::io("reading learning evidence", source)),
    }
}

/// Reads only the fixed header of the evidence file.
pub fn read_evidence_header(path: &Path) -> Option<EvidenceHeader> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < HEADER_LEN {
        return None;
    }
    EvidenceHeader::decode(&bytes[..HEADER_LEN]).ok()
}

fn encode_matrix(payload: &mut Vec<u8>, matrix: &EvidenceMatrix) -> MemoryResult<()> {
    for value in [matrix.n_sources, matrix.n_targets, matrix.max_degree] {
        let value = u32::try_from(value).map_err(|_| MemoryError::Limit {
            what: "evidence dimension",
            limit: u32::MAX as usize,
            found: value,
        })?;
        payload.extend_from_slice(&value.to_be_bytes());
    }
    if matrix.rows.len() != matrix.n_sources {
        return Err(MemoryError::corrupt(
            "evidence",
            format!(
                "matrix declares {} rows but carries {}",
                matrix.n_sources,
                matrix.rows.len()
            ),
        ));
    }
    for row in &matrix.rows {
        let degree = u32::try_from(row.len()).map_err(|_| MemoryError::Limit {
            what: "evidence row degree",
            limit: u32::MAX as usize,
            found: row.len(),
        })?;
        payload.extend_from_slice(&degree.to_be_bytes());
        for &(target, alpha) in row {
            payload.extend_from_slice(&(target as u32).to_be_bytes());
            payload.extend_from_slice(&alpha.to_bits().to_be_bytes());
        }
    }
    Ok(())
}

fn decode_matrix(cursor: &mut Cursor<'_>) -> MemoryResult<EvidenceMatrix> {
    let n_sources = cursor.u32("n_sources")? as usize;
    let n_targets = cursor.u32("n_targets")? as usize;
    let max_degree = cursor.u32("max_degree")? as usize;
    if n_sources == 0 || n_targets == 0 || max_degree == 0 {
        return Err(MemoryError::corrupt(
            "evidence",
            "matrix dimensions must be positive",
        ));
    }
    let mut rows = Vec::with_capacity(n_sources);
    for _ in 0..n_sources {
        let degree = cursor.u32("row degree")? as usize;
        if degree > max_degree {
            return Err(MemoryError::corrupt(
                "evidence",
                format!("row degree {degree} exceeds max_degree {max_degree}"),
            ));
        }
        let mut row = Vec::with_capacity(degree);
        let mut previous: Option<usize> = None;
        for _ in 0..degree {
            let target = cursor.u32("target")? as usize;
            let alpha = cursor.f64("alpha")?;
            if target >= n_targets {
                return Err(MemoryError::corrupt(
                    "evidence",
                    format!("target {target} out of range for {n_targets} targets"),
                ));
            }
            if let Some(previous) = previous {
                if target <= previous {
                    return Err(MemoryError::corrupt(
                        "evidence",
                        "targets are not strictly increasing",
                    ));
                }
            }
            previous = Some(target);
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(MemoryError::corrupt(
                    "evidence",
                    format!("concentration {alpha} is not finite and positive"),
                ));
            }
            row.push((target, alpha));
        }
        rows.push(row);
    }
    Ok(EvidenceMatrix {
        n_sources,
        n_targets,
        max_degree,
        rows,
    })
}

#[derive(Debug)]
pub struct EvidenceHeader {
    created_ns: u64,
    updated_ns: u64,
    rows: u64,
    generation: u64,
    payload_len: u64,
    checksum: u64,
}

impl EvidenceHeader {
    /// File creation instant, nanoseconds.
    pub const fn created_ns(&self) -> u64 {
        self.created_ns
    }

    /// Last-write instant, nanoseconds.
    pub const fn updated_ns(&self) -> u64 {
        self.updated_ns
    }

    /// Number of sparse rows recorded.
    pub const fn rows(&self) -> u64 {
        self.rows
    }

    /// Monotone rewrite counter.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// The checksum of the payload this header describes.
    pub const fn checksum(&self) -> u64 {
        self.checksum
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER_LEN);
        bytes.extend_from_slice(&EVIDENCE_MAGIC);
        bytes.extend_from_slice(&EVIDENCE_VERSION.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        for value in [
            self.created_ns,
            self.updated_ns,
            self.rows,
            self.generation,
            self.payload_len,
            self.checksum,
        ] {
            bytes.extend_from_slice(&value.to_be_bytes());
        }
        debug_assert_eq!(bytes.len(), HEADER_LEN);
        bytes
    }

    fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        let magic = &bytes[..4];
        if magic != EVIDENCE_FILE_MAGIC {
            return Err(MemoryError::corrupt(
                "evidence",
                format!("bad magic {magic:02x?}, expected ALPH"),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != EVIDENCE_VERSION {
            return Err(MemoryError::Version {
                store: "evidence",
                found: version,
                supported: EVIDENCE_VERSION,
            });
        }
        let read_u64 = |start: usize| -> u64 {
            let mut array = [0u8; 8];
            array.copy_from_slice(&bytes[start..start + 8]);
            u64::from_be_bytes(array)
        };
        Ok(Self {
            created_ns: read_u64(8),
            updated_ns: read_u64(16),
            rows: read_u64(24),
            generation: read_u64(32),
            payload_len: read_u64(40),
            checksum: read_u64(48),
        })
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn take(&mut self, count: usize, what: &'static str) -> MemoryResult<&'a [u8]> {
        if self.remaining() < count {
            return Err(MemoryError::corrupt(
                "evidence",
                format!("truncated while reading {what}"),
            ));
        }
        let slice = &self.bytes[self.at..self.at + count];
        self.at += count;
        Ok(slice)
    }

    fn u8(&mut self, what: &'static str) -> MemoryResult<u8> {
        Ok(self.take(1, what)?[0])
    }

    fn u32(&mut self, what: &'static str) -> MemoryResult<u32> {
        let slice = self.take(4, what)?;
        Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn f64(&mut self, what: &'static str) -> MemoryResult<f64> {
        let slice = self.take(8, what)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(slice);
        Ok(f64::from_bits(u64::from_be_bytes(array)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> LearningEvidence {
        LearningEvidence {
            learning_rate: 1.0,
            prior: PriorKind::Flat { alpha0: 1.0 },
            commit: EvidenceCommit::Immediate,
            alpha_a: EvidenceMatrix {
                n_sources: 2,
                n_targets: 2,
                max_degree: 2,
                rows: vec![vec![(0, 1.5), (1, 3.25)], vec![(0, 2.0), (1, 1.0)]],
            },
            alpha_b: vec![EvidenceMatrix {
                n_sources: 2,
                n_targets: 2,
                max_degree: 1,
                rows: vec![vec![(0, 7.5)], vec![(1, 2.5)]],
            }],
        }
    }

    #[test]
    fn evidence_roundtrip_preserves_mass() {
        let evidence = sample();
        let decoded = decode_evidence(&encode_evidence(&evidence).unwrap()).unwrap();
        assert_eq!(decoded, evidence);
        assert!((decoded.total_mass() - evidence.total_mass()).abs() < 1e-12);
        assert_eq!(decoded.rows(), 4);
    }

    #[test]
    fn evidence_rejects_bad_magic_and_version() {
        let mut bytes = encode_evidence(&sample()).unwrap();
        bytes[0] = b'X';
        assert!(matches!(
            decode_evidence(&bytes),
            Err(MemoryError::Corrupt { .. })
        ));
        let mut bytes = encode_evidence(&sample()).unwrap();
        bytes[4..6].copy_from_slice(&7u16.to_be_bytes());
        assert!(matches!(
            decode_evidence(&bytes),
            Err(MemoryError::Version { found: 7, .. })
        ));
    }

    #[test]
    fn evidence_rejects_checksum_mismatch() {
        let mut bytes = encode_evidence(&sample()).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert!(matches!(
            decode_evidence(&bytes),
            Err(MemoryError::Corrupt { .. })
        ));
    }

    #[test]
    fn evidence_rejects_bad_concentrations() {
        let mut evidence = sample();
        evidence.alpha_a.rows[0][0].1 = 0.0;
        assert!(matches!(
            decode_evidence(&encode_evidence(&evidence).unwrap()),
            Err(MemoryError::Corrupt { .. })
        ));
        let mut evidence = sample();
        evidence.alpha_a.rows[0].reverse();
        assert!(matches!(
            decode_evidence(&encode_evidence(&evidence).unwrap()),
            Err(MemoryError::Corrupt { .. })
        ));
    }

    #[test]
    fn rewriting_evidence_keeps_its_history_line() {
        let dir = std::env::temp_dir().join(format!("soul-alpha-history-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("soul-model.alpha");
        let evidence = sample();

        write_evidence_at(&path, &evidence, 100, 200, 0).unwrap();
        let first = read_evidence_header(&path).unwrap();
        assert_eq!(first.generation(), 1);
        assert_eq!(first.created_ns(), 100);
        assert_eq!(first.updated_ns(), 200);

        write_evidence_at(&path, &evidence, 300, 400, 0).unwrap();
        let second = read_evidence_header(&path).unwrap();
        assert_eq!(second.generation(), 2, "the generation advances");
        assert_eq!(second.created_ns(), 100, "creation is preserved");
        assert_eq!(second.updated_ns(), 400);

        let _ = std::fs::remove_dir_all(dir);
    }
}
