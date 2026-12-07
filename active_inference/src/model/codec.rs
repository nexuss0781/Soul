//! Zero-dependency deterministic binary checkpoint codec (`AIWM` v1) for [`SparseGenerativeModel`].
//!
//! Encodes all five factors $(A, B, C, D, E)$ in $\mathcal{O}(n)$ bytes using explicit
//! little-endian layout and an IEEE-802.3 CRC-32 integrity trailer. Decoding verifies:
//! 1. Magic header (`b"AIWM"`) and format version (`1`),
//! 2. Exact CRC-32 checksum before touching payload fields,
//! 3. Remaining-byte bounds before every `Vec` allocation (preventing OOM on malformed inputs),
//! 4. Absence of trailing bytes, and
//! 5. Full mathematical simplex, degree-bound, and canonical-support invariants.

use std::io::{Read, Write};

use super::SparseGenerativeModel;
use super::error::{ModelError, ModelResult};
use super::factor_a::LikelihoodFactor;
use super::factor_b::TransitionFactor;
use super::factor_c::PreferenceFactor;
use super::factor_d::InitialStateFactor;
use super::factor_e::HabitFactor;
use super::math::DEFAULT_SIMPLEX_TOLERANCE;
use super::sparse_mat::SparseMat;
use super::sparse_vec::SparseVec;
use super::types::Prob;

const MAGIC: [u8; 4] = *b"AIWM";
const FORMAT_VERSION: u32 = 1;
const MIN_FRAME_LEN: usize = 4 + 4 + 6 * 8 + 4; // magic + version + 6 u64 header fields + crc32

/// Computes standard IEEE-802.3 CRC-32 checksum over `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[inline]
fn put_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

#[inline]
fn put_u64(buf: &mut Vec<u8>, val: usize) {
    buf.extend_from_slice(&(val as u64).to_le_bytes());
}

#[inline]
fn put_f64(buf: &mut Vec<u8>, val: Prob) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn encode_sparse_mat_rows(buf: &mut Vec<u8>, mat: &SparseMat) {
    for row in mat.rows() {
        put_u64(buf, row.len());
        for &(target, prob) in row {
            put_u64(buf, target);
            put_f64(buf, prob);
        }
    }
}

struct ByteCursor<'a> {
    slice: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    #[inline]
    fn new(slice: &'a [u8]) -> Self {
        Self { slice, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.slice.len().saturating_sub(self.pos)
    }

    fn take<const N: usize>(&mut self) -> ModelResult<[u8; N]> {
        if self.remaining() < N {
            return Err(ModelError::CodecError {
                reason: "unexpected end of binary checkpoint stream",
            });
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.slice[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u32(&mut self) -> ModelResult<u32> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    fn read_usize(&mut self) -> ModelResult<usize> {
        let raw = u64::from_le_bytes(self.take::<8>()?);
        usize::try_from(raw).map_err(|_| ModelError::CodecError {
            reason: "encoded u64 dimension exceeds platform usize",
        })
    }

    fn read_f64(&mut self) -> ModelResult<Prob> {
        Ok(Prob::from_le_bytes(self.take::<8>()?))
    }

    fn ensure_bytes_for_items(&self, count: usize, item_bytes: usize) -> ModelResult<()> {
        let needed = count
            .checked_mul(item_bytes)
            .ok_or(ModelError::CodecError {
                reason: "encoded item byte count overflowed usize",
            })?;
        if self.remaining() < needed {
            return Err(ModelError::CodecError {
                reason: "declared element count exceeds remaining checkpoint bytes",
            });
        }
        Ok(())
    }
}

fn decode_sparse_mat_rows(
    cursor: &mut ByteCursor<'_>,
    n_sources: usize,
) -> ModelResult<Vec<Vec<(usize, Prob)>>> {
    // Every source row requires at least an 8-byte degree header.
    cursor.ensure_bytes_for_items(n_sources, 8)?;
    let mut rows = Vec::with_capacity(n_sources);
    for _ in 0..n_sources {
        let deg = cursor.read_usize()?;
        // Each entry is (u64 target, f64 prob) = 16 bytes.
        cursor.ensure_bytes_for_items(deg, 16)?;
        let mut row = Vec::with_capacity(deg);
        for _ in 0..deg {
            let target = cursor.read_usize()?;
            let prob = cursor.read_f64()?;
            row.push((target, prob));
        }
        rows.push(row);
    }
    Ok(rows)
}

impl SparseGenerativeModel {
    /// Serializes the world model $(A, B, C, D, E)$ into deterministic `AIWM` v1 bytes
    /// in $\mathcal{O}(n)$ time and space.
    pub fn to_bytes(&self) -> Vec<u8> {
        let fp = self.footprint();
        let estimated_bytes = MIN_FRAME_LEN
            + (fp.n_states + fp.n_actions * fp.n_states) * 8
            + (fp.nnz_a + fp.nnz_b + fp.nnz_d) * 16
            + (fp.n_observations + fp.n_policies + fp.n_actions) * 8
            + 8;

        let mut buf = Vec::with_capacity(estimated_bytes);
        buf.extend_from_slice(&MAGIC);
        put_u32(&mut buf, FORMAT_VERSION);
        put_u64(&mut buf, fp.n_states);
        put_u64(&mut buf, fp.n_observations);
        put_u64(&mut buf, fp.n_actions);
        put_u64(&mut buf, fp.n_policies);
        put_u64(&mut buf, fp.max_degree_a);
        put_u64(&mut buf, fp.max_degree_b);

        // Factor A
        encode_sparse_mat_rows(&mut buf, self.factor_a().matrix());

        // Factor B
        for kernel in self.factor_b().kernels() {
            encode_sparse_mat_rows(&mut buf, kernel);
        }

        // Factor C
        for &logit in self.factor_c().logits() {
            put_f64(&mut buf, logit);
        }

        // Factor D
        let d_dist = self.factor_d().distribution();
        put_u64(&mut buf, d_dist.nnz());
        for (s, m) in d_dist.iter() {
            put_u64(&mut buf, s);
            put_f64(&mut buf, m);
        }

        // Factor E (policy logits + action logits)
        for &logit in self.factor_e().policy_logits() {
            put_f64(&mut buf, logit);
        }
        for &logit in self.factor_e().action_logits() {
            put_f64(&mut buf, logit);
        }

        let crc = crc32_ieee(&buf);
        put_u32(&mut buf, crc);
        buf
    }

    /// Deserializes and fully re-validates a [`SparseGenerativeModel`] from `AIWM` v1 bytes.
    pub fn from_bytes(bytes: &[u8]) -> ModelResult<Self> {
        if bytes.len() < MIN_FRAME_LEN {
            return Err(ModelError::CodecError {
                reason: "checkpoint shorter than minimum AIWM header + trailer",
            });
        }
        let payload_len = bytes.len() - 4;
        let payload = &bytes[..payload_len];
        let expected_crc = u32::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
        ]);
        if crc32_ieee(payload) != expected_crc {
            return Err(ModelError::CodecError {
                reason: "CRC-32 integrity check failed",
            });
        }

        let mut cursor = ByteCursor::new(payload);
        let magic = cursor.take::<4>()?;
        if magic != MAGIC {
            return Err(ModelError::CodecError {
                reason: "invalid magic header (expected b\"AIWM\")",
            });
        }
        let version = cursor.read_u32()?;
        if version != FORMAT_VERSION {
            return Err(ModelError::CodecError {
                reason: "unsupported AIWM format version",
            });
        }

        let n_states = cursor.read_usize()?;
        let n_observations = cursor.read_usize()?;
        let n_actions = cursor.read_usize()?;
        let n_policies = cursor.read_usize()?;
        let max_degree_a = cursor.read_usize()?;
        let max_degree_b = cursor.read_usize()?;

        if n_states == 0 || n_observations == 0 || n_actions == 0 || n_policies == 0 {
            return Err(ModelError::CodecError {
                reason: "zero cardinality in AIWM header",
            });
        }

        // Factor A
        let a_rows = decode_sparse_mat_rows(&mut cursor, n_states)?;
        let a = LikelihoodFactor::from_rows(n_states, n_observations, max_degree_a, a_rows)?;

        // Factor B
        cursor.ensure_bytes_for_items(n_actions, 8)?;
        let mut b_action_rows = Vec::with_capacity(n_actions);
        for _ in 0..n_actions {
            b_action_rows.push(decode_sparse_mat_rows(&mut cursor, n_states)?);
        }
        let b = TransitionFactor::from_action_rows(n_states, max_degree_b, b_action_rows)?;

        // Factor C
        cursor.ensure_bytes_for_items(n_observations, 8)?;
        let mut c_logits = Vec::with_capacity(n_observations);
        for _ in 0..n_observations {
            c_logits.push(cursor.read_f64()?);
        }
        let c = PreferenceFactor::from_logits(c_logits)?;

        // Factor D
        let nnz_d = cursor.read_usize()?;
        cursor.ensure_bytes_for_items(nnz_d, 16)?;
        let mut d_supp = Vec::with_capacity(nnz_d);
        let mut d_mass = Vec::with_capacity(nnz_d);
        for _ in 0..nnz_d {
            d_supp.push(cursor.read_usize()?);
            d_mass.push(cursor.read_f64()?);
        }
        let d_dist = SparseVec::new_canonical(n_states, d_supp, d_mass, DEFAULT_SIMPLEX_TOLERANCE)?;
        let d = InitialStateFactor::new(d_dist);

        // Factor E
        cursor.ensure_bytes_for_items(n_policies, 8)?;
        let mut e_policy_logits = Vec::with_capacity(n_policies);
        for _ in 0..n_policies {
            e_policy_logits.push(cursor.read_f64()?);
        }
        cursor.ensure_bytes_for_items(n_actions, 8)?;
        let mut e_action_logits = Vec::with_capacity(n_actions);
        for _ in 0..n_actions {
            e_action_logits.push(cursor.read_f64()?);
        }
        let e = HabitFactor::with_policy_and_action_logits(e_policy_logits, e_action_logits)?;

        if cursor.remaining() != 0 {
            return Err(ModelError::CodecError {
                reason: "trailing unexpected bytes after AIWM payload",
            });
        }

        Self::new(a, b, c, d, e)
    }

    /// Writes the `AIWM` v1 binary checkpoint to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, mut writer: W) -> ModelResult<()> {
        let bytes = self.to_bytes();
        writer
            .write_all(&bytes)
            .map_err(|_| ModelError::CodecError {
                reason: "I/O error writing AIWM checkpoint",
            })
    }

    /// Reads and validates an `AIWM` v1 binary checkpoint from any [`Read`] source.
    pub fn read_from<R: Read>(mut reader: R) -> ModelResult<Self> {
        let mut bytes = Vec::new();
        reader
            .read_to_end(&mut bytes)
            .map_err(|_| ModelError::CodecError {
                reason: "I/O error reading AIWM checkpoint",
            })?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_roundtrip_is_bit_exact_and_rejects_corruption_or_oom_bombs() {
        let a = LikelihoodFactor::from_rows(
            3,
            3,
            2,
            vec![
                vec![(0, 0.85), (1, 0.15)],
                vec![(1, 0.90), (2, 0.10)],
                vec![(0, 0.25), (2, 0.75)],
            ],
        )
        .unwrap();
        let b = TransitionFactor::stationary_identity(3, 2).unwrap();
        let c = PreferenceFactor::goal_seeking(3, 2, 10.0, -10.0).unwrap();
        let d = InitialStateFactor::point_mass(3, 0).unwrap();
        let e =
            HabitFactor::with_policy_and_action_logits(vec![0.1, -0.1], vec![0.0, 0.5]).unwrap();
        let model = SparseGenerativeModel::new(a, b, c, d, e).unwrap();

        let bytes = model.to_bytes();
        let decoded = SparseGenerativeModel::from_bytes(&bytes).unwrap();
        assert_eq!(model, decoded);
        assert_eq!(bytes, decoded.to_bytes());

        // Single-bit flip must fail CRC-32
        let mut corrupted = bytes.clone();
        corrupted[16] ^= 0x01;
        assert_eq!(
            SparseGenerativeModel::from_bytes(&corrupted),
            Err(ModelError::CodecError {
                reason: "CRC-32 integrity check failed",
            })
        );

        // Crafted OOM bomb with valid CRC-32 claiming n_states = u64::MAX / 2 must fail safely without OOM
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&MAGIC);
        put_u32(&mut bomb, FORMAT_VERSION);
        bomb.extend_from_slice(&(1_000_000_000_000u64).to_le_bytes()); // huge n_states
        for _ in 0..5 {
            put_u64(&mut bomb, 1);
        }
        let crc = crc32_ieee(&bomb);
        put_u32(&mut bomb, crc);
        assert_eq!(
            SparseGenerativeModel::from_bytes(&bomb),
            Err(ModelError::CodecError {
                reason: "declared element count exceeds remaining checkpoint bytes",
            })
        );
    }
}
