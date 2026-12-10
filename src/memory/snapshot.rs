//! `ESNP` v1 — the episode snapshot: belief, previous action, log evidence, step
//! counter and both RNG streams (unified design §6.2, D4).
//!
//! `EMST` v2 carries the affective loop *and* its configuration; this store
//! carries the discrete episode state that `EngineSnapshot` also needs. The two
//! are deliberately separate files with separate magics, and
//! [`EpisodeSnapshot::restore`] composes them into one
//! [`active_inference::EngineSnapshot`]:
//!
//! ```text
//! magic "ESNP" | version u16=1 | flags u16 | checksum u64            (header, 16 B)
//! belief_dimension u32 | belief_nnz u32
//! nnz × (support u32 | mass f64)
//! prev_action_present u8 | prev_action u32
//! log_evidence f64 | steps u64 | engine_rng u64 | env_rng u64
//! eta f64                                (mirrors EMST v2; cross-checked)
//! ```
//!
//! The continuous loop, `γ̄` and `γ̂` are **not duplicated here**: they live in
//! `EMST` v2. A restore that finds the two stores disagreeing about `eta`, or a
//! belief whose dimension differs from the model's state count, is corruption
//! and fails closed — nothing is fabricated on the v2 path.

use active_inference::continuous::EngineState;
use active_inference::{EngineSnapshot, SparseVec};

use super::emotion::EmotionSnapshot;
use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the episode snapshot.
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"ESNP";
/// Version this build writes and reads.
pub const SNAPSHOT_VERSION: u16 = 1;
/// Header length: magic 4 + version 2 + flags 2 + checksum 8.
pub const SNAPSHOT_HEADER_LEN: usize = 16;
/// Maximum belief support entries accepted on decode (a model dimension bound,
/// not a policy: a larger support simply cannot be a belief over ≤ 65 536 states).
pub const MAX_BELIEF_NNZ: usize = 65_536;

/// The discrete half of a whole-mind resume.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeSnapshot {
    /// Filtered state posterior `q_t`.
    pub belief: SparseVec,
    /// The previous action, if any.
    pub prev_action: Option<u32>,
    /// Accumulated log evidence.
    pub log_evidence: f64,
    /// Steps taken in the current episode.
    pub steps: u64,
    /// The engine's sampling stream.
    pub engine_rng: u64,
    /// The environment stream (`SoulModel.rng`).
    pub env_rng: u64,
    /// Mirror of `EMST` v2's `eta`, cross-checked on restore.
    pub eta: f64,
}

impl EpisodeSnapshot {
    /// Encodes the snapshot as `ESNP` v1 bytes.
    ///
    /// # Errors
    /// [`MemoryError::Invalid`] for a non-finite scalar or an empty belief.
    pub fn encode(&self) -> MemoryResult<Vec<u8>> {
        validate(self)?;
        let mut payload = Vec::with_capacity(32 + self.belief.nnz() * 12);
        payload.extend_from_slice(&(self.belief.dimension() as u32).to_be_bytes());
        payload.extend_from_slice(&(self.belief.nnz() as u32).to_be_bytes());
        for (support, mass) in self.belief.support().iter().zip(self.belief.mass()) {
            payload.extend_from_slice(&(*support as u32).to_be_bytes());
            payload.extend_from_slice(&mass.to_bits().to_be_bytes());
        }
        match self.prev_action {
            Some(action) => {
                payload.push(1);
                payload.extend_from_slice(&action.to_be_bytes());
            }
            None => {
                payload.push(0);
                payload.extend_from_slice(&0u32.to_be_bytes());
            }
        }
        payload.extend_from_slice(&self.log_evidence.to_bits().to_be_bytes());
        payload.extend_from_slice(&self.steps.to_be_bytes());
        payload.extend_from_slice(&self.engine_rng.to_be_bytes());
        payload.extend_from_slice(&self.env_rng.to_be_bytes());
        payload.extend_from_slice(&self.eta.to_bits().to_be_bytes());

        let mut bytes = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len());
        bytes.extend_from_slice(&SNAPSHOT_MAGIC);
        bytes.extend_from_slice(&SNAPSHOT_VERSION.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&fnv1a64(&payload).to_be_bytes());
        bytes.extend_from_slice(&payload);
        Ok(bytes)
    }

    /// Decodes `ESNP` v1 bytes, rejecting any structural or numerical defect.
    ///
    /// # Errors
    /// [`MemoryError::Corrupt`] / [`MemoryError::Version`] / [`MemoryError::Limit`].
    pub fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        if bytes.len() < SNAPSHOT_HEADER_LEN + 12 {
            return Err(MemoryError::corrupt("episode snapshot", "shorter than its header"));
        }
        if bytes[..4] != SNAPSHOT_MAGIC {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                format!("bad magic {:02x?}, expected ESNP", &bytes[..4]),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != SNAPSHOT_VERSION {
            return Err(MemoryError::Version {
                store: "episode snapshot",
                found: version,
                supported: SNAPSHOT_VERSION,
            });
        }
        let recorded = u64::from_be_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let payload = &bytes[SNAPSHOT_HEADER_LEN..];
        if fnv1a64(payload) != recorded {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                format!(
                    "payload checksum {} does not match header {}",
                    checksum_hex(fnv1a64(payload)),
                    recorded
                ),
            ));
        }
        let mut cursor = Cursor::new(payload);
        let dimension = cursor.u32()? as usize;
        let nnz = cursor.u32()? as usize;
        if dimension == 0 {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                "belief dimension 0",
            ));
        }
        if nnz > MAX_BELIEF_NNZ || nnz > dimension {
            return Err(MemoryError::Limit {
                what: "episode snapshot belief support",
                limit: MAX_BELIEF_NNZ,
                found: nnz,
            });
        }
        let mut support = Vec::with_capacity(nnz);
        let mut mass = Vec::with_capacity(nnz);
        for _ in 0..nnz {
            support.push(cursor.u32()? as usize);
            mass.push(cursor.f64()?);
        }
        let belief = SparseVec::new(dimension, support, mass).map_err(|error| {
            MemoryError::corrupt("episode snapshot", format!("belief is not a distribution: {error:?}"))
        })?;
        let present = cursor.u8()?;
        let action = cursor.u32()?;
        let prev_action = match present {
            0 => None,
            1 => Some(action),
            other => {
                return Err(MemoryError::corrupt(
                    "episode snapshot",
                    format!("previous-action flag {other} is not 0/1"),
                ));
            }
        };
        let log_evidence = cursor.f64()?;
        let steps = cursor.u64()?;
        let engine_rng = cursor.u64()?;
        let env_rng = cursor.u64()?;
        let eta = cursor.f64()?;
        if cursor.remaining() != 0 {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                format!("{} trailing bytes", cursor.remaining()),
            ));
        }
        let snapshot = Self {
            belief,
            prev_action,
            log_evidence,
            steps,
            engine_rng,
            env_rng,
            eta,
        };
        validate(&snapshot)?;
        Ok(snapshot)
    }

    /// Writes the snapshot to `path` atomically.
    pub fn write(&self, path: &std::path::Path) -> MemoryResult<()> {
        write_atomic(path, &self.encode()?)
    }

    /// Reads a snapshot; `None` when the file is absent.
    pub fn read(path: &std::path::Path) -> MemoryResult<Option<Self>> {
        match std::fs::read(path) {
            Ok(bytes) => Ok(Some(Self::decode(&bytes)?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(MemoryError::io("reading episode snapshot", source)),
        }
    }

    /// Composes this snapshot with the `EMST` v2 emotion state into the engine's
    /// own [`EngineSnapshot`], cross-checking `eta` and the belief dimension
    /// against `n_states` (design §6.2 / §6.3).
    ///
    /// # Errors
    /// [`MemoryError::Corrupt`] when `eta` disagrees between the two stores or the
    /// belief dimension is not the model's state count.
    pub fn restore(&self, emotion: &EmotionSnapshot, n_states: usize) -> MemoryResult<EngineSnapshot> {
        if self.eta.to_bits() != emotion.eta.to_bits() {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                format!(
                    "eta {} in ESNP disagrees with {} in EMST",
                    self.eta, emotion.eta
                ),
            ));
        }
        if self.belief.dimension() != n_states {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                format!(
                    "belief dimension {} does not match the model's {} states",
                    self.belief.dimension(),
                    n_states
                ),
            ));
        }
        Ok(EngineSnapshot {
            belief: self.belief.clone(),
            prev_action: self.prev_action,
            log_evidence: self.log_evidence,
            steps: self.steps,
            continuous: emotion.engine,
            expected_precision: emotion.expected_precision,
            inferred_precision: emotion.inferred_precision,
            rng: self.engine_rng,
        })
    }
}

/// The engine-free projection of the loop state, for callers that only need the
/// continuous half (never used to restore on its own).
pub fn continuous_half(emotion: &EmotionSnapshot) -> EngineState {
    emotion.engine
}

fn validate(snapshot: &EpisodeSnapshot) -> MemoryResult<()> {
    if !snapshot.log_evidence.is_finite() {
        return Err(MemoryError::Invalid(
            "episode snapshot: log_evidence must be finite",
        ));
    }
    if !snapshot.eta.is_finite() || snapshot.eta < 0.0 {
        return Err(MemoryError::Invalid(
            "episode snapshot: eta must be finite and non-negative",
        ));
    }
    if snapshot.belief.is_empty() {
        return Err(MemoryError::Invalid(
            "episode snapshot: belief must carry mass",
        ));
    }
    Ok(())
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

    fn take(&mut self, count: usize) -> MemoryResult<&'a [u8]> {
        if self.remaining() < count {
            return Err(MemoryError::corrupt(
                "episode snapshot",
                "truncated payload",
            ));
        }
        let slice = &self.bytes[self.at..self.at + count];
        self.at += count;
        Ok(slice)
    }

    fn u8(&mut self) -> MemoryResult<u8> {
        Ok(self.take(1)?[0])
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

    fn f64(&mut self) -> MemoryResult<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::emotion::DEFAULT_ETA;
    use active_inference::emotion_coupling::{CouplingConfig, default_affective_params};

    fn emotion(eta: f64) -> EmotionSnapshot {
        EmotionSnapshot::with_config(
            EngineState {
                t: 3.0,
                u: [0.1, 0.2],
                m: [0.3, -0.4],
                p: [[0.2, 0.01], [0.01, 0.3]],
                log_likelihood: -1.5,
            },
            1.1,
            0.9,
            eta,
            CouplingConfig::default(),
            default_affective_params(),
        )
    }

    fn snapshot() -> EpisodeSnapshot {
        EpisodeSnapshot {
            belief: SparseVec::from_pairs(4, [(0, 0.25), (2, 0.75)]).unwrap(),
            prev_action: Some(1),
            log_evidence: -2.5,
            steps: 17,
            engine_rng: 0xDEAD_BEEF,
            env_rng: 99,
            eta: DEFAULT_ETA,
        }
    }

    #[test]
    fn snapshot_roundtrips_bitwise() {
        let snapshot = snapshot();
        let bytes = snapshot.encode().unwrap();
        assert_eq!(&bytes[..4], b"ESNP");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), 1);
        let decoded = EpisodeSnapshot::decode(&bytes).unwrap();
        assert_eq!(decoded, snapshot);
        assert_eq!(decoded.belief.mass(), snapshot.belief.mass());
    }

    #[test]
    fn absent_previous_action_roundtrips() {
        let mut snapshot = snapshot();
        snapshot.prev_action = None;
        let decoded = EpisodeSnapshot::decode(&snapshot.encode().unwrap()).unwrap();
        assert_eq!(decoded.prev_action, None);
    }

    #[test]
    fn restore_composes_both_stores() {
        let snapshot = snapshot();
        let emotion = emotion(DEFAULT_ETA);
        let engine = snapshot.restore(&emotion, 4).unwrap();
        assert_eq!(engine.belief, snapshot.belief);
        assert_eq!(engine.prev_action, Some(1));
        assert_eq!(engine.log_evidence, -2.5);
        assert_eq!(engine.steps, 17);
        assert_eq!(engine.rng, 0xDEAD_BEEF);
        assert_eq!(engine.continuous, emotion.engine);
        assert_eq!(engine.expected_precision, emotion.expected_precision);
        assert_eq!(engine.inferred_precision, emotion.inferred_precision);
    }

    #[test]
    fn restore_refuses_eta_disagreement_and_wrong_dimension() {
        let snapshot = snapshot();
        assert!(snapshot.restore(&emotion(0.25), 4).is_err());
        assert!(snapshot.restore(&emotion(DEFAULT_ETA), 5).is_err());
    }

    #[test]
    fn corruption_is_detected() {
        let bytes = snapshot().encode().unwrap();
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        assert!(EpisodeSnapshot::decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'Z';
        assert!(EpisodeSnapshot::decode(&bad).is_err());
        let mut bad = bytes;
        bad[4..6].copy_from_slice(&7u16.to_be_bytes());
        assert!(matches!(
            EpisodeSnapshot::decode(&bad),
            Err(MemoryError::Version { .. })
        ));
    }

    #[test]
    fn non_finite_values_never_encode() {
        let mut snapshot = snapshot();
        snapshot.log_evidence = f64::NAN;
        assert!(snapshot.encode().is_err());
        let mut snapshot = snapshot();
        snapshot.eta = f64::INFINITY;
        assert!(snapshot.encode().is_err());
    }
}
