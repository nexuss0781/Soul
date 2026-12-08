//! The continuous emotion engine's maintained state (`EMST`) — the third part of
//! an exact resume.
//!
//! `AIWM` restores the *model* and `ALPH1` restores the *learning evidence*, but
//! the closed affective loop is a second stateful subsystem: the continuous
//! `emotion-engine` maintains `(t, u, m, P, ℓ)` plus the discrete precision pair
//! `(γ̄, γ̂)`. Without that state a resumed run restarts the affect loop from its
//! prior, so the next decision is not the one the uninterrupted run would have
//! taken.
//!
//! This module defines the durable form of that state. It is deliberately a
//! separate file with its own magic:
//!
//! ```text
//! magic "EMST" | version u16 | flags u16 | t f64 | u[2] f64 | m[2] f64 |
//! P[4] f64   | log_likelihood f64 | expected_precision f64 |
//! inferred_precision f64 | FNV-1a 64 checksum
//! ```
//!
//! All scalars are big-endian IEEE-754 bit patterns, so a restored state is
//! bit-identical to the snapshotted one. Validation happens on decode *and*
//! again inside `emotion_engine::Engine::with_state`, which re-checks the
//! covariance against the declared tolerance and refuses a corrupted snapshot.

use active_inference::continuous::EngineState;

use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the emotion-state file.
pub const EMOTION_MAGIC: [u8; 4] = *b"EMST";
/// Version this build writes and reads.
pub const EMOTION_VERSION: u16 = 1;
/// Fixed payload length: `t`, `u`, `m`, `P`, `ℓ`, `γ̄`, `γ̂` = 12 scalars.
pub const EMOTION_PAYLOAD_LEN: usize = 12 * 8;
/// Header: magic 4 + version 2 + flags 2 + checksum 8.
pub const EMOTION_HEADER_LEN: usize = 16;
/// Total encoded length.
pub const EMOTION_ENCODED_LEN: usize = EMOTION_HEADER_LEN + EMOTION_PAYLOAD_LEN;

/// The full affective-loop state: the continuous engine's tuple plus the
/// discrete precision pair the loop carries between steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmotionSnapshot {
    /// Continuous engine state `(t, u, m, P, ℓ)`.
    pub engine: EngineState,
    /// Discrete expected (valence) precision `γ̄`.
    pub expected_precision: f64,
    /// Discrete inferred precision `γ̂` read back from the continuous engine.
    pub inferred_precision: f64,
}

impl EmotionSnapshot {
    /// Builds a snapshot from the continuous state and the discrete precisions.
    pub const fn new(
        engine: EngineState,
        expected_precision: f64,
        inferred_precision: f64,
    ) -> Self {
        Self {
            engine,
            expected_precision,
            inferred_precision,
        }
    }

    /// Encodes the snapshot as `EMST` bytes.
    ///
    /// # Errors
    ///
    /// [`MemoryError::Invalid`] when any value is not finite — a non-finite state
    /// must never reach a file, because it could not be restored.
    pub fn encode(&self) -> MemoryResult<Vec<u8>> {
        validate(self)?;
        let mut bytes = Vec::with_capacity(EMOTION_ENCODED_LEN);
        bytes.extend_from_slice(&EMOTION_MAGIC);
        bytes.extend_from_slice(&EMOTION_VERSION.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        for value in self.scalars() {
            bytes.extend_from_slice(&value.to_bits().to_be_bytes());
        }
        let checksum = fnv1a64(&bytes[EMOTION_HEADER_LEN..]);
        let header_at = 8;
        bytes[header_at..header_at + 8].copy_from_slice(&checksum.to_be_bytes());
        Ok(bytes)
    }

    /// Decodes `EMST` bytes, rejecting bad magic, versions, lengths and checksums.
    ///
    /// # Errors
    ///
    /// [`MemoryError::Corrupt`] for a malformed file, [`MemoryError::Version`]
    /// for an unknown major version.
    pub fn decode(bytes: &[u8]) -> MemoryResult<Self> {
        if bytes.len() < EMOTION_HEADER_LEN {
            return Err(MemoryError::corrupt(
                "emotion state",
                format!("file is {} bytes, shorter than the header", bytes.len()),
            ));
        }
        if bytes[..4] != EMOTION_MAGIC {
            return Err(MemoryError::corrupt(
                "emotion state",
                format!("bad magic {:02x?}, expected EMST", &bytes[..4]),
            ));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != EMOTION_VERSION {
            return Err(MemoryError::Version {
                store: "emotion state",
                found: version,
                supported: EMOTION_VERSION,
            });
        }
        if bytes.len() != EMOTION_ENCODED_LEN {
            return Err(MemoryError::corrupt(
                "emotion state",
                format!(
                    "file is {} bytes, expected {}",
                    bytes.len(),
                    EMOTION_ENCODED_LEN
                ),
            ));
        }
        let payload = &bytes[EMOTION_HEADER_LEN..];
        let recorded = u64::from_be_bytes(bytes[8..16].try_into().expect("8 bytes"));
        if fnv1a64(payload) != recorded {
            return Err(MemoryError::corrupt(
                "emotion state",
                format!(
                    "payload checksum {} does not match header {}",
                    checksum_hex(fnv1a64(payload)),
                    checksum_hex(recorded)
                ),
            ));
        }
        let value = |index: usize| -> f64 {
            let at = index * 8;
            let mut array = [0u8; 8];
            array.copy_from_slice(&payload[at..at + 8]);
            f64::from_bits(u64::from_be_bytes(array))
        };
        let snapshot = Self {
            engine: EngineState {
                t: value(0),
                u: [value(1), value(2)],
                m: [value(3), value(4)],
                p: [[value(5), value(6)], [value(7), value(8)]],
                log_likelihood: value(9),
            },
            expected_precision: value(10),
            inferred_precision: value(11),
        };
        validate(&snapshot)?;
        Ok(snapshot)
    }

    /// Writes the snapshot to `path` atomically.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`] and [`MemoryError::Io`].
    pub fn write(&self, path: &std::path::Path) -> MemoryResult<()> {
        write_atomic(path, &self.encode()?)
    }

    /// Reads a snapshot from `path`; `None` when the file is absent.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`] and [`MemoryError::Io`].
    pub fn read(path: &std::path::Path) -> MemoryResult<Option<Self>> {
        match std::fs::read(path) {
            Ok(bytes) => Ok(Some(Self::decode(&bytes)?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(MemoryError::io("reading emotion state", source)),
        }
    }

    fn scalars(&self) -> [f64; 12] {
        [
            self.engine.t,
            self.engine.u[0],
            self.engine.u[1],
            self.engine.m[0],
            self.engine.m[1],
            self.engine.p[0][0],
            self.engine.p[0][1],
            self.engine.p[1][0],
            self.engine.p[1][1],
            self.engine.log_likelihood,
            self.expected_precision,
            self.inferred_precision,
        ]
    }
}

/// Encodes a snapshot as `EMST` bytes (free-function form).
///
/// # Errors
///
/// As [`EmotionSnapshot::encode`].
pub fn encode_emotion(snapshot: &EmotionSnapshot) -> MemoryResult<Vec<u8>> {
    snapshot.encode()
}

/// Decodes `EMST` bytes (free-function form).
///
/// # Errors
///
/// As [`EmotionSnapshot::decode`].
pub fn decode_emotion(bytes: &[u8]) -> MemoryResult<EmotionSnapshot> {
    EmotionSnapshot::decode(bytes)
}

fn validate(snapshot: &EmotionSnapshot) -> MemoryResult<()> {
    let mut values = snapshot.scalars().to_vec();
    values.push(snapshot.engine.t);
    for value in values {
        if !value.is_finite() {
            return Err(MemoryError::Invalid(
                "emotion state: every value must be finite",
            ));
        }
    }
    if snapshot.expected_precision <= 0.0 || snapshot.inferred_precision <= 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: precisions must be strictly positive",
        ));
    }
    if snapshot.engine.p[0][0] <= 0.0 || snapshot.engine.p[1][1] <= 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: covariance diagonal must be positive",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> EmotionSnapshot {
        EmotionSnapshot::new(
            EngineState {
                t: 7.5,
                u: [0.25, -0.5],
                m: [0.75, 0.125],
                p: [[0.5, 0.1], [0.1, 0.25]],
                log_likelihood: -3.25,
            },
            1.75,
            2.5,
        )
    }

    #[test]
    fn snapshot_roundtrips_bit_exactly() {
        let snapshot = sample();
        let bytes = snapshot.encode().unwrap();
        assert_eq!(bytes.len(), EMOTION_ENCODED_LEN);
        assert_eq!(&bytes[..4], b"EMST");
        let decoded = EmotionSnapshot::decode(&bytes).unwrap();
        assert_eq!(decoded, snapshot);
        assert_eq!(decoded.engine.t.to_bits(), snapshot.engine.t.to_bits());
    }

    #[test]
    fn corrupt_snapshots_are_rejected() {
        let bytes = sample().encode().unwrap();
        let mut bad = bytes.clone();
        bad[EMOTION_ENCODED_LEN - 1] ^= 0xFF;
        assert!(EmotionSnapshot::decode(&bad).is_err());

        let mut bad = bytes.clone();
        bad[..4].copy_from_slice(b"XXXX");
        assert!(EmotionSnapshot::decode(&bad).is_err());

        let mut bad = bytes;
        bad[4..6].copy_from_slice(&9u16.to_be_bytes());
        assert!(EmotionSnapshot::decode(&bad).is_err());
    }

    #[test]
    fn non_finite_states_never_reach_disk() {
        let mut snapshot = sample();
        snapshot.engine.m[0] = f64::NAN;
        assert!(snapshot.encode().is_err());
        let mut snapshot = sample();
        snapshot.expected_precision = 0.0;
        assert!(snapshot.encode().is_err());
    }

    #[test]
    fn file_roundtrip_and_absence() {
        let dir = std::env::temp_dir().join(format!(
            "soul-emotion-state-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("emotion.ebin");
        assert!(EmotionSnapshot::read(&path).unwrap().is_none());
        sample().write(&path).unwrap();
        assert_eq!(EmotionSnapshot::read(&path).unwrap().unwrap(), sample());
        let _ = std::fs::remove_dir_all(dir);
    }
}
