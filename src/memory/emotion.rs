//! The continuous emotion engine's maintained state (`EMST` v2) — the third part
//! of a whole-mind resume (unified design §6.2, D4).
//!
//! `AIWM` restores the *model* and `ALPH1` restores the *learning evidence*, but
//! the closed affective loop is a second stateful subsystem: the continuous
//! `emotion-engine` maintains `(t, u, m, P, ℓ)` plus the discrete precision pair
//! `(γ̄, γ̂)`, and it does so under a *configuration* (the coupling parameters,
//! `eta`) and *parameters* (`ModelParams`) that a resume must reproduce or the
//! next felt precision differs.
//!
//! ## v2 payload (38 big-endian `f64`, in order)
//!
//! ```text
//! t, u[2], m[2], P[4], ℓ, γ̄, γ̂                 (12 — the v1 payload, unchanged)
//! eta                                            ( 1)
//! CouplingConfig: dt, valence_gain,              ( 6)
//!                 measurement_noise, precision_scale,
//!                 precision_floor, precision_cap
//! ModelParams:    A[4], mu[2], L[4],              (19)
//!                 m0[2], P0[4], u0[2], t0
//! ```
//!
//! Header (unchanged from v1): magic `EMST` | version `u16` | flags `u16` |
//! FNV-1a 64 of the payload. Total v2 length is 16 + 304 = 320 bytes.
//!
//! ## v1 compatibility
//!
//! A v1 file (12-scalar payload, 112 bytes) still opens: the missing `eta`,
//! coupling configuration and continuous parameters are filled from the
//! canonical defaults ([`CouplingConfig::default`] and the crate's standard
//! affective dynamics), and [`EmotionSnapshot::decode`] reports `exact = false`
//! so a resume can label the checkpoint legacy instead of pretending it was
//! whole. The writer always emits v2.
//!
//! Validation: every value finite; precisions strictly positive; covariance
//! diagonal positive (as v1); plus config admissibility and
//! `ModelParams::validate` on the v2 path.

use active_inference::continuous::{EngineState, ModelParams};
use active_inference::emotion_coupling::{CouplingConfig, default_affective_params};

use super::error::{MemoryError, MemoryResult};
use super::format::{checksum_hex, fnv1a64, write_atomic};

/// Magic of the emotion-state file.
pub const EMOTION_MAGIC: [u8; 4] = *b"EMST";
/// Version this build writes (v1 is readable).
pub const EMOTION_VERSION: u16 = 2;
/// Version of the legacy 12-scalar payload.
pub const EMOTION_VERSION_V1: u16 = 1;
/// Number of payload scalars in v2.
pub const EMOTION_SCALARS_V2: usize = 38;
/// Number of payload scalars in v1.
pub const EMOTION_SCALARS_V1: usize = 12;
/// v2 payload length in bytes.
pub const EMOTION_PAYLOAD_LEN: usize = EMOTION_SCALARS_V2 * 8;
/// v1 payload length in bytes.
pub const EMOTION_PAYLOAD_LEN_V1: usize = EMOTION_SCALARS_V1 * 8;
/// Header: magic 4 + version 2 + flags 2 + checksum 8.
pub const EMOTION_HEADER_LEN: usize = 16;
/// Total encoded length of a v2 file.
pub const EMOTION_ENCODED_LEN: usize = EMOTION_HEADER_LEN + EMOTION_PAYLOAD_LEN;
/// Total encoded length of a v1 file (readable only).
pub const EMOTION_ENCODED_LEN_V1: usize = EMOTION_HEADER_LEN + EMOTION_PAYLOAD_LEN_V1;

/// The full affective-loop state: the continuous engine's tuple, the discrete
/// precision pair, the coupling configuration it ran under, the continuous
/// parameters, and the affective learning rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmotionSnapshot {
    /// Continuous engine state `(t, u, m, P, ℓ)`.
    pub engine: EngineState,
    /// Discrete expected (valence) precision `γ̄`.
    pub expected_precision: f64,
    /// Discrete inferred precision `γ̂` read back from the continuous engine.
    pub inferred_precision: f64,
    /// Affective update rate `eta` (the C6 loop's own rate).
    pub eta: f64,
    /// The coupling configuration the loop ran under.
    pub coupling: CouplingConfig,
    /// The continuous affective parameters.
    pub params: ModelParams,
    /// Whether every field came from the file (`true` for v2, `false` for a v1
    /// file whose config/params were defaulted).
    pub exact: bool,
}

impl EmotionSnapshot {
    /// Builds a **v1-equivalent** snapshot: the three v1 quantities plus the
    /// canonical configuration and parameters the loop defaults to.
    ///
    /// This is the constructor the lesson path uses when it captured only the
    /// loop state; the snapshot is still written as v2 (with the canonical
    /// config recorded explicitly instead of guessed at read time).
    pub fn new(
        engine: EngineState,
        expected_precision: f64,
        inferred_precision: f64,
    ) -> Self {
        Self::with_config(
            engine,
            expected_precision,
            inferred_precision,
            DEFAULT_ETA,
            CouplingConfig::default(),
            default_affective_params(),
        )
    }

    /// Builds a complete v2 snapshot.
    pub const fn with_config(
        engine: EngineState,
        expected_precision: f64,
        inferred_precision: f64,
        eta: f64,
        coupling: CouplingConfig,
        params: ModelParams,
    ) -> Self {
        Self {
            engine,
            expected_precision,
            inferred_precision,
            eta,
            coupling,
            params,
            exact: true,
        }
    }

    /// Builds a snapshot from an engine coupling snapshot triple.
    pub fn from_coupling(
        (engine, expected_precision, inferred_precision): (EngineState, f64, f64),
        eta: f64,
        coupling: CouplingConfig,
        params: ModelParams,
    ) -> Self {
        Self::with_config(
            engine,
            expected_precision,
            inferred_precision,
            eta,
            coupling,
            params,
        )
    }

    /// Encodes the snapshot as `EMST` **v2** bytes.
    ///
    /// # Errors
    ///
    /// [`MemoryError::Invalid`] when any value is not finite, when a precision is
    /// not strictly positive, when the covariance diagonal is not positive, or
    /// when the coupling configuration or continuous parameters are inadmissible.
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
        bytes[8..16].copy_from_slice(&checksum.to_be_bytes());
        Ok(bytes)
    }

    /// Decodes `EMST` bytes: v2 exactly, or v1 with `exact = false`.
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
        let payload_len = match version {
            EMOTION_VERSION => EMOTION_PAYLOAD_LEN,
            EMOTION_VERSION_V1 => EMOTION_PAYLOAD_LEN_V1,
            other => {
                return Err(MemoryError::Version {
                    store: "emotion state",
                    found: other,
                    supported: EMOTION_VERSION,
                });
            }
        };
        if bytes.len() != EMOTION_HEADER_LEN + payload_len {
            return Err(MemoryError::corrupt(
                "emotion state",
                format!(
                    "file is {} bytes, expected {} for version {version}",
                    bytes.len(),
                    EMOTION_HEADER_LEN + payload_len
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
                    recorded
                ),
            ));
        }
        let count = payload_len / 8;
        let value = |index: usize| -> f64 {
            let at = index * 8;
            let mut array = [0u8; 8];
            array.copy_from_slice(&payload[at..at + 8]);
            f64::from_bits(u64::from_be_bytes(array))
        };
        let engine = EngineState {
            t: value(0),
            u: [value(1), value(2)],
            m: [value(3), value(4)],
            p: [[value(5), value(6)], [value(7), value(8)]],
            log_likelihood: value(9),
        };
        let expected_precision = value(10);
        let inferred_precision = value(11);
        if count == EMOTION_SCALARS_V1 {
            let snapshot = Self::new(engine, expected_precision, inferred_precision);
            let snapshot = Self {
                exact: false,
                ..snapshot
            };
            validate_legacy(&snapshot)?;
            return Ok(snapshot);
        }
        let eta = value(12);
        let coupling = CouplingConfig {
            dt: value(13),
            valence_gain: value(14),
            measurement_noise: value(15),
            precision_scale: value(16),
            precision_floor: value(17),
            precision_cap: value(18),
        };
        let params = ModelParams::with_tolerance(
            [[value(19), value(20)], [value(21), value(22)]],
            [value(23), value(24)],
            [[value(25), value(26)], [value(27), value(28)]],
            [value(29), value(30)],
            [[value(31), value(32)], [value(33), value(34)]],
            [value(35), value(36)],
            value(37),
            default_affective_params().tolerance,
        );
        let snapshot = Self {
            engine,
            expected_precision,
            inferred_precision,
            eta,
            coupling,
            params,
            exact: true,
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

    /// The 38 payload scalars, in file order.
    fn scalars(&self) -> [f64; EMOTION_SCALARS_V2] {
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
            self.eta,
            self.coupling.dt,
            self.coupling.valence_gain,
            self.coupling.measurement_noise,
            self.coupling.precision_scale,
            self.coupling.precision_floor,
            self.coupling.precision_cap,
            self.params.a[0][0],
            self.params.a[0][1],
            self.params.a[1][0],
            self.params.a[1][1],
            self.params.mu[0],
            self.params.mu[1],
            self.params.l[0][0],
            self.params.l[0][1],
            self.params.l[1][0],
            self.params.l[1][1],
            self.params.m0[0],
            self.params.m0[1],
            self.params.p0[0][0],
            self.params.p0[0][1],
            self.params.p0[1][0],
            self.params.p0[1][1],
            self.params.u0[0],
            self.params.u0[1],
            self.params.t0,
        ]
    }
}

/// The canonical affective update rate (`EngineConfig::default().eta`).
pub const DEFAULT_ETA: f64 = 0.5;

/// Encodes a snapshot as `EMST` v2 bytes (free-function form).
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
    validate_loop(snapshot)?;
    if !snapshot.eta.is_finite() || snapshot.eta < 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: eta must be finite and non-negative",
        ));
    }
    let config = snapshot.coupling;
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: coupling dt must be finite and > 0",
        ));
    }
    if !config.measurement_noise.is_finite() || config.measurement_noise <= 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: coupling measurement_noise must be finite and > 0",
        ));
    }
    if !config.precision_scale.is_finite() || config.precision_scale <= 0.0 {
        return Err(MemoryError::Invalid(
            "emotion state: coupling precision_scale must be finite and > 0",
        ));
    }
    if !config.valence_gain.is_finite() {
        return Err(MemoryError::Invalid(
            "emotion state: coupling valence_gain must be finite",
        ));
    }
    if !config.precision_floor.is_finite()
        || !config.precision_cap.is_finite()
        || config.precision_floor <= 0.0
        || config.precision_floor > config.precision_cap
    {
        return Err(MemoryError::Invalid(
            "emotion state: coupling precision bounds must be finite with 0 < floor <= cap",
        ));
    }
    snapshot
        .params
        .validate()
        .map_err(|error| MemoryError::Invalid(leak_validation_message(&error)))?;
    Ok(())
}

fn validate_legacy(snapshot: &EmotionSnapshot) -> MemoryResult<()> {
    validate_loop(snapshot)
}

fn validate_loop(snapshot: &EmotionSnapshot) -> MemoryResult<()> {
    for value in snapshot.scalars() {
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

/// `MemoryError::Invalid` takes a `&'static str`, so the model-parameter error
/// is mapped onto the one stable message for that class of failure.
fn leak_validation_message(_error: &active_inference::continuous::Error) -> &'static str {
    "emotion state: continuous model parameters are inadmissible"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> EngineState {
        EngineState {
            t: 7.5,
            u: [0.25, -0.5],
            m: [0.75, 0.125],
            p: [[0.5, 0.1], [0.1, 0.25]],
            log_likelihood: -3.25,
        }
    }

    fn sample() -> EmotionSnapshot {
        EmotionSnapshot::with_config(
            state(),
            1.75,
            2.5,
            0.5,
            CouplingConfig {
                dt: 0.5,
                valence_gain: 0.75,
                measurement_noise: 0.3,
                precision_scale: 1.25,
                precision_floor: 0.01,
                precision_cap: 8.0,
            },
            default_affective_params(),
        )
    }

    #[test]
    fn v2_roundtrips_bit_exactly_including_config_and_params() {
        let snapshot = sample();
        let bytes = snapshot.encode().unwrap();
        assert_eq!(bytes.len(), EMOTION_ENCODED_LEN);
        assert_eq!(&bytes[..4], b"EMST");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), 2);
        let decoded = EmotionSnapshot::decode(&bytes).unwrap();
        assert_eq!(decoded, snapshot);
        assert!(decoded.exact);
        assert_eq!(decoded.engine.t.to_bits(), snapshot.engine.t.to_bits());
        assert_eq!(decoded.eta.to_bits(), 0.5f64.to_bits());
        assert_eq!(decoded.coupling, snapshot.coupling);
        assert_eq!(decoded.params, snapshot.params);
        assert_eq!(decoded.scalars().len(), 38);
    }

    #[test]
    fn v1_payload_opens_with_exact_false_and_defaulted_config() {
        let snapshot = sample();
        let v2 = snapshot.encode().unwrap();
        // Build a v1 image: header with version 1 and only the first 12 scalars.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&EMOTION_MAGIC);
        bytes.extend_from_slice(&EMOTION_VERSION_V1.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&v2[EMOTION_HEADER_LEN..EMOTION_HEADER_LEN + EMOTION_PAYLOAD_LEN_V1]);
        let checksum = fnv1a64(&bytes[EMOTION_HEADER_LEN..]);
        bytes[8..16].copy_from_slice(&checksum.to_be_bytes());
        assert_eq!(bytes.len(), EMOTION_ENCODED_LEN_V1);

        let decoded = EmotionSnapshot::decode(&bytes).unwrap();
        assert!(!decoded.exact, "a v1 file is not an exact resume");
        assert_eq!(decoded.engine, snapshot.engine);
        assert_eq!(decoded.expected_precision, snapshot.expected_precision);
        assert_eq!(decoded.inferred_precision, snapshot.inferred_precision);
        assert_eq!(decoded.eta, DEFAULT_ETA);
        assert_eq!(decoded.coupling, CouplingConfig::default());
        assert_eq!(decoded.params, default_affective_params());
        // Re-encoding a v1 record writes v2.
        let reencoded = decoded.encode().unwrap();
        assert_eq!(reencoded.len(), EMOTION_ENCODED_LEN);
        assert_eq!(&reencoded[..4], b"EMST");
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

        let mut bad = bytes.clone();
        bad[4..6].copy_from_slice(&9u16.to_be_bytes());
        assert!(EmotionSnapshot::decode(&bad).is_err());

        let mut bad = bytes;
        bad.truncate(EMOTION_ENCODED_LEN - 8);
        assert!(EmotionSnapshot::decode(&bad).is_err());
    }

    #[test]
    fn non_finite_or_inadmissible_states_never_reach_disk() {
        let mut snapshot = sample();
        snapshot.engine.m[0] = f64::NAN;
        assert!(snapshot.encode().is_err());

        let mut snapshot = sample();
        snapshot.expected_precision = 0.0;
        assert!(snapshot.encode().is_err());

        let mut snapshot = sample();
        snapshot.eta = f64::INFINITY;
        assert!(snapshot.encode().is_err());

        let mut snapshot = sample();
        snapshot.coupling.precision_floor = 0.0;
        assert!(snapshot.encode().is_err());

        let mut snapshot = sample();
        snapshot.coupling.precision_floor = 20.0;
        snapshot.coupling.precision_cap = 1.0;
        assert!(snapshot.encode().is_err());

        let mut snapshot = sample();
        snapshot.params.mu[0] = f64::NAN;
        assert!(snapshot.encode().is_err());

        // An inadmissible drift matrix (negative eigenvalue) is rejected too.
        let mut snapshot = sample();
        snapshot.params.a = [[-1.0, 0.0], [0.0, 1.0]];
        assert!(snapshot.encode().is_err());
    }

    #[test]
    fn file_roundtrip_and_absence() {
        let dir = std::env::temp_dir().join(format!(
            "soul-emotion-state-v2-{}-{:?}",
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
