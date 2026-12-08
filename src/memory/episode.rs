//! The typed episode record: schema, deterministic codec, and queryable keys.
//!
//! One [`Episode`] is written per decision step (memory spec §6). The encoding is
//! a small, deterministic, big-endian byte string with its own magic (`EP01`) so
//! a raw record can be validated independently of the store that frames it
//! (`LEP1`, memory spec §9.3).
//!
//! Nothing here touches the filesystem: [`Episode`] is a value type, and every
//! limit is enforced at encode time so an oversized record can never reach a
//! store.

use std::fmt;

use super::error::MemoryError;

/// Magic of a raw episode record.
pub const EPISODE_MAGIC: [u8; 4] = *b"EP01";
/// Current episode schema version.
pub const SCHEMA_VERSION: u8 = 1;
/// Maximum length of `context`, `observation`, and `world_outcome`.
pub const MAX_FIELD_BYTES: usize = 64;
/// Maximum number of sensory trace ids linked to one episode.
pub const MAX_TRACES: usize = 8;
/// Maximum encoded episode size (the long-term engine's value limit).
pub const MAX_ENCODED_BYTES: usize = 1024;
/// Maximum episode key length (the long-term engine's key limit).
pub const MAX_KEY_BYTES: usize = 256;

/// Bit 0 of [`Episode::flags`]: the step was a probe (test without teaching).
pub const FLAG_PROBE: u16 = 1 << 0;
/// Bit 1 of [`Episode::flags`]: no teacher signal was delivered.
pub const FLAG_NO_TEACHER: u16 = 1 << 1;

/// One decision step, persisted.
///
/// The world outcome and the teacher signal are separate fields even when they
/// are correlated in the first lesson (memory spec M-06): the environment's
/// observation and the teacher's non-linguistic comfort/discomfort code are
/// independently addressable.
#[derive(Clone, Debug, PartialEq)]
pub struct Episode {
    /// Schema version; always [`SCHEMA_VERSION`] for records written here.
    pub schema_version: u8,
    /// Lesson stage: 0 = feeling, 1 = 1D contingency/value.
    pub stage: u8,
    /// Bit flags; see [`FLAG_PROBE`] and [`FLAG_NO_TEACHER`].
    pub flags: u16,
    /// Zero-based trial index within the stage.
    pub trial: u32,
    /// Zero-based step index within the trial.
    pub step: u32,
    /// Decision instant, nanoseconds (the lesson clock).
    pub at_ns: u64,
    /// The cue or condition identifying the current lesson situation (opaque bytes).
    pub context: Vec<u8>,
    /// The observation the agent acted on (opaque bytes).
    pub observation: Vec<u8>,
    /// The action the agent selected.
    pub action: u16,
    /// What the environment produced in response.
    pub world_outcome: Vec<u8>,
    /// What the teacher delivered: opaque signed code (`-1`/`0`/`+1` in the first lessons).
    pub teacher_signal: i16,
    /// Sensory trace of the teacher signal, when one was delivered.
    pub teacher_trace_id: Option<u64>,
    /// `ln(expected_precision)` from the AIMEE affect loop.
    pub valence: f64,
    /// Expected (valence) precision `γ̄`.
    pub expected_precision: f64,
    /// Inferred precision `γ̂` read back from the continuous emotion engine.
    pub inferred_precision: f64,
    /// Affective charge `AC`.
    pub charge: f64,
    /// Whether the step's outcome was the preferred one.
    pub success: bool,
    /// Sensory traces linked to this step (`<= 8`).
    pub trace_ids: Vec<u64>,
}

impl Default for Episode {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            stage: 0,
            flags: 0,
            trial: 0,
            step: 0,
            at_ns: 0,
            context: Vec::new(),
            observation: Vec::new(),
            action: 0,
            world_outcome: Vec::new(),
            teacher_signal: 0,
            teacher_trace_id: None,
            valence: 0.0,
            expected_precision: 1.0,
            inferred_precision: 1.0,
            charge: 0.0,
            success: false,
            trace_ids: Vec::new(),
        }
    }
}

impl Episode {
    /// A record positioned at one decision step with every other field defaulted.
    pub fn new(stage: u8, trial: u32, step: u32, at_ns: u64, context: impl Into<Vec<u8>>) -> Self {
        Self {
            stage,
            trial,
            step,
            at_ns,
            context: context.into(),
            ..Self::default()
        }
    }

    /// Sets the probe flag and returns the record.
    #[must_use]
    pub fn probe(mut self, probe: bool) -> Self {
        if probe {
            self.flags |= FLAG_PROBE;
        } else {
            self.flags &= !FLAG_PROBE;
        }
        self
    }

    /// Sets the "no teacher" flag and returns the record.
    #[must_use]
    pub fn no_teacher(mut self, none: bool) -> Self {
        if none {
            self.flags |= FLAG_NO_TEACHER;
        } else {
            self.flags &= !FLAG_NO_TEACHER;
        }
        self
    }

    /// Whether this step was a probe.
    pub const fn is_probe(&self) -> bool {
        self.flags & FLAG_PROBE != 0
    }

    /// Whether this step carried no teacher signal.
    pub const fn is_untaught(&self) -> bool {
        self.flags & FLAG_NO_TEACHER != 0
    }

    /// Age of this episode at `now_ns`, saturating at zero.
    pub const fn age_ns(&self, now_ns: u64) -> u64 {
        now_ns.saturating_sub(self.at_ns)
    }

    /// The queryable identity of this episode (memory spec §6.3).
    ///
    /// ```text
    /// stage/{stage:02}/ctx/{context_hex}/t/{at_ns:020}/trial/{trial:08}/step/{step:06}
    /// ```
    ///
    /// `context_hex` is lowercase hexadecimal; an empty context is `-`. Zero
    /// padding makes lexical order equal time order inside a stage/context.
    pub fn key(&self) -> Vec<u8> {
        let context = if self.context.is_empty() {
            "-".to_owned()
        } else {
            hex_encode(&self.context)
        };
        format!(
            "stage/{:02}/ctx/{}/t/{:020}/trial/{:08}/step/{:06}",
            self.stage, context, self.at_ns, self.trial, self.step
        )
        .into_bytes()
    }

    /// Query prefix selecting every episode of `stage`.
    pub fn stage_prefix(stage: u8) -> Vec<u8> {
        format!("stage/{stage:02}/").into_bytes()
    }

    /// Query prefix selecting every episode of `stage` in one context.
    pub fn context_prefix(stage: u8, context: &[u8]) -> Vec<u8> {
        let context = if context.is_empty() {
            "-".to_owned()
        } else {
            hex_encode(context)
        };
        format!("stage/{stage:02}/ctx/{context}/").into_bytes()
    }

    /// Encodes the record as `EP01` bytes (memory spec §6.2).
    ///
    /// Every limit is checked before a single byte is written.
    pub fn to_bytes(&self) -> Result<Vec<u8>, MemoryError> {
        self.validate()?;
        let mut buf = Vec::with_capacity(160);
        buf.extend_from_slice(&EPISODE_MAGIC);
        buf.push(self.schema_version);
        buf.push(self.stage);
        put_u16(&mut buf, self.flags);
        put_u32(&mut buf, self.trial);
        put_u32(&mut buf, self.step);
        put_u64(&mut buf, self.at_ns);
        put_bytes(&mut buf, "context", &self.context)?;
        put_bytes(&mut buf, "observation", &self.observation)?;
        put_u16(&mut buf, self.action);
        put_bytes(&mut buf, "world_outcome", &self.world_outcome)?;
        put_i16(&mut buf, self.teacher_signal);
        put_u64(&mut buf, self.teacher_trace_id.unwrap_or(0));
        put_f64(&mut buf, self.valence);
        put_f64(&mut buf, self.expected_precision);
        put_f64(&mut buf, self.inferred_precision);
        put_f64(&mut buf, self.charge);
        buf.push(u8::from(self.success));
        buf.push(self.trace_ids.len() as u8);
        for id in &self.trace_ids {
            put_u64(&mut buf, *id);
        }
        if buf.len() > MAX_ENCODED_BYTES {
            return Err(MemoryError::Limit {
                what: "episode",
                limit: MAX_ENCODED_BYTES,
                found: buf.len(),
            });
        }
        Ok(buf)
    }

    /// Decodes `EP01` bytes, rejecting unknown schema versions and trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MemoryError> {
        let mut cursor = Cursor::new(bytes);
        let magic = cursor.take(4, "episode magic")?;
        if magic != EPISODE_MAGIC {
            return Err(MemoryError::Corrupt {
                store: "episode",
                detail: format!("bad magic {:02x?}, expected EP01", magic),
            });
        }
        let schema_version = cursor.u8("schema_version")?;
        if schema_version != SCHEMA_VERSION {
            return Err(MemoryError::Version {
                store: "episode",
                found: u16::from(schema_version),
                supported: u16::from(SCHEMA_VERSION),
            });
        }
        let stage = cursor.u8("stage")?;
        let flags = cursor.u16("flags")?;
        let trial = cursor.u32("trial")?;
        let step = cursor.u32("step")?;
        let at_ns = cursor.u64("at_ns")?;
        let context = cursor.bytes("context")?;
        let observation = cursor.bytes("observation")?;
        let action = cursor.u16("action")?;
        let world_outcome = cursor.bytes("world_outcome")?;
        let teacher_signal = cursor.i16("teacher_signal")?;
        let teacher_trace_id = match cursor.u64("teacher_trace_id")? {
            0 => None,
            id => Some(id),
        };
        let valence = cursor.f64("valence")?;
        let expected_precision = cursor.f64("expected_precision")?;
        let inferred_precision = cursor.f64("inferred_precision")?;
        let charge = cursor.f64("charge")?;
        let success = cursor.u8("success")? != 0;
        let trace_count = usize::from(cursor.u8("trace_count")?);
        if trace_count > MAX_TRACES {
            return Err(MemoryError::Limit {
                what: "trace_count",
                limit: MAX_TRACES,
                found: trace_count,
            });
        }
        let mut trace_ids = Vec::with_capacity(trace_count);
        for _ in 0..trace_count {
            trace_ids.push(cursor.u64("trace_id")?);
        }
        if cursor.remaining() != 0 {
            return Err(MemoryError::Corrupt {
                store: "episode",
                detail: format!("{} trailing bytes after record", cursor.remaining()),
            });
        }
        let episode = Self {
            schema_version,
            stage,
            flags,
            trial,
            step,
            at_ns,
            context,
            observation,
            action,
            world_outcome,
            teacher_signal,
            teacher_trace_id,
            valence,
            expected_precision,
            inferred_precision,
            charge,
            success,
            trace_ids,
        };
        episode.validate()?;
        Ok(episode)
    }

    /// Validates every scalar and byte-string limit without encoding.
    pub fn validate(&self) -> Result<(), MemoryError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(MemoryError::Version {
                store: "episode",
                found: u16::from(self.schema_version),
                supported: u16::from(SCHEMA_VERSION),
            });
        }
        for (name, field) in [
            ("context", &self.context),
            ("observation", &self.observation),
            ("world_outcome", &self.world_outcome),
        ] {
            if field.len() > MAX_FIELD_BYTES {
                return Err(MemoryError::Limit {
                    what: name,
                    limit: MAX_FIELD_BYTES,
                    found: field.len(),
                });
            }
        }
        if self.trace_ids.len() > MAX_TRACES {
            return Err(MemoryError::Limit {
                what: "trace_ids",
                limit: MAX_TRACES,
                found: self.trace_ids.len(),
            });
        }
        if self.trace_ids.contains(&0) {
            return Err(MemoryError::Corrupt {
                store: "episode",
                detail: "trace ids must be nonzero".to_owned(),
            });
        }
        if self.teacher_trace_id == Some(0) {
            return Err(MemoryError::Corrupt {
                store: "episode",
                detail: "teacher trace id 0 is reserved for \"no trace\"".to_owned(),
            });
        }
        for (name, value) in [
            ("valence", self.valence),
            ("expected_precision", self.expected_precision),
            ("inferred_precision", self.inferred_precision),
            ("charge", self.charge),
        ] {
            if !value.is_finite() {
                return Err(MemoryError::Corrupt {
                    store: "episode",
                    detail: format!("{name} is not finite"),
                });
            }
        }
        if self.key().len() > MAX_KEY_BYTES {
            return Err(MemoryError::Limit {
                what: "episode key",
                limit: MAX_KEY_BYTES,
                found: self.key().len(),
            });
        }
        Ok(())
    }
}

impl fmt::Display for Episode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "episode(stage {}, trial {}, step {}, at {} ns, action {}, outcome {:?}, teacher {})",
            self.stage,
            self.trial,
            self.step,
            self.at_ns,
            self.action,
            String::from_utf8_lossy(&self.world_outcome),
            self.teacher_signal
        )
    }
}

/// Lowercase hexadecimal encoding (`context_hex` in episode keys).
pub fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// Decodes lowercase or uppercase hexadecimal, rejecting odd lengths and bad digits.
pub fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut index = 0;
    while index < bytes.len() {
        let high = hex_digit(bytes[index])?;
        let low = hex_digit(bytes[index + 1])?;
        out.push((high << 4) | low);
        index += 2;
    }
    Some(out)
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn put_u16(buf: &mut Vec<u8>, value: u16) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn put_i16(buf: &mut Vec<u8>, value: i16) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn put_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn put_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_be_bytes());
}

fn put_f64(buf: &mut Vec<u8>, value: f64) {
    buf.extend_from_slice(&value.to_bits().to_be_bytes());
}

fn put_bytes(buf: &mut Vec<u8>, name: &'static str, value: &[u8]) -> Result<(), MemoryError> {
    if value.len() > MAX_FIELD_BYTES {
        return Err(MemoryError::Limit {
            what: name,
            limit: MAX_FIELD_BYTES,
            found: value.len(),
        });
    }
    put_u16(buf, value.len() as u16);
    buf.extend_from_slice(value);
    Ok(())
}

/// Bounds-checked read cursor over a borrowed byte slice.
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn take(&mut self, count: usize, what: &'static str) -> Result<&'a [u8], MemoryError> {
        if self.remaining() < count {
            return Err(MemoryError::Corrupt {
                store: "episode",
                detail: format!("truncated while reading {what}"),
            });
        }
        let slice = &self.bytes[self.at..self.at + count];
        self.at += count;
        Ok(slice)
    }

    pub(crate) fn u8(&mut self, what: &'static str) -> Result<u8, MemoryError> {
        Ok(self.take(1, what)?[0])
    }

    pub(crate) fn u16(&mut self, what: &'static str) -> Result<u16, MemoryError> {
        let slice = self.take(2, what)?;
        Ok(u16::from_be_bytes([slice[0], slice[1]]))
    }

    pub(crate) fn i16(&mut self, what: &'static str) -> Result<i16, MemoryError> {
        let slice = self.take(2, what)?;
        Ok(i16::from_be_bytes([slice[0], slice[1]]))
    }

    pub(crate) fn u32(&mut self, what: &'static str) -> Result<u32, MemoryError> {
        let slice = self.take(4, what)?;
        Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    pub(crate) fn u64(&mut self, what: &'static str) -> Result<u64, MemoryError> {
        let slice = self.take(8, what)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(slice);
        Ok(u64::from_be_bytes(array))
    }

    pub(crate) fn f64(&mut self, what: &'static str) -> Result<f64, MemoryError> {
        Ok(f64::from_bits(self.u64(what)?))
    }

    pub(crate) fn bytes(&mut self, what: &'static str) -> Result<Vec<u8>, MemoryError> {
        let len = usize::from(self.u16(what)?);
        if len > MAX_FIELD_BYTES {
            return Err(MemoryError::Limit {
                what,
                limit: MAX_FIELD_BYTES,
                found: len,
            });
        }
        Ok(self.take(len, what)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Episode {
        Episode {
            schema_version: SCHEMA_VERSION,
            stage: 1,
            flags: FLAG_PROBE,
            trial: 7,
            step: 3,
            at_ns: 42_000_000_000,
            context: b"cue:red".to_vec(),
            observation: b"good".to_vec(),
            action: 1,
            world_outcome: b"bad".to_vec(),
            teacher_signal: 1,
            teacher_trace_id: Some(99),
            valence: 0.125,
            expected_precision: 1.133_148_458_452_110_3,
            inferred_precision: 0.875,
            charge: -0.03125,
            success: false,
            trace_ids: vec![11, 12, 13],
        }
    }

    #[test]
    fn episode_roundtrip() {
        let episode = sample();
        let bytes = episode.to_bytes().expect("encode");
        let decoded = Episode::from_bytes(&bytes).expect("decode");
        assert_eq!(decoded, episode);
        assert!(episode.is_probe());
        assert!(!episode.is_untaught());
    }

    #[test]
    fn episode_defaults_roundtrip_with_empty_fields() {
        let episode = Episode::new(0, 0, 0, 0, Vec::new());
        let decoded = Episode::from_bytes(&episode.to_bytes().unwrap()).unwrap();
        assert_eq!(decoded, episode);
        assert_eq!(
            decoded.key(),
            b"stage/00/ctx/-/t/00000000000000000000/trial/00000000/step/000000"
        );
    }

    #[test]
    fn world_outcome_and_teacher_signal_are_independent() {
        // M-06: a bad world outcome with a comfort signal survives round-trip.
        let mut episode = sample();
        episode.world_outcome = b"bad".to_vec();
        episode.teacher_signal = 1;
        let decoded = Episode::from_bytes(&episode.to_bytes().unwrap()).unwrap();
        assert_eq!(decoded.world_outcome, b"bad");
        assert_eq!(decoded.teacher_signal, 1);
    }

    #[test]
    fn episode_rejects_oversize_fields() {
        let mut episode = sample();
        episode.context = vec![b'x'; MAX_FIELD_BYTES + 1];
        assert!(matches!(
            episode.to_bytes(),
            Err(MemoryError::Limit {
                what: "context",
                ..
            })
        ));

        let mut episode = sample();
        episode.observation = vec![b'x'; MAX_FIELD_BYTES + 1];
        assert!(matches!(
            episode.to_bytes(),
            Err(MemoryError::Limit {
                what: "observation",
                ..
            })
        ));

        let mut episode = sample();
        episode.world_outcome = vec![b'x'; MAX_FIELD_BYTES + 1];
        assert!(matches!(
            episode.to_bytes(),
            Err(MemoryError::Limit {
                what: "world_outcome",
                ..
            })
        ));

        let mut episode = sample();
        episode.trace_ids = (1..=(MAX_TRACES as u64 + 1)).collect();
        assert!(matches!(
            episode.to_bytes(),
            Err(MemoryError::Limit {
                what: "trace_ids",
                ..
            })
        ));
    }

    #[test]
    fn episode_rejects_unknown_schema_version() {
        let mut bytes = sample().to_bytes().unwrap();
        bytes[4] = 9;
        assert!(matches!(
            Episode::from_bytes(&bytes),
            Err(MemoryError::Version { found: 9, .. })
        ));
    }

    #[test]
    fn episode_rejects_bad_magic_and_trailing_bytes() {
        let mut bytes = sample().to_bytes().unwrap();
        bytes[0] = b'X';
        assert!(matches!(
            Episode::from_bytes(&bytes),
            Err(MemoryError::Corrupt { .. })
        ));

        let mut bytes = sample().to_bytes().unwrap();
        bytes.push(0);
        assert!(matches!(
            Episode::from_bytes(&bytes),
            Err(MemoryError::Corrupt { .. })
        ));
    }

    #[test]
    fn episode_encoded_size_stays_under_the_value_limit() {
        let mut episode = sample();
        episode.context = vec![b'c'; MAX_FIELD_BYTES];
        episode.observation = vec![b'o'; MAX_FIELD_BYTES];
        episode.world_outcome = vec![b'w'; MAX_FIELD_BYTES];
        episode.trace_ids = (1..=MAX_TRACES as u64).collect();
        let bytes = episode.to_bytes().unwrap();
        assert!(bytes.len() <= MAX_ENCODED_BYTES, "{}", bytes.len());
    }

    #[test]
    fn key_format_stable() {
        let mut episode = Episode::new(1, 2, 3, 4_000_000_000, b"ab");
        episode.trace_ids.clear();
        assert_eq!(
            episode.key(),
            b"stage/01/ctx/6162/t/00000000004000000000/trial/00000002/step/000003"
        );
        assert_eq!(Episode::stage_prefix(1), b"stage/01/");
        assert_eq!(Episode::context_prefix(1, b"ab"), b"stage/01/ctx/6162/");
        assert!(episode.key().len() <= MAX_KEY_BYTES);
    }

    #[test]
    fn hex_roundtrip() {
        let bytes = [0u8, 1, 15, 16, 127, 128, 255];
        assert_eq!(hex_encode(&bytes), "00010f107f80ff");
        assert_eq!(hex_decode("00010F107f80ff").unwrap(), bytes);
        assert_eq!(hex_decode("abc"), None);
        assert_eq!(hex_decode("zz"), None);
    }
}
