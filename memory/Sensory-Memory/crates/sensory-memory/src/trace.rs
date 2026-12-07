//! Input and output units of sensory memory.
//!
//! * A [`Stimulus`] is what a sensor (or an upstream perception module) offers
//!   to sensory memory: an opaque, bounded payload plus routing metadata.
//! * A *trace* is the stored impression of a stimulus. It is observed either
//!   zero-copy through a [`TraceView`] (borrowing the slot arena) or as an
//!   owned [`Trace`].
//!
//! The payload is deliberately opaque: sensory memory holds *raw* impressions
//! prior to any categorisation (Sperling, 1960). Encoders/decoders for a given
//! modality (pixels, spectrogram frames, embedding vectors, tactile arrays)
//! are the responsibility of the producer and consumer, identified by
//! [`Stimulus::kind`].

use std::fmt;

use crate::modality::Modality;
use crate::time::Timestamp;

/// Globally unique, monotonically increasing identifier of a registered trace.
///
/// Identifiers are unique across modalities and survive persistence/recovery.
/// `0` is never a valid id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TraceId(u64);

impl TraceId {
    /// Builds an id from its raw value. Returns `None` for `0`.
    pub const fn new(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(TraceId(raw))
        }
    }

    /// Raw value.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for TraceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Bit flags attached to a trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TraceFlags(u16);

impl TraceFlags {
    /// No flags.
    pub const NONE: TraceFlags = TraceFlags(0);
    /// The trace has been selected by attention and transferred downstream.
    pub const ATTENDED: TraceFlags = TraceFlags(1 << 0);

    /// Mask of all flags defined by this version.
    pub const KNOWN: u16 = 0x0001;

    /// Raw bits.
    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Builds flags from raw bits (unknown bits are preserved).
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        TraceFlags(bits)
    }

    /// Whether all bits of `other` are set.
    #[inline]
    pub const fn contains(self, other: TraceFlags) -> bool {
        self.0 & other.0 == other.0
    }

    /// Union.
    #[inline]
    #[must_use]
    pub const fn with(self, other: TraceFlags) -> Self {
        TraceFlags(self.0 | other.0)
    }
}

/// A stimulus offered to sensory memory.
#[derive(Debug, Clone, Copy)]
pub struct Stimulus<'a> {
    /// Encoded sensory content (bounded by the modality's `max_payload`).
    pub payload: &'a [u8],
    /// Source/location channel (e.g. camera id, microphone id, receptor
    /// field, or spatial region). Partial-report cues select on it.
    pub channel: u32,
    /// Content encoding tag, defined by the producer.
    pub kind: u16,
    /// Initial activation `A₀ ∈ (0, 1]` (stimulus intensity). Defaults to `1.0`
    /// as in Definition 2.2. Values below `ε` are sub-threshold and rejected.
    pub intensity: f32,
}

impl<'a> Stimulus<'a> {
    /// A stimulus with default metadata: channel 0, kind 0, intensity 1.
    pub const fn new(payload: &'a [u8]) -> Self {
        Stimulus {
            payload,
            channel: 0,
            kind: 0,
            intensity: 1.0,
        }
    }

    /// Sets the channel.
    #[must_use]
    pub const fn channel(mut self, channel: u32) -> Self {
        self.channel = channel;
        self
    }

    /// Sets the content kind.
    #[must_use]
    pub const fn kind(mut self, kind: u16) -> Self {
        self.kind = kind;
        self
    }

    /// Sets the initial activation.
    #[must_use]
    pub const fn intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }
}

/// Metadata of a stored trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceMeta {
    /// Unique id.
    pub id: TraceId,
    /// Modality store holding the trace.
    pub modality: Modality,
    /// Registration time `t₀`.
    pub onset: Timestamp,
    /// Last retrievable instant (`A(t) ≥ ε` ⇔ `t ≤ deadline`).
    pub deadline: Timestamp,
    /// Source channel.
    pub channel: u32,
    /// Content kind.
    pub kind: u16,
    /// Initial activation `A₀`.
    pub intensity: f32,
    /// Flags.
    pub flags: TraceFlags,
    /// Payload length in bytes.
    pub payload_len: u32,
}

impl TraceMeta {
    /// Whether the trace has been attended (transferred downstream).
    #[inline]
    pub fn attended(&self) -> bool {
        self.flags.contains(TraceFlags::ATTENDED)
    }
}

/// A zero-copy view of a retrievable trace evaluated at a given instant.
#[derive(Debug, Clone, Copy)]
pub struct TraceView<'a> {
    /// Metadata.
    pub meta: TraceMeta,
    /// Instant at which the view was evaluated.
    pub at: Timestamp,
    /// Current activation `A(at)` (Theorem 4.1).
    pub activation: f64,
    /// Payload bytes (borrowed from the slot arena).
    pub payload: &'a [u8],
}

impl TraceView<'_> {
    /// Age of the trace at evaluation time, in nanoseconds.
    #[inline]
    pub fn age_nanos(&self) -> u64 {
        self.at.nanos_since(self.meta.onset)
    }

    /// Copies the view into an owned [`Trace`].
    pub fn to_owned_trace(&self) -> Trace {
        Trace {
            meta: self.meta,
            at: self.at,
            activation: self.activation,
            payload: self.payload.to_vec(),
        }
    }
}

/// An owned copy of a trace evaluated at a given instant.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// Metadata.
    pub meta: TraceMeta,
    /// Instant at which the trace was evaluated.
    pub at: Timestamp,
    /// Activation `A(at)`.
    pub activation: f64,
    /// Payload bytes.
    pub payload: Vec<u8>,
}

impl Trace {
    /// Age of the trace at evaluation time, in nanoseconds.
    #[inline]
    pub fn age_nanos(&self) -> u64 {
        self.at.nanos_since(self.meta.onset)
    }
}

/// What happened to the slot overwritten by an insertion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eviction {
    /// Id of the overwritten trace.
    pub id: TraceId,
    /// `true` if it was still retrievable when overwritten (capacity
    /// displacement); `false` if it had already decayed below `ε`.
    pub displaced_while_retrievable: bool,
    /// Whether it had been attended before eviction.
    pub attended: bool,
}

/// Receipt of a successful registration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Registration {
    /// Id assigned to the new trace.
    pub id: TraceId,
    /// Modality store.
    pub modality: Modality,
    /// Onset `t₀`.
    pub onset: Timestamp,
    /// Retrievability deadline.
    pub deadline: Timestamp,
    /// Overwritten trace, if the slot was occupied.
    pub evicted: Option<Eviction>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_id_rejects_zero() {
        assert!(TraceId::new(0).is_none());
        assert_eq!(TraceId::new(7).unwrap().get(), 7);
    }

    #[test]
    fn flags_compose() {
        let f = TraceFlags::NONE.with(TraceFlags::ATTENDED);
        assert!(f.contains(TraceFlags::ATTENDED));
        assert!(!TraceFlags::NONE.contains(TraceFlags::ATTENDED));
        assert_eq!(TraceFlags::from_bits(0x8001).bits(), 0x8001);
    }

    #[test]
    fn stimulus_builder() {
        let s = Stimulus::new(b"abc").channel(3).kind(9).intensity(0.5);
        assert_eq!((s.channel, s.kind, s.intensity), (3, 9, 0.5));
        assert_eq!(Stimulus::new(b"").intensity, 1.0);
    }
}
