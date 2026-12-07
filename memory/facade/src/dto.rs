//! Data-transfer objects of the façade.
//!
//! Subsystem types are rich but layer-specific: a sensory `Trace`, an STM
//! `Chunk`, a WM `Item`, an LTM `ExplicitRecord`. A host that speaks JSON, or a
//! C ABI, or a Python binding, should not have to learn four shapes. Every
//! operation of the façade therefore speaks these DTOs, and each DTO keeps a
//! lossless projection back to the native type (payload bytes, provenance,
//! timing, scores) while adding nothing that the engine does not own.
//!
//! Conventions used everywhere:
//!
//! * **keys and values are opaque bytes.** The host owns tokenization,
//!   embeddings and schemas; the engines never interpret content.
//! * **time is `u64` nanoseconds** on one monotonic timeline.
//! * **scores are `f64` in `[0, 1]`** and are *never* deletion decisions; the
//!   host decides what to do with a low retention score.
//! * **identities are nonzero `u64`** and stay stable for the lifetime of a
//!   record; they are not reused, even after displacement.

use sensory_memory::{Modality, Timestamp, Trace, TraceId};

/// A sensory modality as the façade names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sense {
    /// Visual transients (Sperling iconic store).
    Iconic,
    /// Auditory transients (echoic store).
    Echoic,
    /// Somatosensory transients (haptic store).
    Haptic,
}

impl Sense {
    /// All modalities in canonical order.
    pub const ALL: [Sense; 3] = [Sense::Iconic, Sense::Echoic, Sense::Haptic];

    /// Parses a modality name, accepting the aliases the sensory engine accepts
    /// (`visual`, `auditory`, `tactile`, ...).
    pub fn parse(name: &str) -> Option<Self> {
        Modality::parse(name).map(Self::from)
    }

    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Iconic => "iconic",
            Self::Echoic => "echoic",
            Self::Haptic => "haptic",
        }
    }

    /// The sensory engine's modality.
    pub const fn native(self) -> Modality {
        match self {
            Self::Iconic => Modality::Iconic,
            Self::Echoic => Modality::Echoic,
            Self::Haptic => Modality::Haptic,
        }
    }
}

impl From<Modality> for Sense {
    fn from(m: Modality) -> Self {
        match m {
            Modality::Iconic => Self::Iconic,
            Modality::Echoic => Self::Echoic,
            Modality::Haptic => Self::Haptic,
        }
    }
}

impl From<Sense> for Modality {
    fn from(s: Sense) -> Self {
        s.native()
    }
}

impl std::fmt::Display for Sense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One raw impression offered to sensory memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stimulus<'a> {
    /// Modality that receives it.
    pub modality: Sense,
    /// Encoded percept. Bounded by the modality's configured slot size
    /// (64 KiB iconic, 16 KiB echoic, 4 KiB haptic by default).
    pub payload: &'a [u8],
    /// Source channel (camera, microphone, receptor field, spatial region).
    pub channel: u32,
    /// Producer-defined encoding tag.
    pub kind: u16,
    /// Initial activation `A₀ ∈ [ε, 1]`. `1.0` = full-intensity impression.
    pub intensity: f32,
}

impl<'a> Stimulus<'a> {
    /// A full-intensity stimulus on channel `channel`.
    pub const fn new(modality: Sense, payload: &'a [u8], channel: u32) -> Self {
        Self { modality, payload, channel, kind: 0, intensity: 1.0 }
    }

    /// Sets the encoding tag.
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

    pub(crate) fn native(&self) -> sensory_memory::Stimulus<'a> {
        sensory_memory::Stimulus::new(self.payload)
            .channel(self.channel)
            .kind(self.kind)
            .intensity(self.intensity)
    }
}

/// A retrievable sensory trace, ownership-free and JSON-ready.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceReport {
    /// Stable trace identity.
    pub id: u64,
    /// Modality holding it.
    pub modality: Sense,
    /// Registration instant, nanoseconds.
    pub onset_ns: u64,
    /// Last instant at which it is retrievable (`A(t) ≥ ε`).
    pub deadline_ns: u64,
    /// Source channel.
    pub channel: u32,
    /// Encoding tag.
    pub kind: u16,
    /// Activation at the reported instant, in `[ε, 1]`.
    pub activation: f64,
    /// Age at the reported instant, nanoseconds.
    pub age_ns: u64,
    /// Whether attention already transferred it downstream.
    pub attended: bool,
    /// Encoded percept bytes.
    pub payload: Vec<u8>,
}

impl TraceReport {
    /// Projects an owned sensory trace.
    pub fn from_trace(trace: &Trace) -> Self {
        Self {
            id: trace.meta.id.get(),
            modality: trace.meta.modality.into(),
            onset_ns: trace.meta.onset.as_nanos(),
            deadline_ns: trace.meta.deadline.as_nanos(),
            channel: trace.meta.channel,
            kind: trace.meta.kind,
            activation: trace.activation,
            age_ns: trace.age_nanos(),
            attended: trace.meta.attended(),
            payload: trace.payload.clone(),
        }
    }

    /// Projects a zero-copy view taken while the modality lock was held.
    pub fn from_view(view: &sensory_memory::TraceView<'_>) -> Self {
        Self {
            id: view.meta.id.get(),
            modality: view.meta.modality.into(),
            onset_ns: view.meta.onset.as_nanos(),
            deadline_ns: view.meta.deadline.as_nanos(),
            channel: view.meta.channel,
            kind: view.meta.kind,
            activation: view.activation,
            age_ns: view.age_nanos(),
            attended: view.meta.attended(),
            payload: view.payload.to_vec(),
        }
    }

    /// The sensory identity of the trace.
    pub fn trace_id(&self) -> Option<TraceId> {
        TraceId::new(self.id)
    }

    /// The sensory timestamp of registration.
    pub fn onset(&self) -> Timestamp {
        Timestamp::from_nanos(self.onset_ns)
    }
}

/// Receipt of a sensory registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegistrationReport {
    /// Assigned identity.
    pub id: u64,
    /// Modality that received it.
    pub modality: Sense,
    /// Onset, nanoseconds.
    pub onset_ns: u64,
    /// Retrievability deadline, nanoseconds.
    pub deadline_ns: u64,
    /// Identity of the trace the ring overwrote, if the slot was occupied.
    pub evicted: Option<u64>,
}

/// Outcome of one attentional selection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AttentionReport {
    /// Instant of the selection, nanoseconds.
    pub at_ns: u64,
    /// Retrievable traces that matched the cue.
    pub considered: usize,
    /// Traces transferred, in transfer order.
    pub transferred: Vec<TraceReport>,
}

/// A chunk resident in short-term memory.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkReport {
    /// Stable chunk identity.
    pub id: u64,
    /// FIFO position (`0` = oldest).
    pub fifo_index: usize,
    /// Caller-defined provenance token (for example the originating trace id).
    pub source: u128,
    /// Insertion instant, nanoseconds.
    pub inserted_ns: u64,
    /// Latest activation instant (insertion or rehearsal), nanoseconds.
    pub rehearsed_ns: u64,
    /// Age since insertion, nanoseconds.
    pub age_ns: u64,
    /// Elapsed since latest activation, nanoseconds.
    pub elapsed_ns: u64,
    /// Intervening exposures since latest activation.
    pub intervening_exposures: u64,
    /// Retention score in `[0, 1]`.
    pub retention: f64,
    /// The bound raw items, in order.
    pub items: Vec<Vec<u8>>,
}

/// A resident working-memory item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingItemReport {
    /// Stable item identity.
    pub id: u64,
    /// Which store holds it.
    pub modality: WorkingModality,
    /// Host-owned provenance token.
    pub source: u128,
    /// Insertion instant, nanoseconds.
    pub created_ns: u64,
    /// Latest rehearsal instant, nanoseconds.
    pub refreshed_ns: u64,
    /// Articulation duration (0 for visual items), nanoseconds.
    pub articulation_ns: u64,
    /// The bounded atoms, in order.
    pub atoms: Vec<Vec<u8>>,
}

/// Independent working-memory stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorkingModality {
    /// Phonological loop: articulatory, two-second window.
    Phonological,
    /// Visuospatial sketchpad: independent, no temporal decay of content.
    Visual,
}

impl WorkingModality {
    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Phonological => "phonological",
            Self::Visual => "visual",
        }
    }

    /// The working-memory engine's modality.
    pub const fn native(self) -> working_memory::Modality {
        match self {
            Self::Phonological => working_memory::Modality::Phonological,
            Self::Visual => working_memory::Modality::Visual,
        }
    }

    /// Parses a modality name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "phonological" | "phon" | "pl" | "verbal" => Some(Self::Phonological),
            "visual" | "vssp" | "sketchpad" | "spatial" => Some(Self::Visual),
            _ => None,
        }
    }
}

impl From<working_memory::Modality> for WorkingModality {
    fn from(m: working_memory::Modality) -> Self {
        match m {
            working_memory::Modality::Phonological => Self::Phonological,
            working_memory::Modality::Visual => Self::Visual,
        }
    }
}

impl std::fmt::Display for WorkingModality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// An episodic binding in working memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingReport {
    /// Stable binding identity.
    pub id: u64,
    /// Creation instant, nanoseconds.
    pub created_ns: u64,
    /// Bound phonological item, if any.
    pub phonological: Option<u64>,
    /// Bound visual item, if any.
    pub visual: Option<u64>,
    /// Opaque long-term token, if any.
    pub long_term: Option<u128>,
}

/// The executive registers of working memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecutiveReport {
    /// Identity of the current focus task.
    pub focus: Option<u64>,
    /// Modality of the current focus task.
    pub focus_modality: Option<WorkingModality>,
    /// Identity of the coordinated partner task.
    pub partner: Option<u64>,
    /// Modality of the coordinated partner task.
    pub partner_modality: Option<WorkingModality>,
    /// Whether phonological writes are inhibited.
    pub phonological_inhibited: bool,
    /// Whether visual writes are inhibited.
    pub visual_inhibited: bool,
    /// Whether episodic-buffer changes are inhibited.
    pub binding_inhibited: bool,
}

/// The two explicit long-term subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExplicitKind {
    /// Personal events bound to time and context.
    Episodic,
    /// General facts and concepts.
    Semantic,
}

impl ExplicitKind {
    /// Both kinds.
    pub const ALL: [ExplicitKind; 2] = [Self::Episodic, Self::Semantic];

    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
        }
    }

    /// The long-term engine's selector.
    pub const fn native(self) -> long_term_memory::Kind {
        match self {
            Self::Episodic => long_term_memory::Kind::Episodic,
            Self::Semantic => long_term_memory::Kind::Semantic,
        }
    }

    /// Parses a kind name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "episodic" | "episode" | "epi" => Some(Self::Episodic),
            "semantic" | "fact" | "sem" => Some(Self::Semantic),
            _ => None,
        }
    }
}

impl std::fmt::Display for ExplicitKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The three implicit long-term subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImplicitKind {
    /// Skills and procedures (power law of practice).
    Procedural,
    /// Perceptual or conceptual priming (facilitation).
    Priming,
    /// Associative conditioning (Rescorla–Wagner).
    Conditioning,
}

impl ImplicitKind {
    /// All three.
    pub const ALL: [ImplicitKind; 3] = [Self::Procedural, Self::Priming, Self::Conditioning];

    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Procedural => "procedural",
            Self::Priming => "priming",
            Self::Conditioning => "conditioning",
        }
    }

    /// Parses a kind name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "procedural" | "procedure" | "skill" => Some(Self::Procedural),
            "priming" | "prime" => Some(Self::Priming),
            "conditioning" | "conditioned" => Some(Self::Conditioning),
            _ => None,
        }
    }
}

impl std::fmt::Display for ImplicitKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One explicit long-term record with its retention score.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordReport {
    /// Cue/context key.
    pub key: Vec<u8>,
    /// Stored event or fact.
    pub value: Vec<u8>,
    /// Which explicit store holds it.
    pub kind: ExplicitKind,
    /// Original store instant, nanoseconds.
    pub created_ns: u64,
    /// Last review instant, nanoseconds.
    pub last_review_ns: u64,
    /// Number of reviews (drives the spacing effect).
    pub reviews: u64,
    /// Whether systems consolidation has promoted it.
    pub consolidated: bool,
    /// Power-law retention at the reporting instant, in `(0, 1]`.
    pub retention: f64,
    /// Elapsed since the last review (or creation), nanoseconds.
    pub elapsed_ns: u64,
}

/// A procedural record.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcedureReport {
    /// Skill key.
    pub key: Vec<u8>,
    /// Practice repetitions.
    pub practices: u64,
    /// Skill strength `1 - (1+n)^-0.4`, in `[0, 1)`.
    pub strength: f64,
    /// Predicted execution time, seconds.
    pub predicted_time_secs: f64,
    /// Creation instant, nanoseconds.
    pub created_ns: u64,
    /// Last practice instant, nanoseconds.
    pub last_practice_ns: u64,
}

/// A priming record.
#[derive(Debug, Clone, PartialEq)]
pub struct PrimingReport {
    /// Stimulus key.
    pub key: Vec<u8>,
    /// Exposure count.
    pub exposures: u64,
    /// Whether the stimulus is currently facilitated (exposed at least once).
    pub primed: bool,
    /// Creation instant, nanoseconds.
    pub created_ns: u64,
    /// Last exposure instant, nanoseconds.
    pub last_prime_ns: u64,
}

/// A conditioning record.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditioningReport {
    /// Conditioned-stimulus key.
    pub key: Vec<u8>,
    /// Associative strength `V`, in `[0, 1]`.
    pub strength: f64,
    /// Trial count.
    pub trials: u64,
    /// Creation instant, nanoseconds.
    pub created_ns: u64,
    /// Last trial instant, nanoseconds.
    pub last_trial_ns: u64,
}

/// Outcome of a working-memory admission ([`crate::MemorySystems::speak`] /
/// [`crate::MemorySystems::observe`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionReport {
    /// New resident identity.
    pub id: u64,
    /// Identities displaced to make room, oldest first.
    pub evicted: Vec<u64>,
}

/// Outcome of one pipeline pulse (sensory attention → short-term memory).
#[derive(Debug, Clone, PartialEq)]
pub struct PulseReport {
    /// Instant of the pulse, nanoseconds.
    pub at_ns: u64,
    /// Traces attention transferred out of sensory memory.
    pub attended: Vec<TraceReport>,
    /// Short-term chunk identities created from them.
    pub admitted_chunks: Vec<u64>,
    /// Short-term chunk identities displaced by FIFO capacity.
    pub evicted_chunks: Vec<u64>,
}

/// Outcome of one pipeline consolidation (working → long-term episodic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationReport {
    /// Instant of the consolidation, nanoseconds.
    pub at_ns: u64,
    /// Working-memory items written as long-term episodic records.
    pub promoted: usize,
    /// Durable generation after the commit, if a durable store was used.
    pub generation: Option<u64>,
}

/// One-call ingestion receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ObserveReport {
    /// Registration receipt, if sensory memory accepted the stimulus.
    pub registered: Option<RegistrationReport>,
    /// Attentional transfer receipt.
    pub attention: AttentionReport,
    /// Short-term chunk identities created.
    pub admitted_chunks: Vec<u64>,
    /// Working-memory item identities created from the newest chunks.
    pub admitted_items: Vec<u64>,
}

/// Liveness and identity of the whole system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthReport {
    /// Façade crate version.
    pub version: String,
    /// Whether state is durable and where.
    pub storage: String,
    /// Store paths, per layer, when persistent.
    pub paths: Vec<(String, String)>,
    /// Recovery report of the sensory store, if any.
    pub sensory_recovery: Option<String>,
    /// Recovery summary of the short-term store, if any.
    pub short_term_recovery: Option<String>,
    /// Recovery summary of the working store, if any.
    pub working_recovery: Option<String>,
    /// Recovery summary of the long-term store, if any.
    pub long_term_recovery: Option<String>,
    /// Whether every durable handle is usable.
    pub durable_handles_usable: bool,
    /// Version of the sensory engine.
    pub sensory_version: String,
}
