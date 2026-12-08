//! `SensoryBuffer` — the volatile percept register behind [`super::LessonMemory`].
//!
//! The shipped `memory-systems` façade owns the sensory ring (decay, capacity,
//! eviction) and is used in **volatile mode** here: lesson data never depends on
//! the façade's `.smem` / `.ltm` files (memory spec §9.6). This wrapper adds the
//! three things the lesson needs on top of the façade:
//!
//! 1. an explicit instant on every registration (the lesson clock owns time);
//! 2. the registration receipt, so the trace id can be linked into the episode;
//! 3. an optional mirror into the `LTR1` raw-trace store, so a trace id stays
//!    resolvable after the volatile ring has decayed or evicted it.

use memory_systems::engines::sensory_memory::CapacityPolicy;
use memory_systems::{
    ClockMode, MemoryConfig, MemorySystems, Persistence, RegistrationReport, Sense, Stimulus,
};

use super::error::{MemoryError, MemoryResult};
use super::traces::{TraceRecord, TraceStore};

/// Capacity of the volatile sensory ring. The first lesson registers three
/// traces per step (outcome, teacher, context), so 1024 holds several hundred
/// steps: the ring is a genuine working set, and eviction (not the declared
/// per-modality bound) is what limits retrieval.
pub const SENSORY_CAPACITY: usize = 1024;

/// The capacity policy the enlarged ring needs.
const fn capacity_policy() -> CapacityPolicy {
    CapacityPolicy::Extended
}

/// What [`SensoryBuffer::sense`] produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registration {
    /// The trace id, linkable into an [`super::Episode`].
    pub id: u64,
    /// Registration instant, nanoseconds.
    pub onset_ns: u64,
    /// Retrievability deadline, nanoseconds.
    pub deadline_ns: u64,
    /// Whether an older trace was evicted to make room.
    pub evicted: Option<u64>,
}

impl Registration {
    fn from_report(report: RegistrationReport) -> Self {
        Self {
            id: report.id,
            onset_ns: report.onset_ns,
            deadline_ns: report.deadline_ns,
            evicted: report.evicted,
        }
    }
}

/// The volatile percept register.
pub struct SensoryBuffer {
    facade: MemorySystems,
    traces: Option<TraceStore>,
}

impl std::fmt::Debug for SensoryBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SensoryBuffer")
            .field("now_ns", &self.facade.now_ns())
            .field(
                "trace_store",
                &self.traces.as_ref().map(TraceStore::is_persistent),
            )
            .finish()
    }
}

impl SensoryBuffer {
    /// A volatile buffer backed by the façade's in-memory sensory ring.
    pub fn volatile() -> MemoryResult<Self> {
        let mut config = MemoryConfig {
            persistence: Persistence::Volatile,
            ..MemoryConfig::default()
        };
        // Every modality gets the portable ring size and the extended-capacity
        // policy; τ and ε stay canonical, so decay is unchanged.
        for params in &mut config.sensory.params {
            params.capacity = SENSORY_CAPACITY;
        }
        config.sensory.capacity_policy = capacity_policy();
        let facade = MemorySystems::open(config, ClockMode::manual())
            .map_err(|error| MemoryError::Sensory(error.to_string()))?;
        Ok(Self {
            facade,
            traces: None,
        })
    }

    /// Attaches (or detaches) an optional raw-trace store.
    pub fn with_trace_store(mut self, traces: Option<TraceStore>) -> Self {
        self.traces = traces;
        self
    }

    /// A volatile buffer restored from the raw-trace store, so a reopened lesson
    /// can still resolve the trace ids its episodes recorded.
    ///
    /// Each stored trace is re-registered at its original onset: the onset is in
    /// the past, so the façade evaluates the same decay it would have — a trace
    /// older than its `τ` is already unretrievable, which is correct, not a loss.
    pub fn restored(traces: Option<TraceStore>) -> MemoryResult<Self> {
        let mut buffer = Self::volatile()?;
        if let Some(store) = traces {
            let records: Vec<TraceRecord> = store.iter().cloned().collect();
            let Some(earliest) = records.iter().map(|record| record.onset_ns).min() else {
                return Ok(buffer.with_trace_store(Some(store)));
            };
            if earliest > 0 {
                buffer.facade.advance_ns(earliest - 1);
            }
            for record in &records {
                let Some(modality) = modality_from_code(record.modality) else {
                    continue;
                };
                let stimulus = Stimulus::new(modality, &record.payload, 0).kind(record.kind);
                let _ = buffer.facade.sense_at(&stimulus, record.onset_ns);
            }
            return Ok(buffer.with_trace_store(Some(store)));
        }
        Ok(buffer)
    }

    /// The raw-trace store, when the optional `traces.ltr` backing is enabled.
    pub const fn trace_store(&self) -> Option<&TraceStore> {
        self.traces.as_ref()
    }

    /// Mutable access to the raw-trace store.
    pub const fn trace_store_mut(&mut self) -> Option<&mut TraceStore> {
        self.traces.as_mut()
    }

    /// Whether raw traces persist (`traces.ltr` enabled and on disk).
    pub fn traces_are_persistent(&self) -> bool {
        self.traces.as_ref().is_some_and(TraceStore::is_persistent)
    }

    /// Registers one percept at `at_ns` and returns its receipt.
    ///
    /// The payload is mirrored into the raw-trace store when one is attached, so
    /// the trace stays resolvable past the volatile ring's decay window.
    pub fn sense(
        &mut self,
        modality: Sense,
        payload: &[u8],
        kind: u16,
        at_ns: u64,
    ) -> MemoryResult<Registration> {
        let stimulus = Stimulus::new(modality, payload, 0).kind(kind);
        let report = self
            .facade
            .sense_at(&stimulus, at_ns)
            .map_err(|error| MemoryError::Sensory(error.to_string()))?;
        if let Some(traces) = self.traces.as_mut() {
            traces.record(TraceRecord {
                trace_id: report.id,
                modality: modality_code(modality),
                kind,
                onset_ns: report.onset_ns,
                payload: payload.to_vec(),
            })?;
        }
        Ok(Registration::from_report(report))
    }

    /// The trace id resolves through the volatile ring while it is retrievable.
    pub fn retrievable(&self, modality: Sense, trace_id: u64) -> bool {
        self.facade
            .snapshot()
            .iter()
            .any(|trace| trace.modality == modality && trace.id == trace_id)
    }

    /// Number of traces still retrievable in the volatile ring.
    pub fn retrievable_count(&self) -> usize {
        self.facade.snapshot().len()
    }

    /// The stored payload of a trace: volatile ring first, `LTR1` mirror second.
    pub fn payload(&self, modality: Sense, trace_id: u64) -> Option<Vec<u8>> {
        if let Some(trace) = self
            .facade
            .snapshot()
            .into_iter()
            .find(|trace| trace.modality == modality && trace.id == trace_id)
        {
            return Some(trace.payload);
        }
        self.traces
            .as_ref()
            .and_then(|store| store.get(trace_id))
            .map(|record| record.payload.clone())
    }

    /// Number of raw traces held by the optional store.
    pub fn stored_traces(&self) -> usize {
        self.traces.as_ref().map_or(0, TraceStore::len)
    }

    /// Flushes the optional raw-trace store; a no-op when it is absent.
    pub fn flush(&mut self, at_ns: u64) -> MemoryResult<()> {
        match self.traces.as_mut() {
            Some(store) => store.commit(at_ns),
            None => Ok(()),
        }
    }

    /// Advances the façade's own clock so its high-water mark stays monotone and
    /// decay is evaluated at the lesson clock (including across a restart).
    pub fn advance(&self, at_ns: u64) -> u64 {
        let now = self.facade.now_ns();
        if at_ns > now {
            self.facade.advance_ns(at_ns - now);
            at_ns
        } else {
            now
        }
    }

    /// The façade's current instant.
    pub fn now_ns(&self) -> u64 {
        self.facade.now_ns()
    }

    /// Borrow the façade (read-only) for inspection and tests.
    pub const fn facade(&self) -> &MemorySystems {
        &self.facade
    }
}

/// Stable modality code used by `LTR1` records.
pub const fn modality_code(modality: Sense) -> u16 {
    match modality {
        Sense::Iconic => 0,
        Sense::Echoic => 1,
        Sense::Haptic => 2,
    }
}

/// Modality from its `LTR1` code.
pub const fn modality_from_code(code: u16) -> Option<Sense> {
    match code {
        0 => Some(Sense::Iconic),
        1 => Some(Sense::Echoic),
        2 => Some(Sense::Haptic),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sense_returns_a_linkable_trace_id() {
        let mut buffer = SensoryBuffer::volatile().unwrap();
        let first = buffer
            .sense(Sense::Haptic, b"good", 1, 1_000_000_000)
            .unwrap();
        let second = buffer
            .sense(Sense::Haptic, b"bad", 1, 2_000_000_000)
            .unwrap();
        assert!(second.id > first.id);
        assert!(buffer.retrievable(Sense::Haptic, second.id));
        assert_eq!(
            buffer.payload(Sense::Haptic, second.id).as_deref(),
            Some(b"bad".as_slice())
        );
        assert_eq!(buffer.retrievable_count(), 2);
    }

    #[test]
    fn traces_resolve_past_the_volatile_window_when_mirrored() {
        let mut store = TraceStore::volatile(8);
        let mut buffer = SensoryBuffer::volatile().unwrap().with_trace_store(Some({
            store.commit(0).unwrap();
            store
        }));
        // Move the façade's clock past the haptic persistence window.
        buffer.advance(10_000_000_000);
        let registration = buffer
            .sense(Sense::Haptic, b"good", 1, 1_000_000_000)
            .unwrap();
        // Ten seconds later the haptic trace (τ = 0.8 s, ε = 0.01) has decayed
        // below ε, so only the mirrored trace can still resolve the id.
        assert!(!buffer.retrievable(Sense::Haptic, registration.id));
        assert!(buffer.facade().snapshot().is_empty());
        assert_eq!(
            buffer.payload(Sense::Haptic, registration.id).as_deref(),
            Some(b"good".as_slice())
        );
        assert_eq!(buffer.stored_traces(), 1);
    }

    #[test]
    fn modality_codes_roundtrip() {
        for modality in Sense::ALL {
            assert_eq!(modality_from_code(modality_code(modality)), Some(modality));
        }
        assert_eq!(modality_from_code(9), None);
    }
}
