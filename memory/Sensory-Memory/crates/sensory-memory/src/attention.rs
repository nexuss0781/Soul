//! Attentional selection and transfer out of sensory memory.
//!
//! Sensory memory holds more than can be reported; attention selects a subset
//! for transfer to short-term memory before it decays (Sperling's 1960
//! partial-report paradigm; Atkinson & Shiffrin, 1968). This module is the
//! integration surface for downstream components (STM, working memory, any
//! AGI substrate): they receive traces through a [`TransferSink`].
//!
//! Selection is a two-phase, lock-per-modality procedure:
//!
//! 1. **Survey** — each requested modality is locked in turn and its
//!    retrievable traces matching the [`Cue`] are listed (≤ `C_m` each).
//! 2. **Transfer** — candidates are ordered by [`Priority`] and delivered to
//!    the sink, re-validating each under its modality lock.
//!
//! At most one lock is held at any time (no deadlock, Axiom 3.1 preserved) and
//! the candidate list is bounded by `C_total`, so selection is O(1) in the
//! input history: O(C_total · log C_total) with `C_total = 23` canonically.

use std::ops::RangeInclusive;
use std::time::Duration;

use crate::error::Result;
use crate::modality::Modality;
use crate::system::SensoryMemory;
use crate::time::Timestamp;
use crate::trace::{Trace, TraceFlags, TraceId, TraceView};

/// A set of modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModalitySet(u8);

impl ModalitySet {
    /// Every modality.
    pub const ALL: ModalitySet = ModalitySet(0b111);
    /// No modality.
    pub const NONE: ModalitySet = ModalitySet(0);

    /// The set containing only `m`.
    pub const fn only(m: Modality) -> Self {
        ModalitySet(1 << m.id())
    }

    /// Builds a set from a bitmask (bit `i` = modality id `i`); unknown bits are dropped.
    pub const fn from_mask(mask: u8) -> Self {
        ModalitySet(mask & Self::ALL.0)
    }

    /// Bitmask.
    pub const fn mask(self) -> u8 {
        self.0
    }

    /// Adds `m`.
    #[must_use]
    pub const fn with(self, m: Modality) -> Self {
        ModalitySet(self.0 | (1 << m.id()))
    }

    /// Membership test.
    pub const fn contains(self, m: Modality) -> bool {
        self.0 & (1 << m.id()) != 0
    }

    /// Members in canonical order.
    pub fn iter(self) -> impl Iterator<Item = Modality> {
        Modality::ALL.into_iter().filter(move |m| self.contains(*m))
    }
}

impl From<Modality> for ModalitySet {
    fn from(m: Modality) -> Self {
        ModalitySet::only(m)
    }
}

/// A selection cue: the conjunction of all specified constraints.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Cue {
    /// Accept only channels in this inclusive range (spatial/source cue).
    pub channels: Option<RangeInclusive<u32>>,
    /// Accept only this content kind.
    pub kind: Option<u16>,
    /// Accept only traces at most this old.
    pub max_age: Option<Duration>,
    /// Accept only traces with at least this current activation.
    pub min_activation: Option<f64>,
}

impl Cue {
    /// Matches every retrievable trace.
    pub fn any() -> Self {
        Cue::default()
    }

    /// Matches a single channel (Sperling's row cue).
    #[must_use]
    pub fn channel(mut self, c: u32) -> Self {
        self.channels = Some(c..=c);
        self
    }

    /// Matches a channel range.
    #[must_use]
    pub fn channels(mut self, r: RangeInclusive<u32>) -> Self {
        self.channels = Some(r);
        self
    }

    /// Matches a content kind.
    #[must_use]
    pub fn kind(mut self, k: u16) -> Self {
        self.kind = Some(k);
        self
    }

    /// Matches traces no older than `d`.
    #[must_use]
    pub fn max_age(mut self, d: Duration) -> Self {
        self.max_age = Some(d);
        self
    }

    /// Matches traces whose current activation is at least `a`.
    #[must_use]
    pub fn min_activation(mut self, a: f64) -> Self {
        self.min_activation = Some(a);
        self
    }

    /// Whether `v` satisfies the cue.
    pub fn matches(&self, v: &TraceView<'_>) -> bool {
        self.channels.as_ref().is_none_or(|r| r.contains(&v.meta.channel))
            && self.kind.is_none_or(|k| k == v.meta.kind)
            && self
                .max_age
                .is_none_or(|d| u128::from(v.age_nanos()) <= d.as_nanos())
            && self.min_activation.is_none_or(|a| v.activation >= a)
    }
}

/// Order in which candidates are offered to the sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    /// Highest current activation first (ties: newest first). Default.
    #[default]
    Salience,
    /// Newest onset first.
    Recency,
}

/// Default transfer limit: Cowan's (2001) focus-of-attention capacity, 4,
/// the bottleneck into short-term memory (Vol. II, Theorem 4.1).
pub const DEFAULT_ATTENTION_LIMIT: usize = 4;

/// Parameters of one attentional selection.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionRequest {
    /// Modalities to survey.
    pub modalities: ModalitySet,
    /// Selection cue.
    pub cue: Cue,
    /// Maximum traces to transfer.
    pub limit: usize,
    /// Candidate ordering.
    pub priority: Priority,
    /// Whether already-attended traces are eligible.
    pub include_attended: bool,
    /// Whether transferred traces are flagged as attended (persisted).
    pub mark_attended: bool,
}

impl Default for AttentionRequest {
    fn default() -> Self {
        AttentionRequest {
            modalities: ModalitySet::ALL,
            cue: Cue::any(),
            limit: DEFAULT_ATTENTION_LIMIT,
            priority: Priority::Salience,
            include_attended: false,
            mark_attended: true,
        }
    }
}

impl AttentionRequest {
    /// A request with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Restricts the surveyed modalities.
    #[must_use]
    pub fn modalities(mut self, set: impl Into<ModalitySet>) -> Self {
        self.modalities = set.into();
        self
    }

    /// Sets the cue.
    #[must_use]
    pub fn cue(mut self, cue: Cue) -> Self {
        self.cue = cue;
        self
    }

    /// Sets the transfer limit.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Sets the priority.
    #[must_use]
    pub fn priority(mut self, p: Priority) -> Self {
        self.priority = p;
        self
    }

    /// Allows re-selecting attended traces.
    #[must_use]
    pub fn include_attended(mut self, yes: bool) -> Self {
        self.include_attended = yes;
        self
    }

    /// Controls attended-flag marking.
    #[must_use]
    pub fn mark_attended(mut self, yes: bool) -> Self {
        self.mark_attended = yes;
        self
    }
}

/// Receiver of transferred traces (e.g. a short-term memory).
///
/// `accept` is called while the trace's modality lock is held: copy what you
/// need and return promptly. Returning `false` declines the trace (it is not
/// counted or marked) and selection continues with the next candidate.
pub trait TransferSink {
    /// Offers one trace. Returns whether it was taken.
    fn accept(&mut self, trace: &TraceView<'_>) -> bool;
}

impl TransferSink for Vec<Trace> {
    fn accept(&mut self, trace: &TraceView<'_>) -> bool {
        self.push(trace.to_owned_trace());
        true
    }
}

impl<F: FnMut(&TraceView<'_>) -> bool> TransferSink for F {
    fn accept(&mut self, trace: &TraceView<'_>) -> bool {
        self(trace)
    }
}

/// Outcome of an attentional selection.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionReport {
    /// Evaluation instant.
    pub at: Timestamp,
    /// Retrievable traces that matched the cue.
    pub considered: usize,
    /// Traces accepted by the sink, in transfer order.
    pub transferred: Vec<(Modality, TraceId)>,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    modality: Modality,
    id: TraceId,
    onset: Timestamp,
    activation: f64,
}

impl SensoryMemory {
    /// Selects traces per `request` and transfers them to `sink`.
    pub fn attend(&self, request: &AttentionRequest, sink: &mut impl TransferSink) -> Result<AttentionReport> {
        if request.mark_attended {
            self.ensure_writable()?;
        }
        let at = self.now();
        self.attend_at(request, sink, at)
    }

    /// [`attend`](Self::attend) evaluated at instant `at`.
    pub fn attend_at(
        &self,
        request: &AttentionRequest,
        sink: &mut impl TransferSink,
        at: Timestamp,
    ) -> Result<AttentionReport> {
        if request.mark_attended {
            self.ensure_writable()?;
        }
        // Phase 1: survey (one lock at a time).
        let mut candidates: Vec<Candidate> = Vec::new();
        for m in request.modalities.iter() {
            let store = self.lock(m);
            candidates.extend(
                store
                    .iter_retrievable(at)
                    .filter(|v| request.include_attended || !v.meta.attended())
                    .filter(|v| request.cue.matches(v))
                    .map(|v| Candidate {
                        modality: m,
                        id: v.meta.id,
                        onset: v.meta.onset,
                        activation: v.activation,
                    }),
            );
        }
        let considered = candidates.len();
        match request.priority {
            Priority::Salience => candidates.sort_by(|a, b| {
                b.activation
                    .total_cmp(&a.activation)
                    .then(b.onset.cmp(&a.onset))
                    .then(b.id.cmp(&a.id))
            }),
            Priority::Recency => candidates.sort_by(|a, b| b.onset.cmp(&a.onset).then(b.id.cmp(&a.id))),
        }

        // Phase 2: transfer, re-validating under each modality lock.
        let mut transferred = Vec::with_capacity(request.limit.min(considered));
        for c in candidates {
            if transferred.len() >= request.limit {
                break;
            }
            let mut store = self.lock(c.modality);
            let accepted = match store.find(c.id, at) {
                Some(mut view) => {
                    // The delivered copy reflects the state the trace will be
                    // in once accepted; nothing is persisted if declined.
                    if request.mark_attended {
                        view.meta.flags = view.meta.flags.with(TraceFlags::ATTENDED);
                    }
                    sink.accept(&view)
                }
                None => false, // evicted between survey and transfer
            };
            if accepted {
                if request.mark_attended {
                    store.mark_attended(c.id)?;
                }
                transferred.push((c.modality, c.id));
            }
        }
        Ok(AttentionReport {
            at,
            considered,
            transferred,
        })
    }

    /// Convenience: runs `request` and returns owned copies of the transferred traces.
    pub fn attend_collect(&self, request: &AttentionRequest) -> Result<Vec<Trace>> {
        let mut out = Vec::new();
        self.attend(request, &mut out)?;
        Ok(out)
    }

    /// Sperling partial report: every retrievable trace of `m` on `channel`,
    /// newest first, without marking anything.
    pub fn partial_report(&self, m: Modality, channel: u32) -> Vec<Trace> {
        let req = AttentionRequest::new()
            .modalities(m)
            .cue(Cue::any().channel(channel))
            .limit(usize::MAX)
            .priority(Priority::Recency)
            .include_attended(true)
            .mark_attended(false);
        let mut out = Vec::new();
        // Cannot fail: no marking means no writes.
        let _ = self.attend_at(&req, &mut out, self.now());
        out
    }
}
