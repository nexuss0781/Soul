//! A single modality store `S = (B, τ, C, ε)` (Definition 2.1).
//!
//! [`ModalityStore`] combines the ring cursor (Definition 2.4), the decay law
//! (Theorem 4.1, Axiom 3.4) and a fixed, preallocated slot arena. It is a
//! plain single-threaded value with an explicit time argument on every
//! operation, which makes it deterministic and directly testable; the
//! thread-safe, clock-driven tri-modal system is [`crate::SensoryMemory`].
//!
//! ## Memory layout
//!
//! The arena has exactly the byte layout of the store's on-disk region:
//! `C` slots of `stride` bytes, each `[64-byte header ‖ payload]`. For a
//! persistent store an insert therefore costs one bounded `memcpy` into the
//! arena plus one positional write of that slot; recovery reads the region
//! directly into the arena. No allocation occurs after construction.
//!
//! ## Complexity (Theorems 4.5 and 4.7)
//!
//! `register`, `get`, `peek` and eviction perform O(1) work (plus copying the
//! bounded payload). Whole-store scans (`iter_retrievable`, `forget_expired`,
//! recovery) touch at most `C` slots, a constant of the store. The footprint
//! is `C × stride` bytes regardless of how many stimuli were ever registered.

use std::sync::Arc;

use crate::decay::DecayLaw;
use crate::error::{Result, SensoryError};
use crate::modality::{CapacityPolicy, Modality, ModalityParams};
use crate::persist::format::{payload_crc, slot_stride, SlotHeader, SlotState, SLOT_HEADER_SIZE};
use crate::persist::StoreFile;
use crate::ring::RingCursor;
use crate::stats::ModalityCounters;
use crate::time::Timestamp;
use crate::trace::{Eviction, Registration, Stimulus, TraceFlags, TraceId, TraceMeta, TraceView};

/// Decoded metadata of one slot.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Slot {
    /// Trace id; `0` = empty.
    seq: u64,
    onset: Timestamp,
    deadline: Timestamp,
    channel: u32,
    kind: u16,
    flags: TraceFlags,
    intensity: f32,
    len: u32,
    payload_crc: u32,
}

impl Slot {
    const EMPTY: Slot = Slot {
        seq: 0,
        onset: Timestamp::ZERO,
        deadline: Timestamp::ZERO,
        channel: 0,
        kind: 0,
        flags: TraceFlags::NONE,
        intensity: 0.0,
        len: 0,
        payload_crc: 0,
    };

    #[inline]
    fn occupied(&self) -> bool {
        self.seq != 0
    }

    #[inline]
    fn retrievable_at(&self, now: Timestamp) -> bool {
        self.occupied() && now >= self.onset && now <= self.deadline
    }

    fn meta(&self, modality: Modality) -> TraceMeta {
        TraceMeta {
            // Only called on occupied slots, whose seq is non-zero.
            id: TraceId::new(self.seq).expect("occupied slot has a non-zero id"),
            modality,
            onset: self.onset,
            deadline: self.deadline,
            channel: self.channel,
            kind: self.kind,
            intensity: self.intensity,
            flags: self.flags,
            payload_len: self.len,
        }
    }

    fn header(&self, modality: Modality) -> SlotHeader {
        SlotHeader {
            modality,
            seq: self.seq,
            onset: self.onset.as_nanos(),
            deadline: self.deadline.as_nanos(),
            channel: self.channel,
            kind: self.kind,
            flags: self.flags.bits(),
            intensity: self.intensity,
            payload_len: self.len,
            payload_crc: self.payload_crc,
        }
    }

    fn from_header(h: &SlotHeader) -> Slot {
        Slot {
            seq: h.seq,
            onset: Timestamp::from_nanos(h.onset),
            deadline: Timestamp::from_nanos(h.deadline),
            channel: h.channel,
            kind: h.kind,
            flags: TraceFlags::from_bits(h.flags),
            intensity: h.intensity,
            len: h.payload_len,
            payload_crc: h.payload_crc,
        }
    }
}

/// Per-region outcome of crash recovery.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegionRecovery {
    /// Valid traces loaded.
    pub loaded: usize,
    /// Of the loaded traces, those already decayed at recovery time.
    pub expired: usize,
    /// Never-written or tombstoned slots.
    pub empty: usize,
    /// Slots discarded because a checksum or field validation failed
    /// (e.g. a write torn by a crash).
    pub corrupt: usize,
    /// Highest trace id found.
    pub max_seq: u64,
    /// Latest onset found (ns).
    pub max_onset: u64,
}

/// One modality's sensory store.
#[derive(Debug)]
pub struct ModalityStore {
    modality: Modality,
    params: ModalityParams,
    law: DecayLaw,
    stride: usize,
    cursor: RingCursor,
    slots: Box<[Slot]>,
    arena: Box<[u8]>,
    last_onset: Timestamp,
    max_seq: u64,
    counters: ModalityCounters,
    file: Option<Arc<StoreFile>>,
}

impl ModalityStore {
    /// Creates an empty in-memory store.
    pub fn new(modality: Modality, params: ModalityParams, policy: CapacityPolicy) -> Result<Self> {
        params.validate(modality, policy)?;
        Self::build(modality, params, None)
    }

    /// Creates an empty store backed by a freshly created region of `file`.
    pub(crate) fn new_backed(modality: Modality, file: Arc<StoreFile>) -> Result<Self> {
        let params = file.superblock().region(modality).params();
        Self::build(modality, params, Some(file))
    }

    fn build(modality: Modality, params: ModalityParams, file: Option<Arc<StoreFile>>) -> Result<Self> {
        let law = DecayLaw::from_params(&params)?;
        let stride = match &file {
            Some(f) => f.superblock().region(modality).slot_stride as usize,
            None => slot_stride(params.max_payload) as usize,
        };
        let arena_len = params
            .capacity
            .checked_mul(stride)
            .ok_or_else(|| SensoryError::InvalidConfig(format!("{modality} arena size overflows")))?;
        Ok(ModalityStore {
            modality,
            params,
            law,
            stride,
            cursor: RingCursor::new(params.capacity),
            slots: vec![Slot::EMPTY; params.capacity].into_boxed_slice(),
            arena: vec![0u8; arena_len].into_boxed_slice(),
            last_onset: Timestamp::ZERO,
            max_seq: 0,
            counters: ModalityCounters::default(),
            file,
        })
    }

    /// Rebuilds a store from its persisted region (crash recovery), in O(C).
    pub(crate) fn recover(modality: Modality, file: Arc<StoreFile>, now: Timestamp) -> Result<(Self, RegionRecovery)> {
        let region = file.read_region(modality)?;
        let mut store = Self::build(modality, file.superblock().region(modality).params(), Some(file))?;
        debug_assert_eq!(region.len(), store.arena.len());
        store.arena.copy_from_slice(&region);
        drop(region);

        let mut rep = RegionRecovery::default();
        let max_offset = store.law.persistence_ns().saturating_add(1);
        let mut newest: Option<(u64, usize)> = None;
        for idx in 0..store.params.capacity {
            let base = idx * store.stride;
            let state = SlotHeader::decode(&store.arena[base..], modality, store.params.max_payload);
            match state {
                SlotState::Empty | SlotState::Tombstone => rep.empty += 1,
                SlotState::Corrupt => rep.corrupt += 1,
                SlotState::Occupied(h) => {
                    let payload = &store.arena[base + SLOT_HEADER_SIZE..base + SLOT_HEADER_SIZE + h.payload_len as usize];
                    // The deadline can never exceed onset + T(ε) because A₀ ≤ 1.
                    let plausible = h.deadline - h.onset <= max_offset;
                    if !plausible || !h.payload_matches(payload) {
                        rep.corrupt += 1;
                        continue;
                    }
                    let slot = Slot::from_header(&h);
                    if !slot.retrievable_at(now) {
                        rep.expired += 1;
                    }
                    rep.loaded += 1;
                    rep.max_seq = rep.max_seq.max(h.seq);
                    rep.max_onset = rep.max_onset.max(h.onset);
                    if newest.is_none_or(|(s, _)| h.seq > s) {
                        newest = Some((h.seq, idx));
                    }
                    store.slots[idx] = slot;
                }
            }
        }
        // Head follows the newest trace; length spans back to the oldest occupied slot.
        if let Some((_, idx)) = newest {
            let cap = store.params.capacity;
            let head = (idx + 1) % cap;
            let probe = RingCursor::restore(cap, head, cap);
            let len = probe
                .iter_recent()
                .enumerate()
                .filter(|(_, i)| store.slots[*i].occupied())
                .map(|(k, _)| k + 1)
                .last()
                .unwrap_or(0);
            store.cursor = RingCursor::restore(cap, head, len);
        }
        store.max_seq = rep.max_seq;
        store.last_onset = Timestamp::from_nanos(rep.max_onset);
        Ok((store, rep))
    }

    // ------------------------------------------------------------ accessors

    /// Modality of this store.
    #[inline]
    pub fn modality(&self) -> Modality {
        self.modality
    }

    /// Parameters `(C, τ, ε, max_payload)`.
    #[inline]
    pub fn params(&self) -> &ModalityParams {
        &self.params
    }

    /// Decay law.
    #[inline]
    pub fn law(&self) -> &DecayLaw {
        &self.law
    }

    /// Capacity `C`.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.params.capacity
    }

    /// Ring positions in use (occupied or holes), `≤ C`.
    #[inline]
    pub fn ring_len(&self) -> usize {
        self.cursor.len()
    }

    /// Number of occupied slots (retrievable or decayed). O(C).
    pub fn occupied(&self) -> usize {
        self.slots.iter().filter(|s| s.occupied()).count()
    }

    /// Latest registered onset.
    #[inline]
    pub fn last_onset(&self) -> Timestamp {
        self.last_onset
    }

    /// Highest trace id ever stored here.
    #[inline]
    pub fn max_seq(&self) -> u64 {
        self.max_seq
    }

    /// Counters.
    #[inline]
    pub fn counters(&self) -> ModalityCounters {
        self.counters
    }

    /// Bytes held by the slot arena (constant for the store's lifetime).
    #[inline]
    pub fn footprint_bytes(&self) -> usize {
        self.arena.len() + self.slots.len() * std::mem::size_of::<Slot>()
    }

    // ------------------------------------------------------------ insertion

    /// Checks a stimulus against this store's limits without registering it.
    pub fn validate(&self, stimulus: &Stimulus<'_>, onset: Timestamp) -> Result<()> {
        let m = self.modality;
        if stimulus.payload.len() > self.params.max_payload {
            return Err(SensoryError::PayloadTooLarge {
                modality: m,
                len: stimulus.payload.len(),
                max: self.params.max_payload,
            });
        }
        let a0 = stimulus.intensity;
        if !(a0.is_finite() && a0 > 0.0 && a0 <= 1.0) {
            return Err(SensoryError::InvalidIntensity(a0));
        }
        if !self.law.is_supra_threshold(f64::from(a0)) {
            return Err(SensoryError::BelowThreshold {
                modality: m,
                intensity: a0,
                epsilon: self.law.epsilon(),
            });
        }
        if onset < self.last_onset {
            return Err(SensoryError::TimeRegression {
                modality: m,
                onset,
                last: self.last_onset,
            });
        }
        Ok(())
    }

    /// Registers `stimulus` at `onset`, overwriting the oldest slot when full.
    ///
    /// `next_id` is invoked exactly once, after validation succeeds, to obtain
    /// the trace id (it must return ids greater than any already stored).
    /// O(1) plus the bounded payload copy (Theorem 4.5).
    pub fn register(
        &mut self,
        stimulus: &Stimulus<'_>,
        onset: Timestamp,
        next_id: impl FnOnce() -> TraceId,
    ) -> Result<Registration> {
        if let Err(e) = self.validate(stimulus, onset) {
            self.counters.rejected += 1;
            return Err(e);
        }
        let a0 = f64::from(stimulus.intensity);
        let deadline = self.law.deadline(onset, a0).expect("validated supra-threshold");
        let id = next_id();
        debug_assert!(id.get() > self.max_seq, "trace ids must increase");

        let w = self.cursor.peek_write();
        let old = self.slots[w.index];
        let evicted = old.occupied().then(|| Eviction {
            id: TraceId::new(old.seq).expect("occupied"),
            displaced_while_retrievable: old.retrievable_at(onset),
            attended: old.flags.contains(TraceFlags::ATTENDED),
        });

        let len = stimulus.payload.len();
        let slot = Slot {
            seq: id.get(),
            onset,
            deadline,
            channel: stimulus.channel,
            kind: stimulus.kind,
            flags: TraceFlags::NONE,
            intensity: stimulus.intensity,
            len: len as u32,
            payload_crc: if self.file.is_some() { payload_crc(stimulus.payload) } else { 0 },
        };
        let base = w.index * self.stride;
        let start = base + SLOT_HEADER_SIZE;
        self.arena[start..start + len].copy_from_slice(stimulus.payload);

        if let Some(file) = &self.file {
            slot.header(self.modality).encode_into(&mut self.arena[base..start]);
            if let Err(e) = file.write_slot(self.modality, w.index, &self.arena[base..start + len]) {
                // The arena slot (and possibly the disk slot) no longer holds
                // the old trace: mark it lost rather than serve stale bytes.
                self.slots[w.index] = Slot::EMPTY;
                self.counters.rejected += 1;
                self.counters.write_errors += 1;
                return Err(e);
            }
        }

        self.cursor.push();
        self.slots[w.index] = slot;
        self.last_onset = onset;
        self.max_seq = id.get();
        let c = &mut self.counters;
        c.registered += 1;
        c.payload_bytes += len as u64;
        match evicted {
            Some(ev) if ev.displaced_while_retrievable => c.displaced += 1,
            Some(_) => c.decayed_evictions += 1,
            None => {}
        }
        Ok(Registration {
            id,
            modality: self.modality,
            onset,
            deadline,
            evicted,
        })
    }

    // ------------------------------------------------------------ retrieval

    fn view(&self, idx: usize, now: Timestamp) -> Option<TraceView<'_>> {
        let s = &self.slots[idx];
        if !s.retrievable_at(now) {
            return None;
        }
        let start = idx * self.stride + SLOT_HEADER_SIZE;
        Some(TraceView {
            meta: s.meta(self.modality),
            at: now,
            activation: self.law.activation_ns(f64::from(s.intensity), now.nanos_since(s.onset)),
            payload: &self.arena[start..start + s.len as usize],
        })
    }

    /// Reads the `k`-th most recent item (`k = 0` is the newest) if it is
    /// retrievable at `now`, updating read counters. O(1) (Theorem 4.5).
    pub fn get(&mut self, k: usize, now: Timestamp) -> Option<TraceView<'_>> {
        self.counters.reads += 1;
        let idx = self.cursor.kth_recent(k);
        let hit = idx.is_some_and(|i| self.slots[i].retrievable_at(now));
        if hit {
            self.counters.hits += 1;
        } else {
            self.counters.misses += 1;
        }
        idx.and_then(|i| self.view(i, now))
    }

    /// Like [`get`](Self::get) but without touching counters (`&self`).
    pub fn peek(&self, k: usize, now: Timestamp) -> Option<TraceView<'_>> {
        self.cursor.kth_recent(k).and_then(|i| self.view(i, now))
    }

    /// Retrievable traces, newest first. Visits at most `C` slots.
    pub fn iter_retrievable(&self, now: Timestamp) -> impl Iterator<Item = TraceView<'_>> + '_ {
        self.cursor.iter_recent().filter_map(move |i| self.view(i, now))
    }

    /// Number of traces retrievable at `now`. O(C).
    pub fn retrievable_count(&self, now: Timestamp) -> usize {
        self.slots.iter().filter(|s| s.retrievable_at(now)).count()
    }

    /// Looks up a trace by id if it is still stored and retrievable. O(C).
    pub fn find(&self, id: TraceId, now: Timestamp) -> Option<TraceView<'_>> {
        self.slot_of(id).and_then(|i| self.view(i, now))
    }

    fn slot_of(&self, id: TraceId) -> Option<usize> {
        self.slots.iter().position(|s| s.seq == id.get())
    }

    // ------------------------------------------------------------ mutation

    fn rewrite_header(&mut self, idx: usize) -> Result<()> {
        let Some(file) = &self.file else { return Ok(()) };
        if file.is_read_only() {
            // Read-only views (e.g. a `Resume` rebase) change memory only.
            return Ok(());
        }
        let base = idx * self.stride;
        let header = if self.slots[idx].occupied() {
            self.slots[idx].header(self.modality)
        } else {
            SlotHeader::tombstone(self.modality)
        };
        header.encode_into(&mut self.arena[base..base + SLOT_HEADER_SIZE]);
        file.write_slot(self.modality, idx, &self.arena[base..base + SLOT_HEADER_SIZE])
            .inspect_err(|_| self.counters.write_errors += 1)
    }

    /// Marks the trace `id` as attended. Returns `false` if it is no longer stored.
    pub fn mark_attended(&mut self, id: TraceId) -> Result<bool> {
        let Some(idx) = self.slot_of(id) else { return Ok(false) };
        if !self.slots[idx].flags.contains(TraceFlags::ATTENDED) {
            self.slots[idx].flags = self.slots[idx].flags.with(TraceFlags::ATTENDED);
            self.rewrite_header(idx)?;
        }
        self.counters.attended += 1;
        Ok(true)
    }

    /// Erases trace `id` (tombstones its slot). Returns whether it was stored.
    pub fn forget(&mut self, id: TraceId) -> Result<bool> {
        let Some(idx) = self.slot_of(id) else { return Ok(false) };
        self.slots[idx] = Slot::EMPTY;
        self.counters.forgotten += 1;
        self.rewrite_header(idx)?;
        Ok(true)
    }

    /// Erases every occupied slot whose trace has decayed below `ε` at `now`,
    /// so expired sensory content no longer resides in memory or on disk.
    /// Returns the number of slots erased. O(C).
    pub fn forget_expired(&mut self, now: Timestamp) -> Result<usize> {
        let mut n = 0;
        for idx in 0..self.slots.len() {
            let s = self.slots[idx];
            if s.occupied() && now > s.deadline {
                self.slots[idx] = Slot::EMPTY;
                self.counters.forgotten += 1;
                self.rewrite_header(idx)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Erases all traces and resets the ring.
    pub fn clear(&mut self) -> Result<()> {
        for idx in 0..self.slots.len() {
            if self.slots[idx].occupied() {
                self.slots[idx] = Slot::EMPTY;
                self.counters.forgotten += 1;
                self.rewrite_header(idx)?;
            }
        }
        self.cursor.clear();
        Ok(())
    }

    /// Shifts every stored onset and deadline forward by `shift_ns`
    /// (used by [`crate::RecoveryPolicy::Resume`] to freeze time while offline).
    pub(crate) fn rebase(&mut self, shift_ns: u64) -> Result<()> {
        if shift_ns == 0 {
            return Ok(());
        }
        for idx in 0..self.slots.len() {
            if self.slots[idx].occupied() {
                let s = &mut self.slots[idx];
                s.onset = s.onset.saturating_add_nanos(shift_ns);
                s.deadline = s.deadline.saturating_add_nanos(shift_ns);
                self.rewrite_header(idx)?;
            }
        }
        self.last_onset = self.last_onset.saturating_add_nanos(shift_ns);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(secs: f64) -> Timestamp {
        Timestamp::from_secs_f64(1000.0 + secs)
    }

    fn store(m: Modality) -> (ModalityStore, impl FnMut() -> TraceId) {
        let s = ModalityStore::new(m, ModalityParams::canonical(m), CapacityPolicy::Specification).unwrap();
        let mut next = 0u64;
        (s, move || {
            next += 1;
            TraceId::new(next).unwrap()
        })
    }

    #[test]
    fn register_get_and_decay() {
        let (mut s, mut ids) = store(Modality::Iconic);
        let r = s.register(&Stimulus::new(b"frame-0").channel(2), t(0.0), &mut ids).unwrap();
        assert_eq!(r.id.get(), 1);
        assert!(r.evicted.is_none());
        let v = s.get(0, t(0.25)).unwrap();
        assert_eq!(v.payload, b"frame-0");
        assert_eq!(v.meta.channel, 2);
        assert!((v.activation - (-1.0f64).exp()).abs() < 1e-9);
        // Past T(ε) = 1.1513 s the trace is no longer retrievable (Axiom 3.4).
        assert!(s.get(0, t(1.15)).is_some());
        assert!(s.get(0, t(1.16)).is_none());
        assert_eq!(s.counters().hits, 2);
        assert_eq!(s.counters().misses, 1);
    }

    #[test]
    fn capacity_overwrite_reports_eviction_kind() {
        let (mut s, mut ids) = store(Modality::Echoic); // C = 5
        for i in 0..5 {
            s.register(&Stimulus::new(&[i]), t(f64::from(i) * 0.01), &mut ids).unwrap();
        }
        let r = s.register(&Stimulus::new(&[5]), t(0.05), &mut ids).unwrap();
        let ev = r.evicted.unwrap();
        assert_eq!(ev.id.get(), 1);
        assert!(ev.displaced_while_retrievable);
        // Much later, the oldest has decayed when overwritten.
        let r = s.register(&Stimulus::new(&[6]), t(100.0), &mut ids).unwrap();
        assert!(!r.evicted.unwrap().displaced_while_retrievable);
        assert_eq!(s.counters().displaced, 1);
        assert_eq!(s.counters().decayed_evictions, 1);
        assert_eq!(s.ring_len(), 5);
        assert_eq!(s.peek(0, t(100.0)).unwrap().payload, &[6]);
        assert!(s.peek(1, t(100.0)).is_none());
    }

    #[test]
    fn validation_rejects_bad_stimuli_without_consuming_ids() {
        let m = Modality::Haptic;
        let p = ModalityParams {
            max_payload: 4,
            ..ModalityParams::canonical(m)
        };
        let mut s = ModalityStore::new(m, p, CapacityPolicy::Specification).unwrap();
        let mut calls = 0;
        let mut ids = || {
            calls += 1;
            TraceId::new(calls).unwrap()
        };
        assert!(matches!(
            s.register(&Stimulus::new(b"12345"), t(0.0), &mut ids),
            Err(SensoryError::PayloadTooLarge { len: 5, max: 4, .. })
        ));
        for bad in [0.0f32, -0.5, 1.5, f32::NAN] {
            assert!(matches!(
                s.register(&Stimulus::new(b"").intensity(bad), t(0.0), &mut ids),
                Err(SensoryError::InvalidIntensity(_))
            ));
        }
        assert!(matches!(
            s.register(&Stimulus::new(b"").intensity(0.005), t(0.0), &mut ids),
            Err(SensoryError::BelowThreshold { .. })
        ));
        s.register(&Stimulus::new(b"ok"), t(1.0), &mut ids).unwrap();
        assert!(matches!(
            s.register(&Stimulus::new(b"ok"), t(0.5), &mut ids),
            Err(SensoryError::TimeRegression { .. })
        ));
        assert_eq!(calls, 1);
        assert_eq!(s.counters().rejected, 7);
    }

    #[test]
    fn intensity_shortens_persistence() {
        let (mut s, mut ids) = store(Modality::Echoic);
        let r = s.register(&Stimulus::new(b"x").intensity(0.1), t(0.0), &mut ids).unwrap();
        // τ ln(0.1/0.01) = 1.5 × ln 10 = 3.4539 s
        let life = r.deadline.nanos_since(r.onset) as f64 * 1e-9;
        assert!((life - 1.5 * 10f64.ln()).abs() < 1e-6);
        assert!(s.peek(0, t(3.45)).is_some());
        assert!(s.peek(0, t(3.46)).is_none());
    }

    #[test]
    fn retrievable_iteration_newest_first_and_bounded() {
        let (mut s, mut ids) = store(Modality::Iconic);
        for i in 0..100u32 {
            s.register(&Stimulus::new(&i.to_le_bytes()), t(f64::from(i) * 0.001), &mut ids).unwrap();
        }
        let v: Vec<u64> = s.iter_retrievable(t(0.1)).map(|v| v.meta.id.get()).collect();
        assert_eq!(v, (89..=100).rev().collect::<Vec<_>>());
        assert_eq!(s.retrievable_count(t(0.1)), 12);
        assert_eq!(s.retrievable_count(t(10.0)), 0);
        assert!(s.find(TraceId::new(95).unwrap(), t(0.1)).is_some());
        assert!(s.find(TraceId::new(5).unwrap(), t(0.1)).is_none());
    }

    #[test]
    fn forget_attend_clear() {
        let (mut s, mut ids) = store(Modality::Haptic);
        let a = s.register(&Stimulus::new(b"a"), t(0.0), &mut ids).unwrap().id;
        let b = s.register(&Stimulus::new(b"b").intensity(0.02), t(0.0), &mut ids).unwrap().id;
        assert!(s.mark_attended(a).unwrap());
        assert!(s.peek(1, t(0.0)).unwrap().meta.attended());
        // b expires at 0.8 × ln 2 = 0.5545 s.
        assert_eq!(s.forget_expired(t(1.0)).unwrap(), 1);
        assert!(s.find(b, t(0.0)).is_none());
        assert!(s.forget(a).unwrap());
        assert!(!s.forget(a).unwrap());
        assert_eq!(s.occupied(), 0);
        s.register(&Stimulus::new(b"c"), t(1.0), &mut ids).unwrap();
        s.clear().unwrap();
        assert_eq!(s.ring_len(), 0);
        assert!(!s.mark_attended(a).unwrap());
    }
}
