use crate::{Error, Key, Result, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

/// Nanoseconds per day; retention elapsed time is measured in days.
pub const DAY_NS: u64 = 86_400_000_000_000;
/// Age after which an explicit record becomes eligible for consolidation.
pub const CONSOLIDATION_NS: u64 = 7 * DAY_NS;
/// Initial power-law decay exponent (Wickelgren).
pub const BASE_DECAY: f64 = 0.5;
/// Multiplicative spacing factor per review (Cepeda et al.).
pub const SPACING_D: f64 = 0.7;
/// Power-law-of-practice asymptote, amplitude and exponent (Newell & Rosenbloom).
pub const PRACTICE_A: f64 = 1.0;
/// Power-law-of-practice amplitude.
pub const PRACTICE_B: f64 = 10.0;
/// Power-law-of-practice exponent.
pub const PRACTICE_C: f64 = 0.4;
/// Canonical priming latency reduction in milliseconds.
pub const PRIME_DELTA_MS: u64 = 50;
/// Rescorla–Wagner salience (alpha), US salience (beta) and asymptote (lambda).
pub const RW_ALPHA: f64 = 0.3;
/// Rescorla–Wagner US salience.
pub const RW_BETA: f64 = 0.5;
/// Rescorla–Wagner combined learning rate `alpha * beta`.
pub const RW_RATE: f64 = 0.15;

/// Explicit subsystem selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Personal events bound to time and context.
    Episodic,
    /// General facts and concepts, context-free.
    Semantic,
}

/// One explicit (declarative) record. `reviews` drives the spacing effect;
/// `consolidated` marks systems consolidation (neocortical stage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExplicitRecord {
    pub(crate) key: Key,
    pub(crate) value: Value,
    pub(crate) created: u64,
    pub(crate) last_review: u64,
    pub(crate) reviews: u64,
    pub(crate) consolidated: bool,
}
impl ExplicitRecord {
    /// Cue/context key.
    pub fn key(&self) -> &Key {
        &self.key
    }
    /// Stored event or fact bytes.
    pub fn value(&self) -> &Value {
        &self.value
    }
    /// Original store time in nanoseconds.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Last explicit review time (creation if never reviewed).
    pub fn last_review_at(&self) -> u64 {
        self.last_review
    }
    /// Number of explicit reviews; drives the spacing effect.
    pub fn reviews(&self) -> u64 {
        self.reviews
    }
    /// Whether systems consolidation has promoted this record.
    pub fn is_consolidated(&self) -> bool {
        self.consolidated
    }
    /// Current decay exponent `c = 0.5 * 0.7^reviews`.
    pub fn decay_exponent(&self) -> f64 {
        decay_exponent(self.reviews)
    }
    /// Power-law retention `R = (1 + elapsed_days)^-c` at `now`.
    pub fn retention(&self, now: u64) -> f64 {
        power_retention(now.saturating_sub(self.last_review), self.reviews)
    }
}

/// One procedural (skill) record: a production rule with practice count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcedureRecord {
    pub(crate) key: Key,
    pub(crate) practices: u64,
    pub(crate) created: u64,
    pub(crate) last_practice: u64,
}
impl ProcedureRecord {
    /// Condition key.
    pub fn key(&self) -> &Key {
        &self.key
    }
    /// Number of practice repetitions.
    pub fn practices(&self) -> u64 {
        self.practices
    }
    /// Creation time in nanoseconds.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Last practice time in nanoseconds.
    pub fn last_practice_at(&self) -> u64 {
        self.last_practice
    }
    /// Skill strength `1 - (1+n)^-0.4` in [0, 1).
    pub fn strength(&self) -> f64 {
        procedure_strength(self.practices)
    }
    /// Predicted execution time `1 + 10*n^-0.4` seconds.
    pub fn predicted_time_secs(&self) -> f64 {
        predicted_time_secs(self.practices)
    }
}

/// One priming record: prior exposure facilitates later latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimingRecord {
    pub(crate) key: Key,
    pub(crate) exposures: u64,
    pub(crate) created: u64,
    pub(crate) last_prime: u64,
}
impl PrimingRecord {
    /// Stimulus key.
    pub fn key(&self) -> &Key {
        &self.key
    }
    /// Number of exposures.
    pub fn exposures(&self) -> u64 {
        self.exposures
    }
    /// Creation time in nanoseconds.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Last exposure time in nanoseconds.
    pub fn last_prime_at(&self) -> u64 {
        self.last_prime
    }
    /// Whether the stimulus has been primed.
    pub fn is_primed(&self) -> bool {
        self.exposures > 0
    }
    /// Facilitated latency: `base - 50ms` when primed, else `base`.
    pub fn latency_ms(&self, base_ms: u64) -> u64 {
        if self.is_primed() {
            base_ms.saturating_sub(PRIME_DELTA_MS)
        } else {
            base_ms
        }
    }
}

/// One conditioning record: associative strength under Rescorla–Wagner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConditioningRecord {
    pub(crate) key: Key,
    pub(crate) strength: f64,
    pub(crate) trials: u64,
    pub(crate) created: u64,
    pub(crate) last_trial: u64,
}
impl ConditioningRecord {
    /// Conditioned-stimulus key.
    pub fn key(&self) -> &Key {
        &self.key
    }
    /// Associative strength `V` in [0, 1].
    pub fn strength(&self) -> f64 {
        self.strength
    }
    /// Number of conditioning trials.
    pub fn trials(&self) -> u64 {
        self.trials
    }
    /// Creation time in nanoseconds.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Last trial time in nanoseconds.
    pub fn last_trial_at(&self) -> u64 {
        self.last_trial
    }
}

/// Saturating telemetry, never used as semantic identity counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Successful explicit stores (insert or overwrite).
    pub explicit_stores: u64,
    /// Explicit reviews.
    pub reviews: u64,
    /// Records promoted by consolidation.
    pub consolidations: u64,
    /// Explicit forgets that removed a record.
    pub forgets: u64,
    /// Procedural practices.
    pub practices: u64,
    /// Priming exposures.
    pub primes: u64,
    /// Conditioning trials.
    pub trials: u64,
}

/// Internal store selector used by the change journal and record diff.
/// Variant order defines canonical batch ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Branch {
    Episodic,
    Semantic,
    Procedural,
    Priming,
    Conditioning,
}

/// One atomic state change between two memory snapshots: an upsert of a full
/// record or a delete of one key. Durable batches are sequences of entries.
/// Upserts deliberately carry whole inline records (bounded, Copy) while
/// deletes carry only a key, so the variant size skew is by design.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Entry {
    UpsertExplicit(Kind, ExplicitRecord),
    UpsertProcedural(ProcedureRecord),
    UpsertPriming(PrimingRecord),
    UpsertConditioning(ConditioningRecord),
    DeleteExplicit(Kind, Key),
    DeleteProcedural(Key),
    DeletePriming(Key),
    DeleteConditioning(Key),
}
impl Entry {
    /// Canonical sort key: subsystem ordinal then key bytes.
    pub(crate) fn order(&self) -> (u8, &[u8]) {
        match self {
            Self::UpsertExplicit(Kind::Episodic, r) => (1, r.key.bytes()),
            Self::UpsertExplicit(Kind::Semantic, r) => (2, r.key.bytes()),
            Self::UpsertProcedural(r) => (3, r.key.bytes()),
            Self::UpsertPriming(r) => (4, r.key.bytes()),
            Self::UpsertConditioning(r) => (5, r.key.bytes()),
            Self::DeleteExplicit(Kind::Episodic, k) => (1, k.bytes()),
            Self::DeleteExplicit(Kind::Semantic, k) => (2, k.bytes()),
            Self::DeleteProcedural(k) => (3, k.bytes()),
            Self::DeletePriming(k) => (4, k.bytes()),
            Self::DeleteConditioning(k) => (5, k.bytes()),
        }
    }
}

/// Journal bound before falling back to a full snapshot diff. A standalone
/// `Memory` pays bounded bookkeeping; large transactions simply diff the
/// whole store, which is the same `O(n)` bound a full encode would pay.
pub(crate) const JOURNAL_MAX: usize = 4096;

/// Complete long-term memory engine. Five independent `BTreeMap` stores give
/// worst-case `O(log n)` lookup; no linear scans or pairwise structures.
/// Share using a host Mutex when needed; independent instances require no
/// global lock. RAM mutations are immediate; durability is added by `Store`.
#[derive(Clone)]
pub struct Memory {
    pub(crate) episodic: BTreeMap<Key, ExplicitRecord>,
    pub(crate) semantic: BTreeMap<Key, ExplicitRecord>,
    pub(crate) procedural: BTreeMap<Key, ProcedureRecord>,
    pub(crate) priming: BTreeMap<Key, PrimingRecord>,
    pub(crate) conditioning: BTreeMap<Key, ConditioningRecord>,
    pub(crate) now: u64,
    pub(crate) stats: Stats,
    pub(crate) journal: Option<BTreeSet<(Branch, Key)>>,
    pub(crate) cleared: bool,
    /// Instance tag: clones share it; `Memory::new()` never does. A candidate
    /// whose instance differs from its committed base was replaced wholesale
    /// (`*memory = ...`), so its diff must compare the whole store.
    pub(crate) instance: u64,
}

/// Monotonic instance allocator for [`Memory::new`].
static INSTANCE: AtomicU64 = AtomicU64::new(0);
impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}
impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Memory")
            .field("episodic", &self.episodic.len())
            .field("semantic", &self.semantic.len())
            .field("procedural", &self.procedural.len())
            .field("priming", &self.priming.len())
            .field("conditioning", &self.conditioning.len())
            .field("now", &self.now)
            .field("stats", &self.stats)
            .finish()
    }
}
impl PartialEq for Memory {
    fn eq(&self, other: &Self) -> bool {
        self.stores_equal(other)
    }
}
impl Eq for Memory {}
impl Memory {
    /// Empty memory at logical time zero.
    pub fn new() -> Self {
        Self {
            episodic: BTreeMap::new(),
            semantic: BTreeMap::new(),
            procedural: BTreeMap::new(),
            priming: BTreeMap::new(),
            conditioning: BTreeMap::new(),
            now: 0,
            stats: Stats::default(),
            journal: Some(BTreeSet::new()),
            cleared: false,
            instance: INSTANCE.fetch_add(1, Ordering::Relaxed),
        }
    }
    /// Empty memory starting at an already-committed clock reading; used by
    /// recovery so a cleared-but-committed clock cannot be rewound.
    pub(crate) fn with_clock(now: u64) -> Self {
        let mut memory = Self::new();
        memory.now = now;
        memory
    }
    /// Last accepted mutation time; read operations never advance it.
    pub fn last_mutation_ns(&self) -> u64 {
        self.now
    }
    /// Snapshot of saturating operational counters.
    pub fn stats(&self) -> Stats {
        self.stats
    }
    /// Number of episodic records.
    pub fn episodic_len(&self) -> usize {
        self.episodic.len()
    }
    /// Number of semantic records.
    pub fn semantic_len(&self) -> usize {
        self.semantic.len()
    }
    /// Total explicit records.
    pub fn explicit_len(&self) -> usize {
        self.episodic.len() + self.semantic.len()
    }
    /// Number of procedural records.
    pub fn procedural_len(&self) -> usize {
        self.procedural.len()
    }
    /// Number of priming records.
    pub fn priming_len(&self) -> usize {
        self.priming.len()
    }
    /// Number of conditioning records.
    pub fn conditioning_len(&self) -> usize {
        self.conditioning.len()
    }
    /// Total records across all five subsystems.
    pub fn len(&self) -> usize {
        self.explicit_len() + self.procedural.len() + self.priming.len() + self.conditioning.len()
    }
    /// Whether all five subsystems are empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn time(&self, now: u64) -> Result<()> {
        if now < self.now {
            Err(Error::ClockRegression)
        } else {
            Ok(())
        }
    }
    fn branch(kind: Kind) -> Branch {
        match kind {
            Kind::Episodic => Branch::Episodic,
            Kind::Semantic => Branch::Semantic,
        }
    }
    /// Record one touched key in the change journal, falling back to full-diff
    /// mode when the journal overflows.
    fn touch(&mut self, branch: Branch, key: Key) {
        if let Some(set) = &mut self.journal {
            set.insert((branch, key));
            if set.len() > JOURNAL_MAX {
                self.journal = None;
            }
        }
    }
    /// Reset journal bookkeeping after a durable publish or replay.
    pub(crate) fn reset_journal(&mut self) {
        self.journal = Some(BTreeSet::new());
        self.cleared = false;
    }
    /// Apply a validated entry sequence (used by batch replay and tests).
    pub(crate) fn apply_entries(&mut self, entries: &[Entry]) {
        for entry in entries {
            match *entry {
                Entry::UpsertExplicit(kind, record) => {
                    self.explicit_map(kind).insert(record.key, record);
                }
                Entry::UpsertProcedural(record) => {
                    self.procedural.insert(record.key, record);
                }
                Entry::UpsertPriming(record) => {
                    self.priming.insert(record.key, record);
                }
                Entry::UpsertConditioning(record) => {
                    self.conditioning.insert(record.key, record);
                }
                Entry::DeleteExplicit(kind, key) => {
                    self.explicit_map(kind).remove(&key);
                }
                Entry::DeleteProcedural(key) => {
                    self.procedural.remove(&key);
                }
                Entry::DeletePriming(key) => {
                    self.priming.remove(&key);
                }
                Entry::DeleteConditioning(key) => {
                    self.conditioning.remove(&key);
                }
            }
        }
        self.reset_journal();
    }
    /// Publish-time clock and telemetry install after batch replay.
    pub(crate) fn set_clock(&mut self, now: u64) {
        self.now = now;
    }
    /// Publish-time telemetry install after batch replay.
    pub(crate) fn set_stats(&mut self, stats: Stats) {
        self.stats = stats;
    }
    /// Content equality: stores, clock and telemetry, ignoring journal
    /// bookkeeping that is invisible to the memory semantics.
    pub(crate) fn stores_equal(&self, other: &Self) -> bool {
        self.episodic == other.episodic
            && self.semantic == other.semantic
            && self.procedural == other.procedural
            && self.priming == other.priming
            && self.conditioning == other.conditioning
            && self.now == other.now
            && self.stats == other.stats
    }
    /// Complete state as entries (checkpoint full snapshot), canonical order.
    pub(crate) fn full_entries(&self) -> Vec<Entry> {
        let mut out = Vec::with_capacity(self.len());
        for record in self.episodic.values() {
            out.push(Entry::UpsertExplicit(Kind::Episodic, *record));
        }
        for record in self.semantic.values() {
            out.push(Entry::UpsertExplicit(Kind::Semantic, *record));
        }
        for record in self.procedural.values() {
            out.push(Entry::UpsertProcedural(*record));
        }
        for record in self.priming.values() {
            out.push(Entry::UpsertPriming(*record));
        }
        for record in self.conditioning.values() {
            out.push(Entry::UpsertConditioning(*record));
        }
        out
    }
    /// Changes that turn `base` into `self`, in canonical order. The journal
    /// bounds the work to touched keys; overflow or `clear` falls back to a
    /// whole-store comparison with the same output ordering.
    pub(crate) fn diff_since(&self, base: &Self) -> Vec<Entry> {
        let mut out = Vec::new();
        if self.cleared || self.journal.is_none() || self.instance != base.instance {
            self.diff_full(base, &mut out);
            return out;
        }
        for (branch, key) in self.journal.as_ref().expect("journal present") {
            match branch {
                Branch::Episodic => diff_explicit(
                    &self.episodic,
                    &base.episodic,
                    Kind::Episodic,
                    key,
                    &mut out,
                ),
                Branch::Semantic => diff_explicit(
                    &self.semantic,
                    &base.semantic,
                    Kind::Semantic,
                    key,
                    &mut out,
                ),
                Branch::Procedural => diff_one(
                    &self.procedural,
                    &base.procedural,
                    key,
                    &mut out,
                    |r| Entry::UpsertProcedural(*r),
                    |k| Entry::DeleteProcedural(*k),
                ),
                Branch::Priming => diff_one(
                    &self.priming,
                    &base.priming,
                    key,
                    &mut out,
                    |r| Entry::UpsertPriming(*r),
                    |k| Entry::DeletePriming(*k),
                ),
                Branch::Conditioning => diff_one(
                    &self.conditioning,
                    &base.conditioning,
                    key,
                    &mut out,
                    |r| Entry::UpsertConditioning(*r),
                    |k| Entry::DeleteConditioning(*k),
                ),
            }
        }
        out
    }
    fn diff_full(&self, base: &Self, out: &mut Vec<Entry>) {
        for (kind, cand, prev) in [
            (Kind::Episodic, &self.episodic, &base.episodic),
            (Kind::Semantic, &self.semantic, &base.semantic),
        ] {
            for (key, record) in cand {
                if prev.get(key) != Some(record) {
                    out.push(Entry::UpsertExplicit(kind, *record));
                }
            }
            for key in prev.keys() {
                if !cand.contains_key(key) {
                    out.push(Entry::DeleteExplicit(kind, *key));
                }
            }
        }
        for (key, record) in &self.procedural {
            if base.procedural.get(key) != Some(record) {
                out.push(Entry::UpsertProcedural(*record));
            }
        }
        for key in base.procedural.keys() {
            if !self.procedural.contains_key(key) {
                out.push(Entry::DeleteProcedural(*key));
            }
        }
        for (key, record) in &self.priming {
            if base.priming.get(key) != Some(record) {
                out.push(Entry::UpsertPriming(*record));
            }
        }
        for key in base.priming.keys() {
            if !self.priming.contains_key(key) {
                out.push(Entry::DeletePriming(*key));
            }
        }
        for (key, record) in &self.conditioning {
            if base.conditioning.get(key) != Some(record) {
                out.push(Entry::UpsertConditioning(*record));
            }
        }
        for key in base.conditioning.keys() {
            if !self.conditioning.contains_key(key) {
                out.push(Entry::DeleteConditioning(*key));
            }
        }
    }
    fn explicit_map(&mut self, kind: Kind) -> &mut BTreeMap<Key, ExplicitRecord> {
        match kind {
            Kind::Episodic => &mut self.episodic,
            Kind::Semantic => &mut self.semantic,
        }
    }
    fn explicit_ref(&self, kind: Kind) -> &BTreeMap<Key, ExplicitRecord> {
        match kind {
            Kind::Episodic => &self.episodic,
            Kind::Semantic => &self.semantic,
        }
    }
    /// Store (insert or overwrite) one explicit record. Overwriting preserves
    /// creation time, review history and consolidation stage; only the value
    /// changes. Use `forget` then `store` to start a fresh history.
    pub fn store_explicit(&mut self, kind: Kind, key: Key, value: Value, now: u64) -> Result<()> {
        self.time(now)?;
        let map = self.explicit_map(kind);
        if let Some(record) = map.get_mut(&key) {
            record.value = value;
        } else {
            map.insert(
                key,
                ExplicitRecord {
                    key,
                    value,
                    created: now,
                    last_review: now,
                    reviews: 0,
                    consolidated: false,
                },
            );
        }
        self.touch(Self::branch(kind), key);
        self.now = now;
        self.stats.explicit_stores = self.stats.explicit_stores.saturating_add(1);
        Ok(())
    }
    /// Store an episodic record (personal event bound to time/context).
    pub fn store_episodic(&mut self, key: Key, value: Value, now: u64) -> Result<()> {
        self.store_explicit(Kind::Episodic, key, value, now)
    }
    /// Store a semantic record (general fact, context-free).
    pub fn store_semantic(&mut self, key: Key, value: Value, now: u64) -> Result<()> {
        self.store_explicit(Kind::Semantic, key, value, now)
    }
    /// Retrieve one explicit record by key. Read-only: never advances the
    /// clock, reviews or consolidation. Returns `None` when absent.
    pub fn retrieve_explicit(
        &self,
        kind: Kind,
        key: &Key,
        now: u64,
    ) -> Result<Option<&ExplicitRecord>> {
        self.time(now)?;
        Ok(self.explicit_ref(kind).get(key))
    }
    /// Retrieve an episodic record by key.
    pub fn retrieve_episodic(&self, key: &Key, now: u64) -> Result<Option<&ExplicitRecord>> {
        self.retrieve_explicit(Kind::Episodic, key, now)
    }
    /// Retrieve a semantic record by key.
    pub fn retrieve_semantic(&self, key: &Key, now: u64) -> Result<Option<&ExplicitRecord>> {
        self.retrieve_explicit(Kind::Semantic, key, now)
    }
    /// Power-law retention score for one explicit record at `now`.
    pub fn retention_explicit(&self, kind: Kind, key: &Key, now: u64) -> Result<f64> {
        self.time(now)?;
        let record = self.explicit_ref(kind).get(key).ok_or(Error::NotFound)?;
        Ok(record.retention(now))
    }
    /// Retention for an episodic record.
    pub fn retention_episodic(&self, key: &Key, now: u64) -> Result<f64> {
        self.retention_explicit(Kind::Episodic, key, now)
    }
    /// Retention for a semantic record.
    pub fn retention_semantic(&self, key: &Key, now: u64) -> Result<f64> {
        self.retention_explicit(Kind::Semantic, key, now)
    }
    /// Explicit review: reset the forgetting clock and shrink the decay
    /// exponent (spacing effect). The only way retention improves.
    pub fn review_explicit(&mut self, kind: Kind, key: &Key, now: u64) -> Result<()> {
        self.time(now)?;
        let record = self
            .explicit_map(kind)
            .get_mut(key)
            .ok_or(Error::NotFound)?;
        record.reviews = record.reviews.checked_add(1).ok_or(Error::Exhausted)?;
        record.last_review = now;
        self.touch(Self::branch(kind), *key);
        self.now = now;
        self.stats.reviews = self.stats.reviews.saturating_add(1);
        Ok(())
    }
    /// Review an episodic record.
    pub fn review_episodic(&mut self, key: &Key, now: u64) -> Result<()> {
        self.review_explicit(Kind::Episodic, key, now)
    }
    /// Review a semantic record.
    pub fn review_semantic(&mut self, key: &Key, now: u64) -> Result<()> {
        self.review_explicit(Kind::Semantic, key, now)
    }
    /// Forget one explicit record. Idempotent: returns `true` when a record
    /// was removed, `false` when absent. Re-storing the key starts fresh.
    pub fn forget_explicit(&mut self, kind: Kind, key: &Key, now: u64) -> Result<bool> {
        self.time(now)?;
        let removed = self.explicit_map(kind).remove(key).is_some();
        if removed {
            self.stats.forgets = self.stats.forgets.saturating_add(1);
        }
        self.touch(Self::branch(kind), *key);
        self.now = now;
        Ok(removed)
    }
    /// Forget an episodic record.
    pub fn forget_episodic(&mut self, key: &Key, now: u64) -> Result<bool> {
        self.forget_explicit(Kind::Episodic, key, now)
    }
    /// Forget a semantic record.
    pub fn forget_semantic(&mut self, key: &Key, now: u64) -> Result<bool> {
        self.forget_explicit(Kind::Semantic, key, now)
    }
    /// Ordered explicit records in lexicographic key order.
    pub fn explicit_iter(&self, kind: Kind) -> impl Iterator<Item = &ExplicitRecord> {
        self.explicit_ref(kind).values()
    }
    /// Ordered episodic records.
    pub fn episodic_iter(&self) -> impl Iterator<Item = &ExplicitRecord> {
        self.episodic.values()
    }
    /// Ordered semantic records.
    pub fn semantic_iter(&self) -> impl Iterator<Item = &ExplicitRecord> {
        self.semantic.values()
    }
    /// Ordered explicit records with keys in `[start, end)`; `None` is
    /// unbounded. At most `limit` records are returned.
    pub fn explicit_range(
        &self,
        kind: Kind,
        start: Option<Key>,
        end: Option<Key>,
        limit: usize,
    ) -> Vec<ExplicitRecord> {
        let map = self.explicit_ref(kind);
        let mut out = Vec::new();
        if limit == 0 {
            return out;
        }
        match (start, end) {
            (Some(s), Some(e)) if s >= e => return out,
            _ => {}
        }
        let mut iter: Box<dyn Iterator<Item = &ExplicitRecord>> = match (start, end) {
            (Some(s), Some(e)) => Box::new(map.range(s..e).map(|(_, v)| v)),
            (Some(s), None) => Box::new(map.range(s..).map(|(_, v)| v)),
            (None, Some(e)) => Box::new(map.range(..e).map(|(_, v)| v)),
            (None, None) => Box::new(map.values()),
        };
        for record in iter.by_ref().take(limit) {
            out.push(*record);
        }
        out
    }
    /// Episodic records with keys in `[start, end)`, at most `limit`.
    pub fn episodic_range(
        &self,
        start: Option<Key>,
        end: Option<Key>,
        limit: usize,
    ) -> Vec<ExplicitRecord> {
        self.explicit_range(Kind::Episodic, start, end, limit)
    }
    /// Semantic records with keys in `[start, end)`, at most `limit`.
    pub fn semantic_range(
        &self,
        start: Option<Key>,
        end: Option<Key>,
        limit: usize,
    ) -> Vec<ExplicitRecord> {
        self.explicit_range(Kind::Semantic, start, end, limit)
    }
    /// Semantic records whose keys start with `prefix` (empty prefix matches
    /// all), in key order, at most `limit`. Oversized prefixes match nothing.
    pub fn semantic_prefix(&self, prefix: &[u8], limit: usize) -> Vec<ExplicitRecord> {
        if limit == 0 || prefix.len() > crate::KEY_BYTES {
            return Vec::new();
        }
        if prefix.is_empty() {
            return self.semantic.values().take(limit).copied().collect();
        }
        let Ok(start) = Key::new(prefix) else {
            return Vec::new();
        };
        self.semantic
            .range(start..)
            .take_while(|(k, _)| k.bytes().starts_with(prefix))
            .take(limit)
            .map(|(_, v)| *v)
            .collect()
    }
    /// Episodic records whose keys start with `prefix`, at most `limit`.
    pub fn episodic_prefix(&self, prefix: &[u8], limit: usize) -> Vec<ExplicitRecord> {
        if limit == 0 || prefix.len() > crate::KEY_BYTES {
            return Vec::new();
        }
        if prefix.is_empty() {
            return self.episodic.values().take(limit).copied().collect();
        }
        let Ok(start) = Key::new(prefix) else {
            return Vec::new();
        };
        self.episodic
            .range(start..)
            .take_while(|(k, _)| k.bytes().starts_with(prefix))
            .take(limit)
            .map(|(_, v)| *v)
            .collect()
    }
    /// Explicit administrative reset. Clears all five stores but keeps the
    /// clock high-water mark and telemetry so stale reads cannot revive.
    pub fn clear(&mut self, now: u64) -> Result<()> {
        self.time(now)?;
        self.episodic.clear();
        self.semantic.clear();
        self.procedural.clear();
        self.priming.clear();
        self.conditioning.clear();
        self.journal = None;
        self.cleared = true;
        self.now = now;
        Ok(())
    }
    /// Systems consolidation: promote labile explicit records whose age
    /// (`now - created`) is at least seven days to the consolidated stage.
    /// Eligible records are promoted oldest-creation-first; at most
    /// `max_items` records are touched so the pass is bounded regardless of
    /// store size. Returns the number promoted (0 when nothing is eligible).
    /// Idempotent: already-consolidated records are never revisited.
    pub fn consolidate(&mut self, now: u64, max_items: usize) -> Result<usize> {
        self.time(now)?;
        if max_items == 0 {
            return Ok(0);
        }
        let mut eligible: Vec<(u64, Kind, Key)> = Vec::new();
        for (kind, map) in [
            (Kind::Episodic, &self.episodic),
            (Kind::Semantic, &self.semantic),
        ] {
            for record in map.values() {
                if !record.consolidated && now - record.created >= CONSOLIDATION_NS {
                    eligible.push((record.created, kind, record.key));
                }
            }
        }
        if eligible.is_empty() {
            return Ok(0);
        }
        eligible.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut promoted = 0;
        for (_, kind, key) in eligible.into_iter().take(max_items) {
            if let Some(record) = self.explicit_map(kind).get_mut(&key) {
                if !record.consolidated {
                    record.consolidated = true;
                    promoted += 1;
                    self.touch(Self::branch(kind), key);
                }
            }
        }
        if promoted > 0 {
            self.stats.consolidations = self.stats.consolidations.saturating_add(promoted as u64);
            self.now = now;
        }
        Ok(promoted)
    }
    /// One practice repetition of the production rule `key` (create or
    /// update). `O(1)`: strength follows `1 - (1+n)^-0.4`, predicted time
    /// follows `1 + 10*n^-0.4` seconds.
    pub fn practice(&mut self, key: Key, now: u64) -> Result<()> {
        self.time(now)?;
        let record = self.procedural.entry(key).or_insert(ProcedureRecord {
            key,
            practices: 0,
            created: now,
            last_practice: now,
        });
        record.practices = record.practices.checked_add(1).ok_or(Error::Exhausted)?;
        record.last_practice = now;
        self.touch(Branch::Procedural, key);
        self.now = now;
        self.stats.practices = self.stats.practices.saturating_add(1);
        Ok(())
    }
    /// One stimulus exposure for `key` (create or update). `O(1)`: a single
    /// arithmetic update that later reduces retrieval latency by a fixed 50 ms.
    pub fn expose(&mut self, key: Key, now: u64) -> Result<()> {
        self.time(now)?;
        let record = self.priming.entry(key).or_insert(PrimingRecord {
            key,
            exposures: 0,
            created: now,
            last_prime: now,
        });
        record.exposures = record.exposures.checked_add(1).ok_or(Error::Exhausted)?;
        record.last_prime = now;
        self.touch(Branch::Priming, key);
        self.now = now;
        self.stats.primes = self.stats.primes.saturating_add(1);
        Ok(())
    }
    /// One conditioning trial for the CS `key` (create or update). `lambda`
    /// is the trial's asymptote: the US salience for a reinforced trial, or
    /// `0.0` for an unrewarded trial where strength decays toward zero.
    /// Applies `ΔV = αβ(λ − V)` with `αβ = 0.15` in `O(1)`.
    pub fn condition(&mut self, key: Key, lambda: f64, now: u64) -> Result<()> {
        self.time(now)?;
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
            return Err(Error::Invalid("lambda must be within [0, 1]"));
        }
        let record = self.conditioning.entry(key).or_insert(ConditioningRecord {
            key,
            strength: 0.0,
            trials: 0,
            created: now,
            last_trial: now,
        });
        let next = record.strength + RW_RATE * (lambda - record.strength);
        record.strength = next.clamp(0.0, 1.0);
        record.trials = record.trials.checked_add(1).ok_or(Error::Exhausted)?;
        record.last_trial = now;
        self.touch(Branch::Conditioning, key);
        self.now = now;
        self.stats.trials = self.stats.trials.saturating_add(1);
        Ok(())
    }
    /// Retrieve one procedural record. Read-only.
    pub fn procedural(&self, key: &Key, now: u64) -> Result<Option<&ProcedureRecord>> {
        self.time(now)?;
        Ok(self.procedural.get(key))
    }
    /// Retrieve one priming record. Read-only.
    pub fn priming(&self, key: &Key, now: u64) -> Result<Option<&PrimingRecord>> {
        self.time(now)?;
        Ok(self.priming.get(key))
    }
    /// Retrieve one conditioning record. Read-only.
    pub fn conditioning(&self, key: &Key, now: u64) -> Result<Option<&ConditioningRecord>> {
        self.time(now)?;
        Ok(self.conditioning.get(key))
    }
    /// Facilitated latency for a stimulus: `base - 50ms` when primed, else
    /// `base`. An absent record has never been exposed and returns `base`.
    pub fn prime_latency(&self, key: &Key, base_ms: u64, now: u64) -> Result<u64> {
        self.time(now)?;
        Ok(self
            .priming
            .get(key)
            .map(|record| record.latency_ms(base_ms))
            .unwrap_or(base_ms))
    }
    /// Ordered procedural records in lexicographic key order.
    pub fn procedural_iter(&self) -> impl Iterator<Item = &ProcedureRecord> {
        self.procedural.values()
    }
    /// Ordered priming records in lexicographic key order.
    pub fn priming_iter(&self) -> impl Iterator<Item = &PrimingRecord> {
        self.priming.values()
    }
    /// Ordered conditioning records in lexicographic key order.
    pub fn conditioning_iter(&self) -> impl Iterator<Item = &ConditioningRecord> {
        self.conditioning.values()
    }
}

/// Decay exponent after `reviews` spaced reviews: `c = 0.5 * 0.7^reviews`.
pub fn decay_exponent(reviews: u64) -> f64 {
    BASE_DECAY * SPACING_D.powf(reviews as f64)
}

/// Journal diff for one explicit key.
fn diff_explicit(
    cand: &BTreeMap<Key, ExplicitRecord>,
    base: &BTreeMap<Key, ExplicitRecord>,
    kind: Kind,
    key: &Key,
    out: &mut Vec<Entry>,
) {
    match (cand.get(key), base.get(key)) {
        (Some(c), Some(b)) if c == b => {}
        (Some(c), _) => out.push(Entry::UpsertExplicit(kind, *c)),
        (None, Some(_)) => out.push(Entry::DeleteExplicit(kind, *key)),
        (None, None) => {}
    }
}

/// Journal diff for one implicit key with type-specific entry constructors.
fn diff_one<T: PartialEq + Copy>(
    cand: &BTreeMap<Key, T>,
    base: &BTreeMap<Key, T>,
    key: &Key,
    out: &mut Vec<Entry>,
    upsert: impl Fn(&T) -> Entry,
    delete: impl Fn(&Key) -> Entry,
) {
    match (cand.get(key), base.get(key)) {
        (Some(c), Some(b)) if c == b => {}
        (Some(c), _) => out.push(upsert(c)),
        (None, Some(_)) => out.push(delete(key)),
        (None, None) => {}
    }
}

/// Power-law retention `R = (1 + elapsed_days)^-c` for elapsed nanoseconds.
pub fn power_retention(elapsed_ns: u64, reviews: u64) -> f64 {
    let days = elapsed_ns as f64 / DAY_NS as f64;
    (1.0 + days).powf(-decay_exponent(reviews))
}

/// Procedural strength after `practices` repetitions: `1 - (1+n)^-0.4`.
pub fn procedure_strength(practices: u64) -> f64 {
    1.0 - (1.0 + practices as f64).powf(-PRACTICE_C)
}

/// Predicted execution time after `practices` repetitions:
/// `1 + 10 * max(1,n)^-0.4` seconds.
pub fn predicted_time_secs(practices: u64) -> f64 {
    let n = practices.max(1) as f64;
    PRACTICE_A + PRACTICE_B * n.powf(-PRACTICE_C)
}
