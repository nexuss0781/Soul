use std::iter::FusedIterator;

use crate::{Chunk, Config, Error, Result};

/// Maximum configured slot count across Miller (`7 +- 2`) and Cowan (`4 +- 1`).
pub(crate) const MAX_CAPACITY: usize = 9;

/// Sink trait implemented by downstream AGI substrates (for example Working Memory
/// executive buffers or Long-Term Memory episodic encoders) to receive non-destructive,
/// threshold-gated readout from short-term memory.
pub trait DownstreamSink {
    /// Inspect one candidate resident chunk in FIFO order. Return `true` if accepted.
    fn accept(&mut self, status: &ChunkStatus<'_>) -> bool;
}

/// Result of admitting a new chunk into the bounded FIFO queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admission {
    /// Assigned stable nonzero chunk ID.
    pub id: u64,
    /// Oldest chunk evicted due to full capacity, if any.
    pub evicted: Option<Chunk>,
}

/// Operational telemetry counters (saturating on overflow; persisted in `.stmem`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Total chunks accepted via enqueue.
    pub admissions: u64,
    /// Oldest chunks displaced by full-queue FIFO eviction.
    pub evictions: u64,
    /// Oldest chunks explicitly removed via dequeue.
    pub dequeues: u64,
    /// Individual chunk rehearsal resets completed.
    pub rehearsals: u64,
    /// External distractor exposures recorded.
    pub external_exposures: u64,
    /// Explicit store clears performed.
    pub clears: u64,
}

/// Evaluated state of a resident chunk at a specific query timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkStatus<'a> {
    /// Borrowed reference to the resident chunk.
    pub chunk: &'a Chunk,
    /// Zero-based FIFO position (`0` is oldest, `len - 1` is newest).
    pub fifo_index: usize,
    /// Elapsed nanoseconds since original insertion.
    pub age_ns: u64,
    /// Elapsed nanoseconds since latest activation (insertion or rehearsal).
    pub elapsed_ns: u64,
    /// Intervening exposures since latest activation.
    pub intervening_exposures: u64,
    /// Deterministic retention score in `[0.0, 1.0]`.
    pub retention: f64,
}

/// Bounded in-RAM FIFO short-term memory store (Vol. II).
///
/// Ring slots are stored inline (`[Option<Chunk>; 9]`) with zero heap allocation
/// for the queue spine; each resident chunk owns a bounded encoded payload slice.
#[derive(Debug, Clone)]
pub struct Memory {
    pub(crate) cfg: Config,
    pub(crate) slots: [Option<Chunk>; MAX_CAPACITY],
    pub(crate) head: usize,
    pub(crate) len: usize,
    pub(crate) next_id: u64,
    pub(crate) total_exposures: u64,
    pub(crate) last_mutation_ns: u64,
    pub(crate) stats: Stats,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

impl Memory {
    /// Create an empty short-term memory with validated `cfg`.
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            slots: std::array::from_fn(|_| None),
            head: 0,
            len: 0,
            next_id: 1,
            total_exposures: 0,
            last_mutation_ns: 0,
            stats: Stats::default(),
        }
    }

    /// Validated configuration governing this instance.
    pub const fn config(&self) -> Config {
        self.cfg
    }

    /// Maximum number of resident chunks (`C`).
    pub const fn capacity(&self) -> usize {
        self.cfg.capacity
    }

    /// Current number of resident chunks (`0..=C`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no chunks are currently stored.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the FIFO queue is at capacity (`len == C`).
    pub const fn is_full(&self) -> bool {
        self.len == self.cfg.capacity
    }

    /// Next monotonic chunk ID that will be assigned on admission.
    pub const fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Cumulative exposure counter across chunk admissions and external distractors.
    pub const fn total_exposures(&self) -> u64 {
        self.total_exposures
    }

    /// Timestamp (ns) of the latest accepted state mutation.
    pub const fn last_mutation_at(&self) -> u64 {
        self.last_mutation_ns
    }

    /// Operational telemetry counters.
    pub const fn stats(&self) -> Stats {
        self.stats
    }

    /// Total encoded payload bytes across resident chunks (`<= cfg.payload_bound()`).
    pub fn encoded_bytes(&self) -> usize {
        self.iter().map(Chunk::encoded_len).sum()
    }

    /// Total bound raw items currently held across all resident chunks.
    pub fn raw_item_count(&self) -> usize {
        self.iter().map(Chunk::raw_count).sum()
    }

    fn check_time(&self, now: u64) -> Result<()> {
        if now < self.last_mutation_ns {
            return Err(Error::ClockRegression);
        }
        Ok(())
    }

    fn phys_index(&self, fifo_offset: usize) -> usize {
        (self.head + fifo_offset) % self.cfg.capacity
    }

    /// Constant-time peek at the oldest resident chunk (FIFO head) without removing
    /// or refreshing it.
    pub fn peek(&self) -> Option<&Chunk> {
        if self.len == 0 {
            None
        } else {
            self.slots[self.head].as_ref()
        }
    }

    /// Constant-time peek at the newest resident chunk (FIFO tail) without removing
    /// or refreshing it.
    pub fn peek_newest(&self) -> Option<&Chunk> {
        if self.len == 0 {
            None
        } else {
            self.slots[self.phys_index(self.len - 1)].as_ref()
        }
    }

    /// Constant-time access by FIFO index (`0` = oldest, `len - 1` = newest).
    pub fn at_fifo(&self, index: usize) -> Option<&Chunk> {
        if index >= self.len {
            None
        } else {
            self.slots[self.phys_index(index)].as_ref()
        }
    }

    /// Bind `items` (`k >= 1`) into a single chunk and enqueue it at `now` (ns).
    ///
    /// When full, displaces and returns the oldest chunk in `O(1)` queue updates.
    /// Every accepted chunk counts as one intervening exposure for older chunks.
    pub fn enqueue<B: AsRef<[u8]>>(
        &mut self,
        items: &[B],
        source: u128,
        now: u64,
    ) -> Result<Admission> {
        self.check_time(now)?;
        let data = Chunk::encode(items, self.cfg)?;
        let id = self.next_id;
        let new_next_id = self.next_id.checked_add(1).ok_or(Error::Exhausted)?;
        let new_exposures = self
            .total_exposures
            .checked_add(1)
            .ok_or(Error::Exhausted)?;

        let chunk = Chunk {
            id,
            inserted: now,
            rehearsed: now,
            baseline: new_exposures,
            source,
            count: items.len(),
            data,
        };

        let evicted = if self.len == self.cfg.capacity {
            let old = self.slots[self.head].replace(chunk);
            self.head = (self.head + 1) % self.cfg.capacity;
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            old
        } else {
            let tail = self.phys_index(self.len);
            self.slots[tail] = Some(chunk);
            self.len += 1;
            None
        };

        self.next_id = new_next_id;
        self.total_exposures = new_exposures;
        self.last_mutation_ns = now;
        self.stats.admissions = self.stats.admissions.saturating_add(1);

        Ok(Admission { id, evicted })
    }

    /// Convenience wrapper to enqueue a single raw item (`k = 1`) as one chunk.
    pub fn enqueue_single(&mut self, item: &[u8], source: u128, now: u64) -> Result<Admission> {
        self.enqueue(&[item], source, now)
    }

    /// Constant-time removal of the oldest chunk (FIFO head) at `now` (ns).
    pub fn dequeue(&mut self, now: u64) -> Result<Option<Chunk>> {
        self.check_time(now)?;
        self.last_mutation_ns = now;
        if self.len == 0 {
            return Ok(None);
        }
        let chunk = self.slots[self.head].take();
        self.head = (self.head + 1) % self.cfg.capacity;
        self.len -= 1;
        if self.len == 0 {
            self.head = 0;
        }
        self.stats.dequeues = self.stats.dequeues.saturating_add(1);
        Ok(chunk)
    }

    /// Look up a resident chunk by its stable `id` without refreshing it.
    pub fn get(&self, id: u64) -> Option<&Chunk> {
        self.iter().find(|c| c.id == id)
    }

    /// Iterate resident chunks in FIFO order (oldest to newest).
    pub fn iter(&self) -> FifoIter<'_> {
        FifoIter {
            mem: self,
            offset: 0,
        }
    }

    /// Intervening exposures accrued by a resident `chunk` since its latest activation.
    pub const fn intervening_exposures(&self, chunk: &Chunk) -> u64 {
        self.total_exposures.saturating_sub(chunk.baseline)
    }

    fn status_for<'a>(
        &self,
        chunk: &'a Chunk,
        fifo_index: usize,
        now: u64,
    ) -> Result<ChunkStatus<'a>> {
        let age_ns = now
            .checked_sub(chunk.inserted)
            .ok_or(Error::ClockRegression)?;
        let elapsed_ns = now
            .checked_sub(chunk.rehearsed)
            .ok_or(Error::ClockRegression)?;
        let intervening_exposures = self.intervening_exposures(chunk);
        let retention = self
            .cfg
            .decay
            .retention(elapsed_ns, intervening_exposures)?;
        Ok(ChunkStatus {
            chunk,
            fifo_index,
            age_ns,
            elapsed_ns,
            intervening_exposures,
            retention,
        })
    }

    /// Compute the deterministic retention score in `[0.0, 1.0]` for resident `id` at `now`.
    pub fn retention(&self, id: u64, now: u64) -> Result<f64> {
        Ok(self.inspect(id, now)?.retention)
    }

    /// Inspect full timing, interference, and retention status of resident `id` at `now`.
    pub fn inspect(&self, id: u64, now: u64) -> Result<ChunkStatus<'_>> {
        self.check_time(now)?;
        for (idx, chunk) in self.iter().enumerate() {
            if chunk.id == id {
                return self.status_for(chunk, idx, now);
            }
        }
        Err(Error::NotFound)
    }

    /// Inspect all resident chunks in FIFO order at `now`.
    pub fn inspect_all(&self, now: u64) -> Result<Vec<ChunkStatus<'_>>> {
        self.check_time(now)?;
        let mut out = Vec::with_capacity(self.len);
        for (idx, chunk) in self.iter().enumerate() {
            out.push(self.status_for(chunk, idx, now)?);
        }
        Ok(out)
    }

    /// Non-destructively recall all resident chunks in FIFO order whose retention at `now`
    /// is at least `min_retention` (`0.0..=1.0`).
    pub fn recall_above(&self, min_retention: f64, now: u64) -> Result<Vec<ChunkStatus<'_>>> {
        if !min_retention.is_finite() || !(0.0..=1.0).contains(&min_retention) {
            return Err(Error::Config("min_retention must be within 0.0..=1.0"));
        }
        self.check_time(now)?;
        let mut out = Vec::with_capacity(self.len);
        for (idx, chunk) in self.iter().enumerate() {
            let st = self.status_for(chunk, idx, now)?;
            if st.retention >= min_retention {
                out.push(st);
            }
        }
        Ok(out)
    }

    /// Deliver up to `limit` resident chunks in FIFO order whose retention at `now`
    /// is at least `min_retention` (`0.0..=1.0`) to a [`DownstreamSink`].
    ///
    /// Non-destructive: read chunks are neither removed nor rehearsed automatically.
    /// Returns the stable IDs accepted by `sink`.
    pub fn transfer_recall<S: DownstreamSink + ?Sized>(
        &self,
        min_retention: f64,
        limit: usize,
        now: u64,
        sink: &mut S,
    ) -> Result<Vec<u64>> {
        if !min_retention.is_finite() || !(0.0..=1.0).contains(&min_retention) {
            return Err(Error::Config("min_retention must be within 0.0..=1.0"));
        }
        self.check_time(now)?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut accepted = Vec::with_capacity(limit.min(self.len));
        for (idx, chunk) in self.iter().enumerate() {
            if accepted.len() >= limit {
                break;
            }
            let st = self.status_for(chunk, idx, now)?;
            if st.retention >= min_retention && sink.accept(&st) {
                accepted.push(chunk.id);
            }
        }
        Ok(accepted)
    }

    /// Perform explicit maintenance rehearsal on chunk `id` at `now` (ns),
    /// resetting its temporal decay clock and interference baseline while
    /// preserving FIFO order and original insertion time.
    pub fn rehearse(&mut self, id: u64, now: u64) -> Result<&Chunk> {
        self.check_time(now)?;
        let mut found_phys = None;
        for offset in 0..self.len {
            let phys = self.phys_index(offset);
            if let Some(c) = &self.slots[phys] {
                if c.id == id {
                    found_phys = Some(phys);
                    break;
                }
            }
        }
        let phys = found_phys.ok_or(Error::NotFound)?;
        let total = self.total_exposures;
        let chunk = self.slots[phys].as_mut().expect("verified occupied slot");
        chunk.rehearsed = now;
        chunk.baseline = total;
        self.last_mutation_ns = now;
        self.stats.rehearsals = self.stats.rehearsals.saturating_add(1);
        Ok(self.slots[phys].as_ref().expect("verified occupied slot"))
    }

    /// Perform an explicit rehearsal pass across all resident chunks at `now` (ns).
    /// Returns the number of rehearsed chunks.
    pub fn rehearse_all(&mut self, now: u64) -> Result<usize> {
        self.check_time(now)?;
        let total = self.total_exposures;
        for offset in 0..self.len {
            let phys = self.phys_index(offset);
            if let Some(chunk) = self.slots[phys].as_mut() {
                chunk.rehearsed = now;
                chunk.baseline = total;
            }
        }
        self.last_mutation_ns = now;
        self.stats.rehearsals = self.stats.rehearsals.saturating_add(self.len as u64);
        Ok(self.len)
    }

    /// Return resident chunk IDs whose elapsed time since latest activation at `now`
    /// is at least `interval_ns`, ordered from stalest (`rehearsed_at` ascending)
    /// to freshest so a bounded host loop can service maintenance rehearsal fairly.
    pub fn due_for_rehearsal(&self, interval_ns: u64, now: u64) -> Result<Vec<u64>> {
        self.check_time(now)?;
        let mut due: Vec<(u64, usize, u64)> = Vec::with_capacity(self.len);
        for (fifo_idx, chunk) in self.iter().enumerate() {
            if now.saturating_sub(chunk.rehearsed) >= interval_ns {
                due.push((chunk.rehearsed, fifo_idx, chunk.id));
            }
        }
        due.sort_by_key(|&(rehearsed, fifo_idx, _)| (rehearsed, fifo_idx));
        Ok(due.into_iter().map(|(_, _, id)| id).collect())
    }

    /// Record `exposures` external distractor events at `now` (ns) without enqueuing
    /// new STM chunks (Waugh & Norman / Peterson distractor interference).
    pub fn record_distractors(&mut self, exposures: u64, now: u64) -> Result<u64> {
        self.check_time(now)?;
        let next_total = self
            .total_exposures
            .checked_add(exposures)
            .ok_or(Error::Exhausted)?;
        self.total_exposures = next_total;
        self.last_mutation_ns = now;
        self.stats.external_exposures = self.stats.external_exposures.saturating_add(exposures);
        Ok(self.total_exposures)
    }

    /// Remove all resident chunks at `now` (ns) while preserving monotonic ID and
    /// exposure lineage. Returns the number of cleared chunks.
    pub fn clear(&mut self, now: u64) -> Result<usize> {
        self.check_time(now)?;
        let removed = self.len;
        self.slots.fill(None);
        self.head = 0;
        self.len = 0;
        self.last_mutation_ns = now;
        self.stats.clears = self.stats.clears.saturating_add(1);
        Ok(removed)
    }
}

/// Borrowed FIFO iterator over resident [`Chunk`]s from oldest to newest.
#[derive(Clone, Debug)]
pub struct FifoIter<'a> {
    mem: &'a Memory,
    offset: usize,
}

impl<'a> Iterator for FifoIter<'a> {
    type Item = &'a Chunk;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.mem.len {
            return None;
        }
        let item = self.mem.at_fifo(self.offset);
        self.offset += 1;
        item
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.mem.len - self.offset;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for FifoIter<'_> {}
impl FusedIterator for FifoIter<'_> {}

impl<'a> IntoIterator for &'a Memory {
    type Item = &'a Chunk;
    type IntoIter = FifoIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
