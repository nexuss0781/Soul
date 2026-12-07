//! Ring-buffer index arithmetic (Definition 2.4, Theorems 4.5 and 4.7).
//!
//! [`RingCursor`] owns only the head pointer `h` and occupancy; the storage it
//! indexes (slot metadata and a fixed payload arena) lives in the modality
//! store. Separating the arithmetic makes the O(1) argument of Theorem 4.5
//! directly auditable: every method below performs a constant number of
//! integer operations and never iterates over contents or history.
//!
//! * insertion writes at `h` and advances `h ← (h + 1) mod C`;
//! * the `k`-th most recent item lives at `(h − 1 − k) mod C`;
//! * eviction is the implicit overwrite of the oldest slot.

/// Head/occupancy state of a fixed-capacity ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingCursor {
    capacity: usize,
    head: usize,
    len: usize,
}

/// Result of reserving the next write position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteSlot {
    /// Physical slot index to write.
    pub index: usize,
    /// Whether the slot held an item (in ring order) that is now overwritten.
    pub overwrites: bool,
}

impl RingCursor {
    /// Creates an empty cursor. Panics if `capacity == 0` (prevented by
    /// parameter validation upstream).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "ring capacity must be positive");
        RingCursor {
            capacity,
            head: 0,
            len: 0,
        }
    }

    /// Restores a cursor from recovered state. `head` and `len` are clamped
    /// into range.
    pub fn restore(capacity: usize, head: usize, len: usize) -> Self {
        let mut c = RingCursor::new(capacity);
        c.head = head % capacity;
        c.len = len.min(capacity);
        c
    }

    /// Capacity `C`.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Head pointer `h` (next write position).
    #[inline]
    pub fn head(&self) -> usize {
        self.head
    }

    /// Number of ring positions in use (`≤ C`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no positions are in use.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether all `C` positions are in use.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// The position the next push will write, without mutating the cursor.
    #[inline]
    pub fn peek_write(&self) -> WriteSlot {
        WriteSlot {
            index: self.head,
            overwrites: self.len == self.capacity,
        }
    }

    /// Commits a push: advances `h ← (h + 1) mod C`. O(1).
    #[inline]
    pub fn push(&mut self) -> WriteSlot {
        let slot = self.peek_write();
        self.head = if self.head + 1 == self.capacity { 0 } else { self.head + 1 };
        if self.len < self.capacity {
            self.len += 1;
        }
        slot
    }

    /// Physical index of the `k`-th most recent position, `(h − 1 − k) mod C`,
    /// or `None` if `k ≥ len`. O(1).
    #[inline]
    pub fn kth_recent(&self, k: usize) -> Option<usize> {
        if k >= self.len {
            return None;
        }
        // (h - 1 - k) mod C without signed arithmetic; k < len <= C.
        Some((self.head + self.capacity - 1 - k) % self.capacity)
    }

    /// Physical indices from most recent to oldest. Yields at most `C`
    /// items, a constant of the store.
    pub fn iter_recent(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len).map(move |k| (self.head + self.capacity - 1 - k) % self.capacity)
    }

    /// Resets to empty.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_and_kth_recent_follow_definition_2_4() {
        let mut r = RingCursor::new(3);
        assert_eq!(r.kth_recent(0), None);
        assert_eq!(r.push(), WriteSlot { index: 0, overwrites: false });
        assert_eq!(r.push(), WriteSlot { index: 1, overwrites: false });
        assert_eq!(r.kth_recent(0), Some(1));
        assert_eq!(r.kth_recent(1), Some(0));
        assert_eq!(r.kth_recent(2), None);
        assert_eq!(r.push(), WriteSlot { index: 2, overwrites: false });
        assert!(r.is_full());
        assert_eq!(r.push(), WriteSlot { index: 0, overwrites: true });
        assert_eq!(r.head(), 1);
        assert_eq!(r.iter_recent().collect::<Vec<_>>(), vec![0, 2, 1]);
    }

    #[test]
    fn matches_reference_model_for_many_capacities() {
        // Reference: a Vec that keeps the last C pushes.
        for cap in 1..=13 {
            let mut r = RingCursor::new(cap);
            let mut phys = vec![usize::MAX; cap];
            let mut model: Vec<usize> = Vec::new();
            for v in 0..(cap * 5 + 3) {
                let w = r.push();
                phys[w.index] = v;
                model.push(v);
                if model.len() > cap {
                    model.remove(0);
                }
                assert_eq!(r.len(), model.len());
                for k in 0..cap + 1 {
                    let got = r.kth_recent(k).map(|i| phys[i]);
                    let want = model.len().checked_sub(k + 1).map(|i| model[i]);
                    assert_eq!(got, want, "cap={cap} v={v} k={k}");
                }
            }
        }
    }

    #[test]
    fn theorem_4_7_occupancy_is_bounded() {
        let mut r = RingCursor::new(12);
        for _ in 0..100_000 {
            r.push();
            assert!(r.len() <= 12);
        }
        assert_eq!(r.len(), 12);
    }

    #[test]
    fn restore_clamps() {
        let r = RingCursor::restore(5, 7, 9);
        assert_eq!((r.head(), r.len()), (2, 5));
        let mut r = r;
        r.clear();
        assert!(r.is_empty());
    }
}
