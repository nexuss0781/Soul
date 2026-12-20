//! C5: two-sided GLR on residuals, not prediction errors (Prop 6.6).
use super::work;

thread_local! {
    #[cfg(test)]
    static COPIED_NODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(test)]
    static LAST_MAXIMUM_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn fork_mut<T: Clone>(node: &mut std::sync::Arc<T>) -> &mut T {
    if std::sync::Arc::strong_count(node) > 1 {
        #[cfg(test)]
        COPIED_NODES.with(|count| count.set(count.get() + 1));
        work::record_detector_copy();
    }
    std::sync::Arc::make_mut(node)
}

#[cfg(test)]
pub(crate) fn reset_copy_count() {
    COPIED_NODES.with(|count| count.set(0));
}
#[cfg(test)]
pub(crate) fn copy_count() -> usize {
    COPIED_NODES.with(std::cell::Cell::get)
}
#[cfg(test)]
pub(crate) fn last_maximum_visits() -> usize {
    LAST_MAXIMUM_VISITS.with(std::cell::Cell::get)
}

mod blocktree;
mod lichao;
mod windowed;
pub use super::MetaError as DetectorError;
use DetectorError::*;
pub use windowed::Windowed;
fn threshold(h: f64) -> Result<(), DetectorError> {
    if h.is_nan() || h <= 0. {
        Err(ThresholdInvalid)
    } else {
        Ok(())
    }
}
fn advance(p: f64, r: f64) -> Result<f64, DetectorError> {
    let x = p + r;
    if x.is_finite() {
        Ok(x)
    } else {
        Err(NotMonotonePrefix)
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    pub statistic: f64,
    pub tau: usize,
}
fn peak(x: f64, t: usize, p: f64, tau: usize) -> Peak {
    Peak {
        statistic: {
            let d = x - p;
            let square = d * d;
            let denom = 2. * (t - tau) as f64;
            if square.is_infinite() && d.is_finite() {
                (d / denom) * d
            } else {
                square / denom
            }
        },
        tau,
    }
}
/// A completed maximum or a certified lower bound, never an estimated peak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExactMaximum {
    Exact(Peak),
    Capped { bound: f64, ops: usize },
}

/// Unbounded fixed-threshold stream. Query the maximum only when needed.
#[derive(Clone)]
pub struct Detector {
    h: f64,
    p: f64,
    t: usize,
    alarm: lichao::Index,
    blocks: blocktree::Tree,
    /// Nodes visited by the most recent alarm query.
    pub alarm_visits: usize,
    /// Heap pops during the most recent maximum query.
    pub maximum_visits: usize,
}
impl Detector {
    pub fn new(h: f64) -> Result<Self, DetectorError> {
        threshold(h)?;
        Ok(Self {
            h,
            p: 0.,
            t: 0,
            alarm: Default::default(),
            blocks: Default::default(),
            alarm_visits: 0,
            maximum_visits: 0,
        })
    }
    /// Append one residual and test the inclusive threshold. Errors leave state unchanged.
    pub fn push(&mut self, residual: f64) -> Result<bool, DetectorError> {
        let x = advance(self.p, residual)?;
        self.blocks.add(self.t, self.p);
        self.alarm.insert(self.p, self.t, self.h);
        self.t += 1;
        self.p = x;
        self.alarm_visits = 0;
        let alarmed = self.alarm.query(x, self.t, self.h, &mut self.alarm_visits);
        work::record_alarm_visits(self.alarm_visits);
        Ok(alarmed)
    }
    /// Report the maximum subject to the Thm 6.11(i′) visit budget.
    /// The alarm from `push` is independent of this search. Before the first
    /// residual there are no candidates and the result is `EmptySeries`.
    pub fn maximum(&mut self) -> Result<ExactMaximum, DetectorError> {
        if self.t == 0 {
            return Err(EmptySeries);
        }
        self.maximum_visits = 0;
        let cap = ((64.0 * (self.t as f64).log2().powi(2)) as usize).max(self.t / 8);
        let result = self
            .blocks
            .search(self.t, self.p, cap, &mut self.maximum_visits);
        work::record_detector_search(self.maximum_visits);
        #[cfg(test)]
        LAST_MAXIMUM_VISITS.with(|visits| visits.set(self.maximum_visits));
        Ok(result)
    }
}

#[cfg(test)]
mod copy_bound_tests {
    use super::*;

    /// One staged `push` performs both Li Chao side insertions and one
    /// block-tree path against a fully shared tree. Each side's insert
    /// visits at most `word_nodes²` existing nodes — at most two child forks
    /// per spine level (≤ `2·word_nodes`) plus the `place` paths across at
    /// most one canonical segment per depth (≤ `word_nodes(word_nodes−1)/2`)
    /// — and the block-tree descent visits at most `word_nodes`. The sum is
    /// exactly the declared `2·word_nodes² + word_nodes` allowance.
    #[test]
    fn staged_insert_copies_stay_within_word_node_budget() {
        let word_nodes = usize::BITS as usize + 1;
        let budget = 2 * word_nodes * word_nodes + word_nodes;

        // Build a dense live tree: fine-grained increments place lines deep
        // in the dyadic structure, and wide alternating jumps exercise both
        // Li Chao spines plus repeated block-tree capacity growth.
        let mut live = Detector::new(1e6).unwrap();
        for step in 0..2048_u64 {
            live.push(1e-13 * ((step % 17) + 1) as f64).unwrap();
        }
        for step in 0..2048_u64 {
            live.push(if step % 2 == 0 { 0.5 } else { -0.4 }).unwrap();
        }

        // Each probe is one staged proposal: clone shares every node, then a
        // single insert forks only the nodes it actually rewrites.
        for probe in [1e-16, 1e-9, 0.25, -0.75, 1.0, -1.0, 1e-300] {
            let mut staged = live.clone();
            reset_copy_count();
            staged.push(probe).unwrap();
            let copies = copy_count();
            assert!(
                copies <= budget,
                "staged insert copied {copies} nodes; budget {budget} (probe {probe:e})"
            );
        }
    }
}
