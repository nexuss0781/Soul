use super::*;
use std::collections::BinaryHeap;
use std::sync::Arc;

#[cfg(test)]
thread_local! {
    static ROOT_TRAVERSAL_EDGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone)]
struct Node {
    bounds: (f64, f64),
    children: [Option<Arc<Node>>; 2],
}
// Store the node together with its existing heap key. Comparing exactly the
// original tuple preserves search order, including ties and capped results.
struct SearchEntry<'a> {
    bits: u64,
    index: usize,
    lo: usize,
    hi: usize,
    node: &'a Node,
}
impl SearchEntry<'_> {
    fn key(&self) -> (u64, usize, usize, usize) {
        (self.bits, self.index, self.lo, self.hi)
    }
}
impl PartialEq for SearchEntry<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for SearchEntry<'_> {}
impl PartialOrd for SearchEntry<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SearchEntry<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}

impl Default for Node {
    fn default() -> Self {
        Self {
            bounds: (f64::INFINITY, f64::NEG_INFINITY),
            children: [None, None],
        }
    }
}

/// Path-copying segment tree: preview forks share all unchanged historical nodes.
#[derive(Clone, Default)]
pub(super) struct Tree {
    root: Option<Arc<Node>>,
    capacity: usize,
}
impl Tree {
    pub(super) fn add(&mut self, t: usize, p: f64) {
        let n = (t + 1).next_power_of_two();
        if n > self.capacity {
            if let Some(old) = self.root.take() {
                let bounds = old.bounds;
                self.root = Some(Arc::new(Node {
                    bounds,
                    children: [Some(old), None],
                }));
            } else {
                self.root = Some(Arc::new(Node::default()));
            }
            self.capacity = n;
        }
        let mut node = super::fork_mut(self.root.as_mut().expect("root initialized"));
        let mut lo = 0;
        let mut hi = n;
        loop {
            node.bounds = (node.bounds.0.min(p), node.bounds.1.max(p));
            if hi - lo == 1 {
                break;
            }
            let mid = (lo + hi) / 2;
            let side = usize::from(t >= mid);
            if side == 0 {
                hi = mid;
            } else {
                lo = mid;
            }
            node = super::fork_mut(node.children[side].get_or_insert_with(Default::default));
        }
    }

    fn bounds(&self, index: usize) -> (f64, f64) {
        let Some(mut node) = self.root.as_deref() else {
            return (f64::INFINITY, f64::NEG_INFINITY);
        };
        let highest = usize::BITS - 1 - index.leading_zeros();
        for bit in (0..highest).rev() {
            #[cfg(test)]
            ROOT_TRAVERSAL_EDGES.with(|edges| edges.set(edges.get() + 1));
            let side = (index >> bit) & 1;
            let Some(child) = node.children[side].as_deref() else {
                return (f64::INFINITY, f64::NEG_INFINITY);
            };
            node = child;
        }
        node.bounds
    }
    /// Use the latest *included* index for a tighter bound. Exact pruning;
    /// the number of surviving blocks is data dependent (Thm 6.11).
    pub(super) fn search(&self, t: usize, x: f64, cap: usize, count: &mut usize) -> ExactMaximum {
        let n = self.capacity;
        let mut best = peak(x, t, self.bounds(n).0, 0);
        // The singleton has a zero budget and is already solved by tau=0.
        if t == 1 {
            return ExactMaximum::Exact(best);
        }
        let root = self.root.as_deref().expect("populated tree has a root");
        let mut heap = BinaryHeap::from([SearchEntry {
            bits: f64::INFINITY.to_bits(),
            index: 1,
            lo: 0,
            hi: n,
            node: root,
        }]);
        while !heap.is_empty() {
            // Only tau=0 and evaluated leaves can enter best. A queued box
            // bound is an upper bound, so it must never be reported here.
            if *count == cap {
                return ExactMaximum::Capped {
                    bound: best.statistic,
                    ops: *count,
                };
            }
            let Some(SearchEntry {
                bits,
                index,
                lo,
                hi,
                node,
            }) = heap.pop()
            else {
                break;
            };
            *count += 1;
            if f64::from_bits(bits) <= best.statistic {
                break;
            }
            if hi - lo == 1 {
                best = peak(x, t, node.bounds.0, lo);
                continue;
            }
            let mid = (lo + hi) / 2;
            for (side, j, a, b) in [(0, 2 * index, lo, mid), (1, 2 * index + 1, mid, hi)] {
                if a >= t {
                    continue;
                }
                // Appends populate every index below t, so each nonempty
                // child exists. Reuse its bounds instead of traversing from
                // the root for every queued search node.
                let child = node.children[side]
                    .as_deref()
                    .expect("included child exists");
                let (low, high) = child.bounds;
                let last = b.min(t) - 1;
                let bound = peak(x, t, low, last)
                    .statistic
                    .max(peak(x, t, high, last).statistic);
                if bound > best.statistic {
                    heap.push(SearchEntry {
                        bits: bound.to_bits(),
                        index: j,
                        lo: a,
                        hi: b,
                        node: child,
                    });
                }
            }
        }
        ExactMaximum::Exact(best)
    }
}

#[cfg(test)]
mod tests {
    use super::{BinaryHeap, ExactMaximum, Tree, peak};

    // Previous root-traversing implementation, retained only as a regression
    // oracle for exact result, tie ordering, and budget-exhaustion semantics.
    fn reference_search(
        tree: &Tree,
        t: usize,
        x: f64,
        cap: usize,
        count: &mut usize,
    ) -> ExactMaximum {
        let n = tree.capacity;
        let mut best = peak(x, t, tree.bounds(n).0, 0);
        if t == 1 {
            return ExactMaximum::Exact(best);
        }
        let mut heap = BinaryHeap::from([(f64::INFINITY.to_bits(), 1usize, 0usize, n)]);
        while !heap.is_empty() {
            if *count == cap {
                return ExactMaximum::Capped {
                    bound: best.statistic,
                    ops: *count,
                };
            }
            let Some((bits, i, l, r)) = heap.pop() else {
                break;
            };
            *count += 1;
            if f64::from_bits(bits) <= best.statistic {
                break;
            }
            if r - l == 1 {
                best = peak(x, t, tree.bounds(i).0, l);
                continue;
            }
            let m = (l + r) / 2;
            for (j, a, b) in [(2 * i, l, m), (2 * i + 1, m, r)] {
                if a >= t {
                    continue;
                }
                let (low, high) = tree.bounds(j);
                let hi = b.min(t) - 1;
                let bound = peak(x, t, low, hi)
                    .statistic
                    .max(peak(x, t, high, hi).statistic);
                if bound > best.statistic {
                    heap.push((bound.to_bits(), j, a, b));
                }
            }
        }
        ExactMaximum::Exact(best)
    }

    #[test]
    fn direct_node_search_preserves_reference_result_and_budget_order() {
        let mut tree = Tree::default();
        let mut seed = 0x2c9a_9e37_79b9_7f4a_u64;
        let mut prefix = 0.0;
        for t in 1..=512_usize {
            tree.add(t - 1, prefix);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            prefix += ((seed & 0xff) as f64 - 128.0) / 31.0;
            for x in [prefix, 0.0, 1000.0, -1000.0] {
                for cap in [0, 1, 2, 7, 64, usize::MAX] {
                    let (mut actual_ops, mut reference_ops) = (0, 0);
                    let actual = tree.search(t, x, cap, &mut actual_ops);
                    let reference = reference_search(&tree, t, x, cap, &mut reference_ops);
                    assert_eq!(actual_ops, reference_ops, "t={t}, x={x}, cap={cap}");
                    assert_eq!(
                        format!("{actual:?}"),
                        format!("{reference:?}"),
                        "t={t}, x={x}, cap={cap}"
                    );
                }
            }
        }
    }
    #[test]
    fn direct_node_search_avoids_repeated_root_traversal() {
        let t = 512_usize;
        let x = (t as f64).sqrt();
        let mut tree = Tree::default();
        for i in 0..t {
            tree.add(i, x - ((t - i) as f64).sqrt());
        }
        super::ROOT_TRAVERSAL_EDGES.with(|edges| edges.set(0));
        let mut actual_ops = 0;
        let actual = tree.search(t, x, usize::MAX, &mut actual_ops);
        let actual_edges = super::ROOT_TRAVERSAL_EDGES.with(std::cell::Cell::get);
        super::ROOT_TRAVERSAL_EDGES.with(|edges| edges.set(0));
        let mut reference_ops = 0;
        let reference = reference_search(&tree, t, x, usize::MAX, &mut reference_ops);
        let reference_edges = super::ROOT_TRAVERSAL_EDGES.with(std::cell::Cell::get);
        assert_eq!(format!("{actual:?}"), format!("{reference:?}"));
        assert_eq!(actual_ops, reference_ops);
        assert!(
            reference_edges > 100 * actual_edges,
            "{reference_edges} vs {actual_edges}"
        );
        println!(
            "heap pops={actual_ops}; root traversal edges: {reference_edges} -> {actual_edges}"
        );
    }

    #[test]
    fn g58_every_block_dominates_every_candidate() {
        let mut tree = Tree::default();
        let mut p = vec![0.0];
        let mut checks = 0;
        for t in 1..=512usize {
            tree.add(t - 1, p[t - 1]);
            let x = p[t - 1] + (t as f64).sin();
            p.push(x);
            let n = t.next_power_of_two();
            for (tau, &prefix) in p.iter().take(t).enumerate() {
                let score = (x - prefix).powi(2) / (2 * (t - tau)) as f64;
                let mut width = 1;
                while width <= n {
                    let (lo, hi) = tree.bounds((n + tau) / width);
                    let last = ((tau / width + 1) * width).min(t) - 1;
                    let bound =
                        (x - lo).abs().max((x - hi).abs()).powi(2) / (2 * (t - last)) as f64;
                    assert!(score <= bound);
                    checks += 1;
                    width *= 2;
                }
            }
        }
        println!("G5.8: {checks} candidate/block checks, zero violations");
    }
}

#[test]
fn g511_uncapped_adversarial_visits() {
    for t in [1024usize, 2048, 4096, 8192, 16384] {
        let mut tree = Tree::default();
        let x = (t as f64).sqrt();
        for i in 0..t {
            tree.add(i, x - ((t - i) as f64).sqrt());
        }
        let mut ops = 0;
        let ExactMaximum::Exact(best) = tree.search(t, x, usize::MAX, &mut ops) else {
            panic!("uncapped search stopped")
        };
        assert!((best.statistic - 0.5).abs() < 1e-14);
        println!("G5.11 T={t} visits={ops} statistic={}", best.statistic);
        assert_eq!(ops, t + 1);
    }
}
