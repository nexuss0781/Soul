use super::*;
use std::collections::BinaryHeap;
#[derive(Default)]
pub(super) struct Tree {
    nodes: Vec<(f64, f64)>,
}
impl Tree {
    pub(super) fn add(&mut self, t: usize, p: f64) {
        let n = (t + 1).next_power_of_two();
        if self.nodes.len() < 2 * n {
            let old = std::mem::replace(
                &mut self.nodes,
                vec![(f64::INFINITY, f64::NEG_INFINITY); 2 * n],
            );
            let mut i = 1;
            while i < n {
                self.nodes[2 * i..3 * i].copy_from_slice(&old[i..2 * i]);
                i *= 2;
            }
            if n > 1 {
                self.nodes[1] = self.nodes[2];
            }
        }
        let mut i = n + t;
        while i > 0 {
            let (a, b) = self.nodes[i];
            self.nodes[i] = (a.min(p), b.max(p));
            i /= 2;
        }
    }
    /// Use the latest *included* index for a tighter bound. Exact pruning;
    /// the number of surviving blocks is data dependent (Thm 6.11).
    pub(super) fn search(&self, t: usize, x: f64, count: &mut usize) -> Peak {
        let n = self.nodes.len() / 2;
        let mut best = peak(x, t, self.nodes[n].0, 0);
        let mut heap = BinaryHeap::from([(f64::INFINITY.to_bits(), 1usize, 0usize, n)]);
        while let Some((bits, i, l, r)) = heap.pop() {
            *count += 1;
            if f64::from_bits(bits) <= best.statistic {
                break;
            }
            if r - l == 1 {
                best = peak(x, t, self.nodes[i].0, l);
                continue;
            }
            let m = (l + r) / 2;
            for (j, a, b) in [(2 * i, l, m), (2 * i + 1, m, r)] {
                if a >= t {
                    continue;
                }
                let (low, high) = self.nodes[j];
                let hi = b.min(t) - 1;
                let bound = peak(x, t, low, hi)
                    .statistic
                    .max(peak(x, t, high, hi).statistic);
                if bound > best.statistic {
                    heap.push((bound.to_bits(), j, a, b));
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::Tree;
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
                    let (lo, hi) = tree.nodes[(n + tau) / width];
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
