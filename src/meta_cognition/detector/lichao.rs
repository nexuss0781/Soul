//! Thm 6.10. Ordered IEEE keys avoid advance knowledge of future prefixes.
//! Canonical segment nodes and Li Chao descendants share the same dyadic
//! intervals: a displaced line is valid on the entire child interval.
use std::sync::Arc;
fn key(x: f64) -> u64 {
    let b = if x == 0. { 0 } else { x.to_bits() };
    if x < 0. { !b } else { b ^ (1 << 63) }
}
fn value(k: u64) -> f64 {
    f64::from_bits(if k >> 63 == 0 { !k } else { k ^ (1 << 63) })
}
#[derive(Clone, Copy)]
struct Line {
    p: f64,
    t: usize,
    h: f64,
}
#[derive(Clone, Default)]
pub(super) struct Index {
    a: Min,
    b: Max,
}
impl Index {
    pub(super) fn insert(&mut self, p: f64, t: usize, h: f64) {
        let line = Line { p, t, h };
        self.a.add(key(p), key(f64::MAX), line);
        if p > f64::MIN {
            self.b.add(key(f64::MIN), key(p) - 1, line);
        }
    }
    pub(super) fn query(&self, x: f64, t: usize, h: f64, c: &mut usize) -> bool {
        // Translate both sides by the common quadratic and divide by
        // 2(t-tau)>0 after selecting the winning line. This avoids losing
        // threshold equality when a large prefix is followed by a tiny step.
        let a = self.a.get(x, c);
        let b = self.b.get(x, c);
        let (qa, qb) = (-h, h);
        a.is_some_and(|l| qa >= -super::peak(x, t, l.p, l.t).statistic)
            || b.is_some_and(|l| super::peak(x, t, l.p, l.t).statistic >= qb)
    }
}
impl Line {
    // Subtract the competing line before evaluation; compare half the
    // difference to zero, without forming either squared intercept.
    fn min_difference(self, other: Self, x: f64) -> f64 {
        let slope = self.p - other.p;
        let dt = other.t as f64 - self.t as f64;
        if slope == 0. {
            return dt;
        }
        slope.mul_add((x - self.p) * 0.5 + (x - other.p) * 0.5, self.h * dt)
    }
}
#[derive(Clone, Default)]
struct Min {
    line: Option<Line>,
    children: [Option<Arc<Min>>; 2],
}
impl Min {
    fn add(&mut self, start: u64, end: u64, line: Line) {
        let mut stack = vec![(self, key(f64::MIN), key(f64::MAX))];
        while let Some((node, l, r)) = stack.pop() {
            if start <= l && r <= end {
                Self::place(node, l, r, line);
                continue;
            }
            let m = l + (r - l) / 2;
            let [left, right] = &mut node.children;
            if start <= m {
                stack.push((
                    super::fork_mut(left.get_or_insert_with(Default::default)),
                    l,
                    m,
                ));
            }
            if end > m {
                stack.push((
                    super::fork_mut(right.get_or_insert_with(Default::default)),
                    m + 1,
                    r,
                ));
            }
        }
    }
    fn place(mut self_node: &mut Self, mut l: u64, mut r: u64, mut f: Line) {
        loop {
            let Some(g) = self_node.line.as_mut() else {
                self_node.line = Some(f);
                return;
            };
            let m = l + (r - l) / 2;
            if f.min_difference(*g, value(m)) < 0. {
                std::mem::swap(g, &mut f)
            }
            if l == r {
                return;
            }
            let side = if f.min_difference(*g, value(l)) < 0. {
                r = m;
                0
            } else if f.min_difference(*g, value(r)) < 0. {
                l = m + 1;
                1
            } else {
                return;
            };
            self_node =
                super::fork_mut(self_node.children[side].get_or_insert_with(Default::default));
        }
    }
    #[allow(clippy::collapsible_if)]
    fn get(&self, x: f64, c: &mut usize) -> Option<Line> {
        let (mut l, mut r) = (key(f64::MIN), key(f64::MAX));
        let mut next = Some(self);
        let mut best: Option<Line> = None;
        while let Some(node) = next {
            *c += 1;
            if let Some(f) = node.line {
                if best.is_none_or(|g| f.min_difference(g, x) < 0.) {
                    best = Some(f)
                }
            }
            let m = l + (r - l) / 2;
            let side = if key(x) <= m {
                r = m;
                0
            } else {
                l = m + 1;
                1
            };
            next = node.children[side].as_deref();
        }
        best
    }
}
impl Line {
    // Subtract the competing line before evaluation; compare half the
    // difference to zero, without forming either squared intercept.
    fn max_difference(self, other: Self, x: f64) -> f64 {
        let slope = other.p - self.p;
        let dt = self.t as f64 - other.t as f64;
        if slope == 0. {
            return dt;
        }
        slope.mul_add((x - self.p) * 0.5 + (x - other.p) * 0.5, self.h * dt)
    }
}
#[derive(Clone, Default)]
struct Max {
    line: Option<Line>,
    children: [Option<Arc<Max>>; 2],
}
impl Max {
    fn add(&mut self, start: u64, end: u64, line: Line) {
        let mut stack = vec![(self, key(f64::MIN), key(f64::MAX))];
        while let Some((node, l, r)) = stack.pop() {
            if start <= l && r <= end {
                Self::place(node, l, r, line);
                continue;
            }
            let m = l + (r - l) / 2;
            let [left, right] = &mut node.children;
            if start <= m {
                stack.push((
                    super::fork_mut(left.get_or_insert_with(Default::default)),
                    l,
                    m,
                ));
            }
            if end > m {
                stack.push((
                    super::fork_mut(right.get_or_insert_with(Default::default)),
                    m + 1,
                    r,
                ));
            }
        }
    }
    fn place(mut self_node: &mut Self, mut l: u64, mut r: u64, mut f: Line) {
        loop {
            let Some(g) = self_node.line.as_mut() else {
                self_node.line = Some(f);
                return;
            };
            let m = l + (r - l) / 2;
            if f.max_difference(*g, value(m)) > 0. {
                std::mem::swap(g, &mut f)
            }
            if l == r {
                return;
            }
            let side = if f.max_difference(*g, value(l)) > 0. {
                r = m;
                0
            } else if f.max_difference(*g, value(r)) > 0. {
                l = m + 1;
                1
            } else {
                return;
            };
            self_node =
                super::fork_mut(self_node.children[side].get_or_insert_with(Default::default));
        }
    }
    #[allow(clippy::collapsible_if)]
    fn get(&self, x: f64, c: &mut usize) -> Option<Line> {
        let (mut l, mut r) = (key(f64::MIN), key(f64::MAX));
        let mut next = Some(self);
        let mut best: Option<Line> = None;
        while let Some(node) = next {
            *c += 1;
            if let Some(f) = node.line {
                if best.is_none_or(|g| f.max_difference(g, x) > 0.) {
                    best = Some(f)
                }
            }
            let m = l + (r - l) / 2;
            let side = if key(x) <= m {
                r = m;
                0
            } else {
                l = m + 1;
                1
            };
            next = node.children[side].as_deref();
        }
        best
    }
}
