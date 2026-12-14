use super::*;
use std::collections::VecDeque;
/// Explicit memory-limited mode. Cor 6.9 recommends twice the refusal floor.
pub struct Windowed {
    w: usize,
    h: f64,
    t: usize,
    p: f64,
    q: VecDeque<f64>,
}
impl Windowed {
    pub fn new(h: f64, w: usize, delta: f64) -> Result<Self, DetectorError> {
        threshold(h)?;
        if w == 0 || !delta.is_finite() || delta <= 0. || (w as f64) < 16. / delta.powi(2) {
            return Err(WindowTooSmall);
        }
        Ok(Self {
            w,
            h,
            t: 0,
            p: 0.,
            q: Default::default(),
        })
    }
    pub fn push(&mut self, residual: f64) -> Result<(bool, Peak), DetectorError> {
        let x = advance(self.p, residual)?;
        if self.q.len() == self.w {
            self.q.pop_front();
        }
        self.q.push_back(self.p);
        self.p = x;
        self.t += 1;
        let best = self
            .q
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &p)| peak(x, self.t, p, self.t - i - 1))
            .max_by(|a, b| a.statistic.total_cmp(&b.statistic))
            .ok_or(EmptySeries)?;
        Ok((best.statistic >= self.h, best))
    }
}
