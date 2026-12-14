//! C5: two-sided GLR on residuals, not prediction errors (Prop 6.6).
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
/// Unbounded fixed-threshold stream. Query the maximum only when needed.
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
        Ok(self.alarm.query(x, self.t, self.h, &mut self.alarm_visits))
    }
    /// Return an attaining prefix index and statistic, or EmptySeries before the first push.
    pub fn maximum(&mut self) -> Result<Peak, DetectorError> {
        if self.t == 0 {
            return Err(EmptySeries);
        }
        self.maximum_visits = 0;
        Ok(self.blocks.search(self.t, self.p, &mut self.maximum_visits))
    }
}
