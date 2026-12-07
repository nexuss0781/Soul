//! Time base of the sensory system.
//!
//! All timestamps are nanoseconds on a single *sensory timeline*. The default
//! [`SystemClock`] maps that timeline to UNIX-epoch wall time so persisted
//! onsets remain meaningful across process restarts (decay continues while
//! the agent is offline). The clock is guarded to be monotone non-decreasing,
//! so a backwards wall-clock step can never reorder or "rejuvenate" traces.
//!
//! [`ManualClock`] provides fully deterministic time for simulation, replay
//! and testing.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A point on the sensory timeline, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Timestamp(u64);

impl Timestamp {
    /// The origin of the timeline.
    pub const ZERO: Timestamp = Timestamp(0);
    /// The largest representable timestamp.
    pub const MAX: Timestamp = Timestamp(u64::MAX);

    /// Builds a timestamp from nanoseconds.
    #[inline]
    pub const fn from_nanos(ns: u64) -> Self {
        Timestamp(ns)
    }

    /// Builds a timestamp from (fractional) seconds, saturating at the bounds.
    pub fn from_secs_f64(secs: f64) -> Self {
        Timestamp(secs_to_nanos_floor(secs))
    }

    /// Nanoseconds since the timeline origin.
    #[inline]
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    /// Seconds since the timeline origin.
    #[inline]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 * 1e-9
    }

    /// `self + d`, saturating at [`Timestamp::MAX`].
    #[inline]
    pub fn saturating_add(self, d: Duration) -> Self {
        let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        Timestamp(self.0.saturating_add(ns))
    }

    /// `self + ns`, saturating.
    #[inline]
    pub const fn saturating_add_nanos(self, ns: u64) -> Self {
        Timestamp(self.0.saturating_add(ns))
    }

    /// `self - ns`, saturating at zero.
    #[inline]
    pub const fn saturating_sub_nanos(self, ns: u64) -> Self {
        Timestamp(self.0.saturating_sub(ns))
    }

    /// Nanoseconds elapsed from `earlier` to `self` (zero if `earlier` is later).
    #[inline]
    pub const fn nanos_since(self, earlier: Timestamp) -> u64 {
        self.0.saturating_sub(earlier.0)
    }

    /// Duration elapsed from `earlier` to `self` (zero if `earlier` is later).
    #[inline]
    pub fn duration_since(self, earlier: Timestamp) -> Duration {
        Duration::from_nanos(self.nanos_since(earlier))
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:09}s", self.0 / 1_000_000_000, self.0 % 1_000_000_000)
    }
}

/// Converts seconds to nanoseconds, flooring and saturating (NaN/negative → 0).
#[inline]
pub(crate) fn secs_to_nanos_floor(secs: f64) -> u64 {
    let ns = (secs * 1e9).floor();
    if ns.is_nan() || ns <= 0.0 {
        0
    } else if ns >= u64::MAX as f64 {
        u64::MAX
    } else {
        ns as u64
    }
}

/// A source of sensory time.
pub trait Clock: Send + Sync + fmt::Debug {
    /// Current time on the sensory timeline. Must be monotone non-decreasing.
    fn now(&self) -> Timestamp;
}

/// Wall-clock time (UNIX epoch, nanoseconds), guarded to be monotone.
#[derive(Debug, Default)]
pub struct SystemClock {
    last: AtomicU64,
}

impl SystemClock {
    /// Creates a new system clock.
    pub const fn new() -> Self {
        SystemClock {
            last: AtomicU64::new(0),
        }
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Timestamp {
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        // Monotone guard: never return less than any previously returned value.
        let prev = self.last.fetch_max(wall, Ordering::AcqRel);
        Timestamp(prev.max(wall))
    }
}

/// A deterministic, manually driven clock.
#[derive(Debug, Default)]
pub struct ManualClock {
    now: AtomicU64,
}

impl ManualClock {
    /// Creates a manual clock positioned at `start`.
    pub const fn new(start: Timestamp) -> Self {
        ManualClock {
            now: AtomicU64::new(start.0),
        }
    }

    /// Moves the clock forward by `d`.
    pub fn advance(&self, d: Duration) {
        let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        // Explicit CAS loop: saturating add, portable across toolchains
        // (`fetch_update` is deprecated in newer releases, `try_update` is
        // unavailable at the MSRV).
        let mut cur = self.now.load(Ordering::Acquire);
        loop {
            match self
                .now
                .compare_exchange_weak(cur, cur.saturating_add(ns), Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Moves the clock forward by `secs` seconds.
    pub fn advance_secs(&self, secs: f64) {
        self.advance(Duration::from_nanos(secs_to_nanos_floor(secs)));
    }

    /// Sets the clock to `t`. Ignored if `t` is earlier than the current time
    /// (the clock is monotone).
    pub fn set(&self, t: Timestamp) {
        self.now.fetch_max(t.0, Ordering::AcqRel);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp(self.now.load(Ordering::Acquire))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_saturates() {
        let t = Timestamp::from_nanos(10);
        assert_eq!(t.nanos_since(Timestamp::from_nanos(20)), 0);
        assert_eq!(Timestamp::MAX.saturating_add_nanos(5), Timestamp::MAX);
        assert_eq!(t.saturating_sub_nanos(50), Timestamp::ZERO);
        assert_eq!(Timestamp::from_secs_f64(1.5).as_nanos(), 1_500_000_000);
        assert_eq!(Timestamp::from_secs_f64(-3.0), Timestamp::ZERO);
        assert_eq!(Timestamp::from_secs_f64(f64::NAN), Timestamp::ZERO);
        assert_eq!(Timestamp::from_secs_f64(1e30), Timestamp::MAX);
        assert_eq!(format!("{}", Timestamp::from_nanos(1_000_000_005)), "1.000000005s");
    }

    #[test]
    fn system_clock_is_monotone_and_epoch_based() {
        let c = SystemClock::new();
        let mut prev = c.now();
        assert!(prev.as_nanos() > 1_600_000_000 * 1_000_000_000);
        for _ in 0..10_000 {
            let n = c.now();
            assert!(n >= prev);
            prev = n;
        }
    }

    #[test]
    fn manual_clock_is_deterministic_and_monotone() {
        let c = ManualClock::new(Timestamp::from_nanos(100));
        c.advance(Duration::from_nanos(50));
        assert_eq!(c.now().as_nanos(), 150);
        c.set(Timestamp::from_nanos(10));
        assert_eq!(c.now().as_nanos(), 150);
        c.advance_secs(1.0);
        assert_eq!(c.now().as_nanos(), 1_000_000_150);
    }
}
