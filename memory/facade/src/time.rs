//! One clock for the whole architecture.
//!
//! The four engines all measure time as monotonic nanoseconds, but each owns its
//! own notion of "now": the sensory system samples a [`sensory_memory::Clock`],
//! the other three take `now` as an explicit argument. The façade supplies a
//! single clock and one rule that keeps every layer consistent:
//!
//! > **Clock rule.** A façade mutation for layer *L* is applied at
//! > `max(clk.now(), L.last_mutation)`. The façade therefore never regresses a
//! > layer's clock — re-opening a persisted store with a wall clock that is
//! > behind the store's high-water mark keeps working instead of failing with
//! > `clock_regression` — while an explicit timestamp passed by the host is
//! > honoured whenever it is ahead.
//!
//! Determinism comes from [`ClockMode::manual`], which is also what the test
//! suite uses, so every timing statement in the documentation is reproducible.

use std::sync::Arc;

use sensory_memory::{Clock, ManualClock, SystemClock, Timestamp};

/// How the façade obtains time.
#[derive(Clone)]
pub enum ClockMode {
    /// UNIX epoch nanoseconds, monotone within the process. One shared
    /// `SystemClock` backs every call, so time never steps backwards even if the
    /// wall clock is adjusted.
    System(Arc<SystemClock>),
    /// A clock the host advances explicitly. Ideal for simulations, replay and
    /// deterministic tests: nothing in the architecture ever reads the wall
    /// clock when this mode is selected.
    Manual(Arc<ManualClock>),
}

impl Default for ClockMode {
    fn default() -> Self {
        Self::System(Arc::new(SystemClock::new()))
    }
}

impl std::fmt::Debug for ClockMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::System(_) => f.write_str("ClockMode::System"),
            Self::Manual(clock) => write!(f, "ClockMode::Manual(at {} ns)", clock.now().as_nanos()),
        }
    }
}

impl ClockMode {
    /// A monotone system clock.
    pub fn system() -> Self {
        Self::default()
    }

    /// A manual clock positioned at zero.
    pub fn manual() -> Self {
        Self::Manual(Arc::new(ManualClock::new(Timestamp::ZERO)))
    }

    /// A manual clock positioned at `start_ns`.
    pub fn manual_at(start_ns: u64) -> Self {
        Self::Manual(Arc::new(ManualClock::new(Timestamp::from_nanos(start_ns))))
    }

    /// The clock as a `dyn Clock` for the sensory engine.
    pub(crate) fn as_clock(&self) -> Arc<dyn Clock> {
        match self {
            Self::System(clock) => clock.clone(),
            Self::Manual(clock) => clock.clone(),
        }
    }

    /// Current time in nanoseconds.
    pub fn now_ns(&self) -> u64 {
        match self {
            // The *stored* clock is sampled: it is monotone even if the wall
            // clock is adjusted, which a freshly constructed one would not be.
            Self::System(clock) => clock.now().as_nanos(),
            Self::Manual(clock) => clock.now().as_nanos(),
        }
    }

    /// Current time as a sensory [`Timestamp`].
    pub fn now(&self) -> Timestamp {
        Timestamp::from_nanos(self.now_ns())
    }

    /// Advances a manual clock. Returns `false` (and does nothing) for a system
    /// clock, which time itself.
    pub fn advance_ns(&self, delta_ns: u64) -> bool {
        match self {
            Self::System(_) => false,
            Self::Manual(clock) => {
                clock.advance(std::time::Duration::from_nanos(delta_ns));
                true
            }
        }
    }

    /// Moves a manual clock forward to `at_ns` if that is later than its
    /// current position. Returns the resulting instant.
    pub fn advance_to(&self, at_ns: u64) -> u64 {
        if let ClockMode::Manual(clock) = self {
            let current = clock.now().as_nanos();
            if at_ns > current {
                clock.set(Timestamp::from_nanos(at_ns));
            }
        }
        self.now_ns()
    }
}
