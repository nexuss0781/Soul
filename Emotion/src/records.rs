//! Input records (paper §2.2).
//!
//! An ordered record has a finite timestamp and is one of:
//!
//! * `set_input(u)` — replace the current forcing by the supplied 2-vector;
//! * `observe(y, h, r)` — observe a scalar `y` with known 2-vector `h` and
//!   known variance `r > 0`;
//! * `read` — request the present distribution without incorporating another
//!   datum.
//!
//! Records must be ordered by time. At a common timestamp the producer
//! supplies measurements first and the forcing change last (§2.2, Def. 1).

use crate::linalg::{vec_finite, Vec2};

/// The kind of a stream record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RecordKind {
    /// `set_input(u)`: replace the current forcing by `u`; applies to the
    /// half-open interval after the record's timestamp.
    SetInput(Vec2),
    /// `observe(y, h, r)`: assimilate a scalar observation.
    Observe {
        /// Observed scalar value.
        y: f64,
        /// Known measurement vector.
        h: Vec2,
        /// Known observation variance, strictly positive.
        r: f64,
    },
    /// `read`: emit the present distribution without assimilating a datum.
    Read,
}

/// A single ordered input record with its timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Record {
    /// Timestamp of the record; must be finite and `≥` the engine time.
    pub tau: f64,
    /// The record kind.
    pub kind: RecordKind,
}

impl Record {
    /// Build a `set_input` record.
    pub fn set_input(tau: f64, u: Vec2) -> Self {
        Record {
            tau,
            kind: RecordKind::SetInput(u),
        }
    }

    /// Build an `observe` record.
    pub fn observe(tau: f64, y: f64, h: Vec2, r: f64) -> Self {
        Record {
            tau,
            kind: RecordKind::Observe { y, h, r },
        }
    }

    /// Build a `read` record.
    pub fn read(tau: f64) -> Self {
        Record {
            tau,
            kind: RecordKind::Read,
        }
    }

    /// Payload validation that does not depend on engine state (§2.2):
    /// every component finite, `r > 0`. Timestamp ordering against the
    /// engine time is checked by the engine (§6.1).
    pub fn validate_payload(&self) -> Result<(), crate::error::Error> {
        if !self.tau.is_finite() {
            return Err(crate::error::Error::InvalidRecord(
                "record timestamp is not finite".into(),
            ));
        }
        match &self.kind {
            RecordKind::SetInput(u) => {
                if !vec_finite(u) {
                    return Err(crate::error::Error::InvalidRecord(
                        "forcing input contains non-finite entries".into(),
                    ));
                }
            }
            RecordKind::Observe { y, h, r } => {
                if !y.is_finite() {
                    return Err(crate::error::Error::InvalidRecord(
                        "observation value y is not finite".into(),
                    ));
                }
                if !vec_finite(h) {
                    return Err(crate::error::Error::InvalidRecord(
                        "observation vector h contains non-finite entries".into(),
                    ));
                }
                if !r.is_finite() || *r <= 0.0 {
                    return Err(crate::error::Error::InvalidVariance { r: *r });
                }
            }
            RecordKind::Read => {}
        }
        Ok(())
    }
}

/// The distribution emitted by a `read` record (paper §4.4): the present
/// conditional mean and covariance at the processed timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    /// Timestamp at which the distribution is emitted.
    pub tau: f64,
    /// Conditional mean `m`.
    pub m: Vec2,
    /// Conditional covariance `P`.
    pub p: crate::linalg::Mat2,
}
