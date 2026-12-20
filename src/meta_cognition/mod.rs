//! The meta-cognition engine of `Papers.md` / `Engineering.md`, in the build order
//! of `META_COGNITION_HARNESS.md` §0.
//!
//! The engine is seven stateful components over two shared numeric types, all
//! downstream of one identity — the tempered projection's exact affinity in
//! log-coordinates (`Papers.md` Prop 2.2). This module tree is built one component
//! per pull request in dependency order, and `mod.rs` gains exactly one line per
//! component: this stage adds C1 and the shared types it cannot be built without.
//!
//! # Layer 1 — core state (C1, this stage)
//!
//! * [`types`] — the shared numeric type [`types::LogEvidence`] and the engine's
//!   single error enum [`types::MetaError`].
//! * [`belief`] — [`belief::LogBelief`], the carrier of the normalised state.
//!
//! # Why the aliasing guarantee is demonstrated here
//!
//! `Engineering.md` §1.2 makes the argument that decided the implementation
//! language, and it is a measurement rather than a claim: a tempering function
//! written in C++ as `temper(double* prior, const double* evidence)`, compiled
//! with `-O2 -Wall -Wextra -std=c++17`, emits **no diagnostic** on an aliased call
//! and returns a belief whose `L1/2` divergence from the correct one is
//! `0.840000`. The belief is silently wrong, identity (2.1) is voided, and every
//! downstream theorem then operates on garbage no downstream test can detect,
//! because the object is still a well-formed probability vector.
//!
//! In Rust the same program cannot be written, and the two doctests below are that
//! refusal executed at `cargo test` time. A `compile_fail` doctest **passes when
//! the snippet fails to compile**, which is the form in which "the identity's
//! precondition is a type-system fact" becomes checkable in CI.
//!
//! The first snippet is the aliased call itself: the belief is read through a
//! shared borrow while it is exclusively borrowed for the update. `N` reads all
//! `K` coordinates before writing any, so the two borrows must be disjoint — and
//! the borrow checker says they are not.
//!
//! ```compile_fail,E0502
//! use soul_model::meta_cognition::{LogBelief, LogEvidence};
//!
//! let mut belief: LogBelief<2> = LogBelief::from_logits([0.0, 0.0]).unwrap();
//! let prior: &[f64; 2] = belief.as_slice();
//! let g = LogEvidence::new([0.5, -0.5]).unwrap();
//! belief.temper(&g, 0.5, 64.0).unwrap();
//! // The prior buffer is read *after* the update it was needed for: E0502.
//! assert_eq!(prior[0], 0.0);
//! ```
//!
//! The second is the construction that would have produced the alias: there is no
//! way to make evidence that borrows (or copies out of) a belief's memory and then
//! hand it back to `temper`, because `LogEvidence`'s only constructor takes an
//! array by value and its field is private.
//!
//! ```compile_fail,E0423
//! use soul_model::meta_cognition::{LogBelief, LogEvidence};
//!
//! let belief: LogBelief<2> = LogBelief::from_logits([0.0, 0.0]).unwrap();
//! let aliased = LogEvidence(belief.as_slice());
//! ```
//!
//! `tests/meta_cognition_c1_belief.rs` (gate G1.10) states the same property from
//! the other side: it builds the four non-aliased forms — fresh evidence, evidence
//! built from a copy of the belief, sequential updates, and a belief moved between
//! updates — and those must compile and run.

#![deny(unsafe_code)]

pub mod affect;
pub mod alarm;
pub mod belief;
pub mod calibrator;
pub mod detector;
pub mod effort;
pub mod engine;
pub mod estimator;
pub mod teacher;
pub mod telemetry;
pub mod tempo;
pub mod tensor;
pub mod types;
pub mod work;

pub use belief::LogBelief;
pub use types::{
    EVIDENCE_MAX, LSE_ZERO_TOL, LogEvidence, MetaError, check_normalised, log_sum_exp,
};
