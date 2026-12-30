//! Shared contracts for the deterministic Vision v0 foundation.
//!
//! This crate currently provides the core types, configuration validation, error
//! contracts, and deterministic random-number generators. Algorithm modules are
//! declared here so later work packages can replace only their own module stubs.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(clippy::all)]
// The public names follow PAPER.md's mathematical notation verbatim where Rust
// identifiers permit it. The status variants are part of the wire contract.
#![allow(non_snake_case, non_camel_case_types)]

pub mod adapter;
pub mod config;
pub mod dcn;
pub mod encoder;
pub mod error;
pub mod fixtures;
pub mod gate;
pub mod ingest;
pub mod markov;
pub mod persistence;
pub mod pipeline;
pub mod ring;
pub mod rng;
pub mod sink;
pub mod stats;
pub mod types;
pub mod vq;

pub use config::VisionConfig;
pub use error::VisionError;
pub use types::{
    AbstainReason, CAP_V0, CAP_V1, CAP_V2, CodeState, RHO_BAND, STARVE_ELIGIBLE, STARVE_VALID,
    VisionFrame, VisionPhase, VisionReadyEvent, VisionResetEvent, VisionStatus, VisionTokenEvent,
};
