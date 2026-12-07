//! Call bookkeeping: "now" is taken once per operation and every layer agrees.
//!
//! The subsystems are synchronous and single-threaded by design (the sensory
//! system is internally shared behind one lock per modality; the other three
//! are `&mut self`). Because the façade owns all four, it can and must define
//! *when* an operation happens:
//!
//! * a [`Call`] is minted once, at entry, from the façade clock;
//! * each layer has a high-water mark; `call.at(layer)` returns
//!   `max(clock_now, high_water)`, so no layer ever sees its clock regress;
//! * a successful mutation records the instant as the layer's new high-water
//!   mark, making the next call strictly non-decreasing;
//! * a read never advances a high-water mark and never mutates content.
//!
//! This is what makes "one logical operation, one consistent timestamp" true
//! across four engines, and it is why the façade can be replayed
//! deterministically under [`crate::ClockMode::manual`].

use crate::layer::Layer;

/// Entry instant of one façade operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Call {
    at_ns: u64,
}

impl Call {
    /// Mints a call at `at_ns`.
    pub const fn at(at_ns: u64) -> Self {
        Self { at_ns }
    }

    /// The entry instant, nanoseconds.
    pub const fn now_ns(self) -> u64 {
        self.at_ns
    }

    /// The instant to use for `layer`, never earlier than that layer's
    /// high-water mark.
    pub const fn for_layer(self, layer: Layer, high_water: &[u64; 4]) -> u64 {
        let mark = high_water[layer.index()];
        if mark > self.at_ns {
            mark
        } else {
            self.at_ns
        }
    }
}

/// Per-layer mutation high-water marks, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HighWater(pub [u64; 4]);

impl HighWater {
    /// The mark of `layer`.
    pub const fn get(&self, layer: Layer) -> u64 {
        self.0[layer.index()]
    }

    /// Raises the mark of `layer` to `at_ns` if that is later.
    pub fn advance(&mut self, layer: Layer, at_ns: u64) {
        let slot = &mut self.0[layer.index()];
        if at_ns > *slot {
            *slot = at_ns;
        }
    }

    /// The latest instant recorded by any layer.
    pub fn latest(&self) -> u64 {
        self.0.iter().copied().max().unwrap_or(0)
    }
}
