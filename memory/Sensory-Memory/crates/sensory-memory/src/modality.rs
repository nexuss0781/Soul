//! Sensory modalities and their parameters `(C_m, τ_m, ε_m)`.
//!
//! Implements Definition 2.1 (sensory store tuple), Axiom 3.3 (finite capacity),
//! Axiom 3.4 (threshold retrievability) and Theorem 4.4 (capacity bounds) of
//! *Vol. I — Canonical Sensory Memory*.

use std::fmt;

use crate::error::{Result, SensoryError};

/// A sensory modality of the canonical system (Definition 2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Modality {
    /// Visual sensory store (Sperling, 1960).
    Iconic = 0,
    /// Auditory sensory store (Darwin, Turvey & Crowder, 1972).
    Echoic = 1,
    /// Somatosensory sensory store (Gallace & Spence, 2009).
    Haptic = 2,
}

impl Modality {
    /// Number of modalities in the canonical system.
    pub const COUNT: usize = 3;

    /// All modalities, in canonical (index) order.
    pub const ALL: [Modality; Modality::COUNT] = [Modality::Iconic, Modality::Echoic, Modality::Haptic];

    /// Dense index in `0..COUNT`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable numeric identifier (also the on-disk modality id).
    #[inline]
    pub const fn id(self) -> u8 {
        self as u8
    }

    /// Inverse of [`Modality::id`].
    pub const fn from_id(id: u8) -> Option<Modality> {
        match id {
            0 => Some(Modality::Iconic),
            1 => Some(Modality::Echoic),
            2 => Some(Modality::Haptic),
            _ => None,
        }
    }

    /// Lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Modality::Iconic => "iconic",
            Modality::Echoic => "echoic",
            Modality::Haptic => "haptic",
        }
    }

    /// Parses a modality name (case-insensitive; accepts `visual`, `auditory`, `tactile` aliases).
    pub fn parse(s: &str) -> Option<Modality> {
        match s.to_ascii_lowercase().as_str() {
            "iconic" | "visual" | "vision" => Some(Modality::Iconic),
            "echoic" | "auditory" | "audio" => Some(Modality::Echoic),
            "haptic" | "tactile" | "touch" => Some(Modality::Haptic),
            _ => None,
        }
    }

    /// Specification capacity bound `C_m` (Axiom 3.3 / Theorem 4.4):
    /// `C_iconic ≤ 12`, `C_echoic ≤ 5`, `C_haptic ≤ 6`.
    pub const fn capacity_bound(self) -> usize {
        match self {
            Modality::Iconic => 12,
            Modality::Echoic => 5,
            Modality::Haptic => 6,
        }
    }

    /// Canonical decay time constant `τ_m` in seconds (Theorem 4.1).
    pub const fn canonical_tau(self) -> f64 {
        match self {
            Modality::Iconic => 0.25,
            Modality::Echoic => 1.50,
            Modality::Haptic => 0.80,
        }
    }

    /// Default slot payload size in bytes. Not part of the mathematical
    /// specification; an engineering default sized for typical encoded
    /// percepts (image patch / feature map, audio frame, tactile array).
    pub const fn default_max_payload(self) -> usize {
        match self {
            Modality::Iconic => 64 * 1024,
            Modality::Echoic => 16 * 1024,
            Modality::Haptic => 4 * 1024,
        }
    }
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

/// Canonical retrievability threshold `ε = 0.01` (Axiom 3.4).
pub const CANONICAL_EPSILON: f64 = 0.01;

/// Total canonical capacity `C_total = 23` (Theorem 4.4).
pub const CANONICAL_TOTAL_CAPACITY: usize = 12 + 5 + 6;

/// Hard engineering ceiling on the capacity of a store when the
/// specification bounds are explicitly relaxed.
pub const MAX_EXTENDED_CAPACITY: usize = 65_536;

/// Hard engineering ceiling on the payload of a single slot (16 MiB).
pub const MAX_SLOT_PAYLOAD: usize = 16 * 1024 * 1024;

/// Hard engineering ceiling on the bytes of one modality region
/// (`capacity × slot stride`), 4 GiB.
pub const MAX_REGION_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Accepted range for `τ` in seconds.
pub const TAU_RANGE: (f64, f64) = (1e-6, 1e6);

/// How capacity values are validated against the specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CapacityPolicy {
    /// Enforce the specification bound `C_m ≤ bound(m)` (Axiom 3.3). Default.
    #[default]
    Specification,
    /// Permit capacities up to [`MAX_EXTENDED_CAPACITY`]. Complexity bounds
    /// (O(1) per operation, constant footprint) still hold because capacity
    /// remains a fixed constant of the store; only the psychological fidelity
    /// of Axiom 3.3 is relaxed.
    Extended,
}

/// Parameters of a single modality store: the tuple `(C, τ, ε)` of
/// Definition 2.1 plus the slot payload size required to realise
/// Theorem 4.7 (bounded footprint) in bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModalityParams {
    /// Ring capacity `C` (items).
    pub capacity: usize,
    /// Decay time constant `τ` in seconds.
    pub tau: f64,
    /// Retrievability threshold `ε ∈ (0, 1)`.
    pub epsilon: f64,
    /// Maximum payload bytes per item (fixed slot size).
    pub max_payload: usize,
}

impl ModalityParams {
    /// Canonical parameters of the paper for `m`: `C = bound(m)`, `τ = τ_m`, `ε = 0.01`.
    pub const fn canonical(m: Modality) -> Self {
        ModalityParams {
            capacity: m.capacity_bound(),
            tau: m.canonical_tau(),
            epsilon: CANONICAL_EPSILON,
            max_payload: m.default_max_payload(),
        }
    }

    /// Validates the parameters for modality `m` under `policy`.
    pub fn validate(&self, m: Modality, policy: CapacityPolicy) -> Result<()> {
        let bound = match policy {
            CapacityPolicy::Specification => m.capacity_bound(),
            CapacityPolicy::Extended => MAX_EXTENDED_CAPACITY,
        };
        if self.capacity == 0 || self.capacity > bound {
            return Err(SensoryError::InvalidConfig(format!(
                "{m} capacity {} outside 1..={bound} ({policy:?} policy)",
                self.capacity
            )));
        }
        if !(self.tau.is_finite() && self.tau >= TAU_RANGE.0 && self.tau <= TAU_RANGE.1) {
            return Err(SensoryError::InvalidConfig(format!(
                "{m} tau {} s outside [{}, {}]",
                self.tau, TAU_RANGE.0, TAU_RANGE.1
            )));
        }
        if !(self.epsilon.is_finite() && self.epsilon > 0.0 && self.epsilon < 1.0) {
            return Err(SensoryError::InvalidConfig(format!(
                "{m} epsilon {} outside (0, 1)",
                self.epsilon
            )));
        }
        if self.max_payload > MAX_SLOT_PAYLOAD {
            return Err(SensoryError::InvalidConfig(format!(
                "{m} max_payload {} exceeds {MAX_SLOT_PAYLOAD}",
                self.max_payload
            )));
        }
        let region = self.capacity as u64 * u64::from(crate::persist::format::slot_stride(self.max_payload));
        if region > MAX_REGION_BYTES {
            return Err(SensoryError::InvalidConfig(format!(
                "{m} region of {region} bytes exceeds {MAX_REGION_BYTES} (capacity × slot size)"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_roundtrip_and_are_dense() {
        for (i, m) in Modality::ALL.iter().enumerate() {
            assert_eq!(m.index(), i);
            assert_eq!(Modality::from_id(m.id()), Some(*m));
            assert_eq!(Modality::parse(m.name()), Some(*m));
        }
        assert_eq!(Modality::from_id(3), None);
        assert_eq!(Modality::parse("VISUAL"), Some(Modality::Iconic));
        assert_eq!(Modality::parse("smell"), None);
    }

    #[test]
    fn theorem_4_4_capacity_bounds() {
        assert_eq!(Modality::Iconic.capacity_bound(), 12);
        assert_eq!(Modality::Echoic.capacity_bound(), 5);
        assert_eq!(Modality::Haptic.capacity_bound(), 6);
        let total: usize = Modality::ALL.iter().map(|m| m.capacity_bound()).sum();
        assert_eq!(total, CANONICAL_TOTAL_CAPACITY);
        assert_eq!(total, 23);
    }

    #[test]
    fn canonical_params_are_valid() {
        for m in Modality::ALL {
            let p = ModalityParams::canonical(m);
            p.validate(m, CapacityPolicy::Specification).unwrap();
            assert_eq!(p.epsilon, 0.01);
        }
        assert_eq!(ModalityParams::canonical(Modality::Iconic).tau, 0.25);
        assert_eq!(ModalityParams::canonical(Modality::Echoic).tau, 1.50);
        assert_eq!(ModalityParams::canonical(Modality::Haptic).tau, 0.80);
    }

    #[test]
    fn validation_rejects_out_of_spec() {
        let m = Modality::Echoic;
        let mut p = ModalityParams::canonical(m);
        p.capacity = 6;
        assert!(p.validate(m, CapacityPolicy::Specification).is_err());
        assert!(p.validate(m, CapacityPolicy::Extended).is_ok());
        p.capacity = 0;
        assert!(p.validate(m, CapacityPolicy::Extended).is_err());

        let mut p = ModalityParams::canonical(m);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            p.tau = bad;
            assert!(p.validate(m, CapacityPolicy::Specification).is_err());
        }
        let mut p = ModalityParams::canonical(m);
        for bad in [0.0, 1.0, 1.5, f64::NAN] {
            p.epsilon = bad;
            assert!(p.validate(m, CapacityPolicy::Specification).is_err());
        }
        let mut p = ModalityParams::canonical(m);
        p.max_payload = MAX_SLOT_PAYLOAD + 1;
        assert!(p.validate(m, CapacityPolicy::Specification).is_err());
        let p = ModalityParams {
            capacity: MAX_EXTENDED_CAPACITY,
            max_payload: MAX_SLOT_PAYLOAD,
            ..ModalityParams::canonical(m)
        };
        assert!(p.validate(m, CapacityPolicy::Extended).is_err());
    }
}
