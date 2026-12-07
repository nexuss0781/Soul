//! The exponential decay law of sensory activation.
//!
//! | Spec | Function |
//! |------|----------|
//! | Definition 2.2, Theorem 4.1 — `A(t) = A₀·e^{-(t-t₀)/τ}` | [`DecayLaw::activation`] |
//! | Theorem 4.2 — `t½ = τ·ln 2` | [`DecayLaw::half_life`] |
//! | Theorem 4.3 — `T(ε) = -τ·ln ε` | [`DecayLaw::persistence`] |
//! | Axiom 3.4 — retrievable iff `A(t) ≥ ε` | [`DecayLaw::deadline`], [`DecayLaw::is_retrievable`] |
//! | Theorem 4.6 — `R(t) = C·e^{-t/τ}` | [`DecayLaw::expected_retrievable`] |
//!
//! ## Deadline form of Axiom 3.4
//!
//! For an item with initial activation `A₀ ∈ [ε, 1]` registered at `t₀`:
//!
//! `A₀·e^{-(t-t₀)/τ} ≥ ε  ⇔  t ≤ t₀ + τ·ln(A₀/ε)`.
//!
//! The right-hand side (the *deadline*) is computed once at insertion, so every
//! subsequent retrievability test is a single integer comparison — no
//! transcendental function is evaluated on the read path. The deadline is
//! floored to whole nanoseconds, which guarantees `retrievable ⇒ A(t) ≥ ε`.
//! With `A₀ = 1` (the paper's Definition 2.2) the deadline offset equals the
//! persistence duration `T(ε)` of Theorem 4.3.

use crate::error::{Result, SensoryError};
use crate::modality::{ModalityParams, TAU_RANGE};
use crate::time::{secs_to_nanos_floor, Timestamp};

/// Exponential decay law with time constant `τ` and threshold `ε`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayLaw {
    tau: f64,
    inv_tau: f64,
    epsilon: f64,
    ln_epsilon: f64,
    persistence_ns: u64,
}

impl DecayLaw {
    /// Builds a decay law. `tau` in seconds, `epsilon ∈ (0, 1)`.
    pub fn new(tau: f64, epsilon: f64) -> Result<Self> {
        if !(tau.is_finite() && tau >= TAU_RANGE.0 && tau <= TAU_RANGE.1) {
            return Err(SensoryError::InvalidConfig(format!("tau {tau} out of range")));
        }
        if !(epsilon.is_finite() && epsilon > 0.0 && epsilon < 1.0) {
            return Err(SensoryError::InvalidConfig(format!("epsilon {epsilon} out of (0,1)")));
        }
        let ln_epsilon = epsilon.ln();
        Ok(DecayLaw {
            tau,
            inv_tau: 1.0 / tau,
            epsilon,
            ln_epsilon,
            persistence_ns: secs_to_nanos_floor(-tau * ln_epsilon),
        })
    }

    /// Decay law of a modality's parameters.
    pub fn from_params(p: &ModalityParams) -> Result<Self> {
        DecayLaw::new(p.tau, p.epsilon)
    }

    /// Time constant `τ` (seconds).
    #[inline]
    pub fn tau(&self) -> f64 {
        self.tau
    }

    /// Retrievability threshold `ε`.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Theorem 4.1: activation `A₀·e^{-Δt/τ}` after `elapsed_secs` seconds.
    #[inline]
    pub fn activation(&self, a0: f64, elapsed_secs: f64) -> f64 {
        if elapsed_secs <= 0.0 {
            return a0;
        }
        a0 * (-elapsed_secs * self.inv_tau).exp()
    }

    /// Theorem 4.1 on the integer timeline: activation after `elapsed_ns` nanoseconds.
    #[inline]
    pub fn activation_ns(&self, a0: f64, elapsed_ns: u64) -> f64 {
        self.activation(a0, elapsed_ns as f64 * 1e-9)
    }

    /// Theorem 4.2: half-life `τ·ln 2` (seconds).
    #[inline]
    pub fn half_life(&self) -> f64 {
        self.tau * std::f64::consts::LN_2
    }

    /// Theorem 4.3: persistence `T(ε) = -τ·ln ε` (seconds) for `A₀ = 1`.
    #[inline]
    pub fn persistence(&self) -> f64 {
        -self.tau * self.ln_epsilon
    }

    /// Theorem 4.3 in nanoseconds (floored).
    #[inline]
    pub fn persistence_ns(&self) -> u64 {
        self.persistence_ns
    }

    /// Generalised persistence `τ·ln(A₀/ε)` (seconds) for initial activation `a0`.
    /// Negative when `a0 < ε` (never retrievable).
    #[inline]
    pub fn persistence_for(&self, a0: f64) -> f64 {
        self.tau * (a0.ln() - self.ln_epsilon)
    }

    /// Whether an item with initial activation `a0` is ever retrievable (`a0 ≥ ε`).
    #[inline]
    pub fn is_supra_threshold(&self, a0: f64) -> bool {
        a0 >= self.epsilon
    }

    /// Axiom 3.4, deadline form: the last instant at which an item registered
    /// at `onset` with initial activation `a0` is retrievable. Returns `None`
    /// if `a0 < ε`.
    #[inline]
    pub fn deadline(&self, onset: Timestamp, a0: f64) -> Option<Timestamp> {
        if !self.is_supra_threshold(a0) {
            return None;
        }
        let offset = if a0 == 1.0 {
            self.persistence_ns
        } else {
            secs_to_nanos_floor(self.persistence_for(a0))
        };
        Some(onset.saturating_add_nanos(offset))
    }

    /// Axiom 3.4 evaluated directly: `A(now) ≥ ε`.
    #[inline]
    pub fn is_retrievable(&self, a0: f64, onset: Timestamp, now: Timestamp) -> bool {
        self.activation_ns(a0, now.nanos_since(onset)) >= self.epsilon
    }

    /// Theorem 4.6: expected number of retrievable items `C·e^{-t/τ}`
    /// for a full store of capacity `capacity` at age `elapsed_secs`.
    #[inline]
    pub fn expected_retrievable(&self, capacity: usize, elapsed_secs: f64) -> f64 {
        capacity as f64 * self.activation(1.0, elapsed_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modality::Modality;

    fn law(m: Modality) -> DecayLaw {
        DecayLaw::from_params(&ModalityParams::canonical(m)).unwrap()
    }

    #[test]
    fn theorem_4_1_matches_reference_table() {
        // Reference values from verification/sensory_output.txt (4 d.p.).
        let table: [(Modality, [f64; 6]); 3] = [
            (Modality::Iconic, [1.0000, 0.6703, 0.3679, 0.1353, 0.0183, 0.0003]),
            (Modality::Echoic, [1.0000, 0.9355, 0.8465, 0.7165, 0.5134, 0.2636]),
            (Modality::Haptic, [1.0000, 0.8825, 0.7316, 0.5353, 0.2865, 0.0821]),
        ];
        let ts = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0];
        for (m, expect) in table {
            let l = law(m);
            for (t, e) in ts.iter().zip(expect) {
                let a = l.activation(1.0, *t);
                assert!((a - e).abs() < 5e-5, "{m} t={t} A={a} expected {e}");
                // ODE dA/dt = -A/tau, checked by central difference.
                let h = 1e-6;
                let d = (l.activation(1.0, t + h) - l.activation(1.0, (t - h).max(0.0)))
                    / (t + h - (t - h).max(0.0));
                assert!((d + l.activation(1.0, *t) / l.tau()).abs() < 1e-3 || *t == 0.0);
            }
        }
    }

    #[test]
    fn theorem_4_2_half_life() {
        let expect = [(Modality::Iconic, 0.1733), (Modality::Echoic, 1.0397), (Modality::Haptic, 0.5545)];
        for (m, e) in expect {
            let l = law(m);
            let hl = l.half_life();
            assert!((hl - e).abs() < 5e-5);
            assert!((l.activation(1.0, hl) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn theorem_4_3_persistence() {
        let expect = [(Modality::Iconic, 1.1513), (Modality::Echoic, 6.9078), (Modality::Haptic, 3.6841)];
        for (m, e) in expect {
            let l = law(m);
            assert!((l.persistence() - e).abs() < 5e-5);
            assert!((l.activation(1.0, l.persistence()) - 0.01).abs() < 1e-12);
            assert!((l.persistence_ns() as f64 * 1e-9 - l.persistence()).abs() < 2e-9);
        }
    }

    #[test]
    fn deadline_is_consistent_with_axiom_3_4() {
        for m in Modality::ALL {
            let l = law(m);
            for a0 in [1.0, 0.5, 0.1, 0.0101, 0.01] {
                let onset = Timestamp::from_nanos(1_000_000_000);
                let d = l.deadline(onset, a0).unwrap();
                // At the deadline the item is still retrievable (floor guarantees A >= eps).
                assert!(l.activation_ns(a0, d.nanos_since(onset)) >= l.epsilon() * (1.0 - 1e-12));
                // One microsecond after the deadline it is not.
                let after = d.saturating_add_nanos(1_000);
                assert!(!l.is_retrievable(a0, onset, after));
            }
            assert!(l.deadline(Timestamp::ZERO, 0.0099).is_none());
            assert_eq!(l.deadline(Timestamp::ZERO, 1.0).unwrap().as_nanos(), l.persistence_ns());
        }
    }

    #[test]
    fn theorem_4_6_expected_retrievable() {
        let l = law(Modality::Iconic);
        assert!((l.expected_retrievable(12, 0.0) - 12.0).abs() < 1e-12);
        assert!((l.expected_retrievable(12, 0.25) - 12.0 / std::f64::consts::E).abs() < 1e-9);
        assert!((l.expected_retrievable(12, 0.25) - 4.41).abs() < 5e-3);
        let e = law(Modality::Echoic);
        assert!((e.expected_retrievable(5, 3.0) - 0.68).abs() < 5e-3);
    }

    #[test]
    fn rejects_invalid_parameters() {
        assert!(DecayLaw::new(0.0, 0.01).is_err());
        assert!(DecayLaw::new(f64::NAN, 0.01).is_err());
        assert!(DecayLaw::new(1.0, 0.0).is_err());
        assert!(DecayLaw::new(1.0, 1.0).is_err());
    }
}
