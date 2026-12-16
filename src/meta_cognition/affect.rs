//! C8: Affect / Reporter — the constructive consequence of Thm 7.8.
//!
//! Thm 7.8 proves that affect **cannot** be a control gain: every modulation
//! of the Riccati gain is dominated by the fixed gain. This module is the
//! constructive half of that prohibition. It reports two scalars derived
//! purely from the belief's margin and the alarm's log statistic, with no
//! parameters of its own and no write path to the tempo.
//!
//! # Def 7.7 — the two affect scalars
//!
//! * **Valence** `v = tanh(D_t / D_ref)` — signed confidence. `D_t` is the
//!   log-odds margin (`LogBelief::margin`), `D_ref` a declared normaliser.
//! * **Arousal** `ϱ = min(1, L_t / ln(1/α₀))` — Ville-calibrated alarm
//!   evidence. `L_t` is the alarm's log statistic, `α₀` the declared
//!   significance level.
//!
//! # The firewall (Thm 7.8, Cor 7.10)
//!
//! [`Affect::report`] takes `&LogBelief` and `&EProcess` — immutable borrows
//! only. There is no `&mut`, no tempo argument, no setter. Module privacy
//! plus the borrow checker make tempo modification *unrepresentable* from
//! here. This is the cleanest case in the engine of a negative theorem
//! shaping an interface.
//!
//! # No `Result` — by design
//!
//! C8 has no error variants. `report` cannot fail: both inputs are
//! already-validated references, and both scalars are total functions of
//! them. A `Result` return would add a precondition Thm 7.8 does not have.
//!
//! # The compile_fail doctests below are the theorem in the type system
//!
//! A `compile_fail` doctest **passes when the snippet fails to compile**,
//! which is the form in which "the firewall is a type-system fact" becomes
//! checkable in CI. `tests/meta_cognition_c8_affect.rs` re-executes them
//! against the built rlib (gates G8.4, G8.5, G8.7).
//!
//! ```compile_fail,E0599
//! use soul_model::meta_cognition::{LogBelief, alarm::EProcess, affect::Affect};
//!
//! // G8.4: C8 has no set_lambda — the tempo is unreachable from Affect.
//! let belief: LogBelief<2> = LogBelief::from_logits([0.0, 0.0]).unwrap();
//! let alarm = EProcess::new(0.05, 0.2, 0.0, 1.0).unwrap();
//! let affect = Affect::report(&belief, &alarm);
//! affect.set_lambda(0.5);
//! ```
//!
//! ```compile_fail,E0560
//! use soul_model::meta_cognition::affect::Affect;
//!
//! // G8.5: Affect has exactly two fields. A third is unrepresentable.
//! let a = Affect {
//!     valence: 0.5,
//!     arousal: 0.3,
//!     intensity: 0.7,
//! };
//! ```
//!
//! ```compile_fail,E0308
//! use soul_model::meta_cognition::{LogBelief, alarm::EProcess, affect::Affect};
//!
//! // G8.7: report is infallible — it does not return a Result.
//! let belief: LogBelief<2> = LogBelief::from_logits([0.0, 0.0]).unwrap();
//! let alarm = EProcess::new(0.05, 0.2, 0.0, 1.0).unwrap();
//! let result: Result<Affect, _> = Affect::report(&belief, &alarm);
//! ```

use super::alarm::EProcess;
use super::belief::LogBelief;

/// The declared valence normaliser `D_ref`.
///
/// `Papers.md` Def 7.7: `v = tanh(D_t / D_ref)`. `D_t` is the log-odds
/// margin (`LogBelief::margin`). `D_ref` is **declared, not tuned**: it
/// sets the scale at which the margin maps to `(-1, 1)`. The value `1.0`
/// measures the margin in units of one log-odd — the natural unit of the
/// two-hypothesis log-odds recursion (`Papers.md` Prop 2.2 eq (2.2)).
pub const D_REF: f64 = 1.0;

/// The declared significance level `α₀`.
///
/// `Papers.md` Def 7.7: `ϱ = min(1, L_t / ln(1/α₀))`. `α₀` is the
/// significance level of the alarm (`EProcess::new`'s first argument).
/// **Declared, not tuned**: `0.05` is the engine's standard level — C4's
/// `ALPHA`, `FINAL_AUDIT.py`'s `alpha`. At the alarm boundary
/// `L_t = ln(1/α₀)`, so `ϱ = 1` exactly — the Ville-calibrated property
/// of Thm 6.2 that makes arousal readable without a tuning constant.
pub const ALPHA0: f64 = 0.05;

/// C8's affect state: two derived scalars, no parameters.
///
/// `Papers.md` Def 7.7. Both scalars are functions of quantities already
/// defined — the belief's margin `D_t` and the alarm's log statistic
/// `L_t` — with no new degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affect {
    /// `v_t = tanh(D_t / D_ref)` — signed confidence.
    pub valence: f64,
    /// `ϱ_t = min(1, L_t / ln(1/α₀))` — Ville-calibrated alarm evidence.
    pub arousal: f64,
}

impl Affect {
    /// The ONLY constructor. Immutable borrow; no tempo argument; no setter.
    ///
    /// Computes the two affect scalars of `Papers.md` Def 7.7:
    ///
    /// * `valence = tanh(belief.margin() / D_REF)`
    /// * `arousal = max(0, min(1, alarm.log_statistic() / ln(1/ALPHA0)))`
    ///
    /// **Infallible**: both inputs are already-validated references, and
    /// both scalars are total functions of them. C8 has no error variants
    /// by design (Thm 7.8); a `Result` return would add a precondition the
    /// theorem does not have.
    ///
    /// The firewall is structural: this function takes `&LogBelief` and
    /// `&EProcess` — immutable borrows only. There is no `&mut`, no tempo
    /// argument, no setter. Tempo modification is unrepresentable from here
    /// (Thm 7.8, Cor 7.10).
    pub fn report<const K: usize>(belief: &LogBelief<K>, alarm: &EProcess) -> Affect {
        let d_t = belief.margin();
        let l_t = alarm.log_statistic();
        let denom = (1.0 / ALPHA0).ln();
        Affect {
            valence: (d_t / D_REF).tanh(),
            arousal: (l_t / denom).clamp(0.0, 1.0),
        }
    }
}
