//! C6 — `EmotionEngine`: valence as the expected precision of the action model.
//!
//! Following Hesp et al. (2021), the single affective component of the active-inference motive
//! engine holds a scalar **expected precision** `γ̄` (the *affective state*, i.e. the agent's
//! prior confidence in its own action model) together with an *inferred* precision `γ̂` (its
//! posterior confidence after the current policy evaluation). The **valence** is the log-precision
//! `v = ln γ̄` — a signed, domain-general index of subjective fitness.
//!
//! Two theorems close the module (`paper.md` §8, verified in `verify/verify_engine.py` §F):
//!
//! * **Theorem 6 (Sign Lemma, exact form).** `AC = E_{γ̂}[G] − E_{γ̄}[G]` satisfies
//!   `AC ≤ 0` when `γ̂ ≥ γ̄` (the agent became at least as confident) and `AC ≥ 0` when
//!   `γ̂ ≤ γ̄` (less confident), because `φ(γ) = E_{q_γ}[G]` is non-increasing
//!   (`φ'(γ) = −Var_{q_γ}(G) ≤ 0`). The sign is **strict** exactly when
//!   `Var_{q_t}(G) > 0` for some (equivalently almost every) `t` between `γ̄` and `γ̂` —
//!   with the full-support habits of C5, when `G` is non-constant on `Π` and `γ̂ ≠ γ̄`.
//!   Two exact companion identities make the lemma quantitative:
//!   the **variance integral** `AC = −∫ Var_{q_t}(G) dt` over the precision interval, and
//!   the **Popoviciu–Lipschitz bound** `|AC| ≤ |γ̂ − γ̄|·(G_max − G_min)²/4`
//!   ([`Affect::charge_bound`]). Constant energies (`G ≡ const`) or coinciding precisions
//!   are the *only* degeneracies: `AC = 0` there, and no strict sign can hold — §F locks
//!   both exceptions.
//! * **Theorem 7 (Valence Modulates Action Commitment).** The precision update
//!   `γ̄_{t+1} = γ̄_t · exp(−η · AC_t)` raises `γ̄` (valence up) when `AC < 0` and lowers it when
//!   `AC > 0`; since the policy posterior is `softmax(E − γ̄ · G)`, a larger `γ̄` sharpens the
//!   posterior onto `argmin G` (committed, exploitative action) and a smaller `γ̄` flattens it
//!   (exploratory, affectively cautious action).
//!
//! This module is the *discrete* emotion component, developed in isolation. The sophisticated,
//! shipped continuous-state `emotion_engine` crate is cross-connected in
//! [`crate::emotion_coupling`], which feeds valence top-down into the continuous substrate and
//! reads its felt precision back bottom-up as the inferred precision `γ̂`.

use crate::model::Prob;
use crate::model::error::ModelError;
use crate::model::math::softmax;

/// Result alias for C6 emotion operations.
pub type AffectResult<T> = Result<T, AffectError>;

/// Exhaustive error type for the C6 discrete emotion engine.
#[derive(Clone, Debug, PartialEq)]
pub enum AffectError {
    /// A non-finite scalar (precision, learning rate, or expected free energy).
    NonFinite {
        /// Which quantity became non-finite.
        quantity: &'static str,
        /// The offending value.
        value: Prob,
    },
    /// A non-positive precision (precision must be strictly `> 0`).
    NonPositivePrecision {
        /// The offending precision.
        gamma: Prob,
    },
    /// A negative learning rate `η`.
    NegativeEta {
        /// The offending learning rate.
        eta: Prob,
    },
    /// The expected-free-energy vector and habit-logit vector disagree on length.
    InconsistentLengths {
        /// Length of the expected-free-energy vector.
        g: usize,
        /// Length of the habit-logit vector.
        habit: usize,
    },
    /// A `C1` generative-model failure surfaced by the `softmax` kernel.
    Model(ModelError),
}

impl std::fmt::Display for AffectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite { quantity, value } => {
                write!(f, "emotion: non-finite {quantity} = {value}")
            }
            Self::NonPositivePrecision { gamma } => {
                write!(f, "emotion: precision must be > 0, got {gamma}")
            }
            Self::NegativeEta { eta } => {
                write!(f, "emotion: learning rate eta must be >= 0, got {eta}")
            }
            Self::InconsistentLengths { g, habit } => write!(
                f,
                "emotion: expected-free-energy length {g} != habit-logit length {habit}"
            ),
            Self::Model(err) => write!(f, "emotion: {err}"),
        }
    }
}

impl std::error::Error for AffectError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ModelError> for AffectError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

/// The expected precision `γ` of the action model — the scalar affective state (`paper.md` §8.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpectedPrecision {
    /// The precision `γ > 0`.
    pub gamma: Prob,
}

impl ExpectedPrecision {
    /// Constructs an expected precision, requiring `γ > 0` and finite.
    ///
    /// # Errors
    ///
    /// [`AffectError::NonFinite`] for a non-finite `γ`; [`AffectError::NonPositivePrecision`]
    /// for `γ ≤ 0`.
    pub fn new(gamma: Prob) -> AffectResult<Self> {
        if !gamma.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "gamma",
                value: gamma,
            });
        }
        if gamma <= 0.0 {
            return Err(AffectError::NonPositivePrecision { gamma });
        }
        Ok(Self { gamma })
    }

    /// The valence `v = ln γ` (`paper.md` Eq. 8.1).
    #[inline]
    pub fn valence(&self) -> Prob {
        self.gamma.ln()
    }
}

/// The direction of the valence update after committing an affective charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValenceDirection {
    /// `γ̄` (and therefore valence) rose.
    Up,
    /// `γ̄` (and therefore valence) fell.
    Down,
    /// `γ̄` was unchanged (zero charge).
    Flat,
}

impl std::fmt::Display for ValenceDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Up => "valence up",
            Self::Down => "valence down",
            Self::Flat => "valence flat",
        };
        f.write_str(s)
    }
}

/// The dual-precision affective state: an *expected* (prior) and an *inferred* (posterior)
/// precision (`paper.md` §8.1). `γ̄` is the valence; `γ̂` is what the current policy evaluation
/// implies about the agent's confidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affect {
    expected: ExpectedPrecision,
    inferred: ExpectedPrecision,
}

impl Affect {
    /// Expected precision only; the inferred precision defaults to equal the expected.
    ///
    /// # Errors
    ///
    /// As [`ExpectedPrecision::new`].
    pub fn new(expected_gamma: Prob) -> AffectResult<Self> {
        let expected = ExpectedPrecision::new(expected_gamma)?;
        Ok(Self {
            expected,
            inferred: expected,
        })
    }

    /// Expected and inferred precisions set independently (`paper.md` §8.1).
    ///
    /// # Errors
    ///
    /// As [`ExpectedPrecision::new`] for either precision.
    pub fn with_precisions(expected_gamma: Prob, inferred_gamma: Prob) -> AffectResult<Self> {
        Ok(Self {
            expected: ExpectedPrecision::new(expected_gamma)?,
            inferred: ExpectedPrecision::new(inferred_gamma)?,
        })
    }

    /// The expected (valence) precision `γ̄`.
    #[inline]
    pub fn expected_precision(&self) -> Prob {
        self.expected.gamma
    }

    /// The inferred precision `γ̂`.
    #[inline]
    pub fn inferred_precision(&self) -> Prob {
        self.inferred.gamma
    }

    /// The valence `v = ln γ̄` (`paper.md` Eq. 8.1).
    #[inline]
    pub fn valence(&self) -> Prob {
        self.expected.valence()
    }

    /// The affective charge `AC_t = E_{γ̂}[G] − E_{γ̄}[G]` (`paper.md` Eq. 6), the signed
    /// fitness prediction error between the posterior under the inferred precision and the
    /// posterior under the expected precision.
    ///
    /// # Errors
    ///
    /// [`AffectError::InconsistentLengths`] when `g` and `habit_logits` disagree;
    /// [`AffectError::NonFinite`] for a non-finite precision or expected free energy;
    /// [`AffectError::Model`] for a `softmax` failure.
    pub fn charge(&self, g: &[Prob], habit_logits: &[Prob]) -> AffectResult<Prob> {
        let e_hat = expected_g_under_precision(habit_logits, self.inferred.gamma, g)?;
        let e_bar = expected_g_under_precision(habit_logits, self.expected.gamma, g)?;
        Ok(e_hat - e_bar)
    }

    /// Commits the valence update `γ̄_{t+1} = γ̄_t · exp(−η · AC_t)` (`paper.md` Eq. 7), returning
    /// the new valence `v = ln γ̄`.
    ///
    /// # Errors
    ///
    /// [`AffectError::NonFinite`] for a non-finite `eta` or `ac`; [`AffectError::NegativeEta`]
    /// for `eta < 0`.
    pub fn commit(&mut self, eta: Prob, ac: Prob) -> AffectResult<Prob> {
        if !eta.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "eta",
                value: eta,
            });
        }
        if eta < 0.0 {
            return Err(AffectError::NegativeEta { eta });
        }
        if !ac.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "affective charge",
                value: ac,
            });
        }
        let new_gamma = self.expected.gamma * (-eta * ac).exp();
        self.expected = ExpectedPrecision::new(new_gamma)?;
        Ok(self.expected.valence())
    }

    /// One-shot emotion step: charge then commit. Returns the affective charge `AC` (the value
    /// committed via [`Self::commit`]).
    ///
    /// # Errors
    ///
    /// As [`Self::charge`] and [`Self::commit`].
    pub fn update(&mut self, eta: Prob, g: &[Prob], habit_logits: &[Prob]) -> AffectResult<Prob> {
        let ac = self.charge(g, habit_logits)?;
        self.commit(eta, ac)?;
        Ok(ac)
    }

    /// Overwrites the inferred precision `γ̂` (used by the continuous cross-connect to inject the
    /// felt precision of the continuous substrate).
    ///
    /// # Errors
    ///
    /// As [`ExpectedPrecision::new`].
    pub fn set_inferred(&mut self, gamma: Prob) -> AffectResult<()> {
        self.inferred = ExpectedPrecision::new(gamma)?;
        Ok(())
    }

    /// **Theorem 6 (Sign Lemma) audit.** Whether the inferred/expected precision ordering agrees
    /// with the sign of the affective charge: `γ̂ > γ̄ ⇒ AC ≤ 0` and `γ̂ < γ̄ ⇒ AC ≥ 0`.
    ///
    /// # Errors
    ///
    /// As [`Self::charge`].
    pub fn satisfies_sign_lemma(&self, g: &[Prob], habit_logits: &[Prob]) -> AffectResult<bool> {
        let ac = self.charge(g, habit_logits)?;
        let delta = self.inferred.gamma - self.expected.gamma;
        if delta > 0.0 {
            Ok(ac <= 0.0)
        } else if delta < 0.0 {
            Ok(ac >= 0.0)
        } else {
            Ok(ac.abs() <= 1e-12)
        }
    }

    /// **Theorem 6 strictness audit.** Whether the sign of the affective charge is *strict*
    /// exactly where the Sign Lemma allows it: for `γ̂ ≠ γ̄` the charge is strictly signed
    /// iff `G` is non-constant on the candidate set (full-support habits ⇒
    /// `Var_{q_t}(G) > 0` on the whole interval), and it is `0` exactly on the degenerate
    /// cases (`γ̂ = γ̄`, or `G` constant `Π`-a.s.).
    ///
    /// # Errors
    ///
    /// As [`Self::charge`].
    pub fn satisfies_strict_sign_lemma(
        &self,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> AffectResult<bool> {
        let ac = self.charge(g, habit_logits)?;
        let g_range = g
            .iter()
            .copied()
            .fold(Prob::INFINITY, Prob::min)
            .abs()
            .max(g.iter().copied().fold(Prob::NEG_INFINITY, Prob::max).abs());
        let tol = 1e-12 * (1.0 + g_range);
        let nonconstant = g.iter().any(|&gi| (gi - g[0]).abs() > tol);
        let delta = self.inferred.gamma - self.expected.gamma;
        if delta.abs() <= tol {
            Ok(ac.abs() <= tol)
        } else if nonconstant {
            Ok(if delta > 0.0 { ac < -tol } else { ac > tol })
        } else {
            // G constant on Π: Var ≡ 0, so AC = 0 for every precision pair.
            Ok(ac.abs() <= tol)
        }
    }

    /// **Theorem 6 Popoviciu–Lipschitz bound**: `|AC| ≤ |γ̂ − γ̄|·(G_max − G_min)²/4`.
    ///
    /// Combines the variance integral `AC = −∫ Var_{q_t}(G) dt` with Popoviciu's inequality
    /// `Var ≤ (G_max − G_min)²/4`. Finite, non-negative, and independent of the habit prior.
    ///
    /// # Errors
    ///
    /// [`AffectError::InconsistentLengths`] / [`AffectError::NonFinite`] for a malformed
    /// `g` (the precisions are validated by construction).
    pub fn charge_bound(&self, g: &[Prob]) -> AffectResult<Prob> {
        charge_bound(g, self.inferred.gamma, self.expected.gamma)
    }

    /// **Theorem 7 (Valence Modulates Action Commitment) audit.** The direction the expected
    /// precision (and hence valence) would move under the supplied learning rate — `Up` when
    /// `AC < 0`, `Down` when `AC > 0`, `Flat` when `AC = 0`.
    ///
    /// # Errors
    ///
    /// As [`Self::charge`].
    pub fn valence_update_direction(
        &self,
        eta: Prob,
        g: &[Prob],
        habit_logits: &[Prob],
    ) -> AffectResult<ValenceDirection> {
        let ac = self.charge(g, habit_logits)?;
        let _ = eta; // direction is sign(AC); eta > 0 only scales the magnitude.
        if ac < -1e-12 {
            Ok(ValenceDirection::Up)
        } else if ac > 1e-12 {
            Ok(ValenceDirection::Down)
        } else {
            Ok(ValenceDirection::Flat)
        }
    }
}

/// The expected free energy under a single precision, `E_γ[G] = Σ_π q_γ(π) · G(π)`, with
/// `q_γ(π) = softmax(E − γ · G)` (`paper.md` Eq. 5). The `G`-minimum is subtracted internally for
/// numerical safety; that constant shift cancels in the `softmax` and hence in `E_γ[G]`.
fn expected_g_under_precision(
    habit_logits: &[Prob],
    gamma: Prob,
    g: &[Prob],
) -> AffectResult<Prob> {
    if habit_logits.len() != g.len() {
        return Err(AffectError::InconsistentLengths {
            g: g.len(),
            habit: habit_logits.len(),
        });
    }
    if !gamma.is_finite() {
        return Err(AffectError::NonFinite {
            quantity: "gamma",
            value: gamma,
        });
    }
    for &gi in g {
        if !gi.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "expected free energy",
                value: gi,
            });
        }
    }
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    let logits: Vec<Prob> = habit_logits
        .iter()
        .zip(g)
        .map(|(h, gi)| h - gamma * (gi - g_min))
        .collect();
    let w = softmax("Affect::expected_g_under_precision", &logits)?;
    let expected_g: Prob = w.iter().zip(g).map(|(wi, gi)| wi * gi).sum();
    Ok(expected_g)
}

/// Theorem 6 Popoviciu–Lipschitz bound on the affective charge:
/// `|AC| ≤ |γ̂ − γ̄|·(G_max − G_min)²/4` for `q_γ = softmax(E − γG)` under any habit logits.
///
/// # Errors
///
/// [`AffectError::InconsistentLengths`] for an empty or non-finite `g`;
/// [`AffectError::NonFinite`] for a non-finite precision.
pub fn charge_bound(g: &[Prob], gamma_hat: Prob, gamma_bar: Prob) -> AffectResult<Prob> {
    if g.is_empty() {
        return Err(AffectError::InconsistentLengths { g: 0, habit: 0 });
    }
    for &gi in g {
        if !gi.is_finite() {
            return Err(AffectError::NonFinite {
                quantity: "expected free energy",
                value: gi,
            });
        }
    }
    if !gamma_hat.is_finite() {
        return Err(AffectError::NonFinite {
            quantity: "gamma",
            value: gamma_hat,
        });
    }
    if !gamma_bar.is_finite() {
        return Err(AffectError::NonFinite {
            quantity: "gamma",
            value: gamma_bar,
        });
    }
    let g_min = g.iter().copied().fold(Prob::INFINITY, Prob::min);
    let g_max = g.iter().copied().fold(Prob::NEG_INFINITY, Prob::max);
    let range = (g_max - g_min).max(0.0);
    Ok((gamma_hat - gamma_bar).abs() * range * range / 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charge_is_difference_of_expected_g() {
        // Brute-force check that AC = E_hat[G] - E_bar[G] for an arbitrary plan.
        let g = [0.3_f64, 1.9_f64, 0.7_f64];
        let habit = [0.0_f64, 0.0_f64, 0.0_f64];
        let affect = Affect::with_precisions(0.3, 1.5).unwrap();
        let ac = affect.charge(&g, &habit).unwrap();

        let e_hat = expected_g_under_precision(&habit, 1.5, &g).unwrap();
        let e_bar = expected_g_under_precision(&habit, 0.3, &g).unwrap();
        assert!(
            (ac - (e_hat - e_bar)).abs() < 1e-12,
            "AC must equal E_hat[G]-E_bar[G]"
        );
        assert!(ac < 0.0, "hat > bar => AC < 0; got {ac}");
    }

    #[test]
    fn theorem_6_sign_lemma() {
        let g = [0.3_f64, 1.9_f64, 0.7_f64];
        let habit = [0.0_f64, 0.0_f64, 0.0_f64];
        // More confident: inferred > expected => AC < 0.
        let more = Affect::with_precisions(0.3, 1.5).unwrap();
        assert!(more.charge(&g, &habit).unwrap() < 0.0);
        assert!(more.satisfies_sign_lemma(&g, &habit).unwrap());
        // Less confident: inferred < expected => AC > 0.
        let less = Affect::with_precisions(0.3, 0.1).unwrap();
        assert!(less.charge(&g, &habit).unwrap() > 0.0);
        assert!(less.satisfies_sign_lemma(&g, &habit).unwrap());
    }

    #[test]
    fn theorem_7_valence_direction() {
        let g = [0.3_f64, 1.9_f64, 0.7_f64];
        let habit = [0.0_f64, 0.0_f64, 0.0_f64];
        let more = Affect::with_precisions(0.3, 1.5).unwrap();
        assert_eq!(
            more.valence_update_direction(0.5, &g, &habit).unwrap(),
            ValenceDirection::Up
        );
        let less = Affect::with_precisions(0.3, 0.1).unwrap();
        assert_eq!(
            less.valence_update_direction(0.5, &g, &habit).unwrap(),
            ValenceDirection::Down
        );
    }

    #[test]
    fn valence_update_closed_form() {
        // γ̄_{t+1} = γ̄_t · exp(−η · AC_t).  Verify the closed form and the directional update.
        let g = [0.3_f64, 1.9_f64, 0.7_f64];
        let habit = [0.0_f64, 0.0_f64, 0.0_f64];
        let mut affect = Affect::with_precisions(0.3, 1.5).unwrap();
        let ac = affect.charge(&g, &habit).unwrap();
        let new_valence = affect.commit(0.5, ac).unwrap();
        let expected_gamma = 0.3 * (-0.5 * ac).exp();
        assert!((affect.expected_precision() - expected_gamma).abs() < 1e-15);
        assert!((new_valence - expected_gamma.ln()).abs() < 1e-15);
        assert!(affect.expected_precision() > 0.3, "AC < 0 => valence rises");

        let mut falling = Affect::with_precisions(0.3, 0.1).unwrap();
        let ac2 = falling.charge(&g, &habit).unwrap();
        falling.commit(0.5, ac2).unwrap();
        assert!(
            falling.expected_precision() < 0.3,
            "AC > 0 => valence falls"
        );
    }

    #[test]
    fn sign_lemma_variance_integral_identity() {
        // Theorem 6 exact form: AC = φ(γ̂) − φ(γ̄) = −∫_{γ̄}^{γ̂} Var_{q_t}(G) dt.
        let g = [0.3_f64, 1.9, 0.7];
        let habit = [0.0_f64, 0.0, 0.0];
        let (bar, hat) = (0.3_f64, 1.5_f64);
        let affect = Affect::with_precisions(bar, hat).unwrap();
        let ac = affect.charge(&g, &habit).unwrap();

        // Midpoint-rule quadrature of −Var_{q_t}(G) over [bar, hat].
        let var_at = |t: f64| {
            // Recompute the softmax weights directly for the variance.
            let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
            let logits: Vec<f64> = g.iter().map(|&gi| -t * (gi - g_min)).collect();
            let p = softmax("test", &logits).unwrap();
            let mean = p.iter().zip(&g).map(|(pi, gi)| pi * gi).sum::<f64>();
            p.iter()
                .zip(&g)
                .map(|(pi, gi)| pi * (gi - mean) * (gi - mean))
                .sum::<f64>()
        };
        let n = 4000usize;
        let dt = (hat - bar) / n as f64;
        let mut integral = 0.0;
        for k in 0..n {
            let t = bar + (k as f64 + 0.5) * dt;
            integral += -var_at(t) * dt;
        }
        assert!(
            (ac - integral).abs() < 1e-6,
            "AC {ac} must equal the variance integral {integral}"
        );
    }

    #[test]
    fn charge_lipschitz_bound_and_strictness_audit() {
        // Theorem 6 Popoviciu–Lipschitz bound and the strictness audit.
        let g = [0.3_f64, 1.9, 0.7];
        let habit = [0.0_f64, 0.0, 0.0];
        for (bar, hat) in [(0.3, 1.5), (1.5, 0.3), (0.2, 0.25), (0.01, 40.0)] {
            let affect = Affect::with_precisions(bar, hat).unwrap();
            let ac = affect.charge(&g, &habit).unwrap();
            let bound = affect.charge_bound(&g).unwrap();
            assert!(
                ac.abs() <= bound + 1e-12,
                "|AC| = {ac} must be <= bound {bound} at ({bar}, {hat})"
            );
            assert!(affect.satisfies_strict_sign_lemma(&g, &habit).unwrap());
        }
        // Degenerate cases: constant energies and/or equal precisions give AC = 0.
        let constant = [2.0_f64, 2.0, 2.0];
        let more = Affect::with_precisions(0.3, 1.5).unwrap();
        assert!(more.charge(&constant, &habit).unwrap().abs() < 1e-15);
        assert!(more.satisfies_strict_sign_lemma(&constant, &habit).unwrap());
        assert_eq!(more.charge_bound(&constant).unwrap(), 0.0);
        let same = Affect::with_precisions(0.3, 0.3).unwrap();
        assert!(same.charge(&g, &habit).unwrap().abs() < 1e-15);
        assert!(same.satisfies_strict_sign_lemma(&g, &habit).unwrap());
    }

    #[test]
    fn errors_are_typed() {
        assert!(Affect::new(0.0).is_err());
        assert!(Affect::new(-1.0).is_err());
        assert!(Affect::new(f64::NAN).is_err());
        let mut a = Affect::new(1.0).unwrap();
        assert!(matches!(
            a.commit(-1.0, 0.0),
            Err(AffectError::NegativeEta { .. })
        ));
        let g = [0.2_f64, 1.5_f64];
        assert!(matches!(
            a.charge(&g, &[0.0_f64]),
            Err(AffectError::InconsistentLengths { .. })
        ));
    }
}
