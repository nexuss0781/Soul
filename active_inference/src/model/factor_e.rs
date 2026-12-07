//! **Factor $E$** — Habit prior over candidate policies $E_\pi := \ln p(\pi)$ (`paper.md` §3, §7).
//!
//! Supports both:
//! 1. **Catalog policy habits** $E \in \mathbb{R}^{N_\Pi}$ with normalized prior
//!    $p(\pi) = \mathrm{softmax}(E)_\pi$ (`ENGINEERING.md` §3 `habit()`), and
//! 2. **Factorized per-action habits** $E^{(U)} \in \mathbb{R}^{N_U}$ so dynamically
//!    beam-searched policies $\pi = (a_1, \dots, a_H)$ (**C8 `CandidateGenerator`**)
//!    receive exact habit priors in $\mathcal{O}(N_U)$ storage without $N_U^H$ blow-up.

use super::error::{ModelError, ModelResult};
use super::math::{log_softmax, softmax};
use super::sparse_vec::SparseVec;
use super::types::{Action, Policy, Prob};

/// **Factor $E$**: policy and action habit prior model.
#[derive(Clone, Debug, PartialEq)]
pub struct HabitFactor {
    policy_logits: Vec<Prob>,
    policy_log_probs: Vec<Prob>,
    policy_distribution: SparseVec,
    action_logits: Vec<Prob>,
    action_log_probs: Vec<Prob>,
}

impl HabitFactor {
    /// Constructs **Factor $E$** from explicit policy-catalog habit logits $E \in \mathbb{R}^{N_\Pi}$
    /// and uniform per-action habits over `n_actions`.
    pub fn from_policy_logits(policy_logits: Vec<Prob>, n_actions: usize) -> ModelResult<Self> {
        if n_actions == 0 {
            return Err(ModelError::ZeroDimension {
                context: "HabitFactor::n_actions",
            });
        }
        Self::with_policy_and_action_logits(policy_logits, vec![0.0; n_actions])
    }

    /// Constructs **Factor $E$** specifying both catalog policy logits $E \in \mathbb{R}^{N_\Pi}$
    /// and factorized per-action habit logits $E^{(U)} \in \mathbb{R}^{N_U}$.
    pub fn with_policy_and_action_logits(
        policy_logits: Vec<Prob>,
        action_logits: Vec<Prob>,
    ) -> ModelResult<Self> {
        let policy_log_probs = log_softmax("HabitFactor::policy_logits", &policy_logits)?;
        let policy_probs = softmax("HabitFactor::policy_logits", &policy_logits)?;
        let policy_distribution = SparseVec::from_dense(&policy_probs)?;
        let action_log_probs = log_softmax("HabitFactor::action_logits", &action_logits)?;
        Ok(Self {
            policy_logits,
            policy_log_probs,
            policy_distribution,
            action_logits,
            action_log_probs,
        })
    }

    /// Constructs a uniform habit prior over `n_policies` policies and `n_actions` actions.
    pub fn uniform(n_policies: usize, n_actions: usize) -> ModelResult<Self> {
        if n_policies == 0 {
            return Err(ModelError::ZeroDimension {
                context: "HabitFactor::n_policies",
            });
        }
        if n_actions == 0 {
            return Err(ModelError::ZeroDimension {
                context: "HabitFactor::n_actions",
            });
        }
        Self::with_policy_and_action_logits(vec![0.0; n_policies], vec![0.0; n_actions])
    }

    /// Returns the number of cataloged policies $N_\Pi$.
    #[inline]
    pub fn n_policies(&self) -> usize {
        self.policy_logits.len()
    }

    /// Returns the action cardinality $N_U$ for factorized habit evaluation.
    #[inline]
    pub fn n_actions(&self) -> usize {
        self.action_logits.len()
    }

    /// Borrows the catalog habit logits $E \in \mathbb{R}^{N_\Pi}$.
    #[inline]
    pub fn policy_logits(&self) -> &[Prob] {
        &self.policy_logits
    }

    /// Borrows the exact normalized catalog log-habits $\ln p(\pi) = E_\pi - \mathrm{logsumexp}(E)$.
    #[inline]
    pub fn policy_log_probs(&self) -> &[Prob] {
        &self.policy_log_probs
    }

    /// Borrows the normalized catalog habit distribution $p(\pi) = \mathrm{softmax}(E)_\pi$.
    #[inline]
    pub fn distribution(&self) -> &SparseVec {
        &self.policy_distribution
    }

    /// Borrows the factorized per-action habit logits $E^{(U)} \in \mathbb{R}^{N_U}$.
    #[inline]
    pub fn action_logits(&self) -> &[Prob] {
        &self.action_logits
    }

    /// Borrows the normalized per-action log-habits $\ln p_U(u) \le 0$.
    #[inline]
    pub fn action_log_probs(&self) -> &[Prob] {
        &self.action_log_probs
    }

    /// Evaluates the factorized log-habit $\sum_{\tau=1}^H \ln p_U(a_\tau)$ of an arbitrary
    /// candidate `policy` in $\mathcal{O}(H)$ time.
    pub fn score_dynamic_policy(&self, policy: &Policy) -> ModelResult<Prob> {
        policy.validate(self.n_actions())?;
        let mut score = 0.0;
        for &u in policy.steps() {
            score += self.action_log_probs[u];
        }
        Ok(score)
    }

    /// Evaluates habit logits and normalized habit prior $p(\pi)$ across an arbitrary
    /// dynamic slice of candidate policies (e.g. from **C8 `BeamSearch`**) in $\mathcal{O}(K H)$ time.
    pub fn prior_for_candidates(
        &self,
        candidates: &[Policy],
    ) -> ModelResult<(Vec<Prob>, SparseVec)> {
        if candidates.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "HabitFactor::prior_for_candidates",
            });
        }
        let mut logits = Vec::with_capacity(candidates.len());
        for pi in candidates {
            logits.push(self.score_dynamic_policy(pi)?);
        }
        let dist = SparseVec::from_logits(&logits)?;
        Ok((logits, dist))
    }

    /// Updates the catalog policy habit logits $E \in \mathbb{R}^{N_\Pi}$.
    pub fn set_policy_logits(&mut self, policy_logits: Vec<Prob>) -> ModelResult<()> {
        let policy_log_probs = log_softmax("HabitFactor::set_policy_logits", &policy_logits)?;
        let policy_probs = softmax("HabitFactor::set_policy_logits", &policy_logits)?;
        let policy_distribution = SparseVec::from_dense(&policy_probs)?;
        self.policy_logits = policy_logits;
        self.policy_log_probs = policy_log_probs;
        self.policy_distribution = policy_distribution;
        Ok(())
    }

    /// Updates factorized per-action habit logits $E^{(U)} \in \mathbb{R}^{N_U}$ while preserving $N_U$.
    pub fn set_action_logits(&mut self, action_logits: Vec<Prob>) -> ModelResult<()> {
        if action_logits.len() != self.action_logits.len() {
            return Err(ModelError::DimensionMismatch {
                context: "HabitFactor::set_action_logits",
                expected: self.action_logits.len(),
                actual: action_logits.len(),
            });
        }
        self.action_log_probs = log_softmax("HabitFactor::set_action_logits", &action_logits)?;
        self.action_logits = action_logits;
        Ok(())
    }

    /// Increments the action habit logit for `action` by `delta` (for motor habit formation).
    pub fn reinforce_action_habit(&mut self, action: Action, delta: Prob) -> ModelResult<()> {
        if action >= self.action_logits.len() {
            return Err(ModelError::IndexOutOfBounds {
                context: "HabitFactor::reinforce_action_habit",
                index: action,
                bound: self.action_logits.len(),
            });
        }
        if !delta.is_finite() {
            return Err(ModelError::NonFiniteValue {
                context: "HabitFactor::reinforce_action_habit",
                index: action,
                value: delta,
            });
        }
        let mut updated = self.action_logits.clone();
        updated[action] += delta;
        if !updated[action].is_finite() {
            return Err(ModelError::NonFiniteValue {
                context: "HabitFactor::reinforce_action_habit(overflow)",
                index: action,
                value: updated[action],
            });
        }
        self.set_action_logits(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_biased_policy_and_action_habits_behave_as_specified() {
        let mut e = HabitFactor::uniform(2, 2).unwrap();
        assert!((e.distribution().prob(0) - 0.5).abs() < 1e-15);
        assert!((e.distribution().prob(1) - 0.5).abs() < 1e-15);

        // Reinforce action 1 ("right")
        e.reinforce_action_habit(1, 2.0).unwrap();
        let candidates = vec![
            Policy::new_checked(vec![0, 0], 2).unwrap(),
            Policy::new_checked(vec![1, 1], 2).unwrap(),
        ];
        let (_logits, prior) = e.prior_for_candidates(&candidates).unwrap();
        assert!(prior.prob(1) > 0.98);
        assert!(prior.prob(0) < 0.02);
    }
}
