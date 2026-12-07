//! **Factor $C$** — Phenotypic observation preferences $C_o := \ln p^*(o)$ (`paper.md` §3, §6).
//!
//! Stores raw real-valued preference logits $C \in \mathbb{R}^{N_O}$ together with both:
//! - Exact log-space normalized preferences $\ln p^*(o) = C_o - \mathrm{logsumexp}(C) \le 0$,
//!   preventing underflow in KL risk and pragmatic value even across $\pm 10^5$ logit spans, and
//! - Normalized simplex [`SparseVec`] $p^*(o) = \mathrm{softmax}(C)_o$ (`ENGINEERING.md` §3).
//!
//! Total storage is $\mathcal{O}(N_O) = \mathcal{O}(n)$.

use super::error::{ModelError, ModelResult};
use super::math::{log_softmax, softmax};
use super::sparse_vec::SparseVec;
use super::types::{Observation, Prob};

/// **Factor $C$**: phenotypic preference model over observations $p^*(o) = \mathrm{softmax}(C)_o$.
#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceFactor {
    logits: Vec<Prob>,
    log_probs: Vec<Prob>,
    distribution: SparseVec,
}

impl PreferenceFactor {
    /// Constructs **Factor $C$** from finite real preference logits $C \in \mathbb{R}^{N_O}$.
    pub fn from_logits(logits: Vec<Prob>) -> ModelResult<Self> {
        let log_probs = log_softmax("PreferenceFactor::logits", &logits)?;
        let probs = softmax("PreferenceFactor::logits", &logits)?;
        let distribution = SparseVec::from_dense(&probs)?;
        Ok(Self {
            logits,
            log_probs,
            distribution,
        })
    }

    /// Constructs flat (non-preferential / purely epistemic) preferences $C_o = 0.0$.
    pub fn uniform(n_observations: usize) -> ModelResult<Self> {
        if n_observations == 0 {
            return Err(ModelError::ZeroDimension {
                context: "PreferenceFactor::uniform",
            });
        }
        Self::from_logits(vec![0.0; n_observations])
    }

    /// Constructs a goal-seeking phenotype assigning `preferred_logit` to `goal_obs`
    /// and `background_logit` to all other observations (`verify_engine.py` `build_line_world`).
    pub fn goal_seeking(
        n_observations: usize,
        goal_obs: Observation,
        preferred_logit: Prob,
        background_logit: Prob,
    ) -> ModelResult<Self> {
        if n_observations == 0 {
            return Err(ModelError::ZeroDimension {
                context: "PreferenceFactor::goal_seeking",
            });
        }
        if goal_obs >= n_observations {
            return Err(ModelError::IndexOutOfBounds {
                context: "PreferenceFactor::goal_seeking",
                index: goal_obs,
                bound: n_observations,
            });
        }
        let mut logits = vec![background_logit; n_observations];
        logits[goal_obs] = preferred_logit;
        Self::from_logits(logits)
    }

    /// Converts a probability distribution `target_dist` into finite preference logits,
    /// flooring zero-probability observations at `floor_logit` (must be finite).
    pub fn from_distribution(target_dist: &SparseVec, floor_logit: Prob) -> ModelResult<Self> {
        if !floor_logit.is_finite() {
            return Err(ModelError::NonFiniteValue {
                context: "PreferenceFactor::floor_logit",
                index: 0,
                value: floor_logit,
            });
        }
        let mut logits = vec![floor_logit; target_dist.dimension()];
        for (o, p) in target_dist.iter() {
            logits[o] = p.ln().max(floor_logit);
        }
        Self::from_logits(logits)
    }

    /// Returns observation space cardinality $N_O$.
    #[inline]
    pub fn n_observations(&self) -> usize {
        self.logits.len()
    }

    /// Borrows the raw preference logits $C \in \mathbb{R}^{N_O}$.
    #[inline]
    pub fn logits(&self) -> &[Prob] {
        &self.logits
    }

    /// Borrows the exact normalized log-preferences $\ln p^*(o) = C_o - \mathrm{logsumexp}(C) \le 0$.
    #[inline]
    pub fn log_probs(&self) -> &[Prob] {
        &self.log_probs
    }

    /// Borrows the normalized phenotypic distribution $p^*(o) = \mathrm{softmax}(C)_o$.
    #[inline]
    pub fn distribution(&self) -> &SparseVec {
        &self.distribution
    }

    /// Queries $p^*(o)$ in $\mathcal{O}(\log N_O)$ time (`0.0` if out of bounds or underflowed).
    #[inline]
    pub fn prob(&self, obs: Observation) -> Prob {
        self.distribution.prob(obs)
    }

    /// Queries exact $\ln p^*(o)$ in $\mathcal{O}(1)$ time.
    #[inline]
    pub fn log_prob(&self, obs: Observation) -> ModelResult<Prob> {
        self.log_probs
            .get(obs)
            .copied()
            .ok_or(ModelError::IndexOutOfBounds {
                context: "PreferenceFactor::log_prob",
                index: obs,
                bound: self.logits.len(),
            })
    }

    /// Evaluates predicted observation risk $\mathrm{KL}(q(o) \| p^*(o)) \ge 0$ (`paper.md` Eq. 3)
    /// in log-space in $\mathcal{O}(\mathrm{nnz}(q(o)))$ time.
    #[inline]
    pub fn risk(&self, predicted_obs: &SparseVec) -> ModelResult<Prob> {
        predicted_obs.kl_divergence_with_log_probs(&self.log_probs)
    }

    /// Evaluates pragmatic value $\mathbb{E}_{q(o)}[\ln p^*(o)] \le 0$ (`paper.md` Theorem 4)
    /// in $\mathcal{O}(\mathrm{nnz}(q(o)))$ time.
    #[inline]
    pub fn pragmatic_value(&self, predicted_obs: &SparseVec) -> ModelResult<Prob> {
        let neg_prag = predicted_obs.cross_entropy_with_log_probs(&self.log_probs)?;
        Ok(-neg_prag)
    }

    /// Updates preference logits $C$ in-place while enforcing invariant observation cardinality $N_O$.
    pub fn set_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()> {
        if logits.len() != self.logits.len() {
            return Err(ModelError::DimensionMismatch {
                context: "PreferenceFactor::set_logits",
                expected: self.logits.len(),
                actual: logits.len(),
            });
        }
        *self = Self::from_logits(logits)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risk_equals_negative_entropy_minus_pragmatic_value_even_for_extreme_logits() {
        let c = PreferenceFactor::goal_seeking(4, 3, 1000.0, -1000.0).unwrap();
        let q_o = SparseVec::from_dense(&[0.1, 0.2, 0.3, 0.4]).unwrap();

        let risk = c.risk(&q_o).unwrap();
        let prag = c.pragmatic_value(&q_o).unwrap();
        let h = q_o.entropy();

        // Equation (4) in paper.md: risk = -H(q_o) - E_{q_o}[ln p*]
        assert!((risk - (-h - prag)).abs() < 1e-11);
        assert!(risk >= 0.0);
        assert!(prag <= 0.0);
    }
}
