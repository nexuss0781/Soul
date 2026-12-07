//! **Factor $D$** — Initial hidden-state prior $D_s := p(s_0)$ (`paper.md` §3, §4.2; `ENGINEERING.md` §3).
//!
//! Encodes the agent's prior belief $q_0 = D$ over hidden states $S = \{0, \dots, N_S - 1\}$
//! at episode onset in canonical sparse form ($\mathcal{O}(\mathrm{nnz}(D)) \le \mathcal{O}(N_S)$).

use super::error::{ModelError, ModelResult};
use super::sparse_vec::SparseVec;
use super::types::{Prob, State};

/// **Factor $D$**: sparse initial hidden-state prior $p(s_0)$.
#[derive(Clone, Debug, PartialEq)]
pub struct InitialStateFactor {
    distribution: SparseVec,
}

impl InitialStateFactor {
    /// Wraps a validated [`SparseVec`] over $S = \{0, \dots, N_S - 1\}$.
    #[inline]
    pub fn new(distribution: SparseVec) -> Self {
        Self { distribution }
    }

    /// Constructs a deterministic initial state $p(s_0) = \delta_{\mathrm{start\_state}}$ in $\mathcal{O}(1)$.
    pub fn point_mass(n_states: usize, start_state: State) -> ModelResult<Self> {
        Ok(Self::new(SparseVec::point_mass(n_states, start_state)?))
    }

    /// Constructs a uniform initial state prior $p(s_0) = 1 / N_S$.
    pub fn uniform(n_states: usize) -> ModelResult<Self> {
        Ok(Self::new(SparseVec::uniform(n_states)?))
    }

    /// Constructs **Factor $D$** from a dense probability vector summing to `1.0`.
    pub fn from_dense(probs: &[Prob]) -> ModelResult<Self> {
        Ok(Self::new(SparseVec::from_dense(probs)?))
    }

    /// Constructs **Factor $D$** from sparse `(state, prob)` pairs summing to `1.0`.
    pub fn from_pairs<I>(n_states: usize, pairs: I) -> ModelResult<Self>
    where
        I: IntoIterator<Item = (State, Prob)>,
    {
        Ok(Self::new(SparseVec::from_pairs(n_states, pairs)?))
    }

    /// Constructs **Factor $D$** via log-space stable `softmax(logits)`.
    pub fn from_logits(logits: &[Prob]) -> ModelResult<Self> {
        Ok(Self::new(SparseVec::from_logits(logits)?))
    }

    /// Returns hidden-state cardinality $N_S$.
    #[inline]
    pub fn n_states(&self) -> usize {
        self.distribution.dimension()
    }

    /// Returns the number of active support states in $D$.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.distribution.nnz()
    }

    /// Borrows the canonical sparse prior $D$ in $\mathcal{O}(1)$ time.
    #[inline]
    pub fn distribution(&self) -> &SparseVec {
        &self.distribution
    }

    /// Consumes the factor and returns the underlying [`SparseVec`].
    #[inline]
    pub fn into_distribution(self) -> SparseVec {
        self.distribution
    }

    /// Queries $p(s_0 = \mathrm{state})$ in $\mathcal{O}(\log \mathrm{nnz}(D))$ time.
    #[inline]
    pub fn prob(&self, state: State) -> Prob {
        self.distribution.prob(state)
    }

    /// Queries $\ln p(s_0 = \mathrm{state})$ (`f64::NEG_INFINITY` outside support).
    #[inline]
    pub fn log_prob(&self, state: State) -> Prob {
        self.distribution.log_prob(state)
    }

    /// Returns initial-state prior uncertainty $H(D) \ge 0$.
    #[inline]
    pub fn entropy(&self) -> Prob {
        self.distribution.entropy()
    }

    /// Replaces the initial-state prior $D$ (e.g., across episodes or belief-reset transitions)
    /// while enforcing invariant state cardinality $N_S$.
    pub fn set_distribution(&mut self, distribution: SparseVec) -> ModelResult<()> {
        if distribution.dimension() != self.n_states() {
            return Err(ModelError::DimensionMismatch {
                context: "InitialStateFactor::set_distribution",
                expected: self.n_states(),
                actual: distribution.dimension(),
            });
        }
        self.distribution = distribution;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_mass_prior_is_o1_even_on_million_state_world() {
        let mut d = InitialStateFactor::point_mass(1_000_000, 42).unwrap();
        assert_eq!(d.n_states(), 1_000_000);
        assert_eq!(d.nnz(), 1);
        assert_eq!(d.prob(42), 1.0);
        assert_eq!(d.prob(0), 0.0);
        assert_eq!(d.entropy(), 0.0);

        let wrong_dim = SparseVec::uniform(10).unwrap();
        assert_eq!(
            d.set_distribution(wrong_dim),
            Err(ModelError::DimensionMismatch {
                context: "InitialStateFactor::set_distribution",
                expected: 1_000_000,
                actual: 10,
            })
        );
    }
}
