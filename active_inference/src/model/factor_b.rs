//! **Factor $B$** — Sparse action-conditioned state transitions $B_{u, s s'} := p(s' \mid s, u)$
//! (`paper.md` §3, §4.2, §5, §10; `ENGINEERING.md` §3).
//!
//! Owns $N_U$ row-stochastic Markov kernels $B_0, \dots, B_{N_U - 1}$, each an
//! $N_S \times N_S$ [`SparseMat`] of bounded row-degree $\le d_B$. Total storage is
//! $\mathcal{O}(N_U N_S d_B) = \mathcal{O}(n)$ (`paper.md` Theorem 9).

use super::error::{ModelError, ModelResult};
use super::sparse_mat::SparseMat;
use super::sparse_vec::SparseVec;
use super::types::{Action, Policy, Prob, State};

/// **Factor $B$**: action-conditioned state transition tensor $p(s' \mid s, u)$.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionFactor {
    n_states: usize,
    max_degree: usize,
    kernels: Vec<SparseMat>,
}

impl TransitionFactor {
    /// Constructs **Factor $B$** from one $N_S \times N_S$ [`SparseMat`] per action $u \in 0..N_U$.
    pub fn new(kernels: Vec<SparseMat>) -> ModelResult<Self> {
        if kernels.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "TransitionFactor::n_actions",
            });
        }
        let n_states = kernels[0].n_sources();
        let mut max_degree = 1usize;
        for (u, k) in kernels.iter().enumerate() {
            if k.n_sources() != n_states {
                return Err(ModelError::DimensionMismatch {
                    context: "TransitionFactor::kernel_n_sources",
                    expected: n_states,
                    actual: k.n_sources(),
                });
            }
            if k.n_targets() != n_states {
                return Err(ModelError::DimensionMismatch {
                    context: "TransitionFactor::kernel_n_targets",
                    expected: n_states,
                    actual: k.n_targets(),
                });
            }
            let _ = u;
            max_degree = max_degree.max(k.max_degree());
        }
        Ok(Self {
            n_states,
            max_degree,
            kernels,
        })
    }

    /// Constructs **Factor $B$** directly from per-action sparse row tables with bounded degree $d_B$.
    pub fn from_action_rows(
        n_states: usize,
        max_degree: usize,
        action_rows: Vec<Vec<Vec<(State, Prob)>>>,
    ) -> ModelResult<Self> {
        if action_rows.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "TransitionFactor::n_actions",
            });
        }
        let mut kernels = Vec::with_capacity(action_rows.len());
        for rows in action_rows {
            kernels.push(SparseMat::new(n_states, n_states, max_degree, rows)?);
        }
        Self::new(kernels)
    }

    /// Constructs $N_U$ identity state-preserving transitions $p(s' \mid s, u) = \delta_{s, s'}$.
    pub fn stationary_identity(n_states: usize, n_actions: usize) -> ModelResult<Self> {
        if n_actions == 0 {
            return Err(ModelError::ZeroDimension {
                context: "TransitionFactor::n_actions",
            });
        }
        let id = SparseMat::identity(n_states)?;
        Ok(Self {
            n_states,
            max_degree: 1,
            kernels: vec![id; n_actions],
        })
    }

    /// Returns hidden-state cardinality $N_S$.
    #[inline]
    pub fn n_states(&self) -> usize {
        self.n_states
    }

    /// Returns action cardinality $N_U$.
    #[inline]
    pub fn n_actions(&self) -> usize {
        self.kernels.len()
    }

    /// Returns the bounded transition row-degree $d_B = \max_u d(B_u)$.
    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree
    }

    /// Returns $\mathrm{nnz}(B) = \sum_{u=0}^{N_U - 1} \mathrm{nnz}(B_u)$ (`paper.md` §3, §I).
    pub fn total_nnz(&self) -> usize {
        self.kernels.iter().map(SparseMat::nnz).sum()
    }

    /// Borrows all $N_U$ transition kernels.
    #[inline]
    pub fn kernels(&self) -> &[SparseMat] {
        &self.kernels
    }

    /// Borrows the transition kernel $B_u$ for action `u` in $\mathcal{O}(1)$ (`ENGINEERING.md` §3).
    ///
    /// # Panics
    ///
    /// Panics if `u >= self.n_actions()`. Use [`Self::try_kernel`] for fallible access.
    #[inline]
    pub fn kernel(&self, u: Action) -> &SparseMat {
        &self.kernels[u]
    }

    /// Fallible access to transition kernel $B_u$.
    #[inline]
    pub fn try_kernel(&self, u: Action) -> ModelResult<&SparseMat> {
        self.kernels.get(u).ok_or(ModelError::IndexOutOfBounds {
            context: "TransitionFactor::try_kernel",
            index: u,
            bound: self.kernels.len(),
        })
    }

    /// Queries $p(s' \mid s, u)$ in $\mathcal{O}(\log d_B) = \mathcal{O}(1)$ time (`0.0` if out of bounds).
    #[inline]
    pub fn prob(&self, action: Action, source: State, target: State) -> Prob {
        match self.kernels.get(action) {
            Some(k) => k.prob(source, target),
            None => 0.0,
        }
    }

    /// One-step predictive state propagation $q'(s') = \sum_s p(s' \mid s, u)\, q(s)$
    /// in $\mathcal{O}(N_S d_B)$ time (`paper.md` Eq. 1 & Eq. 2).
    #[inline]
    pub fn predict_step(&self, belief: &SparseVec, action: Action) -> ModelResult<SparseVec> {
        let kernel = self.try_kernel(action)?;
        kernel.push_forward(belief)
    }

    /// Multi-step policy roll-out returning $[q_1(s_1 \mid \pi), \dots, q_H(s_H \mid \pi)]$
    /// in $\mathcal{O}(H N_S d_B)$ time (`paper.md` §5, **Theorem 3**).
    pub fn rollout(
        &self,
        initial_belief: &SparseVec,
        policy: &Policy,
    ) -> ModelResult<Vec<SparseVec>> {
        if initial_belief.dimension() != self.n_states {
            return Err(ModelError::DimensionMismatch {
                context: "TransitionFactor::rollout",
                expected: self.n_states,
                actual: initial_belief.dimension(),
            });
        }
        policy.validate(self.n_actions())?;
        let mut marginals = Vec::with_capacity(policy.horizon());
        let mut current = self.predict_step(initial_belief, policy.steps()[0])?;
        marginals.push(current.clone());
        for &action in &policy.steps()[1..] {
            current = self.predict_step(&current, action)?;
            marginals.push(current.clone());
        }
        Ok(marginals)
    }

    /// Updates a single row $p(\cdot \mid s, u)$ in $\mathcal{O}(d_B)$ time (for **C7 `Learner`**).
    pub fn set_transition_row(
        &mut self,
        action: Action,
        source: State,
        entries: Vec<(State, Prob)>,
    ) -> ModelResult<()> {
        let n_actions = self.kernels.len();
        let kernel = self
            .kernels
            .get_mut(action)
            .ok_or(ModelError::IndexOutOfBounds {
                context: "TransitionFactor::set_transition_row",
                index: action,
                bound: n_actions,
            })?;
        kernel.set_row(source, entries)
    }

    /// Updates a batch of rows for `action` in $\mathcal{O}(N_S d_B)$ time.
    pub fn set_transition_rows_batch<I>(&mut self, action: Action, updates: I) -> ModelResult<()>
    where
        I: IntoIterator<Item = (State, Vec<(State, Prob)>)>,
    {
        let n_actions = self.kernels.len();
        let kernel = self
            .kernels
            .get_mut(action)
            .ok_or(ModelError::IndexOutOfBounds {
                context: "TransitionFactor::set_transition_rows_batch",
                index: action,
                bound: n_actions,
            })?;
        kernel.set_rows_batch(updates)
    }

    /// Replaces the entire transition kernel $B_u$ after checking $N_S \times N_S$ dimensions.
    pub fn set_action_kernel(&mut self, action: Action, kernel: SparseMat) -> ModelResult<()> {
        if action >= self.kernels.len() {
            return Err(ModelError::IndexOutOfBounds {
                context: "TransitionFactor::set_action_kernel",
                index: action,
                bound: self.kernels.len(),
            });
        }
        if kernel.n_sources() != self.n_states || kernel.n_targets() != self.n_states {
            return Err(ModelError::DimensionMismatch {
                context: "TransitionFactor::set_action_kernel",
                expected: self.n_states,
                actual: kernel.n_targets(),
            });
        }
        self.kernels[action] = kernel;
        self.max_degree = self
            .kernels
            .iter()
            .map(SparseMat::max_degree)
            .max()
            .unwrap_or(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamped_line_world_rollout_and_nnz_match_spec() {
        let n_s = 6usize;
        let left_rows: Vec<Vec<(usize, Prob)>> =
            (0..n_s).map(|s| vec![(s.saturating_sub(1), 1.0)]).collect();
        let right_rows: Vec<Vec<(usize, Prob)>> = (0..n_s)
            .map(|s| vec![((s + 1).min(n_s - 1), 1.0)])
            .collect();

        let b = TransitionFactor::from_action_rows(n_s, 1, vec![left_rows, right_rows]).unwrap();
        assert_eq!(b.n_states(), 6);
        assert_eq!(b.n_actions(), 2);
        assert_eq!(b.total_nnz(), 12);

        let q0 = SparseVec::point_mass(n_s, 0).unwrap();
        let policy = Policy::new_checked(vec![1, 1, 1, 0], 2).unwrap();
        let marginals = b.rollout(&q0, &policy).unwrap();
        assert_eq!(marginals.len(), 4);
        assert_eq!(marginals[0].argmax(), (1, 1.0));
        assert_eq!(marginals[1].argmax(), (2, 1.0));
        assert_eq!(marginals[2].argmax(), (3, 1.0));
        assert_eq!(marginals[3].argmax(), (2, 1.0));
    }
}
