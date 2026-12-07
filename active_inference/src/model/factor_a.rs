//! **Factor $A$** — Sparse observation likelihood $A_{os} := p(o \mid s)$ (`paper.md` §3, §4.1, §6).
//!
//! Owns the state-to-observation categorical kernel (`SparseMat` of dimension
//! $N_S \to N_O$ with bounded row-degree $d_A$) together with precomputed per-state
//! conditional entropies $H[p(o \mid s)]$ (`verify/verify_engine.py` §1 `self.HA`),
//! enabling $\mathcal{O}(\mathrm{nnz}(q))$ ambiguity evaluation, $\mathcal{O}(N_S d_A)$
//! observation prediction, and exact Variational Free Energy evaluation (Theorem 1).

use super::error::{ModelError, ModelResult};
use super::math::shannon_entropy_masses;
use super::sparse_mat::SparseMat;
use super::sparse_vec::SparseVec;
use super::types::{Observation, Prob, State};

/// Diagnostic decomposition of Variational Free Energy $\mathcal{F}(q)$ (`paper.md` Theorem 1).
///
/// Satisfies $\mathcal{F}(q) = \mathrm{KL}(q(s) \| p(s \mid o)) - \ln p(o) \ge -\ln p(o)$
/// with equality if and only if $q(s) = p(s \mid o)$.
#[derive(Clone, Debug, PartialEq)]
pub struct VfeReport {
    /// Total variational free energy $\mathcal{F}(q) = \mathbb{E}_q(\ln q(s) - \ln p(o, s))$.
    pub free_energy: Prob,
    /// Surprisal / negative log model evidence $-\ln p(o)$ (the ELBO lower bound).
    pub negative_log_evidence: Prob,
    /// Approximation gap $\mathrm{KL}(q(s) \| p(s \mid o)) \ge 0$.
    pub kl_divergence: Prob,
    /// Marginal likelihood $p(o) = \sum_s p(o \mid s)\, p(s) \in (0, 1]$.
    pub evidence: Prob,
    /// Exact Bayesian posterior $p(s \mid o)$.
    pub exact_posterior: SparseVec,
}

/// **Factor $A$**: sparse observation likelihood model $p(o \mid s)$.
#[derive(Clone, Debug, PartialEq)]
pub struct LikelihoodFactor {
    matrix: SparseMat,
    state_entropy: Vec<Prob>,
}

impl LikelihoodFactor {
    /// Wraps a validated $N_S \times N_O$ [`SparseMat`] and precomputes $H[p(o \mid s)]$
    /// for all $s \in \{0, \dots, N_S - 1\}$ in $\mathcal{O}(N_S d_A)$ time.
    pub fn new(matrix: SparseMat) -> Self {
        let state_entropy = matrix.row_entropies();
        Self {
            matrix,
            state_entropy,
        }
    }

    /// Constructs **Factor $A$** directly from sparse state rows with bounded degree $d_A$.
    pub fn from_rows(
        n_states: usize,
        n_observations: usize,
        max_degree: usize,
        rows: Vec<Vec<(Observation, Prob)>>,
    ) -> ModelResult<Self> {
        let matrix = SparseMat::new(n_states, n_observations, max_degree, rows)?;
        Ok(Self::new(matrix))
    }

    /// Constructs a uniform (maximally ambiguous) likelihood $p(o \mid s) = 1 / N_O$.
    pub fn uniform(n_states: usize, n_observations: usize) -> ModelResult<Self> {
        if n_states == 0 {
            return Err(ModelError::ZeroDimension {
                context: "LikelihoodFactor::n_states",
            });
        }
        if n_observations == 0 {
            return Err(ModelError::ZeroDimension {
                context: "LikelihoodFactor::n_observations",
            });
        }
        let inv = 1.0 / (n_observations as Prob);
        let single_row: Vec<(Observation, Prob)> = (0..n_observations).map(|o| (o, inv)).collect();
        let rows = vec![single_row; n_states];
        Self::from_rows(n_states, n_observations, n_observations, rows)
    }

    /// Borrows the underlying row-sparse likelihood kernel $A$ (`ENGINEERING.md` §3).
    #[inline]
    pub fn matrix(&self) -> &SparseMat {
        &self.matrix
    }

    /// Consumes the factor and returns the underlying [`SparseMat`].
    #[inline]
    pub fn into_matrix(self) -> SparseMat {
        self.matrix
    }

    /// Returns hidden-state cardinality $N_S$.
    #[inline]
    pub fn n_states(&self) -> usize {
        self.matrix.n_sources()
    }

    /// Returns observation cardinality $N_O$.
    #[inline]
    pub fn n_observations(&self) -> usize {
        self.matrix.n_targets()
    }

    /// Returns the bounded row-degree $d_A$.
    #[inline]
    pub fn max_degree(&self) -> usize {
        self.matrix.max_degree()
    }

    /// Returns total positive entries $\mathrm{nnz}(A) \le N_S d_A$.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Queries $p(o \mid s)$ in $\mathcal{O}(\log d_A) = \mathcal{O}(1)$ time.
    #[inline]
    pub fn prob(&self, state: State, observation: Observation) -> Prob {
        self.matrix.prob(state, observation)
    }

    /// Borrows the precomputed per-state conditional entropies $H[p(o \mid s)]$.
    #[inline]
    pub fn state_entropies(&self) -> &[Prob] {
        &self.state_entropy
    }

    /// Returns $H[p(o \mid s)]$ for a single `state` in $\mathcal{O}(1)$.
    #[inline]
    pub fn state_entropy(&self, state: State) -> ModelResult<Prob> {
        self.state_entropy
            .get(state)
            .copied()
            .ok_or(ModelError::IndexOutOfBounds {
                context: "LikelihoodFactor::state_entropy",
                index: state,
                bound: self.n_states(),
            })
    }

    /// Borrows the sparse slice of `(state, p(o | state))` pairs for `observation` in $\mathcal{O}(1)$.
    #[inline]
    pub fn states_for_observation(
        &self,
        observation: Observation,
    ) -> ModelResult<&[(State, Prob)]> {
        self.matrix.try_col(observation)
    }

    /// Predicts marginal observation distribution $q(o) = \sum_s A_{os}\, q(s)$
    /// in $\mathcal{O}(N_S d_A)$ time (`paper.md` Theorem 3).
    #[inline]
    pub fn predict_observation(&self, state_belief: &SparseVec) -> ModelResult<SparseVec> {
        self.matrix.push_forward(state_belief)
    }

    /// Evaluates expected observation ambiguity $\mathbb{E}_{q(s)}[H[p(o \mid s)]] \ge 0$
    /// in $\mathcal{O}(\mathrm{nnz}(q))$ time (`paper.md` Eq. 3).
    #[inline]
    pub fn expected_ambiguity(&self, state_belief: &SparseVec) -> ModelResult<Prob> {
        let amb = state_belief.expectation_dense(&self.state_entropy)?;
        Ok(if amb <= 0.0 { 0.0 } else { amb })
    }

    /// Evaluates epistemic value (expected information gain / mutual information)
    /// $I_q(S; O) = H[q(o)] - \mathbb{E}_{q(s)}[H[p(o \mid s)]] \ge 0$ (`paper.md` Theorem 4, Eq. 4)
    /// in $\mathcal{O}(N_S d_A)$ time.
    pub fn expected_information_gain(&self, state_belief: &SparseVec) -> ModelResult<Prob> {
        let q_o = self.predict_observation(state_belief)?;
        let h_qo = q_o.entropy();
        let amb = self.expected_ambiguity(state_belief)?;
        let ig = h_qo - amb;
        Ok(if ig <= 0.0 { 0.0 } else { ig })
    }

    /// Computes exact Bayesian posterior $p(s \mid o)$ and marginal evidence $p(o)$
    /// from `prior` $p(s)$ in $\mathcal{O}(\mathrm{nnz}(\text{prior}) + \mathrm{nnz}(\text{col}(o)))$ time.
    #[inline]
    pub fn bayesian_update(
        &self,
        prior: &SparseVec,
        observation: Observation,
    ) -> ModelResult<(SparseVec, Prob)> {
        self.matrix.bayesian_update(prior, observation)
    }

    /// Evaluates Variational Free Energy $\mathcal{F}(q)$ for approximate belief `belief_q`
    /// under `prior` $p(s)$ and `observation` $o$ (`paper.md` §4.1, **Theorem 1**).
    pub fn variational_free_energy(
        &self,
        prior: &SparseVec,
        belief_q: &SparseVec,
        observation: Observation,
    ) -> ModelResult<VfeReport> {
        if belief_q.dimension() != self.n_states() {
            return Err(ModelError::DimensionMismatch {
                context: "LikelihoodFactor::variational_free_energy(belief_q)",
                expected: self.n_states(),
                actual: belief_q.dimension(),
            });
        }
        let (exact_posterior, evidence) = self.bayesian_update(prior, observation)?;
        let negative_log_evidence = -evidence.ln();
        let kl_divergence = belief_q.kl_divergence(&exact_posterior)?;
        let free_energy = kl_divergence + negative_log_evidence;
        Ok(VfeReport {
            free_energy,
            negative_log_evidence,
            kl_divergence,
            evidence,
            exact_posterior,
        })
    }

    /// Updates a single state's observation distribution $p(\cdot \mid s)$ and refreshes
    /// `state_entropy[s]` in $\mathcal{O}(d_A)$ time (for **C7 `Learner`**).
    pub fn set_state_row(
        &mut self,
        state: State,
        entries: Vec<(Observation, Prob)>,
    ) -> ModelResult<()> {
        self.matrix.set_row(state, entries)?;
        let masses: Vec<Prob> = self.matrix.row(state).iter().map(|&(_, p)| p).collect();
        self.state_entropy[state] = shannon_entropy_masses(&masses);
        Ok(())
    }

    /// Updates a batch of state rows and refreshes only the modified state entropies
    /// in $\mathcal{O}(N_S d_A + N_O)$ time.
    pub fn set_state_rows_batch<I>(&mut self, updates: I) -> ModelResult<()>
    where
        I: IntoIterator<Item = (State, Vec<(Observation, Prob)>)>,
    {
        let collected: Vec<(State, Vec<(Observation, Prob)>)> = updates.into_iter().collect();
        let modified_states: Vec<State> = collected.iter().map(|&(s, _)| s).collect();
        self.matrix.set_rows_batch(collected)?;
        let mut scratch = Vec::with_capacity(self.max_degree());
        for s in modified_states {
            scratch.clear();
            scratch.extend(self.matrix.row(s).iter().map(|&(_, p)| p));
            self.state_entropy[s] = shannon_entropy_masses(&scratch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theorem_1_vfe_bound_matches_python_harness_section_a() {
        // Exact model from verify/verify_engine.py §A (`paper.md` §4.1)
        let a = LikelihoodFactor::from_rows(
            3,
            3,
            3,
            vec![
                vec![(0, 0.7), (1, 0.2), (2, 0.1)],
                vec![(0, 0.1), (1, 0.7), (2, 0.2)],
                vec![(0, 0.2), (1, 0.1), (2, 0.7)],
            ],
        )
        .unwrap();
        let d = SparseVec::uniform(3).unwrap();

        let (post_true, p_o) = a.bayesian_update(&d, 0).unwrap();
        let nll = -p_o.ln();
        assert!((nll - 1.098_612_288_668_109_8).abs() < 1e-12);

        let vfe_opt = a.variational_free_energy(&d, &post_true, 0).unwrap();
        assert!((vfe_opt.free_energy - nll).abs() < 1e-15);
        assert_eq!(vfe_opt.kl_divergence, 0.0);

        let q_wrong = SparseVec::from_dense(&[0.1, 0.8, 0.1]).unwrap();
        let vfe_sub = a.variational_free_energy(&d, &q_wrong, 0).unwrap();
        assert!((vfe_sub.free_energy - 2.498_259_789_050_452_5).abs() < 1e-14);
        assert!(vfe_sub.free_energy > vfe_opt.free_energy + 1.0);
    }

    #[test]
    fn expected_information_gain_distinguishes_informative_vs_ambiguous() {
        let a_inf = LikelihoodFactor::from_rows(
            2,
            2,
            2,
            vec![vec![(0, 0.95), (1, 0.05)], vec![(0, 0.05), (1, 0.95)]],
        )
        .unwrap();
        let a_amb = LikelihoodFactor::uniform(2, 2).unwrap();
        let q = SparseVec::uniform(2).unwrap();

        assert_eq!(a_amb.expected_information_gain(&q).unwrap(), 0.0);
        assert!(a_inf.expected_information_gain(&q).unwrap() > 0.45);
        assert!(a_amb.expected_ambiguity(&q).unwrap() > a_inf.expected_ambiguity(&q).unwrap());
    }
}
