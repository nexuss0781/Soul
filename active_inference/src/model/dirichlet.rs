//! Sparse Dirichlet concentration priors for categorical factors $A$ and $B$
//! (`paper.md` §9, Equation 8, **Theorem 8**).
//!
//! Stores positive Dirichlet pseudocounts $\alpha_{s, t} > 0$ exclusively over a
//! bounded-degree row support ($\le d$), preserving $\mathcal{O}(N_S d) = \mathcal{O}(n)$
//! space and time per conjugate update (**Theorem 9**).

use super::error::{ModelError, ModelResult};
use super::math::compensated_sum;
use super::sparse_mat::SparseMat;
use super::sparse_vec::SparseVec;
use super::types::Prob;

/// Evaluates the digamma function $\psi(x) = \frac{d}{dx} \ln \Gamma(x)$ for $x > 0$
/// to $< 10^{-15}$ relative error via recurrence + 7th-order Bernoulli asymptotic expansion.
pub fn digamma(mut x: Prob) -> ModelResult<Prob> {
    if !x.is_finite() || x <= 0.0 {
        return Err(ModelError::InvalidConcentration {
            context: "digamma",
            row: 0,
            target: 0,
            value: x,
        });
    }
    let mut result = 0.0;
    while x < 12.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Asymptotic expansion: ln(x) - 1/(2x) - sum_{k=1..6} B_{2k} / (2k * x^{2k})
    // = ln(x) - 1/(2x) - x^{-2} * (1/12 - x^{-2} * (1/120 - x^{-2} * (1/252 - x^{-2} * (1/240 - x^{-2} * (1/132 - x^{-2} * (691/32760))))))
    let poly = (1.0 / 12.0)
        - inv2
            * ((1.0 / 120.0)
                - inv2
                    * ((1.0 / 252.0)
                        - inv2
                            * ((1.0 / 240.0)
                                - inv2 * ((1.0 / 132.0) - inv2 * (691.0 / 32_760.0)))));
    Ok(result + x.ln() - 0.5 * inv - inv2 * poly)
}

/// Row-sparse Dirichlet concentration matrix $\alpha$ over $N_{\text{src}} \times N_{\text{dst}}$
/// with bounded row-degree $\le d$.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseDirichlet {
    n_sources: usize,
    n_targets: usize,
    max_degree: usize,
    rows: Vec<Vec<(usize, Prob)>>,
}

impl SparseDirichlet {
    /// Constructs a validated [`SparseDirichlet`] from sorted/unsorted `(target, alpha)` rows.
    ///
    /// Every row must be non-empty, satisfy `degree <= max_degree`, and contain strictly
    /// positive finite concentrations $\alpha_{s, t} > 0$.
    pub fn new(
        n_sources: usize,
        n_targets: usize,
        max_degree: usize,
        rows: Vec<Vec<(usize, Prob)>>,
    ) -> ModelResult<Self> {
        if n_sources == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseDirichlet::n_sources",
            });
        }
        if n_targets == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseDirichlet::n_targets",
            });
        }
        if max_degree == 0 {
            return Err(ModelError::InvalidMaxDegree {
                context: "SparseDirichlet::max_degree",
                max_degree,
            });
        }
        if rows.len() != n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::rows",
                expected: n_sources,
                actual: rows.len(),
            });
        }

        let mut canonical = Vec::with_capacity(n_sources);
        for (r_idx, mut raw) in rows.into_iter().enumerate() {
            if raw.is_empty() {
                return Err(ModelError::ZeroMass {
                    context: "SparseDirichlet::empty_row",
                });
            }
            for &(target, alpha) in &raw {
                if target >= n_targets {
                    return Err(ModelError::IndexOutOfBounds {
                        context: "SparseDirichlet::target",
                        index: target,
                        bound: n_targets,
                    });
                }
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(ModelError::InvalidConcentration {
                        context: "SparseDirichlet",
                        row: r_idx,
                        target,
                        value: alpha,
                    });
                }
            }
            raw.sort_unstable_by_key(|&(t, _)| t);
            let mut merged: Vec<(usize, Prob)> = Vec::with_capacity(raw.len());
            for (t, a) in raw {
                if let Some(last) = merged.last_mut()
                    && last.0 == t
                {
                    last.1 += a;
                } else {
                    merged.push((t, a));
                }
            }
            if merged.len() > max_degree {
                return Err(ModelError::DegreeBoundExceeded {
                    context: "SparseDirichlet",
                    row: r_idx,
                    degree: merged.len(),
                    max_degree,
                });
            }
            canonical.push(merged);
        }

        Ok(Self {
            n_sources,
            n_targets,
            max_degree,
            rows: canonical,
        })
    }

    /// Initializes concentrations proportional to an existing [`SparseMat`]:
    /// $\alpha_{s, t} = \text{prior\_scale} \cdot p(t \mid s)$ on its sparse support.
    pub fn from_template(template: &SparseMat, prior_scale: Prob) -> ModelResult<Self> {
        if !prior_scale.is_finite() || prior_scale <= 0.0 {
            return Err(ModelError::InvalidConcentration {
                context: "SparseDirichlet::from_template",
                row: 0,
                target: 0,
                value: prior_scale,
            });
        }
        let rows = template
            .rows()
            .iter()
            .map(|r| r.iter().map(|&(t, p)| (t, prior_scale * p)).collect())
            .collect();
        Self::new(
            template.n_sources(),
            template.n_targets(),
            template.max_degree(),
            rows,
        )
    }

    /// Initializes uniform concentrations $\alpha_{s, t} = \alpha_0$ on the sparse support of `template`.
    pub fn uniform_on_support(template: &SparseMat, alpha0: Prob) -> ModelResult<Self> {
        if !alpha0.is_finite() || alpha0 <= 0.0 {
            return Err(ModelError::InvalidConcentration {
                context: "SparseDirichlet::uniform_on_support",
                row: 0,
                target: 0,
                value: alpha0,
            });
        }
        let rows = template
            .rows()
            .iter()
            .map(|r| r.iter().map(|&(t, _)| (t, alpha0)).collect())
            .collect();
        Self::new(
            template.n_sources(),
            template.n_targets(),
            template.max_degree(),
            rows,
        )
    }

    /// Initializes flat symmetric Dirichlet priors $\alpha_{s, t} = \alpha_0$ across all
    /// `0..n_targets` (`max_degree = n_targets`, matching `verify_engine.py` §7).
    pub fn uniform_full(n_sources: usize, n_targets: usize, alpha0: Prob) -> ModelResult<Self> {
        if n_sources == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseDirichlet::n_sources",
            });
        }
        if n_targets == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseDirichlet::n_targets",
            });
        }
        if !alpha0.is_finite() || alpha0 <= 0.0 {
            return Err(ModelError::InvalidConcentration {
                context: "SparseDirichlet::uniform_full",
                row: 0,
                target: 0,
                value: alpha0,
            });
        }
        let single_row: Vec<(usize, Prob)> = (0..n_targets).map(|t| (t, alpha0)).collect();
        Self::new(n_sources, n_targets, n_targets, vec![single_row; n_sources])
    }

    /// Returns source cardinality $N_{\text{src}}$.
    #[inline]
    pub fn n_sources(&self) -> usize {
        self.n_sources
    }

    /// Returns target cardinality $N_{\text{dst}}$.
    #[inline]
    pub fn n_targets(&self) -> usize {
        self.n_targets
    }

    /// Returns bounded row-degree $d$.
    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree
    }

    /// Returns total stored positive concentration parameters (`nnz <= N_src * d`).
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// Borrows the concentration entries `(target, alpha)` for `source`.
    pub fn try_row(&self, source: usize) -> ModelResult<&[(usize, Prob)]> {
        self.rows
            .get(source)
            .map(Vec::as_slice)
            .ok_or(ModelError::IndexOutOfBounds {
                context: "SparseDirichlet::try_row",
                index: source,
                bound: self.n_sources,
            })
    }

    /// Computes total concentration $\alpha_{s, 0} = \sum_t \alpha_{s, t}$ for `source`.
    pub fn row_concentration_sum(&self, source: usize) -> ModelResult<Prob> {
        let row = self.try_row(source)?;
        let vals: Vec<Prob> = row.iter().map(|&(_, a)| a).collect();
        Ok(compensated_sum(&vals))
    }

    /// Computes expected log-probabilities $\mathbb{E}_{\mathrm{Dir}(\alpha_s)}[\ln \theta_{s, t}]
    /// = \psi(\alpha_{s, t}) - \psi(\alpha_{s, 0})$ on the support of `source`.
    pub fn expected_log_probs_row(&self, source: usize) -> ModelResult<Vec<(usize, Prob)>> {
        let row = self.try_row(source)?;
        let sum = self.row_concentration_sum(source)?;
        let psi_sum = digamma(sum)?;
        let mut out = Vec::with_capacity(row.len());
        for &(target, alpha) in row {
            out.push((target, digamma(alpha)? - psi_sum));
        }
        Ok(out)
    }

    /// Computes the normalized posterior-predictive categorical row
    /// $p(t \mid s) = \alpha_{s, t} / \sum_{t'} \alpha_{s, t'}$ in $\mathcal{O}(d)$ time.
    pub fn normalized_row(&self, source: usize) -> ModelResult<Vec<(usize, Prob)>> {
        let row = self.try_row(source)?;
        let vals: Vec<Prob> = row.iter().map(|&(_, a)| a).collect();
        let sum = compensated_sum(&vals);
        Ok(row.iter().map(|&(t, a)| (t, a / sum)).collect())
    }

    /// Materializes the full normalized [`SparseMat`] in $\mathcal{O}(N_{\text{src}} d)$ time.
    pub fn to_sparse_mat(&self) -> ModelResult<SparseMat> {
        let mut norm_rows = Vec::with_capacity(self.n_sources);
        for s in 0..self.n_sources {
            norm_rows.push(self.normalized_row(s)?);
        }
        SparseMat::new(self.n_sources, self.n_targets, self.max_degree, norm_rows)
    }

    /// Conjugate Dirichlet update for **Factor $A$** (`paper.md` Eq. 8):
    ///
    /// $$\alpha_{s, o} \leftarrow \alpha_{s, o} + \eta\, q(s)\, \delta_{o, \text{obs}}$$
    ///
    /// across $s \in \mathrm{supp}(q)$ on the bounded-degree support of row $s$.
    /// Returns the ascending list of modified row indices for $\mathcal{O}(\mathrm{nnz}(q) d)$ refresh.
    pub fn accumulate_point_target(
        &mut self,
        source_belief: &SparseVec,
        observed_target: usize,
        learning_rate: Prob,
    ) -> ModelResult<Vec<usize>> {
        if source_belief.dimension() != self.n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::accumulate_point_target",
                expected: self.n_sources,
                actual: source_belief.dimension(),
            });
        }
        if observed_target >= self.n_targets {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseDirichlet::accumulate_point_target",
                index: observed_target,
                bound: self.n_targets,
            });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(ModelError::NonFiniteValue {
                context: "SparseDirichlet::learning_rate",
                index: 0,
                value: learning_rate,
            });
        }

        let mut modified = Vec::new();
        for (s, qs) in source_belief.iter() {
            let delta = learning_rate * qs;
            if delta <= 0.0 {
                continue;
            }
            let row = &mut self.rows[s];
            match row.binary_search_by_key(&observed_target, |&(t, _)| t) {
                Ok(pos) => {
                    row[pos].1 += delta;
                    modified.push(s);
                }
                Err(insert_pos) if row.len() < self.max_degree => {
                    row.insert(insert_pos, (observed_target, delta));
                    modified.push(s);
                }
                Err(_) => {
                    // Row is already saturated at max_degree; preserve sparsity topology invariant.
                }
            }
        }
        Ok(modified)
    }

    /// Conjugate Dirichlet update for **Factor $B_u$** (`paper.md` §9):
    ///
    /// $$\alpha_{u, s, s'} \leftarrow \alpha_{u, s, s'} + \eta\, q_{t-1}(s)\, q_t(s')$$
    ///
    /// on the bounded-degree transition support in $\mathcal{O}(\mathrm{nnz}(q_{t-1}) d)$ time.
    /// Returns the ascending list of modified source-state rows.
    pub fn accumulate_transition(
        &mut self,
        prev_belief: &SparseVec,
        next_belief: &SparseVec,
        learning_rate: Prob,
    ) -> ModelResult<Vec<usize>> {
        if prev_belief.dimension() != self.n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::accumulate_transition(prev)",
                expected: self.n_sources,
                actual: prev_belief.dimension(),
            });
        }
        if next_belief.dimension() != self.n_targets {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::accumulate_transition(next)",
                expected: self.n_targets,
                actual: next_belief.dimension(),
            });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(ModelError::NonFiniteValue {
                context: "SparseDirichlet::learning_rate",
                index: 0,
                value: learning_rate,
            });
        }

        let mut modified = Vec::new();
        for (s, q_prev) in prev_belief.iter() {
            let row = &mut self.rows[s];
            let mut row_changed = false;
            for entry in row.iter_mut() {
                let q_next = next_belief.prob(entry.0);
                if q_next > 0.0 {
                    entry.1 += learning_rate * q_prev * q_next;
                    row_changed = true;
                }
            }
            if row_changed {
                modified.push(s);
            }
        }
        Ok(modified)
    }

    /// Like [`Self::accumulate_transition`], but reads the next-state belief from a dense
    /// zero-filled `next_lookup[t] = q_next(t)` slice (O(1) per row entry) instead of
    /// binary-searching the sparse belief: $\mathcal{O}(\mathrm{nnz}(q_{t-1})\,d)$ time,
    /// no $\log$ factor — the Theorem 9 learning-row budget (`paper.md` §10).
    ///
    /// # Errors
    ///
    /// [`ModelError::DimensionMismatch`] if `prev_belief` / `next_lookup` disagree with the
    /// factor's source/target cardinality; [`ModelError::NonFiniteValue`] for an invalid
    /// learning rate.
    pub fn accumulate_transition_dense(
        &mut self,
        prev_belief: &SparseVec,
        next_lookup: &[Prob],
        learning_rate: Prob,
    ) -> ModelResult<Vec<usize>> {
        if prev_belief.dimension() != self.n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::accumulate_transition_dense(prev)",
                expected: self.n_sources,
                actual: prev_belief.dimension(),
            });
        }
        if next_lookup.len() != self.n_targets {
            return Err(ModelError::DimensionMismatch {
                context: "SparseDirichlet::accumulate_transition_dense(next_lookup)",
                expected: self.n_targets,
                actual: next_lookup.len(),
            });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(ModelError::NonFiniteValue {
                context: "SparseDirichlet::learning_rate",
                index: 0,
                value: learning_rate,
            });
        }

        let mut modified = Vec::new();
        for (s, q_prev) in prev_belief.iter() {
            let row = &mut self.rows[s];
            let mut row_changed = false;
            for entry in row.iter_mut() {
                let q_next = next_lookup[entry.0];
                if q_next > 0.0 {
                    entry.1 += learning_rate * q_prev * q_next;
                    row_changed = true;
                }
            }
            if row_changed {
                modified.push(s);
            }
        }
        Ok(modified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theorem_8_monotone_likelihood_ascent_matches_python_section_g() {
        // Exact numerical check of verify/verify_engine.py §G (`paper.md` §9):
        // 5 states, flat uniform initial A, observe (s, o = s) for [3, 1, 4, 0, 2].
        // Log-likelihood must rise from 5 * ln(1/5) = -8.04718956 to 5 * ln(2/6) = -5.49306144!
        let mut alpha_a = SparseDirichlet::uniform_full(5, 5, 1.0).unwrap();
        let a_before = alpha_a.to_sparse_mat().unwrap();

        let trues = [3usize, 1, 4, 0, 2];
        let ll_before: f64 = trues.iter().map(|&s| a_before.prob(s, s).ln()).sum();
        assert!((ll_before - (-8.047_189_562_170_502)).abs() < 1e-13);

        for &s in &trues {
            let belief = SparseVec::point_mass(5, s).unwrap();
            alpha_a.accumulate_point_target(&belief, s, 1.0).unwrap();
        }
        let a_after = alpha_a.to_sparse_mat().unwrap();
        let ll_after: f64 = trues.iter().map(|&s| a_after.prob(s, s).ln()).sum();
        assert!((ll_after - (-5.493_061_443_340_549)).abs() < 1e-13);
        assert!(ll_after > ll_before);
    }

    #[test]
    fn digamma_matches_euler_mascheroni_identities() {
        // psi(1) = -gamma_euler = -0.5772156649015329
        let psi_1 = digamma(1.0).unwrap();
        assert!((psi_1 - (-0.577_215_664_901_532_9)).abs() < 1e-15);
        // psi(2) = 1 - gamma_euler
        let psi_2 = digamma(2.0).unwrap();
        assert!((psi_2 - (1.0 - 0.577_215_664_901_532_9)).abs() < 1e-15);
    }
}
