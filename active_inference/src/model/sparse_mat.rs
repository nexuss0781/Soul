//! Bounded-degree row-stochastic Markov kernel [`SparseMat`] (`ENGINEERING.md` §2, `paper.md` §3).
//!
//! Models a conditional categorical distribution $p(\text{target} \mid \text{source})$
//! from finite domain $\{0, \dots, N_{\text{src}} - 1\}$ to finite codomain
//! $\{0, \dots, N_{\text{dst}} - 1\}$, where every row has at most `max_degree` ($d$)
//! non-zero entries (`paper.md` §2, §10).
//!
//! Internally maintains both:
//! - Canonical sorted row lists `rows[source]` for $\mathcal{O}(1)$ forward row access, and
//! - Contiguous compressed-sparse-column (CSC) transpose slices `col(target)` for
//!   $\mathcal{O}(1)$ inverse conditioning without $\mathcal{O}(n^2)$ memory.

use std::cmp::Ordering;

use super::error::{ModelError, ModelResult};
use super::math::{
    DEFAULT_SIMPLEX_TOLERANCE, IDEMPOTENT_SIMPLEX_BAND, compensated_sum, shannon_entropy_masses,
};
use super::sparse_vec::SparseVec;
use super::types::Prob;

/// Row-sparse conditional distribution $p(\text{target} \mid \text{source})$ with
/// bounded row-degree $\le d$.
///
/// Used by **C1 `GenerativeModel`** for both:
/// - **Factor $A$**: observation likelihood $p(o \mid s)$ (`n_sources = N_S`, `n_targets = N_O`),
/// - **Factor $B_u$**: state transition $p(s' \mid s, u)$ (`n_sources = N_S`, `n_targets = N_S`).
#[derive(Clone, Debug)]
pub struct SparseMat {
    n_sources: usize,
    n_targets: usize,
    max_degree: usize,
    nnz: usize,
    rows: Vec<Vec<(usize, Prob)>>,
    col_offsets: Vec<usize>,
    col_entries: Vec<(usize, Prob)>,
}

impl PartialEq for SparseMat {
    fn eq(&self, other: &Self) -> bool {
        self.n_sources == other.n_sources
            && self.n_targets == other.n_targets
            && self.max_degree == other.max_degree
            && self.nnz == other.nnz
            && self.rows == other.rows
    }
}

impl SparseMat {
    /// Constructs a validated [`SparseMat`] with explicit `max_degree` bound $d \ge 1$.
    ///
    /// Each row in `rows` is canonicalized (sorted by `target`, duplicate targets merged,
    /// exact zeros pruned), checked against `degree <= max_degree`, verified to sum to `1.0`
    /// within [`DEFAULT_SIMPLEX_TOLERANCE`], and normalized to machine precision.
    pub fn new(
        n_sources: usize,
        n_targets: usize,
        max_degree: usize,
        rows: Vec<Vec<(usize, Prob)>>,
    ) -> ModelResult<Self> {
        Self::with_tolerance(
            n_sources,
            n_targets,
            max_degree,
            rows,
            DEFAULT_SIMPLEX_TOLERANCE,
        )
    }

    /// Constructs a [`SparseMat`] inferring `max_degree` as the maximum canonical row degree ($\ge 1$).
    pub fn from_rows(
        n_sources: usize,
        n_targets: usize,
        rows: Vec<Vec<(usize, Prob)>>,
    ) -> ModelResult<Self> {
        if n_sources == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseMat::n_sources",
            });
        }
        if n_targets == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseMat::n_targets",
            });
        }
        if rows.len() != n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseMat::rows",
                expected: n_sources,
                actual: rows.len(),
            });
        }
        let mut canonical_rows = Vec::with_capacity(n_sources);
        let mut observed_max = 1usize;
        let mut nnz = 0usize;
        for (r_idx, raw_row) in rows.into_iter().enumerate() {
            let row = Self::canonicalize_row(
                "SparseMat::from_rows",
                r_idx,
                n_targets,
                n_targets,
                raw_row,
                DEFAULT_SIMPLEX_TOLERANCE,
            )?;
            observed_max = observed_max.max(row.len());
            nnz += row.len();
            canonical_rows.push(row);
        }
        let (col_offsets, col_entries) = Self::build_csc(n_targets, nnz, &canonical_rows);
        Ok(Self {
            n_sources,
            n_targets,
            max_degree: observed_max,
            nnz,
            rows: canonical_rows,
            col_offsets,
            col_entries,
        })
    }

    /// Constructs a [`SparseMat`] with explicit `max_degree` and simplex `tolerance`.
    pub fn with_tolerance(
        n_sources: usize,
        n_targets: usize,
        max_degree: usize,
        rows: Vec<Vec<(usize, Prob)>>,
        tolerance: Prob,
    ) -> ModelResult<Self> {
        if n_sources == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseMat::n_sources",
            });
        }
        if n_targets == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseMat::n_targets",
            });
        }
        if max_degree == 0 {
            return Err(ModelError::InvalidMaxDegree {
                context: "SparseMat::max_degree",
                max_degree,
            });
        }
        if rows.len() != n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseMat::rows",
                expected: n_sources,
                actual: rows.len(),
            });
        }
        let mut canonical_rows = Vec::with_capacity(n_sources);
        let mut nnz = 0usize;
        for (r_idx, raw_row) in rows.into_iter().enumerate() {
            let row = Self::canonicalize_row(
                "SparseMat",
                r_idx,
                n_targets,
                max_degree,
                raw_row,
                tolerance,
            )?;
            nnz += row.len();
            canonical_rows.push(row);
        }
        let (col_offsets, col_entries) = Self::build_csc(n_targets, nnz, &canonical_rows);
        Ok(Self {
            n_sources,
            n_targets,
            max_degree,
            nnz,
            rows: canonical_rows,
            col_offsets,
            col_entries,
        })
    }

    /// Constructs an identity kernel $p(s' \mid s) = \delta_{s, s'}$ of size `n x n` (`max_degree = 1`).
    pub fn identity(n: usize) -> ModelResult<Self> {
        if n == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseMat::identity",
            });
        }
        let rows = (0..n).map(|s| vec![(s, 1.0)]).collect();
        Self::new(n, n, 1, rows)
    }

    fn canonicalize_row(
        context: &'static str,
        row_idx: usize,
        n_targets: usize,
        max_degree: usize,
        raw_row: Vec<(usize, Prob)>,
        tolerance: Prob,
    ) -> ModelResult<Vec<(usize, Prob)>> {
        let mut positive = Vec::with_capacity(raw_row.len());
        for (target, prob) in raw_row {
            if target >= n_targets {
                return Err(ModelError::IndexOutOfBounds {
                    context,
                    index: target,
                    bound: n_targets,
                });
            }
            if !prob.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context,
                    index: row_idx,
                    value: prob,
                });
            }
            if prob < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context,
                    index: target,
                    value: prob,
                });
            }
            if prob > 0.0 {
                positive.push((target, prob));
            }
        }
        if positive.is_empty() {
            return Err(ModelError::SimplexViolation {
                context,
                sum: 0.0,
                tolerance,
            });
        }
        positive.sort_unstable_by_key(|&(t, _)| t);
        let mut merged: Vec<(usize, Prob)> = Vec::with_capacity(positive.len());
        for (t, p) in positive {
            if let Some(last) = merged.last_mut()
                && last.0 == t
            {
                last.1 += p;
            } else {
                merged.push((t, p));
            }
        }
        if merged.len() > max_degree {
            return Err(ModelError::DegreeBoundExceeded {
                context,
                row: row_idx,
                degree: merged.len(),
                max_degree,
            });
        }
        let masses: Vec<Prob> = merged.iter().map(|&(_, p)| p).collect();
        let sum = compensated_sum(&masses);
        if !sum.is_finite() || (sum - 1.0).abs() > tolerance {
            return Err(ModelError::SimplexViolation {
                context,
                sum,
                tolerance,
            });
        }
        if (sum - 1.0).abs() > IDEMPOTENT_SIMPLEX_BAND {
            for entry in &mut merged {
                entry.1 /= sum;
            }
        }
        Ok(merged)
    }

    fn build_csc(
        n_targets: usize,
        nnz: usize,
        rows: &[Vec<(usize, Prob)>],
    ) -> (Vec<usize>, Vec<(usize, Prob)>) {
        let mut counts = vec![0usize; n_targets];
        for row in rows {
            for &(target, _) in row {
                counts[target] += 1;
            }
        }
        let mut col_offsets = Vec::with_capacity(n_targets + 1);
        col_offsets.push(0);
        let mut running = 0usize;
        for &c in &counts {
            running += c;
            col_offsets.push(running);
        }
        debug_assert_eq!(running, nnz);

        let mut cursors = col_offsets[..n_targets].to_vec();
        let mut col_entries = vec![(0usize, 0.0); nnz];
        for (source, row) in rows.iter().enumerate() {
            for &(target, prob) in row {
                let pos = cursors[target];
                col_entries[pos] = (source, prob);
                cursors[target] = pos + 1;
            }
        }
        (col_offsets, col_entries)
    }

    /// Returns the number of source rows $N_{\text{src}}$.
    #[inline]
    pub fn n_sources(&self) -> usize {
        self.n_sources
    }

    /// Returns the number of target columns $N_{\text{dst}}$.
    #[inline]
    pub fn n_targets(&self) -> usize {
        self.n_targets
    }

    /// Returns the declared bounded row-degree $d$ (`every row has len <= max_degree`).
    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree
    }

    /// Returns the empirical maximum row degree across all rows (`<= max_degree`).
    pub fn observed_max_degree(&self) -> usize {
        self.rows.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Returns the total number of positive stored entries $\mathrm{nnz} \le N_{\text{src}} \cdot d$.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Borrows all row-sparse adjacency lists (`ENGINEERING.md` §2).
    #[inline]
    pub fn rows(&self) -> &[Vec<(usize, Prob)>] {
        &self.rows
    }

    /// Borrows the sorted `(target, prob)` entries for `source` in $\mathcal{O}(1)$.
    ///
    /// # Panics
    ///
    /// Panics if `source >= self.n_sources()`. Use [`Self::try_row`] for fallible access.
    #[inline]
    pub fn row(&self, source: usize) -> &[(usize, Prob)] {
        &self.rows[source]
    }

    /// Fallible row access returning [`ModelError::IndexOutOfBounds`] if `source >= n_sources`.
    #[inline]
    pub fn try_row(&self, source: usize) -> ModelResult<&[(usize, Prob)]> {
        self.rows
            .get(source)
            .map(Vec::as_slice)
            .ok_or(ModelError::IndexOutOfBounds {
                context: "SparseMat::try_row",
                index: source,
                bound: self.n_sources,
            })
    }

    /// Borrows the sorted `(source, prob)` entries with positive probability of emitting `target`
    /// in $\mathcal{O}(1)$ via the precomputed CSC transpose.
    ///
    /// # Panics
    ///
    /// Panics if `target >= self.n_targets()`. Use [`Self::try_col`] for fallible access.
    #[inline]
    pub fn col(&self, target: usize) -> &[(usize, Prob)] {
        let start = self.col_offsets[target];
        let end = self.col_offsets[target + 1];
        &self.col_entries[start..end]
    }

    /// Fallible column slice access returning [`ModelError::IndexOutOfBounds`] if `target >= n_targets`.
    #[inline]
    pub fn try_col(&self, target: usize) -> ModelResult<&[(usize, Prob)]> {
        if target >= self.n_targets {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseMat::try_col",
                index: target,
                bound: self.n_targets,
            });
        }
        Ok(self.col(target))
    }

    /// Queries $p(\text{target} \mid \text{source})$ in $\mathcal{O}(\log d) = \mathcal{O}(1)$ time.
    #[inline]
    pub fn prob(&self, source: usize, target: usize) -> Prob {
        if source >= self.n_sources || target >= self.n_targets {
            return 0.0;
        }
        let row = &self.rows[source];
        match row.binary_search_by_key(&target, |&(t, _)| t) {
            Ok(pos) => row[pos].1,
            Err(_) => 0.0,
        }
    }

    /// Computes per-row Shannon entropies $H[p(\cdot \mid \text{source})]$ for all sources
    /// in $\mathcal{O}(N_{\text{src}} d)$ time.
    pub fn row_entropies(&self) -> Vec<Prob> {
        let mut entropies = Vec::with_capacity(self.n_sources);
        let mut scratch = Vec::with_capacity(self.max_degree);
        for row in &self.rows {
            scratch.clear();
            scratch.extend(row.iter().map(|&(_, p)| p));
            entropies.push(shannon_entropy_masses(&scratch));
        }
        entropies
    }

    /// Computes the Shannon entropy $H[p(\cdot \mid \text{source})]$ of a single row in $\mathcal{O}(d)$.
    pub fn row_entropy(&self, source: usize) -> ModelResult<Prob> {
        let row = self.try_row(source)?;
        let masses: Vec<Prob> = row.iter().map(|&(_, p)| p).collect();
        Ok(shannon_entropy_masses(&masses))
    }

    /// Forward push-forward of a source distribution $q$:
    ///
    /// $$q'(t) = \sum_{s \in \mathrm{supp}(q)} p(t \mid s)\, q(s).$$
    ///
    /// Runs in $\mathcal{O}(N_{\text{src}} d)$ worst-case time and $\mathcal{O}(N_{\text{dst}})$
    /// worst-case space, with an output-sensitive sparse fast path when
    /// $|\mathrm{supp}(q)| \cdot d \ll N_{\text{dst}}$.
    pub fn push_forward(&self, q: &SparseVec) -> ModelResult<SparseVec> {
        if q.dimension() != self.n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseMat::push_forward",
                expected: self.n_sources,
                actual: q.dimension(),
            });
        }

        let raw_terms: usize = q.support().iter().map(|&s| self.rows[s].len()).sum();

        // Output-sensitive sparse sort-merge fast path when the active support is localized.
        if raw_terms.saturating_mul(8) <= self.n_targets {
            let mut pairs = Vec::with_capacity(raw_terms);
            for (s, qs) in q.iter() {
                for &(target, p) in &self.rows[s] {
                    let prod = qs * p;
                    if prod > 0.0 {
                        pairs.push((target, prod));
                    }
                }
            }
            let (dist, _) = SparseVec::from_unnormalized_pairs(self.n_targets, pairs)?;
            return Ok(dist);
        }

        // Strict O(N_dst + nnz(q)*d) linear accumulator path — zero log factor!
        let mut dense = vec![0.0; self.n_targets];
        for (s, qs) in q.iter() {
            for &(target, p) in &self.rows[s] {
                dense[target] += qs * p;
            }
        }
        let mut support = Vec::new();
        let mut mass = Vec::new();
        for (target, &val) in dense.iter().enumerate() {
            if val > 0.0 {
                support.push(target);
                mass.push(val);
            }
        }
        if mass.is_empty() {
            return Err(ModelError::ZeroMass {
                context: "SparseMat::push_forward",
            });
        }
        let sum = compensated_sum(&mass);
        for m in &mut mass {
            *m /= sum;
        }
        Ok(SparseVec::from_canonical_trusted(
            self.n_targets,
            support,
            mass,
        ))
    }

    /// Exact Bayes conditioning given `prior` $q(s)$ and observed `target` $o$:
    ///
    /// $$q_{\text{post}}(s) = \frac{p(o \mid s)\, q(s)}{p(o)}, \qquad p(o) = \sum_s p(o \mid s)\, q(s).$$
    ///
    /// Uses a sorted two-pointer intersection between `prior.support()` and `self.col(target)`
    /// in $\mathcal{O}(\mathrm{nnz}(\text{prior}) + \mathrm{nnz}(\text{col}(o))) \le \mathcal{O}(N_{\text{src}})$ time.
    /// Returns `(posterior, marginal_evidence_p_o)`.
    pub fn bayesian_update(
        &self,
        prior: &SparseVec,
        target: usize,
    ) -> ModelResult<(SparseVec, Prob)> {
        if prior.dimension() != self.n_sources {
            return Err(ModelError::DimensionMismatch {
                context: "SparseMat::bayesian_update",
                expected: self.n_sources,
                actual: prior.dimension(),
            });
        }
        if target >= self.n_targets {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseMat::bayesian_update",
                index: target,
                bound: self.n_targets,
            });
        }

        let p_supp = prior.support();
        let p_mass = prior.mass();
        let col = self.col(target);

        let cap = p_supp.len().min(col.len());
        let mut support = Vec::with_capacity(cap);
        let mut weights = Vec::with_capacity(cap);

        let mut i = 0;
        let mut j = 0;
        while i < p_supp.len() && j < col.len() {
            match p_supp[i].cmp(&col[j].0) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    let joint = p_mass[i] * col[j].1;
                    if joint > 0.0 {
                        support.push(p_supp[i]);
                        weights.push(joint);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }

        if weights.is_empty() {
            return Err(ModelError::ZeroLikelihoodEvidence {
                observation: target,
            });
        }

        let evidence = compensated_sum(&weights);
        if evidence <= 0.0 || !evidence.is_finite() {
            return Err(ModelError::ZeroLikelihoodEvidence {
                observation: target,
            });
        }
        for w in &mut weights {
            *w /= evidence;
        }

        Ok((
            SparseVec::from_canonical_trusted(self.n_sources, support, weights),
            evidence,
        ))
    }

    /// Replaces a single row `source` while preserving `max_degree` and simplex invariants.
    ///
    /// When the row's support indices are unchanged (e.g. fixed-topology Dirichlet learning),
    /// updates the CSC transpose in-place in $\mathcal{O}(d \log N_{\text{src}})$ without reallocating.
    pub fn set_row(&mut self, source: usize, entries: Vec<(usize, Prob)>) -> ModelResult<()> {
        if source >= self.n_sources {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseMat::set_row",
                index: source,
                bound: self.n_sources,
            });
        }
        let new_row = Self::canonicalize_row(
            "SparseMat::set_row",
            source,
            self.n_targets,
            self.max_degree,
            entries,
            DEFAULT_SIMPLEX_TOLERANCE,
        )?;

        let same_support = self.rows[source].len() == new_row.len()
            && self.rows[source]
                .iter()
                .zip(&new_row)
                .all(|(old, new)| old.0 == new.0);

        if same_support {
            for &(target, new_prob) in &new_row {
                let start = self.col_offsets[target];
                let end = self.col_offsets[target + 1];
                let slice = &mut self.col_entries[start..end];
                if let Ok(pos) = slice.binary_search_by_key(&source, |&(s, _)| s) {
                    slice[pos].1 = new_prob;
                }
            }
            self.rows[source] = new_row;
        } else {
            self.nnz = self.nnz - self.rows[source].len() + new_row.len();
            self.rows[source] = new_row;
            let (col_offsets, col_entries) = Self::build_csc(self.n_targets, self.nnz, &self.rows);
            self.col_offsets = col_offsets;
            self.col_entries = col_entries;
        }
        Ok(())
    }

    /// Applies multiple row updates atomically and rebuilds the CSC transpose once in
    /// $\mathcal{O}(N_{\text{src}} d + N_{\text{dst}})$ time.
    pub fn set_rows_batch<I>(&mut self, updates: I) -> ModelResult<()>
    where
        I: IntoIterator<Item = (usize, Vec<(usize, Prob)>)>,
    {
        let mut staged: Vec<(usize, Vec<(usize, Prob)>)> = Vec::new();
        for (source, raw_row) in updates {
            if source >= self.n_sources {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseMat::set_rows_batch",
                    index: source,
                    bound: self.n_sources,
                });
            }
            let row = Self::canonicalize_row(
                "SparseMat::set_rows_batch",
                source,
                self.n_targets,
                self.max_degree,
                raw_row,
                DEFAULT_SIMPLEX_TOLERANCE,
            )?;
            staged.push((source, row));
        }
        let mut structure_changed = false;
        for (source, new_row) in staged {
            let same_support = self.rows[source].len() == new_row.len()
                && self.rows[source]
                    .iter()
                    .zip(&new_row)
                    .all(|(old, new)| old.0 == new.0);
            if same_support {
                for &(target, new_prob) in &new_row {
                    let start = self.col_offsets[target];
                    let end = self.col_offsets[target + 1];
                    let slice = &mut self.col_entries[start..end];
                    if let Ok(pos) = slice.binary_search_by_key(&source, |&(s, _)| s) {
                        slice[pos].1 = new_prob;
                    }
                }
            } else {
                structure_changed = true;
            }
            self.nnz = self.nnz - self.rows[source].len() + new_row.len();
            self.rows[source] = new_row;
        }
        if structure_changed {
            let (col_offsets, col_entries) = Self::build_csc(self.n_targets, self.nnz, &self.rows);
            self.col_offsets = col_offsets;
            self.col_entries = col_entries;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_degree_bound_and_builds_csc_transpose() {
        let rows = vec![
            vec![(0, 0.7), (1, 0.3)],
            vec![(1, 0.6), (2, 0.4)],
            vec![(0, 0.2), (2, 0.8)],
        ];
        // Degree 2 fails when max_degree = 1
        assert_eq!(
            SparseMat::new(3, 3, 1, rows.clone()),
            Err(ModelError::DegreeBoundExceeded {
                context: "SparseMat",
                row: 0,
                degree: 2,
                max_degree: 1,
            })
        );

        let m = SparseMat::new(3, 3, 2, rows).unwrap();
        assert_eq!(m.nnz(), 6);
        assert_eq!(m.col(0), &[(0, 0.7), (2, 0.2)]);
        assert_eq!(m.col(1), &[(0, 0.3), (1, 0.6)]);
        assert_eq!(m.col(2), &[(1, 0.4), (2, 0.8)]);
        assert!((m.prob(2, 2) - 0.8).abs() < 1e-15);
        assert_eq!(m.prob(0, 2), 0.0);
    }

    #[test]
    fn sparse_and_dense_push_forward_paths_agree_to_machine_precision() {
        // Large codomain triggers sparse fast path; small codomain triggers linear path.
        let n = 64;
        let rows: Vec<Vec<(usize, Prob)>> =
            (0..n).map(|s| vec![(s, 0.5), ((s + 1) % n, 0.5)]).collect();
        let m = SparseMat::new(n, n, 2, rows).unwrap();

        let q_sparse = SparseVec::point_mass(n, 3).unwrap();
        let out_sparse = m.push_forward(&q_sparse).unwrap();
        assert_eq!(out_sparse.support(), &[3, 4]);
        assert_eq!(out_sparse.mass(), &[0.5, 0.5]);

        let q_uniform = SparseVec::uniform(n).unwrap();
        let out_uniform = m.push_forward(&q_uniform).unwrap();
        assert!((out_uniform.linf_distance(&q_uniform).unwrap()) < 1e-15);
    }

    #[test]
    fn bayesian_update_and_in_place_row_mutation_stay_consistent() {
        let mut m = SparseMat::new(
            2,
            2,
            2,
            vec![vec![(0, 0.8), (1, 0.2)], vec![(0, 0.1), (1, 0.9)]],
        )
        .unwrap();
        let prior = SparseVec::uniform(2).unwrap();
        let (post, p_o) = m.bayesian_update(&prior, 0).unwrap();
        assert!((p_o - 0.45).abs() < 1e-15);
        assert!((post.prob(0) - (0.4 / 0.45)).abs() < 1e-15);

        // Same-support update exercises fast CSC in-place path
        m.set_row(0, vec![(0, 0.5), (1, 0.5)]).unwrap();
        let (post2, p_o2) = m.bayesian_update(&prior, 0).unwrap();
        assert!((p_o2 - 0.30).abs() < 1e-15);
        assert!((post2.prob(0) - (0.25 / 0.30)).abs() < 1e-15);
    }
}
