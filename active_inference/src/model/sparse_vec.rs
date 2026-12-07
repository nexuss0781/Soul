//! Sparse categorical probability distribution [`SparseVec`] (`ENGINEERING.md` §2).
//!
//! Represents a probability measure $q$ over a finite discrete domain $\{0, \dots, N-1\}$
//! using parallel sorted `support` indices and strictly positive `mass` entries summing
//! to `1.0`. All information-theoretic functionals ($H(q)$, $\mathrm{KL}(q \| p)$,
//! $-\mathbb{E}_q(\ln p)$, $\|q - p\|_1$) execute in $\mathcal{O}(\mathrm{nnz})$ time.

use std::cmp::Ordering;

use super::error::{ModelError, ModelResult};
use super::math::{
    DEFAULT_SIMPLEX_TOLERANCE, IDEMPOTENT_SIMPLEX_BAND, STRICT_SIMPLEX_TOLERANCE, compensated_sum,
    shannon_entropy_masses, softmax,
};
use super::types::Prob;

/// Categorical probability distribution over a finite support $\{0, \dots, N-1\}$.
///
/// # Mathematical & Structural Invariants
///
/// Every constructed [`SparseVec`] guarantees:
/// 1. `dimension >= 1`.
/// 2. `support.len() == mass.len()` and `1 <= support.len() <= dimension`.
/// 3. `support` is strictly ascending (`support[k] < support[k + 1] < dimension`).
/// 4. Every `m` in `mass` is finite and strictly positive (`m > 0.0`).
/// 5. $\sum_k \mathrm{mass}_k = 1.0$ within machine precision.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseVec {
    dimension: usize,
    support: Vec<usize>,
    mass: Vec<Prob>,
}

impl SparseVec {
    /// Constructs a [`SparseVec`] from parallel `support` and `mass` vectors, sorting
    /// support indices, coalescing duplicates, pruning exact zeros, validating the
    /// simplex sum within [`DEFAULT_SIMPLEX_TOLERANCE`], and normalizing to machine precision.
    pub fn new(dimension: usize, support: Vec<usize>, mass: Vec<Prob>) -> ModelResult<Self> {
        Self::with_tolerance(dimension, support, mass, DEFAULT_SIMPLEX_TOLERANCE)
    }

    /// Constructs a [`SparseVec`] with an explicit simplex validation `tolerance`.
    pub fn with_tolerance(
        dimension: usize,
        support: Vec<usize>,
        mass: Vec<Prob>,
        tolerance: Prob,
    ) -> ModelResult<Self> {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec",
            });
        }
        if support.len() != mass.len() {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::support/mass",
                expected: support.len(),
                actual: mass.len(),
            });
        }
        let mut pairs = Vec::with_capacity(support.len());
        for (pos, (idx, m)) in support.into_iter().zip(mass).enumerate() {
            if idx >= dimension {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseVec::support",
                    index: idx,
                    bound: dimension,
                });
            }
            if !m.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::mass",
                    index: pos,
                    value: m,
                });
            }
            if m < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::mass",
                    index: pos,
                    value: m,
                });
            }
            if m > 0.0 {
                pairs.push((idx, m));
            }
        }
        Self::build_from_positive_pairs(dimension, pairs, Some(tolerance))
    }

    /// Constructs a [`SparseVec`] requiring `support` to be strictly ascending with
    /// strictly positive masses summing to `1.0` within `tolerance`.
    pub fn new_canonical(
        dimension: usize,
        support: Vec<usize>,
        mut mass: Vec<Prob>,
        tolerance: Prob,
    ) -> ModelResult<Self> {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::new_canonical",
            });
        }
        if support.len() != mass.len() {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::new_canonical",
                expected: support.len(),
                actual: mass.len(),
            });
        }
        if support.is_empty() {
            return Err(ModelError::ZeroMass {
                context: "SparseVec::new_canonical",
            });
        }
        for (k, (&idx, &m)) in support.iter().zip(&mass).enumerate() {
            if idx >= dimension {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseVec::new_canonical",
                    index: idx,
                    bound: dimension,
                });
            }
            if k > 0 && idx <= support[k - 1] {
                return Err(ModelError::DuplicateOrUnsortedSupport {
                    context: "SparseVec::new_canonical",
                    index: idx,
                });
            }
            if !m.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::new_canonical",
                    index: k,
                    value: m,
                });
            }
            if m < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::new_canonical",
                    index: k,
                    value: m,
                });
            }
            if m == 0.0 {
                return Err(ModelError::SimplexViolation {
                    context: "SparseVec::new_canonical(zero_entry)",
                    sum: 0.0,
                    tolerance,
                });
            }
        }
        let sum = compensated_sum(&mass);
        if !sum.is_finite() || (sum - 1.0).abs() > tolerance {
            return Err(ModelError::SimplexViolation {
                context: "SparseVec::new_canonical",
                sum,
                tolerance,
            });
        }
        if (sum - 1.0).abs() > IDEMPOTENT_SIMPLEX_BAND {
            for m in &mut mass {
                *m /= sum;
            }
        }
        Ok(Self {
            dimension,
            support,
            mass,
        })
    }

    /// Constructs a [`SparseVec`] from `(index, prob)` pairs summing to `1.0` within
    /// [`DEFAULT_SIMPLEX_TOLERANCE`].
    pub fn from_pairs<I>(dimension: usize, pairs: I) -> ModelResult<Self>
    where
        I: IntoIterator<Item = (usize, Prob)>,
    {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::from_pairs",
            });
        }
        let mut positive = Vec::new();
        for (pos, (idx, m)) in pairs.into_iter().enumerate() {
            if idx >= dimension {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseVec::from_pairs",
                    index: idx,
                    bound: dimension,
                });
            }
            if !m.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::from_pairs",
                    index: pos,
                    value: m,
                });
            }
            if m < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::from_pairs",
                    index: pos,
                    value: m,
                });
            }
            if m > 0.0 {
                positive.push((idx, m));
            }
        }
        Self::build_from_positive_pairs(dimension, positive, Some(DEFAULT_SIMPLEX_TOLERANCE))
    }

    /// Normalizes arbitrary non-negative sparse weights into a [`SparseVec`] and returns
    /// both the normalized distribution and the partition sum $Z = \sum w_i > 0$.
    pub fn from_unnormalized_pairs<I>(dimension: usize, pairs: I) -> ModelResult<(Self, Prob)>
    where
        I: IntoIterator<Item = (usize, Prob)>,
    {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::from_unnormalized_pairs",
            });
        }
        let mut positive = Vec::new();
        for (pos, (idx, w)) in pairs.into_iter().enumerate() {
            if idx >= dimension {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseVec::from_unnormalized_pairs",
                    index: idx,
                    bound: dimension,
                });
            }
            if !w.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::from_unnormalized_pairs",
                    index: pos,
                    value: w,
                });
            }
            if w < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::from_unnormalized_pairs",
                    index: pos,
                    value: w,
                });
            }
            if w > 0.0 {
                positive.push((idx, w));
            }
        }
        Self::normalize_positive_pairs(dimension, positive)
    }

    /// Constructs a [`SparseVec`] from a dense probability slice summing to `1.0`.
    pub fn from_dense(probs: &[Prob]) -> ModelResult<Self> {
        if probs.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::from_dense",
            });
        }
        let mut support = Vec::new();
        let mut mass = Vec::new();
        for (idx, &p) in probs.iter().enumerate() {
            if !p.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::from_dense",
                    index: idx,
                    value: p,
                });
            }
            if p < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::from_dense",
                    index: idx,
                    value: p,
                });
            }
            if p > 0.0 {
                support.push(idx);
                mass.push(p);
            }
        }
        let sum = compensated_sum(&mass);
        if !sum.is_finite() || (sum - 1.0).abs() > DEFAULT_SIMPLEX_TOLERANCE {
            return Err(ModelError::SimplexViolation {
                context: "SparseVec::from_dense",
                sum,
                tolerance: DEFAULT_SIMPLEX_TOLERANCE,
            });
        }
        if (sum - 1.0).abs() > IDEMPOTENT_SIMPLEX_BAND {
            for m in &mut mass {
                *m /= sum;
            }
        }
        Ok(Self {
            dimension: probs.len(),
            support,
            mass,
        })
    }

    /// Normalizes a dense slice of non-negative weights into a [`SparseVec`] and returns $(q, Z)$.
    pub fn from_unnormalized_dense(weights: &[Prob]) -> ModelResult<(Self, Prob)> {
        if weights.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::from_unnormalized_dense",
            });
        }
        let mut support = Vec::new();
        let mut mass = Vec::new();
        for (idx, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::from_unnormalized_dense",
                    index: idx,
                    value: w,
                });
            }
            if w < 0.0 {
                return Err(ModelError::NegativeProbability {
                    context: "SparseVec::from_unnormalized_dense",
                    index: idx,
                    value: w,
                });
            }
            if w > 0.0 {
                support.push(idx);
                mass.push(w);
            }
        }
        if mass.is_empty() {
            return Err(ModelError::ZeroMass {
                context: "SparseVec::from_unnormalized_dense",
            });
        }
        let sum = compensated_sum(&mass);
        if sum <= 0.0 || !sum.is_finite() {
            return Err(ModelError::ZeroMass {
                context: "SparseVec::from_unnormalized_dense",
            });
        }
        for m in &mut mass {
            *m /= sum;
        }
        Ok((
            Self {
                dimension: weights.len(),
                support,
                mass,
            },
            sum,
        ))
    }

    /// Constructs a [`SparseVec`] via log-space stable `softmax(logits)`.
    pub fn from_logits(logits: &[Prob]) -> ModelResult<Self> {
        let probs = softmax("SparseVec::from_logits", logits)?;
        Self::from_dense(&probs)
    }

    /// Constructs a Dirac delta point-mass distribution $\delta_{\mathrm{index}}$ in $\mathcal{O}(1)$.
    pub fn point_mass(dimension: usize, index: usize) -> ModelResult<Self> {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::point_mass",
            });
        }
        if index >= dimension {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseVec::point_mass",
                index,
                bound: dimension,
            });
        }
        Ok(Self {
            dimension,
            support: vec![index],
            mass: vec![1.0],
        })
    }

    /// Constructs a maximum-entropy uniform distribution $p_i = 1 / N$ over `0..dimension`.
    pub fn uniform(dimension: usize) -> ModelResult<Self> {
        if dimension == 0 {
            return Err(ModelError::ZeroDimension {
                context: "SparseVec::uniform",
            });
        }
        let inv = 1.0 / (dimension as Prob);
        Ok(Self {
            dimension,
            support: (0..dimension).collect(),
            mass: vec![inv; dimension],
        })
    }

    /// Crate-internal fast constructor when `support` is already strictly ascending
    /// `< dimension` and `mass` contains positive normalized probabilities.
    #[inline]
    pub(crate) fn from_canonical_trusted(
        dimension: usize,
        support: Vec<usize>,
        mass: Vec<Prob>,
    ) -> Self {
        debug_assert!(dimension >= 1);
        debug_assert_eq!(support.len(), mass.len());
        debug_assert!(!support.is_empty());
        debug_assert!(support.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(support.last().copied().unwrap_or(0) < dimension);
        debug_assert!(mass.iter().all(|&m| m.is_finite() && m > 0.0));
        debug_assert!((compensated_sum(&mass) - 1.0).abs() <= STRICT_SIMPLEX_TOLERANCE * 100.0);
        Self {
            dimension,
            support,
            mass,
        }
    }

    fn build_from_positive_pairs(
        dimension: usize,
        pairs: Vec<(usize, Prob)>,
        simplex_tolerance: Option<Prob>,
    ) -> ModelResult<Self> {
        let (dist, sum) = Self::normalize_positive_pairs_raw(dimension, pairs)?;
        if let Some(tolerance) = simplex_tolerance
            && (sum - 1.0).abs() > tolerance
        {
            return Err(ModelError::SimplexViolation {
                context: "SparseVec",
                sum,
                tolerance,
            });
        }
        Ok(dist)
    }

    fn normalize_positive_pairs(
        dimension: usize,
        pairs: Vec<(usize, Prob)>,
    ) -> ModelResult<(Self, Prob)> {
        Self::normalize_positive_pairs_raw(dimension, pairs)
    }

    fn normalize_positive_pairs_raw(
        dimension: usize,
        mut pairs: Vec<(usize, Prob)>,
    ) -> ModelResult<(Self, Prob)> {
        if pairs.is_empty() {
            return Err(ModelError::ZeroMass {
                context: "SparseVec",
            });
        }
        pairs.sort_unstable_by_key(|&(idx, _)| idx);
        let mut support = Vec::with_capacity(pairs.len());
        let mut mass = Vec::with_capacity(pairs.len());
        for (idx, w) in pairs {
            if let Some(&last_idx) = support.last()
                && last_idx == idx
            {
                if let Some(last_m) = mass.last_mut() {
                    *last_m += w;
                }
            } else {
                support.push(idx);
                mass.push(w);
            }
        }
        let sum = compensated_sum(&mass);
        if sum <= 0.0 || !sum.is_finite() {
            return Err(ModelError::ZeroMass {
                context: "SparseVec",
            });
        }
        if (sum - 1.0).abs() > IDEMPOTENT_SIMPLEX_BAND {
            for m in &mut mass {
                *m /= sum;
            }
        }
        // Re-prune in the extreme case where dividing by a huge Z underflowed a tiny entry to 0.0.
        if mass.contains(&0.0) {
            let mut s2 = Vec::with_capacity(support.len());
            let mut m2 = Vec::with_capacity(mass.len());
            for (idx, m) in support.into_iter().zip(mass) {
                if m > 0.0 {
                    s2.push(idx);
                    m2.push(m);
                }
            }
            let sum2 = compensated_sum(&m2);
            for m in &mut m2 {
                *m /= sum2;
            }
            return Ok((
                Self {
                    dimension,
                    support: s2,
                    mass: m2,
                },
                sum,
            ));
        }
        Ok((
            Self {
                dimension,
                support,
                mass,
            },
            sum,
        ))
    }

    /// Returns the ambient domain cardinality $N$.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the strictly ascending indices of non-zero probability mass.
    #[inline]
    pub fn support(&self) -> &[usize] {
        &self.support
    }

    /// Returns the strictly positive probability masses aligned with [`Self::support`].
    #[inline]
    pub fn mass(&self) -> &[Prob] {
        &self.mass
    }

    /// Returns the number of non-zero support elements (`nnz >= 1`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.support.len()
    }

    /// Alias for [`Self::nnz`]: number of stored `(index, mass)` entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.support.len()
    }

    /// Returns `true` if no support entries are stored (always `false` for valid simplexes).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.support.is_empty()
    }

    /// Iterates over `(index, probability)` pairs in ascending support order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (usize, Prob)> + '_ {
        self.support.iter().copied().zip(self.mass.iter().copied())
    }

    /// Returns $q(\mathrm{index})$ in $\mathcal{O}(\log \mathrm{nnz})$ time (`0.0` outside support).
    #[inline]
    pub fn prob(&self, index: usize) -> Prob {
        if index >= self.dimension {
            return 0.0;
        }
        match self.support.binary_search(&index) {
            Ok(pos) => self.mass[pos],
            Err(_) => 0.0,
        }
    }

    /// Bounds-checked probability query returning [`ModelError::IndexOutOfBounds`] if `index >= dimension`.
    #[inline]
    pub fn try_prob(&self, index: usize) -> ModelResult<Prob> {
        if index >= self.dimension {
            return Err(ModelError::IndexOutOfBounds {
                context: "SparseVec::try_prob",
                index,
                bound: self.dimension,
            });
        }
        Ok(self.prob(index))
    }

    /// Returns $\ln q(\mathrm{index})$ (`f64::NEG_INFINITY` outside support).
    #[inline]
    pub fn log_prob(&self, index: usize) -> Prob {
        let p = self.prob(index);
        if p > 0.0 { p.ln() } else { Prob::NEG_INFINITY }
    }

    /// Materializes a dense vector of length [`Self::dimension`].
    pub fn to_dense(&self) -> Vec<Prob> {
        let mut dense = vec![0.0; self.dimension];
        for (&idx, &m) in self.support.iter().zip(&self.mass) {
            dense[idx] = m;
        }
        dense
    }

    /// Returns the mode `(index, max_mass)`, breaking ties deterministically toward the smallest index.
    pub fn argmax(&self) -> (usize, Prob) {
        let mut best_idx = self.support[0];
        let mut best_mass = self.mass[0];
        for (&idx, &m) in self.support.iter().zip(&self.mass).skip(1) {
            if m > best_mass {
                best_mass = m;
                best_idx = idx;
            }
        }
        (best_idx, best_mass)
    }

    /// Evaluates Shannon entropy $H(q) = -\sum_i q_i \ln q_i \ge 0$ in $\mathcal{O}(\mathrm{nnz})$.
    #[inline]
    pub fn entropy(&self) -> Prob {
        shannon_entropy_masses(&self.mass)
    }

    /// Evaluates Kullback–Leibler divergence $\mathrm{KL}(q \| p) = \sum_i q_i \ln(q_i / p_i) \ge 0$
    /// in $\mathcal{O}(\mathrm{nnz}(q) + \mathrm{nnz}(p))$ via a sorted two-pointer scan.
    ///
    /// Returns [`ModelError::SupportMismatch`] if $q_i > 0$ at any index where $p_i = 0$.
    pub fn kl_divergence(&self, other: &Self) -> ModelResult<Prob> {
        if self.dimension != other.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::kl_divergence",
                expected: self.dimension,
                actual: other.dimension,
            });
        }
        let mut i = 0;
        let mut j = 0;
        let mut acc = 0.0;
        let mut comp = 0.0;
        while i < self.support.len() {
            let qi_idx = self.support[i];
            while j < other.support.len() && other.support[j] < qi_idx {
                j += 1;
            }
            if j >= other.support.len() || other.support[j] != qi_idx {
                return Err(ModelError::SupportMismatch { index: qi_idx });
            }
            let q = self.mass[i];
            let p = other.mass[j];
            let term = q * (q.ln() - p.ln());
            let t = acc + term;
            if acc.abs() >= term.abs() {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
            acc = t;
            i += 1;
            j += 1;
        }
        let kl = acc + comp;
        Ok(if kl <= 0.0 { 0.0 } else { kl })
    }

    /// Evaluates $\mathrm{KL}(q \| p) = \sum_{i \in \mathrm{supp}(q)} q_i (\ln q_i - \ln p_i)$
    /// directly against a precomputed log-probability table $\ln p_i$ in $\mathcal{O}(\mathrm{nnz}(q))$.
    pub fn kl_divergence_with_log_probs(&self, log_p: &[Prob]) -> ModelResult<Prob> {
        if log_p.len() != self.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::kl_divergence_with_log_probs",
                expected: self.dimension,
                actual: log_p.len(),
            });
        }
        let mut acc = 0.0;
        let mut comp = 0.0;
        for (&idx, &q) in self.support.iter().zip(&self.mass) {
            let lp = log_p[idx];
            if lp == Prob::NEG_INFINITY {
                return Err(ModelError::SupportMismatch { index: idx });
            }
            if !lp.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::kl_divergence_with_log_probs",
                    index: idx,
                    value: lp,
                });
            }
            let term = q * (q.ln() - lp);
            let t = acc + term;
            if acc.abs() >= term.abs() {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
            acc = t;
        }
        let kl = acc + comp;
        Ok(if kl <= 0.0 { 0.0 } else { kl })
    }

    /// Evaluates cross-entropy $H(q, p) = -\mathbb{E}_q[\ln p]$ in $\mathcal{O}(\mathrm{nnz}(q) + \mathrm{nnz}(p))$.
    pub fn cross_entropy(&self, other: &Self) -> ModelResult<Prob> {
        if self.dimension != other.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::cross_entropy",
                expected: self.dimension,
                actual: other.dimension,
            });
        }
        let mut i = 0;
        let mut j = 0;
        let mut acc = 0.0;
        while i < self.support.len() {
            let qi_idx = self.support[i];
            while j < other.support.len() && other.support[j] < qi_idx {
                j += 1;
            }
            if j >= other.support.len() || other.support[j] != qi_idx {
                return Err(ModelError::SupportMismatch { index: qi_idx });
            }
            acc -= self.mass[i] * other.mass[j].ln();
            i += 1;
            j += 1;
        }
        Ok(if acc <= 0.0 { 0.0 } else { acc })
    }

    /// Evaluates cross-entropy $-\mathbb{E}_q[\ln p] = -\sum_{i \in \mathrm{supp}(q)} q_i \ln p_i$
    /// against log-space target `log_p` in $\mathcal{O}(\mathrm{nnz}(q))$.
    pub fn cross_entropy_with_log_probs(&self, log_p: &[Prob]) -> ModelResult<Prob> {
        if log_p.len() != self.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::cross_entropy_with_log_probs",
                expected: self.dimension,
                actual: log_p.len(),
            });
        }
        let mut acc = 0.0;
        for (&idx, &q) in self.support.iter().zip(&self.mass) {
            let lp = log_p[idx];
            if lp == Prob::NEG_INFINITY {
                return Err(ModelError::SupportMismatch { index: idx });
            }
            if !lp.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::cross_entropy_with_log_probs",
                    index: idx,
                    value: lp,
                });
            }
            acc -= q * lp;
        }
        Ok(acc)
    }

    /// Evaluates expectation $\mathbb{E}_q(f) = \sum_{i \in \mathrm{supp}(q)} q_i f_i$
    /// in $\mathcal{O}(\mathrm{nnz}(q))$.
    pub fn expectation_dense(&self, values: &[Prob]) -> ModelResult<Prob> {
        if values.len() != self.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::expectation_dense",
                expected: self.dimension,
                actual: values.len(),
            });
        }
        let mut acc = 0.0;
        let mut comp = 0.0;
        for (&idx, &q) in self.support.iter().zip(&self.mass) {
            let v = values[idx];
            if !v.is_finite() {
                return Err(ModelError::NonFiniteValue {
                    context: "SparseVec::expectation_dense",
                    index: idx,
                    value: v,
                });
            }
            let term = q * v;
            let t = acc + term;
            if acc.abs() >= term.abs() {
                comp += (acc - t) + term;
            } else {
                comp += (term - t) + acc;
            }
            acc = t;
        }
        Ok(acc + comp)
    }

    /// Evaluates $\ell_1$ distance $\|q - p\|_1 = \sum_i |q_i - p_i|$ in $\mathcal{O}(\mathrm{nnz}(q) + \mathrm{nnz}(p))$.
    pub fn l1_distance(&self, other: &Self) -> ModelResult<Prob> {
        if self.dimension != other.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::l1_distance",
                expected: self.dimension,
                actual: other.dimension,
            });
        }
        let mut i = 0;
        let mut j = 0;
        let mut acc = 0.0;
        while i < self.support.len() && j < other.support.len() {
            match self.support[i].cmp(&other.support[j]) {
                Ordering::Less => {
                    acc += self.mass[i];
                    i += 1;
                }
                Ordering::Greater => {
                    acc += other.mass[j];
                    j += 1;
                }
                Ordering::Equal => {
                    acc += (self.mass[i] - other.mass[j]).abs();
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.support.len() {
            acc += self.mass[i];
            i += 1;
        }
        while j < other.support.len() {
            acc += other.mass[j];
            j += 1;
        }
        Ok(acc)
    }

    /// Evaluates $\ell_\infty$ distance $\max_i |q_i - p_i|$ in $\mathcal{O}(\mathrm{nnz}(q) + \mathrm{nnz}(p))$.
    pub fn linf_distance(&self, other: &Self) -> ModelResult<Prob> {
        if self.dimension != other.dimension {
            return Err(ModelError::DimensionMismatch {
                context: "SparseVec::linf_distance",
                expected: self.dimension,
                actual: other.dimension,
            });
        }
        let mut i = 0;
        let mut j = 0;
        let mut max_err: Prob = 0.0;
        while i < self.support.len() && j < other.support.len() {
            match self.support[i].cmp(&other.support[j]) {
                Ordering::Less => {
                    max_err = max_err.max(self.mass[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    max_err = max_err.max(other.mass[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    max_err = max_err.max((self.mass[i] - other.mass[j]).abs());
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.support.len() {
            max_err = max_err.max(self.mass[i]);
            i += 1;
        }
        while j < other.support.len() {
            max_err = max_err.max(other.mass[j]);
            j += 1;
        }
        Ok(max_err)
    }

    /// Evaluates total variation distance $\mathrm{TV}(q, p) = \frac{1}{2} \|q - p\|_1 \in [0, 1]$.
    pub fn total_variation(&self, other: &Self) -> ModelResult<Prob> {
        Ok(0.5 * self.l1_distance(other)?)
    }

    /// Deterministic inverse-CDF draw given a uniform variate $u \in [0.0, 1.0)$.
    pub fn sample(&self, u01: Prob) -> ModelResult<usize> {
        if !u01.is_finite() || !(0.0..1.0).contains(&u01) {
            return Err(ModelError::InvalidSampleUniform { value: u01 });
        }
        let mut cumulative = 0.0;
        for (&idx, &m) in self.support.iter().zip(&self.mass) {
            cumulative += m;
            if u01 < cumulative {
                return Ok(idx);
            }
        }
        // Guard against 1-ULP cumulative rounding just below 1.0.
        Ok(*self.support.last().expect("SparseVec support is non-empty"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_unsorted_duplicates_and_zeros() {
        let q = SparseVec::new(5, vec![3, 1, 3, 0], vec![0.25, 0.5, 0.25, 0.0]).unwrap();
        assert_eq!(q.support(), &[1, 3]);
        assert_eq!(q.mass(), &[0.5, 0.5]);
        assert_eq!(q.prob(0), 0.0);
        assert_eq!(q.prob(1), 0.5);
        assert_eq!(q.prob(3), 0.5);
        assert_eq!(q.prob(99), 0.0);
    }

    #[test]
    fn kl_cross_entropy_and_entropy_identity_holds() {
        let q = SparseVec::from_dense(&[0.7, 0.0, 0.3]).unwrap();
        let p = SparseVec::from_dense(&[0.2, 0.5, 0.3]).unwrap();
        let kl = q.kl_divergence(&p).unwrap();
        let ce = q.cross_entropy(&p).unwrap();
        let h = q.entropy();
        assert!((kl - (ce - h)).abs() < 1e-15);
        assert_eq!(q.kl_divergence(&q).unwrap(), 0.0);

        // p is NOT absolutely continuous wrt q (p[1] = 0.5 while q[1] = 0.0)
        assert_eq!(
            p.kl_divergence(&q),
            Err(ModelError::SupportMismatch { index: 1 })
        );
    }

    #[test]
    fn kl_with_extreme_log_probs_never_underflows() {
        let q = SparseVec::from_dense(&[0.5, 0.5]).unwrap();
        let log_p = super::super::math::log_softmax("C", &[-5000.0, 5000.0]).unwrap();
        let kl = q.kl_divergence_with_log_probs(&log_p).unwrap();
        // KL([0.5, 0.5] || [exp(-10000), 1]) = -ln(2) + 0.5 * 10000
        let expected = -2.0_f64.ln() + 5000.0;
        assert!((kl - expected).abs() < 1e-10);
    }

    #[test]
    fn distances_and_deterministic_sampling() {
        let q = SparseVec::point_mass(4, 2).unwrap();
        let u = SparseVec::uniform(4).unwrap();
        assert!((q.total_variation(&u).unwrap() - 0.75).abs() < 1e-15);
        assert!((q.linf_distance(&u).unwrap() - 0.75).abs() < 1e-15);
        assert_eq!(u.sample(0.0).unwrap(), 0);
        assert_eq!(u.sample(0.249999).unwrap(), 0);
        assert_eq!(u.sample(0.25).unwrap(), 1);
        assert_eq!(u.sample(0.999999).unwrap(), 3);
        assert_eq!(
            u.sample(1.0),
            Err(ModelError::InvalidSampleUniform { value: 1.0 })
        );
    }
}
