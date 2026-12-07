//! Multi-factor / multi-modality Kronecker-sparse world-model composition
//! (`paper.md` §12: Da Costa et al., 2020; Heins et al., 2022; Champion et al., 2021).
//!
//! Enables an AGI substrate to compose multi-attribute hidden state spaces
//! $S = S^{(0)} \times \dots \times S^{(M-1)}$ and multi-modality observation spaces
//! $O = O^{(0)} \times \dots \times O^{(G-1)}$ into canonical [`SparseVec`], [`SparseMat`],
//! and additive preference/habit logits while preserving bounded degree
//! $d = \prod_m d_m = \mathcal{O}(1)$ and $\mathcal{O}(n)$ complexity.

use super::error::{ModelError, ModelResult};
use super::math::validate_finite_slice;
use super::sparse_mat::SparseMat;
use super::sparse_vec::SparseVec;
use super::types::Prob;

/// Row-major Cartesian product layout over finite factor spaces $F^{(0)} \times \dots \times F^{(M-1)}$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredSpace {
    cardinalities: Vec<usize>,
    strides: Vec<usize>,
    total_cardinality: usize,
}

impl FactoredSpace {
    /// Constructs a [`FactoredSpace`] from per-factor cardinalities $[N_0, \dots, N_{M-1}]$.
    pub fn new(cardinalities: Vec<usize>) -> ModelResult<Self> {
        if cardinalities.is_empty() {
            return Err(ModelError::ZeroDimension {
                context: "FactoredSpace::cardinalities",
            });
        }
        let mut total = 1usize;
        for &c in &cardinalities {
            if c == 0 {
                return Err(ModelError::ZeroDimension {
                    context: "FactoredSpace::factor_cardinality",
                });
            }
            total = total
                .checked_mul(c)
                .ok_or(ModelError::FactoredCardinalityOverflow)?;
        }

        let m = cardinalities.len();
        let mut strides = vec![1usize; m];
        for axis in (0..m.saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * cardinalities[axis + 1];
        }

        Ok(Self {
            cardinalities,
            strides,
            total_cardinality: total,
        })
    }

    /// Returns the number of factor axes $M$.
    #[inline]
    pub fn n_factors(&self) -> usize {
        self.cardinalities.len()
    }

    /// Borrows the per-factor cardinalities $[N_0, \dots, N_{M-1}]$.
    #[inline]
    pub fn cardinalities(&self) -> &[usize] {
        &self.cardinalities
    }

    /// Borrows the row-major strides.
    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns total joint cardinality $\prod_{m=0}^{M-1} N_m$.
    #[inline]
    pub fn total_cardinality(&self) -> usize {
        self.total_cardinality
    }

    /// Encodes a multi-index `[i_0, ..., i_{M-1}]` into its unique flat index in `0..total_cardinality`.
    pub fn encode(&self, coords: &[usize]) -> ModelResult<usize> {
        if coords.len() != self.cardinalities.len() {
            return Err(ModelError::DimensionMismatch {
                context: "FactoredSpace::encode",
                expected: self.cardinalities.len(),
                actual: coords.len(),
            });
        }
        let mut flat = 0usize;
        for (axis, &coord) in coords.iter().enumerate() {
            let bound = self.cardinalities[axis];
            if coord >= bound {
                return Err(ModelError::IndexOutOfBounds {
                    context: "FactoredSpace::encode(coord)",
                    index: coord,
                    bound,
                });
            }
            flat += coord * self.strides[axis];
        }
        Ok(flat)
    }

    /// Decodes a `flat` index in `0..total_cardinality` into its factor coordinates `[i_0, ..., i_{M-1}]`.
    pub fn decode(&self, mut flat: usize) -> ModelResult<Vec<usize>> {
        if flat >= self.total_cardinality {
            return Err(ModelError::IndexOutOfBounds {
                context: "FactoredSpace::decode",
                index: flat,
                bound: self.total_cardinality,
            });
        }
        let mut coords = Vec::with_capacity(self.cardinalities.len());
        for &stride in &self.strides {
            coords.push(flat / stride);
            flat %= stride;
        }
        Ok(coords)
    }

    /// Projects a joint [`SparseVec`] onto factor `axis`, returning $q^{(axis)}(i) = \sum_{-axis} q(\mathbf{i})$
    /// in $\mathcal{O}(\mathrm{nnz}(q))$ time.
    pub fn marginalize(&self, joint: &SparseVec, axis: usize) -> ModelResult<SparseVec> {
        if joint.dimension() != self.total_cardinality {
            return Err(ModelError::DimensionMismatch {
                context: "FactoredSpace::marginalize",
                expected: self.total_cardinality,
                actual: joint.dimension(),
            });
        }
        if axis >= self.cardinalities.len() {
            return Err(ModelError::IndexOutOfBounds {
                context: "FactoredSpace::marginalize(axis)",
                index: axis,
                bound: self.cardinalities.len(),
            });
        }
        let n_axis = self.cardinalities[axis];
        let stride = self.strides[axis];
        let mut weights = vec![0.0; n_axis];
        for (flat, mass) in joint.iter() {
            let coord = (flat / stride) % n_axis;
            weights[coord] += mass;
        }
        let (marginal, _) = SparseVec::from_unnormalized_dense(&weights)?;
        Ok(marginal)
    }

    /// Forms the sparse Kronecker product $\bigotimes_{m=0}^{M-1} q^{(m)}$ of independent
    /// factor distributions over `self`.
    pub fn kronecker_distributions(&self, factors: &[&SparseVec]) -> ModelResult<SparseVec> {
        if factors.len() != self.cardinalities.len() {
            return Err(ModelError::DimensionMismatch {
                context: "FactoredSpace::kronecker_distributions",
                expected: self.cardinalities.len(),
                actual: factors.len(),
            });
        }
        for (axis, q) in factors.iter().enumerate() {
            if q.dimension() != self.cardinalities[axis] {
                return Err(ModelError::DimensionMismatch {
                    context: "FactoredSpace::kronecker_distributions(factor_dim)",
                    expected: self.cardinalities[axis],
                    actual: q.dimension(),
                });
            }
        }

        let mut pairs: Vec<(usize, Prob)> = vec![(0usize, 1.0)];
        for (axis, q) in factors.iter().enumerate() {
            let stride = self.strides[axis];
            let mut next = Vec::with_capacity(pairs.len() * q.nnz());
            for &(prefix_idx, prefix_mass) in &pairs {
                for (coord, m) in q.iter() {
                    let prod = prefix_mass * m;
                    if prod > 0.0 {
                        next.push((prefix_idx + coord * stride, prod));
                    }
                }
            }
            pairs = next;
        }
        let (joint, _) = SparseVec::from_unnormalized_pairs(self.total_cardinality, pairs)?;
        Ok(joint)
    }

    /// Composes additive factorized log-potentials / preference logits
    /// $C_{(o_0, \dots, o_{M-1})} = \sum_{m=0}^{M-1} C^{(m)}_{o_m}$ across `self`.
    pub fn kronecker_logits(&self, factor_logits: &[&[Prob]]) -> ModelResult<Vec<Prob>> {
        if factor_logits.len() != self.cardinalities.len() {
            return Err(ModelError::DimensionMismatch {
                context: "FactoredSpace::kronecker_logits",
                expected: self.cardinalities.len(),
                actual: factor_logits.len(),
            });
        }
        for (axis, logits) in factor_logits.iter().enumerate() {
            if logits.len() != self.cardinalities[axis] {
                return Err(ModelError::DimensionMismatch {
                    context: "FactoredSpace::kronecker_logits(axis_len)",
                    expected: self.cardinalities[axis],
                    actual: logits.len(),
                });
            }
            validate_finite_slice("FactoredSpace::kronecker_logits", logits)?;
        }

        let mut out = vec![0.0; self.total_cardinality];
        for (flat, slot) in out.iter_mut().enumerate() {
            let mut rem = flat;
            let mut sum = 0.0;
            for (axis, &stride) in self.strides.iter().enumerate() {
                let coord = rem / stride;
                rem %= stride;
                sum += factor_logits[axis][coord];
            }
            *slot = sum;
        }
        Ok(out)
    }
}

/// Forms the sparse Kronecker product $K = \bigotimes_{m=0}^{M-1} K^{(m)}$ of independent
/// bounded-degree Markov kernels, yielding a [`SparseMat`] from `source_space` to `target_space`
/// with bounded degree $d = \prod_{m=0}^{M-1} d_m$.
pub fn kronecker_sparse_mats(
    source_space: &FactoredSpace,
    target_space: &FactoredSpace,
    kernels: &[&SparseMat],
) -> ModelResult<SparseMat> {
    let m = source_space.n_factors();
    if target_space.n_factors() != m || kernels.len() != m {
        return Err(ModelError::DimensionMismatch {
            context: "kronecker_sparse_mats(n_factors)",
            expected: m,
            actual: kernels.len(),
        });
    }
    let mut joint_max_degree = 1usize;
    for (axis, k) in kernels.iter().enumerate() {
        if k.n_sources() != source_space.cardinalities()[axis] {
            return Err(ModelError::DimensionMismatch {
                context: "kronecker_sparse_mats(n_sources)",
                expected: source_space.cardinalities()[axis],
                actual: k.n_sources(),
            });
        }
        if k.n_targets() != target_space.cardinalities()[axis] {
            return Err(ModelError::DimensionMismatch {
                context: "kronecker_sparse_mats(n_targets)",
                expected: target_space.cardinalities()[axis],
                actual: k.n_targets(),
            });
        }
        joint_max_degree = joint_max_degree
            .checked_mul(k.max_degree())
            .ok_or(ModelError::FactoredCardinalityOverflow)?;
    }

    let n_src_total = source_space.total_cardinality();
    let n_dst_total = target_space.total_cardinality();
    let src_strides = source_space.strides();
    let dst_strides = target_space.strides();

    let mut rows = Vec::with_capacity(n_src_total);
    for flat_src in 0..n_src_total {
        let mut rem = flat_src;
        let mut row_entries: Vec<(usize, Prob)> = vec![(0usize, 1.0)];
        for axis in 0..m {
            let s_coord = rem / src_strides[axis];
            rem %= src_strides[axis];
            let factor_row = kernels[axis].row(s_coord);
            let dst_stride = dst_strides[axis];

            let mut next = Vec::with_capacity(row_entries.len() * factor_row.len());
            for &(prefix_dst, prefix_p) in &row_entries {
                for &(t_coord, p) in factor_row {
                    let prod = prefix_p * p;
                    if prod > 0.0 {
                        next.push((prefix_dst + t_coord * dst_stride, prod));
                    }
                }
            }
            row_entries = next;
        }
        rows.push(row_entries);
    }

    SparseMat::new(n_src_total, n_dst_total, joint_max_degree, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kronecker_push_forward_commutes_with_factorwise_push_forward() {
        let s_space = FactoredSpace::new(vec![3, 2]).unwrap();
        let o_space = FactoredSpace::new(vec![2, 3]).unwrap();

        for flat in 0..s_space.total_cardinality() {
            let coords = s_space.decode(flat).unwrap();
            assert_eq!(s_space.encode(&coords).unwrap(), flat);
        }

        let k0 = SparseMat::new(
            3,
            2,
            2,
            vec![
                vec![(0, 0.9), (1, 0.1)],
                vec![(0, 0.5), (1, 0.5)],
                vec![(0, 0.2), (1, 0.8)],
            ],
        )
        .unwrap();
        let k1 = SparseMat::new(
            2,
            3,
            2,
            vec![vec![(0, 0.7), (2, 0.3)], vec![(1, 0.6), (2, 0.4)]],
        )
        .unwrap();

        let q0 = SparseVec::from_dense(&[0.2, 0.5, 0.3]).unwrap();
        let q1 = SparseVec::from_dense(&[0.4, 0.6]).unwrap();

        let q_joint = s_space.kronecker_distributions(&[&q0, &q1]).unwrap();
        assert!(
            (s_space
                .marginalize(&q_joint, 0)
                .unwrap()
                .linf_distance(&q0)
                .unwrap())
                < 1e-15
        );
        assert!(
            (s_space
                .marginalize(&q_joint, 1)
                .unwrap()
                .linf_distance(&q1)
                .unwrap())
                < 1e-15
        );

        let k_joint = kronecker_sparse_mats(&s_space, &o_space, &[&k0, &k1]).unwrap();
        assert_eq!(k_joint.max_degree(), 4);

        let lhs = k_joint.push_forward(&q_joint).unwrap();
        let rhs0 = k0.push_forward(&q0).unwrap();
        let rhs1 = k1.push_forward(&q1).unwrap();
        let rhs = o_space.kronecker_distributions(&[&rhs0, &rhs1]).unwrap();

        assert!(lhs.linf_distance(&rhs).unwrap() < 1e-15);
    }
}
