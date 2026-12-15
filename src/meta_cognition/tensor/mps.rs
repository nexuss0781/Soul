//! Safe MPS boundary: dimensions, ranks, finiteness, and memory are checked here.

use super::kernel;
use crate::meta_cognition::types::MetaError;

/// Hard memory refusal from Engineering §5.
pub const MEMORY_BUDGET_BYTES: usize = 1_000_000_000;

/// One site tensor stored contiguously in `(left, physical, right)` order.
#[derive(Clone, Debug, PartialEq)]
pub struct SiteTensor {
    pub(super) left: usize,
    pub(super) physical: usize,
    pub(super) right: usize,
    pub(super) data: Vec<f64>,
}

impl SiteTensor {
    /// Create a site tensor after checking its exact storage size and values.
    pub fn new(
        left: usize,
        physical: usize,
        right: usize,
        data: Vec<f64>,
    ) -> Result<Self, MetaError> {
        let expected = left
            .checked_mul(physical)
            .and_then(|x| x.checked_mul(right))
            .ok_or(MetaError::MemoryBudget)?;
        if left == 0 || physical == 0 || right == 0 || data.len() != expected {
            return Err(MetaError::ReparameterisationFailure);
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(MetaError::NonFinite);
        }
        if expected
            .checked_mul(std::mem::size_of::<f64>())
            .filter(|&n| n <= MEMORY_BUDGET_BYTES)
            .is_none()
        {
            return Err(MetaError::MemoryBudget);
        }
        Ok(Self {
            left,
            physical,
            right,
            data,
        })
    }

    pub fn left_bond(&self) -> usize {
        self.left
    }
    pub fn physical_dimension(&self) -> usize {
        self.physical
    }
    pub fn right_bond(&self) -> usize {
        self.right
    }
    pub fn values(&self) -> &[f64] {
        &self.data
    }
}

/// Matrix-product state with its observed Schmidt ranks at every cut.
#[derive(Clone, Debug, PartialEq)]
pub struct Mps {
    sites: Vec<SiteTensor>,
    chi: usize,
    rank_k: Vec<usize>,
    memory_bytes: usize,
}

impl Mps {
    /// Build an MPS from site cores, recomputing the reduced-density rank at every cut.
    ///
    /// The open-chain boundary bonds must be one and adjacent cores must agree.
    /// The rank computation propagates row and column spaces through each core,
    /// then computes the rank of their cut pairing; it does not infer rank from a
    /// configured bond or silently truncate a state. A nonzero amplitude is
    /// required; global amplitude scale is projective and does not change the state.
    pub fn from_sites(sites: Vec<SiteTensor>, chi: usize) -> Result<Self, MetaError> {
        if sites.is_empty() || chi == 0 {
            return Err(MetaError::ReparameterisationFailure);
        }
        if sites[0].left != 1 || sites.last().map(|s| s.right) != Some(1) {
            return Err(MetaError::ReparameterisationFailure);
        }
        for pair in sites.windows(2) {
            if pair[0].right != pair[1].left {
                return Err(MetaError::ReparameterisationFailure);
            }
        }
        if sites
            .iter()
            .any(|site| site.data.len() != site.left * site.physical * site.right)
        {
            return Err(MetaError::ReparameterisationFailure);
        }
        if sites
            .iter()
            .flat_map(|site| site.data.iter())
            .any(|x| !x.is_finite())
        {
            return Err(MetaError::NonFinite);
        }
        let elements = sites
            .iter()
            .try_fold(0_usize, |sum, site| sum.checked_add(site.data.len()))
            .ok_or(MetaError::MemoryBudget)?;
        let memory_bytes = elements
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or(MetaError::MemoryBudget)?;
        if memory_bytes > MEMORY_BUDGET_BYTES {
            return Err(MetaError::MemoryBudget);
        }
        ensure_nonzero_norm(&sites)?;
        let rank_k = schmidt_ranks(&sites)?;
        if rank_k.iter().copied().max().unwrap_or(1) > chi {
            return Err(MetaError::BondTooSmall);
        }
        Ok(Self {
            sites,
            chi,
            rank_k,
            memory_bytes,
        })
    }

    pub fn len(&self) -> usize {
        self.sites.len()
    }
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
    pub fn chi(&self) -> usize {
        self.chi
    }
    /// Recomputed reduced-density ranks, one entry for each internal cut.
    pub fn rank_k(&self) -> &[usize] {
        &self.rank_k
    }
    pub fn sites(&self) -> &[SiteTensor] {
        &self.sites
    }
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Contract compatible local cores using the single audited kernel.
    ///
    /// All input invariants, output dimensions, output rank bounds, and the full
    /// output allocation budget are re-established before control enters the
    /// kernel. Incompatible physical or bond dimensions return a typed refusal.
    pub fn contract(&self, other: &Mps) -> Result<Mps, MetaError> {
        self.validate_boundary()?;
        other.validate_boundary()?;
        if self.sites.len() != other.sites.len() {
            return Err(MetaError::ReparameterisationFailure);
        }
        let mut out_sites = Vec::with_capacity(self.sites.len());
        let mut out_bytes = 0_usize;
        for (a, b) in self.sites.iter().zip(&other.sites) {
            if a.left != b.left || a.right != b.right {
                return Err(MetaError::ReparameterisationFailure);
            }
            let physical = a
                .physical
                .checked_mul(b.physical)
                .ok_or(MetaError::MemoryBudget)?;
            let len = a
                .left
                .checked_mul(physical)
                .and_then(|x| x.checked_mul(a.right))
                .ok_or(MetaError::MemoryBudget)?;
            out_bytes = out_bytes
                .checked_add(len.checked_mul(8).ok_or(MetaError::MemoryBudget)?)
                .ok_or(MetaError::MemoryBudget)?;
            if out_bytes > MEMORY_BUDGET_BYTES {
                return Err(MetaError::MemoryBudget);
            }
            let max_a = a.data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let max_b = b.data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if !(max_a * max_b).is_finite() {
                return Err(MetaError::NonFinite);
            }
        }
        if self.rank_k.iter().copied().max().unwrap_or(1) > self.chi
            || other.rank_k.iter().copied().max().unwrap_or(1) > other.chi
        {
            return Err(MetaError::BondTooSmall);
        }
        for (a, b) in self.sites.iter().zip(&other.sites) {
            out_sites.push(kernel::contract_site(a, b)?);
        }
        Mps::from_sites(out_sites, self.chi.max(other.chi))
    }

    fn validate_boundary(&self) -> Result<(), MetaError> {
        if self.sites.is_empty()
            || self.chi == 0
            || self.sites[0].left != 1
            || self.sites.last().map(|site| site.right) != Some(1)
        {
            return Err(MetaError::ReparameterisationFailure);
        }
        for (index, site) in self.sites.iter().enumerate() {
            let expected = site
                .left
                .checked_mul(site.physical)
                .and_then(|x| x.checked_mul(site.right))
                .ok_or(MetaError::MemoryBudget)?;
            if site.left == 0
                || site.physical == 0
                || site.right == 0
                || site.data.len() != expected
            {
                return Err(MetaError::ReparameterisationFailure);
            }
            if site.data.iter().any(|x| !x.is_finite()) {
                return Err(MetaError::NonFinite);
            }
            if index + 1 < self.sites.len() && site.right != self.sites[index + 1].left {
                return Err(MetaError::ReparameterisationFailure);
            }
        }
        ensure_nonzero_norm(&self.sites)?;
        let measured = schmidt_ranks(&self.sites)?;
        if self.rank_k != measured || measured.iter().any(|&rank| rank > self.chi) {
            return Err(MetaError::BondTooSmall);
        }
        if self.memory_bytes > MEMORY_BUDGET_BYTES {
            return Err(MetaError::MemoryBudget);
        }
        Ok(())
    }
}

/// Transfer the norm environment; the state is projective but cannot be zero.
fn ensure_nonzero_norm(sites: &[SiteTensor]) -> Result<(), MetaError> {
    let mut environment = vec![1.0_f64];
    for site in sites {
        let mut next = vec![0.0; site.right * site.right];
        for l in 0..site.left {
            for m in 0..site.left {
                for p in 0..site.physical {
                    for r in 0..site.right {
                        for s in 0..site.right {
                            next[r * site.right + s] += environment[l * site.left + m]
                                * site.data[(l * site.physical + p) * site.right + r]
                                * site.data[(m * site.physical + p) * site.right + s];
                        }
                    }
                }
            }
        }
        if next.iter().any(|x| !x.is_finite()) {
            return Err(MetaError::NonFinite);
        }
        environment = next;
    }
    match environment.first() {
        Some(norm) if norm.is_finite() && *norm > 0.0 => Ok(()),
        Some(norm) if !norm.is_finite() => Err(MetaError::NonFinite),
        _ => Err(MetaError::ReparameterisationFailure),
    }
}

/// Compute every unfolding rank without materialising the exponentially-large tensor.
fn schmidt_ranks(sites: &[SiteTensor]) -> Result<Vec<usize>, MetaError> {
    if sites.len() < 2 {
        return Ok(Vec::new());
    }
    let mut left_spaces: Vec<Vec<Vec<f64>>> = Vec::with_capacity(sites.len() + 1);
    left_spaces.push(vec![vec![1.0]]);
    for site in sites {
        let mut next = Vec::new();
        for basis in left_spaces.last().expect("the empty-prefix basis exists") {
            for p in 0..site.physical {
                let mut row = vec![0.0; site.right];
                for (l, &coefficient) in basis.iter().enumerate() {
                    for (r, value) in row.iter_mut().enumerate() {
                        *value += coefficient * site.data[(l * site.physical + p) * site.right + r];
                    }
                }
                insert_basis(&mut next, row)?;
            }
        }
        left_spaces.push(next);
    }
    let mut right_spaces: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sites.len() + 1];
    right_spaces[sites.len()] = vec![vec![1.0]];
    for index in (0..sites.len()).rev() {
        let site = &sites[index];
        let mut previous = Vec::new();
        for suffix in &right_spaces[index + 1] {
            for p in 0..site.physical {
                let mut column = vec![0.0; site.left];
                for (l, value) in column.iter_mut().enumerate() {
                    for (r, &suffix_value) in suffix.iter().enumerate() {
                        *value +=
                            site.data[(l * site.physical + p) * site.right + r] * suffix_value;
                    }
                }
                insert_basis(&mut previous, column)?;
            }
        }
        right_spaces[index] = previous;
    }
    let mut ranks = Vec::with_capacity(sites.len() - 1);
    for cut in 1..sites.len() {
        let left = &left_spaces[cut];
        let right = &right_spaces[cut];
        let bond = sites[cut - 1].right;
        if left.iter().any(|row| row.len() != bond)
            || right.iter().any(|column| column.len() != bond)
        {
            return Err(MetaError::ReparameterisationFailure);
        }
        let mut pairing_rows = Vec::with_capacity(left.len());
        for row in left {
            let mut paired = vec![0.0; right.len()];
            for (j, column) in right.iter().enumerate() {
                paired[j] = row.iter().zip(column).map(|(x, y)| x * y).sum();
            }
            insert_basis(&mut pairing_rows, paired)?;
        }
        ranks.push(pairing_rows.len());
    }
    Ok(ranks)
}

/// Incremental exact-zero row-space basis with deterministic pivot ordering.
fn insert_basis(basis: &mut Vec<Vec<f64>>, mut row: Vec<f64>) -> Result<(), MetaError> {
    if row.iter().any(|x| !x.is_finite()) {
        return Err(MetaError::NonFinite);
    }
    let pivots: Vec<usize> = basis
        .iter()
        .map(|v| v.iter().position(|&x| x != 0.0).unwrap_or(v.len()))
        .collect();
    let mut order: Vec<usize> = (0..basis.len()).collect();
    order.sort_by_key(|&i| pivots[i]);
    for &i in &order {
        let pivot = pivots[i];
        if pivot < row.len() && row[pivot] != 0.0 {
            let factor = row[pivot] / basis[i][pivot];
            for c in pivot..row.len() {
                row[c] -= factor * basis[i][c];
            }
            if row.iter().any(|x| !x.is_finite()) {
                return Err(MetaError::NonFinite);
            }
        }
    }
    let Some(pivot) = row.iter().position(|&x| x != 0.0) else {
        return Ok(());
    };
    let scale = row[pivot];
    for x in &mut row[pivot..] {
        *x /= scale;
    }
    if row.iter().any(|x| !x.is_finite()) {
        return Err(MetaError::NonFinite);
    }
    for existing in basis.iter_mut() {
        if existing.len() > pivot && existing[pivot] != 0.0 {
            let factor = existing[pivot];
            for c in pivot..existing.len() {
                existing[c] -= factor * row[c];
            }
            if existing.iter().any(|x| !x.is_finite()) {
                return Err(MetaError::NonFinite);
            }
        }
    }
    let insert_at = pivots
        .iter()
        .position(|&p| p > pivot)
        .unwrap_or(basis.len());
    basis.insert(insert_at, row);
    Ok(())
}
