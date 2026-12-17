//! Safe tensor layout boundary: dimensions, finiteness, and per-site memory are checked here.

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
