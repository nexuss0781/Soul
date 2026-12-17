//! The sole audited indexing kernel. All shape, rank, finiteness, and allocation
//! checks are performed by the safe `Mps::contract` boundary before entry.

use super::layout::{MEMORY_BUDGET_BYTES, SiteTensor};
use crate::meta_cognition::types::MetaError;
use std::cell::Cell;

thread_local! { static KERNEL_INVOCATIONS: Cell<usize> = const { Cell::new(0) }; }

/// Number of kernel entries observed by the conformance audit on this thread.
pub fn kernel_invocations() -> usize {
    KERNEL_INVOCATIONS.with(Cell::get)
}

/// Contract two aligned local cores into the paired physical alphabet.
///
/// The validated flattened inputs are traversed with unchecked indexing. The
/// output vector is fully pre-sized from checked products by the safe boundary.
#[allow(unsafe_code)]
pub(super) fn contract_site(a: &SiteTensor, b: &SiteTensor) -> Result<SiteTensor, MetaError> {
    KERNEL_INVOCATIONS.with(|count| count.set(count.get() + 1));
    let physical = a
        .physical
        .checked_mul(b.physical)
        .ok_or(MetaError::MemoryBudget)?;
    let len = a
        .left
        .checked_mul(physical)
        .and_then(|x| x.checked_mul(a.right))
        .ok_or(MetaError::MemoryBudget)?;
    let mut out = vec![0.0_f64; len];
    // SAFETY: `Mps::contract` checks both core lengths, equal left/right bonds,
    // finite values, checked output products, output budget, and rank invariants
    // before calling this function. The loops below range strictly over those
    // dimensions; every flattened index is bounded by the corresponding checked
    // product, and `out` was allocated to exactly that length.
    unsafe {
        let a_ptr = a.data.as_ptr();
        let b_ptr = b.data.as_ptr();
        let o_ptr = out.as_mut_ptr();
        for l in 0..a.left {
            for pa in 0..a.physical {
                for pb in 0..b.physical {
                    for r in 0..a.right {
                        let ai = (l * a.physical + pa) * a.right + r;
                        let bi = (l * b.physical + pb) * b.right + r;
                        let oi = (l * physical + pa * b.physical + pb) * a.right + r;
                        *o_ptr.add(oi) = *a_ptr.add(ai) * *b_ptr.add(bi);
                    }
                }
            }
        }
    }
    SiteTensor::new(a.left, physical, a.right, out)
}

/// Safe reference implementation used by the conformance gates.
pub fn contract_site_reference(a: &SiteTensor, b: &SiteTensor) -> Result<SiteTensor, MetaError> {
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
    if len
        .checked_mul(std::mem::size_of::<f64>())
        .filter(|&n| n <= MEMORY_BUDGET_BYTES)
        .is_none()
    {
        return Err(MetaError::MemoryBudget);
    }
    let mut out = vec![0.0_f64; len];
    for l in 0..a.left {
        for pa in 0..a.physical {
            for pb in 0..b.physical {
                for r in 0..a.right {
                    let ai = (l * a.physical + pa) * a.right + r;
                    let bi = (l * b.physical + pb) * b.right + r;
                    let oi = (l * physical + pa * b.physical + pb) * a.right + r;
                    out[oi] = a.data[ai] * b.data[bi];
                }
            }
        }
    }
    SiteTensor::new(a.left, physical, a.right, out)
}
