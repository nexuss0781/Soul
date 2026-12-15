//! Corollary 8.8 admission and the exact oscillation-norm modulus.

use crate::meta_cognition::types::MetaError;

/// Which rigorous modulus is reported as active for an admitted gain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveBound {
    /// The positivity-free exact oscillation modulus from Theorem 8.7.
    Oscillation,
    /// The Birkhoff coefficient for a strictly-positive gain.
    Birkhoff,
}

/// A gain after both projective well-definedness and expansion declaration checks.
#[derive(Clone, Debug, PartialEq)]
pub struct AdmittedGain {
    matrix: Vec<Vec<f64>>,
    pub rho_star: f64,
    pub rho_birkhoff: Option<f64>,
    pub gain_active_bound: f64,
    pub active_bound: ActiveBound,
    pub gain_expanding: bool,
    pub row_sum_spread: f64,
}

impl AdmittedGain {
    /// The admitted row-major gain matrix.
    pub fn matrix(&self) -> &[Vec<f64>] {
        &self.matrix
    }

    /// Exact closed form `½ max_(i,j) ||Λ_i − Λ_j||₁`, in floating arithmetic.
    pub fn rho_star(matrix: &[Vec<f64>]) -> Result<f64, MetaError> {
        validate_shape(matrix)?;
        let k = matrix.len();
        let mut rho = 0.0_f64;
        for i in 0..k {
            for j in 0..k {
                let distance = (0..k)
                    .map(|c| (matrix[i][c] - matrix[j][c]).abs())
                    .sum::<f64>();
                rho = rho.max(0.5 * distance);
            }
        }
        if rho.is_finite() {
            Ok(rho)
        } else {
            Err(MetaError::NonFinite)
        }
    }
}

/// Admit equal-row-sum gains, refusing undeclared expansion.
///
/// Row-sum spread is the max-minus-min of `Λ1`. The required admission tolerance
/// is exactly `1e-12`; no normalization or correction is applied. Strictly
/// positive gains report `min(ρ⋆, ρ_Birkhoff)` and identify the active bound.
pub fn admit_gain(
    matrix: Vec<Vec<f64>>,
    declare_expanding: bool,
) -> Result<AdmittedGain, MetaError> {
    validate_shape(&matrix)?;
    if matrix.iter().flatten().any(|x| !x.is_finite()) {
        return Err(MetaError::NonFinite);
    }
    let sums: Vec<f64> = matrix.iter().map(|row| row.iter().sum()).collect();
    if sums.iter().any(|x| !x.is_finite()) {
        return Err(MetaError::NonFinite);
    }
    let lo = sums.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let row_sum_spread = hi - lo;
    if !row_sum_spread.is_finite() {
        return Err(MetaError::NonFinite);
    }
    if row_sum_spread > 1.0e-12 {
        return Err(MetaError::RowSumMismatch);
    }

    let rho_star = AdmittedGain::rho_star(&matrix)?;
    let rho_birkhoff = if matrix.iter().flatten().all(|&x| x > 0.0) {
        Some(birkhoff(&matrix))
    } else {
        None
    };
    let (gain_active_bound, active_bound) = match rho_birkhoff {
        Some(b) if b < rho_star => (b, ActiveBound::Birkhoff),
        _ => (rho_star, ActiveBound::Oscillation),
    };
    let gain_expanding = rho_star > 1.0;
    if gain_expanding && !declare_expanding {
        return Err(MetaError::ExpandingUndeclared);
    }
    Ok(AdmittedGain {
        matrix,
        rho_star,
        rho_birkhoff,
        gain_active_bound,
        active_bound,
        gain_expanding,
        row_sum_spread,
    })
}

fn validate_shape(matrix: &[Vec<f64>]) -> Result<(), MetaError> {
    if matrix.is_empty() || matrix.iter().any(|row| row.len() != matrix.len()) {
        return Err(MetaError::ReparameterisationFailure);
    }
    Ok(())
}

fn birkhoff(matrix: &[Vec<f64>]) -> f64 {
    let k = matrix.len();
    let mut diameter = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            for a in 0..k {
                for b in 0..k {
                    let cross = (matrix[i][a].ln() + matrix[j][b].ln()
                        - matrix[i][b].ln()
                        - matrix[j][a].ln())
                    .abs();
                    diameter = diameter.max(cross);
                }
            }
        }
    }
    (diameter / 4.0).tanh()
}
