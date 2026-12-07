//! Pre-core sensor calibration and whitening adapters (paper §2.2, §7).
//!
//! Paper §2.2 specifies that the core engine assimilates conditionally
//! independent scalar observations `Yᵢ = hᵢᵀ X_{tᵢ} + εᵢ`, `εᵢ ~ N(0, rᵢ)`:
//!
//! * A known finite sensor offset can be subtracted before constructing the
//!   scalar record ([`remove_offset`], [`observe_with_offset`]).
//! * Correlated simultaneous sensor errors do **not** satisfy the independent
//!   scalar contract directly; they require a valid whitening transformation
//!   whose cost is counted outside the scalar core ([`WhitenedPair`]).

use crate::error::{Error, Result};
use crate::linalg::{cholesky_spd, require_finite_matrix, require_finite_vec, vec_sub, Mat2, Vec2};
use crate::records::Record;
use crate::tolerance::Tolerance;

/// Subtract a known finite sensor bias/offset `offset` from a raw scalar
/// reading `raw_y` (`y = raw_y − offset`, paper §2.2).
pub fn remove_offset(raw_y: f64, offset: f64) -> Result<f64> {
    if !raw_y.is_finite() {
        return Err(Error::NonFinite {
            context: "raw sensor scalar raw_y",
            value: raw_y,
        });
    }
    if !offset.is_finite() {
        return Err(Error::NonFinite {
            context: "sensor offset",
            value: offset,
        });
    }
    let centered = raw_y - offset;
    if !centered.is_finite() {
        return Err(Error::NumericalOverflow {
            context: "offset-removed observation raw_y − offset".into(),
        });
    }
    Ok(centered)
}

/// Build a validated `observe` [`Record`] after removing a known finite sensor
/// offset `offset` (`y = raw_y − offset`, paper §2.2).
pub fn observe_with_offset(tau: f64, raw_y: f64, offset: f64, h: Vec2, r: f64) -> Result<Record> {
    let y = remove_offset(raw_y, offset)?;
    let rec = Record::observe(tau, y, h, r);
    rec.validate_payload()?;
    Ok(rec)
}

/// Result of whitening a correlated 2-channel simultaneous observation
/// `Y = offset + H X_τ + ε`, `ε ~ N(0, R)` (`R = Rᵀ ≻ 0`), into two
/// conditionally independent unit-variance scalar [`Record`]s at timestamp `τ`
/// (paper §2.2, §7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhitenedPair {
    /// Two conditionally independent scalar `observe` records at timestamp `τ`,
    /// each with unit noise variance `r = 1.0`.
    pub records: [Record; 2],
    /// Change-of-variables log-Jacobian `−½ log det R = −(log L₀₀ + log L₁₁)`.
    ///
    /// Adding `log_jacobian` to the sum of the two scalar pre-assimilation
    /// log-densities `ℓ₀ + ℓ₁` yields the exact 2-D joint Gaussian predictive
    /// log-density `log N(y; offset + H m⁻, H P⁻ Hᵀ + R)`.
    pub log_jacobian: f64,
}

impl WhitenedPair {
    /// Whiten a simultaneous 2-channel observation `y ∈ ℝ²` with zero offset
    /// (`Y = H X_τ + ε`, `ε ~ N(0, R)`).
    pub fn whiten(
        tau: f64,
        y: Vec2,
        h_mat: Mat2,
        r_cov: Mat2,
        tolerance: &Tolerance,
    ) -> Result<Self> {
        Self::whiten_with_offset(tau, y, [0.0, 0.0], h_mat, r_cov, tolerance)
    }

    /// Whiten a simultaneous 2-channel observation `y ∈ ℝ²` with known vector
    /// offset `offset ∈ ℝ²` (`Y = offset + H X_τ + ε`, `ε ~ N(0, R)`).
    pub fn whiten_with_offset(
        tau: f64,
        y: Vec2,
        offset: Vec2,
        h_mat: Mat2,
        r_cov: Mat2,
        tolerance: &Tolerance,
    ) -> Result<Self> {
        if !tau.is_finite() {
            return Err(Error::InvalidRecord(
                "record timestamp is not finite".into(),
            ));
        }
        require_finite_vec(&y, "2-channel observation vector y")?;
        require_finite_vec(&offset, "2-channel sensor offset")?;
        require_finite_matrix(&h_mat, "2-channel measurement matrix H")?;
        require_finite_matrix(&r_cov, "2-channel noise covariance R")?;

        if !tolerance.is_symmetric(&r_cov) || !tolerance.is_positive_definite(&r_cov) {
            return Err(Error::InvalidRecord(
                "2-channel noise covariance R must be symmetric positive definite".into(),
            ));
        }

        let l = cholesky_spd(&r_cov).ok_or_else(|| {
            Error::InvalidRecord("failed Cholesky factorization of 2-channel covariance R".into())
        })?;

        let centered = vec_sub(&y, &offset);
        require_finite_vec(&centered, "offset-corrected 2-channel observation")?;

        // Forward substitution: ỹ = L⁻¹ (y − offset), H̃ = L⁻¹ H.
        let y0 = centered[0] / l[0][0];
        let h0 = [h_mat[0][0] / l[0][0], h_mat[0][1] / l[0][0]];

        let y1 = (centered[1] - l[1][0] * y0) / l[1][1];
        let h1 = [
            (h_mat[1][0] - l[1][0] * h0[0]) / l[1][1],
            (h_mat[1][1] - l[1][0] * h0[1]) / l[1][1],
        ];

        let r0 = Record::observe(tau, y0, h0, 1.0);
        let r1 = Record::observe(tau, y1, h1, 1.0);
        r0.validate_payload()?;
        r1.validate_payload()?;

        let log_jacobian = -(l[0][0].ln() + l[1][1].ln());
        if !log_jacobian.is_finite() {
            return Err(Error::NumericalOverflow {
                context: "whitening log-Jacobian −½ log det R".into(),
            });
        }

        Ok(WhitenedPair {
            records: [r0, r1],
            log_jacobian,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{add, apply, inverse_symmetric, mul, sub, transpose};
    use crate::params::ModelParams;
    use crate::Engine;

    #[test]
    fn whitened_pair_matches_exact_2d_multivariate_kalman_update() {
        let tol = Tolerance::default();
        let a = [[0.8, 0.22], [0.22, 0.5]];
        let d = [[0.3, 0.08], [0.08, 0.2]];
        let l = cholesky_spd(&d).unwrap();
        let params = ModelParams::new(
            a,
            [0.1, 0.05],
            l,
            [0.4, -0.1],
            [[0.7, 0.15], [0.15, 0.45]],
            [0.2, -0.12],
            0.0,
        );
        let mut engine = Engine::new(params).unwrap();

        let tau = 0.4;
        let (m_minus, p_minus) = engine.predict(tau, [0.2, -0.12]).unwrap();

        let h_mat = [[1.0, 0.3], [-0.5, 1.1]];
        let r_cov = [[0.25, 0.09], [0.09, 0.18]]; // correlated sensor errors!
        let offset = [0.05, -0.03];
        let raw_y = [0.35, -0.18];

        let wp = WhitenedPair::whiten_with_offset(tau, raw_y, offset, h_mat, r_cov, &tol).unwrap();
        for rec in wp.records {
            engine.process(rec).unwrap();
        }
        let st = engine.state();
        let joint_ll = st.log_likelihood + wp.log_jacobian;

        // Direct 2×2 multivariate Kalman update oracle.
        let y = [raw_y[0] - offset[0], raw_y[1] - offset[1]];
        let hm = apply(&h_mat, &m_minus);
        let nu = [y[0] - hm[0], y[1] - hm[1]];
        let s_mat = add(&mul(&mul(&h_mat, &p_minus), &transpose(&h_mat)), &r_cov);
        let s_inv = inverse_symmetric(&s_mat).unwrap();
        let k_mat = mul(&mul(&p_minus, &transpose(&h_mat)), &s_inv);
        let k_nu = apply(&k_mat, &nu);
        let want_m = [m_minus[0] + k_nu[0], m_minus[1] + k_nu[1]];
        let kh = mul(&k_mat, &h_mat);
        let i_minus_kh = sub(&[[1.0, 0.0], [0.0, 1.0]], &kh);
        let want_p = add(
            &mul(&mul(&i_minus_kh, &p_minus), &transpose(&i_minus_kh)),
            &mul(&mul(&k_mat, &r_cov), &transpose(&k_mat)),
        );
        let ls = cholesky_spd(&s_mat).unwrap();
        let sinv_nu = apply(&s_inv, &nu);
        let quad = nu[0] * sinv_nu[0] + nu[1] * sinv_nu[1];
        let want_ll =
            -(2.0 * std::f64::consts::PI).ln() - (ls[0][0].ln() + ls[1][1].ln()) - 0.5 * quad;

        for (got, want) in st.m.iter().zip(want_m.iter()) {
            assert!((got - want).abs() < 1e-14);
        }
        for (rg, rw) in st.p.iter().zip(want_p.iter()) {
            for (got, want) in rg.iter().zip(rw.iter()) {
                assert!((got - want).abs() < 1e-14);
            }
        }
        assert!((joint_ll - want_ll).abs() < 1e-14);
    }
}
