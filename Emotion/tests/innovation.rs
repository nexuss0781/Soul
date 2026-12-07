//! Innovation sampling verification (paper §9, item 3).
//!
//! A seeded 100,000-draw experiment checks that samples produced using the
//! computed `Q_Δ` have the expected mean and covariance within the stated
//! absolute tolerances (|mean| ≤ 0.01, |cov − Q| ≤ 0.005). This checks the
//! factor/sampling convention; because the sampling factor is derived from
//! the same `Q`, it is not an independent test of the transition formula.

mod common;

use common::{cholesky, Rng};
use emotion_engine::{Spectral, Tolerance, Transition};

#[test]
fn innovation_samples_match_computed_covariance() {
    let a = [[0.8, 0.22], [0.22, 0.5]];
    let d = [[0.3, 0.08], [0.08, 0.2]];
    let tol = Tolerance::default();
    let spec = Spectral::new(&a, &tol).unwrap();
    let tr = Transition::from_spectral(&spec, &d, 0.9);
    let q = tr.q;

    let l = cholesky(&q).expect("Q is positive definite");
    let mut rng = Rng::new(843217);

    const N: usize = 100_000;
    let mut sx = [0.0; 2];
    let mut sxx = [[0.0; 2]; 2];

    for _ in 0..N {
        // x = L z, z ~ N(0, I) (same factor convention as verify.py).
        let z0 = rng.gauss();
        let z1 = rng.gauss();
        let x0 = l[0][0] * z0;
        let x1 = l[1][0] * z0 + l[1][1] * z1;
        sx[0] += x0;
        sx[1] += x1;
        sxx[0][0] += x0 * x0;
        sxx[0][1] += x0 * x1;
        sxx[1][0] += x1 * x0;
        sxx[1][1] += x1 * x1;
    }

    for i in 0..2 {
        assert!(
            (sx[i] / N as f64).abs() < 0.01,
            "innovation mean {} exceeds tolerance",
            sx[i] / N as f64
        );
        for j in 0..2 {
            assert!(
                (sxx[i][j] / N as f64 - q[i][j]).abs() < 0.005,
                "innovation covariance ({i},{j}) {} vs Q {}",
                sxx[i][j] / N as f64,
                q[i][j]
            );
        }
    }
}
