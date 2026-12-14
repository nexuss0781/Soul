//! C2 executable gates, with independent reference calculations and printed receipts.
use soul_model::meta_cognition::{LogBelief, LogEvidence, MetaError, tempo::TempoEstimator};

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / ((1_u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.uniform()).ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
fn reference(q: f64, r: f64) -> f64 {
    2.0 / (1.0 + (1.0 + 4.0 * r / q).sqrt())
}
fn variance(k: f64, q: f64, r: f64) -> f64 {
    ((1.0 - k).powi(2) * q + k * k * r) / (k * (2.0 - k))
}

#[test]
fn g2_1_closed_form_and_independent_argmin() {
    let mut worst = 0.0_f64;
    for i in 0..=160 {
        let q = 10.0_f64.powf(-6.0 + i as f64 / 20.0);
        let k = TempoEstimator::lambda_star(q, 1.0).unwrap();
        let audit = TempoEstimator::lambda_via_argmin(q, 1.0).unwrap();
        worst = worst.max((k - audit).abs());
        assert!((k - reference(q, 1.0)).abs() <= 1e-14);
        assert!(variance(k, q, 1.0) <= variance(k * 0.99, q, 1.0));
        assert!(variance(k, q, 1.0) <= variance(k + (1.0 - k) * 0.01, q, 1.0));
    }
    println!("G2.1 max closed-form/argmin error={worst:.17e}");
    assert!(worst <= 1e-7);
}

#[test]
fn g2_2_riccati_attracts_from_100_random_initial_states() {
    let mut rng = Rng(2002);
    let mut worst = 0.0_f64;
    for _ in 0..100 {
        let q = 10.0_f64.powf(-6.0 + 8.0 * rng.uniform());
        let mut p = 10.0_f64.powf(-8.0 + 14.0 * rng.uniform());
        for _ in 0..40_000 {
            let s = p + q;
            let k = s / (s + 1.0);
            p = (1.0 - k).powi(2) * s + k * k;
        }
        worst = worst.max((p - TempoEstimator::lambda_star(q, 1.0).unwrap()).abs());
    }
    println!("G2.2 max Riccati fixed-point error={worst:.17e}");
    assert!(worst <= 1e-12);
}

#[test]
fn g2_3_small_noise_asymptotic() {
    let mut worst = 0.0_f64;
    for i in 0..=140 {
        let q = 10.0_f64.powf(-16.0 + i as f64 / 10.0);
        worst = worst.max((TempoEstimator::lambda_star(q, 1.0).unwrap() / q.sqrt() - 1.0).abs());
    }
    println!("G2.3 max asymptotic relative error={worst:.17e}");
    assert!(worst <= 5e-2);
}

#[test]
fn g2_4_whiteness_recovers_six_regimes() {
    let mut worst = 0.0_f64;
    for (i, q) in [1e-4_f64, 1e-3, 1e-2, 0.1, 1.0, 100.0]
        .into_iter()
        .enumerate()
    {
        // Unit-gain predictive residuals y_t-y_{t-1}; candidate filters replay
        // these increments, so each K is evaluated on the SAME observations.
        let mut rng = Rng(4004 + i as u64);
        let mut previous_v = rng.normal();
        let residuals: Vec<_> = (0..2_000_000)
            .map(|_| {
                let w = q.sqrt() * rng.normal();
                let v = rng.normal();
                let dy = w + v - previous_v;
                previous_v = v;
                dy
            })
            .collect();
        let (qh, rh) = TempoEstimator::estimate_from_residuals(&residuals).unwrap();
        let measured = TempoEstimator::lambda_star(qh, rh).unwrap();
        let expected = reference(q, 1.0);
        let error = (measured - expected).abs();
        println!(
            "G2.4 q/r={q:e}: expected={expected:.12}, measured={measured:.12}, error={error:.17e}, q_hat={qh:.9}, r_hat={rh:.9}"
        );
        worst = worst.max(error);
    }
    println!("G2.4 max gain error={worst:.17e}");
    assert!(worst <= 0.002);
}

#[test]
fn g2_5_log_modulus_identity_5000_adapted_sequences() {
    let mut rng = Rng(5005);
    let mut worst = 0.0_f64;
    for _ in 0..5000 {
        let n = 5 + (295.0 * rng.uniform()) as usize;
        let mut estimator = TempoEstimator::default();
        let mut sum = 0.0_f64;
        let mut state = 0.0_f64;
        for _ in 0..n {
            let lambda = 0.01 + 0.98 * (rng.uniform() + state.abs()).fract();
            state = (1.0 - lambda) * state + lambda * (2.0 * rng.uniform() - 1.0);
            sum += (-lambda).ln_1p();
            estimator.observe_tempo(lambda).unwrap();
        }
        let reconstructed = n as f64 * (-estimator.effective_tempo()).ln_1p();
        worst = worst.max((reconstructed - sum).abs() / sum.abs());
    }
    println!("G2.5 max relative log-modulus error={worst:.17e}, sequences=5000");
    assert!(worst <= 1e-14);
}

#[test]
fn g2_6_floor_without_a_slew_limit_3000_paths() {
    let mut rng = Rng(6006);
    let mut worst = 0.0_f64;
    for path in 0..3000 {
        let mut d = 0.0;
        let mut belief = LogBelief::from_logits([0.0, 0.0]).unwrap();
        for t in 0..200 {
            let lambda = match (path % 4, t % 2) {
                (0, 0) => 0.0,
                (0, _) => 1.0,
                (1, 0) => 0.001,
                (1, _) => 0.999,
                _ => rng.uniform(),
            };
            let c = match (rng.uniform() * 3.0) as usize {
                0 => -1.0,
                1 => 1.0,
                _ => 0.0,
            };
            d = (1.0 - lambda) * d + lambda * c;
            worst = worst.min(d);
            assert!(d >= -1.0);
            belief
                .temper(&LogEvidence::new([0.0, c]).unwrap(), lambda, 1.0)
                .unwrap();
            assert!(belief.floor_ok(1.0));
        }
    }
    println!("G2.6 minimum margin={worst:.17e}, paths=3000, breaches=0");
}

#[test]
fn g2_7_underflow_and_exponentiated_identity_200000_epochs() {
    let target = 0.378484_f64;
    let a = 0.2;
    let b = 1.0 - (1.0 - target).powi(2) / (1.0 - a);
    let mut estimator = TempoEstimator::default();
    let mut product = 1.0_f64;
    for t in 0..4000 {
        let lambda = if t % 2 == 0 { a } else { b };
        estimator.observe_tempo(lambda).unwrap();
        product *= 1.0 - lambda;
    }
    let naive = 1.0 - product.powf(1.0 / 4000.0);
    println!(
        "G2.7(a) log-space={:.12}, product={product}, naive={naive}",
        estimator.effective_tempo()
    );
    assert!((estimator.effective_tempo() - target).abs() <= 1e-6);
    assert_eq!(product, 0.0);
    assert_eq!(naive, 1.0);

    let mut rng = Rng(7007);
    let mut worst = 0.0_f64;
    let mut epochs = 0;
    for path in 0..1000 {
        let mut estimator = TempoEstimator::default();
        let mut log_sum = 0.0;
        let mut state = 0.0_f64;
        for t in 0..200 {
            let sampled = 0.01 + 0.98 * (rng.uniform() + state.abs()).fract();
            // Preserve the exact path that exposed the original f64 gate defect.
            let lambda = if path == 0 {
                if t % 2 == 0 { 0.1 } else { 0.9 }
            } else {
                sampled
            };
            state = (1.0 - lambda) * state + lambda * (2.0 * rng.uniform() - 1.0);
            estimator.observe_tempo(lambda).unwrap();
            log_sum += (-lambda).ln_1p();
            epochs += 1;
        }
        let expected = log_sum.exp();
        let actual = (1.0 - estimator.effective_tempo()).powi(200);
        worst = worst.max((actual - expected).abs() / expected);
    }
    println!("G2.7(b) max relative exponentiated error={worst:.17e}, epochs={epochs}");
    assert!(epochs >= 200_000);
    assert!(worst <= 1e-13);
}

#[test]
fn g2_8_reference_and_direct_production_update() {
    let mut estimator = TempoEstimator::default();
    let k = estimator.update(0.01, 1.0).unwrap();
    println!(
        "G2.8 reference tempo={k:.17}, error={:.17e}",
        (k - 0.095125).abs()
    );
    assert!((k - 0.095125).abs() <= 1e-6);
    assert_eq!(estimator.lambda(), k);
    assert_eq!(estimator.log_modulus(), 0.0);
    assert_eq!(
        estimator.update(100.0, 1.0).unwrap(),
        TempoEstimator::lambda_star(100.0, 1.0).unwrap()
    );
    assert_eq!(estimator.update(0.0, 1.0).unwrap(), 0.0);
}

#[test]
fn g2_9_effective_tempo_within_path_extremes() {
    let mut rng = Rng(9009);
    for path in 0..5000 {
        let mut estimator = TempoEstimator::default();
        let mut lo = 1.0_f64;
        let mut hi = 0.0_f64;
        for _ in 0..200 {
            let lambda = if path == 0 { 0.0 } else { rng.uniform() };
            estimator.observe_tempo(lambda).unwrap();
            lo = lo.min(lambda);
            hi = hi.max(lambda);
            assert!(estimator.effective_tempo() >= lo);
            assert!(estimator.effective_tempo() <= hi);
        }
    }
    for lambda in [f64::from_bits(1), 1e-200, 0.1, 0.4, 0.9, 1.0 - f64::EPSILON] {
        let mut estimator = TempoEstimator::default();
        for _ in 0..200 {
            estimator.observe_tempo(lambda).unwrap();
            assert_eq!(estimator.effective_tempo(), lambda);
        }
    }
    println!("G2.9 paths=5000 plus six constant paths, prefix range violations=0");
}

#[test]
fn g2_10_all_four_refusals_are_transactional() {
    let mut estimator = TempoEstimator::default();
    estimator.update(0.01, 1.0).unwrap();
    estimator.observe_tempo(0.4).unwrap();
    let before = (
        estimator.lambda(),
        estimator.log_modulus(),
        estimator.effective_tempo(),
    );
    for (q, r) in [
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
    ] {
        assert_eq!(estimator.update(q, r), Err(MetaError::BadDesignPoint));
        assert_eq!(
            TempoEstimator::lambda_via_argmin(q, r),
            Err(MetaError::BadDesignPoint)
        );
    }
    for k in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(estimator.observe_tempo(k), Err(MetaError::BadTempo));
    }
    assert_eq!(estimator.observe_tempo(1.0), Err(MetaError::NonFinite));
    assert_eq!(
        TempoEstimator::estimate_from_residuals(&[0.0; 31]),
        Err(MetaError::InsufficientResiduals)
    );
    assert_eq!(
        TempoEstimator::estimate_from_residuals(&[f64::NAN; 32]),
        Err(MetaError::NonFinite)
    );
    assert_eq!(
        (
            estimator.lambda(),
            estimator.log_modulus(),
            estimator.effective_tempo()
        ),
        before
    );
    println!(
        "G2.10 BadDesignPoint, BadTempo, NonFinite, InsufficientResiduals: all triggered; state unchanged"
    );
}

#[test]
fn full_finite_design_domain_and_residual_degeneracies() {
    for scale in [f64::MIN_POSITIVE, 1e-200, 1.0, 1e200, f64::MAX] {
        assert!(
            (TempoEstimator::lambda_star(scale, scale).unwrap() - reference(1.0, 1.0)).abs()
                <= 1e-15
        );
    }
    assert_eq!(TempoEstimator::lambda_star(0.0, f64::from_bits(1)), Ok(0.0));
    assert!(
        TempoEstimator::lambda_star(f64::MAX, f64::from_bits(1))
            .unwrap()
            .is_finite()
    );
    assert!(TempoEstimator::lambda_star(f64::from_bits(1), f64::MAX).unwrap() > 0.0);
    assert_eq!(
        TempoEstimator::estimate_from_residuals(&[0.0; 32]),
        Err(MetaError::BadDesignPoint)
    );
    assert_eq!(
        TempoEstimator::estimate_from_residuals(&[f64::MAX; 32]),
        Err(MetaError::NonFinite)
    );
    let empty = TempoEstimator::default();
    assert_eq!(empty.effective_tempo(), 0.0);
    assert_eq!(empty.lambda(), 0.0);
}
