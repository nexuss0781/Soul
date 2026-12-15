//! C3 executable gates: robust location, saturating scale, calibration, and refusals.

use std::f64::consts::TAU;

use soul_model::meta_cognition::{MetaError, estimator::SaturatingEstimator};

const DELTA: f64 = 0.05;
const PARETO_SHAPE: f64 = 2.5;
const PARETO_MEAN: f64 = PARETO_SHAPE / (PARETO_SHAPE - 1.0);
const PARETO_VARIANCE: f64 = PARETO_SHAPE / (PARETO_SHAPE - 2.0) - PARETO_MEAN * PARETO_MEAN;

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / ((1_u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (TAU * self.uniform()).cos()
    }

    fn pareto(&mut self, shape: f64) -> f64 {
        (1.0 - self.uniform()).powf(-1.0 / shape)
    }
}

fn estimator() -> SaturatingEstimator {
    SaturatingEstimator::new(DELTA).expect("the declared significance level is valid")
}

fn contaminated_zero_mixture(n: usize, fraction: f64, outlier_sd: f64, rng: &mut Rng) -> Vec<f64> {
    (0..n)
        .map(|_| {
            if rng.uniform() < fraction {
                outlier_sd * rng.normal()
            } else {
                0.0
            }
        })
        .collect()
}

fn sample_variance(samples: &[f64]) -> f64 {
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    samples
        .iter()
        .map(|sample| (sample - mean).powi(2))
        .sum::<f64>()
        / samples.len() as f64
}

fn catoni_root(samples: &[f64], variance: f64, alpha: f64) -> (f64, f64) {
    let n = samples.len() as f64;
    let log_delta = (1.0 / alpha).ln();
    let half_width = (2.0 * variance * log_delta / (n - 2.0 * log_delta)).sqrt();
    let a = (2.0 * log_delta / (n * (variance + half_width * half_width))).sqrt();
    let lo = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lower = lo;
    let mut upper = hi;
    for _ in 0..100 {
        let mid = lower + (upper - lower) * 0.5;
        let score = samples
            .iter()
            .map(|sample| psi(a * (sample - mid)))
            .sum::<f64>();
        if score > 0.0 {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    (lower + (upper - lower) * 0.5, half_width)
}

fn psi(x: f64) -> f64 {
    let magnitude = x.abs();
    x.signum() * 0.5 * (magnitude / 0.5 + magnitude * magnitude).ln_1p()
}

#[test]
fn g3_1_two_percent_contamination_certificate_at_n_800() {
    let mut rng = Rng(0xC3_3101);
    let mut violations = 0_u32;
    let repetitions = 1_500_u32;
    for _ in 0..repetitions {
        let samples = contaminated_zero_mixture(800, 0.02, 1.0 / 0.02_f64.sqrt(), &mut rng);
        let estimate = estimator()
            .fit(&samples)
            .expect("finite-variance sample fits");
        violations += u32::from(estimate.location.abs() > estimate.half_width);
    }
    let rate = f64::from(violations) / f64::from(repetitions);
    println!("G3.1 violation rate={rate:.4}, required<=0.1000, runs={repetitions}");
    assert!(rate <= 2.0 * DELTA);
}

#[test]
fn g3_2_appending_a_million_scale_outlier_has_bounded_influence() {
    let mut rng = Rng(0xC3_3202);
    let mut maximum_move = 0.0_f64;
    let repetitions = 600;
    for _ in 0..repetitions {
        let samples: Vec<f64> = (0..400).map(|_| rng.normal()).collect();
        let before = estimator().fit(&samples).expect("Gaussian sample fits");
        let contaminated: Vec<f64> = samples.into_iter().chain(std::iter::once(1.0e6)).collect();
        let after = estimator()
            .fit(&contaminated)
            .expect("a single finite outlier remains admissible");
        maximum_move = maximum_move.max((after.location - before.location).abs());
    }
    println!("G3.2 maximum location move={maximum_move:.6}, reference<=0.2666");
    assert!(maximum_move <= 0.2666);
}

#[test]
fn g3_3_contamination_breakdown_coverage_decreases_monotonically() {
    let mut rng = Rng(0xC3_3303);
    let fractions = [0.05_f64, 0.10, 0.20, 0.40];
    let mut coverage = Vec::with_capacity(fractions.len());
    let repetitions = 400_u32;
    let n = 500.0_f64;
    let log_delta = (1.0 / DELTA).ln();
    let reference_half_width = (2.0 * log_delta / (n - 2.0 * log_delta)).sqrt();
    for fraction in fractions {
        let mut covered = 0_u32;
        for _ in 0..repetitions {
            let samples = contaminated_zero_mixture(500, fraction, 100.0, &mut rng);
            let estimate = estimator().fit(&samples).expect("contaminated sample fits");
            covered += u32::from(estimate.location.abs() <= 5.0 * reference_half_width);
        }
        coverage.push(f64::from(covered) / f64::from(repetitions));
    }
    println!("G3.3 coverage at 5/10/20/40% contamination={coverage:?}");
    assert!(coverage.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn g3_4_saturating_scale_controls_pareto_tail_and_sample_variance_is_negative_control() {
    let mut rng = Rng(0xC3_3404);
    let repetitions = 1_000_u32;
    let n = 800;
    let mut robust_violations = 0_u32;
    let mut sample_variance_violations = 0_u32;
    let mut smallest_scale = f64::INFINITY;
    let mut largest_scale = 0.0_f64;
    for _ in 0..repetitions {
        let samples: Vec<f64> = (0..n)
            .map(|_| rng.pareto(PARETO_SHAPE) - PARETO_MEAN)
            .collect();
        let estimate = estimator()
            .fit(&samples)
            .expect("Pareto(2.5) has finite variance");
        robust_violations += u32::from(estimate.location.abs() > estimate.half_width);
        smallest_scale = smallest_scale.min(estimate.scale);
        largest_scale = largest_scale.max(estimate.scale);

        // Negative control: treating an empirical sample variance as the variance
        // of the mean divides by n twice and loses the finite-variance certificate.
        let empirical_variance = sample_variance(&samples);
        let (wrong_location, wrong_half_width) =
            catoni_root(&samples, empirical_variance / n as f64, DELTA);
        sample_variance_violations += u32::from(wrong_location.abs() > wrong_half_width);
    }
    let robust_rate = f64::from(robust_violations) / f64::from(repetitions);
    let sample_variance_rate = f64::from(sample_variance_violations) / f64::from(repetitions);
    println!(
        "G3.4 Pareto(2.5), variance={PARETO_VARIANCE:.6}: robust-scale violations={robust_rate:.4} (required<=0.1000), sample-variance negative-control violations={sample_variance_rate:.4} (required>0.9000), scale range=[{smallest_scale:.6},{largest_scale:.6}]"
    );
    assert!(robust_rate <= 2.0 * DELTA);
    assert!(sample_variance_rate > 0.90);
}

#[test]
fn g3_5_bisection_brackets_and_converges_for_500_random_starts() {
    let mut rng = Rng(0xC3_3505);
    let mut maximum_iterations = 0_u32;
    for _ in 0..500 {
        let center = (rng.uniform() - 0.5) * 1.0e4;
        let spread = 10.0_f64.powf(-2.0 + 4.0 * rng.uniform());
        let samples: Vec<f64> = (0..64).map(|_| center + spread * rng.normal()).collect();
        let estimate = estimator()
            .fit(&samples)
            .expect("the psi root is bracketed");
        assert!(estimate.location.is_finite());
        assert!(estimate.scale.is_finite() && estimate.scale > 0.0);
        maximum_iterations = maximum_iterations.max(estimate.iterations);
    }
    println!("G3.5 maximum bisection iterations={maximum_iterations}, required<=200, starts=500");
    assert!(maximum_iterations <= 200);
}

#[test]
fn g3_6_scale_calibration_matches_the_closed_form() {
    let mut maximum_error = 0.0_f64;
    for alpha in [0.01_f64, 0.05, 0.1] {
        let expected = (2.0 * (1.0 / alpha).ln()).sqrt();
        let observed = SaturatingEstimator::scale_for(alpha);
        maximum_error = maximum_error.max((observed - expected).abs());
    }
    println!("G3.6 maximum calibration error={maximum_error:.3e}, required<=1e-12");
    assert!(maximum_error <= 1e-12);
}

#[test]
fn g3_7_trade_report_reproduces_proposition_8_4() {
    let report = estimator().trade_report();
    let discrepancies = [
        (report.clean_premium - 0.0035).abs(),
        (report.defence_at_2_percent - 0.2153).abs(),
        (report.defence_at_10_percent - 0.4361).abs(),
    ];
    let maximum_error = discrepancies.into_iter().fold(0.0_f64, f64::max);
    println!(
        "G3.7 clean premium={:.4}, defence@2%={:.4}, defence@10%={:.4}, max error={maximum_error:.3e}",
        report.clean_premium, report.defence_at_2_percent, report.defence_at_10_percent
    );
    assert!(report.clean_premium <= 0.005);
    assert!(report.defence_at_10_percent > 0.40);
    assert!(maximum_error <= 1e-3);
}

#[test]
fn g3_8_halving_tolerance_adds_one_bisection_step() {
    let mut rng = Rng(0xC3_3808);
    let samples: Vec<f64> = (0..128).map(|_| 4.0 + 2.0 * rng.normal()).collect();
    let coarse = estimator()
        .with_tolerance(1e-8)
        .expect("positive relative tolerance is admissible")
        .fit(&samples)
        .expect("coarse bisection converges");
    let fine = estimator()
        .with_tolerance(5e-9)
        .expect("positive relative tolerance is admissible")
        .fit(&samples)
        .expect("fine bisection converges");
    let increment = fine.iterations.abs_diff(coarse.iterations);
    println!(
        "G3.8 coarse/fine iterations={}/{}, difference={increment}, required=1",
        coarse.iterations, fine.iterations
    );
    assert_eq!(increment, 1);
}

#[test]
fn g3_9_every_refusal_is_reachable() {
    let insufficient = vec![0.0; 31];
    assert!(matches!(
        estimator().fit(&insufficient),
        Err(MetaError::InsufficientSamples)
    ));

    let tiny_nonconstant: Vec<f64> = (0..32)
        .map(|index| if index == 31 { 1.0e-300 } else { 0.0 })
        .collect();
    assert!(matches!(
        estimator().fit(&tiny_nonconstant),
        Err(MetaError::ScaleUnavailable)
    ));

    let constant = vec![0.25; 32];
    assert!(matches!(
        estimator().fit(&constant),
        Err(MetaError::BracketFailure)
    ));

    let mut non_finite = vec![0.0; 32];
    non_finite[0] = f64::NAN;
    assert!(matches!(
        estimator().fit(&non_finite),
        Err(MetaError::NonFinite)
    ));

    assert!(matches!(
        SaturatingEstimator::new(1.0),
        Err(MetaError::BadAlpha)
    ));
    assert!(matches!(
        SaturatingEstimator::new(f64::NAN),
        Err(MetaError::BadAlpha)
    ));

    println!(
        "G3.9 refusal coverage: InsufficientSamples, ScaleUnavailable, BracketFailure, NonFinite, BadAlpha all triggered"
    );
}
