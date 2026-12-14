//! C4 — the e-process alarm's gate. Every item in the C4 prompt is a test and
//! prints its measured value. The Monte Carlo streams use a fixed, local
//! SplitMix64 sampler so debug and release runs are reproducible without a
//! statistical dependency.

use soul_model::meta_cognition::{MetaError, alarm::EProcess};

const ALPHA: f64 = 0.05;
const NULL_VARIANCE: f64 = 1.0;

/// SplitMix64 with Box–Muller normals; each test owns its own deterministic stream.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

fn null_false_alarms(lambda: f64, runs: usize, steps: usize, rng: &mut Rng) -> (usize, f64) {
    let mut alarm_count = 0usize;
    for _ in 0..runs {
        let mut process = EProcess::new(ALPHA, lambda, 0.0, NULL_VARIANCE)
            .expect("the null e-process parameters are valid");
        let mut hit = false;
        for _ in 0..steps {
            process
                .observe(rng.normal())
                .expect("a Gaussian null residual keeps the statistic finite");
            if process.alarmed() {
                hit = true;
                break;
            }
        }
        alarm_count += usize::from(hit);
    }
    (alarm_count, alarm_count as f64 / runs as f64)
}

/// G4.1 — a single anytime-valid test under H0, at the reference run count.
#[test]
fn g4_1_ville_false_alarm_rate_at_every_horizon() {
    let mut rng = Rng::new(0xFA04_0001);
    let (alarms, rate) = null_false_alarms(0.2, 3_000, 3_000, &mut rng);
    println!("G4.1 H0: alarms={alarms}/3000, empirical={rate:.4}, required <= {ALPHA:.2}");
    assert!(
        rate <= ALPHA,
        "G4.1 false-alarm rate {rate:.4} exceeds {ALPHA:.2}"
    );
}

/// G4.2 — repeat the anytime test across the adversarial lambda grid and retain
/// the worst empirical rate, as in the S8 reference experiment.
#[test]
fn g4_2_opportunistic_retesting_across_lambda() {
    let mut rng = Rng::new(0xFA04_0002);
    let mut measurements = Vec::new();
    for lambda in [0.05, 0.2, 0.5] {
        let (alarms, rate) = null_false_alarms(lambda, 2_000, 2_000, &mut rng);
        measurements.push((lambda, alarms, rate));
    }
    let worst = measurements
        .iter()
        .map(|(_, _, rate)| *rate)
        .fold(0.0_f64, f64::max);
    println!("G4.2 lambda sweep (lambda, alarms/2000, rate): {measurements:?}");
    println!("G4.2 maximum empirical false-alarm rate={worst:.4}, required <= {ALPHA:.2}");
    assert!(
        worst <= ALPHA,
        "G4.2 opportunistic maximum {worst:.4} exceeds {ALPHA:.2}"
    );
}

/// G4.3 — Gaussian residuals shift from N(0, 1) to N(delta, 1). With
/// lambda=delta/5, the expected log-e drift is 0.18*delta^2, giving the
/// specified inverse-square delay at alpha=0.05.
#[test]
fn g4_3_detection_delay_obeys_inverse_square_law() {
    let mut rng = Rng::new(0xFA04_0003);
    for delta in [0.5, 1.0, 2.0] {
        let lambda = delta / 5.0;
        let mut formula_probe = EProcess::new(ALPHA, lambda, 0.0, NULL_VARIANCE).unwrap();
        for _ in 0..3 {
            formula_probe.observe(delta).unwrap();
        }
        let expected_log_e = 3.0 * (lambda * delta - 0.5 * lambda * lambda * NULL_VARIANCE);
        assert!((formula_probe.log_statistic() - expected_log_e).abs() <= 1e-12);

        let mut delays = Vec::with_capacity(3_000);
        for _ in 0..3_000 {
            let mut process = EProcess::new(ALPHA, lambda, 0.0, NULL_VARIANCE).unwrap();
            assert_eq!(process.consumed_level(), 1.0);
            let mut delay = 0usize;
            while !process.alarmed() {
                process.observe(delta + rng.normal()).unwrap();
                delay += 1;
            }
            assert!(process.consumed_level() <= ALPHA * (1.0 + 1e-12));
            delays.push(delay);
        }
        delays.sort_unstable();
        let median_delay = 0.5 * (delays[1_499] as f64 + delays[1_500] as f64);
        let scaled_delay = delta * delta * median_delay;
        println!(
            "G4.3 delta={delta:.1}, lambda={lambda:.2}, median_delay={median_delay:.1}, delta^2*median_delay={scaled_delay:.2}, target=16 +/- 25%"
        );
        assert!(
            (12.0..=20.0).contains(&scaled_delay),
            "G4.3 delta={delta} gives delta^2*median_delay={scaled_delay:.2}, outside [12, 20]"
        );
    }
}

/// G4.4 — 5000 positive-drift updates stay finite in log space, while the direct
/// e-value representation overflows as expected.
#[test]
fn g4_4_log_space_survives_direct_e_value_overflow() {
    let lambda = 0.2;
    let step_log_gain = lambda - 0.5 * lambda * lambda * NULL_VARIANCE;
    let factor = step_log_gain.exp();
    let mut process = EProcess::new(ALPHA, lambda, 0.0, NULL_VARIANCE).unwrap();
    let mut direct_e = 1.0_f64;
    for _ in 0..5_000 {
        process.observe(1.0).unwrap();
        direct_e *= factor;
    }
    let log_e = process.log_statistic();
    println!(
        "G4.4 after 5000 epochs: log_e={log_e:.1} (finite={}), direct_E={direct_e}, direct_overflow={} ",
        log_e.is_finite(),
        direct_e.is_infinite()
    );
    assert!(log_e.is_finite());
    assert!(direct_e.is_infinite() && direct_e.is_sign_positive());
}

/// G4.5 — a healthy learner's transient error rate is not the null stream. Its
/// residuals remain centered through two regime switches and do not raise C4.
#[test]
fn g4_5_error_stream_alarms_but_residual_stream_stays_silent() {
    let error_stream = [
        1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, // 8/10 errors
        1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // 4/10 errors
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // 1/10 errors
    ];
    let mut error_process = EProcess::new(ALPHA, 0.5, 0.0, NULL_VARIANCE).unwrap();
    let mut error_alarm_epoch = None;
    for (index, error) in error_stream.into_iter().enumerate() {
        error_process.observe(error).unwrap();
        if error_process.alarmed() {
            error_alarm_epoch = Some(index + 1);
            break;
        }
    }

    let mut residual_process = EProcess::new(ALPHA, 0.5, 0.0, NULL_VARIANCE).unwrap();
    let mut maximum_log_e = f64::NEG_INFINITY;
    for epoch in 0..1_500 {
        let regime = epoch / 500;
        let within_regime = epoch % 500;
        let amplitude = match regime {
            0 => 1.0,
            1 => 0.5,
            _ => 0.75,
        };
        let residual = if within_regime % 2 == 0 {
            amplitude
        } else {
            -amplitude
        };
        residual_process.observe(residual).unwrap();
        maximum_log_e = maximum_log_e.max(residual_process.log_statistic());
        assert!(
            !residual_process.alarmed(),
            "the centered residual stream alarmed at epoch {}",
            epoch + 1
        );
    }
    let error_alarm_epoch = error_alarm_epoch.expect("the transient error stream must alarm");
    println!(
        "G4.5 error-stream first alarm={error_alarm_epoch} (required <= 30); residual max_log_e={maximum_log_e:.3}, final_log_e={:.3}, epochs=1500, switches=2 (required silent)",
        residual_process.log_statistic()
    );
    assert!(error_alarm_epoch <= 30);
    assert!(!residual_process.alarmed());
}

/// G4.6 — a non-finite proposed statistic refuses transactionally and does not
/// clear or partially update any already accumulated evidence.
#[test]
fn g4_6_non_finite_update_preserves_state() {
    let mut process = EProcess::new(ALPHA, 2.0, 0.0, NULL_VARIANCE).unwrap();
    process.observe(0.0).unwrap();
    let before_log = process.log_statistic();
    let before_alarm = process.alarmed();
    let before_level = process.consumed_level();

    assert_eq!(process.observe(f64::MAX), Err(MetaError::NonFinite));
    assert_eq!(process.log_statistic(), before_log);
    assert_eq!(process.alarmed(), before_alarm);
    assert_eq!(process.consumed_level(), before_level);
    println!(
        "G4.6 rejected the overflowing update; log_e={before_log:.3}, consumed_level={before_level:.6}, state_unchanged=true"
    );
}

/// G4.7 — every C4 refusal is reachable through its specified invalid input.
#[test]
fn g4_7_all_c4_refusals_are_reachable() {
    assert_eq!(
        EProcess::new(0.0, 0.2, 0.0, NULL_VARIANCE).err(),
        Some(MetaError::BadAlpha)
    );
    assert_eq!(
        EProcess::new(0.05, 0.2, 0.0, 0.0).err(),
        Some(MetaError::BadVariance)
    );
    assert_eq!(
        EProcess::new(0.05, -0.2, 0.0, NULL_VARIANCE).err(),
        Some(MetaError::BadTempo)
    );
    assert_eq!(
        EProcess::new(f64::NAN, 0.2, 0.0, NULL_VARIANCE).err(),
        Some(MetaError::BadAlpha)
    );
    assert_eq!(
        EProcess::new(0.05, 0.2, 0.0, f64::INFINITY).err(),
        Some(MetaError::BadVariance)
    );
    assert_eq!(
        EProcess::new(0.05, f64::NAN, 0.0, NULL_VARIANCE).err(),
        Some(MetaError::BadTempo)
    );

    let mut process = EProcess::new(ALPHA, 2.0, 0.0, NULL_VARIANCE).unwrap();
    assert_eq!(process.observe(f64::MAX), Err(MetaError::NonFinite));
    println!("G4.7 reached BadAlpha, BadVariance, BadTempo, and NonFinite");
}
