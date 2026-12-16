//! C6 executable gates: the closed-form ceiling, γ-independence, drift
//! monotonicity, admission, the mandatory negative test, ECE, bracket safety,
//! the no-teacher default, refit-on-detection, iteration counting, and refusals.

use std::sync::OnceLock;

use soul_model::meta_cognition::{MetaError, calibrator::Calibrator};

/// The tempo used by the reference instrument (`Papers.md` Thm 2.9).
const LAMBDA: f64 = 0.095125;

/// Number of samples in the γ-study shared by G6.1 and G6.2.
const STUDY_N: usize = 150_000;

/// The drift ladder used by G6.3.
const DRIFT_STEPS: [f64; 6] = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// The two-hypothesis tempered engine of `SPEC_03_CALIBRATION.py`: an AR(1)
/// margin with signal mean `±g²/2`, variance `λg²/(2−λ)`, and optional drift.
/// Returns `(margins, hit)` where `hit` is the teacher's agreement indicator.
fn stream(n: usize, gamma: f64, drift: f64, seed: u64) -> (Vec<f64>, Vec<bool>) {
    let mut rng = Rng::new(seed);
    let mut truth = false;
    let mut d = 0.0;
    let mut margins = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        if rng.uniform() < drift {
            truth = !truth;
        }
        let mean = if truth { 0.0 } else { gamma };
        let observation = rng.normal() + mean;
        d = (1.0 - LAMBDA) * d
            + LAMBDA * (-0.5 * ((observation - gamma).powi(2) - observation * observation));
        let margin = d.abs();
        let hit = (d > 0.0) == !truth;
        margins.push(margin);
        labels.push(hit);
    }
    (margins, labels)
}

fn fit_tau(margins: &[f64], labels: &[bool]) -> f64 {
    let mut calibrator = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    let tau = calibrator
        .fit(labels, margins)
        .expect("the calibration bracket exists");
    assert!(tau.is_finite() && tau > 0.0);
    tau
}

/// The five-contrast, six-seed study shared by G6.1 and G6.2.
fn gamma_study() -> &'static Vec<Vec<f64>> {
    static STUDY: OnceLock<Vec<Vec<f64>>> = OnceLock::new();
    STUDY.get_or_init(|| {
        [0.10, 0.20, 0.50, 1.00, 1.50]
            .iter()
            .map(|&gamma| {
                (0..6)
                    .map(|seed_index| {
                        let seed = (1000.0 * gamma) as u64 + seed_index as u64;
                        let (margins, labels) = stream(STUDY_N, gamma, 0.0, seed);
                        fit_tau(&margins, &labels)
                    })
                    .collect()
            })
            .collect()
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn population_sd(values: &[f64]) -> f64 {
    let m = mean(values);
    (values.iter().map(|x| (x - m).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

/// Expected calibration error over `nb` equal-width confidence bins.
fn ece(tau: f64, margins: &[f64], labels: &[bool], nb: usize) -> f64 {
    let mut sum_p = vec![0.0_f64; nb];
    let mut sum_z = vec![0.0_f64; nb];
    let mut counts = vec![0_usize; nb];
    for (&margin, &label) in margins.iter().zip(labels) {
        let p = sigmoid(tau * margin);
        let bin = ((p * nb as f64) as usize).min(nb - 1);
        sum_p[bin] += p;
        sum_z[bin] += if label { 1.0 } else { 0.0 };
        counts[bin] += 1;
    }
    let n = margins.len() as f64;
    (0..nb)
        .filter(|&bin| counts[bin] > 20)
        .map(|bin| {
            let mean_p = sum_p[bin] / counts[bin] as f64;
            let mean_z = sum_z[bin] / counts[bin] as f64;
            (mean_p - mean_z).abs() * counts[bin] as f64 / n
        })
        .sum()
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[test]
fn g61_gamma_independence() {
    let study = gamma_study();
    let means: Vec<f64> = study.iter().map(|row| mean(row)).collect();
    let sds: Vec<f64> = study.iter().map(|row| population_sd(row)).collect();
    let within = mean(&sds);
    let between = population_sd(&means);
    let ratio = between / within;
    println!(
        "G6.1: between-contrast sd {between:.3} / within-contrast sd {within:.3} = {ratio:.3} (required <= 1.2)"
    );
    assert!(ratio <= 1.2, "between/within ratio {ratio} exceeds 1.2");
}

#[test]
fn g62_pooled_vs_ceiling() {
    let study = gamma_study();
    let pooled = mean(&study.iter().flatten().copied().collect::<Vec<_>>());
    let ceiling = Calibrator::ceiling(LAMBDA).expect("the closed form is defined");
    let relative = (pooled - ceiling).abs() / ceiling;
    println!(
        "G6.2: pooled tau-hat {pooled:.3} vs ceiling {ceiling:.3}; relative difference {:.2} (required <= 5%)",
        relative * 100.0
    );
    assert!(
        relative <= 0.05,
        "pooled estimate is {relative:.3} of the ceiling away"
    );
}

#[test]
fn g63_drift_monotone() {
    let mut taus = Vec::new();
    for &drift in &DRIFT_STEPS {
        let (margins, labels) = stream(STUDY_N, 1.5, drift, 2);
        taus.push(fit_tau(&margins, &labels));
    }
    println!("G6.3: drift ladder = {taus:?}");
    for pair in taus.windows(2) {
        assert!(
            pair[0] > pair[1],
            "tau did not strictly decrease at drift {pair:?}"
        );
    }
}

#[test]
fn g64_ceiling_rejects_bad_fits() {
    let ceiling = Calibrator::ceiling(LAMBDA).expect("the closed form is defined");
    let (margins, labels) = stream(120_000, 0.5, 1e-3, 42);
    let healthy = fit_tau(&margins, &labels);
    println!("G6.4: healthy refit = {healthy:.3} (ceiling {ceiling:.3})");
    assert!(healthy <= ceiling * 1.05);

    let mut inflated = labels.clone();
    let half = inflated.len() / 2;
    inflated[..half].fill(true);
    let inflated_tau = fit_tau(&margins, &inflated);
    let deflated: Vec<f64> = margins.iter().map(|x| x / 8.0).collect();
    let deflated_tau = fit_tau(&deflated, &labels);
    println!(
        "G6.4: over-claimed labels -> {inflated_tau:.3}; deflated margins -> {deflated_tau:.3}"
    );

    let calibrator = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    assert_eq!(calibrator.admit(19.27, 0.05), Ok(19.27));
    assert!(matches!(
        calibrator.admit(27.8, 0.05),
        Err(MetaError::AboveCeiling)
    ));
    assert!(matches!(
        calibrator.admit(154.1, 0.05),
        Err(MetaError::AboveCeiling)
    ));
    assert!(matches!(
        calibrator.admit(inflated_tau, 0.05),
        Err(MetaError::AboveCeiling)
    ));
    assert!(matches!(
        calibrator.admit(deflated_tau, 0.05),
        Err(MetaError::AboveCeiling)
    ));
}

#[test]
fn g65_gamma_form_fails_held_out() {
    // The refuted law is tau_old(gamma) = (1 - lambda) / (lambda * gamma).
    // Hold out five contrasts spanning the range; a trial fails when the old
    // law's temperature misses the fitted one by more than 40%.
    let contrasts = [0.50, 0.75, 1.00, 1.25, 1.50];
    let trials_per_contrast = 20;
    let mut failures = 0;
    let mut total = 0;
    for (contrast_index, &gamma) in contrasts.iter().enumerate() {
        let mut contrast_failures = 0;
        for trial in 0..trials_per_contrast {
            let seed = 7_000 + (contrast_index * trials_per_contrast + trial) as u64;
            let (margins, labels) = stream(50_000, gamma, 0.0, seed);
            let tau_hat = fit_tau(&margins, &labels);
            let old = (1.0 - LAMBDA) / (LAMBDA * gamma);
            let relative = (old - tau_hat).abs() / tau_hat;
            if relative > 0.40 {
                failures += 1;
                contrast_failures += 1;
            }
            total += 1;
        }
        println!(
            "G6.5: gamma={gamma:.2} -> {contrast_failures}/{trials_per_contrast} trials fail by >40%"
        );
    }
    let rate = failures as f64 / total as f64;
    println!(
        "G6.5: {failures}/{total} = {:.1}% held-out trials fail the gamma-form (required >= 40%)",
        rate * 100.0
    );
    assert!(
        rate >= 0.40,
        "the gamma-form failed only {rate:.1}% of held-out trials"
    );
}

#[test]
fn g66_ece_fitted_beats_alternatives() {
    let contrasts = [0.25, 0.50, 1.00, 1.50, 2.00, 3.00];
    let mut wins = 0;
    for &gamma in &contrasts {
        let seed = (100.0 * gamma) as u64 + 7;
        let (margins, labels) = stream(STUDY_N, gamma, 0.0, seed);
        let all_hits = labels.iter().all(|&label| label);
        let tau_hat = if all_hits {
            // At high contrast the stationary margin is almost surely on the
            // correct side; the MLE is at infinity and its limiting ECE is 0.
            f64::INFINITY
        } else {
            fit_tau(&margins, &labels)
        };
        let old = (1.0 - LAMBDA) / (LAMBDA * gamma);
        let e_fit = if all_hits {
            0.0
        } else {
            ece(tau_hat, &margins, &labels, 15)
        };
        let e_old = ece(old, &margins, &labels, 15);
        let e_fixed = ece(19.0, &margins, &labels, 15);
        println!(
            "G6.6: gamma={gamma:.2} tau-hat={tau_hat:.3} ECE fit={e_fit:.5} gamma-form={e_old:.5} hard-19={e_fixed:.5}"
        );
        wins += usize::from(e_fit <= e_old.max(e_fixed));
    }
    println!("G6.6: fitted temperature wins {wins}/6 contrasts");
    assert_eq!(
        wins, 6,
        "the fitted temperature must not be worse than both alternatives"
    );
}

#[test]
fn g67_bracket_holds_over_500_buffers() {
    let mut rng = Rng::new(2024);
    for index in 0..500 {
        let n = 1_000 + (rng.next() % 5_000) as usize;
        let gamma = 0.5 + rng.uniform() * 0.4;
        let drift = if index % 10 == 0 { 1e-3 } else { 0.0 };
        let (margins, labels) = stream(n, gamma, drift, 10_000 + index as u64);
        let tau = fit_tau(&margins, &labels);
        assert!(tau.is_finite() && tau > 0.0 && tau <= 1e12);
    }
    println!("G6.7: 500/500 buffers fitted without exception; every tau in (0, 1e12]");
}

#[test]
fn g68_no_teacher_default() {
    let mut calibrator = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    assert!(calibrator.is_default());
    assert_eq!(calibrator.tau(), 1.0);
    assert!(matches!(calibrator.fit(&[], &[]), Err(MetaError::NoLabels)));
    assert!(calibrator.is_default());
    assert_eq!(calibrator.tau(), 1.0);

    let (margins, labels) = stream(10_000, 1.0, 0.0, 1);
    let mut fitted = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    fitted
        .fit(&labels, &margins)
        .expect("the labels are identifiable");
    assert!(!fitted.is_default());
    assert_ne!(fitted.tau(), 1.0);
}

#[test]
fn g69_refit_on_detection_beats_stale() {
    let (pre_margins, pre_labels) = stream(150_000, 0.5, 0.0, 11);
    let stale_tau = fit_tau(&pre_margins, &pre_labels);
    let (post_margins, post_labels) = stream(150_000, 1.5, 1e-3, 22);
    let refit_tau = fit_tau(&post_margins, &post_labels);
    let stale_ece = ece(stale_tau, &post_margins, &post_labels, 15);
    let refit_ece = ece(refit_tau, &post_margins, &post_labels, 15);
    let ratio = stale_ece / refit_ece;
    println!(
        "G6.9: pre-shift tau={stale_tau:.3}, post-shift refit tau={refit_tau:.3}; ECE stale={stale_ece:.5} refit={refit_ece:.5} ratio={ratio:.2}"
    );
    assert!(
        refit_tau < stale_tau,
        "the post-shift temperature must move down"
    );
    assert!(ratio >= 6.0, "stale temperature is only {ratio:.2}x worse");
}

#[test]
fn g610_iteration_count_is_logarithmic() {
    let (margins, labels) = stream(20_000, 1.0, 0.0, 123);
    let mut small = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    let small_tau = small.fit(&labels, &margins).expect("the bracket exists");
    let small_iterations = small.iterations();

    // Scaling every margin by 1e-6 scales the temperature by 1e6. A
    // logarithmic bisection must add about log2(1e6) ≈ 19.9 refinements.
    let scaled: Vec<f64> = margins.iter().map(|x| x / 1e6).collect();
    let mut large = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    let large_tau = large.fit(&labels, &scaled).expect("the bracket exists");
    let large_iterations = large.iterations();

    println!(
        "G6.10: tau {small_tau:.3} -> {large_tau:.3} (1e6 margin scale); iterations {small_iterations} -> {large_iterations}; delta {}",
        large_iterations.saturating_sub(small_iterations)
    );
    assert!(small_iterations > 0 && large_iterations > small_iterations);
    let delta = (large_iterations - small_iterations) as f64;
    assert!(
        (15.0..=25.0).contains(&delta),
        "iteration-count growth {delta} is not logarithmic in the bracket width"
    );
}

#[test]
fn g611_all_refusals_reachable() {
    let calibrator = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    assert!(matches!(
        calibrator.admit(27.8, 0.05),
        Err(MetaError::AboveCeiling)
    ));
    assert!(matches!(
        calibrator.admit(0.0, 0.05),
        Err(MetaError::BelowZero)
    ));
    assert!(matches!(
        calibrator.admit(-1.0, 0.05),
        Err(MetaError::BelowZero)
    ));
    assert!(matches!(
        calibrator.admit(19.0, -0.01),
        Err(MetaError::BadTolerance)
    ));
    assert!(matches!(
        calibrator.admit(19.0, 0.3),
        Err(MetaError::BadTolerance)
    ));
    assert!(matches!(
        calibrator.admit(19.0, f64::NAN),
        Err(MetaError::BadTolerance)
    ));
    assert!(matches!(Calibrator::new(0.0), Err(MetaError::BadTempo)));
    assert!(matches!(Calibrator::new(-0.1), Err(MetaError::BadTempo)));
    assert!(matches!(Calibrator::new(1.5), Err(MetaError::BadTempo)));
    assert!(matches!(
        Calibrator::new(f64::NAN),
        Err(MetaError::BadTempo)
    ));

    let mut calibrator = Calibrator::new(LAMBDA).expect("the declared tempo is admissible");
    assert!(matches!(calibrator.fit(&[], &[]), Err(MetaError::NoLabels)));
    assert!(matches!(
        calibrator.fit(&[true, true], &[1.0, 2.0]),
        Err(MetaError::BracketFailure)
    ));
    assert!(matches!(
        calibrator.fit(&[false, false], &[1.0, 2.0]),
        Err(MetaError::BracketFailure)
    ));
    assert!(matches!(
        calibrator.fit(&[true, false], &[-1.0, 2.0]),
        Err(MetaError::BelowZero)
    ));
    assert!(matches!(
        calibrator.fit(&[true, false], &[0.0, 0.0]),
        Err(MetaError::BracketFailure)
    ));
    assert!(matches!(
        calibrator.fit(&[true, false], &[f64::NAN, 2.0]),
        Err(MetaError::NonFinite)
    ));
    println!("G6.11: all six C6 refusals triggered (plus the non-finite margin refusal)");
}
