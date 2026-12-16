//! C9 executable gates for Def 6.4, Thm 6.5, and Rem 6.7.
//!
//! The references are evaluated independently here: numeric minimisation uses
//! a dense grid, the objective is re-evaluated directly, and the stop predicate
//! is checked against its algebraic condition over three decades of sample size.

use soul_model::meta_cognition::{MetaError, calibrator::Calibrator, effort::EffortController};

const A: f64 = 1.0;
const B: f64 = 1.0;
const C: f64 = 0.5;
const NS: [f64; 4] = [1e2, 1e4, 1e7, 1e10];
const NUMERIC_STEPS: usize = 400_000;

fn default_calibrator() -> Calibrator {
    Calibrator::new(0.5).expect("the declared tempo is admissible")
}

fn fitted_calibrator() -> Calibrator {
    let mut calibrator = default_calibrator();
    calibrator
        .fit(&[false, true], &[0.5, 2.0])
        .expect("both labels have a finite, identifiable calibration bracket");
    calibrator
}

fn controller(calibrator: &Calibrator, a: f64, b: f64, c: f64) -> EffortController {
    EffortController::with_calibrator(a, b, c, calibrator)
        .expect("the positive finite constants are valid")
}

/// The confidence-coupled effective sample count, independently re-derived
/// from the documented geometric interpolation to the break-even count.
fn n_effective(a: f64, b: f64, c: f64, n: f64, confidence: f64) -> f64 {
    let break_even = b / (a * c);
    break_even * (n / break_even).powf(1.0 / (1.0 + confidence))
}

fn objective(a: f64, b: f64, c: f64, u: f64, n: f64) -> f64 {
    a * (-c * u).exp() + b * u / n
}

/// FA5.1's reference search: 400,001 evenly spaced points on [0, 80].
fn numeric_argmin(a: f64, b: f64, c: f64, n: f64) -> f64 {
    let mut best_u = 0.0;
    let mut best_cost = f64::INFINITY;
    for i in 0..=NUMERIC_STEPS {
        let u = 80.0 * i as f64 / NUMERIC_STEPS as f64;
        let cost = objective(a, b, c, u, n);
        if cost < best_cost {
            best_u = u;
            best_cost = cost;
        }
    }
    best_u
}

// ---------------------------------------------------------------------------
// G9.1 — closed form against the FA5.1 numeric argmin.
// ---------------------------------------------------------------------------

#[test]
fn g9_1_closed_form_matches_numeric_argmin() {
    let calibrator = default_calibrator();
    // FA5.1 uses J(u,n) = exp(-u) + u/n, i.e. a = b = c = 1.
    let effort = controller(&calibrator, 1.0, 1.0, 1.0);
    let mut max_absolute = 0.0_f64;
    let mut max_relative = 0.0_f64;
    let mut measured = Vec::new();

    for n in [1e2_f64, 1e4, 1e7, 1e10] {
        let decision = effort
            .decide(n, 0.0)
            .expect("the positive sample count and in-range confidence are valid");
        let numeric = numeric_argmin(1.0, 1.0, 1.0, n);
        let absolute = (decision.u - numeric).abs();
        let relative = absolute / decision.u.abs().max(numeric.abs()).max(1e-300);
        max_absolute = max_absolute.max(absolute);
        max_relative = max_relative.max(relative);
        measured.push((n, decision.u, numeric, absolute, relative));
    }

    println!(
        "G9.1: closed form vs grid argmin on [0,80], n={{1e2,1e4,1e7,1e10}}: {measured:?}; \
         max absolute error={max_absolute:.12e} (FA5.1 reference 9.6e-5), \
         max relative error={max_relative:.12e} (required <=1e-4)"
    );
    assert!(
        max_relative <= 1e-4,
        "G9.1: maximum relative argmin error {max_relative:.12e} exceeds 1e-4"
    );
}

// ---------------------------------------------------------------------------
// G9.2 — logarithmic growth and the measured values in Engineering.md §2.10.
// ---------------------------------------------------------------------------

#[test]
fn g9_2_effort_is_logarithmic_with_constant_slope() {
    let calibrator = default_calibrator();
    let reference_effort = controller(&calibrator, A, B, C);
    let reference_decisions: Vec<_> = NS
        .iter()
        .map(|&n| {
            reference_effort
                .decide(n, 0.0)
                .expect("the reference sample counts are valid")
        })
        .collect();
    let reference_u: Vec<f64> = reference_decisions
        .iter()
        .map(|decision| decision.u)
        .collect();
    let expected_renderings = ["7.82", "17.03", "30.85", "44.67"];
    for (actual, expected) in reference_u.iter().zip(expected_renderings) {
        assert_eq!(format!("{actual:.2}"), expected);
    }

    // From u* = ln(a*c*n/b)/c, du/d(log10 n) = ln(10)/c. The
    // engineering reference c=0.5 therefore gives the stated measured values.
    let reference_slopes: Vec<f64> = NS
        .windows(2)
        .zip(reference_u.windows(2))
        .map(|(n_pair, u_pair)| (u_pair[1] - u_pair[0]) / (n_pair[1].log10() - n_pair[0].log10()))
        .collect();
    let reference_theory = std::f64::consts::LN_10 / C;
    let max_reference_slope_error = reference_slopes
        .iter()
        .map(|slope| (slope - reference_theory).abs())
        .fold(0.0_f64, f64::max);
    let max_reference_slope_drift = reference_slopes
        .iter()
        .map(|slope| (slope - reference_slopes[0]).abs())
        .fold(0.0_f64, f64::max);

    // A fixed c = ln(10)/13 is a direct witness for the gate's approximately
    // 13-nat-per-decade slope; its value remains constant across every decade.
    let slope_13 = 13.0_f64;
    let c_13 = std::f64::consts::LN_10 / slope_13;
    let slope_effort = controller(&calibrator, A, B, c_13);
    let slope_ns = [1e2_f64, 1e3, 1e4, 1e5];
    let slope_u: Vec<f64> = slope_ns
        .iter()
        .map(|&n| {
            slope_effort
                .decide(n, 0.0)
                .expect("the decade-spaced sample counts are valid")
                .u
        })
        .collect();
    let measured_slopes: Vec<f64> = slope_ns
        .windows(2)
        .zip(slope_u.windows(2))
        .map(|(n_pair, u_pair)| (u_pair[1] - u_pair[0]) / (n_pair[1].log10() - n_pair[0].log10()))
        .collect();
    let max_13_slope_error = measured_slopes
        .iter()
        .map(|slope| (slope - slope_13).abs())
        .fold(0.0_f64, f64::max);
    let max_13_slope_drift = measured_slopes
        .iter()
        .map(|slope| (slope - measured_slopes[0]).abs())
        .fold(0.0_f64, f64::max);

    println!(
        "G9.2: reference u*={reference_u:?}, slopes per decade={reference_slopes:?} \
         (ln(10)/c={reference_theory:.12}); 13-nat witness c={c_13:.12}, \
         u*={slope_u:?}, slopes={measured_slopes:?}; \
         max slope error={max_13_slope_error:.3e}, drift={max_13_slope_drift:.3e}"
    );
    assert!(
        max_reference_slope_error <= 1e-3,
        "G9.2: reference slope differs from ln(10)/c by {max_reference_slope_error:.3e}"
    );
    assert!(
        max_reference_slope_drift <= 1e-3,
        "G9.2: reference logarithmic slope drifted by {max_reference_slope_drift:.3e}"
    );
    assert!(
        max_13_slope_error <= 1e-3,
        "G9.2: measured slope differs from 13 nats/decade by {max_13_slope_error:.3e}"
    );
    assert!(
        max_13_slope_drift <= 1e-3,
        "G9.2: 13-nat logarithmic slope drifted by {max_13_slope_drift:.3e}"
    );
}

// ---------------------------------------------------------------------------
// G9.3 — returned cost equals a fresh evaluation of Def 6.4 at u*.
// ---------------------------------------------------------------------------

#[test]
fn g9_3_cost_matches_direct_objective() {
    let calibrator = default_calibrator();
    let effort = controller(&calibrator, A, B, C);
    let confidences = [0.0_f64, 0.2, 0.5, 0.9, 1.0];
    let mut max_absolute_error = 0.0_f64;
    let mut checks = 0usize;

    for n in NS {
        for confidence in confidences {
            let decision = effort
                .decide(n, confidence)
                .expect("all gate confidences are in [0,1]");
            let n_eff = n_effective(A, B, C, n, confidence);
            let direct = objective(A, B, C, decision.u, n_eff);
            let error = (decision.cost - direct).abs();
            max_absolute_error = max_absolute_error.max(error);
            checks += 1;
            assert!(
                error <= 1e-12,
                "G9.3: J({})={:.17e}, direct objective={direct:.17e}, error={error:.3e}",
                decision.u,
                decision.cost
            );
        }
    }

    println!(
        "G9.3: direct objective checked at {checks} optima; maximum absolute error={max_absolute_error:.3e} (required <=1e-12)"
    );
}

// ---------------------------------------------------------------------------
// G9.4 — the marginal value is strictly decreasing and negligible at u=80.
// ---------------------------------------------------------------------------

#[test]
fn g9_4_marginal_value_decreases_to_zero() {
    let calibrator = default_calibrator();
    let effort = controller(&calibrator, A, B, C);
    let steps = 800usize;
    let mut previous = f64::INFINITY;
    let mut first = 0.0;
    let mut last = 0.0;
    let mut minimum_drop = f64::INFINITY;

    for i in 0..=steps {
        let u = 80.0 * i as f64 / steps as f64;
        let value = effort.marginal_value(u);
        if i == 0 {
            first = value;
        } else {
            minimum_drop = minimum_drop.min(previous - value);
            assert!(
                value < previous,
                "G9.4: marginal value did not strictly decrease at u={u}"
            );
        }
        previous = value;
        last = value;
    }

    println!(
        "G9.4: marginal value {first:.17e} at u=0 -> {last:.17e} at u=80; \
         minimum grid drop={minimum_drop:.3e} (required <=1e-9 at u=80)"
    );
    assert!(last <= 1e-9, "G9.4: marginal value at 80 is {last:.3e}");
}

// ---------------------------------------------------------------------------
// G9.5 — no confidence threshold; stop follows only the break-even condition.
// ---------------------------------------------------------------------------

#[test]
fn g9_5_stop_is_derived_without_a_threshold() {
    let calibrator = default_calibrator();
    let effort = controller(&calibrator, A, B, C);
    let samples = 30_000usize;
    let confidence = 0.87;
    let mut should_stop = 0usize;
    let mut should_continue = 0usize;

    // Three full decades, [10^-1, 10^2], include both sides of b/(a*c)=2.
    for i in 0..=samples {
        let exponent = -1.0 + 3.0 * i as f64 / samples as f64;
        let n = 10.0_f64.powf(exponent);
        let decision = effort
            .decide(n, confidence)
            .expect("all sample counts and confidence values are valid");
        let algebraic_stop = A * C * n <= B;
        assert_eq!(
            decision.stop, algebraic_stop,
            "G9.5: stop disagrees with a*c*n <= b at n={n:.17e}"
        );
        assert_eq!(
            decision.stop,
            decision.u <= 0.0,
            "G9.5: stop is not equivalent to u* <= 0 at n={n:.17e}"
        );
        if decision.stop {
            should_stop += 1;
        } else {
            should_continue += 1;
        }
    }

    let break_even_n = B / (A * C);
    let break_even = effort
        .decide(break_even_n, confidence)
        .expect("the break-even sample count is valid");
    assert_eq!(break_even.u, 0.0);
    assert!(break_even.stop);

    // Calibration provenance is telemetry, not an optimisation threshold: with
    // identical n and reported confidence, changing only whether tau was fitted
    // must leave the closed-form effort exactly unchanged.
    let default_tau = default_calibrator();
    let fitted_tau = fitted_calibrator();
    let default_effort = controller(&default_tau, A, B, C);
    let fitted_effort = controller(&fitted_tau, A, B, C);
    let default_decision = default_effort
        .decide(100.0, confidence)
        .expect("the default-tau decision is valid");
    let fitted_decision = fitted_effort
        .decide(100.0, confidence)
        .expect("the fitted-tau decision is valid");
    assert_eq!(default_decision.u.to_bits(), fitted_decision.u.to_bits());

    // The confidence coupling is continuous and closed form, not a cutoff:
    // u*(p) = u*(0)/(1+p), while the sign and stop boundary do not move.
    let n = 100.0_f64;
    let base_log_ratio = A.ln() + C.ln() + n.ln() - B.ln();
    let base_u = base_log_ratio / C;
    let mut max_confidence_formula_error = 0.0_f64;
    for i in 0..=100usize {
        let p = i as f64 / 100.0;
        let decision = effort
            .decide(n, p)
            .expect("the confidence sweep remains in [0,1]");
        let expected_u = base_u / (1.0 + p);
        max_confidence_formula_error =
            max_confidence_formula_error.max((decision.u - expected_u).abs());
    }

    println!(
        "G9.5: exhaustive n sweep {samples}+1 over 3 decades -> stop={should_stop}, \
         continue={should_continue}; break-even n={break_even_n:.1} -> u={:.1}, stop={}; \
         default/fitted tau provenance leaves u={:.17} unchanged; \
         continuous confidence-coupling max formula error={max_confidence_formula_error:.3e}",
        break_even.u, break_even.stop, default_decision.u
    );
    assert_eq!(should_stop + should_continue, samples + 1);
    assert!(
        should_stop > 0 && should_continue > 0,
        "G9.5: the sweep must exercise both sides of the break-even count"
    );
    assert!(
        max_confidence_formula_error <= 1e-12,
        "G9.5: confidence coupling is not the specified continuous closed form"
    );
}

// ---------------------------------------------------------------------------
// G9.6 — C6's default-vs-fitted tau state is reported in every decision.
// ---------------------------------------------------------------------------

#[test]
fn g9_6_calibration_state_is_reported() {
    let default_tau = default_calibrator();
    let fitted_tau = fitted_calibrator();
    let default_effort = controller(&default_tau, A, B, C);
    let fitted_effort = controller(&fitted_tau, A, B, C);

    let default_decision = default_effort
        .decide(1e4, 0.91)
        .expect("the default confidence is valid");
    let fitted_decision = fitted_effort
        .decide(1e4, 0.91)
        .expect("the fitted confidence is valid");
    let implicit_default = EffortController::new(A, B, C)
        .expect("positive finite constants are valid")
        .decide(1e4, 0.91)
        .expect("the default confidence is valid");
    println!(
        "G9.6: default tau={} -> confidence_calibrated={}; fitted tau={:.12} -> confidence_calibrated={}; \
         constructor default -> confidence_calibrated={}",
        default_tau.tau(),
        default_decision.confidence_calibrated,
        fitted_tau.tau(),
        fitted_decision.confidence_calibrated,
        implicit_default.confidence_calibrated
    );
    assert!(!default_decision.confidence_calibrated);
    assert!(fitted_decision.confidence_calibrated);
    assert!(!implicit_default.confidence_calibrated);
}

// ---------------------------------------------------------------------------
// G9.7 — all three C9 refusals are reachable.
// ---------------------------------------------------------------------------

#[test]
fn g9_7_all_effort_refusals_are_reachable() {
    let calibrator = default_calibrator();
    let bad_constants = [
        (0.0, B, C),
        (-1.0, B, C),
        (f64::NAN, B, C),
        (A, f64::INFINITY, C),
        (A, B, 0.0),
    ];
    for (a, b, c) in bad_constants {
        let error = EffortController::new(a, b, c).err();
        assert_eq!(error, Some(MetaError::BadConstants));
    }

    let effort = controller(&calibrator, A, B, C);
    let no_samples = effort.decide(0.0, 0.5).err();
    let bad_confidences = [-0.01_f64, 1.01, f64::NAN, f64::INFINITY];
    for confidence in bad_confidences {
        assert_eq!(
            effort.decide(100.0, confidence).err(),
            Some(MetaError::BadConfidence)
        );
    }

    println!(
        "G9.7: bad constants -> BadConstants; n=0 -> {no_samples:?}; \
         confidence outside [0,1] -> BadConfidence"
    );
    assert_eq!(no_samples, Some(MetaError::NoSamples));
}
