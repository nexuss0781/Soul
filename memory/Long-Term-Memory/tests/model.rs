//! Paper equations on the real Rust functions (Vol. IV, Theorems 4.2–4.8).
use long_term_memory::{decay_exponent, power_retention, predicted_time_secs, DAY_NS};

#[test]
#[allow(clippy::approx_constant)] // asserting the paper's published rounding
fn power_law_forgetting_matches_paper() {
    // Theorem 4.2: R(t) = (1+t)^-0.5, t in days.
    for (days, expected) in [
        (0u64, 1.0),
        (1, 0.7071),
        (10, 0.3015),
        (100, 0.0995),
        (1000, 0.0316),
    ] {
        let got = power_retention(days * DAY_NS, 0);
        assert!((got - expected).abs() < 0.0001, "days={days} got={got}");
    }
    assert_eq!(power_retention(0, 0), 1.0);
    // u64 nanoseconds ≈ 584 years: strictly positive but tiny.
    assert!(power_retention(u64::MAX, 0) < 0.01);
    assert_eq!(decay_exponent(0), 0.5);
}

#[test]
fn spacing_effect_matches_paper() {
    // Theorem 4.5: R_30(k) = 31^(-0.5*0.7^k).
    for (k, expected) in [
        (0u64, 0.1796),
        (1, 0.3006),
        (2, 0.4311),
        (3, 0.5549),
        (4, 0.6622),
    ] {
        let got = power_retention(30 * DAY_NS, k);
        assert!((got - expected).abs() < 0.0001, "k={k} got={got}");
        assert!((decay_exponent(k) - 0.5 * 0.7f64.powi(k as i32)).abs() < 1e-15);
    }
    // Monotonic gain and exponent shrink.
    let mut prev = 0.0;
    for k in 0..10u64 {
        let r = power_retention(30 * DAY_NS, k);
        assert!(r > prev);
        prev = r;
    }
    assert!(decay_exponent(100) < decay_exponent(1));
}

#[test]
fn power_law_of_practice_matches_paper() {
    // Theorem 4.6: T(n) = 1 + 10*n^-0.4.
    for (n, expected) in [
        (1u64, 11.0),
        (10, 4.98),
        (100, 2.58),
        (1000, 1.63),
        (10000, 1.25),
    ] {
        let got = predicted_time_secs(n);
        assert!((got - expected).abs() < 0.01, "n={n} got={got}");
    }
    // Strength is monotonic in [0,1).
    let mut prev = 0.0;
    for n in 0..1000u64 {
        let s = long_term_memory::procedure_strength(n);
        assert!(s >= prev && s < 1.0);
        prev = s;
    }
}

#[test]
fn rescorla_wagner_closed_form() {
    // Theorem 4.8: V_n = 1 - 0.85^n for alpha*beta=0.15, lambda=1.
    for n in [1u64, 5, 10, 100] {
        let closed = 1.0 - 0.85f64.powi(n as i32);
        // Simulate the recurrence independently.
        let mut v = 0.0f64;
        for _ in 0..n {
            v += 0.15 * (1.0 - v);
        }
        assert!((v - closed).abs() < 1e-12, "n={n} v={v} closed={closed}");
    }
    assert!((1.0 - 0.85f64.powi(10) - 0.8031).abs() < 0.0001);
}
