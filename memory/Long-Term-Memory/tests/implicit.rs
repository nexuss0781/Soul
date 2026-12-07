//! Implicit subsystem behavior: procedural practice, priming facilitation,
//! Rescorla–Wagner conditioning, branch independence and atomic rejections.
use long_term_memory::{Key, Memory};

#[test]
fn procedural_practice_progression() {
    let mut m = Memory::new();
    let key = Key::new(b"type:wpm").unwrap();
    // Absent before first practice.
    assert!(m.procedural(&key, 0).unwrap().is_none());
    m.practice(key, 10).unwrap();
    let r = m.procedural(&key, 10).unwrap().unwrap();
    assert_eq!(r.practices(), 1);
    assert_eq!(r.created_at(), 10);
    assert_eq!(r.last_practice_at(), 10);
    assert!((r.strength() - long_term_memory::procedure_strength(1)).abs() < 1e-15);
    assert!((r.predicted_time_secs() - 11.0).abs() < 1e-12);
    // Practice again after 1 day: same record, count advances.
    m.practice(key, 10 + long_term_memory::DAY_NS).unwrap();
    let r = m
        .procedural(&key, 10 + long_term_memory::DAY_NS)
        .unwrap()
        .unwrap();
    assert_eq!(r.practices(), 2);
    assert_eq!(r.created_at(), 10, "creation preserved");
    assert_eq!(r.last_practice_at(), 10 + long_term_memory::DAY_NS);
    // Power law of practice (paper Theorem 4.6 numbers).
    assert!((r.predicted_time_secs() - long_term_memory::predicted_time_secs(2)).abs() < 1e-15);
    for n in [10u64, 100, 1000] {
        let mut n2 = Memory::new();
        let k = Key::new(b"loop").unwrap();
        for i in 0..n {
            n2.practice(k, i).unwrap();
        }
        let got = n2.procedural(&k, n).unwrap().unwrap().predicted_time_secs();
        assert!(
            (got - long_term_memory::predicted_time_secs(n)).abs() < 1e-12,
            "n={n}"
        );
    }
    assert_eq!(m.stats().practices, 2);
}

#[test]
fn priming_latency_and_exposures() {
    let mut m = Memory::new();
    let key = Key::new(b"word:tree").unwrap();
    // Never exposed: base latency.
    assert_eq!(m.prime_latency(&key, 500, 0).unwrap(), 500);
    m.expose(key, 100).unwrap();
    assert_eq!(m.prime_latency(&key, 500, 100).unwrap(), 450);
    let r = m.priming(&key, 100).unwrap().unwrap();
    assert!(r.is_primed());
    assert_eq!(r.exposures(), 1);
    assert_eq!(r.created_at(), 100);
    m.expose(key, 200).unwrap();
    assert_eq!(m.priming(&key, 200).unwrap().unwrap().exposures(), 2);
    assert_eq!(m.priming(&key, 200).unwrap().unwrap().last_prime_at(), 200);
    // Facilitation stays the fixed delta regardless of exposures (paper 4.7).
    assert_eq!(m.prime_latency(&key, 500, 200).unwrap(), 450);
    // Base below delta saturates at zero rather than underflowing.
    assert_eq!(m.prime_latency(&key, 30, 200).unwrap(), 0);
    assert_eq!(m.stats().primes, 2);
}

#[test]
fn conditioning_rescorla_wagner() {
    let mut m = Memory::new();
    let key = Key::new(b"bell:food").unwrap();
    assert!(m.conditioning(&key, 0).unwrap().is_none());
    // Ten rewarded trials with lambda=1: V_10 = 1 - 0.85^10 (paper Theorem 4.8).
    for t in 0..10u64 {
        m.condition(key, 1.0, t).unwrap();
    }
    let r = m.conditioning(&key, 9).unwrap().unwrap();
    let expected = 1.0 - 0.85f64.powi(10);
    assert!(
        (r.strength() - expected).abs() < 1e-12,
        "{} vs {expected}",
        r.strength()
    );
    assert!((r.strength() - 0.8031).abs() < 0.0001);
    assert_eq!(r.trials(), 10);
    assert_eq!(r.created_at(), 0);
    assert_eq!(r.last_trial_at(), 9);
    // An unrewarded trial (lambda=0) decays strength toward zero.
    m.condition(key, 0.0, 10).unwrap();
    let r = m.conditioning(&key, 10).unwrap().unwrap();
    let decayed = expected + long_term_memory::RW_RATE * (0.0 - expected);
    assert!((r.strength() - decayed).abs() < 1e-12);
    assert_eq!(r.trials(), 11);
    // Strength never leaves [0, 1] under repeated trials.
    let mut m2 = Memory::new();
    let k2 = Key::new(b"tone").unwrap();
    for t in 0..1000u64 {
        m2.condition(k2, 1.0, t).unwrap();
        let s = m2.conditioning(&k2, t).unwrap().unwrap().strength();
        assert!((0.0..=1.0).contains(&s));
    }
    assert!((m2.conditioning(&k2, 999).unwrap().unwrap().strength() - 1.0).abs() < 1e-9);
    assert_eq!(m2.stats().trials, 1000);
}

#[test]
fn conditioning_rejects_invalid_lambda_atomically() {
    let mut m = Memory::new();
    let key = Key::new(b"k").unwrap();
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(m.condition(key, bad, 0).is_err(), "lambda={bad}");
    }
    assert!(
        m.conditioning(&key, 0).unwrap().is_none(),
        "rejected trials create nothing"
    );
    m.condition(key, 0.5, 1).unwrap();
    let snap = m.clone();
    assert!(m.condition(key, f64::NAN, 2).is_err());
    assert_eq!(m, snap, "rejected trial leaves state unchanged");
}

#[test]
fn implicit_branches_are_independent() {
    let mut m = Memory::new();
    let key = Key::new(b"same-key").unwrap();
    m.practice(key, 1).unwrap();
    m.expose(key, 2).unwrap();
    m.condition(key, 1.0, 3).unwrap();
    assert_eq!(m.procedural_len(), 1);
    assert_eq!(m.priming_len(), 1);
    assert_eq!(m.conditioning_len(), 1);
    assert_eq!(m.procedural(&key, 3).unwrap().unwrap().practices(), 1);
    assert_eq!(m.priming(&key, 3).unwrap().unwrap().exposures(), 1);
    assert_eq!(m.conditioning(&key, 3).unwrap().unwrap().trials(), 1);
    // Explicit stores untouched by implicit mutations.
    assert_eq!(m.explicit_len(), 0);
    // Iterators see each branch's records in key order.
    let mut m2 = Memory::new();
    for name in ["c", "a", "b"] {
        let k = Key::new(name.as_bytes()).unwrap();
        m2.practice(k, 1).unwrap();
        m2.expose(k, 1).unwrap();
        m2.condition(k, 1.0, 1).unwrap();
    }
    let order: Vec<Vec<u8>> = m2
        .procedural_iter()
        .map(|r| r.key().bytes().to_vec())
        .collect();
    assert_eq!(order, vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]);
    assert_eq!(m2.priming_iter().count(), 3);
    assert_eq!(m2.conditioning_iter().count(), 3);
    assert_eq!(
        m2.len(),
        9,
        "explicit + 3 procedural + 3 priming + 3 conditioning"
    );
}

#[test]
fn implicit_clock_regressions_are_atomic() {
    let mut m = Memory::new();
    let key = Key::new(b"k").unwrap();
    m.practice(key, 100).unwrap();
    let snap = m.clone();
    assert!(m.practice(key, 99).is_err());
    assert!(m.expose(key, 99).is_err());
    assert!(m.condition(key, 1.0, 99).is_err());
    assert!(m.procedural(&key, 99).is_err());
    assert!(m.prime_latency(&key, 500, 99).is_err());
    assert_eq!(m, snap);
    assert_eq!(m.last_mutation_ns(), 100);
    m.expose(key, 101).unwrap();
    assert_eq!(m.priming(&key, 101).unwrap().unwrap().created_at(), 101);
}
