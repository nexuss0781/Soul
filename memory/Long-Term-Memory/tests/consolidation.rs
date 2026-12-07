//! Consolidation semantics: age gate, oldest-first order, bounded passes,
//! idempotence, independence between branches and read-only behavior.
use long_term_memory::{Key, Memory, Value, CONSOLIDATION_NS, DAY_NS};

#[test]
fn age_gate_and_stage() {
    let mut m = Memory::new();
    let key = Key::new(b"event").unwrap();
    m.store_episodic(key, Value::new(b"e").unwrap(), 0).unwrap();
    // Not yet seven days old.
    assert_eq!(m.consolidate(CONSOLIDATION_NS - DAY_NS, 10).unwrap(), 0);
    assert!(!m
        .retrieve_episodic(&key, CONSOLIDATION_NS - DAY_NS)
        .unwrap()
        .unwrap()
        .is_consolidated());
    // Exactly seven days old: eligible.
    let n = m.consolidate(CONSOLIDATION_NS, 10).unwrap();
    assert_eq!(n, 1);
    let r = m
        .retrieve_episodic(&key, CONSOLIDATION_NS)
        .unwrap()
        .unwrap();
    assert!(r.is_consolidated());
    assert_eq!(r.created_at(), 0, "creation and history preserved");
    assert_eq!(r.reviews(), 0);
    assert_eq!(m.stats().consolidations, 1);
    // Idempotent.
    assert_eq!(m.consolidate(CONSOLIDATION_NS + DAY_NS, 10).unwrap(), 0);
    assert_eq!(m.stats().consolidations, 1);
}

#[test]
fn both_explicit_branches_consolidate() {
    let mut m = Memory::new();
    m.store_episodic(Key::new(b"ep").unwrap(), Value::new(b"1").unwrap(), 0)
        .unwrap();
    m.store_semantic(Key::new(b"se").unwrap(), Value::new(b"2").unwrap(), 0)
        .unwrap();
    assert_eq!(m.consolidate(CONSOLIDATION_NS, 10).unwrap(), 2);
    assert!(m
        .retrieve_episodic(&Key::new(b"ep").unwrap(), CONSOLIDATION_NS)
        .unwrap()
        .unwrap()
        .is_consolidated());
    assert!(m
        .retrieve_semantic(&Key::new(b"se").unwrap(), CONSOLIDATION_NS)
        .unwrap()
        .unwrap()
        .is_consolidated());
    assert_eq!(m.stats().consolidations, 2);
}

#[test]
fn oldest_first_and_bounded() {
    let mut m = Memory::new();
    for (i, age) in [10u64, 20, 30, 40].into_iter().enumerate() {
        m.store_semantic(
            Key::new(format!("k{i}").as_bytes()).unwrap(),
            Value::new(b"v").unwrap(),
            age * DAY_NS,
        )
        .unwrap();
    }
    // All are seven or more days old at t=47d except the 40d one... exactly:
    // ages 37, 27, 17, 7 days. Bound to 2 promotions.
    let now = 47 * DAY_NS;
    assert_eq!(m.consolidate(now, 2).unwrap(), 2);
    let consolidated: Vec<Vec<u8>> = m
        .semantic_iter()
        .filter(|r| r.is_consolidated())
        .map(|r| r.key().bytes().to_vec())
        .collect();
    assert_eq!(
        consolidated,
        vec![b"k0".to_vec(), b"k1".to_vec()],
        "oldest creations first"
    );
    // Next bounded pass promotes the remaining eligible ones (k2 only; k3 is
    // exactly 7 days old and therefore also eligible).
    assert_eq!(m.consolidate(now, 2).unwrap(), 2);
    assert_eq!(m.stats().consolidations, 4);
    // Nothing left.
    assert_eq!(m.consolidate(now, 2).unwrap(), 0);
}

#[test]
fn zero_bound_is_noop_and_clock_rules_apply() {
    let mut m = Memory::new();
    m.store_episodic(Key::new(b"e").unwrap(), Value::new(b"v").unwrap(), 100)
        .unwrap();
    let before = m.clone();
    assert_eq!(m.consolidate(150, 0).unwrap(), 0);
    assert_eq!(m, before, "zero bound changes nothing");
    m.review_episodic(&Key::new(b"e").unwrap(), 151).unwrap();
    assert!(m.consolidate(150, 5).is_err(), "clock regression rejected");
    assert_eq!(m.last_mutation_ns(), 151);
}

#[test]
fn consolidation_does_not_touch_implicit_stores_or_retention() {
    let mut m = Memory::new();
    m.store_episodic(Key::new(b"e").unwrap(), Value::new(b"v").unwrap(), 0)
        .unwrap();
    m.practice(Key::new(b"p").unwrap(), 0).unwrap();
    m.expose(Key::new(b"x").unwrap(), 0).unwrap();
    m.condition(Key::new(b"c").unwrap(), 1.0, 0).unwrap();
    m.consolidate(CONSOLIDATION_NS, 100).unwrap();
    assert_eq!(m.procedural_len(), 1);
    assert_eq!(m.priming_len(), 1);
    assert_eq!(m.conditioning_len(), 1);
    assert_eq!(
        m.procedural(&Key::new(b"p").unwrap(), CONSOLIDATION_NS)
            .unwrap()
            .unwrap()
            .practices(),
        1
    );
    // Retention unchanged by the promotion stage (7 days elapsed since store).
    let r = m
        .retention_episodic(&Key::new(b"e").unwrap(), CONSOLIDATION_NS)
        .unwrap();
    assert!((r - 8f64.sqrt().recip()).abs() < 1e-12, "{r}");
}
