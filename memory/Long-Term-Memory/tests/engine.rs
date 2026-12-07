//! Explicit subsystem behavior on the real engine: insertion, overwrite,
//! retrieval, review, retention, forgetting, ordering and branch independence.
use long_term_memory::{Key, Kind, Memory, Value, DAY_NS};

#[test]
fn store_retrieve_review_and_retention() {
    let mut m = Memory::new();
    let key = Key::new(b"breakfast").unwrap();
    m.store_episodic(key, Value::new(b"eggs at 8am").unwrap(), 100)
        .unwrap();

    let r = m.retrieve_episodic(&key, 100).unwrap().unwrap();
    assert_eq!(r.value().bytes(), b"eggs at 8am");
    assert_eq!(r.created_at(), 100);
    assert_eq!(r.reviews(), 0);
    assert!(!r.is_consolidated());
    assert_eq!(m.retention_episodic(&key, 100).unwrap(), 1.0);

    // Fresh record, one day old, exponent 0.5.
    let r1 = m.retention_episodic(&key, 100 + DAY_NS).unwrap();
    assert!((r1 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14, "{r1}");

    // Review resets the clock and shrinks the exponent.
    m.review_episodic(&key, 100 + DAY_NS).unwrap();
    assert_eq!(
        m.retrieve_episodic(&key, 100 + DAY_NS)
            .unwrap()
            .unwrap()
            .reviews(),
        1
    );
    assert_eq!(m.retention_episodic(&key, 100 + DAY_NS).unwrap(), 1.0);
    let r2 = m.retention_episodic(&key, 100 + DAY_NS + DAY_NS).unwrap();
    assert!((r2 - 2f64.powf(-0.35)).abs() < 1e-14, "{r2}");
    assert_eq!(m.last_mutation_ns(), 100 + DAY_NS);
    assert_eq!(m.stats().reviews, 1);
    assert_eq!(m.stats().explicit_stores, 1);
}

#[test]
fn overwrite_preserves_history() {
    let mut m = Memory::new();
    let key = Key::new(b"project").unwrap();
    m.store_semantic(key, Value::new(b"alpha").unwrap(), 10)
        .unwrap();
    m.review_semantic(&key, 20).unwrap();
    m.review_semantic(&key, 30).unwrap();
    m.store_semantic(key, Value::new(b"beta").unwrap(), 40)
        .unwrap();
    let r = m.retrieve_semantic(&key, 40).unwrap().unwrap();
    assert_eq!(r.value().bytes(), b"beta");
    assert_eq!(r.created_at(), 10);
    assert_eq!(r.reviews(), 2);
    // Overwrite still resets last_review to store time.
    assert!(m.retention_semantic(&key, 40).unwrap() > 1.0 - 1e-9);
}

#[test]
fn forget_is_idempotent_and_restores_fresh() {
    let mut m = Memory::new();
    let key = Key::new(b"secret").unwrap();
    m.store_episodic(key, Value::new(b"x").unwrap(), 5).unwrap();
    m.review_episodic(&key, 6).unwrap();
    assert!(m.forget_episodic(&key, 7).unwrap());
    assert!(!m.forget_episodic(&key, 8).unwrap());
    assert!(m.retrieve_episodic(&key, 9).unwrap().is_none());
    assert_eq!(
        m.retention_episodic(&key, 9).unwrap_err().to_string(),
        "identity not found"
    );
    m.store_episodic(key, Value::new(b"y").unwrap(), 10)
        .unwrap();
    let r = m.retrieve_episodic(&key, 10).unwrap().unwrap();
    assert_eq!(r.created_at(), 10);
    assert_eq!(r.reviews(), 0);
    assert_eq!(m.stats().forgets, 1);
}

#[test]
fn branches_are_independent() {
    let mut m = Memory::new();
    let key = Key::new(b"apple").unwrap();
    m.store_episodic(key, Value::new(b"ate one").unwrap(), 1)
        .unwrap();
    m.store_semantic(key, Value::new(b"is a fruit").unwrap(), 2)
        .unwrap();
    assert_eq!(
        m.retrieve_episodic(&key, 2)
            .unwrap()
            .unwrap()
            .value()
            .bytes(),
        b"ate one"
    );
    assert_eq!(
        m.retrieve_semantic(&key, 2)
            .unwrap()
            .unwrap()
            .value()
            .bytes(),
        b"is a fruit"
    );
    m.forget_semantic(&key, 3).unwrap();
    assert!(m.retrieve_semantic(&key, 3).unwrap().is_none());
    assert!(m.retrieve_episodic(&key, 3).unwrap().is_some());
    assert_eq!(m.semantic_len(), 0);
    assert_eq!(m.episodic_len(), 1);
}

#[test]
fn clock_regressions_are_atomic() {
    let mut m = Memory::new();
    let key = Key::new(b"k").unwrap();
    m.store_episodic(key, Value::new(b"v").unwrap(), 100)
        .unwrap();
    let snap = m.clone();
    assert!(m
        .store_episodic(key, Value::new(b"w").unwrap(), 99)
        .is_err());
    assert!(m.review_episodic(&key, 99).is_err());
    assert!(m.forget_episodic(&key, 99).is_err());
    assert!(m.clear(99).is_err());
    // Reads with stale clocks are also rejected (inconsistent view).
    assert!(m.retrieve_episodic(&key, 99).is_err());
    assert!(m.retention_episodic(&key, 99).is_err());
    assert_eq!(m, snap, "rejected operations leave state unchanged");
    assert_eq!(m.last_mutation_ns(), 100);
}

#[test]
fn ordering_and_range_queries() {
    let mut m = Memory::new();
    for name in ["delta", "alpha", "charlie", "bravo", "echo"] {
        m.store_episodic(
            Key::new(name.as_bytes()).unwrap(),
            Value::new(name.as_bytes()).unwrap(),
            1,
        )
        .unwrap();
    }
    let names: Vec<String> = m
        .episodic_iter()
        .map(|r| String::from_utf8_lossy(r.value().bytes()).into_owned())
        .collect();
    assert_eq!(names, ["alpha", "bravo", "charlie", "delta", "echo"]);

    // Half-open [b, e).
    let got = m.episodic_range(
        Some(Key::new(b"bravo").unwrap()),
        Some(Key::new(b"echo").unwrap()),
        10,
    );
    let got: Vec<String> = got
        .iter()
        .map(|r| String::from_utf8_lossy(r.value().bytes()).into_owned())
        .collect();
    assert_eq!(got, ["bravo", "charlie", "delta"]);

    // Unbounded from start, limited.
    let got = m.episodic_range(Some(Key::new(b"charlie").unwrap()), None, 2);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].value().bytes(), b"charlie");
    let got = m.episodic_range(None, Some(Key::new(b"charlie").unwrap()), 10);
    assert_eq!(got.len(), 2);
    let got = m.episodic_range(None, None, 3);
    assert_eq!(got.len(), 3);
    // Empty range and zero limit.
    assert!(m
        .episodic_range(
            Some(Key::new(b"echo").unwrap()),
            Some(Key::new(b"alpha").unwrap()),
            10
        )
        .is_empty());
    assert!(m.episodic_range(None, None, 0).is_empty());
    // Explicit branches are ranged independently.
    m.store_semantic(Key::new(b"alpha").unwrap(), Value::new(b"fact").unwrap(), 2)
        .unwrap();
    assert_eq!(m.episodic_range(None, None, 10).len(), 5);
    assert_eq!(m.semantic_range(None, None, 10).len(), 1);
}

#[test]
fn prefix_queries() {
    let mut m = Memory::new();
    for name in ["user:alice", "user:bob", "user:carol", "admin:root"] {
        m.store_semantic(
            Key::new(name.as_bytes()).unwrap(),
            Value::new(b"v").unwrap(),
            1,
        )
        .unwrap();
    }
    let got = m.semantic_prefix(b"user:", 10);
    assert_eq!(got.len(), 3);
    let got = m.semantic_prefix(b"user:", 2);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].key().bytes(), b"user:alice");
    let got = m.semantic_prefix(b"user:carol", 10);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].key().bytes(), b"user:carol");
    assert_eq!(m.semantic_prefix(b"nobody:", 10).len(), 0);
    assert_eq!(
        m.semantic_prefix(b"", 3).len(),
        3,
        "empty prefix matches all"
    );
    assert_eq!(
        m.semantic_prefix(b"admin:root:tail", 10).len(),
        0,
        "oversized prefix"
    );
    assert_eq!(m.semantic_prefix(b"user:", 0).len(), 0, "zero limit");
    // Episodic prefix is independent.
    m.store_episodic(
        Key::new(b"user:dave").unwrap(),
        Value::new(b"v").unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(m.semantic_prefix(b"user:", 10).len(), 3);
    assert_eq!(m.episodic_prefix(b"user:", 10).len(), 1);
    assert_eq!(m.episodic_prefix(b"admin:", 10).len(), 0);
}

#[test]
fn key_and_value_bounds() {
    let mut m = Memory::new();
    // Empty and oversized keys rejected before any mutation.
    assert!(Key::new(b"").is_err());
    assert!(Key::new(&[0u8; 257]).is_err());
    assert!(Value::new(&[0u8; 1025]).is_err());
    let big_key = Key::new(&[b'k'; 256]).unwrap();
    let big_val = Value::new(&[b'v'; 1024]).unwrap();
    m.store_episodic(big_key, big_val, 1).unwrap();
    assert_eq!(
        m.retrieve_episodic(&big_key, 1)
            .unwrap()
            .unwrap()
            .value()
            .bytes()
            .len(),
        1024
    );
    // Empty value is valid.
    m.store_episodic(Key::new(b"e").unwrap(), Value::new(b"").unwrap(), 2)
        .unwrap();
    assert_eq!(
        m.retrieve_episodic(&Key::new(b"e").unwrap(), 2)
            .unwrap()
            .unwrap()
            .value()
            .bytes(),
        b""
    );
    // Keys keep full byte order for non-UTF8 bytes.
    let k1 = Key::new(&[0xff, 0x00]).unwrap();
    let k2 = Key::new(&[0x7f, 0xff]).unwrap();
    m.store_episodic(k1, Value::new(b"1").unwrap(), 3).unwrap();
    m.store_episodic(k2, Value::new(b"2").unwrap(), 4).unwrap();
    let keys: Vec<Vec<u8>> = m
        .episodic_range(None, None, 100)
        .iter()
        .map(|r| r.key().bytes().to_vec())
        .collect();
    let mut expected: Vec<Vec<u8>> = vec![vec![0x7f, 0xff], vec![0xff, 0x00]];
    expected.push(vec![b'k'; 256]);
    expected.push(vec![b'e']);
    expected.sort();
    assert_eq!(keys, expected, "byte order for non-UTF8 keys");
}

#[test]
fn kind_selectors_cover_both_branches() {
    // Kind enum must route to the correct store (used by CLI and integration).
    let mut m = Memory::new();
    let key = Key::new(b"k").unwrap();
    m.store_explicit(Kind::Episodic, key, Value::new(b"e").unwrap(), 1)
        .unwrap();
    m.store_explicit(Kind::Semantic, key, Value::new(b"s").unwrap(), 2)
        .unwrap();
    assert!(m.retention_explicit(Kind::Episodic, &key, 2).unwrap() > 1.0 - 1e-9);
    assert!(m.retention_explicit(Kind::Semantic, &key, 2).unwrap() > 1.0 - 1e-9);
    m.forget_explicit(Kind::Episodic, &key, 3).unwrap();
    assert_eq!(m.explicit_len(), 1);
    assert_eq!(m.len(), 1);
    assert!(!m.is_empty());
    m.forget_explicit(Kind::Semantic, &key, 4).unwrap();
    assert!(m.is_empty());
}

#[test]
fn clear_resets_stores_but_not_clock_or_telemetry() {
    let mut m = Memory::new();
    m.store_episodic(Key::new(b"a").unwrap(), Value::new(b"1").unwrap(), 1)
        .unwrap();
    m.store_semantic(Key::new(b"b").unwrap(), Value::new(b"2").unwrap(), 2)
        .unwrap();
    m.review_episodic(&Key::new(b"a").unwrap(), 3).unwrap();
    m.clear(4).unwrap();
    assert!(m.is_empty());
    assert_eq!(m.last_mutation_ns(), 4);
    assert_eq!(m.stats().reviews, 1);
    // Stale operations still rejected after clear.
    assert!(m
        .store_episodic(Key::new(b"c").unwrap(), Value::new(b"3").unwrap(), 3)
        .is_err());
}
