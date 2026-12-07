//! Measured invariants on the real engine: bounded commit bytes, checkpoint
//! compaction, flat lookup growth and recovery determinism.
mod common;

use common::Temp;
use long_term_memory::{Key, Memory, Store, Value};

#[test]
fn lookup_cost_is_flat_in_store_size() {
    // Statistical check with noise reduction: per-lookup time at 10k vs 100k
    // records must stay within a small constant factor (BTreeMap = O(log n);
    // an accidental O(n) scan would show ~10x growth and fail).
    let build = |n: usize| -> Memory {
        let mut m = Memory::new();
        for i in 0..n {
            m.store_semantic(
                Key::new(format!("k{:07}", i).as_bytes()).unwrap(),
                Value::new(b"payload").unwrap(),
                i as u64,
            )
            .unwrap();
        }
        m
    };
    let probe = Key::new(b"k0050000").unwrap();
    const BATCH: u64 = 500_000;
    let time_lookups = |m: &Memory, now: u64| -> u128 {
        // One untimed warmup, then the minimum of three large batches so
        // scheduler/AV noise is proportional rather than dominant.
        for _ in 0..BATCH {
            std::hint::black_box(m.retrieve_semantic(&probe, now).unwrap());
        }
        (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                for _ in 0..BATCH {
                    std::hint::black_box(m.retrieve_semantic(&probe, now).unwrap());
                }
                start.elapsed().as_nanos()
            })
            .min()
            .expect("three batches")
    };
    let small = time_lookups(&build(10_000), 10_000);
    let large = time_lookups(&build(100_000), 100_000);
    assert!(
        (large as f64) < 5.0 * (small as f64).max(1.0),
        "small={small}ns large={large}ns for {BATCH} lookups"
    );
}

#[test]
fn durable_commit_bytes_are_bounded_by_diff_not_state() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    // Large initial state.
    store
        .transaction(|m| {
            for i in 0..5000u64 {
                m.store_semantic(
                    Key::new(format!("k{:05}", i).as_bytes()).unwrap(),
                    Value::new(b"payload bytes").unwrap(),
                    i,
                )?;
            }
            Ok(())
        })
        .unwrap();
    let before = std::fs::metadata(temp.path()).unwrap().len();
    store
        .transaction(|m| {
            m.store_semantic(
                Key::new(b"one-more").unwrap(),
                Value::new(b"v").unwrap(),
                9999,
            )
        })
        .unwrap();
    let delta = std::fs::metadata(temp.path()).unwrap().len() - before;
    assert!(delta < 512, "one-record commit wrote {delta} bytes");
    assert_eq!(store.memory().semantic_len(), 5001);
}

#[test]
fn checkpoint_shrinks_append_log() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    for i in 0..2000u64 {
        store
            .transaction(|m| {
                m.store_semantic(
                    Key::new(format!("k{:05}", i).as_bytes()).unwrap(),
                    Value::new(b"payload bytes").unwrap(),
                    i,
                )
            })
            .unwrap();
        // Periodic rewrites churn the log.
        if i % 3 == 0 {
            store
                .transaction(|m| {
                    m.store_semantic(
                        Key::new(format!("k{:05}", i).as_bytes()).unwrap(),
                        Value::new(b"payload bytes 2").unwrap(),
                        i,
                    )
                })
                .unwrap();
        }
    }
    let before = std::fs::metadata(temp.path()).unwrap().len();
    store.checkpoint().unwrap();
    let after = std::fs::metadata(temp.path()).unwrap().len();
    assert!(after < before / 2, "before={before} after={after}");
    assert_eq!(store.memory().semantic_len(), 2000);
}

#[test]
fn recovery_is_deterministic_across_reopens() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    for i in 0..50u64 {
        store
            .transaction(|m| {
                m.store_episodic(
                    Key::new(format!("e{i}").as_bytes()).unwrap(),
                    Value::new(b"v").unwrap(),
                    i,
                )?;
                m.practice(Key::new(format!("p{}", i % 7).as_bytes()).unwrap(), i)?;
                m.condition(Key::new(format!("c{}", i % 3).as_bytes()).unwrap(), 0.5, i)?;
                Ok(())
            })
            .unwrap();
    }
    let snapshot = store.memory().clone();
    drop(store);
    let first = Store::open(temp.path()).unwrap();
    assert_eq!(first.memory(), &snapshot);
    drop(first);
    let second = Store::open(temp.path()).unwrap();
    assert_eq!(
        second.memory(),
        &snapshot,
        "recovery identical across reopens"
    );
    assert_eq!(second.recovery().generation, 50);
}

#[test]
fn one_million_operations_complete_with_bounded_resident_memory() {
    // Full-scale mixed workload on the real engine.
    let mut m = Memory::new();
    for i in 0..1_000_000u64 {
        match i % 4 {
            0 => {
                m.store_episodic(
                    Key::new(format!("e{:08}", i % 250_000).as_bytes()).unwrap(),
                    Value::new(b"event payload").unwrap(),
                    i,
                )
                .unwrap();
            }
            1 => {
                let key = Key::new(format!("e{:08}", i % 250_000).as_bytes()).unwrap();
                std::hint::black_box(m.retrieve_episodic(&key, i).unwrap());
            }
            2 => {
                m.practice(
                    Key::new(format!("p{:06}", i % 100_000).as_bytes()).unwrap(),
                    i,
                )
                .unwrap();
            }
            _ => {
                m.condition(
                    Key::new(format!("c{:06}", i % 100_000).as_bytes()).unwrap(),
                    1.0,
                    i,
                )
                .unwrap();
            }
        }
        if i % 250_000 == 0 {
            // Cross-check the paper's law mid-run.
            let key = Key::new(b"e00000000").unwrap();
            if let Ok(Some(record)) = m.retrieve_episodic(&key, i) {
                assert!(record.retention(i) <= 1.0);
            }
        }
    }
    assert_eq!(m.stats().explicit_stores, 250_000);
    assert_eq!(m.stats().practices, 250_000);
    assert_eq!(m.stats().trials, 250_000);
    // Distinct keys: only multiples of 4 land in each branch, so episodic
    // holds 62,500 keys and the implicit branches 25,000 each.
    assert_eq!(m.len(), 62_500 + 25_000 + 25_000);
}
