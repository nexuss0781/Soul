//! Durable store behavior: transactions, recovery, poisoning, locks,
//! checkpoint compaction and hostile-input refusal on the real `.ltm` files.
mod common;

use common::Temp;
use long_term_memory::{Key, Kind, Memory, Recovery, Store, Value};

fn sample(memory: &mut Memory, base: u64) -> long_term_memory::Result<()> {
    let key = Key::new(b"paris").unwrap();
    memory.store_semantic(key, Value::new(b"capital of France").unwrap(), base)?;
    memory.store_episodic(
        Key::new(b"trip").unwrap(),
        Value::new(b"visited Paris").unwrap(),
        base,
    )?;
    memory.review_semantic(&key, base + 1)?;
    memory.practice(Key::new(b"typing").unwrap(), base + 2)?;
    memory.expose(Key::new(b"tree").unwrap(), base + 3)?;
    memory.condition(Key::new(b"bell").unwrap(), 1.0, base + 4)?;
    Ok(())
}

#[test]
fn create_transaction_reopen_roundtrip() {
    let temp = Temp::new();
    {
        let mut store = Store::create(temp.path()).unwrap();
        assert_eq!(store.recovery().generation, 0);
        store
            .transaction(|m| {
                sample(m, 100)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(store.recovery().generation, 1);
        assert_eq!(store.memory().explicit_len(), 2);
    }
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.recovery().generation, 1);
    assert_eq!(store.recovery().replayed, 1);
    assert!(!store.recovery().degraded);
    let m = store.memory();
    let key = Key::new(b"paris").unwrap();
    let record = m.retrieve_semantic(&key, 104).unwrap().unwrap();
    assert_eq!(record.value().bytes(), b"capital of France");
    assert_eq!(record.reviews(), 1);
    assert_eq!(
        m.procedural(&Key::new(b"typing").unwrap(), 104)
            .unwrap()
            .unwrap()
            .practices(),
        1
    );
    assert_eq!(
        m.priming(&Key::new(b"tree").unwrap(), 104)
            .unwrap()
            .unwrap()
            .exposures(),
        1
    );
    let bell = m
        .conditioning(&Key::new(b"bell").unwrap(), 104)
        .unwrap()
        .unwrap();
    assert!((bell.strength() - 0.15).abs() < 1e-12);
    assert_eq!(m.stats().explicit_stores, 2);
    assert_eq!(m.last_mutation_ns(), 104);
    assert_eq!(m.episodic_len(), 1);
}

#[test]
fn multiple_transactions_and_incremental_reopen() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    for i in 0..10u64 {
        store
            .transaction(|m| {
                m.store_semantic(
                    Key::new(format!("k{i}").as_bytes()).unwrap(),
                    Value::new(b"v").unwrap(),
                    i,
                )
            })
            .unwrap();
    }
    assert_eq!(store.recovery().generation, 10);
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.memory().semantic_len(), 10);
    assert_eq!(store.recovery().generation, 10);
    // Further transactions continue the generation sequence.
    let mut store = store;
    store
        .transaction(|m| m.store_semantic(Key::new(b"k10").unwrap(), Value::new(b"v").unwrap(), 10))
        .unwrap();
    assert_eq!(store.recovery().generation, 11);
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.memory().semantic_len(), 11);
    assert_eq!(
        store
            .memory()
            .retrieve_semantic(&Key::new(b"k10").unwrap(), 10)
            .unwrap()
            .unwrap()
            .value()
            .bytes(),
        b"v"
    );
}

#[test]
fn review_and_consolidation_persist() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            m.store_episodic(Key::new(b"old").unwrap(), Value::new(b"v").unwrap(), 0)?;
            Ok(())
        })
        .unwrap();
    store
        .transaction(|m| {
            let promoted = m.consolidate(long_term_memory::CONSOLIDATION_NS, 10)?;
            assert_eq!(promoted, 1);
            m.review_episodic(
                &Key::new(b"old").unwrap(),
                long_term_memory::CONSOLIDATION_NS,
            )?;
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    let record = store
        .memory()
        .retrieve_episodic(
            &Key::new(b"old").unwrap(),
            long_term_memory::CONSOLIDATION_NS,
        )
        .unwrap()
        .unwrap();
    assert!(record.is_consolidated());
    assert_eq!(record.reviews(), 1);
    assert_eq!(store.memory().stats().consolidations, 1);
    assert_eq!(store.memory().stats().reviews, 1);
}

#[test]
fn forgets_and_deletes_persist() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            sample(m, 0)?;
            m.forget_semantic(&Key::new(b"paris").unwrap(), 10)?;
            m.forget_episodic(&Key::new(b"trip").unwrap(), 10)?;
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.memory().explicit_len(), 0);
    assert_eq!(store.memory().procedural_len(), 1);
    assert_eq!(store.memory().stats().forgets, 2);
}

#[test]
fn no_change_transaction_commits_nothing() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| m.store_semantic(Key::new(b"a").unwrap(), Value::new(b"v").unwrap(), 1))
        .unwrap();
    let value = store.transaction(|_| Ok(42)).unwrap();
    assert_eq!(value, 42);
    assert_eq!(store.recovery().generation, 1, "no-op commits nothing");
    // Rejected closures leave no trace.
    assert!(store
        .transaction(|_m| Err::<(), _>(long_term_memory::Error::Invalid("no")))
        .is_err());
    assert_eq!(store.recovery().generation, 1);
    assert_eq!(store.memory().semantic_len(), 1);
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.recovery().generation, 1);
}

#[test]
fn transaction_rejections() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| m.store_semantic(Key::new(b"a").unwrap(), Value::new(b"v").unwrap(), 100))
        .unwrap();
    // Wholesale replacement that shrinks telemetry is rejected at publish.
    assert!(
        store
            .transaction(|m| {
                *m = Memory::new();
                Ok(())
            })
            .is_err(),
        "empty replacement decreases telemetry"
    );
    assert_eq!(store.memory().semantic_len(), 1);
    // Clock rewind inside a closure is caught by the mutator itself.
    assert!(store
        .transaction(|m| m.store_semantic(Key::new(b"c").unwrap(), Value::new(b"v").unwrap(), 99))
        .is_err());
    assert_eq!(store.memory().semantic_len(), 1);
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(
        store.recovery().generation,
        1,
        "rejected transactions commit nothing"
    );
    assert!(store
        .memory()
        .retrieve_semantic(&Key::new(b"a").unwrap(), 100)
        .unwrap()
        .is_some());
}

#[test]
fn wholesale_rebuild_transaction_is_legitimate() {
    // Replacing the candidate and repopulating it is a valid transaction:
    // the diff must tombstone the old state and upsert the new one.
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| m.store_semantic(Key::new(b"old").unwrap(), Value::new(b"v").unwrap(), 1))
        .unwrap();
    store
        .transaction(|m| {
            *m = Memory::new();
            m.store_semantic(Key::new(b"new").unwrap(), Value::new(b"v").unwrap(), 2)?;
            m.practice(Key::new(b"skill").unwrap(), 2)?;
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    let m = store.memory();
    assert_eq!(m.explicit_len(), 1);
    assert!(m
        .retrieve_semantic(&Key::new(b"new").unwrap(), 2)
        .unwrap()
        .is_some());
    assert!(
        m.retrieve_semantic(&Key::new(b"old").unwrap(), 2)
            .unwrap()
            .is_none(),
        "old state tombstoned"
    );
    assert_eq!(m.procedural_len(), 1);
    assert_eq!(m.last_mutation_ns(), 2);
}

#[test]
fn torn_tail_recovers_and_reports_degraded() {
    let temp = Temp::new();
    {
        let mut store = Store::create(temp.path()).unwrap();
        store
            .transaction(|m| {
                m.store_semantic(Key::new(b"kept").unwrap(), Value::new(b"v").unwrap(), 1)
            })
            .unwrap();
    }
    // Simulate a torn commit: append the beginning of a batch that never
    // completes (tag, length, partial payload, no checksum).
    let mut bytes = std::fs::read(temp.path()).unwrap();
    bytes.extend_from_slice(&[b'B', 0x40, 0x00, 0x00, 0x00]);
    bytes.extend_from_slice(&[0xABu8; 20]);
    std::fs::write(temp.path(), &bytes).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let recovery = store.recovery();
    assert!(recovery.degraded);
    assert_eq!(recovery.truncated_bytes, 25);
    assert_eq!(recovery.generation, 1, "torn commit not counted");
    assert_eq!(store.memory().semantic_len(), 1);
    assert_eq!(
        store
            .memory()
            .retrieve_semantic(&Key::new(b"kept").unwrap(), 3)
            .unwrap()
            .unwrap()
            .value()
            .bytes(),
        b"v"
    );
    // Store remains writable after recovery.
    let mut store = store;
    store
        .transaction(|m| m.store_semantic(Key::new(b"next").unwrap(), Value::new(b"v").unwrap(), 5))
        .unwrap();
    assert_eq!(store.recovery().generation, 2);
}

#[test]
fn mid_log_corruption_refused() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    for i in 0..5u64 {
        store
            .transaction(|m| {
                m.store_semantic(
                    Key::new(format!("k{i}").as_bytes()).unwrap(),
                    Value::new(b"v").unwrap(),
                    i,
                )
            })
            .unwrap();
    }
    drop(store);
    // Flip a byte inside the SECOND batch payload but keep the file complete:
    // a later valid batch follows, so truncation would destroy data.
    let mut bytes = std::fs::read(temp.path()).unwrap();
    let flip_at = 96 + 5 + 40; // inside batch 1 payload
    bytes[flip_at] ^= 0x02;
    std::fs::write(temp.path(), &bytes).unwrap();
    assert!(Store::open(temp.path()).is_err());
}

#[test]
fn header_damage_refused() {
    let temp = Temp::new();
    {
        let mut store = Store::create(temp.path()).unwrap();
        store
            .transaction(|m| {
                m.store_semantic(Key::new(b"a").unwrap(), Value::new(b"v").unwrap(), 1)
            })
            .unwrap();
    }
    let mut bytes = std::fs::read(temp.path()).unwrap();
    bytes[2] ^= 0xFF; // inside magic/version
    std::fs::write(temp.path(), &bytes).unwrap();
    assert!(Store::open(temp.path()).is_err());
    // Truncated below header size.
    std::fs::write(temp.path(), &bytes[..40]).unwrap();
    assert!(Store::open(temp.path()).is_err());
}

#[test]
fn second_handle_is_busy() {
    let temp = Temp::new();
    let _store = Store::create(temp.path()).unwrap();
    assert!(matches!(
        Store::open(temp.path()),
        Err(long_term_memory::Error::Busy)
    ));
    assert!(matches!(
        Store::create(temp.path()),
        Err(long_term_memory::Error::Io(_))
    ));
    drop(_store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.recovery().generation, 0);
}

#[test]
fn checkpoint_compacts_and_continues() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    for i in 0..200u64 {
        store
            .transaction(|m| {
                m.store_semantic(
                    Key::new(format!("key-{:03}", i).as_bytes()).unwrap(),
                    Value::new(format!("value-{}", i).as_bytes()).unwrap(),
                    i,
                )
            })
            .unwrap();
    }
    let before = std::fs::metadata(temp.path()).unwrap().len();
    store.checkpoint().unwrap();
    let after = std::fs::metadata(temp.path()).unwrap().len();
    assert_eq!(
        store.recovery().generation,
        201,
        "snapshot batch continues the sequence"
    );
    assert_eq!(store.memory().semantic_len(), 200);
    // Compaction actually removed append history.
    assert!(after < before, "before={before} after={after}");
    // File shape: header + one batch.
    let mut store = store;
    store
        .transaction(|m| {
            m.forget_semantic(&Key::new(b"key-000").unwrap(), 200)?;
            m.store_semantic(
                Key::new(b"key-new").unwrap(),
                Value::new(b"v").unwrap(),
                201,
            )
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.recovery().generation, 202);
    assert_eq!(store.memory().semantic_len(), 200);
    assert!(store
        .memory()
        .retrieve_semantic(&Key::new(b"key-000").unwrap(), 202)
        .unwrap()
        .is_none());
    assert_eq!(store.memory().stats().explicit_stores, 201);
    assert_eq!(store.memory().stats().forgets, 1);
}

#[test]
fn checkpoint_preserves_everything_across_reopen() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            sample(m, 10)?;
            m.consolidate(10_000_000_000_000_000, 10)?;
            Ok(())
        })
        .unwrap();
    store.checkpoint().unwrap();
    let expected = store.memory().clone();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert_eq!(store.memory(), &expected);
    assert_eq!(
        store.recovery().generation,
        2,
        "create + sample + checkpoint"
    );
    // Checkpoint of an empty fresh store also works.
    let temp2 = Temp::new();
    let mut store = Store::create(temp2.path()).unwrap();
    store.checkpoint().unwrap();
    drop(store);
    let store = Store::open(temp2.path()).unwrap();
    assert!(store.memory().is_empty());
    assert_eq!(store.recovery().generation, 1);
}

#[test]
fn cleared_memory_persists_as_tombstones() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            sample(m, 1)?;
            Ok(())
        })
        .unwrap();
    store.transaction(|m| m.clear(20)).unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    assert!(store.memory().is_empty());
    assert_eq!(store.memory().last_mutation_ns(), 20);
    assert_eq!(
        store.memory().stats().explicit_stores,
        2,
        "telemetry survives clear"
    );
}

#[test]
fn recovery_health_struct_roundtrip() {
    let r = Recovery {
        generation: 9,
        replayed: 3,
        degraded: true,
        truncated_bytes: 17,
    };
    assert_eq!(r, Recovery { ..r });
}

#[test]
fn implicit_only_transaction_roundtrip() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            for t in 0..5u64 {
                m.condition(Key::new(b"cs").unwrap(), 1.0, t)?;
                m.practice(Key::new(b"sk").unwrap(), t)?;
                m.expose(Key::new(b"st").unwrap(), t)?;
            }
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    let m = store.memory();
    let v5 = 1.0 - 0.85f64.powi(5);
    let cs = m
        .conditioning(&Key::new(b"cs").unwrap(), 4)
        .unwrap()
        .unwrap();
    assert!((cs.strength() - v5).abs() < 1e-12);
    assert_eq!(cs.trials(), 5);
    assert_eq!(
        m.procedural(&Key::new(b"sk").unwrap(), 4)
            .unwrap()
            .unwrap()
            .practices(),
        5
    );
    assert_eq!(
        m.priming(&Key::new(b"st").unwrap(), 4)
            .unwrap()
            .unwrap()
            .exposures(),
        5
    );
    assert_eq!(
        m.prime_latency(&Key::new(b"st").unwrap(), 500, 4).unwrap(),
        450
    );
    assert_eq!(m.stats().trials, 5);
}

#[test]
fn diff_uses_journal_for_small_transactions() {
    // A transaction touching few records must not depend on store size:
    // time a small transaction on a large store indirectly by committing a
    // large store, then verifying the appended batch stays tiny.
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            for i in 0..2000u64 {
                m.store_semantic(
                    Key::new(format!("k{:04}", i).as_bytes()).unwrap(),
                    Value::new(b"some reasonably sized value payload").unwrap(),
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
                2000,
            )
        })
        .unwrap();
    let after = std::fs::metadata(temp.path()).unwrap().len();
    let delta = after - before;
    assert!(delta < 500, "small commit appended {delta} bytes, not O(n)");
    assert_eq!(store.memory().semantic_len(), 2001);
}

#[test]
fn overwrite_via_store_updates_only_value() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            let key = Key::new(b"k").unwrap();
            m.store_semantic(key, Value::new(b"v1").unwrap(), 1)?;
            m.review_semantic(&key, 2)?;
            m.store_semantic(key, Value::new(b"v2").unwrap(), 3)?;
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    let r = store
        .memory()
        .retrieve_semantic(&Key::new(b"k").unwrap(), 3)
        .unwrap()
        .unwrap();
    assert_eq!(r.value().bytes(), b"v2");
    assert_eq!(r.reviews(), 1);
    assert_eq!(r.created_at(), 1);
}

#[test]
fn both_explicit_kinds_route_independently_on_disk() {
    let temp = Temp::new();
    let mut store = Store::create(temp.path()).unwrap();
    store
        .transaction(|m| {
            let key = Key::new(b"same").unwrap();
            m.store_explicit(Kind::Episodic, key, Value::new(b"event").unwrap(), 1)?;
            m.store_explicit(Kind::Semantic, key, Value::new(b"fact").unwrap(), 2)?;
            m.forget_explicit(Kind::Episodic, &key, 3)?;
            Ok(())
        })
        .unwrap();
    drop(store);
    let store = Store::open(temp.path()).unwrap();
    let m = store.memory();
    assert!(m
        .retrieve_episodic(&Key::new(b"same").unwrap(), 3)
        .unwrap()
        .is_none());
    let r = m
        .retrieve_semantic(&Key::new(b"same").unwrap(), 3)
        .unwrap()
        .unwrap();
    assert_eq!(r.value().bytes(), b"fact");
    assert_eq!(m.explicit_len(), 1);
}
