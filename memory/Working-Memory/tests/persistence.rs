//! Durable transaction, recovery, locking and malformed-input tests.
mod common;
use common::Temp;
use working_memory::{
    Atom, Error, Memory, Modality::*, Payload, Store, Task, BANK_SIZE, FILE_SIZE,
};

#[test]
fn complete_state_round_trip_maximum_payloads_and_fixed_file_size() {
    let path = Temp::new();
    let mut s = Store::create(path.path()).unwrap();
    let payload = Payload::new(&[Atom::new(&[0xff; 256]).unwrap(); 4]).unwrap();
    s.transaction(|m| {
        for _ in 0..4 {
            let p = m.speak(payload, 500_000_000, u128::MAX, 1)?.id;
            let v = m.observe(payload, u128::MAX, 1)?.id;
            m.bind(Some(p), Some(v), Some(u128::MAX), 1)?;
        }
        m.coordinate(
            Task {
                id: 1,
                modality: Phonological,
            },
            Task {
                id: 2,
                modality: Visual,
            },
            2,
        )?;
        m.inhibit_binding(true, 2)?;
        Ok(())
    })
    .unwrap();
    let expected = s.memory().clone();
    assert_eq!(s.recovery().generation, 2);
    drop(s);
    let mut s = Store::open(path.path()).unwrap();
    assert_eq!(*s.memory(), expected);
    for _ in 0..30 {
        s.transaction(|_| Ok(())).unwrap();
    }
    assert_eq!(
        std::fs::metadata(path.path()).unwrap().len(),
        FILE_SIZE as u64
    );
    assert!(!s.recovery().degraded);
}
#[test]
fn rejected_and_panicking_transactions_do_not_publish() {
    let path = Temp::new();
    drop(Store::create(path.path()).unwrap());
    let disk = std::fs::read(path.path()).unwrap();
    let mut s = Store::open(path.path()).unwrap();
    let generation = s.recovery();
    assert!(s
        .transaction(|m| {
            m.observe(Payload::single(b"not committed")?, 0, 1)?;
            Err::<(), _>(Error::NotFound)
        })
        .is_err());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = s.transaction::<()>(|m| {
            m.observe(Payload::single(b"not committed")?, 0, 1)?;
            panic!("host callback panic");
        });
    }));
    assert!(panic.is_err());
    assert_eq!(*s.memory(), Memory::new());
    assert_eq!(s.recovery(), generation);
    drop(s); // Windows byte-range locks also exclude separate raw readers.
    assert_eq!(std::fs::read(path.path()).unwrap(), disk);
    let mut s = Store::open(path.path()).unwrap();
    s.transaction(|m| m.observe(Payload::single(b"committed")?, 0, 1))
        .unwrap();
}
#[test]
fn exclusive_lock_and_create_new_are_enforced() {
    let path = Temp::new();
    let s = Store::create(path.path()).unwrap();
    assert!(matches!(Store::open(path.path()), Err(Error::Busy)));
    assert!(Store::create(path.path()).is_err());
    drop(s);
    assert!(Store::open(path.path()).is_ok());
}
#[test]
fn newest_bank_corruption_recovers_previous_snapshot_and_repair() {
    let path = Temp::new();
    let mut s = Store::create(path.path()).unwrap();
    s.transaction(|m| m.observe(Payload::single(b"a")?, 0, 0))
        .unwrap();
    let old = s.memory().clone();
    s.transaction(|m| m.observe(Payload::single(b"b")?, 0, 0))
        .unwrap();
    let active = usize::from(s.recovery().active_bank);
    drop(s);
    let mut bytes = std::fs::read(path.path()).unwrap();
    bytes[64 + active * BANK_SIZE + 100] ^= 1;
    std::fs::write(path.path(), &bytes).unwrap();
    let mut s = Store::open(path.path()).unwrap();
    assert_eq!(s.memory(), &old);
    assert!(s.recovery().degraded);
    s.transaction(|_| Ok(())).unwrap();
    drop(s);
    assert!(!Store::open(path.path()).unwrap().recovery().degraded);
    bytes[64 + (1 - active) * BANK_SIZE + 100] ^= 1;
    std::fs::write(path.path(), bytes).unwrap();
    assert!(matches!(Store::open(path.path()), Err(Error::Corrupt(_))));
}
#[test]
fn torn_inactive_writes_at_structural_boundaries() {
    let path = Temp::new();
    drop(Store::create(path.path()).unwrap());
    let initial = std::fs::read(path.path()).unwrap();
    let mut s = Store::open(path.path()).unwrap();
    s.transaction(|m| m.observe(Payload::single(b"new")?, 0, 1))
        .unwrap();
    drop(s);
    let committed = std::fs::read(path.path()).unwrap();
    for cut in [
        0,
        1,
        7,
        8,
        15,
        16,
        19,
        20,
        23,
        24,
        25,
        64,
        128,
        1024,
        BANK_SIZE - 4,
        BANK_SIZE - 1,
        BANK_SIZE,
    ] {
        let mut torn = initial.clone();
        torn[64 + BANK_SIZE..64 + BANK_SIZE + cut]
            .copy_from_slice(&committed[64 + BANK_SIZE..64 + BANK_SIZE + cut]);
        std::fs::write(path.path(), torn).unwrap();
        let s = Store::open(path.path()).unwrap();
        assert_eq!(s.memory().len(), usize::from(cut == BANK_SIZE), "cut={cut}");
    }
}
#[test]
fn malformed_length_version_header_and_both_banks_reject() {
    let path = Temp::new();
    drop(Store::create(path.path()).unwrap());
    let valid = std::fs::read(path.path()).unwrap();
    for length in [0, 1, 63, 64, 65, FILE_SIZE - 1, FILE_SIZE + 1] {
        let mut bad = valid.clone();
        bad.resize(length, 0);
        std::fs::write(path.path(), bad).unwrap();
        assert!(matches!(Store::open(path.path()), Err(Error::Corrupt(_))));
    }
    for offset in 0..64 {
        let mut bad = valid.clone();
        bad[offset] ^= 0x80;
        std::fs::write(path.path(), bad).unwrap();
        assert!(matches!(Store::open(path.path()), Err(Error::Corrupt(_))));
    }
    let mut seed = 1u64;
    for _ in 0..128 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut bad = valid.clone();
        bad[64 + seed as usize % BANK_SIZE] ^= 1;
        std::fs::write(path.path(), bad).unwrap();
        assert!(matches!(Store::open(path.path()), Err(Error::Corrupt(_))));
    }
}

#[test]
fn host_cannot_rewind_durable_lineage_by_replacing_candidate() {
    let path = Temp::new();
    let mut s = Store::create(path.path()).unwrap();
    s.transaction(|m| m.observe(Payload::single(b"first")?, 7, 1))
        .unwrap();
    let stale = s.memory().clone();
    s.transaction(|m| m.clear(2)).unwrap();
    let committed = s.memory().clone();
    assert!(s
        .transaction(|m| {
            *m = Memory::new();
            Ok(())
        })
        .is_err());
    assert!(s
        .transaction(|m| {
            *m = stale;
            Ok(())
        })
        .is_err());
    assert_eq!(s.memory(), &committed);
}
