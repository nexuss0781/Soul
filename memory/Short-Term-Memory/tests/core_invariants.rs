//! Core mathematical and FIFO invariant tests for short-term memory.

use short_term_memory::{Config, Decay, Error, Memory};

const SEC: u64 = 1_000_000_000;

#[test]
fn theorem_4_1_capacity_and_config_bounds() {
    let miller = Config::miller();
    assert_eq!(miller.capacity(), 7);
    let cowan = Config::core();
    assert_eq!(cowan.capacity(), 4);

    for cap in 3..=9 {
        let cfg = Config::new(cap, 4096, 256, Decay::peterson()).expect("valid capacity");
        assert_eq!(cfg.capacity(), cap);
    }
    for bad_cap in [0, 1, 2, 10, 100] {
        assert!(matches!(
            Config::new(bad_cap, 4096, 256, Decay::peterson()),
            Err(Error::Config(_))
        ));
    }
    for bad_bytes in [0, 3, 65_537] {
        assert!(matches!(
            Config::new(7, bad_bytes, 16, Decay::peterson()),
            Err(Error::Config(_))
        ));
    }
    for bad_items in [0, 257] {
        assert!(matches!(
            Config::new(7, 4096, bad_items, Decay::peterson()),
            Err(Error::Config(_))
        ));
    }
    for bad_rate in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            Config::new(7, 4096, 16, Decay::Peterson { lambda: bad_rate }),
            Err(Error::Config(_))
        ));
        assert!(matches!(
            Config::new(
                7,
                4096,
                16,
                Decay::Combined {
                    a: 0.05,
                    b: bad_rate
                }
            ),
            Err(Error::Config(_))
        ));
    }
}

#[test]
fn theorem_4_2_peterson_decay_and_half_life() {
    let decay = Decay::peterson();
    let hl = decay.half_life_secs().unwrap();
    assert!((hl - std::f64::consts::LN_2 / 0.10).abs() < 1e-12);
    assert!((6.0..=9.0).contains(&hl));

    let mut mem = Memory::new(Config::miller());
    let adm = mem.enqueue_single(b"KQF", 42, 0).unwrap();

    let empirical = [(3u64, 0.80f64), (6, 0.50), (18, 0.20)];
    for (t_s, emp) in empirical {
        let r = mem.retention(adm.id, t_s * SEC).unwrap();
        let expected = (-0.10 * t_s as f64).exp();
        assert!((r - expected).abs() < 1e-12);
        assert!(
            (r - emp).abs() < 0.06,
            "deviation exceeded 6% at t={t_s}s: {r}"
        );
    }

    let r30 = mem.retention(adm.id, 30 * SEC).unwrap();
    assert!((r30 - (-3.0f64).exp()).abs() < 1e-12);
}

#[test]
fn theorem_4_3_rehearsal_maintenance_and_scheduling() {
    // Part 1: Canonical Peterson (lambda = 0.10) maintenance rehearsal every 2s over 30s.
    let mut pet = Memory::new(Config::core());
    let target = pet.enqueue_single(b"maintained", 1, 0).unwrap().id;
    let unmaintained = pet.enqueue_single(b"unmaintained", 2, 0).unwrap().id;
    let min_peterson = (-0.10 * 2.0_f64).exp();
    for step in 1..=15u64 {
        let t = step * 2 * SEC;
        let before = pet.retention(target, t).unwrap();
        assert!((before - min_peterson).abs() < 1e-12);
        pet.rehearse(target, t).unwrap();
        assert!((pet.retention(target, t).unwrap() - 1.0).abs() < 1e-15);
    }
    assert!((pet.retention(unmaintained, 30 * SEC).unwrap() - (-3.0f64).exp()).abs() < 1e-12);

    // Part 2: Combined model — rehearsal resets both temporal clock and interference baseline,
    // without changing FIFO order or original insertion timestamp.
    let cfg = Config::new(4, 1024, 16, Decay::combined()).unwrap();
    let mut mem = Memory::new(cfg);

    let a = mem.enqueue_single(b"alpha", 1, 10 * SEC).unwrap().id;
    let b = mem.enqueue_single(b"beta", 2, 10 * SEC).unwrap().id;
    let c = mem.enqueue_single(b"gamma", 3, 10 * SEC).unwrap().id;

    // Before first rehearsal, `a` has 2 intervening exposures (`b` and `c`).
    let before_first = mem.retention(a, 12 * SEC).unwrap();
    assert!((before_first - (-0.05 * 2.0 - 0.08 * 2.0_f64).exp()).abs() < 1e-12);
    mem.rehearse(a, 12 * SEC).unwrap();
    assert_eq!(mem.inspect(a, 12 * SEC).unwrap().intervening_exposures, 0);

    let min_combined = (-0.05 * 2.0_f64).exp();
    for step in 2..=15u64 {
        let t = (10 + step * 2) * SEC;
        let before = mem.retention(a, t).unwrap();
        assert!((before - min_combined).abs() < 1e-12);
        mem.rehearse(a, t).unwrap();
        assert!((mem.retention(a, t).unwrap() - 1.0).abs() < 1e-15);
    }
    let unrehearsed = mem.retention(b, 40 * SEC).unwrap();
    assert!(unrehearsed < 0.25);

    let ids: Vec<u64> = mem.iter().map(|ch| ch.id()).collect();
    assert_eq!(ids, vec![a, b, c]);
    assert_eq!(mem.get(a).unwrap().inserted_at(), 10 * SEC);
    assert_eq!(mem.get(a).unwrap().rehearsed_at(), 40 * SEC);

    // Stalest-first due scheduling: b and c were last activated at 10s; a at 40s.
    let due = mem.due_for_rehearsal(5 * SEC, 42 * SEC).unwrap();
    assert_eq!(due, vec![b, c]);
}

#[test]
fn theorem_4_4_chunking_effective_capacity_and_framing() {
    for cap in [4usize, 7] {
        let cfg = Config::new(cap, 4096, 16, Decay::peterson()).unwrap();
        for k in [2usize, 3, 4] {
            assert_eq!(cfg.effective_raw_capacity(k).unwrap(), cap * k);
        }
        let mut mem = Memory::new(cfg);
        for slot in 0..cap {
            let i0 = format!("s{slot}-0");
            let i1 = b"".to_vec(); // empty raw item is explicitly valid
            let i2 = vec![0u8, 255, slot as u8];
            mem.enqueue(
                &[i0.as_bytes(), i1.as_slice(), i2.as_slice()],
                slot as u128,
                100,
            )
            .unwrap();
        }
        assert!(mem.is_full());
        assert_eq!(mem.len(), cap);
        assert_eq!(mem.raw_item_count(), cap * 3);

        let first = mem.peek().unwrap();
        let decoded: Vec<&[u8]> = first.items().collect();
        assert_eq!(
            decoded,
            vec![b"s0-0".as_slice(), b"".as_slice(), &[0, 255, 0]]
        );
    }
}

#[test]
fn theorem_4_5_combined_decay_and_interference() {
    let cfg = Config::new(7, 1024, 8, Decay::combined()).unwrap();
    let mut mem = Memory::new(cfg);

    let target = mem
        .enqueue(&[b"one".as_slice(), b"two".as_slice()], 99, 0)
        .unwrap()
        .id;
    // Immediately after admission: 0 intervening exposures.
    assert_eq!(mem.inspect(target, 0).unwrap().intervening_exposures, 0);
    assert!((mem.retention(target, 3 * SEC).unwrap() - (-0.15f64).exp()).abs() < 1e-12);

    // Admit 2 multi-item chunks and 3 external distractors -> I = 5 exposures.
    mem.enqueue(
        &[b"c1a".as_slice(), b"c1b".as_slice(), b"c1c".as_slice()],
        0,
        SEC,
    )
    .unwrap();
    mem.enqueue_single(b"c2", 0, 2 * SEC).unwrap();
    mem.record_distractors(3, 3 * SEC).unwrap();

    let r_3_5 = {
        let st_3_5 = mem.inspect(target, 3 * SEC).unwrap();
        assert_eq!(st_3_5.intervening_exposures, 5);
        assert!((st_3_5.retention - (-0.05 * 3.0 - 0.08 * 5.0f64).exp()).abs() < 1e-12);
        st_3_5.retention
    };

    // Rejected enqueue, peek, retention, and other-item rehearsal do NOT add exposures.
    assert!(matches!(
        mem.enqueue::<&[u8]>(&[], 0, 3 * SEC),
        Err(Error::Chunk(_))
    ));
    let _ = mem.peek();
    mem.rehearse(2, 3 * SEC).unwrap();
    assert_eq!(
        mem.inspect(target, 3 * SEC).unwrap().intervening_exposures,
        5
    );

    // Add 5 more distractors -> I = 10 at t = 6s.
    mem.record_distractors(5, 6 * SEC).unwrap();
    let r_6_10 = mem.retention(target, 6 * SEC).unwrap();
    assert!((r_6_10 - (-0.05 * 6.0 - 0.08 * 10.0f64).exp()).abs() < 1e-12);
    assert!(r_6_10 < r_3_5);
}

#[test]
fn fifo_wraparound_invariants_and_atomic_errors() {
    let cfg = Config::new(4, 32, 4, Decay::peterson()).unwrap();
    let mut mem = Memory::new(cfg);

    for i in 1..=25u64 {
        let payload = [i as u8; 8];
        let adm = mem.enqueue_single(&payload, u128::from(i), i * 10).unwrap();
        assert_eq!(adm.id, i);
        if i <= 4 {
            assert!(adm.evicted.is_none());
        } else {
            let ev = adm.evicted.expect("must evict oldest when full");
            assert_eq!(ev.id(), i - 4);
        }
        assert!(mem.len() <= 4);
        assert!(mem.encoded_bytes() <= cfg.payload_bound());
    }

    // Resident IDs are [22, 23, 24, 25].
    let resident: Vec<u64> = mem.iter().map(|c| c.id()).collect();
    assert_eq!(resident, vec![22, 23, 24, 25]);

    // Clock regression leaves state untouched.
    let before_stats = mem.stats();
    assert!(matches!(
        mem.enqueue_single(b"bad", 0, 249),
        Err(Error::ClockRegression)
    ));
    assert!(matches!(mem.dequeue(249), Err(Error::ClockRegression)));
    assert!(matches!(mem.rehearse(22, 249), Err(Error::ClockRegression)));
    assert!(matches!(
        mem.retention(22, 249),
        Err(Error::ClockRegression)
    ));
    assert_eq!(mem.stats(), before_stats);

    // Oversized payload leaves queue and counters untouched.
    assert!(matches!(
        mem.enqueue_single(&[0u8; 29], 0, 260),
        Err(Error::Chunk(_))
    ));
    assert_eq!(mem.stats(), before_stats);
    assert_eq!(mem.next_id(), 26);

    // Dequeue removes oldest (22), then clear removes remaining 3 without resetting next_id.
    let d = mem.dequeue(260).unwrap().unwrap();
    assert_eq!(d.id(), 22);
    assert_eq!(mem.clear(270).unwrap(), 3);
    assert!(mem.is_empty());
    assert_eq!(mem.next_id(), 26);

    let after_clear = mem.enqueue_single(b"ok", 1, 280).unwrap();
    assert_eq!(after_clear.id, 26);
}
