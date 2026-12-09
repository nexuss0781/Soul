use std::collections::{HashMap, HashSet};
use text_perception::{MAX_SYMBOLS, Signal, TextError, TextPerception};

fn signal(bytes: &[u8]) -> Signal {
    Signal::new(bytes.to_vec()).unwrap()
}

#[test]
fn roundtrip() {
    let mut inventory = TextPerception::new();
    for (i, bytes) in [vec![], vec![255, 0], vec![195, 169], vec![255, 0]]
        .iter()
        .enumerate()
    {
        inventory.perceive(&signal(bytes), i as u64).unwrap();
    }
    let bytes = inventory.to_bytes();
    let mut restored = TextPerception::from_bytes(&bytes).unwrap();
    assert_eq!(restored.to_bytes(), bytes);
    assert_eq!(restored.symbol_count(), inventory.symbol_count());
    for id in 0..inventory.symbol_count() as u16 {
        assert_eq!(restored.signal_of(id), inventory.signal_of(id));
    }
    let next = restored.perceive(&signal(&[255, 0]), 10).unwrap();
    assert!(!next.novel);
    assert_eq!(next.symbol, 1);
    assert_eq!(next.exposures, 3);
    assert_eq!(restored.perceive(&signal(&[42]), 11).unwrap().symbol, 3);
}

#[test]
fn identity_is_total() {
    // Evaluator-only scalar framing: no decoding enters the implementation.
    let corpus: Vec<_> = "Aa 90!?éΩ中🦀e\u{301}\n\t"
        .chars()
        .map(|c| {
            let mut buf = [0; 4];
            signal(c.encode_utf8(&mut buf).as_bytes())
        })
        .collect();
    let mut inventory = TextPerception::new();
    let mut expected = HashMap::new();
    let mut counts = HashMap::new();
    let mut seed = 71u64;
    for at in 0..100_000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let sample = &corpus[(seed >> 32) as usize % corpus.len()];
        let perceived = inventory.perceive(sample, at).unwrap();
        let id = *expected
            .entry(sample.as_bytes().to_vec())
            .or_insert(perceived.symbol);
        let count = counts.entry(id).or_insert(0);
        *count += 1;
        assert_eq!(perceived.symbol, id);
        assert_eq!(perceived.exposures, *count);
        assert_eq!(perceived.novel, *count == 1);
    }
    assert_eq!(inventory.symbol_count(), expected.len());
    assert_eq!(expected.len(), corpus.len());
    assert!(inventory.perceive(&signal(&[255]), 100_001).unwrap().novel);
}

#[test]
fn inventory_grows_by_one() {
    let mut inventory = TextPerception::new();
    assert_eq!(inventory.symbol_count(), 0);
    for id in 0..300u16 {
        let sample = signal(&id.to_le_bytes());
        let result = inventory.perceive(&sample, id as u64).unwrap();
        assert!(result.novel);
        assert_eq!(result.symbol, id);
        assert_eq!(inventory.symbol_count(), id as usize + 1);
        assert!(!inventory.perceive(&sample, id as u64).unwrap().novel);
        assert_eq!(inventory.symbol_count(), id as usize + 1);
    }
}

#[test]
fn space_is_not_special() {
    let mut inventory = TextPerception::new();
    for (id, bytes) in [b"x".as_slice(), b" ", b"7", b"!"].iter().enumerate() {
        assert_eq!(
            inventory.perceive(&signal(bytes), 0).unwrap().symbol,
            id as u16
        );
    }
    assert_eq!(inventory.id_of(b" "), Some(1));
}

#[test]
fn multibyte_is_one_signal() {
    let mut inventory = TextPerception::new();
    for (id, bytes) in [vec![0xc3, 0xa9], vec![0xc3], vec![0xa9]]
        .iter()
        .enumerate()
    {
        assert_eq!(
            inventory.perceive(&signal(bytes), 0).unwrap().symbol,
            id as u16
        );
    }
}

#[test]
fn no_canonical_equivalence() {
    let mut inventory = TextPerception::new();
    for bytes in [&[0xc3, 0xa9][..], &[0x65, 0xcc, 0x81], &[0x41], &[0x61]] {
        assert!(inventory.perceive(&signal(bytes), 0).unwrap().novel);
    }
    assert_eq!(inventory.symbol_count(), 4);
}

#[test]
fn order_free() {
    let samples: Vec<_> = (0..257u16).map(|i| signal(&i.to_le_bytes())).collect();
    let mut a = TextPerception::new();
    let mut b = TextPerception::new();
    for i in 0..samples.len() {
        a.perceive(&samples[i], i as u64).unwrap();
        b.perceive(&samples[(i * 17 + 3) % samples.len()], i as u64)
            .unwrap();
    }
    let mut a_ids = HashSet::new();
    let mut b_ids = HashSet::new();
    for sample in samples {
        let ai = a.id_of(sample.as_bytes()).unwrap();
        let bi = b.id_of(sample.as_bytes()).unwrap();
        assert!(a_ids.insert(ai));
        assert!(b_ids.insert(bi));
        assert_eq!(a.signal_of(ai), b.signal_of(bi));
    }
}

#[test]
fn capacity_is_declared() {
    let mut inventory = TextPerception::new();
    for id in 0..MAX_SYMBOLS {
        assert_eq!(
            inventory
                .perceive(&signal(&(id as u16).to_le_bytes()), 0)
                .unwrap()
                .symbol,
            id as u16
        );
    }
    let before = inventory.to_bytes();
    assert!(matches!(
        inventory.perceive(&signal(&[1, 2, 3]), 0),
        Err(TextError::CapacityExceeded)
    ));
    assert_eq!(inventory.to_bytes(), before);
    assert!(!inventory.perceive(&signal(&[0, 0]), 1).unwrap().novel);
    assert_eq!(
        TextPerception::from_bytes(&inventory.to_bytes())
            .unwrap()
            .symbol_count(),
        MAX_SYMBOLS
    );
    assert!(matches!(
        Signal::new(vec![0; 65]),
        Err(TextError::SampleTooLarge)
    ));
    assert!(inventory.perceive(&signal(&[0; 64]), 0).is_err());
    let mut fresh = TextPerception::new();
    assert!(fresh.perceive(&signal(&[0; 64]), 0).unwrap().novel);
    assert!(fresh.perceive(&signal(&[]), 0).unwrap().novel);
}

#[test]
fn rejects_corruption_without_panicking() {
    let mut inventory = TextPerception::new();
    inventory.perceive(&signal(&[12]), 10).unwrap();
    inventory.perceive(&signal(&[13]), 11).unwrap();
    let good = inventory.to_bytes();
    for len in 0..good.len() {
        assert!(
            TextPerception::from_bytes(&good[..len]).is_err(),
            "prefix {len}"
        );
    }
    let mut variants = Vec::new();
    for offset in [0, 4, 6, 8, 20, 22, 45] {
        let mut bad = good.clone();
        bad[offset] = 255;
        variants.push(bad);
    }
    let mut duplicate = good.clone();
    duplicate[49] = 12;
    variants.push(duplicate);
    let mut zero_exposures = good.clone();
    zero_exposures[25..29].fill(0);
    variants.push(zero_exposures);
    let mut trailing = good.clone();
    trailing.push(0);
    variants.push(trailing);
    for bad in variants {
        assert!(TextPerception::from_bytes(&bad).is_err());
    }
    // Deterministic arbitrary inputs must never panic.
    let mut seed = 17u64;
    for len in 0..1000 {
        let bytes: Vec<_> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) as u8
            })
            .collect();
        let _ = TextPerception::from_bytes(&bytes);
    }
}

#[test]
fn counters_saturate_and_timestamps_are_preserved() {
    let mut inventory = TextPerception::new();
    inventory.perceive(&signal(&[]), 50).unwrap();
    let mut bytes = inventory.to_bytes();
    bytes[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut inventory = TextPerception::from_bytes(&bytes).unwrap();
    assert_eq!(
        inventory.perceive(&signal(&[]), 2).unwrap().exposures,
        u32::MAX
    );
    let bytes = inventory.to_bytes();
    assert_eq!(&bytes[28..36], &50u64.to_le_bytes());
    assert_eq!(&bytes[36..44], &2u64.to_le_bytes());
}

#[test]
fn atomic_save_reload() {
    let dir = std::env::temp_dir().join(format!("symbols-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("symbols.sym");
    let mut inventory = TextPerception::new();
    inventory.perceive(&signal(&[255]), 1).unwrap();
    inventory.save(&path, 0).unwrap();
    let mut restored = TextPerception::load(&path).unwrap();
    assert_eq!(restored.to_bytes(), inventory.to_bytes());
    restored.perceive(&signal(&[]), 2).unwrap();
    restored.save(&path, 99).unwrap();
    assert_eq!(&std::fs::read(&path).unwrap()[12..20], &0u64.to_le_bytes());
    std::fs::write(dir.join("symbols.sym.tmp"), b"occupied").unwrap();
    let previous = std::fs::read(&path).unwrap();
    assert!(restored.save(&path, 100).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), previous);
    assert_eq!(
        std::fs::read(dir.join("symbols.sym.tmp")).unwrap(),
        b"occupied"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn no_alphabet_in_source() {
    let sources = [
        include_str!("../src/lib.rs"),
        include_str!("../src/signal.rs"),
        include_str!("../src/inventory.rs"),
        include_str!("../src/codec.rs"),
    ];
    // Conservative lexical tripwire, supplemented by source review. Only the
    // format magic may be a byte literal; the implementation has no dependencies.
    for source in sources {
        for forbidden in [
            "char",
            "String",
            "from_utf8",
            "to_lowercase",
            "to_uppercase",
            "split_whitespace",
            "normalize",
            "alphabet",
            "tokenizer",
            "codepoint",
        ] {
            assert!(
                !source.contains(forbidden),
                "forbidden source fragment: {forbidden}"
            );
        }
        let without_magic = source.replace("b\"SYM1\"", "");
        assert!(!without_magic.contains("b\""));
        assert!(!without_magic.contains("b'"));
        assert!(!source.contains("0x"));
    }
    let manifest = include_str!("../Cargo.toml");
    assert!(manifest.trim_end().ends_with("[dependencies]"));
}
