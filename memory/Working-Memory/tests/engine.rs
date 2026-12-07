//! Direct tests of paper equations, bounded manipulation and executive behavior.
use working_memory::{
    word_capacity, Atom, Error, ItemId, Manipulation, Memory, Modality::*, Payload, Task,
};
fn p(s: &[u8]) -> Payload {
    Payload::single(s).unwrap()
}

#[test]
fn equations_and_real_rehearsal() {
    let mut m = Memory::new();
    let id = m.speak(p(b"hello"), 500_000_000, 7, 0).unwrap().id;
    for (now, expected) in [
        (500_000_000, 0.7788007830714049),
        (1_000_000_000, 0.6065306597126334),
        (2_000_000_000, 0.36787944117144233),
    ] {
        assert!((m.retention(id, now).unwrap() - expected).abs() < 1e-14);
    }
    assert_eq!(word_capacity(300_000_000).unwrap(), 6);
    assert_eq!(word_capacity(500_000_000).unwrap(), 4);
    assert_eq!(word_capacity(700_000_000).unwrap(), 2);
    assert!(word_capacity(0).is_err());
    assert_eq!(word_capacity(u64::MAX).unwrap(), 0);
    m.rehearse(id, 2_000_000_000).unwrap();
    assert_eq!(m.retention(id, 2_000_000_000).unwrap(), 1.0);
    assert!((m.retention(id, 4_000_000_000).unwrap() - (-1f64).exp()).abs() < 1e-14);
    assert_eq!(m.retention(id, u64::MAX).unwrap(), 0.0);
    assert!(matches!(m.retention(id, 1), Err(Error::ClockRegression)));
}
#[test]
fn word_budget_and_fifo_capacity() {
    for (duration, expected) in [
        (300_000_000, 4),
        (500_000_000, 4),
        (700_000_000, 2),
        (2_000_000_000, 1),
    ] {
        let mut m = Memory::new();
        for i in 0..30 {
            m.speak(p(b"word"), duration, 0, i).unwrap();
        }
        assert_eq!(m.items(Phonological).count(), expected);
    }
    let mut m = Memory::new();
    let a = m.speak(p(b"a"), 100_000_000, 0, 0).unwrap().id;
    let b = m.speak(p(b"b"), 500_000_000, 0, 0).unwrap().id;
    let c = m.speak(p(b"c"), 600_000_000, 0, 0).unwrap().id;
    let admission = m.speak(p(b"long"), 1_500_000_000, 0, 0).unwrap();
    assert_eq!(admission.evicted, [Some(a), Some(b), Some(c), None]);
    assert_eq!(m.items(Phonological).count(), 1);
}
#[test]
fn independent_modalities_and_safe_episodic_links() {
    let mut m = Memory::new();
    let pl = m.speak(p(b"word"), 500_000_000, 17, 0).unwrap().id;
    let visual = m.observe(p(b"red triangle"), 22, 0).unwrap().id;
    let eb = m.bind(Some(pl), Some(visual), Some(99), 0).unwrap();
    let original_pl = *m.get(Phonological, pl).unwrap();
    m.update(Visual, visual, p(b"blue triangle"), 0).unwrap();
    assert_eq!(m.binding(eb).unwrap().visual(), Some(visual));
    for _ in 0..4 {
        m.observe(p(b"new object"), 1, 0).unwrap();
    }
    assert_eq!(*m.get(Phonological, pl).unwrap(), original_pl);
    assert!(m.get(Visual, visual).is_none());
    assert!(m.binding(eb).is_none());
    assert_eq!(m.stats().invalidations, 1);
    assert!(m.bind(None, Some(visual), None, 0).is_err());
    // EB has its own FIFO capacity, not an unbounded event log.
    let first = m.bind(None, None, Some(1), 0).unwrap();
    for token in 2..=5 {
        m.bind(None, None, Some(token), 0).unwrap();
    }
    assert!(m.binding(first).is_none());
    assert_eq!(m.bindings().count(), 4);
}
#[test]
fn full_architecture_is_twelve_chunks() {
    let mut m = Memory::new();
    for _ in 0..4 {
        m.speak(p(b"p"), 500_000_000, 0, 0).unwrap();
        m.observe(p(b"v"), 0, 0).unwrap();
        m.bind(None, None, Some(1), 0).unwrap();
    }
    assert_eq!(m.len(), 12);
    assert!(std::mem::size_of::<Memory>() < 16_384);
}
#[test]
fn manipulation_is_bounded_and_not_implicit_rehearsal() {
    let atoms = [
        Atom::new(b"a").unwrap(),
        Atom::new(b"b").unwrap(),
        Atom::new(b"c").unwrap(),
        Atom::new(b"d").unwrap(),
    ];
    let mut m = Memory::new();
    let id = m.speak(Payload::new(&atoms).unwrap(), 1, 5, 0).unwrap().id;
    m.manipulate(Phonological, id, Manipulation::Reverse, 1)
        .unwrap();
    m.manipulate(Phonological, id, Manipulation::RotateLeft(usize::MAX), 2)
        .unwrap();
    m.manipulate(Phonological, id, Manipulation::Swap(0, 3), 3)
        .unwrap();
    let i = m.get(Phonological, id).unwrap();
    assert_eq!(
        i.payload()
            .atoms()
            .iter()
            .map(|a| a.bytes())
            .collect::<Vec<_>>(),
        vec![b"b".as_slice(), b"d", b"c", b"a"]
    );
    assert_eq!(i.refreshed_at(), 0);
    assert_eq!(i.source(), 5);
    let before = m.clone();
    assert!(m
        .manipulate(Phonological, id, Manipulation::Swap(0, 4), 4)
        .is_err());
    assert_eq!(before, m);
}
#[test]
fn executive_controls_have_operational_effect() {
    let mut m = Memory::new();
    let pl = Task {
        id: 1,
        modality: Phonological,
    };
    let visual = Task {
        id: 2,
        modality: Visual,
    };
    m.coordinate(pl, visual, 1).unwrap();
    assert_eq!(m.executive().focus(), Some(pl));
    assert_eq!(m.executive().partner(), Some(visual));
    let before = m.clone();
    assert!(matches!(
        m.coordinate(
            pl,
            Task {
                id: 3,
                modality: Phonological
            },
            2
        ),
        Err(Error::Conflict)
    ));
    assert_eq!(m, before);
    m.inhibit(Phonological, true, 2).unwrap();
    assert_eq!(m.executive().focus(), None);
    assert_eq!(m.executive().partner(), None);
    let before = m.clone();
    assert!(matches!(m.speak(p(b"x"), 1, 0, 3), Err(Error::Inhibited)));
    assert!(matches!(m.switch(pl, 3), Err(Error::Inhibited)));
    assert_eq!(before, m);
    let v = m.observe(p(b"v"), 0, 3).unwrap().id;
    m.bind(None, Some(v), None, 3).unwrap();
    m.inhibit_binding(true, 4).unwrap();
    assert!(matches!(
        m.bind(None, None, Some(1), 4),
        Err(Error::Inhibited)
    ));
    m.remove(Visual, v, 4).unwrap(); // safety invalidation overrides EB inhibition
    assert_eq!(m.bindings().count(), 0);
    m.inhibit(Phonological, false, 4).unwrap();
    m.switch(pl, 4).unwrap();
    assert_eq!(m.executive().focus(), Some(pl));
}
#[test]
fn errors_are_atomic_and_clear_never_reuses_ids() {
    let mut m = Memory::new();
    let id = m.observe(p(b"x"), 1, 10).unwrap().id;
    let before = m.clone();
    assert!(m.observe(p(b"x"), 1, 9).is_err());
    assert!(m.speak(p(b"x"), 0, 1, 10).is_err());
    assert!(m.speak(p(b"x"), u64::MAX, 1, 10).is_err());
    assert!(m.rehearse(id, 10).is_err()); // wrong modality
    assert!(m.remove(Visual, ItemId(999), 10).is_err());
    assert!(m.update(Phonological, id, p(b"x"), 10).is_err());
    assert!(m.bind(None, None, None, 10).is_err());
    assert!(m.bind(None, None, Some(0), 10).is_err());
    assert!(m
        .switch(
            Task {
                id: 0,
                modality: Visual
            },
            10
        )
        .is_err());
    assert_eq!(m, before);
    m.clear(10).unwrap();
    let next = m.observe(p(b"y"), 1, 10).unwrap().id;
    assert!(next.0 > id.0);
    assert!(m.get(Visual, id).is_none());
    assert!(Atom::new(&[0; 257]).is_err());
    assert!(Payload::new(&[]).is_err());
    assert!(Payload::new(&[Atom::default(); 5]).is_err());
    assert_eq!(
        Payload::single(&[0; 256]).unwrap().atoms()[0].bytes().len(),
        256
    );
}
#[test]
fn shared_engine_has_no_unbounded_history_or_global_state() {
    let m = std::sync::Arc::new(std::sync::Mutex::new(Memory::new()));
    let handles: Vec<_> = (0..4)
        .map(|thread| {
            let m = m.clone();
            std::thread::spawn(move || {
                for _ in 0..1000 {
                    m.lock().unwrap().observe(p(b"object"), thread, 0).unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let m = m.lock().unwrap();
    assert_eq!(m.len(), 4);
    assert_eq!(m.stats().admissions, 4000);
    assert_eq!(Memory::new().len(), 0);
}
