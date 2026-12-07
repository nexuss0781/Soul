//! Seeded independent FIFO reference model over one million real admissions.
use std::collections::VecDeque;
use working_memory::{Memory, Modality::*, Payload};

#[test]
fn seeded_mixed_word_model_and_million_operation_bound() {
    let mut m = Memory::new();
    let mut pl = VecDeque::new();
    let mut visual = VecDeque::new();
    let mut random = 17u64;
    for now in 0..1_000_000 {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        let payload = Payload::single(&random.to_le_bytes()).unwrap();
        if random & 4 == 0 {
            let duration = (random % 2_000_000_000) + 1;
            let mut displaced = vec![];
            while pl.len() == 4
                || pl.iter().map(|(_, d, _)| d).sum::<u64>() + duration > 2_000_000_000
            {
                displaced.push(pl.pop_front().unwrap().0);
            }
            let result = m.speak(payload, duration, 0, now).unwrap();
            assert_eq!(
                result.evicted.into_iter().flatten().collect::<Vec<_>>(),
                displaced
            );
            pl.push_back((result.id, duration, payload));
        } else {
            if visual.len() == 4 {
                visual.pop_front();
            }
            let result = m.observe(payload, 0, now).unwrap();
            visual.push_back((result.id, payload));
        }
        if now % 1000 == 0 {
            assert_eq!(
                m.items(Phonological)
                    .map(|i| (i.id(), i.articulation_ns(), *i.payload()))
                    .collect::<Vec<_>>(),
                pl.iter().copied().collect::<Vec<_>>()
            );
            assert_eq!(
                m.items(Visual)
                    .map(|i| (i.id(), *i.payload()))
                    .collect::<Vec<_>>(),
                visual.iter().copied().collect::<Vec<_>>()
            );
        }
        if now % 17 == 0 {
            m.bind(None, None, Some(1), now).unwrap();
        }
        assert!(m.len() <= 12);
    }
    assert_eq!(m.stats().admissions, 1_000_000);
    assert_eq!(m.bindings().count(), 4);
}
