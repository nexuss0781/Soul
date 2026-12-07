//! Thread-safety: many producers and consumers on one shared system.

mod common;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use common::TempDir;
use sensory_memory::{AttentionRequest, Durability, Modality, SensoryMemory, Stimulus};

const PRODUCERS: usize = 6;
const PER_PRODUCER: usize = 5_000;

fn hammer(mem: Arc<SensoryMemory>) -> Vec<(Modality, u64)> {
    let barrier = Arc::new(Barrier::new(PRODUCERS + 2));
    let stop = Arc::new(AtomicBool::new(false));

    // Consumers: readers and attention running concurrently with producers.
    let reader = {
        let (mem, barrier, stop) = (mem.clone(), barrier.clone(), stop.clone());
        thread::spawn(move || {
            barrier.wait();
            let mut reads = 0u64;
            while !stop.load(Ordering::Relaxed) {
                for m in Modality::ALL {
                    if let Some(t) = mem.get(m, 0) {
                        // Payload integrity under concurrency: [producer, seq_lo, seq_hi, tag].
                        assert_eq!(t.payload.len(), 4);
                        assert_eq!(t.payload[3], 0xA5);
                        assert_eq!(t.meta.modality, m);
                    }
                    let _ = mem.snapshot();
                    reads += 1;
                }
            }
            reads
        })
    };
    let attender = {
        let (mem, barrier, stop) = (mem.clone(), barrier.clone(), stop.clone());
        thread::spawn(move || {
            barrier.wait();
            let mut n = 0usize;
            while !stop.load(Ordering::Relaxed) {
                n += mem.attend_collect(&AttentionRequest::new().limit(2)).unwrap().len();
            }
            n
        })
    };

    let producers: Vec<_> = (0..PRODUCERS)
        .map(|p| {
            let (mem, barrier) = (mem.clone(), barrier.clone());
            thread::spawn(move || {
                barrier.wait();
                let mut ids = Vec::with_capacity(PER_PRODUCER);
                for i in 0..PER_PRODUCER {
                    let m = Modality::ALL[(p + i) % 3];
                    let payload = [p as u8, i as u8, (i >> 8) as u8, 0xA5];
                    let r = mem.register(m, &Stimulus::new(&payload).channel(p as u32)).unwrap();
                    ids.push((m, r.id.get()));
                }
                ids
            })
        })
        .collect();

    let mut all = Vec::new();
    for h in producers {
        all.extend(h.join().unwrap());
    }
    stop.store(true, Ordering::Relaxed);
    assert!(reader.join().unwrap() > 0);
    attender.join().unwrap();
    all
}

fn check_ids(all: &[(Modality, u64)]) {
    let unique: HashSet<u64> = all.iter().map(|(_, id)| *id).collect();
    assert_eq!(unique.len(), PRODUCERS * PER_PRODUCER, "duplicate trace ids");
    assert_eq!(*unique.iter().min().unwrap(), 1);
    assert_eq!(*unique.iter().max().unwrap(), (PRODUCERS * PER_PRODUCER) as u64);
}

#[test]
fn concurrent_in_memory() {
    let mem = Arc::new(SensoryMemory::canonical().unwrap());
    let all = hammer(mem.clone());
    check_ids(&all);
    let s = mem.stats();
    assert_eq!(s.total_registered(), (PRODUCERS * PER_PRODUCER) as u64);
    for m in Modality::ALL {
        let st = s.modality(m);
        assert_eq!(st.occupied, m.capacity_bound());
    }
}

#[test]
fn concurrent_persistent_then_recover() {
    let dir = TempDir::new("conc");
    let path = dir.path().join("c.smem");
    let mem = Arc::new(
        SensoryMemory::builder()
            .durability(Durability::Periodic(std::time::Duration::from_millis(5)))
            .open(&path)
            .unwrap(),
    );
    let all = hammer(mem.clone());
    check_ids(&all);
    // Newest id per modality as seen in memory.
    let newest: Vec<u64> = Modality::ALL
        .iter()
        .map(|&m| mem.with_store(m, |s| s.max_seq()))
        .collect();
    for (i, m) in Modality::ALL.iter().enumerate() {
        let expected = all.iter().filter(|(mm, _)| mm == m).map(|(_, id)| *id).max().unwrap();
        assert_eq!(newest[i], expected);
    }
    let file_writes = mem.stats().file.unwrap().writes;
    assert!(file_writes >= (PRODUCERS * PER_PRODUCER) as u64);
    Arc::try_unwrap(mem).unwrap().close().unwrap();

    let mem = SensoryMemory::builder()
        .recovery(sensory_memory::RecoveryPolicy::Resume)
        .open(&path)
        .unwrap();
    let rep = *mem.recovery_report().unwrap();
    assert_eq!(rep.corrupt(), 0);
    assert_eq!(rep.loaded(), 23);
    for (i, m) in Modality::ALL.iter().enumerate() {
        assert_eq!(mem.get(*m, 0).unwrap().meta.id.get(), newest[i]);
    }
    assert_eq!(mem.stats().next_id, (PRODUCERS * PER_PRODUCER) as u64 + 1);
}
