//! Randomized, model-based, and concurrent stress tests for short-term memory.
//!
//! These exercises are non-gating for the correctness claims but validate that the
//! engineered invariants hold under adversarial random workloads and parallelism.
//! They run under `RUSTFLAGS=-D warnings`; the main crate forbids `unsafe_code`,
//! so every driver here is written with safe Rust only.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use short_term_memory::{Config, Decay, Error, Memory, Store};

const SEC: u64 = 1_000_000_000;

/// Deterministic xorshift64* RNG (no external dependencies) for reproducible runs.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
}

/// Reference model of the structural FIFO / stable-ID invariants the engine must keep.
struct FifoModel {
    cap: usize,
    max_items: usize,
    queue: VecDeque<u64>,
    next_id: u64,
    now: u64,
}

impl FifoModel {
    fn new(cap: usize, max_items: usize) -> Self {
        Self {
            cap,
            max_items,
            queue: VecDeque::new(),
            next_id: 1,
            now: 0,
        }
    }
    fn tick(&mut self, rng: &mut Rng) {
        // Clock only advances: no mutation may regress behind the last accepted time.
        self.now += rng.range(0, 5) * SEC + rng.below(1_000_000_000);
    }
    fn enqueue(&mut self) -> (u64, Option<u64>) {
        let evicted = if self.queue.len() == self.cap {
            self.queue.pop_front()
        } else {
            None
        };
        let id = self.next_id;
        self.next_id += 1;
        self.queue.push_back(id);
        (id, evicted)
    }
    fn dequeue(&mut self) -> Option<u64> {
        self.queue.pop_front()
    }
    fn clear(&mut self) {
        self.queue.clear();
    }
}

fn check_invariants(mem: &Memory, m: &FifoModel) {
    assert!(
        mem.len() <= m.cap,
        "len {} exceeds capacity {}",
        mem.len(),
        m.cap
    );
    assert_eq!(mem.len(), m.queue.len(), "len disagrees with model");
    let ids: Vec<u64> = mem.iter().map(|c| c.id()).collect();
    assert_eq!(
        ids,
        m.queue.iter().copied().collect::<Vec<_>>(),
        "FIFO order disagrees with model"
    );
    assert_eq!(mem.next_id(), m.next_id, "next_id disagrees with model");
    assert!(
        mem.encoded_bytes() <= mem.config().payload_bound(),
        "encoded bytes {} exceed bound {}",
        mem.encoded_bytes(),
        mem.config().payload_bound()
    );
    for id in &ids {
        assert!(
            m.queue.contains(id),
            "memory holds id {id} not present in model"
        );
    }
    // Retention is always a deterministic score in [0, 1].
    for st in mem.inspect_all(m.now).unwrap() {
        assert!(
            (0.0..=1.0).contains(&st.retention),
            "retention out of range: {}",
            st.retention
        );
    }
}

/// Drive a single random op against both the engine and the reference model.
fn step(mem: &mut Memory, m: &mut FifoModel, rng: &mut Rng) {
    m.tick(rng);
    match rng.below(5) {
        0 | 1 => {
            // Each enqueued chunk holds up to max_items raw items (config bound).
            let k = 1 + rng.below(m.max_items as u64) as usize;
            let items: Vec<Vec<u8>> = (0..k)
                .map(|_| {
                    let len = rng.below(5) as usize;
                    (0..len).map(|_| rng.below(256) as u8).collect()
                })
                .collect();
            let borrowed: Vec<&[u8]> = items.iter().map(|v| v.as_slice()).collect();
            let adm = mem
                .enqueue(&borrowed, rng.next_u64() as u128, m.now)
                .unwrap();
            let (id, ev) = m.enqueue();
            assert_eq!(adm.id, id, "assigned id mismatch");
            assert_eq!(adm.evicted.map(|c| c.id()), ev, "evicted id mismatch");
        }
        2 => {
            let popped = mem.dequeue(m.now).unwrap();
            let front = m.dequeue();
            assert_eq!(popped.map(|c| c.id()), front, "dequeued id mismatch");
        }
        3 => {
            if !m.queue.is_empty() {
                if rng.below(2) == 0 {
                    let idx = rng.below(m.queue.len() as u64) as usize;
                    let id = m.queue[idx];
                    mem.rehearse(id, m.now).unwrap();
                } else {
                    mem.rehearse_all(m.now).unwrap();
                }
            }
        }
        4 => {
            let n = rng.below(6);
            mem.record_distractors(n, m.now).unwrap();
        }
        _ => unreachable!(),
    }
}

#[test]
fn model_based_randomized_invariants() {
    let mut rng = Rng::new(0x5EED_1234_ABCD);
    for _ in 0..32u64 {
        let cap = 3 + (rng.below(7) as usize); // 3..=9
        let max_items = 1 + (rng.below(8) as usize); // 1..=8
        let cfg = Config::new(cap, 4096, max_items, Decay::peterson()).unwrap();
        let mut mem = Memory::new(cfg);
        let mut model = FifoModel::new(cap, max_items);
        for _ in 0..2000 {
            step(&mut mem, &mut model, &mut rng);
            check_invariants(&mem, &model);
        }
        mem.clear(model.now).unwrap();
        model.clear();
        check_invariants(&mem, &model);
        assert!(mem.is_empty(), "store must be empty after clear");
    }
}

#[test]
fn high_volume_eviction_stress() {
    let mut rng = Rng::new(0xCAFE_BEEF);
    let cfg = Config::new(9, 4096, 16, Decay::peterson()).unwrap();
    let mut mem = Memory::new(cfg);
    let mut model = FifoModel::new(9, 16);
    let n = 50_000u64;
    for i in 0..n {
        model.tick(&mut rng);
        let k = 1 + rng.below(4) as usize;
        let items: Vec<Vec<u8>> = (0..k).map(|_| vec![(i as u8) ^ 0x55]).collect();
        let borrowed: Vec<&[u8]> = items.iter().map(|v| v.as_slice()).collect();
        let adm = mem.enqueue(&borrowed, i as u128, model.now).unwrap();
        let (id, ev) = model.enqueue();
        assert_eq!(adm.id, id);
        assert_eq!(adm.evicted.map(|c| c.id()), ev);
        if i % 997 == 0 {
            check_invariants(&mem, &model);
        }
    }
    check_invariants(&mem, &model);
    assert_eq!(
        mem.len(),
        9,
        "FIFO must stay bounded at capacity under churn"
    );
}

#[test]
fn shared_memory_thread_safety() {
    let mem = Arc::new(Mutex::new(Memory::new(Config::miller())));
    // One shared monotonic clock; every operation must advance it so the engine
    // never sees a ClockRegression across interleaved threads.
    let clock: Arc<std::sync::atomic::AtomicU64> = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut handles = Vec::new();
    for t in 0..8u64 {
        let mem = Arc::clone(&mem);
        let clock = Arc::clone(&clock);
        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0x1000 + t);
            for i in 0..5_000u64 {
                // Allocate the timestamp inside the lock so the clock order matches
                // the mutation order, preventing ClockRegression across threads.
                let mut g = mem.lock().unwrap();
                let now = clock.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let k = 1 + rng.below(3) as usize;
                let items: Vec<Vec<u8>> = (0..k).map(|_| vec![t as u8]).collect();
                let borrowed: Vec<&[u8]> = items.iter().map(|v| v.as_slice()).collect();
                let _ = g.enqueue(&borrowed, ((t << 32) | i) as u128, now).unwrap();
                if i % 50 == 0 {
                    let _ = g.rehearse_all(now).unwrap();
                }
                if i % 500 == 0 {
                    let _ = g.dequeue(now).unwrap();
                }
                assert!(g.len() <= g.config().capacity());
                assert!(g.encoded_bytes() <= g.config().payload_bound());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let g = mem.lock().unwrap();
    assert!(g.len() <= g.config().capacity());
    assert!(g.encoded_bytes() <= g.config().payload_bound());
}

#[test]
fn concurrent_durable_stores() {
    let dir = std::env::temp_dir();
    let mut handles = Vec::new();
    for t in 0..6u64 {
        let dir = dir.clone();
        handles.push(thread::spawn(move || {
            let path = dir.join(format!("stm-conc-{}-{}.stmem", std::process::id(), t));
            let cfg = Config::new(4, 256, 8, Decay::peterson()).unwrap();
            for round in 0..30u64 {
                let _ = std::fs::remove_file(&path);
                let mut store = Store::create(&path, cfg).unwrap();
                for j in 0..5u64 {
                    store
                        .memory_mut()
                        .enqueue_single(
                            &[(t as u8), (j as u8)],
                            ((t << 16) | j) as u128,
                            (round * 10 + j) * SEC,
                        )
                        .unwrap();
                }
                let gen = store.commit().unwrap();
                drop(store);
                // Reopen: durable state and monotonic generation must survive.
                let reopened = Store::open(&path).unwrap();
                assert_eq!(reopened.generation(), gen);
                assert_eq!(
                    reopened.memory().len(),
                    4,
                    "capacity 4 with 5 enqueues -> 1 evicted"
                );
                drop(reopened);
            }
            let _ = std::fs::remove_file(&path);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn exclusive_file_lock_contention() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("stm-lock-{}.stmem", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut holder = Store::create(&path, Config::core()).unwrap();
    holder.memory_mut().enqueue_single(b"held", 1, 1).unwrap();
    holder.commit().unwrap();

    // Holder keeps the exclusive advisory lock alive for the contention window.
    let holder_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(500));
        drop(holder); // release the lock
    });

    // Give the holder time to acquire the lock before contending.
    thread::sleep(Duration::from_millis(50));
    let mut saw_busy = false;
    for _ in 0..300 {
        match Store::open(&path) {
            Err(Error::Busy) => saw_busy = true,
            Err(e) => panic!("unexpected store open error: {e}"),
            Ok(_) => {} // a rare success only after release; harmless
        }
    }
    holder_thread.join().unwrap();
    assert!(
        saw_busy,
        "expected Busy while another handle held the exclusive lock"
    );

    // After release the lock is free again.
    assert!(
        Store::open(&path).is_ok(),
        "store should open after the lock is released"
    );
    let _ = std::fs::remove_file(&path);
}
