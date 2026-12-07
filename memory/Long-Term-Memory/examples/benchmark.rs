//! Non-gating measurements of the real engine, not a surrogate Python model.
use long_term_memory::{Key, Memory, Value};
use std::hint::black_box;
use std::time::Instant;

fn main() -> long_term_memory::Result<()> {
    println!(
        "Memory bytes={} (fixed); explicit key/value bytes={}/{}",
        std::mem::size_of::<Memory>(),
        Key::new(b"x")
            .map(|k| std::mem::size_of_val(&k))
            .unwrap_or(0),
        Value::new(b"")
            .map(|v| std::mem::size_of_val(&v))
            .unwrap_or(0),
    );
    // Store/lookup scaling at three sizes: lookups must stay flat (O(log n)).
    for records in [100usize, 10_000, 100_000] {
        let mut m = Memory::new();
        for i in 0..records {
            let key = Key::new(format!("key-{i:08}").as_bytes())?;
            black_box(m.store_semantic(key, Value::new(b"payload")?, i as u64)?);
        }
        let probe = Key::new(format!("key-{:08}", records / 2).as_bytes())?;
        let start = Instant::now();
        for _ in 0..100_000 {
            black_box(m.retrieve_semantic(black_box(&probe), records as u64)?);
        }
        println!(
            "records={records:>7} resident={} lookups=100000 ns/op={:.1}",
            m.len(),
            start.elapsed().as_nanos() as f64 / 100_000.0
        );
        // Ordered range scan over a bounded window (O(log n) + window).
        let start = Key::new(format!("key-{records:08}").as_bytes()).ok();
        if let Some(s) = start {
            let window = m.semantic_range(Some(s), None, 1000);
            assert!(window.len() <= 1000);
        }
    }
    // One million mixed operations across all five subsystems.
    let mut m = Memory::new();
    let start = Instant::now();
    for i in 0..1_000_000u64 {
        match i % 5 {
            0 => {
                let key = Key::new(format!("e-{}", i).as_bytes())?;
                black_box(m.store_episodic(key, Value::new(b"event")?, i)?);
            }
            1 => {
                let key = Key::new(format!("e-{}", i).as_bytes())?;
                let _ = m.retrieve_episodic(&key, i);
            }
            2 => {
                black_box(m.practice(Key::new(format!("p-{}", i % 4096).as_bytes())?, i)?);
            }
            3 => {
                black_box(m.expose(Key::new(format!("s-{}", i % 4096).as_bytes())?, i)?);
            }
            _ => {
                black_box(m.condition(Key::new(format!("c-{}", i % 4096).as_bytes())?, 1.0, i)?);
            }
        }
    }
    println!(
        "mixed ops=1000000 ns/op={:.1} resident={} stats={:?}",
        start.elapsed().as_nanos() as f64 / 1_000_000.0,
        m.len(),
        m.stats()
    );
    // Durable transaction throughput (fsync-bound by design).
    let path = std::env::temp_dir().join("ltm-benchmark.ltm");
    let _ = std::fs::remove_file(&path);
    let mut store = long_term_memory::Store::create(&path)?;
    let start = Instant::now();
    for i in 0..2_000u64 {
        let key = Key::new(format!("durable-{i:05}").as_bytes())?;
        store.transaction(|c| c.store_semantic(key, Value::new(b"v")?, i))?;
    }
    println!(
        "durable commits=2000 us/commit={:.1} generation={}",
        start.elapsed().as_micros() as f64 / 2_000.0,
        store.recovery().generation
    );
    store.checkpoint()?;
    let size = std::fs::metadata(&path)?.len();
    println!(
        "checkpoint size={size} bytes generation={}",
        store.recovery().generation
    );
    std::fs::remove_file(path).ok();
    Ok(())
}
