//! Non-gating latency and memory-footprint benchmark for the STM engine.
//!
//! This is a measurement/examples artifact (not a correctness test). It reports
//! constant-time O(1) enqueue/dequeue scaling and the bounded resident footprint
//! directly from the Rust implementation. Run with:
//! `cargo run --release --example benchmark`.
//!
//! Because the queue spine is `[Option<Chunk>; 9]` with no heap allocation for the
//! ring itself, per-op cost is independent of the number of operations performed,
//! and the resident encoded bytes never exceed `Config::payload_bound()`.

use std::time::Instant;

use short_term_memory::{Config, Decay, Memory};

const SEC: u64 = 1_000_000_000;

fn main() {
    println!("Short-Term Memory — latency & footprint benchmark (production engine)");
    println!("-----------------------------------------------------------------------");

    println!("\n[RAM FIFO] enqueue + peek scaling (C=7, 32-byte chunks):");
    for exp in 3..=6u32 {
        let n = 10u64.pow(exp);
        let mut mem = Memory::new(Config::miller());
        let item = [0x42u8; 32];
        let start = Instant::now();
        for step in 0..n {
            mem.enqueue_single(&item, 1, step).unwrap();
            let _ = std::hint::black_box(mem.peek());
        }
        let elapsed = start.elapsed();
        let per_op = elapsed.as_secs_f64() * 1e9 / n as f64;
        println!(
            "  10^{exp} ops ({n:>10}): {:>8.3} ms  ({per_op:>6.1} ns/op, resident={}/7, bytes={})",
            elapsed.as_secs_f64() * 1e3,
            mem.len(),
            mem.encoded_bytes(),
        );
        assert_eq!(mem.len(), 7, "FIFO must stay bounded at capacity");
        assert!(
            mem.encoded_bytes() <= Config::miller().payload_bound(),
            "footprint must stay bounded"
        );
    }

    println!("\n[Bounded footprint] max resident bytes across capacities:");
    for cap in [3usize, 4, 7, 9] {
        let cfg = Config::new(cap, 4096, 16, Decay::peterson()).unwrap();
        let mut mem = Memory::new(cfg);
        // 256-byte chunks fit comfortably under the 4096-byte payload bound.
        let item = [0xABu8; 256];
        for i in 0..(cap as u64 * 4) {
            mem.enqueue_single(&item, i as u128, i * SEC).unwrap();
        }
        println!(
            "  C={cap}: resident {}/{} chunks, {}/{} encoded bytes (bound {})",
            mem.len(),
            cap,
            mem.encoded_bytes(),
            cfg.payload_bound(),
            cfg.payload_bound(),
        );
        assert!(
            mem.encoded_bytes() <= cfg.payload_bound(),
            "encoded bytes must never exceed the configured bound"
        );
    }

    println!("\nBenchmark complete.");
}
