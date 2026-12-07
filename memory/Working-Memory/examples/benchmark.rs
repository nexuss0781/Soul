//! Non-gating measurements of the real engine, not a surrogate Python model.
use std::hint::black_box;
use std::time::Instant;
use working_memory::{Atom, Manipulation, Memory, Modality, Payload};
fn main() -> working_memory::Result<()> {
    let payload = Payload::new(&[
        Atom::new(b"one")?,
        Atom::new(b"two")?,
        Atom::new(b"three")?,
        Atom::new(b"four")?,
    ])?;
    println!(
        "Memory bytes={} (fixed); payload bytes={}",
        std::mem::size_of::<Memory>(),
        std::mem::size_of::<Payload>()
    );
    for history in [100, 10_000, 1_000_000] {
        let mut m = Memory::new();
        for i in 0..history {
            black_box(m.observe(payload, 0, i)?);
        }
        let id = m.items(Modality::Visual).last().expect("nonempty").id();
        let start = Instant::now();
        for _ in 0..100_000 {
            m.manipulate(
                Modality::Visual,
                black_box(id),
                Manipulation::Reverse,
                history,
            )?;
            black_box(&m);
        }
        println!(
            "history={history:>7} resident={} manipulations=100000 ns/op={:.1}",
            m.len(),
            start.elapsed().as_nanos() as f64 / 100_000.0
        );
    }
    let mut m = Memory::new();
    let start = Instant::now();
    for _ in 0..1_000_000 {
        black_box(m.speak(payload, 500_000_000, 0, 0)?);
    }
    println!(
        "PL admissions=1000000 ns/op={:.1} resident={}",
        start.elapsed().as_nanos() as f64 / 1_000_000.0,
        m.len()
    );
    Ok(())
}
