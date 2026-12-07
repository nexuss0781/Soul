//! Executable substrate handoff: shipped WM episodic buffer → durable LTM
//! episodic store → recovered and verified on reopen.
use long_term_memory::Store;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: long-term-memory-integration NEW.ltm")?;
    // A working memory holding two modal events (the host would have a live one).
    let mut wm = working_memory::Memory::new();
    wm.speak(
        working_memory::Payload::single(b"move left")?,
        500_000_000,
        42,
        0,
    )?;
    wm.observe(
        working_memory::Payload::single(b"target:17;x:2;y:5")?,
        99,
        0,
    )?;
    // Durable consolidation into LTM.
    let mut store = Store::create(&path)?;
    let written =
        long_term_memory_integration::consolidate_episodic_transaction(&mut store, &wm, 0)?;
    drop(store);
    // Recover and verify the handoff.
    let recovered = Store::open(path)?;
    let memory = recovered.memory();
    if memory.episodic_len() != written {
        return Err("recovered episodic count mismatch".into());
    }
    for source in [42u128, 99] {
        let record = memory
            .episodic_prefix(&source.to_be_bytes(), 1)
            .pop()
            .ok_or("missing consolidated event")?;
        println!(
            "event source={} bytes={} retention_at_1d={:.6}",
            source,
            record.value().bytes().len(),
            memory.retention_episodic(record.key(), long_term_memory::DAY_NS)?
        );
    }
    println!(
        "consolidated={} generation={}",
        written,
        recovered.recovery().generation
    );
    Ok(())
}
