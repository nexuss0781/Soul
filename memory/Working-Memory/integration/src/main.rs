//! Executable substrate handoff: shipped STM → WM → durable EB → host consumer.
use working_memory::{Modality, Payload, Store};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: working-memory-integration NEW.wmem")?;
    let mut stm = short_term_memory::Memory::new(short_term_memory::Config::core());
    stm.enqueue(&[b"move", b"left"], 42, 0)?;
    let mut wm = Store::create(&path)?;
    let binding = wm.transaction(|m| {
        let pl = working_memory_integration::promote(
            m,
            stm.peek().expect("admitted"),
            Modality::Phonological,
            500_000_000,
            0,
        )?
        .id;
        let visual = m.observe(Payload::single(b"target:17;x:2;y:5")?, 99, 0)?.id;
        m.bind(Some(pl), Some(visual), Some(1234), 0)
    })?;
    drop(wm);
    let recovered = Store::open(path)?;
    let episode = recovered
        .memory()
        .binding(binding)
        .ok_or("missing episode")?;
    let instruction = recovered
        .memory()
        .get(
            Modality::Phonological,
            episode.phonological().ok_or("missing PL")?,
        )
        .ok_or("stale PL")?;
    assert_eq!(instruction.payload().atoms()[0].bytes(), b"move");
    println!(
        "recovered binding={} provenance={} host_ltm={:?} generation={}",
        binding.0,
        instruction.source(),
        episode.ltm(),
        recovered.recovery().generation
    );
    Ok(())
}
