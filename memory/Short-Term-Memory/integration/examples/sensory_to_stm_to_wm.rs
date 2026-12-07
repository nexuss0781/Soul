//! End-to-end cognitive pipeline example:
//! Sensors -> Vol. I Sensory Memory (`.smem`) -> Attentional Chunking ->
//! Vol. II Short-Term Memory (`.stmem`) -> Rehearsal & Crash Recovery ->
//! Downstream Working-Memory / Consolidation Consumer (`DownstreamSink`).
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use sensory_memory::{
    AttentionRequest, Clock, Cue, Durability, ManualClock, Modality, Priority, SensoryMemory,
    Stimulus, Timestamp,
};
use short_term_memory::{ChunkStatus, Config, Decay, DownstreamSink, Store};
use short_term_memory_integration::{SensoryProvenance, SensoryToStm};

const SEC: u64 = 1_000_000_000;

/// Downstream executive / working-memory consumer implementing [`DownstreamSink`].
#[derive(Default)]
struct ExecutiveWorkspace {
    recalled: Vec<(u64, Option<SensoryProvenance>, usize, f64)>,
}

impl DownstreamSink for ExecutiveWorkspace {
    fn accept(&mut self, status: &ChunkStatus<'_>) -> bool {
        let prov = SensoryProvenance::decode(status.chunk.source());
        self.recalled.push((
            status.chunk.id(),
            prov,
            status.chunk.raw_count(),
            status.retention,
        ));
        true
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let smem_path = tmp.join(format!("agi-pipeline-{pid}.smem"));
    let stmem_path = tmp.join(format!("agi-pipeline-{pid}.stmem"));
    let _ = std::fs::remove_file(&smem_path);
    let _ = std::fs::remove_file(&stmem_path);

    let clock = Arc::new(ManualClock::new(Timestamp::from_nanos(1_000 * SEC)));
    let sensory = SensoryMemory::builder()
        .clock(clock.clone())
        .durability(Durability::EveryWrite)
        .open(&smem_path)?;

    // Register multi-modal sensory impressions.
    for i in 0..9u32 {
        let payload = format!("iconic:ch{}:token-{i}", i % 3);
        sensory.register(
            Modality::Iconic,
            &Stimulus::new(payload.as_bytes())
                .channel(i % 3)
                .kind(10)
                .intensity(0.9),
        )?;
    }
    for i in 0..4u32 {
        let pcm = format!("echoic:utterance-{i}");
        sensory.register(
            Modality::Echoic,
            &Stimulus::new(pcm.as_bytes())
                .channel(0)
                .kind(20)
                .intensity(0.85),
        )?;
    }

    // Open persistent Vol. II Short-Term Memory (.stmem) with Cowan core capacity (4 chunks)
    // and Waugh-Norman combined decay + interference.
    let stm_cfg = Config::new(4, 2048, 8, Decay::combined())?;
    let mut stm = Store::create(&stmem_path, stm_cfg)?;

    // 1. Sperling partial report on Iconic channel 1, chunking k=3 traces into 1 STM slot!
    {
        let mut sink = SensoryToStm::new(stm.memory_mut(), clock.now().as_nanos(), 3)?;
        let req = AttentionRequest::new()
            .modalities(Modality::Iconic)
            .cue(Cue::any().channel(1))
            .limit(3)
            .priority(Priority::Recency);
        sensory.attend(&req, &mut sink)?;
        let admissions = sink.finish()?;
        println!(
            "iconic chunked transfer -> {} STM slot(s) holding {} raw items",
            admissions.len(),
            stm.memory().raw_item_count()
        );
    }

    // 2. Echoic salience transfer (k=1 trace per chunk, 2 chunks).
    {
        let mut sink = SensoryToStm::new(stm.memory_mut(), clock.now().as_nanos(), 1)?;
        let req = AttentionRequest::new()
            .modalities(Modality::Echoic)
            .limit(2)
            .priority(Priority::Salience);
        sensory.attend(&req, &mut sink)?;
        sink.finish()?;
    }

    // Advance 12 seconds with 4 distractor events, rehearsing chunk #1 every 3 seconds.
    for _step in 1..=4u64 {
        clock.advance(Duration::from_secs(3));
        let now = clock.now().as_nanos();
        stm.memory_mut().record_distractors(1, now)?;
        stm.memory_mut().rehearse(1, now)?;
    }

    // Durable commit to .stmem, close, and reopen after 2s offline downtime.
    let gen = stm.commit()?;
    drop(stm);
    sensory.close()?;

    clock.advance(Duration::from_secs(2));
    let reopened = Store::open(&stmem_path)?;
    println!(
        "reopened .stmem gen={} bank={} degraded={}",
        gen,
        reopened.active_bank(),
        reopened.recovery().degraded
    );

    let mut wm = ExecutiveWorkspace::default();
    reopened
        .memory()
        .transfer_recall(0.50, 4, clock.now().as_nanos(), &mut wm)?;
    println!(
        "downstream recall (R >= 0.50) accepted {} chunk(s):",
        wm.recalled.len()
    );
    for (id, prov, k, r) in &wm.recalled {
        println!("  chunk #{id}: raw_items={k} R={r:.4} provenance={prov:?}");
    }

    drop(reopened);
    let _ = std::fs::remove_file(&smem_path);
    let _ = std::fs::remove_file(&stmem_path);
    Ok(())
}
