//! End-to-end integration example: sensors → sensory memory (`.smem`) →
//! attention → a downstream short-term memory.
//!
//! The downstream component here is a minimal stand-in for Vol. II (STM): a
//! bounded FIFO of `C = 7` chunks. Any later AGI component integrates the same
//! way — by implementing [`TransferSink`] and calling [`SensoryMemory::attend`].
//!
//! Run: `cargo run -p sensory-memory --example sensor_to_stm [path.smem]`

use std::collections::VecDeque;
use std::time::Duration;

use sensory_memory::{
    AttentionRequest, Cue, Durability, Modality, Priority, SensoryMemory, Stimulus, TraceId, TraceView, TransferSink,
};

/// One STM chunk: an owned copy of an attended sensory trace.
#[derive(Debug)]
struct Chunk {
    source: TraceId,
    modality: Modality,
    channel: u32,
    salience: f64,
    content: Vec<u8>,
}

/// Minimal Vol. II short-term store: FIFO with capacity 7 (Miller).
struct ShortTermMemory {
    capacity: usize,
    chunks: VecDeque<Chunk>,
}

impl ShortTermMemory {
    fn new() -> Self {
        Self { capacity: 7, chunks: VecDeque::with_capacity(7) }
    }
}

impl TransferSink for ShortTermMemory {
    fn accept(&mut self, t: &TraceView<'_>) -> bool {
        if self.chunks.len() == self.capacity {
            self.chunks.pop_front(); // displacement, O(1)
        }
        self.chunks.push_back(Chunk {
            source: t.meta.id,
            modality: t.meta.modality,
            channel: t.meta.channel,
            salience: t.activation,
            content: t.payload.to_vec(), // copy out: sensory content is about to decay
        });
        true
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("sensor_to_stm-{}.smem", std::process::id())));
    let _ = std::fs::remove_file(&path);

    let mem = SensoryMemory::builder()
        .durability(Durability::Periodic(Duration::from_millis(50)))
        .open(&path)?;
    println!("store {} at {}", mem.store_id().unwrap_or_default(), path.display());

    // Sensors: 20 camera frames (4 cameras), 8 audio frames, 8 touch samples.
    for i in 0u32..20 {
        let frame = format!("camera{}:frame{i:03}", i % 4);
        mem.register(Modality::Iconic, &Stimulus::new(frame.as_bytes()).channel(i % 4).kind(1))?;
    }
    for i in 0u32..8 {
        let loud = if i == 5 { 1.0 } else { 0.4 };
        let pcm = format!("mic0:pcm{i:03}");
        mem.register(Modality::Echoic, &Stimulus::new(pcm.as_bytes()).intensity(loud))?;
        let touch = format!("palm:pressure{i:03}");
        mem.register(Modality::Haptic, &Stimulus::new(touch.as_bytes()).channel(2).intensity(0.7))?;
    }
    for m in Modality::ALL {
        println!(
            "  {m:7} retrievable {} / C={}",
            mem.retrievable_count(m),
            mem.params(m).capacity
        );
    }

    // Attention: the 4 most salient traces across all modalities (Cowan limit).
    let mut stm = ShortTermMemory::new();
    let rep = mem.attend(&AttentionRequest::new().limit(4).priority(Priority::Salience), &mut stm)?;
    println!("attention transferred {} traces", rep.transferred.len());

    // Sperling partial report: a cue selects camera 2's frames only.
    let cue = AttentionRequest::new()
        .modalities(Modality::Iconic)
        .cue(Cue::any().channel(2))
        .limit(3)
        .priority(Priority::Recency);
    mem.attend(&cue, &mut stm)?;

    println!("STM ({} / {} chunks):", stm.chunks.len(), stm.capacity);
    for c in &stm.chunks {
        println!(
            "  {} {:7} ch{} salience={:.3} {:?}",
            c.source,
            c.modality,
            c.channel,
            c.salience,
            String::from_utf8_lossy(&c.content)
        );
    }

    // Persistence: close, reopen, and the (still retrievable) traces are back.
    mem.close()?;
    let mem = SensoryMemory::builder().open(&path)?;
    let rep = mem.recovery_report().expect("persistent store");
    println!("reopened: {} traces recovered, {} corrupt", rep.loaded(), rep.corrupt());
    if let Some(t) = mem.get(Modality::Echoic, 0) {
        println!("  newest echoic: {} {:?} A={:.3}", t.meta.id, String::from_utf8_lossy(&t.payload), t.activation);
    }
    mem.close()?;
    std::fs::remove_file(&path)?;
    Ok(())
}
