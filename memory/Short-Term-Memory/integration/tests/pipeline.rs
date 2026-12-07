//! End-to-end integration test: Vol. I Sensory Memory -> Vol. II Short-Term Memory -> Downstream.

use std::sync::Arc;
use std::time::Duration;

use sensory_memory::{
    AttentionRequest, Clock, Cue, ManualClock, Modality, Priority, SensoryMemory, Stimulus,
    Timestamp,
};
use short_term_memory::{ChunkStatus, Config, Decay, DownstreamSink, Store};
use short_term_memory_integration::{SensoryProvenance, SensoryToStm};

const SEC: u64 = 1_000_000_000;

#[derive(Default)]
struct Collector {
    accepted: Vec<(u64, usize, f64, Option<SensoryProvenance>)>,
}

impl DownstreamSink for Collector {
    fn accept(&mut self, status: &ChunkStatus<'_>) -> bool {
        self.accepted.push((
            status.chunk.id(),
            status.chunk.raw_count(),
            status.retention,
            SensoryProvenance::decode(status.chunk.source()),
        ));
        true
    }
}

#[test]
fn full_sensory_to_stm_chunking_rehearsal_persistence_and_downstream_recall() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let smem_path = dir.join(format!("int-test-{pid}.smem"));
    let stmem_path = dir.join(format!("int-test-{pid}.stmem"));
    let _ = std::fs::remove_file(&smem_path);
    let _ = std::fs::remove_file(&stmem_path);

    let clock = Arc::new(ManualClock::new(Timestamp::from_nanos(500 * SEC)));
    let sensory = SensoryMemory::builder()
        .clock(clock.clone())
        .open(&smem_path)
        .unwrap();

    for i in 0..6u32 {
        sensory
            .register(
                Modality::Iconic,
                &Stimulus::new(format!("vis-{i}").as_bytes())
                    .channel(2)
                    .kind(7),
            )
            .unwrap();
    }
    for i in 0..3u32 {
        sensory
            .register(
                Modality::Haptic,
                &Stimulus::new(format!("touch-{i}").as_bytes())
                    .channel(5)
                    .kind(9),
            )
            .unwrap();
    }

    let mut stm = Store::create(
        &stmem_path,
        Config::new(4, 1024, 8, Decay::combined()).unwrap(),
    )
    .unwrap();

    // Transfer 6 iconic traces bound in chunks of k=3 -> occupies only 2 STM slots for 6 items!
    {
        let mut bridge = SensoryToStm::new(stm.memory_mut(), clock.now().as_nanos(), 3).unwrap();
        let req = AttentionRequest::new()
            .modalities(Modality::Iconic)
            .cue(Cue::any().channel(2))
            .limit(6)
            .priority(Priority::Recency);
        let rep = sensory.attend(&req, &mut bridge).unwrap();
        assert_eq!(rep.transferred.len(), 6);
        let adms = bridge.finish().unwrap();
        assert_eq!(adms.len(), 2);
    }
    assert_eq!(stm.memory().len(), 2);
    assert_eq!(stm.memory().raw_item_count(), 6);

    // Transfer 2 haptic traces at k=1 -> total 4 STM slots occupied (full Cowan core capacity).
    {
        let mut bridge = SensoryToStm::new(stm.memory_mut(), clock.now().as_nanos(), 1).unwrap();
        let req = AttentionRequest::new()
            .modalities(Modality::Haptic)
            .limit(2)
            .priority(Priority::Recency);
        sensory.attend(&req, &mut bridge).unwrap();
        bridge.finish().unwrap();
    }
    assert!(stm.memory().is_full());
    assert_eq!(stm.memory().raw_item_count(), 8);

    // Advance 15s and add 6 distractors while rehearsing chunk #1 every 3s.
    for _ in 0..5 {
        clock.advance(Duration::from_secs(3));
        let now = clock.now().as_nanos();
        stm.memory_mut().record_distractors(1, now).unwrap();
        stm.memory_mut().rehearse(1, now).unwrap();
    }
    stm.commit().unwrap();
    drop(stm);
    sensory.close().unwrap();

    // Reopen .stmem and gate downstream recall at R >= 0.75: only rehearsed chunk #1 qualifies!
    let reopened = Store::open(&stmem_path).unwrap();
    let mut downstream = Collector::default();
    let ids = reopened
        .memory()
        .transfer_recall(0.75, 4, clock.now().as_nanos(), &mut downstream)
        .unwrap();
    assert_eq!(ids, vec![1]);
    assert_eq!(downstream.accepted.len(), 1);
    let (id, raw_k, ret, prov) = downstream.accepted[0];
    assert_eq!(id, 1);
    assert_eq!(raw_k, 3);
    assert!((ret - 1.0).abs() < 1e-12);
    let prov = prov.expect("valid sensory provenance");
    assert_eq!(prov.modality, Modality::Iconic);
    assert_eq!(prov.channel, 2);
    assert_eq!(prov.kind, 7);

    drop(reopened);
    let _ = std::fs::remove_file(&smem_path);
    let _ = std::fs::remove_file(&stmem_path);
}
