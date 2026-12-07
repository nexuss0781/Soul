//! Durable persistence: round trips, ring continuity, policies, locking.

mod common;

use std::sync::Arc;

use common::TempDir;
use sensory_memory::{
    Durability, ManualClock, Modality, ModalityParams, OpenMode, ParamPolicy, RecoveryPolicy, SensoryError,
    SensoryMemory, Stimulus, Timestamp,
};

const T0: Timestamp = Timestamp::from_nanos(1_700_000_000_000_000_000);

fn clock_at(t: Timestamp) -> Arc<ManualClock> {
    Arc::new(ManualClock::new(t))
}

#[test]
fn roundtrip_preserves_every_trace_and_continues_ids() {
    let dir = TempDir::new("roundtrip");
    let path = dir.path().join("agent.smem");
    let clock = clock_at(T0);
    let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
    assert!(mem.recovery_report().unwrap().created);
    for i in 0..40u32 {
        let m = Modality::ALL[(i % 3) as usize];
        let bytes = i.to_le_bytes();
        let s = Stimulus::new(&bytes).channel(i).kind(7).intensity(0.5 + (i % 5) as f32 * 0.1);
        mem.register(m, &s).unwrap();
        clock.advance_secs(0.001);
    }
    let before = mem.snapshot();
    let next_before = mem.stats().next_id;
    mem.close().unwrap();

    let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
    let rep = *mem.recovery_report().unwrap();
    assert!(!rep.created);
    assert_eq!(rep.loaded(), 23);
    assert_eq!(rep.corrupt(), 0);
    assert_eq!(mem.snapshot(), before);
    assert_eq!(mem.stats().next_id, next_before);
    let r = mem.register(Modality::Echoic, &Stimulus::new(b"after")).unwrap();
    assert_eq!(r.id.get(), next_before);
}

#[test]
fn ring_order_continues_across_reopen() {
    let dir = TempDir::new("ring");
    let path = dir.path().join("ring.smem");
    let clock = clock_at(T0);
    {
        let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
        for i in 0..7u8 {
            mem.register(Modality::Echoic, &Stimulus::new(&[i])).unwrap(); // C = 5
        }
    }
    let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
    let order = |mem: &SensoryMemory| -> Vec<u8> {
        mem.retrievable(Modality::Echoic).iter().map(|t| t.payload[0]).collect()
    };
    assert_eq!(order(&mem), vec![6, 5, 4, 3, 2]);
    let r = mem.register(Modality::Echoic, &Stimulus::new(&[7])).unwrap();
    // The oldest (2) is evicted, exactly as if no restart had happened.
    assert_eq!(r.evicted.unwrap().id.get(), 3);
    assert_eq!(order(&mem), vec![7, 6, 5, 4, 3]);
}

#[test]
fn attended_flags_and_forgetting_are_durable() {
    let dir = TempDir::new("flags");
    let path = dir.path().join("f.smem");
    let clock = clock_at(T0);
    let (a, b);
    {
        let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
        a = mem.register(Modality::Haptic, &Stimulus::new(b"a")).unwrap().id;
        b = mem.register(Modality::Haptic, &Stimulus::new(b"b")).unwrap().id;
        mem.mark_attended(Modality::Haptic, a).unwrap();
        mem.forget(Modality::Haptic, b).unwrap();
    }
    let mem = SensoryMemory::builder().clock(clock).open(&path).unwrap();
    assert!(mem.find(Modality::Haptic, a).unwrap().meta.attended());
    assert!(mem.find(Modality::Haptic, b).is_none());
}

#[test]
fn realtime_recovery_applies_offline_decay() {
    let dir = TempDir::new("realtime");
    let path = dir.path().join("rt.smem");
    {
        let mem = SensoryMemory::builder().clock(clock_at(T0)).open(&path).unwrap();
        mem.register(Modality::Iconic, &Stimulus::new(b"i")).unwrap();
        mem.register(Modality::Echoic, &Stimulus::new(b"e")).unwrap();
    }
    // Two seconds offline: iconic (T = 1.15 s) decayed, echoic (6.9 s) not.
    let later = T0.saturating_add_nanos(2_000_000_000);
    let mem = SensoryMemory::builder().clock(clock_at(later)).open(&path).unwrap();
    let rep = mem.recovery_report().unwrap();
    assert_eq!(rep.loaded(), 2);
    assert_eq!(rep.regions[Modality::Iconic.index()].expired, 1);
    assert_eq!(rep.regions[Modality::Echoic.index()].expired, 0);
    assert!(mem.get(Modality::Iconic, 0).is_none());
    let e = mem.get(Modality::Echoic, 0).unwrap();
    assert!((e.activation - (-2.0f64 / 1.5).exp()).abs() < 1e-9);
}

#[test]
fn resume_recovery_freezes_offline_time_durably() {
    let dir = TempDir::new("resume");
    let path = dir.path().join("rs.smem");
    let clock = clock_at(T0);
    {
        let mem = SensoryMemory::builder().clock(clock.clone()).open(&path).unwrap();
        mem.register(Modality::Iconic, &Stimulus::new(b"old")).unwrap();
        clock.advance_secs(0.25);
        mem.register(Modality::Iconic, &Stimulus::new(b"new")).unwrap();
    }
    let hour_later = T0.saturating_add_nanos(3_600_000_000_000);
    let mem = SensoryMemory::builder()
        .clock(clock_at(hour_later))
        .recovery(RecoveryPolicy::Resume)
        .open(&path)
        .unwrap();
    let rep = *mem.recovery_report().unwrap();
    assert_eq!(rep.rebased_ns, 3_600_000_000_000 - 250_000_000);
    let traces = mem.retrievable(Modality::Iconic);
    assert_eq!(traces.len(), 2);
    assert!((traces[0].activation - 1.0).abs() < 1e-12);
    assert!((traces[1].activation - (-1.0f64).exp()).abs() < 1e-9); // 0.25 s = τ older
    drop(mem);
    // The shift was persisted: a real-time reopen at the same instant agrees.
    let mem = SensoryMemory::builder().clock(clock_at(hour_later)).open(&path).unwrap();
    assert_eq!(mem.retrievable(Modality::Iconic).len(), 2);
}

#[test]
fn parameter_policies() {
    let dir = TempDir::new("params");
    let path = dir.path().join("p.smem");
    SensoryMemory::builder()
        .max_payload(Modality::Iconic, 256)
        .open(&path)
        .unwrap()
        .close()
        .unwrap();
    let err = SensoryMemory::builder().open(&path).unwrap_err();
    match err {
        SensoryError::IncompatibleParameters(msg) => assert!(msg.contains("iconic.max_payload")),
        e => panic!("unexpected {e}"),
    }
    let mem = SensoryMemory::builder()
        .param_policy(ParamPolicy::AdoptStored)
        .open(&path)
        .unwrap();
    assert_eq!(mem.params(Modality::Iconic).max_payload, 256);
    assert_eq!(mem.params(Modality::Echoic), ModalityParams::canonical(Modality::Echoic));
}

#[test]
fn open_modes_and_locking() {
    let dir = TempDir::new("modes");
    let path = dir.path().join("m.smem");
    assert!(matches!(
        SensoryMemory::builder().open_mode(OpenMode::OpenExisting).open(&path),
        Err(SensoryError::NotFound(_))
    ));
    let writer = SensoryMemory::builder().open_mode(OpenMode::CreateNew).open(&path).unwrap();
    assert!(matches!(
        SensoryMemory::builder().open_mode(OpenMode::CreateNew).open(&path),
        Err(SensoryError::AlreadyExists(_))
    ));
    assert!(matches!(SensoryMemory::builder().open(&path), Err(SensoryError::Locked(_))));
    assert!(matches!(
        SensoryMemory::builder().read_only(true).open(&path),
        Err(SensoryError::Locked(_))
    ));
    writer.register(Modality::Echoic, &Stimulus::new(b"x")).unwrap();
    drop(writer);

    let r1 = SensoryMemory::builder().read_only(true).open(&path).unwrap();
    let r2 = SensoryMemory::builder().read_only(true).open(&path).unwrap();
    assert!(r1.is_read_only());
    assert_eq!(r2.retrievable_count(Modality::Echoic), 1);
    assert!(matches!(
        r1.register(Modality::Echoic, &Stimulus::new(b"y")),
        Err(SensoryError::ReadOnly)
    ));
    assert!(matches!(r1.forget_expired(), Err(SensoryError::ReadOnly)));
    assert!(r1.partial_report(Modality::Echoic, 0).len() == 1);
}

#[test]
fn theorem_4_7_on_disk_file_size_is_constant() {
    let dir = TempDir::new("size");
    let path = dir.path().join("s.smem");
    let mem = SensoryMemory::builder().durability(Durability::Buffered).open(&path).unwrap();
    let size0 = std::fs::metadata(&path).unwrap().len();
    let payload = vec![0xAB; 4096];
    for i in 0..20_000usize {
        mem.register(Modality::ALL[i % 3], &Stimulus::new(&payload)).unwrap();
    }
    mem.flush().unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size0);
    // Exactly one positional write per insertion.
    assert_eq!(mem.stats().file.unwrap().writes, 20_000);
}

#[test]
fn durability_policies() {
    let dir = TempDir::new("durability");
    let every = SensoryMemory::builder()
        .durability(Durability::EveryWrite)
        .open(dir.path().join("e.smem"))
        .unwrap();
    for _ in 0..10 {
        every.register(Modality::Haptic, &Stimulus::new(b"t")).unwrap();
    }
    assert_eq!(every.stats().file.unwrap().syncs, 10);

    let buffered = SensoryMemory::builder()
        .durability(Durability::Buffered)
        .open(dir.path().join("b.smem"))
        .unwrap();
    for _ in 0..10 {
        buffered.register(Modality::Haptic, &Stimulus::new(b"t")).unwrap();
    }
    assert_eq!(buffered.stats().file.unwrap().syncs, 0);
    buffered.flush().unwrap();
    assert_eq!(buffered.stats().file.unwrap().syncs, 1);
    buffered.flush().unwrap(); // nothing dirty
    assert_eq!(buffered.stats().file.unwrap().syncs, 1);
}

#[test]
fn store_identity_and_paths() {
    let dir = TempDir::new("identity");
    let path = dir.path().join("id.smem");
    let mem = SensoryMemory::builder().open(&path).unwrap();
    let id = mem.store_id().unwrap();
    assert_eq!(mem.path().unwrap(), path);
    assert!(mem.is_persistent());
    drop(mem);
    assert_eq!(SensoryMemory::builder().open(&path).unwrap().store_id().unwrap(), id);
    assert!(SensoryMemory::canonical().unwrap().store_id().is_none());
}
