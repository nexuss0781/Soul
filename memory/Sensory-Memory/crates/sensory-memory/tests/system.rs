//! Behaviour of the public `SensoryMemory` API (in-memory).

use std::sync::Arc;
use std::time::Duration;

use sensory_memory::{
    AttentionRequest, CapacityPolicy, Cue, ManualClock, Modality, ModalityParams, ModalitySet, Priority,
    SensoryError, SensoryMemory, Stimulus, Timestamp, TraceView,
};

const T0: Timestamp = Timestamp::from_nanos(5_000_000_000_000);

fn system() -> (SensoryMemory, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::new(T0));
    (SensoryMemory::builder().clock(clock.clone()).in_memory().unwrap(), clock)
}

#[test]
fn axiom_3_1_modalities_are_independent() {
    let (mem, _) = system();
    for i in 0..50u32 {
        mem.register(Modality::Iconic, &Stimulus::new(&i.to_le_bytes())).unwrap();
    }
    // Flooding iconic memory displaces nothing in the other modalities.
    let e = mem.register(Modality::Echoic, &Stimulus::new(b"tone")).unwrap();
    for i in 0..50u32 {
        mem.register(Modality::Haptic, &Stimulus::new(&i.to_le_bytes())).unwrap();
    }
    assert_eq!(mem.get(Modality::Echoic, 0).unwrap().meta.id, e.id);
    assert_eq!(mem.retrievable_count(Modality::Echoic), 1);
    let s = mem.stats();
    assert_eq!(s.modality(Modality::Echoic).counters.displaced, 0);
    assert_eq!(s.modality(Modality::Iconic).counters.displaced, 38);
}

#[test]
fn ids_are_globally_unique_and_increasing() {
    let (mem, _) = system();
    let mut last = 0;
    for i in 0..30 {
        let m = Modality::ALL[i % 3];
        let id = mem.register(m, &Stimulus::new(b"")).unwrap().id.get();
        assert!(id > last);
        last = id;
    }
    assert_eq!(mem.stats().next_id, 31);
}

#[test]
fn decay_over_wall_time_via_clock() {
    let (mem, clock) = system();
    mem.register(Modality::Iconic, &Stimulus::new(b"flash")).unwrap();
    mem.register(Modality::Echoic, &Stimulus::new(b"beep")).unwrap();
    clock.advance_secs(2.0);
    // Iconic persistence is 1.15 s, echoic 6.9 s.
    assert!(mem.get(Modality::Iconic, 0).is_none());
    let echo = mem.get(Modality::Echoic, 0).unwrap();
    assert!((echo.activation - (-2.0f64 / 1.5).exp()).abs() < 1e-9);
    assert_eq!(echo.age_nanos(), 2_000_000_000);
    clock.advance_secs(5.0);
    assert!(mem.snapshot().is_empty());
}

#[test]
fn zero_copy_access_and_find() {
    let (mem, _) = system();
    let id = mem.register(Modality::Haptic, &Stimulus::new(b"pressure:3").kind(4)).unwrap().id;
    let len = mem.with_trace(Modality::Haptic, 0, |v: &TraceView<'_>| v.payload.len()).unwrap();
    assert_eq!(len, 10);
    assert_eq!(mem.find(Modality::Haptic, id).unwrap().meta.kind, 4);
    assert!(mem.find(Modality::Iconic, id).is_none());
    let mut seen = 0;
    mem.for_each_retrievable(Modality::Haptic, |_| seen += 1);
    assert_eq!(seen, 1);
}

#[test]
fn salience_attention_prefers_strong_fresh_traces() {
    let (mem, clock) = system();
    mem.register(Modality::Iconic, &Stimulus::new(b"dim").intensity(0.2)).unwrap();
    mem.register(Modality::Echoic, &Stimulus::new(b"old-loud")).unwrap();
    clock.advance_secs(1.0);
    let fresh = mem.register(Modality::Haptic, &Stimulus::new(b"touch")).unwrap().id;
    let picked = mem.attend_collect(&AttentionRequest::new().limit(2)).unwrap();
    assert_eq!(picked.len(), 2);
    assert_eq!(picked[0].meta.id, fresh);
    assert_eq!(picked[1].payload, b"old-loud");
    assert!(picked.iter().all(|t| t.meta.attended()));
    // Attended traces are not re-selected by default…
    let again = mem.attend_collect(&AttentionRequest::new()).unwrap();
    assert_eq!(again.len(), 0, "dim iconic trace decayed (0.2 → below ε after 0.75 s)");
    // …but can be on request.
    let all = mem
        .attend_collect(&AttentionRequest::new().include_attended(true).mark_attended(false).limit(10))
        .unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(mem.stats().modality(Modality::Haptic).counters.attended, 1);
}

#[test]
fn recency_attention_and_cues() {
    let (mem, clock) = system();
    for ch in 0..6u32 {
        mem.register(Modality::Iconic, &Stimulus::new(&[ch as u8]).channel(ch % 3).kind((ch % 2) as u16))
            .unwrap();
        clock.advance(Duration::from_millis(10));
    }
    let row1 = mem.partial_report(Modality::Iconic, 1);
    assert_eq!(row1.iter().map(|t| t.payload[0]).collect::<Vec<_>>(), vec![4, 1]);
    let req = AttentionRequest::new()
        .modalities(Modality::Iconic)
        .cue(Cue::any().channels(1..=2).kind(1))
        .priority(Priority::Recency)
        .limit(10)
        .mark_attended(false);
    let got = mem.attend_collect(&req).unwrap();
    assert_eq!(got.iter().map(|t| t.payload[0]).collect::<Vec<_>>(), vec![5, 1]);
    let young = AttentionRequest::new()
        .cue(Cue::any().max_age(Duration::from_millis(25)))
        .limit(10)
        .mark_attended(false);
    assert_eq!(mem.attend_collect(&young).unwrap().len(), 2);
    let strong = AttentionRequest::new()
        .cue(Cue::any().min_activation(0.9))
        .limit(10)
        .mark_attended(false);
    // e^{-t/0.25} ≥ 0.9 ⇔ t ≤ 26 ms
    assert_eq!(mem.attend_collect(&strong).unwrap().len(), 2);
    assert!(mem
        .attend_collect(&req.clone().modalities(ModalitySet::only(Modality::Echoic)))
        .unwrap()
        .is_empty());
}

#[test]
fn sink_can_decline_and_report_counts() {
    let (mem, _) = system();
    for i in 0..5u8 {
        mem.register(Modality::Echoic, &Stimulus::new(&[i])).unwrap();
    }
    let mut taken = Vec::new();
    let mut sink = |v: &TraceView<'_>| {
        if v.payload[0].is_multiple_of(2) {
            taken.push(v.payload[0]);
            true
        } else {
            false
        }
    };
    let rep = mem
        .attend(&AttentionRequest::new().priority(Priority::Recency).limit(2), &mut sink)
        .unwrap();
    assert_eq!(rep.considered, 5);
    assert_eq!(rep.transferred.len(), 2);
    assert_eq!(taken, vec![4, 2]);
}

#[test]
fn forget_and_clear() {
    let (mem, clock) = system();
    let a = mem.register(Modality::Iconic, &Stimulus::new(b"a")).unwrap().id;
    mem.register(Modality::Echoic, &Stimulus::new(b"b")).unwrap();
    assert!(mem.forget(Modality::Iconic, a).unwrap());
    assert!(mem.get(Modality::Iconic, 0).is_none());
    clock.advance_secs(10.0);
    assert_eq!(mem.forget_expired().unwrap(), 1);
    mem.register(Modality::Haptic, &Stimulus::new(b"c")).unwrap();
    mem.clear_all().unwrap();
    assert!(mem.snapshot().is_empty());
}

#[test]
fn configuration_validation() {
    let echo5 = ModalityParams {
        capacity: 64,
        ..ModalityParams::canonical(Modality::Echoic)
    };
    assert!(matches!(
        SensoryMemory::builder().params(Modality::Echoic, echo5).in_memory(),
        Err(SensoryError::InvalidConfig(_))
    ));
    let mem = SensoryMemory::builder()
        .params(Modality::Echoic, echo5)
        .capacity_policy(CapacityPolicy::Extended)
        .max_payload(Modality::Iconic, 8)
        .in_memory()
        .unwrap();
    assert_eq!(mem.params(Modality::Echoic).capacity, 64);
    assert!(matches!(
        mem.register(Modality::Iconic, &Stimulus::new(&[0; 9])),
        Err(SensoryError::PayloadTooLarge { max: 8, .. })
    ));
    let err = mem.register(Modality::Iconic, &Stimulus::new(&[0; 9])).unwrap_err();
    assert_eq!(err.code(), -5);
    assert!(err.to_string().contains("iconic"));
}

#[test]
fn explicit_onsets_must_not_regress() {
    let (mem, _) = system();
    mem.register_at(Modality::Haptic, &Stimulus::new(b""), T0.saturating_add_nanos(10)).unwrap();
    assert!(matches!(
        mem.register_at(Modality::Haptic, &Stimulus::new(b""), T0),
        Err(SensoryError::TimeRegression { .. })
    ));
    // Other modalities have their own timeline (Axiom 3.1).
    mem.register_at(Modality::Echoic, &Stimulus::new(b""), T0).unwrap();
}
