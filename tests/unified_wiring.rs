use soul_model::{
    memory::{Actor, JournalEntry, OpMarkerKind},
    unified::UnifiedAgent,
};

#[test]
fn teacher_signal_produces_teacher_record() {
    let mut agent = UnifiedAgent::new().expect("agent");
    let lesson = agent.run_lesson(0, 1, 1).expect("one-step lesson");
    let judged = lesson.steps.first().expect("lesson step").clone();

    agent.signal_teacher(1, &judged).expect("teacher judgement");
    let next_trial = agent.next_trial();
    agent
        .prepare_step(0, next_trial, 0)
        .expect("next active step consumes the teacher record");

    let record = agent
        .metacognition()
        .last_teacher_record()
        .expect("record reached C1-C9");
    assert!(record.z);
    assert_eq!(record.e, 0.0);
    assert_eq!(record.n, 1);
    assert!(!record.supplies_confidence);
}

#[test]
fn interconnect_step_wakes_metacognition() {
    let mut agent = UnifiedAgent::new().expect("agent");
    agent.run_lesson(0, 1, 1).expect("one-step lesson");

    assert!(agent.metacognition().engine_stepped_count() > 0);
    assert!(agent.journal().entries().iter().any(|entry| matches!(
        entry,
        JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor: Actor::Metacognition,
            summary,
            ..
        } if summary.starts_with("C1-C9 epoch=") && summary.contains("alarm_rate=")
    )));
}
