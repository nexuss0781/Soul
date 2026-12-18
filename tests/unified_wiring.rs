use soul_model::{
    memory::{Actor, JournalEntry, OpMarkerKind},
    unified::UnifiedAgent,
};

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
