use soul_model::{
    memory::{Actor, JournalEntry, OpMarkerKind},
    unified::{PlacementKind, UnifiedAgent, UnifiedConfig},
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
fn teacher_placement_routes_through_memorylayers_without_tool_schema_changes() {
    let mut agent = UnifiedAgent::new().expect("agent");
    agent
        .place_teacher_knowledge(PlacementKind::Fact, b"fact:sky", b"blue")
        .expect("semantic placement");
    agent
        .place_teacher_knowledge(PlacementKind::Skill, b"skill:reach", b"practice")
        .expect("procedural placement");
    agent
        .place_teacher_knowledge(PlacementKind::Event, b"event:bell", b"bell rang")
        .expect("episodic placement");
    agent
        .place_teacher_knowledge(PlacementKind::Temporary, b"item", b"temporary")
        .expect("short-term placement");
    agent
        .place_teacher_knowledge(PlacementKind::CurrentTask, b"task", b"sorting")
        .expect("working-memory placement");

    assert_eq!(
        agent
            .recall_teacher_placement(PlacementKind::Fact, b"fact:sky")
            .expect("semantic recall"),
        Some(b"blue".to_vec())
    );
    assert_eq!(
        agent
            .recall_teacher_placement(PlacementKind::Event, b"event:bell")
            .expect("episodic recall"),
        Some(b"bell rang".to_vec())
    );
    let strength = agent
        .layers()
        .procedure_strength(b"skill:reach")
        .unwrap()
        .expect("procedural strength");
    let recalled_strength = agent
        .recall_teacher_placement(PlacementKind::Skill, b"skill:reach")
        .expect("skill recall")
        .expect("skill strength is recallable");
    assert_eq!(
        f64::from_bits(u64::from_le_bytes(
            recalled_strength.try_into().expect("f64 bytes")
        )),
        strength
    );
    assert_eq!(
        agent
            .recall_teacher_placement(PlacementKind::Temporary, b"item")
            .unwrap(),
        Some(b"temporary".to_vec())
    );
    assert_eq!(
        agent
            .recall_teacher_placement(PlacementKind::CurrentTask, b"task")
            .unwrap(),
        Some(b"sorting".to_vec())
    );

    let root =
        std::env::temp_dir().join(format!("soul-placement-checkpoint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    agent
        .checkpoint(&root, Actor::Teacher)
        .expect("checkpoint layers");
    drop(agent);
    let resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false).expect("resume");
    assert_eq!(
        resumed
            .recall_teacher_placement(PlacementKind::Fact, b"fact:sky")
            .expect("restored fact"),
        Some(b"blue".to_vec())
    );
    assert_eq!(
        resumed
            .recall_teacher_placement(PlacementKind::Event, b"event:bell")
            .expect("restored event"),
        Some(b"bell rang".to_vec())
    );
    assert!(
        resumed
            .layers()
            .procedure_strength(b"skill:reach")
            .unwrap()
            .is_some()
    );
    assert_eq!(
        resumed
            .recall_teacher_placement(PlacementKind::Temporary, b"item")
            .unwrap(),
        Some(b"temporary".to_vec())
    );
    assert_eq!(
        resumed
            .recall_teacher_placement(PlacementKind::CurrentTask, b"task")
            .unwrap(),
        Some(b"sorting".to_vec())
    );
    assert!(
        resumed
            .recall_teacher_placement(PlacementKind::Skill, b"skill:reach")
            .unwrap()
            .is_some()
    );
    let digest = resumed.layers().digest();
    assert!(digest.short_term_chunks > 0);
    assert!(digest.working_items > 0);
    std::fs::remove_dir_all(root).expect("remove temporary checkpoint");
}

#[test]
fn lesson_recall_is_attached_before_the_next_same_context_step() {
    let mut agent = UnifiedAgent::new().expect("agent");
    let lesson = agent.run_lesson(0, 1, 2).expect("two-step lesson");
    let first_key = &lesson.steps[0].episode_key;
    let second = agent
        .memory()
        .recall(&lesson.steps[1].episode_key)
        .expect("second episode lookup")
        .expect("second episode");
    assert_eq!(second.recalled_key, *first_key);
}

#[test]
fn interconnect_step_wakes_metacognition_and_resumes_from_its_journal() {
    let mut agent = UnifiedAgent::new().expect("agent");
    agent.run_lesson(0, 1, 1).expect("one-step lesson");

    let epochs = agent.metacognition().engine_stepped_count();
    assert!(epochs > 0);
    assert!(agent.journal().entries().iter().any(|entry| matches!(
        entry,
        JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor: Actor::Metacognition,
            summary,
            ..
        } if summary.starts_with("C1-C9 epoch=") && summary.contains("alarm_rate=")
    )));
    assert!(agent.journal().entries().iter().any(|entry| matches!(
        entry,
        JournalEntry::OpMarker { summary, .. } if summary.starts_with("c1-input:v1;")
    )));

    let root =
        std::env::temp_dir().join(format!("soul-interconnect-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    agent
        .checkpoint(&root, Actor::Metacognition)
        .expect("checkpoint C1-C9 journal frames");
    drop(agent);

    let mut resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false)
        .expect("replay C1-C9 state from checkpoint journal");
    assert_eq!(resumed.metacognition().engine_stepped_count(), epochs);
    resumed.run_lesson(0, 1, 1).expect("continued lesson");
    assert!(resumed.metacognition().engine_stepped_count() > epochs);
    drop(resumed);
    std::fs::remove_dir_all(root).expect("remove temporary checkpoint");
}
