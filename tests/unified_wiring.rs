use soul_model::{
    memory::{Actor, JournalEntry, OpMarkerKind},
    unified::{
        PlacementKind, TeacherPlacementRequest, TeacherReliabilityConfig, UnifiedAgent,
        UnifiedConfig,
    },
};

fn placement(kind: PlacementKind, key: &[u8], value: &[u8]) -> TeacherPlacementRequest {
    TeacherPlacementRequest {
        kind,
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

#[test]
fn teacher_signal_does_not_fabricate_c7_reliability_or_attach_to_a_later_step() {
    let mut agent = UnifiedAgent::new().expect("agent");
    let lesson = agent.run_lesson(0, 1, 1).expect("one-step lesson");
    let judged = lesson.steps.first().expect("lesson step").clone();

    let first_delta = agent.signal_teacher(1, &judged).expect("teacher judgement");
    assert_eq!(
        agent.signal_teacher(1, &judged).expect("idempotent retry"),
        first_delta
    );
    assert!(matches!(
        agent.signal_teacher(-1, &judged),
        Err(soul_model::unified::AgentError::TeacherEventConflict { .. })
    ));
    let next_trial = agent.next_trial();
    agent
        .prepare_step(0, next_trial, 0)
        .expect("next active step remains independent");

    assert!(agent.metacognition().last_teacher_record().is_none());
    assert!(!agent.metacognition().handover_latched());
    assert!(agent.handover_readiness().starts_with("collecting:"));
    assert_eq!(
        agent.c7_admission_status(),
        "unavailable: host reliability not configured"
    );
}

fn caller_config(
    error_rate: f64,
    supplies_confidence: bool,
    default_tau_opt_in: bool,
) -> TeacherReliabilityConfig {
    TeacherReliabilityConfig {
        error_rate,
        sample_count: 128,
        provenance: "host-calibration/batch-2026-04".into(),
        supplies_confidence,
        default_tau_opt_in,
    }
}

#[test]
fn configured_host_c7_arrival_is_keyed_exactly_once_without_a_new_c1_step() {
    let mut agent = UnifiedAgent::new().expect("agent");
    agent
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.07, true, false))
        .unwrap();
    let pending = agent
        .prepare_step(0, 0, 0)
        .expect("actual pre-label producer");
    let prediction = agent
        .pending_prediction(&pending.step.episode_key)
        .expect("captured before label")
        .clone();
    assert_eq!(prediction.version, 1);
    let prediction_score_bits = format!("{:016x}", prediction.score.to_bits());
    assert!(agent.journal().entries().iter().any(|entry| matches!(entry,
        JournalEntry::OpMarker { summary, .. } if summary.starts_with("readiness-prediction:v2:") && summary.contains(&prediction_score_bits))));
    assert_eq!(agent.c7_sample_count(), 0);
    let c1_before = agent.metacognition().engine_stepped_count();
    let delta = agent
        .signal_teacher(1, &pending.step)
        .expect("configured C7 label");
    assert_eq!(agent.c7_sample_count(), 1);
    assert_eq!(agent.readiness_sample_count(), 1);
    assert_eq!(agent.metacognition().engine_stepped_count(), c1_before);
    let record = agent
        .metacognition()
        .last_teacher_record()
        .expect("actual C7 arrival");
    assert!(record.z);
    assert_eq!(record.e, 0.07);
    assert_eq!(record.n, 128);
    assert_eq!(agent.last_c7_arrival_epoch(), Some(record.timing.epoch()));
    assert_eq!(agent.signal_teacher(1, &pending.step).unwrap(), delta);
    assert!(matches!(
        agent.signal_teacher(-1, &pending.step),
        Err(soul_model::unified::AgentError::TeacherEventConflict { .. })
    ));
    assert_eq!(agent.c7_sample_count(), 1);
    assert!(agent.journal().entries().iter().any(|entry| matches!(entry,
        JournalEntry::OpMarker { summary, caused_by, .. }
            if summary.starts_with("teacher-c7-arrival:v2:")
                && caused_by.as_deref() == Some(pending.step.episode_key.as_slice()))));
}

#[test]
fn real_unified_step_producer_emits_both_signed_prediction_classes() {
    let mut agent = UnifiedAgent::new().unwrap();
    let mut seen = [false; 2];
    for trial in 0..80_u32 {
        agent
            .recover_action_gate(Actor::Metacognition, "test continuation review")
            .unwrap();
        let pending = match agent.prepare_step(0, trial, 0) {
            Ok(pending) => pending,
            Err(soul_model::unified::AgentError::ActionGated) => {
                agent
                    .recover_action_gate(Actor::Metacognition, "test retry after veto")
                    .unwrap();
                continue;
            }
            Err(error) => panic!("actual producer failed: {error}"),
        };
        let prediction = agent
            .pending_prediction(&pending.step.episode_key)
            .unwrap()
            .clone();
        seen[usize::from(prediction.positive)] = true;
        agent.signal_teacher(1, &pending.step).unwrap();
        if seen == [true, true] {
            break;
        }
    }
    assert_eq!(
        seen,
        [true, true],
        "both signed classes must come from real staged steps and labels"
    );
}

#[test]
fn neutral_and_delayed_out_of_order_labels_keep_their_original_prediction_identity() {
    let mut neutral = UnifiedAgent::new().unwrap();
    neutral
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.1, true, false))
        .unwrap();
    let no_label = neutral.prepare_step(0, 0, 0).unwrap();
    neutral.signal_teacher(0, &no_label.step).unwrap();
    assert_eq!(neutral.c7_sample_count(), 0);
    assert_eq!(neutral.readiness_sample_count(), 0);

    let mut delayed = UnifiedAgent::new().unwrap();
    delayed
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.1, true, false))
        .unwrap();
    let earlier = delayed.prepare_step(0, 0, 0).unwrap();
    let later = delayed.prepare_step(1, 0, 0).unwrap();
    delayed.signal_teacher(-1, &later.step).unwrap();
    let epoch_one = delayed.last_c7_arrival_epoch().unwrap();
    delayed.signal_teacher(1, &earlier.step).unwrap();
    let epoch_two = delayed.last_c7_arrival_epoch().unwrap();
    assert!(epoch_two > epoch_one);
    assert_eq!(delayed.c7_sample_count(), 2);
    let arrivals: Vec<_> = delayed
        .journal()
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            JournalEntry::OpMarker {
                summary, caused_by, ..
            } if summary.starts_with("teacher-c7-arrival:v2:") => {
                Some((summary.clone(), caused_by.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(arrivals.len(), 2);
    assert!(
        arrivals
            .iter()
            .any(|(_, cause)| cause.as_deref() == Some(earlier.step.episode_key.as_slice()))
    );
    assert!(
        arrivals
            .iter()
            .any(|(_, cause)| cause.as_deref() == Some(later.step.episode_key.as_slice()))
    );
}

#[test]
fn configured_c7_flows_through_callback_and_frozen_json_judgement_paths() {
    let mut callback_agent = UnifiedAgent::new().unwrap();
    callback_agent
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.12, false, true))
        .unwrap();
    callback_agent
        .run_lesson_with(0, 1, 1, |_, _, _| Some(-1))
        .unwrap();
    assert_eq!(callback_agent.c7_sample_count(), 1);
    assert!(
        !callback_agent
            .metacognition()
            .last_teacher_record()
            .unwrap()
            .z
    );

    let mut json_agent = UnifiedAgent::new().unwrap();
    json_agent
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.08, true, false))
        .unwrap();
    let result = soul_model::unified::dispatch(
        &mut json_agent,
        Actor::Teacher,
        "run_lesson",
        r#"{"steps":[{"stage":0,"context":7,"observation":1,"world_outcome":1,"teacher_signal":1}]}"#,
    );
    assert!(result.contains("\"episode_keys\":"), "{result}");
    assert!(!result.contains("\"error\":"), "{result}");
    assert_eq!(json_agent.c7_sample_count(), 1);
    assert_eq!(
        soul_model::unified::TOOL_NAMES,
        [
            "perceive_text",
            "observe_passive",
            "run_lesson",
            "signal_teacher",
            "request_probe",
            "recall_context",
            "recall_by_key",
            "memory_health",
            "checkpoint",
            "resume",
            "reinforce",
            "forget",
            "replay",
        ]
    );
    let catalog = soul_model::unified::TOOL_CATALOG;
    assert!(catalog.contains("\"name\": \"signal_teacher\""));
    assert!(catalog.contains("\"name\": \"run_lesson\""));
}

#[test]
fn configured_c7_and_pending_readiness_resume_without_double_admission() {
    let root =
        std::env::temp_dir().join(format!("soul-c7-predictor-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut agent = UnifiedAgent::new().unwrap();
    let mut reliability = caller_config(0.1, true, false);
    reliability.provenance = "host-provenance".repeat(8);
    agent
        .configure_teacher_reliability(Actor::Teacher, reliability)
        .unwrap();
    let pending = agent.prepare_step(0, 0, 0).unwrap();
    assert!(
        agent
            .pending_prediction(&pending.step.episode_key)
            .is_some()
    );
    let applied = agent.signal_teacher(-1, &pending.step).unwrap();
    let c7_epoch_before = agent.last_c7_arrival_epoch();
    let readiness_before = agent.handover_readiness();
    agent.checkpoint(&root, Actor::Metacognition).unwrap();
    drop(agent);
    let mut resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false).unwrap();
    assert_eq!(resumed.c7_sample_count(), 1);
    assert_eq!(resumed.last_c7_arrival_epoch(), c7_epoch_before);
    assert_eq!(
        resumed.c7_admission_status(),
        "configured: caller-supplied reliability"
    );
    assert!(!resumed.handover_latched());
    assert!(resumed.handover_readiness().starts_with("collecting:"));
    assert_eq!(resumed.handover_readiness(), readiness_before);
    assert_eq!(resumed.signal_teacher(-1, &pending.step).unwrap(), applied);
    assert_eq!(resumed.c7_sample_count(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn labels_received_unconfigured_are_not_retroactively_admitted_to_c7() {
    let mut agent = UnifiedAgent::new().unwrap();
    let pending = agent.prepare_step(0, 0, 0).unwrap();
    agent.signal_teacher(1, &pending.step).unwrap();
    assert_eq!(agent.c7_sample_count(), 0);
    agent
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.1, true, false))
        .unwrap();
    assert_eq!(agent.c7_sample_count(), 0);
    assert!(agent.journal().entries().iter().any(|entry| matches!(entry,
        JournalEntry::OpMarker { summary, .. } if summary.contains("host-reliability-unconfigured"))));
}

#[test]
fn c7_registration_rejects_bad_sample_provenance_and_missing_tau_opt_in() {
    let mut agent = UnifiedAgent::new().unwrap();
    assert!(
        agent
            .configure_teacher_reliability(Actor::Baby, caller_config(0.1, true, false))
            .is_err()
    );
    let mut bad = caller_config(0.1, true, false);
    bad.sample_count = 99;
    assert!(
        agent
            .configure_teacher_reliability(Actor::Teacher, bad)
            .is_err()
    );
    let mut bad = caller_config(f64::NAN, true, false);
    assert!(
        agent
            .configure_teacher_reliability(Actor::Teacher, bad.clone())
            .is_err()
    );
    bad = caller_config(0.1, false, false);
    assert!(
        agent
            .configure_teacher_reliability(Actor::Teacher, bad)
            .is_err()
    );
    bad = caller_config(0.1, false, true);
    bad.provenance = "  ".into();
    assert!(
        agent
            .configure_teacher_reliability(Actor::Teacher, bad)
            .is_err()
    );
}

#[test]
fn deterministic_resume_continues_teacher_predictor_gate_probe_and_all_placements() {
    let root =
        std::env::temp_dir().join(format!("soul-unified-continuation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut control = UnifiedAgent::new().unwrap();
    control
        .configure_teacher_reliability(Actor::Teacher, caller_config(0.09, true, false))
        .unwrap();
    let first = control.prepare_step(0, 0, 0).unwrap();
    let delta = control.signal_teacher(1, &first.step).unwrap();
    control.request_probe(0, 2, Actor::Teacher).unwrap();
    for (kind, key, value) in [
        (PlacementKind::Fact, b"fact:k".as_slice(), b"v".as_slice()),
        (PlacementKind::Skill, b"skill:k".as_slice(), b"".as_slice()),
        (PlacementKind::Event, b"event:k".as_slice(), b"v".as_slice()),
        (
            PlacementKind::Temporary,
            b"temp:k".as_slice(),
            b"v".as_slice(),
        ),
        (
            PlacementKind::CurrentTask,
            b"task:k".as_slice(),
            b"v".as_slice(),
        ),
    ] {
        control
            .place_teacher_knowledge(Actor::Teacher, placement(kind, key, value))
            .unwrap();
    }
    let readiness_before = control.handover_readiness();
    control.checkpoint(&root, Actor::Metacognition).unwrap();
    let mut resumed = UnifiedAgent::resume(&root, UnifiedConfig::default(), false).unwrap();
    assert_eq!(resumed.c7_sample_count(), control.c7_sample_count());
    assert_eq!(
        resumed.last_c7_arrival_epoch(),
        control.last_c7_arrival_epoch()
    );
    assert_eq!(resumed.handover_readiness(), readiness_before);
    assert_eq!(resumed.signal_teacher(1, &first.step).unwrap(), delta);
    for (kind, key, expected) in [
        (
            PlacementKind::Fact,
            b"fact:k".as_slice(),
            Some(b"v".to_vec()),
        ),
        (
            PlacementKind::Event,
            b"event:k".as_slice(),
            Some(b"v".to_vec()),
        ),
        (
            PlacementKind::Temporary,
            b"temp:k".as_slice(),
            Some(b"v".to_vec()),
        ),
        (
            PlacementKind::CurrentTask,
            b"task:k".as_slice(),
            Some(b"v".to_vec()),
        ),
    ] {
        assert_eq!(
            resumed.recall_teacher_placement(kind, key).unwrap(),
            expected
        );
    }
    assert_eq!(
        control
            .recall_teacher_placement(PlacementKind::Skill, b"skill:k")
            .unwrap(),
        resumed
            .recall_teacher_placement(PlacementKind::Skill, b"skill:k")
            .unwrap()
    );
    let control_next = control.prepare_step(0, control.next_trial(), 0).unwrap();
    let resumed_next = resumed.prepare_step(0, resumed.next_trial(), 0).unwrap();
    assert_eq!(control_next.step.action, resumed_next.step.action);
    assert_eq!(
        control_next.action_distribution,
        resumed_next.action_distribution
    );
    assert_eq!(control.model_weights(), resumed.model_weights());
    assert_eq!(*control.affect(), *resumed.affect());
    assert_eq!(
        format!("{:?}", control.evidence()),
        format!("{:?}", resumed.evidence())
    );
    assert_eq!(
        control.metacognition().engine_stepped_count(),
        resumed.metacognition().engine_stepped_count()
    );
    assert_eq!(control.c7_sample_count(), resumed.c7_sample_count());
    assert_eq!(
        control.readiness_sample_count(),
        resumed.readiness_sample_count()
    );
    assert_eq!(control.handover_latched(), resumed.handover_latched());
    assert_eq!(control.handover_readiness(), resumed.handover_readiness());
    assert_eq!(control_next.g_values, resumed_next.g_values);
    assert_eq!(
        control_next.step.expected_precision.to_bits(),
        resumed_next.step.expected_precision.to_bits()
    );
    assert_eq!(
        control_next.step.inferred_precision.to_bits(),
        resumed_next.step.inferred_precision.to_bits()
    );
    assert_eq!(
        control_next.step.log_evidence.to_bits(),
        resumed_next.step.log_evidence.to_bits()
    );
    assert_eq!(
        control.pending_prediction(&control_next.step.episode_key),
        resumed.pending_prediction(&resumed_next.step.episode_key)
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn passive_text_resume_keeps_its_own_path_and_symbol_stream() {
    let root =
        std::env::temp_dir().join(format!("soul-passive-continuation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut uninterrupted = UnifiedAgent::passive(8, 0.1).unwrap();
    let mut interrupted = UnifiedAgent::passive(8, 0.1).unwrap();
    uninterrupted
        .observe_passive(b"alpha", Actor::Teacher)
        .unwrap();
    interrupted
        .observe_passive(b"alpha", Actor::Teacher)
        .unwrap();
    let config = *interrupted.config();
    interrupted.checkpoint(&root, Actor::Metacognition).unwrap();
    let mut resumed = UnifiedAgent::resume(&root, config, false).unwrap();
    let expected = uninterrupted
        .observe_passive(b"beta", Actor::Teacher)
        .unwrap();
    let actual = resumed.observe_passive(b"beta", Actor::Teacher).unwrap();
    assert_eq!(actual.symbol, expected.symbol);
    assert_eq!(actual.previous, expected.previous);
    assert_eq!(actual.belief_mode, expected.belief_mode);
    assert_eq!(actual.novel, expected.novel);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn safe_mode_teacher_events_and_probe_restore_after_checkpoint() {
    let root =
        std::env::temp_dir().join(format!("soul-safe-teacher-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let config = UnifiedConfig {
        probe_steps: 1,
        ..UnifiedConfig::default()
    };
    let mut agent = UnifiedAgent::with_config(config).unwrap();
    let lesson = agent.run_lesson(0, 1, 1).unwrap();
    let step = lesson.steps.first().unwrap().clone();
    agent.signal_teacher(1, &step).unwrap();
    agent.request_probe(0, 1, Actor::Teacher).unwrap();
    agent.checkpoint(&root, Actor::Teacher).unwrap();
    drop(agent);
    let resumed = UnifiedAgent::resume(&root, config, false)
        .unwrap_or_else(|error| panic!("safe-mode resume failed: {error:?}"));
    assert_eq!(resumed.c7_sample_count(), 0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn teacher_placement_routes_through_memorylayers_without_tool_schema_changes() {
    let mut agent = UnifiedAgent::new().expect("agent");
    assert!(matches!(
        agent.place_teacher_knowledge(Actor::Baby, placement(PlacementKind::Fact, b"x", b"y")),
        Err(soul_model::unified::AgentError::Permission { .. })
    ));
    assert!(
        agent
            .place_teacher_knowledge(
                Actor::Teacher,
                placement(PlacementKind::Skill, b"skill:invalid", b"procedure")
            )
            .is_err()
    );
    assert!(
        agent
            .place_teacher_knowledge(
                Actor::Teacher,
                placement(
                    PlacementKind::Fact,
                    b"x",
                    &[0; soul_model::unified::MAX_PLACEMENT_FIELD_BYTES + 1],
                ),
            )
            .is_err()
    );
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::Fact, b"fact:sky", b"blue"),
        )
        .expect("semantic placement");
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::Fact, b"fact:sky", b"blue"),
        )
        .expect("repeated identical placement has a distinct transaction id");
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::Skill, b"skill:reach", b""),
        )
        .expect("procedural placement");
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::Event, b"event:bell", b"bell rang"),
        )
        .expect("episodic placement");
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::Temporary, b"item", b"temporary"),
        )
        .expect("short-term placement");
    agent
        .place_teacher_knowledge(
            Actor::Teacher,
            placement(PlacementKind::CurrentTask, b"task", b"sorting"),
        )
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
fn unresolved_teacher_intent_is_rejected_on_checkpoint_resume() {
    let mut agent = UnifiedAgent::new().expect("agent");
    let pending = agent.prepare_step(0, 0, 0).expect("prepared step");
    let mut identity = pending.step.episode_key.clone();
    identity.push(1_u8);
    let event_id = soul_model::memory::fnv1a64(&identity);
    let at_ns = agent.memory_mut().tick();
    agent
        .memory_mut()
        .journal_mut()
        .append(JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor: Actor::Teacher,
            at_ns,
            caused_by: Some(pending.step.episode_key),
            summary: format!("teacher-event:v1:intent:{event_id:016x}:1"),
        })
        .expect("durable event intent");
    agent.memory_mut().commit().expect("commit event intent");

    let root = std::env::temp_dir().join(format!(
        "soul-unresolved-teacher-intent-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    agent
        .checkpoint(&root, Actor::Metacognition)
        .expect("checkpoint interrupted event");
    drop(agent);

    assert!(matches!(
        UnifiedAgent::resume(&root, UnifiedConfig::default(), false),
        Err(soul_model::unified::AgentError::RestoreMismatch { .. })
    ));
    std::fs::remove_dir_all(root).expect("remove temporary checkpoint");
}

#[test]
fn unresolved_placement_intent_is_rejected_on_checkpoint_resume() {
    let mut agent = UnifiedAgent::new().expect("agent");
    let key = b"fact:interrupted";
    let value = b"partially written value";
    let digest = soul_model::memory::fnv1a64(&[key.as_slice(), value.as_slice()].concat());
    let at_ns = agent.memory_mut().tick();
    let transaction_id = soul_model::memory::fnv1a64(format!("{at_ns}:{digest:016x}").as_bytes());
    agent
        .memory_mut()
        .journal_mut()
        .append(JournalEntry::OpMarker {
            kind: OpMarkerKind::Tool,
            actor: Actor::Teacher,
            at_ns,
            caused_by: None,
            summary: format!(
                "placement-intent:v1:{transaction_id:016x}:Fact:key_bytes={}:value_bytes={}:digest={digest:016x}",
                key.len(),
                value.len()
            ),
        })
        .expect("durable placement intent");
    agent
        .memory_mut()
        .commit()
        .expect("commit placement intent");

    let root = std::env::temp_dir().join(format!(
        "soul-unresolved-placement-intent-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    agent
        .checkpoint(&root, Actor::Metacognition)
        .expect("checkpoint interrupted placement");
    drop(agent);

    assert!(matches!(
        UnifiedAgent::resume(&root, UnifiedConfig::default(), false),
        Err(soul_model::unified::AgentError::RestoreMismatch { .. })
    ));
    std::fs::remove_dir_all(root).expect("remove temporary checkpoint");
}

#[test]
fn checkpoint_commit_marker_before_during_after_boundaries_fail_closed_or_non_exact() {
    use soul_model::unified::checkpoint::CHECKPOINT_MANIFEST_FILE;
    for boundary in ["before", "during", "after"] {
        let root =
            std::env::temp_dir().join(format!("soul-marker-{boundary}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut agent = UnifiedAgent::new().unwrap();
        agent.prepare_step(0, 0, 0).unwrap();
        agent.checkpoint(&root, Actor::Metacognition).unwrap();
        drop(agent);
        let marker = root.join(CHECKPOINT_MANIFEST_FILE);
        if boundary == "before" {
            std::fs::remove_file(&marker).unwrap();
        }
        if boundary == "during" {
            std::fs::write(&marker, b"interrupted checkpoint marker").unwrap();
        }
        let result = UnifiedAgent::resume(&root, UnifiedConfig::default(), false);
        if boundary == "after" {
            assert!(result.unwrap().open_report().exact);
        } else if let Ok(resumed) = result {
            assert!(
                !resumed.open_report().exact,
                "{boundary} marker must be non-exact"
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }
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
