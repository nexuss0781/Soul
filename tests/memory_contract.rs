//! Acceptance tests for the lesson-memory contract (memory specification §13).
//!
//! Each test is a clause of the contract, exercised through the public API only:
//! the typed episodic record, the three recall paths, power-law retention, one
//! format per store, manifest agreement after reopen, the optional trace store,
//! the memory-on/off ablation, and the learner-evidence round trip.

use soul_model::memory::{
    EvidenceMatrix, LearningEvidence, LessonMemory, MemoryOpenOptions, decode_evidence,
    encode_evidence, read_evidence, write_evidence,
};
use soul_model::{LessonEvent, MODEL_EVIDENCE_FILE, PracticeOptions, SoulCheckpoint, SoulModel};
use std::path::PathBuf;

/// A unique scratch directory per test, removed by the caller.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "soul-memory-contract-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn stored_event(model: &SoulModel, event: &LessonEvent) -> soul_model::memory::Episode {
    let key = event.key.as_ref().expect("memory on writes a key");
    model
        .memory()
        .recall(key)
        .unwrap()
        .expect("episode is stored")
}

// §13.1 — every decision step writes a typed, timestamped episode.
#[test]
fn every_step_writes_a_typed_timestamped_episode() {
    let mut model = SoulModel::new().unwrap();
    let report = model.practice(3, 5).unwrap();
    assert_eq!(report.events.len(), 15);
    assert_eq!(report.memory_episodes, 15);
    let mut previous = 0;
    for (index, event) in report.events.iter().enumerate() {
        let episode = stored_event(&model, event);
        assert_eq!(episode.stage, 0);
        assert_eq!(episode.trial as usize, index / 5);
        assert_eq!(episode.step as usize, index % 5);
        assert_eq!(episode.at_ns, event.at_ns);
        assert!(episode.at_ns > previous, "the lesson clock is monotone");
        previous = episode.at_ns;
        assert_eq!(episode.action as usize, event.action);
        assert_eq!(
            episode.teacher_signal,
            if event.rewarded { 1 } else { -1 },
            "the teacher signal is the explicit -1/0/+1 field"
        );
        assert!(episode.valence.is_finite());
        assert!(episode.expected_precision > 0.0);
        assert!(
            !episode.trace_ids.is_empty(),
            "affect/outcome traces linked"
        );
        assert!(episode.key().len() <= 256);
    }
}

// §13.2 — recall by exact key returns exactly the recorded episode.
#[test]
fn recall_by_exact_key_roundtrips_the_record() {
    let mut model = SoulModel::new().unwrap();
    let report = model.practice(2, 3).unwrap();
    for event in &report.events {
        let key = event.key.as_ref().unwrap();
        let by_key = model.memory().recall(key).unwrap().unwrap();
        assert_eq!(by_key.at_ns, event.at_ns);
        assert_eq!(
            by_key.world_outcome,
            if event.rewarded {
                b"good".to_vec()
            } else {
                b"bad".to_vec()
            }
        );
    }
    assert!(
        model
            .memory()
            .recall(b"stage/00/ctx/none/t/00000000000000000000")
            .unwrap()
            .is_none(),
        "an unknown key is a miss, not an error"
    );
}

// §13.3 — context and recent queries answer the contract's questions.
#[test]
fn context_and_recent_queries_answer_correctly() {
    let mut model = SoulModel::new().unwrap();
    let report = model.practice(4, 3).unwrap();
    let context = b"lesson:L/two-sites";

    let in_context = model.memory().recall_context(0, context, 100).unwrap();
    assert_eq!(
        in_context.len(),
        report.events.len(),
        "one context covers the lesson"
    );
    let keys: Vec<Vec<u8>> = in_context.iter().map(|episode| episode.key()).collect();
    let mut sorted = keys.clone();
    sorted.sort();
    assert_eq!(keys, sorted, "context recall is in key order");

    let newest = model.memory().recall_recent(0, 5).unwrap();
    assert_eq!(newest.len(), 5);
    for pair in newest.windows(2) {
        assert!(
            pair[0].at_ns >= pair[1].at_ns,
            "recent recall is newest first"
        );
    }
    assert_eq!(newest[0].at_ns, report.events.last().unwrap().at_ns);

    let latest = model.memory().recall_latest(0, context).unwrap().unwrap();
    assert_eq!(latest.at_ns, report.events.last().unwrap().at_ns);

    assert!(
        model.memory().recall_recent(7, 5).unwrap().is_empty(),
        "stage-scoped"
    );
    assert!(
        model
            .memory()
            .recall_context(0, b"unseen", 5)
            .unwrap()
            .is_empty()
    );
}

// §13.4 — retention decays with time and strengthening only slows the decay.
#[test]
fn retention_decays_with_time_and_reviews_strengthen_it() {
    let mut model = SoulModel::new().unwrap();
    let report = model.practice(1, 2).unwrap();
    let key = report.events[0].key.clone().unwrap();
    let at_ns = report.events[0].at_ns;

    let now = model.memory().retention(&key).unwrap();
    let one_day = model
        .memory()
        .retention_at(&key, at_ns + 86_400_000_000_000)
        .unwrap();
    let ten_days = model
        .memory()
        .retention_at(&key, at_ns + 10 * 86_400_000_000_000)
        .unwrap();
    assert!(now <= 1.0 && now > 0.0);
    assert!(one_day < now, "retention decays with time");
    assert!(ten_days < one_day, "decay is monotone");

    model.memory_mut().review(&key, at_ns + 1).unwrap();
    let reviewed = model
        .memory()
        .retention_at(&key, at_ns + 10 * 86_400_000_000_000)
        .unwrap();
    assert!(reviewed > ten_days, "a review strengthens the trace");
}

// §13.5 — every required store survives a reopen through its own format, and
// the manifest agrees with the stores after the reopen.
#[test]
fn every_store_reopens_from_its_own_format_and_the_manifest_agrees() {
    let dir = scratch("reopen");
    let mut model = SoulModel::open_with(&dir, MemoryOpenOptions::default()).unwrap();
    let report = model
        .practice_with(3, 4, PracticeOptions::default())
        .unwrap();
    assert!(report.evidence.is_some());
    let evidence = report.evidence.clone().unwrap();
    model.memory_mut().checkpoint().unwrap();
    model.memory_mut().commit().unwrap();
    let expected_keys: Vec<Vec<u8>> = report
        .events
        .iter()
        .map(|event| event.key.clone().unwrap())
        .collect();
    let expected_clock = model.memory().now_ns();
    write_evidence(&dir.join(MODEL_EVIDENCE_FILE), &evidence).unwrap();
    std::fs::write(
        dir.join(soul_model::MODEL_FACTORS_FILE),
        model.model_weights(),
    )
    .unwrap();
    drop(model);

    // Each store has its own magic in its own file.
    let episodes = std::fs::read(dir.join("memory/episodes.lep")).unwrap();
    assert_eq!(&episodes[..4], b"LEP1");
    let manifest = std::fs::read_to_string(dir.join("memory/MANIFEST.json")).unwrap();
    assert!(manifest.contains("\"format\": \"soul-memory-manifest-v1\""));
    let factors = std::fs::read(dir.join(soul_model::MODEL_FACTORS_FILE)).unwrap();
    assert_eq!(&factors[..4], b"AIWM");
    let alpha = std::fs::read(dir.join(MODEL_EVIDENCE_FILE)).unwrap();
    assert_eq!(&alpha[..4], b"ALPH");

    let reopened = SoulModel::open_with(&dir, MemoryOpenOptions::default()).unwrap();
    let stats = reopened.memory_stats();
    assert_eq!(stats.episodes, report.events.len());
    assert_eq!(stats.clock_ns, expected_clock, "the lesson clock resumes");
    for key in &expected_keys {
        assert!(
            reopened.memory().recall(key).unwrap().is_some(),
            "every episode survived"
        );
    }
    reopened.memory().verify_manifest().unwrap();

    let read_back = read_evidence(&dir.join(MODEL_EVIDENCE_FILE))
        .unwrap()
        .unwrap();
    assert_eq!(read_back, evidence, "ALPH1 round trips exactly");
    assert_eq!(read_back.total_mass(), evidence.total_mass());
    let _ = std::fs::remove_dir_all(dir);
}

// §13.6 — the optional `traces.ltr` store is either valid or explicitly absent.
#[test]
fn the_optional_trace_store_is_valid_or_explicitly_absent() {
    // (a) absent: no `traces.ltr` file, and the manifest records it as not present.
    let dir = scratch("traces-off");
    let mut model = SoulModel::open(&dir).unwrap();
    let report = model.practice(2, 3).unwrap();
    model.memory_mut().commit().unwrap();
    assert!(!dir.join("memory/traces.ltr").exists());
    let manifest = std::fs::read_to_string(dir.join("memory/MANIFEST.json")).unwrap();
    assert!(manifest.contains("\"name\": \"traces\""));
    assert!(manifest.contains("\"present\": false"));
    let trace_id = report.events[0].trace_id.unwrap();
    assert!(
        model.memory().trace_payload_any(trace_id).is_none(),
        "no mirror, no payload"
    );
    drop(model);
    let reopened = SoulModel::open(&dir).unwrap();
    assert_eq!(reopened.memory_stats().episodes, report.events.len());
    assert!(reopened.memory().trace_payload_any(trace_id).is_none());
    let _ = std::fs::remove_dir_all(&dir);

    // (b) enabled: valid `LTR1`, resolvable payloads, and retrievable on reopen.
    let dir = scratch("traces-on");
    let mut model =
        SoulModel::open_with(&dir, MemoryOpenOptions::default().with_trace_store()).unwrap();
    let report = model.practice(2, 3).unwrap();
    model.memory_mut().commit().unwrap();
    let traces = std::fs::read(dir.join("memory/traces.ltr")).unwrap();
    assert_eq!(&traces[..4], b"LTR1");
    let last = report.events.last().unwrap();
    let trace_id = last.trace_id.unwrap();
    assert_eq!(
        model.memory().trace_payload_any(trace_id).as_deref(),
        Some(if last.rewarded {
            b"good".as_slice()
        } else {
            b"bad".as_slice()
        }),
        "the payload resolves through the volatile ring"
    );
    drop(model);
    let reopened =
        SoulModel::open_with(&dir, MemoryOpenOptions::default().with_trace_store()).unwrap();
    assert_eq!(
        reopened.memory().trace_payload_any(trace_id).as_deref(),
        Some(if last.rewarded {
            b"good".as_slice()
        } else {
            b"bad".as_slice()
        }),
        "the newest trace is retrievable again after the reopen"
    );
    reopened.memory().verify_manifest().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

// §13.7 — memory on and memory off differ in the report.
#[test]
fn memory_on_and_off_produce_different_reports() {
    let mut with = SoulModel::new().unwrap();
    let on = with
        .practice_with(4, 3, PracticeOptions::default())
        .unwrap();
    let mut without = SoulModel::new().unwrap();
    let off = without
        .practice_with(4, 3, PracticeOptions::memory_off())
        .unwrap();

    assert_eq!(on.events.len(), off.events.len());
    assert!(on.memory_episodes > 0);
    assert_eq!(off.memory_episodes, 0);
    assert!(on.recalled_events() > 0);
    assert_eq!(off.recalled_events(), 0);
    assert!(on.memory_clock_ns > 0);
    assert_eq!(off.memory_clock_ns, 0);
    assert!(on.events.iter().all(|event| event.key.is_some()));
    assert!(off.events.iter().all(|event| event.key.is_none()));
    assert!(
        on.events
            .iter()
            .all(|event| event.recalled_age_ns.is_some() || event.step == 0 || event.episode > 0)
    );
    assert_ne!(on, off);
    // Learning itself still happens with memory off: the ablation is about memory.
    assert!(off.late_reward_rate > 0.5);
}

// §13.8 — a checkpoint restores both model factors and training evidence, and a
// resumed runtime keeps writing into the same episode log.
#[test]
fn checkpoint_restores_factors_evidence_and_memory() {
    let dir = scratch("checkpoint");
    let mut model = SoulModel::open(&dir).unwrap();
    let report = model
        .practice_with(3, 4, PracticeOptions::default())
        .unwrap();
    let evidence = report.evidence.clone().unwrap();
    model.memory_mut().commit().unwrap();
    let checkpoint = SoulCheckpoint {
        factors: model.model_weights(),
        evidence: Some(encode_evidence(&evidence).unwrap()),
        memory_dir: Some(dir.clone()),
        emotion: model.emotion_state().copied(),
    };
    let learned = model.learned_outcomes();
    drop(model);

    let mut resumed = SoulModel::from_soul_checkpoint(&checkpoint).unwrap();
    assert_eq!(
        resumed.learned_outcomes(),
        learned,
        "AIWM restores the factors"
    );
    assert_eq!(
        resumed.memory_stats().episodes,
        report.events.len(),
        "the log resumes"
    );
    let captured = evidence.total_mass();
    let restored_evidence = decode_evidence(&checkpoint.evidence.clone().unwrap()).unwrap();
    assert_eq!(restored_evidence.total_mass(), captured);

    // Training continues in the resumed runtime and the log grows from there.
    let more = resumed.practice(1, 4).unwrap();
    assert_eq!(
        resumed.memory_stats().episodes,
        report.events.len() + more.events.len(),
        "new episodes append to the resumed log"
    );
    resumed.memory().verify_manifest().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

// §13.9 — bounded growth: the per-stage cap keeps the newest episodes only.
#[test]
fn bounded_growth_keeps_the_newest_episodes() {
    let mut model = SoulModel::new().unwrap();
    let report = model
        .practice_with(6, 5, PracticeOptions::default().with_stage_cap(10))
        .unwrap();
    assert!(report.events.len() > 10);
    assert_eq!(model.memory().stage_len(0), 10, "the cap bounds the stage");
    let surviving = model.memory().recall_recent(0, 10).unwrap();
    let newest = report.events.last().unwrap();
    assert_eq!(surviving[0].at_ns, newest.at_ns, "the newest step survives");
    let oldest_key = report.events[0].key.clone().unwrap();
    assert!(
        model.memory().recall(&oldest_key).unwrap().is_none(),
        "the oldest is forgotten"
    );
}

// §13.10 — replay feeds stored episodes back through the learner and reviews them.
#[test]
fn replay_feeds_stored_episodes_back_through_the_learner() {
    let mut model = SoulModel::new().unwrap();
    let report = model
        .practice_with(3, 3, PracticeOptions::default().with_replay(3))
        .unwrap();
    let key = report.events[0].key.clone().unwrap();
    let before = model
        .memory()
        .retention_at(&key, model.memory().now_ns())
        .unwrap();
    let replayed = model.replay(0, 3).unwrap();
    assert!(replayed <= 3);
    let after = model
        .memory()
        .retention_at(&key, model.memory().now_ns())
        .unwrap();
    assert!(after >= before, "replay reviews what it replays");
}

// §13.11 — recall-modulated precision changes what the report records, and the
// semantic/procedural derivations stay consistent with the episodes.
#[test]
fn recall_modulation_and_derived_semantics_are_observable() {
    let mut plain = SoulModel::new().unwrap();
    let baseline = plain
        .practice_with(4, 3, PracticeOptions::default())
        .unwrap();
    assert_eq!(baseline.modulated_events(), 0);

    let mut modulated = SoulModel::new().unwrap();
    let report = modulated
        .practice_with(4, 3, PracticeOptions::default().with_recall_modulation(0.5))
        .unwrap();
    assert!(
        report.modulated_events() > 0,
        "recalled valence modulates precision"
    );

    let mut derived = SoulModel::new().unwrap();
    derived
        .practice_with(6, 4, PracticeOptions::default().with_semantics())
        .unwrap();
    let contingency = derived
        .contingency(0, b"lesson:L/two-sites")
        .unwrap()
        .unwrap();
    assert_eq!(contingency.trials, 24);
    assert!(contingency.p_success > 0.5);
    assert!(derived.semantics().procedural_len() >= 1);
}

// §13.12 — corrupted stores fail closed instead of silently truncating.
#[test]
fn a_corrupt_store_fails_closed() {
    let dir = scratch("corrupt");
    let mut model = SoulModel::open(&dir).unwrap();
    model.practice(2, 2).unwrap();
    model.memory_mut().commit().unwrap();
    drop(model);

    let path = dir.join("memory/episodes.lep");
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    assert!(
        LessonMemory::open_persistent(&dir).is_err(),
        "a bad checksum is an error, not an empty store"
    );

    let evidence_path = dir.join(MODEL_EVIDENCE_FILE);
    let evidence = LearningEvidence {
        learning_rate: 1.0,
        ..LearningEvidence::default()
    };
    write_evidence(&evidence_path, &evidence).unwrap();
    let mut alpha = std::fs::read(&evidence_path).unwrap();
    alpha[10] ^= 0xFF;
    std::fs::write(&evidence_path, &alpha).unwrap();
    assert!(
        read_evidence(&evidence_path).is_err(),
        "ALPH1 rejects corruption"
    );
    let _ = std::fs::remove_dir_all(dir);
}

// §13.13 — the deterministic lesson is reproducible and its evidence is stable.
#[test]
fn the_contract_run_is_deterministic() {
    let mut first = SoulModel::new().unwrap();
    let a = first
        .practice_with(5, 4, PracticeOptions::default())
        .unwrap();
    let mut second = SoulModel::new().unwrap();
    let b = second
        .practice_with(5, 4, PracticeOptions::default())
        .unwrap();
    assert_eq!(a, b, "same seed, same report");
    assert_eq!(
        a.evidence.as_ref().unwrap().total_mass(),
        b.evidence.as_ref().unwrap().total_mass()
    );
    assert_eq!(
        a.evidence.as_ref().unwrap().alpha_a.rows.len(),
        b.evidence.as_ref().unwrap().alpha_a.rows.len()
    );
}

// §13.14 — evidence is comparable across a round trip at row granularity.
#[test]
fn evidence_rows_survive_encoding() {
    let matrix = EvidenceMatrix {
        n_sources: 2,
        n_targets: 2,
        max_degree: 2,
        rows: vec![vec![(0, 1.5), (1, 2.5)], vec![(1, 4.0)]],
    };
    let evidence = LearningEvidence {
        alpha_a: matrix.clone(),
        ..LearningEvidence::default()
    };
    let decoded = decode_evidence(&encode_evidence(&evidence).unwrap()).unwrap();
    assert_eq!(decoded.alpha_a.rows, matrix.rows);
    assert_eq!(decoded.alpha_a.n_sources, 2);
    assert_eq!(decoded.alpha_a.max_degree, 2);
}

// §13.15 — the affect loop is part of the checkpoint, not a fresh prior.
#[test]
fn the_checkpoint_carries_the_affect_loop() {
    let dir = scratch("emotion");
    let mut model = SoulModel::open(&dir).unwrap();
    let report = model
        .practice_with(3, 4, PracticeOptions::default())
        .unwrap();
    let loop_state = *model.emotion_state().expect("training captures the loop");
    let checkpoint = model.snapshot().unwrap();
    assert_eq!(checkpoint.emotion, Some(loop_state));
    let encoded = soul_model::memory::encode_emotion(&loop_state).unwrap();
    assert_eq!(&encoded[..4], b"EMST");
    model.memory_mut().commit().unwrap();
    model.export_knowledge(&report, &dir).unwrap();
    drop(model);

    // The artifact is a real file with the loop's state, and the checkpoint
    // rebuild restores it bit-for-bit.
    let bytes = std::fs::read(dir.join(soul_model::MODEL_EMOTION_FILE)).unwrap();
    let from_disk = soul_model::memory::decode_emotion(&bytes).unwrap();
    assert_eq!(from_disk, loop_state);

    let mut restored = SoulCheckpoint {
        factors: checkpoint.factors.clone(),
        evidence: checkpoint.evidence.clone(),
        memory_dir: Some(dir.clone()),
        emotion: Some(from_disk),
    };
    let mut resumed = SoulModel::from_soul_checkpoint(&restored).unwrap();
    assert_eq!(resumed.emotion_state(), Some(&loop_state));

    // Uninterrupted vs resumed: same decisions, same learned probabilities.
    let mut straight = SoulModel::from_soul_checkpoint(&checkpoint).unwrap();
    let a = straight.practice(1, 4).unwrap();
    let b = resumed.practice(1, 4).unwrap();
    assert_eq!(
        a.events.iter().map(|e| e.action).collect::<Vec<_>>(),
        b.events.iter().map(|e| e.action).collect::<Vec<_>>(),
        "the resumed affect loop takes the same decisions"
    );
    assert_eq!(a.p_reward_rich, b.p_reward_rich);
    restored.emotion = None;
    assert!(restored.memory_dir.is_some());
    let _ = std::fs::remove_dir_all(dir);
}

// §13.16 — a resumed run continues the evidence mass; it does not restart it.
#[test]
fn training_continues_the_evidence_after_a_resume() {
    let dir = scratch("continue");
    let mut model = SoulModel::open(&dir).unwrap();
    let first = model.practice(4, 4).unwrap();
    let mass_after_first = first.evidence.as_ref().unwrap().total_mass();

    let checkpoint = model.snapshot().unwrap();
    drop(model);

    // A resumed model must carry the counts into the next run.
    let mut resumed = SoulModel::from_soul_checkpoint(&checkpoint).unwrap();
    assert_eq!(
        resumed.evidence().map(|e| e.total_mass()),
        Some(mass_after_first),
        "the evidence is restored"
    );
    let second = resumed.practice(2, 4).unwrap();
    let mass_after_second = second.evidence.as_ref().unwrap().total_mass();
    assert!(
        mass_after_second > mass_after_first,
        "mass grows from {mass_after_first} to {mass_after_second}, not restarting"
    );
    assert_eq!(resumed.memory_stats().episodes, 16 + 8, "the log continues");

    // A fresh run with the same 2 trials reaches a *smaller* total mass,
    // because it never saw the first 4 trials.
    let mut fresh = SoulModel::new().unwrap();
    let fresh_report = fresh.practice(2, 4).unwrap();
    let fresh_mass = fresh_report.evidence.as_ref().unwrap().total_mass();
    assert!(
        mass_after_second > fresh_mass + 1.0,
        "resumed mass {mass_after_second} exceeds fresh mass {fresh_mass} by the carried evidence"
    );
    let _ = std::fs::remove_dir_all(dir);
}
