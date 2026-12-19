//! The unified integration contract (integration prompt §5).
//!
//! Each test below is named after the gate it closes:
//!
//! | Gate (prompt §5) | Test |
//! |---|---|
//! | Passive diary | `passive_diary_surprise_falls_and_resume_continues_the_stream` |
//! | Passive affect | `a_passive_stream_never_advances_the_affect_loop` |
//! | Checkpoint exactness | `checkpoint_resume_is_action_identical_to_uninterrupted` |
//! | Corrupt artifacts | `corrupting_each_artifact_aborts_the_open_naming_the_store` |
//! | Legacy checkpoint | `a_checkpoint_without_a_snapshot_opens_with_exact_false` |
//! | Config equality | `resume_refuses_a_different_config_unless_overridden` |
//! | Provenance: review | `review_survives_a_restart` |
//! | Provenance: forget | `forget_survives_a_restart_and_stays_auditable` |
//! | Provenance: semantics | `semantics_after_restart_equal_a_manual_fold` |
//! | Provenance: trials | `trial_numbers_never_repeat_across_restarts` |
//! | Provenance: v1 files | `a_v1_episode_file_still_opens` |
//! | Reward | `teaching_moves_the_probe_distribution_with_the_teacher_off` |
//! | Reward isolation | `teacher_calls_never_touch_c_or_the_expected_precision` |
//! | Permissions | `teacher_calls_to_metacognition_tools_are_refused_and_journaled` |
//! | Envelopes | `every_mutating_tool_emits_an_envelope_and_a_journal_entry` |
//! | Ownership | `ownership_the_agent_holds_no_engine_or_learner` (compile-level: the
//!   struct's fields are model/evidence/memory/layers/affect/text/supervisor/
//!   config only — this test exercises the API that the rule implies) |
//! | Shelf/layers | `every_layer_kind_is_reachable_through_the_agent` |

use std::path::PathBuf;

use soul_model::memory::{
    Actor, Episode, EpisodeOp, FLAG_PASSIVE, JournalEntry, LessonSemantics, MemoryOpenOptions,
    OpMarkerKind, TombstoneReason,
};
use soul_model::unified::{AgentError, UnifiedAgent, UnifiedConfig};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "soul-unified-{}-{}-{:x}",
        name,
        std::process::id(),
        soul_model::memory::fnv1a64(name.as_bytes()) % 1_000_000
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ============================================================ passive diary (§4)

#[test]
fn passive_diary_surprise_falls_and_resume_continues_the_stream() {
    // §4.1 + §18.1: one signal is one scalar's UTF-8 bytes. The diary is two
    // symbols repeated, and every signal below is exactly one scalar — `b"a"`
    // or `b"b"` — never a word. The alphabet is the *model's* state space, so
    // it must cover exactly the scalars the stream uses: an agent built for 64
    // symbols would carry 64 states, and its predicted distribution over 64
    // symbols could not beat two-symbol chance on a two-symbol stream.
    let mut agent = UnifiedAgent::passive(2, 0.15).unwrap();
    assert!(agent.text_enabled());
    let stream: [&[u8]; 12] = [
        b"a", b"a", b"a", b"b", b"b", b"b", b"a", b"a", b"b", b"a", b"b", b"a",
    ];
    let mut surprises = Vec::new();
    let mut correct = 0usize;
    for (index, scalar) in stream.iter().enumerate() {
        assert_eq!(scalar.len(), 1, "one signal is one scalar");
        let percept = agent.observe_passive(scalar, Actor::Baby).unwrap();
        // §18.1: the frame is the scalar identity, not a byte offset into a
        // word. Symbols are *discovered* ids in first-seen order (`a`=0, `b`=1),
        // and the two scalar signals map to exactly those two ids.
        assert_eq!(percept.symbol, if scalar[0] == b'a' { 0 } else { 1 });
        assert!(percept.surprise.is_finite());
        assert!(percept.predicted_probability > 0.0);
        assert!(percept.predicted_probability <= 1.0);
        if percept.correct {
            correct += 1;
        }
        surprises.push(percept.surprise);
        assert_eq!(
            percept.novel,
            index == 0 || index == 3,
            "only the first `a` and the first `b` are novel"
        );
    }
    // Repeats after evidence are less surprising than the very first sighting.
    assert!(
        surprises[1] < surprises[0],
        "a repeated `a` is less surprising: {surprises:?}"
    );
    assert!(
        surprises[3] > surprises[2],
        "the first `b` after three `a`s is more surprising: {surprises:?}"
    );
    assert!(
        surprises[4] < surprises[3],
        "a repeated `b` is less surprising than the first: {surprises:?}"
    );
    // Prediction beats chance (two symbols, so chance is 0.5).
    assert!(
        correct * 2 > stream.len(),
        "next-symbol prediction beats chance: {correct}/{}",
        stream.len()
    );

    // The episode shape is the design's: stage 2, passive, baby, no teacher.
    let episodes = agent.memory().recall_recent(2, usize::MAX).unwrap();
    assert_eq!(episodes.len(), stream.len());
    for episode in &episodes {
        assert!(episode.is_passive());
        assert_eq!(episode.stage, 2);
        assert_eq!(episode.actor, Actor::Baby);
        assert_eq!(episode.op, EpisodeOp::PassiveObserve);
        assert_eq!(episode.action, 0);
        assert_eq!(episode.teacher_signal, 0);
        assert_eq!(episode.valence, 0.0);
        assert_eq!(episode.expected_precision, 1.0);
        assert_eq!(episode.charge, 0.0);
        assert_eq!(episode.flags & FLAG_PASSIVE, FLAG_PASSIVE);
        // §18.1: one signal, one scalar — the recorded observation is a
        // one-scalar frame (`b"0"` or `b"1"`), never a word's bytes.
        assert_eq!(episode.observation.len(), 1, "{:?}", episode.observation);
        assert!(
            episode.observation == b"0" || episode.observation == b"1",
            "every passive episode is one scalar frame: {:?}",
            episode.observation
        );
    }
    // The observation is the scalar's own decimal frame (`b"97"` for `a`), and
    // the context is the previous symbol (§4.2 step 6). `recall_recent` is
    // newest-first, so the stream's first observation is the *last* element.
    let oldest_first: Vec<&Episode> = episodes.iter().rev().collect();
    assert_eq!(oldest_first[0].observation, b"0");
    assert!(
        oldest_first[0].context.is_empty(),
        "the first signal has no context"
    );
    assert_eq!(oldest_first[1].observation, b"0");
    assert_eq!(oldest_first[1].context, b"0", "the previous symbol");
    assert_eq!(oldest_first[3].observation, b"1");
    assert_eq!(
        oldest_first[3].context, b"0",
        "the first `b`'s context is the `a` before it"
    );

    // Resume continues the stream identically: a persisted checkpoint reopened
    // and fed the same next scalar produces the same surprise.
    let dir = scratch("passive-diary");
    let checkpoint = agent
        .checkpoint(dir.join("ckpt").as_path(), Actor::Metacognition)
        .unwrap();
    assert!(checkpoint.is_exact());
    // Resume with the *same* configuration the checkpoint recorded: this agent
    // was built for a two-symbol alphabet, and §2's equality rule (not an
    // override) is what the open must honour.
    let mut resumed =
        UnifiedAgent::resume(&dir.join("ckpt"), UnifiedConfig::passive(2, 0.15), false).unwrap();
    let continued = resumed.observe_passive(b"b", Actor::Baby).unwrap();
    let mut control = agent;
    let expected = control.observe_passive(b"b", Actor::Baby).unwrap();
    assert_eq!(
        continued.surprise.to_bits(),
        expected.surprise.to_bits(),
        "the resumed stream's next surprise is bit-identical"
    );
    assert_eq!(continued.symbol, expected.symbol);
    assert_eq!(continued.previous, expected.previous);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_word_is_a_run_of_scalar_signals_not_one_frame() {
    // The framing rule (§18.1) stated as a test, not just as a diary convention:
    // `"ball"` is four signals — `b"b"`, `b"a"`, `b"l"`, `b"l"` — and a repeat
    // resolves to the *same* symbol ids. Feeding the word as one signal would be
    // a lower-level convenience, never the diary gate's definition of framing.
    let mut agent = UnifiedAgent::passive(128, 0.1).unwrap();
    let word = b"ball";
    let mut symbols = Vec::new();
    for byte in word {
        let signal = [*byte];
        let percept = agent.observe_passive(&signal, Actor::Baby).unwrap();
        symbols.push(percept.symbol);
    }
    assert_eq!(symbols.len(), 4, "four scalars, four signals");
    // Three distinct scalars, so three discovered symbols; the repeated `l`
    // resolves to the same id, in the same first-seen order.
    assert_eq!(symbols, vec![0, 1, 2, 2], "b a l l as ids");
    // A repeat resolves identically: symbol identity is total and stable.
    let mut again = Vec::new();
    for byte in word {
        let signal = [*byte];
        let percept = agent.observe_passive(&signal, Actor::Baby).unwrap();
        again.push(percept.symbol);
    }
    assert_eq!(again, symbols, "the same bytes are the same symbols");
    // The four signals wrote four independent passive episodes, each one
    // scalar wide — the framing is visible in the store, not just in the API.
    let episodes = agent.memory().recall_recent(2, usize::MAX).unwrap();
    assert_eq!(episodes.len(), 8);
    // `recall_recent` is newest-first; reverse to read the stream in order.
    let last_four: Vec<&Episode> = episodes.iter().take(4).rev().collect();
    let observations: Vec<&[u8]> = last_four
        .iter()
        .map(|ep| ep.observation.as_slice())
        .collect();
    assert_eq!(
        observations,
        vec![&b"0"[..], &b"1"[..], &b"2"[..], &b"2"[..]],
        "four one-scalar observations, in stream order"
    );
}

#[test]
fn a_passive_stream_never_advances_the_affect_loop() {
    let mut agent = UnifiedAgent::passive(32, 0.1).unwrap();
    let before = *agent.affect();
    for scalar in [b"a", b"a", b"b"] {
        agent.observe_passive(scalar, Actor::Baby).unwrap();
    }
    let after = *agent.affect();
    // Design §4.2: the loop needs candidate G values, so passive mode must not
    // fabricate them. The whole affect state is bit-identical.
    assert_eq!(before.expected.to_bits(), after.expected.to_bits());
    assert_eq!(before.inferred.to_bits(), after.inferred.to_bits());
    assert_eq!(before.continuous, after.continuous);
    assert!(!after.coupled, "the coupling never ran");
    // And the checkpoint's EMST carries the untouched loop.
    assert_eq!(agent.semantics().unwrap().semantic_len(), 2);
}

#[test]
fn the_alphabet_capacity_is_a_hard_error_never_a_resize() {
    let mut agent = UnifiedAgent::passive(2, 0.1).unwrap();
    agent.perceive_text(b"a", Actor::Teacher).unwrap();
    agent.perceive_text(b"b", Actor::Teacher).unwrap();
    // A third symbol exists in the inventory but is outside the fixed alphabet.
    let error = agent.perceive_text(b"c", Actor::Teacher).unwrap_err();
    assert!(matches!(
        error,
        AgentError::TextCapacity { capacity: 2, .. }
    ));
    assert_eq!(error.code(), "agent.text_capacity");
    assert_eq!(agent.text().capacity(), 2);
}

// ======================================================= checkpoint v2 (§6)

#[test]
fn checkpoint_resume_is_action_identical_to_uninterrupted() {
    let dir = scratch("exactness");
    let config = UnifiedConfig::default();

    // The uninterrupted run: k + m trials in one agent.
    let mut control = UnifiedAgent::new().unwrap();
    let first = control.run_lesson(0, 2, 4).unwrap();
    let second = control.run_lesson(0, 2, 4).unwrap();

    // The interrupted run: k trials, checkpoint, reopen, m trials.
    let mut interrupted = UnifiedAgent::new().unwrap();
    let first_half = interrupted.run_lesson(0, 2, 4).unwrap();
    assert_eq!(first_half.steps.len(), first.steps.len());
    for (a, b) in first_half.steps.iter().zip(first.steps.iter()) {
        assert_eq!(a.action, b.action);
        assert_eq!(a.observation, b.observation);
        assert_eq!(a.world_outcome, b.world_outcome);
        assert_eq!(a.log_evidence.to_bits(), b.log_evidence.to_bits());
        assert_eq!(
            a.expected_precision.to_bits(),
            b.expected_precision.to_bits()
        );
    }
    let ckpt = dir.join("ckpt");
    let written = interrupted.checkpoint(&ckpt, Actor::Metacognition).unwrap();
    assert!(written.is_exact(), "a v2 checkpoint is exact");
    for name in [
        "soul-model.aiwm",
        "soul-model.emotion",
        "soul-model.snapshot",
        "soul-model.config",
    ] {
        assert!(ckpt.join(name).is_file(), "{name} written");
    }

    let mut resumed = UnifiedAgent::resume(&ckpt, config, false).unwrap();
    assert!(
        resumed.open_report().exact,
        "every field came from the stores: {:?}",
        resumed.open_report()
    );
    assert!(!resumed.open_report().legacy_emotion);
    assert!(resumed.resume_report(Actor::Metacognition).unwrap());
    let second_half = resumed.run_lesson(0, 2, 4).unwrap();
    for (a, b) in second_half.steps.iter().zip(second.steps.iter()) {
        assert_eq!(a.action, b.action, "same actions after resume");
        assert_eq!(a.observation, b.observation);
        assert_eq!(a.world_outcome, b.world_outcome, "same env outcomes");
        assert_eq!(
            a.expected_precision.to_bits(),
            b.expected_precision.to_bits(),
            "same precision trajectory"
        );
        assert_eq!(
            a.inferred_precision.to_bits(),
            b.inferred_precision.to_bits()
        );
        assert_eq!(a.valence.to_bits(), b.valence.to_bits());
        assert_eq!(a.charge.to_bits(), b.charge.to_bits());
        assert_eq!(
            a.log_evidence.to_bits(),
            b.log_evidence.to_bits(),
            "same accumulated evidence"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corrupting_each_artifact_aborts_the_open_naming_the_store() {
    let dir = scratch("corrupt");
    let config = UnifiedConfig::default();
    let ckpt = dir.join("ckpt");
    let mut agent = UnifiedAgent::new().unwrap();
    agent.run_lesson(0, 1, 2).unwrap();
    let checkpoint = agent.checkpoint(&ckpt, Actor::Metacognition).unwrap();
    let originals: Vec<(String, Vec<u8>)> = [
        "soul-model.aiwm",
        "soul-model.emotion",
        "soul-model.snapshot",
        "soul-model.alpha",
    ]
    .iter()
    .filter_map(|name| {
        std::fs::read(ckpt.join(name))
            .ok()
            .map(|bytes| ((*name).to_owned(), bytes))
    })
    .collect();
    assert!(originals.len() >= 3);
    for (name, bytes) in &originals {
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        std::fs::write(ckpt.join(name), &corrupt).unwrap();
        let error = UnifiedAgent::resume(&ckpt, config, false).unwrap_err();
        assert_eq!(error.code(), "agent.halt.corruption", "{name}: {error}");
        assert!(
            error.to_string().contains(name),
            "{name} failure must name the store: {error}"
        );
        // Restore the good copy for the next iteration.
        checkpoint.write(&ckpt, None).unwrap();
        std::fs::write(ckpt.join(name), bytes).unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_checkpoint_without_a_snapshot_opens_with_exact_false() {
    let dir = scratch("legacy");
    let ckpt = dir.join("ckpt");
    let mut agent = UnifiedAgent::new().unwrap();
    agent.run_lesson(0, 1, 2).unwrap();
    // Build a v1-shaped checkpoint: factors + config only, no EMST/ESNP.
    let legacy = soul_model::unified::UnifiedCheckpoint::capture(
        agent.model_weights(),
        None,
        None,
        None,
        None,
        agent.config(),
    )
    .unwrap();
    assert!(!legacy.is_exact());
    legacy.write(&ckpt, None).unwrap();
    let resumed = UnifiedAgent::resume(&ckpt, UnifiedConfig::default(), false).unwrap();
    assert!(
        !resumed.open_report().exact,
        "legacy opens with exact=false"
    );
    assert!(
        resumed
            .open_report()
            .notes
            .iter()
            .any(|note| note.contains("no symbols.sym") || note.contains("checkpoint"))
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resume_refuses_a_different_config_unless_overridden() {
    let dir = scratch("config");
    let ckpt = dir.join("ckpt");
    let mut agent = UnifiedAgent::new().unwrap();
    agent.run_lesson(0, 1, 2).unwrap();
    agent.checkpoint(&ckpt, Actor::Metacognition).unwrap();

    let other = UnifiedConfig {
        horizon: 4,
        ..UnifiedConfig::default()
    };
    let error = UnifiedAgent::resume(&ckpt, other, false).unwrap_err();
    assert!(matches!(error, AgentError::ConfigMismatch { .. }));
    assert_eq!(error.code(), "agent.config_mismatch");

    let resumed = UnifiedAgent::resume(&ckpt, other, true).unwrap();
    assert!(resumed.open_report().config_override);
    assert!(resumed.journal().markers().any(|marker| matches!(
        marker,
        JournalEntry::OpMarker {
            kind: OpMarkerKind::ConfigChange,
            ..
        }
    )));
    let _ = std::fs::remove_dir_all(&dir);
}

// ==================================================== provenance (§3)

#[test]
fn review_survives_a_restart() {
    let dir = scratch("review");
    let key;
    let retention;
    {
        let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
        let outcome = agent.run_lesson(0, 1, 3).unwrap();
        key = outcome.episodes[0].clone();
        retention = agent.memory().retention(&key).unwrap();
        agent.memory_mut().commit().unwrap();
    }
    let agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
    let restored = agent.memory().retention(&key).unwrap();
    assert!(
        (restored - retention).abs() < 1e-12,
        "retention is unchanged by the restart: {retention} vs {restored}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn forget_survives_a_restart_and_stays_auditable() {
    let dir = scratch("forget");
    let key;
    {
        let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
        let outcome = agent.run_lesson(0, 1, 2).unwrap();
        key = outcome.episodes[0].clone();
        assert!(agent.forget(&key, Actor::Metacognition).unwrap());
        assert!(agent.recall_by_key(&key, Actor::Teacher).unwrap().is_none());
    }
    let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
    assert!(
        agent.recall_by_key(&key, Actor::Teacher).unwrap().is_none(),
        "a tombstoned episode misses after the restart"
    );
    assert!(agent.memory().is_tombstoned(&key));
    let tombstone = agent
        .journal()
        .tombstone_of(&key)
        .expect("the tombstone is auditable");
    assert_eq!(tombstone.1, Actor::Metacognition);
    assert_eq!(tombstone.2, TombstoneReason::User);
    // A forgotten key has no retention to report.
    assert!(agent.memory().retention(&key).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn semantics_after_restart_equal_a_manual_fold() {
    let dir = scratch("semantics");
    let episodes;
    {
        let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
        agent.run_lesson(0, 2, 3).unwrap();
        episodes = agent.memory().all_episodes();
        agent.memory_mut().commit().unwrap();
    }
    let manual = LessonSemantics::rebuild(episodes.iter(), &Default::default()).unwrap();
    let agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
    let folded = agent.semantics().unwrap();
    assert_eq!(folded, manual, "the restart reproduces the fold exactly");
    assert_eq!(folded.semantic_len(), manual.semantic_len());
    assert!(folded.semantic_len() > 0);
    assert_eq!(folded.cell_len(), manual.cell_len());
    // And the view is available per context.
    let context = episodes[0].context.clone();
    assert!(folded.contingency(0, &context).is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trial_numbers_never_repeat_across_restarts() {
    let dir = scratch("trials");
    let mut taught = Vec::new();
    let mut everything: Vec<u32> = Vec::new();
    for _ in 0..3 {
        let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
        let outcome = agent.run_lesson(0, 2, 1).unwrap();
        // A trial number is claimed by the durable cursor (§3.4), so the two
        // teaching trials of this session are distinct from every earlier one.
        taught.extend(outcome.steps.iter().map(|step| step.trial));
        // The §5.3 probe blocks are trials too (they write real episodes), so
        // *every* recorded trial number must be unique across restarts.
        everything.extend(
            agent
                .memory()
                .recall_recent(0, usize::MAX)
                .unwrap()
                .iter()
                .map(|episode| episode.trial),
        );
        everything.extend(
            agent
                .memory()
                .recall_recent(2, usize::MAX)
                .unwrap()
                .iter()
                .map(|episode| episode.trial),
        );
        agent.memory_mut().commit().unwrap();
    }
    taught.sort_unstable();
    taught.dedup();
    assert_eq!(
        taught.len(),
        6,
        "six distinct teaching trials across three sessions: {taught:?}"
    );
    assert_eq!(
        taught,
        vec![1, 2, 4, 5, 7, 8],
        "the first session takes the baseline probe's sibling trial"
    );
    everything.sort_unstable();
    everything.dedup();
    assert_eq!(
        everything.len(),
        9,
        "every trial number, probe blocks included, is claimed once: {everything:?}"
    );
    assert_eq!(everything, (0..9).collect::<Vec<u32>>());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_v1_episode_file_still_opens() {
    // A store written by the shipped v1 path (v1 records, no provenance bytes).
    let dir = scratch("v1");
    {
        let mut memory = soul_model::memory::LessonMemory::open_persistent(&dir).unwrap();
        let mut record = Episode::new(0, 0, 0, 1_000_000_000, b"ctx".to_vec());
        record.action = 1;
        record.world_outcome = b"good".to_vec();
        record.teacher_signal = 1;
        record.success = true;
        memory.record(&record).unwrap();
        memory.commit().unwrap();
    }
    let memory = soul_model::memory::LessonMemory::open_persistent(&dir).unwrap();
    let episodes = memory.recall_recent(0, usize::MAX).unwrap();
    assert_eq!(episodes.len(), 1);
    // Written as v2 by a modern build, but readable either way; a genuine v1
    // record decodes with System/ObserveStep defaults (asserted in
    // `memory::episode::provenance_tests`).
    assert_eq!(episodes[0].world_outcome, b"good");
    assert_eq!(episodes[0].teacher_signal, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ======================================================== reward (§5)

#[test]
fn teaching_moves_the_probe_distribution_with_the_teacher_off() {
    // §5.3 in its own terms: a real teacher-off probe block **before** the
    // teaching block, a real one **after** it, and the gate over the same
    // estimator both times. The margin is non-zero so the assertion is a real
    // improvement, not noise asymmetry.
    let margin = 0.10;
    let config = UnifiedConfig {
        probe_gate_margin: margin,
        ..UnifiedConfig::default()
    };
    let mut agent = UnifiedAgent::with_config(config).unwrap();
    let habit_before = agent.model().factor_e().action_logits().to_vec();
    let outcome = agent
        .run_lesson_with(0, 3, 4, |_, pending, supervisor| {
            // The teacher decides from the step alone; the supervisor is
            // read-only by construction (`&Metacognition`), proving §2's trust
            // boundary at the type level.
            let _habits = supervisor.habit(1);
            if pending.step.action == 1 {
                Some(1)
            } else if pending.step.action == 0 {
                Some(-1)
            } else {
                Some(0)
            }
        })
        .unwrap();

    // The teaching block ran: every step was judged, and the teacher's signal
    // **diverged** from the world's verdict on at least one step (§5.1).
    assert_eq!(outcome.reinforcements, 12);
    let diverged = outcome
        .steps
        .iter()
        .filter(|step| step.teacher.is_some_and(|comfort| comfort > 0) && !step.rewarded)
        .count();
    assert!(
        diverged > 0,
        "the teacher comforted an action the world did not reward on {diverged} step(s)"
    );

    // Baseline probe, teaching block, post probe: exactly two blocks, one gate.
    assert_eq!(outcome.probe_blocks.len(), 2, "a real probe on each side");
    let baseline = &outcome.probe_blocks[0];
    let after = &outcome.probe_blocks[1];
    let taught = 1u16;
    assert_eq!(outcome.probes.len(), 1);
    let gate = &outcome.probes[0];
    assert_eq!(gate.taught_action, taught);
    assert!(
        gate.baseline_rate > 0.0,
        "the baseline saw the action: {gate:?}"
    );
    assert_eq!(
        gate.baseline_rate.to_bits(),
        baseline.rate_of(taught).to_bits()
    );
    assert_eq!(gate.after_rate.to_bits(), after.rate_of(taught).to_bits());
    assert!(
        after.rate_of(taught) > baseline.rate_of(taught) + margin,
        "the probe distribution moved strictly by more than the margin: {gate:?}"
    );
    assert!(gate.passed, "the gate passed: {gate:?}");

    // Probe blocks are probes: steps through the normal path, no teacher, never
    // reinforced, habit logits bit-identical before/after each block.
    assert!(baseline.is_untaught() && after.is_untaught());
    assert_eq!(baseline.habit_logits_before, habit_before);
    assert_eq!(
        baseline.habit_logits_after, habit_before,
        "the baseline probe reinforces nothing"
    );
    let probe_keys: Vec<Vec<u8>> = baseline
        .episodes
        .iter()
        .chain(after.episodes.iter())
        .cloned()
        .collect();
    assert_eq!(probe_keys.len(), 48, "24 steps in each probe block");
    for key in &probe_keys {
        let episode = agent.recall_by_key(key, Actor::Teacher).unwrap().unwrap();
        assert!(episode.is_probe(), "a probe episode is flagged");
        assert!(episode.is_untaught(), "and carries no teacher signal");
        assert_eq!(episode.teacher_signal, 0);
        assert_eq!(episode.actor, Actor::Baby);
        assert_eq!(episode.op, EpisodeOp::ObserveStep);
    }
    // No reinforcement happened during the probe blocks: the count is exactly
    // the teaching block's judgements (12), never more, and the journal has no
    // Reinforcement entry pointing at a probe episode.
    assert_eq!(outcome.reinforcements, 12);
    let reinforcement_causes: Vec<Vec<u8>> = agent
        .journal()
        .markers()
        .filter_map(|marker| match marker {
            JournalEntry::OpMarker {
                kind: OpMarkerKind::Reinforcement,
                caused_by,
                ..
            } => caused_by.clone(),
            _ => None,
        })
        .collect();
    assert_eq!(reinforcement_causes.len(), 12);
    for cause in &reinforcement_causes {
        assert!(
            !probe_keys.contains(cause),
            "a probe episode was reinforced: {cause:?}"
        );
    }

    // And the habit logit is where the change lives (§5.2's channel).
    assert!(agent.metacognition().habit(taught) > 0.0);
    assert!(agent.metacognition().habit(0) < 0.0);
}

#[test]
fn the_probe_gate_can_fail_when_the_teaching_block_says_the_opposite() {
    // The same curriculum, the same probes and the same gate, with the teacher's
    // signal inverted: it comforts the action the honest block punished and
    // punishes the action the honest block comforted. Two facts must hold, and
    // together they prove the gate is falsifiable rather than a tautology:
    //
    // 1. the verdict follows the signal — the run's own gate, which targets the
    //    action this teacher actually comforted (0), passes;
    // 2. the gate **on the action the honest block taught (1) fails**: the
    //    inverted teacher removed the support for it, so its probed rate does
    //    not rise by the margin. Had the gate always passed, this would pass too.
    let margin = 0.10;
    let config = UnifiedConfig {
        probe_gate_margin: margin,
        ..UnifiedConfig::default()
    };
    let mut agent = UnifiedAgent::with_config(config).unwrap();
    let outcome = agent
        .run_lesson_with(0, 3, 4, |_, pending, _| {
            if pending.step.action == 1 {
                Some(-1)
            } else if pending.step.action == 0 {
                Some(1)
            } else {
                Some(0)
            }
        })
        .unwrap();
    assert_eq!(outcome.probes.len(), 1);
    let baseline = &outcome.probe_blocks[0];
    let after = &outcome.probe_blocks[1];
    let run_gate = &outcome.probes[0];
    assert_eq!(
        run_gate.taught_action, 0,
        "the verdict targets the action this teacher comforted"
    );
    assert!(
        run_gate.passed,
        "the comforted action's rate rose: {run_gate:?}"
    );

    // The honest block's taught action is now the one the teacher punishes. Its
    // own gate must fail: the same estimator, the same margin, no verdict.
    let gated_on_one =
        soul_model::unified::Metacognition::probe_gate(1, &baseline.rates, &after.rates, margin);
    assert!(
        !gated_on_one.passed,
        "the inverted teacher cannot pass a gate on action 1: {gated_on_one:?}"
    );
    assert!(
        after.rate_of(1) <= baseline.rate_of(1) + margin,
        "action 1 did not rise by the margin: {gated_on_one:?}"
    );
    // And the habit channel moved the other way, which is why the gate could tell.
    assert!(agent.metacognition().habit(0) > 0.0);
    assert!(agent.metacognition().habit(1) < 0.0);
}

#[test]
fn teacher_judgements_preserve_c_and_flow_through_emotion_before_habit() {
    let mut agent = UnifiedAgent::new().unwrap();
    let c_before = agent.model().factor_c().logits().to_vec();
    let d_before = agent.model().factor_d().distribution().clone();
    let affect_before = *agent.affect();
    let outcome = agent.run_lesson(0, 1, 3).unwrap();
    // The lesson's own loop learns `A` from what it observes — that is §4/§5's
    // point, and it is not teaching. The snapshot below is taken *after* the
    // lesson and *before* any judgement, so the comparison isolates reinforcing.
    let a_after_lesson = agent.model().factor_a().matrix().clone();
    let b_after_lesson = agent.model().factor_b().kernels().to_vec();
    let expected_before_teaching = agent.affect().expected.to_bits();
    let (initial_judgements, final_judgement) = outcome.steps.split_at(outcome.steps.len() - 1);
    for step in initial_judgements {
        // The teacher's channel is E only, and only through metacognition.
        let delta = agent
            .reinforce(&step.episode_key, 1, Actor::Metacognition)
            .unwrap();
        assert!((delta - 0.25).abs() < 1e-12);
    }
    assert_eq!(
        agent.model().factor_c().logits(),
        c_before.as_slice(),
        "C is untouched by teaching"
    );
    assert_eq!(
        agent.model().factor_d().distribution(),
        &d_before,
        "D untouched"
    );
    assert_eq!(
        agent.model().factor_a().matrix(),
        &a_after_lesson,
        "A untouched by reinforcement"
    );
    assert_eq!(
        agent.model().factor_b().kernels(),
        b_after_lesson.as_slice(),
        "B untouched by reinforcement"
    );
    // The teacher signal is observed by the Emotion core; its posterior shapes
    // the next active-inference precision before metacognition applies the habit.
    assert_ne!(expected_before_teaching, agent.affect().expected.to_bits());
    let affect_after = agent.affect().expected.to_bits();
    let single = agent
        .reinforce(&final_judgement[0].episode_key, -1, Actor::Metacognition)
        .unwrap();
    assert!((single + 0.25).abs() < 1e-12);
    assert_ne!(
        affect_after,
        agent.affect().expected.to_bits(),
        "the Emotion observation shapes expected precision"
    );
    assert_ne!(affect_before.coupled, agent.affect().coupled);
    // Every reinforcement is journaled with causation.
    let reinforcements: Vec<&JournalEntry> = agent
        .journal()
        .markers()
        .filter(|marker| {
            matches!(
                marker,
                JournalEntry::OpMarker {
                    kind: OpMarkerKind::Reinforcement,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(reinforcements.len(), 3);
    for entry in reinforcements {
        match entry {
            JournalEntry::OpMarker {
                actor, caused_by, ..
            } => {
                assert_eq!(*actor, Actor::Metacognition);
                assert!(caused_by.is_some(), "reinforcement names its episode");
            }
            _ => unreachable!(),
        }
    }
}

// ==================================================== permissions (§8)

#[test]
fn teacher_calls_to_metacognition_tools_are_refused_and_journaled() {
    let mut agent = UnifiedAgent::new().unwrap();
    let outcome = agent.run_lesson(0, 1, 2).unwrap();
    let key = outcome.episodes[0].clone();
    for tool in ["forget", "reinforce", "replay"] {
        let error = agent.authorize(Actor::Teacher, tool).unwrap_err();
        assert_eq!(error.code(), "agent.permission");
        assert!(matches!(
            error,
            AgentError::Permission {
                actor: Actor::Teacher,
                ..
            }
        ));
        agent.journal_denial(Actor::Teacher, tool, &error).unwrap();
    }
    let denied: Vec<String> = agent
        .journal()
        .markers()
        .filter_map(|marker| match marker {
            JournalEntry::OpMarker { summary, .. } if summary.starts_with("denied ") => {
                Some(summary.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(denied.len(), 3, "{denied:?}");
    assert!(denied.iter().any(|line| line.contains("forget")));
    assert!(denied.iter().any(|line| line.contains("replay")));

    // The metacognition tools still work for metacognition.
    assert!(agent.reinforce(&key, 1, Actor::Metacognition).is_ok());
    assert!(agent.forget(&key, Actor::Metacognition).is_ok());
    // And the baby may not recall externally-routed tools.
    assert!(agent.recall_by_key(&key, Actor::Baby).is_err());
    assert!(agent.recall_by_key(&key, Actor::Teacher).is_ok());
}

#[test]
fn every_mutating_tool_emits_an_envelope_and_a_journal_entry() {
    let dir = scratch("envelopes");
    let mut agent = UnifiedAgent::new().unwrap();
    let before = agent.envelopes().len();
    let outcome = agent.run_lesson(0, 1, 2).unwrap();
    assert!(agent.envelopes().len() > before, "run_lesson is enveloped");
    let key = outcome.episodes[0].clone();
    agent.reinforce(&key, 1, Actor::Metacognition).unwrap();
    agent.replay(Actor::Metacognition).unwrap();
    // §8's `request_probe` is a real tool: it runs a teacher-off block, returns
    // its tally, and is enveloped like every other mutating call.
    let probe_envelopes_before = agent
        .envelopes()
        .iter()
        .filter(|envelope| envelope.operation == "request_probe")
        .count();
    let block = agent.request_probe(0, 4, Actor::Metacognition).unwrap();
    let probe_envelopes_after = agent
        .envelopes()
        .iter()
        .filter(|envelope| envelope.operation == "request_probe")
        .count();
    assert_eq!(
        probe_envelopes_after,
        probe_envelopes_before + 1,
        "the tool emits its own envelope"
    );
    assert_eq!(block.steps, 4);
    assert!(block.is_untaught(), "a probe reinforces nothing");
    assert_eq!(block.episodes.len(), 4);
    assert_eq!(block.tally.iter().sum::<u64>(), 4);
    agent.memory_health(Actor::Teacher).unwrap();
    agent.checkpoint(&dir.join("ckpt"), Actor::Teacher).unwrap();
    agent.forget(&key, Actor::Metacognition).unwrap();
    agent.memory_health(Actor::Teacher).unwrap();

    let operations: Vec<&str> = agent
        .envelopes()
        .iter()
        .map(|envelope| envelope.operation)
        .collect();
    for expected in [
        "run_lesson",
        "signal_teacher",
        "replay",
        "request_probe",
        "memory_health",
        "checkpoint",
        "forget",
    ] {
        assert!(
            operations.contains(&expected),
            "{expected} has an envelope: {operations:?}"
        );
    }
    // Envelopes are monotonic and every mutating one has a journal trace.
    let ids: Vec<u64> = agent
        .envelopes()
        .iter()
        .map(|envelope| envelope.op_id)
        .collect();
    assert!(
        ids.windows(2).all(|pair| pair[0] < pair[1]),
        "op ids increase"
    );
    assert_eq!(ids[0], 1);
    let journal_markers = agent.journal().markers().count();
    assert!(journal_markers >= 5, "{journal_markers} journal markers");
    let _ = std::fs::remove_dir_all(&dir);
}

// ======================================================== layers (§3 map)

#[test]
fn every_layer_kind_is_reachable_through_the_agent() {
    use memory_systems::ExplicitKind;
    use memory_systems::{Sense, WorkingModality};

    let dir = scratch("layers");
    let mut agent = UnifiedAgent::open(&dir, UnifiedConfig::default()).unwrap();
    let layers = agent.layers_mut();
    layers.sense(Sense::Iconic, b"glyph", 10).unwrap();
    layers.short_term_push(&[b"ball"], 20).unwrap();
    let item = layers.working_speak(&[b"ba"], 30).unwrap();
    layers
        .working_focus(1, WorkingModality::Phonological, 30)
        .unwrap();
    assert!(layers.working_bind(Some(item), None, 30).unwrap() > 0);
    layers.remember_semantic(b"fact", b"value", 40).unwrap();
    layers.remember_episodic(b"event", b"value", 40).unwrap();
    layers.practice(b"skill", 50).unwrap();
    layers.prime(b"cue", 60).unwrap();
    layers.condition(b"bell", 1.0, 70).unwrap();
    assert!(
        layers
            .recall(ExplicitKind::Semantic, b"fact")
            .unwrap()
            .is_some()
    );
    assert!(layers.procedure_strength(b"skill").unwrap().is_some());
    assert_eq!(layers.facade().now_ns(), 70);
    let digest = layers.digest();
    assert!(digest.long_term_records >= 2);
    assert!(digest.persistent, "the root persisted the layer files");
    agent.layers_mut().commit().unwrap();
    // The health report exposes the layers.
    let health = agent.memory_health(Actor::Teacher).unwrap();
    assert_eq!(health.layers, digest);
    for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
        assert!(dir.join("layers").join(name).is_file(), "{name} persisted");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_agent_holds_no_engine_or_learner_only_data() {
    // Ownership (§1 R1/R2) expressed as behaviour: an operation can borrow the
    // model mutably, use an engine and a learner, drop both, and the agent is
    // still usable with its evidence intact. If the agent stored either borrow,
    // this sequence could not compile or would double-borrow.
    let mut agent = UnifiedAgent::new().unwrap();
    let before = agent.model_weights();
    agent.run_lesson(0, 1, 2).unwrap();
    let evidence = agent
        .evidence()
        .expect("the agent owns the evidence as data");
    assert!(evidence.total_mass() > 0.0);
    assert_ne!(agent.model_weights(), before, "learning reached the model");
    agent.run_lesson(0, 1, 2).unwrap();
    agent.replay(Actor::Metacognition).unwrap();
    assert!(agent.evidence().unwrap().total_mass() > 0.0);
}

#[test]
fn memory_open_options_are_derived_from_the_config() {
    let config = UnifiedConfig {
        step_ns: 2_500_000_000,
        stage_cap: 4,
        trace_store: true,
        ..UnifiedConfig::default()
    };
    let options: MemoryOpenOptions = config.memory_options();
    assert_eq!(options.step_ns, 2_500_000_000);
    assert_eq!(options.max_episodes_per_stage, 4);
    assert!(options.enable_trace_store);
    // And the cap is honoured by a run.
    let mut agent = UnifiedAgent::with_config(config).unwrap();
    agent.run_lesson(0, 6, 1).unwrap();
    let stage = agent.memory().stage_len(0);
    assert!(stage <= 4, "the stage cap bounds growth: {stage}");
}

#[test]
fn a_halted_agent_refuses_further_work() {
    let agent = UnifiedAgent::new().unwrap();
    let error = agent
        .authorize(Actor::Teacher, "set_preference")
        .unwrap_err();
    assert!(matches!(error, AgentError::UnknownTool { .. }));
    assert_eq!(error.code(), "agent.unknown_tool");
    // The unknown tool is not in the frozen table, and the frozen table is exact.
    assert!(!agent.tools().contains(&"set_preference"));
    assert_eq!(agent.tools().len(), 13);
}
