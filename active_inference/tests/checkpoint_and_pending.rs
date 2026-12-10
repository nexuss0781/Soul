//! Regression coverage for snapshot facade parity and deferred publication.
use active_inference::engine::{ActionRule, Engine, EngineConfig, EngineError};
use active_inference::facade::{Aimee, AimeeConfig};
use active_inference::learn::{CommitMode, Learner, LearningConfig};
use active_inference::model::{GenerativeModel, SparseVec, epistemic_foraging_world, line_world};

fn deferred() -> EngineConfig {
    EngineConfig {
        action_rule: ActionRule::Argmax,
        eta: 0.25,
        learning: LearningConfig {
            commit: CommitMode::Deferred,
            ..LearningConfig::default()
        },
        ..EngineConfig::default()
    }
}

#[test]
fn snapshot_dimension_not_support_controls_restore() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let mut engine = Engine::new(&mut model, deferred()).unwrap();
    let mut snapshot = engine.snapshot();
    snapshot.belief = SparseVec::uniform(6).unwrap();
    assert_ne!(snapshot.belief.nnz(), engine.belief().nnz());
    engine.restore_snapshot(&snapshot).unwrap();
    assert_eq!(engine.belief(), &snapshot.belief);

    engine.step(0).unwrap();
    let before = engine.snapshot();
    let mut invalid = before.clone();
    // Same support size, different dimension: previously accepted.
    invalid.belief = SparseVec::from_pairs(7, before.belief.iter()).unwrap();
    assert!(matches!(
        engine.restore_snapshot(&invalid),
        Err(EngineError::Dimension {
            expected: 6,
            found: 7,
            ..
        })
    ));
    assert_eq!(engine.snapshot(), before);
}

#[test]
fn snapshot_step_restore_reproduces_next_step() {
    let mut model = epistemic_foraging_world(0.9).unwrap();
    // Deferred learning keeps the model fixed while episode state is restored;
    // snapshots deliberately do not include model factors or learner evidence.
    let mut engine = Engine::new(&mut model, deferred()).unwrap();
    engine.step(0).unwrap();
    let snapshot = engine.snapshot();
    let first = engine.step(1).unwrap();
    engine.step(0).unwrap();
    engine.restore_snapshot(&snapshot).unwrap();
    let restored = engine.step(1).unwrap();
    assert_eq!(restored.action, first.action);
    assert_eq!(restored.belief, first.belief);
    assert_eq!(restored.posterior, first.posterior);
    assert_eq!(restored.expected_precision, first.expected_precision);
    assert_eq!(restored.inferred_precision, first.inferred_precision);
    assert!(engine.is_dirty());
    assert!(engine.pending_rows() > 0);
    engine.flush().unwrap();
    assert!(!engine.is_dirty());
}

#[test]
fn facade_snapshot_and_precision_prior_are_accessible() {
    let mut model = epistemic_foraging_world(0.9).unwrap();
    let config = AimeeConfig::default()
        .action_rule(ActionRule::Argmax)
        .eta(0.25)
        .learning(LearningConfig {
            commit: CommitMode::Deferred,
            ..LearningConfig::default()
        });
    let mut agent = Aimee::new(&mut model, config).unwrap();
    agent.step(0).unwrap();
    let snapshot = agent.snapshot();
    let first = agent.step(1).unwrap();
    agent.step(0).unwrap();
    agent.restore_snapshot(&snapshot).unwrap();
    let restored = agent.step(1).unwrap();
    assert_eq!(restored.action, first.action);
    assert_eq!(restored.expected_precision, first.expected_precision);
    assert_eq!(restored.inferred_precision, first.inferred_precision);
    agent.coupling_mut().set_expected_precision(2.5).unwrap();
    assert_eq!(agent.expected_precision(), 2.5);
}

#[test]
fn deferred_tracks_distinct_rows_and_flushes_once() {
    let mut deferred_model = line_world(6, 5, 0.1, 0).unwrap();
    let mut immediate_model = deferred_model.clone();
    let original = deferred_model.to_bytes();
    let mut deferred = Learner::with_config(
        &mut deferred_model,
        LearningConfig {
            commit: CommitMode::Deferred,
            ..LearningConfig::default()
        },
    )
    .unwrap();
    let mut immediate = Learner::new(&mut immediate_model).unwrap();
    assert_eq!(deferred.pending_rows(), 0);
    assert!(!deferred.is_dirty());
    let q = SparseVec::point_mass(6, 0).unwrap();
    let right = SparseVec::point_mass(6, 1).unwrap();
    deferred.update_transition(&q, 1, &q).unwrap();
    assert_eq!(deferred.pending_rows(), 0); // Off-support mass absorbed no counts.
    // Row 0 supports observation 0, a left self-loop, and a right move.
    for _ in 0..2 {
        for learner in [&mut deferred, &mut immediate] {
            learner.update_likelihood(&q, 0).unwrap();
            learner.update_transition(&q, 0, &q).unwrap();
            learner.update_transition(&q, 1, &right).unwrap();
        }
        assert_eq!(deferred.pending_rows(), 3);
        assert!(deferred.is_dirty());
        assert_eq!(immediate.pending_rows(), 0);
        assert!(!immediate.is_dirty());
        assert_eq!(deferred.model().to_bytes(), original);
    }
    // flush() keeps its documented write-every-row semantics: for a
    // 6-state, 2-action world that is 6 A rows + 12 B rows, every time.
    // Dirty tracking is the visibility layer on top: it clears after the
    // first publication even though later flushes rewrite identical rows.
    assert_eq!(deferred.flush().unwrap(), 6 + 2 * 6);
    assert_eq!(deferred.pending_rows(), 0);
    assert!(!deferred.is_dirty());
    // Publication matches the immediate learner on every touched row (the
    // only rows that absorbed counts). Whole-model byte equality is NOT
    // asserted: write-all flush also republishes untouched rows from the
    // flat prior, which is the documented batch-MAP semantics.
    for o in 0..6 {
        let (def, imm) = (
            deferred.model().likelihood().prob(0, o),
            immediate.model().likelihood().prob(0, o),
        );
        assert!((def - imm).abs() < 1e-12, "A row 0 obs {o}: {def} != {imm}");
    }
    for action in 0..2 {
        for next in 0..6 {
            let (def, imm) = (
                deferred.model().transition(action).prob(0, next),
                immediate.model().transition(action).prob(0, next),
            );
            assert!(
                (def - imm).abs() < 1e-12,
                "B action {action} row 0 next {next}: {def} != {imm}"
            );
        }
    }
    assert_eq!(deferred.flush().unwrap(), 6 + 2 * 6);
    assert_eq!(deferred.pending_rows(), 0);
    assert_eq!(immediate.flush().unwrap(), 0);
}
