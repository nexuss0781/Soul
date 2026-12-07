//! C9 Algorithm-1 orchestration: §J/§K behaviour, component conformance, error
//! boundaries, reproducible sampling, learning lifecycle, and Theorem-9 scaling.

use std::time::Instant;

use active_inference::affect::{Affect, AffectError};
use active_inference::candidates::{BeamConfig, CandidateError, CandidateGenerator};
use active_inference::emotion_coupling::{CouplingError, EmotionCoupling};
use active_inference::engine::{ActionRule, Engine, EngineConfig, EngineError, EngineStep};
use active_inference::learn::{CommitMode, Learner, LearningError};
use active_inference::model::{
    GenerativeModel, ModelError, MutableGenerativeModel, SparseGenerativeModel, SparseVec,
    epistemic_foraging_world, line_world,
};
use active_inference::perceive::{filter_initial_step, filter_step};
use active_inference::select::PolicySelector;

fn deterministic() -> EngineConfig {
    EngineConfig {
        action_rule: ActionRule::Argmax,
        ..EngineConfig::default()
    }
}

fn finite(report: &EngineStep) {
    for x in [
        report.expected_precision,
        report.inferred_precision,
        report.valence,
        report.charge,
        report.log_evidence,
        report.negative_log_evidence,
    ] {
        assert!(x.is_finite(), "{report:?}");
    }
    assert!(report.expected_precision > 0.0);
    assert!(report.inferred_precision > 0.0);
    assert_eq!(report.negative_log_evidence, -report.log_evidence);
    assert!((report.posterior.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((report.action_marginal.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(report.g.iter().all(|g| g.is_finite()));
    for part in &report.parts {
        assert!(part.total.is_finite());
        assert!(part.risk.is_finite());
        assert!(part.ambiguity.is_finite());
        assert!(part.pragmatic.is_finite());
        assert!(part.epistemic.is_finite());
    }
    assert!(report.learning.likelihood.log_ascent_delta >= -1e-12);
    if let Some(transition) = report.learning.transition {
        assert!(transition.log_ascent_delta >= -1e-12);
    }
}

fn section_j(eta: f64, noisy: bool) {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    // The environment retains the original likelihood, not the agent's learned A.
    let environment_a = model.likelihood().rows().to_vec();
    let config = EngineConfig {
        horizon: 6,
        beam: 64,
        initial_precision: 2.0,
        eta,
        ..deterministic()
    };
    let mut engine = Engine::new(&mut model, config).unwrap();
    let mut state = 0usize;
    let mut trajectory = vec![state];
    let mut rng = 73u64;
    let mut observation = |s: usize| {
        if !noisy {
            return s;
        }
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = (rng >> 11) as f64 / (1u64 << 53) as f64;
        let mut cumulative = 0.0;
        for &(o, p) in &environment_a[s] {
            cumulative += p;
            if u < cumulative {
                return o;
            }
        }
        environment_a[s].last().unwrap().0
    };
    for t in 0..12 {
        let report = engine.step(observation(state)).unwrap();
        finite(&report);
        assert_eq!(report.step, t);
        if eta == 0.0 {
            assert_eq!(report.expected_precision, 2.0);
        }
        state = if report.action == 0 {
            state.saturating_sub(1)
        } else {
            (state + 1).min(5)
        };
        trajectory.push(state);
    }
    assert!(trajectory.contains(&5), "{trajectory:?}");
    assert_eq!(state, 5, "{trajectory:?}");
    let last = engine.step(observation(state)).unwrap();
    assert!(last.belief.prob(5) > 0.5, "{trajectory:?}: {last:?}");
    if !noisy {
        assert_eq!(&trajectory[..6], &[0, 1, 2, 3, 4, 5]);
    }
}

#[test]
fn section_j_goal_directed_loop_fixed_and_live_affect() {
    for eta in [0.0, 0.5] {
        section_j(eta, false);
        section_j(eta, true);
    }
}

#[test]
fn section_k_epistemic_foraging_and_known_cause() {
    let config = EngineConfig {
        horizon: 1,
        beam: 2,
        ..deterministic()
    };
    let mut model = epistemic_foraging_world(0.9).unwrap();
    let mut engine = Engine::new(&mut model, config).unwrap();
    let report = engine.step(0).unwrap();
    finite(&report);
    assert_eq!(report.action, 1);
    let inf = report
        .policies
        .iter()
        .position(|p| p.steps() == [1])
        .unwrap();
    let amb = report
        .policies
        .iter()
        .position(|p| p.steps() == [0])
        .unwrap();
    assert!((report.g[inf] - 0.3251).abs() < 5e-5);
    assert!((report.g[amb] - std::f64::consts::LN_2).abs() < 1e-12);
    assert!((report.parts[inf].epistemic - 0.3681).abs() < 5e-5);
    assert!(report.parts[amb].epistemic.abs() < 1e-12);
    assert!(report.g[inf] < report.g[amb]);

    let mut known = epistemic_foraging_world(0.9).unwrap();
    let mut engine =
        Engine::with_belief(&mut known, SparseVec::point_mass(4, 0).unwrap(), config).unwrap();
    let report = engine.step(0).unwrap();
    assert!(report.parts.iter().all(|p| p.epistemic.abs() < 1e-9));
}

#[test]
fn algorithm_one_matches_explicit_component_composition_before_learning() {
    let config = deterministic();
    let mut model = epistemic_foraging_world(0.9).unwrap();
    let mut reference = model.clone();
    let mut engine = Engine::new(&mut model, config).unwrap();
    let mut belief = reference.initial();
    let mut learner = Learner::with_config(&mut reference, config.learning).unwrap();
    let mut coupling =
        EmotionCoupling::with_default_dynamics(Affect::new(config.initial_precision).unwrap())
            .unwrap();
    let mut prev = None;
    let mut evidence = 0.0;
    for (t, obs) in [0, 1, 1, 0].into_iter().enumerate() {
        let filtered = match prev {
            None => filter_initial_step(learner.model(), &belief, obs).unwrap(),
            Some(action) => filter_step(learner.model(), &belief, action, obs).unwrap(),
        };
        let next = filtered.posterior;
        evidence += filtered.log_evidence;
        let set = CandidateGenerator::new(
            learner.model(),
            BeamConfig::new(config.horizon, config.beam).unwrap(),
        )
        .unwrap()
        .generate(&next)
        .unwrap();
        let g = set.g_values();
        let emotion = coupling.step(config.eta, &g, &set.habit_logits).unwrap();
        let selector = PolicySelector::new(learner.model(), set.policies.clone()).unwrap();
        let (posterior, marginal) = selector
            .select(emotion.expected_precision, &g, &set.habit_logits)
            .unwrap();
        let action = selector.argmax_action(&posterior).unwrap().0;
        let (transition, likelihood) = match prev {
            None => (None, learner.update_likelihood(&next, obs).unwrap()),
            Some(a) => {
                let (b, a) = learner.observe(&belief, a, obs, &next).unwrap();
                (Some(b), a)
            }
        };
        let report = engine.step(obs).unwrap();
        finite(&report);
        assert_eq!(report.step, t as u64);
        assert_eq!(report.belief, next);
        assert_eq!(report.policies, set.policies);
        assert_eq!(report.g, g);
        assert_eq!(report.parts, set.evaluations.parts());
        assert_eq!(report.posterior, posterior.mass.to_dense());
        assert_eq!(report.action_marginal, marginal.to_dense());
        assert_eq!(report.action, action);
        assert_eq!(report.expected_precision, emotion.expected_precision);
        assert_eq!(report.inferred_precision, emotion.inferred_precision);
        assert_eq!(report.charge, emotion.charge);
        assert_eq!(report.log_evidence, evidence);
        assert_eq!(report.learning.likelihood, likelihood);
        assert_eq!(report.learning.transition, transition);
        assert_eq!(engine.model(), learner.model());
        assert!(report.policies.len() <= config.beam);
        assert!(
            report
                .policies
                .iter()
                .all(|p| p.horizon() == config.horizon)
        );
        belief = next;
        prev = Some(action);
    }
    assert_eq!(engine.stats().likelihood_updates, 4);
    assert_eq!(engine.stats().transition_updates, 3);
}

#[test]
fn equal_seeds_reproduce_entire_reports_and_argmax_is_marginal_mode() {
    let mut a = epistemic_foraging_world(0.9).unwrap();
    let mut b = a.clone();
    let mut c = a.clone();
    let mut a = Engine::new(&mut a, EngineConfig::default()).unwrap();
    let mut b = Engine::new(&mut b, EngineConfig::default()).unwrap();
    let mut c = Engine::new(&mut c, deterministic()).unwrap();
    for obs in [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1] {
        assert_eq!(a.step(obs).unwrap(), b.step(obs).unwrap());
        let r = c.step(obs).unwrap();
        let max = r.action_marginal.iter().copied().fold(0.0, f64::max);
        assert_eq!(r.action_marginal[r.action], max);
    }
}

#[test]
fn sample_rule_matches_marginal_and_concentrated_limit() {
    let config = EngineConfig {
        horizon: 1,
        beam: 2,
        eta: 0.0,
        ..EngineConfig::default()
    };
    let mut chosen = 0;
    let mut probability = 0.0;
    for seed in 0..2048 {
        let mut model = epistemic_foraging_world(0.9).unwrap();
        let mut engine = Engine::new(
            &mut model,
            EngineConfig {
                action_rule: ActionRule::Sample { seed },
                ..config
            },
        )
        .unwrap();
        let report = engine.step(0).unwrap();
        chosen += usize::from(report.action == 1);
        probability = report.action_marginal[1];
    }
    let observed = chosen as f64 / 2048.0;
    assert!(
        (observed - probability).abs() < 0.04,
        "{observed} vs {probability}"
    );
    for seed in 0..32 {
        let mut model = epistemic_foraging_world(0.9).unwrap();
        let mut engine = Engine::new(
            &mut model,
            EngineConfig {
                initial_precision: 1e6,
                action_rule: ActionRule::Sample { seed },
                ..config
            },
        )
        .unwrap();
        assert_eq!(engine.step(0).unwrap().action, 1);
    }
}

#[test]
fn learning_commit_reset_and_model_release_lifecycle() {
    for commit in [CommitMode::Immediate, CommitMode::Deferred] {
        let mut model = line_world(6, 5, 0.1, 0).unwrap();
        let before = model.clone();
        let mut config = deterministic();
        config.learning.commit = commit;
        let mut engine = Engine::new(&mut model, config).unwrap();
        let mut state = 0usize;
        for _ in 0..4 {
            let report = engine.step(state).unwrap();
            finite(&report);
            state = if report.action == 0 {
                state.saturating_sub(1)
            } else {
                (state + 1).min(5)
            };
        }
        assert_eq!(
            engine.model().preference_logits(),
            before.preference_logits()
        );
        assert_eq!(engine.model().initial_ref(), before.initial_ref());
        assert_eq!(engine.model().habit_logits(), before.habit_logits());
        assert_eq!(
            engine.model().action_habit_log_probs(),
            before.action_habit_log_probs()
        );
        if commit == CommitMode::Deferred {
            assert_eq!(engine.model(), &before);
        } else {
            assert_ne!(
                engine.model().likelihood().rows(),
                before.likelihood().rows()
            );
        }
        assert!(engine.complete_data_log_likelihood().unwrap().is_finite());
        engine.flush().unwrap();
        assert_ne!(
            engine.model().likelihood().rows(),
            before.likelihood().rows()
        );
        let learned = engine.model().clone();
        let precision = engine.expected_precision();
        let inferred = engine.inferred_precision();
        engine.reset();
        assert_eq!(engine.belief(), before.initial_ref());
        assert_eq!(engine.steps(), 0);
        assert_eq!(engine.previous_action(), None);
        assert_eq!(engine.log_evidence(), 0.0);
        assert_eq!(engine.expected_precision(), precision);
        assert_eq!(engine.inferred_precision(), inferred);
        assert_eq!(engine.stats().likelihood_updates, 4);
        assert_eq!(engine.model(), &learned);
        let initial = engine.step(0).unwrap();
        assert_eq!(initial.step, 0);
        assert!(initial.learning.transition.is_none());
        assert_eq!(engine.stats().transition_updates, 3);
        let released = engine.into_model();
        assert_eq!(released.n_states(), 6);
    }
}

#[test]
fn invalid_observation_is_typed_and_has_no_side_effects_at_start_or_mid_episode() {
    let mut model = epistemic_foraging_world(0.9).unwrap();
    let mut control = model.clone();
    let mut engine = Engine::new(&mut model, EngineConfig::default()).unwrap();
    let mut control = Engine::new(&mut control, EngineConfig::default()).unwrap();
    for valid in [0, 1] {
        let model = engine.model().clone();
        let belief = engine.belief().clone();
        let steps = engine.steps();
        let error = engine.step(2).unwrap_err();
        assert!(matches!(error, EngineError::Perception(_)));
        assert!(std::error::Error::source(&error).is_some());
        assert!(!error.to_string().is_empty());
        assert_eq!(engine.model(), &model);
        assert_eq!(engine.belief(), &belief);
        assert_eq!(engine.steps(), steps);
        // Verifies that emotion and RNG state did not advance either.
        assert_eq!(engine.step(valid).unwrap(), control.step(valid).unwrap());
    }
}

fn construction_error(config: EngineConfig) -> EngineError {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let before = model.clone();
    let error = Engine::new(&mut model, config)
        .err()
        .expect("invalid config");
    assert_eq!(model, before);
    error
}

#[test]
fn invalid_configuration_preserves_origin_and_does_not_mutate_model() {
    let config = EngineConfig::default();
    assert!(matches!(
        construction_error(EngineConfig {
            horizon: 0,
            ..config
        }),
        EngineError::Candidates(CandidateError::ZeroHorizon)
    ));
    assert!(matches!(
        construction_error(EngineConfig { beam: 0, ..config }),
        EngineError::Candidates(CandidateError::ZeroBeam)
    ));
    assert!(matches!(
        construction_error(EngineConfig {
            first_action_quota: 5,
            ..config
        }),
        EngineError::Candidates(CandidateError::QuotaInfeasible { .. })
    ));
    assert!(matches!(
        construction_error(EngineConfig {
            eta: -0.1,
            ..config
        }),
        EngineError::Affect(AffectError::NegativeEta { .. })
    ));
    for eta in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            construction_error(EngineConfig { eta, ..config }),
            EngineError::Affect(AffectError::NonFinite { .. })
        ));
    }
    for gamma in [0.0, -1.0] {
        assert!(matches!(
            construction_error(EngineConfig {
                initial_precision: gamma,
                ..config
            }),
            EngineError::Affect(AffectError::NonPositivePrecision { .. })
        ));
    }
    let mut bad = config;
    bad.learning.learning_rate = 0.0;
    assert!(matches!(
        construction_error(bad),
        EngineError::Learning(LearningError::NonPositive { .. })
    ));
    for coupling in [
        active_inference::CouplingConfig {
            measurement_noise: 0.0,
            ..config.coupling
        },
        active_inference::CouplingConfig {
            precision_floor: f64::NAN,
            ..config.coupling
        },
        active_inference::CouplingConfig {
            precision_floor: 10.0,
            precision_cap: 1.0,
            ..config.coupling
        },
        active_inference::CouplingConfig {
            precision_floor: 0.0,
            ..config.coupling
        },
        active_inference::CouplingConfig {
            valence_gain: f64::INFINITY,
            ..config.coupling
        },
    ] {
        assert!(matches!(
            construction_error(EngineConfig { coupling, ..config }),
            EngineError::Coupling(CouplingError::Config(_))
        ));
    }
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let error = Engine::with_belief(&mut model, SparseVec::point_mass(5, 0).unwrap(), config)
        .err()
        .unwrap();
    assert!(matches!(
        error,
        EngineError::Model(ModelError::DimensionMismatch { .. })
    ));
}

#[test]
fn theorem_nine_decision_cost_is_subquadratic_for_sixteenfold_growth() {
    // Fixed K=8,H=3,d<=3. Construction is deliberately outside the timer.
    let mut timings = Vec::new();
    for n in [100, 400, 1600] {
        let mut model = line_world(n, n - 1, 0.1, 0).unwrap();
        let mut engine = Engine::new(&mut model, deterministic()).unwrap();
        for _ in 0..3 {
            let obs = engine.belief().argmax().0;
            std::hint::black_box(engine.step(obs).unwrap());
        }
        let start = Instant::now();
        for _ in 0..20 {
            // Always a supported observation of the deterministic line transition.
            let obs = engine.belief().argmax().0;
            std::hint::black_box(engine.step(obs).unwrap());
        }
        timings.push(start.elapsed().as_secs_f64());
    }
    let ratio = timings[2] / timings[0].max(1e-9);
    assert!(
        ratio < 48.0,
        "16x growth: ratio={ratio:.2}, times={timings:?}"
    );
}

// A deliberately corrupt implementation: valid factors but an advertised empty
// state space. Production C1 constructors reject this; C9 must reject foreign
// implementations too, before building C8/C7 caches or writing any row.
struct EmptyModel(SparseGenerativeModel);

macro_rules! forward_read {
    ($(fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $out:ty;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $out {
            self.0.$name($($arg),*)
        })*
    };
}

impl GenerativeModel for EmptyModel {
    fn n_states(&self) -> usize {
        0
    }
    forward_read! {
        fn likelihood(&self) -> &active_inference::SparseMat;
        fn transition(&self, action: usize) -> &active_inference::SparseMat;
        fn try_transition(&self, action: usize) -> Result<&active_inference::SparseMat, ModelError>;
        fn preference_ref(&self) -> &SparseVec;
        fn preference_logits(&self) -> &[f64];
        fn log_preferences(&self) -> &[f64];
        fn initial_ref(&self) -> &SparseVec;
        fn habit_ref(&self) -> &SparseVec;
        fn habit_logits(&self) -> &[f64];
        fn log_habits(&self) -> &[f64];
        fn action_habit_log_probs(&self) -> &[f64];
        fn state_entropies(&self) -> &[f64];
        fn n_observations(&self) -> usize;
        fn n_actions(&self) -> usize;
        fn n_policies(&self) -> usize;
    }
}

macro_rules! reject_write {
    ($(fn $name:ident(&mut self $(, $arg:ident: $ty:ty)*) ;)*) => {
        $(fn $name(&mut self $(, $arg: $ty)*) -> Result<(), ModelError> {
            $(let _ = $arg;)*
            panic!("constructor must not mutate an empty model")
        })*
    };
}

impl MutableGenerativeModel for EmptyModel {
    reject_write! {
        fn set_likelihood_row(&mut self, s: usize, row: Vec<(usize, f64)>);
        fn set_likelihood_rows_batch(&mut self, rows: Vec<(usize, Vec<(usize, f64)>)>);
        fn set_transition_row(&mut self, a: usize, s: usize, row: Vec<(usize, f64)>);
        fn set_transition_rows_batch(&mut self, a: usize, rows: Vec<(usize, Vec<(usize, f64)>)>);
        fn set_preference_logits(&mut self, logits: Vec<f64>);
        fn set_initial_prior(&mut self, prior: SparseVec);
        fn set_habit_logits(&mut self, logits: Vec<f64>);
        fn set_action_habit_logits(&mut self, logits: Vec<f64>);
    }
}

#[test]
fn foreign_zero_dimension_model_is_rejected_before_any_writes() {
    let mut model = EmptyModel(line_world(2, 1, 0.1, 0).unwrap());
    let error = Engine::new(&mut model, EngineConfig::default())
        .err()
        .unwrap();
    assert!(matches!(
        error,
        EngineError::Model(ModelError::ZeroDimension { .. })
    ));
}

#[test]
fn zero_evidence_is_an_error_not_nan_or_a_silent_reset() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let before = model.clone();
    let mut engine = Engine::new(&mut model, deterministic()).unwrap();
    let error = engine.step(5).unwrap_err();
    assert!(matches!(error, EngineError::Perception(_)));
    assert_eq!(engine.steps(), 0);
    assert_eq!(engine.model(), &before);
    assert_eq!(engine.belief(), before.initial_ref());
    assert_eq!(engine.log_evidence(), 0.0);
}

#[test]
fn learning_updates_the_previous_action_kernel_and_preserves_other_factors() {
    let mut model = active_inference::model::ergodic_chain_world(6, 0.6, 0.9).unwrap();
    let before = model.clone();
    let mut engine = Engine::new(&mut model, deterministic()).unwrap();
    let first = engine.step(0).unwrap();
    // t=0 has no transition event, even though it selects an action.
    for action in 0..2 {
        assert_eq!(engine.model().transition(action), before.transition(action));
    }
    let second = engine.step(0).unwrap();
    finite(&second);
    assert!(second.learning.transition.unwrap().modified_rows > 0);
    assert_ne!(
        engine.model().transition(first.action),
        before.transition(first.action)
    );
    assert_eq!(
        engine.model().transition(1 - first.action),
        before.transition(1 - first.action)
    );
    assert_ne!(engine.model().likelihood(), before.likelihood());
    assert_eq!(
        engine.model().preference_logits(),
        before.preference_logits()
    );
    assert_eq!(engine.model().initial_ref(), before.initial_ref());
    assert_eq!(engine.model().habit_logits(), before.habit_logits());
    assert_eq!(
        engine.model().action_habit_log_probs(),
        before.action_habit_log_probs()
    );
}

#[test]
fn all_error_variants_keep_a_display_and_source_chain() {
    use active_inference::perceive::PerceptionError;
    use active_inference::select::SelectionError;
    let errors: [EngineError; 7] = [
        PerceptionError::NotStarted.into(),
        CandidateError::ZeroBeam.into(),
        SelectionError::EmptyPolicySet.into(),
        AffectError::NegativeEta { eta: -1.0 }.into(),
        CouplingError::Config("invalid test configuration").into(),
        LearningError::NonPositive {
            quantity: "rate",
            value: 0.0,
        }
        .into(),
        ModelError::ZeroDimension { context: "test" }.into(),
    ];
    for error in errors {
        assert!(!error.to_string().is_empty());
        assert!(std::error::Error::source(&error).is_some());
    }
}
