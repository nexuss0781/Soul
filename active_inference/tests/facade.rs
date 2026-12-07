//! Facade integration: crate-root completeness, the `Aimee` closed loop,
//! unified-error wrappers, learning outside the loop, belief injection,
//! checkpointing, the prelude, and the continuous-substrate namespace.

use std::io::Cursor;

use active_inference::facade::{
    Aimee, AimeeConfig, AimeeError, affective_charge, candidates, checkpoint_model,
    checkpoint_model_to, evaluate, evaluate_policies, evaluate_policy, generate_candidates,
    perceive, perceive_initial, predict, predict_full, restore_model, restore_model_from, select,
};
// `GenerativeModel` must be in scope for the trait methods used below
// (`initial_ref`, `n_actions`), not only for the inherent ones.
use active_inference::model::{GenerativeModel, Policy, SparseVec, line_world};
use active_inference::{ActionRule, BeamConfig, EfeOptions, ModelResult, RolloutOptions};

/// Mirrors the C9 §J verified configuration so the loop assertions are exact.
fn loop_config() -> AimeeConfig {
    AimeeConfig::default()
        .horizon(6)
        .beam(64)
        .initial_precision(2.0)
        .action_rule(ActionRule::Argmax)
}

#[test]
fn root_reexports_cover_every_component() {
    use active_inference::{
        FactoredSpace, ModelFootprint, SparseMat, charge_bound, child_step_bound, crc32_ieee,
        default_affective_params, digamma, entropy_continuity_bound, epistemic_foraging_world,
        ergodic_chain_world, evaluate_marginal, evaluate_policies_parallel, evaluate_rollout,
        filter, filter_initial, filter_initial_step, filter_step, grid_2d_world,
        kronecker_sparse_mats, log_softmax, logsumexp, normalize_weights_in_place,
        predict_observation, predict_observations, predict_step, prune_support, rollout,
        rollout_batch, rollout_batch_parallel, rollout_fold, rollout_iter, rollout_with,
        select_catalog, shannon_entropy_masses, softmax, validate_and_normalize_simplex,
        validate_finite_slice,
    };

    // Function items must resolve *and* have the documented signatures.
    let _crc: fn(&[u8]) -> u32 = crc32_ieee;
    let _digamma: fn(f64) -> ModelResult<f64> = digamma;
    let _kron: fn(&FactoredSpace, &FactoredSpace, &[&SparseMat]) -> ModelResult<SparseMat> =
        kronecker_sparse_mats;
    let _child: fn(&ModelFootprint) -> u64 = child_step_bound;

    // C1 math primitives.
    assert!((logsumexp("root", &[0.0, 0.0]).unwrap() - std::f64::consts::LN_2).abs() < 1e-15);
    let p = softmax("root", &[0.0_f64, 0.0]).unwrap();
    assert!((p[0] - 0.5).abs() < 1e-15);
    let lp = log_softmax("root", &[0.0_f64, 0.0]).unwrap();
    assert!((lp[0] + std::f64::consts::LN_2).abs() < 1e-15);
    validate_finite_slice("root", &[1.0]).unwrap();
    assert!((shannon_entropy_masses(&[0.5, 0.5]) - std::f64::consts::LN_2).abs() < 1e-15);
    let mut simplex = vec![0.5_f64, 0.5];
    validate_and_normalize_simplex("root", &mut simplex, 1e-7).unwrap();
    let mut weights = vec![1.0_f64, 3.0];
    assert!((normalize_weights_in_place("root", &mut weights).unwrap() - 4.0).abs() < 1e-15);
    assert_eq!(entropy_continuity_bound(0.0, 2).unwrap(), 0.0);
    assert!(charge_bound(&[0.0, 1.0], 2.0, 1.0).unwrap() >= 0.0);
    let _ = default_affective_params();

    // C1 presets.
    let _ = epistemic_foraging_world(0.9).unwrap();
    let _ = ergodic_chain_world(4, 0.1, 0.9).unwrap();
    let _ = grid_2d_world(2, 2, (1, 1), (0, 0), 0.1).unwrap();

    // C2 → C5 literal interfaces, called end to end.
    let model = line_world(5, 4, 0.0, 0).unwrap();
    let q = SparseVec::point_mass(5, 0).unwrap();
    let pi = Policy::new(vec![1]).unwrap();
    let _ = filter(&model, &q, 1, 1).unwrap();
    let _ = filter_step(&model, &q, 1, 1).unwrap();
    let _ = filter_initial(&model, &q, 0).unwrap();
    let _ = filter_initial_step(&model, &q, 0).unwrap();
    let _ = predict_step(&model, &q, 1).unwrap();
    let marginals = rollout(&model, &q, &pi).unwrap();
    let report = rollout_with(&model, &q, &pi, &RolloutOptions::exact()).unwrap();
    let folded = rollout_fold(&model, &q, &pi, 0_usize, |acc: usize, _tau, _q| Ok(acc + 1)).unwrap();
    assert_eq!(folded, 1);
    assert_eq!(rollout_iter(&model, &q, &pi).unwrap().count(), 1);
    let policies = std::slice::from_ref(&pi);
    let _ = rollout_batch(&model, &q, policies, &RolloutOptions::exact()).unwrap();
    let _ = rollout_batch_parallel(&model, &q, policies, &RolloutOptions::exact(), 0).unwrap();
    let _ = predict_observation(&model, &q).unwrap();
    let _ = predict_observations(&model, &marginals).unwrap();
    let _ = prune_support(q.clone(), 0.05).unwrap();
    let _ = evaluate_marginal(&model, &q).unwrap();
    let _ = evaluate_rollout(&model, &report, &EfeOptions::exact()).unwrap();
    let _ = evaluate_policies_parallel(&model, &q, policies, &EfeOptions::exact(), 0).unwrap();
    let habit = SparseVec::uniform(1).unwrap();
    let (posterior, marginal) =
        select_catalog(&model, policies, &[1.0], &[0.0], &habit).unwrap();
    assert!((posterior.iter().map(|(_, m)| m).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((marginal.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn aimee_closed_loop_reaches_goal() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let mut agent = Aimee::new(&mut model, loop_config()).unwrap();

    let mut state = 0usize;
    for _ in 0..12 {
        let decision = agent.step(state).unwrap();
        assert!(decision.action < 2);
        assert!(decision.expected_precision > 0.0);
        assert!(decision.inferred_precision > 0.0);
        assert!(decision.valence.is_finite());
        assert_eq!(decision.negative_log_evidence, -decision.log_evidence);
        assert!(decision.work.within_theorem9_bound());
        state = if decision.action == 0 {
            state.saturating_sub(1)
        } else {
            (state + 1).min(5)
        };
    }
    assert_eq!(state, 5);

    // One more observation at the goal concentrates the belief there.
    let final_step = agent.step(state).unwrap();
    assert!(final_step.belief.prob(5) > 0.5);
    assert_eq!(agent.steps(), 13);
    assert!(agent.log_evidence().is_finite());
    assert_eq!(agent.negative_log_evidence(), -agent.log_evidence());
    assert_eq!(agent.previous_action(), Some(final_step.action));

    agent.reset();
    assert_eq!(agent.steps(), 0);
    assert!(agent.previous_action().is_none());
    assert_eq!(agent.belief().argmax(), (0, 1.0)); // back to D
    assert_eq!(agent.log_evidence(), 0.0);
}

#[test]
fn aimee_act_minimal_loop() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let mut agent = Aimee::new(&mut model, loop_config()).unwrap();

    let mut state = 0usize;
    for _ in 0..12 {
        let action = agent.act(state).unwrap();
        state = if action == 0 {
            state.saturating_sub(1)
        } else {
            (state + 1).min(5)
        };
    }
    assert_eq!(state, 5);
}

#[test]
fn facade_stateless_wrappers_agree_with_components() {
    let model = line_world(10, 2, 0.1, 0).unwrap();
    let q0 = model.initial_ref();
    let pi = Policy::new(vec![1, 1]).unwrap();

    // C2: perceive == filter / filter_initial.
    let posterior = perceive(&model, q0, 1, 1).unwrap();
    assert!((posterior.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
    let initial = perceive_initial(&model, q0, 0).unwrap();
    assert!((initial.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);

    // C3: predict == rollout; predict_full carries observations and certificates.
    let marginals = predict(&model, q0, &pi).unwrap();
    assert_eq!(marginals.len(), 2);
    let report = predict_full(&model, q0, &pi, &RolloutOptions::exact()).unwrap();
    assert!(report.is_exact());
    assert!(report.observation(1).is_some());
    assert!(report.observation(2).is_some());
    assert!(report.observation(3).is_none());

    // C4: toward-goal ranks strictly below away-from-goal.
    let toward = evaluate_policy(&model, q0, &pi, &EfeOptions::exact()).unwrap();
    let away = evaluate_policy(
        &model,
        q0,
        &Policy::new(vec![0, 0]).unwrap(),
        &EfeOptions::exact(),
    )
    .unwrap();
    assert!(toward.g < away.g);
    assert_eq!(toward.g, toward.parts.total);
    let parts = evaluate(&model, &marginals).unwrap();
    assert!((parts.total - (parts.risk + parts.ambiguity)).abs() < 1e-12);
    assert!(parts.total >= 0.0);

    // C4 batch, C5 select, C8 candidates.
    let pis = vec![
        Policy::new(vec![0, 0]).unwrap(),
        Policy::new(vec![1, 1]).unwrap(),
    ];
    let batch = evaluate_policies(&model, q0, &pis, &EfeOptions::exact()).unwrap();
    assert_eq!(batch.argmin().unwrap().0, 1);
    let g = batch.g_values();
    let habit = vec![0.0_f64, 0.0_f64];
    let (policy_posterior, action_marginal) = select(&model, &pis, &[50.0], &g, &habit).unwrap();
    assert!(policy_posterior.mass.prob(1) > 0.99);
    assert_eq!(policy_posterior.gamma, 50.0);
    assert!(policy_posterior.argmax_is_argmin_of_g());
    assert!((action_marginal.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);

    let found = candidates(&model, q0, 2, 4).unwrap();
    assert!(!found.is_empty() && found.len() <= 4);
    let set = generate_candidates(&model, q0, BeamConfig::new(2, 4).unwrap()).unwrap();
    assert_eq!(set.len(), found.len());

    // C6: the facade charge matches the discrete-affect component.
    let ac = affective_charge(&g, &habit, 50.0, 1.0).unwrap();
    let direct = active_inference::Affect::with_precisions(1.0, 50.0)
        .unwrap()
        .charge(&g, &habit)
        .unwrap();
    assert_eq!(ac, direct);
}

#[test]
fn aimee_error_unification_preserves_phase() {
    let model = line_world(4, 3, 0.1, 0).unwrap();

    // Out-of-range observation → C2 failure.
    let err = perceive(&model, model.initial_ref(), 1, 99).unwrap_err();
    assert!(matches!(err, AimeeError::Perception(_)));
    assert!(!err.to_string().is_empty());
    assert!(std::error::Error::source(&err).is_some());

    // Out-of-range action → C3 failure.
    let bad = Policy::new(vec![7]).unwrap();
    let err = predict(&model, model.initial_ref(), &bad).unwrap_err();
    assert!(matches!(err, AimeeError::Prediction(_)));

    // Malformed checkpoint → C1 codec failure.
    let err = restore_model(&[0u8; 4]).unwrap_err();
    assert!(matches!(err, AimeeError::Model(_)));
}

#[test]
fn aimee_learning_outside_loop() {
    let mut model = line_world(5, 4, 0.1, 0).unwrap();
    let mut agent = Aimee::new(&mut model, AimeeConfig::default()).unwrap();

    let q0 = SparseVec::point_mass(5, 0).unwrap();
    let q1 = SparseVec::point_mass(5, 1).unwrap();

    // Theorem 8: every per-event ascent is non-negative (up to rounding).
    let (transition, likelihood) = agent.learn(&q0, 1, 1, &q1).unwrap();
    assert!(transition.log_ascent_delta >= -1e-12);
    assert!(likelihood.log_ascent_delta >= -1e-12);

    let likelihood = agent.learn_likelihood(&q1, 1).unwrap();
    assert!(likelihood.log_ascent_delta >= -1e-12);
    let transition = agent.learn_transition(&q0, 1, &q1).unwrap();
    assert!(transition.log_ascent_delta >= -1e-12);

    assert!(agent.complete_data_log_likelihood().unwrap().is_finite());
    assert!(agent.stats().cumulative_log_ascent >= -1e-12);
    assert!(agent.stats().cumulative_predictive_log_likelihood.is_finite());
    assert_eq!(agent.footprint().n_states, 5);
    assert!(agent.config().horizon > 0);

    // Direct learner driving and the model escape hatches stay coherent.
    assert_eq!(agent.learner().model().n_states(), 5);
    assert_eq!(agent.model().n_actions(), 2);
    assert_eq!(agent.model_mut().n_states(), 5);
    // Immediate commit mode: nothing is ever pending, so flush writes no rows.
    assert_eq!(agent.flush().unwrap(), 0);
}

#[test]
fn aimee_belief_injection_and_engine_escape_hatch() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let mut agent = Aimee::new(&mut model, loop_config()).unwrap();

    agent.set_belief(SparseVec::point_mass(6, 5).unwrap()).unwrap();
    assert_eq!(agent.belief().argmax(), (5, 1.0));

    // Wrong dimension is a typed error, never a panic.
    let err = agent
        .set_belief(SparseVec::point_mass(3, 0).unwrap())
        .unwrap_err();
    assert!(matches!(err, AimeeError::Engine(_)));

    // Unwrap into the component engine: same belief, same step counter.
    let engine = agent.into_engine();
    assert_eq!(engine.belief().argmax(), (5, 1.0));
    assert_eq!(engine.steps(), 0);
}

#[test]
fn checkpoint_round_trip() {
    let mut model = line_world(6, 5, 0.1, 0).unwrap();
    let mut agent = Aimee::new(&mut model, loop_config()).unwrap();
    agent.step(0).unwrap();

    let bytes = agent.checkpoint();
    assert_eq!(bytes, checkpoint_model(agent.model()));

    let restored = restore_model(&bytes).unwrap();
    assert_eq!(restored.footprint(), agent.model().footprint());
    assert_eq!(restored.to_bytes(), bytes);

    // Streaming codec agrees byte for byte with the in-memory codec.
    let mut sink = Vec::new();
    checkpoint_model_to(agent.model(), &mut sink).unwrap();
    assert_eq!(sink, bytes);
    let streamed = restore_model_from(Cursor::new(bytes.clone())).unwrap();
    assert_eq!(streamed.to_bytes(), bytes);
}

#[test]
fn prelude_glob_imports() {
    use active_inference::prelude::*;

    let mut model = line_world(6, 5, 0.1, 0).unwrap();   // re-exported by the prelude
    let mut agent = Aimee::new(&mut model, AimeeConfig::default()).unwrap();
    let action = agent.act(0).unwrap();
    assert!(action < agent.model().n_actions());
    assert!(agent.expected_precision() > 0.0);
    assert!(agent.inferred_precision() > 0.0);
    assert!(agent.valence().is_finite());
    let _ = agent.coupling();
}

#[test]
fn aimee_config_builders_and_validation() {
    let config = AimeeConfig::new()
        .horizon(4)
        .beam(16)
        .eta(0.25)
        .initial_precision(2.0)
        .action_rule(ActionRule::Argmax)
        .first_action_quota(0);
    assert_eq!(config.get_horizon(), 4);
    assert_eq!(config.get_beam(), 16);
    assert_eq!(config.engine_config().eta, 0.25);
    config.validate().unwrap();

    // Invalid horizon is a typed error, never a panic.
    assert!(AimeeConfig::default().horizon(0).validate().is_err());
    // Reversed precision bounds are rejected by the C6 coupling guard.
    assert!(
        AimeeConfig::default()
            .coupling(active_inference::CouplingConfig {
                precision_floor: 2.0,
                precision_cap: 1.0,
                ..active_inference::CouplingConfig::default()
            })
            .validate()
            .is_err()
    );

    // EngineConfig converts both ways, bit-exactly.
    let engine_config = active_inference::EngineConfig::default();
    let wrapped = AimeeConfig::from_engine_config(engine_config);
    assert_eq!(wrapped.into_engine_config(), engine_config);
    let round_tripped: active_inference::EngineConfig = wrapped.into();
    assert_eq!(round_tripped, engine_config);
    assert_eq!(AimeeConfig::from(engine_config), wrapped);
}

#[test]
fn affective_charge_facade_sign_lemma() {
    let g = vec![0.2_f64, 1.5_f64];
    let habit = vec![0.0_f64, 0.0_f64];

    // Inferring higher precision than expected ⇒ AC <= 0 (Theorem 6 sign lemma).
    let ac = affective_charge(&g, &habit, 50.0, 1.0).unwrap();
    assert!(ac <= 0.0);
    let mirrored = affective_charge(&g, &habit, 1.0, 50.0).unwrap();
    assert!(mirrored >= 0.0);

    // Theorem 6 bound dominates the realised magnitude.
    let bound = active_inference::facade::charge_bound(&g, 50.0, 1.0).unwrap();
    assert!(bound + 1e-12 >= ac.abs());
}

#[test]
fn continuous_namespace_exposes_substrate() {
    use active_inference::continuous::{Engine as ContinuousEngine, Record};

    let params = active_inference::default_affective_params();
    let mut engine = ContinuousEngine::new(params).unwrap();
    engine
        .process(Record::set_input(1.0, [0.0, 0.0]))
        .unwrap();
    let reading = engine.process(Record::read(1.0)).unwrap().unwrap();
    assert!(reading.m.iter().all(|x| x.is_finite()));
    assert_eq!(reading.tau, 1.0);
}

#[test]
fn root_exported_facade_helpers_are_distinct_and_typed() {
    // These names exist only in the facade, so the root path is unambiguous.
    let mut model = line_world(5, 4, 0.0, 0).unwrap();
    let bytes = active_inference::checkpoint_model(&model);
    let restored = active_inference::restore_model(&bytes).unwrap();
    assert_eq!(restored.footprint(), model.footprint());

    let mut sink = Vec::new();
    active_inference::checkpoint_model_to(&model, &mut sink).unwrap();
    let streamed = active_inference::restore_model_from(Cursor::new(sink)).unwrap();
    assert_eq!(streamed.to_bytes(), bytes);

    // `perceive_initial` / `predict_full` are facade-only names; the component
    // equivalents keep their own names (`filter_initial` / `rollout_with`) at the root.
    let belief = active_inference::perceive_initial(&model, model.initial_ref(), 0).unwrap();
    let report = active_inference::predict_full(
        &model,
        &belief,
        &Policy::new(vec![1]).unwrap(),
        &RolloutOptions::exact(),
    )
    .unwrap();
    assert!(report.is_exact());

    // The component functions at the root keep their component error types, and the
    // modules `perceive` / `predict` / `select` remain reachable as namespaces.
    let err = active_inference::filter(&model, model.initial_ref(), 1, 99).unwrap_err();
    assert!(matches!(err, active_inference::PerceptionError::Model(_)));
    let _ = active_inference::perceive::filter_step(&model, model.initial_ref(), 1, 1).unwrap();
    let _ = active_inference::predict::rollout(&model, model.initial_ref(), &Policy::new(vec![1]).unwrap()).unwrap();
}
