//! **C3 `Prediction`** regression gates (`paper.md` §5 Eq. (2), **Theorem 3**, §10;
//! `ENGINEERING.md` §3 C3, §4).
//!
//! - Eq. (2) exactness against brute-force state-path enumeration and an independent
//!   dense port of `verify/verify_engine.py` `roll_forward`.
//! - Theorem 3 observation clause against dense $A^\top q$; simplex invariants.
//! - Equivalence of every C3 path (literal interface, full report, fold, iterator,
//!   cursor, batch, parallel batch) and consistency with C1 / C2.
//! - Theorem 3 complexity: linear in $N_S$ and in $H$.
//! - Certified pruning, `&dyn` / `Arc` + threads bit-identity, error paths.

use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use active_inference::model::{
    GenerativeModel, Policy, Prob, SparseGenerativeModel, SparseMat, SparseVec, TransitionFactor,
    epistemic_foraging_world, ergodic_chain_world, line_world,
};
use active_inference::perceive::predict_step;
use active_inference::predict::{
    PredictionError, RolloutCursor, RolloutOptions, predict_observation, predict_observations,
    rollout, rollout_batch, rollout_batch_parallel, rollout_fold, rollout_iter, rollout_with,
};

const TOL: Prob = 1e-12;

/// Small fully stochastic 3-state, 2-action, 2-observation model.
fn small_model() -> SparseGenerativeModel {
    let a = SparseMat::new(
        3,
        2,
        2,
        vec![
            vec![(0, 0.9), (1, 0.1)],
            vec![(0, 0.2), (1, 0.8)],
            vec![(0, 0.5), (1, 0.5)],
        ],
    )
    .unwrap();
    let b = TransitionFactor::from_action_rows(
        3,
        3,
        vec![
            vec![
                vec![(0, 0.7), (1, 0.3)],
                vec![(1, 0.6), (2, 0.4)],
                vec![(0, 0.1), (2, 0.9)],
            ],
            vec![
                vec![(1, 0.5), (2, 0.5)],
                vec![(0, 0.25), (1, 0.25), (2, 0.5)],
                vec![(2, 1.0)],
            ],
        ],
    )
    .unwrap();
    SparseGenerativeModel::builder()
        .likelihood_matrix(a)
        .transitions(b)
        .preference_logits(vec![1.0, 0.0])
        .unwrap()
        .initial_distribution(SparseVec::from_dense(&[0.5, 0.3, 0.2]).unwrap())
        .habit_logits(vec![0.0])
        .build()
        .unwrap()
}

fn dense_b<M: GenerativeModel>(model: &M, u: usize) -> Vec<Vec<Prob>> {
    let n = model.n_states();
    let mut m = vec![vec![0.0; n]; n];
    for (s, row) in model.transition(u).rows().iter().enumerate() {
        for &(t, p) in row {
            m[s][t] = p;
        }
    }
    m
}

/// Brute force: q_τ(s) = Σ over every path s_0..s_τ of q_0(s_0) Π_k B_{a_k}(s_{k-1}, s_k).
fn brute_force_marginal<M: GenerativeModel>(model: &M, q0: &[Prob], steps: &[usize]) -> Vec<Prob> {
    let n = model.n_states();
    let bs: Vec<_> = (0..model.n_actions()).map(|u| dense_b(model, u)).collect();
    let mut out = vec![0.0; n];
    let paths = n.pow(steps.len() as u32 + 1);
    for code in 0..paths {
        let mut path = Vec::with_capacity(steps.len() + 1);
        let mut c = code;
        for _ in 0..=steps.len() {
            path.push(c % n);
            c /= n;
        }
        let mut w = q0[path[0]];
        for (k, &u) in steps.iter().enumerate() {
            w *= bs[u][path[k]][path[k + 1]];
        }
        out[path[steps.len()]] += w;
    }
    out
}

/// Dense port of `verify_engine.py` `roll_forward` (state loop over all s, skip q[s] = 0).
fn roll_forward_reference<M: GenerativeModel>(
    model: &M,
    q0: &[Prob],
    steps: &[usize],
) -> Vec<Vec<Prob>> {
    let mut marginals = Vec::new();
    let mut q = q0.to_vec();
    for &u in steps {
        let mut qp = vec![0.0; model.n_states()];
        for (s, &qs) in q.iter().enumerate() {
            if qs == 0.0 {
                continue;
            }
            for &(sp, p) in model.transition(u).row(s) {
                qp[sp] += p * qs;
            }
        }
        marginals.push(qp.clone());
        q = qp;
    }
    marginals
}

fn assert_dense_close(a: &SparseVec, b: &[Prob]) {
    let d = a.to_dense();
    assert_eq!(d.len(), b.len());
    for (x, y) in d.iter().zip(b) {
        assert!((x - y).abs() < TOL, "{x} vs {y}");
    }
}

fn assert_simplex(q: &SparseVec, dim: usize) {
    assert_eq!(q.dimension(), dim);
    assert!(q.mass().iter().all(|&m| m.is_finite() && m > 0.0));
    assert!(q.support().windows(2).all(|w| w[0] < w[1]));
    let total: Prob = q.mass().iter().sum();
    assert!((total - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// 3.1 Eq. (2) exactness
// ---------------------------------------------------------------------------

#[test]
fn eq2_matches_brute_force_path_enumeration() {
    let model = small_model();
    let q0 = model.initial();
    for steps in [
        vec![0],
        vec![1],
        vec![0, 1],
        vec![1, 1, 0],
        vec![0, 0, 1, 1],
        vec![1, 0, 1, 0, 0],
    ] {
        let pi = Policy::new(steps.clone()).unwrap();
        let ms = rollout(&model, &q0, &pi).unwrap();
        assert_eq!(ms.len(), steps.len());
        for tau in 1..=steps.len() {
            let bf = brute_force_marginal(&model, &q0.to_dense(), &steps[..tau]);
            assert_dense_close(&ms[tau - 1], &bf);
        }
    }
}

#[test]
fn eq2_matches_verify_engine_roll_forward() {
    let model = ergodic_chain_world(25, 0.35, 0.8).unwrap();
    let q0 = SparseVec::from_pairs(25, vec![(0, 0.2), (7, 0.5), (19, 0.3)]).unwrap();
    let steps = vec![1, 1, 0, 1, 0, 0, 1, 1];
    let pi = Policy::new(steps.clone()).unwrap();
    let ms = rollout(&model, &q0, &pi).unwrap();
    let reference = roll_forward_reference(&model, &q0.to_dense(), &steps);
    for (m, r) in ms.iter().zip(&reference) {
        assert_dense_close(m, r);
    }
}

#[test]
fn chapman_kolmogorov_composition() {
    let model = ergodic_chain_world(30, 0.4, 0.9).unwrap();
    let q0 = SparseVec::uniform(30).unwrap();
    let full = Policy::new(vec![1, 0, 1, 1, 0, 1]).unwrap();
    let head = Policy::new(vec![1, 0, 1]).unwrap();
    let tail = Policy::new(vec![1, 0, 1]).unwrap();
    let ms_full = rollout(&model, &q0, &full).unwrap();
    let ms_head = rollout(&model, &q0, &head).unwrap();
    let ms_tail = rollout(&model, &ms_head[2], &tail).unwrap();
    for k in 0..3 {
        assert_eq!(ms_full[k], ms_head[k]);
        let tv = ms_full[3 + k].total_variation(&ms_tail[k]).unwrap();
        assert!(tv < TOL);
    }
}

// ---------------------------------------------------------------------------
// 3.2 Theorem 3 observation clause + simplex invariants
// ---------------------------------------------------------------------------

#[test]
fn theorem3_observation_predictions_match_dense() {
    let model = small_model();
    let pi = Policy::new(vec![0, 1, 1]).unwrap();
    let report = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::exact()).unwrap();
    let obs = report.observations.as_ref().unwrap();
    assert_eq!(obs.len(), 3);
    for (q_s, q_o) in report.states.iter().zip(obs) {
        let mut dense = vec![0.0; model.n_observations()];
        for (s, row) in model.likelihood().rows().iter().enumerate() {
            for &(o, p) in row {
                dense[o] += p * q_s.prob(s);
            }
        }
        assert_dense_close(q_o, &dense);
        assert_simplex(q_s, model.n_states());
        assert_simplex(q_o, model.n_observations());
    }
    assert_eq!(
        predict_observations(&model, &report.states).unwrap(),
        obs.clone()
    );
    assert_eq!(
        &predict_observation(&model, &report.states[0]).unwrap(),
        report.observation(1).unwrap()
    );
}

#[test]
fn report_accessors_are_consistent() {
    let model = line_world(12, 11, 0.1, 0).unwrap();
    let pi = Policy::new(vec![1, 1, 1, 1]).unwrap();
    let r = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::default()).unwrap();
    assert_eq!(r.horizon(), 4);
    assert!(r.state(0).is_none() && r.state(5).is_none());
    assert_eq!(r.state(4), r.terminal_state());
    assert_eq!(r.terminal_state().unwrap().argmax(), (4, 1.0));
    assert_eq!(r.support_sizes(), vec![1, 1, 1, 1]);
    assert!(r.state_entropies().iter().all(|&h| h.abs() < TOL));
    assert!(r.is_exact() && r.tv_bounds.iter().all(|&b| b == 0.0));

    let states_only = RolloutOptions::states_only();
    let r2 = rollout_with(&model, model.initial_ref(), &pi, &states_only).unwrap();
    assert!(r2.observations.is_none() && r2.observation(1).is_none());
    assert_eq!(r2.states, r.states);
}

// ---------------------------------------------------------------------------
// 3.3 Path equivalence and C1 / C2 consistency
// ---------------------------------------------------------------------------

#[test]
fn every_c3_path_is_bit_identical() {
    let model = ergodic_chain_world(40, 0.3, 0.85).unwrap();
    let q0 = SparseVec::from_pairs(40, vec![(3, 0.6), (20, 0.4)]).unwrap();
    let pi = Policy::new(vec![1, 1, 0, 1, 0, 1, 1]).unwrap();

    let literal = rollout(&model, &q0, &pi).unwrap();
    let c1 = model.factor_b().rollout(&q0, &pi).unwrap();
    assert_eq!(literal, c1, "C3 must agree with the C1 substrate roll-out");

    let report = rollout_with(&model, &q0, &pi, &RolloutOptions::states_only()).unwrap();
    assert_eq!(report.states, literal);

    let folded = rollout_fold(&model, &q0, &pi, Vec::new(), |mut acc, tau, q| {
        assert_eq!(tau, acc.len() + 1);
        acc.push(q.clone());
        Ok(acc)
    })
    .unwrap();
    assert_eq!(folded, literal);

    let iter = rollout_iter(&model, &q0, &pi).unwrap();
    assert_eq!(iter.len(), 7);
    let streamed: Vec<SparseVec> = iter.map(|r| r.unwrap().1).collect();
    assert_eq!(streamed, literal);

    let mut cursor = RolloutCursor::new(&model, q0.clone()).unwrap();
    for &u in pi.steps() {
        cursor.advance(&model, u).unwrap();
    }
    assert_eq!(cursor.belief(), &literal[6]);
    assert_eq!(cursor.to_policy().unwrap(), pi);
}

#[test]
fn c2_prediction_stage_equals_one_step_rollout() {
    let model = small_model();
    let q = SparseVec::from_dense(&[0.1, 0.6, 0.3]).unwrap();
    for u in 0..model.n_actions() {
        let c2 = predict_step(&model, &q, u).unwrap();
        let c3 = rollout(&model, &q, &Policy::new(vec![u]).unwrap()).unwrap();
        assert_eq!(c2, c3[0]);
    }
}

#[test]
fn cursor_tree_matches_exhaustive_batch() {
    // Enumerate all N_U^H policies two ways: cursor branching (beam-search hook) and
    // shared-prefix batch; marginals must be bit-identical.
    let model = small_model();
    let h = 4;
    let mut frontier = vec![RolloutCursor::new(&model, model.initial()).unwrap()];
    for _ in 0..h {
        frontier = frontier
            .iter()
            .flat_map(|c| c.children(&model).unwrap())
            .collect();
    }
    assert_eq!(frontier.len(), 16);
    let policies: Vec<Policy> = frontier.iter().map(|c| c.to_policy().unwrap()).collect();
    let batch = rollout_batch(
        &model,
        model.initial_ref(),
        &policies,
        &RolloutOptions::states_only(),
    )
    .unwrap();
    for (c, r) in frontier.iter().zip(&batch.rollouts) {
        assert_eq!(c.belief(), r.terminal_state().unwrap());
    }
    // Trie of a full binary tree of depth 4: 2 + 4 + 8 + 16 = 30 distinct prefixes.
    assert_eq!(batch.stats.transitions_naive, 64);
    assert_eq!(batch.stats.transitions_computed, 30);
    assert!(batch.stats.savings() > 0.5);
}

#[test]
fn batch_preserves_input_order_and_handles_duplicates() {
    let model = line_world(10, 9, 0.0, 5).unwrap();
    let policies: Vec<Policy> = [vec![1, 1], vec![0], vec![1, 1], vec![0, 0, 0]]
        .into_iter()
        .map(|s| Policy::new(s).unwrap())
        .collect();
    let batch = rollout_batch(
        &model,
        model.initial_ref(),
        &policies,
        &RolloutOptions::default(),
    )
    .unwrap();
    let terminal: Vec<usize> = batch
        .rollouts
        .iter()
        .map(|r| r.terminal_state().unwrap().argmax().0)
        .collect();
    assert_eq!(terminal, vec![7, 4, 7, 2]);
    for (p, r) in policies.iter().zip(&batch.rollouts) {
        assert_eq!(&r.policy, p);
    }
    // Sorted: [0], [0,0,0], [1,1], [1,1] -> 1 + 2 + 2 + 0 computed.
    assert_eq!(batch.stats.transitions_computed, 5);
}

// ---------------------------------------------------------------------------
// 3.4 Theorem 3 complexity
// ---------------------------------------------------------------------------

fn best_of<F: FnMut()>(reps: usize, mut f: F) -> Duration {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .min()
        .unwrap()
}

#[test]
fn theorem3_linear_scaling_in_states() {
    // Uniform q0 on a degree-3 ergodic chain keeps every marginal fully supported, so
    // each step does Θ(N_S d_B) work. 16× more states must cost far below 256×.
    let h = 3;
    let pi = Policy::new(vec![1; h]).unwrap();
    let time_for = |n: usize| {
        let model = ergodic_chain_world(n, 0.3, 0.8).unwrap();
        let q0 = SparseVec::uniform(n).unwrap();
        let reps_inner = 20;
        best_of(5, || {
            for _ in 0..reps_inner {
                black_box(rollout(black_box(&model), black_box(&q0), black_box(&pi)).unwrap());
            }
        })
    };
    let small = time_for(50);
    let large = time_for(800);
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-9);
    assert!(
        ratio < 64.0,
        "N_S 50 -> 800 ratio {ratio:.1} (quadratic ≈ 256)"
    );
}

#[test]
fn theorem3_linear_scaling_in_horizon() {
    let model = ergodic_chain_world(400, 0.3, 0.8).unwrap();
    let q0 = SparseVec::uniform(400).unwrap();
    let time_for = |h: usize| {
        let pi = Policy::new(vec![1; h]).unwrap();
        best_of(5, || {
            for _ in 0..10 {
                black_box(rollout(black_box(&model), black_box(&q0), black_box(&pi)).unwrap());
            }
        })
    };
    let short = time_for(4);
    let long = time_for(32);
    let ratio = long.as_secs_f64() / short.as_secs_f64().max(1e-9);
    assert!(
        ratio < 32.0,
        "H 4 -> 32 ratio {ratio:.1} (linear ≈ 8, quadratic ≈ 64)"
    );
}

#[test]
fn localized_beliefs_stay_sparse() {
    // Output-sensitive cost: a point mass on a degree-1 line world never grows support.
    let model = line_world(100_000, 99_999, 0.1, 0).unwrap();
    let pi = Policy::new(vec![1; 50]).unwrap();
    let r = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::default()).unwrap();
    assert!(r.support_sizes().iter().all(|&k| k == 1));
    assert_eq!(r.terminal_state().unwrap().argmax(), (50, 1.0));
    assert!(r.observation(50).unwrap().nnz() <= 3);
}

// ---------------------------------------------------------------------------
// 3.5 Certified pruning, production integration, errors
// ---------------------------------------------------------------------------

#[test]
fn certified_pruning_bounds_hold_on_diffusive_world() {
    let n = 200;
    let model = ergodic_chain_world(n, 0.5, 0.9).unwrap();
    let q0 = SparseVec::point_mass(n, 0).unwrap();
    let pi = Policy::new(vec![1; 40]).unwrap();
    let exact = rollout_with(&model, &q0, &pi, &RolloutOptions::exact()).unwrap();
    for eps in [1e-6, 1e-4, 1e-2] {
        let opts = RolloutOptions::exact().with_prune_threshold(eps).unwrap();
        let approx = rollout_with(&model, &q0, &pi, &opts).unwrap();
        let exact_obs = exact.observations.as_ref().unwrap();
        let approx_obs = approx.observations.as_ref().unwrap();
        for tau in 0..40 {
            let bound = approx.tv_bounds[tau];
            let tv_s = approx.states[tau]
                .total_variation(&exact.states[tau])
                .unwrap();
            let tv_o = approx_obs[tau].total_variation(&exact_obs[tau]).unwrap();
            assert!(tv_s <= bound + TOL, "eps {eps} tau {tau}: {tv_s} > {bound}");
            assert!(tv_o <= bound + TOL, "eps {eps} tau {tau}: {tv_o} > {bound}");
            assert!(approx.states[tau].nnz() <= exact.states[tau].nnz());
            assert_simplex(&approx.states[tau], n);
            if tau > 0 {
                assert!(approx.tv_bounds[tau] >= approx.tv_bounds[tau - 1]);
            }
        }
        assert!(approx.terminal_state().unwrap().nnz() < exact.terminal_state().unwrap().nnz());
    }

    // Cursor and batch apply the same pruning and report the same certificate.
    let opts = RolloutOptions::states_only()
        .with_prune_threshold(1e-3)
        .unwrap();
    let reference = rollout_with(&model, &q0, &pi, &opts).unwrap();
    let mut cursor = RolloutCursor::with_prune_threshold(&model, q0.clone(), 1e-3).unwrap();
    for &u in pi.steps() {
        cursor.advance(&model, u).unwrap();
    }
    assert_eq!(cursor.belief(), reference.terminal_state().unwrap());
    assert_eq!(cursor.certified_tv_bound(), reference.certified_tv_bound());
    let batch = rollout_batch(&model, &q0, std::slice::from_ref(&pi), &opts).unwrap();
    assert_eq!(batch.rollouts[0], reference);
}

#[test]
fn dyn_and_arc_threads_are_bit_identical() {
    let model = Arc::new(ergodic_chain_world(120, 0.3, 0.8).unwrap());
    let q0 = SparseVec::uniform(120).unwrap();
    let policies: Vec<Policy> = (0..32u32)
        .map(|code| Policy::new((0..5).map(|k| ((code >> k) & 1) as usize).collect()).unwrap())
        .collect();
    let opts = RolloutOptions::default();

    let dyn_model: &(dyn GenerativeModel + Sync) = model.as_ref();
    let sequential = rollout_batch(dyn_model, &q0, &policies, &opts).unwrap();
    for threads in [0, 1, 2, 7, 64] {
        let par = rollout_batch_parallel(dyn_model, &q0, &policies, &opts, threads).unwrap();
        assert_eq!(par.rollouts, sequential.rollouts, "threads = {threads}");
        assert_eq!(par.stats.policies, 32);
        assert_eq!(par.stats.transitions_naive, 160);
    }

    let handles: Vec<_> = (0..4)
        .map(|w| {
            let model = Arc::clone(&model);
            let q0 = q0.clone();
            let policies = policies.clone();
            thread::spawn(move || {
                policies
                    .iter()
                    .skip(w)
                    .step_by(4)
                    .map(|pi| rollout_with(model.as_ref(), &q0, pi, &RolloutOptions::default()))
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap()
            })
        })
        .collect();
    for (w, h) in handles.into_iter().enumerate() {
        for (k, r) in h.join().unwrap().into_iter().enumerate() {
            assert_eq!(r, sequential.rollouts[w + 4 * k]);
        }
    }
}

#[test]
fn line_world_rollout_drives_toward_goal_preference() {
    // §J setting: rolling "right" from the start concentrates predicted observations on
    // the goal, so the preferred observation's predicted probability is monotone in τ.
    let model = line_world(6, 5, 0.0, 0).unwrap();
    let pi = Policy::new(vec![1; 7]).unwrap();
    let r = rollout_with(&model, model.initial_ref(), &pi, &RolloutOptions::default()).unwrap();
    let goal_prob: Vec<Prob> = (1..=7)
        .map(|tau| r.observation(tau).unwrap().prob(5))
        .collect();
    assert!(goal_prob.windows(2).all(|w| w[1] >= w[0]));
    assert_eq!(goal_prob[4], 1.0);
    let positions: Vec<usize> = r.states.iter().map(|q| q.argmax().0).collect();
    assert_eq!(positions, vec![1, 2, 3, 4, 5, 5, 5]);
}

#[test]
fn epistemic_world_rollout_preserves_hidden_cause() {
    // §K setting: actions only switch modality, so the hidden-cause marginal of q_0 is
    // invariant under every roll-out.
    let model = epistemic_foraging_world(0.9).unwrap();
    let q0 = SparseVec::from_dense(&[0.3, 0.2, 0.1, 0.4]).unwrap();
    let h0 = |q: &SparseVec| q.prob(0) + q.prob(2);
    for steps in [vec![0], vec![1], vec![0, 1, 0], vec![1, 1, 0, 1]] {
        let pi = Policy::new(steps).unwrap();
        for q in rollout(&model, &q0, &pi).unwrap() {
            assert!((h0(&q) - h0(&q0)).abs() < TOL);
        }
    }
}

#[test]
fn errors_are_algebraic_and_never_panic() {
    let model = small_model();
    let wrong_dim = SparseVec::uniform(4).unwrap();
    let pi = Policy::new(vec![0]).unwrap();
    let bad_action = Policy::new(vec![0, 2]).unwrap();
    let empty = Policy { steps: Vec::new() };
    let opts = RolloutOptions::default();

    assert!(matches!(
        rollout(&model, &wrong_dim, &pi),
        Err(PredictionError::Model(_))
    ));
    assert!(matches!(
        rollout(&model, model.initial_ref(), &bad_action),
        Err(PredictionError::Model(_))
    ));
    assert!(matches!(
        rollout(&model, model.initial_ref(), &empty),
        Err(PredictionError::Model(_))
    ));
    assert!(rollout_with(&model, &wrong_dim, &pi, &opts).is_err());
    assert!(rollout_iter(&model, model.initial_ref(), &bad_action).is_err());
    assert!(rollout_fold(&model, model.initial_ref(), &empty, (), |a, _, _| Ok(a)).is_err());
    assert!(predict_observation(&model, &wrong_dim).is_err());
    assert_eq!(
        rollout_batch(&model, model.initial_ref(), &[], &opts),
        Err(PredictionError::EmptyPolicySet)
    );
    assert_eq!(
        rollout_batch_parallel(&model, model.initial_ref(), &[], &opts, 4),
        Err(PredictionError::EmptyPolicySet)
    );
    assert!(
        rollout_batch(
            &model,
            model.initial_ref(),
            &[pi.clone(), bad_action.clone()],
            &opts
        )
        .is_err()
    );
    for eps in [-0.1, 1.0, Prob::INFINITY, Prob::NAN] {
        assert!(matches!(
            RolloutOptions::exact().with_prune_threshold(eps),
            Err(PredictionError::InvalidPruneThreshold { .. })
        ));
        assert!(RolloutCursor::with_prune_threshold(&model, model.initial(), eps).is_err());
    }
    assert!(RolloutCursor::new(&model, wrong_dim).is_err());

    // Fold short-circuits on the callback's error.
    let mut calls = 0;
    let res = rollout_fold(
        &model,
        model.initial_ref(),
        &Policy::new(vec![0, 0, 0]).unwrap(),
        (),
        |_, tau, _| {
            calls += 1;
            if tau == 2 {
                Err(PredictionError::EmptyPolicySet)
            } else {
                Ok(())
            }
        },
    );
    assert_eq!(res, Err(PredictionError::EmptyPolicySet));
    assert_eq!(calls, 2);

    // Display + Error::source are wired.
    let err = rollout(&model, &SparseVec::uniform(9).unwrap(), &pi).unwrap_err();
    assert!(err.to_string().starts_with("prediction:"));
    assert!(std::error::Error::source(&err).is_some());
}
