//! **C4 `ExpectedFreeEnergy`** regression gates (`paper.md` §6 Eq. (3), **Theorem 4**, Eq. (4),
//! §10; Appendix §C, §E, §K; `ENGINEERING.md` §3 C4, §4).
//!
//! - §C: Theorem 4 identity `risk + ambiguity = -pragmatic - epistemic` and the sign
//!   constraints on every policy / horizon step, including diffuse beliefs where the
//!   epistemic term is non-trivial; `G >= 0`.
//! - §E / §K: the paper's published numbers (ambiguity penalty, epistemic foraging,
//!   collapse of epistemic value once the cause is known).
//! - Exactness against an independent dense brute-force reference on random sparse models.
//! - Equivalence (bit-identity) of every C4 path and with the C3 inputs.
//! - Certified objective-error bounds under pruned roll-outs; discount / weight semantics.
//! - Complexity: linear in `N_S` and `H`; `&dyn` / `Arc` + threads; every error path.

use std::f64::consts::LN_2;
use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use active_inference::efe::{
    EfeAccumulator, EfeError, EfeEvaluator, EfeOptions, EfeParts, entropy_continuity_bound,
    evaluate, evaluate_marginal, evaluate_policies, evaluate_policies_parallel, evaluate_policy,
    evaluate_rollout,
};
use active_inference::model::{
    GenerativeModel, Policy, Prob, SparseGenerativeModel, SparseMat, SparseVec, TransitionFactor,
    epistemic_foraging_world, ergodic_chain_world, grid_2d_world, line_world,
};
use active_inference::predict::{PolicyRollout, RolloutOptions, rollout, rollout_with};

const TOL: Prob = 1e-12;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Deterministic 64-bit LCG (no third-party dependencies).
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> Prob {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as Prob) / ((1u64 << 53) as Prob)
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next_f64() * n as Prob) as usize).min(n - 1)
    }
}

/// Random sparse row with `degree` distinct targets in `0..n`, normalised.
fn random_row(rng: &mut Lcg, n: usize, degree: usize) -> Vec<(usize, Prob)> {
    let mut targets: Vec<usize> = Vec::new();
    while targets.len() < degree.min(n) {
        let t = rng.below(n);
        if !targets.contains(&t) {
            targets.push(t);
        }
    }
    let weights: Vec<Prob> = targets.iter().map(|_| 0.05 + rng.next_f64()).collect();
    let z: Prob = weights.iter().sum();
    targets
        .into_iter()
        .zip(weights)
        .map(|(t, w)| (t, w / z))
        .collect()
}

fn random_model(
    rng: &mut Lcg,
    n_s: usize,
    n_o: usize,
    n_u: usize,
    d: usize,
) -> SparseGenerativeModel {
    let a_rows = (0..n_s).map(|_| random_row(rng, n_o, d)).collect();
    let a = SparseMat::new(n_s, n_o, d, a_rows).unwrap();
    let b_rows = (0..n_u)
        .map(|_| (0..n_s).map(|_| random_row(rng, n_s, d)).collect())
        .collect();
    let b = TransitionFactor::from_action_rows(n_s, d, b_rows).unwrap();
    let logits: Vec<Prob> = (0..n_o).map(|_| 6.0 * rng.next_f64() - 3.0).collect();
    SparseGenerativeModel::builder()
        .likelihood_matrix(a)
        .transitions(b)
        .preference_logits(logits)
        .unwrap()
        .initial_distribution(SparseVec::uniform(n_s).unwrap())
        .habit_logits(vec![0.0])
        .build()
        .unwrap()
}

fn random_belief(rng: &mut Lcg, n: usize, support: usize) -> SparseVec {
    SparseVec::from_pairs(n, random_row(rng, n, support)).unwrap()
}

/// Dense reference roll-out (Eq. (2)) from first principles.
fn dense_rollout<M: GenerativeModel>(model: &M, q0: &SparseVec, policy: &Policy) -> Vec<Vec<Prob>> {
    let n = model.n_states();
    let mut q = q0.to_dense();
    let mut out = Vec::new();
    for &u in policy.steps() {
        let b = model.transition(u);
        let mut next = vec![0.0; n];
        for (s, qs) in q.iter().enumerate() {
            for (t, slot) in next.iter_mut().enumerate() {
                *slot += b.prob(s, t) * qs;
            }
        }
        out.push(next.clone());
        q = next;
    }
    out
}

/// Dense reference of Eq. (3) and the *posterior* form of the epistemic term (Theorem 4).
fn dense_parts<M: GenerativeModel>(model: &M, qs: &[Prob]) -> EfeParts {
    let n_o = model.n_observations();
    let a = model.likelihood();
    let logits = model.preference_logits();
    let lse = {
        let m = logits.iter().copied().fold(Prob::NEG_INFINITY, Prob::max);
        m + logits.iter().map(|c| (c - m).exp()).sum::<Prob>().ln()
    };
    let ln_p: Vec<Prob> = logits.iter().map(|c| c - lse).collect();
    let mut qo = vec![0.0; n_o];
    for (s, &q) in qs.iter().enumerate() {
        for (o, slot) in qo.iter_mut().enumerate() {
            *slot += a.prob(s, o) * q;
        }
    }
    let (mut risk, mut prag) = (0.0, 0.0);
    for o in 0..n_o {
        if qo[o] > 0.0 {
            risk += qo[o] * (qo[o] / ln_p[o].exp()).ln();
            prag += qo[o] * ln_p[o];
        }
    }
    let mut amb = 0.0;
    for (s, &q) in qs.iter().enumerate() {
        let h: Prob = (0..n_o)
            .map(|o| a.prob(s, o))
            .filter(|&p| p > 0.0)
            .map(|p| -p * p.ln())
            .sum();
        amb += q * h;
    }
    let mut epi = 0.0;
    for (o, &q_o) in qo.iter().enumerate() {
        if q_o <= 0.0 {
            continue;
        }
        for (s, &q) in qs.iter().enumerate() {
            if q <= 0.0 {
                continue;
            }
            let post = a.prob(s, o) * q / q_o;
            if post > 0.0 {
                epi += q_o * post * (post / q).ln();
            }
        }
    }
    EfeParts {
        risk,
        ambiguity: amb,
        pragmatic: prag,
        epistemic: epi,
        total: risk + amb,
    }
}

fn assert_parts_close(a: &EfeParts, b: &EfeParts, tol: Prob) {
    let pairs = [
        ("risk", a.risk, b.risk),
        ("ambiguity", a.ambiguity, b.ambiguity),
        ("pragmatic", a.pragmatic, b.pragmatic),
        ("epistemic", a.epistemic, b.epistemic),
        ("total", a.total, b.total),
    ];
    for (name, x, y) in pairs {
        let scale = 1.0_f64.max(x.abs()).max(y.abs());
        assert!((x - y).abs() <= tol * scale, "{name}: {x} vs {y}");
    }
}

fn all_policies(n_actions: usize, horizon: usize) -> Vec<Policy> {
    let mut out = vec![Vec::new()];
    for _ in 0..horizon {
        out = out
            .into_iter()
            .flat_map(|p: Vec<usize>| {
                (0..n_actions).map(move |u| {
                    let mut q = p.clone();
                    q.push(u);
                    q
                })
            })
            .collect();
    }
    out.into_iter().map(|s| Policy::new(s).unwrap()).collect()
}

fn audited() -> EfeOptions {
    EfeOptions::exact().with_identity_audit(true)
}

// ---------------------------------------------------------------------------
// §C — Theorem 4 identity and signs
// ---------------------------------------------------------------------------

#[test]
fn section_c_theorem_4_identity_on_every_policy_and_step() {
    let model = line_world(6, 5, 0.15, 0).unwrap();
    for q0 in [
        model.initial_ref().clone(),
        SparseVec::uniform(6).unwrap(),
        SparseVec::from_pairs(6, [(1, 0.3), (2, 0.5), (4, 0.2)]).unwrap(),
    ] {
        for pi in all_policies(2, 2) {
            let r = evaluate_policy(&model, &q0, &pi, &audited()).unwrap();
            for step in &r.steps {
                let p = &step.parts;
                assert!(p.identity_residual() < 1e-12, "{p:?}");
                assert!(step.identity_residual.unwrap() < 1e-12, "{step:?}");
                assert!(p.sum_residual() == 0.0);
                assert!(p.satisfies_sign_constraints(), "{p:?}");
            }
            assert!(r.g >= 0.0);
            assert!(r.parts.satisfies_sign_constraints());
        }
    }
}

#[test]
fn section_c_identity_with_nontrivial_epistemic_term() {
    let mut rng = Lcg(7);
    let model = random_model(&mut rng, 40, 25, 3, 4);
    let mut max_epi: Prob = 0.0;
    for _ in 0..30 {
        let q = random_belief(&mut rng, 40, 6);
        let step = evaluate_marginal(&model, &q).unwrap();
        max_epi = max_epi.max(step.parts.epistemic);
        assert!(step.parts.identity_residual() < 1e-12);
        assert!(step.identity_residual.unwrap() < 1e-12);
        assert!(step.parts.satisfies_sign_constraints());
        // Epistemic value is bounded by both entropies (mutual information).
        assert!(step.parts.epistemic <= step.observation_entropy + TOL);
        assert!(step.parts.epistemic <= q.entropy() + TOL);
    }
    assert!(
        max_epi > 0.1,
        "epistemic term must be exercised, got {max_epi}"
    );
}

#[test]
fn epistemic_value_vanishes_for_point_mass_beliefs() {
    let mut rng = Lcg(11);
    let model = random_model(&mut rng, 20, 10, 2, 3);
    for s in 0..20 {
        let q = SparseVec::point_mass(20, s).unwrap();
        let step = evaluate_marginal(&model, &q).unwrap();
        assert!(step.parts.epistemic < 1e-12);
        assert!((step.parts.ambiguity - model.state_entropies()[s]).abs() < TOL);
    }
}

// ---------------------------------------------------------------------------
// §E / §K — published numbers
// ---------------------------------------------------------------------------

fn two_state_world(a_rows: Vec<Vec<(usize, Prob)>>) -> SparseGenerativeModel {
    let a = SparseMat::new(2, 2, 2, a_rows).unwrap();
    let b = TransitionFactor::from_action_rows(
        2,
        1,
        vec![
            vec![vec![(0, 1.0)], vec![(1, 1.0)]],
            vec![vec![(0, 1.0)], vec![(1, 1.0)]],
        ],
    )
    .unwrap();
    SparseGenerativeModel::builder()
        .likelihood_matrix(a)
        .transitions(b)
        .preference_logits(vec![0.0, 0.0])
        .unwrap()
        .initial_distribution(SparseVec::from_dense(&[0.5, 0.5]).unwrap())
        .habit_logits(vec![0.0])
        .build()
        .unwrap()
}

#[test]
fn section_e_ambiguous_observation_model_has_larger_efe() {
    let informative = two_state_world(vec![vec![(0, 0.95), (1, 0.05)], vec![(0, 0.05), (1, 0.95)]]);
    let ambiguous = two_state_world(vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.5), (1, 0.5)]]);
    let pi = Policy::new(vec![0]).unwrap();
    let g_inf = evaluate_policy(&informative, informative.initial_ref(), &pi, &audited()).unwrap();
    let g_amb = evaluate_policy(&ambiguous, ambiguous.initial_ref(), &pi, &audited()).unwrap();
    assert!((g_inf.g - 0.1985).abs() < 5e-5, "G_inf = {}", g_inf.g);
    // Paper: G_amb = 0.6931 = ln 2 exactly (uniform likelihood, uniform preferences).
    assert!((g_amb.g - LN_2).abs() < TOL, "G_amb = {}", g_amb.g);
    assert!(g_amb.g > g_inf.g + 1e-6);
    assert!(g_amb.parts.ambiguity > g_inf.parts.ambiguity);
}

#[test]
fn section_e_ambiguity_is_monotone_in_observation_noise() {
    let pi = Policy::new(vec![1, 1]).unwrap();
    let mut prev = -1.0;
    for noise in [0.0, 0.05, 0.1, 0.2, 0.4] {
        let model = line_world(10, 9, noise, 3).unwrap();
        let r = evaluate_policy(&model, model.initial_ref(), &pi, &EfeOptions::exact()).unwrap();
        assert!(r.parts.ambiguity > prev, "noise {noise}");
        prev = r.parts.ambiguity;
    }
}

#[test]
fn section_k_epistemic_foraging() {
    let model = epistemic_foraging_world(0.9).unwrap();
    let q0 = model.initial_ref();
    let inf = evaluate_policy(&model, q0, &Policy::new(vec![1]).unwrap(), &audited()).unwrap();
    let amb = evaluate_policy(&model, q0, &Policy::new(vec![0]).unwrap(), &audited()).unwrap();
    assert!((inf.parts.epistemic - 0.3681).abs() < 5e-5);
    assert!(amb.parts.epistemic.abs() < 1e-12);
    assert!((inf.g - 0.3251).abs() < 5e-5);
    assert!((amb.g - LN_2).abs() < TOL); // paper: 0.6931
    assert!(inf.g < amb.g - 1e-3);

    // Once the hidden cause is known, epistemic value vanishes for both modalities.
    let known = SparseVec::point_mass(4, 0).unwrap();
    for u in 0..2 {
        let r =
            evaluate_policy(&model, &known, &Policy::new(vec![u]).unwrap(), &audited()).unwrap();
        assert!(r.parts.epistemic.abs() < 1e-12);
        assert!(r.max_identity_residual().unwrap() < 1e-12);
    }

    // C5-facing view: the batch prefers the informative modality, certifiably.
    let pis = vec![Policy::new(vec![0]).unwrap(), Policy::new(vec![1]).unwrap()];
    let batch = evaluate_policies(&model, q0, &pis, &EfeOptions::exact()).unwrap();
    assert_eq!(batch.argmin().unwrap().0, 1);
    assert!(batch.is_argmin_certified());
    assert_eq!(batch.ranking(), vec![1, 0]);
}

// ---------------------------------------------------------------------------
// Exactness vs dense brute force
// ---------------------------------------------------------------------------

#[test]
fn exact_against_dense_reference_on_random_sparse_models() {
    let mut rng = Lcg(2026);
    for trial in 0..15 {
        let n_s = 5 + rng.below(40);
        let n_o = 2 + rng.below(30);
        let n_u = 1 + rng.below(3);
        let d = 1 + rng.below(4);
        let model = random_model(&mut rng, n_s, n_o, n_u, d);
        let support = 1 + rng.below(n_s.min(6));
        let q0 = random_belief(&mut rng, n_s, support);
        let steps: Vec<usize> = (0..1 + rng.below(4)).map(|_| rng.below(n_u)).collect();
        let pi = Policy::new(steps).unwrap();

        let dense = dense_rollout(&model, &q0, &pi);
        let reference: Vec<EfeParts> = dense.iter().map(|q| dense_parts(&model, q)).collect();
        let report = evaluate_policy(&model, &q0, &pi, &audited()).unwrap();
        for (step, want) in report.steps.iter().zip(&reference) {
            assert_parts_close(&step.parts, want, 1e-11);
        }
        let total: EfeParts = reference.iter().sum();
        assert_parts_close(&report.parts, &total, 1e-11);
        assert!(
            report.max_identity_residual().unwrap() < 1e-11,
            "trial {trial}"
        );
    }
}

// ---------------------------------------------------------------------------
// Equivalence of every path
// ---------------------------------------------------------------------------

#[test]
fn all_evaluation_paths_are_bit_identical() {
    let (_, model) = grid_2d_world(6, 7, (5, 6), (0, 0), 0.1).unwrap();
    let q0 = SparseVec::from_pairs(42, [(0, 0.5), (8, 0.3), (20, 0.2)]).unwrap();
    let pis = all_policies(model.n_actions(), 3);
    let opts = EfeOptions::exact();

    let batch = evaluate_policies(&model, &q0, &pis, &opts).unwrap();
    assert_eq!(batch.len(), pis.len());
    assert_eq!(batch.stats.steps_naive, 3 * pis.len());
    assert!(batch.stats.savings() > 0.2);
    for threads in [0, 1, 2, 7, 1000] {
        let par = evaluate_policies_parallel(&model, &q0, &pis, &opts, threads).unwrap();
        assert_eq!(par.evaluations, batch.evaluations, "threads = {threads}");
    }

    let dyn_model: &dyn GenerativeModel = &model;
    let mut eval = EfeEvaluator::new(dyn_model, opts).unwrap();
    for (i, pi) in pis.iter().enumerate() {
        let single = evaluate_policy(&model, &q0, pi, &opts).unwrap();
        assert_eq!(batch.evaluations[i], single);
        assert_eq!(eval.evaluate_policy(&q0, pi).unwrap(), single);

        // Literal interface over C3 marginals.
        let marginals = rollout(&model, &q0, pi).unwrap();
        assert_eq!(evaluate(&model, &marginals).unwrap(), single.parts);

        // C3 report path.
        let report = rollout_with(&model, &q0, pi, &RolloutOptions::default()).unwrap();
        assert_eq!(evaluate_rollout(&model, &report, &opts).unwrap(), single);

        // Beam-search hook path.
        let mut cursor = eval.root_cursor(&q0).unwrap();
        let mut acc = EfeAccumulator::new();
        for &u in pi.steps() {
            let (c, a) = eval.extend(&cursor, &acc, u).unwrap();
            cursor = c;
            acc = a;
        }
        assert_eq!(acc.g(), single.g);
        assert_eq!(acc.finish(pi.clone()).unwrap(), single);
    }
}

#[test]
fn arc_shared_model_across_threads_is_bit_identical() {
    let model = Arc::new(ergodic_chain_world(200, 0.3, 0.75).unwrap());
    let q0 = SparseVec::uniform(200).unwrap();
    let pis = all_policies(2, 4);
    let reference = evaluate_policies(&*model, &q0, &pis, &EfeOptions::exact()).unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let model = Arc::clone(&model);
            let q0 = q0.clone();
            let pis = pis.clone();
            thread::spawn(move || {
                evaluate_policies(&*model, &q0, &pis, &EfeOptions::exact()).unwrap()
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), reference);
    }
}

// ---------------------------------------------------------------------------
// Options, certified bounds, decision helpers
// ---------------------------------------------------------------------------

#[test]
fn weights_and_discount_semantics() {
    let model = ergodic_chain_world(30, 0.3, 0.7).unwrap();
    let q0 = SparseVec::uniform(30).unwrap();
    let pi = Policy::new(vec![1, 0, 1, 1]).unwrap();
    let canon = evaluate_policy(&model, &q0, &pi, &EfeOptions::exact()).unwrap();
    assert_eq!(canon.g.to_bits(), canon.parts.total.to_bits());

    let risk_only = EfeOptions::exact().with_weights(1.0, 0.0).unwrap();
    let r = evaluate_policy(&model, &q0, &pi, &risk_only).unwrap();
    assert!((r.g - canon.parts.risk).abs() < TOL);

    let amb_only = EfeOptions::exact().with_weights(0.0, 1.0).unwrap();
    let a = evaluate_policy(&model, &q0, &pi, &amb_only).unwrap();
    assert!((a.g - canon.parts.ambiguity).abs() < TOL);

    let lambda = 0.8;
    let disc = EfeOptions::exact().with_discount(lambda).unwrap();
    let d = evaluate_policy(&model, &q0, &pi, &disc).unwrap();
    let want: Prob = canon
        .steps
        .iter()
        .map(|s| lambda.powi(s.tau as i32 - 1) * s.parts.total)
        .sum();
    assert!((d.g - want).abs() < TOL);
    assert_eq!(d.parts, canon.parts, "raw parts are option-independent");
    assert!(!disc.is_canonical());
}

#[test]
fn certified_error_bound_holds_under_pruning() {
    let model = ergodic_chain_world(120, 0.45, 0.55).unwrap();
    let q0 = SparseVec::point_mass(120, 0).unwrap();
    let pis = all_policies(2, 6);
    for eps in [1e-4, 1e-3, 1e-2, 5e-2] {
        for opts in [
            EfeOptions::exact(),
            EfeOptions::exact().with_discount(0.9).unwrap(),
            EfeOptions::exact().with_weights(0.5, 2.0).unwrap(),
        ] {
            let exact = evaluate_policies(&model, &q0, &pis, &opts).unwrap();
            let pruned_opts = opts.with_prune_threshold(eps).unwrap();
            let pruned = evaluate_policies(&model, &q0, &pis, &pruned_opts).unwrap();
            for (e, p) in exact.evaluations.iter().zip(&pruned.evaluations) {
                assert!(e.is_exact());
                assert!(
                    (p.g - e.g).abs() <= p.error_bound + 1e-12,
                    "eps {eps}: |{} - {}| > {}",
                    p.g,
                    e.g,
                    p.error_bound
                );
                assert!(p.lower_bound() <= e.g + 1e-12 && e.g <= p.upper_bound() + 1e-12);
            }
        }
    }
}

#[test]
fn entropy_continuity_bound_dominates_observed_entropy_gaps() {
    let mut rng = Lcg(99);
    for _ in 0..200 {
        let m = 2 + rng.below(12);
        let p: Vec<Prob> = {
            let w: Vec<Prob> = (0..m).map(|_| rng.next_f64() + 1e-3).collect();
            let z: Prob = w.iter().sum();
            w.iter().map(|x| x / z).collect()
        };
        let q: Vec<Prob> = {
            let w: Vec<Prob> = (0..m).map(|_| rng.next_f64() + 1e-3).collect();
            let z: Prob = w.iter().sum();
            w.iter().map(|x| x / z).collect()
        };
        let tv: Prob = 0.5 * p.iter().zip(&q).map(|(a, b)| (a - b).abs()).sum::<Prob>();
        let h = |v: &[Prob]| -> Prob { v.iter().map(|x| -x * x.ln()).sum() };
        let gap = (h(&p) - h(&q)).abs();
        assert!(gap <= entropy_continuity_bound(tv, m).unwrap() + 1e-12);
    }
}

#[test]
fn batch_decision_helpers() {
    let model = line_world(8, 2, 0.1, 0).unwrap();
    let pis = all_policies(2, 2); // (0,0), (0,1), (1,0), (1,1)
    let batch = evaluate_policies(&model, model.initial_ref(), &pis, &EfeOptions::exact()).unwrap();
    let g = batch.g_values();
    assert_eq!(batch.argmin().unwrap().0, 3);
    assert_eq!(batch.best().unwrap().policy.steps(), &[1, 1]);
    let ranking = batch.ranking();
    assert_eq!(ranking[0], 3);
    for w in ranking.windows(2) {
        assert!(g[w[0]] <= g[w[1]]);
    }
    assert!(batch.is_argmin_certified());
    assert!(g.iter().all(|&x| x >= 0.0));
    assert_eq!(batch.parts().len(), 4);
    assert!(batch.error_bounds().iter().all(|&e| e == 0.0));

    // Exact ties (goal unreachable within H) are never certified.
    let far = line_world(8, 7, 0.1, 0).unwrap();
    let pis = vec![
        Policy::new(vec![1, 0]).unwrap(),
        Policy::new(vec![0, 1]).unwrap(),
    ];
    let tie = evaluate_policies(&far, far.initial_ref(), &pis, &EfeOptions::exact()).unwrap();
    assert_eq!(tie.g_values()[0], tie.g_values()[1]);
    assert!(!tie.is_argmin_certified());
    assert_eq!(
        tie.argmin().unwrap().0,
        0,
        "ties resolve to the lowest index"
    );
}

// ---------------------------------------------------------------------------
// Complexity (Theorem 4 / §10): linear in N_S and H
// ---------------------------------------------------------------------------

fn best_time<F: FnMut()>(mut f: F) -> Duration {
    (0..5)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .min()
        .unwrap()
}

#[test]
fn cost_is_linear_in_state_space_and_horizon() {
    let pis = all_policies(2, 3);
    let time_for = |n: usize| {
        let model = ergodic_chain_world(n, 0.3, 0.7).unwrap();
        let q0 = SparseVec::uniform(n).unwrap();
        best_time(|| {
            black_box(evaluate_policies(&model, &q0, &pis, &EfeOptions::exact()).unwrap());
        })
    };
    let small = time_for(1_000);
    let large = time_for(16_000);
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-9);
    // 16x the states; quadratic would be ~256x.
    assert!(ratio < 64.0, "N_S scaling ratio {ratio}");

    let model = ergodic_chain_world(4_000, 0.3, 0.7).unwrap();
    let q0 = SparseVec::uniform(4_000).unwrap();
    let h_time = |h: usize| {
        let pi = Policy::new(vec![1; h]).unwrap();
        best_time(|| {
            black_box(evaluate_policy(&model, &q0, &pi, &EfeOptions::exact()).unwrap());
        })
    };
    let ratio_h = h_time(16).as_secs_f64() / h_time(2).as_secs_f64().max(1e-9);
    assert!(ratio_h < 32.0, "H scaling ratio {ratio_h}");
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn every_error_path_is_typed() {
    let model = line_world(5, 4, 0.1, 0).unwrap();
    let q0 = model.initial_ref();
    let opts = EfeOptions::exact();

    assert_eq!(evaluate(&model, &[]), Err(EfeError::EmptyHorizon));
    let wrong = SparseVec::uniform(3).unwrap();
    assert_eq!(
        evaluate(&model, std::slice::from_ref(&wrong)),
        Err(EfeError::DimensionMismatch {
            tau: 1,
            expected: 5,
            actual: 3
        })
    );
    assert!(matches!(
        evaluate_marginal(&model, &wrong),
        Err(EfeError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        evaluate_policy(&model, &wrong, &Policy::new(vec![0]).unwrap(), &opts),
        Err(EfeError::Prediction(_))
    ));
    assert!(matches!(
        evaluate_policies(&model, q0, &[Policy::new(vec![0, 9]).unwrap()], &opts),
        Err(EfeError::Model(_))
    ));
    assert_eq!(
        evaluate_policies(&model, q0, &[], &opts),
        Err(EfeError::EmptyPolicySet)
    );
    assert_eq!(
        evaluate_policies_parallel(&model, q0, &[], &opts, 4),
        Err(EfeError::EmptyPolicySet)
    );

    // Options.
    for bad in [0.0, -0.5, 1.0001, Prob::NAN, Prob::INFINITY] {
        assert!(matches!(
            EfeOptions::exact().with_discount(bad),
            Err(EfeError::InvalidOption {
                name: "discount",
                ..
            })
        ));
    }
    assert!(EfeOptions::exact().with_weights(-0.1, 1.0).is_err());
    assert!(EfeOptions::exact().with_weights(1.0, Prob::NAN).is_err());
    assert!(EfeOptions::exact().with_prune_threshold(-0.1).is_err());
    assert!(EfeOptions::exact().with_prune_threshold(1.0).is_err());

    // Malformed C3 report.
    let pi = Policy::new(vec![1, 1]).unwrap();
    let mut report: PolicyRollout =
        rollout_with(&model, q0, &pi, &RolloutOptions::default()).unwrap();
    report.tv_bounds.pop();
    assert_eq!(
        evaluate_rollout(&model, &report, &opts),
        Err(EfeError::MalformedRollout {
            states: 2,
            bounds: 1
        })
    );

    // Accumulator / extend misuse.
    let mut eval = EfeEvaluator::new(&model, opts).unwrap();
    let root = eval.root_cursor(q0).unwrap();
    let (child, acc) = eval.extend(&root, &EfeAccumulator::new(), 1).unwrap();
    assert!(matches!(
        eval.extend(&root, &acc, 1),
        Err(EfeError::StepOutOfOrder {
            expected: 0,
            actual: 1
        })
    ));
    assert!(matches!(
        eval.extend(&child, &acc, 5),
        Err(EfeError::Prediction(_))
    ));
    assert!(matches!(
        acc.clone().finish(pi.clone()),
        Err(EfeError::StepOutOfOrder {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        eval.step(1, q0, Prob::NAN),
        Err(EfeError::InvalidOption { .. })
    ));

    // Display / source.
    let err = EfeError::DimensionMismatch {
        tau: 2,
        expected: 5,
        actual: 3,
    };
    assert!(err.to_string().contains("tau = 2"));
    let wrapped = evaluate_policy(&model, &wrong, &pi, &opts).unwrap_err();
    assert!(std::error::Error::source(&wrapped).is_some());
    assert!(!EfeError::WorkerPanicked.to_string().is_empty());
}
