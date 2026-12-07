//! **C8 `CandidateGenerator`** regression gates (`ENGINEERING.md` §3 C8, §4; `paper.md` §7
//! complexity note, §10 **Theorem 9**, §11 Algorithm 1 step 2; Appendix §H, §J).
//!
//! - Bound: $|\Pi| \le K$ at every depth, policies of length $H$, distinct and valid.
//! - Exhaustive regime ($K \ge N_U^H$): $\Pi = \mathcal{U}^H$, sorted, certified.
//! - Brute-force cross-checks on random stochastic models: C4 bit-identity of the returned
//!   evaluations, Beam Optimality Certificate soundness, always-valid suboptimality bound,
//!   branch-and-bound refinement recovering the global argmin, pruned-roll-out soundness.
//! - Gibbs score = C5 posterior ranking; habit logits = C5 factorised habits.
//! - First-action quota, exact merging soundness, warm start, thread determinism.
//! - §H: work independent of $N_S$ and sub-quadratic wall time; §J: closed loop to the goal.

use std::time::{Duration, Instant};

use active_inference::candidates::{
    BeamConfig, CandidateError, CandidateGenerator, CandidateSet, ScoreMode, candidates,
    generate_candidates, shift_policies,
};
use active_inference::efe::{EfeEvaluator, EfeOptions};
use active_inference::engine::enumerate_policies;
use active_inference::model::{
    GenerativeModel, Policy, Prob, SparseGenerativeModel, SparseMat, SparseVec, TransitionFactor,
    ergodic_chain_world, grid_2d_world, line_world,
};
use active_inference::perceive::{filter, filter_initial};
use active_inference::select::PolicySelector;

const TOL: Prob = 1e-9;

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
    action_habits: Option<Vec<Prob>>,
) -> SparseGenerativeModel {
    let a_rows = (0..n_s).map(|_| random_row(rng, n_o, d)).collect();
    let a = SparseMat::new(n_s, n_o, d, a_rows).unwrap();
    let b_rows = (0..n_u)
        .map(|_| (0..n_s).map(|_| random_row(rng, n_s, d)).collect())
        .collect();
    let b = TransitionFactor::from_action_rows(n_s, d, b_rows).unwrap();
    let logits: Vec<Prob> = (0..n_o).map(|_| 6.0 * rng.next_f64() - 3.0).collect();
    let mut builder = SparseGenerativeModel::builder()
        .likelihood_matrix(a)
        .transitions(b)
        .preference_logits(logits)
        .unwrap()
        .initial_distribution(SparseVec::uniform(n_s).unwrap())
        .habit_logits(vec![0.0]);
    if let Some(h) = action_habits {
        builder = builder.action_habit_logits(h);
    }
    builder.build().unwrap()
}

fn random_belief(rng: &mut Lcg, n: usize, support: usize) -> SparseVec {
    SparseVec::from_pairs(n, random_row(rng, n, support)).unwrap()
}

/// Exact $G$ of every policy in $\mathcal{U}^H$ (brute force, C4 reference path).
fn brute_force<M: GenerativeModel>(
    model: &M,
    q0: &SparseVec,
    horizon: usize,
    options: EfeOptions,
) -> Vec<(Policy, Prob)> {
    let mut ev = EfeEvaluator::new(model, options).unwrap();
    enumerate_policies(model.n_actions(), horizon)
        .into_iter()
        .map(|p| {
            let g = ev.evaluate_policy(q0, &p).unwrap().g;
            (p, g)
        })
        .collect()
}

fn gibbs_energy<M: GenerativeModel>(model: &M, policy: &Policy, g: Prob, gamma: Prob) -> Prob {
    let h = model.action_habit_log_probs();
    gamma * g - policy.steps().iter().map(|&u| h[u]).sum::<Prob>()
}

fn assert_shape(set: &CandidateSet, n_actions: usize, horizon: usize, beam: usize) {
    assert!(!set.is_empty());
    assert!(set.len() <= beam, "|Π| = {} > K = {beam}", set.len());
    assert!(set.stats.max_layer_width <= beam);
    assert_eq!(set.stats.depth, horizon);
    assert_eq!(set.evaluations.len(), set.len());
    assert_eq!(set.scores.len(), set.len());
    assert_eq!(set.habit_logits.len(), set.len());
    for (i, p) in set.policies.iter().enumerate() {
        assert_eq!(p.horizon(), horizon);
        p.validate(n_actions).unwrap();
        assert_eq!(&set.evaluations.evaluations[i].policy, p);
        for q in &set.policies[i + 1..] {
            assert_ne!(p, q, "duplicate policy in Π");
        }
    }
    for w in set.scores.windows(2) {
        assert!(w[0] <= w[1], "scores not ascending");
    }
    // Work bound: at most K parents x N_U children per layer.
    assert!(set.stats.children_evaluated <= beam * n_actions * horizon);
}

// ---------------------------------------------------------------------------
// Bound and shape
// ---------------------------------------------------------------------------

#[test]
fn candidate_set_is_capped_by_beam_width_on_every_preset() {
    let line = line_world(30, 29, 0.15, 0).unwrap();
    let (_, grid) = grid_2d_world(5, 5, (4, 4), (0, 0), 0.1).unwrap();
    let ring = ergodic_chain_world(20, 0.3, 0.8).unwrap();
    let models: Vec<&dyn GenerativeModel> = vec![&line, &grid, &ring];
    for model in models {
        let q0 = model.initial();
        let n_u = model.n_actions();
        for horizon in [1, 2, 4] {
            for beam in [1, 2, 3, 8, 40] {
                let set = generate_candidates(model, &q0, BeamConfig::new(horizon, beam).unwrap())
                    .unwrap();
                assert_shape(&set, n_u, horizon, beam);
                let full = n_u.pow(horizon as u32);
                assert_eq!(set.len(), beam.min(full));
                assert_eq!(set.stats.naive_policy_count, Some(full as u128));
            }
        }
    }
}

#[test]
fn literal_interface_accepts_dyn_model_and_matches_generator() {
    let model = line_world(12, 6, 0.15, 0).unwrap();
    let q0 = model.initial();
    let dyn_model: &dyn GenerativeModel = &model;
    let pi = candidates(dyn_model, &q0, 3, 4).unwrap();
    let set = CandidateGenerator::new(&model, BeamConfig::new(3, 4).unwrap())
        .unwrap()
        .generate(&q0)
        .unwrap();
    assert_eq!(pi, set.policies);
    assert!(pi.len() <= 4);
}

// ---------------------------------------------------------------------------
// Exhaustive regime
// ---------------------------------------------------------------------------

#[test]
fn exhaustive_regime_returns_the_whole_policy_space_sorted() {
    let mut rng = Lcg(7);
    let model = random_model(&mut rng, 10, 5, 3, 3, None);
    let q0 = random_belief(&mut rng, 10, 4);
    let set = generate_candidates(&model, &q0, BeamConfig::new(3, 27).unwrap()).unwrap();
    assert_eq!(set.len(), 27);
    assert!(set.certificate.exhaustive);
    assert!(set.certificate.certified);
    assert_eq!(set.certificate.frontier_lower_bound, Prob::INFINITY);
    assert_eq!(set.certificate.suboptimality_bound, 0.0);
    assert_eq!(set.stats.pruned, 0);
    let mut brute = brute_force(&model, &q0, 3, EfeOptions::exact());
    brute.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| a.0.steps().cmp(b.0.steps()))
    });
    let expected: Vec<Policy> = brute.iter().map(|(p, _)| p.clone()).collect();
    assert_eq!(set.policies, expected);
}

// ---------------------------------------------------------------------------
// Brute-force cross-checks
// ---------------------------------------------------------------------------

#[test]
fn returned_evaluations_are_bit_identical_to_c4() {
    let mut rng = Lcg(11);
    for _ in 0..5 {
        let model = random_model(&mut rng, 14, 6, 3, 3, None);
        let q0 = random_belief(&mut rng, 14, 5);
        let set = generate_candidates(&model, &q0, BeamConfig::new(4, 5).unwrap()).unwrap();
        let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        for (p, e) in set.policies.iter().zip(&set.evaluations.evaluations) {
            let reference = ev.evaluate_policy(&q0, p).unwrap();
            assert_eq!(e, &reference, "C8 evaluation differs from C4 for {p:?}");
        }
        assert_eq!(set.g_values(), set.scores);
    }
}

#[test]
fn certificate_is_sound_and_gap_bound_always_holds() {
    let mut rng = Lcg(2026);
    let mut certified_seen = 0;
    let mut uncertified_seen = 0;
    for trial in 0..40 {
        let model = random_model(&mut rng, 12, 6, 3, 3, None);
        let q0 = random_belief(&mut rng, 12, 1 + trial % 4);
        let horizon = 3;
        let beam = 1 + trial % 3;
        let set =
            generate_candidates(&model, &q0, BeamConfig::new(horizon, beam).unwrap()).unwrap();
        let brute = brute_force(&model, &q0, horizon, EfeOptions::exact());
        let g_star = brute.iter().map(|b| b.1).fold(Prob::INFINITY, Prob::min);
        let best = set.scores[0];
        let cert = set.certificate;
        assert!(
            best - g_star <= cert.suboptimality_bound + TOL,
            "gap bound violated: best={best} g*={g_star} bound={}",
            cert.suboptimality_bound
        );
        // Every discarded completion is bounded below by L (prefix monotonicity).
        for (p, g) in &brute {
            if !set.policies.contains(p) {
                assert!(*g + TOL >= cert.frontier_lower_bound.min(best));
            }
        }
        if cert.certified {
            certified_seen += 1;
            assert!((best - g_star).abs() <= TOL, "certified but not optimal");
            assert_eq!(cert.suboptimality_bound, 0.0);
        } else {
            uncertified_seen += 1;
            assert!(cert.frontier_lower_bound < cert.best_upper);
        }
    }
    // Random models have comparable per-step costs, so a pure beam is rarely certifiable
    // a posteriori: the test must exercise the uncertified (myopic) regime.
    assert!(uncertified_seen > certified_seen);
}

#[test]
fn pure_beam_is_certified_when_the_frontier_is_dominated() {
    // Goal within reach: discarded prefixes are bounded below by the best full policy.
    let model = line_world(8, 3, 0.15, 0).unwrap();
    let q0 = model.initial();
    let set = generate_candidates(&model, &q0, BeamConfig::new(3, 4).unwrap()).unwrap();
    assert!(set.stats.pruned > 0);
    assert!(!set.certificate.exhaustive);
    assert!(set.certificate.certified);
    assert_eq!(set.certificate.suboptimality_bound, 0.0);
    assert_eq!(set.policies[0].steps(), &[1, 1, 1]);
    let g_star = brute_force(&model, &q0, 3, EfeOptions::exact())
        .iter()
        .map(|b| b.1)
        .fold(Prob::INFINITY, Prob::min);
    assert!((set.scores[0] - g_star).abs() <= TOL);
}

#[test]
fn branch_and_bound_refinement_recovers_the_global_argmin() {
    let mut rng = Lcg(99);
    for trial in 0..25 {
        let model = random_model(&mut rng, 12, 6, 3, 3, None);
        let q0 = random_belief(&mut rng, 12, 1 + trial % 3);
        let config = BeamConfig::new(3, 2).unwrap().with_refine_budget(10_000);
        let set = generate_candidates(&model, &q0, config).unwrap();
        assert_shape(&set, 3, 3, 2);
        let brute = brute_force(&model, &q0, 3, EfeOptions::exact());
        let g_star = brute.iter().map(|b| b.1).fold(Prob::INFINITY, Prob::min);
        assert!(
            set.certificate.certified,
            "trial {trial}: refinement must prove optimality"
        );
        assert!((set.scores[0] - g_star).abs() <= TOL);
        // The refined best still carries a bit-exact C4 evaluation.
        let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let reference = ev.evaluate_policy(&q0, &set.policies[0]).unwrap();
        assert_eq!(set.evaluations.evaluations[0], reference);
    }
}

#[test]
fn refinement_budget_bounds_the_extra_work() {
    let mut rng = Lcg(5);
    let model = random_model(&mut rng, 20, 8, 4, 3, None);
    let q0 = random_belief(&mut rng, 20, 6);
    for budget in [1, 3, 10, 50] {
        let config = BeamConfig::new(4, 2).unwrap().with_refine_budget(budget);
        let set = generate_candidates(&model, &q0, config).unwrap();
        assert!(set.stats.refine_evaluations <= budget);
        assert!(set.len() <= 2);
        // Bound remains valid under a partial refinement.
        let brute = brute_force(&model, &q0, 4, EfeOptions::exact());
        let g_star = brute.iter().map(|b| b.1).fold(Prob::INFINITY, Prob::min);
        assert!(set.scores[0] - g_star <= set.certificate.suboptimality_bound + TOL);
    }
}

#[test]
fn certificate_is_sound_under_pruned_rollouts() {
    let mut rng = Lcg(313);
    let options = EfeOptions::exact().with_prune_threshold(2e-2).unwrap();
    for trial in 0..15 {
        let model = random_model(&mut rng, 16, 6, 3, 4, None);
        let q0 = random_belief(&mut rng, 16, 6);
        let config = BeamConfig::new(3, 2 + trial % 2)
            .unwrap()
            .with_efe_options(options)
            .with_refine_budget(if trial % 2 == 0 { 0 } else { 10_000 });
        let set = generate_candidates(&model, &q0, config).unwrap();
        let cert = set.certificate;
        assert!(cert.best_upper >= cert.best_score);
        assert!(cert.suboptimality_bound >= 0.0);
        let exact = brute_force(&model, &q0, 3, EfeOptions::exact());
        let g_star = exact.iter().map(|b| b.1).fold(Prob::INFINITY, Prob::min);
        let exact_best = exact
            .iter()
            .find(|(p, _)| p == &set.policies[0])
            .map(|b| b.1)
            .unwrap();
        let max_err = set
            .evaluations
            .evaluations
            .iter()
            .map(|e| e.error_bound)
            .fold(0.0, Prob::max);
        let err_best = set.evaluations.evaluations[0].error_bound;
        if cert.certified {
            assert!(exact_best <= g_star + err_best + max_err + TOL);
        }
        // Approximate score is within its certified error of the exact objective.
        assert!((exact_best - set.scores[0]).abs() <= err_best + TOL);
    }
}

// ---------------------------------------------------------------------------
// Gibbs score (C5 consistency)
// ---------------------------------------------------------------------------

#[test]
fn gibbs_score_matches_c5_posterior_ranking_and_habits() {
    let mut rng = Lcg(41);
    let gamma = 1.7;
    for _ in 0..6 {
        let habits = vec![0.0, 1.2, -0.8];
        let model = random_model(&mut rng, 10, 5, 3, 3, Some(habits));
        let q0 = random_belief(&mut rng, 10, 3);
        let config = BeamConfig::new(3, 27)
            .unwrap()
            .with_score_mode(ScoreMode::Gibbs { gamma })
            .unwrap();
        let set = generate_candidates(&model, &q0, config).unwrap();
        let selector = PolicySelector::new(&model, set.policies.clone()).unwrap();
        for (a, b) in set.habit_logits.iter().zip(selector.habits()) {
            assert!((a - b).abs() <= 1e-12);
        }
        let posterior = selector
            .posterior(gamma, &set.g_values(), selector.habits())
            .unwrap();
        assert_eq!(posterior.argmax().0, 0, "C8 best must be the C5 MAP policy");
        for (i, p) in set.policies.iter().enumerate() {
            let g = set.evaluations.evaluations[i].g;
            assert!((set.scores[i] - gibbs_energy(&model, p, g, gamma)).abs() <= 1e-9);
        }
    }
}

#[test]
fn gibbs_refinement_finds_the_map_policy_over_the_full_space() {
    let mut rng = Lcg(77);
    let gamma = 0.6;
    for _ in 0..10 {
        let model = random_model(&mut rng, 12, 6, 3, 3, Some(vec![0.3, -1.0, 0.9]));
        let q0 = random_belief(&mut rng, 12, 2);
        let config = BeamConfig::new(3, 2)
            .unwrap()
            .with_score_mode(ScoreMode::Gibbs { gamma })
            .unwrap()
            .with_refine_budget(10_000);
        let set = generate_candidates(&model, &q0, config).unwrap();
        let best_energy = brute_force(&model, &q0, 3, EfeOptions::exact())
            .iter()
            .map(|(p, g)| gibbs_energy(&model, p, *g, gamma))
            .fold(Prob::INFINITY, Prob::min);
        assert!(set.certificate.certified);
        assert!((set.scores[0] - best_energy).abs() <= TOL);
    }
}

// ---------------------------------------------------------------------------
// Quota, merging, warm start, threads
// ---------------------------------------------------------------------------

#[test]
fn first_action_quota_covers_every_first_action() {
    let (_, grid) = grid_2d_world(6, 6, (5, 5), (2, 2), 0.1).unwrap();
    let line = line_world(20, 19, 0.15, 0).unwrap();
    let models: Vec<&dyn GenerativeModel> = vec![&grid, &line];
    for model in models {
        let n_u = model.n_actions();
        let config = BeamConfig::new(3, n_u + 2)
            .unwrap()
            .with_first_action_quota(1);
        let set = generate_candidates(model, &model.initial(), config).unwrap();
        assert_shape(&set, n_u, 3, n_u + 2);
        assert_eq!(set.first_actions(), (0..n_u).collect::<Vec<_>>());
    }
}

#[test]
fn exact_merging_is_sound_and_frees_beam_slots() {
    // Deterministic transitions: many prefixes recombine to identical beliefs.
    let model = line_world(15, 12, 0.0, 7).unwrap();
    let q0 = model.initial();
    let brute = brute_force(&model, &q0, 4, EfeOptions::exact());
    let g_star = brute.iter().map(|b| b.1).fold(Prob::INFINITY, Prob::min);
    for beam in [2, 3, 5] {
        let config = BeamConfig::new(4, beam)
            .unwrap()
            .with_merge_equivalent(true);
        let set = generate_candidates(&model, &q0, config).unwrap();
        assert!(set.stats.merged > 0);
        assert_shape(&set, 2, 4, beam);
        assert!(set.scores[0] - g_star <= set.certificate.suboptimality_bound + TOL);
        if set.certificate.certified {
            assert!((set.scores[0] - g_star).abs() <= TOL);
        }
        let refined = generate_candidates(&model, &q0, config.with_refine_budget(10_000)).unwrap();
        assert!(refined.certificate.certified);
        assert!((refined.scores[0] - g_star).abs() <= TOL);
    }
}

#[test]
fn warm_start_never_worsens_the_best_seed() {
    let mut rng = Lcg(1234);
    for _ in 0..10 {
        let model = random_model(&mut rng, 12, 6, 3, 3, None);
        let q0 = random_belief(&mut rng, 12, 3);
        let brute = brute_force(&model, &q0, 3, EfeOptions::exact());
        let (argmin, g_star) = brute
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .cloned()
            .unwrap();
        let mut generator =
            CandidateGenerator::new(&model, BeamConfig::new(3, 1).unwrap()).unwrap();
        let seeded = generator
            .generate_seeded(&q0, std::slice::from_ref(&argmin))
            .unwrap();
        assert_eq!(seeded.len(), 1);
        assert!((seeded.scores[0] - g_star).abs() <= TOL);
        assert!(seeded.stats.seeds_evaluated <= 1);
    }
}

#[test]
fn receding_horizon_shift_seeds_compete_in_the_final_set() {
    let model = line_world(10, 9, 0.1, 0).unwrap();
    let q0 = model.initial();
    let previous = vec![Policy::new(vec![1, 1, 1, 1]).unwrap()];
    let seeds = shift_policies(&previous, model.n_actions()).unwrap();
    assert_eq!(seeds.len(), 2);
    let mut generator = CandidateGenerator::new(&model, BeamConfig::new(4, 3).unwrap()).unwrap();
    let set = generator.generate_seeded(&q0, &seeds).unwrap();
    assert_shape(&set, 2, 4, 3);
    let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
    let best_seed = seeds
        .iter()
        .map(|s| ev.evaluate_policy(&q0, s).unwrap().g)
        .fold(Prob::INFINITY, Prob::min);
    assert!(set.scores[0] <= best_seed + TOL);
}

#[test]
fn parallel_expansion_is_bit_identical_for_any_thread_count() {
    let mut rng = Lcg(808);
    let model = random_model(&mut rng, 40, 10, 4, 3, Some(vec![0.0, 0.5, -0.5, 0.2]));
    let q0 = random_belief(&mut rng, 40, 8);
    let base = BeamConfig::new(4, 6)
        .unwrap()
        .with_score_mode(ScoreMode::Gibbs { gamma: 3.0 })
        .unwrap()
        .with_first_action_quota(1)
        .with_refine_budget(40);
    let reference = generate_candidates(&model, &q0, base).unwrap();
    for threads in [1, 2, 3, 7, 0] {
        let mut generator = CandidateGenerator::new(&model, base.with_threads(threads)).unwrap();
        let set = generator.generate_parallel(&q0, &[]).unwrap();
        assert_eq!(set.policies, reference.policies);
        assert_eq!(set.scores, reference.scores);
        assert_eq!(
            set.evaluations.evaluations,
            reference.evaluations.evaluations
        );
        assert_eq!(set.certificate, reference.certificate);
        assert_eq!(
            set.stats.children_evaluated,
            reference.stats.children_evaluated
        );
    }
}

#[test]
fn generator_is_reusable_across_beliefs() {
    let model = ergodic_chain_world(25, 0.4, 0.7).unwrap();
    let mut generator = CandidateGenerator::new(&model, BeamConfig::new(3, 4).unwrap()).unwrap();
    let mut rng = Lcg(3);
    for _ in 0..5 {
        let q0 = random_belief(&mut rng, 25, 5);
        let a = generator.generate(&q0).unwrap();
        let b = generate_candidates(&model, &q0, BeamConfig::new(3, 4).unwrap()).unwrap();
        assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------------------
// §H — complexity
// ---------------------------------------------------------------------------

#[test]
fn work_is_independent_of_state_space_size() {
    let (horizon, beam) = (3, 8);
    let mut counts = Vec::new();
    for n in [50, 100, 200, 400, 800] {
        let model = line_world(n, n - 1, 0.15, 0).unwrap();
        let set = generate_candidates(
            &model,
            &model.initial(),
            BeamConfig::new(horizon, beam).unwrap(),
        )
        .unwrap();
        assert_shape(&set, 2, horizon, beam);
        counts.push(set.stats.children_evaluated);
    }
    assert!(counts.windows(2).all(|w| w[0] == w[1]));
    // 2 + 4 + 8 children: the beam saturates at K = 8 = N_U^H.
    assert_eq!(counts[0], 2 + 4 + 8);
}

#[test]
fn wall_time_scaling_is_sub_quadratic_section_h() {
    let (horizon, beam) = (3, 8);
    let sizes = [50usize, 800];
    let mut times = Vec::new();
    for &n in &sizes {
        let model = line_world(n, n - 1, 0.15, 0).unwrap();
        // Diffuse belief so every roll-out touches O(N_S) states.
        let q0 = SparseVec::uniform(n).unwrap();
        let mut generator =
            CandidateGenerator::new(&model, BeamConfig::new(horizon, beam).unwrap()).unwrap();
        let mut best = Duration::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            let set = generator.generate(&q0).unwrap();
            best = best.min(t.elapsed());
            assert!(set.len() <= beam);
        }
        times.push(best.as_secs_f64());
    }
    let ratio = times[1] / times[0].max(1e-9);
    let linear = (sizes[1] / sizes[0]) as f64;
    assert!(
        ratio < 2.0 * linear,
        "scaling ratio {ratio:.2} not sub-quadratic (linear = {linear})"
    );
}

// ---------------------------------------------------------------------------
// §J — closed loop with C8 candidates
// ---------------------------------------------------------------------------

#[test]
fn closed_loop_with_beam_candidates_reaches_the_goal_section_j() {
    let (n, goal) = (6usize, 5usize);
    let model = line_world(n, goal, 0.1, 0).unwrap();
    let config = BeamConfig::new(4, 4)
        .unwrap()
        .with_first_action_quota(1)
        .with_refine_budget(256);
    let mut generator = CandidateGenerator::new(&model, config).unwrap();
    let gamma = 2.0;
    let mut state = 0usize;
    let mut q = filter_initial(&model, &model.initial(), state).unwrap();
    let mut trajectory = vec![state];
    let mut previous: Vec<Policy> = Vec::new();
    for _ in 0..12 {
        let seeds = if previous.is_empty() {
            Vec::new()
        } else {
            shift_policies(&previous, model.n_actions()).unwrap()
        };
        let set = generator.generate_seeded(&q, &seeds).unwrap();
        assert!(set.len() <= 4);
        let selector = PolicySelector::new(&model, set.policies.clone()).unwrap();
        let posterior = selector
            .posterior(gamma, &set.g_values(), selector.habits())
            .unwrap();
        let action = set.policies[posterior.argmax().0].steps()[0];
        previous = vec![set.policies[posterior.argmax().0].clone()];
        state = if action == 0 {
            state.saturating_sub(1)
        } else {
            (state + 1).min(n - 1)
        };
        trajectory.push(state);
        // Noiseless observation of the true state (the likelihood's mode).
        q = filter(&model, &q, action, state).unwrap();
    }
    assert_eq!(
        *trajectory.last().unwrap(),
        goal,
        "trajectory {trajectory:?}"
    );
    assert!(
        trajectory.windows(2).all(|w| w[1] >= w[0]),
        "trajectory {trajectory:?}"
    );
    assert!(q.argmax().0 == goal && q.argmax().1 > 0.9);
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn error_paths_are_typed() {
    let model = line_world(8, 7, 0.1, 0).unwrap();
    assert!(matches!(
        candidates(&model, &model.initial(), 0, 3),
        Err(CandidateError::ZeroHorizon)
    ));
    assert!(matches!(
        candidates(&model, &model.initial(), 3, 0),
        Err(CandidateError::ZeroBeam)
    ));
    let wrong = SparseVec::uniform(5).unwrap();
    assert!(matches!(
        candidates(&model, &wrong, 3, 2),
        Err(CandidateError::Efe(_))
    ));
    let mut generator = CandidateGenerator::new(&model, BeamConfig::new(3, 2).unwrap()).unwrap();
    let short = Policy::new(vec![1, 1]).unwrap();
    assert!(matches!(
        generator.generate_seeded(&model.initial(), &[short]),
        Err(CandidateError::SeedHorizonMismatch {
            index: 0,
            expected: 3,
            actual: 2
        })
    ));
    let invalid = Policy::new(vec![1, 9, 0]).unwrap();
    assert!(matches!(
        generator.generate_seeded(&model.initial(), &[invalid]),
        Err(CandidateError::Model(_))
    ));
    let e = CandidateError::ZeroBeam;
    assert!(!e.to_string().is_empty());
}
