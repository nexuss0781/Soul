//! Comprehensive integration & theorem verification suite for **C1 `GenerativeModel`**.
//!
//! Corroborates `paper.md` (§2, §3, §4.1, §4.2, §5, §6, §9, §10, §11, §13) and
//! `ENGINEERING.md` (§2–§4) against the numerical reference values of `verify/verify_engine.py`.

use std::sync::Arc;
use std::thread;
use std::time::Instant;

use active_inference::model::{
    FactoredSpace, GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, ModelError,
    MutableGenerativeModel, Policy, PreferenceFactor, Prob, SparseDirichlet, SparseGenerativeModel,
    SparseMat, SparseVec, TransitionFactor, epistemic_foraging_world, ergodic_chain_world,
    grid_2d_world, kronecker_sparse_mats, line_world,
};

#[test]
fn engineering_md_c1_trait_contract_and_object_safety() {
    let model = line_world(8, 7, 0.15, 0).unwrap();

    // Exercise through &dyn GenerativeModel, Box<dyn GenerativeModel>, and Arc<dyn GenerativeModel>
    let dyn_ref: &dyn GenerativeModel = &model;
    assert_eq!(dyn_ref.n_states(), 8);
    assert_eq!(dyn_ref.n_observations(), 8);
    assert_eq!(dyn_ref.n_actions(), 2);
    assert_eq!(dyn_ref.n_policies(), 2);
    assert_eq!(dyn_ref.support_scale(), 18);
    assert_eq!(dyn_ref.likelihood().n_sources(), 8);
    assert_eq!(dyn_ref.transition(0).n_sources(), 8);
    assert_eq!(dyn_ref.transition(1).n_targets(), 8);
    assert!(dyn_ref.try_transition(99).is_err());

    let pref = dyn_ref.preference();
    let init = dyn_ref.initial();
    let hab = dyn_ref.habit();
    assert_eq!(pref.dimension(), 8);
    assert_eq!(init.argmax(), (0, 1.0));
    assert!((hab.prob(0) - 0.5).abs() < 1e-15);

    let boxed: Box<dyn GenerativeModel + Send + Sync> = Box::new(model.clone());
    assert_eq!(boxed.n_states(), 8);

    let shared: Arc<dyn GenerativeModel + Send + Sync> = Arc::new(model);
    assert_eq!(shared.preference().argmax().0, 7);
}

#[test]
fn section_a_variational_free_energy_bound_theorem_1() {
    let a = LikelihoodFactor::from_rows(
        3,
        3,
        3,
        vec![
            vec![(0, 0.7), (1, 0.2), (2, 0.1)],
            vec![(0, 0.1), (1, 0.7), (2, 0.2)],
            vec![(0, 0.2), (1, 0.1), (2, 0.7)],
        ],
    )
    .unwrap();
    let b = TransitionFactor::stationary_identity(3, 3).unwrap();
    let model = SparseGenerativeModel::builder()
        .likelihood(a)
        .transitions(b)
        .build()
        .unwrap();

    let prior = model.initial();
    let (post_true, p_o) = model.factor_a().bayesian_update(&prior, 0).unwrap();
    let nll_evidence = -p_o.ln();

    // Exact posterior achieves the ELBO lower bound F[q*] == -ln p(o)
    let opt = model
        .variational_free_energy(&prior, &post_true, 0)
        .unwrap();
    assert!((opt.free_energy - nll_evidence).abs() < 1e-15);
    assert!((opt.free_energy - 1.098_612_288_668_109_8).abs() < 1e-13);
    assert_eq!(opt.kl_divergence, 0.0);

    // Perturbed belief strictly exceeds -ln p(o)
    let q_wrong = SparseVec::from_dense(&[0.1, 0.8, 0.1]).unwrap();
    let sub = model.variational_free_energy(&prior, &q_wrong, 0).unwrap();
    assert!((sub.free_energy - 2.498_259_789_050_452_5).abs() < 1e-13);
    assert!(sub.free_energy > opt.free_energy + 1.39);
}

#[test]
fn section_b_exact_hmm_filtering_matches_brute_force_to_1e_16() {
    let a = LikelihoodFactor::from_rows(
        3,
        3,
        3,
        vec![
            vec![(0, 0.8), (1, 0.1), (2, 0.1)],
            vec![(0, 0.1), (1, 0.8), (2, 0.1)],
            vec![(0, 0.1), (1, 0.1), (2, 0.8)],
        ],
    )
    .unwrap();
    let b = TransitionFactor::from_action_rows(
        3,
        3,
        vec![
            vec![
                vec![(0, 0.6), (1, 0.3), (2, 0.1)],
                vec![(0, 0.2), (1, 0.6), (2, 0.2)],
                vec![(0, 0.1), (1, 0.3), (2, 0.6)],
            ],
            vec![
                vec![(0, 0.5), (1, 0.3), (2, 0.2)],
                vec![(0, 0.3), (1, 0.5), (2, 0.2)],
                vec![(0, 0.2), (1, 0.3), (2, 0.5)],
            ],
        ],
    )
    .unwrap();
    let m2 = SparseGenerativeModel::builder()
        .likelihood(a)
        .transitions(b)
        .build()
        .unwrap();

    let seq_o = [0usize, 2];
    let seq_a = [0usize, 1];

    // Step t=0: condition initial prior D on o_0
    let (q0, _) = m2
        .likelihood()
        .bayesian_update(m2.initial_ref(), seq_o[0])
        .unwrap();
    // Step t=1: push forward through B[a_0], then condition on o_1
    let pred1 = m2.transition(seq_a[0]).push_forward(&q0).unwrap();
    let (q1, _) = m2.likelihood().bayesian_update(&pred1, seq_o[1]).unwrap();

    // Brute-force causal path enumeration p(s_0 | o_0) and p(s_1 | o_0, o_1, a_0)
    let mut raw_s0 = [0.0; 3];
    for (s0, slot) in raw_s0.iter_mut().enumerate() {
        *slot = m2.initial_ref().prob(s0) * m2.likelihood().prob(s0, seq_o[0]);
    }
    let (exact_s0, _) = SparseVec::from_unnormalized_dense(&raw_s0).unwrap();

    let mut raw_s1 = [0.0; 3];
    for (s1, slot1) in raw_s1.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (s0, &p_s0) in raw_s0.iter().enumerate() {
            sum += m2.transition(seq_a[0]).prob(s0, s1) * p_s0;
        }
        *slot1 = m2.likelihood().prob(s1, seq_o[1]) * sum;
    }
    let (exact_s1, _) = SparseVec::from_unnormalized_dense(&raw_s1).unwrap();

    assert!(q0.linf_distance(&exact_s0).unwrap() < 1e-15);
    assert!(q1.linf_distance(&exact_s1).unwrap() < 1e-15);
}

#[test]
fn section_c_and_k_efe_identities_and_epistemic_foraging_on_c1() {
    // §C: 6-state line world, horizon H=2, all 4 policies
    let mw = line_world(6, 5, 0.15, 0).unwrap();
    let q0 = mw.initial();
    for a0 in 0..2 {
        for a1 in 0..2 {
            let pi = Policy::new_checked(vec![a0, a1], 2).unwrap();
            let marginals = mw.factor_b().rollout(&q0, &pi).unwrap();
            for qs in &marginals {
                let qo = mw.predict_observation(qs).unwrap();
                let risk = mw.factor_c().risk(&qo).unwrap();
                let amb = mw.factor_a().expected_ambiguity(qs).unwrap();
                let prag = mw.factor_c().pragmatic_value(&qo).unwrap();
                let info_gain = mw.factor_a().expected_information_gain(qs).unwrap();

                let lhs = risk + amb;
                let rhs = -prag - info_gain;
                assert!((lhs - rhs).abs() < 1e-12);
                assert!(risk >= 0.0);
                assert!(amb >= 0.0);
                assert!(prag <= 0.0);
                assert!(info_gain >= 0.0);
            }
        }
    }

    // §K: 4-state epistemic foraging world (accuracy = 0.9)
    let mut mk = epistemic_foraging_world(0.9).unwrap();
    let q_uncertain = mk.initial();

    let pi_amb = Policy::new_checked(vec![0], 2).unwrap();
    let pi_inf = Policy::new_checked(vec![1], 2).unwrap();

    let qs_amb = &mk.factor_b().rollout(&q_uncertain, &pi_amb).unwrap()[0];
    let qs_inf = &mk.factor_b().rollout(&q_uncertain, &pi_inf).unwrap()[0];

    let epi_amb = mk.factor_a().expected_information_gain(qs_amb).unwrap();
    let epi_inf = mk.factor_a().expected_information_gain(qs_inf).unwrap();
    let g_amb = mk
        .factor_c()
        .risk(&mk.predict_observation(qs_amb).unwrap())
        .unwrap()
        + mk.factor_a().expected_ambiguity(qs_amb).unwrap();
    let g_inf = mk
        .factor_c()
        .risk(&mk.predict_observation(qs_inf).unwrap())
        .unwrap()
        + mk.factor_a().expected_ambiguity(qs_inf).unwrap();

    assert!(epi_amb.abs() < 1e-15);
    assert!((epi_inf - (2.0_f64.ln() - (-0.9 * 0.9_f64.ln() - 0.1 * 0.1_f64.ln()))).abs() < 1e-14);
    assert!((g_amb - 2.0_f64.ln()).abs() < 1e-14);
    assert!((g_inf - (-0.9 * 0.9_f64.ln() - 0.1 * 0.1_f64.ln())).abs() < 1e-14);
    assert!(g_inf < g_amb - 0.36);

    // Once latent cause h is known, epistemic value vanishes for both modalities!
    mk.set_initial_prior(SparseVec::point_mass(4, 0).unwrap())
        .unwrap();
    let q_known = mk.initial();
    let qs_amb_known = &mk.factor_b().rollout(&q_known, &pi_amb).unwrap()[0];
    let qs_inf_known = &mk.factor_b().rollout(&q_known, &pi_inf).unwrap()[0];
    assert!(
        mk.factor_a()
            .expected_information_gain(qs_amb_known)
            .unwrap()
            .abs()
            < 1e-15
    );
    assert!(
        mk.factor_a()
            .expected_information_gain(qs_inf_known)
            .unwrap()
            .abs()
            < 1e-15
    );
}

#[test]
fn section_g_dirichlet_updates_mutate_c1_monotonically_and_refresh_entropy() {
    let mut model = SparseGenerativeModel::builder()
        .likelihood(LikelihoodFactor::uniform(5, 5).unwrap())
        .transitions(TransitionFactor::stationary_identity(5, 2).unwrap())
        .build()
        .unwrap();

    let mut dirichlet_a = SparseDirichlet::uniform_full(5, 5, 1.0).unwrap();
    let initial_entropy = model.state_entropies()[0];
    assert!((initial_entropy - 5.0_f64.ln()).abs() < 1e-14);

    let observed_states = [3usize, 1, 4, 0, 2];
    let ll_before: Prob = observed_states
        .iter()
        .map(|&s| model.likelihood().prob(s, s).ln())
        .sum();

    let mut batch_updates = Vec::new();
    for &s in &observed_states {
        let belief = SparseVec::point_mass(5, s).unwrap();
        let touched = dirichlet_a
            .accumulate_point_target(&belief, s, 1.0)
            .unwrap();
        for row_idx in touched {
            batch_updates.push((row_idx, dirichlet_a.normalized_row(row_idx).unwrap()));
        }
    }
    model.set_likelihood_rows_batch(batch_updates).unwrap();

    let ll_after: Prob = observed_states
        .iter()
        .map(|&s| model.likelihood().prob(s, s).ln())
        .sum();
    assert!(ll_after > ll_before + 2.5);
    for &h in model.state_entropies() {
        assert!(h < initial_entropy);
    }
}

#[test]
fn section_h_and_i_linear_storage_and_linear_time_scaling() {
    // §I: Exact structural sparsity at scale
    let s_big = 10_000usize;
    let m_line = line_world(s_big, s_big - 1, 0.15, 0).unwrap();
    let fp = m_line.footprint();
    assert_eq!(fp.nnz_a, 3 * s_big - 2);
    assert_eq!(fp.nnz_b, 2 * s_big);
    assert_eq!(fp.max_degree_a, 3);
    assert_eq!(fp.max_degree_b, 1);

    // 2D spatial grid (100x100 = 10,000 states) preserves constant O(1) degree <= 5
    let (_space, m_grid) = grid_2d_world(100, 100, (99, 99), (0, 0), 0.2).unwrap();
    let fp_grid = m_grid.footprint();
    assert_eq!(fp_grid.n_states, 10_000);
    assert!(fp_grid.nnz_a <= 5 * 10_000);
    assert_eq!(fp_grid.nnz_b, 5 * 10_000);

    // §H: Empirical linear time scaling across 16x increase in N_S using dense beliefs
    // (dense uniform beliefs exercise the full Theta(N_S * d) loops without point-mass shortcuts).
    let sizes = [100usize, 400, 1600];
    let mut elapsed_sec = Vec::new();
    let policy = Policy::new_checked(vec![1, 1, 0], 2).unwrap();

    for &n_s in &sizes {
        let m = ergodic_chain_world(n_s, 0.7, 0.8).unwrap();
        let q_full = SparseVec::uniform(n_s).unwrap();
        // Warm-up pass
        let _ = m.factor_b().rollout(&q_full, &policy).unwrap();

        let t0 = Instant::now();
        let iters = 25usize;
        for _ in 0..iters {
            let marginals = m.factor_b().rollout(&q_full, &policy).unwrap();
            for qs in &marginals {
                let qo = m.predict_observation(qs).unwrap();
                let _ = m.factor_c().risk(&qo).unwrap();
                let _ = m.factor_a().expected_ambiguity(qs).unwrap();
            }
        }
        elapsed_sec.push(t0.elapsed().as_secs_f64() / (iters as f64));
    }

    // 16x size growth: quadratic would be 256x; assert firmly sub-quadratic (< 48x even on noisy CI).
    let ratio = elapsed_sec[2] / elapsed_sec[0].max(1e-9);
    assert!(
        ratio < 48.0,
        "expected linear O(N_S) scaling for 16x state growth, observed ratio {ratio:.2}"
    );
}

#[test]
fn fearless_concurrency_shared_arc_world_model_across_threads() {
    let model = Arc::new(line_world(256, 255, 0.1, 0).unwrap());
    let mut results = Vec::new();

    thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let m = Arc::clone(&model);
            handles.push(s.spawn(move || {
                let start = SparseVec::point_mass(256, tid * 16).unwrap();
                let pi = Policy::new_checked(vec![1, 1, 1, 1], 2).unwrap();
                let marginals = m.factor_b().rollout(&start, &pi).unwrap();
                let last_q = marginals.last().unwrap();
                let qo = m.predict_observation(last_q).unwrap();
                let risk = m.factor_c().risk(&qo).unwrap();
                (last_q.argmax().0, risk)
            }));
        }
        for h in handles {
            results.push(h.join().unwrap());
        }
    });

    for (tid, &(mode_state, risk)) in results.iter().enumerate() {
        assert_eq!(mode_state, tid * 16 + 4);
        assert!(risk.is_finite() && risk >= 0.0);
    }
}

#[test]
fn factored_world_composition_and_deterministic_fuzz_invariants() {
    // Compose a 2-factor world via FactoredSpace + kronecker_sparse_mats and roundtrip through AIWM codec
    let s_space = FactoredSpace::new(vec![4, 3]).unwrap();
    let o_space = FactoredSpace::new(vec![4, 3]).unwrap();
    let a0 = SparseMat::identity(4).unwrap();
    let a1 = SparseMat::new(
        3,
        3,
        2,
        vec![
            vec![(0, 0.8), (1, 0.2)],
            vec![(1, 0.8), (2, 0.2)],
            vec![(2, 0.8), (0, 0.2)],
        ],
    )
    .unwrap();
    let a_joint = kronecker_sparse_mats(&s_space, &o_space, &[&a0, &a1]).unwrap();
    let b_joint = TransitionFactor::stationary_identity(12, 2).unwrap();
    let c_logits = o_space
        .kronecker_logits(&[&[-1.0, 0.0, 1.0, 2.0], &[0.0, 0.5, 1.0]])
        .unwrap();
    let d0 = SparseVec::point_mass(4, 2).unwrap();
    let d1 = SparseVec::uniform(3).unwrap();
    let d_joint = s_space.kronecker_distributions(&[&d0, &d1]).unwrap();

    let composed = SparseGenerativeModel::builder()
        .likelihood_matrix(a_joint)
        .transitions(b_joint)
        .preference_logits(c_logits)
        .unwrap()
        .initial_distribution(d_joint)
        .habits(HabitFactor::uniform(2, 2).unwrap())
        .build()
        .unwrap();

    let encoded = composed.to_bytes();
    let decoded = SparseGenerativeModel::from_bytes(&encoded).unwrap();
    assert_eq!(composed, decoded);

    // Deterministic 100-trial xorshift64* fuzzing of SparseGenerativeModel + Gibbs' inequality + AIWM codec
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }
    let mut rng = XorShift64(0xA17E_E001_2026_1206);

    for _trial in 0..100 {
        let n_s = 2 + (rng.next_u64() as usize % 12);
        let n_o = 2 + (rng.next_u64() as usize % 10);
        let n_u = 1 + (rng.next_u64() as usize % 4);
        let deg_a = 1 + (rng.next_u64() as usize % n_o.min(4));
        let deg_b = 1 + (rng.next_u64() as usize % n_s.min(4));

        let mut a_rows = Vec::with_capacity(n_s);
        for _ in 0..n_s {
            let mut pairs = Vec::with_capacity(deg_a);
            for _ in 0..deg_a {
                let o = rng.next_u64() as usize % n_o;
                let w = 0.05 + rng.next_f64();
                pairs.push((o, w));
            }
            let z: Prob = pairs.iter().map(|&(_, w)| w).sum();
            for p in &mut pairs {
                p.1 /= z;
            }
            a_rows.push(pairs);
        }

        let mut b_actions = Vec::with_capacity(n_u);
        for _ in 0..n_u {
            let mut rows = Vec::with_capacity(n_s);
            for _ in 0..n_s {
                let mut pairs = Vec::with_capacity(deg_b);
                for _ in 0..deg_b {
                    let sp = rng.next_u64() as usize % n_s;
                    let w = 0.05 + rng.next_f64();
                    pairs.push((sp, w));
                }
                let z: Prob = pairs.iter().map(|&(_, w)| w).sum();
                for p in &mut pairs {
                    p.1 /= z;
                }
                rows.push(pairs);
            }
            b_actions.push(rows);
        }

        let c_logits: Vec<Prob> = (0..n_o).map(|_| (rng.next_f64() - 0.5) * 20.0).collect();
        let d_logits: Vec<Prob> = (0..n_s).map(|_| (rng.next_f64() - 0.5) * 6.0).collect();
        let e_logits: Vec<Prob> = (0..n_u).map(|_| (rng.next_f64() - 0.5) * 4.0).collect();

        let m = SparseGenerativeModel::builder()
            .likelihood(LikelihoodFactor::from_rows(n_s, n_o, deg_a, a_rows).unwrap())
            .transitions(TransitionFactor::from_action_rows(n_s, deg_b, b_actions).unwrap())
            .preference_logits(c_logits)
            .unwrap()
            .initial_prior(InitialStateFactor::from_logits(&d_logits).unwrap())
            .habit_logits(e_logits.clone())
            .action_habit_logits(e_logits)
            .build()
            .unwrap();

        let q_next = m.predict_next_state(m.initial_ref(), 0).unwrap();
        let q_obs = m.predict_observation(&q_next).unwrap();
        assert!((q_next.mass().iter().sum::<Prob>() - 1.0).abs() < 1e-13);
        assert!((q_obs.mass().iter().sum::<Prob>() - 1.0).abs() < 1e-13);

        // Gibbs' inequality: risk = KL(q_obs || p*) >= 0
        assert!(m.factor_c().risk(&q_obs).unwrap() >= 0.0);
        // Information gain >= 0
        assert!(m.factor_a().expected_information_gain(&q_next).unwrap() >= 0.0);

        // Bit-exact binary serialization round-trip
        let wire = m.to_bytes();
        let m_restored = SparseGenerativeModel::from_bytes(&wire).unwrap();
        assert_eq!(m, m_restored);
    }

    // Also verify cross-factor mismatch rejection
    let bad_d = InitialStateFactor::uniform(99).unwrap();
    let err = SparseGenerativeModel::new(
        LikelihoodFactor::uniform(3, 3).unwrap(),
        TransitionFactor::stationary_identity(3, 2).unwrap(),
        PreferenceFactor::uniform(3).unwrap(),
        bad_d,
        HabitFactor::uniform(2, 2).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        ModelError::DimensionMismatch {
            context: "SparseGenerativeModel(A.n_states vs D.n_states)",
            expected: 3,
            actual: 99,
        }
    );
}
