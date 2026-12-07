//! Integration tests for **C5 PolicySelection** (`paper.md` §7, Eq. (5), Theorem 5;
//! `ENGINEERING.md` §3 C5; `paper.md` §11 steps 5–6).
//!
//! These are black-box tests over the crate's public API only. They mirror the §D
//! verification harness (`verify/verify_engine.py`):
//!
//! - $\gamma = 50$ concentrates the posterior on the argmin-$G$ policy (§D, mass $= 1.0$);
//! - $\gamma \to 0$ recovers the habit prior (§D, uniform $(0.5, 0.5)$ for two policies);
//! - $\forall \gamma > 0$: $\arg\max_\pi q(\pi) = \arg\min_\pi G(\pi)$ (Theorem 5.3);
//! - the first-action marginal $p(a) = \sum_{\pi_1 = a} q(\pi)$ sums to one and matches the
//!   hand-computed aggregation;
//! - dual-precision posteriors are bit-identical to independent single-precision calls;
//! - the free functions, the catalog literal, and the selector agree exactly;
//! - every error path is a typed, matched variant of [`SelectionError`].

use active_inference::efe::{EfeOptions, evaluate_policies};
use active_inference::model::{
    GenerativeModel, Policy, Prob, SparseVec, epistemic_foraging_world, line_world,
};
use active_inference::select::{
    PolicySelector, SelectionError, SelectionOptions, select, select_catalog,
};

const TOL: Prob = 1e-12;

/// A two-action line world with a strictly ordered $G$ profile, mirroring §D's setup:
/// policy `0` (stay) has the lower expected free energy, policy `1` (move) the higher.
struct Fixture {
    model: active_inference::model::SparseGenerativeModel,
    candidates: Vec<Policy>,
    g: Vec<Prob>,
    habit_logits: Vec<Prob>,
}

impl Fixture {
    /// §D-style two-policy fixture with uniform habit logits $(0, 0)$.
    fn sec_d() -> Self {
        let model = line_world(4, 3, 0.0, 0).unwrap();
        let candidates = vec![Policy::new(vec![0]).unwrap(), Policy::new(vec![1]).unwrap()];
        let g = vec![0.2_f64, 1.5_f64];
        let habit_logits = vec![0.0_f64, 0.0_f64];
        Self {
            model,
            candidates,
            g,
            habit_logits,
        }
    }
}

// ---------------------------------------------------------------------------
// §D: precision-driven concentration (Theorem 5.1) and habit recovery (5.2)
// ---------------------------------------------------------------------------

#[test]
fn sec_d_gamma_50_concentrates_on_argmin_g() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let (posterior, _) = sel.select(50.0, &fx.g, &fx.habit_logits).unwrap();

    // §D: q(argmin G) = 1.0 at gamma = 50 (accept numerical trace > 0.99).
    let argmin = 0; // argmin of G = [0.2, 1.5]
    let mass = posterior.mass.prob(argmin);
    assert!(
        mass > 0.99,
        "gamma=50 must concentrate on argmin-G, got {mass}"
    );
    assert_eq!(posterior.argmax(), (argmin, mass));
    // Theorem 5.3 at the same precision.
    assert!(posterior.argmax_is_argmin_of_g());
    assert!(posterior.satisfies_theorem_5());
    // All mass is on the argmin set; the complement carries ~0.
    assert!(posterior.mass.prob(1) < 1e-10);
}

#[test]
fn sec_d_gamma_zero_recovers_uniform_habit() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();

    // Exact limit: gamma = 0 must reproduce the habit prior softmax(E) = (0.5, 0.5).
    let (zero, _) = sel.select(0.0, &fx.g, &fx.habit_logits).unwrap();
    assert!(
        (zero.mass.prob(0) - 0.5).abs() <= TOL,
        "got {}",
        zero.mass.prob(0)
    );
    assert!(
        (zero.mass.prob(1) - 0.5).abs() <= TOL,
        "got {}",
        zero.mass.prob(1)
    );

    // Numerical limit: gamma = 1e-6 approaches the habit prior with TV = O(gamma)
    // (TV ≈ gamma * ΔG / 4 ≈ 3.3e-7 here) — far below any planning-driven deviation.
    let tiny = sel.posterior(1e-6, &fx.g, &fx.habit_logits).unwrap();
    let habit_prior = SparseVec::from_logits(&fx.habit_logits).unwrap();
    let tv = tiny.recovers_habit(&habit_prior).unwrap();
    assert!(
        tv < 1e-5,
        "gamma=1e-6 must approach the habit prior, tv={tv}"
    );
    // ...and the deviation shrinks linearly: gamma = 1e-3 is 1000x worse than gamma = 1e-6.
    let mid = sel.posterior(1e-3, &fx.g, &fx.habit_logits).unwrap();
    let tv_mid = mid.recovers_habit(&habit_prior).unwrap();
    assert!(
        tv * 500.0 < tv_mid,
        "TV must shrink linearly in gamma: tv(1e-6)={tv}, tv(1e-3)={tv_mid}"
    );

    // The dedicated limit helper returns the same object as the exact gamma=0 call.
    let limit = sel.limit_gamma_zero(&fx.habit_logits).unwrap();
    for i in 0..2 {
        assert_eq!(limit.mass.prob(i), zero.mass.prob(i));
    }
}

#[test]
fn sec_d_argmax_is_argmin_g_for_every_positive_gamma() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    // Theorem 5.3: argmax q = argmin G for ALL gamma > 0 — sweep seven decades.
    let gammas = [0.001_f64, 0.01, 0.1, 1.0, 10.0, 100.0, 10_000.0];
    let posteriors = sel.posteriors(&gammas, &fx.g, &fx.habit_logits).unwrap();
    assert_eq!(posteriors.len(), gammas.len());
    for (gamma, posterior) in gammas.iter().zip(&posteriors) {
        assert_eq!(posterior.gamma, *gamma);
        assert!(
            posterior.argmax_is_argmin_of_g(),
            "argmax(q) must be argmin(G) at gamma={gamma}"
        );
        assert!(
            posterior.satisfies_theorem_5(),
            "theorem 5 at gamma={gamma}"
        );
        // Lower-G policy always holds strictly more mass (strict inequality in the paper).
        assert!(
            posterior.mass.prob(0) > posterior.mass.prob(1),
            "G=0.2 < G=1.5 must dominate at gamma={gamma}"
        );
    }
}

// ---------------------------------------------------------------------------
// Action marginal (paper.md §11 step 6)
// ---------------------------------------------------------------------------

#[test]
fn action_marginal_sums_to_one_and_matches_first_actions() {
    let model = line_world(4, 3, 0.0, 0).unwrap();
    // Three candidates whose first actions do not bijectively map onto U: two move right,
    // one stays. p(a=1) = q0 + q1, p(a=0) = q2.
    let candidates = vec![
        Policy::new(vec![1, 0]).unwrap(),
        Policy::new(vec![1, 1]).unwrap(),
        Policy::new(vec![0, 1]).unwrap(),
    ];
    let g = vec![0.5_f64, 1.2, 0.9];
    let habit_logits = vec![0.1_f64, -0.2, 0.05];
    let sel = PolicySelector::new(&model, candidates).unwrap();
    let posterior = sel.posterior(3.0, &g, &habit_logits).unwrap();

    let marginal = sel.action_marginal(&posterior).unwrap();
    assert_eq!(marginal.dimension(), sel.n_actions());

    // Sums to one over U (within double tolerance).
    let total: Prob = marginal.iter().map(|(_, p)| p).sum();
    assert!((total - 1.0).abs() <= TOL, "marginal total = {total}");

    // Hand-computed aggregation over first actions.
    let expected_right = posterior.mass.prob(0) + posterior.mass.prob(1);
    let expected_stay = posterior.mass.prob(2);
    assert!((marginal.prob(1) - expected_right).abs() <= 1e-15);
    assert!((marginal.prob(0) - expected_stay).abs() <= 1e-15);

    // The mode action of the marginal is "move right" here (two dominating candidates).
    let (mode, p_mode) = sel.argmax_action(&posterior).unwrap();
    assert_eq!(mode, 1);
    assert!((p_mode - expected_right).abs() <= 1e-15);

    // select() returns exactly (posterior, action_marginal).
    let (via_select, via_select_marginal) = sel.select(3.0, &g, &habit_logits).unwrap();
    assert!((via_select_marginal.prob(1) - marginal.prob(1)).abs() <= 1e-18);
    assert_eq!(via_select.mass.prob(0), posterior.mass.prob(0));
}

#[test]
fn action_marginal_rejects_foreign_posterior() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();

    // A posterior built over a different (3-entry) candidate space must not be marginalised.
    let three = vec![
        Policy::new(vec![1, 0]).unwrap(),
        Policy::new(vec![1, 1]).unwrap(),
        Policy::new(vec![0, 1]).unwrap(),
    ];
    let g3 = vec![0.5_f64, 1.2, 0.9];
    let h3 = vec![0.1_f64, -0.2, 0.05];
    let sel3 = PolicySelector::new(&fx.model, three).unwrap();
    let foreign = sel3.posterior(1.0, &g3, &h3).unwrap();

    assert!(matches!(
        sel.action_marginal(&foreign),
        Err(SelectionError::DimensionMismatch { .. })
    ));
}

// ---------------------------------------------------------------------------
// Dual precision (paper.md Eq. (5)–(6): hat_gamma and bar_gamma for C6)
// ---------------------------------------------------------------------------

#[test]
fn dual_precision_posteriors_are_bit_identical_to_single_calls() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let gammas = [50.0_f64, 1e-6_f64];

    let both = sel.posteriors(&gammas, &fx.g, &fx.habit_logits).unwrap();
    let single_hi = sel.posterior(gammas[0], &fx.g, &fx.habit_logits).unwrap();
    let single_lo = sel.posterior(gammas[1], &fx.g, &fx.habit_logits).unwrap();

    // C6 consumes these as inputs; the dual-precision call must be exactly reproducible.
    for (i, p) in both[0].mass.iter() {
        assert_eq!(p, single_hi.mass.prob(i));
    }
    for (i, p) in both[1].mass.iter() {
        assert_eq!(p, single_lo.mass.prob(i));
    }
    assert_eq!(both[0].entropy, single_hi.entropy);
    assert_eq!(both[1].expected_g(), single_lo.expected_g());
}

// ---------------------------------------------------------------------------
// Interface equivalence (ENGINEERING.md §3 literal vs. production selector)
// ---------------------------------------------------------------------------

#[test]
fn free_functions_equivalent_to_selector() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let gamma = 12.5_f64;

    // select(): same construction as the selector, first gamma in the list.
    let (free_posterior, free_marginal) =
        select(&fx.model, &fx.candidates, &[gamma], &fx.g, &fx.habit_logits).unwrap();
    let (sel_posterior, sel_marginal) = sel.select(gamma, &fx.g, &fx.habit_logits).unwrap();
    assert_eq!(free_posterior.mass.prob(0), sel_posterior.mass.prob(0));
    assert_eq!(free_posterior.mass.prob(1), sel_posterior.mass.prob(1));
    assert_eq!(free_marginal.prob(0), sel_marginal.prob(0));
    assert_eq!(free_marginal.prob(1), sel_marginal.prob(1));

    // select_catalog(): same numbers through the SparseVec habit interface and dense output.
    // The prior p(pi) = softmax(E) is converted back to logits internally, so results match to
    // the softmax->ln roundtrip precision (~1 ulp) rather than bit-exactly.
    let habit_prior = SparseVec::from_logits(&fx.habit_logits).unwrap();
    let (catalog_posterior, catalog_marginal) =
        select_catalog(&fx.model, &fx.candidates, &[gamma], &fx.g, &habit_prior).unwrap();
    assert_eq!(catalog_posterior.dimension(), 2);
    assert!((catalog_posterior.prob(0) - sel_posterior.mass.prob(0)).abs() <= 1e-15);
    assert!((catalog_posterior.prob(1) - sel_posterior.mass.prob(1)).abs() <= 1e-15);
    assert_eq!(catalog_marginal.len(), 2);
    assert!((catalog_marginal[0] - sel_marginal.prob(0)).abs() <= 1e-15);
    assert!((catalog_marginal[1] - sel_marginal.prob(1)).abs() <= 1e-15);
}

#[test]
fn softmax_matches_the_hand_computed_gibbs_definition() {
    // Reference check against the literal definition
    // q(pi_i) = exp(E_i - gamma * G_i) / sum_j exp(E_j - gamma * G_j)
    // computed independently here (the kernel shifts by min(G), a no-op mathematically).
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let (gamma, e0, e1, g0, g1) = (2.0_f64, 0.3_f64, -0.1_f64, 0.7_f64, 1.3_f64);
    let habit = vec![e0, e1];
    let g = vec![g0, g1];

    let posterior = sel.posterior(gamma, &g, &habit).unwrap();
    let l0 = e0 - gamma * g0;
    let l1 = e1 - gamma * g1;
    let z = l0.exp() + l1.exp();
    let q0 = l0.exp() / z;
    let q1 = l1.exp() / z;

    assert!((posterior.mass.prob(0) - q0).abs() <= 1e-14);
    assert!((posterior.mass.prob(1) - q1).abs() <= 1e-14);
    assert!((posterior.mass.prob(0) + posterior.mass.prob(1) - 1.0).abs() <= 1e-15);
}

// ---------------------------------------------------------------------------
// Error paths: every failure is a typed, matched variant
// ---------------------------------------------------------------------------

#[test]
fn error_paths_are_typed() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();

    // Empty candidate set at construction.
    assert!(matches!(
        PolicySelector::new(&fx.model, Vec::new()),
        Err(SelectionError::EmptyPolicySet)
    ));

    // Out-of-range action in a candidate.
    let rogue = vec![Policy::new(vec![7]).unwrap()];
    assert!(matches!(
        PolicySelector::new(&fx.model, rogue),
        Err(SelectionError::Model(_))
    ));

    // Negative precision.
    assert!(matches!(
        sel.posterior(-1e-9, &fx.g, &fx.habit_logits),
        Err(SelectionError::NegativePrecision { gamma: -1e-9 })
    ));

    // Non-finite precision and non-finite G.
    assert!(matches!(
        sel.posterior(f64::NAN, &fx.g, &fx.habit_logits),
        Err(SelectionError::NonFinite {
            quantity: "gamma",
            ..
        })
    ));
    assert!(matches!(
        sel.posterior(1.0, &[0.2, f64::INFINITY], &fx.habit_logits),
        Err(SelectionError::NonFinite { .. })
    ));

    // Length mismatches between G, habit logits, and the candidate set.
    assert!(matches!(
        sel.posterior(1.0, &[0.2], &fx.habit_logits),
        Err(SelectionError::InconsistentLengths { .. })
    ));
    assert!(matches!(
        sel.posterior(1.0, &fx.g, &[0.0]),
        Err(SelectionError::InconsistentLengths { .. })
    ));

    // Empty gamma list in the free function.
    assert!(matches!(
        select(&fx.model, &fx.candidates, &[], &fx.g, &fx.habit_logits),
        Err(SelectionError::EmptyPolicySet)
    ));

    // Catalog literal with a habit prior of the wrong dimension.
    let bad_habit = SparseVec::uniform(3).unwrap();
    assert!(matches!(
        select_catalog(&fx.model, &fx.candidates, &[1.0], &fx.g, &bad_habit),
        Err(SelectionError::DimensionMismatch { .. })
    ));

    // Inverse-CDF sampling with an out-of-range u01 is rejected.
    let posterior = sel.posterior(1.0, &fx.g, &fx.habit_logits).unwrap();
    assert!(matches!(
        sel.sample_policy(&posterior, -0.1),
        Err(SelectionError::Model(_))
    ));
    assert!(matches!(
        sel.sample_action(&posterior, 1.1),
        Err(SelectionError::Model(_))
    ));
}

// ---------------------------------------------------------------------------
// Report audit and end-to-end C4 -> C5 integration
// ---------------------------------------------------------------------------

#[test]
fn report_carries_consistent_theorem_5_audit() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let report = sel.report(50.0, &fx.g, &fx.habit_logits).unwrap();

    assert_eq!(report.gamma, 50.0);
    assert_eq!(report.argmin_g_index, 0);
    assert!(report.concentrated_on_argmin);
    assert!(report.argmax_is_argmin_g);
    // The habit prior is uniform here, so a concentrated posterior is far from it.
    assert!(!report.recovers_habit);
    assert!(report.satisfies_theorem_5());
    assert_eq!(report.selected_action, (0, report.action_marginal.prob(0)));
    assert!(report.posterior.mass.prob(0) > 0.99);

    // Low-gamma report: recovers_habit flips on, concentration off.
    let low = sel.report(0.0, &fx.g, &fx.habit_logits).unwrap();
    assert!(low.recovers_habit);
    assert!(!low.concentrated_on_argmin);
    // Theorem 5.3 still holds: uniform prior is symmetric, but G ordering keeps argmax at argmin.
    assert!(low.argmax_is_argmin_g);
}

#[test]
fn end_to_end_c4_g_values_feed_c5_selection() {
    // Full pipeline exactly as the engine consumes it: C3 roll-out -> C4 G -> C5 softmax.
    let model = epistemic_foraging_world(0.9).unwrap();
    let q0 = model.initial_ref().clone();
    let candidates = vec![
        Policy::new(vec![1]).unwrap(), // forage (epistemic + pragmatic)
        Policy::new(vec![0]).unwrap(), // stay
        Policy::new(vec![1, 0]).unwrap(),
    ];
    let batch = evaluate_policies(&model, &q0, &candidates, &EfeOptions::exact()).unwrap();
    let g = batch.g_values();
    assert_eq!(g.len(), candidates.len());

    let sel = PolicySelector::new(&model, candidates).unwrap();
    // Per-candidate habit logits: the model's per-action habit log-probabilities, summed over
    // each policy's steps (the factorised ln p(pi) of paper.md §7) — exactly what the
    // selector precomputes and exposes via `habits()`.
    let habit_logits = sel.habits().to_vec();
    assert_eq!(habit_logits.len(), g.len());
    let posteriors = sel.posteriors(&[1.0, 20.0], &g, &habit_logits).unwrap();

    // Consistency at both precisions: normalised, Theorem 5, marginal sums to one.
    for posterior in &posteriors {
        let total: Prob = posterior.mass.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() <= TOL);
        assert!(posterior.satisfies_theorem_5());
        let marginal = sel.action_marginal(posterior).unwrap();
        let sum: Prob = marginal.iter().map(|(_, p)| p).sum();
        assert!((sum - 1.0).abs() <= TOL);
    }
    // Highest precision agrees with the C4 argmin.
    let (c4_argmin, _) = batch.argmin().unwrap();
    assert_eq!(posteriors[1].argmax().0, c4_argmin);
}

// ---------------------------------------------------------------------------
// Options plumbing
// ---------------------------------------------------------------------------

#[test]
fn selection_options_clamp_caps_effective_precision() {
    let fx = Fixture::sec_d();
    let sel = PolicySelector::new(&fx.model, fx.candidates.clone())
        .unwrap()
        .with_options(SelectionOptions::exact().with_max_gamma(2.0).unwrap());
    assert!(sel.options().has_max_gamma());
    assert_eq!(sel.options().max_gamma(), Some(2.0));

    // gamma = 1e6 is clamped to 2.0 and must equal the direct gamma = 2.0 result bit-for-bit.
    let (clamped, _) = sel.select(1e6, &fx.g, &fx.habit_logits).unwrap();
    let baseline = PolicySelector::new(&fx.model, fx.candidates.clone()).unwrap();
    let (at_two, _) = baseline.select(2.0, &fx.g, &fx.habit_logits).unwrap();
    assert_eq!(clamped.mass.prob(0), at_two.mass.prob(0));
    assert_eq!(clamped.mass.prob(1), at_two.mass.prob(1));
}
