//! C10: executable regressions for paper.md Appendix A, §A–§K.
//! Reference calculations deliberately use small dense fixtures and do not call
//! production kernels. These tests are numerical evidence, not formal proofs.

use active_inference::affect::Affect;
use active_inference::candidates::{BeamConfig, CandidateGenerator};
use active_inference::efe::{EfeOptions, evaluate_policy};
use active_inference::engine::{ActionRule, Engine, EngineConfig};
use active_inference::learn::{Learner, LearningConfig, PriorSpec};
use active_inference::model::{
    GenerativeModel, LikelihoodFactor, Policy, PreferenceFactor, SparseGenerativeModel, SparseMat,
    SparseVec, TransitionFactor, epistemic_foraging_world, line_world,
};
use active_inference::perceive::{filter_initial_step, filter_step};
use active_inference::predict::rollout;
use active_inference::select::PolicySelector;
use std::f64::consts::LN_2;

const TOL: f64 = 1e-11;

fn close(label: &str, actual: f64, expected: f64) {
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= TOL * (1.0 + expected.abs()),
        "{label}: got {actual}, expected {expected}"
    );
}

// Build a small full-support model independently of the canned worlds.
fn model(a: &[Vec<f64>], b: &[Vec<Vec<f64>>], d: &[f64]) -> SparseGenerativeModel {
    let n = a.len();
    let o = a[0].len();
    let rows = a
        .iter()
        .map(|row| {
            row.iter()
                .copied()
                .enumerate()
                .filter(|(_, p)| *p > 0.0)
                .collect()
        })
        .collect();
    let kernels = b
        .iter()
        .map(|action| {
            action
                .iter()
                .map(|row| {
                    row.iter()
                        .copied()
                        .enumerate()
                        .filter(|(_, p)| *p > 0.0)
                        .collect()
                })
                .collect()
        })
        .collect();
    SparseGenerativeModel::builder()
        .likelihood_matrix(SparseMat::new(n, o, o, rows).unwrap())
        .transitions(TransitionFactor::from_action_rows(n, n, kernels).unwrap())
        .preference_logits(vec![0.0; o])
        .unwrap()
        .initial_distribution(SparseVec::from_dense(d).unwrap())
        .habit_logits(vec![0.0; b.len()])
        .build()
        .unwrap()
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|s| (0..n).map(|t| if s == t { 1.0 } else { 0.0 }).collect())
        .collect()
}
fn policy(steps: &[usize]) -> Policy {
    Policy::new(steps.to_vec()).unwrap()
}
fn eval(m: &SparseGenerativeModel, q: &SparseVec, steps: &[usize]) -> active_inference::PolicyEfe {
    evaluate_policy(m, q, &policy(steps), &EfeOptions::exact()).unwrap()
}

#[test]
fn section_a_vfe_bound_and_gap_against_direct_log_joint() {
    let a = vec![
        vec![0.7, 0.2, 0.1],
        vec![0.1, 0.7, 0.2],
        vec![0.2, 0.1, 0.7],
    ];
    let d = vec![1.0 / 3.0; 3];
    let m = model(&a, &[identity(3)], &d);
    let evidence: f64 = (0..3).map(|s| d[s] * a[s][0]).sum();
    let post: Vec<f64> = (0..3).map(|s| d[s] * a[s][0] / evidence).collect();
    for q in [&post[..], &[0.1, 0.8, 0.1][..], &[1.0, 0.0, 0.0][..]] {
        let report = m
            .variational_free_energy(m.initial_ref(), &SparseVec::from_dense(q).unwrap(), 0)
            .unwrap();
        let direct: f64 = (0..3)
            .filter(|&s| q[s] > 0.0)
            .map(|s| q[s] * (q[s] / (d[s] * a[s][0])).ln())
            .sum();
        let kl: f64 = (0..3)
            .filter(|&s| q[s] > 0.0)
            .map(|s| q[s] * (q[s] / post[s]).ln())
            .sum();
        close("evidence", report.evidence, evidence);
        close("F from joint", report.free_energy, direct);
        close("gap", report.kl_divergence, kl);
        close(
            "F = KL - ln evidence",
            report.free_energy,
            kl - evidence.ln(),
        );
        assert!(report.free_energy >= -evidence.ln() - TOL);
        if q == &post[..] {
            close("equality at posterior", report.free_energy, -evidence.ln());
        } else {
            assert!(report.free_energy > -evidence.ln() + 1e-6);
        }
    }
}

#[test]
fn section_b_filter_and_prediction_against_enumerated_paths() {
    let a = vec![
        vec![0.8, 0.1, 0.1],
        vec![0.1, 0.8, 0.1],
        vec![0.1, 0.1, 0.8],
    ];
    let b = vec![
        vec![
            vec![0.6, 0.3, 0.1],
            vec![0.2, 0.6, 0.2],
            vec![0.1, 0.3, 0.6],
        ],
        vec![
            vec![0.5, 0.3, 0.2],
            vec![0.3, 0.5, 0.2],
            vec![0.2, 0.3, 0.5],
        ],
    ];
    let d = vec![1.0 / 3.0; 3];
    let m = model(&a, &b, &d);
    let first = filter_initial_step(&m, m.initial_ref(), 0).unwrap();
    let second = filter_step(&m, &first.posterior, 0, 2).unwrap();
    let mut j0 = [0.0; 3];
    let mut j1 = [0.0; 3];
    let mut pred2 = [0.0; 3];
    for s in 0..3 {
        j0[s] = d[s] * a[s][0];
        for t in 0..3 {
            j1[t] += d[s] * a[s][0] * b[0][s][t] * a[t][2];
            for (u, slot) in pred2.iter_mut().enumerate() {
                *slot += d[s] * b[0][s][t] * b[1][t][u];
            }
        }
    }
    let z0: f64 = j0.iter().sum();
    let z1: f64 = j1.iter().sum();
    for s in 0..3 {
        close("initial posterior", first.posterior.prob(s), j0[s] / z0);
        close("second posterior", second.posterior.prob(s), j1[s] / z1);
    }
    close(
        "sequence evidence",
        first.log_evidence + second.log_evidence,
        z1.ln(),
    );
    let predictions = rollout(&m, m.initial_ref(), &policy(&[0, 1])).unwrap();
    for (s, p) in pred2.iter().enumerate() {
        close("two-step prediction", predictions[1].prob(s), *p);
    }
}

#[test]
fn section_c_efe_identities_against_posterior_information_gain() {
    let m = line_world(6, 5, 0.15, 0).unwrap();
    let beliefs = [
        m.initial(),
        SparseVec::uniform(6).unwrap(),
        SparseVec::from_dense(&[0.0, 0.3, 0.5, 0.0, 0.2, 0.0]).unwrap(),
    ];
    let mut max_ig: f64 = 0.0;
    for q in beliefs {
        for actions in [[0, 0], [0, 1], [1, 0], [1, 1]] {
            let r = eval(&m, &q, &actions);
            let marginals = rollout(&m, &q, &policy(&actions)).unwrap();
            let mut total = 0.0;
            for (step, qs) in r.steps.iter().zip(&marginals) {
                // Compute posterior KL directly, not from H(O)-H(O|S).
                let mut ig = 0.0;
                let mut risk = 0.0;
                let mut pragmatic = 0.0;
                let mut ambiguity = 0.0;
                for s in 0..6 {
                    for o in 0..m.n_observations() {
                        let a = m.likelihood().prob(s, o);
                        if a > 0.0 {
                            ambiguity -= qs.prob(s) * a * a.ln();
                        }
                    }
                }
                for o in 0..m.n_observations() {
                    let qo: f64 = (0..6).map(|s| qs.prob(s) * m.likelihood().prob(s, o)).sum();
                    if qo == 0.0 {
                        continue;
                    }
                    let preference = m.preference_ref().prob(o);
                    risk += qo * (qo / preference).ln();
                    pragmatic += qo * preference.ln();
                    for s in 0..6 {
                        let joint = qs.prob(s) * m.likelihood().prob(s, o);
                        if joint > 0.0 {
                            ig += joint * (joint / (qo * qs.prob(s))).ln();
                        }
                    }
                }
                let p = step.parts;
                close("risk", p.risk, risk);
                close("ambiguity", p.ambiguity, ambiguity);
                close("pragmatic", p.pragmatic, pragmatic);
                close("posterior KL", p.epistemic, ig);
                close("risk + ambiguity", p.total, p.risk + p.ambiguity);
                close("pragmatic + epistemic", p.total, -p.pragmatic - ig);
                assert!(
                    p.risk >= -TOL
                        && p.ambiguity >= -TOL
                        && p.epistemic >= -TOL
                        && p.pragmatic <= TOL
                        && p.total >= -TOL
                );
                total += p.total;
                max_ig = max_ig.max(ig);
            }
            close("horizon sum", r.g, total);
        }
    }
    assert!(max_ig > 0.001);
}

#[test]
fn section_d_policy_limits_and_nonuniform_habit() {
    let m = line_world(4, 2, 0.15, 1).unwrap();
    let g = [
        eval(&m, m.initial_ref(), &[1]).g,
        eval(&m, m.initial_ref(), &[0]).g,
    ];
    assert!(g[0] < g[1]);
    let selector = PolicySelector::new(&m, vec![policy(&[1]), policy(&[0])]).unwrap();
    let (high, _) = selector.select(50.0, &g, &[0.0, 0.0]).unwrap();
    assert!(high.mass.prob(0) > 0.99);
    let (low, _) = selector.select(0.0, &g, &[0.0, 0.0]).unwrap();
    close("uniform habit", low.mass.prob(0), 0.5);
    let logits = [0.0, 10.0];
    let (habit, _) = selector.select(0.0, &g, &logits).unwrap();
    close(
        "nonuniform habit",
        habit.mass.prob(1),
        1.0 / (1.0 + (-10.0_f64).exp()),
    );
    let (finite, _) = selector.select(0.001, &g, &logits).unwrap();
    assert!(
        finite.mass.prob(1) > finite.mass.prob(0),
        "habit can override G at finite precision"
    );
}

#[test]
fn section_e_ambiguity_penalty() {
    let d = [0.5, 0.5];
    let b = [identity(2)];
    let informative = model(&[vec![0.95, 0.05], vec![0.05, 0.95]], &b, &d);
    let ambiguous = model(&[vec![0.5, 0.5], vec![0.5, 0.5]], &b, &d);
    let gi = eval(&informative, informative.initial_ref(), &[0]).parts;
    let ga = eval(&ambiguous, ambiguous.initial_ref(), &[0]).parts;
    let h = -0.95_f64 * 0.95_f64.ln() - 0.05_f64 * 0.05_f64.ln();
    close("informative EFE", gi.total, h);
    close("ambiguous EFE", ga.total, LN_2);
    assert!(ga.total > gi.total && gi.epistemic > ga.epistemic);
}

#[test]
fn section_f_affective_charge_and_update() {
    let m = line_world(6, 5, 0.15, 4).unwrap();
    let g = [
        eval(&m, m.initial_ref(), &[1]).g,
        eval(&m, m.initial_ref(), &[0]).g,
    ];
    assert!(g[0] < g[1]);
    let expected_g = |gamma: f64| {
        let w = (-gamma * (g[1] - g[0])).exp();
        (g[0] + w * g[1]) / (1.0 + w)
    };
    for inferred in [0.1, 0.3, 1.5] {
        let mut affect = Affect::with_precisions(0.3, inferred).unwrap();
        let ac = affect.charge(&g, &[0.0, 0.0]).unwrap();
        close("charge", ac, expected_g(inferred) - expected_g(0.3));
        if inferred > 0.3 {
            assert!(ac < 0.0);
        } else if inferred < 0.3 {
            assert!(ac > 0.0);
        } else {
            close("equal precisions", ac, 0.0);
        }
        let before = affect.valence();
        affect.commit(0.5, ac).unwrap();
        close("valence update", affect.valence(), before - 0.5 * ac);
        close(
            "precision update",
            affect.expected_precision(),
            0.3 * (-0.5 * ac).exp(),
        );
    }
    close(
        "constant energies",
        Affect::with_precisions(0.3, 1.5)
            .unwrap()
            .charge(&[2.0, 2.0], &[0.0, 0.0])
            .unwrap(),
        0.0,
    );
}

#[test]
fn section_g_dirichlet_observed_data_fixture() {
    let mut m = model(&vec![vec![0.2; 5]; 5], &[identity(5)], &[0.2; 5]);
    let before: f64 = (0..5).map(|s| m.likelihood().prob(s, s).ln()).sum();
    let mut learner = Learner::new(&mut m).unwrap();
    for s in [3, 1, 4, 0, 2] {
        let result = learner
            .update_likelihood(&SparseVec::point_mass(5, s).unwrap(), s)
            .unwrap();
        assert!(result.log_ascent_delta >= -TOL);
    }
    let after: f64 = (0..5)
        .map(|s| learner.model().likelihood().prob(s, s).ln())
        .sum();
    close("before", before, 5.0 * 0.2_f64.ln());
    close("after", after, 5.0 * (1.0_f64 / 3.0).ln());
    close(
        "audit",
        learner.complete_data_log_likelihood().unwrap(),
        after,
    );
    assert!(after > before);
}

#[test]
fn section_g_historical_likelihood_is_not_monotone_for_conflicting_data() {
    // After observing outcome 0, observing outcome 1 raises the current outcome's
    // probability but necessarily reduces that of the previous outcome.
    let mut m = model(&[vec![0.5, 0.5]], &[identity(1)], &[1.0]);
    let mut learner = Learner::new(&mut m).unwrap();
    let belief = SparseVec::point_mass(1, 0).unwrap();
    learner.update_likelihood(&belief, 0).unwrap();
    let old = learner.model().likelihood().prob(0, 0);
    let outcome = learner.update_likelihood(&belief, 1).unwrap();
    let new = learner.model().likelihood().prob(0, 0);
    close("previous outcome before", old, 2.0 / 3.0);
    close("previous outcome after", new, 0.5);
    assert!(new < old && outcome.log_ascent_delta > 0.0);
}

#[test]
fn section_h_bounded_beam_work() {
    // Fixed H,K and action count; count expansions, not scheduler-dependent timings.
    for n in [50, 100, 200, 400, 800] {
        let m = line_world(n, n - 1, 0.15, 0).unwrap();
        let mut generator = CandidateGenerator::new(&m, BeamConfig::new(3, 8).unwrap()).unwrap();
        let q = SparseVec::uniform(n).unwrap();
        let set = generator.generate(&q).unwrap();
        assert!(!set.is_empty() && set.len() <= 8);
        assert_eq!(set.stats.depth, 3);
        assert!(set.stats.max_layer_width <= 8);
        assert!(set.stats.children_evaluated <= 3 * 8 * m.n_actions());
        assert_eq!(set.stats.refine_evaluations, 0);
    }
}

#[test]
fn section_i_sparse_storage() {
    for n in [50, 100, 200, 400, 800, 1000] {
        let m = line_world(n, n - 1, 0.15, 0).unwrap();
        let f = m.footprint();
        let a: usize = m.likelihood().rows().iter().map(Vec::len).sum();
        let b: usize = (0..m.n_actions())
            .flat_map(|u| m.transition(u).rows())
            .map(Vec::len)
            .sum();
        assert_eq!(a, 3 * n - 2);
        assert_eq!(b, n * m.n_actions());
        assert_eq!((f.nnz_a, f.nnz_b), (a, b));
        assert!(m.likelihood().rows().iter().all(|row| row.len() <= 3));
        assert!(
            (0..m.n_actions()).all(|u| m.transition(u).rows().iter().all(|row| row.len() == 1))
        );
    }
}

#[test]
fn section_j_closed_loop_goal_model() {
    let mut m = line_world(6, 5, 0.1, 0).unwrap();
    let config = EngineConfig {
        horizon: 6,
        beam: 64,
        initial_precision: 2.0,
        eta: 0.0,
        action_rule: ActionRule::Argmax,
        ..EngineConfig::default()
    };
    let mut engine = Engine::new(&mut m, config).unwrap();
    let mut state = 0usize;
    let mut trajectory = vec![state];
    for _ in 0..12 {
        let report = engine.step(state).unwrap();
        assert!(report.g.iter().all(|x| x.is_finite()));
        assert!(report.learning.likelihood.log_ascent_delta >= -TOL);
        state = if report.action == 0 {
            state.saturating_sub(1)
        } else {
            (state + 1).min(5)
        };
        trajectory.push(state);
    }
    assert_eq!(&trajectory[..6], &[0, 1, 2, 3, 4, 5]);
    assert_eq!(state, 5);
    assert!(engine.step(state).unwrap().belief.prob(5) > 0.5);
}

#[test]
fn section_k_epistemic_foraging_model() {
    let config = EngineConfig {
        horizon: 1,
        beam: 2,
        action_rule: ActionRule::Argmax,
        ..EngineConfig::default()
    };
    let mut m = epistemic_foraging_world(0.9).unwrap();
    let mut engine = Engine::new(&mut m, config).unwrap();
    let r = engine.step(0).unwrap();
    let amb = r.policies.iter().position(|p| p.steps() == [0]).unwrap();
    let inf = r.policies.iter().position(|p| p.steps() == [1]).unwrap();
    let h = -0.9_f64 * 0.9_f64.ln() - 0.1_f64 * 0.1_f64.ln();
    close("ambiguous G", r.g[amb], LN_2);
    close("informative G", r.g[inf], h);
    close("information gain", r.parts[inf].epistemic, LN_2 - h);
    close("ambiguous information gain", r.parts[amb].epistemic, 0.0);
    assert_eq!(r.action, 1);
    assert!(r.g[inf] < r.g[amb]);
    let mut m = epistemic_foraging_world(0.9).unwrap();
    let mut known =
        Engine::with_belief(&mut m, SparseVec::point_mass(4, 0).unwrap(), config).unwrap();
    assert!(
        known
            .step(0)
            .unwrap()
            .parts
            .iter()
            .all(|p| p.epistemic.abs() < TOL)
    );
}

// ---------------------------------------------------------------------------
// §D (corrected): habit-compensated precision threshold — Theorem 5 parts 3–4
// ---------------------------------------------------------------------------

#[test]
fn section_d_habit_compensated_precision_threshold() {
    use active_inference::select::habit_threshold;
    let m = line_world(4, 2, 0.15, 1).unwrap();
    let g = [
        eval(&m, m.initial_ref(), &[1]).g,
        eval(&m, m.initial_ref(), &[0]).g,
    ];
    assert!(g[0] < g[1]);
    // Strong habit on the *worse* policy: gamma_thr = (E1 - E0) / (G1 - G0).
    let habit = [0.0, 10.0];
    let thr = habit_threshold(&g, &habit).unwrap();
    close("threshold", thr, 10.0 / (g[1] - g[0]));
    let selector = PolicySelector::new(&m, vec![policy(&[1]), policy(&[0])]).unwrap();

    // Below the threshold: habit overrides G — the mode is NOT a minimiser, exactly
    // as the corrected Theorem 5 part 3 predicts (this is the counterexample to the
    // old unconditional claim).
    let gamma_lo = thr * 0.5;
    let (low, _) = selector.select(gamma_lo, &g, &habit).unwrap();
    assert!(
        !low.argmax_is_argmin_of_g(),
        "habit must override G below the threshold"
    );
    assert!(
        low.theorem_5_holds().unwrap(),
        "equivalence must hold below"
    );
    assert!(low.satisfies_theorem_5());

    // Above the threshold: every mode is a minimiser of G.
    let gamma_hi = thr * 2.0;
    let (high, _) = selector.select(gamma_hi, &g, &habit).unwrap();
    assert!(high.argmax_is_argmin_of_g(), "min-G mode above threshold");
    assert!(high.theorem_5_holds().unwrap());
    assert!(high.satisfies_theorem_5());
    // Quantitative concentration bound (part 4) at the operative precision.
    assert!(high.concentration_bound_holds().unwrap());

    // Report carries the threshold.
    let report = selector.report(gamma_hi, &g, &habit).unwrap();
    close("report threshold", report.habit_threshold, thr);
    assert!(report.satisfies_theorem_5());

    // Uniform habit: gamma_thr = 0, so the classical claim is the uniform-habit
    // corollary — every positive precision selects a minimum-G policy.
    let uniform = [0.0, 0.0];
    close(
        "uniform threshold",
        habit_threshold(&g, &uniform).unwrap(),
        0.0,
    );
    for gamma in [0.001, 0.1, 1.0, 50.0, 10_000.0] {
        let (post, _) = selector.select(gamma, &g, &uniform).unwrap();
        assert!(
            post.argmax_is_argmin_of_g(),
            "uniform habit at gamma={gamma}"
        );
        assert!(post.theorem_5_holds().unwrap());
    }

    // Sharp limit with a tied minimum: mass is the *habit-weighted* Gibbs over the
    // minimiser set, not a uniform share (Theorem 5 part 2).
    let g_tied = [1.0, 1.0, 2.0];
    let habit_tied = [0.0, 2.0_f64.ln(), 0.0];
    let (limit, _) = {
        let sel3 =
            PolicySelector::new(&m, vec![policy(&[1]), policy(&[0]), policy(&[1, 1])]).unwrap();
        sel3.limit_gamma_infinity(&g_tied, &habit_tied).unwrap();
        (sel3.limit_gamma_infinity(&g_tied, &habit_tied).unwrap(), ())
    };
    close("limit mass 0", limit.mass.prob(0), 1.0 / 3.0);
    close("limit mass 1", limit.mass.prob(1), 2.0 / 3.0);
    close("limit mass 2", limit.mass.prob(2), 0.0);
    // Unique minimum: the limit is the point mass delta_{pi_*} (part 2).
    let (unique, _) = {
        let sel2 = PolicySelector::new(&m, vec![policy(&[1]), policy(&[0])]).unwrap();
        (sel2.limit_gamma_infinity(&g, &[0.0, 0.0]).unwrap(), ())
    };
    close("unique limit point mass", unique.mass.prob(0), 1.0);
}

// ---------------------------------------------------------------------------
// §F (corrected): Sign Lemma exact form — integral identity, Lipschitz bound,
// strictness with degeneracies (Theorem 6 parts 2–4)
// ---------------------------------------------------------------------------

#[test]
fn section_f_sign_lemma_exact_form() {
    let m = line_world(6, 5, 0.15, 4).unwrap();
    let g = [
        eval(&m, m.initial_ref(), &[1]).g,
        eval(&m, m.initial_ref(), &[0]).g,
    ];
    let habit = [0.0, 0.0];
    let (bar, hat) = (0.3, 1.5);
    let affect = Affect::with_precisions(bar, hat).unwrap();
    let ac = affect.charge(&g, &habit).unwrap();

    // (a) Variance integral: AC = -∫ Var_{q_t}(G) dt (midpoint quadrature).
    let var_at = |t: f64| {
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        let w0 = (-t * (g[0] - g_min)).exp();
        let w1 = (-t * (g[1] - g_min)).exp();
        let z = w0 + w1;
        let (p0, p1) = (w0 / z, w1 / z);
        let mean = p0 * g[0] + p1 * g[1];
        p0 * (g[0] - mean).powi(2) + p1 * (g[1] - mean).powi(2)
    };
    let n = 8000usize;
    let dt = (hat - bar) / n as f64;
    let integral: f64 = (0..n)
        .map(|k| -var_at(bar + (k as f64 + 0.5) * dt) * dt)
        .sum();
    assert!(
        (ac - integral).abs() < 1e-6,
        "variance integral: got {ac}, expected {integral}"
    );

    // (b) Popoviciu-Lipschitz bound |AC| <= |dh| * range^2 / 4 for every pair.
    for (b, h) in [(0.1, 0.4), (0.4, 0.1), (0.05, 30.0), (1.0, 1.0)] {
        let a = Affect::with_precisions(b, h).unwrap();
        let charge = a.charge(&g, &habit).unwrap();
        let bound = a.charge_bound(&g).unwrap();
        let range = g
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .abs()
            .max(g.iter().copied().fold(f64::NEG_INFINITY, f64::max).abs());
        let _ = range;
        let g_max = g.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        close(
            "popoviciu bound",
            bound,
            (h - b).abs() * (g_max - g_min).powi(2) / 4.0,
        );
        assert!(charge.abs() <= bound + 1e-12, "|AC| must obey the bound");
        assert!(a.satisfies_strict_sign_lemma(&g, &habit).unwrap());
    }

    // (c) The only degeneracies: constant energies (AC = 0 for any precision pair)
    // and equal precisions (AC = 0 for any energies) — no strict sign there.
    let constant = [2.0, 2.0];
    let more = Affect::with_precisions(0.3, 1.5).unwrap();
    close(
        "constant energies",
        more.charge(&constant, &habit).unwrap(),
        0.0,
    );
    assert!(more.satisfies_strict_sign_lemma(&constant, &habit).unwrap());
    close("constant bound", more.charge_bound(&constant).unwrap(), 0.0);
    let same = Affect::with_precisions(0.3, 0.3).unwrap();
    close("equal precisions", same.charge(&g, &habit).unwrap(), 0.0);
    assert!(same.satisfies_strict_sign_lemma(&g, &habit).unwrap());
}

// ---------------------------------------------------------------------------
// §G (corrected): strong consistency of the Dirichlet posterior mean
// ---------------------------------------------------------------------------

#[test]
fn section_g_posterior_mean_is_strongly_consistent() {
    // One row, true categorical theta, i.i.d. observations: p_N -> theta a.s.
    let theta = [0.7, 0.3];
    let mut m = model(&[vec![0.5, 0.5]], &[identity(1)], &[1.0]);
    let mut learner = Learner::new(&mut m).unwrap();
    let belief = SparseVec::point_mass(1, 0).unwrap();
    let mut state = 0x2468_ACE1u64;
    let mut counts = [0usize; 2];
    let n = 20_000usize;
    for i in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (state >> 11) as f64 / (1u64 << 53) as f64;
        let obs = usize::from(u >= theta[0]); // P(obs=0) = theta[0] = 0.7
        counts[obs] += 1;
        let out = learner.update_likelihood(&belief, obs).unwrap();
        assert!(out.log_ascent_delta >= -TOL, "per-event ascent at step {i}");
    }
    // Posterior mean (the refreshed model row) vs the empirical frequency vs theta.
    let mean = [
        learner.model().likelihood().prob(0, 0),
        learner.model().likelihood().prob(0, 1),
    ];
    let empirical = [counts[0] as f64 / n as f64, counts[1] as f64 / n as f64];
    assert!(
        (empirical[0] - theta[0]).abs() < 0.02,
        "empirical frequency must track theta (SLLN): {empirical:?}"
    );
    for o in 0..2 {
        assert!(
            (mean[o] - theta[o]).abs() < 0.02,
            "posterior mean must converge to theta: got {mean:?}"
        );
        assert!((mean[o] - empirical[o]).abs() < 0.01);
    }
    // KL(theta || p_N) -> 0 (the global guarantee that replaces finite-history
    // monotonicity: a conflicting stream cannot stop the estimator converging).
    let kl: f64 = (0..2).map(|o| theta[o] * (theta[o] / mean[o]).ln()).sum();
    assert!(kl < 1e-3, "KL(theta || p_N) must vanish, got {kl}");
}

// ---------------------------------------------------------------------------
// §H (corrected): deterministic per-cycle work bound — Theorem 9 as counted
// ---------------------------------------------------------------------------

#[test]
fn section_h_cycle_work_bound_is_linear_and_respected() {
    // Full production cycles: measured structural visits never exceed the closed-form
    // Theorem 9 bound, and the bound itself is affine in the support (linearity is a
    // property of the formula, not of wall-clock timing).
    let mut bounds = Vec::new();
    for n in [50usize, 100, 200, 400, 800] {
        let m = line_world(n, n - 1, 0.15, 0).unwrap();
        let closed = active_inference::theorem9_bound(&m.footprint(), 8, 3, 0, 0);
        bounds.push(closed);
        let n_actions = m.n_actions();
        let mut m = m;
        let config = EngineConfig {
            horizon: 3,
            beam: 8,
            action_rule: ActionRule::Argmax,
            ..EngineConfig::default()
        };
        let mut engine = Engine::new(&mut m, config).unwrap();
        let mut state = 0usize;
        for step in 0..5 {
            let report = engine.step(state).unwrap();
            let w = report.work;
            assert!(
                w.within_theorem9_bound(),
                "n={n} step={step}: visits {} > bound {}",
                w.total_entries(),
                w.theorem9_bound()
            );
            assert_eq!(w.theorem9_bound(), closed, "bound must be design-fixed");
            // Measured beam work stays inside the structural caps.
            assert!(w.beam_steps as usize <= 3 * 8 * n_actions + 8 * 3);
            assert!(w.candidates <= 8);
            // Visits per support unit is O(1) (the linear regime).
            let per_unit = w.visits_per_support_unit();
            assert!(
                per_unit > 10.0 && per_unit < 1000.0,
                "W/n out of band at n={n}: {per_unit}"
            );
            state = if report.action == 0 {
                state.saturating_sub(1)
            } else {
                (state + 1).min(n - 1)
            };
        }
    }
    // Affine closed form on doubling sizes: first differences double exactly.
    let d1: Vec<i128> = bounds
        .windows(2)
        .map(|w| w[1] as i128 - w[0] as i128)
        .collect();
    for pair in d1.windows(2) {
        assert_eq!(
            pair[1],
            2 * pair[0],
            "Theorem 9 bound must be affine: {d1:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// §L: reward and punishment — pre-linguistic value learning (production engine)
// ---------------------------------------------------------------------------

/// 2 sites x 2 actions x 2 observations; shipped A uniform (does not know which
/// site is good), B known, preference for the good observation.
fn reward_world_verify() -> SparseGenerativeModel {
    let a = LikelihoodFactor::from_rows(
        2,
        2,
        2,
        vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.5), (1, 0.5)]],
    )
    .unwrap();
    let b = TransitionFactor::from_action_rows(
        2,
        1,
        vec![
            vec![vec![(0, 1.0)], vec![(0, 1.0)]],
            vec![vec![(1, 1.0)], vec![(1, 1.0)]],
        ],
    )
    .unwrap();
    let c = PreferenceFactor::goal_seeking(2, 1, 6.0, -6.0).unwrap();
    SparseGenerativeModel::builder()
        .likelihood(a)
        .transitions(b)
        .preferences(c)
        .initial_distribution(SparseVec::point_mass(2, 0).unwrap())
        .habit_logits(vec![0.0, 0.0])
        .build()
        .unwrap()
}

fn lesson_engine_config() -> EngineConfig {
    EngineConfig {
        horizon: 3,
        beam: 8,
        action_rule: ActionRule::Sample { seed: 0x5EED },
        learning: LearningConfig {
            prior: PriorSpec::Flat { alpha0: 1.0 },
            ..LearningConfig::default()
        },
        ..EngineConfig::default()
    }
}

fn lesson_splitmix(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn section_l_reward_and_punishment_learning() {
    let mut model = reward_world_verify();
    let good_lean_before = model.likelihood().prob(0, 1);
    let good_rich_before = model.likelihood().prob(1, 1);
    close("ignorant A lean", good_lean_before, 0.5);
    close("ignorant A rich", good_rich_before, 0.5);
    let mut engine = Engine::new(&mut model, lesson_engine_config()).unwrap();

    let mut rng = 0xD00D_u64;
    let mut early_good = 0usize;
    let mut early_total = 0usize;
    let mut late_good = 0usize;
    let mut late_total = 0usize;
    let episodes = 40;
    for ep in 0..episodes {
        engine.reset();
        let mut state = 0usize;
        // true A: lean site yields the bad observation w.p. 0.9, rich the good one.
        let mut obs = usize::from(
            lesson_splitmix(&mut rng)
                >= if state == 1 {
                    (0.9_f64 * u64::MAX as f64) as u64
                } else {
                    (0.1_f64 * u64::MAX as f64) as u64
                },
        ) ^ 1;
        for _ in 0..8 {
            let report = engine.step(obs).unwrap();
            assert!(report.work.within_theorem9_bound());
            state = report.action;
            obs = usize::from(
                lesson_splitmix(&mut rng)
                    >= if state == 1 {
                        (0.9_f64 * u64::MAX as f64) as u64
                    } else {
                        (0.1_f64 * u64::MAX as f64) as u64
                    },
            ) ^ 1;
            if ep < 5 {
                early_good += usize::from(obs == 1);
                early_total += 1;
            }
            if ep >= episodes - 5 {
                late_good += usize::from(obs == 1);
                late_total += 1;
            }
        }
    }

    // The likelihood model now encodes value: rich site good, lean site bad.
    let good_lean = engine.model().likelihood().prob(0, 1);
    let good_rich = engine.model().likelihood().prob(1, 1);
    assert!(
        good_rich > 0.75,
        "A(good|rich) must be learned, got {good_rich}"
    );
    assert!(
        good_lean < 0.25,
        "A(good|lean) must be learned, got {good_lean}"
    );

    // Expected free energy now ranks foraging strictly above resting.
    let rest = evaluate_policy(
        engine.model(),
        engine.model().initial_ref(),
        &policy(&[0]),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    let forage = evaluate_policy(
        engine.model(),
        engine.model().initial_ref(),
        &policy(&[1]),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    assert!(
        rest - forage > 0.5,
        "foraging must win on EFE, got {}",
        rest - forage
    );

    // Behaviour: reward collection rises from ignorance-driven chance to exploitation.
    let early = early_good as f64 / early_total as f64;
    let late = late_good as f64 / late_total as f64;
    assert!(late > 0.8, "late reward rate must exceed 80%, got {late}");
    assert!(late >= early, "learning must not hurt reward collection");
}

// ---------------------------------------------------------------------------
// §M: causality — contingency learning of action->effect transitions
// ---------------------------------------------------------------------------

/// Machine world: A exact (lit <=> on), B ignorant on the off-row (both actions
/// believed to do nothing with probability 1/2), preference for the lit outcome.
fn causality_world_verify() -> SparseGenerativeModel {
    let a = LikelihoodFactor::from_rows(2, 2, 1, vec![vec![(0, 1.0)], vec![(1, 1.0)]]).unwrap();
    let b = TransitionFactor::from_action_rows(
        2,
        2,
        vec![
            vec![vec![(0, 0.5), (1, 0.5)], vec![(1, 1.0)]],
            vec![vec![(0, 0.5), (1, 0.5)], vec![(1, 1.0)]],
        ],
    )
    .unwrap();
    let c = PreferenceFactor::goal_seeking(2, 1, 3.0, 0.0).unwrap();
    SparseGenerativeModel::builder()
        .likelihood(a)
        .transitions(b)
        .preferences(c)
        .initial_distribution(SparseVec::point_mass(2, 0).unwrap())
        .habit_logits(vec![0.0, 0.0])
        .build()
        .unwrap()
}

#[test]
fn section_m_causal_transition_learning() {
    let mut model = causality_world_verify();
    close("ignorant B press", model.transition(1).prob(0, 1), 0.5);
    close("ignorant B wait", model.transition(0).prob(0, 1), 0.5);
    let mut engine = Engine::new(&mut model, lesson_engine_config()).unwrap();

    let mut rng = 0xC0FFEE_u64;
    let mut early_lit = 0usize;
    let mut early_total = 0usize;
    let mut late_lit = 0usize;
    let mut late_total = 0usize;
    let episodes = 40;
    for ep in 0..episodes {
        engine.reset();
        let mut state = 0usize;
        let mut obs = state; // exact: lit <=> on
        for _ in 0..8 {
            let report = engine.step(obs).unwrap();
            let action = report.action;
            // Environment: press lights an off machine w.p. 0.9; wait is inert.
            if action == 1 && state == 0 {
                state = usize::from(lesson_splitmix(&mut rng) < (0.9_f64 * u64::MAX as f64) as u64);
            }
            obs = state;
            if ep < 5 {
                early_lit += usize::from(obs == 1);
                early_total += 1;
            }
            if ep >= episodes - 5 {
                late_lit += usize::from(obs == 1);
                late_total += 1;
            }
        }
    }

    // Contingency learned: pressing causes the light, waiting does not.
    let b_press = engine.model().transition(1).prob(0, 1);
    let b_wait = engine.model().transition(0).prob(0, 1);
    assert!(
        b_press > 0.75,
        "B(on|off,press) must be learned, got {b_press}"
    );
    assert!(
        b_wait < 0.30,
        "B(on|off,wait) must stay inert, got {b_wait}"
    );
    assert!(
        b_press - b_wait > 0.5,
        "causal contrast must be learned, got {}",
        b_press - b_wait
    );

    // Expected free energy now ranks pressing strictly above waiting from OFF.
    let wait = evaluate_policy(
        engine.model(),
        engine.model().initial_ref(),
        &policy(&[0]),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    let press = evaluate_policy(
        engine.model(),
        engine.model().initial_ref(),
        &policy(&[1]),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    assert!(
        wait - press > 0.2,
        "pressing must win on EFE from OFF, got {}",
        wait - press
    );

    // Behaviour: the machine stays lit late in training.
    let late = late_lit as f64 / late_total as f64;
    assert!(late > 0.7, "late lit rate must exceed 70%, got {late}");
    let early = early_lit as f64 / early_total as f64;
    assert!(late >= early, "learning must not dim the machine");
}

#[test]
#[ignore = "opt-in timing smoke test; timings are machine and load dependent"]
fn section_h_wall_clock_smoke() {
    use std::hint::black_box;
    use std::time::Instant;
    let mut times = Vec::new();
    for n in [50, 100, 200, 400, 800] {
        let m = line_world(n, n - 1, 0.15, 0).unwrap();
        let q = SparseVec::uniform(n).unwrap();
        let policies: Vec<_> = (0..8)
            .map(|i| policy(&[i & 1, (i >> 1) & 1, (i >> 2) & 1]))
            .collect();
        let options = EfeOptions::exact();
        let run = || {
            for p in &policies {
                black_box(evaluate_policy(&m, &q, p, &options).unwrap());
            }
        };
        for _ in 0..5 {
            run();
        }
        let start = Instant::now();
        for _ in 0..100 {
            run();
        }
        times.push(start.elapsed().as_secs_f64());
    }
    let ratio = times[4] / times[0];
    eprintln!("§H timings (100 iterations, seconds): {times:?}; 16x ratio={ratio:.2}");
    assert!(
        ratio < 32.0,
        "timing smoke failed; rerun on an idle host before drawing conclusions"
    );
}
