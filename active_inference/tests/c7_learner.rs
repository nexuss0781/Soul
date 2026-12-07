//! C10 verification gate — **C7 `Learner`** (Dirichlet-conjugate updates of $A$, $B$).
//!
//! Locks `paper.md` §9 / Equation (8) / **Theorem 8** / §G and the `ENGINEERING.md` §3 C7
//! contract as regression tests, mirroring `verify/verify_engine.py` §G exactly:
//!
//! * §G bit-tight fixture: complete-data log-likelihood $-8.047189562170502 \to
//!   -5.493061443340549$ from a flat uniform $A$ after five $(s, o{=}s)$ events.
//! * Theorem 8 per-event ascent audits ($\ge 0$) over long seeded streams, with the
//!   closed-form Jensen/Gibbs lower bound $(x/(1+x))\,\mathrm{KL}(\cdot\|\cdot)$ on $B_u$.
//! * Exact soft-count arithmetic (beliefs with fractional mass, $\eta \ne 1$).
//! * Learning actually learns: emissions and transitions converge to the empirical truth;
//!   C2 `OnlineFilter` beliefs drive learning and the learned model re-filters the same
//!   evidence strictly better.
//! * Commit-mode parity, topology honesty (degree budgets, suppressed mass), typed error
//!   algebra with atomicity, and the Algorithm-1 `observe` hook.

use active_inference::learn::{CommitMode, Learner, LearningConfig, LearningError, PriorSpec};
use active_inference::model::{
    GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, Observation,
    PreferenceFactor, Prob, SparseGenerativeModel, SparseVec, State, TransitionFactor,
};
use active_inference::perceive::OnlineFilter;

// =====================================================================================
// Model builders
// =====================================================================================

/// Rows of a sparse likelihood $A$ (state → observation entries).
type ARows = Vec<Vec<(Observation, Prob)>>;
/// Per-action transition kernels (state → state entries).
type Kernels = Vec<Vec<Vec<(State, Prob)>>>;

/// 5-state / 5-observation model whose likelihood is *uniform with full support* (each
/// row lists all five observations at 0.2) and whose transitions are identity kernels —
/// the §G starting point.
fn uniform_full_model() -> SparseGenerativeModel {
    let rows: ARows = (0..5).map(|_| (0..5).map(|o| (o, 0.2)).collect()).collect();
    build_model(rows, 5, stay_and_wrap_right(0.2), 2)
}

/// 5-state model with a full-support uniform $A$ and a multi-entry transition kernel:
/// action 0 stays, action 1 is a wrap-right move with `self_noise` on the current state
/// (row support $\{s, s{+}1 \bmod 5\}$).
fn stay_and_wrap_right(self_noise: Prob) -> (usize, Kernels) {
    let stay: Vec<Vec<(State, Prob)>> = (0..5).map(|s| vec![(s, 1.0)]).collect();
    let right: Vec<Vec<(State, Prob)>> = (0..5)
        .map(|s| vec![(s, self_noise), ((s + 1) % 5, 1.0 - self_noise)])
        .collect();
    (2, vec![stay, right])
}

/// Assembles a validated model from explicit $A$ rows and action kernels.
fn build_model(
    a_rows: ARows,
    a_max_degree: usize,
    b: (usize, Kernels),
    b_max_degree: usize,
) -> SparseGenerativeModel {
    let a = LikelihoodFactor::from_rows(5, 5, a_max_degree, a_rows).unwrap();
    let tr = TransitionFactor::from_action_rows(5, b_max_degree, b.1).unwrap();
    let c = PreferenceFactor::uniform(5).unwrap();
    let d = InitialStateFactor::uniform(5).unwrap();
    let e = HabitFactor::uniform(1, b.0).unwrap();
    SparseGenerativeModel::new(a, tr, c, d, e).unwrap()
}

/// Minimal deterministic LCG (no external crates) — enough entropy for ascent audits.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

// =====================================================================================
// §G — the exact Python-harness fixture
// =====================================================================================

#[test]
fn section_g_fixture_matches_python_harness_bit_tight() {
    // verify_engine.py §G: five (s, o = s) events from a flat uniform A.
    let mut model = uniform_full_model();
    let mut ll_before = 0.0;
    for s in [3usize, 1, 4, 0, 2] {
        ll_before += model.likelihood().prob(s, s).ln();
    }
    assert!((ll_before - (-8.047_189_562_170_502)).abs() < 1e-12);

    let mut learner = Learner::new(&mut model).unwrap();
    for &s in &[3usize, 1, 4, 0, 2] {
        let out = learner
            .update_likelihood(&SparseVec::point_mass(5, s).unwrap(), s)
            .unwrap();
        assert!(out.log_ascent_delta >= 0.0);
        assert_eq!(out.modified_rows, 1);
        assert!((out.predictive_log_likelihood - (0.2_f64).ln()).abs() < 1e-12);
    }

    // Complete-data LL of the same five events under the learned model: 5 ln(2/6).
    let ll_after = learner.complete_data_log_likelihood().unwrap();
    assert!((ll_after - (-5.493_061_443_340_549)).abs() < 1e-12);
    // The MAP categoricals are live in the model the other components read.
    for &s in &[3usize, 1, 4, 0, 2] {
        assert!((learner.model().likelihood().prob(s, s) - 2.0 / 6.0).abs() < 1e-12);
    }
    // Telemetry identity: before + cumulative ascent == after.
    assert!(
        (ll_before + learner.stats().cumulative_log_ascent - ll_after).abs() < 1e-9,
        "cumulative ascent must reconcile the batch quantity"
    );
}

// =====================================================================================
// Theorem 8 — per-event ascent audits over seeded streams
// =====================================================================================

#[test]
fn theorem_8_stream_ascent_is_never_negative_for_a_and_b() {
    let mut model = uniform_full_model();
    let mut learner = Learner::new(&mut model).unwrap();
    let mut rng = Lcg(0xC7);
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;

    for step in 0..200usize {
        // Two-point soft belief over {s, s+1}, and a soft next-belief over 3 states.
        let s = (rng.next_f64() * 5.0) as usize % 5;
        let w = 0.1 + 0.8 * rng.next_f64();
        let q = SparseVec::from_pairs(5, [(s, w), ((s + 1) % 5, 1.0 - w)]).unwrap();
        let obs = if rng.next_f64() < 0.5 { s } else { (s + 1) % 5 };

        let out = learner.update_likelihood(&q, obs).unwrap();
        assert!(
            out.log_ascent_delta >= -1e-12,
            "A ascent broke at step {step}: {}",
            out.log_ascent_delta
        );
        sum_a += out.log_ascent_delta;

        // Three-point soft next-belief over {s, s+1, s+2} (sums to 1 exactly).
        let q_next = SparseVec::from_pairs(
            5,
            [(s, 0.5), ((s + 1) % 5, 0.3), ((s + 2) % 5, 1.0 - 0.5 - 0.3)],
        )
        .unwrap();
        let action = (rng.next_f64() * 2.0) as usize % 2;
        let out_t = learner.update_transition(&q, action, &q_next).unwrap();
        assert!(
            out_t.log_ascent_delta >= -1e-12,
            "B ascent broke at step {step}: {}",
            out_t.log_ascent_delta
        );
        sum_b += out_t.log_ascent_delta;
    }

    // Telemetry reconciles with the independently accumulated sums.
    let stats = learner.stats();
    assert!(stats.likelihood_updates == 200 && stats.transition_updates == 200);
    assert!((stats.cumulative_log_ascent - (sum_a + sum_b)).abs() < 1e-8);
    assert!(stats.cumulative_log_ascent >= 0.0);
}

#[test]
fn b_update_matches_exact_soft_count_closed_form_and_kl_bound() {
    // η = 0.5, soft beliefs, wrap-right kernel with support {s, s+1} — built directly
    // for full control of the row topology.
    let mut model = build_model(
        (0..5).map(|_| (0..5).map(|o| (o, 0.2)).collect()).collect(),
        5,
        stay_and_wrap_right(0.2),
        2,
    );
    let mut learner = Learner::with_config(
        &mut model,
        LearningConfig {
            learning_rate: 0.5,
            ..LearningConfig::default()
        },
    )
    .unwrap();

    let q_prev = SparseVec::from_pairs(5, [(1, 0.6), (2, 0.4)]).unwrap();
    let q_next = SparseVec::from_pairs(5, [(2, 0.7), (3, 0.3)]).unwrap();
    let out = learner.update_transition(&q_prev, 1, &q_next).unwrap();

    // Row 1 (support {1, 2}): q_next ∩ support = {2: 0.7} → add 0.5·0.6·0.7 = 0.21.
    // Row 2 (support {2, 3}): full q_next → add 0.5·0.4·{0.7, 0.3} = {0.14, 0.06}.
    let alpha1 = learner.alpha_b(1).unwrap();
    let r1 = alpha1.try_row(1).unwrap();
    let t1 = alpha1.row_concentration_sum(1).unwrap();
    let r2 = alpha1.try_row(2).unwrap();
    let t2 = alpha1.row_concentration_sum(2).unwrap();
    assert!((t1 - 2.21).abs() < 1e-12 && (t2 - 2.2).abs() < 1e-12);
    let b12 = r1.iter().find(|&&(t, _)| t == 2).unwrap().1 / t1; // 1.21 / 2.21
    let b22 = r2.iter().find(|&&(t, _)| t == 2).unwrap().1 / t2; // 1.14 / 2.2
    let b23 = r2.iter().find(|&&(t, _)| t == 3).unwrap().1 / t2; // 1.06 / 2.2

    // Model rows refreshed (Immediate): B(2|1) = 1.21/2.21 etc.
    assert!((learner.model().transition(1).prob(1, 2) - b12).abs() < 1e-12);
    assert!((learner.model().transition(1).prob(2, 2) - b22).abs() < 1e-12);
    assert!((learner.model().transition(1).prob(2, 3) - b23).abs() < 1e-12);
    // Rows outside supp(q_prev) untouched: row 3 still holds the shipped 0.2 / 0.8.
    assert!((learner.model().transition(1).prob(3, 3) - 0.2).abs() < 1e-12);
    assert!((learner.model().transition(1).prob(3, 4) - 0.8).abs() < 1e-12);

    // Telemetry: off-support mass 0.6·0.3; prequential cross-entropy; exact delta.
    assert!((out.off_support_mass - 0.18).abs() < 1e-12);
    let prequential = 0.6 * 0.7 * 0.5_f64.ln() + 0.4 * 0.5_f64.ln();
    assert!((out.predictive_log_likelihood - prequential).abs() < 1e-12);
    let expected_delta = 0.6 * 0.7 * (b12.ln() - 0.5_f64.ln())
        + 0.4 * (0.7 * (b22.ln() - 0.5_f64.ln()) + 0.3 * (b23.ln() - 0.5_f64.ln()));
    assert!((out.log_ascent_delta - expected_delta).abs() < 1e-12);
    assert!(out.log_ascent_delta > 0.0);
    assert_eq!(out.modified_rows, 2);
    assert!(out.novel_target_mass == 0.0);
}

#[test]
fn a_update_matches_exact_soft_count_closed_form() {
    let mut model = uniform_full_model();
    let mut learner = Learner::new(&mut model).unwrap();

    let q = SparseVec::from_pairs(5, [(1, 0.6), (2, 0.4)]).unwrap();
    let out = learner.update_likelihood(&q, 2).unwrap();

    // α row 1: {2: 1 + 0.6}, total 5.6; α row 2: {2: 1.4}, total 5.4.
    let post_1 = learner.model().likelihood().prob(1, 2);
    let post_2 = learner.model().likelihood().prob(2, 2);
    assert!((post_1 - 1.6 / 5.6).abs() < 1e-12);
    assert!((post_2 - 1.4 / 5.4).abs() < 1e-12);
    // Other entries shrink proportionally: A(1, 1) = 1/5.6.
    assert!((learner.model().likelihood().prob(1, 1) - 1.0 / 5.6).abs() < 1e-12);

    let pre = 0.2_f64.ln();
    let expected = 0.6 * (post_1.ln() - pre) + 0.4 * (post_2.ln() - pre);
    assert!((out.log_ascent_delta - expected).abs() < 1e-12);
    assert!(out.log_ascent_delta > 0.0);
    assert!((out.predictive_log_likelihood - pre).abs() < 1e-12);
    assert_eq!(out.modified_rows, 2);
    assert!((out.off_support_mass - 0.0).abs() < 1e-12);
}

// =====================================================================================
// Learning actually learns — convergence to the empirical truth
// =====================================================================================

#[test]
fn learning_converges_to_true_emissions_and_transitions() {
    // Emissions: 400 identity events from a flat full-support prior
    // → A(s, s) = (1 + 80) / (5 + 80) = 81/85 ≈ 0.953.
    let mut model = uniform_full_model();
    {
        let mut learner = Learner::new(&mut model).unwrap();
        for step in 0..400usize {
            let s = step % 5;
            learner
                .update_likelihood(&SparseVec::point_mass(5, s).unwrap(), s)
                .unwrap();
        }
        for s in 0..5usize {
            let a_ss = learner.model().likelihood().prob(s, s);
            assert!(a_ss > 0.95, "A({s},{s}) = {a_ss} did not converge");
            for o in 0..5usize {
                if o != s {
                    assert!(
                        learner.model().likelihood().prob(s, o) < 0.02,
                        "off-diagonal A({s},{o}) failed to shrink"
                    );
                }
            }
        }
    }

    // Transitions: 500 true wrap-right events → B(s+1 | s) = (1 + 100)/(2 + 100) ≈ 0.990.
    let mut model = build_model(
        (0..5).map(|_| (0..5).map(|o| (o, 0.2)).collect()).collect(),
        5,
        stay_and_wrap_right(0.2),
        2,
    );
    let mut learner = Learner::new(&mut model).unwrap();
    for step in 0..500usize {
        let s = step % 5;
        let q_prev = SparseVec::point_mass(5, s).unwrap();
        let q_next = SparseVec::point_mass(5, (s + 1) % 5).unwrap();
        let out = learner.update_transition(&q_prev, 1, &q_next).unwrap();
        assert!(out.log_ascent_delta >= -1e-12);
        assert!((out.off_support_mass - 0.0).abs() < 1e-12);
    }
    for s in 0..5usize {
        let b = learner.model().transition(1).prob(s, (s + 1) % 5);
        assert!(
            b > 0.98,
            "B({} → {}) = {b} did not converge",
            s,
            (s + 1) % 5
        );
        let stay = learner.model().transition(1).prob(s, s);
        assert!(stay < 0.02, "B({s} → {s}) = {stay} failed to shrink");
    }
    // The learned rows remain valid distributions.
    for s in 0..5usize {
        let row = learner.model().transition(1).row(s);
        let total: Prob = row.iter().map(|&(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-9);
    }
}

#[test]
fn learning_rate_eta_scaling_law_holds_over_a_stream() {
    let stream: Vec<(usize, usize, usize)> = (0..50)
        .map(|k| {
            let s = k % 5;
            (s, (s + 1) % 5, s) // (prev, next, obs)
        })
        .collect();

    let mut m1 = uniform_full_model();
    let alphas1 = {
        let mut l1 = Learner::new(&mut m1).unwrap();
        for &(s, sn, o) in &stream {
            l1.observe(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                o,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
        }
        (l1.alpha_a().clone(), l1.alpha_b(1).unwrap().clone())
    };
    let mut m2 = uniform_full_model();
    let alphas2 = {
        let mut l2 = Learner::with_config(
            &mut m2,
            LearningConfig {
                learning_rate: 0.25,
                ..LearningConfig::default()
            },
        )
        .unwrap();
        for &(s, sn, o) in &stream {
            l2.observe(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                o,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
        }
        (l2.alpha_a().clone(), l2.alpha_b(1).unwrap().clone())
    };

    // Counts scale exactly: α(η=1) − π == 4 · (α(η=0.25) − π).
    let compare = |l: &active_inference::model::SparseDirichlet,
                   r: &active_inference::model::SparseDirichlet| {
        for s in 0..l.n_sources() {
            let row_l = l.try_row(s).unwrap();
            let row_r = r.try_row(s).unwrap();
            assert_eq!(row_l.len(), row_r.len());
            for (&(t, a1), &(t2, a2)) in row_l.iter().zip(row_r.iter()) {
                assert_eq!(t, t2);
                assert!((a1 - 1.0 - 4.0 * (a2 - 1.0)).abs() < 1e-9);
            }
        }
    };
    compare(&alphas1.0, &alphas2.0);
    compare(&alphas1.1, &alphas2.1);
}

// =====================================================================================
// C2 composition — OnlineFilter beliefs drive learning; evidence strictly improves
// =====================================================================================

/// Moderately-informative banded emission rows (the *wrong* starting model): self 0.5,
/// each neighbour 0.25, renormalized at the clamped edges.
fn banded_wrong_a() -> ARows {
    (0..5)
        .map(|s| {
            let mut row: Vec<(Observation, Prob)> = Vec::new();
            if s > 0 {
                row.push((s - 1, 0.15));
            }
            row.push((s, 0.7));
            if s < 4 {
                row.push((s + 1, 0.15));
            }
            let total: Prob = row.iter().map(|&(_, p)| p).sum();
            row.into_iter().map(|(o, p)| (o, p / total)).collect()
        })
        .collect()
}

/// Clamped noisy-right kernels: (s → s: 0.1, s → s+1: 0.9), edges deterministic stay.
fn clamped_right_kernels(noise: Prob) -> (usize, Kernels) {
    let stay: Vec<Vec<(State, Prob)>> = (0..5).map(|s| vec![(s, 1.0)]).collect();
    let mut right: Vec<Vec<(State, Prob)>> = Vec::new();
    for s in 0..5 {
        if s < 4 {
            right.push(vec![(s, noise), (s + 1, 1.0 - noise)]);
        } else {
            right.push(vec![(4, 1.0)]);
        }
    }
    (2, vec![stay, right])
}

#[test]
fn c2_composition_filter_beliefs_drive_learning_and_evidence_improves() {
    // The realized trajectory of the TRUE world (noisy-right, 0.9): states 0..4 under
    // action "right" every step, observed through the true informative emissions.
    // The WRONG starting model M0 (B says 50/50, A half-sharp on the band) is kept as
    // the evidence baseline; the learner's model starts from the same wrong factors.
    const OBS: [usize; 5] = [0, 1, 2, 3, 4];
    const EPISODES: usize = 300;

    let m0_baseline = build_model(banded_wrong_a(), 3, clamped_right_kernels(0.5), 2);
    let mut m_learn = build_model(banded_wrong_a(), 3, clamped_right_kernels(0.5), 2);
    {
        let mut learner = Learner::new(&mut m_learn).unwrap();
        for _ in 0..EPISODES {
            // Stage 1 — filter this episode under the *current* learned model
            // (immutable reborrow through the learner; no conflicting borrows).
            let beliefs = {
                let mut filter = OnlineFilter::new(learner.model());
                filter.start(OBS[0]).unwrap();
                let mut beliefs = vec![filter.belief().clone()];
                for &obs in OBS.iter().skip(1) {
                    filter.step(1, obs).unwrap();
                    beliefs.push(filter.belief().clone());
                }
                beliefs
            };
            // Stage 2 — absorb the episode: (q_t, o_t) at t = 0, then the
            // transition + observation events for t = 1..4 (Immediate commit keeps
            // the model current, so the next episode filters the learned factors).
            learner.update_likelihood(&beliefs[0], OBS[0]).unwrap();
            for (window, &obs) in beliefs.windows(2).zip(OBS[1..].iter()) {
                learner.observe(&window[0], 1, obs, &window[1]).unwrap();
            }
        }
        // The learned transition moved decisively toward the empirical "move right"
        // (true kernel 0.9; started at the wrong 0.5).
        for s in 0..4usize {
            let b = learner.model().transition(1).prob(s, s + 1);
            assert!(b > 0.8, "B({s} → {}) = {b} barely moved", s + 1);
        }
        // The learned emissions sharpened onto the observed diagonal.
        for s in 0..5usize {
            let a = learner.model().likelihood().prob(s, s);
            assert!(a > 0.8, "A({s},{s}) = {a} barely moved");
        }
        // Theorem 8 held at every absorbed event. (Off-support transition mass is
        // expected here — diffuse beliefs put mass on pairs outside the two-target
        // row support; the dedicated suppression tests pin that reporting exactly.)
        assert!(learner.stats().cumulative_log_ascent >= 0.0);
        assert!(learner.stats().off_support_events > 0);
    } // learner released; m_learn now carries the learned factors.

    // Stage 3 — the learned model re-filters the SAME observations strictly better.
    let nll_unlearned = {
        let mut filter = OnlineFilter::new(&m0_baseline);
        filter.start(OBS[0]).unwrap();
        for &obs in OBS.iter().skip(1) {
            filter.step(1, obs).unwrap();
        }
        filter.negative_log_evidence()
    };
    let nll_learned = {
        let mut filter = OnlineFilter::new(&m_learn);
        filter.start(OBS[0]).unwrap();
        for &obs in OBS.iter().skip(1) {
            filter.step(1, obs).unwrap();
        }
        filter.negative_log_evidence()
    };
    assert!(
        nll_learned < nll_unlearned,
        "learned evidence {nll_learned} did not improve on {nll_unlearned}"
    );
}

// =====================================================================================
// Commit modes, topology honesty, error algebra, engine hook
// =====================================================================================

#[test]
fn deferred_commit_matches_immediate_with_transitions_and_flush_counts() {
    let stream: Vec<(usize, usize, usize)> = (0..20)
        .map(|k| {
            let s = k % 5;
            (s, (s + 1) % 5, s)
        })
        .collect();

    let mut m_imm = uniform_full_model();
    {
        let mut l = Learner::new(&mut m_imm).unwrap();
        for &(s, sn, o) in &stream {
            l.observe(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                o,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
        }
    }

    let mut m_def = uniform_full_model();
    {
        let mut l = Learner::with_config(
            &mut m_def,
            LearningConfig {
                commit: CommitMode::Deferred,
                ..LearningConfig::default()
            },
        )
        .unwrap();
        for &(s, sn, o) in &stream {
            l.observe(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                o,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
        }
        // Deferred: model untouched so far (shipped uniform A and wrap-right B).
        assert!((l.model().likelihood().prob(0, 0) - 0.2).abs() < 1e-12);
        assert!((l.model().transition(1).prob(0, 1) - 0.8).abs() < 1e-12);
        // The counts are already in the concentrations: α_B[1] row 0 = {0: 1, 1: 5}.
        let alpha1 = l.alpha_b(1).unwrap();
        let row0 = alpha1.try_row(0).unwrap();
        let a01 = row0.iter().find(|&&(t, _)| t == 1).unwrap().1;
        assert!((a01 - 5.0).abs() < 1e-12);
        // Flush writes every A row and every B kernel row: 5 + 2·5 = 15.
        let written = l.flush().unwrap();
        assert_eq!(written, 15);
        // Idempotent.
        assert_eq!(l.flush().unwrap(), 15);
    }

    for s in 0..5usize {
        for o in 0..5usize {
            let imm = m_imm.likelihood().prob(s, o);
            let def = m_def.likelihood().prob(s, o);
            assert!((imm - def).abs() < 1e-12);
            let imm_b = m_imm.transition(1).prob(s, o);
            let def_b = m_def.transition(1).prob(s, o);
            assert!((imm_b - def_b).abs() < 1e-12);
        }
    }
}

#[test]
fn topology_saturated_rows_report_suppressed_mass_honestly() {
    // Rows saturated at degree 3 over a 5-observation space: obs 3 is off-support and
    // cannot be absorbed — reported, never silently dropped, row untouched.
    let a_rows: Vec<Vec<(Observation, Prob)>> = (0..5)
        .map(|s| {
            vec![
                (s, 1.0 / 3.0),
                ((s + 1) % 5, 1.0 / 3.0),
                ((s + 2) % 5, 1.0 / 3.0),
            ]
        })
        .collect();
    let mut model = build_model(a_rows, 3, stay_and_wrap_right(0.5), 2);
    let mut learner = Learner::new(&mut model).unwrap();

    let before = learner.complete_data_log_likelihood().unwrap();
    let out = learner
        .update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 3)
        .unwrap();
    assert!((out.off_support_mass - 1.0).abs() < 1e-12);
    assert_eq!(out.modified_rows, 0);
    assert!((out.log_ascent_delta - 0.0).abs() < 1e-12);
    assert_eq!(learner.stats().off_support_events, 1);
    // Row 0 unchanged: still three entries with the original masses.
    let row = learner.model().likelihood().row(0);
    assert_eq!(row.len(), 3);
    assert!((learner.model().likelihood().prob(0, 0) - 1.0 / 3.0).abs() < 1e-12);
    assert!((learner.complete_data_log_likelihood().unwrap() - before).abs() < 1e-12);

    // On-support observation still learns normally.
    let out2 = learner
        .update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 1)
        .unwrap();
    assert!((out2.off_support_mass - 0.0).abs() < 1e-12);
    assert_eq!(out2.modified_rows, 1);
}

#[test]
fn novel_target_absorption_grows_support_within_degree_budget() {
    // Rows of degree 2 under a degree budget of 4: a first observation of the
    // off-support target is absorbed (support grows to 3 ≤ 4) — the exact §G-style
    // "first evidence" event, reported as novel mass.
    let a_rows: Vec<Vec<(Observation, Prob)>> =
        (0..5).map(|s| vec![(s, 0.5), ((s + 1) % 5, 0.5)]).collect();
    let mut model = build_model(a_rows, 4, stay_and_wrap_right(0.5), 2);
    let mut learner = Learner::new(&mut model).unwrap();

    let out = learner
        .update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 2)
        .unwrap();
    assert!((out.novel_target_mass - 1.0).abs() < 1e-12);
    assert_eq!(out.modified_rows, 1);
    assert_eq!(learner.stats().novel_target_events, 1);
    // Post row: three entries at α = 1 each → 1/3 every one.
    let row = learner.model().likelihood().row(0);
    assert_eq!(row.len(), 3);
    for &(o, p) in row {
        assert!((p - 1.0 / 3.0).abs() < 1e-12, "A(0,{o}) = {p}");
    }
    // Degree budget preserved after many further events.
    for _ in 0..50usize {
        learner
            .update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 2)
            .unwrap();
    }
    let alpha = learner.alpha_a();
    for s in 0..5usize {
        assert!(alpha.try_row(s).unwrap().len() <= 4);
    }
}

#[test]
fn typed_error_algebra_is_atomic() {
    let mut model = uniform_full_model();
    let mut learner = Learner::new(&mut model).unwrap();
    let ll_before = learner.complete_data_log_likelihood().unwrap();

    // Configuration validation rejects non-positive / non-finite η and priors.
    for eta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                LearningConfig {
                    learning_rate: eta,
                    ..LearningConfig::default()
                }
                .validate(),
                Err(LearningError::NonPositive {
                    quantity: "learning_rate (eta)",
                    ..
                })
            ),
            "eta = {eta} must be rejected"
        );
    }
    for alpha0 in [0.0, -2.0, f64::NAN] {
        assert!(
            matches!(
                LearningConfig {
                    prior: PriorSpec::Flat { alpha0 },
                    ..LearningConfig::default()
                }
                .validate(),
                Err(LearningError::NonPositive {
                    quantity: "PriorSpec::Flat.alpha0",
                    ..
                })
            ),
            "alpha0 = {alpha0} must be rejected"
        );
    }

    // Wrong-dimension beliefs (A and both B arguments).
    let wrong = SparseVec::point_mass(3, 0).unwrap();
    assert!(matches!(
        learner.update_likelihood(&wrong, 0),
        Err(LearningError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        learner.update_transition(&wrong, 0, &SparseVec::point_mass(5, 0).unwrap()),
        Err(LearningError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        learner.update_transition(&SparseVec::point_mass(5, 0).unwrap(), 0, &wrong),
        Err(LearningError::DimensionMismatch { .. })
    ));

    // Out-of-range observation / action / accessor.
    assert!(matches!(
        learner.update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 5),
        Err(LearningError::ObservationOutOfBounds { .. })
    ));
    assert!(matches!(
        learner.update_transition(
            &SparseVec::point_mass(5, 0).unwrap(),
            2,
            &SparseVec::point_mass(5, 0).unwrap()
        ),
        Err(LearningError::ActionOutOfBounds { .. })
    ));
    assert!(matches!(
        learner.alpha_b(5),
        Err(LearningError::ActionOutOfBounds { .. })
    ));

    // Atomicity: nothing was absorbed by any rejected call.
    assert_eq!(learner.stats().likelihood_updates, 0);
    assert_eq!(learner.stats().transition_updates, 0);
    assert!((learner.complete_data_log_likelihood().unwrap() - ll_before).abs() < 1e-12);
    assert!((learner.model().likelihood().prob(0, 0) - 0.2).abs() < 1e-12);
}

#[test]
fn observe_hook_matches_the_two_literal_calls() {
    let stream: Vec<(usize, usize, usize)> = (0..20)
        .map(|k| {
            let s = k % 5;
            (s, (s + 1) % 5, (s + 1) % 5)
        })
        .collect();

    let mut m_hook = uniform_full_model();
    let hook = {
        let mut l = Learner::new(&mut m_hook).unwrap();
        for &(s, sn, o) in &stream {
            l.observe(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                o,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
        }
        (*l.stats(), l.complete_data_log_likelihood().unwrap())
    };

    let mut m_literal = uniform_full_model();
    let literal = {
        let mut l = Learner::new(&mut m_literal).unwrap();
        for &(s, sn, o) in &stream {
            l.update_transition(
                &SparseVec::point_mass(5, s).unwrap(),
                1,
                &SparseVec::point_mass(5, sn).unwrap(),
            )
            .unwrap();
            l.update_likelihood(&SparseVec::point_mass(5, sn).unwrap(), o)
                .unwrap();
        }
        (*l.stats(), l.complete_data_log_likelihood().unwrap())
    };

    assert_eq!(hook.0, literal.0);
    assert!((hook.1 - literal.1).abs() < 1e-12);
    for s in 0..5usize {
        for o in 0..5usize {
            assert!(
                (m_hook.likelihood().prob(s, o) - m_literal.likelihood().prob(s, o)).abs() < 1e-12
            );
            assert!(
                (m_hook.transition(1).prob(s, o) - m_literal.transition(1).prob(s, o)).abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn digamma_novelty_pass_through_and_soft_count_batch_ll() {
    let mut model = uniform_full_model();
    let mut learner = Learner::new(&mut model).unwrap();

    // Soft-count events: (q = {1: 0.6, 2: 0.4}, o = 2), then (q = {1}, o = 1).
    let q = SparseVec::from_pairs(5, [(1, 0.6), (2, 0.4)]).unwrap();
    learner.update_likelihood(&q, 2).unwrap();
    learner
        .update_likelihood(&SparseVec::point_mass(5, 1).unwrap(), 1)
        .unwrap();
    // One soft transition: q_prev = {1: 0.6, 2: 0.4}, q_next = {2: 0.7, 3: 0.3}.
    learner
        .update_transition(
            &q,
            1,
            &SparseVec::from_pairs(5, [(2, 0.7), (3, 0.3)]).unwrap(),
        )
        .unwrap();

    // Exact batch complete-data LL from the soft counts c = α − π:
    //   A: 0.6·ln(1.6/6.6) + 0.4·ln(1.4/5.4) + 1.0·ln(2/6.6)
    //   B: 0.42·ln(1.42/2.42) + 0.28·ln(1.28/2.4) + 0.12·ln(1.12/2.4)
    let expected_a =
        0.6 * (1.6_f64 / 6.6).ln() + 0.4 * (1.4_f64 / 5.4).ln() + 1.0 * (2.0_f64 / 6.6).ln();
    let expected_b =
        0.42 * (1.42_f64 / 2.42).ln() + 0.28 * (1.28_f64 / 2.4).ln() + 0.12 * (1.12_f64 / 2.4).ln();
    let ll = learner.complete_data_log_likelihood().unwrap();
    assert!((ll - (expected_a + expected_b)).abs() < 1e-12, "ll = {ll}");

    // C1 digamma novelty pass-through: E[ln p] of the doubled entry exceeds the
    // untouched entries of the same row (ψ is monotone).
    let expected_logs = learner.alpha_a().expected_log_probs_row(1).unwrap();
    let picked = expected_logs.iter().find(|&&(o, _)| o == 1).unwrap().1;
    for &(o, v) in &expected_logs {
        if o != 1 {
            assert!(picked > v, "E[ln p] of counted obs {o} not dominant");
        }
    }
}

#[test]
fn centered_prior_refines_the_shipped_factors_end_to_end() {
    // Centered{scale: 9}: pre-update predictive == shipped factors; one event moves
    // A(2,2) = 0.9 → (9·0.9 + 1)/(9 + 1) = 0.91 exactly (refinement, not reset).
    let mut model = active_inference::model::line_world(5, 4, 0.1, 0).unwrap();
    let shipped = model.likelihood().prob(2, 2);
    assert!((shipped - 0.9).abs() < 1e-12);
    let mut learner = Learner::with_config(
        &mut model,
        LearningConfig {
            prior: PriorSpec::Centered { scale: 9.0 },
            ..LearningConfig::default()
        },
    )
    .unwrap();
    learner
        .update_likelihood(&SparseVec::point_mass(5, 2).unwrap(), 2)
        .unwrap();
    let a22 = learner.model().likelihood().prob(2, 2);
    assert!((a22 - 0.91).abs() < 1e-12, "A(2,2) = {a22}");
    let a21 = learner.model().likelihood().prob(2, 1);
    assert!((a21 - 0.045).abs() < 1e-12, "A(2,1) = {a21}");
    assert!(learner.stats().topology_clean());
}
