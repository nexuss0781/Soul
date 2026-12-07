//! Integration tests for **C6 EmotionEngine** (`paper.md` §8, Eqs. (5)–(8), Theorems 6–7;
//! `ENGINEERING.md` §3 C6; `paper.md` §11 step 5).
//!
//! These are black-box tests over the crate's public API only. They mirror the §F
//! verification harness (`verify/verify_engine.py` §F) and prove the **end-to-end cross-connect**
//! between the two shipped affective subsystems:
//!
//! - **Discrete affect in isolation** (`affect`): the dual-precision state `(γ̄, γ̂)`, the
//!   affective charge `AC = (q_γ̂ − q_γ̄)·G`, the Sign Lemma (Theorem 6), and the valence update
//!   `γ̄ ← γ̄·exp(−η·AC)` (Theorem 7) — with the exact §F numbers
//!   (`AC = −0.0738 → 0.3113`, `AC = +2.4497 → 0.0881`).
//! - **Cross-connect** (`emotion_coupling`): the discrete valence drives the shipped continuous
//!   `emotion_engine` (top-down forcing + measurement) and the continuous felt precision reads
//!   back as the inferred precision `γ̂` (bottom-up) — a two-way bridge with finite telemetry,
//!   shrinking posterior uncertainty, and the Sign Lemma holding every step.
//! - **End-to-end** (`engine`): the closed control loop perceive → predict → EFE → emotion →
//!   select → act with C6 live, including the exact §F line-world fixture and the proof that
//!   the post-emotion precision `γ̄` is what shapes the policy posterior.

use active_inference::affect::{Affect, AffectError, ValenceDirection};
use active_inference::efe::{EfeOptions, evaluate_policies};
use active_inference::emotion_coupling::{
    CouplingConfig, CouplingError, EmotionCoupling, default_affective_params,
};
use active_inference::engine::{EmotionAgent, EmotionAgentConfig, enumerate_policies};
use active_inference::model::{GenerativeModel, Policy, Prob, line_world};
use active_inference::select::PolicySelector;

const TOL: Prob = 1e-9;

// ---------------------------------------------------------------------------
// §F fixture: exact numbers from verify/verify_engine.py §F / paper.md §8
// ---------------------------------------------------------------------------

/// The §F line world: `build_line_world(S=6, goal_state=5, start_state=4)`, policies
/// `[(1,), (0,)]` (right reaches the goal, left moves away), uniform habit logits `(0, 0)`.
struct SecFFixture {
    g: Vec<Prob>,
    habit_logits: Vec<Prob>,
}

impl SecFFixture {
    fn new() -> Self {
        let model = line_world(6, 5, 0.15, 4).unwrap();
        let candidates = vec![Policy::new(vec![1]).unwrap(), Policy::new(vec![0]).unwrap()];
        let batch = evaluate_policies(
            &model,
            model.initial_ref(),
            &candidates,
            &EfeOptions::exact(),
        )
        .unwrap();
        Self {
            g: batch.g_values(),
            habit_logits: vec![0.0, 0.0],
        }
    }
}

#[test]
fn sec_f_g_values_match_python_harness() {
    let fx = SecFFixture::new();
    // verify_engine.py §F: Gs = [1.6216216319273904, 20.00000001030577].
    assert!(
        (fx.g[0] - 1.621_621_631_927_390_4).abs() < 1e-9,
        "G(right) must match §F, got {}",
        fx.g[0]
    );
    assert!(
        (fx.g[1] - 20.000_000_010_305_77).abs() < 1e-6,
        "G(left) must match §F, got {}",
        fx.g[1]
    );
    assert!(fx.g[0] < fx.g[1], "lower-G policy must be 'right'");
}

#[test]
fn sec_f_affective_charge_matches_paper_exactly() {
    let fx = SecFFixture::new();

    // More confident: γ̄ = 0.3, γ̂ = 1.5 ⇒ AC = −0.0738025173.
    let hi = Affect::with_precisions(0.3, 1.5).unwrap();
    let ac_hi = hi.charge(&fx.g, &fx.habit_logits).unwrap();
    assert!(
        (ac_hi - (-0.073_802_517_304_829_41)).abs() < 1e-9,
        "AC(hi) must equal §F −0.0738, got {ac_hi}"
    );
    assert!(ac_hi < -1e-9, "AC must be negative when γ̂ > γ̄");

    // Less confident: γ̂ = 0.1 ⇒ AC = +2.4496813129.
    let lo = Affect::with_precisions(0.3, 0.1).unwrap();
    let ac_lo = lo.charge(&fx.g, &fx.habit_logits).unwrap();
    assert!(
        (ac_lo - 2.449_681_312_933_88).abs() < 1e-9,
        "AC(lo) must equal §F +2.4497, got {ac_lo}"
    );
    assert!(ac_lo > 1e-9, "AC must be positive when γ̂ < γ̄");
}

#[test]
fn sec_f_valence_update_closed_form() {
    let fx = SecFFixture::new();
    let eta = 0.5;

    // γ̄_{t+1} = 0.3 · exp(−0.5 · (−0.0738)) = 0.3113 (valence rises).
    let mut hi = Affect::with_precisions(0.3, 1.5).unwrap();
    let ac_hi = hi.charge(&fx.g, &fx.habit_logits).unwrap();
    let v_hi = hi.commit(eta, ac_hi).unwrap();
    assert!(
        (hi.expected_precision() - 0.311_277_168_806_823_16).abs() < 1e-12,
        "γ̄ must update to §F 0.3113, got {}",
        hi.expected_precision()
    );
    assert!((v_hi - 0.311_277_168_806_823_16f64.ln()).abs() < 1e-12);
    assert!(v_hi > 0.3f64.ln(), "valence must rise when AC < 0");

    // γ̄_{t+1} = 0.3 · exp(−0.5 · 2.4497) = 0.0881 (valence falls).
    let mut lo = Affect::with_precisions(0.3, 0.1).unwrap();
    let ac_lo = lo.charge(&fx.g, &fx.habit_logits).unwrap();
    let v_lo = lo.commit(eta, ac_lo).unwrap();
    assert!(
        (lo.expected_precision() - 0.088_141_353_732_861_35).abs() < 1e-12,
        "γ̄ must update to §F 0.0881, got {}",
        lo.expected_precision()
    );
    assert!((v_lo - 0.088_141_353_732_861_35f64.ln()).abs() < 1e-12);
    assert!(v_lo < 0.3f64.ln(), "valence must fall when AC > 0");
}

// ---------------------------------------------------------------------------
// Theorem 6 (Sign Lemma) and Theorem 7 (valence direction)
// ---------------------------------------------------------------------------

#[test]
fn theorem_6_sign_lemma_holds_both_directions() {
    let fx = SecFFixture::new();
    // γ̂ > γ̄ ⇒ AC ≤ 0.
    let more = Affect::with_precisions(0.3, 1.5).unwrap();
    assert!(more.satisfies_sign_lemma(&fx.g, &fx.habit_logits).unwrap());
    // γ̂ < γ̄ ⇒ AC ≥ 0.
    let less = Affect::with_precisions(0.3, 0.1).unwrap();
    assert!(less.satisfies_sign_lemma(&fx.g, &fx.habit_logits).unwrap());
    // γ̂ = γ̄ ⇒ AC = 0.
    let same = Affect::with_precisions(0.3, 0.3).unwrap();
    assert!(same.satisfies_sign_lemma(&fx.g, &fx.habit_logits).unwrap());
    assert!(same.charge(&fx.g, &fx.habit_logits).unwrap().abs() < TOL);
}

#[test]
fn theorem_7_valence_direction_matches_sign_of_ac() {
    let fx = SecFFixture::new();
    let more = Affect::with_precisions(0.3, 1.5).unwrap();
    assert_eq!(
        more.valence_update_direction(0.5, &fx.g, &fx.habit_logits)
            .unwrap(),
        ValenceDirection::Up
    );
    let less = Affect::with_precisions(0.3, 0.1).unwrap();
    assert_eq!(
        less.valence_update_direction(0.5, &fx.g, &fx.habit_logits)
            .unwrap(),
        ValenceDirection::Down
    );
}

#[test]
fn update_one_shot_equals_charge_then_commit() {
    let fx = SecFFixture::new();
    let mut one_shot = Affect::with_precisions(0.3, 1.5).unwrap();
    let ac = one_shot.update(0.5, &fx.g, &fx.habit_logits).unwrap();
    let mut two_step = Affect::with_precisions(0.3, 1.5).unwrap();
    let ac2 = two_step.charge(&fx.g, &fx.habit_logits).unwrap();
    two_step.commit(0.5, ac2).unwrap();
    assert!((ac - ac2).abs() < TOL);
    assert!(
        (one_shot.expected_precision() - two_step.expected_precision()).abs() < TOL,
        "one-shot update must equal charge-then-commit"
    );
}

// ---------------------------------------------------------------------------
// Cross-connect: discrete Affect ⇄ continuous emotion_engine
// ---------------------------------------------------------------------------

#[test]
fn coupling_is_finite_and_respects_sign_lemma_each_step() {
    let fx = SecFFixture::new();
    let affect = Affect::new(0.3).unwrap();
    let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();

    for _ in 0..10 {
        let out = coupling.step(0.5, &fx.g, &fx.habit_logits).unwrap();
        assert!(out.valence.is_finite());
        assert!(out.charge.is_finite());
        assert!(out.expected_precision > 0.0 && out.expected_precision.is_finite());
        assert!(out.inferred_precision > 0.0 && out.inferred_precision.is_finite());
        assert!(out.continuous_state[0].is_finite() && out.continuous_state[1].is_finite());
        assert!(out.continuous_cov[0][0].is_finite() && out.continuous_cov[0][0] > 0.0);
        assert!(out.continuous_cov[1][1].is_finite() && out.continuous_cov[1][1] > 0.0);
        assert!(out.innovation_z.is_none_or(|z| z.is_finite()));
        assert!(out.log_likelihood.is_finite());
    }
}

#[test]
fn coupling_continuous_filter_shrinks_valence_uncertainty() {
    // Top-down drive + repeated measurement ⇒ the continuous posterior variance of the
    // valence coordinate P₀₀ must not grow (Kalman update is variance-non-increasing) and
    // must end strictly below its initial value.
    let fx = SecFFixture::new();
    let affect = Affect::new(0.3).unwrap();
    let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
    let p00_0 = coupling.continuous_cov()[0][0];

    let mut last = p00_0;
    for _ in 0..30 {
        let out = coupling.step(0.5, &fx.g, &fx.habit_logits).unwrap();
        assert!(
            out.continuous_cov[0][0] <= last + 1e-9,
            "continuous P₀₀ must not grow under assimilation"
        );
        last = out.continuous_cov[0][0];
    }
    assert!(
        last < p00_0,
        "continuous filter must reduce valence uncertainty: {last} < {p00_0}"
    );
}

#[test]
fn coupling_bottom_up_wire_feeds_inferred_precision() {
    // The continuous engine's felt precision 1/√P₀₀ must be clamped into γ̂ and become the
    // affect's inferred precision — i.e. the bottom-up half of the bridge is live.
    let fx = SecFFixture::new();
    let affect = Affect::new(0.3).unwrap();
    let mut coupling = EmotionCoupling::with_default_dynamics(affect).unwrap();
    let config = CouplingConfig::default();

    let out = coupling.step(0.5, &fx.g, &fx.habit_logits).unwrap();
    let felt = 1.0 / out.continuous_cov[0][0].sqrt();
    let expected_hat =
        (config.precision_scale * felt).clamp(config.precision_floor, config.precision_cap);
    assert!(
        (out.inferred_precision - expected_hat).abs() < 1e-12,
        "γ̂ must equal the clamped continuous felt precision"
    );
    assert!(
        (coupling.inferred_precision() - out.inferred_precision).abs() < TOL,
        "γ̂ must persist into the coupling state"
    );
    // And the Sign Lemma audit must hold with the coupled state.
    assert!(
        coupling
            .satisfies_sign_lemma(&fx.g, &fx.habit_logits)
            .unwrap()
    );
}

#[test]
fn coupling_top_down_wire_drives_continuous_state() {
    // A zero-valence agent (γ̄ = 1 ⇒ v = 0) must produce a zero forcing rate, so the
    // continuous state is pulled toward its prior mean with no valence-driven drift; a
    // strongly positive valence must produce a measurably different continuous trajectory.
    let fx = SecFFixture::new();

    let mut neutral = EmotionCoupling::with_default_dynamics(Affect::new(1.0).unwrap()).unwrap();
    let mut positive = EmotionCoupling::with_default_dynamics(Affect::new(0.3).unwrap()).unwrap();

    let out_neutral = neutral.step(0.0, &fx.g, &fx.habit_logits).unwrap();
    let out_positive = positive.step(0.0, &fx.g, &fx.habit_logits).unwrap();

    // η = 0 ⇒ γ̄ frozen, so valences stay at ln(1) = 0 and ln(0.3) < 0 respectively.
    assert!(out_neutral.valence.abs() < TOL, "neutral agent has v = 0");
    assert!(out_positive.valence < 0.0, "γ̄ = 0.3 ⇒ negative valence");

    // The forcing differs ⇒ the continuous states differ after one step.
    assert!(
        (out_neutral.continuous_state[0] - out_positive.continuous_state[0]).abs() > 1e-9,
        "top-down valence forcing must move the continuous state differently"
    );
}

#[test]
fn coupling_config_rejects_invalid_values() {
    let affect = Affect::new(1.0).unwrap();
    let bad = CouplingConfig {
        dt: 0.0,
        ..CouplingConfig::default()
    };
    assert!(matches!(
        EmotionCoupling::new(affect, default_affective_params(), bad),
        Err(CouplingError::Config(_))
    ));
    let bad = CouplingConfig {
        measurement_noise: -1.0,
        ..CouplingConfig::default()
    };
    assert!(matches!(
        EmotionCoupling::new(affect, default_affective_params(), bad),
        Err(CouplingError::Config(_))
    ));
}

// ---------------------------------------------------------------------------
// End-to-end: the closed control loop with C6 live (paper.md §11 Algorithm 1)
// ---------------------------------------------------------------------------

fn agent_config(eta: Prob) -> EmotionAgentConfig {
    EmotionAgentConfig {
        horizon: 2,
        eta,
        coupling: CouplingConfig::default(),
    }
}

#[test]
fn enumerate_policies_is_full_cartesian_set() {
    assert_eq!(enumerate_policies(2, 1).len(), 2);
    assert_eq!(enumerate_policies(2, 3).len(), 8);
    assert_eq!(enumerate_policies(3, 2).len(), 9);
    assert!(enumerate_policies(0, 3).is_empty());
    assert!(enumerate_policies(2, 0).is_empty());
}

#[test]
fn agent_runs_closed_loop_with_finite_telemetry() {
    // Start adjacent to the goal; feed observations consistent with goal-seeking (the agent
    // commits right, so the belief stays on {4, 5} and obs 5 always has support).
    let model = line_world(6, 5, 0.15, 4).unwrap();
    let mut agent = EmotionAgent::new(&model, 1.0, &agent_config(0.5)).unwrap();

    for obs in [4usize, 5, 5, 5, 5, 5] {
        let report = agent.step(obs).unwrap();
        assert!(report.action < model.n_actions());
        assert!(report.valence.is_finite());
        assert!(report.charge.is_finite());
        assert!(report.expected_precision > 0.0 && report.expected_precision.is_finite());
        assert!(report.inferred_precision > 0.0 && report.inferred_precision.is_finite());
        assert!(report.g.iter().all(|g| g.is_finite()));
        // Posterior is a probability distribution.
        let sum: Prob = report.posterior.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "posterior must sum to 1, got {sum}"
        );
        let msum: Prob = report.action_marginal.iter().sum();
        assert!(
            (msum - 1.0).abs() < 1e-9,
            "marginal must sum to 1, got {msum}"
        );
        // Continuous cross-connect telemetry.
        assert!(report.emotion.continuous_state[0].is_finite());
        assert!(report.emotion.continuous_cov[0][0] > 0.0);
        assert!(report.emotion.innovation_z.is_none_or(|z| z.is_finite()));
        assert!(report.emotion.log_likelihood.is_finite());
        // The belief is a valid distribution.
        let bsum: Prob = agent.belief().to_dense().iter().sum();
        assert!(
            (bsum - 1.0).abs() < 1e-9,
            "belief must sum to 1, got {bsum}"
        );
    }
}

#[test]
fn agent_posterior_is_shaped_by_post_emotion_precision() {
    // The C6 → C5 wire: the policy posterior must equal softmax(E − γ̄·G) evaluated at the
    // *post-emotion* expected precision, where γ̄ is exactly what C6 committed this step.
    let model = line_world(6, 5, 0.15, 4).unwrap();
    let candidates = enumerate_policies(model.n_actions(), 2);
    let selector = PolicySelector::new(&model, candidates).unwrap();

    let mut agent = EmotionAgent::with_candidates(
        &model,
        selector.candidates().to_vec(),
        1.0,
        &agent_config(0.5),
    )
    .unwrap();

    for obs in [4usize, 5, 5] {
        let report = agent.step(obs).unwrap();
        let (expected, _) = selector
            .select(report.expected_precision, &report.g, selector.habits())
            .unwrap();
        let expected_dense = expected.mass.to_dense();
        for (a, b) in report.posterior.iter().zip(expected_dense.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "posterior must be the C5 softmax at C6's post-emotion precision: {a} vs {b}"
            );
        }
    }
}

#[test]
fn agent_valence_update_is_the_paper_closed_form() {
    // Each step must satisfy γ̄_{t+1} = γ̄_t · exp(−η · AC_t) with the charge C6 computed.
    let model = line_world(6, 5, 0.15, 4).unwrap();
    let eta = 0.5;
    let mut agent = EmotionAgent::new(&model, 1.0, &agent_config(eta)).unwrap();

    let mut prev_gamma = agent.expected_precision();
    for obs in [4usize, 5, 5, 5] {
        let report = agent.step(obs).unwrap();
        let expected_gamma = prev_gamma * (-eta * report.charge).exp();
        assert!(
            (report.expected_precision - expected_gamma).abs() < 1e-12,
            "γ̄ must follow γ̄·exp(−η·AC): {} vs {expected_gamma}",
            report.expected_precision
        );
        assert!(
            (report.valence - report.expected_precision.ln()).abs() < 1e-12,
            "valence must be ln γ̄"
        );
        prev_gamma = report.expected_precision;
    }
}

#[test]
fn agent_selects_the_low_g_policy_on_line_world() {
    // End-to-end behaviour: on the goal-seeking line world the agent must commit to the
    // goal-directed action with overwhelming posterior mass.
    let model = line_world(6, 5, 0.15, 4).unwrap();
    let mut agent = EmotionAgent::new(&model, 1.0, &agent_config(0.5)).unwrap();
    let report = agent.step(4).unwrap();
    // Start at state 4 (goal 5): the goal-directed policy has the lower G.
    let argmin_g = report
        .g
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let best_mass = report.posterior[argmin_g];
    assert!(
        best_mass > 0.5,
        "posterior must favour the argmin-G policy, got {best_mass}"
    );
    // Theorem 5.3 at the operative precision: argmax q = argmin G.
    let argmax_q = report
        .posterior
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(argmax_q, argmin_g, "argmax q must equal argmin G");
}

#[test]
fn agent_error_paths_are_typed() {
    // Zero-action model cannot host an agent.
    // (line_world with 1 state has 2 actions; build a degenerate selector instead.)
    let model = line_world(6, 5, 0.15, 0).unwrap();
    // Invalid initial precision surfaces as a typed affect error.
    let config = agent_config(0.5);
    let res = EmotionAgent::new(&model, 0.0, &config);
    match res {
        Err(active_inference::engine::AgentError::Affect(
            AffectError::NonPositivePrecision { .. } | AffectError::NonFinite { .. },
        )) => {}
        Err(other) => panic!("expected typed affect error, got {other}"),
        Ok(_) => panic!("initial precision 0 must be rejected"),
    }
    // NaN initial precision likewise.
    let res = EmotionAgent::new(&model, f64::NAN, &config);
    assert!(res.is_err());
}
