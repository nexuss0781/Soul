//! Pre-linguistic learning lessons for the AIMEE engine (paper.md §L/§M).
//!
//! Runs two closed-loop lessons on the production C9 [`Engine`] with live C7 learning:
//! Lesson L — reward and punishment: the agent does not know which site yields the
//! good observation; through reward/punishment observations it learns the likelihood
//! model and goes where the good things are.
//! Lesson M — causality: the agent starts with an ignorant transition model (pressing
//! might do nothing); through contingency evidence it learns that pressing *causes*
//! the machine to light up, and then presses to satisfy its preference.
//!
//! Run with: `cargo run --release --example prelinguistic_lessons`

use active_inference::engine::{ActionRule, Engine, EngineConfig};
use active_inference::learn::{LearningConfig, PriorSpec};
use active_inference::model::{
    GenerativeModel, LikelihoodFactor, PreferenceFactor, SparseGenerativeModel, SparseVec,
    TransitionFactor,
};

fn main() {
    reward_and_punishment();
    println!();
    causality();
}

fn engine_config() -> EngineConfig {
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

// ---------------------------------------------------------------------------
// Lesson L — reward and punishment (likelihood learning under a preference)
// ---------------------------------------------------------------------------

/// 2 sites x 2 actions x 2 observations. Action `rest` (0) clamps to the lean site
/// (mostly bad), `forage` (1) clamps to the rich site (mostly good). The agent's
/// shipped likelihood A is uniform: it does not know which site is good.
fn reward_world() -> SparseGenerativeModel {
    // True A lives in the environment; the model starts uniform (ignorance).
    let a = LikelihoodFactor::from_rows(
        2,
        2,
        2,
        vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.5), (1, 0.5)]],
    )
    .unwrap();
    // B is known: rest -> site 0, forage -> site 1 (deterministic, degree 1).
    let b = TransitionFactor::from_action_rows(
        2,
        1,
        vec![
            vec![vec![(0, 1.0)], vec![(0, 1.0)]],
            vec![vec![(1, 1.0)], vec![(1, 1.0)]],
        ],
    )
    .unwrap();
    // Phenotype: good observation strongly preferred, punishment avoided.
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

fn reward_env_observe(state: usize, rng: &mut u64) -> usize {
    // true A: site 0 -> bad (0.9), site 1 -> good (0.9)
    let p_good = if state == 1 { 0.9 } else { 0.1 };
    if splitmix(rng) < (p_good * u64::MAX as f64) as u64 {
        1
    } else {
        0
    }
}

fn splitmix(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn reward_and_punishment() {
    println!("LESSON L — REWARD AND PUNISHMENT (pre-linguistic value learning)");
    println!("----------------------------------------------------------------------");
    let mut model = reward_world();
    let g_before = first_action_gaps(&model);
    let a_before = (
        model.likelihood().prob(0, 1), // P(good | lean)
        model.likelihood().prob(1, 1), // P(good | rich)
    );
    let mut engine = Engine::new(&mut model, engine_config()).unwrap();

    let episodes = 40;
    let steps = 8;
    let mut rng = 0xD00D_u64;
    let mut early_good = 0;
    let mut early_total = 0;
    let mut late_good = 0;
    let mut late_total = 0;
    for ep in 0..episodes {
        engine.reset();
        let mut state = 0usize;
        let mut obs = reward_env_observe(state, &mut rng);
        for t in 0..steps {
            let report = engine.step(obs).unwrap();
            let action = report.action;
            state = action; // rest -> lean, forage -> rich
            obs = reward_env_observe(state, &mut rng);
            let good = obs == 1;
            if ep < 5 {
                early_good += good as usize;
                early_total += 1;
            }
            if ep >= episodes - 5 {
                late_good += good as usize;
                late_total += 1;
            }
            let _ = t;
        }
    }

    let g_after = first_action_gaps(engine.model());
    let a_after = (
        engine.model().likelihood().prob(0, 1),
        engine.model().likelihood().prob(1, 1),
    );
    println!(
        "  A(good|lean)  before = {:.3}   after = {:.3}",
        a_before.0, a_after.0
    );
    println!(
        "  A(good|rich)  before = {:.3}   after = {:.3}",
        a_before.1, a_after.1
    );
    println!(
        "  G(rest) - G(forage) before = {:+.4}   after = {:+.4}",
        g_before, g_after
    );
    println!(
        "  reward rate  early (ep 0-4)  = {:.1}%   late (ep 35-39) = {:.1}%",
        100.0 * early_good as f64 / early_total as f64,
        100.0 * late_good as f64 / late_total as f64
    );
    assert!(a_after.1 > 0.75, "rich site must be learned as good");
    assert!(a_after.0 < 0.25, "lean site must be learned as bad");
    assert!(g_after > 0.5, "foraging must win on expected free energy");
    assert!(
        late_good as f64 / late_total as f64 > 0.8,
        "the agent must collect rewards late in training"
    );
    println!("  LESSON L PASSED — the agent learned where the good things are.");
}

/// G(rest) − G(forage) from the current model at the episode start (positive = forage wins).
fn first_action_gaps(model: &SparseGenerativeModel) -> f64 {
    use active_inference::efe::{EfeOptions, evaluate_policy};
    use active_inference::model::Policy;
    let q = model.initial_ref();
    let rest = evaluate_policy(
        model,
        q,
        &Policy::new(vec![0]).unwrap(),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    let forage = evaluate_policy(
        model,
        q,
        &Policy::new(vec![1]).unwrap(),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    rest - forage
}

// ---------------------------------------------------------------------------
// Lesson M — causality (transition learning: pressing causes the light)
// ---------------------------------------------------------------------------

/// Machine world: states {off, on}, actions {wait, press}, observations {dark, lit}.
/// The shipped A is exact (lit <=> on, degree 1), but B is ignorant on the off-row:
/// both actions are believed to leave the machine off with probability 1/2.
fn causality_world() -> SparseGenerativeModel {
    let a = LikelihoodFactor::from_rows(2, 2, 1, vec![vec![(0, 1.0)], vec![(1, 1.0)]]).unwrap();
    // B: off-row ignorant (0.5 / 0.5 for both actions); on-row known absorbing.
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

fn causality_env_step(state: usize, action: usize, rng: &mut u64) -> usize {
    match action {
        1 if state == 0 => {
            // press: lights the machine with p = 0.9
            if splitmix(rng) < (0.9 * u64::MAX as f64) as u64 {
                1
            } else {
                0
            }
        }
        _ => state, // wait keeps the state; press on an lit machine keeps it lit
    }
}

fn causality_env_observe(state: usize) -> usize {
    state // exact observation: lit <=> machine on
}

fn causality() {
    println!("LESSON M — CAUSALITY (pressing causes the light)");
    println!("----------------------------------------------------------------------");
    let mut model = causality_world();
    let contrast = causal_contrast(&model);
    let g_before = press_gap(&model);
    let mut engine = Engine::new(&mut model, engine_config()).unwrap();

    let episodes = 40;
    let steps = 8;
    let mut rng = 0xC0FFEE_u64;
    let mut early_lit = 0;
    let mut early_total = 0;
    let mut late_lit = 0;
    let mut late_total = 0;
    for ep in 0..episodes {
        engine.reset();
        let mut state = 0usize;
        let mut obs = causality_env_observe(state);
        for _ in 0..steps {
            let report = engine.step(obs).unwrap();
            let action = report.action;
            state = causality_env_step(state, action, &mut rng);
            obs = causality_env_observe(state);
            let lit = obs == 1;
            if ep < 5 {
                early_lit += lit as usize;
                early_total += 1;
            }
            if ep >= episodes - 5 {
                late_lit += lit as usize;
                late_total += 1;
            }
        }
    }

    let contrast_after = causal_contrast(engine.model());
    let g_after = press_gap(engine.model());
    let b_press = engine.model().transition(1).prob(0, 1); // P(on | off, press)
    let b_wait = engine.model().transition(0).prob(0, 1); // P(on | off, wait)
    println!(
        "  B(on|off,press) before = {:.3}   after = {:.3}",
        0.5, b_press
    );
    println!(
        "  B(on|off,wait)  before = {:.3}   after = {:.3}",
        0.5, b_wait
    );
    println!(
        "  causal contrast Δ = B(press) - B(wait): before = {:+.4}   after = {:+.4}",
        contrast, contrast_after
    );
    println!(
        "  G(wait) - G(press) from OFF: before = {:+.4}   after = {:+.4}",
        g_before, g_after
    );
    println!(
        "  lit rate  early (ep 0-4) = {:.1}%   late (ep 35-39) = {:.1}%",
        100.0 * early_lit as f64 / early_total as f64,
        100.0 * late_lit as f64 / late_total as f64
    );
    assert!(contrast_after > 0.5, "the causal contrast must be learned");
    assert!(b_press > 0.75, "pressing must be learned as effective");
    assert!(b_wait < 0.30, "waiting must be learned as inert");
    assert!(g_after > 0.2, "pressing must win on expected free energy");
    assert!(
        late_lit as f64 / late_total as f64 > 0.7,
        "the agent must keep the machine lit late in training"
    );
    println!("  LESSON M PASSED — the agent learned that pressing causes the light.");
}

fn causal_contrast(model: &SparseGenerativeModel) -> f64 {
    let press = model.transition(1).prob(0, 1);
    let wait = model.transition(0).prob(0, 1);
    press - wait
}

fn press_gap(model: &SparseGenerativeModel) -> f64 {
    use active_inference::efe::{EfeOptions, evaluate_policy};
    use active_inference::model::Policy;
    let q = model.initial_ref();
    let wait = evaluate_policy(
        model,
        q,
        &Policy::new(vec![0]).unwrap(),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    let press = evaluate_policy(
        model,
        q,
        &Policy::new(vec![1]).unwrap(),
        &EfeOptions::exact(),
    )
    .unwrap()
    .g;
    wait - press
}
