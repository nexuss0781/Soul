//! Integration host for the repository's existing pre-linguistic reward/penalty lesson.
//!
//! The active-inference crate already cross-connects its C6 affect loop to the continuous
//! `emotion-engine`. This crate adds the shipped memory façade around the existing Lesson L
//! challenge; it introduces no new curriculum or subsystem.

use active_inference::engine::{ActionRule, Engine, EngineConfig};
use active_inference::learn::{LearningConfig, PriorSpec};
use active_inference::model::{
    GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor,
    SparseGenerativeModel, TransitionFactor,
};
use memory_systems::{MemorySystems, Sense, Stimulus};
use std::error::Error;
use std::fs;
use std::path::Path;

/// Result type for unified model operations.
pub type SoulResult<T> = Result<T, Box<dyn Error>>;

/// One action/outcome sample in the reward-and-penalty challenge.
#[derive(Clone, Debug, PartialEq)]
pub struct LessonEvent {
    /// Zero-based episode index.
    pub episode: usize,
    /// Zero-based step within the episode.
    pub step: usize,
    /// Action 0 selects the lean site; action 1 selects the rich site.
    pub action: usize,
    /// The environment's non-linguistic good/bad outcome observation.
    pub rewarded: bool,
    /// Expected precision from the integrated active-inference / Emotion loop.
    pub expected_precision: f64,
    /// Inferred precision from its continuous-state emotion engine.
    pub inferred_precision: f64,
}

/// Result of running the existing two-site reward/penalty lesson.
#[derive(Clone, Debug, PartialEq)]
pub struct LessonReport {
    /// Every action and consequence observed during practice.
    pub events: Vec<LessonEvent>,
    /// Probability of the preferred observation at the lean site, learned in A.
    pub p_reward_lean: f64,
    /// Probability of the preferred observation at the rich site, learned in A.
    pub p_reward_rich: f64,
    /// Reward fraction over the first five episodes (or all episodes if fewer).
    pub early_reward_rate: f64,
    /// Reward fraction over the last five episodes (or all episodes if fewer).
    pub late_reward_rate: f64,
}

/// Unified runtime over the pre-existing active-inference, Emotion, and memory crates.
pub struct SoulModel {
    world: SparseGenerativeModel,
    memory: MemorySystems,
    rng: u64,
}

impl SoulModel {
    /// Create a volatile integration runtime for deterministic simulations and tests.
    pub fn new() -> SoulResult<Self> {
        Ok(Self {
            world: reward_world()?,
            memory: MemorySystems::new()?,
            rng: 0xD00D,
        })
    }

    /// Resume the learned active-inference factors from their native `AIWM` checkpoint.
    ///
    /// The volatile memory store and environment RNG start fresh; the checkpoint preserves the
    /// learned world model. Export the adjacent lesson summary for its training provenance.
    pub fn from_checkpoint(bytes: &[u8]) -> SoulResult<Self> {
        Ok(Self {
            world: SparseGenerativeModel::from_bytes(bytes)?,
            memory: MemorySystems::new()?,
            rng: 0xD00D,
        })
    }

    /// Run Lesson L: learn which of two sites yields preferred outcomes from experience alone.
    ///
    /// The agent is not told in language which site is good. It observes noisy good/bad outcome
    /// tokens, updates the existing likelihood and transition factors through C7, and stores each
    /// action-consequence episode through the shipped memory façade. This is the repository's
    /// existing reward/penalty lesson, not a newly introduced curriculum.
    pub fn practice(
        &mut self,
        episodes: usize,
        steps_per_episode: usize,
    ) -> SoulResult<LessonReport> {
        if episodes == 0 || steps_per_episode == 0 {
            return Err("episodes and steps_per_episode must both be positive".into());
        }
        let config = EngineConfig {
            horizon: 3,
            beam: 8,
            action_rule: ActionRule::Sample { seed: 0x5EED },
            learning: LearningConfig {
                prior: PriorSpec::Flat { alpha0: 1.0 },
                ..LearningConfig::default()
            },
            ..EngineConfig::default()
        };
        let (world, memory) = (&mut self.world, &mut self.memory);
        let mut engine = Engine::new(world, config)?;
        let mut events = Vec::with_capacity(episodes.saturating_mul(steps_per_episode));
        let mut early_good = 0usize;
        let mut early_total = 0usize;
        let mut late_good = 0usize;
        let mut late_total = 0usize;

        for episode in 0..episodes {
            engine.reset();
            let mut state = 0usize;
            let mut observation = observe_site(state, &mut self.rng);
            for step in 0..steps_per_episode {
                let decision = engine.step(observation)?;
                let action = decision.action;
                state = action; // action 0 -> lean site; action 1 -> rich site
                observation = observe_site(state, &mut self.rng);
                let rewarded = observation == 1;

                if episode < 5 {
                    early_good += rewarded as usize;
                    early_total += 1;
                }
                if episode >= episodes.saturating_sub(5) {
                    late_good += rewarded as usize;
                    late_total += 1;
                }
                remember_outcome(memory, episode, step, action, rewarded)?;
                events.push(LessonEvent {
                    episode,
                    step,
                    action,
                    rewarded,
                    expected_precision: decision.expected_precision,
                    inferred_precision: decision.inferred_precision,
                });
            }
        }

        Ok(LessonReport {
            events,
            p_reward_lean: engine.model().likelihood().prob(0, 1),
            p_reward_rich: engine.model().likelihood().prob(1, 1),
            early_reward_rate: early_good as f64 / early_total as f64,
            late_reward_rate: late_good as f64 / late_total as f64,
        })
    }

    /// Learned conditional outcome probabilities: `(P(good|lean), P(good|rich))`.
    pub fn learned_outcomes(&self) -> (f64, f64) {
        (
            self.world.likelihood().prob(0, 1),
            self.world.likelihood().prob(1, 1),
        )
    }

    /// Native deterministic, checksummed AIWM model weights (A/B/C/D/E factors).
    pub fn model_weights(&self) -> Vec<u8> {
        self.world.to_bytes()
    }

    /// Export trained model weights and a readable summary of the demonstrated lesson.
    pub fn export_knowledge(
        &self,
        report: &LessonReport,
        directory: impl AsRef<Path>,
    ) -> SoulResult<()> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory)?;
        fs::write(directory.join("soul-model.aiwm"), self.model_weights())?;
        let summary = format!(
            "{{\n  \"format\": \"Soul Lesson L summary v1\",\n  \"samples\": {},\n  \"p_reward_lean\": {:.8},\n  \"p_reward_rich\": {:.8},\n  \"early_reward_rate\": {:.8},\n  \"late_reward_rate\": {:.8},\n  \"checkpoint\": \"soul-model.aiwm\"\n}}\n",
            report.events.len(),
            report.p_reward_lean,
            report.p_reward_rich,
            report.early_reward_rate,
            report.late_reward_rate
        );
        fs::write(directory.join("lesson-knowledge.json"), summary)?;
        Ok(())
    }
}

fn reward_world() -> SoulResult<SparseGenerativeModel> {
    // The agent starts ignorant: either site may yield either observation.
    let likelihood = LikelihoodFactor::from_rows(
        2,
        2,
        2,
        vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.5), (1, 0.5)]],
    )?;
    // Known actions lead to separate sites; the observation/outcome association is learned.
    let transitions = TransitionFactor::from_action_rows(
        2,
        1,
        vec![
            vec![vec![(0, 1.0)], vec![(0, 1.0)]],
            vec![vec![(1, 1.0)], vec![(1, 1.0)]],
        ],
    )?;
    // Observation 1 is preferred over observation 0. No instruction text is part of the input.
    let preferences = PreferenceFactor::goal_seeking(2, 1, 6.0, -6.0)?;
    let initial = InitialStateFactor::point_mass(2, 0)?;
    let habits = HabitFactor::uniform(2, 2)?;
    Ok(SparseGenerativeModel::new(
        likelihood,
        transitions,
        preferences,
        initial,
        habits,
    )?)
}

fn observe_site(state: usize, rng: &mut u64) -> usize {
    // The fixed environment has a 90% good rate at the rich site and 10% at the lean site.
    let p_good = if state == 1 { 0.9 } else { 0.1 };
    if splitmix(rng) < (p_good * u64::MAX as f64) as u64 {
        1
    } else {
        0
    }
}

fn splitmix(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *seed;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn remember_outcome(
    memory: &mut MemorySystems,
    episode: usize,
    step: usize,
    action: usize,
    rewarded: bool,
) -> SoulResult<()> {
    let outcome = if rewarded {
        b"good".as_slice()
    } else {
        b"bad".as_slice()
    };
    memory.sense(&Stimulus::new(Sense::Haptic, outcome, 0).kind(1))?;
    let key = format!("lesson/{episode}/{step}");
    let value = format!("action={action};outcome={}", std::str::from_utf8(outcome)?);
    memory.remember_episodic(key.as_bytes(), value.as_bytes(), None)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reward_penalty_experience_learns_the_rich_site_and_checkpoint_roundtrips() {
        let mut model = SoulModel::new().unwrap();
        let report = model.practice(40, 8).unwrap();
        assert_eq!(report.events.len(), 320);
        assert!(
            report.p_reward_rich > 0.75,
            "rich site should be learned as good"
        );
        assert!(
            report.p_reward_lean < 0.25,
            "lean site should be learned as bad"
        );
        assert!(
            report.late_reward_rate > 0.8,
            "learned policy should collect rewards"
        );

        let restored = SoulModel::from_checkpoint(&model.model_weights()).unwrap();
        assert_eq!(restored.learned_outcomes(), model.learned_outcomes());
    }

    #[test]
    fn exports_model_weights_and_the_lesson_knowledge_summary() {
        let mut model = SoulModel::new().unwrap();
        let report = model.practice(8, 8).unwrap();
        let dir = std::env::temp_dir().join(format!("soul-model-test-{}", std::process::id()));
        model.export_knowledge(&report, &dir).unwrap();
        assert!(dir.join("soul-model.aiwm").is_file());
        let summary = fs::read_to_string(dir.join("lesson-knowledge.json")).unwrap();
        assert!(summary.contains("Lesson L summary"));
        let _ = fs::remove_dir_all(dir);
    }
}
