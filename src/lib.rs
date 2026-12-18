//! Public library APIs for the Soul model.
//!
//! The executable and teacher-facing integration use [`unified::UnifiedAgent`] as
//! the single production runtime. [`SoulModel`] is retained as a source-compatible
//! Lesson L API for existing callers and contract tests; its legacy outcome-feedback
//! semantics are not used by the CLI or the frozen teacher-tool surface.
//!
//! The active-inference crate already cross-connects its C6 affect loop to the
//! continuous `emotion-engine`. This crate adds the shipped memory façade around
//! the existing Lesson L challenge; it introduces no new curriculum or subsystem.
//!
//! # Lesson memory
//!
//! Every decision step writes one typed [`memory::Episode`] with a timestamp, a
//! queryable key, the world outcome, the teacher signal, the affect values of the
//! AIMEE loop, and the sensory trace ids the step produced. At the start of each
//! step the model recalls the previous episode of the same context and reports it
//! in [`LessonEvent`] — the P0 proof that memory influences reporting. The P1
//! layers on top are bounded growth (per-stage cap), replay of the newest
//! episodes through the learner, and a recalled-valence precision prior
//! ([`LessonEvent::recall_modulated_precision`]).
//!
//! Persistence is one format per store, each with its own magic and version:
//! `memory/episodes.lep` (`LEP1`), `memory/MANIFEST.json`, optional
//! `memory/traces.ltr` (`LTR1`), `soul-model.aiwm` (`AIWM` v1), and
//! `soul-model.alpha` (`ALPH1`).

use active_inference::engine::{ActionRule, Engine, EngineConfig};
use active_inference::learn::{LearningConfig, PriorSpec};
use active_inference::model::{
    GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor,
    SparseGenerativeModel, SparseVec, TransitionFactor,
};
use memory_systems::Sense;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

pub mod interconnect;
pub mod memory;
pub mod meta_cognition;
pub mod unified;

use memory::{
    EmotionSnapshot, Episode, EvidenceCommit, LearningEvidence, LessonMemory, MemoryOpenOptions,
    MemoryStats, PriorKind, decode_evidence, write_evidence,
};

/// Result type for unified model operations.
pub type SoulResult<T> = Result<T, Box<dyn Error>>;

/// Model factor checkpoint file name (`AIWM` v1).
pub const MODEL_FACTORS_FILE: &str = "soul-model.aiwm";
/// Learning evidence checkpoint file name (`ALPH1`).
pub const MODEL_EVIDENCE_FILE: &str = "soul-model.alpha";
/// Continuous emotion-loop state file name (`EMST`).
pub const MODEL_EMOTION_FILE: &str = "soul-model.emotion";
/// Readable lesson summary file name.
pub const LESSON_KNOWLEDGE_FILE: &str = "lesson-knowledge.json";

/// One action/outcome sample in the reward-and-penalty challenge.
#[derive(Clone, Debug, PartialEq)]
pub struct LessonEvent {
    /// Zero-based trial (episode) index.
    pub episode: usize,
    /// Zero-based step within the trial.
    pub step: usize,
    /// Action 0 selects the lean site; action 1 selects the rich site.
    pub action: usize,
    /// The environment's non-linguistic good/bad outcome observation.
    pub rewarded: bool,
    /// Expected precision from the integrated active-inference / Emotion loop.
    pub expected_precision: f64,
    /// Inferred precision from its continuous-state emotion engine.
    pub inferred_precision: f64,
    /// The decision instant on the lesson clock, nanoseconds.
    pub at_ns: u64,
    /// The lesson clock's tick count at this decision.
    pub tick: u64,
    /// Sensory trace id of the world outcome, when sensing succeeded.
    pub trace_id: Option<u64>,
    /// Key of the episode recalled at the start of this step.
    pub recalled_key: Option<Vec<u8>>,
    /// World outcome of the recalled episode.
    pub recalled_world_outcome: Option<Vec<u8>>,
    /// Teacher signal of the recalled episode.
    pub recalled_teacher_signal: Option<i16>,
    /// Retention of the recalled episode at this step, in `(0, 1]`.
    pub recalled_retention: Option<f64>,
    /// Age of the recalled episode at this step, nanoseconds.
    pub recalled_age_ns: Option<u64>,
    /// Expected precision actually used for this decision after the recalled
    /// valence prior was applied (P1, M-14). `None` when memory is off.
    pub recall_modulated_precision: Option<f64>,
    /// Key of the episode this step wrote. `None` when memory is off.
    pub key: Option<Vec<u8>>,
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
    /// Live episodes in memory at the end of practice.
    pub memory_episodes: usize,
    /// Traces still retrievable in the volatile sensory ring.
    pub memory_retrievable_traces: usize,
    /// The lesson clock at the end of practice, nanoseconds.
    pub memory_clock_ns: u64,
    /// Whether the lesson stores are on disk.
    pub memory_persistent: bool,
    /// The learner's training-resumable evidence snapshot (`ALPH1`), when a
    /// learner was attached. This is the second half of the checkpoint: `AIWM`
    /// carries the MAP parameters, this carries the concentrations behind them.
    pub evidence: Option<LearningEvidence>,
}

impl LessonReport {
    /// Number of events that recalled a previous episode.
    pub fn recalled_events(&self) -> usize {
        self.events
            .iter()
            .filter(|event| event.recalled_key.is_some())
            .count()
    }

    /// Number of events that modulated their precision from a recalled valence.
    pub fn modulated_events(&self) -> usize {
        self.events
            .iter()
            .filter(|event| event.recall_modulated_precision.is_some())
            .count()
    }
}

/// Options for [`SoulModel::practice_with`].
#[derive(Clone, Debug, PartialEq)]
pub struct PracticeOptions {
    /// Lesson stage recorded in every episode (0 = feeling, 1 = 1D).
    pub stage: u8,
    /// Whether memory is on. Off is the ablation used by the acceptance tests:
    /// nothing is ticked, sensed or written, and every recall is empty.
    pub memory_on: bool,
    /// Enable the P1 recalled-valence precision prior (M-14).
    pub recall_modulates_precision: bool,
    /// Gain of the recalled-valence prior, `γ̄ ← γ̄ · exp(κ · v_recalled)`.
    pub recall_gain: f64,
    /// Bounded episodic growth (P1, M-13): forget the oldest episodes of the
    /// stage beyond this count. `0` disables the bound.
    pub max_episodes_per_stage: usize,
    /// Replay the newest `N` episodes through the learner at trial boundaries
    /// (P1, M-12). `0` disables replay.
    pub replay_last_n: usize,
    /// Also fold episodes into semantic and procedural memory (M-15, M-16).
    pub derive_semantics: bool,
    /// Commit at every trial boundary (memory spec §8).
    pub commit_each_trial: bool,
}

impl Default for PracticeOptions {
    fn default() -> Self {
        Self {
            stage: 0,
            memory_on: true,
            recall_modulates_precision: false,
            recall_gain: 0.1,
            max_episodes_per_stage: 0,
            replay_last_n: 0,
            derive_semantics: false,
            commit_each_trial: true,
        }
    }
}

impl PracticeOptions {
    /// Memory off: the ablation configuration.
    #[must_use]
    pub fn memory_off() -> Self {
        Self {
            memory_on: false,
            commit_each_trial: false,
            ..Self::default()
        }
    }

    /// Enables the recalled-valence precision prior with `gain`.
    #[must_use]
    pub const fn with_recall_modulation(mut self, gain: f64) -> Self {
        self.recall_modulates_precision = true;
        self.recall_gain = gain;
        self
    }

    /// Enables bounded episodic growth.
    #[must_use]
    pub const fn with_stage_cap(mut self, cap: usize) -> Self {
        self.max_episodes_per_stage = cap;
        self
    }

    /// Enables replay of the newest `n` episodes at trial boundaries.
    #[must_use]
    pub const fn with_replay(mut self, n: usize) -> Self {
        self.replay_last_n = n;
        self
    }

    /// Enables semantic and procedural derivation.
    #[must_use]
    pub const fn with_semantics(mut self) -> Self {
        self.derive_semantics = true;
        self
    }
}

/// The explicit checkpoint form, preferred over parallel optional arguments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoulCheckpoint {
    /// `AIWM` v1 factor bytes.
    pub factors: Vec<u8>,
    /// `ALPH1` evidence bytes, when training-resumable evidence was saved.
    pub evidence: Option<Vec<u8>>,
    /// A `memory/` artifact root to reopen (manifest + episode log).
    pub memory_dir: Option<PathBuf>,
    /// The `EMST` affective-loop state, when exact resume is wanted.
    pub emotion: Option<EmotionSnapshot>,
}

/// Source-compatible Lesson L integration API retained for existing library users.
///
/// Production lessons run through [`unified::UnifiedAgent`], which owns the
/// canonical teacher → Emotion → active-inference → metacognition path and the
/// whole-mind checkpoint. This compatibility API preserves the historical Lesson
/// L contract (including its simulated outcome-feedback field) for callers that
/// depend on [`PracticeOptions`] and [`LessonReport`]; it is not a second CLI host
/// or an alternate teacher-tool implementation.
pub struct SoulModel {
    world: SparseGenerativeModel,
    memory: LessonMemory,
    semantics: memory::LessonSemantics,
    rng: u64,
    ticks: u64,
    /// Evidence exported by the most recent training run, so a checkpoint taken
    /// afterwards is complete without re-deriving it.
    evidence: Option<LearningEvidence>,
    /// The affective loop at the end of the last training run, so a resume
    /// continues the same continuous state instead of restarting from the prior.
    emotion: Option<EmotionSnapshot>,
}

impl SoulModel {
    /// Create a volatile integration runtime for deterministic simulations and tests.
    pub fn new() -> SoulResult<Self> {
        Ok(Self {
            world: reward_world()?,
            memory: LessonMemory::open_volatile()?,
            semantics: memory::LessonSemantics::new(),
            rng: 0xD00D,
            ticks: 0,
            evidence: None,
            emotion: None,
        })
    }

    /// Create a runtime whose lesson memory lives at `dir` (the artifact root).
    pub fn open(dir: impl AsRef<Path>) -> SoulResult<Self> {
        Self::open_with(dir, MemoryOpenOptions::default())
    }

    /// Create a runtime with explicit memory options.
    pub fn open_with(dir: impl AsRef<Path>, options: MemoryOpenOptions) -> SoulResult<Self> {
        Ok(Self {
            world: reward_world()?,
            memory: LessonMemory::open_persistent_with(dir.as_ref(), options)?,
            semantics: memory::LessonSemantics::new(),
            rng: 0xD00D,
            ticks: 0,
            evidence: None,
            emotion: None,
        })
    }

    /// Resume the learned active-inference factors from their native `AIWM` checkpoint.
    ///
    /// The memory stores start empty; use [`Self::from_soul_checkpoint`] to
    /// resume lesson memory and learning evidence as well.
    pub fn from_checkpoint(bytes: &[u8]) -> SoulResult<Self> {
        Self::from_soul_checkpoint(&SoulCheckpoint {
            factors: bytes.to_vec(),
            ..SoulCheckpoint::default()
        })
    }

    /// Resume from an explicit checkpoint: factors, optional evidence, optional memory.
    pub fn from_soul_checkpoint(checkpoint: &SoulCheckpoint) -> SoulResult<Self> {
        let world = SparseGenerativeModel::from_bytes(&checkpoint.factors)?;
        let memory = match &checkpoint.memory_dir {
            Some(dir) => LessonMemory::open_persistent(dir)?,
            None => LessonMemory::open_volatile()?,
        };
        let mut model = Self {
            world,
            memory,
            semantics: memory::LessonSemantics::new(),
            rng: 0xD00D,
            ticks: 0,
            evidence: None,
            emotion: None,
        };
        if let Some(bytes) = &checkpoint.evidence {
            let evidence = decode_evidence(bytes)?;
            model.restore_evidence(&evidence)?;
        }
        model.emotion = checkpoint.emotion;
        Ok(model)
    }

    /// Run Lesson L with default options (stage 0, memory on, no modulation).
    ///
    /// The agent is not told in language which site is good. It observes noisy
    /// good/bad outcome tokens, updates the existing likelihood and transition
    /// factors through C7, and stores each action-consequence episode as a typed
    /// memory record. This is the repository's existing reward/penalty lesson,
    /// not a newly introduced curriculum.
    pub fn practice(
        &mut self,
        episodes: usize,
        steps_per_episode: usize,
    ) -> SoulResult<LessonReport> {
        self.practice_with(episodes, steps_per_episode, PracticeOptions::default())
    }

    /// Run Lesson L with explicit options.
    pub fn practice_with(
        &mut self,
        episodes: usize,
        steps_per_episode: usize,
        options: PracticeOptions,
    ) -> SoulResult<LessonReport> {
        if episodes == 0 || steps_per_episode == 0 {
            return Err("episodes and steps_per_episode must both be positive".into());
        }
        let config = match &self.evidence {
            Some(evidence) => engine_config_for(evidence),
            None => lesson_engine_config(),
        };
        self.memory.set_enabled(options.memory_on);
        // The scene cue is stable for the whole run: one context for the lesson.
        let context = b"lesson:L/two-sites".to_vec();
        let stage = options.stage;
        let mut engine = Engine::new(&mut self.world, config)?;
        if let Some(evidence) = &self.evidence {
            // The restored concentrations are installed into the live learner, so
            // the resumed run updates the same counts instead of starting flat.
            engine.learner_mut().restore_evidence(evidence)?;
        }
        if let Some(snapshot) = &self.emotion {
            // Exact resume: the affect loop continues from the checkpointed
            // continuous state, so the first decision is the one the
            // interrupted run would have taken.
            engine.restore_snapshot(&engine_snapshot_from(snapshot)?)?;
        }
        let mut events = Vec::with_capacity(episodes.saturating_mul(steps_per_episode));
        let mut early_good = 0usize;
        let mut early_total = 0usize;
        let mut late_good = 0usize;
        let mut late_total = 0usize;
        // Tallies every event's reward into the early/late windows.
        macro_rules! tally {
            ($episode:expr, $rewarded:expr) => {{
                let _rewarded: bool = $rewarded;
                if $episode < 5 {
                    early_good += usize::from(_rewarded);
                    early_total += 1;
                }
                if $episode >= episodes.saturating_sub(5) {
                    late_good += usize::from(_rewarded);
                    late_total += 1;
                }
            }};
        }

        for episode in 0..episodes {
            engine.reset();
            let mut state = 0usize;
            let mut observation = observe_site(state, &mut self.rng);
            for step in 0..steps_per_episode {
                let event = if options.memory_on {
                    Self::decision(
                        &mut self.memory,
                        &mut self.semantics,
                        &mut self.ticks,
                        &mut self.rng,
                        &mut engine,
                        stage,
                        episode,
                        step,
                        &context,
                        &mut state,
                        &mut observation,
                        &options,
                    )?
                } else {
                    // Memory-off ablation: identical environment and learning,
                    // no memory operations at all (no tick, no sense, no recall, no write).
                    let at_ns = self
                        .memory
                        .now_ns()
                        .saturating_add(self.memory.step_ns().saturating_mul(step as u64 + 1));
                    self.ticks = self.ticks.saturating_add(1);
                    let decision = engine.step(observation)?;
                    state = decision.action;
                    observation = observe_site(state, &mut self.rng);
                    LessonEvent {
                        episode,
                        step,
                        action: state,
                        rewarded: observation == 1,
                        expected_precision: decision.expected_precision,
                        inferred_precision: decision.inferred_precision,
                        at_ns,
                        tick: self.ticks,
                        trace_id: None,
                        recalled_key: None,
                        recalled_world_outcome: None,
                        recalled_teacher_signal: None,
                        recalled_retention: None,
                        recalled_age_ns: None,
                        recall_modulated_precision: None,
                        key: None,
                    }
                };
                tally!(episode, event.rewarded);
                events.push(event);
            }
            if options.memory_on {
                if options.replay_last_n > 0 {
                    replay_through(&mut engine, &mut self.memory, stage, options.replay_last_n)?;
                }
                if options.max_episodes_per_stage > 0 {
                    let at_ns = self.memory.now_ns();
                    self.memory
                        .enforce_cap(stage, options.max_episodes_per_stage, at_ns)?;
                }
                if options.commit_each_trial && self.memory.is_persistent() {
                    self.memory.commit()?;
                }
            }
        }

        engine.flush()?;
        let stats = self.memory.stats();
        let evidence = Some(engine.learner().export_evidence());
        self.evidence = evidence.clone();
        let snapshot = engine.snapshot();
        self.emotion = Some(EmotionSnapshot::new(
            snapshot.continuous,
            snapshot.expected_precision,
            snapshot.inferred_precision,
        ));
        Ok(LessonReport {
            events,
            p_reward_lean: engine.model().likelihood().prob(0, 1),
            p_reward_rich: engine.model().likelihood().prob(1, 1),
            early_reward_rate: ratio(early_good, early_total),
            late_reward_rate: ratio(late_good, late_total),
            memory_episodes: stats.episodes,
            memory_retrievable_traces: stats.retrievable_traces,
            memory_clock_ns: stats.clock_ns,
            memory_persistent: stats.persistent,
            evidence,
        })
    }

    /// One memory-on decision: tick, recall, sense, decide, record.
    #[allow(clippy::too_many_arguments)]
    fn decision(
        memory: &mut LessonMemory,
        semantics: &mut memory::LessonSemantics,
        ticks: &mut u64,
        rng: &mut u64,
        engine: &mut Engine<'_, SparseGenerativeModel>,
        stage: u8,
        episode: usize,
        step: usize,
        context: &[u8],
        state: &mut usize,
        observation: &mut usize,
        options: &PracticeOptions,
    ) -> SoulResult<LessonEvent> {
        let at_ns = memory.tick();
        *ticks = ticks.saturating_add(1);
        // Recall the newest episode of this context *before* recording this step.
        let recalled = memory.recall_latest(stage, context)?;
        let recalled_key = recalled.as_ref().map(Episode::key);
        let recalled_retention = match &recalled_key {
            Some(key) => Some(memory.retention(key)?),
            None => None,
        };
        let recall_modulated_precision = match (&recalled, options.recall_modulates_precision) {
            (Some(previous), true) => {
                let base = engine.expected_precision();
                let gamma = base * (options.recall_gain * previous.valence).exp();
                if gamma.is_finite() && gamma > 0.0 {
                    engine.coupling_mut().set_expected_precision(gamma)?;
                    Some(gamma)
                } else {
                    None
                }
            }
            _ => None,
        };
        let decision = engine.step(*observation)?;
        *state = decision.action;
        *observation = observe_site(*state, rng);
        let rewarded = *observation == 1;
        let outcome: &[u8] = if rewarded { b"good" } else { b"bad" };
        let observation_bytes: &[u8] = if decision.belief.argmax().0 == 1 {
            b"site:rich"
        } else {
            b"site:lean"
        };
        // The teacher's non-linguistic comfort/discomfort is a separate field
        // from the world outcome even though the first lesson correlates them.
        let teacher_signal: i16 = if rewarded { 1 } else { -1 };
        let mut record = Episode::new(stage, episode as u32, step as u32, at_ns, context.to_vec());
        record.observation = observation_bytes.to_vec();
        record.action = *state as u16;
        record.world_outcome = outcome.to_vec();
        record.teacher_signal = teacher_signal;
        record.valence = decision.valence;
        record.expected_precision = decision.expected_precision;
        record.inferred_precision = decision.inferred_precision;
        record.charge = decision.charge;
        record.success = rewarded;
        // The trace is registered at the same instant as the episode.
        let trace = memory.sense(Sense::Haptic, outcome, 1, at_ns)?;
        record.trace_ids.push(trace.id);
        // The comfort/discomfort code is a deliberately distinct trace on the
        // echoic channel, so the teacher channel and the outcome channel are
        // separately addressable even though this first lesson correlates them.
        let teacher_payload: &[u8] = if rewarded { b"comfort" } else { b"discomfort" };
        let teacher_trace = memory.sense(Sense::Echoic, teacher_payload, 2, at_ns)?;
        record.teacher_trace_id = Some(teacher_trace.id);
        record.trace_ids.push(teacher_trace.id);
        let key = memory.record(&record)?;
        if options.derive_semantics {
            semantics.observe(&record)?;
        }
        let recalled_age_ns = recalled.as_ref().map(|previous| previous.age_ns(at_ns));
        Ok(LessonEvent {
            episode,
            step,
            action: *state,
            rewarded,
            expected_precision: decision.expected_precision,
            inferred_precision: decision.inferred_precision,
            at_ns,
            tick: *ticks,
            trace_id: Some(trace.id),
            recalled_world_outcome: recalled
                .as_ref()
                .map(|previous| previous.world_outcome.clone()),
            recalled_teacher_signal: recalled.as_ref().map(|previous| previous.teacher_signal),
            recalled_key,
            recalled_retention,
            recalled_age_ns,
            recall_modulated_precision,
            key: Some(key),
        })
    }

    /// Replays the newest `limit` episodes of `stage` through the learner (P1, M-12).
    ///
    /// Each replayed episode is re-perceived and re-learned once in replay
    /// order, so the stored episodes are fed back through the learner exactly as
    /// the P1 contract describes. Replay also reviews each episode, which is how
    /// repetition strengthens retention. Returns how many were replayed.
    pub fn replay(&mut self, stage: u8, limit: usize) -> SoulResult<usize> {
        let mut engine = Engine::new(&mut self.world, lesson_engine_config())?;
        replay_through(&mut engine, &mut self.memory, stage, limit)
    }

    /// A live semantic contingency for one context (M-15), when derived.
    pub fn contingency(
        &mut self,
        stage: u8,
        context: &[u8],
    ) -> SoulResult<Option<memory::Contingency>> {
        Ok(self.semantics.contingency(stage, context))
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

    /// The evidence exported by the most recent training run.
    ///
    /// `None` before any practice and on a runtime resumed from factors only.
    /// It is the same snapshot [`LessonReport::evidence`] carries, retained so
    /// [`Self::snapshot`] can build a complete checkpoint without threading the
    /// report through.
    pub const fn evidence(&self) -> Option<&LearningEvidence> {
        self.evidence.as_ref()
    }

    /// The affective loop at the end of the last training run, if any.
    pub const fn emotion_state(&self) -> Option<&EmotionSnapshot> {
        self.emotion.as_ref()
    }

    /// A complete checkpoint of the current runtime: factors, the last
    /// evidence snapshot (when one exists), the affect loop, and the memory root.
    pub fn snapshot(&self) -> SoulResult<SoulCheckpoint> {
        self.checkpoint(self.evidence.as_ref())
    }

    /// Folds a snapshot into the model's rows: restores evidence after a checkpoint.
    pub fn restore_evidence(&mut self, evidence: &LearningEvidence) -> SoulResult<()> {
        let mut engine = Engine::new(&mut self.world, engine_config_for(evidence))?;
        engine.learner_mut().restore_evidence(evidence)?;
        self.evidence = Some(evidence.clone());
        Ok(())
    }

    /// Export trained model weights, the learning evidence, lesson memory, and a
    /// readable summary of the demonstrated lesson.
    ///
    /// Files written under `directory`:
    ///
    /// * `soul-model.aiwm` — `AIWM` v1 factors;
    /// * `soul-model.alpha` — `ALPH1` evidence, when supplied in `evidence`;
    /// * `lesson-knowledge.json` — readable summary;
    /// * `memory/MANIFEST.json`, `memory/episodes.lep` — lesson memory;
    /// * `memory/traces.ltr` — only when the optional trace store is enabled.
    pub fn export_knowledge(
        &mut self,
        report: &LessonReport,
        directory: impl AsRef<Path>,
    ) -> SoulResult<()> {
        let evidence = self.evidence.clone();
        self.export_knowledge_with_evidence(report, directory, evidence.as_ref())
    }

    /// [`Self::export_knowledge`] with an explicit evidence snapshot to persist.
    pub fn export_knowledge_with_evidence(
        &mut self,
        report: &LessonReport,
        directory: impl AsRef<Path>,
        evidence: Option<&LearningEvidence>,
    ) -> SoulResult<()> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory)?;
        crate::memory::write_atomic(&directory.join(MODEL_FACTORS_FILE), &self.model_weights())?;
        if let Some(evidence) = evidence {
            write_evidence(&directory.join(MODEL_EVIDENCE_FILE), evidence)?;
        }
        if let Some(emotion) = &self.emotion {
            emotion.write(&directory.join(MODEL_EMOTION_FILE))?;
        }
        if self.memory.is_persistent() {
            self.memory.export_to(directory)?;
        }
        let memory_stats = self.memory.stats();
        let summary = format!(
            concat!(
                "{{\n",
                "  \"format\": \"Soul Lesson L summary v2\",\n",
                "  \"samples\": {},\n",
                "  \"p_reward_lean\": {:.8},\n",
                "  \"p_reward_rich\": {:.8},\n",
                "  \"early_reward_rate\": {:.8},\n",
                "  \"late_reward_rate\": {:.8},\n",
                "  \"recalled_events\": {},\n",
                "  \"memory_episodes\": {},\n",
                "  \"memory_clock_ns\": {},\n",
                "  \"memory_persistent\": {},\n",
                "  \"evidence_mass\": {},\n",
                "  \"checkpoint\": \"{}\",\n",
                "  \"memory_manifest\": \"memory/MANIFEST.json\",\n",
                "  \"memory_episodes_file\": \"memory/episodes.lep\",\n",
                "  \"learning_evidence\": \"{}\",\n",
                "  \"emotion_state\": \"{}\"\n",
                "}}\n"
            ),
            report.events.len(),
            report.p_reward_lean,
            report.p_reward_rich,
            report.early_reward_rate,
            report.late_reward_rate,
            report.recalled_events(),
            memory_stats.episodes,
            memory_stats.clock_ns,
            memory_stats.persistent,
            evidence.map(LearningEvidence::total_mass).unwrap_or(0.0),
            MODEL_FACTORS_FILE,
            MODEL_EVIDENCE_FILE,
            MODEL_EMOTION_FILE,
        );
        fs::write(directory.join(LESSON_KNOWLEDGE_FILE), summary)?;
        Ok(())
    }

    /// Aggregate memory statistics.
    pub fn memory_stats(&self) -> MemoryStats {
        self.memory.stats()
    }

    /// A one-line human-readable memory summary.
    pub fn memory_summary(&self) -> String {
        let stats = self.memory.stats();
        format!(
            "{} episodes, {} retrievable traces, clock {} ns, {}",
            stats.episodes,
            stats.retrievable_traces,
            stats.clock_ns,
            if stats.persistent {
                "persistent"
            } else {
                "volatile"
            }
        )
    }

    /// Borrow lesson memory (read-only).
    pub const fn memory(&self) -> &LessonMemory {
        &self.memory
    }

    /// Borrow lesson memory (mutable): review, forget, checkpoint, commit.
    pub const fn memory_mut(&mut self) -> &mut LessonMemory {
        &mut self.memory
    }

    /// Borrow derived semantic/procedural memory.
    pub const fn semantics(&self) -> &memory::LessonSemantics {
        &self.semantics
    }

    /// The current checkpoint triple.
    pub fn checkpoint(&self, evidence: Option<&LearningEvidence>) -> SoulResult<SoulCheckpoint> {
        Ok(SoulCheckpoint {
            factors: self.model_weights(),
            evidence: evidence
                .map(memory::encode_evidence)
                .transpose()
                .map_err(|error| Box::new(error) as Box<dyn Error>)?,
            memory_dir: self.memory.root().map(Path::to_path_buf),
            emotion: self.emotion,
        })
    }
}

/// Perceives and re-learns the newest `limit` episodes of `stage`, oldest first.
fn replay_through(
    engine: &mut Engine<'_, SparseGenerativeModel>,
    memory: &mut LessonMemory,
    stage: u8,
    limit: usize,
) -> SoulResult<usize> {
    if !memory.is_enabled() || limit == 0 {
        return Ok(0);
    }
    let episodes = memory.recall_recent(stage, limit)?;
    let mut replayed = 0;
    for episode in episodes.iter().rev() {
        // Replay order is causal: oldest first.
        engine.reset();
        let outcome = usize::from(episode.success);
        engine.step(1 - outcome)?;
        engine.step(outcome)?;
        replayed += 1;
        let key = episode.key();
        let at_ns = memory.now_ns();
        memory.review(&key, at_ns)?;
    }
    engine.flush()?;
    Ok(replayed)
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

/// The engine configuration an evidence snapshot was produced under: same
/// learning rate, same prior, same commit policy, same lesson practice settings.
fn engine_config_for(evidence: &LearningEvidence) -> EngineConfig {
    EngineConfig {
        learning: LearningConfig {
            learning_rate: evidence.learning_rate,
            prior: match evidence.prior {
                PriorKind::Flat { alpha0 } => PriorSpec::Flat { alpha0 },
                PriorKind::Centered { scale } => PriorSpec::Centered { scale },
            },
            commit: match evidence.commit {
                EvidenceCommit::Immediate => active_inference::learn::CommitMode::Immediate,
                EvidenceCommit::Deferred => active_inference::learn::CommitMode::Deferred,
            },
        },
        ..lesson_engine_config()
    }
}

/// Adapts the durable `EMST` snapshot into the engine's resumable snapshot.
///
/// Only the **affective loop** is carried across the checkpoint. Perception
/// restarts from the model prior because `practice_with` resets the engine at
/// every trial anyway, so the belief, log-evidence and step counter are not part
/// of the lesson checkpoint (`EMST` does not claim to hold them).
fn engine_snapshot_from(
    snapshot: &EmotionSnapshot,
) -> SoulResult<active_inference::EngineSnapshot> {
    Ok(active_inference::EngineSnapshot {
        // The two-site lesson's state space; `restore_snapshot` re-checks it.
        belief: SparseVec::point_mass(2, 0)?,
        prev_action: None,
        log_evidence: 0.0,
        steps: 0,
        continuous: snapshot.engine,
        expected_precision: snapshot.expected_precision,
        inferred_precision: snapshot.inferred_precision,
        rng: 0x5EED,
    })
}

fn ratio(good: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        good as f64 / total as f64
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
            "rich site should be learned as good: {}",
            report.p_reward_rich
        );
        assert!(
            report.p_reward_lean < 0.25,
            "lean site should be learned as bad: {}",
            report.p_reward_lean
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
        assert!(dir.join(MODEL_FACTORS_FILE).is_file());
        let summary = fs::read_to_string(dir.join(LESSON_KNOWLEDGE_FILE)).unwrap();
        assert!(summary.contains("Lesson L summary"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn every_step_writes_a_typed_episode() {
        let mut model = SoulModel::new().unwrap();
        let report = model.practice(3, 4).unwrap();
        assert_eq!(report.memory_episodes, 12);
        assert!(report.memory_clock_ns > 0);
        assert!(report.events.iter().all(|event| event.key.is_some()));
        for event in &report.events {
            let key = event.key.as_ref().unwrap();
            let episode = model.memory().recall(key).unwrap().unwrap();
            assert_eq!(episode.at_ns, event.at_ns);
            assert_eq!(
                episode.world_outcome,
                if event.rewarded {
                    b"good".to_vec()
                } else {
                    b"bad".to_vec()
                }
            );
            assert_eq!(episode.teacher_signal, if event.rewarded { 1 } else { -1 });
            assert!(!episode.trace_ids.is_empty());
        }
    }

    #[test]
    fn the_affect_loop_survives_a_checkpoint_exactly() {
        let mut model = SoulModel::new().unwrap();
        let first = model.practice(3, 4).unwrap();
        let captured = *model
            .emotion_state()
            .expect("training captures the affect loop");

        // Serialize exactly as the artifact would, then rebuild the checkpoint.
        let bytes = captured.encode().unwrap();
        let decoded = memory::EmotionSnapshot::decode(&bytes).unwrap();
        assert_eq!(decoded, captured, "EMST is bit-exact");

        let mut checkpoint = model.snapshot().unwrap();
        checkpoint.emotion = Some(decoded);
        let mut resumed = SoulModel::from_soul_checkpoint(&checkpoint).unwrap();
        assert_eq!(resumed.emotion_state(), Some(&captured));

        // Continuing from the restored loop reproduces the uninterrupted run.
        let straight = model.practice(1, 4).unwrap();
        let continued = resumed.practice(1, 4).unwrap();
        assert_eq!(
            straight.events.iter().map(|e| e.action).collect::<Vec<_>>(),
            continued
                .events
                .iter()
                .map(|e| e.action)
                .collect::<Vec<_>>(),
            "the resumed loop takes the same decisions"
        );
        assert_eq!(straight.p_reward_rich, continued.p_reward_rich);
        assert_eq!(first.events.len(), 12);
        // The captured loop is the one that produced the last decision.
        let last = straight.events.last().unwrap();
        assert_eq!(
            model.emotion_state().unwrap().expected_precision,
            last.expected_precision
        );
        assert_eq!(
            model.emotion_state().unwrap().inferred_precision,
            last.inferred_precision
        );
    }

    #[test]
    fn the_second_step_recalls_the_first() {
        let mut model = SoulModel::new().unwrap();
        let report = model.practice(1, 2).unwrap();
        assert!(report.events[0].recalled_key.is_none());
        let second = &report.events[1];
        assert_eq!(
            second.recalled_key.as_deref(),
            Some(report.events[0].key.as_deref().unwrap())
        );
        assert_eq!(
            second.recalled_world_outcome.as_deref(),
            Some(
                report.events[0]
                    .key
                    .as_ref()
                    .map(|_| {
                        if report.events[0].rewarded {
                            b"good".to_vec()
                        } else {
                            b"bad".to_vec()
                        }
                    })
                    .unwrap()
                    .as_slice()
            )
        );
        assert!(second.recalled_retention.unwrap() <= 1.0);
        assert!(second.recalled_age_ns.unwrap() > 0);
    }

    #[test]
    fn memory_ablation_changes_the_report() {
        let mut with_memory = SoulModel::new().unwrap();
        let on = with_memory
            .practice_with(4, 3, PracticeOptions::default())
            .unwrap();
        let mut without = SoulModel::new().unwrap();
        let off = without
            .practice_with(4, 3, PracticeOptions::memory_off())
            .unwrap();
        assert!(on.memory_episodes > 0);
        assert_eq!(off.memory_episodes, 0);
        assert!(on.memory_clock_ns > 0);
        assert_eq!(off.memory_clock_ns, 0);
        assert!(on.recalled_events() > 0);
        assert_eq!(off.recalled_events(), 0);
        assert_ne!(on, off);
        // The evidence of the training run is retained for checkpointing.
        let snapshot = with_memory.snapshot().unwrap();
        assert!(snapshot.evidence.is_some());
        assert_eq!(
            with_memory.evidence().map(LearningEvidence::total_mass),
            on.evidence.as_ref().map(LearningEvidence::total_mass)
        );
    }
}
