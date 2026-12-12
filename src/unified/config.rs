//! `UnifiedConfig` — the one canonical configuration (design §2, D6).
//!
//! The unified layer **constructs** `EngineConfig` / `LearningConfig` explicitly
//! from this struct; it never relies on the three divergent crate defaults. The
//! full configuration is written into every checkpoint (§6), and a resume
//! refuses a checkpoint whose recorded configuration differs from the opening
//! one unless the caller passes `allow_config_change = true` (journaled).
//!
//! Defaults are the lesson-proven values from the design's §2 table, pinned by
//! `unified_config_defaults_match_the_design_table`.

use active_inference::emotion_coupling::CouplingConfig;
use active_inference::engine::{ActionRule, EngineConfig};
use active_inference::learn::{CommitMode, LearningConfig, PriorSpec};
use active_inference::model::Prob;

use crate::memory::{DEFAULT_STEP_NS, fnv1a64};

/// The ONE configuration the unified model reads (design §2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedConfig {
    /// Planning horizon `H` (default 3).
    pub horizon: usize,
    /// Candidate beam width `K` (default 8).
    pub beam: usize,
    /// Affective update rate `eta` (default 0.5).
    pub eta: Prob,
    /// Initial expected/inferred precision (default 1.0).
    pub initial_precision: Prob,
    /// Action rule (default `Sample { seed: 0x5EED }` — lessons need exploration).
    pub action_rule: ActionRule,
    /// Soft-count learning rate (default 1.0).
    pub learning_rate: Prob,
    /// Dirichlet prior (default flat, `alpha0 = 1.0` — the lesson's prior).
    pub prior: PriorSpec,
    /// Model write-back policy (default immediate).
    pub commit: CommitMode,
    /// Continuous/discrete emotion cross-connect configuration (crate default).
    pub coupling: CouplingConfig,
    /// Simulated step length, nanoseconds (default 1 s).
    pub step_ns: u64,
    /// Whether the optional `LTR1` raw-trace store is enabled (default off).
    pub trace_store: bool,
    /// Bounded episodes per stage; `0` is unbounded (default 0).
    pub stage_cap: usize,

    // ---- values §4/§5 require, recorded in the same checkpoint ----------------
    /// Maximum discovered symbols the passive text model can hold (design §4.2:
    /// default 64). A symbol id `>= capacity` is a hard error, never a resize.
    pub text_alphabet_capacity: usize,
    /// Uniform leakage of the passive text likelihood (design §4.1, `noise`).
    pub passive_noise: Prob,
    /// Habit reinforcement for a comfort signal of `+1` (§5.2: `+0.25`).
    pub reinforcement_delta: Prob,
    /// Habit logit clamp, symmetric (§5.2: `4.0`).
    pub habit_clamp: Prob,
    /// Probe-gate margin: a probe distribution must beat the untutored baseline
    /// by at least this much for the gate to pass (§5.3).
    pub probe_gate_margin: Prob,
    /// Steps in one teacher-off probe block (§5.3). A block is a real,
    /// untaught trial; `0` falls back to the lesson's `steps`, so a probe is
    /// never empty. The default (24) is larger than the lesson's own blocks
    /// because a probe **measures** the taught action's rate: 12 draws from a
    /// three-action marginal are too few to read a 0.1 margin reliably, so the
    /// gate's block is sized for the measurement, not for the curriculum.
    pub probe_steps: u32,
    /// γ̂ clamp-saturation events tolerated in one trial before halting (§7).
    pub clamp_burst_threshold: u64,
    /// Candidate-beam first-action quota (`BeamConfig::with_first_action_quota`).
    ///
    /// Without a quota, the beam is free to spend every slot on the currently
    /// cheapest first action: with `H=3`, `K=8` and `N_U=3` the retained set can
    /// be all-`a=0`, the action marginal collapses to `[1, 0, 0]`, and neither
    /// learning nor the §5.3 probe gate can ever see another action. A quota of
    /// `2` reserves the best two prefixes of each first action (2·3 = 6 <= 8),
    /// so every action stays representable while the beam still ranks.
    pub first_action_quota: usize,
}

impl Default for UnifiedConfig {
    fn default() -> Self {
        Self {
            horizon: 3,
            beam: 8,
            eta: 0.5,
            initial_precision: 1.0,
            action_rule: ActionRule::Sample { seed: 0x5EED },
            learning_rate: 1.0,
            prior: PriorSpec::Flat { alpha0: 1.0 },
            commit: CommitMode::Immediate,
            coupling: CouplingConfig::default(),
            step_ns: DEFAULT_STEP_NS,
            trace_store: false,
            stage_cap: 0,
            text_alphabet_capacity: 64,
            passive_noise: 0.1,
            reinforcement_delta: 0.25,
            habit_clamp: 4.0,
            probe_gate_margin: 0.0,
            probe_steps: 24,
            clamp_burst_threshold: 64,
            first_action_quota: 2,
        }
    }
}

impl UnifiedConfig {
    /// The canonical configuration of a **passive-text** agent (§4): the same
    /// §2 defaults, with the alphabet bound and leakage set explicitly.
    pub fn passive(capacity: usize, noise: Prob) -> Self {
        Self {
            text_alphabet_capacity: capacity,
            passive_noise: noise,
            ..Self::default()
        }
    }

    /// The engine configuration this config implies — constructed explicitly,
    /// never inherited from a crate default.
    pub fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            horizon: self.horizon,
            beam: self.beam,
            eta: self.eta,
            initial_precision: self.initial_precision,
            coupling: self.coupling,
            learning: self.learning_config(),
            action_rule: self.action_rule,
            first_action_quota: self.first_action_quota,
            ..EngineConfig::default()
        }
    }

    /// The learner configuration this config implies.
    pub const fn learning_config(&self) -> LearningConfig {
        LearningConfig {
            learning_rate: self.learning_rate,
            prior: self.prior,
            commit: self.commit,
        }
    }

    /// Memory open options derived from the config.
    pub fn memory_options(&self) -> crate::memory::MemoryOpenOptions {
        let options = crate::memory::MemoryOpenOptions::default()
            .with_step_ns(self.step_ns)
            .with_stage_cap(self.stage_cap);
        if self.trace_store {
            options.with_trace_store()
        } else {
            options
        }
    }

    /// The habit delta for one teacher comfort code (`+1 → +δ`, `0 → 0`,
    /// `−1 → −δ`), from the locked §5.2 table.
    pub fn reinforcement_for(&self, comfort: i16) -> Prob {
        match comfort {
            0 => 0.0,
            value if value > 0 => self.reinforcement_delta,
            _ => -self.reinforcement_delta,
        }
    }

    /// Validates the configuration eagerly (delegates to the engine's own checks).
    pub fn validate(&self) -> Result<(), String> {
        if self.horizon == 0 {
            return Err("horizon must be positive".to_owned());
        }
        if self.beam == 0 {
            return Err("beam must be positive".to_owned());
        }
        if self.text_alphabet_capacity == 0 {
            return Err("text_alphabet_capacity must be positive".to_owned());
        }
        if !(0.0..1.0).contains(&self.passive_noise) || !self.passive_noise.is_finite() {
            return Err("passive_noise must be finite and in [0, 1)".to_owned());
        }
        if !self.reinforcement_delta.is_finite() || self.reinforcement_delta < 0.0 {
            return Err("reinforcement_delta must be finite and >= 0".to_owned());
        }
        if !self.habit_clamp.is_finite() || self.habit_clamp <= 0.0 {
            return Err("habit_clamp must be finite and > 0".to_owned());
        }
        if !self.probe_gate_margin.is_finite() {
            return Err("probe_gate_margin must be finite".to_owned());
        }
        self.engine_config()
            .validate()
            .map_err(|error| format!("engine configuration is invalid: {error:?}"))?;
        Ok(())
    }

    /// A stable 64-bit digest of every field, for `memory_health` and for telling
    /// two configurations apart in a journal.
    pub fn digest(&self) -> u64 {
        fnv1a64(self.canonical().as_bytes())
    }

    /// The canonical text encoding the digest is computed over. Every field is
    /// included, so two configs that differ anywhere have different digests with
    /// overwhelming probability and identity elsewhere.
    pub fn canonical(&self) -> String {
        format!(
            concat!(
                "unified-config-v1;h={};b={};eta={:.17};p0={:.17};rule={};",
                "lr={:.17};prior={};commit={};",
                "coupling={:.17},{:.17},{:.17},{:.17},{:.17},{:.17};",
                "step_ns={};traces={};cap={};alpha={};noise={:.17};",
                "delta={:.17};clamp={:.17};margin={:.17};probe_steps={};burst={};quota={}"
            ),
            self.horizon,
            self.beam,
            self.eta,
            self.initial_precision,
            match self.action_rule {
                ActionRule::Sample { seed } => format!("sample:{seed}"),
                ActionRule::Argmax => "argmax".to_owned(),
            },
            self.learning_rate,
            match self.prior {
                PriorSpec::Flat { alpha0 } => format!("flat:{alpha0:.17}"),
                PriorSpec::Centered { scale } => format!("centered:{scale:.17}"),
            },
            match self.commit {
                CommitMode::Immediate => "immediate",
                CommitMode::Deferred => "deferred",
            },
            self.coupling.dt,
            self.coupling.valence_gain,
            self.coupling.measurement_noise,
            self.coupling.precision_scale,
            self.coupling.precision_floor,
            self.coupling.precision_cap,
            self.step_ns,
            self.trace_store,
            self.stage_cap,
            self.text_alphabet_capacity,
            self.passive_noise,
            self.reinforcement_delta,
            self.habit_clamp,
            self.probe_gate_margin,
            self.probe_steps,
            self.clamp_burst_threshold,
            self.first_action_quota,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Design §2: every value in the table, pinned.
    #[test]
    fn unified_config_defaults_match_the_design_table() {
        let config = UnifiedConfig::default();
        assert_eq!(config.horizon, 3, "§2 horizon");
        assert_eq!(config.beam, 8, "§2 beam");
        assert_eq!(config.eta, 0.5, "§2 eta (EngineConfig::default)");
        assert_eq!(config.initial_precision, 1.0, "§2 initial_precision");
        assert_eq!(
            config.action_rule,
            ActionRule::Sample { seed: 0x5EED },
            "§2 action_rule (lesson config: exploration required)"
        );
        assert_eq!(config.learning_rate, 1.0, "§2 learning_rate");
        assert_eq!(
            config.prior,
            PriorSpec::Flat { alpha0: 1.0 },
            "§2 prior (lesson config overrides Centered)"
        );
        assert_eq!(config.commit, CommitMode::Immediate, "§2 commit");
        assert_eq!(
            config.coupling,
            CouplingConfig {
                dt: 1.0,
                valence_gain: 0.5,
                measurement_noise: 0.2,
                precision_scale: 1.0,
                precision_floor: 1e-3,
                precision_cap: 10.0,
            },
            "§2 coupling (emotion_coupling defaults)"
        );
        assert_eq!(config.step_ns, 1_000_000_000, "§2 step_ns");
        assert!(!config.trace_store, "§2 trace_store off");
        assert_eq!(config.stage_cap, 0, "§2 stage_cap unbounded");
    }

    #[test]
    fn defaults_are_valid_and_build_the_engine_config_explicitly() {
        let config = UnifiedConfig::default();
        config.validate().unwrap();
        let engine = config.engine_config();
        assert_eq!(engine.horizon, config.horizon);
        assert_eq!(engine.beam, config.beam);
        assert_eq!(engine.eta, config.eta);
        assert_eq!(engine.initial_precision, config.initial_precision);
        assert_eq!(engine.coupling, config.coupling);
        assert_eq!(engine.action_rule, config.action_rule);
        // The learner config is the canonical one, not `EngineConfig::default`'s
        // centred prior (design §2 rule).
        assert_eq!(engine.learning.prior, PriorSpec::Flat { alpha0: 1.0 });
        assert_eq!(engine.learning.learning_rate, 1.0);
    }

    #[test]
    fn digests_separate_any_field_change() {
        let base = UnifiedConfig::default();
        let digest = base.digest();
        assert_eq!(digest, UnifiedConfig::default().digest());

        let mut other = base;
        other.horizon = 4;
        assert_ne!(digest, other.digest());

        let mut other = base;
        other.coupling.precision_cap = 9.0;
        assert_ne!(digest, other.digest());

        let mut other = base;
        other.action_rule = ActionRule::Argmax;
        assert_ne!(digest, other.digest());

        let mut other = base;
        other.commit = CommitMode::Deferred;
        assert_ne!(digest, other.digest());

        let mut other = base;
        other.trace_store = true;
        assert_ne!(digest, other.digest());

        // §5.3's probe block size and the beam's first-action quota are part of
        // the configuration, so a checkpoint whose probe measurement or
        // coverage changed is not the same configuration.
        let mut other = base;
        other.probe_steps = 48;
        assert_ne!(digest, other.digest());

        let mut other = base;
        other.first_action_quota = 1;
        assert_ne!(digest, other.digest());
    }

    #[test]
    fn the_locked_reward_table_is_the_configs() {
        let config = UnifiedConfig::default();
        assert_eq!(config.reinforcement_for(1), 0.25);
        assert_eq!(config.reinforcement_for(0), 0.0);
        assert_eq!(config.reinforcement_for(-1), -0.25);
        assert_eq!(config.habit_clamp, 4.0);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let cases = [
            UnifiedConfig {
                horizon: 0,
                ..UnifiedConfig::default()
            },
            UnifiedConfig {
                passive_noise: 1.0,
                ..UnifiedConfig::default()
            },
            UnifiedConfig {
                text_alphabet_capacity: 0,
                ..UnifiedConfig::default()
            },
            UnifiedConfig {
                habit_clamp: 0.0,
                ..UnifiedConfig::default()
            },
        ];
        for config in cases {
            assert!(
                config.validate().is_err(),
                "a policy-violating config must be refused: {config:?}"
            );
        }
    }
}
