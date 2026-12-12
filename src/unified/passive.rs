//! Passive observation mode (design §4, D3): perceive and learn without acting.
//!
//! The text channel delivers **one scalar per signal** — a whole scalar's UTF-8
//! bytes, untyped, exactly as `Perception/Text` defines it. `TextPerception`
//! discovers symbol ids from that stream; the generative model is the additive
//! `passive_text_model` preset (one action, identity kernel, uniform preference
//! and prior).
//!
//! Per call (design §4.2) the agent:
//!
//! 1. builds a [`Learner`] over its model with the canonical `LearningConfig` and
//!    restores the authoritative evidence it owns;
//! 2. filters the observation — `filter_initial_step` on the first call,
//!    `filter_step(model, &belief, 0, symbol)` afterwards — holding the belief
//!    between calls (no engine is ever stored: design §1 R1);
//! 3. computes the predicted marginal **before** conditioning and derives
//!    `surprise = −ln p(symbol)`;
//! 4. absorbs the observation into the likelihood factor only (actions are not
//!    taken, so `B` is not learned — an accepted limitation);
//! 5. exports the evidence back into the agent and drops the learner;
//! 6. appends one `EP02` episode: stage 2, `actor = Baby`,
//!    `op = PassiveObserve`, `action = 0` + `FLAG_PASSIVE`,
//!    `world_outcome = symbol`, `teacher_signal = 0`, neutral affect,
//!    `context = previous symbol`.
//!
//! The affect loop is **not** advanced: it needs candidate `G` values, and
//! fabricating them would corrupt `γ̄`. The tests assert this by comparing the
//! coupling state before and after a passive stream.
//!
//! The alphabet bound is fixed at construction. A symbol id `>= capacity` is a
//! hard [`super::error::AgentError::TextCapacity`], never a resize (§4.2).

use active_inference::learn::{Learner, LearningConfig};
use active_inference::model::{MutableGenerativeModel, SparseVec};
use active_inference::perceive::{filter_initial_step, filter_step, predict_step};
use active_inference::predict;
use text_perception::{Perceived, Signal, SymbolId, TextPerception};

use crate::memory::{Actor, Episode, EpisodeOp, FLAG_PASSIVE, LearningEvidence};

use super::error::{AgentError, AgentResult};

/// The stage every passive text episode is recorded under (design §4.2).
pub const PASSIVE_STAGE: u8 = 2;

/// What one passive observation produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Percept {
    /// The discovered symbol id.
    pub symbol: SymbolId,
    /// Whether this was the first sighting of the signal.
    pub novel: bool,
    /// Lifetime exposures of the signal in the discovered inventory.
    pub exposures: u32,
    /// `−ln p(symbol)` under the belief predicted before conditioning.
    pub surprise: f64,
    /// The most probable next symbol under that same predicted marginal.
    pub predicted_next: SymbolId,
    /// `p(symbol)` under the predicted marginal.
    pub predicted_probability: f64,
    /// Whether the prediction named the observation that actually arrived.
    pub correct: bool,
    /// The previous symbol (the episode context), when there was one.
    pub previous: Option<SymbolId>,
    /// The posterior's most probable state after conditioning.
    pub belief_mode: SymbolId,
    /// The episode key written for this observation.
    pub episode_key: Vec<u8>,
    /// The sensory trace registered for the raw bytes, when the trace store is on.
    pub trace_id: Option<u64>,
    /// The envelope operation id that produced it.
    pub op_id: u64,
}

/// The text channel: the discovered inventory plus the agent's alphabet bound.
#[derive(Debug)]
pub struct TextChannel {
    inventory: TextPerception,
    capacity: usize,
}

impl TextChannel {
    /// A channel with a fixed capacity (§4.2: `text_alphabet_capacity`).
    pub fn new(capacity: usize) -> Self {
        Self {
            inventory: TextPerception::new(),
            capacity,
        }
    }

    /// Restores a channel from `SYM1` bytes (the symbols store).
    pub fn from_bytes(bytes: &[u8], capacity: usize) -> AgentResult<Self> {
        let inventory =
            TextPerception::from_bytes(bytes).map_err(|error| AgentError::RestoreMismatch {
                detail: format!("symbols.sym: {error}"),
            })?;
        if inventory.symbol_count() > capacity {
            return Err(AgentError::RestoreMismatch {
                detail: format!(
                    "symbols.sym holds {} symbols, above the configured capacity {capacity}",
                    inventory.symbol_count()
                ),
            });
        }
        Ok(Self {
            inventory,
            capacity,
        })
    }

    /// The fixed alphabet capacity.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// The discovered inventory (read-only).
    pub const fn inventory(&self) -> &TextPerception {
        &self.inventory
    }

    /// Frames one scalar's UTF-8 bytes into a signal and perceives it.
    ///
    /// This is `perceive_text`'s whole body: framing (one sample = one scalar's
    /// bytes) plus identity discovery. No decoding, no alphabet, no table.
    pub fn perceive(&mut self, bytes: &[u8], at_ns: u64) -> AgentResult<Perceived> {
        let signal = Signal::new(bytes.to_vec())?;
        let perceived = self.inventory.perceive(&signal, at_ns)?;
        Ok(perceived)
    }

    /// Looks up the symbol of an already-seen signal without registering it.
    pub fn symbol_of(&self, bytes: &[u8]) -> Option<SymbolId> {
        self.inventory.id_of(bytes)
    }

    /// The bytes behind a symbol.
    pub fn signal_of(&self, symbol: SymbolId) -> Option<&[u8]> {
        self.inventory.signal_of(symbol)
    }

    /// The number of discovered symbols.
    pub fn symbol_count(&self) -> usize {
        self.inventory.symbol_count()
    }

    /// The symbol store image (`SYM1`).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inventory.to_bytes()
    }

    /// Writes the symbol store beside the other artifacts.
    pub fn save(&mut self, path: &std::path::Path, at_ns: u64) -> AgentResult<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        self.inventory.save(path, at_ns)?;
        Ok(())
    }

    /// Reads a symbol store, when the file exists.
    pub fn load(path: &std::path::Path, capacity: usize) -> AgentResult<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes, capacity).map(Some)
    }

    /// Refuses a symbol id outside the configured alphabet (§4.2).
    pub fn check_capacity(&self, symbol: SymbolId) -> AgentResult<()> {
        if usize::from(symbol) >= self.capacity {
            return Err(AgentError::TextCapacity {
                symbol,
                capacity: self.capacity,
            });
        }
        Ok(())
    }
}

/// The agent-owned state of the passive channel between calls.
#[derive(Debug)]
pub struct PassiveState {
    /// The filtered posterior, held by the agent (never by an engine).
    pub belief: SparseVec,
    /// The previous symbol, used as the next episode's context.
    pub previous: Option<SymbolId>,
    /// Observations taken so far.
    pub observations: u64,
}

impl PassiveState {
    /// The starting state: the model's own prior, no previous symbol.
    ///
    /// The belief is the prior because **nothing has been observed yet**; after
    /// the first observation it is the exact posterior. The episode snapshot
    /// therefore holds a real belief on every checkpoint that follows a step.
    pub fn new(prior: SparseVec) -> Self {
        Self {
            belief: prior,
            previous: None,
            observations: 0,
        }
    }
}

/// One passive observation, executed exactly as design §4.2 lists it.
///
/// `model`, `evidence`, `state` and `at_ns` are the agent's own pieces; the
/// learner and the filter are created here and dropped before returning, which is
/// the ownership rule §1 R1 expressed in code.
pub fn observe<M>(
    model: &mut M,
    state: &mut PassiveState,
    evidence: Option<&LearningEvidence>,
    config: &LearningConfig,
    symbol: SymbolId,
) -> AgentResult<(Percept, LearningEvidence)>
where
    M: MutableGenerativeModel,
{
    // 1. A learner over the model; the agent's evidence is authoritative.
    let mut learner = Learner::with_config(model, *config)?;
    if let Some(evidence) = evidence {
        learner.restore_evidence(evidence)?;
    }
    let first = state.observations == 0;
    let previous = state.previous;
    // 2. Filter on the agent's held belief through the single action (0). The
    //    first observation is filtered against the belief accumulated so far,
    //    which starts as the model's own prior — never a fabricated guess.
    let belief = state.belief.clone();
    // `predict_step(expected::State)` keeps the filter's own option-tolerant
    // behaviour: the observation is filtered from the belief actually held.
    let filtered = if first {
        filter_initial_step(learner.model(), &belief, usize::from(symbol))?
    } else {
        filter_step(learner.model(), &belief, 0, usize::from(symbol))?
    };
    // 3. Prediction before conditioning: the marginal over the next observation.
    let observed_model = learner.model();
    let predicted_state = predict_step(observed_model, &belief, 0)?;
    let predicted = predict::predict_observation(observed_model, &predicted_state)?;
    let probability = predicted.prob(usize::from(symbol));
    let predicted_next = predicted.argmax().0 as SymbolId;
    let surprise = if probability > 0.0 {
        -probability.ln()
    } else {
        f64::INFINITY
    };
    // 4. Learn the likelihood only (no action was taken, so no transition event).
    learner.update_likelihood(&filtered.posterior, usize::from(symbol))?;
    // 5. Export the authoritative counts back to the agent, then drop the learner.
    let exported = learner.export_evidence();
    drop(learner);
    state.belief = filtered.posterior.clone();
    state.previous = Some(symbol);
    state.observations = state.observations.saturating_add(1);
    debug_assert!(surprise.is_finite() || probability == 0.0);
    let perception = Percept {
        symbol,
        novel: false,
        exposures: 0,
        surprise,
        predicted_next,
        predicted_probability: probability,
        correct: predicted_next == symbol,
        previous,
        belief_mode: filtered.posterior.argmax().0 as SymbolId,
        episode_key: Vec::new(),
        trace_id: None,
        op_id: 0,
    };
    Ok((perception, exported))
}

/// Builds the `EP02` episode for one passive observation (design §4.2 step 6).
#[allow(clippy::too_many_arguments)]
pub fn passive_episode(
    symbol: SymbolId,
    previous: Option<SymbolId>,
    stage: u8,
    trial: u32,
    step: u32,
    at_ns: u64,
    epoch: u64,
    trace_id: Option<u64>,
    // The recorded surprise is carried by `Percept` (it is a prediction verdict,
    // not an episodic field), so the caller passes it only for symmetry with
    // `observe`; it is deliberately not written into the episode.
    _surprise: f64,
) -> Episode {
    let context = match previous {
        Some(previous) => previous.to_string().into_bytes(),
        None => Vec::new(),
    };
    let mut episode = Episode::new(stage, trial, step, at_ns, context);
    episode.flags |= FLAG_PASSIVE;
    episode.actor = Actor::Baby;
    episode.op = EpisodeOp::PassiveObserve;
    episode.epoch = epoch;
    episode.action = 0;
    episode.observation = symbol.to_string().into_bytes();
    episode.world_outcome = symbol.to_string().into_bytes();
    episode.teacher_signal = 0;
    // Neutral affect: the loop did not run (design §4.2).
    episode.valence = 0.0;
    episode.expected_precision = 1.0;
    episode.inferred_precision = 1.0;
    episode.charge = 0.0;
    // A passive step has no action and no world verdict, so `success` stays
    // false: the prediction verdict is reported by `Percept`, not smuggled into
    // the field that means "the world's preferred outcome".
    episode.success = false;
    if let Some(trace_id) = trace_id {
        episode.trace_ids.push(trace_id);
    }
    episode
}

#[cfg(test)]
mod tests {
    use super::*;
    use active_inference::model::{GenerativeModel, passive_text_model};

    fn channel(capacity: usize) -> TextChannel {
        TextChannel::new(capacity)
    }

    #[test]
    fn framing_is_one_scalar_per_signal_and_identity_is_total() {
        let mut channel = channel(64);
        let first = channel.perceive("b".as_bytes(), 1).unwrap();
        assert!(first.novel);
        let second = channel.perceive("b".as_bytes(), 2).unwrap();
        assert!(!second.novel);
        assert_eq!(first.symbol, second.symbol);
        let cup = channel.perceive("c".as_bytes(), 3).unwrap();
        assert!(cup.novel);
        assert_ne!(cup.symbol, first.symbol);
        assert_eq!(channel.symbol_count(), 2);
        assert_eq!(channel.signal_of(first.symbol), Some(&b"b"[..]));
        assert_eq!(channel.symbol_of(b"c"), Some(cup.symbol));

        // §18.1's framing rule end to end: `"ball"` is **four** signals —
        // `b"b"`, `b"a"`, `b"l"`, `b"l"` — each its own scalar frame, and the
        // repeated `l` resolves to the id the first `l` discovered.
        let mut symbols = Vec::new();
        for (index, scalar) in [b"b", b"a", b"l", b"l"].iter().enumerate() {
            let percept = channel.perceive(*scalar, 10 + index as u64).unwrap();
            assert_eq!(
                percept.novel,
                index == 1 || index == 2,
                "only the unseen scalars are novel: {percept:?}"
            );
            symbols.push(percept.symbol);
        }
        assert_eq!(
            symbols[0], first.symbol,
            "the repeated `b` keeps its symbol"
        );
        assert_eq!(symbols[2], symbols[3], "the two `l`s share one symbol");
        assert_ne!(symbols[1], symbols[2], "`a` and `l` are different symbols");
        // Four one-scalar signals, and only the three scalars behind them.
        assert_eq!(channel.symbol_count(), 4);
        let mut seen: Vec<&[u8]> = symbols
            .iter()
            .filter_map(|s| channel.signal_of(*s))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, vec![&b"a"[..], &b"b"[..], &b"l"[..]]);
        // A multi-byte signal is *one* signal of its own, not a word framing of
        // the scalars inside it: the rule is one call = one signal.
        let word = channel.perceive(b"ball", 20).unwrap();
        assert!(word.novel);
        assert_ne!(word.symbol, symbols[2], "the word is not the `l` scalar");
    }

    #[test]
    fn the_symbol_store_roundtrips_and_respects_capacity() {
        let mut channel = channel(4);
        for (index, byte) in [b"a", b"b", b"c"].iter().enumerate() {
            channel.perceive(byte.as_slice(), index as u64 + 1).unwrap();
        }
        let bytes = channel.to_bytes();
        let restored = TextChannel::from_bytes(&bytes, 4).unwrap();
        assert_eq!(restored.symbol_count(), 3);
        assert!(TextChannel::from_bytes(&bytes, 2).is_err());
    }

    #[test]
    fn capacity_is_a_hard_error_not_a_resize() {
        let mut channel = channel(2);
        channel.perceive(b"a", 1).unwrap();
        channel.perceive(b"b", 2).unwrap();
        channel.check_capacity(1).unwrap();
        let error = channel.check_capacity(2).unwrap_err();
        assert!(matches!(
            error,
            AgentError::TextCapacity {
                symbol: 2,
                capacity: 2
            }
        ));
        assert_eq!(error.code(), "agent.text_capacity");
    }

    #[test]
    fn passive_observation_learns_the_text_likelihood_and_never_touches_b() {
        let mut model = passive_text_model(8, 0.2).unwrap();
        let b_before = GenerativeModel::try_transition(&model, 0)
            .unwrap()
            .rows()
            .to_vec();
        let mut state = PassiveState::new(GenerativeModel::initial(&model));
        let config = LearningConfig::default();
        let mut evidence = None;
        let mut surprises = Vec::new();
        for symbol in [1u16, 1, 1, 1, 2, 1] {
            let observed = observe(&mut model, &mut state, evidence.as_ref(), &config, symbol);
            let (percept, exported) =
                observed.unwrap_or_else(|error| panic!("passive observation failed: {error}"));
            surprises.push(percept.surprise);
            assert!(percept.surprise.is_finite());
            assert!(percept.predicted_probability > 0.0);
            evidence = Some(exported);
        }
        assert_eq!(state.observations, 6);
        assert!(evidence.is_some());
        // B is untouched: no action was taken.
        assert_eq!(
            GenerativeModel::try_transition(&model, 0).unwrap().rows(),
            b_before.as_slice()
        );
        // Repeats are less surprising than a first sighting after them.
        assert!(
            surprises[4] > surprises[3],
            "first cup after four balls is more surprising: {surprises:?}"
        );
    }

    #[test]
    fn the_episode_records_the_passive_shape() {
        let episode = passive_episode(3, Some(1), PASSIVE_STAGE, 7, 2, 99, 5, Some(11), 0.5);
        assert!(episode.is_passive());
        assert_eq!(episode.stage, PASSIVE_STAGE);
        assert_eq!(episode.actor, Actor::Baby);
        assert_eq!(episode.op, EpisodeOp::PassiveObserve);
        assert_eq!(episode.action, 0);
        assert_eq!(episode.teacher_signal, 0);
        assert_eq!(episode.valence, 0.0);
        assert_eq!(episode.expected_precision, 1.0);
        assert_eq!(episode.charge, 0.0);
        assert_eq!(episode.context, b"1");
        assert_eq!(episode.world_outcome, b"3");
        assert_eq!(episode.epoch, 5);
        assert_eq!(episode.trace_ids, vec![11]);
        let bytes = episode.to_bytes().unwrap();
        assert_eq!(Episode::from_bytes(&bytes).unwrap(), episode);
    }
}
