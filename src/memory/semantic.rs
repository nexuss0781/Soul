//! Semantic and procedural lesson memory (P1: M-15, M-16).
//!
//! These are **derived** summaries over the episodic log, not a second source
//! of truth. They live in the shipped long-term engine's semantic and
//! procedural branches so the four-layer architecture stays the one memory
//! model (and so the `.ltm` durability path is the store's own, untouched by the
//! episode contract):
//!
//! * **semantic** — a stable contingency for one context: the running
//!   proportion of successful steps, `P(success | context)`;
//! * **procedural** — a repeated successful action sequence observed in one
//!   context: which action, and how often it worked.
//!
//! Neither is required by P0. Both are fed from the episodes the lesson writes,
//! so disabling them changes speed of access, never the record of what happened.

use memory_systems::engines::long_term_memory::{Key, Memory, Value};
use std::collections::BTreeSet;

use super::episode::{Episode, hex_encode};
use super::error::{MemoryError, MemoryResult};

/// Semantic contingency for one context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contingency {
    /// Successful steps observed in this context.
    pub successes: u32,
    /// Steps observed in this context.
    pub trials: u32,
    /// Most recent value of `P(success | context)`.
    pub p_success: f64,
}

/// Procedural habit observed in one context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Procedure {
    /// The action that repeatedly worked.
    pub action: u16,
    /// Times the action was chosen in this context.
    pub attempts: u32,
    /// Times it succeeded.
    pub successes: u32,
}

/// Semantic and procedural views over lesson episodes.
#[derive(Debug)]
pub struct LessonSemantics {
    /// The shipped long-term engine (volatile or `.ltm`-backed).
    memory: Memory,
    /// Clock used for mutation instants; never ahead of the lesson clock.
    now_ns: u64,
    /// `(stage, context, action)` triples with a practice record. Derived and
    /// volatile by design: it only bounds the procedural lookup, so it can be
    /// rebuilt by folding episodes again.
    practiced: BTreeSet<(u8, Vec<u8>, u16)>,
}

impl Default for LessonSemantics {
    fn default() -> Self {
        Self::new()
    }
}

impl LessonSemantics {
    /// A volatile semantic/procedural store.
    pub fn new() -> Self {
        Self {
            memory: Memory::new(),
            now_ns: 0,
            practiced: BTreeSet::new(),
        }
    }

    /// The number of semantic records.
    pub fn semantic_len(&self) -> usize {
        self.memory.semantic_len()
    }

    /// The number of procedural records.
    pub fn procedural_len(&self) -> usize {
        self.memory.procedural_len()
    }

    /// Folds one episode into the semantic contingency and the procedural habit.
    ///
    /// Called after the episode itself is recorded; failing to fold it is a
    /// derived-view loss, never an episodic loss.
    pub fn observe(&mut self, episode: &Episode) -> MemoryResult<()> {
        self.now_ns = self.now_ns.max(episode.at_ns);
        let key = semantic_key(episode.stage, &episode.context);
        let mut contingency = self
            .recall_semantic(episode.stage, &episode.context)?
            .unwrap_or(Contingency {
                successes: 0,
                trials: 0,
                p_success: 0.0,
            });
        contingency.trials = contingency.trials.saturating_add(1);
        contingency.successes = contingency
            .successes
            .saturating_add(u32::from(episode.success));
        contingency.p_success =
            f64::from(contingency.successes) / f64::from(contingency.trials.max(1));
        let semantic_value = format!(
            "v1;s;{};{};{:.17}",
            contingency.successes, contingency.trials, contingency.p_success
        );
        self.write_semantic(&key, semantic_value.as_bytes())?;

        // Procedural memory: the repeated *successful* action for this context.
        // The shipped engine owns the counts (`practice`) and the skill curve
        // (`strength = 1 - (1+n)^-0.4`), so this only decides *what* repeats.
        if episode.success {
            let mut procedure = self
                .recall_procedure(episode.stage, &episode.context)?
                .unwrap_or(Procedure {
                    action: episode.action,
                    attempts: 0,
                    successes: 0,
                });
            procedure.action = episode.action;
            procedure.successes = procedure.successes.saturating_add(1);
            let practice_key = repeated_action_key(episode.stage, &episode.context, episode.action);
            self.write_procedural(&practice_key, procedure.successes)?;
            self.practiced
                .insert((episode.stage, episode.context.clone(), episode.action));
        }
        Ok(())
    }

    /// Reads the semantic contingency for one context.
    pub fn recall_semantic(
        &mut self,
        stage: u8,
        context: &[u8],
    ) -> MemoryResult<Option<Contingency>> {
        let key = semantic_key(stage, context);
        let Ok(key) = Key::new(&key) else {
            return Ok(None);
        };
        let record = self
            .memory
            .retrieve_semantic(&key, self.now_ns)
            .map_err(|error| MemoryError::Sensory(error.to_string()))?;
        Ok(record.and_then(|record| parse_contingency(record.value().bytes())))
    }

    /// Reads the strongest repeated successful action for one context.
    ///
    /// The engine stores one record per `(context, action)`; this reports the
    /// action with the most successful repetitions, plus the engine's own
    /// practice count so callers can read its skill curve.
    pub fn recall_procedure(
        &mut self,
        stage: u8,
        context: &[u8],
    ) -> MemoryResult<Option<Procedure>> {
        let mut best: Option<Procedure> = None;
        let actions: Vec<u16> = self
            .practiced
            .range((stage, context.to_vec(), 0)..=(stage, context.to_vec(), u16::MAX))
            .map(|(_, _, action)| *action)
            .collect();
        for action in actions {
            let key = repeated_action_key(stage, context, action);
            let Ok(key) = Key::new(&key) else {
                continue;
            };
            let record = self
                .memory
                .procedural(&key, self.now_ns)
                .map_err(|error| MemoryError::Sensory(error.to_string()))?;
            if let Some(record) = record {
                let practices = record.practices();
                let candidate = Procedure {
                    action,
                    attempts: u32::try_from(practices).unwrap_or(u32::MAX),
                    successes: u32::try_from(practices).unwrap_or(u32::MAX),
                };
                if best
                    .as_ref()
                    .is_none_or(|current| candidate.attempts > current.attempts)
                {
                    best = Some(candidate);
                }
            }
        }
        Ok(best)
    }

    fn write_semantic(&mut self, key: &[u8], value: &[u8]) -> MemoryResult<()> {
        let key =
            Key::new(key).map_err(|_| MemoryError::Key("semantic key too long".to_owned()))?;
        let value =
            Value::new(value).map_err(|_| MemoryError::Invalid("semantic value too long"))?;
        self.memory
            .store_semantic(key, value, self.now_ns)
            .map_err(|error| MemoryError::Sensory(error.to_string()))
    }

    fn write_procedural(&mut self, key: &[u8], _successes: u32) -> MemoryResult<()> {
        let key =
            Key::new(key).map_err(|_| MemoryError::Key("procedural key too long".to_owned()))?;
        self.memory
            .practice(key, self.now_ns)
            .map_err(|error| MemoryError::Sensory(error.to_string()))
    }

    /// Borrow the underlying long-term engine (read-only).
    pub const fn engine(&self) -> &Memory {
        &self.memory
    }
}

/// Semantic key: `stage/{stage:02}/sem/{context_hex}` (or `-` for empty).
pub fn semantic_key(stage: u8, context: &[u8]) -> Vec<u8> {
    let context = if context.is_empty() {
        "-".to_owned()
    } else {
        hex_encode(context)
    };
    format!("stage/{stage:02}/sem/{context}").into_bytes()
}

/// Procedural key: `stage/{stage:02}/proc/{context_hex}` (or `-` for empty).
pub fn procedural_key(stage: u8, context: &[u8]) -> Vec<u8> {
    let context = if context.is_empty() {
        "-".to_owned()
    } else {
        hex_encode(context)
    };
    format!("stage/{stage:02}/proc/{context}").into_bytes()
}

/// One repeated action's practice key: `stage/{stage:02}/proc/{context}/act/{action:04}`.
pub fn repeated_action_key(stage: u8, context: &[u8], action: u16) -> Vec<u8> {
    let mut key = procedural_key(stage, context);
    key.extend_from_slice(format!("/act/{action:04}").as_bytes());
    key
}

fn parse_contingency(bytes: &[u8]) -> Option<Contingency> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut parts = text.split(';');
    if parts.next()? != "v1" || parts.next()? != "s" {
        return None;
    }
    Some(Contingency {
        successes: parts.next()?.parse().ok()?,
        trials: parts.next()?.parse().ok()?,
        p_success: parts.next()?.parse().ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn episode(context: &[u8], action: u16, success: bool, at_ns: u64) -> Episode {
        let mut episode = Episode::new(0, 0, 0, at_ns, context.to_vec());
        episode.action = action;
        episode.success = success;
        episode
    }

    #[test]
    fn contingencies_track_success_rate() {
        let mut semantics = LessonSemantics::new();
        for (index, success) in [true, true, false, true].into_iter().enumerate() {
            semantics
                .observe(&episode(b"cue", 1, success, index as u64 + 1))
                .unwrap();
        }
        let contingency = semantics.recall_semantic(0, b"cue").unwrap().unwrap();
        assert_eq!(contingency.trials, 4);
        assert_eq!(contingency.successes, 3);
        assert!((contingency.p_success - 0.75).abs() < 1e-12);
        assert_eq!(semantics.semantic_len(), 1);
    }

    #[test]
    fn procedures_track_repeated_successes() {
        let mut semantics = LessonSemantics::new();
        for at in 1..=3 {
            semantics.observe(&episode(b"cue", 1, true, at)).unwrap();
        }
        // A failure repeats nothing: only successes strengthen a habit.
        semantics.observe(&episode(b"cue", 0, false, 4)).unwrap();
        let procedure = semantics.recall_procedure(0, b"cue").unwrap().unwrap();
        assert_eq!(procedure.action, 1);
        assert_eq!(procedure.attempts, 3);
        // A second action that succeeded once is weaker than the repeated one.
        semantics.observe(&episode(b"cue", 2, true, 5)).unwrap();
        let strongest = semantics.recall_procedure(0, b"cue").unwrap().unwrap();
        assert_eq!(strongest.action, 1, "the most repeated action wins");
        assert_eq!(semantics.procedural_len(), 2);
        assert!(semantics.recall_procedure(1, b"cue").unwrap().is_none());
    }

    #[test]
    fn keys_are_hex_encoded_and_short() {
        assert_eq!(semantic_key(1, b"ab"), b"stage/01/sem/6162");
        assert_eq!(procedural_key(0, b""), b"stage/00/proc/-");
    }
}
