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

use memory_systems::engines::long_term_memory::Key;
use memory_systems::engines::long_term_memory::{Memory, Value};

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

        let procedure_key = procedural_key(episode.stage, &episode.context);
        let attempt = format!(
            "v1;p;{};{};{}",
            episode.action,
            u32::from(episode.success),
            1
        );
        self.write_procedural(&procedure_key, attempt.as_bytes())?;
        if episode.success {
            // The shipped engine owns the practice-strength bookkeeping
            // (power-law of practice): one repetition per successful step.
            let practice_key = repeated_action_key(episode.stage, &episode.context, episode.action);
            if let Ok(key) = Key::new(&practice_key) {
                let _ = self.memory.practice(key, self.now_ns);
            }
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

    /// Reads the procedural habit for one context.
    pub fn recall_procedure(
        &mut self,
        stage: u8,
        context: &[u8],
    ) -> MemoryResult<Option<Procedure>> {
        let key = procedural_key(stage, context);
        let Ok(key) = Key::new(&key) else {
            return Ok(None);
        };
        let record = self
            .memory
            .procedural(&key, self.now_ns)
            .map_err(|error| MemoryError::Sensory(error.to_string()))?;
        Ok(record.and_then(|record| parse_procedure(record.key().bytes())))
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

    fn write_procedural(&mut self, key: &[u8], value: &[u8]) -> MemoryResult<()> {
        let key =
            Key::new(key).map_err(|_| MemoryError::Key("procedural key too long".to_owned()))?;
        let _value =
            Value::new(value).map_err(|_| MemoryError::Invalid("procedural value too long"))?;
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

fn parse_procedure(bytes: &[u8]) -> Option<Procedure> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut parts = text.split(';');
    if parts.next()? != "v1" || parts.next()? != "p" {
        return None;
    }
    Some(Procedure {
        action: parts.next()?.parse().ok()?,
        attempts: parts.next()?.parse().ok()?,
        successes: parts.next()?.parse().ok()?,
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
        semantics.observe(&episode(b"cue", 0, false, 4)).unwrap();
        let record = semantics
            .memory
            .procedural(&Key::new(&repeated_action_key(0, b"cue", 1)).unwrap(), 4)
            .unwrap()
            .unwrap();
        assert_eq!(record.practices(), 3);
        assert!(record.strength() > 0.0);
        assert!(semantics.procedural_len() >= 1);
        assert!(semantics.recall_procedure(1, b"cue").unwrap().is_none());
    }

    #[test]
    fn keys_are_hex_encoded_and_short() {
        assert_eq!(semantic_key(1, b"ab"), b"stage/01/sem/6162");
        assert_eq!(procedural_key(0, b""), b"stage/00/proc/-");
    }
}
