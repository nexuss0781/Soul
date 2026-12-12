//! Semantic and procedural lesson memory — **derived by folding episodes**
//! (unified design §3.5, D5: one durable notebook).
//!
//! There is no second store. [`LessonSemantics`] is a pure fold over the episode
//! log: for every `(stage, context, action)` it counts attempts and successes,
//! and reports `P(success | context, action)`. Procedural strength applies the
//! shipped power law of practice
//! ([`procedure_strength`](memory_systems::engines::long_term_memory::procedure_strength))
//! to the folded practice count.
//!
//! Consequences that matter:
//!
//! * **Deterministic.** Same episodes ⇒ same views, always. A restart rebuilds
//!   exactly what the previous session computed, so nothing has to be persisted
//!   for the views to be correct.
//! * **No volatile string container.** The retired `"v1;s;…"` encoding and the
//!   `long_term_memory::Memory` scratchpad no longer participate in the lesson
//!   path at all.
//! * **Tombstones are respected.** [`Self::rebuild`] takes the set of forgotten
//!   keys from the journal, so a forgotten episode stops influencing the views
//!   the moment it is forgotten — and stays forgotten across restarts.

use std::collections::{BTreeMap, BTreeSet};

use super::episode::{Episode, hex_encode};
use super::error::MemoryResult;

/// Semantic contingency for one `(stage, context, action)` cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// Attempts observed with this action in this context.
    pub attempts: u32,
    /// Successful attempts.
    pub successes: u32,
    /// Learned `P(success | context, action)`, in `[0, 1]`.
    pub p_success: f64,
}

/// Semantic contingency for one context, folded across actions.
#[derive(Clone, Debug, PartialEq)]
pub struct Contingency {
    /// Successful steps observed in this context.
    pub successes: u32,
    /// Steps observed in this context.
    pub trials: u32,
    /// `P(success | context)`.
    pub p_success: f64,
    /// Per-action breakdown, ordered by action.
    pub actions: Vec<(u16, Cell)>,
}

impl Contingency {
    /// The action with the highest success rate, breaking ties toward the
    /// smallest action index. Ties are decided deterministically so the fold is
    /// reproducible.
    pub fn best_action(&self) -> Option<(u16, Cell)> {
        let mut best: Option<(u16, Cell)> = None;
        for &(action, cell) in &self.actions {
            best = Some(match best {
                None => (action, cell),
                Some((best_action, best_cell)) => {
                    if cell.p_success > best_cell.p_success
                        || (cell.p_success == best_cell.p_success && action < best_action)
                    {
                        (action, cell)
                    } else {
                        (best_action, best_cell)
                    }
                }
            });
        }
        best
    }
}

/// Procedural habit observed in one context: the repeated successful action and
/// the strength the power law of practice assigns to its practice count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Procedure {
    /// The action that repeatedly worked.
    pub action: u16,
    /// Times the action succeeded in this context (the practice count).
    pub attempts: u32,
    /// Times it succeeded.
    pub successes: u32,
    /// `procedure_strength(successes)`.
    pub strength: f64,
}

/// Deterministic semantic/procedural views over the episode log.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LessonSemantics {
    /// `(stage, context, action) → (attempts, successes)`.
    cells: BTreeMap<(u8, Vec<u8>, u16), (u32, u32)>,
    /// Clock of the newest folded episode; kept for reporting only.
    now_ns: u64,
}

impl LessonSemantics {
    /// An empty fold.
    pub fn new() -> Self {
        Self::default()
    }

    /// Folds a whole episode log, skipping forgotten keys.
    ///
    /// This is the one entry point used on open and after replay: `rebuild` is
    /// idempotent and order-independent (counts commute), so a restart produces
    /// bit-identical views to the session that recorded the episodes.
    pub fn rebuild<'a, I>(episodes: I, tombstoned: &BTreeSet<Vec<u8>>) -> MemoryResult<Self>
    where
        I: IntoIterator<Item = &'a Episode>,
    {
        let mut semantics = Self::new();
        for episode in episodes {
            if tombstoned.contains(&episode.key()) {
                continue;
            }
            semantics.fold(episode);
        }
        Ok(semantics)
    }

    /// Folds one episode into the counters.
    pub fn observe(&mut self, episode: &Episode) -> MemoryResult<()> {
        self.fold(episode);
        Ok(())
    }

    fn fold(&mut self, episode: &Episode) {
        self.now_ns = self.now_ns.max(episode.at_ns);
        let entry = self
            .cells
            .entry((episode.stage, episode.context.clone(), episode.action))
            .or_insert((0, 0));
        entry.0 = entry.0.saturating_add(1);
        if episode.success {
            entry.1 = entry.1.saturating_add(1);
        }
    }

    /// The folded contingency for one context.
    pub fn contingency(&self, stage: u8, context: &[u8]) -> Option<Contingency> {
        let mut actions: Vec<(u16, Cell)> = Vec::new();
        let mut attempts = 0u32;
        let mut successes = 0u32;
        for ((folded_stage, folded_context, action), (trials, wins)) in &self.cells {
            if *folded_stage != stage || folded_context.as_slice() != context {
                continue;
            }
            actions.push((
                *action,
                Cell {
                    attempts: *trials,
                    successes: *wins,
                    p_success: ratio(*wins, *trials),
                },
            ));
            attempts = attempts.saturating_add(*trials);
            successes = successes.saturating_add(*wins);
        }
        if actions.is_empty() {
            return None;
        }
        actions.sort_by_key(|(action, _)| *action);
        Some(Contingency {
            successes,
            trials: attempts,
            p_success: ratio(successes, attempts),
            actions,
        })
    }

    /// The folded contingency for one `(stage, context, action)` cell.
    pub fn cell(&self, stage: u8, context: &[u8], action: u16) -> Option<Cell> {
        self.cells
            .get(&(stage, context.to_vec(), action))
            .map(|(trials, wins)| Cell {
                attempts: *trials,
                successes: *wins,
                p_success: ratio(*wins, *trials),
            })
    }

    /// The strongest repeated successful action in one context, with the shipped
    /// power law of practice applied to the folded count.
    pub fn procedure(&self, stage: u8, context: &[u8]) -> Option<Procedure> {
        let contingency = self.contingency(stage, context)?;
        let mut best: Option<(u16, Cell)> = None;
        for &(action, cell) in &contingency.actions {
            if cell.successes == 0 {
                continue;
            }
            best = Some(match best {
                None => (action, cell),
                Some((best_action, best_cell)) => {
                    if cell.successes > best_cell.successes
                        || (cell.successes == best_cell.successes && action < best_action)
                    {
                        (action, cell)
                    } else {
                        (best_action, best_cell)
                    }
                }
            });
        }
        best.map(|(action, cell)| Procedure {
            action,
            attempts: cell.attempts,
            successes: cell.successes,
            strength: procedure_strength(u64::from(cell.successes)),
        })
    }

    /// Number of distinct `(stage, context, action)` cells with practice.
    pub fn cell_len(&self) -> usize {
        self.cells.len()
    }

    /// Number of distinct contexts with practice.
    pub fn semantic_len(&self) -> usize {
        self.cells
            .keys()
            .map(|(stage, context, _)| (*stage, context.clone()))
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// Number of distinct contexts holding a successful action.
    pub fn procedural_len(&self) -> usize {
        self.cells
            .iter()
            .filter(|(_, (_, wins))| *wins > 0)
            .map(|((stage, context, _), _)| (*stage, context.clone()))
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// The newest folded instant, nanoseconds.
    pub fn now_ns(&self) -> u64 {
        self.now_ns
    }
}

/// The shipped power law of practice, re-exported so the fold cannot drift from
/// the long-term engine's own curve.
pub use memory_systems::engines::long_term_memory::procedure_strength;

fn ratio(successes: u32, attempts: u32) -> f64 {
    if attempts == 0 {
        0.0
    } else {
        f64::from(successes) / f64::from(attempts)
    }
}

/// Semantic cell key: `stage/{stage:02}/act/{action:04}/ctx/{context_hex}`
/// (a readable identifier for reports; the fold itself is the source of truth).
pub fn semantic_key(stage: u8, context: &[u8]) -> Vec<u8> {
    let context = if context.is_empty() {
        "-".to_owned()
    } else {
        hex_encode(context)
    };
    format!("stage/{stage:02}/sem/{context}").into_bytes()
}

/// Procedural cell key: `stage/{stage:02}/proc/{context_hex}`.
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
        let contingency = semantics.contingency(0, b"cue").unwrap();
        assert_eq!(contingency.trials, 4);
        assert_eq!(contingency.successes, 3);
        assert!((contingency.p_success - 0.75).abs() < 1e-12);
        assert_eq!(semantics.semantic_len(), 1);
        assert_eq!(contingency.actions.len(), 1);
    }

    #[test]
    fn procedures_track_repeated_successes() {
        let mut semantics = LessonSemantics::new();
        for at in 1..=3 {
            semantics.observe(&episode(b"cue", 1, true, at)).unwrap();
        }
        // A failure repeats nothing: only successes strengthen a habit.
        semantics.observe(&episode(b"cue", 0, false, 4)).unwrap();
        let procedure = semantics.procedure(0, b"cue").unwrap();
        assert_eq!(procedure.action, 1);
        assert_eq!(procedure.attempts, 3);
        assert_eq!(procedure.successes, 3);
        assert!((procedure.strength - procedure_strength(3)).abs() < 1e-12);
        // A second action that succeeded once is weaker than the repeated one.
        semantics.observe(&episode(b"cue", 2, true, 5)).unwrap();
        let strongest = semantics.procedure(0, b"cue").unwrap();
        assert_eq!(strongest.action, 1, "the most repeated action wins");
        assert_eq!(semantics.procedural_len(), 1);
        assert!(semantics.procedure(1, b"cue").is_none());
    }

    #[test]
    fn the_fold_is_deterministic_and_order_independent() {
        let episodes: Vec<Episode> = (0..12)
            .map(|step| episode(b"cue", (step % 3) as u16, step % 2 == 0, step as u64 + 1))
            .collect();
        let mut forward = LessonSemantics::new();
        for record in &episodes {
            forward.observe(record).unwrap();
        }
        let mut backward = LessonSemantics::new();
        for record in episodes.iter().rev() {
            backward.observe(record).unwrap();
        }
        assert_eq!(forward, backward);
        let empty = BTreeSet::new();
        let rebuilt = LessonSemantics::rebuild(&episodes, &empty).unwrap();
        assert_eq!(rebuilt, forward);
    }

    #[test]
    fn rebuild_skips_tombstoned_episodes() {
        let episodes: Vec<Episode> = (0..4)
            .map(|step| episode(b"cue", 1, true, step as u64 + 1))
            .collect();
        let empty = BTreeSet::new();
        let full = LessonSemantics::rebuild(&episodes, &empty).unwrap();
        assert_eq!(full.cell(0, b"cue", 1).unwrap().attempts, 4);

        let mut tombstoned = BTreeSet::new();
        tombstoned.insert(episodes[0].key());
        let reduced = LessonSemantics::rebuild(&episodes, &tombstoned).unwrap();
        assert_eq!(reduced.cell(0, b"cue", 1).unwrap().attempts, 3);
    }

    #[test]
    fn best_action_breaks_ties_deterministically() {
        let mut semantics = LessonSemantics::new();
        semantics.observe(&episode(b"cue", 3, true, 1)).unwrap();
        semantics.observe(&episode(b"cue", 1, true, 2)).unwrap();
        let contingency = semantics.contingency(0, b"cue").unwrap();
        assert_eq!(contingency.best_action().unwrap().0, 1);
    }

    #[test]
    fn keys_are_hex_encoded_and_stable() {
        assert_eq!(semantic_key(1, b"ab"), b"stage/01/sem/6162");
        assert_eq!(procedural_key(0, b""), b"stage/00/proc/-");
        assert_eq!(
            repeated_action_key(0, b"ab", 7),
            b"stage/00/proc/6162/act/0007"
        );
    }
}
