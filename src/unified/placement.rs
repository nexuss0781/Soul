//! Internal teacher-placement router. It deliberately adds no tool or catalog
//! fields: the teacher-facing contract stays frozen while the future teacher
//! can call this typed integration door.

use crate::memory::{MemoryLayers, MemoryResult};
use memory_systems::ExplicitKind;

/// A semantic destination in the existing memory architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementKind {
    Fact,
    Skill,
    Event,
    Temporary,
    CurrentTask,
}

/// Typed request accepted only by the embedding host, never by a JSON tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeacherPlacementRequest {
    /// Named destination layer.
    pub kind: PlacementKind,
    /// Stable nonempty key, at most [`MAX_PLACEMENT_FIELD_BYTES`].
    pub key: Vec<u8>,
    /// Opaque value, at most [`MAX_PLACEMENT_FIELD_BYTES`]. For `Skill`, this
    /// must be empty because the layer stores practice strength, not a procedure.
    pub value: Vec<u8>,
}

/// Bound for each caller-controlled placement field.
pub const MAX_PLACEMENT_FIELD_BYTES: usize = 4096;

/// Route a teacher-declared item to exactly one named memory layer.
pub(crate) fn place(
    layers: &mut MemoryLayers,
    kind: PlacementKind,
    key: &[u8],
    value: &[u8],
    at_ns: u64,
) -> MemoryResult<()> {
    match kind {
        PlacementKind::Fact => layers.remember_semantic(key, value, at_ns),
        // Procedural memory stores practice strength by skill key; it does not
        // pretend that arbitrary descriptive bytes are a learned procedure.
        PlacementKind::Skill => layers.practice(key, at_ns),
        PlacementKind::Event => layers.remember_episodic(key, value, at_ns),
        PlacementKind::Temporary => {
            layers.short_term_push(&[key, value], at_ns)?;
            Ok(())
        }
        PlacementKind::CurrentTask => {
            layers.working_speak(&[key, value], at_ns)?;
            Ok(())
        }
    }
}

/// Read back a routed explicit item through the same door.
pub(crate) fn recall_explicit(
    layers: &MemoryLayers,
    kind: PlacementKind,
    key: &[u8],
) -> MemoryResult<Option<Vec<u8>>> {
    match kind {
        PlacementKind::Fact => layers.recall(ExplicitKind::Semantic, key),
        PlacementKind::Event => layers.recall(ExplicitKind::Episodic, key),
        // Procedural memory's durable value is its strength, not arbitrary
        // descriptive bytes; return the exact f64 bit pattern in little-endian.
        PlacementKind::Skill => Ok(layers
            .procedure_strength(key)?
            .map(|strength| strength.to_bits().to_le_bytes().to_vec())),
        PlacementKind::Temporary => layers.short_term_recall(key),
        PlacementKind::CurrentTask => Ok(layers.working_recall(key)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_routes_use_only_the_named_memory_layers_door() {
        let mut layers = MemoryLayers::volatile().unwrap();
        place(&mut layers, PlacementKind::Fact, b"fact:sky", b"blue", 1).unwrap();
        place(
            &mut layers,
            PlacementKind::Skill,
            b"skill:reach",
            b"practice",
            2,
        )
        .unwrap();
        place(
            &mut layers,
            PlacementKind::Event,
            b"event:1",
            b"bell rang",
            3,
        )
        .unwrap();
        place(
            &mut layers,
            PlacementKind::Temporary,
            b"item",
            b"temporary",
            4,
        )
        .unwrap();
        place(
            &mut layers,
            PlacementKind::CurrentTask,
            b"task",
            b"sorting",
            5,
        )
        .unwrap();

        assert_eq!(
            recall_explicit(&layers, PlacementKind::Fact, b"fact:sky").unwrap(),
            Some(b"blue".to_vec())
        );
        assert_eq!(
            recall_explicit(&layers, PlacementKind::Event, b"event:1").unwrap(),
            Some(b"bell rang".to_vec())
        );
        assert!(layers.procedure_strength(b"skill:reach").unwrap().is_some());
        assert_eq!(
            layers.short_term_pop().unwrap(),
            Some(b"itemtemporary".to_vec())
        );
        assert!(layers.digest().working_items > 0);
        assert!(!layers.is_persistent());
    }
}
