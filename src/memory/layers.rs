//! `MemoryLayers` — the façade door to every *layer kind* of the four-layer
//! memory architecture (unified design §3.1; integration map §3 "Memory (all
//! kinds)").
//!
//! The lesson notebook (`LEP1`/`JRN1`) stays the one durable *episodic* store
//! (D5). The façade is not on that critical path, but its layers are real,
//! shipped, tested components — sensory ring, short-term queue, working memory,
//! long-term episodic/semantic/procedural/priming/conditioning, and the
//! multi-model loader. The design makes them **available on demand through the
//! façade door**: reachable whenever a lesson or a teacher needs them, never
//! wired into every step, never deleted.
//!
//! ```text
//! MemoryLayers (volatile by default)
//!   ├─ sense / short_term_push / short_term_pop / rehearse   (fast layers)
//!   ├─ working_speak / working_bind / working_focus           (working memory)
//!   ├─ remember_semantic / remember_episodic / recall         (long-term explicit)
//!   ├─ practice / prime / condition                           (implicit kinds)
//!   └─ facade() / facade_mut()                                (the 57-op surface)
//! ```
//!
//! A [`MemoryLayers`] opened with a root also keeps the four native layer files
//! (`memory.smem`, `.stmem`, `.wmem`, `.ltm`) — the layer persistence the design
//! permits "when those layers persist". Nothing here writes the lesson stores.

use memory_systems::ExplicitKind;
use memory_systems::{
    ClockMode, ExplicitKind as FacadeExplicitKind, MemoryConfig, MemorySystems, Persistence, Sense,
    Stimulus, WorkingModality,
};

use super::error::{MemoryError as LessonError, MemoryResult};

/// A façade-backed set of layer kinds, volatile unless given a root.
pub struct MemoryLayers {
    system: MemorySystems,
    persistent: bool,
    root: Option<std::path::PathBuf>,
    /// Replayable writes accumulated while volatile, so checkpoint can move
    /// placement state behind the durable layer door without flattening it.
    pending_writes: Vec<LayerWrite>,
}

#[derive(Clone, Debug)]
enum LayerWrite {
    Semantic {
        key: Vec<u8>,
        value: Vec<u8>,
        at_ns: u64,
    },
    Episodic {
        key: Vec<u8>,
        value: Vec<u8>,
        at_ns: u64,
    },
    Practice {
        key: Vec<u8>,
        at_ns: u64,
    },
    ShortTerm {
        items: Vec<Vec<u8>>,
        at_ns: u64,
    },
    WorkingSpeak {
        items: Vec<Vec<u8>>,
        at_ns: u64,
    },
}

impl std::fmt::Debug for MemoryLayers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryLayers")
            .field("persistent", &self.persistent)
            .field("now_ns", &self.system.now_ns())
            .finish()
    }
}

impl MemoryLayers {
    /// Volatile layers: nothing touches the filesystem.
    pub fn volatile() -> MemoryResult<Self> {
        let system =
            MemorySystems::open(MemoryConfig::default(), ClockMode::manual()).map_err(facade)?;
        Ok(Self {
            system,
            persistent: false,
            root: None,
            pending_writes: Vec::new(),
        })
    }

    /// Layers persisted under `dir` as the four native files.
    pub fn open(dir: &std::path::Path) -> MemoryResult<Self> {
        std::fs::create_dir_all(dir)
            .map_err(|source| LessonError::io("creating layer root", source))?;
        let config = MemoryConfig {
            persistence: Persistence::dir_every_write(dir),
            ..MemoryConfig::default()
        };
        // `dir_every_write` takes the directory; the four layer files live there
        // under their canonical names (`memory.smem`, `.stmem`, `.wmem`, `.ltm`).
        let system = MemorySystems::open(config, ClockMode::manual()).map_err(facade)?;
        Ok(Self {
            system,
            persistent: true,
            root: Some(dir.to_path_buf()),
            pending_writes: Vec::new(),
        })
    }

    /// Whether the four native files are in use.
    pub const fn is_persistent(&self) -> bool {
        self.persistent
    }

    /// The persistent root when one owns native layer stores.
    pub fn root_path(&self) -> Option<&std::path::Path> {
        self.root.as_deref()
    }

    /// Move the layer state to a persistent root. Volatile placement writes are
    /// replayed through this façade; persistent state is copied as its four
    /// native stores and reopened at the destination.
    pub fn persist_to(&mut self, dir: &std::path::Path) -> MemoryResult<()> {
        if self.root.as_deref() == Some(dir) {
            self.commit()?;
            return Ok(());
        }
        if self.persistent {
            self.commit()?;
            std::fs::create_dir_all(dir)
                .map_err(|source| LessonError::io("creating checkpoint layer root", source))?;
            if let Some(root) = &self.root {
                for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
                    let source = root.join(name);
                    if source.is_file() {
                        std::fs::copy(&source, dir.join(name)).map_err(|source| {
                            LessonError::io("copying checkpoint layer store", source)
                        })?;
                    }
                }
            }
            *self = Self::open(dir)?;
            return Ok(());
        }

        if ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"]
            .iter()
            .any(|name| dir.join(name).exists())
        {
            return Err(LessonError::Sensory(
                "checkpoint layer files already exist without an attached layer owner".into(),
            ));
        }
        let mut persisted = Self::open(dir)?;
        for write in &self.pending_writes {
            match write {
                LayerWrite::Semantic { key, value, at_ns } => {
                    persisted.remember_semantic(key, value, *at_ns)?;
                }
                LayerWrite::Episodic { key, value, at_ns } => {
                    persisted.remember_episodic(key, value, *at_ns)?;
                }
                LayerWrite::Practice { key, at_ns } => persisted.practice(key, *at_ns)?,
                LayerWrite::ShortTerm { items, at_ns } => {
                    let refs = items.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    persisted.short_term_push(&refs, *at_ns)?;
                }
                LayerWrite::WorkingSpeak { items, at_ns } => {
                    let refs = items.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    persisted.working_speak(&refs, *at_ns)?;
                }
            }
        }
        persisted.commit()?;
        *self = persisted;
        Ok(())
    }

    /// Export the current layer image to a checkpoint root without moving this
    /// runtime's ownership. Volatile placement writes are replayed through the
    /// same façade into a short-lived persistent instance; existing checkpoint
    /// layer files are replaced as one layer image.
    pub fn export_to(&mut self, dir: &std::path::Path) -> MemoryResult<()> {
        if self.root.as_deref() == Some(dir) {
            self.commit()?;
            return Ok(());
        }
        if self.persistent {
            self.commit()?;
            std::fs::create_dir_all(dir)
                .map_err(|source| LessonError::io("creating checkpoint layer root", source))?;
            if let Some(root) = &self.root {
                for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
                    let source = root.join(name);
                    if source.is_file() {
                        std::fs::copy(&source, dir.join(name)).map_err(|source| {
                            LessonError::io("copying checkpoint layer store", source)
                        })?;
                    }
                }
            }
            return Ok(());
        }

        if dir.exists() {
            std::fs::remove_dir_all(dir)
                .map_err(|source| LessonError::io("replacing checkpoint layer root", source))?;
        }
        let mut persisted = Self::open(dir)?;
        for write in &self.pending_writes {
            match write {
                LayerWrite::Semantic { key, value, at_ns } => {
                    persisted.remember_semantic(key, value, *at_ns)?;
                }
                LayerWrite::Episodic { key, value, at_ns } => {
                    persisted.remember_episodic(key, value, *at_ns)?;
                }
                LayerWrite::Practice { key, at_ns } => {
                    persisted.practice(key, *at_ns)?;
                }
                LayerWrite::ShortTerm { items, at_ns } => {
                    let refs = items.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    persisted.short_term_push(&refs, *at_ns)?;
                }
                LayerWrite::WorkingSpeak { items, at_ns } => {
                    let refs = items.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    persisted.working_speak(&refs, *at_ns)?;
                }
            }
        }
        persisted.commit()?;
        Ok(())
    }

    fn remember_volatile_write(&mut self, write: LayerWrite) {
        if !self.persistent {
            self.pending_writes.push(write);
        }
    }

    /// The façade (read-only): every operation not wrapped here stays reachable.
    pub fn facade(&self) -> &MemorySystems {
        &self.system
    }

    /// The façade (mutable): the whole documented surface stays reachable.
    pub fn facade_mut(&mut self) -> &mut MemorySystems {
        &mut self.system
    }

    /// Advances the layers' manual clock to `at_ns` (never backwards).
    pub fn advance_to(&mut self, at_ns: u64) {
        let now = self.system.now_ns();
        if at_ns > now {
            self.system.advance_ns(at_ns - now);
        }
    }

    // ---------------------------------------------------------------- sensory
    /// Registers one percept in the **sensory** layer.
    pub fn sense(&mut self, modality: Sense, payload: &[u8], at_ns: u64) -> MemoryResult<u64> {
        self.advance_to(at_ns);
        let stimulus = Stimulus::new(modality, payload, 0);
        let report = self.system.sense_at(&stimulus, at_ns).map_err(facade)?;
        Ok(report.id)
    }

    /// The `k`-th most recent retrievable trace of a modality (`k = 0` newest).
    pub fn trace(&self, modality: Sense, k: usize) -> Option<Vec<u8>> {
        self.system
            .last_trace(modality, k)
            .map(|trace| trace.payload)
    }

    // -------------------------------------------------------------- short-term
    /// Binds `items` into one chunk and enqueues it in **short-term** memory.
    pub fn short_term_push(&mut self, items: &[&[u8]], at_ns: u64) -> MemoryResult<u64> {
        self.advance_to(at_ns);
        let id = self.system.enqueue_at(items, 0, at_ns).map_err(facade)?;
        self.remember_volatile_write(LayerWrite::ShortTerm {
            items: items.iter().map(|item| item.to_vec()).collect(),
            at_ns,
        });
        Ok(id)
    }

    /// Looks up the newest temporary placement by its first chunk item without
    /// consuming the short-term queue.
    pub fn short_term_recall(&self, key: &[u8]) -> MemoryResult<Option<Vec<u8>>> {
        let chunks = self.system.short_term_status().map_err(facade)?;
        Ok(chunks.iter().rev().find_map(|chunk| {
            (chunk.items.first().map(Vec::as_slice) == Some(key))
                .then(|| chunk.items.get(1).cloned())
                .flatten()
        }))
    }

    /// Pops the oldest **short-term** chunk's payload.
    pub fn short_term_pop(&mut self) -> MemoryResult<Option<Vec<u8>>> {
        Ok(self
            .system
            .dequeue()
            .map_err(facade)?
            .map(|chunk| chunk.items.concat()))
    }

    /// Rehearses a short-term chunk, extending its retention.
    pub fn rehearse(&mut self, chunk_id: u64, at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system.rehearse_at(chunk_id, at_ns).map_err(facade)
    }

    // --------------------------------------------------------- working memory
    /// Admits one phonological item into **working memory**.
    pub fn working_speak(&mut self, atoms: &[&[u8]], at_ns: u64) -> MemoryResult<u64> {
        self.advance_to(at_ns);
        let report = self.system.speak(atoms, 1, 0).map_err(facade)?;
        self.remember_volatile_write(LayerWrite::WorkingSpeak {
            items: atoms.iter().map(|atom| atom.to_vec()).collect(),
            at_ns,
        });
        Ok(report.id)
    }

    /// Admits one visuospatial item into **working memory**.
    pub fn working_observe(&mut self, atoms: &[&[u8]], at_ns: u64) -> MemoryResult<u64> {
        self.advance_to(at_ns);
        let report = self.system.observe_visual(atoms, 0).map_err(facade)?;
        Ok(report.id)
    }

    /// Binds working-memory items into one episodic-buffer binding.
    pub fn working_bind(
        &mut self,
        phonological: Option<u64>,
        visual: Option<u64>,
        at_ns: u64,
    ) -> MemoryResult<u64> {
        self.advance_to(at_ns);
        self.system.bind(phonological, visual, None).map_err(facade)
    }

    /// Sets the **working-memory** focus to one task.
    pub fn working_focus(
        &mut self,
        task: u64,
        modality: WorkingModality,
        at_ns: u64,
    ) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system.focus(task, modality).map_err(facade)
    }

    /// Blocks or releases a working-memory modality (inhibition).
    pub fn working_inhibit(
        &mut self,
        modality: Option<WorkingModality>,
        blocked: bool,
        at_ns: u64,
    ) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system.inhibit(modality, blocked).map_err(facade)
    }

    /// Looks up the newest current-task placement by its first phonological
    /// atom, without mutating the working-memory queue.
    pub fn working_recall(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.system
            .working_items(WorkingModality::Phonological)
            .into_iter()
            .rev()
            .find_map(|item| {
                (item.atoms.first().map(Vec::as_slice) == Some(key))
                    .then(|| item.atoms.get(1).cloned())
                    .flatten()
            })
    }

    /// The **working-memory** executive state (focus, inhibition, load).
    pub fn executive(&self) -> memory_systems::ExecutiveReport {
        self.system.executive()
    }

    // ----------------------------------------------------------- long-term
    /// Stores a **long-term semantic** fact (teacher-allowed route, §8).
    pub fn remember_semantic(&mut self, key: &[u8], value: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system
            .remember_semantic(key, value, Some(at_ns))
            .map_err(facade)?;
        self.remember_volatile_write(LayerWrite::Semantic {
            key: key.to_vec(),
            value: value.to_vec(),
            at_ns,
        });
        Ok(())
    }

    /// Stores a **long-term episodic** record outside the lesson notebook.
    pub fn remember_episodic(&mut self, key: &[u8], value: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system
            .remember_episodic(key, value, Some(at_ns))
            .map_err(facade)?;
        self.remember_volatile_write(LayerWrite::Episodic {
            key: key.to_vec(),
            value: value.to_vec(),
            at_ns,
        });
        Ok(())
    }

    /// Recalls one long-term explicit record's value.
    pub fn recall(&self, kind: ExplicitKind, key: &[u8]) -> MemoryResult<Option<Vec<u8>>> {
        Ok(self
            .system
            .recall(facade_kind(kind), key)
            .map_err(facade)?
            .map(|record| record.value))
    }

    /// Reviews a long-term record, strengthening retention.
    pub fn review(&mut self, kind: ExplicitKind, key: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system
            .review(facade_kind(kind), key, Some(at_ns))
            .map_err(facade)
    }

    /// Forgets one long-term record (layer-side; the lesson notebook has its own
    /// journaled tombstone path).
    pub fn forget(&mut self, kind: ExplicitKind, key: &[u8], at_ns: u64) -> MemoryResult<bool> {
        self.advance_to(at_ns);
        self.system
            .forget(facade_kind(kind), key, Some(at_ns))
            .map_err(facade)
    }

    /// The keys of a layer's explicit records, at most `limit`.
    pub fn keys(&self, kind: ExplicitKind, limit: usize) -> Vec<Vec<u8>> {
        self.system
            .records(facade_kind(kind), limit)
            .into_iter()
            .map(|record| record.key)
            .collect()
    }

    /// Records one repetition of a **procedural skill**.
    pub fn practice(&mut self, key: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system.practice(key, Some(at_ns)).map_err(facade)?;
        self.remember_volatile_write(LayerWrite::Practice {
            key: key.to_vec(),
            at_ns,
        });
        Ok(())
    }

    /// The current procedural strength of a skill, in `[0, 1)`.
    pub fn procedure_strength(&self, key: &[u8]) -> MemoryResult<Option<f64>> {
        Ok(self
            .system
            .procedure(key)
            .map_err(facade)?
            .map(|report| report.strength))
    }

    /// Exposes a cue for **priming** (latency facilitation).
    pub fn prime(&mut self, key: &[u8], at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system.expose(key, Some(at_ns)).map_err(facade)
    }

    /// Applies one **conditioning** trial (Rescorla–Wagner).
    pub fn condition(&mut self, key: &[u8], lambda: f64, at_ns: u64) -> MemoryResult<()> {
        self.advance_to(at_ns);
        self.system
            .condition(key, lambda, Some(at_ns))
            .map_err(facade)
    }

    /// Consolidates short-term recall into long-term memory.
    pub fn consolidate(&mut self, max_items: usize) -> MemoryResult<usize> {
        self.system.consolidate(max_items).map_err(facade)
    }

    /// Commits every layer that needs an explicit durability boundary.
    pub fn commit(&mut self) -> MemoryResult<()> {
        self.system.commit().map(|_| ()).map_err(facade)
    }

    /// A digest of the layer counts, for `memory_health`.
    pub fn digest(&self) -> LayerDigest {
        let stats = self.system.stats();
        let long_term_records = self
            .system
            .records(FacadeExplicitKind::Episodic, usize::MAX)
            .len()
            + self
                .system
                .records(FacadeExplicitKind::Semantic, usize::MAX)
                .len();
        LayerDigest {
            persistent: self.persistent,
            sensory_traces: stats.sensory.total_retrievable(),
            short_term_chunks: stats.short_term.len,
            working_items: self
                .system
                .working_items(WorkingModality::Phonological)
                .len()
                + self.system.working_items(WorkingModality::Visual).len(),
            long_term_records,
            explicit_stores: stats.long_term.explicit_stores,
            practices: stats.long_term.practices,
            primes: stats.long_term.primes,
            trials: stats.long_term.trials,
        }
    }
}

/// Counts of the four layers, for the health tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerDigest {
    /// Whether the four native files back the layers.
    pub persistent: bool,
    /// Live sensory traces.
    pub sensory_traces: usize,
    /// Short-term chunks.
    pub short_term_chunks: usize,
    /// Working-memory items.
    pub working_items: usize,
    /// Long-term explicit records (episodic + semantic).
    pub long_term_records: usize,
    /// Successful explicit stores, cumulative.
    pub explicit_stores: u64,
    /// Procedural practices, cumulative.
    pub practices: u64,
    /// Priming exposures, cumulative.
    pub primes: u64,
    /// Conditioning trials, cumulative.
    pub trials: u64,
}

fn facade_kind(kind: ExplicitKind) -> FacadeExplicitKind {
    match kind {
        ExplicitKind::Episodic => FacadeExplicitKind::Episodic,
        ExplicitKind::Semantic => FacadeExplicitKind::Semantic,
    }
}

fn facade(error: memory_systems::MemoryError) -> LessonError {
    LessonError::Sensory(format!("layer door: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layer_kind_is_reachable_through_the_door() {
        let mut layers = MemoryLayers::volatile().unwrap();
        assert!(!layers.is_persistent());

        // Sensory.
        let trace = layers.sense(Sense::Iconic, b"glyph", 10).unwrap();
        assert!(trace > 0);
        assert!(layers.trace(Sense::Iconic, 0).is_some());

        // Short-term.
        layers.short_term_push(&[b"ball", b"cup"], 20).unwrap();

        // Working memory.
        let item = layers.working_speak(&[b"ba"], 30).unwrap();
        assert!(item > 0);
        let visual = layers.working_observe(&[b"square"], 30).unwrap();
        assert!(visual > 0);
        let binding = layers.working_bind(Some(item), Some(visual), 30).unwrap();
        assert!(binding > 0);
        layers
            .working_focus(1, WorkingModality::Phonological, 30)
            .unwrap();
        let _ = layers.executive();

        // Long-term semantic and episodic.
        layers.remember_semantic(b"fact:sky", b"blue", 40).unwrap();
        assert_eq!(
            layers
                .recall(ExplicitKind::Semantic, b"fact:sky")
                .unwrap()
                .as_deref(),
            Some(&b"blue"[..])
        );
        layers
            .remember_episodic(b"event:1", b"something", 50)
            .unwrap();
        assert!(
            layers
                .recall(ExplicitKind::Episodic, b"event:1")
                .unwrap()
                .is_some()
        );
        assert!(!layers.keys(ExplicitKind::Semantic, 8).is_empty());

        // Procedural skill.
        for at in 60..63 {
            layers.practice(b"skill:reach", at).unwrap();
        }
        let strength = layers.procedure_strength(b"skill:reach").unwrap().unwrap();
        assert!(strength > 0.0 && strength < 1.0);

        // Priming and conditioning.
        layers.prime(b"cue:red", 70).unwrap();
        layers.condition(b"bell", 1.0, 80).unwrap();

        let digest = layers.digest();
        assert!(digest.long_term_records >= 2);
        assert!(digest.practices >= 3);
        assert!(!digest.persistent);
        layers.commit().unwrap();
    }

    #[test]
    fn a_root_persists_the_four_native_files() {
        let dir = std::env::temp_dir().join(format!("soul-layers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut layers = MemoryLayers::open(&dir).unwrap();
            assert!(layers.is_persistent());
            layers.remember_semantic(b"fact:a", b"1", 5).unwrap();
            layers.commit().unwrap();
        }
        for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
            assert!(dir.join(name).is_file(), "{name} was written");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
