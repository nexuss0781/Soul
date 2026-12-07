use memory_systems::{ClockMode, LoaderError, MemoryConfig, MemoryLoader, Sense, Stimulus};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "memory-loader-test-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temporary directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn assert_complete_store_set(directory: &Path) {
    for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
        assert!(directory.join(name).is_file(), "missing {}", directory.join(name).display());
    }
}

#[test]
fn create_duplicate_load_and_unload_cover_all_native_formats_end_to_end() {
    let root = TempDir::new();
    let mut loader = MemoryLoader::open(root.path(), MemoryConfig::default()).expect("loader");

    {
        let source = loader
            .create("baseline", ClockMode::manual_at(1_000))
            .expect("create baseline");
        source
            .sense(&Stimulus::new(Sense::Echoic, b"audio-frame", 7))
            .expect("sensory write");
        source.enqueue(&[b"short-term chunk"], 7).expect("short-term write");
        source.speak(&[b"working", b"payload"], 400_000_000, 7).expect("working write");
        source
            .remember_semantic(b"agent/name", b"atlas", None)
            .expect("long-term write");
        source.commit().expect("commit all cached layers");
    }
    assert!(loader.unload("baseline").expect("commit and unload baseline"));

    {
        let fork = loader
            .duplicate("baseline", "experiment-1", ClockMode::manual_at(1_001))
            .expect("duplicate baseline");
        assert_eq!(fork.retrievable(Sense::Echoic).len(), 1);
        assert_eq!(fork.short_term_chunks().expect("short-term read").len(), 1);
        assert_eq!(fork.working_items(memory_systems::WorkingModality::Phonological).len(), 1);
        assert_eq!(
            fork.recall_episodic_or_semantic(b"agent/name")
                .expect("long-term read")
                .expect("copied semantic record")
                .value,
            b"atlas"
        );
        fork.remember_semantic(b"fork/only", b"independent", None)
            .expect("mutate fork independently");
    }

    assert_complete_store_set(&root.path().join("baseline"));
    assert_complete_store_set(&root.path().join("experiment-1"));
    assert_eq!(loader.models().expect("discover models").len(), 2);
    assert_eq!(loader.loaded_ids().count(), 2);
    assert!(loader.unload("baseline").expect("unload baseline"));
    assert!(loader.unload("experiment-1").expect("unload fork"));
    assert!(!loader.unload("experiment-1").expect("already unloaded"));
    drop(loader);

    // A new loader uses the actual .smem/.stmem/.wmem/.ltm readers and recovers
    // both independent branches after every handle from the first load is gone.
    let mut reopened = MemoryLoader::new(root.path()).expect("reopen loader");
    {
        let baseline = reopened
            .load("baseline", ClockMode::manual_at(1_002))
            .expect("load baseline");
        assert_eq!(baseline.retrievable(Sense::Echoic).len(), 1);
        assert_eq!(baseline.short_term_chunks().expect("short-term read").len(), 1);
        assert_eq!(baseline.working_items(memory_systems::WorkingModality::Phonological).len(), 1);
        assert!(baseline
            .recall_episodic_or_semantic(b"fork/only")
            .expect("baseline fork-only read")
            .is_none());
    }
    {
        let fork = reopened
            .load("experiment-1", ClockMode::manual_at(1_002))
            .expect("load fork");
        assert_eq!(fork.retrievable(Sense::Echoic).len(), 1);
        assert_eq!(fork.short_term_chunks().expect("short-term read").len(), 1);
        assert_eq!(fork.working_items(memory_systems::WorkingModality::Phonological).len(), 1);
        assert_eq!(
            fork.recall_episodic_or_semantic(b"fork/only")
                .expect("fork-only read")
                .expect("fork mutation persisted")
                .value,
            b"independent"
        );
    }
}

#[test]
fn loading_is_idempotent_and_does_not_create_missing_stores() {
    let root = TempDir::new();
    let mut loader = MemoryLoader::new(root.path()).expect("loader");
    loader
        .create("complete", ClockMode::manual_at(1))
        .expect("create model");
    assert!(loader
        .load("complete", ClockMode::manual_at(99))
        .is_ok(), "loading an already loaded ID returns the same resident model");
    assert!(loader.unload("complete").expect("unload"));
    drop(loader);

    std::fs::remove_file(root.path().join("complete/memory.wmem")).expect("remove working store");
    let mut loader = MemoryLoader::new(root.path()).expect("reopen loader");
    let error = loader
        .load("complete", ClockMode::manual_at(2))
        .expect_err("an incomplete model must not be silently recreated");
    assert!(matches!(error, LoaderError::Incomplete { .. }));
    assert!(!root.path().join("complete/memory.wmem").exists());
}

#[test]
fn model_ids_are_confined_and_the_root_is_exclusively_owned() {
    let root = TempDir::new();
    let first = MemoryLoader::new(root.path()).expect("first loader");
    let error = MemoryLoader::new(root.path()).expect_err("root lock prevents competing managers");
    assert!(matches!(error, LoaderError::Busy));
    assert!(error.retryable());

    let mut first = first;
    assert!(matches!(
        first.create("../escape", ClockMode::manual_at(1)),
        Err(LoaderError::InvalidModelId(_))
    ));
    assert!(!root.path().join("escape").exists());
}

#[test]
fn create_refuses_to_replace_existing_model_directories() {
    let root = TempDir::new();
    let mut loader = MemoryLoader::new(root.path()).expect("loader");
    loader.create("one", ClockMode::manual_at(1)).expect("create");
    let error = loader
        .create("one", ClockMode::manual_at(2))
        .expect_err("never overwrite existing model");
    assert!(matches!(error, LoaderError::AlreadyExists(_)));
    assert_eq!(loader.models().expect("models").len(), 1);
}
