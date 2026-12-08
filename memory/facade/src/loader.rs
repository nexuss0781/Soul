//! Named, multi-instance loading for complete persisted memory systems.
//!
//! One model is a directory containing the four existing native stores:
//! `memory.smem`, `memory.stmem`, `memory.wmem` and `memory.ltm`. This module
//! does not introduce another serialization format; each engine remains the
//! only reader and writer of its own documented format. A [`MemoryLoader`]
//! provides safe model naming, exact-existing opens, independent model
//! directories, and disk-backed forks of a loaded model.
//!
//! A loader owns an exclusive lock on its root directory's hidden
//! `.memory-loader.lock` file for its lifetime. Each loaded model also holds
//! the native per-store locks. Use one loader per root and keep the root under
//! trusted filesystem permissions. Call [`MemoryLoader::unload`] or
//! [`MemoryLoader::commit_all`] when you need an explicit durability boundary;
//! dropping a loader releases locks but intentionally does not hide commit
//! failures behind a fallible `Drop` implementation.

use std::collections::{btree_map::Entry, BTreeMap};
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{MemoryConfig, Persistence, StoreDurability};
use crate::layer::Layer;
use crate::{ClockMode, MemoryError, MemorySystems};

static NEXT_STAGE_ID: AtomicU64 = AtomicU64::new(0);

const MODEL_STORE_NAMES: [&str; 4] = [
    "memory.smem",
    "memory.stmem",
    "memory.wmem",
    "memory.ltm",
];
const WINDOWS_RESERVED_IDS: [&str; 22] = [
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7",
    "com8", "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Opaque, filesystem-safe identifier for one persisted model directory.
///
/// IDs are 1–64 lower-case ASCII characters. The first character must be an
/// ASCII letter or digit; subsequent characters may also contain `-` or `_`.
/// Restricting IDs keeps paths portable across operating systems and prevents
/// traversal, separator and case-folding collisions; reserved Windows device
/// names (for example, `con` and `com1`) are rejected as well.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId(String);

impl ModelId {
    /// Validates and constructs a model identifier.
    pub fn new(value: impl AsRef<str>) -> Result<Self, LoaderError> {
        let value = value.as_ref();
        let bytes = value.as_bytes();
        let valid_first = bytes
            .first()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
        let valid_rest = bytes
            .iter()
            .skip(1)
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_');
        if bytes.is_empty()
            || bytes.len() > 64
            || !valid_first
            || !valid_rest
            || WINDOWS_RESERVED_IDS.contains(&value)
        {
            return Err(LoaderError::InvalidModelId(value.to_owned()));
        }
        Ok(Self(value.to_owned()))
    }

    /// The validated identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ModelId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl FromStr for ModelId {
    type Err = LoaderError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

/// Errors from model discovery, loading, cloning and lifecycle operations.
#[derive(Debug)]
pub enum LoaderError {
    /// The identifier is empty, too long, or contains unsupported characters.
    InvalidModelId(String),
    /// A model with the requested ID already exists on disk or is loaded.
    AlreadyExists(ModelId),
    /// No model directory exists for this ID.
    NotFound(ModelId),
    /// A model directory is missing one or more of its four native store files.
    Incomplete {
        /// Model with an incomplete store set.
        model: ModelId,
        /// Layers whose store files are absent.
        missing: Vec<Layer>,
    },
    /// A directory entry expected to be a directory or regular file is a
    /// symlink or has another unsupported type.
    UnsafePath(PathBuf),
    /// This model is not currently loaded by this loader.
    NotLoaded(ModelId),
    /// Another loader currently owns the model root lock.
    Busy,
    /// One of the underlying native engines rejected its store or operation.
    Memory(MemoryError),
    /// An operating-system error with the operation that failed.
    Io {
        /// Short description of the failed operation.
        operation: &'static str,
        /// Original operating-system error.
        source: io::Error,
    },
}

impl LoaderError {
    /// Stable machine-readable code for the loader error.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidModelId(_) => "loader.invalid_model_id",
            Self::AlreadyExists(_) => "loader.already_exists",
            Self::NotFound(_) => "loader.not_found",
            Self::Incomplete { .. } => "loader.incomplete",
            Self::UnsafePath(_) => "loader.unsafe_path",
            Self::NotLoaded(_) => "loader.not_loaded",
            Self::Busy => "loader.locked",
            Self::Memory(error) => error.code(),
            Self::Io { .. } => "loader.io",
        }
    }

    /// Whether retrying the same operation may succeed without changing its
    /// arguments or the stored model state.
    pub fn retryable(&self) -> bool {
        match self {
            Self::Busy => true,
            Self::Memory(error) => error.retryable(),
            _ => false,
        }
    }
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModelId(id) => write!(f, "invalid model ID {id:?}"),
            Self::AlreadyExists(id) => write!(f, "model {id} already exists"),
            Self::NotFound(id) => write!(f, "model {id} does not exist"),
            Self::Incomplete { model, missing } => {
                write!(f, "model {model} is missing native stores for ")?;
                for (index, layer) in missing.iter().enumerate() {
                    if index != 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(layer.name())?;
                }
                Ok(())
            }
            Self::UnsafePath(path) => {
                write!(f, "unsupported symlink or non-file path: {}", path.display())
            }
            Self::NotLoaded(id) => write!(f, "model {id} is not loaded"),
            Self::Busy => f.write_str("another loader holds the model root lock"),
            Self::Memory(error) => fmt::Display::fmt(error, f),
            Self::Io { operation, source } => write!(f, "{operation}: {source}"),
        }
    }
}

impl std::error::Error for LoaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Memory(error) => Some(error),
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<MemoryError> for LoaderError {
    fn from(error: MemoryError) -> Self {
        Self::Memory(error)
    }
}

/// Manages any number of independently persisted memory systems below one root.
///
/// [`MemoryLoader::load`] only opens complete, existing four-file models and
/// is idempotent for a model already loaded by this loader. [`MemoryLoader::create`]
/// initializes a new model in a private staging directory and publishes the
/// complete directory only after all four stores have been created and synced.
/// [`MemoryLoader::duplicate`] commits the source's cached layers, copies its
/// four stores to a separate directory, validates the staged copies through the
/// native format readers, then publishes the fork. Model IDs are independent;
/// IDs and provenance values inside a fork are preserved, so hosts must
/// namespace identities when merging forks.
#[derive(Debug)]
pub struct MemoryLoader {
    root: PathBuf,
    template: MemoryConfig,
    durability: StoreDurability,
    // Keep loaded models before the root lock so their store locks are released
    // first when the loader itself is dropped.
    loaded: BTreeMap<ModelId, MemorySystems>,
    _root_lock: File,
}

impl MemoryLoader {
    /// Opens or creates a model root with the canonical memory configuration.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, LoaderError> {
        Self::open(root, MemoryConfig::default())
    }

    /// Opens or creates a model root using `config` as each model's template.
    ///
    /// The template's persistence directory is ignored: each model gets its
    /// own child directory. Its [`Persistence::durability`] setting is kept and
    /// applied to every child model. The root's lock is acquired non-blockingly;
    /// a second `MemoryLoader` for the same root receives [`LoaderError::Busy`].
    pub fn open(root: impl AsRef<Path>, config: MemoryConfig) -> Result<Self, LoaderError> {
        let root = root.as_ref();
        create_root_directory(root).map_err(|source| io_error("creating model root", source))?;
        let root = fs::canonicalize(root)
            .map_err(|source| io_error("canonicalizing model root", source))?;
        let root_metadata = fs::symlink_metadata(&root)
            .map_err(|source| io_error("inspecting model root", source))?;
        if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
            return Err(LoaderError::UnsafePath(root));
        }

        if let Some(parent) = root.parent() {
            sync_directory(parent)?;
        }
        let root_lock = lock_root(&root)?;
        sync_directory(&root)?;
        let durability = config.persistence.durability();
        let mut template = config;
        // Prevent accidentally reusing a caller-supplied shared directory if a
        // future method forgets to override persistence for a model.
        template.persistence = Persistence::Volatile;

        Ok(Self {
            root,
            template,
            durability,
            loaded: BTreeMap::new(),
            _root_lock: root_lock,
        })
    }

    /// Canonical filesystem root that contains the model directories.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Enumerates real, validly named model directories without opening stores.
    ///
    /// This is filesystem discovery, not integrity verification. Call
    /// [`MemoryLoader::load`] to validate the four native formats and recover
    /// their committed state.
    pub fn models(&self) -> Result<Vec<ModelId>, LoaderError> {
        let entries = fs::read_dir(&self.root)
            .map_err(|source| io_error("listing model root", source))?;
        let mut models = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|source| io_error("reading model root entry", source))?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Ok(id) = ModelId::new(name) else {
                continue;
            };
            let file_type = entry
                .file_type()
                .map_err(|source| io_error("inspecting model entry", source))?;
            if file_type.is_dir() {
                models.push(id);
            }
        }
        models.sort();
        Ok(models)
    }

    /// Iterates the IDs of currently loaded models in sorted order.
    pub fn loaded_ids(&self) -> impl Iterator<Item = &ModelId> {
        self.loaded.keys()
    }

    /// Whether a validly named model is currently loaded.
    pub fn is_loaded(&self, id: impl AsRef<str>) -> bool {
        ModelId::new(id).is_ok_and(|id| self.loaded.contains_key(&id))
    }

    /// Returns a shared reference to a loaded model, or `None` for an invalid,
    /// unloaded or absent ID.
    pub fn get(&self, id: impl AsRef<str>) -> Option<&MemorySystems> {
        let id = ModelId::new(id).ok()?;
        self.loaded.get(&id)
    }

    /// Returns a mutable reference to a loaded model, or `None` for an invalid,
    /// unloaded or absent ID.
    pub fn get_mut(&mut self, id: impl AsRef<str>) -> Option<&mut MemorySystems> {
        let id = ModelId::new(id).ok()?;
        self.loaded.get_mut(&id)
    }

    /// Creates and loads an empty model under a new ID.
    ///
    /// Construction happens in a unique staging directory inside the root,
    /// then the complete directory is atomically renamed into place. The method
    /// fails rather than overwriting an existing directory or file.
    pub fn create(
        &mut self,
        id: impl AsRef<str>,
        clock: ClockMode,
    ) -> Result<&mut MemorySystems, LoaderError> {
        let id = ModelId::new(id)?;
        self.ensure_target_available(&id)?;

        let stage = self.new_stage()?;
        let config = self.model_config(stage.path());
        let mut system = MemorySystems::open(config, clock.clone())?;
        // Make the freshly initialized .smem and .stmem files durable before
        // publishing the directory. WM and LTM creation sync their own files.
        system.commit()?;
        drop(system);

        stage.publish(&self.model_dir(&id), &id)?;
        self.load(id.as_str(), clock)
    }

    /// Loads an existing model by ID, recovering it through the four native
    /// engine loaders. Missing store files are reported; they are never created.
    /// Calling `load` again for an already-loaded ID returns the same instance.
    pub fn load(
        &mut self,
        id: impl AsRef<str>,
        clock: ClockMode,
    ) -> Result<&mut MemorySystems, LoaderError> {
        let id = ModelId::new(id)?;
        if self.loaded.contains_key(&id) {
            return self
                .loaded
                .get_mut(&id)
                .ok_or_else(|| LoaderError::NotLoaded(id));
        }

        let directory = self.model_dir(&id);
        self.verify_model_directory(&id, &directory)?;
        let config = self.model_config(&directory);
        let system = MemorySystems::open_existing(config, clock)?;
        match self.loaded.entry(id.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(system);
            }
            Entry::Occupied(_) => return Err(LoaderError::AlreadyExists(id)),
        }
        self.loaded
            .get_mut(&id)
            .ok_or_else(|| LoaderError::NotLoaded(id))
    }

    /// Forks an existing model to a new ID and loads the independent copy.
    ///
    /// If the source is not loaded, it is first loaded with `clock`. Before
    /// copying, the source's [`MemorySystems::commit`] flushes sensory writes
    /// and commits the short-term bank. Working and long-term mutations are
    /// already durable when their operations return. Native store locks remain
    /// held while files are streamed into a private staging directory. The copies
    /// are synced, then validated and recovered through the native readers before
    /// one rename publishes the fork. The source remains loaded. If it had to be
    /// loaded first, its documented recovery and clock handshake run before cloning;
    /// the explicit commit may advance store generations without changing logical
    /// contents.
    pub fn duplicate(
        &mut self,
        source_id: impl AsRef<str>,
        target_id: impl AsRef<str>,
        clock: ClockMode,
    ) -> Result<&mut MemorySystems, LoaderError> {
        let source_id = ModelId::new(source_id)?;
        let target_id = ModelId::new(target_id)?;
        if source_id == target_id {
            return Err(LoaderError::AlreadyExists(target_id));
        }
        self.ensure_target_available(&target_id)?;
        if !self.loaded.contains_key(&source_id) {
            self.load(source_id.as_str(), clock.clone())?;
        }

        let source_directory = self.model_dir(&source_id);
        let stage = self.new_stage()?;
        {
            let source = self
                .loaded
                .get_mut(&source_id)
                .ok_or_else(|| LoaderError::NotLoaded(source_id.clone()))?;
            source.commit()?;
            copy_store_files(&source_directory, stage.path())?;
        }
        // Validate and recover the copied files before publication. Drop these
        // staging-path handles before rename (required on Windows), then reopen
        // the published model so each engine records its final path.
        {
            let mut staged =
                MemorySystems::open_existing(self.model_config(stage.path()), clock.clone())?;
            staged.commit()?;
        }
        stage.publish(&self.model_dir(&target_id), &target_id)?;
        self.load(target_id.as_str(), clock)
    }

    /// Commits every loaded model in sorted ID order.
    ///
    /// This operation is fail-fast, not a cross-model transaction: if one
    /// model fails, earlier models may already be committed and later models
    /// have not yet been visited.
    pub fn commit_all(&mut self) -> Result<(), LoaderError> {
        for system in self.loaded.values_mut() {
            system.commit()?;
        }
        Ok(())
    }

    /// Commits and unloads a model, releasing its four native store locks.
    ///
    /// Returns `Ok(false)` if the ID is not loaded. If commit fails, the model
    /// remains loaded so the caller can inspect its health or decide when to
    /// drop and reopen it.
    pub fn unload(&mut self, id: impl AsRef<str>) -> Result<bool, LoaderError> {
        let id = ModelId::new(id)?;
        let Some(system) = self.loaded.get_mut(&id) else {
            return Ok(false);
        };
        system.commit()?;
        Ok(self.loaded.remove(&id).is_some())
    }

    fn model_dir(&self, id: &ModelId) -> PathBuf {
        self.root.join(id.as_str())
    }

    fn model_config(&self, directory: &Path) -> MemoryConfig {
        let mut config = self.template.clone();
        config.persistence = Persistence::Persistent {
            dir: directory.to_path_buf(),
            durability: self.durability,
        };
        config
    }

    fn ensure_target_available(&self, id: &ModelId) -> Result<(), LoaderError> {
        if self.loaded.contains_key(id) || path_exists(&self.model_dir(id))? {
            return Err(LoaderError::AlreadyExists(id.clone()));
        }
        Ok(())
    }

    fn verify_model_directory(&self, id: &ModelId, directory: &Path) -> Result<(), LoaderError> {
        let metadata = match fs::symlink_metadata(directory) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(LoaderError::NotFound(id.clone()));
            }
            Err(source) => return Err(io_error("inspecting model directory", source)),
        };
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(LoaderError::UnsafePath(directory.to_path_buf()));
        }

        let mut missing = Vec::new();
        for (layer, name) in Layer::ALL.into_iter().zip(MODEL_STORE_NAMES) {
            let path = directory.join(name);
            match fs::symlink_metadata(&path) {
                Ok(metadata)
                    if !metadata.file_type().is_symlink() && metadata.is_file() =>
                {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        if metadata.nlink() != 1 {
                            return Err(LoaderError::UnsafePath(path));
                        }
                    }
                }
                Ok(_) => return Err(LoaderError::UnsafePath(path)),
                Err(error) if error.kind() == io::ErrorKind::NotFound => missing.push(layer),
                Err(source) => return Err(io_error("inspecting native store", source)),
            }
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(LoaderError::Incomplete { model: id.clone(), missing })
        }
    }

    fn new_stage(&self) -> Result<StagingDirectory, LoaderError> {
        for _ in 0..128 {
            let sequence = NEXT_STAGE_ID.fetch_add(1, Ordering::Relaxed);
            let name = format!(".memory-loader-stage-{}-{sequence}", std::process::id());
            let path = self.root.join(name);
            match create_private_directory(&path) {
                Ok(()) => return Ok(StagingDirectory { path, published: false }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => return Err(io_error("creating staging directory", source)),
            }
        }
        Err(io_error(
            "creating unique staging directory",
            io::Error::new(io::ErrorKind::AlreadyExists, "staging-name space exhausted"),
        ))
    }
}

fn create_root_directory(root: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(root)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(root)
    }
}

fn create_private_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
    }
}

fn lock_root(root: &Path) -> Result<File, LoaderError> {
    let path = root.join(".memory-loader.lock");
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(LoaderError::UnsafePath(path));
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(source) => return Err(io_error("inspecting model root lock", source)),
    }

    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(&path)
        .map_err(|source| io_error("opening model root lock", source))?;
    if !file
        .metadata()
        .map_err(|source| io_error("inspecting model root lock", source))?
        .is_file()
    {
        return Err(LoaderError::UnsafePath(path));
    }
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => Err(LoaderError::Busy),
        Err(TryLockError::Error(source)) => Err(io_error("locking model root", source)),
    }
}

fn path_exists(path: &Path) -> Result<bool, LoaderError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(io_error("checking model path", source)),
    }
}

fn copy_store_files(source: &Path, destination: &Path) -> Result<(), LoaderError> {
    for name in MODEL_STORE_NAMES {
        let source_path = source.join(name);
        let destination_path = destination.join(name);
        let source_metadata = fs::symlink_metadata(&source_path)
            .map_err(|source| io_error("inspecting source store for duplication", source))?;
        if source_metadata.file_type().is_symlink() || !source_metadata.is_file() {
            return Err(LoaderError::UnsafePath(source_path));
        }

        let mut input = OpenOptions::new()
            .read(true)
            .open(&source_path)
            .map_err(|source| io_error("opening source store for duplication", source))?;
        let mut output_options = OpenOptions::new();
        output_options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            output_options.mode(0o600);
        }
        let mut output = output_options
            .open(&destination_path)
            .map_err(|source| io_error("creating duplicated store", source))?;
        io::copy(&mut input, &mut output)
            .map_err(|source| io_error("copying native store", source))?;
        output
            .flush()
            .map_err(|source| io_error("flushing duplicated store", source))?;
        output
            .sync_all()
            .map_err(|source| io_error("syncing duplicated store", source))?;
    }
    sync_directory(destination)?;
    Ok(())
}

fn sync_directory(directory: &Path) -> Result<(), LoaderError> {
    #[cfg(unix)]
    {
        File::open(directory)
            .and_then(|file| file.sync_all())
            .map_err(|source| io_error("syncing model directory", source))?;
    }
    #[cfg(not(unix))]
    let _ = directory;
    Ok(())
}

fn io_error(operation: &'static str, source: io::Error) -> LoaderError {
    LoaderError::Io { operation, source }
}

struct StagingDirectory {
    path: PathBuf,
    published: bool,
}

impl StagingDirectory {
    fn path(&self) -> &Path {
        &self.path
    }

    fn publish(mut self, destination: &Path, id: &ModelId) -> Result<(), LoaderError> {
        if path_exists(destination)? {
            return Err(LoaderError::AlreadyExists(id.clone()));
        }
        fs::rename(&self.path, destination)
            .map_err(|source| io_error("publishing model directory", source))?;
        self.published = true;
        if let Some(parent) = destination.parent() {
            sync_directory(parent)?;
        }
        Ok(())
    }
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ModelId;

    #[test]
    fn model_ids_are_portable_and_confined_to_one_path_component() {
        for valid in ["agent-1", "memory_copy", "0", "alpha9"] {
            assert_eq!(ModelId::new(valid).expect("valid ID").as_str(), valid);
        }
        for invalid in [
            "",
            ".",
            "..",
            "UPPER",
            "../escape",
            "a/b",
            "a.b",
            "a ",
            "-bad",
            "con",
            "com1",
        ] {
            assert!(ModelId::new(invalid).is_err(), "accepted invalid model ID {invalid:?}");
        }
        assert!(ModelId::new("a".repeat(65)).is_err());
    }
}
