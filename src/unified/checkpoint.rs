//! `SoulCheckpoint` v2 — whole-mind pause/resume (design §6, D4).
//!
//! Resume = `AIWM` (factors) + `ALPH1` (evidence) + `EMST` v2 (emotion loop *and*
//! its config/params/`eta`) + `ESNP` (episode snapshot) + the manifest (clock,
//! `step_ns`, `epoch`, `next_trial`, store stats) + optional `LTR1`/`SYM1`.
//!
//! The normative restore order (§6.3) is:
//!
//! ```text
//! parse AIWM → parse ALPH1 → parse EMST v2 → parse ESNP → open memory
//!   → cross-validate (eta equality, belief dimension vs n_states, config equality)
//!   → construct the agent → install evidence → restore the snapshot lazily at the
//!   first step (engines are per-run, §1 R1/R2)
//! ```
//!
//! Every artifact is loaded and **validated before** the agent is constructed;
//! any failure aborts the open naming that store. Nothing is fabricated on the v2
//! path — a legacy v1 checkpoint (no snapshot store) opens with `exact = false`
//! and says so.

use std::path::{Path, PathBuf};

use active_inference::model::SparseGenerativeModel;

use crate::memory::{
    Actor, EmotionSnapshot, EpisodeSnapshot, Journal, JournalEntry, LearningEvidence, MemoryError,
    MemoryOpenOptions, MemoryResult, OpMarkerKind, decode_evidence, encode_evidence, read_evidence,
    write_evidence,
};
use crate::{MODEL_EMOTION_FILE, MODEL_EVIDENCE_FILE, MODEL_FACTORS_FILE};

use super::error::{AgentError, AgentResult};

/// Episode-snapshot file name (`ESNP`).
pub const MODEL_SNAPSHOT_FILE: &str = "soul-model.snapshot";
/// Symbol-store file name (`SYM1`) inside the memory directory.
pub const MODEL_SYMBOLS_FILE: &str = "symbols.sym";
/// Whole-checkpoint commit marker. A missing marker is a legacy/non-exact restore.
pub const CHECKPOINT_MANIFEST_FILE: &str = "UNIFIED-CHECKPOINT.v1";

/// What a resume loaded, and how exact it is (design §6.1/§6.2).
#[derive(Clone, Debug, PartialEq)]
pub struct OpenReport {
    /// Whether every field came from the stores (`false` for a legacy v1
    /// checkpoint, whose episode snapshot was absent).
    pub exact: bool,
    /// Whether the emotion store was v1 (config/params defaulted, `exact=false`).
    pub legacy_emotion: bool,
    /// Whether the symbol store was present.
    pub symbols_loaded: bool,
    /// Whether a config-equality override was granted (§2).
    pub config_override: bool,
    /// Whether this session merely opened the stores (no checkpoint applied).
    pub session_only: bool,
    /// γ̂ clamp-saturation events observed while opening (§7 halts on a burst).
    pub clamp_events: u64,
    /// The epoch of the memory this agent opened.
    pub epoch: u64,
    /// The next trial number the resumed session will use.
    pub next_trial: u64,
    /// Human-readable notes, one per deviation from a whole-mind resume.
    pub notes: Vec<String>,
}

impl Default for OpenReport {
    fn default() -> Self {
        Self {
            exact: true,
            legacy_emotion: false,
            symbols_loaded: false,
            config_override: false,
            session_only: false,
            clamp_events: 0,
            epoch: 0,
            next_trial: 0,
            notes: Vec::new(),
        }
    }
}

impl OpenReport {
    /// A report for a fresh session: nothing was loaded, and it says so.
    pub fn fresh(epoch: u64) -> Self {
        Self {
            exact: false,
            session_only: true,
            epoch,
            notes: vec![
                "fresh session: model starts from its prior, no checkpoint applied".to_owned(),
            ],
            ..Self::default()
        }
    }
}

/// The in-memory checkpoint: everything needed to reconstruct the agent.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedCheckpoint {
    /// `AIWM` v1 factor bytes.
    pub factors: Vec<u8>,
    /// `ALPH1` evidence bytes, when training-resumable evidence exists.
    pub evidence: Option<Vec<u8>>,
    /// `EMST` v2 emotion state, when an affect loop has run.
    pub emotion: Option<EmotionSnapshot>,
    /// `ESNP` v1 episode snapshot, when a step has been taken.
    pub snapshot: Option<EpisodeSnapshot>,
    /// Checkpoint root used to validate the whole-directory manifest for exactness.
    pub memory_dir: Option<PathBuf>,
    /// The canonical config digest this checkpoint was taken under (§2).
    pub config_digest: u64,
    /// The canonical config text, so a mismatch can name what changed.
    pub config: String,
}

#[allow(clippy::derivable_impls)]
impl Default for UnifiedCheckpoint {
    fn default() -> Self {
        Self {
            factors: Vec::new(),
            evidence: None,
            emotion: None,
            snapshot: None,
            memory_dir: None,
            config_digest: 0,
            config: String::new(),
        }
    }
}

impl UnifiedCheckpoint {
    /// Builds a checkpoint from live agent pieces.
    pub fn capture(
        factors: Vec<u8>,
        evidence: Option<&LearningEvidence>,
        emotion: Option<EmotionSnapshot>,
        snapshot: Option<EpisodeSnapshot>,
        memory_dir: Option<PathBuf>,
        config: &super::config::UnifiedConfig,
    ) -> AgentResult<Self> {
        Ok(Self {
            factors,
            evidence: evidence
                .map(encode_evidence)
                .transpose()
                .map_err(AgentError::from)?,
            emotion,
            snapshot,
            memory_dir,
            config_digest: config.digest(),
            config: config.canonical(),
        })
    }

    /// Whether this checkpoint has a whole-mind payload and a valid committed
    /// directory manifest. In-memory capture alone is never exact.
    pub fn is_exact(&self) -> bool {
        self.snapshot.is_some()
            && self.emotion.is_some_and(|emotion| emotion.exact)
            && self
                .memory_dir
                .as_deref()
                .is_some_and(|directory| validate_checkpoint_manifest(directory).unwrap_or(false))
    }

    /// Writes every artifact under `directory` (§6.1 composition).
    ///
    /// Files: `soul-model.aiwm`, `soul-model.alpha` (when evidence exists),
    /// `soul-model.emotion` (when the loop ran), `soul-model.snapshot` (when a
    /// step was taken), and `soul-model.config` (the canonical config + digest,
    /// which is what makes the §2 equality rule checkable).
    pub fn write(
        &self,
        directory: &Path,
        memory: Option<&mut crate::memory::LessonMemory>,
    ) -> AgentResult<()> {
        std::fs::create_dir_all(directory)?;
        crate::memory::write_atomic(&directory.join(MODEL_FACTORS_FILE), &self.factors)?;
        if let Some(evidence) = &self.evidence {
            // Re-encoding the decoded evidence is a no-op on the v2 path; it is
            // written only after the bytes decode, so a truncated in-memory blob
            // can never become a file that fails at resume time.
            let decoded = decode_evidence(evidence)?;
            write_evidence(&directory.join(MODEL_EVIDENCE_FILE), &decoded)?;
        } else {
            remove_if_present(&directory.join(MODEL_EVIDENCE_FILE))?;
        }
        if let Some(emotion) = &self.emotion {
            emotion.write(&directory.join(MODEL_EMOTION_FILE))?;
        } else {
            remove_if_present(&directory.join(MODEL_EMOTION_FILE))?;
        }
        if let Some(snapshot) = &self.snapshot {
            snapshot.write(&directory.join(MODEL_SNAPSHOT_FILE))?;
        } else {
            remove_if_present(&directory.join(MODEL_SNAPSHOT_FILE))?;
        }
        // The config artifact is the §2 contract made checkable.
        crate::memory::write_atomic(
            &directory.join(CONFIG_FILE),
            format!(
                "soul-unified-config-v1;digest={:016x};{}\n",
                self.config_digest, self.config
            )
            .as_bytes(),
        )?;
        if let Some(memory) = memory
            && memory.is_persistent()
        {
            let at_ns = memory.now_ns();
            memory.journal_mut().append(JournalEntry::OpMarker {
                kind: OpMarkerKind::Checkpoint,
                actor: Actor::Metacognition,
                at_ns,
                caused_by: None,
                summary: format!("checkpoint digest {:016x}", self.config_digest),
            })?;
            memory.commit()?;
        }
        Ok(())
    }

    /// Reads every artifact from `directory`, validating each **before** anything
    /// is constructed (§6.3), and naming the failing store on error.
    pub fn read(directory: &Path) -> AgentResult<Self> {
        // 1. AIWM
        let factors = std::fs::read(directory.join(MODEL_FACTORS_FILE))
            .map_err(|error| store_error(MODEL_FACTORS_FILE, error))?;
        // A factor blob that fails to decode is a **corrupt artifact**, not a
        // config disagreement: it names the store and halts (§6.3).
        SparseGenerativeModel::from_bytes(&factors).map_err(|error| {
            store_memory_error(
                MODEL_FACTORS_FILE,
                MemoryError::corrupt("factors", error.to_string()),
            )
        })?;
        // 2. ALPH1 (optional)
        let evidence_bytes = match read_evidence(&directory.join(MODEL_EVIDENCE_FILE)) {
            Ok(Some(evidence)) => Some(encode_evidence(&evidence)?),
            Ok(None) => None,
            Err(error) => return Err(store_memory_error(MODEL_EVIDENCE_FILE, error)),
        };
        // 3. EMST v2 (optional; v1 opens with exact=false)
        let emotion = match EmotionSnapshot::read(&directory.join(MODEL_EMOTION_FILE)) {
            Ok(Some(snapshot)) => Some(snapshot),
            Ok(None) => None,
            Err(error) => return Err(store_memory_error(MODEL_EMOTION_FILE, error)),
        };
        // 4. ESNP (optional)
        let snapshot = match EpisodeSnapshot::read(&directory.join(MODEL_SNAPSHOT_FILE)) {
            Ok(snapshot) => snapshot,
            Err(error) => return Err(store_memory_error(MODEL_SNAPSHOT_FILE, error)),
        };
        // 5. config artifact (optional for legacy checkpoints)
        let (config_digest, config) = match std::fs::read_to_string(directory.join(CONFIG_FILE)) {
            Ok(text) => {
                parse_config_artifact(&text).ok_or_else(|| AgentError::RestoreMismatch {
                    detail: format!("{CONFIG_FILE}: malformed"),
                })?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (0, String::new()),
            Err(error) => return Err(store_error(CONFIG_FILE, error)),
        };
        Ok(Self {
            factors,
            evidence: evidence_bytes,
            emotion,
            snapshot,
            memory_dir: Some(directory.to_path_buf()),
            config_digest,
            config,
        })
    }

    /// Re-reads the memory stores from `directory`, verifying nothing has been
    /// substituted (§6.3 step 5).
    pub fn open_memory(
        directory: &Path,
        options: MemoryOpenOptions,
    ) -> AgentResult<crate::memory::LessonMemory> {
        let memory = crate::memory::LessonMemory::open_persistent_with(directory, options)
            .map_err(|error| {
                AgentError::Halted(Box::new(super::metacognition::HaltReason::Corruption {
                    store: "memory".to_owned(),
                    detail: error.to_string(),
                }))
            })?;
        Ok(memory)
    }
}

/// The config artifact name.
pub const CONFIG_FILE: &str = "soul-model.config";

fn parse_config_artifact(text: &str) -> Option<(u64, String)> {
    let body = text.trim_end();
    let body = body.strip_prefix("soul-unified-config-v1;digest=")?;
    let (digest, rest) = body.split_once(';')?;
    let digest = u64::from_str_radix(digest, 16).ok()?;
    Some((digest, rest.to_owned()))
}

fn store_error(store: &str, error: std::io::Error) -> AgentError {
    AgentError::Halted(Box::new(super::metacognition::HaltReason::Corruption {
        store: store.to_owned(),
        detail: error.to_string(),
    }))
}

fn store_memory_error(store: &str, error: MemoryError) -> AgentError {
    AgentError::Halted(Box::new(super::metacognition::HaltReason::Corruption {
        store: store.to_owned(),
        detail: error.to_string(),
    }))
}

/// A journal handle for the caller that wants to inspect the audit after a
/// resume (used by `UnifiedAgent::journal`).
pub fn read_journal(memory_dir: &Path) -> MemoryResult<Journal> {
    Journal::open(
        &memory_dir
            .join(crate::memory::MEMORY_DIR)
            .join(crate::memory::JOURNAL_FILE),
    )
}

fn remove_if_present(path: &Path) -> AgentResult<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Write the versioned commit marker after every checkpoint artifact has been
/// exported. A missing or interrupted marker never qualifies as an exact resume.
pub fn write_checkpoint_manifest(directory: &Path) -> AgentResult<()> {
    let manifest = directory.join(CHECKPOINT_MANIFEST_FILE);
    let mut entries = Vec::new();
    collect_manifest_entries(directory, directory, &mut entries)?;
    entries.sort();
    let mut body = String::from("soul-unified-checkpoint-v1\n");
    for entry in entries {
        body.push_str(&entry);
        body.push('\n');
    }
    crate::memory::write_atomic(&manifest, body.as_bytes())?;
    Ok(())
}

/// Validate a checkpoint commit marker. `Ok(false)` means a legacy checkpoint
/// without whole-directory integrity metadata; it may open, but is not exact.
pub fn validate_checkpoint_manifest(directory: &Path) -> AgentResult<bool> {
    let manifest = directory.join(CHECKPOINT_MANIFEST_FILE);
    if !manifest.exists() {
        return Ok(false);
    }
    let recorded = std::fs::read_to_string(&manifest)
        .map_err(|error| store_error(CHECKPOINT_MANIFEST_FILE, error))?;
    let mut entries = Vec::new();
    collect_manifest_entries(directory, directory, &mut entries)?;
    entries.sort();
    let mut expected = String::from("soul-unified-checkpoint-v1\n");
    for entry in entries {
        expected.push_str(&entry);
        expected.push('\n');
    }
    if recorded != expected {
        return Err(AgentError::RestoreMismatch {
            detail: "whole-checkpoint manifest mismatch: artifact set, size, or checksum changed"
                .to_owned(),
        });
    }
    Ok(true)
}

fn collect_manifest_entries(
    root: &Path,
    current: &Path,
    entries: &mut Vec<String>,
) -> AgentResult<()> {
    for entry in std::fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            return Err(AgentError::RestoreMismatch {
                detail: format!("checkpoint contains a symlink: {}", path.display()),
            });
        }
        if kind.is_dir() {
            collect_manifest_entries(root, &path, entries)?;
            continue;
        }
        if !kind.is_file()
            || path
                .file_name()
                .is_some_and(|name| name == CHECKPOINT_MANIFEST_FILE)
        {
            continue;
        }
        let relative = path
            .strip_prefix(root)
            .map_err(|error| AgentError::RestoreMismatch {
                detail: error.to_string(),
            })?
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(&path)?;
        entries.push(format!(
            "{:016x} {} {}",
            crate::memory::fnv1a64(&bytes),
            bytes.len(),
            relative
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Actor as ActorAlias;
    use crate::unified::config::UnifiedConfig;
    use active_inference::SparseVec;
    use active_inference::continuous::EngineState;
    use active_inference::emotion_coupling::{CouplingConfig, default_affective_params};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "soul-unified-ckpt-{}-{}-{}",
            name,
            std::process::id(),
            crate::memory::fnv1a64(name.as_bytes()) % 100_000
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn model_bytes() -> Vec<u8> {
        active_inference::model::passive_text_model(6, 0.1)
            .unwrap()
            .to_bytes()
    }

    fn emotion(eta: f64) -> EmotionSnapshot {
        EmotionSnapshot::with_config(
            EngineState {
                t: 2.0,
                u: [0.1, 0.0],
                m: [0.2, -0.1],
                p: [[0.3, 0.0], [0.0, 0.4]],
                log_likelihood: -0.5,
            },
            1.2,
            0.8,
            eta,
            CouplingConfig::default(),
            default_affective_params(),
        )
    }

    fn snapshot(eta: f64) -> EpisodeSnapshot {
        EpisodeSnapshot {
            belief: SparseVec::from_pairs(6, [(1, 0.5), (4, 0.5)]).unwrap(),
            prev_action: Some(0),
            log_evidence: -1.25,
            steps: 3,
            engine_rng: 7,
            env_rng: 8,
            eta,
        }
    }

    #[test]
    fn whole_checkpoint_manifest_detects_changed_or_missing_artifacts() {
        let dir = scratch("manifest");
        std::fs::write(dir.join("one.bin"), b"one").unwrap();
        std::fs::create_dir_all(dir.join("layers")).unwrap();
        std::fs::write(dir.join("layers/two.bin"), b"two").unwrap();
        assert!(!validate_checkpoint_manifest(&dir).unwrap());
        write_checkpoint_manifest(&dir).unwrap();
        assert!(validate_checkpoint_manifest(&dir).unwrap());
        std::fs::write(dir.join("layers/two.bin"), b"changed").unwrap();
        assert!(validate_checkpoint_manifest(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_whole_mind_checkpoint_writes_and_reads_every_artifact() {
        let dir = scratch("roundtrip");
        let config = UnifiedConfig::default();
        let checkpoint = UnifiedCheckpoint::capture(
            model_bytes(),
            None,
            Some(emotion(0.5)),
            Some(snapshot(0.5)),
            Some(dir.clone()),
            &config,
        )
        .unwrap();
        assert!(
            !checkpoint.is_exact(),
            "an in-memory capture is not committed"
        );
        checkpoint.write(&dir, None).unwrap();
        write_checkpoint_manifest(&dir).unwrap();
        assert!(checkpoint.is_exact());
        for name in [
            MODEL_FACTORS_FILE,
            MODEL_EMOTION_FILE,
            MODEL_SNAPSHOT_FILE,
            CONFIG_FILE,
        ] {
            assert!(dir.join(name).is_file(), "{name} was written");
        }
        let read = UnifiedCheckpoint::read(&dir).unwrap();
        assert_eq!(read.factors, checkpoint.factors);
        assert_eq!(read.emotion, checkpoint.emotion);
        assert_eq!(read.snapshot, checkpoint.snapshot);
        assert_eq!(read.config_digest, config.digest());
        assert_eq!(read.config, config.canonical());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_corrupt_artifact_aborts_the_read_naming_that_store() {
        let dir = scratch("corrupt");
        let config = UnifiedConfig::default();
        let checkpoint = UnifiedCheckpoint::capture(
            model_bytes(),
            None,
            Some(emotion(0.5)),
            Some(snapshot(0.5)),
            Some(dir.clone()),
            &config,
        )
        .unwrap();
        checkpoint.write(&dir, None).unwrap();

        for (name, label) in [
            (MODEL_FACTORS_FILE, crate::MODEL_FACTORS_FILE),
            (MODEL_EMOTION_FILE, crate::MODEL_EMOTION_FILE),
            (MODEL_SNAPSHOT_FILE, MODEL_SNAPSHOT_FILE),
        ] {
            let path = dir.join(name);
            let mut bytes = std::fs::read(&path).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 0xff;
            std::fs::write(&path, &bytes).unwrap();
            let error = UnifiedCheckpoint::read(&dir).unwrap_err();
            assert_eq!(error.code(), "agent.halt.corruption");
            assert!(
                error.to_string().contains(label),
                "{name} failure must name the store: {error}"
            );
            // Restore the good copy for the next iteration.
            checkpoint.write(&dir, None).unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_legacy_checkpoint_without_a_snapshot_is_not_exact() {
        let dir = scratch("legacy");
        let config = UnifiedConfig::default();
        let checkpoint =
            UnifiedCheckpoint::capture(model_bytes(), None, None, None, Some(dir.clone()), &config)
                .unwrap();
        assert!(!checkpoint.is_exact());
        checkpoint.write(&dir, None).unwrap();
        let read = UnifiedCheckpoint::read(&dir).unwrap();
        assert!(read.snapshot.is_none());
        assert!(read.emotion.is_none());
        assert!(!read.is_exact());
        // The config artifact still records what the checkpoint was taken under.
        assert_eq!(read.config_digest, config.digest());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_v1_emotion_file_opens_but_the_checkpoint_is_not_exact() {
        let dir = scratch("legacy-emotion");
        let config = UnifiedConfig::default();
        let checkpoint = UnifiedCheckpoint::capture(
            model_bytes(),
            None,
            Some(emotion(0.5)),
            Some(snapshot(0.5)),
            Some(dir.clone()),
            &config,
        )
        .unwrap();
        checkpoint.write(&dir, None).unwrap();
        // Replace EMST v2 with a v1 image carrying the same loop state.
        let snapshot = emotion(0.5);
        let v2 = snapshot.encode().unwrap();
        let mut v1 = Vec::new();
        v1.extend_from_slice(&crate::memory::EMOTION_MAGIC);
        v1.extend_from_slice(&crate::memory::EMOTION_VERSION_V1.to_be_bytes());
        v1.extend_from_slice(&0u16.to_be_bytes());
        v1.extend_from_slice(&0u64.to_be_bytes());
        v1.extend_from_slice(
            &v2[crate::memory::EMOTION_HEADER_LEN
                ..crate::memory::EMOTION_HEADER_LEN + crate::memory::EMOTION_PAYLOAD_LEN_V1],
        );
        let checksum = crate::memory::fnv1a64(&v1[crate::memory::EMOTION_HEADER_LEN..]);
        v1[8..16].copy_from_slice(&checksum.to_be_bytes());
        std::fs::write(dir.join(MODEL_EMOTION_FILE), &v1).unwrap();
        let read = UnifiedCheckpoint::read(&dir).unwrap();
        assert!(!read.emotion.unwrap().exact);
        assert!(!read.is_exact());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_journal_records_a_checkpoint_marker() {
        let dir = scratch("marker");
        let config = UnifiedConfig::default();
        let checkpoint =
            UnifiedCheckpoint::capture(model_bytes(), None, None, None, Some(dir.clone()), &config)
                .unwrap();
        let mut memory = crate::memory::LessonMemory::open_persistent(&dir).unwrap();
        checkpoint.write(&dir, Some(&mut memory)).unwrap();
        let journal = read_journal(&dir).unwrap();
        assert!(journal.markers().any(|marker| matches!(
            marker,
            JournalEntry::OpMarker {
                kind: OpMarkerKind::Checkpoint,
                actor: ActorAlias::Metacognition,
                ..
            }
        )));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
