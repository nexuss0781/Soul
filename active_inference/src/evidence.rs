//! Plain-data snapshots of the Dirichlet learning state (`ALPH1` payload).
//!
//! `AIWM` v1 serializes the five generative factors `A, B, C, D, E` only. The C7
//! [`Learner`](crate::learn::Learner)'s Dirichlet concentrations are *not* part
//! of that checkpoint, so reloading a model and constructing a fresh learner
//! rebuilds flat priors: probabilities survive, **evidence mass does not**.
//!
//! [`LearningEvidence`] is the missing half of a training checkpoint. It is a
//! dependency-free value type (only `usize`/`f64`/`Vec`), produced by
//! [`Learner::export_evidence`](crate::learn::Learner::export_evidence) and
//! consumed by [`Learner::restore_evidence`](crate::learn::Learner::restore_evidence).
//! A host serializes it next to the factor checkpoint in whatever container it
//! owns; the lesson host in this repository uses `ALPH1`.

/// How the Dirichlet priors were built (a serializable mirror of
/// [`PriorSpec`](crate::learn::PriorSpec)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriorKind {
    /// Flat symmetric prior with concentration `alpha0`.
    Flat {
        /// Concentration per support entry.
        alpha0: f64,
    },
    /// Prior centred on the shipped factors with pseudo-count scale.
    Centered {
        /// Total pseudo-count mass multiplier.
        scale: f64,
    },
}

/// When accumulated concentrations are written back into the model (a
/// serializable mirror of [`CommitMode`](crate::learn::CommitMode)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceCommit {
    /// Every update refreshes the model rows immediately.
    Immediate,
    /// Counts accumulate; an explicit flush writes the model.
    Deferred,
}

/// One sparse concentration matrix on the model's bounded-degree support.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceMatrix {
    /// Number of source rows.
    pub n_sources: usize,
    /// Number of target categories.
    pub n_targets: usize,
    /// Maximum row degree.
    pub max_degree: usize,
    /// One row per source: `(target, concentration)` sorted by target.
    pub rows: Vec<Vec<(usize, f64)>>,
}

impl EvidenceMatrix {
    /// Total concentration mass of the matrix.
    pub fn mass(&self) -> f64 {
        self.rows
            .iter()
            .flat_map(|row| row.iter())
            .map(|(_, alpha)| alpha)
            .sum()
    }

    /// Sparse entries (`nonzero` cells) actually stored.
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }
}

/// The complete learning state that must survive a checkpoint for training to
/// continue rather than restart.
#[derive(Clone, Debug, PartialEq)]
pub struct LearningEvidence {
    /// Soft-count learning rate `eta`.
    pub learning_rate: f64,
    /// The prior the counts were built on.
    pub prior: PriorKind,
    /// Model write-back policy.
    pub commit: EvidenceCommit,
    /// `alpha_a`.
    pub alpha_a: EvidenceMatrix,
    /// `alpha_b[u]`, one per action.
    pub alpha_b: Vec<EvidenceMatrix>,
}

impl LearningEvidence {
    /// Total concentration mass across every matrix — the quantity that must
    /// survive a checkpoint for training to continue.
    pub fn total_mass(&self) -> f64 {
        self.alpha_a.mass() + self.alpha_b.iter().map(EvidenceMatrix::mass).sum::<f64>()
    }

    /// Number of sparse rows across every matrix.
    pub fn rows(&self) -> usize {
        self.alpha_a.rows.len() + self.alpha_b.iter().map(|m| m.rows.len()).sum::<usize>()
    }

    /// Sparse entries across every matrix.
    pub fn nnz(&self) -> usize {
        self.alpha_a.nnz() + self.alpha_b.iter().map(EvidenceMatrix::nnz).sum::<usize>()
    }
}

impl Default for LearningEvidence {
    fn default() -> Self {
        Self {
            learning_rate: 1.0,
            prior: PriorKind::Flat { alpha0: 1.0 },
            commit: EvidenceCommit::Immediate,
            alpha_a: EvidenceMatrix {
                n_sources: 0,
                n_targets: 0,
                max_degree: 0,
                rows: Vec::new(),
            },
            alpha_b: Vec::new(),
        }
    }
}
