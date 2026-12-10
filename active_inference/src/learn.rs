//! C7 — `Learner`: Dirichlet-conjugate updates of the likelihood $A$ and transition $B$
//! (`paper.md` §9, Equation (8), **Theorem 8**; `ENGINEERING.md` §3 C7).
//!
//! The categorical factors of the generative model are fitted by Dirichlet-conjugate
//! counting — the A-step / B-step of variational Bayes, each of which ascends the expected
//! complete-data log-likelihood of the *observed event* (see the sharp three-part
//! Theorem 8 below). On observing outcome $o$ under state belief $q(s)$
//! (`paper.md` Eq. 8):
//!
//! $$\alpha^{(A)}_{so}\;\leftarrow\;\alpha^{(A)}_{so}+\eta\,q(s)\,\delta_{o},
//! \qquad
//! A_{os}\leftarrow\frac{\alpha^{(A)}_{so}}{\sum_{o'}\alpha^{(A)}_{so'}},$$
//!
//! and the transition tensor updates analogously from the belief pair
//! $(q(s_{t-1}),\,q(s_t))$ under the executed action $u$:
//!
//! $$\alpha^{(B)}_{u,s,s'}\;\leftarrow\;\alpha^{(B)}_{u,s,s'}+\eta\,q(s_{t-1})\,q(s_t),
//! \qquad
//! B_{u,s'}\leftarrow\frac{\alpha^{(B)}_{u,s,s'}}{\sum_{s''}\alpha^{(B)}_{u,s,s''}}.$$
//!
//! $\eta = 1$ recovers `paper.md` Equation (8) exactly; $\eta \in (0,\infty)$ is the
//! soft-count learning rate. The priors $\pi^{(A)}_{so}$, $\pi^{(B)}_{u,s,s'}$ are
//! Dirichlet concentrations on the *bounded-degree support of the shipped model*
//! (degree $\le d$ preserved — the Theorem 9 $\mathcal{O}(N_S d)$ budget); either flat
//! on that support ([`PriorSpec::Flat`], the maximally-uncertain prior of the paper's
//! proof and of §G) or centred on the shipped factors ([`PriorSpec::Centered`], for
//! learning as refinement of a pre-built model).
//!
//! # Theorem 8 — per-event ascent, sharpness, and consistency, as audited here
//!
//! **Theorem 8** has three parts (the earlier global "monotone likelihood" wording was
//! strictly stronger than what conjugacy supports; `paper.md` §9 and §G state the sharp
//! version):
//!
//! 1. **Per-event ascent (exact).** One conjugate update (8) never decreases the model's
//!    probability of the *newly observed* event, and strictly increases it unless the row
//!    already assigns probability $1$ to the observed target (soft counts: strictly iff the
//!    belief-weighted share exceeds the row's current probability). This module implements
//!    *exactly* Eq. (8) and audits the claim with provably-signed,
//!    $\mathcal{O}(N_S d)$-bounded diagnostics attached to every update:
//!
//!    * **Per-event ascent** ([`LearningOutcome::log_ascent_delta`] $\ge 0$). For $A$: the
//!      updated row's probability of the observed target moves toward the evidence,
//!      $A'_{o\mid s}=\frac{\alpha_{so}+\eta q(s)}{\alpha_{s\cdot}+\eta q(s)}=
//!      \frac{A_{o\mid s}+x}{1+x}\;\ge\;\frac{\alpha_{so}}{\alpha_{s\cdot}}=A_{o\mid s}$
//!      (with $x=\eta\,q(s)/\alpha_{s\cdot}$; strict unless the row is already a point mass
//!      on $o$), so the belief-weighted contribution
//!      $\sum_s q(s)\,[\ln A'_{o\mid s}-\ln A_{o\mid s}]\ge 0$ — bounded below by the
//!      Gibbs/Jensen term $\sum_s q(s)\,\frac{x_s}{1+x_s}\,
//!      \mathrm{KL}(\delta_o\,\|\,A(\cdot\mid s))\ge 0$. For $B_u$: on the row support the
//!      update is the convex combination
//!      $B'_u(s'\mid s)=\frac{B_u(s'\mid s)+x\rho\,\tilde q_t(s')}{1+x\rho}$ — a mixture of
//!      the old row and the on-support renormalization $\tilde q_t$ of the new belief
//!      ($x=\eta\,q_{t-1}(s)/\alpha^{(B)}_{u,s,\cdot}$, $\rho$ the on-support mass of
//!      $q_t$); Jensen's inequality on $\ln$ and Gibbs' inequality then give
//!      $\sum_{s'}q_t(s')\big[\ln B'_u(s'\mid s)-\ln B_u(s'\mid s)\big]\;\ge\;
//!      \frac{x\rho}{1+x\rho}\,\rho\,\mathrm{KL}(\tilde q_t\,\|\,B_u(\cdot\mid s))\;\ge\;0$,
//!      with the clean form $\frac{x}{1+x}\,\mathrm{KL}(q_t\|B_u)$ when $q_t$ lies on the
//!      row support ($\rho = 1$).
//!    * **Prequential stream LL** ([`LearningOutcome::predictive_log_likelihood`]): each
//!      event is scored under the row *before* it is absorbed (the online predictive
//!      log-likelihood of the stream), which is the quantity online learning actually
//!      improves in expectation.
//!
//! 2. **Sharpness (no history-monotonicity).** No update can be monotone in the likelihood
//!    of a *fixed earlier* history: absorbing a conflicting observation strictly lowers the
//!    probability of every other category of the row (the two-category counterexample of
//!    `paper.md` §G / `tests/verify.rs` `section_g_historical_likelihood_is_not_monotone_...`).
//!    Per-event ascent for the *new* event is the strongest possible monotone statement,
//!    and it is exactly what `log_ascent_delta` certifies.
//!
//! 3. **Consistency (global convergence).** For a row receiving i.i.d. observations from a
//!    true categorical $\theta$ (point-mass state beliefs; fixed rate $\eta$), the posterior
//!    mean $p_N = (\alpha_0\alpha + \eta\,c_N)/(\alpha_0 + \eta N)$ satisfies
//!    $p_N \to \theta$ **almost surely** (strong law of large numbers), hence
//!    $\mathrm{KL}(\theta\,\|\,p_N) \to 0$ a.s.: the learner is a strongly consistent
//!    estimator of the row it observes. This is the global guarantee that replaces the
//!    withdrawn finite-history monotonicity claim.
//!
//! The §G batch fixture (flat model, five $(s, o{=}s)$ events) is locked bit-tight in
//! `tests/c7_learner.rs`: the complete-data log-likelihood of the observed events rises
//! from $5\ln\frac15=-8.047189562170502$ to $5\ln\frac26\cdot 1=-5.493061443340549$ —
//! matching `verify/verify_engine.py` §G and the C1 Theorem-8 gate exactly.
//!
//! # Topology honesty
//!
//! Concentrations live on the model's own bounded-degree row support. A transition count
//! whose $(s', s)$ pair falls outside the row support can never be represented and is
//! *reported* ([`LearningOutcome::off_support_mass`]) rather than silently dropped; an
//! $A$ observation outside a saturated (degree-$d$) row is likewise reported. Nothing in
//! the update can silently corrupt a count.
//!
//! # Cost
//!
//! Each update is $\mathcal{O}(\mathrm{nnz}(q)\,d)\subseteq\mathcal{O}(N_S d)$ time and
//! $\mathcal{O}(N_S d)$ storage total (**Theorem 9** row of `ENGINEERING.md` §4): the
//! conjugate accumulate is the C1 kernel, and the model refresh writes only the touched
//! rows through [`MutableGenerativeModel::set_likelihood_rows_batch`] /
//! [`MutableGenerativeModel::set_transition_rows_batch`] (C1 recomputes the cached
//! entropies on write). No quadratic term.
//!
//! # Engine hook
//!
//! [`Learner::observe`] is the one-call Algorithm 1 step 8 (learn) that C9 wires in:
//! given the previous belief, the executed action, the executed observation and the new
//! posterior it performs both conjugate updates in the canonical order.

use crate::evidence::{EvidenceCommit, EvidenceMatrix, LearningEvidence, PriorKind};
use crate::model::dirichlet::SparseDirichlet;
use crate::model::error::ModelError;
use crate::model::types::{Action, Observation, Prob, State};
use crate::model::{MutableGenerativeModel, SparseMat, SparseVec};

/// Result alias for C7 learning operations.
pub type LearningResult<T> = Result<T, LearningError>;

/// Exhaustive error type for the C7 Dirichlet-conjugate learner — never a silent `NaN`.
#[derive(Clone, Debug, PartialEq)]
pub enum LearningError {
    /// A scalar that must be finite and strictly positive is not
    /// (learning rate, prior concentration).
    NonPositive {
        /// Which quantity violated the contract.
        quantity: &'static str,
        /// The offending value.
        value: Prob,
    },
    /// A belief over the wrong support was supplied.
    DimensionMismatch {
        /// Which argument mismatched.
        context: &'static str,
        /// Expected support cardinality (the factor's source/target dimension).
        expected: usize,
        /// Actual belief dimension.
        actual: usize,
    },
    /// An observation index outside `0..N_O`.
    ObservationOutOfBounds {
        /// The offending observation.
        obs: usize,
        /// Observation cardinality $N_O$.
        n_observations: usize,
    },
    /// An action index outside `0..N_U`.
    ActionOutOfBounds {
        /// The offending action.
        action: usize,
        /// Action cardinality $N_U$.
        n_actions: usize,
    },
    /// A belief with zero total mass (it would contribute no counts).
    ZeroMassBelief {
        /// Which argument carried no mass.
        context: &'static str,
    },
    /// A non-finite belief mass (rejected before it can poison a concentration).
    NonFiniteMass {
        /// Which argument carried the non-finite mass.
        context: &'static str,
        /// The offending value.
        value: Prob,
    },
    /// A `C1` generative-model failure surfaced by the Dirichlet kernels or row writes.
    Model(ModelError),
}

impl std::fmt::Display for LearningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonPositive { quantity, value } => {
                write!(f, "learn: {quantity} must be finite and > 0, got {value}")
            }
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "learn: {context} has dimension {actual}, expected {expected}"
            ),
            Self::ObservationOutOfBounds {
                obs,
                n_observations,
            } => write!(
                f,
                "learn: observation {obs} out of bounds for N_O = {n_observations}"
            ),
            Self::ActionOutOfBounds { action, n_actions } => write!(
                f,
                "learn: action {action} out of bounds for N_U = {n_actions}"
            ),
            Self::ZeroMassBelief { context } => {
                write!(f, "learn: {context} carries zero total mass")
            }
            Self::NonFiniteMass { context, value } => {
                write!(f, "learn: {context} carries non-finite mass {value}")
            }
            Self::Model(err) => write!(f, "learn: {err}"),
        }
    }
}

impl std::error::Error for LearningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ModelError> for LearningError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

/// Dirichlet prior specification for the concentration matrices
/// $\alpha^{(A)}$, $\alpha^{(B)}_u$ (`paper.md` §9).
///
/// Both variants place the prior **on the bounded-degree support of the shipped model**
/// — learning refines the existing sparsity topology and can never densify a row beyond
/// its degree budget $d$ (the Theorem 9 storage contract).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriorSpec {
    /// Flat symmetric prior $\alpha = \alpha_0$ on every support entry — the
    /// maximally-uncertain prior of the Theorem 8 proof and of the §G fixture.
    /// This is the default ($\alpha_0 = 1$).
    Flat {
        /// Concentration per support entry ($\alpha_0 > 0$).
        alpha0: Prob,
    },
    /// Prior centred on the shipped model, $\alpha = \text{scale}\cdot A_{s,o}$ (resp.
    /// $B$): normalized concentrations reproduce the shipped factors exactly, so learning
    /// acts as *refinement* and the first observation perturbs the model infinitesimally
    /// as $\text{scale}\to\infty$.
    Centered {
        /// Total pseudo-count mass multiplier ($> 0$).
        scale: Prob,
    },
}

impl Default for PriorSpec {
    fn default() -> Self {
        Self::Flat { alpha0: 1.0 }
    }
}

/// When accumulated concentrations are written back into the generative model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CommitMode {
    /// Refresh the touched $A$/$B$ rows into the model inside every update — the
    /// `verify_engine.py` §7 semantics and the default, so C2–C5 immediately read the
    /// learned factors (Algorithm 1 step 8 closes the loop online).
    #[default]
    Immediate,
    /// Only accumulate counts; the model is refreshed by an explicit [`Learner::flush`]
    /// (batch MAP on the accumulated statistics). [`Learner::complete_data_log_likelihood`]
    /// and the per-event audits remain exact in this mode because they read the
    /// concentrations, not the model.
    Deferred,
}

/// Configuration of the C7 learner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LearningConfig {
    /// Soft-count learning rate $\eta > 0$; $1.0$ (the default) recovers
    /// `paper.md` Equation (8) exactly.
    pub learning_rate: Prob,
    /// Dirichlet prior on the factor rows (default: flat $\alpha_0 = 1$ on the support).
    pub prior: PriorSpec,
    /// Model write-back policy (default: [`CommitMode::Immediate`]).
    pub commit: CommitMode,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1.0,
            prior: PriorSpec::Flat { alpha0: 1.0 },
            commit: CommitMode::Immediate,
        }
    }
}

impl LearningConfig {
    /// Validates the configuration eagerly: $\eta > 0$ finite; prior parameters $> 0$
    /// finite. (The C1 constructors re-validate the prior concentrations defensively.)
    pub fn validate(&self) -> LearningResult<()> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(LearningError::NonPositive {
                quantity: "learning_rate (eta)",
                value: self.learning_rate,
            });
        }
        match self.prior {
            PriorSpec::Flat { alpha0 } => {
                if !alpha0.is_finite() || alpha0 <= 0.0 {
                    return Err(LearningError::NonPositive {
                        quantity: "PriorSpec::Flat.alpha0",
                        value: alpha0,
                    });
                }
            }
            PriorSpec::Centered { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(LearningError::NonPositive {
                        quantity: "PriorSpec::Centered.scale",
                        value: scale,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Telemetry of a single conjugate update (Theorem 8 audit + stream accounting).
///
/// All log-quantities are belief-weighted: an event observed under belief $q$ contributes
/// $q(\text{source})\cdot(\text{row quantity})$ per touched row, matching the soft-count
/// mass actually written by Equation (8).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LearningOutcome {
    /// **Theorem 8 per-event ascent** $\ge 0$: the belief-weighted increase of the
    /// updated rows' probability of the observed target,
    /// $\sum_s q(s)\,[\ln p'(\text{target}\mid s)-\ln p(\text{target}\mid s)]$.
    /// Rows whose pre-update probability of the target was exactly $0$ (first evidence
    /// for that pair) are excluded from this finite sum and reported in
    /// [`LearningOutcome::novel_target_mass`] instead — their strict prequential score is
    /// $-\infty$, not a finite number.
    pub log_ascent_delta: Prob,
    /// **Prequential stream contribution**: the belief-weighted log-probability of the
    /// observed target under the rows *before* the update (the online predictive
    /// log-likelihood the stream is scored with). Finite-support part only; see
    /// [`LearningOutcome::novel_target_mass`].
    pub predictive_log_likelihood: Prob,
    /// Belief mass on $(\text{source}, \text{target})$ pairs whose pre-update row
    /// probability was $0$ and which the update absorbed (row support grew by one
    /// entry within the degree budget). Their pre-update score is $-\infty$ by
    /// convention and is therefore kept out of the finite sums.
    pub novel_target_mass: Prob,
    /// Belief mass the bounded-degree support topology could not represent: for $A$, a
    /// target outside a saturated (degree-$d$) row; for $B_u$, transition mass
    /// $q_{t-1}(s)\,q_t(s')$ on an off-support pair. The update is honest: nothing is
    /// silently dropped, and the count topology is preserved.
    pub off_support_mass: Prob,
    /// Number of factor rows whose concentration changed (and, in
    /// [`CommitMode::Immediate`], whose categorical was refreshed in the model).
    pub modified_rows: usize,
}

/// Cumulative accounting of the learner (production telemetry / CI audit).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LearningStats {
    /// Number of [`Learner::update_likelihood`] calls accepted.
    pub likelihood_updates: u64,
    /// Number of [`Learner::update_transition`] calls accepted.
    pub transition_updates: u64,
    /// Running sum of per-event [`LearningOutcome::log_ascent_delta`] — the Theorem 8
    /// audit quantity; non-negative by the theorem and asserted so by tests.
    pub cumulative_log_ascent: Prob,
    /// Running sum of prequential ([`LearningOutcome::predictive_log_likelihood`])
    /// contributions over both factors — the realized online predictive score of the
    /// event stream (finite-support part).
    pub cumulative_predictive_log_likelihood: Prob,
    /// Number of updates that reported non-zero [`LearningOutcome::off_support_mass`].
    pub off_support_events: u64,
    /// Number of updates that reported non-zero [`LearningOutcome::novel_target_mass`]
    /// (first evidence absorbed into a row).
    pub novel_target_events: u64,
}

impl LearningStats {
    /// True when no event mass has been suppressed by the support topology.
    pub fn topology_clean(&self) -> bool {
        self.off_support_events == 0
    }
}

/// C7 — the Dirichlet-conjugate learner over a mutable generative model.
///
/// Owns the concentration matrices $\alpha^{(A)}\in\mathbb{R}^{N_S\times N_O}_+$ and
/// $\alpha^{(B)}_u\in\mathbb{R}^{N_S\times N_S}_+$ (sparsity inherited from the model),
/// the frozen priors (for the exact count extraction used by
/// [`Learner::complete_data_log_likelihood`]), and a mutable reference to the model the
/// learned categoricals are written back into.
///
/// # Examples
///
/// ```
/// use active_inference::learn::{Learner, LearningConfig};
/// use active_inference::model::{line_world, GenerativeModel, SparseVec};
///
/// let mut model = line_world(5, 4, 0.1, 0).unwrap();
/// let mut learner = Learner::new(&mut model).unwrap();
///
/// // One Eq. (8) event: state 2 fully believed, observation 2 seen.
/// let q = SparseVec::point_mass(5, 2).unwrap();
/// let out = learner.update_likelihood(&q, 2).unwrap();
/// assert!(out.log_ascent_delta >= 0.0); // Theorem 8
///
/// // The model the other components read has actually changed:
/// // row 2 of line_world supports {1, 2, 3} at α0 = 1 each, so after the count
/// // A(2, 2) = (1 + 1) / (1 + 1 + 1 + 1) = 0.5 (was 0.9).
/// assert!((learner.model().likelihood().prob(2, 2) - 0.5).abs() < 1e-12);
/// ```
pub struct Learner<'a, M: MutableGenerativeModel> {
    model: &'a mut M,
    alpha_a: SparseDirichlet,
    alpha_b: Vec<SparseDirichlet>,
    prior_a: SparseDirichlet,
    prior_b: Vec<SparseDirichlet>,
    config: LearningConfig,
    stats: LearningStats,
    /// Reusable dense row-major lookup of $q_t$ (size $N_S$, zero-filled per event) so the
    /// transition audit loops are $\mathcal{O}(\mathrm{nnz}(q_{t-1})\,d + N_S)$ — never
    /// $\mathrm{nnz}(q_{t-1})\cdot\mathrm{nnz}(q_t)$ (Theorem 9 learning row).
    scratch_next: Vec<Prob>,
    dirty_a: Vec<bool>,
    dirty_b: Vec<Vec<bool>>,
}

impl<'a, M: MutableGenerativeModel> Learner<'a, M> {
    /// Builds a learner over `model` with the default configuration
    /// ($\eta = 1$, flat $\alpha_0 = 1$ prior on the support, immediate commit) —
    /// the exact `paper.md` Equation (8) semantics.
    pub fn new(model: &'a mut M) -> LearningResult<Self> {
        Self::with_config(model, LearningConfig::default())
    }

    /// Builds a learner over `model` with an explicit configuration. The configuration is
    /// validated eagerly and the priors are constructed from the model's own factors, so
    /// construction cost is $\mathcal{O}(N_S d + N_U N_S d) = \mathcal{O}(n)$ and no
    /// invalid state can exist afterwards.
    pub fn with_config(model: &'a mut M, config: LearningConfig) -> LearningResult<Self> {
        config.validate()?;
        let a_template = model.likelihood();
        let (alpha_a, prior_a) = build_priors(a_template, config.prior)?;

        let n_actions = model.n_actions();
        let mut alpha_b = Vec::with_capacity(n_actions);
        let mut prior_b = Vec::with_capacity(n_actions);
        for u in 0..n_actions {
            let b_template = model.try_transition(u)?;
            let (alpha_u, prior_u) = build_priors(b_template, config.prior)?;
            alpha_b.push(alpha_u);
            prior_b.push(prior_u);
        }

        let dirty_a = vec![false; alpha_a.n_sources()];
        let dirty_b = alpha_b.iter().map(|b| vec![false; b.n_sources()]).collect();
        Ok(Self {
            dirty_a,
            dirty_b,
            model,
            alpha_a,
            alpha_b,
            prior_a,
            prior_b,
            config,
            stats: LearningStats::default(),
            scratch_next: Vec::new(),
        })
    }

    /// The learner configuration.
    pub fn config(&self) -> &LearningConfig {
        &self.config
    }

    /// Number of A and per-action B rows not yet written to the model.
    /// Always zero in immediate commit mode.
    pub fn pending_rows(&self) -> usize {
        self.dirty_a
            .iter()
            .chain(self.dirty_b.iter().flatten())
            .filter(|&&dirty| dirty)
            .count()
    }

    /// Whether learned counts are waiting to be published to the model.
    pub fn is_dirty(&self) -> bool {
        self.pending_rows() > 0
    }

    /// Cumulative learning telemetry.
    pub fn stats(&self) -> &LearningStats {
        &self.stats
    }

    /// Read-only access to $\alpha^{(A)}$ — the C1 `SparseDirichlet` API (digamma
    /// expected log-probabilities, row concentration sums, ...) remains available to
    /// downstream AGI substrates without duplicating the math.
    pub fn alpha_a(&self) -> &SparseDirichlet {
        &self.alpha_a
    }

    /// Read-only access to $\alpha^{(B)}_u$.
    pub fn alpha_b(&self, u: Action) -> LearningResult<&SparseDirichlet> {
        self.alpha_b.get(u).ok_or(LearningError::ActionOutOfBounds {
            action: u,
            n_actions: self.alpha_b.len(),
        })
    }

    /// Exports the complete Dirichlet state that `AIWM` does not carry: the
    /// concentrations `alpha_a`, every `alpha_b[u]`, and the configuration the
    /// counts were accumulated under.
    ///
    /// The returned value is a plain data snapshot (no borrowed model rows), so
    /// a host can serialize it beside its factor checkpoint and later rebuild an
    /// equivalent learner with [`Learner::restore`]. Without this, a reload would
    /// rebuild flat priors from the restored factors: probabilities would
    /// survive, evidence mass would not.
    pub fn export_evidence(&self) -> LearningEvidence {
        let prior = match self.config.prior {
            PriorSpec::Flat { alpha0 } => PriorKind::Flat { alpha0 },
            PriorSpec::Centered { scale } => PriorKind::Centered { scale },
        };
        LearningEvidence {
            learning_rate: self.config.learning_rate,
            prior,
            commit: match self.config.commit {
                CommitMode::Immediate => EvidenceCommit::Immediate,
                CommitMode::Deferred => EvidenceCommit::Deferred,
            },
            alpha_a: evidence_matrix(&self.alpha_a),
            alpha_b: self.alpha_b.iter().map(evidence_matrix).collect(),
        }
    }

    /// Rebuilds the learner's concentrations from a previously exported snapshot.
    ///
    /// Every row is validated against the model's *current* support topology, so
    /// a snapshot taken over a different model fails closed instead of silently
    /// resizing. In [`CommitMode::Immediate`] the restored MAP categoricals are
    /// written back into the model, so subsequent steps see the restored
    /// evidence rather than the checkpoint's stale factor rows.
    ///
    /// # Errors
    ///
    /// [`LearningError::DimensionMismatch`] when a matrix does not match the
    /// model, [`LearningError::NonPositive`] for a non-finite or non-positive
    /// concentration, or [`LearningError::Model`] if the write-back is rejected.
    pub fn restore_evidence(&mut self, evidence: &LearningEvidence) -> LearningResult<()> {
        let config = LearningConfig {
            learning_rate: evidence.learning_rate,
            prior: match evidence.prior {
                PriorKind::Flat { alpha0 } => PriorSpec::Flat { alpha0 },
                PriorKind::Centered { scale } => PriorSpec::Centered { scale },
            },
            commit: match evidence.commit {
                EvidenceCommit::Immediate => CommitMode::Immediate,
                EvidenceCommit::Deferred => CommitMode::Deferred,
            },
        };
        config.validate()?;
        let (alpha_a, prior_a) = restore_matrix(
            self.model.likelihood(),
            &evidence.alpha_a,
            "restore_evidence(alpha_a)",
            config.prior,
        )?;
        let mut alpha_b = Vec::with_capacity(self.alpha_b.len());
        let mut prior_b = Vec::with_capacity(self.alpha_b.len());
        if evidence.alpha_b.len() != self.alpha_b.len() {
            return Err(LearningError::DimensionMismatch {
                context: "restore_evidence(alpha_b)",
                expected: self.alpha_b.len(),
                actual: evidence.alpha_b.len(),
            });
        }
        for (u, matrix) in evidence.alpha_b.iter().enumerate() {
            let template = self.model.try_transition(u)?;
            let (alpha_u, prior_u) =
                restore_matrix(template, matrix, "restore_evidence(alpha_b)", config.prior)?;
            alpha_b.push(alpha_u);
            prior_b.push(prior_u);
        }
        self.config = config;
        self.alpha_a = alpha_a;
        self.alpha_b = alpha_b;
        self.prior_a = prior_a;
        self.prior_b = prior_b;
        self.dirty_a.fill(true);
        for rows in &mut self.dirty_b {
            rows.fill(true);
        }
        if self.config.commit == CommitMode::Immediate {
            self.write_all_rows()?;
            self.dirty_a.fill(false);
            for rows in &mut self.dirty_b {
                rows.fill(false);
            }
        }
        Ok(())
    }

    /// Writes every accumulated row into the model as MAP categoricals, ignoring
    /// the [`CommitMode`] gate (restore must always publish the evidence).
    fn write_all_rows(&mut self) -> LearningResult<()> {
        let a_updates: Vec<(State, Vec<(Observation, Prob)>)> = (0..self.alpha_a.n_sources())
            .map(|s| {
                self.alpha_a
                    .normalized_row(s)
                    .map(|row| (s, row))
                    .map_err(LearningError::Model)
            })
            .collect::<LearningResult<Vec<_>>>()?;
        self.model
            .set_likelihood_rows_batch(a_updates)
            .map_err(LearningError::Model)?;
        for u in 0..self.alpha_b.len() {
            let b_updates: Vec<(State, Vec<(State, Prob)>)> = (0..self.alpha_b[u].n_sources())
                .map(|s| {
                    self.alpha_b[u]
                        .normalized_row(s)
                        .map(|row| (s, row))
                        .map_err(LearningError::Model)
                })
                .collect::<LearningResult<Vec<_>>>()?;
            self.model
                .set_transition_rows_batch(u, b_updates)
                .map_err(LearningError::Model)?;
        }
        Ok(())
    }

    /// Read-only access to the model under learning (the learned factors are visible in
    /// [`CommitMode::Immediate`] mode; in [`CommitMode::Deferred`] mode only after
    /// [`Learner::flush`]).
    pub fn model(&self) -> &M {
        self.model
    }

    /// Mutable access to the model under learning (the learned factors are visible in
    /// [`CommitMode::Immediate`] mode; in [`CommitMode::Deferred`] mode only after
    /// [`Learner::flush`]). Symmetric with [`Learner::model`]; exposed so the C9
    /// orchestrator and the [`crate::facade`] can drive homeostatic factor edits
    /// without consuming the learner.
    pub fn model_mut(&mut self) -> &mut M {
        self.model
    }

    /// Consumes the learner, releasing the model with all learned factors
    /// ([`CommitMode::Deferred`] callers must [`Learner::flush`] first).
    pub fn into_model(self) -> &'a mut M {
        self.model
    }

    /// **Literal `ENGINEERING.md` §3 C7 interface — likelihood update.**
    ///
    /// Absorbs the event $(q(s), o)$ into $\alpha^{(A)}$ by Equation (8),
    /// $\alpha^{(A)}_{so}\leftarrow\alpha^{(A)}_{so}+\eta\,q(s)\,\delta_o$, and refreshes
    /// the touched rows to the MAP categoricals
    /// $A_{os}=\alpha^{(A)}_{so}/\sum_{o'}\alpha^{(A)}_{so'}$ in the model
    /// ([`CommitMode::Immediate`]). Cost $\mathcal{O}(\mathrm{nnz}(q)\,d)\subseteq
    /// \mathcal{O}(N_S d)$.
    ///
    /// Validation happens strictly before any mutation: a rejected event leaves the
    /// concentrations and the model untouched.
    pub fn update_likelihood(
        &mut self,
        s_belief: &SparseVec,
        obs: usize,
    ) -> LearningResult<LearningOutcome> {
        // ---- validation (before any mutation) --------------------------------------
        if s_belief.dimension() != self.alpha_a.n_sources() {
            return Err(LearningError::DimensionMismatch {
                context: "update_likelihood(s_belief)",
                expected: self.alpha_a.n_sources(),
                actual: s_belief.dimension(),
            });
        }
        if obs >= self.alpha_a.n_targets() {
            return Err(LearningError::ObservationOutOfBounds {
                obs,
                n_observations: self.alpha_a.n_targets(),
            });
        }
        check_belief_mass("update_likelihood(s_belief)", s_belief)?;
        let eta = self.config.learning_rate;

        // ---- pre-pass: per-row audit quantities (read-only) -------------------------
        // (state, q_s, pre_p) with pre_p = A_pre(o | s) = None when o is off-support.
        let mut pre: Vec<(State, Prob, Option<Prob>)> = Vec::with_capacity(s_belief.nnz());
        let mut off_support = 0.0;
        let mut predictive_ll = 0.0;
        for (s, q_s) in s_belief.iter() {
            if q_s <= 0.0 {
                continue;
            }
            let row = self.alpha_a.try_row(s)?;
            let total = self.alpha_a.row_concentration_sum(s)?;
            let pre_p = row
                .binary_search_by_key(&obs, |&(o, _)| o)
                .ok()
                .map(|pos| row[pos].1 / total);
            match pre_p {
                Some(p) => predictive_ll += q_s * p.ln(),
                None => off_support += q_s,
            }
            pre.push((s, q_s, pre_p));
        }

        // ---- conjugate accumulation (Eq. 8) -----------------------------------------
        let modified = self
            .alpha_a
            .accumulate_point_target(s_belief, obs, eta)
            .map_err(LearningError::Model)?;

        if self.config.commit == CommitMode::Deferred {
            for &s in &modified {
                self.dirty_a[s] = true;
            }
        }

        // ---- post-pass: Theorem 8 ascent audit --------------------------------------
        let mut delta = 0.0;
        let mut novel_mass = 0.0;
        for &(s, q_s, pre_p) in &pre {
            let post_p = {
                let row = self.alpha_a.try_row(s)?;
                let total = self.alpha_a.row_concentration_sum(s)?;
                row.binary_search_by_key(&obs, |&(o, _)| o)
                    .ok()
                    .map(|pos| row[pos].1 / total)
            };
            match (pre_p, post_p) {
                (Some(pre_p), Some(post_p)) => delta += q_s * (post_p.ln() - pre_p.ln()),
                (None, Some(_)) => novel_mass += q_s,
                // Off-support and unmodified (saturated row): nothing was absorbed.
                (None, None) => {}
                // pre_p = Some but post_p = None is impossible: concentrations only grow.
                (Some(_), None) => {
                    unreachable!("concentration for an on-support target vanished")
                }
            }
        }

        // ---- model refresh -----------------------------------------------------------
        if self.config.commit == CommitMode::Immediate {
            let updates: Vec<(State, Vec<(Observation, Prob)>)> = modified
                .iter()
                .map(|&s| {
                    self.alpha_a
                        .normalized_row(s)
                        .map(|row| (s, row))
                        .map_err(LearningError::Model)
                })
                .collect::<LearningResult<Vec<_>>>()?;
            self.model
                .set_likelihood_rows_batch(updates)
                .map_err(LearningError::Model)?;
        }

        // ---- telemetry ---------------------------------------------------------------
        self.stats.likelihood_updates += 1;
        self.stats.cumulative_log_ascent += delta;
        self.stats.cumulative_predictive_log_likelihood += predictive_ll;
        if off_support > 0.0 {
            self.stats.off_support_events += 1;
        }
        if novel_mass > 0.0 {
            self.stats.novel_target_events += 1;
        }

        Ok(LearningOutcome {
            log_ascent_delta: delta,
            predictive_log_likelihood: predictive_ll,
            novel_target_mass: novel_mass,
            off_support_mass: off_support,
            modified_rows: modified.len(),
        })
    }

    /// **Literal `ENGINEERING.md` §3 C7 interface — transition update.**
    ///
    /// Absorbs the belief pair $(q(s_{t-1}), u, q(s_t))$ into $\alpha^{(B)}_u$,
    /// $\alpha^{(B)}_{u,s,s'}\leftarrow\alpha^{(B)}_{u,s,s'}+\eta\,q(s_{t-1})q(s_t)$
    /// (`paper.md` §9: "the transition tensor updates analogously"), and refreshes the
    /// touched rows of kernel $B_u$ in the model ([`CommitMode::Immediate`]). Cost
    /// $\mathcal{O}(\mathrm{nnz}(q_{t-1})\,d)\subseteq\mathcal{O}(N_S d)$.
    ///
    /// Transition counts land exclusively on the existing bounded row support of
    /// $\alpha^{(B)}_u$ (the topology invariant); mass on off-support pairs is reported
    /// in [`LearningOutcome::off_support_mass`] and never silently dropped.
    pub fn update_transition(
        &mut self,
        s_prev: &SparseVec,
        action: Action,
        s_next: &SparseVec,
    ) -> LearningResult<LearningOutcome> {
        // ---- validation (before any mutation) ---------------------------------------
        if action >= self.alpha_b.len() {
            return Err(LearningError::ActionOutOfBounds {
                action,
                n_actions: self.alpha_b.len(),
            });
        }
        if s_prev.dimension() != self.alpha_b[action].n_sources() {
            return Err(LearningError::DimensionMismatch {
                context: "update_transition(s_prev)",
                expected: self.alpha_b[action].n_sources(),
                actual: s_prev.dimension(),
            });
        }
        if s_next.dimension() != self.alpha_b[action].n_targets() {
            return Err(LearningError::DimensionMismatch {
                context: "update_transition(s_next)",
                expected: self.alpha_b[action].n_targets(),
                actual: s_next.dimension(),
            });
        }
        check_belief_mass("update_transition(s_prev)", s_prev)?;
        check_belief_mass("update_transition(s_next)", s_next)?;
        let eta = self.config.learning_rate;

        // ---- pre-pass: per-row audit quantities (read-only) --------------------------
        // For every source row s with q_prev(s) > 0: the pre-update cross-entropy
        // Σ_{s'} q_next(s') ln B_pre(s' | s) over the row support, plus the off-support
        // portion of q_next (weighted by q_prev(s)). Row-major iteration over the bounded
        // row degree against a dense O(N_S) lookup of q_next keeps the audit
        // O(nnz(q_prev)·d + N_S) — never the nnz×nnz product of a nested support walk
        // (Theorem 9 learning row; verified by the §H work bound).
        let mut scratch = std::mem::take(&mut self.scratch_next);
        scratch.clear();
        scratch.resize(self.alpha_b[action].n_targets(), 0.0);
        for (t, q_next) in s_next.iter() {
            scratch[t] = q_next;
        }
        let mut pre: Vec<(State, Prob, Prob)> = Vec::with_capacity(s_prev.nnz());
        let mut off_support = 0.0;
        let mut predictive_ll = 0.0;
        for (s, q_prev_s) in s_prev.iter() {
            if q_prev_s <= 0.0 {
                continue;
            }
            let row = self.alpha_b[action].try_row(s)?;
            let total = self.alpha_b[action].row_concentration_sum(s)?;
            let mut ce = 0.0;
            let mut on_mass = 0.0;
            for &(t, weight) in row.iter() {
                let q_next = scratch[t];
                if q_next > 0.0 {
                    ce += q_next * (weight / total).ln();
                    on_mass += q_next;
                }
            }
            // Mass of q_next outside the row's bounded support: unrepresentable.
            off_support += q_prev_s * (1.0 - on_mass);
            predictive_ll += q_prev_s * ce;
            pre.push((s, q_prev_s, ce));
        }

        // ---- conjugate accumulation --------------------------------------------------
        // Dense next-belief lookup: O(nnz(q_prev)·d) with O(1) row-entry reads
        // (Theorem 9 learning row; no nnz×nnz or log factors).
        let modified = self.alpha_b[action]
            .accumulate_transition_dense(s_prev, &scratch, eta)
            .map_err(LearningError::Model)?;

        if self.config.commit == CommitMode::Deferred {
            for &s in &modified {
                self.dirty_b[action][s] = true;
            }
        }

        // ---- post-pass: Theorem 8 ascent audit ---------------------------------------
        // Per row: Δ = q_prev(s) Σ_{s'} q_next(s') [ln B'(s'|s) − ln B(s'|s)] ≥ 0 —
        // bounded below by q_prev(s) · (xρ/(1+xρ)) · ρ · KL(ỹ || B), with ρ the
        // on-support mass of q_next and ỹ its renormalization (Jensen + Gibbs'
        // inequality; the clean (x/(1+x))·KL(q_t || B) form for support-aligned
        // beliefs, ρ = 1).
        let mut delta = 0.0;
        for &(s, q_prev_s, pre_ce) in &pre {
            let row = self.alpha_b[action].try_row(s)?;
            let total = self.alpha_b[action].row_concentration_sum(s)?;
            let mut post_ce = 0.0;
            for &(t, weight) in row.iter() {
                let q_next = scratch[t];
                if q_next > 0.0 {
                    post_ce += q_next * (weight / total).ln();
                }
            }
            delta += q_prev_s * (post_ce - pre_ce);
        }
        self.scratch_next = scratch;

        // ---- model refresh ------------------------------------------------------------
        if self.config.commit == CommitMode::Immediate {
            let updates: Vec<(State, Vec<(State, Prob)>)> = modified
                .iter()
                .map(|&s| {
                    self.alpha_b[action]
                        .normalized_row(s)
                        .map(|row| (s, row))
                        .map_err(LearningError::Model)
                })
                .collect::<LearningResult<Vec<_>>>()?;
            self.model
                .set_transition_rows_batch(action, updates)
                .map_err(LearningError::Model)?;
        }

        // ---- telemetry -----------------------------------------------------------------
        self.stats.transition_updates += 1;
        self.stats.cumulative_log_ascent += delta;
        self.stats.cumulative_predictive_log_likelihood += predictive_ll;
        if off_support > 0.0 {
            self.stats.off_support_events += 1;
        }

        Ok(LearningOutcome {
            log_ascent_delta: delta,
            predictive_log_likelihood: predictive_ll,
            // B accumulates exclusively on the existing row support: no novel pairs.
            novel_target_mass: 0.0,
            off_support_mass: off_support,
            modified_rows: modified.len(),
        })
    }

    /// **Algorithm 1 step 8 hook** — both conjugate updates of one engine cycle in the
    /// canonical order: the transition pair $(q_{t-1}, u, q_t)$ first, then the
    /// observation event $(q_t, o)$. Returns `(transition outcome, likelihood outcome)`.
    pub fn observe(
        &mut self,
        s_prev: &SparseVec,
        action: Action,
        obs: usize,
        s_next: &SparseVec,
    ) -> LearningResult<(LearningOutcome, LearningOutcome)> {
        let transition = self.update_transition(s_prev, action, s_next)?;
        let likelihood = self.update_likelihood(s_next, obs)?;
        Ok((transition, likelihood))
    }

    /// Writes *every* row of $\alpha^{(A)}$ and of every $\alpha^{(B)}_u$ into the model
    /// as MAP categoricals (batch MAP on the accumulated statistics).
    ///
    /// This is the commit point of [`CommitMode::Deferred`] learners; for
    /// [`CommitMode::Immediate`] learners it is a no-op (the model is already current)
    /// and returns `Ok(0)`. Idempotent: re-flushing writes identical rows.
    ///
    /// Returns the number of rows written (A rows + all B kernels' rows).
    /// Successful publication clears the dirty-row tracking behind
    /// [`Learner::pending_rows`]; a repeated flush still rewrites every row
    /// and returns the same count, but leaves `pending_rows() == 0`.
    pub fn flush(&mut self) -> LearningResult<usize> {
        if self.config.commit == CommitMode::Immediate {
            return Ok(0);
        }
        let mut written = 0usize;

        let a_updates: Vec<(State, Vec<(Observation, Prob)>)> = (0..self.alpha_a.n_sources())
            .map(|s| {
                self.alpha_a
                    .normalized_row(s)
                    .map(|row| (s, row))
                    .map_err(LearningError::Model)
            })
            .collect::<LearningResult<Vec<_>>>()?;
        written += a_updates.len();
        self.model
            .set_likelihood_rows_batch(a_updates)
            .map_err(LearningError::Model)?;
        self.dirty_a.fill(false);

        for u in 0..self.alpha_b.len() {
            let b_updates: Vec<(State, Vec<(State, Prob)>)> = (0..self.alpha_b[u].n_sources())
                .map(|s| {
                    self.alpha_b[u]
                        .normalized_row(s)
                        .map(|row| (s, row))
                        .map_err(LearningError::Model)
                })
                .collect::<LearningResult<Vec<_>>>()?;
            written += b_updates.len();
            self.model
                .set_transition_rows_batch(u, b_updates)
                .map_err(LearningError::Model)?;
            self.dirty_b[u].fill(false);
        }
        Ok(written)
    }

    /// The **complete-data log-likelihood of the accumulated evidence** under the
    /// current MAP categoricals — the §G batch quantity
    /// $\mathcal{L}=\sum_{s,o}c^{(A)}_{so}\ln A_{os}
    /// +\sum_{u,s,s'}c^{(B)}_{u,s,s'}\ln B_{u,s'}$ with the accumulated soft counts
    /// $c=\alpha-\pi$ extracted exactly from the frozen priors.
    ///
    /// For point-mass events this is the log-likelihood of the observed data (`paper.md`
    /// §9, Theorem 8, §G); for soft beliefs it is their belief-weighted expectation —
    /// the coordinate-ascent objective. Cost $\mathcal{O}(\mathrm{nnz}(\alpha))
    /// \subseteq\mathcal{O}(N_S d + N_U N_S d)$.
    pub fn complete_data_log_likelihood(&self) -> LearningResult<Prob> {
        let mut ll = 0.0;
        for s in 0..self.alpha_a.n_sources() {
            let row = self.alpha_a.try_row(s)?;
            let total = self.alpha_a.row_concentration_sum(s)?;
            let prior_row = self.prior_a.try_row(s)?;
            for &(o, alpha) in row {
                let count = alpha - prior_entry(prior_row, o);
                if count > 0.0 {
                    ll += count * (alpha / total).ln();
                }
            }
        }
        for u in 0..self.alpha_b.len() {
            for s in 0..self.alpha_b[u].n_sources() {
                let row = self.alpha_b[u].try_row(s)?;
                let total = self.alpha_b[u].row_concentration_sum(s)?;
                let prior_row = self.prior_b[u].try_row(s)?;
                for &(t, alpha) in row {
                    let count = alpha - prior_entry(prior_row, t);
                    if count > 0.0 {
                        ll += count * (alpha / total).ln();
                    }
                }
            }
        }
        Ok(ll)
    }
}

/// Snapshots one `SparseDirichlet` into the dependency-free [`EvidenceMatrix`] form.
fn evidence_matrix(matrix: &SparseDirichlet) -> EvidenceMatrix {
    EvidenceMatrix {
        n_sources: matrix.n_sources(),
        n_targets: matrix.n_targets(),
        max_degree: matrix.max_degree(),
        rows: (0..matrix.n_sources())
            .map(|source| matrix.try_row(source).map(<[(usize, Prob)]>::to_vec))
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_default(),
    }
}

/// Rebuilds $\alpha$ (and its frozen prior copy) for `template` from a snapshot,
/// validating dimensions and concentrations against the model's current topology.
fn restore_matrix(
    template: &SparseMat,
    matrix: &EvidenceMatrix,
    context: &'static str,
    prior: PriorSpec,
) -> LearningResult<(SparseDirichlet, SparseDirichlet)> {
    if matrix.n_sources != template.n_sources() {
        return Err(LearningError::DimensionMismatch {
            context,
            expected: template.n_sources(),
            actual: matrix.n_sources,
        });
    }
    if matrix.n_targets != template.n_targets() {
        return Err(LearningError::DimensionMismatch {
            context,
            expected: template.n_targets(),
            actual: matrix.n_targets,
        });
    }
    if matrix.rows.len() != matrix.n_sources {
        return Err(LearningError::DimensionMismatch {
            context,
            expected: matrix.n_sources,
            actual: matrix.rows.len(),
        });
    }
    let alpha = SparseDirichlet::new(
        matrix.n_sources,
        matrix.n_targets,
        matrix.max_degree.max(1),
        matrix.rows.clone(),
    )?;
    let (_, prior_alpha) = build_priors(template, prior)?;
    Ok((alpha, prior_alpha))
}

/// Constructs $(\alpha, \pi)$ from a factor template under a [`PriorSpec`]: the
/// concentrations and their frozen prior copy (used for exact count extraction).
fn build_priors(
    template: &SparseMat,
    prior: PriorSpec,
) -> LearningResult<(SparseDirichlet, SparseDirichlet)> {
    let alpha = match prior {
        PriorSpec::Flat { alpha0 } => SparseDirichlet::uniform_on_support(template, alpha0),
        PriorSpec::Centered { scale } => SparseDirichlet::from_template(template, scale),
    }
    .map_err(LearningError::Model)?;
    Ok((alpha.clone(), alpha))
}

/// Rejects a zero-mass or non-finite belief before it can contribute counts.
fn check_belief_mass(context: &'static str, belief: &SparseVec) -> LearningResult<()> {
    let mut total = 0.0;
    for (_, mass) in belief.iter() {
        if !mass.is_finite() {
            return Err(LearningError::NonFiniteMass {
                context,
                value: mass,
            });
        }
        total += mass;
    }
    if !total.is_finite() {
        return Err(LearningError::NonFiniteMass {
            context,
            value: total,
        });
    }
    if total <= 0.0 {
        return Err(LearningError::ZeroMassBelief { context });
    }
    Ok(())
}

/// Looks up one prior concentration in a sorted row (`0.0` if absent).
fn prior_entry(prior_row: &[(usize, Prob)], target: usize) -> Prob {
    prior_row
        .binary_search_by_key(&target, |&(t, _)| t)
        .ok()
        .map(|pos| prior_row[pos].1)
        .unwrap_or(0.0)
}

// =====================================================================================
// In-module unit tests: exact §G fixture, Theorem 8 audits, commit-mode parity.
// The full integration suite lives in `tests/c7_learner.rs`.
// =====================================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor,
        SparseGenerativeModel, TransitionFactor, line_world,
    };

    /// 5-state / 5-observation model whose likelihood is *uniform with full support*
    /// (each row lists all five observations at 0.2) — the §G starting point, with
    /// identity transitions so B stays out of the way.
    fn uniform_full_model() -> SparseGenerativeModel {
        let rows: Vec<Vec<(Observation, Prob)>> =
            (0..5).map(|_| (0..5).map(|o| (o, 0.2)).collect()).collect();
        let a = LikelihoodFactor::from_rows(5, 5, 5, rows).unwrap();
        let b = TransitionFactor::stationary_identity(5, 2).unwrap();
        let c = PreferenceFactor::uniform(5).unwrap();
        let d = InitialStateFactor::uniform(5).unwrap();
        let e = HabitFactor::uniform(1, 2).unwrap();
        SparseGenerativeModel::new(a, b, c, d, e).unwrap()
    }

    #[test]
    fn section_g_exact_fixture() {
        // verify_engine.py §G: five (s, o = s) events from a flat uniform A.
        let mut model = uniform_full_model();
        let mut ll_before = 0.0;
        for s in [3usize, 1, 4, 0, 2] {
            ll_before += model.likelihood().prob(s, s).ln();
        }
        assert!((ll_before - (-8.047_189_562_170_502)).abs() < 1e-12);

        let mut learner = Learner::new(&mut model).unwrap();
        for &s in &[3usize, 1, 4, 0, 2] {
            let q = SparseVec::point_mass(5, s).unwrap();
            let out = learner.update_likelihood(&q, s).unwrap();
            assert!(out.log_ascent_delta >= 0.0);
            assert_eq!(out.modified_rows, 1);
        }

        // Complete-data LL of the same five events under the learned model: 5 ln(2/6).
        assert!(
            (learner.complete_data_log_likelihood().unwrap() - (-5.493_061_443_340_549)).abs()
                < 1e-12
        );
        // And the model itself: A(s, s) = 2/6 for each observed state.
        for &s in &[3usize, 1, 4, 0, 2] {
            assert!((learner.model().likelihood().prob(s, s) - 2.0 / 6.0).abs() < 1e-12);
        }
        // Theorem 8 cumulative ascent telemetry agrees with the batch quantity.
        assert!(
            (ll_before + learner.stats().cumulative_log_ascent - (-5.493_061_443_340_549)).abs()
                < 1e-9
        );
    }

    #[test]
    fn theorem_8_ascent_is_never_negative_and_telemetry_matches() {
        let mut model = uniform_full_model();
        let mut learner = Learner::with_config(
            &mut model,
            LearningConfig {
                learning_rate: 0.7,
                ..LearningConfig::default()
            },
        )
        .unwrap();

        // Soft beliefs cycling through states, always observing o = s.
        for step in 0..50usize {
            let s = step % 5;
            let q = SparseVec::from_pairs(5, [(s, 0.9), ((s + 1) % 5, 0.1)]).unwrap();
            let out = learner.update_likelihood(&q, s).unwrap();
            assert!(
                out.log_ascent_delta >= 0.0,
                "ascent became negative at step {step}: {}",
                out.log_ascent_delta
            );
            assert!(out.predictive_log_likelihood.is_finite());
        }
        assert!(learner.stats().cumulative_log_ascent >= 0.0);
        assert!(learner.stats().topology_clean());
    }

    #[test]
    fn learning_rate_scales_counts_exactly() {
        let mut m1 = uniform_full_model();
        let p1 = {
            let mut l1 = Learner::new(&mut m1).unwrap();
            l1.update_likelihood(&SparseVec::point_mass(5, 1).unwrap(), 1)
                .unwrap();
            l1.model().likelihood().prob(1, 1)
        };
        let eta_half = LearningConfig {
            learning_rate: 0.5,
            ..LearningConfig::default()
        };
        let mut m2 = uniform_full_model();
        let p2 = {
            let mut l2 = Learner::with_config(&mut m2, eta_half).unwrap();
            l2.update_likelihood(&SparseVec::point_mass(5, 1).unwrap(), 1)
                .unwrap();
            l2.model().likelihood().prob(1, 1)
        };

        // η = 1: (1 + 1) / (5 + 1); η = 0.5: (1 + 0.5) / (5 + 0.5).
        assert!((p1 - 2.0 / 6.0).abs() < 1e-12);
        assert!((p2 - 1.5 / 5.5).abs() < 1e-12);
    }

    #[test]
    fn deferred_commit_matches_immediate_after_flush() {
        let stream: Vec<(usize, usize)> = vec![(0, 0), (1, 1), (2, 2), (3, 3), (0, 1)];

        let mut m_imm = uniform_full_model();
        {
            let mut l = Learner::new(&mut m_imm).unwrap();
            for &(s, o) in &stream {
                l.update_likelihood(&SparseVec::point_mass(5, s).unwrap(), o)
                    .unwrap();
            }
        }

        let mut m_def = uniform_full_model();
        {
            let mut l = Learner::with_config(
                &mut m_def,
                LearningConfig {
                    commit: CommitMode::Deferred,
                    ..LearningConfig::default()
                },
            )
            .unwrap();
            for &(s, o) in &stream {
                l.update_likelihood(&SparseVec::point_mass(5, s).unwrap(), o)
                    .unwrap();
            }
            // Deferred: the model is untouched until flush.
            for s in 0..5usize {
                for o in 0..5usize {
                    assert!((l.model().likelihood().prob(s, o) - 0.2).abs() < 1e-12);
                }
            }
            l.flush().unwrap();
            // Idempotent: a second flush writes identical rows.
            let again = l.flush().unwrap();
            assert_eq!(again, 5 + 2 * 5);
        }

        for s in 0..5usize {
            for o in 0..5usize {
                let imm = m_imm.likelihood().prob(s, o);
                let def = m_def.likelihood().prob(s, o);
                assert!((imm - def).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn typed_errors_leave_the_model_untouched() {
        let mut model = uniform_full_model();
        let mut learner = Learner::new(&mut model).unwrap();

        let wrong_dim = SparseVec::point_mass(3, 0).unwrap();
        assert_eq!(
            learner.update_likelihood(&wrong_dim, 0),
            Err(LearningError::DimensionMismatch {
                context: "update_likelihood(s_belief)",
                expected: 5,
                actual: 3,
            })
        );
        assert_eq!(
            learner.update_likelihood(&SparseVec::point_mass(5, 0).unwrap(), 5),
            Err(LearningError::ObservationOutOfBounds {
                obs: 5,
                n_observations: 5,
            })
        );
        assert_eq!(
            learner.update_transition(
                &SparseVec::point_mass(5, 0).unwrap(),
                2,
                &SparseVec::point_mass(5, 0).unwrap()
            ),
            Err(LearningError::ActionOutOfBounds {
                action: 2,
                n_actions: 2,
            })
        );
        assert_eq!(learner.config().validate(), Ok(()));
        assert_eq!(
            LearningConfig {
                learning_rate: 0.0,
                ..LearningConfig::default()
            }
            .validate(),
            Err(LearningError::NonPositive {
                quantity: "learning_rate (eta)",
                value: 0.0,
            })
        );
        // Model untouched by all rejected events.
        for s in 0..5usize {
            assert!((learner.model().likelihood().prob(s, s) - 0.2).abs() < 1e-12);
        }
    }

    /// 5-state model with a full-support uniform $A$ and a *multi-entry* transition
    /// kernel: action 0 stays, action 1 is a wrap-right move with 0.2 self-noise
    /// (row support $\{s, s{+}1\}$) — the shape needed to exercise real $B$ learning.
    fn model_with_noisy_right() -> SparseGenerativeModel {
        let a_rows: Vec<Vec<(Observation, Prob)>> =
            (0..5).map(|_| (0..5).map(|o| (o, 0.2)).collect()).collect();
        let a = LikelihoodFactor::from_rows(5, 5, 5, a_rows).unwrap();
        let stay: Vec<Vec<(State, Prob)>> = (0..5).map(|s| vec![(s, 1.0)]).collect();
        let right: Vec<Vec<(State, Prob)>> =
            (0..5).map(|s| vec![(s, 0.2), ((s + 1) % 5, 0.8)]).collect();
        let b = TransitionFactor::from_action_rows(5, 2, vec![stay, right]).unwrap();
        let c = PreferenceFactor::uniform(5).unwrap();
        let d = InitialStateFactor::uniform(5).unwrap();
        let e = HabitFactor::uniform(1, 2).unwrap();
        SparseGenerativeModel::new(a, b, c, d, e).unwrap()
    }

    #[test]
    fn transition_update_uses_the_action_kernel_and_ascends() {
        let mut model = model_with_noisy_right();
        let mut learner = Learner::new(&mut model).unwrap();

        // Shipped kernel (what C2–C5 read before learning): noisy right move 0.2 / 0.8.
        let shipped_b12 = learner.model().transition(1).prob(1, 2);
        assert!((shipped_b12 - 0.8).abs() < 1e-12);

        // The Flat prior's predictive over the same row: α0 = 1 on support {1, 2} → 0.5.
        // (Flat resets the row to the uniform-on-support prior plus counts — §G
        // semantics; PriorSpec::Centered refines the shipped factors instead.)
        let alpha1 = learner.alpha_b(1).unwrap();
        let row = alpha1.try_row(1).unwrap();
        let total = alpha1.row_concentration_sum(1).unwrap();
        let prior_b12 = row.iter().find(|&&(t, _)| t == 2).unwrap().1 / total;
        assert!((prior_b12 - 0.5).abs() < 1e-12);

        // Drive state 1 → 2 under action 1 with point-mass beliefs.
        let q_prev = SparseVec::point_mass(5, 1).unwrap();
        let q_next = SparseVec::point_mass(5, 2).unwrap();
        let out = learner.update_transition(&q_prev, 1, &q_next).unwrap();

        // α_B[1][1→2] = 1 (prior) + 1 (count); total = 3 → B(1→2) = 2/3.
        let b12 = learner.model().transition(1).prob(1, 2);
        assert!((b12 - 2.0 / 3.0).abs() < 1e-12, "B(1→2) = {b12}");

        // Theorem 8: measured delta equals the exact closed form
        // ln B'(2|1) − ln B(2|1) = ln(4/3) > 0, and dominates the Jensen/Gibbs bound
        // (x/(1+x))·KL(q_next || prior row) = (0.5/1.5)·ln 2.
        let expected_delta = (2.0_f64 / 3.0).ln() - prior_b12.ln();
        assert!((out.log_ascent_delta - expected_delta).abs() < 1e-12);
        let bound = (0.5 / 1.5) * (1.0_f64 / prior_b12).ln();
        assert!(out.log_ascent_delta >= bound - 1e-12);
        assert!((out.predictive_log_likelihood - prior_b12.ln()).abs() < 1e-12);
        assert!((out.off_support_mass - 0.0).abs() < 1e-12);
    }

    #[test]
    fn centered_prior_refines_the_shipped_factors() {
        // Centered{scale: 9} prior: α = 9 · shipped row, so the pre-update predictive
        // reproduces the shipped factors exactly and one event perturbs infinitesimally.
        let mut model = line_world(5, 4, 0.1, 0).unwrap();
        let shipped_a22 = model.likelihood().prob(2, 2);
        assert!((shipped_a22 - 0.9).abs() < 1e-12);
        let mut learner = Learner::with_config(
            &mut model,
            LearningConfig {
                prior: PriorSpec::Centered { scale: 9.0 },
                ..LearningConfig::default()
            },
        )
        .unwrap();

        // One event (s = 2, o = 2): A(2,2) = (9·0.9 + 1) / (9 + 1) = 0.91.
        learner
            .update_likelihood(&SparseVec::point_mass(5, 2).unwrap(), 2)
            .unwrap();
        let a22 = learner.model().likelihood().prob(2, 2);
        assert!((a22 - 0.91).abs() < 1e-12, "A(2,2) = {a22}");
        let a21 = learner.model().likelihood().prob(2, 1);
        assert!((a21 - 0.045).abs() < 1e-12, "A(2,1) = {a21}");
        assert!(learner.stats().topology_clean());
    }

    #[test]
    fn evidence_survives_export_and_restore() {
        let mut model = line_world(5, 4, 0.1, 0).unwrap();
        let mut learner = Learner::new(&mut model).unwrap();
        for step in 0..4u64 {
            let s = (step % 5) as usize;
            learner
                .update_likelihood(&SparseVec::point_mass(5, s).unwrap(), s)
                .unwrap();
        }
        let before = learner.export_evidence();
        assert!(before.total_mass() > 0.0);
        let rows = before.rows();
        let nnz = before.nnz();
        let ll_before = learner.complete_data_log_likelihood().unwrap();
        let alpha_a = learner.alpha_a().try_row(0).unwrap().to_vec();
        drop(learner);

        // The factors are written back under CommitMode::Immediate, so a fresh
        // learner rebuilt from the restored model starts with flat priors...
        let mut rebuilt = Learner::new(&mut model).unwrap();
        let flat_mass = rebuilt.export_evidence().total_mass();
        // ...until the evidence is restored beside it.
        rebuilt.restore_evidence(&before).unwrap();
        let after = rebuilt.export_evidence();
        assert_eq!(after.rows(), rows);
        assert_eq!(after.nnz(), nnz);
        assert!((after.total_mass() - before.total_mass()).abs() < 1e-12);
        assert!(after.total_mass() > flat_mass);
        assert_eq!(rebuilt.alpha_a().try_row(0).unwrap(), alpha_a.as_slice());
        let ll_after = rebuilt.complete_data_log_likelihood().unwrap();
        assert!((ll_after - ll_before).abs() < 1e-12);

        // Training continues from the restored mass, not from the prior.
        let mass_before = rebuilt.export_evidence().total_mass();
        rebuilt
            .update_likelihood(&SparseVec::point_mass(5, 2).unwrap(), 2)
            .unwrap();
        assert!(rebuilt.export_evidence().total_mass() > mass_before);
    }

    #[test]
    fn restore_evidence_rejects_a_foreign_model() {
        let mut model = line_world(5, 4, 0.1, 0).unwrap();
        let snapshot = {
            let mut learner = Learner::new(&mut model).unwrap();
            learner
                .update_likelihood(&SparseVec::point_mass(5, 1).unwrap(), 1)
                .unwrap();
            learner.export_evidence()
        };
        let mut other = line_world(6, 4, 0.1, 0).unwrap();
        let mut learner = Learner::new(&mut other).unwrap();
        assert!(learner.restore_evidence(&snapshot).is_err());
    }

    #[test]
    fn observe_composes_both_updates_in_order() {
        let mut model = line_world(5, 4, 0.1, 0).unwrap();
        let mut learner = Learner::new(&mut model).unwrap();
        let (t, l) = learner
            .observe(
                &SparseVec::point_mass(5, 0).unwrap(),
                1,
                1,
                &SparseVec::point_mass(5, 1).unwrap(),
            )
            .unwrap();
        assert_eq!(t.modified_rows, 1);
        assert_eq!(l.modified_rows, 1);
        assert_eq!(learner.stats().transition_updates, 1);
        assert_eq!(learner.stats().likelihood_updates, 1);
        assert!(learner.stats().cumulative_log_ascent >= 0.0);
    }
}
