//! **C8 `CandidateGenerator`** — bounded beam search over policies (caps $|\Pi|$).
//!
//! Produces the candidate policy set $\Pi$ of Algorithm 1 step 2 (`paper.md` §11,
//! `CANDIDATES: Π <- BeamSearch(K, H; M)`) with the hard guarantee $|\Pi| \le K$, by
//! retaining the top-$K$ action prefixes by partial expected free energy at every depth
//! (`ENGINEERING.md` §3 C8, `paper.md` §10). This is what keeps a decision cycle
//! $\mathcal{O}(n)$ (**Theorem 9**) instead of enumerating all $N_U^H$ action sequences.
//!
//! # Beam recursion
//!
//! With root belief $q_0$ and beam width $K$:
//!
//! $$
//! \mathcal{B}_0 = \{\varnothing\},\qquad
//! \mathcal{C}_\tau = \{\, p \Vert u : p \in \mathcal{B}_{\tau-1},\ u \in \mathcal{U} \,\},\qquad
//! \mathcal{B}_\tau = \operatorname{top}_K\big(\mathcal{C}_\tau;\ S\big),\qquad
//! \Pi = \mathcal{B}_H .
//! $$
//!
//! The ranking score of a prefix $a_{1:\tau}$ is
//!
//! - [`ScoreMode::ExpectedFreeEnergy`] (canonical, `paper.md` §10): the partial objective
//!   $S = g(a_{1:\tau}) = \sum_{\tau' \le \tau} \lambda^{\tau'-1}\big(w_r\,
//!   \mathrm{risk}_{\tau'} + w_a\,\mathrm{ambiguity}_{\tau'}\big)$ — Eq. (3) truncated at
//!   $\tau$ (with the default [`EfeOptions::exact`], exactly the paper's $G$);
//! - [`ScoreMode::Gibbs`] (disciplined addition): the C5 Gibbs energy
//!   $S = \gamma\, g(a_{1:\tau}) - \sum_{\tau' \le \tau} \ln p_U(a_{\tau'})$, i.e. the negative
//!   unnormalised log-posterior of Eq. (5) under the factorised habit prior C5 uses for
//!   beam-searched policies, so the beam retains the policies C5 would weight most.
//!
//! Each child is produced by one C3 transition ([`RolloutCursor`]) plus one C4 step
//! ([`EfeEvaluator::extend`] → [`EfeAccumulator`]); no prefix is ever recomputed and no model,
//! roll-out or EFE mathematics is re-implemented here. The final layer's accumulators are
//! full C4 evaluations, so the generator also returns the [`EfeBatch`] of $\Pi$ bit-identical
//! to [`EfeEvaluator::evaluate_policy`] — C9 need not re-evaluate the candidates.
//!
//! # Cost (Theorem 9)
//!
//! At most $K$ parents per layer, $N_U$ children each, one $\mathcal{O}(N_S d)$ extension per
//! child: $\mathcal{O}(K N_U H N_S d)$ time — $\mathcal{O}(K H N_S d) = \mathcal{O}(n)$ with
//! $K, H, d, N_U$ design constants (`ENGINEERING.md` §3 C8) — and
//! $\mathcal{O}(K N_U N_S)$ working space. $|\mathcal{B}_\tau| \le K$ for every $\tau$.
//!
//! # Closing the `paper.md` §10 caveat: the Beam Optimality Certificate
//!
//! `ENGINEERING.md` §3 C8 records that beam search is *bounded* but its optimality is not
//! proven. Beam search is a heuristic and cannot be optimal in general; what *can* be proven,
//! and what this component ships, is an exact a-posteriori certificate and an always-valid
//! suboptimality bound.
//!
//! **Theorem (Prefix Monotonicity).** *For every prefix $p$ and every completion
//! $\pi \succ p$, $S(\pi) \ge S(p)$.* *Proof.* By Theorem 4, $\mathrm{risk}_\tau \ge 0$ and
//! $\mathrm{ambiguity}_\tau \ge 0$ termwise; the weights $\lambda^{\tau-1}, w_r, w_a, \gamma$
//! are non-negative and $-\ln p_U(u) \ge 0$; so every appended step adds a non-negative
//! amount to $S$. ∎
//!
//! **Theorem (Beam Optimality Certificate).** *Let $\pi_b$ be the best retained policy,
//! $\varepsilon_b$ its certified evaluation error (zero for exact roll-outs), and
//! $L = \min_{p \in \mathcal{D}} (\underline S(p))$ the minimum certified lower score over the
//! set $\mathcal{D}$ of discarded prefixes ($L = +\infty$ if none). Then (i) if
//! $S(\pi_b) + \varepsilon_b \le L$, $\pi_b$ is a global minimiser of $S$ over
//! $\mathcal{U}^H$; (ii) always,
//! $S(\pi_b) - S^* \le \max(\varepsilon_b,\ S(\pi_b) - L,\ 0)$.*
//! *Proof.* Every $\pi \in \mathcal{U}^H$ is either retained (so $S(\pi) \ge S(\pi_b) -
//! \varepsilon_b$ up to evaluation error) or extends some discarded prefix $p$ (pruned at the
//! first depth it left the beam), whence $S(\pi) \ge \underline S(p) \ge L$ by prefix
//! monotonicity. Prefixes removed by exact belief-equivalence merging (below) are dominated
//! by a surviving prefix and covered by induction. Hence $S^* \ge \min(S(\pi_b) -
//! \varepsilon_b, L)$, which gives (i) and (ii). ∎
//!
//! The certificate is reported on every call ([`OptimalityCertificate`]). With
//! [`BeamConfig::with_refine_budget`] the generator additionally runs a budgeted best-first
//! **branch-and-bound** over the discarded frontier: nodes are expanded in increasing lower
//! bound until the incumbent is proven optimal ($\min \underline S \ge S(\pi_b) +
//! \varepsilon_b$) or the budget is spent, improving $\Pi$ while keeping $|\Pi| \le K$ and the
//! cost bounded by the budget.
//!
//! # Production features
//!
//! - **Deterministic ranking.** Total order: score (IEEE total order), then lexicographic
//!   action sequence. Output is identical for every thread count.
//! - **First-action quota** ([`BeamConfig::with_first_action_quota`]): reserves the best
//!   `quota` prefixes of every first action so C5's action marginal $p(a)$ always sees every
//!   available first move; requires $\text{quota}\cdot N_U \le K$, preserving $|\Pi| \le K$.
//! - **Exact belief-equivalence merging** ([`BeamConfig::with_merge_equivalent`]): two exact
//!   prefixes at the same depth with bit-identical marginals have identical futures, so the
//!   higher-score one is dominated and dropped — a recombination step that frees beam slots
//!   for genuinely different futures without losing optimality.
//! - **Receding-horizon warm start** ([`shift_policies`],
//!   [`CandidateGenerator::generate_seeded`]): last cycle's plans, shifted by one step, compete
//!   in the final selection; the best returned score never exceeds the best seed's.
//! - **Scoped multi-threaded expansion** ([`CandidateGenerator::generate_parallel`]).
//! - Exhaustive typed errors ([`CandidateError`]); never a silent `NaN`.
//!
//! # Example
//!
//! ```
//! use active_inference::candidates::{candidates, BeamConfig, CandidateGenerator};
//! use active_inference::model::{line_world, GenerativeModel};
//!
//! let model = line_world(8, 3, 0.15, 0).unwrap();
//! let q0 = model.initial();
//!
//! // Literal ENGINEERING.md §3 interface: |Π| <= K policies of length H.
//! let pi = candidates(&model, &q0, 3, 8).unwrap();
//! assert!(pi.len() <= 8);
//! assert!(pi.iter().all(|p| p.horizon() == 3));
//!
//! // Full report: C4 evaluations, certificate, work accounting.
//! let config = BeamConfig::new(3, 4).unwrap().with_refine_budget(64);
//! let set = CandidateGenerator::new(&model, config).unwrap().generate(&q0).unwrap();
//! assert_eq!(set.policies[0].steps(), &[1, 1, 1]); // walk right, towards the goal
//! assert!(set.certificate.certified);
//! assert_eq!(set.g_values().len(), set.len());
//! ```

use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::thread;

use crate::efe::{
    EfeAccumulator, EfeBatch, EfeBatchStats, EfeError, EfeEvaluator, EfeOptions, PolicyEfe,
};
use crate::model::{Action, GenerativeModel, ModelError, Policy, Prob, SparseVec};
use crate::predict::RolloutCursor;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Exhaustive algebraic error type for **C8 `CandidateGenerator`**.
///
/// Wraps every C1 substrate failure ([`ModelError`]) and C3/C4 roll-out / evaluation failure
/// ([`EfeError`]); validation happens before any search work.
#[derive(Clone, Debug)]
pub enum CandidateError {
    /// The planning horizon $H$ is zero (a policy has $H \ge 1$ steps).
    ZeroHorizon,
    /// The beam width $K$ is zero (the candidate set must be non-empty).
    ZeroBeam,
    /// The model has no actions ($N_U = 0$), so no policy exists.
    NoActions,
    /// A configuration value is outside its valid domain.
    InvalidOption {
        /// Option name.
        name: &'static str,
        /// Offending value.
        value: Prob,
    },
    /// The first-action quota cannot be honoured within the beam: $\text{quota}\cdot N_U > K$.
    QuotaInfeasible {
        /// Requested per-first-action quota.
        quota: usize,
        /// Action cardinality $N_U$.
        n_actions: usize,
        /// Beam width $K$.
        beam: usize,
    },
    /// A warm-start seed policy does not have the configured horizon.
    SeedHorizonMismatch {
        /// Index of the seed in the provided slice.
        index: usize,
        /// Configured horizon $H$.
        expected: usize,
        /// Seed horizon.
        actual: usize,
    },
    /// A C1 generative-model substrate error (e.g. an out-of-range action in a seed).
    Model(ModelError),
    /// A C3 roll-out / C4 evaluation error (e.g. a belief of the wrong dimension).
    Efe(EfeError),
}

/// Result alias for **C8 `CandidateGenerator`**.
pub type CandidateResult<T> = Result<T, CandidateError>;

impl fmt::Display for CandidateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroHorizon => write!(f, "candidate generation requires a horizon H >= 1"),
            Self::ZeroBeam => write!(f, "candidate generation requires a beam width K >= 1"),
            Self::NoActions => write!(f, "the generative model has no actions (N_U = 0)"),
            Self::InvalidOption { name, value } => {
                write!(f, "invalid candidate-generator option `{name}` = {value}")
            }
            Self::QuotaInfeasible {
                quota,
                n_actions,
                beam,
            } => write!(
                f,
                "first-action quota {quota} x {n_actions} actions exceeds beam width {beam}"
            ),
            Self::SeedHorizonMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "warm-start seed {index} has horizon {actual}, expected {expected}"
            ),
            Self::Model(e) => write!(f, "generative model error: {e}"),
            Self::Efe(e) => write!(f, "expected free energy error: {e}"),
        }
    }
}

impl Error for CandidateError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(e) => Some(e),
            Self::Efe(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ModelError> for CandidateError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

impl From<EfeError> for CandidateError {
    fn from(e: EfeError) -> Self {
        Self::Efe(e)
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Ranking score used to retain the top-$K$ prefixes at each depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScoreMode {
    /// Partial expected free energy $g$ (`paper.md` §10; canonical).
    ExpectedFreeEnergy,
    /// C5 Gibbs energy $\gamma\, g - \sum_\tau \ln p_U(a_\tau)$ (Eq. (5) with the factorised
    /// habit prior); `gamma` is the policy precision, $0 < \gamma < \infty$.
    Gibbs {
        /// Policy precision $\gamma$.
        gamma: Prob,
    },
}

impl ScoreMode {
    #[inline]
    fn scorer(self) -> Scorer {
        match self {
            Self::ExpectedFreeEnergy => Scorer {
                gamma: 1.0,
                habit_weight: 0.0,
            },
            Self::Gibbs { gamma } => Scorer {
                gamma,
                habit_weight: 1.0,
            },
        }
    }
}

/// Configuration of the beam search. Fields are private so every instance is valid by
/// construction; the action-dependent quota check happens in [`CandidateGenerator::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamConfig {
    horizon: usize,
    beam: usize,
    efe: EfeOptions,
    score: ScoreMode,
    first_action_quota: usize,
    merge_equivalent: bool,
    refine_budget: usize,
    threads: usize,
}

impl BeamConfig {
    /// Canonical configuration (`paper.md` §10): horizon $H$, beam width $K$, exact Eq. (3)
    /// objective ([`EfeOptions::exact`]), [`ScoreMode::ExpectedFreeEnergy`], no quota, no
    /// merging, no refinement, single-threaded.
    ///
    /// # Errors
    ///
    /// [`CandidateError::ZeroHorizon`] / [`CandidateError::ZeroBeam`].
    pub fn new(horizon: usize, beam: usize) -> CandidateResult<Self> {
        if horizon == 0 {
            return Err(CandidateError::ZeroHorizon);
        }
        if beam == 0 {
            return Err(CandidateError::ZeroBeam);
        }
        Ok(Self {
            horizon,
            beam,
            efe: EfeOptions::exact(),
            score: ScoreMode::ExpectedFreeEnergy,
            first_action_quota: 0,
            merge_equivalent: false,
            refine_budget: 0,
            threads: 1,
        })
    }

    /// Sets the C4 evaluation options (discount, weights, certified roll-out pruning).
    #[must_use]
    pub fn with_efe_options(mut self, options: EfeOptions) -> Self {
        self.efe = options;
        self
    }

    /// Sets the ranking score.
    ///
    /// # Errors
    ///
    /// [`CandidateError::InvalidOption`] unless a Gibbs precision is finite and positive.
    pub fn with_score_mode(mut self, score: ScoreMode) -> CandidateResult<Self> {
        if let ScoreMode::Gibbs { gamma } = score {
            if !gamma.is_finite() || gamma <= 0.0 {
                return Err(CandidateError::InvalidOption {
                    name: "gamma",
                    value: gamma,
                });
            }
        }
        self.score = score;
        Ok(self)
    }

    /// Reserves the best `quota` prefixes of each first action at every depth (`0` disables).
    /// Feasibility ($\text{quota}\cdot N_U \le K$) is checked by [`CandidateGenerator::new`].
    #[must_use]
    pub fn with_first_action_quota(mut self, quota: usize) -> Self {
        self.first_action_quota = quota;
        self
    }

    /// Enables exact belief-equivalence dominance merging.
    #[must_use]
    pub fn with_merge_equivalent(mut self, merge: bool) -> Self {
        self.merge_equivalent = merge;
        self
    }

    /// Sets the branch-and-bound refinement budget (child evaluations; `0` disables).
    #[must_use]
    pub fn with_refine_budget(mut self, budget: usize) -> Self {
        self.refine_budget = budget;
        self
    }

    /// Sets the worker-thread count for [`CandidateGenerator::generate_parallel`]
    /// (`0` = available parallelism).
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Planning horizon $H$.
    #[inline]
    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Beam width $K$ (the cap on $|\Pi|$).
    #[inline]
    pub fn beam(&self) -> usize {
        self.beam
    }

    /// C4 evaluation options.
    #[inline]
    pub fn efe_options(&self) -> &EfeOptions {
        &self.efe
    }

    /// Ranking score.
    #[inline]
    pub fn score_mode(&self) -> ScoreMode {
        self.score
    }

    /// Per-first-action quota.
    #[inline]
    pub fn first_action_quota(&self) -> usize {
        self.first_action_quota
    }

    /// Whether exact belief-equivalence merging is enabled.
    #[inline]
    pub fn merge_equivalent(&self) -> bool {
        self.merge_equivalent
    }

    /// Branch-and-bound refinement budget.
    #[inline]
    pub fn refine_budget(&self) -> usize {
        self.refine_budget
    }

    /// Configured worker-thread count (`0` = available parallelism).
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    fn resolved_threads(&self) -> usize {
        if self.threads == 0 {
            thread::available_parallelism().map_or(1, usize::from)
        } else {
            self.threads
        }
    }
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

/// Beam Optimality Certificate (module docs): an exact a-posteriori proof of global
/// optimality when it holds, and an always-valid suboptimality bound. All values are in score
/// units (equal to $G$ units under [`ScoreMode::ExpectedFreeEnergy`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimalityCertificate {
    /// Score $S(\pi_b)$ of the best returned policy.
    pub best_score: Prob,
    /// Certified upper score $S(\pi_b) + \varepsilon_b$.
    pub best_upper: Prob,
    /// Minimum certified lower score $L$ over every discarded prefix ($+\infty$ if none).
    pub frontier_lower_bound: Prob,
    /// Whether $\pi_b$ is proven to be a global minimiser over $\mathcal{U}^H$.
    pub certified: bool,
    /// Upper bound on $S(\pi_b) - S^*$: $\max(\varepsilon_b, S(\pi_b) - L, 0)$.
    pub suboptimality_bound: Prob,
    /// Whether nothing was discarded or merged, i.e. $\Pi = \mathcal{U}^H$.
    pub exhaustive: bool,
}

/// Work accounting of one generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BeamStats {
    /// Horizon reached (always $H$ on success).
    pub depth: usize,
    /// Prefixes expanded during the beam phase.
    pub expansions: usize,
    /// Children evaluated (C3 transition + C4 step) during the beam phase.
    pub children_evaluated: usize,
    /// Prefixes discarded by the top-$K$ cut.
    pub pruned: usize,
    /// Prefixes removed by exact belief-equivalence merging.
    pub merged: usize,
    /// Largest beam layer width (always $\le K$).
    pub max_layer_width: usize,
    /// Warm-start seeds evaluated.
    pub seeds_evaluated: usize,
    /// Children evaluated by branch-and-bound refinement.
    pub refine_evaluations: usize,
    /// Complete policies discovered by refinement.
    pub refine_completions: usize,
    /// Size of the exhaustive policy space $N_U^H$ (`None` on overflow).
    pub naive_policy_count: Option<u128>,
    /// Worker threads used for expansion.
    pub threads: usize,
}

impl BeamStats {
    /// Total (transition + EFE) steps evaluated across all phases, including the
    /// horizon steps of every evaluated warm-start seed.
    pub fn total_evaluations(&self) -> usize {
        self.children_evaluated + self.refine_evaluations
    }

    /// Kernel steps of this generation counted for the Theorem 9 work bound:
    /// children + refinement children + `seeds_evaluated × horizon` (`paper.md` §10).
    pub fn kernel_steps(&self, horizon: usize) -> u64 {
        (self.children_evaluated + self.refine_evaluations) as u64
            + self.seeds_evaluated as u64 * horizon as u64
    }

    /// Upper bound on the structural entry visits of every C3 transition + C4 EFE step
    /// this generation performed ([`crate::work::child_step_bound`] ×
    /// [`Self::kernel_steps`]) — the C8 contribution to the Theorem 9 per-cycle bound
    /// (`paper.md` §10, §H).
    pub fn kernel_entries_upper(
        &self,
        footprint: &crate::model::ModelFootprint,
        horizon: usize,
    ) -> u64 {
        self.kernel_steps(horizon)
            .saturating_mul(crate::work::child_step_bound(footprint))
    }
}

/// The candidate set $\Pi$ (`|Π| ≤ K`) with everything downstream components consume.
///
/// All vectors are aligned and sorted by ascending score (ties: lexicographic actions).
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateSet {
    /// The candidate policies $\Pi$.
    pub policies: Vec<Policy>,
    /// C4 evaluations of $\Pi$ (same order), bit-identical to
    /// [`EfeEvaluator::evaluate_policy`] — feed `g_values()` to C5/C6 directly.
    pub evaluations: EfeBatch,
    /// Factorised habit logits $\ln p(\pi) = \sum_\tau \ln p_U(a_\tau)$ (identical to
    /// [`crate::select::PolicySelector::habits`]).
    pub habit_logits: Vec<Prob>,
    /// Ranking scores $S(\pi)$.
    pub scores: Vec<Prob>,
    /// Beam Optimality Certificate.
    pub certificate: OptimalityCertificate,
    /// Work accounting.
    pub stats: BeamStats,
}

impl CandidateSet {
    /// Number of candidates $|\Pi|$.
    #[inline]
    pub fn len(&self) -> usize {
        self.policies.len()
    }

    /// Whether the set is empty (never true for a successful generation).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.policies.is_empty()
    }

    /// The objective vector $G(\pi)$ over $\Pi$ (C5/C6 input).
    pub fn g_values(&self) -> Vec<Prob> {
        self.evaluations.g_values()
    }

    /// The best (lowest-score) policy.
    pub fn best(&self) -> Option<&Policy> {
        self.policies.first()
    }

    /// The C4 evaluation of the best policy.
    pub fn best_evaluation(&self) -> Option<&PolicyEfe> {
        self.evaluations.evaluations.first()
    }

    /// Distinct first actions present in $\Pi$, ascending.
    pub fn first_actions(&self) -> Vec<Action> {
        let mut firsts: Vec<Action> = self.policies.iter().map(|p| p.steps()[0]).collect();
        firsts.sort_unstable();
        firsts.dedup();
        firsts
    }

    /// Consumes the set, returning the policies.
    pub fn into_policies(self) -> Vec<Policy> {
        self.policies
    }
}

// ---------------------------------------------------------------------------
// Search internals
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Scorer {
    gamma: Prob,
    habit_weight: Prob,
}

/// A beam node: C3 roll-out state, C4 partial evaluation, habit log-probability and scores.
#[derive(Clone, Debug)]
struct Node {
    cursor: RolloutCursor,
    acc: EfeAccumulator,
    habit: Prob,
    score: Prob,
    lower: Prob,
    upper: Prob,
}

impl Node {
    fn root(cursor: RolloutCursor) -> Self {
        Self {
            cursor,
            acc: EfeAccumulator::new(),
            habit: 0.0,
            score: 0.0,
            lower: 0.0,
            upper: 0.0,
        }
    }

    fn scored(cursor: RolloutCursor, acc: EfeAccumulator, habit: Prob, s: Scorer) -> Self {
        let g = acc.g();
        let err = acc.error_bound();
        let habit_cost = if s.habit_weight == 0.0 {
            0.0
        } else {
            -s.habit_weight * habit
        };
        Self {
            score: s.gamma * g + habit_cost,
            lower: s.gamma * (g - err).max(0.0) + habit_cost,
            upper: s.gamma * (g + err) + habit_cost,
            cursor,
            acc,
            habit,
        }
    }

    #[inline]
    fn actions(&self) -> &[Action] {
        self.cursor.actions()
    }

    #[inline]
    fn is_exact(&self) -> bool {
        self.acc.error_bound() == 0.0 && self.cursor.certified_tv_bound() == 0.0
    }
}

/// Deterministic total order: score, then lexicographic actions.
fn rank(a: &Node, b: &Node) -> Ordering {
    a.score
        .total_cmp(&b.score)
        .then_with(|| a.actions().cmp(b.actions()))
}

/// Min-heap entry for branch-and-bound (ordered by lower bound, then actions).
struct Frontier(Node);

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Frontier {}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed: BinaryHeap is a max-heap, we pop the smallest lower bound first.
        other
            .0
            .lower
            .total_cmp(&self.0.lower)
            .then_with(|| other.0.actions().cmp(self.0.actions()))
    }
}

fn belief_hash(q: &SparseVec) -> u64 {
    let mut h = DefaultHasher::new();
    q.support().hash(&mut h);
    for m in q.mass() {
        m.to_bits().hash(&mut h);
    }
    h.finish()
}

fn same_belief(a: &SparseVec, b: &SparseVec) -> bool {
    a.support() == b.support()
        && a.mass().len() == b.mass().len()
        && a.mass()
            .iter()
            .zip(b.mass())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Expands every parent by every action with one evaluator (input order preserved).
fn expand_sequential<M: GenerativeModel + ?Sized>(
    evaluator: &mut EfeEvaluator<'_, M>,
    parents: &[Node],
    habits: &[Prob],
    scorer: Scorer,
) -> CandidateResult<Vec<Node>> {
    let mut out = Vec::with_capacity(parents.len() * habits.len());
    for parent in parents {
        for (u, &h) in habits.iter().enumerate() {
            let (cursor, acc) = evaluator.extend(&parent.cursor, &parent.acc, u)?;
            out.push(Node::scored(cursor, acc, parent.habit + h, scorer));
        }
    }
    Ok(out)
}

/// Scoped multi-threaded expansion; output order equals the sequential order.
fn expand_parallel<M: GenerativeModel + Sync + ?Sized>(
    model: &M,
    options: EfeOptions,
    parents: &[Node],
    habits: &[Prob],
    scorer: Scorer,
    threads: usize,
) -> CandidateResult<Vec<Node>> {
    let chunk = parents.len().div_ceil(threads.max(1)).max(1);
    let results: Vec<CandidateResult<Vec<Node>>> = thread::scope(|scope| {
        let handles: Vec<_> = parents
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut evaluator = EfeEvaluator::new(model, options)?;
                    expand_sequential(&mut evaluator, part, habits, scorer)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    let mut out = Vec::with_capacity(parents.len() * habits.len());
    for r in results {
        out.extend(r?);
    }
    Ok(out)
}

/// Outcome of one top-$K$ cut.
struct Cut {
    kept: Vec<Node>,
    discarded: Vec<Node>,
    merged: usize,
}

/// Top-$K$ selection with optional exact merging and first-action quota.
fn cut(mut children: Vec<Node>, beam: usize, quota: usize, merge: bool, n_actions: usize) -> Cut {
    children.sort_by(rank);
    let mut merged = 0;
    let survivors = if merge {
        let mut index: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut survivors: Vec<Node> = Vec::with_capacity(children.len());
        for node in children {
            let exact = node.is_exact();
            let key = belief_hash(node.cursor.belief());
            let dominated = exact
                && index.get(&key).is_some_and(|ids| {
                    ids.iter().any(|&i| {
                        survivors[i].is_exact()
                            && same_belief(survivors[i].cursor.belief(), node.cursor.belief())
                    })
                });
            if dominated {
                merged += 1;
            } else {
                index.entry(key).or_default().push(survivors.len());
                survivors.push(node);
            }
        }
        survivors
    } else {
        children
    };

    if survivors.len() <= beam {
        return Cut {
            kept: survivors,
            discarded: Vec::new(),
            merged,
        };
    }

    let mut take = vec![false; survivors.len()];
    let mut taken = 0;
    if quota > 0 {
        let mut per_action = vec![0usize; n_actions];
        for (i, node) in survivors.iter().enumerate() {
            let a = node.actions()[0];
            if per_action[a] < quota {
                per_action[a] += 1;
                take[i] = true;
                taken += 1;
            }
        }
    }
    for flag in take.iter_mut() {
        if taken >= beam {
            break;
        }
        if !*flag {
            *flag = true;
            taken += 1;
        }
    }
    let mut kept = Vec::with_capacity(beam);
    let mut discarded = Vec::with_capacity(survivors.len() - beam);
    for (node, keep) in survivors.into_iter().zip(take) {
        if keep {
            kept.push(node);
        } else {
            discarded.push(node);
        }
    }
    Cut {
        kept,
        discarded,
        merged,
    }
}

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------

/// Reusable **C8** runtime object bound to a generative model.
///
/// Construction validates the configuration against the model and caches the C4 evaluator
/// constants ($\mathcal{O}(N_S + N_O)$ once); every [`generate`](Self::generate) call then
/// costs $\mathcal{O}(K N_U H N_S d)$ plus the optional refinement budget.
#[derive(Debug)]
pub struct CandidateGenerator<'m, M: GenerativeModel + ?Sized> {
    model: &'m M,
    config: BeamConfig,
    evaluator: EfeEvaluator<'m, M>,
    habits: Vec<Prob>,
    scorer: Scorer,
}

impl<'m, M: GenerativeModel + ?Sized> CandidateGenerator<'m, M> {
    /// Binds a generator to `model` under `config`.
    ///
    /// # Errors
    ///
    /// [`CandidateError::NoActions`] if $N_U = 0$; [`CandidateError::QuotaInfeasible`] if
    /// $\text{quota}\cdot N_U > K$; [`CandidateError::InvalidOption`] for a non-finite or
    /// positive per-action log-habit; [`CandidateError::Efe`] for a corrupt model.
    pub fn new(model: &'m M, config: BeamConfig) -> CandidateResult<Self> {
        let n_actions = model.n_actions();
        if n_actions == 0 {
            return Err(CandidateError::NoActions);
        }
        let quota = config.first_action_quota;
        if quota > 0
            && quota
                .checked_mul(n_actions)
                .is_none_or(|need| need > config.beam)
        {
            return Err(CandidateError::QuotaInfeasible {
                quota,
                n_actions,
                beam: config.beam,
            });
        }
        let habits = model.action_habit_log_probs().to_vec();
        if habits.len() != n_actions {
            return Err(CandidateError::InvalidOption {
                name: "action_habit_log_probs.len",
                value: habits.len() as Prob,
            });
        }
        if let Some(&bad) = habits.iter().find(|h| h.is_nan() || **h > 0.0) {
            return Err(CandidateError::InvalidOption {
                name: "action_habit_log_prob",
                value: bad,
            });
        }
        let evaluator = EfeEvaluator::new(model, config.efe)?;
        Ok(Self {
            model,
            config,
            evaluator,
            habits,
            scorer: config.score.scorer(),
        })
    }

    /// The bound model.
    #[inline]
    pub fn model(&self) -> &'m M {
        self.model
    }

    /// The configuration.
    #[inline]
    pub fn config(&self) -> &BeamConfig {
        &self.config
    }

    /// Generates $\Pi$ from belief `q0` (single-threaded).
    ///
    /// # Errors
    ///
    /// [`CandidateError::Efe`] if `q0` is not a belief over the model's states or an
    /// evaluation fails.
    pub fn generate(&mut self, q0: &SparseVec) -> CandidateResult<CandidateSet> {
        self.generate_seeded(q0, &[])
    }

    /// Generates $\Pi$ from `q0` with warm-start `seeds` (e.g. [`shift_policies`] of the
    /// previous cycle) competing in the final selection. The best returned score is never
    /// worse than the best seed's.
    ///
    /// # Errors
    ///
    /// As [`Self::generate`], plus [`CandidateError::SeedHorizonMismatch`] /
    /// [`CandidateError::Model`] for an invalid seed.
    pub fn generate_seeded(
        &mut self,
        q0: &SparseVec,
        seeds: &[Policy],
    ) -> CandidateResult<CandidateSet> {
        let habits = self.habits.clone();
        let scorer = self.scorer;
        self.run(q0, seeds, 1, |evaluator, parents| {
            expand_sequential(evaluator, parents, &habits, scorer)
        })
    }

    fn validate_seeds(&self, seeds: &[Policy]) -> CandidateResult<()> {
        for (index, seed) in seeds.iter().enumerate() {
            if seed.horizon() != self.config.horizon {
                return Err(CandidateError::SeedHorizonMismatch {
                    index,
                    expected: self.config.horizon,
                    actual: seed.horizon(),
                });
            }
            seed.validate(self.model.n_actions())?;
        }
        Ok(())
    }

    /// Evaluates a complete policy from the root (seeds), $\mathcal{O}(H N_S d)$.
    fn evaluate_from_root(&mut self, root: &Node, policy: &Policy) -> CandidateResult<Node> {
        let mut node = root.clone();
        for &u in policy.steps() {
            let (cursor, acc) = self.evaluator.extend(&node.cursor, &node.acc, u)?;
            node = Node::scored(cursor, acc, node.habit + self.habits[u], self.scorer);
        }
        Ok(node)
    }

    fn run<F>(
        &mut self,
        q0: &SparseVec,
        seeds: &[Policy],
        threads: usize,
        mut expand: F,
    ) -> CandidateResult<CandidateSet>
    where
        F: FnMut(&mut EfeEvaluator<'m, M>, &[Node]) -> CandidateResult<Vec<Node>>,
    {
        self.validate_seeds(seeds)?;
        let cfg = self.config;
        let n_actions = self.model.n_actions();
        let keep_pool = cfg.refine_budget > 0;
        let root = Node::root(self.evaluator.root_cursor(q0)?);

        let mut stats = BeamStats {
            naive_policy_count: u32::try_from(cfg.horizon)
                .ok()
                .and_then(|h| (n_actions as u128).checked_pow(h)),
            threads,
            ..BeamStats::default()
        };
        let mut frontier_lower = Prob::INFINITY;
        let mut pool: Vec<Node> = Vec::new();

        // Beam phase: B_tau = top_K(children of B_{tau-1}).
        let mut beam = vec![root.clone()];
        for _ in 0..cfg.horizon {
            stats.expansions += beam.len();
            let children = expand(&mut self.evaluator, &beam)?;
            stats.children_evaluated += children.len();
            let Cut {
                kept,
                discarded,
                merged,
            } = cut(
                children,
                cfg.beam,
                cfg.first_action_quota,
                cfg.merge_equivalent,
                n_actions,
            );
            stats.merged += merged;
            stats.pruned += discarded.len();
            for node in &discarded {
                frontier_lower = frontier_lower.min(node.lower);
            }
            if keep_pool {
                pool.extend(discarded);
            }
            stats.max_layer_width = stats.max_layer_width.max(kept.len());
            beam = kept;
            stats.depth += 1;
        }
        let exhaustive = stats.pruned == 0 && stats.merged == 0;

        // Warm-start seeds compete with the final layer (deduplicated by action sequence).
        let mut finals = beam;
        if !seeds.is_empty() {
            let mut present: HashSet<Vec<Action>> =
                finals.iter().map(|n| n.actions().to_vec()).collect();
            for seed in seeds {
                if present.insert(seed.steps().to_vec()) {
                    finals.push(self.evaluate_from_root(&root, seed)?);
                    stats.seeds_evaluated += 1;
                }
            }
        }

        // Branch-and-bound refinement over the discarded frontier.
        if keep_pool {
            let incumbent = finals
                .iter()
                .min_by(|a, b| rank(a, b))
                .map_or(Prob::INFINITY, |n| n.upper);
            let mut present: HashSet<Vec<Action>> =
                finals.iter().map(|n| n.actions().to_vec()).collect();
            let (found, remaining_lower) = self.refine(pool, incumbent, &mut stats)?;
            for node in found {
                if present.insert(node.actions().to_vec()) {
                    finals.push(node);
                }
            }
            frontier_lower = remaining_lower;
        }

        // Final top-K (quota honoured, no merging: futures are empty).
        let Cut {
            kept, discarded, ..
        } = cut(finals, cfg.beam, cfg.first_action_quota, false, n_actions);
        for node in &discarded {
            frontier_lower = frontier_lower.min(node.lower);
        }
        self.assemble(kept, frontier_lower, exhaustive, stats)
    }

    /// Best-first branch-and-bound from the discarded `pool`; returns the complete policies
    /// discovered and the minimum remaining lower bound.
    fn refine(
        &mut self,
        pool: Vec<Node>,
        mut incumbent: Prob,
        stats: &mut BeamStats,
    ) -> CandidateResult<(Vec<Node>, Prob)> {
        let horizon = self.config.horizon;
        let budget = self.config.refine_budget;
        let mut found: Vec<Node> = Vec::new();
        let mut heap: BinaryHeap<Frontier> = BinaryHeap::with_capacity(pool.len());
        for node in pool {
            if node.cursor.depth() == horizon {
                incumbent = incumbent.min(node.upper);
                found.push(node);
            } else {
                heap.push(Frontier(node));
            }
        }
        while let Some(top) = heap.peek() {
            if top.0.lower >= incumbent || stats.refine_evaluations >= budget {
                break;
            }
            let Some(Frontier(node)) = heap.pop() else {
                break;
            };
            for (u, &h) in self.habits.iter().enumerate() {
                if stats.refine_evaluations >= budget {
                    // Budget exhausted mid-expansion: re-queue the parent so its untried
                    // children stay covered by the frontier bound.
                    heap.push(Frontier(node.clone()));
                    break;
                }
                let (cursor, acc) = self.evaluator.extend(&node.cursor, &node.acc, u)?;
                stats.refine_evaluations += 1;
                let child = Node::scored(cursor, acc, node.habit + h, self.scorer);
                if child.cursor.depth() == horizon {
                    incumbent = incumbent.min(child.upper);
                    stats.refine_completions += 1;
                    found.push(child);
                } else {
                    heap.push(Frontier(child));
                }
            }
        }
        let remaining = heap.peek().map_or(Prob::INFINITY, |f| f.0.lower);
        Ok((found, remaining))
    }

    fn assemble(
        &self,
        kept: Vec<Node>,
        frontier_lower: Prob,
        exhaustive: bool,
        stats: BeamStats,
    ) -> CandidateResult<CandidateSet> {
        let mut kept = kept;
        kept.sort_by(rank);
        let (best_score, best_lower, best_upper) = kept
            .first()
            .map_or((Prob::INFINITY, Prob::INFINITY, Prob::INFINITY), |b| {
                (b.score, b.lower, b.upper)
            });
        let certified = best_upper <= frontier_lower;
        let suboptimality_bound = if best_score.is_finite() {
            let eval_gap = best_score - best_lower;
            let frontier_gap = if frontier_lower.is_finite() {
                best_score - frontier_lower
            } else {
                0.0
            };
            eval_gap.max(frontier_gap).max(0.0)
        } else {
            Prob::INFINITY
        };
        let certificate = OptimalityCertificate {
            best_score,
            best_upper,
            frontier_lower_bound: frontier_lower,
            certified,
            suboptimality_bound,
            exhaustive,
        };

        let mut policies = Vec::with_capacity(kept.len());
        let mut evaluations = Vec::with_capacity(kept.len());
        let mut habit_logits = Vec::with_capacity(kept.len());
        let mut scores = Vec::with_capacity(kept.len());
        for node in kept {
            let policy = Policy::new(node.actions().to_vec())?;
            habit_logits.push(node.habit);
            scores.push(node.score);
            evaluations.push(node.acc.finish(policy.clone())?);
            policies.push(policy);
        }
        let batch_stats = EfeBatchStats {
            policies: policies.len(),
            steps_evaluated: stats.total_evaluations()
                + stats.seeds_evaluated * self.config.horizon,
            steps_naive: policies.len() * self.config.horizon,
            threads: stats.threads,
        };
        Ok(CandidateSet {
            policies,
            evaluations: EfeBatch {
                evaluations,
                stats: batch_stats,
            },
            habit_logits,
            scores,
            certificate,
            stats,
        })
    }
}

impl<'m, M: GenerativeModel + Sync + ?Sized> CandidateGenerator<'m, M> {
    /// Generates $\Pi$ with each beam layer expanded across [`BeamConfig::threads`] scoped
    /// workers. The result is bit-identical to [`Self::generate_seeded`] for any thread count.
    ///
    /// # Errors
    ///
    /// As [`Self::generate_seeded`].
    pub fn generate_parallel(
        &mut self,
        q0: &SparseVec,
        seeds: &[Policy],
    ) -> CandidateResult<CandidateSet> {
        let threads = self.config.resolved_threads();
        if threads <= 1 {
            return self.generate_seeded(q0, seeds);
        }
        let model = self.model;
        let options = self.config.efe;
        let habits = self.habits.clone();
        let scorer = self.scorer;
        self.run(q0, seeds, threads, |evaluator, parents| {
            if parents.len() < 2 {
                expand_sequential(evaluator, parents, &habits, scorer)
            } else {
                expand_parallel(model, options, parents, &habits, scorer, threads)
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Literal `ENGINEERING.md` §3 C8 interface: the candidate set ($|\Pi| \le K$ policies of
/// length $H$) from belief `q0`, best first, under the canonical configuration.
///
/// Accepts `&dyn GenerativeModel`. Deviation from the sketch: returns a [`CandidateResult`]
/// (an ill-formed request is a typed error, never a panic or an empty set).
///
/// # Errors
///
/// As [`BeamConfig::new`], [`CandidateGenerator::new`] and [`CandidateGenerator::generate`].
pub fn candidates<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    horizon: usize,
    beam: usize,
) -> CandidateResult<Vec<Policy>> {
    generate_candidates(model, q0, BeamConfig::new(horizon, beam)?).map(CandidateSet::into_policies)
}

/// One-shot full generation under `config` (see [`CandidateGenerator`]).
///
/// # Errors
///
/// As [`CandidateGenerator::new`] and [`CandidateGenerator::generate`].
pub fn generate_candidates<M: GenerativeModel + ?Sized>(
    model: &M,
    q0: &SparseVec,
    config: BeamConfig,
) -> CandidateResult<CandidateSet> {
    CandidateGenerator::new(model, config)?.generate(q0)
}

/// Receding-horizon warm start: shifts each previous plan by one step and re-extends it with
/// every action, $(a_2, \dots, a_H, u)$ for $u \in \mathcal{U}$ (deduplicated, input order).
///
/// # Errors
///
/// [`CandidateError::NoActions`] if `n_actions == 0`; [`CandidateError::Model`] if a
/// previous policy is empty or holds an out-of-range action.
pub fn shift_policies(previous: &[Policy], n_actions: usize) -> CandidateResult<Vec<Policy>> {
    if n_actions == 0 {
        return Err(CandidateError::NoActions);
    }
    let mut seen: HashSet<Vec<Action>> = HashSet::new();
    let mut out = Vec::with_capacity(previous.len() * n_actions);
    for policy in previous {
        policy.validate(n_actions)?;
        let tail = &policy.steps()[1..];
        for u in 0..n_actions {
            let mut steps = Vec::with_capacity(tail.len() + 1);
            steps.extend_from_slice(tail);
            steps.push(u);
            if seen.insert(steps.clone()) {
                out.push(Policy::new(steps)?);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::line_world;

    #[test]
    fn config_validation() {
        assert!(matches!(
            BeamConfig::new(0, 4),
            Err(CandidateError::ZeroHorizon)
        ));
        assert!(matches!(
            BeamConfig::new(3, 0),
            Err(CandidateError::ZeroBeam)
        ));
        let cfg = BeamConfig::new(3, 4).unwrap();
        for gamma in [0.0, -1.0, Prob::NAN, Prob::INFINITY] {
            assert!(matches!(
                cfg.with_score_mode(ScoreMode::Gibbs { gamma }),
                Err(CandidateError::InvalidOption { name: "gamma", .. })
            ));
        }
        assert!(cfg.with_score_mode(ScoreMode::Gibbs { gamma: 2.0 }).is_ok());
    }

    #[test]
    fn quota_feasibility_checked_against_model() {
        let model = line_world(6, 5, 0.1, 0).unwrap();
        let cfg = BeamConfig::new(3, 3).unwrap().with_first_action_quota(2);
        assert!(matches!(
            CandidateGenerator::new(&model, cfg),
            Err(CandidateError::QuotaInfeasible {
                quota: 2,
                n_actions: 2,
                beam: 3
            })
        ));
        let cfg = BeamConfig::new(3, 4).unwrap().with_first_action_quota(2);
        assert!(CandidateGenerator::new(&model, cfg).is_ok());
    }

    #[test]
    fn cut_respects_beam_and_quota() {
        let model = line_world(8, 7, 0.0, 0).unwrap();
        let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let root = Node::root(ev.root_cursor(&model.initial()).unwrap());
        let habits = vec![0.0; 2];
        let s = ScoreMode::ExpectedFreeEnergy.scorer();
        let l1 = expand_sequential(&mut ev, &[root], &habits, s).unwrap();
        let l2 = expand_sequential(&mut ev, &l1, &habits, s).unwrap();
        let c = cut(l2.clone(), 2, 0, false, 2);
        assert_eq!(c.kept.len(), 2);
        assert_eq!(c.discarded.len(), 2);
        // Without a quota the kept prefixes are exactly the two best by the total order.
        for k in &c.kept {
            for d in &c.discarded {
                assert_eq!(rank(k, d), Ordering::Less);
            }
        }
        let q = cut(l2, 2, 1, false, 2);
        let mut firsts: Vec<_> = q.kept.iter().map(|n| n.actions()[0]).collect();
        firsts.sort_unstable();
        assert_eq!(firsts, vec![0, 1]);
    }

    #[test]
    fn merging_drops_only_exact_duplicates() {
        // Deterministic line world: (0,1) and (1,0) from the middle reach the same state.
        let model = line_world(9, 8, 0.0, 4).unwrap();
        let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let root = Node::root(ev.root_cursor(&model.initial()).unwrap());
        let habits = vec![0.0; 2];
        let s = ScoreMode::ExpectedFreeEnergy.scorer();
        let l1 = expand_sequential(&mut ev, &[root], &habits, s).unwrap();
        let l2 = expand_sequential(&mut ev, &l1, &habits, s).unwrap();
        let c = cut(l2, 8, 0, true, 2);
        assert_eq!(c.merged, 1);
        assert_eq!(c.kept.len(), 3);
    }

    #[test]
    fn frontier_heap_pops_smallest_lower_bound() {
        let model = line_world(6, 5, 0.1, 0).unwrap();
        let mut ev = EfeEvaluator::new(&model, EfeOptions::exact()).unwrap();
        let root = Node::root(ev.root_cursor(&model.initial()).unwrap());
        let s = ScoreMode::ExpectedFreeEnergy.scorer();
        let kids = expand_sequential(&mut ev, &[root], &[0.0, 0.0], s).unwrap();
        let min = kids.iter().map(|n| n.lower).fold(Prob::INFINITY, Prob::min);
        let mut heap: BinaryHeap<Frontier> = kids.into_iter().map(Frontier).collect();
        assert_eq!(heap.pop().unwrap().0.lower, min);
    }

    #[test]
    fn shift_policies_reextends_tail() {
        let prev = vec![
            Policy::new(vec![1, 1, 0]).unwrap(),
            Policy::new(vec![0, 1, 0]).unwrap(),
        ];
        let seeds = shift_policies(&prev, 2).unwrap();
        let steps: Vec<_> = seeds.iter().map(|p| p.steps().to_vec()).collect();
        assert_eq!(steps, vec![vec![1, 0, 0], vec![1, 0, 1]]);
        assert!(matches!(
            shift_policies(&prev, 0),
            Err(CandidateError::NoActions)
        ));
        let bad = vec![Policy::new(vec![5]).unwrap()];
        assert!(matches!(
            shift_policies(&bad, 2),
            Err(CandidateError::Model(_))
        ));
    }

    #[test]
    fn errors_display_and_source() {
        let e = CandidateError::QuotaInfeasible {
            quota: 3,
            n_actions: 2,
            beam: 4,
        };
        assert!(e.to_string().contains("exceeds beam width 4"));
        assert!(e.source().is_none());
        let m: CandidateError = ModelError::EmptyPolicy.into();
        assert!(m.source().is_some());
        let x: CandidateError = EfeError::EmptyHorizon.into();
        assert!(x.to_string().starts_with("expected free energy error"));
    }
}
