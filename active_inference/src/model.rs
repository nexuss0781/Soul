//! **C1 `GenerativeModel`** — Sparse categorical world model ($A, B, C, D, E$).
//!
//! Implements the factorised discrete-state POMDP generative model (`paper.md` §3,
//! `ENGINEERING.md` §2–§3):
//!
//! $$p(o_{1:T}, s_{0:T}, \pi) = p(\pi)\, p(s_0) \prod_{t=1}^{T} p(s_t \mid s_{t-1}, a_t)\, p(o_t \mid s_t)$$
//!
//! with bounded-degree sparse factors:
//! - **$A$** ([`LikelihoodFactor`]): observation likelihood $A_{os} = p(o \mid s)$, degree $\le d_A$.
//! - **$B$** ([`TransitionFactor`]): action-conditioned transitions $B_{u, s s'} = p(s' \mid s, u)$, degree $\le d_B$.
//! - **$C$** ([`PreferenceFactor`]): phenotypic observation preference logits $C_o = \ln p^*(o)$.
//! - **$D$** ([`InitialStateFactor`]): initial hidden-state prior $D_s = p(s_0)$.
//! - **$E$** ([`HabitFactor`]): policy habit prior logits $E_\pi = \ln p(\pi)$ and action habits.
//!
//! All storage is $\mathcal{O}(N_S d + N_O + N_U) = \mathcal{O}(n)$ with $\mathcal{O}(1)$ factor access
//! (`paper.md` Theorem 9).

pub mod codec;
pub mod dirichlet;
pub mod error;
pub mod factor_a;
pub mod factor_b;
pub mod factor_c;
pub mod factor_d;
pub mod factor_e;
pub mod factored;
pub mod math;
pub mod presets;
pub mod sparse_mat;
pub mod sparse_vec;
pub mod types;

use std::sync::Arc;

pub use codec::crc32_ieee;
pub use dirichlet::{SparseDirichlet, digamma};
pub use error::{ModelError, ModelResult};
pub use factor_a::{LikelihoodFactor, VfeReport};
pub use factor_b::TransitionFactor;
pub use factor_c::PreferenceFactor;
pub use factor_d::InitialStateFactor;
pub use factor_e::HabitFactor;
pub use factored::{FactoredSpace, kronecker_sparse_mats};
pub use math::{
    DEFAULT_SIMPLEX_TOLERANCE, IDEMPOTENT_SIMPLEX_BAND, STRICT_SIMPLEX_TOLERANCE, log_softmax,
    logsumexp, normalize_weights_in_place, shannon_entropy_masses, softmax,
    validate_and_normalize_simplex, validate_finite_slice,
};
pub use presets::{
    epistemic_foraging_world, ergodic_chain_world, grid_2d_world, line_world, passive_text_model,
};
pub use sparse_mat::SparseMat;
pub use sparse_vec::SparseVec;
pub use types::{Action, Observation, Policy, Prob, State};

/// Structural complexity and sparsity telemetry for a [`SparseGenerativeModel`] (`paper.md` §3, §10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFootprint {
    /// Hidden-state cardinality $N_S$.
    pub n_states: usize,
    /// Observation cardinality $N_O$.
    pub n_observations: usize,
    /// Action cardinality $N_U$.
    pub n_actions: usize,
    /// Cataloged policy count $N_\Pi$.
    pub n_policies: usize,
    /// Bounded row-degree $d_A$ of likelihood $A$.
    pub max_degree_a: usize,
    /// Bounded row-degree $d_B$ of transitions $B$.
    pub max_degree_b: usize,
    /// Non-zero entries $\mathrm{nnz}(A) \le N_S d_A$.
    pub nnz_a: usize,
    /// Total non-zero entries $\mathrm{nnz}(B) = \sum_u \mathrm{nnz}(B_u) \le N_U N_S d_B$.
    pub nnz_b: usize,
    /// Non-zero entries $\mathrm{nnz}(D) \le N_S$.
    pub nnz_d: usize,
}

impl ModelFootprint {
    /// Returns the support scale $n := N_S + N_O + N_U$ (`paper.md` §10).
    #[inline]
    pub fn support_scale(&self) -> usize {
        self.n_states + self.n_observations + self.n_actions
    }

    /// Returns the combined degree bound $d := \max(d_A, d_B)$ (`paper.md` §10).
    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree_a.max(self.max_degree_b)
    }
}

/// Core read-only world-model contract (**C1 `GenerativeModel`**, `ENGINEERING.md` §3).
///
/// This trait is **dyn-compatible** (`&dyn GenerativeModel`, `Box<dyn GenerativeModel>`)
/// and thread-safe when backed by [`SparseGenerativeModel`] (`Send + Sync`).
pub trait GenerativeModel {
    /// Observation likelihood factor $A : p(o \mid s)$ (`ENGINEERING.md` §3).
    fn likelihood(&self) -> &SparseMat;

    /// State transition factor $B_u : p(s' \mid s, u)$ for action `u` (`ENGINEERING.md` §3).
    ///
    /// # Panics
    ///
    /// Panics if `u >= self.n_actions()`. Use [`Self::try_transition`] for fallible access.
    fn transition(&self, u: Action) -> &SparseMat;

    /// Fallible access to transition kernel $B_u : p(s' \mid s, u)$.
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat>;

    /// Zero-allocation reference to normalized phenotypic preferences $p^*(o) = \mathrm{softmax}(C)_o$.
    fn preference_ref(&self) -> &SparseVec;

    /// Owned normalized phenotypic preference distribution $\mathrm{softmax}(C) : p^*(o)$ (`ENGINEERING.md` §3).
    #[inline]
    fn preference(&self) -> SparseVec {
        self.preference_ref().clone()
    }

    /// Raw observation preference logits $C_o = \ln p^*(o) + \text{const}$.
    fn preference_logits(&self) -> &[Prob];

    /// Normalized log-preferences $\ln p^*(o) = C_o - \mathrm{logsumexp}(C) \le 0$.
    fn log_preferences(&self) -> &[Prob];

    /// Zero-allocation reference to initial hidden-state prior $D : p(s_0)$.
    fn initial_ref(&self) -> &SparseVec;

    /// Owned initial hidden-state prior $D : p(s_0)$ (`ENGINEERING.md` §3).
    #[inline]
    fn initial(&self) -> SparseVec {
        self.initial_ref().clone()
    }

    /// Zero-allocation reference to normalized policy habit prior $\mathrm{softmax}(E) : p(\pi)$.
    fn habit_ref(&self) -> &SparseVec;

    /// Owned normalized policy habit prior $\mathrm{softmax}(E) : p(\pi)$ (`ENGINEERING.md` §3).
    #[inline]
    fn habit(&self) -> SparseVec {
        self.habit_ref().clone()
    }

    /// Raw catalog policy habit logits $E_\pi$.
    fn habit_logits(&self) -> &[Prob];

    /// Normalized catalog policy log-habits $\ln p(\pi) = E_\pi - \mathrm{logsumexp}(E) \le 0$.
    fn log_habits(&self) -> &[Prob];

    /// Normalized per-action log-habits $\ln p_U(u) \le 0$ for scoring beam-searched policies.
    fn action_habit_log_probs(&self) -> &[Prob];

    /// Precomputed per-state conditional entropies $H[p(o \mid s)]$ (`verify_engine.py` `self.HA`).
    fn state_entropies(&self) -> &[Prob];

    /// Hidden-state cardinality $N_S$ (`ENGINEERING.md` §3).
    fn n_states(&self) -> usize;

    /// Observation cardinality $N_O$.
    fn n_observations(&self) -> usize;

    /// Action cardinality $N_U$.
    fn n_actions(&self) -> usize;

    /// Cataloged policy count $N_\Pi$.
    fn n_policies(&self) -> usize;

    /// Support scale $n := N_S + N_O + N_U$ (`paper.md` §10).
    #[inline]
    fn support_scale(&self) -> usize {
        self.n_states() + self.n_observations() + self.n_actions()
    }
}

impl<T: GenerativeModel + ?Sized> GenerativeModel for &T {
    #[inline]
    fn likelihood(&self) -> &SparseMat {
        (**self).likelihood()
    }

    #[inline]
    fn transition(&self, u: Action) -> &SparseMat {
        (**self).transition(u)
    }

    #[inline]
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat> {
        (**self).try_transition(u)
    }

    #[inline]
    fn preference_ref(&self) -> &SparseVec {
        (**self).preference_ref()
    }

    #[inline]
    fn preference_logits(&self) -> &[Prob] {
        (**self).preference_logits()
    }

    #[inline]
    fn log_preferences(&self) -> &[Prob] {
        (**self).log_preferences()
    }

    #[inline]
    fn initial_ref(&self) -> &SparseVec {
        (**self).initial_ref()
    }

    #[inline]
    fn habit_ref(&self) -> &SparseVec {
        (**self).habit_ref()
    }

    #[inline]
    fn habit_logits(&self) -> &[Prob] {
        (**self).habit_logits()
    }

    #[inline]
    fn log_habits(&self) -> &[Prob] {
        (**self).log_habits()
    }

    #[inline]
    fn action_habit_log_probs(&self) -> &[Prob] {
        (**self).action_habit_log_probs()
    }

    #[inline]
    fn state_entropies(&self) -> &[Prob] {
        (**self).state_entropies()
    }

    #[inline]
    fn n_states(&self) -> usize {
        (**self).n_states()
    }

    #[inline]
    fn n_observations(&self) -> usize {
        (**self).n_observations()
    }

    #[inline]
    fn n_actions(&self) -> usize {
        (**self).n_actions()
    }

    #[inline]
    fn n_policies(&self) -> usize {
        (**self).n_policies()
    }
}

impl<T: GenerativeModel + ?Sized> GenerativeModel for Box<T> {
    #[inline]
    fn likelihood(&self) -> &SparseMat {
        (**self).likelihood()
    }

    #[inline]
    fn transition(&self, u: Action) -> &SparseMat {
        (**self).transition(u)
    }

    #[inline]
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat> {
        (**self).try_transition(u)
    }

    #[inline]
    fn preference_ref(&self) -> &SparseVec {
        (**self).preference_ref()
    }

    #[inline]
    fn preference_logits(&self) -> &[Prob] {
        (**self).preference_logits()
    }

    #[inline]
    fn log_preferences(&self) -> &[Prob] {
        (**self).log_preferences()
    }

    #[inline]
    fn initial_ref(&self) -> &SparseVec {
        (**self).initial_ref()
    }

    #[inline]
    fn habit_ref(&self) -> &SparseVec {
        (**self).habit_ref()
    }

    #[inline]
    fn habit_logits(&self) -> &[Prob] {
        (**self).habit_logits()
    }

    #[inline]
    fn log_habits(&self) -> &[Prob] {
        (**self).log_habits()
    }

    #[inline]
    fn action_habit_log_probs(&self) -> &[Prob] {
        (**self).action_habit_log_probs()
    }

    #[inline]
    fn state_entropies(&self) -> &[Prob] {
        (**self).state_entropies()
    }

    #[inline]
    fn n_states(&self) -> usize {
        (**self).n_states()
    }

    #[inline]
    fn n_observations(&self) -> usize {
        (**self).n_observations()
    }

    #[inline]
    fn n_actions(&self) -> usize {
        (**self).n_actions()
    }

    #[inline]
    fn n_policies(&self) -> usize {
        (**self).n_policies()
    }
}

impl<T: GenerativeModel + ?Sized> GenerativeModel for Arc<T> {
    #[inline]
    fn likelihood(&self) -> &SparseMat {
        (**self).likelihood()
    }

    #[inline]
    fn transition(&self, u: Action) -> &SparseMat {
        (**self).transition(u)
    }

    #[inline]
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat> {
        (**self).try_transition(u)
    }

    #[inline]
    fn preference_ref(&self) -> &SparseVec {
        (**self).preference_ref()
    }

    #[inline]
    fn preference_logits(&self) -> &[Prob] {
        (**self).preference_logits()
    }

    #[inline]
    fn log_preferences(&self) -> &[Prob] {
        (**self).log_preferences()
    }

    #[inline]
    fn initial_ref(&self) -> &SparseVec {
        (**self).initial_ref()
    }

    #[inline]
    fn habit_ref(&self) -> &SparseVec {
        (**self).habit_ref()
    }

    #[inline]
    fn habit_logits(&self) -> &[Prob] {
        (**self).habit_logits()
    }

    #[inline]
    fn log_habits(&self) -> &[Prob] {
        (**self).log_habits()
    }

    #[inline]
    fn action_habit_log_probs(&self) -> &[Prob] {
        (**self).action_habit_log_probs()
    }

    #[inline]
    fn state_entropies(&self) -> &[Prob] {
        (**self).state_entropies()
    }

    #[inline]
    fn n_states(&self) -> usize {
        (**self).n_states()
    }

    #[inline]
    fn n_observations(&self) -> usize {
        (**self).n_observations()
    }

    #[inline]
    fn n_actions(&self) -> usize {
        (**self).n_actions()
    }

    #[inline]
    fn n_policies(&self) -> usize {
        (**self).n_policies()
    }
}

/// Dyn-compatible mutation extension over [`GenerativeModel`] for online learning (**C7 `Learner`**),
/// homeostatic preference modulation, and episode prior updates.
///
/// Every mutation preserves bounded row-degree ($\le d$), simplex normalization, cached
/// entropies $H[p(o \mid s)]$, and CSC column indices.
pub trait MutableGenerativeModel: GenerativeModel {
    /// Updates a single state row of likelihood $A$ in $\mathcal{O}(d_A)$ time.
    fn set_likelihood_row(
        &mut self,
        state: State,
        entries: Vec<(Observation, Prob)>,
    ) -> ModelResult<()>;

    /// Updates a batch of state rows of likelihood $A$ in $\mathcal{O}(N_S d_A + N_O)$ time.
    fn set_likelihood_rows_batch(
        &mut self,
        updates: Vec<(State, Vec<(Observation, Prob)>)>,
    ) -> ModelResult<()>;

    /// Updates a single source-state row of transition $B_u$ in $\mathcal{O}(d_B)$ time.
    fn set_transition_row(
        &mut self,
        action: Action,
        state: State,
        entries: Vec<(State, Prob)>,
    ) -> ModelResult<()>;

    /// Updates a batch of source-state rows of transition $B_u$ in $\mathcal{O}(N_S d_B)$ time.
    fn set_transition_rows_batch(
        &mut self,
        action: Action,
        updates: Vec<(State, Vec<(State, Prob)>)>,
    ) -> ModelResult<()>;

    /// Replaces observation preference logits $C \in \mathbb{R}^{N_O}$.
    fn set_preference_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()>;

    /// Replaces initial hidden-state prior $D$ over $0..N_S$.
    fn set_initial_prior(&mut self, prior: SparseVec) -> ModelResult<()>;

    /// Replaces catalog policy habit logits $E \in \mathbb{R}^{N_\Pi}$.
    fn set_habit_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()>;

    /// Replaces factorized per-action habit logits $E^{(U)} \in \mathbb{R}^{N_U}$.
    fn set_action_habit_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()>;
}

/// Production sparse discrete-state generative world model $M = (A, B, C, D, E)$.
///
/// Enforces cross-factor dimensional coherence across all five factors:
/// - $A$: $N_S \to N_O$ (bounded degree $d_A$)
/// - $B$: $N_U$ kernels, each $N_S \to N_S$ (bounded degree $d_B$)
/// - $C$: length $N_O$
/// - $D$: dimension $N_S$
/// - $E$: $N_\Pi$ catalog policy habits and $N_U$ action habits
#[derive(Clone, Debug, PartialEq)]
pub struct SparseGenerativeModel {
    a: LikelihoodFactor,
    b: TransitionFactor,
    c: PreferenceFactor,
    d: InitialStateFactor,
    e: HabitFactor,
}

impl SparseGenerativeModel {
    /// Constructs a validated [`SparseGenerativeModel`] from its five typed factors $(A, B, C, D, E)$.
    pub fn new(
        a: LikelihoodFactor,
        b: TransitionFactor,
        c: PreferenceFactor,
        d: InitialStateFactor,
        e: HabitFactor,
    ) -> ModelResult<Self> {
        let n_s = a.n_states();
        let n_o = a.n_observations();
        let n_u = b.n_actions();

        if b.n_states() != n_s {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel(A.n_states vs B.n_states)",
                expected: n_s,
                actual: b.n_states(),
            });
        }
        if c.n_observations() != n_o {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel(A.n_observations vs C.n_observations)",
                expected: n_o,
                actual: c.n_observations(),
            });
        }
        if d.n_states() != n_s {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel(A.n_states vs D.n_states)",
                expected: n_s,
                actual: d.n_states(),
            });
        }
        if e.n_actions() != n_u {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel(B.n_actions vs E.n_actions)",
                expected: n_u,
                actual: e.n_actions(),
            });
        }

        Ok(Self { a, b, c, d, e })
    }

    /// Creates a fluent [`GenerativeModelBuilder`] for step-by-step world-model assembly.
    #[inline]
    pub fn builder() -> GenerativeModelBuilder {
        GenerativeModelBuilder::default()
    }

    /// Borrows **Factor $A$** ([`LikelihoodFactor`]).
    #[inline]
    pub fn factor_a(&self) -> &LikelihoodFactor {
        &self.a
    }

    /// Borrows **Factor $B$** ([`TransitionFactor`]).
    #[inline]
    pub fn factor_b(&self) -> &TransitionFactor {
        &self.b
    }

    /// Borrows **Factor $C$** ([`PreferenceFactor`]).
    #[inline]
    pub fn factor_c(&self) -> &PreferenceFactor {
        &self.c
    }

    /// Borrows **Factor $D$** ([`InitialStateFactor`]).
    #[inline]
    pub fn factor_d(&self) -> &InitialStateFactor {
        &self.d
    }

    /// Borrows **Factor $E$** ([`HabitFactor`]).
    #[inline]
    pub fn factor_e(&self) -> &HabitFactor {
        &self.e
    }

    /// Returns exact structural sparsity and degree telemetry (`paper.md` §3, §10, §I).
    pub fn footprint(&self) -> ModelFootprint {
        ModelFootprint {
            n_states: self.a.n_states(),
            n_observations: self.a.n_observations(),
            n_actions: self.b.n_actions(),
            n_policies: self.e.n_policies(),
            max_degree_a: self.a.max_degree(),
            max_degree_b: self.b.max_degree(),
            nnz_a: self.a.nnz(),
            nnz_b: self.b.total_nnz(),
            nnz_d: self.d.nnz(),
        }
    }

    /// Predicts observation distribution $q(o) = \sum_s A_{os}\, q(s)$ in $\mathcal{O}(N_S d_A)$.
    #[inline]
    pub fn predict_observation(&self, state_belief: &SparseVec) -> ModelResult<SparseVec> {
        self.a.predict_observation(state_belief)
    }

    /// One-step predictive state transition $q'(s') = \sum_s B_{u, s s'}\, q(s)$ in $\mathcal{O}(N_S d_B)$.
    #[inline]
    pub fn predict_next_state(
        &self,
        state_belief: &SparseVec,
        action: Action,
    ) -> ModelResult<SparseVec> {
        self.b.predict_step(state_belief, action)
    }

    /// Evaluates Variational Free Energy $\mathcal{F}(q)$ under `prior` and `observation` (**Theorem 1**).
    #[inline]
    pub fn variational_free_energy(
        &self,
        prior: &SparseVec,
        belief_q: &SparseVec,
        observation: Observation,
    ) -> ModelResult<VfeReport> {
        self.a.variational_free_energy(prior, belief_q, observation)
    }

    /// Evaluates the exact generative log-joint (`paper.md` §3):
    ///
    /// $$\ln p(o_{1:T}, s_{0:T}, \pi) = \ln p(\pi) + \ln p(s_0) + \sum_{t=1}^{T} \big[\ln p(s_t \mid s_{t-1}, a_t) + \ln p(o_t \mid s_t)\big].$$
    ///
    /// - `states` has length $T + 1$: $[s_0, s_1, \dots, s_T]$.
    /// - `observations` has length $T$: $[o_1, \dots, o_T]$.
    /// - `policy` has horizon $T$: $(a_1, \dots, a_T)$.
    /// - `policy_index`: if `Some(pi_idx)`, uses catalog $\ln p(\pi_{\text{idx}})$ from $E$;
    ///   if `None`, uses factorized action habit $\sum_{t=1}^T \ln p_U(a_t)$.
    ///
    /// Returns `f64::NEG_INFINITY` if the trajectory has zero probability under $(A, B, D)$.
    pub fn trajectory_log_joint(
        &self,
        states: &[State],
        observations: &[Observation],
        policy: &Policy,
        policy_index: Option<usize>,
    ) -> ModelResult<Prob> {
        let horizon = policy.horizon();
        policy.validate(self.n_actions())?;
        if observations.len() != horizon {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel::trajectory_log_joint(observations)",
                expected: horizon,
                actual: observations.len(),
            });
        }
        if states.len() != horizon + 1 {
            return Err(ModelError::DimensionMismatch {
                context: "SparseGenerativeModel::trajectory_log_joint(states)",
                expected: horizon + 1,
                actual: states.len(),
            });
        }
        for &s in states {
            if s >= self.n_states() {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseGenerativeModel::trajectory_log_joint(state)",
                    index: s,
                    bound: self.n_states(),
                });
            }
        }
        for &o in observations {
            if o >= self.n_observations() {
                return Err(ModelError::IndexOutOfBounds {
                    context: "SparseGenerativeModel::trajectory_log_joint(obs)",
                    index: o,
                    bound: self.n_observations(),
                });
            }
        }

        let log_p_pi = match policy_index {
            Some(idx) => {
                *self
                    .e
                    .policy_log_probs()
                    .get(idx)
                    .ok_or(ModelError::IndexOutOfBounds {
                        context: "SparseGenerativeModel::trajectory_log_joint(policy_index)",
                        index: idx,
                        bound: self.e.n_policies(),
                    })?
            }
            None => self.e.score_dynamic_policy(policy)?,
        };

        let log_p_s0 = self.d.log_prob(states[0]);
        if log_p_s0 == Prob::NEG_INFINITY {
            return Ok(Prob::NEG_INFINITY);
        }

        let mut total = log_p_pi + log_p_s0;
        for t in 0..horizon {
            let s_prev = states[t];
            let s_curr = states[t + 1];
            let u = policy.steps()[t];
            let o = observations[t];

            let p_trans = self.b.prob(u, s_prev, s_curr);
            if p_trans <= 0.0 {
                return Ok(Prob::NEG_INFINITY);
            }
            let p_obs = self.a.prob(s_curr, o);
            if p_obs <= 0.0 {
                return Ok(Prob::NEG_INFINITY);
            }
            total += p_trans.ln() + p_obs.ln();
        }
        Ok(total)
    }
}

impl GenerativeModel for SparseGenerativeModel {
    #[inline]
    fn likelihood(&self) -> &SparseMat {
        self.a.matrix()
    }

    #[inline]
    fn transition(&self, u: Action) -> &SparseMat {
        self.b.kernel(u)
    }

    #[inline]
    fn try_transition(&self, u: Action) -> ModelResult<&SparseMat> {
        self.b.try_kernel(u)
    }

    #[inline]
    fn preference_ref(&self) -> &SparseVec {
        self.c.distribution()
    }

    #[inline]
    fn preference_logits(&self) -> &[Prob] {
        self.c.logits()
    }

    #[inline]
    fn log_preferences(&self) -> &[Prob] {
        self.c.log_probs()
    }

    #[inline]
    fn initial_ref(&self) -> &SparseVec {
        self.d.distribution()
    }

    #[inline]
    fn habit_ref(&self) -> &SparseVec {
        self.e.distribution()
    }

    #[inline]
    fn habit_logits(&self) -> &[Prob] {
        self.e.policy_logits()
    }

    #[inline]
    fn log_habits(&self) -> &[Prob] {
        self.e.policy_log_probs()
    }

    #[inline]
    fn action_habit_log_probs(&self) -> &[Prob] {
        self.e.action_log_probs()
    }

    #[inline]
    fn state_entropies(&self) -> &[Prob] {
        self.a.state_entropies()
    }

    #[inline]
    fn n_states(&self) -> usize {
        self.a.n_states()
    }

    #[inline]
    fn n_observations(&self) -> usize {
        self.a.n_observations()
    }

    #[inline]
    fn n_actions(&self) -> usize {
        self.b.n_actions()
    }

    #[inline]
    fn n_policies(&self) -> usize {
        self.e.n_policies()
    }
}

impl MutableGenerativeModel for SparseGenerativeModel {
    #[inline]
    fn set_likelihood_row(
        &mut self,
        state: State,
        entries: Vec<(Observation, Prob)>,
    ) -> ModelResult<()> {
        self.a.set_state_row(state, entries)
    }

    #[inline]
    fn set_likelihood_rows_batch(
        &mut self,
        updates: Vec<(State, Vec<(Observation, Prob)>)>,
    ) -> ModelResult<()> {
        self.a.set_state_rows_batch(updates)
    }

    #[inline]
    fn set_transition_row(
        &mut self,
        action: Action,
        state: State,
        entries: Vec<(State, Prob)>,
    ) -> ModelResult<()> {
        self.b.set_transition_row(action, state, entries)
    }

    #[inline]
    fn set_transition_rows_batch(
        &mut self,
        action: Action,
        updates: Vec<(State, Vec<(State, Prob)>)>,
    ) -> ModelResult<()> {
        self.b.set_transition_rows_batch(action, updates)
    }

    #[inline]
    fn set_preference_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()> {
        self.c.set_logits(logits)
    }

    #[inline]
    fn set_initial_prior(&mut self, prior: SparseVec) -> ModelResult<()> {
        self.d.set_distribution(prior)
    }

    #[inline]
    fn set_habit_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()> {
        self.e.set_policy_logits(logits)
    }

    #[inline]
    fn set_action_habit_logits(&mut self, logits: Vec<Prob>) -> ModelResult<()> {
        self.e.set_action_logits(logits)
    }
}

/// Ergonomic validated builder for [`SparseGenerativeModel`].
///
/// Factors $A$ and $B$ are required; if $C$, $D$, or $E$ are omitted, sensible maximum-entropy
/// uniform defaults matching the dimensions of $A$ and $B$ are synthesized automatically.
#[derive(Clone, Debug, Default)]
pub struct GenerativeModelBuilder {
    a: Option<LikelihoodFactor>,
    b: Option<TransitionFactor>,
    c: Option<PreferenceFactor>,
    d: Option<InitialStateFactor>,
    e: Option<HabitFactor>,
    policy_logits: Option<Vec<Prob>>,
    action_logits: Option<Vec<Prob>>,
}

impl GenerativeModelBuilder {
    /// Sets **Factor $A$** ([`LikelihoodFactor`]).
    pub fn likelihood(mut self, a: LikelihoodFactor) -> Self {
        self.a = Some(a);
        self
    }

    /// Sets **Factor $A$** from a raw [`SparseMat`].
    pub fn likelihood_matrix(mut self, matrix: SparseMat) -> Self {
        self.a = Some(LikelihoodFactor::new(matrix));
        self
    }

    /// Sets **Factor $B$** ([`TransitionFactor`]).
    pub fn transitions(mut self, b: TransitionFactor) -> Self {
        self.b = Some(b);
        self
    }

    /// Sets **Factor $C$** ([`PreferenceFactor`]).
    pub fn preferences(mut self, c: PreferenceFactor) -> Self {
        self.c = Some(c);
        self
    }

    /// Sets **Factor $C$** from raw preference logits $C_o$.
    pub fn preference_logits(mut self, logits: Vec<Prob>) -> ModelResult<Self> {
        self.c = Some(PreferenceFactor::from_logits(logits)?);
        Ok(self)
    }

    /// Sets **Factor $D$** ([`InitialStateFactor`]).
    pub fn initial_prior(mut self, d: InitialStateFactor) -> Self {
        self.d = Some(d);
        self
    }

    /// Sets **Factor $D$** from a [`SparseVec`].
    pub fn initial_distribution(mut self, dist: SparseVec) -> Self {
        self.d = Some(InitialStateFactor::new(dist));
        self
    }

    /// Sets **Factor $E$** ([`HabitFactor`]).
    pub fn habits(mut self, e: HabitFactor) -> Self {
        self.e = Some(e);
        self
    }

    /// Sets catalog policy habit logits $E_\pi$.
    pub fn habit_logits(mut self, logits: Vec<Prob>) -> Self {
        self.policy_logits = Some(logits);
        self
    }

    /// Sets factorized per-action habit logits $E^{(U)}_u$.
    pub fn action_habit_logits(mut self, logits: Vec<Prob>) -> Self {
        self.action_logits = Some(logits);
        self
    }

    /// Validates all cross-factor dimensions and builds the [`SparseGenerativeModel`].
    pub fn build(self) -> ModelResult<SparseGenerativeModel> {
        let a = self.a.ok_or(ModelError::MissingBuilderField {
            field: "likelihood (A)",
        })?;
        let b = self.b.ok_or(ModelError::MissingBuilderField {
            field: "transitions (B)",
        })?;
        let n_s = a.n_states();
        let n_o = a.n_observations();
        let n_u = b.n_actions();

        let c = match self.c {
            Some(c) => c,
            None => PreferenceFactor::uniform(n_o)?,
        };
        let d = match self.d {
            Some(d) => d,
            None => InitialStateFactor::uniform(n_s)?,
        };
        let e = match self.e {
            Some(e) => e,
            None => {
                let p_logits = self.policy_logits.unwrap_or_else(|| vec![0.0; n_u]);
                let a_logits = self.action_logits.unwrap_or_else(|| vec![0.0; n_u]);
                HabitFactor::with_policy_and_action_logits(p_logits, a_logits)?
            }
        };

        SparseGenerativeModel::new(a, b, c, d, e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generative_model_is_dyn_compatible_and_joint_distribution_sums_to_one() {
        let a = LikelihoodFactor::from_rows(
            2,
            2,
            2,
            vec![vec![(0, 0.8), (1, 0.2)], vec![(0, 0.3), (1, 0.7)]],
        )
        .unwrap();
        let b = TransitionFactor::from_action_rows(
            2,
            2,
            vec![
                vec![vec![(0, 0.9), (1, 0.1)], vec![(0, 0.4), (1, 0.6)]],
                vec![vec![(0, 0.2), (1, 0.8)], vec![(0, 0.1), (1, 0.9)]],
            ],
        )
        .unwrap();

        let model = SparseGenerativeModel::builder()
            .likelihood(a)
            .transitions(b)
            .preference_logits(vec![-2.0, 2.0])
            .unwrap()
            .initial_prior(InitialStateFactor::from_dense(&[0.6, 0.4]).unwrap())
            .habit_logits(vec![0.5, -0.5])
            .build()
            .unwrap();

        // Sum p(o_{1:2}, s_{0:2}, pi) over ALL trajectories (pi in 0..2, s0,s1,s2 in 0..2, o1,o2 in 0..2)
        // where pi_0 = (0, 1) and pi_1 = (1, 0): must integrate to 1.0 to machine precision!
        let catalog = [
            Policy::new_checked(vec![0, 1], 2).unwrap(),
            Policy::new_checked(vec![1, 0], 2).unwrap(),
        ];
        let mut total_prob = 0.0;
        for (pi_idx, pi) in catalog.iter().enumerate() {
            for s0 in 0..2 {
                for s1 in 0..2 {
                    for s2 in 0..2 {
                        for o1 in 0..2 {
                            for o2 in 0..2 {
                                let lp = model
                                    .trajectory_log_joint(
                                        &[s0, s1, s2],
                                        &[o1, o2],
                                        pi,
                                        Some(pi_idx),
                                    )
                                    .unwrap();
                                total_prob += lp.exp();
                            }
                        }
                    }
                }
            }
        }
        assert!((total_prob - 1.0).abs() < 1e-14);

        // Verify Box<dyn GenerativeModel + Send + Sync> object safety
        let boxed: Box<dyn GenerativeModel + Send + Sync> = Box::new(model);
        assert_eq!(boxed.n_states(), 2);
        assert_eq!(boxed.n_observations(), 2);
        assert_eq!(boxed.n_actions(), 2);
        assert_eq!(boxed.preference().dimension(), 2);
    }
}
