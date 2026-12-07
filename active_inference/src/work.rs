//! **C9 work accounting** — deterministic per-cycle operation bounds
//! (**Theorem 9**, `paper.md` §10, §H).
//!
//! # Why this module exists
//!
//! Wall-clock timing is *evidence*, not a proof: scheduler noise, allocator behaviour and
//! machine characteristics make any measured ratio non-transferable. What can be proved —
//! machine-independently — is the **structural work** of one `Engine::step`: the number of
//! *primitive visits* each kernel performs, counted from the data structures the algorithm
//! actually walks. This module defines that accounting and the closed-form bound it must
//! never exceed.
//!
//! # Primitive visit model
//!
//! One **visit** is a single iteration over a stored sparse (row, entry) pair, a single
//! belief-support element, or a single candidate. Scalar arithmetic inside an iteration is
//! free; a binary search over a bounded-degree row ($d$ constant) counts as its row length
//! ($\le d$ visits); the dense next-belief scratch of the learner is $N_S$ visits. Every
//! phase below is $\mathcal{O}(1)$ visits per stored entry — no nested support walks, no
//! $\mathrm{nnz}\times\mathrm{nnz}$ products, no $\log n$ searches over unbounded supports.
//!
//! # Theorem 9 (per-cycle work bound)
//!
//! For fixed design constants $K$ (beam), $H$ (horizon), $N_U$ and bounded degrees
//! $d_A, d_B$, one decision cycle performs at most
//!
//! $$W = \underbrace{N_S d_A + N_U N_S d_B}_{\text{C1 footprint walk}}
//!  + \underbrace{N_S(d_A + d_B + 2)}_{\text{C2 filter}}
//!  + \underbrace{\big(K N_U H + \text{seed steps} + \text{budget}\big)
//!    \big(N_S(2d_A + d_B + 2) + N_O\big)}_{\text{C8 candidates}}
//!  + \underbrace{N_S\big(5(d_A + d_B) + 33\big)}_{\text{C7 learn} \,\le\, 2\ \text{events}}
//!  + \underbrace{K(N_U + 8)}_{\text{C5/C6 select/emote}}$$
//!
//! visits — **linear in the support size** $n = N_S + N_O + N_U$ with explicit constants
//! ([`CycleWork::theorem9_bound`]). [`CycleWork::within_theorem9_bound`] checks the
//! measured counts of an actual cycle against it; `tests/verify.rs` §H asserts the
//! identity across sizes.
//!
//! # Latency corollary
//!
//! On a platform whose worst-case cost per primitive visit is $\tau$ (a WCET measurement
//! of *that* deployment), the cycle latency is bounded by $\tau \cdot W$
//! ([`CycleWork::latency_bound_seconds`]). $\tau$ is a property of the hardware and
//! toolchain, not of this algorithm: the repo proves $W$ exactly and ships an opt-in
//! timing smoke as calibration evidence for $\tau$.

use crate::model::{GenerativeModel, ModelFootprint};

/// Structural entry-visit accounting of one `Engine::step` (Theorem 9 evidence).
///
/// All counters are upper bounds on the visits of their phase, computed from *measured*
/// supports (belief `nnz`, evaluated steps, modified rows) and the model's bounded
/// degrees. See the [module docs](self) for the primitive visit model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleWork {
    /// Model structure at the time of the cycle.
    pub footprint: ModelFootprint,
    /// C1 telemetry walk: stored entries read to derive [`Self::footprint`]
    /// ($\mathrm{nnz}(A) + \mathrm{nnz}(B)$).
    pub footprint_entries: u64,
    /// C2 perception: upper bound on structural visits (from the measured prior support).
    pub filter_entries: u64,
    /// C8 kernel steps evaluated this cycle (children + refinement + seed steps).
    pub beam_steps: u64,
    /// C8 seed (warm-start) steps inside [`Self::beam_steps`] — a caller-supplied input
    /// (`Engine` passes none; the bound keeps it explicit).
    pub seed_steps: u64,
    /// C8 upper bound on structural visits (measured steps × per-step bound).
    pub beam_entries: u64,
    /// C7 conjugate updates absorbed this cycle (1 at $t=0$, else 2).
    pub learn_events: u64,
    /// C7 upper bound on structural visits for those updates (measured supports).
    pub learn_entries: u64,
    /// C5/C6 candidate visits: $K$ posterior + $K N_U$ marginal + audits.
    pub select_entries: u64,
    /// Candidates $|\Pi|$ actually returned ($\le$ configured $K$).
    pub candidates: usize,
    /// Configured beam width $K$.
    pub beam: usize,
    /// Planning horizon $H$.
    pub horizon: usize,
    /// Branch-and-bound refinement budget (child evaluations).
    pub refine_budget: usize,
}

/// Per-kernel-step visit bound
/// $N_S(2d_A + d_B + 2) + N_O$ for one C3 transition + C4 EFE step (`paper.md` Thm 9).
#[inline]
pub fn child_step_bound(footprint: &ModelFootprint) -> u64 {
    let n_s = footprint.n_states as u64;
    let n_o = footprint.n_observations as u64;
    let d_a = footprint.max_degree_a as u64;
    let d_b = footprint.max_degree_b as u64;
    n_s.saturating_mul(2 * d_a + d_b + 2).saturating_add(n_o)
}

/// Closed-form Theorem 9 bound $W$ (visits) for one cycle under the given design budgets.
///
/// Linear in $n = N_S + N_O + N_U$ for fixed $K, H, N_U, d_A, d_B$ and refinement budget;
/// `seed_steps` is the warm-start input (`Engine` contributes `0`).
#[inline]
pub fn theorem9_bound(
    footprint: &ModelFootprint,
    beam: usize,
    horizon: usize,
    refine_budget: usize,
    seed_steps: u64,
) -> u64 {
    let n_s = footprint.n_states as u64;
    let n_u = footprint.n_actions as u64;
    let d_a = footprint.max_degree_a as u64;
    let d_b = footprint.max_degree_b as u64;
    let k = beam as u64;
    let h = horizon as u64;

    // C1 telemetry walk: nnz(A) + nnz(B) <= N_S·d_A + N_U·N_S·d_B.
    let fp_walk = n_s
        .saturating_mul(d_a)
        .saturating_add(n_s.saturating_mul(n_u).saturating_mul(d_b));
    // C2: push-forward + condition + normalise/evidence.
    let filter = n_s.saturating_mul(d_a + d_b + 2);
    // C8: (children ≤ K·N_U·H) + seed steps + refinement budget, × per-step bound.
    let steps = k
        .saturating_mul(n_u)
        .saturating_mul(h)
        .saturating_add(seed_steps)
        .saturating_add(refine_budget as u64);
    let beam = steps.saturating_mul(child_step_bound(footprint));
    // C7: at most two events (transition + likelihood), each on full-support beliefs.
    let learn = n_s.saturating_mul(5 * (d_a + d_b) + 33);
    // C5/C6: softmax + action marginal + audits over K candidates.
    let select = k.saturating_mul(n_u + 8);

    fp_walk
        .saturating_add(filter)
        .saturating_add(beam)
        .saturating_add(learn)
        .saturating_add(select)
}

impl CycleWork {
    /// Total structural visits measured (bounded) this cycle.
    #[inline]
    pub fn total_entries(&self) -> u64 {
        self.footprint_entries
            .saturating_add(self.filter_entries)
            .saturating_add(self.beam_entries)
            .saturating_add(self.learn_entries)
            .saturating_add(self.select_entries)
    }

    /// The closed-form Theorem 9 bound $W$ for this cycle's design budgets
    /// (`paper.md` §10; linear in the support scale $n$).
    #[inline]
    pub fn theorem9_bound(&self) -> u64 {
        theorem9_bound(
            &self.footprint,
            self.beam,
            self.horizon,
            self.refine_budget,
            self.seed_steps,
        )
    }

    /// Whether the measured cycle stayed inside the Theorem 9 bound (always `true` for
    /// counts produced by [`crate::engine::Engine::step`]; asserted in §H).
    #[inline]
    pub fn within_theorem9_bound(&self) -> bool {
        self.total_entries() <= self.theorem9_bound()
    }

    /// Latency corollary: `per_visit_wcet * theorem9_bound()` seconds — the cycle's
    /// worst-case latency on a platform whose per-visit WCET is `per_visit_wcet`.
    ///
    /// Returns `f64::INFINITY` for a non-finite or negative `per_visit_wcet`.
    #[inline]
    pub fn latency_bound_seconds(&self, per_visit_wcet: f64) -> f64 {
        if per_visit_wcet.is_finite() && per_visit_wcet >= 0.0 {
            per_visit_wcet * self.theorem9_bound() as f64
        } else {
            f64::INFINITY
        }
    }

    /// Visits per unit support scale $W / n$ — a size-independent constant for a fixed
    /// design ($K, H, N_U, d$), i.e. the empirical shape of linearity (§H).
    #[inline]
    pub fn visits_per_support_unit(&self) -> f64 {
        let n = self.footprint.support_scale().max(1) as f64;
        self.total_entries() as f64 / n
    }
}

/// Derives a [`ModelFootprint`] from any read-only generative model by counting the
/// stored sparse rows (the same numbers [`crate::model::SparseGenerativeModel::footprint`]
/// reports for the concrete type).
pub fn footprint_of<M: GenerativeModel + ?Sized>(model: &M) -> ModelFootprint {
    let a_rows = model.likelihood().rows();
    let nnz_a: usize = a_rows.iter().map(Vec::len).sum();
    let max_degree_a: usize = a_rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut nnz_b = 0usize;
    let mut max_degree_b = 0usize;
    for u in 0..model.n_actions() {
        if let Ok(rows) = model.try_transition(u) {
            nnz_b += rows.rows().iter().map(Vec::len).sum::<usize>();
            max_degree_b = max_degree_b.max(rows.rows().iter().map(Vec::len).max().unwrap_or(0));
        }
    }
    ModelFootprint {
        n_states: model.n_states(),
        n_observations: model.n_observations(),
        n_actions: model.n_actions(),
        n_policies: model.n_policies(),
        max_degree_a,
        max_degree_b,
        nnz_a,
        nnz_b,
        nnz_d: model.initial_ref().nnz(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::line_world;

    #[test]
    fn footprint_of_matches_concrete_footprint() {
        let m = line_world(7, 6, 0.15, 0).unwrap();
        assert_eq!(footprint_of(&m), m.footprint());
    }

    #[test]
    fn theorem9_bound_is_affine_in_support() {
        // Line worlds: nnz and degrees are affine in N_S, so W must be affine too
        // (zero second difference) — the closed form of Theorem 9.
        let sizes = [50usize, 100, 200, 400, 800];
        let bounds: Vec<u64> = sizes
            .iter()
            .map(|&n| {
                let m = line_world(n, n - 1, 0.15, 0).unwrap();
                theorem9_bound(&m.footprint(), 8, 3, 0, 0)
            })
            .collect();
        // Affine in N_S: first differences over doubling sizes must themselves double.
        let d1: Vec<i128> = bounds
            .windows(2)
            .map(|w| w[1] as i128 - w[0] as i128)
            .collect();
        for pair in d1.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            // b = 2a exactly for an affine sequence on doubling abscissae (up to the
            // integer rounding of none — all terms are integers).
            assert_eq!(b, 2 * a, "W must be affine in N_S: differences {d1:?}");
        }
        // W/n band and strict sub-quadraticity.
        for (&n, &w) in sizes.iter().zip(&bounds) {
            let per_unit = w as f64 / (n as f64 * 2.0 + 2.0); // n = N_S + N_O + N_U = 2n + 2
            assert!(
                per_unit > 10.0 && per_unit < 500.0,
                "W/n out of band at n={n}: {w}"
            );
        }
        for w in bounds.windows(2) {
            assert!(w[1] > w[0]);
            assert!(w[1] < 4 * w[0]);
        }
    }

    #[test]
    fn latency_corollary_scales_with_wcet() {
        let m = line_world(10, 9, 0.1, 0).unwrap();
        let fp = m.footprint();
        let w = theorem9_bound(&fp, 8, 3, 0, 0);
        let work = CycleWork {
            footprint: fp,
            footprint_entries: 0,
            filter_entries: 0,
            beam_steps: 0,
            seed_steps: 0,
            beam_entries: 0,
            learn_events: 0,
            learn_entries: 0,
            select_entries: 0,
            candidates: 0,
            beam: 8,
            horizon: 3,
            refine_budget: 0,
        };
        assert_eq!(work.theorem9_bound(), w);
        assert!((work.latency_bound_seconds(2e-9) - 2e-9 * w as f64).abs() < 1e-15);
        assert!(work.latency_bound_seconds(f64::NAN).is_infinite());
        assert!(work.within_theorem9_bound());
    }
}
