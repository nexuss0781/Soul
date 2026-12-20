//! Deterministic operation counters for staged meta-cognition proposals.
//!
//! These counters measure work, not wall-clock time. They are deliberately
//! separate from `engine::OperationCount`: the latter is a frozen compatibility
//! report for the contractual tempering, estimator, and effort kernels, while
//! this report also covers detector searches, refits, copies, and journal replay.

/// Counted work performed by one interconnect operation.
///
/// `total()` sums the component operation counters. `replayed_frames` is kept
/// separate because restore replays each frame once and also performs that
/// frame's component work; `total_including_replay()` adds the frame-level
/// replay count explicitly for restore accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkReport {
    /// C1–C9 frame-step attempts, including attempts that return an error.
    pub engine_steps: usize,
    /// Heap pops performed by C5 maximum searches.
    pub detector_search_visits: usize,
    /// Nodes visited by C5 alarm queries.
    pub alarm_visits: usize,
    /// Residual elements visited by C2 tempo estimation.
    pub tempo_sample_visits: usize,
    /// Label/margin elements visited by C6 calibration fitting.
    pub calibrator_sample_visits: usize,
    /// Sample elements visited by C3 estimator fits and audits.
    pub estimator_sample_visits: usize,
    /// Comparisons made by the estimator's median selection.
    pub estimator_order_comparisons: usize,
    /// Elements copied into estimator scratch buffers, staged clones of the
    /// bounded C3 window, and full-window element shifts.
    pub estimator_copy_items: usize,
    /// Elements materialized from append-only C2/C6 histories.
    pub history_copy_items: usize,
    /// Detector nodes copied while forking staged path-copying trees.
    pub detector_copy_nodes: usize,
    /// History chunk elements copied while appending to a shared tail.
    pub history_fork_items: usize,
    /// C7 label-application attempts.
    pub teacher_label_ops: usize,
    /// Journal frames replayed by a restore; zero for a staged proposal.
    pub replayed_frames: usize,
}

impl WorkReport {
    pub(crate) const EMPTY: Self = Self {
        engine_steps: 0,
        detector_search_visits: 0,
        alarm_visits: 0,
        tempo_sample_visits: 0,
        calibrator_sample_visits: 0,
        estimator_sample_visits: 0,
        estimator_order_comparisons: 0,
        estimator_copy_items: 0,
        history_copy_items: 0,
        detector_copy_nodes: 0,
        history_fork_items: 0,
        teacher_label_ops: 0,
        replayed_frames: 0,
    };

    /// Sum component work, excluding the separate journal-frame counter.
    pub const fn total(&self) -> usize {
        self.engine_steps
            .saturating_add(self.detector_search_visits)
            .saturating_add(self.alarm_visits)
            .saturating_add(self.tempo_sample_visits)
            .saturating_add(self.calibrator_sample_visits)
            .saturating_add(self.estimator_sample_visits)
            .saturating_add(self.estimator_order_comparisons)
            .saturating_add(self.estimator_copy_items)
            .saturating_add(self.history_copy_items)
            .saturating_add(self.detector_copy_nodes)
            .saturating_add(self.history_fork_items)
            .saturating_add(self.teacher_label_ops)
    }

    /// Component work plus one explicitly counted unit per replayed frame.
    pub const fn total_including_replay(&self) -> usize {
        self.total().saturating_add(self.replayed_frames)
    }

    /// Add two reports, saturating rather than wrapping at `usize::MAX`.
    pub const fn plus(self, other: &Self) -> Self {
        Self {
            engine_steps: self.engine_steps.saturating_add(other.engine_steps),
            detector_search_visits: self
                .detector_search_visits
                .saturating_add(other.detector_search_visits),
            alarm_visits: self.alarm_visits.saturating_add(other.alarm_visits),
            tempo_sample_visits: self
                .tempo_sample_visits
                .saturating_add(other.tempo_sample_visits),
            calibrator_sample_visits: self
                .calibrator_sample_visits
                .saturating_add(other.calibrator_sample_visits),
            estimator_sample_visits: self
                .estimator_sample_visits
                .saturating_add(other.estimator_sample_visits),
            estimator_order_comparisons: self
                .estimator_order_comparisons
                .saturating_add(other.estimator_order_comparisons),
            estimator_copy_items: self
                .estimator_copy_items
                .saturating_add(other.estimator_copy_items),
            history_copy_items: self
                .history_copy_items
                .saturating_add(other.history_copy_items),
            detector_copy_nodes: self
                .detector_copy_nodes
                .saturating_add(other.detector_copy_nodes),
            history_fork_items: self
                .history_fork_items
                .saturating_add(other.history_fork_items),
            teacher_label_ops: self
                .teacher_label_ops
                .saturating_add(other.teacher_label_ops),
            replayed_frames: self.replayed_frames.saturating_add(other.replayed_frames),
        }
    }

    /// Whether every counter is within the corresponding declared bound.
    pub const fn within_budget(&self, budget: &Self) -> bool {
        self.engine_steps <= budget.engine_steps
            && self.detector_search_visits <= budget.detector_search_visits
            && self.alarm_visits <= budget.alarm_visits
            && self.tempo_sample_visits <= budget.tempo_sample_visits
            && self.calibrator_sample_visits <= budget.calibrator_sample_visits
            && self.estimator_sample_visits <= budget.estimator_sample_visits
            && self.estimator_order_comparisons <= budget.estimator_order_comparisons
            && self.estimator_copy_items <= budget.estimator_copy_items
            && self.history_copy_items <= budget.history_copy_items
            && self.detector_copy_nodes <= budget.detector_copy_nodes
            && self.history_fork_items <= budget.history_fork_items
            && self.teacher_label_ops <= budget.teacher_label_ops
            && self.replayed_frames <= budget.replayed_frames
    }

    /// Declare a conservative per-proposal budget from retained-state sizes.
    ///
    /// `history_frames` is the number of committed C1 frames before the
    /// proposal, `teacher_labels` is the number of retained C7 labels, and
    /// `estimator_samples` is the bounded C3 window size (at most 1000 in the
    /// engine). `change_point_refit` conservatively reserves the full refit
    /// scans even when an early refusal performs fewer. A detached C7 preview
    /// sets `detached_teacher_label`, performs no C1 detector or estimator
    /// fit work, and still clones the bounded C3 window.
    ///
    /// The detector term is exactly its pinned `max(64 log²(t), t/8)` cap.
    /// Consequently this is an honest budget, **not** a universal sublinear
    /// claim: both that cap and a successful refit can be linear in history.
    pub fn proposal_budget(
        history_frames: usize,
        teacher_labels: usize,
        estimator_samples: usize,
        change_point_refit: bool,
        detached_teacher_label: bool,
    ) -> Self {
        if detached_teacher_label {
            return Self {
                teacher_label_ops: 1,
                // Two append-only histories (label and margin), one bounded
                // tail chunk each.
                history_fork_items: 2 * (super::engine::HISTORY_CHUNK - 1),
                // Staging still deep-clones the bounded C3 window; applying
                // the label itself performs no estimator fit work.
                estimator_copy_items: estimator_samples,
                ..Self::EMPTY
            };
        }

        let t = history_frames.saturating_add(1);
        let detector_cap = ((64.0 * (t as f64).log2().powi(2)) as usize).max(t / 8);
        // Each Li Chao side walks at most one node per machine-word bit plus
        // the root. This is a bound on queries, not on the separate maximum
        // search above.
        let word_nodes = usize::BITS as usize + 1;
        let alarm_cap = 2 * word_nodes;
        // A tempo estimate has one finite-check pass, one initial-moments
        // pass, two endpoint evaluations, 77 golden-section iterations, and
        // one final-moments pass: at most 82 residual passes. See
        // tempo::MAX_ESTIMATE_RESIDUAL_PASSES.
        let tempo_cap = if change_point_refit {
            super::tempo::MAX_ESTIMATE_RESIDUAL_PASSES.saturating_mul(t)
        } else {
            0
        };
        // Calibration validation/copy passes plus at most 1024 bracket
        // evaluations and 200 bisection evaluations are below 2048 visits per
        // retained label. The cap is intentionally conservative and includes
        // refused fits as well as successful ones.
        let calibrator_cap = if change_point_refit {
            2048_usize.saturating_mul(teacher_labels)
        } else {
            0
        };
        // One main fit and two half-window audits visit at most 2n samples;
        // 512 passes per sample is a conservative bound for each fit. Median
        // selection comparisons and scratch copies are accounted separately.
        let estimator_cap = 1024_usize.saturating_mul(estimator_samples);
        // One select pass on m elements performs at most m(m+1) comparisons:
        // a partition round compares each remaining element at most twice,
        // and each round leaves a strictly smaller side to recurse into. The
        // main fit's pass plus the two half-window audit passes therefore
        // stay below 2n², so 4n² is a conservative allowance.
        let comparison_cap = 4_usize
            .saturating_mul(estimator_samples)
            .saturating_mul(estimator_samples);
        // Each fit copies at most 2n items (median scratch plus squared
        // deviations): one main fit and two half-window audits sum to 4n.
        // Staging additionally deep-clones the window (at most n) and a full
        // window shifts one element out on the step (at most n).
        let estimator_copy_cap = 6_usize.saturating_mul(estimator_samples);
        let history_cap = if change_point_refit {
            t.saturating_add(2_usize.saturating_mul(teacher_labels))
        } else {
            0
        };
        Self {
            engine_steps: 1,
            detector_search_visits: detector_cap,
            alarm_visits: alarm_cap,
            tempo_sample_visits: tempo_cap,
            calibrator_sample_visits: calibrator_cap,
            estimator_sample_visits: estimator_cap,
            estimator_order_comparisons: comparison_cap,
            estimator_copy_items: estimator_copy_cap,
            history_copy_items: history_cap,
            // Two fixed-width Li Chao insertions can each visit a quadratic
            // number of canonical/path nodes in the worst case. Twice the
            // squared word-node count plus one block-tree path is a
            // conservative implementation bound, checked directly by the
            // staged copy-bound test; it is not a claim that detector search
            // itself is constant work.
            detector_copy_nodes: 2 * word_nodes * word_nodes + word_nodes,
            // One increment history and, conservatively, a same-frame teacher
            // label/margin pair; each shared tail has at most 63 old items.
            history_fork_items: 3 * (super::engine::HISTORY_CHUNK - 1),
            teacher_label_ops: 1,
            replayed_frames: 0,
        }
    }
}

thread_local! {
    static COUNTERS: std::cell::Cell<WorkReport> = const { std::cell::Cell::new(WorkReport::EMPTY) };
}

pub(crate) fn reset() {
    COUNTERS.with(|counters| counters.set(WorkReport::EMPTY));
}

pub(crate) fn snapshot() -> WorkReport {
    COUNTERS.with(std::cell::Cell::get)
}

fn update(update: impl FnOnce(&mut WorkReport)) {
    COUNTERS.with(|counters| {
        let mut current = counters.get();
        update(&mut current);
        counters.set(current);
    });
}

pub(crate) fn record_detector_search(visits: usize) {
    update(|work| {
        work.detector_search_visits = work.detector_search_visits.saturating_add(visits);
    });
}

pub(crate) fn record_alarm_visits(visits: usize) {
    update(|work| work.alarm_visits = work.alarm_visits.saturating_add(visits));
}

pub(crate) fn record_detector_copy() {
    update(|work| work.detector_copy_nodes = work.detector_copy_nodes.saturating_add(1));
}

pub(crate) fn record_tempo_visit() {
    update(|work| work.tempo_sample_visits = work.tempo_sample_visits.saturating_add(1));
}

pub(crate) fn record_calibrator_visit() {
    update(|work| {
        work.calibrator_sample_visits = work.calibrator_sample_visits.saturating_add(1);
    });
}

pub(crate) fn record_estimator_visit() {
    update(|work| work.estimator_sample_visits = work.estimator_sample_visits.saturating_add(1));
}

pub(crate) fn record_estimator_comparison() {
    update(|work| {
        work.estimator_order_comparisons = work.estimator_order_comparisons.saturating_add(1);
    });
}

pub(crate) fn record_estimator_copy() {
    update(|work| work.estimator_copy_items = work.estimator_copy_items.saturating_add(1));
}

pub(crate) fn record_estimator_copies(items: usize) {
    update(|work| work.estimator_copy_items = work.estimator_copy_items.saturating_add(items));
}

pub(crate) fn record_history_copy(items: usize) {
    update(|work| work.history_copy_items = work.history_copy_items.saturating_add(items));
}

pub(crate) fn record_history_fork(items: usize) {
    update(|work| work.history_fork_items = work.history_fork_items.saturating_add(items));
}

pub(crate) fn record_teacher_label() {
    update(|work| work.teacher_label_ops = work.teacher_label_ops.saturating_add(1));
}
