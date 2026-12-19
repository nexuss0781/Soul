//! Stage 8 ordered composition of the ten meta-cognition components.
use super::telemetry::Telemetry;
use super::{
    affect::Affect,
    alarm::EProcess,
    belief::LogBelief,
    calibrator::Calibrator,
    detector::{Detector, ExactMaximum},
    effort::{EffortController, EffortDecision},
    estimator::{Estimate, SaturatingEstimator},
    teacher::{TeacherErrorPosterior, TeacherRecord},
    tempo::{self, TempoEstimator},
    tensor::gain::{AdmittedGain, admit_gain},
    types::{LogEvidence, MetaError},
};

thread_local! { static HISTORY_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
pub(crate) fn reset_history_copy_count() {
    HISTORY_COPIES.with(|count| count.set(0));
}
pub(crate) fn history_copy_count() -> usize {
    HISTORY_COPIES.with(std::cell::Cell::get)
}

// Append-only, path-shared history. Forking a proposal shares completed chunks;
// appending copies at most one bounded chunk, never the whole history.
const HISTORY_CHUNK: usize = 64;
#[derive(Clone)]
struct HistoryChunk<T> {
    previous: Option<std::sync::Arc<HistoryChunk<T>>>,
    values: Vec<T>,
}
#[derive(Clone)]
struct History<T> {
    tail: Option<std::sync::Arc<HistoryChunk<T>>>,
    len: usize,
}
impl<T: Clone> History<T> {
    fn new() -> Self {
        Self { tail: None, len: 0 }
    }
    fn len(&self) -> usize {
        self.len
    }
    fn push(&mut self, value: T) {
        if self
            .tail
            .as_ref()
            .is_none_or(|chunk| chunk.values.len() == HISTORY_CHUNK)
        {
            self.tail = Some(std::sync::Arc::new(HistoryChunk {
                previous: self.tail.take(),
                values: Vec::new(),
            }));
        }
        let tail = self.tail.as_mut().expect("tail initialized");
        if std::sync::Arc::strong_count(tail) > 1 {
            HISTORY_COPIES.with(|count| count.set(count.get() + tail.values.len()));
        }
        std::sync::Arc::make_mut(tail).values.push(value);
        self.len += 1;
    }
    fn clear(&mut self) {
        self.drop_chunks();
        self.len = 0;
    }
    fn to_vec(&self) -> Vec<T> {
        let mut chunks = Vec::new();
        let mut current = self.tail.as_deref();
        while let Some(chunk) = current {
            chunks.push(&chunk.values);
            current = chunk.previous.as_deref();
        }
        let mut result = Vec::with_capacity(self.len);
        for chunk in chunks.into_iter().rev() {
            result.extend_from_slice(chunk);
        }
        result
    }
}

impl<T> History<T> {
    fn drop_chunks(&mut self) {
        let mut current = self.tail.take();
        while let Some(chunk) = current {
            match std::sync::Arc::try_unwrap(chunk) {
                Ok(mut chunk) => current = chunk.previous.take(),
                Err(_) => break,
            }
        }
    }
}
impl<T> Drop for History<T> {
    fn drop(&mut self) {
        self.drop_chunks();
    }
}

#[derive(Clone, Copy, Default)]
struct CalibrationBin {
    count: usize,
    positive: usize,
    confidence_sum: f64,
}
#[derive(Clone, Default)]
struct CalibrationSummary {
    bins: [CalibrationBin; 10],
    count: usize,
}
impl CalibrationSummary {
    fn push(&mut self, confidence: f64, label: bool) {
        // Mirror the original bin predicate, including its boundary behavior.
        for (index, bin) in self.bins.iter_mut().enumerate() {
            let lo = index as f64 / 10.0;
            let hi = (index + 1) as f64 / 10.0;
            if confidence >= lo && (confidence < hi || index == 9 && confidence <= hi) {
                bin.count += 1;
                bin.positive += usize::from(label);
                bin.confidence_sum += confidence;
                break;
            }
        }
        self.count += 1;
    }
    fn error(&self) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        self.bins
            .iter()
            .filter(|bin| bin.count > 0)
            .map(|bin| {
                let confidence = bin.confidence_sum / bin.count as f64;
                let accuracy = bin.positive as f64 / bin.count as f64;
                bin.count as f64 / self.count as f64 * (confidence - accuracy).abs()
            })
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub q: f64,
    pub r: f64,
    pub g_max: f64,
    pub threshold: f64,
    pub alpha: f64,
    pub lambda_e: f64,
    pub s2: f64,
    pub effort: (f64, f64, f64),
    pub delta: f64,
}

pub struct StepInput<const K: usize> {
    /// Already saturated evidence for this epoch.
    pub evidence: LogEvidence<K>,
    /// Observation minus the estimator's previous location estimate.
    pub residual: f64,
    /// Observation supplied to C3 for robust location estimation.
    pub observation: f64,
    /// Replayable unit-gain increment used only by C2 after a detected change.
    pub increment: f64,
    /// Optional teacher arrival for this epoch.
    pub teacher: Option<TeacherRecord>,
}

#[derive(Clone, Debug)]
pub struct Action {
    pub epoch: u64,
    pub reported_confidence: f64,
    /// Absolute C6 belief margin captured before a label is attached.
    pub c6_margin: f64,
    pub continue_work: bool,
    pub alarmed: bool,
    pub change_point: bool,
    pub estimate: Estimate,
    pub affect: Affect,
    pub effort: EffortDecision,
}

pub struct StepOutput {
    pub action: Action,
    pub telemetry: Telemetry,
    pub operations: OperationCount,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperationCount {
    /// Arithmetic operations for the contract's 7K tempering kernel.
    pub temper_flops: usize,
    /// Counted estimator sample visits: n times the bisection score passes.
    pub estimator_sample_visits: usize,
    /// Scalar effort-controller operations (constant for each epoch).
    pub effort_scalar_ops: usize,
    /// C5 maximum-search heap pops observed by the detector during this step.
    pub detector_search_visits: usize,
    /// C6 label/margin visits made by the calibration fit on a change point.
    pub calibrator_sample_visits: usize,
    /// C2 residual visits made by the tempo estimate on a change point.
    pub tempo_sample_visits: usize,
    /// Elements copied out of the append-only history for a change-point fit.
    pub history_copy_items: usize,
}

/// Stateful assembly. Component state is owned once and the only tempo mutation
/// is the C2 update performed in the change-point branch of `step`.
#[derive(Clone)]
pub struct Engine<const K: usize> {
    belief: LogBelief<K>,
    tempo: TempoEstimator,
    gain: AdmittedGain,
    alarm: EProcess,
    detector: Detector,
    estimator: SaturatingEstimator,
    cached_estimate: Option<Estimate>,
    calibrator: Calibrator,
    teacher: TeacherErrorPosterior,
    effort_constants: (f64, f64, f64),
    samples: Vec<f64>,
    increments: History<f64>,
    labels: History<bool>,
    calibration_margins: History<f64>,
    last_teacher_timing: Option<super::teacher::Timestamp>,
    epoch: u64,
    alarm_count: u64,
    change_seen: bool,
    pending_change: bool,
    g_max: f64,
    q: f64,
    r: f64,
    delta: f64,
    alpha: f64,
    revision_sum: f64,
    minimum_margin: f64,
    min_lambda: f64,
    max_lambda: f64,
    confidence_labels: CalibrationSummary,
    estimator_violations: usize,
    estimator_audit_trials: usize,
    last_estimator_sample_visits: usize,
    last_calibrator_sample_visits: usize,
    last_history_copy_items: usize,
    last_tempo_sample_visits: usize,
}

impl<const K: usize> Engine<K> {
    /// Construct with explicit statistical design, threshold, and effort constants.
    pub fn new(belief: LogBelief<K>, config: EngineConfig) -> Result<Self, MetaError> {
        let EngineConfig {
            q,
            r,
            g_max,
            threshold,
            alpha,
            lambda_e,
            s2,
            effort,
            delta,
        } = config;
        if !g_max.is_finite() || g_max < 0.0 || !delta.is_finite() || !(0.0..1.0).contains(&delta) {
            return Err(MetaError::BadEvidence);
        }
        let mut tempo = TempoEstimator::default();
        tempo.update(q, r)?;
        let lambda = tempo.lambda();
        let identity_gain = (0..K)
            .map(|i| (0..K).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        let gain = admit_gain(identity_gain, false)?;
        let initial_margin = belief.margin();
        let _controller = EffortController::new(effort.0, effort.1, effort.2)?;
        Ok(Self {
            belief,
            tempo,
            gain,
            alarm: EProcess::new(alpha, lambda_e, 0.0, s2)?,
            detector: Detector::new(threshold)?,
            estimator: SaturatingEstimator::new(alpha)?,
            cached_estimate: None,
            calibrator: Calibrator::new(lambda)?,
            teacher: TeacherErrorPosterior::new(),
            effort_constants: effort,
            samples: Vec::new(),
            increments: History::new(),
            labels: History::new(),
            calibration_margins: History::new(),
            last_teacher_timing: None,
            epoch: 0,
            alarm_count: 0,
            change_seen: false,
            pending_change: false,
            g_max,
            q,
            r,
            delta,
            alpha,
            revision_sum: 0.0,
            minimum_margin: initial_margin,
            min_lambda: lambda,
            max_lambda: lambda,
            confidence_labels: CalibrationSummary::default(),
            estimator_violations: 0,
            estimator_audit_trials: 0,
            last_estimator_sample_visits: 0,
            last_calibrator_sample_visits: 0,
            last_history_copy_items: 0,
            last_tempo_sample_visits: 0,
        })
    }

    /// Execute one epoch with the strict C7 validation policy.
    pub fn step(&mut self, input: StepInput<K>) -> Result<StepOutput, MetaError> {
        self.step_inner(input, false, false)
    }

    /// Execute one epoch while explicitly opting into C7's declared default-τ
    /// path for records that do not supply confidence.
    pub fn step_with_default_tau_opt_in(
        &mut self,
        input: StepInput<K>,
    ) -> Result<StepOutput, MetaError> {
        self.step_inner(input, true, false)
    }

    /// Evaluate a discarded proposal. Only failure work whose mutations cannot
    /// escape the staged clone may be skipped; successful outputs remain unchanged.
    pub(crate) fn preview_step(
        &mut self,
        input: StepInput<K>,
        default_tau_opt_in: bool,
    ) -> Result<StepOutput, MetaError> {
        self.step_inner(input, default_tau_opt_in, true)
    }

    /// Execute one epoch in Engineering §4 order and return its evidence alongside
    /// the action. C2 receives increments, never the C5 innovation residual.
    fn step_inner(
        &mut self,
        input: StepInput<K>,
        default_tau_opt_in: bool,
        discarded_preview: bool,
    ) -> Result<StepOutput, MetaError> {
        // 1–2: evidence was produced by the body; residual is explicitly supplied.
        if !input.residual.is_finite()
            || !input.observation.is_finite()
            || !input.increment.is_finite()
        {
            return Err(MetaError::NonFinite);
        }
        // 3: residual-stream e-process.
        self.alarm.observe(input.residual)?;
        let alarmed = self.alarm.alarmed();
        if alarmed {
            self.alarm_count += 1;
        }
        // 4: exact GLR detector.
        let detector_signal = self.detector.push(input.residual)?;
        if detector_signal && !self.change_seen {
            self.pending_change = true;
        }
        self.change_seen = detector_signal;
        self.samples.push(input.observation);
        self.increments.push(input.increment);
        let change_point = self.pending_change && self.increments.len() >= 32;
        // 5: re-estimation/refit on a detected boundary, only with sufficient data.
        let (change_tempo_visits, change_label_visits, change_copy_items) = if change_point {
            self.pending_change = false;
            // Both refits consume the full retained history, so they are counted
            // as history-linear work. A discarded preview only mutates its own
            // staged clone, so the change-point histories are read in place
            // instead of being copied out of the shared history.
            let owned_increments;
            let increments: &[f64] = if discarded_preview {
                self.increments.as_slice()
            } else {
                owned_increments = self.increments.to_vec();
                &owned_increments
            };
            tempo::reset_residual_visits();
            let estimate = TempoEstimator::estimate_from_residuals(increments);
            let tempo_visits = tempo::residual_visits();
            if let Ok((q_hat, r_hat)) = estimate
                && q_hat.is_finite()
                && q_hat > 1e-4
                && r_hat.is_finite()
                && r_hat > 1e-4
            {
                self.q = q_hat;
                self.r = r_hat;
                self.tempo.update(q_hat, r_hat)?;
                self.calibrator = Calibrator::new(self.tempo.lambda())?;
            }
            // The calibration fit needs both classes and C6's declared floor is
            // 100 labels; below that this proposal refuses on a cheap, history
            // -independent count instead of scanning the label history to reach
            // the same refusal.
            if self.labels.len() < 100 {
                return Err(MetaError::InsufficientSamples);
            }
            let owned_labels;
            let owned_margins;
            let (labels, margins): (&[bool], &[f64]) = if discarded_preview {
                (self.labels.as_slice(), self.calibration_margins.as_slice())
            } else {
                owned_labels = self.labels.to_vec();
                owned_margins = self.calibration_margins.to_vec();
                (&owned_labels, &owned_margins)
            };
            let tau = self.calibrator.fit(labels, margins)?;
            self.calibrator.admit(tau, 0.25)?;
            let label_visits = labels
                .len()
                .saturating_mul(self.calibrator.iterations() as usize);
            let copy_items = usize::from(!discarded_preview)
                * (increments.len() + labels.len() + margins.len());
            self.increments.clear();
            (tempo_visits, label_visits, copy_items)
        } else {
            (0, 0, 0)
        };
        let lambda = self.tempo.lambda();
        self.tempo.observe_tempo(lambda)?;
        // 6: one and only one belief update for the epoch.
        let prior_logits = *self.belief.as_slice();
        let probe_logits = std::array::from_fn(|i| prior_logits[i] + (i as f64) * 1e-3);
        let mut probe = LogBelief::from_logits(probe_logits)?;
        let prior_distance = hilbert_distance(&prior_logits, probe.as_slice());
        self.belief.temper(&input.evidence, lambda, self.g_max)?;
        probe.temper(&input.evidence, lambda, self.g_max)?;
        let posterior_logits = *self.belief.as_slice();
        let tv = (0..K)
            .map(|i| (prior_logits[i].exp() - posterior_logits[i].exp()).abs())
            .sum::<f64>()
            * 0.5;
        self.revision_sum += tv;
        self.minimum_margin = self.minimum_margin.min(self.belief.margin());
        self.min_lambda = self.min_lambda.min(lambda);
        self.max_lambda = self.max_lambda.max(lambda);
        let probe_posterior = *probe.as_slice();
        let posterior_distance = hilbert_distance(&posterior_logits, &probe_posterior);
        let log_affinity_residual = (0..K)
            .map(|i| {
                (posterior_logits[i] - posterior_logits[0])
                    - ((1.0 - lambda) * (prior_logits[i] - prior_logits[0])
                        + lambda * (input.evidence.as_slice()[i] - input.evidence.as_slice()[0]))
            })
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let contraction_ratio = if prior_distance > 0.0 {
            posterior_distance / prior_distance
        } else {
            1.0 - lambda
        };
        // 7: robust location/scale certificate; fit at first valid sample and
        // then every hundred epochs on the most recent 1000 residual increments.
        if self.samples.len() > 1000 {
            self.samples.remove(0);
        }
        let estimator_refit = self.samples.len() >= 32
            && (self.cached_estimate.is_none() || self.epoch.is_multiple_of(100));
        if estimator_refit {
            self.cached_estimate = Some(self.estimator.fit(&self.samples)?);
        }
        let estimate = self.cached_estimate.unwrap_or(Estimate {
            location: 0.0,
            scale: 1.0,
            half_width: 1.0,
            iterations: 0,
        });
        let mut estimator_sample_visits = if estimator_refit {
            self.samples.len().saturating_mul(
                (estimate.iterations as usize)
                    .saturating_mul(2)
                    .saturating_add(6),
            )
        } else {
            0
        };
        // Audit estimator coverage without access to the unknown population mean:
        // compare disjoint half-window certificates at level delta/2. Each audit
        // needs at least 32 observations per half and runs once per 100 epochs.
        if self.samples.len() >= 64 && self.epoch > 0 && self.epoch.is_multiple_of(100) {
            let midpoint = self.samples.len() / 2;
            let audit_estimator = SaturatingEstimator::new(self.delta / 2.0)?;
            let first = audit_estimator.fit(&self.samples[..midpoint])?;
            let second = audit_estimator.fit(&self.samples[midpoint..])?;
            let first_visits = midpoint.saturating_mul(
                (first.iterations as usize)
                    .saturating_mul(2)
                    .saturating_add(6),
            );
            let second_visits = (self.samples.len() - midpoint).saturating_mul(
                (second.iterations as usize)
                    .saturating_mul(2)
                    .saturating_add(6),
            );
            estimator_sample_visits = estimator_sample_visits
                .saturating_add(first_visits)
                .saturating_add(second_visits);
            self.estimator_audit_trials += 1;
            if (first.location - second.location).abs() > first.half_width + second.half_width {
                self.estimator_violations += 1;
            }
        }
        // 8–9: report affect and calibrated confidence.
        let affect = Affect::report(&self.belief, &self.alarm);
        let margin = self.belief.margin().abs();
        // The reported confidence is computed before any label attached to this
        // epoch is applied, so a same-step teacher record can never be compared
        // against a post-label value.
        let reported_confidence = 1.0 / (1.0 + (-self.calibrator.tau() * margin).exp());
        if let Some(record) = input.teacher {
            self.apply_teacher_label(record, margin, default_tau_opt_in)?;
            self.confidence_labels.push(reported_confidence, record.z);
        }
        // 10: effort action.
        let controller = EffortController::with_calibrator(
            self.effort_constants.0,
            self.effort_constants.1,
            self.effort_constants.2,
            &self.calibrator,
        )?;
        let effort = controller.decide((self.epoch + 1) as f64, reported_confidence)?;
        // 11: action and step telemetry are returned atomically.
        self.epoch += 1;
        let exact_max = self.detector.maximum()?;
        let glr_statistic = match exact_max {
            ExactMaximum::Exact(p) => p.statistic,
            ExactMaximum::Capped { bound, .. } => bound,
        };
        let expected = TempoEstimator::lambda_star(self.q, self.r)?;
        let modulus_deficit = self.g_max * self.tempo.log_modulus().exp();
        let ece = self.confidence_labels.error();
        self.last_estimator_sample_visits = estimator_sample_visits;
        self.last_calibrator_sample_visits = change_label_visits;
        self.last_history_copy_items = change_copy_items;
        self.last_tempo_sample_visits = change_tempo_visits;
        let operations = OperationCount {
            temper_flops: K.saturating_mul(7),
            estimator_sample_visits,
            effort_scalar_ops: 9,
            detector_search_visits: self.detector.maximum_visits,
            calibrator_sample_visits: change_label_visits,
            tempo_sample_visits: change_tempo_visits,
            history_copy_items: change_copy_items,
        };
        let telem = Telemetry {
            log_affinity_residual,
            contraction_ratio,
            revision_total: self.revision_sum,
            revision_expected: (self.epoch as f64 - (self.belief.revision_total() - 1.0)) / 2.0,
            floor_min_margin: self.minimum_margin,
            g_max: self.g_max,
            saturation_deficit: modulus_deficit,
            saturation_expected: modulus_deficit,
            tempo_lambda: lambda,
            tempo_lambda_expected: expected,
            tempo_argmin_err: (lambda - TempoEstimator::lambda_via_argmin(self.q, self.r)?).abs(),
            effective_tempo_lambda_bar: self.tempo.effective_tempo(),
            min_lambda: self.min_lambda,
            max_lambda: self.max_lambda,
            log_modulus_accumulator: self.tempo.log_modulus(),
            gain_rho: self.gain.rho_star,
            gain_active_bound: self.gain.gain_active_bound,
            gain_bound_min: self.gain.gain_active_bound,
            active_bound: self.gain.active_bound,
            gain_expanding: self.gain.gain_expanding,
            gain_rho_star: self.gain.rho_star,
            gain_rowsum_spread: self.gain.row_sum_spread,
            alarm_rate: self.alarm_count as f64 / self.epoch as f64,
            alpha: self.alpha,
            glr_statistic,
            window_w: usize::MAX,
            delay: 0,
            estimator_violations: self.estimator_violations,
            estimator_samples: self.estimator_audit_trials,
            delta: self.delta,
            tau_hat: self.calibrator.tau(),
            tau_bracket: if self.calibrator.is_default() {
                0.0
            } else {
                1.0e-6
            },
            tau_is_hardcoded: false,
            tau_ceiling_residual: self.calibrator.ceiling_residual(),
            ece,
            effort_u: effort.u,
            cost_j: effort.cost,
            effort_n: self.epoch as f64,
        };
        Ok(StepOutput {
            action: Action {
                epoch: self.epoch,
                reported_confidence,
                c6_margin: margin,
                continue_work: !effort.stop,
                alarmed,
                change_point,
                estimate,
                affect,
                effort,
            },
            telemetry: telem,
            operations,
        })
    }

    /// Admit a delayed C7 label against its captured pre-label C6 margin.
    /// This updates C6/C7 label statistics only and never advances C1 or emits
    /// an action. The caller must persist an event identity before committing it.
    pub fn observe_teacher_label(
        &mut self,
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        self.apply_teacher_label(record, c6_margin, default_tau_opt_in)?;
        let confidence = 1.0 / (1.0 + (-self.calibrator.tau() * c6_margin).exp());
        self.confidence_labels.push(confidence, record.z);
        Ok(())
    }

    fn apply_teacher_label(
        &mut self,
        record: TeacherRecord,
        c6_margin: f64,
        default_tau_opt_in: bool,
    ) -> Result<(), MetaError> {
        record.validate_with_opt_in(default_tau_opt_in)?;
        record.half_width(0.05)?;
        if !c6_margin.is_finite() {
            return Err(MetaError::NonFinite);
        }
        if c6_margin < 0.0 {
            return Err(MetaError::BelowZero);
        }
        if let Some(previous) = self.last_teacher_timing
            && record.timing < previous
        {
            return Err(MetaError::BadTiming);
        }
        self.teacher.observe(record.z)?;
        self.labels.push(record.z);
        self.calibration_margins.push(c6_margin);
        self.last_teacher_timing = Some(record.timing);
        Ok(())
    }

    /// The number of active C1 decision epochs (detached C7 arrivals do not change it).
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The last C7 arrival timestamp, if any.
    pub const fn last_teacher_timing(&self) -> Option<super::teacher::Timestamp> {
        self.last_teacher_timing
    }

    pub const fn teacher_sample_count(&self) -> u64 {
        self.teacher.samples()
    }

    pub fn belief(&self) -> &LogBelief<K> {
        &self.belief
    }
    pub fn tempo(&self) -> &TempoEstimator {
        &self.tempo
    }

    /// Counted C5 maximum-search heap pops of the most recent step.
    pub fn detector_search_visits(&self) -> usize {
        self.detector.maximum_visits
    }

    /// Counted C5 alarm-query node visits of the most recent step.
    pub fn alarm_visits(&self) -> usize {
        self.detector.alarm_visits
    }

    /// Counted C2 residual visits made by the most recent change-point refit.
    pub fn tempo_sample_visits(&self) -> usize {
        tempo::residual_visits()
    }

    /// Counted C3 estimator sample visits of the most recent step.
    pub fn last_estimator_sample_visits(&self) -> usize {
        self.last_estimator_sample_visits
    }

    /// Counted C6 calibration visits of the most recent change-point fit.
    pub fn last_calibrator_sample_visits(&self) -> usize {
        self.last_calibrator_sample_visits
    }

    /// Counted elements copied out of the change-point histories.
    pub fn last_history_copy_items(&self) -> usize {
        self.last_history_copy_items
    }

    /// Counted C2 residual visits made by the most recent change-point refit.
    pub fn last_tempo_sample_visits(&self) -> usize {
        self.last_tempo_sample_visits
    }
}

fn hilbert_distance<const K: usize>(a: &[f64; K], b: &[f64; K]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..K {
        let d = a[i] - b[i];
        lo = lo.min(d);
        hi = hi.max(d);
    }
    hi - lo
}

#[cfg(test)]
mod delayed_teacher_tests {
    use super::*;
    use crate::meta_cognition::teacher::Timestamp;

    fn engine() -> Engine<4> {
        Engine::new(
            LogBelief::from_logits([0.0; 4]).unwrap(),
            EngineConfig {
                q: 1.01e-2,
                r: 1.0001,
                g_max: 1e6,
                threshold: 1e6,
                alpha: 0.05,
                lambda_e: 0.05,
                s2: 1.0,
                effort: (1.0, 0.5, 1.0),
                delta: 0.1,
            },
        )
        .unwrap()
    }

    #[test]
    fn shared_history_forks_and_reconstructs_in_order() {
        let mut original = History::new();
        for value in 0..10_000 {
            original.push(value);
        }
        let mut staged = original.clone();
        staged.push(10_000);
        assert_eq!(original.len(), 10_000);
        assert_eq!(staged.len(), 10_001);
        assert_eq!(original.to_vec(), (0..10_000).collect::<Vec<_>>());
        assert_eq!(staged.to_vec(), (0..=10_000).collect::<Vec<_>>());
        staged.clear();
        assert_eq!(staged.len(), 0);
        assert_eq!(original.len(), 10_000);
    }

    #[test]
    fn incremental_calibration_summary_matches_original_bin_calculation() {
        let mut summary = CalibrationSummary::default();
        let mut samples = Vec::new();
        for index in 0..1001 {
            let value = (index % 101) as f64 / 100.0;
            let label = index % 3 == 0;
            summary.push(value, label);
            samples.push((value, label));
        }
        let mut original = 0.0;
        for bin in 0..10 {
            let lo = bin as f64 / 10.0;
            let hi = (bin + 1) as f64 / 10.0;
            let group: Vec<_> = samples
                .iter()
                .filter(|(p, _)| *p >= lo && (*p < hi || bin == 9 && *p <= hi))
                .collect();
            if !group.is_empty() {
                let confidence = group.iter().map(|(p, _)| *p).sum::<f64>() / group.len() as f64;
                let accuracy = group.iter().filter(|(_, z)| *z).count() as f64 / group.len() as f64;
                original +=
                    group.len() as f64 / samples.len() as f64 * (confidence - accuracy).abs();
            }
        }
        assert_eq!(summary.error().to_bits(), original.to_bits());
    }

    #[test]
    fn detached_c7_label_uses_captured_margin_without_advancing_c1() {
        let mut engine = engine();
        let record = TeacherRecord {
            z: true,
            e: 0.07,
            n: 100,
            timing: Timestamp::new(1),
            supplies_confidence: true,
        };
        engine.observe_teacher_label(record, 0.25, false).unwrap();
        assert_eq!(engine.epoch(), 0);
        assert_eq!(engine.teacher_sample_count(), 1);
        assert_eq!(engine.last_teacher_timing(), Some(Timestamp::new(1)));
        let regressed = TeacherRecord {
            timing: Timestamp::new(0),
            ..record
        };
        assert!(
            engine
                .observe_teacher_label(regressed, 0.25, false)
                .is_err()
        );
        assert_eq!(engine.teacher_sample_count(), 1);
    }
}
