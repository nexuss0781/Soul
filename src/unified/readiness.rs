//! Bounded pre-label signed prediction used only for operational readiness.
use std::collections::{BTreeMap, VecDeque};

/// Prediction metadata captured before a teacher label is observed.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionRecord {
    pub stage: u8,
    pub action: u16,
    pub positive: bool,
    pub score: f64,
    pub c6_margin: f64,
    pub version: u32,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoredLabel {
    pub event_id: u64,
    pub correct: bool,
    pub positive: bool,
}

/// Last-64 operational score over immutable pre-label predictions.
#[derive(Clone, Debug, Default)]
pub struct SignedPredictor {
    counts: BTreeMap<(u8, u16), (u64, u64)>, // positive, negative
    pending: BTreeMap<Vec<u8>, PredictionRecord>,
    window: VecDeque<ScoredLabel>,
    next_ordinal: u64,
    latched: bool,
}

impl SignedPredictor {
    pub fn capture(
        &mut self,
        episode: Vec<u8>,
        stage: u8,
        action: u16,
        c6_margin: f64,
    ) -> PredictionRecord {
        let (positive, negative) = self
            .counts
            .get(&(stage, action))
            .copied()
            .unwrap_or_default();
        let score = (positive as f64 + 1.0) / (positive as f64 + negative as f64 + 2.0);
        let record = PredictionRecord {
            stage,
            action,
            positive: score > 0.5,
            score,
            c6_margin,
            version: 1,
            ordinal: self.next_ordinal,
        };
        self.next_ordinal = self.next_ordinal.saturating_add(1);
        self.pending.insert(episode, record.clone());
        self.trim_pending();
        record
    }

    pub fn restore_prediction(&mut self, episode: Vec<u8>, record: PredictionRecord) -> bool {
        self.set_next_ordinal(record.ordinal.saturating_add(1));
        if self.pending.contains_key(&episode) {
            return false;
        }
        self.pending.insert(episode, record);
        self.trim_pending();
        true
    }

    fn trim_pending(&mut self) {
        const MAX_PENDING: usize = 4096;
        while self.pending.len() > MAX_PENDING {
            let oldest = self
                .pending
                .iter()
                .min_by_key(|(_, record)| record.ordinal)
                .map(|(key, _)| key.clone());
            if let Some(key) = oldest {
                self.pending.remove(&key);
            } else {
                break;
            }
        }
    }

    pub fn score_label(
        &mut self,
        event_id: u64,
        episode: &[u8],
        positive: bool,
    ) -> Option<ScoredLabel> {
        if self.window.iter().any(|sample| sample.event_id == event_id) {
            return None;
        }
        let record = self.pending.remove(episode)?;
        let sample = ScoredLabel {
            event_id,
            correct: record.positive == positive,
            positive,
        };
        if let Some((positives, negatives)) = self.counts.get_mut(&(record.stage, record.action)) {
            if positive {
                *positives = positives.saturating_add(1);
            } else {
                *negatives = negatives.saturating_add(1);
            }
        } else {
            self.counts.insert(
                (record.stage, record.action),
                if positive { (1, 0) } else { (0, 1) },
            );
        }
        self.window.push_back(sample);
        if self.window.len() > 64 {
            self.window.pop_front();
        }
        self.maybe_latch();
        Some(sample)
    }

    pub fn prediction(&self, episode: &[u8]) -> Option<&PredictionRecord> {
        self.pending.get(episode)
    }
    pub fn is_latched(&self) -> bool {
        self.latched
    }
    pub fn window(&self) -> &VecDeque<ScoredLabel> {
        &self.window
    }
    pub fn counts(&self) -> &BTreeMap<(u8, u16), (u64, u64)> {
        &self.counts
    }
    pub fn set_latched(&mut self) {
        self.latched = true;
    }
    fn maybe_latch(&mut self) {
        let positives = self.window.iter().filter(|sample| sample.positive).count();
        let negatives = self.window.len() - positives;
        let correct = self.window.iter().filter(|sample| sample.correct).count();
        if self.window.len() == 64 && correct >= 58 && positives >= 16 && negatives >= 16 {
            self.latched = true;
        }
    }
    pub fn set_next_ordinal(&mut self, next: u64) {
        self.next_ordinal = self.next_ordinal.max(next);
    }

    pub fn readiness(&self) -> String {
        if self.latched {
            return format!(
                "latched: readiness-only; {} labeled samples in window",
                self.window.len()
            );
        }
        let correct = self.window.iter().filter(|sample| sample.correct).count();
        let positives = self.window.iter().filter(|sample| sample.positive).count();
        let negatives = self.window.len() - positives;
        let state = if self.window.is_empty() || self.window.len() == 64 {
            "not_ready"
        } else {
            "collecting"
        };
        format!(
            "{state}: {}/64, correct={correct}, positive={positives}, negative={negatives}",
            self.window.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_window(correct: usize, positives: usize) -> SignedPredictor {
        let mut predictor = SignedPredictor::default();
        for index in 0..64 {
            predictor.window.push_back(ScoredLabel {
                event_id: index as u64,
                correct: index < correct,
                positive: index < positives,
            });
        }
        predictor.maybe_latch();
        predictor
    }

    #[test]
    fn readiness_requires_58_correct_and_both_classes() {
        assert!(!seeded_window(57, 32).is_latched());
        assert!(seeded_window(58, 32).is_latched());
        assert!(!seeded_window(64, 15).is_latched());
        assert!(!seeded_window(64, 64).is_latched());
        assert!(!seeded_window(32, 32).is_latched()); // constant-positive on balanced labels
    }

    #[test]
    fn laplace_predictor_can_emit_both_classes_from_real_label_updates() {
        let mut predictor = SignedPredictor::default();
        let first = b"a".to_vec();
        assert!(!predictor.capture(first.clone(), 0, 1, 0.2).positive);
        predictor.score_label(1, &first, false).unwrap();
        let second = b"b".to_vec();
        assert!(!predictor.capture(second.clone(), 0, 1, 0.2).positive);
        predictor.score_label(2, &second, true).unwrap();
        let third = b"c".to_vec();
        assert!(!predictor.capture(third.clone(), 0, 1, 0.2).positive);
        predictor.score_label(3, &third, true).unwrap();
        let fourth = b"d".to_vec();
        assert!(predictor.capture(fourth, 0, 1, 0.2).positive);
    }

    fn generated_balanced_window(
        positive_misses: usize,
        negative_misses: usize,
    ) -> SignedPredictor {
        let mut predictor = SignedPredictor::default();
        for index in 0..20_u64 {
            let positive_key = format!("warm-positive-{index}").into_bytes();
            predictor.capture(positive_key.clone(), 0, 0, 0.1);
            predictor.score_label(index, &positive_key, true).unwrap();
            let negative_key = format!("warm-negative-{index}").into_bytes();
            predictor.capture(negative_key.clone(), 0, 1, 0.1);
            predictor
                .score_label(index + 100, &negative_key, false)
                .unwrap();
        }
        for index in 0..32_u64 {
            let positive_key = format!("positive-{index}").into_bytes();
            let positive_prediction = predictor.capture(positive_key.clone(), 0, 0, 0.1);
            predictor
                .score_label(
                    index + 1000,
                    &positive_key,
                    positive_prediction.positive && index >= positive_misses as u64,
                )
                .unwrap();

            let negative_key = format!("negative-{index}").into_bytes();
            let negative_prediction = predictor.capture(negative_key.clone(), 0, 1, 0.1);
            predictor
                .score_label(
                    index + 2000,
                    &negative_key,
                    negative_prediction.positive || index < negative_misses as u64,
                )
                .unwrap();
        }
        predictor
    }

    #[test]
    fn real_prelabel_predictions_and_labels_enforce_balanced_57_and_58_boundaries() {
        let below = generated_balanced_window(4, 3);
        assert_eq!(below.window().len(), 64);
        assert!(
            below
                .window()
                .iter()
                .filter(|sample| sample.positive)
                .count()
                >= 16
        );
        assert!(!below.is_latched(), "57/64 must not latch");

        let at_threshold = generated_balanced_window(3, 3);
        assert_eq!(at_threshold.window().len(), 64);
        assert_eq!(
            at_threshold
                .window()
                .iter()
                .filter(|sample| sample.positive)
                .count(),
            32
        );
        assert!(
            at_threshold.is_latched(),
            "58/64 with a balanced window may latch"
        );
    }

    #[test]
    fn pending_predictions_are_bounded_oldest_first() {
        let mut predictor = SignedPredictor::default();
        for index in 0_u64..4097 {
            predictor.capture(index.to_be_bytes().to_vec(), 0, 0, 0.1);
        }
        assert_eq!(predictor.pending.len(), 4096);
        assert!(predictor.prediction(&0_u64.to_be_bytes()).is_none());
        assert!(predictor.prediction(&4096_u64.to_be_bytes()).is_some());
    }

    #[test]
    fn score_uses_immutable_prelabel_prediction_and_slides() {
        let mut predictor = SignedPredictor::default();
        let key = b"episode".to_vec();
        let captured = predictor.capture(key.clone(), 1, 2, 0.3);
        for index in 0_u64..65 {
            let episode = index.to_be_bytes().to_vec();
            let prediction = predictor.capture(episode.clone(), 1, 2, 0.3);
            predictor
                .score_label(index, &episode, prediction.positive)
                .unwrap();
        }
        assert_eq!(captured.score, 0.5);
        assert!(!captured.positive);
        assert_eq!(predictor.window().len(), 64);
        assert!(predictor.prediction(&key).is_some());
    }
}
