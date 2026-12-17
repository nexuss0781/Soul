//! C3b — conditionally activated tensor state and its gain admission rule.
//!
//! Promotion is driven by the measured conditional multi-information, never by
//! a caller-controlled mode flag. MPS construction measures every bond rank and
//! rejects insufficient rank or memory before the contraction kernel is reached.

pub mod gain;
pub mod kernel;
mod layout;
pub mod mps;

/// One observed pair of binary channels under a discrete meta-state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelSample {
    /// Index of the conditioning state.
    pub state: usize,
    /// The two binary channel outcomes.
    pub outcomes: [u8; 2],
}

/// Measured outcome of the vector-versus-tensor diagnostic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Promote {
    /// Conditional multi-information does not exceed the threshold.
    Vector { conditional_multi_information: f64 },
    /// Conditional multi-information exceeds the threshold.
    Tensor { conditional_multi_information: f64 },
    /// The diagnostic cannot be evaluated on the supplied data or threshold.
    Unavailable,
}

impl Promote {
    /// The diagnostic value `KL(J || Π) = I(X₁;X₂ | S)` in nats.
    pub fn kl(&self) -> Option<f64> {
        match *self {
            Self::Vector {
                conditional_multi_information,
            }
            | Self::Tensor {
                conditional_multi_information,
            } => Some(conditional_multi_information),
            Self::Unavailable => None,
        }
    }

    /// Whether the measured diagnostic requires the tensor representation.
    pub fn is_tensor(&self) -> bool {
        matches!(self, Self::Tensor { .. })
    }
}

/// Estimate `KL(J || Π) = I(X₁;X₂ | S)` from the supplied channel samples.
///
/// Invalid samples, empty input, and invalid thresholds return `Unavailable`;
/// they never assert vector adequacy without a measurement. For valid samples,
/// state-conditional KL values are weighted by their empirical state frequencies.
pub fn should_promote(samples: &[ChannelSample], threshold: f64) -> Promote {
    if samples.is_empty()
        || !threshold.is_finite()
        || threshold < 0.0
        || samples.iter().any(|s| s.outcomes.iter().any(|&x| x > 1))
        || samples.iter().any(|s| s.state == usize::MAX)
    {
        return Promote::Unavailable;
    }
    let mut strata = std::collections::BTreeMap::<usize, [[f64; 2]; 2]>::new();
    for sample in samples {
        strata.entry(sample.state).or_insert([[0.0; 2]; 2])[sample.outcomes[0] as usize]
            [sample.outcomes[1] as usize] += 1.0;
    }
    let mut total = 0.0_f64;
    for joint in strata.values() {
        let count = joint.iter().flatten().sum::<f64>();
        let p0 = [
            (joint[0][0] + joint[0][1]) / count,
            (joint[1][0] + joint[1][1]) / count,
        ];
        let p1 = [
            (joint[0][0] + joint[1][0]) / count,
            (joint[0][1] + joint[1][1]) / count,
        ];
        let mut kl = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                let p = joint[i][j] / count;
                let q = p0[i] * p1[j];
                if p > 0.0 && q > 0.0 {
                    kl += p * (p / q).ln();
                }
            }
        }
        total += (count / samples.len() as f64) * kl;
    }
    let measured = total;
    if !measured.is_finite() {
        return Promote::Unavailable;
    }
    if measured > threshold {
        Promote::Tensor {
            conditional_multi_information: measured,
        }
    } else {
        Promote::Vector {
            conditional_multi_information: measured,
        }
    }
}
