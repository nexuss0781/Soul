//! Algebraic error types for **C1 `GenerativeModel`**.
//!
//! Per `paper.md` §13.2 ("Soundness by construction"), every invalid probability,
//! `NaN`/`Inf` propagation, simplex violation, degree-bound violation, support
//! mismatch, or malformed checkpoint is represented explicitly via [`ModelError`]
//! rather than silent corruption or undefined behaviour.

use std::error::Error;
use std::fmt;

/// Result alias for operations on the generative world model and its factors.
pub type ModelResult<T> = Result<T, ModelError>;

/// Exhaustive algebraic error type for **C1 `GenerativeModel`** construction,
/// validation, inference primitives, learning updates, and binary serialization.
#[derive(Clone, Debug)]
pub enum ModelError {
    /// A state, observation, action, policy, or factor cardinality was zero.
    ZeroDimension {
        /// Subsystem or factor name where the zero cardinality was supplied.
        context: &'static str,
    },
    /// Two dimensions that must agree did not match.
    DimensionMismatch {
        /// Subsystem or operation name.
        context: &'static str,
        /// Expected cardinality or slice length.
        expected: usize,
        /// Actual cardinality or slice length encountered.
        actual: usize,
    },
    /// A discrete index exceeded its finite support bound.
    IndexOutOfBounds {
        /// Subsystem or operation name.
        context: &'static str,
        /// Offending discrete index.
        index: usize,
        /// Exclusive upper bound (`0..bound`).
        bound: usize,
    },
    /// Strictly canonical sparse construction encountered unsorted or duplicate support indices.
    DuplicateOrUnsortedSupport {
        /// Subsystem or constructor name.
        context: &'static str,
        /// Offending support index.
        index: usize,
    },
    /// A `NaN` or `±Infinity` floating-point value was supplied where a finite real is required.
    NonFiniteValue {
        /// Subsystem or factor name.
        context: &'static str,
        /// Position or row index of the non-finite value.
        index: usize,
        /// The offending IEEE-754 value.
        value: f64,
    },
    /// A probability mass or transition weight was strictly negative.
    NegativeProbability {
        /// Subsystem or factor name.
        context: &'static str,
        /// Position or target index of the negative probability.
        index: usize,
        /// Offending negative value.
        value: f64,
    },
    /// A Dirichlet concentration parameter $\alpha$ was non-positive or non-finite.
    InvalidConcentration {
        /// Factor context (`"A"` or `"B"`).
        context: &'static str,
        /// Source row index.
        row: usize,
        /// Target index.
        target: usize,
        /// Offending concentration value.
        value: f64,
    },
    /// A categorical distribution failed the simplex constraint $\sum_i p_i = 1$.
    SimplexViolation {
        /// Subsystem or factor name.
        context: &'static str,
        /// Observed mass sum.
        sum: f64,
        /// Maximum permitted absolute deviation from `1.0`.
        tolerance: f64,
    },
    /// Attempted to normalize an empty or all-zero weight vector.
    ZeroMass {
        /// Subsystem or factor name.
        context: &'static str,
    },
    /// A sparse matrix row exceeded its declared bounded row-degree $d$ (`paper.md` §2, §10).
    DegreeBoundExceeded {
        /// Matrix or factor context.
        context: &'static str,
        /// Row index that violated the degree bound.
        row: usize,
        /// Actual non-zero entry count in `row`.
        degree: usize,
        /// Declared maximum row degree $d$.
        max_degree: usize,
    },
    /// Declared maximum row degree $d$ was zero.
    InvalidMaxDegree {
        /// Matrix or factor context.
        context: &'static str,
        /// Supplied invalid degree bound.
        max_degree: usize,
    },
    /// A candidate policy had zero planning horizon ($H = 0$).
    EmptyPolicy,
    /// Bayesian conditioning encountered zero marginal likelihood $p(o) = 0$.
    ZeroLikelihoodEvidence {
        /// Observation index $o$ with zero marginal evidence under the prior belief.
        observation: usize,
    },
    /// Absolute continuity $q \ll p$ failed: $q(i) > 0$ where $p(i) = 0$ in KL or cross-entropy.
    SupportMismatch {
        /// Support index where $q(i) > 0$ and $p(i) = 0$.
        index: usize,
    },
    /// Inverse-CDF sampling received $u \notin [0, 1)$ or non-finite $u$.
    InvalidSampleUniform {
        /// Offending uniform sample parameter.
        value: f64,
    },
    /// A required factor was omitted from [`super::GenerativeModelBuilder`].
    MissingBuilderField {
        /// Name of the missing factor or parameter.
        field: &'static str,
    },
    /// Product of factor state/observation cardinalities overflowed `usize`.
    FactoredCardinalityOverflow,
    /// Deterministic binary checkpoint decoding failed validation.
    CodecError {
        /// Static description of the wire-format violation.
        reason: &'static str,
    },
}

#[inline]
fn f64_eq_nan_aware(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

impl PartialEq for ModelError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ZeroDimension { context: a }, Self::ZeroDimension { context: b }) => a == b,
            (
                Self::DimensionMismatch {
                    context: ca,
                    expected: ea,
                    actual: aa,
                },
                Self::DimensionMismatch {
                    context: cb,
                    expected: eb,
                    actual: ab,
                },
            ) => ca == cb && ea == eb && aa == ab,
            (
                Self::IndexOutOfBounds {
                    context: ca,
                    index: ia,
                    bound: ba,
                },
                Self::IndexOutOfBounds {
                    context: cb,
                    index: ib,
                    bound: bb,
                },
            ) => ca == cb && ia == ib && ba == bb,
            (
                Self::DuplicateOrUnsortedSupport {
                    context: ca,
                    index: ia,
                },
                Self::DuplicateOrUnsortedSupport {
                    context: cb,
                    index: ib,
                },
            ) => ca == cb && ia == ib,
            (
                Self::NonFiniteValue {
                    context: ca,
                    index: ia,
                    value: va,
                },
                Self::NonFiniteValue {
                    context: cb,
                    index: ib,
                    value: vb,
                },
            ) => ca == cb && ia == ib && f64_eq_nan_aware(*va, *vb),
            (
                Self::NegativeProbability {
                    context: ca,
                    index: ia,
                    value: va,
                },
                Self::NegativeProbability {
                    context: cb,
                    index: ib,
                    value: vb,
                },
            ) => ca == cb && ia == ib && f64_eq_nan_aware(*va, *vb),
            (
                Self::InvalidConcentration {
                    context: ca,
                    row: ra,
                    target: ta,
                    value: va,
                },
                Self::InvalidConcentration {
                    context: cb,
                    row: rb,
                    target: tb,
                    value: vb,
                },
            ) => ca == cb && ra == rb && ta == tb && f64_eq_nan_aware(*va, *vb),
            (
                Self::SimplexViolation {
                    context: ca,
                    sum: sa,
                    tolerance: ta,
                },
                Self::SimplexViolation {
                    context: cb,
                    sum: sb,
                    tolerance: tb,
                },
            ) => ca == cb && f64_eq_nan_aware(*sa, *sb) && f64_eq_nan_aware(*ta, *tb),
            (Self::ZeroMass { context: a }, Self::ZeroMass { context: b }) => a == b,
            (
                Self::DegreeBoundExceeded {
                    context: ca,
                    row: ra,
                    degree: da,
                    max_degree: ma,
                },
                Self::DegreeBoundExceeded {
                    context: cb,
                    row: rb,
                    degree: db,
                    max_degree: mb,
                },
            ) => ca == cb && ra == rb && da == db && ma == mb,
            (
                Self::InvalidMaxDegree {
                    context: ca,
                    max_degree: ma,
                },
                Self::InvalidMaxDegree {
                    context: cb,
                    max_degree: mb,
                },
            ) => ca == cb && ma == mb,
            (Self::EmptyPolicy, Self::EmptyPolicy) => true,
            (
                Self::ZeroLikelihoodEvidence { observation: a },
                Self::ZeroLikelihoodEvidence { observation: b },
            ) => a == b,
            (Self::SupportMismatch { index: a }, Self::SupportMismatch { index: b }) => a == b,
            (Self::InvalidSampleUniform { value: a }, Self::InvalidSampleUniform { value: b }) => {
                f64_eq_nan_aware(*a, *b)
            }
            (Self::MissingBuilderField { field: a }, Self::MissingBuilderField { field: b }) => {
                a == b
            }
            (Self::FactoredCardinalityOverflow, Self::FactoredCardinalityOverflow) => true,
            (Self::CodecError { reason: a }, Self::CodecError { reason: b }) => a == b,
            _ => false,
        }
    }
}

impl Eq for ModelError {}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { context } => {
                write!(f, "{context}: cardinality must be at least 1, got 0")
            }
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "{context}: dimension mismatch (expected {expected}, got {actual})"
            ),
            Self::IndexOutOfBounds {
                context,
                index,
                bound,
            } => write!(
                f,
                "{context}: index {index} out of bounds for support 0..{bound}"
            ),
            Self::DuplicateOrUnsortedSupport { context, index } => write!(
                f,
                "{context}: support indices must be strictly ascending, failed at index {index}"
            ),
            Self::NonFiniteValue {
                context,
                index,
                value,
            } => write!(
                f,
                "{context}: non-finite value {value} encountered at position {index}"
            ),
            Self::NegativeProbability {
                context,
                index,
                value,
            } => write!(
                f,
                "{context}: negative probability {value} encountered at position {index}"
            ),
            Self::InvalidConcentration {
                context,
                row,
                target,
                value,
            } => write!(
                f,
                "{context}: Dirichlet concentration must be finite and > 0 at ({row}, {target}), got {value}"
            ),
            Self::SimplexViolation {
                context,
                sum,
                tolerance,
            } => write!(
                f,
                "{context}: probability mass sum {sum} deviates from 1.0 by more than {tolerance}"
            ),
            Self::ZeroMass { context } => {
                write!(f, "{context}: cannot normalize zero total probability mass")
            }
            Self::DegreeBoundExceeded {
                context,
                row,
                degree,
                max_degree,
            } => write!(
                f,
                "{context}: row {row} has degree {degree}, exceeding max_degree {max_degree}"
            ),
            Self::InvalidMaxDegree {
                context,
                max_degree,
            } => write!(f, "{context}: max_degree must be >= 1, got {max_degree}"),
            Self::EmptyPolicy => write!(f, "policy must contain at least one action step"),
            Self::ZeroLikelihoodEvidence { observation } => write!(
                f,
                "zero marginal likelihood p(o={observation}) = 0 under prior belief"
            ),
            Self::SupportMismatch { index } => write!(
                f,
                "distribution q is not absolutely continuous w.r.t. p at index {index} (p=0 while q>0)"
            ),
            Self::InvalidSampleUniform { value } => write!(
                f,
                "uniform random variate u must lie in [0.0, 1.0), got {value}"
            ),
            Self::MissingBuilderField { field } => {
                write!(f, "GenerativeModelBuilder missing required field `{field}`")
            }
            Self::FactoredCardinalityOverflow => {
                write!(f, "product of factor cardinalities overflowed usize")
            }
            Self::CodecError { reason } => {
                write!(f, "binary world-model codec error: {reason}")
            }
        }
    }
}

impl Error for ModelError {}

#[cfg(test)]
mod tests {
    use super::ModelError;

    #[test]
    fn nan_errors_compare_equal_and_format_cleanly() {
        let e1 = ModelError::NonFiniteValue {
            context: "C",
            index: 2,
            value: f64::NAN,
        };
        let e2 = ModelError::NonFiniteValue {
            context: "C",
            index: 2,
            value: f64::NAN,
        };
        assert_eq!(e1, e2);
        assert!(e1.to_string().contains("non-finite value"));
    }
}
