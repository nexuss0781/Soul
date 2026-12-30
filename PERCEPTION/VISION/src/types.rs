//! Shared frame, event, status, lifecycle, and overlay types.

pub use crate::config::VisionConfig;
pub use crate::error::VisionError;

/// A raw camera frame with normalized `f32` pixels.
///
/// Pixel storage is row-major with `width * height * channels` entries. WP-02
/// checks that length, finiteness, and the inclusive `[0, 1]` range before any
/// algorithm consumes the frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisionFrame {
    /// Frame arrival timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Number of channels per pixel.
    pub channels: u32,
    /// Row-major normalized pixel values.
    pub pixels: Vec<f32>,
}

/// Why a vision token event abstained or could not provide a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbstainReason {
    /// The pipeline is not ready to emit an eligible token.
    NotReady,
    /// A reset is awaiting host acknowledgement.
    ResetHold,
    /// The encoded representation was below the configured norm floor.
    BelowNormFloor,
    /// The frame was structurally corrupt.
    CorruptFrame,
    /// Frame dimensions or pixel count did not match the configuration.
    DimensionMismatch,
    /// A pixel was NaN or infinite.
    NonFinitePixel,
    /// A pixel was outside the inclusive `[0, 1]` range.
    PixelOutOfRange,
    /// The gap between arrivals exceeded the configured maximum.
    FrameGapExceeded,
}

/// Host-visible pipeline status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionStatus {
    /// The pipeline is not yet ready for token consumption.
    NOT_READY,
    /// The pipeline is calibrating its learning gate.
    CALIBRATING,
    /// The pipeline is ready for token consumption.
    READY,
    /// A withholding overlay is active.
    DEGRADED,
    /// A reset is awaiting acknowledgement.
    RESET,
}

/// Internal first-learning phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPhase {
    /// Seed the initial codebook.
    V0Seed,
    /// Emerge and update the learned representation.
    V1Emerge,
    /// Calibrate the learning-input gate.
    V2Calibrate,
    /// Consolidated, frozen-token operation.
    V3Ready,
}

/// Lifecycle state of one codebook slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeState {
    /// The slot has not been seeded in this lifecycle version.
    Unseeded,
    /// The slot contains an assignable prototype.
    Active,
    /// The slot is seeded but currently starved.
    Dormant,
    /// The slot's identity is retired for this lifecycle version.
    Retired,
}

/// Valid-frame starvation overlay bit.
pub const STARVE_VALID: u16 = 1;
/// Eligible-frame starvation overlay bit.
pub const STARVE_ELIGIBLE: u16 = 2;
/// V0 cap overlay bit.
pub const CAP_V0: u16 = 4;
/// V1 cap overlay bit.
pub const CAP_V1: u16 = 8;
/// V2 cap quality-marker overlay bit.
pub const CAP_V2: u16 = 16;
/// Admission-rate band overlay bit.
pub const RHO_BAND: u16 = 32;

/// Structured output record for one arrived frame.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionTokenEvent {
    /// Monotonic arrival index.
    pub frame_id: u64,
    /// Frame timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Token index, with `V` reserved for abstention.
    pub token_id: usize,
    /// Whether the frame passed structural validation.
    pub valid: bool,
    /// Reason for abstention, if any.
    pub abstain_reason: Option<AbstainReason>,
    /// Predictive surprisal in nats.
    pub surprisal: f64,
    /// Standardized residual magnitude.
    pub residual_z: f64,
    /// Epistemic uncertainty in `(0, 1]`.
    pub epistemic_uncertainty: f64,
    /// Learning-gate score.
    pub gate_score: f64,
    /// Current learning-gate threshold.
    pub gate_threshold: f64,
    /// Whether this event was admitted to learning.
    pub admitted_to_learning: bool,
    /// Whether this event marks an eligible token boundary.
    pub event_boundary: bool,
    /// Token-lifecycle version (distinct from checkpoint schema version).
    pub version: u64,
}

/// Status/phase notification emitted through the vision output seam.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionReadyEvent {
    /// Current host-visible status.
    pub status: VisionStatus,
    /// Current internal phase.
    pub phase: VisionPhase,
    /// Token-lifecycle version.
    pub version: u64,
    /// Number of resets performed.
    pub reset_count: u64,
    /// Number of seeded code slots.
    pub codes_seeded: u32,
    /// Number of active code slots.
    pub codes_active: u32,
    /// Current overlay bit mask.
    pub overlay_flags: u16,
    /// Current frame index.
    pub frame_id: u64,
    /// Current frame timestamp in nanoseconds.
    pub timestamp_ns: u64,
}

/// Reset notification emitted through the vision output seam.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionResetEvent {
    /// New token-lifecycle version.
    pub version: u64,
    /// Number of resets performed.
    pub reset_count: u64,
    /// Current frame index.
    pub frame_id: u64,
    /// Current frame timestamp in nanoseconds.
    pub timestamp_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::{
        AbstainReason, CAP_V0, CAP_V1, CAP_V2, CodeState, RHO_BAND, STARVE_ELIGIBLE, STARVE_VALID,
        VisionFrame, VisionPhase, VisionReadyEvent, VisionResetEvent, VisionStatus,
        VisionTokenEvent,
    };

    #[test]
    fn frame_and_events_are_cloneable_and_comparable() {
        let frame = VisionFrame {
            timestamp_ns: 7,
            width: 1,
            height: 1,
            channels: 1,
            pixels: vec![0.5],
        };
        let token = VisionTokenEvent {
            frame_id: 0,
            timestamp_ns: frame.timestamp_ns,
            token_id: 64,
            valid: true,
            abstain_reason: Some(AbstainReason::BelowNormFloor),
            surprisal: 4.0,
            residual_z: 0.0,
            epistemic_uncertainty: 1.0,
            gate_score: 0.0,
            gate_threshold: 0.05,
            admitted_to_learning: false,
            event_boundary: false,
            version: 1,
        };
        let ready = VisionReadyEvent {
            status: VisionStatus::NOT_READY,
            phase: VisionPhase::V0Seed,
            version: 1,
            reset_count: 0,
            codes_seeded: 0,
            codes_active: 0,
            overlay_flags: 0,
            frame_id: 0,
            timestamp_ns: 7,
        };
        let reset = VisionResetEvent {
            version: 2,
            reset_count: 1,
            frame_id: 0,
            timestamp_ns: 7,
        };

        let mut frame_clone = frame.clone();
        frame_clone.timestamp_ns += 1;
        assert_eq!(frame.timestamp_ns, 7);
        assert_eq!(frame_clone.timestamp_ns, 8);

        let mut token_clone = token.clone();
        token_clone.version += 1;
        assert_eq!(token.version, 1);
        assert_eq!(token_clone.version, 2);

        let mut ready_clone = ready.clone();
        ready_clone.reset_count += 1;
        assert_eq!(ready.reset_count, 0);
        assert_eq!(ready_clone.reset_count, 1);

        let mut reset_clone = reset.clone();
        reset_clone.reset_count += 1;
        assert_eq!(reset.reset_count, 1);
        assert_eq!(reset_clone.reset_count, 2);
        assert_ne!(CodeState::Unseeded, CodeState::Active);
    }

    #[test]
    fn overlay_bits_have_the_normative_values() {
        assert_eq!(STARVE_VALID, 1);
        assert_eq!(STARVE_ELIGIBLE, 2);
        assert_eq!(CAP_V0, 4);
        assert_eq!(CAP_V1, 8);
        assert_eq!(CAP_V2, 16);
        assert_eq!(RHO_BAND, 32);
    }
}
