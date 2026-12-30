//! Deterministic SplitMix64 streams specified by PAPER.md §4.3.
//!
//! All arithmetic in this module is wrapping `u64` arithmetic. A stream is
//! recreated from [`stream_seed`] after a reset; no operating-system entropy or
//! system time is used.

/// SplitMix64 increment (`γ` in the normative algorithm).
pub const SPLITMIX64_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
/// First SplitMix64 finalizer multiplier.
pub const SPLITMIX64_MULTIPLIER_1: u64 = 0xBF58_476D_1CE4_E5B9;
/// Second SplitMix64 finalizer multiplier.
pub const SPLITMIX64_MULTIPLIER_2: u64 = 0x94D0_49BB_1331_11EB;

/// Domain for encoder `W_0` initialization.
pub const DOMAIN_W0: u64 = 0;
/// Domain for V0 code spawning.
pub const DOMAIN_SPAWN: u64 = 1;
/// Domain for estimator permutations.
pub const DOMAIN_SHUFFLE: u64 = 2;
/// Domain for fixture scene generation.
pub const DOMAIN_SCENE: u64 = 16;
/// Domain for fixture transforms.
pub const DOMAIN_TRANSFORM: u64 = 17;
/// Domain for fixture timing.
pub const DOMAIN_TIMING: u64 = 18;

/// Alias for [`DOMAIN_W0`] using the pipeline's `W0` spelling.
pub const W0_DOMAIN: u64 = DOMAIN_W0;
/// Alias for [`DOMAIN_SPAWN`].
pub const SPAWN_DOMAIN: u64 = DOMAIN_SPAWN;
/// Alias for [`DOMAIN_SHUFFLE`].
pub const SHUFFLE_DOMAIN: u64 = DOMAIN_SHUFFLE;
/// Alias for [`DOMAIN_SCENE`].
pub const SCENE_DOMAIN: u64 = DOMAIN_SCENE;
/// Alias for [`DOMAIN_TRANSFORM`].
pub const TRANSFORM_DOMAIN: u64 = DOMAIN_TRANSFORM;
/// Alias for [`DOMAIN_TIMING`].
pub const TIMING_DOMAIN: u64 = DOMAIN_TIMING;

/// SplitMix64 pseudo-random generator with an explicit, persistable state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    /// Current internal state; advancing the stream changes this value.
    pub state: u64,
}

impl SplitMix64 {
    /// Creates a stream whose next word is generated from `state`.
    pub const fn new(state: u64) -> Self {
        Self { state }
    }

    /// Creates a stream from an already-derived seed.
    ///
    /// This is intentionally a direct state constructor, matching
    /// `SplitMix64::from_seed(stream_seed(...))` in the pipeline contracts.
    pub const fn from_seed(seed: u64) -> Self {
        Self::new(seed)
    }

    /// Returns the current state without advancing the stream.
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Replaces the current state, for checkpoint restoration.
    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    /// Advances the stream and returns its next `u64` word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX64_INCREMENT);
        finalize(self.state)
    }

    /// Advances the stream and returns a uniform in `[0, 1)`.
    pub fn next_uniform(&mut self) -> f64 {
        uniform01(self.next_u64())
    }
}

/// Applies the SplitMix64 finalizer without performing the state increment.
pub fn finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX64_MULTIPLIER_1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX64_MULTIPLIER_2);
    z ^ (z >> 31)
}

/// Derives a domain- and counter-separated stream seed.
///
/// Multiplications are wrapping `u64` operations, exactly as specified by
/// PAPER.md §4.3. `ctr` is normally the lifecycle `reset_count`.
pub fn stream_seed(seed: u64, domain: u64, ctr: u64) -> u64 {
    finalize(
        seed ^ domain.wrapping_mul(SPLITMIX64_INCREMENT)
            ^ ctr.wrapping_mul(SPLITMIX64_MULTIPLIER_1),
    )
}

/// Maps a random word to the exact IEEE-754 uniform in `[0, 1)`.
///
/// The upper 53 bits are scaled by `2^-53`; consequently `u64::MAX` maps to a
/// value strictly below one.
pub fn uniform01(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

#[cfg(test)]
mod tests {
    use super::{DOMAIN_SPAWN, SplitMix64, finalize, stream_seed, uniform01};

    #[test]
    fn normative_seed_and_finalizer_vectors() {
        assert_eq!(finalize(0), 0);
        assert_eq!(stream_seed(0, 0, 0), 0);
        assert_eq!(stream_seed(0, 1, 0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(stream_seed(0, 0, 1), 0xf2fe_a582_3ed3_a667);
    }

    #[test]
    fn normative_splitmix64_vectors() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next_u64(), 0x6c45_d188_0094_54f);
    }

    #[test]
    fn spawn_uniforms_are_exact_and_reproducible() {
        let expected = [
            0.652_448_486_374_032_2_f64,
            0.701_212_109_521_525_2_f64,
            0.387_124_140_975_785_5_f64,
        ];
        let mut first = SplitMix64::from_seed(stream_seed(0, DOMAIN_SPAWN, 0));
        let mut second = SplitMix64::from_seed(stream_seed(0, DOMAIN_SPAWN, 0));

        for expected_word in expected {
            let a = first.next_uniform();
            let b = second.next_uniform();
            assert!((0.0..1.0).contains(&a));
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), expected_word.to_bits());
        }
    }

    #[test]
    fn uniform_mapping_has_the_required_endpoints() {
        assert_eq!(uniform01(0).to_bits(), 0.0_f64.to_bits());
        let maximum = uniform01(u64::MAX);
        assert!(maximum < 1.0);
        assert!(maximum >= 0.0);
    }

    #[test]
    fn stream_seed_uses_wrapping_arithmetic() {
        assert_eq!(
            stream_seed(u64::MAX, u64::MAX, u64::MAX),
            0x4cf2_6f6a_ad2a_3b98
        );
    }
}
