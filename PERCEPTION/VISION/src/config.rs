//! Vision configuration defaults, derived dimensions, and validation.
//!
//! The nine stored immutable fields are declared first so WP-13 can serialize
//! the header group without depending on derived values. The remaining 28
//! fields are the mutable group, in PAPER.md §4.1 order. `P`, `G`, and `M` are
//! computed accessors rather than duplicate stored fields.

use crate::error::VisionError;

/// Maximum absolute deviation allowed for the four LIG weights' sum.
pub const WEIGHT_SUM_TOLERANCE: f64 = 1e-12;
/// Number of values in each patch summary (three means and three variances).
pub const PATCH_SUMMARY_DIM: usize = 6;
/// Fixture stream length per seed from PAPER.md §4.1 (not pipeline state).
pub const N_STREAM: u64 = 18_000;
/// Maximum squared distance between unit vectors used by V0 seeding.
pub const D2_MAX: f64 = 4.0;

/// Complete Vision v0 configuration.
///
/// Mathematical field names are retained where Rust identifiers permit them.
/// `rho_star` is the Rust spelling of PAPER.md's `ρ*`; `*` cannot occur in a
/// Rust identifier.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    /// Frame height `H` in pixels.
    pub H: u32,
    /// Frame width `W_px` in pixels.
    pub W_px: u32,
    /// Channels per pixel `C`.
    pub C: u32,
    /// Non-overlapping patch side `p_patch` in pixels.
    pub p_patch: u32,
    /// Representation dimension `D`.
    pub D: u32,
    /// Codebook slot count `V` (the abstain token is `V`).
    pub V: u32,
    /// Maximum tracked Markov transitions per source `k_max`.
    pub k_max: u32,
    /// Raw-frame ring capacity `B_ring`.
    pub B_ring: u32,
    /// Admission-rate calibration window `W_win`.
    pub W_win: u32,

    /// Pipeline RNG seed; every `u64` value is valid.
    pub seed: u64,
    /// Numerical stabilizer `ε0`.
    pub ε0: f64,
    /// Encoder/residual EMA-Welford decay `β_w`.
    pub β_w: f64,
    /// Encoder weight-decay coefficient `λ_w`.
    pub λ_w: f64,
    /// L2 norm floor `norm_floor`.
    pub norm_floor: f64,
    /// Encoder Frobenius-norm projection radius `W_max`.
    pub W_max: f64,
    /// Predictor learning rate `η_p`.
    pub η_p: f64,
    /// Encoder learning rate `η_W`.
    pub η_W: f64,
    /// Codebook EMA decay `γ`.
    pub γ: f64,
    /// Dormancy EMA-mass threshold `n_dead`.
    pub n_dead: f64,
    /// Admitted-frame warm-up within V1 `N_warm`.
    pub N_warm: u64,
    /// VQ distance-margin hysteresis `δ_h`.
    pub δ_h: f64,
    /// Dirichlet escape pseudo-count `α0`.
    pub α0: f64,
    /// Markov forgetting factor `λ` (strictly between zero and one).
    pub λ: f64,
    /// Learning-gate token-bucket capacity `B_cap`.
    pub B_cap: f64,
    /// Target admission rate `ρ*` (stored as `rho_star`).
    pub rho_star: f64,
    /// Dual-ascent threshold step `η_τ`.
    pub η_τ: f64,
    /// Minimum gate threshold `τ_min`.
    pub τ_min: f64,
    /// Maximum gate threshold `τ_max`.
    pub τ_max: f64,
    /// Persistence EMA decay `β_c`.
    pub β_c: f64,
    /// Consistency coefficient `κ`.
    pub κ: f64,
    /// Surprisal weight `w_s`.
    pub w_s: f64,
    /// Residual weight `w_r`.
    pub w_r: f64,
    /// Epistemic-uncertainty weight `w_I`.
    pub w_I: f64,
    /// Persistence weight `w_c`.
    pub w_c: f64,
    /// Maximum frame gap `Δt_max_ns`, in nanoseconds.
    pub Δt_max_ns: u64,
    /// Stream-time starvation guard `guard_ns`, in nanoseconds.
    pub guard_ns: u64,
    /// Valid-frame phase-cap multiplier `cap_mult`.
    pub cap_mult: u64,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            H: 64,
            W_px: 64,
            C: 3,
            p_patch: 8,
            D: 32,
            V: 64,
            k_max: 8,
            B_ring: 16,
            W_win: 2000,
            seed: 0,
            ε0: 1e-4,
            β_w: 0.999,
            λ_w: 1e-4,
            norm_floor: 1e-3,
            W_max: 10.0,
            η_p: 0.01,
            η_W: 0.005,
            γ: 0.99,
            n_dead: 1e-3,
            N_warm: 100,
            δ_h: 0.05,
            α0: 0.1,
            λ: 0.999,
            B_cap: 200.0,
            // DECISION(lead-review): `rho_star` represents `ρ*` because `*`
            // is not a valid Rust identifier character.
            rho_star: 0.25,
            η_τ: 0.01,
            τ_min: 0.05,
            τ_max: 0.95,
            β_c: 0.95,
            κ: 0.5,
            w_s: 0.35,
            w_r: 0.25,
            w_I: 0.15,
            w_c: 0.25,
            Δt_max_ns: 500_000_000,
            guard_ns: 60_000_000_000,
            cap_mult: 4,
        }
    }
}

impl VisionConfig {
    /// Returns the pixel count `P = H * W_px`.
    ///
    /// Invalid configurations with unrepresentable products return zero; call
    /// [`VisionConfig::validate`] before using dimensions for allocation.
    pub fn P(&self) -> usize {
        (self.H as usize)
            .checked_mul(self.W_px as usize)
            .unwrap_or(0)
    }

    /// Returns the patch count `G = (H/p_patch) * (W_px/p_patch)`.
    ///
    /// Invalid configurations with a zero patch side or unrepresentable
    /// product return zero; validate before allocation.
    pub fn G(&self) -> usize {
        if self.p_patch == 0 {
            return 0;
        }
        let rows = self.H / self.p_patch;
        let columns = self.W_px / self.p_patch;
        (rows as usize).checked_mul(columns as usize).unwrap_or(0)
    }

    /// Returns the descriptor dimension `M = 6 * G`.
    ///
    /// Invalid configurations with an unrepresentable product return zero;
    /// validate before allocation.
    pub fn M(&self) -> usize {
        self.G().checked_mul(PATCH_SUMMARY_DIM).unwrap_or(0)
    }

    /// Idiomatic alias for [`VisionConfig::P`].
    pub fn pixel_count(&self) -> usize {
        self.P()
    }

    /// Idiomatic alias for [`VisionConfig::G`].
    pub fn patch_count(&self) -> usize {
        self.G()
    }

    /// Idiomatic alias for [`VisionConfig::M`].
    pub fn descriptor_dim(&self) -> usize {
        self.M()
    }

    /// Returns the configured frame height `H`.
    pub fn height(&self) -> u32 {
        self.H
    }

    /// Returns the configured frame width `W_px`.
    pub fn width(&self) -> u32 {
        self.W_px
    }

    /// Returns the configured channel count `C`.
    pub fn channels(&self) -> u32 {
        self.C
    }

    /// Returns the codebook vocabulary size `V` as a token index bound.
    pub fn vocab_size(&self) -> usize {
        self.V as usize
    }

    /// Returns the public observation cardinality `N_O = V + 1`.
    pub fn observation_cardinality(&self) -> usize {
        self.vocab_size() + 1
    }

    /// Returns `N_O = V + 1` using the PAPER symbol spelling.
    pub fn N_O(&self) -> usize {
        self.observation_cardinality()
    }

    /// Returns the uniform-surprisal sentinel `s_floor = ln V`.
    pub fn s_floor(&self) -> f64 {
        (self.V as f64).ln()
    }

    /// Returns the surprisal upper bound `s_max` for a valid configuration.
    pub fn s_max(&self) -> f64 {
        (1.0 / (self.α0 * (1.0 - self.λ)) + self.V as f64).ln()
    }

    /// Returns the initial encoder entry scale `s_W0`.
    pub fn s_W0(&self) -> f64 {
        let entries = (self.D as usize).checked_mul(self.M()).unwrap_or(0);
        self.W_max / (2.0 * (entries as f64).sqrt())
    }

    /// Returns the maximum squared distance used by V0 seeding (`d²_max`).
    pub fn d2_max(&self) -> f64 {
        D2_MAX
    }

    /// Compares the immutable configuration group used by checkpoint resume.
    ///
    /// Mutable learning-rate, gate, seed, and other runtime fields do not affect
    /// the result. Derived `M` and `G` are compared through their accessors.
    pub fn same_immutable_group(&self, other: &Self) -> bool {
        self.H == other.H
            && self.W_px == other.W_px
            && self.C == other.C
            && self.p_patch == other.p_patch
            && self.D == other.D
            && self.V == other.V
            && self.M() == other.M()
            && self.G() == other.G()
            && self.k_max == other.k_max
            && self.B_ring == other.B_ring
            && self.W_win == other.W_win
    }

    /// Validates every PAPER.md §4.1 domain without mutating the configuration.
    ///
    /// Every error is [`VisionError::ConfigInvalid`] and names the offending
    /// field. Non-finite floating-point values are rejected explicitly so NaN
    /// cannot bypass an ordered comparison.
    pub fn validate(&self) -> Result<(), VisionError> {
        for (field, value) in [
            ("ε0", self.ε0),
            ("β_w", self.β_w),
            ("λ_w", self.λ_w),
            ("norm_floor", self.norm_floor),
            ("W_max", self.W_max),
            ("η_p", self.η_p),
            ("η_W", self.η_W),
            ("γ", self.γ),
            ("n_dead", self.n_dead),
            ("δ_h", self.δ_h),
            ("α0", self.α0),
            ("λ", self.λ),
            ("B_cap", self.B_cap),
            ("rho_star", self.rho_star),
            ("η_τ", self.η_τ),
            ("τ_min", self.τ_min),
            ("τ_max", self.τ_max),
            ("β_c", self.β_c),
            ("κ", self.κ),
            ("w_s", self.w_s),
            ("w_r", self.w_r),
            ("w_I", self.w_I),
            ("w_c", self.w_c),
        ] {
            if !value.is_finite() {
                return Err(invalid(field));
            }
        }

        for (field, value) in [
            ("H", self.H),
            ("W_px", self.W_px),
            ("C", self.C),
            ("p_patch", self.p_patch),
            ("D", self.D),
            ("V", self.V),
        ] {
            if value == 0 {
                return Err(invalid(field));
            }
        }
        if self.H % self.p_patch != 0 {
            return Err(invalid("p_patch"));
        }
        if self.W_px % self.p_patch != 0 {
            return Err(invalid("p_patch"));
        }
        // DECISION(lead-review): `k_max = 0` is valid because PAPER.md §4.1
        // explicitly gives it domain `integer ≥ 0`; the positive-dimension rule
        // applies to H/W_px/C/p_patch/D/V, while k_max has its own invariant.
        if self.k_max >= self.V {
            return Err(invalid("k_max"));
        }
        if self.B_ring == 0 {
            return Err(invalid("B_ring"));
        }
        if self.W_win == 0 {
            return Err(invalid("W_win"));
        }
        if self.N_warm == 0 {
            return Err(invalid("N_warm"));
        }
        if self.cap_mult == 0 {
            return Err(invalid("cap_mult"));
        }
        if self.Δt_max_ns == 0 {
            return Err(invalid("Δt_max_ns"));
        }
        if self.guard_ns == 0 {
            return Err(invalid("guard_ns"));
        }

        if self.ε0 <= 0.0 {
            return Err(invalid("ε0"));
        }
        if self.norm_floor <= self.ε0 {
            return Err(invalid("norm_floor"));
        }
        for (field, value) in [
            ("β_w", self.β_w),
            ("β_c", self.β_c),
            ("γ", self.γ),
            ("λ", self.λ),
        ] {
            if value <= 0.0 || value >= 1.0 {
                return Err(invalid(field));
            }
        }
        for (field, value) in [
            ("λ_w", self.λ_w),
            ("η_W", self.η_W),
            ("η_p", self.η_p),
            ("η_τ", self.η_τ),
            ("δ_h", self.δ_h),
            ("w_s", self.w_s),
            ("w_r", self.w_r),
            ("w_I", self.w_I),
            ("w_c", self.w_c),
        ] {
            if value < 0.0 {
                return Err(invalid(field));
            }
        }
        if self.W_max <= 0.0 {
            return Err(invalid("W_max"));
        }
        if self.α0 <= 0.0 {
            return Err(invalid("α0"));
        }
        if self.n_dead <= 0.0 || self.n_dead >= 1.0 - self.γ {
            return Err(invalid("n_dead"));
        }
        if self.B_cap < 1.0 {
            return Err(invalid("B_cap"));
        }
        if self.rho_star <= 0.0 || self.rho_star > 1.0 {
            return Err(invalid("rho_star"));
        }
        if !(0.0..=1.0).contains(&self.τ_min) {
            return Err(invalid("τ_min"));
        }
        if !(0.0..=1.0).contains(&self.τ_max) {
            return Err(invalid("τ_max"));
        }
        if self.τ_min >= self.τ_max {
            return Err(invalid("τ_min/τ_max"));
        }
        if self.κ <= 0.0 || self.κ > 1.0 {
            return Err(invalid("κ"));
        }

        let weight_sum = self.w_s + self.w_r + self.w_I + self.w_c;
        if (weight_sum - 1.0).abs() > WEIGHT_SUM_TOLERANCE {
            return Err(invalid("weights (w_s+w_r+w_I+w_c)"));
        }

        // Derived dimensions must remain representable for allocation and for
        // the checked accessors above. This is a representability check, not a
        // change to any PAPER domain.
        if self.P() == 0 || self.G() == 0 || self.M() == 0 {
            return Err(invalid("derived dimensions P/G/M"));
        }
        Ok(())
    }
}

fn invalid(field: &str) -> VisionError {
    VisionError::ConfigInvalid(field.to_owned())
}

#[cfg(test)]
mod tests {
    use super::{D2_MAX, N_STREAM, PATCH_SUMMARY_DIM, VisionConfig, WEIGHT_SUM_TOLERANCE};
    use crate::error::VisionError;

    fn changed(mutate: impl FnOnce(&mut VisionConfig)) -> VisionConfig {
        let mut config = VisionConfig::default();
        mutate(&mut config);
        config
    }

    fn assert_invalid(config: &VisionConfig, field: &str) {
        match config.validate() {
            Err(VisionError::ConfigInvalid(message)) => {
                assert!(
                    message.contains(field),
                    "error `{message}` does not name `{field}`"
                );
            }
            other => panic!("expected ConfigInvalid for {field}, got {other:?}"),
        }
    }

    fn assert_invalid_with(field: &str, mutate: impl FnOnce(&mut VisionConfig)) {
        let config = changed(mutate);
        assert_invalid(&config, field);
    }

    #[test]
    fn default_config_and_derived_accessors_match_paper() {
        let config = VisionConfig::default();
        config.validate().unwrap();
        assert_eq!(config.P(), 4096);
        assert_eq!(config.G(), 64);
        assert_eq!(config.M(), 384);
        assert_eq!(config.pixel_count(), 4096);
        assert_eq!(config.patch_count(), 64);
        assert_eq!(config.descriptor_dim(), 384);
        assert_eq!(config.vocab_size(), 64);
        assert_eq!(config.N_O(), 65);
        assert_eq!(config.height(), 64);
        assert_eq!(config.width(), 64);
        assert_eq!(config.channels(), 3);
        assert_eq!(PATCH_SUMMARY_DIM, 6);
        assert_eq!(N_STREAM, 18_000);
        assert_eq!(D2_MAX.to_bits(), 4.0_f64.to_bits());
        assert_eq!(config.d2_max().to_bits(), D2_MAX.to_bits());
        assert!((config.s_floor() - 64.0_f64.ln()).abs() <= 1e-15);
        let expected_max = (1.0 / (0.1 * (1.0 - 0.999)) + 64.0).ln();
        assert!((config.s_max() - expected_max).abs() <= 1e-12);
        let expected_scale = 10.0 / (2.0 * (32.0 * 384.0_f64).sqrt());
        assert!((config.s_W0() - expected_scale).abs() <= 1e-15);
    }

    #[test]
    fn zero_dimensions_are_rejected_by_field() {
        let cases: [(&str, fn(&mut VisionConfig)); 6] = [
            ("H", |config| config.H = 0),
            ("W_px", |config| config.W_px = 0),
            ("C", |config| config.C = 0),
            ("p_patch", |config| config.p_patch = 0),
            ("D", |config| config.D = 0),
            ("V", |config| config.V = 0),
        ];
        for (field, mutate) in cases {
            let config = changed(mutate);
            assert_invalid(&config, field);
        }
    }

    #[test]
    fn patch_divisibility_and_integer_domains_are_enforced() {
        let config = changed(|config| config.H = 63);
        assert_invalid(&config, "p_patch");
        let config = changed(|config| config.W_px = 63);
        assert_invalid(&config, "p_patch");

        let cases: [(&str, fn(&mut VisionConfig)); 7] = [
            ("k_max", |config| config.k_max = 64),
            ("B_ring", |config| config.B_ring = 0),
            ("W_win", |config| config.W_win = 0),
            ("N_warm", |config| config.N_warm = 0),
            ("cap_mult", |config| config.cap_mult = 0),
            ("Δt_max_ns", |config| config.Δt_max_ns = 0),
            ("guard_ns", |config| config.guard_ns = 0),
        ];
        for (field, mutate) in cases {
            let config = changed(mutate);
            assert_invalid(&config, field);
        }

        let config = changed(|config| config.k_max = 0);
        config.validate().unwrap();
        let config = changed(|config| config.seed = u64::MAX);
        config.validate().unwrap();
    }

    #[test]
    fn floating_point_domains_are_enforced() {
        let cases: [(&str, fn(&mut VisionConfig)); 31] = [
            ("ε0", |config| config.ε0 = 0.0),
            ("norm_floor", |config| config.norm_floor = 0.0),
            ("β_w", |config| config.β_w = 0.0),
            ("β_w", |config| config.β_w = 1.0),
            ("β_c", |config| config.β_c = 0.0),
            ("β_c", |config| config.β_c = 1.0),
            ("γ", |config| config.γ = 0.0),
            ("γ", |config| config.γ = 1.0),
            ("λ", |config| config.λ = 0.0),
            ("λ", |config| config.λ = 1.0),
            ("λ_w", |config| config.λ_w = -1.0),
            ("η_W", |config| config.η_W = -1.0),
            ("η_p", |config| config.η_p = -1.0),
            ("η_τ", |config| config.η_τ = -1.0),
            ("δ_h", |config| config.δ_h = -1.0),
            ("W_max", |config| config.W_max = 0.0),
            ("α0", |config| config.α0 = 0.0),
            ("n_dead", |config| config.n_dead = 0.0),
            ("B_cap", |config| config.B_cap = 0.5),
            ("rho_star", |config| config.rho_star = 0.0),
            ("rho_star", |config| config.rho_star = 1.1),
            ("τ_min", |config| config.τ_min = -0.1),
            ("τ_min", |config| config.τ_min = 1.1),
            ("τ_max", |config| config.τ_max = -0.1),
            ("τ_max", |config| config.τ_max = 1.1),
            ("κ", |config| config.κ = 0.0),
            ("κ", |config| config.κ = 1.1),
            ("w_s", |config| config.w_s = -0.1),
            ("w_r", |config| config.w_r = -0.1),
            ("w_I", |config| config.w_I = -0.1),
            ("w_c", |config| config.w_c = -0.1),
        ];
        for (field, mutate) in cases {
            let config = changed(mutate);
            assert_invalid(&config, field);
        }

        let config = changed(|config| {
            let upper = 1.0 - config.γ;
            config.n_dead = upper;
        });
        assert_invalid(&config, "n_dead");
        let config = changed(|config| config.τ_min = 0.95);
        assert_invalid(&config, "τ_min");
        let config = changed(|config| config.ε0 = f64::NAN);
        assert_invalid(&config, "ε0");
        let config = changed(|config| config.W_max = f64::INFINITY);
        assert_invalid(&config, "W_max");
    }

    #[test]
    fn non_finite_values_and_cross_field_boundaries_are_rejected() {
        assert_invalid_with("ε0", |config| config.ε0 = f64::NAN);
        assert_invalid_with("β_w", |config| config.β_w = f64::INFINITY);
        assert_invalid_with("λ_w", |config| config.λ_w = f64::NAN);
        assert_invalid_with("norm_floor", |config| config.norm_floor = f64::INFINITY);
        assert_invalid_with("W_max", |config| config.W_max = f64::NAN);
        assert_invalid_with("η_p", |config| config.η_p = f64::INFINITY);
        assert_invalid_with("η_W", |config| config.η_W = f64::NAN);
        assert_invalid_with("γ", |config| config.γ = f64::INFINITY);
        assert_invalid_with("n_dead", |config| config.n_dead = f64::NAN);
        assert_invalid_with("δ_h", |config| config.δ_h = f64::INFINITY);
        assert_invalid_with("α0", |config| config.α0 = f64::NAN);
        assert_invalid_with("λ", |config| config.λ = f64::INFINITY);
        assert_invalid_with("B_cap", |config| config.B_cap = f64::NAN);
        assert_invalid_with("rho_star", |config| config.rho_star = f64::INFINITY);
        assert_invalid_with("η_τ", |config| config.η_τ = f64::NAN);
        assert_invalid_with("τ_min", |config| config.τ_min = f64::INFINITY);
        assert_invalid_with("τ_max", |config| config.τ_max = f64::NAN);
        assert_invalid_with("β_c", |config| config.β_c = f64::INFINITY);
        assert_invalid_with("κ", |config| config.κ = f64::NAN);
        assert_invalid_with("w_s", |config| config.w_s = f64::INFINITY);
        assert_invalid_with("w_r", |config| config.w_r = f64::NAN);
        assert_invalid_with("w_I", |config| config.w_I = f64::INFINITY);
        assert_invalid_with("w_c", |config| config.w_c = f64::NAN);

        assert_invalid_with("norm_floor", |config| {
            let floor = config.ε0;
            config.norm_floor = floor;
        });
        assert_invalid_with("τ_min/τ_max", |config| {
            config.τ_min = 0.8;
            config.τ_max = 0.7;
        });

        let config = changed(|config| {
            config.τ_min = 0.0;
            config.τ_max = 1.0;
            config.rho_star = 1.0;
        });
        config.validate().unwrap();
    }

    #[test]
    fn weight_sum_tolerance_has_the_documented_boundaries() {
        for delta in [-5e-13, 5e-13] {
            let config = changed(|config| config.w_s += delta);
            config.validate().unwrap();
        }
        for delta in [-1e-9, 1e-9] {
            let config = changed(|config| config.w_s += delta);
            assert_invalid(&config, "weights");
        }
        assert_eq!(WEIGHT_SUM_TOLERANCE.to_bits(), 1e-12_f64.to_bits());
    }

    #[test]
    fn immutable_group_ignores_mutable_fields_and_detects_every_dimension() {
        let base = VisionConfig::default();
        let mut mutable = base.clone();
        mutable.seed = 99;
        mutable.ε0 = 0.0002;
        mutable.β_w = 0.998;
        mutable.λ_w = 0.0002;
        mutable.norm_floor = 0.002;
        mutable.W_max = 11.0;
        mutable.η_p = 0.02;
        mutable.η_W = 0.006;
        mutable.γ = 0.98;
        mutable.n_dead = 0.002;
        mutable.N_warm = 101;
        mutable.δ_h = 0.06;
        mutable.α0 = 0.2;
        mutable.λ = 0.998;
        mutable.B_cap = 201.0;
        mutable.rho_star = 0.3;
        mutable.η_τ = 0.02;
        mutable.τ_min = 0.06;
        mutable.τ_max = 0.94;
        mutable.β_c = 0.96;
        mutable.κ = 0.6;
        mutable.w_s = 0.4;
        mutable.w_r = 0.2;
        mutable.w_I = 0.2;
        mutable.w_c = 0.2;
        mutable.Δt_max_ns = 500_000_001;
        mutable.guard_ns = 60_000_000_001;
        mutable.cap_mult = 5;
        assert!(base.same_immutable_group(&mutable));
        mutable.validate().unwrap();

        let variants = [
            changed(|config| config.H = 32),
            changed(|config| config.W_px = 32),
            changed(|config| config.C = 1),
            changed(|config| config.p_patch = 4),
            changed(|config| config.D = 16),
            changed(|config| config.V = 32),
            changed(|config| config.k_max = 4),
            changed(|config| config.B_ring = 8),
            changed(|config| config.W_win = 1000),
        ];

        for config in variants {
            assert!(!base.same_immutable_group(&config));
        }
    }
}
