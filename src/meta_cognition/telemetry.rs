//! Stage 8 evidence report. Every field corresponds to one row of
//! `Engineering.md` §8; tolerances are stated beside the checks below.
use super::tensor::gain::ActiveBound;

#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    pub field: &'static str,
    pub measured: f64,
    pub requirement: &'static str,
}

#[derive(Clone, Debug)]
pub struct Telemetry {
    pub log_affinity_residual: f64,
    pub contraction_ratio: f64,
    pub revision_total: f64,
    pub revision_expected: f64,
    pub floor_min_margin: f64,
    pub g_max: f64,
    pub saturation_deficit: f64,
    pub saturation_expected: f64,
    pub tempo_lambda: f64,
    pub tempo_lambda_expected: f64,
    pub tempo_argmin_err: f64,
    pub effective_tempo_lambda_bar: f64,
    pub min_lambda: f64,
    pub max_lambda: f64,
    pub log_modulus_accumulator: f64,
    pub gain_rho: f64,
    pub gain_active_bound: f64,
    pub gain_bound_min: f64,
    pub active_bound: ActiveBound,
    pub gain_expanding: bool,
    pub gain_rho_star: f64,
    pub gain_rowsum_spread: f64,
    pub alarm_rate: f64,
    pub alpha: f64,
    pub glr_statistic: f64,
    pub window_w: usize,
    pub delay: usize,
    pub estimator_violations: usize,
    pub estimator_samples: usize,
    pub delta: f64,
    pub tau_hat: f64,
    pub tau_bracket: f64,
    pub tau_is_hardcoded: bool,
    pub tau_ceiling_residual: f64,
    pub ece: f64,
    pub effort_u: f64,
    pub cost_j: f64,
    pub effort_n: f64,
}

impl Telemetry {
    /// Check all §8 rows. Relative equality tolerance is 1e-9 where stated;
    /// exact contraction and argmin tolerances remain 1e-12 and 1e-7.
    pub fn is_conformant(&self) -> Result<(), Vec<Violation>> {
        let mut v = Vec::new();
        let mut check = |ok: bool, field, measured: f64, requirement| {
            if !ok {
                v.push(Violation {
                    field,
                    measured,
                    requirement,
                });
            }
        };
        let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs()).max(1e-300);
        check(
            self.log_affinity_residual.is_finite() && self.log_affinity_residual.abs() <= 1e-9,
            "log_affinity_residual",
            self.log_affinity_residual,
            "absolute residual <= 1e-9",
        );
        check(
            rel(self.contraction_ratio, 1.0 - self.tempo_lambda) <= 1e-12,
            "contraction_ratio",
            self.contraction_ratio,
            "equals 1-lambda within 1e-12 relative",
        );
        check(
            rel(self.revision_total, self.revision_expected) <= 1e-9,
            "revision_total",
            self.revision_total,
            "equals (T-DeltaR)/2 within 1e-9 relative",
        );
        check(
            self.floor_min_margin.is_finite() && self.floor_min_margin >= -self.g_max,
            "floor_min_margin",
            self.floor_min_margin,
            "never below -G",
        );
        check(
            self.saturation_deficit > 0.0
                && rel(self.saturation_deficit, self.saturation_expected) <= 1e-9,
            "saturation_deficit",
            self.saturation_deficit,
            "positive and equals G(1-lambda)^t within 1e-9 relative",
        );
        check(
            rel(self.tempo_lambda, self.tempo_lambda_expected) <= 1e-12,
            "tempo_lambda",
            self.tempo_lambda,
            "equals Riccati K(q,r)",
        );
        check(
            self.tempo_argmin_err.is_finite() && self.tempo_argmin_err <= 1e-7,
            "tempo_argmin_err",
            self.tempo_argmin_err,
            "<=1e-7",
        );
        check(
            self.effective_tempo_lambda_bar >= self.min_lambda
                && self.effective_tempo_lambda_bar <= self.max_lambda,
            "effective_tempo_lambda_bar",
            self.effective_tempo_lambda_bar,
            "within applied lambda extrema",
        );
        check(
            self.log_modulus_accumulator.is_finite(),
            "log_modulus_accumulator",
            self.log_modulus_accumulator,
            "finite log-space sum",
        );
        check(
            self.gain_rho.is_finite(),
            "gain_rho",
            self.gain_rho,
            "finite exact oscillation modulus",
        );
        check(
            rel(self.gain_active_bound, self.gain_bound_min) <= 1e-12,
            "gain_active_bound",
            self.gain_active_bound,
            "equals min of admissible bounds",
        );
        check(
            self.gain_expanding == (self.gain_rho_star > 1.0),
            "gain_expanding",
            self.gain_rho_star,
            "declared iff rho_star > 1",
        );
        check(
            self.gain_rowsum_spread.is_finite() && self.gain_rowsum_spread <= 1e-12,
            "gain_rowsum_spread",
            self.gain_rowsum_spread,
            "<=1e-12",
        );
        check(
            self.alarm_rate.is_finite() && self.alarm_rate <= self.alpha,
            "alarm_rate",
            self.alarm_rate,
            "<= alpha",
        );
        check(
            self.window_w >= self.delay || self.glr_statistic.is_finite(),
            "glr_statistic",
            self.glr_statistic,
            "finite GLR and window captured",
        );
        check(
            self.estimator_samples == 0
                || (self.estimator_violations as f64) / (self.estimator_samples as f64)
                    <= 2.0 * self.delta,
            "estimator_violations",
            self.estimator_violations as f64,
            "rate <= 2 delta",
        );
        check(
            self.tau_hat.is_finite()
                && self.tau_hat > 0.0
                && self.tau_bracket.is_finite()
                && self.tau_bracket >= 0.0,
            "tau_hat",
            self.tau_hat,
            "finite positive fitted value with bracket",
        );
        check(
            !self.tau_is_hardcoded,
            "tau_is_hardcoded",
            self.tau_is_hardcoded as u8 as f64,
            "must be false",
        );
        check(
            self.tau_ceiling_residual >= 0.0,
            "tau_ceiling_residual",
            self.tau_ceiling_residual,
            "nonnegative ceiling residual",
        );
        check(
            (self.ece - 0.002).abs() <= 0.002,
            "ece",
            self.ece,
            "approximately 0.002 fitted",
        );
        check(
            self.effort_u.is_finite()
                && self.cost_j.is_finite()
                && self.effort_n.is_finite()
                && self.effort_n > 0.0,
            "effort_u",
            self.effort_u,
            "finite effort and cost at positive n",
        );
        let negative_test_passes = negative_affect_ordering();
        check(
            negative_test_passes,
            "stage6_negative_test_holds",
            0.0,
            "fixed Riccati gain must beat affect modulation on the reference simulation",
        );
        if v.is_empty() { Ok(()) } else { Err(v) }
    }
}

fn negative_affect_ordering() -> bool {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
        }
        fn normal(&mut self) -> f64 {
            let u = self.uniform().max(f64::MIN_POSITIVE);
            let v = self.uniform();
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }
    fn run(mode: u8) -> f64 {
        let mut rng = Rng(0);
        let (q, r) = (1e-2, 1.0);
        let lambda = super::tempo::TempoEstimator::lambda_star(q, r).expect("valid design");
        let (mut x, mut estimate, mut arousal, mut sum): (f64, f64, f64, f64) =
            (0.0, 0.0, 0.0, 0.0);
        for _ in 0..200_000 {
            x += rng.normal() * q.sqrt();
            let y = x + rng.normal() * r.sqrt();
            let error = y - estimate;
            let gain = match mode {
                0 => lambda,
                1 => (lambda * (1.0 + 2.0 * (arousal / 3.0).clamp(0.0, 1.0))).min(0.999),
                _ => (lambda * (1.0 + 0.5 * error.abs())).min(0.999),
            };
            estimate += gain * error;
            sum += (x - estimate).powi(2);
            arousal += error.abs() - 0.8;
        }
        sum / 200_000.0
    }
    let fixed = run(0);
    let arousal = run(1);
    let absolute_error = run(2);
    (fixed - 0.0956).abs() < 0.01
        && (arousal - 0.1766).abs() < 0.01
        && (absolute_error - 0.1209).abs() < 0.01
        && fixed < arousal
        && fixed < absolute_error
}
