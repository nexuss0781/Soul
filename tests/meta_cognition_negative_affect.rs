use soul_model::meta_cognition::{
    belief::LogBelief,
    detector::Detector,
    tempo::TempoEstimator,
    tensor::gain::{ActiveBound, admit_gain},
    types::LogEvidence,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9007199254740992.0
    }
    fn normal(&mut self) -> f64 {
        let u = self.unit().max(f64::MIN_POSITIVE);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn mse<F: Fn(f64, f64, f64) -> f64>(f: F, t: usize) -> f64 {
    let mut rng = Rng(0);
    let (q, r) = (1e-2, 1.0);
    let k = TempoEstimator::lambda_star(q, r).unwrap();
    let mut x = 0.0;
    let mut xh = 0.0;
    let mut l = 0.0;
    let mut loss = 0.0;
    for _ in 0..t {
        x += rng.normal() * q.sqrt();
        let y = x + rng.normal() * r.sqrt();
        let e = y - xh;
        let gain = f(e, k, l);
        xh += gain * e;
        loss += (x - xh).powi(2);
        l += e.abs() - 0.8;
    }
    loss / t as f64
}

#[test]
fn n1_fixed_riccati_beats_affect_modulation() {
    let fixed = mse(|_, k, _| k, 200_000);
    let arousal = mse(
        |_, k, l| (k * (1.0 + 2.0 * (l / 3.0).clamp(0.0, 1.0))).min(0.999),
        200_000,
    );
    let abs_e = mse(|e, k, _| (k * (1.0 + 0.5 * e.abs())).min(0.999), 200_000);
    println!(
        "N1 measured fixed={fixed:.4}, arousal={arousal:.4}, abs_e={abs_e:.4}; references 0.0956, 0.1766, 0.1209"
    );
    assert!((fixed - 0.0956).abs() < 0.01);
    assert!((arousal - 0.1766).abs() < 0.01);
    assert!((abs_e - 0.1209).abs() < 0.01);
    assert!(fixed < arousal && fixed < abs_e);
}

#[test]
fn n2_birkhoff_is_not_a_general_modulus() {
    let mut rng = Rng(0xB14010);
    let mut failures = 0;
    let total = 400;
    for _ in 0..total {
        let k = 2 + (rng.next() as usize % 4);
        let mut matrix = vec![vec![0.0; k]; k];
        for row in &mut matrix {
            for x in row.iter_mut() {
                *x = 0.1 + 1.5 * rng.unit();
            }
            let sum: f64 = row.iter().sum();
            for x in row {
                *x /= sum;
            }
        }
        matrix[0][0] = -matrix[0][0].abs() - 0.1;
        let delta = (matrix[0].iter().sum::<f64>() - 1.0) / k as f64;
        for x in &mut matrix[0] {
            *x -= delta;
        }
        let admitted = admit_gain(matrix, true).unwrap();
        if admitted.rho_birkhoff.is_none() {
            failures += 1;
            assert_eq!(admitted.active_bound, ActiveBound::Oscillation);
        }
    }
    let rate = failures as f64 / total as f64;
    println!(
        "N2 nonpositive matrices where Birkhoff is inadmissible: {failures}/{total} ({rate:.3}), required >0.03"
    );
    assert!(rate > 0.03);
}

fn slow_learner_stream(seed: u64) -> (Option<usize>, f64, bool) {
    const K: usize = 3;
    const T: usize = 1500;
    const G: f64 = 0.9898658459190475;
    let lambda = TempoEstimator::lambda_star(1e-2 + 1e-4, 1.0 + 1e-4).unwrap();
    let mut rng = Rng(seed);
    let mut belief = LogBelief::<K>::from_logits([0.0; K]).unwrap();
    let mut error_detector = Detector::new(10.0).unwrap();
    let mut residual_detector = Detector::new(12.0).unwrap();
    let mut alarm_at = None;
    let mut residual_max: f64 = 0.0;
    for t in 0..T {
        let truth = match t / 500 {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        let mean = if truth == 0 { 1.0 } else { 0.0 };
        let z = mean + rng.normal();
        let raw = std::array::from_fn(|k| {
            let mu = if k == truth { 1.0 } else { 0.0 };
            let g = -0.5 * (z - mu).powi(2);
            g.signum() * 2.0 * (1.0 + g.abs() / 2.0).ln()
        });
        let evidence = LogEvidence::new(raw).unwrap();
        belief.temper(&evidence, lambda, G).unwrap();
        let predicted = belief
            .as_slice()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let signed_error = if predicted == truth { -1.0 } else { 1.0 };
        if alarm_at.is_none() && error_detector.push(signed_error).unwrap() {
            alarm_at = Some(t + 1);
        }
        // The generative residual z - E[z | truth] has the required zero null mean.
        let residual = z - mean;
        if residual_detector.push(residual).unwrap() {
            return (alarm_at, f64::INFINITY, false);
        }
        residual_max = residual_max.max(residual_detector.maximum().unwrap().into_statistic());
    }
    (alarm_at, residual_max, true)
}

#[test]
fn n3_error_stream_alarms_by_thirty_but_residual_stream_is_silent() {
    let (alarm, residual_max, silent) = slow_learner_stream(1);
    println!(
        "N3 seeded slow learner: error alarm at {:?}; residual max={residual_max:.4} through 1500 epochs with two switches",
        alarm
    );
    assert!(alarm.is_some_and(|t| t <= 30));
    assert!(silent && residual_max < 12.0);
}

trait MaximumStatistic {
    fn into_statistic(self) -> f64;
}
impl MaximumStatistic for soul_model::meta_cognition::detector::ExactMaximum {
    fn into_statistic(self) -> f64 {
        match self {
            Self::Exact(p) => p.statistic,
            Self::Capped { bound, .. } => bound,
        }
    }
}
