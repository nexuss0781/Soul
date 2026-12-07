//! Streaming throughput benchmark (paper §7, Thm 10).
//!
//! Benchmarks both [`Engine`] (Joseph covariance form) and
//! [`SquareRootEngine`] (Givens-QR square-root covariance form) over 1,000,000
//! mixed records. Both perform `O(1)` work and `O(1)` working memory per
//! record, with zero heap allocations. The suite closes with the Component III
//! calibration objective (§5.1 Eq. 18): one streaming pass per evaluation of
//! the factor-vector objective, the cost driver of batch calibration.
//!
//! Run with:
//!
//! ```sh
//! cargo bench
//! ```

use emotion_engine::calibration::{
    calibration_log_likelihood, model_from_factor_vec, FactorParams,
};
use emotion_engine::{Engine, ModelParams, Record, SquareRootEngine};

/// Deterministic xorshift64* generator (no third-party dependencies).
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn next_record(rng: &mut Rng, i: usize, t: &mut f64) -> Record {
    *t += rng.uniform(0.001, 0.02);
    match i % 4 {
        0 | 1 => {
            let y = rng.uniform(-1.0, 1.0);
            let h = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
            let r = rng.uniform(0.1, 1.0);
            Record::observe(*t, y, h, r)
        }
        2 => {
            let u = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)];
            Record::set_input(*t, u)
        }
        _ => Record::read(*t),
    }
}

fn main() {
    let a: [[f64; 2]; 2] = [[0.8, 0.22], [0.22, 0.5]];
    let d: [[f64; 2]; 2] = [[0.3, 0.08], [0.08, 0.2]];
    let l = [
        [d[0][0].sqrt(), 0.0],
        [
            d[1][0] / d[0][0].sqrt(),
            (d[1][1] - d[1][0] * d[1][0] / d[0][0]).sqrt(),
        ],
    ];
    let params = ModelParams::new(
        a,
        [0.1, 0.05],
        l,
        [0.4, -0.1],
        [[0.7, 0.15], [0.15, 0.45]],
        [0.2, -0.12],
        0.0,
    );

    const N: usize = 1_000_000;

    // 1. Joseph covariance streaming engine.
    let mut engine = Engine::new(params).expect("admissible parameters");
    let mut rng = Rng(0x5eed_1205);
    let mut t = 0.0;
    let start = std::time::Instant::now();
    for i in 0..N {
        engine.process(next_record(&mut rng, i, &mut t)).unwrap();
    }
    let elapsed_joseph = start.elapsed();

    // 2. Square-root covariance streaming engine.
    let mut sqrt_engine = SquareRootEngine::new(params).expect("admissible parameters");
    let mut rng_sq = Rng(0x5eed_1205);
    let mut t_sq = 0.0;
    let start_sq = std::time::Instant::now();
    for i in 0..N {
        sqrt_engine
            .process(next_record(&mut rng_sq, i, &mut t_sq))
            .unwrap();
    }
    let elapsed_sqrt = start_sq.elapsed();

    let s_j = engine.state();
    let s_q = sqrt_engine.state();
    println!("records processed     : {N}");
    println!(
        "Joseph Engine         : {:.1} ns/record ({:.1} M records/s)",
        elapsed_joseph.as_nanos() as f64 / N as f64,
        N as f64 / elapsed_joseph.as_secs_f64() / 1e6
    );
    println!(
        "SquareRootEngine      : {:.1} ns/record ({:.1} M records/s)",
        elapsed_sqrt.as_nanos() as f64 / N as f64,
        N as f64 / elapsed_sqrt.as_secs_f64() / 1e6
    );
    println!(
        "final Joseph state    : t={:.3}, m={:?}, ℓ={:.3}",
        s_j.t, s_j.m, s_j.log_likelihood
    );
    println!(
        "final Sqrt agreement  : |Δm|={:.2e}, |Δℓ|={:.2e}",
        (s_j.m[0] - s_q.m[0]).hypot(s_j.m[1] - s_q.m[1]),
        (s_j.log_likelihood - s_q.log_likelihood).abs()
    );

    // 3. Component III calibration objective (§5.1 Eq. 18): one objective
    //    evaluation is one streaming pass over the dataset. Benchmark that
    //    pass — the per-evaluation cost of the batch calibrator.
    const CAL_N: usize = 20_000;
    const CAL_EVALS: usize = 50;
    let cal_stream = emotion_engine::calibration::simulate_observation_stream(
        &params,
        &emotion_engine::calibration::ObservationDesign {
            n_observations: CAL_N,
            ..Default::default()
        },
        0x1111_2222,
    )
    .expect("dataset generated");
    let init_factors = FactorParams::from_model(&params).expect("factor extraction");
    let init_vec = init_factors.to_vec();
    let tol = params.tolerance;
    let t0 = params.t0;

    let start_cal = std::time::Instant::now();
    let mut total_ll = 0.0;
    for _ in 0..CAL_EVALS {
        let m = model_from_factor_vec(&init_vec, t0, &tol).expect("admissible factor vector");
        total_ll += calibration_log_likelihood(&m, &cal_stream.records).expect("finite likelihood");
    }
    let elapsed_cal = start_cal.elapsed();
    println!("\ncalibration dataset   : {CAL_N} records, {CAL_EVALS} objective evaluations");
    println!(
        "Calibration objective : {:.1} ns/record ({:.2} M records/s), Σℓ={:.1}",
        elapsed_cal.as_nanos() as f64 / (CAL_N * CAL_EVALS) as f64,
        (CAL_N * CAL_EVALS) as f64 / elapsed_cal.as_secs_f64() / 1e6,
        total_ll
    );
}
