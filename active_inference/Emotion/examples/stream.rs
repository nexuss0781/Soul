//! End-to-end demonstration of the engine: Component II exact sequential
//! state estimation over the paper §8 worked instance and a multi-record AGI
//! telemetry stream, closing with the Component III batch calibration,
//! asymptotic standard errors and Proposition 8 invariance.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example stream
//! ```

use emotion_engine::{
    Engine, ForcingSegment, ModelParams, Record, ScalarObservation, SquareRootEngine,
    TimestampFrame, Tolerance, WhitenedPair,
};

fn main() {
    // Paper §8 parameters. `L` is the Cholesky factor of `D = [[0.3, 0.08], [0.08, 0.2]]`.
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
        [0.1, 0.05],                 // μ
        l,                           // L (D = L Lᵀ)
        [0.4, -0.1],                 // m₀
        [[0.7, 0.15], [0.15, 0.45]], // P₀
        [0.2, -0.12],                // u₀
        0.0,                         // t₀
    );

    let mut engine = Engine::new(params).expect("admissible parameters");
    let mut sqrt_engine = SquareRootEngine::new(params).expect("admissible parameters");

    println!(
        "initialized @t={}: m={:?}, tr(P)={:.6}",
        engine.current_time(),
        engine.state().m,
        engine.gaussian_state().mmse_trace()
    );

    // Paper §8 worked-instance observation at τ = 0.5.
    let step = engine
        .process_detailed(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .expect("valid observation");
    sqrt_engine
        .process(Record::observe(0.5, 0.3, [1.0, 0.4], 0.2))
        .expect("valid square-root observation");

    let innov = step.innovation.expect("observation emits innovation");
    println!("\nobserve @0.5: m⁻={:?} -> m⁺={:?}", step.m_minus, step.m);
    println!(
        "  P⁺={:?}, ℓ={:.6}, z={:.6}, p(y|H)={:.6}",
        step.p,
        innov.log_density,
        innov.z,
        innov.predictive_density()
    );
    println!(
        "  SquareRootEngine agreement |Δm|={:.2e}",
        (step.m[0] - sqrt_engine.state().m[0]).hypot(step.m[1] - sqrt_engine.state().m[1])
    );

    // Atomic §2.1 Def. 1 timestamp frame at τ = 1.0: simultaneous scalar
    // measurements + forcing change + read emission.
    let simultaneous = [
        ScalarObservation::new(0.18, [0.9, -0.2], 0.15),
        ScalarObservation::new(-0.09, [0.1, 1.0], 0.25),
    ];
    let reading = engine
        .process_frame(TimestampFrame::new(
            1.0,
            &simultaneous,
            Some([0.0, 0.0]),
            true,
        ))
        .expect("valid frame")
        .expect("frame emits reading");
    println!("\nframe @1.0: m={:?}, P={:?}", reading.m, reading.p);

    // Predictable missing observation at τ = 1.3 (§2.2, §4.1: no assimilation).
    let absent = engine
        .process_optional_observation(1.3, None, [1.0, 0.0], 0.2)
        .expect("valid absent slot");
    assert!(absent.is_none());

    // Correlated 2-channel sensor vector at τ = 1.6 whitened via pre-core adapter (§2.2).
    let whitened = WhitenedPair::whiten(
        1.6,
        [0.12, -0.05],
        [[1.0, 0.2], [-0.3, 0.9]],
        [[0.20, 0.06], [0.06, 0.18]],
        &Tolerance::default(),
    )
    .expect("valid SPD sensor covariance");
    engine
        .process_batch_atomic(&whitened.records)
        .expect("valid whitened pair");

    // Same-time and multi-segment future predictions (§4.4).
    let pred_now = engine
        .predictive_at_current([1.0, 0.4], 0.2)
        .expect("valid current predictive distribution");
    let (lo, hi) = pred_now.symmetric_interval(1.96).unwrap();
    let horizon = engine
        .predict_schedule(&[
            ForcingSegment::new(0.5, [0.0, 0.0]),
            ForcingSegment::new(0.5, [0.25, -0.1]),
        ])
        .expect("valid schedule");

    let diag = engine.innovation_diagnostics();
    println!(
        "\nsame-time predictive 95% interval: [{lo:.6}, {hi:.6}] (mean={:.6}, std={:.6})",
        pred_now.mean,
        pred_now.std_dev()
    );
    println!("1.0-unit planned horizon state: m={:?}", horizon.m);
    println!(
        "streaming diagnostics: n_obs={}, ∑ℓ={:.6}, mean(z)={:.4}, mean(NIS)={:.4}",
        diag.count(),
        diag.log_likelihood(),
        diag.mean_z().unwrap_or(0.0),
        diag.mean_nis().unwrap_or(0.0)
    );

    // ---- Component III: batch calibration (paper §5.1, §5.3) ----------------
    // The streaming engine above *uses* parameters; calibration inverts the
    // process: given a record stream, recover parameters that explain it.
    println!("\n--- Component III: batch calibration (§5.1) ---");

    use emotion_engine::calibration::{
        calibrate, simulate_observation_stream, FactorParams, ObservationDesign, OptimizerConfig,
    };

    // Generate a calibration dataset from the same model (paper §5.3 step 1).
    let design = ObservationDesign::default();
    let stream = simulate_observation_stream(&params, &design, 2026).expect("dataset generated");
    println!(
        "calibration dataset: {} scalar observations over a {:.0}-unit horizon",
        stream.records.len(),
        design.horizon
    );

    let config = OptimizerConfig {
        max_iterations: 6_000,
        max_evaluations: 150_000,
        simplex_rel_tol: 1e-7,
        regularization: 0.0,
        restarts: 4,
        seed: 0x5eed,
        bounds: Some(FactorParams::default_bounds()),
    };
    let result = calibrate(&params, &stream.records, &config).expect("calibration succeeded");
    println!(
        "fitted ∑ℓ = {:.6}  (truth on its own data: {:.6})",
        result.log_likelihood,
        emotion_engine::calibration::calibration_log_likelihood(&params, &stream.records)
            .expect("truth likelihood")
    );

    match result.standard_errors(&stream.records) {
        Some(se) => {
            println!("asymptotic SEs over the 19-d factor vector: {se:?}");
        }
        None => println!("observed information near-singular: standard errors unavailable"),
    }

    // §5.2 Proposition 8: an orthogonal coordinate transform leaves the
    // likelihood invariant — the recovered factors are coordinates, not
    // absolute physical quantities.
    let c = 0.7_f64.cos();
    let s = 0.7_f64.sin();
    let transform =
        emotion_engine::CoordinateTransform::new([[c, -s], [s, c]]).expect("invertible T");
    let invariance = emotion_engine::calibration::likelihood_invariance_error(
        &params,
        &stream.records,
        &transform,
        &params.tolerance,
    )
    .expect("invariance evaluated");
    println!("Prop. 8 likelihood invariance error under orthogonal T: {invariance:.3e}");
}
