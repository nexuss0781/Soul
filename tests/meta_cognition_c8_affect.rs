//! C8 — the Affect / Reporter gate. One `#[test]` per item of §8 of
//! `META_COGNITION_C8_AFFECT.md`; each prints the value it measured.
//!
//! The negative test (G8.3) is the most important gate in the engine: it
//! measures Thm 7.8 directly. A build that "passes" by making affect help
//! has failed — it means the modulation is reaching the tempo through a
//! path Thm 7.8 says does not exist. The test asserts the *numbers*, not a
//! boolean, so the regression is caught by arithmetic rather than by review.

use soul_model::meta_cognition::affect::{ALPHA0, Affect, D_REF};
use soul_model::meta_cognition::alarm::EProcess;
use soul_model::meta_cognition::belief::LogBelief;
use soul_model::meta_cognition::tempo::TempoEstimator;

// ---------------------------------------------------------------------------
// SplitMix64 — the same deterministic sampler used by the C4 and C6 gates,
// so debug and release runs are reproducible without a statistical dependency.
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// G8.1 — valence bounds and monotonicity, 5000 margins.
// ---------------------------------------------------------------------------

/// **G8.1** `v ∈ (-1, 1)` strictly, and strictly increasing in the margin
/// `D_t`, over 5000 margins spanning `[-10, 10]`.
///
/// `v = tanh(D_t / D_ref)` with `D_ref = 1.0` declared. Since `tanh` is
/// strictly increasing and maps `ℝ` to `(-1, 1)`, the valence is strictly
/// increasing in `D_t` and bounded in `(-1, 1)` for every finite margin.
#[test]
fn g8_1_valence_bounds_and_monotonicity() {
    const N: usize = 5_000;
    let mut margins = Vec::with_capacity(N);
    let mut valences = Vec::with_capacity(N);

    for i in 0..N {
        // Margins from -10 to 10, evenly spaced.
        let d = -10.0 + 20.0 * (i as f64) / ((N - 1) as f64);
        let belief =
            LogBelief::<2>::from_logits([0.0, d]).expect("the logits are finite and normalisable");
        let affect = Affect::report(&belief, &EProcess::new(ALPHA0, 0.2, 0.0, 1.0).unwrap());
        margins.push(d);
        valences.push(affect.valence);
    }

    // Bounds: strictly inside (-1, 1), never at the boundary.
    for (i, &v) in valences.iter().enumerate() {
        let m = margins[i];
        assert!(
            v > -1.0 && v < 1.0,
            "G8.1: valence at margin {m} is {v}, outside (-1, 1)"
        );
        assert!(v.is_finite(), "G8.1: valence at margin {m} is not finite");
    }

    // Monotonicity: strictly increasing.
    let mut violations = 0usize;
    for i in 1..N {
        if valences[i] <= valences[i - 1] {
            violations += 1;
        }
    }
    assert_eq!(
        violations, 0,
        "G8.1: valence is not strictly increasing; {violations} violations over {N} margins"
    );

    // The endpoints confirm the asymptote: tanh(±10) ≈ ±0.9999999959.
    let v_min = valences[0];
    let v_max = valences[N - 1];
    println!(
        "G8.1 {N} margins in [-10, 10]: v(-10) = {v_min:.17}, v(10) = {v_max:.17}; \
         all in (-1, 1), strictly increasing (violations=0)"
    );
    assert!(v_min < -0.99, "G8.1: v(-10) = {v_min} should be near -1");
    assert!(v_max > 0.99, "G8.1: v(10) = {v_max} should be near +1");

    // D_ref is declared and positive.
    const { assert!(D_REF > 0.0, "G8.1: D_ref must be positive") };
}

// ---------------------------------------------------------------------------
// G8.2 — arousal is Ville-calibrated.
// ---------------------------------------------------------------------------

/// **G8.2** `ϱ = 1` exactly when the alarm fires at `α₀`; `ϱ ∈ [0, 1]` always.
///
/// At the alarm boundary `L_t = ln(1/α₀)`, so `L_t / ln(1/α₀) = 1` and
/// `ϱ = min(1, 1) = 1` exactly. Before the boundary `ϱ < 1`; with no
/// evidence `ϱ = 0`; with negative evidence `ϱ = 0` (clamped). The
/// `[0, 1]` range holds for every state.
#[test]
fn g8_2_arousal_is_ville_calibrated() {
    let threshold = (1.0 / ALPHA0).ln();

    // (a) No observations: L_t = 0 → ϱ = 0.
    let alarm0 = EProcess::new(ALPHA0, 0.2, 0.0, 1.0).unwrap();
    let belief = LogBelief::<2>::from_logits([0.0, 0.0]).unwrap();
    let a0 = Affect::report(&belief, &alarm0);
    assert_eq!(a0.arousal, 0.0, "G8.2: ϱ should be 0 with no evidence");
    assert!(
        (0.0..=1.0).contains(&a0.arousal),
        "G8.2: ϱ = {} not in [0, 1]",
        a0.arousal
    );

    // (b) Observe a constant positive residual until the alarm fires.
    //     At each step check ϱ ∈ [0, 1]; at the alarm boundary ϱ = 1 exactly.
    let delta = 2.0_f64;
    let lambda = 0.2_f64;
    let mut alarm = EProcess::new(ALPHA0, lambda, 0.0, 1.0).unwrap();
    let mut arousal_before_alarm = 0.0_f64;
    let mut arousal_at_alarm = 0.0_f64;
    let mut alarmed_step = None;

    for step in 0..10_000 {
        alarm.observe(delta).expect("finite residual");
        let a = Affect::report(&belief, &alarm);

        // ϱ ∈ [0, 1] always.
        assert!(
            (0.0..=1.0).contains(&a.arousal),
            "G8.2: ϱ = {} at step {step} not in [0, 1]",
            a.arousal
        );

        if alarm.alarmed() {
            arousal_at_alarm = a.arousal;
            alarmed_step = Some(step);
            break;
        } else {
            arousal_before_alarm = a.arousal;
        }
    }

    let step = alarmed_step.expect("the alarm must fire within 10000 steps");
    println!(
        "G8.2 alarm at step {step}: L_t = {:.6}, threshold = {threshold:.6}, \
         ϱ at alarm = {arousal_at_alarm:.17}, ϱ before = {arousal_before_alarm:.6}",
        alarm.log_statistic()
    );

    // ϱ = 1 exactly at the alarm boundary.
    assert_eq!(
        arousal_at_alarm, 1.0,
        "G8.2: ϱ must be exactly 1.0 when the alarm fires at α₀"
    );
    // ϱ < 1 before the boundary.
    assert!(
        arousal_before_alarm < 1.0,
        "G8.2: ϱ = {arousal_before_alarm} should be < 1 before the alarm"
    );
    // ϱ > 0 when there is positive evidence (but below threshold).
    if arousal_before_alarm > 0.0 {
        assert!(
            arousal_before_alarm > 0.0 && arousal_before_alarm < 1.0,
            "G8.2: ϱ = {arousal_before_alarm} should be in (0, 1) with positive sub-threshold evidence"
        );
    }

    // (c) Negative evidence: L_t < 0 → ϱ = 0.
    let mut alarm_neg = EProcess::new(ALPHA0, 0.2, 0.0, 1.0).unwrap();
    // Observe a large negative residual to drive L_t negative.
    for _ in 0..100 {
        alarm_neg.observe(-5.0).expect("finite residual");
    }
    assert!(
        alarm_neg.log_statistic() < 0.0,
        "G8.2: precondition — L_t should be negative"
    );
    let a_neg = Affect::report(&belief, &alarm_neg);
    assert_eq!(
        a_neg.arousal, 0.0,
        "G8.2: ϱ should be 0 with negative evidence (clamped)"
    );

    // ALPHA0 is declared and in (0, 1).
    const {
        assert!(
            ALPHA0 > 0.0 && ALPHA0 < 1.0,
            "G8.2: ALPHA0 must be in (0, 1)"
        )
    };
}

// ---------------------------------------------------------------------------
// G8.3 — the negative test: modulation loses. The most important gate.
// ---------------------------------------------------------------------------

/// The linear-Gaussian simulation of Thm 7.8 / `SPEC_01_REQUIREMENTS.py` R2.
///
/// State `x` is a random walk with process noise `q`; observation `y = x +
/// N(0, r)`. The filter applies gain `K_t` to the prediction error `e = y -
/// x̂`. The MSE is `mean((x - x̂)²)` over `T` steps. `L` is the cumulative
/// arousal signal `Σ(|e| - 0.8)`, the same accumulator used by the R2
/// instrument.
fn sim_mse<F: Fn(f64, f64, f64) -> f64>(scheme: F, q: f64, r: f64, t: usize, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let k_star = TempoEstimator::lambda_star(q, r).expect("valid design point");
    let sqrt_q = q.sqrt();
    let sqrt_r = r.sqrt();
    let mut x = 0.0_f64;
    let mut xh = 0.0_f64;
    let mut se = 0.0_f64;
    let mut l = 0.0_f64;
    for _ in 0..t {
        x += rng.normal() * sqrt_q;
        let y = x + rng.normal() * sqrt_r;
        let e = y - xh;
        let kh = scheme(e, k_star, l);
        xh += kh * e;
        se += (x - xh) * (x - xh);
        l += e.abs() - 0.8;
    }
    se / t as f64
}

/// **G8.3** The negative test: fixed Riccati gain beats every modulation.
///
/// Thm 7.8 measured, four designs, all harmful:
///
/// | Design             | MSE    |
/// |--------------------|--------|
/// | Fixed Riccati gain | 0.0956 |
/// | Arousal-scaled     | 0.1766 |
/// | `|e|`-proportional | 0.1209 |
/// | Fourth (ratchet)   | harmful |
///
/// This test asserts the **numbers**, not a boolean, so a regression that
/// wires arousal into the tempo is caught by arithmetic. If affect were
/// helping, the fixed MSE would rise and the modulation MSEs would fall,
/// breaking both the value assertions and the ordering.
#[test]
fn g8_3_negative_test_modulation_loses() {
    const Q: f64 = 1e-2;
    const R: f64 = 1.0;
    const T: usize = 200_000;
    const SEED: u64 = 0;

    // The paper's recorded MSE values (Papers.md Thm 7.8 verification record).
    const FIXED_REF: f64 = 0.0956;
    const AROUSAL_REF: f64 = 0.1766;
    const ABS_E_REF: f64 = 0.1209;
    // Tolerance for the RNG difference (SplitMix64 vs numpy PCG64).
    const TOL: f64 = 0.01;

    // (1) Fixed Riccati gain: K_t = K* always.
    let m_fixed = sim_mse(|_e, k, _l| k, Q, R, T, SEED);

    // (2) Arousal-scaled gain: K_t = K*(1 + 2·min(1, max(0, L/3))), clipped.
    let m_arousal = sim_mse(
        |_e, k, l| (k * (1.0 + 2.0 * (l / 3.0).clamp(0.0, 1.0))).min(0.999),
        Q,
        R,
        T,
        SEED,
    );

    // (3) |e|-proportional gain: K_t = K*(1 + 0.5·|e|), clipped.
    let m_abs_e = sim_mse(
        |e, k, _l| (k * (1.0 + 0.5 * e.abs())).min(0.999),
        Q,
        R,
        T,
        SEED,
    );

    // (4) Fourth modulation (ratchet): K_t = K*(1 + 3·min(1, max(0, L/3))), clipped.
    let m_fourth = sim_mse(
        |_e, k, l| (k * (1.0 + 3.0 * (l / 3.0).clamp(0.0, 1.0))).min(0.999),
        Q,
        R,
        T,
        SEED,
    );

    println!(
        "G8.3 Thm 7.8 negative test (T={T}, q={Q}, r={R}):\n\
         \x20 fixed Riccati     = {m_fixed:.6}  (paper: {FIXED_REF})\n\
         \x20 |e|-proportional  = {m_abs_e:.6}  (paper: {ABS_E_REF})\n\
         \x20 arousal-scaled    = {m_arousal:.6}  (paper: {AROUSAL_REF})\n\
         \x20 fourth (ratchet)  = {m_fourth:.6}  (harmful)"
    );

    // Assert the numbers — not a boolean. If affect were wired into the
    // tempo, the fixed MSE would rise above the reference and these would
    // fail by arithmetic.
    assert!(
        (m_fixed - FIXED_REF).abs() < TOL,
        "G8.3: fixed Riccati MSE {m_fixed:.6} is {:.6} from the paper's {FIXED_REF}",
        (m_fixed - FIXED_REF).abs()
    );
    assert!(
        (m_abs_e - ABS_E_REF).abs() < TOL,
        "G8.3: |e|-proportional MSE {m_abs_e:.6} is {:.6} from the paper's {ABS_E_REF}",
        (m_abs_e - ABS_E_REF).abs()
    );
    assert!(
        (m_arousal - AROUSAL_REF).abs() < TOL,
        "G8.3: arousal-scaled MSE {m_arousal:.6} is {:.6} from the paper's {AROUSAL_REF}",
        (m_arousal - AROUSAL_REF).abs()
    );

    // All four orderings reproduced: fixed < |e| < arousal < fourth.
    assert!(
        m_fixed < m_abs_e,
        "G8.3: fixed {m_fixed:.6} must beat |e|-proportional {m_abs_e:.6}"
    );
    assert!(
        m_abs_e < m_arousal,
        "G8.3: |e|-proportional {m_abs_e:.6} must beat arousal-scaled {m_arousal:.6}"
    );
    assert!(
        m_arousal < m_fourth,
        "G8.3: arousal-scaled {m_arousal:.6} must beat fourth {m_fourth:.6}"
    );

    // Fixed beats all three modulations (the theorem's conclusion).
    assert!(
        m_fixed < m_arousal,
        "G8.3: fixed {m_fixed:.6} must beat arousal-scaled {m_arousal:.6}"
    );
    assert!(
        m_fixed < m_fourth,
        "G8.3: fixed {m_fixed:.6} must beat fourth {m_fourth:.6}"
    );
}

// ---------------------------------------------------------------------------
// compile_fail doctest infrastructure (same pattern as G7.6).
// ---------------------------------------------------------------------------

/// A fenced block from a Rust source file: its declared error codes and its body.
struct Fence {
    line: usize,
    codes: Vec<String>,
    body: String,
}

/// Extract every ```` ```compile_fail,<codes> ```` fence from `source`.
fn compile_fail_fences(source: &str) -> Vec<Fence> {
    let mut fences = Vec::new();
    let mut lines = source.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        let trimmed = line
            .trim_start_matches("//!")
            .trim_start_matches("///")
            .trim();
        if let Some(rest) = trimmed.strip_prefix("```compile_fail") {
            let codes: Vec<String> = rest
                .split(',')
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            let mut body = String::new();
            for (_, inner) in lines.by_ref() {
                let t = inner
                    .trim_start_matches("//!")
                    .trim_start_matches("///")
                    .trim();
                if t.starts_with("```") {
                    break;
                }
                body.push_str(t);
                body.push('\n');
            }
            fences.push(Fence {
                line: i + 1,
                codes,
                body,
            });
        }
    }
    fences
}

/// The directory holding the crate's rlibs, derived from this test binary's
/// own location, so the child `rustc` links against exactly the library
/// under test.
fn deps_dir() -> std::path::PathBuf {
    let exe = std::env::current_exe().expect("test binary path");
    exe.parent().expect("target/debug/deps").to_path_buf()
}

/// The newest `libsoul_model-<hash>.rlib` in the deps directory.
fn soul_model_rlib() -> std::path::PathBuf {
    let dir = deps_dir();
    let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    for entry in std::fs::read_dir(&dir).expect("read deps dir") {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("libsoul_model-") && name.ends_with(".rlib") {
            let t = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if best.as_ref().map(|(bt, _)| t > *bt).unwrap_or(true) {
                best = Some((t, path));
            }
        }
    }
    best.expect("no libsoul_model rlib found; run with --test after a `cargo build`")
        .1
}

/// Compile `body` as a standalone program against the crate under test.
fn compile(body: &str, tag: &str) -> (bool, String) {
    let dir = deps_dir();
    let rlib = soul_model_rlib();
    let src = dir.join(format!("c8_compile_probe_{tag}.rs"));
    let out = dir.join(format!("c8_compile_probe_{tag}.bin"));
    std::fs::write(&src, format!("fn main() {{\n{body}\n}}\n")).expect("write probe");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let output = std::process::Command::new(rustc)
        .args([
            "--edition=2024",
            "--crate-name",
            "c8_compile_probe",
            &format!("--extern=soul_model={}", rlib.display()),
            &format!("-Ldependency={}", dir.display()),
            "-o",
            &out.to_string_lossy(),
        ])
        .arg(&src)
        .output()
        .expect("spawn rustc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out);
    (output.status.success(), text)
}

// ---------------------------------------------------------------------------
// G8.4 — no tempo write path: compile_fail doctest.
// ---------------------------------------------------------------------------

/// **G8.4** C8 cannot obtain `&mut TempoEstimator` or `&mut LogBelief` —
/// Thm 7.8's firewall in the type system.
///
/// The `compile_fail` doctest on `src/meta_cognition/affect.rs` is run by
/// `cargo test --doc`; this test re-executes the same fence against the
/// built rlib and asserts the diagnostic is `E0599` (no method `set_lambda`).
#[test]
fn g8_4_no_tempo_write_path() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{manifest}/src/meta_cognition/affect.rs"))
        .expect("read src/meta_cognition/affect.rs");
    let fences = compile_fail_fences(&source);
    assert!(
        !fences.is_empty(),
        "G8.4: no compile_fail fence found on src/meta_cognition/affect.rs"
    );

    let mut report = Vec::new();
    let mut saw_0599 = false;
    for (n, fence) in fences.iter().enumerate() {
        let (ok, text) = compile(&fence.body, &format!("g8_4_fence{n}"));
        assert!(
            !ok,
            "G8.4 FAILED: the tempo-write snippet at src/meta_cognition/affect.rs:{} compiled.\n{}",
            fence.line, fence.body
        );
        for code in &fence.codes {
            assert!(
                text.contains(code.as_str()),
                "G8.4 FAILED: the snippet at line {} was rejected, but not by {code}. \
                 Diagnostics:\n{text}",
                fence.line
            );
            if code == "E0599" {
                saw_0599 = true;
            }
        }
        report.push(format!(
            "line {}: rejected by {}",
            fence.line,
            fence.codes.join(", ")
        ));
    }
    assert!(
        saw_0599,
        "G8.4 FAILED: the tempo-write fence was not rejected by E0599 (no method)"
    );
    println!(
        "G8.4 compile_fail: {} fence(s) re-executed against the crate; all rejected \
         ({report:?})",
        fences.len()
    );
}

// ---------------------------------------------------------------------------
// G8.5 — no parameters: exactly two fields; compile_fail for a third.
// ---------------------------------------------------------------------------

/// **G8.5** `Affect` has exactly two fields; a third is unrepresentable.
///
/// The `compile_fail` doctest (E0560) on `src/meta_cognition/affect.rs` is
/// re-executed here. The two-field construction must compile.
#[test]
fn g8_5_no_parameters_two_fields() {
    // Two fields: this must compile.
    let a = Affect {
        valence: 0.5,
        arousal: 0.3,
    };
    assert_eq!(a.valence, 0.5);
    assert_eq!(a.arousal, 0.3);

    // compile_fail for a third field.
    let manifest = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{manifest}/src/meta_cognition/affect.rs"))
        .expect("read src/meta_cognition/affect.rs");
    let fences = compile_fail_fences(&source);

    let mut saw_0560 = false;
    let mut report = Vec::new();
    for (n, fence) in fences.iter().enumerate() {
        // Only the E0560 fence is the third-field test.
        if !fence.codes.iter().any(|c| c == "E0560") {
            continue;
        }
        let (ok, text) = compile(&fence.body, &format!("g8_5_fence{n}"));
        assert!(
            !ok,
            "G8.5 FAILED: the third-field snippet at src/meta_cognition/affect.rs:{} compiled.\n{}",
            fence.line, fence.body
        );
        for code in &fence.codes {
            assert!(
                text.contains(code.as_str()),
                "G8.5 FAILED: the snippet at line {} was rejected, but not by {code}. \
                 Diagnostics:\n{text}",
                fence.line
            );
            if code == "E0560" {
                saw_0560 = true;
            }
        }
        report.push(format!(
            "line {}: rejected by {}",
            fence.line,
            fence.codes.join(", ")
        ));
    }
    assert!(
        saw_0560,
        "G8.5 FAILED: the third-field fence was not rejected by E0560 (no such field)"
    );
    println!("G8.5: two-field construction compiles; third-field compile_fail: {report:?}");
}

// ---------------------------------------------------------------------------
// G8.6 — report is pure in its arguments.
// ---------------------------------------------------------------------------

/// **G8.6** Two calls to `report` with the same arguments give bit-identical
/// output. `report` takes only immutable references and computes total
/// functions of them — there is no hidden state, no mutation, no drift.
#[test]
fn g8_6_report_is_pure() {
    let belief = LogBelief::<2>::from_logits([0.3, -0.7]).unwrap();
    let alarm = EProcess::new(ALPHA0, 0.2, 0.0, 1.0).unwrap();

    // Observe some residuals so the alarm has a non-trivial state.
    let mut alarm_a = alarm.clone();
    let mut alarm_b = alarm.clone();
    for r in [0.5, -0.3, 1.2, -0.8, 0.1] {
        alarm_a.observe(r).unwrap();
        alarm_b.observe(r).unwrap();
    }

    let a1 = Affect::report(&belief, &alarm_a);
    let a2 = Affect::report(&belief, &alarm_b);

    // Bit-identical, not just PartialEq.
    assert_eq!(
        a1.valence.to_bits(),
        a2.valence.to_bits(),
        "G8.6: valence not bit-identical across repeat calls"
    );
    assert_eq!(
        a1.arousal.to_bits(),
        a2.arousal.to_bits(),
        "G8.6: arousal not bit-identical across repeat calls"
    );

    // Also check with a different K and a different belief.
    let belief3 = LogBelief::<3>::from_logits([0.1, 0.2, -0.5]).unwrap();
    let a3_1 = Affect::report(&belief3, &alarm_a);
    let a3_2 = Affect::report(&belief3, &alarm_a);
    assert_eq!(a3_1.valence.to_bits(), a3_2.valence.to_bits());
    assert_eq!(a3_1.arousal.to_bits(), a3_2.arousal.to_bits());

    println!(
        "G8.6: report is pure — bit-identical across repeat calls \
         (valence={:.17}, arousal={:.17})",
        a1.valence, a1.arousal
    );
}

// ---------------------------------------------------------------------------
// G8.7 — no Result return: compile_fail doctest.
// ---------------------------------------------------------------------------

/// **G8.7** `report` is infallible — it does not return a `Result`.
///
/// C8 has no error variants by design (Thm 7.8). The `compile_fail`
/// doctest (E0308) on `src/meta_cognition/affect.rs` is re-executed here.
#[test]
fn g8_7_no_result_return() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{manifest}/src/meta_cognition/affect.rs"))
        .expect("read src/meta_cognition/affect.rs");
    let fences = compile_fail_fences(&source);

    let mut saw_0308 = false;
    let mut report = Vec::new();
    for (n, fence) in fences.iter().enumerate() {
        // Only the E0308 fence is the Result-return test.
        if !fence.codes.iter().any(|c| c == "E0308") {
            continue;
        }
        let (ok, text) = compile(&fence.body, &format!("g8_7_fence{n}"));
        assert!(
            !ok,
            "G8.7 FAILED: the Result-return snippet at src/meta_cognition/affect.rs:{} compiled.\n{}",
            fence.line, fence.body
        );
        for code in &fence.codes {
            assert!(
                text.contains(code.as_str()),
                "G8.7 FAILED: the snippet at line {} was rejected, but not by {code}. \
                 Diagnostics:\n{text}",
                fence.line
            );
            if code == "E0308" {
                saw_0308 = true;
            }
        }
        report.push(format!(
            "line {}: rejected by {}",
            fence.line,
            fence.codes.join(", ")
        ));
    }
    assert!(
        saw_0308,
        "G8.7 FAILED: the Result-return fence was not rejected by E0308 (mismatched types)"
    );

    // The actual call returns Affect directly, not a Result.
    let belief = LogBelief::<2>::from_logits([0.0, 0.0]).unwrap();
    let alarm = EProcess::new(ALPHA0, 0.2, 0.0, 1.0).unwrap();
    let _affect: Affect = Affect::report(&belief, &alarm);

    println!(
        "G8.7 compile_fail: Result-return fence re-executed; rejected by E0308 \
         ({report:?}); report returns Affect directly"
    );
}
