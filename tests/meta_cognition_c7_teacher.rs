//! C7 — the Teacher Interface's gate. One `#[test]` per item of §7 of
//! `META_COGNITION_C7_TEACHER.md`; each prints the value it measured.
//!
//! Where an item's required value is itself a mathematical quantity, the test
//! re-derives it independently of the crate under test (the binary entropy, the
//! Hoeffding width, the Beta posterior mean) rather than comparing the
//! implementation with itself.

use soul_model::meta_cognition::MetaError;
use soul_model::meta_cognition::teacher::{
    TeacherErrorPosterior, TeacherRecord, Timestamp, bits_required,
};

/// A record builder for the gate inputs. The five fields are Cor 7.6's levers
/// in declaration order: `z`, `e`, `n`, `timing`, `supplies_confidence`.
fn record(z: bool, e: f64, n: u64, timing: u64, supplies_confidence: bool) -> TeacherRecord {
    TeacherRecord {
        z,
        e,
        n,
        timing: Timestamp::new(timing),
        supplies_confidence,
    }
}

// ---------------------------------------------------------------------------
// G7.1 — H(a*|o) at quality 0.9 is the published requirement; monotone.
// ---------------------------------------------------------------------------

/// **G7.1** `bits_required(0.9)` is `H(S|O)` for the symmetric channel of
/// Thm 7.2 at quality 0.9, required `0.4690` to `1e-4`, and monotone in
/// quality.
///
/// The exact quantity for the symmetric channel with uniform `S` is the binary
/// entropy `h(1 - q)` in bits — `h(0.1) = 0.4689955935892812…` — and the
/// anchor is its correct 4-decimal rounding, `0.4690`. The test checks the
/// shape (non-increasing on `[0.5, 1]`, symmetric) independently of the value,
/// and the log-base diagnostic: the natural-log value at quality `0.9` is
/// `0.3250829733914482`, `0.1439` from the anchor, outside the band by three
/// orders of magnitude.
#[test]
fn g7_1_bits_required_at_quality_nine_tenths_and_monotone() {
    let h = bits_required(0.9).expect("0.9 is a channel quality");
    let exact = -(0.1_f64 * 0.1_f64.log2() + 0.9_f64 * 0.9_f64.log2());
    let natural_log = -(0.1_f64 * 0.1_f64.ln() + 0.9_f64 * 0.9_f64.ln());
    println!(
        "G7.1 H(a*|o) at quality 0.9 = {h:.17} (binary entropy h(0.1) = {exact:.17}); \
         required 0.4690 to 1e-4; |h - 0.4690| = {:.6e}; natural-log value = {natural_log:.16}, \
         {:.6} from the anchor",
        (h - 0.4690).abs(),
        (natural_log - 0.4690).abs()
    );

    // Shape: as the channel approaches perfection H -> 0, so on [0.5, 1] the
    // function is non-increasing. Symmetric: h(q) = h(1 - q).
    let steps = 100_000usize;
    let mut violations = 0usize;
    let mut prev = f64::INFINITY;
    for i in 0..=steps {
        let q = 0.5 + 0.5 * (i as f64) / (steps as f64);
        let v = bits_required(q).expect("q is in [0.5, 1]");
        if v > prev {
            violations += 1;
        }
        prev = v;
    }
    let mut symmetry = 0.0_f64;
    for i in 0..=steps {
        let q = 0.5 * (i as f64) / (steps as f64);
        let diff =
            (bits_required(q).expect("q in [0, 0.5]") - bits_required(1.0 - q).expect("1-q")).abs();
        symmetry = symmetry.max(diff);
    }
    println!(
        "G7.1 monotone non-increasing on [0.5, 1]: violations={violations} over {steps} steps; \
         symmetry max |h(q) - h(1 - q)| = {symmetry:.3e}"
    );
    assert_eq!(violations, 0, "G7.1: H(a*|o) increased as quality rose");
    assert!(
        symmetry <= 1e-15,
        "G7.1: H(a*|o) is not symmetric in quality"
    );
    assert!(
        (h - 0.4690).abs() <= 1e-4,
        "G7.1: H(a*|o) at quality 0.9 is {h:.17}, which is {:.6e} from 0.4690, \
         outside the required 1e-4 band",
        (h - 0.4690).abs()
    );
    // The base is pinned to bits: the natural-log value cannot pass the band.
    assert!(
        (natural_log - 0.4690).abs() > 1e-4,
        "G7.1: the natural-log diagnostic no longer distinguishes the base"
    );
}

// ---------------------------------------------------------------------------
// G7.2 — H(a*|o) = 0 iff the channel is deterministic; <= 1e-12 at quality 1.
// ---------------------------------------------------------------------------

/// **G7.2** `H(a*|o) = 0` iff the channel is deterministic: exactly `0` at
/// quality `0` and `1`, at most `1e-12` at quality `1.0`, and strictly
/// positive at every representable quality strictly between them.
#[test]
fn g7_2_bits_required_zero_iff_the_channel_is_deterministic() {
    let h_one = bits_required(1.0).expect("1.0 is a channel quality");
    let h_zero = bits_required(0.0).expect("0.0 is a channel quality");
    let h_half = bits_required(0.5).expect("0.5 is a channel quality");
    println!(
        "G7.2 h(1.0) = {h_one:.3e}, h(0.0) = {h_zero:.3e}, h(0.5) = {h_half:.17} \
         (H(S) = 1 bit at an uninformative channel)"
    );
    assert!(
        h_one <= 1e-12,
        "G7.2: H(a*|o) at quality 1.0 is {h_one:.3e}, above 1e-12"
    );
    assert_eq!(
        h_one, 0.0,
        "G7.2: a deterministic channel must give exactly 0"
    );
    assert_eq!(
        h_zero, 0.0,
        "G7.2: a deterministic anti-channel must give exactly 0"
    );
    assert_eq!(h_half, 1.0, "G7.2: H(S) = 1 bit at quality 0.5");

    // Every representable non-deterministic quality has strictly positive H,
    // including the two extremes nearest to the deterministic points.
    let below_one = f64::from_bits(1.0_f64.to_bits() - 1);
    let smallest_positive = f64::from_bits(1);
    let mut probes = vec![
        smallest_positive,
        1e-300,
        1e-17,
        1e-12,
        1e-6,
        0.000_001,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        1.0 - 1e-9,
        1.0 - 1e-12,
        1.0 - 1e-15,
        below_one,
    ];
    for i in 1..1000 {
        probes.push(i as f64 / 1000.0);
    }
    let mut minimum = f64::INFINITY;
    for q in probes {
        let v = bits_required(q).expect("q is in [0, 1]");
        assert!(
            v > 0.0,
            "G7.2: H(a*|o) = {v:.3e} at non-deterministic quality {q}"
        );
        minimum = minimum.min(v);
    }
    println!(
        "G7.2 every non-deterministic probe has H > 0; smallest sampled positive value {minimum:.3e}"
    );
}

// ---------------------------------------------------------------------------
// G7.3 — half-widths at n = 10^2, 10^3, 10^4 shrink as n^{-1/2}.
// ---------------------------------------------------------------------------

/// **G7.3** Thm 7.3's certificate half-widths at `n = 10^2, 10^3, 10^4` are
/// `0.1224, 0.0387, 0.0122` — the `n^{-1/2}` law — and the `n < 100` floor
/// refuses.
#[test]
fn g7_3_half_widths_shrink_as_n_minus_half() {
    let delta = 0.05_f64;
    let ns = [100_u64, 1_000, 10_000];
    let stated = [0.1224_f64, 0.0387, 0.0122];
    let mut widths = Vec::new();
    for (&n, &want) in ns.iter().zip(stated.iter()) {
        let width = record(true, 0.07, n, 0, true)
            .half_width(delta)
            .expect("n is at or above the calibration floor");
        let reference = ((1.0_f64 / delta).ln() / (2.0 * n as f64)).sqrt();
        let rel = (width - reference).abs() / reference;
        println!(
            "G7.3 n={n:6} half_width={width:.17} reference={reference:.17} \
             stated={want:.4} rendered={width:.4} rel_err={rel:.3e}"
        );
        assert!(rel <= 1e-15, "G7.3: width differs from Thm 7.3's formula");
        assert_eq!(
            format!("{width:.4}"),
            format!("{want:.4}"),
            "G7.3: width at n={n} does not render as the stated 4-decimal value"
        );
        assert!(
            (width - want).abs() <= 5e-5,
            "G7.3: width at n={n} is {width:.17}, not {want} to 4 decimals"
        );
        widths.push(width);
    }

    let root_ten = 10.0_f64.sqrt();
    let r1 = widths[0] / widths[1];
    let r2 = widths[1] / widths[2];
    println!("G7.3 n^(-1/2) ratios: {r1:.15} and {r2:.15}, sqrt(10) = {root_ten:.15}");
    assert!(
        (r1 - root_ten).abs() <= 1e-12 && (r2 - root_ten).abs() <= 1e-12,
        "G7.3: widths do not scale as n^(-1/2)"
    );

    // Below the calibration floor: refused, not clamped.
    let below = record(true, 0.07, 99, 0, true);
    assert_eq!(
        below.half_width(delta),
        Err(MetaError::InsufficientSamples),
        "G7.3: n = 99 must be refused"
    );
    let at_floor = record(true, 0.07, 100, 0, true);
    assert!(
        at_floor.half_width(delta).is_ok(),
        "G7.3: n = 100 is the floor and must be admitted"
    );
    println!("G7.3 floor: n=99 -> InsufficientSamples; n=100 admitted");
}

// ---------------------------------------------------------------------------
// G7.4 — posterior-mean error estimate vs truth at n = 4000, exact rational.
// ---------------------------------------------------------------------------

/// **G7.4** The Beta(1, 1) posterior mean `(a0 + k) / (a0 + b0 + n)` of
/// Thm 7.3 against the true error rate `e = 0.07` at `n = 4000`: the estimate
/// is exactly `281/4002`, hence the deviation is the fixed rational
/// `43/200100 = 2.1489255372313844e-4`, to `1e-15`.
///
/// The deterministic centring of the label stream is `k = n * e = 280`
/// disagreements; the posterior mean there is the exact expectation
/// `E[(a0 + k) / (a0 + b0 + n)] = (a0 + n e) / (a0 + b0 + n)`, so this test is
/// seed-free. The deviation is a deterministic prior bias
/// `(a0(1 - p) - b0 p) / (a0 + b0 + n)` with `a0 = b0 = 1`; pinning that exact
/// rational is strictly stronger than any ceiling.
#[test]
fn g7_4_posterior_mean_error_estimate_vs_truth_at_n_4000() {
    let n = 4_000_u32;
    let truth = 0.07_f64;
    let errors = (truth * n as f64).round() as u32;
    let mut posterior = TeacherErrorPosterior::new();
    for t in 0..n {
        posterior
            .observe(t >= errors)
            .expect("a finite label stream never overflows");
    }
    let estimate = posterior.mean();
    let deviation = (estimate - truth).abs();
    let expectation = (1.0 + truth * n as f64) / (2.0 + n as f64);
    let pinned = 43.0 / 200_100.0;
    println!(
        "G7.4 n={n} k={errors} posterior_mean={estimate:.17} expectation={expectation:.17} \
         truth={truth} |deviation|={deviation:.17e} required 43/200100 = {pinned:.17e} to 1e-15; \
         |deviation - 43/200100| = {:.3e}",
        (deviation - pinned).abs()
    );
    assert_eq!(posterior.samples(), n as u64);
    assert!(
        (estimate - expectation).abs() <= 1e-15,
        "G7.4: the posterior mean at k = n e must equal the exact expectation"
    );
    assert!(
        (estimate - 281.0 / 4002.0).abs() <= 1e-15,
        "G7.4: the posterior mean at n = 4000, k = 280 must be exactly 281/4002"
    );
    assert!(
        (deviation - pinned).abs() <= 1e-15,
        "G7.4: deviation {deviation:.17e} is {:.3e} from the pinned rational 43/200100 = {pinned:.17e}",
        (deviation - pinned).abs()
    );
}

// ---------------------------------------------------------------------------
// G7.5 — supplies_confidence = false is refused unless the caller opts in.
// ---------------------------------------------------------------------------

/// **G7.5** A record with `supplies_confidence = false` is `Err` unless the
/// caller passes the recorded default-`tau` opt-in flag; both paths are
/// tested, and no other field combination admits it.
#[test]
fn g7_5_supplies_confidence_false_refused_unless_opt_in() {
    let no_feedback = record(true, 0.07, 4_000, 10, false);
    assert_eq!(
        no_feedback.validate(),
        Err(MetaError::NoConfidenceFeedback),
        "G7.5: validate() must refuse a feedback-free teacher"
    );
    assert_eq!(
        no_feedback.validate_with_opt_in(false),
        Err(MetaError::NoConfidenceFeedback),
        "G7.5: an explicit opt-in flag of false is the same refusal"
    );
    assert_eq!(
        no_feedback.validate_with_opt_in(true),
        Ok(()),
        "G7.5: the recorded default-tau opt-in admits the feedback-free teacher"
    );

    let previous = record(true, 0.07, 4_000, 5, true);
    assert_eq!(
        no_feedback.validate_after(&previous, false),
        Err(MetaError::NoConfidenceFeedback)
    );
    assert_eq!(no_feedback.validate_after(&previous, true), Ok(()));

    let with_feedback = record(true, 0.07, 4_000, 10, true);
    assert_eq!(with_feedback.validate(), Ok(()));
    assert_eq!(with_feedback.validate_with_opt_in(false), Ok(()));
    assert_eq!(with_feedback.validate_with_opt_in(true), Ok(()));

    // No other field combination admits a feedback-free record silently.
    let mut refused = 0usize;
    for &e in &[0.0_f64, 0.07, 0.5, 1.0] {
        for n in [100_u64, 4_000] {
            for z in [false, true] {
                let r = record(z, e, n, 7, false);
                assert_eq!(r.validate(), Err(MetaError::NoConfidenceFeedback));
                refused += 1;
            }
        }
    }
    println!(
        "G7.5 supplies_confidence=false: 4 paths refused, opt-in admitted; \
         {refused} other field combinations all refused without the flag"
    );
}

// ---------------------------------------------------------------------------
// G7.6 — a sixth field is unrepresentable: compile_fail doctest.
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

/// The directory holding the crate's rlibs, derived from this test binary's own
/// location, so the child `rustc` links against exactly the library under test.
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
    let src = dir.join(format!("c7_compile_probe_{tag}.rs"));
    let out = dir.join(format!("c7_compile_probe_{tag}.bin"));
    std::fs::write(&src, format!("fn main() {{\n{body}}}\n")).expect("write probe");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let output = std::process::Command::new(rustc)
        .args([
            "--edition=2024",
            "--crate-name",
            "c7_compile_probe",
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

/// **G7.6** A sixth field is unrepresentable — Cor 7.6 in the type system.
///
/// The `compile_fail` doctest on `src/meta_cognition/teacher.rs` is run by
/// `cargo test --doc`; this test re-executes the same fence against the built
/// rlib under `cargo test` and asserts the diagnostic is `E0560` (no such
/// field). It also destructures all five named fields without `..`, a pattern
/// that fails to compile if a sixth field ever appears.
#[test]
fn g7_6_sixth_field_is_unrepresentable() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{manifest}/src/meta_cognition/teacher.rs"))
        .expect("read src/meta_cognition/teacher.rs");
    let fences = compile_fail_fences(&source);
    assert!(
        !fences.is_empty(),
        "G7.6: no compile_fail fence found on src/meta_cognition/teacher.rs"
    );

    let mut report = Vec::new();
    let mut saw_0560 = false;
    for (n, fence) in fences.iter().enumerate() {
        let (ok, text) = compile(&fence.body, &format!("fence{n}"));
        assert!(
            !ok,
            "G7.6 FAILED: the sixth-field snippet at src/meta_cognition/teacher.rs:{} compiled.\n{}",
            fence.line, fence.body
        );
        for code in &fence.codes {
            assert!(
                text.contains(code.as_str()),
                "G7.6 FAILED: the snippet at line {} was rejected, but not by {code}. \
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
        "G7.6 FAILED: the sixth-field fence was not rejected by E0560 (no such field)"
    );

    // Exactly five fields: an exhaustive pattern without `..` fails to compile
    // (E0027) if a sixth field is ever added to the struct.
    let full = record(true, 0.07, 4_000, 1, true);
    let TeacherRecord {
        z: _,
        e: _,
        n: _,
        timing: _,
        supplies_confidence: _,
    } = full;

    println!(
        "G7.6 compile_fail: {} fence(s) re-executed against the crate; all rejected \
         ({report:?}); the exhaustive five-field pattern compiles",
        fences.len()
    );
}

// ---------------------------------------------------------------------------
// G7.7 — bad inputs give three distinct errors.
// ---------------------------------------------------------------------------

/// **G7.7** `e = 1.5`, `e = NaN`, and a non-monotone `timing` give three
/// distinct errors: `BadErrorRate`, `NonFinite`, and `BadTiming`.
#[test]
fn g7_7_bad_inputs_give_three_distinct_errors() {
    let good = record(true, 0.07, 4_000, 100, true);
    let err_range = record(true, 1.5, 4_000, 100, true)
        .validate()
        .expect_err("e = 1.5 is outside [0, 1]");
    let err_nan = record(true, f64::NAN, 4_000, 100, true)
        .validate()
        .expect_err("e = NaN is not finite");
    let err_timing = record(true, 0.07, 4_000, 99, true)
        .validate_after(&good, false)
        .expect_err("a correction at epoch 99 after epoch 100 is non-monotone");

    println!(
        "G7.7 e=1.5 -> {err_range:?} (\"{err_range}\"); \
         e=NaN -> {err_nan:?} (\"{err_nan}\"); \
         timing 99 after 100 -> {err_timing:?} (\"{err_timing}\")"
    );

    assert_eq!(err_range, MetaError::BadErrorRate);
    assert_eq!(err_nan, MetaError::NonFinite);
    assert_eq!(err_timing, MetaError::BadTiming);
    assert_ne!(err_range, err_nan, "G7.7: e=1.5 and e=NaN must differ");
    assert_ne!(
        err_range, err_timing,
        "G7.7: e=1.5 and bad timing must differ"
    );
    assert_ne!(
        err_nan, err_timing,
        "G7.7: e=NaN and bad timing must differ"
    );

    // Equal timestamps are monotone; a later timestamp is monotone.
    assert_eq!(
        record(true, 0.07, 4_000, 100, true).validate_after(&good, false),
        Ok(())
    );
    assert_eq!(
        record(true, 0.07, 4_000, 101, true).validate_after(&good, false),
        Ok(())
    );
    // Non-finite e is refused before the range test (NaN is not BadErrorRate).
    assert_eq!(
        record(true, f64::INFINITY, 4_000, 100, true).validate(),
        Err(MetaError::NonFinite)
    );
    assert_eq!(
        record(true, f64::NEG_INFINITY, 4_000, 100, true).validate(),
        Err(MetaError::NonFinite)
    );
}

// ---------------------------------------------------------------------------
// G7.8 — all six refusal variants are reachable.
// ---------------------------------------------------------------------------

/// **G7.8** All six C7 refusal variants are reachable, each triggered here:
/// `NoConfidenceFeedback`, `InsufficientSamples`, `BadErrorRate`, `BadTiming`,
/// `NonFinite`, `BadChannelQuality`.
#[test]
fn g7_8_all_six_refusal_variants_are_reachable() {
    let previous = record(true, 0.07, 4_000, 10, true);
    let triggers: [(&str, MetaError); 6] = [
        (
            "NoConfidenceFeedback",
            record(true, 0.07, 4_000, 0, false)
                .validate()
                .expect_err("no confidence feedback"),
        ),
        (
            "InsufficientSamples",
            record(true, 0.07, 99, 0, true)
                .half_width(0.05)
                .expect_err("n = 99 is below the calibration floor"),
        ),
        (
            "BadErrorRate",
            record(true, 1.5, 4_000, 0, true)
                .validate()
                .expect_err("e = 1.5 is outside [0, 1]"),
        ),
        (
            "BadTiming",
            record(true, 0.07, 4_000, 9, true)
                .validate_after(&previous, false)
                .expect_err("timing regressed from 10 to 9"),
        ),
        (
            "NonFinite",
            record(true, f64::NAN, 4_000, 0, true)
                .validate()
                .expect_err("e = NaN is not finite"),
        ),
        (
            "BadChannelQuality",
            bits_required(1.5).expect_err("channel quality 1.5 is outside [0, 1]"),
        ),
    ];

    let mut names = Vec::new();
    for (name, err) in &triggers {
        println!("G7.8 {name} -> {err:?} (\"{err}\")");
        names.push(*name);
    }
    assert_eq!(names.len(), 6);
    assert_eq!(triggers[0].1, MetaError::NoConfidenceFeedback);
    assert_eq!(triggers[1].1, MetaError::InsufficientSamples);
    assert_eq!(triggers[2].1, MetaError::BadErrorRate);
    assert_eq!(triggers[3].1, MetaError::BadTiming);
    assert_eq!(triggers[4].1, MetaError::NonFinite);
    assert_eq!(triggers[5].1, MetaError::BadChannelQuality);
    let mut distinct: Vec<MetaError> = Vec::new();
    for (_, e) in &triggers {
        if !distinct.contains(e) {
            distinct.push(*e);
        }
    }
    assert_eq!(
        distinct.len(),
        6,
        "G7.8: the six refusals must be six distinct variants"
    );
    println!("G7.8 all six C7 refusal variants triggered: {names:?}");
}

// ---------------------------------------------------------------------------
// Domain and degenerate-input coverage (not a numbered gate).
// ---------------------------------------------------------------------------

/// The domains around the six refusals, and the representable endpoints the
/// prompt names: `e = 0` (perfect teacher) and `e = 1` (anti-teacher) are both
/// admitted, while every out-of-domain input is a typed refusal.
#[test]
fn domains_and_representable_endpoints() {
    // e = 0 and e = 1 are representable; e just outside is not.
    let perfect = record(true, 0.0, 4_000, 0, true);
    let anti = record(true, 1.0, 4_000, 0, true);
    assert_eq!(perfect.validate(), Ok(()));
    assert_eq!(anti.validate(), Ok(()));
    assert_eq!(
        record(true, -0.0, 4_000, 0, true).validate(),
        Ok(()),
        "-0.0 compares equal to 0 and is in [0, 1]"
    );
    for bad in [-1.0e-9_f64, -0.5, 1.0 + 1.0e-9, 2.0, f64::MAX] {
        assert_eq!(
            record(true, bad, 4_000, 0, true).validate(),
            Err(MetaError::BadErrorRate),
            "e = {bad} must be BadErrorRate"
        );
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            record(true, non_finite, 4_000, 0, true).validate(),
            Err(MetaError::NonFinite),
            "e = {non_finite} must be NonFinite"
        );
    }

    // Timestamp ordering is exact.
    let t = Timestamp::new(41);
    assert_eq!(t.epoch(), 41);
    assert!(Timestamp::new(40) < t && t < Timestamp::new(42));
    assert_eq!(Timestamp::new(41), t);

    // bits_required domain: finite outside [0, 1] is BadChannelQuality,
    // non-finite is NonFinite.
    for bad in [-1.0e-9_f64, -0.5, 1.0 + 1.0e-9, 2.0] {
        assert_eq!(
            bits_required(bad),
            Err(MetaError::BadChannelQuality),
            "quality {bad} must be BadChannelQuality"
        );
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            bits_required(non_finite),
            Err(MetaError::NonFinite),
            "quality {non_finite} must be NonFinite"
        );
    }

    // half_width domain: delta is the tail probability, in (0, 1).
    let r = record(true, 0.07, 4_000, 0, true);
    for bad in [0.0_f64, 1.0, -0.1, 1.5] {
        assert_eq!(
            r.half_width(bad),
            Err(MetaError::BadAlpha),
            "delta = {bad} must be refused as a significance level"
        );
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            r.half_width(non_finite),
            Err(MetaError::NonFinite),
            "delta = {non_finite} must be NonFinite"
        );
    }
    // A subnormal delta makes 1/delta overflow; the width is refused, not inf.
    assert_eq!(r.half_width(f64::from_bits(1)), Err(MetaError::NonFinite));

    println!(
        "domains: e endpoints 0 and 1 admitted; out-of-domain e/quality -> BadErrorRate/\
         BadChannelQuality; NaN/inf -> NonFinite; half_width delta outside (0,1) -> BadAlpha"
    );
}

/// The teacher-error posterior owns `(a0, b0, n)` and the label stream: the
/// prior mean is 1/2, every agreement indicator increments `n`, and the mean
/// is `(1 + k) / (2 + n)` after `k` disagreements.
#[test]
fn posterior_counts_its_stream() {
    let mut p = TeacherErrorPosterior::new();
    assert_eq!(p.samples(), 0);
    assert_eq!(p.mean(), 0.5);
    assert_eq!(TeacherErrorPosterior::default(), p);

    // Three indicators, one disagreement: Beta(2, 3), mean 2/5.
    p.observe(true).unwrap();
    p.observe(false).unwrap();
    p.observe(true).unwrap();
    assert_eq!(p.samples(), 3);
    assert_eq!(p.mean(), 0.4);

    // All agreements after n indicators: mean 1/(2+n).
    let mut all_agree = TeacherErrorPosterior::new();
    for _ in 0..4_000 {
        all_agree.observe(true).unwrap();
    }
    assert_eq!(all_agree.samples(), 4_000);
    assert!((all_agree.mean() - 1.0 / 4_002.0).abs() <= 1e-18);

    // All disagreements after n indicators: mean (1+n)/(2+n).
    let mut all_disagree = TeacherErrorPosterior::new();
    for _ in 0..4_000 {
        all_disagree.observe(false).unwrap();
    }
    assert!((all_disagree.mean() - 4_001.0 / 4_002.0).abs() <= 1e-15);
    assert!(all_disagree.mean() <= 1.0);

    println!(
        "posterior: prior mean 0.5; Beta(2,3) mean = {:.6}; all-agree mean = {:.6}; \
         all-disagree mean = {:.6}",
        p.mean(),
        all_agree.mean(),
        all_disagree.mean()
    );
}
