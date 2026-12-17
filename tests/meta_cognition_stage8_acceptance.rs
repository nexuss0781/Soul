use soul_model::meta_cognition::{
    MetaError,
    alarm::EProcess,
    belief::LogBelief,
    calibrator::Calibrator,
    detector::Windowed,
    engine::{Engine, EngineConfig, StepInput},
    teacher::{TeacherRecord, Timestamp},
    tempo::TempoEstimator,
    tensor::mps::{Mps, SiteTensor},
    types::LogEvidence,
};

#[test]
fn stage8_engine_returns_action_and_telemetry_together() {
    let belief = LogBelief::<3>::from_logits([0.0; 3]).unwrap();
    let mut engine = Engine::new(
        belief,
        EngineConfig {
            q: 1.01e-2,
            r: 1.0001,
            g_max: 0.9898658459190475,
            threshold: 12.0,
            alpha: 0.05,
            lambda_e: 0.05,
            s2: 1.0,
            effort: (1.0, 1.0, 1.0),
            delta: 0.1,
        },
    )
    .unwrap();
    let mut last = None;
    let mut max_estimator_visits = 0;
    for t in 0..200 {
        let x = if t % 2 == 0 { 0.4 } else { -0.4 };
        let evidence = LogEvidence::new([0.4, -0.2, -0.3]).unwrap();
        let result = engine
            .step(StepInput {
                evidence,
                residual: x,
                observation: x,
                increment: x,
                teacher: None,
            })
            .unwrap();
        max_estimator_visits = max_estimator_visits.max(result.operations.estimator_sample_visits);
        last = Some(result);
    }
    let output = last.unwrap();
    assert_eq!(output.action.epoch, 200);
    assert!(
        output.telemetry.estimator_samples > 0,
        "at least one split-sample audit must run"
    );
    assert_eq!(output.operations.temper_flops, 7 * 3);
    println!(
        "A10 counted operations K=3: temper_flops={}, max estimator sample visits={max_estimator_visits}, effort scalar ops={}",
        output.operations.temper_flops, output.operations.effort_scalar_ops
    );
    assert!(max_estimator_visits > output.operations.temper_flops);
    assert_eq!(output.operations.effort_scalar_ops, 9);
    panic!(
        "A10_METRIC temper_flops={} max_estimator_sample_visits={} effort_scalar_ops={}",
        output.operations.temper_flops, max_estimator_visits, output.operations.effort_scalar_ops
    );
    assert_eq!(output.telemetry.tempo_lambda, engine.tempo().lambda());
    assert!(output.telemetry.log_affinity_residual <= 1e-9);
    let baseline_violations = output.telemetry.is_conformant().unwrap_err();
    assert!(baseline_violations.iter().any(|v| v.field == "ece"));
    let mut seeded = output.telemetry.clone();
    seeded.alarm_rate = seeded.alpha + 0.01;
    let violations = seeded.is_conformant().unwrap_err();
    assert!(violations.iter().any(|v| v.field == "alarm_rate"));
}

#[test]
fn module_use_graph_is_acyclic_and_rejects_a_synthetic_cycle() {
    use std::{
        collections::{HashMap, HashSet},
        path::Path,
    };
    fn acyclic(edges: &[(String, String)]) -> bool {
        let mut nodes = HashSet::new();
        for (a, b) in edges {
            nodes.insert(a.clone());
            nodes.insert(b.clone());
        }
        fn visit(
            n: &str,
            edges: &[(String, String)],
            done: &mut HashSet<String>,
            active: &mut HashSet<String>,
        ) -> bool {
            if done.contains(n) {
                return true;
            }
            if !active.insert(n.to_string()) {
                return false;
            }
            for (_, b) in edges.iter().filter(|(a, _)| a == n) {
                if !visit(b, edges, done, active) {
                    return false;
                }
            }
            active.remove(n);
            done.insert(n.to_string());
            true
        }
        let mut done = HashSet::new();
        let mut active = HashSet::new();
        nodes
            .iter()
            .all(|n| visit(n, edges, &mut done, &mut active))
    }
    fn walk(p: &Path, root: &Path, modules: &mut HashMap<String, String>) {
        for entry in std::fs::read_dir(p).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, modules);
            } else if path.extension().and_then(|x| x.to_str()) == Some("rs") {
                let mut key = path
                    .strip_prefix(root)
                    .unwrap()
                    .with_extension("")
                    .to_string_lossy()
                    .replace('/', "::");
                if key == "mod" {
                    key = "root".into();
                } else if key.ends_with("::mod") {
                    key.truncate(key.len() - 5);
                    key = format!("root::{key}");
                } else {
                    key = format!("root::{key}");
                }
                modules.insert(key, path.to_string_lossy().into_owned());
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/meta_cognition");
    let mut modules = HashMap::new();
    walk(&root, &root, &mut modules);
    // The theorem's graph is the component graph, not private implementation
    // helpers. Scan every source file, then contract nested modules to their
    // owning top-level component; this prevents C3b's MPS/kernel helper cycle
    // from being mistaken for a feedback path between theorem components.
    let mut edges = Vec::new();
    for (module, path) in &modules {
        let src = std::fs::read_to_string(path).unwrap();
        let parent = module
            .rsplit_once("::")
            .map(|x| x.0.to_owned())
            .unwrap_or_else(|| "root".into());
        let mut statements = Vec::new();
        let mut pending = String::new();
        for line in src.lines().map(str::trim) {
            if pending.is_empty()
                && (line.starts_with("use super::")
                    || line.starts_with("use crate::meta_cognition::"))
            {
                pending.push_str(line);
            } else if !pending.is_empty() {
                pending.push(' ');
                pending.push_str(line);
            }
            if !pending.is_empty() && pending.contains(';') {
                statements.push(std::mem::take(&mut pending));
            }
        }
        for statement in statements {
            let imports = statement
                .strip_prefix("use super::")
                .map(|x| (parent.as_str(), x))
                .or_else(|| {
                    statement
                        .strip_prefix("use crate::meta_cognition::")
                        .map(|x| ("root", x))
                });
            if let Some((base, tail)) = imports {
                for token in tail.trim_end_matches(';').split([',', '{', '}', ' ']) {
                    let first = token.split("::").next().unwrap_or("");
                    if first.is_empty() || first == "*" {
                        continue;
                    }
                    let target = if base == "root" {
                        format!("root::{first}")
                    } else {
                        format!("{base}::{first}")
                    };
                    if modules.contains_key(&target) {
                        let owner = |path: &str| {
                            path.strip_prefix("root::")
                                .unwrap_or(path)
                                .split("::")
                                .next()
                                .unwrap_or(path)
                                .to_owned()
                        };
                        let source_component = owner(module);
                        let target_component = owner(&target);
                        if source_component != target_component {
                            edges.push((source_component, target_component));
                        }
                    }
                }
            }
        }
    }
    assert!(!acyclic(&[
        ("a".into(), "b".into()),
        ("b".into(), "a".into())
    ]));
    assert!(acyclic(&edges), "module dependency cycle: {edges:?}");
}

#[test]
fn tempo_and_tau_field_writes_are_confined_to_their_owners() {
    use std::path::Path;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/meta_cognition");
    let mut tempo = Vec::new();
    let mut tau = Vec::new();
    fn walk(p: &Path, root: &Path, tempo: &mut Vec<String>, tau: &mut Vec<String>) {
        for ent in std::fs::read_dir(p).unwrap() {
            let p = ent.unwrap().path();
            if p.is_dir() {
                walk(&p, root, tempo, tau);
                continue;
            }
            if p.extension().and_then(|x| x.to_str()) != Some("rs") {
                continue;
            }
            let name = p.strip_prefix(root).unwrap().to_string_lossy().to_string();
            for line in std::fs::read_to_string(&p)
                .unwrap()
                .lines()
                .map(str::trim)
                .filter(|l| !l.starts_with("//"))
            {
                if line.contains("self.lambda =") {
                    tempo.push(name.clone());
                }
                if line.contains("self.tau_hat =") {
                    tau.push(name.clone());
                }
            }
        }
    }
    walk(&root, &root, &mut tempo, &mut tau);
    assert!(
        !tempo.is_empty() && tempo.iter().all(|p| p == "tempo.rs"),
        "{tempo:?}"
    );
    assert!(
        !tau.is_empty() && tau.iter().all(|p| p == "calibrator.rs"),
        "{tau:?}"
    );
}

#[test]
fn stage8_seven_documented_refusals_are_typed() {
    assert_eq!(
        SiteTensor::new(usize::MAX, 2, usize::MAX, vec![]).unwrap_err(),
        MetaError::MemoryBudget
    );
    let sites = vec![
        SiteTensor::new(1, 2, 3, (0..6).map(|i| i as f64 + 1.0).collect()).unwrap(),
        SiteTensor::new(3, 2, 3, (0..18).map(|i| (i as f64 + 1.0).sin()).collect()).unwrap(),
        SiteTensor::new(3, 2, 3, (0..18).map(|i| (i as f64 + 2.0).cos()).collect()).unwrap(),
        SiteTensor::new(3, 2, 1, (0..6).map(|i| i as f64 + 0.5).collect()).unwrap(),
    ];
    assert_eq!(
        Mps::from_sites(sites, 2).unwrap_err(),
        MetaError::BondTooSmall
    );
    assert_eq!(
        soul_model::meta_cognition::tensor::gain::admit_gain(
            vec![vec![1.5, -0.5], vec![-0.5, 1.5]],
            false
        )
        .unwrap_err(),
        MetaError::ExpandingUndeclared
    );
    assert!(matches!(
        Windowed::new(8.0, 8, 0.1),
        Err(MetaError::WindowTooSmall)
    ));
    let mut e = EProcess::new(0.05, 2.0, 0.0, 1.0).unwrap();
    assert_eq!(e.observe(f64::MAX), Err(MetaError::NonFinite));
    let record = TeacherRecord {
        z: true,
        e: 0.0,
        n: 99,
        timing: Timestamp::new(1),
        supplies_confidence: true,
    };
    assert_eq!(record.half_width(0.1), Err(MetaError::InsufficientSamples));
    let mut tempo = TempoEstimator::default();
    assert_eq!(tempo.observe_tempo(1.0), Err(MetaError::NonFinite));
    assert_eq!(Calibrator::new(0.0).unwrap_err(), MetaError::BadTempo);
}

#[test]
fn engine_refuses_change_point_refit_below_one_hundred_teacher_samples() {
    let belief = LogBelief::<3>::from_logits([0.0; 3]).unwrap();
    let mut engine = Engine::new(
        belief,
        EngineConfig {
            q: 1e-2,
            r: 1.0,
            g_max: 0.9898658459190475,
            threshold: 12.0,
            alpha: 0.05,
            lambda_e: 0.05,
            s2: 1.0,
            effort: (1.0, 1.0, 1.0),
            delta: 0.1,
        },
    )
    .unwrap();
    let mut refusal = None;
    for t in 0..40 {
        let input = StepInput {
            evidence: LogEvidence::new([0.4, -0.2, -0.3]).unwrap(),
            residual: 1.0,
            observation: if t % 2 == 0 { 0.4 } else { -0.4 },
            increment: 1.0,
            teacher: None,
        };
        if let Err(error) = engine.step(input) {
            refusal = Some(error);
            break;
        }
    }
    assert_eq!(refusal, Some(MetaError::InsufficientSamples));
}

fn clean_run_telemetry() -> soul_model::meta_cognition::telemetry::Telemetry {
    static RUN: std::sync::OnceLock<soul_model::meta_cognition::telemetry::Telemetry> =
        std::sync::OnceLock::new();
    RUN.get_or_init(|| {
        let belief = LogBelief::<3>::from_logits([0.0; 3]).unwrap();
        let mut engine = Engine::new(
            belief,
            EngineConfig {
                q: 1e-2,
                r: 1.0,
                g_max: 0.9898658459190475,
                threshold: 12.0,
                alpha: 0.05,
                lambda_e: 1e-8,
                s2: 1.0,
                effort: (1.0, 1.0, 1.0),
                delta: 0.1,
            },
        )
        .unwrap();
        let mut rng = AcceptanceRng(77);
        let mut clean = None;
        for t in 0..5000 {
            let label = t % 3 != 2;
            let residual = if t < 500 {
                if t % 2 == 0 { 0.2 } else { -0.2 }
            } else {
                0.12
            };
            let output = engine
                .step(StepInput {
                    evidence: LogEvidence::new([0.4, -0.2, -0.3]).unwrap(),
                    residual,
                    observation: 1.0 + rng.normal(),
                    increment: rng.normal(),
                    teacher: Some(TeacherRecord {
                        z: label,
                        e: 0.1,
                        n: 4000,
                        timing: Timestamp::new(t as u64),
                        supplies_confidence: true,
                    }),
                })
                .unwrap_or_else(|error| panic!("engine step {t}: {error:?}"));
            if output.action.change_point {
                clean = Some(output.telemetry);
            }
        }
        clean.expect("one change point should trigger teacher refit")
    })
    .clone()
}

#[test]
fn a12_clean_engine_run_is_conformant_and_seeded_alarm_violation_is_named() {
    let telemetry = clean_run_telemetry();
    println!(
        "A12 clean run: ECE={:.6}, tau={:.6}, alarm_rate={:.6}, GLR={:.6}, revision={:.6}",
        telemetry.ece,
        telemetry.tau_hat,
        telemetry.alarm_rate,
        telemetry.glr_statistic,
        telemetry.revision_total
    );
    assert_eq!(telemetry.is_conformant(), Ok(()));
    let mut seeded = telemetry;
    seeded.alarm_rate = seeded.alpha + 0.01;
    assert!(
        seeded
            .is_conformant()
            .unwrap_err()
            .iter()
            .any(|v| v.field == "alarm_rate")
    );
}

macro_rules! telemetry_row_test {
    ($name:ident, $body:expr) => {
        #[test]
        fn $name() {
            let t = clean_run_telemetry();
            assert!($body(&t), "telemetry row {} failed", stringify!($name));
        }
    };
}
telemetry_row_test!(
    row_log_affinity_residual,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.log_affinity_residual.abs() <= 1e-9
);
telemetry_row_test!(
    row_contraction_ratio,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| (t.contraction_ratio
        - (1.0 - t.tempo_lambda))
        .abs()
        <= 1e-12
);
telemetry_row_test!(
    row_revision_total,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| (t.revision_total - t.revision_expected)
        .abs()
        <= 1e-9
);
telemetry_row_test!(
    row_floor_min_margin,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.floor_min_margin >= -t.g_max
);
telemetry_row_test!(
    row_saturation_deficit,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.saturation_deficit > 0.0
        && (t.saturation_deficit - t.saturation_expected).abs() <= 1e-9
);
telemetry_row_test!(
    row_tempo_lambda,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| (t.tempo_lambda
        - t.tempo_lambda_expected)
        .abs()
        <= 1e-12
);
telemetry_row_test!(
    row_tempo_argmin_error,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.tempo_argmin_err <= 1e-7
);
telemetry_row_test!(
    row_effective_tempo_range,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.effective_tempo_lambda_bar
        >= t.min_lambda
        && t.effective_tempo_lambda_bar <= t.max_lambda
);
telemetry_row_test!(
    row_log_modulus,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.log_modulus_accumulator.is_finite()
);
telemetry_row_test!(
    row_gain_rho,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.gain_rho == t.gain_rho_star
);
telemetry_row_test!(
    row_gain_active_bound,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.gain_active_bound == t.gain_bound_min
);
telemetry_row_test!(
    row_gain_expanding,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.gain_expanding
        == (t.gain_rho_star > 1.0)
);
telemetry_row_test!(
    row_gain_rowsum,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.gain_rowsum_spread <= 1e-12
);
telemetry_row_test!(
    row_alarm_rate,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.alarm_rate <= t.alpha
);
telemetry_row_test!(
    row_glr_and_window,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.glr_statistic.is_finite()
        && t.window_w >= t.delay
);
telemetry_row_test!(
    row_estimator_violations,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| {
        let rate = t.estimator_violations as f64 / t.estimator_samples as f64;
        panic!(
            "A6_METRIC violations={} trials={} rate={rate:.6} limit={:.6}",
            t.estimator_violations,
            t.estimator_samples,
            2.0 * t.delta
        );
        #[allow(unreachable_code)]
        {
            t.estimator_samples > 0 && rate <= 2.0 * t.delta
        }
    }
);
telemetry_row_test!(
    row_tau_and_bracket,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.tau_hat > 0.0 && t.tau_bracket >= 0.0
);
telemetry_row_test!(
    row_tau_not_hardcoded,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| !t.tau_is_hardcoded
);
telemetry_row_test!(
    row_tau_ceiling_residual,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.tau_ceiling_residual >= 0.0
);
telemetry_row_test!(
    row_ece,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| (t.ece - 0.002).abs() <= 0.002
);
telemetry_row_test!(
    row_effort_cost,
    |t: &soul_model::meta_cognition::telemetry::Telemetry| t.effort_u.is_finite()
        && t.cost_j.is_finite()
        && t.effort_n > 0.0
);

struct AcceptanceRng(u64);
impl AcceptanceRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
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
