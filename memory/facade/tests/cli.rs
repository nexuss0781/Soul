//! The operations console as an integration surface.
//!
//! These tests spawn the real `memctl` binary and assert the parts of its
//! contract that scripts and agents depend on: exit codes, the JSON envelope,
//! and that state written by one process is read back by the next.
//!
//! `CARGO_BIN_EXE_*` is only defined for packages that build a binary, so the
//! whole file is gated on the `api-docs` feature that the binary requires.

#![cfg(feature = "api-docs")]

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const MEMCTL: &str = env!("CARGO_BIN_EXE_memctl");

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("memctl-{tag}-{}-{unique}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn str(&self) -> &str {
        self.0.to_str().expect("utf-8 temp path")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Output {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Output {
    let output = Command::new(MEMCTL).args(args).output().expect("spawn memctl");
    Output {
        code: output.status.code().expect("memctl exited with a status code"),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

#[test]
fn help_and_usage_errors_exit_with_two() {
    let help = run(&["--help"]);
    assert_eq!(help.code, 0, "{}", help.stderr);
    assert!(help.stdout.contains("USAGE"), "{}", help.stdout);
    assert!(help.stdout.contains("catalog"), "the usage text lists commands");

    let none = run(&[]);
    assert_eq!(none.code, 0, "no arguments prints the usage text");

    let unknown = run(&["not-a-command"]);
    assert_eq!(unknown.code, 2, "usage errors are exit code 2");
    assert!(unknown.stderr.contains("unknown command"), "{}", unknown.stderr);

    let missing = run(&["sense"]);
    assert_eq!(missing.code, 2);
    assert!(missing.stderr.contains("--modality"), "{}", missing.stderr);

    // A retention threshold outside [0, 1] is rejected before the engine sees it.
    let out_of_range = run(&["recall-chunks", "--min-retention", "1.5"]);
    assert_eq!(out_of_range.code, 2);
    assert!(out_of_range.stderr.contains("[0, 1]"), "{}", out_of_range.stderr);
}

#[test]
fn catalog_and_openapi_describe_the_same_api_space() {
    let catalog = run(&["catalog", "--json"]);
    assert_eq!(catalog.code, 0, "{}", catalog.stderr);
    let count = memory_systems::OPERATIONS.len();
    assert_eq!(catalog.stdout.matches("\"id\":").count(), count);
    for op in memory_systems::OPERATIONS {
        assert!(catalog.stdout.contains(op.id), "{} missing from the CLI catalog", op.id);
    }

    let openapi = run(&["openapi"]);
    assert_eq!(openapi.code, 0, "{}", openapi.stderr);
    assert!(openapi.stdout.starts_with('{'));
    assert!(openapi.stdout.contains("\"openapi\": \"3.1.0\""));

    let check = run(&["openapi", "--check"]);
    assert_eq!(check.code, 0, "committed openapi.json is stale: {}", check.stderr);
    assert!(check.stdout.contains("matches the generator"), "{}", check.stdout);
}

#[test]
fn json_errors_carry_stable_codes_and_exit_one() {
    let dir = TempDir::new("errors");
    // A missing record is reported as JSON `null`, never invented.
    let absent =
        run(&["--dir", dir.str(), "recall", "--kind", "semantic", "--key", "absent", "--json"]);
    assert_eq!(absent.code, 0, "{}", absent.stderr);
    assert_eq!(absent.stdout.trim(), "null");

    // An engine validation failure exits with 1 and prints the stable code.
    let bad_value = vec![
        "--dir".to_owned(),
        dir.str().to_owned(),
        "remember".to_owned(),
        "--kind".to_owned(),
        "semantic".to_owned(),
        "--key".to_owned(),
        "k".to_owned(),
        "--value".to_owned(),
        "x".repeat(2048),
    ];
    let bad_value: Vec<&str> = bad_value.iter().map(String::as_str).collect();
    let rejected = run(&bad_value);
    assert_eq!(rejected.code, 1, "{}", rejected.stderr);
    assert!(rejected.stderr.contains("\"code\":\"ltm.invalid\""), "{}", rejected.stderr);
    assert!(rejected.stderr.contains("\"retryable\":false"), "{}", rejected.stderr);
    assert!(rejected.stderr.contains("\"layer\":\"long-term\""), "{}", rejected.stderr);
}

#[test]
fn one_process_writes_and_the_next_reads() {
    let dir = TempDir::new("restart");

    let store = run(&[
        "--dir",
        dir.str(),
        "--every-write",
        "remember",
        "--kind",
        "semantic",
        "--key",
        "agent/name",
        "--value",
        "atlas",
    ]);
    assert_eq!(store.code, 0, "{}", store.stderr);

    let read_back =
        run(&["--dir", dir.str(), "recall", "--kind", "semantic", "--key", "agent/name", "--json"]);
    assert_eq!(read_back.code, 0, "{}", read_back.stderr);
    assert!(read_back.stdout.contains("61746c6173"), "value is hex: {}", read_back.stdout);

    // Four native files, one per layer.
    for name in ["memory.smem", "memory.stmem", "memory.wmem", "memory.ltm"] {
        assert!(dir.0.join(name).exists(), "{name} was not created");
    }

    let health = run(&["--dir", dir.str(), "health", "--json"]);
    assert_eq!(health.code, 0, "{}", health.stderr);
    assert!(health.stdout.contains("\"status\": \"ok\""), "{}", health.stdout);
    assert!(health.stdout.contains("memory.ltm"), "{}", health.stdout);

    let inspect = run(&["--dir", dir.str(), "inspect", "--json"]);
    assert_eq!(inspect.code, 0, "{}", inspect.stderr);
    assert!(inspect.stdout.contains("\"long_term\""), "{}", inspect.stdout);

    let checkpoint = run(&["--dir", dir.str(), "checkpoint"]);
    assert_eq!(checkpoint.code, 0, "{}", checkpoint.stderr);

    // The checkpoint did not lose the record.
    let after = run(&["--dir", dir.str(), "recall", "--kind", "semantic", "--key", "agent/name"]);
    assert_eq!(after.code, 0, "{}", after.stderr);
    assert!(after.stdout.contains("atlas"), "{}", after.stdout);
}

#[test]
fn the_documented_demo_runs_volatile_and_persistent() {
    let volatile = run(&["demo", "--json"]);
    assert_eq!(volatile.code, 0, "{}", volatile.stderr);
    for key in ["observe", "speak", "consolidation", "commit"] {
        assert!(volatile.stdout.contains(&format!("\"{key}\"")), "{key} missing");
    }

    let dir = TempDir::new("demo");
    let persistent = run(&["--dir", dir.str(), "--every-write", "demo"]);
    assert_eq!(persistent.code, 0, "{}", persistent.stderr);
    assert!(persistent.stdout.contains("episodes consolidated"), "{}", persistent.stdout);
}

#[test]
fn every_documented_command_is_at_least_parseable() {
    // Each command is invoked with the smallest valid argument set against a
    // volatile system: the point is that the command exists and its flags are
    // understood, not that it has state to show.
    let volatile: &[&[&str]] = &[
        &["catalog"],
        &["openapi"],
        &["health"],
        &["inspect"],
        &["memory", "--limit", "5"],
        &["demo"],
        &["sense", "--modality", "iconic", "--payload", "frame"],
        &["attend"],
        &["pulse"],
        &["traces", "--modality", "iconic"],
        &["enqueue", "--item", "a", "--item", "b"],
        &["chunks"],
        &["chunks", "--head"],
        &["recall-chunks", "--min-retention", "0.0"],
        &["rehearse", "--id", "1"],
        &["distract", "--exposures", "2"],
        &["speak", "--atom", "hi", "--articulation-ms", "400"],
        &["observe-visual", "--atom", "shape"],
        &["items"],
        &["executive"],
        &["bind", "--long-term", "7"],
        &["focus", "--task", "3", "--modality", "visual"],
        &["remember", "--kind", "episodic", "--key", "k", "--value", "v"],
        &["scan", "--kind", "semantic"],
        &["practice", "--key", "skill"],
        &["expose", "--key", "cue"],
        &["condition", "--key", "cs", "--lambda", "0.5"],
        &["implicit", "--kind", "procedural", "--key", "skill"],
        &["consolidate", "--max-items", "8"],
        &["consolidate-episodes"],
        &["commit"],
        &["checkpoint"],
        &["observe", "--modality", "iconic", "--payload", "frame"],
    ];
    for args in volatile {
        let output = run(args);
        assert!(
            output.code == 0 || output.code == 1,
            "`memctl {}` was not understood: {}",
            args.join(" "),
            output.stderr
        );
        assert!(
            !output.stderr.contains("unknown command"),
            "`memctl {}`: {}",
            args.join(" "),
            output.stderr
        );
    }
}
