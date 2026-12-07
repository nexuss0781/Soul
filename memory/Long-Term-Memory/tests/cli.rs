//! Real process CLI and cross-process lock tests.
mod common;

use common::Temp;
use std::process::{Command, Output};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ltm"))
        .args(args)
        .output()
        .unwrap()
}
fn ok(args: &[&str]) -> String {
    let output = cli(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}
fn fails(args: &[&str], code: i32) {
    let output = cli(args);
    assert_eq!(output.status.code(), Some(code), "{args:?}");
}

#[test]
fn durable_cli_end_to_end_all_operations() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    ok(&["store-semantic", f, "0", "paris", "capital of France"]);
    ok(&["store-episodic", f, "0", "trip", "visited Paris"]);
    ok(&["practice", f, "1000", "typing"]);
    ok(&["expose", f, "2000", "tree"]);
    ok(&["condition", f, "3000", "bell", "1.0"]);

    // Read-only retrieval and scores.
    let out = ok(&["retrieve", f, "4000", "semantic", "paris"]);
    assert!(out.contains("found"), "{out}");
    assert!(
        out.contains("6361706974616c206f66204672616e6365"),
        "hex value"
    ); // "capital of France"
    fails(&["retrieve", f, "4000", "semantic", "missing"], 0); // absent is success with "absent"
    let out = ok(&["retrieve", f, "4000", "semantic", "missing"]);
    assert!(out.contains("absent"));

    // Retention after one day at exponent 0.5.
    let day = "86400000000000";
    let out = ok(&["retrieve", f, day, "semantic", "paris"]);
    assert!(out.contains("retention=0.70710678"), "{out}");

    // Review resets the clock: retention back to 1.0 at the review instant.
    let out = ok(&["review", f, day, "semantic", "paris"]);
    assert!(out.contains("retention=1.000000000"), "{out}");

    // Procedural and implicit read-only scores (two days: after the review).
    let out = ok(&["strength", f, "172800000000000", "typing"]);
    assert!(out.contains("practices=1"), "{out}");
    assert!(out.contains("predicted_time_s=11.000000000"), "{out}");
    let out = ok(&["latency", f, "172800000000000", "tree", "500"]);
    assert!(out.contains("latency_ms=450"), "{out}");
    let out = ok(&["associative", f, "172800000000000", "bell"]);
    assert!(out.contains("strength=0.150000000"), "{out}");
    fails(&["strength", f, "172800000000000", "no-skill"], 1);
    fails(&["condition", f, "172800000000000", "bell", "1.5"], 1);

    // Range and prefix queries.
    let out = ok(&["prefix", f, "172800000000000", "semantic", "par", "10"]);
    assert!(out.contains("count=1"), "{out}");
    let out = ok(&["range", f, "172800000000000", "semantic", "-", "-", "10"]);
    assert!(out.contains("count=1"), "{out}");

    // Inspect shows everything with hex keys/values and stats.
    let out = ok(&["inspect", f, "172800000000000"]);
    assert!(out.contains("episodic key=74726970"), "{out}"); // "trip"
    assert!(out.contains("semantic key=7061726973"), "{out}"); // "paris"
    assert!(out.contains("procedural key=747970696e67"), "{out}"); // "typing"
    assert!(out.contains("priming key=74726565"), "{out}"); // "tree"
    assert!(out.contains("conditioning key=62656c6c"), "{out}"); // "bell"
    assert!(out.contains("explicit_stores: 2"), "{out}");
    assert!(out.contains("practices=1"), "{out}");

    // Consolidation: not yet seven days old, promotes nothing.
    let out = ok(&["consolidate", f, "172800000000000", "100"]);
    assert!(out.contains("promoted=0"), "{out}");

    // Verify and checkpoint.
    let out = ok(&["verify", f]);
    assert!(out.contains("valid"), "{out}");
    ok(&["checkpoint", f]);
    let out = ok(&["verify", f]);
    assert!(out.contains("valid"), "{out}");

    // Forget and clear.
    let out = ok(&["forget", f, "172800000000000", "semantic", "paris"]);
    assert!(out.contains("removed=true"), "{out}");
    let out = ok(&["forget", f, "172800000000000", "semantic", "paris"]);
    assert!(out.contains("removed=false"), "{out}");
    ok(&["clear", f, "172800000000001"]);
    let out = ok(&["inspect", f, "172800000000001"]);
    assert!(out.contains("stats="), "{out}");
}

#[test]
fn cli_clock_rules_and_exit_codes() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    ok(&["store-semantic", f, "100", "k", "v"]);
    // Clock regression: mutation below the committed clock.
    fails(&["store-semantic", f, "50", "k2", "v"], 1);
    fails(&["review", f, "50", "semantic", "k"], 1);
    // Stale read is rejected too.
    fails(&["retrieve", f, "50", "semantic", "k"], 1);
    // Usage errors.
    fails(&["store-semantic", f, "200"], 1);
    fails(&["bogus-command", f, "200"], 1);
    fails(&["store-semantic", f, "abc", "k", "v"], 1);
    // Missing file.
    fails(&["verify", "/nonexistent/ltm/missing.ltm"], 1);
    // Help succeeds.
    let out = ok(&["--help"]);
    assert!(out.contains("durable long-term memory"), "{out}");
}

#[test]
fn cli_corrupt_file_reports_exit_code_2() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    let mut bytes = std::fs::read(path.path()).unwrap();
    bytes[2] ^= 0xFF;
    std::fs::write(path.path(), &bytes).unwrap();
    fails(&["verify", f], 2);
    fails(&["inspect", f, "0"], 2);
}

#[test]
fn cli_cross_process_lock_is_busy() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    // Hold a lock in this process; the CLI must report Busy (exit 3).
    let held = long_term_memory::Store::open(path.path()).unwrap();
    fails(&["verify", f], 3);
    drop(held);
    ok(&["verify", f]);
}

#[test]
fn cli_now_uses_wall_clock() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    let out = ok(&["store-semantic", f, "now", "wall", "clock key"]);
    assert!(out.contains("generation=1"), "{out}");
    let out = ok(&["retrieve", f, "now", "semantic", "wall"]);
    assert!(out.contains("found"), "{out}");
}
