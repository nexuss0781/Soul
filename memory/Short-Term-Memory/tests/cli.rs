//! End-to-end CLI tests for the `stmem` operations tool.
//!
//! Drives the compiled binary (`CARGO_BIN_EXE_stmem`) through its full lifecycle,
//! JSON validation, corruption detection (exit code 2) and usage errors (exit code 1).
//! These tests never touch `unsafe` — the main crate forbids it.

use std::io::Write;
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_stmem");

fn temp_path(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("stm-cli-{}-{}.stmem", std::process::id(), tag));
    let _ = std::fs::remove_file(&p);
    p
}

fn status(args: &[&str]) -> std::process::ExitStatus {
    Command::new(BIN).args(args).status().expect("spawn stmem")
}

fn capture(args: &[&str]) -> (std::process::ExitStatus, String) {
    let out = Command::new(BIN).args(args).output().expect("spawn stmem");
    (
        out.status,
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn code(args: &[&str]) -> i32 {
    Command::new(BIN)
        .args(args)
        .status()
        .expect("spawn stmem")
        .code()
        .unwrap_or(-1)
}

/// Validate `json` parses with the system `python3 -m json.tool` (CI guarantees python3).
fn assert_json_valid(json: &str) {
    let mut child = Command::new("python3")
        .arg("-m")
        .arg("json.tool")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn python3");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(json.as_bytes())
        .unwrap();
    assert!(
        child.wait().unwrap().success(),
        "python3 -m json.tool rejected CLI JSON output"
    );
}

#[test]
fn lifecycle_create_enqueue_inspect_verify_dump_dequeue() {
    let path = temp_path("life");
    let p = path.to_str().unwrap();
    assert!(status(&[
        "create",
        p,
        "--capacity",
        "3",
        "--max-bytes",
        "256",
        "--max-items",
        "8"
    ])
    .success());

    // Enqueue three items with increasing timestamps.
    assert!(status(&["enqueue", p, "--item", "alpha", "--now", "1000"]).success());
    assert!(status(&["enqueue", p, "--item", "beta", "--now", "2000"]).success());
    assert!(status(&["enqueue", p, "--item", "gamma", "--now", "3000"]).success());

    // Inspect (human) reports the resident count and one line per resident chunk.
    let (st, out) = capture(&["inspect", p, "--now", "3000"]);
    assert!(st.success());
    assert!(out.contains("len=3/3"), "inspect missing count: {out}");
    assert!(out.contains("  [0]"), "missing chunk 0: {out}");
    assert!(out.contains("  [1]"), "missing chunk 1: {out}");
    assert!(out.contains("  [2]"), "missing chunk 2: {out}");

    // Inspect --json is well-formed JSON with the expected top-level keys.
    let (jst, json) = capture(&["inspect", p, "--now", "3000", "--json"]);
    assert!(jst.success());
    assert!(json.contains("\"chunks\""), "json missing chunks: {json}");
    assert!(json.contains("\"config\""), "json missing config: {json}");
    assert_json_valid(&json);

    // Verify succeeds (exit 0).
    assert!(status(&["verify", p]).success());

    // Dump the newest (id 3) raw bytes.
    let (dst, dout) = capture(&["dump", p, "3"]);
    assert!(dst.success());
    assert_eq!(dout.trim(), "gamma", "dump mismatch: {dout:?}");

    // Dequeue oldest (alpha); count drops to 2 and chunk 0 (id 1) is gone.
    assert!(status(&["dequeue", p, "--now", "4000"]).success());
    let (_, out2) = capture(&["inspect", p, "--now", "4000"]);
    assert!(out2.contains("len=2/3"), "after dequeue: {out2}");
    assert!(
        !out2.contains("  [2]"),
        "evicted chunk 2 should be gone: {out2}"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn rehearse_distract_clear_flow() {
    let path = temp_path("rdc");
    let p = path.to_str().unwrap();
    assert!(status(&["create", p]).success());
    assert!(status(&["enqueue", p, "--item", "x", "--now", "0"]).success());
    assert!(status(&["enqueue", p, "--item", "y", "--now", "0"]).success());

    // Rehearse all at t=0; one second later retention stays above 0.5, so both
    // resident chunks remain in the thresholded view (per-chunk lines, not the
    // total-count header).
    assert!(status(&["rehearse", p, "--all", "--now", "0"]).success());
    let (_, out) = capture(&[
        "inspect",
        p,
        "--now",
        "1000000000",
        "--min-retention",
        "0.5",
    ]);
    assert!(
        out.contains("len=2/7"),
        "rehearsed chunks should remain: {out}"
    );
    assert!(out.contains("  [0]"), "chunk 0 retained: {out}");
    assert!(out.contains("  [1]"), "chunk 1 retained: {out}");

    // Distraction (Peterson model ignores exposure count) plus elapsed time drops
    // retention below 0.999, so the thresholded view empties. The total-count
    // header stays len=2/7 (both chunks are still resident; they just fall below
    // the threshold), but there are no per-chunk lines.
    assert!(status(&["distract", p, "100", "--now", "1000000000"]).success());
    let (_, out2) = capture(&[
        "inspect",
        p,
        "--now",
        "2000000000",
        "--min-retention",
        "0.999",
    ]);
    assert!(
        !out2.contains("  [0]"),
        "distracted chunk 0 dropped below threshold: {out2}"
    );
    assert!(
        !out2.contains("  [1]"),
        "distracted chunk 1 dropped below threshold: {out2}"
    );

    // Clear empties the store (total resident count drops to 0).
    assert!(status(&["clear", p, "--now", "2000000000"]).success());
    let (_, out3) = capture(&["inspect", p, "--now", "2000000000"]);
    assert!(out3.contains("len=0/7"), "clear should empty: {out3}");
    assert!(
        !out3.contains("  [0]"),
        "cleared store must have no chunks: {out3}"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn corruption_detection_exits_2() {
    let path = temp_path("corrupt");
    let p = path.to_str().unwrap();
    assert!(status(&["create", p]).success());
    assert!(status(&["enqueue", p, "--item", "payload", "--now", "0"]).success());
    assert!(status(&["verify", p]).success());

    // Flip one byte of the file-header CRC (the last byte of the 64-byte header).
    // This invalidates the header checksum independent of bank contents.
    let mut bytes = std::fs::read(p).unwrap();
    bytes[63] ^= 0xFF;
    std::fs::write(p, &bytes).unwrap();

    // verify must exit 2 (corrupt).
    assert_eq!(
        code(&["verify", p]),
        2,
        "verify should exit 2 on corruption"
    );
    // inspect also opens the store and must exit 2 (corrupt).
    assert_eq!(
        code(&["inspect", p]),
        2,
        "inspect should exit 2 on corruption"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn usage_errors_exit_1() {
    // Unknown command.
    assert_eq!(code(&["bogus"]), 1, "unknown command should exit 1");
    let path = temp_path("usage");
    let p = path.to_str().unwrap();
    // Invalid capacity rejected.
    assert_eq!(
        code(&["create", p, "--capacity", "99"]),
        1,
        "invalid capacity should exit 1"
    );
    // Enqueue with no path.
    assert_eq!(
        code(&["enqueue", "--item", "x"]),
        1,
        "missing path should exit 1"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn theorems_and_bench_commands_succeed() {
    let out = Command::new(BIN).arg("theorems").output().unwrap();
    assert!(out.status.success(), "theorems should succeed");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("ALL 7"),
        "theorems output missing confirmation: {text}"
    );

    let path = temp_path("bench");
    let dir = path.parent().unwrap().to_str().unwrap();
    assert!(
        status(&["bench", "--max-exp", "3", "--dir", dir]).success(),
        "bench should succeed"
    );
    let _ = std::fs::remove_file(&path);
}
