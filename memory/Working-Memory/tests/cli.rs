//! Real process CLI and cross-process lock tests.
mod common;
use common::Temp;
use std::process::{Command, Output};
fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_wmem"))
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
#[test]
fn durable_cli_end_to_end_all_operations() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    ok(&["create", f]);
    ok(&["speak", f, "0", "500000000", "42", "move", "left"]);
    ok(&["observe", f, "0", "99", "red", "square"]);
    ok(&["bind", f, "0", "1", "2", "1234"]);
    ok(&["rehearse", f, "1000000000", "1"]);
    ok(&["reverse", f, "1000000000", "pl", "1"]);
    ok(&["rotate", f, "1000000000", "visual", "2", "1"]);
    ok(&["swap", f, "1000000000", "visual", "2", "0", "1"]);
    ok(&["update", f, "1000000000", "visual", "2", "blue"]);
    ok(&["switch", f, "1000000000", "7", "pl"]);
    ok(&["coordinate", f, "1000000000", "7", "pl", "8", "visual"]);
    let text = ok(&["inspect", f, "2000000000"]);
    assert!(text.contains("chunks=3/12"));
    assert!(text.contains("retention=0.606530660"));
    assert!(text.contains("atom=626c7565")); // blue
    ok(&["inhibit", f, "2000000000", "pl", "on"]);
    let previous = std::fs::read(path.path()).unwrap();
    assert_eq!(
        cli(&["speak", f, "2000000000", "1", "0", "blocked"])
            .status
            .code(),
        Some(1)
    );
    assert_eq!(std::fs::read(path.path()).unwrap(), previous);
    ok(&["inhibit", f, "2000000000", "pl", "off"]);
    ok(&["unbind", f, "2000000000", "1"]);
    ok(&["remove", f, "2000000000", "visual", "2"]);
    ok(&["clear", f, "2000000000"]);
    assert!(ok(&["inspect", f, "2000000000"]).contains("chunks=0/12"));
    assert!(ok(&["verify", f]).contains("degraded=false"));
}
#[test]
fn cli_lock_usage_and_corruption_exit_codes() {
    let path = Temp::new();
    let f = path.path().to_str().unwrap();
    let store = working_memory::Store::create(path.path()).unwrap();
    assert_eq!(cli(&["verify", f]).status.code(), Some(3));
    drop(store);
    for args in [
        vec![],
        vec!["bogus", f],
        vec!["inspect", f, "-1"],
        vec!["observe", f, "0", "0"],
        vec!["speak", f, "0", "0", "0", "bad"],
        vec!["create", f, "extra"],
    ] {
        assert_eq!(cli(&args).status.code(), Some(1));
    }
    assert!(cli(&["--help"]).status.success());
    std::fs::write(path.path(), b"broken").unwrap();
    assert_eq!(cli(&["verify", f]).status.code(), Some(2));
}
