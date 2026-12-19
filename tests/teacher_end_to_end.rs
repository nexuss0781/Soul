//! Tool-boundary integration smoke test. The test acts as the teacher only by
//! invoking the frozen JSON dispatch surface; it never reaches into agent state.

use soul_model::memory::Actor;
use soul_model::unified::{TOOL_NAMES, UnifiedAgent, UnifiedConfig, dispatch};

fn call(agent: &mut UnifiedAgent, name: &str, args: &str) -> String {
    dispatch(agent, Actor::Teacher, name, args)
}

#[test]
fn teacher_can_use_the_frozen_tool_surface_end_to_end() {
    let mut passive = UnifiedAgent::passive(64, 0.1).unwrap();
    let health = call(&mut passive, "memory_health", "{}");
    assert!(health.contains("evidence_digest"));
    assert!(!health.contains("factor_a"));
    assert!(!health.contains("matrix"));

    let first = call(&mut passive, "perceive_text", "{\"bytes\":[98]}");
    let repeated = call(&mut passive, "perceive_text", "{\"bytes\":[98]}");
    let different = call(&mut passive, "perceive_text", "{\"bytes\":[99]}");
    assert!(first.contains("\"novel\":true"));
    assert!(repeated.contains("\"novel\":false"));
    assert!(repeated.contains("\"exposures\":2"));
    assert!(different.contains("\"symbol\":1"));

    let passive_result = call(&mut passive, "observe_passive", "{\"bytes\":[98]}");
    assert!(passive_result.contains("\"symbol\":0"));
    assert!(passive_result.contains("\"surprise\""));

    let config = UnifiedConfig {
        probe_steps: 1,
        ..UnifiedConfig::default()
    };
    let mut agent = UnifiedAgent::with_config(config).unwrap();
    let lesson = call(
        &mut agent,
        "run_lesson",
        "{\"steps\":[{\"stage\":0,\"context\":0,\"observation\":0,\"world_outcome\":0,\"teacher_signal\":1}]}",
    );
    assert!(lesson.contains("episode_keys"), "{lesson}");
    assert!(lesson.contains("affect_summary"));
    let key_start = lesson
        .find("\"episode_keys\":[\"")
        .expect("episode key list")
        + "\"episode_keys\":[\"".len();
    let key_end = lesson[key_start..].find('"').expect("key terminator") + key_start;
    let episode_key = &lesson[key_start..key_end];
    let judgement = call(
        &mut agent,
        "signal_teacher",
        &format!("{{\"comfort\":1,\"episode_key\":\"{episode_key}\"}}"),
    );
    assert!(judgement.contains("\"accepted\":true"), "{judgement}");
    let recalled = call(
        &mut agent,
        "recall_by_key",
        &format!("{{\"key\":\"{episode_key}\"}}"),
    );
    assert!(recalled.contains("\"teacher_signal\":1"), "{recalled}");
    let probe = call(&mut agent, "request_probe", "{\"count\":1,\"stage\":0}");
    assert!(probe.contains("\"gate\":"), "{probe}");

    for (tool, args) in [
        ("reinforce", "{\"episode_key\":\"00\",\"comfort\":1}"),
        ("forget", "{\"key\":\"00\",\"reason\":\"User\"}"),
        ("replay", "{}"),
    ] {
        let denied = call(&mut agent, tool, args);
        assert!(denied.contains("PERMISSION_DENIED"), "{tool}: {denied}");
        assert!(denied.contains("\"actor\":\"teacher\""));
    }

    let root = std::env::temp_dir().join(format!("soul-tool-checkpoint-{}", std::process::id()));
    let checkpoint = call(
        &mut agent,
        "checkpoint",
        &format!("{{\"dir\":\"{}\"}}", root.display()),
    );
    assert!(checkpoint.contains("checkpoint_id"), "{checkpoint}");
    agent
        .resume_in_place(std::path::Path::new(&root), false, Actor::Teacher)
        .unwrap_or_else(|error| panic!("direct resume diagnostic: {error:?}"));
    let resumed = call(
        &mut agent,
        "resume",
        &format!("{{\"dir\":\"{}\"}}", root.display()),
    );
    assert!(resumed.contains("open_report"), "{resumed}");
    let recalled_after_resume = call(
        &mut agent,
        "recall_by_key",
        &format!("{{\"key\":\"{episode_key}\"}}"),
    );
    assert!(recalled_after_resume.contains("\"teacher_signal\":1"));
    let _ = std::fs::remove_dir_all(root);

    assert_eq!(TOOL_NAMES.len(), 13);
    // Unknown names stay out of the frozen catalog and fail in a structured way.
    assert!(call(&mut agent, "set_precision", "{}").contains("UNKNOWN_TOOL"));
}
