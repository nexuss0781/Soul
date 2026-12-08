use soul_model::memory::MemoryOpenOptions;
use soul_model::{PracticeOptions, SoulModel};
use std::path::PathBuf;

const USAGE: &str =
    "usage: soul-model <demo|resume|recall> [episodes] [steps-per-episode] [artifacts-dir]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "demo".to_owned());
    let artifacts = PathBuf::from("artifacts");
    match command.as_str() {
        "demo" => {
            let episodes = args
                .next()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(40);
            let steps = args
                .next()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(8);
            let artifacts = args.next().map(PathBuf::from).unwrap_or(artifacts);
            demo(episodes, steps, &artifacts)
        }
        "resume" => {
            let artifacts = args.next().map(PathBuf::from).unwrap_or(artifacts);
            resume(&artifacts)
        }
        "recall" => {
            let artifacts = args.next().map(PathBuf::from).unwrap_or(artifacts);
            recall(&artifacts)
        }
        other => Err(format!("unknown command {other:?}; {USAGE}").into()),
    }
}

/// Train lesson L from scratch, then export every artifact.
fn demo(
    episodes: usize,
    steps: usize,
    artifacts: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(artifacts)?;
    let mut model =
        SoulModel::open_with(artifacts, MemoryOpenOptions::default().with_trace_store())?;
    let options = PracticeOptions::default()
        .with_stage_cap(4096)
        .with_semantics();
    let report = model.practice_with(episodes, steps, options)?;
    println!("Pre-linguistic Lesson L: reward and penalty");
    println!("learned P(good | lean) = {:.3}", report.p_reward_lean);
    println!("learned P(good | rich) = {:.3}", report.p_reward_rich);
    println!(
        "reward rate early = {:.1}% | late = {:.1}%",
        report.early_reward_rate * 100.0,
        report.late_reward_rate * 100.0
    );
    println!(
        "memory: {} episodes, {} recalls, clock {} ns",
        report.memory_episodes,
        report.recalled_events(),
        report.memory_clock_ns
    );
    if let Some(last) = report.events.last() {
        println!(
            "emotion coupling precision: expected {:.3}, inferred {:.3}",
            last.expected_precision, last.inferred_precision
        );
    }
    let evidence = report.evidence.clone();
    model.memory_mut().checkpoint()?;
    model.export_knowledge_with_evidence(&report, artifacts, evidence.as_ref())?;
    println!("artifacts written to {}", artifacts.display());
    println!(
        "  {}/soul-model.aiwm, lesson-knowledge.json, memory/MANIFEST.json, memory/episodes.lep",
        artifacts.display()
    );
    Ok(())
}

/// Reopen the shipped artifacts and report what survived the restart.
fn resume(artifacts: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let model = SoulModel::open_with(artifacts, MemoryOpenOptions::default().with_trace_store())?;
    let stats = model.memory_stats();
    println!("reopened {}", artifacts.display());
    println!(
        "memory: {} episodes, {} retrievable traces, {} stored traces, {} checkpoints",
        stats.episodes, stats.retrievable_traces, stats.stored_traces, stats.checkpoints
    );
    println!("memory summary: {}", model.memory_summary());
    model.memory().verify_manifest()?;
    println!("manifest agrees with stores: yes");
    Ok(())
}

/// Print the newest remembered episodes of the lesson.
fn recall(artifacts: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let model = SoulModel::open_with(artifacts, MemoryOpenOptions::default().with_trace_store())?;
    let episodes = model.memory().recall_recent(0, 5)?;
    println!("newest {} remembered episodes:", episodes.len());
    for episode in &episodes {
        let outcome = String::from_utf8_lossy(&episode.world_outcome);
        let key_bytes = episode.key();
        let key = String::from_utf8_lossy(&key_bytes);
        let retention = model.memory().retention(&key_bytes)?;
        println!(
            "  t={} ns trial={} step={} action={} outcome={} teacher={:+} retention={:.4} key={}",
            episode.at_ns,
            episode.trial,
            episode.step,
            episode.action,
            outcome,
            episode.teacher_signal,
            retention,
            key
        );
    }
    Ok(())
}
