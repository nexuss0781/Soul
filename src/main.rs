//! Production CLI for the single unified runtime.
//!
//! `SoulModel` remains available as a source-compatible Lesson L API, but the
//! executable routes every command through `UnifiedAgent`, the owning runtime
//! for lessons, teacher judgements, metacognition, memory layers, and checkpoints.

use std::path::{Path, PathBuf};

use soul_model::memory::Actor;
use soul_model::unified::{UnifiedAgent, UnifiedConfig};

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
                .map(|value| value.parse::<u32>())
                .transpose()?
                .unwrap_or(40);
            let steps = args
                .next()
                .map(|value| value.parse::<u32>())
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

/// Train through the canonical runtime and write its complete checkpoint.
fn demo(episodes: u32, steps: u32, artifacts: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if episodes == 0 || steps == 0 {
        return Err("episodes and steps-per-episode must both be positive".into());
    }
    let mut agent = UnifiedAgent::open(artifacts, UnifiedConfig::default())?;
    // This CLI demonstration has no external LLM attached. The deterministic
    // toy teacher judges the observed consequence, and the judgment enters the
    // same Emotion-first adapter as a real `signal_teacher` call.
    let outcome = agent.run_lesson_with(0, episodes, steps, |_, pending, _| {
        Some(if pending.step.rewarded { 1 } else { -1 })
    })?;
    let judged = outcome.steps.len();
    let good = outcome.steps.iter().filter(|step| step.rewarded).count();
    let rate = if judged == 0 {
        0.0
    } else {
        good as f64 / judged as f64
    };
    println!("UnifiedAgent Lesson L: {episodes} trials × {steps} steps");
    println!(
        "judged steps = {judged} | observed preferred outcomes = {:.1}% | Emotion/habit updates = {}",
        rate * 100.0,
        outcome.reinforcements
    );
    if let Some(last) = outcome.steps.last() {
        println!(
            "affect after final judgment: expected precision {:.3}, inferred {:.3}, valence {:.3}",
            last.expected_precision, last.inferred_precision, last.valence
        );
    }
    let checkpoint = agent.checkpoint(artifacts, Actor::Metacognition)?;
    let stats = agent.memory().stats();
    println!(
        "checkpoint exact = {} | memory episodes = {} | journal entries = {}",
        checkpoint.is_exact(),
        stats.episodes,
        stats.journal_entries
    );
    println!(
        "complete unified checkpoint written to {}",
        artifacts.display()
    );
    Ok(())
}

/// Reopen the whole mind, verify stores, then continue from the restored state.
fn resume(artifacts: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let config = UnifiedConfig::default();
    let before = UnifiedAgent::resume(artifacts, config, false)
        .inspect_err(|error| eprintln!("::error title=Initial resume failed::{error:?}"))?;
    let exact = before.open_report().exact;
    let before_stats = before.memory().stats();
    before
        .memory()
        .verify_manifest()
        .inspect_err(|error| {
            eprintln!("::error title=Resume manifest verification failed::{error:?}");
        })?;
    println!("reopened unified checkpoint at {}", artifacts.display());
    println!(
        "exact restore = {exact} | memory episodes = {} | journal entries = {}",
        before_stats.episodes, before_stats.journal_entries
    );
    println!("manifest agrees with stores: yes");
    println!(
        "evidence: {}",
        before.evidence().map_or_else(
            || "no checkpointed learner evidence".to_owned(),
            |evidence| format!(
                "{} rows, mass {:.4}",
                evidence.rows(),
                evidence.total_mass()
            )
        )
    );
    drop(before);

    // The new owner is opened through the same whole-mind restore path; the
    // following lesson starts from its factors, evidence, Emotion state, memory,
    // and saved episode snapshot rather than from a second CLI-specific model.
    let mut agent = UnifiedAgent::resume(artifacts, config, false)
        .inspect_err(|error| eprintln!("::error title=Continuation reopen failed::{error:?}"))?;
    // A checkpoint may deliberately preserve a closed gate; resuming this
    // host-owned demo requires an auditable recovery decision before work.
    agent
        .recover_action_gate(Actor::Metacognition, "CLI reviewed checkpoint")
        .inspect_err(|error| eprintln!("::error title=Gate recovery failed::{error:?}"))?;
    let episodes_before = agent.memory().stats().episodes;
    let evidence_before = agent.evidence().map_or(0.0, |value| value.total_mass());
    // One continued step proves the saved state is live without masking a later
    // policy veto behind an overly long demo loop.
    let continued = agent
        .run_lesson(0, 1, 1)
        .inspect_err(|error| eprintln!("::error title=Resume continuation failed::{error:?}"))?;
    let checkpoint = agent
        .checkpoint(artifacts, Actor::Metacognition)
        .inspect_err(|error| eprintln!("::error title=Updated checkpoint failed::{error:?}"))?;
    let episodes_after = agent.memory().stats().episodes;
    let evidence_after = agent.evidence().map_or(0.0, |value| value.total_mass());
    println!(
        "continuation: evidence {:.4} -> {:.4}, episodes {} -> {}, judged steps = {}",
        evidence_before,
        evidence_after,
        episodes_before,
        episodes_after,
        continued.steps.len()
    );
    println!(
        "updated unified checkpoint (exact = {})",
        checkpoint.is_exact()
    );
    Ok(())
}

/// Print recent lesson episodes from the unified checkpoint's notebook.
fn recall(artifacts: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let agent = UnifiedAgent::resume(artifacts, UnifiedConfig::default(), false)?;
    let episodes = agent.memory().recall_recent(0, 5)?;
    println!("newest {} remembered episodes:", episodes.len());
    for episode in &episodes {
        let key = episode.key();
        let retention = agent.memory().retention(&key)?;
        println!(
            "  t={} ns trial={} step={} action={} outcome={} teacher={:+} retention={:.4} key={}",
            episode.at_ns,
            episode.trial,
            episode.step,
            episode.action,
            String::from_utf8_lossy(&episode.world_outcome),
            episode.teacher_signal,
            retention,
            String::from_utf8_lossy(&key)
        );
    }
    Ok(())
}
