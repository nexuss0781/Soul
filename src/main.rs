use soul_model::SoulModel;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "demo".to_owned());
    if command != "demo" {
        return Err(format!(
            "unknown command {command:?}; use `demo [episodes] [steps-per-episode] [output-dir]`"
        )
        .into());
    }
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
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts"));

    let mut model = SoulModel::new()?;
    let report = model.practice(episodes, steps)?;
    println!("Pre-linguistic Lesson L: reward and penalty");
    println!("learned P(good | lean) = {:.3}", report.p_reward_lean);
    println!("learned P(good | rich) = {:.3}", report.p_reward_rich);
    println!(
        "reward rate early = {:.1}% | late = {:.1}%",
        report.early_reward_rate * 100.0,
        report.late_reward_rate * 100.0
    );
    if let Some(last) = report.events.last() {
        println!(
            "emotion coupling precision: expected {:.3}, inferred {:.3}",
            last.expected_precision, last.inferred_precision
        );
    }
    model.export_knowledge(&report, &output)?;
    println!(
        "model weights and lesson knowledge exported to {}",
        output.display()
    );
    Ok(())
}
