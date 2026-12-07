//! `memctl` — the operations console of the memory architecture.
//!
//! One binary over the whole façade: the capability registry, the health probe,
//! the API-space schema, and every layer's operations, each mapping to exactly
//! one entry of [`memory_systems::catalog::OPERATIONS`].
//!
//! Exit codes are part of the contract, so scripts and agents can branch on them:
//!
//! | Code | Meaning |
//! |---|---|
//! | 0 | success |
//! | 1 | a memory operation failed (the error is printed with its stable code) |
//! | 2 | usage error (unknown command, missing or malformed argument) |
//!
//! Every command accepts `--json` where a structured result exists.

use std::path::PathBuf;
use std::process::ExitCode;

use memory_systems::render;
use memory_systems::{
    AttentionPolicy, ClockMode, ExplicitKind, Layer, MemoryConfig, MemorySystems, Persistence,
    Sense, Stimulus, WorkingModality,
};

const USAGE: &str = "\
memctl — memory systems operations console

USAGE:
  memctl [OPTIONS] <COMMAND> [OPTIONS]

STORAGE (all commands that open a system):
  --dir <DIR>            persist all four layers under DIR (default: volatile)
  --every-write          with --dir, sync every mutation where the layer allows it
  --read-only            open the short-term layer read-only
  --resume-time          sensory recovery policy: freeze offline time (default: real time)

COMMANDS:
  catalog                list the complete API space (the capability registry)
  openapi [--write|--check]
                         print the OpenAPI 3.1 description, write it, or verify it
  health                 liveness, versions, store paths and recovery reports
  inspect                occupancy, counters and generations of every layer
  memory                 dump every record of every layer (bounded by --limit)
  demo                   run the documented sense→attend→STM→WM→LTM pipeline
  observe --modality <m> --payload <text> [--articulation-ms <n>]
                         one-call ingestion: sense → attend → STM → working

  sense --modality <m> --payload <text> [--channel <n>] [--kind <n>] [--intensity <f>]
  attend                 attentional selection with the configured policy
  pulse                  sense-side pipeline step: attention → short-term memory
  traces --modality <m>  list retrievable sensory traces

  enqueue --item <text>... [--source <u128>]
  chunks [--head]        list resident short-term chunks, or only the FIFO head
  recall-chunks --min-retention <f>
                         resident chunks whose retention is at or above <f>
  rehearse --id <n>      rehearse short-term chunk <n>
  distract --exposures <n>

  speak --atom <text>... --articulation-ms <n> [--source <u128>]
  observe-visual --atom <text>... [--source <u128>]
  items [--modality <m>] list working-memory items
  executive              executive registers
  bind --phonological <id> [--visual <id>] [--long-term <u128>]
  focus --task <n> --modality <m>

  remember --kind <episodic|semantic> --key <text> --value <text> [--at-ns <n>]
  recall   --kind <episodic|semantic> --key <text>
  review   --kind <episodic|semantic> --key <text>
  forget   --kind <episodic|semantic> --key <text>
  scan     --kind <episodic|semantic> [--prefix <text>] [--start <text>] [--end <text>] [--limit <n>]
  practice --key <text>
  expose   --key <text>
  condition --key <text> --lambda <f>
  implicit --kind <procedural|priming|conditioning> --key <text>
  consolidate [--max-items <n>]
  consolidate-episodes

  commit                 make every pending change durable, report generations
  checkpoint             compact the long-term append log

GLOBAL FLAGS:
  --json                 emit machine-readable JSON
  -h, --help             this text
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Usage(message)) => {
            eprintln!("memctl: {message}\n\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Failure::Operation(error)) => {
            eprintln!("memctl: {}", render::error(&error).render());
            ExitCode::from(1)
        }
    }
}

enum Failure {
    Usage(String),
    Operation(memory_systems::MemoryError),
}

impl From<memory_systems::MemoryError> for Failure {
    fn from(error: memory_systems::MemoryError) -> Self {
        Self::Operation(error)
    }
}

fn usage(message: impl Into<String>) -> Failure {
    Failure::Usage(message.into())
}

/// Parsed command line: positional command, then flags.
struct Args {
    command: String,
    flags: Vec<String>,
    values: std::collections::BTreeMap<String, Vec<String>>,
}

/// Whitespace outside string literals is insignificant in JSON, so two documents
/// are compared on their canonical (whitespace-free) form. This keeps the drift
/// check independent of indentation preferences.
fn canonical(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in json.chars() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                out.push(ch);
            }
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

/// Flags that never take a value, so `memctl --json demo` is unambiguous.
const BOOLEAN_FLAGS: &[&str] =
    &["json", "write", "check", "every-write", "read-only", "resume-time", "head", "help"];

impl Args {
    /// One pass over the tokens: the first bare token is the command, `--name`
    /// introduces a value unless `name` is a boolean flag, `--name=value` is
    /// inline, and repeated names accumulate (`--item a --item b`).
    fn parse(raw: &[String]) -> std::result::Result<Self, Failure> {
        let mut command: Option<String> = None;
        let mut flags = Vec::new();
        let mut values: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        let mut index = 0;
        while index < raw.len() {
            let token = &raw[index];
            if let Some(name) = token.strip_prefix("--") {
                let (name, inline) = match name.split_once('=') {
                    Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
                    None => (name.to_owned(), None),
                };
                if BOOLEAN_FLAGS.contains(&name.as_str()) {
                    flags.push(name);
                } else if let Some(value) = inline {
                    values.entry(name).or_default().push(value);
                } else if let Some(next) = raw.get(index + 1).filter(|n| !n.starts_with("--")) {
                    values.entry(name).or_default().push(next.clone());
                    index += 1;
                } else {
                    flags.push(name);
                }
            } else if command.is_none() {
                command = Some(token.clone());
            } else {
                return Err(usage(format!("unexpected argument {token:?}")));
            }
            index += 1;
        }
        let command = command.ok_or_else(|| usage("no command given"))?;
        Ok(Self { command, flags, values })
    }

    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(|values| values.last()).map(String::as_str)
    }

    fn all(&self, name: &str) -> &[String] {
        self.values.get(name).map_or(&[], Vec::as_slice)
    }

    fn required(&self, name: &str) -> std::result::Result<&str, Failure> {
        self.value(name).ok_or_else(|| usage(format!("missing required --{name}")))
    }

    fn number<T: std::str::FromStr>(&self, name: &str) -> std::result::Result<Option<T>, Failure> {
        match self.value(name) {
            None => Ok(None),
            Some(raw) => raw
                .parse()
                .map(Some)
                .map_err(|_| usage(format!("--{name} expects a number, got {raw:?}"))),
        }
    }

    fn required_number<T: std::str::FromStr>(&self, name: &str) -> std::result::Result<T, Failure> {
        self.number(name)?.ok_or_else(|| usage(format!("missing required --{name}")))
    }

    fn json(&self) -> bool {
        self.flag("json")
    }
}

fn system(args: &Args) -> std::result::Result<MemorySystems, Failure> {
    let persistence = match args.value("dir") {
        None => Persistence::Volatile,
        Some(dir) => {
            let dir = PathBuf::from(dir);
            std::fs::create_dir_all(&dir)
                .map_err(|e| usage(format!("cannot create {}: {e}", dir.display())))?;
            if args.flag("every-write") {
                Persistence::dir_every_write(dir)
            } else {
                Persistence::dir(dir)
            }
        }
    };
    let config = MemoryConfig {
        persistence,
        attention: AttentionPolicy::default(),
        short_term_read_only: args.flag("read-only"),
        recovery: if args.flag("resume-time") {
            sensory_memory::RecoveryPolicy::Resume
        } else {
            sensory_memory::RecoveryPolicy::RealTime
        },
        ..MemoryConfig::default()
    };
    Ok(MemorySystems::open(config, ClockMode::system())?)
}

fn run(raw: &[String]) -> std::result::Result<(), Failure> {
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" || raw[0] == "help" {
        println!("{USAGE}");
        return Ok(());
    }
    let args = Args::parse(raw)?;
    match args.command.as_str() {
        "catalog" => catalog(&args),
        "openapi" => openapi(&args),
        "health" => health(&args),
        "inspect" => inspect(&args),
        "memory" => memory(&args),
        "demo" => demo(&args),
        "observe" => observe(&args),
        "sense" => sense(&args),
        "attend" => attend(&args),
        "pulse" => pulse(&args),
        "traces" => traces(&args),
        "enqueue" => enqueue(&args),
        "chunks" => chunks(&args),
        "recall-chunks" => recall_chunks(&args),
        "rehearse" => rehearse(&args),
        "distract" => distract(&args),
        "speak" => speak(&args),
        "observe-visual" => observe_visual(&args),
        "items" => items(&args),
        "executive" => executive(&args),
        "bind" => bind(&args),
        "focus" => focus(&args),
        "remember" => remember(&args),
        "recall" => recall(&args),
        "review" => review(&args),
        "forget" => forget(&args),
        "scan" => scan(&args),
        "practice" => practice(&args),
        "expose" => expose(&args),
        "condition" => condition(&args),
        "implicit" => implicit(&args),
        "consolidate" => consolidate(&args),
        "consolidate-episodes" => consolidate_episodes(&args),
        "commit" => commit(&args),
        "checkpoint" => checkpoint(&args),
        other => Err(usage(format!("unknown command {other:?}"))),
    }
}

fn emit(args: &Args, json: memory_systems::json::Json, text: String) {
    if args.json() {
        println!("{}", json.render_pretty());
    } else {
        println!("{text}");
    }
}

// ------------------------------------------------------------------ commands

fn catalog(args: &Args) -> std::result::Result<(), Failure> {
    if args.json() {
        println!("{}", render::catalog().render_pretty());
        return Ok(());
    }
    println!(
        "{:<28} {:<11} {:<13} {:<11} {:<10} {}",
        "OPERATION", "LAYER", "KIND", "DURABILITY", "COST", "SURFACES"
    );
    for operation in memory_systems::OPERATIONS {
        let mut surfaces = Vec::new();
        if let Some(rust) = operation.surfaces.rust {
            surfaces.push(format!("rust:{rust}"));
        }
        if let Some(cli) = operation.surfaces.cli {
            surfaces.push(format!("cli:{cli}"));
        }
        if !operation.surfaces.ffi.is_empty() {
            surfaces.push(format!("ffi:{}", operation.surfaces.ffi.len()));
        }
        if let Some((method, path)) = operation.surfaces.http {
            surfaces.push(format!("{} {}", method.to_uppercase(), path));
        }
        println!(
            "{:<28} {:<11} {:<13} {:<11} {:<10} {}",
            operation.id,
            operation.layer.name(),
            operation.kind.name(),
            operation.durability.name(),
            operation.cost.name(),
            surfaces.join(", ")
        );
    }
    println!(
        "\n{} operations across {} layers.",
        memory_systems::OPERATIONS.len(),
        Layer::ALL.len()
    );
    Ok(())
}

fn openapi(args: &Args) -> std::result::Result<(), Failure> {
    let document = memory_systems::openapi::document();
    if args.flag("check") {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Documentation/openapi.json");
        let committed = std::fs::read_to_string(&path)
            .map_err(|e| usage(format!("cannot read {}: {e}", path.display())))?;
        let generated = document.render_pretty();
        if canonical(&committed) == canonical(&generated) {
            println!("{} matches the generator", path.display());
            return Ok(());
        }
        return Err(usage(format!("{} is stale: run `memctl openapi --write`", path.display())));
    }
    if args.flag("write") {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Documentation/openapi.json");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| usage(format!("cannot create {}: {e}", parent.display())))?;
        }
        std::fs::write(&path, document.render_pretty())
            .map_err(|e| usage(format!("cannot write {}: {e}", path.display())))?;
        println!("wrote {}", path.display());
    } else {
        println!("{}", document.render_pretty());
    }
    Ok(())
}

fn health(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let report = system.health();
    let text = format!(
        "status: ok\nversion: {}\nstorage: {}\npaths:\n{}\nrecovery:\n  sensory: {}\n  short-term: {}\n  working: {}\n  long-term: {}\ndurable handles usable: {}",
        report.version,
        report.storage,
        report
            .paths
            .iter()
            .map(|(layer, path)| format!("  {layer}: {path}"))
            .collect::<Vec<_>>()
            .join("\n"),
        report.sensory_recovery.as_deref().unwrap_or("-"),
        report.short_term_recovery.as_deref().unwrap_or("-"),
        report.working_recovery.as_deref().unwrap_or("-"),
        report.long_term_recovery.as_deref().unwrap_or("-"),
        report.durable_handles_usable
    );
    emit(args, render::health(&report), text);
    Ok(())
}

fn inspect(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let stats = system.stats();
    let text = format!(
        "now: {} ns\nsensory: {} registered, {} retrievable\nshort-term: {}/{} chunks ({} raw items, {} bytes)\nworking: {} admissions, {} evictions\nlong-term: {} explicit stores, {} reviews, {} consolidations\ngenerations: stm={:?} wm={:?} ltm={:?}",
        stats.now_ns,
        stats.sensory.total_registered(),
        stats.sensory.total_retrievable(),
        stats.short_term.len,
        stats.short_term.capacity,
        stats.short_term.raw_items,
        stats.short_term.encoded_bytes,
        stats.working.admissions,
        stats.working.evictions,
        stats.long_term.explicit_stores,
        stats.long_term.reviews,
        stats.long_term.consolidations,
        stats.short_term_generation,
        stats.working_generation,
        stats.long_term_generation
    );
    emit(args, render::stats(&stats), text);
    Ok(())
}

fn memory(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let limit = args.number::<usize>("limit")?.unwrap_or(50);
    let mut entries = Vec::new();
    for modality in Sense::ALL {
        for trace in system.retrievable(modality) {
            entries.push(
                render::trace(&trace).with("layer", memory_systems::json::Json::string("sensory")),
            );
        }
    }
    for chunk in system.short_term_chunks()? {
        entries.push(
            render::chunk(&chunk).with("layer", memory_systems::json::Json::string("short-term")),
        );
    }
    for modality in [WorkingModality::Phonological, WorkingModality::Visual] {
        for item in system.working_items(modality) {
            entries.push(
                render::working_item(&item)
                    .with("layer", memory_systems::json::Json::string("working")),
            );
        }
    }
    for kind in ExplicitKind::ALL {
        for record in system.records(kind, limit) {
            entries.push(
                render::record(&record)
                    .with("layer", memory_systems::json::Json::string("long-term")),
            );
        }
    }
    entries.truncate(limit);
    let text =
        entries.iter().map(memory_systems::json::Json::render).collect::<Vec<_>>().join("\n");
    emit(args, memory_systems::json::Json::Array(entries), text);
    Ok(())
}

fn demo(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let receipt = system.observe(&Stimulus::new(Sense::Iconic, b"demo-frame", 1), 0)?;
    let word = system.speak(&[b"hello", b"memory"], 400_000_000, 42)?;
    system.remember_semantic(b"demo/key", b"demo/value", None)?;
    system.expose(b"demo/key", None)?;
    system.practice(b"demo/skill", None)?;
    let consolidated = system.consolidate_episodes()?;
    let commit = system.commit()?;
    let text = format!(
        "sensed trace: {:?}\nattention transferred: {}\nchunks admitted: {:?}\nworking item: {}\nepisodes consolidated: {}\ncommit: {:?}",
        receipt.registered.map(|r| r.id),
        receipt.attention.considered,
        receipt.admitted_chunks,
        word.id,
        consolidated.promoted,
        commit
    );
    emit(
        args,
        memory_systems::json::Json::object([
            ("observe", render::observe(&receipt)),
            ("speak", render::admission(&word)),
            ("consolidation", render::consolidation(&consolidated)),
            ("commit", render::commit(&commit)),
        ]),
        text,
    );
    Ok(())
}

fn observe(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let modality = modality(args)?;
    let payload = args.required("payload")?.as_bytes();
    let channel = args.number::<u32>("channel")?.unwrap_or(0);
    let intensity = args.number::<f32>("intensity")?.unwrap_or(1.0);
    let articulation = args.number::<u64>("articulation-ms")?.unwrap_or(400) * 1_000_000;
    let stimulus = Stimulus::new(modality, payload, channel).intensity(intensity);
    let report = system.observe(&stimulus, articulation)?;
    let text = format!(
        "sensed {:?}, attended {}, admitted chunks {:?}, working item {:?}",
        report.registered.map(|trace| trace.id),
        report.attention.considered,
        report.admitted_chunks,
        report.admitted_items.first().copied()
    );
    emit(args, render::observe(&report), text);
    Ok(())
}

fn modality(args: &Args) -> std::result::Result<Sense, Failure> {
    let raw = args.required("modality")?;
    Sense::parse(raw).ok_or_else(|| usage(format!("unknown modality {raw:?}")))
}

fn working_modality(args: &Args) -> std::result::Result<WorkingModality, Failure> {
    let raw = args.required("modality")?;
    WorkingModality::parse(raw).ok_or_else(|| usage(format!("unknown modality {raw:?}")))
}

fn explicit_kind(args: &Args) -> std::result::Result<ExplicitKind, Failure> {
    let raw = args.required("kind")?;
    ExplicitKind::parse(raw).ok_or_else(|| usage(format!("unknown kind {raw:?}")))
}

fn sense(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let modality = modality(args)?;
    let payload = args.required("payload")?.as_bytes();
    let channel = args.number::<u32>("channel")?.unwrap_or(0);
    let kind = args.number::<u16>("kind")?.unwrap_or(0);
    let intensity = args.number::<f32>("intensity")?.unwrap_or(1.0);
    let stimulus = Stimulus::new(modality, payload, channel).kind(kind).intensity(intensity);
    let receipt = system.sense(&stimulus)?;
    let text = format!(
        "registered trace {} in {} (onset {} ns, deadline {} ns)",
        receipt.id, receipt.modality, receipt.onset_ns, receipt.deadline_ns
    );
    emit(
        args,
        memory_systems::json::Json::object([
            ("stimulus", render::stimulus(&stimulus)),
            ("registration", render::registration(&receipt)),
        ]),
        text,
    );
    Ok(())
}

fn attend(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let report = system.attend()?;
    let text = format!(
        "{} traces selected at {} ns:\n{}",
        report.transferred.len(),
        report.at_ns,
        report
            .transferred
            .iter()
            .map(|t| format!("  {} {} A={:.4}", t.modality, t.id, t.activation))
            .collect::<Vec<_>>()
            .join("\n")
    );
    emit(args, render::attention(&report), text);
    Ok(())
}

fn pulse(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let report = system.pulse()?;
    let text = format!(
        "pulse at {} ns: {} attended, chunks {:?} admitted, {:?} evicted",
        report.at_ns,
        report.attended.len(),
        report.admitted_chunks,
        report.evicted_chunks
    );
    emit(args, render::pulse(&report), text);
    Ok(())
}

fn traces(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let modality = modality(args)?;
    let traces = system.retrievable(modality);
    let text = if traces.is_empty() {
        format!("no retrievable {modality} traces")
    } else {
        traces
            .iter()
            .map(|trace| {
                format!(
                    "{} ch={} kind={} A={:.4} age={} ns",
                    trace.id, trace.channel, trace.kind, trace.activation, trace.age_ns
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    emit(args, memory_systems::json::Json::Array(traces.iter().map(render::trace).collect()), text);
    Ok(())
}

fn enqueue(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let items: Vec<&[u8]> = args.all("item").iter().map(|s| s.as_bytes()).collect();
    if items.is_empty() {
        return Err(usage("at least one --item is required"));
    }
    let source = args.number::<u128>("source")?.unwrap_or(0);
    let id = system.enqueue(&items, source)?;
    let text = format!("enqueued chunk {id}");
    emit(
        args,
        memory_systems::json::Json::object([(
            "chunk_id",
            memory_systems::json::Json::Integer(id as i64),
        )]),
        text,
    );
    Ok(())
}

fn chunks(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    if args.flag("head") {
        return match system.short_term_peek()? {
            Some(chunk) => {
                let text = format!(
                    "head {} fifo={} items={} retention={:.4}",
                    chunk.id,
                    chunk.fifo_index,
                    chunk.items.len(),
                    chunk.retention
                );
                emit(args, render::chunk(&chunk), text);
                Ok(())
            }
            None => {
                emit(args, memory_systems::json::Json::Null, "queue is empty".to_owned());
                Ok(())
            }
        };
    }
    let chunks = system.short_term_chunks()?;
    let text = if chunks.is_empty() {
        "queue is empty".to_owned()
    } else {
        chunks
            .iter()
            .map(|chunk| {
                format!(
                    "{} fifo={} items={} retention={:.4} age={} ns",
                    chunk.id,
                    chunk.fifo_index,
                    chunk.items.len(),
                    chunk.retention,
                    chunk.age_ns
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    emit(args, memory_systems::json::Json::Array(chunks.iter().map(render::chunk).collect()), text);
    Ok(())
}

fn recall_chunks(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let min_retention = args.required_number::<f64>("min-retention")?;
    if !(0.0..=1.0).contains(&min_retention) {
        return Err(usage("--min-retention must be within [0, 1]"));
    }
    let chunks = system.recall_short_term(min_retention)?;
    let text = if chunks.is_empty() {
        format!("no chunk at or above retention {min_retention:.4}")
    } else {
        chunks
            .iter()
            .map(|chunk| {
                format!(
                    "{} fifo={} items={} retention={:.4}",
                    chunk.id,
                    chunk.fifo_index,
                    chunk.items.len(),
                    chunk.retention
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    emit(args, memory_systems::json::Json::Array(chunks.iter().map(render::chunk).collect()), text);
    Ok(())
}

fn rehearse(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let id = args.required_number::<u64>("id")?;
    system.rehearse(id)?;
    println!("rehearsed chunk {id}");
    Ok(())
}

fn distract(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let exposures = args.required_number::<u64>("exposures")?;
    let total = system.record_distractors(exposures)?;
    println!("recorded {exposures} distractor exposures (total {total})");
    Ok(())
}

fn speak(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let atoms: Vec<&[u8]> = args.all("atom").iter().map(|s| s.as_bytes()).collect();
    if atoms.is_empty() {
        return Err(usage("at least one --atom is required"));
    }
    let articulation_ns = args
        .number::<u64>("articulation-ms")?
        .map_or(400_000_000, |ms| ms.saturating_mul(1_000_000));
    let source = args.number::<u128>("source")?.unwrap_or(0);
    let admission = system.speak(&atoms, articulation_ns, source)?;
    let text =
        format!("admitted phonological item {} (evicted {:?})", admission.id, admission.evicted);
    emit(args, render::admission(&admission), text);
    Ok(())
}

fn observe_visual(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let atoms: Vec<&[u8]> = args.all("atom").iter().map(|s| s.as_bytes()).collect();
    if atoms.is_empty() {
        return Err(usage("at least one --atom is required"));
    }
    let source = args.number::<u128>("source")?.unwrap_or(0);
    let admission = system.observe_visual(&atoms, source)?;
    let text = format!("admitted visual item {} (evicted {:?})", admission.id, admission.evicted);
    emit(args, render::admission(&admission), text);
    Ok(())
}

fn items(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let modalities: Vec<WorkingModality> = match args.value("modality") {
        Some(raw) => vec![WorkingModality::parse(raw)
            .ok_or_else(|| usage(format!("unknown modality {raw:?}")))?],
        None => vec![WorkingModality::Phonological, WorkingModality::Visual],
    };
    let mut reports = Vec::new();
    for modality in modalities {
        reports.extend(system.working_items(modality));
    }
    let text = if reports.is_empty() {
        "working memory is empty".to_owned()
    } else {
        reports
            .iter()
            .map(|item| {
                format!(
                    "{} {} atoms={} articulation={} ns source={:032x}",
                    item.id,
                    item.modality,
                    item.atoms.len(),
                    item.articulation_ns,
                    item.source
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    emit(
        args,
        memory_systems::json::Json::Array(reports.iter().map(render::working_item).collect()),
        text,
    );
    Ok(())
}

fn executive(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let report = system.executive();
    let text = format!(
        "focus: {:?} ({:?})\npartner: {:?} ({:?})\ninhibited: phonological={} visual={} binding={}",
        report.focus,
        report.focus_modality,
        report.partner,
        report.partner_modality,
        report.phonological_inhibited,
        report.visual_inhibited,
        report.binding_inhibited
    );
    emit(args, render::executive(&report), text);
    Ok(())
}

fn bind(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let phonological = args.number::<u64>("phonological")?;
    let visual = args.number::<u64>("visual")?;
    let long_term = args.number::<u128>("long-term")?;
    let id = system.bind(phonological, visual, long_term)?;
    println!("bound episode {id}");
    Ok(())
}

fn focus(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let task = args.required_number::<u64>("task")?;
    let modality = working_modality(args)?;
    system.focus(task, modality)?;
    println!("focused task {task} on {modality}");
    Ok(())
}

fn remember(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let kind = explicit_kind(args)?;
    let key = args.required("key")?.as_bytes();
    let value = args.required("value")?.as_bytes();
    let at_ns = args.number::<u64>("at-ns")?;
    system.remember(kind, key, value, at_ns)?;
    println!("stored {kind} record {:?}", String::from_utf8_lossy(key));
    Ok(())
}

fn recall(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let kind = explicit_kind(args)?;
    let key = args.required("key")?.as_bytes();
    match system.recall(kind, key)? {
        Some(record) => {
            let text = format!(
                "{} record: value={:?} reviews={} consolidated={} retention={:.4}",
                kind,
                String::from_utf8_lossy(&record.value),
                record.reviews,
                record.consolidated,
                record.retention
            );
            emit(args, render::record(&record), text);
        }
        None => {
            let text = format!("no {kind} record for the given key");
            emit(args, memory_systems::json::Json::Null, text);
        }
    }
    Ok(())
}

fn review(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let kind = explicit_kind(args)?;
    let key = args.required("key")?.as_bytes();
    let at_ns = args.number::<u64>("at-ns")?;
    system.review(kind, key, at_ns)?;
    println!("reviewed {kind} record");
    Ok(())
}

fn forget(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let kind = explicit_kind(args)?;
    let key = args.required("key")?.as_bytes();
    let removed = system.forget(kind, key, None)?;
    println!("{}", if removed { "forgotten" } else { "nothing to forget" });
    Ok(())
}

fn scan(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let kind = explicit_kind(args)?;
    let limit = args.number::<usize>("limit")?.unwrap_or(50);
    let query = if let Some(prefix) = args.value("prefix") {
        memory_systems::ScanQuery::prefix(prefix.as_bytes().to_vec(), limit)
    } else {
        memory_systems::ScanQuery {
            start: args.value("start").map(|s| s.as_bytes().to_vec()),
            end: args.value("end").map(|s| s.as_bytes().to_vec()),
            prefix: None,
            limit,
        }
    };
    let records = system.scan(kind, &query)?;
    let text = if records.is_empty() {
        "no records in range".to_owned()
    } else {
        records
            .iter()
            .map(|record| {
                format!(
                    "{:?} = {:?} (retention {:.4})",
                    String::from_utf8_lossy(&record.key),
                    String::from_utf8_lossy(&record.value),
                    record.retention
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    emit(
        args,
        memory_systems::json::Json::Array(records.iter().map(render::record).collect()),
        text,
    );
    Ok(())
}

fn practice(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    system.practice(args.required("key")?.as_bytes(), None)?;
    println!("practised");
    Ok(())
}

fn expose(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let key = args.required("key")?.as_bytes();
    system.expose(key, None)?;
    let latency = system.prime_latency(key, 300)?;
    println!("exposed; facilitated latency 300 ms → {latency} ms");
    Ok(())
}

fn condition(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let lambda = args.required_number::<f64>("lambda")?;
    system.condition(args.required("key")?.as_bytes(), lambda, None)?;
    println!("conditioning trial applied");
    Ok(())
}

fn implicit(args: &Args) -> std::result::Result<(), Failure> {
    let system = system(args)?;
    let raw = args.required("kind")?;
    let key = args.required("key")?.as_bytes();
    let (json, text) = match memory_systems::ImplicitKind::parse(raw)
        .ok_or_else(|| usage(format!("unknown kind {raw:?}")))?
    {
        memory_systems::ImplicitKind::Procedural => match system.procedure(key)? {
            Some(report) => (
                render::procedure(&report),
                format!(
                    "procedural: practices={} strength={:.4} predicted={:.3} s",
                    report.practices, report.strength, report.predicted_time_secs
                ),
            ),
            None => (memory_systems::json::Json::Null, "no procedural record".to_owned()),
        },
        memory_systems::ImplicitKind::Priming => match system.priming(key)? {
            Some(report) => (
                render::priming(&report),
                format!("priming: exposures={} primed={}", report.exposures, report.primed),
            ),
            None => (memory_systems::json::Json::Null, "no priming record".to_owned()),
        },
        memory_systems::ImplicitKind::Conditioning => match system.conditioning(key)? {
            Some(report) => (
                render::conditioning(&report),
                format!("conditioning: trials={} strength={:.4}", report.trials, report.strength),
            ),
            None => (memory_systems::json::Json::Null, "no conditioning record".to_owned()),
        },
    };
    emit(args, json, text);
    Ok(())
}

fn consolidate(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let max_items = args.number::<usize>("max-items")?.unwrap_or(256);
    let promoted = system.consolidate(max_items)?;
    println!("promoted {promoted} labile records");
    Ok(())
}

fn consolidate_episodes(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let report = system.consolidate_episodes()?;
    let text = format!(
        "consolidated {} working-memory items into long-term episodic memory (generation {:?})",
        report.promoted, report.generation
    );
    emit(args, render::consolidation(&report), text);
    Ok(())
}

fn commit(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let report = system.commit()?;
    let text = format!(
        "committed: short-term={:?} working={:?} long-term={:?}",
        report.short_term_generation, report.working_generation, report.long_term_generation
    );
    emit(args, render::commit(&report), text);
    Ok(())
}

fn checkpoint(args: &Args) -> std::result::Result<(), Failure> {
    let mut system = system(args)?;
    let compacted = system.checkpoint()?;
    println!(
        "{}",
        if compacted { "long-term log compacted" } else { "no durable long-term store to compact" }
    );
    Ok(())
}
