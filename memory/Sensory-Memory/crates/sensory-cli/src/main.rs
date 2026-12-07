//! `smem` — operations tool for `.smem` sensory memory stores.

mod bench;
mod inspect;
mod theorems;
mod util;

use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;

use sensory_memory::{
    CapacityPolicy, Durability, Modality, OpenMode, ParamPolicy, RecoveryPolicy, SensoryMemory, Stimulus, Timestamp,
};

use util::Args;

const USAGE: &str = "\
smem — operations tool for .smem sensory memory stores (sensory-memory VERSION)

USAGE:
  smem create  <file> [--payload m=BYTES,...] [--capacity m=N,...] [--extended]
  smem inspect <file> [--json] [--all] [--at-ns NS]
  smem verify  <file>
  smem stats   <file>
  smem push    <file> <modality> (--data TEXT | --hex HEX | --file PATH | --stdin)
                      [--channel N] [--kind K] [--intensity A0] [--sync]
  smem dump    <file> <modality> [<k>] [--out PATH] [--resume]
  smem theorems [--dir DIR]
  smem bench   [--max-exp E] [--payload BYTES] [--dir DIR] [--durability buffered|periodic|every]
  smem version

Modalities: iconic | echoic | haptic (aliases: visual, auditory, tactile).
`inspect` and `verify` never lock or modify the file and are safe on live stores.
Exit status: 0 success, 1 error, 2 verification found corrupt slots / failed checks.";

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = argv.split_first() else {
        eprintln!("{}", USAGE.replace("VERSION", sensory_memory::VERSION));
        return ExitCode::from(1);
    };
    let result = match cmd.as_str() {
        "create" => cmd_create(rest),
        "inspect" => cmd_inspect(rest),
        "verify" => cmd_verify(rest),
        "stats" => cmd_stats(rest),
        "push" => cmd_push(rest),
        "dump" => cmd_dump(rest),
        "theorems" => cmd_theorems(rest),
        "bench" => cmd_bench(rest),
        "version" | "--version" | "-V" => {
            println!("smem {} (.smem format v1.0)", sensory_memory::VERSION);
            Ok(ExitCode::SUCCESS)
        }
        "help" | "--help" | "-h" => {
            println!("{}", USAGE.replace("VERSION", sensory_memory::VERSION));
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!("unknown command `{other}` (try `smem help`)")),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("smem: {e}");
            ExitCode::from(1)
        }
    }
}

fn modality(s: &str) -> Result<Modality, String> {
    Modality::parse(s).ok_or_else(|| format!("unknown modality `{s}`"))
}

fn parse_assignments(spec: &str) -> Result<Vec<(Modality, usize)>, String> {
    spec.split(',')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (m, v) = p.split_once('=').ok_or_else(|| format!("expected m=N, got `{p}`"))?;
            let n = v.parse().map_err(|_| format!("invalid number `{v}`"))?;
            Ok((modality(m)?, n))
        })
        .collect()
}

fn open_writer(path: &str) -> Result<SensoryMemory, String> {
    SensoryMemory::builder()
        .open_mode(OpenMode::OpenExisting)
        .param_policy(ParamPolicy::AdoptStored)
        .durability(Durability::Buffered)
        .open(path)
        .map_err(|e| e.to_string())
}

fn cmd_create(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["payload", "capacity"])?;
    a.only(&["payload", "capacity", "extended"])?;
    let path = a.pos(0, "file")?;
    let mut b = SensoryMemory::builder().open_mode(OpenMode::CreateNew);
    if a.flag("extended") {
        b = b.capacity_policy(CapacityPolicy::Extended);
    }
    let mut cfg = sensory_memory::SensoryConfig::canonical();
    if let Some(spec) = a.value("payload") {
        for (m, n) in parse_assignments(spec)? {
            cfg.params_mut(m).max_payload = n;
        }
    }
    if let Some(spec) = a.value("capacity") {
        for (m, n) in parse_assignments(spec)? {
            cfg.params_mut(m).capacity = n;
        }
    }
    cfg.capacity_policy = if a.flag("extended") {
        CapacityPolicy::Extended
    } else {
        CapacityPolicy::Specification
    };
    let mem = b.config(cfg).open(path).map_err(|e| e.to_string())?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!(
        "created {path} ({}), store {}",
        util::bytes(size),
        mem.store_id().unwrap_or_default()
    );
    for m in Modality::ALL {
        let p = mem.params(m);
        println!(
            "  {m:7} C={:<3} τ={}s ε={} max_payload={}",
            p.capacity,
            p.tau,
            p.epsilon,
            util::bytes(p.max_payload as u64)
        );
    }
    mem.close().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["at-ns"])?;
    a.only(&["json", "all", "at-ns"])?;
    let path = a.pos(0, "file")?;
    let at = a.parsed::<u64>("at-ns")?.map(Timestamp::from_nanos);
    let report = inspect::analyse(Path::new(path), at)?;
    if a.flag("json") {
        println!("{}", inspect::render_json(&report));
    } else {
        print!("{}", inspect::render_text(&report, a.flag("all")));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_verify(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &[])?;
    a.only(&[])?;
    let path = a.pos(0, "file")?;
    let report = inspect::analyse(Path::new(path), None)?;
    let bad = report.corrupt();
    let truncated = report.physical_len < report.superblock.file_size;
    let traces: usize = report
        .regions
        .iter()
        .flat_map(|r| &r.slots)
        .filter(|s| matches!(s, inspect::SlotReport::Trace { .. }))
        .count();
    println!(
        "{path}: superblock OK, {traces} valid trace(s), {bad} corrupt slot(s){}",
        if truncated { ", file truncated (repaired on next writable open)" } else { "" }
    );
    Ok(if bad == 0 && !truncated {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    })
}

fn cmd_stats(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &[])?;
    a.only(&[])?;
    let path = a.pos(0, "file")?;
    let mem = SensoryMemory::builder()
        .read_only(true)
        .param_policy(ParamPolicy::AdoptStored)
        .open(path)
        .map_err(|e| e.to_string())?;
    let rep = *mem.recovery_report().expect("persistent");
    let st = mem.stats();
    println!("store {} next_id={}", mem.store_id().unwrap_or_default(), st.next_id);
    for m in Modality::ALL {
        let s = st.modality(m);
        let r = rep.regions[m.index()];
        println!(
            "  {m:7} C={:<3} occupied={:<3} retrievable={:<3} loaded={} expired={} empty={} corrupt={}",
            s.capacity, s.occupied, s.retrievable, r.loaded, r.expired, r.empty, r.corrupt
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_push(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["data", "hex", "file", "channel", "kind", "intensity"])?;
    a.only(&["data", "hex", "file", "stdin", "channel", "kind", "intensity", "sync"])?;
    let path = a.pos(0, "file")?;
    let m = modality(a.pos(1, "modality")?)?;
    let payload = match (a.value("data"), a.value("hex"), a.value("file"), a.flag("stdin")) {
        (Some(d), None, None, false) => d.as_bytes().to_vec(),
        (None, Some(h), None, false) => util::unhex(h)?,
        (None, None, Some(f), false) => std::fs::read(f).map_err(|e| format!("{f}: {e}"))?,
        (None, None, None, true) => {
            let mut v = Vec::new();
            std::io::stdin().read_to_end(&mut v).map_err(|e| e.to_string())?;
            v
        }
        _ => return Err("specify exactly one of --data, --hex, --file, --stdin".into()),
    };
    let s = Stimulus::new(&payload)
        .channel(a.parsed("channel")?.unwrap_or(0))
        .kind(a.parsed("kind")?.unwrap_or(0))
        .intensity(a.parsed("intensity")?.unwrap_or(1.0));
    let mem = open_writer(path)?;
    let r = mem.register(m, &s).map_err(|e| e.to_string())?;
    if a.flag("sync") {
        mem.flush().map_err(|e| e.to_string())?;
    }
    println!(
        "registered {} in {m}: {} bytes, onset {}, retrievable until {} ({:.4}s){}",
        r.id,
        payload.len(),
        util::iso8601(r.onset.as_nanos()),
        util::iso8601(r.deadline.as_nanos()),
        r.deadline.nanos_since(r.onset) as f64 * 1e-9,
        match r.evicted {
            Some(e) if e.displaced_while_retrievable => format!(", displaced {}", e.id),
            Some(e) => format!(", overwrote decayed {}", e.id),
            None => String::new(),
        }
    );
    mem.close().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_dump(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["out"])?;
    a.only(&["out", "resume"])?;
    let path = a.pos(0, "file")?;
    let m = modality(a.pos(1, "modality")?)?;
    let k: usize = match a.positional.get(2) {
        Some(s) => s.parse().map_err(|_| format!("invalid index `{s}`"))?,
        None => 0,
    };
    let policy = if a.flag("resume") {
        RecoveryPolicy::Resume
    } else {
        RecoveryPolicy::RealTime
    };
    let mem = SensoryMemory::builder()
        .read_only(true)
        .param_policy(ParamPolicy::AdoptStored)
        .recovery(policy)
        .open(path)
        .map_err(|e| e.to_string())?;
    let Some(t) = mem.get(m, k) else {
        return Err(format!("no retrievable {m} trace at recency index {k} (decayed or empty)"));
    };
    eprintln!(
        "{} {m} channel={} kind={} A(t)={:.6} age={:.4}s {} bytes",
        t.meta.id,
        t.meta.channel,
        t.meta.kind,
        t.activation,
        t.age_nanos() as f64 * 1e-9,
        t.payload.len()
    );
    match a.value("out") {
        Some(out) => std::fs::write(out, &t.payload).map_err(|e| format!("{out}: {e}"))?,
        None => std::io::stdout().write_all(&t.payload).map_err(|e| e.to_string())?,
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_theorems(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["dir"])?;
    a.only(&["dir"])?;
    let dir = a.value("dir").map(Path::new);
    let (out, ok) = theorems::run(dir.or(Some(&std::env::temp_dir())));
    print!("{out}");
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::from(2) })
}

fn cmd_bench(argv: &[String]) -> Result<ExitCode, String> {
    let a = Args::parse(argv, &["max-exp", "payload", "dir", "durability"])?;
    a.only(&["max-exp", "payload", "dir", "durability"])?;
    let max_exp: u32 = a.parsed("max-exp")?.unwrap_or(6);
    if !(3..=8).contains(&max_exp) {
        return Err("--max-exp must be in 3..=8".into());
    }
    let payload: usize = a.parsed("payload")?.unwrap_or(64);
    let durability = match a.value("durability").unwrap_or("buffered") {
        "buffered" => Durability::Buffered,
        "periodic" => Durability::default(),
        "every" => Durability::EveryWrite,
        d => return Err(format!("unknown durability `{d}`")),
    };
    let dir = a.value("dir").map(Path::new);
    print!("{}", bench::run(max_exp, payload, dir, durability)?);
    Ok(ExitCode::SUCCESS)
}
