//! Command-line operations for durable long-term memory stores.
use long_term_memory::{unix_now, Error, Key, Kind, Memory, Result, Store, Value};

const HELP: &str = "ltm 1.0.0 — durable long-term memory (explicit + implicit)
Usage (NOW is nanoseconds or 'now'; BRANCH is episodic|semantic; LAMBDA in [0,1]):
  ltm create FILE
  ltm verify FILE
  ltm inspect FILE NOW
  ltm store-episodic FILE NOW KEY VALUE
  ltm store-semantic FILE NOW KEY VALUE
  ltm retrieve FILE NOW BRANCH KEY
  ltm review FILE NOW BRANCH KEY
  ltm forget FILE NOW BRANCH KEY
  ltm range FILE NOW BRANCH [START|-] [END|-] LIMIT
  ltm prefix FILE NOW BRANCH PREFIX LIMIT
  ltm consolidate FILE NOW MAX_ITEMS
  ltm practice FILE NOW KEY
  ltm expose FILE NOW KEY
  ltm condition FILE NOW KEY LAMBDA
  ltm latency FILE NOW KEY BASE_MS
  ltm strength FILE NOW KEY
  ltm associative FILE NOW KEY
  ltm clear FILE NOW
  ltm checkpoint FILE
store/review/forget/consolidate/practice/expose/condition/clear are durable
transactions; retrieve/range/prefix/latency/strength/associative/inspect are
read-only. Keys, values and prefixes are UTF-8 arguments; inspect emits hex
bytes to avoid terminal-control injection from stored content.
Exit codes: 0 success, 1 usage/model/I/O error, 2 corrupt, 3 busy, 4 poisoned.";

fn number<T: std::str::FromStr>(s: &str) -> Result<T> {
    s.parse()
        .map_err(|_| Error::Invalid("expected unsigned decimal integer"))
}
fn branch(s: &str) -> Result<Kind> {
    match s {
        "episodic" => Ok(Kind::Episodic),
        "semantic" => Ok(Kind::Semantic),
        _ => Err(Error::Invalid("expected episodic or semantic")),
    }
}
fn key(s: &str) -> Result<Key> {
    Key::new(s.as_bytes())
}
fn value(s: &str) -> Result<Value> {
    Value::new(s.as_bytes())
}
fn optional_key(s: &str) -> Result<Option<Key>> {
    if s == "-" {
        Ok(None)
    } else {
        Ok(Some(key(s)?))
    }
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn lambda(s: &str) -> Result<f64> {
    let v: f64 = s
        .parse()
        .map_err(|_| Error::Invalid("expected lambda within [0, 1]"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(Error::Invalid("expected lambda within [0, 1]"));
    }
    Ok(v)
}

fn inspect(memory: &Memory, now: u64) -> Result<()> {
    for record in memory.episodic_iter() {
        println!(
            "episodic key={} value={} created={} last_review={} reviews={} consolidated={} retention={:.9}",
            hex(record.key().bytes()),
            hex(record.value().bytes()),
            record.created_at(),
            record.last_review_at(),
            record.reviews(),
            record.is_consolidated(),
            memory.retention_episodic(record.key(), now)?,
        );
    }
    for record in memory.semantic_iter() {
        println!(
            "semantic key={} value={} created={} last_review={} reviews={} consolidated={} retention={:.9}",
            hex(record.key().bytes()),
            hex(record.value().bytes()),
            record.created_at(),
            record.last_review_at(),
            record.reviews(),
            record.is_consolidated(),
            memory.retention_semantic(record.key(), now)?,
        );
    }
    for record in memory.procedural_iter() {
        println!(
            "procedural key={} practices={} created={} last_practice={} strength={:.9} time_s={:.9}",
            hex(record.key().bytes()),
            record.practices(),
            record.created_at(),
            record.last_practice_at(),
            record.strength(),
            record.predicted_time_secs(),
        );
    }
    for record in memory.priming_iter() {
        println!(
            "priming key={} exposures={} created={} last_prime={} primed={}",
            hex(record.key().bytes()),
            record.exposures(),
            record.created_at(),
            record.last_prime_at(),
            record.is_primed(),
        );
    }
    for record in memory.conditioning_iter() {
        println!(
            "conditioning key={} strength={:.9} trials={} created={} last_trial={}",
            hex(record.key().bytes()),
            record.strength(),
            record.trials(),
            record.created_at(),
            record.last_trial_at(),
        );
    }
    println!("stats={:?}", memory.stats());
    Ok(())
}

fn read_only(command: &str, memory: &Memory, a: &[String], now: u64) -> Result<String> {
    match command {
        "retrieve" if a.len() == 2 => {
            let kind = branch(&a[0])?;
            let key = key(&a[1])?;
            let found = match kind {
                Kind::Episodic => memory.retrieve_episodic(&key, now)?,
                Kind::Semantic => memory.retrieve_semantic(&key, now)?,
            };
            match found {
                Some(r) => Ok(format!(
                    "found key={} value={} created={} reviews={} consolidated={} retention={:.9}",
                    hex(r.key().bytes()),
                    hex(r.value().bytes()),
                    r.created_at(),
                    r.reviews(),
                    r.is_consolidated(),
                    r.retention(now),
                )),
                None => Ok("absent".into()),
            }
        }
        "range" if (3..=4).contains(&a.len()) => {
            let kind = branch(&a[0])?;
            let start = optional_key(if a.len() == 4 { &a[1] } else { "-" })?;
            let end = optional_key(if a.len() == 4 { &a[2] } else { "-" })?;
            let limit = number(if a.len() == 4 { &a[3] } else { &a[1] })?;
            let records = match kind {
                Kind::Episodic => memory.episodic_range(start, end, limit),
                Kind::Semantic => memory.semantic_range(start, end, limit),
            };
            let mut out = String::new();
            for r in &records {
                out.push_str(&format!(
                    "{} key={} retention={:.9}\n",
                    if matches!(kind, Kind::Episodic) {
                        "episodic"
                    } else {
                        "semantic"
                    },
                    hex(r.key().bytes()),
                    r.retention(now),
                ));
            }
            out.push_str(&format!("count={}", records.len()));
            Ok(out)
        }
        "prefix" if a.len() == 3 => {
            let kind = branch(&a[0])?;
            let limit = number(&a[2])?;
            let records = match kind {
                Kind::Episodic => memory.episodic_prefix(a[1].as_bytes(), limit),
                Kind::Semantic => memory.semantic_prefix(a[1].as_bytes(), limit),
            };
            let mut out = String::new();
            for r in &records {
                out.push_str(&format!("key={}\n", hex(r.key().bytes())));
            }
            out.push_str(&format!("count={}", records.len()));
            Ok(out)
        }
        "latency" if a.len() == 2 => {
            let ms = memory.prime_latency(&key(&a[0])?, number(&a[1])?, now)?;
            Ok(format!("latency_ms={ms}"))
        }
        "strength" if a.len() == 1 => {
            let record = memory
                .procedural(&key(&a[0])?, now)?
                .ok_or(Error::NotFound)?;
            Ok(format!(
                "practices={} strength={:.9} predicted_time_s={:.9}",
                record.practices(),
                record.strength(),
                record.predicted_time_secs(),
            ))
        }
        "associative" if a.len() == 1 => {
            let record = memory
                .conditioning(&key(&a[0])?, now)?
                .ok_or(Error::NotFound)?;
            Ok(format!(
                "trials={} strength={:.9}",
                record.trials(),
                record.strength(),
            ))
        }
        _ => Err(Error::Invalid("wrong arguments; use --help")),
    }
}

fn mutate(command: &str, memory: &mut Memory, a: &[String], now: u64) -> Result<String> {
    match command {
        "store-episodic" if a.len() == 2 => {
            memory.store_episodic(key(&a[0])?, value(&a[1])?, now)?;
            Ok("stored".into())
        }
        "store-semantic" if a.len() == 2 => {
            memory.store_semantic(key(&a[0])?, value(&a[1])?, now)?;
            Ok("stored".into())
        }
        "review" if a.len() == 2 => {
            let kind = branch(&a[0])?;
            let k = key(&a[1])?;
            match kind {
                Kind::Episodic => memory.review_episodic(&k, now)?,
                Kind::Semantic => memory.review_semantic(&k, now)?,
            }
            let retention = match kind {
                Kind::Episodic => memory.retention_episodic(&k, now)?,
                Kind::Semantic => memory.retention_semantic(&k, now)?,
            };
            let record = match kind {
                Kind::Episodic => memory.retrieve_episodic(&k, now)?,
                Kind::Semantic => memory.retrieve_semantic(&k, now)?,
            }
            .ok_or(Error::NotFound)?;
            Ok(format!(
                "reviewed decay_exponent={:.9} retention={retention:.9}",
                record.decay_exponent()
            ))
        }
        "forget" if a.len() == 2 => {
            let removed = match branch(&a[0])? {
                Kind::Episodic => memory.forget_episodic(&key(&a[1])?, now)?,
                Kind::Semantic => memory.forget_semantic(&key(&a[1])?, now)?,
            };
            Ok(format!("removed={removed}"))
        }
        "consolidate" if a.len() == 1 => {
            let promoted = memory.consolidate(now, number(&a[0])?)?;
            Ok(format!("promoted={promoted}"))
        }
        "practice" if a.len() == 1 => {
            memory.practice(key(&a[0])?, now)?;
            Ok("practiced".into())
        }
        "expose" if a.len() == 1 => {
            memory.expose(key(&a[0])?, now)?;
            Ok("exposed".into())
        }
        "condition" if a.len() == 2 => {
            memory.condition(key(&a[0])?, lambda(&a[1])?, now)?;
            Ok("conditioned".into())
        }
        "clear" if a.is_empty() => {
            memory.clear(now)?;
            Ok("cleared".into())
        }
        _ => Err(Error::Invalid("wrong arguments; use --help")),
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("{HELP}");
        return Ok(());
    }
    if args.len() < 2 {
        return Err(Error::Invalid("missing command/path; use --help"));
    }
    let command = args[0].as_str();
    if command == "create" && args.len() == 2 {
        let s = Store::create(&args[1])?;
        println!("created generation={}", s.recovery().generation);
        return Ok(());
    }
    let mut s = Store::open(&args[1])?;
    if command == "verify" && args.len() == 2 {
        println!(
            "valid generation={} replayed={} degraded={} truncated_bytes={}",
            s.recovery().generation,
            s.recovery().replayed,
            s.recovery().degraded,
            s.recovery().truncated_bytes,
        );
        return Ok(());
    }
    if command == "checkpoint" && args.len() == 2 {
        let generation = s.recovery().generation;
        s.checkpoint()?;
        println!("checkpointed generation={}", s.recovery().generation);
        let _ = generation;
        return Ok(());
    }
    if args.len() < 3 {
        return Err(Error::Invalid("missing time"));
    }
    let now = if args[2] == "now" {
        unix_now()?
    } else {
        number(&args[2])?
    };
    if command == "inspect" {
        if args.len() != 3 {
            return Err(Error::Invalid("unexpected inspect argument"));
        }
        println!(
            "generation={} degraded={}",
            s.recovery().generation,
            s.recovery().degraded
        );
        return inspect(s.memory(), now);
    }
    let is_read_only = matches!(
        command,
        "retrieve" | "range" | "prefix" | "latency" | "strength" | "associative"
    );
    if is_read_only {
        let result = read_only(command, s.memory(), &args[3..], now)?;
        println!("{result}");
        return Ok(());
    }
    let result = s.transaction(|m| mutate(command, m, &args[3..], now))?;
    println!("{result} generation={}", s.recovery().generation);
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("ltm: {error}");
        std::process::exit(match error {
            Error::Corrupt(_) => 2,
            Error::Busy => 3,
            Error::Poisoned => 4,
            _ => 1,
        });
    }
}
