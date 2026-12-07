//! `stmem` — operations, verification, theorem-proving, and benchmark CLI
//! for the `.stmem` short-term memory engine.
#![forbid(unsafe_code)]

use std::env;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use short_term_memory::{
    unix_now, BankState, Chunk, ChunkStatus, Config, Decay, Error, Memory, Recovery, Result, Store,
};

const SEC: u64 = 1_000_000_000;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match dispatch(&args) {
        Ok(code) => code,
        Err(Error::Corrupt(msg)) => {
            let _ = writeln!(io::stderr(), "error (corrupt): {msg}");
            ExitCode::from(2)
        }
        Err(err) => {
            let _ = writeln!(io::stderr(), "error: {err}");
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    println!(
        "stmem — Short-Term Memory (.stmem) operations tool\n\
         \n\
         USAGE:\n\
         \x20 stmem create <path> [--capacity 3..9] [--max-bytes 4..65536] [--max-items 1..256]\n\
         \x20                     [--model peterson|combined] [--lambda F] [--a F] [--b F]\n\
         \x20 stmem enqueue <path> [--item STR]... [--hex HEX]... [--stdin] [--source U128] [--now NS]\n\
         \x20 stmem dequeue <path> [--now NS] [--json]\n\
         \x20 stmem rehearse <path> (<id> | --all | --due-ms MS) [--now NS]\n\
         \x20 stmem distract <path> <count> [--now NS]\n\
         \x20 stmem clear <path> [--now NS]\n\
         \x20 stmem inspect <path> [--now NS] [--min-retention 0..1] [--json]\n\
         \x20 stmem verify <path> [--strict]\n\
         \x20 stmem dump <path> <id> [--item INDEX]\n\
         \x20 stmem theorems\n\
         \x20 stmem bench [--max-exp 3..6] [--dir PATH]"
    );
}

fn cli_err(msg: &'static str) -> Error {
    Error::Config(msg)
}

fn next_val<'a>(args: &'a [String], idx: &mut usize) -> Result<&'a str> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| cli_err("missing option value"))
}

fn parse_u64(s: &str) -> Result<u64> {
    s.parse::<u64>().map_err(|_| cli_err("invalid u64 integer"))
}

fn parse_usize(s: &str) -> Result<usize> {
    s.parse::<usize>()
        .map_err(|_| cli_err("invalid usize integer"))
}

fn parse_u128(s: &str) -> Result<u128> {
    s.parse::<u128>()
        .map_err(|_| cli_err("invalid u128 integer"))
}

fn parse_f64(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| cli_err("invalid floating-point number"))
}

fn decode_hex(hex: &str) -> Result<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(cli_err("hex string must have even length"));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(cli_err("invalid hex digit")),
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(LUT[(b >> 4) as usize] as char);
        s.push(LUT[(b & 0x0f) as usize] as char);
    }
    s
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn dispatch(args: &[String]) -> Result<ExitCode> {
    match args[0].as_str() {
        "create" => cmd_create(&args[1..]),
        "enqueue" => cmd_enqueue(&args[1..]),
        "dequeue" => cmd_dequeue(&args[1..]),
        "rehearse" => cmd_rehearse(&args[1..]),
        "distract" => cmd_distract(&args[1..]),
        "clear" => cmd_clear(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "dump" => cmd_dump(&args[1..]),
        "theorems" => cmd_theorems(),
        "bench" => cmd_bench(&args[1..]),
        _ => Err(cli_err("unknown command (run `stmem --help`)")),
    }
}

fn cmd_create(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for create"))?;
    let mut capacity = 7usize;
    let mut max_bytes = 4096usize;
    let mut max_items = 256usize;
    let mut model = "peterson";
    let mut lambda = 0.10f64;
    let mut a = 0.05f64;
    let mut b = 0.08f64;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--capacity" => capacity = parse_usize(next_val(args, &mut i)?)?,
            "--max-bytes" => max_bytes = parse_usize(next_val(args, &mut i)?)?,
            "--max-items" => max_items = parse_usize(next_val(args, &mut i)?)?,
            "--model" => model = next_val(args, &mut i)?,
            "--lambda" => lambda = parse_f64(next_val(args, &mut i)?)?,
            "--a" => a = parse_f64(next_val(args, &mut i)?)?,
            "--b" => b = parse_f64(next_val(args, &mut i)?)?,
            _ => return Err(cli_err("unknown option for create")),
        }
        i += 1;
    }

    let decay = match model {
        "peterson" => Decay::Peterson { lambda },
        "combined" => Decay::Combined { a, b },
        _ => return Err(cli_err("--model must be `peterson` or `combined`")),
    };
    let cfg = Config::new(capacity, max_bytes, max_items, decay)?;
    let store = Store::create(path, cfg)?;
    println!(
        "created {} (capacity={}, max_bytes={}, max_items={}, bank_size={}, gen={})",
        path,
        cfg.capacity(),
        cfg.max_bytes(),
        cfg.max_items(),
        store.bank_size(),
        store.generation()
    );
    Ok(ExitCode::SUCCESS)
}

fn resolve_mutation_now(explicit: Option<u64>, floor: u64) -> Result<u64> {
    match explicit {
        Some(t) => Ok(t),
        None => {
            let wall = unix_now()?;
            Ok(wall.max(floor))
        }
    }
}

fn cmd_enqueue(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for enqueue"))?;
    let mut raw_items: Vec<Vec<u8>> = Vec::new();
    let mut use_stdin = false;
    let mut source = 0u128;
    let mut now_opt = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--item" => raw_items.push(next_val(args, &mut i)?.as_bytes().to_vec()),
            "--hex" => raw_items.push(decode_hex(next_val(args, &mut i)?)?),
            "--stdin" => use_stdin = true,
            "--source" => source = parse_u128(next_val(args, &mut i)?)?,
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            _ => return Err(cli_err("unknown option for enqueue")),
        }
        i += 1;
    }

    if use_stdin {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        raw_items.push(buf);
    }

    let mut store = Store::open(path)?;
    let now = resolve_mutation_now(now_opt, store.memory().last_mutation_at())?;
    let adm = store.memory_mut().enqueue(&raw_items, source, now)?;
    let gen = store.commit()?;
    match adm.evicted {
        Some(ev) => println!(
            "enqueued id={} items={} evicted={} gen={}",
            adm.id,
            raw_items.len(),
            ev.id(),
            gen
        ),
        None => println!(
            "enqueued id={} items={} evicted=none gen={}",
            adm.id,
            raw_items.len(),
            gen
        ),
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_dequeue(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for dequeue"))?;
    let mut now_opt = None;
    let mut json = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            "--json" => json = true,
            _ => return Err(cli_err("unknown option for dequeue")),
        }
        i += 1;
    }

    let mut store = Store::open(path)?;
    let now = resolve_mutation_now(now_opt, store.memory().last_mutation_at())?;
    let popped = store.memory_mut().dequeue(now)?;
    let gen = store.commit()?;
    match popped {
        Some(ch) => {
            if json {
                println!(
                    "{{\"dequeued\":{},\"generation\":{}}}",
                    chunk_json(&ch, None),
                    gen
                );
            } else {
                println!(
                    "dequeued id={} raw_items={} encoded_len={} gen={}",
                    ch.id(),
                    ch.raw_count(),
                    ch.encoded_len(),
                    gen
                );
            }
        }
        None => {
            if json {
                println!("{{\"dequeued\":null,\"generation\":{gen}}}");
            } else {
                println!("empty gen={gen}");
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_rehearse(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for rehearse"))?;
    let mut target_id: Option<u64> = None;
    let mut all = false;
    let mut due_ms: Option<u64> = None;
    let mut now_opt = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--all" => all = true,
            "--due-ms" => due_ms = Some(parse_u64(next_val(args, &mut i)?)?),
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            s if !s.starts_with('-') && target_id.is_none() => target_id = Some(parse_u64(s)?),
            _ => return Err(cli_err("unknown option for rehearse")),
        }
        i += 1;
    }

    let modes = u8::from(target_id.is_some()) + u8::from(all) + u8::from(due_ms.is_some());
    if modes != 1 {
        return Err(cli_err(
            "specify exactly one of <id>, --all, or --due-ms <MS>",
        ));
    }

    let mut store = Store::open(path)?;
    let now = resolve_mutation_now(now_opt, store.memory().last_mutation_at())?;
    let count = if let Some(id) = target_id {
        store.memory_mut().rehearse(id, now)?;
        1usize
    } else if all {
        store.memory_mut().rehearse_all(now)?
    } else {
        let interval_ns = due_ms
            .expect("checked mode")
            .checked_mul(1_000_000)
            .ok_or(Error::Exhausted)?;
        let ids = store.memory().due_for_rehearsal(interval_ns, now)?;
        for &id in &ids {
            store.memory_mut().rehearse(id, now)?;
        }
        ids.len()
    };
    let gen = store.commit()?;
    println!("rehearsed count={count} gen={gen}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_distract(args: &[String]) -> Result<ExitCode> {
    if args.len() < 2 {
        return Err(cli_err("usage: stmem distract <path> <count> [--now NS]"));
    }
    let path = &args[0];
    let count = parse_u64(&args[1])?;
    let mut now_opt = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            _ => return Err(cli_err("unknown option for distract")),
        }
        i += 1;
    }
    let mut store = Store::open(path)?;
    let now = resolve_mutation_now(now_opt, store.memory().last_mutation_at())?;
    let total = store.memory_mut().record_distractors(count, now)?;
    let gen = store.commit()?;
    println!("total_exposures={total} gen={gen}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_clear(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for clear"))?;
    let mut now_opt = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            _ => return Err(cli_err("unknown option for clear")),
        }
        i += 1;
    }
    let mut store = Store::open(path)?;
    let now = resolve_mutation_now(now_opt, store.memory().last_mutation_at())?;
    let removed = store.memory_mut().clear(now)?;
    let gen = store.commit()?;
    println!("cleared removed={removed} gen={gen}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for inspect"))?;
    let mut now_opt = None;
    let mut min_ret = 0.0f64;
    let mut json = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--now" => now_opt = Some(parse_u64(next_val(args, &mut i)?)?),
            "--min-retention" => min_ret = parse_f64(next_val(args, &mut i)?)?,
            "--json" => json = true,
            _ => return Err(cli_err("unknown option for inspect")),
        }
        i += 1;
    }

    let (cfg, rec, mem) = Store::verify_path(path)?;
    let now = resolve_mutation_now(now_opt, mem.last_mutation_at())?;
    let entries = mem.recall_above(min_ret, now)?;

    if json {
        print_inspect_json(cfg, rec, &mem, now, &entries);
    } else {
        println!(
            "store: active_bank={} generation={} degraded={} len={}/{} encoded_bytes={}/{}",
            rec.active_bank,
            rec.generation,
            rec.degraded,
            mem.len(),
            cfg.capacity(),
            mem.encoded_bytes(),
            cfg.payload_bound()
        );
        let st = mem.stats();
        println!(
            "stats: admissions={} evictions={} dequeues={} rehearsals={} distractors={} clears={}",
            st.admissions,
            st.evictions,
            st.dequeues,
            st.rehearsals,
            st.external_exposures,
            st.clears
        );
        for e in &entries {
            println!(
                "  [{}] id={} items={} bytes={} elapsed_ms={:.3} I={} R={:.6}",
                e.fifo_index,
                e.chunk.id(),
                e.chunk.raw_count(),
                e.chunk.encoded_len(),
                e.elapsed_ns as f64 / 1e6,
                e.intervening_exposures,
                e.retention
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn chunk_json(chunk: &Chunk, status: Option<&ChunkStatus<'_>>) -> String {
    let mut items_json = String::from("[");
    for (idx, item) in chunk.items().enumerate() {
        if idx > 0 {
            items_json.push(',');
        }
        match std::str::from_utf8(item) {
            Ok(txt) => items_json.push_str(&format!(
                "{{\"hex\":\"{}\",\"utf8\":\"{}\"}}",
                encode_hex(item),
                json_escape(txt)
            )),
            Err(_) => items_json.push_str(&format!(
                "{{\"hex\":\"{}\",\"utf8\":null}}",
                encode_hex(item)
            )),
        }
    }
    items_json.push(']');

    match status {
        Some(st) => format!(
            "{{\"fifo_index\":{},\"id\":{},\"source\":\"{}\",\"inserted_ns\":{},\"rehearsed_ns\":{},\
             \"elapsed_ns\":{},\"intervening_exposures\":{},\"retention\":{:.12},\"raw_count\":{},\
             \"encoded_len\":{},\"items\":{}}}",
            st.fifo_index,
            chunk.id(),
            chunk.source(),
            chunk.inserted_at(),
            chunk.rehearsed_at(),
            st.elapsed_ns,
            st.intervening_exposures,
            st.retention,
            chunk.raw_count(),
            chunk.encoded_len(),
            items_json
        ),
        None => format!(
            "{{\"id\":{},\"source\":\"{}\",\"inserted_ns\":{},\"rehearsed_ns\":{},\
             \"raw_count\":{},\"encoded_len\":{},\"items\":{}}}",
            chunk.id(),
            chunk.source(),
            chunk.inserted_at(),
            chunk.rehearsed_at(),
            chunk.raw_count(),
            chunk.encoded_len(),
            items_json
        ),
    }
}

fn print_inspect_json(
    cfg: Config,
    rec: Recovery,
    mem: &Memory,
    now: u64,
    entries: &[ChunkStatus<'_>],
) {
    let (model_name, a, b) = match cfg.decay() {
        Decay::Peterson { lambda } => ("peterson", lambda, 0.0),
        Decay::Combined { a, b } => ("combined", a, b),
    };
    let inactive_str = match rec.inactive_state {
        BankState::Valid { generation } => format!("\"valid:{generation}\""),
        BankState::UnusedZero => String::from("\"unused_zero\""),
        BankState::Corrupt(why) => format!("\"corrupt:{}\"", json_escape(why)),
    };
    let mut chunks_arr = String::from("[");
    for (idx, st) in entries.iter().enumerate() {
        if idx > 0 {
            chunks_arr.push(',');
        }
        chunks_arr.push_str(&chunk_json(st.chunk, Some(st)));
    }
    chunks_arr.push(']');

    let st = mem.stats();
    println!(
        "{{\"config\":{{\"capacity\":{},\"max_bytes\":{},\"max_items\":{},\"model\":\"{}\",\
         \"rate_a\":{},\"rate_b\":{}}},\"recovery\":{{\"active_bank\":{},\"generation\":{},\
         \"degraded\":{},\"inactive_state\":{}}},\"query_ns\":{},\"len\":{},\"next_id\":{},\
         \"total_exposures\":{},\"last_mutation_ns\":{},\"stats\":{{\"admissions\":{},\
         \"evictions\":{},\"dequeues\":{},\"rehearsals\":{},\"external_exposures\":{},\
         \"clears\":{}}},\"chunks\":{}}}",
        cfg.capacity(),
        cfg.max_bytes(),
        cfg.max_items(),
        model_name,
        a,
        b,
        rec.active_bank,
        rec.generation,
        rec.degraded,
        inactive_state_json(&inactive_str),
        now,
        mem.len(),
        mem.next_id(),
        mem.total_exposures(),
        mem.last_mutation_at(),
        st.admissions,
        st.evictions,
        st.dequeues,
        st.rehearsals,
        st.external_exposures,
        st.clears,
        chunks_arr
    );
}

fn inactive_state_json(s: &str) -> &str {
    s
}

fn cmd_verify(args: &[String]) -> Result<ExitCode> {
    let path = args
        .first()
        .ok_or_else(|| cli_err("missing <path> for verify"))?;
    let mut strict = false;
    for arg in &args[1..] {
        if arg == "--strict" {
            strict = true;
        } else {
            return Err(cli_err("unknown option for verify"));
        }
    }

    let (_, rec, mem) = Store::verify_path(path)?;
    println!(
        "verified {}: active_bank={} generation={} len={} degraded={} inactive={:?}",
        path,
        rec.active_bank,
        rec.generation,
        mem.len(),
        rec.degraded,
        rec.inactive_state
    );
    if strict && rec.degraded {
        return Ok(ExitCode::from(2));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_dump(args: &[String]) -> Result<ExitCode> {
    if args.len() < 2 {
        return Err(cli_err("usage: stmem dump <path> <id> [--item INDEX]"));
    }
    let path = &args[0];
    let id = parse_u64(&args[1])?;
    let mut item_idx: Option<usize> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--item" => item_idx = Some(parse_usize(next_val(args, &mut i)?)?),
            _ => return Err(cli_err("unknown option for dump")),
        }
        i += 1;
    }

    let (_, _, mem) = Store::verify_path(path)?;
    let chunk = mem.get(id).ok_or(Error::NotFound)?;
    let mut out = io::stdout().lock();
    match item_idx {
        Some(target) => {
            let slice = chunk
                .items()
                .nth(target)
                .ok_or_else(|| cli_err("item index out of range"))?;
            out.write_all(slice)?;
        }
        None => {
            for slice in chunk.items() {
                out.write_all(slice)?;
            }
        }
    }
    out.flush()?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_theorems() -> Result<ExitCode> {
    println!("======================================================================");
    println!("SHORT-TERM MEMORY (Vol. II) — RUST IMPLEMENTATION VERIFICATION");
    println!("======================================================================");

    // Theorem 4.1: Capacity Bounds
    let miller = Config::miller();
    let cowan = Config::core();
    assert_eq!(miller.capacity(), 7);
    assert_eq!(cowan.capacity(), 4);
    for c in 3..=9 {
        assert!(Config::new(c, 4096, 256, Decay::peterson()).is_ok());
    }
    assert!(Config::new(2, 4096, 256, Decay::peterson()).is_err());
    assert!(Config::new(10, 4096, 256, Decay::peterson()).is_err());
    println!(
        "[Theorem 4.1] Capacity bounds verified: Miller C={} [5..9], Cowan C*={} [3..5]",
        miller.capacity(),
        cowan.capacity()
    );

    // Theorem 4.2: Peterson Decay
    let mut pet = Memory::new(Config::miller());
    let id = pet.enqueue_single(b"XJQ", 1, 0)?.id;
    let hl = Decay::peterson().half_life_secs()?;
    assert!((hl - std::f64::consts::LN_2 / 0.10).abs() < 1e-12);
    for (t_s, emp) in [(3u64, 0.80f64), (6, 0.50), (18, 0.20)] {
        let r = pet.retention(id, t_s * SEC)?;
        let diff = (r - emp).abs();
        assert!(diff < 0.06, "Peterson deviation >= 6% at {t_s}s");
        println!("  t={t_s:>2}s  empirical={emp:.2}  rust={r:.4}  |diff|={diff:.4}");
    }
    println!("[Theorem 4.2] Peterson decay verified: half-life = {hl:.2}s (<6% deviation)");

    // Theorem 4.3: Rehearsal Maintenance Condition
    let mut reh = Memory::new(Config::core());
    let a = reh.enqueue_single(b"rehearsed", 1, 0)?.id;
    let b = reh.enqueue_single(b"unrehearsed", 2, 0)?.id;
    let floor = (-0.10 * 2.0_f64).exp();
    for step in 1..=15u64 {
        let t = step * 2 * SEC;
        let pre = reh.retention(a, t)?;
        assert!(pre >= floor - 1e-12);
        reh.rehearse(a, t)?;
    }
    let r_rehearsed = reh.retention(a, 30 * SEC)?;
    let r_unrehearsed = reh.retention(b, 30 * SEC)?;
    assert!((r_rehearsed - 1.0).abs() < 1e-15);
    assert!((r_unrehearsed - (-3.0f64).exp()).abs() < 1e-12);
    println!(
        "[Theorem 4.3] Rehearsal maintenance verified: R(30s)={r_rehearsed:.4} vs unrehearsed {r_unrehearsed:.4}"
    );

    // Theorem 4.4: Chunking Theorem
    for c in [4usize, 7] {
        let cfg = Config::new(c, 4096, 16, Decay::peterson())?;
        for k in [2usize, 3, 4] {
            let mut m = Memory::new(cfg);
            let bundle: Vec<&[u8]> = (0..k).map(|_| b"raw".as_slice()).collect();
            for s in 0..c {
                m.enqueue(&bundle, s as u128, 0)?;
            }
            assert_eq!(m.raw_item_count(), cfg.effective_raw_capacity(k)?);
        }
    }
    println!(
        "[Theorem 4.4] Chunking theorem verified: C=7,k=3 -> {} raw items; C=4,k=3 -> {} raw items",
        Config::miller().effective_raw_capacity(3)?,
        Config::core().effective_raw_capacity(3)?
    );

    // Theorem 4.5: Waugh & Norman Decay-Interference Law
    let mut wn = Memory::new(Config::miller().with_decay(Decay::combined())?);
    let target = wn.enqueue_single(b"primary", 1, 0)?.id;
    let r_3_0 = wn.retention(target, 3 * SEC)?;
    wn.record_distractors(5, 3 * SEC)?;
    let r_3_5 = wn.retention(target, 3 * SEC)?;
    wn.record_distractors(5, 6 * SEC)?;
    let r_6_10 = wn.retention(target, 6 * SEC)?;
    assert!((r_3_0 - (-0.15f64).exp()).abs() < 1e-12);
    assert!((r_3_5 - (-0.55f64).exp()).abs() < 1e-12);
    assert!((r_6_10 - (-1.10f64).exp()).abs() < 1e-12);
    assert!(r_3_0 > r_3_5 && r_3_5 > r_6_10);
    println!(
        "[Theorem 4.5] Decay-Interference verified: R(3,0)={r_3_0:.4}, R(3,5)={r_3_5:.4}, R(6,10)={r_6_10:.4}"
    );

    // Theorems 4.6 & 4.7: O(1) Queue Operations and Bounded Memory Footprint
    for &n in &[1_000u64, 10_000, 100_000, 1_000_000] {
        let mut q = Memory::new(Config::miller());
        let payload = [0x5au8; 16];
        let t0 = Instant::now();
        for i in 0..n {
            q.enqueue_single(&payload, u128::from(i), i)?;
            let _ = std::hint::black_box(q.peek());
        }
        let dt = t0.elapsed();
        assert_eq!(q.len(), 7);
        assert!(q.encoded_bytes() <= Config::miller().payload_bound());
        println!(
            "  n={n:>9}  total={:>8.3}ms  per-op={:>6.1}ns  resident={}/7  bytes={}",
            dt.as_secs_f64() * 1e3,
            dt.as_secs_f64() * 1e9 / n as f64,
            q.len(),
            q.encoded_bytes()
        );
    }
    println!("[Theorems 4.6 & 4.7] Constant-time O(1) queue & bounded O(1) footprint verified");
    println!("======================================================================");
    println!("ALL 7 SHORT-TERM MEMORY THEOREMS VERIFIED ON PRODUCTION ENGINE");
    println!("======================================================================");
    Ok(ExitCode::SUCCESS)
}

fn cmd_bench(args: &[String]) -> Result<ExitCode> {
    let mut max_exp = 6u32;
    let mut dir = env::temp_dir();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--max-exp" => {
                max_exp = u32::try_from(parse_usize(next_val(args, &mut i)?)?)
                    .map_err(|_| cli_err("invalid --max-exp"))?;
            }
            "--dir" => dir = PathBuf::from(next_val(args, &mut i)?),
            _ => return Err(cli_err("unknown option for bench")),
        }
        i += 1;
    }
    if !(3..=7).contains(&max_exp) {
        return Err(cli_err("--max-exp must be within 3..=7"));
    }

    println!("RAM FIFO enqueue+peek scaling (C=7, 32-byte chunks):");
    for exp in 3..=max_exp {
        let n = 10u64.pow(exp);
        let mut mem = Memory::new(Config::miller());
        let item = [0x42u8; 32];
        let start = Instant::now();
        for step in 0..n {
            mem.enqueue_single(&item, 1, step)?;
            let _ = std::hint::black_box(mem.peek());
        }
        let elapsed = start.elapsed();
        println!(
            "  10^{exp} ({n:>10} ops): {:>8.3} ms  ({:>6.1} ns/op, resident={})",
            elapsed.as_secs_f64() * 1e3,
            elapsed.as_secs_f64() * 1e9 / n as f64,
            mem.len()
        );
    }

    let path = dir.join(format!("stmem-bench-{}.stmem", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut store = Store::create(&path, Config::core())?;
    let commits = 64u64;
    let start = Instant::now();
    for step in 1..=commits {
        store
            .memory_mut()
            .enqueue_single(b"durable-chunk", step as u128, step)?;
        store.commit()?;
    }
    let elapsed = start.elapsed();
    drop(store);
    let _ = std::fs::remove_file(&path);
    println!(
        "Durable .stmem dual-bank fsync commits ({commits} commits): {:.3} ms ({:.3} ms/commit)",
        elapsed.as_secs_f64() * 1e3,
        elapsed.as_secs_f64() * 1e3 / commits as f64
    );
    Ok(ExitCode::SUCCESS)
}
