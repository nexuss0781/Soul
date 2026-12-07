//! `smem bench`: throughput / latency / footprint across input lengths
//! n = 10³ … 10^max (Theorems 4.5 and 4.7, §5 complexity table).

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use sensory_memory::{Durability, Modality, SensoryMemory, Stimulus};

fn rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = s.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4096)
}

struct Row {
    n: u64,
    register_ns: f64,
    read_ns: f64,
    rss: Option<u64>,
    file: Option<u64>,
}

fn run_mode(mem: &SensoryMemory, payload: &[u8], max_exp: u32, file: Option<&Path>) -> Vec<Row> {
    let mut rows = Vec::new();
    for e in 3..=max_exp {
        let n = 10u64.pow(e);
        let start = Instant::now();
        for i in 0..n {
            mem.register(Modality::ALL[(i % 3) as usize], &Stimulus::new(payload))
                .expect("register");
        }
        let reg = start.elapsed().as_nanos() as f64 / n as f64;
        let start = Instant::now();
        for i in 0..n {
            std::hint::black_box(mem.with_trace(Modality::ALL[(i % 3) as usize], (i % 4) as usize, |v| v.payload.len()));
        }
        let read = start.elapsed().as_nanos() as f64 / n as f64;
        rows.push(Row {
            n,
            register_ns: reg,
            read_ns: read,
            rss: rss_bytes(),
            file: file.and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()),
        });
    }
    rows
}

fn render(title: &str, rows: &[Row], out: &mut String) {
    let _ = writeln!(out, "\n{title}");
    let _ = writeln!(
        out,
        "  {:>10}  {:>14}  {:>12}  {:>12}  {:>12}",
        "n", "register ns/op", "read ns/op", "RSS", "file size"
    );
    for r in rows {
        let _ = writeln!(
            out,
            "  {:>10}  {:>14.1}  {:>12.1}  {:>12}  {:>12}",
            r.n,
            r.register_ns,
            r.read_ns,
            r.rss.map_or("-".into(), crate::util::bytes),
            r.file.map_or("-".into(), crate::util::bytes),
        );
    }
    let tail: Vec<&Row> = rows.iter().filter(|r| r.n >= 10_000).collect();
    if tail.len() >= 2 {
        let lo = tail.iter().map(|r| r.register_ns).fold(f64::INFINITY, f64::min);
        let hi = tail.iter().map(|r| r.register_ns).fold(0.0, f64::max);
        let rss: Vec<u64> = tail.iter().filter_map(|r| r.rss).collect();
        let rss_growth = match (rss.first(), rss.last()) {
            (Some(a), Some(b)) => crate::util::bytes(b.saturating_sub(*a)),
            _ => "-".into(),
        };
        let _ = writeln!(
            out,
            "  per-op spread (n ≥ 10⁴): ×{:.2}   RSS growth 10⁴→10^max: {rss_growth}",
            hi / lo
        );
    }
}

pub fn run(max_exp: u32, payload_len: usize, dir: Option<&Path>, durability: Durability) -> Result<String, String> {
    let payload = vec![0x5Au8; payload_len];
    let mut out = String::new();
    let _ = writeln!(
        out,
        "sensory-memory {} benchmark — payload {payload_len} B, n = 10^3 … 10^{max_exp}, modalities round-robin",
        sensory_memory::VERSION
    );
    let max_payload = payload_len.max(64);
    let builder = || {
        let mut b = SensoryMemory::builder();
        for m in Modality::ALL {
            b = b.max_payload(m, max_payload);
        }
        b
    };
    let mem = builder().in_memory().map_err(|e| e.to_string())?;
    let rows = run_mode(&mem, &payload, max_exp, None);
    render("in-memory", &rows, &mut out);
    drop(mem);

    if let Some(dir) = dir {
        let path = dir.join(format!("bench-{}.smem", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mem = builder()
            .durability(durability)
            .open(&path)
            .map_err(|e| e.to_string())?;
        let rows = run_mode(&mem, &payload, max_exp, Some(&path));
        let st = mem.stats().file.unwrap_or_default();
        mem.close().map_err(|e| e.to_string())?;
        render(&format!("persistent ({durability:?}) — {}", path.display()), &rows, &mut out);
        let _ = writeln!(out, "  writes={} bytes_written={} syncs={}", st.writes, st.bytes_written, st.syncs);
        let _ = std::fs::remove_file(&path);
    }
    Ok(out)
}
