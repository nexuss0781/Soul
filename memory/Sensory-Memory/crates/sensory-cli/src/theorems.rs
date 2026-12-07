//! `smem theorems`: the verification protocol of Vol. I §6
//! (repository-root `verification/verify_sensory.py`) re-executed against the production
//! implementation. Values are observed through stored traces, not just the
//! closed-form formulas. Exit status is non-zero if any check fails.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sensory_memory::{
    Durability, ManualClock, Modality, SensoryMemory, Stimulus, Timestamp, CANONICAL_TOTAL_CAPACITY,
};

const T0: Timestamp = Timestamp::from_nanos(1_000_000_000_000);

struct Checks {
    out: String,
    failures: usize,
}

impl Checks {
    fn check(&mut self, ok: bool) -> &'static str {
        if !ok {
            self.failures += 1;
        }
        if ok {
            "✓"
        } else {
            "✗ FAILED"
        }
    }
}

macro_rules! line {
    ($c:expr, $($arg:tt)*) => { let _ = writeln!($c.out, $($arg)*); };
}

fn at(secs: f64) -> Timestamp {
    T0.saturating_add(Duration::from_secs_f64(secs))
}

pub fn run(file_check_dir: Option<&std::path::Path>) -> (String, bool) {
    let mut c = Checks {
        out: String::new(),
        failures: 0,
    };
    let rule = "=".repeat(70);
    line!(c, "{rule}");
    line!(c, "SENSORY MEMORY — VERIFICATION PROTOCOL (Rust production implementation)");
    line!(c, "sensory-memory {}", sensory_memory::VERSION);
    line!(c, "{rule}");

    let clock = Arc::new(ManualClock::new(T0));
    let mem = SensoryMemory::builder().clock(clock.clone()).in_memory().expect("canonical config");

    // S1 / Theorem 4.1
    line!(c, "\n[Theorem S1 / 4.1] Exponential decay — activation retention (observed on stored traces)");
    for m in Modality::ALL {
        mem.register_at(m, &Stimulus::new(b"probe"), T0).expect("register");
        let law = mem.law(m);
        for t in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0] {
            let formula = law.activation(1.0, t);
            let observed = mem.get_at(m, 0, at(t)).map(|tr| tr.activation);
            let ok = match observed {
                Some(a) => (a - formula).abs() < 1e-9,
                None => formula < law.epsilon(),
            };
            let shown = observed.map_or_else(|| format!("{formula:.4} (below ε, not retrievable)"), |a| format!("{a:.4}"));
            let mark = c.check(ok);
            line!(c, "  {:8} tau={:.2}s  t={t:.2}s  A(t)={shown}  {mark}", m.name(), law.tau());
        }
        line!(c, "");
    }

    line!(c, "[Theorem S1 corollary / 4.2] Half-life t_1/2 = tau * ln(2)");
    for m in Modality::ALL {
        let law = mem.law(m);
        let hl = law.half_life();
        let a = mem.get_at(m, 0, at(hl)).map_or(f64::NAN, |t| t.activation);
        let mark = c.check((a - 0.5).abs() < 1e-6);
        line!(c, "  {:8} half-life = {hl:.4}s  A(t_half)={a:.6}  {mark}", m.name());
    }

    line!(c, "\n[Theorem S1 corollary / 4.3] Persistence duration to epsilon=0.01");
    for m in Modality::ALL {
        let law = mem.law(m);
        let edge = T0.saturating_add_nanos(law.persistence_ns());
        let ok = mem.get_at(m, 0, edge).is_some() && mem.get_at(m, 0, edge.saturating_add_nanos(1)).is_none();
        let mark = c.check(ok);
        line!(c, "  {:8} t(eps=0.01) = {:.4}s  (retrievable at T, gone at T+1ns)  {mark}", m.name(), law.persistence());
    }

    // S2 / Theorem 4.4
    line!(c, "\n[Theorem S2 / 4.4] Capacity bounds (enforced by the stores)");
    for m in Modality::ALL {
        for i in 0..64u32 {
            mem.register_at(m, &Stimulus::new(&i.to_le_bytes()), T0).expect("register");
        }
        let held = mem.snapshot_at(T0).modality(m).len();
        let mark = c.check(held == m.capacity_bound());
        line!(c, "  C_{} <= {}  held after 64 inserts = {held}  {mark}", m.name(), m.capacity_bound());
    }

    // S3 / Theorem 4.5
    line!(c, "\n[Theorem S3 / 4.5] O(1) ring-buffer complexity — empirical timing (register + read)");
    let mut per_op = Vec::new();
    let payload = [0u8; 64];
    for n in [1_000u32, 10_000, 100_000, 1_000_000] {
        let start = Instant::now();
        for _ in 0..n {
            mem.register_at(Modality::Iconic, &Stimulus::new(&payload), T0).expect("register");
            std::hint::black_box(mem.with_trace(Modality::Iconic, 0, |v| v.payload.len()));
        }
        let dt = start.elapsed();
        let ns = dt.as_nanos() as f64 / f64::from(n);
        per_op.push(ns);
        line!(c, "  n={n:>9}  time={:.4}s  per-op={ns:.1}ns", dt.as_secs_f64());
    }
    let ok = per_op[3] < per_op[1] * 3.0 && per_op[3] < per_op[2] * 3.0;
    let mark = c.check(ok);
    line!(c, "  → Per-operation time is constant across n: O(1)  {mark}");

    // S4 / Theorem 4.7
    line!(c, "\n[Theorem S4 / 4.7] Bounded memory footprint");
    let fp0 = mem.with_store(Modality::Iconic, |s| s.footprint_bytes());
    for n in [100u32, 1_000, 10_000, 100_000] {
        let fresh = SensoryMemory::builder().clock(clock.clone()).in_memory().expect("config");
        for i in 0..n {
            fresh.register_at(Modality::Iconic, &Stimulus::new(&i.to_le_bytes()), T0).expect("register");
        }
        let held = fresh.stats().modality(Modality::Iconic).occupied;
        let fp = fresh.with_store(Modality::Iconic, |s| s.footprint_bytes());
        let mark = c.check(held == 12 && fp == fp0);
        line!(c, "  After {n:>7} pushes: stored items = {held} (cap=12), arena = {fp} bytes  {mark}");
    }
    if let Some(dir) = file_check_dir {
        let path = dir.join(format!("theorems-{}.smem", std::process::id()));
        let _ = std::fs::remove_file(&path);
        match SensoryMemory::builder().durability(Durability::Buffered).clock(clock.clone()).open(&path) {
            Ok(disk) => {
                let size0 = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                for i in 0..100_000u32 {
                    let m = Modality::ALL[(i % 3) as usize];
                    disk.register_at(m, &Stimulus::new(&i.to_le_bytes()), T0).expect("register");
                }
                let _ = disk.close();
                let size1 = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let mark = c.check(size0 == size1 && size0 > 0);
                line!(c, "  .smem file after 100,000 inserts: {size1} bytes (was {size0})  {mark}");
            }
            Err(e) => {
                let mark = c.check(false);
                line!(c, "  .smem file check could not run: {e}  {mark}");
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    // S5 / Definition 2.3
    line!(c, "\n[Theorem S5 / Def 2.3] Canonical form — total capacity");
    let total: usize = Modality::ALL.iter().map(|&m| mem.params(m).capacity).sum();
    let mark = c.check(total == CANONICAL_TOTAL_CAPACITY && total == 23);
    line!(c, "  C_total = {total} items across 3 modalities  {mark}");
    line!(c, "  Access complexity: O(1) per modality, O(1) total (independent per-modality locks)");

    // S6 / Theorem 4.6
    line!(c, "\n[Theorem S6 / 4.6] Effective retrievable items R(t) = C*exp(-t/tau)");
    let fresh = SensoryMemory::builder().clock(clock).in_memory().expect("config");
    for m in Modality::ALL {
        let law = fresh.law(m);
        let cap = m.capacity_bound();
        for _ in 0..cap {
            fresh.register_at(m, &Stimulus::new(b"x"), T0).expect("register");
        }
        for k in 0..3 {
            let t = f64::from(k) * law.tau();
            let r = law.expected_retrievable(cap, t);
            let mass: f64 = fresh.snapshot_at(at(t)).modality(m).iter().map(|tr| tr.activation).sum();
            let mark = c.check((mass - r).abs() < 1e-6);
            line!(c, "  {:8} t={t:.2}s  R(t)={r:.2} / {cap}  (observed Σ A_i = {mass:.2})  {mark}", m.name());
        }
    }

    line!(c, "\n{rule}");
    if c.failures == 0 {
        line!(c, "SENSORY MEMORY: ALL THEOREMS VERIFIED ✓");
    } else {
        line!(c, "SENSORY MEMORY: {} CHECK(S) FAILED ✗", c.failures);
    }
    line!(c, "{rule}");
    let ok = c.failures == 0;
    (c.out, ok)
}
