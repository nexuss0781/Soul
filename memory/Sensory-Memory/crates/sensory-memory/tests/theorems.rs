//! Executable re-verification of every theorem of Vol. I §4 against the
//! public API, mirroring the repository-root `verification/verify_sensory.py` and its recorded
//! output `verification/sensory_output.txt`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use sensory_memory::{
    DecayLaw, ManualClock, Modality, ModalityParams, SensoryMemory, Stimulus, Timestamp, CANONICAL_TOTAL_CAPACITY,
};

const T0: Timestamp = Timestamp::from_nanos(1_000_000_000_000);

fn system() -> (SensoryMemory, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::new(T0));
    let mem = SensoryMemory::builder().clock(clock.clone()).in_memory().unwrap();
    (mem, clock)
}

fn at(secs: f64) -> Timestamp {
    T0.saturating_add(Duration::from_secs_f64(secs))
}

/// Theorem 4.1 — `A_m(t) = e^{-t/τ_m}` with τ = 0.25 / 1.50 / 0.80 s,
/// observed through stored traces (not just the formula).
#[test]
fn theorem_4_1_exponential_decay_law() {
    let (mem, _) = system();
    let expected: [(Modality, [f64; 6]); 3] = [
        (Modality::Iconic, [1.0000, 0.6703, 0.3679, 0.1353, 0.0183, 0.0003]),
        (Modality::Echoic, [1.0000, 0.9355, 0.8465, 0.7165, 0.5134, 0.2636]),
        (Modality::Haptic, [1.0000, 0.8825, 0.7316, 0.5353, 0.2865, 0.0821]),
    ];
    let times = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0];
    for (m, values) in expected {
        mem.register_at(m, &Stimulus::new(b"x"), T0).unwrap();
        let law = mem.law(m);
        assert_eq!(law.tau(), m.canonical_tau());
        for (t, e) in times.iter().zip(values) {
            assert!((law.activation(1.0, *t) - e).abs() < 5e-5);
            // Traces carry the same activation while retrievable.
            if let Some(tr) = mem.get_at(m, 0, at(*t)) {
                assert!((tr.activation - law.activation(1.0, *t)).abs() < 1e-9);
                assert!(tr.activation >= law.epsilon());
            } else {
                assert!(e < 0.01, "{m}: trace missing at t={t} while A={e} ≥ ε");
            }
        }
    }
}

/// Theorem 4.2 — half-life `τ ln 2`: 0.1733 / 1.0397 / 0.5545 s; `A(t½) = 0.5`.
#[test]
fn theorem_4_2_half_life() {
    let (mem, _) = system();
    for (m, hl) in [(Modality::Iconic, 0.1733), (Modality::Echoic, 1.0397), (Modality::Haptic, 0.5545)] {
        let law = mem.law(m);
        assert!((law.half_life() - hl).abs() < 5e-5);
        mem.register_at(m, &Stimulus::new(b"x"), T0).unwrap();
        let tr = mem.get_at(m, 0, at(law.half_life())).unwrap();
        assert!((tr.activation - 0.5).abs() < 1e-6, "{m}: A(t½) = {}", tr.activation);
    }
}

/// Theorem 4.3 — retrievable for exactly `T = -τ ln ε`: 1.1513 / 6.9078 / 3.6841 s.
#[test]
fn theorem_4_3_persistence_duration() {
    let (mem, _) = system();
    for (m, t_eps) in [(Modality::Iconic, 1.1513), (Modality::Echoic, 6.9078), (Modality::Haptic, 3.6841)] {
        let law = mem.law(m);
        assert!((law.persistence() - t_eps).abs() < 5e-5);
        let r = mem.register_at(m, &Stimulus::new(b"x"), T0).unwrap();
        assert_eq!(r.deadline.nanos_since(r.onset), law.persistence_ns());
        let just_before = T0.saturating_add_nanos(law.persistence_ns());
        let just_after = just_before.saturating_add_nanos(1);
        assert!(mem.get_at(m, 0, just_before).is_some(), "{m} must be retrievable at T(ε)");
        assert!(mem.get_at(m, 0, just_after).is_none(), "{m} must be gone after T(ε)");
    }
}

/// Theorem 4.4 — capacity bounds 12 / 5 / 6, total 23, enforced by the store.
#[test]
fn theorem_4_4_capacity_bounds() {
    let (mem, _) = system();
    let mut total = 0;
    for m in Modality::ALL {
        for i in 0..100u32 {
            mem.register_at(m, &Stimulus::new(&i.to_le_bytes()), T0).unwrap();
        }
        let n = mem.snapshot_at(T0).modality(m).len();
        assert_eq!(n, m.capacity_bound());
        total += n;
    }
    assert_eq!(total, CANONICAL_TOTAL_CAPACITY);
    assert_eq!(total, 23);
    // Exceeding the bound is rejected under the specification policy.
    let too_big = ModalityParams {
        capacity: 13,
        ..ModalityParams::canonical(Modality::Iconic)
    };
    assert!(SensoryMemory::builder().params(Modality::Iconic, too_big).in_memory().is_err());
}

/// Theorem 4.5 — insert / retrieve / evict are O(1): per-operation time does
/// not grow with the number of operations n ∈ {10³ … 10⁶}.
#[test]
fn theorem_4_5_constant_time_access() {
    let (mem, clock) = system();
    let payload = [7u8; 64];
    let mut per_op = Vec::new();
    for n in [1_000u32, 10_000, 100_000, 1_000_000] {
        let start = Instant::now();
        for i in 0..n {
            let m = Modality::ALL[(i % 3) as usize];
            mem.register(m, &Stimulus::new(&payload)).unwrap();
            assert!(mem.with_trace(m, 0, |v| v.payload.len()).is_some());
            if i % 1024 == 0 {
                clock.advance(Duration::from_micros(10));
            }
        }
        per_op.push(start.elapsed().as_nanos() as f64 / f64::from(n));
    }
    eprintln!("per-op ns for n=10^3..10^6: {per_op:?}");
    // Warm-up dominates n=10³; compare the large-n regime, which must be flat.
    // A linear-time structure would grow ~10× per step here.
    let (a, b) = (per_op[2], per_op[3]);
    assert!(b < a * 3.0, "per-op time grew from {a:.1} ns to {b:.1} ns");
}

/// Theorem 4.6 — expected retrievable items `R(t) = C·e^{-t/τ}`.
///
/// The proof treats each slot's activation as its retrieval probability and
/// sums over the `C` slots (linearity of expectation). We therefore verify
/// that the activation mass `Σ A_i(t)` of a full store observed through
/// snapshots equals `C·e^{-t/τ}`, and that the formula reproduces the
/// reference table of `verification/sensory_output.txt`.
#[test]
fn theorem_4_6_effective_retrievable_items() {
    let (mem, _) = system();
    let reference = [
        (Modality::Iconic, [12.00, 4.41, 1.62]),
        (Modality::Echoic, [5.00, 1.84, 0.68]),
        (Modality::Haptic, [6.00, 2.21, 0.81]),
    ];
    for (m, values) in reference {
        let law: DecayLaw = mem.law(m);
        let c = m.capacity_bound();
        for _ in 0..c {
            mem.register_at(m, &Stimulus::new(b"x"), T0).unwrap();
        }
        for (k, expect) in values.iter().enumerate() {
            let t = k as f64 * law.tau();
            let r = law.expected_retrievable(c, t);
            assert!((r - expect).abs() < 5e-3, "{m} R({t}) = {r}");
            let mass: f64 = mem.snapshot_at(at(t)).modality(m).iter().map(|tr| tr.activation).sum();
            assert!((mass - r).abs() < 1e-6, "{m}: Σ A_i = {mass}, R = {r}");
        }
    }
}

/// Theorem 4.7 — footprint is O(1): the arena never grows, occupancy is capped.
#[test]
fn theorem_4_7_bounded_footprint() {
    let (mem, _) = system();
    let before: Vec<usize> = Modality::ALL
        .iter()
        .map(|&m| mem.with_store(m, |s| s.footprint_bytes()))
        .collect();
    for n in [100u32, 1_000, 10_000, 100_000] {
        for i in 0..n {
            mem.register_at(Modality::Iconic, &Stimulus::new(&i.to_le_bytes()), T0).unwrap();
        }
        let s = mem.stats();
        assert_eq!(s.modality(Modality::Iconic).occupied, 12);
    }
    let after: Vec<usize> = Modality::ALL
        .iter()
        .map(|&m| mem.with_store(m, |s| s.footprint_bytes()))
        .collect();
    assert_eq!(before, after);
}
