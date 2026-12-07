//! Crash, torn-write and corruption recovery.
//!
//! Invariants verified:
//! * recovery never panics, whatever the region bytes contain;
//! * a damaged slot is discarded — never served with wrong content;
//! * damage is contained to the damaged slot(s);
//! * a process killed abruptly loses no completed insertion.

#![cfg(unix)]

mod common;

use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use common::{Rng, TempDir};
use sensory_memory::persist::format::{Superblock, SLOT_HEADER_SIZE, SUPERBLOCK_SIZE};
use sensory_memory::{
    Durability, ManualClock, Modality, RecoveryPolicy, SensoryError, SensoryMemory, Stimulus, Timestamp, TraceId,
};

const T0: Timestamp = Timestamp::from_nanos(1_800_000_000_000_000_000);

fn payload_for(id: u64) -> Vec<u8> {
    let len = 16 + (id as usize * 37) % 300;
    (0..len).map(|i| (id as usize * 131 + i * 7) as u8).collect()
}

/// Fills all modalities; trace id k (1-based) goes to modality (k-1) % 3.
fn populate(path: &Path, n: u64) -> Arc<ManualClock> {
    let clock = Arc::new(ManualClock::new(T0));
    let mem = SensoryMemory::builder()
        .clock(clock.clone())
        .durability(Durability::Buffered)
        .open(path)
        .unwrap();
    for k in 1..=n {
        let m = Modality::ALL[((k - 1) % 3) as usize];
        let r = mem.register(m, &Stimulus::new(&payload_for(k)).channel(k as u32)).unwrap();
        assert_eq!(r.id.get(), k);
    }
    mem.close().unwrap();
    clock
}

fn superblock(path: &Path) -> Superblock {
    let bytes = std::fs::read(path).unwrap();
    Superblock::decode(&bytes[..SUPERBLOCK_SIZE]).unwrap()
}

/// Every served trace must carry exactly the payload written for its id.
fn assert_all_served_traces_authentic(mem: &SensoryMemory) -> usize {
    let snap = mem.snapshot();
    for m in Modality::ALL {
        for t in snap.modality(m) {
            let id = t.meta.id.get();
            assert_eq!(t.payload, payload_for(id), "trace {id} served with wrong payload");
            assert_eq!(t.meta.channel, id as u32);
            assert_eq!(Modality::ALL[((id - 1) % 3) as usize], m);
        }
    }
    snap.len()
}

fn reopen(path: &Path, clock: &Arc<ManualClock>) -> SensoryMemory {
    SensoryMemory::builder().clock(clock.clone()).open(path).unwrap()
}

#[test]
fn torn_payload_write_discards_only_that_slot() {
    let dir = TempDir::new("torn-payload");
    let path = dir.path().join("t.smem");
    let clock = populate(&path, 60);
    let sb = superblock(&path);
    let r = sb.region(Modality::Iconic);
    // Simulate a torn write: the tail of slot 3's payload never reached disk.
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0u8; 8], r.slot_offset(3) + SLOT_HEADER_SIZE as u64 + 8).unwrap();
    drop(f);

    let mem = reopen(&path, &clock);
    let rep = mem.recovery_report().unwrap();
    assert_eq!(rep.regions[Modality::Iconic.index()].corrupt, 1);
    assert_eq!(rep.loaded(), 22);
    assert_eq!(assert_all_served_traces_authentic(&mem), 22);
}

#[test]
fn torn_header_write_discards_only_that_slot() {
    let dir = TempDir::new("torn-header");
    let path = dir.path().join("h.smem");
    let clock = populate(&path, 60);
    let sb = superblock(&path);
    let r = sb.region(Modality::Echoic);
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    // Half a header written (new seq/onset, stale remainder).
    f.write_all_at(&[0xEE; 20], r.slot_offset(1)).unwrap();
    drop(f);
    let mem = reopen(&path, &clock);
    assert_eq!(mem.recovery_report().unwrap().regions[Modality::Echoic.index()].corrupt, 1);
    assert_eq!(assert_all_served_traces_authentic(&mem), 22);
}

#[test]
fn recovery_after_torn_newest_slot_resumes_correctly() {
    // Crash while overwriting the oldest slot: the new trace is lost, the
    // ring head lands right after the newest intact trace, and the next
    // insertion goes to the damaged slot.
    let dir = TempDir::new("torn-newest");
    let path = dir.path().join("n.smem");
    let clock = populate(&path, 3 * 5); // echoic holds ids 2,5,8,11,14 in slots 0..4
    let sb = superblock(&path);
    let r = sb.region(Modality::Echoic);
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0x55; 40], r.slot_offset(0)).unwrap(); // slot 0 torn
    drop(f);
    let mem = reopen(&path, &clock);
    let ids: Vec<u64> = mem.retrievable(Modality::Echoic).iter().map(|t| t.meta.id.get()).collect();
    assert_eq!(ids, vec![14, 11, 8, 5]);
    let reg = mem.register(Modality::Echoic, &Stimulus::new(b"next")).unwrap();
    assert!(reg.evicted.is_none(), "the damaged slot is reused first");
    assert_eq!(mem.get(Modality::Echoic, 0).unwrap().meta.id, reg.id);
}

#[test]
fn random_region_corruption_never_serves_wrong_data() {
    let dir = TempDir::new("fuzz");
    let base = dir.path().join("base.smem");
    let clock = populate(&base, 100);
    let pristine = std::fs::read(&base).unwrap();
    let mut rng = Rng::new(0xC0FFEE);
    for round in 0..300 {
        let mut bytes = pristine.clone();
        let flips = 1 + rng.below(16) as usize;
        for _ in 0..flips {
            let pos = SUPERBLOCK_SIZE + rng.below((bytes.len() - SUPERBLOCK_SIZE) as u64) as usize;
            bytes[pos] ^= 1 << rng.below(8);
        }
        let path = dir.path().join(format!("r{round}.smem"));
        std::fs::write(&path, &bytes).unwrap();
        let mem = reopen(&path, &clock);
        let rep = *mem.recovery_report().unwrap();
        let served = assert_all_served_traces_authentic(&mem);
        assert_eq!(served + rep.corrupt(), 23, "round {round}: lost more than the damaged slots");
        assert!(rep.corrupt() <= flips);
        // The system remains fully writable after recovery.
        mem.register(Modality::Iconic, &Stimulus::new(b"ok")).unwrap();
        drop(mem);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn superblock_damage_is_reported_not_panicked() {
    let dir = TempDir::new("sb");
    let path = dir.path().join("s.smem");
    populate(&path, 5);
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xFF], 70).unwrap();
    drop(f);
    assert!(matches!(SensoryMemory::builder().open(&path), Err(SensoryError::Corrupt(_))));
}

#[test]
fn truncation_loses_only_the_cut_tail() {
    let dir = TempDir::new("cut");
    let path = dir.path().join("c.smem");
    let clock = populate(&path, 60);
    let sb = superblock(&path);
    // Cut in the middle of the haptic region (the last region).
    let cut = sb.region(Modality::Haptic).slot_offset(3) + 10;
    OpenOptions::new().write(true).open(&path).unwrap().set_len(cut).unwrap();
    let mem = reopen(&path, &clock);
    let rep = *mem.recovery_report().unwrap();
    assert!(rep.repaired_truncation);
    assert_eq!(rep.regions[Modality::Iconic.index()].loaded, 12);
    assert_eq!(rep.regions[Modality::Echoic.index()].loaded, 5);
    // Slots 0-2 survive intact; slot 3 keeps 10 bytes of its header (corrupt);
    // slots 4-5 lie entirely beyond the cut (zero-filled, i.e. empty).
    let haptic = rep.regions[Modality::Haptic.index()];
    assert_eq!((haptic.loaded, haptic.corrupt, haptic.empty), (3, 1, 2));
    assert_all_served_traces_authentic(&mem);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), sb.file_size);
}

const CHILD_ENV: &str = "SMEM_CRASH_CHILD_PATH";
const CHILD_TRACES: u64 = 5_000;

/// Child half of `process_abort_loses_no_completed_insertion`; inert otherwise.
#[test]
fn crash_child_writer() {
    let Ok(path) = std::env::var(CHILD_ENV) else { return };
    let mem = SensoryMemory::builder()
        .clock(Arc::new(ManualClock::new(T0)))
        .durability(Durability::Buffered)
        .open(&path)
        .unwrap();
    for k in 1..=CHILD_TRACES {
        let m = Modality::ALL[((k - 1) % 3) as usize];
        mem.register(m, &Stimulus::new(&payload_for(k)).channel(k as u32)).unwrap();
    }
    // Die without flushing, closing, unlocking or running destructors.
    std::process::abort();
}

#[test]
fn process_abort_loses_no_completed_insertion() {
    let dir = TempDir::new("abort");
    let path = dir.path().join("crash.smem");
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["crash_child_writer", "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, &path)
        .status()
        .unwrap();
    assert!(!status.success(), "child must have aborted");

    // The lock died with the process; recovery sees every completed write.
    let clock = Arc::new(ManualClock::new(T0));
    let mem = SensoryMemory::builder()
        .clock(clock)
        .recovery(RecoveryPolicy::RealTime)
        .open(&path)
        .unwrap();
    let rep = *mem.recovery_report().unwrap();
    assert_eq!(rep.corrupt(), 0);
    assert_eq!(rep.loaded(), 23);
    assert_eq!(assert_all_served_traces_authentic(&mem), 23);
    // The newest trace of each modality is the last one the child wrote there.
    for (i, m) in Modality::ALL.iter().enumerate() {
        let newest = (1..=CHILD_TRACES).rev().find(|k| (k - 1) % 3 == i as u64).unwrap();
        assert_eq!(mem.get(*m, 0).unwrap().meta.id, TraceId::new(newest).unwrap());
    }
    assert_eq!(mem.stats().next_id, CHILD_TRACES + 1);
}
