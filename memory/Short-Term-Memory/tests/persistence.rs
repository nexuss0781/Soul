//! Persistence, crash recovery, hostile-input decoding, and locking tests for `.stmem`.

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use short_term_memory::{BankState, Config, Decay, Error, Store};

const SEC: u64 = 1_000_000_000;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

struct TempPath(PathBuf);

impl TempPath {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "stmem-test-{tag}-{}-{seq}.stmem",
            std::process::id()
        ));
        let _ = fs::remove_file(&p);
        Self(p)
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[test]
fn create_never_clobbers_and_roundtrips_complex_state() {
    let tmp = TempPath::new("roundtrip");
    let cfg = Config::new(4, 128, 8, Decay::combined()).unwrap();
    let expected_bank_size = 128 + 4 * (64 + 128) + 4;
    let expected_file_size = 64 + 2 * expected_bank_size;

    let mut store = Store::create(&tmp.0, cfg).unwrap();
    assert_eq!(store.bank_size(), expected_bank_size);
    assert_eq!(
        fs::metadata(&tmp.0).unwrap().len(),
        expected_file_size as u64
    );
    assert_eq!(store.generation(), 1);
    assert!(!store.recovery().degraded);
    assert_eq!(store.recovery().inactive_state, BankState::UnusedZero);

    // Second create on existing path fails without clobbering.
    assert!(matches!(Store::create(&tmp.0, cfg), Err(Error::Io(_))));

    // Wrap ring buffer, bind multiple items (including empty item), rehearse older entry
    // so exposure baselines are intentionally non-monotonic across FIFO order.
    for i in 1..=6u64 {
        let a = format!("chunk-{i}");
        store
            .memory_mut()
            .enqueue(&[a.as_bytes(), b""], u128::from(i) * 100, i * SEC)
            .unwrap();
    }
    // Resident IDs are [3, 4, 5, 6]. Rehearse 3 at 7s and record 2 distractors at 8s.
    store.memory_mut().rehearse(3, 7 * SEC).unwrap();
    store.memory_mut().record_distractors(2, 8 * SEC).unwrap();
    let expected_stats = store.memory().stats();
    let r3_at_10 = store.memory().retention(3, 10 * SEC).unwrap();
    let r4_at_10 = store.memory().retention(4, 10 * SEC).unwrap();

    assert_eq!(store.commit().unwrap(), 2);
    assert_eq!(store.active_bank(), 1);

    // Uncommitted RAM mutation must NOT survive drop/reopen.
    store
        .memory_mut()
        .enqueue_single(b"volatile", 999, 9 * SEC)
        .unwrap();
    drop(store);

    let reopened = Store::open(&tmp.0).unwrap();
    assert_eq!(reopened.generation(), 2);
    assert_eq!(reopened.active_bank(), 1);
    assert!(!reopened.recovery().degraded);
    assert_eq!(
        reopened.recovery().inactive_state,
        BankState::Valid { generation: 1 }
    );
    assert_eq!(reopened.memory().stats(), expected_stats);

    let ids: Vec<u64> = reopened.memory().iter().map(|c| c.id()).collect();
    assert_eq!(ids, vec![3, 4, 5, 6]);

    // Downtime is included: retention at 10s matches pre-close evaluation without refresh.
    assert!((reopened.memory().retention(3, 10 * SEC).unwrap() - r3_at_10).abs() < 1e-15);
    assert!((reopened.memory().retention(4, 10 * SEC).unwrap() - r4_at_10).abs() < 1e-15);
}

#[test]
fn dual_bank_torn_commits_fall_back_and_heal_on_next_commit() {
    let tmp = TempPath::new("torn");
    let cfg = Config::core();

    // Test 1: Torn first commit right after create (partial non-zero write to bank 1).
    let store = Store::create(&tmp.0, cfg).unwrap();
    let bank_size = store.bank_size();
    drop(store);

    {
        let mut raw = OpenOptions::new().write(true).open(&tmp.0).unwrap();
        raw.seek(SeekFrom::Start(64 + bank_size as u64)).unwrap();
        raw.write_all(b"STMBANK1\x02\x00").unwrap();
        raw.sync_all().unwrap();
    }

    let mut store = Store::open(&tmp.0).unwrap();
    assert_eq!(store.generation(), 1);
    assert_eq!(store.active_bank(), 0);
    assert!(store.recovery().degraded);
    assert!(matches!(
        store.recovery().inactive_state,
        BankState::Corrupt(_)
    ));

    // Commit gen 2 heals bank 1; commit gen 3 writes bank 0; commit gen 4 writes bank 1.
    store.memory_mut().enqueue_single(b"g2", 1, 10).unwrap();
    assert_eq!(store.commit().unwrap(), 2);
    assert!(!store.recovery().degraded);

    store.memory_mut().enqueue_single(b"g3", 2, 20).unwrap();
    assert_eq!(store.commit().unwrap(), 3);
    store.memory_mut().enqueue_single(b"g4", 3, 30).unwrap();
    assert_eq!(store.commit().unwrap(), 4);
    assert_eq!(store.active_bank(), 1);
    drop(store);

    // Corrupt bank 1 (gen 4) by flipping one payload bit -> must recover bank 0 (gen 3)!
    {
        let mut raw = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp.0)
            .unwrap();
        let pos = 64 + bank_size as u64 + 128 + 64;
        raw.seek(SeekFrom::Start(pos)).unwrap();
        let mut byte = [0u8; 1];
        raw.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x01;
        raw.seek(SeekFrom::Start(pos)).unwrap();
        raw.write_all(&byte).unwrap();
        raw.sync_all().unwrap();
    }

    let mut recovered = Store::open(&tmp.0).unwrap();
    assert_eq!(recovered.generation(), 3);
    assert_eq!(recovered.active_bank(), 0);
    assert!(recovered.recovery().degraded);
    assert_eq!(recovered.memory().len(), 2);

    // Next commit overwrites corrupt bank 1 with gen 4 cleanly.
    assert_eq!(recovered.commit().unwrap(), 4);
    drop(recovered);

    let (_, rec, mem) = Store::verify_path(&tmp.0).unwrap();
    assert_eq!(rec.generation, 4);
    assert!(!rec.degraded);
    assert_eq!(mem.len(), 2);
}

#[test]
fn exclusive_and_shared_locks_coordinate_access() {
    let tmp = TempPath::new("lock");
    let mut writer = Store::create(&tmp.0, Config::core()).unwrap();
    writer.memory_mut().enqueue_single(b"locked", 1, 1).unwrap();
    writer.commit().unwrap();

    // Second writer and shared verifier both see Busy while exclusive handle is alive.
    assert!(matches!(Store::open(&tmp.0), Err(Error::Busy)));
    assert!(matches!(Store::verify_path(&tmp.0), Err(Error::Busy)));

    drop(writer);

    // Lock released on drop: verify and open succeed.
    let (_, rec, _) = Store::verify_path(&tmp.0).unwrap();
    assert_eq!(rec.generation, 2);
    let reopened = Store::open(&tmp.0).unwrap();
    assert_eq!(reopened.generation(), 2);
}

#[test]
fn hostile_headers_sizes_and_forged_crc_banks_fail_closed() {
    let tmp = TempPath::new("hostile");
    let cfg = Config::new(3, 32, 4, Decay::peterson()).unwrap();
    let mut s = Store::create(&tmp.0, cfg).unwrap();
    s.memory_mut().enqueue_single(b"ok", 1, 100).unwrap();
    s.commit().unwrap();
    let bank_size = s.bank_size();
    drop(s);

    let baseline = fs::read(&tmp.0).unwrap();

    // 1. Trailing extra byte rejected.
    let mut extra = baseline.clone();
    extra.push(0);
    fs::write(&tmp.0, &extra).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 2. Truncated file rejected.
    fs::write(&tmp.0, &baseline[..50]).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 3. Header with recomputed CRC but nonzero reserved byte rejected.
    let mut bad_hdr = baseline.clone();
    bad_hdr[28] = 1;
    let hcrc = crc32_ieee(&bad_hdr[0..60]);
    bad_hdr[60..64].copy_from_slice(&hcrc.to_le_bytes());
    fs::write(&tmp.0, &bad_hdr).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 4. Header with recomputed CRC and negative-zero float rejected.
    let mut neg_zero = baseline.clone();
    neg_zero[32..40].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
    let hcrc = crc32_ieee(&neg_zero[0..60]);
    neg_zero[60..64].copy_from_slice(&hcrc.to_le_bytes());
    fs::write(&tmp.0, &neg_zero).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 5. Equal valid generations in Bank 0 and Bank 1 rejected as ambiguous.
    let mut dup_gen = baseline.clone();
    let b1 = dup_gen[64 + bank_size..64 + 2 * bank_size].to_vec();
    dup_gen[64..64 + bank_size].copy_from_slice(&b1);
    fs::write(&tmp.0, &dup_gen).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 6. Forged bank with valid recomputed CRC but nonzero trailing slot padding:
    // corrupt bank 0 too so recovery cannot fall back, proving forged bank 1 is rejected.
    let mut forged_pad = baseline.clone();
    forged_pad[64] ^= 0xff; // invalidate bank 0
    let b1_start = 64 + bank_size;
    // Slot 0 trailing byte (last byte of slot 0 payload padding) made nonzero:
    let slot0_last_pad = b1_start + 128 + (64 + 32) - 1;
    forged_pad[slot0_last_pad] = 0xaa;
    let b1_crc_pos = b1_start + bank_size - 4;
    let bcrc = crc32_ieee(&forged_pad[b1_start..b1_crc_pos]);
    forged_pad[b1_crc_pos..b1_start + bank_size].copy_from_slice(&bcrc.to_le_bytes());
    fs::write(&tmp.0, &forged_pad).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));

    // 7. Forged bank with valid recomputed CRC where slot baseline > total_exposures rejected.
    let mut forged_exp = baseline;
    forged_exp[64] ^= 0xff; // invalidate bank 0
    let slot0_baseline = b1_start + 128 + 24;
    forged_exp[slot0_baseline..slot0_baseline + 8].copy_from_slice(&999u64.to_le_bytes());
    let bcrc = crc32_ieee(&forged_exp[b1_start..b1_crc_pos]);
    forged_exp[b1_crc_pos..b1_start + bank_size].copy_from_slice(&bcrc.to_le_bytes());
    fs::write(&tmp.0, &forged_exp).unwrap();
    assert!(matches!(Store::open(&tmp.0), Err(Error::Corrupt(_))));
}
