//! Rust integration tests for the C ABI surface (`short_term_memory_ffi`).
//!
//! These exercise the exact exported `extern "C"` functions a C caller would
//! invoke, validating argument handling, status codes and pointer safety.
//! The FFI crate denies `undocumented_unsafe_blocks`, so every `unsafe` block
//! below carries a `// SAFETY:` rationale directly above it.

use std::ffi::CString;
use std::path::PathBuf;

use short_term_memory_ffi::*;

fn temp_path(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("stm-ffi-{}-{}.stmem", std::process::id(), tag));
    let _ = std::fs::remove_file(&p);
    p
}

#[test]
fn status_messages_and_config_defaults() {
    // Every known status code maps to a non-empty, NUL-terminated message.
    for code in [
        STM_OK,
        STM_ERR_NULL,
        STM_ERR_CONFIG,
        STM_ERR_CHUNK,
        STM_ERR_CLOCK,
        STM_ERR_NOT_FOUND,
        STM_ERR_EXHAUSTED,
        STM_ERR_BUSY,
        STM_ERR_CORRUPT,
        STM_ERR_POISONED,
        STM_ERR_IO,
        STM_ERR_BUFFER_TOO_SMALL,
        STM_ERR_PANIC,
    ] {
        // SAFETY: `stm_status_message` returns a static, always-valid NUL-terminated string.
        let msg = unsafe { std::ffi::CStr::from_ptr(stm_status_message(code)) };
        assert!(
            !msg.to_str().unwrap().is_empty(),
            "status {code} has an empty message"
        );
    }

    let mut cfg = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `cfg` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_miller(cfg.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `cfg` was fully initialized by `stm_config_miller` above.
    let cfg = unsafe { cfg.assume_init() };
    assert_eq!(cfg.capacity, 7);
    assert_eq!(cfg.model, STM_MODEL_PETERSON);
    assert!(
        (cfg.rate_a - 0.10).abs() < 1e-12,
        "miller lambda must be 0.10"
    );
    assert!(
        cfg.rate_b.abs() < 1e-12,
        "miller has no interference coefficient"
    );

    // SAFETY: a null out-pointer must be rejected, not dereferenced.
    let r = unsafe { stm_config_core(std::ptr::null_mut()) };
    assert_eq!(r, STM_ERR_NULL);

    let mut core = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `core` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_core(core.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `core` was fully initialized by `stm_config_core` above.
    let core = unsafe { core.assume_init() };
    assert_eq!(core.capacity, 4);
}

#[test]
fn memory_lifecycle_enqueue_peek_rehearse_stats() {
    let mut cfg = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `cfg` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_core(cfg.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `cfg` was fully initialized by `stm_config_core` above.
    let cfg = unsafe { cfg.assume_init() };

    let mut mem: *mut stm_memory_t = std::ptr::null_mut();
    // SAFETY: `cfg` and `&mut mem` are valid non-null out-pointers.
    let r = unsafe { stm_memory_new(&cfg, &mut mem) };
    assert_eq!(r, STM_OK);
    assert!(!mem.is_null());

    // SAFETY: null config / null out-pointer must be rejected without dereference.
    let r = unsafe { stm_memory_new(std::ptr::null(), &mut mem) };
    assert_eq!(r, STM_ERR_NULL);
    // SAFETY: null out-pointer must be rejected without dereference.
    let r = unsafe { stm_memory_new(&cfg, std::ptr::null_mut()) };
    assert_eq!(r, STM_ERR_NULL);

    // Enqueue a single raw item with a two-byte payload.
    let payload = [0x41u8, 0x42u8];
    let slice = stm_slice_t {
        ptr: payload.as_ptr(),
        len: payload.len(),
    };
    let mut id: u64 = 0;
    let mut evicted: u64 = 0;
    // SAFETY: `mem` is non-null (checked), `slice` points to 2 valid bytes, out-ptrs valid.
    let r = unsafe { stm_memory_enqueue(mem, &slice, 1, 7, 0, 100, &mut id, &mut evicted) };
    assert_eq!(r, STM_OK);
    assert_eq!(id, 1);
    assert_eq!(evicted, 0);

    // Peek newest chunk info.
    let mut info = stm_chunk_info_t::default();
    // SAFETY: `mem` is non-null; `info` is a valid writable out-struct.
    let r = unsafe { stm_memory_peek(mem, 100, &mut info) };
    assert_eq!(r, STM_OK);
    assert_eq!(info.id, 1);
    assert_eq!(info.raw_count, 1);
    assert_eq!(info.source_lo, 7);

    // Rehearse resets the activation clock (retention returns to ~1.0).
    // SAFETY: `mem` is non-null and `id` is a valid resident id.
    let r = unsafe { stm_memory_rehearse(mem, id, 1_000) };
    assert_eq!(r, STM_OK);
    let mut after = stm_chunk_info_t::default();
    // SAFETY: `mem` is non-null; `after` is a valid writable out-struct.
    let r = unsafe { stm_memory_inspect(mem, id, 1_000, &mut after) };
    assert_eq!(r, STM_OK);
    assert!(
        (after.retention - 1.0).abs() < 1e-9,
        "retention after rehearse should be ~1.0, got {}",
        after.retention
    );

    // Stats reflect the admission and rehearsal.
    let mut stats = stm_stats_t::default();
    // SAFETY: `mem` is non-null; `stats` is a valid writable out-struct.
    let r = unsafe { stm_memory_stats(mem, &mut stats) };
    assert_eq!(r, STM_OK);
    assert_eq!(stats.admissions, 1);
    assert_eq!(stats.rehearsals, 1);
    assert_eq!(stats.len, 1);

    // Read the bound item back.
    let mut buf = [0u8; 8];
    let mut out_len: usize = 0;
    // SAFETY: `mem` non-null; `buf` is 8 bytes; `out_len` is a valid writable usize.
    let r = unsafe { stm_memory_read_item(mem, id, 0, buf.as_mut_ptr(), buf.len(), &mut out_len) };
    assert_eq!(r, STM_OK);
    assert_eq!(out_len, 2);
    assert_eq!(&buf[..2], &payload);

    // SAFETY: `mem` is a live pointer from `stm_memory_new`; freeing it is the caller's duty.
    unsafe { stm_memory_free(mem) };
}

#[test]
fn enqueue_validation_and_dequeue() {
    let mut cfg = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `cfg` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_core(cfg.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `cfg` was fully initialized by `stm_config_core` above.
    let cfg = unsafe { cfg.assume_init() };
    let mut mem: *mut stm_memory_t = std::ptr::null_mut();
    // SAFETY: `cfg` and `&mut mem` are valid non-null out-pointers.
    let r = unsafe { stm_memory_new(&cfg, &mut mem) };
    assert_eq!(r, STM_OK);

    let dummy = [0u8; 1];
    let slice = stm_slice_t {
        ptr: dummy.as_ptr(),
        len: 1,
    };
    let mut id = 0u64;

    // Zero item_count is a chunk violation.
    // SAFETY: `mem` non-null; `slice` valid for 1 item; out-ptrs valid.
    let r = unsafe { stm_memory_enqueue(mem, &slice, 0, 0, 0, 0, &mut id, std::ptr::null_mut()) };
    assert_eq!(r, STM_ERR_CHUNK);
    // Null items pointer with non-zero count.
    // SAFETY: `mem` non-null; null items rejected; out-ptrs valid.
    let r = unsafe {
        stm_memory_enqueue(
            mem,
            std::ptr::null(),
            1,
            0,
            0,
            0,
            &mut id,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(r, STM_ERR_NULL);
    // Dequeue from an empty queue.
    let mut info = stm_chunk_info_t::default();
    // SAFETY: `mem` non-null; `info` is a valid writable out-struct.
    let r = unsafe { stm_memory_dequeue(mem, 0, &mut info) };
    assert_eq!(r, STM_ERR_NOT_FOUND);

    // SAFETY: `mem` non-null; `slice` valid; out-pointer valid.
    let r = unsafe { stm_memory_enqueue(mem, &slice, 1, 0, 0, 0, &mut id, std::ptr::null_mut()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `mem` non-null; `info` is a valid writable out-struct.
    let r = unsafe { stm_memory_dequeue(mem, 0, &mut info) };
    assert_eq!(r, STM_OK);
    assert_eq!(info.id, id);

    // SAFETY: `mem` is a live pointer from `stm_memory_new`.
    unsafe { stm_memory_free(mem) };
}

#[test]
fn store_create_open_commit_recovery_roundtrip() {
    let path = temp_path("store");
    let cpath = CString::new(path.to_str().unwrap()).unwrap();

    let mut cfg = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `cfg` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_miller(cfg.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `cfg` was fully initialized by `stm_config_miller` above.
    let cfg = unsafe { cfg.assume_init() };

    let mut store: *mut stm_store_t = std::ptr::null_mut();
    // SAFETY: `cpath` is a valid NUL-terminated string; `cfg` and `&mut store` valid.
    let r = unsafe { stm_store_create(cpath.as_ptr(), &cfg, &mut store) };
    assert_eq!(r, STM_OK);
    assert!(!store.is_null());

    // SAFETY: a null path must be rejected, not dereferenced.
    let r = unsafe { stm_store_create(std::ptr::null(), &cfg, &mut store) };
    assert_eq!(r, STM_ERR_NULL);

    // SAFETY: `store` is non-null; returned pointer aliases its internals until next store call.
    let mem = unsafe { stm_store_memory_mut(store) };
    assert!(!mem.is_null());
    let payload = [0x10u8, 0x20u8, 0x30u8];
    let slice = stm_slice_t {
        ptr: payload.as_ptr(),
        len: payload.len(),
    };
    let mut id = 0u64;
    // SAFETY: `mem` non-null; `slice` valid; out-pointer valid.
    let r = unsafe { stm_memory_enqueue(mem, &slice, 1, 1, 0, 0, &mut id, std::ptr::null_mut()) };
    assert_eq!(r, STM_OK);

    let mut gen = 0u64;
    // SAFETY: `store` is non-null; `&mut gen` is a valid writable out-pointer.
    let r = unsafe { stm_store_commit(store, &mut gen) };
    assert_eq!(r, STM_OK);
    assert_eq!(gen, 2);

    let mut rec = stm_recovery_t::default();
    // SAFETY: `store` non-null; `rec` is a valid writable out-struct.
    let r = unsafe { stm_store_recovery(store, &mut rec) };
    assert_eq!(r, STM_OK);
    assert_eq!(rec.generation, 2);
    assert_eq!(rec.degraded, 0);

    // SAFETY: `store` is a live pointer from `stm_store_create`; releasing the lock is safe.
    unsafe { stm_store_close(store) };

    // Reopen: recovery should report generation 2.
    let mut reopened: *mut stm_store_t = std::ptr::null_mut();
    // SAFETY: `cpath` is a valid NUL-terminated string; `&mut reopened` is a valid out-pointer.
    let r = unsafe { stm_store_open(cpath.as_ptr(), &mut reopened) };
    assert_eq!(r, STM_OK);
    let mut rec2 = stm_recovery_t::default();
    // SAFETY: `reopened` non-null; `rec2` is a valid writable out-struct.
    let r = unsafe { stm_store_recovery(reopened, &mut rec2) };
    assert_eq!(r, STM_OK);
    assert_eq!(rec2.generation, 2);
    // SAFETY: `reopened` is a live pointer from `stm_store_open`.
    let m2 = unsafe { stm_store_memory_mut(reopened) };
    let mut info = stm_chunk_info_t::default();
    // SAFETY: `m2` non-null; `info` is a valid writable out-struct.
    let r = unsafe { stm_memory_inspect(m2, id, 0, &mut info) };
    assert_eq!(r, STM_OK);
    assert_eq!(info.id, id);

    // SAFETY: `reopened` is a live pointer from `stm_store_open`.
    unsafe { stm_store_close(reopened) };
    let _ = std::fs::remove_file(&path);
}

#[test]
fn store_open_busy_while_held() {
    let path = temp_path("busy");
    let cpath = CString::new(path.to_str().unwrap()).unwrap();
    let mut cfg = std::mem::MaybeUninit::<stm_config_t>::uninit();
    // SAFETY: `cfg` is a valid writable `stm_config_t` out-pointer (non-null).
    let r = unsafe { stm_config_core(cfg.as_mut_ptr()) };
    assert_eq!(r, STM_OK);
    // SAFETY: `cfg` was fully initialized by `stm_config_core` above.
    let cfg = unsafe { cfg.assume_init() };
    let mut store: *mut stm_store_t = std::ptr::null_mut();
    // SAFETY: `cpath` valid NUL string; `cfg` and `&mut store` valid.
    let r = unsafe { stm_store_create(cpath.as_ptr(), &cfg, &mut store) };
    assert_eq!(r, STM_OK);

    // A second open on the same path must be rejected as Busy while the lock is held.
    let mut other: *mut stm_store_t = std::ptr::null_mut();
    // SAFETY: `cpath` valid NUL string; `&mut other` is a valid out-pointer.
    let r = unsafe { stm_store_open(cpath.as_ptr(), &mut other) };
    assert_eq!(r, STM_ERR_BUSY);

    // SAFETY: `store` is a live pointer from `stm_store_create`.
    unsafe { stm_store_close(store) };
    let _ = std::fs::remove_file(&path);
}
