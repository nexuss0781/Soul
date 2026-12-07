//! Stable C ABI surface for [`short_term_memory`].
//!
//! All exported functions catch Rust panics at the FFI boundary and return
//! explicit integer status codes (`STM_OK == 0`).

use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use short_term_memory::{unix_now, Chunk, ChunkStatus, Config, Decay, Error, Memory, Store};

/// Operation succeeded.
pub const STM_OK: i32 = 0;
/// Unexpected null pointer argument.
pub const STM_ERR_NULL: i32 = 1;
/// Invalid configuration or argument range.
pub const STM_ERR_CONFIG: i32 = 2;
/// Chunk item count or encoded size violated bounds.
pub const STM_ERR_CHUNK: i32 = 3;
/// Timestamp regressed behind last accepted mutation.
pub const STM_ERR_CLOCK: i32 = 4;
/// Requested chunk ID or item index does not exist.
pub const STM_ERR_NOT_FOUND: i32 = 5;
/// Semantic counter (`id`, `exposures`, or `generation`) exhausted.
pub const STM_ERR_EXHAUSTED: i32 = 6;
/// Store file is locked by another handle.
pub const STM_ERR_BUSY: i32 = 7;
/// Store file failed checksum or structural invariant checks.
pub const STM_ERR_CORRUPT: i32 = 8;
/// Prior commit failed; close and reopen store before committing again.
pub const STM_ERR_POISONED: i32 = 9;
/// Operating-system I/O or UTF-8 path error.
pub const STM_ERR_IO: i32 = 10;
/// Caller-provided output buffer is smaller than the raw item length.
pub const STM_ERR_BUFFER_TOO_SMALL: i32 = 11;
/// Caught unexpected internal panic across FFI boundary.
pub const STM_ERR_PANIC: i32 = 255;

/// Decay model selector for `stm_config_t::model`: Peterson (`R = exp(-rate_a * t)`).
pub const STM_MODEL_PETERSON: u32 = 0;
/// Decay model selector for `stm_config_t::model`: Combined (`R = exp(-rate_a * t - rate_b * I)`).
pub const STM_MODEL_COMBINED: u32 = 1;

/// C-compatible short-term memory configuration.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct stm_config_t {
    /// Queue capacity (`3..=9`).
    pub capacity: u32,
    /// Maximum encoded chunk bytes including 4-byte prefixes (`4..=65536`).
    pub max_bytes: u32,
    /// Maximum raw items per chunk (`1..=256`).
    pub max_items: u32,
    /// `STM_MODEL_PETERSON` (`0`) or `STM_MODEL_COMBINED` (`1`).
    pub model: u32,
    /// Temporal decay rate (`s^-1`).
    pub rate_a: f64,
    /// Interference coefficient per exposure (ignored / must be `0.0` for Peterson).
    pub rate_b: f64,
}

/// Borrowed raw byte slice passed from C when binding items into a chunk.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct stm_slice_t {
    /// Pointer to `len` bytes (may be null only when `len == 0`).
    pub ptr: *const u8,
    /// Byte length of this raw item.
    pub len: usize,
}

/// Metadata and retention snapshot for a single chunk.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct stm_chunk_info_t {
    /// Stable nonzero chunk ID.
    pub id: u64,
    /// Insertion timestamp in nanoseconds.
    pub inserted_ns: u64,
    /// Latest activation timestamp in nanoseconds.
    pub rehearsed_ns: u64,
    /// Intervening exposures since latest activation.
    pub intervening_exposures: u64,
    /// Lower 64 bits of the 128-bit caller provenance token.
    pub source_lo: u64,
    /// Upper 64 bits of the 128-bit caller provenance token.
    pub source_hi: u64,
    /// Number of bound raw items (`k >= 1`).
    pub raw_count: u32,
    /// Encoded payload byte length.
    pub encoded_len: u32,
    /// Deterministic retention score in `[0.0, 1.0]`.
    pub retention: f64,
}

/// Store-level telemetry counters and monotonic clocks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct stm_stats_t {
    /// Total accepted chunks.
    pub admissions: u64,
    /// Full-queue FIFO displacements.
    pub evictions: u64,
    /// Explicit dequeues of non-empty head.
    pub dequeues: u64,
    /// Individual chunk rehearsal resets.
    pub rehearsals: u64,
    /// External distractor exposures.
    pub external_exposures: u64,
    /// Explicit clears.
    pub clears: u64,
    /// Current resident chunk count.
    pub len: u64,
    /// Next monotonic ID.
    pub next_id: u64,
    /// Cumulative exposure counter.
    pub total_exposures: u64,
    /// Latest mutation timestamp in nanoseconds.
    pub last_mutation_ns: u64,
}

/// Persistent `.stmem` recovery status.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct stm_recovery_t {
    /// Active durable commit generation (`>= 1`).
    pub generation: u64,
    /// Selected bank (`0` or `1`).
    pub active_bank: u8,
    /// Nonzero (`1`) if the inactive bank was corrupt or torn on recovery.
    pub degraded: u8,
}

/// Opaque in-RAM short-term memory handle.
#[allow(non_camel_case_types)]
#[repr(transparent)]
pub struct stm_memory_t(Memory);

/// Opaque persistent `.stmem` handle.
#[allow(non_camel_case_types)]
pub struct stm_store_t(Store);

fn map_error(err: Error) -> i32 {
    match err {
        Error::Config(_) => STM_ERR_CONFIG,
        Error::Chunk(_) => STM_ERR_CHUNK,
        Error::ClockRegression => STM_ERR_CLOCK,
        Error::NotFound => STM_ERR_NOT_FOUND,
        Error::Exhausted => STM_ERR_EXHAUSTED,
        Error::Busy => STM_ERR_BUSY,
        Error::Corrupt(_) => STM_ERR_CORRUPT,
        Error::Poisoned => STM_ERR_POISONED,
        Error::Io(_) => STM_ERR_IO,
    }
}

fn ffi_guard<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(STM_ERR_PANIC)
}

fn parse_config(raw: &stm_config_t) -> Result<Config, i32> {
    let decay = match raw.model {
        STM_MODEL_PETERSON => {
            if raw.rate_b != 0.0 {
                return Err(STM_ERR_CONFIG);
            }
            Decay::Peterson { lambda: raw.rate_a }
        }
        STM_MODEL_COMBINED => Decay::Combined {
            a: raw.rate_a,
            b: raw.rate_b,
        },
        _ => return Err(STM_ERR_CONFIG),
    };
    Config::new(
        raw.capacity as usize,
        raw.max_bytes as usize,
        raw.max_items as usize,
        decay,
    )
    .map_err(map_error)
}

fn fill_chunk_info(chunk: &Chunk, status: Option<&ChunkStatus<'_>>) -> stm_chunk_info_t {
    let src = chunk.source();
    stm_chunk_info_t {
        id: chunk.id(),
        inserted_ns: chunk.inserted_at(),
        rehearsed_ns: chunk.rehearsed_at(),
        intervening_exposures: status.map_or(0, |s| s.intervening_exposures),
        source_lo: src as u64,
        source_hi: (src >> 64) as u64,
        raw_count: chunk.raw_count() as u32,
        encoded_len: chunk.encoded_len() as u32,
        retention: status.map_or(1.0, |s| s.retention),
    }
}

/// Return a static NUL-terminated ASCII description for any status code.
#[no_mangle]
pub extern "C" fn stm_status_message(status: i32) -> *const c_char {
    let bytes: &'static [u8] = match status {
        STM_OK => b"ok\0",
        STM_ERR_NULL => b"null pointer argument\0",
        STM_ERR_CONFIG => b"invalid configuration\0",
        STM_ERR_CHUNK => b"chunk bound violation\0",
        STM_ERR_CLOCK => b"clock regression\0",
        STM_ERR_NOT_FOUND => b"not found\0",
        STM_ERR_EXHAUSTED => b"counter exhausted\0",
        STM_ERR_BUSY => b"store exclusively locked\0",
        STM_ERR_CORRUPT => b"corrupt store\0",
        STM_ERR_POISONED => b"uncertain commit poisoned store\0",
        STM_ERR_IO => b"I/O failure\0",
        STM_ERR_BUFFER_TOO_SMALL => b"output buffer too small\0",
        STM_ERR_PANIC => b"caught internal panic\0",
        _ => b"unknown status code\0",
    };
    bytes.as_ptr().cast::<c_char>()
}

/// Populate `*out` with canonical Miller (`C = 7`, Peterson `0.10`) defaults.
///
/// # Safety
/// `out` must be null or point to a valid writable `stm_config_t`.
#[no_mangle]
pub unsafe extern "C" fn stm_config_miller(out: *mut stm_config_t) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: checked non-null; caller guarantees valid writable `stm_config_t`.
        unsafe {
            *out = stm_config_t {
                capacity: 7,
                max_bytes: 4096,
                max_items: 256,
                model: STM_MODEL_PETERSON,
                rate_a: 0.10,
                rate_b: 0.0,
            };
        }
        STM_OK
    })
}

/// Populate `*out` with canonical Cowan (`C* = 4`, Peterson `0.10`) defaults.
///
/// # Safety
/// `out` must be null or point to a valid writable `stm_config_t`.
#[no_mangle]
pub unsafe extern "C" fn stm_config_core(out: *mut stm_config_t) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: checked non-null; caller guarantees valid writable `stm_config_t`.
        unsafe {
            *out = stm_config_t {
                capacity: 4,
                max_bytes: 4096,
                max_items: 256,
                model: STM_MODEL_PETERSON,
                rate_a: 0.10,
                rate_b: 0.0,
            };
        }
        STM_OK
    })
}

/// Write current Unix epoch nanoseconds into `*out_ns`.
///
/// # Safety
/// `out_ns` must be null or point to a valid writable `u64`.
#[no_mangle]
pub unsafe extern "C" fn stm_unix_now(out_ns: *mut u64) -> i32 {
    ffi_guard(|| {
        if out_ns.is_null() {
            return STM_ERR_NULL;
        }
        match unix_now() {
            Ok(ns) => {
                // SAFETY: checked non-null; caller guarantees valid writable `u64`.
                unsafe { *out_ns = ns };
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Allocate a new in-RAM `stm_memory_t` from `*cfg`.
///
/// # Safety
/// `cfg` must point to a valid `stm_config_t` and `out_mem` to a writable `*mut stm_memory_t`.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_new(
    cfg: *const stm_config_t,
    out_mem: *mut *mut stm_memory_t,
) -> i32 {
    ffi_guard(|| {
        if cfg.is_null() || out_mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: checked non-null above; caller guarantees valid `stm_config_t`.
        let raw_cfg = unsafe { &*cfg };
        let parsed = match parse_config(raw_cfg) {
            Ok(c) => c,
            Err(rc) => return rc,
        };
        let boxed = Box::new(stm_memory_t(Memory::new(parsed)));
        // SAFETY: checked non-null above; caller owns returned heap pointer.
        unsafe { *out_mem = Box::into_raw(boxed) };
        STM_OK
    })
}

/// Destroy an in-RAM `stm_memory_t` allocated by `stm_memory_new` (null is a safe no-op).
///
/// Do NOT pass a borrowed pointer obtained from `stm_store_memory_mut`.
///
/// # Safety
/// `mem` must be null or a live pointer returned by `stm_memory_new`.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_free(mem: *mut stm_memory_t) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !mem.is_null() {
            // SAFETY: non-null pointer originally allocated via `Box::into_raw` in `stm_memory_new`.
            unsafe { drop(Box::from_raw(mem)) };
        }
    }));
}

/// Bind `item_count` raw slices into one chunk and enqueue at `now_ns`.
///
/// Writes the assigned chunk ID to `*out_id` and (if non-null) evicted chunk ID (`0` if none)
/// to `*out_evicted_id`.
///
/// # Safety
/// `mem`, `items` (`item_count` elements), and `out_id` must be valid pointers;
/// `out_evicted_id` may be null.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_enqueue(
    mem: *mut stm_memory_t,
    items: *const stm_slice_t,
    item_count: usize,
    source_lo: u64,
    source_hi: u64,
    now_ns: u64,
    out_id: *mut u64,
    out_evicted_id: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() || out_id.is_null() {
            return STM_ERR_NULL;
        }
        if item_count == 0 {
            return STM_ERR_CHUNK;
        }
        if items.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null and valid by caller contract.
        let m = unsafe { &mut (*mem).0 };
        if item_count > m.config().max_items() {
            return STM_ERR_CHUNK;
        }
        // SAFETY: `items` checked non-null for `item_count` elements.
        let raw_items = unsafe { std::slice::from_raw_parts(items, item_count) };
        let mut borrowed: Vec<&[u8]> = Vec::with_capacity(item_count);
        for entry in raw_items {
            if entry.len == 0 {
                borrowed.push(&[]);
            } else if entry.ptr.is_null() {
                return STM_ERR_NULL;
            } else {
                // SAFETY: `entry.ptr` is non-null and valid for `entry.len > 0` bytes.
                borrowed.push(unsafe { std::slice::from_raw_parts(entry.ptr, entry.len) });
            }
        }

        let source = u128::from(source_lo) | (u128::from(source_hi) << 64);
        match m.enqueue(&borrowed, source, now_ns) {
            Ok(adm) => {
                // SAFETY: `out_id` checked non-null above.
                unsafe { *out_id = adm.id };
                if !out_evicted_id.is_null() {
                    // SAFETY: `out_evicted_id` checked non-null.
                    unsafe { *out_evicted_id = adm.evicted.map_or(0, |c| c.id()) };
                }
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Dequeue the oldest chunk at `now_ns`. If the queue is empty, returns `STM_ERR_NOT_FOUND`
/// (after advancing mutation floor to `now_ns`).
///
/// # Safety
/// `mem` must be valid; `out_info` may be null or point to a writable `stm_chunk_info_t`.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_dequeue(
    mem: *mut stm_memory_t,
    now_ns: u64,
    out_info: *mut stm_chunk_info_t,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &mut (*mem).0 };
        match m.dequeue(now_ns) {
            Ok(Some(ch)) => {
                if !out_info.is_null() {
                    // SAFETY: `out_info` checked non-null.
                    unsafe { *out_info = fill_chunk_info(&ch, None) };
                }
                STM_OK
            }
            Ok(None) => STM_ERR_NOT_FOUND,
            Err(e) => map_error(e),
        }
    })
}

/// Inspect the oldest resident chunk at `now_ns` without removing or refreshing it.
///
/// # Safety
/// `mem` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_peek(
    mem: *const stm_memory_t,
    now_ns: u64,
    out_info: *mut stm_chunk_info_t,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() || out_info.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &(*mem).0 };
        let Some(oldest) = m.peek() else {
            return STM_ERR_NOT_FOUND;
        };
        match m.inspect(oldest.id(), now_ns) {
            Ok(st) => {
                // SAFETY: `out_info` checked non-null.
                unsafe { *out_info = fill_chunk_info(st.chunk, Some(&st)) };
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Inspect resident chunk `id` at `now_ns`.
///
/// # Safety
/// `mem` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_inspect(
    mem: *const stm_memory_t,
    id: u64,
    now_ns: u64,
    out_info: *mut stm_chunk_info_t,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() || out_info.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &(*mem).0 };
        match m.inspect(id, now_ns) {
            Ok(st) => {
                // SAFETY: `out_info` checked non-null.
                unsafe { *out_info = fill_chunk_info(st.chunk, Some(&st)) };
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Copy raw item `item_index` of resident chunk `id` into `buf` (capacity `buf_cap`).
///
/// Always writes actual byte length to `*out_len`. If `buf` is null and `buf_cap == 0`,
/// queries the item size (`STM_OK` if `actual == 0`, `STM_ERR_BUFFER_TOO_SMALL` otherwise).
///
/// # Safety
/// `mem` and `out_len` must be valid non-null pointers; if `buf_cap > 0`, `buf` must be
/// writable for `buf_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_read_item(
    mem: *const stm_memory_t,
    id: u64,
    item_index: usize,
    buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() || out_len.is_null() {
            return STM_ERR_NULL;
        }
        if buf_cap > 0 && buf.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &(*mem).0 };
        let Some(chunk) = m.get(id) else {
            return STM_ERR_NOT_FOUND;
        };
        let Some(item) = chunk.items().nth(item_index) else {
            return STM_ERR_NOT_FOUND;
        };
        // SAFETY: `out_len` checked non-null.
        unsafe { *out_len = item.len() };
        if item.len() > buf_cap {
            return STM_ERR_BUFFER_TOO_SMALL;
        }
        if !item.is_empty() {
            // SAFETY: `buf` is non-null (`buf_cap >= item.len() > 0`) and does not overlap `chunk`.
            unsafe { std::ptr::copy_nonoverlapping(item.as_ptr(), buf, item.len()) };
        }
        STM_OK
    })
}

/// Rehearse chunk `id` at `now_ns`.
///
/// # Safety
/// `mem` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_rehearse(mem: *mut stm_memory_t, id: u64, now_ns: u64) -> i32 {
    ffi_guard(|| {
        if mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &mut (*mem).0 };
        match m.rehearse(id, now_ns) {
            Ok(_) => STM_OK,
            Err(e) => map_error(e),
        }
    })
}

/// Rehearse all resident chunks at `now_ns`.
///
/// # Safety
/// `mem` must be non-null; `out_count` may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_rehearse_all(
    mem: *mut stm_memory_t,
    now_ns: u64,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &mut (*mem).0 };
        match m.rehearse_all(now_ns) {
            Ok(n) => {
                if !out_count.is_null() {
                    // SAFETY: `out_count` checked non-null.
                    unsafe { *out_count = n };
                }
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Record `exposures` external distractors at `now_ns`.
///
/// # Safety
/// `mem` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_distract(
    mem: *mut stm_memory_t,
    exposures: u64,
    now_ns: u64,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &mut (*mem).0 };
        match m.record_distractors(exposures, now_ns) {
            Ok(_) => STM_OK,
            Err(e) => map_error(e),
        }
    })
}

/// Clear all resident chunks at `now_ns`.
///
/// # Safety
/// `mem` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_clear(mem: *mut stm_memory_t, now_ns: u64) -> i32 {
    ffi_guard(|| {
        if mem.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &mut (*mem).0 };
        match m.clear(now_ns) {
            Ok(_) => STM_OK,
            Err(e) => map_error(e),
        }
    })
}

/// Read operational telemetry and counters into `*out_stats`.
///
/// # Safety
/// `mem` and `out_stats` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn stm_memory_stats(
    mem: *const stm_memory_t,
    out_stats: *mut stm_stats_t,
) -> i32 {
    ffi_guard(|| {
        if mem.is_null() || out_stats.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `mem` checked non-null.
        let m = unsafe { &(*mem).0 };
        let s = m.stats();
        // SAFETY: `out_stats` checked non-null.
        unsafe {
            *out_stats = stm_stats_t {
                admissions: s.admissions,
                evictions: s.evictions,
                dequeues: s.dequeues,
                rehearsals: s.rehearsals,
                external_exposures: s.external_exposures,
                clears: s.clears,
                len: m.len() as u64,
                next_id: m.next_id(),
                total_exposures: m.total_exposures(),
                last_mutation_ns: m.last_mutation_at(),
            };
        }
        STM_OK
    })
}

fn c_path<'a>(path: *const c_char) -> Result<&'a Path, i32> {
    if path.is_null() {
        return Err(STM_ERR_NULL);
    }
    // SAFETY: `path` checked non-null; caller guarantees NUL-terminated string.
    let cstr = unsafe { CStr::from_ptr(path) };
    let utf8 = cstr.to_str().map_err(|_| STM_ERR_IO)?;
    Ok(Path::new(utf8))
}

/// Create a new `.stmem` store at UTF-8 `path` using `*cfg`.
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string, `cfg` a valid `stm_config_t`,
/// and `out_store` a writable pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_store_create(
    path: *const c_char,
    cfg: *const stm_config_t,
    out_store: *mut *mut stm_store_t,
) -> i32 {
    ffi_guard(|| {
        if cfg.is_null() || out_store.is_null() {
            return STM_ERR_NULL;
        }
        let p = match c_path(path) {
            Ok(p) => p,
            Err(rc) => return rc,
        };
        // SAFETY: `cfg` checked non-null.
        let parsed = match parse_config(unsafe { &*cfg }) {
            Ok(c) => c,
            Err(rc) => return rc,
        };
        match Store::create(p, parsed) {
            Ok(store) => {
                // SAFETY: `out_store` checked non-null.
                unsafe { *out_store = Box::into_raw(Box::new(stm_store_t(store))) };
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Open an existing `.stmem` store at UTF-8 `path` with an exclusive advisory lock.
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string and `out_store` a writable pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_store_open(
    path: *const c_char,
    out_store: *mut *mut stm_store_t,
) -> i32 {
    ffi_guard(|| {
        if out_store.is_null() {
            return STM_ERR_NULL;
        }
        let p = match c_path(path) {
            Ok(p) => p,
            Err(rc) => return rc,
        };
        match Store::open(p) {
            Ok(store) => {
                // SAFETY: `out_store` checked non-null.
                unsafe { *out_store = Box::into_raw(Box::new(stm_store_t(store))) };
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Close and release the file lock on `store` (null is a safe no-op).
///
/// Uncommitted RAM changes are discarded.
///
/// # Safety
/// `store` must be null or a live pointer returned by `stm_store_create` / `stm_store_open`.
#[no_mangle]
pub unsafe extern "C" fn stm_store_close(store: *mut stm_store_t) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !store.is_null() {
            // SAFETY: allocated via `Box::into_raw` in `stm_store_create` or `stm_store_open`.
            unsafe { drop(Box::from_raw(store)) };
        }
    }));
}

/// Borrow the in-RAM `stm_memory_t` owned by `store`.
///
/// The returned pointer remains valid until the next `stm_store_*` call on `store`
/// or `stm_store_close(store)`. Never pass it to `stm_memory_free`.
///
/// # Safety
/// `store` must be null or a valid `stm_store_t` pointer.
#[no_mangle]
pub unsafe extern "C" fn stm_store_memory_mut(store: *mut stm_store_t) -> *mut stm_memory_t {
    if store.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `store` checked non-null and `stm_memory_t` is `#[repr(transparent)]` over `Memory`.
    let mem_ref: *mut Memory = unsafe { (*store).0.memory_mut() };
    mem_ref.cast::<stm_memory_t>()
}

/// Atomically persist the current RAM state of `store` to the inactive bank and `fsync`.
///
/// # Safety
/// `store` must be non-null; `out_generation` may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn stm_store_commit(
    store: *mut stm_store_t,
    out_generation: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if store.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `store` checked non-null.
        let s = unsafe { &mut (*store).0 };
        match s.commit() {
            Ok(gen) => {
                if !out_generation.is_null() {
                    // SAFETY: `out_generation` checked non-null.
                    unsafe { *out_generation = gen };
                }
                STM_OK
            }
            Err(e) => map_error(e),
        }
    })
}

/// Query bank/generation/degraded recovery metadata of `store`.
///
/// # Safety
/// `store` and `out_recovery` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn stm_store_recovery(
    store: *const stm_store_t,
    out_recovery: *mut stm_recovery_t,
) -> i32 {
    ffi_guard(|| {
        if store.is_null() || out_recovery.is_null() {
            return STM_ERR_NULL;
        }
        // SAFETY: `store` checked non-null.
        let rec = unsafe { (*store).0.recovery() };
        // SAFETY: `out_recovery` checked non-null.
        unsafe {
            *out_recovery = stm_recovery_t {
                generation: rec.generation,
                active_bank: rec.active_bank,
                degraded: u8::from(rec.degraded),
            };
        }
        STM_OK
    })
}
