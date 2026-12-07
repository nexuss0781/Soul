//! Stable C ABI for `sensory-memory`.
//!
//! The authoritative declarations are in `include/sensory_memory.h`.
//!
//! Conventions:
//! * Every function returns an `int` status (`SMEM_OK = 0`, `SMEM_NOT_FOUND = 1`,
//!   negative values are errors) except accessors documented otherwise.
//! * On error, a human-readable message is available from `smem_last_error()`
//!   (thread-local, valid until the next call on the same thread).
//! * Panics never cross the boundary: they are caught and reported as
//!   `SMEM_ERR_PANIC`.
//! * A handle is thread-safe: any number of threads may call functions on it
//!   concurrently, except `smem_close`, which must be the last call.
// FFI requires raw pointers and exported symbols.
#![allow(unsafe_code)]

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use sensory_memory::{
    AttentionRequest, Cue, Durability, Modality, ModalitySet, ParamPolicy, Priority, RecoveryPolicy, SensoryError,
    SensoryMemory, Stimulus, Timestamp, TraceView,
};

/// Success.
pub const SMEM_OK: c_int = 0;
/// The requested trace is empty or decayed.
pub const SMEM_NOT_FOUND: c_int = 1;
/// Invalid argument (null pointer, bad modality, invalid configuration).
pub const SMEM_ERR_INVALID_ARGUMENT: c_int = -1;
/// The caller's buffer is too small (required size reported in `payload_len`).
pub const SMEM_ERR_BUFFER_TOO_SMALL: c_int = -7;
/// A panic was caught inside the library.
pub const SMEM_ERR_PANIC: c_int = -99;

/// Opaque handle.
pub struct SmemHandle {
    mem: SensoryMemory,
}

/// Open options (see header for field semantics).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SmemOptions {
    /// `sizeof(smem_options)`, for forward compatibility.
    pub struct_size: u32,
    /// 0 buffered, 1 periodic, 2 every write.
    pub durability: u32,
    /// Interval for periodic durability (ms).
    pub periodic_ms: u32,
    /// 0 real time, 1 resume.
    pub recovery: u32,
    /// Non-zero: open read-only.
    pub read_only: u32,
    /// Non-zero: adopt parameters stored in an existing file.
    pub adopt_stored_params: u32,
    /// Per-modality slot payload size; 0 keeps the default.
    pub max_payload: [u32; 3],
}

/// Metadata of a trace returned by `smem_get` / `smem_attend`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SmemTraceInfo {
    /// Trace id.
    pub id: u64,
    /// Onset (ns).
    pub onset_ns: u64,
    /// Retrievability deadline (ns).
    pub deadline_ns: u64,
    /// Evaluation instant (ns).
    pub at_ns: u64,
    /// Activation at `at_ns`.
    pub activation: f64,
    /// Initial activation.
    pub intensity: f32,
    /// Channel.
    pub channel: u32,
    /// Payload length in bytes.
    pub payload_len: u32,
    /// Content kind.
    pub kind: u16,
    /// Flags (bit 0: attended).
    pub flags: u16,
    /// Modality id.
    pub modality: u8,
    /// Reserved, zero.
    pub reserved: [u8; 7],
}

/// Per-modality statistics.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SmemModalityStats {
    /// Stimuli registered.
    pub registered: u64,
    /// Stimuli rejected.
    pub rejected: u64,
    /// Evictions while retrievable.
    pub displaced: u64,
    /// Evictions after decay.
    pub decayed_evictions: u64,
    /// Traces transferred by attention.
    pub attended: u64,
    /// Capacity.
    pub capacity: u32,
    /// Occupied slots.
    pub occupied: u32,
    /// Retrievable slots.
    pub retrievable: u32,
    /// Reserved, zero.
    pub reserved: u32,
}

/// Attention sink: return non-zero to accept the trace.
pub type SmemSinkFn =
    Option<unsafe extern "C" fn(user: *mut c_void, info: *const SmemTraceInfo, payload: *const u8, len: usize) -> c_int>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(s).unwrap_or_default());
}

fn fail(e: SensoryError) -> c_int {
    set_error(e.to_string());
    e.code()
}

fn invalid(msg: &str) -> c_int {
    set_error(msg);
    SMEM_ERR_INVALID_ARGUMENT
}

fn guard(f: impl FnOnce() -> c_int) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => {
            set_error("internal panic caught at the FFI boundary");
            SMEM_ERR_PANIC
        }
    }
}

fn modality(id: u8) -> Option<Modality> {
    Modality::from_id(id)
}

fn info_of(v: &TraceView<'_>) -> SmemTraceInfo {
    SmemTraceInfo {
        id: v.meta.id.get(),
        onset_ns: v.meta.onset.as_nanos(),
        deadline_ns: v.meta.deadline.as_nanos(),
        at_ns: v.at.as_nanos(),
        activation: v.activation,
        intensity: v.meta.intensity,
        channel: v.meta.channel,
        payload_len: v.meta.payload_len,
        kind: v.meta.kind,
        flags: v.meta.flags.bits(),
        modality: v.meta.modality.id(),
        reserved: [0; 7],
    }
}

/// # Safety
/// `h` must be null or a live handle from `smem_open*`.
unsafe fn handle<'a>(h: *const SmemHandle) -> Option<&'a SmemHandle> {
    // SAFETY: guaranteed by the caller contract above.
    unsafe { h.as_ref() }
}

/// Library version string (static, NUL-terminated).
#[no_mangle]
pub extern "C" fn smem_version() -> *const c_char {
    static V: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    V.as_ptr().cast()
}

/// Last error message of the calling thread (never null).
#[no_mangle]
pub extern "C" fn smem_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Fills `out` with default options (canonical parameters, periodic 100 ms durability).
///
/// # Safety
/// `out` must be null or valid for writes.
#[no_mangle]
pub unsafe extern "C" fn smem_options_default(out: *mut SmemOptions) {
    if out.is_null() {
        return;
    }
    let o = SmemOptions {
        struct_size: std::mem::size_of::<SmemOptions>() as u32,
        durability: 1,
        periodic_ms: 100,
        recovery: 0,
        read_only: 0,
        adopt_stored_params: 0,
        max_payload: [0; 3],
    };
    // SAFETY: `out` is non-null and valid for writes per the contract.
    unsafe { out.write(o) };
}

fn builder_from(opts: Option<&SmemOptions>) -> Result<sensory_memory::SensoryMemoryBuilder, c_int> {
    let mut b = SensoryMemory::builder();
    let Some(o) = opts else { return Ok(b) };
    if (o.struct_size as usize) < std::mem::size_of::<SmemOptions>() {
        return Err(invalid("smem_options.struct_size is smaller than this library's smem_options"));
    }
    b = b.durability(match o.durability {
        0 => Durability::Buffered,
        1 => Durability::Periodic(Duration::from_millis(u64::from(o.periodic_ms.max(1)))),
        2 => Durability::EveryWrite,
        _ => return Err(invalid("unknown durability")),
    });
    b = b.recovery(match o.recovery {
        0 => RecoveryPolicy::RealTime,
        1 => RecoveryPolicy::Resume,
        _ => return Err(invalid("unknown recovery policy")),
    });
    b = b.read_only(o.read_only != 0);
    if o.adopt_stored_params != 0 {
        b = b.param_policy(ParamPolicy::AdoptStored);
    }
    for m in Modality::ALL {
        let p = o.max_payload[m.index()];
        if p != 0 {
            b = b.max_payload(m, p as usize);
        }
    }
    Ok(b)
}

/// Creates a volatile in-memory system. `opts` may be null.
///
/// # Safety
/// `opts` must be null or point to a valid `smem_options`; `out` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn smem_open_memory(opts: *const SmemOptions, out: *mut *mut SmemHandle) -> c_int {
    guard(|| {
        if out.is_null() {
            return invalid("out is null");
        }
        // SAFETY: caller contract.
        let opts = unsafe { opts.as_ref() };
        let b = match builder_from(opts) {
            Ok(b) => b,
            Err(c) => return c,
        };
        match b.in_memory() {
            Ok(mem) => {
                // SAFETY: `out` is non-null and valid for writes.
                unsafe { out.write(Box::into_raw(Box::new(SmemHandle { mem }))) };
                SMEM_OK
            }
            Err(e) => fail(e),
        }
    })
}

/// Opens or creates the `.smem` store at `path` (UTF-8, NUL-terminated). `opts` may be null.
///
/// # Safety
/// `path` must be a valid C string; `opts` null or valid; `out` valid for writes.
#[no_mangle]
pub unsafe extern "C" fn smem_open(path: *const c_char, opts: *const SmemOptions, out: *mut *mut SmemHandle) -> c_int {
    guard(|| {
        if path.is_null() || out.is_null() {
            return invalid("path or out is null");
        }
        // SAFETY: caller guarantees a valid NUL-terminated string.
        let Ok(path) = unsafe { CStr::from_ptr(path) }.to_str() else {
            return invalid("path is not valid UTF-8");
        };
        // SAFETY: caller contract.
        let opts = unsafe { opts.as_ref() };
        let b = match builder_from(opts) {
            Ok(b) => b,
            Err(c) => return c,
        };
        match b.open(path) {
            Ok(mem) => {
                // SAFETY: `out` is non-null and valid for writes.
                unsafe { out.write(Box::into_raw(Box::new(SmemHandle { mem }))) };
                SMEM_OK
            }
            Err(e) => fail(e),
        }
    })
}

/// Flushes and frees the handle. Returns the final flush status. Null is a no-op.
///
/// # Safety
/// `h` must be null or a handle not yet closed; no other call may be in flight on it.
#[no_mangle]
pub unsafe extern "C" fn smem_close(h: *mut SmemHandle) -> c_int {
    guard(|| {
        if h.is_null() {
            return SMEM_OK;
        }
        // SAFETY: the handle came from Box::into_raw and is closed exactly once.
        let b = unsafe { Box::from_raw(h) };
        match b.mem.close() {
            Ok(()) => SMEM_OK,
            Err(e) => fail(e),
        }
    })
}

/// Registers a stimulus at the current time.
///
/// # Safety
/// `h` live handle; `data` valid for `len` bytes (may be null iff `len == 0`); `out_id` null or writable.
#[no_mangle]
pub unsafe extern "C" fn smem_register(
    h: *const SmemHandle,
    modality_id: u8,
    data: *const u8,
    len: usize,
    channel: u32,
    kind: u16,
    intensity: f32,
    out_id: *mut u64,
) -> c_int {
    // SAFETY: forwarded caller contract; onset 0 means "now".
    unsafe { register_impl(h, modality_id, data, len, channel, kind, intensity, None, out_id) }
}

/// Registers a stimulus with an explicit onset (ns on the sensory timeline).
///
/// # Safety
/// As `smem_register`.
#[no_mangle]
pub unsafe extern "C" fn smem_register_at(
    h: *const SmemHandle,
    modality_id: u8,
    data: *const u8,
    len: usize,
    channel: u32,
    kind: u16,
    intensity: f32,
    onset_ns: u64,
    out_id: *mut u64,
) -> c_int {
    // SAFETY: forwarded caller contract.
    unsafe {
        register_impl(
            h,
            modality_id,
            data,
            len,
            channel,
            kind,
            intensity,
            Some(Timestamp::from_nanos(onset_ns)),
            out_id,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn register_impl(
    h: *const SmemHandle,
    modality_id: u8,
    data: *const u8,
    len: usize,
    channel: u32,
    kind: u16,
    intensity: f32,
    onset: Option<Timestamp>,
    out_id: *mut u64,
) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        let Some(m) = modality(modality_id) else { return invalid("unknown modality") };
        if data.is_null() && len != 0 {
            return invalid("data is null but len > 0");
        }
        let payload: &[u8] = if len == 0 {
            &[]
        } else {
            // SAFETY: `data` is non-null and valid for `len` bytes per the contract.
            unsafe { std::slice::from_raw_parts(data, len) }
        };
        let s = Stimulus::new(payload).channel(channel).kind(kind).intensity(intensity);
        let r = match onset {
            Some(t) => hd.mem.register_at(m, &s, t),
            None => hd.mem.register(m, &s),
        };
        match r {
            Ok(reg) => {
                if !out_id.is_null() {
                    // SAFETY: non-null and writable per the contract.
                    unsafe { out_id.write(reg.id.get()) };
                }
                SMEM_OK
            }
            Err(e) => fail(e),
        }
    })
}

/// Reads the `k`-th most recent trace of a modality. Copies the payload into
/// `buf` if `cap` suffices; otherwise returns `SMEM_ERR_BUFFER_TOO_SMALL` with
/// `info->payload_len` set. Returns `SMEM_NOT_FOUND` if empty or decayed.
///
/// # Safety
/// `h` live handle; `info` null or writable; `buf` valid for `cap` bytes (may be null iff `cap == 0`).
#[no_mangle]
pub unsafe extern "C" fn smem_get(
    h: *const SmemHandle,
    modality_id: u8,
    k: u32,
    info: *mut SmemTraceInfo,
    buf: *mut u8,
    cap: usize,
) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        let Some(m) = modality(modality_id) else { return invalid("unknown modality") };
        if buf.is_null() && cap != 0 {
            return invalid("buf is null but cap > 0");
        }
        let r = hd.mem.with_trace(m, k as usize, |v| {
            if !info.is_null() {
                // SAFETY: non-null and writable per the contract.
                unsafe { info.write(info_of(v)) };
            }
            if v.payload.len() > cap {
                return SMEM_ERR_BUFFER_TOO_SMALL;
            }
            if !v.payload.is_empty() {
                // SAFETY: `buf` is valid for `cap >= payload.len()` bytes; regions cannot overlap
                // because the payload lives in library-owned memory.
                unsafe { std::ptr::copy_nonoverlapping(v.payload.as_ptr(), buf, v.payload.len()) };
            }
            SMEM_OK
        });
        match r {
            Some(SMEM_ERR_BUFFER_TOO_SMALL) => {
                set_error("payload buffer too small");
                SMEM_ERR_BUFFER_TOO_SMALL
            }
            Some(code) => code,
            None => SMEM_NOT_FOUND,
        }
    })
}

/// Number of currently retrievable traces of a modality.
///
/// # Safety
/// `h` live handle; `out` writable.
#[no_mangle]
pub unsafe extern "C" fn smem_retrievable_count(h: *const SmemHandle, modality_id: u8, out: *mut u32) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        let Some(m) = modality(modality_id) else { return invalid("unknown modality") };
        if out.is_null() {
            return invalid("out is null");
        }
        let n = hd.mem.retrievable_count(m) as u32;
        // SAFETY: non-null and writable.
        unsafe { out.write(n) };
        SMEM_OK
    })
}

/// Attentional selection. `modality_mask` bit i selects modality id i (0 = all);
/// `channel < 0` matches any channel; `priority` 0 salience, 1 recency;
/// `mark` non-zero flags transferred traces as attended. The sink is invoked
/// under the modality lock and must not call back into the library.
///
/// # Safety
/// `h` live handle; `sink` a valid function; `out_transferred` null or writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn smem_attend(
    h: *const SmemHandle,
    modality_mask: u32,
    channel: i64,
    limit: u32,
    priority: u32,
    mark: u32,
    sink: SmemSinkFn,
    user: *mut c_void,
    out_transferred: *mut u32,
) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        let Some(sink) = sink else { return invalid("sink is null") };
        let set = if modality_mask == 0 {
            ModalitySet::ALL
        } else {
            ModalitySet::from_mask(modality_mask as u8)
        };
        let mut cue = Cue::any();
        if channel >= 0 {
            let Ok(c) = u32::try_from(channel) else { return invalid("channel out of range") };
            cue = cue.channel(c);
        }
        let priority = match priority {
            0 => Priority::Salience,
            1 => Priority::Recency,
            _ => return invalid("unknown priority"),
        };
        let req = AttentionRequest::new()
            .modalities(set)
            .cue(cue)
            .limit(limit as usize)
            .priority(priority)
            .mark_attended(mark != 0);
        let mut c_sink = |v: &TraceView<'_>| {
            let info = info_of(v);
            // SAFETY: `sink` is a valid function per the contract; pointers are valid for the call.
            unsafe { sink(user, &info, v.payload.as_ptr(), v.payload.len()) != 0 }
        };
        match hd.mem.attend(&req, &mut c_sink) {
            Ok(rep) => {
                if !out_transferred.is_null() {
                    // SAFETY: non-null and writable.
                    unsafe { out_transferred.write(rep.transferred.len() as u32) };
                }
                SMEM_OK
            }
            Err(e) => fail(e),
        }
    })
}

/// Erases decayed traces from memory and disk.
///
/// # Safety
/// `h` live handle; `out_count` null or writable.
#[no_mangle]
pub unsafe extern "C" fn smem_forget_expired(h: *const SmemHandle, out_count: *mut u32) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        match hd.mem.forget_expired() {
            Ok(n) => {
                if !out_count.is_null() {
                    // SAFETY: non-null and writable.
                    unsafe { out_count.write(n as u32) };
                }
                SMEM_OK
            }
            Err(e) => fail(e),
        }
    })
}

/// Forces written traces to stable storage.
///
/// # Safety
/// `h` live handle.
#[no_mangle]
pub unsafe extern "C" fn smem_flush(h: *const SmemHandle) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        match hd.mem.flush() {
            Ok(()) => SMEM_OK,
            Err(e) => fail(e),
        }
    })
}

/// Current time of the handle's clock (ns); 0 if `h` is null.
///
/// # Safety
/// `h` null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn smem_now_ns(h: *const SmemHandle) -> u64 {
    // SAFETY: caller contract.
    unsafe { handle(h) }.map_or(0, |hd| hd.mem.now().as_nanos())
}

/// Statistics of one modality.
///
/// # Safety
/// `h` live handle; `out` writable.
#[no_mangle]
pub unsafe extern "C" fn smem_stats(h: *const SmemHandle, modality_id: u8, out: *mut SmemModalityStats) -> c_int {
    guard(|| {
        // SAFETY: caller contract.
        let Some(hd) = (unsafe { handle(h) }) else { return invalid("handle is null") };
        let Some(m) = modality(modality_id) else { return invalid("unknown modality") };
        if out.is_null() {
            return invalid("out is null");
        }
        let st = hd.mem.stats();
        let s = st.modality(m);
        let v = SmemModalityStats {
            registered: s.counters.registered,
            rejected: s.counters.rejected,
            displaced: s.counters.displaced,
            decayed_evictions: s.counters.decayed_evictions,
            attended: s.counters.attended,
            capacity: s.capacity as u32,
            occupied: s.occupied as u32,
            retrievable: s.retrievable as u32,
            reserved: 0,
        };
        // SAFETY: non-null and writable.
        unsafe { out.write(v) };
        SMEM_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn abi_layout_is_stable() {
        assert_eq!(std::mem::size_of::<SmemTraceInfo>(), 64);
        assert_eq!(std::mem::size_of::<SmemOptions>(), 36);
        assert_eq!(std::mem::size_of::<SmemModalityStats>(), 56);
    }

    #[test]
    fn roundtrip_through_c_abi() {
        // SAFETY: every pointer passed below is valid for the duration of the call.
        unsafe {
            let mut h = ptr::null_mut();
            assert_eq!(smem_open_memory(ptr::null(), &mut h), SMEM_OK);
            let mut id = 0;
            let data = b"hello";
            assert_eq!(smem_register(h, 1, data.as_ptr(), data.len(), 4, 2, 1.0, &mut id), SMEM_OK);
            assert_eq!(id, 1);
            let mut info = SmemTraceInfo::default();
            let mut small = [0u8; 2];
            assert_eq!(smem_get(h, 1, 0, &mut info, small.as_mut_ptr(), 2), SMEM_ERR_BUFFER_TOO_SMALL);
            assert_eq!(info.payload_len, 5);
            let mut buf = [0u8; 16];
            assert_eq!(smem_get(h, 1, 0, &mut info, buf.as_mut_ptr(), 16), SMEM_OK);
            assert_eq!(&buf[..5], b"hello");
            assert_eq!((info.channel, info.kind, info.modality), (4, 2, 1));
            assert_eq!(smem_get(h, 0, 0, &mut info, buf.as_mut_ptr(), 16), SMEM_NOT_FOUND);
            assert_eq!(smem_get(h, 9, 0, &mut info, buf.as_mut_ptr(), 16), SMEM_ERR_INVALID_ARGUMENT);
            assert!(!CStr::from_ptr(smem_last_error()).to_bytes().is_empty());
            let big = vec![0u8; 1 << 20];
            assert_eq!(smem_register(h, 2, big.as_ptr(), big.len(), 0, 0, 1.0, &mut id), -5);
            assert_eq!(smem_register(h, 2, ptr::null(), 0, 0, 0, 0.001, &mut id), -6);
            let mut n = 0;
            assert_eq!(smem_retrievable_count(h, 1, &mut n), SMEM_OK);
            assert_eq!(n, 1);

            unsafe extern "C" fn sink(user: *mut c_void, info: *const SmemTraceInfo, _p: *const u8, len: usize) -> c_int {
                // SAFETY: the test passes a valid *mut u64 and the library a valid info pointer.
                unsafe { *(user as *mut u64) += (*info).id * 100 + len as u64 };
                1
            }
            let mut acc = 0u64;
            let mut moved = 0;
            assert_eq!(
                smem_attend(h, 0, -1, 4, 0, 1, Some(sink), (&mut acc as *mut u64).cast(), &mut moved),
                SMEM_OK
            );
            assert_eq!((moved, acc), (1, 105));
            let mut st = SmemModalityStats::default();
            assert_eq!(smem_stats(h, 1, &mut st), SMEM_OK);
            assert_eq!((st.registered, st.attended, st.capacity), (1, 1, 5));
            assert!(smem_now_ns(h) > 0);
            assert_eq!(smem_close(h), SMEM_OK);
            assert_eq!(smem_close(ptr::null_mut()), SMEM_OK);
            assert!(CStr::from_ptr(smem_version()).to_str().unwrap().starts_with("1."));
        }
    }
}
