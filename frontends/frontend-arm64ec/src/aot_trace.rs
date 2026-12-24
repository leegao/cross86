//! Low-overhead runtime Perfetto (`.pftrace`) tracing for cross86 AOT-LLVM v2.
//!
//! Activation:
//! - Set `CROSS86_AOT_PERFETTO=<path.pftrace>` (Windows/Wine DOS path, e.g. `Z:\tmp\run.pftrace`
//!   or `C:\users\...\run.pftrace`). When unset or empty, `is_enabled()` short-circuits on a single
//!   relaxed `AtomicU8` load with zero overhead on AOT hot paths.
//! - Optional `CROSS86_AOT_PERFETTO_CAPACITY=<records>` sets ring capacity (default `131_072`
//!   records = 4 MiB; clamped to `1_024..=1_048_576`).
//!
//! Architecture:
//! - Hot path pushes 32-byte `TraceRecord` entries into a pre-allocated `aot_perfetto::TraceBuffer`
//!   protected by a `spin::Mutex` (held only for ~15 ns to write 32 bytes into a fixed `Vec`).
//! - Timestamps are raw ARM64 `cntvct_el0` ticks (no syscalls, no division, no formatting).
//! - Serialization to standard Perfetto protobuf `.pftrace` and NT file write happen strictly
//!   off the hot path in `flush_on_exit()` (invoked from `ProcessTerm`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use spin::Mutex;

pub use aot_perfetto::{CounterId, RecordKind, RingMode, TraceCategory};
use aot_perfetto::{TraceBuffer, TraceRecord};

/// 0 = uninitialized, 1 = disabled, 2 = enabled.
static TRACE_STATE: AtomicU8 = AtomicU8::new(0);
static FLUSHED: AtomicBool = AtomicBool::new(false);
static SNAPSHOT_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static TRACE_FREQ_HZ: AtomicU64 = AtomicU64::new(0);
static FLUSH_INTERVAL_TICKS: AtomicU64 = AtomicU64::new(0);
static LAST_FLUSH_TICKS: AtomicU64 = AtomicU64::new(0);
static PUSH_SEQ: AtomicU64 = AtomicU64::new(0);

struct TraceRuntime {
    buf: TraceBuffer,
    out_path_utf16: Vec<u16>,
    process_id: u32,
}

static TRACE_RUNTIME: Mutex<Option<TraceRuntime>> = Mutex::new(None);

const DEFAULT_CAPACITY: usize = 131_072; // 4 MiB (131,072 * 32 bytes)
const MIN_CAPACITY: usize = 1_024;
const MAX_CAPACITY: usize = 1_048_576;

/// Fast inline check for whether runtime Perfetto tracing is active.
#[inline(always)]
pub fn is_enabled() -> bool {
    let state = TRACE_STATE.load(Ordering::Relaxed);
    if state != 0 {
        return state == 2;
    }
    init_slow()
}

#[cold]
fn init_slow() -> bool {
    let Some(path) = windows_aarch64::config::environment_variable_ascii(b"CROSS86_AOT_PERFETTO")
    else {
        let _ = TRACE_STATE.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
        return TRACE_STATE.load(Ordering::Acquire) == 2;
    };
    if path.is_empty() {
        let _ = TRACE_STATE.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
        return TRACE_STATE.load(Ordering::Acquire) == 2;
    }

    let capacity = parse_env_usize(b"CROSS86_AOT_PERFETTO_CAPACITY")
        .unwrap_or(DEFAULT_CAPACITY)
        .clamp(MIN_CAPACITY, MAX_CAPACITY);

    // Default to `overwrite` so steady-state hot loops are never lost when startup
    // initialization saturates the ring buffer (e.g. zstd LOREM_genWord).
    // Set `CROSS86_AOT_PERFETTO_RING_MODE=drop` to preserve startup events instead.
    let ring_mode = parse_env_ring_mode(b"CROSS86_AOT_PERFETTO_RING_MODE")
        .unwrap_or(RingMode::Overwrite);

    // Periodic non-destructive snapshot flush (default 5s; 0 disables) so timeout-killed
    // GUI apps (AIO-Graphics-Test, KittyToy) still leave a valid `.pftrace` on disk.
    let flush_secs = parse_env_usize(b"CROSS86_AOT_PERFETTO_FLUSH_SECS").unwrap_or(5);

    let freq = read_counter_freq();
    TRACE_FREQ_HZ.store(freq, Ordering::Relaxed);
    if flush_secs > 0 {
        FLUSH_INTERVAL_TICKS.store(freq.saturating_mul(flush_secs as u64), Ordering::Relaxed);
    } else {
        FLUSH_INTERVAL_TICKS.store(0, Ordering::Relaxed);
    }
    let now = read_ticks();
    LAST_FLUSH_TICKS.store(now, Ordering::Relaxed);

    let mut msg = String::new();
    let _ = write!(
        &mut msg,
        "AOT_PERFETTO: enabled capacity={} freq={} now={} flush_secs={} mode={:?}",
        capacity, freq, now, flush_secs, ring_mode
    );
    crate::ntdll::debug_print(&msg);

    let pid = crate::ntdll::current_thread_info()
        .map(|t| t.process_id as u32)
        .unwrap_or(1);

    let mut guard = TRACE_RUNTIME.lock();
    if guard.is_none() {
        *guard = Some(TraceRuntime {
            buf: TraceBuffer::with_mode(capacity, ring_mode),
            out_path_utf16: path,
            process_id: pid,
        });
    }
    drop(guard);

    let _ = TRACE_STATE.compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire);
    TRACE_STATE.load(Ordering::Acquire) == 2
}

fn parse_env_usize(name: &[u8]) -> Option<usize> {
    let raw = windows_aarch64::config::environment_variable_ascii(name)?;
    let mut val: usize = 0;
    let mut any = false;
    for &u in &raw {
        if (b'0' as u16..=b'9' as u16).contains(&u) {
            val = val.checked_mul(10)?.checked_add((u - b'0' as u16) as usize)?;
            any = true;
        } else {
            break;
        }
    }
    any.then_some(val)
}

fn parse_env_ring_mode(name: &[u8]) -> Option<RingMode> {
    let raw = windows_aarch64::config::environment_variable_ascii(name)?;
    let first = *raw.first()? as u8;
    match first {
        b'd' | b'D' => Some(RingMode::DropNewest),
        b'o' | b'O' => Some(RingMode::Overwrite),
        _ => None,
    }
}

/// Read the hardware monotonic tick counter (`cntvct_el0` on AArch64).
#[inline(always)]
pub fn read_ticks() -> u64 {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let ticks: u64;
        // SAFETY: `cntvct_el0` is an unprivileged EL0 virtual counter register on AArch64.
        unsafe {
            core::arch::asm!("mrs {}, cntvct_el0", out(reg) ticks, options(nomem, nostack, preserves_flags));
        }
        ticks
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        0
    }
}

/// Read the hardware counter frequency (`cntfrq_el0` on AArch64).
#[inline(always)]
fn read_counter_freq() -> u64 {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let freq: u64;
        // SAFETY: `cntfrq_el0` is an unprivileged EL0 frequency register on AArch64.
        unsafe {
            core::arch::asm!("mrs {}, cntfrq_el0", out(reg) freq, options(nomem, nostack, preserves_flags));
        }
        if freq == 0 { 1_000_000_000 } else { freq }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        1_000_000_000
    }
}

/// Fast current-thread identifier from TEB (fallback 1).
#[inline(always)]
fn current_tid_fast() -> u32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let teb: *const u8;
        // SAFETY: On Windows ARM64/ARM64EC, `x18` holds the current thread's TEB pointer.
        unsafe {
            core::arch::asm!("mov {}, x18", out(reg) teb, options(nomem, nostack, preserves_flags));
        }
        if !teb.is_null() {
            // SAFETY: `TEB.ClientId.UniqueThread` is at offset 0x48 on 64-bit Windows/Wine.
            let tid = unsafe { teb.add(0x48).cast::<usize>().read() };
            if tid != 0 {
                return tid as u32;
            }
        }
    }
    1
}

#[inline]
fn push_record(
    kind: RecordKind,
    cat: TraceCategory,
    rva_or_id: u32,
    arg0: u64,
    arg1: u64,
) {
    if !is_enabled() {
        return;
    }
    let now = read_ticks();
    let rec = TraceRecord::new(now, current_tid_fast(), kind, cat, rva_or_id, arg0, arg1);
    if let Some(mut guard) = TRACE_RUNTIME.try_lock() {
        if let Some(rt) = guard.as_mut() {
            rt.buf.push(rec);
        }
    } else {
        // Fallback blocking lock only on rare cross-thread contention.
        let mut guard = TRACE_RUNTIME.lock();
        if let Some(rt) = guard.as_mut() {
            rt.buf.push(rec);
        }
    }
    let seq = PUSH_SEQ.fetch_add(1, Ordering::Relaxed);
    if (seq & 0xfff) == 0 {
        maybe_flush_snapshot(now);
    }
}

/// RAII scope guard that emits balanced `SliceBegin` / `SliceEnd` Perfetto events.
pub struct TraceScope {
    cat: TraceCategory,
    rva: u32,
    arg0: u64,
}

impl TraceScope {
    /// Enter a scoped trace slice if tracing is enabled. Zero-cost when disabled.
    #[inline(always)]
    pub fn enter(cat: TraceCategory, rva: u32, arg0: u64, arg1: u64) -> Option<Self> {
        if !is_enabled() {
            return None;
        }
        push_record(RecordKind::SliceBegin, cat, rva, arg0, arg1);
        Some(Self { cat, rva, arg0 })
    }
}

impl Drop for TraceScope {
    #[inline]
    fn drop(&mut self) {
        push_record(RecordKind::SliceEnd, self.cat, self.rva, self.arg0, 0);
    }
}

/// Emit an instant event (e.g. tail-chain hop, hot-deopt demotion, ST->MT TSO transition).
#[inline(always)]
pub fn record_instant(cat: TraceCategory, rva: u32, arg0: u64, arg1: u64) {
    if !is_enabled() {
        return;
    }
    push_record(RecordKind::Instant, cat, rva, arg0, arg1);
}

/// Emit a runtime counter sample (e.g. cumulative `aot_hits`, `aot_ext_calls`, `aot_deopts`).
#[inline(always)]
pub fn record_counter(counter: CounterId, value: u64) {
    if !is_enabled() {
        return;
    }
    push_record(
        RecordKind::Counter,
        TraceCategory::RuntimeCounter,
        counter as u32,
        value,
        0,
    );
}

/// Runtime callback patched into `.aot.dll`'s exported `@c86_trace_handler_ptr`
/// for compiler-instrumented v2 function tracing (`--v2-perfetto-trace`).
///
/// `kind`: `0` = function enter (`SliceBegin`), `1` = function exit (`SliceEnd`),
/// `2` = instant event.
#[unsafe(export_name = "#cross86_aot_trace_v2_event")]
pub extern "C" fn cross86_aot_trace_v2_event(kind: u32, rva: u32, extra: u64) {
    if !is_enabled() {
        return;
    }
    let rec_kind = match kind {
        0 => RecordKind::SliceBegin,
        1 => RecordKind::SliceEnd,
        _ => RecordKind::Instant,
    };
    push_record(rec_kind, TraceCategory::V2FnTrace, rva, extra, 0);
}

/// Non-destructive periodic snapshot flush so timeout-killed GUI apps persist valid traces.
#[cold]
fn maybe_flush_snapshot(now_ticks: u64) {
    let interval = FLUSH_INTERVAL_TICKS.load(Ordering::Relaxed);
    if interval == 0 || FLUSHED.load(Ordering::Acquire) {
        return;
    }
    let last = LAST_FLUSH_TICKS.load(Ordering::Relaxed);
    if now_ticks.saturating_sub(last) < interval {
        return;
    }
    if SNAPSHOT_IN_PROGRESS
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    LAST_FLUSH_TICKS.store(now_ticks, Ordering::Relaxed);

    let snap = {
        let guard = TRACE_RUNTIME.lock();
        guard.as_ref().map(|rt| {
            (
                rt.buf.clone(),
                rt.out_path_utf16.clone(),
                rt.process_id,
            )
        })
    };
    if let Some((buf, path, pid)) = snap {
        if !buf.is_empty() {
            let freq = TRACE_FREQ_HZ.load(Ordering::Relaxed).max(1);
            let event_count = buf.len();
            let dropped = buf.dropped();
            let pftrace = buf.serialize_pftrace(freq, "cross86-aot-runtime", pid);
            let mut msg = String::new();
            match crate::ntdll::write_dos_file(&path, &pftrace) {
                Ok(()) => {
                    let _ = write!(
                        &mut msg,
                        "AOT_PERFETTO: snapshot {} events ({} dropped, {} bytes)",
                        event_count,
                        dropped,
                        pftrace.len()
                    );
                }
                Err(status) => {
                    let _ = write!(
                        &mut msg,
                        "AOT_PERFETTO: snapshot failed (NTSTATUS={:#x}, {} events, {} bytes)",
                        status as u32,
                        event_count,
                        pftrace.len()
                    );
                }
            }
            crate::ntdll::debug_print(&msg);
        }
    }
    SNAPSHOT_IN_PROGRESS.store(false, Ordering::Release);
}

/// Serialize buffered trace records to Perfetto `.pftrace` and write to `CROSS86_AOT_PERFETTO`.
/// Safe to call multiple times; flushes at most once per process.
pub fn flush_on_exit() {
    if TRACE_STATE.load(Ordering::Acquire) != 2 {
        return;
    }
    if FLUSHED.swap(true, Ordering::AcqRel) {
        return;
    }
    TRACE_STATE.store(1, Ordering::Release);
    FLUSH_INTERVAL_TICKS.store(0, Ordering::Release);
    let mut guard = TRACE_RUNTIME.lock();
    let Some(rt) = guard.take() else {
        return;
    };
    drop(guard);

    let freq = TRACE_FREQ_HZ.load(Ordering::Relaxed).max(1);
    let event_count = rt.buf.len();
    let dropped = rt.buf.dropped();
    let pftrace = rt
        .buf
        .serialize_pftrace(freq, "cross86-aot-runtime", rt.process_id);

    let mut msg = String::new();
    match crate::ntdll::write_dos_file(&rt.out_path_utf16, &pftrace) {
        Ok(()) => {
            let _ = write!(
                &mut msg,
                "AOT_PERFETTO: flushed {} events ({} dropped, {} bytes) to trace file",
                event_count,
                dropped,
                pftrace.len()
            );
        }
        Err(status) => {
            let _ = write!(
                &mut msg,
                "AOT_PERFETTO: failed to write trace file (NTSTATUS={:#x}, {} events, {} bytes)",
                status as u32,
                event_count,
                pftrace.len()
            );
        }
    }
    crate::ntdll::debug_print(&msg);
}
