//! Optional CI hang-RIP watchdog (`CROSS86_HANG_DUMP_SECS`).
//!
//! Disabled by default (`0`, zero threads spawned, zero hot-path overhead).
//! When `CROSS86_HANG_DUMP_SECS=N` (`N > 0`), spawns a lightweight background
//! thread on first AOT entry that waits `N` seconds (polling `is_terminating`
//! once per second so process shutdown is never delayed) and then logs 3
//! snapshots 100ms apart of every registered guest thread's `(tid, guest_rip,
//! aot_entry, last_deopt, aot_calls, deopt_depth)` alongside global AOT
//! counters. Repeats up to 3 rounds if the process remains alive.

use alloc::format;
use alloc::string::String;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::{aot_loader, ntdll, process};

static HANG_DUMP_SECS_CACHE: AtomicU64 = AtomicU64::new(u64::MAX);
static WATCHDOG_STARTED: AtomicBool = AtomicBool::new(false);

const SAMPLES_PER_ROUND: usize = 3;
const SAMPLE_INTERVAL_MS: u32 = 100;
const MAX_DUMP_ROUNDS: usize = 3;

fn configured_hang_dump_secs() -> u64 {
    let cached = HANG_DUMP_SECS_CACHE.load(Ordering::Relaxed);
    if cached != u64::MAX {
        return cached;
    }
    let val: u64 = match windows_aarch64::config::environment_variable_ascii(
        b"CROSS86_HANG_DUMP_SECS",
    ) {
        Some(raw) => {
            let decoded = String::from_utf16_lossy(&raw);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed.parse::<u64>().unwrap_or(0)
        }
        None => 0,
    };
    HANG_DUMP_SECS_CACHE.store(val, Ordering::Relaxed);
    val
}

/// Starts the hang-dump watchdog thread at most once when `CROSS86_HANG_DUMP_SECS > 0`.
/// Must be called outside Wine's `loader_section` (e.g. on first AOT dispatch).
#[inline]
pub(crate) fn maybe_start() {
    if WATCHDOG_STARTED.load(Ordering::Relaxed) {
        return;
    }
    let secs = configured_hang_dump_secs();
    if secs == 0 {
        WATCHDOG_STARTED.store(true, Ordering::Relaxed);
        return;
    }
    if WATCHDOG_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        let _ = ntdll::spawn_thread(watchdog_thread_entry, secs as usize as *mut c_void);
    }
}

unsafe extern "system" fn watchdog_thread_entry(param: *mut c_void) -> u32 {
    let interval_secs = (param as usize) as u64;
    if interval_secs == 0 {
        return 0;
    }
    let mut elapsed_secs: u64 = 0;
    for round in 1..=MAX_DUMP_ROUNDS {
        for _ in 0..interval_secs {
            if let Some(proc_ref) = process::get() {
                if proc_ref.is_terminating() {
                    return 0;
                }
            }
            ntdll::delay(1000);
            elapsed_secs = elapsed_secs.saturating_add(1);
        }
        let Some(proc_ref) = process::get() else {
            return 0;
        };
        if proc_ref.is_terminating() {
            return 0;
        }
        for sample in 1..=SAMPLES_PER_ROUND {
            if proc_ref.is_terminating() {
                return 0;
            }
            let (exec_hits, deopt_hits, ext_calls) = aot_loader::global_diag_counters();
            let snaps = proc_ref.snapshot_threads();
            let header = format!(
                "[HANG-WATCHDOG round={round}/{MAX_DUMP_ROUNDS} sample={sample}/{SAMPLES_PER_ROUND} t={elapsed_secs}s] threads={} aot_exec_hits={} aot_deopt_hits={} aot_ext_calls={}",
                snaps.len(),
                exec_hits,
                deopt_hits,
                ext_calls,
            );
            ntdll::debug_print(&header);
            for s in &snaps {
                let line = format!(
                    "  tid=0x{:x} guest_rip=0x{:x} aot_entry=0x{:x} last_deopt=0x{:x} aot_calls={} deopt_depth={}",
                    s.tid,
                    s.guest_rip,
                    s.aot_entry_va,
                    s.last_deopt_rva,
                    s.aot_calls,
                    s.deopt_depth,
                );
                ntdll::debug_print(&line);
            }
            if sample < SAMPLES_PER_ROUND {
                ntdll::delay(SAMPLE_INTERVAL_MS);
            }
        }
    }
    0
}
