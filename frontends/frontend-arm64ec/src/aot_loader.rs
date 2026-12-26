//! M3.1–M3.3b/c Multi-Module AOT `.aot.dll` loader, SMC epoch guard, and JIT->AOT dispatch bridge.
//!
//! Uses `ntdll!LdrLoadDll(NULL, &DONT_RESOLVE_DLL_REFERENCES, &us, &hmod)` resolved via
//! `call_checker::native_ntdll_export(b"LdrLoadDll")` under `memory_events::suppress()`,
//! lazily probing any guest EXE or guest DLL discovered via `ntdll::module_info_for_address`.
//!
//! Loading with `DONT_RESOLVE_DLL_REFERENCES` lets Wine Hangover 11.16 automatically:
//!   1. Map the ARM64EC PE and apply `.a64xrm` -> `PEB->EcCodeBitMap` (`ec_bit = 1`),
//!   2. Register `.pdata` in `PEB->Ldr` for `RtlLookupFunctionEntry`,
//!   3. Avoid running `DllMain`, resolving imports, or triggering re-entrant SMC deadlocks.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU32, AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use runtime::context::GuestContext;

use crate::call_checker;
use crate::memory_events;
use crate::ntdll;

const DONT_RESOLVE_DLL_REFERENCES: u32 = 0x0000_0001;
const C86_META_MAGIC: u32 = 0x4d36_3843; // "C86M"
const C86_META_VERSION: u32 = 1;
const C86_META_VERSION_V2: u32 = 2;
const SHAPE_TRAMPOLINE_COUNT: usize = 32;
const AOT_FLAG_NATIVE_BODY: u32 = 1 << 0;
const C86_GLOBAL_FLAG_REQUIRES_RCPC2: u32 = 1 << 1;
const C86_GLOBAL_FLAG_REQUIRES_LSE: u32 = 1 << 2;
const C86_GLOBAL_FLAG_REQUIRES_LSE2: u32 = 1 << 3;
const C86_GLOBAL_FLAG_REQUIRES_RCPC3: u32 = 1 << 4;
const C86_GLOBAL_FLAG_REQUIRES_RCPC: u32 = 1 << 5;
const C86_GLOBAL_FLAG_TSO_DUAL_ST: u32 = 1 << 7;
const C86_ST_MAGIC: u32 = 0x5336_3843; // "C86S"
const C86_ST_VERSION_V1: u32 = 1;
/// Bit 32 of `AotModuleState::smc_epoch` (`AtomicU64`): set on ST -> MT transition.
/// Lower 32 bits remain the SMC invalidation counter so `_tso` guards ignore bit 32.
const TSO_MT_FLAG: u64 = 1u64 << 32;
const C86_GLOBAL_ISA_REQUIRED_MASK: u32 = C86_GLOBAL_FLAG_REQUIRES_RCPC
    | C86_GLOBAL_FLAG_REQUIRES_RCPC2
    | C86_GLOBAL_FLAG_REQUIRES_RCPC3
    | C86_GLOBAL_FLAG_REQUIRES_LSE
    | C86_GLOBAL_FLAG_REQUIRES_LSE2;
const STATUS_AOT_STRICT_FAILURE: i32 = 0xC000_0001u32 as i32; // STATUS_UNSUCCESSFUL

static AOT_STRICT_CACHE: AtomicU8 = AtomicU8::new(0); // 0=uninit, 1=false, 2=true
static AOT_DEBUG_CACHE: AtomicU8 = AtomicU8::new(0); // 0=uninit, 1=false, 2=true
static DISABLE_IC_CACHE: AtomicU8 = AtomicU8::new(0);
static DISABLE_TAIL_CHAIN: AtomicU8 = AtomicU8::new(0);
static TRACE_DEOPT_CACHE: AtomicU8 = AtomicU8::new(0);
static TRACE_TAIL_CACHE: AtomicU8 = AtomicU8::new(0);

fn env_flag_cached(cache: &AtomicU8, name: &[u8]) -> bool {
    let cached = cache.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let enabled = match windows_aarch64::config::environment_variable_ascii(name) {
        Some(val) => {
            let decoded = String::from_utf16_lossy(&val);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("yes")
        }
        None => false,
    };
    cache.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
    enabled
}

fn is_ic_cache_disabled() -> bool {
    env_flag_cached(&DISABLE_IC_CACHE, b"CROSS86_DISABLE_IC_CACHE")
}

fn is_tail_chain_disabled() -> bool {
    env_flag_cached(&DISABLE_TAIL_CHAIN, b"CROSS86_DISABLE_TAIL_CHAIN")
}

fn is_trace_deopt() -> bool {
    env_flag_cached(&TRACE_DEOPT_CACHE, b"CROSS86_AOT_TRACE_DEOPT")
}

fn is_trace_tail() -> bool {
    env_flag_cached(&TRACE_TAIL_CACHE, b"CROSS86_AOT_TRACE_TAIL")
}

/// Returns true when `CROSS86_AOT_DEBUG=1` (or `true`/`yes`) is set in the process environment.
/// Gates verbose per-hit diagnostic prints off the hot execution path.
fn is_aot_debug() -> bool {
    let cached = AOT_DEBUG_CACHE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let enabled = match windows_aarch64::config::environment_variable_ascii(b"CROSS86_AOT_DEBUG") {
        Some(val) => {
            let decoded = String::from_utf16_lossy(&val);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("yes")
        }
        None => false,
    };
    AOT_DEBUG_CACHE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
    enabled
}

/// Returns true when `CROSS86_AOT_STRICT=1` (or `true`/`yes`) is set in the process environment.
/// In strict mode, missing `.aot.dll` for a guest EXE, header/ABI/feature mismatches, or
/// zero AOT execution hits at termination abort loudly instead of silently falling back to JIT.
fn is_aot_strict() -> bool {
    let cached = AOT_STRICT_CACHE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let enabled = match windows_aarch64::config::environment_variable_ascii(b"CROSS86_AOT_STRICT") {
        Some(val) => {
            let decoded = String::from_utf16_lossy(&val);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("yes")
        }
        None => false,
    };
    AOT_STRICT_CACHE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
    enabled
}

fn strict_abort(reason: &str) -> ! {
    let mut msg = String::new();
    // INTENTIONAL: core::fmt::Write on String is infallible
    let _ = write!(&mut msg, "CROSS86_AOT_STRICT FATAL: {reason}");
    ntdll::debug_print(&msg);
    ntdll::terminate_process(STATUS_AOT_STRICT_FAILURE);
}

fn utf16_lossy_preview(slice: &[u16]) -> String {
    let mut out = String::with_capacity(slice.len());
    for &u in slice {
        if u == 0 {
            break;
        }
        if u < 0x80 {
            out.push(u as u8 as char);
        } else {
            out.push('?');
        }
    }
    out
}

/// Detect supported ARM64 ISA extensions on the current host, returning a bitmask
/// matching `C86_GLOBAL_FLAG_REQUIRES_*` in `.c86meta`.
///
/// Queries `windows_aarch64::host_features()` first (native Windows ARM64 + registry/EL1),
/// then ORs in Linux/Wine/QEMU EL0-emulated `ID_AA64ISAR0_EL1` / `ID_AA64ISAR1_EL1` /
/// `ID_AA64MMFR2_EL1` fields when running under Wine/Hangover so LSE/LSE2/RCPC/RCPC2/RCPC3
/// are detected accurately before any `.aot.dll` code is executed.
fn detect_host_isa_flags() -> u32 {
    let hf = windows_aarch64::host_features();
    let mut flags = 0u32;
    if hf.contains(backend_aarch64::HostFeatures::LSE) {
        flags |= C86_GLOBAL_FLAG_REQUIRES_LSE;
    }
    if hf.contains(backend_aarch64::HostFeatures::LSE2) {
        flags |= C86_GLOBAL_FLAG_REQUIRES_LSE2;
    }
    if hf.contains(backend_aarch64::HostFeatures::RCPC) {
        flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC;
    }
    if hf.contains(backend_aarch64::HostFeatures::RCPC2) {
        flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC2 | C86_GLOBAL_FLAG_REQUIRES_RCPC;
    }
    if hf.contains(backend_aarch64::HostFeatures::RCPC3) {
        flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC3
            | C86_GLOBAL_FLAG_REQUIRES_RCPC2
            | C86_GLOBAL_FLAG_REQUIRES_RCPC;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    if crate::ntdll::uses_wine_synchronous_notifications() {
        let isar0: u64;
        let isar1: u64;
        let mmfr2: u64;
        unsafe {
            core::arch::asm!(
                "mrs {0}, id_aa64isar0_el1",
                "mrs {1}, id_aa64isar1_el1",
                "mrs {2}, id_aa64mmfr2_el1",
                out(reg) isar0,
                out(reg) isar1,
                out(reg) mmfr2,
                options(nomem, nostack, preserves_flags)
            );
        }
        // ID_AA64ISAR0_EL1.Atomic [23:20]: >= 2 indicates FEAT_LSE
        if ((isar0 >> 20) & 0xf) >= 2 {
            flags |= C86_GLOBAL_FLAG_REQUIRES_LSE;
        }
        // ID_AA64ISAR1_EL1.LRCPC [23:20]: 1=RCPC, 2=RCPC2, 3=RCPC3
        let lrcpc = (isar1 >> 20) & 0xf;
        if lrcpc >= 1 {
            flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC;
        }
        if lrcpc >= 2 {
            flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC2;
        }
        if lrcpc >= 3 {
            flags |= C86_GLOBAL_FLAG_REQUIRES_RCPC3;
        }
        // ID_AA64MMFR2_EL1.AT [35:32]: >= 1 indicates FEAT_LSE2
        if ((mmfr2 >> 32) & 0xf) >= 1 {
            flags |= C86_GLOBAL_FLAG_REQUIRES_LSE2;
        }
    }
    flags
}

/// Verify that every ARM64 ISA extension required by `.c86meta` `header_flags` is present
/// in `host_flags`. Returns `Err(diagnostic)` listing the exact missing extensions so the
/// loader can reject the `.aot.dll` cleanly before executing any instruction (preventing `SIGILL`).
fn check_required_isa_features(header_flags: u32, host_flags: u32) -> Result<(), String> {
    let required = header_flags & C86_GLOBAL_ISA_REQUIRED_MASK;
    let missing = required & !host_flags;
    if missing == 0 {
        return Ok(());
    }
    let mut msg = String::new();
    let _ = write!(&mut msg, "AOT DLL requires unsupported ARM64 ISA feature(s): ");
    let mut first = true;
    for &(bit, name) in &[
        (C86_GLOBAL_FLAG_REQUIRES_LSE, "LSE"),
        (C86_GLOBAL_FLAG_REQUIRES_LSE2, "LSE2"),
        (C86_GLOBAL_FLAG_REQUIRES_RCPC, "RCPC"),
        (C86_GLOBAL_FLAG_REQUIRES_RCPC2, "RCPC2"),
        (C86_GLOBAL_FLAG_REQUIRES_RCPC3, "RCPC3"),
    ] {
        if (missing & bit) != 0 {
            if !first {
                let _ = write!(&mut msg, ", ");
            }
            let _ = write!(&mut msg, "{name}");
            first = false;
        }
    }
    let _ = write!(
        &mut msg,
        " (required={required:#x}, host={host_flags:#x})"
    );
    Err(msg)
}

const FAST_CACHE_SIZE: usize = 4096;

#[inline]
fn fast_cache_slot(rva: u32) -> usize {
    (((rva >> 4) ^ (rva >> 14)) as usize) & (FAST_CACHE_SIZE - 1)
}
const MAX_AOT_MODULES: usize = 64;

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum_length: u16,
    buffer: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct C86MetaHeader {
    magic: u32,
    version: u32,
    guest_image_base: u64,
    guest_image_size: u64,
    entry_count: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct C86MetaEntry {
    guest_rva: u32,
    guest_size: u32,
    flags: u32,
    reserved: u32,
    aot_fn: u64,
}

/// Phase 3.3 compact 12-byte `.c86meta` v2 entry (dispatches via `shape_trampolines[shape_id]`).
#[repr(C)]
#[derive(Clone, Copy)]
struct C86MetaEntryV2 {
    guest_rva: u32,
    aot_body_rva: u32,
    shape_id: u8,
    flags: u8,
    param_ret_desc: u16,
}

#[derive(Clone, Copy)]
enum C86MetaTable {
    V1 {
        entries_ptr: *const C86MetaEntry,
    },
    V2 {
        dll_base: u64,
        shape_trampolines: *const u64,
        entries_ptr: *const C86MetaEntryV2,
    },
}

/// Shared state layout passed to M1/M3 AOT functions via `__cross86_jit_to_aot_thunk`.
/// v2.1 (448 bytes, 16-byte aligned): repurposes index 23 (`_pad0`) as `smc_epoch_ptr`.
#[repr(C, align(16))]
pub(crate) struct MiniGuestState {
    gpr: [u64; 16],
    nzcv: u64,
    gs_base: u64,
    pf: u64,
    af: u64,
    next_rip: u64,
    image_slide: u64,
    df_step: u64,
    /// Pointer to `AotModuleState::smc_epoch` (`AtomicU64`), checked before direct AOT->AOT `BL`.
    smc_epoch_ptr: u64,
    xmm: [[u8; 16]; 16],
}

const _: () = {
    assert!(core::mem::size_of::<MiniGuestState>() == 0x1c0);
    assert!(core::mem::offset_of!(MiniGuestState, gpr) == 0x00);
    assert!(core::mem::offset_of!(MiniGuestState, nzcv) == 0x80);
    assert!(core::mem::offset_of!(MiniGuestState, xmm) == 0xc0);
};


/// Phase 5.4: `.c86deps` v2 binary per-4KB-page dependency index entry (12 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct C86DepsPageEntry {
    guest_page_idx: u32,
    start_off: u32,
    count: u32,
}

/// Zero-allocation view into a loaded `.aot.dll`'s `.c86deps` v2 section (`C86D`, version=2).
#[derive(Clone, Copy)]
struct C86DepsV2 {
    pages_ptr: *const C86DepsPageEntry,
    num_pages: usize,
    indices_ptr: *const u32,
    num_indices: usize,
}
unsafe impl Send for C86DepsV2 {}
unsafe impl Sync for C86DepsV2 {}

impl C86DepsV2 {
    unsafe fn parse(base: *const u8, size: usize) -> Option<Self> {
        if base.is_null() || size < 16 {
            return None;
        }
        unsafe {
            let magic = core::slice::from_raw_parts(base, 4);
            if magic != b"C86D" {
                return None;
            }
            let version = base.add(4).cast::<u32>().read_unaligned();
            if version != 2 {
                return None;
            }
            let num_pages = base.add(8).cast::<u32>().read_unaligned() as usize;
            let num_indices = base.add(12).cast::<u32>().read_unaligned() as usize;
            let pages_bytes = num_pages.checked_mul(12)?;
            let indices_bytes = num_indices.checked_mul(4)?;
            let total = 16usize.checked_add(pages_bytes)?.checked_add(indices_bytes)?;
            if total > size {
                return None;
            }
            Some(Self {
                pages_ptr: base.add(16).cast::<C86DepsPageEntry>(),
                num_pages,
                indices_ptr: base.add(16 + pages_bytes).cast::<u32>(),
                num_indices,
            })
        }
    }

    /// O(log P) binary search for dependent `.c86meta` entry indices on `guest_page_idx`.
    fn indices_for_page(&self, guest_page_idx: u32) -> &[u32] {
        let pages = unsafe { core::slice::from_raw_parts(self.pages_ptr, self.num_pages) };
        let Ok(pos) = pages.binary_search_by_key(&guest_page_idx, |e| e.guest_page_idx) else {
            return &[];
        };
        let entry = pages[pos];
        let start = entry.start_off as usize;
        let end = start.saturating_add(entry.count as usize);
        if end > self.num_indices {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.indices_ptr.add(start), entry.count as usize) }
    }
}

static AOT_SMC_PATCHED_ENTRIES: AtomicU64 = AtomicU64::new(0);
static AOT_SMC_PATCH_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Phase 5.4 (S3-validated) + Phase 6.3 (Unknown #117 W^X serialization):
/// Atomically patch the first 4-byte AArch64 instruction of an invalidated AOT entry to
/// `RET` (`0xD65F03C0`) with `dc cvau; dsb ish; ic ivau; dsb ish; isb`.
/// Serialized by `AOT_SMC_PATCH_LOCK` so concurrent invalidations on the same 4 KB `.text`
/// page can never observe `old_prot == PAGE_EXECUTE_READWRITE` and leave a page permanently RWX.
unsafe fn patch_aot_entry_ret(fn_ptr: u64) -> bool {
    if fn_ptr == 0 || (fn_ptr & 3) != 0 {
        return false;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const INSN_RET: u32 = 0xD65F_03C0;
    while AOT_SMC_PATCH_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let page = (fn_ptr & !0xFFF) as *mut core::ffi::c_void;
    let patched = if let Ok(old_prot) = ntdll::protect(page, 4096, PAGE_EXECUTE_READWRITE) {
        let insn_ptr = fn_ptr as *const core::sync::atomic::AtomicU32;
        unsafe {
            (*insn_ptr).store(INSN_RET, Ordering::Release);
            core::arch::asm!(
                "dc cvau, {p}",
                "dsb ish",
                "ic ivau, {p}",
                "dsb ish",
                "isb",
                p = in(reg) fn_ptr,
                options(nostack, preserves_flags)
            );
        }
        let restore_prot = if old_prot == PAGE_EXECUTE_READWRITE {
            PAGE_EXECUTE_READ
        } else {
            old_prot
        };
        let _ = ntdll::protect(page, 4096, restore_prot);
        AOT_SMC_PATCHED_ENTRIES.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    };
    AOT_SMC_PATCH_LOCK.store(false, Ordering::Release);
    patched
}

/// Phase 5 / Tier 7: Process-global multi-threaded / shared-memory state.
/// Starts `false` (`SINGLE_THREADED`). Atomically flips to `true` (`MULTI_THREADED`)
/// before any second thread or writable shared section becomes observable.
static PROCESS_MULTI_THREADED: AtomicBool = AtomicBool::new(false);
static AOT_ST_PATCHED_ENTRIES: AtomicU64 = AtomicU64::new(0);
static AOT_ST_DISPATCH_HITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn is_multi_threaded() -> bool {
    PROCESS_MULTI_THREADED.load(Ordering::Acquire)
}

/// Parse optional `.c86st` v1 section into an O(1) `entry_count`-sized RVA table
/// (`0` = no `_st` variant; non-zero = RVA of `#{sym}_st`).
unsafe fn parse_c86st_v1(base: *const u8, size: usize, entry_count: usize) -> Option<Box<[u32]>> {
    if base.is_null() || size < 16 || entry_count == 0 {
        return None;
    }
    unsafe {
        let magic = base.cast::<u32>().read_unaligned();
        let version = base.add(4).cast::<u32>().read_unaligned();
        let count = base.add(8).cast::<u32>().read_unaligned() as usize;
        if magic != C86_ST_MAGIC || version != C86_ST_VERSION_V1 || count == 0 {
            return None;
        }
        let needed = 16usize.checked_add(count.checked_mul(8)?)?;
        if needed > size {
            return None;
        }
        let mut rvas = alloc::vec![0u32; entry_count];
        let mut loaded = 0usize;
        for i in 0..count {
            let off = 16 + i * 8;
            let meta_idx = base.add(off).cast::<u32>().read_unaligned() as usize;
            let st_rva = base.add(off + 4).cast::<u32>().read_unaligned();
            if meta_idx < entry_count && st_rva != 0 {
                rvas[meta_idx] = st_rva;
                loaded += 1;
            }
        }
        if loaded == 0 {
            None
        } else {
            Some(rvas.into_boxed_slice())
        }
    }
}

/// Phase 5 / Tier 7: Atomically patch the first instruction of an `_st` AOT entry
/// to an AArch64 unconditional branch `B <tso_fn_ptr>` (or `RET` if out of ±128 MiB range),
/// serialized by `AOT_SMC_PATCH_LOCK` for W^X safety.
unsafe fn patch_aot_entry_branch(st_fn_ptr: u64, tso_fn_ptr: u64) -> bool {
    if st_fn_ptr == 0 || (st_fn_ptr & 3) != 0 || tso_fn_ptr == 0 || (tso_fn_ptr & 3) != 0 {
        return false;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const INSN_RET: u32 = 0xD65F_03C0;
    let delta_bytes = (tso_fn_ptr as i64).wrapping_sub(st_fn_ptr as i64);
    let delta_insns = delta_bytes >> 2;
    let patch_insn: u32 = if (-(1i64 << 25)..(1i64 << 25)).contains(&delta_insns) {
        0x1400_0000u32 | ((delta_insns as u32) & 0x03FF_FFFF)
    } else {
        INSN_RET
    };
    while AOT_SMC_PATCH_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let page = (st_fn_ptr & !0xFFF) as *mut core::ffi::c_void;
    let patched = if let Ok(old_prot) = ntdll::protect(page, 4096, PAGE_EXECUTE_READWRITE) {
        let insn_ptr = st_fn_ptr as *const core::sync::atomic::AtomicU32;
        unsafe {
            (*insn_ptr).store(patch_insn, Ordering::Release);
            core::arch::asm!(
                "dc cvau, {p}",
                "dsb ish",
                "ic ivau, {p}",
                "dsb ish",
                "isb",
                p = in(reg) st_fn_ptr,
                options(nostack, preserves_flags)
            );
        }
        let restore_prot = if old_prot == PAGE_EXECUTE_READWRITE {
            PAGE_EXECUTE_READ
        } else {
            old_prot
        };
        let _ = ntdll::protect(page, 4096, restore_prot);
        AOT_ST_PATCHED_ENTRIES.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    };
    AOT_SMC_PATCH_LOCK.store(false, Ordering::Release);
    patched
}

/// Phase 5 / Tier 7: Atomically transition the process from `SINGLE_THREADED` to `MULTI_THREADED`.
/// Idempotent (runs once per process). Sets `TSO_MT_FLAG` (bit 32 of `smc_epoch`) on every loaded
/// AOT module, clears dispatch caches, and W^X-patches every `_st` entry to `B #fn_tso`.
pub fn transition_to_multi_threaded(reason: &str) {
    if PROCESS_MULTI_THREADED.swap(true, Ordering::AcqRel) {
        return;
    }
    clear_direct_ec_cache();
    invalidate_ic_cache_direct_ec_entries(None);
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    let mut modules_touched: usize = 0;
    let mut patched_now: usize = 0;
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        let Some(ref m) = slot.aot else {
            continue;
        };
        modules_touched += 1;
        m.smc_epoch.fetch_or(TSO_MT_FLAG, Ordering::AcqRel);
        for cslot in m.fast_cache.iter() {
            cslot.store(0, Ordering::Release);
        }
        if let Some(ref st_rvas) = m.st_rvas {
            for (idx, &st_rva) in st_rvas.iter().enumerate() {
                if st_rva == 0 {
                    continue;
                }
                let st_va = m.dll_base.wrapping_add(st_rva as u64);
                let tso_va = match m.table {
                    C86MetaTable::V1 { entries_ptr } => {
                        let e = unsafe { entries_ptr.add(idx).read() };
                        if (e.flags & AOT_FLAG_NATIVE_BODY) != 0 { e.aot_fn } else { 0 }
                    }
                    C86MetaTable::V2 { dll_base, entries_ptr, .. } => {
                        let e = unsafe { entries_ptr.add(idx).read() };
                        if e.aot_body_rva != 0 { dll_base.wrapping_add(e.aot_body_rva as u64) } else { 0 }
                    }
                };
                if tso_va != 0 && unsafe { patch_aot_entry_branch(st_va, tso_va) } {
                    patched_now += 1;
                }
            }
        }
    }
    let mut msg = String::new();
    let _ = write!(
        &mut msg,
        "AOT TSO ST->MT transition: reason={} modules={} patched_st_entries={} st_hits_before={}",
        reason,
        modules_touched,
        patched_now,
        AOT_ST_DISPATCH_HITS.load(Ordering::Relaxed)
    );
    ntdll::debug_print(&msg);
}

struct AotModuleState {
    guest_base: u64,
    guest_size: u64,
    image_slide: u64,
    dll_base: u64,
    dll_end: u64,
    pdata_rva: u32,
    pdata_size: u32,
    deopt_table: Option<Box<[u8]>>,
    table: C86MetaTable,
    entry_count: usize,
    native_count: usize,
    /// Monotonically incremented on any SMC invalidation overlapping this module (M3.3c).
    smc_epoch: AtomicU64,
    /// Phase 5.4: Optional `.c86deps` v2 binary per-4KB-page dependency index.
    deps: Option<C86DepsV2>,
    /// Phase 5 / Tier 7: Optional O(1) `.c86st` table mapping `meta_idx -> st_body_rva`.
    st_rvas: Option<Box<[u32]>>,
    /// Atomic per-entry SMC invalidation bitset (1 bit per `.c86meta` entry; 1 = invalidated).
    invalid_bits: Box<[AtomicU64]>,
    /// Lock-free 4096-entry direct-mapped cache: `(rva as u64) | (((idx + 1) as u64) << 32)`.
    fast_cache: Box<[AtomicU64]>,
    /// Checkpoint v64 (Unknown #201 + #202): Address of exported `@c86_ic_cache_v2`
    /// (`[32768 x i64]` = 2048 sets x 4 ways x 4-u64 seqlock slots = 256 KB) in `.aot.dll`, or 0.
    ic_cache_addr: u64,
    /// True if `.aot.dll` exported `@c86_ic_deopt_call_handler_ptr` and was patched with
    /// `#cross86_aot_ic_deopt_call`, enabling anchor-protected IC caching of `has_deopt` entries.
    has_ic_deopt_handler: bool,
    /// Checkpoint v65 (Unknown #203): True if `.aot.dll` exported `@c86_ic_ec_call_handler_ptr`
    /// and was patched with `#cross86_aot_ic_ec_call`, enabling direct ARM64EC IC caching.
    has_ic_ec_handler: bool,
}

const IC_CACHE_SETS: usize = 2048;
const IC_CACHE_WAYS: usize = 4;
static IC_VICTIM_CTR: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn ic_cache_set_index(guest_rip: u64) -> usize {
    (((guest_rip >> 4) ^ (guest_rip >> 13)) & ((IC_CACHE_SETS as u64) - 1)) as usize
}

/// Checkpoint v64 (Unknown #201 + #202): Lock-free 4-way set-associative seqlock publication
/// with round-robin victim replacement into `@c86_ic_cache_v2`.
/// Slot layout: `[guest_rip, tramp, body | has_deopt_bit, seqlock_seq]`.
/// `seqlock_seq` even = quiescent, odd = writer active. Readers validate `seq1 == seq2 &&
/// rip == target_rip` across `ldar` + `dmb ishld` (zero torn reads, zero startup saturation).
fn populate_ic_cache_slot(
    ic_cache_addr: u64,
    target_rip: u64,
    tramp: u64,
    body: u64,
    has_deopt: bool,
) {
    if ic_cache_addr == 0 || target_rip <= 1 || tramp == 0 {
        return;
    }
    let set = ic_cache_set_index(target_rip);
    let set_base = (ic_cache_addr as *const AtomicU64).wrapping_add(set * IC_CACHE_WAYS * 4);
    let mut empty_way: Option<usize> = None;
    for way in 0..IC_CACHE_WAYS {
        let base = set_base.wrapping_add(way * 4);
        let cur = unsafe { (&*base).load(Ordering::Relaxed) };
        if cur == target_rip {
            return;
        }
        if (cur == 0 || cur == 1) && empty_way.is_none() {
            empty_way = Some(way);
        }
    }
    let chosen_way = empty_way.unwrap_or_else(|| {
        IC_VICTIM_CTR.fetch_add(1, Ordering::Relaxed) & (IC_CACHE_WAYS - 1)
    });
    let base = set_base.wrapping_add(chosen_way * 4);
    let seq_atom = unsafe { &*base.add(3) };
    let seq = seq_atom.load(Ordering::Acquire);
    if (seq & 1) != 0 {
        return;
    }
    if seq_atom
        .compare_exchange(seq, seq.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    // `body` is either 0 (V1) or an ARM64 function pointer (4-byte aligned, bit 0 == 0).
    let body_tagged = (body & !1u64) | u64::from(has_deopt);
    unsafe {
        (&*base).store(target_rip, Ordering::Relaxed);
        (&*base.add(1)).store(tramp, Ordering::Relaxed);
        (&*base.add(2)).store(body_tagged, Ordering::Relaxed);
    }
    seq_atom.store(seq.wrapping_add(2), Ordering::Release);
}

/// Bit 1 of `@c86_ic_cache_v2` `slot[2]` (`body_raw`): marks a direct ARM64EC cross-DLL target.
const IC_BODY_FLAG_DIRECT_EC: u64 = 1 << 1;

/// Checkpoint v65 (Unknown #203): Publish a verified direct ARM64EC cross-DLL target
/// (`ec_target_tagged`, with bit 0 = `pending_rbx_home_write`) into the caller module's
/// `@c86_ic_cache_v2` using the same lock-free 4-way seqlock protocol (`body_raw = 2`).
fn populate_ic_cache_direct_ec_slot(
    ic_cache_addr: u64,
    target_rip: u64,
    ec_target_tagged: u64,
) {
    if ic_cache_addr == 0 || target_rip <= 1 || (ec_target_tagged & !1u64) == 0 {
        return;
    }
    let set = ic_cache_set_index(target_rip);
    let set_base = (ic_cache_addr as *const AtomicU64).wrapping_add(set * IC_CACHE_WAYS * 4);
    let mut empty_way: Option<usize> = None;
    for way in 0..IC_CACHE_WAYS {
        let base = set_base.wrapping_add(way * 4);
        let cur = unsafe { (&*base).load(Ordering::Relaxed) };
        if cur == target_rip {
            return;
        }
        if (cur == 0 || cur == 1) && empty_way.is_none() {
            empty_way = Some(way);
        }
    }
    let chosen_way = empty_way.unwrap_or_else(|| {
        IC_VICTIM_CTR.fetch_add(1, Ordering::Relaxed) & (IC_CACHE_WAYS - 1)
    });
    let base = set_base.wrapping_add(chosen_way * 4);
    let seq_atom = unsafe { &*base.add(3) };
    let seq = seq_atom.load(Ordering::Acquire);
    if (seq & 1) != 0 {
        return;
    }
    if seq_atom
        .compare_exchange(seq, seq.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    unsafe {
        (&*base).store(target_rip, Ordering::Relaxed);
        (&*base.add(1)).store(ec_target_tagged, Ordering::Relaxed);
        (&*base.add(2)).store(IC_BODY_FLAG_DIRECT_EC, Ordering::Relaxed);
    }
    seq_atom.store(seq.wrapping_add(2), Ordering::Release);
}

/// Checkpoint v65 (Unknown #203): Tombstone cached direct ARM64EC entries in every loaded AOT
/// module's `@c86_ic_cache_v2` whenever `invalidate_range` or `transition_to_multi_threaded`
/// clears `DIRECT_EC_CACHE` (guarantees soundness under `FreeLibrary` / DLL remap).
fn invalidate_ic_cache_direct_ec_entries(range: Option<(u64, u64)>) {
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    let total_slots = IC_CACHE_SETS * IC_CACHE_WAYS;
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        let Some(ref m) = slot.aot else {
            continue;
        };
        if m.ic_cache_addr == 0 || !m.has_ic_ec_handler {
            continue;
        }
        let base_ptr = m.ic_cache_addr as *const AtomicU64;
        for idx in 0..total_slots {
            let entry = base_ptr.wrapping_add(idx * 4);
            let body_raw = unsafe { (&*entry.add(2)).load(Ordering::Relaxed) };
            if (body_raw & IC_BODY_FLAG_DIRECT_EC) == 0 {
                continue;
            }
            let key = unsafe { (&*entry).load(Ordering::Relaxed) };
            if key <= 1 {
                continue;
            }
            let ec_addr = unsafe { (&*entry.add(1)).load(Ordering::Relaxed) } & !1u64;
            let matches = match range {
                None => true,
                Some((start, end)) => (key >= start && key < end) || (ec_addr >= start && ec_addr < end),
            };
            if !matches {
                continue;
            }
            let seq_atom = unsafe { &*entry.add(3) };
            let seq = seq_atom.load(Ordering::Acquire);
            if (seq & 1) == 0
                && seq_atom
                    .compare_exchange(seq, seq.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                unsafe { (&*entry).store(1, Ordering::Relaxed) };
                seq_atom.store(seq.wrapping_add(2), Ordering::Release);
            }
        }
    }
}

/// Resolve the caller module's `(ic_cache_addr, has_ic_ec_handler)` from `st.smc_epoch_ptr`.
fn ic_cache_for_smc_epoch_ptr(smc_epoch_ptr: u64) -> Option<(u64, bool)> {
    if smc_epoch_ptr == 0 {
        return None;
    }
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        let Some(ref m) = slot.aot else {
            continue;
        };
        let m_smc = (&m.smc_epoch) as *const AtomicU64 as u64;
        if m_smc == smc_epoch_ptr {
            return Some((m.ic_cache_addr, m.has_ic_ec_handler));
        }
    }
    None
}

/// Phase C1 + Unknown #162 + v64: Race-free seqlock tombstone (`guest_rip -> 1`)
/// across all 4 ways in its set.
fn tombstone_ic_cache_slot(ic_cache_addr: u64, guest_rip: u64) {
    if ic_cache_addr == 0 || guest_rip <= 1 {
        return;
    }
    let set = ic_cache_set_index(guest_rip);
    let set_base = (ic_cache_addr as *const AtomicU64).wrapping_add(set * IC_CACHE_WAYS * 4);
    for way in 0..IC_CACHE_WAYS {
        let base = set_base.wrapping_add(way * 4);
        let rip_atom = unsafe { &*base };
        let seq_atom = unsafe { &*base.add(3) };
        for _attempt in 0..64 {
            let seq = seq_atom.load(Ordering::Acquire);
            if (seq & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            if rip_atom.load(Ordering::Relaxed) != guest_rip {
                break;
            }
            if seq_atom
                .compare_exchange(seq, seq.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                if rip_atom.load(Ordering::Relaxed) == guest_rip {
                    rip_atom.store(1, Ordering::Relaxed);
                }
                seq_atom.store(seq.wrapping_add(2), Ordering::Release);
                break;
            }
        }
    }
}

struct ModuleRegistrySlot {
    guest_base: u64,
    guest_end: u64,
    /// `Some(state)` if a companion `.aot.dll` loaded; `None` is a negative cache entry.
    aot: Option<AotModuleState>,
}

const NULL_SLOT: AtomicPtr<ModuleRegistrySlot> = AtomicPtr::new(core::ptr::null_mut());
static AOT_MODULES: [AtomicPtr<ModuleRegistrySlot>; MAX_AOT_MODULES] = [NULL_SLOT; MAX_AOT_MODULES];
static AOT_MODULE_COUNT: AtomicUsize = AtomicUsize::new(0);
static AOT_REGISTRY_LOCK: AtomicBool = AtomicBool::new(false);

static AOT_LOADED_COUNT: AtomicUsize = AtomicUsize::new(0);
static AOT_NEG_CACHED_COUNT: AtomicUsize = AtomicUsize::new(0);
static AOT_NATIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

static AOT_PROFILE_CACHE: AtomicU8 = AtomicU8::new(0); // 0=uninit, 1=false, 2=true
const PROF_SLOTS: usize = 64;
static PROF_HIT_RIP: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_HIT_CNT: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_EXT_RIP: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];
static PROF_EXT_CNT: [AtomicU64; PROF_SLOTS] = [const { AtomicU64::new(0) }; PROF_SLOTS];

fn is_aot_profile() -> bool {
    let cached = AOT_PROFILE_CACHE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let enabled = match windows_aarch64::config::environment_variable_ascii(b"CROSS86_AOT_PROFILE") {
        Some(val) => {
            let decoded = String::from_utf16_lossy(&val);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("yes")
        }
        None => false,
    };
    AOT_PROFILE_CACHE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
    enabled
}

fn prof_inc(rips: &[AtomicU64; PROF_SLOTS], cnts: &[AtomicU64; PROF_SLOTS], rip: u64) {
    if rip == 0 { return; }
    let start = ((rip >> 4) as usize) & (PROF_SLOTS - 1);
    for off in 0..PROF_SLOTS {
        let idx = (start + off) & (PROF_SLOTS - 1);
        let cur = rips[idx].load(Ordering::Relaxed);
        if cur == rip {
            cnts[idx].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if cur == 0 && rips[idx].compare_exchange(0, rip, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            cnts[idx].fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
}

fn dump_aot_profile(tag: &str) {
    let mut hits: Vec<(u64, u64)> = (0..PROF_SLOTS)
        .filter_map(|i| {
            let r = PROF_HIT_RIP[i].load(Ordering::Relaxed);
            let c = PROF_HIT_CNT[i].load(Ordering::Relaxed);
            if r != 0 && c > 0 { Some((c, r)) } else { None }
        })
        .collect();
    hits.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut exts: Vec<(u64, u64)> = (0..PROF_SLOTS)
        .filter_map(|i| {
            let r = PROF_EXT_RIP[i].load(Ordering::Relaxed);
            let c = PROF_EXT_CNT[i].load(Ordering::Relaxed);
            if r != 0 && c > 0 { Some((c, r)) } else { None }
        })
        .collect();
    exts.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut msg = String::new();
    let _ = write!(&mut msg, "AOT_PROFILE[{tag}] top_hits=");
    for (c, r) in hits.iter().take(10) {
        let _ = write!(&mut msg, "{r:#x}:{c} ");
    }
    let _ = write!(&mut msg, "| top_ext_calls=");
    for (c, r) in exts.iter().take(10) {
        let _ = write!(&mut msg, "{r:#x}:{c} ");
    }
    ntdll::debug_print(&msg);

    // Phase D2: Emit ASLR-independent RVA-normalized profile line consumable directly by
    // `cross86_aot --pgo-profile=<log>` for hot/cold shard opt-level tiering.
    let mod_count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    if mod_count > 0 && !hits.is_empty() {
        let mut rva_msg = String::new();
        let mut emitted = 0usize;
        for (c, r) in hits.iter().take(64) {
            for i in 0..mod_count {
                let ptr = AOT_MODULES[i].load(Ordering::Acquire);
                if ptr.is_null() {
                    continue;
                }
                let slot = unsafe { &*ptr };
                if slot.aot.is_some() && *r >= slot.guest_base && *r < slot.guest_end {
                    let rva = (*r - slot.guest_base) as u32;
                    if emitted == 0 {
                        let _ = write!(&mut rva_msg, "AOT_PROFILE_RVA[{tag}] ");
                    }
                    let _ = write!(&mut rva_msg, "{rva:#x}:{c} ");
                    emitted += 1;
                    break;
                }
            }
        }
        if emitted > 0 {
            ntdll::debug_print(&rva_msg);
        }
    }
}

/// Checkpoint v60: Normalize a guest RIP using `image_slide` into a pure PE RVA when the
/// address falls within standard 64-bit PE image bases (`0x140000000` EXE / `0x180000000` DLL)
/// so `aot.entry`, `aot.ext_call`, and `aot.ext_call.jit_fallback` RVAs match `aot.v2_fn@0x<rva>`.
#[inline]
fn normalize_trace_rva(rip: u64, image_slide: u64) -> u32 {
    let unslid = rip.wrapping_sub(image_slide);
    if (0x1_4000_0000..0x1_6000_0000).contains(&unslid) {
        (unslid - 0x1_4000_0000) as u32
    } else if (0x1_8000_0000..0x1_a000_0000).contains(&unslid) {
        (unslid - 0x1_8000_0000) as u32
    } else {
        unslid as u32
    }
}

static AOT_EXEC_HITS: AtomicU64 = AtomicU64::new(0);
static AOT_FAST_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static AOT_SMC_INVALIDATIONS: AtomicU64 = AtomicU64::new(0);
static AOT_DEOPT_HITS: AtomicU64 = AtomicU64::new(0);
static AOT_DEOPT_DEMOTED: AtomicU64 = AtomicU64::new(0);
const HOT_DEOPT_TABLE_SIZE: usize = 256;
const DEFAULT_HOT_DEOPT_THRESHOLD: u32 = 16;
static HOT_DEOPT_THRESHOLD_CACHE: AtomicU64 = AtomicU64::new(u64::MAX); // u64::MAX = uninit
static HOT_DEOPT_KEYS: [AtomicU64; HOT_DEOPT_TABLE_SIZE] = [const { AtomicU64::new(0) }; HOT_DEOPT_TABLE_SIZE];
static HOT_DEOPT_COUNTS: [AtomicU32; HOT_DEOPT_TABLE_SIZE] = [const { AtomicU32::new(0) }; HOT_DEOPT_TABLE_SIZE];

/// Phase B2: Parsed side-by-side `.c86policy` per-game/app TSO override file.
///
/// Format (UTF-8 lines, `#` comments allowed):
///   strict_rva=0x12340
///   strict_rva=0x12340,0x56780
///   demote_threshold=8
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct C86Policy {
    pub(crate) strict_rvas: Vec<u32>,
    pub(crate) demote_threshold: Option<u32>,
}

pub(crate) fn parse_c86policy_text(text: &str) -> C86Policy {
    let mut policy = C86Policy::default();
    for raw_line in text.lines() {
        let line = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        }
        .trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if key.eq_ignore_ascii_case("strict_rva") {
            for tok in val.split(',') {
                let t = tok.trim();
                let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
                if let Ok(rva) = u32::from_str_radix(hex, 16) {
                    if !policy.strict_rvas.contains(&rva) {
                        policy.strict_rvas.push(rva);
                    }
                }
            }
        } else if key.eq_ignore_ascii_case("demote_threshold") {
            if let Ok(n) = val.parse::<u32>() {
                policy.demote_threshold = Some(n);
            }
        }
    }
    policy
}

fn load_c86policy_for_module(full_path: &[u16]) -> Option<C86Policy> {
    let mut candidates: Vec<Vec<u16>> = Vec::new();
    if let Some(env_path) = windows_aarch64::config::environment_variable_ascii(b"CROSS86_TSO_POLICY") {
        let trimmed: Vec<u16> = env_path
            .into_iter()
            .take_while(|&c| c != 0)
            .collect();
        if !trimmed.is_empty() {
            candidates.push(trimmed);
        }
    }
    let suffix: [u16; 10] = [
        b'.' as u16, b'c' as u16, b'8' as u16, b'6' as u16, b'p' as u16,
        b'o' as u16, b'l' as u16, b'i' as u16, b'c' as u16, b'y' as u16,
    ];
    let clean_full: Vec<u16> = full_path.iter().copied().take_while(|&c| c != 0).collect();
    if !clean_full.is_empty() {
        let mut c1 = clean_full.clone();
        c1.extend_from_slice(&suffix);
        candidates.push(c1);
        if ends_with_ascii_ci(&clean_full, b".exe") || ends_with_ascii_ci(&clean_full, b".dll") {
            let mut c2 = clean_full[..clean_full.len() - 4].to_vec();
            c2.extend_from_slice(&suffix);
            candidates.push(c2);
        }
    }
    for cand in candidates {
        if let Some(bytes) = ntdll::read_file_to_vec(&cand, 64 * 1024) {
            if let Ok(text) = core::str::from_utf8(&bytes) {
                return Some(parse_c86policy_text(text));
            }
        }
    }
    None
}

static TSO_WATCHDOG_MS_CACHE: AtomicU64 = AtomicU64::new(u64::MAX);

/// Phase B2: Optional runtime spin/livelock watchdog (`CROSS86_TSO_WATCHDOG_MS`).
/// Default 0 (disabled, zero overhead). When > 0, any single AOT call whose wall time
/// exceeds this threshold auto-demotes its entry back to strict JIT.
fn tso_watchdog_ms() -> u64 {
    let cached = TSO_WATCHDOG_MS_CACHE.load(Ordering::Relaxed);
    if cached != u64::MAX {
        return cached;
    }
    let val: u64 = match windows_aarch64::config::environment_variable_ascii(
        b"CROSS86_TSO_WATCHDOG_MS",
    ) {
        Some(raw) => {
            let decoded = String::from_utf16_lossy(&raw);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == ' ');
            trimmed.parse::<u64>().unwrap_or(0)
        }
        None => 0,
    };
    TSO_WATCHDOG_MS_CACHE.store(val, Ordering::Relaxed);
    val
}

fn hot_deopt_demote_threshold() -> u32 {
    let cached = HOT_DEOPT_THRESHOLD_CACHE.load(Ordering::Relaxed);
    if cached != u64::MAX {
        return cached as u32;
    }
    let val: u32 = match windows_aarch64::config::environment_variable_ascii(
        b"CROSS86_AOT_DEOPT_DEMOTE_THRESHOLD",
    ) {
        Some(raw) => {
            let decoded = String::from_utf16_lossy(&raw);
            let trimmed = decoded.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
            trimmed.parse::<u32>().unwrap_or(DEFAULT_HOT_DEOPT_THRESHOLD)
        }
        None => DEFAULT_HOT_DEOPT_THRESHOLD,
    };
    HOT_DEOPT_THRESHOLD_CACHE.store(val as u64, Ordering::Relaxed);
    val
}

/// Unknown #162: Permanently demote an AOT entry back to JIT by marking its `.c86meta`
/// slot invalid in `m.invalid_bits` and evicting any matching `fast_cache` entry.
fn demote_aot_entry(entry_rip: u64) -> bool {
    if entry_rip == 0 {
        return false;
    }
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        if entry_rip < slot.guest_base || entry_rip >= slot.guest_end {
            continue;
        }
        let Some(ref m) = slot.aot else {
            return false;
        };
        let rva = (entry_rip - m.guest_base) as u32;
        let idx = match m.table {
            C86MetaTable::V1 { entries_ptr } => {
                let entries = unsafe { core::slice::from_raw_parts(entries_ptr, m.entry_count) };
                entries.binary_search_by_key(&rva, |e| e.guest_rva).ok()
            }
            C86MetaTable::V2 { entries_ptr, .. } => {
                let entries = unsafe { core::slice::from_raw_parts(entries_ptr, m.entry_count) };
                entries.binary_search_by_key(&rva, |e| e.guest_rva).ok()
            }
        };
        let Some(idx) = idx else {
            return false;
        };
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        let prev = m.invalid_bits[word].fetch_or(mask, Ordering::Release);
        let cslot_idx = fast_cache_slot(rva);
        let cached = m.fast_cache[cslot_idx].load(Ordering::Acquire);
        if cached != 0 && (cached as u32) == rva {
            let _ = m.fast_cache[cslot_idx].compare_exchange(
                cached,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        tombstone_ic_cache_slot(m.ic_cache_addr, entry_rip);
        if (prev & mask) == 0 {
            AOT_DEOPT_DEMOTED.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        return false;
    }
    false
}

/// Unknown #162: Record a deopt for `entry_rip` and auto-demote it once its deopt count
/// reaches `hot_deopt_demote_threshold()` (default 16). Prevents 1M+ deopt storms on
/// hot guest functions containing unlifted instructions (e.g. KittyToy / AIO Graphics).
fn record_deopt_and_maybe_demote(entry_rip: u64, target_rip: u64) {
    let threshold = hot_deopt_demote_threshold();
    if threshold == 0 || entry_rip == 0 {
        return;
    }
    let start = (((entry_rip >> 4) ^ (entry_rip >> 13)) as usize) & (HOT_DEOPT_TABLE_SIZE - 1);
    for probe in 0..8 {
        let idx = (start + probe) & (HOT_DEOPT_TABLE_SIZE - 1);
        let cur = HOT_DEOPT_KEYS[idx].load(Ordering::Relaxed);
        if cur == entry_rip {
            let cnt = HOT_DEOPT_COUNTS[idx].fetch_add(1, Ordering::Relaxed) + 1;
            if cnt == threshold && demote_aot_entry(entry_rip) {
                crate::aot_trace::record_instant(
                    crate::aot_trace::TraceCategory::HotDeoptDemote,
                    (entry_rip & 0xffff_ffff) as u32,
                    entry_rip,
                    u64::from(cnt),
                );
                let mut msg = String::new();
                let _ = write!(
                    &mut msg,
                    "AOT hot-deopt demoted entry={:#x} after {} deopts (last target_rip={:#x})",
                    entry_rip, cnt, target_rip
                );
                ntdll::debug_print(&msg);
            }
            return;
        }
        if cur == 0
            && HOT_DEOPT_KEYS[idx]
                .compare_exchange(0, entry_rip, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            let cnt = HOT_DEOPT_COUNTS[idx].fetch_add(1, Ordering::Relaxed) + 1;
            if cnt == threshold && demote_aot_entry(entry_rip) {
                let mut msg = String::new();
                let _ = write!(
                    &mut msg,
                    "AOT hot-deopt demoted entry={:#x} after {} deopts (last target_rip={:#x})",
                    entry_rip, cnt, target_rip
                );
                ntdll::debug_print(&msg);
            }
            return;
        }
    }
}
static AOT_EXT_CALLS: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" {
    #[link_name = "#__cross86_jit_to_aot_thunk"]
    fn jit_to_aot_thunk(aot_fn: u64, state: *mut MiniGuestState, thunk_sp_out: *mut u64);
    #[link_name = "#__cross86_jit_to_aot_shape_thunk"]
    fn jit_to_aot_shape_thunk(
        trampoline: u64,
        state: *mut MiniGuestState,
        body_fn: u64,
        thunk_sp_out: *mut u64,
    );
    #[link_name = "#__cross86_deopt_trampoline"]
    fn cross86_deopt_trampoline();
    #[link_name = "#__cross86_aot_to_jit_bridge"]
    fn cross86_aot_to_jit_bridge();
    #[link_name = "#__cross86_aot_to_jit_resume_bridge"]
    fn cross86_aot_to_jit_resume_bridge();
    #[link_name = "#__cross86_aot_call_arm64ec"]
    fn cross86_aot_call_arm64ec(ec_target: u64, state: *mut MiniGuestState);
}

/// Maximum nested AOT->ext_call->JIT->AOT anchor depth per thread.
pub(crate) const AOT_DEOPT_ANCHOR_CAP: usize = 64;

/// Phase 3.4 / Unknown #105 lock-free per-thread anchor stored directly in `ThreadState`.
///
/// Storing anchors in `ThreadState` (instead of a global intrusive linked list behind a
/// spinlock) eliminates:
/// 1. Global lock contention / deadlocks under multi-threaded AOT execution (`T030`).
/// 2. Self-cycles and dangling stack pointers when Windows SEH (`RtlUnwindEx`) or
///    `ExitThread` unwinds past `DeoptAnchorGuard` without running `Drop` (`T069`).
#[derive(Copy, Clone)]
#[repr(C)]
pub(crate) struct AotDeoptAnchor {
    pub(crate) frame_sp: u64,
    pub(crate) state_ptr: *mut MiniGuestState,
    pub(crate) thunk_sp: u64,
    pub(crate) thread_state: *mut crate::thread::ThreadState,
    /// Active `@__c86_ext_call` guest return RIP while this AOT frame is suspended in
    /// `run_jit_call_until`. Prevents JIT block-chaining from skipping past the return boundary.
    pub(crate) ext_call_return_rip: u64,
    /// Unknown #162: Guest entry RIP of this AOT invocation for hot-deopt auto-demotion.
    pub(crate) entry_rip: u64,
}

impl AotDeoptAnchor {
    pub(crate) const EMPTY: Self = Self {
        frame_sp: 0,
        state_ptr: core::ptr::null_mut(),
        thunk_sp: 0,
        thread_state: core::ptr::null_mut(),
        ext_call_return_rip: 0,
        entry_rip: 0,
    };
}

struct DeoptAnchorGuard {
    thread_state: *mut crate::thread::ThreadState,
    prev_depth: usize,
    frame_sp: u64,
}

impl DeoptAnchorGuard {
    unsafe fn push(
        thread_state: *mut crate::thread::ThreadState,
        frame_sp: u64,
        state_ptr: *mut MiniGuestState,
        entry_rip: u64,
    ) -> Option<(Self, *mut u64)> {
        let ts = unsafe { &mut *thread_state };
        // ARM64 host stack grows downward: any active anchor with `frame_sp <= current_frame_sp`
        // belonged to an invocation that was bypassed by SEH / RtlUnwindEx / longjmp without Drop.
        while ts.aot_deopt_depth > 0
            && ts.aot_deopt_anchors[ts.aot_deopt_depth - 1].frame_sp <= frame_sp
        {
            ts.aot_deopt_depth -= 1;
        }
        let idx = ts.aot_deopt_depth;
        if idx >= AOT_DEOPT_ANCHOR_CAP {
            return None;
        }
        ts.aot_deopt_anchors[idx] = AotDeoptAnchor {
            frame_sp,
            state_ptr,
            thunk_sp: 0,
            thread_state,
            ext_call_return_rip: 0,
            entry_rip,
        };
        ts.aot_deopt_depth = idx + 1;
        ts.diag_aot_entry_va.store(entry_rip, Ordering::Relaxed);
        ts.diag_aot_calls.fetch_add(1, Ordering::Relaxed);
        let thunk_sp_ptr = unsafe { &mut (*thread_state).aot_deopt_anchors[idx].thunk_sp as *mut u64 };
        Some((
            Self {
                thread_state,
                prev_depth: idx,
                frame_sp,
            },
            thunk_sp_ptr,
        ))
    }
}

impl Drop for DeoptAnchorGuard {
    fn drop(&mut self) {
        let ts = unsafe { &mut *self.thread_state };
        if ts.aot_deopt_depth > self.prev_depth
            && ts.aot_deopt_anchors[self.prev_depth].frame_sp == self.frame_sp
        {
            ts.aot_deopt_depth = self.prev_depth;
            let parent_entry = if self.prev_depth > 0 {
                ts.aot_deopt_anchors[self.prev_depth - 1].entry_rip
            } else {
                0
            };
            ts.diag_aot_entry_va.store(parent_entry, Ordering::Relaxed);
        }
    }
}

/// Returns true if `rip` is the pending return address of an active `@__c86_ext_call`
/// on the current thread. Used by `can_link_transfer` so JIT never chains past the
/// return boundary back into the middle of an AOT caller.
pub(crate) fn is_active_ext_call_return_rip(rip: u64) -> bool {
    if rip == 0 {
        return false;
    }
    let cpu_area = crate::abi::current_cpu_area();
    let Some(ts) = (unsafe { crate::thread::from_cpu_area(cpu_area) }) else {
        return false;
    };
    let depth = ts.aot_deopt_depth.min(AOT_DEOPT_ANCHOR_CAP);
    ts.aot_deopt_anchors[..depth]
        .iter()
        .any(|a| a.ext_call_return_rip == rip)
}

struct ExtCallReturnGuard {
    thread_state: *mut crate::thread::ThreadState,
    anchor_idx: usize,
    prev_rip: u64,
}

impl ExtCallReturnGuard {
    unsafe fn enter(thread_state: *mut crate::thread::ThreadState, return_rip: u64) -> Option<Self> {
        let ts = unsafe { &mut *thread_state };
        if ts.aot_deopt_depth == 0 {
            return None;
        }
        let anchor_idx = ts.aot_deopt_depth - 1;
        let prev_rip = ts.aot_deopt_anchors[anchor_idx].ext_call_return_rip;
        ts.aot_deopt_anchors[anchor_idx].ext_call_return_rip = return_rip;
        Some(Self {
            thread_state,
            anchor_idx,
            prev_rip,
        })
    }
}

impl Drop for ExtCallReturnGuard {
    fn drop(&mut self) {
        let ts = unsafe { &mut *self.thread_state };
        if self.anchor_idx < ts.aot_deopt_depth {
            ts.aot_deopt_anchors[self.anchor_idx].ext_call_return_rip = self.prev_rip;
        }
    }
}

fn find_active_deopt_anchor() -> Option<(*mut MiniGuestState, u64, *mut crate::thread::ThreadState, u64)> {
    let cpu_area = crate::abi::current_cpu_area();
    if cpu_area.is_null() {
        return None;
    }
    let ts_ptr = unsafe {
        (*cpu_area).emulator_data[crate::abi::EMULATOR_DATA_THREAD_STATE]
            .cast::<crate::thread::ThreadState>()
    };
    if ts_ptr.is_null() {
        return None;
    }
    let ts = unsafe { &*ts_ptr };
    if ts.aot_deopt_depth == 0 {
        return None;
    }
    let top = ts.aot_deopt_anchors[ts.aot_deopt_depth - 1];
    Some((top.state_ptr, top.thunk_sp, top.thread_state, top.entry_rip))
}

#[inline]
fn current_teb() -> *const u8 {
    crate::abi::current_teb().cast::<u8>()
}

fn read_ec_bit(teb: *const u8, addr: u64) -> i32 {
    if teb.is_null() {
        return -1;
    }
    unsafe {
        let peb = teb.add(0x60).cast::<*const u8>().read();
        if peb.is_null() {
            return -1;
        }
        let bitmap = peb.add(0x368).cast::<*const u8>().read();
        if bitmap.is_null() {
            return -1;
        }
        let page = (addr >> 12) as usize;
        let byte = bitmap.add(page >> 3).read();
        ((byte >> (page & 7)) & 1) as i32
    }
}

fn ends_with_ascii_ci(slice: &[u16], suffix: &[u8]) -> bool {
    if slice.len() < suffix.len() {
        return false;
    }
    let tail = &slice[slice.len() - suffix.len()..];
    for (&u, &b) in tail.iter().zip(suffix.iter()) {
        if u > 0x7f || ((u as u8).to_ascii_lowercase() != b.to_ascii_lowercase()) {
            return false;
        }
    }
    true
}

/// Build candidate companion `.aot.dll` paths for a guest PE (`foo.exe` or `bar.dll`):
///   1. `<full_path>.aot.dll` (collision-free when `foo.exe` and `foo.dll` coexist),
///   2. `<stem>.aot.dll` (strips `.exe` or `.dll`, backwards-compatible with `foo.aot.dll`).
fn build_companion_candidates(full_path: &[u16]) -> Vec<Vec<u16>> {
    let mut candidates = Vec::new();
    if full_path.len() < 4 || ends_with_ascii_ci(full_path, b".aot.dll") {
        return candidates;
    }
    const AOT_SUFFIX: [u16; 9] = [
        b'.' as u16,
        b'a' as u16,
        b'o' as u16,
        b't' as u16,
        b'.' as u16,
        b'd' as u16,
        b'l' as u16,
        b'l' as u16,
        0,
    ];

    // Candidate 1: <full_path>.aot.dll
    let mut c1 = Vec::with_capacity(full_path.len() + AOT_SUFFIX.len());
    c1.extend_from_slice(full_path);
    c1.extend_from_slice(&AOT_SUFFIX);
    candidates.push(c1);

    // Candidate 2: <stem>.aot.dll if path ends in .exe or .dll
    if ends_with_ascii_ci(full_path, b".exe") || ends_with_ascii_ci(full_path, b".dll") {
        let stem_len = full_path.len() - 4;
        let mut c2 = Vec::with_capacity(stem_len + AOT_SUFFIX.len());
        c2.extend_from_slice(&full_path[..stem_len]);
        c2.extend_from_slice(&AOT_SUFFIX);
        candidates.push(c2);
    }
    candidates
}

fn try_load_companion_aot(guest_base: u64, guest_size: u64, full_path: &[u16]) -> Option<AotModuleState> {
    let candidates = build_companion_candidates(full_path);
    if candidates.is_empty() {
        return None;
    }
    let Some(ldr_load_dll_addr) = call_checker::native_ntdll_export(b"LdrLoadDll") else {
        if is_aot_strict() {
            strict_abort("failed to resolve ntdll!LdrLoadDll for companion .aot.dll loading");
        }
        return None;
    };
    type LdrLoadDllFn = unsafe extern "system" fn(
        *const u16,
        *const u32,
        *const UnicodeString,
        *mut *mut c_void,
    ) -> i32;
    let ldr_load_dll: LdrLoadDllFn = unsafe { core::mem::transmute(ldr_load_dll_addr) };

    let mut hmod: *mut c_void = core::ptr::null_mut();
    for aot_path in &candidates {
        let char_units = aot_path.len().saturating_sub(1);
        let us = UnicodeString {
            length: (char_units * 2) as u16,
            maximum_length: (aot_path.len() * 2) as u16,
            buffer: aot_path.as_ptr(),
        };
        let flags: u32 = DONT_RESOLVE_DLL_REFERENCES;
        let mut out_mod: *mut c_void = core::ptr::null_mut();
        let status = {
            let _suppress = memory_events::suppress();
            unsafe { ldr_load_dll(core::ptr::null(), &flags, &us, &mut out_mod) }
        };
        if status >= 0 && !out_mod.is_null() {
            hmod = out_mod;
            break;
        }
    }
    if hmod.is_null() {
        if is_aot_strict() && ends_with_ascii_ci(full_path, b".exe") {
            let mut msg = String::new();
            // INTENTIONAL: core::fmt::Write on String is infallible
            let _ = write!(
                &mut msg,
                "missing companion .aot.dll for guest EXE '{}' (expected side-by-side <exe>.aot.dll or <stem>.aot.dll)",
                utf16_lossy_preview(full_path)
            );
            strict_abort(&msg);
        }
        return None;
    }

    let dll_base = hmod as u64;
    let base_ptr = dll_base as *const u8;
    let (meta_ptr, text_va, dll_size, llvm_st_slice, deopt_ptr_patched, pdata_rva, pdata_size, deps_v2, st_raw, ic_cache_addr, has_ic_deopt_handler, has_ic_ec_handler) = unsafe {
        let mz = base_ptr.cast::<u16>().read();
        if mz != 0x5a4d {
            if is_aot_strict() {
                let mut msg = String::new();
                // INTENTIONAL: core::fmt::Write on String is infallible
                let _ = write!(&mut msg, "AOT DLL invalid MZ header: expected 0x5a4d, got {mz:#x}");
                strict_abort(&msg);
            }
            return None;
        }
        let lfanew = base_ptr.add(0x3c).cast::<u32>().read() as usize;
        let pe_sig = base_ptr.add(lfanew).cast::<u32>().read();
        if pe_sig != 0x0000_4550 {
            if is_aot_strict() {
                let mut msg = String::new();
                // INTENTIONAL: core::fmt::Write on String is infallible
                let _ = write!(&mut msg, "AOT DLL invalid PE signature: expected 0x4550, got {pe_sig:#x}");
                strict_abort(&msg);
            }
            return None;
        }
        let num_sec = base_ptr.add(lfanew + 6).cast::<u16>().read() as usize;
        let opt_size = base_ptr.add(lfanew + 20).cast::<u16>().read() as usize;
        let opt_base = base_ptr.add(lfanew + 24);
        let opt_magic = opt_base.cast::<u16>().read();
        let size_of_image = if opt_size >= 60 {
            opt_base.add(56).cast::<u32>().read() as u64
        } else {
            0
        };
        let sec_base = opt_base.add(opt_size);
        let mut meta: *const C86MetaHeader = core::ptr::null();
        let mut text: u64 = 0;
        let mut llvm_st: Option<&[u8]> = None;
        let mut deps_v2: Option<C86DepsV2> = None;
        let mut st_raw: Option<(*const u8, usize)> = None;
        let mut pdata_rva: u32 = 0;
        let mut pdata_size: u32 = 0;
        for i in 0..num_sec {
            let sh = sec_base.add(i * 40);
            let name = core::slice::from_raw_parts(sh, 8);
            let vsize = sh.add(8).cast::<u32>().read() as usize;
            let vaddr = sh.add(12).cast::<u32>().read() as u64;
            if name == b".c86meta" {
                meta = base_ptr.add(vaddr as usize).cast::<C86MetaHeader>();
            } else if &name[..5] == b".text" {
                text = dll_base + vaddr;
            } else if name == b".llvm_st" && vsize > 0 {
                llvm_st = Some(core::slice::from_raw_parts(base_ptr.add(vaddr as usize), vsize));
            } else if name == b".c86deps" && vsize >= 16 {
                deps_v2 = C86DepsV2::parse(base_ptr.add(vaddr as usize), vsize);
            } else if name == b".c86st\0\0" && vsize >= 16 {
                st_raw = Some((base_ptr.add(vaddr as usize), vsize));
            } else if &name[..6] == b".pdata" && vsize > 0 {
                pdata_rva = vaddr as u32;
                pdata_size = vsize as u32;
            }
        }
        // Patch exported `c86_deopt_handler_ptr` and `c86_ext_call_handler_ptr` in `.data`
        // at DLL load time (Unknown #63 & Phase 3.6).
        let deopt_patched = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_deopt_handler_ptr",
                cross86_deopt_trampoline as *const () as u64,
            );
        let _ext_call_patched = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_ext_call_handler_ptr",
                cross86_aot_to_jit_bridge as *const () as u64,
            );
        let _ext_call_resume_patched = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_ext_call_resume_handler_ptr",
                cross86_aot_to_jit_resume_bridge as *const () as u64,
            );
        let _cpuid_patched = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_cpuid_handler_ptr",
                cross86_aot_cpuid_bridge as *const () as u64,
            );
        if crate::aot_trace::is_enabled() {
            let _trace_patched = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_trace_handler_ptr",
                crate::aot_trace::cross86_aot_trace_v2_event as *const () as u64,
            );
        }
        let has_ic_deopt_handler = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_ic_deopt_call_handler_ptr",
                cross86_aot_ic_deopt_call as *const () as u64,
            );
        let has_ic_ec_handler = patch_exported_handler(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_ic_ec_call_handler_ptr",
                cross86_aot_ic_ec_call as *const () as u64,
            );
        let ic_cache_addr = find_exported_symbol_addr(
                base_ptr,
                dll_base,
                opt_base,
                opt_magic,
                opt_size,
                b"c86_ic_cache_v2",
            );
        (meta, text, size_of_image, llvm_st, deopt_patched, pdata_rva, pdata_size, deps_v2, st_raw, ic_cache_addr, has_ic_deopt_handler, has_ic_ec_handler)
    };
    let deopt_table = llvm_st_slice.and_then(|raw| {
        crate::deopt_unwinder::parse_concatenated_llvm_stackmaps_to_c86deopt(raw, dll_base)
            .map(Vec::into_boxed_slice)
    });
    if deopt_table.is_some() && !deopt_ptr_patched {
        let msg = "AOT DLL has .llvm_st deopt table but missing c86_deopt_handler_ptr export";
        if is_aot_strict() {
            strict_abort(msg);
        }
        ntdll::debug_print(msg);
    }

    if meta_ptr.is_null() {
        if is_aot_strict() {
            strict_abort("AOT DLL missing required .c86meta section");
        }
        ntdll::debug_print("AOT DLL missing .c86meta section");
        return None;
    }
    let hdr = unsafe { meta_ptr.read() };
    if hdr.magic != C86_META_MAGIC
        || (hdr.version != C86_META_VERSION && hdr.version != C86_META_VERSION_V2)
    {
        let mut msg = String::new();
        // INTENTIONAL: core::fmt::Write on String is infallible
        let _ = write!(
            &mut msg,
            "AOT DLL .c86meta magic/version mismatch: expected magic={:#x} ver={}..={}, got magic={:#x} ver={}",
            C86_META_MAGIC, C86_META_VERSION, C86_META_VERSION_V2, hdr.magic, hdr.version
        );
        if is_aot_strict() {
            strict_abort(&msg);
        }
        ntdll::debug_print(&msg);
        return None;
    }
    if guest_size != 0 && hdr.guest_image_size != 0 && hdr.guest_image_size != guest_size {
        let mut msg = String::new();
        // INTENTIONAL: core::fmt::Write on String is infallible
        let _ = write!(
            &mut msg,
            "AOT DLL guest_image_size mismatch (stale .aot.dll?): compiled={:#x}, loaded_pe={:#x}",
            hdr.guest_image_size, guest_size
        );
        if is_aot_strict() {
            strict_abort(&msg);
        }
        ntdll::debug_print(&msg);
        return None;
    }
    let host_isa_flags = detect_host_isa_flags();
    if let Err(msg) = check_required_isa_features(hdr.flags, host_isa_flags) {
        if is_aot_strict() {
            strict_abort(&msg);
        }
        ntdll::debug_print(&msg);
        return None;
    }

    let entry_count = hdr.entry_count as usize;
    let mut native_cnt = 0usize;
    let table = if hdr.version == C86_META_VERSION_V2 {
        let tramp_ptr = unsafe {
            meta_ptr
                .cast::<u8>()
                .add(core::mem::size_of::<C86MetaHeader>())
                .cast::<u64>()
        };
        let v2_ptr = unsafe {
            tramp_ptr
                .add(SHAPE_TRAMPOLINE_COUNT)
                .cast::<C86MetaEntryV2>()
        };
        for i in 0..entry_count {
            let e = unsafe { v2_ptr.add(i).read() };
            if (e.shape_id as usize) >= SHAPE_TRAMPOLINE_COUNT {
                if is_aot_strict() {
                    let mut msg = String::new();
                    // INTENTIONAL: core::fmt::Write on String is infallible
                    let _ = write!(
                        &mut msg,
                        "AOT DLL .c86meta v2 entry {} (rva={:#x}) has out-of-range shape_id={} (max {})",
                        i, e.guest_rva, e.shape_id, SHAPE_TRAMPOLINE_COUNT - 1
                    );
                    strict_abort(&msg);
                }
                continue;
            }
            let tramp = unsafe { tramp_ptr.add(e.shape_id as usize).read() };
            if e.aot_body_rva != 0 && tramp != 0 {
                native_cnt += 1;
            } else if is_aot_strict() && e.aot_body_rva != 0 && tramp == 0 {
                let mut msg = String::new();
                // INTENTIONAL: core::fmt::Write on String is infallible
                let _ = write!(
                    &mut msg,
                    "AOT DLL .c86meta v2 entry {} (rva={:#x}) references null SHAPE_TRAMPOLINES[{}]",
                    i, e.guest_rva, e.shape_id
                );
                strict_abort(&msg);
            }
        }
        C86MetaTable::V2 {
            dll_base,
            shape_trampolines: tramp_ptr,
            entries_ptr: v2_ptr,
        }
    } else {
        let entries_ptr = unsafe {
            meta_ptr
                .cast::<u8>()
                .add(core::mem::size_of::<C86MetaHeader>())
                .cast::<C86MetaEntry>()
        };
        for i in 0..entry_count {
            let e = unsafe { entries_ptr.add(i).read() };
            if (e.flags & AOT_FLAG_NATIVE_BODY) != 0 && e.aot_fn != 0 {
                native_cnt += 1;
            }
        }
        C86MetaTable::V1 { entries_ptr }
    };

    let image_slide = guest_base.wrapping_sub(hdr.guest_image_base);
    let bit_words = (entry_count + 63) / 64;
    let mut inv_vec = Vec::with_capacity(bit_words.max(1));
    for _ in 0..bit_words.max(1) {
        inv_vec.push(AtomicU64::new(0));
    }
    let fast_cache: Box<[AtomicU64]> = (0..FAST_CACHE_SIZE).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();

    let teb = current_teb();
    let ec_bit = if text_va != 0 { read_ec_bit(teb, text_va) } else { -1 };
    let mut pdata_hits: usize = 0;
    let mut sample_rf: usize = 0;
    let mut pdata_base: u64 = 0;
    if let Some(rtl_lookup_addr) = call_checker::native_ntdll_export(b"RtlLookupFunctionEntry") {
        type RtlLookupFn = unsafe extern "system" fn(u64, *mut u64, *mut c_void) -> *const c_void;
        let rtl_lookup: RtlLookupFn = unsafe { core::mem::transmute(rtl_lookup_addr) };
        for i in 0..entry_count {
            let target_pc = match table {
                C86MetaTable::V1 { entries_ptr } => {
                    let e = unsafe { entries_ptr.add(i).read() };
                    if (e.flags & AOT_FLAG_NATIVE_BODY) != 0 { e.aot_fn } else { 0 }
                }
                C86MetaTable::V2 { dll_base, entries_ptr, .. } => {
                    let e = unsafe { entries_ptr.add(i).read() };
                    if e.aot_body_rva != 0 { dll_base.wrapping_add(e.aot_body_rva as u64) } else { 0 }
                }
            };
            if target_pc != 0 {
                let mut base_out: u64 = 0;
                let rf = unsafe { rtl_lookup(target_pc, &mut base_out, core::ptr::null_mut()) };
                if !rf.is_null() {
                    pdata_hits += 1;
                    if sample_rf == 0 {
                        sample_rf = rf as usize;
                        pdata_base = base_out;
                    }
                }
            }
        }
    }

    let deopt_bytes = deopt_table.as_ref().map_or(0, |b| b.len());
    // Phase B2: Optional runtime per-RVA strict-TSO override (`CROSS86_TSO_STRICT_RVA=0x...,0x...`).
    // Forces listed RVAs to fall back to JIT strict-TSO via `invalid_bits` without recompiling.
    if let Some(raw_val) = windows_aarch64::config::environment_variable_ascii(b"CROSS86_TSO_STRICT_RVA") {
        let decoded = String::from_utf16_lossy(&raw_val);
        let mut forced = 0usize;
        for tok in decoded
            .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0')
            .split(',')
        {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
            if let Ok(target_rva) = u32::from_str_radix(hex, 16) {
                for idx in 0..entry_count {
                    let rva = match table {
                        C86MetaTable::V1 { entries_ptr } => unsafe { (*entries_ptr.add(idx)).guest_rva },
                        C86MetaTable::V2 { entries_ptr, .. } => unsafe { (*entries_ptr.add(idx)).guest_rva },
                    };
                    if rva == target_rva {
                        let word = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if word < inv_vec.len() {
                            inv_vec[word].fetch_or(bit, Ordering::Release);
                            forced += 1;
                        }
                        break;
                    }
                }
            }
        }
        if forced > 0 {
            let mut omsg = String::new();
            let _ = write!(&mut omsg, "AOT CROSS86_TSO_STRICT_RVA: forced {} RVA(s) to JIT strict-TSO", forced);
            ntdll::debug_print(&omsg);
        }
    }

    // Phase B2: Side-by-side `.c86policy` (or `CROSS86_TSO_POLICY`) per-module overrides.
    if let Some(policy) = load_c86policy_for_module(full_path) {
        let mut pol_forced = 0usize;
        for &target_rva in &policy.strict_rvas {
            for idx in 0..entry_count {
                let erva = match table {
                    C86MetaTable::V1 { entries_ptr } => unsafe { (*entries_ptr.add(idx)).guest_rva },
                    C86MetaTable::V2 { entries_ptr, .. } => unsafe { (*entries_ptr.add(idx)).guest_rva },
                };
                if erva == target_rva {
                    let word = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if word < inv_vec.len() {
                        inv_vec[word].fetch_or(bit, Ordering::Release);
                        pol_forced += 1;
                    }
                    break;
                }
            }
        }
        if let Some(dt) = policy.demote_threshold {
            if HOT_DEOPT_THRESHOLD_CACHE.load(Ordering::Relaxed) == u64::MAX
                && windows_aarch64::config::environment_variable_ascii(
                    b"CROSS86_AOT_DEOPT_DEMOTE_THRESHOLD",
                )
                .is_none()
            {
                HOT_DEOPT_THRESHOLD_CACHE.store(dt as u64, Ordering::Relaxed);
            }
        }
        if pol_forced > 0 || policy.demote_threshold.is_some() {
            let mut pmsg = String::new();
            let _ = write!(
                &mut pmsg,
                "AOT .c86policy applied: strict_rvas={} demote_threshold={:?}",
                pol_forced, policy.demote_threshold
            );
            ntdll::debug_print(&pmsg);
        }
    }

    let mut msg = String::new();
    let _ = write!(
        &mut msg,
        "AOT loaded .aot.dll base={:#x} size={:#x} guest_base={:#x} compiled_base={:#x} slide={:#x} entries={} native={} ec_bit={} pdata_hits={}/{} sample_rf={:#x} pdata_base={:#x} deopt_bytes={} deopt_ptr_patched={}",
        dll_base,
        dll_size,
        guest_base,
        hdr.guest_image_base,
        image_slide,
        entry_count,
        native_cnt,
        ec_bit,
        pdata_hits,
        native_cnt,
        sample_rf,
        pdata_base,
        deopt_bytes,
        deopt_ptr_patched as u8
    );
    ntdll::debug_print(&msg);

    Some(AotModuleState {
        guest_base,
        guest_size: hdr.guest_image_size,
        image_slide,
        dll_base,
        dll_end: dll_base.saturating_add(dll_size),
        pdata_rva,
        pdata_size,
        deopt_table,
        table,
        entry_count,
        native_count: native_cnt,
        smc_epoch: AtomicU64::new(if is_multi_threaded() { TSO_MT_FLAG } else { 0 }),
        deps: deps_v2,
        st_rvas: st_raw.and_then(|(p, sz)| unsafe { parse_c86st_v1(p, sz, entry_count) }),
        invalid_bits: inv_vec.into_boxed_slice(),
        fast_cache,
        ic_cache_addr,
        has_ic_deopt_handler,
        has_ic_ec_handler,
    })
}

/// Cold-path registration: resolves the PE module containing `guest_rip` via `LdrFindEntryForAddress`,
/// attempts to map its companion `.aot.dll`, and inserts either a positive or negative cache slot.
/// Non-blocking under lock contention (returns immediately if another thread is registering).
fn probe_and_register_module(guest_rip: u64) {
    if AOT_REGISTRY_LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    // Re-check under lock to avoid duplicate registration of the same module
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if !ptr.is_null() {
            let slot = unsafe { &*ptr };
            if guest_rip >= slot.guest_base && guest_rip < slot.guest_end {
                AOT_REGISTRY_LOCK.store(false, Ordering::Release);
                return;
            }
        }
    }
    if count >= MAX_AOT_MODULES {
        AOT_REGISTRY_LOCK.store(false, Ordering::Release);
        return;
    }

    let mod_info = ntdll::module_info_for_address(guest_rip as *const c_void);
    if let Some((guest_base, guest_size, full_path)) = mod_info {
        let guest_end = guest_base.saturating_add(guest_size);
        let aot = try_load_companion_aot(guest_base, guest_size, &full_path);
        if let Some(ref m) = aot {
            AOT_LOADED_COUNT.fetch_add(1, Ordering::Relaxed);
            AOT_NATIVE_COUNT.fetch_add(m.native_count, Ordering::Relaxed);
        } else {
            AOT_NEG_CACHED_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        let slot = Box::new(ModuleRegistrySlot {
            guest_base,
            guest_end,
            aot,
        });
        let raw = Box::into_raw(slot);
        AOT_MODULES[count].store(raw, Ordering::Release);
        AOT_MODULE_COUNT.store(count + 1, Ordering::Release);
    }

    AOT_REGISTRY_LOCK.store(false, Ordering::Release);
}

/// Atomically invalidate any `.c86meta` entries overlapping `range` across ALL loaded AOT modules
/// and bump each affected module's `smc_epoch` so in-flight direct AOT->AOT `BL` guards bail out (M3.3b/c).
pub fn invalidate_range(range: Option<(u64, u64)>) {
    clear_direct_ec_cache();
    invalidate_ic_cache_direct_ec_entries(range);
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        let Some(ref m) = slot.aot else {
            continue;
        };
        let mut newly_invalidated: u64 = 0;
        let module_touched;
        match range {
            None => {
                module_touched = true;
                for w in m.invalid_bits.iter() {
                    w.store(u64::MAX, Ordering::Release);
                }
                for cslot in m.fast_cache.iter() {
                    cslot.store(0, Ordering::Release);
                }
                newly_invalidated = m.entry_count as u64;
            }
            Some((start, end)) => {
                let mod_start = m.guest_base;
                let mod_end = m.guest_base.saturating_add(m.guest_size);
                if end <= mod_start || start >= mod_end {
                    continue;
                }
                module_touched = true;
                let rva_start = start.saturating_sub(mod_start) as u32;
                let rva_end = end.min(mod_end).saturating_sub(mod_start) as u32;
                let invalidate_entry = |idx: usize, newly_invalidated: &mut u64| {
                    if idx >= m.entry_count {
                        return;
                    }
                    let (e_start, aot_fn_addr) = match m.table {
                        C86MetaTable::V1 { entries_ptr } => {
                            let e = unsafe { entries_ptr.add(idx).read() };
                            (e.guest_rva, e.aot_fn)
                        }
                        C86MetaTable::V2 { entries_ptr, .. } => {
                            let e = unsafe { entries_ptr.add(idx).read() };
                            let fn_va = if e.aot_body_rva != 0 {
                                m.dll_base.wrapping_add(e.aot_body_rva as u64)
                            } else {
                                0
                            };
                            (e.guest_rva, fn_va)
                        }
                    };
                    let word = idx >> 6;
                    let mask = 1u64 << (idx & 63);
                    let prev = m.invalid_bits[word].fetch_or(mask, Ordering::AcqRel);
                    if (prev & mask) == 0 {
                        *newly_invalidated += 1;
                        if aot_fn_addr != 0 {
                            unsafe { let _ = patch_aot_entry_ret(aot_fn_addr); }
                        }
                        if let Some(ref st_rvas) = m.st_rvas {
                            if let Some(&st_rva) = st_rvas.get(idx) {
                                if st_rva != 0 {
                                    unsafe { let _ = patch_aot_entry_ret(m.dll_base.wrapping_add(st_rva as u64)); }
                                }
                            }
                        }
                    }
                    let cslot_idx = fast_cache_slot(e_start);
                    m.fast_cache[cslot_idx].store(0, Ordering::Release);
                };
                if let Some(ref deps) = m.deps {
                    // Phase 5.4: O(log P + K) per-4KB-page dependency invalidation.
                    let pg_start = rva_start >> 12;
                    let pg_end = rva_end.saturating_sub(1) >> 12;
                    for pg in pg_start..=pg_end {
                        for &raw_idx in deps.indices_for_page(pg) {
                            invalidate_entry(raw_idx as usize, &mut newly_invalidated);
                        }
                    }
                } else {
                    for idx in 0..m.entry_count {
                        let (e_start, e_end) = match m.table {
                            C86MetaTable::V1 { entries_ptr } => {
                                let e = unsafe { entries_ptr.add(idx).read() };
                                (e.guest_rva, e.guest_rva.saturating_add(e.guest_size.max(1)))
                            }
                            C86MetaTable::V2 { entries_ptr, .. } => {
                                let e = unsafe { entries_ptr.add(idx).read() };
                                let next_rva = if idx + 1 < m.entry_count {
                                    unsafe { entries_ptr.add(idx + 1).read().guest_rva }
                                } else {
                                    m.guest_size as u32
                                };
                                (e.guest_rva, next_rva.max(e.guest_rva.saturating_add(1)))
                            }
                        };
                        if e_end > rva_start && e_start < rva_end {
                            invalidate_entry(idx, &mut newly_invalidated);
                        }
                    }
                }
            }
        }
        if module_touched {
            let new_epoch = m.smc_epoch.fetch_add(1, Ordering::AcqRel) + 1;
            if newly_invalidated > 0 {
                let total = AOT_SMC_INVALIDATIONS.fetch_add(newly_invalidated, Ordering::Relaxed)
                    + newly_invalidated;
                let mut msg = String::new();
                let _ = write!(
                    &mut msg,
                    "AOT SMC invalidate: mod_base={:#x} range={:?} newly_invalidated={} smc_epoch={} total_invalidated={} patched_entries={}",
                    m.guest_base, range, newly_invalidated, new_epoch, total, AOT_SMC_PATCHED_ENTRIES.load(Ordering::Relaxed)
                );
                ntdll::debug_print(&msg);
            }
        }
    }
}

#[inline]
fn is_entry_invalid(m: &AotModuleState, idx: usize) -> bool {
    let word = idx >> 6;
    let mask = 1u64 << (idx & 63);
    (m.invalid_bits[word].load(Ordering::Acquire) & mask) != 0
}

#[derive(Clone, Copy)]
enum DispatchTarget {
    /// v1 bespoke outer thunk (`jit_to_aot_thunk(aot_fn, state)`).
    V1Direct(u64),
    /// Phase 3.3 shared signature-shape trampoline (`jit_to_aot_shape_thunk(trampoline, state, body_fn)`).
    V2Shape { trampoline: u64, body_fn: u64 },
}

/// Matches `aot_cfg::abi_shape::C86_META_FLAG_HAS_DEOPT` (`1 << 2`).
/// Entries with this bit may invoke `@__c86_deopt_exit` and MUST NEVER be cached in
/// `@c86_ic_cache` (Unknown #165), because `@__c86_ext_call`'s IC fast-path does not
/// establish a new `thunk_sp` deopt boundary.
const C86_META_FLAG_HAS_DEOPT: u8 = 1 << 2;

enum LookupResult {
    Hit {
        target: DispatchTarget,
        image_slide: u64,
        smc_epoch_ptr: u64,
        ic_cache_addr: u64,
        has_ic_deopt_handler: bool,
        has_deopt: bool,
    },
    /// Module is registered, but either has no `.aot.dll` or this RIP has no valid native entry.
    MissInKnownModule,
    /// RIP does not fall inside any registered module slot yet.
    UnknownModule,
}

#[inline]
fn resolve_entry(m: &AotModuleState, idx: usize) -> Option<(DispatchTarget, bool)> {
    let use_st_rva = if !is_multi_threaded() {
        m.st_rvas
            .as_ref()
            .and_then(|rvas| rvas.get(idx).copied())
            .filter(|&r| r != 0)
    } else {
        None
    };
    match m.table {
        C86MetaTable::V1 { entries_ptr } => {
            let e = unsafe { entries_ptr.add(idx).read() };
            if (e.flags & AOT_FLAG_NATIVE_BODY) != 0 && e.aot_fn != 0 {
                let has_deopt = m.deopt_table.is_some();
                if let Some(st_rva) = use_st_rva {
                    AOT_ST_DISPATCH_HITS.fetch_add(1, Ordering::Relaxed);
                    Some((DispatchTarget::V1Direct(m.dll_base.wrapping_add(st_rva as u64)), has_deopt))
                } else {
                    Some((DispatchTarget::V1Direct(e.aot_fn), has_deopt))
                }
            } else {
                None
            }
        }
        C86MetaTable::V2 {
            dll_base,
            shape_trampolines,
            entries_ptr,
        } => {
            let e = unsafe { entries_ptr.add(idx).read() };
            if e.aot_body_rva == 0 || (e.shape_id as usize) >= SHAPE_TRAMPOLINE_COUNT {
                return None;
            }
            let tramp = unsafe { shape_trampolines.add(e.shape_id as usize).read() };
            if tramp == 0 {
                return None;
            }
            let has_deopt = (e.flags & C86_META_FLAG_HAS_DEOPT) != 0;
            let body_rva = if let Some(st_rva) = use_st_rva {
                AOT_ST_DISPATCH_HITS.fetch_add(1, Ordering::Relaxed);
                st_rva
            } else {
                e.aot_body_rva
            };
            Some((
                DispatchTarget::V2Shape {
                    trampoline: tramp,
                    body_fn: dll_base.wrapping_add(body_rva as u64),
                },
                has_deopt,
            ))
        }
    }
}

#[inline]
fn lookup_in_module(m: &AotModuleState, guest_rip: u64) -> Option<(DispatchTarget, u64, u64, bool)> {
    if guest_rip < m.guest_base || guest_rip >= m.guest_base.saturating_add(m.guest_size) {
        return None;
    }
    let rva = (guest_rip - m.guest_base) as u32;
    let smc_epoch_ptr = (&m.smc_epoch as *const AtomicU64) as u64;

    // O(1) lock-free 4096-entry direct-mapped fast-path lookup cache (Unknown #198:
    // shift by 4 so 16-byte aligned functions utilize all 4096 slots instead of only 64).
    let slot_idx = fast_cache_slot(rva);
    let cached = m.fast_cache[slot_idx].load(Ordering::Acquire);
    if cached != 0 && (cached as u32) == rva {
        let idx = ((cached >> 32) as usize).wrapping_sub(1);
        if idx < m.entry_count && !is_entry_invalid(m, idx) {
            if let Some((target, has_deopt)) = resolve_entry(m, idx) {
                if is_aot_debug() || is_aot_profile() {
                    AOT_FAST_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                }
                return Some((target, m.image_slide, smc_epoch_ptr, has_deopt));
            }
        }
    }

    // INTENTIONAL: non-entry RVAs legitimately miss sorted .c86meta table -> normal JIT lookup miss
    let idx = match m.table {
        C86MetaTable::V1 { entries_ptr } => {
            let entries = unsafe { core::slice::from_raw_parts(entries_ptr, m.entry_count) };
            entries.binary_search_by_key(&rva, |e| e.guest_rva).ok()?
        }
        C86MetaTable::V2 { entries_ptr, .. } => {
            let entries = unsafe { core::slice::from_raw_parts(entries_ptr, m.entry_count) };
            entries.binary_search_by_key(&rva, |e| e.guest_rva).ok()?
        }
    };
    if is_entry_invalid(m, idx) {
        return None;
    }
    let (target, has_deopt) = resolve_entry(m, idx)?;
    let packed = (rva as u64) | (((idx + 1) as u64) << 32);
    m.fast_cache[slot_idx].store(packed, Ordering::Release);
    Some((target, m.image_slide, smc_epoch_ptr, has_deopt))
}

#[inline]
fn lookup_aot_fn(guest_rip: u64) -> LookupResult {
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        if guest_rip >= slot.guest_base && guest_rip < slot.guest_end {
            return match slot.aot {
                Some(ref m) => match lookup_in_module(m, guest_rip) {
                    Some((target, image_slide, smc_epoch_ptr, has_deopt)) => LookupResult::Hit {
                        target,
                        image_slide,
                        smc_epoch_ptr,
                        ic_cache_addr: m.ic_cache_addr,
                        has_ic_deopt_handler: m.has_ic_deopt_handler,
                        has_deopt,
                    },
                    None => LookupResult::MissInKnownModule,
                },
                None => LookupResult::MissInKnownModule,
            };
        }
    }
    LookupResult::UnknownModule
}

/// Fast check used by `Arm64EcThread::can_link_transfer` so `jit_miss_resolve`
/// does not JIT-compile and patch direct/indirect call sites targeting an AOT-compiled
/// function (in the main EXE or any guest DLL). Instead, returning `false` from
/// `can_link_transfer` exits cleanly to `prepare_dispatch()`, which invokes `try_execute_aot()`.
#[inline]
pub fn has_aot_entry(guest_rip: u64) -> bool {
    match lookup_aot_fn(guest_rip) {
        LookupResult::Hit { .. } => true,
        LookupResult::MissInKnownModule => false,
        LookupResult::UnknownModule => {
            probe_and_register_module(guest_rip);
            matches!(lookup_aot_fn(guest_rip), LookupResult::Hit { .. })
        }
    }
}

fn sync_guest_to_mini(
    context: &GuestContext,
    st: &mut MiniGuestState,
    image_slide: u64,
    smc_epoch_ptr: u64,
    next_rip_override: Option<u64>,
) {
    let rf = context.arithmetic_flags as u64;
    let n_bit = (rf >> 7) & 1;
    let z_bit = (rf >> 6) & 1;
    let c_inv = ((rf & 1) ^ 1) & 1;
    let v_bit = (rf >> 11) & 1;
    let nzcv_in = (n_bit << 31) | (z_bit << 30) | (c_inv << 29) | (v_bit << 28);
    let pf_in = ((rf >> 2) & 1) ^ 1;
    let af_in = rf & 0x10;
    st.gpr = context.gpr;
    st.nzcv = nzcv_in;
    st.gs_base = current_teb() as u64;
    st.pf = pf_in;
    st.af = af_in;
    if let Some(rip) = next_rip_override {
        st.next_rip = rip;
    }
    st.image_slide = image_slide;
    st.df_step = context.df_step as u64;
    st.smc_epoch_ptr = smc_epoch_ptr;
    st.xmm = context.xmm;
}

fn sync_mini_to_guest(st: &MiniGuestState, context: &mut GuestContext, rip_out: u64) {
    context.gpr = st.gpr;
    context.xmm = st.xmm;
    let new_df = if (st.df_step as u32) == runtime::context::DF_STEP_BACKWARD {
        1
    } else {
        0
    };
    context.set_df(new_df);
    let cf_out = (((st.nzcv >> 29) & 1) ^ 1) as u32;
    let zf_out = (((st.nzcv >> 30) & 1) as u32) << 6;
    let sf_out = (((st.nzcv >> 31) & 1) as u32) << 7;
    let of_out = (((st.nzcv >> 28) & 1) as u32) << 11;
    let pf_out = ((((st.pf as u8).count_ones() & 1) == 0) as u32) << 2;
    let af_out = (st.af as u32) & 0x10;
    context.arithmetic_flags = cf_out | pf_out | af_out | zf_out | sf_out | of_out;
    context.rip = rip_out;
}

/// Attempt to execute `thread.context.rip` via any loaded companion `.aot.dll` and `__cross86_jit_to_aot_thunk`.
/// Returns `true` if handled by AOT (with `thread.context` updated to the return address).
pub fn try_execute_aot(thread: &mut crate::thread::ThreadState) -> bool {
    let entry_rip = thread.context.rip;
    let (target, image_slide, smc_epoch_ptr) = match lookup_aot_fn(entry_rip) {
        LookupResult::Hit {
            target,
            image_slide,
            smc_epoch_ptr,
            ..
        } => (target, image_slide, smc_epoch_ptr),
        LookupResult::MissInKnownModule => return false,
        LookupResult::UnknownModule => {
            probe_and_register_module(entry_rip);
            match lookup_aot_fn(entry_rip) {
                LookupResult::Hit {
                    target,
                    image_slide,
                    smc_epoch_ptr,
                    ..
                } => (target, image_slide, smc_epoch_ptr),
                _ => return false,
            }
        }
    };

    let old_rsp = thread.context.gpr[4];
    let mut st = MiniGuestState {
        gpr: [0; 16],
        nzcv: 0,
        gs_base: 0,
        pf: 0,
        af: 0,
        next_rip: 0,
        image_slide,
        df_step: 0,
        smc_epoch_ptr,
        xmm: [[0; 16]; 16],
    };
    // Unknown #66: Under v2 direct-shape bodies (Shapes 0..30), normal return leaves
    // `st.next_rip` untouched; pre-populate it with the caller's guest return address at `[old_rsp]`.
    // Cold deopt (`@__c86_deopt_exit`) or Shape-31 legacy thunks overwrite `st.next_rip` as needed.
    let initial_next_rip = if matches!(target, DispatchTarget::V2Shape { .. }) && old_rsp != 0 {
        unsafe { (old_rsp as *const u64).read_unaligned() }
    } else {
        0
    };
    sync_guest_to_mini(
        &thread.context,
        &mut st,
        image_slide,
        smc_epoch_ptr,
        Some(initial_next_rip),
    );
    // Convert `thread` into raw pointer before pushing anchor / entering assembly thunks so
    // any re-entrant `#cross86_aot_ext_call_bridge` call has exclusive access without aliasing.
    let thread_ptr: *mut crate::thread::ThreadState = thread;
    let frame_sp = &st as *const MiniGuestState as u64;
    let Some((anchor_guard, thunk_sp_ptr)) = (unsafe {
        DeoptAnchorGuard::push(thread_ptr, frame_sp, &mut st as *mut MiniGuestState, entry_rip)
    }) else {
        return false;
    };
    // Unknown #81: Count entry before invoking AOT so process-terminating functions
    // (e.g. `main()` calling `ExitProcess` via `@__c86_ext_call`) still record their hit.
    let _trace_aot = crate::aot_trace::TraceScope::enter(
        crate::aot_trace::TraceCategory::AotEntry,
        normalize_trace_rva(entry_rip, image_slide),
        entry_rip,
        0,
    );
    let hits = AOT_EXEC_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if (hits & 0xfff) == 0 && crate::aot_trace::is_enabled() {
        crate::aot_trace::record_counter(crate::aot_trace::CounterId::AotHits, hits);
        crate::aot_trace::record_counter(
            crate::aot_trace::CounterId::AotExtCalls,
            AOT_EXT_CALLS.load(Ordering::Relaxed),
        );
        crate::aot_trace::record_counter(
            crate::aot_trace::CounterId::AotDeopts,
            AOT_DEOPT_HITS.load(Ordering::Relaxed),
        );
    }
    if hits == 1 {
        crate::hang_watchdog::maybe_start();
    }
    if is_aot_profile() {
        prof_inc(&PROF_HIT_RIP, &PROF_HIT_CNT, entry_rip);
        if hits % 25_000 == 0 {
            dump_aot_profile("periodic");
        }
    }
    let watchdog_ms = tso_watchdog_ms();
    let mut wd_start_cnt: i64 = 0;
    let mut wd_freq: i64 = 0;
    if watchdog_ms > 0 {
        let _ = ntdll::query_performance_counter_raw(&mut wd_start_cnt, &mut wd_freq);
    }
    let aot_fn = match target {
        DispatchTarget::V1Direct(fn_ptr) => {
            unsafe { jit_to_aot_thunk(fn_ptr, &mut st, thunk_sp_ptr) };
            fn_ptr
        }
        DispatchTarget::V2Shape { trampoline, body_fn } => {
            unsafe {
                jit_to_aot_shape_thunk(
                    trampoline,
                    &mut st,
                    body_fn,
                    thunk_sp_ptr,
                )
            };
            body_fn
        }
    };
    drop(anchor_guard);
    if watchdog_ms > 0 && wd_freq > 0 {
        let mut wd_end_cnt: i64 = 0;
        let _ = ntdll::query_performance_counter_raw(&mut wd_end_cnt, core::ptr::null_mut());
        let elapsed_ticks = wd_end_cnt.saturating_sub(wd_start_cnt) as u128;
        let elapsed_ms = (elapsed_ticks * 1000) / (wd_freq as u128);
        if elapsed_ms >= watchdog_ms as u128 && demote_aot_entry(entry_rip) {
            let mut wmsg = String::new();
            let _ = write!(
                &mut wmsg,
                "AOT TSO watchdog demoted entry={:#x} after {}ms (threshold={}ms)",
                entry_rip, elapsed_ms, watchdog_ms
            );
            ntdll::debug_print(&wmsg);
        }
    }
    // Unknown #67: Only treat `st.next_rip == entry_rip` as an unexecuted entry-bailout when
    // guest RSP is unchanged (`st.gpr[4] == old_rsp`). A recursive deopt back at `entry_rip`
    // has mutated guest stack state and MUST commit `st` to `context`.
    if st.next_rip == 0 || (st.next_rip == entry_rip && st.gpr[4] == old_rsp) {
        // Cold fault/deopt at function entry (e.g., #DE on first instruction):
        // roll back entry hit count and fall through to JIT without looping in prepare_dispatch.
        AOT_EXEC_HITS.fetch_sub(1, Ordering::Relaxed);
        return false;
    }
    let context = unsafe { &mut (*thread_ptr).context };
    sync_mini_to_guest(&st, context, st.next_rip);
    if hits == 1 || (is_aot_debug() && (hits <= 5 || hits == 10 || hits == 50 || hits == 100 || (hits % 250 == 0))) {
        let mut msg = String::new();
        let _ = write!(
            &mut msg,
            "AOT hit #{}! entry={:#x} aot_fn={:#x} next_rip={:#x} rsp_delta={}",
            hits,
            entry_rip,
            aot_fn,
            st.next_rip,
            st.gpr[4].wrapping_sub(old_rsp) as i64
        );
        ntdll::debug_print(&msg);
    }
    true
}

pub(crate) fn global_diag_counters() -> (u64, u64, u64) {
    (
        AOT_EXEC_HITS.load(Ordering::Relaxed),
        AOT_DEOPT_HITS.load(Ordering::Relaxed),
        AOT_EXT_CALLS.load(Ordering::Relaxed),
    )
}

pub fn log_termination_stats() {
    let loaded = AOT_LOADED_COUNT.load(Ordering::Relaxed);
    let neg = AOT_NEG_CACHED_COUNT.load(Ordering::Relaxed);
    let hits = AOT_EXEC_HITS.load(Ordering::Relaxed);
    let fhits = AOT_FAST_CACHE_HITS.load(Ordering::Relaxed);
    let smc = AOT_SMC_INVALIDATIONS.load(Ordering::Relaxed);
    let deopts = AOT_DEOPT_HITS.load(Ordering::Relaxed);
    let deopt_demoted = AOT_DEOPT_DEMOTED.load(Ordering::Relaxed);
    let ext_calls = AOT_EXT_CALLS.load(Ordering::Relaxed);
    let native = AOT_NATIVE_COUNT.load(Ordering::Relaxed);
    let mut msg = String::new();
    let _ = write!(
        &mut msg,
        "AOT stats loaded_modules={} neg_cached={} native_funcs={} aot_exec_hits={} fast_cache_hits={} smc_invalidations={} aot_deopt_hits={} deopt_demoted={} aot_ext_calls={} st_hits={} st_patched={} mt={}",
        loaded, neg, native, hits, fhits, smc, deopts, deopt_demoted, ext_calls,
        AOT_ST_DISPATCH_HITS.load(Ordering::Relaxed),
        AOT_ST_PATCHED_ENTRIES.load(Ordering::Relaxed),
        is_multi_threaded() as u8
    );
    ntdll::debug_print(&msg);
    if is_aot_profile() { dump_aot_profile("exit"); }
    if is_aot_strict() && hits == 0 {
        strict_abort("aot_exec_hits == 0 at process termination (silent JIT fallback detected)");
    }
}

/// Host register snapshot pushed on the stack by `__cross86_deopt_trampoline` in `entry.S`.
#[repr(C, align(16))]
pub struct DeoptHostRegs {
    gpr: [u64; 32],       // 0x000..0x100 (gpr[30] = return PC, gpr[31] = original SP)
    xmm: [[u64; 2]; 16],  // 0x100..0x200 (q0..q15)
}

/// Windows ARM64 `CONTEXT` layout (912 bytes, 16-byte aligned) for `ntdll!RtlVirtualUnwind`.
#[repr(C, align(16))]
struct Arm64NtContext {
    context_flags: u32,
    cpsr: u32,
    x: [u64; 31],
    sp: u64,
    pc: u64,
    v: [[u64; 2]; 32],
    fpcr: u32,
    fpsr: u32,
    bcr: [u32; 8],
    bvr: [u64; 8],
    wcr: [u32; 2],
    wvr: [u64; 2],
    /// Unknown #69: Wine ARM64EC RtlVirtualUnwind may touch up to sizeof(AMD64 CONTEXT)=1232B.
    _ec_pad: [u64; 64],
}

const CONTEXT_ARM64_FULL: u32 = 0x0040_0007;

fn find_aot_module_by_pc(host_pc: u64) -> Option<&'static AotModuleState> {
    let count = AOT_MODULE_COUNT.load(Ordering::Acquire);
    for i in 0..count {
        let ptr = AOT_MODULES[i].load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        let slot = unsafe { &*ptr };
        if let Some(ref m) = slot.aot {
            if host_pc >= m.dll_base && host_pc < m.dll_end {
                return Some(m);
            }
        }
    }
    None
}

/// Phase 3.4 cold deoptimization callback invoked by `__cross86_deopt_trampoline`.
///
/// Unwinds all active AOT frames from the faulting `@__c86_deopt_exit` call site back to
/// `__cross86_jit_to_aot[_shape]_thunk` (`anchor.thunk_sp`) using `ntdll!RtlVirtualUnwind`,
/// reconstructs sparse guest GPR/XMM/flag SSA values from each frame's `.c86deopt` record
/// (innermost-wins via `already_written_mask`), stores `target_rip` into `st.next_rip`,
/// and returns `anchor.thunk_sp` so the trampoline restores host SP and returns cleanly to JIT.
#[unsafe(export_name = "#cross86_deopt_unwind_and_reconstruct")]
pub unsafe extern "C" fn cross86_deopt_unwind_and_reconstruct(
    target_rip: u64,
    regs: *const DeoptHostRegs,
) -> u64 {
    let hit_no = AOT_DEOPT_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    let Some((state_ptr, thunk_sp, thread_state, entry_rip)) = find_active_deopt_anchor() else {
        strict_abort("Phase 3.4 deopt trampoline entered without active AotDeoptAnchor");
    };
    if state_ptr.is_null() || thunk_sp == 0 || regs.is_null() {
        strict_abort("Phase 3.4 deopt trampoline observed null state/regs/thunk_sp");
    }

    let r = unsafe { &*regs };
    let st = unsafe { &mut *state_ptr };
    if !thread_state.is_null() {
        unsafe {
            (*thread_state).aot_deopt_count = (*thread_state).aot_deopt_count.wrapping_add(1);
            (*thread_state).diag_last_deopt_rva.store(target_rip, Ordering::Relaxed);
        }
    }

    // Unknown #69 & #72: Unwind directly using our pure #![no_std] Windows ARM64 .pdata/.xdata
    // unwinder on HostFrameSnapshot, avoiding Wine Hangover 11.16 ARM64EC RtlVirtualUnwind's
    // AMD64-vs-ARM64 CONTEXT mismatch (which overflowed 912B and halted multi-frame unwinds).
    let mut host_frame = crate::deopt_unwinder::HostFrameSnapshot {
        gpr: r.gpr,
        xmm: r.xmm,
        stack_limit: r.gpr[31].saturating_sub(0x4000),
        stack_base: thunk_sp.saturating_add(0x4000),
    };
    let mut cur_pc = r.gpr[30];

    let mut gpr_out = st.gpr;
    let mut xmm_out = [[0u64; 2]; 16];
    for i in 0..16 {
        let lo = u64::from_le_bytes(st.xmm[i][0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(st.xmm[i][8..16].try_into().unwrap());
        xmm_out[i] = [lo, hi];
    }
    let mut flags_out = [st.nzcv, st.pf, st.af];
    let mut already_written_mask: u64 = 0;

    let mut frames_unwound: usize = 0;
    let mut frames_reconstructed: usize = 0;
    let mut scratch = [crate::deopt_unwinder::ReconstructedValue::Scalar64(0); 256];

    for depth in 0..256usize {
        if cur_pc == 0 || (depth > 0 && host_frame.gpr[31] >= thunk_sp) {
            break;
        }
        let Some(m) = find_aot_module_by_pc(cur_pc) else {
            break;
        };
        if let Some(ref table) = m.deopt_table {
            let pc_off = cur_pc.wrapping_sub(m.dll_base);
            match crate::deopt_unwinder::lookup_c86deopt_record(table, pc_off) {
                Ok((rec, n_rec, n_const)) => {
                    host_frame.stack_limit = host_frame.gpr[31].saturating_sub(0x1000);
                    host_frame.stack_base = thunk_sp.saturating_add(0x4000);
                    match crate::deopt_unwinder::reconstruct_deopt_values(
                        table,
                        rec,
                        n_rec,
                        n_const,
                        &host_frame,
                        &mut scratch,
                        |addr, dst| {
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    addr as *const u8,
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                );
                            }
                            true
                        },
                    ) {
                        Ok(n) => {
                            if let Err(e) = crate::deopt_unwinder::apply_sparse_deopt_with_mask(
                                &scratch[..n],
                                &mut gpr_out,
                                &mut xmm_out,
                                &mut flags_out,
                                &mut already_written_mask,
                            ) {
                                let mut msg = String::new();
                                let _ = write!(
                                    &mut msg,
                                    "AOT deopt apply error depth={} pc_off={:#x} err={:?}",
                                    depth, pc_off, e
                                );
                                if is_aot_strict() {
                                    strict_abort(&msg);
                                }
                                ntdll::debug_print(&msg);
                            } else {
                                frames_reconstructed += 1;
                            }
                        }
                        Err(e) => {
                            let mut msg = String::new();
                            let _ = write!(
                                &mut msg,
                                "AOT deopt reconstruct error depth={} pc_off={:#x} err={:?}",
                                depth, pc_off, e
                            );
                            if is_aot_strict() {
                                strict_abort(&msg);
                            }
                            ntdll::debug_print(&msg);
                        }
                    }
                }
                Err(_) if depth == 0 => {
                    let mut msg = String::new();
                    let _ = write!(
                        &mut msg,
                        "AOT deopt innermost frame missing .c86deopt record at pc={:#x} (off={:#x}) target_rip={:#x}",
                        cur_pc, pc_off, target_rip
                    );
                    if is_aot_strict() {
                        strict_abort(&msg);
                    }
                    ntdll::debug_print(&msg);
                }
                Err(_) => {
                    // Shape trampoline or outer thunk frame without a .c86deopt record; unwind through it.
                }
            }
        }

        // Unwind one host frame using `cur_pc - 4` so a `bl` at the end of a `noreturn` block
        // stays inside `[BeginAddress, BeginAddress + FunctionLength)`.
        let call_rva = cur_pc.wrapping_sub(4).wrapping_sub(m.dll_base) as u32;
        let dll_base = m.dll_base;
        let dll_len = (m.dll_end - m.dll_base) as usize;
        let next_pc = crate::deopt_unwinder::unwind_arm64_pe_frame(
            |rva, len| {
                let start = rva as usize;
                let end = start.checked_add(len)?;
                if end > dll_len {
                    return None;
                }
                Some(unsafe { core::slice::from_raw_parts((dll_base as *const u8).add(start), len) })
            },
            m.pdata_rva,
            m.pdata_size,
            call_rva,
            &mut host_frame,
            |addr, dst| {
                unsafe {
                    core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
                }
                true
            },
        );
        frames_unwound += 1;
        match next_pc {
            Some(npc) if npc != 0 && npc != cur_pc => {
                cur_pc = npc;
            }
            _ => break,
        }
        if host_frame.gpr[31] >= thunk_sp {
            break;
        }
    }

    st.gpr = gpr_out;
    for i in 0..16 {
        st.xmm[i][0..8].copy_from_slice(&xmm_out[i][0].to_le_bytes());
        st.xmm[i][8..16].copy_from_slice(&xmm_out[i][1].to_le_bytes());
    }
    st.nzcv = flags_out[0];
    st.pf = flags_out[1];
    st.af = flags_out[2];
    st.next_rip = target_rip;
    record_deopt_and_maybe_demote(entry_rip, target_rip);

    if is_trace_deopt() || hit_no <= 10 || (hit_no % 250 == 0) {
        let mut msg = String::new();
        let _ = write!(
            &mut msg,
            "AOT deopt #{}! entry_rip={:#x} target_rip={:#x} frames_unwound={} frames_reconstructed={} written_mask={:#x} new_rsp={:#x} thunk_sp={:#x}",
            hit_no, entry_rip, target_rip, frames_unwound, frames_reconstructed, already_written_mask, st.gpr[4], thunk_sp
        );
        ntdll::debug_print(&msg);
    }

    thunk_sp
}

unsafe fn find_exported_symbol_addr(
    base_ptr: *const u8,
    dll_base: u64,
    opt_base: *const u8,
    opt_magic: u16,
    opt_size: usize,
    export_name: &[u8],
) -> u64 {
    if opt_magic != 0x20b || opt_size < 120 {
        return 0;
    }
    let exp_rva = unsafe { opt_base.add(112).cast::<u32>().read() } as usize;
    let exp_size = unsafe { opt_base.add(116).cast::<u32>().read() } as usize;
    if exp_rva == 0 || exp_size < 40 {
        return 0;
    }
    let exp = unsafe { base_ptr.add(exp_rva) };
    let num_names = unsafe { exp.add(24).cast::<u32>().read() } as usize;
    let funcs_rva = unsafe { exp.add(28).cast::<u32>().read() } as usize;
    let names_rva = unsafe { exp.add(32).cast::<u32>().read() } as usize;
    let ords_rva = unsafe { exp.add(36).cast::<u32>().read() } as usize;
    let funcs = unsafe { base_ptr.add(funcs_rva).cast::<u32>() };
    let names = unsafe { base_ptr.add(names_rva).cast::<u32>() };
    let ords = unsafe { base_ptr.add(ords_rva).cast::<u16>() };
    for i in 0..num_names {
        let name_rva = unsafe { names.add(i).read() } as usize;
        let cstr = unsafe { base_ptr.add(name_rva) };
        let mut matched = true;
        for (j, &b) in export_name.iter().enumerate() {
            if unsafe { cstr.add(j).read() } != b {
                matched = false;
                break;
            }
        }
        if matched && unsafe { cstr.add(export_name.len()).read() } == 0 {
            let ord = unsafe { ords.add(i).read() } as usize;
            let sym_rva = unsafe { funcs.add(ord).read() } as u64;
            return dll_base.wrapping_add(sym_rva);
        }
    }
    0
}

unsafe fn patch_exported_handler(
    base_ptr: *const u8,
    dll_base: u64,
    opt_base: *const u8,
    opt_magic: u16,
    opt_size: usize,
    export_name: &[u8],
    handler_addr: u64,
) -> bool {
    if opt_magic != 0x20b || opt_size < 120 {
        return false;
    }
    let exp_rva = unsafe { opt_base.add(112).cast::<u32>().read() } as usize;
    let exp_size = unsafe { opt_base.add(116).cast::<u32>().read() } as usize;
    if exp_rva == 0 || exp_size < 40 {
        return false;
    }
    let exp = unsafe { base_ptr.add(exp_rva) };
    let num_names = unsafe { exp.add(24).cast::<u32>().read() } as usize;
    let funcs_rva = unsafe { exp.add(28).cast::<u32>().read() } as usize;
    let names_rva = unsafe { exp.add(32).cast::<u32>().read() } as usize;
    let ords_rva = unsafe { exp.add(36).cast::<u32>().read() } as usize;
    let funcs = unsafe { base_ptr.add(funcs_rva).cast::<u32>() };
    let names = unsafe { base_ptr.add(names_rva).cast::<u32>() };
    let ords = unsafe { base_ptr.add(ords_rva).cast::<u16>() };
    for i in 0..num_names {
        let name_rva = unsafe { names.add(i).read() } as usize;
        let cstr = unsafe { base_ptr.add(name_rva) };
        let mut matched = true;
        for (j, &b) in export_name.iter().enumerate() {
            if unsafe { cstr.add(j).read() } != b {
                matched = false;
                break;
            }
        }
        if matched && unsafe { cstr.add(export_name.len()).read() } == 0 {
            let ord = unsafe { ords.add(i).read() } as usize;
            let sym_rva = unsafe { funcs.add(ord).read() } as usize;
            let slot_ptr = unsafe { (dll_base as *mut u8).add(sym_rva).cast::<u64>() };
            unsafe { slot_ptr.write(handler_addr) };
            return true;
        }
    }
    false
}

fn is_readable_guest_range(addr: u64, len: usize) -> bool {
    if addr < 0x1_0000 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len as u64) else {
        return false;
    };
    ntdll::query(addr as usize).is_ok_and(|info| {
        let prot = info.protection & 0xff;
        let region_start = info.base_address as usize as u64;
        let region_end = region_start.saturating_add(info.region_size as u64);
        info.state == ntdll::MEM_COMMIT
            && prot != 0
            && prot != ntdll::PAGE_NOACCESS
            && (info.protection & ntdll::PAGE_GUARD) == 0
            && end <= region_end
    })
}

fn safe_read_guest_u32(addr: u64) -> Option<u32> {
    is_readable_guest_range(addr, 4).then(|| unsafe { (addr as *const u32).read_unaligned() })
}

fn safe_read_guest_u64(addr: u64) -> Option<u64> {
    is_readable_guest_range(addr, 8).then(|| unsafe { (addr as *const u64).read_unaligned() })
}

/// Fast-path stack read using the thread's TEB `[StackLimit, StackBase]` bounds
/// (2 memory loads, 0 `NtQueryVirtualMemory` syscalls). Falls back to
/// `safe_read_guest_u64` if `addr` is outside the primary thread stack.
#[inline]
fn fast_read_stack_u64(addr: u64) -> Option<u64> {
    if addr >= 0x1_0000 {
        let teb = current_teb();
        if !teb.is_null() {
            unsafe {
                let stack_base = teb.add(0x08).cast::<u64>().read();
                let stack_limit = teb.add(0x10).cast::<u64>().read();
                if addr >= stack_limit && addr.checked_add(8).is_some_and(|e| e <= stack_base) {
                    return Some((addr as *const u64).read_unaligned());
                }
            }
        }
    }
    safe_read_guest_u64(addr)
}

/// Lock-free 256-entry seqlock cache for `resolve_direct_ec_target` (Unknown #129).
/// Eliminates 3-4 `NtQueryVirtualMemory` wineserver IPC syscalls per `@__c86_ext_call`.
/// `val == 0`: empty, `val == 1`: known non-EC target, else `ec_addr | (pending_rbx_home_write as u64)`.
const DIRECT_EC_CACHE_SIZE: usize = 256;

struct DirectEcCacheSlot {
    seq: AtomicU64,
    key: AtomicU64,
    val: AtomicU64,
}

impl DirectEcCacheSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            key: AtomicU64::new(0),
            val: AtomicU64::new(0),
        }
    }
}

static DIRECT_EC_CACHE: [DirectEcCacheSlot; DIRECT_EC_CACHE_SIZE] = {
    const EMPTY: DirectEcCacheSlot = DirectEcCacheSlot::empty();
    [EMPTY; DIRECT_EC_CACHE_SIZE]
};

#[inline]
fn direct_ec_cache_idx(rip: u64) -> usize {
    let h = rip.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 56) as usize) & (DIRECT_EC_CACHE_SIZE - 1)
}

fn direct_ec_cache_lookup(target_rip: u64) -> Option<u64> {
    let slot = &DIRECT_EC_CACHE[direct_ec_cache_idx(target_rip)];
    let s1 = slot.seq.load(Ordering::Acquire);
    if (s1 & 1) != 0 {
        return None;
    }
    let k = slot.key.load(Ordering::Relaxed);
    let v = slot.val.load(Ordering::Relaxed);
    core::sync::atomic::fence(Ordering::Acquire);
    if slot.seq.load(Ordering::Relaxed) != s1 {
        return None;
    }
    if k == target_rip && v != 0 {
        Some(v)
    } else {
        None
    }
}

fn direct_ec_cache_store(target_rip: u64, val: u64) {
    let slot = &DIRECT_EC_CACHE[direct_ec_cache_idx(target_rip)];
    let s1 = slot.seq.load(Ordering::Relaxed);
    if (s1 & 1) != 0 {
        return;
    }
    if slot
        .seq
        .compare_exchange(s1, s1.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        slot.key.store(target_rip, Ordering::Relaxed);
        slot.val.store(val, Ordering::Relaxed);
        slot.seq.store(s1.wrapping_add(2), Ordering::Release);
    }
}

fn clear_direct_ec_cache() {
    for slot in &DIRECT_EC_CACHE {
        let s1 = slot.seq.load(Ordering::Relaxed);
        if (s1 & 1) == 0
            && slot
                .seq
                .compare_exchange(s1, s1.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            slot.key.store(0, Ordering::Relaxed);
            slot.val.store(0, Ordering::Relaxed);
            slot.seq.store(s1.wrapping_add(2), Ordering::Release);
        }
    }
}

fn safe_read_guest_bytes<const N: usize>(addr: u64) -> Option<[u8; N]> {
    if !is_readable_guest_range(addr, N) {
        return None;
    }
    let mut out = [0u8; N];
    unsafe {
        core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), N);
    }
    Some(out)
}

/// Lock-free 128-entry cache for `is_nonlocal_or_context_ec_target`.
/// Stores `(ec_addr & !3) | (1 + (is_nonlocal as u64))` (`0` = empty).
const NONLOCAL_EC_CACHE_SIZE: usize = 128;
static NONLOCAL_EC_CACHE: [AtomicU64; NONLOCAL_EC_CACHE_SIZE] = {
    const ZERO: AtomicU64 = AtomicU64::new(0);
    [ZERO; NONLOCAL_EC_CACHE_SIZE]
};

fn ascii_contains_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    for i in 0..=(haystack.len() - needle.len()) {
        let mut ok = true;
        for j in 0..needle.len() {
            if haystack[i + j].to_ascii_lowercase() != needle[j].to_ascii_lowercase() {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

fn is_nonlocal_export_name(name: &[u8]) -> bool {
    ascii_contains_ci(name, b"setjmp")
        || ascii_contains_ci(name, b"longjmp")
        || ascii_contains_ci(name, b"rtlunwind")
        || ascii_contains_ci(name, b"rtlcapturecontext")
        || ascii_contains_ci(name, b"rtlrestorecontext")
        || ascii_contains_ci(name, b"raiseexception")
        || ascii_contains_ci(name, b"cxxthrowexception")
}

/// Returns `true` if `ec_addr` belongs to a Windows non-local control-flow or context-capture
/// export (`setjmp`, `longjmp`, `RtlUnwind*`, `RtlCaptureContext`, `RaiseException`, etc.).
///
/// Unknown #105: Such exports MUST NOT be invoked directly via `__cross86_aot_call_arm64ec`
/// from inside an AOT frame, because `setjmp`/`RtlCaptureContext` would capture the ephemeral
/// bridge stack and `longjmp`/`RtlUnwindEx` would unwind past the AOT host frame. Returning
/// `true` causes `cross86_aot_ext_call_bridge` / `run_jit_call_until` to bail out cleanly to
/// `prepare_dispatch`, letting Wine's ARM64EC dispatcher invoke them on the canonical stack.
fn is_nonlocal_or_context_ec_target(ec_addr: u64) -> bool {
    let key = ec_addr & !3;
    if key == 0 {
        return false;
    }
    let idx = (((key >> 2) ^ (key >> 11)) as usize) & (NONLOCAL_EC_CACHE_SIZE - 1);
    let cached = NONLOCAL_EC_CACHE[idx].load(Ordering::Relaxed);
    if (cached & !3) == key && (cached & 3) != 0 {
        return (cached & 3) == 2;
    }

    let mut is_nonlocal = false;
    if let Some((dll_base, dll_size, _)) = ntdll::module_info_for_address(ec_addr as *const c_void) {
        if dll_size >= 0x100 && is_readable_guest_range(dll_base, 0x100) {
            if let Some(e_lfanew) = safe_read_guest_u32(dll_base + 0x3c) {
                let pe = dll_base.wrapping_add(e_lfanew as u64);
                if safe_read_guest_u32(pe) == Some(0x0000_4550) {
                    let magic = safe_read_guest_bytes::<2>(pe + 24)
                        .map(u16::from_le_bytes)
                        .unwrap_or(0);
                    if magic == 0x020b {
                        let exp_rva = safe_read_guest_u32(pe + 0x88).unwrap_or(0) as u64;
                        let exp_size = safe_read_guest_u32(pe + 0x8c).unwrap_or(0) as u64;
                        if exp_rva != 0 && exp_size >= 40 && exp_rva + 40 <= dll_size {
                            let exp = dll_base + exp_rva;
                            let num_names = safe_read_guest_u32(exp + 24).unwrap_or(0).min(16384) as u64;
                            let fn_rva = safe_read_guest_u32(exp + 28).unwrap_or(0) as u64;
                            let names_rva = safe_read_guest_u32(exp + 32).unwrap_or(0) as u64;
                            let ords_rva = safe_read_guest_u32(exp + 36).unwrap_or(0) as u64;
                            if fn_rva != 0 && names_rva != 0 && ords_rva != 0 {
                                for i in 0..num_names {
                                    let Some(name_rva) = safe_read_guest_u32(dll_base + names_rva + i * 4) else {
                                        break;
                                    };
                                    let name_ptr = dll_base + name_rva as u64;
                                    let Some(buf) = safe_read_guest_bytes::<48>(name_ptr) else {
                                        continue;
                                    };
                                    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                                    if !is_nonlocal_export_name(&buf[..len]) {
                                        continue;
                                    }
                                    let Some(ord_b) = safe_read_guest_bytes::<2>(dll_base + ords_rva + i * 2) else {
                                        continue;
                                    };
                                    let ord = u16::from_le_bytes(ord_b) as u64;
                                    let Some(target_rva) = safe_read_guest_u32(dll_base + fn_rva + ord * 4) else {
                                        continue;
                                    };
                                    let sym_va = dll_base + target_rva as u64;
                                    if sym_va == ec_addr {
                                        is_nonlocal = true;
                                        break;
                                    }
                                    // Follow ARM64X `.hexpthk` or `e9 rel32` jump to ARM64EC body.
                                    if let Some(b14) = safe_read_guest_bytes::<14>(sym_va) {
                                        if b14[0..10] == [0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9] {
                                            let rel = i32::from_le_bytes([b14[10], b14[11], b14[12], b14[13]]) as i64;
                                            if sym_va.wrapping_add(14).wrapping_add(rel as u64) == ec_addr {
                                                is_nonlocal = true;
                                                break;
                                            }
                                        } else if b14[0] == 0xe9 {
                                            let rel = i32::from_le_bytes([b14[1], b14[2], b14[3], b14[4]]) as i64;
                                            if sym_va.wrapping_add(5).wrapping_add(rel as u64) == ec_addr {
                                                is_nonlocal = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    NONLOCAL_EC_CACHE[idx].store(key | if is_nonlocal { 2 } else { 1 }, Ordering::Relaxed);
    is_nonlocal
}

/// Phase 5 / Tier 7: Checks if an ARM64EC Win32/NT target is a thread-creation or
/// shared-section-mapping API (`CreateThread`, `NtCreateThreadEx`, `MapViewOfFile`,
/// `NtMapViewOfSection`, etc.) so `transition_to_multi_threaded` fires synchronously
/// BEFORE the syscall creates a second thread or shared mapping.
/// Only invoked while `!is_multi_threaded()`; zero overhead once multi-threaded.
fn is_mt_trigger_ec_target(ec_addr: u64) -> Option<&'static str> {
    const MT_EXPORTS: &[(&[u8], &str)] = &[
        (b"CreateThread", "CreateThread"),
        (b"CreateRemoteThread", "CreateRemoteThread"),
        (b"CreateRemoteThreadEx", "CreateRemoteThreadEx"),
        (b"NtCreateThread", "NtCreateThread"),
        (b"NtCreateThreadEx", "NtCreateThreadEx"),
        (b"RtlCreateUserThread", "RtlCreateUserThread"),
        (b"MapViewOfFile", "MapViewOfFile"),
        (b"MapViewOfFileEx", "MapViewOfFileEx"),
        (b"NtMapViewOfSection", "NtMapViewOfSection"),
        (b"NtMapViewOfSectionEx", "NtMapViewOfSectionEx"),
    ];
    let (dll_base, _, _) = ntdll::module_info_for_address(ec_addr as *const c_void)?;
    let pe_off = safe_read_guest_u32(dll_base + 0x3c)? as u64;
    let opt = dll_base + pe_off + 24;
    let magic = safe_read_guest_u32(opt)? & 0xffff;
    if magic != 0x20b {
        return None;
    }
    let exp_rva = safe_read_guest_u32(opt + 112)? as u64;
    if exp_rva == 0 {
        return None;
    }
    let exp = dll_base + exp_rva;
    let num_names = safe_read_guest_u32(exp + 24)? as u64;
    let addr_tbl = dll_base + safe_read_guest_u32(exp + 28)? as u64;
    let name_tbl = dll_base + safe_read_guest_u32(exp + 32)? as u64;
    let ord_tbl = dll_base + safe_read_guest_u32(exp + 36)? as u64;
    for i in 0..num_names.min(8192) {
        let Some(nrva) = safe_read_guest_u32(name_tbl + i * 4) else { continue; };
        let Some(name_buf) = safe_read_guest_bytes::<32>(dll_base + nrva as u64) else { continue; };
        let nlen = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = &name_buf[..nlen];
        let matched = MT_EXPORTS.iter().find(|&&(exp_name, _)| name == exp_name);
        let Some(&(_, label)) = matched else { continue; };
        let Some(ord_word) = safe_read_guest_u32(ord_tbl + i * 2) else { continue; };
        let ord = (ord_word & 0xffff) as u64;
        let Some(target_rva) = safe_read_guest_u32(addr_tbl + ord * 4) else { continue; };
        let sym_va = dll_base + target_rva as u64;
        if sym_va == ec_addr {
            return Some(label);
        }
        if let Some(b14) = safe_read_guest_bytes::<14>(sym_va) {
            if b14[0..10] == [0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9] {
                let rel = i32::from_le_bytes([b14[10], b14[11], b14[12], b14[13]]) as i64;
                if sym_va.wrapping_add(14).wrapping_add(rel as u64) == ec_addr {
                    return Some(label);
                }
            } else if b14[0] == 0xe9 {
                let rel = i32::from_le_bytes([b14[1], b14[2], b14[3], b14[4]]) as i64;
                if sym_va.wrapping_add(5).wrapping_add(rel as u64) == ec_addr {
                    return Some(label);
                }
            }
        }
    }
    None
}

fn has_valid_ientry_thunk(ec_addr: u64) -> bool {
    if is_nonlocal_or_context_ec_target(ec_addr) {
        return false;
    }
    let Some(word) = ec_addr.checked_sub(4).and_then(safe_read_guest_u32) else {
        return false;
    };
    // Reject `blr x16` (0xd63f0200), `br x16` forwarder stubs (0xd61f0200), or words without `$ientry_thunk` bit 0.
    if word == 0xd63f_0200 || word == 0xd61f_0200 || (word & 1) == 0 {
        return false;
    }
    let offset = ((word as i32 as i64) & !3) as u64;
    let thunk = ec_addr.wrapping_add(offset);
    ntdll::is_ec_code(thunk as usize) || is_readable_guest_range(thunk, 16)
}

fn resolve_direct_ec_target(target_rip: u64, st: &mut MiniGuestState) -> Option<u64> {
    if let Some(cached) = direct_ec_cache_lookup(target_rip) {
        if cached == 1 {
            return None;
        }
        let pending_rbx_home_write = (cached & 1) != 0;
        let ec_addr = cached & !1;
        if pending_rbx_home_write && st.gpr[4] >= 0x1_0000 {
            if let Some(slot) = st.gpr[4].checked_add(0x20) {
                if fast_read_stack_u64(slot).is_some() {
                    unsafe { (slot as *mut u64).write_unaligned(st.gpr[3]) };
                }
            }
        }
        return Some(ec_addr);
    }
    let mut cur = target_rip;
    let mut pending_rbx_home_write = false;
    for _ in 0..3 {
        if matches!(
            crate::abi::classify_code_target(cur),
            crate::abi::CodeTarget::Arm64Ec(_)
        ) {
            if !has_valid_ientry_thunk(cur) {
                direct_ec_cache_store(target_rip, 1);
                return None;
            }
            direct_ec_cache_store(target_rip, (cur & !1) | (pending_rbx_home_write as u64));
            if pending_rbx_home_write && st.gpr[4] >= 0x1_0000 {
                if let Some(slot) = st.gpr[4].checked_add(0x20) {
                    if fast_read_stack_u64(slot).is_some() {
                        unsafe { (slot as *mut u64).write_unaligned(st.gpr[3]) };
                    }
                }
            }
            return Some(cur);
        }
        // Check x64 IAT jump: `ff 25 <disp32>` (`jmp qword ptr [rip + disp32]`).
        if let Some(b6) = safe_read_guest_bytes::<6>(cur) {
            if b6[0] == 0xff && b6[1] == 0x25 {
                let disp = i32::from_le_bytes([b6[2], b6[3], b6[4], b6[5]]) as i64;
                let iat_slot = cur.wrapping_add(6).wrapping_add(disp as u64);
                if let Some(next) = safe_read_guest_u64(iat_slot) {
                    cur = next;
                    continue;
                }
            }
        }
        // Check ARM64X `.hexpthk`: `mov rax, rsp; mov [rax+0x20], rbx; push rbp; pop rbp; jmp rel32`.
        if let Some(b14) = safe_read_guest_bytes::<14>(cur) {
            if b14[0..10] == [0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9] {
                let rel = i32::from_le_bytes([b14[10], b14[11], b14[12], b14[13]]) as i64;
                cur = cur.wrapping_add(14).wrapping_add(rel as u64);
                pending_rbx_home_write = true;
                continue;
            }
        }
        break;
    }
    direct_ec_cache_store(target_rip, 1);
    None
}

/// Checkpoint v53 (P0-B / Unknown #171): Drain Wine synchronous deferred code/metadata
/// invalidations queued by direct ARM64EC Win32 calls (e.g. `VirtualProtect`,
/// `FlushInstructionCache`, `VirtualFree`) before returning to AOT or entering
/// `run_jit_call_until`. Fast-paths to a lock-free empty check when nothing is queued.
#[inline]
fn drain_pending_invalidations_after_ec_call() {
    if let Some(process) = crate::process::get() {
        if process.has_pending_invalidations() {
            let _callbacks = unsafe { crate::thread::CallbackGuard::enter() };
            process.process_pending_invalidations();
        }
    }
}

pub(crate) fn call_arm64ec_direct_from_context(
    ec_addr: u64,
    context: &mut GuestContext,
) -> Result<(), ()> {
    if !has_valid_ientry_thunk(ec_addr) {
        return Err(());
    }
    let popped_rip = fast_read_stack_u64(context.gpr[4]).ok_or(())?;
    let mut tmp = MiniGuestState {
        gpr: [0; 16],
        nzcv: 0,
        gs_base: 0,
        pf: 0,
        af: 0,
        next_rip: popped_rip,
        image_slide: 0,
        df_step: 0,
        smc_epoch_ptr: 0,
        xmm: [[0; 16]; 16],
    };
    sync_guest_to_mini(context, &mut tmp, 0, 0, Some(popped_rip));
    unsafe { cross86_aot_call_arm64ec(ec_addr, &mut tmp as *mut MiniGuestState) };
    drain_pending_invalidations_after_ec_call();
    sync_mini_to_guest(&tmp, context, popped_rip);
    Ok(())
}

/// Phase 3.6 external-call callback invoked by `__cross86_aot_to_jit_bridge`.
///
/// Fast-paths direct ARM64EC Win32 DLL targets via `__cross86_aot_call_arm64ec` (`$ientry_thunk`);
/// otherwise runs guest x86-64 / JIT code synchronously via `ThreadState::run_jit_call_until` until
/// `(return_rip, old_rsp + 8)` and returns `0`, or returns `thunk_sp` on exception/longjmp bailout.
/// Checkpoint v64 (Unknown #201): Ultra-lightweight anchor-protected IC fast-path for
/// intra-module `C86_META_FLAG_HAS_DEOPT` targets cached in `@c86_ic_cache_v2`.
///
/// `@__c86_ext_call` has already verified the SMC epoch, read `(tramp, body)` via seqlock,
/// saved `st.next_rip`, and set `st.next_rip = if body != 0 { ret_rip } else { 0 }`.
/// Returns:
/// - `0`: callee returned without deopt (`@__c86_ext_call` runs `after_call:` normal/tail check).
/// - `1`: callee deopted (`aot_last_ic_deopted = true`; `@__c86_ext_call` hands off to `resume_bridge` -> JIT).
/// - `2`: deopt anchor unavailable (`@__c86_ext_call` restores `st.next_rip` and falls back to `slow:`).
#[unsafe(export_name = "#cross86_aot_ic_deopt_call")]
pub unsafe extern "C" fn cross86_aot_ic_deopt_call(
    target_rip: u64,
    st_ptr: *mut MiniGuestState,
    tramp: u64,
    body: u64,
) -> u64 {
    let cpu_area = crate::abi::current_cpu_area();
    let Some(ts) = (unsafe { crate::thread::from_cpu_area(cpu_area) }) else {
        return 2;
    };
    let thread_ptr = ts as *mut crate::thread::ThreadState;
    let frame_sp = &target_rip as *const u64 as u64;
    let Some((anchor_guard, thunk_sp_ptr)) =
        (unsafe { DeoptAnchorGuard::push(thread_ptr, frame_sp, st_ptr, target_rip) })
    else {
        return 2;
    };
    let deopts_before = unsafe { (*thread_ptr).aot_deopt_count };
    if body != 0 {
        unsafe { jit_to_aot_shape_thunk(tramp, st_ptr, body, thunk_sp_ptr) };
    } else {
        unsafe { jit_to_aot_thunk(tramp, st_ptr, thunk_sp_ptr) };
    }
    drop(anchor_guard);
    if unsafe { (*thread_ptr).aot_deopt_count } != deopts_before {
        unsafe { (*thread_ptr).aot_last_ic_deopted = true; }
        1
    } else {
        0
    }
}

/// Checkpoint v65 (Unknown #203): Ultra-lightweight direct ARM64EC cross-DLL IC fast-path.
/// Invoked directly by `@__c86_ext_call` when `@c86_ic_cache_v2` hits an `IC_BODY_FLAG_DIRECT_EC`
/// entry (`ec_target_tagged = ec_addr | pending_rbx_home_write_bit`). Skips Rust bridge lookup,
/// `AOT_EXT_CALLS` global atomic contention, `find_active_deopt_anchor`, and `DIRECT_EC_CACHE`
/// probing while preserving `.hexpthk` home-slot writes and post-call invalidation draining.
#[unsafe(export_name = "#cross86_aot_ic_ec_call")]
pub unsafe extern "C" fn cross86_aot_ic_ec_call(
    ec_target_tagged: u64,
    st_ptr: *mut MiniGuestState,
) {
    let pending_rbx_home_write = (ec_target_tagged & 1) != 0;
    let ec_addr = ec_target_tagged & !1;
    if pending_rbx_home_write {
        let st = unsafe { &mut *st_ptr };
        if st.gpr[4] >= 0x1_0000 {
            if let Some(slot) = st.gpr[4].checked_add(0x20) {
                if fast_read_stack_u64(slot).is_some() {
                    unsafe { (slot as *mut u64).write_unaligned(st.gpr[3]) };
                }
            }
        }
    }
    unsafe { cross86_aot_call_arm64ec(ec_addr, st_ptr) };
    drain_pending_invalidations_after_ec_call();
}

#[unsafe(export_name = "#cross86_aot_ext_call_bridge")]
pub unsafe extern "C" fn cross86_aot_ext_call_bridge(
    target_rip: u64,
    st_ptr: *mut MiniGuestState,
) -> u64 {
    if st_ptr.is_null() {
        strict_abort("Phase 3.6 ext_call bridge entered with null MiniGuestState");
    }
    let orig_call_rsp = unsafe { (*st_ptr).gpr[4] };
    let orig_return_rip = fast_read_stack_u64(orig_call_rsp);
    unsafe { cross86_aot_ext_call_bridge_inner(target_rip, st_ptr, orig_call_rsp, orig_return_rip, true) }
}

/// Resume variant invoked by `@__c86_ext_call` `slow_tail:` when an IC-cached callee exits
/// non-normally (e.g. a mid-function `TailJump` like `__mingw_pformat`'s switch table, or a
/// deopt inside `#cross86_aot_ic_deopt_call`).
/// Preserves the caller's `orig_call_rsp` and `orig_return_rip` instead of re-reading `[st.gpr[4]]`.
#[unsafe(export_name = "#cross86_aot_ext_call_resume_bridge")]
pub unsafe extern "C" fn cross86_aot_ext_call_resume_bridge(
    resume_rip: u64,
    st_ptr: *mut MiniGuestState,
    orig_call_rsp: u64,
    orig_return_rip: u64,
) -> u64 {
    if st_ptr.is_null() {
        strict_abort("Phase 3.6 ext_call resume bridge entered with null MiniGuestState");
    }
    let mut allow_aot_fast = true;
    let cpu_area = crate::abi::current_cpu_area();
    if let Some(ts) = unsafe { crate::thread::from_cpu_area(cpu_area) } {
        if ts.aot_last_ic_deopted {
            ts.aot_last_ic_deopted = false;
            allow_aot_fast = false;
        }
    }
    unsafe {
        cross86_aot_ext_call_bridge_inner(
            resume_rip,
            st_ptr,
            orig_call_rsp,
            Some(orig_return_rip),
            allow_aot_fast,
        )
    }
}

unsafe fn cross86_aot_ext_call_bridge_inner(
    target_rip: u64,
    st_ptr: *mut MiniGuestState,
    orig_call_rsp: u64,
    orig_return_rip: Option<u64>,
    allow_aot_fast: bool,
) -> u64 {
    let _trace_ext = crate::aot_trace::TraceScope::enter(
        crate::aot_trace::TraceCategory::ExtCallBridge,
        normalize_trace_rva(target_rip, unsafe { (*st_ptr).image_slide }),
        target_rip,
        0,
    );
    let ec = AOT_EXT_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if is_aot_profile() {
        prof_inc(&PROF_EXT_RIP, &PROF_EXT_CNT, target_rip);
        if ec % 25_000 == 0 {
            dump_aot_profile("ext_periodic");
        }
    }
    let st = unsafe { &mut *st_ptr };
    let mut resume_target_rip = target_rip;
    let mut aot_fast_ran = false;

    // Unknown #129 fast path: AOT-to-AOT direct dispatch (0 syscalls, 0 GuestContext copies).
    // Preserves `st.next_rip` (required for V2Shape callers whose normal return leaves
    // `st.next_rip` untouched), `st.image_slide`, `st.smc_epoch_ptr`, and `orig_call_rsp` /
    // `orig_return_rip` (in case the callee tail-calls or deopts with a modified guest RSP).
    if let Some(return_rip) = orig_return_rip {
        if allow_aot_fast && st.gpr[4] == orig_call_rsp {
        if let Some((_, _, thread_ptr, _)) = find_active_deopt_anchor() {
            if !thread_ptr.is_null() {
                let saved_slide = st.image_slide;
                let saved_smc = st.smc_epoch_ptr;
                let saved_next = st.next_rip;
                let frame_sp = &orig_call_rsp as *const u64 as u64;
                let mut cur_rip = target_rip;
                for _hop in 0..32 {
                    let LookupResult::Hit {
                        target,
                        image_slide,
                        smc_epoch_ptr,
                        ic_cache_addr,
                        has_ic_deopt_handler,
                        has_deopt,
                    } = lookup_aot_fn(cur_rip)
                    else {
                        break;
                    };
                    let Some((anchor_guard, thunk_sp_ptr)) =
                        (unsafe { DeoptAnchorGuard::push(thread_ptr, frame_sp, st_ptr, cur_rip) })
                    else {
                        break;
                    };
                    aot_fast_ran = true;
                    st.image_slide = image_slide;
                    st.smc_epoch_ptr = smc_epoch_ptr;
                    st.next_rip = if matches!(target, DispatchTarget::V2Shape { .. }) {
                        return_rip
                    } else {
                        0
                    };
                    let hits = AOT_EXEC_HITS.fetch_add(1, Ordering::Relaxed) + 1;
                    if is_aot_profile() {
                        prof_inc(&PROF_HIT_RIP, &PROF_HIT_CNT, cur_rip);
                        if hits % 25_000 == 0 {
                            dump_aot_profile("periodic");
                        }
                    }
                    let prev_args = (st.gpr[0], st.gpr[1], st.gpr[2], st.gpr[8], st.gpr[9]);
                    let deopts_before = unsafe { (*thread_ptr).aot_deopt_count };
                    let (ic_tramp, ic_body) = match target {
                        DispatchTarget::V1Direct(fn_ptr) => {
                            unsafe { jit_to_aot_thunk(fn_ptr, st_ptr, thunk_sp_ptr) };
                            (fn_ptr, 0u64)
                        }
                        DispatchTarget::V2Shape { trampoline, body_fn } => {
                            unsafe { jit_to_aot_shape_thunk(trampoline, st_ptr, body_fn, thunk_sp_ptr) };
                            (trampoline, body_fn)
                        }
                    };
                    drop(anchor_guard);
                    let did_deopt = unsafe { (*thread_ptr).aot_deopt_count } != deopts_before;
                    let callee_next_rip = st.next_rip;
                    // Unknown #165 + Checkpoint v64 (Unknown #201): Never cache an entry that
                    // just deopted (`!did_deopt`). `C86_META_FLAG_HAS_DEOPT` entries are cached
                    // in `@c86_ic_cache_v2` ONLY when `has_ic_deopt_handler` is bound, tagging
                    // bit 0 of `slot[2]` so `@__c86_ext_call` dispatches them through
                    // `#cross86_aot_ic_deopt_call` (which pushes a `DeoptAnchorGuard` + `thunk_sp`)
                    // and `@__c86_pic1_miss` excludes them from per-callsite PIC-1 slots.
                    let can_cache_ic = !is_ic_cache_disabled()
                        && (!has_deopt || has_ic_deopt_handler)
                        && !did_deopt
                        && ic_cache_addr != 0
                        && smc_epoch_ptr == saved_smc
                        && smc_epoch_ptr != 0
                        && (unsafe { (*(smc_epoch_ptr as *const AtomicU64)).load(Ordering::Relaxed) } as u32) == 0;
                    if callee_next_rip == return_rip
                        && st.gpr[4] == orig_call_rsp.wrapping_add(8)
                    {
                        if can_cache_ic {
                            populate_ic_cache_slot(ic_cache_addr, cur_rip, ic_tramp, ic_body, has_deopt);
                        }
                        st.image_slide = saved_slide;
                        st.smc_epoch_ptr = saved_smc;
                        st.next_rip = saved_next;
                        return 0;
                    }
                    // Unknown #163 + v54 Fix #2: Clean intra-module tail-call (`!did_deopt`,
                    // `rsp == orig_call_rsp`, `callee_next_rip > 1`, `callee_next_rip != cur_rip`).
                    // NEVER chain directly into AOT after a deopt: `deopt_unwinder` may have only
                    // reconstructed a partial `written_mask`, so deopts must hand off to JIT.
                    // Checkpoint v62 (Unknown #196): Allow self-tail-call chaining (e.g. libstdc++
                    // `__si_class_type_info::__do_dyncast` 0x1cb6aa0 walking C++ single-inheritance
                    // RTTI chains) whenever argument/return GPRs made forward progress; `_hop in 0..32`
                    // bounds worst-case chain length before yielding cleanly to JIT.
                    let made_progress = callee_next_rip != cur_rip
                        || (st.gpr[0], st.gpr[1], st.gpr[2], st.gpr[8], st.gpr[9]) != prev_args;
                    if !is_tail_chain_disabled()
                        && !did_deopt
                        && callee_next_rip > 1
                        && made_progress
                        && st.gpr[4] == orig_call_rsp
                    {
                        if can_cache_ic {
                            populate_ic_cache_slot(ic_cache_addr, cur_rip, ic_tramp, ic_body, has_deopt);
                        }
                        if is_trace_tail() {
                            let mut msg = String::new();
                            let _ = write!(&mut msg, "AOT tail_chain hop={}: {:#x} -> {:#x} rsp={:#x}", _hop, cur_rip, callee_next_rip, st.gpr[4]);
                            ntdll::debug_print(&msg);
                        }
                        cur_rip = callee_next_rip;
                        resume_target_rip = callee_next_rip;
                        continue;
                    }
                    if is_trace_tail() && (did_deopt || (callee_next_rip != return_rip && callee_next_rip != 0)) {
                        let mut msg = String::new();
                        let _ = write!(&mut msg, "AOT ext_exit cur={:#x} next={:#x} ret={:#x} rsp={:#x} orig_rsp={:#x} did_deopt={} has_deopt={} can_ic={}", cur_rip, callee_next_rip, return_rip, st.gpr[4], orig_call_rsp, did_deopt, has_deopt, can_cache_ic);
                        ntdll::debug_print(&msg);
                    }
                    if callee_next_rip != 0
                        && !(callee_next_rip == cur_rip && st.gpr[4] == orig_call_rsp)
                    {
                        resume_target_rip = callee_next_rip;
                    }
                    break;
                }
                st.image_slide = saved_slide;
                st.smc_epoch_ptr = saved_smc;
                st.next_rip = saved_next;
            }
        }
        }
    }

    if !aot_fast_ran {
        if let Some(ec_target) = resolve_direct_ec_target(target_rip, st) {
            let mut mt_trigger = false;
            if !is_multi_threaded() {
                if let Some(reason) = is_mt_trigger_ec_target(ec_target) {
                    mt_trigger = true;
                    transition_to_multi_threaded(reason);
                }
            }
            // Checkpoint v65 (Unknown #203): Cache non-MT-trigger (or post-MT) direct ARM64EC
            // cross-DLL targets in the caller module's `@c86_ic_cache_v2` so hot Win32/CRT/OpenGL
            // calls bypass the Rust bridge on subsequent invocations.
            if !mt_trigger && !is_ic_cache_disabled() {
                if let Some(cached_tagged) = direct_ec_cache_lookup(target_rip) {
                    if cached_tagged > 1 && st.smc_epoch_ptr != 0 {
                        let epoch_clean = (unsafe {
                            (*(st.smc_epoch_ptr as *const AtomicU64)).load(Ordering::Relaxed)
                        } as u32)
                            == 0;
                        if epoch_clean {
                            if let Some((ic_cache_addr, has_ic_ec_handler)) =
                                ic_cache_for_smc_epoch_ptr(st.smc_epoch_ptr)
                            {
                                if has_ic_ec_handler && ic_cache_addr != 0 {
                                    populate_ic_cache_direct_ec_slot(
                                        ic_cache_addr,
                                        target_rip,
                                        cached_tagged,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            unsafe { cross86_aot_call_arm64ec(ec_target, st_ptr) };
            drain_pending_invalidations_after_ec_call();
            return 0;
        }
    }

    let Some((outer_state_ptr, thunk_sp, thread_ptr, _)) = find_active_deopt_anchor() else {
        strict_abort("Phase 3.6 ext_call bridge entered without active AotDeoptAnchor");
    };
    if outer_state_ptr.is_null() || thunk_sp == 0 || thread_ptr.is_null() {
        strict_abort("Phase 3.6 ext_call bridge observed null anchor state/thread/thunk_sp");
    }

    let call_rsp = orig_call_rsp;
    let Some(return_rip) = orig_return_rip else {
        let ts = unsafe { &mut *thread_ptr };
        sync_mini_to_guest(st, &mut ts.context, target_rip);
        let outer = unsafe { &mut *outer_state_ptr };
        sync_guest_to_mini(
            &ts.context,
            outer,
            outer.image_slide,
            outer.smc_epoch_ptr,
            Some(target_rip),
        );
        return thunk_sp;
    };

    let expected_rsp = call_rsp.wrapping_add(8);
    let ts = unsafe { &mut *thread_ptr };
    if is_trace_tail() {
        let mut msg = String::new();
        let _ = write!(&mut msg, "AOT jit_fallback target={:#x} resume={:#x} ret={:#x} rsp={:#x} exp_rsp={:#x} aot_ran={}", target_rip, resume_target_rip, return_rip, call_rsp, expected_rsp, aot_fast_ran);
        ntdll::debug_print(&msg);
    }
    sync_mini_to_guest(st, &mut ts.context, resume_target_rip);
    let _trace_jit = crate::aot_trace::TraceScope::enter(
        crate::aot_trace::TraceCategory::ExtCallJitFallback,
        normalize_trace_rva(resume_target_rip, st.image_slide),
        resume_target_rip,
        return_rip,
    );
    let _ret_guard = unsafe { ExtCallReturnGuard::enter(thread_ptr, return_rip) };
    match ts.run_jit_call_until(return_rip, expected_rsp) {
        Ok(()) => {
            if is_trace_tail() {
                let mut msg = String::new();
                let _ = write!(&mut msg, "AOT jit_return ok=true target={:#x} ctx_rip={:#x}", target_rip, ts.context.rip);
                ntdll::debug_print(&msg);
            }
            sync_guest_to_mini(&ts.context, st, st.image_slide, st.smc_epoch_ptr, None);
            0
        }
        Err(()) => {
            if is_trace_tail() {
                let mut msg = String::new();
                let _ = write!(&mut msg, "AOT jit_return ok=false target={:#x} ctx_rip={:#x}", target_rip, ts.context.rip);
                ntdll::debug_print(&msg);
            }
            let resume_rip = ts.context.rip;
            let outer = unsafe { &mut *outer_state_ptr };
            sync_guest_to_mini(
                &ts.context,
                outer,
                outer.image_slide,
                outer.smc_epoch_ptr,
                Some(resume_rip),
            );
            thunk_sp
        }
    }
}


/// Checkpoint v39 (Unknown #144/#148): Live CPUID bridge patched into `.aot.dll`'s
/// exported `c86_cpuid_handler_ptr` so AOT `CPUID` matches JIT `process.cpuid` 100%.
extern "C" fn cross86_aot_cpuid_bridge(leaf: u32, subleaf: u32, out: *mut [u32; 4]) {
    if out.is_null() {
        return;
    }
    let (eax, ebx, ecx, edx) = if let Some(process) = crate::process::get() {
        let r = process.cpuid.run(leaf, subleaf);
        (r.eax, r.ebx, r.ecx, r.edx)
    } else {
        (0, 0, 0, 0)
    };
    unsafe {
        *out = [eax, ebx, ecx, edx];
    }
}
