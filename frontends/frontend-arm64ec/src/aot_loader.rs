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
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};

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
const STATUS_AOT_STRICT_FAILURE: i32 = 0xC000_0001u32 as i32; // STATUS_UNSUCCESSFUL

static AOT_STRICT_CACHE: AtomicU8 = AtomicU8::new(0); // 0=uninit, 1=false, 2=true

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

/// Check host ARMv8.4-RCPC2 (`ldapur`/`stlur`) support.
/// Uses `windows_aarch64::host_features()` first (native Windows ARM64 + registry/EL1 query),
/// falling back to `mrs id_aa64isar1_el1` on Linux/Wine/QEMU where the kernel emulates EL0 MRS
/// (note: ARM64EC sets `target_arch = "arm64ec"`, not `"aarch64"`).
#[inline]
fn host_supports_rcpc2() -> bool {
    if windows_aarch64::host_features().contains(backend_aarch64::HostFeatures::RCPC2) {
        return true;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    if crate::ntdll::uses_wine_synchronous_notifications() {
        let isar1: u64;
        unsafe {
            core::arch::asm!(
                "mrs {}, id_aa64isar1_el1",
                out(reg) isar1,
                options(nomem, nostack, preserves_flags)
            );
        }
        return ((isar1 >> 20) & 0xf) >= 2;
    }
    false
}

const FAST_CACHE_SIZE: usize = 256;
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
struct MiniGuestState {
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

struct AotModuleState {
    guest_base: u64,
    guest_size: u64,
    image_slide: u64,
    dll_base: u64,
    dll_end: u64,
    deopt_table: Option<Box<[u8]>>,
    table: C86MetaTable,
    entry_count: usize,
    native_count: usize,
    /// Monotonically incremented on any SMC invalidation overlapping this module (M3.3c).
    smc_epoch: AtomicU64,
    /// Atomic per-entry SMC invalidation bitset (1 bit per `.c86meta` entry; 1 = invalidated).
    invalid_bits: Box<[AtomicU64]>,
    /// Lock-free 256-entry direct-mapped cache: `(rva as u64) | (((idx + 1) as u64) << 32)`.
    fast_cache: Box<[AtomicU64; FAST_CACHE_SIZE]>,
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
static AOT_EXEC_HITS: AtomicU64 = AtomicU64::new(0);
static AOT_FAST_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static AOT_SMC_INVALIDATIONS: AtomicU64 = AtomicU64::new(0);
static AOT_DEOPT_HITS: AtomicU64 = AtomicU64::new(0);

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
}

/// Phase 3.4 per-thread anchor linking an active AOT invocation to its `MiniGuestState`
/// and the saved host `sp` inside `__cross86_jit_to_aot[_shape]_thunk`.
#[repr(C)]
struct AotDeoptAnchor {
    teb: u64,
    state_ptr: *mut MiniGuestState,
    thunk_sp: u64,
    prev: *mut AotDeoptAnchor,
}

static DEOPT_ANCHOR_HEAD: AtomicPtr<AotDeoptAnchor> = AtomicPtr::new(core::ptr::null_mut());
static DEOPT_ANCHOR_LOCK: AtomicBool = AtomicBool::new(false);

fn lock_deopt_anchors() {
    while DEOPT_ANCHOR_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

fn unlock_deopt_anchors() {
    DEOPT_ANCHOR_LOCK.store(false, Ordering::Release);
}

struct DeoptAnchorGuard {
    node: *mut AotDeoptAnchor,
}

impl DeoptAnchorGuard {
    unsafe fn push(node: *mut AotDeoptAnchor) -> Self {
        lock_deopt_anchors();
        let head = DEOPT_ANCHOR_HEAD.load(Ordering::Relaxed);
        unsafe { (*node).prev = head };
        DEOPT_ANCHOR_HEAD.store(node, Ordering::Release);
        unlock_deopt_anchors();
        Self { node }
    }
}

impl Drop for DeoptAnchorGuard {
    fn drop(&mut self) {
        lock_deopt_anchors();
        let mut cur = DEOPT_ANCHOR_HEAD.load(Ordering::Relaxed);
        let mut prev_link: *mut *mut AotDeoptAnchor = core::ptr::null_mut();
        while !cur.is_null() {
            let next = unsafe { (*cur).prev };
            if cur == self.node {
                if prev_link.is_null() {
                    DEOPT_ANCHOR_HEAD.store(next, Ordering::Release);
                } else {
                    unsafe { *prev_link = next };
                }
                break;
            }
            prev_link = unsafe { &mut (*cur).prev as *mut *mut AotDeoptAnchor };
            cur = next;
        }
        unlock_deopt_anchors();
    }
}

fn find_active_deopt_anchor(teb: u64) -> Option<(*mut MiniGuestState, u64)> {
    lock_deopt_anchors();
    let mut cur = DEOPT_ANCHOR_HEAD.load(Ordering::Acquire);
    let mut found = None;
    while !cur.is_null() {
        let node = unsafe { &*cur };
        if node.teb == teb {
            found = Some((node.state_ptr, node.thunk_sp));
            break;
        }
        cur = node.prev;
    }
    unlock_deopt_anchors();
    found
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
    let (meta_ptr, text_va, dll_size, llvm_st_slice, deopt_ptr_patched) = unsafe {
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
            }
        }
        // Patch exported `c86_deopt_handler_ptr` in `.data` with `__cross86_deopt_trampoline` (Unknown #63).
        let mut patched = false;
        if opt_magic == 0x20b && opt_size >= 120 {
            let exp_rva = opt_base.add(112).cast::<u32>().read() as usize;
            let exp_size = opt_base.add(116).cast::<u32>().read() as usize;
            if exp_rva != 0 && exp_size >= 40 {
                let exp = base_ptr.add(exp_rva);
                let num_names = exp.add(24).cast::<u32>().read() as usize;
                let funcs_rva = exp.add(28).cast::<u32>().read() as usize;
                let names_rva = exp.add(32).cast::<u32>().read() as usize;
                let ords_rva = exp.add(36).cast::<u32>().read() as usize;
                let funcs = base_ptr.add(funcs_rva).cast::<u32>();
                let names = base_ptr.add(names_rva).cast::<u32>();
                let ords = base_ptr.add(ords_rva).cast::<u16>();
                const TARGET_EXPORT: &[u8] = b"c86_deopt_handler_ptr";
                for i in 0..num_names {
                    let name_rva = names.add(i).read() as usize;
                    let cstr = base_ptr.add(name_rva);
                    let mut matched = true;
                    for (j, &b) in TARGET_EXPORT.iter().enumerate() {
                        if cstr.add(j).read() != b {
                            matched = false;
                            break;
                        }
                    }
                    if matched && cstr.add(TARGET_EXPORT.len()).read() == 0 {
                        let ord = ords.add(i).read() as usize;
                        let sym_rva = funcs.add(ord).read() as usize;
                        let slot_ptr = (dll_base as *mut u8).add(sym_rva).cast::<u64>();
                        slot_ptr.write(cross86_deopt_trampoline as *const () as u64);
                        patched = true;
                        break;
                    }
                }
            }
        }
        (meta, text, size_of_image, llvm_st, patched)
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
    if (hdr.flags & C86_GLOBAL_FLAG_REQUIRES_RCPC2) != 0 && !host_supports_rcpc2() {
        let msg = "AOT DLL requires ARMv8.4 RCPC2 (LRCPC >= 2), unsupported on host";
        if is_aot_strict() {
            strict_abort(msg);
        }
        ntdll::debug_print(msg);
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
    let fast_cache = Box::new(core::array::from_fn(|_| AtomicU64::new(0)));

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
        deopt_table,
        table,
        entry_count,
        native_count: native_cnt,
        smc_epoch: AtomicU64::new(0),
        invalid_bits: inv_vec.into_boxed_slice(),
        fast_cache,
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
                for idx in 0..m.entry_count {
                    let (e_start, e_end) = match m.table {
                        C86MetaTable::V1 { entries_ptr } => {
                            let e = unsafe { entries_ptr.add(idx).read() };
                            (e.guest_rva, e.guest_rva.saturating_add(e.guest_size.max(1)))
                        }
                        C86MetaTable::V2 { entries_ptr, .. } => {
                            let e = unsafe { entries_ptr.add(idx).read() };
                            // V2 entries are sorted by guest_rva; bound conservatively by next entry or page
                            let next_rva = if idx + 1 < m.entry_count {
                                unsafe { entries_ptr.add(idx + 1).read().guest_rva }
                            } else {
                                m.guest_size as u32
                            };
                            (e.guest_rva, next_rva.max(e.guest_rva.saturating_add(1)))
                        }
                    };
                    if e_end > rva_start && e_start < rva_end {
                        let word = idx >> 6;
                        let mask = 1u64 << (idx & 63);
                        let prev = m.invalid_bits[word].fetch_or(mask, Ordering::AcqRel);
                        if (prev & mask) == 0 {
                            newly_invalidated += 1;
                        }
                        let cslot_idx = ((e_start >> 2) as usize) & (FAST_CACHE_SIZE - 1);
                        m.fast_cache[cslot_idx].store(0, Ordering::Release);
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
                    "AOT SMC invalidate: mod_base={:#x} range={:?} newly_invalidated={} smc_epoch={} total_invalidated={}",
                    m.guest_base, range, newly_invalidated, new_epoch, total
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

enum LookupResult {
    Hit {
        target: DispatchTarget,
        image_slide: u64,
        smc_epoch_ptr: u64,
    },
    /// Module is registered, but either has no `.aot.dll` or this RIP has no valid native entry.
    MissInKnownModule,
    /// RIP does not fall inside any registered module slot yet.
    UnknownModule,
}

#[inline]
fn resolve_entry(m: &AotModuleState, idx: usize) -> Option<DispatchTarget> {
    match m.table {
        C86MetaTable::V1 { entries_ptr } => {
            let e = unsafe { entries_ptr.add(idx).read() };
            if (e.flags & AOT_FLAG_NATIVE_BODY) != 0 && e.aot_fn != 0 {
                Some(DispatchTarget::V1Direct(e.aot_fn))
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
            Some(DispatchTarget::V2Shape {
                trampoline: tramp,
                body_fn: dll_base.wrapping_add(e.aot_body_rva as u64),
            })
        }
    }
}

#[inline]
fn lookup_in_module(m: &AotModuleState, guest_rip: u64) -> Option<(DispatchTarget, u64, u64)> {
    if guest_rip < m.guest_base || guest_rip >= m.guest_base.saturating_add(m.guest_size) {
        return None;
    }
    let rva = (guest_rip - m.guest_base) as u32;
    let smc_epoch_ptr = (&m.smc_epoch as *const AtomicU64) as u64;

    // O(1) lock-free direct-mapped fast-path lookup cache
    let slot_idx = ((rva >> 2) as usize) & (FAST_CACHE_SIZE - 1);
    let cached = m.fast_cache[slot_idx].load(Ordering::Acquire);
    if cached != 0 && (cached as u32) == rva {
        let idx = ((cached >> 32) as usize).wrapping_sub(1);
        if idx < m.entry_count && !is_entry_invalid(m, idx) {
            if let Some(target) = resolve_entry(m, idx) {
                AOT_FAST_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                return Some((target, m.image_slide, smc_epoch_ptr));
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
    let target = resolve_entry(m, idx)?;
    let packed = (rva as u64) | (((idx + 1) as u64) << 32);
    m.fast_cache[slot_idx].store(packed, Ordering::Release);
    Some((target, m.image_slide, smc_epoch_ptr))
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
                    Some((target, image_slide, smc_epoch_ptr)) => LookupResult::Hit {
                        target,
                        image_slide,
                        smc_epoch_ptr,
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

/// Attempt to execute `context.rip` via any loaded companion `.aot.dll` and `__cross86_jit_to_aot_thunk`.
/// Returns `true` if handled by AOT (with `context` updated to the return address).
pub fn try_execute_aot(context: &mut GuestContext) -> bool {
    let (target, image_slide, smc_epoch_ptr) = match lookup_aot_fn(context.rip) {
        LookupResult::Hit {
            target,
            image_slide,
            smc_epoch_ptr,
        } => (target, image_slide, smc_epoch_ptr),
        LookupResult::MissInKnownModule => return false,
        LookupResult::UnknownModule => {
            probe_and_register_module(context.rip);
            match lookup_aot_fn(context.rip) {
                LookupResult::Hit {
                    target,
                    image_slide,
                    smc_epoch_ptr,
                } => (target, image_slide, smc_epoch_ptr),
                _ => return false,
            }
        }
    };

    let old_rsp = context.gpr[4];
    let entry_rip = context.rip;
    let rf = context.arithmetic_flags as u64;
    let n_bit = (rf >> 7) & 1;
    let z_bit = (rf >> 6) & 1;
    let c_inv = ((rf & 1) ^ 1) & 1;
    let v_bit = (rf >> 11) & 1;
    let nzcv_in = (n_bit << 31) | (z_bit << 30) | (c_inv << 29) | (v_bit << 28);
    let pf_in = ((rf >> 2) & 1) ^ 1;
    let af_in = rf & 0x10;
    let mut st = MiniGuestState {
        gpr: context.gpr,
        nzcv: nzcv_in,
        gs_base: current_teb() as u64,
        pf: pf_in,
        af: af_in,
        next_rip: 0,
        image_slide,
        df_step: context.df_step as u64,
        smc_epoch_ptr,
        xmm: context.xmm,
    };
    // Unknown #66: Under v2 direct-shape bodies (Shapes 0..30), normal return leaves
    // `st.next_rip` untouched; pre-populate it with the caller's guest return address at `[old_rsp]`.
    // Cold deopt (`@__c86_deopt_exit`) or Shape-31 legacy thunks overwrite `st.next_rip` as needed.
    if matches!(target, DispatchTarget::V2Shape { .. }) && old_rsp != 0 {
        st.next_rip = unsafe { (old_rsp as *const u64).read_unaligned() };
    }
    let mut anchor = AotDeoptAnchor {
        teb: current_teb() as u64,
        state_ptr: &mut st as *mut MiniGuestState,
        thunk_sp: 0,
        prev: core::ptr::null_mut(),
    };
    let _anchor_guard = unsafe { DeoptAnchorGuard::push(&mut anchor as *mut AotDeoptAnchor) };
    let aot_fn = match target {
        DispatchTarget::V1Direct(fn_ptr) => {
            unsafe { jit_to_aot_thunk(fn_ptr, &mut st, &mut anchor.thunk_sp as *mut u64) };
            fn_ptr
        }
        DispatchTarget::V2Shape { trampoline, body_fn } => {
            unsafe {
                jit_to_aot_shape_thunk(
                    trampoline,
                    &mut st,
                    body_fn,
                    &mut anchor.thunk_sp as *mut u64,
                )
            };
            body_fn
        }
    };
    drop(_anchor_guard);
    // Unknown #67: Only treat `st.next_rip == entry_rip` as an unexecuted entry-bailout when
    // guest RSP is unchanged (`st.gpr[4] == old_rsp`). A recursive deopt back at `entry_rip`
    // has mutated guest stack state and MUST commit `st` to `context`.
    if st.next_rip == 0 || (st.next_rip == entry_rip && st.gpr[4] == old_rsp) {
        // Cold fault/deopt at function entry (e.g., #DE on first instruction):
        // fall through to JIT without updating context or looping in prepare_dispatch.
        return false;
    }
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
    context.rip = st.next_rip;
    let hits = AOT_EXEC_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits <= 5 || hits == 10 || hits == 50 || hits == 100 || (hits % 250 == 0) {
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

pub fn log_termination_stats() {
    let loaded = AOT_LOADED_COUNT.load(Ordering::Relaxed);
    let neg = AOT_NEG_CACHED_COUNT.load(Ordering::Relaxed);
    let hits = AOT_EXEC_HITS.load(Ordering::Relaxed);
    let fhits = AOT_FAST_CACHE_HITS.load(Ordering::Relaxed);
    let smc = AOT_SMC_INVALIDATIONS.load(Ordering::Relaxed);
    let deopts = AOT_DEOPT_HITS.load(Ordering::Relaxed);
    let native = AOT_NATIVE_COUNT.load(Ordering::Relaxed);
    let mut msg = String::new();
    let _ = write!(
        &mut msg,
        "AOT stats loaded_modules={} neg_cached={} native_funcs={} aot_exec_hits={} fast_cache_hits={} smc_invalidations={} aot_deopt_hits={}",
        loaded, neg, native, hits, fhits, smc, deopts
    );
    ntdll::debug_print(&msg);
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
    let teb = current_teb() as u64;
    let Some((state_ptr, thunk_sp)) = find_active_deopt_anchor(teb) else {
        strict_abort("Phase 3.4 deopt trampoline entered without active AotDeoptAnchor");
    };
    if state_ptr.is_null() || thunk_sp == 0 || regs.is_null() {
        strict_abort("Phase 3.4 deopt trampoline observed null state/regs/thunk_sp");
    }

    let r = unsafe { &*regs };
    let st = unsafe { &mut *state_ptr };

    let mut ctx = Arm64NtContext {
        context_flags: CONTEXT_ARM64_FULL,
        cpsr: 0,
        x: [0u64; 31],
        sp: r.gpr[31],
        pc: r.gpr[30],
        v: [[0u64; 2]; 32],
        fpcr: 0,
        fpsr: 0,
        bcr: [0u32; 8],
        bvr: [0u64; 8],
        wcr: [0u32; 2],
        wvr: [0u64; 2],
        _ec_pad: [0u64; 64],
    };
    ctx.x.copy_from_slice(&r.gpr[..31]);
    ctx.v[..16].copy_from_slice(&r.xmm);

    let mut gpr_out = st.gpr;
    let mut xmm_out = [[0u64; 2]; 16];
    for i in 0..16 {
        let lo = u64::from_le_bytes(st.xmm[i][0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(st.xmm[i][8..16].try_into().unwrap());
        xmm_out[i] = [lo, hi];
    }
    let mut flags_out = [st.nzcv, st.pf, st.af];
    let mut already_written_mask: u64 = 0;

    type RtlLookupFn = unsafe extern "system" fn(u64, *mut u64, *mut c_void) -> *const c_void;
    type RtlVirtualUnwindFn = unsafe extern "system" fn(
        u32,
        u64,
        u64,
        *const c_void,
        *mut Arm64NtContext,
        *mut *mut c_void,
        *mut u64,
        *mut c_void,
    ) -> *const c_void;

    let rtl_lookup: Option<RtlLookupFn> = call_checker::native_ntdll_export(b"RtlLookupFunctionEntry")
        .map(|a| unsafe { core::mem::transmute(a) });
    let rtl_unwind: Option<RtlVirtualUnwindFn> = call_checker::native_ntdll_export(b"RtlVirtualUnwind")
        .map(|a| unsafe { core::mem::transmute(a) });

    let mut frames_unwound: usize = 0;
    let mut frames_reconstructed: usize = 0;
    let mut scratch = [crate::deopt_unwinder::ReconstructedValue::Scalar64(0); 48];

    for depth in 0..256usize {
        if ctx.pc == 0 || (depth > 0 && ctx.sp >= thunk_sp) {
            break;
        }
        if let Some(m) = find_aot_module_by_pc(ctx.pc) {
            if let Some(ref table) = m.deopt_table {
                let pc_off = ctx.pc.wrapping_sub(m.dll_base);
                match crate::deopt_unwinder::lookup_c86deopt_record(table, pc_off) {
                    Ok((rec, n_rec, n_const)) => {
                        let mut snap_gpr = [0u64; 32];
                        snap_gpr[..31].copy_from_slice(&ctx.x);
                        snap_gpr[31] = ctx.sp;
                        let mut snap_xmm = [[0u64; 2]; 16];
                        snap_xmm.copy_from_slice(&ctx.v[..16]);
                        let snap = crate::deopt_unwinder::HostFrameSnapshot {
                            gpr: snap_gpr,
                            xmm: snap_xmm,
                            stack_limit: ctx.sp.saturating_sub(0x1000),
                            stack_base: thunk_sp.saturating_add(0x4000),
                        };
                        match crate::deopt_unwinder::reconstruct_deopt_values(
                            table,
                            rec,
                            n_rec,
                            n_const,
                            &snap,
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
                            ctx.pc, pc_off, target_rip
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
        }

        // Unwind one host frame via ntdll!RtlVirtualUnwind using `ctx.pc - 4` so a `bl` at the
        // very end of a `noreturn` block stays inside `[BeginAddress, EndAddress)`.
        let Some(lookup) = rtl_lookup else { break };
        let Some(unwind) = rtl_unwind else { break };
        let call_pc = ctx.pc.wrapping_sub(4);
        let mut img_base: u64 = 0;
        let rf = unsafe { lookup(call_pc, &mut img_base, core::ptr::null_mut()) };
        if rf.is_null() {
            // Leaf frame without .pdata: caller PC is in x30.
            let next_pc = ctx.x[30];
            if next_pc == 0 || next_pc == ctx.pc {
                break;
            }
            ctx.pc = next_pc;
        } else {
            let mut handler_data: *mut c_void = core::ptr::null_mut();
            let mut estab_frame: u64 = 0;
            unsafe {
                unwind(
                    0,
                    img_base,
                    call_pc,
                    rf,
                    &mut ctx as *mut Arm64NtContext,
                    &mut handler_data,
                    &mut estab_frame,
                    core::ptr::null_mut(),
                );
            }
        }
        frames_unwound += 1;
        if ctx.sp >= thunk_sp {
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

    if hit_no <= 10 || (hit_no % 250 == 0) {
        let mut msg = String::new();
        let _ = write!(
            &mut msg,
            "AOT deopt #{}! target_rip={:#x} frames_unwound={} frames_reconstructed={} written_mask={:#x} new_rsp={:#x}",
            hit_no, target_rip, frames_unwound, frames_reconstructed, already_written_mask, st.gpr[4]
        );
        ntdll::debug_print(&msg);
    }

    thunk_sp
}
