use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};

use runtime::telemetry::Cross86Telemetry;

use crate::abi::{
    Arm64EcContext, Arm64EcExtendedContext, CONTEXT_AMD64_FULL, CONTEXT_CONTROL_WORD, CONTEXT_CS,
    CONTEXT_DS, CONTEXT_EFLAGS, CONTEXT_ES, CONTEXT_FLAGS, CONTEXT_FS, CONTEXT_GS, CONTEXT_MXCSR,
    CONTEXT_MXCSR_COPY, CONTEXT_SS, CONTEXT_STATUS_WORD, CONTEXT_TAG_WORD, CpuArea,
    EMULATOR_DATA_ENTER, EMULATOR_DATA_GUEST_CONTEXT, EMULATOR_DATA_RESUME,
    EMULATOR_DATA_THREAD_STATE, STATUS_SUCCESS, STATUS_UNSUCCESSFUL, X64ReturnInstr,
    cross86_arm64ec_enter, cross86_arm64ec_resume, current_cpu_area, current_teb,
};
use crate::cpu::SystemCpuInformation;
use crate::deferred_invalidation::MetadataUpdateKind;
use crate::eflags_sideband;
use crate::memory_events::{self, EventKind, MemoryRange};
use crate::process::ThreadRemoval;
use crate::{call_checker, ntdll, process, thread};

const fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

const EMULATOR_STACK_SIZE: usize = 0x40000;
const THREAD_STATE_OFFSET: usize = EMULATOR_STACK_SIZE;
const CONTEXT_AMD64_OFFSET: usize = align_up(
    THREAD_STATE_OFFSET + core::mem::size_of::<thread::ThreadState>(),
    core::mem::align_of::<Arm64EcExtendedContext>(),
);
const THREAD_BLOCK_SIZE: usize =
    CONTEXT_AMD64_OFFSET + core::mem::size_of::<Arm64EcExtendedContext>();
const _: () = {
    assert!(THREAD_STATE_OFFSET % core::mem::align_of::<thread::ThreadState>() == 0);
    assert!(CONTEXT_AMD64_OFFSET % core::mem::align_of::<Arm64EcExtendedContext>() == 0);
    assert!(
        CONTEXT_AMD64_OFFSET >= THREAD_STATE_OFFSET + core::mem::size_of::<thread::ThreadState>()
    );
};
const TEB_CLIENT_ID_THREAD_OFFSET: usize = 0x48;
const TEB_CPU_AREA_OFFSET: usize = 0x1788;
const STATUS_ACCESS_DENIED: i32 = 0xc000_0022_u32 as i32;
const THREAD_TERMINATE: u32 = 0x0001;
const THREAD_SUSPEND_RESUME: u32 = 0x0002;
const THREAD_GET_CONTEXT: u32 = 0x0008;
const THREAD_QUERY_INFORMATION: u32 = 0x0040;
const MEM_RESET: u32 = 0x0008_0000;
const MEM_RESET_UNDO: u32 = 0x0100_0000;
const PAGE_EXECUTE_MASK: u32 = 0x10 | 0x20 | 0x40 | 0x80;
const PAGE_WRITABLE_MASK: u32 = 0x04 | 0x08 | 0x40 | 0x80;
#[unsafe(no_mangle)]
pub extern "system" fn ProcessInit() -> i32 {
    let cpu_area = current_cpu_area();
    let sideband_offered = if !cpu_area.is_null() {
        let raw = unsafe { eflags_sideband::exchange_slot(cpu_area, 0) };
        eflags_sideband::is(raw, eflags_sideband::OFFER)
    } else {
        false
    };
    if let Err(status) = call_checker::install() {
        ntdll::debug_print("ProcessInit: call_checker::install failed");
        return status;
    }
    let process = process::initialize();
    Cross86Telemetry.set_enabled(process.telemetry_enabled);
    if process.exception_dispatcher == 0 {
        ntdll::debug_print("ProcessInit: exception_dispatcher unavailable");
        return STATUS_UNSUCCESSFUL;
    }
    let Ok(page) = ntdll::allocate(0x1000, ntdll::PAGE_EXECUTE_READWRITE) else {
        ntdll::debug_print("ProcessInit: failed to allocate X64ReturnInstr page");
        return STATUS_UNSUCCESSFUL;
    };
    unsafe {
        page.cast::<u8>().write(0xc3);
    }
    X64ReturnInstr.store(page as usize, Ordering::Release);
    eflags_sideband::set_enabled(sideband_offered);
    if sideband_offered && !cpu_area.is_null() {
        unsafe {
            eflags_sideband::release_store_slot(
                cpu_area,
                eflags_sideband::make(eflags_sideband::ACK, 0),
            );
        }
    }
    STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "system" fn ProcessTerm(_handle: *mut c_void, after: i32, _status: i32) {
    let Some(process) = process::get() else {
        return;
    };
    if after == 0 {
        crate::aot_loader::log_termination_stats();
        crate::aot_trace::flush_on_exit();
        process.begin_termination();
    } else {
        process.finish_termination();
        crate::perf_map::flush();
    }
}

fn current_thread_id() -> Result<usize, i32> {
    let teb = current_teb();
    if !teb.is_null() {
        // SAFETY: `TEB.ClientId.UniqueThread` lives at offset 0x48 in the
        // 64-bit Windows/Wine TEB shared by x64 and ARM64EC threads.
        let id = unsafe {
            teb.cast::<u8>()
                .add(TEB_CLIENT_ID_THREAD_OFFSET)
                .cast::<usize>()
                .read()
        };
        if id != 0 {
            return Ok(id);
        }
    }
    ntdll::current_thread_info().map(|info| info.id)
}

#[unsafe(no_mangle)]
pub extern "system" fn ThreadInit() -> i32 {
    let cpu_area = unsafe { current_cpu_area().as_mut() };
    let Some(cpu_area) = cpu_area else {
        ntdll::debug_print("ThreadInit: missing cpu_area");
        return STATUS_UNSUCCESSFUL;
    };
    let Some(process) = process::get() else {
        ntdll::debug_print("ThreadInit: process not initialized");
        return STATUS_UNSUCCESSFUL;
    };
    let Ok(thread_id) = current_thread_id() else {
        ntdll::debug_print("ThreadInit: current_thread_id failed");
        return STATUS_UNSUCCESSFUL;
    };
    // Process init enabled TSO only on its own thread; Darwin does not carry
    // it to new threads. Barrier-free code must never run without it.
    if process.hardware_tso && !ntdll::enable_hardware_tso() {
        ntdll::debug_print("ThreadInit: enable_hardware_tso failed");
        return STATUS_UNSUCCESSFUL;
    }

    // Allocate emulator stack and ThreadState in one VM block without touching
    // the shared translator heap. ThreadInit executes under loader_section
    // before suspend_doorbell is armed, so contending on the translator heap
    // critical section here lets a concurrent NtSuspendThread freeze the thread
    // while holding loader_section (or even the translator heap lock itself).
    let Ok(block) = ntdll::allocate(THREAD_BLOCK_SIZE, ntdll::PAGE_READWRITE) else {
        ntdll::debug_print("ThreadInit: thread block allocation failed");
        return STATUS_UNSUCCESSFUL;
    };
    let state_storage = unsafe { block.cast::<u8>().add(THREAD_STATE_OFFSET).cast::<c_void>() };
    let state_raw = unsafe { thread::init_in_place(state_storage, process) };
    let state = unsafe { &mut *state_raw.cast::<thread::ThreadState>() };

    // Arm suspend_doorbell before touching process.threads so Wine's
    // usr1_handler defers suspension (InSyscallCallback is already set by
    // Wine's arm64ec_thread_init) instead of suspending while holding a lock.
    cpu_area.suspend_doorbell = &mut state.context.runtime.scratch.interrupt_doorbell;

    if !process.register_thread(thread_id, state_raw) {
        cpu_area.suspend_doorbell = core::ptr::null_mut();
        unsafe {
            thread::drop_in_place_raw(state_raw);
        }
        ntdll::free(block);
        ntdll::debug_print("ThreadInit: register_thread failed");
        return STATUS_UNSUCCESSFUL;
    }
    // Phase 5 / Tier 7 defense-in-depth: any second thread initializing in this process
    // flips all AOT modules out of SINGLE_THREADED mode before executing guest code.
    static THREAD_INIT_SEEN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
    if THREAD_INIT_SEEN.fetch_add(1, core::sync::atomic::Ordering::AcqRel) >= 1 {
        crate::aot_loader::transition_to_multi_threaded("ThreadInit");
    }
    cpu_area.emulator_stack_limit = block as u64;
    cpu_area.emulator_stack_base = block as u64 + EMULATOR_STACK_SIZE as u64;
    cpu_area.emulator_data[EMULATOR_DATA_GUEST_CONTEXT] =
        (&mut state.context as *mut runtime::context::GuestContext).cast();
    cpu_area.emulator_data[EMULATOR_DATA_THREAD_STATE] = state_raw;
    cpu_area.emulator_data[EMULATOR_DATA_ENTER] = cross86_arm64ec_enter as *const () as *mut c_void;
    cpu_area.emulator_data[EMULATOR_DATA_RESUME] =
        cross86_arm64ec_resume as *const () as *mut c_void;
    // Wine initially points ContextAmd64 at EmulatorDataInline (CpuArea + 0x50).
    // Relocate it into the disjoint per-thread Arm64EcExtendedContext slot in our
    // VM block (outside ThreadState, so `&Arm64EcContext` never aliases `&mut
    // ThreadState` during BeginSimulation) only when null or aliasing the inline
    // slot, leaving any OS-owned ContextAmd64 untouched on native Windows.
    let inline_slot =
        core::ptr::addr_of_mut!(cpu_area.emulator_data_inline).cast::<Arm64EcContext>();
    if cpu_area.context_amd64.is_null() || core::ptr::eq(cpu_area.context_amd64, inline_slot) {
        let context_storage = unsafe {
            block
                .cast::<u8>()
                .add(CONTEXT_AMD64_OFFSET)
                .cast::<Arm64EcExtendedContext>()
        };
        unsafe {
            context_storage.write(Arm64EcExtendedContext::zeroed());
            cpu_area.context_amd64 = core::ptr::addr_of_mut!((*context_storage).context);
        }
    }
    unsafe {
        eflags_sideband::release_store_slot(cpu_area, 0);
    }

    // SAFETY: the CPU area owns context_amd64 for this thread, and ThreadInit
    // runs before translated execution can access it.
    if let Some(context) = unsafe { cpu_area.context_amd64.as_mut() } {
        unsafe {
            context.write_u32(CONTEXT_FLAGS, CONTEXT_AMD64_FULL);
            context.write_u32(CONTEXT_MXCSR, 0x1f80);
            context.write_u16(CONTEXT_CS, 0x33);
            context.write_u16(CONTEXT_DS, 0x2b);
            context.write_u16(CONTEXT_ES, 0x2b);
            context.write_u16(CONTEXT_FS, 0x53);
            context.write_u16(CONTEXT_GS, 0x2b);
            context.write_u16(CONTEXT_SS, 0x2b);
            context.write_u32(CONTEXT_EFLAGS, 0x202);
            context.write_u16(CONTEXT_CONTROL_WORD, 0x027f);
            context.write_u16(CONTEXT_STATUS_WORD, 0);
            context.write_u16(CONTEXT_TAG_WORD, 0);
            context.write_u32(CONTEXT_MXCSR_COPY, 0x1f80);
        }
    }
    STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "system" fn ThreadTerm(thread_handle: *mut c_void, _exit_code: i32) -> i32 {
    crate::aot_loader::log_termination_stats();
    terminate_thread(thread_handle)
}

fn terminate_thread(thread_handle: *mut c_void) -> i32 {
    if !ntdll::handle_has_access(thread_handle, THREAD_TERMINATE) {
        return STATUS_ACCESS_DENIED;
    }
    let thread_handle = match ntdll::duplicate_handle(
        thread_handle,
        THREAD_QUERY_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT,
    ) {
        Ok(handle) => handle,
        Err(status) => return status,
    };
    let info = match ntdll::thread_info(thread_handle.raw()) {
        Ok(info) => info,
        Err(status) => return status,
    };
    let current = match ntdll::current_thread_info() {
        Ok(current) => current,
        Err(status) => return status,
    };
    if info.process_id != current.process_id {
        return STATUS_SUCCESS;
    }
    let mut suspended = None;
    if info.id != current.id {
        let status = ntdll::suspend_thread(thread_handle.raw());
        if status < 0 {
            return status;
        }
        suspended = Some(SuspendedThread(thread_handle.raw()));
        let status = ntdll::wait_for_suspended_context(thread_handle.raw());
        if status < 0 {
            return status;
        }
    }

    let Some(cpu_area) = (unsafe { cpu_area_from_teb(info.teb) }) else {
        return STATUS_UNSUCCESSFUL;
    };
    let state = cpu_area.emulator_data[1];
    let Some(process) = process::get() else {
        return STATUS_SUCCESS;
    };
    unsafe { thread::log_exit_context(state, info.id) };
    match process.remove_thread(info.id, state) {
        ThreadRemoval::Missing => return STATUS_SUCCESS,
        ThreadRemoval::StateMismatch => return STATUS_UNSUCCESSFUL,
        ThreadRemoval::Removed => {}
    }

    let block = cpu_area.emulator_stack_limit as *mut c_void;
    cpu_area.emulator_data[0] = core::ptr::null_mut();
    cpu_area.emulator_data[1] = core::ptr::null_mut();
    if !block.is_null() {
        let owned_context = unsafe {
            block
                .cast::<u8>()
                .add(CONTEXT_AMD64_OFFSET)
                .cast::<Arm64EcContext>()
        };
        if core::ptr::eq(cpu_area.context_amd64, owned_context) {
            cpu_area.context_amd64 = core::ptr::null_mut();
        }
    }
    unsafe {
        eflags_sideband::release_store_slot(cpu_area, 0);
    }
    unsafe {
        thread::drop_in_place_raw(state);
    }
    cpu_area.suspend_doorbell = core::ptr::null_mut();
    cpu_area.emulator_stack_base = 0;
    cpu_area.emulator_stack_limit = 0;
    if !block.is_null() {
        ntdll::free(block);
    }
    core::mem::forget(suspended);
    STATUS_SUCCESS
}

struct SuspendedThread(*mut c_void);

impl Drop for SuspendedThread {
    fn drop(&mut self) {
        ntdll::resume_thread(self.0);
    }
}

unsafe fn cpu_area_from_teb(teb: *mut c_void) -> Option<&'static mut CpuArea> {
    if teb.is_null() {
        return None;
    }
    let area = unsafe {
        teb.cast::<u8>()
            .add(TEB_CPU_AREA_OFFSET)
            .cast::<*mut CpuArea>()
            .read()
    };
    if area.is_null() {
        return None;
    }
    unsafe { area.as_mut() }
}

#[unsafe(no_mangle)]
pub extern "system" fn ResetToConsistentState(
    exception: *mut c_void,
    guest_context: *mut c_void,
    native_context: *mut c_void,
) -> i32 {
    unsafe {
        crate::exception::reset(
            exception.cast::<crate::exception::ExceptionRecord>(),
            guest_context.cast::<crate::abi::Arm64EcContext>(),
            native_context.cast::<crate::exception::Arm64Context>(),
        )
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn NotifyMemoryAlloc(
    address: *mut c_void,
    size: usize,
    allocation_type: u32,
    protection: u32,
    after: i32,
    status: i32,
) {
    if after == 0 {
        if address.is_null() || size == 0 {
            let _ = memory_events::begin_without_invalidation(EventKind::Allocate, None);
        } else {
            let _ = memory_events::begin(EventKind::Allocate, range(address, size));
        }
        return;
    }
    let pending = memory_events::finish(EventKind::Allocate);
    let reset = allocation_type & MEM_RESET != 0;
    if status == STATUS_SUCCESS && allocation_type & MEM_RESET_UNDO == 0 {
        crate::syscall_fastpath::invalidate();
    }
    if let Some(pending) = pending
        && status == STATUS_SUCCESS
        && allocation_type & MEM_RESET_UNDO == 0
        && (reset || protection & PAGE_EXECUTE_MASK != 0)
    {
        update_cached_metadata(
            pending.or_else(|| range(address, size)),
            MetadataUpdateKind::Remove,
        );
        record_invalidation(
            &Cross86Telemetry.arm64ec_alloc_requests,
            &Cross86Telemetry.arm64ec_alloc_removed,
            invalidate_range(pending.or_else(|| range(address, size))),
        );
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn NotifyMemoryFree(
    address: *mut c_void,
    size: usize,
    _free_type: u32,
    after: i32,
    status: i32,
) {
    if after == 0 {
        if memory_events::is_suppressed() {
            let _ = memory_events::begin(EventKind::Free, None);
            return;
        }
        if address.is_null() {
            let _ = memory_events::begin_without_invalidation(EventKind::Free, None);
            return;
        }
        let pending = if size == 0 {
            match ntdll::query(address as usize) {
                Ok(info) if info.allocation_base.is_null() => {
                    let _ = memory_events::begin_without_invalidation(EventKind::Free, None);
                    return;
                }
                _ => allocation_range(address),
            }
        } else {
            range(address, size)
        };
        let _ = memory_events::begin(EventKind::Free, pending);
        return;
    }
    let pending = memory_events::finish(EventKind::Free);
    if status == STATUS_SUCCESS {
        crate::syscall_fastpath::invalidate();
    }
    if let Some(Some(pending)) = pending
        && status == STATUS_SUCCESS
    {
        update_cached_metadata(Some(pending), MetadataUpdateKind::Remove);
        record_invalidation(
            &Cross86Telemetry.arm64ec_free_requests,
            &Cross86Telemetry.arm64ec_free_removed,
            invalidate_range(Some(pending)),
        );
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn NotifyMemoryProtect(
    address: *mut c_void,
    size: usize,
    protection: u32,
    after: i32,
    status: i32,
) {
    let writable = protection & PAGE_WRITABLE_MASK != 0;
    if memory_events::is_cross_process_work() {
        if after != 0 && status == STATUS_SUCCESS && !memory_events::is_suppressed() {
            crate::syscall_fastpath::invalidate();
            let affected = range(address, size);
            if let Some(process) = process::get()
                && let Some(affected) = affected
            {
                process
                    .engine
                    .memory_protection_changed(affected.start, affected.end);
            }
            update_cached_metadata(affected, MetadataUpdateKind::Poison);
            let _ = invalidate_range(affected);
        }
        return;
    }
    if after == 0 {
        let requested = (!address.is_null() && size != 0)
            .then(|| range(address, size))
            .flatten();
        let tracked = if let Some(requested) = requested {
            if writable {
                memory_events::begin(EventKind::Protect, Some(requested))
            } else {
                memory_events::begin_preserving_images(EventKind::Protect, Some(requested))
            }
        } else {
            let _ = memory_events::begin_without_invalidation(EventKind::Protect, None);
            false
        };
        if !memory_events::is_suppressed()
            && let Some(requested) = requested
            && let Some(process) = process::get()
        {
            let prep = process
                .engine
                .begin_memory_protect(requested.start, requested.end);
            if prep.pinned && tracked {
                memory_events::mark_smc_pin(EventKind::Protect, requested);
            }
        }
        return;
    }
    let has_events = memory_events::has_current_events();
    let (pending, smc_protect) = memory_events::finish_with_smc_pin(EventKind::Protect);
    let succeeded = status == STATUS_SUCCESS;
    if let Some(process) = process::get() {
        let unpin = smc_protect.or_else(|| {
            (!has_events && !memory_events::is_suppressed())
                .then(|| range(address, size))
                .flatten()
        });
        if let Some(unpin) = unpin {
            process
                .engine
                .end_memory_protect(unpin.start, unpin.end, succeeded);
        }
    }
    if succeeded {
        crate::syscall_fastpath::invalidate();
    }
    if let Some(pending) = pending
        && succeeded
    {
        let pending = pending.or_else(|| range(address, size));
        update_cached_metadata(pending, MetadataUpdateKind::Poison);
        record_invalidation(
            &Cross86Telemetry.arm64ec_protect_requests,
            &Cross86Telemetry.arm64ec_protect_removed,
            if writable {
                invalidate_range_reusable(pending)
            } else {
                invalidate_range_reusable_preserving_images(pending)
            },
        );
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn NotifyMapViewOfSection(
    _unknown1: *mut c_void,
    address: *mut c_void,
    _unknown2: *mut c_void,
    size: usize,
    _allocation_type: u32,
    protection: u32,
) -> i32 {
    if memory_events::is_suppressed() {
        return STATUS_SUCCESS;
    }
    // Phase 5 / Tier 7 defense-in-depth: mapping a writable shared section
    // (PAGE_READWRITE=0x04 or PAGE_EXECUTE_READWRITE=0x40) may expose guest memory
    // to another process; flip to MULTI_THREADED before guest code touches it.
    if (protection & (0x04 | 0x40)) != 0 {
        crate::aot_loader::transition_to_multi_threaded("NotifyMapViewOfSection");
    }
    crate::syscall_fastpath::invalidate();
    let mapped = range(address, size).or_else(|| allocation_range(address));
    update_cached_metadata(mapped, MetadataUpdateKind::Remove);
    record_invalidation(
        &Cross86Telemetry.arm64ec_map_requests,
        &Cross86Telemetry.arm64ec_map_removed,
        invalidate_range(mapped),
    );
    STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "system" fn NotifyUnmapViewOfSection(address: *mut c_void, after: i32, status: i32) {
    if after == 0 {
        if address.is_null()
            || ntdll::query(address as usize).is_ok_and(|info| info.allocation_base.is_null())
        {
            let _ = memory_events::begin_without_invalidation(EventKind::Unmap, None);
            return;
        }
        let pending = allocation_range(address);
        crate::syscall_fastpath::invalidate();
        if memory_events::begin(EventKind::Unmap, pending) {
            record_invalidation(
                &Cross86Telemetry.arm64ec_unmap_requests,
                &Cross86Telemetry.arm64ec_unmap_removed,
                invalidate_range(pending),
            );
        }
    } else {
        let pending = memory_events::finish(EventKind::Unmap);
        if status == STATUS_SUCCESS {
            crate::syscall_fastpath::invalidate();
            if let Some(Some(pending)) = pending {
                update_cached_metadata(Some(pending), MetadataUpdateKind::Remove);
                let _ = invalidate_range(Some(pending));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn FlushInstructionCacheHeavy(address: *const c_void, size: usize) {
    if memory_events::is_suppressed() {
        return;
    }
    record_invalidation(
        &Cross86Telemetry.arm64ec_flush_requests,
        &Cross86Telemetry.arm64ec_flush_removed,
        invalidate_code(address, size),
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpu64FlushInstructionCache(address: *const c_void, size: usize) {
    if memory_events::is_suppressed() {
        return;
    }
    record_invalidation(
        &Cross86Telemetry.arm64ec_flush_requests,
        &Cross86Telemetry.arm64ec_flush_removed,
        invalidate_code(address, size),
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpu64NotifyMemoryDirty(address: *mut c_void, size: usize) {
    if memory_events::is_suppressed() {
        return;
    }
    if ntdll::uses_wine_synchronous_notifications()
        && crate::memory::is_entry_validated_code_range(address as u64, size)
    {
        // These pages remain writable by design. Their translated entries
        // validate guest bytes before execution, so retiring on every Wine
        // dirty notification only creates an invalidate/recompile loop.
        return;
    }
    record_invalidation(
        &Cross86Telemetry.arm64ec_dirty_requests,
        &Cross86Telemetry.arm64ec_dirty_removed,
        invalidate_code(address, size),
    );
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpu64NotifyReadFile(
    _handle: *mut c_void,
    address: *mut c_void,
    size: usize,
    after: i32,
    status: i32,
) {
    if ntdll::uses_wine_synchronous_notifications() {
        // Wine checks the destination before it reports any code writes.
        // Restore only permissions hidden by our SMC guard during the read.
        if after == 0 {
            let pending = range(address, size);
            if memory_events::begin_without_invalidation(EventKind::ReadFile, pending)
                && let Some(pending) = pending
                && let Some(process) = process::get()
                && process.engine.with_smc_tracker(|tracker| {
                    tracker.tracks_writable_code_in_range(pending.start, pending.end)
                }) == Some(true)
            {
                let prep = process.engine.begin_memory_protect(pending.start, pending.end);
                if prep.pinned {
                    memory_events::mark_smc_pin(EventKind::ReadFile, pending);
                }
            }
        } else {
            let (_, pinned) = memory_events::finish_with_smc_pin(EventKind::ReadFile);
            if let Some(pinned) = pinned
                && let Some(process) = process::get()
            {
                let _ = invalidate_range_reusable(Some(pinned));
                // This syscall did not change the guest's permissions.
                process.engine.end_memory_protect(pinned.start, pinned.end, false);
            }
        }
        return;
    }

    if after == 0 {
        let pending = range(address, size);
        if memory_events::begin(EventKind::ReadFile, pending) {
            record_invalidation(
                &Cross86Telemetry.arm64ec_read_file_requests,
                &Cross86Telemetry.arm64ec_read_file_removed,
                invalidate_range(pending),
            );
        }
        return;
    }

    let pending = memory_events::finish(EventKind::ReadFile);
    if status >= 0 {
        let pending = pending.flatten().or_else(|| range(address, size));
        update_cached_metadata(pending, MetadataUpdateKind::Poison);
        record_invalidation(
            &Cross86Telemetry.arm64ec_read_file_requests,
            &Cross86Telemetry.arm64ec_read_file_removed,
            invalidate_range(pending),
        );
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpu64IsProcessorFeaturePresent(feature: u32) -> u8 {
    u8::from(process::get().is_some_and(|process| process.processor_info.is_present(feature)))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn UpdateProcessorInformation(info: *mut SystemCpuInformation) {
    let Some(info) = (unsafe { info.as_mut() }) else {
        return;
    };
    if let Some(process) = process::get() {
        process.processor_info.update(info);
    }
}

fn range(address: *mut c_void, size: usize) -> Option<MemoryRange> {
    let start = address as u64;
    let end = start.checked_add(size as u64)?;
    (size != 0).then_some(MemoryRange { start, end })
}

const fn metadata_range(range: MemoryRange) -> crate::volatile_metadata::AddressRange {
    crate::volatile_metadata::AddressRange {
        start: range.start,
        end: range.end,
    }
}

fn update_cached_metadata(range: Option<MemoryRange>, kind: MetadataUpdateKind) {
    if ntdll::uses_wine_synchronous_notifications() {
        let Some(process) = process::get() else {
            return;
        };
        if let Some(range) = range {
            process.defer_metadata_update(range.start, range.end, kind);
        } else {
            process.defer_all_metadata_updates(kind);
        }
        return;
    }

    if let Some(process) = process::get() {
        process.apply_metadata_update(kind, range.map(metadata_range));
    }
}

fn allocation_range(address: *mut c_void) -> Option<MemoryRange> {
    let (start, end) = ntdll::allocation_range(address as usize)?;
    Some(MemoryRange { start, end })
}

fn record_invalidation(requests: &AtomicU64, removed: &AtomicU64, result: Option<usize>) {
    let Some(count) = result else {
        return;
    };
    Cross86Telemetry.increment(requests);
    Cross86Telemetry.add(removed, count);
}

fn invalidate_range(range: Option<MemoryRange>) -> Option<usize> {
    let Some(range) = range else {
        return None;
    };
    let Some(process) = process::get() else {
        return None;
    };
    if ntdll::uses_wine_synchronous_notifications() {
        process.defer_code_invalidation(range.start, range.end);
        return Some(0);
    }
    Some(process.invalidate_code(range.start, range.end))
}

fn invalidate_range_reusable(range: Option<MemoryRange>) -> Option<usize> {
    let range = range?;
    let process = process::get()?;
    if ntdll::uses_wine_synchronous_notifications() {
        process.defer_code_invalidation_reusable(range.start, range.end);
        return Some(0);
    }
    Some(process.invalidate_code_reusable(range.start, range.end))
}

fn invalidate_range_reusable_preserving_images(range: Option<MemoryRange>) -> Option<usize> {
    let range = range?;
    let process = process::get()?;
    if ntdll::uses_wine_synchronous_notifications() {
        process.defer_code_invalidation_reusable_preserving_images(range.start, range.end);
        return Some(0);
    }
    Some(process.invalidate_code_reusable_preserving_images(range.start, range.end))
}

fn invalidate_code(address: *const c_void, size: usize) -> Option<usize> {
    let Some(process) = process::get() else {
        return None;
    };
    if address.is_null() {
        update_cached_metadata(None, MetadataUpdateKind::Poison);
        if ntdll::uses_wine_synchronous_notifications() {
            process.defer_all_invalidation();
            return Some(0);
        }
        return Some(process.engine.invalidate_all());
    }
    let Some(range) = range(address.cast_mut(), size) else {
        return None;
    };
    update_cached_metadata(Some(range), MetadataUpdateKind::Poison);
    if ntdll::uses_wine_synchronous_notifications() {
        process.defer_engine_invalidation(range.start, range.end);
        Some(0)
    } else {
        Some(
            process
                .engine
                .invalidate_guest_range(range.start, range.end),
        )
    }
}
