use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ops::ControlFlow;
use core::sync::atomic::{AtomicU64, Ordering};

use backend_aarch64::NativeExclusiveState;
use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use runtime::context::GuestContext;
use runtime::execution::{ExitRecord, ExitTag, IntegerDivide};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::{FrontendThread, NativeTransfer};
use runtime::helpers::integer_divide;
use runtime::ret_cache::{RET_CACHE_NATIVE_EXIT_TAG, RET_CACHE_NATIVE_TARGET_TAG};
use runtime::telemetry::Cross86Telemetry;
use runtime::{EngineThread, ExecutionResult, PreparedExecution};

use crate::abi::{
    Arm64EcContext, CONTEXT_GPRS, CONTEXT_RIP, CodeTarget, CpuArea, DispatchTarget,
    EMULATOR_DATA_THREAD_STATE, EntryFrame, classify_code_target, current_cpu_area,
    resolve_entry_target,
};
use crate::context_bridge::{self, TF};
use crate::eflags_sideband;
use crate::exception;
use crate::exception_resume::ExceptionStack;
use crate::failure;
use crate::memory::Arm64EcFrontend;
use crate::memory_events::ThreadEvents;
use crate::ntdll;
use crate::process::{self, Backend};

/// Yields a write fault waits for a concurrent SMC transition before the
/// guest sees it.
const STALE_WRITE_FAULT_RETRIES: u32 = 64;

#[derive(Debug)]
pub struct Arm64EcThread {
    entry_targets: EntryTargetCache,
}

impl Arm64EcThread {
    fn new() -> Self {
        Self {
            entry_targets: EntryTargetCache::new(),
        }
    }
}

impl FrontendThread for Arm64EcThread {
    fn enter_translated_code(&self) {
        if let Some(area) = unsafe { current_cpu_area().as_mut() } {
            area.in_syscall_callback = 0;
        }
    }

    fn leave_translated_code(&self) {
        if let Some(area) = unsafe { current_cpu_area().as_mut() } {
            area.in_syscall_callback = 1;
        }
    }

    fn prepare_guest_context(&self, guest_context: &mut GuestContext) {
        guest_context.runtime.native_exit =
            crate::abi::cross86_arm64ec_native_exit as *const () as u64;
        guest_context.runtime.jit_dynamic_transfer =
            crate::abi::cross86_arm64ec_dynamic_transfer as *const () as u64;
    }

    fn can_link_transfer(
        &self,
        guest_context: &GuestContext,
        _default_mode: runtime::frontend::GuestMode,
        _target_mode: runtime::frontend::GuestMode,
    ) -> bool {
        matches!(
            classify_code_target(guest_context.rip),
            CodeTarget::X64(address) if address == guest_context.rip
        ) && !crate::aot_loader::has_aot_entry(guest_context.rip)
            && !crate::aot_loader::is_active_ext_call_return_rip(guest_context.rip)
    }

    fn resolve_entry_target(&mut self, guest_rip: u64) -> u64 {
        self.entry_targets.resolve(guest_rip)
    }

    fn canonicalize_transfer_target(&mut self, guest_rip: u64) -> u64 {
        self.entry_targets.lookup(guest_rip).unwrap_or(guest_rip)
    }

    fn resolve_native_transfer(&self, guest_rip: u64, direct_call: bool) -> Option<NativeTransfer> {
        let (body, leaf) = crate::memory::resolve_native_ffs(guest_rip)?;
        let tag = if leaf {
            RET_CACHE_NATIVE_TARGET_TAG
        } else {
            RET_CACHE_NATIVE_TARGET_TAG | RET_CACHE_NATIVE_EXIT_TAG
        };
        Some(NativeTransfer {
            cache_entry: body | tag,
            resume_entry: crate::abi::cross86_arm64ec_cached_native_resume as *const () as u64,
            resume_value: body | u64::from(direct_call),
        })
    }
}

type JitThread = EngineThread<'static, Backend, Arm64EcFrontend, Arm64EcThread>;

const ENTRY_TARGET_CACHE_SIZE: usize = 256;
const EMPTY_ENTRY_TARGET: u64 = u64::MAX;

#[derive(Copy, Clone, Debug)]
struct EntryTarget {
    incoming: u64,
    resolved: u64,
}

impl EntryTarget {
    const EMPTY: Self = Self {
        incoming: EMPTY_ENTRY_TARGET,
        resolved: 0,
    };
}

#[derive(Debug)]
struct EntryTargetCache {
    sequence: u64,
    entries: [EntryTarget; ENTRY_TARGET_CACHE_SIZE],
}

impl EntryTargetCache {
    fn new() -> Self {
        Self {
            sequence: crate::memory::mapping_sequence(),
            entries: [EntryTarget::EMPTY; ENTRY_TARGET_CACHE_SIZE],
        }
    }

    #[inline]
    fn refresh(&mut self) {
        let sequence = crate::memory::mapping_sequence();
        if self.sequence != sequence {
            self.sequence = sequence;
            self.entries.fill(EntryTarget::EMPTY);
        }
    }

    #[inline]
    fn lookup(&mut self, incoming: u64) -> Option<u64> {
        self.refresh();
        let folded = incoming ^ (incoming >> 17);
        let index = (folded as usize) & (ENTRY_TARGET_CACHE_SIZE - 1);
        let entry = self.entries[index];
        if entry.incoming == incoming {
            return Some(entry.resolved);
        }
        None
    }

    #[inline]
    fn resolve(&mut self, incoming: u64) -> u64 {
        if let Some(resolved) = self.lookup(incoming) {
            return resolved;
        }

        let resolved = resolve_entry_target(incoming);
        let folded = incoming ^ (incoming >> 17);
        let index = (folded as usize) & (ENTRY_TARGET_CACHE_SIZE - 1);
        self.entries[index] = EntryTarget { incoming, resolved };
        resolved
    }
}

pub struct ThreadState {
    runner: Option<JitThread>,
    pub context: GuestContext,
    pub(crate) wine_syscall_resume: Option<(u64, u64)>,
    prepared: Option<PreparedExecution>,
    pending_single_step: bool,
    exceptions: ExceptionStack,
    memory_events: UnsafeCell<ThreadEvents>,
    native_exclusive: NativeExclusiveState,
    pub(crate) aot_deopt_anchors: [crate::aot_loader::AotDeoptAnchor; crate::aot_loader::AOT_DEOPT_ANCHOR_CAP],
    pub(crate) aot_deopt_depth: usize,
    /// Checkpoint v64 (Unknown #201): Per-thread deopt counter & IC-deopt handoff flag so
    /// `#cross86_aot_ic_deopt_call` detects deopts without reading global `AOT_DEOPT_HITS`
    /// and prevents `cross86_aot_ext_call_resume_bridge` from re-entering AOT after a deopt.
    pub(crate) aot_deopt_count: u64,
    pub(crate) aot_last_ic_deopted: bool,
    /// Unknown #111: preserves a `DispatchTarget` (e.g. `KiUserExceptionDispatcher`
    /// after `#DE`/`#AV` in JIT) produced inside `run_jit_call_until` while unwinding
    /// out of an AOT deopt frame so `run_until_native` dispatches it immediately
    /// instead of re-executing the faulting guest instruction.
    pub(crate) pending_dispatch_target: Option<DispatchTarget>,
    /// Checkpoint v56: Lock-free diagnostic fields sampled by `hang_watchdog` (`CROSS86_HANG_DUMP_SECS`).
    pub(crate) diag_aot_entry_va: AtomicU64,
    pub(crate) diag_last_deopt_rva: AtomicU64,
    pub(crate) diag_aot_calls: AtomicU64,
}

impl ThreadState {
    pub fn new(process: &'static process::Process) -> Self {
        let mut context = GuestContext::default();
        context_bridge::initialize_guest_state(&mut context);
        context.runtime.cpuid_table_ptr = &process.cpuid as *const CpuidTable as u64;
        context.backend.xcr0 = process.cpuid.xgetbv_xcr0();
        Self {
            // Defer callret-stack VM allocation, ReturnTargetCache heap
            // allocation, and Engine lock registration until first translated
            // entry. ThreadInit runs under Wine's loader_section before
            // suspend_doorbell is armed, so touching the shared translator heap
            // or engine locks there can stall ThreadInit until a concurrent
            // NtSuspendThread freezes the thread while holding loader_section.
            runner: None,
            context,
            wine_syscall_resume: None,
            prepared: None,
            pending_single_step: false,
            exceptions: ExceptionStack::new(),
            memory_events: UnsafeCell::new(ThreadEvents::new()),
            native_exclusive: NativeExclusiveState::default(),
            aot_deopt_anchors: [crate::aot_loader::AotDeoptAnchor::EMPTY; crate::aot_loader::AOT_DEOPT_ANCHOR_CAP],
            aot_deopt_depth: 0,
            aot_deopt_count: 0,
            aot_last_ic_deopted: false,
            pending_dispatch_target: None,
            diag_aot_entry_va: AtomicU64::new(0),
            diag_last_deopt_rva: AtomicU64::new(0),
            diag_aot_calls: AtomicU64::new(0),
        }
    }

    #[inline]
    fn ensure_runner(runner: &mut Option<JitThread>) -> &mut JitThread {
        runner.get_or_insert_with(|| {
            let _callbacks = ntdll::translator_memory_guard();
            let process = process::initialize();
            process.engine.new_thread_with_callret(
                Arm64EcThread::new(),
                crate::callret::guarded_callret_stack(),
            )
        })
    }

    pub(crate) fn native_exclusive(&mut self) -> &mut NativeExclusiveState {
        &mut self.native_exclusive
    }

    pub fn run_live(&mut self, target: u64, frame: &mut EntryFrame) -> DispatchTarget {
        let target = Self::ensure_runner(&mut self.runner).resolve_frontend_entry(target);
        context_bridge::import_entry_frame(&mut self.context, target, frame);
        let target = self.run_until_native();
        context_bridge::export_entry_frame(&self.context, frame);
        target
    }

    fn begin_live(&mut self, target: u64, frame: &mut EntryFrame) -> DispatchTarget {
        self.context.backend.native_return_cookie = 0;
        let initial = Self::ensure_runner(&mut self.runner).resolve_frontend_entry(target);
        self.finish_native_transfer(Some(initial));
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        let target = Self::ensure_runner(&mut self.runner).resolve_frontend_entry(target);
        self.context.rip = target;
        if Cross86Telemetry.is_enabled() {
            record_slow_entry(target, self.context.gpr[4]);
        }
        self.prepare_dispatch(frame)
    }

    fn begin_context(
        &mut self,
        context: &Arm64EcContext,
        frame: &mut EntryFrame,
        cpu_area: *mut CpuArea,
    ) -> DispatchTarget {
        self.pending_single_step = false;
        self.context.backend.native_return_cookie = 0;
        let preserve_x87 = self
            .wine_syscall_resume
            .take()
            .is_some_and(|(rip, rsp)| unsafe {
                context.read_u64(CONTEXT_GPRS[4]) == rsp
                    && (context.read_u64(CONTEXT_RIP) == rip
                        || context.read_u64(CONTEXT_GPRS[10]) == rip)
            });
        let resumed_guest_rip = Self::ensure_runner(&mut self.runner)
            .resolve_frontend_entry(unsafe { context.read_u64(CONTEXT_RIP) });
        self.finish_native_transfer(Some(resumed_guest_rip));
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        if !self.import_redirected_continue() {
            let full_eflags = eflags_sideband::take_continue_eflags(cpu_area);
            context_bridge::import_context_with_eflags(
                &mut self.context,
                context,
                full_eflags,
                preserve_x87,
            );
            if full_eflags.is_none() {
                self.import_exception_resume();
            }
        }
        self.context.rip =
            Self::ensure_runner(&mut self.runner).resolve_frontend_entry(self.context.rip);
        context_bridge::export_entry_frame(&self.context, frame);
        self.prepare_dispatch(frame)
    }

    fn complete_dispatch(&mut self, host_exit: u64, frame: &mut EntryFrame) -> DispatchTarget {
        let prepared = self
            .prepared
            .take()
            .unwrap_or_else(|| panic!("ARM64EC dispatcher completed without a prepared block"));
        let result = Self::ensure_runner(&mut self.runner)
            .complete_block_execution(&mut self.context, prepared, host_exit)
            .unwrap_or_else(|error| failure::engine(&self.context, &error));
        if let ControlFlow::Break(target) = self.handle_execution(result, false, false) {
            context_bridge::export_entry_frame(&self.context, frame);
            return target;
        }
        self.prepare_dispatch(frame)
    }

    fn prepare_dispatch(&mut self, frame: &mut EntryFrame) -> DispatchTarget {
        loop {
            match classify_code_target(self.context.rip) {
                CodeTarget::Arm64Ec(address) => {
                    self.context.backend.native_return_cookie = 0;
                    if let Some(area) = unsafe { current_cpu_area().as_mut() } {
                        area.in_syscall_callback = 0;
                    }
                    context_bridge::export_entry_frame(&self.context, frame);
                    return DispatchTarget::arm64ec(address);
                }
                CodeTarget::X64(address) => self.context.rip = address,
            }

            if self.pending_single_step
                || Self::ensure_runner(&mut self.runner).code_write_retry_pending()
                || self.context.rflags_system & TF != 0
            {
                let target = self.run_until_native();
                context_bridge::export_entry_frame(&self.context, frame);
                return target;
            }

            if crate::aot_loader::try_execute_aot(self) {
                continue;
            }

            let prepared = {
                let _callbacks = ntdll::translator_memory_guard();
                Self::ensure_runner(&mut self.runner).prepare_block_execution(&mut self.context)
            };
            match prepared {
                Ok(prepared) => {
                    let entry = prepared.entry_addr();
                    self.prepared = Some(prepared);
                    return DispatchTarget::translated(entry);
                }
                Err(error) => {
                    let result = Self::ensure_runner(&mut self.runner)
                        .execution_result_for_error(&mut self.context, error)
                        .unwrap_or_else(|error| failure::engine(&self.context, &error));
                    if let ControlFlow::Break(target) = self.handle_execution(result, false, false)
                    {
                        context_bridge::export_entry_frame(&self.context, frame);
                        return target;
                    }
                }
            }
        }
    }

    fn finish_native_transfer(&mut self, resumed_guest_rip: Option<u64>) {
        if self.prepared.take().is_some() {
            Self::ensure_runner(&mut self.runner)
                .complete_native_transfer(&mut self.context, resumed_guest_rip);
        }
    }

    pub fn run_context(
        &mut self,
        context: &Arm64EcContext,
        frame: &mut EntryFrame,
        cpu_area: *mut CpuArea,
    ) -> DispatchTarget {
        self.pending_single_step = false;
        self.context.backend.native_return_cookie = 0;
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        if !self.import_redirected_continue() {
            let full_eflags = eflags_sideband::take_continue_eflags(cpu_area);
            context_bridge::import_context_with_eflags(
                &mut self.context,
                context,
                full_eflags,
                false,
            );
            if full_eflags.is_none() {
                self.import_exception_resume();
            }
        }
        self.context.rip =
            Self::ensure_runner(&mut self.runner).resolve_frontend_entry(self.context.rip);
        let target = self.run_until_native();
        context_bridge::export_entry_frame(&self.context, frame);
        target
    }

    pub(crate) fn save_exception(&mut self, rip: u64, rsp: u64) {
        self.exceptions.save(&self.context, rip, rsp);
    }

    pub(crate) fn redirect_exception_continue(&mut self, context: &mut Arm64EcContext) -> bool {
        self.exceptions.redirect_continue(context)
    }

    pub(crate) fn patch_exception_context(&mut self, context: &mut Arm64EcContext) {
        self.exceptions.patch_context(context);
    }

    fn import_exception_resume(&mut self) {
        self.exceptions.import_resume(&mut self.context);
    }

    fn import_redirected_continue(&mut self) -> bool {
        self.exceptions
            .import_redirected_continue(&mut self.context)
    }

    /// Another thread can hold a guest-writable page read-only for a moment
    /// while it changes the page's SMC state. Wait for that to settle before
    /// treating the fault as the guest's.
    fn settle_write_fault(&self, fault_addr: u64) -> bool {
        for _ in 0..STALE_WRITE_FAULT_RETRIES {
            ntdll::delay(0);
            if self
                .runner
                .as_ref()
                .is_some_and(|runner| runner.handle_smc_fault(fault_addr))
                || ntdll::is_writable_memory(fault_addr)
            {
                return true;
            }
        }
        false
    }

    fn break_to_native(&self, target: u64) -> ControlFlow<DispatchTarget> {
        crate::perf_map::log_execution_break(target, &self.context);
        ControlFlow::Break(DispatchTarget::native(target))
    }

    fn deliver_single_step(&mut self) -> DispatchTarget {
        self.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, self.context.rip);
        let fault =
            SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugSingleStep, 0);
        let target = exception::prepare_guest_fault(self, fault);
        crate::perf_map::log_execution_break(target, &self.context);
        DispatchTarget::native(target)
    }

    fn finish_single_step(&mut self) -> ControlFlow<DispatchTarget> {
        if matches!(classify_code_target(self.context.rip), CodeTarget::Arm64Ec(_)) {
            // Crossing into ARM64EC while single-stepping must enter via the
            // normal EC thunk (aligned SP + valid LR) rather than delivering
            // #DB with RIP pointing at native ARM64EC code.
            self.pending_single_step = true;
            return ControlFlow::Continue(());
        }
        ControlFlow::Break(self.deliver_single_step())
    }

    /// Execute guest x86-64/ARM64EC code synchronously inside an external-call bridge
    /// until control returns cleanly to `(return_rip, expected_rsp)`.
    pub(crate) fn run_jit_call_until(&mut self, return_rip: u64, expected_rsp: u64) -> Result<(), ()> {
        if let Some(runner) = self.runner.as_mut() {
            runner.reset_transfer_caches_for_ext_call();
        }
        loop {
            if self.context.rip == return_rip && self.context.gpr[4] == expected_rsp {
                return Ok(());
            }
            if self.context.gpr[4] > expected_rsp {
                return Err(());
            }
            match classify_code_target(self.context.rip) {
                CodeTarget::Arm64Ec(ec_addr) => {
                    if crate::aot_loader::call_arm64ec_direct_from_context(
                        ec_addr,
                        &mut self.context,
                    )
                    .is_ok()
                    {
                        continue;
                    }
                    return Err(());
                }
                CodeTarget::X64(address) => self.context.rip = address,
            }

            if !self.pending_single_step
                && (self.context.rflags_system & TF) == 0
                && crate::aot_loader::try_execute_aot(self)
            {
                if self.pending_dispatch_target.is_some() {
                    return Err(());
                }
                continue;
            }
            if self.pending_dispatch_target.is_some() {
                return Err(());
            }
            let runner = Self::ensure_runner(&mut self.runner);
            let code_write_retry = runner.code_write_retry_pending();
            let trap_flag_single_step = self.context.rflags_system & TF != 0;
            let result = {
                let _callbacks = unsafe { CallbackGuard::enter() };
                if code_write_retry {
                    runner.retry_code_write(&mut self.context)
                } else if trap_flag_single_step {
                    runner.run_block_single_step(&mut self.context)
                } else {
                    runner.run_block_with_prepare(&mut self.context, |runner, context| {
                        let _callbacks = ntdll::translator_memory_guard();
                        runner.prepare_block_execution(context)
                    })
                }
                .unwrap_or_else(|error| failure::engine(&self.context, &error))
            };
            if let ControlFlow::Break(target) =
                self.handle_execution(result, code_write_retry, trap_flag_single_step)
            {
                self.pending_dispatch_target = Some(target);
                return Err(());
            }
        }
    }

    fn run_until_native(&mut self) -> DispatchTarget {
        loop {
            if let Some(target) = self.pending_dispatch_target.take() {
                return target;
            }
            match classify_code_target(self.context.rip) {
                CodeTarget::Arm64Ec(address) => {
                    self.context.backend.native_return_cookie = 0;
                    if let Some(area) = unsafe { current_cpu_area().as_mut() } {
                        area.in_syscall_callback = 0;
                    }
                    return DispatchTarget::arm64ec(address);
                }
                CodeTarget::X64(address) => self.context.rip = address,
            }

            let mut step_return_trampoline = false;
            if self.pending_single_step {
                self.pending_single_step = false;
                let x64_return_instr = crate::abi::X64ReturnInstr.load(Ordering::Acquire) as u64;
                if self.context.rip == x64_return_instr {
                    step_return_trampoline = true;
                } else {
                    return self.deliver_single_step();
                }
            }

            if !self.pending_single_step
                && (self.context.rflags_system & TF) == 0
                && crate::aot_loader::try_execute_aot(self)
            {
                if let Some(target) = self.pending_dispatch_target.take() {
                    return target;
                }
                continue;
            }
            if let Some(target) = self.pending_dispatch_target.take() {
                return target;
            }
            let runner = Self::ensure_runner(&mut self.runner);
            let code_write_retry = runner.code_write_retry_pending();
            let trap_flag_single_step =
                step_return_trampoline || self.context.rflags_system & TF != 0;
            let result = {
                let _callbacks = unsafe { CallbackGuard::enter() };
                if code_write_retry {
                    runner.retry_code_write(&mut self.context)
                } else if trap_flag_single_step {
                    runner.run_block_single_step(&mut self.context)
                } else {
                    runner.run_block_with_prepare(&mut self.context, |runner, context| {
                        let _callbacks = ntdll::translator_memory_guard();
                        runner.prepare_block_execution(context)
                    })
                }
                .unwrap_or_else(|error| failure::engine(&self.context, &error))
            };
            if let ControlFlow::Break(target) =
                self.handle_execution(result, code_write_retry, trap_flag_single_step)
            {
                return target;
            }
        }
    }

    fn handle_execution(
        &mut self,
        result: ExecutionResult,
        code_write_retry: bool,
        trap_flag_single_step: bool,
    ) -> ControlFlow<DispatchTarget> {
        if code_write_retry {
            Self::ensure_runner(&mut self.runner)
                .pending_code_write()
                .complete_instruction_retry();
        }
        let exit_tag = result.exit_record.exit_tag();
        if trap_flag_single_step
            && !matches!(
                exit_tag,
                Some(
                    ExitTag::Trap
                        | ExitTag::Syscall
                        | ExitTag::Cpuid
                        | ExitTag::Xsave
                        | ExitTag::Xrstor
                        | ExitTag::StateSave
                        | ExitTag::StateRestore
                        | ExitTag::EnvironmentCall
                        | ExitTag::IntegerDivide
                        | ExitTag::WriteFault
                )
            )
        {
            return self.finish_single_step();
        }
        match exit_tag {
            Some(
                ExitTag::Fallthrough
                | ExitTag::WindowEnd
                | ExitTag::InstructionBudget
                | ExitTag::Branch
                | ExitTag::CondBranch
                | ExitTag::Call
                | ExitTag::Ret
                | ExitTag::Indirect
                | ExitTag::StateChange
                | ExitTag::CodeChanged,
            ) => {}
            Some(ExitTag::Cpuid) => unsafe {
                cross86_cpuid_helper(&mut self.context, 0);
            },
            Some(ExitTag::IntegerDivide) => {
                let operation = IntegerDivide::decode(result.exit_record.reserved)
                    .unwrap_or_else(|| unreachable!("backend emitted a valid divide exit"));
                unsafe {
                    integer_divide(&mut self.context, result.exit_record.arg1, operation);
                }
                if self.context.runtime.fault.is_generated() {
                    self.context.rip = result.exit_record.rip;
                    self.context.runtime.exit =
                        ExitRecord::with_tag_rip(ExitTag::Trap, self.context.rip);
                    let fault = self.context.runtime.fault;
                    let target = exception::prepare_guest_fault(self, fault);
                    return self.break_to_native(target);
                }
            }
            Some(ExitTag::Trap) => {
                crate::perf_map::log_transfer_event(
                    b"trap_exit",
                    &[
                        result.host_exit_raw,
                        result.block.guest_start,
                        result.block.guest_end,
                        result.exit_record.rip,
                        self.context.rip,
                        result.exit_record.arg0,
                        result.exit_record.arg1,
                    ],
                );
                self.context.rip = result.exit_record.rip;
                let fault = result
                    .synchronous_fault
                    .unwrap_or_else(|| panic!("ARM64EC trap exit has no synchronous fault"));
                self.context.runtime.exit = result.exit_record;
                if exception::is_fast_fail(fault) {
                    exception::raise_fast_fail(&self.context);
                }
                if let Some(skip) = exception::debug_service_skip_len(fault, &self.context) {
                    self.context.rip = self.context.rip.wrapping_add(skip);
                    self.context.runtime.fault = runtime::fault::SynchronousFault::default();
                    return if trap_flag_single_step {
                        self.finish_single_step()
                    } else {
                        ControlFlow::Continue(())
                    };
                }
                let target = exception::prepare_guest_fault(self, fault);
                return self.break_to_native(target);
            }
            Some(ExitTag::Syscall) => {
                let len = u64::from(result.exit_record.reserved.max(2));
                let next_rip = result.exit_record.rip.wrapping_add(len);
                let target = {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    process_native_work();
                    if crate::syscall_fastpath::try_handle_syscall(&mut self.context, next_rip) {
                        return if trap_flag_single_step {
                            self.finish_single_step()
                        } else {
                            ControlFlow::Continue(())
                        };
                    }
                    exception::prepare_syscall(self, len)
                        .unwrap_or_else(|| panic!("ARM64EC syscall has no dispatcher frame"))
                };
                return self.break_to_native(target);
            }
            Some(ExitTag::WriteFault) => {
                let handled = {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    // Retiring a page's last block restores write access and
                    // can win the race with this fault, which is then stale.
                    Self::ensure_runner(&mut self.runner).handle_smc_fault(result.exit_record.arg0)
                        || ntdll::is_writable_memory(result.exit_record.arg0)
                        || (Self::ensure_runner(&mut self.runner)
                            .shared()
                            .smc_protect_pending(result.exit_record.arg0)
                            && self.settle_write_fault(result.exit_record.arg0))
                };
                if handled {
                    self.context.runtime.fault = runtime::fault::SynchronousFault::default();
                    return ControlFlow::Continue(());
                }
                {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    let _ = Self::ensure_runner(&mut self.runner)
                        .shared()
                        .guard_code_write_fault(result.exit_record.arg0);
                }
                // The guest record reports the faulting address from arg0.
                let mut exit = ExitRecord::with_tag_rip(ExitTag::Trap, result.exit_record.rip);
                exit.arg0 = result.exit_record.arg0;
                self.context.runtime.exit = exit;
                let fault = self.context.runtime.fault;
                let target = exception::prepare_guest_fault(self, fault);
                return self.break_to_native(target);
            }
            Some(
                tag @ (ExitTag::Xsave
                | ExitTag::Xrstor
                | ExitTag::StateSave
                | ExitTag::StateRestore),
            ) => {
                if !crate::xstate::execute(&mut self.context, result.exit_record) {
                    panic!("unsupported ARM64EC state exit: {tag:?}");
                }
                if self.context.runtime.exit.exit_tag() == Some(ExitTag::Trap) {
                    let fault = self.context.runtime.fault;
                    let target = exception::prepare_guest_fault(self, fault);
                    return self.break_to_native(target);
                }
            }
            tag => panic!("unsupported ARM64EC translated exit: {tag:?}"),
        }
        if trap_flag_single_step {
            return self.finish_single_step();
        }
        ControlFlow::Continue(())
    }
}

fn process_native_work() {
    crate::memory_events::process_cross_process_work(ntdll::process_pending_cross_process_work);
    if let Some(process) = process::get() {
        process.process_pending_invalidations();
    }
}

pub(crate) struct CallbackGuard {
    cpu_area: *mut CpuArea,
    previous: u8,
}

impl CallbackGuard {
    /// # Safety
    ///
    /// The current thread's CPU area must remain valid until this guard is
    /// dropped. The caller must be running on the thread that owns that area.
    pub(crate) unsafe fn enter() -> Self {
        let cpu_area = current_cpu_area();
        let previous = unsafe { cpu_area.as_ref().map_or(0, |area| area.in_syscall_callback) };
        if let Some(area) = unsafe { cpu_area.as_mut() } {
            area.in_syscall_callback = 1;
        }
        Self { cpu_area, previous }
    }
}

impl Drop for CallbackGuard {
    fn drop(&mut self) {
        if let Some(area) = unsafe { self.cpu_area.as_mut() } {
            area.in_syscall_callback = self.previous;
        }
    }
}

/// # Safety
///
/// `cpu_area` must refer to the current thread's live CPU area. `ThreadInit`
/// must have installed its thread-state slot, and the caller must hold the
/// only mutable access to that state for the returned lifetime.
pub unsafe fn from_cpu_area<'a>(cpu_area: *mut CpuArea) -> Option<&'a mut ThreadState> {
    let cpu_area = unsafe { cpu_area.as_mut()? };
    unsafe {
        cpu_area.emulator_data[EMULATOR_DATA_THREAD_STATE]
            .cast::<ThreadState>()
            .as_mut()
    }
}

/// # Safety
///
/// `cpu_area` must satisfy the same lifetime and initialization rules as
/// [`from_cpu_area`]. The caller must serialize mutable access to its event
/// storage with all other users of the owning thread state.
pub(crate) unsafe fn events_from_cpu_area<'a>(
    cpu_area: *mut CpuArea,
) -> Option<&'a mut ThreadEvents> {
    let cpu_area = unsafe { cpu_area.as_ref()? };
    let state = cpu_area.emulator_data[EMULATOR_DATA_THREAD_STATE].cast::<ThreadState>();
    if state.is_null() {
        return None;
    }
    unsafe { (*state).memory_events.get().as_mut() }
}

/// # Safety
///
/// `frame` and `cpu_area` must be live structures owned by the current ARM64EC
/// thread. Their mutable contents must not be accessed concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_live(
    target: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.run_live(target, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_begin(
    target: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.begin_live(target, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_complete(
    host_exit: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.complete_dispatch(host_exit, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_context(
    context: *const Arm64EcContext,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let context = unsafe { context.as_ref() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null context"));
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.run_context(context, frame, cpu_area)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_context_begin(
    context: *const Arm64EcContext,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let context = unsafe { context.as_ref() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null context"));
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.begin_context(context, frame, cpu_area)
}

/// Counts an entry from native code that missed the native-return fast paths
/// and classifies its target: a return site follows an x64 call instruction
/// (a native call returned without its cookie), anything else is taken as a
/// function entry (a callback). Every 4096th entry is also written to the
/// transfer log with the guest stack top.
fn record_slow_entry(target: u64, rsp: u64) {
    let telemetry = &Cross86Telemetry;
    let count = telemetry
        .dispatch_slow_entries
        .fetch_add(1, Ordering::Relaxed);
    let return_site = target >= 6 && {
        let mut bytes = [0_u8; 6];
        crate::memory::read_process_memory(target - 6, &mut bytes).is_ok()
            && follows_call(&bytes)
    };
    if return_site {
        telemetry
            .dispatch_slow_return_sites
            .fetch_add(1, Ordering::Relaxed);
    } else {
        telemetry
            .dispatch_slow_function_entries
            .fetch_add(1, Ordering::Relaxed);
    }
    if count % 4096 == 0 {
        let mut stack_bytes = [0_u8; 8];
        let stack_top = if crate::memory::read_process_memory(rsp, &mut stack_bytes).is_ok() {
            u64::from_le_bytes(stack_bytes)
        } else {
            0
        };
        crate::perf_map::log_transfer_event(
            b"slow_entry",
            &[target, stack_top, u64::from(return_site)],
        );
    }
}

/// Whether the six bytes before an address end with a common x64 call:
/// `call rel32`, `call [rip+disp32]`, `call [reg+disp32]`, `call [reg+disp8]`,
/// `call reg` (with or without REX.B) or `call [reg]`.
fn follows_call(bytes: &[u8; 6]) -> bool {
    bytes[1] == 0xe8
        || (bytes[0] == 0xff && (bytes[1] == 0x15 || (0x90..=0x97).contains(&bytes[1])))
        || (bytes[3] == 0xff && (0x50..=0x57).contains(&bytes[4]))
        || (bytes[4] == 0xff
            && ((0xd0..=0xd7).contains(&bytes[5]) || (0x10..=0x17).contains(&bytes[5])))
}

/// # Safety
///
/// `storage` must point to writable, properly aligned, uninitialized storage
/// for one [`ThreadState`] whose lifetime is managed by the caller via
/// [`drop_in_place_raw`].
pub unsafe fn init_in_place(
    storage: *mut c_void,
    process: &'static process::Process,
) -> *mut c_void {
    let state = storage.cast::<ThreadState>();
    unsafe {
        state.write(ThreadState::new(process));
    }
    storage
}

/// # Safety
///
/// `state` must be null or point to a [`ThreadState`] previously initialized
/// by [`init_in_place`] that is no longer referenced by any thread.
pub unsafe fn drop_in_place_raw(state: *mut c_void) {
    if !state.is_null() {
        unsafe {
            core::ptr::drop_in_place(state.cast::<ThreadState>());
        }
    }
}

pub unsafe fn log_exit_context(state: *mut c_void, thread_id: usize) {
    if let Some(state) = unsafe { state.cast::<ThreadState>().as_ref() } {
        crate::perf_map::log_thread_exit(thread_id, &state.context);
    }
}
