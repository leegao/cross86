use crate::backend::{
    Backend, CompileRequest, Frontend, FrontendThread, GuestMode, TranslationContext,
};
use crate::block::{
    BlockBudget, CompiledBlock, ExitRecord, ExitTag, decode_host_exit, encode_host_exit,
};
use crate::cache::CacheKey;
use crate::context::GuestContext;
use crate::engine::link::{jit_miss_resolve, jit_miss_restore};
use crate::engine::{
    BlockOrigin, Engine, EngineError, EngineThread, ExecutionResult, PreparedExecution,
    ResolveStrategy, ResolvedBlock,
};
use crate::fault::{ExecutionFault, SynchronousFault};
use crate::helpers::{HelperPair128, HelperTable};
use crate::smc::PendingCodeWrite;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum InstructionLifetime {
    Cached,
    Ephemeral,
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
core::arch::global_asm!(
    ".global cross86_run_host_block",
    ".type cross86_run_host_block, %function",
    "cross86_run_host_block:",
    "stp x19, x20, [sp, #-224]!",
    "stp x21, x22, [sp, #16]",
    "stp x23, x24, [sp, #32]",
    "stp x25, x26, [sp, #48]",
    "stp x27, x28, [sp, #64]",
    "stp x29, x30, [sp, #80]",
    "stp q8, q9, [sp, #96]",
    "stp q10, q11, [sp, #128]",
    "stp q12, q13, [sp, #160]",
    "stp q14, q15, [sp, #192]",
    "mov x16, x0",
    "mov x0, x1",
    "blr x16",
    "ldp q14, q15, [sp, #192]",
    "ldp q12, q13, [sp, #160]",
    "ldp q10, q11, [sp, #128]",
    "ldp q8, q9, [sp, #96]",
    "ldp x29, x30, [sp, #80]",
    "ldp x27, x28, [sp, #64]",
    "ldp x25, x26, [sp, #48]",
    "ldp x23, x24, [sp, #32]",
    "ldp x21, x22, [sp, #16]",
    "ldp x19, x20, [sp], #224",
    "ret",
    ".size cross86_run_host_block, .-cross86_run_host_block",
);

#[cfg(any(
    all(target_arch = "aarch64", target_os = "linux"),
    target_arch = "arm64ec"
))]
unsafe extern "C" {
    fn cross86_run_host_block(entry: usize, context: *mut GuestContext) -> u64;
}

unsafe extern "C" fn jit_load_segment_limit<B, F, T>(context: u64, selector: u64) -> HelperPair128
where
    T: FrontendThread,
{
    let thread = unsafe {
        // SAFETY: `prepare_guest_context` installs this EngineThread pointer
        // immediately before entering generated code.
        &*(context as *const EngineThread<'_, B, F, T>)
    };
    let selector = selector as u16;
    match thread
        .frontend_thread
        .segment_descriptor(selector)
        .and_then(|descriptor| descriptor.limit(selector, 3))
    {
        Some(limit) => HelperPair128 {
            lo: u64::from(limit),
            hi: 1,
        },
        None => HelperPair128 { lo: 0, hi: 0 },
    }
}

impl<'a, B, F, T> EngineThread<'a, B, F, T> {
    #[must_use]
    #[inline]
    pub fn resolve_frontend_entry(&mut self, guest_rip: u64) -> u64
    where
        T: FrontendThread,
    {
        self.frontend_thread.resolve_entry_target(guest_rip)
    }

    #[must_use]
    #[inline]
    pub(super) fn guest_mode_for_context(&self, guest_context: &GuestContext) -> GuestMode
    where
        T: FrontendThread,
    {
        self.frontend_thread
            .guest_mode_for_context(guest_context, self.engine.config.domain.guest_mode)
    }

    #[inline]
    pub(super) fn can_link_transfer(
        &self,
        guest_context: &GuestContext,
        target_mode: GuestMode,
    ) -> bool
    where
        B: Backend,
        T: FrontendThread,
    {
        self.engine.config.block_link_enabled
            && self.engine.backend.runtime_linking_enabled()
            && self.frontend_thread.can_link_transfer(
                guest_context,
                self.engine.config.domain.guest_mode,
                target_mode,
            )
    }

    #[cfg(test)]
    pub(super) fn resolve_block(
        &mut self,
        request: CompileRequest,
    ) -> Result<BlockOrigin, EngineError<B::Error>>
    where
        B: Backend,
        F: Frontend,
    {
        self.resolve_block_in(request, TranslationContext::BASELINE)
            .map(|resolved| resolved.origin)
    }

    fn resolve_block_in(
        &mut self,
        request: CompileRequest,
        context: TranslationContext,
    ) -> Result<ResolvedBlock, EngineError<B::Error>>
    where
        B: Backend,
        F: Frontend,
    {
        let guest_mode = self.engine.effective_guest_mode(request);
        let key = CacheKey {
            guest_rip: request.guest_rip,
            domain: self.engine.domain_for_context(guest_mode, context),
        };
        let budget = self.engine.config.block_budget;
        self.engine.resolve_block_for_budget(
            request,
            key,
            context,
            budget,
            ResolveStrategy::ExactResume,
        )
    }

    #[cfg(test)]
    pub(super) fn resolve_direct_link_target(
        &mut self,
        guest_rip: u64,
        guest_mode: GuestMode,
        budget: BlockBudget,
    ) -> Option<CompiledBlock>
    where
        B: Backend,
        F: Frontend,
    {
        self.resolve_direct_link_target_in(
            guest_rip,
            guest_mode,
            TranslationContext::BASELINE,
            budget,
        )
        .ok()
        .flatten()
    }

    pub(super) fn resolve_direct_link_target_in(
        &mut self,
        guest_rip: u64,
        guest_mode: GuestMode,
        context: TranslationContext,
        budget: BlockBudget,
    ) -> Result<Option<CompiledBlock>, EngineError<B::Error>>
    where
        B: Backend,
        F: Frontend,
    {
        let key = CacheKey {
            guest_rip,
            domain: self.engine.domain_for_context(guest_mode, context),
        };
        let (entry, direct) = self.engine.cache.lookup_with_direct_link_target(key);
        if let Some(entry) = direct {
            return Ok(Some(entry.block));
        }
        if entry.is_some() {
            // This guest RIP already has an exact cache-only entry. Recompiling
            // cannot make an indirect trampoline linkable; its primary access
            // policy is determined by the translated control flow. Let the
            // caller resume through the dispatcher instead.
            return Ok(None);
        }

        self.engine
            .resolve_block_for_budget(
                CompileRequest::new(guest_rip).with_guest_mode(guest_mode),
                key,
                context,
                budget,
                ResolveStrategy::DirectLinkTarget,
            )
            .map(ResolvedBlock::into_block)
            .map(|block| block.is_direct_link_target().then_some(block))
    }

    #[must_use]
    #[inline]
    pub const fn shared(&self) -> &'a Engine<B, F> {
        self.engine
    }

    #[must_use]
    #[inline]
    pub const fn frontend_thread(&self) -> &T {
        &self.frontend_thread
    }

    #[inline]
    pub fn frontend_thread_mut(&mut self) -> &mut T {
        &mut self.frontend_thread
    }

    #[must_use]
    #[inline]
    pub const fn pending_code_write(&self) -> &PendingCodeWrite {
        &self.pending_code_write
    }

    #[must_use]
    #[inline]
    pub fn code_write_retry_pending(&self) -> bool {
        self.pending_code_write.requires_instruction_retry()
    }

    /// Resolve a translated write fault after leaving signal context.
    ///
    /// Cache mutation, page protection changes, and retry publication can all
    /// take locks or allocate, so they deliberately happen in the ordinary
    /// execution loop rather than the host signal handler.
    pub fn handle_smc_fault(&self, fault_addr: u64) -> bool
    where
        B: Backend,
        F: Frontend,
    {
        let Some(_result) = self.engine.handle_smc_fault(fault_addr) else {
            return false;
        };
        self.pending_code_write.request_instruction_retry();
        true
    }
}

impl<'a, B, F, T> EngineThread<'a, B, F, T>
where
    B: Backend,
    F: Frontend,
    T: FrontendThread,
{
    #[inline]
    fn reset_callret_stack(&mut self) {
        self.callret_stack_ptr = self.callret_stack.initial_pointer();
    }

    #[inline]
    fn capture_live_callret_stack_after_host_exit(&mut self, guest_context: &mut GuestContext) {
        let ptr = guest_context.runtime.callret_stack_ptr;
        self.callret_stack_ptr = self.callret_stack.sanitize_pointer(ptr);
        guest_context.runtime.callret_stack_ptr = self.callret_stack_ptr;
    }

    #[inline]
    pub(super) fn publish_fast_transfer_cache(&self, guest_context: &mut GuestContext) {
        let runtime = &mut guest_context.runtime;
        runtime.ret_cache_ptr = self.ret_cache.as_ptr() as u64;
        runtime.ret_cache_mask = self.ret_cache.scaled_mask();
    }

    #[inline]
    pub(super) fn prepare_guest_context(&mut self, guest_context: &mut GuestContext) {
        self.engine
            .backend
            .prepare_guest_context(guest_context, self.engine.shared_code_entry);
        let guest_mode = self.guest_mode_for_context(guest_context);
        self.frontend_thread
            .prepare_guest_context_for_mode(guest_context, guest_mode);
        self.publish_fast_transfer_cache(guest_context);
        self.callret_stack
            .publish_runtime(&mut guest_context.runtime, self.callret_stack_ptr);
        guest_context.runtime.helper_table_ptr = &self.engine.helpers as *const HelperTable as u64;
        guest_context.runtime.jit_runtime_context = (self as *mut Self).cast::<()>() as u64;
        guest_context.runtime.jit_miss_resolver_fn =
            jit_miss_resolve::<B, F, T> as *const () as usize as u64;
        guest_context.runtime.scratch.segment_limit_fn =
            jit_load_segment_limit::<B, F, T> as *const () as usize as u64;
    }

    #[inline]
    pub(super) fn update_fast_cache_entry(&self, block: CompiledBlock) -> bool {
        if !block.cache_entry_valid || !block.contains_host_offset(block.cache_entry_offset) {
            return false;
        }
        let addr = block.cache_entry_addr();
        // L1 stores aligned host pointers plus low-bit transfer metadata.
        // Check the base address before adding tag bits.
        if addr & 3 != 0 {
            return false;
        }
        self.ret_cache.update(block.guest_start, addr);
        true
    }

    #[inline]
    fn clear_fast_transfer_caches(&mut self) {
        self.ret_cache.clear();
    }

    /// Reset fast return-transfer caches (`ret_cache` and call/ret prediction stack)
    /// when crossing into a bounded synchronous JIT call (e.g. `run_jit_call_until`).
    /// Prevents a stale `ret_cache` entry or `callret_stack` prediction from chaining
    /// straight past the caller's `return_rip` into an AOT frame.
    #[inline]
    pub fn reset_transfer_caches_for_ext_call(&mut self) {
        self.ret_cache.clear();
        self.reset_callret_stack();
    }

    #[inline]
    pub(super) fn refresh_translation_context(
        &mut self,
        guest_context: &GuestContext,
    ) -> TranslationContext {
        let context = self.engine.backend.context(guest_context);
        if context != self.translation_context {
            self.clear_fast_transfer_caches();
            self.reset_callret_stack();
            self.translation_context = context;
        }
        context
    }

    /// Execute exactly one guest instruction without block linking.
    ///
    /// Used when TF=1 or a debugger requests an instruction boundary. Exact
    /// instruction translations are cached in a separate execution extent and
    /// share normal code-range invalidation.
    pub fn run_block_single_step(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        self.run_instruction(guest_context, InstructionLifetime::Cached)
    }

    /// Retry the instruction displaced by an SMC write fault. The source page
    /// is intentionally still writable, so this translation must not enter
    /// any reusable cache.
    pub fn retry_code_write(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        self.run_instruction(guest_context, InstructionLifetime::Ephemeral)
    }

    fn run_instruction(
        &mut self,
        guest_context: &mut GuestContext,
        lifetime: InstructionLifetime,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        let guest_mode = self.guest_mode_for_context(guest_context);
        let context = self.refresh_translation_context(guest_context);
        let request = CompileRequest::new(guest_context.rip).with_guest_mode(guest_mode);

        self.prepare_guest_context(guest_context);
        // Instruction-extent blocks are never linked, but RET lowering still
        // probes these tables before falling back to a slow transfer.
        let saved_runtime_context = guest_context.runtime.jit_runtime_context;
        let saved_resolver_fn = guest_context.runtime.jit_miss_resolver_fn;
        guest_context.runtime.jit_miss_resolver_fn =
            jit_miss_restore::<B, F, T> as *const () as usize as u64;

        let block_origin = match match lifetime {
            InstructionLifetime::Cached => self.engine.resolve_instruction(request, context),
            InstructionLifetime::Ephemeral => {
                self.engine.compile_ephemeral_instruction(request, context)
            }
        } {
            Ok(block_origin) => block_origin,
            Err(error) => {
                guest_context.runtime.jit_runtime_context = saved_runtime_context;
                guest_context.runtime.jit_miss_resolver_fn = saved_resolver_fn;
                return compile_error_result(&self.engine.backend, guest_context, error);
            }
        };
        let block = block_origin.into_block();
        let result =
            finish_block_execution(guest_context, block_origin, block, &self.engine.frontend);
        guest_context.runtime.jit_runtime_context = saved_runtime_context;
        guest_context.runtime.jit_miss_resolver_fn = saved_resolver_fn;
        self.capture_live_callret_stack_after_host_exit(guest_context);
        result
    }

    pub fn prepare_block_execution(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<PreparedExecution, EngineError<B::Error>> {
        debug_assert!(!self.pending_code_write.requires_instruction_retry());

        let guest_mode = self.guest_mode_for_context(guest_context);
        let context = self.refresh_translation_context(guest_context);
        let request = CompileRequest::new(guest_context.rip).with_guest_mode(guest_mode);
        let engine = self.engine;
        let key = CacheKey {
            guest_rip: request.guest_rip,
            domain: engine.domain_for_context(guest_mode, context),
        };
        let can_link = self.can_link_transfer(guest_context, guest_mode);
        loop {
            let resolved = self.resolve_block_in(request, context)?;
            let block_origin = resolved.origin;
            let block = block_origin.into_block();
            let _cache_read = engine.cache.read_guard();
            if !engine.cache.stamp_is_current(key, resolved.stamp) {
                continue;
            }

            if can_link {
                let _ = self.update_fast_cache_entry(block);
                if !engine.cache.stamp_is_current(key, resolved.stamp) {
                    self.ret_cache.invalidate(block.guest_start);
                    continue;
                }
            } else {
                self.clear_fast_transfer_caches();
            }

            self.prepare_guest_context(guest_context);
            guest_context.runtime.exit = ExitRecord::default();
            guest_context.runtime.fault = SynchronousFault::default();
            self.frontend_thread.enter_translated_code();
            return Ok(PreparedExecution {
                block_origin,
                block,
            });
        }
    }

    pub fn complete_block_execution(
        &mut self,
        guest_context: &mut GuestContext,
        prepared: PreparedExecution,
        host_exit_raw: u64,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        self.frontend_thread.leave_translated_code();
        let result = decode_execution_result(
            guest_context,
            prepared.block_origin,
            prepared.block,
            &self.engine.frontend,
            host_exit_raw,
        )?;
        self.capture_live_callret_stack_after_host_exit(guest_context);
        if result.exit_record.exit_tag() == Some(ExitTag::CodeChanged) {
            let guest_rip = result.exit_record.rip;
            if !self.engine.handle_code_mismatch(guest_rip) {
                return Err(EngineError::UntrackedCodeChange { guest_rip });
            }
        }
        Ok(result)
    }

    pub fn complete_native_transfer(
        &mut self,
        guest_context: &mut GuestContext,
        resumed_guest_rip: Option<u64>,
    ) {
        self.frontend_thread.leave_translated_code();
        self.capture_live_callret_stack_after_host_exit(guest_context);
        if let Some(rip) = resumed_guest_rip {
            if let Some(next) = self.callret_stack.pop_matching(self.callret_stack_ptr, rip) {
                self.callret_stack_ptr = next;
            } else {
                // A native callback or non-local transfer abandoned the speculative
                // return chain. Retaining it lets stale entries consume the finite
                // heap-backed stack until overflow recovery discards the chain.
                self.reset_callret_stack();
            }
            guest_context.runtime.callret_stack_ptr = self.callret_stack_ptr;
        }
    }

    pub fn run_block(
        &mut self,
        guest_context: &mut GuestContext,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        self.run_block_with_prepare(guest_context, |thread, context| {
            thread.prepare_block_execution(context)
        })
    }

    pub fn run_block_with_prepare(
        &mut self,
        guest_context: &mut GuestContext,
        mut prepare: impl FnMut(
            &mut Self,
            &mut GuestContext,
        ) -> Result<PreparedExecution, EngineError<B::Error>>,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        loop {
            let prepared = match prepare(self, guest_context) {
                Ok(prepared) => prepared,
                Err(error) => {
                    return self.execution_result_for_error(guest_context, error);
                }
            };
            let host_exit_raw = if self.frontend_thread.interrupt_pending() {
                guest_context.runtime.exit =
                    ExitRecord::with_tag_rip(ExitTag::InstructionBudget, guest_context.rip);
                encode_host_exit()
            } else {
                run_host_block_entry(prepared.block, guest_context)
            };
            let result = self.complete_block_execution(guest_context, prepared, host_exit_raw)?;
            if result.exit_record.exit_tag() != Some(ExitTag::CodeChanged) {
                return Ok(result);
            }
        }
    }

    /// Convert a recoverable preparation failure into the corresponding guest fault.
    ///
    /// Frontends that dispatch prepared blocks themselves must use this path instead of
    /// treating every preparation failure as an internal translator error.
    pub fn execution_result_for_error(
        &self,
        guest_context: &mut GuestContext,
        error: EngineError<B::Error>,
    ) -> Result<ExecutionResult, EngineError<B::Error>> {
        compile_error_result(&self.engine.backend, guest_context, error)
    }
}

fn compile_error_result<B>(
    backend: &B,
    guest_context: &mut GuestContext,
    error: EngineError<B::Error>,
) -> Result<ExecutionResult, EngineError<B::Error>>
where
    B: Backend,
{
    let EngineError::Backend(error) = error else {
        return Err(error);
    };
    let Some(fault) = backend.execution_fault(&error) else {
        return Err(EngineError::Backend(error));
    };
    Ok(execution_fault_result(guest_context, fault))
}

fn execution_fault_result(
    guest_context: &mut GuestContext,
    fault: ExecutionFault,
) -> ExecutionResult {
    let exit_record = publish_execution_fault(guest_context, fault);

    let block = CompiledBlock {
        guest_start: fault.rip,
        guest_end: fault.rip.saturating_add(1),
        ..CompiledBlock::default()
    };
    ExecutionResult {
        block_origin: BlockOrigin::Compiled(block),
        block,
        host_exit_raw: encode_host_exit(),
        exit_record,
        synchronous_fault: Some(fault.exception),
    }
}

pub(super) fn publish_execution_fault(
    guest_context: &mut GuestContext,
    fault: ExecutionFault,
) -> ExitRecord {
    let mut exit_record = ExitRecord::with_tag_rip(ExitTag::Trap, fault.rip);
    exit_record.arg0 = fault.address;
    guest_context.rip = fault.rip;
    guest_context.runtime.exit = exit_record;
    guest_context.runtime.fault = fault.exception;
    exit_record
}

#[inline]
fn finish_block_execution<E>(
    guest_context: &mut GuestContext,
    block_origin: BlockOrigin,
    block: CompiledBlock,
    frontend: &dyn Frontend,
) -> Result<ExecutionResult, EngineError<E>> {
    guest_context.runtime.exit = ExitRecord::default();
    guest_context.runtime.fault = SynchronousFault::default();
    let host_exit_raw = run_host_block_entry(block, guest_context);
    decode_execution_result(guest_context, block_origin, block, frontend, host_exit_raw)
}

#[inline]
fn decode_execution_result<E>(
    guest_context: &mut GuestContext,
    block_origin: BlockOrigin,
    block: CompiledBlock,
    frontend: &dyn Frontend,
    host_exit_raw: u64,
) -> Result<ExecutionResult, EngineError<E>> {
    if !decode_host_exit(host_exit_raw) {
        return Err(EngineError::HostExitProtocolViolation { raw: host_exit_raw });
    }

    let raw_exit_record = guest_context.runtime.exit;
    if !raw_exit_record.is_valid() {
        let mut code = [0_u8; 32];
        let requested_len = usize::try_from(block.guest_len())
            .unwrap_or(usize::MAX)
            .min(code.len());
        let code_len = if frontend
            .read_code(block.guest_start, &mut code[..requested_len])
            .is_ok()
        {
            requested_len as u8
        } else {
            0
        };
        return Err(EngineError::MissingExitRecord {
            guest_start: block.guest_start,
            guest_end: block.guest_end,
            entry: block.entry_addr(),
            context_rip: guest_context.rip,
            host_exit_raw,
            record: raw_exit_record,
            code,
            code_len,
        });
    }
    let exit_record = core::mem::take(&mut guest_context.runtime.exit);
    let Some(exit_tag) = exit_record.exit_tag() else {
        return Err(EngineError::InvalidExitTag {
            raw: exit_record.tag,
        });
    };
    guest_context.rip = if exit_record.next_rip_in_arg0() {
        exit_record.arg0
    } else {
        exit_record.rip
    };
    let synchronous_fault = (exit_tag == ExitTag::Trap)
        .then(|| take_synchronous_fault(guest_context).ok_or(EngineError::MissingSynchronousFault))
        .transpose()?;
    Ok(ExecutionResult {
        block_origin,
        block,
        host_exit_raw,
        exit_record,
        synchronous_fault,
    })
}

#[inline]
fn take_synchronous_fault(guest_context: &mut GuestContext) -> Option<SynchronousFault> {
    let fault = core::mem::take(&mut guest_context.runtime.fault);
    fault.is_generated().then_some(fault)
}

#[inline]
fn run_host_block_entry(block: CompiledBlock, guest_context: &mut GuestContext) -> u64 {
    let entry_addr = block.entry_addr() as usize;
    #[cfg(any(
        all(target_arch = "aarch64", target_os = "linux"),
        target_arch = "arm64ec"
    ))]
    {
        unsafe {
            // SAFETY: the assembly gateway owns the non-C translated-code
            // register boundary and receives a published executable entry.
            cross86_run_host_block(entry_addr, guest_context as *mut GuestContext)
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_os = "linux"),
        target_arch = "arm64ec"
    )))]
    {
        type HostBlockEntry = unsafe extern "C" fn(*mut GuestContext) -> u64;
        let entry = unsafe {
            // SAFETY: non-AArch64 builds only exercise mock native entries.
            core::mem::transmute::<usize, HostBlockEntry>(entry_addr)
        };
        unsafe { entry(guest_context as *mut GuestContext) }
    }
}
