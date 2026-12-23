use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use backend_aarch64::cpuid::CpuidTable;
use backend_aarch64::{
    Aarch64Backend, HostFeatures, SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions,
    TscClock,
};
use runtime::code::{BlockBudget, CodeHeap, CodeHeapConfig};
use runtime::compile::TranslationContext;
use runtime::frontend::GuestMode;
use runtime::{Engine, EngineConfig};
use spin::{Mutex, Once};
use translator_config::{
    FrontendCapabilities, ProcessConfig, ProgramArch, ProgramFrontend, ResolvedProcessConfig,
};
use windows_aarch64::config::{self as config_file, WindowsResolveRequest};

use crate::cpu::{ProcessorInfo, host_features};
use crate::deferred_invalidation::{
    InvalidationKind, MetadataUpdateKind, PendingInvalidationAction, PendingInvalidations,
};
use crate::memory::Arm64EcFrontend;
use crate::{failure, ntdll};

const ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES: usize = 4 * 1024 * 1024;
const ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES: usize = 64 * 1024 * 1024;
const ARM64EC_WINE_BLOCK_BUDGET: BlockBudget = BlockBudget {
    instruction_limit: 256,
    block_limit: 64,
};

pub type Backend = Arc<Aarch64Backend>;
pub type ProcessEngine = Engine<Backend, Arm64EcFrontend>;

pub struct Process {
    pub backend: Backend,
    pub engine: ProcessEngine,
    artifact_cache:
        Option<code_cache_client::ClientArtifactCache<crate::cache_service::NamedPipeConnector>>,
    pub cpuid: CpuidTable,
    pub processor_info: ProcessorInfo,
    pub exception_dispatcher: usize,
    pub telemetry_enabled: bool,
    /// Translated code omits ordering barriers and relies on hardware TSO.
    /// Darwin enables TSO per thread, so every guest thread must enable it.
    pub hardware_tso: bool,
    continue_handler: AtomicUsize,
    pending_invalidations: PendingInvalidations,
    terminating: AtomicBool,
    threads: Mutex<Vec<ThreadRecord>>,
}

#[derive(Copy, Clone)]
struct ThreadRecord {
    id: usize,
    state: usize,
}

pub enum ThreadRemoval {
    Missing,
    Removed,
    StateMismatch,
}

static PROCESS: Once<Process> = Once::new();

pub fn initialize() -> &'static Process {
    PROCESS.call_once(|| {
        let platform = ntdll::code_heap_platform();
        let is_wine = ntdll::uses_wine_synchronous_notifications();
        let mut features = host_features(is_wine);
        crate::sha256::set_hardware_sha2(features.contains(HostFeatures::SHA));
        let resolved =
            resolve_process_config(is_wine).unwrap_or_else(|error| failure::configuration(&error));
        let config = resolved.config;
        let mut options = config.translation;
        if options.use_hardware_tso {
            features |= HostFeatures::HARDWARE_TSO;
        } else {
            features.remove(HostFeatures::HARDWARE_TSO);
        }
        if options.use_hardware_apflg && options.use_hardware_tso {
            if let Some(probe) = ntdll::probe_apple_apflg() {
                if probe.active != 0 && probe.gates_passed == 0x0f && probe.pf_bit_is_even != 0 {
                    features |=
                        HostFeatures::APPLE_APFLG | HostFeatures::FLAGM | HostFeatures::FLAGM2;
                    let msg = alloc::format!(
                        "ARM64EC Apple APFLG active: gates={:#x} pf_even={} g1=({:#x},{:#x},{:#x}) g4=({:#x},{:#x})",
                        probe.gates_passed,
                        probe.pf_bit_is_even,
                        probe.gate1_a,
                        probe.gate1_b,
                        probe.gate1_c,
                        probe.gate4_handler,
                        probe.gate4_after,
                    );
                    ntdll::debug_print(&msg);
                } else {
                    features.remove(HostFeatures::APPLE_APFLG);
                    options = options.with_hardware_apflg_enabled(false);
                    let msg = alloc::format!(
                        "ARM64EC Apple APFLG inactive: gates={:#x} pf_even={} g1=({:#x},{:#x},{:#x}) g4=({:#x},{:#x})",
                        probe.gates_passed,
                        probe.pf_bit_is_even,
                        probe.gate1_a,
                        probe.gate1_b,
                        probe.gate1_c,
                        probe.gate4_handler,
                        probe.gate4_after,
                    );
                    ntdll::debug_print(&msg);
                }
            } else if !features.contains(
                HostFeatures::APPLE_APFLG | HostFeatures::FLAGM | HostFeatures::FLAGM2,
            ) {
                features.remove(HostFeatures::APPLE_APFLG);
                options = options.with_hardware_apflg_enabled(false);
            }
        } else {
            features.remove(HostFeatures::APPLE_APFLG);
            options = options.with_hardware_apflg_enabled(false);
        }
        if is_wine && !options.use_hardware_tso {
            ntdll::set_unix_env_if_unset(c"tu_override_uncached_as_cache_coherent", c"true");
        }
        let perf_map = config.diagnostics.perf_map;
        let transfer_log = config.diagnostics.transfer_log;
        let mut backend = Aarch64Backend::new(features, options, platform);
        if (perf_map || transfer_log)
            && let Some(observer) = crate::perf_map::initialize(perf_map, transfer_log)
        {
            backend = backend.with_compile_observer(observer);
        }
        let backend = Arc::new(backend);
        let artifact_cache = config
            .shared_code_cache
            .then(|| backend.cache_namespace(GuestMode::X86_64, TranslationContext::BASELINE))
            .flatten()
            .and_then(|_| crate::cache_service::connect(Arc::clone(&backend)));
        let code_heap = CodeHeap::new(config.code_heap, platform);
        let mut engine = Engine::new(
            Arc::clone(&backend),
            Arm64EcFrontend,
            config.engine,
            code_heap,
        );
        if let Some(cache) = &artifact_cache {
            engine = engine.with_artifact_cache(Arc::new(cache.clone()));
        }
        let cpuid = CpuidTable::new_with_overrides(features, config.guest_features, 1, options.tsc);
        let processor_info = ProcessorInfo::from_cpuid(&cpuid);
        let exception_dispatcher =
            crate::call_checker::native_ntdll_export(b"KiUserExceptionDispatcher").unwrap_or(0);
        let continue_handler = crate::exception::install_continue_handler();
        Process {
            backend,
            engine,
            artifact_cache,
            cpuid,
            processor_info,
            exception_dispatcher,
            telemetry_enabled: config.diagnostics.telemetry,
            hardware_tso: options.use_hardware_tso,
            continue_handler: AtomicUsize::new(continue_handler),
            pending_invalidations: PendingInvalidations::new_process(),
            terminating: AtomicBool::new(false),
            threads: Mutex::new(Vec::with_capacity(256)),
        }
    })
}

pub fn get() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    pub(crate) fn defer_code_invalidation(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::Code);
    }

    pub(crate) fn defer_code_invalidation_reusable(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::ReusableCode);
    }

    pub(crate) fn defer_code_invalidation_reusable_preserving_images(&self, start: u64, end: u64) {
        self.pending_invalidations.record_range(
            start,
            end,
            InvalidationKind::ReusableCodePreservingImages,
        );
    }

    pub(crate) fn defer_engine_invalidation(&self, start: u64, end: u64) {
        self.pending_invalidations
            .record_range(start, end, InvalidationKind::Engine);
    }

    pub(crate) fn defer_all_invalidation(&self) {
        self.pending_invalidations.record_all();
    }

    pub(crate) fn defer_metadata_update(&self, start: u64, end: u64, kind: MetadataUpdateKind) {
        self.pending_invalidations.record_metadata(start, end, kind);
    }

    pub(crate) fn defer_all_metadata_updates(&self, kind: MetadataUpdateKind) {
        self.pending_invalidations.record_all_metadata(kind);
    }

    #[inline]
    pub(crate) fn has_pending_invalidations(&self) -> bool {
        self.pending_invalidations.needs_drain()
    }

    pub(crate) fn process_pending_invalidations(&self) {
        self.pending_invalidations.drain(|action| match action {
            PendingInvalidationAction::All => {
                crate::memory::invalidate_code_range_cache(None);
                self.engine.invalidate_all();
            }
            PendingInvalidationAction::Ranges(ranges) => {
                for range in ranges {
                    if range.kind.invalidates_frontend_cache() {
                        if range.kind.invalidates_image_identity() {
                            crate::memory::invalidate_code_range_cache(Some((
                                range.start,
                                range.end,
                            )));
                        } else {
                            crate::memory::invalidate_code_range_cache_preserving_images(Some((
                                range.start,
                                range.end,
                            )));
                        }
                    }
                    if range.kind.reusable() {
                        self.engine
                            .invalidate_guest_range_reusable(range.start, range.end);
                    } else {
                        self.engine.invalidate_guest_range(range.start, range.end);
                    }
                }
            }
            PendingInvalidationAction::MetadataAll(kind) => {
                self.apply_metadata_update(kind, None);
            }
            PendingInvalidationAction::MetadataUpdates(updates) => {
                for update in updates {
                    self.apply_metadata_update(
                        update.kind,
                        Some(crate::volatile_metadata::AddressRange {
                            start: update.start,
                            end: update.end,
                        }),
                    );
                }
            }
        });
    }

    pub(crate) fn invalidate_code(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        self.engine.invalidate_guest_range(start, end)
    }

    pub(crate) fn invalidate_code_reusable(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache(Some((start, end)));
        self.engine.invalidate_guest_range_reusable(start, end)
    }

    pub(crate) fn invalidate_code_reusable_preserving_images(&self, start: u64, end: u64) -> usize {
        crate::memory::invalidate_code_range_cache_preserving_images(Some((start, end)));
        self.engine.invalidate_guest_range_reusable(start, end)
    }

    pub fn register_thread(&self, id: usize, state: *mut core::ffi::c_void) -> bool {
        let mut threads = self.threads.lock();
        if self.terminating.load(Ordering::Acquire) || threads.iter().any(|thread| thread.id == id)
        {
            return false;
        }
        threads.push(ThreadRecord {
            id,
            state: state as usize,
        });
        true
    }

    pub fn remove_thread(&self, id: usize, state: *mut core::ffi::c_void) -> ThreadRemoval {
        let mut threads = self.threads.lock();
        let Some(index) = threads.iter().position(|thread| thread.id == id) else {
            return ThreadRemoval::Missing;
        };
        if threads[index].state != state as usize {
            return ThreadRemoval::StateMismatch;
        }
        threads.swap_remove(index);
        ThreadRemoval::Removed
    }

    pub(crate) fn is_terminating(&self) -> bool {
        self.terminating.load(Ordering::Acquire)
    }

    /// Checkpoint v56: Captures a lock-bounded diagnostic snapshot of all registered
    /// guest threads for `hang_watchdog`. Holding `self.threads` guarantees every
    /// `ThreadState` pointer remains valid for the duration of the copy.
    pub(crate) fn snapshot_threads(&self) -> Vec<ThreadDiagnosticSnapshot> {
        let threads = self.threads.lock();
        let mut out = Vec::with_capacity(threads.len());
        for t in threads.iter() {
            if t.state == 0 {
                continue;
            }
            let ts = t.state as *const crate::thread::ThreadState;
            let (guest_rip, aot_entry_va, last_deopt_rva, aot_calls, deopt_depth) = unsafe {
                (
                    core::ptr::read_volatile(core::ptr::addr_of!((&*core::ptr::addr_of!((*ts).context)).rip)),
                    (*core::ptr::addr_of!((*ts).diag_aot_entry_va)).load(Ordering::Relaxed),
                    (*core::ptr::addr_of!((*ts).diag_last_deopt_rva)).load(Ordering::Relaxed),
                    (*core::ptr::addr_of!((*ts).diag_aot_calls)).load(Ordering::Relaxed),
                    core::ptr::read_volatile(core::ptr::addr_of!((*ts).aot_deopt_depth)),
                )
            };
            out.push(ThreadDiagnosticSnapshot {
                tid: t.id,
                guest_rip,
                aot_entry_va,
                last_deopt_rva,
                aot_calls,
                deopt_depth,
            });
        }
        out
    }

    pub fn begin_termination(&self) {
        let _threads = self.threads.lock();
        self.terminating.store(true, Ordering::Release);
    }

    pub fn finish_termination(&self) {
        self.begin_termination();
        self.engine.invalidate_all();
        let handler = self.continue_handler.swap(0, Ordering::AcqRel);
        crate::exception::remove_continue_handler(handler);
    }
    pub(crate) fn apply_metadata_update(
        &self,
        kind: MetadataUpdateKind,
        range: Option<crate::volatile_metadata::AddressRange>,
    ) {
        match kind {
            MetadataUpdateKind::Remove => {
                crate::volatile_metadata::remove_mapping(range);
                if let Some(cache) = &self.artifact_cache {
                    cache.connector().forget_mappings(range);
                }
            }
            MetadataUpdateKind::Poison => {
                for mapping in crate::volatile_metadata::poison(range) {
                    self.invalidate_code(mapping.start, mapping.end);
                }
            }
        }
    }
}

fn code_heap_config_for_platform(is_wine: bool) -> CodeHeapConfig {
    if is_wine {
        // Wine tracks committed executable-code VADs in the same address-space
        // queries guest runtimes use for VirtualQuery. Start small to avoid
        // overcommitting tiny programs, then grow slabs so large games do not
        // create thousands of code VADs during cold-start compilation.
        CodeHeapConfig {
            initial_capacity_bytes: ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES,
            max_capacity_bytes: ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES,
            entry_align_bytes: CodeHeapConfig::default().entry_align_bytes,
        }
    } else {
        CodeHeapConfig::default()
    }
}

const fn block_budget_for_platform(is_wine: bool) -> BlockBudget {
    if is_wine {
        ARM64EC_WINE_BLOCK_BUDGET
    } else {
        BlockBudget::DEFAULT
    }
}

fn resolve_process_config(is_wine: bool) -> Result<ResolvedProcessConfig, String> {
    let path = ntdll::main_module_path()
        .or_else(config_file::main_module_path)
        .ok_or_else(|| String::from("failed to identify the process main module"))?;
    let mut resolved = config_file::resolve_process_config(WindowsResolveRequest {
        base: platform_process_config(is_wine),
        main_module_path: &path,
        is_wine,
        arch: ProgramArch::X86_64,
        frontend: ProgramFrontend::Arm64ec,
        capabilities: FrontendCapabilities::ARM64EC,
        expose_unscaled_tsc_cpuid: true,
        enable_hardware_tso: ntdll::enable_hardware_tso,
    })?;
    resolved.config.engine = resolved
        .config
        .engine
        .with_smc_platform(ntdll::smc_platform());
    config_file::log_resolved_config("ARM64EC", &path, &resolved, ntdll::debug_print);
    Ok(resolved)
}

fn platform_process_config(is_wine: bool) -> ProcessConfig {
    ProcessConfig {
        translation: TranslationOptions {
            vector_tso_mode: backend_aarch64::VectorTsoMode::Relaxed,
            tsc: TscClock::raw(),
            runtime_capabilities: backend_aarch64::RuntimeCapabilities {
                callret_guard_pages: true,
                interrupt_polling: true,
                // Unknown #126: Under Wine Hangover 11.16 ARM64EC, NtContinueNative
                // clobbers volatile q0 (guest XMM0) when resuming from a SIGBUS
                // alignment fault on unaligned stlr/ldar (e.g. ZSTD_createDCtx's
                // movq $0, 0x75fc(%rax) between pxor %xmm0,%xmm0 and movups %xmm0, 0x75e8(%rax)).
                // Keep dynamic unaligned TSO patching enabled on native Windows,
                // and emit unaligned-safe barriered TSO stores/loads under Wine.
                dynamic_unaligned_tso_patches: !is_wine,
                ..backend_aarch64::RuntimeCapabilities::default()
            },
            guest_abi: backend_aarch64::GuestAbiOptions {
                software_interrupt: SoftwareInterruptAbi::Windows,
                string_faults: StringFaultSemantics::Windows,
            },
            ..TranslationOptions::default()
        },
        engine: EngineConfig::default().with_block_budget(block_budget_for_platform(is_wine)),
        code_heap: code_heap_config_for_platform(is_wine),
        ..ProcessConfig::default()
    }
}

#[cfg(test)]
mod tests {
    use backend_aarch64::{SoftwareInterruptAbi, StringFaultSemantics};
    use runtime::code::{BlockBudget, CodeHeapConfig};

    use super::{
        ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES, ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES,
        block_budget_for_platform, code_heap_config_for_platform, platform_process_config,
    };

    #[test]
    fn wine_code_heap_starts_small_and_grows() {
        let config = code_heap_config_for_platform(true);
        assert_eq!(
            config.initial_capacity_bytes,
            ARM64EC_WINE_INITIAL_CODE_HEAP_REGION_BYTES
        );
        assert_eq!(
            config.max_capacity_bytes,
            ARM64EC_WINE_MAX_CODE_HEAP_REGION_BYTES
        );
    }

    #[test]
    fn native_windows_keeps_default_code_heap_regions() {
        assert_eq!(
            code_heap_config_for_platform(false),
            CodeHeapConfig::default()
        );
    }

    #[test]
    fn platform_base_owns_abi_and_runtime_capabilities() {
        let config = platform_process_config(true);
        assert_eq!(
            config.translation.guest_abi.software_interrupt,
            SoftwareInterruptAbi::Windows
        );
        assert_eq!(
            config.translation.guest_abi.string_faults,
            StringFaultSemantics::Windows
        );
        assert!(config.translation.runtime_capabilities.callret_guard_pages);
        assert!(config.translation.runtime_capabilities.interrupt_polling);
    }

    #[test]
    fn wine_uses_bounded_cold_translation_units() {
        assert_eq!(
            block_budget_for_platform(true),
            BlockBudget {
                instruction_limit: 256,
                block_limit: 64,
            }
        );
        assert_eq!(block_budget_for_platform(false), BlockBudget::DEFAULT);
    }
}

pub(crate) struct ThreadDiagnosticSnapshot {
    pub(crate) tid: usize,
    pub(crate) guest_rip: u64,
    pub(crate) aot_entry_va: u64,
    pub(crate) last_deopt_rva: u64,
    pub(crate) aot_calls: u64,
    pub(crate) deopt_depth: usize,
}
