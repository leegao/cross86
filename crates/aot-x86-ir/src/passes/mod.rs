//! Pre-LLVM optimization and analysis passes over `x86-SSA` IR (Phase 4.1, 4.3 & Phase 2A).

pub mod addr_fold;
pub mod align_provenance;
pub mod dead_flags;
pub mod devirt;
pub mod fresh_alloc_provenance;
pub mod phi_simplify;
pub mod rdata_provenance;
pub mod stack_provenance;
pub mod tso_classify;
pub mod tso_delay_set;
pub mod tso_relax;
pub mod tso_smt;
pub mod win64_flag_clobber;

use std::collections::BTreeMap;

use crate::ir::X86Function;

/// Runs the standard pre-LLVM optimization pipeline on `func`.
pub fn run_default_pipeline(func: &mut X86Function, tso_cfg: &tso_relax::TsoConfig) {
    run_pipeline_with_context(func, tso_cfg, &BTreeMap::new(), &[]);
}

/// Runs the pre-LLVM pipeline with Phase 2A interprocedural `callee_no_escape` bitmasks
/// (Tier 2) and read-only PE `.rdata` ranges (Tier 3 pointer-chasing).
pub fn run_pipeline_with_context(
    func: &mut X86Function,
    tso_cfg: &tso_relax::TsoConfig,
    callee_no_escape: &BTreeMap<u64, u16>,
    rdata_ranges: &[(u64, u64)],
) {
    run_pipeline_with_full_context(
        func,
        tso_cfg,
        callee_no_escape,
        rdata_ranges,
        &fresh_alloc_provenance::AllocatorSet::default(),
    );
}

/// Runs the pre-LLVM pipeline with full Phase 2A context:
/// - `callee_no_escape` bitmasks (Tier 2 interprocedural non-escape),
/// - `rdata_ranges` (Tier 3 `.rdata` pointer-chasing),
/// - `allocators` (Tier 2 flow-sensitive fresh-allocation provenance).
pub fn run_pipeline_with_full_context(
    func: &mut X86Function,
    tso_cfg: &tso_relax::TsoConfig,
    callee_no_escape: &BTreeMap<u64, u16>,
    rdata_ranges: &[(u64, u64)],
    allocators: &fresh_alloc_provenance::AllocatorSet,
) {
    run_pipeline_with_private_params(
        func,
        tso_cfg,
        callee_no_escape,
        0,
        rdata_ranges,
        allocators,
    );
}

/// Phase C2 (Tier 3A): Runs the pre-LLVM pipeline with full Phase 2A context plus
/// interprocedurally proven thread-private entry GPR parameter bitmask (`param_private_mask`).
pub fn run_pipeline_with_private_params(
    func: &mut X86Function,
    tso_cfg: &tso_relax::TsoConfig,
    callee_no_escape: &BTreeMap<u64, u16>,
    param_private_mask: u16,
    rdata_ranges: &[(u64, u64)],
    allocators: &fresh_alloc_provenance::AllocatorSet,
) {
    win64_flag_clobber::run(func);
    dead_flags::run(func);
    addr_fold::run(func);
    stack_provenance::run_with_callees_and_private_params(
        func,
        callee_no_escape,
        param_private_mask,
    );
    fresh_alloc_provenance::run(func, allocators, callee_no_escape);
    rdata_provenance::run(func, rdata_ranges);
    tso_relax::run(func, tso_cfg);
    if !tso_cfg.relaxed_tso && !tso_cfg.hardware_tso {
        if !tso_cfg.disable_loop_unroll {
            tso_smt::unroll_hot_self_loops_2x(func);
        }
    }
}

/// Checkpoint v49 (P1.5): Lightweight pre-pass pipeline for sharded metadata extraction.
/// Runs only the passes required by `summarize_v2_fast_callee` and `tso_classify`
/// (flag cleanup, address folding, stack & `.rdata` provenance), skipping `tso_relax`,
/// `fresh_alloc_provenance`, and `tso_smt::unroll_hot_self_loops_2x`.
pub fn run_pipeline_for_prepass(
    func: &mut X86Function,
    rdata_ranges: &[(u64, u64)],
) {
    win64_flag_clobber::run(func);
    dead_flags::run(func);
    addr_fold::run(func);
    stack_provenance::run_with_callees_and_private_params(func, &BTreeMap::new(), 0);
    rdata_provenance::run(func, rdata_ranges);
}
