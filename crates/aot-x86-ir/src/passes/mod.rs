//! Pre-LLVM optimization and analysis passes over `x86-SSA` IR (Phase 4.1, 4.3 & Phase 2A).

pub mod addr_fold;
pub mod dead_flags;
pub mod phi_simplify;
pub mod rdata_provenance;
pub mod stack_provenance;
pub mod tso_relax;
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
    win64_flag_clobber::run(func);
    dead_flags::run(func);
    addr_fold::run(func);
    stack_provenance::run_with_callees(func, callee_no_escape);
    rdata_provenance::run(func, rdata_ranges);
    tso_relax::run(func, tso_cfg);
}
