//! Pre-LLVM optimization and analysis passes over `x86-SSA` IR (Phase 4.1 & 4.3).

pub mod addr_fold;
pub mod dead_flags;
pub mod phi_simplify;
pub mod stack_provenance;
pub mod tso_relax;
pub mod win64_flag_clobber;

use crate::ir::X86Function;

/// Runs the standard pre-LLVM optimization pipeline on `func`.
pub fn run_default_pipeline(func: &mut X86Function, tso_cfg: &tso_relax::TsoConfig) {
    win64_flag_clobber::run(func);
    dead_flags::run(func);
    addr_fold::run(func);
    stack_provenance::run(func);
    tso_relax::run(func, tso_cfg);
}
