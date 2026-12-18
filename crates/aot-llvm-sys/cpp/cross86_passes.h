#pragma once

#include "llvm/IR/PassManager.h"

namespace cross86 {

// Eliminates dead writes to %nzcv / %pf / %af flag allocas across basic blocks
// using backward dataflow liveness analysis.
struct Cross86FlagSimplifyPass : public llvm::PassInfoMixin<Cross86FlagSimplifyPass> {
    llvm::PreservedAnalyses run(llvm::Function& F, llvm::FunctionAnalysisManager& AM);
};

// Relaxes acquire/release guest memory ops to non-atomic ONLY when the PE
// provides Volatile Metadata (`has_volatile_metadata == true`) and the access
// is not marked `!cross86.volatile_mem`. When `has_volatile_metadata == false`,
// strictly refuses to relax ANY atomic ordering (preserving x86 TSO).
struct Cross86TsoRelaxPass : public llvm::PassInfoMixin<Cross86TsoRelaxPass> {
    bool HasVolatileMetadata;
    explicit Cross86TsoRelaxPass(bool has_vol_meta) : HasVolatileMetadata(has_vol_meta) {}
    llvm::PreservedAnalyses run(llvm::Function& F, llvm::FunctionAnalysisManager& AM);
};

// Lowers `@__cross86_get_ctx()` calls into a single entry-hoisted lazy TEB load:
//   %teb      = call ptr asm "mov $0, x18", "=r"()
//   %cpu_area = load ptr, (teb + 0x1788)
//   %ctx      = load ptr, (cpu_area + 0x30)
// Emits ZERO TEB loads when a function has no `@__cross86_get_ctx()` calls.
struct Cross86CtxLowerPass : public llvm::PassInfoMixin<Cross86CtxLowerPass> {
    llvm::PreservedAnalyses run(llvm::Function& F, llvm::FunctionAnalysisManager& AM);
};

} // namespace cross86
