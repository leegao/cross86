#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct C86LlvmResult {
    int32_t ok;             // 1 on success, 0 on failure
    uint8_t* obj_data;      // heap-allocated COFF/ELF object bytes (caller frees via c86_llvm_result_free)
    size_t obj_len;
    char* opt_ir;           // heap-allocated post-opt LLVM IR text (NUL-terminated)
    size_t opt_ir_len;
    char* error_msg;        // heap-allocated error string if ok == 0
} C86LlvmResult;

// Linked LLVM version queries (Phase 0.1 toolchain pin).
int32_t c86_llvm_version_major(void);
const char* c86_llvm_version_string(void);
// Returns 1 if LLVM was built with the custom Cross86Aot calling convention (cc 124), else 0.
int32_t c86_llvm_supports_cross86_aot_cc(void);

// Initialize AArch64 LLVM target (idempotent, thread-safe).
void c86_llvm_init_aarch64(void);

// Compile IR using default PassBuilder O2 pipeline (no Cross86 custom passes).
C86LlvmResult c86_llvm_compile_ir(
    const char* ir_text,
    size_t ir_len,
    const char* target_triple,
    const char* cpu,
    const char* features,
    int32_t opt_level
);

// Compile IR with optional Cross86 custom LLVM 21 passes:
//   - Cross86FlagSimplifyPass (inter-block dead flag store elimination)
//   - Cross86TsoRelaxPass (strictly gated on has_volatile_metadata != 0)
//   - Cross86CtxLowerPass (entry-hoisted lazy TEB load, 0 loads if unused)
C86LlvmResult c86_llvm_compile_ir_ex(
    const char* ir_text,
    size_t ir_len,
    const char* target_triple,
    const char* cpu,
    const char* features,
    int32_t opt_level,
    int32_t has_volatile_metadata,
    int32_t run_cross86_passes
);

void c86_llvm_result_free(C86LlvmResult* res);

#ifdef __cplusplus
}
#endif
