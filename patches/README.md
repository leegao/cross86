# LLVM 21 `CC_Cross86_Aot` (`cc 124`) Backend Patch

## Summary

`llvm21-cross86-aot-cc124.patch` is a minimal (<100 LOC), isolated patch across 4 LLVM files:
1. `llvm/include/llvm/IR/CallingConv.h` — adds `CallingConv::Cross86Aot = 124`.
2. `llvm/lib/Target/AArch64/AArch64CallingConv.td` — defines `CC_AArch64_Cross86Aot`, `RetCC_AArch64_Cross86Aot`, and `CSR_AArch64_Cross86Aot` (`X19..X22, X25..X27, FP, LR, Q6..Q15`).
3. `llvm/lib/Target/AArch64/AArch64RegisterInfo.cpp` — wires `getCalleeSavedRegs` and `getCallPreservedMask`.
4. `llvm/lib/Target/AArch64/AArch64ISelLowering.cpp` — wires `CCAssignFnForCall` and `CCAssignFnForReturn`.

## Why `cc 124` (Unknown #80)

In Ubuntu LLVM 21.1.8 `CallingConv.h`, IDs `112..=123` are occupied by `RISCV_VLSCall_32..65536`. Using `124` avoids collisions while remaining below `MaxID = 1023`.

## Build & Detection

When building LLVM 21 with this patch applied, define `-DLLVM_HAS_CROSS86_AOT_CC=1` (or export `CXXFLAGS="-DLLVM_HAS_CROSS86_AOT_CC=1"` when building `aot-llvm-sys`). `aot_llvm_sys::supports_cross86_aot_cc()` probes `c86_llvm_supports_cross86_aot_cc()` at runtime:
- **Patched LLVM 21:** `CallingConv::Cross86Aot.effective_ir_name()` returns `"cc 124"`.
- **Stock LLVM 21.1.8:** `CallingConv::Cross86Aot.effective_ir_name()` falls back cleanly to `"fastcc"` (0 forbidden ARM64EC registers, verified in Spike S1).

## LLVM 22/23 Rebase Checklist

1. Check `llvm/include/llvm/IR/CallingConv.h` to confirm `124` is still unused; if taken, bump `CallingConv::CROSS86_AOT_ID` in `crates/aot-llvm-sys/src/lib.rs` to match.
2. Verify `CSR_AArch64_Cross86Aot` still omits `X13, X14, X18, X23, X24, X28, V16..V31`.
3. Re-run `scripts/check_arm64ec_regs.py` and the Spike S1 `RtlVirtualUnwind` 128-bit `q6..q15` `.xdata` (`0xe7` `save_any_reg_p`) probe.
