#!/usr/bin/env bash
set -euo pipefail

PATCH_FILE="${1:-patches/llvm21-cross86-aot-cc124.patch}"
if [[ ! -f "$PATCH_FILE" ]]; then
    echo "ERROR: patch file not found: $PATCH_FILE" >&2
    exit 1
fi

mapfile -t files < <(grep '^+++ b/' "$PATCH_FILE" | sed 's#^+++ b/##')
expected=(
    "llvm/include/llvm/IR/CallingConv.h"
    "llvm/lib/Target/AArch64/AArch64CallingConv.td"
    "llvm/lib/Target/AArch64/AArch64RegisterInfo.cpp"
    "llvm/lib/Target/AArch64/AArch64ISelLowering.cpp"
)

if [[ "${#files[@]}" -ne 4 ]]; then
    echo "ERROR: expected strictly 4 modified files, got ${#files[@]}: ${files[*]}" >&2
    exit 1
fi

for i in "${!expected[@]}"; do
    if [[ "${files[$i]}" != "${expected[$i]}" ]]; then
        echo "ERROR: file[$i] mismatch: expected ${expected[$i]}, got ${files[$i]}" >&2
        exit 1
    fi
done

added_lines=$(grep -E '^\+[^+]' "$PATCH_FILE" | wc -l)
removed_lines=$(grep -E '^-[^-]' "$PATCH_FILE" | wc -l)
total_changed=$((added_lines + removed_lines))
if [[ "$total_changed" -gt 200 ]]; then
    echo "ERROR: patch exceeds 200 changed LOC ($total_changed)" >&2
    exit 1
fi

# Assert CSR definition does not mention any ARM64EC-forbidden registers in CalleeSavedRegs
csr_block=$(grep -A3 'def CSR_AArch64_Cross86Aot' "$PATCH_FILE")
for bad in X13 X14 X18 X23 X24 X28 Q16 Q17 Q18 Q19 Q20 Q21 Q22 Q23 Q24 Q25 Q26 Q27 Q28 Q29 Q30 Q31; do
    if echo "$csr_block" | grep -qw "$bad"; then
        echo "ERROR: forbidden ARM64EC register $bad found in CSR_AArch64_Cross86Aot!" >&2
        exit 1
    fi
done

echo "PASS: $PATCH_FILE touches strictly 4 files, $total_changed changed LOC (<= 200), 0 forbidden EC regs in CSR_AArch64_Cross86Aot."
