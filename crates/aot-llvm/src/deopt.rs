//! Phase 3.4: Sparse/Delta `"deopt"` Bundle Lowering (Rule #56).
//!
//! Checkpoint v5's Unknown Hunt A and Checkpoint v6's LLVM 21 `-O2` tests proved three critical
//! ARM64EC behaviors:
//! 1. Passing all 35 untouched guest registers in a `"deopt"` bundle forces +18 hot
//!    prologue/epilogue CSR save/restore instructions (and `fastcc` only preserves 64-bit `d8..d15`).
//!    Therefore, `"deopt"` bundles MUST be **sparse/delta**: pass ONLY registers currently live
//!    in LLVM SSA values (`local_ssa_gprs`, `local_ssa_xmms`, `local_ssa_flags`). Untouched
//!    guest registers remain valid in `MiniGuestState* %state`.
//! 2. LLVM 21 `-O2` `SimplifyCFG` does NOT reliably tail-merge separate `call @__c86_deopt_exit`
//!    instructions with distinct constant `target_rip` arguments when they carry `"deopt"` operand
//!    bundles. Therefore, the emitter SHOULD explicitly funnel identical-layout cold exits into a
//!    shared `deopt_merge` block with `phi i64 %target_rip` (via `emit_merged_sparse_deopt_block`),
//!    guaranteeing **1 `bl @__c86_deopt_exit` and 1 `.llvm_stackmaps` record** per unique layout.
//! 3. **Unknown #61 (LLVM 21 & 23 `AArch64Arm64ECCallLowering` OOM Crash):**
//!    External `declare` symbols called with a `"deopt"` operand bundle MUST use the unmangled C
//!    symbol name (`@__c86_deopt_exit`), NEVER a `#`-prefixed ARM64EC mangled name
//!    (`@"#__c86_deopt_exit"`). Both LLVM 21.1.8 and LLVM 23.1.6 crash with
//!    `LLVM ERROR: out of memory` in `AArch64Arm64ECCallLowering` on `#`-prefixed extern declares.
//!
//! Layout of `layout_mask: u64` (slot 0 of `"deopt"`):
//! - Bits `0..16`:  bitmask of live SSA guest GPRs (`0=RAX .. 15=R15`), emitted in ascending bit order.
//! - Bits `16..32`: bitmask of live SSA guest 128-bit XMMs (`0=XMM0 .. 15=XMM15`), emitted in ascending bit order.
//! - Bits `32..35`: bitmask of live SSA guest flags (`0=NZCV, 1=PF, 2=AF`), emitted in ascending bit order.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Sparse/delta snapshot of guest state currently live in LLVM SSA values at a cold exit.
#[derive(Clone, Debug, Default)]
pub struct SparseDeoptBundle {
    /// Guest GPR index (`0..15`) -> LLVM `i64` SSA value name (e.g. `"%rax_v3"`).
    pub gpr_ssa_vals: BTreeMap<u8, String>,
    /// Guest XMM index (`0..15`) -> LLVM `<2 x i64>` SSA value name (e.g. `"%xmm0_v1"`).
    pub xmm_ssa_vals: BTreeMap<u8, String>,
    /// Guest flag slot (`0=NZCV, 1=PF, 2=AF`) -> LLVM `i64` SSA value name.
    pub flag_ssa_vals: BTreeMap<u8, String>,
}

impl SparseDeoptBundle {
    /// Compute the canonical 64-bit `layout_mask` placed in `"deopt"` slot 0.
    pub fn layout_mask(&self) -> Result<u64, String> {
        let mut mask = 0u64;
        for &r in self.gpr_ssa_vals.keys() {
            if r >= 16 {
                return Err(format!("invalid guest GPR index {r} in SparseDeoptBundle"));
            }
            mask |= 1u64 << r;
        }
        for &x in self.xmm_ssa_vals.keys() {
            if x >= 16 {
                return Err(format!("invalid guest XMM index {x} in SparseDeoptBundle"));
            }
            mask |= 1u64 << (16 + x);
        }
        for &f in self.flag_ssa_vals.keys() {
            if f >= 3 {
                return Err(format!("invalid guest flag slot {f} in SparseDeoptBundle"));
            }
            mask |= 1u64 << (32 + f);
        }
        Ok(mask)
    }

    /// Total number of `"deopt"` bundle operands (including `slot 0 = layout_mask`).
    pub fn operand_count(&self) -> usize {
        1 + self.gpr_ssa_vals.len() + self.xmm_ssa_vals.len() + self.flag_ssa_vals.len()
    }
}

/// LLVM IR declaration for the cold runtime deopt exit trampoline.
/// Uses unmangled `@__c86_deopt_exit` (no `#` prefix) to avoid Unknown #61 crash in
/// `AArch64Arm64ECCallLowering`.
pub const DEOPT_EXIT_DECL: &str =
    "declare void @__c86_deopt_exit(i64) noinline cold noreturn\n";

/// Emit a canonical sparse `"deopt"` call to `@__c86_deopt_exit(i64 %target_rip)` followed by `unreachable`.
pub fn emit_sparse_deopt_call(
    ir: &mut String,
    target_rip_ssa: &str,
    bundle: &SparseDeoptBundle,
) -> Result<u64, String> {
    let layout_mask = bundle.layout_mask()?;
    let mut ops: Vec<String> = Vec::with_capacity(bundle.operand_count());
    ops.push(format!("i64 {layout_mask}"));
    // BTreeMap guarantees strict ascending register-ID order for deterministic StackMap layout.
    for val in bundle.gpr_ssa_vals.values() {
        ops.push(format!("i64 {val}"));
    }
    for val in bundle.xmm_ssa_vals.values() {
        ops.push(format!("<2 x i64> {val}"));
    }
    for val in bundle.flag_ssa_vals.values() {
        ops.push(format!("i64 {val}"));
    }
    writeln!(
        ir,
        "  call void @__c86_deopt_exit(i64 {target_rip_ssa}) [ \"deopt\"({}) ]",
        ops.join(", ")
    )
    .unwrap();
    writeln!(ir, "  unreachable").unwrap();
    Ok(layout_mask)
}

/// Emit a shared cold `deopt_merge` block that funnels `incoming` `(pred_label, target_rip_val)`
/// edges through a single `phi i64` into one `@__c86_deopt_exit` call, guaranteeing exactly
/// 1 `.llvm_stackmaps` record per unique sparse deopt layout.
pub fn emit_merged_sparse_deopt_block(
    ir: &mut String,
    block_label: &str,
    incoming: &[(&str, &str)],
    bundle: &SparseDeoptBundle,
) -> Result<u64, String> {
    if incoming.is_empty() {
        return Err("emit_merged_sparse_deopt_block requires at least one incoming edge".into());
    }
    writeln!(ir, "{block_label}:").unwrap();
    let phi_name = format!("%{block_label}_rip");
    let edges: Vec<String> = incoming
        .iter()
        .map(|(pred, val)| format!("[ {val}, %{pred} ]"))
        .collect();
    writeln!(ir, "  {phi_name} = phi i64 {}", edges.join(", ")).unwrap();
    emit_sparse_deopt_call(ir, &phi_name, bundle)
}

/// Extract a named section from a COFF object file, resolving `/NNN` long section names
/// via the COFF string table (required for `.llvm_stackmaps`, which exceeds 8 bytes).
pub fn extract_coff_section<'a>(coff: &'a [u8], target_name: &str) -> Option<&'a [u8]> {
    if coff.len() < 20 {
        return None;
    }
    let num_sec = u16::from_le_bytes([coff[2], coff[3]]) as usize;
    let sym_ptr = u32::from_le_bytes(coff[8..12].try_into().ok()?) as usize;
    let num_syms = u32::from_le_bytes(coff[12..16].try_into().ok()?) as usize;
    let opt_hdr = u16::from_le_bytes([coff[16], coff[17]]) as usize;
    let strtab_off = sym_ptr.checked_add(num_syms.checked_mul(18)?)?;

    for i in 0..num_sec {
        let off = 20 + opt_hdr + i * 40;
        if off + 40 > coff.len() {
            break;
        }
        let raw_name = &coff[off..off + 8];
        let sec_name = if raw_name[0] == b'/' {
            let num_end = raw_name[1..]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(7);
            let idx_str = std::str::from_utf8(&raw_name[1..1 + num_end]).ok()?;
            let str_off = idx_str.parse::<usize>().ok()?;
            let abs = strtab_off.checked_add(str_off)?;
            if abs >= coff.len() {
                continue;
            }
            let nul = coff[abs..].iter().position(|&b| b == 0).unwrap_or(0);
            std::str::from_utf8(&coff[abs..abs + nul]).ok()?
        } else {
            let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            std::str::from_utf8(&raw_name[..nul]).ok()?
        };

        if sec_name == target_name {
            let sz = u32::from_le_bytes(coff[off + 16..off + 20].try_into().ok()?) as usize;
            let ptr = u32::from_le_bytes(coff[off + 20..off + 24].try_into().ok()?) as usize;
            if ptr + sz <= coff.len() {
                return Some(&coff[ptr..ptr + sz]);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stackmap_packer::{pack_c86deopt, parse_llvm_stackmap_v3};

    #[test]
    fn test_sparse_deopt_layout_mask_and_canonical_order() {
        let mut b = SparseDeoptBundle::default();
        b.gpr_ssa_vals.insert(4, "%rsp_1".into());
        b.gpr_ssa_vals.insert(0, "%rax_1".into());
        b.xmm_ssa_vals.insert(2, "%xmm2_1".into());
        b.xmm_ssa_vals.insert(0, "%xmm0_1".into());
        b.flag_ssa_vals.insert(0, "%nzcv_1".into());

        let mut ir = String::new();
        let mask = emit_sparse_deopt_call(&mut ir, "%rip_next", &b).unwrap();
        let expected_mask = (1u64 << 0) | (1u64 << 4) | (1u64 << 16) | (1u64 << 18) | (1u64 << 32);
        assert_eq!(mask, expected_mask);
        // Canonical order: layout_mask, RAX(0), RSP(4), XMM0(0), XMM2(2), NZCV(0)
        assert!(
            ir.contains(&format!(
                "[ \"deopt\"(i64 {expected_mask}, i64 %rax_1, i64 %rsp_1, <2 x i64> %xmm0_1, <2 x i64> %xmm2_1, i64 %nzcv_1) ]"
            )),
            "unexpected IR:\n{ir}"
        );
    }

    #[test]
    fn test_sparse_deopt_llvm21_o2_tailmerge_and_c86deopt_pack() {
        let mut b = SparseDeoptBundle::default();
        b.gpr_ssa_vals.insert(1, "%b".into());
        b.xmm_ssa_vals.insert(0, "%v".into());

        let mut merged_cold = String::new();
        let mask = emit_merged_sparse_deopt_block(
            &mut merged_cold,
            "deopt_merge",
            &[
                ("entry", "536875008"),
                ("k1", "536875040"),
                ("k2", "536875072"),
            ],
            &b,
        )
        .unwrap();

        let ir = format!(
            "target datalayout = \"e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
             target triple = \"arm64ec-pc-windows-msvc\"\n\n\
             {DEOPT_EXIT_DECL}\n\
             define dso_local fastcc i64 @\"#test_sparse_deopt_merge\"(i64 %a, i64 %b, <2 x i64> %v) uwtable {{\n\
             entry:\n\
               %c1 = icmp eq i64 %a, 1\n\
               br i1 %c1, label %deopt_merge, label %k1, !prof !0\n\
             k1:\n\
               %c2 = icmp eq i64 %a, 2\n\
               br i1 %c2, label %deopt_merge, label %k2, !prof !0\n\
             k2:\n\
               %c3 = icmp eq i64 %a, 3\n\
               br i1 %c3, label %deopt_merge, label %hot, !prof !0\n\
             hot:\n\
               %sum = add i64 %a, %b\n\
               ret i64 %sum\n\
             {merged_cold}\
             }}\n\
             !0 = !{{!\"branch_weights\", i32 1, i32 10000}}\n"
        );

        aot_llvm_sys::init_aarch64();
        let compiled = aot_llvm_sys::compile_ir(
            &ir,
            "arm64ec-pc-windows-msvc",
            "generic",
            "+lse",
            2,
        )
        .expect("LLVM 21 -O2 compile of sparse deopt failed");

        let sm = extract_coff_section(&compiled.object_bytes, ".llvm_stackmaps")
            .expect("compiled COFF object missing .llvm_stackmaps");
        let parsed = parse_llvm_stackmap_v3(sm).expect("parse_llvm_stackmap_v3 failed");
        // Merged cold block guarantees exactly 1 StackMap record across all 3 exits!
        assert_eq!(
            parsed.records.len(),
            1,
            "expected merged sparse deopt block to emit 1 record, got {}",
            parsed.records.len()
        );
        // Pack into .c86deopt (also validates ZERO forbidden ARM64EC registers in stackmap locations!)
        let packed = pack_c86deopt(&parsed);
        assert!(
            packed.len() < sm.len(),
            "packed .c86deopt ({}) should be smaller than raw .llvm_stackmaps ({})",
            packed.len(),
            sm.len()
        );
        let has_16b_xmm = parsed
            .records
            .iter()
            .any(|r| r.locs.iter().any(|l| l.size_bytes == 16));
        assert!(
            has_16b_xmm,
            "128-bit XMM location must be preserved in .llvm_stackmaps/.c86deopt"
        );
        assert_eq!(mask, (1u64 << 1) | (1u64 << 16));
    }
}
