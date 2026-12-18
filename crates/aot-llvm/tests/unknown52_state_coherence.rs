//! Phase 0.4: Minimal Unknown #52 `%state` coherence stress test (`Caller -> F -> C -> D`).
//!
//! Models the exact 4-function cross-frame `%state` scratch-clobber chain (Unknown #52):
//!   - `Caller` (0x140001000): holds a live value in Win64 callee-saved `RDI`, calls `F`, uses `RDI`.
//!   - `F`      (0x140002000): saves/restores `RDI`, overwrites `RDI` with scratch, calls `C`.
//!   - `C`      (0x140003000): saves/restores `RDI`, overwrites `RDI` with scratch, calls `D`.
//!   - `D`      (0x140004000): reads 9 GPRs so `RDI` (reg 7) overflows into `D.ctx_param_gprs`
//!                             (passed via `%state[7]`).
//!
//! Because `C` flushes its scratch `RDI` into `%state[7]` for `D`, `C` must restore `%state[7]`
//! to `C`'s entry `RDI` (= `F`'s scratch `RDI`) at `C`'s `ret_normal`. That overwrites `Caller`'s
//! `%state[7]` with `F`'s scratch `RDI`! Therefore Pass-4 monotone fixpoint MUST propagate `RDI`
//! into `F.restored_state_wb_gprs` so `F` restores `Caller`'s `RDI` back to `%state[7]` at `F`'s
//! `ret_normal`.
//!
//! This test verifies:
//!   1. Pass-4 enabled (`aotv1`): `F.restored_state_wb_gprs` includes `RDI` (bit 7), and `F`'s
//!      lowered `ret_normal` block writes `RDI` back to `%state[7]`.
//!   2. Negative control (Pass-4 disabled): clearing `F.restored_state_wb_gprs` omits the
//!      `%state[7]` writeback in `F`'s `ret_normal` block (demonstrating the exact Unknown #52 bug).
//!   3. Full 4-function module compiles cleanly through LLVM 21 `-O2` (passing `verifyModule` +
//!      `uwtable` gates) to a non-empty ARM64EC COFF object.

use std::collections::BTreeMap;

use aarch64_ir::SuperBlock;
use aot_llvm::{
    EmitLinkage, SuperBlockMetadata, TranslateOptions, emit_llvm_declarations, lift_x86_snippet,
    translate_superblock_with_meta,
};

const CALLER_VA: u64 = 0x14000_1000;
const FN_F_VA: u64 = 0x14000_2000;
const FN_C_VA: u64 = 0x14000_3000;
const FN_D_VA: u64 = 0x14000_4000;

/// Encode a 5-byte x86-64 `call rel32` from `from_va` to `target_va`.
fn encode_call_rel32(from_va: u64, target_va: u64) -> [u8; 5] {
    let rel = (target_va as i64) - ((from_va + 5) as i64);
    let rel32 = i32::try_from(rel).expect("rel32 out of range");
    let b = rel32.to_le_bytes();
    [0xe8, b[0], b[1], b[2], b[3]]
}

fn build_unknown52_chain() -> BTreeMap<u64, SuperBlock> {
    // Caller (0x140001000):
    //   mov rdi, 0x11223344   (48 c7 c7 44 33 22 11)
    //   call FN_F_VA          (e8 rel32)
    //   add rax, rdi          (48 01 f8)
    //   ret                   (c3)
    let mut caller_bytes = vec![0x48, 0xc7, 0xc7, 0x44, 0x33, 0x22, 0x11];
    caller_bytes.extend_from_slice(&encode_call_rel32(
        CALLER_VA + caller_bytes.len() as u64,
        FN_F_VA,
    ));
    caller_bytes.extend_from_slice(&[0x48, 0x01, 0xf8, 0xc3]);

    // F (0x140002000):
    //   push rdi              (57)
    //   mov rdi, rcx          (48 89 cf)
    //   call FN_C_VA          (e8 rel32)
    //   pop rdi               (5f)
    //   ret                   (c3)
    let mut f_bytes = vec![0x57, 0x48, 0x89, 0xcf];
    f_bytes.extend_from_slice(&encode_call_rel32(
        FN_F_VA + f_bytes.len() as u64,
        FN_C_VA,
    ));
    f_bytes.extend_from_slice(&[0x5f, 0xc3]);

    // C (0x140003000):
    //   push rdi              (57)
    //   mov rdi, rdx          (48 89 d7)
    //   call FN_D_VA          (e8 rel32)
    //   pop rdi               (5f)
    //   ret                   (c3)
    let mut c_bytes = vec![0x57, 0x48, 0x89, 0xd7];
    c_bytes.extend_from_slice(&encode_call_rel32(
        FN_C_VA + c_bytes.len() as u64,
        FN_D_VA,
    ));
    c_bytes.extend_from_slice(&[0x5f, 0xc3]);

    // D (0x140004000): reads 9 GPRs so RDI (7) overflows into D.ctx_param_gprs
    let d_bytes: Vec<u8> = vec![
        0x48, 0x01, 0xc8, // add rax, rcx
        0x48, 0x01, 0xd0, // add rax, rdx
        0x48, 0x01, 0xd8, // add rax, rbx
        0x48, 0x01, 0xe8, // add rax, rbp
        0x48, 0x01, 0xf0, // add rax, rsi
        0x48, 0x01, 0xf8, // add rax, rdi
        0x4c, 0x01, 0xc0, // add rax, r8
        0x4c, 0x01, 0xc8, // add rax, r9
        0xc3, // ret
    ];

    let mut sbs = BTreeMap::new();
    sbs.insert(
        CALLER_VA,
        lift_x86_snippet(&caller_bytes, CALLER_VA, false).expect("lift Caller"),
    );
    sbs.insert(
        FN_F_VA,
        lift_x86_snippet(&f_bytes, FN_F_VA, false).expect("lift F"),
    );
    sbs.insert(
        FN_C_VA,
        lift_x86_snippet(&c_bytes, FN_C_VA, false).expect("lift C"),
    );
    sbs.insert(
        FN_D_VA,
        lift_x86_snippet(&d_bytes, FN_D_VA, false).expect("lift D"),
    );
    sbs
}

/// Returns true if `F`'s `_fast` `ret_normal` block writes `RDI` (slot 7) back to `%state`.
fn ret_normal_writes_back_rdi(ir: &str) -> bool {
    let fast_start = ir
        .find("c86_aot_fn_f_fast")
        .expect("missing F _fast definition");
    let fast_body = &ir[fast_start..];
    let ret_pos = fast_body
        .find("ret_normal:")
        .expect("missing ret_normal block in F _fast");
    let after_ret = &fast_body[ret_pos..];
    // Slice until next label or closing brace
    let end_pos = after_ret.find('}').unwrap_or(after_ret.len());
    let ret_block = &after_ret[..end_pos];
    ret_block.contains("getelementptr inbounds i64, ptr %state, i64 7")
        && ret_block.contains("store i64 ")
}

#[test]
fn test_unknown52_4fn_state_coherence_pass4_required_and_compiles() {
    let sbs = build_unknown52_chain();
    let sb_refs: BTreeMap<u64, &SuperBlock> = sbs.iter().map(|(&k, v)| (k, v)).collect();
    let fast_specs = aot_cfg::compute_module_fast_abi(&sb_refs);

    let d_spec = fast_specs.get(&FN_D_VA).expect("D missing from fast_specs");
    let c_spec = fast_specs.get(&FN_C_VA).expect("C missing from fast_specs");
    let f_spec = fast_specs.get(&FN_F_VA).expect("F missing from fast_specs");
    let caller_spec = fast_specs
        .get(&CALLER_VA)
        .expect("Caller missing from fast_specs");

    // 1. Verify Pass-4 propagated RDI (bit 7) across D -> C -> F
    assert_ne!(
        d_spec.ctx_param_gprs & (1u16 << 7),
        0,
        "D must spill RDI (bit 7) to ctx_param_gprs"
    );
    assert_ne!(
        c_spec.restored_state_wb_gprs & (1u16 << 7),
        0,
        "C must have RDI (bit 7) in restored_state_wb_gprs"
    );
    assert_ne!(
        f_spec.restored_state_wb_gprs & (1u16 << 7),
        0,
        "Unknown #52 regression: Pass 4 failed to propagate RDI (bit 7) into F.restored_state_wb_gprs"
    );

    let fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = [
        (CALLER_VA, ("c86_aot_fn_caller".to_string(), caller_spec.clone())),
        (FN_F_VA, ("c86_aot_fn_f".to_string(), f_spec.clone())),
        (FN_C_VA, ("c86_aot_fn_c".to_string(), c_spec.clone())),
        (FN_D_VA, ("c86_aot_fn_d".to_string(), d_spec.clone())),
    ]
    .into_iter()
    .collect();

    let meta = SuperBlockMetadata::default();
    let opts = TranslateOptions {
        has_volatile_metadata: false,
        linkage: EmitLinkage::ExternalArm64ec,
        omit_declarations: true,
        noinline_thunk_call: true,
        ..Default::default()
    };

    // 2. With Pass-4 enabled (aotv1): F's ret_normal MUST restore RDI to %state[7]
    let ir_with_pass4 = translate_superblock_with_meta(
        "c86_aot_fn_f",
        &sbs[&FN_F_VA],
        opts,
        f_spec,
        Some(&fast_callees),
        &meta,
    )
    .expect("translate F with Pass 4");
    assert!(
        ret_normal_writes_back_rdi(&ir_with_pass4),
        "Expected F _fast ret_normal to restore RDI to %state[7] when Pass 4 is enabled!\nIR:\n{ir_with_pass4}"
    );

    // 3. Negative control: disabling Pass-4 (clearing restored_state_wb_gprs) omits the writeback
    let mut f_spec_no_pass4 = f_spec.clone();
    f_spec_no_pass4.restored_state_wb_gprs &= !(1u16 << 7);
    let ir_without_pass4 = translate_superblock_with_meta(
        "c86_aot_fn_f",
        &sbs[&FN_F_VA],
        opts,
        &f_spec_no_pass4,
        Some(&fast_callees),
        &meta,
    )
    .expect("translate F without Pass 4");
    assert!(
        !ret_normal_writes_back_rdi(&ir_without_pass4),
        "Negative control failed: disabling Pass 4 should omit F's ret_normal %state[7] writeback!"
    );

    // 4. Compile full 4-function module through LLVM 21 -O2 (with verifyModule + uwtable gates)
    let mut module_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n\n");
    for (va, name) in [
        (CALLER_VA, "c86_aot_fn_caller"),
        (FN_F_VA, "c86_aot_fn_f"),
        (FN_C_VA, "c86_aot_fn_c"),
        (FN_D_VA, "c86_aot_fn_d"),
    ] {
        let fn_ir = translate_superblock_with_meta(
            name,
            &sbs[&va],
            opts,
            &fast_specs[&va],
            Some(&fast_callees),
            &meta,
        )
        .expect("translate module fn");
        module_ir.push_str(&fn_ir);
        module_ir.push('\n');
    }
    emit_llvm_declarations(&mut module_ir);

    aot_llvm_sys::init_aarch64();
    let obj = aot_llvm_sys::compile_ir_ex(
        &module_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        "",
        2,
        false,
        true,
    )
    .expect("LLVM 21 -O2 compile of Unknown #52 4-fn module must succeed");
    assert!(
        !obj.object_bytes.is_empty(),
        "compiled COFF object must be non-empty"
    );
}

#[test]
fn test_unknown52_4fn_v2_deopt_compiles_clean_and_uses_cold_deopt() {
    let sbs = build_unknown52_chain();
    let sb_refs: BTreeMap<u64, &SuperBlock> = sbs.iter().map(|(&k, v)| (k, v)).collect();
    let fast_specs = aot_cfg::compute_module_fast_abi(&sb_refs);
    let fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = [
        (CALLER_VA, ("c86_aot_fn_caller".to_string(), fast_specs[&CALLER_VA].clone())),
        (FN_F_VA, ("c86_aot_fn_f".to_string(), fast_specs[&FN_F_VA].clone())),
        (FN_C_VA, ("c86_aot_fn_c".to_string(), fast_specs[&FN_C_VA].clone())),
        (FN_D_VA, ("c86_aot_fn_d".to_string(), fast_specs[&FN_D_VA].clone())),
    ]
    .into_iter()
    .collect();

    let meta = SuperBlockMetadata::default();
    let opts = TranslateOptions {
        has_volatile_metadata: false,
        linkage: EmitLinkage::ExternalArm64ec,
        omit_declarations: true,
        noinline_thunk_call: true,
        v2_deopt: true,
        ..Default::default()
    };

    let mut module_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n\n");
    for (va, name) in [
        (CALLER_VA, "c86_aot_fn_caller"),
        (FN_F_VA, "c86_aot_fn_f"),
        (FN_C_VA, "c86_aot_fn_c"),
        (FN_D_VA, "c86_aot_fn_d"),
    ] {
        let mut spec = fast_specs[&va].clone();
        spec.restored_state_wb_gprs = 0;
        let fn_ir = translate_superblock_with_meta(
            name,
            &sbs[&va],
            opts,
            &spec,
            Some(&fast_callees),
            &meta,
        )
        .expect("translate module fn under --v2-deopt");
        module_ir.push_str(&fn_ir);
        module_ir.push('\n');
    }
    emit_llvm_declarations(&mut module_ir);
    assert!(
        module_ir.contains("\"deopt\""),
        "expected --v2-deopt to emit cold deopt operand bundles"
    );

    aot_llvm_sys::init_aarch64();
    let obj = aot_llvm_sys::compile_ir_ex(
        &module_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        "",
        2,
        false,
        true,
    )
    .expect("LLVM 21 -O2 compile of Unknown #52 4-fn module under --v2-deopt must succeed");
    assert!(!obj.object_bytes.is_empty());
}
