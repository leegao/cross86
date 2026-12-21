//! Phase 3.3: Shared Signature-Shape Trampolines (`__c86_enter_shape_0..31`) & Compact `.c86meta`.
//!
//! Instead of emitting one bespoke `void @c86_aot_fn_<rva>(ptr %state)` entry wrapper per
//! function (which cost 1,631 AArch64 instructions on `AIO-Graphics-Test.exe` and 1,166 on
//! `KittyToy.exe` in v17), this module emits at most 32 shared trampolines — and ONLY for
//! the `shape_id`s actually referenced by the module — plus a sorted 12-byte `.c86meta` table.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use aot_cfg::abi_shape::{C86MetaEntry, C86MetaV2Header, C86_META_MAGIC, C86_META_VERSION_V2, CANONICAL_SHAPES, SHAPE_ID_GENERIC, SHAPE_TRAMPOLINE_COUNT};

/// Ordered register list from a 16-bit bitmask (`0..15`).
fn mask_to_regs(mask: u16) -> Vec<u8> {
    (0u8..16).filter(|&r| (mask & (1u16 << r)) != 0).collect()
}

/// Emit LLVM IR for the shared signature-shape trampolines referenced in `used_shapes`.
///
/// Each trampoline has the uniform Win64/ARM64EC external entry signature:
///   `define dso_local void @"#__c86_enter_shape_<id>"(ptr %state, ptr %body_fn) uwtable`
///
/// Inside the trampoline:
/// - Loads the shape's `param_gprs` (at `offset = reg * 8`) and `param_xmms` (at `offset = 192 + reg * 16`)
///   from `MiniGuestState* %state`,
/// - Calls `%body_fn` via `fastcc` (or `CC_Cross86_Aot` once LLVM 21 source rebuild lands),
/// - Stores the returned `ret_gprs` and `ret_xmms` back into `%state`.
pub fn emit_shared_shape_trampolines_ir(used_shapes: &BTreeSet<u8>) -> String {
    let mut ir = String::with_capacity(used_shapes.len() * 1024);
    writeln!(ir, "; === Phase 3.3 Shared Signature-Shape Trampolines ({} active) ===", used_shapes.len()).unwrap();

    for &sid in used_shapes {
        let def = &CANONICAL_SHAPES[(sid as usize).min(SHAPE_ID_GENERIC as usize)];
        let pg = mask_to_regs(def.param_gprs);
        let px = mask_to_regs(def.param_xmms);
        let rg = mask_to_regs(def.ret_gprs);
        let rx = mask_to_regs(def.ret_xmms);

        // Build callee parameter types and return type.
        let mut param_tys: Vec<&str> = Vec::with_capacity(1 + pg.len() + px.len());
        param_tys.push("ptr"); // %state
        for _ in &pg {
            param_tys.push("i64");
        }
        for _ in &px {
            param_tys.push("<2 x i64>");
        }

        let mut ret_tys: Vec<&str> = Vec::with_capacity(rg.len() + rx.len());
        for _ in &rg {
            ret_tys.push("i64");
        }
        for _ in &rx {
            ret_tys.push("<2 x i64>");
        }
        let ret_ty = if ret_tys.is_empty() {
            "void".to_string()
        } else if ret_tys.len() == 1 {
            ret_tys[0].to_string()
        } else {
            format!("{{ {} }}", ret_tys.join(", "))
        };

        writeln!(
            ir,
            "define dso_local void @\"#__c86_enter_shape_{sid}\"(ptr %state, ptr %body_fn) uwtable {{"
        )
        .unwrap();
        writeln!(ir, "entry:").unwrap();

        let mut call_args: Vec<String> = Vec::with_capacity(param_tys.len());
        call_args.push("ptr %state".to_string());

        for &r in &pg {
            let off = (r as usize) * 8;
            writeln!(ir, "  %pg_p{r} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
            writeln!(ir, "  %pg_v{r} = load i64, ptr %pg_p{r}, align 8").unwrap();
            call_args.push(format!("i64 %pg_v{r}"));
        }
        for &x in &px {
            let off = 192 + (x as usize) * 16;
            writeln!(ir, "  %px_p{x} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
            writeln!(ir, "  %px_v{x} = load <2 x i64>, ptr %px_p{x}, align 16").unwrap();
            call_args.push(format!("<2 x i64> %px_v{x}"));
        }

        if ret_tys.is_empty() {
            if sid == SHAPE_ID_GENERIC {
                // Shape 31 dispatches generic `void(ptr %state)` entry wrappers (standard ARM64EC ccc).
                writeln!(ir, "  call void %body_fn({})", call_args.join(", ")).unwrap();
            } else {
                let cc = crate::aot_cc_ir();
                writeln!(ir, "  call {cc} void %body_fn({})", call_args.join(", ")).unwrap();
            }
        } else {
            writeln!(
                ir,
                "  %res = call {} {ret_ty} %body_fn({})", crate::aot_cc_ir(),
                call_args.join(", ")
            )
            .unwrap();
            if ret_tys.len() == 1 {
                if let Some(&r) = rg.first() {
                    let off = (r as usize) * 8;
                    writeln!(ir, "  %rg_p{r} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
                    writeln!(ir, "  store i64 %res, ptr %rg_p{r}, align 8").unwrap();
                } else if let Some(&x) = rx.first() {
                    let off = 192 + (x as usize) * 16;
                    writeln!(ir, "  %rx_p{x} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
                    writeln!(ir, "  store <2 x i64> %res, ptr %rx_p{x}, align 16").unwrap();
                }
            } else {
                let mut field_idx = 0usize;
                for &r in &rg {
                    let off = (r as usize) * 8;
                    writeln!(ir, "  %rg_v{r} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                    writeln!(ir, "  %rg_p{r} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
                    writeln!(ir, "  store i64 %rg_v{r}, ptr %rg_p{r}, align 8").unwrap();
                    field_idx += 1;
                }
                for &x in &rx {
                    let off = 192 + (x as usize) * 16;
                    writeln!(ir, "  %rx_v{x} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                    writeln!(ir, "  %rx_p{x} = getelementptr inbounds i8, ptr %state, i64 {off}").unwrap();
                    writeln!(ir, "  store <2 x i64> %rx_v{x}, ptr %rx_p{x}, align 16").unwrap();
                    field_idx += 1;
                }
            }
        }
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();
    }

    ir
}

/// Serialize a `.c86meta` v2 section using the unified 32-byte `C86MetaV2Header`,
/// 32-entry `[u64; 32]` `SHAPE_TRAMPOLINES` table, and sorted 12-byte `C86MetaEntry` array
/// (resolves Unknown #58: matches `frontends/frontend-arm64ec/src/aot_loader.rs` byte-for-byte).
pub fn pack_c86meta_v2(
    guest_image_base: u64,
    guest_image_size: u64,
    global_flags: u32,
    shape_trampolines: &[u64; SHAPE_TRAMPOLINE_COUNT],
    entries: &mut [C86MetaEntry],
) -> Vec<u8> {
    entries.sort_by_key(|e| e.guest_rva);
    let hdr = C86MetaV2Header {
        magic: C86_META_MAGIC,
        version: C86_META_VERSION_V2,
        guest_image_base,
        guest_image_size,
        entry_count: entries.len() as u32,
        flags: global_flags,
    };
    let mut out = Vec::with_capacity(32 + SHAPE_TRAMPOLINE_COUNT * 8 + entries.len() * 12);
    out.extend_from_slice(&hdr.magic.to_le_bytes());
    out.extend_from_slice(&hdr.version.to_le_bytes());
    out.extend_from_slice(&hdr.guest_image_base.to_le_bytes());
    out.extend_from_slice(&hdr.guest_image_size.to_le_bytes());
    out.extend_from_slice(&hdr.entry_count.to_le_bytes());
    out.extend_from_slice(&hdr.flags.to_le_bytes());
    for &ptr in shape_trampolines {
        out.extend_from_slice(&ptr.to_le_bytes());
    }
    for e in entries.iter() {
        out.extend_from_slice(&e.guest_rva.to_le_bytes());
        out.extend_from_slice(&e.aot_body_rva.to_le_bytes());
        out.push(e.shape_id);
        out.push(e.flags);
        out.extend_from_slice(&e.param_ret_desc.to_le_bytes());
    }
    out
}

/// Convenience wrapper for `pack_c86meta_v2` with zeroed image metadata (for offline audits/tests).
pub fn pack_c86meta(entries: &mut [C86MetaEntry]) -> Vec<u8> {
    let trampolines = [0u64; SHAPE_TRAMPOLINE_COUNT];
    pack_c86meta_v2(0, 0, 0, &trampolines, entries)
}

/// Emit LLVM `module asm` defining the COFF `.c86meta` v2 section with:
/// - 32-byte `C86MetaV2Header` (`magic="C86M"`, `version=2`, `guest_image_base`, `guest_image_size`, `entry_count`, `flags`)
/// - 32-entry `[ptr; 32]` `SHAPE_TRAMPOLINES` table (`.quad "#__c86_enter_shape_<i>"` or `.quad 0`)
/// - Sorted 12-byte `C86MetaEntryV2` array using COFF `.rva "#sym"` (zero `.reloc` entries per function!).
pub fn emit_c86meta_v2_module_asm(
    guest_image_base: u64,
    guest_image_size: u64,
    global_flags: u32,
    used_shapes: &BTreeSet<u8>,
    entries: &[(u32, Option<&str>, u8, u8, u16)],
) -> String {
    let mut asm = String::with_capacity(2048 + entries.len() * 96);
    writeln!(asm, r#"module asm ".section .c86meta,\22dr\22""#).unwrap();
    writeln!(asm, r#"module asm ".p2align 3""#).unwrap();
    writeln!(asm, r#"module asm "__c86_meta_v2_start:""#).unwrap();
    writeln!(asm, r#"module asm ".long {C86_META_MAGIC}""#).unwrap();
    writeln!(asm, r#"module asm ".long {C86_META_VERSION_V2}""#).unwrap();
    writeln!(asm, r#"module asm ".quad {guest_image_base}""#).unwrap();
    writeln!(asm, r#"module asm ".quad {guest_image_size}""#).unwrap();
    writeln!(asm, r#"module asm ".long {}""#, entries.len() as u32).unwrap();
    writeln!(asm, r#"module asm ".long {global_flags}""#).unwrap();
    for sid in 0u8..(SHAPE_TRAMPOLINE_COUNT as u8) {
        if used_shapes.contains(&sid) {
            writeln!(asm, r##"module asm ".quad \22#__c86_enter_shape_{sid}\22""##).unwrap();
        } else {
            writeln!(asm, r#"module asm ".quad 0""#).unwrap();
        }
    }
    for &(guest_rva, sym_opt, shape_id, flags, param_ret_desc) in entries {
        writeln!(asm, r#"module asm ".long {guest_rva}""#).unwrap();
        if let Some(sym) = sym_opt {
            writeln!(asm, r##"module asm ".rva \22#{sym}\22""##).unwrap();
        } else {
            writeln!(asm, r#"module asm ".long 0""#).unwrap();
        }
        writeln!(asm, r#"module asm ".byte {shape_id}, {flags}""#).unwrap();
        writeln!(asm, r#"module asm ".short {param_ret_desc}""#).unwrap();
    }
    asm
}

/// Phase 5 / Tier 7 `.c86st` magic (`"C86S"` little-endian).
pub const C86_ST_MAGIC: u32 = 0x5336_3843;
/// Phase 5 / Tier 7 `.c86st` version 1.
pub const C86_ST_VERSION_V1: u32 = 1;

/// Emit LLVM `module asm` defining the optional read-only COFF `.c86st` v1 section:
/// - 16-byte header: `magic="C86S"`, `version=1`, `entry_count`, `reserved=0`
/// - Sorted 8-byte entries `(meta_idx: u32, st_body_rva: u32)` using COFF `.rva "#sym"`
///   (zero `.reloc` entries per dual-versioned function).
pub fn emit_c86st_module_asm(entries: &[(u32, &str)]) -> String {
    let mut sorted: Vec<(u32, &str)> = entries.to_vec();
    sorted.sort_by_key(|&(meta_idx, _)| meta_idx);
    let mut asm = String::with_capacity(512 + sorted.len() * 64);
    writeln!(asm, r#"module asm ".section .c86st,\22dr\22""#).unwrap();
    writeln!(asm, r#"module asm ".p2align 3""#).unwrap();
    writeln!(asm, r#"module asm "__c86_st_v1_start:""#).unwrap();
    writeln!(asm, r#"module asm ".long {C86_ST_MAGIC}""#).unwrap();
    writeln!(asm, r#"module asm ".long {C86_ST_VERSION_V1}""#).unwrap();
    writeln!(asm, r#"module asm ".long {}""#, sorted.len() as u32).unwrap();
    writeln!(asm, r#"module asm ".long 0""#).unwrap();
    for (meta_idx, sym) in sorted {
        writeln!(asm, r#"module asm ".long {meta_idx}""#).unwrap();
        writeln!(asm, r##"module asm ".rva \22#{sym}\22""##).unwrap();
    }
    asm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_shared_trampolines_compiles_with_zero_forbidden_regs() {
        let mut used = BTreeSet::new();
        used.insert(0);
        used.insert(1);
        used.insert(4);
        used.insert(31);
        let ir = emit_shared_shape_trampolines_ir(&used);
        assert!(ir.contains("#__c86_enter_shape_0"));
        assert!(ir.contains("#__c86_enter_shape_1"));
        assert!(ir.contains("#__c86_enter_shape_4"));
        assert!(ir.contains("#__c86_enter_shape_31"));
        // Verify LLVM 21 compiles the shared trampolines cleanly at -O2 for ARM64EC.
        let full_ir = format!(
            "target datalayout = \"e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
             target triple = \"arm64ec-pc-windows-msvc\"\n\n{ir}"
        );
        aot_llvm_sys::init_aarch64();
        let res = aot_llvm_sys::compile_ir(
            &full_ir,
            "arm64ec-pc-windows-msvc",
            "generic",
            "+lse",
            2,
        );
        assert!(res.is_ok(), "LLVM 21 compile failed: {:?}", res.err());
    }

    #[test]
    fn test_pack_c86meta_sorts_and_packs_12b_entries() {
        let mut entries = vec![
            C86MetaEntry { guest_rva: 0x2000, aot_body_rva: 0x5000, shape_id: 4, flags: 1, param_ret_desc: 0x0202 },
            C86MetaEntry { guest_rva: 0x1000, aot_body_rva: 0x4000, shape_id: 0, flags: 3, param_ret_desc: 0x0205 },
        ];
        let mut tramps = [0u64; SHAPE_TRAMPOLINE_COUNT];
        tramps[0] = 0x18000_1100;
        tramps[4] = 0x18000_1200;
        let blob = pack_c86meta_v2(0x14000_0000, 0x20000, 1, &tramps, &mut entries);
        assert_eq!(&blob[0..4], b"C86M");
        assert_eq!(u32::from_le_bytes(blob[4..8].try_into().unwrap()), 2); // version 2
        assert_eq!(u64::from_le_bytes(blob[8..16].try_into().unwrap()), 0x14000_0000);
        assert_eq!(u64::from_le_bytes(blob[16..24].try_into().unwrap()), 0x20000);
        assert_eq!(u32::from_le_bytes(blob[24..28].try_into().unwrap()), 2); // entry_count
        assert_eq!(u32::from_le_bytes(blob[28..32].try_into().unwrap()), 1); // flags
        assert_eq!(u64::from_le_bytes(blob[32..40].try_into().unwrap()), 0x18000_1100);
        assert_eq!(u64::from_le_bytes(blob[32 + 4 * 8..32 + 5 * 8].try_into().unwrap()), 0x18000_1200);
        let entries_off = 32 + SHAPE_TRAMPOLINE_COUNT * 8;
        assert_eq!(blob.len(), entries_off + 2 * 12);
        assert_eq!(u32::from_le_bytes(blob[entries_off..entries_off + 4].try_into().unwrap()), 0x1000);
        assert_eq!(u32::from_le_bytes(blob[entries_off + 12..entries_off + 16].try_into().unwrap()), 0x2000);
    }
}
