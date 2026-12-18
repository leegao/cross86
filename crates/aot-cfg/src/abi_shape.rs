//! Phase 3.1 / 3.3: `AbiShape`, 32 Canonical Signature Shapes, and Compact `.c86meta`.
//!
//! Replaces per-function entry wrapper thunks (`1,631` insns on `AIO-Graphics-Test.exe`,
//! `1,166` insns on `KittyToy.exe`) with at most 32 shared signature-shape trampolines
//! (`__c86_enter_shape_0..31`) emitted once per `.aot.dll` plus a 12-byte `.c86meta` entry
//! per function.

use crate::liveness::FastAbiSpec;

/// Compact 12-byte `.c86meta` entry stored in read-only `.rdata` (Phase 3.3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct C86MetaEntry {
    pub guest_rva: u32,
    pub aot_body_rva: u32,
    pub shape_id: u8,
    pub flags: u8,
    pub param_ret_desc: u16,
}

const _: () = assert!(std::mem::size_of::<C86MetaEntry>() == 12);

/// `.c86meta` section magic (`"C86M"` little-endian).
pub const C86_META_MAGIC: u32 = 0x4D36_3843;
/// `.c86meta` v2 format version (32B header + `[u64; 32]` shape trampolines + 12B entries).
pub const C86_META_VERSION_V2: u32 = 2;
/// Fixed number of canonical signature-shape trampoline slots in `.c86meta` v2.
pub const SHAPE_TRAMPOLINE_COUNT: usize = 32;

/// Unified 32-byte `.c86meta` v2 header shared between `trampolines.rs` and `aot_loader.rs`
/// (resolves Unknown #58).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct C86MetaV2Header {
    pub magic: u32,
    pub version: u32,
    pub guest_image_base: u64,
    pub guest_image_size: u64,
    pub entry_count: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<C86MetaV2Header>() == 32);

pub const C86_META_FLAG_RAI_SAFE: u8 = 1 << 0;
pub const C86_META_FLAG_PDATA_VERIFIED: u8 = 1 << 1;
pub const C86_META_FLAG_HAS_DEOPT: u8 = 1 << 2;
pub const C86_META_FLAG_NEEDS_CTX_PTR: u8 = 1 << 3;

/// Concrete register-passing shape for a function body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbiShape {
    pub shape_id: u8,
    pub param_gprs: u16,
    pub param_xmms: u16,
    pub ret_gprs: u16,
    pub ret_xmms: u16,
    pub needs_ctx_ptr: bool,
    pub param_ret_desc: u16,
}

pub const SHAPE_ID_GENERIC: u8 = 31;

/// Canonical shape table (`0..=30` hot Win64/x64 shapes; `31` = generic `%state`-only fallback).
///
/// Each shape defines the exact GPR/XMM register bitmasks marshaled by `__c86_enter_shape_<id>`
/// when transitioning from `MiniGuestState*` into the AOT function body.
/// Bit index = x86-64 register number (`0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..15=R8..R15`).
pub struct ShapeDef {
    pub id: u8,
    pub name: &'static str,
    pub param_gprs: u16,
    pub param_xmms: u16,
    pub ret_gprs: u16,
    pub ret_xmms: u16,
}

const R_RAX: u16 = 1 << 0;
const R_RCX: u16 = 1 << 1;
const R_RDX: u16 = 1 << 2;
const R_RSP: u16 = 1 << 4;
const R_R8: u16 = 1 << 8;
const R_R9: u16 = 1 << 9;
const R_R10: u16 = 1 << 10;
const R_R11: u16 = 1 << 11;

const X_0: u16 = 1 << 0;
const X_1: u16 = 1 << 1;
const X_2: u16 = 1 << 2;
const X_3: u16 = 1 << 3;
const X_4: u16 = 1 << 4;
const X_5: u16 = 1 << 5;

pub const CANONICAL_SHAPES: [ShapeDef; 32] = [
    // 0: Win64 standard Int4 -> RAX, RSP
    ShapeDef { id: 0, name: "win64_int4_ret_rax", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 1: Win64 Int4 + FP4 -> RAX, RSP, XMM0
    ShapeDef { id: 1, name: "win64_int4_fp4_ret_rax_x0", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 },
    // 2: Leaf void/0-arg (RSP) -> (RSP)
    ShapeDef { id: 2, name: "leaf_rsp_only", param_gprs: R_RSP, param_xmms: 0, ret_gprs: R_RSP, ret_xmms: 0 },
    // 3: Leaf 0-arg -> RAX, RSP
    ShapeDef { id: 3, name: "leaf_0arg_ret_rax", param_gprs: R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 4: 1-arg (RCX, RSP) -> (RAX, RSP)
    ShapeDef { id: 4, name: "int1_ret_rax", param_gprs: R_RCX | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 5: 1-arg (RCX, RSP) -> (RSP)
    ShapeDef { id: 5, name: "int1_ret_void", param_gprs: R_RCX | R_RSP, param_xmms: 0, ret_gprs: R_RSP, ret_xmms: 0 },
    // 6: 2-arg (RCX, RDX, RSP) -> (RAX, RSP)
    ShapeDef { id: 6, name: "int2_ret_rax", param_gprs: R_RCX | R_RDX | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 7: 2-arg (RCX, RDX, RSP) -> (RSP)
    ShapeDef { id: 7, name: "int2_ret_void", param_gprs: R_RCX | R_RDX | R_RSP, param_xmms: 0, ret_gprs: R_RSP, ret_xmms: 0 },
    // 8: 3-arg (RCX, RDX, R8, RSP) -> (RAX, RSP)
    ShapeDef { id: 8, name: "int3_ret_rax", param_gprs: R_RCX | R_RDX | R_R8 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 9: 3-arg (RCX, RDX, R8, RSP) -> (RSP)
    ShapeDef { id: 9, name: "int3_ret_void", param_gprs: R_RCX | R_RDX | R_R8 | R_RSP, param_xmms: 0, ret_gprs: R_RSP, ret_xmms: 0 },
    // 10: 4-arg (RCX, RDX, R8, R9, RSP) -> (RSP)
    ShapeDef { id: 10, name: "int4_ret_void", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: 0, ret_gprs: R_RSP, ret_xmms: 0 },
    // 11: FP1 (XMM0, RSP) -> (XMM0, RSP)
    ShapeDef { id: 11, name: "fp1_ret_x0", param_gprs: R_RSP, param_xmms: X_0, ret_gprs: R_RSP, ret_xmms: X_0 },
    // 12: FP2 (XMM0, XMM1, RSP) -> (XMM0, RSP)
    ShapeDef { id: 12, name: "fp2_ret_x0", param_gprs: R_RSP, param_xmms: X_0 | X_1, ret_gprs: R_RSP, ret_xmms: X_0 },
    // 13: FP4 (XMM0..3, RSP) -> (XMM0, RSP)
    ShapeDef { id: 13, name: "fp4_ret_x0", param_gprs: R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3, ret_gprs: R_RSP, ret_xmms: X_0 },
    // 14: Int1+FP1 (RCX, XMM0, RSP) -> (RAX, XMM0, RSP)
    ShapeDef { id: 14, name: "int1_fp1_ret_both", param_gprs: R_RCX | R_RSP, param_xmms: X_0, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 },
    // 15: Int2+FP2 (RCX, RDX, XMM0..1, RSP) -> (RAX, XMM0, RSP)
    ShapeDef { id: 15, name: "int2_fp2_ret_both", param_gprs: R_RCX | R_RDX | R_RSP, param_xmms: X_0 | X_1, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 },
    // 16: Int4 + RAX in -> RAX, RDX, RSP
    ShapeDef { id: 16, name: "int4_rax_ret_rax_rdx", param_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RDX | R_RSP, ret_xmms: 0 },
    // 17: All Win64 volatile GPRs in -> all Win64 volatile GPRs out
    ShapeDef { id: 17, name: "win64_vol_gprs_all", param_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, ret_xmms: 0 },
    // 18: Win64 volatile GPRs + XMM0..3
    ShapeDef { id: 18, name: "win64_vol_gprs_fp4", param_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3, ret_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, ret_xmms: X_0 | X_1 | X_2 | X_3 },
    // 19: Win64 volatile GPRs + XMM0..5
    ShapeDef { id: 19, name: "win64_vol_gprs_fp6", param_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3 | X_4 | X_5, ret_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, ret_xmms: X_0 | X_1 | X_2 | X_3 | X_4 | X_5 },
    // 20: Int1 -> RAX, RDX, RSP (128-bit return / divmod)
    ShapeDef { id: 20, name: "int1_ret_rax_rdx", param_gprs: R_RCX | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RDX | R_RSP, ret_xmms: 0 },
    // 21: Int2 -> RAX, RDX, RSP
    ShapeDef { id: 21, name: "int2_ret_rax_rdx", param_gprs: R_RCX | R_RDX | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RDX | R_RSP, ret_xmms: 0 },
    // 22: Int4 -> RAX, RCX, RDX, RSP (clobbers arg regs)
    ShapeDef { id: 22, name: "int4_ret_rax_rcx_rdx", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RCX | R_RDX | R_RSP, ret_xmms: 0 },
    // 23: Int4 -> RAX, RCX, RDX, R8, R9, RSP
    ShapeDef { id: 23, name: "int4_ret_args_rax", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, ret_xmms: 0 },
    // 24: Int4 + FP2 -> RAX, XMM0..1, RSP
    ShapeDef { id: 24, name: "int4_fp2_ret_both", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: X_0 | X_1, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 | X_1 },
    // 25: Int4 + FP4 -> RAX, XMM0..3, RSP
    ShapeDef { id: 25, name: "int4_fp4_ret_all", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 | X_1 | X_2 | X_3 },
    // 26: FP6 (XMM0..5, RSP) -> (XMM0..5, RSP)
    ShapeDef { id: 26, name: "fp6_all", param_gprs: R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3 | X_4 | X_5, ret_gprs: R_RSP, ret_xmms: X_0 | X_1 | X_2 | X_3 | X_4 | X_5 },
    // 27: Int2 + FP4 -> RAX, RCX, RDX, XMM0..3, RSP
    ShapeDef { id: 27, name: "int2_fp4_ret_mixed", param_gprs: R_RCX | R_RDX | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3, ret_gprs: R_RAX | R_RCX | R_RDX | R_RSP, ret_xmms: X_0 | X_1 | X_2 | X_3 },
    // 28: Int4 + R10/R11 -> RAX, RSP
    ShapeDef { id: 28, name: "int6_vol_ret_rax", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_R10 | R_R11 | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 29: RAX + RSP -> RAX + RSP (internal helper)
    ShapeDef { id: 29, name: "rax_rsp_only", param_gprs: R_RAX | R_RSP, param_xmms: 0, ret_gprs: R_RAX | R_RSP, ret_xmms: 0 },
    // 30: Int4 + FP6 -> RAX, XMM0, RSP
    ShapeDef { id: 30, name: "int4_fp6_ret_rax_x0", param_gprs: R_RCX | R_RDX | R_R8 | R_R9 | R_RSP, param_xmms: X_0 | X_1 | X_2 | X_3 | X_4 | X_5, ret_gprs: R_RAX | R_RSP, ret_xmms: X_0 },
    // 31: Generic descriptor fallback (body reads/writes all registers via `MiniGuestState*`)
    ShapeDef { id: SHAPE_ID_GENERIC, name: "generic_state_ptr", param_gprs: 0, param_xmms: 0, ret_gprs: 0, ret_xmms: 0 },
];

fn regs_to_mask(regs: &[u8]) -> u16 {
    let mut m = 0u16;
    for &r in regs {
        if r < 16 {
            m |= 1u16 << r;
        }
    }
    m
}

/// Find the tightest canonical signature shape (`0..=30`) that covers `spec`'s required
/// parameter and return registers without excess overhead, or fall back to Shape 31.
pub fn classify_abi_shape(spec: &FastAbiSpec) -> AbiShape {
    let req_pg = regs_to_mask(&spec.param_gprs);
    let req_px = regs_to_mask(&spec.param_xmms);
    let req_rg = regs_to_mask(&spec.ret_gprs);
    let req_rx = regs_to_mask(&spec.ret_xmms);

    let mut best: Option<(u32, &ShapeDef)> = None;
    for def in &CANONICAL_SHAPES[..31] {
        if (req_pg & !def.param_gprs) == 0
            && (req_px & !def.param_xmms) == 0
            && (req_rg & !def.ret_gprs) == 0
            && (req_rx & !def.ret_xmms) == 0
        {
            let cost = def.param_gprs.count_ones()
                + def.param_xmms.count_ones() * 2
                + def.ret_gprs.count_ones()
                + def.ret_xmms.count_ones() * 2;
            if best.map_or(true, |(bc, _)| cost < bc) {
                best = Some((cost, def));
            }
        }
    }

    let def = best.map(|(_, d)| d).unwrap_or(&CANONICAL_SHAPES[SHAPE_ID_GENERIC as usize]);
    let desc = ((def.param_gprs.count_ones() as u16) & 0xF)
        | (((def.param_xmms.count_ones() as u16) & 0xF) << 4)
        | (((def.ret_gprs.count_ones() as u16) & 0xF) << 8)
        | (((def.ret_xmms.count_ones() as u16) & 0xF) << 12);

    AbiShape {
        shape_id: def.id,
        param_gprs: def.param_gprs,
        param_xmms: def.param_xmms,
        ret_gprs: def.ret_gprs,
        ret_xmms: def.ret_xmms,
        needs_ctx_ptr: def.id == SHAPE_ID_GENERIC || spec.needs_ctx_ptr,
        param_ret_desc: desc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_win64_int4_shape() {
        let mut spec = FastAbiSpec::default();
        spec.param_gprs = vec![1, 2, 4, 8, 9];
        spec.ret_gprs = vec![0, 4];
        let shape = classify_abi_shape(&spec);
        assert_eq!(shape.shape_id, 0);
        assert!(!shape.needs_ctx_ptr);
    }

    #[test]
    fn test_classify_callee_saved_overflow_falls_back_to_shape_31() {
        let mut spec = FastAbiSpec::default();
        spec.param_gprs = vec![1, 3, 4, 12]; // RBX + R12 not in volatile shapes
        spec.ret_gprs = vec![0, 4];
        let shape = classify_abi_shape(&spec);
        assert_eq!(shape.shape_id, SHAPE_ID_GENERIC);
        assert!(shape.needs_ctx_ptr);
    }
}
