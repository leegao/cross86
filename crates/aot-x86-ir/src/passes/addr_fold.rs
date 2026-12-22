//! CISC addressing-mode folding pass (`addr_fold.rs`).
//!
//! Folds simple `Lea(AddrExpr)` definitions and `Add(base, Const / Shl(idx, 1..3))`
//! chains (P0.7) into downstream `Load`/`Store` `AddrExpr`s without losing
//! `MemProvenance`, recovering `[base + idx*scale + disp]` directly in x86-SSA
//! before LLVM lowering so AArch64 ISel can fold `lsl` + `add` into `[xBase, xIdx, lsl #s]`.

use std::collections::BTreeMap;

use crate::ir::{AddrExpr, AluKind, ValueId, Width, X86Function, X86Op};

/// Returns the number of address expressions folded.
pub fn run(func: &mut X86Function) -> usize {
    // Collect simple Lea, Const, Shl(W64, 1..=3), and Add(W64) definitions across the function.
    // SSA guarantees single-def per ValueId.
    let mut lea_defs: BTreeMap<ValueId, AddrExpr> = BTreeMap::new();
    let mut const_defs: BTreeMap<ValueId, i64> = BTreeMap::new();
    let mut shl_defs: BTreeMap<ValueId, (ValueId, u8)> = BTreeMap::new();
    let mut add_defs: BTreeMap<ValueId, (ValueId, ValueId)> = BTreeMap::new();

    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            match &inst.op {
                X86Op::Lea(addr) => {
                    lea_defs.insert(dst, addr.clone());
                }
                X86Op::Const(_, imm) => {
                    const_defs.insert(dst, *imm as i64);
                }
                X86Op::Shift {
                    kind: AluKind::Shl,
                    width: Width::W64,
                    val,
                    count,
                    ..
                } => {
                    if let Some(&c) = const_defs.get(count) {
                        if (1..=3).contains(&c) {
                            shl_defs.insert(dst, (*val, 1u8 << (c as u8)));
                        }
                    }
                }
                X86Op::Alu {
                    kind: AluKind::Add,
                    width: Width::W64,
                    lhs,
                    rhs: Some(rhs),
                    ..
                } => {
                    add_defs.insert(dst, (*lhs, *rhs));
                }
                _ => {}
            }
        }
    }

    // Also synthesize Lea-equivalent AddrExprs for `Add(base, Const)` and
    // `Add(base, Shl(idx, 1..=3))` (P0.7).
    for (&dst, &(lhs, rhs)) in &add_defs {
        if lea_defs.contains_key(&dst) {
            continue;
        }
        if let Some(&c) = const_defs.get(&rhs) {
            lea_defs.insert(
                dst,
                AddrExpr {
                    base: Some(lhs),
                    index: None,
                    disp: c,
                    seg_gs: false,
                    rip_rel: false,
                },
            );
        } else if let Some(&c) = const_defs.get(&lhs) {
            lea_defs.insert(
                dst,
                AddrExpr {
                    base: Some(rhs),
                    index: None,
                    disp: c,
                    seg_gs: false,
                    rip_rel: false,
                },
            );
        } else if let Some(&(idx, scale)) = shl_defs.get(&rhs) {
            lea_defs.insert(
                dst,
                AddrExpr {
                    base: Some(lhs),
                    index: Some((idx, scale)),
                    disp: 0,
                    seg_gs: false,
                    rip_rel: false,
                },
            );
        } else if let Some(&(idx, scale)) = shl_defs.get(&lhs) {
            lea_defs.insert(
                dst,
                AddrExpr {
                    base: Some(rhs),
                    index: Some((idx, scale)),
                    disp: 0,
                    seg_gs: false,
                    rip_rel: false,
                },
            );
        }
    }

    let mut folded = 0;
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            let addr_opt = match &mut inst.op {
                X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. } => Some(addr),
                _ => None,
            };
            if let Some(addr) = addr_opt {
                if addr.index.is_none() && !addr.seg_gs && !addr.rip_rel {
                    if let Some(base_v) = addr.base {
                        if let Some(lea_addr) = lea_defs.get(&base_v) {
                            if !lea_addr.seg_gs && !lea_addr.rip_rel {
                                if let Some(new_disp) = addr.disp.checked_add(lea_addr.disp) {
                                    addr.base = lea_addr.base;
                                    addr.index = lea_addr.index;
                                    addr.disp = new_disp;
                                    folded += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    folded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, BlockId, Gpr, MemOrder, MemProvenance, MemType, Terminator, X86Inst};

    #[test]
    fn v49_p07_folds_shl_add_into_load_addr() {
        // shl rdx, 2; add rcx, rdx; mov eax, [rcx] -> Load { base: rcx, index: (rdx, 4), disp: 0 }
        let mut func = X86Function::new("fold_shl_add", 0x14000_1000);
        let v_rcx = func.alloc_value();
        let v_rdx = func.alloc_value();
        let v_two = func.alloc_value();
        let v_shl = func.alloc_value();
        let v_add = func.alloc_value();
        let v_ld = func.alloc_value();
        let v_rsp = func.alloc_value();
        func.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x14000_1000,
            phis: Vec::new(),
            flag_phis: Vec::new(),
            insts: vec![
                X86Inst { dst: Some(v_rcx), dst_width: Some(Width::W64), flag_def: None, op: X86Op::EntryGpr(Gpr::Rcx), guest_rip: 0x14000_1000 },
                X86Inst { dst: Some(v_rdx), dst_width: Some(Width::W64), flag_def: None, op: X86Op::EntryGpr(Gpr::Rdx), guest_rip: 0x14000_1000 },
                X86Inst { dst: Some(v_rsp), dst_width: Some(Width::W64), flag_def: None, op: X86Op::EntryGpr(Gpr::Rsp), guest_rip: 0x14000_1000 },
                X86Inst { dst: Some(v_two), dst_width: Some(Width::W64), flag_def: None, op: X86Op::Const(Width::W64, 2), guest_rip: 0x14000_1000 },
                X86Inst { dst: Some(v_shl), dst_width: Some(Width::W64), flag_def: None, op: X86Op::Shift { kind: AluKind::Shl, width: Width::W64, val: v_rdx, count: v_two, prev_flags: None, flag_needed: false }, guest_rip: 0x14000_1004 },
                X86Inst { dst: Some(v_add), dst_width: Some(Width::W64), flag_def: None, op: X86Op::Alu { kind: AluKind::Add, width: Width::W64, lhs: v_rcx, rhs: Some(v_shl), carry_in: None, flag_needed: false }, guest_rip: 0x14000_1008 },
                X86Inst {
                    dst: Some(v_ld),
                    dst_width: Some(Width::W32),
                    flag_def: None,
                    op: X86Op::Load {
                        ty: MemType::I32,
                        addr: AddrExpr { base: Some(v_add), index: None, disp: 0, seg_gs: false, rip_rel: false },
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    guest_rip: 0x14000_100b,
                },
            ],
            term: Terminator::Ret { ret_val: Some(v_ld), rsp_out: v_rsp, out_gprs: vec![(Gpr::Rax, v_ld)], out_xmms: vec![] },
        });
        let folded = run(&mut func);
        assert_eq!(folded, 1);
        match &func.blocks[0].insts[6].op {
            X86Op::Load { addr, .. } => {
                assert_eq!(addr.base, Some(v_rcx));
                assert_eq!(addr.index, Some((v_rdx, 4)));
                assert_eq!(addr.disp, 0);
            }
            other => panic!("expected Load, got {other:?}"),
        }
    }
}
