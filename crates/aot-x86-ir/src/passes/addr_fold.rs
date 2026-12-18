//! CISC addressing-mode folding pass (`addr_fold.rs`).
//!
//! Folds simple `Lea(AddrExpr)` definitions into downstream `Load`/`Store`
//! `AddrExpr`s without losing `MemProvenance`, recovering `[base + idx*scale + disp]`
//! directly in x86-SSA before LLVM lowering.

use std::collections::BTreeMap;

use crate::ir::{AddrExpr, ValueId, X86Function, X86Op};

/// Returns the number of address expressions folded.
pub fn run(func: &mut X86Function) -> usize {
    // Collect simple Lea definitions across the function (SSA guarantees single-def).
    let mut lea_defs: BTreeMap<ValueId, AddrExpr> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Lea(addr)) = (inst.dst, &inst.op) {
                lea_defs.insert(dst, addr.clone());
            }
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
                if addr.index.is_none() && !addr.seg_gs {
                    if let Some(base_v) = addr.base {
                        if let Some(lea_addr) = lea_defs.get(&base_v) {
                            if !lea_addr.seg_gs {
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
