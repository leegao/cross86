//! Checkpoint v50 (P1.2): Static `.rdata` indirect-call and vtable devirtualization.
//!
//! Promotes `X86Op::CallExternal { target, .. }` to `X86Op::CallDirect { target_va, .. }`
//! whenever `target` is loaded from a statically known read-only non-IAT `.rdata` slot
//! whose 64-bit value in the PE image is a known internal function VA (`rdata_fn_ptrs`).
//!
//! Handles both:
//! 1. Direct `.rdata` function-pointer loads (`call qword ptr [rip + slot]`), and
//! 2. Known-vtable indirect calls (`lea rax, [rip + vtable]; mov rcx, [rax + off]; call rcx`).

use std::collections::{BTreeMap, HashMap};

use crate::ir::{AluKind, MemType, ValueId, Width, X86Function, X86Op};

/// Rewrites statically resolvable `.rdata` `CallExternal` instructions into `CallDirect`.
/// Returns the number of indirect calls devirtualized in `func`.
pub fn devirtualize_rdata_calls(
    func: &mut X86Function,
    rdata_fn_ptrs: &BTreeMap<u64, u64>,
) -> usize {
    if rdata_fn_ptrs.is_empty() {
        return 0;
    }

    let mut const_i64: HashMap<ValueId, u64> = HashMap::new();
    let mut const_addr: HashMap<ValueId, u64> = HashMap::new();
    let mut const_fn_target: HashMap<ValueId, u64> = HashMap::new();

    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            match &inst.op {
                X86Op::Const(_, v) => {
                    const_i64.insert(dst, *v);
                }
                X86Op::Copy(Width::W64, src) => {
                    if let Some(&v) = const_i64.get(src) {
                        const_i64.insert(dst, v);
                    }
                    if let Some(&a) = const_addr.get(src) {
                        const_addr.insert(dst, a);
                    }
                    if let Some(&t) = const_fn_target.get(src) {
                        const_fn_target.insert(dst, t);
                    }
                }
                X86Op::Lea(addr) if !addr.seg_gs && addr.index.is_none() => {
                    if addr.rip_rel && addr.base.is_none() {
                        const_addr.insert(dst, addr.disp as u64);
                    } else if !addr.rip_rel {
                        if let Some(base) = addr.base {
                            if let Some(&base_va) = const_addr.get(&base) {
                                const_addr.insert(dst, base_va.wrapping_add(addr.disp as u64));
                            }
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
                    if let (Some(&base_va), Some(&off)) = (const_addr.get(lhs), const_i64.get(rhs)) {
                        const_addr.insert(dst, base_va.wrapping_add(off));
                    } else if let (Some(&off), Some(&base_va)) =
                        (const_i64.get(lhs), const_addr.get(rhs))
                    {
                        const_addr.insert(dst, base_va.wrapping_add(off));
                    }
                }
                X86Op::Load {
                    ty: MemType::I64,
                    addr,
                    ..
                } if !addr.seg_gs && addr.index.is_none() => {
                    let slot_va = if addr.rip_rel && addr.base.is_none() {
                        Some(addr.disp as u64)
                    } else if !addr.rip_rel {
                        addr.base
                            .and_then(|b| const_addr.get(&b).copied())
                            .map(|base_va| base_va.wrapping_add(addr.disp as u64))
                    } else {
                        None
                    };
                    if let Some(sva) = slot_va {
                        if let Some(&target_va) = rdata_fn_ptrs.get(&sva) {
                            const_fn_target.insert(dst, target_va);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if const_fn_target.is_empty() {
        return 0;
    }

    let mut devirt_count = 0usize;
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            let replacement = match &inst.op {
                X86Op::CallExternal {
                    target,
                    next_rip,
                    deopt,
                    in_xmms,
                } => const_fn_target.get(target).copied().map(|target_va| {
                    X86Op::CallDirect {
                        target_va,
                        next_rip: *next_rip,
                        in_gprs: deopt.live_gprs.clone(),
                        in_xmms: in_xmms.clone(),
                    }
                }),
                _ => None,
            };
            if let Some(new_op) = replacement {
                inst.op = new_op;
                devirt_count += 1;
            }
        }
    }
    devirt_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lift::{lift_function, LiftConfig};

    #[test]
    fn v50_p12_devirtualizes_rip_rel_rdata_slot_and_known_vtable() {
        // 0x140001000:
        //   sub rsp, 0x28
        //   lea rax, [rip + 0x1ff5]    ; 0x140003000 (vtable in .rdata)
        //   call qword ptr [rax + 0x10] ; slot 0x140003010 -> 0x140002000
        //   call qword ptr [rip + 0x1feb] ; slot 0x140003000 -> 0x140002100
        //   add rsp, 0x28
        //   ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,                   // sub rsp, 0x28        @ 0x1000..0x1004
            0x48, 0x8d, 0x05, 0xf5, 0x1f, 0x00, 0x00, // lea rax, [rip+0x1ff5]@ 0x1004..0x100b -> 0x3000
            0xff, 0x50, 0x10,                         // call [rax + 0x10]    @ 0x100b..0x100e -> slot 0x3010
            0xff, 0x15, 0xec, 0x1f, 0x00, 0x00,       // call [rip + 0x1fec]  @ 0x100e..0x1014 -> slot 0x3000
            0x48, 0x83, 0xc4, 0x28,                   // add rsp, 0x28
            0xc3,                                     // ret
        ];
        let mut func = lift_function("vtable_caller", 0x140001000, code, &LiftConfig::default()).unwrap();
        let mut rdata_fn_ptrs = BTreeMap::new();
        rdata_fn_ptrs.insert(0x140003010, 0x140002000);
        rdata_fn_ptrs.insert(0x140003000, 0x140002100);
        let n = devirtualize_rdata_calls(&mut func, &rdata_fn_ptrs);
        assert_eq!(n, 2, "both vtable call and rip-rel .rdata slot call must devirtualize");
        let direct_targets: Vec<u64> = func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match &i.op {
                X86Op::CallDirect { target_va, .. } => Some(*target_va),
                _ => None,
            })
            .collect();
        assert_eq!(direct_targets, vec![0x140002000, 0x140002100]);
    }
}
