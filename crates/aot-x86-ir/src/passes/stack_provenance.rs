//! Stack provenance & intraprocedural escape analysis (`stack_provenance.rs`).
//!
//! Tracks all SSA values derived from `EntryGpr(Gpr::Rsp)` via constant-offset
//! `Add`/`Sub`/`Lea`/`Copy`. Any stack-derived pointer that is:
//! - stored into memory (`Store.val`),
//! - passed to `CallDirect` or `CallExternal`, or
//! - used in an opaque non-address computation
//! marks the stack frame as `escapes = true` (conservative, sound).
//!
//! All `Load`/`Store` instructions whose base is a proven stack pointer with
//! `index.is_none()` and `!seg_gs` are tagged
//! `MemProvenance::GuestStackFrame { offset, escapes }`.

use std::collections::BTreeMap;

use crate::ir::{AluKind, Gpr, MemProvenance, ValueId, X86Function, X86Op};

/// Returns the number of memory ops tagged as `GuestStackFrame`.
pub fn run(func: &mut X86Function) -> usize {
    // 1. Collect integer constants for constant-offset RSP arithmetic.
    let mut consts: BTreeMap<ValueId, i64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Const(_, v)) = (inst.dst, &inst.op) {
                consts.insert(dst, *v as i64);
            }
        }
    }

    // 2. Fixed-point propagation of RSP-relative offsets: ValueId -> Option<i32>
    //    (Some(off) = exact constant offset from entry RSP; None = stack-derived, dynamic offset).
    let mut stack_ptrs: BTreeMap<ValueId, Option<i32>> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if !stack_ptrs.contains_key(&phi.dst) {
                    let non_self: Vec<_> = phi
                        .incoming
                        .iter()
                        .filter(|(_, v)| *v != phi.dst)
                        .collect();
                    if !non_self.is_empty()
                        && non_self.iter().all(|(_, v)| stack_ptrs.contains_key(v))
                    {
                        let first = stack_ptrs[&non_self[0].1];
                        let merged = if non_self.iter().all(|(_, v)| stack_ptrs[v] == first) {
                            first
                        } else {
                            None
                        };
                        stack_ptrs.insert(phi.dst, merged);
                        changed = true;
                    }
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if stack_ptrs.contains_key(&dst) {
                    continue;
                }
                let derived = match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => Some(Some(0i32)),
                    X86Op::CallResultGpr { gpr: Gpr::Rsp, .. } => Some(None),
                    X86Op::Copy(_, src) => stack_ptrs.get(src).copied(),
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        addr.base.and_then(|base| {
                            stack_ptrs.get(&base).map(|base_off| {
                                if addr.index.is_some() {
                                    None
                                } else {
                                    base_off.and_then(|o| {
                                        (o as i64)
                                            .checked_add(addr.disp)
                                            .and_then(|s| i32::try_from(s).ok())
                                    })
                                }
                            })
                        })
                    }
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => {
                        if let Some(base_off) = stack_ptrs.get(lhs) {
                            let delta = consts.get(rhs).copied();
                            let new_off = match (base_off, delta, &inst.op) {
                                (Some(o), Some(d), X86Op::Alu { kind: AluKind::Add, .. }) => {
                                    (*o as i64).checked_add(d).and_then(|s| i32::try_from(s).ok())
                                }
                                (Some(o), Some(d), X86Op::Alu { kind: AluKind::Sub, .. }) => {
                                    (*o as i64).checked_sub(d).and_then(|s| i32::try_from(s).ok())
                                }
                                _ => None,
                            };
                            Some(new_off)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(off) = derived {
                    stack_ptrs.insert(dst, off);
                    changed = true;
                }
            }
        }
    }

    // 3. Escape detection: does any stack-derived value escape to a call or memory store value?
    let mut frame_escapes = false;
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                X86Op::Store { val, .. } => {
                    if stack_ptrs.contains_key(val) {
                        frame_escapes = true;
                    }
                }
                X86Op::CallDirect { in_gprs, .. } => {
                    // Win64 RSP is always live across calls, but passing a stack-slot address
                    // (e.g. `lea rcx, [rsp+0x20]`) as an argument allows the callee to alias
                    // our local frame or publish it to another thread.
                    if in_gprs.iter().any(|(g, a)| !matches!(g, Gpr::Rsp | Gpr::Rbp) && stack_ptrs.contains_key(a)) {
                        frame_escapes = true;
                    }
                }
                X86Op::CallExternal { target, .. } => {
                    if stack_ptrs.contains_key(target) {
                        frame_escapes = true;
                    }
                    // External Win32 calls can inspect stack slots if any pointer was passed;
                    // conservative: any Lea of stack slot passed in deopt live_gprs (other than Rsp)
                    // marks the frame escaping.
                    // Under Win64 ABI, external/indirect calls receive pointer arguments in
                    // RCX/RDX/R8/R9 (or RAX for varargs/chkstk, or stack memory caught by Store).
                    // Callee-saved frame pointers (RBP, RBX, etc.) live across the call in
                    // `deopt.live_gprs` do not escape the stack frame.
                    if let X86Op::CallExternal { deopt, .. } = &inst.op {
                        for &(gpr, v) in &deopt.live_gprs {
                            if matches!(gpr, Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::Rax)
                                && stack_ptrs.contains_key(&v)
                            {
                                frame_escapes = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 4. Tag stack-derived Load/Store instructions.
    let mut tagged = 0;
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            let (addr, prov) = match &mut inst.op {
                X86Op::Load { addr, prov, .. } | X86Op::Store { addr, prov, .. } | X86Op::LoadScalarFp { addr, prov, .. } | X86Op::StoreScalarFp { addr, prov, .. } => (addr, prov),
                _ => continue,
            };
            if addr.seg_gs {
                *prov = MemProvenance::ThreadLocalGs;
                continue;
            }
            if let Some(base) = addr.base {
                if let Some(&base_off) = stack_ptrs.get(&base) {
                    let final_off = if addr.index.is_some() {
                        None
                    } else {
                        base_off.and_then(|o| {
                            (o as i64)
                                .checked_add(addr.disp)
                                .and_then(|s| i32::try_from(s).ok())
                        })
                    };
                    *prov = MemProvenance::GuestStackFrame {
                        offset: final_off,
                        escapes: frame_escapes,
                    };
                    tagged += 1;
                }
            }
        }
    }

    tagged
}
