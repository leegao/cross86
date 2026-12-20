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
    // 1. Collect integer constants and pre-call RSP values for constant-offset RSP arithmetic.
    let mut consts: BTreeMap<ValueId, i64> = BTreeMap::new();
    let mut call_pre_rsp: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match (inst.dst, &inst.op) {
                (Some(dst), X86Op::Const(_, v)) => {
                    consts.insert(dst, *v as i64);
                }
                (Some(tok), X86Op::CallDirect { in_gprs, .. }) => {
                    if let Some(&(_, rsp_v)) = in_gprs.iter().find(|&&(g, _)| g == Gpr::Rsp) {
                        call_pre_rsp.insert(tok, rsp_v);
                    }
                }
                (Some(tok), X86Op::CallExternal { deopt, .. }) => {
                    if let Some(&(_, rsp_v)) = deopt.live_gprs.iter().find(|&&(g, _)| g == Gpr::Rsp) {
                        call_pre_rsp.insert(tok, rsp_v);
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Sound 2-phase stack-pointer propagation:
    //    Phase A: Mark every value that can originate from a non-stack source as `non_stack`
    //             and propagate to fixpoint (any Phi with a non-stack incoming edge is non-stack).
    //    Phase B: Propagate exact RSP-relative offsets (Some(off) / None) only across values
    //             proven NOT in `non_stack`, safely handling loop-carried RSP PHIs.
    let mut non_stack: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            let may_be_stack = matches!(
                &inst.op,
                X86Op::EntryGpr(Gpr::Rsp)
                    | X86Op::CallResultGpr { gpr: Gpr::Rsp, .. }
                    | X86Op::Copy(_, _)
                    | X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        rhs: Some(_),
                        ..
                    }
            ) || matches!(&inst.op, X86Op::Lea(addr) if !addr.seg_gs && addr.base.is_some());
            if !may_be_stack {
                non_stack.insert(dst);
            }
        }
    }
    let mut ns_changed = true;
    while ns_changed {
        ns_changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if !non_stack.contains(&phi.dst)
                    && phi.incoming.iter().any(|(_, v)| non_stack.contains(v))
                {
                    non_stack.insert(phi.dst);
                    ns_changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_stack.contains(&dst) {
                    continue;
                }
                let is_ns = match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => false,
                    X86Op::CallResultGpr { call_id, gpr: Gpr::Rsp } => call_pre_rsp
                        .get(call_id)
                        .map_or(true, |pre| non_stack.contains(pre)),
                    X86Op::Copy(_, src) => non_stack.contains(src),
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        addr.base.map_or(true, |base| non_stack.contains(&base))
                    }
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(_),
                        ..
                    } => non_stack.contains(lhs),
                    _ => true,
                };
                if is_ns {
                    non_stack.insert(dst);
                    ns_changed = true;
                }
            }
        }
    }

    let mut stack_ptrs: BTreeMap<ValueId, Option<i32>> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if non_stack.contains(&phi.dst) {
                    continue;
                }
                let visited: Vec<Option<i32>> = phi
                    .incoming
                    .iter()
                    .filter(|(_, v)| *v != phi.dst)
                    .filter_map(|(_, v)| stack_ptrs.get(v).copied())
                    .collect();
                if !visited.is_empty() {
                    let first = visited[0];
                    let merged = if visited.iter().all(|&x| x == first) {
                        first
                    } else {
                        None
                    };
                    if stack_ptrs.get(&phi.dst).copied() != Some(merged) {
                        stack_ptrs.insert(phi.dst, merged);
                        changed = true;
                    }
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_stack.contains(&dst) || matches!(stack_ptrs.get(&dst), Some(None)) {
                    continue;
                }
                let derived = match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => Some(Some(0i32)),
                    X86Op::CallResultGpr { call_id, gpr: Gpr::Rsp } => {
                        call_pre_rsp
                            .get(call_id)
                            .and_then(|pre| stack_ptrs.get(pre).copied())
                    }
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
                    if stack_ptrs.get(&dst).copied() != Some(off) {
                        stack_ptrs.insert(dst, off);
                        changed = true;
                    }
                }
            }
        }
    }

    // 3. Flow-sensitive escape detection (Unknown #127):
    //    Compute forward reachability of stack-pointer escape instructions from entry.
    //    Before ANY escape instruction is reachable (e.g. function prologue register saves
    //    and pre-call local variable initialization), slots strictly inside this function's
    //    newly allocated frame (`offset < 0`) are provably thread-private (`escapes = false`).
    //    Once an escape is reachable (including across loop back-edges), all subsequent
    //    stack accesses conservatively get `escapes = true`.
    let is_escape_inst = |op: &X86Op| -> bool {
        match op {
            X86Op::Store { val, .. } => stack_ptrs.contains_key(val),
            X86Op::CallDirect { in_gprs, .. } => in_gprs
                .iter()
                .any(|(g, a)| !matches!(g, Gpr::Rsp | Gpr::Rbp) && stack_ptrs.contains_key(a)),
            X86Op::CallExternal { target, deopt, .. } => {
                stack_ptrs.contains_key(target)
                    || deopt.live_gprs.iter().any(|&(gpr, v)| {
                        matches!(gpr, Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::Rax)
                            && stack_ptrs.contains_key(&v)
                    })
            }
            _ => false,
        }
    };

    let n_blocks = func.blocks.len();
    let mut id_to_idx: BTreeMap<crate::ir::BlockId, usize> = BTreeMap::new();
    for (idx, b) in func.blocks.iter().enumerate() {
        id_to_idx.insert(b.id, idx);
    }
    let mut block_has_escape = vec![false; n_blocks];
    let mut frame_escapes = false;
    for (idx, b) in func.blocks.iter().enumerate() {
        if b.insts.iter().any(|i| is_escape_inst(&i.op)) {
            block_has_escape[idx] = true;
            frame_escapes = true;
        }
    }

    let mut escaped_in = vec![false; n_blocks];
    let mut escaped_out = block_has_escape.clone();
    if frame_escapes {
        let mut flow_changed = true;
        while flow_changed {
            flow_changed = false;
            for (idx, b) in func.blocks.iter().enumerate() {
                if !escaped_out[idx] {
                    continue;
                }
                let succs = b.term.successors();
                for s in succs {
                    if let Some(&s_idx) = id_to_idx.get(&s) {
                        if !escaped_in[s_idx] {
                            escaped_in[s_idx] = true;
                            if !escaped_out[s_idx] {
                                escaped_out[s_idx] = true;
                            }
                            flow_changed = true;
                        }
                    }
                }
            }
        }
    }

    // 4. Tag stack-derived Load/Store instructions.
    let mut tagged = 0;
    for (idx, b) in func.blocks.iter_mut().enumerate() {
        let mut cur_escaped = escaped_in[idx];
        for inst in &mut b.insts {
            let inst_escapes = is_escape_inst(&inst.op);
            let (addr, prov) = match &mut inst.op {
                X86Op::Load { addr, prov, .. }
                | X86Op::Store { addr, prov, .. }
                | X86Op::LoadScalarFp { addr, prov, .. }
                | X86Op::StoreScalarFp { addr, prov, .. } => (addr, prov),
                _ => {
                    if inst_escapes {
                        cur_escaped = true;
                    }
                    continue;
                }
            };
            if addr.seg_gs {
                *prov = MemProvenance::ThreadLocalGs;
                if inst_escapes {
                    cur_escaped = true;
                }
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
                    // A local frame slot (`final_off < 0`) accessed strictly before any
                    // stack-pointer escape is reachable is provably thread-private.
                    // Caller stack slots (`>= 0`) or unknown offsets (`None`) remain
                    // governed by `frame_escapes` when `cur_escaped` or conservative.
                    let slot_escapes = if !frame_escapes {
                        false
                    } else if !cur_escaped && matches!(final_off, Some(off) if off < 0) {
                        false
                    } else {
                        true
                    };
                    *prov = MemProvenance::GuestStackFrame {
                        offset: final_off,
                        escapes: slot_escapes,
                    };
                    tagged += 1;
                }
            }
            if inst_escapes {
                cur_escaped = true;
            }
        }
    }

    tagged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MemProvenance, X86Op};

    #[test]
    fn test_unknown127_flow_sensitive_pre_escape() {
        // Real x86-64 prologue saving rbx to [rsp - 8] BEFORE escaping [rsp - 24] to [rcx],
        // followed by a post-escape store to [rsp - 24]:
        let code: &[u8] = &[
            0x53,                   // push rbx             -> [rsp - 8] (pre-escape!)
            0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
            0x48, 0x8d, 0x04, 0x24, // lea rax, [rsp]       -> [rsp_entry - 24]
            0x48, 0x89, 0x01,       // mov [rcx], rax       -> escapes!
            0x48, 0x89, 0x1c, 0x24, // mov [rsp], rbx       -> [rsp_entry - 24] (post-escape!)
            0x48, 0x83, 0xc4, 0x10, // add rsp, 0x10
            0x5b,                   // pop rbx
            0xc3,                   // ret
        ];
        let mut func = crate::lift::lift_function(
            "pre_escape_test",
            0x140020000,
            code,
            &crate::lift::LiftConfig::default(),
        )
        .expect("lift pre_escape_test");
        let tagged = run(&mut func);
        assert!(tagged >= 2, "expected >= 2 stack accesses tagged, got {tagged}");

        let stack_stores: Vec<(Option<i32>, bool)> = func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|inst| match inst.op {
                X86Op::Store {
                    prov: MemProvenance::GuestStackFrame { offset, escapes },
                    ..
                } => Some((offset, escapes)),
                _ => None,
            })
            .collect();
        assert_eq!(
            stack_stores,
            vec![(Some(-8), false), (Some(-24), true)],
            "pre-escape prologue push must have escapes=false; post-escape store must have escapes=true"
        );
    }
}
