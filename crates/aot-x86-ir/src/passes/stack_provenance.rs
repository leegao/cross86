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
    run_with_callees(func, &BTreeMap::new())
}

/// Phase 2A Tier 2: Stack provenance & escape analysis using interprocedural
/// `callee_no_escape` bitmasks (`target_va -> u16` where bit `gpr as u8 == 1`
/// proves the callee never escapes `EntryGpr(gpr)`).
pub fn run_with_callees(
    func: &mut X86Function,
    callee_no_escape: &BTreeMap<u64, u16>,
) -> usize {
    run_with_callees_and_private_params(func, callee_no_escape, 0)
}

/// Phase C2 (Tier 3A): Stack provenance & escape analysis plus interprocedural
/// `param_private_mask` seeding (`bit gpr as u8 == 1` proves `EntryGpr(gpr)` is
/// thread-private on entry and never escapes inside this callee).
pub fn run_with_callees_and_private_params(
    func: &mut X86Function,
    callee_no_escape: &BTreeMap<u64, u16>,
    param_private_mask: u16,
) -> usize {
    // 1. Collect integer constants and pre-call RSP values for constant-offset RSP arithmetic.
    let mut consts: BTreeMap<ValueId, i64> = BTreeMap::new();
    let mut call_pre_rsp: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut call_pre_gprs: BTreeMap<(ValueId, Gpr), ValueId> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match (inst.dst, &inst.op) {
                (Some(dst), X86Op::Const(_, v)) => {
                    consts.insert(dst, *v as i64);
                }
                (Some(tok), X86Op::CallDirect { in_gprs, .. }) => {
                    for &(g, v) in in_gprs {
                        call_pre_gprs.insert((tok, g), v);
                        if g == Gpr::Rsp {
                            call_pre_rsp.insert(tok, v);
                        }
                    }
                }
                (Some(tok), X86Op::CallExternal { deopt, .. }) => {
                    for &(g, v) in &deopt.live_gprs {
                        call_pre_gprs.insert((tok, g), v);
                        if g == Gpr::Rsp {
                            call_pre_rsp.insert(tok, v);
                        }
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
    // Unknown #153 soundness: `may_hold_stack_ptr` is a conservative superset of
    // `stack_ptrs` that also tracks same-register `CallResultGpr` passthrough across
    // calls (and any `Copy`/`Lea`/`Alu`/`Select`/`Phi` derived from it). Used ONLY
    // for escape detection so that a callee returning `EntryGpr(g)` in `g` cannot
    // hide a subsequent escape in the caller, while never mis-tagging non-stack
    // pointers as `GuestStackFrame`.
    let mut may_hold_stack_ptr: std::collections::BTreeSet<ValueId> =
        stack_ptrs.keys().copied().collect();
    let mut mh_changed = true;
    while mh_changed {
        mh_changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if !may_hold_stack_ptr.contains(&phi.dst)
                    && phi.incoming.iter().any(|(_, v)| may_hold_stack_ptr.contains(v))
                {
                    may_hold_stack_ptr.insert(phi.dst);
                    mh_changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if may_hold_stack_ptr.contains(&dst) {
                    continue;
                }
                let tainted = match &inst.op {
                    X86Op::CallResultGpr { call_id, gpr } => call_pre_gprs
                        .get(&(*call_id, *gpr))
                        .map_or(false, |pre| may_hold_stack_ptr.contains(pre)),
                    X86Op::Copy(_, src) => may_hold_stack_ptr.contains(src),
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        addr.base.map_or(false, |b| may_hold_stack_ptr.contains(&b))
                            || addr.index.map_or(false, |(i, _)| may_hold_stack_ptr.contains(&i))
                    }
                    X86Op::Alu { lhs, rhs, .. } => {
                        may_hold_stack_ptr.contains(lhs)
                            || rhs.map_or(false, |r| may_hold_stack_ptr.contains(&r))
                    }
                    X86Op::Select { true_val, false_val, .. } => {
                        may_hold_stack_ptr.contains(true_val)
                            || may_hold_stack_ptr.contains(false_val)
                    }
                    _ => false,
                };
                if tainted {
                    may_hold_stack_ptr.insert(dst);
                    mh_changed = true;
                }
            }
        }
    }

    let is_escape_inst = |op: &X86Op| -> bool {
        match op {
            X86Op::Store { val, .. } => may_hold_stack_ptr.contains(val),
            X86Op::CallDirect { target_va, in_gprs, .. } => {
                let no_esc_mask = callee_no_escape.get(target_va).copied().unwrap_or(0);
                in_gprs.iter().any(|(g, a)| {
                    !matches!(g, Gpr::Rsp | Gpr::Rbp)
                        && (no_esc_mask & (1u16 << (*g as u8))) == 0
                        && may_hold_stack_ptr.contains(a)
                })
            }
            X86Op::CallExternal { target, deopt, .. } => {
                may_hold_stack_ptr.contains(target)
                    || deopt.live_gprs.iter().any(|&(gpr, v)| {
                        matches!(gpr, Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::Rax)
                            && may_hold_stack_ptr.contains(&v)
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

    // 3b. Slot-granular post-escape analysis (Unknown #127 Part 3):
    //     Compute the maximum known RSP-relative offset of any escaped stack pointer.
    //     If every escaped stack pointer has a known constant offset `max_escaped_off`:
    //     - Win64 home-space slots (`8..=32`) are strictly above the return address `[0]`
    //       and cannot alias any escaped local frame pointer (`max_escaped_off < 0`).
    //     - Proven prologue callee-saved spill slots (stored from EntryGpr(non-volatile) or
    //       EntryXmm(Xmm6..Xmm15) in the prologue block before any escape, with zero dynamic
    //       stack stores and zero overlapping stores) strictly above `max_escaped_off` cannot
    //       be part of any escaped local object.
    let mut all_escapes_known = true;
    let mut max_escaped_off: Option<i32> = None;
    let mut record_escaped_val = |v: &ValueId| {
        if let Some(&opt_off) = stack_ptrs.get(v) {
            match opt_off {
                Some(off) => {
                    max_escaped_off = Some(max_escaped_off.map_or(off, |m| m.max(off)));
                }
                None => {
                    all_escapes_known = false;
                }
            }
        } else if may_hold_stack_ptr.contains(v) {
            all_escapes_known = false;
        }
    };
    if frame_escapes {
        for b in &func.blocks {
            for inst in &b.insts {
                match &inst.op {
                    X86Op::Store { val, .. } => record_escaped_val(val),
                    X86Op::CallDirect { target_va, in_gprs, .. } => {
                        let no_esc_mask = callee_no_escape.get(target_va).copied().unwrap_or(0);
                        for (g, a) in in_gprs {
                            if !matches!(g, Gpr::Rsp | Gpr::Rbp)
                                && (no_esc_mask & (1u16 << (*g as u8))) == 0
                            {
                                record_escaped_val(a);
                            }
                        }
                    }
                    X86Op::CallExternal { target, deopt, .. } => {
                        record_escaped_val(target);
                        for &(gpr, v) in &deopt.live_gprs {
                            if matches!(gpr, Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::Rax) {
                                record_escaped_val(&v);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut prologue_saved_slots: std::collections::BTreeSet<i32> = std::collections::BTreeSet::new();
    if frame_escapes && all_escapes_known {
        // Identify entry-value definitions for Win64 callee-saved GPRs and XMMs.
        let mut entry_cs_vals: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
        for b in &func.blocks {
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                match &inst.op {
                    X86Op::EntryGpr(g)
                        if matches!(
                            g,
                            Gpr::Rbx
                                | Gpr::Rbp
                                | Gpr::Rsi
                                | Gpr::Rdi
                                | Gpr::R12
                                | Gpr::R13
                                | Gpr::R14
                                | Gpr::R15
                        ) =>
                    {
                        entry_cs_vals.insert(dst);
                    }
                    X86Op::EntryXmm(x) if x.0 >= 6 => {
                        entry_cs_vals.insert(dst);
                    }
                    _ => {}
                }
            }
        }
        // Check all stack stores across the function to ensure no dynamic stack stores or
        // overlapping overwrites of candidate prologue callee-saved slots.
        let mut has_dynamic_stack_store = false;
        let mut all_stack_stores: Vec<(usize, usize, i32, i32)> = Vec::new();
        for (bidx, b) in func.blocks.iter().enumerate() {
            for (iidx, inst) in b.insts.iter().enumerate() {
                let (addr, sz) = match &inst.op {
                    X86Op::Store { ty, addr, .. } => {
                        let s = match ty {
                            crate::ir::MemType::I8 => 1,
                            crate::ir::MemType::I16 => 2,
                            crate::ir::MemType::I32 | crate::ir::MemType::F32 => 4,
                            crate::ir::MemType::I64 | crate::ir::MemType::F64 => 8,
                            crate::ir::MemType::V128 => 16,
                        };
                        (addr, s)
                    }
                    X86Op::StoreScalarFp { fp_w, addr, .. } => {
                        let s = match fp_w {
                            crate::ir::FpWidth::F32 => 4,
                            crate::ir::FpWidth::F64 => 8,
                        };
                        (addr, s)
                    }
                    X86Op::RepStos { .. } | X86Op::RepMovs { .. } => {
                        has_dynamic_stack_store = true;
                        continue;
                    }
                    _ => continue,
                };
                if addr.seg_gs {
                    continue;
                }
                if let Some(base) = addr.base {
                    if let Some(&base_off) = stack_ptrs.get(&base) {
                        let off_opt = if addr.index.is_some() {
                            None
                        } else {
                            base_off.and_then(|o| {
                                (o as i64)
                                    .checked_add(addr.disp)
                                    .and_then(|v| i32::try_from(v).ok())
                            })
                        };
                        match off_opt {
                            Some(off) => all_stack_stores.push((bidx, iidx, off, sz)),
                            None => has_dynamic_stack_store = true,
                        }
                    }
                }
            }
        }
        if !has_dynamic_stack_store && !func.blocks.is_empty() {
            // Prologue block is block 0 or its unique Jump target (synthetic entry -> real prologue).
            let mut pro_blocks = vec![0usize];
            if let crate::ir::Terminator::Jump(tgt) = func.blocks[0].term {
                if let Some(&tidx) = id_to_idx.get(&tgt) {
                    if tidx != 0 {
                        pro_blocks.push(tidx);
                    }
                }
            }
            for &bidx in &pro_blocks {
                if escaped_in[bidx] {
                    continue;
                }
                let mut seen_esc = false;
                for (iidx, inst) in func.blocks[bidx].insts.iter().enumerate() {
                    if is_escape_inst(&inst.op) {
                        seen_esc = true;
                    }
                    if seen_esc {
                        break;
                    }
                    let (addr, val, sz) = match &inst.op {
                        X86Op::Store { ty, addr, val, .. } => {
                            let s = match ty {
                                crate::ir::MemType::I64 => 8,
                                crate::ir::MemType::V128 => 16,
                                _ => continue,
                            };
                            (addr, *val, s)
                        }
                        _ => continue,
                    };
                    if !entry_cs_vals.contains(&val) || addr.seg_gs || addr.index.is_some() {
                        continue;
                    }
                    let Some(base) = addr.base else { continue };
                    let Some(&Some(base_off)) = stack_ptrs.get(&base) else { continue };
                    let Some(off) = (base_off as i64)
                        .checked_add(addr.disp)
                        .and_then(|v| i32::try_from(v).ok())
                    else {
                        continue;
                    };
                    if off >= 0 {
                        continue;
                    }
                    let overlaps_other = all_stack_stores.iter().any(|&(sb, si, soff, ssz)| {
                        !(sb == bidx && si == iidx) && soff < off + sz && off < soff + ssz
                    });
                    if !overlaps_other {
                        prologue_saved_slots.insert(off);
                    }
                }
            }
        }
    }

    // 3b. Phase C2 (Tier 3A): Sound 2-phase propagation for proven thread-private
    //     entry GPR parameters (`param_private_mask`).
    let mut private_param_ptrs: std::collections::BTreeSet<ValueId> =
        std::collections::BTreeSet::new();
    if param_private_mask != 0 {
        let mut non_priv: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
        let mut candidates: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
        for b in &func.blocks {
            for phi in &b.phis {
                candidates.insert(phi.dst);
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                let may_be_priv = match &inst.op {
                    X86Op::EntryGpr(g) => {
                        *g != Gpr::Rsp && (param_private_mask & (1u16 << (*g as u8))) != 0
                    }
                    X86Op::Copy(_, _) => true,
                    X86Op::Lea(addr) if !addr.seg_gs && addr.base.is_some() => true,
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        rhs: Some(_),
                        ..
                    } => true,
                    _ => false,
                };
                if may_be_priv {
                    candidates.insert(dst);
                } else {
                    non_priv.insert(dst);
                }
            }
        }
        let mut p_changed = true;
        while p_changed {
            p_changed = false;
            for b in &func.blocks {
                for phi in &b.phis {
                    if !non_priv.contains(&phi.dst)
                        && (phi.incoming.is_empty()
                            || phi.incoming.iter().any(|(_, v)| non_priv.contains(v) || !candidates.contains(v)))
                    {
                        non_priv.insert(phi.dst);
                        p_changed = true;
                    }
                }
                for inst in &b.insts {
                    let Some(dst) = inst.dst else { continue };
                    if non_priv.contains(&dst) {
                        continue;
                    }
                    let is_np = match &inst.op {
                        X86Op::EntryGpr(g) => {
                            *g == Gpr::Rsp || (param_private_mask & (1u16 << (*g as u8))) == 0
                        }
                        X86Op::Copy(_, src) => non_priv.contains(src) || !candidates.contains(src),
                        X86Op::Lea(addr) if !addr.seg_gs => addr
                            .base
                            .map_or(true, |base| non_priv.contains(&base) || !candidates.contains(&base)),
                        X86Op::Alu {
                            kind: AluKind::Add | AluKind::Sub,
                            lhs,
                            rhs: Some(rhs),
                            ..
                        } => {
                            // `lhs` must be a proven private ptr; for `Sub`, reject ptr - ptr.
                            let lhs_np = non_priv.contains(lhs) || !candidates.contains(lhs);
                            let ptr_diff = matches!(
                                &inst.op,
                                X86Op::Alu { kind: AluKind::Sub, .. }
                            ) && candidates.contains(rhs) && !non_priv.contains(rhs);
                            lhs_np || ptr_diff
                        }
                        _ => true,
                    };
                    if is_np {
                        non_priv.insert(dst);
                        p_changed = true;
                    }
                }
            }
        }
        for v in candidates {
            if !non_priv.contains(&v) {
                private_param_ptrs.insert(v);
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
                    let slot_escapes = if !frame_escapes {
                        false
                    } else if !cur_escaped && matches!(final_off, Some(off) if off < 0) {
                        false
                    } else if all_escapes_known {
                        match (final_off, max_escaped_off) {
                            (Some(off), Some(max_e)) if (8..=32).contains(&off) && max_e < 0 => false,
                            (Some(off), Some(max_e))
                                if prologue_saved_slots.contains(&off) && max_e < off =>
                            {
                                false
                            }
                            _ => true,
                        }
                    } else {
                        true
                    };
                    *prov = MemProvenance::GuestStackFrame {
                        offset: final_off,
                        escapes: slot_escapes,
                    };
                    tagged += 1;
                } else if *prov == MemProvenance::HeapOrGlobal
                    && private_param_ptrs.contains(&base)
                {
                    *prov = MemProvenance::ThreadPrivateParam;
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

    #[test]
    fn test_unknown127_part3_post_escape_callee_saved_restore_and_home_space() {
        // Prologue pushes rbx at [rsp - 8], allocates 0x10, escapes [rsp - 24] to [rcx],
        // reads home-space [rsp + 8] (entry [rsp + 8]), and pops rbx from [rsp - 8].
        let code: &[u8] = &[
            0x53,                   // push rbx             -> [rsp_entry - 8]
            0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
            0x48, 0x8d, 0x04, 0x24, // lea rax, [rsp]       -> [rsp_entry - 24]
            0x48, 0x89, 0x01,       // mov [rcx], rax       -> escapes (-24)
            0x48, 0x8b, 0x44, 0x24, 0x20, // mov rax, [rsp+0x20] -> [rsp_entry + 8] (home space)
            0x48, 0x83, 0xc4, 0x10, // add rsp, 0x10
            0x5b,                   // pop rbx              -> [rsp_entry - 8] (callee-saved restore)
            0xc3,                   // ret
        ];
        let mut func = crate::lift::lift_function(
            "slot_granular_test",
            0x140020100,
            code,
            &crate::lift::LiftConfig::default(),
        )
        .expect("lift slot_granular_test");
        run(&mut func);

        let stack_loads: Vec<(Option<i32>, bool)> = func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|inst| match inst.op {
                X86Op::Load {
                    prov: MemProvenance::GuestStackFrame { offset, escapes },
                    ..
                } => Some((offset, escapes)),
                _ => None,
            })
            .collect();
        assert_eq!(
            stack_loads,
            vec![(Some(8), false), (Some(-8), false)],
            "Win64 home-space [rsp+8] and prologue callee-saved restore [rsp-8] must be non-escaped when max_escaped_off == -24"
        );
    }

    #[test]
    fn test_phase2a_tier2_no_escape_callee_keeps_stack_private() {
        // sub rsp, 0x28
        // lea rcx, [rsp+0x20]
        // call 0x140020250  (rel32 from 0x14002020e = 0x42)
        // mov eax, [rsp+0x20]
        // add rsp, 0x28
        // ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,             // sub rsp, 0x28
            0x48, 0x8d, 0x4c, 0x24, 0x20,       // lea rcx, [rsp+0x20]
            0xe8, 0x42, 0x00, 0x00, 0x00,       // call +0x42 -> 0x140020250
            0x8b, 0x44, 0x24, 0x20,             // mov eax, [rsp+0x20]
            0x48, 0x83, 0xc4, 0x28,             // add rsp, 0x28
            0xc3,                               // ret
        ];
        let mut lcfg = crate::lift::LiftConfig::default();
        lcfg.known_callees.insert(0x140020250);

        // Without no_escape info -> conservatively escaped!
        let mut f_esc = crate::lift::lift_function("caller_esc", 0x140020200, code, &lcfg).unwrap();
        run(&mut f_esc);
        let load_esc = f_esc
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.op {
                X86Op::Load { prov: MemProvenance::GuestStackFrame { escapes, .. }, .. } => Some(escapes),
                _ => None,
            })
            .unwrap();
        assert!(load_esc, "without callee summary, passing stack ptr must mark escapes=true");

        // With RCX proven non-escaping -> stays escapes=false!
        let mut f_noesc = crate::lift::lift_function("caller_noesc", 0x140020200, code, &lcfg).unwrap();
        let mut no_esc = BTreeMap::new();
        no_esc.insert(0x140020250u64, 1u16 << (Gpr::Rcx as u8));
        run_with_callees(&mut f_noesc, &no_esc);
        let load_noesc = f_noesc
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.op {
                X86Op::Load { prov: MemProvenance::GuestStackFrame { escapes, .. }, .. } => Some(escapes),
                _ => None,
            })
            .unwrap();
        assert!(!load_noesc, "with RCX proven no-escape, caller stack load must keep escapes=false");
    }

    #[test]
    fn test_phase_c2_thread_private_param_tagging() {
        // mov rax, [rcx + 8]; add rax, [rdx]; ret
        // rcx is marked thread-private (bit 1), rdx is NOT (bit 2 = 0).
        let code: &[u8] = &[
            0x48, 0x8b, 0x41, 0x08, // mov rax, [rcx+8]
            0x48, 0x03, 0x02,       // add rax, [rdx]
            0xc3,                   // ret
        ];
        let mut func = crate::lift::lift_function("test_c2_priv", 0x140001000, code, &crate::lift::LiftConfig::default()).unwrap();
        let priv_mask = 1u16 << (crate::Gpr::Rcx as u8);
        let st = run_with_callees_and_private_params(&mut func, &BTreeMap::new(), priv_mask);
        assert!(st >= 1, "expected rcx load tagged ThreadPrivateParam: {st:?}");
        let mut saw_priv = 0;
        let mut saw_heap = 0;
        for b in &func.blocks {
            for inst in &b.insts {
                if let crate::X86Op::Load { prov, .. } = &inst.op {
                    if *prov == crate::MemProvenance::ThreadPrivateParam { saw_priv += 1; }
                    if *prov == crate::MemProvenance::HeapOrGlobal { saw_heap += 1; }
                }
            }
        }
        assert_eq!(saw_priv, 1, "only rcx load should be ThreadPrivateParam");
        assert_eq!(saw_heap, 1, "rdx load must stay HeapOrGlobal");
    }
}
