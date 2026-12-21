//! Forward dataflow analysis tracking which guest GPR/XMM slots in `%state`
//! already hold an exact, unmodified SSA `ValueId` (`state_sync.rs`, Unknown #98
//! & PHI-aware join propagation, Unknown #121).
//!
//! Because guest memory accesses use `inttoptr`, LLVM's alias analysis conservatively
//! assumes guest stores may alias `%state` and therefore cannot eliminate redundant
//! `load %state[reg]` -> `store %state[reg]` round-trips around `CallExternal`,
//! external `CallDirect`, or `Terminator::Ret`.
//!
//! In reality, guest code NEVER writes to the host `GuestState` struct `%state`;
//! only our own `%state` stores and `@__c86_ext_call` (or `v2_fast_callees` with
//! `needs_state == true`) mutate `%state`. Tracking the exact `ValueId` currently
//! resident in each `%state` slot lets `aot-llvm-v2` skip redundant `%state` stores
//! (which in turn allows LLVM DCE to delete the corresponding dead `%state` loads).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use aot_x86_ir::{BlockId, Gpr, Terminator, ValueId, Width, X86Function, X86Op, Xmm};

use crate::V2FastCallee;

/// Pre-collected call metadata for `StateSync`: tracks calls that lower via `%state`
/// (`FromState`) and non-clobbering `_v2fast` calls whose unmodified registers pass
/// straight through to `CallResultGpr`/`CallResultXmm` (Unknown #131).
#[derive(Debug, Default)]
pub(crate) struct StateSyncCalls {
    pub caller_span: (u64, u64),
    pub from_state_calls: BTreeSet<ValueId>,
    /// Unknown #150: Call tokens lowered to freestanding `@__c86_inline_{memcpy,memset,memmove}`.
    /// These never touch `%state`, so they must NOT be in `from_state_calls` and must pass
    /// through existing sync state for unmodified registers (all GPRs except RAX, all XMMs).
    pub inline_memop_calls: BTreeSet<ValueId>,
    pub fast_gpr_pass: BTreeMap<ValueId, [Option<ValueId>; 16]>,
    pub fast_xmm_pass: BTreeMap<ValueId, [Option<ValueId>; 16]>,
}

impl StateSyncCalls {
    pub(crate) fn build(
        func: &X86Function,
        v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
        inline_memop_calls: &BTreeSet<ValueId>,
    ) -> Self {
        let mut calls = Self::default();
        calls.caller_span = crate::fast_abi::function_guest_page_span(func);
        calls.inline_memop_calls = inline_memop_calls.clone();
        for b in &func.blocks {
            for inst in &b.insts {
                match &inst.op {
                    X86Op::CallDirect { target_va, in_gprs, in_xmms, .. } => {
                        if let Some(tok) = inst.dst {
                            if let Some(callee) = v2_fast_callees.get(target_va) {
                                let cross_page = !crate::fast_abi::is_same_guest_page_span(
                                    calls.caller_span,
                                    callee.guest_page_span(),
                                );
                                if !callee.clobbers_state && !cross_page {
                                    calls.record_fast_passthrough(tok, callee, in_gprs, in_xmms);
                                }
                            } else if inline_memop_calls.contains(&tok) {
                                calls.record_memop_passthrough(tok, in_gprs, in_xmms);
                            } else {
                                calls.from_state_calls.insert(tok);
                            }
                        }
                    }
                    X86Op::CallExternal { deopt, in_xmms, .. } => {
                        if let Some(tok) = inst.dst {
                            if inline_memop_calls.contains(&tok) {
                                calls.record_memop_passthrough(tok, &deopt.live_gprs, in_xmms);
                            } else {
                                calls.from_state_calls.insert(tok);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        calls
    }

    pub(crate) fn record_memop_passthrough(
        &mut self,
        tok: ValueId,
        in_gprs: &[(Gpr, ValueId)],
        in_xmms: &[(Xmm, ValueId)],
    ) {
        if self.fast_gpr_pass.contains_key(&tok) {
            return;
        }
        let mut gmap = [None; 16];
        for &(g, v) in in_gprs {
            if g != Gpr::Rax {
                gmap[g as usize] = Some(v);
            }
        }
        let mut xmap = [None; 16];
        for &(x, v) in in_xmms {
            xmap[x.0 as usize] = Some(v);
        }
        self.fast_gpr_pass.insert(tok, gmap);
        self.fast_xmm_pass.insert(tok, xmap);
    }

    pub(crate) fn record_fast_passthrough(
        &mut self,
        tok: ValueId,
        callee: &V2FastCallee,
        in_gprs: &[(Gpr, ValueId)],
        in_xmms: &[(Xmm, ValueId)],
    ) {
        if self.fast_gpr_pass.contains_key(&tok) {
            return;
        }
        let mut gmap = [None; 16];
        for &(g, v) in in_gprs {
            if !callee.out_gprs.contains(&g) {
                gmap[g as usize] = Some(v);
            }
        }
        let mut xmap = [None; 16];
        for &(x, v) in in_xmms {
            if !callee.out_xmms.contains(&x) {
                xmap[x.0 as usize] = Some(v);
            }
        }
        self.fast_gpr_pass.insert(tok, gmap);
        self.fast_xmm_pass.insert(tok, xmap);
    }

    #[inline]
    pub(crate) fn fast_passthrough_gpr(&self, call_id: ValueId, g: Gpr) -> Option<ValueId> {
        self.fast_gpr_pass.get(&call_id).and_then(|m| m[g as usize])
    }

    #[inline]
    pub(crate) fn fast_passthrough_xmm(&self, call_id: ValueId, x: Xmm) -> Option<ValueId> {
        self.fast_xmm_pass.get(&call_id).and_then(|m| m[x.0 as usize])
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StateSync {
    pub gprs: [Option<ValueId>; 16],
    pub xmms: [Option<ValueId>; 16],
}

impl StateSync {
    #[inline]
    pub(crate) fn get_gpr(&self, g: Gpr) -> Option<ValueId> {
        self.gprs[g as usize]
    }

    #[inline]
    pub(crate) fn get_xmm(&self, x: Xmm) -> Option<ValueId> {
        self.xmms[x.0 as usize]
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.gprs = [None; 16];
        self.xmms = [None; 16];
    }

    fn intersect(a: &Self, b: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..16 {
            if a.gprs[i].is_some() && a.gprs[i] == b.gprs[i] {
                out.gprs[i] = a.gprs[i];
            }
            if a.xmms[i].is_some() && a.xmms[i] == b.xmms[i] {
                out.xmms[i] = a.xmms[i];
            }
        }
        out
    }

    /// Advances `self` across a single `X86Op`, updating synced `%state` slots.
    pub(crate) fn step_inst(
        &mut self,
        op: &X86Op,
        dst: Option<ValueId>,
        is_guest_context: bool,
        v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
        calls: &mut StateSyncCalls,
    ) {
        if !is_guest_context {
            return;
        }
        match op {
            X86Op::EntryGpr(g) if is_guest_context => {
                if let Some(d) = dst {
                    self.gprs[*g as usize] = Some(d);
                }
            }
            X86Op::EntryXmm(x) if is_guest_context => {
                if let Some(d) = dst {
                    self.xmms[x.0 as usize] = Some(d);
                }
            }
            X86Op::CallDirect { target_va, in_gprs, in_xmms, .. } => {
                if let Some(callee) = v2_fast_callees.get(target_va) {
                    let cross_page = !crate::fast_abi::is_same_guest_page_span(
                        calls.caller_span,
                        callee.guest_page_span(),
                    );
                    if callee.clobbers_state || cross_page {
                        self.clear();
                    } else if let Some(tok) = dst {
                        calls.record_fast_passthrough(tok, callee, in_gprs, in_xmms);
                    }
                } else if dst.map_or(false, |t| calls.inline_memop_calls.contains(&t)) {
                    if let Some(tok) = dst {
                        calls.record_memop_passthrough(tok, in_gprs, in_xmms);
                    }
                } else {
                    if let Some(tok) = dst {
                        calls.from_state_calls.insert(tok);
                    }
                    self.clear();
                }
            }
            X86Op::CallExternal { deopt, in_xmms, .. } => {
                if dst.map_or(false, |t| calls.inline_memop_calls.contains(&t)) {
                    if let Some(tok) = dst {
                        calls.record_memop_passthrough(tok, &deopt.live_gprs, in_xmms);
                    }
                } else {
                    if let Some(tok) = dst {
                        calls.from_state_calls.insert(tok);
                    }
                    self.clear();
                }
            }
            X86Op::CallResultGpr { call_id, gpr } => {
                if let Some(d) = dst {
                    if calls.from_state_calls.contains(call_id) {
                        self.gprs[*gpr as usize] = Some(d);
                    } else if let Some(v_pre) = calls.fast_passthrough_gpr(*call_id, *gpr) {
                        if self.gprs[*gpr as usize] == Some(v_pre) {
                            self.gprs[*gpr as usize] = Some(d);
                        }
                    }
                }
            }
            X86Op::CallResultXmm { call_id, xmm } => {
                if let Some(d) = dst {
                    if calls.from_state_calls.contains(call_id) {
                        self.xmms[xmm.0 as usize] = Some(d);
                    } else if let Some(v_pre) = calls.fast_passthrough_xmm(*call_id, *xmm) {
                        if self.xmms[xmm.0 as usize] == Some(v_pre) {
                            self.xmms[xmm.0 as usize] = Some(d);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Computes the sound `StateSync` map at the entry of every basic block in `func`.
pub(crate) fn compute_block_entry_sync(
    func: &X86Function,
    is_guest_context: bool,
    v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
    inline_memop_calls: &BTreeSet<ValueId>,
) -> BTreeMap<BlockId, StateSync> {
    let n = func.blocks.len();
    if n == 0 || !is_guest_context {
        return BTreeMap::new();
    }

    // Map BlockId -> dense index in `func.blocks`.
    let mut id_to_idx: BTreeMap<BlockId, usize> = BTreeMap::new();
    for (idx, b) in func.blocks.iter().enumerate() {
        id_to_idx.insert(b.id, idx);
    }

    let mut sync_calls = StateSyncCalls::build(func, v2_fast_callees, inline_memop_calls);

    // Build dense predecessor and successor adjacency lists.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, b) in func.blocks.iter().enumerate() {
        let raw_succs: Vec<BlockId> = match &b.term {
            Terminator::Jump(t) => vec![*t],
            Terminator::CondBranch { then_bb, else_bb, .. } => vec![*then_bb, *else_bb],
            Terminator::Switch { targets, default, .. } => {
                let mut v = targets.clone();
                v.push(*default);
                v
            }
            Terminator::Ret { .. } | Terminator::Deopt { .. } | Terminator::TailJump { .. } => vec![],
        };
        for s_id in raw_succs {
            if let Some(&s_idx) = id_to_idx.get(&s_id) {
                if !succs[i].contains(&s_idx) {
                    succs[i].push(s_idx);
                    preds[s_idx].push(i);
                }
            }
        }
    }

    // Pre-resolve PHI incoming predecessor indices once.
    let phi_in_idx: Vec<Vec<(ValueId, Width, Vec<(usize, ValueId)>)>> = func
        .blocks
        .iter()
        .map(|b| {
            b.phis
                .iter()
                .map(|phi| {
                    let inc = phi
                        .incoming
                        .iter()
                        .filter_map(|&(p_id, v)| id_to_idx.get(&p_id).map(|&pi| (pi, v)))
                        .collect();
                    (phi.dst, phi.width, inc)
                })
                .collect()
        })
        .collect();

    let mut in_map: Vec<StateSync> = vec![StateSync::default(); n];
    let mut out_map: Vec<StateSync> = vec![StateSync::default(); n];
    let mut visited: Vec<bool> = vec![false; n];
    let mut in_queue: Vec<bool> = vec![false; n];
    let mut worklist: VecDeque<usize> = VecDeque::with_capacity(n);

    // Seed with entry block (index 0) and any other blocks in RPO/block order.
    for i in 0..n {
        worklist.push_back(i);
        in_queue[i] = true;
    }

    // Safety cap to guarantee termination even on pathological irreducible CFGs.
    let max_pops = (n.max(1)) * 32;
    let mut pops = 0usize;

    while let Some(i) = worklist.pop_front() {
        in_queue[i] = false;
        pops += 1;
        if pops > max_pops {
            // Fall back to empty (conservatively always-flush) if pathological.
            return BTreeMap::new();
        }

        let b = &func.blocks[i];
        let new_in = if b.id == BlockId(0) {
            StateSync::default()
        } else {
            let mut acc_opt: Option<StateSync> = None;
            for &p in &preds[i] {
                if visited[p] {
                    acc_opt = Some(match acc_opt {
                        None => out_map[p],
                        Some(prev) => StateSync::intersect(&prev, &out_map[p]),
                    });
                }
            }
            let mut acc = acc_opt.unwrap_or_default();

            // PHI-aware propagation (Unknown #121): if every visited incoming edge
            // `(pred, inc_val)` of a PHI already holds `inc_val` in `%state[reg]`
            // (or is a self-loop edge `inc_val == phi.dst`), then `%state[reg]`
            // already holds `phi.dst` at entry to `b`.
            for (phi_dst, phi_width, inc) in &phi_in_idx[i] {
                let mut any_visited = false;
                let mut any_non_self = false;
                for &(p, v) in inc {
                    if visited[p] {
                        any_visited = true;
                        if v != *phi_dst {
                            any_non_self = true;
                        }
                    }
                }
                if !any_visited || !any_non_self {
                    continue;
                }
                // Guard against incomplete PHI incoming lists vs CFG predecessors.
                if inc.len() != preds[i].len() {
                    continue;
                }
                // Unknown #123 fix: NEVER short-circuit `v == *phi_dst` without
                // checking `out_map[p] == Some(v)`! A loop back-edge carrying
                // `phi_dst` unchanged in SSA can still clobber `%state[reg]` via
                // an intervening `@__c86_ext_call` inside the loop body.
                match phi_width {
                    Width::W64 => {
                        for reg in 0..16 {
                            let all_synced = inc.iter().all(|&(p, v)| {
                                !visited[p] || out_map[p].gprs[reg] == Some(v)
                            });
                            if all_synced {
                                acc.gprs[reg] = Some(*phi_dst);
                                break;
                            }
                        }
                    }
                    Width::W128 => {
                        for reg in 0..16 {
                            let all_synced = inc.iter().all(|&(p, v)| {
                                !visited[p] || out_map[p].xmms[reg] == Some(v)
                            });
                            if all_synced {
                                acc.xmms[reg] = Some(*phi_dst);
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            acc
        };

        let mut cur = new_in;
        for inst in &b.insts {
            cur.step_inst(
                &inst.op,
                inst.dst,
                is_guest_context,
                v2_fast_callees,
                &mut sync_calls,
            );
        }

        let first_visit = !visited[i];
        visited[i] = true;
        if first_visit || in_map[i] != new_in || out_map[i] != cur {
            in_map[i] = new_in;
            out_map[i] = cur;
            for &s in &succs[i] {
                if !in_queue[s] {
                    worklist.push_back(s);
                    in_queue[s] = true;
                }
            }
        }
    }

    func.blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, in_map[i]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aot_x86_ir::{BasicBlock, DeoptState, PhiNode, X86Inst};

    #[test]
    fn test_unknown98_state_sync_tracks_unmodified_and_clears_on_ext_call() {
        let mut f = X86Function::new("sync_test", 0x1000);
        let v_rbx = f.alloc_value();
        let v_rsp = f.alloc_value();
        let v_tgt = f.alloc_value();
        let v_tok = f.alloc_value();
        let v_rbx_post = f.alloc_value();
        let v_rsp_post = f.alloc_value();

        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst { dst: Some(v_rbx), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rbx) },
                X86Inst { dst: Some(v_rsp), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rsp) },
                X86Inst { dst: Some(v_tgt), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1004, op: X86Op::Const(Width::W64, 0x2000) },
                X86Inst {
                    dst: Some(v_tok),
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1008,
                    op: X86Op::CallExternal {
                        target: v_tgt,
                        next_rip: 0x100d,
                        deopt: DeoptState {
                            guest_rip: 0x1008,
                            live_gprs: vec![(Gpr::Rbx, v_rbx), (Gpr::Rsp, v_rsp)],
                            live_flags: None,
                        },
                        in_xmms: vec![],
                    },
                },
                X86Inst { dst: Some(v_rbx_post), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x100d, op: X86Op::CallResultGpr { call_id: v_tok, gpr: Gpr::Rbx } },
                X86Inst { dst: Some(v_rsp_post), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x100d, op: X86Op::CallResultGpr { call_id: v_tok, gpr: Gpr::Rsp } },
            ],
            term: Terminator::Jump(BlockId(1)),
        });
        f.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x1010,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: None,
                rsp_out: v_rsp_post,
                out_gprs: vec![(Gpr::Rbx, v_rbx_post)],
                out_xmms: vec![],
            },
        });

        let map = compute_block_entry_sync(&f, true, &BTreeMap::new(), &BTreeSet::new());
        assert_eq!(map[&BlockId(1)].get_gpr(Gpr::Rbx), Some(v_rbx_post));
        assert_eq!(map[&BlockId(1)].get_gpr(Gpr::Rsp), Some(v_rsp_post));
    }

    #[test]
    fn test_unknown123_phi_self_loop_invalidated_by_ext_call() {
        // Loop header BB1 carries `phi_rbx = phi [BB0: v_rbx], [BB1: phi_rbx]`
        // and executes a `CallExternal` inside the loop body, which clobbers
        // `%state[rbx]`. On the back-edge BB1->BB1, `out_map[BB1].gprs[Rbx]` is
        // `None`, so `BB1` MUST NOT claim `%state[rbx] == Some(phi_rbx)`.
        let v_rbx = ValueId(1);
        let v_phi = ValueId(2);
        let v_call = ValueId(3);
        let v_cond = ValueId(4);
        let v_rsp = ValueId(5);
        let func = X86Function {
            name: "test_u123".to_string(),
            entry_rip: 0x1000,
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    guest_rip: 0x1000,
                    phis: vec![],
                    flag_phis: vec![],
                    insts: vec![
                        X86Inst {
                            dst: Some(v_rbx),
                            dst_width: Some(Width::W64),
                            flag_def: None,
                            op: X86Op::EntryGpr(Gpr::Rbx),
                            guest_rip: 0x1000,
                        },
                        X86Inst {
                            dst: Some(v_rsp),
                            dst_width: Some(Width::W64),
                            flag_def: None,
                            op: X86Op::EntryGpr(Gpr::Rsp),
                            guest_rip: 0x1000,
                        },
                    ],
                    term: Terminator::Jump(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    guest_rip: 0x1010,
                    phis: vec![PhiNode {
                        dst: v_phi,
                        width: Width::W64,
                        incoming: vec![(BlockId(0), v_rbx), (BlockId(1), v_phi)],
                    }],
                    flag_phis: vec![],
                    insts: vec![
                        X86Inst {
                            dst: Some(v_call),
                            dst_width: None,
                            flag_def: None,
                            op: X86Op::CallExternal {
                                target: v_rbx,
                                next_rip: 0x1015,
                                in_xmms: vec![],
                                deopt: DeoptState::empty(0x1010),
                            },
                            guest_rip: 0x1010,
                        },
                        X86Inst {
                            dst: Some(v_cond),
                            dst_width: Some(Width::W8),
                            flag_def: None,
                            op: X86Op::Const(Width::W8, 1),
                            guest_rip: 0x1015,
                        },
                    ],
                    term: Terminator::CondBranch {
                        cond: v_cond,
                        then_bb: BlockId(1),
                        else_bb: BlockId(2),
                    },
                },
                BasicBlock {
                    id: BlockId(2),
                    guest_rip: 0x1020,
                    phis: vec![],
                    flag_phis: vec![],
                    insts: vec![],
                    term: Terminator::Ret {
                        ret_val: Some(v_phi),
                        rsp_out: v_rsp,
                        out_gprs: vec![(Gpr::Rbx, v_phi)],
                        out_xmms: vec![],
                    },
                },
            ],
            next_value_id: 6,
            next_flag_id: 0,
        };
        let sync = compute_block_entry_sync(&func, true, &BTreeMap::new(), &BTreeSet::new());
        assert_eq!(
            sync[&BlockId(1)].get_gpr(Gpr::Rbx),
            None,
            "loop back-edge after CallExternal must invalidate %state[rbx] sync"
        );
    }

    #[test]
    fn test_unknown121_phi_aware_state_sync_across_diamond_with_call() {
        let mut f = X86Function::new("phi_sync_test", 0x1000);
        let v_rbx = f.alloc_value();
        let v_rsp = f.alloc_value();
        let v_cond = f.alloc_value();
        let v_tgt = f.alloc_value();
        let v_tok = f.alloc_value();
        let v_rbx_call = f.alloc_value();
        let v_rbx_phi = f.alloc_value();

        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst { dst: Some(v_rbx), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rbx) },
                X86Inst { dst: Some(v_rsp), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rsp) },
                X86Inst { dst: Some(v_cond), dst_width: Some(Width::W8), flag_def: None, guest_rip: 0x1000, op: X86Op::Const(Width::W8, 1) },
            ],
            term: Terminator::CondBranch { cond: v_cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        });
        f.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x1010,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst { dst: Some(v_tgt), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1010, op: X86Op::Const(Width::W64, 0x3000) },
                X86Inst {
                    dst: Some(v_tok),
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1014,
                    op: X86Op::CallExternal {
                        target: v_tgt,
                        next_rip: 0x1019,
                        deopt: DeoptState { guest_rip: 0x1014, live_gprs: vec![(Gpr::Rbx, v_rbx), (Gpr::Rsp, v_rsp)], live_flags: None },
                        in_xmms: vec![],
                    },
                },
                X86Inst { dst: Some(v_rbx_call), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1019, op: X86Op::CallResultGpr { call_id: v_tok, gpr: Gpr::Rbx } },
            ],
            term: Terminator::Jump(BlockId(3)),
        });
        f.blocks.push(BasicBlock {
            id: BlockId(2),
            guest_rip: 0x1020,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Jump(BlockId(3)),
        });
        f.blocks.push(BasicBlock {
            id: BlockId(3),
            guest_rip: 0x1030,
            phis: vec![PhiNode {
                dst: v_rbx_phi,
                width: Width::W64,
                incoming: vec![(BlockId(1), v_rbx_call), (BlockId(2), v_rbx)],
            }],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: None,
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rbx, v_rbx_phi)],
                out_xmms: vec![],
            },
        });

        let map = compute_block_entry_sync(&f, true, &BTreeMap::new(), &BTreeSet::new());
        assert_eq!(map[&BlockId(3)].get_gpr(Gpr::Rbx), Some(v_rbx_phi));
    }

    #[test]
    fn test_unknown131_readonly_state_fast_call_preserves_passthrough_sync() {
        let mut f = X86Function::new("u131_test", 0x1000);
        let v_rbx = f.alloc_value();
        let v_rax = f.alloc_value();
        let v_rsp = f.alloc_value();
        let v_tok = f.alloc_value();
        let v_rbx_post = f.alloc_value();
        let v_rax_post = f.alloc_value();
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst { dst: Some(v_rbx), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rbx) },
                X86Inst { dst: Some(v_rax), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rax) },
                X86Inst { dst: Some(v_rsp), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rsp) },
                X86Inst {
                    dst: Some(v_tok),
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1004,
                    op: X86Op::CallDirect {
                        target_va: 0x2000,
                        next_rip: 0x1009,
                        in_gprs: vec![(Gpr::Rbx, v_rbx), (Gpr::Rax, v_rax), (Gpr::Rsp, v_rsp)],
                        in_xmms: vec![],
                    },
                },
                X86Inst { dst: Some(v_rbx_post), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1009, op: X86Op::CallResultGpr { call_id: v_tok, gpr: Gpr::Rbx } },
                X86Inst { dst: Some(v_rax_post), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1009, op: X86Op::CallResultGpr { call_id: v_tok, gpr: Gpr::Rax } },
            ],
            term: Terminator::Jump(BlockId(1)),
        });
        f.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x1010,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: Some(v_rax_post),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rbx, v_rbx_post), (Gpr::Rax, v_rax_post)],
                out_xmms: vec![],
            },
        });
        let mut callees = BTreeMap::new();
        callees.insert(
            0x2000,
            V2FastCallee {
                sym: "ro_state_callee".to_string(),
                guest_page_start: 0x1,
                guest_page_end: 0x1,
                guest_bytes: 32,
                needs_state: true,
                clobbers_state: false,
                entry_gprs: vec![Gpr::Rsp],
                entry_xmms: vec![],
                out_gprs: vec![Gpr::Rax],
                out_xmms: vec![],
                no_escape_gprs: 0,
                param_aligns: std::collections::BTreeMap::new(),
            },
        );
        let map = compute_block_entry_sync(&f, true, &callees, &BTreeSet::new());
        // Same-page readonly-state _v2fast call: Rbx passed through untouched stays synced.
        assert_eq!(map[&BlockId(1)].get_gpr(Gpr::Rbx), Some(v_rbx_post));
        // Rax was modified by the callee (in out_gprs), so %state[Rax] still holds pre-call v_rax, NOT v_rax_post.
        assert_eq!(map[&BlockId(1)].get_gpr(Gpr::Rax), Some(v_rax));
        assert_ne!(map[&BlockId(1)].get_gpr(Gpr::Rax), Some(v_rax_post));

        // Unknown #133C: cross-page _v2fast call has a cold @__c86_ext_call fallback,
        // which clobbers %state, so entry sync at BlockId(1) must be cleared.
        callees.get_mut(&0x2000).unwrap().guest_page_start = 0x2;
        callees.get_mut(&0x2000).unwrap().guest_page_end = 0x2;
        let map_cross = compute_block_entry_sync(&f, true, &callees, &BTreeSet::new());
        assert_eq!(map_cross[&BlockId(1)].get_gpr(Gpr::Rbx), None);
        assert_eq!(map_cross[&BlockId(1)].get_gpr(Gpr::Rax), None);
    }
}
