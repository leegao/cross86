//! Forward dataflow analysis tracking which guest GPR/XMM slots in `%state`
//! already hold an exact, unmodified SSA `ValueId` (`state_sync.rs`, Unknown #98).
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

use std::collections::{BTreeMap, BTreeSet};

use aot_x86_ir::{BlockId, Gpr, Terminator, ValueId, X86Function, X86Op, Xmm};

use crate::V2FastCallee;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct StateSync {
    pub gprs: BTreeMap<Gpr, ValueId>,
    pub xmms: BTreeMap<Xmm, ValueId>,
}

impl StateSync {
    fn intersect(a: &Self, b: &Self) -> Self {
        let mut gprs = BTreeMap::new();
        for (&g, &v) in &a.gprs {
            if b.gprs.get(&g) == Some(&v) {
                gprs.insert(g, v);
            }
        }
        let mut xmms = BTreeMap::new();
        for (&x, &v) in &a.xmms {
            if b.xmms.get(&x) == Some(&v) {
                xmms.insert(x, v);
            }
        }
        Self { gprs, xmms }
    }

    /// Advances `self` across a single `X86Op`, returning whether `call_id` (if a call)
    /// produces results from `%state`.
    pub(crate) fn step_inst(
        &mut self,
        op: &X86Op,
        dst: Option<ValueId>,
        is_guest_context: bool,
        v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
        from_state_calls: &mut BTreeSet<ValueId>,
    ) {
        match op {
            X86Op::EntryGpr(g) if is_guest_context => {
                if let Some(d) = dst {
                    self.gprs.insert(*g, d);
                }
            }
            X86Op::EntryXmm(x) if is_guest_context => {
                if let Some(d) = dst {
                    self.xmms.insert(*x, d);
                }
            }
            X86Op::CallDirect { target_va, .. } => {
                if let Some(callee) = v2_fast_callees.get(target_va) {
                    if callee.needs_state {
                        self.gprs.clear();
                        self.xmms.clear();
                    }
                } else {
                    if let Some(tok) = dst {
                        from_state_calls.insert(tok);
                    }
                    self.gprs.clear();
                    self.xmms.clear();
                }
            }
            X86Op::CallExternal { .. } => {
                if let Some(tok) = dst {
                    from_state_calls.insert(tok);
                }
                self.gprs.clear();
                self.xmms.clear();
            }
            X86Op::CallResultGpr { call_id, gpr } => {
                if from_state_calls.contains(call_id) {
                    if let Some(d) = dst {
                        self.gprs.insert(*gpr, d);
                    }
                }
            }
            X86Op::CallResultXmm { call_id, xmm } => {
                if from_state_calls.contains(call_id) {
                    if let Some(d) = dst {
                        self.xmms.insert(*xmm, d);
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
) -> BTreeMap<BlockId, StateSync> {
    // Identify all calls that lower via `%state` (`FromState`).
    let mut from_state_calls: BTreeSet<ValueId> = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                X86Op::CallDirect { target_va, .. } => {
                    if !v2_fast_callees.contains_key(target_va) {
                        if let Some(tok) = inst.dst {
                            from_state_calls.insert(tok);
                        }
                    }
                }
                X86Op::CallExternal { .. } => {
                    if let Some(tok) = inst.dst {
                        from_state_calls.insert(tok);
                    }
                }
                _ => {}
            }
        }
    }

    // Build predecessor lists.
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for b in &func.blocks {
        preds.entry(b.id).or_default();
        let succs: Vec<BlockId> = match &b.term {
            Terminator::Jump(t) => vec![*t],
            Terminator::CondBranch { then_bb, else_bb, .. } => vec![*then_bb, *else_bb],
            Terminator::Switch { targets, default, .. } => {
                let mut v = targets.clone();
                v.push(*default);
                v
            }
            Terminator::Ret { .. } | Terminator::Deopt { .. } => vec![],
        };
        for s in succs {
            preds.entry(s).or_default().push(b.id);
        }
    }

    let mut in_map: BTreeMap<BlockId, StateSync> = BTreeMap::new();
    let mut out_map: BTreeMap<BlockId, StateSync> = BTreeMap::new();
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();

    // Standard iterative forward dataflow fixpoint (intersection at joins).
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            let new_in = if b.id == BlockId(0) {
                StateSync::default()
            } else {
                let ps = &preds[&b.id];
                let ready: Vec<&StateSync> = ps
                    .iter()
                    .filter(|p| visited.contains(p))
                    .filter_map(|p| out_map.get(p))
                    .collect();
                if ready.is_empty() {
                    StateSync::default()
                } else {
                    let mut acc = ready[0].clone();
                    for other in &ready[1..] {
                        acc = StateSync::intersect(&acc, other);
                    }
                    acc
                }
            };

            let mut cur = new_in.clone();
            for inst in &b.insts {
                cur.step_inst(
                    &inst.op,
                    inst.dst,
                    is_guest_context,
                    v2_fast_callees,
                    &mut from_state_calls,
                );
            }

            let newly_visited = visited.insert(b.id);
            if newly_visited || in_map.get(&b.id) != Some(&new_in) || out_map.get(&b.id) != Some(&cur) {
                in_map.insert(b.id, new_in);
                out_map.insert(b.id, cur);
                changed = true;
            }
        }
    }

    in_map
}

#[cfg(test)]
mod tests {
    use super::*;
    use aot_x86_ir::{BasicBlock, DeoptState, X86Inst};

    #[test]
    fn test_unknown98_state_sync_tracks_unmodified_and_clears_on_ext_call() {
        let func = X86Function {
            name: "test_state_sync".to_string(),
            entry_rip: 0x14000_1000,
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    guest_rip: 0x14000_1000,
                    phis: vec![],
                    flag_phis: vec![],
                    insts: vec![
                        X86Inst {
                            dst: Some(ValueId(0)),
                            op: X86Op::EntryGpr(Gpr::Rbx),
                            guest_rip: 0x14000_1000,
                            flag_def: None,
                            dst_width: None,
                        },
                        X86Inst {
                            dst: Some(ValueId(1)),
                            op: X86Op::EntryGpr(Gpr::Rsp),
                            guest_rip: 0x14000_1000,
                            flag_def: None,
                            dst_width: None,
                        },
                    ],
                    term: Terminator::Jump(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    guest_rip: 0x14000_1004,
                    phis: vec![],
                    flag_phis: vec![],
                    insts: vec![
                        X86Inst {
                            dst: Some(ValueId(2)),
                            op: X86Op::CallExternal {
                                target: ValueId(0),
                                next_rip: 0x14000_1009,
                                deopt: DeoptState {
                                    guest_rip: 0x14000_1004,
                                    live_gprs: vec![(Gpr::Rbx, ValueId(0)), (Gpr::Rsp, ValueId(1))],
                                    live_flags: None,
                                },
                                in_xmms: vec![],
                            },
                            guest_rip: 0x14000_1004,
                            flag_def: None,
                            dst_width: None,
                        },
                        X86Inst {
                            dst: Some(ValueId(3)),
                            op: X86Op::CallResultGpr {
                                call_id: ValueId(2),
                                gpr: Gpr::Rbx,
                            },
                            guest_rip: 0x14000_1009,
                            flag_def: None,
                            dst_width: None,
                        },
                    ],
                    term: Terminator::Jump(BlockId(2)),
                },
                BasicBlock {
                    id: BlockId(2),
                    guest_rip: 0x14000_1009,
                    phis: vec![],
                    flag_phis: vec![],
                    insts: vec![],
                    term: Terminator::Ret {
                        ret_val: None,
                        rsp_out: ValueId(1),
                        out_gprs: vec![(Gpr::Rbx, ValueId(3))],
                        out_xmms: vec![],
                    },
                },
            ],
            next_value_id: 4,
            next_flag_id: 0,
        };
        let empty = BTreeMap::new();
        let entry_sync = compute_block_entry_sync(&func, true, &empty);
        assert_eq!(entry_sync[&BlockId(1)].gprs.get(&Gpr::Rbx), Some(&ValueId(0)));
        assert_eq!(entry_sync[&BlockId(2)].gprs.get(&Gpr::Rbx), Some(&ValueId(3)));
        assert_eq!(entry_sync[&BlockId(2)].gprs.get(&Gpr::Rsp), None);
    }
}
