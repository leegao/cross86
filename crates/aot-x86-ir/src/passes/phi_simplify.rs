//! Trivial PHI elimination and unused PHI / entry-load pruning over `x86-SSA` IR
//! (Checkpoint v20, Unknown #121).
//!
//! `lift.rs` conservatively inserts SSA `PhiNode`s for every architectural GPR
//! and XMM at every multi-predecessor join block. When a register is untouched
//! across a diamond or loop, its PHI is trivial (`phi(V, V, ..., self) == V`)
//! yet was previously retained because `CallDirect` / `CallExternal` / `Ret`
//! capture all architectural registers. Retaining thousands of trivial PHIs
//! bloated initial LLVM IR to 38–61 KB/function and broke `state_sync` matches
//! across join blocks.
//!
//! This pass iterates to fixpoint:
//! 1. Collapses every trivial `PhiNode` (all non-self incoming values identical)
//!    by rewriting all `ValueId` uses across `phis`, `insts`, and `term`.
//! 2. Prunes any `PhiNode` whose `dst` has zero remaining uses.
//! 3. Prunes any `EntryGpr` / `EntryXmm` in `BlockId(0)` with zero remaining uses.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ValueId, X86Function, X86Op};

/// Returns the single unique non-self incoming value of a `PhiNode`, if trivial.
fn trivial_phi_replacement(dst: ValueId, incoming: &[(crate::ir::BlockId, ValueId)]) -> Option<ValueId> {
    let mut unique: Option<ValueId> = None;
    for &(_, v) in incoming {
        if v == dst {
            continue;
        }
        match unique {
            None => unique = Some(v),
            Some(prev) if prev == v => {}
            Some(_) => return None,
        }
    }
    unique
}

/// Resolves transitive chains `a -> b -> c` in `subst`, guarding against cycles.
fn resolve_subst(mut v: ValueId, subst: &BTreeMap<ValueId, ValueId>) -> ValueId {
    let mut hops = 0usize;
    while let Some(&next) = subst.get(&v) {
        if next == v || hops > subst.len() {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

/// Runs trivial PHI collapse and dead PHI / entry-register pruning to fixpoint.
/// Returns `(trivial_collapsed, dead_pruned)`.
pub fn run(func: &mut X86Function) -> (usize, usize) {
    let mut total_collapsed = 0usize;
    let mut total_pruned = 0usize;

    loop {
        let mut iter_changed = false;

        // 1. Collapse all trivial PHIs in one sweep.
        let mut subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for b in &func.blocks {
            for phi in &b.phis {
                if let Some(rep) = trivial_phi_replacement(phi.dst, &phi.incoming) {
                    subst.insert(phi.dst, rep);
                }
            }
        }

        if !subst.is_empty() {
            // Flatten chains before rewriting.
            let flat: BTreeMap<ValueId, ValueId> = subst
                .keys()
                .map(|&k| (k, resolve_subst(k, &subst)))
                .filter(|(k, v)| k != v)
                .collect();

            if !flat.is_empty() {
                let rewrite = |v: &mut ValueId| {
                    if let Some(&rep) = flat.get(v) {
                        *v = rep;
                    }
                };
                for b in &mut func.blocks {
                    for phi in &mut b.phis {
                        for (_, inc) in &mut phi.incoming {
                            rewrite(inc);
                        }
                    }
                    for inst in &mut b.insts {
                        inst.visit_values_mut(rewrite);
                    }
                    b.term.visit_values_mut(rewrite);
                    let before = b.phis.len();
                    b.phis.retain(|p| !flat.contains_key(&p.dst));
                    total_collapsed += before - b.phis.len();
                }
                iter_changed = true;
            }
        }

        // 2. Prune dead PHIs with zero uses.
        let mut used: BTreeSet<ValueId> = BTreeSet::new();
        for b in &func.blocks {
            for inst in &b.insts {
                for v in inst.used_values() {
                    used.insert(v);
                }
            }
            for v in b.term.used_values() {
                used.insert(v);
            }
            for phi in &b.phis {
                for &(_, v) in &phi.incoming {
                    if v != phi.dst {
                        used.insert(v);
                    }
                }
            }
        }

        let mut removed = 0usize;
        for b in &mut func.blocks {
            let before = b.phis.len();
            b.phis.retain(|p| used.contains(&p.dst));
            removed += before - b.phis.len();
        }
        total_pruned += removed;
        if removed > 0 {
            iter_changed = true;
        }

        if !iter_changed {
            // 3. Final cleanup of unused EntryGpr / EntryXmm in BlockId(0).
            if let Some(entry) = func.blocks.first_mut() {
                entry.insts.retain(|inst| {
                    if let (Some(d), X86Op::EntryXmm(_) | X86Op::EntryGpr(_)) = (inst.dst, &inst.op)
                    {
                        used.contains(&d)
                    } else {
                        true
                    }
                });
            }
            break;
        }
    }

    (total_collapsed, total_pruned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, BlockId, Gpr, PhiNode, Terminator, Width, X86Inst};

    #[test]
    fn collapses_trivial_diamond_and_loop_phis() {
        let mut f = X86Function::new("trivial_phi_test", 0x1000);
        let v_rax = f.alloc_value();
        let v_rsp = f.alloc_value();
        let v_cond = f.alloc_value();
        let v_phi_join = f.alloc_value();
        let v_phi_loop = f.alloc_value();

        // bb0: entry -> cond branch to bb1 / bb2
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst { dst: Some(v_rax), dst_width: Some(Width::W64), flag_def: None, guest_rip: 0x1000, op: X86Op::EntryGpr(Gpr::Rax) },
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
            insts: vec![],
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
        // bb3: diamond join + self-loop with trivial phis
        f.blocks.push(BasicBlock {
            id: BlockId(3),
            guest_rip: 0x1030,
            phis: vec![
                PhiNode {
                    dst: v_phi_join,
                    width: Width::W64,
                    incoming: vec![(BlockId(1), v_rax), (BlockId(2), v_rax)],
                },
                PhiNode {
                    dst: v_phi_loop,
                    width: Width::W64,
                    incoming: vec![(BlockId(1), v_phi_join), (BlockId(2), v_phi_join), (BlockId(3), v_phi_loop)],
                },
            ],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: Some(v_phi_loop),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_phi_loop)],
                out_xmms: vec![],
            },
        });

        let (collapsed, _pruned) = run(&mut f);
        assert_eq!(collapsed, 2);
        assert!(f.blocks[3].phis.is_empty());
        match &f.blocks[3].term {
            Terminator::Ret { ret_val, out_gprs, .. } => {
                assert_eq!(*ret_val, Some(v_rax));
                assert_eq!(out_gprs[0], (Gpr::Rax, v_rax));
            }
            _ => panic!("expected Ret"),
        }
    }
}
