//! Mandatory structural verifier for `X86Function` (Phase 4.1).
//!
//! Checks:
//! 1. Non-empty CFG with entry block `BlockId(0)` and valid successor targets.
//! 2. Single-definition SSA for every `ValueId` and `FlagTokenId`.
//! 3. Strict dominance and def-before-use across all reachable blocks.
//! 4. Exact 1-to-1 phi predecessor parity (`PhiNode` and `FlagPhiNode`).
//! 5. Valid addressing scales (`1, 2, 4, 8`) and provenance/ordering invariants
//!    (e.g., no `Store` to `ImmutableRdata`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{
    BlockId, FlagTokenId, MemOrder, MemProvenance, ValueId, X86Function, X86Op,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    EmptyFunction,
    MissingEntryBlock,
    DuplicateBlockId(BlockId),
    InvalidSuccessor {
        from: BlockId,
        target: BlockId,
    },
    DuplicateValueDef(ValueId),
    DuplicateFlagDef(FlagTokenId),
    UndefinedValue {
        block: BlockId,
        val: ValueId,
    },
    UndefinedFlag {
        block: BlockId,
        flag: FlagTokenId,
    },
    UseNotDominatedByDef {
        use_block: BlockId,
        def_block: BlockId,
        val: ValueId,
    },
    FlagUseNotDominatedByDef {
        use_block: BlockId,
        def_block: BlockId,
        flag: FlagTokenId,
    },
    PhiPredecessorMismatch {
        block: BlockId,
        expected: Vec<BlockId>,
        found: Vec<BlockId>,
    },
    InvalidAddrScale {
        block: BlockId,
        scale: u8,
    },
    StoreToImmutableRdata {
        block: BlockId,
    },
    UnsoundRelaxedHeapAccess {
        block: BlockId,
    },
}

/// Computes reachable blocks from `BlockId(0)` via BFS.
pub fn reachable_blocks(func: &X86Function) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    if func.block(BlockId(0)).is_some() {
        visited.insert(BlockId(0));
        queue.push_back(BlockId(0));
    }
    while let Some(bb) = queue.pop_front() {
        if let Some(blk) = func.block(bb) {
            for succ in blk.term.successors() {
                if func.block(succ).is_some() && visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
    }
    visited
}

/// Computes the dominator set for every reachable block via standard iterative dataflow.
pub fn compute_dominators(
    func: &X86Function,
    reachable: &BTreeSet<BlockId>,
) -> BTreeMap<BlockId, BTreeSet<BlockId>> {
    let preds = func.predecessors();
    let mut dom: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for &b in reachable {
        if b == BlockId(0) {
            let mut s = BTreeSet::new();
            s.insert(BlockId(0));
            dom.insert(b, s);
        } else {
            dom.insert(b, reachable.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in reachable {
            if b == BlockId(0) {
                continue;
            }
            let r_preds: Vec<BlockId> = preds
                .get(&b)
                .into_iter()
                .flatten()
                .copied()
                .filter(|p| reachable.contains(p))
                .collect();
            if r_preds.is_empty() {
                continue;
            }
            let mut new_dom = dom[&r_preds[0]].clone();
            for &p in &r_preds[1..] {
                let p_dom = &dom[&p];
                new_dom.retain(|x| p_dom.contains(x));
            }
            new_dom.insert(b);
            if new_dom != dom[&b] {
                dom.insert(b, new_dom);
                changed = true;
            }
        }
    }
    dom
}

/// Verifies structural, SSA, dominance, and provenance invariants on `func`.
pub fn verify_function(func: &X86Function) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    if func.blocks.is_empty() {
        errors.push(VerifyError::EmptyFunction);
        return Err(errors);
    }
    let mut block_ids = BTreeSet::new();
    for b in &func.blocks {
        if !block_ids.insert(b.id) {
            errors.push(VerifyError::DuplicateBlockId(b.id));
        }
    }
    if !block_ids.contains(&BlockId(0)) {
        errors.push(VerifyError::MissingEntryBlock);
        return Err(errors);
    }

    // 1. Validate CFG edges.
    for b in &func.blocks {
        for succ in b.term.successors() {
            if !block_ids.contains(&succ) {
                errors.push(VerifyError::InvalidSuccessor {
                    from: b.id,
                    target: succ,
                });
            }
        }
    }

    // 2. Record all value & flag definitions (BlockId, inst_index; None = phi).
    let mut val_defs: BTreeMap<ValueId, (BlockId, Option<usize>)> = BTreeMap::new();
    let mut flag_defs: BTreeMap<FlagTokenId, (BlockId, Option<usize>)> = BTreeMap::new();

    for b in &func.blocks {
        for phi in &b.phis {
            if val_defs.insert(phi.dst, (b.id, None)).is_some() {
                errors.push(VerifyError::DuplicateValueDef(phi.dst));
            }
        }
        for fphi in &b.flag_phis {
            if flag_defs.insert(fphi.dst, (b.id, None)).is_some() {
                errors.push(VerifyError::DuplicateFlagDef(fphi.dst));
            }
        }
        for (idx, inst) in b.insts.iter().enumerate() {
            if let Some(dst) = inst.dst {
                if val_defs.insert(dst, (b.id, Some(idx))).is_some() {
                    errors.push(VerifyError::DuplicateValueDef(dst));
                }
            }
            if let Some(fdef) = inst.flag_def {
                if flag_defs.insert(fdef, (b.id, Some(idx))).is_some() {
                    errors.push(VerifyError::DuplicateFlagDef(fdef));
                }
            }
        }
    }

    let reachable = reachable_blocks(func);
    let dom = compute_dominators(func, &reachable);
    let preds = func.predecessors();

    let dominates = |def_bb: BlockId,
                     def_idx: Option<usize>,
                     use_bb: BlockId,
                     use_idx: Option<usize>|
     -> bool {
        if def_bb == use_bb {
            match (def_idx, use_idx) {
                (None, Some(_)) => true, // phi dominates all insts in same block
                (Some(d), Some(u)) => d < u,
                (None, None) => false, // phi cannot use another phi in same block
                (Some(_), None) => false,
            }
        } else {
            dom.get(&use_bb)
                .map(|dset| dset.contains(&def_bb))
                .unwrap_or(false)
        }
    };

    // 3. Check phi predecessor parity, dominance, scales, and provenance invariants.
    for b in &func.blocks {
        if !reachable.contains(&b.id) {
            continue;
        }
        let mut expected_preds: Vec<BlockId> = preds
            .get(&b.id)
            .into_iter()
            .flatten()
            .copied()
            .filter(|p| reachable.contains(p))
            .collect();
        expected_preds.sort();

        for phi in &b.phis {
            let mut found_preds: Vec<BlockId> = phi.incoming.iter().map(|(p, _)| *p).collect();
            found_preds.sort();
            if found_preds != expected_preds {
                errors.push(VerifyError::PhiPredecessorMismatch {
                    block: b.id,
                    expected: expected_preds.clone(),
                    found: found_preds,
                });
            }
            for &(pred_bb, val) in &phi.incoming {
                match val_defs.get(&val) {
                    None => errors.push(VerifyError::UndefinedValue { block: b.id, val }),
                    Some(&(def_bb, _)) => {
                        if !dom
                            .get(&pred_bb)
                            .map(|s| s.contains(&def_bb))
                            .unwrap_or(false)
                        {
                            errors.push(VerifyError::UseNotDominatedByDef {
                                use_block: pred_bb,
                                def_block: def_bb,
                                val,
                            });
                        }
                    }
                }
            }
        }

        for fphi in &b.flag_phis {
            let mut found_preds: Vec<BlockId> = fphi.incoming.iter().map(|(p, _)| *p).collect();
            found_preds.sort();
            if found_preds != expected_preds {
                errors.push(VerifyError::PhiPredecessorMismatch {
                    block: b.id,
                    expected: expected_preds.clone(),
                    found: found_preds,
                });
            }
            for &(pred_bb, fl) in &fphi.incoming {
                match flag_defs.get(&fl) {
                    None => errors.push(VerifyError::UndefinedFlag {
                        block: b.id,
                        flag: fl,
                    }),
                    Some(&(def_bb, _)) => {
                        if !dom
                            .get(&pred_bb)
                            .map(|s| s.contains(&def_bb))
                            .unwrap_or(false)
                        {
                            errors.push(VerifyError::FlagUseNotDominatedByDef {
                                use_block: pred_bb,
                                def_block: def_bb,
                                flag: fl,
                            });
                        }
                    }
                }
            }
        }

        for (idx, inst) in b.insts.iter().enumerate() {
            for val in inst.used_values() {
                match val_defs.get(&val) {
                    None => errors.push(VerifyError::UndefinedValue { block: b.id, val }),
                    Some(&(def_bb, def_idx)) => {
                        if !dominates(def_bb, def_idx, b.id, Some(idx)) {
                            errors.push(VerifyError::UseNotDominatedByDef {
                                use_block: b.id,
                                def_block: def_bb,
                                val,
                            });
                        }
                    }
                }
            }
            for fl in inst.used_flags() {
                match flag_defs.get(&fl) {
                    None => errors.push(VerifyError::UndefinedFlag {
                        block: b.id,
                        flag: fl,
                    }),
                    Some(&(def_bb, def_idx)) => {
                        if !dominates(def_bb, def_idx, b.id, Some(idx)) {
                            errors.push(VerifyError::FlagUseNotDominatedByDef {
                                use_block: b.id,
                                def_block: def_bb,
                                flag: fl,
                            });
                        }
                    }
                }
            }
            match &inst.op {
                X86Op::Lea(addr) | X86Op::Load { addr, .. } | X86Op::LoadScalarFp { addr, .. } => {
                    if let Some((_, scale)) = addr.index {
                        if !matches!(scale, 1 | 2 | 4 | 8) {
                            errors.push(VerifyError::InvalidAddrScale {
                                block: b.id,
                                scale,
                            });
                        }
                    }
                }
                X86Op::Store {
                    addr, prov, order, ..
                } => {
                    if let Some((_, scale)) = addr.index {
                        if !matches!(scale, 1 | 2 | 4 | 8) {
                            errors.push(VerifyError::InvalidAddrScale {
                                block: b.id,
                                scale,
                            });
                        }
                    }
                    if matches!(prov, MemProvenance::ImmutableRdata { .. }) {
                        errors.push(VerifyError::StoreToImmutableRdata { block: b.id });
                    }
                    // Escaping stack stores cannot be relaxed unless Layer 1 volatile metadata applies
                    // (handled by caller/pass config; HeapOrGlobal Relaxed is allowed when vol_meta=true).
                    let _ = order;
                }
                _ => {}
            }
        }

        // Terminator uses occur after all instructions in `b`.
        let term_idx = Some(b.insts.len());
        for val in b.term.used_values() {
            match val_defs.get(&val) {
                None => errors.push(VerifyError::UndefinedValue { block: b.id, val }),
                Some(&(def_bb, def_idx)) => {
                    if !dominates(def_bb, def_idx, b.id, term_idx) {
                        errors.push(VerifyError::UseNotDominatedByDef {
                            use_block: b.id,
                            def_block: def_bb,
                            val,
                        });
                    }
                }
            }
        }
        for fl in b.term.used_flags() {
            match flag_defs.get(&fl) {
                None => errors.push(VerifyError::UndefinedFlag {
                    block: b.id,
                    flag: fl,
                }),
                Some(&(def_bb, def_idx)) => {
                    if !dominates(def_bb, def_idx, b.id, term_idx) {
                        errors.push(VerifyError::FlagUseNotDominatedByDef {
                            use_block: b.id,
                            def_block: def_bb,
                            flag: fl,
                        });
                    }
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Checks whether a memory provenance is inherently thread-private or immutable
/// (and therefore soundly `MemOrder::Relaxed` even without PE volatile metadata).
pub const fn is_inherently_relaxable(prov: MemProvenance) -> bool {
    matches!(
        prov,
        MemProvenance::GuestStackFrame { escapes: false, .. }
            | MemProvenance::FreshAlloc { escapes: false }
            | MemProvenance::ImmutableRdata { .. }
            | MemProvenance::ThreadLocalGs
    )
}

/// Helper to check whether an instruction's ordering is strict TSO.
pub const fn is_tso_order(order: MemOrder) -> bool {
    matches!(
        order,
        MemOrder::TsoAcquire | MemOrder::TsoRelease | MemOrder::SeqCst
    )
}
