//! Phase 2A (Tier 2): Flow-sensitive Fresh-Allocation Provenance pass.
//!
//! Identifies pointers freshly returned in `RAX` from known non-aliasing allocators
//! (`malloc`, `calloc`, `_aligned_malloc`, `HeapAlloc`, `RtlAllocateHeap`, `LocalAlloc`,
//! `GlobalAlloc`, `VirtualAlloc`, C++ `operator new`/`operator new[]` — explicitly
//! excluding `realloc` because an existing escaped pointer could theoretically be
//! aliased in racy guest code).
//!
//! A fresh allocation is provably thread-private until the allocating thread publishes
//! (escapes) the pointer by:
//! 1. Storing the pointer (or any value derived from it) into memory.
//! 2. Passing it to an external call, deopt exit, or direct call without a proven
//!    `callee_no_escape` bitmask for that argument GPR.
//! 3. Using it in an atomic RMW / CMPXCHG instruction.
//!
//! Because initialization code almost always writes fields/arrays *before* publishing
//! the pointer (e.g., `n = malloc(...); n->a = 1; for (...) n->buf[i] = 0; global = n;`),
//! this pass runs a flow-sensitive forward may-have-escaped dataflow analysis over the
//! CFG. Accesses before escape are tagged `MemProvenance::FreshAlloc { escapes: false }`
//! (allowing `tso_relax` to relax them to `MemOrder::Relaxed`), while accesses after
//! escape (including across loop backedges that follow an escape) are tagged
//! `MemProvenance::FreshAlloc { escapes: true }` and retain full TSO ordering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AddrExpr, AluKind, BlockId, Gpr, MemProvenance, ValueId, X86Function, X86Op,
};

/// Known allocator addresses for a PE module (both IAT slot VAs and direct `ff 25` thunk VAs).
#[derive(Debug, Default, Clone)]
pub struct AllocatorSet {
    /// Virtual addresses of PE IAT slots for known fresh-allocation imports
    /// (matched on `CallExternal` whose target is `Load` from `[iat_va]`).
    pub iat_vas: BTreeSet<u64>,
    /// Virtual addresses of 6-byte `ff 25 <disp32>` IAT jump thunks (or known wrapper
    /// functions) targeting known fresh-allocation imports (matched on `CallDirect` or
    /// `CallExternal(Const(va))`).
    pub thunk_vas: BTreeSet<u64>,
}

impl AllocatorSet {
    pub fn is_empty(&self) -> bool {
        self.iat_vas.is_empty() && self.thunk_vas.is_empty()
    }
}

/// Summary statistics returned by `fresh_alloc_provenance::run`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FreshAllocStats {
    pub alloc_roots: usize,
    pub tagged_private: usize,
    pub tagged_escaped: usize,
}

/// Returns `true` if `sym` is a known Win64/CRT fresh-allocation import symbol.
/// Explicitly excludes `realloc` / `HeapReAlloc` / `LocalReAlloc` / `GlobalReAlloc`.
pub fn is_known_fresh_allocator_import(sym: &str) -> bool {
    matches!(
        sym,
        "malloc"
            | "calloc"
            | "_aligned_malloc"
            | "_aligned_offset_malloc"
            | "_malloc_base"
            | "_calloc_base"
            | "HeapAlloc"
            | "RtlAllocateHeap"
            | "LocalAlloc"
            | "GlobalAlloc"
            | "VirtualAlloc"
            | "VirtualAllocEx"
            | "CoTaskMemAlloc"
            | "??2@YAPEAX_K@Z"    // operator new(size_t)
            | "??_U@YAPEAX_K@Z"   // operator new[](size_t)
    )
}

/// Returns the constant VA of an `AddrExpr` if it is a pure absolute/RIP-relative address.
fn const_addr_va(addr: &AddrExpr, const_vals: &BTreeMap<ValueId, u64>) -> Option<u64> {
    if addr.seg_gs || addr.index.is_some() {
        return None;
    }
    match addr.base {
        None => Some(addr.disp as u64),
        Some(b) => const_vals.get(&b).map(|&base| base.wrapping_add(addr.disp as u64)),
    }
}

/// Runs flow-sensitive fresh-allocation provenance analysis on `func`.
pub fn run(
    func: &mut X86Function,
    allocators: &AllocatorSet,
    callee_no_escape: &BTreeMap<u64, u16>,
) -> FreshAllocStats {
    let mut stats = FreshAllocStats::default();
    if allocators.is_empty() || func.blocks.is_empty() {
        return stats;
    }

    // 1. Collect constant values and constant-address loads (for `call qword ptr [iat_va]`).
    let mut const_vals: BTreeMap<ValueId, u64> = BTreeMap::new();
    let mut iat_load_vas: BTreeMap<ValueId, u64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let Some(dst) = inst.dst {
                match &inst.op {
                    X86Op::Const(_, v) => {
                        const_vals.insert(dst, *v);
                    }
                    X86Op::Copy(_, s) => {
                        if let Some(&v) = const_vals.get(s) {
                            const_vals.insert(dst, v);
                        }
                    }
                    X86Op::Load { addr, .. } => {
                        if let Some(va) = const_addr_va(addr, &const_vals) {
                            if allocators.iat_vas.contains(&va) {
                                iat_load_vas.insert(dst, va);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 2. Identify fresh-allocation call tokens and their `CallResultGpr(_, Rax)` root ValueIds.
    let mut alloc_call_tokens: BTreeSet<ValueId> = BTreeSet::new();
    let mut alloc_roots: BTreeSet<ValueId> = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            match &inst.op {
                X86Op::CallDirect { target_va, .. } => {
                    if allocators.thunk_vas.contains(target_va) {
                        alloc_call_tokens.insert(dst);
                    }
                }
                X86Op::CallExternal { target, .. } => {
                    let is_alloc = iat_load_vas.contains_key(target)
                        || const_vals
                            .get(target)
                            .map_or(false, |va| allocators.thunk_vas.contains(va));
                    if is_alloc {
                        alloc_call_tokens.insert(dst);
                    }
                }
                X86Op::CallResultGpr {
                    call_id,
                    gpr: Gpr::Rax,
                } => {
                    if alloc_call_tokens.contains(call_id) {
                        alloc_roots.insert(dst);
                    }
                }
                _ => {}
            }
        }
    }

    stats.alloc_roots = alloc_roots.len();
    if alloc_roots.is_empty() {
        return stats;
    }

    // 3. Propagate derived pointers: `ptr_origin[v] = alloc_id` iff `v` is uniquely derived
    //    from fresh-allocation root `alloc_id` via copies, pointer arithmetic, LEAs, or PHIs.
    let mut ptr_origin: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &root in &alloc_roots {
        ptr_origin.insert(root, root);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            // PHIs: uniquely derived if all non-self incoming arms map to the same `alloc_id`.
            for phi in &b.phis {
                if ptr_origin.contains_key(&phi.dst) {
                    continue;
                }
                let mut common: Option<ValueId> = None;
                let mut ok = true;
                for &(_, in_v) in &phi.incoming {
                    if in_v == phi.dst {
                        continue;
                    }
                    let Some(&orig) = ptr_origin.get(&in_v) else {
                        ok = false;
                        break;
                    };
                    match common {
                        None => common = Some(orig),
                        Some(prev) if prev == orig => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    if let Some(orig) = common {
                        ptr_origin.insert(phi.dst, orig);
                        changed = true;
                    }
                }
            }

            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if ptr_origin.contains_key(&dst) {
                    continue;
                }
                let derived = match &inst.op {
                    X86Op::Copy(_, src) => ptr_origin.get(src).copied(),
                    X86Op::Alu {
                        kind: AluKind::Add,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => match (ptr_origin.get(lhs), ptr_origin.get(rhs)) {
                        (Some(&orig), None) | (None, Some(&orig)) => Some(orig),
                        _ => None,
                    },
                    X86Op::Alu {
                        kind: AluKind::Sub,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => match (ptr_origin.get(lhs), ptr_origin.get(rhs)) {
                        (Some(&orig), None) => Some(orig),
                        _ => None,
                    },
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        let base_orig = addr.base.and_then(|v| ptr_origin.get(&v).copied());
                        let idx_orig = addr.index.and_then(|(v, _)| ptr_origin.get(&v).copied());
                        match (base_orig, idx_orig) {
                            (Some(orig), None) => Some(orig),
                            (None, Some(orig)) if addr.index.map(|(_, s)| s) == Some(1) => {
                                Some(orig)
                            }
                            _ => None,
                        }
                    }
                    X86Op::Select {
                        true_val,
                        false_val,
                        ..
                    } => match (ptr_origin.get(true_val), ptr_origin.get(false_val)) {
                        (Some(&a), Some(&b)) if a == b => Some(a),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(orig) = derived {
                    ptr_origin.insert(dst, orig);
                    changed = true;
                }
            }
        }
    }

    // 4. Build CFG predecessor map for forward may-have-escaped dataflow analysis.
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for b in &func.blocks {
        preds.entry(b.id).or_default();
    }
    for b in &func.blocks {
        for succ in b.term.successors() {
            preds.entry(succ).or_default().push(b.id);
        }
    }

    // Helper: transfer one instruction over `escaped` set.
    let transfer_inst = |inst_dst: Option<ValueId>,
                         op: &X86Op,
                         escaped: &mut BTreeSet<ValueId>| {
        // Re-defining a fresh allocation root in a loop creates a brand-new unescaped object.
        // Sound by SSA dominance: no loop-header PHI can merge an in-loop alloc root with a
        // pre-header value and still retain `ptr_origin == alloc_id`.
        if let Some(dst) = inst_dst {
            if alloc_roots.contains(&dst) {
                escaped.remove(&dst);
                return;
            }
        }

        let mark_if_alloc = |v: ValueId, esc: &mut BTreeSet<ValueId>| {
            if let Some(&orig) = ptr_origin.get(&v) {
                esc.insert(orig);
            }
        };

        match op {
            // Storing the pointer value itself into memory escapes it;
            // storing *into* [alloc_ptr + off] does NOT escape it.
            X86Op::Store { val, .. } | X86Op::StoreScalarFp { val, .. } => {
                mark_if_alloc(*val, escaped);
            }
            X86Op::AtomicXadd { addr, delta, .. } => {
                if let Some(b) = addr.base {
                    mark_if_alloc(b, escaped);
                }
                if let Some((i, _)) = addr.index {
                    mark_if_alloc(i, escaped);
                }
                mark_if_alloc(*delta, escaped);
            }
            X86Op::AtomicXchg { addr, val, .. } => {
                if let Some(b) = addr.base {
                    mark_if_alloc(b, escaped);
                }
                if let Some((i, _)) = addr.index {
                    mark_if_alloc(i, escaped);
                }
                mark_if_alloc(*val, escaped);
            }
            X86Op::AtomicCmpxchg {
                addr,
                expected,
                desired,
                ..
            } => {
                if let Some(b) = addr.base {
                    mark_if_alloc(b, escaped);
                }
                if let Some((i, _)) = addr.index {
                    mark_if_alloc(i, escaped);
                }
                mark_if_alloc(*expected, escaped);
                mark_if_alloc(*desired, escaped);
            }
            X86Op::CallDirect {
                target_va,
                in_gprs,
                in_xmms,
                ..
            } => {
                let no_esc_mask = callee_no_escape.get(target_va).copied().unwrap_or(0);
                for &(gpr, v) in in_gprs {
                    let bit = 1u16 << (gpr as u8);
                    if (no_esc_mask & bit) == 0 {
                        mark_if_alloc(v, escaped);
                    }
                }
                for &(_, v) in in_xmms {
                    mark_if_alloc(v, escaped);
                }
            }
            X86Op::CallExternal { deopt, in_xmms, .. } => {
                for &(_, v) in &deopt.live_gprs {
                    mark_if_alloc(v, escaped);
                }
                for &(_, v) in in_xmms {
                    mark_if_alloc(v, escaped);
                }
            }
            X86Op::DeoptExit { deopt, .. } => {
                for &(_, v) in &deopt.live_gprs {
                    mark_if_alloc(v, escaped);
                }
            }
            X86Op::RepStos { val, .. } => {
                mark_if_alloc(*val, escaped);
            }
            X86Op::RepMovs { src, dst, .. } => {
                // Reading/writing raw bytes via `rep movs` could copy pointers stored inside
                // or alias; conservatively escape if src is a fresh alloc (its contents may
                // be copied out), while writing into fresh alloc `dst` does not escape `dst`.
                mark_if_alloc(*src, escaped);
                let _ = dst;
            }
            _ => {}
        }
    };

    // 5. Forward fixpoint for `escaped_in[B]` and `escaped_out[B]`.
    let mut escaped_in: BTreeMap<BlockId, BTreeSet<ValueId>> = BTreeMap::new();
    let mut escaped_out: BTreeMap<BlockId, BTreeSet<ValueId>> = BTreeMap::new();
    for b in &func.blocks {
        escaped_in.insert(b.id, BTreeSet::new());
        escaped_out.insert(b.id, BTreeSet::new());
    }

    let mut df_changed = true;
    while df_changed {
        df_changed = false;
        for b in &func.blocks {
            let mut in_set = BTreeSet::new();
            if let Some(ps) = preds.get(&b.id) {
                for p in ps {
                    if let Some(pout) = escaped_out.get(p) {
                        in_set.extend(pout.iter().copied());
                    }
                }
            }
            let mut cur = in_set.clone();
            for inst in &b.insts {
                transfer_inst(inst.dst, &inst.op, &mut cur);
            }
            if escaped_in.get(&b.id) != Some(&in_set) {
                escaped_in.insert(b.id, in_set);
                df_changed = true;
            }
            if escaped_out.get(&b.id) != Some(&cur) {
                escaped_out.insert(b.id, cur);
                df_changed = true;
            }
        }
    }

    // 6. Final pass: tag `HeapOrGlobal` loads/stores whose base is a fresh-allocation pointer.
    let addr_fresh_origin = |addr: &AddrExpr| -> Option<ValueId> {
        if addr.seg_gs {
            return None;
        }
        let base_orig = addr.base.and_then(|v| ptr_origin.get(&v).copied());
        let idx_orig = addr.index.and_then(|(v, _)| ptr_origin.get(&v).copied());
        match (base_orig, idx_orig) {
            (Some(orig), None) => Some(orig),
            (None, Some(orig)) if addr.index.map(|(_, s)| s) == Some(1) => Some(orig),
            _ => None,
        }
    };

    for b in &mut func.blocks {
        let mut cur = escaped_in.get(&b.id).cloned().unwrap_or_default();
        for inst in &mut b.insts {
            // Tag memory access BEFORE transferring any escape caused by this instruction
            // (e.g., `store [alloc_ptr], alloc_ptr` itself still writes to `[alloc_ptr]`,
            // though storing `alloc_ptr` escapes it for itself and all subsequent accesses,
            // so we run escape check first for stores whose `val` is an alloc pointer!).
            let self_escapes = match &inst.op {
                X86Op::Store { val, .. } | X86Op::StoreScalarFp { val, .. } => {
                    ptr_origin.contains_key(val)
                }
                _ => false,
            };
            if self_escapes {
                transfer_inst(inst.dst, &inst.op, &mut cur);
            }

            match &mut inst.op {
                X86Op::Load { addr, prov, .. }
                | X86Op::LoadScalarFp { addr, prov, .. }
                | X86Op::Store { addr, prov, .. }
                | X86Op::StoreScalarFp { addr, prov, .. } => {
                    if matches!(*prov, MemProvenance::HeapOrGlobal) {
                        if let Some(orig) = addr_fresh_origin(addr) {
                            let is_esc = cur.contains(&orig);
                            *prov = MemProvenance::FreshAlloc { escapes: is_esc };
                            if is_esc {
                                stats.tagged_escaped += 1;
                            } else {
                                stats.tagged_private += 1;
                            }
                        }
                    }
                }
                _ => {}
            }

            if !self_escapes {
                transfer_inst(inst.dst, &inst.op, &mut cur);
            }
        }
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, DeoptState, MemOrder, MemType, PhiNode, Terminator, Width, X86Inst,
    };
    use crate::passes::tso_relax::{self, TsoConfig};

    fn make_init_then_publish_fn(malloc_thunk_va: u64, helper_va: u64) -> X86Function {
        let mut f = X86Function::new("alloc_init_publish", 0x1000);
        let v_rsp = f.alloc_value();
        let v_glob = f.alloc_value();
        let v_call = f.alloc_value();
        let v_ptr = f.alloc_value();
        let v_one = f.alloc_value();
        let v_two = f.alloc_value();
        let v_ptr_plus8 = f.alloc_value();
        let v_helper_tok = f.alloc_value();
        let v_three = f.alloc_value();
        let v_read_pre = f.alloc_value();
        let v_read_post = f.alloc_value();

                f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                // p = malloc(64)
                X86Inst {
                    dst: Some(v_call),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1000,
                    op: X86Op::CallDirect {
                        target_va: malloc_thunk_va,
                        next_rip: 0x1005,
                        in_gprs: vec![(Gpr::Rsp, v_rsp)],
                        in_xmms: vec![],
                    },
                },
                X86Inst {
                    dst: Some(v_ptr),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1005,
                    op: X86Op::CallResultGpr {
                        call_id: v_call,
                        gpr: Gpr::Rax,
                    },
                },
                X86Inst {
                    dst: Some(v_one),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1006,
                    op: X86Op::Const(Width::W64, 1),
                },
                // Pre-escape store: p->a = 1 (MUST relax)
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1008,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr, 0),
                        val: v_one,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                },
                // Call helper(p) — when helper is no_escape(Rcx), p stays private!
                X86Inst {
                    dst: Some(v_helper_tok),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1010,
                    op: X86Op::CallDirect {
                        target_va: helper_va,
                        next_rip: 0x1015,
                        in_gprs: vec![(Gpr::Rcx, v_ptr), (Gpr::Rsp, v_rsp)],
                        in_xmms: vec![],
                    },
                },
                // Derived pointer p + 8
                X86Inst {
                    dst: Some(v_ptr_plus8),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1015,
                    op: X86Op::Lea(AddrExpr::base_disp(v_ptr, 8)),
                },
                X86Inst {
                    dst: Some(v_two),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1018,
                    op: X86Op::Const(Width::W64, 2),
                },
                // Store [p + 8] = 2 (relaxed iff helper did not escape Rcx)
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x101a,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr_plus8, 0),
                        val: v_two,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                },
                // Read [p + 0] before publish
                X86Inst {
                    dst: Some(v_read_pre),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x101e,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr, 0),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
                // PUBLISH: *global = p  (ESCAPES p!)
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1022,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_glob, 0),
                        val: v_ptr,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                },
                X86Inst {
                    dst: Some(v_three),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x1026,
                    op: X86Op::Const(Width::W64, 3),
                },
                // Post-escape store: p->c = 3 (MUST stay TsoRelease!)
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1028,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr, 16),
                        val: v_three,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                },
                // Post-escape load: read p->c (MUST stay TsoAcquire!)
                X86Inst {
                    dst: Some(v_read_post),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x102c,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr, 16),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
            ],
            term: Terminator::Ret {
                ret_val: Some(v_read_post),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_read_post)],
                out_xmms: vec![],
            },
        });
        f
    }

    #[test]
    fn test_fresh_alloc_pre_escape_relaxed_and_post_escape_tso() {
        let mut allocs = AllocatorSet::default();
        allocs.thunk_vas.insert(0x9000);

        // Case 1: helper_va (0x5000) is proven no_escape for RCX.
        let mut f = make_init_then_publish_fn(0x9000, 0x5000);
        let mut no_esc = BTreeMap::new();
        no_esc.insert(0x5000u64, 1u16 << (Gpr::Rcx as u8));

        let stats = run(&mut f, &allocs, &no_esc);
        assert_eq!(stats.alloc_roots, 1);
        assert_eq!(stats.tagged_private, 3); // 0x1008 store, 0x101a store, 0x101e load
        assert_eq!(stats.tagged_escaped, 2); // 0x1028 store, 0x102c load

        let rstats = tso_relax::run(&mut f, &TsoConfig::default());
        assert_eq!(rstats.relaxed_layer2_fresh_alloc, 3);
        assert_eq!(rstats.remaining_tso, 3); // publish store + post-escape store + post-escape load

        // Case 2: helper_va (0x5000) is NOT in callee_no_escape -> escapes at 0x1010!
        let mut f2 = make_init_then_publish_fn(0x9000, 0x5000);
        let stats2 = run(&mut f2, &allocs, &BTreeMap::new());
        assert_eq!(stats2.tagged_private, 1); // only 0x1008 before helper call
        assert_eq!(stats2.tagged_escaped, 4); // 0x101a, 0x101e, 0x1028, 0x102c all after helper
    }

    #[test]
    fn test_fresh_alloc_iat_indirect_call_and_init_loop() {
        let mut f = X86Function::new("alloc_iat_loop", 0x2000);
        let v_rsp = f.alloc_value();
        let v_iat_ptr = f.alloc_value();
        let v_call = f.alloc_value();
        let v_ptr = f.alloc_value();
        let v_zero = f.alloc_value();
        let v_idx_phi = f.alloc_value();
        let v_idx_next = f.alloc_value();
        let v_one = f.alloc_value();
        let v_cond = f.alloc_value();

                f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x2000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                // Load from IAT slot 0x140020100 (malloc)
                X86Inst {
                    dst: Some(v_iat_ptr),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2000,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::abs(0x140020100),
                        prov: MemProvenance::ImmutableRdata { section_rva: 0x20000 },
                        order: MemOrder::Relaxed,
                    },
                },
                X86Inst {
                    dst: Some(v_call),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2006,
                    op: X86Op::CallExternal {
                        target: v_iat_ptr,
                        next_rip: 0x200c,
                        deopt: DeoptState {
                            guest_rip: 0x200c,
                            live_gprs: vec![(Gpr::Rsp, v_rsp)],
                            live_flags: None,
                        },
                        in_xmms: vec![],
                    },
                },
                X86Inst {
                    dst: Some(v_ptr),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x200c,
                    op: X86Op::CallResultGpr {
                        call_id: v_call,
                        gpr: Gpr::Rax,
                    },
                },
                X86Inst {
                    dst: Some(v_zero),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x200d,
                    op: X86Op::Const(Width::W64, 0),
                },
                X86Inst {
                    dst: Some(v_one),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x200e,
                    op: X86Op::Const(Width::W64, 1),
                },
            ],
            term: Terminator::Jump(BlockId(1)),
        });

        // Init loop: for (i = 0; ...; ++i) p[i] = 0;
        f.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x2010,
            phis: vec![PhiNode {
                dst: v_idx_phi,
                width: Width::W64,
                incoming: vec![(BlockId(0), v_zero), (BlockId(1), v_idx_next)],
            }],
            flag_phis: vec![],
            insts: vec![
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x2010,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr {
                            base: Some(v_ptr),
                            index: Some((v_idx_phi, 8)),
                            disp: 0,
                            seg_gs: false,
                            rip_rel: false,
                        },
                        val: v_zero,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                },
                X86Inst {
                    dst: Some(v_idx_next),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2014,
                    op: X86Op::Alu {
                        kind: AluKind::Add,
                        width: Width::W64,
                        lhs: v_idx_phi,
                        rhs: Some(v_one),
                        carry_in: None,
                        flag_needed: false,
                    },
                },
                X86Inst {
                    dst: Some(v_cond),
                    dst_width: Some(Width::W8),
                    flag_def: None,
                    guest_rip: 0x2018,
                    op: X86Op::Const(Width::W64, 1),
                },
            ],
            term: Terminator::CondBranch {
                cond: v_cond,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
        });

        f.blocks.push(BasicBlock {
            id: BlockId(2),
            guest_rip: 0x2020,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: Some(v_ptr),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_ptr)],
                out_xmms: vec![],
            },
        });

        let mut allocs = AllocatorSet::default();
        allocs.iat_vas.insert(0x140020100);
        let stats = run(&mut f, &allocs, &BTreeMap::new());
        assert_eq!(stats.alloc_roots, 1);
        assert_eq!(stats.tagged_private, 1);
        assert_eq!(stats.tagged_escaped, 0);
        let rstats = tso_relax::run(&mut f, &TsoConfig::default());
        assert_eq!(rstats.relaxed_layer2_fresh_alloc, 1);
    }
}
