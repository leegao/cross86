//! Phase B1 (Tier 2): Whole-Program Selective TSO Function Classifier.
//!
//! Empirically, <1% of functions in real Windows x86-64 binaries contain synchronization
//! primitives (`zstd.exe`: 4/1,278 = 0.31%; `AIO-Graphics-Test-64bit.exe`: 22/2,266 = 0.97%),
//! yet `--tso-mode=strict` forces 100% of functions to pay a 2.5x-3.1x TSO barrier and
//! LLVM optimization-suppression tax.
//!
//! Under `--tso-mode=selective`, this pass classifies every lifted function into:
//! - **`TsoClass::StrictTso` (Class 1, ~1%-5% of functions):**
//!   Functions that contain explicit x86 synchronization (`LOCK` RMW, mem-`XCHG`, `MFENCE`/
//!   `SFENCE`/`LFENCE`), hit PE `VolatileMetadata` ranges, contain an invariant-address
//!   spin-wait / polling loop (e.g., `while (!flag) {}` or SPSC `while (head == tail) {}`),
//!   are explicitly listed via `--tso-strict-rva`, or lie within a bounded 1-hop neighborhood
//!   of a small (`<= 256B`) sync helper (without poisoning strided bulk streaming loops).
//! - **`TsoClass::RelaxedDrf` (Class 0, ~95%-99% of functions):**
//!   Data-race-free compute, codec, parser, and IO-buffer functions. Compiled with relaxed
//!   normal loads/stores while preserving full ARM64 atomics on `LOCK`/RMW, full `dmb` on
//!   explicit fences, and full boundary ordering at OS syscall / `@__c86_ext_call` boundaries.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BlockId, MemProvenance, Terminator, ValueId, X86Function, X86Op,
};

/// Whole-program selective TSO compilation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelectiveTsoMode {
    /// Disabled: use uniform `--tso-mode=strict` or `--tso-mode=relaxed`.
    #[default]
    Off,
    /// Class 0 = relaxed normal loads/stores; Class 1 = strict TSO.
    Selective,
    /// Class 0 = relaxed loads + loop/vector stores, with `dmb ishst` on non-loop scalar
    /// `HeapOrGlobal` stores (protects non-looping pointer/flag publish `MP` patterns);
    /// Class 1 = strict TSO.
    SelectiveStoreRelease,
}

/// Per-function TSO classification result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TsoClass {
    /// Data-race-free compute/IO function: normal loads/stores relaxed.
    RelaxedDrf,
    /// Synchronization or lock-free suspect: full strict TSO pipeline.
    StrictTso,
}

/// Compact per-function summary collected during the streaming metadata pre-pass.
#[derive(Debug, Clone)]
pub struct FunctionSyncSummary {
    pub va: u64,
    pub guest_bytes: u32,
    pub has_explicit_sync: bool,
    pub has_vol_meta_hit: bool,
    pub has_spin_wait_loop: bool,
    pub has_strided_bulk_loop: bool,
    pub direct_callees: Vec<u64>,
}

/// Aggregate classification statistics for compile-time diagnostics.
#[derive(Debug, Clone, Default)]
pub struct SelectiveTsoStats {
    pub total_funcs: usize,
    pub strict_funcs: usize,
    pub relaxed_funcs: usize,
    pub by_explicit_sync: usize,
    pub by_vol_meta: usize,
    pub by_spin_loop: usize,
    pub by_1hop_helper: usize,
    pub by_explicit_rva: usize,
}

/// Maximum guest byte size of a `StrictTso` helper eligible to propagate 1-hop taint
/// to its callers/callees. Keeps propagation focused on small lock/atomic wrappers
/// (`spin_lock`, `atomic_load_acquire`, etc.) rather than large driver functions.
const SYNC_HELPER_MAX_BYTES: u32 = 256;

/// Returns true if `rip` (relative to `image_base`) falls inside any PE `VolatileMetadata`
/// `(start_rva, end_rva)` range.
fn rip_in_vol_ranges(guest_rip: u64, image_base: u64, vol_ranges: &[(u32, u32)]) -> bool {
    if vol_ranges.is_empty() || guest_rip < image_base {
        return false;
    }
    let rva = (guest_rip - image_base) as u32;
    vol_ranges.iter().any(|&(lo, hi)| rva >= lo && rva < hi)
}

/// Identify natural loops via simple backedge detection (`bb_idx(succ) <= bb_idx(pred)` in
/// RPO/block order, which matches `lift.rs` layout) and return a map `header_bb -> loop_bbs`.
pub fn detect_natural_loops(func: &X86Function) -> BTreeMap<BlockId, BTreeSet<BlockId>> {
    let mut bb_index: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (idx, b) in func.blocks.iter().enumerate() {
        bb_index.insert(b.id, idx);
        preds.entry(b.id).or_default();
    }
    let mut backedges: Vec<(BlockId, BlockId)> = Vec::new();
    for b in &func.blocks {
        let src_idx = bb_index[&b.id];
        let mut succs: Vec<BlockId> = Vec::new();
        match &b.term {
            Terminator::Jump(t) => succs.push(*t),
            Terminator::CondBranch { then_bb, else_bb, .. } => {
                succs.push(*then_bb);
                succs.push(*else_bb);
            }
            Terminator::Switch { targets, default, .. } => {
                for &t in targets {
                    succs.push(t);
                }
                succs.push(*default);
            }
            Terminator::Ret { .. } | Terminator::Deopt { .. } | Terminator::TailJump { .. } => {}
        }
        for s in succs {
            if let Some(&dst_idx) = bb_index.get(&s) {
                preds.entry(s).or_default().push(b.id);
                if dst_idx <= src_idx {
                    backedges.push((b.id, s));
                }
            }
        }
    }

    let mut loops: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for (tail, hdr) in backedges {
        let entry = loops.entry(hdr).or_default();
        entry.insert(hdr);
        if tail != hdr {
            let mut worklist = vec![tail];
            while let Some(n) = worklist.pop() {
                if entry.insert(n) {
                    if let Some(ps) = preds.get(&n) {
                        for &p in ps {
                            if !entry.contains(&p) {
                                worklist.push(p);
                            }
                        }
                    }
                }
            }
        }
    }
    loops
}

/// Inspect a post-lift `X86Function` (after `stack_provenance` / `rdata_provenance`) to
/// extract its synchronization and loop structure summary.
pub fn summarize_function_sync(
    func: &X86Function,
    guest_bytes: u32,
    image_base: u64,
    vol_ranges: &[(u32, u32)],
) -> FunctionSyncSummary {
    let mut has_explicit_sync = false;
    let mut has_vol_meta_hit = false;
    let mut direct_callees: BTreeSet<u64> = BTreeSet::new();

    // Map ValueId / FlagTokenId -> defining block + full operand dependencies (v44 precision).
    let mut phi_blocks: BTreeMap<ValueId, BlockId> = BTreeMap::new();
    let mut val_def_block: BTreeMap<ValueId, BlockId> = BTreeMap::new();
    let mut val_inputs: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut flag_inputs: BTreeMap<crate::ir::FlagTokenId, Vec<ValueId>> = BTreeMap::new();

    for b in &func.blocks {
        for phi in &b.phis {
            phi_blocks.insert(phi.dst, b.id);
            val_def_block.insert(phi.dst, b.id);
            let ins: Vec<ValueId> = phi.incoming.iter().map(|&(_, v)| v).collect();
            val_inputs.insert(phi.dst, ins);
        }
        for inst in &b.insts {
            if rip_in_vol_ranges(inst.guest_rip, image_base, vol_ranges) {
                has_vol_meta_hit = true;
            }
            let uses = inst.used_values();
            if let Some(fdef) = inst.flag_def {
                flag_inputs.insert(fdef, uses.clone());
            }
            if let Some(dst) = inst.dst {
                val_def_block.insert(dst, b.id);
                match &inst.op {
                    X86Op::EvalCond { flags, .. } | X86Op::EvalFlag { flags, .. } => {
                        if let Some(fins) = flag_inputs.get(flags) {
                            val_inputs.insert(dst, fins.clone());
                        }
                    }
                    _ => {
                        if !uses.is_empty() {
                            val_inputs.insert(dst, uses);
                        }
                    }
                }
            }
            match &inst.op {
                X86Op::AtomicCmpxchg { .. }
                | X86Op::AtomicXadd { .. }
                | X86Op::AtomicXchg { .. }
                | X86Op::Fence(_) => {
                    has_explicit_sync = true;
                }
                X86Op::CallDirect { target_va, .. } => {
                    direct_callees.insert(*target_va);
                }
                X86Op::Load { order, .. } | X86Op::LoadScalarFp { order, .. }
                | X86Op::Store { order, .. } | X86Op::StoreScalarFp { order, .. } => {
                    if matches!(order, crate::ir::MemOrder::SeqCst) {
                        has_explicit_sync = true;
                    }
                }
                _ => {}
            }
        }
    }

    let loops = detect_natural_loops(func);
    let mut has_spin_wait_loop = false;
    let mut has_strided_bulk_loop = false;

    for (_hdr, loop_bbs) in &loops {
        // Values defined inside this loop (excluding loop-invariant values defined outside).
        let is_loop_variant = |v: ValueId| -> bool {
            let mut visited = BTreeSet::new();
            let mut stack = vec![v];
            let mut steps = 0usize;
            while let Some(cur) = stack.pop() {
                if !visited.insert(cur) || steps > 32 {
                    continue;
                }
                steps += 1;
                if let Some(&pbb) = phi_blocks.get(&cur) {
                    if loop_bbs.contains(&pbb) {
                        return true;
                    }
                }
                if let Some(&dbb) = val_def_block.get(&cur) {
                    if loop_bbs.contains(&dbb) {
                        if let Some(ins) = val_inputs.get(&cur) {
                            for &inp in ins {
                                stack.push(inp);
                            }
                        }
                    }
                }
            }
            false
        };

        let mut has_call = false;
        let mut loop_inst_count = 0usize;
        let mut shared_store_count = 0usize;
        let mut stack_store_count = 0usize;
        let mut invariant_shared_loads: BTreeSet<ValueId> = BTreeSet::new();
        let mut strided_shared_ops = 0usize;

        for b in &func.blocks {
            if !loop_bbs.contains(&b.id) {
                continue;
            }
            loop_inst_count += b.insts.len();
            for inst in &b.insts {
                match &inst.op {
                    X86Op::CallDirect { .. } | X86Op::CallExternal { .. } => {
                        has_call = true;
                    }
                    X86Op::Store { addr, prov, .. } | X86Op::StoreScalarFp { addr, prov, .. } => {
                        if matches!(prov, MemProvenance::HeapOrGlobal) {
                            shared_store_count += 1;
                            let base_var = addr.base.map_or(false, |bv| is_loop_variant(bv));
                            let idx_var = addr.index.map_or(false, |(iv, _)| is_loop_variant(iv));
                            if base_var || idx_var {
                                strided_shared_ops += 1;
                            }
                        } else {
                            stack_store_count += 1;
                        }
                    }
                    X86Op::Load { addr, prov, .. } | X86Op::LoadScalarFp { addr, prov, .. } => {
                        if matches!(prov, MemProvenance::HeapOrGlobal) {
                            let base_var = addr.base.map_or(false, |bv| is_loop_variant(bv));
                            let idx_var = addr.index.map_or(false, |(iv, _)| is_loop_variant(iv));
                            if base_var || idx_var {
                                strided_shared_ops += 1;
                            } else if let Some(dst) = inst.dst {
                                invariant_shared_loads.insert(dst);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if strided_shared_ops >= 2 {
            has_strided_bulk_loop = true;
        }

        // Spin-wait polling loop signature (v44 precision):
        // - Small, focused loop (<= 3 blocks, <= 24 IR insts), zero calls, zero shared/stack stores
        // - Zero strided shared memory ops
        // - At least one loop-exit CondBranch whose condition transitively depends on an
        //   invariant shared load (classic `while (flag == 0) {}` / `while (head == tail) {}`).
        if !has_call
            && loop_bbs.len() <= 3
            && loop_inst_count <= 24
            && shared_store_count == 0
            && stack_store_count == 0
            && strided_shared_ops == 0
            && !invariant_shared_loads.is_empty()
        {
            let cond_depends_on_inv_load = |cond: ValueId| -> bool {
                let mut visited = BTreeSet::new();
                let mut stack = vec![cond];
                let mut steps = 0usize;
                while let Some(cur) = stack.pop() {
                    if !visited.insert(cur) || steps > 32 {
                        continue;
                    }
                    steps += 1;
                    if invariant_shared_loads.contains(&cur) {
                        return true;
                    }
                    if let Some(ins) = val_inputs.get(&cur) {
                        for &inp in ins {
                            stack.push(inp);
                        }
                    }
                }
                false
            };

            let exit_depends_on_poll = func.blocks.iter().any(|b| {
                if !loop_bbs.contains(&b.id) {
                    return false;
                }
                if let Terminator::CondBranch { cond, then_bb, else_bb } = b.term {
                    let exits = !loop_bbs.contains(&then_bb) || !loop_bbs.contains(&else_bb);
                    exits && cond_depends_on_inv_load(cond)
                } else {
                    false
                }
            });
            if exit_depends_on_poll {
                has_spin_wait_loop = true;
            }
        }
    }

    FunctionSyncSummary {
        va: func.entry_rip,
        guest_bytes,
        has_explicit_sync,
        has_vol_meta_hit,
        has_spin_wait_loop,
        has_strided_bulk_loop,
        direct_callees: direct_callees.into_iter().collect(),
    }
}

/// Classify all functions in a module using whole-program summaries and explicit RVA overrides.
pub fn classify_whole_program_tso(
    summaries: &[FunctionSyncSummary],
    explicit_strict_rvas: &BTreeSet<u32>,
    image_base: u64,
) -> (BTreeMap<u64, (TsoClass, &'static str)>, SelectiveTsoStats) {
    let mut classes: BTreeMap<u64, (TsoClass, &'static str)> = BTreeMap::new();
    let mut stats = SelectiveTsoStats {
        total_funcs: summaries.len(),
        ..SelectiveTsoStats::default()
    };

    let by_va: BTreeMap<u64, &FunctionSyncSummary> =
        summaries.iter().map(|s| (s.va, s)).collect();

    // Pass 1: Direct local classification seeds.
    let mut small_sync_helpers: BTreeSet<u64> = BTreeSet::new();
    for s in summaries {
        let rva = s.va.saturating_sub(image_base) as u32;
        if explicit_strict_rvas.contains(&rva) {
            classes.insert(s.va, (TsoClass::StrictTso, "explicit_rva"));
            stats.by_explicit_rva += 1;
            if s.guest_bytes <= SYNC_HELPER_MAX_BYTES {
                small_sync_helpers.insert(s.va);
            }
        } else if s.has_explicit_sync {
            classes.insert(s.va, (TsoClass::StrictTso, "atomic/fence"));
            stats.by_explicit_sync += 1;
            if s.guest_bytes <= SYNC_HELPER_MAX_BYTES {
                small_sync_helpers.insert(s.va);
            }
        } else if s.has_vol_meta_hit {
            classes.insert(s.va, (TsoClass::StrictTso, "vol_meta"));
            stats.by_vol_meta += 1;
            if s.guest_bytes <= SYNC_HELPER_MAX_BYTES {
                small_sync_helpers.insert(s.va);
            }
        } else if s.has_spin_wait_loop {
            classes.insert(s.va, (TsoClass::StrictTso, "spin_loop"));
            stats.by_spin_loop += 1;
            if s.guest_bytes <= SYNC_HELPER_MAX_BYTES {
                small_sync_helpers.insert(s.va);
            }
        } else {
            classes.insert(s.va, (TsoClass::RelaxedDrf, "relaxed"));
        }
    }

    // Pass 2: Bounded 1-hop neighborhood around small (`<= 256B`) sync helpers.
    // Never poison a strided bulk streaming/compression/IO kernel.
    let mut promote_1hop: BTreeSet<u64> = BTreeSet::new();
    for s in summaries {
        let is_currently_relaxed = classes
            .get(&s.va)
            .map_or(false, |&(c, _)| c == TsoClass::RelaxedDrf);
        if is_currently_relaxed && !s.has_strided_bulk_loop {
            if s.direct_callees.iter().any(|cva| small_sync_helpers.contains(cva)) {
                promote_1hop.insert(s.va);
            }
        }
        // Also if `s` itself is a small sync helper, promote small non-bulk callees it calls.
        if small_sync_helpers.contains(&s.va) {
            for &cva in &s.direct_callees {
                if let Some(callee) = by_va.get(&cva) {
                    if callee.guest_bytes <= SYNC_HELPER_MAX_BYTES
                        && !callee.has_strided_bulk_loop
                        && classes
                            .get(&cva)
                            .map_or(false, |&(c, _)| c == TsoClass::RelaxedDrf)
                    {
                        promote_1hop.insert(cva);
                    }
                }
            }
        }
    }

    for va in promote_1hop {
        classes.insert(va, (TsoClass::StrictTso, "1hop_sync_helper"));
        stats.by_1hop_helper += 1;
    }

    stats.strict_funcs = classes
        .values()
        .filter(|&&(c, _)| c == TsoClass::StrictTso)
        .count();
    stats.relaxed_funcs = stats.total_funcs.saturating_sub(stats.strict_funcs);

    (classes, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lift::{lift_function, LiftConfig};
    use crate::passes::stack_provenance;

    #[test]
    fn classifies_lock_spinloop_and_strided_kernel_accurately() {
        let base: u64 = 0x140000000;
        let cfg = LiftConfig::default();

        // 1. Atomic helper: `lock xadd qword ptr [rcx], rax; ret` (small <= 256B)
        let lock_va = base + 0x1000;
        let lock_code: [u8; 6] = [0xf0, 0x48, 0x0f, 0xc1, 0x01, 0xc3];
        let mut f_lock = lift_function("lock_xadd", lock_va, &lock_code, &cfg).unwrap();
        stack_provenance::run(&mut f_lock);
        let s_lock = summarize_function_sync(&f_lock, lock_code.len() as u32, base, &[]);
        assert!(s_lock.has_explicit_sync, "LOCK XADD must set has_explicit_sync");

        // 2. Spin-wait loop without PAUSE or LOCK: `L: mov eax, [rcx]; test eax, eax; je L; ret`
        let spin_va = base + 0x2000;
        let spin_code: [u8; 7] = [
            0x8b, 0x01,       // mov eax, [rcx]
            0x85, 0xc0,       // test eax, eax
            0x74, 0xfa,       // je -6 (back to 0)
            0xc3,             // ret
        ];
        let mut f_spin = lift_function("spin_wait", spin_va, &spin_code, &cfg).unwrap();
        stack_provenance::run(&mut f_spin);
        let s_spin = summarize_function_sync(&f_spin, spin_code.len() as u32, base, &[]);
        assert!(!s_spin.has_explicit_sync);
        assert!(s_spin.has_spin_wait_loop, "invariant-address polling loop must be detected");

        // 3. Strided streaming loop (bulk copy/sum): `L: add eax, [rcx]; add rcx, 4; dec edx; jne L; ret`
        let bulk_va = base + 0x3000;
        let bulk_code: [u8; 11] = [
            0x03, 0x01,             // add eax, [rcx]
            0x48, 0x83, 0xc1, 0x04, // add rcx, 4
            0xff, 0xca,             // dec edx
            0x75, 0xf6,             // jne -10 (back to 0)
            0xc3,                   // ret
        ];
        let mut f_bulk = lift_function("bulk_sum", bulk_va, &bulk_code, &cfg).unwrap();
        stack_provenance::run(&mut f_bulk);
        let s_bulk = summarize_function_sync(&f_bulk, bulk_code.len() as u32, base, &[]);
        assert!(!s_bulk.has_explicit_sync);
        assert!(!s_bulk.has_spin_wait_loop, "strided array loop must NOT be misclassified as spin-wait");

        let (classes, stats) =
            classify_whole_program_tso(&[s_lock, s_spin, s_bulk], &BTreeSet::new(), base);
        assert_eq!(classes[&lock_va].0, TsoClass::StrictTso);
        assert_eq!(classes[&spin_va].0, TsoClass::StrictTso);
        assert_eq!(classes[&bulk_va].0, TsoClass::RelaxedDrf);
        assert_eq!(stats.strict_funcs, 2);
        assert_eq!(stats.relaxed_funcs, 1);
    }

    #[test]
    fn explicit_rva_and_vol_meta_force_strict_tso() {
        let base: u64 = 0x140000000;
        let cfg = LiftConfig::default();
        // Plain `mov eax, [rcx]; ret`
        let code: [u8; 3] = [0x8b, 0x01, 0xc3];

        let va_vol = base + 0x4000;
        let f_vol = lift_function("vol_fn", va_vol, &code, &cfg).unwrap();
        let s_vol = summarize_function_sync(&f_vol, 3, base, &[(0x4000, 0x4003)]);
        assert!(s_vol.has_vol_meta_hit);

        let va_rva = base + 0x5000;
        let f_rva = lift_function("rva_fn", va_rva, &code, &cfg).unwrap();
        let s_rva = summarize_function_sync(&f_rva, 3, base, &[]);
        let mut explicit = BTreeSet::new();
        explicit.insert(0x5000u32);

        let (classes, stats) = classify_whole_program_tso(&[s_vol, s_rva], &explicit, base);
        assert_eq!(classes[&va_vol], (TsoClass::StrictTso, "vol_meta"));
        assert_eq!(classes[&va_rva], (TsoClass::StrictTso, "explicit_rva"));
        assert_eq!(stats.by_vol_meta, 1);
        assert_eq!(stats.by_explicit_rva, 1);
    }

    #[test]
    fn v44_lock_inc_is_strict_and_non_polling_invariant_load_loop_is_relaxed() {
        let base: u64 = 0x140000000;
        let cfg = LiftConfig::default();

        // 1. LOCK INC qword ptr [rcx]; ret -> lifts to AtomicXadd -> has_explicit_sync = true
        let lock_inc_code: [u8; 5] = [0xf0, 0x48, 0xff, 0x01, 0xc3];
        let mut f_inc = lift_function("lock_inc_fn", base + 0x4000, &lock_inc_code, &cfg).unwrap();
        stack_provenance::run(&mut f_inc);
        let s_inc = summarize_function_sync(&f_inc, lock_inc_code.len() as u32, base, &[]);
        assert!(s_inc.has_explicit_sync, "LOCK INC must lift to AtomicXadd and set has_explicit_sync");

        // 2. Counter loop reading an invariant struct field `[rcx]` into accumulator `eax`,
        //    exiting on counter `edx` (NOT on `[rcx]`!):
        //    L: add eax, [rcx]; dec edx; jne L; ret
        let non_spin_code: [u8; 7] = [
            0x03, 0x01,       // add eax, [rcx]
            0xff, 0xca,       // dec edx
            0x75, 0xfa,       // jne -6
            0xc3,             // ret
        ];
        let mut f_ns = lift_function("non_spin_acc", base + 0x5000, &non_spin_code, &cfg).unwrap();
        stack_provenance::run(&mut f_ns);
        let s_ns = summarize_function_sync(&f_ns, non_spin_code.len() as u32, base, &[]);
        assert!(!s_ns.has_spin_wait_loop, "counter-controlled loop reading invariant field must NOT be flagged as spin-wait");
    }
}
