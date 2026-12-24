//! Phase 2B (Tier 4): Whole-CFG TSO Delay-Set / Redundant Barrier Analysis.
//!
//! Computes sound inter-block TSO barrier decisions for non-atomic `TsoAcquire`
//! loads and `TsoRelease` stores across basic-block boundaries and loop backedges
//! (generalizing the v32 intra-block heuristics in `aot-llvm-v2`).
//!
//! Two-phase monotone dataflow (zero cyclic dependency, 100% sound under ARMv8-A / x86-64 TSO):
//!
//! 1. **Forward Must-Analysis (Store Leading Barrier Selection)**:
//!    Tracks what shared memory operations may have occurred since the last full
//!    inner-shareable barrier (`dmb ish`):
//!    - `CleanAfterFullFence` (top): no shared load and no shared store since last `dmb ish`.
//!      A non-atomic `TsoRelease` store needs **no** leading barrier (`StoreBarrier::None`)
//!      and transitions to `StoreOnlyAfterFullFence`.
//!    - `StoreOnlyAfterFullFence`: at least one shared store, but **no** shared load / call /
//!      atomic since last `dmb ish`. A non-atomic `TsoRelease` store only needs a store-store
//!      barrier (`StoreBarrier::StoreStore`, i.e., `dmb ishst`) to order Store->Store!
//!    - `Dirty` (bottom): function entry, or a shared load / call / `stlr` / `rep` may have
//!      executed since last `dmb ish`. A non-atomic `TsoRelease` store MUST emit a full barrier
//!      (`StoreBarrier::Full`, i.e., `dmb ish`) to order Load->Store and Store->Store, and then
//!      transitions to `StoreOnlyAfterFullFence`.
//!    Meet at block entry: `Clean ⊓ StoreOnly = StoreOnly`, anything `⊓ Dirty = Dirty`.
//!    Relaxed loads/stores (proven stack, `.rdata`, `gs:`, fresh-alloc) do NOT alter the state!
//!
//! 2. **Backward Must-Analysis (Load Trailing Acquire-Fence Elision)**:
//!    Once every `TsoRelease` store's `StoreBarrier` is fixed, computes for each program point
//!    whether **every** outgoing path is guaranteed to hit a leading `Full` (`dmb ish`) barrier
//!    (from a `StoreBarrier::Full` store, `SeqCst` op, or `Atomic*`) *before* any shared load,
//!    `StoreStore`/`None`/atomic store, call, `rep*`, `Ret`, or `Deopt`.
//!    When true right after a non-atomic `TsoAcquire` load, its trailing `fence acquire`
//!    (`dmb ishld`) is provably subsumed by the upcoming `dmb ish` and can be elided.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BlockId, FenceKind, FpWidth, MemOrder, MemType, X86Function, X86Op};
use crate::passes::align_provenance::{self, AlignMap, can_use_tso_atomic};

/// Leading barrier required before a non-atomic `MemOrder::TsoRelease` store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreBarrier {
    /// No leading barrier needed (no shared load or store since last `dmb ish`).
    None,
    /// Only store-store ordering needed (`dmb ishst`, lowered post-`-O2` via `!c86.tso.st_only`).
    StoreStore,
    /// Full Load->Store + Store->Store barrier needed (`fence release` -> `dmb ish`).
    Full,
}

/// Whole-CFG delay-set analysis results keyed by `(BlockId, inst_idx)`.
#[derive(Debug, Default, Clone)]
pub struct TsoBarrierPlan {
    /// Leading barrier decision for every non-atomic `TsoRelease` store.
    pub store_barriers: BTreeMap<(BlockId, usize), StoreBarrier>,
    /// Set of non-atomic `TsoAcquire` loads whose trailing `fence acquire` (`dmb ishld`)
    /// is provably subsumed by a guaranteed upcoming `dmb ish` on all outgoing paths.
    pub elided_load_acquires: BTreeSet<(BlockId, usize)>,
    /// Ops that Tier 5 Bounded-SMT proved can safely lower as Plain (`ldr`/`str`)
    /// instead of atomic (`ldapur`/`stlur`/`ldarb`/`stlrb`) because surrounding
    /// dependencies/barriers already satisfy all required x86-TSO edges.
    pub plain_override_ops: BTreeSet<(BlockId, usize)>,
    /// Summary counters for diagnostics and unit tests.
    pub stores_full: usize,
    pub stores_store_only: usize,
    pub stores_elided: usize,
    pub loads_elided: usize,
}

impl TsoBarrierPlan {
    pub fn store_barrier(&self, bb: BlockId, inst_idx: usize) -> StoreBarrier {
        self.store_barriers
            .get(&(bb, inst_idx))
            .copied()
            .unwrap_or(StoreBarrier::Full)
    }

    pub fn elide_load_acquire(&self, bb: BlockId, inst_idx: usize) -> bool {
        self.elided_load_acquires.contains(&(bb, inst_idx))
    }

    pub fn force_plain(&self, bb: BlockId, inst_idx: usize) -> bool {
        self.plain_override_ops.contains(&(bb, inst_idx))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FwdState {
    /// Top: no shared load or store since last `dmb ish`.
    CleanAfterFullFence,
    /// Middle: only shared stores (no shared loads/calls) since last `dmb ish`.
    StoreOnlyAfterFullFence,
    /// Bottom: shared load, call, function entry, or non-full-fence op occurred.
    Dirty,
}

impl FwdState {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (FwdState::Dirty, _) | (_, FwdState::Dirty) => FwdState::Dirty,
            (FwdState::StoreOnlyAfterFullFence, _) | (_, FwdState::StoreOnlyAfterFullFence) => {
                FwdState::StoreOnlyAfterFullFence
            }
            (FwdState::CleanAfterFullFence, FwdState::CleanAfterFullFence) => {
                FwdState::CleanAfterFullFence
            }
        }
    }
}

/// Runs whole-CFG forward + backward TSO delay-set analysis on `func`
/// (computes alignment provenance internally; assumes `has_lse2 = false`).
pub fn analyze(func: &X86Function, has_rcpc_immo: bool) -> TsoBarrierPlan {
    let align_map = align_provenance::analyze(func);
    analyze_with_align(func, &align_map, has_rcpc_immo, false)
}

/// Runs whole-CFG forward + backward TSO delay-set analysis using a precomputed
/// `AlignMap` and explicit `has_rcpc_immo` / `has_lse2` feature flags (Unknown #136).
pub fn analyze_with_align(
    func: &X86Function,
    align_map: &AlignMap,
    has_rcpc_immo: bool,
    has_lse2: bool,
) -> TsoBarrierPlan {
    analyze_with_features(func, align_map, has_rcpc_immo, has_lse2, false)
}

/// Runs whole-CFG forward + backward TSO delay-set analysis using a precomputed
/// `AlignMap` and explicit `has_rcpc_immo` / `has_lse2` / `has_rcpc3` feature flags
/// (Unknown #136 + Phase 4 / Tier 6).
pub fn analyze_with_features(
    func: &X86Function,
    align_map: &AlignMap,
    has_rcpc_immo: bool,
    has_lse2: bool,
    has_rcpc3: bool,
) -> TsoBarrierPlan {
    let mut plan = TsoBarrierPlan::default();
    if func.blocks.is_empty() {
        return plan;
    }

    let entry_id = func.blocks[0].id;
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for b in &func.blocks {
        preds.entry(b.id).or_default();
    }
    for b in &func.blocks {
        for succ in b.term.successors() {
            preds.entry(succ).or_default().push(b.id);
        }
    }

    let raw_is_atomic = |bb: BlockId, idx: usize, ty: MemType| -> bool {
        can_use_tso_atomic(ty, align_map.inst_addr_align(bb, idx), has_rcpc_immo, has_lse2, has_rcpc3)
    };
    let fp_mem_ty = |fp_w: FpWidth| -> MemType {
        match fp_w {
            FpWidth::F32 => MemType::F32,
            FpWidth::F64 => MemType::F64,
        }
    };

    // Phase B3 cost-model pre-pass: When a `TsoRelease` store `S` would lower to an
    // atomic release store (`stlr`/`stlur`/`stlrb`), but is immediately preceded in
    // the same BB by a non-atomic `TsoAcquire` load `L` (`ldr + dmb ishld`), emitting
    // `stlr`/`stlur` prevents Phase 2 from eliding `L`'s `dmb ishld` (yielding 2
    // barriers: `dmb ishld + stlr`). Forcing `S` to plain (`dmb ish + str`) lets
    // Phase 2 elide `L`'s `dmb ishld` (1 barrier total) and upgrades `FwdState` to
    // `StoreOnlyAfterFullFence` for any following stores.
    let mut coalesced_plain_stores: BTreeSet<(BlockId, usize)> = BTreeSet::new();
    if has_rcpc_immo {
        for b in &func.blocks {
            let mut prev_non_atomic_acq_load = false;
            for (idx, inst) in b.insts.iter().enumerate() {
                match &inst.op {
                    X86Op::Load { ty, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoAcquire => {
                            prev_non_atomic_acq_load = !raw_is_atomic(b.id, idx, *ty);
                        }
                        MemOrder::TsoRelease | MemOrder::SeqCst => {
                            prev_non_atomic_acq_load = false;
                        }
                    },
                    X86Op::LoadScalarFp { fp_w, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoAcquire => {
                            prev_non_atomic_acq_load = !raw_is_atomic(b.id, idx, fp_mem_ty(*fp_w));
                        }
                        MemOrder::TsoRelease | MemOrder::SeqCst => {
                            prev_non_atomic_acq_load = false;
                        }
                    },
                    X86Op::Store { ty, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoRelease => {
                            if prev_non_atomic_acq_load && raw_is_atomic(b.id, idx, *ty) {
                                coalesced_plain_stores.insert((b.id, idx));
                            }
                            prev_non_atomic_acq_load = false;
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            prev_non_atomic_acq_load = false;
                        }
                    },
                    X86Op::StoreScalarFp { fp_w, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoRelease => {
                            if prev_non_atomic_acq_load && raw_is_atomic(b.id, idx, fp_mem_ty(*fp_w)) {
                                coalesced_plain_stores.insert((b.id, idx));
                            }
                            prev_non_atomic_acq_load = false;
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            prev_non_atomic_acq_load = false;
                        }
                    },
                    X86Op::Fence(_)
                    | X86Op::AtomicCmpxchg { .. }
                    | X86Op::AtomicXadd { .. }
                    | X86Op::AtomicXchg { .. }
                    | X86Op::CallDirect { .. }
                    | X86Op::CallExternal { .. } => {
                        prev_non_atomic_acq_load = false;
                    }
                    _ => {}
                }
            }
        }
        plan.plain_override_ops.extend(coalesced_plain_stores.iter().copied());
    }

    let is_atomic_inst = |bb: BlockId, idx: usize, ty: MemType| -> bool {
        !coalesced_plain_stores.contains(&(bb, idx)) && raw_is_atomic(bb, idx, ty)
    };

    // Helper: forward transfer for a single instruction.
    let fwd_transfer = |bb: BlockId, idx: usize, op: &X86Op, state: FwdState| -> (FwdState, Option<StoreBarrier>) {
        match op {
            X86Op::Load { ty, order, .. } => match order {
                MemOrder::Relaxed => (state, None),
                MemOrder::TsoAcquire => (FwdState::Dirty, None),
                MemOrder::TsoRelease | MemOrder::SeqCst => {
                    if is_atomic_inst(bb, idx, *ty) {
                        (FwdState::Dirty, None)
                    } else {
                        // Emits `fence seq_cst; load; fence seq_cst` -> ends with full `dmb ish`.
                        (FwdState::CleanAfterFullFence, None)
                    }
                }
            },
            X86Op::LoadScalarFp { fp_w, order, .. } => match order {
                MemOrder::Relaxed => (state, None),
                MemOrder::TsoAcquire => (FwdState::Dirty, None),
                MemOrder::TsoRelease | MemOrder::SeqCst => {
                    if is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)) { (FwdState::Dirty, None) } else { (FwdState::CleanAfterFullFence, None) }
                }
            },
            X86Op::Store { ty, order, .. } => match order {
                MemOrder::Relaxed => (state, None),
                MemOrder::TsoRelease => {
                    if is_atomic_inst(bb, idx, *ty) {
                        // Phase B3: Even on RCPC2/android-2020/2022 (and i8), if a full `dmb ish`
                        // already dominates with zero intervening shared ops, emit a plain store
                        // (StoreBarrier::None). If only stores occurred since `dmb ish`, `stlr`/`stlur`
                        // orders prior stores and preserves `StoreOnlyAfterFullFence` instead of
                        // dropping to `Dirty` and forcing the next unaligned store to emit `dmb ish`.
                        match state {
                            FwdState::CleanAfterFullFence => {
                                (FwdState::StoreOnlyAfterFullFence, Some(StoreBarrier::None))
                            }
                            FwdState::StoreOnlyAfterFullFence => {
                                (FwdState::StoreOnlyAfterFullFence, None)
                            }
                            FwdState::Dirty => (FwdState::Dirty, None),
                        }
                    } else {
                        let bar = match state {
                            FwdState::CleanAfterFullFence => StoreBarrier::None,
                            FwdState::StoreOnlyAfterFullFence => StoreBarrier::StoreStore,
                            FwdState::Dirty => StoreBarrier::Full,
                        };
                        (FwdState::StoreOnlyAfterFullFence, Some(bar))
                    }
                }
                MemOrder::TsoAcquire | MemOrder::SeqCst => {
                    if is_atomic_inst(bb, idx, *ty) {
                        (FwdState::Dirty, None)
                    } else {
                        // Emits `fence seq_cst; store; fence seq_cst` -> ends with full `dmb ish`.
                        (FwdState::CleanAfterFullFence, None)
                    }
                }
            },
            X86Op::StoreScalarFp { fp_w, order, .. } => match order {
                MemOrder::Relaxed => (state, None),
                MemOrder::TsoRelease => {
                    if is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)) {
                        match state {
                            FwdState::CleanAfterFullFence => {
                                (FwdState::StoreOnlyAfterFullFence, Some(StoreBarrier::None))
                            }
                            FwdState::StoreOnlyAfterFullFence => {
                                (FwdState::StoreOnlyAfterFullFence, None)
                            }
                            FwdState::Dirty => (FwdState::Dirty, None),
                        }
                    } else {
                        let bar = match state {
                            FwdState::CleanAfterFullFence => StoreBarrier::None,
                            FwdState::StoreOnlyAfterFullFence => StoreBarrier::StoreStore,
                            FwdState::Dirty => StoreBarrier::Full,
                        };
                        (FwdState::StoreOnlyAfterFullFence, Some(bar))
                    }
                }
                MemOrder::TsoAcquire | MemOrder::SeqCst => {
                    if is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)) { (FwdState::Dirty, None) } else { (FwdState::CleanAfterFullFence, None) }
                }
            },
            // Full barriers (`MFENCE`, `LOCK` atomics): reset to CleanAfterFullFence.
            X86Op::Fence(FenceKind::Mfence) | X86Op::Cpuid { .. }
            | X86Op::AtomicCmpxchg { .. }
            | X86Op::AtomicXadd { .. }
            | X86Op::AtomicXchg { .. } => (FwdState::CleanAfterFullFence, None),
            // Calls, deopts, and REP string loops may execute arbitrary shared loads/stores.
            X86Op::CallDirect { .. }
            | X86Op::CallExternal { .. }
            | X86Op::DeoptExit { .. }
            | X86Op::RepMovs { .. }
            | X86Op::RepStos { .. }
            | X86Op::RepScas { .. }
            | X86Op::Div { .. }
            | X86Op::Fence(_) => (FwdState::Dirty, None),
            _ => (state, None),
        }
    };

    // -------------------------------------------------------------------------
    // Phase 1: Forward Must-Analysis (greatest fixpoint starting at Top except entry=Dirty)
    // -------------------------------------------------------------------------
    let mut fwd_in: BTreeMap<BlockId, FwdState> = BTreeMap::new();
    let mut fwd_out: BTreeMap<BlockId, FwdState> = BTreeMap::new();
    for b in &func.blocks {
        let init = if b.id == entry_id {
            FwdState::Dirty
        } else {
            FwdState::CleanAfterFullFence
        };
        fwd_in.insert(b.id, init);
        fwd_out.insert(b.id, init);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            let in_st = if b.id == entry_id {
                FwdState::Dirty
            } else {
                let ps = preds.get(&b.id).map(Vec::as_slice).unwrap_or(&[]);
                if ps.is_empty() {
                    FwdState::Dirty
                } else {
                    ps.iter()
                        .fold(FwdState::CleanAfterFullFence, |acc, p| {
                            acc.meet(fwd_out[p])
                        })
                }
            };
            let mut cur = in_st;
            for (idx, inst) in b.insts.iter().enumerate() {
                let (next, _) = fwd_transfer(b.id, idx, &inst.op, cur);
                cur = next;
            }
            if fwd_in[&b.id] != in_st {
                fwd_in.insert(b.id, in_st);
                changed = true;
            }
            if fwd_out[&b.id] != cur {
                fwd_out.insert(b.id, cur);
                changed = true;
            }
        }
    }

    // Record final StoreBarrier decisions.
    for b in &func.blocks {
        let mut cur = fwd_in[&b.id];
        for (idx, inst) in b.insts.iter().enumerate() {
            let (next, bar) = fwd_transfer(b.id, idx, &inst.op, cur);
            if let Some(sb) = bar {
                plan.store_barriers.insert((b.id, idx), sb);
                match sb {
                    StoreBarrier::Full => plan.stores_full += 1,
                    StoreBarrier::StoreStore => plan.stores_store_only += 1,
                    StoreBarrier::None => plan.stores_elided += 1,
                }
            }
            cur = next;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Backward Must-Analysis (elide trailing `fence acquire` on TsoAcquire loads)
    // -------------------------------------------------------------------------
    // `bwd_in[B]` = true iff on ALL paths starting at entry of B, a leading `dmb ish`
    // is guaranteed before any shared load, non-Full store, call, rep*, Ret, or Deopt.
    let mut bwd_in: BTreeMap<BlockId, bool> = BTreeMap::new();
    let mut bwd_out: BTreeMap<BlockId, bool> = BTreeMap::new();
    for b in &func.blocks {
        // Greatest fixpoint: start at `true` (optimistic) and monotonically drop to `false`
        // whenever a path reaches Ret/Deopt/shared op without hitting a leading `dmb ish`.
        // Note: a pure infinite loop with no shared ops has no observable reordering, and
        // any loop with a shared load/call drops to `false` on iteration 1.
        bwd_in.insert(b.id, true);
        bwd_out.insert(b.id, true);
    }

    let store_barriers = &plan.store_barriers;
    let bwd_transfer = |bb: BlockId, idx: usize, op: &X86Op, after: bool| -> bool {
        match op {
            X86Op::Load { ty, order, .. } => match order {
                MemOrder::Relaxed => after,
                MemOrder::TsoAcquire => false,
                MemOrder::TsoRelease | MemOrder::SeqCst => {
                    // Non-atomic SeqCst load emits a LEADING `fence seq_cst` (`dmb ish`).
                    !is_atomic_inst(bb, idx, *ty)
                }
            },
            X86Op::LoadScalarFp { fp_w, order, .. } => match order {
                MemOrder::Relaxed => after,
                MemOrder::TsoAcquire => false,
                MemOrder::TsoRelease | MemOrder::SeqCst => !is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)),
            },
            X86Op::Store { ty, order, .. } => match order {
                MemOrder::Relaxed => after,
                MemOrder::TsoRelease => {
                    if is_atomic_inst(bb, idx, *ty) {
                        false
                    } else {
                        store_barriers.get(&(bb, idx)).copied().unwrap_or(StoreBarrier::Full) == StoreBarrier::Full
                    }
                }
                MemOrder::TsoAcquire | MemOrder::SeqCst => {
                    !is_atomic_inst(bb, idx, *ty)
                }
            },
            X86Op::StoreScalarFp { fp_w, order, .. } => match order {
                MemOrder::Relaxed => after,
                MemOrder::TsoRelease => !is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)) && store_barriers.get(&(bb, idx)).copied().unwrap_or(StoreBarrier::Full) == StoreBarrier::Full,
                MemOrder::TsoAcquire | MemOrder::SeqCst => !is_atomic_inst(bb, idx, fp_mem_ty(*fp_w)),
            },
            // Atomics emit full seq_cst barriers (`dmb ish` / `casal` / `ldaddal` / `swpal`).
            // Note: `casal`/`ldaddal` acquire-release atomics also order prior loads before
            // the atomic's store component, so conservatively `false` unless explicit `dmb ish`;
            // keeping `false` here is extra safe and costs virtually nothing.
            X86Op::Fence(FenceKind::Mfence) | X86Op::Cpuid { .. } => true,
            X86Op::AtomicCmpxchg { .. }
            | X86Op::AtomicXadd { .. }
            | X86Op::AtomicXchg { .. } => false,
            X86Op::CallDirect { .. }
            | X86Op::CallExternal { .. }
            | X86Op::DeoptExit { .. }
            | X86Op::RepMovs { .. }
            | X86Op::RepStos { .. }
            | X86Op::RepScas { .. }
            | X86Op::Div { .. }
            | X86Op::Fence(_) => false,
            _ => after,
        }
    };

    let mut bwd_changed = true;
    while bwd_changed {
        bwd_changed = false;
        for b in func.blocks.iter().rev() {
            let succs = b.term.successors();
            let out_val = if succs.is_empty() {
                false
            } else {
                succs.iter().all(|s| bwd_in[s])
            };
            let mut cur = out_val;
            for (idx, inst) in b.insts.iter().enumerate().rev() {
                cur = bwd_transfer(b.id, idx, &inst.op, cur);
            }
            if bwd_out[&b.id] != out_val {
                bwd_out.insert(b.id, out_val);
                bwd_changed = true;
            }
            if bwd_in[&b.id] != cur {
                bwd_in.insert(b.id, cur);
                bwd_changed = true;
            }
        }
    }

    // Collect elided trailing `fence acquire` loads.
    for b in &func.blocks {
        let mut cur = bwd_out[&b.id];
        for (idx, inst) in b.insts.iter().enumerate().rev() {
            // Phase B3: Elide acquire on BOTH fence-based AND atomic (`ldapr`/`ldapur`/`ldarb`)
            // TsoAcquire loads whenever a full `dmb ish` post-dominates on all paths before any
            // other shared op (`aot-llvm-v2` checks `elide_load_acquire` before atomic emission).
            let is_tso_acquire_load = match &inst.op {
                X86Op::Load { order, .. } => *order == MemOrder::TsoAcquire,
                X86Op::LoadScalarFp { order, .. } => *order == MemOrder::TsoAcquire,
                _ => false,
            };
            if is_tso_acquire_load && cur {
                plan.elided_load_acquires.insert((b.id, idx));
                plan.loads_elided += 1;
            }
            cur = bwd_transfer(b.id, idx, &inst.op, cur);
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Linear Dataflow Unbounded Address-Dependency Load->Load Elision
    // -------------------------------------------------------------------------
    // Under ARMv8-A `aarch64.cat`, `addr-dep` (`dob`) is in `ob`, `dmb.ld` (`bob`)
    // and `ldapur` (`Q`) are in `ob`, and `ob+` is transitive. Scanning each block
    // in reverse order elides `dmb ishld` on `L1` whenever the very next shared
    // memory op in the block is a load `L2` whose address is syntactically data-
    // dependent on `L1` (excluding self-canceling ops like `xor x, x` / `sub x, x`)
    // and `L2` itself has an acquire/barrier (or chains via addr-dep to one).
    for b in &func.blocks {
        let mut chain_ok: BTreeSet<usize> = BTreeSet::new();
        for idx in (0..b.insts.len()).rev() {
            let inst = &b.insts[idx];
            // Phase B3: Addr-dep `L1 -addr-> L2` orders L1 before L2 under `aarch64.cat`
            // regardless of whether L1 would otherwise emit `ldapr`/`ldapur`/`ldarb` or `dmb ishld`.
            let (is_tso_acquire_load, dst_opt, src_addr_opt) = match &inst.op {
                X86Op::Load { addr, order, .. } => {
                    (*order == MemOrder::TsoAcquire, inst.dst, Some(addr))
                }
                X86Op::LoadScalarFp { addr, order, .. } => {
                    (*order == MemOrder::TsoAcquire, inst.dst, Some(addr))
                }
                _ => (false, None, None),
            };
            if !is_tso_acquire_load || plan.elided_load_acquires.contains(&(b.id, idx)) {
                continue;
            }
            let Some(v1) = dst_opt else { continue };
            let mut deps: BTreeSet<crate::ir::ValueId> = BTreeSet::new();
            deps.insert(v1);
            let mut elidable = false;
            for j in (idx + 1)..b.insts.len() {
                let nxt = &b.insts[j];
                match &nxt.op {
                    X86Op::Load { ty: _, addr, order, .. } => {
                        if *order == MemOrder::Relaxed {
                            continue;
                        }
                        if *order == MemOrder::TsoAcquire {
                            let addr_dep = addr.base.map_or(false, |v| deps.contains(&v))
                                || addr.index.map_or(false, |(v, _)| deps.contains(&v));
                            // ARMv8-A CoRR: two loads from the exact same address with no
                            // intervening store/call are coherence-ordered (`fr;rf`), so if L2
                            // is acquire-ordered, L1's trailing `dmb ishld` is redundant.
                            let same_addr = src_addr_opt.map_or(false, |a1| a1 == addr);
                            let l2_ordered = !plan.elided_load_acquires.contains(&(b.id, j))
                                || chain_ok.contains(&j);
                            if (addr_dep || same_addr) && l2_ordered {
                                elidable = true;
                            }
                        }
                        break;
                    }
                    X86Op::LoadScalarFp { fp_w: _, addr, order, .. } => {
                        if *order == MemOrder::Relaxed {
                            continue;
                        }
                        if *order == MemOrder::TsoAcquire {
                            let addr_dep = addr.base.map_or(false, |v| deps.contains(&v))
                                || addr.index.map_or(false, |(v, _)| deps.contains(&v));
                            let same_addr = src_addr_opt.map_or(false, |a1| a1 == addr);
                            let l2_ordered = !plan.elided_load_acquires.contains(&(b.id, j))
                                || chain_ok.contains(&j);
                            if (addr_dep || same_addr) && l2_ordered {
                                elidable = true;
                            }
                        }
                        break;
                    }
                    X86Op::Store { ty, order, .. } => {
                        if *order == MemOrder::Relaxed {
                            continue;
                        }
                        if *order == MemOrder::TsoRelease
                            && !is_atomic_inst(b.id, j, *ty)
                            && plan.store_barrier(b.id, j) == StoreBarrier::Full
                        {
                            elidable = true;
                        }
                        break;
                    }
                    X86Op::StoreScalarFp { fp_w, order, .. } => {
                        if *order == MemOrder::Relaxed {
                            continue;
                        }
                        if *order == MemOrder::TsoRelease
                            && !is_atomic_inst(b.id, j, fp_mem_ty(*fp_w))
                            && plan.store_barrier(b.id, j) == StoreBarrier::Full
                        {
                            elidable = true;
                        }
                        break;
                    }
                    X86Op::Fence(FenceKind::Mfence) | X86Op::Cpuid { .. } => {
                        elidable = true;
                        break;
                    }
                    X86Op::CallDirect { .. }
                    | X86Op::CallExternal { .. }
                    | X86Op::DeoptExit { .. }
                    | X86Op::RepMovs { .. }
                    | X86Op::RepStos { .. }
                    | X86Op::RepScas { .. }
                    | X86Op::AtomicCmpxchg { .. }
                    | X86Op::AtomicXadd { .. }
                    | X86Op::AtomicXchg { .. }
                    | X86Op::Div { .. }
                    | X86Op::Fence(_) => break,
                    _ => {
                        // Propagate syntactic data dependency through pure ALU/address ops,
                        // excluding self-canceling binary ops (`xor x, x`, `sub x, x`) that
                        // LLVM can fold to a constant 0 and sever hardware address dependency.
                        let self_cancel = matches!(
                            &nxt.op,
                            X86Op::Alu {
                                kind: crate::ir::AluKind::Xor | crate::ir::AluKind::Sub,
                                lhs,
                                rhs: Some(rhs),
                                ..
                            } if lhs == rhs
                        );
                        if !self_cancel {
                            if let Some(d) = nxt.dst {
                                if nxt.used_values().iter().any(|u| deps.contains(u)) {
                                    deps.insert(d);
                                }
                            }
                        }
                    }
                }
            }
            if elidable {
                plan.elided_load_acquires.insert((b.id, idx));
                plan.loads_elided += 1;
                chain_ok.insert(idx);
            }
        }
    }

    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        AddrExpr, BasicBlock, BlockId, Gpr, MemOrder, MemProvenance, MemType, Terminator, Width,
        X86Inst,
    };

    #[test]
    fn test_cross_bb_diamond_store_downgrade_and_load_acquire_elision() {
        // BB0: r0 = load [p] (TsoAcquire)
        //      cond_branch -> BB1 / BB2
        // BB1: store [q] = r0 (TsoRelease -> Full) -> jump BB3
        // BB2: store [r] = r0 (TsoRelease -> Full) -> jump BB3
        // BB3: store [s] = r0 (TsoRelease -> StoreStore across BOTH predecessors!) -> ret
        let mut f = X86Function::new("diamond_delay_set", 0x1000);
        let v_rsp = f.alloc_value();
        let v_p = f.alloc_value();
        let v_cond = f.alloc_value();
        let v_r0 = f.alloc_value();

        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![X86Inst {
                dst: Some(v_r0),
                dst_width: Some(Width::W64),
                flag_def: None,
                guest_rip: 0x1000,
                op: X86Op::Load {
                    ty: MemType::I64,
                    addr: AddrExpr::base_disp(v_p, 0),
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoAcquire,
                },
            }],
            term: Terminator::CondBranch {
                cond: v_cond,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
        });
        for (bb_id, disp) in [(BlockId(1), 8), (BlockId(2), 16)] {
            f.blocks.push(BasicBlock {
                id: bb_id,
                guest_rip: 0x1010 + disp as u64,
                phis: vec![],
                flag_phis: vec![],
                insts: vec![X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    guest_rip: 0x1010 + disp as u64,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_p, disp),
                        val: v_r0,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoRelease,
                    },
                }],
                term: Terminator::Jump(BlockId(3)),
            });
        }
        f.blocks.push(BasicBlock {
            id: BlockId(3),
            guest_rip: 0x1030,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![X86Inst {
                dst: None,
                dst_width: None,
                flag_def: None,
                guest_rip: 0x1030,
                op: X86Op::Store {
                    ty: MemType::I64,
                    addr: AddrExpr::base_disp(v_p, 24),
                    val: v_r0,
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoRelease,
                },
            }],
            term: Terminator::Ret {
                ret_val: Some(v_r0),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_r0)],
                out_xmms: vec![],
            },
        });

        let plan = analyze(&f, false);
        // BB1 and BB2 stores must be Full (ordered after BB0's load).
        assert_eq!(plan.store_barrier(BlockId(1), 0), StoreBarrier::Full);
        assert_eq!(plan.store_barrier(BlockId(2), 0), StoreBarrier::Full);
        // BB3's store is preceded by Full on BOTH arms -> downgraded to StoreStore across CFG!
        assert_eq!(plan.store_barrier(BlockId(3), 0), StoreBarrier::StoreStore);
        // BB0's load hits Full on BOTH outgoing arms -> trailing `fence acquire` elided across CFG!
        assert!(plan.elide_load_acquire(BlockId(0), 0));
    }

    #[test]
    fn test_mp_load_load_never_elides_acquire() {
        // Consumer in MP: r1 = load [flag]; r2 = load [data]; ret
        let mut f = X86Function::new("mp_consumer", 0x2000);
        let v_rsp = f.alloc_value();
        let v_p = f.alloc_value();
        let v_flag = f.alloc_value();
        let v_data = f.alloc_value();

        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x2000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst {
                    dst: Some(v_flag),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2000,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_p, 0),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
                X86Inst {
                    dst: Some(v_data),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2004,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_p, 8),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
            ],
            term: Terminator::Ret {
                ret_val: Some(v_data),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_data)],
                out_xmms: vec![],
            },
        });

        let plan = analyze(&f, false);
        // Neither load may elide its trailing `fence acquire`!
        assert!(!plan.elide_load_acquire(BlockId(0), 0));
        assert!(!plan.elide_load_acquire(BlockId(0), 1));
    }

    #[test]
    fn test_loop_backedge_store_only_downgrades_to_store_store() {
        // BB0 (preheader): store [p] = 1 (Full -> StoreOnly) -> jump BB1
        // BB1 (loop):      store [p + 8] = 2 (StoreStore via preheader + backedge!) -> branch BB1/BB2
        // BB2 (exit):      ret
        let mut f = X86Function::new("store_only_loop", 0x3000);
        let v_rsp = f.alloc_value();
        let v_p = f.alloc_value();
        let v_val = f.alloc_value();
        let v_cond = f.alloc_value();

        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x3000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![X86Inst {
                dst: None,
                dst_width: None,
                flag_def: None,
                guest_rip: 0x3000,
                op: X86Op::Store {
                    ty: MemType::I64,
                    addr: AddrExpr::base_disp(v_p, 0),
                    val: v_val,
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoRelease,
                },
            }],
            term: Terminator::Jump(BlockId(1)),
        });
        f.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x3010,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![X86Inst {
                dst: None,
                dst_width: None,
                flag_def: None,
                guest_rip: 0x3010,
                op: X86Op::Store {
                    ty: MemType::I64,
                    addr: AddrExpr::base_disp(v_p, 8),
                    val: v_val,
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoRelease,
                },
            }],
            term: Terminator::CondBranch {
                cond: v_cond,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
        });
        f.blocks.push(BasicBlock {
            id: BlockId(2),
            guest_rip: 0x3020,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: None,
                rsp_out: v_rsp,
                out_gprs: vec![],
                out_xmms: vec![],
            },
        });

        let plan = analyze(&f, false);
        assert_eq!(plan.store_barrier(BlockId(0), 0), StoreBarrier::Full);
        assert_eq!(plan.store_barrier(BlockId(1), 0), StoreBarrier::StoreStore);
    }

    #[test]
    fn phase3_unbounded_addr_dep_chain_elides_intermediate_dmb_ishld() {
        // L1: mov rax, [rcx]
        // L2: mov rax, [rax + 8]
        // L3: mov rax, [rax + 16]
        // L4: mov rax, [rax + 24]
        // ret
        let code: &[u8] = &[
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0x48, 0x8b, 0x40, 0x08,       // mov rax, [rax+8]
            0x48, 0x8b, 0x40, 0x10,       // mov rax, [rax+16]
            0x48, 0x8b, 0x40, 0x18,       // mov rax, [rax+24]
            0xc3,                         // ret
        ];
        let mut func = crate::lift::lift_function("addr_dep_chain", 0x140009000, code, &crate::lift::LiftConfig::default()).expect("lift");
        crate::passes::run_default_pipeline(&mut func, &crate::passes::tso_relax::TsoConfig::default());
        let plan = analyze(&func, false);
        assert!(
            plan.loads_elided >= 3,
            "3 intermediate loads in 4-hop addr-dep chain must have dmb ishld elided, got {}",
            plan.loads_elided
        );
    }

    #[test]
    fn phase_b3_rcpc2_elides_atomic_load_before_dmb_ish_and_addr_dep_chain() {
        // and rcx, -16; mov rax, [rcx] (16B-aligned heap TsoAcquire -> atomic on android-2020)
        // mov rdx, [rax+8] (addr-dep on rax -> elides L1)
        // movzx r8d, byte ptr [rdx] (1B atomic TsoAcquire before unaligned store -> elides L3)
        // mov [r9+3], rdx (unaligned 8B TsoRelease -> dmb ish + str)
        // ret
        let code: &[u8] = &[
            0x48, 0x83, 0xe1, 0xf0,       // and rcx, -16
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0x48, 0x8b, 0x50, 0x08,       // mov rdx, [rax+8]
            0x44, 0x0f, 0xb6, 0x02,       // movzx r8d, byte ptr [rdx]
            0x49, 0x89, 0x51, 0x03,       // mov [r9+3], rdx
            0xc3,                         // ret
        ];
        let mut func = crate::lift::lift_function("b3_rcpc2_elide", 0x140009100, code, &crate::lift::LiftConfig::default()).expect("lift");
        crate::passes::run_default_pipeline(&mut func, &crate::passes::tso_relax::TsoConfig::default());
        let plan = analyze(&func, true);
        assert!(
            plan.loads_elided >= 2,
            "Phase B3 must elide both aligned addr-dep L1 and pre-dmb-ish 1B L3 under +rcpc-immo, got {}",
            plan.loads_elided
        );
    }

    #[test]
    fn phase_b3_rcpc2_store_after_full_fence_elides_and_preserves_store_only() {
        // mfence; mov [rcx], al; mov [rcx+1], al; mov [rcx+3], rax; ret
        let code: &[u8] = &[
            0x0f, 0xae, 0xf0,             // mfence
            0x88, 0x01,                   // mov byte ptr [rcx], al
            0x88, 0x41, 0x01,             // mov byte ptr [rcx+1], al
            0x48, 0x89, 0x41, 0x03,       // mov qword ptr [rcx+3], rax
            0xc3,                         // ret
        ];
        let mut func = crate::lift::lift_function("b3_rcpc2_store_chain", 0x140009200, code, &crate::lift::LiftConfig::default()).expect("lift");
        crate::passes::run_default_pipeline(&mut func, &crate::passes::tso_relax::TsoConfig::default());
        let plan = analyze(&func, true);
        assert!(plan.stores_elided >= 1, "S1 after mfence must get StoreBarrier::None, got {}", plan.stores_elided);
        assert!(plan.stores_store_only >= 1, "S3 after atomic S2 must stay StoreStore (not Full), got {}", plan.stores_store_only);
        assert_eq!(plan.stores_full, 0, "no full dmb ish should be emitted after mfence");
    }

    #[test]
    fn phase_b3_rcpc2_coalesces_plain_store_after_non_atomic_load() {
        // Unaligned 8B load (non-atomic: ldr + dmb ishld) followed immediately by 1B store
        // (normally atomic stlrb). Under +rcpc-immo, Phase B3 (v48) forces the 1B store to
        // plain `dmb ish + strb` so Phase 2 elides the load's `dmb ishld` (1 barrier instead of 2).
        let code: &[u8] = &[
            0x48, 0x8b, 0x41, 0x03,       // mov rax, qword ptr [rcx+3] (unaligned -> non-atomic)
            0x88, 0x02,                   // mov byte ptr [rdx], al     (1B -> atomic stlrb candidate)
            0xc3,                         // ret
        ];
        let mut func = crate::lift::lift_function("b3_rcpc2_coalesce_store", 0x140009300, code, &crate::lift::LiftConfig::default()).expect("lift");
        crate::passes::run_default_pipeline(&mut func, &crate::passes::tso_relax::TsoConfig::default());
        let plan = analyze(&func, true);
        assert!(
            !plan.plain_override_ops.is_empty(),
            "Phase B3 must override atomic 1B store to plain dmb ish + strb when preceded by non-atomic load"
        );
        assert!(
            plan.loads_elided >= 1,
            "Phase 2 must elide the preceding non-atomic load's dmb ishld once store uses dmb ish, got {}",
            plan.loads_elided
        );
    }

    #[test]
    fn test_unknown184_same_addr_corr_elides_first_load_acquire() {
        let mut f = X86Function::new("corr_same_addr", 0x2000);
        let v_rsp = f.alloc_value();
        let v_p = f.alloc_value();
        let v_a = f.alloc_value();
        let v_b = f.alloc_value();
        let addr = AddrExpr::base_disp(v_p, 8);
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x2000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst {
                    dst: Some(v_a),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2000,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr: addr.clone(),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
                X86Inst {
                    dst: Some(v_b),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    guest_rip: 0x2004,
                    op: X86Op::Load {
                        ty: MemType::I64,
                        addr,
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                },
            ],
            term: Terminator::Ret {
                ret_val: Some(v_b),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_b), (Gpr::Rsp, v_rsp)],
                out_xmms: vec![],
            },
        });
        let plan = analyze(&f, false);
        assert!(
            plan.elide_load_acquire(BlockId(0), 0),
            "first of two consecutive identical-address TsoAcquire loads must elide dmb ishld via CoRR"
        );
        assert!(
            !plan.elide_load_acquire(BlockId(0), 1),
            "second TsoAcquire load must retain its acquire ordering"
        );
    }
}
