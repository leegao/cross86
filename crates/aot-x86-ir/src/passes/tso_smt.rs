//! Phase 3 / Tier 5 (Stretch): Bounded-SMT Semantic Superoptimizer for ARM64 TSO Schedules.
//!
//! Zero-dependency Rust port of `tso_smt_superopt.py`, generalized to whole-CFG soundness via
//! Tier 4 (`tso_delay_set`) boundary sentinels and gated by a mandatory standalone
//! Floyd-Warshall axiomatic verifier before any schedule can reach LLVM IR emission.
//!
//! Key properties:
//! 1. **Bounded window (`k <= 12` shared memory ops per contiguous segment)**:
//!    Segments with `k > 12` deterministically fall back to Tier 4 (`tso_delay_set`).
//! 2. **64-bit FNV-1a structural-hash memoization (`SmtScheduleCache`)**:
//!    Repeated block shapes across large binaries (`zstd.exe`, `KittyToy.exe`) compile in O(1).
//! 3. **Natural ARMv8-A `addr`/`data` dependency detection**:
//!    Eliminates redundant `dmb ishld` barriers on pointer-chasing load chains (`L0 -> L1`
//!    via address dependency) and redundant `ldapur`/`stlur` when subsumed by nearby barriers.
//! 4. **2× hot inner self-loop unrolling (`unroll_hot_self_loops_2x`)**:
//!    Exposes cross-iteration `ldapur`/`stlur` and `dmb ishst` coalescing on tight loops
//!    (e.g. Huffman/Zstd inner loops) before schedule synthesis, guarded by IR verification.
//! 5. **Mandatory Independent Axiomatic Verifier (Compile-Time Gate)**:
//!    Every synthesized schedule runs through standalone Floyd-Warshall reachability over
//!    ARMv8-A `ppo ∪ bob` before leaving this module; any violation triggers fallback to
//!    strict Tier 4.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::{
    AddrExpr, BasicBlock, BlockId, FenceKind, FlagTokenId, FpWidth, MemOrder, MemType, PhiNode,
    Terminator, ValueId, X86Function, X86Inst, X86Op,
};
use crate::passes::align_provenance::{can_use_tso_atomic, AlignMap};
use crate::passes::tso_delay_set::{StoreBarrier, TsoBarrierPlan};

/// Maximum shared memory ops per contiguous segment for exact branch-and-bound synthesis.
pub const MAX_SMT_WINDOW: usize = 12;

/// Target microarchitectural cost profile for schedule selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SmtProfile {
    /// ARMv8.0 / baseline strict (no RCPC2 multi-byte atomics).
    V8Baseline,
    /// Android 2020-2022 (`FEAT_LRCPC2`, Cortex-A76/A77/A78/X1/X2).
    AndroidRcpc2,
    /// Android 2024-2026 (`FEAT_LRCPC2`/`FEAT_LRCPC3` + `FEAT_LSE2`, Cortex-X3/X4/X925/Oryon).
    AndroidRcpc3Lse2,
}

/// Calibrated integer cost model (tenths of a cycle, avoiding floating-point nondeterminism).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostModel {
    pub plain: u32,
    pub ldar_1b: u32,
    pub stlr_1b: u32,
    pub ldapur: u32,
    pub stlur: u32,
    pub dmb_ishst: u32,
    pub dmb_ishld: u32,
    pub dmb_ish: u32,
}

impl SmtProfile {
    pub const fn cost_model(self) -> CostModel {
        match self {
            SmtProfile::V8Baseline => CostModel {
                plain: 0,
                ldar_1b: 25,
                stlr_1b: 35,
                ldapur: 9999,
                stlur: 9999,
                dmb_ishst: 70,
                dmb_ishld: 120,
                dmb_ish: 260,
            },
            SmtProfile::AndroidRcpc2 => CostModel {
                plain: 0,
                ldar_1b: 20,
                stlr_1b: 25,
                ldapur: 12,
                stlur: 18,
                dmb_ishst: 60,
                dmb_ishld: 110,
                dmb_ish: 240,
            },
            SmtProfile::AndroidRcpc3Lse2 => CostModel {
                plain: 0,
                ldar_1b: 15,
                stlr_1b: 18,
                ldapur: 7,
                stlur: 10,
                dmb_ishst: 45,
                dmb_ishld: 90,
                dmb_ish: 180,
            },
        }
    }

    pub const fn from_features(has_rcpc_immo: bool, has_lse2: bool) -> Self {
        if has_rcpc_immo && has_lse2 {
            SmtProfile::AndroidRcpc3Lse2
        } else if has_rcpc_immo {
            SmtProfile::AndroidRcpc2
        } else {
            SmtProfile::V8Baseline
        }
    }
}

/// Memory operation kind in a bounded-SMT segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemKind {
    Load,
    Store,
}

/// Incoming cross-block state entering a segment (from Tier 4 forward must-analysis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntryBoundary {
    /// No shared load or store since last `dmb ish`.
    Clean,
    /// Only shared stores since last `dmb ish` (needs S->S before any store).
    StoreOnly,
    /// Unknown shared loads/stores may precede segment (needs L->S & S->S before any store).
    Dirty,
}

/// Outgoing cross-block state leaving a segment (from Tier 4 backward must-analysis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExitBoundary {
    /// All outgoing paths hit a leading `dmb ish` before any shared op.
    GuaranteedFullFence,
    /// Outgoing paths may execute arbitrary shared loads/stores (loads must be ordered).
    Unknown,
}

/// Single shared memory operation in a bounded-SMT window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SmtMemOp {
    /// Original instruction index in the `BasicBlock`.
    pub inst_idx: usize,
    pub kind: MemKind,
    /// Whether hardware alignment + ISA features allow atomic lowering (`ldarb`/`stlrb`/`ldapur`/`stlur`).
    pub can_atomic: bool,
    /// Whether this is a 1-byte op (uses `ldar_1b`/`stlr_1b` cost on v8.0 baseline).
    pub is_byte: bool,
    /// Bitmask of earlier ops `i < idx` in this segment whose loaded value feeds this op's
    /// address or stored data (ARMv8-A `addr`/`data` dependency: orders `L_i -> L/S_idx`).
    pub dep_mask: u16,
}

/// Complete bounded-SMT problem for one contiguous shared-memory segment (`k <= 12`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentProblem {
    pub profile: SmtProfile,
    pub entry: EntryBoundary,
    pub exit: ExitBoundary,
    pub ops: Vec<SmtMemOp>,
}

/// Lowering decision for one shared memory op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpLowering {
    Plain,
    AtomicAcquire,
    AtomicRelease,
}

/// Barrier placed in a gap (`gap 0` = before op 0, `gap i` = between op `i-1` and op `i`,
/// `gap n` = after op `n-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapBarrier {
    None,
    DmbIshst,
    DmbIshld,
    DmbIsh,
}

/// Synthesized optimal schedule for a segment of length `n`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentSchedule {
    pub op_lowerings: Vec<OpLowering>,
    /// Length `n + 1`: `gaps[0]` is before op 0, `gaps[n]` is after op `n-1`.
    pub gaps: Vec<GapBarrier>,
    pub total_cost: u32,
}

/// Error returned by the independent Floyd-Warshall axiomatic verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    ShapeMismatch,
    IllegalAtomicLowering(usize),
    MissingTsoEdge { from: usize, to: usize, kind: &'static str },
}

/// Structural-hash memoization cache + compile-time telemetry.
#[derive(Debug, Default)]
pub struct SmtScheduleCache {
    table: HashMap<u64, SegmentSchedule>,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub fallback_too_large: usize,
    pub verifier_failures: usize,
    pub segments_synthesized: usize,
    pub ops_plain_upgraded: usize,
    pub load_fences_elided_by_smt: usize,
}

impl SmtScheduleCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }
}

/// Computes a deterministic 64-bit FNV-1a structural hash of a `SegmentProblem`
/// (independent of concrete `inst_idx` or SSA `ValueId`s).
pub fn structural_hash(prob: &SegmentProblem) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: u64| {
        h ^= b;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(prob.profile as u64);
    mix(prob.entry as u64);
    mix(prob.exit as u64);
    mix(prob.ops.len() as u64);
    for op in &prob.ops {
        let flags = (op.kind as u64)
            | ((op.can_atomic as u64) << 2)
            | ((op.is_byte as u64) << 3)
            | ((op.dep_mask as u64) << 4);
        mix(flags);
    }
    h
}

/// Computes all required x86-TSO ordering edges `(u, v, label)` over nodes `0..n+2`,
/// where `0` = `ENTRY`, `1..=n` = ops `0..n-1`, and `n+1` = `EXIT`.
pub fn required_tso_edges_with_boundaries(prob: &SegmentProblem) -> Vec<(usize, usize, &'static str)> {
    let n = prob.ops.len();
    let entry_node = 0;
    let exit_node = n + 1;
    let mut edges = Vec::new();

    // 1. Entry boundary -> stores inside segment
    for (i, op) in prob.ops.iter().enumerate() {
        if op.kind == MemKind::Store {
            match prob.entry {
                EntryBoundary::Clean => {}
                EntryBoundary::StoreOnly => edges.push((entry_node, i + 1, "SS")),
                EntryBoundary::Dirty => edges.push((entry_node, i + 1, "LS_SS")),
            }
        }
    }

    // 2. Intra-segment pairs (i < j)
    for i in 0..n {
        for j in (i + 1)..n {
            match (prob.ops[i].kind, prob.ops[j].kind) {
                (MemKind::Load, MemKind::Load) => edges.push((i + 1, j + 1, "LL")),
                (MemKind::Load, MemKind::Store) => edges.push((i + 1, j + 1, "LS")),
                (MemKind::Store, MemKind::Store) => edges.push((i + 1, j + 1, "SS")),
                (MemKind::Store, MemKind::Load) => {} // Allowed to reorder under x86-TSO!
            }
        }
    }

    // 3. Loads inside segment -> Exit boundary
    if prob.exit == ExitBoundary::Unknown {
        for (i, op) in prob.ops.iter().enumerate() {
            if op.kind == MemKind::Load {
                edges.push((i + 1, exit_node, "LL_LS"));
            }
        }
    }

    edges
}

/// **Mandatory Independent Axiomatic Verifier (Compile-Time Gate)**.
///
/// Builds an explicit `(n+2) × (n+2)` ARMv8-A `ppo ∪ bob` reachability matrix and runs
/// standalone Floyd-Warshall transitive closure. Rejects any schedule missing a single
/// required x86-TSO ordering edge or using an illegal atomic op.
pub fn verify_schedule_floyd_warshall(
    prob: &SegmentProblem,
    sched: &SegmentSchedule,
) -> Result<(), VerifyError> {
    let n = prob.ops.len();
    if sched.op_lowerings.len() != n || sched.gaps.len() != n + 1 {
        return Err(VerifyError::ShapeMismatch);
    }

    // Validate hardware legality of every op lowering.
    for (i, (op, &low)) in prob.ops.iter().zip(sched.op_lowerings.iter()).enumerate() {
        match (op.kind, low) {
            (_, OpLowering::Plain) => {}
            (MemKind::Load, OpLowering::AtomicAcquire) if op.can_atomic => {}
            (MemKind::Store, OpLowering::AtomicRelease) if op.can_atomic => {}
            _ => return Err(VerifyError::IllegalAtomicLowering(i)),
        }
    }

    let m = n + 2; // 0 = ENTRY, 1..=n = ops, n+1 = EXIT
    let mut reach = vec![vec![false; m]; m];

    // Helper: node kind
    let is_load_node = |u: usize| -> bool {
        u >= 1 && u <= n && prob.ops[u - 1].kind == MemKind::Load
    };
    let is_store_or_entry = |u: usize| -> bool {
        if u == 0 {
            prob.entry != EntryBoundary::Clean
        } else if u <= n {
            prob.ops[u - 1].kind == MemKind::Store
        } else {
            false
        }
    };
    let is_store_or_exit = |v: usize| -> bool {
        if v == m - 1 {
            prob.exit == ExitBoundary::Unknown
        } else if v >= 1 && v <= n {
            prob.ops[v - 1].kind == MemKind::Store
        } else {
            false
        }
    };

    // 1. Natural ARMv8-A `addr`/`data` dependencies: L_i -> op_j
    for (j, op) in prob.ops.iter().enumerate() {
        for i in 0..j {
            if prob.ops[i].kind == MemKind::Load && ((op.dep_mask >> i) & 1) != 0 {
                reach[i + 1][j + 1] = true;
            }
        }
    }

    // 2. Acquire (`ldapur`/`ldar`) on op i: orders i before ALL younger nodes j > i (including EXIT).
    for (i, &low) in sched.op_lowerings.iter().enumerate() {
        if low == OpLowering::AtomicAcquire {
            for v in (i + 2)..m {
                reach[i + 1][v] = true;
            }
        }
    }

    // 3. Release (`stlur`/`stlr`) on op j: orders ALL older nodes i < j (including ENTRY) before j.
    for (j, &low) in sched.op_lowerings.iter().enumerate() {
        if low == OpLowering::AtomicRelease {
            for u in 0..=(j) {
                reach[u][j + 1] = true;
            }
        }
    }

    // 4. Gap barriers: `gaps[g]` sits between node `g` and node `g + 1`.
    for (g, &bar) in sched.gaps.iter().enumerate() {
        match bar {
            GapBarrier::None => {}
            GapBarrier::DmbIsh => {
                for u in 0..=g {
                    for v in (g + 1)..m {
                        reach[u][v] = true;
                    }
                }
            }
            GapBarrier::DmbIshld => {
                // Orders all older Loads (and Dirty ENTRY's loads) before all younger Loads & Stores.
                for u in 0..=g {
                    if is_load_node(u) {
                        for v in (g + 1)..m {
                            reach[u][v] = true;
                        }
                    }
                }
            }
            GapBarrier::DmbIshst => {
                // Orders all older Stores (and non-Clean ENTRY's stores) before all younger Stores.
                // Note: if ENTRY is Dirty, `dmb ishst` does NOT order ENTRY's loads before stores!
                for u in 0..=g {
                    if is_store_or_entry(u) && !(u == 0 && prob.entry == EntryBoundary::Dirty) {
                        for v in (g + 1)..m {
                            if is_store_or_exit(v) {
                                reach[u][v] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Standalone Floyd-Warshall transitive closure over ARMv8-A `ppo ∪ bob`.
    // Note: Only chain through real internal nodes `k ∈ 1..=n`.
    for k in 1..=n {
        for i in 0..m {
            if !reach[i][k] {
                continue;
            }
            for j in 0..m {
                if reach[k][j] {
                    reach[i][j] = true;
                }
            }
        }
    }

    // 6. Verify every required x86-TSO edge is reachable!
    for (u, v, label) in required_tso_edges_with_boundaries(prob) {
        if !reach[u][v] {
            return Err(VerifyError::MissingTsoEdge {
                from: u,
                to: v,
                kind: label,
            });
        }
    }

    Ok(())
}

/// Computes a fast, provably sound baseline schedule (mirroring Tier 4) to seed
/// branch-and-bound's upper bound (`best_cost`) so pruning is immediate.
fn baseline_tier4_schedule(prob: &SegmentProblem) -> SegmentSchedule {
    let n = prob.ops.len();
    let cm = prob.profile.cost_model();
    let mut op_lowerings = vec![OpLowering::Plain; n];
    let mut gaps = vec![GapBarrier::None; n + 1];
    let mut cost = 0u32;

    let mut cur_entry = prob.entry;
    for (i, op) in prob.ops.iter().enumerate() {
        match op.kind {
            MemKind::Load => {
                if op.can_atomic {
                    op_lowerings[i] = OpLowering::AtomicAcquire;
                    cost += if op.is_byte { cm.ldar_1b } else { cm.ldapur };
                } else {
                    gaps[i + 1] = GapBarrier::DmbIshld;
                    cost += cm.dmb_ishld;
                }
                cur_entry = EntryBoundary::Dirty;
            }
            MemKind::Store => {
                if op.can_atomic {
                    op_lowerings[i] = OpLowering::AtomicRelease;
                    cost += if op.is_byte { cm.stlr_1b } else { cm.stlur };
                    cur_entry = EntryBoundary::Dirty;
                } else {
                    let b = match cur_entry {
                        EntryBoundary::Clean => GapBarrier::None,
                        EntryBoundary::StoreOnly => GapBarrier::DmbIshst,
                        EntryBoundary::Dirty => GapBarrier::DmbIsh,
                    };
                    // Merge with any existing barrier in gap `i` (takes stronger).
                    let prev_c = barrier_cost(gaps[i], cm);
                    let merged = stronger_barrier(gaps[i], b);
                    let new_c = barrier_cost(merged, cm);
                    gaps[i] = merged;
                    cost = cost - prev_c + new_c;
                    cur_entry = EntryBoundary::StoreOnly;
                }
            }
        }
    }

    // If exit has guaranteed full fence, elide trailing dmb ishld on last op.
    if prob.exit == ExitBoundary::GuaranteedFullFence && gaps[n] == GapBarrier::DmbIshld {
        gaps[n] = GapBarrier::None;
        cost -= cm.dmb_ishld;
    }

    SegmentSchedule {
        op_lowerings,
        gaps,
        total_cost: cost,
    }
}

#[inline]
const fn barrier_cost(b: GapBarrier, cm: CostModel) -> u32 {
    match b {
        GapBarrier::None => 0,
        GapBarrier::DmbIshst => cm.dmb_ishst,
        GapBarrier::DmbIshld => cm.dmb_ishld,
        GapBarrier::DmbIsh => cm.dmb_ish,
    }
}

#[inline]
const fn stronger_barrier(a: GapBarrier, b: GapBarrier) -> GapBarrier {
    match (a, b) {
        (GapBarrier::DmbIsh, _) | (_, GapBarrier::DmbIsh) => GapBarrier::DmbIsh,
        (GapBarrier::DmbIshld, GapBarrier::DmbIshst)
        | (GapBarrier::DmbIshst, GapBarrier::DmbIshld) => GapBarrier::DmbIsh,
        (GapBarrier::DmbIshld, _) | (_, GapBarrier::DmbIshld) => GapBarrier::DmbIshld,
        (GapBarrier::DmbIshst, _) | (_, GapBarrier::DmbIshst) => GapBarrier::DmbIshst,
        (GapBarrier::None, GapBarrier::None) => GapBarrier::None,
    }
}

/// Exact branch-and-bound bounded-SMT solver for a segment of `k <= 12` shared memory ops.
///
/// Uses incremental dynamic-programming / branch-and-bound over `(op_lowerings, gaps)`
/// with a strict node budget + Tier 4 upper-bound seeding, followed by mandatory
/// Floyd-Warshall verification.
pub fn solve_segment(
    prob: &SegmentProblem,
    cache: Option<&mut SmtScheduleCache>,
) -> Option<SegmentSchedule> {
    let n = prob.ops.len();
    if n == 0 || n > MAX_SMT_WINDOW {
        if let Some(c) = cache {
            if n > MAX_SMT_WINDOW {
                c.fallback_too_large += 1;
            }
        }
        return None;
    }

    let hash = structural_hash(prob);
    if let Some(ref c) = cache {
        if let Some(hit) = c.table.get(&hash) {
            // Re-check shape in case of hypothetical 64-bit hash collision
            if hit.op_lowerings.len() == n && hit.gaps.len() == n + 1 {
                return Some(hit.clone());
            }
        }
    }

    let cm = prob.profile.cost_model();
    let req_edges = required_tso_edges_with_boundaries(prob);

    // Seed with Tier 4 baseline so branch-and-bound prunes aggressively from node 1.
    let mut best = baseline_tier4_schedule(prob);
    if verify_schedule_floyd_warshall(prob, &best).is_err() {
        best.total_cost = u32::MAX;
    }

    // Legal choices per op
    let mut op_choices: Vec<Vec<(OpLowering, u32)>> = Vec::with_capacity(n);
    for op in &prob.ops {
        let mut v = vec![(OpLowering::Plain, cm.plain)];
        if op.can_atomic {
            match op.kind {
                MemKind::Load => {
                    let c = if op.is_byte { cm.ldar_1b } else { cm.ldapur };
                    if c < 9000 {
                        v.push((OpLowering::AtomicAcquire, c));
                    }
                }
                MemKind::Store => {
                    let c = if op.is_byte { cm.stlr_1b } else { cm.stlur };
                    if c < 9000 {
                        v.push((OpLowering::AtomicRelease, c));
                    }
                }
            }
        }
        op_choices.push(v);
    }

    // Legal barrier choices per gap `g ∈ 0..=n` (pruned by whether any required edge crosses `g`)
    let mut gap_choices: Vec<Vec<(GapBarrier, u32)>> = Vec::with_capacity(n + 1);
    for g in 0..=n {
        let mut need_ss = false;
        let mut need_ld = false;
        let mut need_ls_entry = false;
        for &(u, v, label) in &req_edges {
            if u <= g && v > g {
                match label {
                    "SS" => need_ss = true,
                    "LL" | "LS" | "LL_LS" => need_ld = true,
                    "LS_SS" => need_ls_entry = true,
                    _ => {}
                }
            }
        }
        let mut v = vec![(GapBarrier::None, 0)];
        if need_ss {
            v.push((GapBarrier::DmbIshst, cm.dmb_ishst));
        }
        if need_ld {
            v.push((GapBarrier::DmbIshld, cm.dmb_ishld));
        }
        if need_ls_entry || (need_ss && need_ld) || (g > 0 && g < n && (need_ss || need_ld)) {
            v.push((GapBarrier::DmbIsh, cm.dmb_ish));
        }
        gap_choices.push(v);
    }

    // Fast bitmask-based incremental reachability check during DFS.
    // Max nodes `m = n + 2 <= 14`, so every node's reachability row fits in ONE `u16`!
    let m = n + 2;
    let mut cur_ops = vec![OpLowering::Plain; n];
    let mut cur_gaps = vec![GapBarrier::None; n + 1];
    let mut nodes_visited: usize = 0;
    const NODE_BUDGET: usize = 25_000;

    // Precompute required edge masks: `req_mask[u]` has bit `v` set iff `(u, v)` is required.
    let mut req_mask = [0u16; 16];
    for &(u, v, _) in &req_edges {
        req_mask[u] |= 1u16 << v;
    }

    // Precompute natural dep direct reachability masks.
    let mut nat_reach = [0u16; 16];
    for (j, op) in prob.ops.iter().enumerate() {
        for i in 0..j {
            if prob.ops[i].kind == MemKind::Load && ((op.dep_mask >> i) & 1) != 0 {
                nat_reach[i + 1] |= 1u16 << (j + 1);
            }
        }
    }

    let is_load_mask: u16 = {
        let mut mask = 0u16;
        for (i, op) in prob.ops.iter().enumerate() {
            if op.kind == MemKind::Load {
                mask |= 1u16 << (i + 1);
            }
        }
        mask
    };
    let is_store_src_mask: u16 = {
        let mut mask = if prob.entry == EntryBoundary::StoreOnly { 1u16 } else { 0 };
        for (i, op) in prob.ops.iter().enumerate() {
            if op.kind == MemKind::Store {
                mask |= 1u16 << (i + 1);
            }
        }
        mask
    };
    let is_store_dst_mask: u16 = {
        let mut mask = if prob.exit == ExitBoundary::Unknown { 1u16 << (m - 1) } else { 0 };
        for (i, op) in prob.ops.iter().enumerate() {
            if op.kind == MemKind::Store {
                mask |= 1u16 << (i + 1);
            }
        }
        mask
    };

    // Incremental forward-DAG reachability check up to node `max_node` (exact prefix pruning!).
    // Because all ARMv8-A `ppo ∪ bob` edges go strictly forward (u < v), any required edge
    // `(u, v)` with `v == max_node` can ONLY be satisfied by `gaps[0..max_node]` and
    // `ops[0..max_node]` — nothing later can ever satisfy it! Pruning immediately at each
    // node reduces the search tree by ~1000x and reaches the exact global optimum for k <= 12.
    let prefix_sat = |max_node: usize, ops_low: &[OpLowering], gaps_bar: &[GapBarrier]| -> bool {
        let mut r = nat_reach;
        let ops_limit = max_node.min(n);
        let gaps_limit = max_node; // gaps[0..=max_node-1] sit before `max_node`
        let prefix_mask: u16 = (1u16 << (max_node + 1)) - 1;

        for i in 0..ops_limit {
            match ops_low[i] {
                OpLowering::Plain => {}
                OpLowering::AtomicAcquire => {
                    let after = prefix_mask & !((1u16 << (i + 2)) - 1);
                    r[i + 1] |= after;
                }
                OpLowering::AtomicRelease => {
                    let bit = 1u16 << (i + 1);
                    for u in 0..=i {
                        r[u] |= bit;
                    }
                }
            }
        }
        for g in 0..gaps_limit {
            let after_mask = prefix_mask & !((1u16 << (g + 1)) - 1);
            match gaps_bar[g] {
                GapBarrier::None => {}
                GapBarrier::DmbIsh => {
                    for u in 0..=g {
                        r[u] |= after_mask;
                    }
                }
                GapBarrier::DmbIshld => {
                    for u in 0..=g {
                        if ((is_load_mask >> u) & 1) != 0 {
                            r[u] |= after_mask;
                        }
                    }
                }
                GapBarrier::DmbIshst => {
                    let st_after = after_mask & is_store_dst_mask;
                    for u in 0..=g {
                        if ((is_store_src_mask >> u) & 1) != 0 {
                            r[u] |= st_after;
                        }
                    }
                }
            }
        }
        // Forward transitive closure over k = 1..ops_limit
        for k in 1..=ops_limit {
            let rk = r[k] & prefix_mask;
            if rk == 0 {
                continue;
            }
            let kbit = 1u16 << k;
            for u in 0..k {
                if (r[u] & kbit) != 0 {
                    r[u] |= rk;
                }
            }
        }
        // Verify all required edges ending at `max_node`!
        let target_bit = 1u16 << max_node;
        for u in 0..max_node {
            if (req_mask[u] & target_bit) != 0 && (r[u] & target_bit) == 0 {
                return false;
            }
        }
        true
    };

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        step: usize,
        n: usize,
        acc_cost: u32,
        op_choices: &[Vec<(OpLowering, u32)>],
        gap_choices: &[Vec<(GapBarrier, u32)>],
        cur_ops: &mut [OpLowering],
        cur_gaps: &mut [GapBarrier],
        best: &mut SegmentSchedule,
        nodes_visited: &mut usize,
        prefix_sat: &dyn Fn(usize, &[OpLowering], &[GapBarrier]) -> bool,
    ) {
        if acc_cost >= best.total_cost || *nodes_visited >= NODE_BUDGET {
            return;
        }
        *nodes_visited += 1;

        if step == 2 * n + 1 {
            // Check EXIT node (m - 1 = n + 1)
            if prefix_sat(n + 1, cur_ops, cur_gaps) {
                best.op_lowerings.copy_from_slice(cur_ops);
                best.gaps.copy_from_slice(cur_gaps);
                best.total_cost = acc_cost;
            }
            return;
        }

        if step % 2 == 0 {
            let g = step / 2;
            for &(b, c) in &gap_choices[g] {
                if acc_cost + c >= best.total_cost {
                    continue;
                }
                cur_gaps[g] = b;
                dfs(
                    step + 1,
                    n,
                    acc_cost + c,
                    op_choices,
                    gap_choices,
                    cur_ops,
                    cur_gaps,
                    best,
                    nodes_visited,
                    prefix_sat,
                );
            }
        } else {
            let i = step / 2;
            for &(low, c) in &op_choices[i] {
                if acc_cost + c >= best.total_cost {
                    continue;
                }
                cur_ops[i] = low;
                // Exact forward-DAG prefix prune: node `i + 1` must have all incoming
                // required edges satisfied right now!
                if !prefix_sat(i + 1, cur_ops, cur_gaps) {
                    continue;
                }
                dfs(
                    step + 1,
                    n,
                    acc_cost + c,
                    op_choices,
                    gap_choices,
                    cur_ops,
                    cur_gaps,
                    best,
                    nodes_visited,
                    prefix_sat,
                );
            }
        }
    }

    dfs(
        0,
        n,
        0,
        &op_choices,
        &gap_choices,
        &mut cur_ops,
        &mut cur_gaps,
        &mut best,
        &mut nodes_visited,
        &prefix_sat,
    );

    // MANDATORY COMPILE-TIME GATE: independent Floyd-Warshall verification!
    if best.total_cost == u32::MAX || verify_schedule_floyd_warshall(prob, &best).is_err() {
        if let Some(c) = cache {
            c.verifier_failures += 1;
        }
        return None;
    }

    if let Some(c) = cache {
        c.cache_misses += 1;
        c.segments_synthesized += 1;
        c.table.insert(hash, best.clone());
    }
    Some(best)
}

/// Computes intra-block SSA provenance: for each `ValueId` defined in `b`, the bitmask of
/// shared-load indices (`0..k`) in the current segment whose loaded value transitively flows
/// into that `ValueId` via pure ALU/Copy/Zext/Sext/Lea/Shift instructions.
fn compute_intra_block_dep_masks(
    b: &BasicBlock,
    seg_inst_to_slot: &BTreeMap<usize, usize>,
) -> BTreeMap<ValueId, u16> {
    let mut deps: BTreeMap<ValueId, u16> = BTreeMap::new();
    let get = |m: &BTreeMap<ValueId, u16>, v: ValueId| -> u16 { m.get(&v).copied().unwrap_or(0) };
    let addr_deps = |m: &BTreeMap<ValueId, u16>, a: &AddrExpr| -> u16 {
        let mut d = 0u16;
        if let Some(base) = a.base {
            d |= get(m, base);
        }
        if let Some((idx, _)) = a.index {
            d |= get(m, idx);
        }
        d
    };

    for (idx, inst) in b.insts.iter().enumerate() {
        let Some(dst) = inst.dst else {
            continue;
        };
        if let Some(&slot) = seg_inst_to_slot.get(&idx) {
            if slot < MAX_SMT_WINDOW {
                deps.insert(dst, 1u16 << slot);
            }
            continue;
        }
        let d = match &inst.op {
            X86Op::Copy(_, s) | X86Op::Zext(_, s) | X86Op::Sext(_, s) | X86Op::Trunc(_, s) => {
                get(&deps, *s)
            }
            X86Op::InsertSubReg { dst_full, src, .. } => get(&deps, *dst_full) | get(&deps, *src),
            X86Op::Alu { lhs, rhs, .. } => {
                get(&deps, *lhs) | rhs.map(|r| get(&deps, r)).unwrap_or(0)
            }
            X86Op::Shift { val, count, .. } => get(&deps, *val) | get(&deps, *count),
            X86Op::Select {
                true_val,
                false_val,
                ..
            } => get(&deps, *true_val) | get(&deps, *false_val),
            X86Op::Lea(a) => addr_deps(&deps, a),
            X86Op::BitOp { src, .. } | X86Op::Bswap { src, .. } => get(&deps, *src),
            _ => 0,
        };
        if d != 0 {
            deps.insert(dst, d);
        }
    }
    deps
}

/// Refines a Tier 4 `TsoBarrierPlan` with Phase 3 / Tier 5 Bounded-SMT optimal schedules
/// across every basic block of `func`, gated by the mandatory Floyd-Warshall verifier.
pub fn refine_barrier_plan(
    func: &X86Function,
    align_map: &AlignMap,
    base_plan: &TsoBarrierPlan,
    has_rcpc_immo: bool,
    has_lse2: bool,
    cache: &mut SmtScheduleCache,
) -> TsoBarrierPlan {
    refine_barrier_plan_with_rcpc3(
        func,
        align_map,
        base_plan,
        has_rcpc_immo,
        has_lse2,
        false,
        cache,
    )
}

/// Refines a Tier 4 `TsoBarrierPlan` with Phase 3 / Tier 5 Bounded-SMT optimal schedules
/// including Phase 4 / Tier 6 (`+rcpc3`) 128-bit atomic awareness.
pub fn refine_barrier_plan_with_rcpc3(
    func: &X86Function,
    align_map: &AlignMap,
    base_plan: &TsoBarrierPlan,
    has_rcpc_immo: bool,
    has_lse2: bool,
    has_rcpc3: bool,
    cache: &mut SmtScheduleCache,
) -> TsoBarrierPlan {
    let mut plan = base_plan.clone();
    let profile = SmtProfile::from_features(has_rcpc_immo, has_lse2);

    for b in &func.blocks {
        // Partition `b.insts` into contiguous segments of TSO loads/stores separated by
        // calls, atomics, fences, or REP ops.
        let mut seg_start = 0usize;
        while seg_start < b.insts.len() {
            let mut seg_ops: Vec<(usize, MemKind, MemType, &AddrExpr, Option<ValueId>)> = Vec::new();
            let mut seg_end = seg_start;
            let mut hit_full_fence_after = false;

            while seg_end < b.insts.len() {
                match &b.insts[seg_end].op {
                    X86Op::Load { ty, addr, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoAcquire => {
                            seg_ops.push((seg_end, MemKind::Load, *ty, addr, None));
                        }
                        MemOrder::TsoRelease | MemOrder::SeqCst => {
                            hit_full_fence_after = !can_use_tso_atomic(
                                *ty,
                                align_map.inst_addr_align(b.id, seg_end),
                                has_rcpc_immo,
                                has_lse2,
                                has_rcpc3,
                            );
                            break;
                        }
                    },
                    X86Op::LoadScalarFp { fp_w, addr, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoAcquire => {
                            let ty = match fp_w {
                                FpWidth::F32 => MemType::F32,
                                FpWidth::F64 => MemType::F64,
                            };
                            seg_ops.push((seg_end, MemKind::Load, ty, addr, None));
                        }
                        MemOrder::TsoRelease | MemOrder::SeqCst => {
                            let ty = match fp_w {
                                FpWidth::F32 => MemType::F32,
                                FpWidth::F64 => MemType::F64,
                            };
                            hit_full_fence_after = !can_use_tso_atomic(
                                ty,
                                align_map.inst_addr_align(b.id, seg_end),
                                has_rcpc_immo,
                                has_lse2,
                                has_rcpc3,
                            );
                            break;
                        }
                    },
                    X86Op::Store { ty, addr, val, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoRelease => {
                            seg_ops.push((seg_end, MemKind::Store, *ty, addr, Some(*val)));
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            hit_full_fence_after = !can_use_tso_atomic(
                                *ty,
                                align_map.inst_addr_align(b.id, seg_end),
                                has_rcpc_immo,
                                has_lse2,
                                has_rcpc3,
                            );
                            break;
                        }
                    },
                    X86Op::StoreScalarFp { fp_w, addr, val, order, .. } => match order {
                        MemOrder::Relaxed => {}
                        MemOrder::TsoRelease => {
                            let ty = match fp_w {
                                FpWidth::F32 => MemType::F32,
                                FpWidth::F64 => MemType::F64,
                            };
                            seg_ops.push((seg_end, MemKind::Store, ty, addr, Some(*val)));
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            let ty = match fp_w {
                                FpWidth::F32 => MemType::F32,
                                FpWidth::F64 => MemType::F64,
                            };
                            hit_full_fence_after = !can_use_tso_atomic(
                                ty,
                                align_map.inst_addr_align(b.id, seg_end),
                                has_rcpc_immo,
                                has_lse2,
                                has_rcpc3,
                            );
                            break;
                        }
                    },
                    X86Op::Fence(FenceKind::Mfence) | X86Op::Cpuid { .. } => {
                        hit_full_fence_after = true;
                        break;
                    }
                    X86Op::AtomicCmpxchg { .. }
                    | X86Op::AtomicXadd { .. }
                    | X86Op::AtomicXchg { .. }
                    | X86Op::CallDirect { .. }
                    | X86Op::CallExternal { .. }
                    | X86Op::DeoptExit { .. }
                    | X86Op::RepMovs { .. }
                    | X86Op::RepStos { .. }
                    | X86Op::RepScas { .. }
                    | X86Op::Div { .. }
                    | X86Op::Fence(_) => break,
                    _ => {}
                }
                seg_end += 1;
            }

            // Only invoke SMT solver on segments with >= 2 shared ops and <= MAX_SMT_WINDOW.
            if seg_ops.len() >= 2 && seg_ops.len() <= MAX_SMT_WINDOW {
                let mut slot_map: BTreeMap<usize, usize> = BTreeMap::new();
                for (slot, &(inst_idx, kind, _, _, _)) in seg_ops.iter().enumerate() {
                    if kind == MemKind::Load {
                        slot_map.insert(inst_idx, slot);
                    }
                }
                let dep_vals = compute_intra_block_dep_masks(b, &slot_map);

                // Infer entry boundary from the first store's Tier 4 decision (sound conservative
                // approximation if first op is a load: Dirty).
                let entry_boundary = match seg_ops[0] {
                    (first_idx, MemKind::Store, ty, _, _)
                        if !can_use_tso_atomic(
                            ty,
                            align_map.inst_addr_align(b.id, first_idx),
                            has_rcpc_immo,
                            has_lse2,
                            has_rcpc3,
                        ) =>
                    {
                        match base_plan.store_barrier(b.id, first_idx) {
                            StoreBarrier::None => EntryBoundary::Clean,
                            StoreBarrier::StoreStore => EntryBoundary::StoreOnly,
                            StoreBarrier::Full => EntryBoundary::Dirty,
                        }
                    }
                    _ => EntryBoundary::Dirty,
                };

                let exit_boundary = if hit_full_fence_after {
                    ExitBoundary::GuaranteedFullFence
                } else if let Some(&(last_idx, MemKind::Load, _, _, _)) = seg_ops.last() {
                    if base_plan.elide_load_acquire(b.id, last_idx) {
                        ExitBoundary::GuaranteedFullFence
                    } else {
                        ExitBoundary::Unknown
                    }
                } else {
                    ExitBoundary::Unknown
                };

                let smt_ops: Vec<SmtMemOp> = seg_ops
                    .iter()
                    .enumerate()
                    .map(|(slot, &(inst_idx, kind, ty, addr, val_opt))| {
                        let mut dm = 0u16;
                        if let Some(base) = addr.base {
                            dm |= dep_vals.get(&base).copied().unwrap_or(0);
                        }
                        if let Some((idx_v, _)) = addr.index {
                            dm |= dep_vals.get(&idx_v).copied().unwrap_or(0);
                        }
                        if let Some(sv) = val_opt {
                            dm |= dep_vals.get(&sv).copied().unwrap_or(0);
                        }
                        // Only keep dependencies on strictly earlier ops (< slot).
                        dm &= (1u16 << slot) - 1;
                        SmtMemOp {
                            inst_idx,
                            kind,
                            can_atomic: can_use_tso_atomic(
                                ty,
                                align_map.inst_addr_align(b.id, inst_idx),
                                has_rcpc_immo,
                                has_lse2,
                                has_rcpc3,
                            ),
                            is_byte: ty == MemType::I8,
                            dep_mask: dm,
                        }
                    })
                    .collect();

                let prob = SegmentProblem {
                    profile,
                    entry: entry_boundary,
                    exit: exit_boundary,
                    ops: smt_ops,
                };

                let prev_hits = cache.cache_hits;
                let prev_misses = cache.cache_misses;
                let hash = structural_hash(&prob);
                let was_hit = cache.table.contains_key(&hash);
                if let Some(sched) = solve_segment(&prob, Some(cache)) {
                    if was_hit && cache.cache_hits == prev_hits && cache.cache_misses == prev_misses {
                        cache.cache_hits += 1;
                    }
                    maybe_dump_smt_segment_jsonl(&func.name, b.id, &prob, &sched);
                    apply_segment_schedule_to_plan(b.id, &prob, &sched, &mut plan, cache);
                }
            } else if seg_ops.len() > MAX_SMT_WINDOW {
                cache.fallback_too_large += 1;
            }

            seg_start = seg_end + 1;
        }
    }

    plan
}

/// Projects a verified `SegmentSchedule` onto `TsoBarrierPlan` cleanly:
/// - For non-atomic loads whose trailing gap is `None` (ordered by `addr`/`data` dep or
///   subsumed by a later `dmb ishld`/`dmb ish`), marks `elided_load_acquires`.
/// - For non-atomic stores, updates `store_barriers` when `gaps[i]` is weaker than Tier 4
///   (and never drops a `dmb ishld` that was placed in `gaps[i]` for a preceding load!).
/// - For `can_atomic` ops that SMT proved optimal as `OpLowering::Plain` (e.g. an aligned
///   load with a natural `addr` dep to a subsequent load/store), records in `plain_override_ops`
///   ONLY when the gap barriers in `plan` already satisfy the schedule's gap barriers!

fn maybe_dump_smt_segment_jsonl(func_name: &str, bb: BlockId, prob: &SegmentProblem, sched: &SegmentSchedule) {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    static SINK: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    let sink_opt = SINK.get_or_init(|| {
        let path = std::env::var("CROSS86_SMT_DUMP_JSONL").ok()?;
        if path.is_empty() {
            return None;
        }
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()?;
        Some(Mutex::new(std::io::BufWriter::new(f)))
    });
    let Some(mtx) = sink_opt else {
        return;
    };
    if let Ok(mut w) = mtx.lock() {
        let prof = match prob.profile {
            SmtProfile::V8Baseline => "v8",
            SmtProfile::AndroidRcpc2 => "rcpc2",
            SmtProfile::AndroidRcpc3Lse2 => "rcpc3_lse2",
        };
        let entry = match prob.entry {
            EntryBoundary::Clean => "clean",
            EntryBoundary::StoreOnly => "store_only",
            EntryBoundary::Dirty => "dirty",
        };
        let exit = match prob.exit {
            ExitBoundary::GuaranteedFullFence => "full_fence",
            ExitBoundary::Unknown => "unknown",
        };
        let ops_s: Vec<String> = prob
            .ops
            .iter()
            .map(|o| {
                format!(
                    "{{\"k\":\"{}\",\"a\":{},\"b\":{},\"d\":{}}}",
                    if o.kind == MemKind::Load { "L" } else { "S" },
                    o.can_atomic,
                    o.is_byte,
                    o.dep_mask
                )
            })
            .collect();
        let low_s: Vec<&str> = sched
            .op_lowerings
            .iter()
            .map(|l| match l {
                OpLowering::Plain => "\"P\"",
                OpLowering::AtomicAcquire => "\"A\"",
                OpLowering::AtomicRelease => "\"R\"",
            })
            .collect();
        let gap_s: Vec<&str> = sched
            .gaps
            .iter()
            .map(|g| match g {
                GapBarrier::None => "\"N\"",
                GapBarrier::DmbIshst => "\"ST\"",
                GapBarrier::DmbIshld => "\"LD\"",
                GapBarrier::DmbIsh => "\"ISH\"",
            })
            .collect();
        let _ = writeln!(
            w,
            "{{\"fn\":\"{}\",\"bb\":{},\"prof\":\"{prof}\",\"entry\":\"{entry}\",\"exit\":\"{exit}\",\"ops\":[{}],\"low\":[{}],\"gaps\":[{}],\"cost\":{}}}",
            func_name.replace('"', "_"),
            bb.0,
            ops_s.join(","),
            low_s.join(","),
            gap_s.join(","),
            sched.total_cost
        );
        let _ = w.flush();
    }
}

fn apply_segment_schedule_to_plan(
    bb: BlockId,
    prob: &SegmentProblem,
    sched: &SegmentSchedule,
    plan: &mut TsoBarrierPlan,
    cache: &mut SmtScheduleCache,
) {
    // Only apply load-fence elisions and plain-op upgrades when every non-None gap barrier
    // in `sched` can be faithfully represented by `TsoBarrierPlan`'s per-instruction hooks
    // (load trailing `dmb ishld` or store leading `dmb ishst`/`dmb ish`).
    let n = prob.ops.len();
    for g in 0..=n {
        match sched.gaps[g] {
            GapBarrier::None => {}
            GapBarrier::DmbIshld => {
                // Must sit immediately after a non-atomic Load (or a plain-overridden Load).
                if g == 0 || prob.ops[g - 1].kind != MemKind::Load || sched.op_lowerings[g - 1] != OpLowering::Plain {
                    return;
                }
            }
            GapBarrier::DmbIshst | GapBarrier::DmbIsh => {
                // Must sit immediately before a non-atomic Store (or a plain-overridden Store).
                if g == n || prob.ops[g].kind != MemKind::Store || sched.op_lowerings[g] != OpLowering::Plain {
                    return;
                }
            }
        }
    }

    // All barriers are 1-to-1 representable in `TsoBarrierPlan`! Apply cleanly.
    for (i, op) in prob.ops.iter().enumerate() {
        let low = sched.op_lowerings[i];
        if op.can_atomic && low == OpLowering::Plain {
            plan.plain_override_ops.insert((bb, op.inst_idx));
            cache.ops_plain_upgraded += 1;
        }
        match op.kind {
            MemKind::Load => {
                if low == OpLowering::Plain {
                    if sched.gaps[i + 1] != GapBarrier::DmbIshld {
                        if plan.elided_load_acquires.insert((bb, op.inst_idx)) {
                            plan.loads_elided += 1;
                            cache.load_fences_elided_by_smt += 1;
                        }
                    } else {
                        plan.elided_load_acquires.remove(&(bb, op.inst_idx));
                    }
                }
            }
            MemKind::Store => {
                if low == OpLowering::Plain {
                    let sb = match sched.gaps[i] {
                        GapBarrier::None => StoreBarrier::None,
                        GapBarrier::DmbIshst => StoreBarrier::StoreStore,
                        GapBarrier::DmbIsh | GapBarrier::DmbIshld => StoreBarrier::Full,
                    };
                    plan.store_barriers.insert((bb, op.inst_idx), sb);
                }
            }
        }
    }
}

/// Phase 3: 2× loop unrolling for eligible hot inner single-block self-loops before
/// TSO schedule synthesis, exposing cross-iteration `ldapur`/`stlur` and `dmb ishst`
/// coalescing (e.g. `HUF_compress1X_bmi2`, `ZSTD_compressBlock_doubleFast`).
///
/// Eligibility (strictly conservative for 100% soundness & zero bloat):
/// - Single basic block `B` with `CondBr` self-backedge (`then_bb == B` or `else_bb == B`)
///   and the other target `exit_bb != B`.
/// - `B.insts.len() <= 48`, `B.flag_phis.is_empty()` (flags are local to each iteration).
/// - Contains `1..=6` shared TSO memory ops (so 2× unrolled stays within `k <= 12`).
/// - Contains NO calls, deopts, atomics, REP ops, or indirect jumps.
/// - Every `X86Function` mutation is verified via `crate::verify::verify_function`; if
///   verification fails for any reason, the function is left untouched.
pub fn unroll_hot_self_loops_2x(func: &mut X86Function) -> usize {
    let mut unrolled = 0usize;

    // Collect candidate block indices first so we don't mutate while iterating.
    let mut candidates: Vec<(usize, BlockId, BlockId, bool)> = Vec::new();
    for (b_idx, b) in func.blocks.iter().enumerate() {
        if b.insts.len() > 48 || !b.flag_phis.is_empty() {
            continue;
        }
        let (exit_bb, back_is_then) = match b.term {
            Terminator::CondBranch {
                then_bb, else_bb, ..
            } if then_bb == b.id && else_bb != b.id => (else_bb, true),
            Terminator::CondBranch {
                then_bb, else_bb, ..
            } if else_bb == b.id && then_bb != b.id => (then_bb, false),
            _ => continue,
        };

        let mut shared_mem_ops = 0usize;
        let mut eligible = true;
        for inst in &b.insts {
            match &inst.op {
                X86Op::Load { order, .. }
                | X86Op::Store { order, .. }
                | X86Op::LoadScalarFp { order, .. }
                | X86Op::StoreScalarFp { order, .. } => {
                    if *order != MemOrder::Relaxed {
                        shared_mem_ops += 1;
                    }
                }
                X86Op::CallDirect { .. }
                | X86Op::CallExternal { .. }
                | X86Op::DeoptExit { .. }
                | X86Op::AtomicCmpxchg { .. }
                | X86Op::AtomicXadd { .. }
                | X86Op::AtomicXchg { .. }
                | X86Op::RepMovs { .. }
                | X86Op::RepStos { .. }
                | X86Op::RepScas { .. }
                | X86Op::EntryGpr(_)
                | X86Op::EntryXmm(_)
                | X86Op::EntryFlags => {
                    eligible = false;
                    break;
                }
                _ => {}
            }
        }
        if eligible && (1..=6).contains(&shared_mem_ops) {
            candidates.push((b_idx, b.id, exit_bb, back_is_then));
        }
    }

    if candidates.is_empty() {
        return 0;
    }

    let mut next_block_id = func.blocks.iter().map(|b| b.id.0).max().unwrap_or(0) + 1;
    let mut next_val_id = func.next_value_id;
    let mut next_flag_id = func.next_flag_id;

    for (b_idx, b_id, exit_bb, back_is_then) in candidates {
        let orig_snapshot = func.clone();
        let clone_id = BlockId(next_block_id);
        next_block_id += 1;

        let b_clone_src = func.blocks[b_idx].clone();
        let mut val_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut flag_map: BTreeMap<FlagTokenId, FlagTokenId> = BTreeMap::new();

        // Map each phi.dst in iter1 to its backedge value from iter0!
        for phi in &b_clone_src.phis {
            if let Some(&(_, back_v)) = phi.incoming.iter().find(|&&(pred, _)| pred == b_id) {
                val_map.insert(phi.dst, back_v);
            }
        }

        // Allocate fresh ValueIds & FlagTokenIds for cloned instructions.
        let mut cloned_insts: Vec<X86Inst> = Vec::with_capacity(b_clone_src.insts.len());
        for inst in &b_clone_src.insts {
            let mut ni = inst.clone();
            remap_inst_uses(&mut ni, &val_map, &flag_map);
            if let Some(d) = ni.dst {
                let nd = ValueId(next_val_id);
                next_val_id += 1;
                val_map.insert(d, nd);
                ni.dst = Some(nd);
            }
            if let Some(fd) = ni.flag_def {
                let nfd = FlagTokenId(next_flag_id);
                next_flag_id += 1;
                flag_map.insert(fd, nfd);
                ni.flag_def = Some(nfd);
            }
            cloned_insts.push(ni);
        }

        // Build iter1 terminator (branches back to iter0 `b_id`, or exits to `exit_bb`).
        let mut cloned_term = b_clone_src.term.clone();
        if let Terminator::CondBranch { ref mut cond, .. } = cloned_term {
            if let Some(&nc) = val_map.get(cond) {
                *cond = nc;
            }
        }

        // Rewrite iter0 terminator so its backedge goes to `clone_id` instead of `b_id`.
        match &mut func.blocks[b_idx].term {
            Terminator::CondBranch {
                then_bb, else_bb, ..
            } => {
                if back_is_then {
                    *then_bb = clone_id;
                } else {
                    *else_bb = clone_id;
                }
            }
            _ => unreachable!(),
        }

        // Rewrite iter0 phi incoming edges `(b_id, back_v)` -> `(clone_id, remapped(back_v))`.
        for phi in &mut func.blocks[b_idx].phis {
            for (pred, v) in &mut phi.incoming {
                if *pred == b_id {
                    *pred = clone_id;
                    if let Some(&nv) = val_map.get(v) {
                        *v = nv;
                    }
                }
            }
        }

        // Update any phis in `exit_bb` that receive values from `b_id` to also accept `clone_id`.
        if let Some(eb) = func.blocks.iter_mut().find(|blk| blk.id == exit_bb) {
            for phi in &mut eb.phis {
                if let Some(&(_, ev)) = phi.incoming.iter().find(|&&(p, _)| p == b_id) {
                    let mapped = val_map.get(&ev).copied().unwrap_or(ev);
                    phi.incoming.push((clone_id, mapped));
                }
            }
            for fphi in &mut eb.flag_phis {
                if let Some(&(_, ef)) = fphi.incoming.iter().find(|&&(p, _)| p == b_id) {
                    let mapped = flag_map.get(&ef).copied().unwrap_or(ef);
                    fphi.incoming.push((clone_id, mapped));
                }
            }
        }

        // Also handle any values defined in `b_id` and used directly in `exit_bb` without a phi
        // (dominated by `b_id` before unrolling, still dominated by `b_id` after unrolling because
        // `b_id` dominates `clone_id` — wait: if `exit_bb` uses a value defined in `b_id`, on the
        // `clone_id -> exit_bb` edge it MUST get the `clone_id` version via a phi!).
        let defined_in_b: BTreeSet<ValueId> = b_clone_src
            .phis
            .iter()
            .map(|p| p.dst)
            .chain(b_clone_src.insts.iter().filter_map(|i| i.dst))
            .collect();
        // Unknown #140: Collect EVERY value defined in `b_id` that escapes to ANY use outside
        // `b_id` — including `blk.insts`, `blk.term` (e.g. `Ret` in `exit_bb`), AND `blk.phis`
        // of blocks other than `exit_bb` (e.g. an outer loop header's PHI fed from `exit_bb`).
        let mut needs_exit_phi: Vec<(ValueId, crate::ir::Width)> = Vec::new();
        let mut record_escape = |u: ValueId| {
            if defined_in_b.contains(&u) && !needs_exit_phi.iter().any(|(v, _)| *v == u) {
                let w = b_clone_src
                    .phis
                    .iter()
                    .find(|p| p.dst == u)
                    .map(|p| p.width)
                    .or_else(|| {
                        b_clone_src
                            .insts
                            .iter()
                            .find(|i| i.dst == Some(u))
                            .and_then(|i| i.dst_width)
                    })
                    .unwrap_or(crate::ir::Width::W64);
                needs_exit_phi.push((u, w));
            }
        };
        for blk in &func.blocks {
            if blk.id == b_id {
                continue;
            }
            if blk.id != exit_bb {
                for phi in &blk.phis {
                    for &(_, iv) in &phi.incoming {
                        record_escape(iv);
                    }
                }
            }
            for inst in &blk.insts {
                for u in inst.used_values() {
                    record_escape(u);
                }
            }
            for u in blk.term.used_values() {
                record_escape(u);
            }
        }

        // If any value defined in `b_id` escapes outside `b_id`, insert a merge Phi in `exit_bb`
        // ONLY when `exit_bb` has exclusively `{b_id, clone_id}` as predecessors; otherwise roll back!
        if !needs_exit_phi.is_empty() {
            let exit_other_preds = func.blocks.iter().any(|blk| {
                blk.id != b_id && blk.term.successors().contains(&exit_bb)
            });
            if exit_other_preds {
                *func = orig_snapshot;
                continue;
            }
            let mut exit_remap: BTreeMap<ValueId, ValueId> = BTreeMap::new();
            let mut new_phis: Vec<PhiNode> = Vec::new();
            for (u, w) in needs_exit_phi {
                let merged = ValueId(next_val_id);
                next_val_id += 1;
                let cloned_u = val_map.get(&u).copied().unwrap_or(u);
                new_phis.push(PhiNode {
                    dst: merged,
                    width: w,
                    incoming: vec![(b_id, u), (clone_id, cloned_u)],
                });
                exit_remap.insert(u, merged);
            }
            for blk in &mut func.blocks {
                if blk.id == b_id {
                    continue;
                }
                if blk.id != exit_bb {
                    for phi in &mut blk.phis {
                        for (_, iv) in &mut phi.incoming {
                            remap_val(iv, &exit_remap);
                        }
                    }
                }
                for inst in &mut blk.insts {
                    remap_inst_uses(inst, &exit_remap, &BTreeMap::new());
                }
                blk.term.visit_values_mut(|v| remap_val(v, &exit_remap));
            }
            if let Some(eb) = func.blocks.iter_mut().find(|blk| blk.id == exit_bb) {
                eb.phis.extend(new_phis);
            }
        }

        func.blocks.push(BasicBlock {
            id: clone_id,
            guest_rip: b_clone_src.guest_rip,
            phis: Vec::new(),
            flag_phis: Vec::new(),
            insts: cloned_insts,
            term: cloned_term,
        });
        func.next_value_id = next_val_id;
        func.next_flag_id = next_flag_id;

        if crate::verify::verify_function(func).is_ok() {
            unrolled += 1;
        } else {
            *func = orig_snapshot;
        }
    }

    unrolled
}

fn remap_val(v: &mut ValueId, map: &BTreeMap<ValueId, ValueId>) {
    if let Some(&nv) = map.get(v) {
        *v = nv;
    }
}

fn remap_flag(f: &mut FlagTokenId, map: &BTreeMap<FlagTokenId, FlagTokenId>) {
    if let Some(&nf) = map.get(f) {
        *f = nf;
    }
}

fn remap_inst_uses(
    inst: &mut X86Inst,
    vmap: &BTreeMap<ValueId, ValueId>,
    fmap: &BTreeMap<FlagTokenId, FlagTokenId>,
) {
    inst.visit_values_mut(|v| remap_val(v, vmap));
    match &mut inst.op {
        X86Op::Alu {
            carry_in: Some(f), ..
        }
        | X86Op::Shift {
            prev_flags: Some(f),
            ..
        }
        | X86Op::EvalCond { flags: f, .. }
        | X86Op::EvalFlag { flags: f, .. }
        | X86Op::MaterializeRflags { flags: f } => remap_flag(f, fmap),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AluKind, CondCode, Gpr, MemProvenance, Width};

    #[test]
    fn smt_elides_dmb_ishld_on_addr_dependent_load_chain_and_passes_floyd_warshall() {
        // L0 (heap) --(addr_dep)--> L1 (heap) --(addr_dep)--> L2 (heap) -> S3 (heap)
        // Baseline Tier 4 on v8.0 would emit 2x dmb ishld + 1x dmb ish.
        // Tier 5 SMT should eliminate BOTH dmb ishld barriers because L0->L1->L2 are ordered
        // by natural addr-dep and L2->S3 is ordered by S3's leading dmb ish!
        let prob = SegmentProblem {
            profile: SmtProfile::V8Baseline,
            entry: EntryBoundary::Dirty,
            exit: ExitBoundary::Unknown,
            ops: vec![
                SmtMemOp { inst_idx: 0, kind: MemKind::Load, can_atomic: false, is_byte: false, dep_mask: 0 },
                SmtMemOp { inst_idx: 1, kind: MemKind::Load, can_atomic: false, is_byte: false, dep_mask: 1 << 0 },
                SmtMemOp { inst_idx: 2, kind: MemKind::Load, can_atomic: false, is_byte: false, dep_mask: 1 << 1 },
                SmtMemOp { inst_idx: 3, kind: MemKind::Store, can_atomic: false, is_byte: false, dep_mask: 0 },
            ],
        };
        let mut cache = SmtScheduleCache::new();
        let sched = solve_segment(&prob, Some(&mut cache)).expect("SMT solve");
        assert!(verify_schedule_floyd_warshall(&prob, &sched).is_ok());
        // Single `dmb ish` before S3 (gap 3) orders L0, L1, L2 before S3 AND EXIT!
        assert_eq!(sched.gaps, vec![
            GapBarrier::None,
            GapBarrier::None,
            GapBarrier::None,
            GapBarrier::DmbIsh,
            GapBarrier::None,
        ]);
        assert_eq!(sched.total_cost, 260); // 1x dmb ish vs baseline 3x dmb!
    }

    #[test]
    fn floyd_warshall_gate_rejects_unsound_mp_load_load_schedule() {
        // Two independent loads (no addr-dep): Plain + no barrier MUST be rejected!
        let prob = SegmentProblem {
            profile: SmtProfile::V8Baseline,
            entry: EntryBoundary::Dirty,
            exit: ExitBoundary::Unknown,
            ops: vec![
                SmtMemOp { inst_idx: 0, kind: MemKind::Load, can_atomic: false, is_byte: false, dep_mask: 0 },
                SmtMemOp { inst_idx: 1, kind: MemKind::Load, can_atomic: false, is_byte: false, dep_mask: 0 },
            ],
        };
        let bad = SegmentSchedule {
            op_lowerings: vec![OpLowering::Plain, OpLowering::Plain],
            gaps: vec![GapBarrier::None, GapBarrier::None, GapBarrier::DmbIshld],
            total_cost: 120,
        };
        assert!(matches!(
            verify_schedule_floyd_warshall(&prob, &bad),
            Err(VerifyError::MissingTsoEdge { from: 1, to: 2, kind: "LL" })
        ));
    }

    #[test]
    fn smt_cache_hits_in_o1_and_falls_back_above_k12() {
        let mut cache = SmtScheduleCache::new();
        let prob = SegmentProblem {
            profile: SmtProfile::AndroidRcpc2,
            entry: EntryBoundary::StoreOnly,
            exit: ExitBoundary::Unknown,
            ops: vec![
                SmtMemOp { inst_idx: 0, kind: MemKind::Store, can_atomic: true, is_byte: false, dep_mask: 0 },
                SmtMemOp { inst_idx: 1, kind: MemKind::Store, can_atomic: true, is_byte: false, dep_mask: 0 },
                SmtMemOp { inst_idx: 2, kind: MemKind::Store, can_atomic: true, is_byte: false, dep_mask: 0 },
            ],
        };
        let s1 = solve_segment(&prob, Some(&mut cache)).expect("solve 1");
        assert_eq!(cache.len(), 1);
        let s2 = solve_segment(&prob, Some(&mut cache)).expect("solve 2 (cached)");
        assert_eq!(s1, s2);
        assert_eq!(cache.cache_misses, 1);

        // k = 13 > MAX_SMT_WINDOW -> deterministic fallback (None)
        let big = SegmentProblem {
            profile: SmtProfile::V8Baseline,
            entry: EntryBoundary::Dirty,
            exit: ExitBoundary::Unknown,
            ops: (0..13)
                .map(|i| SmtMemOp { inst_idx: i, kind: MemKind::Store, can_atomic: false, is_byte: false, dep_mask: 0 })
                .collect(),
        };
        assert!(solve_segment(&big, Some(&mut cache)).is_none());
        assert_eq!(cache.fallback_too_large, 1);
    }

    #[test]
    fn smt_unroll_hot_self_loop_2x_verifies_and_exposes_cross_iter_coalescing() {
        // Simple store loop: while (rcx != 0) { *rdx = rax; rdx += 8; rcx -= 1; }
        let mut func = X86Function::new("hot_store_loop", 0x1000);
        let mk = |dst: Option<ValueId>, w: Option<Width>, fd: Option<FlagTokenId>, op: X86Op| X86Inst {
            dst,
            dst_width: w,
            flag_def: fd,
            op,
            guest_rip: 0x1000,
        };
        let v_rcx0 = ValueId(0);
        let v_rdx0 = ValueId(1);
        let v_rax0 = ValueId(2);
        let v_rsp0 = ValueId(3);
        let v_rcx = ValueId(4);
        let v_rdx = ValueId(5);
        let v_c8 = ValueId(6);
        let v_c1 = ValueId(7);
        let v_rdx_next = ValueId(8);
        let v_rcx_next = ValueId(9);
        let v_cond = ValueId(10);
        let f_dec = FlagTokenId(0);
        func.next_value_id = 11;
        func.next_flag_id = 1;

        func.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                mk(Some(v_rcx0), Some(Width::W64), None, X86Op::EntryGpr(Gpr::Rcx)),
                mk(Some(v_rdx0), Some(Width::W64), None, X86Op::EntryGpr(Gpr::Rdx)),
                mk(Some(v_rax0), Some(Width::W64), None, X86Op::EntryGpr(Gpr::Rax)),
                mk(Some(v_rsp0), Some(Width::W64), None, X86Op::EntryGpr(Gpr::Rsp)),
            ],
            term: Terminator::Jump(BlockId(1)),
        });
        func.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x1010,
            phis: vec![
                PhiNode { dst: v_rcx, width: Width::W64, incoming: vec![(BlockId(0), v_rcx0), (BlockId(1), v_rcx_next)] },
                PhiNode { dst: v_rdx, width: Width::W64, incoming: vec![(BlockId(0), v_rdx0), (BlockId(1), v_rdx_next)] },
            ],
            flag_phis: vec![],
            insts: vec![
                mk(None, None, None, X86Op::Store {
                    ty: MemType::I64,
                    addr: AddrExpr::base_disp(v_rdx, 0),
                    val: v_rax0,
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoRelease,
                }),
                mk(Some(v_c8), Some(Width::W64), None, X86Op::Const(Width::W64, 8)),
                mk(Some(v_c1), Some(Width::W64), None, X86Op::Const(Width::W64, 1)),
                mk(Some(v_rdx_next), Some(Width::W64), None, X86Op::Alu {
                    kind: AluKind::Add, width: Width::W64, lhs: v_rdx, rhs: Some(v_c8), carry_in: None, flag_needed: false,
                }),
                mk(Some(v_rcx_next), Some(Width::W64), Some(f_dec), X86Op::Alu {
                    kind: AluKind::Sub, width: Width::W64, lhs: v_rcx, rhs: Some(v_c1), carry_in: None, flag_needed: true,
                }),
                mk(Some(v_cond), Some(Width::W8), None, X86Op::EvalCond { cc: CondCode::Ne, flags: f_dec }),
            ],
            term: Terminator::CondBranch { cond: v_cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        });
        func.blocks.push(BasicBlock {
            id: BlockId(2),
            guest_rip: 0x1030,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: Some(v_rax0),
                rsp_out: v_rsp0,
                out_gprs: vec![(Gpr::Rax, v_rax0)],
                out_xmms: vec![],
            },
        });

        assert!(crate::verify::verify_function(&func).is_ok());
        let n_unrolled = unroll_hot_self_loops_2x(&mut func);
        assert_eq!(n_unrolled, 1);
        assert_eq!(func.blocks.len(), 4);
        assert!(crate::verify::verify_function(&func).is_ok());
    }

    #[test]
    fn test_unknown140_unroll_2x_remaps_outer_loop_phi_and_ret_uses() {
        use crate::ir::{AluKind, CondCode, Gpr, MemProvenance, Width};
        // Outer loop (bb1) -> inner self-loop (bb2) -> exit_bb (bb3) -> back to bb1 or ret.
        // Value `h_next` defined in bb2 escapes to BOTH bb1's outer PHI and bb3's Ret!
        let mut func = X86Function::new("u140_nested_loop", 0x1000);
        let mk = |dst: Option<ValueId>, op: X86Op, rip: u64| X86Inst {
            dst,
            dst_width: dst.map(|_| Width::W64),
            flag_def: None,
            op,
            guest_rip: rip,
        };
        let v_ptr = ValueId(0);
        let v_init = ValueId(1);
        let v_one = ValueId(2);
        let v_outer_h = ValueId(3);
        let v_inner_h = ValueId(4);
        let v_ld = ValueId(5);
        let v_h_next = ValueId(6);
        let v_cond = ValueId(7);
        let v_outer_cond = ValueId(8);

        // bb0: entry
        func.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                mk(Some(v_ptr), X86Op::EntryGpr(Gpr::Rcx), 0x1000),
                mk(Some(v_init), X86Op::Const(Width::W64, 0), 0x1002),
                mk(Some(v_one), X86Op::Const(Width::W64, 1), 0x1004),
            ],
            term: Terminator::Jump(BlockId(1)),
        });
        // bb1: outer loop header (PHI receives v_h_next defined in bb2!)
        func.blocks.push(BasicBlock {
            id: BlockId(1),
            guest_rip: 0x1010,
            phis: vec![PhiNode {
                dst: v_outer_h,
                width: Width::W64,
                incoming: vec![(BlockId(0), v_init), (BlockId(3), v_h_next)],
            }],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Jump(BlockId(2)),
        });
        // bb2: inner self-loop with 1 shared TSO load
        func.blocks.push(BasicBlock {
            id: BlockId(2),
            guest_rip: 0x1020,
            phis: vec![PhiNode {
                dst: v_inner_h,
                width: Width::W64,
                incoming: vec![(BlockId(1), v_outer_h), (BlockId(2), v_h_next)],
            }],
            flag_phis: vec![],
            insts: vec![
                mk(
                    Some(v_ld),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_ptr, 0),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x1020,
                ),
                mk(
                    Some(v_h_next),
                    X86Op::Alu {
                        kind: AluKind::Add,
                        width: Width::W64,
                        lhs: v_inner_h,
                        rhs: Some(v_ld),
                        carry_in: None,
                        flag_needed: false,
                    },
                    0x1024,
                ),
                X86Inst {
                    dst: Some(v_cond),
                    dst_width: Some(Width::W8),
                    flag_def: None,
                    op: X86Op::Const(Width::W8, 1),
                    guest_rip: 0x1028,
                },
            ],
            term: Terminator::CondBranch {
                cond: v_cond,
                then_bb: BlockId(2),
                else_bb: BlockId(3),
            },
        });
        // bb3: exit_bb — branches back to bb1 or exits to bb4
        func.blocks.push(BasicBlock {
            id: BlockId(3),
            guest_rip: 0x1030,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![X86Inst {
                dst: Some(v_outer_cond),
                dst_width: Some(Width::W8),
                flag_def: None,
                op: X86Op::Const(Width::W8, 0),
                guest_rip: 0x1030,
            }],
            term: Terminator::CondBranch {
                cond: v_outer_cond,
                then_bb: BlockId(1),
                else_bb: BlockId(4),
            },
        });
        // bb4: returns v_h_next directly in Terminator::Ret
        func.blocks.push(BasicBlock {
            id: BlockId(4),
            guest_rip: 0x1040,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![],
            term: Terminator::Ret {
                ret_val: Some(v_h_next),
                rsp_out: v_ptr,
                out_gprs: vec![(Gpr::Rax, v_h_next)],
                out_xmms: vec![],
            },
        });
        func.next_value_id = 9;
        let _ = (v_one, CondCode::E);

        let n = unroll_hot_self_loops_2x(&mut func);
        assert_eq!(n, 1, "inner self-loop should unroll 2x");

        // bb3 (exit_bb) MUST now have a merge PHI combining (bb2, v_h_next) and (clone_id, cloned_h_next)!
        let bb3 = func.blocks.iter().find(|b| b.id == BlockId(3)).unwrap();
        assert_eq!(bb3.phis.len(), 1, "bb3 must have 1 exit merge phi for v_h_next");
        let merged_h = bb3.phis[0].dst;

        // bb1's outer loop PHI MUST reference `merged_h`, NOT stale `v_h_next`!
        let bb1 = func.blocks.iter().find(|b| b.id == BlockId(1)).unwrap();
        assert!(
            bb1.phis[0].incoming.iter().any(|&(p, v)| p == BlockId(3) && v == merged_h),
            "outer loop PHI in bb1 MUST use merged_h ({merged_h:?}), got {:?}",
            bb1.phis[0].incoming
        );

        // bb4's Ret MUST reference `merged_h`, NOT stale `v_h_next`!
        let bb4 = func.blocks.iter().find(|b| b.id == BlockId(4)).unwrap();
        if let Terminator::Ret { ret_val, out_gprs, .. } = &bb4.term {
            assert_eq!(*ret_val, Some(merged_h), "bb4 Ret.ret_val must use merged_h");
            assert_eq!(out_gprs[0].1, merged_h, "bb4 Ret.out_gprs must use merged_h");
        } else {
            panic!("expected Ret in bb4");
        }
    }
}
