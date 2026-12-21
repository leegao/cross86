//! Phase 5 / Tier 7: Selective Hot-Function Dual-Versioning (`_st` / `_tso`) Selector.
//!
//! Scores lifted `aot-x86-ir` functions by shared-memory TSO barrier density and loop
//! structure, then greedily selects the highest-value subset within a configurable
//! guest-code byte budget (default 25%, keeping `zstd.exe.aot.dll < 2.1 MiB`).

use std::collections::BTreeSet;

use aot_x86_ir::{MemOrder, X86Function, X86Op};

/// Bit 32 of `AotModuleState::smc_epoch` (`AtomicU64`):
/// - Lower 32 bits `[31:0]`: SMC invalidation counter (checked by `_tso` cross-page guards).
/// - Bit 32 (`1 << 32`): `TSO_MT_FLAG` set atomically when the process transitions from
///   `SINGLE_THREADED` -> `MULTI_THREADED` (checked by `_st` post-ext-call bailout guards).
pub const C86_TSO_MT_FLAG: u64 = 1u64 << 32;

/// Minimum guest-code byte floor so small standalone probes and microbenchmarks
/// (e.g., `bench_v34_aot.exe`, `st_to_tso_transition_probe.exe`) can dual-version
/// their barrier-dense kernels even when total `.text` is only a few kilobytes.
const MIN_DUAL_ST_BYTE_FLOOR: u64 = 16 * 1024;

/// Summary metrics for one candidate function evaluated for `_st` / `_tso` dual-versioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualStCandidate {
    pub rva: u32,
    pub guest_bytes: u32,
    /// Number of shared (non-relaxed) memory ops (`TsoAcquire`, `TsoRelease`, `SeqCst`).
    pub shared_mem_ops: u32,
    /// Shared memory ops inside loop blocks (blocks covered by a CFG backedge).
    pub loop_shared_mem_ops: u32,
    /// Whether the CFG contains at least one backedge (`succ <= cur`).
    pub has_loop: bool,
}

impl DualStCandidate {
    /// Deterministic density-weighted priority score favoring compact, barrier-dense loops:
    /// `(loop_shared_mem_ops * 8 + shared_mem_ops) * 1024 / isqrt(guest_bytes.max(1))`.
    #[inline]
    pub fn priority_score(&self) -> u64 {
        let loop_ops = if self.loop_shared_mem_ops > 0 {
            self.loop_shared_mem_ops as u64
        } else if self.has_loop {
            self.shared_mem_ops as u64
        } else {
            0
        };
        let weighted = loop_ops.saturating_mul(8).saturating_add(self.shared_mem_ops as u64);
        let denom = (self.guest_bytes.max(1) as u64).isqrt().max(1);
        weighted.saturating_mul(1024) / denom
    }
}

/// Inspect a post-TSO-pipeline `X86Function` to compute its dual-versioning priority.
pub fn score_function_for_dual_st(
    func: &X86Function,
    rva: u32,
    guest_bytes: u32,
) -> DualStCandidate {
    let mut shared_mem_ops: u32 = 0;
    let mut loop_shared_mem_ops: u32 = 0;
    let mut has_loop = false;

    let mut loop_spans: Vec<(u32, u32)> = Vec::new();
    for blk in &func.blocks {
        for s in blk.term.successors() {
            if s.0 <= blk.id.0 {
                has_loop = true;
                loop_spans.push((s.0, blk.id.0));
            }
        }
    }

    for blk in &func.blocks {
        let in_loop = loop_spans.iter().any(|&(lo, hi)| blk.id.0 >= lo && blk.id.0 <= hi);
        for inst in &blk.insts {
            match &inst.op {
                X86Op::Load { order, .. } | X86Op::Store { order, .. } => {
                    if !matches!(order, MemOrder::Relaxed) {
                        shared_mem_ops = shared_mem_ops.saturating_add(1);
                        if in_loop {
                            loop_shared_mem_ops = loop_shared_mem_ops.saturating_add(1);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    DualStCandidate {
        rva,
        guest_bytes,
        shared_mem_ops,
        loop_shared_mem_ops,
        has_loop,
    }
}

/// Select the highest-priority subset of `candidates` for `_st` / `_tso` dual-versioning
/// without exceeding `budget_pct`% of total candidate guest bytes (floored at 16 KiB).
pub fn select_dual_st_rvas(
    candidates: &[DualStCandidate],
    budget_pct: u32,
    min_shared_ops: u32,
) -> BTreeSet<u32> {
    if budget_pct == 0 || candidates.is_empty() {
        return BTreeSet::new();
    }
    let total_guest_bytes: u64 = candidates.iter().map(|c| c.guest_bytes as u64).sum();
    let pct_budget = total_guest_bytes
        .saturating_mul(budget_pct.min(100) as u64)
        / 100;
    let byte_budget = pct_budget.max(MIN_DUAL_ST_BYTE_FLOOR);

    let mut eligible: Vec<DualStCandidate> = candidates
        .iter()
        .copied()
        .filter(|c| {
            c.shared_mem_ops >= min_shared_ops || (c.has_loop && c.shared_mem_ops >= 2)
        })
        .collect();

    // Sort by (priority_score DESC, shared_mem_ops DESC, rva ASC) for deterministic selection.
    eligible.sort_by(|a, b| {
        b.priority_score()
            .cmp(&a.priority_score())
            .then_with(|| b.shared_mem_ops.cmp(&a.shared_mem_ops))
            .then_with(|| a.rva.cmp(&b.rva))
    });

    let mut selected = BTreeSet::new();
    let mut used_bytes: u64 = 0;
    for c in eligible {
        let next = used_bytes.saturating_add(c.guest_bytes as u64);
        if !selected.is_empty() && next > byte_budget {
            continue;
        }
        selected.insert(c.rva);
        used_bytes = next;
        if used_bytes >= byte_budget {
            break;
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_dual_st_prioritizes_barrier_dense_loops_within_budget() {
        let cands = vec![
            // Large non-loop function with moderate barriers
            DualStCandidate {
                rva: 0x1000,
                guest_bytes: 50_000,
                shared_mem_ops: 20,
                loop_shared_mem_ops: 0,
                has_loop: false,
            },
            // Hot loop with 15 shared ops -> score 60 > 20
            DualStCandidate {
                rva: 0x2000,
                guest_bytes: 15_000,
                shared_mem_ops: 15,
                loop_shared_mem_ops: 15,
                has_loop: true,
            },
            // Tiny loop with 2 shared ops -> eligible via loop threshold
            DualStCandidate {
                rva: 0x3000,
                guest_bytes: 2_000,
                shared_mem_ops: 2,
                loop_shared_mem_ops: 2,
                has_loop: true,
            },
            // Cold function with only 1 shared op -> ineligible
            DualStCandidate {
                rva: 0x4000,
                guest_bytes: 33_000,
                shared_mem_ops: 1,
                loop_shared_mem_ops: 0,
                has_loop: false,
            },
        ];
        // Total = 100_000 bytes; 20% budget = 20_000 bytes.
        // 0x2000 (15k) + 0x3000 (2k) fit within 20k; 0x1000 (50k) exceeds budget.
        let picked = select_dual_st_rvas(&cands, 20, 4);
        assert!(picked.contains(&0x2000));
        assert!(picked.contains(&0x3000));
        assert!(!picked.contains(&0x1000));
        assert!(!picked.contains(&0x4000));
    }

    #[test]
    fn select_dual_st_zero_budget_selects_nothing() {
        let cands = vec![DualStCandidate {
            rva: 0x1000,
            guest_bytes: 100,
            shared_mem_ops: 10,
            loop_shared_mem_ops: 10,
            has_loop: true,
        }];
        assert!(select_dual_st_rvas(&cands, 0, 4).is_empty());
    }
}
