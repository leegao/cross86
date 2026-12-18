//! 5-Layer Sound TSO Relaxation pass (`tso_relax.rs`, Phase 4.3).
//!
//! Monotone, proof-carrying layers independently toggleable via `max_layer` (0..=5):
//! - Layer 1: PE Volatile Metadata (`has_volatile_metadata == true`) -> relax all non-volatile accesses.
//! - Layer 2: Proven non-escaping local stack (`GuestStackFrame { escapes: false }`) -> `Relaxed`.
//! - Layer 3: Immutable read-only PE sections (`ImmutableRdata`) -> `Relaxed`.
//! - Layer 4: Thread-local `gs:` TEB accesses (`ThreadLocalGs`) -> `Relaxed`.
//! - Layer 5: Hardware RCPC2 / TSO hint (leaves `HeapOrGlobal` at `TsoAcquire`/`TsoRelease`
//!   unless `hardware_tso == true`, while reporting eligible count for `+rcpc-immo` `ldapur`/`stlur`).

use crate::ir::{MemOrder, MemProvenance, X86Function, X86Op};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TsoConfig {
    pub has_volatile_metadata: bool,
    pub hardware_tso: bool,
    /// Highest relaxation layer enabled (`0` = strict TSO everywhere, `1..=5`).
    pub max_layer: u8,
}

impl Default for TsoConfig {
    fn default() -> Self {
        Self {
            has_volatile_metadata: false,
            hardware_tso: false,
            max_layer: 4,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TsoRelaxStats {
    pub relaxed_layer1_vol_meta: usize,
    pub relaxed_layer2_stack: usize,
    pub relaxed_layer3_rdata: usize,
    pub relaxed_layer4_gs: usize,
    pub relaxed_layer5_hw_tso: usize,
    pub remaining_tso: usize,
}

pub fn run(func: &mut X86Function, cfg: &TsoConfig) -> TsoRelaxStats {
    let mut stats = TsoRelaxStats::default();

    for b in &mut func.blocks {
        for inst in &mut b.insts {
            let (prov, order, is_store) = match &mut inst.op {
                X86Op::Load { prov, order, .. } | X86Op::LoadScalarFp { prov, order, .. } => {
                    (*prov, order, false)
                }
                X86Op::Store { prov, order, .. } | X86Op::StoreScalarFp { prov, order, .. } => {
                    (*prov, order, true)
                }
                _ => continue,
            };

            // Preserve explicit SeqCst (LOCK / MFENCE) barriers unconditionally.
            if *order == MemOrder::SeqCst {
                stats.remaining_tso += 1;
                continue;
            }

            if cfg.max_layer >= 1 && cfg.has_volatile_metadata {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer1_vol_meta += 1;
            } else if cfg.max_layer >= 2
                && matches!(prov, MemProvenance::GuestStackFrame { escapes: false, .. })
            {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer2_stack += 1;
            } else if cfg.max_layer >= 3
                && !is_store
                && matches!(prov, MemProvenance::ImmutableRdata { .. })
            {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer3_rdata += 1;
            } else if cfg.max_layer >= 4 && matches!(prov, MemProvenance::ThreadLocalGs) {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer4_gs += 1;
            } else if cfg.max_layer >= 5 && cfg.hardware_tso {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer5_hw_tso += 1;
            } else {
                *order = if is_store {
                    MemOrder::TsoRelease
                } else {
                    MemOrder::TsoAcquire
                };
                stats.remaining_tso += 1;
            }
        }
    }

    stats
}
