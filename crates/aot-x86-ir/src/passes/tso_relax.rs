//! 5-Layer Sound TSO Relaxation pass (`tso_relax.rs`, Phase 4.3).
//!
//! Monotone, proof-carrying layers independently toggleable via `max_layer` (0..=5):
//! - Layer 1: PE Volatile Metadata (`VolatileMetaTable` from `IMAGE_VOLATILE_METADATA`):
//!   relaxes an instruction at `guest_rip` iff its RVA lies inside `info_ranges`
//!   (compiled with `/volatile:metadata`) AND is NOT listed in `access_rvas`
//!   (`VolatileAccessTable`). Volatile RVAs and functions outside `info_ranges`
//!   remain TSO-ordered unless relaxed by Layers 2–4 (Unknown #99).
//! - Layer 2: Proven non-escaping local stack (`GuestStackFrame { escapes: false }`) -> `Relaxed`.
//! - Layer 3: Immutable read-only PE sections (`ImmutableRdata`) -> `Relaxed`.
//! - Layer 4: Thread-local `gs:` TEB accesses (`ThreadLocalGs`) -> `Relaxed`.
//! - Layer 5: Hardware RCPC2 / TSO hint (leaves `HeapOrGlobal` at `TsoAcquire`/`TsoRelease`
//!   unless `hardware_tso == true`, while reporting eligible count for `+rcpc-immo` `ldapur`/`stlur`).

use std::collections::BTreeSet;

use crate::ir::{MemOrder, MemProvenance, X86Function, X86Op};

/// Parsed PE `IMAGE_VOLATILE_METADATA` table for sound Layer 1 TSO relaxation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolatileMetaTable {
    pub image_base: u64,
    /// Explicit volatile instruction RVAs from `VolatileAccessTable` (MUST remain TSO-ordered).
    pub access_rvas: BTreeSet<u32>,
    /// Half-open `(start_rva, end_rva)` ranges from `VolatileInfoRangeTable` compiled with `/volatile:metadata`.
    pub info_ranges: Vec<(u32, u32)>,
}

impl VolatileMetaTable {
    /// Returns `true` iff `guest_rip` is provably non-volatile under PE Volatile Metadata:
    /// it falls inside a `/volatile:metadata` info range AND is not in the volatile access table.
    pub fn is_provably_non_volatile(&self, guest_rip: u64) -> bool {
        let Some(rva_u64) = guest_rip.checked_sub(self.image_base) else {
            return false;
        };
        let Ok(rva) = u32::try_from(rva_u64) else {
            return false;
        };
        if self.access_rvas.contains(&rva) {
            return false;
        }
        self.info_ranges.iter().any(|&(lo, hi)| rva >= lo && rva < hi)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsoConfig {
    pub has_volatile_metadata: bool,
    /// Optional parsed `IMAGE_VOLATILE_METADATA` table. When `Some`, Layer 1 checks
    /// `is_provably_non_volatile(inst.guest_rip)` per instruction (sound).
    pub volatile_meta: Option<VolatileMetaTable>,
    pub hardware_tso: bool,
    /// Explicit relaxed-TSO mode (`--tso-mode=relaxed`): relaxes all normal
    /// loads/stores to `MemOrder::Relaxed` while preserving `MemOrder::SeqCst` (`LOCK`/`MFENCE`).
    pub relaxed_tso: bool,
    /// Phase B1 (`--tso-mode=selective-store-release`): when `relaxed_tso` is true, keep
    /// `MemOrder::TsoRelease` on non-loop scalar `HeapOrGlobal` stores (closing non-looping
    /// pointer/flag publish `MP` patterns while keeping loads, loops, and vectors relaxed).
    pub store_release_non_loop_scalars: bool,
    /// Phase C3 (`--tso-vector-relaxed`): relax 128-bit SIMD (`MemType::V128`)
    /// loads/stores to `MemOrder::Relaxed` even in strict TSO mode (matches FEX `VectorTSO=0`).
    pub vector_relaxed: bool,
    /// Checkpoint v49 (P2.1): When `true` (`--tso-no-loop-unroll`), skip
    /// `tso_smt::unroll_hot_self_loops_2x` for A/B benchmarking strict TSO I-cache vs barrier trade-offs.
    pub disable_loop_unroll: bool,
    /// Highest relaxation layer enabled (`0` = strict TSO everywhere, `1..=5`).
    pub max_layer: u8,
}

impl Default for TsoConfig {
    fn default() -> Self {
        Self {
            has_volatile_metadata: false,
            volatile_meta: None,
            hardware_tso: false,
            relaxed_tso: false,
            store_release_non_loop_scalars: false,
            vector_relaxed: false,
            disable_loop_unroll: false,
            max_layer: 4,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TsoRelaxStats {
    pub relaxed_layer1_vol_meta: usize,
    pub relaxed_layer2_stack: usize,
    pub relaxed_layer2_fresh_alloc: usize,
    pub relaxed_layer2_private_param: usize,
    pub relaxed_layer3_rdata: usize,
    pub relaxed_vector_tso: usize,
    pub relaxed_layer4_gs: usize,
    pub relaxed_layer5_hw_tso: usize,
    pub relaxed_tso_override: usize,
    pub remaining_tso: usize,
}

pub fn run(func: &mut X86Function, cfg: &TsoConfig) -> TsoRelaxStats {
    let mut stats = TsoRelaxStats::default();
    let loop_bbs: std::collections::BTreeSet<crate::ir::BlockId> =
        if cfg.relaxed_tso && cfg.store_release_non_loop_scalars {
            crate::passes::tso_classify::detect_natural_loops(func)
                .into_values()
                .flatten()
                .collect()
        } else {
            std::collections::BTreeSet::new()
        };

    for b in &mut func.blocks {
        let in_loop = loop_bbs.contains(&b.id);
        for inst in &mut b.insts {
            let guest_rip = inst.guest_rip;
            let (prov, order, is_store, is_scalar_store, is_v128) = match &mut inst.op {
                X86Op::Load { ty, prov, order, .. } => {
                    (*prov, order, false, false, *ty == crate::ir::MemType::V128)
                }
                X86Op::LoadScalarFp { prov, order, .. } => (*prov, order, false, false, false),
                X86Op::Store { ty, prov, order, .. } => (
                    *prov,
                    order,
                    true,
                    *ty != crate::ir::MemType::V128,
                    *ty == crate::ir::MemType::V128,
                ),
                X86Op::StoreScalarFp { prov, order, .. } => (*prov, order, true, true, false),
                _ => continue,
            };

            // Preserve explicit SeqCst (LOCK / MFENCE) barriers unconditionally.
            if *order == MemOrder::SeqCst {
                stats.remaining_tso += 1;
                continue;
            }

            if cfg.relaxed_tso {
                if cfg.store_release_non_loop_scalars
                    && is_scalar_store
                    && !in_loop
                    && matches!(prov, MemProvenance::HeapOrGlobal)
                {
                    *order = MemOrder::TsoRelease;
                    stats.remaining_tso += 1;
                } else {
                    *order = MemOrder::Relaxed;
                    stats.relaxed_tso_override += 1;
                }
                continue;
            }

            let layer1_ok = cfg.max_layer >= 1
                && match &cfg.volatile_meta {
                    Some(vm) => vm.is_provably_non_volatile(guest_rip),
                    None => cfg.has_volatile_metadata,
                };

            if layer1_ok {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer1_vol_meta += 1;
            } else if cfg.max_layer >= 2
                && matches!(prov, MemProvenance::GuestStackFrame { escapes: false, .. })
            {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer2_stack += 1;
            } else if cfg.max_layer >= 2
                && matches!(prov, MemProvenance::FreshAlloc { escapes: false })
            {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer2_fresh_alloc += 1;
            } else if cfg.max_layer >= 2
                && matches!(prov, MemProvenance::ThreadPrivateParam)
            {
                *order = MemOrder::Relaxed;
                stats.relaxed_layer2_private_param += 1;
            } else if cfg.vector_relaxed && is_v128 {
                *order = MemOrder::Relaxed;
                stats.relaxed_vector_tso += 1;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AddrExpr, BasicBlock, BlockId, MemType, Terminator, ValueId, Width, X86Inst};

    #[test]
    fn test_unknown99_volatile_meta_table_soundness() {
        let mut access_rvas = BTreeSet::new();
        access_rvas.insert(0x61a8);
        let vm = VolatileMetaTable {
            image_base: 0x14000_0000,
            access_rvas,
            info_ranges: vec![(0x5a30, 0x68f0)],
        };
        assert!(vm.is_provably_non_volatile(0x14000_5a40));
        assert!(!vm.is_provably_non_volatile(0x14000_61a8));
        assert!(!vm.is_provably_non_volatile(0x14000_1000));

        let mk_load = |id: u32, rip: u64| X86Inst {
            dst: Some(ValueId(id)),
            dst_width: Some(Width::W64),
            op: X86Op::Load {
                addr: AddrExpr::abs(0x2000),
                ty: MemType::I64,
                prov: MemProvenance::HeapOrGlobal,
                order: MemOrder::TsoAcquire,
            },
            guest_rip: rip,
            flag_def: None,
        };
        let mut func = X86Function {
            name: "test_vol_meta".to_string(),
            entry_rip: 0x14000_5a30,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                guest_rip: 0x14000_5a30,
                phis: vec![],
                flag_phis: vec![],
                insts: vec![
                    mk_load(0, 0x14000_5a40),
                    mk_load(1, 0x14000_61a8),
                    mk_load(2, 0x14000_1000),
                ],
                term: Terminator::Ret {
                    ret_val: None,
                    rsp_out: ValueId(0),
                    out_gprs: vec![],
                    out_xmms: vec![],
                },
            }],
            next_value_id: 3,
            next_flag_id: 0,
        };
        let cfg = TsoConfig {
            has_volatile_metadata: true,
            volatile_meta: Some(vm),
            hardware_tso: false,
            relaxed_tso: false,
            store_release_non_loop_scalars: false,
            vector_relaxed: false,
            disable_loop_unroll: false,
            max_layer: 1,
        };
        let stats = run(&mut func, &cfg);
        assert_eq!(stats.relaxed_layer1_vol_meta, 1);
        assert_eq!(stats.remaining_tso, 2);
        let orders: Vec<MemOrder> = func.blocks[0]
            .insts
            .iter()
            .map(|i| match i.op {
                X86Op::Load { order, .. } => order,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            orders,
            vec![MemOrder::Relaxed, MemOrder::TsoAcquire, MemOrder::TsoAcquire]
        );
    }

    #[test]
    fn test_relaxed_tso_preserves_seq_cst_and_relaxes_normal_mem() {
        let mk_load = |id: u32, order: MemOrder| X86Inst {
            dst: Some(ValueId(id)),
            dst_width: Some(Width::W64),
            op: X86Op::Load {
                addr: AddrExpr::abs(0x2000),
                ty: MemType::I64,
                prov: MemProvenance::HeapOrGlobal,
                order,
            },
            guest_rip: 0x14000_2000,
            flag_def: None,
        };
        let mut func = X86Function {
            name: "relaxed_test".to_string(),
            entry_rip: 0x14000_2000,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                guest_rip: 0x14000_2000,
                phis: vec![],
                flag_phis: vec![],
                insts: vec![
                    mk_load(1, MemOrder::TsoAcquire),
                    mk_load(2, MemOrder::SeqCst),
                ],
                term: Terminator::Ret {
                    ret_val: None,
                    rsp_out: ValueId(0),
                    out_gprs: vec![],
                    out_xmms: vec![],
                },
            }],
            next_value_id: 3,
            next_flag_id: 0,
        };
        let cfg = TsoConfig {
            relaxed_tso: true,
            ..TsoConfig::default()
        };
        let stats = run(&mut func, &cfg);
        assert_eq!(stats.relaxed_tso_override, 1);
        assert_eq!(stats.remaining_tso, 1);
        let ord0 = match func.blocks[0].insts[0].op {
            X86Op::Load { order, .. } => order,
            _ => unreachable!(),
        };
        let ord1 = match func.blocks[0].insts[1].op {
            X86Op::Load { order, .. } => order,
            _ => unreachable!(),
        };
        assert_eq!(ord0, MemOrder::Relaxed);
        assert_eq!(ord1, MemOrder::SeqCst);
    }

    #[test]
    fn test_selective_store_release_keeps_non_loop_scalar_stores_and_relaxes_loads_and_vectors() {
        let mut func = X86Function {
            name: "test_sel_sr".into(),
            entry_rip: 0x14000_3000,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                guest_rip: 0x14000_3000,
                phis: vec![],
                flag_phis: vec![],
                insts: vec![
                    X86Inst {
                        dst: Some(ValueId(1)),
                        dst_width: Some(Width::W64),
                        op: X86Op::Load {
                            addr: AddrExpr::abs(0x2000),
                            ty: MemType::I64,
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoAcquire,
                        },
                        guest_rip: 0x14000_3000,
                        flag_def: None,
                    },
                    X86Inst {
                        dst: None,
                        dst_width: None,
                        op: X86Op::Store {
                            addr: AddrExpr::abs(0x2008),
                            val: ValueId(1),
                            ty: MemType::I64,
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        guest_rip: 0x14000_3004,
                        flag_def: None,
                    },
                    X86Inst {
                        dst: None,
                        dst_width: None,
                        op: X86Op::Store {
                            addr: AddrExpr::abs(0x2010),
                            val: ValueId(2),
                            ty: MemType::V128,
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        guest_rip: 0x14000_3008,
                        flag_def: None,
                    },
                ],
                term: Terminator::Ret {
                    ret_val: None,
                    rsp_out: ValueId(0),
                    out_gprs: vec![],
                    out_xmms: vec![],
                },
            }],
            next_value_id: 3,
            next_flag_id: 0,
        };
        let cfg = TsoConfig {
            relaxed_tso: true,
            store_release_non_loop_scalars: true,
            ..TsoConfig::default()
        };
        let stats = run(&mut func, &cfg);
        assert_eq!(stats.remaining_tso, 1);
        assert!(matches!(func.blocks[0].insts[0].op, X86Op::Load { order: MemOrder::Relaxed, .. }));
        assert!(matches!(func.blocks[0].insts[1].op, X86Op::Store { order: MemOrder::TsoRelease, .. }));
        assert!(matches!(func.blocks[0].insts[2].op, X86Op::Store { order: MemOrder::Relaxed, .. }));
    }

    #[test]
    fn test_phase_c2_and_c3_private_param_and_vector_relaxed() {
        // mov rax, [rcx]; movdqu xmm0, [rdx]; movdqu [r8], xmm0; ret
        let code: &[u8] = &[
            0x48, 0x8b, 0x01,       // mov rax, [rcx]
            0xf3, 0x0f, 0x6f, 0x02, // movdqu xmm0, [rdx]
            0xf3, 0x0f, 0x7f, 0x00, // movdqu [rax], xmm0
            0xc3,                   // ret
        ];
        let mut f1 = crate::lift::lift_function("test_c2_c3", 0x140002000, code, &crate::lift::LiftConfig::default()).unwrap();
        let priv_mask = 1u16 << (crate::Gpr::Rcx as u8);
        crate::passes::stack_provenance::run_with_callees_and_private_params(&mut f1, &std::collections::BTreeMap::new(), priv_mask);
        let mut cfg = TsoConfig::default();
        let st_strict = run(&mut f1, &cfg);
        assert_eq!(st_strict.relaxed_layer2_private_param, 1, "rcx ThreadPrivateParam load should relax in Layer 2");
        assert_eq!(st_strict.relaxed_vector_tso, 0, "V128 ops must remain strict when vector_relaxed=false");

        let mut f2 = crate::lift::lift_function("test_c3_vec", 0x140002000, code, &crate::lift::LiftConfig::default()).unwrap();
        crate::passes::stack_provenance::run_with_callees_and_private_params(&mut f2, &std::collections::BTreeMap::new(), priv_mask);
        cfg.vector_relaxed = true;
        let st_vec = run(&mut f2, &cfg);
        assert_eq!(st_vec.relaxed_vector_tso, 2, "both V128 load and store should relax when vector_relaxed=true");
    }
}
