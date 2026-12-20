//! Tier 3 `.rdata` pointer-chasing provenance pass (`rdata_provenance.rs`, Phase 2A).
//!
//! Propagates `MemProvenance::ImmutableRdata` from RIP-relative `.rdata` base pointers
//! (`lea reg, [rip + table]`) and `.rdata` constants through `Copy`, `Lea`, `Add`/`Sub`,
//! and `Phi` chains to indexed table loads (`mov eax, [rbx + rcx*4 + disp]`).
//!
//! Soundness invariants:
//! - Only `Load` and `LoadScalarFp` are ever tagged `ImmutableRdata` (never `Store`).
//! - Any pointer originating outside `rdata_ranges` (including `__ImageBase` at `image_base + 0`
//!   which lies in the PE header, not inside `.rdata`) is excluded from `rdata_ptrs` via a
//!   2-phase monotone fixpoint so cross-section RVA addressing cannot be misclassified.
//! - Direct constant-offset accesses (`addr.index.is_none()`) verify that the exact final
//!   virtual address `va + disp` still lies inside `rdata_ranges`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{AluKind, MemProvenance, ValueId, X86Function, X86Op};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RdataPtr {
    /// Exact virtual address proven inside `(section_start, section_end)`.
    Exact { va: u64, section_start: u64 },
    /// Indexed pointer derived from a base proven inside `section_start`.
    Indexed { section_start: u64 },
}

impl RdataPtr {
    #[inline]
    fn section_start(self) -> u64 {
        match self {
            Self::Exact { section_start, .. } | Self::Indexed { section_start } => section_start,
        }
    }
}

#[inline]
fn find_rdata_section(va: u64, rdata_ranges: &[(u64, u64)]) -> Option<u64> {
    for &(start, end) in rdata_ranges {
        if va >= start && va < end {
            return Some(start);
        }
    }
    None
}

/// Tags `Load` / `LoadScalarFp` instructions whose base pointer is proven to point into
/// an immutable read-only PE section (`rdata_ranges`) with `MemProvenance::ImmutableRdata`.
///
/// Returns the number of newly tagged loads.
pub fn run(func: &mut X86Function, rdata_ranges: &[(u64, u64)]) -> usize {
    if rdata_ranges.is_empty() {
        return 0;
    }

    // Collect integer constants for exact offset tracking.
    let mut consts: BTreeMap<ValueId, i64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Const(_, v)) = (inst.dst, &inst.op) {
                consts.insert(dst, *v as i64);
            }
        }
    }

    // Phase A: Mark every SSA value that can originate from a non-rdata source as `non_rdata`
    // and propagate to fixpoint (any Phi with a non-rdata incoming edge is non-rdata).
    let mut non_rdata: BTreeSet<ValueId> = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            let may_be_rdata = match &inst.op {
                X86Op::Lea(addr) if !addr.seg_gs => {
                    if addr.rip_rel && addr.base.is_none() && addr.index.is_none() {
                        find_rdata_section(addr.disp as u64, rdata_ranges).is_some()
                    } else {
                        addr.base.is_some()
                    }
                }
                X86Op::Const(_, v) => find_rdata_section(*v, rdata_ranges).is_some(),
                X86Op::Copy(_, _) => true,
                X86Op::Alu {
                    kind: AluKind::Add | AluKind::Sub,
                    rhs: Some(_),
                    ..
                } => true,
                _ => false,
            };
            if !may_be_rdata {
                non_rdata.insert(dst);
            }
        }
    }

    let mut ns_changed = true;
    while ns_changed {
        ns_changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if !non_rdata.contains(&phi.dst)
                    && (phi.incoming.is_empty()
                        || phi.incoming.iter().any(|(_, v)| non_rdata.contains(v)))
                {
                    non_rdata.insert(phi.dst);
                    ns_changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_rdata.contains(&dst) {
                    continue;
                }
                let is_non = match &inst.op {
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        if addr.rip_rel && addr.base.is_none() && addr.index.is_none() {
                            false
                        } else {
                            addr.base.map_or(true, |base| non_rdata.contains(&base))
                        }
                    }
                    X86Op::Const(_, _) => false,
                    X86Op::Copy(_, src) => non_rdata.contains(src),
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(_),
                        ..
                    } => non_rdata.contains(lhs),
                    _ => true,
                };
                if is_non {
                    non_rdata.insert(dst);
                    ns_changed = true;
                }
            }
        }
    }

    // Phase B: Propagate proven `.rdata` section pointers only across values not in `non_rdata`.
    let mut rdata_ptrs: BTreeMap<ValueId, RdataPtr> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if non_rdata.contains(&phi.dst) {
                    continue;
                }
                let visited: Vec<RdataPtr> = phi
                    .incoming
                    .iter()
                    .filter(|(_, v)| *v != phi.dst)
                    .filter_map(|(_, v)| rdata_ptrs.get(v).copied())
                    .collect();
                if visited.is_empty() {
                    continue;
                }
                let sec0 = visited[0].section_start();
                if !visited.iter().all(|rp| rp.section_start() == sec0) {
                    // Incoming edges from different sections — drop conservatively.
                    non_rdata.insert(phi.dst);
                    rdata_ptrs.remove(&phi.dst);
                    changed = true;
                    continue;
                }
                let merged = if visited.iter().all(|&rp| rp == visited[0]) {
                    visited[0]
                } else {
                    RdataPtr::Indexed { section_start: sec0 }
                };
                if rdata_ptrs.get(&phi.dst).copied() != Some(merged) {
                    rdata_ptrs.insert(phi.dst, merged);
                    changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_rdata.contains(&dst) {
                    continue;
                }
                let derived = match &inst.op {
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        if addr.rip_rel && addr.base.is_none() && addr.index.is_none() {
                            let va = addr.disp as u64;
                            find_rdata_section(va, rdata_ranges)
                                .map(|section_start| RdataPtr::Exact { va, section_start })
                        } else if let Some(base) = addr.base {
                            rdata_ptrs.get(&base).copied().and_then(|rp| match rp {
                                RdataPtr::Exact { va, section_start } if addr.index.is_none() => {
                                    let next_va = va.wrapping_add(addr.disp as u64);
                                    find_rdata_section(next_va, rdata_ranges).map(|ns| {
                                        RdataPtr::Exact {
                                            va: next_va,
                                            section_start: ns,
                                        }
                                    })
                                }
                                RdataPtr::Exact { section_start, .. }
                                | RdataPtr::Indexed { section_start } => {
                                    Some(RdataPtr::Indexed { section_start })
                                }
                            })
                        } else {
                            None
                        }
                    }
                    X86Op::Const(_, v) => find_rdata_section(*v, rdata_ranges)
                        .map(|section_start| RdataPtr::Exact { va: *v, section_start }),
                    X86Op::Copy(_, src) => rdata_ptrs.get(src).copied(),
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => rdata_ptrs.get(lhs).copied().and_then(|rp| {
                        let delta = consts.get(rhs).copied();
                        match (rp, delta, &inst.op) {
                            (
                                RdataPtr::Exact { va, .. },
                                Some(d),
                                X86Op::Alu { kind: AluKind::Add, .. },
                            ) => {
                                let next_va = va.wrapping_add(d as u64);
                                find_rdata_section(next_va, rdata_ranges).map(|section_start| {
                                    RdataPtr::Exact {
                                        va: next_va,
                                        section_start,
                                    }
                                })
                            }
                            (
                                RdataPtr::Exact { va, .. },
                                Some(d),
                                X86Op::Alu { kind: AluKind::Sub, .. },
                            ) => {
                                let next_va = va.wrapping_sub(d as u64);
                                find_rdata_section(next_va, rdata_ranges).map(|section_start| {
                                    RdataPtr::Exact {
                                        va: next_va,
                                        section_start,
                                    }
                                })
                            }
                            (
                                RdataPtr::Exact { section_start, .. }
                                | RdataPtr::Indexed { section_start },
                                _,
                                _,
                            ) => Some(RdataPtr::Indexed { section_start }),
                        }
                    }),
                    _ => None,
                };
                if let Some(rp) = derived {
                    if rdata_ptrs.get(&dst).copied() != Some(rp) {
                        rdata_ptrs.insert(dst, rp);
                        changed = true;
                    }
                }
            }
        }
    }

    // Phase C: Tag Load / LoadScalarFp instructions whose base is a proven `.rdata` pointer.
    let mut tagged = 0usize;
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            let (addr, prov) = match &mut inst.op {
                X86Op::Load { addr, prov, .. } | X86Op::LoadScalarFp { addr, prov, .. } => {
                    (addr, prov)
                }
                _ => continue,
            };
            if !matches!(*prov, MemProvenance::HeapOrGlobal) || addr.seg_gs {
                continue;
            }
            if addr.rip_rel && addr.base.is_none() && addr.index.is_none() {
                let va = addr.disp as u64;
                if let Some(sec_start) = find_rdata_section(va, rdata_ranges) {
                    *prov = MemProvenance::ImmutableRdata {
                        section_rva: (va - sec_start) as u32,
                    };
                    tagged += 1;
                }
                continue;
            }
            if let Some(base) = addr.base {
                if let Some(&rp) = rdata_ptrs.get(&base) {
                    match rp {
                        RdataPtr::Exact { va, .. } if addr.index.is_none() => {
                            let final_va = va.wrapping_add(addr.disp as u64);
                            if let Some(sec_start) = find_rdata_section(final_va, rdata_ranges) {
                                *prov = MemProvenance::ImmutableRdata {
                                    section_rva: (final_va - sec_start) as u32,
                                };
                                tagged += 1;
                            }
                        }
                        RdataPtr::Exact { va, section_start } => {
                            *prov = MemProvenance::ImmutableRdata {
                                section_rva: (va - section_start) as u32,
                            };
                            tagged += 1;
                        }
                        RdataPtr::Indexed { .. } => {
                            *prov = MemProvenance::ImmutableRdata { section_rva: 0 };
                            tagged += 1;
                        }
                    }
                }
            }
        }
    }

    tagged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MemOrder, MemProvenance, X86Op};
    use crate::lift::{lift_function, LiftConfig};
    use crate::passes::tso_relax::{self, TsoConfig};

    #[test]
    fn test_phase2a_tier3_rdata_table_lookup_relaxed() {
        // lea rbx, [rip + 0x1000]  -> 0x140001007 + 0x1000 = 0x140002007 (inside .rdata!)
        // mov eax, [rbx + rcx*4]   -> indexed table lookup into .rdata!
        // ret
        let code: &[u8] = &[
            0x48, 0x8d, 0x1d, 0x00, 0x10, 0x00, 0x00, // lea rbx, [rip + 0x1000]
            0x8b, 0x04, 0x8b,                         // mov eax, [rbx + rcx*4]
            0xc3,                                     // ret
        ];
        let rdata_ranges = vec![(0x14000_2000u64, 0x14000_4000u64)];
        let cfg = LiftConfig {
            rdata_ranges: rdata_ranges.clone(),
            ..LiftConfig::default()
        };
        let mut func = lift_function("rdata_lookup", 0x14000_1000, code, &cfg).unwrap();
        let tagged = run(&mut func, &rdata_ranges);
        assert_eq!(tagged, 1, "indexed .rdata table load must be tagged ImmutableRdata");

        let stats = tso_relax::run(&mut func, &TsoConfig::default());
        assert_eq!(stats.relaxed_layer3_rdata, 1);
        assert_eq!(stats.remaining_tso, 0);

        let load_order = func.blocks[1]
            .insts
            .iter()
            .find_map(|i| match i.op {
                X86Op::Load { order, prov, .. } => Some((order, prov)),
                _ => None,
            })
            .unwrap();
        assert_eq!(load_order.0, MemOrder::Relaxed);
        assert!(matches!(load_order.1, MemProvenance::ImmutableRdata { .. }));
    }

    #[test]
    fn test_phase2a_tier3_image_base_anchor_not_misclassified_as_rdata() {
        // lea rbx, [rip - 0x1007]  -> 0x14000_0000 (__ImageBase, outside .rdata!)
        // mov eax, [rbx + rcx*4]   -> could index into .data; MUST stay HeapOrGlobal!
        // ret
        let code: &[u8] = &[
            0x48, 0x8d, 0x1d, 0xf9, 0xef, 0xff, 0xff, // lea rbx, [rip - 0x1007]
            0x8b, 0x04, 0x8b,                         // mov eax, [rbx + rcx*4]
            0xc3,                                     // ret
        ];
        let rdata_ranges = vec![(0x14000_2000u64, 0x14000_4000u64)];
        let cfg = LiftConfig {
            rdata_ranges: rdata_ranges.clone(),
            ..LiftConfig::default()
        };
        let mut func = lift_function("imgbase_lookup", 0x14000_1000, code, &cfg).unwrap();
        let tagged = run(&mut func, &rdata_ranges);
        assert_eq!(tagged, 0, "__ImageBase pointer must NEVER be classified as ImmutableRdata");
    }
}
