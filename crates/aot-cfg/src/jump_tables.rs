use std::collections::{BTreeMap, BTreeSet, VecDeque};

use aarch64_ir::{GuestMode, MemoryOrder, SuperBlock};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use x86_lifter::{BlockEntry, DecodedBlock, LiftOptions, SoftwareInterruptAbi, lift};

use crate::{FunctionSpanSet, PeImage};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JumpTableKind {
    MsvcRva,
    GccMovsxd,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JumpTableIndexInfo {
    /// Guest VA of the jump table base (`pe.image_base + table_rva`).
    pub table_va: u64,
    /// Guest PE ImageBase (added to unsigned 32-bit RVA entries in MSVC tables).
    pub image_base: u64,
    pub kind: JumpTableKind,
    /// Ordered guest target VAs indexed by `0..entry_targets.len()`.
    pub entry_targets: Vec<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedJumpTable {
    /// Guest VA of the indirect jump instruction (`jmp reg` / `jmp [mem]`).
    pub branch_va: u64,
    /// RVA of the jump table in the PE image.
    pub table_rva: u32,
    pub kind: JumpTableKind,
    /// Deduplicated, sorted guest VAs of all valid jump-table targets inside the function.
    pub targets: Vec<u64>,
    /// Ordered guest target VAs indexed by `0..entry_targets.len()`.
    pub entry_targets: Vec<u64>,
    /// Guest VA of the instruction loading the jump-table entry (if matched).
    pub table_load_ip: Option<u64>,
    /// True if `[image_base + table_rva, image_base + table_rva + entry_targets.len()*4)` is inside a read-only PE section.
    pub table_is_immutable: bool,
}

/// A lifted PE function together with CFG metadata that cannot be reconstructed
/// from `SuperBlock` alone (such as per-site resolved jump-table targets).
pub struct LiftedFunction {
    pub sb: SuperBlock,
    /// Map from indirect-branch guest VA -> sorted, deduplicated target guest VAs.
    pub jump_table_targets: BTreeMap<u64, Vec<u64>>,
    /// Map from indirect-branch guest VA -> ordered index-table metadata for dense `switch i64 %idx` lowering.
    pub jump_table_index_info: BTreeMap<u64, JumpTableIndexInfo>,
    /// Guest VAs of verified read-only jump-table load instructions (safe for `!cross86.immutable_rdata`).
    pub immutable_load_ips: BTreeSet<u64>,
    pub msvc_tables: usize,
    pub gcc_tables: usize,
    /// Exact count of original decoded x86-64 instructions across all blocks (Phase 0.3 R_x86).
    pub x86_insns: usize,
}

/// Record any `lea reg, [rip + disp]` base addresses inside `insns` into `reg_bases`.
pub fn collect_rip_rel_bases(pe: &PeImage, insns: &[Instruction], reg_bases: &mut BTreeMap<Register, u32>) {
    for insn in insns {
        if insn.mnemonic() == Mnemonic::Lea
            && insn.op_count() >= 2
            && insn.op0_kind() == OpKind::Register
            && insn.is_ip_rel_memory_operand()
        {
            let target = insn.ip_rel_memory_address();
            if target >= pe.image_base && target < pe.image_base + pe.image_size {
                let rva = (target - pe.image_base) as u32;
                reg_bases.insert(insn.op0_register(), rva);
            }
        }
    }
}

/// Extract an upper bound on switch entries from `cmp reg, imm` or `and reg, (2^k - 1)` in `insns`.
pub fn extract_switch_bound(insns: &[Instruction]) -> Option<u32> {
    let mut best: Option<u32> = None;
    for insn in insns {
        match insn.mnemonic() {
            Mnemonic::Cmp if insn.op_count() >= 2 => {
                if let Ok(imm) = insn.try_immediate(1) {
                    if imm > 0 && imm < 4096 {
                        best = Some((imm as u32) + 1);
                    }
                }
            }
            Mnemonic::And if insn.op_count() >= 2 => {
                if let Ok(imm) = insn.try_immediate(1) {
                    // Power-of-two mask (e.g. `and r11d, 0x7` -> 8 entries)
                    if imm > 0 && imm < 4096 && ((imm + 1) & imm) == 0 {
                        best = Some((imm as u32) + 1);
                    }
                }
            }
            _ => {}
        }
    }
    best
}

/// Attempt to recover a jump table for the indirect branch at the end of `block_insns`.
///
/// Handles:
/// 1. GCC/Clang signed 32-bit relative tables (`lea base, [rip+tbl]; movsxd reg, [base+idx*4]; add reg, base; jmp reg`),
///    including loop-preheader hoisted `lea` bases passed via `fn_rip_bases`.
/// 2. MSVC unsigned 32-bit RVA tables (`mov reg, [image_base + idx*4 + tbl_rva]; add reg, image_base; jmp reg`),
///    including 2-level byte-index compressed tables (`movzbl` + `movl`).
/// 3. Both `cmp reg, imm; ja default` (from current or predecessor block) and `and reg, (2^k - 1)` bounds.
pub fn try_recover_jump_table(
    pe: &PeImage,
    func: &FunctionSpanSet,
    block_insns: &[Instruction],
    fn_rip_bases: &BTreeMap<Register, u32>,
    pred_bound: Option<u32>,
) -> Option<ResolvedJumpTable> {
    let branch_insn = block_insns.last()?;
    let branch_va = branch_insn.ip();

    let window = &block_insns[block_insns.len().saturating_sub(14)..];
    let mut table_rva_candidates: Vec<u32> = Vec::new();
    let mut table_load_ip_map: BTreeMap<u32, u64> = BTreeMap::new();
    let mut saw_movsxd = false;
    let mut max_entries: u32 = extract_switch_bound(window)
        .or(pred_bound)
        .unwrap_or(256);

    let mut local_rip_bases: BTreeMap<Register, u32> = BTreeMap::new();
    collect_rip_rel_bases(pe, window, &mut local_rip_bases);

    for insn in window {
        if insn.mnemonic() == Mnemonic::Movsxd {
            saw_movsxd = true;
            // If `movsxd reg, [base + idx*4]`, look up `base` in local or function-wide hoisted `lea` map!
            if insn.memory_index_scale() == 4 {
                let base_reg = insn.memory_base();
                if let Some(&rva) = local_rip_bases.get(&base_reg).or_else(|| fn_rip_bases.get(&base_reg)) {
                    let disp = insn.memory_displacement64() as u32;
                    let cand = rva.wrapping_add(disp);
                    table_load_ip_map.insert(cand, insn.ip());
                    if !table_rva_candidates.contains(&cand) {
                        table_rva_candidates.push(cand);
                    }
                }
            }
        }
        if insn.is_ip_rel_memory_operand() {
            let target = insn.ip_rel_memory_address();
            if target >= pe.image_base && target < pe.image_base + pe.image_size {
                let rva = (target - pe.image_base) as u32;
                if !table_rva_candidates.contains(&rva) {
                    table_rva_candidates.push(rva);
                }
            }
        } else if insn.memory_index_scale() == 4 && insn.memory_displacement64() != 0 {
            let disp = insn.memory_displacement64() as u32;
            // MSVC `movl tbl_rva(image_base, idx, 4), reg` or `movl off(tbl_base, idx, 4), reg`
            let base_reg = insn.memory_base();
            if let Some(&base_rva) = local_rip_bases.get(&base_reg).or_else(|| fn_rip_bases.get(&base_reg)) {
                let cand = base_rva.wrapping_add(disp);
                if pe.rva_to_off(cand).is_some() {
                    table_load_ip_map.insert(cand, insn.ip());
                    if !table_rva_candidates.contains(&cand) {
                        table_rva_candidates.push(cand);
                    }
                }
            }
            if pe.rva_to_off(disp).is_some() {
                table_load_ip_map.insert(disp, insn.ip());
                if !table_rva_candidates.contains(&disp) {
                    table_rva_candidates.push(disp);
                }
            }
        }
    }

    // Clamp overly large bounds defensively
    if max_entries > 4096 {
        max_entries = 4096;
    }

    let validate_target = |rva: u32| -> bool {
        if !func.contains(rva) {
            return false;
        }
        let Some(end_rva) = func.span_end_for(rva) else {
            return false;
        };
        let Some(bytes) = pe.read_bytes_rva(rva, (end_rva - rva).min(15) as usize) else {
            return false;
        };
        let mut dec = Decoder::with_ip(64, bytes, pe.image_base + rva as u64, DecoderOptions::NONE);
        if !dec.can_decode() {
            return false;
        }
        let first = dec.decode();
        !first.is_invalid() && x86_lifter::supports_instruction(&first)
    };

    let imm_ranges = pe.immutable_va_ranges();
    let is_range_immutable = |start_va: u64, byte_len: u64| -> bool {
        let Some(end_va) = start_va.checked_add(byte_len) else { return false; };
        imm_ranges.iter().any(|&(lo, hi)| start_va >= lo && end_va <= hi)
    };

    for &table_rva in &table_rva_candidates {
        let table_va = pe.image_base + table_rva as u64;
        let table_load_ip = table_load_ip_map.get(&table_rva).copied();
        if saw_movsxd {
            let mut targets_set = BTreeSet::new();
            let mut entry_targets = Vec::new();
            for i in 0..max_entries {
                let Some(rel) = pe.read_i32_rva(table_rva.wrapping_add(i * 4)) else {
                    break;
                };
                let t = (table_rva as i64 + rel as i64) as u32;
                if validate_target(t) {
                    let t_va = pe.image_base + t as u64;
                    targets_set.insert(t_va);
                    entry_targets.push(t_va);
                } else {
                    break;
                }
            }
            if entry_targets.len() >= 2 {
                let table_is_immutable = is_range_immutable(table_va, (entry_targets.len() as u64) * 4);
                return Some(ResolvedJumpTable {
                    branch_va,
                    table_rva,
                    kind: JumpTableKind::GccMovsxd,
                    targets: targets_set.into_iter().collect(),
                    entry_targets,
                    table_load_ip,
                    table_is_immutable,
                });
            }
        }

        // Try MSVC unsigned 32-bit RVA table (entries relative to image_base)
        let mut targets_set = BTreeSet::new();
        let mut entry_targets = Vec::new();
        for i in 0..max_entries {
            let Some(val) = pe.read_u32_rva(table_rva.wrapping_add(i * 4)) else {
                break;
            };
            if validate_target(val) {
                let t_va = pe.image_base + val as u64;
                targets_set.insert(t_va);
                entry_targets.push(t_va);
            } else {
                break;
            }
        }
        if entry_targets.len() >= 2 {
            let table_is_immutable = is_range_immutable(table_va, (entry_targets.len() as u64) * 4);
            return Some(ResolvedJumpTable {
                branch_va,
                table_rva,
                kind: JumpTableKind::MsvcRva,
                targets: targets_set.into_iter().collect(),
                entry_targets,
                table_load_ip,
                table_is_immutable,
            });
        }
    }

    None
}

/// Lift a PE `FunctionSpanSet` into a `SuperBlock` using full CFG discovery + jump-table
/// recovery, returning both the lifted `SuperBlock` and per-site `jump_table_targets`.
pub fn lift_pe_function(
    pe: &PeImage,
    func: &FunctionSpanSet,
    has_volatile_metadata: bool,
) -> Result<LiftedFunction, String> {
    let mut leaders: BTreeSet<u32> = BTreeSet::new();
    let mut interior_bytes: BTreeSet<u32> = BTreeSet::new();
    let mut jt_leaders: BTreeSet<u32> = BTreeSet::new();
    let mut visited: BTreeSet<u32> = BTreeSet::new();
    let mut wl: VecDeque<u32> = VecDeque::new();
    let mut fn_rip_bases: BTreeMap<Register, u32> = BTreeMap::new();
    let mut pred_bounds: BTreeMap<u32, u32> = BTreeMap::new();
    let mut jump_table_targets: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut jump_table_index_info: BTreeMap<u64, JumpTableIndexInfo> = BTreeMap::new();
    let mut immutable_load_ips: BTreeSet<u64> = BTreeSet::new();
    let mut msvc_tables = 0usize;
    let mut gcc_tables = 0usize;

    leaders.insert(func.root_rva);
    wl.push_back(func.root_rva);

    while let Some(rva) = wl.pop_front() {
        if !visited.insert(rva) {
            continue;
        }
        let Some(end_rva) = func.span_end_for(rva) else {
            continue;
        };
        let Some(bytes) = pe.read_bytes_rva(rva, (end_rva - rva) as usize) else {
            continue;
        };
        let mut dec = Decoder::with_ip(64, bytes, pe.image_base + rva as u64, DecoderOptions::NONE);
        let mut block_insns = Vec::new();
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.is_invalid() {
                break;
            }
            if insn.mnemonic() == Mnemonic::Hlt {
                break;
            }
            let insn_rva = (insn.ip() - pe.image_base) as u32;
            for off in 1..insn.len() as u32 {
                interior_bytes.insert(insn_rva + off);
            }
            block_insns.push(insn);
            let fc = insn.flow_control();
            let next_rva = (insn.next_ip() - pe.image_base) as u32;

            match fc {
                FlowControl::ConditionalBranch => {
                    collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                    if let Some(bound) = extract_switch_bound(&block_insns) {
                        if func.contains(next_rva) {
                            pred_bounds.insert(next_rva, bound);
                        }
                    }
                    let t = (insn.near_branch_target().wrapping_sub(pe.image_base)) as u32;
                    if func.contains(t) {
                        leaders.insert(t);
                        wl.push_back(t);
                    }
                    if func.contains(next_rva) {
                        leaders.insert(next_rva);
                        wl.push_back(next_rva);
                    }
                    break;
                }
                FlowControl::UnconditionalBranch => {
                    collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                    let t = (insn.near_branch_target().wrapping_sub(pe.image_base)) as u32;
                    if func.contains(t) {
                        leaders.insert(t);
                        wl.push_back(t);
                    }
                    break;
                }
                FlowControl::IndirectBranch => {
                    collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                    if !(insn.op0_kind() == OpKind::Memory && insn.memory_base() == Register::RIP) {
                        let pbound = pred_bounds.get(&rva).copied();
                        if let Some(jt) =
                            try_recover_jump_table(pe, func, &block_insns, &fn_rip_bases, pbound)
                        {
                            match jt.kind {
                                JumpTableKind::MsvcRva => msvc_tables += 1,
                                JumpTableKind::GccMovsxd => gcc_tables += 1,
                            }
                            let mut valid_targets = Vec::new();
                            for t_va in jt.targets {
                                let t_rva = (t_va - pe.image_base) as u32;
                                if !interior_bytes.contains(&t_rva) {
                                    jt_leaders.insert(t_rva);
                                    leaders.insert(t_rva);
                                    wl.push_back(t_rva);
                                    valid_targets.push(t_va);
                                }
                            }
                            if !valid_targets.is_empty() {
                                jump_table_targets.insert(jt.branch_va, valid_targets);
                                if jt.table_is_immutable {
                                    if let Some(load_ip) = jt.table_load_ip {
                                        immutable_load_ips.insert(load_ip);
                                    }
                                    jump_table_index_info.insert(
                                        jt.branch_va,
                                        JumpTableIndexInfo {
                                            table_va: pe.image_base + jt.table_rva as u64,
                                            image_base: pe.image_base,
                                            kind: jt.kind,
                                            entry_targets: jt.entry_targets,
                                        },
                                    );
                                }
                            }
                        }
                    }
                    break;
                }
                FlowControl::Return | FlowControl::Exception | FlowControl::Interrupt => {
                    collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                    break;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                    if func.contains(next_rva) {
                        leaders.insert(next_rva);
                        wl.push_back(next_rva);
                    }
                    break;
                }
                FlowControl::Next | FlowControl::XbeginXabortXend => {
                    if x86_lifter::ends_block(&insn) {
                        collect_rip_rel_bases(pe, &block_insns, &mut fn_rip_bases);
                        if func.contains(next_rva) {
                            leaders.insert(next_rva);
                            wl.push_back(next_rva);
                        }
                        break;
                    }
                }
            }
        }
    }

    // Prune any speculative jump-table leader that landed mid-instruction
    leaders.retain(|rva| !(jt_leaders.contains(rva) && interior_bytes.contains(rva)));
    for targets in jump_table_targets.values_mut() {
        targets.retain(|&va| {
            let rva = (va - pe.image_base) as u32;
            leaders.contains(&rva)
        });
    }
    jump_table_targets.retain(|_, v| !v.is_empty());
    // Retain dense index-table metadata only when EVERY ordered entry survived leader pruning.
    jump_table_index_info.retain(|_, info| {
        info.entry_targets.len() >= 2
            && info.entry_targets.iter().all(|&va| {
                let rva = (va - pe.image_base) as u32;
                leaders.contains(&rva)
            })
    });

    let leader_vec: Vec<u32> = leaders.iter().copied().collect();
    let mut storage: Vec<Vec<Instruction>> = Vec::with_capacity(leader_vec.len());
    for (idx, &start_rva) in leader_vec.iter().enumerate() {
        let Some(span_end) = func.span_end_for(start_rva) else {
            continue;
        };
        let next_leader = leader_vec
            .get(idx + 1)
            .copied()
            .filter(|&nl| nl > start_rva && nl < span_end)
            .unwrap_or(span_end);
        let Some(bytes) = pe.read_bytes_rva(start_rva, (next_leader - start_rva) as usize) else {
            continue;
        };
        let mut dec = Decoder::with_ip(64, bytes, pe.image_base + start_rva as u64, DecoderOptions::NONE);
        let mut insns = Vec::new();
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.is_invalid() || insn.mnemonic() == Mnemonic::Hlt {
                break;
            }
            insns.push(insn);
            let fc = insn.flow_control();
            if !matches!(fc, FlowControl::Next | FlowControl::XbeginXabortXend)
                || x86_lifter::ends_block(&insn)
            {
                break;
            }
        }
        if !insns.is_empty() {
            storage.push(insns);
        }
    }

    if storage.is_empty() {
        return Err("empty block list".into());
    }

    let mut call_cont_ips: BTreeSet<u64> = BTreeSet::new();
    for insns in &storage {
        if let Some(last) = insns.last() {
            if matches!(last.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                call_cont_ips.insert(last.next_ip());
            }
        }
    }

    let decoded_blocks: Vec<DecodedBlock<'_>> = storage
        .iter()
        .enumerate()
        .map(|(i, insns)| {
            let entry = if i == 0 {
                BlockEntry::Primary
            } else if call_cont_ips.contains(&insns[0].ip()) {
                BlockEntry::Alternate
            } else {
                BlockEntry::Internal
            };
            DecodedBlock::new(insns.as_slice(), entry)
        })
        .collect();

    let lift_opts = LiftOptions {
        memory_order: if has_volatile_metadata {
            MemoryOrder::Relaxed
        } else {
            MemoryOrder::AcqRel
        },
        relax_stack_memory: true,
        processor_id: 0,
        precise_faults: true,
        reproduce_imul_parity: false,
        deliver_pending_x87_exceptions: false,
        strict_simd_alignment: false,
        interrupt_polling: false,
        software_interrupt_abi: SoftwareInterruptAbi::Windows,
        x87_precision_guard: Some(false),
        x87_fast_stack: true,
        x87_fast_stack_ext80: false,
        hardware_apflg: false,
    };

    let x86_insns: usize = storage.iter().map(Vec::len).sum();
    let sb = lift(GuestMode::X86_64, lift_opts, &decoded_blocks).map_err(|e| format!("{e:?}"))?;
    Ok(LiftedFunction {
        sb,
        jump_table_targets,
        jump_table_index_info,
        immutable_load_ips,
        msvc_tables,
        gcc_tables,
        x86_insns,
    })
}
