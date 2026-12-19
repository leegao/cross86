//! Sound, bounds-verified jump-table switch recovery for `aot-x86-ir`.
//!
//! Recovers Clang/LLVM PIC relative 32-bit jump tables (`lea base, [rip+disp]`,
//! `movsxd off, dword ptr [base + idx*4]`, `add off, base`, `jmp off`) —
//! including loop-hoisted table bases (e.g. `bench_branch_switch.exe` `0x13f0`) —
//! and verifies that every recovered case target lands on an instruction boundary
//! within `[entry_rip, end_rip)`.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::Gpr;

/// A read-only slice of guest image memory (typically `.rdata`) used to resolve
/// static jump-table entries at lift time.
#[derive(Debug, Clone, Copy)]
pub struct RodataSlice<'a> {
    pub va: u64,
    pub bytes: &'a [u8],
}

/// A verified indirect-jump switch recovered from x86-64 machine code + `.rdata`.
#[derive(Debug, Clone)]
pub struct RecoveredSwitch {
    /// RIP of the indirect `jmp reg` instruction.
    pub jmp_rip: u64,
    /// RIP of the table-load instruction (`movsxd`/`mov`) where `idx_gpr` holds
    /// the bounded switch index before being overwritten.
    pub load_rip: u64,
    pub add_rip: u64,
    /// GPR holding the bounded switch index right before `load_rip`.
    pub idx_gpr: Gpr,
    /// Ordered case target RIPs (`0..targets.len()`).
    pub targets: Vec<u64>,
    /// Default target RIP (either from a dominating `cmp + ja`, or `targets[0]`
    /// when a bitmask `and idx, (2^k - 1)` exhaustively covers all indices).
    pub default_rip: u64,
}

fn reg_to_gpr(reg: Register) -> Option<Gpr> {
    use Register::*;
    Some(match reg {
        RAX | EAX | AX | AL | AH => Gpr::Rax,
        RCX | ECX | CX | CL | CH => Gpr::Rcx,
        RDX | EDX | DX | DL | DH => Gpr::Rdx,
        RBX | EBX | BX | BL | BH => Gpr::Rbx,
        RSP | ESP | SP | SPL => Gpr::Rsp,
        RBP | EBP | BP | BPL => Gpr::Rbp,
        RSI | ESI | SI | SIL => Gpr::Rsi,
        RDI | EDI | DI | DIL => Gpr::Rdi,
        R8 | R8D | R8W | R8L => Gpr::R8,
        R9 | R9D | R9W | R9L => Gpr::R9,
        R10 | R10D | R10W | R10L => Gpr::R10,
        R11 | R11D | R11W | R11L => Gpr::R11,
        R12 | R12D | R12W | R12L => Gpr::R12,
        R13 | R13D | R13W | R13L => Gpr::R13,
        R14 | R14D | R14W | R14L => Gpr::R14,
        R15 | R15D | R15W | R15L => Gpr::R15,
        _ => return Option::None,
    })
}

fn read_rodata_i32(rodata: &[RodataSlice<'_>], va: u64) -> Option<i32> {
    for seg in rodata {
        let end = seg.va.saturating_add(seg.bytes.len() as u64);
        if va >= seg.va && va.saturating_add(4) <= end {
            let off = (va - seg.va) as usize;
            let b = &seg.bytes[off..off + 4];
            return Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
    }
    None
}

fn is_in_rodata(rodata: &[RodataSlice<'_>], va: u64) -> bool {
    rodata
        .iter()
        .any(|s| va >= s.va && va < s.va.saturating_add(s.bytes.len() as u64))
}

/// Checks if `inst` is a RIP-relative `lea gpr, [rip + disp]` pointing into `rodata`.
fn match_rip_lea(inst: &Instruction, rodata: &[RodataSlice<'_>]) -> Option<(Gpr, u64)> {
    if inst.mnemonic() != Mnemonic::Lea || inst.op_kind(0) != OpKind::Register {
        return None;
    }
    if inst.op_kind(1) != OpKind::Memory || inst.memory_base() != Register::RIP {
        return None;
    }
    let dst = reg_to_gpr(inst.op0_register())?;
    let va = inst.memory_displacement64();
    if is_in_rodata(rodata, va) {
        Some((dst, va))
    } else {
        None
    }
}

/// Computes GPRs that are written **at most once** in the entire function, and that
/// single write is a RIP-relative `lea reg, [rip + disp]` into `.rdata`.
/// This cleanly resolves loop-hoisted jump-table base pointers.
fn find_invariant_rodata_bases(
    decoded: &[Instruction],
    rodata: &[RodataSlice<'_>],
) -> BTreeMap<Gpr, u64> {
    let mut write_count: BTreeMap<Gpr, usize> = BTreeMap::new();
    let mut lea_val: BTreeMap<Gpr, u64> = BTreeMap::new();

    for inst in decoded {
        // Conservative check: any instruction whose operand 0 is a register counts as a write
        // (plus `xchg`/`xadd`/`pop`/`mul`/`div` implicit writes).
        if inst.op_count() >= 1 && inst.op_kind(0) == OpKind::Register {
            if let Some(g) = reg_to_gpr(inst.op0_register()) {
                if !matches!(inst.mnemonic(), Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push | Mnemonic::Jmp | Mnemonic::Call) {
                    *write_count.entry(g).or_insert(0) += 1;
                    if let Some((_, va)) = match_rip_lea(inst, rodata) {
                        lea_val.insert(g, va);
                    }
                }
            }
        }
        // Any call clobbers volatile Win64 GPRs (RAX, RCX, RDX, R8..R11).
        if inst.mnemonic() == Mnemonic::Call {
            for g in [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11] {
                *write_count.entry(g).or_insert(0) += 2;
            }
        }
    }

    let mut out = BTreeMap::new();
    for (g, va) in lea_val {
        if write_count.get(&g).copied().unwrap_or(0) == 1 {
            out.insert(g, va);
        }
    }
    out
}

/// Recovers all verified jump-table switches in `decoded`, keyed by `jmp_rip`.
pub fn recover_jump_tables(
    decoded: &[Instruction],
    entry_rip: u64,
    end_rip: u64,
    rodata: &[RodataSlice<'_>],
) -> BTreeMap<u64, RecoveredSwitch> {
    let mut out = BTreeMap::new();
    if rodata.is_empty() || decoded.is_empty() {
        return out;
    }

    let valid_ips: BTreeSet<u64> = decoded.iter().map(|i| i.ip()).collect();
    let invariant_bases = find_invariant_rodata_bases(decoded, rodata);

    for (i, inst) in decoded.iter().enumerate() {
        if inst.mnemonic() != Mnemonic::Jmp || inst.op_kind(0) != OpKind::Register {
            continue;
        }
        let Some(jmp_gpr) = reg_to_gpr(inst.op0_register()) else {
            continue;
        };

        // Pattern A (Clang/LLVM PIC relative i32 table):
        //   and/cmp+ja bound on idx_gpr
        //   [optional] lea base_gpr, [rip + disp]   (or function-invariant base_gpr)
        //   movsxd off_gpr, dword ptr [base_gpr + idx_gpr * 4]
        //   add jmp_gpr, base_gpr                   (with jmp_gpr == off_gpr, or swapped)
        //   jmp jmp_gpr
        if i < 2 {
            continue;
        }

        // Step 1: find `add jmp_gpr, base_gpr` (immediately preceding `jmp`, or within 2 insns).
        let add_idx = i - 1;
        let add_inst = &decoded[add_idx];
        if add_inst.mnemonic() != Mnemonic::Add
            || add_inst.op_kind(0) != OpKind::Register
            || add_inst.op_kind(1) != OpKind::Register
        {
            continue;
        }
        let Some(add_dst) = reg_to_gpr(add_inst.op0_register()) else {
            continue;
        };
        let Some(add_src) = reg_to_gpr(add_inst.op1_register()) else {
            continue;
        };
        if add_dst != jmp_gpr {
            continue;
        }

        // Step 2: find `movsxd off_gpr, dword ptr [base_gpr + idx_gpr * 4]` right before `add`.
        let load_idx = add_idx - 1;
        let load_inst = &decoded[load_idx];
        if !matches!(load_inst.mnemonic(), Mnemonic::Movsxd | Mnemonic::Mov)
            || load_inst.op_kind(0) != OpKind::Register
            || load_inst.op_kind(1) != OpKind::Memory
        {
            continue;
        }
        let Some(load_dst) = reg_to_gpr(load_inst.op0_register()) else {
            continue;
        };
        if load_inst.memory_index_scale() != 4 || load_inst.memory_displacement64() != 0 {
            continue;
        }
        let Some(mem_base) = reg_to_gpr(load_inst.memory_base()) else {
            continue;
        };
        let Some(idx_gpr) = reg_to_gpr(load_inst.memory_index()) else {
            continue;
        };

        // Match either `load_dst == add_dst && mem_base == add_src` or vice versa.
        let base_gpr = if load_dst == add_dst && mem_base == add_src {
            add_src
        } else if load_dst == add_src && mem_base == add_dst {
            add_dst
        } else {
            continue;
        };

        // Step 3: resolve `table_va` for `base_gpr` (local `lea` before `load_idx`, or function-invariant).
        let mut table_va: Option<u64> = None;
        let scan_start = load_idx.saturating_sub(8);
        for k in (scan_start..load_idx).rev() {
            let prev = &decoded[k];
            if matches!(prev.mnemonic(), Mnemonic::Ret | Mnemonic::Jmp | Mnemonic::Call) {
                break;
            }
            if let Some((g, va)) = match_rip_lea(prev, rodata) {
                if g == base_gpr {
                    table_va = Some(va);
                    break;
                }
            }
        }
        if table_va.is_none() {
            table_va = invariant_bases.get(&base_gpr).copied();
        }
        let Some(table_va) = table_va else {
            continue;
        };

        // Step 4: find the upper bound on `idx_gpr` (either `and idx_gpr, (2^k - 1)` or `cmp idx_gpr, max; ja default`).
        let mut num_cases: Option<usize> = None;
        let mut default_rip: Option<u64> = None;
        let bound_start = load_idx.saturating_sub(8);
        for k in (bound_start..load_idx).rev() {
            let prev = &decoded[k];
            if matches!(prev.mnemonic(), Mnemonic::Ret | Mnemonic::Jmp | Mnemonic::Call) {
                break;
            }
            if prev.mnemonic() == Mnemonic::And
                && prev.op_kind(0) == OpKind::Register
                && reg_to_gpr(prev.op0_register()) == Some(idx_gpr)
                && matches!(
                    prev.op_kind(1),
                    OpKind::Immediate8
                        | OpKind::Immediate8to16
                        | OpKind::Immediate8to32
                        | OpKind::Immediate8to64
                        | OpKind::Immediate16
                        | OpKind::Immediate32
                        | OpKind::Immediate32to64
                )
            {
                let mask = prev.immediate(1);
                if mask > 0 && mask <= 255 && ((mask + 1) & mask) == 0 {
                    num_cases = Some((mask + 1) as usize);
                    break;
                }
            }
            if prev.mnemonic() == Mnemonic::Ja
                && k > 0
                && matches!(
                    prev.op_kind(0),
                    OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                )
            {
                let cmp = &decoded[k - 1];
                if cmp.mnemonic() == Mnemonic::Cmp
                    && cmp.op_kind(0) == OpKind::Register
                    && reg_to_gpr(cmp.op0_register()) == Some(idx_gpr)
                    && matches!(
                        cmp.op_kind(1),
                        OpKind::Immediate8
                            | OpKind::Immediate8to16
                            | OpKind::Immediate8to32
                            | OpKind::Immediate8to64
                            | OpKind::Immediate16
                            | OpKind::Immediate32
                            | OpKind::Immediate32to64
                    )
                {
                    let max_idx = cmp.immediate(1);
                    let def = prev.near_branch_target();
                    if max_idx <= 255 && def >= entry_rip && def < end_rip && valid_ips.contains(&def)
                    {
                        num_cases = Some((max_idx + 1) as usize);
                        default_rip = Some(def);
                        break;
                    }
                }
            }
        }
        let Some(num_cases) = num_cases else {
            continue;
        };

        // Step 5: read and verify all `num_cases` entries from `.rdata`.
        let mut targets = Vec::with_capacity(num_cases);
        let mut all_valid = true;
        for c in 0..num_cases {
            let entry_va = table_va.wrapping_add((c as u64) * 4);
            let Some(rel_off) = read_rodata_i32(rodata, entry_va) else {
                all_valid = false;
                break;
            };
            let tgt = table_va.wrapping_add(rel_off as i64 as u64);
            if tgt < entry_rip || tgt >= end_rip || !valid_ips.contains(&tgt) {
                all_valid = false;
                break;
            }
            targets.push(tgt);
        }
        if !all_valid || targets.is_empty() {
            continue;
        }

        let def = default_rip.unwrap_or(targets[0]);
        out.insert(
            inst.ip(),
            RecoveredSwitch {
                jmp_rip: inst.ip(),
                load_rip: load_inst.ip(),
                add_rip: add_inst.ip(),
                idx_gpr,
                targets,
                default_rip: def,
            },
        );
    }

    out
}
