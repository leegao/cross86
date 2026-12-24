//! Sound jump-table switch & computed-goto recovery for `aot-x86-ir`.
//!
//! Recovers:
//! - **Pattern A (GCC/Clang PIC relative i32 table):**
//!   `lea base, [rip+disp]` (local or loop-hoisted callee-saved),
//!   `movsxd/mov off, dword ptr [base + idx*4 (+ disp)]`,
//!   `add jmp_reg, base`, `jmp jmp_reg`
//! - **Pattern B (MSVC unsigned 32-bit RVA table):**
//!   `lea image_base, [rip+disp]`,
//!   `mov off, dword ptr [image_base + idx*4 + table_rva]`,
//!   `add jmp_reg, image_base`, `jmp jmp_reg`
//! - **Pattern C (64-bit absolute pointer table / computed-goto dispatch):**
//!   `jmp qword ptr [base + idx*8 (+ disp)]` or
//!   `mov jmp_reg, qword ptr [base + idx*8 (+ disp)]; jmp jmp_reg`
//!
//! Soundness guarantee:
//! - Every recovered case target is verified to land on an instruction boundary
//!   within `[entry_rip, end_rip)` and to be backed by immutable `.rdata`.
//! - When a dominating bound (`cmp + ja/jae` or `and idx, 2^k - 1`) is proven,
//!   `default_rip` is `Some(def)` and the table load/add can be elided.
//! - When no local bound is found (e.g., computed-goto bytecode interpreters like
//!   Godot's GDScript VM `0x2fb530`), contiguous valid `.rdata` entries are
//!   recovered with `default_rip: None`, and `lift.rs` emits a synthetic
//!   `TailJump(runtime_target)` default block so out-of-range indices execute
//!   the exact original indirect jump.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::Gpr;

/// Maximum number of switch cases scanned from `.rdata`.
const MAX_SWITCH_CASES: usize = 4096;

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
    /// RIP of the indirect `jmp reg` / `jmp [mem]` instruction.
    pub jmp_rip: u64,
    /// RIP of the instruction where `idx_gpr` holds the switch index before being
    /// overwritten (either the table-load instruction or `jmp_rip` for memory-indirect jumps).
    pub load_rip: u64,
    /// Optional RIP of the `add jmp_reg, base_reg` instruction (for relative/RVA tables).
    pub add_rip: Option<u64>,
    /// GPR holding the switch index right before `load_rip`.
    pub idx_gpr: Gpr,
    /// Ordered case target RIPs (`0..targets.len()`).
    pub targets: Vec<u64>,
    /// Proven in-function default target RIP (`Some(def)` when `cmp + ja/jae` or
    /// exhaustive `and` mask was proven; `None` when contiguous `.rdata` scanning
    /// was used and the lifter must emit a sound `TailJump` fallback block).
    pub default_rip: Option<u64>,
    /// True iff `load_rip` (when `!= jmp_rip`) and `add_rip` may be safely elided.
    /// Always `false` when `default_rip.is_none()` so the runtime target remains live
    /// for the sound `TailJump` fallback block.
    pub elide_load_and_add: bool,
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

fn read_rodata_u32(rodata: &[RodataSlice<'_>], va: u64) -> Option<u32> {
    read_rodata_i32(rodata, va).map(|v| v as u32)
}

fn read_rodata_u64(rodata: &[RodataSlice<'_>], va: u64) -> Option<u64> {
    for seg in rodata {
        let end = seg.va.saturating_add(seg.bytes.len() as u64);
        if va >= seg.va && va.saturating_add(8) <= end {
            let off = (va - seg.va) as usize;
            let b = &seg.bytes[off..off + 8];
            return Some(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]));
        }
    }
    None
}

fn is_in_rodata(rodata: &[RodataSlice<'_>], va: u64) -> bool {
    rodata
        .iter()
        .any(|s| va >= s.va && va < s.va.saturating_add(s.bytes.len() as u64))
}

fn is_imm_op(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate32to64
    )
}

fn is_near_branch_op(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
    )
}

/// Checks if `inst` is a RIP-relative `lea gpr, [rip + disp]`.
/// Allows any target VA (including PE `image_base` for MSVC RVA jump tables, not just `.rdata`).
fn match_any_rip_lea(inst: &Instruction) -> Option<(Gpr, u64)> {
    if inst.mnemonic() != Mnemonic::Lea || inst.op_kind(0) != OpKind::Register {
        return None;
    }
    if inst.op_kind(1) != OpKind::Memory || inst.memory_base() != Register::RIP {
        return None;
    }
    let dst = reg_to_gpr(inst.op0_register())?;
    Some((dst, inst.memory_displacement64()))
}

/// Returns true if `inst` may overwrite `gpr`.
fn inst_writes_gpr(inst: &Instruction, gpr: Gpr) -> bool {
    if inst.mnemonic() == Mnemonic::Call {
        return matches!(
            gpr,
            Gpr::Rax | Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::R10 | Gpr::R11
        );
    }
    if inst.op_count() >= 1 && inst.op_kind(0) == OpKind::Register {
        if reg_to_gpr(inst.op0_register()) == Some(gpr) {
            return !matches!(
                inst.mnemonic(),
                Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push | Mnemonic::Jmp | Mnemonic::Call
            );
        }
    }
    if matches!(inst.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd)
        && inst.op_count() >= 2
        && inst.op_kind(1) == OpKind::Register
        && reg_to_gpr(inst.op1_register()) == Some(gpr)
    {
        return true;
    }
    false
}

/// Returns true if `inst` reads `gpr` (as a register operand or memory base/index).
fn inst_reads_gpr(inst: &Instruction, gpr: Gpr) -> bool {
    for op_i in 0..inst.op_count() {
        match inst.op_kind(op_i) {
            OpKind::Register => {
                // Operand 0 of pure writes (`mov`, `lea`, `pop`, `movzx`, `movsx`, `movsxd`) is not read.
                if op_i == 0
                    && matches!(
                        inst.mnemonic(),
                        Mnemonic::Mov
                            | Mnemonic::Lea
                            | Mnemonic::Pop
                            | Mnemonic::Movzx
                            | Mnemonic::Movsx
                            | Mnemonic::Movsxd
                    )
                {
                    continue;
                }
                if reg_to_gpr(inst.op_register(op_i)) == Some(gpr) {
                    return true;
                }
            }
            OpKind::Memory => {
                if reg_to_gpr(inst.memory_base()) == Some(gpr)
                    || reg_to_gpr(inst.memory_index()) == Some(gpr)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns true if `decoded[idx]` is a callee-saved epilogue restore (`pop g` or
/// `mov g, [rsp/rbp + disp]`) that is never read before the next `ret` or tail `jmp`.
///
/// Unknown #192: Previously `find_invariant_rodata_bases` counted `pop %r13` in
/// function epilogues as a second write to `%r13`, disqualifying EVERY loop-hoisted
/// callee-saved jump-table base in GCC/Clang/MSVC binaries (e.g. `__mingw_pformat`
/// and Godot's GDScript VM `0x2fb530`).
fn is_epilogue_restore(decoded: &[Instruction], idx: usize, g: Gpr) -> bool {
    let inst = &decoded[idx];
    let is_restore_op = match inst.mnemonic() {
        Mnemonic::Pop => true,
        Mnemonic::Mov if inst.op_kind(1) == OpKind::Memory => {
            matches!(reg_to_gpr(inst.memory_base()), Some(Gpr::Rsp | Gpr::Rbp))
        }
        _ => false,
    };
    if !is_restore_op {
        return false;
    }
    // Scan forward up to 16 instructions: if we hit `Ret` or unconditional `Jmp`
    // without any read of `g` (or control-flow call), this is purely an epilogue restore.
    let end = (idx + 17).min(decoded.len());
    for next in &decoded[idx + 1..end] {
        let m = next.mnemonic();
        if m == Mnemonic::Ret {
            return true;
        }
        if m == Mnemonic::Jmp {
            // Tail jump in epilogue (only if it doesn't jump via `g`).
            return !inst_reads_gpr(next, g);
        }
        if m == Mnemonic::Call || inst_reads_gpr(next, g) {
            return false;
        }
        // Only allow straight-line epilogue cleanup ops (`pop`, `add rsp`, `lea rsp`, `mov`, `nop`).
        if !matches!(
            m,
            Mnemonic::Pop
                | Mnemonic::Add
                | Mnemonic::Lea
                | Mnemonic::Mov
                | Mnemonic::Movaps
                | Mnemonic::Movups
                | Mnemonic::Movdqa
                | Mnemonic::Movdqu
                | Mnemonic::Nop
        ) {
            return false;
        }
    }
    false
}

/// Computes GPRs whose every non-epilogue write in the function is a RIP-relative
/// `lea reg, [rip + disp]` loading the exact same VA.
/// This cleanly resolves loop-hoisted jump-table base pointers and PE image bases.
fn find_invariant_rip_bases(decoded: &[Instruction]) -> BTreeMap<Gpr, u64> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BaseState {
        Lea(u64),
        Clobbered,
    }
    let mut state: BTreeMap<Gpr, BaseState> = BTreeMap::new();

    for (idx, inst) in decoded.iter().enumerate() {
        if inst.mnemonic() == Mnemonic::Call {
            for g in [
                Gpr::Rax,
                Gpr::Rcx,
                Gpr::Rdx,
                Gpr::R8,
                Gpr::R9,
                Gpr::R10,
                Gpr::R11,
            ] {
                state.insert(g, BaseState::Clobbered);
            }
            continue;
        }
        if inst.op_count() >= 1 && inst.op_kind(0) == OpKind::Register {
            if let Some(g) = reg_to_gpr(inst.op0_register()) {
                if matches!(
                    inst.mnemonic(),
                    Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push | Mnemonic::Jmp
                ) {
                    continue;
                }
                if is_epilogue_restore(decoded, idx, g) {
                    continue;
                }
                if let Some((_, va)) = match_any_rip_lea(inst) {
                    match state.get(&g).copied() {
                        None => {
                            state.insert(g, BaseState::Lea(va));
                        }
                        Some(BaseState::Lea(prev)) if prev == va => {}
                        _ => {
                            state.insert(g, BaseState::Clobbered);
                        }
                    }
                } else {
                    state.insert(g, BaseState::Clobbered);
                }
            }
        }
        if matches!(inst.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd)
            && inst.op_count() >= 2
            && inst.op_kind(1) == OpKind::Register
        {
            if let Some(g) = reg_to_gpr(inst.op1_register()) {
                state.insert(g, BaseState::Clobbered);
            }
        }
    }

    let mut out = BTreeMap::new();
    for (g, st) in state {
        if let BaseState::Lea(va) = st {
            out.insert(g, va);
        }
    }
    out
}

/// Collects all direct branch targets in `[entry_rip, end_rip)` so we can ensure
/// `load_idx..=jmp_idx` stays within a single basic block.
fn collect_branch_targets(decoded: &[Instruction], entry_rip: u64, end_rip: u64) -> BTreeSet<u64> {
    let mut tgts = BTreeSet::new();
    for inst in decoded {
        if inst.op_count() >= 1 && is_near_branch_op(inst.op_kind(0)) {
            let t = inst.near_branch_target();
            if t >= entry_rip && t < end_rip {
                tgts.insert(t);
            }
        }
    }
    tgts
}

fn is_control_flow(m: Mnemonic) -> bool {
    matches!(
        m,
        Mnemonic::Ret
            | Mnemonic::Jmp
            | Mnemonic::Call
            | Mnemonic::Ja
            | Mnemonic::Jae
            | Mnemonic::Jb
            | Mnemonic::Jbe
            | Mnemonic::Je
            | Mnemonic::Jne
            | Mnemonic::Jg
            | Mnemonic::Jge
            | Mnemonic::Jl
            | Mnemonic::Jle
            | Mnemonic::Js
            | Mnemonic::Jns
            | Mnemonic::Jo
            | Mnemonic::Jno
            | Mnemonic::Jp
            | Mnemonic::Jnp
    )
}

/// Resolves `base_va` for `base_gpr` by scanning locally backward before `load_idx`
/// and falling back to `invariant_bases`.
fn resolve_base_va(
    decoded: &[Instruction],
    load_idx: usize,
    base_gpr: Gpr,
    invariant_bases: &BTreeMap<Gpr, u64>,
) -> Option<u64> {
    let scan_start = load_idx.saturating_sub(16);
    for k in (scan_start..load_idx).rev() {
        let prev = &decoded[k];
        if matches!(prev.mnemonic(), Mnemonic::Ret | Mnemonic::Jmp | Mnemonic::Call) {
            break;
        }
        if let Some((g, va)) = match_any_rip_lea(prev) {
            if g == base_gpr {
                return Some(va);
            }
        }
        if inst_writes_gpr(prev, base_gpr) {
            // Locally overwritten by something other than a RIP-relative LEA.
            return None;
        }
    }
    invariant_bases.get(&base_gpr).copied()
}

/// Searches backward from `load_idx` for a dominating switch bound on `idx_gpr`
/// (tracking simple `mov`/`movzx`/`movsxd` copies of `idx_gpr`).
/// Returns `Some((num_cases, optional_default_rip))` if a bound is proven.
fn find_switch_bound(
    decoded: &[Instruction],
    load_idx: usize,
    mut idx_gpr: Gpr,
    entry_rip: u64,
    end_rip: u64,
    valid_ips: &BTreeSet<u64>,
) -> Option<(usize, Option<u64>)> {
    let bound_start = load_idx.saturating_sub(32);
    for k in (bound_start..load_idx).rev() {
        let prev = &decoded[k];
        let m = prev.mnemonic();
        if matches!(m, Mnemonic::Ret | Mnemonic::Jmp | Mnemonic::Call) {
            break;
        }
        // `and idx_gpr, (2^k - 1)` exhaustively bounds all indices.
        if m == Mnemonic::And
            && prev.op_kind(0) == OpKind::Register
            && reg_to_gpr(prev.op0_register()) == Some(idx_gpr)
            && is_imm_op(prev.op_kind(1))
        {
            let mask = prev.immediate(1);
            if mask > 0 && mask < MAX_SWITCH_CASES as u64 && ((mask + 1) & mask) == 0 {
                return Some(((mask + 1) as usize, None));
            }
        }
        // `cmp idx_gpr, imm; ja/jae default`
        if matches!(m, Mnemonic::Ja | Mnemonic::Jae)
            && k > 0
            && is_near_branch_op(prev.op_kind(0))
        {
            let cmp = &decoded[k - 1];
            if cmp.mnemonic() == Mnemonic::Cmp
                && cmp.op_kind(0) == OpKind::Register
                && reg_to_gpr(cmp.op0_register()) == Some(idx_gpr)
                && is_imm_op(cmp.op_kind(1))
            {
                let imm = cmp.immediate(1);
                let num_cases = if m == Mnemonic::Ja {
                    imm.saturating_add(1)
                } else {
                    imm
                };
                let def = prev.near_branch_target();
                if num_cases >= 2
                    && num_cases <= MAX_SWITCH_CASES as u64
                    && def >= entry_rip
                    && def < end_rip
                    && valid_ips.contains(&def)
                {
                    return Some((num_cases as usize, Some(def)));
                }
            }
        }
        // Track simple register copies / zero-extensions of `idx_gpr` (e.g. `movzbl %dl, %edx`
        // or `mov eax, ecx` between `ja` and `movsxd`).
        if matches!(m, Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsxd | Mnemonic::Movsx)
            && prev.op_kind(0) == OpKind::Register
            && prev.op_kind(1) == OpKind::Register
            && reg_to_gpr(prev.op0_register()) == Some(idx_gpr)
        {
            if let Some(src) = reg_to_gpr(prev.op1_register()) {
                idx_gpr = src;
                continue;
            }
        }
        // Stop if `idx_gpr` is overwritten by an unrelated arithmetic/load instruction.
        if inst_writes_gpr(prev, idx_gpr) {
            break;
        }
    }
    None
}

enum TableEncoding {
    /// Signed 32-bit offsets relative to `base_va` (GCC/Clang PIC `movsxd`).
    SignedRel32 { base_va: u64, table_va: u64 },
    /// Unsigned 32-bit RVAs relative to `base_va` (MSVC `mov eax, [image_base + idx*4 + table_rva]`).
    UnsignedRva32 { base_va: u64, table_va: u64 },
    /// Absolute 64-bit code pointers in `.rdata` (`scale == 8`).
    AbsPtr64 { table_va: u64 },
}

fn read_table_targets(
    rodata: &[RodataSlice<'_>],
    enc: &TableEncoding,
    proven_count: Option<usize>,
    entry_rip: u64,
    end_rip: u64,
    valid_ips: &BTreeSet<u64>,
) -> Option<Vec<u64>> {
    let limit = proven_count.unwrap_or(MAX_SWITCH_CASES);
    let mut targets = Vec::with_capacity(limit.min(64));

    for c in 0..limit {
        let tgt = match *enc {
            TableEncoding::SignedRel32 { base_va, table_va } => {
                let Some(rel) = read_rodata_i32(rodata, table_va.wrapping_add((c as u64) * 4))
                else {
                    break;
                };
                base_va.wrapping_add(rel as i64 as u64)
            }
            TableEncoding::UnsignedRva32 { base_va, table_va } => {
                let Some(rva) = read_rodata_u32(rodata, table_va.wrapping_add((c as u64) * 4))
                else {
                    break;
                };
                base_va.wrapping_add(rva as u64)
            }
            TableEncoding::AbsPtr64 { table_va } => {
                let Some(ptr) = read_rodata_u64(rodata, table_va.wrapping_add((c as u64) * 8))
                else {
                    break;
                };
                ptr
            }
        };
        if tgt < entry_rip || tgt >= end_rip || !valid_ips.contains(&tgt) {
            if proven_count.is_some() {
                return None;
            }
            break;
        }
        targets.push(tgt);
    }

    if let Some(req) = proven_count {
        if targets.len() != req || targets.is_empty() {
            return None;
        }
    } else if targets.len() < 2 {
        return None;
    }

    Some(targets)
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
    let branch_targets = collect_branch_targets(decoded, entry_rip, end_rip);
    let invariant_bases = find_invariant_rip_bases(decoded);

    for (i, inst) in decoded.iter().enumerate() {
        if inst.mnemonic() != Mnemonic::Jmp {
            continue;
        }

        // Pattern C1 (Memory-indirect 64-bit pointer table):
        //   jmp qword ptr [base_gpr + idx_gpr * 8 (+ disp)]
        //   jmp qword ptr [idx_gpr * 8 + disp32]
        if inst.op_kind(0) == OpKind::Memory && inst.memory_index_scale() == 8 {
            let Some(idx_gpr) = reg_to_gpr(inst.memory_index()) else {
                continue;
            };
            let disp = inst.memory_displacement64();
            let table_va = if inst.memory_base() == Register::None {
                Some(disp)
            } else if let Some(base_gpr) = reg_to_gpr(inst.memory_base()) {
                resolve_base_va(decoded, i, base_gpr, &invariant_bases)
                    .map(|b| b.wrapping_add(disp))
            } else {
                None
            };
            let Some(table_va) = table_va else {
                continue;
            };
            if !is_in_rodata(rodata, table_va) {
                continue;
            }
            let bound = find_switch_bound(decoded, i, idx_gpr, entry_rip, end_rip, &valid_ips);
            let proven_count = bound.map(|(n, _)| n);
            let enc = TableEncoding::AbsPtr64 { table_va };
            if let Some(targets) =
                read_table_targets(rodata, &enc, proven_count, entry_rip, end_rip, &valid_ips)
            {
                let default_rip = match bound {
                    Some((_, Some(def))) => Some(def),
                    Some((_, None)) => Some(targets[0]), // exhaustive `and` mask
                    None => None,                        // sound TailJump fallback
                };
                out.insert(
                    inst.ip(),
                    RecoveredSwitch {
                        jmp_rip: inst.ip(),
                        load_rip: inst.ip(),
                        add_rip: None,
                        idx_gpr,
                        targets,
                        default_rip,
                        elide_load_and_add: false,
                    },
                );
            }
            continue;
        }

        if inst.op_kind(0) != OpKind::Register {
            continue;
        }
        let Some(jmp_gpr) = reg_to_gpr(inst.op0_register()) else {
            continue;
        };
        if i < 1 {
            continue;
        }

        // Pattern C2 (Register-indirect 64-bit pointer table):
        //   mov jmp_gpr, qword ptr [base_gpr + idx_gpr * 8 (+ disp)]
        //   [up to 4 non-clobbering insns in same BB]
        //   jmp jmp_gpr
        let mut matched_abs64 = false;
        let c2_start = i.saturating_sub(5);
        for load_idx in (c2_start..i).rev() {
            if branch_targets.contains(&decoded[load_idx + 1].ip()) {
                break;
            }
            let cand = &decoded[load_idx];
            if is_control_flow(cand.mnemonic()) {
                break;
            }
            if cand.mnemonic() == Mnemonic::Mov
                && cand.op_kind(0) == OpKind::Register
                && cand.op_kind(1) == OpKind::Memory
                && reg_to_gpr(cand.op0_register()) == Some(jmp_gpr)
                && cand.memory_index_scale() == 8
            {
                if let Some(idx_gpr) = reg_to_gpr(cand.memory_index()) {
                    let disp = cand.memory_displacement64();
                    let table_va = if cand.memory_base() == Register::None {
                        Some(disp)
                    } else if let Some(base_gpr) = reg_to_gpr(cand.memory_base()) {
                        resolve_base_va(decoded, load_idx, base_gpr, &invariant_bases)
                            .map(|b| b.wrapping_add(disp))
                    } else {
                        None
                    };
                    if let Some(table_va) = table_va.filter(|&v| is_in_rodata(rodata, v)) {
                        let bound = find_switch_bound(
                            decoded, load_idx, idx_gpr, entry_rip, end_rip, &valid_ips,
                        );
                        let proven_count = bound.map(|(n, _)| n);
                        let enc = TableEncoding::AbsPtr64 { table_va };
                        if let Some(targets) = read_table_targets(
                            rodata, &enc, proven_count, entry_rip, end_rip, &valid_ips,
                        ) {
                            let default_rip = match bound {
                                Some((_, Some(def))) => Some(def),
                                Some((_, None)) => Some(targets[0]),
                                None => None,
                            };
                            let elide = default_rip.is_some();
                            out.insert(
                                inst.ip(),
                                RecoveredSwitch {
                                    jmp_rip: inst.ip(),
                                    load_rip: cand.ip(),
                                    add_rip: None,
                                    idx_gpr,
                                    targets,
                                    default_rip,
                                    elide_load_and_add: elide,
                                },
                            );
                            matched_abs64 = true;
                        }
                    }
                }
                break;
            }
            if inst_writes_gpr(cand, jmp_gpr) {
                break;
            }
        }
        if matched_abs64 || i < 2 {
            continue;
        }

        // Pattern A (GCC/Clang PIC relative i32 table) & Pattern B (MSVC unsigned RVA table):
        //   movsxd/mov off_gpr, dword ptr [base_gpr + idx_gpr * 4 (+ disp)]
        //   [up to 4 non-clobbering insns in same BB]
        //   add jmp_gpr, base_gpr  (or add base_gpr, off_gpr if jmp_gpr == base_gpr)
        //   [up to 4 non-clobbering insns in same BB]
        //   jmp jmp_gpr
        let mut add_match: Option<(usize, Gpr, Gpr)> = None;
        let add_scan_start = i.saturating_sub(5);
        for k in (add_scan_start..i).rev() {
            if branch_targets.contains(&decoded[k + 1].ip()) {
                break;
            }
            let cand = &decoded[k];
            if is_control_flow(cand.mnemonic()) {
                break;
            }
            if cand.mnemonic() == Mnemonic::Add
                && cand.op_kind(0) == OpKind::Register
                && cand.op_kind(1) == OpKind::Register
                && reg_to_gpr(cand.op0_register()) == Some(jmp_gpr)
            {
                if let Some(add_src) = reg_to_gpr(cand.op1_register()) {
                    add_match = Some((k, jmp_gpr, add_src));
                }
                break;
            }
            if inst_writes_gpr(cand, jmp_gpr) {
                break;
            }
        }
        let Some((add_idx, add_dst, add_src)) = add_match else {
            continue;
        };
        if add_idx < 1 {
            continue;
        }

        // Find `movsxd/mov off_gpr, dword ptr [base_gpr + idx_gpr * 4 (+ disp)]` before `add_idx`.
        let mut load_match: Option<(usize, Gpr, Gpr, u64, Mnemonic)> = None;
        let load_scan_start = add_idx.saturating_sub(5);
        for k in (load_scan_start..add_idx).rev() {
            if branch_targets.contains(&decoded[k + 1].ip()) {
                break;
            }
            let cand = &decoded[k];
            if is_control_flow(cand.mnemonic()) {
                break;
            }
            if matches!(cand.mnemonic(), Mnemonic::Movsxd | Mnemonic::Mov)
                && cand.op_kind(0) == OpKind::Register
                && cand.op_kind(1) == OpKind::Memory
                && cand.memory_index_scale() == 4
            {
                if let (Some(load_dst), Some(mem_base), Some(idx_gpr)) = (
                    reg_to_gpr(cand.op0_register()),
                    reg_to_gpr(cand.memory_base()),
                    reg_to_gpr(cand.memory_index()),
                ) {
                    let base_gpr = if load_dst == add_dst && mem_base == add_src {
                        Some(add_src)
                    } else if load_dst == add_src && mem_base == add_dst {
                        Some(add_dst)
                    } else {
                        None
                    };
                    if let Some(base_gpr) = base_gpr {
                        load_match = Some((
                            k,
                            base_gpr,
                            idx_gpr,
                            cand.memory_displacement64(),
                            cand.mnemonic(),
                        ));
                        break;
                    }
                }
            }
            if inst_writes_gpr(cand, add_dst) || inst_writes_gpr(cand, add_src) {
                break;
            }
        }
        let Some((load_idx, base_gpr, idx_gpr, disp, load_mnem)) = load_match else {
            continue;
        };

        let Some(base_va) = resolve_base_va(decoded, load_idx, base_gpr, &invariant_bases) else {
            continue;
        };
        let table_va = base_va.wrapping_add(disp);
        if !is_in_rodata(rodata, table_va) {
            continue;
        }

        let bound = find_switch_bound(decoded, load_idx, idx_gpr, entry_rip, end_rip, &valid_ips);
        let proven_count = bound.map(|(n, _)| n);

        // Try the primary encoding first (`Movsxd` -> SignedRel32, `Mov` -> UnsignedRva32),
        // then the secondary encoding as fallback.
        let encodings = if load_mnem == Mnemonic::Movsxd {
            [
                TableEncoding::SignedRel32 { base_va, table_va },
                TableEncoding::UnsignedRva32 { base_va, table_va },
            ]
        } else {
            [
                TableEncoding::UnsignedRva32 { base_va, table_va },
                TableEncoding::SignedRel32 { base_va, table_va },
            ]
        };

        let mut recovered_targets = None;
        for enc in &encodings {
            if let Some(tgts) =
                read_table_targets(rodata, enc, proven_count, entry_rip, end_rip, &valid_ips)
            {
                recovered_targets = Some(tgts);
                break;
            }
        }
        let Some(targets) = recovered_targets else {
            continue;
        };

        let default_rip = match bound {
            Some((_, Some(def))) => Some(def),
            Some((_, None)) => Some(targets[0]), // exhaustive `and` mask
            None => None,                        // sound TailJump fallback
        };
        // Only elide `load` and `add` when:
        // 1. `default_rip.is_some()` (no runtime `TailJump` fallback needed), AND
        // 2. Neither `add_dst` nor `load_dst` is read by any intervening instruction between `load_idx` and `i`.
        let mut can_elide = default_rip.is_some();
        if can_elide {
            let load_dst = reg_to_gpr(decoded[load_idx].op0_register());
            for mid in &decoded[load_idx + 1..i] {
                if mid.ip() == decoded[add_idx].ip() {
                    continue;
                }
                if load_dst.is_some_and(|g| inst_reads_gpr(mid, g))
                    || inst_reads_gpr(mid, add_dst)
                {
                    can_elide = false;
                    break;
                }
            }
        }

        out.insert(
            inst.ip(),
            RecoveredSwitch {
                jmp_rip: inst.ip(),
                load_rip: decoded[load_idx].ip(),
                add_rip: Some(decoded[add_idx].ip()),
                idx_gpr,
                targets,
                default_rip,
                elide_load_and_add: can_elide,
            },
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions};

    fn decode(code: &[u8], base: u64) -> Vec<Instruction> {
        let mut dec = Decoder::with_ip(64, code, base, DecoderOptions::NONE);
        let mut out = Vec::new();
        while dec.can_decode() {
            out.push(dec.decode());
        }
        out
    }

    #[test]
    fn v61_recovers_hoisted_callee_saved_base_with_epilogue_pop() {
        // Mirrors __mingw_pformat (0x1400f0240) and Godot GDScript VM:
        //   0x1000: push r13                       (41 55)
        //   0x1002: lea r13, [rip + 0x0FF7]        (4c 8d 2d f7 0f 00 00) -> 0x2000
        //   0x1009: cmp dl, 1                      (80 fa 01)
        //   0x100c: ja 0x101c                      (77 0e)
        //   0x100e: movzx edx, dl                  (0f b6 d2)
        //   0x1011: movsxd rdx, dword ptr [r13+rdx*4] (49 63 54 95 00)
        //   0x1016: add rdx, r13                   (4c 01 ea)
        //   0x1019: jmp rdx                        (ff e2)
        //   0x101b: nop                            (90)
        //   0x101c: pop r13                        (41 5d)
        //   0x101e: ret                            (c3)
        let code: Vec<u8> = vec![
            0x41, 0x55,
            0x4c, 0x8d, 0x2d, 0xf7, 0x0f, 0x00, 0x00,
            0x80, 0xfa, 0x01,
            0x77, 0x0e,
            0x0f, 0xb6, 0xd2,
            0x49, 0x63, 0x54, 0x95, 0x00,
            0x4c, 0x01, 0xea,
            0xff, 0xe2,
            0x90,
            0x41, 0x5d,
            0xc3,
        ];
        let entry = 0x1000u64;
        let end = entry + code.len() as u64;
        let decoded = decode(&code, entry);
        // Table at 0x2000: case 0 -> 0x101b (rel = -0xfe5), case 1 -> 0x101c (rel = -0xfe4)
        let mut tbl = Vec::new();
        tbl.extend_from_slice(&((0x101bi64 - 0x2000i64) as i32).to_le_bytes());
        tbl.extend_from_slice(&((0x101ci64 - 0x2000i64) as i32).to_le_bytes());
        let rodata = [RodataSlice { va: 0x2000, bytes: &tbl }];

        let sws = recover_jump_tables(&decoded, entry, end, &rodata);
        assert_eq!(sws.len(), 1, "expected hoisted r13 switch to be recovered despite epilogue pop r13");
        let sw = &sws[&0x1019];
        assert_eq!(sw.idx_gpr, Gpr::Rdx);
        assert_eq!(sw.targets, vec![0x101b, 0x101c]);
        assert_eq!(sw.default_rip, Some(0x101c));
        assert!(sw.elide_load_and_add);
    }

    #[test]
    fn v61_recovers_unbounded_abs64_computed_goto_with_sound_fallback() {
        // Mirrors computed-goto bytecode interpreter without local cmp+ja:
        //   0x1000: push r12                       (41 54)
        //   0x1002: lea r12, [rip + 0x0FF7]        (4c 8d 25 f7 0f 00 00) -> 0x2000
        //   0x1009: jmp qword ptr [r12 + rax*8]    (41 ff 24 c4)
        //   0x100d: nop                            (90)
        //   0x100e: pop r12                        (41 5c)
        //   0x1010: ret                            (c3)
        let code: Vec<u8> = vec![
            0x41, 0x54,
            0x4c, 0x8d, 0x25, 0xf7, 0x0f, 0x00, 0x00,
            0x41, 0xff, 0x24, 0xc4,
            0x90,
            0x41, 0x5c,
            0xc3,
        ];
        let entry = 0x1000u64;
        let end = entry + code.len() as u64;
        let decoded = decode(&code, entry);
        let mut tbl = Vec::new();
        tbl.extend_from_slice(&0x100du64.to_le_bytes());
        tbl.extend_from_slice(&0x100eu64.to_le_bytes());
        tbl.extend_from_slice(&0u64.to_le_bytes()); // terminator outside function
        let rodata = [RodataSlice { va: 0x2000, bytes: &tbl }];

        let sws = recover_jump_tables(&decoded, entry, end, &rodata);
        assert_eq!(sws.len(), 1);
        let sw = &sws[&0x1009];
        assert_eq!(sw.idx_gpr, Gpr::Rax);
        assert_eq!(sw.targets, vec![0x100d, 0x100e]);
        assert_eq!(sw.default_rip, None, "unbounded table must request sound TailJump fallback");
        assert!(!sw.elide_load_and_add);
    }
}
