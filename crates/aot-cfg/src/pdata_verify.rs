//! Phase 2.3 / Phase 3.2: PE `.pdata` / `UNWIND_INFO` Summary Verifier (`pdata_verify`).
//!
//! Cross-checks declared Windows x64 `UNWIND_INFO` callee-saved register saves against
//! decoded x86-64 instructions (`iced-x86`) so forged, corrupt, or non-standard `.pdata`
//! entries can NEVER trick the AOT compiler into dropping callee-saved register preservation.
//!
//! Fail-loud invariant: any discrepancy (missing epilogue restore, mid-function clobber of
//! a declared save slot, invalid prologue instruction, or prologue exceeding function bounds)
//! returns a structured `PdataVerifyError` with the exact guest RVA.

use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind, Register};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Parsed summary of a function's Windows x64 `UNWIND_INFO` (including any `UNW_FLAG_CHAININFO` chain).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PdataSummary {
    pub func_rva: u32,
    pub end_rva: u32,
    pub prolog_size: u8,
    pub frame_size: u64,
    pub frame_reg: Option<u8>,
    /// x64 GPR index (0..15) -> signed offset relative to `rsp_entry` (e.g., `-8`, `-16`, `-24`).
    pub saved_gprs: BTreeMap<u8, i64>,
    /// x64 XMM index (0..15) -> signed offset relative to `rsp_entry`.
    pub saved_xmms: BTreeMap<u8, i64>,
    pub has_eh: bool,
    pub chain_depth: u8,
    pub has_pdata: bool,
    /// True when this `.pdata` entry is a `UNW_FLAG_CHAININFO` sub-region (e.g., shrink-wrapped
    /// epilogue or cold handler fragment) rather than a standalone callable function entry point.
    pub is_chained_subregion: bool,
    /// Root function BeginAddress RVA if `is_chained_subregion == true`.
    pub parent_func_rva: Option<u32>,
}

/// Verified ABI summary safe to trust for `CC_Cross86_Aot` register allocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedAbiSummary {
    pub func_rva: u32,
    pub verified_saved_gprs: BTreeSet<u8>,
    pub verified_saved_xmms: BTreeSet<u8>,
    pub is_pdata_less_leaf: bool,
    pub chain_depth: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdataVerifyError {
    PrologExceedsFunction { func_rva: u32, prolog_size: u8, func_len: usize },
    InvalidPrologInstruction { func_rva: u32, rva: u32 },
    ForgedGprSaveMissing { func_rva: u32, gpr: u8 },
    ForgedGprRestoreMissing { func_rva: u32, gpr: u8, ret_rva: u32 },
    ForgedXmmSaveMissing { func_rva: u32, xmm: u8 },
    ForgedXmmRestoreMissing { func_rva: u32, xmm: u8, ret_rva: u32 },
    SaveSlotClobberedInBody { func_rva: u32, rva: u32, slot_off: i64 },
}

fn reg_to_gpr_idx(r: Register) -> Option<u8> {
    match r {
        Register::RAX => Some(0),
        Register::RCX => Some(1),
        Register::RDX => Some(2),
        Register::RBX => Some(3),
        Register::RSP => Some(4),
        Register::RBP => Some(5),
        Register::RSI => Some(6),
        Register::RDI => Some(7),
        Register::R8 => Some(8),
        Register::R9 => Some(9),
        Register::R10 => Some(10),
        Register::R11 => Some(11),
        Register::R12 => Some(12),
        Register::R13 => Some(13),
        Register::R14 => Some(14),
        Register::R15 => Some(15),
        _ => None,
    }
}

fn reg_to_xmm_idx(r: Register) -> Option<u8> {
    match r {
        Register::XMM0 => Some(0),
        Register::XMM1 => Some(1),
        Register::XMM2 => Some(2),
        Register::XMM3 => Some(3),
        Register::XMM4 => Some(4),
        Register::XMM5 => Some(5),
        Register::XMM6 => Some(6),
        Register::XMM7 => Some(7),
        Register::XMM8 => Some(8),
        Register::XMM9 => Some(9),
        Register::XMM10 => Some(10),
        Register::XMM11 => Some(11),
        Register::XMM12 => Some(12),
        Register::XMM13 => Some(13),
        Register::XMM14 => Some(14),
        Register::XMM15 => Some(15),
        _ => None,
    }
}

fn is_xmm_mov(m: Mnemonic) -> bool {
    matches!(
        m,
        Mnemonic::Movaps | Mnemonic::Movups | Mnemonic::Movdqa | Mnemonic::Movdqu
    )
}

/// Verify a `PdataSummary` against the function's raw x86-64 machine code bytes.
///
/// Linear-scan O(I) verifier checking:
/// 1. Prologue validity (`prolog_size <= code.len()`, no `INVALID` instruction).
/// 2. Every declared `saved_gpr` / `saved_xmm` is saved at its declared `[rsp_entry + off]` slot
///    during the prologue.
/// 3. No instruction in the function body (after prologue) writes to any declared save slot
///    `[rsp_entry + off]`.
/// 4. Every declared `saved_gpr` / `saved_xmm` is restored from its slot before `ret`.
/// 5. `.pdata`-less leaf functions (`!summary.has_pdata`) succeed with empty saved sets.
pub fn verify_pdata_against_code(
    summary: &PdataSummary,
    code: &[u8],
    image_base: u64,
) -> Result<VerifiedAbiSummary, Vec<PdataVerifyError>> {
    if !summary.has_pdata {
        return Ok(VerifiedAbiSummary {
            func_rva: summary.func_rva,
            verified_saved_gprs: BTreeSet::new(),
            verified_saved_xmms: BTreeSet::new(),
            is_pdata_less_leaf: true,
            chain_depth: 0,
        });
    }

    let mut errors = Vec::new();
    if (summary.prolog_size as usize) > code.len() {
        errors.push(PdataVerifyError::PrologExceedsFunction {
            func_rva: summary.func_rva,
            prolog_size: summary.prolog_size,
            func_len: code.len(),
        });
        return Err(errors);
    }

    let func_va = image_base + summary.func_rva as u64;
    let func_end_va = func_va + code.len() as u64;
    let prolog_end_va = func_va + summary.prolog_size as u64;

    let mut prolog_saved_gprs: BTreeSet<u8> = BTreeSet::new();
    let mut prolog_saved_xmms: BTreeSet<u8> = BTreeSet::new();
    let mut saw_ret_or_tailcall = false;
    let mut any_restored_gprs: u16 = 0;

    // Collect all declared save slot byte ranges [off, off+size) relative to rsp_entry
    let mut gpr_slots: BTreeSet<i64> = BTreeSet::new();
    for &off in summary.saved_gprs.values() {
        gpr_slots.insert(off);
    }
    let mut xmm_slots: BTreeSet<i64> = BTreeSet::new();
    for &off in summary.saved_xmms.values() {
        xmm_slots.insert(off);
        xmm_slots.insert(off + 8);
    }

    // BFS CFG worklist (Unknown #59): tracks per-path (rsp_delta, frame_reg_delta, restored masks)
    // so early-return epilogues never corrupt rsp_delta for subsequent blocks.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct PathState {
        rsp_delta: i64,
        frame_reg_delta: Option<i64>,
        last_rax_imm: Option<i64>,
        restored_gprs: u16,
        restored_xmms: u16,
    }

    let mut worklist: VecDeque<(usize, PathState)> = VecDeque::new();
    let mut visited: HashMap<usize, PathState> = HashMap::new();
    let init = PathState {
        rsp_delta: 0,
        frame_reg_delta: None,
        last_rax_imm: None,
        restored_gprs: 0,
        restored_xmms: 0,
    };
    worklist.push_back((0, init));
    visited.insert(0, init);

    let frame_reg_idx = summary.frame_reg;
    let mut steps = 0usize;
    let max_steps = (code.len().max(64)) * 4;

    while let Some((start_off, mut st)) = worklist.pop_front() {
        if start_off >= code.len() {
            continue;
        }
        let mut dec = Decoder::with_ip(
            64,
            &code[start_off..],
            func_va + start_off as u64,
            DecoderOptions::NONE,
        );

        while dec.can_decode() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            let insn = dec.decode();
            let ip = insn.ip();
            let rva = (ip - image_base) as u32;
            let in_prolog = ip < prolog_end_va;

            if insn.mnemonic() == Mnemonic::INVALID {
                if in_prolog {
                    errors.push(PdataVerifyError::InvalidPrologInstruction {
                        func_rva: summary.func_rva,
                        rva,
                    });
                }
                break;
            }

            let resolve_base_delta = |base: Register, st: &PathState| -> Option<i64> {
                if base == Register::RSP {
                    Some(st.rsp_delta)
                } else if let Some(fr) = frame_reg_idx {
                    if reg_to_gpr_idx(base) == Some(fr) {
                        st.frame_reg_delta
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            match insn.mnemonic() {
                Mnemonic::Push => {
                    st.rsp_delta -= 8;
                    if in_prolog && insn.op0_kind() == OpKind::Register {
                        if let Some(g) = reg_to_gpr_idx(insn.op0_register()) {
                            if summary.saved_gprs.get(&g) == Some(&st.rsp_delta) {
                                prolog_saved_gprs.insert(g);
                            }
                        }
                    }
                }
                Mnemonic::Pop => {
                    let slot = st.rsp_delta;
                    if !in_prolog && insn.op0_kind() == OpKind::Register {
                        if let Some(g) = reg_to_gpr_idx(insn.op0_register()) {
                            if summary.saved_gprs.get(&g) == Some(&slot) {
                                st.restored_gprs |= 1u16 << g;
                                any_restored_gprs |= 1u16 << g;
                            }
                        }
                    }
                    st.rsp_delta += 8;
                }
                Mnemonic::Sub
                    if insn.op0_kind() == OpKind::Register
                        && insn.op0_register() == Register::RSP =>
                {
                    if matches!(
                        insn.op1_kind(),
                        OpKind::Immediate8 | OpKind::Immediate8to64 | OpKind::Immediate32to64
                    ) {
                        st.rsp_delta -= insn.immediate64() as i64;
                    } else if insn.op1_kind() == OpKind::Register
                        && insn.op1_register() == Register::RAX
                    {
                        if let Some(imm) = st.last_rax_imm {
                            st.rsp_delta -= imm;
                        }
                    }
                }
                Mnemonic::Add
                    if insn.op0_kind() == OpKind::Register
                        && insn.op0_register() == Register::RSP =>
                {
                    if matches!(
                        insn.op1_kind(),
                        OpKind::Immediate8 | OpKind::Immediate8to64 | OpKind::Immediate32to64
                    ) {
                        st.rsp_delta += insn.immediate64() as i64;
                    }
                }
                Mnemonic::Lea => {
                    // Track `lea rbp, [rsp + disp]` in prologue and `lea rsp, [rbp/rsp + disp]` in epilogue.
                    if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Memory {
                        if in_prolog
                            && frame_reg_idx.is_some()
                            && reg_to_gpr_idx(insn.op0_register()) == frame_reg_idx
                            && insn.memory_base() == Register::RSP
                            && insn.memory_index() == Register::None
                        {
                            st.frame_reg_delta =
                                Some(st.rsp_delta + insn.memory_displacement64() as i64);
                        } else if insn.op0_register() == Register::RSP
                            && insn.memory_index() == Register::None
                        {
                            if let Some(base_d) = resolve_base_delta(insn.memory_base(), &st) {
                                st.rsp_delta = base_d + insn.memory_displacement64() as i64;
                            }
                        }
                    }
                }
                Mnemonic::Mov => {
                    // Track `mov eax/rax, IMM` for Windows >=4KB stack-probe `__chkstk` prologues.
                    if insn.op0_kind() == OpKind::Register
                        && matches!(insn.op0_register(), Register::EAX | Register::RAX)
                    {
                        if matches!(
                            insn.op1_kind(),
                            OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate32to64
                        ) {
                            st.last_rax_imm = Some(insn.immediate64() as i64);
                        } else {
                            st.last_rax_imm = None;
                        }
                    }
                    // Track `mov frame_reg, rsp` in prologue and `mov rsp, frame_reg` in epilogue.
                    if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register {
                        if in_prolog
                            && frame_reg_idx.is_some()
                            && reg_to_gpr_idx(insn.op0_register()) == frame_reg_idx
                            && insn.op1_register() == Register::RSP
                        {
                            st.frame_reg_delta = Some(st.rsp_delta);
                        } else if insn.op0_register() == Register::RSP
                            && frame_reg_idx.is_some()
                            && reg_to_gpr_idx(insn.op1_register()) == frame_reg_idx
                        {
                            if let Some(fd) = st.frame_reg_delta {
                                st.rsp_delta = fd;
                            }
                        }
                    }
                    // Memory write `[rsp/frame_reg + disp], reg/imm`
                    if insn.op0_kind() == OpKind::Memory && insn.memory_index() == Register::None {
                        if let Some(base_d) = resolve_base_delta(insn.memory_base(), &st) {
                            let eff_off = base_d + insn.memory_displacement64() as i64;
                            if in_prolog {
                                if insn.op1_kind() == OpKind::Register {
                                    if let Some(g) = reg_to_gpr_idx(insn.op1_register()) {
                                        if summary.saved_gprs.get(&g) == Some(&eff_off) {
                                            prolog_saved_gprs.insert(g);
                                        }
                                    }
                                }
                            } else if gpr_slots.contains(&eff_off) || xmm_slots.contains(&eff_off) {
                                errors.push(PdataVerifyError::SaveSlotClobberedInBody {
                                    func_rva: summary.func_rva,
                                    rva,
                                    slot_off: eff_off,
                                });
                            }
                        }
                    }
                    // Memory read `reg, [rsp/frame_reg + disp]`
                    if !in_prolog
                        && insn.op0_kind() == OpKind::Register
                        && insn.op1_kind() == OpKind::Memory
                        && insn.memory_index() == Register::None
                    {
                        if let Some(base_d) = resolve_base_delta(insn.memory_base(), &st) {
                            let eff_off = base_d + insn.memory_displacement64() as i64;
                            if let Some(g) = reg_to_gpr_idx(insn.op0_register()) {
                                if summary.saved_gprs.get(&g) == Some(&eff_off) {
                                    st.restored_gprs |= 1u16 << g;
                                    any_restored_gprs |= 1u16 << g;
                                }
                            }
                        }
                    }
                }
                m if is_xmm_mov(m) => {
                    // Save: `movaps/movups/movdqa/movdqu [rsp/frame_reg + disp], xmm`
                    if insn.op0_kind() == OpKind::Memory && insn.memory_index() == Register::None {
                        if let Some(base_d) = resolve_base_delta(insn.memory_base(), &st) {
                            let eff_off = base_d + insn.memory_displacement64() as i64;
                            if in_prolog {
                                if insn.op1_kind() == OpKind::Register {
                                    if let Some(x) = reg_to_xmm_idx(insn.op1_register()) {
                                        if summary.saved_xmms.get(&x) == Some(&eff_off) {
                                            prolog_saved_xmms.insert(x);
                                        }
                                    }
                                }
                            } else if gpr_slots.contains(&eff_off)
                                || xmm_slots.contains(&eff_off)
                                || xmm_slots.contains(&(eff_off + 8))
                            {
                                errors.push(PdataVerifyError::SaveSlotClobberedInBody {
                                    func_rva: summary.func_rva,
                                    rva,
                                    slot_off: eff_off,
                                });
                            }
                        }
                    }
                    // Restore: `movaps/movups/movdqa/movdqu xmm, [rsp/frame_reg + disp]`
                    if !in_prolog
                        && insn.op0_kind() == OpKind::Register
                        && insn.op1_kind() == OpKind::Memory
                        && insn.memory_index() == Register::None
                    {
                        if let Some(base_d) = resolve_base_delta(insn.memory_base(), &st) {
                            let eff_off = base_d + insn.memory_displacement64() as i64;
                            if let Some(x) = reg_to_xmm_idx(insn.op0_register()) {
                                if summary.saved_xmms.get(&x) == Some(&eff_off) {
                                    st.restored_xmms |= 1u16 << x;
                                }
                            }
                        }
                    }
                }
                Mnemonic::Ret => {
                    saw_ret_or_tailcall = true;
                    for &g in summary.saved_gprs.keys() {
                        if (st.restored_gprs & (1u16 << g)) == 0 {
                            errors.push(PdataVerifyError::ForgedGprRestoreMissing {
                                func_rva: summary.func_rva,
                                gpr: g,
                                ret_rva: rva,
                            });
                        }
                    }
                    for &x in summary.saved_xmms.keys() {
                        if (st.restored_xmms & (1u16 << x)) == 0 {
                            errors.push(PdataVerifyError::ForgedXmmRestoreMissing {
                                func_rva: summary.func_rva,
                                xmm: x,
                                ret_rva: rva,
                            });
                        }
                    }
                    break;
                }
                _ => {}
            }

            // Control-flow transitions for BFS CFG traversal
            match insn.flow_control() {
                FlowControl::ConditionalBranch => {
                    let tgt = insn.near_branch_target();
                    if tgt >= func_va && tgt < func_end_va {
                        let off = (tgt - func_va) as usize;
                        if let Some(prev) = visited.get(&off) {
                            // Re-enqueue only if restored mask shrunk (more conservative)
                            let merged = PathState {
                                restored_gprs: prev.restored_gprs & st.restored_gprs,
                                restored_xmms: prev.restored_xmms & st.restored_xmms,
                                ..*prev
                            };
                            if merged != *prev {
                                visited.insert(off, merged);
                                worklist.push_back((off, merged));
                            }
                        } else {
                            visited.insert(off, st);
                            worklist.push_back((off, st));
                        }
                    }
                }
                FlowControl::UnconditionalBranch => {
                    let tgt = insn.near_branch_target();
                    if tgt >= func_va && tgt < func_end_va {
                        let off = (tgt - func_va) as usize;
                        if let Some(prev) = visited.get(&off) {
                            let merged = PathState {
                                restored_gprs: prev.restored_gprs & st.restored_gprs,
                                restored_xmms: prev.restored_xmms & st.restored_xmms,
                                ..*prev
                            };
                            if merged != *prev {
                                visited.insert(off, merged);
                                worklist.push_back((off, merged));
                            }
                        } else {
                            visited.insert(off, st);
                            worklist.push_back((off, st));
                        }
                    } else {
                        // External tail-call: verify all saves restored before jumping out.
                        saw_ret_or_tailcall = true;
                        for &g in summary.saved_gprs.keys() {
                            if (st.restored_gprs & (1u16 << g)) == 0 {
                                errors.push(PdataVerifyError::ForgedGprRestoreMissing {
                                    func_rva: summary.func_rva,
                                    gpr: g,
                                    ret_rva: rva,
                                });
                            }
                        }
                        for &x in summary.saved_xmms.keys() {
                            if (st.restored_xmms & (1u16 << x)) == 0 {
                                errors.push(PdataVerifyError::ForgedXmmRestoreMissing {
                                    func_rva: summary.func_rva,
                                    xmm: x,
                                    ret_rva: rva,
                                });
                            }
                        }
                    }
                    break;
                }
                FlowControl::IndirectBranch | FlowControl::Exception => {
                    break;
                }
                _ => {}
            }
        }
    }

    for &g in summary.saved_gprs.keys() {
        if !prolog_saved_gprs.contains(&g) {
            errors.push(PdataVerifyError::ForgedGprSaveMissing {
                func_rva: summary.func_rva,
                gpr: g,
            });
        }
    }
    for &x in summary.saved_xmms.keys() {
        if !prolog_saved_xmms.contains(&x) {
            errors.push(PdataVerifyError::ForgedXmmSaveMissing {
                func_rva: summary.func_rva,
                xmm: x,
            });
        }
    }

    if !saw_ret_or_tailcall && (!summary.saved_gprs.is_empty() || !summary.saved_xmms.is_empty()) {
        for &g in summary.saved_gprs.keys() {
            if (any_restored_gprs & (1u16 << g)) == 0 {
                errors.push(PdataVerifyError::ForgedGprRestoreMissing {
                    func_rva: summary.func_rva,
                    gpr: g,
                    ret_rva: summary.end_rva,
                });
            }
        }
    }

    if errors.is_empty() {
        Ok(VerifiedAbiSummary {
            func_rva: summary.func_rva,
            verified_saved_gprs: prolog_saved_gprs,
            verified_saved_xmms: prolog_saved_xmms,
            is_pdata_less_leaf: false,
            chain_depth: summary.chain_depth,
        })
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1_4000_0000;

    #[test]
    fn test_valid_gpr_and_xmm_save_restore() {
        // push rbx (53)                       -> rsp_delta = -8   (rbx @ -8)
        // sub rsp, 0x20 (48 83 ec 20)         -> rsp_delta = -40
        // movaps [rsp+0x10], xmm6 (0f 29 74 24 10) -> eff_off = -24 (xmm6 @ -24)
        // [prolog_size = 10]
        // xor eax, eax (31 c0)
        // movaps xmm6, [rsp+0x10] (0f 28 74 24 10)
        // add rsp, 0x20 (48 83 c4 20)
        // pop rbx (5b)
        // ret (c3)
        let code: &[u8] = &[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x0f, 0x29, 0x74, 0x24, 0x10,
            0x31, 0xc0,
            0x0f, 0x28, 0x74, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3,
        ];
        let mut s = PdataSummary {
            func_rva: 0x1000,
            end_rva: 0x1000 + code.len() as u32,
            prolog_size: 10,
            frame_size: 32,
            has_pdata: true,
            ..Default::default()
        };
        s.saved_gprs.insert(3, -8); // rbx
        s.saved_xmms.insert(6, -24); // xmm6

        let res = verify_pdata_against_code(&s, code, BASE).expect("valid pdata should pass");
        assert!(res.verified_saved_gprs.contains(&3));
        assert!(res.verified_saved_xmms.contains(&6));
        assert!(!res.is_pdata_less_leaf);
    }

    #[test]
    fn test_adversarial_forged_gpr_and_xmm_missing_epilogue_restore() {
        // Prolog saves rbx (@ -8) and xmm6 (@ -24), but epilogue DOES NOT restore either!
        let code: &[u8] = &[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x0f, 0x29, 0x74, 0x24, 0x10,
            0x31, 0xc0,
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28 (skips pop rbx & movaps xmm6!)
            0xc3,
        ];
        let mut s = PdataSummary {
            func_rva: 0x2000,
            end_rva: 0x2000 + code.len() as u32,
            prolog_size: 10,
            frame_size: 32,
            has_pdata: true,
            ..Default::default()
        };
        s.saved_gprs.insert(3, -8);
        s.saved_xmms.insert(6, -24);

        let errs = verify_pdata_against_code(&s, code, BASE).expect_err("forged pdata MUST fail");
        assert!(errs.iter().any(|e| matches!(e, PdataVerifyError::ForgedGprRestoreMissing { func_rva: 0x2000, gpr: 3, .. })));
        assert!(errs.iter().any(|e| matches!(e, PdataVerifyError::ForgedXmmRestoreMissing { func_rva: 0x2000, xmm: 6, .. })));
    }

    #[test]
    fn test_adversarial_mid_function_clobber_of_save_slot() {
        // Prolog: sub rsp, 0x20; mov [rsp+0x08], rbx (eff_off = -24 = -0x18) [prolog_size = 9]
        // Body:   mov [rsp+0x08], rax (clobbers save slot [rsp_entry - 0x18]!)
        // Epilog: mov rbx, [rsp+0x08]; add rsp, 0x20; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x20,             // sub rsp, 0x20 (4B)
            0x48, 0x89, 0x5c, 0x24, 0x08,       // mov [rsp+0x08], rbx (5B) -> eff_off = -0x18
            0x48, 0x89, 0x44, 0x24, 0x08,       // mov [rsp+0x08], rax (5B) -> CLOBBER at rva 0x3009!
            0x48, 0x8b, 0x5c, 0x24, 0x08,       // mov rbx, [rsp+0x08]
            0x48, 0x83, 0xc4, 0x20,             // add rsp, 0x20
            0xc3,                               // ret
        ];
        let mut s = PdataSummary {
            func_rva: 0x3000,
            end_rva: 0x3000 + code.len() as u32,
            prolog_size: 9,
            frame_size: 32,
            has_pdata: true,
            ..Default::default()
        };
        s.saved_gprs.insert(3, -0x18);

        let errs = verify_pdata_against_code(&s, code, BASE).expect_err("save slot clobber MUST fail");
        assert!(errs.contains(&PdataVerifyError::SaveSlotClobberedInBody {
            func_rva: 0x3000,
            rva: 0x3009,
            slot_off: -0x18,
        }));
    }

    #[test]
    fn test_chained_unwind_info_and_pdata_less_leaf() {
        // Chained UNW_FLAG_CHAININFO (chain_depth=2): push rbp; push rbx; ... pop rbx; pop rbp; ret
        let code: &[u8] = &[0x55, 0x53, 0x31, 0xc0, 0x5b, 0x5d, 0xc3];
        let mut s = PdataSummary {
            func_rva: 0x4000,
            end_rva: 0x4007,
            prolog_size: 2,
            has_pdata: true,
            chain_depth: 2,
            ..Default::default()
        };
        s.saved_gprs.insert(5, -8); // rbp
        s.saved_gprs.insert(3, -16); // rbx
        let v = verify_pdata_against_code(&s, code, BASE).expect("valid chained pdata");
        assert_eq!(v.chain_depth, 2);
        assert_eq!(v.verified_saved_gprs.len(), 2);

        // .pdata-less leaf function: mov eax, ecx; add eax, edx; ret
        let leaf_code: &[u8] = &[0x89, 0xc8, 0x01, 0xd0, 0xc3];
        let leaf_s = PdataSummary {
            func_rva: 0x5000,
            end_rva: 0x5005,
            has_pdata: false,
            ..Default::default()
        };
        let lv = verify_pdata_against_code(&leaf_s, leaf_code, BASE).expect("pdata-less leaf ok");
        assert!(lv.is_pdata_less_leaf);
        assert!(lv.verified_saved_gprs.is_empty());
    }
}
