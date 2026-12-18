//! Phase 3.5: Static Return-Address Integrity (`RAI-Safe`) Analysis (`rai_safe`).
//!
//! Proves whether an x86-64 function can safely emit bare native ARM64 `bl` / `ret`
//! (eliminating per-return `x0 = ret_rip`, `cmp got_rip, exp_rip`, and `l_mis` branch)
//! without risking silent misexecution on `setjmp`/`longjmp`, return-address rewrites
//! (`mov [rsp], rax; ret`), escaping `[rsp_entry]` pointers, or tail-call stack pivots.
//!
//! Win64 ABI nuance:
//!   The guest return address lives strictly in `[rsp_entry + 0 .. rsp_entry + 8)`.
//!   Win64 callers allocate 32-byte home/shadow space at `[rsp_entry + 8 .. rsp_entry + 40)`.
//!   Therefore, standard Win64 prologue home-space spills (`mov [rsp+8], rcx`) do NOT
//!   overlap the return address and remain `rai_safe == true`.

use std::collections::{BTreeMap, VecDeque};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RaiUnsafeReason {
    Safe,
    ReturnSlotOverwritten { rva: u32, disp: i64 },
    UnbalancedRspAtRet { rva: u32, rsp_delta: i64 },
    UnknownRspModification { rva: u32 },
    EscapedReturnSlotAddress { rva: u32 },
    IndirectTailJump { rva: u32 },
    StringStoreWithUnknownTarget { rva: u32 },
    EmptyOrInvalidCode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaiSafeReport {
    pub func_rva: u32,
    pub rai_safe: bool,
    pub reason: RaiUnsafeReason,
    pub ret_sites: usize,
    pub min_rsp_delta: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameState {
    rsp_delta: i64,
    rsp_unknown: bool,
    rbp_is_frame_ptr: bool,
    rbp_delta: i64,
    escaped_stack_ptr_reg_mask: u16,
    /// Constant immediate loaded into EAX/RAX right before `call __chkstk; sub rsp, rax`.
    last_rax_imm: Option<i64>,
}

fn mem_write_size_bytes(inst: &Instruction) -> i64 {
    let sz = inst.memory_size().size();
    if sz == 0 { 8 } else { sz as i64 }
}

fn reg_arg_bit(r: Register) -> Option<u8> {
    match r {
        Register::RCX | Register::ECX => Some(0),
        Register::RDX | Register::EDX => Some(1),
        Register::R8 | Register::R8D => Some(2),
        Register::R9 | Register::R9D => Some(3),
        _ => None,
    }
}

/// Analyze raw x86-64 function bytes `[func_rva .. func_rva + code.len())` for Return-Address Integrity
/// using a CFG worklist over basic blocks (so early-return epilogues do not corrupt `rsp_delta`
/// on sibling branches).
///
/// Conservative sound proof:
/// 1. Tracks `rsp_delta` relative to `rsp_entry` along every reachable intra-function CFG path.
///    If two paths reach the same instruction with conflicting `rsp_delta`, joins conservatively
///    to `rsp_unknown = true`.
/// 2. Any memory write via `[rsp + disp]` or `[rbp + disp]` whose byte interval overlaps `[0, 8)`
///    (the return address slot at `[rsp_entry]`) marks `rai_safe = false`.
/// 3. Any `lea reg, [rsp + disp]` computing `[rsp_entry + 0..8)` marks `rai_safe = false`, as does
///    passing an address `>= rsp_entry - 8` in an arg register to an indirect call.
/// 4. Any `ret` with `rsp_unknown || rsp_delta != 0`, or an indirect `jmp` while `rsp_unknown`,
///    marks `rai_safe = false`.
pub fn analyze_rai_safe(code: &[u8], image_base: u64, func_rva: u32) -> RaiSafeReport {
    if code.is_empty() {
        return RaiSafeReport {
            func_rva,
            rai_safe: false,
            reason: RaiUnsafeReason::EmptyOrInvalidCode,
            ret_sites: 0,
            min_rsp_delta: 0,
        };
    }

    let func_end_rva = func_rva.saturating_add(code.len() as u32);
    let mut dec = Decoder::with_ip(64, code, image_base + func_rva as u64, DecoderOptions::NONE);
    let mut insns: Vec<(u32, Instruction)> = Vec::new();
    let mut rva_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    let mut has_call = false;

    while dec.can_decode() {
        let ins = dec.decode();
        let rva = (ins.ip().saturating_sub(image_base)) as u32;
        if ins.mnemonic() == Mnemonic::Call {
            has_call = true;
        }
        rva_to_idx.insert(rva, insns.len());
        insns.push((rva, ins));
    }
    if insns.is_empty() {
        return RaiSafeReport {
            func_rva,
            rai_safe: false,
            reason: RaiUnsafeReason::EmptyOrInvalidCode,
            ret_sites: 0,
            min_rsp_delta: 0,
        };
    }

    let init = FrameState {
        rsp_delta: 0,
        rsp_unknown: false,
        rbp_is_frame_ptr: false,
        rbp_delta: 0,
        escaped_stack_ptr_reg_mask: 0,
        last_rax_imm: None,
    };

    let mut visited: Vec<Option<FrameState>> = vec![None; insns.len()];
    let mut wl: VecDeque<(usize, FrameState)> = VecDeque::new();
    wl.push_back((0, init));

    let mut min_rsp_delta: i64 = 0;
    let mut ret_sites = 0usize;

    while let Some((idx, mut st)) = wl.pop_front() {
        if idx >= insns.len() {
            continue;
        }
        if let Some(prev) = visited[idx] {
            if prev == st {
                continue;
            }
            // Sound join at CFG merge points: if rsp_delta disagrees, mark rsp_unknown.
            let merged_rsp_unknown =
                prev.rsp_unknown || st.rsp_unknown || (prev.rsp_delta != st.rsp_delta);
            let merged_rbp_fp =
                prev.rbp_is_frame_ptr && st.rbp_is_frame_ptr && (prev.rbp_delta == st.rbp_delta);
            let merged = FrameState {
                rsp_delta: prev.rsp_delta,
                rsp_unknown: merged_rsp_unknown,
                rbp_is_frame_ptr: merged_rbp_fp,
                rbp_delta: prev.rbp_delta,
                escaped_stack_ptr_reg_mask: prev.escaped_stack_ptr_reg_mask
                    | st.escaped_stack_ptr_reg_mask,
                last_rax_imm: if prev.last_rax_imm == st.last_rax_imm {
                    prev.last_rax_imm
                } else {
                    None
                },
            };
            if merged == prev {
                continue;
            }
            st = merged;
        }
        visited[idx] = Some(st);

        let (rva, ins) = insns[idx];
        if ins.is_invalid() {
            return RaiSafeReport {
                func_rva,
                rai_safe: false,
                reason: RaiUnsafeReason::EmptyOrInvalidCode,
                ret_sites,
                min_rsp_delta,
            };
        }

        let m = ins.mnemonic();

        // Check memory writes overlapping `[rsp_entry + 0 .. rsp_entry + 8)`.
        if ins.op_count() > 0
            && ins.op0_kind() == OpKind::Memory
            && m != Mnemonic::Lea
            && m != Mnemonic::Cmp
            && m != Mnemonic::Test
        {
            let base = ins.memory_base();
            let mem_idx = ins.memory_index();
            let disp = ins.memory_displacement64() as i64;
            let sz = mem_write_size_bytes(&ins);
            if base == Register::RSP {
                if st.rsp_unknown || mem_idx != Register::None {
                    if mem_idx != Register::None && disp >= 0 {
                        return RaiSafeReport {
                            func_rva,
                            rai_safe: false,
                            reason: RaiUnsafeReason::ReturnSlotOverwritten { rva, disp },
                            ret_sites,
                            min_rsp_delta,
                        };
                    }
                } else {
                    let lo = st.rsp_delta + disp;
                    let hi = lo + sz;
                    if lo < 8 && hi > 0 {
                        return RaiSafeReport {
                            func_rva,
                            rai_safe: false,
                            reason: RaiUnsafeReason::ReturnSlotOverwritten { rva, disp: lo },
                            ret_sites,
                            min_rsp_delta,
                        };
                    }
                }
            } else if base == Register::RBP && st.rbp_is_frame_ptr && mem_idx == Register::None {
                let lo = st.rbp_delta + disp;
                let hi = lo + sz;
                if lo < 8 && hi > 0 {
                    return RaiSafeReport {
                        func_rva,
                        rai_safe: false,
                        reason: RaiUnsafeReason::ReturnSlotOverwritten { rva, disp: lo },
                        ret_sites,
                        min_rsp_delta,
                    };
                }
            }
        }

        // Detect `lea reg, [rsp + disp]` computing an address pointing at or near `[rsp_entry]`.
        if m == Mnemonic::Lea && ins.op_count() >= 2 && ins.op1_kind() == OpKind::Memory {
            let base = ins.memory_base();
            if base == Register::RSP || (base == Register::RBP && st.rbp_is_frame_ptr) {
                let disp = ins.memory_displacement64() as i64;
                let base_delta = if base == Register::RSP { st.rsp_delta } else { st.rbp_delta };
                let eff = base_delta + disp;
                if !st.rsp_unknown && (0..8).contains(&eff) {
                    return RaiSafeReport {
                        func_rva,
                        rai_safe: false,
                        reason: RaiUnsafeReason::EscapedReturnSlotAddress { rva },
                        ret_sites,
                        min_rsp_delta,
                    };
                }
                if has_call {
                    if let Some(bit) = reg_arg_bit(ins.op0_register()) {
                        if eff >= -8 {
                            st.escaped_stack_ptr_reg_mask |= 1u16 << bit;
                        }
                    }
                }
            }
        }

        if m == Mnemonic::Call {
            if ins.op0_kind() != OpKind::NearBranch64 && st.escaped_stack_ptr_reg_mask != 0 {
                return RaiSafeReport {
                    func_rva,
                    rai_safe: false,
                    reason: RaiUnsafeReason::EscapedReturnSlotAddress { rva },
                    ret_sites,
                    min_rsp_delta,
                };
            }
            st.escaped_stack_ptr_reg_mask = 0;
        }

        // Track RSP & RBP frame pointer modifications.
        match m {
            Mnemonic::Push => {
                st.rsp_delta -= 8;
                min_rsp_delta = min_rsp_delta.min(st.rsp_delta);
            }
            Mnemonic::Pop => {
                if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RBP {
                    st.rbp_is_frame_ptr = false;
                }
                st.rsp_delta += 8;
            }
            Mnemonic::Mov
                if ins.op0_kind() == OpKind::Register
                    && matches!(ins.op0_register(), Register::EAX | Register::RAX) =>
            {
                if matches!(
                    ins.op1_kind(),
                    OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate32to64
                ) {
                    st.last_rax_imm = Some(ins.immediate64() as i64);
                } else {
                    st.last_rax_imm = None;
                }
            }
            Mnemonic::Sub if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RSP => {
                if matches!(
                    ins.op1_kind(),
                    OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate8 | OpKind::Immediate32
                ) {
                    st.rsp_delta -= ins.immediate64() as i64;
                    min_rsp_delta = min_rsp_delta.min(st.rsp_delta);
                } else if ins.op1_kind() == OpKind::Register && ins.op1_register() == Register::RAX {
                    if let Some(imm) = st.last_rax_imm {
                        st.rsp_delta -= imm;
                        min_rsp_delta = min_rsp_delta.min(st.rsp_delta);
                        st.last_rax_imm = None;
                    } else {
                        st.rsp_unknown = true;
                    }
                } else {
                    st.rsp_unknown = true;
                }
            }
            Mnemonic::Add if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RSP => {
                if matches!(
                    ins.op1_kind(),
                    OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate8 | OpKind::Immediate32
                ) {
                    st.rsp_delta += ins.immediate64() as i64;
                } else {
                    st.rsp_unknown = true;
                }
            }
            Mnemonic::And if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RSP => {
                // Dynamic stack realignment (`and rsp, -32`) makes rsp_delta unknown until restored from rbp
                st.rsp_unknown = true;
            }
            Mnemonic::Lea if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RSP => {
                let base = ins.memory_base();
                let disp = ins.memory_displacement64() as i64;
                if base == Register::RSP && ins.memory_index() == Register::None {
                    st.rsp_delta += disp;
                    min_rsp_delta = min_rsp_delta.min(st.rsp_delta);
                } else if base == Register::RBP && st.rbp_is_frame_ptr && ins.memory_index() == Register::None {
                    st.rsp_delta = st.rbp_delta + disp;
                    st.rsp_unknown = false;
                } else {
                    st.rsp_unknown = true;
                }
            }
            Mnemonic::Lea if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RBP => {
                let base = ins.memory_base();
                let disp = ins.memory_displacement64() as i64;
                if base == Register::RSP && ins.memory_index() == Register::None && !st.rsp_unknown {
                    st.rbp_is_frame_ptr = true;
                    st.rbp_delta = st.rsp_delta + disp;
                } else {
                    st.rbp_is_frame_ptr = false;
                }
            }
            Mnemonic::Mov if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RBP => {
                if ins.op1_kind() == OpKind::Register && ins.op1_register() == Register::RSP && !st.rsp_unknown {
                    st.rbp_is_frame_ptr = true;
                    st.rbp_delta = st.rsp_delta;
                } else {
                    st.rbp_is_frame_ptr = false;
                }
            }
            Mnemonic::Mov if ins.op0_kind() == OpKind::Register && ins.op0_register() == Register::RSP => {
                if ins.op1_kind() == OpKind::Register && ins.op1_register() == Register::RBP && st.rbp_is_frame_ptr {
                    st.rsp_delta = st.rbp_delta;
                    st.rsp_unknown = false;
                } else {
                    return RaiSafeReport {
                        func_rva,
                        rai_safe: false,
                        reason: RaiUnsafeReason::UnknownRspModification { rva },
                        ret_sites,
                        min_rsp_delta,
                    };
                }
            }
            Mnemonic::Leave => {
                if st.rbp_is_frame_ptr {
                    st.rsp_delta = st.rbp_delta + 8;
                    st.rbp_is_frame_ptr = false;
                    st.rsp_unknown = false;
                } else {
                    st.rsp_unknown = true;
                }
            }
            Mnemonic::Jmp => {
                if ins.op0_kind() == OpKind::Register || ins.op0_kind() == OpKind::Memory {
                    if st.rsp_unknown {
                        return RaiSafeReport {
                            func_rva,
                            rai_safe: false,
                            reason: RaiUnsafeReason::IndirectTailJump { rva },
                            ret_sites,
                            min_rsp_delta,
                        };
                    }
                }
            }
            Mnemonic::Ret => {
                ret_sites += 1;
                if st.rsp_unknown {
                    return RaiSafeReport {
                        func_rva,
                        rai_safe: false,
                        reason: RaiUnsafeReason::UnknownRspModification { rva },
                        ret_sites,
                        min_rsp_delta,
                    };
                }
                if st.rsp_delta != 0 {
                    return RaiSafeReport {
                        func_rva,
                        rai_safe: false,
                        reason: RaiUnsafeReason::UnbalancedRspAtRet { rva, rsp_delta: st.rsp_delta },
                        ret_sites,
                        min_rsp_delta,
                    };
                }
            }
            _ => {}
        }

        // Propagate along CFG edges
        match ins.flow_control() {
            FlowControl::Return | FlowControl::Exception => {
                // Terminal: do not fall through
            }
            FlowControl::UnconditionalBranch => {
                if ins.op0_kind() == OpKind::NearBranch64 {
                    let tgt = ins.near_branch_target().saturating_sub(image_base) as u32;
                    if tgt >= func_rva && tgt < func_end_rva {
                        if let Some(&t_idx) = rva_to_idx.get(&tgt) {
                            wl.push_back((t_idx, st));
                        }
                    }
                }
            }
            FlowControl::ConditionalBranch => {
                wl.push_back((idx + 1, st));
                if ins.op0_kind() == OpKind::NearBranch64 {
                    let tgt = ins.near_branch_target().saturating_sub(image_base) as u32;
                    if tgt >= func_rva && tgt < func_end_rva {
                        if let Some(&t_idx) = rva_to_idx.get(&tgt) {
                            wl.push_back((t_idx, st));
                        }
                    }
                }
            }
            FlowControl::IndirectBranch => {
                // Switch table / indirect tail jump: do not fall through linearly
            }
            _ => {
                wl.push_back((idx + 1, st));
            }
        }
    }

    RaiSafeReport {
        func_rva,
        rai_safe: true,
        reason: RaiUnsafeReason::Safe,
        ret_sites,
        min_rsp_delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win64_normal_function_with_home_space_is_rai_safe() {
        // mov [rsp+8], rcx; push rbx; sub rsp, 0x20; mov [rsp+0x10], rdx; add rsp, 0x20; pop rbx; ret
        let code: &[u8] = &[
            0x48, 0x89, 0x4C, 0x24, 0x08, // mov [rsp+8], rcx (home space -> safe!)
            0x53,                         // push rbx
            0x48, 0x83, 0xEC, 0x20,       // sub rsp, 0x20
            0x48, 0x89, 0x54, 0x24, 0x10, // mov [rsp+0x10], rdx
            0x48, 0x83, 0xC4, 0x20,       // add rsp, 0x20
            0x5B,                         // pop rbx
            0xC3,                         // ret
        ];
        let rep = analyze_rai_safe(code, 0x14000_0000, 0x1000);
        assert!(rep.rai_safe, "expected rai_safe=true, got {:?}", rep);
        assert_eq!(rep.ret_sites, 1);
    }

    #[test]
    fn multi_epilogue_early_return_is_rai_safe() {
        // sub rsp, 0x28; test rcx, rcx; jz .early; mov eax, 1; add rsp, 0x28; ret; .early: xor eax, eax; add rsp, 0x28; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28 (4B)
            0x48, 0x85, 0xC9,       // test rcx, rcx (3B)
            0x74, 0x0A,             // je +10 -> offset 19 (2B)
            0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (5B)
            0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28 (4B)
            0xC3,                   // ret (1B)
            0x31, 0xC0,             // .early: xor eax, eax (2B)
            0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28 (4B)
            0xC3,                   // ret (1B)
        ];
        let rep = analyze_rai_safe(code, 0x14000_0000, 0x1000);
        assert!(rep.rai_safe, "multi-epilogue function should be rai_safe=true, got {:?}", rep);
        assert_eq!(rep.ret_sites, 2);
    }

    #[test]
    fn adversarial_return_slot_overwrite_is_rejected() {
        // mov [rsp], rcx; ret (ROP / return-address rewrite!)
        let code: &[u8] = &[
            0x48, 0x89, 0x0C, 0x24, // mov [rsp], rcx
            0xC3,                   // ret
        ];
        let rep = analyze_rai_safe(code, 0x14000_0000, 0x2000);
        assert!(!rep.rai_safe);
        assert!(matches!(rep.reason, RaiUnsafeReason::ReturnSlotOverwritten { disp: 0, .. }));
    }

    #[test]
    fn adversarial_escaped_return_slot_lea_is_rejected() {
        // sub rsp, 0x20; lea rcx, [rsp+0x20]; call rax; add rsp, 0x20; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xEC, 0x20,       // sub rsp, 0x20
            0x48, 0x8D, 0x4C, 0x24, 0x20, // lea rcx, [rsp+0x20] -> points directly at [rsp_entry]!
            0xFF, 0xD0,                   // call rax
            0x48, 0x83, 0xC4, 0x20,       // add rsp, 0x20
            0xC3,                         // ret
        ];
        let rep = analyze_rai_safe(code, 0x14000_0000, 0x3000);
        assert!(!rep.rai_safe);
        assert!(matches!(rep.reason, RaiUnsafeReason::EscapedReturnSlotAddress { .. }));
    }

    #[test]
    fn adversarial_stack_pivot_is_rejected() {
        // mov rsp, rcx; ret (longjmp / fiber switch!)
        let code: &[u8] = &[
            0x48, 0x89, 0xCC, // mov rsp, rcx
            0xC3,             // ret
        ];
        let rep = analyze_rai_safe(code, 0x14000_0000, 0x4000);
        assert!(!rep.rai_safe);
        assert!(matches!(rep.reason, RaiUnsafeReason::UnknownRspModification { .. }));
    }
}
