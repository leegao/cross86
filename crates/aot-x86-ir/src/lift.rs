//! Stage A & core Stage B `iced-x86 -> x86-SSA` lifter (`lift.rs`, Phase 4.2).
//!
//! Lifts x86-64 machine code directly into pruned SSA (`X86Function`) with:
//! - Symbolic lazy flags (`Cmp`, `Test`, `Alu`, `Shift`, `EvalCond`)
//! - Exact x86-64 partial-register semantics (8/16-bit `InsertSubReg` preserves
//!   upper bits; 32-bit writes zero-extend to 64 bits)
//! - Shift-by-0 flag preservation (`Shift.prev_flags`)
//! - First-class CISC `AddrExpr` preserving `gs:` TEB and `.rdata` provenance
//! - Multi-block CFG construction with pruned SSA phis (including loop back-edges)

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};

use crate::ir::{
    AddrExpr, AluKind, BasicBlock, BlockId, CondCode, DeoptState, FlagPhiNode, FlagTokenId, Gpr,
    MemOrder, MemProvenance, MemType, PhiNode, Terminator, ValueId, Width, X86Function, X86Inst,
    X86Op,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftError {
    EmptyCode,
    InvalidInstruction { rip: u64 },
    UnsupportedMnemonic { rip: u64, mnemonic: Mnemonic },
    UnsupportedOperand { rip: u64, detail: String },
}

/// Optional read-only PE section address ranges `[start_va, end_va)` for Layer-3 `.rdata` tagging.
#[derive(Debug, Clone, Default)]
pub struct LiftConfig {
    pub rdata_ranges: Vec<(u64, u64)>,
}

impl LiftConfig {
    fn classify_rip_addr(&self, va: u64) -> MemProvenance {
        for &(start, end) in &self.rdata_ranges {
            if va >= start && va < end {
                return MemProvenance::ImmutableRdata {
                    section_rva: (va - start) as u32,
                };
            }
        }
        MemProvenance::HeapOrGlobal
    }
}

/// Decodes a register into `(Gpr, Width, is_high8)`.
fn decode_gpr(reg: Register) -> Option<(Gpr, Width, bool)> {
    use Register::*;
    let (gpr, w, hi) = match reg {
        RAX => (Gpr::Rax, Width::W64, false),
        EAX => (Gpr::Rax, Width::W32, false),
        AX => (Gpr::Rax, Width::W16, false),
        AL => (Gpr::Rax, Width::W8, false),
        AH => (Gpr::Rax, Width::W8, true),

        RCX => (Gpr::Rcx, Width::W64, false),
        ECX => (Gpr::Rcx, Width::W32, false),
        CX => (Gpr::Rcx, Width::W16, false),
        CL => (Gpr::Rcx, Width::W8, false),
        CH => (Gpr::Rcx, Width::W8, true),

        RDX => (Gpr::Rdx, Width::W64, false),
        EDX => (Gpr::Rdx, Width::W32, false),
        DX => (Gpr::Rdx, Width::W16, false),
        DL => (Gpr::Rdx, Width::W8, false),
        DH => (Gpr::Rdx, Width::W8, true),

        RBX => (Gpr::Rbx, Width::W64, false),
        EBX => (Gpr::Rbx, Width::W32, false),
        BX => (Gpr::Rbx, Width::W16, false),
        BL => (Gpr::Rbx, Width::W8, false),
        BH => (Gpr::Rbx, Width::W8, true),

        RSP => (Gpr::Rsp, Width::W64, false),
        ESP => (Gpr::Rsp, Width::W32, false),
        SP => (Gpr::Rsp, Width::W16, false),
        SPL => (Gpr::Rsp, Width::W8, false),

        RBP => (Gpr::Rbp, Width::W64, false),
        EBP => (Gpr::Rbp, Width::W32, false),
        BP => (Gpr::Rbp, Width::W16, false),
        BPL => (Gpr::Rbp, Width::W8, false),

        RSI => (Gpr::Rsi, Width::W64, false),
        ESI => (Gpr::Rsi, Width::W32, false),
        SI => (Gpr::Rsi, Width::W16, false),
        SIL => (Gpr::Rsi, Width::W8, false),

        RDI => (Gpr::Rdi, Width::W64, false),
        EDI => (Gpr::Rdi, Width::W32, false),
        DI => (Gpr::Rdi, Width::W16, false),
        DIL => (Gpr::Rdi, Width::W8, false),

        R8 => (Gpr::R8, Width::W64, false),
        R8D => (Gpr::R8, Width::W32, false),
        R8W => (Gpr::R8, Width::W16, false),
        R8L => (Gpr::R8, Width::W8, false),

        R9 => (Gpr::R9, Width::W64, false),
        R9D => (Gpr::R9, Width::W32, false),
        R9W => (Gpr::R9, Width::W16, false),
        R9L => (Gpr::R9, Width::W8, false),

        R10 => (Gpr::R10, Width::W64, false),
        R10D => (Gpr::R10, Width::W32, false),
        R10W => (Gpr::R10, Width::W16, false),
        R10L => (Gpr::R10, Width::W8, false),

        R11 => (Gpr::R11, Width::W64, false),
        R11D => (Gpr::R11, Width::W32, false),
        R11W => (Gpr::R11, Width::W16, false),
        R11L => (Gpr::R11, Width::W8, false),

        R12 => (Gpr::R12, Width::W64, false),
        R12D => (Gpr::R12, Width::W32, false),
        R12W => (Gpr::R12, Width::W16, false),
        R12L => (Gpr::R12, Width::W8, false),

        R13 => (Gpr::R13, Width::W64, false),
        R13D => (Gpr::R13, Width::W32, false),
        R13W => (Gpr::R13, Width::W16, false),
        R13L => (Gpr::R13, Width::W8, false),

        R14 => (Gpr::R14, Width::W64, false),
        R14D => (Gpr::R14, Width::W32, false),
        R14W => (Gpr::R14, Width::W16, false),
        R14L => (Gpr::R14, Width::W8, false),

        R15 => (Gpr::R15, Width::W64, false),
        R15D => (Gpr::R15, Width::W32, false),
        R15W => (Gpr::R15, Width::W16, false),
        R15L => (Gpr::R15, Width::W8, false),

        _ => return Option::None,
    };
    Some((gpr, w, hi))
}

fn jcc_to_cond(m: Mnemonic) -> Option<CondCode> {
    use Mnemonic::*;
    Some(match m {
        Jo => CondCode::O,
        Jno => CondCode::No,
        Jb => CondCode::B,
        Jae => CondCode::Ae,
        Je => CondCode::E,
        Jne => CondCode::Ne,
        Jbe => CondCode::Be,
        Ja => CondCode::A,
        Js => CondCode::S,
        Jns => CondCode::Ns,
        Jp => CondCode::P,
        Jnp => CondCode::Np,
        Jl => CondCode::L,
        Jge => CondCode::Ge,
        Jle => CondCode::Le,
        Jg => CondCode::G,
        _ => return None,
    })
}

fn cmov_to_cond(m: Mnemonic) -> Option<CondCode> {
    use Mnemonic::*;
    Some(match m {
        Cmovo => CondCode::O,
        Cmovno => CondCode::No,
        Cmovb => CondCode::B,
        Cmovae => CondCode::Ae,
        Cmove => CondCode::E,
        Cmovne => CondCode::Ne,
        Cmovbe => CondCode::Be,
        Cmova => CondCode::A,
        Cmovs => CondCode::S,
        Cmovns => CondCode::Ns,
        Cmovp => CondCode::P,
        Cmovnp => CondCode::Np,
        Cmovl => CondCode::L,
        Cmovge => CondCode::Ge,
        Cmovle => CondCode::Le,
        Cmovg => CondCode::G,
        _ => return None,
    })
}

fn setcc_to_cond(m: Mnemonic) -> Option<CondCode> {
    use Mnemonic::*;
    Some(match m {
        Seto => CondCode::O,
        Setno => CondCode::No,
        Setb => CondCode::B,
        Setae => CondCode::Ae,
        Sete => CondCode::E,
        Setne => CondCode::Ne,
        Setbe => CondCode::Be,
        Seta => CondCode::A,
        Sets => CondCode::S,
        Setns => CondCode::Ns,
        Setp => CondCode::P,
        Setnp => CondCode::Np,
        Setl => CondCode::L,
        Setge => CondCode::Ge,
        Setle => CondCode::Le,
        Setg => CondCode::G,
        _ => return None,
    })
}

fn width_to_mem_type(w: Width) -> MemType {
    match w {
        Width::W8 => MemType::I8,
        Width::W16 => MemType::I16,
        Width::W32 => MemType::I32,
        Width::W64 => MemType::I64,
    }
}

fn mem_size_to_width(sz: u32) -> Option<Width> {
    match sz {
        1 => Some(Width::W8),
        2 => Some(Width::W16),
        4 => Some(Width::W32),
        8 => Some(Width::W64),
        _ => None,
    }
}

struct SsaBuilder<'a> {
    func: X86Function,
    cfg: &'a LiftConfig,
    /// Per-block end-of-block GPR values (used to wire phis after all blocks are lifted).
    block_out_gpr: BTreeMap<BlockId, BTreeMap<Gpr, ValueId>>,
    block_out_flags: BTreeMap<BlockId, FlagTokenId>,
    /// Per-block entry placeholder phis (pruned if trivial/unused).
    block_in_gpr: BTreeMap<BlockId, BTreeMap<Gpr, ValueId>>,
    block_in_flags: BTreeMap<BlockId, FlagTokenId>,
    /// Current block state during lifting.
    cur_gpr: BTreeMap<Gpr, ValueId>,
    cur_flags: FlagTokenId,
    cur_insts: Vec<X86Inst>,
}

impl<'a> SsaBuilder<'a> {
    fn emit(
        &mut self,
        dst_width: Option<Width>,
        with_flag: bool,
        op: X86Op,
        rip: u64,
    ) -> (Option<ValueId>, Option<FlagTokenId>) {
        let dst = dst_width.map(|_| self.func.alloc_value());
        let fdef = if with_flag {
            let f = self.func.alloc_flag();
            self.cur_flags = f;
            Some(f)
        } else {
            None
        };
        self.cur_insts.push(X86Inst {
            dst,
            dst_width,
            flag_def: fdef,
            op,
            guest_rip: rip,
        });
        (dst, fdef)
    }

    fn emit_const(&mut self, w: Width, val: u64, rip: u64) -> ValueId {
        let id = self.func.alloc_value();
        self.cur_insts.push(X86Inst {
            dst: Some(id),
            dst_width: Some(w),
            flag_def: None,
            op: X86Op::Const(w, val & w.mask()),
            guest_rip: rip,
        });
        id
    }

    fn read_gpr_full(&self, g: Gpr) -> ValueId {
        self.cur_gpr[&g]
    }

    fn read_reg(&mut self, reg: Register, rip: u64) -> Result<(ValueId, Width), LiftError> {
        let Some((gpr, w, hi8)) = decode_gpr(reg) else {
            return Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("unsupported register {reg:?}"),
            });
        };
        let full = self.read_gpr_full(gpr);
        if w == Width::W64 {
            return Ok((full, Width::W64));
        }
        if hi8 {
            // Extract bits [15:8]: (full >> 8) & 0xff
            let c8 = self.emit_const(Width::W8, 8, rip);
            let shifted = self.func.alloc_value();
            self.cur_insts.push(X86Inst {
                dst: Some(shifted),
                dst_width: Some(Width::W64),
                flag_def: None,
                op: X86Op::Shift {
                    kind: AluKind::Shr,
                    width: Width::W64,
                    val: full,
                    count: c8,
                    prev_flags: None,
                    flag_needed: false,
                },
                guest_rip: rip,
            });
            let tr = self.func.alloc_value();
            self.cur_insts.push(X86Inst {
                dst: Some(tr),
                dst_width: Some(Width::W8),
                flag_def: None,
                op: X86Op::Trunc(Width::W8, shifted),
                guest_rip: rip,
            });
            return Ok((tr, Width::W8));
        }
        let tr = self.func.alloc_value();
        self.cur_insts.push(X86Inst {
            dst: Some(tr),
            dst_width: Some(w),
            flag_def: None,
            op: X86Op::Trunc(w, full),
            guest_rip: rip,
        });
        Ok((tr, w))
    }

    /// Writes a value to an architectural register following exact x86-64 rules:
    /// - 64-bit: replaces full register.
    /// - 32-bit: zero-extends to 64-bit!
    /// - 16-bit / 8-bit (`al`, `ah`): preserves upper bits via `InsertSubReg`!
    fn write_reg(&mut self, reg: Register, val: ValueId, rip: u64) -> Result<(), LiftError> {
        let Some((gpr, w, hi8)) = decode_gpr(reg) else {
            return Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("unsupported dst register {reg:?}"),
            });
        };
        let new_full = match w {
            Width::W64 => val,
            Width::W32 => {
                let z = self.func.alloc_value();
                self.cur_insts.push(X86Inst {
                    dst: Some(z),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::Zext(Width::W64, val),
                    guest_rip: rip,
                });
                z
            }
            Width::W16 | Width::W8 => {
                let prev_full = self.read_gpr_full(gpr);
                let ins = self.func.alloc_value();
                self.cur_insts.push(X86Inst {
                    dst: Some(ins),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::InsertSubReg {
                        dst_full: prev_full,
                        src: val,
                        width: w,
                        high8: hi8,
                    },
                    guest_rip: rip,
                });
                ins
            }
        };
        self.cur_gpr.insert(gpr, new_full);
        Ok(())
    }

    fn build_mem_addr(&mut self, inst: &Instruction) -> Result<(AddrExpr, MemProvenance), LiftError> {
        let rip = inst.ip();
        let seg_gs = inst.segment_prefix() == Register::GS;
        if inst.is_ip_rel_memory_operand() {
            let va = inst.ip_rel_memory_address();
            let prov = if seg_gs {
                MemProvenance::ThreadLocalGs
            } else {
                self.cfg.classify_rip_addr(va)
            };
            return Ok((
                AddrExpr {
                    base: None,
                    index: None,
                    disp: va as i64,
                    seg_gs,
                },
                prov,
            ));
        }

        let base = if inst.memory_base() != Register::None {
            let (b_val, _) = self.read_reg(inst.memory_base(), rip)?;
            Some(b_val)
        } else {
            None
        };
        let index = if inst.memory_index() != Register::None {
            let (i_val, _) = self.read_reg(inst.memory_index(), rip)?;
            let scale = inst.memory_index_scale() as u8;
            Some((i_val, scale))
        } else {
            None
        };
        let disp = inst.memory_displacement64() as i64;
        let prov = if seg_gs {
            MemProvenance::ThreadLocalGs
        } else {
            MemProvenance::HeapOrGlobal
        };
        Ok((
            AddrExpr {
                base,
                index,
                disp,
                seg_gs,
            },
            prov,
        ))
    }

    fn read_operand(
        &mut self,
        inst: &Instruction,
        op_idx: u32,
        expected_w: Width,
    ) -> Result<ValueId, LiftError> {
        let rip = inst.ip();
        match inst.op_kind(op_idx) {
            OpKind::Register => {
                let (v, _) = self.read_reg(inst.op_register(op_idx), rip)?;
                Ok(v)
            }
            OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                let imm = inst.immediate(op_idx);
                Ok(self.emit_const(expected_w, imm, rip))
            }
            OpKind::Memory => {
                let (addr, prov) = self.build_mem_addr(inst)?;
                let (dst, _) = self.emit(
                    Some(expected_w),
                    false,
                    X86Op::Load {
                        ty: width_to_mem_type(expected_w),
                        addr,
                        prov,
                        order: MemOrder::TsoAcquire,
                    },
                    rip,
                );
                Ok(dst.unwrap_or_else(|| self.emit_const(expected_w, 0, rip)))
            }
            other => Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("unsupported op kind {other:?}"),
            }),
        }
    }

    fn operand_width(&self, inst: &Instruction, op_idx: u32) -> Result<Width, LiftError> {
        let rip = inst.ip();
        match inst.op_kind(op_idx) {
            OpKind::Register => {
                let Some((_, w, _)) = decode_gpr(inst.op_register(op_idx)) else {
                    return Err(LiftError::UnsupportedOperand {
                        rip,
                        detail: format!("non-GPR register {:?}", inst.op_register(op_idx)),
                    });
                };
                Ok(w)
            }
            OpKind::Memory => mem_size_to_width(inst.memory_size().size() as u32).ok_or_else(|| {
                LiftError::UnsupportedOperand {
                    rip,
                    detail: format!("unsupported mem size {:?}", inst.memory_size()),
                }
            }),
            OpKind::Immediate8 | OpKind::Immediate8_2nd => Ok(Width::W8),
            OpKind::Immediate16 | OpKind::Immediate8to16 => Ok(Width::W16),
            OpKind::Immediate32 | OpKind::Immediate8to32 => Ok(Width::W32),
            OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => Ok(Width::W64),
            other => Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("cannot determine width of {other:?}"),
            }),
        }
    }

    fn write_operand(
        &mut self,
        inst: &Instruction,
        op_idx: u32,
        w: Width,
        val: ValueId,
    ) -> Result<(), LiftError> {
        let rip = inst.ip();
        match inst.op_kind(op_idx) {
            OpKind::Register => self.write_reg(inst.op_register(op_idx), val, rip),
            OpKind::Memory => {
                let (addr, prov) = self.build_mem_addr(inst)?;
                self.emit(
                    None,
                    false,
                    X86Op::Store {
                        ty: width_to_mem_type(w),
                        addr,
                        val,
                        prov,
                        order: MemOrder::TsoRelease,
                    },
                    rip,
                );
                Ok(())
            }
            other => Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("cannot write to operand {other:?}"),
            }),
        }
    }

    fn snapshot_deopt(&self, guest_rip: u64) -> DeoptState {
        let live_gprs = Gpr::ALL.iter().map(|&g| (g, self.cur_gpr[&g])).collect();
        DeoptState {
            guest_rip,
            live_gprs,
            live_flags: Some(self.cur_flags),
        }
    }
}

/// Lifts a contiguous x86-64 function's raw bytes into a verified `X86Function`.
pub fn lift_function(
    name: impl Into<String>,
    entry_rip: u64,
    bytes: &[u8],
    cfg: &LiftConfig,
) -> Result<X86Function, LiftError> {
    if bytes.is_empty() {
        return Err(LiftError::EmptyCode);
    }

    // 1. Decode all instructions in linear order.
    let mut decoder = Decoder::with_ip(64, bytes, entry_rip, DecoderOptions::NONE);
    let mut decoded: Vec<Instruction> = Vec::new();
    while decoder.can_decode() {
        let inst = decoder.decode();
        if inst.is_invalid() {
            return Err(LiftError::InvalidInstruction { rip: inst.ip() });
        }
        decoded.push(inst);
    }
    if decoded.is_empty() {
        return Err(LiftError::EmptyCode);
    }
    let end_rip = entry_rip + bytes.len() as u64;

    // 2. Discover basic-block leaders.
    let mut leaders: BTreeSet<u64> = BTreeSet::new();
    leaders.insert(entry_rip);
    for inst in &decoded {
        let m = inst.mnemonic();
        if jcc_to_cond(m).is_some() || m == Mnemonic::Jmp {
            if matches!(
                inst.op_kind(0),
                OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
            ) {
                let target = inst.near_branch_target();
                if target >= entry_rip && target < end_rip {
                    leaders.insert(target);
                }
            }
            if inst.next_ip() < end_rip {
                leaders.insert(inst.next_ip());
            }
        } else if m == Mnemonic::Ret {
            if inst.next_ip() < end_rip {
                leaders.insert(inst.next_ip());
            }
        }
    }

    // Partition decoded instructions into basic blocks indexed by BlockId(0..N).
    let leader_list: Vec<u64> = leaders.into_iter().collect();
    let rip_to_bb: BTreeMap<u64, BlockId> = leader_list
        .iter()
        .enumerate()
        .map(|(i, &rip)| (rip, BlockId(i as u32)))
        .collect();

    let mut bb_insts: Vec<(BlockId, u64, Vec<Instruction>)> = Vec::new();
    for (idx, &leader_rip) in leader_list.iter().enumerate() {
        let next_leader = leader_list.get(idx + 1).copied().unwrap_or(end_rip);
        let slice: Vec<Instruction> = decoded
            .iter()
            .copied()
            .filter(|i| i.ip() >= leader_rip && i.ip() < next_leader)
            .collect();
        if !slice.is_empty() {
            bb_insts.push((BlockId(idx as u32), leader_rip, slice));
        }
    }

    // 3. Allocate entry GPRs / Flags in BlockId(0), and entry phi placeholders for blocks > 0.
    let mut builder = SsaBuilder {
        func: X86Function::new(name, entry_rip),
        cfg,
        block_out_gpr: BTreeMap::new(),
        block_out_flags: BTreeMap::new(),
        block_in_gpr: BTreeMap::new(),
        block_in_flags: BTreeMap::new(),
        cur_gpr: BTreeMap::new(),
        cur_flags: FlagTokenId(0),
        cur_insts: Vec::new(),
    };

    for (bb_id, _, _) in &bb_insts {
        let mut in_gprs = BTreeMap::new();
        for g in Gpr::ALL {
            in_gprs.insert(g, builder.func.alloc_value());
        }
        let in_fl = builder.func.alloc_flag();
        builder.block_in_gpr.insert(*bb_id, in_gprs);
        builder.block_in_flags.insert(*bb_id, in_fl);
    }

    // 4. Lift each basic block.
    for (bb_pos, (bb_id, bb_rip, insts)) in bb_insts.iter().enumerate() {
        builder.cur_insts.clear();
        builder.cur_gpr = builder.block_in_gpr[bb_id].clone();
        builder.cur_flags = builder.block_in_flags[bb_id];

        // Entry block defines architectural entry GPRs & EntryFlags.
        if *bb_id == BlockId(0) {
            for g in Gpr::ALL {
                let v = builder.cur_gpr[&g];
                builder.cur_insts.push(X86Inst {
                    dst: Some(v),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::EntryGpr(g),
                    guest_rip: *bb_rip,
                });
            }
            builder.cur_insts.push(X86Inst {
                dst: None,
                dst_width: None,
                flag_def: Some(builder.cur_flags),
                op: X86Op::EntryFlags,
                guest_rip: *bb_rip,
            });
        }

        let mut term: Option<Terminator> = None;

        for inst in insts {
            let rip = inst.ip();
            let m = inst.mnemonic();

            if let Some(cc) = jcc_to_cond(m) {
                let (cond_v, _) = builder.emit(
                    Some(Width::W8),
                    false,
                    X86Op::EvalCond {
                        cc,
                        flags: builder.cur_flags,
                    },
                    rip,
                );
                let target_rip = inst.near_branch_target();
                let fallthrough_rip = inst.next_ip();
                let then_bb = rip_to_bb.get(&target_rip).copied();
                let else_bb = rip_to_bb.get(&fallthrough_rip).copied();
                match (then_bb, else_bb) {
                    (Some(t), Some(e)) => {
                        term = Some(Terminator::CondBranch {
                            cond: cond_v.unwrap_or(ValueId(0)),
                            then_bb: t,
                            else_bb: e,
                        });
                    }
                    _ => {
                        let t_val = builder.emit_const(Width::W64, target_rip, rip);
                        let deopt = builder.snapshot_deopt(target_rip);
                        term = Some(Terminator::Deopt {
                            target_rip: t_val,
                            deopt,
                        });
                    }
                }
                break;
            }

            if let Some(cc) = cmov_to_cond(m) {
                let w = builder.operand_width(inst, 0)?;
                let (cond_v, _) = builder.emit(
                    Some(Width::W8),
                    false,
                    X86Op::EvalCond {
                        cc,
                        flags: builder.cur_flags,
                    },
                    rip,
                );
                let false_val = builder.read_operand(inst, 0, w)?;
                let true_val = builder.read_operand(inst, 1, w)?;
                let (sel, _) = builder.emit(
                    Some(w),
                    false,
                    X86Op::Select {
                        width: w,
                        cond: cond_v.unwrap_or(ValueId(0)),
                        true_val,
                        false_val,
                    },
                    rip,
                );
                builder.write_operand(inst, 0, w, sel.unwrap_or(false_val))?;
                continue;
            }

            if let Some(cc) = setcc_to_cond(m) {
                let (cond_v, _) = builder.emit(
                    Some(Width::W8),
                    false,
                    X86Op::EvalCond {
                        cc,
                        flags: builder.cur_flags,
                    },
                    rip,
                );
                builder.write_operand(inst, 0, Width::W8, cond_v.unwrap_or(ValueId(0)))?;
                continue;
            }

            match m {
                Mnemonic::Nop => {}
                Mnemonic::Mov => {
                    let w = builder.operand_width(inst, 0)?;
                    let src = builder.read_operand(inst, 1, w)?;
                    builder.write_operand(inst, 0, w, src)?;
                }
                Mnemonic::Movzx => {
                    let dst_w = builder.operand_width(inst, 0)?;
                    let src_w = builder.operand_width(inst, 1)?;
                    let src = builder.read_operand(inst, 1, src_w)?;
                    let (z, _) = builder.emit(Some(dst_w), false, X86Op::Zext(dst_w, src), rip);
                    builder.write_operand(inst, 0, dst_w, z.unwrap_or(src))?;
                }
                Mnemonic::Movsx | Mnemonic::Movsxd => {
                    let dst_w = builder.operand_width(inst, 0)?;
                    let src_w = builder.operand_width(inst, 1)?;
                    let src = builder.read_operand(inst, 1, src_w)?;
                    let (s, _) = builder.emit(Some(dst_w), false, X86Op::Sext(dst_w, src), rip);
                    builder.write_operand(inst, 0, dst_w, s.unwrap_or(src))?;
                }
                Mnemonic::Lea => {
                    let dst_w = builder.operand_width(inst, 0)?;
                    let (addr, _) = builder.build_mem_addr(inst)?;
                    let (ea, _) = builder.emit(Some(dst_w), false, X86Op::Lea(addr), rip);
                    builder.write_operand(inst, 0, dst_w, ea.unwrap_or(ValueId(0)))?;
                }
                Mnemonic::Add
                | Mnemonic::Sub
                | Mnemonic::Adc
                | Mnemonic::Sbb
                | Mnemonic::And
                | Mnemonic::Or
                | Mnemonic::Xor => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 0, w)?;
                    let rhs = builder.read_operand(inst, 1, w)?;
                    let kind = match m {
                        Mnemonic::Add => AluKind::Add,
                        Mnemonic::Sub => AluKind::Sub,
                        Mnemonic::Adc => AluKind::Adc,
                        Mnemonic::Sbb => AluKind::Sbb,
                        Mnemonic::And => AluKind::And,
                        Mnemonic::Or => AluKind::Or,
                        Mnemonic::Xor => AluKind::Xor,
                        _ => unreachable!(),
                    };
                    let carry_in = matches!(kind, AluKind::Adc | AluKind::Sbb)
                        .then_some(builder.cur_flags);
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap_or(lhs))?;
                }
                Mnemonic::Neg | Mnemonic::Not | Mnemonic::Inc | Mnemonic::Dec => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 0, w)?;
                    let (kind, sets_flags) = match m {
                        Mnemonic::Neg => (AluKind::Neg, true),
                        Mnemonic::Not => (AluKind::Not, false),
                        Mnemonic::Inc => (AluKind::Inc, true),
                        Mnemonic::Dec => (AluKind::Dec, true),
                        _ => unreachable!(),
                    };
                    let (res, _) = builder.emit(
                        Some(w),
                        sets_flags,
                        X86Op::Alu {
                            kind,
                            width: w,
                            lhs,
                            rhs: None,
                            carry_in: None,
                            flag_needed: sets_flags,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap_or(lhs))?;
                }
                Mnemonic::Shl
                | Mnemonic::Sal
                | Mnemonic::Shr
                | Mnemonic::Sar
                | Mnemonic::Rol
                | Mnemonic::Ror => {
                    let w = builder.operand_width(inst, 0)?;
                    let val = builder.read_operand(inst, 0, w)?;
                    let count = builder.read_operand(inst, 1, Width::W8)?;
                    let kind = match m {
                        Mnemonic::Shl | Mnemonic::Sal => AluKind::Shl,
                        Mnemonic::Shr => AluKind::Shr,
                        Mnemonic::Sar => AluKind::Sar,
                        Mnemonic::Rol => AluKind::Rol,
                        Mnemonic::Ror => AluKind::Ror,
                        _ => unreachable!(),
                    };
                    // Preserve previous flags when count == 0 (exact x86-64 semantics!).
                    let prev_flags = Some(builder.cur_flags);
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Shift {
                            kind,
                            width: w,
                            val,
                            count,
                            prev_flags,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap_or(val))?;
                }
                Mnemonic::Cmp => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 0, w)?;
                    let rhs = builder.read_operand(inst, 1, w)?;
                    builder.emit(None, true, X86Op::Cmp { width: w, lhs, rhs }, rip);
                }
                Mnemonic::Test => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 0, w)?;
                    let rhs = builder.read_operand(inst, 1, w)?;
                    builder.emit(None, true, X86Op::Test { width: w, lhs, rhs }, rip);
                }
                Mnemonic::Push => {
                    let val = builder.read_operand(inst, 0, Width::W64)?;
                    let rsp = builder.read_gpr_full(Gpr::Rsp);
                    let c8 = builder.emit_const(Width::W64, 8, rip);
                    let (new_rsp, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Sub,
                            width: Width::W64,
                            lhs: rsp,
                            rhs: Some(c8),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let nr = new_rsp.unwrap_or(rsp);
                    builder.cur_gpr.insert(Gpr::Rsp, nr);
                    builder.emit(
                        None,
                        false,
                        X86Op::Store {
                            ty: MemType::I64,
                            addr: AddrExpr::base_disp(nr, 0),
                            val,
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        rip,
                    );
                }
                Mnemonic::Pop => {
                    let rsp = builder.read_gpr_full(Gpr::Rsp);
                    let (val, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Load {
                            ty: MemType::I64,
                            addr: AddrExpr::base_disp(rsp, 0),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoAcquire,
                        },
                        rip,
                    );
                    let c8 = builder.emit_const(Width::W64, 8, rip);
                    let (new_rsp, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rsp,
                            rhs: Some(c8),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.cur_gpr.insert(Gpr::Rsp, new_rsp.unwrap_or(rsp));
                    builder.write_operand(inst, 0, Width::W64, val.unwrap_or(rsp))?;
                }
                Mnemonic::Jmp => {
                    if matches!(
                        inst.op_kind(0),
                        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                    ) {
                        let target = inst.near_branch_target();
                        if let Some(&tbb) = rip_to_bb.get(&target) {
                            term = Some(Terminator::Jump(tbb));
                        } else {
                            let tv = builder.emit_const(Width::W64, target, rip);
                            let deopt = builder.snapshot_deopt(target);
                            term = Some(Terminator::Deopt {
                                target_rip: tv,
                                deopt,
                            });
                        }
                    } else {
                        let tv = builder.read_operand(inst, 0, Width::W64)?;
                        let deopt = builder.snapshot_deopt(rip);
                        term = Some(Terminator::Deopt {
                            target_rip: tv,
                            deopt,
                        });
                    }
                    break;
                }
                Mnemonic::Ret => {
                    let rsp = builder.read_gpr_full(Gpr::Rsp);
                    let c8 = builder.emit_const(Width::W64, 8, rip);
                    let (new_rsp, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rsp,
                            rhs: Some(c8),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let ret_val = Some(builder.read_gpr_full(Gpr::Rax));
                    term = Some(Terminator::Ret {
                        ret_val,
                        rsp_out: new_rsp.unwrap_or(rsp),
                    });
                    break;
                }
                _ => {
                    return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                }
            }
        }

        let final_term = match term {
            Some(t) => t,
            None => {
                if let Some((next_bb, _, _)) = bb_insts.get(bb_pos + 1) {
                    Terminator::Jump(*next_bb)
                } else {
                    let tv = builder.emit_const(Width::W64, end_rip, *bb_rip);
                    let deopt = builder.snapshot_deopt(end_rip);
                    Terminator::Deopt {
                        target_rip: tv,
                        deopt,
                    }
                }
            }
        };

        builder.block_out_gpr.insert(*bb_id, builder.cur_gpr.clone());
        builder.block_out_flags.insert(*bb_id, builder.cur_flags);

        builder.func.blocks.push(BasicBlock {
            id: *bb_id,
            guest_rip: *bb_rip,
            phis: Vec::new(),
            flag_phis: Vec::new(),
            insts: std::mem::take(&mut builder.cur_insts),
            term: final_term,
        });
    }

    // 5. Wire SSA phis for all reachable non-entry blocks (using predecessor out-states).
    let reachable = crate::verify::reachable_blocks(&builder.func);
    let preds = builder.func.predecessors();
    for b in &mut builder.func.blocks {
        if b.id == BlockId(0) || !reachable.contains(&b.id) {
            continue;
        }
        let r_preds: Vec<BlockId> = preds
            .get(&b.id)
            .into_iter()
            .flatten()
            .copied()
            .filter(|p| reachable.contains(p))
            .collect();
        if r_preds.is_empty() {
            continue;
        }
        for g in Gpr::ALL {
            let dst = builder.block_in_gpr[&b.id][&g];
            let incoming: Vec<(BlockId, ValueId)> = r_preds
                .iter()
                .map(|&p| (p, builder.block_out_gpr[&p][&g]))
                .collect();
            b.phis.push(PhiNode {
                dst,
                width: Width::W64,
                incoming,
            });
        }
        let fdst = builder.block_in_flags[&b.id];
        let fincoming: Vec<(BlockId, FlagTokenId)> = r_preds
            .iter()
            .map(|&p| (p, builder.block_out_flags[&p]))
            .collect();
        b.flag_phis.push(FlagPhiNode {
            dst: fdst,
            incoming: fincoming,
        });
    }

    // Prune unused GPR phis to keep IR minimal & clean.
    prune_unused_phis(&mut builder.func);

    Ok(builder.func)
}

fn prune_unused_phis(func: &mut X86Function) {
    loop {
        let mut used: BTreeSet<ValueId> = BTreeSet::new();
        for b in &func.blocks {
            for inst in &b.insts {
                for v in inst.used_values() {
                    used.insert(v);
                }
            }
            for v in b.term.used_values() {
                used.insert(v);
            }
            for phi in &b.phis {
                for &(_, v) in &phi.incoming {
                    if v != phi.dst {
                        used.insert(v);
                    }
                }
            }
        }
        let mut removed = 0;
        for b in &mut func.blocks {
            let before = b.phis.len();
            b.phis.retain(|p| used.contains(&p.dst));
            removed += before - b.phis.len();
        }
        if removed == 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{self, tso_relax::TsoConfig};
    use crate::verify::{VerifyError, verify_function};

    /// AIO-Graphics-Test.exe 0x26590 pattern:
    ///   .Lloop:
    ///     add eax, 1       (83 c0 01)
    ///     cmp eax, edx     (39 d0)
    ///     jg  .Lloop       (7f f9)
    ///     ret              (c3)
    #[test]
    fn aio_0x26590_cross_bb_cmp_jg_lowers_cleanly_without_dead_flags() {
        let code: &[u8] = &[
            0x83, 0xc0, 0x01, // add eax, 1
            0x39, 0xd0, // cmp eax, edx
            0x7f, 0xf9, // jg -7 (back to 0x140026590)
            0xc3, // ret
        ];
        let mut func = lift_function("aio_26590", 0x140026590, code, &LiftConfig::default())
            .expect("lift failed");
        assert_eq!(verify_function(&func), Ok(()));

        let killed = passes::dead_flags::run(&mut func);
        assert!(killed >= 1, "add eax, 1 dead flags should be eliminated");
        assert_eq!(verify_function(&func), Ok(()));

        // Verify `add eax, 1` has `flag_needed == false` and `flag_def == None`,
        // while `cmp eax, edx` feeds `EvalCond(CondCode::G, ft)` directly.
        let mut saw_clean_add = false;
        let mut saw_cmp_eval_g = false;
        for b in &func.blocks {
            for inst in &b.insts {
                if let X86Op::Alu {
                    kind: AluKind::Add,
                    width: Width::W32,
                    flag_needed,
                    ..
                } = inst.op
                {
                    assert!(!flag_needed);
                    assert!(inst.flag_def.is_none());
                    saw_clean_add = true;
                }
                if let X86Op::EvalCond {
                    cc: CondCode::G, ..
                } = inst.op
                {
                    saw_cmp_eval_g = true;
                }
            }
        }
        assert!(saw_clean_add);
        assert!(saw_cmp_eval_g);
    }

    /// Partial 8-bit (`al`, `ah`) and 16-bit (`ax`) writes preserve upper bits via `InsertSubReg`,
    /// whereas 32-bit (`eax`) zero-extends to 64-bit (`Zext(W64, ...)`).
    #[test]
    fn partial_register_writes_and_32bit_zero_extension() {
        let code: &[u8] = &[
            0xb0, 0x42, // mov al, 0x42
            0xb4, 0x99, // mov ah, 0x99
            0x66, 0xb8, 0x34, 0x12, // mov ax, 0x1234
            0xb8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
            0xc3, // ret
        ];
        let func = lift_function("partial_regs", 0x1000, code, &LiftConfig::default())
            .expect("lift failed");
        assert_eq!(verify_function(&func), Ok(()));

        let insts = &func.blocks[0].insts;
        let has_al = insts.iter().any(|i| {
            matches!(
                i.op,
                X86Op::InsertSubReg {
                    width: Width::W8,
                    high8: false,
                    ..
                }
            )
        });
        let has_ah = insts.iter().any(|i| {
            matches!(
                i.op,
                X86Op::InsertSubReg {
                    width: Width::W8,
                    high8: true,
                    ..
                }
            )
        });
        let has_ax = insts.iter().any(|i| {
            matches!(
                i.op,
                X86Op::InsertSubReg {
                    width: Width::W16,
                    high8: false,
                    ..
                }
            )
        });
        let has_eax_zext = insts
            .iter()
            .any(|i| matches!(i.op, X86Op::Zext(Width::W64, _)));
        assert!(has_al && has_ah && has_ax && has_eax_zext);
    }

    /// Shift-by-0 flag preservation: `shl eax, cl` captures `prev_flags` when flags are live,
    /// and `dead_flags` clears `prev_flags` when flags are dead.
    #[test]
    fn shift_by_zero_preserves_prev_flags_and_eliminates_when_dead() {
        // cmp edx, 0; shl eax, cl; jz .done; mov eax, 1; .done: ret
        let code_live: &[u8] = &[
            0x83, 0xfa, 0x00, // cmp edx, 0
            0xd3, 0xe0, // shl eax, cl
            0x74, 0x05, // jz +5
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0xc3, // ret
        ];
        let mut f_live = lift_function("shift_live", 0x2000, code_live, &LiftConfig::default())
            .expect("lift failed");
        passes::dead_flags::run(&mut f_live);
        assert_eq!(verify_function(&f_live), Ok(()));
        let shift_live = f_live.blocks[0]
            .insts
            .iter()
            .find(|i| matches!(i.op, X86Op::Shift { .. }))
            .expect("shift inst");
        assert!(matches!(
            shift_live.op,
            X86Op::Shift {
                prev_flags: Some(_),
                flag_needed: true,
                ..
            }
        ));

        // Dead flags case: shl eax, cl; ret
        let code_dead: &[u8] = &[0xd3, 0xe0, 0xc3];
        let mut f_dead = lift_function("shift_dead", 0x2100, code_dead, &LiftConfig::default())
            .expect("lift failed");
        passes::dead_flags::run(&mut f_dead);
        assert_eq!(verify_function(&f_dead), Ok(()));
        let shift_dead = f_dead.blocks[0]
            .insts
            .iter()
            .find(|i| matches!(i.op, X86Op::Shift { .. }))
            .expect("shift inst");
        assert!(matches!(
            shift_dead.op,
            X86Op::Shift {
                prev_flags: None,
                flag_needed: false,
                ..
            }
        ));
    }

    /// 5-layer sound TSO relaxation + stack provenance + addr_fold + rdata + gs: TEB.
    #[test]
    fn five_layer_tso_relaxation_and_provenance_pipeline() {
        // sub rsp, 0x28          (48 83 ec 28)
        // mov [rsp+0x10], rcx    (48 89 4c 24 10)  -> Layer 2 non-escaping stack -> Relaxed
        // mov rax, gs:[0x30]     (65 48 8b 04 25 30 00 00 00) -> Layer 4 TEB -> Relaxed
        // mov rdx, [rip+0x1000]  (48 8b 15 00 10 00 00) -> Layer 3 .rdata -> Relaxed
        // mov r8, [rcx+r9*4+8]   (4e 8b 44 89 08) -> Heap -> stays TsoAcquire!
        // add rsp, 0x28          (48 83 c4 28)
        // ret                    (c3)
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0x4c, 0x24, 0x10, 0x65, 0x48, 0x8b, 0x04, 0x25,
            0x30, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x15, 0x00, 0x10, 0x00, 0x00, 0x4e, 0x8b, 0x44,
            0x89, 0x08, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ];
        let cfg = LiftConfig {
            rdata_ranges: vec![(0x140002000, 0x140004000)],
        };
        let mut func = lift_function("tso_layers", 0x140001000, code, &cfg).expect("lift failed");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(verify_function(&func), Ok(()));

        let mut saw_stack_relaxed = false;
        let mut saw_gs_relaxed = false;
        let mut saw_rdata_relaxed = false;
        let mut saw_heap_tso = false;

        for inst in &func.blocks[0].insts {
            match &inst.op {
                X86Op::Store {
                    prov:
                        MemProvenance::GuestStackFrame {
                            offset: Some(-0x18),
                            escapes: false,
                        },
                    order: MemOrder::Relaxed,
                    ..
                } => saw_stack_relaxed = true,
                X86Op::Load {
                    prov: MemProvenance::ThreadLocalGs,
                    order: MemOrder::Relaxed,
                    ..
                } => saw_gs_relaxed = true,
                X86Op::Load {
                    prov: MemProvenance::ImmutableRdata { .. },
                    order: MemOrder::Relaxed,
                    ..
                } => saw_rdata_relaxed = true,
                X86Op::Load {
                    prov: MemProvenance::HeapOrGlobal,
                    order: MemOrder::TsoAcquire,
                    addr,
                    ..
                } if addr.index.is_some() && addr.disp == 8 => saw_heap_tso = true,
                _ => {}
            }
        }
        assert!(saw_stack_relaxed, "expected non-escaping stack store Relaxed");
        assert!(saw_gs_relaxed, "expected gs: TEB load Relaxed");
        assert!(saw_rdata_relaxed, "expected .rdata RIP-rel load Relaxed");
        assert!(saw_heap_tso, "expected CISC heap load to remain TsoAcquire");
    }

    /// Escaping stack slot (`lea rdx, [rsp+0x10]; mov [rcx], rdx`) MUST stay strict TSO!
    #[test]
    fn escaping_stack_frame_stays_strict_tso() {
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0x48, 0x8d, 0x54, 0x24, 0x10, // lea rdx, [rsp+0x10]
            0x48, 0x89, 0x11, // mov [rcx], rdx (escapes stack ptr!)
            0x48, 0x89, 0x44, 0x24, 0x10, // mov [rsp+0x10], rax (must stay TsoRelease!)
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3, // ret
        ];
        let mut func =
            lift_function("stack_escape", 0x3000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(verify_function(&func), Ok(()));

        let stack_store = func.blocks[0]
            .insts
            .iter()
            .find(|i| {
                matches!(
                    i.op,
                    X86Op::Store {
                        prov: MemProvenance::GuestStackFrame { escapes: true, .. },
                        ..
                    }
                )
            })
            .expect("expected escaping stack store");
        assert!(matches!(
            stack_store.op,
            X86Op::Store {
                order: MemOrder::TsoRelease,
                ..
            }
        ));
    }

    /// Verifier catches store to ImmutableRdata and invalid address scale.
    #[test]
    fn verifier_rejects_store_to_rdata_and_bad_scale() {
        let mut f = X86Function::new("bad", 0x1000);
        let v0 = f.alloc_value();
        let v1 = f.alloc_value();
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst {
                    dst: Some(v0),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::EntryGpr(Gpr::Rsp),
                    guest_rip: 0x1000,
                },
                X86Inst {
                    dst: Some(v1),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::Const(Width::W64, 42),
                    guest_rip: 0x1000,
                },
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    op: X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr {
                            base: Some(v0),
                            index: Some((v1, 3)), // invalid scale 3!
                            disp: 0,
                            seg_gs: false,
                        },
                        val: v1,
                        prov: MemProvenance::ImmutableRdata { section_rva: 0 },
                        order: MemOrder::Relaxed,
                    },
                    guest_rip: 0x1000,
                },
            ],
            term: Terminator::Ret {
                ret_val: Some(v1),
                rsp_out: v0,
            },
        });
        let errs = verify_function(&f).expect_err("expected verifier error");
        assert!(errs.contains(&VerifyError::InvalidAddrScale {
            block: BlockId(0),
            scale: 3
        }));
        assert!(errs.contains(&VerifyError::StoreToImmutableRdata { block: BlockId(0) }));
    }

    /// Win64 flag clobber pass kills pre-call flags and rebinds post-call flag consumers.
    #[test]
    fn win64_flag_clobber_kills_pre_call_flags() {
        let mut f = X86Function::new("call_clobber", 0x4000);
        let rsp = f.alloc_value();
        let a = f.alloc_value();
        let b = f.alloc_value();
        let f_pre = f.alloc_flag();
        let cond = f.alloc_value();
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x4000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                X86Inst {
                    dst: Some(rsp),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::EntryGpr(Gpr::Rsp),
                    guest_rip: 0x4000,
                },
                X86Inst {
                    dst: Some(a),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::EntryGpr(Gpr::Rcx),
                    guest_rip: 0x4000,
                },
                X86Inst {
                    dst: Some(b),
                    dst_width: Some(Width::W64),
                    flag_def: None,
                    op: X86Op::EntryGpr(Gpr::Rdx),
                    guest_rip: 0x4000,
                },
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: Some(f_pre),
                    op: X86Op::Cmp {
                        width: Width::W64,
                        lhs: a,
                        rhs: b,
                    },
                    guest_rip: 0x4000,
                },
                X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: None,
                    op: X86Op::CallDirect {
                        target: crate::ir::FuncId(1),
                        args: vec![a],
                    },
                    guest_rip: 0x4003,
                },
                X86Inst {
                    dst: Some(cond),
                    dst_width: Some(Width::W8),
                    flag_def: None,
                    op: X86Op::EvalCond {
                        cc: CondCode::E,
                        flags: f_pre,
                    },
                    guest_rip: 0x4008,
                },
            ],
            term: Terminator::Ret {
                ret_val: Some(cond),
                rsp_out: rsp,
            },
        });
        let rewritten = passes::win64_flag_clobber::run(&mut f);
        assert_eq!(rewritten, 1);
        let dead = passes::dead_flags::run(&mut f);
        assert_eq!(dead, 1, "pre-call Cmp should be eliminated after clobber");
        assert_eq!(verify_function(&f), Ok(()));
    }

    /// addr_fold merges Lea(base + idx*4 + 0x10) into Load([lea + 0x18]) -> [base + idx*4 + 0x28].
    #[test]
    fn addr_fold_merges_lea_into_load() {
        let code: &[u8] = &[
            0x48, 0x8d, 0x44, 0x8f, 0x10, // lea rax, [rdi + rcx*4 + 0x10]
            0x8b, 0x40, 0x18, // mov eax, [rax + 0x18]
            0xc3, // ret
        ];
        let mut func =
            lift_function("addr_fold", 0x5000, code, &LiftConfig::default()).expect("lift");
        let folded = passes::addr_fold::run(&mut func);
        assert_eq!(folded, 1);
        assert_eq!(verify_function(&func), Ok(()));
        let load = func.blocks[0]
            .insts
            .iter()
            .find(|i| matches!(i.op, X86Op::Load { .. }))
            .expect("load");
        if let X86Op::Load { addr, .. } = &load.op {
            assert_eq!(addr.disp, 0x28);
            assert!(matches!(addr.index, Some((_, 4))));
        } else {
            panic!("expected load");
        }
    }
}
