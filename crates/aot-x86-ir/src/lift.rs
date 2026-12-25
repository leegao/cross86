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
use crate::X87UnaryOp;

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};

use crate::ir::{
    AddrExpr, AluKind, BasicBlock, BitOpKind, BlockId, CondCode, DeoptState, FenceKind,
    FlagPhiNode, FlagTokenId, FpBinOp, FpWidth, VecIntBinOp, VecShiftOp, Gpr, MemOrder, MemProvenance, MemType, PhiNode,
    Terminator, ValueId, VecBitOp, Width, X86Function, X86Inst, X86Op, Xmm,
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
    /// Intra-module function VAs eligible for `CallDirect` (otherwise `CallExternal`).
    pub known_callees: BTreeSet<u64>,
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

fn decode_xmm(reg: Register) -> Option<Xmm> {
    use Register::*;
    Some(match reg {
        XMM0 => Xmm(0),
        XMM1 => Xmm(1),
        XMM2 => Xmm(2),
        XMM3 => Xmm(3),
        XMM4 => Xmm(4),
        XMM5 => Xmm(5),
        XMM6 => Xmm(6),
        XMM7 => Xmm(7),
        XMM8 => Xmm(8),
        XMM9 => Xmm(9),
        XMM10 => Xmm(10),
        XMM11 => Xmm(11),
        XMM12 => Xmm(12),
        XMM13 => Xmm(13),
        XMM14 => Xmm(14),
        XMM15 => Xmm(15),
        _ => return Option::None,
    })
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
        Width::W128 => MemType::V128,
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
    block_out_xmm: BTreeMap<BlockId, BTreeMap<Xmm, ValueId>>,
    block_out_flags: BTreeMap<BlockId, FlagTokenId>,
    block_out_x87: BTreeMap<BlockId, Vec<ValueId>>,
    /// Per-block entry placeholder phis (pruned if trivial/unused).
    block_in_gpr: BTreeMap<BlockId, BTreeMap<Gpr, ValueId>>,
    block_in_xmm: BTreeMap<BlockId, BTreeMap<Xmm, ValueId>>,
    block_in_flags: BTreeMap<BlockId, FlagTokenId>,
    block_in_x87: BTreeMap<BlockId, Vec<ValueId>>,
    /// Current block state during lifting.
    cur_gpr: BTreeMap<Gpr, ValueId>,
    cur_xmm: BTreeMap<Xmm, ValueId>,
    cur_flags: FlagTokenId,
    /// Phase 5.3: Static-depth SSA `double` x87 stack (`cur_x87[0]` = `ST(0)`, `len <= 8`).
    cur_x87: Vec<ValueId>,
    cur_insts: Vec<X86Inst>,
    written_gprs: BTreeSet<Gpr>,
    written_xmms: BTreeSet<Xmm>,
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
            Width::W64 | Width::W128 => val,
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
        self.written_gprs.insert(gpr);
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
                    rip_rel: !seg_gs,
                },
                prov,
            ));
        }

        let base = if inst.memory_base() != Register::None {
            let (b_val, b_w) = self.read_reg(inst.memory_base(), rip)?;
            let b64 = if b_w != Width::W64 {
                self.emit(Some(Width::W64), false, X86Op::Zext(Width::W64, b_val), rip).0.unwrap()
            } else {
                b_val
            };
            Some(b64)
        } else {
            None
        };
        let index = if inst.memory_index() != Register::None {
            let (i_val, i_w) = self.read_reg(inst.memory_index(), rip)?;
            let i64v = if i_w != Width::W64 {
                self.emit(Some(Width::W64), false, X86Op::Zext(Width::W64, i_val), rip).0.unwrap()
            } else {
                i_val
            };
            let scale = inst.memory_index_scale() as u8;
            Some((i64v, scale))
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
                rip_rel: false,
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

    fn read_xmm(&self, x: Xmm) -> ValueId {
        self.cur_xmm[&x]
    }

    fn write_xmm(&mut self, x: Xmm, v: ValueId) {
        self.written_xmms.insert(x);
        self.cur_xmm.insert(x, v);
    }

    fn read_xmm_or_mem_v128(
        &mut self,
        inst: &Instruction,
        op_idx: u32,
    ) -> Result<ValueId, LiftError> {
        let rip = inst.ip();
        match inst.op_kind(op_idx) {
            OpKind::Register => {
                let x = decode_xmm(inst.op_register(op_idx)).ok_or_else(|| {
                    LiftError::UnsupportedOperand {
                        rip,
                        detail: format!("expected XMM register, got {:?}", inst.op_register(op_idx)),
                    }
                })?;
                Ok(self.read_xmm(x))
            }
            OpKind::Memory => {
                let (addr, prov) = self.build_mem_addr(inst)?;
                let (v, _) = self.emit(
                    Some(Width::W128),
                    false,
                    X86Op::Load {
                        ty: MemType::V128,
                        addr,
                        prov,
                        order: MemOrder::TsoAcquire,
                    },
                    rip,
                );
                Ok(v.expect("load produces value"))
            }
            other => Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("unsupported V128 operand {other:?}"),
            }),
        }
    }

    fn read_xmm_or_mem_scalar_fp(
        &mut self,
        inst: &Instruction,
        op_idx: u32,
        fp_w: FpWidth,
    ) -> Result<ValueId, LiftError> {
        let rip = inst.ip();
        match inst.op_kind(op_idx) {
            OpKind::Register => {
                let x = decode_xmm(inst.op_register(op_idx)).ok_or_else(|| {
                    LiftError::UnsupportedOperand {
                        rip,
                        detail: format!("expected XMM register, got {:?}", inst.op_register(op_idx)),
                    }
                })?;
                Ok(self.read_xmm(x))
            }
            OpKind::Memory => {
                let (addr, prov) = self.build_mem_addr(inst)?;
                let (v, _) = self.emit(
                    Some(Width::W128),
                    false,
                    X86Op::LoadScalarFp {
                        fp_w,
                        addr,
                        prov,
                        order: MemOrder::TsoAcquire,
                    },
                    rip,
                );
                Ok(v.expect("scalar fp load produces value"))
            }
            other => Err(LiftError::UnsupportedOperand {
                rip,
                detail: format!("unsupported scalar FP operand {other:?}"),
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
    lift_function_with_rodata(name, entry_rip, bytes, cfg, &[])
}

pub fn lift_function_with_rodata(
    name: impl Into<String>,
    entry_rip: u64,
    bytes: &[u8],
    cfg: &LiftConfig,
    rodata: &[crate::jump_table::RodataSlice<'_>],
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

    // 1b. Recover bounds-verified jump-table switches from `.rdata`.
    let switches = crate::jump_table::recover_jump_tables(&decoded, entry_rip, end_rip, rodata);
    let mut load_rip_to_switch_idx: BTreeMap<u64, (u64, Gpr)> = BTreeMap::new();
    let mut switch_elided_rips: BTreeSet<u64> = BTreeSet::new();

    // 2. Discover basic-block leaders.
    let mut leaders: BTreeSet<u64> = BTreeSet::new();
    leaders.insert(entry_rip);
    for sw in switches.values() {
        load_rip_to_switch_idx.insert(sw.load_rip, (sw.jmp_rip, sw.idx_gpr));
        if sw.elide_load_and_add {
            if sw.load_rip != sw.jmp_rip {
                switch_elided_rips.insert(sw.load_rip);
            }
            if let Some(add_rip) = sw.add_rip {
                switch_elided_rips.insert(add_rip);
            }
        }
        for &t in &sw.targets {
            leaders.insert(t);
        }
        if let Some(def) = sw.default_rip {
            leaders.insert(def);
        }
    }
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
        .map(|(i, &rip)| (rip, BlockId((i + 1) as u32)))
        .collect();

    // BlockId(0) is always a dedicated entry preheader (no predecessors, holds EntryGpr/EntryFlags)
    // so functions whose entry_rip is a loop header (e.g. AIO 0x26590) have valid SSA phis.
    let mut bb_insts: Vec<(BlockId, u64, Vec<Instruction>)> = vec![(BlockId(0), entry_rip, Vec::new())];
    for (idx, &leader_rip) in leader_list.iter().enumerate() {
        let next_leader = leader_list.get(idx + 1).copied().unwrap_or(end_rip);
        let slice: Vec<Instruction> = decoded
            .iter()
            .copied()
            .filter(|i| i.ip() >= leader_rip && i.ip() < next_leader)
            .collect();
        if !slice.is_empty() {
            bb_insts.push((BlockId((idx + 1) as u32), leader_rip, slice));
        }
    }

    // 3. Allocate entry GPRs / Flags in BlockId(0), and entry phi placeholders for blocks > 0.
    let mut builder = SsaBuilder {
        func: X86Function::new(name, entry_rip),
        cfg,
        block_out_gpr: BTreeMap::new(),
        block_out_xmm: BTreeMap::new(),
        block_out_flags: BTreeMap::new(),
        block_out_x87: BTreeMap::new(),
        block_in_gpr: BTreeMap::new(),
        block_in_xmm: BTreeMap::new(),
        block_in_flags: BTreeMap::new(),
        block_in_x87: BTreeMap::new(),
        cur_gpr: BTreeMap::new(),
        cur_xmm: BTreeMap::new(),
        cur_flags: FlagTokenId(0),
        cur_x87: Vec::new(),
        cur_insts: Vec::new(),
        written_gprs: BTreeSet::new(),
        written_xmms: BTreeSet::new(),
    };

    for (bb_id, _, _) in &bb_insts {
        let mut in_gprs = BTreeMap::new();
        for g in Gpr::ALL {
            in_gprs.insert(g, builder.func.alloc_value());
        }
        let mut in_xmms = BTreeMap::new();
        for x in Xmm::ALL {
            in_xmms.insert(x, builder.func.alloc_value());
        }
        let in_fl = builder.func.alloc_flag();
        builder.block_in_gpr.insert(*bb_id, in_gprs);
        builder.block_in_xmm.insert(*bb_id, in_xmms);
        builder.block_in_flags.insert(*bb_id, in_fl);
    }

    // 3b. Phase 5.3: Forward static-depth x87 analysis for cross-BB x87 SSA PHIs.
    let bb_id_to_pos: BTreeMap<BlockId, usize> = bb_insts
        .iter()
        .enumerate()
        .map(|(pos, (id, _, _))| (*id, pos))
        .collect();
    let bb_slices: Vec<&[Instruction]> = bb_insts.iter().map(|(_, _, sl)| sl.as_slice()).collect();
    let has_std = bb_insts.iter().any(|(_, _, sl)| sl.iter().any(|i| i.mnemonic() == Mnemonic::Std));
    let mut bb_succs: Vec<Vec<usize>> = vec![Vec::new(); bb_insts.len()];
    for (pos, (_, _, insts)) in bb_insts.iter().enumerate() {
        let mut succ = Vec::new();
        if let Some(last) = insts.last() {
            let m = last.mnemonic();
            if m == Mnemonic::Jmp {
                if matches!(last.op_kind(0), OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16) {
                    if let Some(&tid) = rip_to_bb.get(&last.near_branch_target()) {
                        if let Some(&tpos) = bb_id_to_pos.get(&tid) { succ.push(tpos); }
                    }
                } else if let Some(sw) = switches.get(&last.ip()) {
                    for &t in &sw.targets {
                        if let Some(&tid) = rip_to_bb.get(&t) {
                            if let Some(&tpos) = bb_id_to_pos.get(&tid) { succ.push(tpos); }
                        }
                    }
                    if let Some(&did) = sw.default_rip.and_then(|d| rip_to_bb.get(&d)) {
                        if let Some(&dpos) = bb_id_to_pos.get(&did) { succ.push(dpos); }
                    }
                }
            } else if jcc_to_cond(m).is_some() {
                if let Some(&tid) = rip_to_bb.get(&last.near_branch_target()) {
                    if let Some(&tpos) = bb_id_to_pos.get(&tid) { succ.push(tpos); }
                }
                if pos + 1 < bb_insts.len() { succ.push(pos + 1); }
            } else if !matches!(m, Mnemonic::Ret | Mnemonic::Ud2 | Mnemonic::Int3) {
                if pos + 1 < bb_insts.len() { succ.push(pos + 1); }
            }
        } else if pos + 1 < bb_insts.len() {
            succ.push(pos + 1);
        }
        bb_succs[pos] = succ;
    }
    let x87_analysis = crate::x87::analyze_x87_stack_depth(&bb_slices, &bb_succs);
    if x87_analysis.uses_x87 && !x87_analysis.is_ssa_eligible() {
        return Err(LiftError::UnsupportedMnemonic { rip: entry_rip, mnemonic: Mnemonic::Fld });
    }
    for (pos, (bb_id, _, _)) in bb_insts.iter().enumerate() {
        let d = x87_analysis.bb_entry_depth.get(pos).and_then(|x| *x).unwrap_or(0).max(0) as usize;
        let mut in_x87 = Vec::with_capacity(d);
        for _ in 0..d {
            in_x87.push(builder.func.alloc_value());
        }
        builder.block_in_x87.insert(*bb_id, in_x87);
    }

    // 4. Lift each basic block.
    let mut synthetic_blocks: Vec<BasicBlock> = Vec::new();
    let mut next_synthetic_bb_id: u32 = bb_insts.len() as u32;
    let make_deopt_stub = |builder: &mut SsaBuilder,
                           synthetic_blocks: &mut Vec<BasicBlock>,
                           next_id: &mut u32,
                           target_rip: u64,
                           src_rip: u64| -> BlockId {
        let stub_id = BlockId(*next_id);
        *next_id += 1;
        let mut in_gprs = BTreeMap::new();
        for g in Gpr::ALL {
            in_gprs.insert(g, builder.func.alloc_value());
        }
        let mut in_xmms = BTreeMap::new();
        for x in Xmm::ALL {
            in_xmms.insert(x, builder.func.alloc_value());
        }
        let in_fl = builder.func.alloc_flag();
        let live_gprs = Gpr::ALL.iter().map(|&g| (g, in_gprs[&g])).collect();
        builder.block_in_gpr.insert(stub_id, in_gprs.clone());
        builder.block_in_xmm.insert(stub_id, in_xmms.clone());
        builder.block_in_flags.insert(stub_id, in_fl);
        builder.block_out_gpr.insert(stub_id, in_gprs);
        builder.block_out_xmm.insert(stub_id, in_xmms);
        builder.block_out_flags.insert(stub_id, in_fl);
        let const_v = builder.func.alloc_value();
        let const_inst = X86Inst {
            dst: Some(const_v),
            dst_width: Some(Width::W64),
            flag_def: None,
            op: X86Op::Const(Width::W64, target_rip),
            guest_rip: src_rip,
        };
        let deopt = DeoptState {
            guest_rip: target_rip,
            live_gprs,
            live_flags: Some(in_fl),
        };
        synthetic_blocks.push(BasicBlock {
            id: stub_id,
            guest_rip: target_rip,
            phis: Vec::new(),
            flag_phis: Vec::new(),
            insts: vec![const_inst],
            term: Terminator::Deopt {
                target_rip: const_v,
                deopt,
            },
        });
        stub_id
    };
    for (bb_pos, (bb_id, bb_rip, insts)) in bb_insts.iter().enumerate() {
        builder.cur_insts.clear();
        builder.cur_gpr = builder.block_in_gpr[bb_id].clone();
        builder.cur_xmm = builder.block_in_xmm[bb_id].clone();
        builder.cur_flags = builder.block_in_flags[bb_id];
        builder.cur_x87 = builder.block_in_x87[bb_id].clone();

        // Entry block defines architectural entry GPRs, XMMs & EntryFlags.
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
            for x in Xmm::ALL {
                let v = builder.cur_xmm[&x];
                builder.cur_insts.push(X86Inst {
                    dst: Some(v),
                    dst_width: Some(Width::W128),
                    flag_def: None,
                    op: X86Op::EntryXmm(x),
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
        // Windows x64 ABI guarantees DF=0 on function entry and across ABI calls;
        // assume DF=0 unless the function contains an explicit `STD` instruction.
        let mut df_known_zero = !has_std;
        let mut captured_switch_idx: BTreeMap<u64, ValueId> = BTreeMap::new();

        for inst in insts {
            let rip = inst.ip();
            if let Some(&(jmp_rip, idx_gpr)) = load_rip_to_switch_idx.get(&rip) {
                let idx_v = builder.read_gpr_full(idx_gpr);
                captured_switch_idx.insert(jmp_rip, idx_v);
            }
            if switch_elided_rips.contains(&rip) {
                continue;
            }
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
                    (t_opt, e_opt) => {
                        // Unknown #143: A conditional branch whose taken target
                        // (e.g. a GCC `.cold` split block) or fallthrough lies
                        // outside this function's `.pdata` range MUST preserve
                        // the conditional check and only deopt along the
                        // out-of-function edge.
                        let t = t_opt.unwrap_or_else(|| {
                            make_deopt_stub(
                                &mut builder,
                                &mut synthetic_blocks,
                                &mut next_synthetic_bb_id,
                                target_rip,
                                rip,
                            )
                        });
                        let e = e_opt.unwrap_or_else(|| {
                            make_deopt_stub(
                                &mut builder,
                                &mut synthetic_blocks,
                                &mut next_synthetic_bb_id,
                                fallthrough_rip,
                                rip,
                            )
                        });
                        term = Some(Terminator::CondBranch {
                            cond: cond_v.unwrap_or(ValueId(0)),
                            then_bb: t,
                            else_bb: e,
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
                Mnemonic::Nop
                | Mnemonic::Pause
                | Mnemonic::Prefetcht0
                | Mnemonic::Prefetcht1
                | Mnemonic::Prefetcht2
                | Mnemonic::Prefetchnta
                | Mnemonic::Prefetchw => {}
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
                Mnemonic::Inc | Mnemonic::Dec if inst.has_lock_prefix() && inst.op_kind(0) == OpKind::Memory => {
                    let w = builder.operand_width(inst, 0)?;
                    let (addr, _) = builder.build_mem_addr(inst)?;
                    let delta_val = if m == Mnemonic::Inc { 1u64 } else { !0u64 };
                    let delta = builder.emit_const(w, delta_val, rip);
                    let (old, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::AtomicXadd { width: w, addr, delta },
                        rip,
                    );
                    let kind = if m == Mnemonic::Inc { AluKind::Inc } else { AluKind::Dec };
                    let carry_in = Some(builder.cur_flags);
                    builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind,
                            width: w,
                            lhs: old.unwrap_or(delta),
                            rhs: None,
                            carry_in,
                            flag_needed: true,
                        },
                        rip,
                    );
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
                    let carry_in = if matches!(kind, AluKind::Inc | AluKind::Dec) {
                        Some(builder.cur_flags)
                    } else {
                        None
                    };
                    let (res, _) = builder.emit(
                        Some(w),
                        sets_flags,
                        X86Op::Alu {
                            kind,
                            width: w,
                            lhs,
                            rhs: None,
                            carry_in,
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
                Mnemonic::Mul => {
                    let w = builder.operand_width(inst, 0)?;
                    let rhs = builder.read_operand(inst, 0, w)?;
                    let (lo_reg, hi_reg_opt) = match w {
                        Width::W8 => (Register::AL, None),
                        Width::W16 => (Register::AX, Some(Register::DX)),
                        Width::W32 => (Register::EAX, Some(Register::EDX)),
                        Width::W64 => (Register::RAX, Some(Register::RDX)),
                        _ => return Err(LiftError::UnsupportedOperand { rip, detail: format!("unsupported MUL width {w:?}") }),
                    };
                    let (lhs, _) = builder.read_reg(lo_reg, rip)?;
                    let (lo, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Mul,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (hi, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind: AluKind::UMulHi,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: true,
                        },
                        rip,
                    );
                    let lo_v = lo.unwrap_or(lhs);
                    let hi_v = hi.unwrap_or(lhs);
                    if let Some(hi_reg) = hi_reg_opt {
                        builder.write_reg(lo_reg, lo_v, rip)?;
                        builder.write_reg(hi_reg, hi_v, rip)?;
                    } else {
                        // 8-bit MUL writes 16-bit product into AX (AH:AL).
                        let (lo16, _) = builder.emit(Some(Width::W16), false, X86Op::Zext(Width::W16, lo_v), rip);
                        let (hi16, _) = builder.emit(Some(Width::W16), false, X86Op::Zext(Width::W16, hi_v), rip);
                        let c8 = builder.emit_const(Width::W8, 8, rip);
                        let (hi_sh, _) = builder.emit(
                            Some(Width::W16),
                            false,
                            X86Op::Shift {
                                kind: AluKind::Shl,
                                width: Width::W16,
                                val: hi16.unwrap(),
                                count: c8,
                                prev_flags: None,
                                flag_needed: false,
                            },
                            rip,
                        );
                        let (ax_v, _) = builder.emit(
                            Some(Width::W16),
                            false,
                            X86Op::Alu {
                                kind: AluKind::Or,
                                width: Width::W16,
                                lhs: lo16.unwrap(),
                                rhs: Some(hi_sh.unwrap()),
                                carry_in: None,
                                flag_needed: false,
                            },
                            rip,
                        );
                        builder.write_reg(Register::AX, ax_v.unwrap(), rip)?;
                    }
                }
                Mnemonic::Imul if inst.op_count() == 1 => {
                    let w = builder.operand_width(inst, 0)?;
                    let rhs = builder.read_operand(inst, 0, w)?;
                    let (lo_reg, hi_reg_opt) = match w {
                        Width::W8 => (Register::AL, None),
                        Width::W16 => (Register::AX, Some(Register::DX)),
                        Width::W32 => (Register::EAX, Some(Register::EDX)),
                        Width::W64 => (Register::RAX, Some(Register::RDX)),
                        _ => return Err(LiftError::UnsupportedOperand { rip, detail: format!("unsupported MUL width {w:?}") }),
                    };
                    let (lhs, _) = builder.read_reg(lo_reg, rip)?;
                    let (lo, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Imul,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (hi, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind: AluKind::SMulHi,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: true,
                        },
                        rip,
                    );
                    let lo_v = lo.unwrap_or(lhs);
                    let hi_v = hi.unwrap_or(lhs);
                    if let Some(hi_reg) = hi_reg_opt {
                        builder.write_reg(lo_reg, lo_v, rip)?;
                        builder.write_reg(hi_reg, hi_v, rip)?;
                    } else {
                        let (lo16, _) = builder.emit(Some(Width::W16), false, X86Op::Zext(Width::W16, lo_v), rip);
                        let (hi16, _) = builder.emit(Some(Width::W16), false, X86Op::Zext(Width::W16, hi_v), rip);
                        let c8 = builder.emit_const(Width::W8, 8, rip);
                        let (hi_sh, _) = builder.emit(
                            Some(Width::W16),
                            false,
                            X86Op::Shift {
                                kind: AluKind::Shl,
                                width: Width::W16,
                                val: hi16.unwrap(),
                                count: c8,
                                prev_flags: None,
                                flag_needed: false,
                            },
                            rip,
                        );
                        let (ax_v, _) = builder.emit(
                            Some(Width::W16),
                            false,
                            X86Op::Alu {
                                kind: AluKind::Or,
                                width: Width::W16,
                                lhs: lo16.unwrap(),
                                rhs: Some(hi_sh.unwrap()),
                                carry_in: None,
                                flag_needed: false,
                            },
                            rip,
                        );
                        builder.write_reg(Register::AX, ax_v.unwrap(), rip)?;
                    }
                }
                Mnemonic::Imul if inst.op_count() == 2 => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 0, w)?;
                    let rhs = builder.read_operand(inst, 1, w)?;
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind: AluKind::Imul,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap_or(lhs))?;
                }
                Mnemonic::Imul if inst.op_count() == 3 => {
                    let w = builder.operand_width(inst, 0)?;
                    let lhs = builder.read_operand(inst, 1, w)?;
                    let rhs = builder.read_operand(inst, 2, w)?;
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind: AluKind::Imul,
                            width: w,
                            lhs,
                            rhs: Some(rhs),
                            carry_in: None,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap_or(lhs))?;
                }
                Mnemonic::Cdqe => {
                    let (eax, _) = builder.read_reg(Register::EAX, rip)?;
                    let (rax, _) = builder.emit(Some(Width::W64), false, X86Op::Sext(Width::W64, eax), rip);
                    builder.write_reg(Register::RAX, rax.unwrap_or(eax), rip)?;
                }
                Mnemonic::Cwde => {
                    let (ax, _) = builder.read_reg(Register::AX, rip)?;
                    let (eax, _) = builder.emit(Some(Width::W32), false, X86Op::Sext(Width::W32, ax), rip);
                    builder.write_reg(Register::EAX, eax.unwrap_or(ax), rip)?;
                }
                Mnemonic::Bswap => {
                    let w = builder.operand_width(inst, 0)?;
                    if !matches!(w, Width::W32 | Width::W64) {
                        return Err(LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("bswap unsupported width {:?}", w),
                        });
                    }
                    let src = builder.read_operand(inst, 0, w)?;
                    let (res, _) = builder.emit(Some(w), false, X86Op::Bswap { width: w, src }, rip);
                    builder.write_operand(inst, 0, w, res.unwrap_or(src))?;
                }
                Mnemonic::Cdq => {
                    let (eax, _) = builder.read_reg(Register::EAX, rip)?;
                    let c31 = builder.emit_const(Width::W8, 31, rip);
                    let (edx, _) = builder.emit(
                        Some(Width::W32),
                        false,
                        X86Op::Shift {
                            kind: AluKind::Sar,
                            width: Width::W32,
                            val: eax,
                            count: c31,
                            prev_flags: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.write_reg(Register::EDX, edx.unwrap_or(eax), rip)?;
                }
                Mnemonic::Cqo => {
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let c63 = builder.emit_const(Width::W8, 63, rip);
                    let (rdx, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Shift {
                            kind: AluKind::Sar,
                            width: Width::W64,
                            val: rax,
                            count: c63,
                            prev_flags: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.write_reg(Register::RDX, rdx.unwrap_or(rax), rip)?;
                }
                Mnemonic::Div | Mnemonic::Idiv => {
                    let w = builder.operand_width(inst, 0)?;
                    let divisor = builder.read_operand(inst, 0, w)?;
                    let (lo_reg, hi_reg) = match w {
                        Width::W64 => (Register::RAX, Register::RDX),
                        Width::W32 => (Register::EAX, Register::EDX),
                        Width::W16 => (Register::AX, Register::DX),
                        Width::W8 => (Register::AL, Register::AH),
                        Width::W128 => return Err(LiftError::UnsupportedOperand { rip, detail: "W128 div".into() }),
                    };
                    let (lo, _) = builder.read_reg(lo_reg, rip)?;
                    let (hi, _) = builder.read_reg(hi_reg, rip)?;
                    let deopt = builder.snapshot_deopt(rip);
                    let (q, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Div {
                            signed: m == Mnemonic::Idiv,
                            width: w,
                            hi,
                            lo,
                            divisor,
                            deopt,
                        },
                        rip,
                    );
                    let (r, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Rem {
                            signed: m == Mnemonic::Idiv,
                            width: w,
                            hi,
                            lo,
                            divisor,
                        },
                        rip,
                    );
                    builder.write_reg(lo_reg, q.unwrap_or(lo), rip)?;
                    builder.write_reg(hi_reg, r.unwrap_or(hi), rip)?;
                }
                Mnemonic::Bsf | Mnemonic::Bsr | Mnemonic::Tzcnt | Mnemonic::Lzcnt | Mnemonic::Popcnt => {
                    let w = builder.operand_width(inst, 0)?;
                    let src = builder.read_operand(inst, 1, w)?;
                    let kind = match m {
                        Mnemonic::Bsf => BitOpKind::Bsf,
                        Mnemonic::Bsr => BitOpKind::Bsr,
                        Mnemonic::Tzcnt => BitOpKind::Tzcnt,
                        Mnemonic::Lzcnt => BitOpKind::Lzcnt,
                        Mnemonic::Popcnt => BitOpKind::Popcnt,
                        _ => unreachable!(),
                    };
                    let (res, _) = builder.emit(Some(w), true, X86Op::BitOp { kind, width: w, src }, rip);
                    builder.write_operand(inst, 0, w, res.unwrap_or(src))?;
                }
                Mnemonic::Mfence | Mnemonic::Lfence | Mnemonic::Sfence => {
                    let fk = match m {
                        Mnemonic::Mfence => FenceKind::Mfence,
                        Mnemonic::Lfence => FenceKind::Lfence,
                        Mnemonic::Sfence => FenceKind::Sfence,
                        _ => unreachable!(),
                    };
                    builder.emit(None, false, X86Op::Fence(fk), rip);
                }
                Mnemonic::Cpuid => {
                    let leaf = builder.read_gpr_full(Gpr::Rax);
                    let subleaf = builder.read_gpr_full(Gpr::Rcx);
                    let (vec_opt, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::Cpuid { leaf, subleaf },
                        rip,
                    );
                    let vec = vec_opt.unwrap();
                    for (lane, reg) in [
                        (0u8, Register::RAX),
                        (1u8, Register::RBX),
                        (2u8, Register::RCX),
                        (3u8, Register::RDX),
                    ] {
                        let (val_opt, _) = builder.emit(
                            Some(Width::W64),
                            false,
                            X86Op::CpuidExtract { vec, lane },
                            rip,
                        );
                        builder.write_reg(reg, val_opt.unwrap(), rip)?;
                    }
                }
                Mnemonic::Pushfq => {
                    let flags = Some(builder.cur_flags).ok_or(LiftError::UnsupportedMnemonic {
                        rip,
                        mnemonic: inst.mnemonic(),
                    })?;
                    let (rf, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::MaterializeRflags { flags },
                        rip,
                    );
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
                    let nr = new_rsp.unwrap();
                    builder.write_reg(Register::RSP, nr, rip)?;
                    builder.emit(
                        None,
                        false,
                        X86Op::Store {
                            ty: MemType::I64,
                            addr: AddrExpr { base: Some(nr), index: None, disp: 0, seg_gs: false, rip_rel: false },
                            val: rf.unwrap(),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        rip,
                    );
                }
                Mnemonic::Stc => {
                    let prev = Some(builder.cur_flags);
                    builder.emit(None, true, X86Op::ConstFlag { cf: true, prev }, rip);
                }
                Mnemonic::Clc => {
                    let prev = Some(builder.cur_flags);
                    builder.emit(None, true, X86Op::ConstFlag { cf: false, prev }, rip);
                }
                Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                    let w = builder.operand_width(inst, 0)?;
                    let bits = w.bits() as u64;
                    let mask_c = builder.emit_const(w, bits - 1, rip);
                    let one_c = builder.emit_const(w, 1, rip);
                    if inst.op_kind(0) == OpKind::Register {
                        let val = builder.read_operand(inst, 0, w)?;
                        let raw_idx = if inst.op_kind(1) == OpKind::Immediate8 {
                            builder.emit_const(w, inst.immediate8() as u64, rip)
                        } else {
                            builder.read_operand(inst, 1, w)?
                        };
                        let (bit_idx, _) = builder.emit(
                            Some(w),
                            false,
                            X86Op::Alu { kind: AluKind::And, width: w, lhs: raw_idx, rhs: Some(mask_c), carry_in: None, flag_needed: false },
                            rip,
                        );
                        let bit_idx = bit_idx.unwrap();
                        builder.emit(None, true, X86Op::BitTest { width: w, val, bit_idx }, rip);
                        if !matches!(inst.mnemonic(), Mnemonic::Bt) {
                            let (bit_mask, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::Alu { kind: AluKind::Shl, width: w, lhs: one_c, rhs: Some(bit_idx), carry_in: None, flag_needed: false },
                                rip,
                            );
                            let bm = bit_mask.unwrap();
                            let new_val = match inst.mnemonic() {
                                Mnemonic::Bts => builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Or, width: w, lhs: val, rhs: Some(bm), carry_in: None, flag_needed: false }, rip).0.unwrap(),
                                Mnemonic::Btc => builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Xor, width: w, lhs: val, rhs: Some(bm), carry_in: None, flag_needed: false }, rip).0.unwrap(),
                                Mnemonic::Btr => {
                                    let (inv, _) = builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Not, width: w, lhs: bm, rhs: None, carry_in: None, flag_needed: false }, rip);
                                    builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::And, width: w, lhs: val, rhs: Some(inv.unwrap()), carry_in: None, flag_needed: false }, rip).0.unwrap()
                                }
                                _ => unreachable!(),
                            };
                            builder.write_operand(inst, 0, w, new_val)?;
                        }
                    } else if inst.op_kind(0) == OpKind::Memory {
                        let (mut addr, _) = builder.build_mem_addr(inst)?;
                        let bit_idx = if inst.op_kind(1) == OpKind::Immediate8 {
                            builder.emit_const(w, (inst.immediate8() as u64) & (bits - 1), rip)
                        } else {
                            // Intel SDM: BT/BTS/BTR/BTC [mem], r16/32/64 uses signed word offset
                            // `(sext(r) >> log2(W)) * (W/8)` added to memory address.
                            let raw_idx = builder.read_operand(inst, 1, w)?;
                            let raw64 = if w == Width::W64 {
                                raw_idx
                            } else {
                                builder.emit(Some(Width::W64), false, X86Op::Sext(Width::W64, raw_idx), rip).0.unwrap()
                            };
                            let shift_bits = match w {
                                Width::W16 => 4u64,
                                Width::W32 => 5u64,
                                Width::W64 => 6u64,
                                _ => return Err(LiftError::UnsupportedOperand { rip, detail: "bt mem width".into() }),
                            };
                            let sh_c = builder.emit_const(Width::W64, shift_bits, rip);
                            let (word_off, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Alu { kind: AluKind::Sar, width: Width::W64, lhs: raw64, rhs: Some(sh_c), carry_in: None, flag_needed: false },
                                rip,
                            );
                            let byte_sh = builder.emit_const(Width::W64, shift_bits - 3, rip);
                            let (byte_off, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Alu { kind: AluKind::Shl, width: Width::W64, lhs: word_off.unwrap(), rhs: Some(byte_sh), carry_in: None, flag_needed: false },
                                rip,
                            );
                            let (ea, _) = builder.emit(Some(Width::W64), false, X86Op::Lea(addr), rip);
                            let (adj_ea, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Alu { kind: AluKind::Add, width: Width::W64, lhs: ea.unwrap(), rhs: Some(byte_off.unwrap()), carry_in: None, flag_needed: false },
                                rip,
                            );
                            addr = AddrExpr { base: Some(adj_ea.unwrap()), index: None, disp: 0, seg_gs: false, rip_rel: false };
                            builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::And, width: w, lhs: raw_idx, rhs: Some(mask_c), carry_in: None, flag_needed: false }, rip).0.unwrap()
                        };
                        let (val, _) = builder.emit(
                            Some(w),
                            false,
                            X86Op::Load { ty: width_to_mem_type(w), addr: addr.clone(), prov: MemProvenance::HeapOrGlobal, order: MemOrder::TsoAcquire },
                            rip,
                        );
                        let val = val.unwrap();
                        builder.emit(None, true, X86Op::BitTest { width: w, val, bit_idx }, rip);
                        if !matches!(inst.mnemonic(), Mnemonic::Bt) {
                            let (bit_mask, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::Alu { kind: AluKind::Shl, width: w, lhs: one_c, rhs: Some(bit_idx), carry_in: None, flag_needed: false },
                                rip,
                            );
                            let bm = bit_mask.unwrap();
                            let new_val = match inst.mnemonic() {
                                Mnemonic::Bts => builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Or, width: w, lhs: val, rhs: Some(bm), carry_in: None, flag_needed: false }, rip).0.unwrap(),
                                Mnemonic::Btc => builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Xor, width: w, lhs: val, rhs: Some(bm), carry_in: None, flag_needed: false }, rip).0.unwrap(),
                                Mnemonic::Btr => {
                                    let (inv, _) = builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::Not, width: w, lhs: bm, rhs: None, carry_in: None, flag_needed: false }, rip);
                                    builder.emit(Some(w), false, X86Op::Alu { kind: AluKind::And, width: w, lhs: val, rhs: Some(inv.unwrap()), carry_in: None, flag_needed: false }, rip).0.unwrap()
                                }
                                _ => unreachable!(),
                            };
                            let order = if inst.has_lock_prefix() { MemOrder::SeqCst } else { MemOrder::TsoRelease };
                            builder.emit(None, false, X86Op::Store { ty: width_to_mem_type(w), addr, val: new_val, prov: MemProvenance::HeapOrGlobal, order }, rip);
                        }
                    } else {
                        return Err(LiftError::UnsupportedOperand { rip, detail: "bt operand".into() });
                    }
                }
                Mnemonic::Shld | Mnemonic::Shrd => {
                    let w = builder.operand_width(inst, 0)?;
                    let dst_in = builder.read_operand(inst, 0, w)?;
                    let src = builder.read_operand(inst, 1, w)?;
                    let raw_cnt = if inst.op_kind(2) == OpKind::Immediate8 {
                        builder.emit_const(w, inst.immediate8() as u64, rip)
                    } else {
                        let (cl, _) = builder.read_reg(Register::CL, rip)?;
                        builder.emit(Some(w), false, X86Op::Zext(w, cl), rip).0.unwrap()
                    };
                    let mask = if w == Width::W64 { 0x3fu64 } else { 0x1fu64 };
                    let mask_c = builder.emit_const(w, mask, rip);
                    let (count, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Alu { kind: AluKind::And, width: w, lhs: raw_cnt, rhs: Some(mask_c), carry_in: None, flag_needed: false },
                        rip,
                    );
                    let left = matches!(inst.mnemonic(), Mnemonic::Shld);
                    let prev_flags = Some(builder.cur_flags);
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::DoubleShift { left, width: w, dst_in, src, count: count.unwrap(), prev_flags },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap())?;
                }
                Mnemonic::Cmpxchg => {
                    let w = builder.operand_width(inst, 0)?;
                    let exp_reg = match w {
                        Width::W64 => Register::RAX,
                        Width::W32 => Register::EAX,
                        Width::W16 => Register::AX,
                        Width::W8 => Register::AL,
                        Width::W128 => return Err(LiftError::UnsupportedOperand { rip, detail: "W128 cmpxchg".into() }),
                    };
                    let (expected, _) = builder.read_reg(exp_reg, rip)?;
                    let desired = builder.read_operand(inst, 1, w)?;
                    let rax_before = if w == Width::W32 {
                        Some(builder.read_gpr_full(Gpr::Rax))
                    } else {
                        None
                    };
                    if inst.op_kind(0) == OpKind::Memory {
                        let (addr, _) = builder.build_mem_addr(inst)?;
                        let (old, fdef) = builder.emit(
                            Some(w),
                            true,
                            X86Op::AtomicCmpxchg {
                                width: w,
                                addr,
                                expected,
                                desired,
                            },
                            rip,
                        );
                        let old_v = old.unwrap_or(expected);
                        let fdef = fdef.unwrap();
                        if let Some(rax_pre) = rax_before {
                            // Intel SDM: 32-bit CMPXCHG preserves RAX[63:32] on success (ZF=1)
                            // and zero-extends EAX into RAX on failure (ZF=0) (Unknown #89).
                            let (old_zext, _) = builder.emit(Some(Width::W64), false, X86Op::Zext(Width::W64, old_v), rip);
                            let (eq, _) = builder.emit(Some(Width::W8), false, X86Op::EvalCond { flags: fdef, cc: CondCode::E }, rip);
                            let (sel, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Select { width: Width::W64, cond: eq.unwrap(), true_val: rax_pre, false_val: old_zext.unwrap() },
                                rip,
                            );
                            builder.write_reg(Register::RAX, sel.unwrap(), rip)?;
                        } else {
                            builder.write_reg(exp_reg, old_v, rip)?;
                        }
                    } else {
                        // Register-destination CMPXCHG (Unknown #101):
                        // - Write accumulator FIRST (on failure), then destination (on success), so
                        //   `cmpxchg rax, r8` (dst == acc) correctly writes `desired` on ZF=1.
                        // - For 32-bit register dst, failure (ZF=0) preserves dst[63:32] untouched!
                        let dst_reg = inst.op0_register();
                        let dst_gpr = decode_gpr(dst_reg).map(|(g, _, _)| g).ok_or(LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("cmpxchg reg {dst_reg:?}"),
                        })?;
                        let dst_full_before = builder.read_gpr_full(dst_gpr);
                        let dst_old = builder.read_operand(inst, 0, w)?;
                        let (_, fdef) = builder.emit(None, true, X86Op::Cmp { width: w, lhs: expected, rhs: dst_old }, rip);
                        let fdef = fdef.unwrap();
                        let (eq, _) = builder.emit(Some(Width::W8), false, X86Op::EvalCond { flags: fdef, cc: CondCode::E }, rip);
                        let eq_v = eq.unwrap();
                        // 1. Update accumulator on failure (ZF=0); preserve on success (ZF=1).
                        if let Some(rax_pre) = rax_before {
                            let (old_zext, _) = builder.emit(Some(Width::W64), false, X86Op::Zext(Width::W64, dst_old), rip);
                            let (sel_acc, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Select { width: Width::W64, cond: eq_v, true_val: rax_pre, false_val: old_zext.unwrap() },
                                rip,
                            );
                            builder.write_reg(Register::RAX, sel_acc.unwrap(), rip)?;
                        } else {
                            let (sel_acc, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::Select { width: w, cond: eq_v, true_val: expected, false_val: dst_old },
                                rip,
                            );
                            builder.write_reg(exp_reg, sel_acc.unwrap(), rip)?;
                        }
                        // 2. Update destination on success (ZF=1); preserve full 64-bit reg on failure (ZF=0).
                        if w == Width::W32 {
                            let (des_zext, _) = builder.emit(Some(Width::W64), false, X86Op::Zext(Width::W64, desired), rip);
                            let (sel_dst, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Select { width: Width::W64, cond: eq_v, true_val: des_zext.unwrap(), false_val: dst_full_before },
                                rip,
                            );
                            builder.write_reg(dst_reg.full_register(), sel_dst.unwrap(), rip)?;
                        } else {
                            let (sel_dst, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::Select { width: w, cond: eq_v, true_val: desired, false_val: dst_old },
                                rip,
                            );
                            builder.write_operand(inst, 0, w, sel_dst.unwrap())?;
                        }
                    }
                }
                Mnemonic::Xadd => {
                    let w = builder.operand_width(inst, 0)?;
                    let delta = builder.read_operand(inst, 1, w)?;
                    if inst.op_kind(0) == OpKind::Memory {
                        let (addr, _) = builder.build_mem_addr(inst)?;
                        let (old, _) = builder.emit(
                            Some(w),
                            true,
                            X86Op::AtomicXadd { width: w, addr, delta },
                            rip,
                        );
                        builder.write_operand(inst, 1, w, old.unwrap_or(delta))?;
                    } else {
                        let old_dst = builder.read_operand(inst, 0, w)?;
                        let (sum, _) = builder.emit(
                            Some(w),
                            true,
                            X86Op::Alu { kind: AluKind::Add, width: w, lhs: old_dst, rhs: Some(delta), carry_in: None, flag_needed: true },
                            rip,
                        );
                        builder.write_operand(inst, 0, w, sum.unwrap())?;
                        builder.write_operand(inst, 1, w, old_dst)?;
                    }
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
                            // Phase A2: Direct sibling tail-call (`jmp out_of_fn_va`).
                            // Emit a RIP-relative LEA (adds `%image_slide` under ASLR) and
                            // exit cleanly via `Terminator::TailJump` (flushes live GPRs +
                            // written XMMs, stores slid `target_rip` to `%state->rip`, returns)
                            // without requiring `--v2-deopt` or host stackmap unwind.
                            let tv = builder
                                .emit(
                                    Some(Width::W64),
                                    false,
                                    X86Op::Lea(AddrExpr {
                                        base: None,
                                        index: None,
                                        disp: target as i64,
                                        seg_gs: false,
                                        rip_rel: true,
                                    }),
                                    rip,
                                )
                                .0
                                .expect("lea dst");
                            let out_gprs: Vec<(Gpr, ValueId)> = Gpr::ALL
                                .iter()
                                .filter_map(|&g| builder.cur_gpr.get(&g).copied().map(|v| (g, v)))
                                .collect();
                            let out_xmms: Vec<(Xmm, ValueId)> = Xmm::ALL
                                .iter()
                                .filter_map(|&x| {
                                    if builder.written_xmms.contains(&x) {
                                        Some((x, builder.cur_xmm[&x]))
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            term = Some(Terminator::TailJump {
                                target_rip: tv,
                                out_gprs,
                                out_xmms,
                            });
                        }
                    } else if let Some(sw) = switches.get(&rip) {
                        let Some(&idx) = captured_switch_idx.get(&rip) else {
                            return Err(LiftError::UnsupportedMnemonic {
                                rip,
                                mnemonic: Mnemonic::Jmp,
                            });
                        };
                        let mut targets = Vec::with_capacity(sw.targets.len());
                        for &t in &sw.targets {
                            let Some(&tbb) = rip_to_bb.get(&t) else {
                                return Err(LiftError::UnsupportedMnemonic {
                                    rip,
                                    mnemonic: Mnemonic::Jmp,
                                });
                            };
                            targets.push(tbb);
                        }
                        let default = if let Some(def_rip) = sw.default_rip {
                            let Some(&def_bb) = rip_to_bb.get(&def_rip) else {
                                return Err(LiftError::UnsupportedMnemonic {
                                    rip,
                                    mnemonic: Mnemonic::Jmp,
                                });
                            };
                            def_bb
                        } else {
                            // Unbounded contiguous `.rdata` jump table (e.g. computed-goto VM):
                            // emit a sound synthetic TailJump fallback block for out-of-range indices.
                            let tv = builder.read_operand(inst, 0, Width::W64)?;
                            let fb_id = BlockId(next_synthetic_bb_id);
                            next_synthetic_bb_id += 1;
                            let mut in_gprs = BTreeMap::new();
                            for g in Gpr::ALL {
                                in_gprs.insert(g, builder.func.alloc_value());
                            }
                            let mut in_xmms = BTreeMap::new();
                            for x in Xmm::ALL {
                                in_xmms.insert(x, builder.func.alloc_value());
                            }
                            let in_fl = builder.func.alloc_flag();
                            let out_gprs: Vec<(Gpr, ValueId)> =
                                Gpr::ALL.iter().map(|&g| (g, in_gprs[&g])).collect();
                            let out_xmms: Vec<(Xmm, ValueId)> = Xmm::ALL
                                .iter()
                                .filter_map(|&x| {
                                    if builder.written_xmms.contains(&x) {
                                        Some((x, in_xmms[&x]))
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            builder.block_in_gpr.insert(fb_id, in_gprs.clone());
                            builder.block_in_xmm.insert(fb_id, in_xmms.clone());
                            builder.block_in_flags.insert(fb_id, in_fl);
                            builder.block_out_gpr.insert(fb_id, in_gprs);
                            builder.block_out_xmm.insert(fb_id, in_xmms);
                            builder.block_out_flags.insert(fb_id, in_fl);
                            synthetic_blocks.push(BasicBlock {
                                id: fb_id,
                                guest_rip: rip,
                                phis: Vec::new(),
                                flag_phis: Vec::new(),
                                insts: Vec::new(),
                                term: Terminator::TailJump {
                                    target_rip: tv,
                                    out_gprs,
                                    out_xmms,
                                },
                            });
                            fb_id
                        };
                        term = Some(Terminator::Switch {
                            idx,
                            targets,
                            default,
                        });
                    } else {
                        // Unknown #148: Post-teardown indirect tail call (`jmp [rip+iat]`, `jmp rax`,
                        // `jmp [rcx+off]`). RSP already holds the caller's return address; exit cleanly
                        // via Terminator::TailJump (flush live GPRs/XMMs + store target_rip + ret void)
                        // without requiring `--v2-deopt` or host `RtlVirtualUnwind`.
                        let tv = builder.read_operand(inst, 0, Width::W64)?;
                        let out_gprs: Vec<(Gpr, ValueId)> = Gpr::ALL
                            .iter()
                            .filter_map(|&g| builder.cur_gpr.get(&g).copied().map(|v| (g, v)))
                            .collect();
                        let out_xmms: Vec<(Xmm, ValueId)> = Xmm::ALL
                            .iter()
                            .filter_map(|&x| {
                                if builder.written_xmms.contains(&x) {
                                    Some((x, builder.cur_xmm[&x]))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        term = Some(Terminator::TailJump {
                            target_rip: tv,
                            out_gprs,
                            out_xmms,
                        });
                    }
                    break;
                }
                Mnemonic::Cld => {
                    df_known_zero = true;
                }
                Mnemonic::Std => {
                    df_known_zero = false;
                }
                Mnemonic::Bzhi => {
                    let w = builder.operand_width(inst, 0)?;
                    if !matches!(w, Width::W32 | Width::W64) {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let src = builder.read_operand(inst, 1, w)?;
                    let index = builder.read_operand(inst, 2, w)?;
                    let (res, _) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Bzhi {
                            width: w,
                            src,
                            index,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(inst, 0, w, res.unwrap())?;
                }
                Mnemonic::Xchg => {
                    let w = builder.operand_width(inst, 0)?;
                    let k0 = inst.op_kind(0);
                    let k1 = inst.op_kind(1);
                    if k0 == OpKind::Register && k1 == OpKind::Register {
                        let v0 = builder.read_operand(inst, 0, w)?;
                        let v1 = builder.read_operand(inst, 1, w)?;
                        builder.write_operand(inst, 0, w, v1)?;
                        builder.write_operand(inst, 1, w, v0)?;
                    } else if k0 == OpKind::Memory && k1 == OpKind::Register {
                        let (addr, _) = builder.build_mem_addr(inst)?;
                        let val = builder.read_operand(inst, 1, w)?;
                        let (old, _) = builder.emit(
                            Some(w),
                            false,
                            X86Op::AtomicXchg { width: w, addr, val },
                            rip,
                        );
                        builder.write_operand(inst, 1, w, old.unwrap())?;
                    } else if k0 == OpKind::Register && k1 == OpKind::Memory {
                        let (addr, _) = builder.build_mem_addr(inst)?;
                        let val = builder.read_operand(inst, 0, w)?;
                        let (old, _) = builder.emit(
                            Some(w),
                            false,
                            X86Op::AtomicXchg { width: w, addr, val },
                            rip,
                        );
                        builder.write_operand(inst, 0, w, old.unwrap())?;
                    } else {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                }
                Mnemonic::Stosq if inst.has_rep_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepStos {
                            elem_w: Width::W64,
                            dst,
                            val: rax,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let c3 = builder.emit_const(Width::W8, 3, rip);
                    let (bytes_cnt, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Shift {
                            kind: AluKind::Shl,
                            width: Width::W64,
                            val: cnt,
                            count: c3,
                            flag_needed: false,
                            prev_flags: None,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(bytes_cnt.unwrap()),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Stosd if inst.has_rep_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let (val32, _) = builder.emit(Some(Width::W32), false, X86Op::Trunc(Width::W32, rax), rip);
                    let val32 = val32.unwrap();
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepStos {
                            elem_w: Width::W32,
                            dst,
                            val: val32,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let c2 = builder.emit_const(Width::W8, 2, rip);
                    let (bytes_cnt, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Shift {
                            kind: AluKind::Shl,
                            width: Width::W64,
                            val: cnt,
                            count: c2,
                            flag_needed: false,
                            prev_flags: None,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(bytes_cnt.unwrap()),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Stosb if inst.has_rep_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let (val8, _) = builder.emit(Some(Width::W8), false, X86Op::Trunc(Width::W8, rax), rip);
                    let val8 = val8.unwrap();
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepStos {
                            elem_w: Width::W8,
                            dst,
                            val: val8,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(cnt),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq
                    if !inst.has_rep_prefix() =>
                {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let (w, step) = match m {
                        Mnemonic::Stosb => (Width::W8, 1i64),
                        Mnemonic::Stosw => (Width::W16, 2i64),
                        Mnemonic::Stosd => (Width::W32, 4i64),
                        Mnemonic::Stosq => (Width::W64, 8i64),
                        _ => unreachable!(),
                    };
                    let rdi = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let val = if w == Width::W64 {
                        rax
                    } else {
                        builder.emit(Some(w), false, X86Op::Trunc(w, rax), rip).0.unwrap()
                    };
                    let addr = AddrExpr::base_disp(rdi, 0);
                    builder.emit(
                        None,
                        false,
                        X86Op::Store {
                            ty: width_to_mem_type(w),
                            addr,
                            val,
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        rip,
                    );
                    let c_step = builder.emit_const(Width::W64, step as u64, rip);
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rdi,
                            rhs: Some(c_step),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                }
                Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsq
                    if !inst.has_rep_prefix() =>
                {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let (w, step) = match m {
                        Mnemonic::Movsb => (Width::W8, 1i64),
                        Mnemonic::Movsw => (Width::W16, 2i64),
                        Mnemonic::Movsq => (Width::W64, 8i64),
                        _ => unreachable!(),
                    };
                    let rsi = builder.read_gpr_full(Gpr::Rsi);
                    let rdi = builder.read_gpr_full(Gpr::Rdi);
                    let (val, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Load {
                            ty: width_to_mem_type(w),
                            addr: AddrExpr::base_disp(rsi, 0),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoAcquire,
                        },
                        rip,
                    );
                    builder.emit(
                        None,
                        false,
                        X86Op::Store {
                            ty: width_to_mem_type(w),
                            addr: AddrExpr::base_disp(rdi, 0),
                            val: val.unwrap(),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        rip,
                    );
                    let c_step = builder.emit_const(Width::W64, step as u64, rip);
                    let (new_rsi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rsi,
                            rhs: Some(c_step),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rdi,
                            rhs: Some(c_step),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.written_gprs.insert(Gpr::Rsi);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.cur_gpr.insert(Gpr::Rsi, new_rsi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                }
                Mnemonic::Movsd
                    if inst.op_kind(0) != OpKind::Register
                        && inst.op_kind(1) != OpKind::Register
                        && !inst.has_rep_prefix() =>
                {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let rsi = builder.read_gpr_full(Gpr::Rsi);
                    let rdi = builder.read_gpr_full(Gpr::Rdi);
                    let (val, _) = builder.emit(
                        Some(Width::W32),
                        false,
                        X86Op::Load {
                            ty: MemType::I32,
                            addr: AddrExpr::base_disp(rsi, 0),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoAcquire,
                        },
                        rip,
                    );
                    builder.emit(
                        None,
                        false,
                        X86Op::Store {
                            ty: MemType::I32,
                            addr: AddrExpr::base_disp(rdi, 0),
                            val: val.unwrap(),
                            prov: MemProvenance::HeapOrGlobal,
                            order: MemOrder::TsoRelease,
                        },
                        rip,
                    );
                    let c_step = builder.emit_const(Width::W64, 4, rip);
                    let (new_rsi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rsi,
                            rhs: Some(c_step),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: rdi,
                            rhs: Some(c_step),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.written_gprs.insert(Gpr::Rsi);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.cur_gpr.insert(Gpr::Rsi, new_rsi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                }
                Mnemonic::Shlx | Mnemonic::Shrx | Mnemonic::Sarx => {
                    let w = builder.operand_width(&inst, 0)?;
                    let val = builder.read_operand(&inst, 1, w)?;
                    let cnt_raw = builder.read_operand(&inst, 2, w)?;
                    let cnt = if w == Width::W8 {
                        cnt_raw
                    } else {
                        builder.emit(Some(Width::W8), false, X86Op::Trunc(Width::W8, cnt_raw), rip).0.unwrap()
                    };
                    let kind = match m {
                        Mnemonic::Shlx => AluKind::Shl,
                        Mnemonic::Shrx => AluKind::Shr,
                        Mnemonic::Sarx => AluKind::Sar,
                        _ => unreachable!(),
                    };
                    let (res, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Shift {
                            kind,
                            width: w,
                            val,
                            count: cnt,
                            prev_flags: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.write_operand(&inst, 0, w, res.expect("bmi2 shift"))?;
                }
                Mnemonic::Stosq if inst.has_rep_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepStos {
                            elem_w: Width::W64,
                            dst,
                            val: rax,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let sh3 = builder.emit_const(Width::W64, 3, rip);
                    let (bytes_cnt, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Shl,
                            width: Width::W64,
                            lhs: cnt,
                            rhs: Some(sh3),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: bytes_cnt,
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsq if inst.has_rep_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let (elem_w, shift) = match m {
                        Mnemonic::Movsb => (Width::W8, 0u64),
                        Mnemonic::Movsw => (Width::W16, 1u64),
                        Mnemonic::Movsq => (Width::W64, 3u64),
                        _ => unreachable!(),
                    };
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let src_v = builder.read_gpr_full(Gpr::Rsi);
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepMovs {
                            elem_w,
                            dst,
                            src: src_v,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let bytes_cnt = if shift == 0 {
                        cnt
                    } else {
                        let sh = builder.emit_const(Width::W64, shift, rip);
                        builder
                            .emit(
                                Some(Width::W64),
                                false,
                                X86Op::Alu {
                                    kind: AluKind::Shl,
                                    width: Width::W64,
                                    lhs: cnt,
                                    rhs: Some(sh),
                                    carry_in: None,
                                    flag_needed: false,
                                },
                                rip,
                            )
                            .0
                            .unwrap()
                    };
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(bytes_cnt),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rsi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: src_v,
                            rhs: Some(bytes_cnt),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rsi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rsi, new_rsi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Movsd
                    if inst.op_kind(0) != OpKind::Register
                        && inst.op_kind(1) != OpKind::Register
                        && inst.has_rep_prefix() =>
                {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let src_v = builder.read_gpr_full(Gpr::Rsi);
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    builder.emit(
                        None,
                        false,
                        X86Op::RepMovs {
                            elem_w: Width::W32,
                            dst,
                            src: src_v,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let sh2 = builder.emit_const(Width::W64, 2, rip);
                    let bytes_cnt = builder
                        .emit(
                            Some(Width::W64),
                            false,
                            X86Op::Alu {
                                kind: AluKind::Shl,
                                width: Width::W64,
                                lhs: cnt,
                                rhs: Some(sh2),
                                carry_in: None,
                                flag_needed: false,
                            },
                            rip,
                        )
                        .0
                        .unwrap();
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(bytes_cnt),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rsi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: src_v,
                            rhs: Some(bytes_cnt),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let zero = builder.emit_const(Width::W64, 0, rip);
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rsi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rsi, new_rsi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, zero);
                }
                Mnemonic::Scasb if inst.has_rep_prefix() || inst.has_repne_prefix() => {
                    if !df_known_zero {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let dst = builder.read_gpr_full(Gpr::Rdi);
                    let rax = builder.read_gpr_full(Gpr::Rax);
                    let (val8, _) = builder.emit(Some(Width::W8), false, X86Op::Trunc(Width::W8, rax), rip);
                    let val8 = val8.unwrap();
                    let cnt = builder.read_gpr_full(Gpr::Rcx);
                    let (rem, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::RepScas {
                            elem_w: Width::W8,
                            rep_ne: inst.has_repne_prefix(),
                            dst,
                            val: val8,
                            count: cnt,
                            df_zero: true,
                        },
                        rip,
                    );
                    let rem = rem.unwrap();
                    let (adv, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Sub,
                            width: Width::W64,
                            lhs: cnt,
                            rhs: Some(rem),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (new_rdi, _) = builder.emit(
                        Some(Width::W64),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Add,
                            width: Width::W64,
                            lhs: dst,
                            rhs: Some(adv.unwrap()),
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    builder.written_gprs.insert(Gpr::Rdi);
                    builder.written_gprs.insert(Gpr::Rcx);
                    builder.cur_gpr.insert(Gpr::Rdi, new_rdi.unwrap());
                    builder.cur_gpr.insert(Gpr::Rcx, rem);
                }
                Mnemonic::Call => {
                    if has_std {
                        df_known_zero = false;
                    }
                    let next_rip = inst.next_ip();
                    let in_gprs: Vec<(Gpr, ValueId)> = Gpr::ALL
                        .iter()
                        .map(|&g| (g, builder.read_gpr_full(g)))
                        .collect();
                    // Unknown #151: Include any XMM already read OR written (`cur_xmm`), not just
                    // `written_xmms`, so pass-through FP arguments (e.g. `stbtt__tesselate_curve`
                    // forwarding `xmm2`/`xmm3` unmodified to its recursive call) are never dropped.
                    let in_xmms: Vec<(Xmm, ValueId)> = Xmm::ALL
                        .iter()
                        .filter(|&&x| builder.written_xmms.contains(&x) || builder.cur_xmm.contains_key(&x))
                        .map(|&x| (x, builder.read_xmm(x)))
                        .collect();
                    let call_tok = if matches!(
                        inst.op_kind(0),
                        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                    ) && cfg.known_callees.contains(&inst.near_branch_target())
                    {
                        let target_va = inst.near_branch_target();
                        let (tok, _) = builder.emit(
                            Some(Width::W64),
                            false,
                            X86Op::CallDirect {
                                target_va,
                                next_rip,
                                in_gprs,
                                in_xmms,
                            },
                            rip,
                        );
                        tok.unwrap()
                    } else {
                        let target_v = if matches!(
                            inst.op_kind(0),
                            OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                        ) {
                            let target_va = inst.near_branch_target();
                            let (tv, _) = builder.emit(
                                Some(Width::W64),
                                false,
                                X86Op::Lea(AddrExpr {
                                    base: None,
                                    index: None,
                                    disp: target_va as i64,
                                    rip_rel: true,
                                    seg_gs: false,
                                }),
                                rip,
                            );
                            tv.unwrap()
                        } else {
                            builder.read_operand(inst, 0, Width::W64)?
                        };
                        let deopt = builder.snapshot_deopt(next_rip);
                        let (tok, _) = builder.emit(
                            Some(Width::W64),
                            false,
                            X86Op::CallExternal {
                                target: target_v,
                                next_rip,
                                deopt,
                                in_xmms,
                            },
                            rip,
                        );
                        tok.unwrap()
                    };
                    for g in Gpr::ALL {
                        let (rv, _) = builder.emit(
                            Some(Width::W64),
                            false,
                            X86Op::CallResultGpr {
                                call_id: call_tok,
                                gpr: g,
                            },
                            rip,
                        );
                        builder.cur_gpr.insert(g, rv.unwrap());
                        if matches!(
                            g,
                            Gpr::Rax | Gpr::Rcx | Gpr::Rdx | Gpr::R8 | Gpr::R9 | Gpr::R10 | Gpr::R11 | Gpr::Rsp
                        ) {
                            builder.written_gprs.insert(g);
                        }
                    }
                    for x in Xmm::ALL {
                        if builder.written_xmms.contains(&x)
                            || x.0 < 6
                        {
                            let (rv, _) = builder.emit(
                                Some(Width::W128),
                                false,
                                X86Op::CallResultXmm {
                                    call_id: call_tok,
                                    xmm: x,
                                },
                                rip,
                            );
                            builder.cur_xmm.insert(x, rv.unwrap());
                            if x.0 < 6 {
                                builder.written_xmms.insert(x);
                            }
                        }
                    }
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
                    let new_rsp_v = new_rsp.unwrap_or(rsp);
                    builder.written_gprs.insert(Gpr::Rsp);
                    builder.cur_gpr.insert(Gpr::Rsp, new_rsp_v);
                    let ret_val = Some(builder.read_gpr_full(Gpr::Rax));
                    let out_gprs: Vec<(Gpr, ValueId)> = Gpr::ALL
                        .iter()
                        .filter_map(|&g| {
                            if builder.written_gprs.contains(&g) {
                                Some((g, builder.cur_gpr[&g]))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let out_xmms: Vec<(Xmm, ValueId)> = Xmm::ALL
                        .iter()
                        .filter_map(|&x| {
                            if builder.written_xmms.contains(&x) {
                                Some((x, builder.cur_xmm[&x]))
                            } else {
                                None
                            }
                        })
                        .collect();
                    term = Some(Terminator::Ret {
                        ret_val,
                        rsp_out: new_rsp_v,
                        out_gprs,
                        out_xmms,
                    });
                    break;
                }
                // Stage D Core: SSE2 128-bit packed & scalar FP moves, arithmetic, bitwise, UCOMISS/UCOMISD
                Mnemonic::Movaps | Mnemonic::Movapd | Mnemonic::Movups | Mnemonic::Movupd | Mnemonic::Movdqa | Mnemonic::Movdqu => {
                    if inst.op_kind(0) == OpKind::Memory {
                        let (addr, prov) = builder.build_mem_addr(&inst)?;
                        let src_x = decode_xmm(inst.op_register(1)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM src, got {:?}", inst.op_register(1)),
                            }
                        })?;
                        let val = builder.read_xmm(src_x);
                        builder.emit(
                            None,
                            false,
                            X86Op::Store {
                                ty: MemType::V128,
                                addr,
                                val,
                                prov,
                                order: MemOrder::TsoRelease,
                            },
                            rip,
                        );
                    } else {
                        let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                            }
                        })?;
                        let val = builder.read_xmm_or_mem_v128(&inst, 1)?;
                        builder.write_xmm(dst_x, val);
                    }
                }
                Mnemonic::Movq | Mnemonic::Movd => {
                    let (w, fp_w) = if m == Mnemonic::Movq {
                        (Width::W64, FpWidth::F64)
                    } else {
                        (Width::W32, FpWidth::F32)
                    };
                    let op0_xmm = if inst.op_kind(0) == OpKind::Register {
                        decode_xmm(inst.op_register(0))
                    } else {
                        None
                    };
                    let op1_xmm = if inst.op_kind(1) == OpKind::Register {
                        decode_xmm(inst.op_register(1))
                    } else {
                        None
                    };
                    if let Some(dst_x) = op0_xmm {
                        if let Some(src_x) = op1_xmm {
                            let sv = builder.read_xmm(src_x);
                            let (lo, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::MovXmmToGpr { width: w, src: sv },
                                rip,
                            );
                            let (res, _) = builder.emit(
                                Some(Width::W128),
                                false,
                                X86Op::MovGprToXmm { width: w, src: lo.unwrap() },
                                rip,
                            );
                            builder.write_xmm(dst_x, res.unwrap());
                        } else if inst.op_kind(1) == OpKind::Memory {
                            let val = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                            builder.write_xmm(dst_x, val);
                        } else {
                            let gv = builder.read_operand(&inst, 1, w)?;
                            let (res, _) = builder.emit(
                                Some(Width::W128),
                                false,
                                X86Op::MovGprToXmm { width: w, src: gv },
                                rip,
                            );
                            builder.write_xmm(dst_x, res.unwrap());
                        }
                    } else if let Some(src_x) = op1_xmm {
                        let sv = builder.read_xmm(src_x);
                        if inst.op_kind(0) == OpKind::Memory {
                            let (addr, prov) = builder.build_mem_addr(&inst)?;
                            builder.emit(
                                None,
                                false,
                                X86Op::StoreScalarFp {
                                    fp_w,
                                    addr,
                                    val: sv,
                                    prov,
                                    order: MemOrder::TsoRelease,
                                },
                                rip,
                            );
                        } else {
                            let (gv, _) = builder.emit(
                                Some(w),
                                false,
                                X86Op::MovXmmToGpr { width: w, src: sv },
                                rip,
                            );
                            builder.write_operand(&inst, 0, w, gv.unwrap())?;
                        }
                    } else {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                }
                Mnemonic::Movss | Mnemonic::Movsd => {
                    let fp_w = if m == Mnemonic::Movss {
                        FpWidth::F32
                    } else {
                        FpWidth::F64
                    };
                    if inst.op_kind(0) == OpKind::Memory {
                        let (addr, prov) = builder.build_mem_addr(&inst)?;
                        let src_x = decode_xmm(inst.op_register(1)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM src, got {:?}", inst.op_register(1)),
                            }
                        })?;
                        let val = builder.read_xmm(src_x);
                        builder.emit(
                            None,
                            false,
                            X86Op::StoreScalarFp {
                                fp_w,
                                addr,
                                val,
                                prov,
                                order: MemOrder::TsoRelease,
                            },
                            rip,
                        );
                    } else {
                        let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                            }
                        })?;
                        if inst.op_kind(1) == OpKind::Memory {
                            let val = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                            builder.write_xmm(dst_x, val);
                        } else {
                            let dst_v = builder.read_xmm(dst_x);
                            let src_v = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                            let (res, _) = builder.emit(
                                Some(Width::W128),
                                false,
                                X86Op::MergeScalarFp {
                                    fp_w,
                                    dst_vec: dst_v,
                                    src_vec: src_v,
                                },
                                rip,
                            );
                            builder.write_xmm(dst_x, res.expect("merge scalar fp"));
                        }
                    }
                }
                Mnemonic::Addss
                | Mnemonic::Subss
                | Mnemonic::Mulss
                | Mnemonic::Divss
                | Mnemonic::Minss
                | Mnemonic::Maxss
                | Mnemonic::Addsd
                | Mnemonic::Subsd
                | Mnemonic::Mulsd
                | Mnemonic::Divsd
                | Mnemonic::Minsd
                | Mnemonic::Maxsd => {
                    let (op, fp_w) = match m {
                        Mnemonic::Addss => (FpBinOp::Add, FpWidth::F32),
                        Mnemonic::Subss => (FpBinOp::Sub, FpWidth::F32),
                        Mnemonic::Mulss => (FpBinOp::Mul, FpWidth::F32),
                        Mnemonic::Divss => (FpBinOp::Div, FpWidth::F32),
                        Mnemonic::Minss => (FpBinOp::Min, FpWidth::F32),
                        Mnemonic::Maxss => (FpBinOp::Max, FpWidth::F32),
                        Mnemonic::Addsd => (FpBinOp::Add, FpWidth::F64),
                        Mnemonic::Subsd => (FpBinOp::Sub, FpWidth::F64),
                        Mnemonic::Mulsd => (FpBinOp::Mul, FpWidth::F64),
                        Mnemonic::Divsd => (FpBinOp::Div, FpWidth::F64),
                        Mnemonic::Minsd => (FpBinOp::Min, FpWidth::F64),
                        Mnemonic::Maxsd => (FpBinOp::Max, FpWidth::F64),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let dst_v = builder.read_xmm(dst_x);
                    let src_v = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::ScalarFp {
                            op,
                            fp_w,
                            dst_vec: dst_v,
                            src_vec: src_v,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("scalar fp"));
                }
                Mnemonic::Addps
                | Mnemonic::Subps
                | Mnemonic::Mulps
                | Mnemonic::Divps
                | Mnemonic::Minps
                | Mnemonic::Maxps
                | Mnemonic::Addpd
                | Mnemonic::Subpd
                | Mnemonic::Mulpd
                | Mnemonic::Divpd
                | Mnemonic::Minpd
                | Mnemonic::Maxpd => {
                    let (op, fp_w) = match m {
                        Mnemonic::Addps => (FpBinOp::Add, FpWidth::F32),
                        Mnemonic::Subps => (FpBinOp::Sub, FpWidth::F32),
                        Mnemonic::Mulps => (FpBinOp::Mul, FpWidth::F32),
                        Mnemonic::Divps => (FpBinOp::Div, FpWidth::F32),
                        Mnemonic::Minps => (FpBinOp::Min, FpWidth::F32),
                        Mnemonic::Maxps => (FpBinOp::Max, FpWidth::F32),
                        Mnemonic::Addpd => (FpBinOp::Add, FpWidth::F64),
                        Mnemonic::Subpd => (FpBinOp::Sub, FpWidth::F64),
                        Mnemonic::Mulpd => (FpBinOp::Mul, FpWidth::F64),
                        Mnemonic::Divpd => (FpBinOp::Div, FpWidth::F64),
                        Mnemonic::Minpd => (FpBinOp::Min, FpWidth::F64),
                        Mnemonic::Maxpd => (FpBinOp::Max, FpWidth::F64),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::PackedFp { op, fp_w, lhs, rhs },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("packed fp"));
                }
                Mnemonic::Xorps
                | Mnemonic::Xorpd
                | Mnemonic::Pxor
                | Mnemonic::Andps
                | Mnemonic::Andpd
                | Mnemonic::Pand
                | Mnemonic::Orps
                | Mnemonic::Orpd
                | Mnemonic::Por
                | Mnemonic::Andnps
                | Mnemonic::Andnpd
                | Mnemonic::Pandn => {
                    let op = match m {
                        Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Pxor => VecBitOp::Xor,
                        Mnemonic::Andps | Mnemonic::Andpd | Mnemonic::Pand => VecBitOp::And,
                        Mnemonic::Orps | Mnemonic::Orpd | Mnemonic::Por => VecBitOp::Or,
                        Mnemonic::Andnps | Mnemonic::Andnpd | Mnemonic::Pandn => VecBitOp::AndNot,
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let self_xor = op == VecBitOp::Xor
                        && inst.op_kind(1) == OpKind::Register
                        && inst.op_register(0) == inst.op_register(1);
                    if self_xor {
                        let (res, _) = builder.emit(Some(Width::W128), false, X86Op::ZeroXmm, rip);
                        builder.write_xmm(dst_x, res.expect("zero xmm"));
                    } else {
                        let lhs = builder.read_xmm(dst_x);
                        let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                        let (res, _) = builder.emit(
                            Some(Width::W128),
                            false,
                            X86Op::VecBitwise { op, lhs, rhs },
                            rip,
                        );
                        builder.write_xmm(dst_x, res.expect("vec bitwise"));
                    }
                }
                Mnemonic::Ucomiss | Mnemonic::Ucomisd | Mnemonic::Comiss | Mnemonic::Comisd => {
                    let fp_w = if matches!(m, Mnemonic::Ucomiss | Mnemonic::Comiss) {
                        FpWidth::F32
                    } else {
                        FpWidth::F64
                    };
                    let lhs_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM lhs, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(lhs_x);
                    let rhs = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                    builder.emit(None, true, X86Op::FpCmp { fp_w, lhs, rhs }, rip);
                }
                Mnemonic::Unpcklps
                | Mnemonic::Unpckhps
                | Mnemonic::Unpcklpd
                | Mnemonic::Unpckhpd
                | Mnemonic::Punpckldq
                | Mnemonic::Punpckhdq
                | Mnemonic::Punpcklqdq
                | Mnemonic::Punpckhqdq
                | Mnemonic::Movlhps
                | Mnemonic::Movhlps
                | Mnemonic::Shufps
                | Mnemonic::Shufpd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (fp_w, mask, lanes) = match m {
                        Mnemonic::Unpcklps | Mnemonic::Punpckldq => (FpWidth::F32, [0, 4, 1, 5], 4),
                        Mnemonic::Unpckhps | Mnemonic::Punpckhdq => (FpWidth::F32, [2, 6, 3, 7], 4),
                        Mnemonic::Unpcklpd | Mnemonic::Punpcklqdq => (FpWidth::F64, [0, 2, 0, 0], 2),
                        Mnemonic::Unpckhpd | Mnemonic::Punpckhqdq => (FpWidth::F64, [1, 3, 0, 0], 2),
                        Mnemonic::Movlhps => (FpWidth::F32, [0, 1, 4, 5], 4),
                        Mnemonic::Movhlps => (FpWidth::F32, [6, 7, 2, 3], 4),
                        Mnemonic::Shufps => {
                            let imm = inst.immediate8() as u32;
                            (
                                FpWidth::F32,
                                [
                                    imm & 3,
                                    (imm >> 2) & 3,
                                    4 + ((imm >> 4) & 3),
                                    4 + ((imm >> 6) & 3),
                                ],
                                4,
                            )
                        }
                        Mnemonic::Shufpd => {
                            let imm = inst.immediate8() as u32;
                            (FpWidth::F64, [imm & 1, 2 + ((imm >> 1) & 1), 0, 0], 2)
                        }
                        _ => unreachable!(),
                    };
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecShuffle {
                            fp_w,
                            lhs,
                            rhs,
                            mask,
                            lanes,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("vec shuffle"));
                }
                Mnemonic::Pshufd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let imm = inst.immediate8() as u32;
                    let mask = [
                        imm & 3,
                        (imm >> 2) & 3,
                        (imm >> 4) & 3,
                        (imm >> 6) & 3,
                    ];
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecShuffle {
                            fp_w: FpWidth::F32,
                            lhs: src,
                            rhs: src,
                            mask,
                            lanes: 4,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("pshufd"));
                }
                Mnemonic::Movddup => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F64)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecShuffle {
                            fp_w: FpWidth::F64,
                            lhs: src,
                            rhs: src,
                            mask: [0, 0, 0, 0],
                            lanes: 2,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("movddup"));
                }
                Mnemonic::Pmovmskb | Mnemonic::Movmskps | Mnemonic::Movmskpd => {
                    let elem_bits = match inst.mnemonic() {
                        Mnemonic::Pmovmskb => 8u8,
                        Mnemonic::Movmskps => 32u8,
                        Mnemonic::Movmskpd => 64u8,
                        _ => unreachable!(),
                    };
                    let w = builder.operand_width(&inst, 0)?;
                    let src_x = decode_xmm(inst.op_register(1)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM src for {:?}, got {:?}", inst.mnemonic(), inst.op_register(1)),
                        }
                    })?;
                    let src = builder.read_xmm(src_x);
                    let (res, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::VecMoveMask { elem_bits, src },
                        rip,
                    );
                    builder.write_operand(&inst, 0, w, res.expect("movmsk"))?;
                }
                Mnemonic::Cvtps2pd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) =
                        builder.emit(Some(Width::W128), false, X86Op::CvtPs2Pd { src }, rip);
                    builder.write_xmm(dst_x, res.expect("cvtps2pd"));
                }
                Mnemonic::Cvttsd2si => {
                    let w = builder.operand_width(&inst, 0)?;
                    let src = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F64)?;
                    let (res, _) =
                        builder.emit(Some(w), false, X86Op::CvtTsd2Si { width: w, src }, rip);
                    builder.write_operand(&inst, 0, w, res.expect("cvttsd2si"))?;
                }
                Mnemonic::Cvttss2si => {
                    let w = builder.operand_width(&inst, 0)?;
                    let src = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F32)?;
                    let (res, _) =
                        builder.emit(Some(w), false, X86Op::CvtTss2Si { width: w, src }, rip);
                    builder.write_operand(&inst, 0, w, res.expect("cvttss2si"))?;
                }
                Mnemonic::Cvtdq2ps => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Cvtdq2ps, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(Some(Width::W128), false, X86Op::CvtDq2Ps { src }, rip);
                    builder.write_xmm(dst_x, res.expect("cvtdq2ps"));
                }
                Mnemonic::Cvtpd2ps => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Cvtpd2ps, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(Some(Width::W128), false, X86Op::CvtPd2Ps { src }, rip);
                    builder.write_xmm(dst_x, res.expect("cvtpd2ps"));
                }
                Mnemonic::Cvtdq2pd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Cvtdq2pd, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(Some(Width::W128), false, X86Op::CvtDq2Pd { src }, rip);
                    builder.write_xmm(dst_x, res.expect("cvtdq2pd"));
                }
                Mnemonic::Cvttps2dq => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Cvttps2dq, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(Some(Width::W128), false, X86Op::CvtTps2Dq { src }, rip);
                    builder.write_xmm(dst_x, res.expect("cvttps2dq"));
                }
                Mnemonic::Movlps | Mnemonic::Movlpd => {
                    if inst.op_kind(0) == OpKind::Register {
                        let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                            }
                        })?;
                        let dst_vec = builder.read_xmm(dst_x);
                        let src_vec = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F64)?;
                        let (res, _) = builder.emit(
                            Some(Width::W128),
                            false,
                            X86Op::MergeScalarFp { fp_w: FpWidth::F64, dst_vec, src_vec },
                            rip,
                        );
                        builder.write_xmm(dst_x, res.expect("movlps/lpd load"));
                    } else {
                        let src_x = decode_xmm(inst.op_register(1)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM src for {:?}, got {:?}", m, inst.op_register(1)),
                            }
                        })?;
                        let (addr, prov) = builder.build_mem_addr(&inst)?;
                        let val = builder.read_xmm(src_x);
                        builder.emit(
                            None,
                            false,
                            X86Op::StoreScalarFp {
                                fp_w: FpWidth::F64,
                                addr,
                                val,
                                prov,
                                order: MemOrder::TsoRelease,
                            },
                            rip,
                        );
                    }
                }
                Mnemonic::Movhps | Mnemonic::Movhpd => {
                    if inst.op_kind(0) == OpKind::Register {
                        let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                            }
                        })?;
                        let dst_vec = builder.read_xmm(dst_x);
                        let loaded = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F64)?;
                        let (res, _) = builder.emit(
                            Some(Width::W128),
                            false,
                            X86Op::VecShuffle {
                                fp_w: FpWidth::F64,
                                lhs: dst_vec,
                                rhs: loaded,
                                mask: [0, 2, 0, 0],
                                lanes: 2,
                            },
                            rip,
                        );
                        builder.write_xmm(dst_x, res.expect("movhps/hpd load"));
                    } else {
                        let src_x = decode_xmm(inst.op_register(1)).ok_or_else(|| {
                            LiftError::UnsupportedOperand {
                                rip,
                                detail: format!("expected XMM src for {:?}, got {:?}", m, inst.op_register(1)),
                            }
                        })?;
                        let (addr, prov) = builder.build_mem_addr(&inst)?;
                        let src_vec = builder.read_xmm(src_x);
                        let (hi, _) = builder.emit(
                            Some(Width::W128),
                            false,
                            X86Op::VecShuffle {
                                fp_w: FpWidth::F64,
                                lhs: src_vec,
                                rhs: src_vec,
                                mask: [1, 1, 0, 0],
                                lanes: 2,
                            },
                            rip,
                        );
                        builder.emit(
                            None,
                            false,
                            X86Op::StoreScalarFp {
                                fp_w: FpWidth::F64,
                                addr,
                                val: hi.expect("movhps/hpd extract hi"),
                                prov,
                                order: MemOrder::TsoRelease,
                            },
                            rip,
                        );
                    }
                }
                Mnemonic::Paddb | Mnemonic::Paddw | Mnemonic::Paddd | Mnemonic::Paddq
                | Mnemonic::Psubb | Mnemonic::Psubw | Mnemonic::Psubd | Mnemonic::Psubq
                | Mnemonic::Pcmpgtb | Mnemonic::Pcmpgtw | Mnemonic::Pcmpgtd
                | Mnemonic::Pcmpeqb | Mnemonic::Pcmpeqw | Mnemonic::Pcmpeqd
                | Mnemonic::Pmuludq
                | Mnemonic::Psubusb
                | Mnemonic::Pavgb
                | Mnemonic::Pavgw
                | Mnemonic::Psadbw => {
                    let (op, elem_bits) = match m {
                        Mnemonic::Paddb => (VecIntBinOp::Add, 8u8),
                        Mnemonic::Paddw => (VecIntBinOp::Add, 16u8),
                        Mnemonic::Paddd => (VecIntBinOp::Add, 32u8),
                        Mnemonic::Paddq => (VecIntBinOp::Add, 64u8),
                        Mnemonic::Psubb => (VecIntBinOp::Sub, 8u8),
                        Mnemonic::Psubw => (VecIntBinOp::Sub, 16u8),
                        Mnemonic::Psubd => (VecIntBinOp::Sub, 32u8),
                        Mnemonic::Psubq => (VecIntBinOp::Sub, 64u8),
                        Mnemonic::Pcmpgtb => (VecIntBinOp::CmpGt, 8u8),
                        Mnemonic::Pcmpgtw => (VecIntBinOp::CmpGt, 16u8),
                        Mnemonic::Pcmpgtd => (VecIntBinOp::CmpGt, 32u8),
                        Mnemonic::Pcmpeqb => (VecIntBinOp::CmpEq, 8u8),
                        Mnemonic::Pcmpeqw => (VecIntBinOp::CmpEq, 16u8),
                        Mnemonic::Pcmpeqd => (VecIntBinOp::CmpEq, 32u8),
                        Mnemonic::Pmuludq => (VecIntBinOp::MulUdq, 64u8),
                        Mnemonic::Psubusb => (VecIntBinOp::SubUsat, 8u8),
                        Mnemonic::Pavgb => (VecIntBinOp::AvgU, 8u8),
                        Mnemonic::Pavgw => (VecIntBinOp::AvgU, 16u8),
                        Mnemonic::Psadbw => (VecIntBinOp::SadU8, 8u8),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecIntBin { op, elem_bits, lhs, rhs },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("vec int bin"));
                }
                Mnemonic::Psllw | Mnemonic::Pslld | Mnemonic::Psllq
                | Mnemonic::Psrlw | Mnemonic::Psrld | Mnemonic::Psrlq
                | Mnemonic::Psraw | Mnemonic::Psrad => {
                    let (op, elem_bits) = match m {
                        Mnemonic::Psllw => (VecShiftOp::Shl, 16u8),
                        Mnemonic::Pslld => (VecShiftOp::Shl, 32u8),
                        Mnemonic::Psllq => (VecShiftOp::Shl, 64u8),
                        Mnemonic::Psrlw => (VecShiftOp::Lshr, 16u8),
                        Mnemonic::Psrld => (VecShiftOp::Lshr, 32u8),
                        Mnemonic::Psrlq => (VecShiftOp::Lshr, 64u8),
                        Mnemonic::Psraw => (VecShiftOp::Ashr, 16u8),
                        Mnemonic::Psrad => (VecShiftOp::Ashr, 32u8),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm(dst_x);
                    let ir_op = if inst.op_kind(1) == OpKind::Immediate8 {
                        X86Op::VecIntShiftImm { op, elem_bits, src, count: inst.immediate8() }
                    } else {
                        let count_vec = builder.read_xmm_or_mem_v128(&inst, 1)?;
                        X86Op::VecIntShiftVar { op, elem_bits, src, count_vec }
                    };
                    let (res, _) = builder.emit(Some(Width::W128), false, ir_op, rip);
                    builder.write_xmm(dst_x, res.expect("vec int shift"));
                }
                Mnemonic::Pinsrw => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Pinsrw, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm(dst_x);
                    let val = if inst.op_kind(1) == OpKind::Memory {
                        builder.read_operand(inst, 1, Width::W16)?
                    } else {
                        let r32 = builder.read_operand(inst, 1, Width::W32)?;
                        builder.emit(Some(Width::W16), false, X86Op::Trunc(Width::W16, r32), rip).0.unwrap()
                    };
                    let lane = inst.immediate8() & 7;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecInsertWord { src, val, lane },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("pinsrw"));
                }
                Mnemonic::Packuswb => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for Packuswb, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecPackUsWb { lhs, rhs },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("packuswb"));
                }
                Mnemonic::Psrldq | Mnemonic::Pslldq => {
                    if inst.op_kind(1) != OpKind::Immediate8 {
                        return Err(LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("non-imm8 shift count for {:?}", m),
                        });
                    }
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm(dst_x);
                    let bytes = inst.immediate8();
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecByteShift {
                            left: m == Mnemonic::Pslldq,
                            src,
                            bytes,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("vec byte shift"));
                }
                Mnemonic::Punpcklbw | Mnemonic::Punpcklwd | Mnemonic::Punpckhbw | Mnemonic::Punpckhwd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                        }
                    })?;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (elem_bits, high) = match m {
                        Mnemonic::Punpcklbw => (8u8, false),
                        Mnemonic::Punpcklwd => (16u8, false),
                        Mnemonic::Punpckhbw => (8u8, true),
                        Mnemonic::Punpckhwd => (16u8, true),
                        _ => unreachable!(),
                    };
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecUnpack { elem_bits, high, lhs, rhs },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("vec unpack"));
                }
                Mnemonic::Pshuflw | Mnemonic::Pshufhw => {
                    if inst.op_kind(2) != OpKind::Immediate8 {
                        return Err(LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("non-imm8 shuffle mask for {:?}", m),
                        });
                    }
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst for {:?}, got {:?}", m, inst.op_register(0)),
                        }
                    })?;
                    let src = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let imm8 = inst.immediate8();
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::VecShuffle16 {
                            high: m == Mnemonic::Pshufhw,
                            src,
                            imm8,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("vec shuffle16"));
                }
                Mnemonic::Rorx => {
                    let w = builder.operand_width(&inst, 0)?;
                    if !matches!(w, Width::W32 | Width::W64) || inst.op_kind(2) != OpKind::Immediate8 {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let src = builder.read_operand(&inst, 1, w)?;
                    let imm = inst.immediate8();
                    let (res, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Rorx { width: w, src, imm },
                        rip,
                    );
                    builder.write_operand(&inst, 0, w, res.expect("rorx"))?;
                }
                Mnemonic::Andn => {
                    let w = builder.operand_width(&inst, 0)?;
                    let src1 = builder.read_operand(&inst, 1, w)?;
                    let src2 = builder.read_operand(&inst, 2, w)?;
                    let (not1, _) = builder.emit(
                        Some(w),
                        false,
                        X86Op::Alu {
                            kind: AluKind::Not,
                            width: w,
                            lhs: src1,
                            rhs: None,
                            carry_in: None,
                            flag_needed: false,
                        },
                        rip,
                    );
                    let (res, flg) = builder.emit(
                        Some(w),
                        true,
                        X86Op::Alu {
                            kind: AluKind::And,
                            width: w,
                            lhs: not1.expect("andn not1"),
                            rhs: Some(src2),
                            carry_in: None,
                            flag_needed: true,
                        },
                        rip,
                    );
                    builder.write_operand(&inst, 0, w, res.expect("andn res"))?;
                    builder.cur_flags = flg.expect("andn flags");
                }
                Mnemonic::Ud2 | Mnemonic::Int3 => {
                    // Cold trap after noreturn calls (e.g. MSVC/Clang `__fastfail` /
                    // `std::vector::__throw_length_error` followed by `int3` padding).
                    // Lifting as a cold `Terminator::Deopt` avoids failing the entire
                    // enclosing function (Unknown #186).
                    let tv = builder.emit_const(Width::W64, rip, rip);
                    let deopt = builder.snapshot_deopt(rip);
                    term = Some(Terminator::Deopt { target_rip: tv, deopt });
                    break;
                }
                Mnemonic::Cvtss2sd => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let dst_vec = builder.read_xmm(dst_x);
                    let src = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F32)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::CvtSs2Sd { dst_vec, src },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("cvtss2sd"));
                }
                Mnemonic::Cvtsd2ss => {
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let dst_vec = builder.read_xmm(dst_x);
                    let src = builder.read_xmm_or_mem_scalar_fp(&inst, 1, FpWidth::F64)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::CvtSd2Ss { dst_vec, src },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("cvtsd2ss"));
                }
                Mnemonic::Cvtsi2ss | Mnemonic::Cvtsi2sd => {
                    let fp_w = if m == Mnemonic::Cvtsi2ss { FpWidth::F32 } else { FpWidth::F64 };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let int_w = builder.operand_width(&inst, 1)?;
                    let dst_vec = builder.read_xmm(dst_x);
                    let src = builder.read_operand(&inst, 1, int_w)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::CvtSi2Fp { fp_w, int_w, dst_vec, src },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("cvtsi2fp"));
                }
                Mnemonic::Sqrtss | Mnemonic::Sqrtsd | Mnemonic::Rcpss | Mnemonic::Rsqrtss => {
                    let (op, fp_w) = match m {
                        Mnemonic::Sqrtss => (FpBinOp::Sqrt, FpWidth::F32),
                        Mnemonic::Sqrtsd => (FpBinOp::Sqrt, FpWidth::F64),
                        Mnemonic::Rcpss => (FpBinOp::Rcp, FpWidth::F32),
                        Mnemonic::Rsqrtss => (FpBinOp::Rsqrt, FpWidth::F32),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let dst_vec = builder.read_xmm(dst_x);
                    let src_vec = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::ScalarFp {
                            op,
                            fp_w,
                            dst_vec,
                            src_vec,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("scalar fp unary"));
                }
                Mnemonic::Sqrtps | Mnemonic::Sqrtpd | Mnemonic::Rcpps | Mnemonic::Rsqrtps => {
                    let (op, fp_w) = match m {
                        Mnemonic::Sqrtps => (FpBinOp::Sqrt, FpWidth::F32),
                        Mnemonic::Sqrtpd => (FpBinOp::Sqrt, FpWidth::F64),
                        Mnemonic::Rcpps => (FpBinOp::Rcp, FpWidth::F32),
                        Mnemonic::Rsqrtps => (FpBinOp::Rsqrt, FpWidth::F32),
                        _ => unreachable!(),
                    };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::PackedFp {
                            op,
                            fp_w,
                            lhs: rhs,
                            rhs,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("packed fp unary"));
                }
                Mnemonic::Cmpss | Mnemonic::Cmpsd => {
                    let fp_w = if m == Mnemonic::Cmpss { FpWidth::F32 } else { FpWidth::F64 };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let pred = (inst.immediate(2) & 7) as u8;
                    let dst_vec = builder.read_xmm(dst_x);
                    let src_vec = builder.read_xmm_or_mem_scalar_fp(&inst, 1, fp_w)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::ScalarFpCmpMask {
                            pred,
                            fp_w,
                            dst_vec,
                            src_vec,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("cmpss/cmpsd"));
                }
                Mnemonic::Cmpps | Mnemonic::Cmppd => {
                    let fp_w = if m == Mnemonic::Cmpps { FpWidth::F32 } else { FpWidth::F64 };
                    let dst_x = decode_xmm(inst.op_register(0)).ok_or_else(|| {
                        LiftError::UnsupportedOperand {
                            rip,
                            detail: format!("expected XMM dst, got {:?}", inst.op_register(0)),
                        }
                    })?;
                    let pred = (inst.immediate(2) & 7) as u8;
                    let lhs = builder.read_xmm(dst_x);
                    let rhs = builder.read_xmm_or_mem_v128(&inst, 1)?;
                    let (res, _) = builder.emit(
                        Some(Width::W128),
                        false,
                        X86Op::PackedFpCmpMask {
                            pred,
                            fp_w,
                            lhs,
                            rhs,
                        },
                        rip,
                    );
                    builder.write_xmm(dst_x, res.expect("cmpps/cmppd"));
                }
                // --- Phase 5.3: First-Class Static-Depth SSA `double` x87 FPU Modeling ---
                Mnemonic::Fld => {
                    if crate::x87::is_ext80_memory(inst) {
                        if builder.cur_x87.is_empty() {
                            let tv = builder.emit_const(Width::W64, rip, rip);
                            let deopt = builder.snapshot_deopt(rip);
                            term = Some(Terminator::Deopt { target_rip: tv, deopt });
                            break;
                        }
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    if builder.cur_x87.len() >= 8 {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let val = if inst.op_kind(0) == OpKind::Register {
                        let idx = crate::x87::st_reg_index(inst.op0_register()).ok_or(
                            LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                        )? as usize;
                        *builder.cur_x87.get(idx).ok_or(
                            LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                        )?
                    } else {
                        match inst.memory_size() {
                            iced_x86::MemorySize::Float32 | iced_x86::MemorySize::UInt32 | iced_x86::MemorySize::Int32 => {
                                let bits32 = builder.read_operand(inst, 0, Width::W32)?;
                                builder.emit(Some(Width::W64), false, X86Op::X87F32ToF64(bits32), rip).0.unwrap()
                            }
                            iced_x86::MemorySize::Float64 | iced_x86::MemorySize::UInt64 | iced_x86::MemorySize::Int64 => {
                                builder.read_operand(inst, 0, Width::W64)?
                            }
                            _ => return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m }),
                        }
                    };
                    builder.cur_x87.insert(0, val);
                }
                Mnemonic::Fild => {
                    if builder.cur_x87.len() >= 8 {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let src_w = match inst.memory_size() {
                        iced_x86::MemorySize::Int16 | iced_x86::MemorySize::UInt16 => Width::W16,
                        iced_x86::MemorySize::Int32 | iced_x86::MemorySize::UInt32 => Width::W32,
                        iced_x86::MemorySize::Int64 | iced_x86::MemorySize::UInt64 => Width::W64,
                        _ => return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m }),
                    };
                    let iv = builder.read_operand(inst, 0, src_w)?;
                    let fv = builder.emit(Some(Width::W64), false, X86Op::X87SiToF64 { src_w, src: iv }, rip).0.unwrap();
                    builder.cur_x87.insert(0, fv);
                }
                Mnemonic::Fldz | Mnemonic::Fld1 | Mnemonic::Fldpi | Mnemonic::Fldl2t | Mnemonic::Fldl2e | Mnemonic::Fldlg2 | Mnemonic::Fldln2 => {
                    if builder.cur_x87.len() >= 8 {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let c: f64 = match m {
                        Mnemonic::Fldz => 0.0,
                        Mnemonic::Fld1 => 1.0,
                        Mnemonic::Fldpi => std::f64::consts::PI,
                        Mnemonic::Fldl2t => std::f64::consts::LOG2_10,
                        Mnemonic::Fldl2e => std::f64::consts::LOG2_E,
                        Mnemonic::Fldlg2 => std::f64::consts::LOG10_2,
                        Mnemonic::Fldln2 => std::f64::consts::LN_2,
                        _ => unreachable!(),
                    };
                    let fv = builder.emit_const(Width::W64, c.to_bits(), rip);
                    builder.cur_x87.insert(0, fv);
                }
                Mnemonic::Fst | Mnemonic::Fstp => {
                    if crate::x87::is_ext80_memory(inst) {
                        if m == Mnemonic::Fstp
                            && inst.memory_size() == iced_x86::MemorySize::Float80
                            && !builder.cur_x87.is_empty()
                        {
                            let top = builder.cur_x87.remove(0);
                            let (addr_lo, prov) = builder.build_mem_addr(inst)?;
                            let mut addr_hi = addr_lo.clone();
                            addr_hi.disp = addr_hi.disp.wrapping_add(8);
                            let sig = builder
                                .emit(Some(Width::W64), false, X86Op::X87F64ToExt80Sig(top), rip)
                                .0
                                .unwrap();
                            let exp = builder
                                .emit(Some(Width::W16), false, X86Op::X87F64ToExt80Exp(top), rip)
                                .0
                                .unwrap();
                            builder.emit(
                                None,
                                false,
                                X86Op::Store {
                                    ty: MemType::I64,
                                    addr: addr_lo,
                                    val: sig,
                                    prov,
                                    order: MemOrder::TsoRelease,
                                },
                                rip,
                            );
                            builder.emit(
                                None,
                                false,
                                X86Op::Store {
                                    ty: MemType::I16,
                                    addr: addr_hi,
                                    val: exp,
                                    prov,
                                    order: MemOrder::TsoRelease,
                                },
                                rip,
                            );
                            continue;
                        }
                        if builder.cur_x87.is_empty() {
                            let tv = builder.emit_const(Width::W64, rip, rip);
                            let deopt = builder.snapshot_deopt(rip);
                            term = Some(Terminator::Deopt { target_rip: tv, deopt });
                            break;
                        }
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let top = *builder.cur_x87.first().ok_or(
                        LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                    )?;
                    if inst.op_kind(0) == OpKind::Register {
                        let idx = crate::x87::st_reg_index(inst.op0_register()).ok_or(
                            LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                        )? as usize;
                        if idx >= builder.cur_x87.len() {
                            return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                        }
                        builder.cur_x87[idx] = top;
                    } else {
                        match inst.memory_size() {
                            iced_x86::MemorySize::Float32 | iced_x86::MemorySize::UInt32 | iced_x86::MemorySize::Int32 => {
                                let bits32 = builder.emit(Some(Width::W32), false, X86Op::X87F64ToF32(top), rip).0.unwrap();
                                builder.write_operand(inst, 0, Width::W32, bits32)?;
                            }
                            iced_x86::MemorySize::Float64 | iced_x86::MemorySize::UInt64 | iced_x86::MemorySize::Int64 => {
                                builder.write_operand(inst, 0, Width::W64, top)?;
                            }
                            _ => return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m }),
                        }
                    }
                    if m == Mnemonic::Fstp {
                        builder.cur_x87.remove(0);
                    }
                }
                Mnemonic::Fist | Mnemonic::Fistp | Mnemonic::Fisttp => {
                    let top = *builder.cur_x87.first().ok_or(
                        LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                    )?;
                    let dst_w = match inst.memory_size() {
                        iced_x86::MemorySize::Int16 | iced_x86::MemorySize::UInt16 => Width::W16,
                        iced_x86::MemorySize::Int32 | iced_x86::MemorySize::UInt32 => Width::W32,
                        iced_x86::MemorySize::Int64 | iced_x86::MemorySize::UInt64 => Width::W64,
                        _ => return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m }),
                    };
                    let truncate = m == Mnemonic::Fisttp;
                    let iv = builder.emit(Some(dst_w), false, X86Op::X87F64ToSi { dst_w, src: top, truncate }, rip).0.unwrap();
                    builder.write_operand(inst, 0, dst_w, iv)?;
                    if matches!(m, Mnemonic::Fistp | Mnemonic::Fisttp) {
                        builder.cur_x87.remove(0);
                    }
                }
                Mnemonic::Fxch => {
                    let idx = if inst.op_count() >= 1 && inst.op_kind(0) == OpKind::Register {
                        crate::x87::st_reg_index(inst.op0_register()).unwrap_or(1) as usize
                    } else {
                        1
                    };
                    if idx >= builder.cur_x87.len() || builder.cur_x87.is_empty() {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    builder.cur_x87.swap(0, idx);
                }
                Mnemonic::Fnop | Mnemonic::Ffree => {}
                Mnemonic::Fchs | Mnemonic::Fabs | Mnemonic::Fsqrt | Mnemonic::Frndint => {
                    let top = *builder.cur_x87.first().ok_or(
                        LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                    )?;
                    let uop = match m {
                        Mnemonic::Fchs => X87UnaryOp::Neg,
                        Mnemonic::Fabs => X87UnaryOp::Abs,
                        Mnemonic::Fsqrt => X87UnaryOp::Sqrt,
                        Mnemonic::Frndint => X87UnaryOp::Rint,
                        _ => unreachable!(),
                    };
                    let res = builder.emit(Some(Width::W64), false, X86Op::X87UnaryF64 { op: uop, src: top }, rip).0.unwrap();
                    builder.cur_x87[0] = res;
                }
                Mnemonic::Fadd | Mnemonic::Faddp | Mnemonic::Fsub | Mnemonic::Fsubp
                | Mnemonic::Fsubr | Mnemonic::Fsubrp | Mnemonic::Fmul | Mnemonic::Fmulp
                | Mnemonic::Fdiv | Mnemonic::Fdivp | Mnemonic::Fdivr | Mnemonic::Fdivrp => {
                    let pop = matches!(
                        m,
                        Mnemonic::Faddp | Mnemonic::Fsubp | Mnemonic::Fsubrp
                        | Mnemonic::Fmulp | Mnemonic::Fdivp | Mnemonic::Fdivrp
                    );
                    let rev = matches!(
                        m,
                        Mnemonic::Fsubr | Mnemonic::Fsubrp | Mnemonic::Fdivr | Mnemonic::Fdivrp
                    );
                    let bop = match m {
                        Mnemonic::Fadd | Mnemonic::Faddp => FpBinOp::Add,
                        Mnemonic::Fsub | Mnemonic::Fsubp | Mnemonic::Fsubr | Mnemonic::Fsubrp => FpBinOp::Sub,
                        Mnemonic::Fmul | Mnemonic::Fmulp => FpBinOp::Mul,
                        Mnemonic::Fdiv | Mnemonic::Fdivp | Mnemonic::Fdivr | Mnemonic::Fdivrp => FpBinOp::Div,
                        _ => unreachable!(),
                    };
                    if inst.op_count() == 1 && inst.op_kind(0) == OpKind::Memory {
                        let st0 = *builder.cur_x87.first().ok_or(
                            LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                        )?;
                        let mem_v = match inst.memory_size() {
                            iced_x86::MemorySize::Float32 | iced_x86::MemorySize::UInt32 | iced_x86::MemorySize::Int32 => {
                                let b32 = builder.read_operand(inst, 0, Width::W32)?;
                                builder.emit(Some(Width::W64), false, X86Op::X87F32ToF64(b32), rip).0.unwrap()
                            }
                            iced_x86::MemorySize::Float64 | iced_x86::MemorySize::UInt64 | iced_x86::MemorySize::Int64 => {
                                builder.read_operand(inst, 0, Width::W64)?
                            }
                            _ => return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m }),
                        };
                        let (lhs, rhs) = if rev { (mem_v, st0) } else { (st0, mem_v) };
                        let res = builder.emit(Some(Width::W64), false, X86Op::X87BinF64 { op: bop, lhs, rhs }, rip).0.unwrap();
                        builder.cur_x87[0] = res;
                    } else {
                        let (dst_idx, src_idx) = if inst.op_count() == 2
                            && inst.op_kind(0) == OpKind::Register
                            && inst.op_kind(1) == OpKind::Register
                        {
                            let d = crate::x87::st_reg_index(inst.op0_register()).ok_or(
                                LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                            )? as usize;
                            let sr = crate::x87::st_reg_index(inst.op1_register()).ok_or(
                                LiftError::UnsupportedMnemonic { rip, mnemonic: m },
                            )? as usize;
                            (d, sr)
                        } else {
                            (1, 0)
                        };
                        if dst_idx >= builder.cur_x87.len() || src_idx >= builder.cur_x87.len() {
                            return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                        }
                        let dv = builder.cur_x87[dst_idx];
                        let sv = builder.cur_x87[src_idx];
                        let (lhs, rhs) = if rev { (sv, dv) } else { (dv, sv) };
                        let res = builder.emit(Some(Width::W64), false, X86Op::X87BinF64 { op: bop, lhs, rhs }, rip).0.unwrap();
                        builder.cur_x87[dst_idx] = res;
                        if pop {
                            builder.cur_x87.remove(0);
                        }
                    }
                }
                Mnemonic::Fcomi | Mnemonic::Fcomip | Mnemonic::Fucomi | Mnemonic::Fucomip => {
                    let src_idx = if inst.op_count() >= 2 && inst.op_kind(1) == OpKind::Register {
                        crate::x87::st_reg_index(inst.op1_register()).unwrap_or(1) as usize
                    } else {
                        1
                    };
                    if builder.cur_x87.is_empty() || src_idx >= builder.cur_x87.len() {
                        return Err(LiftError::UnsupportedMnemonic { rip, mnemonic: m });
                    }
                    let lhs = builder.cur_x87[0];
                    let rhs = builder.cur_x87[src_idx];
                    let (_, ftok) = builder.emit(None, true, X86Op::X87CmpF64 { lhs, rhs }, rip);
                    builder.cur_flags = ftok.expect("x87 cmp flags");
                    if matches!(m, Mnemonic::Fcomip | Mnemonic::Fucomip) {
                        builder.cur_x87.remove(0);
                    }
                }
                // Cold deopt for depth-0 ext80 / control / status-word / transcendental x87 ops
                // (e.g., cold `%Lf` branches in MinGW's statically linked `printf` CRT).
                Mnemonic::Fninit | Mnemonic::Finit | Mnemonic::Fldcw | Mnemonic::Fnstcw | Mnemonic::Fnstsw | Mnemonic::Fsin | Mnemonic::Fcos if builder.cur_x87.is_empty() => {
                    let tv = builder.emit_const(Width::W64, rip, rip);
                    let deopt = builder.snapshot_deopt(rip);
                    term = Some(Terminator::Deopt { target_rip: tv, deopt });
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
        builder.block_out_xmm.insert(*bb_id, builder.cur_xmm.clone());
        builder.block_out_flags.insert(*bb_id, builder.cur_flags);
        builder.block_out_x87.insert(*bb_id, builder.cur_x87.clone());

        builder.func.blocks.push(BasicBlock {
            id: *bb_id,
            guest_rip: *bb_rip,
            phis: Vec::new(),
            flag_phis: Vec::new(),
            insts: std::mem::take(&mut builder.cur_insts),
            term: final_term,
        });
    }

    // Checkpoint v55 (Bug #5): Re-populate `Ret.out_gprs`/`Ret.out_xmms` and
    // `TailJump.out_xmms` using the complete `written_gprs`/`written_xmms` sets now
    // that ALL blocks (including higher-address blocks jumping back to a lower-address
    // shared epilogue) have been lifted.
    for b in &mut builder.func.blocks {
        match &mut b.term {
            Terminator::Ret { out_gprs, out_xmms, .. } => {
                if let Some(bg) = builder.block_out_gpr.get(&b.id) {
                    *out_gprs = Gpr::ALL
                        .iter()
                        .filter(|g| builder.written_gprs.contains(g))
                        .map(|&g| (g, bg[&g]))
                        .collect();
                }
                if let Some(bx) = builder.block_out_xmm.get(&b.id) {
                    *out_xmms = Xmm::ALL
                        .iter()
                        .filter(|x| builder.written_xmms.contains(x))
                        .map(|&x| (x, bx[&x]))
                        .collect();
                }
            }
            Terminator::TailJump { out_xmms, .. } => {
                if let Some(bx) = builder.block_out_xmm.get(&b.id) {
                    *out_xmms = Xmm::ALL
                        .iter()
                        .filter(|x| builder.written_xmms.contains(x))
                        .map(|&x| (x, bx[&x]))
                        .collect();
                }
            }
            _ => {}
        }
    }

    builder.func.blocks.extend(synthetic_blocks);

    // 5. Wire SSA phis for all reachable non-entry blocks (using predecessor out-states).
    let reachable = crate::verify::reachable_blocks(&builder.func);
    builder.func.blocks.retain(|b| reachable.contains(&b.id));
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
        for x in Xmm::ALL {
            let dst = builder.block_in_xmm[&b.id][&x];
            let incoming: Vec<(BlockId, ValueId)> = r_preds
                .iter()
                .map(|&p| (p, builder.block_out_xmm[&p][&x]))
                .collect();
            b.phis.push(PhiNode {
                dst,
                width: Width::W128,
                incoming,
            });
        }
        if let Some(in_x87) = builder.block_in_x87.get(&b.id) {
            for (slot, &dst) in in_x87.iter().enumerate() {
                if r_preds.iter().all(|p| builder.block_out_x87.get(p).map(|v| v.len() > slot).unwrap_or(false)) {
                    let incoming: Vec<(BlockId, ValueId)> = r_preds
                        .iter()
                        .map(|&p| (p, builder.block_out_x87[&p][slot]))
                        .collect();
                    b.phis.push(PhiNode {
                        dst,
                        width: Width::W64,
                        incoming,
                    });
                }
            }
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

    // Collapse trivial phis and prune unused phis / entry loads (Unknown #121).
    crate::passes::phi_simplify::run(&mut builder.func);

    Ok(builder.func)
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

        let insts = &func.blocks[1].insts;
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
        let shift_live = f_live.blocks[1]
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
        let shift_dead = f_dead.blocks[1]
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
            ..Default::default()
        };
        let mut func = lift_function("tso_layers", 0x140001000, code, &cfg).expect("lift failed");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(verify_function(&func), Ok(()));

        let mut saw_stack_relaxed = false;
        let mut saw_gs_relaxed = false;
        let mut saw_rdata_relaxed = false;
        let mut saw_heap_tso = false;

        for inst in &func.blocks[1].insts {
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

        let stack_store = func.blocks[1]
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
                            rip_rel: false,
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
                out_gprs: vec![],
                out_xmms: vec![],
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
                        target_va: 0x5000,
                        next_rip: 0x4005,
                        in_gprs: vec![(Gpr::Rcx, a)],
                        in_xmms: vec![],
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
                out_gprs: vec![],
                out_xmms: vec![],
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
        let load = func.blocks[1]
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

    /// Stage C: IMUL, CDQ + IDIV (with cold #DE deopt snapshot), POPCNT, TZCNT, LOCK CMPXCHG, MFENCE.
    #[test]
    fn stage_c_mul_div_bitops_and_atomics_lift_and_verify() {
        let code: &[u8] = &[
            0x0f, 0xaf, 0xc2, // imul eax, edx
            0x99, // cdq
            0xf7, 0xf9, // idiv ecx
            0xf3, 0x0f, 0xb8, 0xc0, // popcnt eax, eax
            0xf3, 0x0f, 0xbc, 0xd0, // tzcnt edx, eax
            0xf0, 0x0f, 0xb1, 0x11, // lock cmpxchg [rcx], edx
            0x0f, 0xae, 0xf0, // mfence
            0xc3, // ret
        ];
        let mut func =
            lift_function("stage_c", 0x6000, code, &LiftConfig::default()).expect("lift stage C");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(verify_function(&func), Ok(()));

        let insts = &func.blocks[1].insts;
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::Alu { kind: AluKind::Imul, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::Div { signed: true, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::BitOp { kind: BitOpKind::Popcnt, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::BitOp { kind: BitOpKind::Tzcnt, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::AtomicCmpxchg { .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::Fence(FenceKind::Mfence))));
    }

    /// Stage D: SSE2 packed/scalar FP dot-product loop + UCOMISS + JA.
    #[test]
    fn stage_d_sse2_packed_scalar_fp_and_ucomiss_lift_and_verify() {
        let code: &[u8] = &[
            0x0f, 0x57, 0xc0, // xorps xmm0, xmm0
            0x0f, 0x10, 0x09, // movups xmm1, [rcx]
            0x0f, 0x59, 0x0a, // mulps xmm1, [rdx]
            0x0f, 0x58, 0xc1, // addps xmm0, xmm1
            0xf3, 0x41, 0x0f, 0x11, 0x00, // movss [r8], xmm0
            0x0f, 0x2e, 0xc2, // ucomiss xmm0, xmm2
            0x77, 0x02, // ja +2
            0x31, 0xc0, // xor eax, eax
            0xc3, // ret
        ];
        let mut func =
            lift_function("stage_d_sse2", 0x7000, code, &LiftConfig::default()).expect("lift stage D");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(verify_function(&func), Ok(()));

        let insts = &func.blocks[1].insts;
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::ZeroXmm)));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::PackedFp { op: FpBinOp::Mul, fp_w: FpWidth::F32, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::PackedFp { op: FpBinOp::Add, fp_w: FpWidth::F32, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::StoreScalarFp { fp_w: FpWidth::F32, .. })));
        assert!(insts.iter().any(|i| matches!(i.op, X86Op::FpCmp { fp_w: FpWidth::F32, .. })));
    }

    #[test]
    fn phase5_3_x87_cross_bb_phi_lifts_and_verifies() {
        // fld qword ptr [rcx] (dd 01)
        // test edx, edx       (85 d2)
        // jz +2               (74 02)
        // fchs                (d9 e0)
        // fstp qword ptr [rcx](dd 19)
        // ret                 (c3)
        let code: &[u8] = &[0xdd, 0x01, 0x85, 0xd2, 0x74, 0x02, 0xd9, 0xe0, 0xdd, 0x19, 0xc3];
        let mut func = lift_function("x87_diamond", 0x14000b000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        verify_function(&func).expect("verify x87 diamond");
        let has_merge_phi = func.blocks.iter().any(|b| !b.phis.is_empty());
        assert!(has_merge_phi, "expected cross-BB x87 SSA phi at merge block");
    }

    #[test]
    fn test_unknown134_rep_movsq_movsd_movsw_lift() {
        // rep movsq; rep movsd; rep movsw; ret
        let code: &[u8] = &[
            0xf3, 0x48, 0xa5,       // rep movsq
            0xf3, 0xa5,             // rep movsd
            0x66, 0xf3, 0xa5,       // rep movsw
            0xc3,                   // ret
        ];
        let func = lift_function("rep_movs_all", 0x140010000, code, &LiftConfig::default())
            .expect("rep movsq/d/w must lift cleanly");
        let widths: Vec<Width> = func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.op {
                X86Op::RepMovs { elem_w, df_zero: true, .. } => Some(elem_w),
                _ => None,
            })
            .collect();
        assert_eq!(widths, vec![Width::W64, Width::W32, Width::W16]);
    }

    #[test]
    fn test_unknown143_cond_branch_to_out_of_function_cold_block_preserves_fallthrough() {
        // cmp edx, 4; ja +0x1000 (out-of-function .cold block); mov eax, 42; ret
        let bytes: &[u8] = &[
            0x83, 0xFA, 0x04,                   // cmp edx, 4
            0x0F, 0x87, 0x00, 0x10, 0x00, 0x00, // ja  +0x1000 (rip=0x140001009 + 0x1000 = 0x140002009)
            0xB8, 0x2A, 0x00, 0x00, 0x00,       // mov eax, 42
            0xC3,                               // ret
        ];
        let func = lift_function(
            "test_cold_jcc",
            0x14000_1000,
            bytes,
            &LiftConfig::default(),
        )
        .expect("lift should succeed");
        crate::verify::verify_function(&func).expect("IR must verify");

        // BlockId(0) is the entry preheader; BlockId(1) holds cmp + ja and MUST end with CondBranch.
        let entry = &func.blocks[1];
        let (then_bb, else_bb) = match entry.term {
            Terminator::CondBranch { then_bb, else_bb, .. } => (then_bb, else_bb),
            ref other => panic!("expected CondBranch preserving fallthrough, got {:?}", other),
        };
        let then_block = func.blocks.iter().find(|b| b.id == then_bb).expect("then block");
        let else_block = func.blocks.iter().find(|b| b.id == else_bb).expect("else block");
        assert!(
            matches!(then_block.term, Terminator::Deopt { ref deopt, .. } if deopt.guest_rip == 0x14000_2009),
            "taken out-of-function edge must deopt to 0x140002009, got {:?}",
            then_block.term
        );
        assert!(
            matches!(else_block.term, Terminator::Ret { .. }),
            "fallthrough edge must stay in-function and return, got {:?}",
            else_block.term
        );
    }

    #[test]
    fn test_unknown186_cold_int3_after_noreturn_lifts_as_deopt() {
        // Simulates `_ZN6x86fid10X86Encoder2ddEj`:
        //   test ecx, ecx; jz cold; mov eax, ecx; ret
        // cold:
        //   int3
        let bytes: &[u8] = &[
            0x85, 0xC9,       // test ecx, ecx
            0x74, 0x03,       // jz +3 (to int3 at offset 7)
            0x89, 0xC8,       // mov eax, ecx
            0xC3,             // ret
            0xCC,             // int3
        ];
        let func = lift_function(
            "test_cold_int3",
            0x14000_7100,
            bytes,
            &LiftConfig::default(),
        )
        .expect("cold int3 block must lift cleanly instead of failing the function");
        crate::verify::verify_function(&func).expect("IR must verify");
        let has_int3_deopt = func.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Deopt { ref deopt, .. } if deopt.guest_rip == 0x14000_7107)
        });
        assert!(has_int3_deopt, "expected cold int3 block to terminate with Deopt at 0x140007107");
    }
}
