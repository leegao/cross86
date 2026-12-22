//! Phase 5.3: First-Class Static-Depth SSA `double` x87 FPU Modeling.
//!
//! Performs a forward dataflow pass over a function's basic blocks to compute
//! the static x87 register stack depth (`x87_top_depth: i8`, `0..=8`) at every
//! basic block entry and instruction.
//!
//! Soundness contract:
//! - Statically balanced functions without `ext80` (`tbyte`) memory operands,
//!   non-default `FLDCW` rounding control, `FNSTSW` status-word reads, or
//!   unmodeled transcendentals map `ST(0)..ST(7)` directly onto LLVM `double`
//!   SSA values (`d0..d15`, zero `GuestContext` traffic, zero `X87WindowGuard`).
//! - Functions with dynamic stack-depth loops (CFG merge depth mismatch),
//!   `ext80` (`tbyte`) precision dependence, or control/status-word instructions
//!   are flagged with an exact `X87DeoptReason` so the lifter can either emit an
//!   explicit cold `@__c86_deopt_exit` (when `depth == 0` at the faulting op,
//!   e.g. cold `%Lf` branches in MinGW's `printf`) or fall back cleanly.

use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind};
use std::collections::VecDeque;

/// Why an x87 instruction or CFG cannot stay in the pure SSA `double` fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X87DeoptReason {
    /// 80-bit `tbyte` (`ext80`) memory operand (`FLD tbyte`, `FSTP tbyte`, `FBLD`/`FBSTP`).
    Ext80Tbyte,
    /// Control-word / environment / state save/restore (`FLDCW`, `FNSTCW`, `FNINIT`, `FSAVE`, etc.).
    ControlWordOrEnv,
    /// Status-word read (`FNSTSW` / `FSTSW`) or legacy `FCOM`/`FUCOM` relying on C0..C3 bits.
    StatusWordRead,
    /// Transcendental or remainder instruction (`FSIN`, `FCOS`, `FPTAN`, `FPATAN`, `FPREM`, etc.).
    Transcendental,
    /// Two CFG predecessors enter a basic block with different static x87 stack depths.
    DynamicStackDepth { bb: usize, d1: i8, d2: i8 },
    /// Instruction pops more elements than are currently on the static x87 stack.
    StackUnderflow { rip: u64, depth: i8, pops: i8 },
    /// Instruction pushes past the 8-register architectural x87 stack limit.
    StackOverflow { rip: u64, depth: i8, pushes: i8 },
}

/// Classification of a single x86 instruction with respect to the x87 FPU stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X87InsnKind {
    /// Not an x87 instruction (zero effect on x87 stack depth).
    NonX87,
    /// Modeled in static-depth SSA `double` mode with exact `(min_depth_needed, delta)`.
    /// `delta` is net stack depth change (`+1` for push, `0` for in-place, `-1` for pop, `-2` for double-pop).
    Modeled { min_depth: i8, delta: i8 },
    /// Requires cold deopt (or fallback) for soundness.
    ColdDeopt(X87DeoptReason),
}

/// Result of forward static-depth x87 analysis over a function's CFG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X87Analysis {
    /// True if the function contains at least one x87 instruction.
    pub uses_x87: bool,
    /// Static `x87_top_depth` (`0..=8`) at entry to each basic block (`None` if unreachable).
    pub bb_entry_depth: Vec<Option<i8>>,
    /// Any cold-deopt sites encountered along reachable blocks: `(bb_idx, rip, depth_at_rip, reason)`.
    pub cold_deopt_sites: Vec<(usize, u64, i8, X87DeoptReason)>,
    /// Fatal CFG-level error (e.g. `DynamicStackDepth` merge conflict, underflow, overflow) that
    /// prevents static-depth SSA modeling for the entire function.
    pub fatal_error: Option<X87DeoptReason>,
}

impl X87Analysis {
    /// True if the function has zero fatal CFG depth errors and every cold-deopt site (if any)
    /// occurs at `depth == 0` (so `@__c86_deopt_exit` does not need to spill live `ST(i)` values).
    pub fn is_ssa_eligible(&self) -> bool {
        if self.fatal_error.is_some() {
            return false;
        }
        self.cold_deopt_sites.iter().all(|&(_, _, depth, _)| depth == 0)
    }

    /// True if the function is 100% pure SSA `double` x87 with zero cold-deopt sites.
    pub fn is_pure_ssa(&self) -> bool {
        self.fatal_error.is_none() && self.cold_deopt_sites.is_empty()
    }
}

/// Returns true if the instruction has an 80-bit `tbyte` (`ext80`) or BCD memory operand.
#[inline]
pub fn is_ext80_memory(inst: &Instruction) -> bool {
    matches!(
        inst.memory_size(),
        MemorySize::Float80 | MemorySize::Bcd
    )
}

/// Classify a decoded x86-64 instruction for Phase 5.3 static-depth SSA x87 modeling.
pub fn classify_x87_insn(inst: &Instruction) -> X87InsnKind {
    use Mnemonic::*;
    let m = inst.mnemonic();
    match m {
        // --- Loads & constants (+1 push) ---
        Fld => {
            if is_ext80_memory(inst) {
                return X87InsnKind::ColdDeopt(X87DeoptReason::Ext80Tbyte);
            }
            let min_d = if inst.op_kind(0) == OpKind::Register {
                st_reg_index(inst.op0_register()).map(|i| i + 1).unwrap_or(1)
            } else {
                0
            };
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: 1,
            }
        }
        Fild => X87InsnKind::Modeled {
            min_depth: 0,
            delta: 1,
        },
        Fldz | Fld1 | Fldpi | Fldl2t | Fldl2e | Fldlg2 | Fldln2 => X87InsnKind::Modeled {
            min_depth: 0,
            delta: 1,
        },

        // --- Stores (0 or -1 pop) ---
        Fst => {
            if is_ext80_memory(inst) {
                return X87InsnKind::ColdDeopt(X87DeoptReason::Ext80Tbyte);
            }
            let min_d = if inst.op_kind(0) == OpKind::Register {
                st_reg_index(inst.op0_register()).map(|i| i + 1).unwrap_or(1)
            } else {
                1
            };
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: 0,
            }
        }
        Fstp => {
            if inst.memory_size() == MemorySize::Bcd {
                return X87InsnKind::ColdDeopt(X87DeoptReason::Ext80Tbyte);
            }
            let min_d = if inst.op_kind(0) == OpKind::Register {
                st_reg_index(inst.op0_register()).map(|i| i + 1).unwrap_or(1)
            } else {
                1
            };
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: -1,
            }
        }
        Fist => X87InsnKind::Modeled {
            min_depth: 1,
            delta: 0,
        },
        Fistp | Fisttp => X87InsnKind::Modeled {
            min_depth: 1,
            delta: -1,
        },

        // --- Stack manipulation ---
        Fxch => {
            let idx = if inst.op_count() >= 1 && inst.op_kind(0) == OpKind::Register {
                st_reg_index(inst.op0_register()).unwrap_or(1)
            } else {
                1
            };
            X87InsnKind::Modeled {
                min_depth: (idx + 1).max(2),
                delta: 0,
            }
        }
        Fnop | Ffree => X87InsnKind::Modeled {
            min_depth: 0,
            delta: 0,
        },

        // --- Unary ALU on ST(0) ---
        Fchs | Fabs | Fsqrt | Frndint => X87InsnKind::Modeled {
            min_depth: 1,
            delta: 0,
        },

        // --- Binary ALU (non-popping: net 0; popping: net -1) ---
        Fadd | Fsub | Fsubr | Fmul | Fdiv | Fdivr => {
            let min_d = max_st_operand_depth(inst).max(1);
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: 0,
            }
        }
        Fiadd | Fisub | Fisubr | Fimul | Fidiv | Fidivr => X87InsnKind::Modeled {
            min_depth: 1,
            delta: 0,
        },
        Faddp | Fsubp | Fsubrp | Fmulp | Fdivp | Fdivrp => {
            let min_d = max_st_operand_depth(inst).max(2);
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: -1,
            }
        }

        // --- Comparisons setting EFLAGS directly (identical to UCOMISD) ---
        Fcomi | Fucomi => {
            let min_d = max_st_operand_depth(inst).max(2);
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: 0,
            }
        }
        Fcomip | Fucomip => {
            let min_d = max_st_operand_depth(inst).max(2);
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: -1,
            }
        }

        // --- Conditional moves on EFLAGS ---
        Fcmovb | Fcmove | Fcmovbe | Fcmovu | Fcmovnb | Fcmovne | Fcmovnbe | Fcmovnu => {
            let min_d = max_st_operand_depth(inst).max(2);
            X87InsnKind::Modeled {
                min_depth: min_d,
                delta: 0,
            }
        }

        // --- Explicit cold-deopt x87 categories ---
        Fbld | Fbstp => X87InsnKind::ColdDeopt(X87DeoptReason::Ext80Tbyte),
        Fldcw | Fnstcw | Fstcw | Fninit | Finit | Fnclex | Fclex | Fldenv | Fnstenv | Fstenv
        | Fnsave | Fsave | Frstor | Wait | Fincstp | Fdecstp => {
            X87InsnKind::ColdDeopt(X87DeoptReason::ControlWordOrEnv)
        }
        Fnstsw | Fstsw | Fcom | Fcomp | Fcompp | Fucom | Fucomp | Fucompp | Ficom | Ficomp
        | Ftst | Fxam => X87InsnKind::ColdDeopt(X87DeoptReason::StatusWordRead),
        Fsin | Fcos | Fsincos | Fptan | Fpatan | Fprem | Fprem1 | Fyl2x | Fyl2xp1 | F2xm1
        | Fscale | Fxtract => X87InsnKind::ColdDeopt(X87DeoptReason::Transcendental),

        _ => X87InsnKind::NonX87,
    }
}

/// Map an `iced_x86::Register::ST0..=ST7` to `Some(0..=7)`.
#[inline]
pub fn st_reg_index(reg: iced_x86::Register) -> Option<i8> {
    use iced_x86::Register::*;
    match reg {
        ST0 => Some(0),
        ST1 => Some(1),
        ST2 => Some(2),
        ST3 => Some(3),
        ST4 => Some(4),
        ST5 => Some(5),
        ST6 => Some(6),
        ST7 => Some(7),
        _ => Option::None,
    }
}

fn max_st_operand_depth(inst: &Instruction) -> i8 {
    let mut max_d = 1i8;
    for op in 0..inst.op_count() {
        if inst.op_kind(op) == OpKind::Register {
            if let Some(idx) = st_reg_index(inst.op_register(op)) {
                max_d = max_d.max(idx + 1);
            }
        }
    }
    max_d
}

/// Forward dataflow pass computing static `x87_top_depth: i8` (`0..=8`) per basic block.
///
/// `bb_insts[bb]` is the slice of decoded x86 instructions in basic block `bb` (entry = 0).
/// `bb_succs[bb]` is the list of successor basic block indices for `bb`.
pub fn analyze_x87_stack_depth(
    bb_insts: &[&[Instruction]],
    bb_succs: &[Vec<usize>],
) -> X87Analysis {
    let n = bb_insts.len();
    let mut bb_entry_depth: Vec<Option<i8>> = vec![None; n];
    let mut cold_deopt_sites: Vec<(usize, u64, i8, X87DeoptReason)> = Vec::new();
    let mut uses_x87 = false;
    let mut fatal_error: Option<X87DeoptReason> = None;

    if n == 0 {
        return X87Analysis {
            uses_x87,
            bb_entry_depth,
            cold_deopt_sites,
            fatal_error,
        };
    }

    bb_entry_depth[0] = Some(0);
    let mut worklist: VecDeque<usize> = VecDeque::new();
    worklist.push_back(0);
    let mut visited_cold: Vec<bool> = vec![false; n];

    while let Some(bb) = worklist.pop_front() {
        let mut depth = bb_entry_depth[bb].unwrap_or(0);
        let mut terminated_by_deopt = false;

        for inst in bb_insts[bb] {
            match classify_x87_insn(inst) {
                X87InsnKind::NonX87 => {}
                X87InsnKind::Modeled { min_depth, delta } => {
                    uses_x87 = true;
                    if depth < min_depth {
                        fatal_error = Some(X87DeoptReason::StackUnderflow {
                            rip: inst.ip(),
                            depth,
                            pops: min_depth,
                        });
                        return X87Analysis {
                            uses_x87,
                            bb_entry_depth,
                            cold_deopt_sites,
                            fatal_error,
                        };
                    }
                    let next_depth = depth + delta;
                    if next_depth < 0 {
                        fatal_error = Some(X87DeoptReason::StackUnderflow {
                            rip: inst.ip(),
                            depth,
                            pops: -delta,
                        });
                        return X87Analysis {
                            uses_x87,
                            bb_entry_depth,
                            cold_deopt_sites,
                            fatal_error,
                        };
                    }
                    if next_depth > 8 {
                        fatal_error = Some(X87DeoptReason::StackOverflow {
                            rip: inst.ip(),
                            depth,
                            pushes: delta,
                        });
                        return X87Analysis {
                            uses_x87,
                            bb_entry_depth,
                            cold_deopt_sites,
                            fatal_error,
                        };
                    }
                    depth = next_depth;
                }
                X87InsnKind::ColdDeopt(reason) => {
                    uses_x87 = true;
                    if !visited_cold[bb] {
                        visited_cold[bb] = true;
                        cold_deopt_sites.push((bb, inst.ip(), depth, reason));
                    }
                    // Cold deopt terminates execution of this block in AOT.
                    terminated_by_deopt = true;
                    break;
                }
            }
        }

        if terminated_by_deopt {
            continue;
        }

        for &succ in &bb_succs[bb] {
            match bb_entry_depth[succ] {
                None => {
                    bb_entry_depth[succ] = Some(depth);
                    worklist.push_back(succ);
                }
                Some(prev) if prev == depth => {}
                Some(prev) => {
                    fatal_error = Some(X87DeoptReason::DynamicStackDepth {
                        bb: succ,
                        d1: prev,
                        d2: depth,
                    });
                    return X87Analysis {
                        uses_x87,
                        bb_entry_depth,
                        cold_deopt_sites,
                        fatal_error,
                    };
                }
            }
        }
    }

    X87Analysis {
        uses_x87,
        bb_entry_depth,
        cold_deopt_sites,
        fatal_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions};

    fn decode(rip: u64, bytes: &[u8]) -> Vec<Instruction> {
        let mut dec = Decoder::with_ip(64, bytes, rip, DecoderOptions::NONE);
        let mut out = Vec::new();
        while dec.can_decode() {
            out.push(dec.decode());
        }
        out
    }

    #[test]
    fn statically_balanced_aio_fsqrt_sequence_is_pure_ssa() {
        // Exact sequence from AIO-Graphics-Test.exe @ 0x14001a959:
        //   fld dword ptr [rsp+0x3c]  (d9 44 24 3c)
        //   fsqrt                     (d9 fa)
        //   fstp dword ptr [rsp+0x3c] (d9 5c 24 3c)
        //   ret                       (c3)
        let insts = decode(
            0x14001a959,
            &[0xd9, 0x44, 0x24, 0x3c, 0xd9, 0xfa, 0xd9, 0x5c, 0x24, 0x3c, 0xc3],
        );
        let res = analyze_x87_stack_depth(&[&insts], &[vec![]]);
        assert!(res.uses_x87);
        assert!(res.is_pure_ssa());
        assert!(res.is_ssa_eligible());
        assert_eq!(res.bb_entry_depth, vec![Some(0)]);
    }

    #[test]
    fn multi_reg_x87_arithmetic_balances_cleanly() {
        // fld qword ptr [rcx] (dd 01)
        // fld qword ptr [rdx] (dd 02)
        // faddp st(1), st(0)  (de c1)
        // fchs                (d9 e0)
        // fstp qword ptr [r8] (41 dd 18)
        // ret                 (c3)
        let insts = decode(
            0x140001000,
            &[0xdd, 0x01, 0xdd, 0x02, 0xde, 0xc1, 0xd9, 0xe0, 0x41, 0xdd, 0x18, 0xc3],
        );
        let res = analyze_x87_stack_depth(&[&insts], &[vec![]]);
        assert!(res.uses_x87);
        assert!(res.is_pure_ssa());
    }

    #[test]
    fn ext80_tbyte_triggers_cold_deopt_at_depth_zero() {
        // Exact AIO-Graphics-Test.exe @ 0x14001cbb1 (MinGW printf %Lf):
        //   fld tbyte ptr [rsp+0xa0] (db ac 24 a0 00 00 00)
        let insts = decode(0x14001cbb1, &[0xdb, 0xac, 0x24, 0xa0, 0x00, 0x00, 0x00]);
        let res = analyze_x87_stack_depth(&[&insts], &[vec![]]);
        assert!(res.uses_x87);
        assert!(!res.is_pure_ssa());
        assert!(res.is_ssa_eligible()); // depth == 0 at cold deopt site!
        assert_eq!(res.cold_deopt_sites.len(), 1);
        assert_eq!(res.cold_deopt_sites[0].3, X87DeoptReason::Ext80Tbyte);
    }

    #[test]
    fn dynamic_depth_loop_is_rejected_soundly() {
        // BB0: fldz (d9 ee) -> BB1
        // BB1: fld1 (d9 e8) -> BB1 (unbalanced push inside loop!)
        let bb0 = decode(0x140002000, &[0xd9, 0xee]);
        let bb1 = decode(0x140002002, &[0xd9, 0xe8]);
        let res = analyze_x87_stack_depth(&[&bb0, &bb1], &[vec![1], vec![1]]);
        assert!(matches!(
            res.fatal_error,
            Some(X87DeoptReason::DynamicStackDepth { bb: 1, d1: 1, d2: 2 })
        ));
        assert!(!res.is_ssa_eligible());
    }
}
