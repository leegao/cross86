//! Exact x86-64 symbolic flag evaluation for `aot-llvm-v2`.
//!
//! Lowering `X86Op::EvalCond` from its defining `FlagOrigin` directly to LLVM IR
//! avoids materializing an x86 `EFLAGS` register while preserving exact x86-64
//! semantics for `CF`, `ZF`, `SF`, `OF`, `PF` (including `UCOMISS`/`UCOMISD` NaN
//! behavior and `INC`/`DEC` `CF`-preservation).

use std::collections::BTreeSet;
use std::fmt::Write;

use aot_x86_ir::{CondCode, FpWidth, ValueId, Width};

use crate::EmitError;

#[derive(Debug, Clone)]
pub(crate) enum FlagOrigin {
    /// `CMP lhs, rhs` or `SUB lhs, rhs` or `CMPXCHG` (`expected - old`).
    Sub {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// `ADD lhs, rhs` (`res = lhs + rhs`).
    Add {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
        res: ValueId,
    },
    /// `LOCK XADD [mem], delta` (`old` is instruction dst; sum is `old + delta`).
    Xadd {
        width: Width,
        old: ValueId,
        delta: ValueId,
    },
    /// `NEG src` (`res = 0 - src`).
    Neg {
        width: Width,
        src: ValueId,
        res: ValueId,
    },
    /// `AND`/`OR`/`XOR` (`CF = 0, OF = 0`).
    Logic {
        width: Width,
        res: ValueId,
    },
    /// `TEST lhs, rhs` (`res = lhs & rhs`, `CF = 0, OF = 0`).
    Test {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// `INC` / `DEC` (updates `ZF, SF, OF, PF`; leaves `CF` unchanged!).
    IncDec {
        width: Width,
        is_inc: bool,
        res: ValueId,
    },
    /// `BSF` / `BSR` (`ZF = (src == 0)`).
    BitScan {
        width: Width,
        src: ValueId,
    },
    /// `SHL` / `SHR` / `SAR` / `POPCNT` / `TZCNT` / `LZCNT` (currently exact for `ZF`/`SF`/`PF` when result-defined).
    ResultZero {
        width: Width,
        res: ValueId,
    },
    /// `UCOMISS` / `UCOMISD` (`ZF=1, PF=1, CF=1` on unordered NaN).
    FpCmp {
        fp_w: FpWidth,
        lhs: ValueId,
        rhs: ValueId,
    },
}

fn llvm_int_ty(w: Width) -> &'static str {
    match w {
        Width::W8 => "i8",
        Width::W16 => "i16",
        Width::W32 => "i32",
        Width::W64 => "i64",
        Width::W128 => "<2 x i64>",
    }
}

fn val_name(v: ValueId) -> String {
    format!("%v{}", v.0)
}

fn int_min_signed(w: Width) -> i64 {
    match w {
        Width::W8 => i8::MIN as i64,
        Width::W16 => i16::MIN as i64,
        Width::W32 => i32::MIN as i64,
        Width::W64 | Width::W128 => i64::MIN,
    }
}

fn int_max_signed(w: Width) -> i64 {
    match w {
        Width::W8 => i8::MAX as i64,
        Width::W16 => i16::MAX as i64,
        Width::W32 => i32::MAX as i64,
        Width::W64 | Width::W128 => i64::MAX,
    }
}

fn next_tmp(tmp_idx: &mut u32) -> String {
    let t = format!("%t{}", *tmp_idx);
    *tmp_idx += 1;
    t
}

/// Emits even-parity of the low 8 bits of `val_s` (`PF == 1` iff popcount(low8) is even).
fn emit_parity_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    val_s: &str,
    invert: bool,
) -> String {
    let ty = llvm_int_ty(width);
    let low8 = if width == Width::W8 {
        val_s.to_string()
    } else {
        let t = next_tmp(tmp_idx);
        let _ = writeln!(ir, "  {t} = trunc {ty} {val_s} to i8");
        t
    };
    needed_intrinsics.insert("declare i8 @llvm.ctpop.i8(i8)".to_string());
    let pop = next_tmp(tmp_idx);
    let bit = next_tmp(tmp_idx);
    let res = next_tmp(tmp_idx);
    let _ = writeln!(ir, "  {pop} = call i8 @llvm.ctpop.i8(i8 {low8})");
    let _ = writeln!(ir, "  {bit} = and i8 {pop}, 1");
    let pred = if invert { "ne" } else { "eq" };
    let _ = writeln!(ir, "  {res} = icmp {pred} i8 {bit}, 0");
    res
}

/// Emits signed overflow bit (`OF`) for `lhs + rhs` via `@llvm.sadd.with.overflow.<ty>`.
fn emit_sadd_of_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    lhs: &str,
    rhs: &str,
) -> String {
    let ty = llvm_int_ty(width);
    let intr = format!("llvm.sadd.with.overflow.{ty}");
    needed_intrinsics.insert(format!("declare {{ {ty}, i1 }} @{intr}({ty}, {ty})"));
    let pair = next_tmp(tmp_idx);
    let of = next_tmp(tmp_idx);
    let _ = writeln!(ir, "  {pair} = call {{ {ty}, i1 }} @{intr}({ty} {lhs}, {ty} {rhs})");
    let _ = writeln!(ir, "  {of} = extractvalue {{ {ty}, i1 }} {pair}, 1");
    of
}

/// Emits signed overflow bit (`OF`) for `lhs - rhs` via `@llvm.ssub.with.overflow.<ty>`.
fn emit_ssub_of_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    lhs: &str,
    rhs: &str,
) -> String {
    let ty = llvm_int_ty(width);
    let intr = format!("llvm.ssub.with.overflow.{ty}");
    needed_intrinsics.insert(format!("declare {{ {ty}, i1 }} @{intr}({ty}, {ty})"));
    let pair = next_tmp(tmp_idx);
    let of = next_tmp(tmp_idx);
    let _ = writeln!(ir, "  {pair} = call {{ {ty}, i1 }} @{intr}({ty} {lhs}, {ty} {rhs})");
    let _ = writeln!(ir, "  {of} = extractvalue {{ {ty}, i1 }} {pair}, 1");
    of
}

fn emit_not_i1(ir: &mut String, tmp_idx: &mut u32, v: &str) -> String {
    let t = next_tmp(tmp_idx);
    let _ = writeln!(ir, "  {t} = xor i1 {v}, true");
    t
}

/// Emits exact `i1` condition evaluation for `cc` on `origin` and returns the SSA `i1` name.
pub(crate) fn emit_eval_cond_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    cc: CondCode,
    origin: &FlagOrigin,
) -> Result<String, EmitError> {
    match origin {
        FlagOrigin::Sub { width, lhs, rhs } => {
            let ty = llvm_int_ty(*width);
            let l = val_name(*lhs);
            let r = val_name(*rhs);
            match cc {
                CondCode::E | CondCode::Ne | CondCode::B | CondCode::Ae | CondCode::Be | CondCode::A
                | CondCode::L | CondCode::Ge | CondCode::Le | CondCode::G => {
                    let pred = match cc {
                        CondCode::E => "eq",
                        CondCode::Ne => "ne",
                        CondCode::B => "ult",
                        CondCode::Ae => "uge",
                        CondCode::Be => "ule",
                        CondCode::A => "ugt",
                        CondCode::L => "slt",
                        CondCode::Ge => "sge",
                        CondCode::Le => "sle",
                        CondCode::G => "sgt",
                        _ => unreachable!(),
                    };
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {l}, {r}");
                    Ok(t)
                }
                CondCode::S | CondCode::Ns => {
                    let diff = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {diff} = sub {ty} {l}, {r}");
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {diff}, 0");
                    Ok(t)
                }
                CondCode::O => Ok(emit_ssub_of_i1(ir, tmp_idx, needed_intrinsics, *width, &l, &r)),
                CondCode::No => {
                    let of = emit_ssub_of_i1(ir, tmp_idx, needed_intrinsics, *width, &l, &r);
                    Ok(emit_not_i1(ir, tmp_idx, &of))
                }
                CondCode::P | CondCode::Np => {
                    let diff = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {diff} = sub {ty} {l}, {r}");
                    Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &diff, cc == CondCode::Np))
                }
            }
        }
        FlagOrigin::Add { width, lhs, rhs, res } => {
            let ty = llvm_int_ty(*width);
            let l = val_name(*lhs);
            let r = val_name(*rhs);
            let s = val_name(*res);
            emit_add_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, cc, &l, &r, &s)
        }
        FlagOrigin::Xadd { width, old, delta } => {
            let ty = llvm_int_ty(*width);
            let l = val_name(*old);
            let r = val_name(*delta);
            let s = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {s} = add {ty} {l}, {r}");
            emit_add_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, cc, &l, &r, &s)
        }
        FlagOrigin::Neg { width, src, res } => {
            let ty = llvm_int_ty(*width);
            let s = val_name(*src);
            let r = val_name(*res);
            match cc {
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::B | CondCode::Ae => {
                    // NEG: CF = (src != 0)
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::B { "ne" } else { "eq" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
                    Ok(t)
                }
                CondCode::Be => {
                    // CF || ZF = (src != 0) || (src == 0) = true
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp eq i1 true, true");
                    Ok(t)
                }
                CondCode::A => {
                    // !CF && !ZF = false
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp ne i1 true, true");
                    Ok(t)
                }
                CondCode::S | CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::O | CondCode::No => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::O { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, {}", int_min_signed(*width));
                    Ok(t)
                }
                CondCode::P | CondCode::Np => {
                    Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &r, cc == CondCode::Np))
                }
                CondCode::L | CondCode::Ge | CondCode::Le | CondCode::G => {
                    // 0 - src signed comparison against 0:
                    // SF != OF iff 0 <s src (i.e. src > 0).
                    let pred = match cc {
                        CondCode::L => "sgt",
                        CondCode::Ge => "sle",
                        CondCode::Le => "sge",
                        CondCode::G => "slt",
                        _ => unreachable!(),
                    };
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
                    Ok(t)
                }
            }
        }
        FlagOrigin::Logic { width, res } => {
            let ty = llvm_int_ty(*width);
            let r = val_name(*res);
            emit_logic_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, cc, &r)
        }
        FlagOrigin::Test { width, lhs, rhs } => {
            let ty = llvm_int_ty(*width);
            let and_t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {and_t} = and {ty} {}, {}", val_name(*lhs), val_name(*rhs));
            emit_logic_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, cc, &and_t)
        }
        FlagOrigin::IncDec { width, is_inc, res } => {
            let ty = llvm_int_ty(*width);
            let r = val_name(*res);
            match cc {
                // INC/DEC do NOT modify CF!
                CondCode::B | CondCode::Ae | CondCode::Be | CondCode::A => {
                    Err(EmitError::UnsupportedOp(format!(
                        "CondCode::{cc:?} reads CF across INC/DEC"
                    )))
                }
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::S | CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::O | CondCode::No => {
                    let boundary = if *is_inc {
                        int_min_signed(*width)
                    } else {
                        int_max_signed(*width)
                    };
                    let pred = if cc == CondCode::O { "eq" } else { "ne" };
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, {boundary}");
                    Ok(t)
                }
                CondCode::P | CondCode::Np => {
                    Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &r, cc == CondCode::Np))
                }
                CondCode::L | CondCode::Ge | CondCode::Le | CondCode::G => {
                    let sf = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {sf} = icmp slt {ty} {r}, 0");
                    let boundary = if *is_inc {
                        int_min_signed(*width)
                    } else {
                        int_max_signed(*width)
                    };
                    let of = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {of} = icmp eq {ty} {r}, {boundary}");
                    let lt = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {lt} = xor i1 {sf}, {of}");
                    match cc {
                        CondCode::L => Ok(lt),
                        CondCode::Ge => Ok(emit_not_i1(ir, tmp_idx, &lt)),
                        CondCode::Le => {
                            let zf = next_tmp(tmp_idx);
                            let t = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {zf} = icmp eq {ty} {r}, 0");
                            let _ = writeln!(ir, "  {t} = or i1 {zf}, {lt}");
                            Ok(t)
                        }
                        CondCode::G => {
                            let zf = next_tmp(tmp_idx);
                            let le = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {zf} = icmp eq {ty} {r}, 0");
                            let _ = writeln!(ir, "  {le} = or i1 {zf}, {lt}");
                            Ok(emit_not_i1(ir, tmp_idx, &le))
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        FlagOrigin::BitScan { width, src } => {
            let ty = llvm_int_ty(*width);
            let s = val_name(*src);
            match cc {
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
                    Ok(t)
                }
                _ => Err(EmitError::UnsupportedOp(format!(
                    "CondCode::{cc:?} on BitScan"
                ))),
            }
        }
        FlagOrigin::ResultZero { width, res } => {
            let ty = llvm_int_ty(*width);
            let r = val_name(*res);
            match cc {
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::S | CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                    Ok(t)
                }
                CondCode::P | CondCode::Np => {
                    Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &r, cc == CondCode::Np))
                }
                _ => Err(EmitError::UnsupportedOp(format!(
                    "CondCode::{cc:?} on ResultZero (CF/OF not tracked)"
                ))),
            }
        }
        FlagOrigin::FpCmp { fp_w, lhs, rhs } => {
            let (vty, sty) = match fp_w {
                FpWidth::F32 => ("<4 x float>", "float"),
                FpWidth::F64 => ("<2 x double>", "double"),
            };
            // x86 UCOMISS/UCOMISD sets ZF=1, PF=1, CF=1 on NaN (unordered):
            //   E  (ZF=1)        -> ueq
            //   Ne (ZF=0)        -> one
            //   B  (CF=1)        -> ult
            //   Ae (CF=0)        -> oge
            //   Be (CF=1||ZF=1)  -> ule
            //   A  (CF=0&&ZF=0)  -> ogt
            //   P  (PF=1)        -> uno
            //   Np (PF=0)        -> ord
            let pred = match cc {
                CondCode::E => "ueq",
                CondCode::Ne => "one",
                CondCode::B => "ult",
                CondCode::Ae => "oge",
                CondCode::Be => "ule",
                CondCode::A => "ogt",
                CondCode::P => "uno",
                CondCode::Np => "ord",
                _ => {
                    return Err(EmitError::UnsupportedOp(format!(
                        "CondCode::{cc:?} on FpCmp"
                    )))
                }
            };
            let lv = next_tmp(tmp_idx);
            let rv = next_tmp(tmp_idx);
            let ls = next_tmp(tmp_idx);
            let rs = next_tmp(tmp_idx);
            let cmp = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
            let _ = writeln!(ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
            let _ = writeln!(ir, "  {ls} = extractelement {vty} {lv}, i32 0");
            let _ = writeln!(ir, "  {rs} = extractelement {vty} {rv}, i32 0");
            let _ = writeln!(ir, "  {cmp} = fcmp {pred} {sty} {ls}, {rs}");
            Ok(cmp)
        }
    }
}

fn emit_add_cond_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    ty: &str,
    cc: CondCode,
    l: &str,
    r: &str,
    s: &str,
) -> Result<String, EmitError> {
    match cc {
        CondCode::E | CondCode::Ne => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::E { "eq" } else { "ne" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
            Ok(t)
        }
        CondCode::B | CondCode::Ae => {
            // CF = (res <u lhs)
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::B { "ult" } else { "uge" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, {l}");
            Ok(t)
        }
        CondCode::Be | CondCode::A => {
            let cf = next_tmp(tmp_idx);
            let zf = next_tmp(tmp_idx);
            let be = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {cf} = icmp ult {ty} {s}, {l}");
            let _ = writeln!(ir, "  {zf} = icmp eq {ty} {s}, 0");
            let _ = writeln!(ir, "  {be} = or i1 {cf}, {zf}");
            if cc == CondCode::Be {
                Ok(be)
            } else {
                Ok(emit_not_i1(ir, tmp_idx, &be))
            }
        }
        CondCode::S | CondCode::Ns => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::S { "slt" } else { "sge" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
            Ok(t)
        }
        CondCode::O => Ok(emit_sadd_of_i1(ir, tmp_idx, needed_intrinsics, width, l, r)),
        CondCode::No => {
            let of = emit_sadd_of_i1(ir, tmp_idx, needed_intrinsics, width, l, r);
            Ok(emit_not_i1(ir, tmp_idx, &of))
        }
        CondCode::P | CondCode::Np => {
            Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, width, s, cc == CondCode::Np))
        }
        CondCode::L | CondCode::Ge | CondCode::Le | CondCode::G => {
            let sf = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {sf} = icmp slt {ty} {s}, 0");
            let of = emit_sadd_of_i1(ir, tmp_idx, needed_intrinsics, width, l, r);
            let lt = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {lt} = xor i1 {sf}, {of}");
            match cc {
                CondCode::L => Ok(lt),
                CondCode::Ge => Ok(emit_not_i1(ir, tmp_idx, &lt)),
                CondCode::Le => {
                    let zf = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {zf} = icmp eq {ty} {s}, 0");
                    let _ = writeln!(ir, "  {t} = or i1 {zf}, {lt}");
                    Ok(t)
                }
                CondCode::G => {
                    let zf = next_tmp(tmp_idx);
                    let le = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {zf} = icmp eq {ty} {s}, 0");
                    let _ = writeln!(ir, "  {le} = or i1 {zf}, {lt}");
                    Ok(emit_not_i1(ir, tmp_idx, &le))
                }
                _ => unreachable!(),
            }
        }
    }
}

fn emit_logic_cond_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    ty: &str,
    cc: CondCode,
    r: &str,
) -> Result<String, EmitError> {
    match cc {
        CondCode::E | CondCode::Ne => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::E { "eq" } else { "ne" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
            Ok(t)
        }
        // CF = 0, OF = 0
        CondCode::B | CondCode::O => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp ne i1 true, true");
            Ok(t)
        }
        CondCode::Ae | CondCode::No => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp eq i1 true, true");
            Ok(t)
        }
        // Be = CF || ZF = ZF; A = !CF && !ZF = !ZF
        CondCode::Be | CondCode::A => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::Be { "eq" } else { "ne" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
            Ok(t)
        }
        // SF; L = SF != 0 = SF; Ge = !SF
        CondCode::S | CondCode::L => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp slt {ty} {r}, 0");
            Ok(t)
        }
        CondCode::Ns | CondCode::Ge => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp sge {ty} {r}, 0");
            Ok(t)
        }
        // Le = ZF || SF = sle 0; G = !ZF && !SF = sgt 0
        CondCode::Le => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp sle {ty} {r}, 0");
            Ok(t)
        }
        CondCode::G => {
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = icmp sgt {ty} {r}, 0");
            Ok(t)
        }
        CondCode::P | CondCode::Np => {
            Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, width, r, cc == CondCode::Np))
        }
    }
}
