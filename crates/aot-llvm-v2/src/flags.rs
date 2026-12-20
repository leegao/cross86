//! Exact x86-64 symbolic flag evaluation for `aot-llvm-v2`.
//!
//! Lowering `X86Op::EvalCond` from its defining `FlagOrigin` directly to LLVM IR
//! avoids materializing an x86 `EFLAGS` register while preserving exact x86-64
//! semantics for `CF`, `ZF`, `SF`, `OF`, `PF` (including `UCOMISS`/`UCOMISD` NaN
//! behavior and `INC`/`DEC` `CF`-preservation).

use std::collections::BTreeSet;
use std::fmt::Write;

use aot_x86_ir::{AluKind, CondCode, FpWidth, ValueId, Width};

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
    /// `INC` / `DEC` (updates `ZF, SF, OF, PF`; preserves `CF` from `prev_cf`!).
    IncDec {
        width: Width,
        is_inc: bool,
        res: ValueId,
        prev_cf: Option<Box<FlagOrigin>>,
    },
    /// `ROL` / `ROR` (`CF` = last bit rotated into LSB/MSB, `OF` for count == 1).
    Rotate {
        is_left: bool,
        width: Width,
        res: ValueId,
    },
    /// `SHLD` / `SHRD` (`CF` = last bit shifted out, plus `ZF`/`SF`/`PF`; preserves `prev` when `count == 0`).
    DoubleShift {
        is_left: bool,
        width: Width,
        dst_in: ValueId,
        count: ValueId,
        res: ValueId,
        prev: Option<Box<FlagOrigin>>,
    },
    /// `BSF` / `BSR` (`ZF = (src == 0)`).
    BitScan {
        width: Width,
        src: ValueId,
    },
    /// `TZCNT` / `LZCNT` (`CF = (src == 0), ZF = (res == 0)`) and `POPCNT` (`ZF = (src == 0), CF=OF=SF=PF=0`).
    BitCount {
        width: Width,
        src: ValueId,
        res: ValueId,
        is_popcnt: bool,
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
    /// Phase 5.3: `FCOMI` / `FUCOMI` on scalar `double` bits in `i64` (identical flags to `UCOMISD`).
    X87Cmp {
        lhs: ValueId,
        rhs: ValueId,
    },
    /// `STC` (`true`) / `CLC` (`false`), preserving other flags from `prev`.
    ConstCf {
        cf: bool,
        prev: Option<Box<FlagOrigin>>,
    },
    /// `BT`/`BTS`/`BTR`/`BTC`: `CF = (val >> (bit_idx & (W-1))) & 1`.
    BitTest {
        width: Width,
        val: ValueId,
        bit_idx: ValueId,
    },
    /// BMI2 `BZHI`: `CF = (index & 0xff) >= W`, `ZF = (res == 0)`, `SF = (res <s 0)`, `OF = 0`.
    Bzhi {
        width: Width,
        res: ValueId,
        index: ValueId,
    },
    /// `ADC lhs, rhs, cf_in` (`res = lhs + rhs + cf_in`).
    Adc {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
        cf_i1: String,
        res: ValueId,
    },
    /// `SBB lhs, rhs, cf_in` (`res = lhs - rhs - cf_in`).
    Sbb {
        width: Width,
        lhs: ValueId,
        rhs: ValueId,
        cf_i1: String,
        res: ValueId,
    },
    /// `SHL` / `SHR` / `SAR` with exact `CF`/`OF`/`ZF`/`SF`/`PF`.
    Shift {
        kind: AluKind,
        width: Width,
        lhs: ValueId,
        count: ValueId,
        res: ValueId,
    },
    /// Materialized x86 RFLAGS `i64` (from a `FlagPhiNode` or `EntryFlags`):
    /// bits in `var`: CF=0, PF=2, ZF=6, SF=7, OF=11.
    /// `defined_mask`: bit0=CF, bit1=PF, bit2=ZF, bit3=SF, bit4=OF.
    MaterializedRflags {
        var: String,
        defined_mask: u8,
    },
}

pub(crate) const FLAG_BIT_CF: u8 = 1 << 0;
pub(crate) const FLAG_BIT_PF: u8 = 1 << 1;
pub(crate) const FLAG_BIT_ZF: u8 = 1 << 2;
pub(crate) const FLAG_BIT_SF: u8 = 1 << 3;
pub(crate) const FLAG_BIT_OF: u8 = 1 << 4;

/// Packs all flags defined by `origin` into an x86 RFLAGS `i64` SSA value
/// (`CF=0, PF=2, ZF=6, SF=7, OF=11`, base `514 = IF|reserved1`) and returns `defined_mask`.
pub(crate) fn emit_pack_rflags_bits(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    origin: &FlagOrigin,
    dst_var: &str,
) -> u8 {
    if let FlagOrigin::MaterializedRflags { var, defined_mask } = origin {
        let _ = writeln!(ir, "  {dst_var} = add i64 {var}, 0");
        return *defined_mask;
    }
    let mut mask = 0u8;
    let mut acc = "514".to_string();
    let specs: [(CondCode, u8, u32); 5] = [
        (CondCode::B, FLAG_BIT_CF, 0),
        (CondCode::P, FLAG_BIT_PF, 2),
        (CondCode::E, FLAG_BIT_ZF, 6),
        (CondCode::S, FLAG_BIT_SF, 7),
        (CondCode::O, FLAG_BIT_OF, 11),
    ];
    for (cc, bit, shift) in specs {
        let mut probe_ir = String::new();
        let mut probe_tmp = *tmp_idx;
        let mut probe_intr = needed_intrinsics.clone();
        if let Ok(b_i1) = emit_eval_cond_i1(&mut probe_ir, &mut probe_tmp, &mut probe_intr, cc, origin) {
            ir.push_str(&probe_ir);
            *tmp_idx = probe_tmp;
            *needed_intrinsics = probe_intr;
            mask |= bit;
            let z = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {z} = zext i1 {b_i1} to i64");
            let shifted = if shift == 0 {
                z
            } else {
                let s = next_tmp(tmp_idx);
                let _ = writeln!(ir, "  {s} = shl i64 {z}, {shift}");
                s
            };
            let next_acc = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {next_acc} = or i64 {acc}, {shifted}");
            acc = next_acc;
        }
    }
    let _ = writeln!(ir, "  {dst_var} = add i64 {acc}, 0");
    mask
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
        FlagOrigin::IncDec { width, is_inc, res, prev_cf } => {
            let ty = llvm_int_ty(*width);
            let r = val_name(*res);
            match cc {
                // INC/DEC do NOT modify CF — delegate CF reads to `prev_cf`!
                CondCode::B | CondCode::Ae | CondCode::Be | CondCode::A => {
                    let Some(pcf) = prev_cf else {
                        return Err(EmitError::UnsupportedOp(format!(
                            "CondCode::{cc:?} reads CF across INC/DEC"
                        )));
                    };
                    let cf = emit_eval_cond_i1(ir, tmp_idx, needed_intrinsics, CondCode::B, pcf)?;
                    match cc {
                        CondCode::B => Ok(cf),
                        CondCode::Ae => Ok(emit_not_i1(ir, tmp_idx, &cf)),
                        CondCode::Be | CondCode::A => {
                            let zf = next_tmp(tmp_idx);
                            let be = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {zf} = icmp eq {ty} {r}, 0");
                            let _ = writeln!(ir, "  {be} = or i1 {cf}, {zf}");
                            if cc == CondCode::Be { Ok(be) } else { Ok(emit_not_i1(ir, tmp_idx, &be)) }
                        }
                        _ => unreachable!(),
                    }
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
        FlagOrigin::BitCount { width, src, res, is_popcnt } => {
            let ty = llvm_int_ty(*width);
            let s = val_name(*src);
            let r = val_name(*res);
            if *is_popcnt {
                // POPCNT: ZF = (src == 0); CF = OF = SF = PF = 0.
                match cc {
                    CondCode::E | CondCode::Ne => {
                        let t = next_tmp(tmp_idx);
                        let pred = if cc == CondCode::E { "eq" } else { "ne" };
                        let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
                        Ok(t)
                    }
                    CondCode::B | CondCode::S | CondCode::O | CondCode::P | CondCode::L => {
                        Ok("false".to_string())
                    }
                    CondCode::Ae | CondCode::Ns | CondCode::No | CondCode::Np | CondCode::Ge => {
                        Ok("true".to_string())
                    }
                    CondCode::Be | CondCode::Le => {
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {t} = icmp eq {ty} {s}, 0");
                        Ok(t)
                    }
                    CondCode::A | CondCode::G => {
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {t} = icmp ne {ty} {s}, 0");
                        Ok(t)
                    }
                }
            } else {
                // TZCNT / LZCNT: CF = (src == 0), ZF = (res == 0).
                match cc {
                    CondCode::B | CondCode::Ae => {
                        let t = next_tmp(tmp_idx);
                        let pred = if cc == CondCode::B { "eq" } else { "ne" };
                        let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {s}, 0");
                        Ok(t)
                    }
                    CondCode::E | CondCode::Ne => {
                        let t = next_tmp(tmp_idx);
                        let pred = if cc == CondCode::E { "eq" } else { "ne" };
                        let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {r}, 0");
                        Ok(t)
                    }
                    CondCode::Be | CondCode::A => {
                        let cf = next_tmp(tmp_idx);
                        let zf = next_tmp(tmp_idx);
                        let be = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {cf} = icmp eq {ty} {s}, 0");
                        let _ = writeln!(ir, "  {zf} = icmp eq {ty} {r}, 0");
                        let _ = writeln!(ir, "  {be} = or i1 {cf}, {zf}");
                        if cc == CondCode::Be { Ok(be) } else { Ok(emit_not_i1(ir, tmp_idx, &be)) }
                    }
                    _ => Err(EmitError::UnsupportedOp(format!(
                        "CondCode::{cc:?} on BitCount"
                    ))),
                }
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
        FlagOrigin::Rotate { is_left, width, res } => {
            let ty = llvm_int_ty(*width);
            let rv = val_name(*res);
            let bits = width.bits();
            match cc {
                CondCode::B | CondCode::Ae => {
                    let cf = if *is_left {
                        let b0 = next_tmp(tmp_idx);
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {b0} = and {ty} {rv}, 1");
                        let _ = writeln!(ir, "  {t} = icmp ne {ty} {b0}, 0");
                        t
                    } else {
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {t} = icmp slt {ty} {rv}, 0");
                        t
                    };
                    if cc == CondCode::B { Ok(cf) } else { Ok(emit_not_i1(ir, tmp_idx, &cf)) }
                }
                CondCode::O | CondCode::No => {
                    let of = if *is_left {
                        let msb = next_tmp(tmp_idx);
                        let b0 = next_tmp(tmp_idx);
                        let cf = next_tmp(tmp_idx);
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {msb} = icmp slt {ty} {rv}, 0");
                        let _ = writeln!(ir, "  {b0} = and {ty} {rv}, 1");
                        let _ = writeln!(ir, "  {cf} = icmp ne {ty} {b0}, 0");
                        let _ = writeln!(ir, "  {t} = xor i1 {msb}, {cf}");
                        t
                    } else {
                        let s1 = next_tmp(tmp_idx);
                        let s2 = next_tmp(tmp_idx);
                        let xr = next_tmp(tmp_idx);
                        let b1 = next_tmp(tmp_idx);
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {s1} = lshr {ty} {rv}, {}", bits - 1);
                        let _ = writeln!(ir, "  {s2} = lshr {ty} {rv}, {}", bits - 2);
                        let _ = writeln!(ir, "  {xr} = xor {ty} {s1}, {s2}");
                        let _ = writeln!(ir, "  {b1} = and {ty} {xr}, 1");
                        let _ = writeln!(ir, "  {t} = icmp ne {ty} {b1}, 0");
                        t
                    };
                    if cc == CondCode::O { Ok(of) } else { Ok(emit_not_i1(ir, tmp_idx, &of)) }
                }
                _ => Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on Rotate"))),
            }
        }
        FlagOrigin::DoubleShift { is_left, width, dst_in, count, res, prev } => {
            let ty = llvm_int_ty(*width);
            let rv = val_name(*res);
            let bits = width.bits() as u64;
            let computed = match cc {
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {rv}, 0");
                    t
                }
                CondCode::S | CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {rv}, 0");
                    t
                }
                CondCode::P | CondCode::Np => {
                    emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &rv, cc == CondCode::Np)
                }
                CondCode::B | CondCode::Ae => {
                    let c64 = if *width == Width::W64 {
                        val_name(*count)
                    } else {
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {t} = zext {ty} {} to i64", val_name(*count));
                        t
                    };
                    let d64 = if *width == Width::W64 {
                        val_name(*dst_in)
                    } else {
                        let t = next_tmp(tmp_idx);
                        let _ = writeln!(ir, "  {t} = zext {ty} {} to i64", val_name(*dst_in));
                        t
                    };
                    let bp = next_tmp(tmp_idx);
                    if *is_left {
                        let _ = writeln!(ir, "  {bp} = sub i64 {bits}, {c64}");
                    } else {
                        let _ = writeln!(ir, "  {bp} = sub i64 {c64}, 1");
                    }
                    let bp_s = next_tmp(tmp_idx);
                    let sh = next_tmp(tmp_idx);
                    let b1 = next_tmp(tmp_idx);
                    let cf = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {bp_s} = and i64 {bp}, 63");
                    let _ = writeln!(ir, "  {sh} = lshr i64 {d64}, {bp_s}");
                    let _ = writeln!(ir, "  {b1} = and i64 {sh}, 1");
                    let _ = writeln!(ir, "  {cf} = icmp ne i64 {b1}, 0");
                    if cc == CondCode::B { cf } else { emit_not_i1(ir, tmp_idx, &cf) }
                }
                CondCode::O | CondCode::No => {
                    let m1 = next_tmp(tmp_idx);
                    let m2 = next_tmp(tmp_idx);
                    let of = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {m1} = icmp slt {ty} {}, 0", val_name(*dst_in));
                    let _ = writeln!(ir, "  {m2} = icmp slt {ty} {rv}, 0");
                    let _ = writeln!(ir, "  {of} = xor i1 {m1}, {m2}");
                    if cc == CondCode::O { of } else { emit_not_i1(ir, tmp_idx, &of) }
                }
                _ => return Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on DoubleShift"))),
            };
            if let Some(p_orig) = prev {
                if let Ok(prev_i1) = emit_eval_cond_i1(ir, tmp_idx, needed_intrinsics, cc, p_orig) {
                    let is_z = next_tmp(tmp_idx);
                    let sel = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {is_z} = icmp eq {ty} {}, 0", val_name(*count));
                    let _ = writeln!(ir, "  {sel} = select i1 {is_z}, i1 {prev_i1}, i1 {computed}");
                    return Ok(sel);
                }
            }
            Ok(computed)
        }
        FlagOrigin::ConstCf { cf, prev } => {
            match cc {
                CondCode::B => {
                    let t = next_tmp(tmp_idx);
                    let lit = if *cf { "true" } else { "false" };
                    let _ = writeln!(ir, "  {t} = icmp eq i1 {lit}, true");
                    Ok(t)
                }
                CondCode::Ae => {
                    let t = next_tmp(tmp_idx);
                    let lit = if *cf { "false" } else { "true" };
                    let _ = writeln!(ir, "  {t} = icmp eq i1 {lit}, true");
                    Ok(t)
                }
                _ => {
                    if let Some(p_orig) = prev {
                        emit_eval_cond_i1(ir, tmp_idx, needed_intrinsics, cc, p_orig)
                    } else {
                        Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on ConstCf")))
                    }
                }
            }
        }
        FlagOrigin::Bzhi { width, res, index } => {
            let ty = llvm_int_ty(*width);
            let w_bits = width.bits() as u64;
            let rv = val_name(*res);
            let iv = val_name(*index);
            let emit_cf = |ir: &mut String, tmp_idx: &mut u32| -> String {
                let n8 = next_tmp(tmp_idx);
                let cf = next_tmp(tmp_idx);
                let _ = writeln!(ir, "  {n8} = and {ty} {iv}, 255");
                let _ = writeln!(ir, "  {cf} = icmp uge {ty} {n8}, {w_bits}");
                cf
            };
            match cc {
                CondCode::E => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp eq {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp ne {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::S => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp slt {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp sge {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::B => Ok(emit_cf(ir, tmp_idx)),
                CondCode::Ae => {
                    let cf = emit_cf(ir, tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = xor i1 {cf}, true");
                    Ok(t)
                }
                CondCode::Be => {
                    let cf = emit_cf(ir, tmp_idx);
                    let zf = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {zf} = icmp eq {ty} {rv}, 0");
                    let _ = writeln!(ir, "  {t} = or i1 {cf}, {zf}");
                    Ok(t)
                }
                CondCode::A => {
                    let cf = emit_cf(ir, tmp_idx);
                    let nz = next_tmp(tmp_idx);
                    let nc = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {nz} = icmp ne {ty} {rv}, 0");
                    let _ = writeln!(ir, "  {nc} = xor i1 {cf}, true");
                    let _ = writeln!(ir, "  {t} = and i1 {nz}, {nc}");
                    Ok(t)
                }
                CondCode::O => Ok("false".to_string()),
                CondCode::No => Ok("true".to_string()),
                CondCode::L => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp slt {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::Ge => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp sge {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::Le => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp sle {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::G => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp sgt {ty} {rv}, 0");
                    Ok(t)
                }
                _ => Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on Bzhi"))),
            }
        }
        FlagOrigin::BitTest { width, val, bit_idx } => {
            let ty = llvm_int_ty(*width);
            let shifted = next_tmp(tmp_idx);
            let bit = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {shifted} = lshr {ty} {}, {}", val_name(*val), val_name(*bit_idx));
            let _ = writeln!(ir, "  {bit} = and {ty} {shifted}, 1");
            match cc {
                CondCode::B => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp ne {ty} {bit}, 0");
                    Ok(t)
                }
                CondCode::Ae => {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp eq {ty} {bit}, 0");
                    Ok(t)
                }
                _ => Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on BitTest"))),
            }
        }
        FlagOrigin::Adc { width, lhs, rhs, cf_i1, res } => {
            let ty = llvm_int_ty(*width);
            let l = val_name(*lhs);
            let r = val_name(*rhs);
            let rv = val_name(*res);
            emit_adc_sbb_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, true, cc, &l, &r, cf_i1, &rv)
        }
        FlagOrigin::Sbb { width, lhs, rhs, cf_i1, res } => {
            let ty = llvm_int_ty(*width);
            let l = val_name(*lhs);
            let r = val_name(*rhs);
            let rv = val_name(*res);
            emit_adc_sbb_cond_i1(ir, tmp_idx, needed_intrinsics, *width, ty, false, cc, &l, &r, cf_i1, &rv)
        }
        FlagOrigin::Shift { kind, width, lhs, count, res } => {
            let ty = llvm_int_ty(*width);
            let rv = val_name(*res);
            let mask = if *width == Width::W64 { 63 } else { 31 };
            let bits = width.bits() as u64;
            match cc {
                CondCode::E | CondCode::Ne => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::E { "eq" } else { "ne" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::S | CondCode::Ns => {
                    let t = next_tmp(tmp_idx);
                    let pred = if cc == CondCode::S { "slt" } else { "sge" };
                    let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {rv}, 0");
                    Ok(t)
                }
                CondCode::P | CondCode::Np => {
                    Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, *width, &rv, cc == CondCode::Np))
                }
                CondCode::B | CondCode::Ae => {
                    // Exact shift CF (for count > 0):
                    // SHL: bit (W - c) of lhs; SHR/SAR: bit (c - 1) of lhs.
                    let cnt_w = next_tmp(tmp_idx);
                    let cnt_m = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {cnt_w} = zext i8 {} to i64", val_name(*count));
                    let _ = writeln!(ir, "  {cnt_m} = and i64 {cnt_w}, {mask}");
                    let l64 = if *width == Width::W64 {
                        val_name(*lhs)
                    } else {
                        let t = next_tmp(tmp_idx);
                        let ext = if *kind == AluKind::Sar { "sext" } else { "zext" };
                        let _ = writeln!(ir, "  {t} = {ext} {ty} {} to i64", val_name(*lhs));
                        t
                    };
                    let bit_pos = next_tmp(tmp_idx);
                    if *kind == AluKind::Shl {
                        let _ = writeln!(ir, "  {bit_pos} = sub i64 {bits}, {cnt_m}");
                    } else {
                        let _ = writeln!(ir, "  {bit_pos} = sub i64 {cnt_m}, 1");
                    }
                    let bp_safe = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {bp_safe} = and i64 {bit_pos}, 63");
                    let sh = next_tmp(tmp_idx);
                    let b1 = next_tmp(tmp_idx);
                    let cf_raw = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {sh} = lshr i64 {l64}, {bp_safe}");
                    let _ = writeln!(ir, "  {b1} = and i64 {sh}, 1");
                    let _ = writeln!(ir, "  {cf_raw} = icmp ne i64 {b1}, 0");
                    if cc == CondCode::B {
                        Ok(cf_raw)
                    } else {
                        Ok(emit_not_i1(ir, tmp_idx, &cf_raw))
                    }
                }
                CondCode::O | CondCode::No => {
                    // Exact 1-bit shift OF: SHL: MSB(res) ^ CF; SHR: MSB(lhs); SAR: 0.
                    let of = match kind {
                        AluKind::Sar => {
                            let t = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {t} = icmp ne i1 true, true");
                            t
                        }
                        AluKind::Shr => {
                            let t = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {t} = icmp slt {ty} {}, 0", val_name(*lhs));
                            t
                        }
                        AluKind::Shl => {
                            let msb_in = next_tmp(tmp_idx);
                            let msb_out = next_tmp(tmp_idx);
                            let t = next_tmp(tmp_idx);
                            let _ = writeln!(ir, "  {msb_in} = icmp slt {ty} {}, 0", val_name(*lhs));
                            let _ = writeln!(ir, "  {msb_out} = icmp slt {ty} {rv}, 0");
                            let _ = writeln!(ir, "  {t} = xor i1 {msb_in}, {msb_out}");
                            t
                        }
                        _ => return Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on Shift::{kind:?}"))),
                    };
                    if cc == CondCode::O {
                        Ok(of)
                    } else {
                        Ok(emit_not_i1(ir, tmp_idx, &of))
                    }
                }
                _ => Err(EmitError::UnsupportedOp(format!("CondCode::{cc:?} on Shift"))),
            }
        }
        FlagOrigin::X87Cmp { lhs, rhs } => {
            let l = next_tmp(tmp_idx);
            let r = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {l} = bitcast i64 {} to double", val_name(*lhs));
            let _ = writeln!(ir, "  {r} = bitcast i64 {} to double", val_name(*rhs));
            let pred = match cc {
                CondCode::A => "ogt",
                CondCode::Ae => "oge",
                CondCode::B => "ult",
                CondCode::Be => "ule",
                CondCode::E => "ueq",
                CondCode::Ne => "one",
                CondCode::P => "uno",
                CondCode::Np => "ord",
                _ => {
                    return Err(EmitError::UnsupportedOp(format!(
                        "CondCode::{cc:?} on X87Cmp"
                    )));
                }
            };
            let t = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {t} = fcmp {pred} double {l}, {r}");
            Ok(t)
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
        FlagOrigin::MaterializedRflags { var, defined_mask } => {
            let need = match cc {
                CondCode::B | CondCode::Ae => FLAG_BIT_CF,
                CondCode::E | CondCode::Ne => FLAG_BIT_ZF,
                CondCode::Be | CondCode::A => FLAG_BIT_CF | FLAG_BIT_ZF,
                CondCode::S | CondCode::Ns => FLAG_BIT_SF,
                CondCode::P | CondCode::Np => FLAG_BIT_PF,
                CondCode::O | CondCode::No => FLAG_BIT_OF,
                CondCode::L | CondCode::Ge => FLAG_BIT_SF | FLAG_BIT_OF,
                CondCode::Le | CondCode::G => FLAG_BIT_ZF | FLAG_BIT_SF | FLAG_BIT_OF,
            };
            if (defined_mask & need) != need {
                return Err(EmitError::UnsupportedOp(format!(
                    "CondCode::{cc:?} on MaterializedRflags missing flags (need={need:#x}, have={defined_mask:#x})"
                )));
            }
            let extract_bit = |ir: &mut String, tmp_idx: &mut u32, shift: u32| -> String {
                let s = if shift == 0 {
                    var.clone()
                } else {
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = lshr i64 {var}, {shift}");
                    t
                };
                let b = next_tmp(tmp_idx);
                let _ = writeln!(ir, "  {b} = trunc i64 {s} to i1");
                b
            };
            match cc {
                CondCode::B => Ok(extract_bit(ir, tmp_idx, 0)),
                CondCode::Ae => {
                    let cf = extract_bit(ir, tmp_idx, 0);
                    Ok(emit_not_i1(ir, tmp_idx, &cf))
                }
                CondCode::E => Ok(extract_bit(ir, tmp_idx, 6)),
                CondCode::Ne => {
                    let zf = extract_bit(ir, tmp_idx, 6);
                    Ok(emit_not_i1(ir, tmp_idx, &zf))
                }
                CondCode::Be => {
                    let cf = extract_bit(ir, tmp_idx, 0);
                    let zf = extract_bit(ir, tmp_idx, 6);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = or i1 {cf}, {zf}");
                    Ok(t)
                }
                CondCode::A => {
                    let cf = extract_bit(ir, tmp_idx, 0);
                    let zf = extract_bit(ir, tmp_idx, 6);
                    let o = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {o} = or i1 {cf}, {zf}");
                    Ok(emit_not_i1(ir, tmp_idx, &o))
                }
                CondCode::S => Ok(extract_bit(ir, tmp_idx, 7)),
                CondCode::Ns => {
                    let sf = extract_bit(ir, tmp_idx, 7);
                    Ok(emit_not_i1(ir, tmp_idx, &sf))
                }
                CondCode::P => Ok(extract_bit(ir, tmp_idx, 2)),
                CondCode::Np => {
                    let pf = extract_bit(ir, tmp_idx, 2);
                    Ok(emit_not_i1(ir, tmp_idx, &pf))
                }
                CondCode::O => Ok(extract_bit(ir, tmp_idx, 11)),
                CondCode::No => {
                    let of = extract_bit(ir, tmp_idx, 11);
                    Ok(emit_not_i1(ir, tmp_idx, &of))
                }
                CondCode::L => {
                    let sf = extract_bit(ir, tmp_idx, 7);
                    let of = extract_bit(ir, tmp_idx, 11);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = xor i1 {sf}, {of}");
                    Ok(t)
                }
                CondCode::Ge => {
                    let sf = extract_bit(ir, tmp_idx, 7);
                    let of = extract_bit(ir, tmp_idx, 11);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {t} = icmp eq i1 {sf}, {of}");
                    Ok(t)
                }
                CondCode::Le => {
                    let zf = extract_bit(ir, tmp_idx, 6);
                    let sf = extract_bit(ir, tmp_idx, 7);
                    let of = extract_bit(ir, tmp_idx, 11);
                    let x = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {x} = xor i1 {sf}, {of}");
                    let _ = writeln!(ir, "  {t} = or i1 {zf}, {x}");
                    Ok(t)
                }
                CondCode::G => {
                    let zf = extract_bit(ir, tmp_idx, 6);
                    let sf = extract_bit(ir, tmp_idx, 7);
                    let of = extract_bit(ir, tmp_idx, 11);
                    let x = next_tmp(tmp_idx);
                    let o = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {x} = xor i1 {sf}, {of}");
                    let _ = writeln!(ir, "  {o} = or i1 {zf}, {x}");
                    Ok(emit_not_i1(ir, tmp_idx, &o))
                }
            }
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

fn emit_adc_sbb_cond_i1(
    ir: &mut String,
    tmp_idx: &mut u32,
    needed_intrinsics: &mut BTreeSet<String>,
    width: Width,
    ty: &str,
    is_adc: bool,
    cc: CondCode,
    l: &str,
    r: &str,
    cf_i1: &str,
    res: &str,
) -> Result<String, EmitError> {
    let emit_cf = |ir: &mut String, tmp_idx: &mut u32, needed: &mut BTreeSet<String>| -> String {
        let cf_ext = next_tmp(tmp_idx);
        let _ = writeln!(ir, "  {cf_ext} = zext i1 {cf_i1} to {ty}");
        let intr = if is_adc {
            format!("llvm.uadd.with.overflow.{ty}")
        } else {
            format!("llvm.usub.with.overflow.{ty}")
        };
        needed.insert(format!("declare {{ {ty}, i1 }} @{intr}({ty}, {ty})"));
        let p1 = next_tmp(tmp_idx);
        let s1 = next_tmp(tmp_idx);
        let c1 = next_tmp(tmp_idx);
        let p2 = next_tmp(tmp_idx);
        let c2 = next_tmp(tmp_idx);
        let cf = next_tmp(tmp_idx);
        let _ = writeln!(ir, "  {p1} = call {{ {ty}, i1 }} @{intr}({ty} {l}, {ty} {r})");
        let _ = writeln!(ir, "  {s1} = extractvalue {{ {ty}, i1 }} {p1}, 0");
        let _ = writeln!(ir, "  {c1} = extractvalue {{ {ty}, i1 }} {p1}, 1");
        let _ = writeln!(ir, "  {p2} = call {{ {ty}, i1 }} @{intr}({ty} {s1}, {ty} {cf_ext})");
        let _ = writeln!(ir, "  {c2} = extractvalue {{ {ty}, i1 }} {p2}, 1");
        let _ = writeln!(ir, "  {cf} = or i1 {c1}, {c2}");
        cf
    };
    let emit_of = |ir: &mut String, tmp_idx: &mut u32, needed: &mut BTreeSet<String>| -> String {
        let cf_ext = next_tmp(tmp_idx);
        let _ = writeln!(ir, "  {cf_ext} = zext i1 {cf_i1} to {ty}");
        let intr = if is_adc {
            format!("llvm.sadd.with.overflow.{ty}")
        } else {
            format!("llvm.ssub.with.overflow.{ty}")
        };
        needed.insert(format!("declare {{ {ty}, i1 }} @{intr}({ty}, {ty})"));
        let p1 = next_tmp(tmp_idx);
        let s1 = next_tmp(tmp_idx);
        let o1 = next_tmp(tmp_idx);
        let p2 = next_tmp(tmp_idx);
        let o2 = next_tmp(tmp_idx);
        let of = next_tmp(tmp_idx);
        let _ = writeln!(ir, "  {p1} = call {{ {ty}, i1 }} @{intr}({ty} {l}, {ty} {r})");
        let _ = writeln!(ir, "  {s1} = extractvalue {{ {ty}, i1 }} {p1}, 0");
        let _ = writeln!(ir, "  {o1} = extractvalue {{ {ty}, i1 }} {p1}, 1");
        let _ = writeln!(ir, "  {p2} = call {{ {ty}, i1 }} @{intr}({ty} {s1}, {ty} {cf_ext})");
        let _ = writeln!(ir, "  {o2} = extractvalue {{ {ty}, i1 }} {p2}, 1");
        let _ = writeln!(ir, "  {of} = xor i1 {o1}, {o2}");
        of
    };
    match cc {
        CondCode::E | CondCode::Ne => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::E { "eq" } else { "ne" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {res}, 0");
            Ok(t)
        }
        CondCode::B => Ok(emit_cf(ir, tmp_idx, needed_intrinsics)),
        CondCode::Ae => {
            let cf = emit_cf(ir, tmp_idx, needed_intrinsics);
            Ok(emit_not_i1(ir, tmp_idx, &cf))
        }
        CondCode::Be | CondCode::A => {
            let cf = emit_cf(ir, tmp_idx, needed_intrinsics);
            let zf = next_tmp(tmp_idx);
            let be = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {zf} = icmp eq {ty} {res}, 0");
            let _ = writeln!(ir, "  {be} = or i1 {cf}, {zf}");
            if cc == CondCode::Be { Ok(be) } else { Ok(emit_not_i1(ir, tmp_idx, &be)) }
        }
        CondCode::S | CondCode::Ns => {
            let t = next_tmp(tmp_idx);
            let pred = if cc == CondCode::S { "slt" } else { "sge" };
            let _ = writeln!(ir, "  {t} = icmp {pred} {ty} {res}, 0");
            Ok(t)
        }
        CondCode::O => Ok(emit_of(ir, tmp_idx, needed_intrinsics)),
        CondCode::No => {
            let of = emit_of(ir, tmp_idx, needed_intrinsics);
            Ok(emit_not_i1(ir, tmp_idx, &of))
        }
        CondCode::P | CondCode::Np => {
            Ok(emit_parity_i1(ir, tmp_idx, needed_intrinsics, width, res, cc == CondCode::Np))
        }
        CondCode::L | CondCode::Ge | CondCode::Le | CondCode::G => {
            let sf = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {sf} = icmp slt {ty} {res}, 0");
            let of = emit_of(ir, tmp_idx, needed_intrinsics);
            let lt = next_tmp(tmp_idx);
            let _ = writeln!(ir, "  {lt} = xor i1 {sf}, {of}");
            match cc {
                CondCode::L => Ok(lt),
                CondCode::Ge => Ok(emit_not_i1(ir, tmp_idx, &lt)),
                CondCode::Le => {
                    let zf = next_tmp(tmp_idx);
                    let t = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {zf} = icmp eq {ty} {res}, 0");
                    let _ = writeln!(ir, "  {t} = or i1 {zf}, {lt}");
                    Ok(t)
                }
                CondCode::G => {
                    let zf = next_tmp(tmp_idx);
                    let le = next_tmp(tmp_idx);
                    let _ = writeln!(ir, "  {zf} = icmp eq {ty} {res}, 0");
                    let _ = writeln!(ir, "  {le} = or i1 {zf}, {lt}");
                    Ok(emit_not_i1(ir, tmp_idx, &le))
                }
                _ => unreachable!(),
            }
        }
    }
}
