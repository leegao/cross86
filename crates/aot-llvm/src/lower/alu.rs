use std::fmt::Write as _;

use aarch64_ir::{
    BitRange, FlagMask, IntegerSize, NzcvCondition, NzcvControl, Opcode, ParityControl,
    RmifControl, RotateDirection, Shift, ShiftFlagsControl, ShiftType, StateSlot, Type, ValueId,
};

use crate::ctx::LlvmEmitCtx;

pub(crate) fn try_lower_alu(
    ctx: &mut LlvmEmitCtx<'_>,
    iid: aarch64_ir::InstId,
    op: Opcode,
    ops: &[ValueId],
    aux: u64,
    res_bits: u32,
) -> Result<bool, String> {
    match op {
                    Opcode::Nop
                    | Opcode::InterruptPoll
                    | Opcode::AlignmentCheck
                    | Opcode::InvalidateFlags
                    | Opcode::Prefetch
                    | Opcode::TrapIf => {}

                    Opcode::Fence => {
                        writeln!(ctx.ir, "  fence seq_cst").unwrap();
                    }

                    Opcode::Immediate => {
                        let t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {t} = add i64 0, {}", aux as i64).unwrap();
                        ctx.store_res(iid, 0, &t);
                    }

                    Opcode::GuestAddress => {
                        let t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {t} = add i64 %image_slide, {}", aux as i64).unwrap();
                        ctx.store_res(iid, 0, &t);
                    }

                    Opcode::Copy | Opcode::IntToAddress | Opcode::AddressToInt => {
                        let res_is_vec = ctx.sb.results(iid).and_then(|r| r.first()).map(|v| v.ty() == Type::V128).unwrap_or(false);
                        if res_is_vec {
                            let a = ctx.load_vec(ops[0]);
                            ctx.store_vec_res(iid, 0, &a);
                        } else {
                            let a = ctx.load_val(ops[0]);
                            let r = if res_bits < 64 {
                                let t = ctx.trunc_to(&a, res_bits);
                                ctx.zext_from(&t, res_bits)
                            } else {
                                a
                            };
                            ctx.store_res(iid, 0, &r);
                        }
                    }

                    Opcode::ReadState => {
                        let slot =
                            StateSlot::decode(aux).ok_or_else(|| format!("bad slot {aux:#x}"))?;
                        match slot {
                            StateSlot::Gpr(r) => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = load i64, ptr %gpr_{r}, align 8").unwrap();
                                ctx.store_res(iid, 0, &t);
                            }
                            StateSlot::Flags => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = load i64, ptr %nzcv, align 8").unwrap();
                                ctx.store_res(iid, 0, &t);
                            }
                            StateSlot::GsBase => {
                                ctx.store_res(iid, 0, "%gs_base");
                            }
                            StateSlot::DirectionStep => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = load i64, ptr %df_step, align 8").unwrap();
                                ctx.store_res(iid, 0, &t);
                            }
                            StateSlot::DirectionFlag => {
                                let step = ctx.next_tmp();
                                let is_neg = ctx.next_tmp();
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {step} = load i64, ptr %df_step, align 8").unwrap();
                                writeln!(ctx.ir, "  {is_neg} = icmp slt i64 {step}, 0").unwrap();
                                writeln!(ctx.ir, "  {t} = zext i1 {is_neg} to i64").unwrap();
                                ctx.store_res(iid, 0, &t);
                            }
                            StateSlot::Vector(r) if (r as usize) < 16 => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                ctx.store_vec_res(iid, 0, &t);
                            }
                            other => return Err(format!("unsupported ReadState({other:?})")),
                        }
                    }

                    Opcode::WriteState => {
                        let slot =
                            StateSlot::decode(aux).ok_or_else(|| format!("bad slot {aux:#x}"))?;
                        match slot {
                            StateSlot::Gpr(r) => {
                                let v = ctx.load_val(ops[0]);
                                let w = ctx.val_bits(ops[0]);
                                let v_norm = if w < 64 {
                                    let t = ctx.trunc_to(&v, w);
                                    ctx.zext_from(&t, w)
                                } else {
                                    v
                                };
                                writeln!(ctx.ir, "  store i64 {v_norm}, ptr %gpr_{r}, align 8").unwrap();
                                if ctx.opts.v2_deopt {
                                    if !ctx.spec.has_intra_calls && (ctx.cond_write_gprs & (1u16 << r)) != 0 {
                                        writeln!(ctx.ir, "  store i1 true, ptr %w_g{r}, align 1").unwrap();
                                    }
                                } else {
                                    let needs_ee = ctx.spec.may_early_exit
                                        || ctx.spec.has_intra_calls
                                        || !ctx.spec.has_normal_return;
                                    if needs_ee && (ctx.spec.static_dirty_gprs & (1u16 << r)) == 0 {
                                        let dm0 = ctx.next_tmp();
                                        let dm1 = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {dm0} = load i64, ptr %dirty_mask, align 8").unwrap();
                                        writeln!(ctx.ir, "  {dm1} = or i64 {dm0}, {}", 1u64 << r).unwrap();
                                        writeln!(ctx.ir, "  store i64 {dm1}, ptr %dirty_mask, align 8").unwrap();
                                    }
                                }
                            }
                            StateSlot::Flags => {
                                let v = ctx.load_val(ops[0]);
                                ctx.store_nzcv(&v, None);
                            }
                            StateSlot::DirectionStep => {
                                let v = ctx.load_val(ops[0]);
                                writeln!(ctx.ir, "  store i64 {v}, ptr %df_step, align 8").unwrap();
                            }
                            StateSlot::DirectionFlag => {
                                let v = ctx.load_val(ops[0]);
                                let nz = ctx.next_tmp();
                                let step = ctx.next_tmp();
                                writeln!(ctx.ir, "  {nz} = icmp ne i64 {v}, 0").unwrap();
                                writeln!(ctx.ir, "  {step} = select i1 {nz}, i64 -1, i64 1").unwrap();
                                writeln!(ctx.ir, "  store i64 {step}, ptr %df_step, align 8").unwrap();
                            }
                            StateSlot::Vector(r) if (r as usize) < 16 => {
                                let v = ctx.load_vec(ops[0]);
                                writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                                if ctx.opts.v2_deopt {
                                    if !ctx.spec.has_intra_calls && (ctx.cond_write_xmms & (1u16 << r)) != 0 {
                                        writeln!(ctx.ir, "  store i1 true, ptr %w_x{r}, align 1").unwrap();
                                    }
                                } else {
                                    let needs_ee = ctx.spec.may_early_exit
                                        || ctx.spec.has_intra_calls
                                        || !ctx.spec.has_normal_return;
                                    if needs_ee && (ctx.spec.static_dirty_xmms & (1u16 << r)) == 0 {
                                        let dm0 = ctx.next_tmp();
                                        let dm1 = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {dm0} = load i64, ptr %dirty_mask, align 8").unwrap();
                                        writeln!(ctx.ir, "  {dm1} = or i64 {dm0}, {}", 1u64 << (16 + r)).unwrap();
                                        writeln!(ctx.ir, "  store i64 {dm1}, ptr %dirty_mask, align 8").unwrap();
                                    }
                                }
                            }
                            other => return Err(format!("unsupported WriteState({other:?})")),
                        }
                    }

                    Opcode::Add
                    | Opcode::AddressAdd
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor => {
                        let res_is_vec = ctx.sb.results(iid).and_then(|r| r.first()).map(|v| v.ty() == Type::V128).unwrap_or(false);
                        let mnemonic = match op {
                            Opcode::Add | Opcode::AddressAdd => "add",
                            Opcode::Sub => "sub",
                            Opcode::Mul => "mul",
                            Opcode::And => "and",
                            Opcode::Or => "or",
                            Opcode::Xor => "xor",
                            _ => unreachable!(),
                        };
                        if res_is_vec {
                            let a = ctx.load_vec(ops[0]);
                            let b = ctx.load_vec(ops[1]);
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rt} = {mnemonic} <2 x i64> {a}, {b}").unwrap();
                            ctx.store_vec_res(iid, 0, &rt);
                        } else {
                            let a = ctx.load_val(ops[0]);
                            let b = ctx.load_val(ops[1]);
                            let w = res_bits;
                            let at = ctx.trunc_to(&a, w);
                            let bt = ctx.trunc_to(&b, w);
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rt} = {mnemonic} i{w} {at}, {bt}").unwrap();
                            let r64 = ctx.zext_from(&rt, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::AndNot => {
                        let res_is_vec = ctx.sb.results(iid).and_then(|r| r.first()).map(|v| v.ty() == Type::V128).unwrap_or(false);
                        if res_is_vec {
                            let a = ctx.load_vec(ops[0]);
                            let b = ctx.load_vec(ops[1]);
                            let nb = ctx.next_tmp();
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {nb} = xor <2 x i64> {b}, <i64 -1, i64 -1>").unwrap();
                            writeln!(ctx.ir, "  {rt} = and <2 x i64> {a}, {nb}").unwrap();
                            ctx.store_vec_res(iid, 0, &rt);
                        } else {
                            let a = ctx.load_val(ops[0]);
                            let b = ctx.load_val(ops[1]);
                            let w = res_bits;
                            let at = ctx.trunc_to(&a, w);
                            let bt = ctx.trunc_to(&b, w);
                            let nb = ctx.next_tmp();
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {nb} = xor i{w} {bt}, -1").unwrap();
                            writeln!(ctx.ir, "  {rt} = and i{w} {at}, {nb}").unwrap();
                            let r64 = ctx.zext_from(&rt, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::AddConstant => {
                        let a = ctx.load_val(ops[0]);
                        let w = res_bits;
                        let at = ctx.trunc_to(&a, w);
                        let rt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {rt} = add i{w} {at}, {}", aux as i64).unwrap();
                        let r64 = ctx.zext_from(&rt, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::AddShift
                    | Opcode::SubShift
                    | Opcode::AndShift
                    | Opcode::OrShift
                    | Opcode::XorShift => {
                        let sh = Shift::decode(aux).ok_or_else(|| format!("bad shift {aux:#x}"))?;
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = res_bits;
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let amt = sh.amount() as u32;
                        let b_sh = if amt == 0 {
                            bt
                        } else {
                            let s = ctx.next_tmp();
                            let shop = match sh.ty() {
                                ShiftType::Lsl => "shl",
                                ShiftType::Lsr => "lshr",
                                ShiftType::Asr => "ashr",
                                ShiftType::Ror => {
                                    writeln!(ctx.ir, "  {s} = call i{w} @llvm.fshr.i{w}(i{w} {bt}, i{w} {bt}, i{w} {amt})").unwrap();
                                    ""
                                }
                            };
                            if !shop.is_empty() {
                                writeln!(ctx.ir, "  {s} = {shop} i{w} {bt}, {amt}").unwrap();
                            }
                            s
                        };
                        let mnemonic = match op {
                            Opcode::AddShift => "add",
                            Opcode::SubShift => "sub",
                            Opcode::AndShift => "and",
                            Opcode::OrShift => "or",
                            Opcode::XorShift => "xor",
                            _ => unreachable!(),
                        };
                        let rt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {rt} = {mnemonic} i{w} {at}, {b_sh}").unwrap();
                        let r64 = ctx.zext_from(&rt, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::Not => {
                        let res_is_vec = ctx.sb.results(iid).and_then(|r| r.first()).map(|v| v.ty() == Type::V128).unwrap_or(false);
                        if res_is_vec {
                            let a = ctx.load_vec(ops[0]);
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rt} = xor <2 x i64> {a}, <i64 -1, i64 -1>").unwrap();
                            ctx.store_vec_res(iid, 0, &rt);
                        } else {
                            let a = ctx.load_val(ops[0]);
                            let w = res_bits;
                            let at = ctx.trunc_to(&a, w);
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rt} = xor i{w} {at}, -1").unwrap();
                            let r64 = ctx.zext_from(&rt, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::Neg => {
                        let a = ctx.load_val(ops[0]);
                        let w = res_bits;
                        let at = ctx.trunc_to(&a, w);
                        let rt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {rt} = sub i{w} 0, {at}").unwrap();
                        let r64 = ctx.zext_from(&rt, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::ByteSwap => {
                        let a = ctx.load_val(ops[0]);
                        let w = res_bits;
                        if w == 8 {
                            let t8 = ctx.trunc_to(&a, 8);
                            let r64 = ctx.zext_from(&t8, 8);
                            ctx.store_res(iid, 0, &r64);
                        } else {
                            let at = ctx.trunc_to(&a, w);
                            let rt = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rt} = call i{w} @llvm.bswap.i{w}(i{w} {at})").unwrap();
                            let r64 = ctx.zext_from(&rt, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::CountLeadingZeros
                    | Opcode::CountTrailingZeros
                    | Opcode::BitScanForward
                    | Opcode::BitScanReverse
                    => {
                        let a = ctx.load_val(ops[0]);
                        let w = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, w);
                        let rt = ctx.next_tmp();
                        match op {
                            Opcode::CountLeadingZeros => {
                                writeln!(ctx.ir, "  {rt} = call i{w} @llvm.ctlz.i{w}(i{w} {at}, i1 false)").unwrap();
                            }
                            Opcode::CountTrailingZeros | Opcode::BitScanForward => {
                                writeln!(ctx.ir, "  {rt} = call i{w} @llvm.cttz.i{w}(i{w} {at}, i1 false)").unwrap();
                            }
                            Opcode::BitScanReverse => {
                                let lz = ctx.next_tmp();
                                writeln!(ctx.ir, "  {lz} = call i{w} @llvm.ctlz.i{w}(i{w} {at}, i1 false)").unwrap();
                                writeln!(ctx.ir, "  {rt} = sub i{w} {}, {lz}", w - 1).unwrap();
                            }
                            _ => unreachable!(),
                        }
                        let r64 = ctx.zext_from(&rt, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::ShiftLeft | Opcode::ShiftRight | Opcode::ShiftRightSigned => {
                        let a = ctx.load_val(ops[0]);
                        let c = ctx.load_val(ops[1]);
                        let w = res_bits;
                        let sw = w.max(32);
                        let cmask = if sw == 64 { 63 } else { 31 };
                        let a_in = if w < 32 {
                            let at = ctx.trunc_to(&a, w);
                            let ext = ctx.next_tmp();
                            if op == Opcode::ShiftRightSigned {
                                writeln!(ctx.ir, "  {ext} = sext i{w} {at} to i32").unwrap();
                            } else {
                                writeln!(ctx.ir, "  {ext} = zext i{w} {at} to i32").unwrap();
                            }
                            ext
                        } else {
                            ctx.trunc_to(&a, sw)
                        };
                        let ct = ctx.trunc_to(&c, sw);
                        let cm = ctx.next_tmp();
                        let rt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cm} = and i{sw} {ct}, {cmask}").unwrap();
                        let shop = match op {
                            Opcode::ShiftLeft => "shl",
                            Opcode::ShiftRight => "lshr",
                            Opcode::ShiftRightSigned => "ashr",
                            _ => unreachable!(),
                        };
                        writeln!(ctx.ir, "  {rt} = {shop} i{sw} {a_in}, {cm}").unwrap();
                        let r_w = if w < 32 {
                            let tr = ctx.next_tmp();
                            writeln!(ctx.ir, "  {tr} = trunc i32 {rt} to i{w}").unwrap();
                            tr
                        } else {
                            rt
                        };
                        let r64 = ctx.zext_from(&r_w, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::RotateLeft | Opcode::RotateRight => {
                        let a = ctx.load_val(ops[0]);
                        let c = ctx.load_val(ops[1]);
                        let w = res_bits;
                        let at = ctx.trunc_to(&a, w);
                        let ct = ctx.trunc_to(&c, w);
                        let rt = ctx.next_tmp();
                        let intr = if op == Opcode::RotateLeft { "fshl" } else { "fshr" };
                        writeln!(ctx.ir, "  {rt} = call i{w} @llvm.{intr}.i{w}(i{w} {at}, i{w} {at}, i{w} {ct})").unwrap();
                        let r64 = ctx.zext_from(&rt, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::FunnelShiftLeft | Opcode::FunnelShiftRight => {
                        let lhs = ctx.load_val(ops[0]);
                        let rhs = ctx.load_val(ops[1]);
                        let cnt = ctx.load_val(ops[2]);
                        let w = res_bits;
                        let lt = ctx.trunc_to(&lhs, w);
                        let rt_v = ctx.trunc_to(&rhs, w);
                        let ct = ctx.trunc_to(&cnt, w);
                        let res = ctx.next_tmp();
                        if op == Opcode::FunnelShiftLeft {
                            writeln!(ctx.ir, "  {res} = call i{w} @llvm.fshl.i{w}(i{w} {lt}, i{w} {rt_v}, i{w} {ct})").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {res} = call i{w} @llvm.fshr.i{w}(i{w} {rt_v}, i{w} {lt}, i{w} {ct})").unwrap();
                        }
                        let r64 = ctx.zext_from(&res, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::ExtractBits => {
                        let br = BitRange::decode(aux).ok_or_else(|| format!("bad BitRange {aux:#x}"))?;
                        let a = ctx.load_val(ops[0]);
                        let lsb = br.lsb() as u32;
                        let width = (aux >> 8) as u32 & 0xff;
                        let mask: u64 = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
                        let sh = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {sh} = lshr i64 {a}, {lsb}").unwrap();
                        writeln!(ctx.ir, "  {res} = and i64 {sh}, {mask}").unwrap();
                        ctx.store_res(iid, 0, &res);
                    }

                    Opcode::ZeroExtend | Opcode::Truncate => {
                        let a = ctx.load_val(ops[0]);
                        let src_bits = ctx.val_bits(ops[0]);
                        let keep_bits = if op == Opcode::ZeroExtend {
                            src_bits.min(res_bits)
                        } else {
                            res_bits
                        };
                        let mask = match keep_bits {
                            8 => 0xffu64,
                            16 => 0xffffu64,
                            32 => 0xffff_ffffu64,
                            _ => u64::MAX,
                        };
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {r} = and i64 {a}, {mask}").unwrap();
                        ctx.store_res(iid, 0, &r);
                    }

                    Opcode::SignExtend => {
                        let a = ctx.load_val(ops[0]);
                        let src_bits = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, src_bits);
                        let sx = if src_bits < res_bits {
                            let s = ctx.next_tmp();
                            writeln!(ctx.ir, "  {s} = sext i{src_bits} {at} to i{res_bits}").unwrap();
                            s
                        } else if src_bits > res_bits {
                            let s = ctx.next_tmp();
                            writeln!(ctx.ir, "  {s} = trunc i{src_bits} {at} to i{res_bits}").unwrap();
                            s
                        } else {
                            at
                        };
                        let r64 = ctx.zext_from(&sx, res_bits);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::Extract => {
                        // Extract sub-element of width res_bits at byte offset `aux`
                        let a = ctx.load_val(ops[0]);
                        let shift = (aux as u32) * 8;
                        let mask: u64 = if res_bits >= 64 { u64::MAX } else { (1u64 << res_bits) - 1 };
                        let sh = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {sh} = lshr i64 {a}, {shift}").unwrap();
                        writeln!(ctx.ir, "  {res} = and i64 {sh}, {mask}").unwrap();
                        ctx.store_res(iid, 0, &res);
                    }

                    Opcode::Insert => {
                        // Insert(base, value) at byte offset `aux` with width of `value`
                        let base = ctx.load_val(ops[0]);
                        let val = ctx.load_val(ops[1]);
                        let vbits = ctx.val_bits(ops[1]);
                        let shift = (aux as u32) * 8;
                        let vmask: u64 = if vbits >= 64 { u64::MAX } else { (1u64 << vbits) - 1 };
                        let clear_mask = !(vmask << shift);
                        let b_clr = ctx.next_tmp();
                        let v_m = ctx.next_tmp();
                        let v_sh = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {b_clr} = and i64 {base}, {clear_mask}").unwrap();
                        writeln!(ctx.ir, "  {v_m} = and i64 {val}, {vmask}").unwrap();
                        writeln!(ctx.ir, "  {v_sh} = shl i64 {v_m}, {shift}").unwrap();
                        writeln!(ctx.ir, "  {res} = or i64 {b_clr}, {v_sh}").unwrap();
                        ctx.store_res(iid, 0, &res);
                    }

                    Opcode::AddWithFlags | Opcode::AddNzcv => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = if op == Opcode::AddWithFlags {
                            res_bits
                        } else {
                            IntegerSize::decode(aux).map(crate::ctx::int_size_bits).unwrap_or(ctx.val_bits(ops[0]))
                        };
                        let ty = format!("i{w}");
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let uadd = ctx.next_tmp();
                        let sadd = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        let cf = ctx.next_tmp();
                        let of = ctx.next_tmp();
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {uadd} = call {{{ty}, i1}} @llvm.uadd.with.overflow.{ty}({ty} {at}, {ty} {bt})").unwrap();
                        writeln!(ctx.ir, "  {sadd} = call {{{ty}, i1}} @llvm.sadd.with.overflow.{ty}({ty} {at}, {ty} {bt})").unwrap();
                        writeln!(ctx.ir, "  {res} = extractvalue {{{ty}, i1}} {uadd}, 0").unwrap();
                        writeln!(ctx.ir, "  {cf} = extractvalue {{{ty}, i1}} {uadd}, 1").unwrap();
                        writeln!(ctx.ir, "  {of} = extractvalue {{{ty}, i1}} {sadd}, 1").unwrap();
                        writeln!(ctx.ir, "  {nf} = icmp slt {ty} {res}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq {ty} {res}, 0").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, &cf, &of);
                        ctx.store_nzcv(&packed, Some(crate::ctx::LastNzcvFlags::Add { w, res: res.clone(), cf, of }));
                        if op == Opcode::AddWithFlags {
                            let r64 = ctx.zext_from(&res, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::SubWithFlags | Opcode::SubNzcv => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = if op == Opcode::SubWithFlags {
                            res_bits
                        } else {
                            IntegerSize::decode(aux).map(crate::ctx::int_size_bits).unwrap_or(ctx.val_bits(ops[0]))
                        };
                        let ty = format!("i{w}");
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let usub = ctx.next_tmp();
                        let ssub = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        let borrow = ctx.next_tmp();
                        let arm_c = ctx.next_tmp();
                        let of = ctx.next_tmp();
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {usub} = call {{{ty}, i1}} @llvm.usub.with.overflow.{ty}({ty} {at}, {ty} {bt})").unwrap();
                        writeln!(ctx.ir, "  {ssub} = call {{{ty}, i1}} @llvm.ssub.with.overflow.{ty}({ty} {at}, {ty} {bt})").unwrap();
                        writeln!(ctx.ir, "  {res} = extractvalue {{{ty}, i1}} {usub}, 0").unwrap();
                        writeln!(ctx.ir, "  {borrow} = extractvalue {{{ty}, i1}} {usub}, 1").unwrap();
                        writeln!(ctx.ir, "  {arm_c} = xor i1 {borrow}, true").unwrap();
                        writeln!(ctx.ir, "  {of} = extractvalue {{{ty}, i1}} {ssub}, 1").unwrap();
                        writeln!(ctx.ir, "  {nf} = icmp slt {ty} {res}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq {ty} {res}, 0").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, &arm_c, &of);
                        ctx.store_nzcv(&packed, Some(crate::ctx::LastNzcvFlags::Sub { w, a: at, b: bt, res: res.clone() }));
                        if op == Opcode::SubWithFlags {
                            let r64 = ctx.zext_from(&res, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::AndWithFlags | Opcode::TestNz | Opcode::TestZ => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = if op == Opcode::AndWithFlags {
                            res_bits
                        } else {
                            ctx.val_bits(ops[0])
                        };
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let res = ctx.next_tmp();
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {res} = and i{w} {at}, {bt}").unwrap();
                        writeln!(ctx.ir, "  {nf} = icmp slt i{w} {res}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq i{w} {res}, 0").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, "false", "false");
                        ctx.store_nzcv(&packed, Some(crate::ctx::LastNzcvFlags::And { w, res: res.clone() }));
                        if op == Opcode::AndWithFlags {
                            let r64 = ctx.zext_from(&res, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::Adc | Opcode::AdcWithFlags | Opcode::AdcNzcv | Opcode::NarrowAdc => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = if op == Opcode::AdcNzcv { ctx.val_bits(ops[0]) } else { res_bits };
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let wide = if w <= 32 { "i64" } else { "i128" };
                        let cur = ctx.next_tmp();
                        let csh = ctx.next_tmp();
                        let cb = ctx.next_tmp();
                        let aw = ctx.next_tmp();
                        let bw = ctx.next_tmp();
                        let cw = ctx.next_tmp();
                        let s1 = ctx.next_tmp();
                        let s2 = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cur} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {csh} = lshr i64 {cur}, 29").unwrap();
                        writeln!(ctx.ir, "  {cb} = and i64 {csh}, 1").unwrap();
                        writeln!(ctx.ir, "  {aw} = zext i{w} {at} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {bw} = zext i{w} {bt} to {wide}").unwrap();
                        if wide == "i64" {
                            writeln!(ctx.ir, "  {cw} = add i64 {cb}, 0").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {cw} = zext i64 {cb} to i128").unwrap();
                        }
                        writeln!(ctx.ir, "  {s1} = add {wide} {aw}, {bw}").unwrap();
                        writeln!(ctx.ir, "  {s2} = add {wide} {s1}, {cw}").unwrap();
                        writeln!(ctx.ir, "  {res} = trunc {wide} {s2} to i{w}").unwrap();
                        if op != Opcode::AdcNzcv {
                            let r64 = ctx.zext_from(&res, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                        if matches!(op, Opcode::AdcWithFlags | Opcode::AdcNzcv | Opcode::NarrowAdc) {
                            let c_sh = ctx.next_tmp();
                            let cf = ctx.next_tmp();
                            let nf = ctx.next_tmp();
                            let zf = ctx.next_tmp();
                            let x1 = ctx.next_tmp();
                            let x2 = ctx.next_tmp();
                            let xa = ctx.next_tmp();
                            let of = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_sh} = lshr {wide} {s2}, {w}").unwrap();
                            writeln!(ctx.ir, "  {cf} = icmp ne {wide} {c_sh}, 0").unwrap();
                            writeln!(ctx.ir, "  {nf} = icmp slt i{w} {res}, 0").unwrap();
                            writeln!(ctx.ir, "  {zf} = icmp eq i{w} {res}, 0").unwrap();
                            writeln!(ctx.ir, "  {x1} = xor i{w} {at}, {res}").unwrap();
                            writeln!(ctx.ir, "  {x2} = xor i{w} {bt}, {res}").unwrap();
                            writeln!(ctx.ir, "  {xa} = and i{w} {x1}, {x2}").unwrap();
                            writeln!(ctx.ir, "  {of} = icmp slt i{w} {xa}, 0").unwrap();
                            let packed = ctx.emit_nzcv_pack(&nf, &zf, &cf, &of);
                            ctx.store_nzcv(&packed, None);
                        }
                    }

                    Opcode::Sbb | Opcode::SbbWithFlags | Opcode::SbbNzcv | Opcode::NarrowSbb => {
                        // ARM64 SBCS: a + ~b + C (where C = !x86_CF)
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = if op == Opcode::SbbNzcv { ctx.val_bits(ops[0]) } else { res_bits };
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let wide = if w <= 32 { "i64" } else { "i128" };
                        let cur = ctx.next_tmp();
                        let csh = ctx.next_tmp();
                        let cb = ctx.next_tmp();
                        let nb = ctx.next_tmp();
                        let aw = ctx.next_tmp();
                        let nbw = ctx.next_tmp();
                        let cw = ctx.next_tmp();
                        let s1 = ctx.next_tmp();
                        let s2 = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cur} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {csh} = lshr i64 {cur}, 29").unwrap();
                        writeln!(ctx.ir, "  {cb} = and i64 {csh}, 1").unwrap();
                        writeln!(ctx.ir, "  {nb} = xor i{w} {bt}, -1").unwrap();
                        writeln!(ctx.ir, "  {aw} = zext i{w} {at} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {nbw} = zext i{w} {nb} to {wide}").unwrap();
                        if wide == "i64" {
                            writeln!(ctx.ir, "  {cw} = add i64 {cb}, 0").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {cw} = zext i64 {cb} to i128").unwrap();
                        }
                        writeln!(ctx.ir, "  {s1} = add {wide} {aw}, {nbw}").unwrap();
                        writeln!(ctx.ir, "  {s2} = add {wide} {s1}, {cw}").unwrap();
                        writeln!(ctx.ir, "  {res} = trunc {wide} {s2} to i{w}").unwrap();
                        if op != Opcode::SbbNzcv {
                            let r64 = ctx.zext_from(&res, w);
                            ctx.store_res(iid, 0, &r64);
                        }
                        if matches!(op, Opcode::SbbWithFlags | Opcode::SbbNzcv | Opcode::NarrowSbb) {
                            let c_sh = ctx.next_tmp();
                            let cf = ctx.next_tmp();
                            let nf = ctx.next_tmp();
                            let zf = ctx.next_tmp();
                            let x1 = ctx.next_tmp();
                            let x2 = ctx.next_tmp();
                            let xa = ctx.next_tmp();
                            let of = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_sh} = lshr {wide} {s2}, {w}").unwrap();
                            writeln!(ctx.ir, "  {cf} = icmp ne {wide} {c_sh}, 0").unwrap();
                            writeln!(ctx.ir, "  {nf} = icmp slt i{w} {res}, 0").unwrap();
                            writeln!(ctx.ir, "  {zf} = icmp eq i{w} {res}, 0").unwrap();
                            writeln!(ctx.ir, "  {x1} = xor i{w} {at}, {res}").unwrap();
                            writeln!(ctx.ir, "  {x2} = xor i{w} {nb}, {res}").unwrap();
                            writeln!(ctx.ir, "  {xa} = and i{w} {x1}, {x2}").unwrap();
                            writeln!(ctx.ir, "  {of} = icmp slt i{w} {xa}, 0").unwrap();
                            let packed = ctx.emit_nzcv_pack(&nf, &zf, &cf, &of);
                            ctx.store_nzcv(&packed, None);
                        }
                    }

                    Opcode::CarryInvert => {
                        let cur = ctx.next_tmp();
                        let inv = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cur} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {inv} = xor i64 {cur}, 536870912").unwrap();
                        ctx.store_nzcv(&inv, None);
                    }

                    Opcode::LoadNzcv => {
                        let t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {t} = load i64, ptr %nzcv, align 8").unwrap();
                        ctx.store_res(iid, 0, &t);
                    }

                    Opcode::StoreNzcv => {
                        let f = ctx.load_val(ops[0]);
                        ctx.store_nzcv(&f, None);
                    }

                    Opcode::LoadPf => {
                        let t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {t} = load i64, ptr %pf, align 8").unwrap();
                        ctx.store_res(iid, 0, &t);
                    }

                    Opcode::StorePf => {
                        let v = ctx.load_val(ops[0]);
                        writeln!(ctx.ir, "  store i64 {v}, ptr %pf, align 8").unwrap();
                    }

                    Opcode::LoadAf => {
                        let t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {t} = load i64, ptr %af, align 8").unwrap();
                        ctx.store_res(iid, 0, &t);
                    }

                    Opcode::StoreAf => {
                        let v = ctx.load_val(ops[0]);
                        writeln!(ctx.ir, "  store i64 {v}, ptr %af, align 8").unwrap();
                    }

                    Opcode::Parity => {
                        // Parity of low 8 bits (1 if even number of 1s, inverted if ParityControl::Odd)
                        let raw = ctx.load_val(ops[0]);
                        let b8 = ctx.trunc_to(&raw, 8);
                        let pop = ctx.next_tmp();
                        let low1 = ctx.next_tmp();
                        let is_even = ctx.next_tmp();
                        writeln!(ctx.ir, "  {pop} = call i8 @llvm.ctpop.i8(i8 {b8})").unwrap();
                        writeln!(ctx.ir, "  {low1} = and i8 {pop}, 1").unwrap();
                        let want_even = ParityControl::decode(aux).map(|p| p.invert()).unwrap_or(true);
                        let pred = if want_even { "eq" } else { "ne" };
                        writeln!(ctx.ir, "  {is_even} = icmp {pred} i8 {low1}, 0").unwrap();
                        let r64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {r64} = zext i1 {is_even} to i64").unwrap();
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::WriteRflags => {
                        let mask = FlagMask::decode(aux).unwrap_or(FlagMask::NONE);
                        let val = ctx.load_val(ops[0]);
                        let cond = if ops.len() >= 2 {
                            ctx.load_val(ops[1])
                        } else {
                            let one = ctx.next_tmp();
                            writeln!(ctx.ir, "  {one} = add i64 0, 1").unwrap();
                            one
                        };
                        let do_wr = ctx.next_tmp();
                        writeln!(ctx.ir, "  {do_wr} = icmp ne i64 {cond}, 0").unwrap();
                        let mut cur = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cur} = load i64, ptr %nzcv, align 8").unwrap();
                        // (FlagMask, x86 RFLAGS bit, NZCV bit, invert_for_arm64_c)
                        let fields = [
                            (FlagMask::SF, 7u32, 31u32, false),
                            (FlagMask::ZF, 6u32, 30u32, false),
                            (FlagMask::CF, 0u32, 29u32, true),
                            (FlagMask::OF, 11u32, 28u32, false),
                        ];
                        for (fm, rbit, nbit, inv) in fields {
                            if !mask.intersect(fm).is_empty() {
                                let sh = ctx.next_tmp();
                                let bit = ctx.next_tmp();
                                let bval = if inv {
                                    let x = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {sh} = lshr i64 {val}, {rbit}").unwrap();
                                    writeln!(ctx.ir, "  {bit} = and i64 {sh}, 1").unwrap();
                                    writeln!(ctx.ir, "  {x} = xor i64 {bit}, 1").unwrap();
                                    x
                                } else {
                                    writeln!(ctx.ir, "  {sh} = lshr i64 {val}, {rbit}").unwrap();
                                    writeln!(ctx.ir, "  {bit} = and i64 {sh}, 1").unwrap();
                                    bit
                                };
                                let pos = ctx.next_tmp();
                                let clr = ctx.next_tmp();
                                let ins = ctx.next_tmp();
                                let sel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {pos} = shl i64 {bval}, {nbit}").unwrap();
                                writeln!(ctx.ir, "  {clr} = and i64 {cur}, {}", !(1u64 << nbit)).unwrap();
                                writeln!(ctx.ir, "  {ins} = or i64 {clr}, {pos}").unwrap();
                                writeln!(ctx.ir, "  {sel} = select i1 {do_wr}, i64 {ins}, i64 {cur}").unwrap();
                                cur = sel;
                            }
                        }
                        ctx.store_nzcv(&cur, None);
                        if !mask.intersect(FlagMask::PF).is_empty() {
                            // PF in RFLAGS is bit 2 (1 = even parity -> value 0 has even parity, value 1 has odd parity)
                            let sh = ctx.next_tmp();
                            let bit = ctx.next_tmp();
                            let raw_pf = ctx.next_tmp();
                            let old_pf = ctx.next_tmp();
                            let sel_pf = ctx.next_tmp();
                            writeln!(ctx.ir, "  {sh} = lshr i64 {val}, 2").unwrap();
                            writeln!(ctx.ir, "  {bit} = and i64 {sh}, 1").unwrap();
                            writeln!(ctx.ir, "  {raw_pf} = xor i64 {bit}, 1").unwrap();
                            writeln!(ctx.ir, "  {old_pf} = load i64, ptr %pf, align 8").unwrap();
                            writeln!(ctx.ir, "  {sel_pf} = select i1 {do_wr}, i64 {raw_pf}, i64 {old_pf}").unwrap();
                            writeln!(ctx.ir, "  store i64 {sel_pf}, ptr %pf, align 8").unwrap();
                        }
                        if !mask.intersect(FlagMask::AF).is_empty() {
                            let bit = ctx.next_tmp();
                            let old_af = ctx.next_tmp();
                            let sel_af = ctx.next_tmp();
                            writeln!(ctx.ir, "  {bit} = and i64 {val}, 16").unwrap();
                            writeln!(ctx.ir, "  {old_af} = load i64, ptr %af, align 8").unwrap();
                            writeln!(ctx.ir, "  {sel_af} = select i1 {do_wr}, i64 {bit}, i64 {old_af}").unwrap();
                            writeln!(ctx.ir, "  store i64 {sel_af}, ptr %af, align 8").unwrap();
                        }
                    }

                    Opcode::SignedMulRflags => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let smul = ctx.next_tmp();
                        let ov = ctx.next_tmp();
                        let rfl = ctx.next_tmp();
                        writeln!(ctx.ir, "  {smul} = call {{i{w}, i1}} @llvm.smul.with.overflow.i{w}(i{w} {at}, i{w} {bt})").unwrap();
                        writeln!(ctx.ir, "  {ov} = extractvalue {{i{w}, i1}} {smul}, 1").unwrap();
                        writeln!(ctx.ir, "  {rfl} = select i1 {ov}, i64 2049, i64 0").unwrap();
                        ctx.store_res(iid, 0, &rfl);
                    }

                    Opcode::ShiftFlags => {
                        let ctrl = ShiftFlagsControl::decode(aux)
                            .ok_or_else(|| format!("bad ShiftFlagsControl {aux:#x}"))?;
                        let res_v = ctx.load_val(ops[0]);
                        let inp_v = ctx.load_val(ops[1]);
                        let cnt_v = ctx.load_val(ops[2]);
                        let prev_pf = ctx.load_val(ops[3]);
                        let w = ctx.val_bits(ops[0]);
                        let res = ctx.trunc_to(&res_v, w);
                        let inp = ctx.trunc_to(&inp_v, w);
                        let cnt_raw = ctx.trunc_to(&cnt_v, w);
                        let cmask = if w == 64 { 63u64 } else { 31u64 };
                        let cnt = ctx.next_tmp();
                        let nz = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cnt} = and i{w} {cnt_raw}, {cmask}").unwrap();
                        writeln!(ctx.ir, "  {nz} = icmp ne i{w} {cnt}, 0").unwrap();

                        let new_n = ctx.next_tmp();
                        let new_z = ctx.next_tmp();
                        writeln!(ctx.ir, "  {new_n} = icmp slt i{w} {res}, 0").unwrap();
                        writeln!(ctx.ir, "  {new_z} = icmp eq i{w} {res}, 0").unwrap();

                        let c_bit = match ctrl.shift() {
                            ShiftType::Lsl => {
                                let sh = ctx.next_tmp();
                                let v = ctx.next_tmp();
                                let b = ctx.next_tmp();
                                writeln!(ctx.ir, "  {sh} = sub i{w} {w}, {cnt}").unwrap();
                                writeln!(ctx.ir, "  {v} = lshr i{w} {inp}, {sh}").unwrap();
                                writeln!(ctx.ir, "  {b} = trunc i{w} {v} to i1").unwrap();
                                b
                            }
                            ShiftType::Lsr | ShiftType::Asr => {
                                let sh = ctx.next_tmp();
                                let v = ctx.next_tmp();
                                let b = ctx.next_tmp();
                                writeln!(ctx.ir, "  {sh} = sub i{w} {cnt}, 1").unwrap();
                                writeln!(ctx.ir, "  {v} = lshr i{w} {inp}, {sh}").unwrap();
                                writeln!(ctx.ir, "  {b} = trunc i{w} {v} to i1").unwrap();
                                b
                            }
                            _ => "false".into(),
                        };
                        let new_c = if ctrl.inverted_carry() {
                            let inv = ctx.next_tmp();
                            writeln!(ctx.ir, "  {inv} = xor i1 {c_bit}, true").unwrap();
                            inv
                        } else {
                            c_bit.clone()
                        };
                        let new_v = match ctrl.shift() {
                            ShiftType::Lsl => {
                                let x = ctx.next_tmp();
                                writeln!(ctx.ir, "  {x} = xor i1 {new_n}, {c_bit}").unwrap();
                                x
                            }
                            ShiftType::Lsr => {
                                let x = ctx.next_tmp();
                                writeln!(ctx.ir, "  {x} = icmp slt i{w} {inp}, 0").unwrap();
                                x
                            }
                            _ => "false".into(),
                        };
                        let new_packed = ctx.emit_nzcv_pack(&new_n, &new_z, &new_c, &new_v);
                        let old_packed = ctx.next_tmp();
                        let sel_packed = ctx.next_tmp();
                        writeln!(ctx.ir, "  {old_packed} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {sel_packed} = select i1 {nz}, i64 {new_packed}, i64 {old_packed}").unwrap();
                        ctx.store_nzcv(&sel_packed, None);

                        let out_pf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out_pf} = select i1 {nz}, i64 {res_v}, i64 {prev_pf}").unwrap();
                        ctx.store_res(iid, 0, &out_pf);
                    }

                    Opcode::RotateFlags => {
                        let dir = RotateDirection::decode(aux)
                            .ok_or_else(|| format!("bad RotateDirection {aux:#x}"))?;
                        let res_v = ctx.load_val(ops[0]);
                        let cnt_v = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[0]);
                        let res = ctx.trunc_to(&res_v, w);
                        let cmask = if w == 64 { 63u64 } else { 31u64 };
                        let cnt = ctx.next_tmp();
                        let nz = ctx.next_tmp();
                        writeln!(ctx.ir, "  {cnt} = and i64 {cnt_v}, {cmask}").unwrap();
                        writeln!(ctx.ir, "  {nz} = icmp ne i64 {cnt}, 0").unwrap();
                        // ROL: CF = LSB(res), OF = MSB(res) ^ CF
                        // ROR: CF = MSB(res), OF = MSB(res) ^ bit(w-2)(res)
                        let msb_sh = ctx.next_tmp();
                        let msb = ctx.next_tmp();
                        writeln!(ctx.ir, "  {msb_sh} = lshr i{w} {res}, {}", w - 1).unwrap();
                        writeln!(ctx.ir, "  {msb} = trunc i{w} {msb_sh} to i1").unwrap();
                        let (cf_x86, of_x86) = match dir {
                            RotateDirection::Left => {
                                let lsb = ctx.next_tmp();
                                let ov = ctx.next_tmp();
                                writeln!(ctx.ir, "  {lsb} = trunc i{w} {res} to i1").unwrap();
                                writeln!(ctx.ir, "  {ov} = xor i1 {msb}, {lsb}").unwrap();
                                (lsb, ov)
                            }
                            RotateDirection::Right => {
                                let b2_sh = ctx.next_tmp();
                                let b2 = ctx.next_tmp();
                                let ov = ctx.next_tmp();
                                writeln!(ctx.ir, "  {b2_sh} = lshr i{w} {res}, {}", w - 2).unwrap();
                                writeln!(ctx.ir, "  {b2} = trunc i{w} {b2_sh} to i1").unwrap();
                                writeln!(ctx.ir, "  {ov} = xor i1 {msb}, {b2}").unwrap();
                                (msb, ov)
                            }
                        };
                        // Live NZCV stores inverted carry C = !CF_x86
                        let c_inv = ctx.next_tmp();
                        let c64 = ctx.next_tmp();
                        let v64 = ctx.next_tmp();
                        let cs = ctx.next_tmp();
                        let vs = ctx.next_tmp();
                        let cv = ctx.next_tmp();
                        let old = ctx.next_tmp();
                        let keep = ctx.next_tmp();
                        let upd = ctx.next_tmp();
                        let sel = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c_inv} = xor i1 {cf_x86}, true").unwrap();
                        writeln!(ctx.ir, "  {c64} = zext i1 {c_inv} to i64").unwrap();
                        writeln!(ctx.ir, "  {v64} = zext i1 {of_x86} to i64").unwrap();
                        writeln!(ctx.ir, "  {cs} = shl i64 {c64}, 29").unwrap();
                        writeln!(ctx.ir, "  {vs} = shl i64 {v64}, 28").unwrap();
                        writeln!(ctx.ir, "  {cv} = or i64 {cs}, {vs}").unwrap();
                        writeln!(ctx.ir, "  {old} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {keep} = and i64 {old}, {}", !(3u64 << 28)).unwrap();
                        writeln!(ctx.ir, "  {upd} = or i64 {keep}, {cv}").unwrap();
                        writeln!(ctx.ir, "  {sel} = select i1 {nz}, i64 {upd}, i64 {old}").unwrap();
                        ctx.store_nzcv(&sel, None);
                    }

                    Opcode::SetSmallNzv => {
                        // Sets N, Z from value of width IntegerSize, clears V, preserves C!
                        let v = ctx.load_val(ops[0]);
                        let w = IntegerSize::decode(aux).map(crate::ctx::int_size_bits).unwrap_or(8);
                        let vt = ctx.trunc_to(&v, w);
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {nf} = icmp slt i{w} {vt}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq i{w} {vt}, 0").unwrap();
                        let old = ctx.next_tmp();
                        let cb = ctx.next_tmp();
                        let c1 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {old} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {cb} = lshr i64 {old}, 29").unwrap();
                        writeln!(ctx.ir, "  {c1} = trunc i64 {cb} to i1").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, &c1, "false");
                        ctx.store_nzcv(&packed, None);
                    }

                    Opcode::RmifNzcv => {
                        let ctrl = RmifControl::decode(aux);
                        let (rot, mask4) = match ctrl {
                            Some(c) => (c.rotate() as u64, c.mask() as u64),
                            None => (aux & 0x3f, (aux >> 8) & 0xf),
                        };
                        let val = ctx.load_val(ops[0]);
                        let rotated = if rot == 0 {
                            val
                        } else {
                            let r1 = ctx.next_tmp();
                            let r2 = ctx.next_tmp();
                            let ro = ctx.next_tmp();
                            writeln!(ctx.ir, "  {r1} = lshr i64 {val}, {rot}").unwrap();
                            writeln!(ctx.ir, "  {r2} = shl i64 {val}, {}", 64 - rot).unwrap();
                            writeln!(ctx.ir, "  {ro} = or i64 {r1}, {r2}").unwrap();
                            ro
                        };
                        let bits4 = ctx.next_tmp();
                        let shifted = ctx.next_tmp();
                        let old_f = ctx.next_tmp();
                        let mask64: u64 = mask4 << 28;
                        let keep = ctx.next_tmp();
                        let upd = ctx.next_tmp();
                        let merged = ctx.next_tmp();
                        writeln!(ctx.ir, "  {bits4} = and i64 {rotated}, 15").unwrap();
                        writeln!(ctx.ir, "  {shifted} = shl i64 {bits4}, 28").unwrap();
                        writeln!(ctx.ir, "  {old_f} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {keep} = and i64 {old_f}, {}", !mask64).unwrap();
                        writeln!(ctx.ir, "  {upd} = and i64 {shifted}, {mask64}").unwrap();
                        writeln!(ctx.ir, "  {merged} = or i64 {keep}, {upd}").unwrap();
                        ctx.store_nzcv(&merged, None);
                    }

                    Opcode::NzcvSelect => {
                        let cc = NzcvCondition::decode(aux)
                            .ok_or_else(|| format!("bad NzcvCondition {aux:#x}"))?;
                        let c1 = ctx.eval_nzcv_cond(cc);
                        let r64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {r64} = zext i1 {c1} to i64").unwrap();
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::SelectNzcv => {
                        let cc = NzcvCondition::decode(aux)
                            .ok_or_else(|| format!("bad NzcvCondition {aux:#x}"))?;
                        let taken = ctx.load_val(ops[0]);
                        let skipped = ctx.load_val(ops[1]);
                        let c1 = ctx.eval_nzcv_cond(cc);
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {r} = select i1 {c1}, i64 {taken}, i64 {skipped}").unwrap();
                        let r_norm = if res_bits < 64 { let t = ctx.trunc_to(&r, res_bits); ctx.zext_from(&t, res_bits) } else { r };
                        ctx.store_res(iid, 0, &r_norm);
                    }

                    Opcode::ConditionalIncrement => {
                        let cc = NzcvCondition::decode(aux)
                            .ok_or_else(|| format!("bad NzcvCondition {aux:#x}"))?;
                        let inp = ctx.load_val(ops[0]);
                        let zero = ctx.load_val(ops[1]);
                        let c1 = ctx.eval_nzcv_cond(cc);
                        let inc = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {inc} = add i64 {zero}, 1").unwrap();
                        writeln!(ctx.ir, "  {r} = select i1 {c1}, i64 {inp}, i64 {inc}").unwrap();
                        ctx.store_res(iid, 0, &r);
                    }

                    Opcode::Icmp => {
                        let ctrl = NzcvControl::decode(aux)
                            .ok_or_else(|| format!("bad NzcvControl {aux:#x}"))?;
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let c = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c} = icmp {} i{w} {at}, {bt}", crate::ctx::icmp_pred(ctrl.condition())).unwrap();
                        writeln!(ctx.ir, "  {r} = zext i1 {c} to i64").unwrap();
                        ctx.store_res(iid, 0, &r);
                    }

                    Opcode::Select | Opcode::SelectBool => {
                        let cond = ctx.load_val(ops[0]);
                        let taken = ctx.load_val(ops[1]);
                        let skipped = ctx.load_val(ops[2]);
                        let c = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c} = icmp ne i64 {cond}, 0").unwrap();
                        writeln!(ctx.ir, "  {r} = select i1 {c}, i64 {taken}, i64 {skipped}").unwrap();
                        let r_norm = if res_bits < 64 { let t = ctx.trunc_to(&r, res_bits); ctx.zext_from(&t, res_bits) } else { r };
                        ctx.store_res(iid, 0, &r_norm);
                    }

                    Opcode::SelectCmp => {
                        let ctrl = NzcvControl::decode(aux)
                            .ok_or_else(|| format!("bad NzcvControl {aux:#x}"))?;
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let taken = ctx.load_val(ops[2]);
                        let skipped = ctx.load_val(ops[3]);
                        let w = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let c = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c} = icmp {} i{w} {at}, {bt}", crate::ctx::icmp_pred(ctrl.condition())).unwrap();
                        writeln!(ctx.ir, "  {r} = select i1 {c}, i64 {taken}, i64 {skipped}").unwrap();
                        let r_norm = if res_bits < 64 { let t = ctx.trunc_to(&r, res_bits); ctx.zext_from(&t, res_bits) } else { r };
                        ctx.store_res(iid, 0, &r_norm);
                    }

                    Opcode::SelectTest => {
                        let ctrl = NzcvControl::decode(aux)
                            .ok_or_else(|| format!("bad NzcvControl {aux:#x}"))?;
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let taken = ctx.load_val(ops[2]);
                        let skipped = ctx.load_val(ops[3]);
                        let w = ctx.val_bits(ops[0]);
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let prod = ctx.next_tmp();
                        let c = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        writeln!(ctx.ir, "  {prod} = and i{w} {at}, {bt}").unwrap();
                        writeln!(ctx.ir, "  {c} = icmp {} i{w} {prod}, 0", crate::ctx::icmp_pred(ctrl.condition())).unwrap();
                        writeln!(ctx.ir, "  {r} = select i1 {c}, i64 {taken}, i64 {skipped}").unwrap();
                        let r_norm = if res_bits < 64 { let t = ctx.trunc_to(&r, res_bits); ctx.zext_from(&t, res_bits) } else { r };
                        ctx.store_res(iid, 0, &r_norm);
                    }

                    Opcode::UnsignedMulWide | Opcode::SignedMulWide => {
                        let a = ctx.load_val(ops[0]);
                        let b = ctx.load_val(ops[1]);
                        let w = res_bits;
                        let wide = if w <= 32 { "i64" } else { "i128" };
                        let ext = if op == Opcode::SignedMulWide { "sext" } else { "zext" };
                        let at = ctx.trunc_to(&a, w);
                        let bt = ctx.trunc_to(&b, w);
                        let aw = ctx.next_tmp();
                        let bw = ctx.next_tmp();
                        let prod = ctx.next_tmp();
                        let lo = ctx.next_tmp();
                        let hi_sh = ctx.next_tmp();
                        let hi = ctx.next_tmp();
                        writeln!(ctx.ir, "  {aw} = {ext} i{w} {at} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {bw} = {ext} i{w} {bt} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {prod} = mul {wide} {aw}, {bw}").unwrap();
                        writeln!(ctx.ir, "  {lo} = trunc {wide} {prod} to i{w}").unwrap();
                        writeln!(ctx.ir, "  {hi_sh} = lshr {wide} {prod}, {w}").unwrap();
                        writeln!(ctx.ir, "  {hi} = trunc {wide} {hi_sh} to i{w}").unwrap();
                        let lo64 = ctx.zext_from(&lo, w);
                        let hi64 = ctx.zext_from(&hi, w);
                        ctx.store_res(iid, 0, &lo64);
                        ctx.store_res(iid, 1, &hi64);
                    }

                    Opcode::UnsignedDivide | Opcode::SignedDivide => {
                        // AArch64 UDIV/SDIV never trap on divisor==0 or INT_MIN/-1;
                        // x86-lifter emits the divide BEFORE the #DE fault check.
                        // Guard LLVM udiv/sdiv against UB so LLVM never DCEs the fault check.
                        let num = ctx.load_val(ops[0]);
                        let dv = ctx.load_val(ops[1]);
                        let w = res_bits;
                        let nt = ctx.trunc_to(&num, w);
                        let dt = ctx.trunc_to(&dv, w);
                        let is_z = ctx.next_tmp();
                        writeln!(ctx.ir, "  {is_z} = icmp eq i{w} {dt}, 0").unwrap();
                        let (q, r) = if op == Opcode::UnsignedDivide {
                            let safe_dt = ctx.next_tmp();
                            let q_raw = ctx.next_tmp();
                            let r_raw = ctx.next_tmp();
                            let q_sel = ctx.next_tmp();
                            let r_sel = ctx.next_tmp();
                            writeln!(ctx.ir, "  {safe_dt} = select i1 {is_z}, i{w} 1, i{w} {dt}").unwrap();
                            writeln!(ctx.ir, "  {q_raw} = udiv i{w} {nt}, {safe_dt}").unwrap();
                            writeln!(ctx.ir, "  {r_raw} = urem i{w} {nt}, {safe_dt}").unwrap();
                            writeln!(ctx.ir, "  {q_sel} = select i1 {is_z}, i{w} 0, i{w} {q_raw}").unwrap();
                            writeln!(ctx.ir, "  {r_sel} = select i1 {is_z}, i{w} {nt}, i{w} {r_raw}").unwrap();
                            (q_sel, r_sel)
                        } else {
                            let int_min: i64 = match w {
                                8 => i8::MIN as i64,
                                16 => i16::MIN as i64,
                                32 => i32::MIN as i64,
                                _ => i64::MIN,
                            };
                            let is_min = ctx.next_tmp();
                            let is_neg1 = ctx.next_tmp();
                            let is_ovf = ctx.next_tmp();
                            let is_bad = ctx.next_tmp();
                            let safe_dt = ctx.next_tmp();
                            let q_raw = ctx.next_tmp();
                            let r_raw = ctx.next_tmp();
                            let q_no_ovf = ctx.next_tmp();
                            let q_sel = ctx.next_tmp();
                            let r_no_ovf = ctx.next_tmp();
                            let r_sel = ctx.next_tmp();
                            writeln!(ctx.ir, "  {is_min} = icmp eq i{w} {nt}, {int_min}").unwrap();
                            writeln!(ctx.ir, "  {is_neg1} = icmp eq i{w} {dt}, -1").unwrap();
                            writeln!(ctx.ir, "  {is_ovf} = and i1 {is_min}, {is_neg1}").unwrap();
                            writeln!(ctx.ir, "  {is_bad} = or i1 {is_z}, {is_ovf}").unwrap();
                            writeln!(ctx.ir, "  {safe_dt} = select i1 {is_bad}, i{w} 1, i{w} {dt}").unwrap();
                            writeln!(ctx.ir, "  {q_raw} = sdiv i{w} {nt}, {safe_dt}").unwrap();
                            writeln!(ctx.ir, "  {r_raw} = srem i{w} {nt}, {safe_dt}").unwrap();
                            writeln!(ctx.ir, "  {q_no_ovf} = select i1 {is_ovf}, i{w} {int_min}, i{w} {q_raw}").unwrap();
                            writeln!(ctx.ir, "  {q_sel} = select i1 {is_z}, i{w} 0, i{w} {q_no_ovf}").unwrap();
                            writeln!(ctx.ir, "  {r_no_ovf} = select i1 {is_ovf}, i{w} 0, i{w} {r_raw}").unwrap();
                            writeln!(ctx.ir, "  {r_sel} = select i1 {is_z}, i{w} {nt}, i{w} {r_no_ovf}").unwrap();
                            (q_sel, r_sel)
                        };
                        let q64 = ctx.zext_from(&q, w);
                        let r64 = ctx.zext_from(&r, w);
                        ctx.store_res(iid, 0, &q64);
                        ctx.store_res(iid, 1, &r64);
                    }

                    Opcode::UnsignedDivideWide => {
                        let lo = ctx.load_val(ops[0]);
                        let hi = ctx.load_val(ops[1]);
                        let dv = ctx.load_val(ops[2]);
                        let w = res_bits;
                        let wide = if w <= 32 { "i64" } else { "i128" };
                        let lot = ctx.trunc_to(&lo, w);
                        let hit = ctx.trunc_to(&hi, w);
                        let dvt = ctx.trunc_to(&dv, w);
                        let is_z = ctx.next_tmp();
                        let is_ovf = ctx.next_tmp();
                        let fault = ctx.next_tmp();
                        let fault64 = ctx.next_tmp();
                        let lo_w = ctx.next_tmp();
                        let hi_w = ctx.next_tmp();
                        let hi_sh = ctx.next_tmp();
                        let num = ctx.next_tmp();
                        let dv_w = ctx.next_tmp();
                        let safe_dv = ctx.next_tmp();
                        let q_w = ctx.next_tmp();
                        let r_w = ctx.next_tmp();
                        let q = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        // Unsigned wide division faults (#DE) iff divisor == 0 or hi >= divisor.
                        writeln!(ctx.ir, "  {is_z} = icmp eq i{w} {dvt}, 0").unwrap();
                        writeln!(ctx.ir, "  {is_ovf} = icmp uge i{w} {hit}, {dvt}").unwrap();
                        writeln!(ctx.ir, "  {fault} = or i1 {is_z}, {is_ovf}").unwrap();
                        writeln!(ctx.ir, "  {fault64} = zext i1 {fault} to i64").unwrap();
                        writeln!(ctx.ir, "  {lo_w} = zext i{w} {lot} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {hi_w} = zext i{w} {hit} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {hi_sh} = shl {wide} {hi_w}, {w}").unwrap();
                        writeln!(ctx.ir, "  {num} = or {wide} {hi_sh}, {lo_w}").unwrap();
                        writeln!(ctx.ir, "  {dv_w} = zext i{w} {dvt} to {wide}").unwrap();
                        writeln!(ctx.ir, "  {safe_dv} = select i1 {fault}, {wide} 1, {wide} {dv_w}").unwrap();
                        writeln!(ctx.ir, "  {q_w} = udiv {wide} {num}, {safe_dv}").unwrap();
                        writeln!(ctx.ir, "  {r_w} = urem {wide} {num}, {safe_dv}").unwrap();
                        writeln!(ctx.ir, "  {q} = trunc {wide} {q_w} to i{w}").unwrap();
                        writeln!(ctx.ir, "  {r} = trunc {wide} {r_w} to i{w}").unwrap();
                        let q64 = ctx.zext_from(&q, w);
                        let r64 = ctx.zext_from(&r, w);
                        let q_out = ctx.next_tmp();
                        let r_out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {q_out} = select i1 {fault}, i64 {lo}, i64 {q64}").unwrap();
                        writeln!(ctx.ir, "  {r_out} = select i1 {fault}, i64 {hi}, i64 {r64}").unwrap();
                        ctx.store_res(iid, 0, &q_out);
                        ctx.store_res(iid, 1, &r_out);
                        ctx.store_res(iid, 2, &fault64);
                    }


        _ => return Ok(false),
    }
    Ok(true)
}
