use std::fmt::Write as _;

use aarch64_ir::{
    ElementSize, FpBinaryForm, FpBinaryKind, FpBinaryOp, FpCompareOp, FpMaskCompareOp, FpRelation,
    FpRoundingMode, FpSize, FpToIntOp, Opcode, ValueId, VectorBinaryKind, VectorBinaryOp,
    VectorBlendMask, VectorConstantKind, VectorExtractOffset, VectorHalf, VectorLane,
    VectorShiftKind, VectorShiftOp, VectorShuffle2Mask, VectorShuffleMask, VectorUnaryKind,
    VectorUnaryOp,
};

use crate::ctx::LlvmEmitCtx;

pub(crate) fn try_lower_vector(
    ctx: &mut LlvmEmitCtx<'_>,
    iid: aarch64_ir::InstId,
    op: Opcode,
    ops: &[ValueId],
    aux: u64,
    res_bits: u32,
) -> Result<bool, String> {
    match op {
                    Opcode::VectorZero => {
                        ctx.store_vec_res(iid, 0, "zeroinitializer");
                    }

                    Opcode::ScalarToVector => {
                        let el = ElementSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid ElementSize aux {aux:#x} for {op:?}"))?;
                        let w = match el {
                            ElementSize::I8 => 8,
                            ElementSize::I16 => 16,
                            ElementSize::I32 => 32,
                            ElementSize::I64 => 64,
                        };
                        let v = ctx.load_val(ops[0]);
                        let vt = ctx.trunc_to(&v, w);
                        let v64 = ctx.zext_from(&vt, w);
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {res} = insertelement <2 x i64> zeroinitializer, i64 {v64}, i32 0").unwrap();
                        ctx.store_vec_res(iid, 0, &res);
                    }

                    Opcode::VectorMoveScalar => {
                        let el = ElementSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid ElementSize aux {aux:#x} for {op:?}"))?;
                        let v = ctx.load_vec(ops[0]);
                        let lo = ctx.next_tmp();
                        writeln!(ctx.ir, "  {lo} = extractelement <2 x i64> {v}, i32 0").unwrap();
                        let masked = match el {
                            ElementSize::I8 => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = and i64 {lo}, 255").unwrap();
                                t
                            }
                            ElementSize::I16 => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = and i64 {lo}, 65535").unwrap();
                                t
                            }
                            ElementSize::I32 => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = and i64 {lo}, 4294967295").unwrap();
                                t
                            }
                            ElementSize::I64 => lo,
                        };
                        let res = ctx.next_tmp();
                        writeln!(ctx.ir, "  {res} = insertelement <2 x i64> zeroinitializer, i64 {masked}, i32 0").unwrap();
                        ctx.store_vec_res(iid, 0, &res);
                    }

                    Opcode::VectorBroadcast => {
                        let el = ElementSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid ElementSize aux {aux:#x} for {op:?}"))?;
                        let (n, w) = match el {
                            ElementSize::I8 => (16, 8),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let elem = if ctx.val_is_vec(ops[0]) {
                            let vv = ctx.load_vec(ops[0]);
                            let vc = ctx.next_tmp();
                            let e = ctx.next_tmp();
                            writeln!(ctx.ir, "  {vc} = bitcast <2 x i64> {vv} to <{n} x i{w}>").unwrap();
                            writeln!(ctx.ir, "  {e} = extractelement <{n} x i{w}> {vc}, i32 0").unwrap();
                            e
                        } else {
                            let sv = ctx.load_val(ops[0]);
                            ctx.trunc_to(&sv, w)
                        };
                        let ins = ctx.next_tmp();
                        let splat = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ins} = insertelement <{n} x i{w}> poison, i{w} {elem}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {splat} = shufflevector <{n} x i{w}> {ins}, <{n} x i{w}> poison, <{n} x i32> zeroinitializer").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {splat} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorExtractElement => {
                        let lane = VectorLane::decode(aux).ok_or_else(|| format!("bad VectorLane {aux:#x}"))?;
                        let (n, w) = match lane.element() {
                            ElementSize::I8 => (16, 8),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let idx = lane.index();
                        let vv = ctx.load_vec(ops[0]);
                        let vc = ctx.next_tmp();
                        let e = ctx.next_tmp();
                        writeln!(ctx.ir, "  {vc} = bitcast <2 x i64> {vv} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {e} = extractelement <{n} x i{w}> {vc}, i32 {idx}").unwrap();
                        let r64 = ctx.zext_from(&e, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::VectorInsertElement => {
                        let lane = VectorLane::decode(aux).ok_or_else(|| format!("bad VectorLane {aux:#x}"))?;
                        let (n, w) = match lane.element() {
                            ElementSize::I8 => (16, 8),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let idx = lane.index();
                        let base = ctx.load_vec(ops[0]);
                        let scalar = ctx.load_val(ops[1]);
                        let st = ctx.trunc_to(&scalar, w);
                        let bc = ctx.next_tmp();
                        let ins = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {base} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {ins} = insertelement <{n} x i{w}> {bc}, i{w} {st}, i32 {idx}").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {ins} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorExtract => {
                        let _extract_off = VectorExtractOffset::decode(aux)
                            .ok_or_else(|| format!("bad VectorExtractOffset {aux:#x}"))?;
                        let off = (aux & 0xf) as usize;
                        let lo = ctx.load_vec(ops[0]);
                        let hi = ctx.load_vec(ops[1]);
                        let lob = ctx.next_tmp();
                        let hib = ctx.next_tmp();
                        let shuf = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {lob} = bitcast <2 x i64> {lo} to <16 x i8>").unwrap();
                        writeln!(ctx.ir, "  {hib} = bitcast <2 x i64> {hi} to <16 x i8>").unwrap();
                        let mask: Vec<String> = (0..16).map(|i| format!("i32 {}", (off + i) & 31)).collect();
                        writeln!(ctx.ir, "  {shuf} = shufflevector <16 x i8> {lob}, <16 x i8> {hib}, <16 x i32> <{}>", mask.join(", ")).unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <16 x i8> {shuf} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorSelect => {
                        let m = ctx.load_vec(ops[0]);
                        let t = ctx.load_vec(ops[1]);
                        let f = ctx.load_vec(ops[2]);
                        let mt = ctx.next_tmp();
                        let nm = ctx.next_tmp();
                        let mf = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {mt} = and <2 x i64> {m}, {t}").unwrap();
                        writeln!(ctx.ir, "  {nm} = xor <2 x i64> {m}, <i64 -1, i64 -1>").unwrap();
                        writeln!(ctx.ir, "  {mf} = and <2 x i64> {nm}, {f}").unwrap();
                        writeln!(ctx.ir, "  {out} = or <2 x i64> {mt}, {mf}").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorBlend => {
                        let bm = VectorBlendMask::decode(aux).ok_or_else(|| format!("bad VectorBlendMask {aux:#x}"))?;
                        let (n, w) = match bm.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        let shuf = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to <{n} x i{w}>").unwrap();
                        let sel = bm.selector();
                        let mask: Vec<String> = (0..n)
                            .map(|i| format!("i32 {}", if (sel >> i) & 1 != 0 { n + i } else { i }))
                            .collect();
                        writeln!(ctx.ir, "  {shuf} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {shuf} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorShuffle => {
                        let sm = VectorShuffleMask::decode(aux).ok_or_else(|| format!("bad VectorShuffleMask {aux:#x}"))?;
                        let (n, w) = match sm.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let ac = ctx.next_tmp();
                        let shuf = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", sm.lane(i as u8).unwrap_or(0))).collect();
                        writeln!(ctx.ir, "  {shuf} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> poison, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {shuf} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorShuffle2 => {
                        let sm = VectorShuffle2Mask::decode(aux).ok_or_else(|| format!("bad VectorShuffle2Mask {aux:#x}"))?;
                        let (n, w) = match sm.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        let shuf = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to <{n} x i{w}>").unwrap();
                        let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", sm.lane(i as u8).unwrap_or(0))).collect();
                        writeln!(ctx.ir, "  {shuf} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {shuf} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorSignMask => {
                        let el = ElementSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid ElementSize aux {aux:#x} for {op:?}"))?;
                        let (n, w) = match el {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let ac = ctx.next_tmp();
                        let lt = ctx.next_tmp();
                        let bi = ctx.next_tmp();
                        let r64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {lt} = icmp slt <{n} x i{w}> {ac}, zeroinitializer").unwrap();
                        writeln!(ctx.ir, "  {bi} = bitcast <{n} x i1> {lt} to i{n}").unwrap();
                        writeln!(ctx.ir, "  {r64} = zext i{n} {bi} to i64").unwrap();
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::VectorShift => {
                        let sop = VectorShiftOp::decode(aux).ok_or_else(|| format!("bad VectorShiftOp {aux:#x}"))?;
                        let (n, w) = match sop.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let cnt = ctx.load_val(ops[1]);
                        let ac = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        let ge = ctx.next_tmp();
                        let cnt_clamped = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ge} = icmp uge i64 {cnt}, {w}").unwrap();
                        let max_sh = w - 1;
                        writeln!(ctx.ir, "  {cnt_clamped} = select i1 {ge}, i64 {max_sh}, i64 {cnt}").unwrap();
                        let cnt_t = ctx.trunc_to(&cnt_clamped, w);
                        let ins = ctx.next_tmp();
                        let splat = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ins} = insertelement <{n} x i{w}> poison, i{w} {cnt_t}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {splat} = shufflevector <{n} x i{w}> {ins}, <{n} x i{w}> poison, <{n} x i32> zeroinitializer").unwrap();
                        let sh = ctx.next_tmp();
                        let final_v = match sop.kind() {
                            VectorShiftKind::Left => {
                                writeln!(ctx.ir, "  {sh} = shl <{n} x i{w}> {ac}, {splat}").unwrap();
                                let sel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {sel} = select i1 {ge}, <{n} x i{w}> zeroinitializer, <{n} x i{w}> {sh}").unwrap();
                                sel
                            }
                            VectorShiftKind::Right => {
                                writeln!(ctx.ir, "  {sh} = lshr <{n} x i{w}> {ac}, {splat}").unwrap();
                                let sel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {sel} = select i1 {ge}, <{n} x i{w}> zeroinitializer, <{n} x i{w}> {sh}").unwrap();
                                sel
                            }
                            VectorShiftKind::RightSigned => {
                                writeln!(ctx.ir, "  {sh} = ashr <{n} x i{w}> {ac}, {splat}").unwrap();
                                sh
                            }
                        };
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {final_v} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorBinary => {
                        let bop = VectorBinaryOp::decode(aux).ok_or_else(|| format!("bad VectorBinaryOp {aux:#x}"))?;
                        let (n, w) = match bop.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to <{n} x i{w}>").unwrap();
                        let res = ctx.next_tmp();
                        match bop.kind() {
                            VectorBinaryKind::Add => writeln!(ctx.ir, "  {res} = add <{n} x i{w}> {ac}, {bc}").unwrap(),
                            VectorBinaryKind::Sub => writeln!(ctx.ir, "  {res} = sub <{n} x i{w}> {ac}, {bc}").unwrap(),
                            VectorBinaryKind::Mul => writeln!(ctx.ir, "  {res} = mul <{n} x i{w}> {ac}, {bc}").unwrap(),
                            VectorBinaryKind::SqAdd => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.sadd.sat.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::UqAdd => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.uadd.sat.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::SqSub => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.ssub.sat.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::UqSub => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.usub.sat.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::Smin => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.smin.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::Smax => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.smax.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::Umin => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.umin.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::Umax => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.umax.v{n}i{w}(<{n} x i{w}> {ac}, <{n} x i{w}> {bc})").unwrap(),
                            VectorBinaryKind::CmpEq => {
                                let c = ctx.next_tmp();
                                writeln!(ctx.ir, "  {c} = icmp eq <{n} x i{w}> {ac}, {bc}").unwrap();
                                writeln!(ctx.ir, "  {res} = sext <{n} x i1> {c} to <{n} x i{w}>").unwrap();
                            }
                            VectorBinaryKind::CmpGt => {
                                let c = ctx.next_tmp();
                                writeln!(ctx.ir, "  {c} = icmp sgt <{n} x i{w}> {ac}, {bc}").unwrap();
                                writeln!(ctx.ir, "  {res} = sext <{n} x i1> {c} to <{n} x i{w}>").unwrap();
                            }
                            VectorBinaryKind::Zip1 => {
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", if i % 2 == 0 { i / 2 } else { n + i / 2 })).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            VectorBinaryKind::Zip2 => {
                                let half = n / 2;
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", if i % 2 == 0 { half + i / 2 } else { n + half + i / 2 })).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            VectorBinaryKind::Unzip1 => {
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", i * 2)).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            VectorBinaryKind::Unzip2 => {
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", i * 2 + 1)).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            VectorBinaryKind::Transpose1 => {
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", if i % 2 == 0 { i } else { n + i - 1 })).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            VectorBinaryKind::Transpose2 => {
                                let mask: Vec<String> = (0..n).map(|i| format!("i32 {}", if i % 2 == 0 { i + 1 } else { n + i })).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> {bc}, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                            other => return Err(format!("unsupported VectorBinaryKind({other:?})")),
                        }
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {res} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorUnary => {
                        let uop = VectorUnaryOp::decode(aux).ok_or_else(|| format!("bad VectorUnaryOp {aux:#x}"))?;
                        let (n, w) = match uop.element() {
                            ElementSize::I8 => (16usize, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let ac = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to <{n} x i{w}>").unwrap();
                        let res = ctx.next_tmp();
                        match uop.kind() {
                            VectorUnaryKind::Abs => writeln!(ctx.ir, "  {res} = call <{n} x i{w}> @llvm.abs.v{n}i{w}(<{n} x i{w}> {ac}, i1 false)").unwrap(),
                            VectorUnaryKind::Neg => writeln!(ctx.ir, "  {res} = sub <{n} x i{w}> zeroinitializer, {ac}").unwrap(),
                            VectorUnaryKind::Reverse64 => {
                                let half = n / 2;
                                let mask: Vec<String> = (0..n).map(|i| {
                                    let grp = i / half;
                                    let pos = i % half;
                                    format!("i32 {}", grp * half + (half - 1 - pos))
                                }).collect();
                                writeln!(ctx.ir, "  {res} = shufflevector <{n} x i{w}> {ac}, <{n} x i{w}> poison, <{n} x i32> <{}>", mask.join(", ")).unwrap();
                            }
                        }
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {res} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpBinary => {
                        let fop = FpBinaryOp::decode(aux).ok_or_else(|| format!("bad FpBinaryOp {aux:#x}"))?;
                        let (vty, sty) = match fop.size() {
                            FpSize::F32 => ("<4 x float>", "float"),
                            FpSize::F64 => ("<2 x double>", "double"),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to {vty}").unwrap();
                        let res_v = match fop.form() {
                            FpBinaryForm::Packed => {
                                let r = ctx.next_tmp();
                                match fop.kind() {
                                    FpBinaryKind::Add => writeln!(ctx.ir, "  {r} = fadd {vty} {ac}, {bc}").unwrap(),
                                    FpBinaryKind::Sub => writeln!(ctx.ir, "  {r} = fsub {vty} {ac}, {bc}").unwrap(),
                                    FpBinaryKind::Mul => writeln!(ctx.ir, "  {r} = fmul {vty} {ac}, {bc}").unwrap(),
                                    FpBinaryKind::Div => writeln!(ctx.ir, "  {r} = fdiv {vty} {ac}, {bc}").unwrap(),
                                    FpBinaryKind::Min => {
                                        let c = ctx.next_tmp();
                                        let n = if fop.size() == FpSize::F32 { 4 } else { 2 };
                                        writeln!(ctx.ir, "  {c} = fcmp olt {vty} {ac}, {bc}").unwrap();
                                        writeln!(ctx.ir, "  {r} = select <{n} x i1> {c}, {vty} {ac}, {vty} {bc}").unwrap();
                                    }
                                    FpBinaryKind::Max => {
                                        let c = ctx.next_tmp();
                                        let n = if fop.size() == FpSize::F32 { 4 } else { 2 };
                                        writeln!(ctx.ir, "  {c} = fcmp ogt {vty} {ac}, {bc}").unwrap();
                                        writeln!(ctx.ir, "  {r} = select <{n} x i1> {c}, {vty} {ac}, {vty} {bc}").unwrap();
                                    }
                                }
                                r
                            }
                            FpBinaryForm::Scalar => {
                                let a0 = ctx.next_tmp();
                                let b0 = ctx.next_tmp();
                                let r0 = ctx.next_tmp();
                                let ins = ctx.next_tmp();
                                writeln!(ctx.ir, "  {a0} = extractelement {vty} {ac}, i32 0").unwrap();
                                writeln!(ctx.ir, "  {b0} = extractelement {vty} {bc}, i32 0").unwrap();
                                match fop.kind() {
                                    FpBinaryKind::Add => writeln!(ctx.ir, "  {r0} = fadd {sty} {a0}, {b0}").unwrap(),
                                    FpBinaryKind::Sub => writeln!(ctx.ir, "  {r0} = fsub {sty} {a0}, {b0}").unwrap(),
                                    FpBinaryKind::Mul => writeln!(ctx.ir, "  {r0} = fmul {sty} {a0}, {b0}").unwrap(),
                                    FpBinaryKind::Div => writeln!(ctx.ir, "  {r0} = fdiv {sty} {a0}, {b0}").unwrap(),
                                    FpBinaryKind::Min => {
                                        let c = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {c} = fcmp olt {sty} {a0}, {b0}").unwrap();
                                        writeln!(ctx.ir, "  {r0} = select i1 {c}, {sty} {a0}, {sty} {b0}").unwrap();
                                    }
                                    FpBinaryKind::Max => {
                                        let c = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {c} = fcmp ogt {sty} {a0}, {b0}").unwrap();
                                        writeln!(ctx.ir, "  {r0} = select i1 {c}, {sty} {a0}, {sty} {b0}").unwrap();
                                    }
                                }
                                writeln!(ctx.ir, "  {ins} = insertelement {vty} {ac}, {sty} {r0}, i32 0").unwrap();
                                ins
                            }
                        };
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out} = bitcast {vty} {res_v} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpSqrt => {
                        let fsz = FpSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid FpSize aux {aux:#x} for {op:?}"))?;
                        let (vty, intr) = match fsz {
                            FpSize::F32 => ("<4 x float>", "@llvm.sqrt.v4f32"),
                            FpSize::F64 => ("<2 x double>", "@llvm.sqrt.v2f64"),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let ac = ctx.next_tmp();
                        let r = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {r} = call {vty} {intr}({vty} {ac})").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast {vty} {r} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::ScalarFpSqrt => {
                        let fsz = FpSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid FpSize aux {aux:#x} for {op:?}"))?;
                        let (vty, sty, intr) = match fsz {
                            FpSize::F32 => ("<4 x float>", "float", "@llvm.sqrt.f32"),
                            FpSize::F64 => ("<2 x double>", "double", "@llvm.sqrt.f64"),
                        };
                        let merge = ctx.load_vec(ops[0]);
                        let inp = ctx.load_vec(ops[1]);
                        let mc = ctx.next_tmp();
                        let ic = ctx.next_tmp();
                        let i0 = ctx.next_tmp();
                        let r0 = ctx.next_tmp();
                        let ins = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {mc} = bitcast <2 x i64> {merge} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {i0} = extractelement {vty} {ic}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {r0} = call {sty} {intr}({sty} {i0})").unwrap();
                        writeln!(ctx.ir, "  {ins} = insertelement {vty} {mc}, {sty} {r0}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast {vty} {ins} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::FpCompare => {
                        let cop = FpCompareOp::decode(aux).ok_or_else(|| format!("bad FpCompareOp {aux:#x}"))?;
                        let (vty, sty) = match cop.size() {
                            FpSize::F32 => ("<4 x float>", "float"),
                            FpSize::F64 => ("<2 x double>", "double"),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        let a0 = ctx.next_tmp();
                        let b0 = ctx.next_tmp();
                        let is_unord = ctx.next_tmp();
                        let is_eq = ctx.next_tmp();
                        let is_lt = ctx.next_tmp();
                        // ARM64 FCMP NZCV: unord=0011, eq=0110, lt=1000, gt=0010
                        let n_flag = is_lt.clone();
                        let z_flag = is_eq.clone();
                        let c_flag = ctx.next_tmp();
                        let v_flag = is_unord.clone();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {a0} = extractelement {vty} {ac}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {b0} = extractelement {vty} {bc}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {is_unord} = fcmp uno {sty} {a0}, {b0}").unwrap();
                        writeln!(ctx.ir, "  {is_eq} = fcmp oeq {sty} {a0}, {b0}").unwrap();
                        writeln!(ctx.ir, "  {is_lt} = fcmp olt {sty} {a0}, {b0}").unwrap();
                        writeln!(ctx.ir, "  {c_flag} = xor i1 {is_lt}, true").unwrap();
                        let packed = ctx.emit_nzcv_pack(&n_flag, &z_flag, &c_flag, &v_flag);
                        ctx.store_nzcv(&packed, None);
                    }

                    Opcode::AxFlag => {
                        // ARMv8.5 AXFLAG: N=0, Z=Z|V, C=C&!V, V=0
                        let f = ctx.next_tmp();
                        let zb = ctx.next_tmp();
                        let z1 = ctx.next_tmp();
                        let cb = ctx.next_tmp();
                        let c1 = ctx.next_tmp();
                        let vb = ctx.next_tmp();
                        let v1 = ctx.next_tmp();
                        let nv = ctx.next_tmp();
                        let new_z = ctx.next_tmp();
                        let new_c = ctx.next_tmp();
                        writeln!(ctx.ir, "  {f} = load i64, ptr %nzcv, align 8").unwrap();
                        writeln!(ctx.ir, "  {zb} = lshr i64 {f}, 30").unwrap();
                        writeln!(ctx.ir, "  {z1} = trunc i64 {zb} to i1").unwrap();
                        writeln!(ctx.ir, "  {cb} = lshr i64 {f}, 29").unwrap();
                        writeln!(ctx.ir, "  {c1} = trunc i64 {cb} to i1").unwrap();
                        writeln!(ctx.ir, "  {vb} = lshr i64 {f}, 28").unwrap();
                        writeln!(ctx.ir, "  {v1} = trunc i64 {vb} to i1").unwrap();
                        writeln!(ctx.ir, "  {nv} = xor i1 {v1}, true").unwrap();
                        writeln!(ctx.ir, "  {new_z} = or i1 {z1}, {v1}").unwrap();
                        writeln!(ctx.ir, "  {new_c} = and i1 {c1}, {nv}").unwrap();
                        let packed = ctx.emit_nzcv_pack("false", &new_z, &new_c, "false");
                        ctx.store_nzcv(&packed, None);
                    }

                    Opcode::ScalarSignedToFp => {
                        let fsz = FpSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid FpSize aux {aux:#x} for {op:?}"))?;
                        let (vty, sty) = match fsz {
                            FpSize::F32 => ("<4 x float>", "float"),
                            FpSize::F64 => ("<2 x double>", "double"),
                        };
                        let merge = ctx.load_vec(ops[0]);
                        let inp = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[1]);
                        let it = ctx.trunc_to(&inp, w);
                        let fv = ctx.next_tmp();
                        let mc = ctx.next_tmp();
                        let ins = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {fv} = sitofp i{w} {it} to {sty}").unwrap();
                        writeln!(ctx.ir, "  {mc} = bitcast <2 x i64> {merge} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {ins} = insertelement {vty} {mc}, {sty} {fv}, i32 0").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast {vty} {ins} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::ScalarFpToSigned => {
                        let fop = FpToIntOp::decode(aux).ok_or_else(|| format!("bad FpToIntOp {aux:#x}"))?;
                        let (vty, sty, rint_fn, trunc_fn) = match fop.size() {
                            FpSize::F32 => ("<4 x float>", "float", "@llvm.rint.f32", "@llvm.trunc.f32"),
                            FpSize::F64 => ("<2 x double>", "double", "@llvm.rint.f64", "@llvm.trunc.f64"),
                        };
                        let inp = ctx.load_vec(ops[0]);
                        let ic = ctx.next_tmp();
                        let f0 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {f0} = extractelement {vty} {ic}, i32 0").unwrap();
                        let f_use = match fop.rounding() {
                            FpRoundingMode::TowardZero => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = call {sty} {trunc_fn}({sty} {f0})").unwrap();
                                t
                            }
                            FpRoundingMode::Current => {
                                let r = ctx.next_tmp();
                                writeln!(ctx.ir, "  {r} = call {sty} {rint_fn}({sty} {f0})").unwrap();
                                r
                            }
                        };
                        // x86-64 CVTTSD2SI/CVTTSS2SI/CVTSD2SI/CVTSS2SI return integer indefinite
                        // (INT32_MIN / INT64_MIN) on NaN or out-of-range inputs; clamp before fptosi
                        // to avoid LLVM poison/UB and AArch64 fcvtzs saturation mismatch.
                        let w = res_bits;
                        let (lo_bound, hi_bound, indef): (&str, &str, &str) = match w {
                            32 => ("-2.147483648e+09", "2.147483648e+09", "-2147483648"),
                            _ => ("-9.223372036854775808e+18", "9.223372036854775808e+18", "-9223372036854775808"),
                        };
                        let ge_lo = ctx.next_tmp();
                        let lt_hi = ctx.next_tmp();
                        let in_rng = ctx.next_tmp();
                        let f_safe = ctx.next_tmp();
                        let raw_iv = ctx.next_tmp();
                        let iv = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ge_lo} = fcmp oge {sty} {f_use}, {lo_bound}").unwrap();
                        writeln!(ctx.ir, "  {lt_hi} = fcmp olt {sty} {f_use}, {hi_bound}").unwrap();
                        writeln!(ctx.ir, "  {in_rng} = and i1 {ge_lo}, {lt_hi}").unwrap();
                        writeln!(ctx.ir, "  {f_safe} = select i1 {in_rng}, {sty} {f_use}, {sty} 0.0").unwrap();
                        writeln!(ctx.ir, "  {raw_iv} = fptosi {sty} {f_safe} to i{w}").unwrap();
                        writeln!(ctx.ir, "  {iv} = select i1 {in_rng}, i{w} {raw_iv}, i{w} {indef}").unwrap();
                        let r64 = ctx.zext_from(&iv, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::ScalarFpConvert => {
                        let target = FpSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid FpSize aux {aux:#x} for {op:?}"))?;
                        let merge = ctx.load_vec(ops[0]);
                        let inp = ctx.load_vec(ops[1]);
                        let out = ctx.next_tmp();
                        match target {
                            FpSize::F64 => {
                                // f32 -> f64
                                let ic = ctx.next_tmp();
                                let f0 = ctx.next_tmp();
                                let d0 = ctx.next_tmp();
                                let mc = ctx.next_tmp();
                                let ins = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <4 x float>").unwrap();
                                writeln!(ctx.ir, "  {f0} = extractelement <4 x float> {ic}, i32 0").unwrap();
                                writeln!(ctx.ir, "  {d0} = fpext float {f0} to double").unwrap();
                                writeln!(ctx.ir, "  {mc} = bitcast <2 x i64> {merge} to <2 x double>").unwrap();
                                writeln!(ctx.ir, "  {ins} = insertelement <2 x double> {mc}, double {d0}, i32 0").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <2 x double> {ins} to <2 x i64>").unwrap();
                            }
                            FpSize::F32 => {
                                // f64 -> f32
                                let ic = ctx.next_tmp();
                                let d0 = ctx.next_tmp();
                                let f0 = ctx.next_tmp();
                                let mc = ctx.next_tmp();
                                let ins = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <2 x double>").unwrap();
                                writeln!(ctx.ir, "  {d0} = extractelement <2 x double> {ic}, i32 0").unwrap();
                                writeln!(ctx.ir, "  {f0} = fptrunc double {d0} to float").unwrap();
                                writeln!(ctx.ir, "  {mc} = bitcast <2 x i64> {merge} to <4 x float>").unwrap();
                                writeln!(ctx.ir, "  {ins} = insertelement <4 x float> {mc}, float {f0}, i32 0").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <4 x float> {ins} to <2 x i64>").unwrap();
                            }
                        }
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpWiden => {
                        let half = VectorHalf::decode(aux).ok_or_else(|| format!("invariant violation: invalid VectorHalf aux {aux:#x} for {op:?}"))?;
                        let inp = ctx.load_vec(ops[0]);
                        let ic = ctx.next_tmp();
                        let pair = ctx.next_tmp();
                        let ext = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <4 x float>").unwrap();
                        let mask = match half {
                            VectorHalf::Lower => "<i32 0, i32 1>",
                            VectorHalf::Upper => "<i32 2, i32 3>",
                        };
                        writeln!(ctx.ir, "  {pair} = shufflevector <4 x float> {ic}, <4 x float> poison, <2 x i32> {mask}").unwrap();
                        writeln!(ctx.ir, "  {ext} = fpext <2 x float> {pair} to <2 x double>").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <2 x double> {ext} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpNarrow => {
                        let inp = ctx.load_vec(ops[0]);
                        let ic = ctx.next_tmp();
                        let tr = ctx.next_tmp();
                        let padded = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <2 x double>").unwrap();
                        writeln!(ctx.ir, "  {tr} = fptrunc <2 x double> {ic} to <2 x float>").unwrap();
                        writeln!(ctx.ir, "  {padded} = shufflevector <2 x float> {tr}, <2 x float> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <4 x float> {padded} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorSignedToFp => {
                        let fsz = FpSize::decode(aux).ok_or_else(|| format!("invariant violation: invalid FpSize aux {aux:#x} for {op:?}"))?;
                        let inp = ctx.load_vec(ops[0]);
                        let out = ctx.next_tmp();
                        match fsz {
                            FpSize::F32 => {
                                let ic = ctx.next_tmp();
                                let fv = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <4 x i32>").unwrap();
                                writeln!(ctx.ir, "  {fv} = sitofp <4 x i32> {ic} to <4 x float>").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <4 x float> {fv} to <2 x i64>").unwrap();
                            }
                            FpSize::F64 => {
                                let ic = ctx.next_tmp();
                                let lo2 = ctx.next_tmp();
                                let dv = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <4 x i32>").unwrap();
                                writeln!(ctx.ir, "  {lo2} = shufflevector <4 x i32> {ic}, <4 x i32> poison, <2 x i32> <i32 0, i32 1>").unwrap();
                                writeln!(ctx.ir, "  {dv} = sitofp <2 x i32> {lo2} to <2 x double>").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <2 x double> {dv} to <2 x i64>").unwrap();
                            }
                        }
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpToSigned => {
                        let fop = FpToIntOp::decode(aux).ok_or_else(|| format!("bad FpToIntOp {aux:#x}"))?;
                        let inp = ctx.load_vec(ops[0]);
                        let out = ctx.next_tmp();
                        // x86-64 CVTPS2DQ/CVTTPS2DQ/CVTPD2DQ/CVTTPD2DQ return integer indefinite
                        // (INT32_MIN = 0x80000000) per lane on NaN or out-of-range inputs; clamp
                        // before fptosi to avoid LLVM poison/UB and AArch64 fcvtzs saturation.
                        match fop.size() {
                            FpSize::F32 => {
                                let ic = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <4 x float>").unwrap();
                                let fu = match fop.rounding() {
                                    FpRoundingMode::TowardZero => ic,
                                    FpRoundingMode::Current => {
                                        let r = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {r} = call <4 x float> @llvm.rint.v4f32(<4 x float> {ic})").unwrap();
                                        r
                                    }
                                };
                                let ge_lo = ctx.next_tmp();
                                let lt_hi = ctx.next_tmp();
                                let in_rng = ctx.next_tmp();
                                let f_safe = ctx.next_tmp();
                                let raw_iv = ctx.next_tmp();
                                let iv = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ge_lo} = fcmp oge <4 x float> {fu}, <float -2.147483648e+09, float -2.147483648e+09, float -2.147483648e+09, float -2.147483648e+09>").unwrap();
                                writeln!(ctx.ir, "  {lt_hi} = fcmp olt <4 x float> {fu}, <float 2.147483648e+09, float 2.147483648e+09, float 2.147483648e+09, float 2.147483648e+09>").unwrap();
                                writeln!(ctx.ir, "  {in_rng} = and <4 x i1> {ge_lo}, {lt_hi}").unwrap();
                                writeln!(ctx.ir, "  {f_safe} = select <4 x i1> {in_rng}, <4 x float> {fu}, <4 x float> zeroinitializer").unwrap();
                                writeln!(ctx.ir, "  {raw_iv} = fptosi <4 x float> {f_safe} to <4 x i32>").unwrap();
                                writeln!(ctx.ir, "  {iv} = select <4 x i1> {in_rng}, <4 x i32> {raw_iv}, <4 x i32> <i32 -2147483648, i32 -2147483648, i32 -2147483648, i32 -2147483648>").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <4 x i32> {iv} to <2 x i64>").unwrap();
                            }
                            FpSize::F64 => {
                                let ic = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ic} = bitcast <2 x i64> {inp} to <2 x double>").unwrap();
                                let fu = match fop.rounding() {
                                    FpRoundingMode::TowardZero => ic,
                                    FpRoundingMode::Current => {
                                        let r = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {r} = call <2 x double> @llvm.rint.v2f64(<2 x double> {ic})").unwrap();
                                        r
                                    }
                                };
                                let ge_lo = ctx.next_tmp();
                                let lt_hi = ctx.next_tmp();
                                let in_rng = ctx.next_tmp();
                                let f_safe = ctx.next_tmp();
                                let raw_iv = ctx.next_tmp();
                                let iv = ctx.next_tmp();
                                let pad = ctx.next_tmp();
                                writeln!(ctx.ir, "  {ge_lo} = fcmp oge <2 x double> {fu}, <double -2.147483648e+09, double -2.147483648e+09>").unwrap();
                                writeln!(ctx.ir, "  {lt_hi} = fcmp olt <2 x double> {fu}, <double 2.147483648e+09, double 2.147483648e+09>").unwrap();
                                writeln!(ctx.ir, "  {in_rng} = and <2 x i1> {ge_lo}, {lt_hi}").unwrap();
                                writeln!(ctx.ir, "  {f_safe} = select <2 x i1> {in_rng}, <2 x double> {fu}, <2 x double> zeroinitializer").unwrap();
                                writeln!(ctx.ir, "  {raw_iv} = fptosi <2 x double> {f_safe} to <2 x i32>").unwrap();
                                writeln!(ctx.ir, "  {iv} = select <2 x i1> {in_rng}, <2 x i32> {raw_iv}, <2 x i32> <i32 -2147483648, i32 -2147483648>").unwrap();
                                writeln!(ctx.ir, "  {pad} = shufflevector <2 x i32> {iv}, <2 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>").unwrap();
                                writeln!(ctx.ir, "  {out} = bitcast <4 x i32> {pad} to <2 x i64>").unwrap();
                            }
                        }
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorFpMaskCompare | Opcode::ScalarFpMaskCompare => {
                        let mop = FpMaskCompareOp::decode(aux).ok_or_else(|| format!("bad FpMaskCompareOp {aux:#x}"))?;
                        let pred = match mop.predicate().relation() {
                            FpRelation::False => "false",
                            FpRelation::Oeq => "oeq",
                            FpRelation::Ueq => "ueq",
                            FpRelation::One => "one",
                            FpRelation::Une => "une",
                            FpRelation::Olt => "olt",
                            FpRelation::Ult => "ult",
                            FpRelation::Ole => "ole",
                            FpRelation::Ule => "ule",
                            FpRelation::Ogt => "ogt",
                            FpRelation::Ugt => "ugt",
                            FpRelation::Oge => "oge",
                            FpRelation::Uge => "uge",
                            FpRelation::Ord => "ord",
                            FpRelation::Uno => "uno",
                            FpRelation::True => "true",
                        };
                        let (vty, sty, ivty, n, w) = match mop.size() {
                            FpSize::F32 => ("<4 x float>", "float", "<4 x i32>", 4usize, 32u32),
                            FpSize::F64 => ("<2 x double>", "double", "<2 x i64>", 2usize, 64u32),
                        };
                        let a = ctx.load_vec(ops[0]);
                        let b = ctx.load_vec(ops[1]);
                        let ac = ctx.next_tmp();
                        let bc = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ac} = bitcast <2 x i64> {a} to {vty}").unwrap();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {b} to {vty}").unwrap();
                        let out = ctx.next_tmp();
                        if op == Opcode::VectorFpMaskCompare {
                            let c = ctx.next_tmp();
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c} = fcmp {pred} {vty} {ac}, {bc}").unwrap();
                            writeln!(ctx.ir, "  {m} = sext <{n} x i1> {c} to {ivty}").unwrap();
                            writeln!(ctx.ir, "  {out} = bitcast {ivty} {m} to <2 x i64>").unwrap();
                        } else {
                            let a0 = ctx.next_tmp();
                            let b0 = ctx.next_tmp();
                            let c = ctx.next_tmp();
                            let m = ctx.next_tmp();
                            let ai = ctx.next_tmp();
                            let ins = ctx.next_tmp();
                            writeln!(ctx.ir, "  {a0} = extractelement {vty} {ac}, i32 0").unwrap();
                            writeln!(ctx.ir, "  {b0} = extractelement {vty} {bc}, i32 0").unwrap();
                            writeln!(ctx.ir, "  {c} = fcmp {pred} {sty} {a0}, {b0}").unwrap();
                            writeln!(ctx.ir, "  {m} = sext i1 {c} to i{w}").unwrap();
                            writeln!(ctx.ir, "  {ai} = bitcast <2 x i64> {a} to {ivty}").unwrap();
                            writeln!(ctx.ir, "  {ins} = insertelement {ivty} {ai}, i{w} {m}, i32 0").unwrap();
                            writeln!(ctx.ir, "  {out} = bitcast {ivty} {ins} to <2 x i64>").unwrap();
                        }
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::VectorConstant => {
                        let ck = VectorConstantKind::decode(aux).ok_or_else(|| format!("bad VectorConstantKind {aux:#x}"))?;
                        let (lo, hi): (u64, u64) = match ck {
                            VectorConstantKind::ByteBitWeights => (0x8040_2010_0804_0201, 0x8040_2010_0804_0201),
                            VectorConstantKind::ReverseDwords => (0x0405_0607_0001_0203, 0x0c0d_0e0f_0809_0a0b),
                            VectorConstantKind::Fp32EvenSignMask => (0x0000_0000_8000_0000, 0x0000_0000_8000_0000),
                            VectorConstantKind::Fp64EvenSignMask => (0x8000_0000_0000_0000, 0x0000_0000_0000_0000),
                            other => return Err(format!("unsupported VectorConstantKind({other:?})")),
                        };
                        let v = format!("<i64 {}, i64 {}>", lo as i64, hi as i64);
                        ctx.store_vec_res(iid, 0, &v);
                    }


        _ => return Ok(false),
    }
    Ok(true)
}
