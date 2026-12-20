use std::fmt::Write as _;

use aarch64_ir::{
    ElementSize, MemoryId, MemoryOperand, Opcode, StringCompareAccess, StringRepeat,
    StringScanAccess, Type, ValueId, VectorElementMemory,
};

use crate::ctx::LlvmEmitCtx;

fn is_relaxed_mem_access(ctx: &LlvmEmitCtx<'_>, aux: u64) -> bool {
    if ctx.opts.has_volatile_metadata {
        return true;
    }
    MemoryOperand::decode(aux)
        .and_then(|mo| ctx.sb.memory_access(mo.access()))
        .map(|a| a.order() == aarch64_ir::MemoryOrder::Relaxed)
        .unwrap_or(false)
}

pub(crate) fn try_lower_memory(
    ctx: &mut LlvmEmitCtx<'_>,
    iid: aarch64_ir::InstId,
    op: Opcode,
    ops: &[ValueId],
    aux: u64,
    res_bits: u32,
) -> Result<bool, String> {
    match op {
                    Opcode::LoadMem => {
                        let res_is_vec = ctx.sb.results(iid).and_then(|r| r.first()).map(|v| v.ty() == Type::V128).unwrap_or(false);
                        let mem_bytes = MemoryOperand::decode(aux)
                            .and_then(|mo| ctx.sb.memory_access(mo.access()))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or(if res_is_vec { 16 } else { (res_bits / 8).max(1) });
                        let is_relaxed = is_relaxed_mem_access(ctx, aux);
                        let is_imm_rdata = ctx.is_immutable_rdata_addr(ops, aux, mem_bytes as i64) || ctx.is_immutable_load_ip(iid);
                        let addr = ctx.compute_mem_addr(ops, aux, mem_bytes as i64);
                        let ptr_t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {addr} to ptr").unwrap();
                        if res_is_vec {
                            if mem_bytes >= 16 {
                                let vt = ctx.next_tmp();
                                writeln!(ctx.ir, "  {vt} = load <2 x i64>, ptr {ptr_t}, align 1").unwrap();
                                if !is_relaxed && !is_imm_rdata {
                                    writeln!(ctx.ir, "  fence acquire").unwrap();
                                }
                                ctx.store_vec_res(iid, 0, &vt);
                            } else {
                                let mem_bits = (mem_bytes * 8).clamp(8, 64);
                                let val_t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {val_t} = load i{mem_bits}, ptr {ptr_t}, align 1").unwrap();
                                if !is_relaxed && !is_imm_rdata {
                                    writeln!(ctx.ir, "  fence acquire").unwrap();
                                }
                                let r64 = ctx.zext_from(&val_t, mem_bits);
                                let vt = ctx.next_tmp();
                                writeln!(ctx.ir, "  {vt} = insertelement <2 x i64> zeroinitializer, i64 {r64}, i32 0").unwrap();
                                ctx.store_vec_res(iid, 0, &vt);
                            }
                        } else {
                            let mem_bits = (mem_bytes * 8).clamp(8, 64);
                            let val_t = ctx.next_tmp();
                            let ty = format!("i{mem_bits}");
                            if is_relaxed {
                                writeln!(ctx.ir, "  {val_t} = load {ty}, ptr {ptr_t}, align 1").unwrap();
                            } else if is_imm_rdata {
                                writeln!(ctx.ir, "  {val_t} = load {ty}, ptr {ptr_t}, align 1, !cross86.immutable_rdata !1").unwrap();
                            } else if mem_bits == 8 {
                                writeln!(ctx.ir, "  {val_t} = load atomic i8, ptr {ptr_t} acquire, align 1").unwrap();
                            } else {
                                // Unknown #124/#125: multi-byte ldar traps on unaligned x86 accesses.
                                writeln!(ctx.ir, "  {val_t} = load {ty}, ptr {ptr_t}, align 1").unwrap();
                                writeln!(ctx.ir, "  fence acquire").unwrap();
                            }
                            let r64 = ctx.zext_from(&val_t, mem_bits);
                            ctx.store_res(iid, 0, &r64);
                        }
                    }

                    Opcode::LoadMemPair => {
                        let mem_bytes = MemoryOperand::decode(aux)
                            .and_then(|mo| ctx.sb.memory_access(mo.access()))
                            .map(|a| (a.size().bytes() as u32 / 2).max(4))
                            .unwrap_or((res_bits / 8).max(4));
                        let is_relaxed = is_relaxed_mem_access(ctx, aux);
                        let mem_bits = (mem_bytes * 8).clamp(32, 64);
                        let addr0 = ctx.compute_mem_addr(ops, aux, mem_bytes as i64);
                        let addr1 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {addr1} = add i64 {addr0}, {mem_bytes}").unwrap();
                        for (i, a) in [addr0, addr1].into_iter().enumerate() {
                            let ptr_t = ctx.next_tmp();
                            let val_t = ctx.next_tmp();
                            writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {a} to ptr").unwrap();
                            writeln!(ctx.ir, "  {val_t} = load i{mem_bits}, ptr {ptr_t}, align 1").unwrap();
                            if !is_relaxed {
                                writeln!(ctx.ir, "  fence acquire").unwrap();
                            }
                            let r64 = ctx.zext_from(&val_t, mem_bits);
                            ctx.store_res(iid, i as u16, &r64);
                        }
                    }

                    Opcode::LoadVectorElement => {
                        // LoadVectorElement(vector, base, index) -> (value)
                        let elem = VectorElementMemory::decode(aux)
                            .ok_or_else(|| format!("bad VectorElementMemory {aux:#x}"))?;
                        let lane = elem.lane();
                        let (n, w) = match lane.element() {
                            ElementSize::I8 => (16u32, 8u32),
                            ElementSize::I16 => (8, 16),
                            ElementSize::I32 => (4, 32),
                            ElementSize::I64 => (2, 64),
                        };
                        let idx = lane.index();
                        let mem_bytes = w / 8;
                        let mem_aux = elem.address().encode();
                        let is_relaxed = is_relaxed_mem_access(ctx, mem_aux);
                        let is_imm_rdata = ctx.is_immutable_rdata_addr(&ops[1..], mem_aux, mem_bytes as i64)
                            || ctx.is_immutable_load_ip(iid);
                        let addr = ctx.compute_mem_addr(&ops[1..], mem_aux, mem_bytes as i64);
                        let ptr_t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {addr} to ptr").unwrap();
                        let val_t = ctx.next_tmp();
                        if is_relaxed {
                            writeln!(ctx.ir, "  {val_t} = load i{w}, ptr {ptr_t}, align 1").unwrap();
                        } else if is_imm_rdata {
                            writeln!(ctx.ir, "  {val_t} = load i{w}, ptr {ptr_t}, align 1, !cross86.immutable_rdata !1").unwrap();
                        } else if w == 8 {
                            writeln!(ctx.ir, "  {val_t} = load atomic i8, ptr {ptr_t} acquire, align 1").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {val_t} = load i{w}, ptr {ptr_t}, align 1").unwrap();
                            writeln!(ctx.ir, "  fence acquire").unwrap();
                        }
                        let base_vec = ctx.load_vec(ops[0]);
                        let bc = ctx.next_tmp();
                        let ins = ctx.next_tmp();
                        let out = ctx.next_tmp();
                        writeln!(ctx.ir, "  {bc} = bitcast <2 x i64> {base_vec} to <{n} x i{w}>").unwrap();
                        writeln!(ctx.ir, "  {ins} = insertelement <{n} x i{w}> {bc}, i{w} {val_t}, i32 {idx}").unwrap();
                        writeln!(ctx.ir, "  {out} = bitcast <{n} x i{w}> {ins} to <2 x i64>").unwrap();
                        ctx.store_vec_res(iid, 0, &out);
                    }

                    Opcode::StoreMem => {
                        // StoreMem(value, base, [index])
                        let src_is_vec = ctx.val_is_vec(ops[0]);
                        let mem_bytes = MemoryOperand::decode(aux)
                            .and_then(|mo| ctx.sb.memory_access(mo.access()))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or(if src_is_vec { 16 } else { (ctx.val_bits(ops[0]) / 8).max(1) });
                        let is_relaxed = is_relaxed_mem_access(ctx, aux);
                        let addr = ctx.compute_mem_addr(&ops[1..], aux, mem_bytes as i64);
                        let ptr_t = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {addr} to ptr").unwrap();
                        if src_is_vec {
                            let vv = ctx.load_vec(ops[0]);
                            if !is_relaxed {
                                writeln!(ctx.ir, "  fence release").unwrap();
                            }
                            if mem_bytes >= 16 {
                                writeln!(ctx.ir, "  store <2 x i64> {vv}, ptr {ptr_t}, align 1").unwrap();
                            } else {
                                let w = (mem_bytes * 8).clamp(8, 64);
                                let lo = ctx.next_tmp();
                                writeln!(ctx.ir, "  {lo} = extractelement <2 x i64> {vv}, i32 0").unwrap();
                                let vt = ctx.trunc_to(&lo, w);
                                writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align 1").unwrap();
                            }
                        } else {
                            let val = ctx.load_val(ops[0]);
                            let w = (mem_bytes * 8).clamp(8, 64);
                            let vt = ctx.trunc_to(&val, w);
                            if is_relaxed {
                                writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align 1").unwrap();
                            } else if w == 8 {
                                writeln!(ctx.ir, "  store atomic i8 {vt}, ptr {ptr_t} release, align 1").unwrap();
                            } else {
                                // Unknown #124/#125: multi-byte stlr traps on unaligned x86 accesses.
                                writeln!(ctx.ir, "  fence release").unwrap();
                                writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align 1").unwrap();
                            }
                        }
                    }

                    Opcode::StoreMemPair => {
                        // StoreMemPair(low, high, base, [index])
                        let lo = ctx.load_val(ops[0]);
                        let hi = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[0]).clamp(32, 64);
                        let mem_bytes = w / 8;
                        let is_relaxed = is_relaxed_mem_access(ctx, aux);
                        let addr0 = ctx.compute_mem_addr(&ops[2..], aux, mem_bytes as i64);
                        let addr1 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {addr1} = add i64 {addr0}, {mem_bytes}").unwrap();
                        for (v, a) in [(lo, addr0), (hi, addr1)] {
                            let ptr_t = ctx.next_tmp();
                            let vt = ctx.trunc_to(&v, w);
                            writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {a} to ptr").unwrap();
                            if !is_relaxed {
                                writeln!(ctx.ir, "  fence release").unwrap();
                            }
                            writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align 1").unwrap();
                        }
                    }

                    Opcode::Push => {
                        // Push(value, address) -> (next_address, stored_value)
                        let val = ctx.load_val(ops[0]);
                        let rsp = ctx.load_val(ops[1]);
                        let w = ctx.val_bits(ops[0]).clamp(16, 64);
                        let nbytes = w / 8;
                        let new_rsp = ctx.next_tmp();
                        let ptr_t = ctx.next_tmp();
                        let vt = ctx.trunc_to(&val, w);
                        writeln!(ctx.ir, "  {new_rsp} = sub i64 {rsp}, {nbytes}").unwrap();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {new_rsp} to ptr").unwrap();
                        writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align {nbytes}").unwrap();
                        ctx.store_res(iid, 0, &new_rsp);
                        ctx.store_res(iid, 1, &val);
                    }

                    Opcode::Pop => {
                        // Pop(address) -> (next_address, value)
                        let rsp = ctx.load_val(ops[0]);
                        let w = ctx.sb
                            .results(iid)
                            .and_then(|r| r.get(1))
                            .map(|v| crate::ctx::type_bits(v.ty()))
                            .unwrap_or(64)
                            .clamp(16, 64);
                        let nbytes = w / 8;
                        let ptr_t = ctx.next_tmp();
                        let val_t = ctx.next_tmp();
                        let new_rsp = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {rsp} to ptr").unwrap();
                        writeln!(ctx.ir, "  {val_t} = load i{w}, ptr {ptr_t}, align {nbytes}").unwrap();
                        writeln!(ctx.ir, "  {new_rsp} = add i64 {rsp}, {nbytes}").unwrap();
                        let v64 = ctx.zext_from(&val_t, w);
                        ctx.store_res(iid, 0, &new_rsp);
                        ctx.store_res(iid, 1, &v64);
                    }

                    Opcode::AtomicAddMem
                    | Opcode::AtomicSubMem
                    | Opcode::AtomicAndMem
                    | Opcode::AtomicOrMem
                    | Opcode::AtomicXorMem
                    | Opcode::AtomicExchangeMem => {
                        // Atomic*Mem(value, base, [index]) -> (previous)
                        let val = ctx.load_val(ops[0]);
                        let mem_bytes = MemoryOperand::decode(aux)
                            .and_then(|mo| ctx.sb.memory_access(mo.access()))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or((res_bits / 8).max(1));
                        let w = (mem_bytes * 8).clamp(8, 64);
                        let addr = ctx.compute_mem_addr(&ops[1..], aux, mem_bytes as i64);
                        let ptr_t = ctx.next_tmp();
                        let res = ctx.next_tmp();
                        let vt = ctx.trunc_to(&val, w);
                        let rmw_op = match op {
                            Opcode::AtomicAddMem => "add",
                            Opcode::AtomicSubMem => "sub",
                            Opcode::AtomicAndMem => "and",
                            Opcode::AtomicOrMem => "or",
                            Opcode::AtomicXorMem => "xor",
                            Opcode::AtomicExchangeMem => "xchg",
                            _ => unreachable!(),
                        };
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {addr} to ptr").unwrap();
                        if mem_bytes <= 1 {
                            writeln!(ctx.ir, "  {res} = atomicrmw {rmw_op} ptr {ptr_t}, i{w} {vt} seq_cst, align 1").unwrap();
                        } else {
                            let amask = mem_bytes - 1;
                            let rem = ctx.next_tmp();
                            let is_al = ctx.next_tmp();
                            let l_fast = format!("rmw_fast_{}", ctx.next_tmp().trim_start_matches('%'));
                            let l_slow = format!("rmw_slow_{}", ctx.next_tmp().trim_start_matches('%'));
                            let l_done = format!("rmw_done_{}", ctx.next_tmp().trim_start_matches('%'));
                            let r_fast = ctx.next_tmp();
                            let r_slow = ctx.next_tmp();
                            let nv = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rem} = and i64 {addr}, {amask}").unwrap();
                            writeln!(ctx.ir, "  {is_al} = icmp eq i64 {rem}, 0").unwrap();
                            writeln!(ctx.ir, "  br i1 {is_al}, label %{l_fast}, label %{l_slow}").unwrap();
                            writeln!(ctx.ir, "{l_fast}:").unwrap();
                            writeln!(ctx.ir, "  {r_fast} = atomicrmw {rmw_op} ptr {ptr_t}, i{w} {vt} seq_cst, align {mem_bytes}").unwrap();
                            writeln!(ctx.ir, "  br label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_slow}:").unwrap();
                            writeln!(ctx.ir, "  fence seq_cst").unwrap();
                            writeln!(ctx.ir, "  {r_slow} = load i{w}, ptr {ptr_t}, align 1").unwrap();
                            if rmw_op == "xchg" {
                                writeln!(ctx.ir, "  store i{w} {vt}, ptr {ptr_t}, align 1").unwrap();
                            } else {
                                writeln!(ctx.ir, "  {nv} = {rmw_op} i{w} {r_slow}, {vt}").unwrap();
                                writeln!(ctx.ir, "  store i{w} {nv}, ptr {ptr_t}, align 1").unwrap();
                            }
                            writeln!(ctx.ir, "  fence seq_cst").unwrap();
                            writeln!(ctx.ir, "  br label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_done}:").unwrap();
                            writeln!(ctx.ir, "  {res} = phi i{w} [ {r_fast}, %{l_fast} ], [ {r_slow}, %{l_slow} ]").unwrap();
                        }
                        let r64 = ctx.zext_from(&res, w);
                        ctx.store_res(iid, 0, &r64);
                    }

                    Opcode::AtomicCompareExchangeMem => {
                        // AtomicCompareExchangeMem(expected, replacement, base, [index]) -> (previous)
                        let exp = ctx.load_val(ops[0]);
                        let rep = ctx.load_val(ops[1]);
                        let mem_bytes = MemoryOperand::decode(aux)
                            .and_then(|mo| ctx.sb.memory_access(mo.access()))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or((res_bits / 8).max(1));
                        let w = (mem_bytes * 8).clamp(8, 64);
                        let addr = ctx.compute_mem_addr(&ops[2..], aux, mem_bytes as i64);
                        let ptr_t = ctx.next_tmp();
                        let ev = ctx.trunc_to(&exp, w);
                        let rv = ctx.trunc_to(&rep, w);
                        let cx = ctx.next_tmp();
                        let prev = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ptr_t} = inttoptr i64 {addr} to ptr").unwrap();
                        if mem_bytes <= 1 {
                            writeln!(ctx.ir, "  {cx} = cmpxchg ptr {ptr_t}, i{w} {ev}, i{w} {rv} seq_cst seq_cst, align 1").unwrap();
                            writeln!(ctx.ir, "  {prev} = extractvalue {{i{w}, i1}} {cx}, 0").unwrap();
                        } else {
                            let amask = mem_bytes - 1;
                            let rem = ctx.next_tmp();
                            let is_al = ctx.next_tmp();
                            let l_fast = format!("cas_fast_{}", ctx.next_tmp().trim_start_matches('%'));
                            let l_slow = format!("cas_slow_{}", ctx.next_tmp().trim_start_matches('%'));
                            let l_st = format!("cas_st_{}", ctx.next_tmp().trim_start_matches('%'));
                            let l_done = format!("cas_done_{}", ctx.next_tmp().trim_start_matches('%'));
                            let p_fast = ctx.next_tmp();
                            let p_slow = ctx.next_tmp();
                            let eq = ctx.next_tmp();
                            writeln!(ctx.ir, "  {rem} = and i64 {addr}, {amask}").unwrap();
                            writeln!(ctx.ir, "  {is_al} = icmp eq i64 {rem}, 0").unwrap();
                            writeln!(ctx.ir, "  br i1 {is_al}, label %{l_fast}, label %{l_slow}").unwrap();
                            writeln!(ctx.ir, "{l_fast}:").unwrap();
                            writeln!(ctx.ir, "  {cx} = cmpxchg ptr {ptr_t}, i{w} {ev}, i{w} {rv} seq_cst seq_cst, align {mem_bytes}").unwrap();
                            writeln!(ctx.ir, "  {p_fast} = extractvalue {{i{w}, i1}} {cx}, 0").unwrap();
                            writeln!(ctx.ir, "  br label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_slow}:").unwrap();
                            writeln!(ctx.ir, "  fence seq_cst").unwrap();
                            writeln!(ctx.ir, "  {p_slow} = load i{w}, ptr {ptr_t}, align 1").unwrap();
                            writeln!(ctx.ir, "  {eq} = icmp eq i{w} {p_slow}, {ev}").unwrap();
                            writeln!(ctx.ir, "  br i1 {eq}, label %{l_st}, label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_st}:").unwrap();
                            writeln!(ctx.ir, "  store i{w} {rv}, ptr {ptr_t}, align 1").unwrap();
                            writeln!(ctx.ir, "  fence seq_cst").unwrap();
                            writeln!(ctx.ir, "  br label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_done}:").unwrap();
                            writeln!(ctx.ir, "  {prev} = phi i{w} [ {p_fast}, %{l_fast} ], [ {p_slow}, %{l_slow} ], [ {p_slow}, %{l_st} ]").unwrap();
                        }
                        let r64 = ctx.zext_from(&prev, w);
                        ctx.store_res(iid, 0, &r64);
                    }



                    Opcode::StringStore => {
                        let mem_bytes = std::num::NonZeroU32::new(aux as u32)
                            .and_then(|nz| ctx.sb.memory_access(MemoryId::from_raw(nz)))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or(1);
                        let mem_bits = (mem_bytes * 8).clamp(8, 64);
                        let shift_bits = match mem_bytes { 1 => 0, 2 => 8, 4 => 16, _ => 24 };
                        let addr_in = ctx.load_val(ops[0]);
                        let val_in = ctx.load_val(ops[1]);
                        let cnt_in = ctx.load_val(ops[2]);
                        let step_in = ctx.load_val(ops[3]);
                        let addr_is_32 = ctx.sb.value(ops[0]).map(|v| v.ty() == Type::I32).unwrap_or(false);
                        let addr_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {addr_in}, 4294967295").unwrap();
                            m
                        } else {
                            addr_in
                        };
                        let cnt_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {cnt_in}, 4294967295").unwrap();
                            m
                        } else {
                            cnt_in
                        };
                        let val_t = ctx.trunc_to(&val_in, mem_bits);
                        let st_sh = ctx.next_tmp();
                        let st_b = ctx.next_tmp();
                        let st_64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {st_sh} = lshr i64 {step_in}, {shift_bits}").unwrap();
                        writeln!(ctx.ir, "  {st_b} = trunc i64 {st_sh} to i8").unwrap();
                        writeln!(ctx.ir, "  {st_64} = sext i8 {st_b} to i64").unwrap();
                        let uid = ctx.next_tmp();
                        let tag = &uid[1..];
                        let elems_per_vec: u32 = (16 / mem_bytes.max(1)).max(1);
                        let l_pre = format!("strst_pre_{tag}");
                        let l_vpre = format!("strst_vpre_{tag}");
                        let l_vhdr = format!("strst_vhdr_{tag}");
                        let l_vbody = format!("strst_vbody_{tag}");
                        let l_vexit = format!("strst_vexit_{tag}");
                        let l_hdr = format!("strst_hdr_{tag}");
                        let l_body = format!("strst_body_{tag}");
                        let l_done = format!("strst_done_{tag}");
                        writeln!(ctx.ir, "  br label %{l_pre}").unwrap();
                        writeln!(ctx.ir, "{l_pre}:").unwrap();
                        let p_addr = ctx.next_tmp();
                        let p_cnt = ctx.next_tmp();
                        let n_addr = ctx.next_tmp();
                        let n_cnt = ctx.next_tmp();
                        if !addr_is_32 && elems_per_vec >= 2 {
                            let c_fwd = ctx.next_tmp();
                            let c_big = ctx.next_tmp();
                            let c_vec = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_fwd} = icmp sgt i64 {st_64}, 0").unwrap();
                            writeln!(ctx.ir, "  {c_big} = icmp uge i64 {cnt_init}, {elems_per_vec}").unwrap();
                            writeln!(ctx.ir, "  {c_vec} = and i1 {c_fwd}, {c_big}").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vec}, label %{l_vpre}, label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_vpre}:").unwrap();
                            let v_ins = ctx.next_tmp();
                            let v_splat = ctx.next_tmp();
                            let vty = format!("<{elems_per_vec} x i{mem_bits}>");
                            writeln!(ctx.ir, "  {v_ins} = insertelement {vty} poison, i{mem_bits} {val_t}, i32 0").unwrap();
                            writeln!(ctx.ir, "  {v_splat} = shufflevector {vty} {v_ins}, {vty} poison, <{elems_per_vec} x i32> zeroinitializer").unwrap();
                            writeln!(ctx.ir, "  br label %{l_vhdr}").unwrap();
                            writeln!(ctx.ir, "{l_vhdr}:").unwrap();
                            let va = ctx.next_tmp();
                            let vc = ctx.next_tmp();
                            let nva = ctx.next_tmp();
                            let nvc = ctx.next_tmp();
                            writeln!(ctx.ir, "  {va} = phi i64 [ {addr_init}, %{l_vpre} ], [ {nva}, %{l_vbody} ]").unwrap();
                            writeln!(ctx.ir, "  {vc} = phi i64 [ {cnt_init}, %{l_vpre} ], [ {nvc}, %{l_vbody} ]").unwrap();
                            let c_vgo = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_vgo} = icmp uge i64 {vc}, {elems_per_vec}").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vgo}, label %{l_vbody}, label %{l_vexit}").unwrap();
                            writeln!(ctx.ir, "{l_vbody}:").unwrap();
                            let vp = ctx.next_tmp();
                            writeln!(ctx.ir, "  {vp} = inttoptr i64 {va} to ptr").unwrap();
                            writeln!(ctx.ir, "  store {vty} {v_splat}, ptr {vp}, align 1").unwrap();
                            writeln!(ctx.ir, "  {nva} = add i64 {va}, 16").unwrap();
                            writeln!(ctx.ir, "  {nvc} = sub i64 {vc}, {elems_per_vec}").unwrap();
                            writeln!(ctx.ir, "  br label %{l_vhdr}").unwrap();
                            writeln!(ctx.ir, "{l_vexit}:").unwrap();
                            if !ctx.opts.has_volatile_metadata {
                                writeln!(ctx.ir, "  fence release").unwrap();
                            }
                            writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_addr} = phi i64 [ {addr_init}, %{l_pre} ], [ {va}, %{l_vexit} ], [ {n_addr}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {vc}, %{l_vexit} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        } else {
                            writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_addr} = phi i64 [ {addr_init}, %{l_pre} ], [ {n_addr}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        }
                        let c_go = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c_go} = icmp ne i64 {p_cnt}, 0").unwrap();
                        writeln!(ctx.ir, "  br i1 {c_go}, label %{l_body}, label %{l_done}").unwrap();
                        writeln!(ctx.ir, "{l_body}:").unwrap();
                        let dst_ptr = ctx.next_tmp();
                        writeln!(ctx.ir, "  {dst_ptr} = inttoptr i64 {p_addr} to ptr").unwrap();
                        writeln!(ctx.ir, "  store i{mem_bits} {val_t}, ptr {dst_ptr}, align 1").unwrap();
                        if addr_is_32 {
                            let a_raw = ctx.next_tmp();
                            writeln!(ctx.ir, "  {a_raw} = add i64 {p_addr}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_addr} = and i64 {a_raw}, 4294967295").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {n_addr} = add i64 {p_addr}, {st_64}").unwrap();
                        }
                        writeln!(ctx.ir, "  {n_cnt} = sub i64 {p_cnt}, 1").unwrap();
                        writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                        writeln!(ctx.ir, "{l_done}:").unwrap();
                        ctx.store_res(iid, 0, &p_addr);
                        ctx.store_res(iid, 1, &p_cnt);
                    }

                    Opcode::StringCopy => {
                        let mem_bytes = std::num::NonZeroU32::new(aux as u32)
                            .and_then(|nz| ctx.sb.memory_access(MemoryId::from_raw(nz)))
                            .map(|a| a.size().bytes() as u32)
                            .unwrap_or(1);
                        let mem_bits = (mem_bytes * 8).clamp(8, 64);
                        let shift_bits = match mem_bytes { 1 => 0, 2 => 8, 4 => 16, _ => 24 };
                        let src_in = ctx.load_val(ops[0]);
                        let dst_in = ctx.load_val(ops[1]);
                        let cnt_in = ctx.load_val(ops[2]);
                        let step_in = ctx.load_val(ops[3]);
                        let seg_in = ctx.load_val(ops[4]);
                        let addr_is_32 = ctx.sb.value(ops[0]).map(|v| v.ty() == Type::I32).unwrap_or(false);
                        let src_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {src_in}, 4294967295").unwrap();
                            m
                        } else { src_in };
                        let dst_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {dst_in}, 4294967295").unwrap();
                            m
                        } else { dst_in };
                        let cnt_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {cnt_in}, 4294967295").unwrap();
                            m
                        } else { cnt_in };
                        let st_sh = ctx.next_tmp();
                        let st_b = ctx.next_tmp();
                        let st_64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {st_sh} = lshr i64 {step_in}, {shift_bits}").unwrap();
                        writeln!(ctx.ir, "  {st_b} = trunc i64 {st_sh} to i8").unwrap();
                        writeln!(ctx.ir, "  {st_64} = sext i8 {st_b} to i64").unwrap();
                        let uid = ctx.next_tmp();
                        let tag = &uid[1..];
                        let elems_per_vec: u32 = (16 / mem_bytes.max(1)).max(1);
                        let l_pre = format!("strcp_pre_{tag}");
                        let l_vhdr = format!("strcp_vhdr_{tag}");
                        let l_vbody = format!("strcp_vbody_{tag}");
                        let l_vexit = format!("strcp_vexit_{tag}");
                        let l_hdr = format!("strcp_hdr_{tag}");
                        let l_body = format!("strcp_body_{tag}");
                        let l_done = format!("strcp_done_{tag}");
                        writeln!(ctx.ir, "  br label %{l_pre}").unwrap();
                        writeln!(ctx.ir, "{l_pre}:").unwrap();
                        let p_src = ctx.next_tmp();
                        let p_dst = ctx.next_tmp();
                        let p_cnt = ctx.next_tmp();
                        let n_src = ctx.next_tmp();
                        let n_dst = ctx.next_tmp();
                        let n_cnt = ctx.next_tmp();
                        if !addr_is_32 && elems_per_vec >= 2 {
                            let src_ea0 = ctx.next_tmp();
                            let diff = ctx.next_tmp();
                            let c_fwd = ctx.next_tmp();
                            let c_big = ctx.next_tmp();
                            let c_noov = ctx.next_tmp();
                            let c_v1 = ctx.next_tmp();
                            let c_vec = ctx.next_tmp();
                            writeln!(ctx.ir, "  {src_ea0} = add i64 {src_init}, {seg_in}").unwrap();
                            writeln!(ctx.ir, "  {diff} = sub i64 {dst_init}, {src_ea0}").unwrap();
                            writeln!(ctx.ir, "  {c_fwd} = icmp sgt i64 {st_64}, 0").unwrap();
                            writeln!(ctx.ir, "  {c_big} = icmp uge i64 {cnt_init}, {elems_per_vec}").unwrap();
                            // Forward 16B chunk copy is exact iff dst <= src (unsigned wrap >= 16) or dst >= src + 16
                            writeln!(ctx.ir, "  {c_noov} = icmp uge i64 {diff}, 16").unwrap();
                            writeln!(ctx.ir, "  {c_v1} = and i1 {c_fwd}, {c_big}").unwrap();
                            writeln!(ctx.ir, "  {c_vec} = and i1 {c_v1}, {c_noov}").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vec}, label %{l_vhdr}, label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_vhdr}:").unwrap();
                            let vs = ctx.next_tmp();
                            let vd = ctx.next_tmp();
                            let vc = ctx.next_tmp();
                            let nvs = ctx.next_tmp();
                            let nvd = ctx.next_tmp();
                            let nvc = ctx.next_tmp();
                            writeln!(ctx.ir, "  {vs} = phi i64 [ {src_init}, %{l_pre} ], [ {nvs}, %{l_vbody} ]").unwrap();
                            writeln!(ctx.ir, "  {vd} = phi i64 [ {dst_init}, %{l_pre} ], [ {nvd}, %{l_vbody} ]").unwrap();
                            writeln!(ctx.ir, "  {vc} = phi i64 [ {cnt_init}, %{l_pre} ], [ {nvc}, %{l_vbody} ]").unwrap();
                            let c_vgo = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_vgo} = icmp uge i64 {vc}, {elems_per_vec}").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vgo}, label %{l_vbody}, label %{l_vexit}").unwrap();
                            writeln!(ctx.ir, "{l_vbody}:").unwrap();
                            let vea = ctx.next_tmp();
                            let vsp = ctx.next_tmp();
                            let vdp = ctx.next_tmp();
                            let vval = ctx.next_tmp();
                            writeln!(ctx.ir, "  {vea} = add i64 {vs}, {seg_in}").unwrap();
                            writeln!(ctx.ir, "  {vsp} = inttoptr i64 {vea} to ptr").unwrap();
                            writeln!(ctx.ir, "  {vdp} = inttoptr i64 {vd} to ptr").unwrap();
                            writeln!(ctx.ir, "  {vval} = load <16 x i8>, ptr {vsp}, align 1").unwrap();
                            writeln!(ctx.ir, "  store <16 x i8> {vval}, ptr {vdp}, align 1").unwrap();
                            writeln!(ctx.ir, "  {nvs} = add i64 {vs}, 16").unwrap();
                            writeln!(ctx.ir, "  {nvd} = add i64 {vd}, 16").unwrap();
                            writeln!(ctx.ir, "  {nvc} = sub i64 {vc}, {elems_per_vec}").unwrap();
                            writeln!(ctx.ir, "  br label %{l_vhdr}").unwrap();
                            writeln!(ctx.ir, "{l_vexit}:").unwrap();
                            if !ctx.opts.has_volatile_metadata {
                                writeln!(ctx.ir, "  fence acq_rel").unwrap();
                            }
                            writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_src} = phi i64 [ {src_init}, %{l_pre} ], [ {vs}, %{l_vexit} ], [ {n_src}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_dst} = phi i64 [ {dst_init}, %{l_pre} ], [ {vd}, %{l_vexit} ], [ {n_dst}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {vc}, %{l_vexit} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        } else {
                            writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_src} = phi i64 [ {src_init}, %{l_pre} ], [ {n_src}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_dst} = phi i64 [ {dst_init}, %{l_pre} ], [ {n_dst}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        }
                        let c_go = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c_go} = icmp ne i64 {p_cnt}, 0").unwrap();
                        writeln!(ctx.ir, "  br i1 {c_go}, label %{l_body}, label %{l_done}").unwrap();
                        writeln!(ctx.ir, "{l_body}:").unwrap();
                        let ea = ctx.next_tmp();
                        let sp = ctx.next_tmp();
                        let dp = ctx.next_tmp();
                        let lv = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ea} = add i64 {p_src}, {seg_in}").unwrap();
                        writeln!(ctx.ir, "  {sp} = inttoptr i64 {ea} to ptr").unwrap();
                        writeln!(ctx.ir, "  {dp} = inttoptr i64 {p_dst} to ptr").unwrap();
                        writeln!(ctx.ir, "  {lv} = load i{mem_bits}, ptr {sp}, align 1").unwrap();
                        writeln!(ctx.ir, "  store i{mem_bits} {lv}, ptr {dp}, align 1").unwrap();
                        if addr_is_32 {
                            let sr = ctx.next_tmp();
                            let dr = ctx.next_tmp();
                            writeln!(ctx.ir, "  {sr} = add i64 {p_src}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_src} = and i64 {sr}, 4294967295").unwrap();
                            writeln!(ctx.ir, "  {dr} = add i64 {p_dst}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_dst} = and i64 {dr}, 4294967295").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {n_src} = add i64 {p_src}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_dst} = add i64 {p_dst}, {st_64}").unwrap();
                        }
                        writeln!(ctx.ir, "  {n_cnt} = sub i64 {p_cnt}, 1").unwrap();
                        writeln!(ctx.ir, "  br label %{l_hdr}").unwrap();
                        writeln!(ctx.ir, "{l_done}:").unwrap();
                        ctx.store_res(iid, 0, &p_src);
                        ctx.store_res(iid, 1, &p_dst);
                        ctx.store_res(iid, 2, &p_cnt);
                    }

                    Opcode::StringScan => {
                        let scan = StringScanAccess::decode(aux).ok_or_else(|| format!("bad StringScanAccess {aux:#x}"))?;
                        let mem_bytes = ctx.sb.memory_access(scan.memory()).map(|a| a.size().bytes() as u32).unwrap_or(1);
                        let mem_bits = (mem_bytes * 8).clamp(8, 64);
                        let ty = format!("i{mem_bits}");
                        let shift_bits = match mem_bytes { 1 => 0, 2 => 8, 4 => 16, _ => 24 };
                        let addr_in = ctx.load_val(ops[0]);
                        let val_in = ctx.load_val(ops[1]);
                        let cnt_in = ctx.load_val(ops[2]);
                        let step_in = ctx.load_val(ops[3]);
                        let addr_is_32 = ctx.sb.value(ops[0]).map(|v| v.ty() == Type::I32).unwrap_or(false);
                        let addr_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {addr_in}, 4294967295").unwrap();
                            m
                        } else { addr_in };
                        let cnt_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {cnt_in}, 4294967295").unwrap();
                            m
                        } else { cnt_in };
                        let val_t = ctx.trunc_to(&val_in, mem_bits);
                        let st_sh = ctx.next_tmp();
                        let st_b = ctx.next_tmp();
                        let st_64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {st_sh} = lshr i64 {step_in}, {shift_bits}").unwrap();
                        writeln!(ctx.ir, "  {st_b} = trunc i64 {st_sh} to i8").unwrap();
                        writeln!(ctx.ir, "  {st_64} = sext i8 {st_b} to i64").unwrap();
                        let uid = ctx.next_tmp();
                        let tag = &uid[1..];
                        let l_pre = format!("strsc_pre_{tag}");
                        let l_vpre = format!("strsc_vpre_{tag}");
                        let l_vhdr = format!("strsc_vhdr_{tag}");
                        let l_vbody = format!("strsc_vbody_{tag}");
                        let l_vstep = format!("strsc_vstep_{tag}");
                        let l_hdr = format!("strsc_hdr_{tag}");
                        let l_body = format!("strsc_body_{tag}");
                        let l_done = format!("strsc_done_{tag}");
                        writeln!(ctx.ir, "  br label %{l_pre}").unwrap();
                        writeln!(ctx.ir, "{l_pre}:").unwrap();
                        let p_addr = ctx.next_tmp();
                        let p_cnt = ctx.next_tmp();
                        let n_addr = ctx.next_tmp();
                        let n_cnt = ctx.next_tmp();
                        let c0 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c0} = icmp ne i64 {cnt_init}, 0").unwrap();
                        if !addr_is_32 && mem_bytes == 1 && matches!(scan.repeat(), StringRepeat::WhileNotEqual | StringRepeat::WhileEqual) {
                            let l_nz = format!("strsc_nz_{tag}");
                            writeln!(ctx.ir, "  br i1 {c0}, label %{l_nz}, label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_nz}:").unwrap();
                            let c_fwd = ctx.next_tmp();
                            let c_big = ctx.next_tmp();
                            let c_vec = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_fwd} = icmp sgt i64 {st_64}, 0").unwrap();
                            // Strictly > 16 so the scalar tail ALWAYS executes at least 1 byte
                            // and produces 100% exact final NZCV/PF/AF flags.
                            writeln!(ctx.ir, "  {c_big} = icmp ugt i64 {cnt_init}, 16").unwrap();
                            writeln!(ctx.ir, "  {c_vec} = and i1 {c_fwd}, {c_big}").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vec}, label %{l_vpre}, label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_vpre}:").unwrap();
                            let v_ins = ctx.next_tmp();
                            let v_splat = ctx.next_tmp();
                            writeln!(ctx.ir, "  {v_ins} = insertelement <16 x i8> poison, i8 {val_t}, i32 0").unwrap();
                            writeln!(ctx.ir, "  {v_splat} = shufflevector <16 x i8> {v_ins}, <16 x i8> poison, <16 x i32> zeroinitializer").unwrap();
                            writeln!(ctx.ir, "  br label %{l_vhdr}").unwrap();
                            writeln!(ctx.ir, "{l_vhdr}:").unwrap();
                            let va = ctx.next_tmp();
                            let vc = ctx.next_tmp();
                            let nva = ctx.next_tmp();
                            let nvc = ctx.next_tmp();
                            writeln!(ctx.ir, "  {va} = phi i64 [ {addr_init}, %{l_vpre} ], [ {nva}, %{l_vstep} ]").unwrap();
                            writeln!(ctx.ir, "  {vc} = phi i64 [ {cnt_init}, %{l_vpre} ], [ {nvc}, %{l_vstep} ]").unwrap();
                            let c_vgo = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c_vgo} = icmp ugt i64 {vc}, 16").unwrap();
                            writeln!(ctx.ir, "  br i1 {c_vgo}, label %{l_vbody}, label %{l_hdr}").unwrap();
                            writeln!(ctx.ir, "{l_vbody}:").unwrap();
                            let vp = ctx.next_tmp();
                            let vv = ctx.next_tmp();
                            let vcmp = ctx.next_tmp();
                            let vbits = ctx.next_tmp();
                            let vstop = ctx.next_tmp();
                            writeln!(ctx.ir, "  {vp} = inttoptr i64 {va} to ptr").unwrap();
                            writeln!(ctx.ir, "  {vv} = load <16 x i8>, ptr {vp}, align 1").unwrap();
                            let cmp_pred = if matches!(scan.repeat(), StringRepeat::WhileNotEqual) { "eq" } else { "ne" };
                            writeln!(ctx.ir, "  {vcmp} = icmp {cmp_pred} <16 x i8> {vv}, {v_splat}").unwrap();
                            writeln!(ctx.ir, "  {vbits} = bitcast <16 x i1> {vcmp} to i16").unwrap();
                            writeln!(ctx.ir, "  {vstop} = icmp ne i16 {vbits}, 0").unwrap();
                            writeln!(ctx.ir, "  br i1 {vstop}, label %{l_hdr}, label %{l_vstep}").unwrap();
                            writeln!(ctx.ir, "{l_vstep}:").unwrap();
                            writeln!(ctx.ir, "  {nva} = add i64 {va}, 16").unwrap();
                            writeln!(ctx.ir, "  {nvc} = sub i64 {vc}, 16").unwrap();
                            writeln!(ctx.ir, "  br label %{l_vhdr}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_addr} = phi i64 [ {addr_init}, %{l_nz} ], [ {va}, %{l_vhdr} ], [ {va}, %{l_vbody} ], [ {n_addr}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_nz} ], [ {vc}, %{l_vhdr} ], [ {vc}, %{l_vbody} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        } else {
                            writeln!(ctx.ir, "  br i1 {c0}, label %{l_hdr}, label %{l_done}").unwrap();
                            writeln!(ctx.ir, "{l_hdr}:").unwrap();
                            writeln!(ctx.ir, "  {p_addr} = phi i64 [ {addr_init}, %{l_pre} ], [ {n_addr}, %{l_body} ]").unwrap();
                            writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        }
                        writeln!(ctx.ir, "  br label %{l_body}").unwrap();
                        writeln!(ctx.ir, "{l_body}:").unwrap();
                        let ap = ctx.next_tmp();
                        let mv = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ap} = inttoptr i64 {p_addr} to ptr").unwrap();
                        writeln!(ctx.ir, "  {mv} = load {ty}, ptr {ap}, align 1").unwrap();
                        let usub = ctx.next_tmp();
                        let ssub = ctx.next_tmp();
                        let diff = ctx.next_tmp();
                        let borrow = ctx.next_tmp();
                        let arm_c = ctx.next_tmp();
                        let of = ctx.next_tmp();
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {usub} = call {{{ty}, i1}} @llvm.usub.with.overflow.{ty}({ty} {val_t}, {ty} {mv})").unwrap();
                        writeln!(ctx.ir, "  {ssub} = call {{{ty}, i1}} @llvm.ssub.with.overflow.{ty}({ty} {val_t}, {ty} {mv})").unwrap();
                        writeln!(ctx.ir, "  {diff} = extractvalue {{{ty}, i1}} {usub}, 0").unwrap();
                        writeln!(ctx.ir, "  {borrow} = extractvalue {{{ty}, i1}} {usub}, 1").unwrap();
                        writeln!(ctx.ir, "  {arm_c} = xor i1 {borrow}, true").unwrap();
                        writeln!(ctx.ir, "  {of} = extractvalue {{{ty}, i1}} {ssub}, 1").unwrap();
                        writeln!(ctx.ir, "  {nf} = icmp slt {ty} {diff}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq {ty} {diff}, 0").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, &arm_c, &of);
                        ctx.store_nzcv(&packed, None);
                        let d64 = ctx.zext_from(&diff, mem_bits);
                        let m64 = ctx.zext_from(&mv, mem_bits);
                        let x1 = ctx.next_tmp();
                        let x2 = ctx.next_tmp();
                        let afv = ctx.next_tmp();
                        writeln!(ctx.ir, "  store i64 {d64}, ptr %pf, align 8").unwrap();
                        writeln!(ctx.ir, "  {x1} = xor i64 {val_in}, {m64}").unwrap();
                        writeln!(ctx.ir, "  {x2} = xor i64 {x1}, {d64}").unwrap();
                        writeln!(ctx.ir, "  {afv} = and i64 {x2}, 16").unwrap();
                        writeln!(ctx.ir, "  store i64 {afv}, ptr %af, align 8").unwrap();
                        if addr_is_32 {
                            let ar = ctx.next_tmp();
                            writeln!(ctx.ir, "  {ar} = add i64 {p_addr}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_addr} = and i64 {ar}, 4294967295").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {n_addr} = add i64 {p_addr}, {st_64}").unwrap();
                        }
                        writeln!(ctx.ir, "  {n_cnt} = sub i64 {p_cnt}, 1").unwrap();
                        let c_nz = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c_nz} = icmp ne i64 {n_cnt}, 0").unwrap();
                        let c_cont = match scan.repeat() {
                            StringRepeat::WhileEqual => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = and i1 {c_nz}, {zf}").unwrap();
                                t
                            }
                            StringRepeat::WhileNotEqual => {
                                let nzf = ctx.next_tmp();
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {nzf} = xor i1 {zf}, true").unwrap();
                                writeln!(ctx.ir, "  {t} = and i1 {c_nz}, {nzf}").unwrap();
                                t
                            }
                            StringRepeat::None => "false".to_string(),
                        };
                        writeln!(ctx.ir, "  br i1 {c_cont}, label %{l_hdr}, label %{l_done}").unwrap();
                        writeln!(ctx.ir, "{l_done}:").unwrap();
                        let out_addr = ctx.next_tmp();
                        let out_cnt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out_addr} = phi i64 [ {addr_init}, %{l_pre} ], [ {n_addr}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  {out_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        ctx.store_res(iid, 0, &out_addr);
                        ctx.store_res(iid, 1, &out_cnt);
                    }

                    Opcode::StringCompare => {
                        let cmp = StringCompareAccess::decode(aux).ok_or_else(|| format!("bad StringCompareAccess {aux:#x}"))?;
                        let mem_bytes = ctx.sb.memory_access(cmp.memory()).map(|a| a.size().bytes() as u32).unwrap_or(1);
                        let mem_bits = (mem_bytes * 8).clamp(8, 64);
                        let ty = format!("i{mem_bits}");
                        let shift_bits = match mem_bytes { 1 => 0, 2 => 8, 4 => 16, _ => 24 };
                        let src_in = ctx.load_val(ops[0]);
                        let dst_in = ctx.load_val(ops[1]);
                        let cnt_in = ctx.load_val(ops[2]);
                        let step_in = ctx.load_val(ops[3]);
                        let seg_in = ctx.load_val(ops[4]);
                        let addr_is_32 = ctx.sb.value(ops[0]).map(|v| v.ty() == Type::I32).unwrap_or(false);
                        let src_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {src_in}, 4294967295").unwrap();
                            m
                        } else { src_in };
                        let dst_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {dst_in}, 4294967295").unwrap();
                            m
                        } else { dst_in };
                        let cnt_init = if addr_is_32 {
                            let m = ctx.next_tmp();
                            writeln!(ctx.ir, "  {m} = and i64 {cnt_in}, 4294967295").unwrap();
                            m
                        } else { cnt_in };
                        let st_sh = ctx.next_tmp();
                        let st_b = ctx.next_tmp();
                        let st_64 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {st_sh} = lshr i64 {step_in}, {shift_bits}").unwrap();
                        writeln!(ctx.ir, "  {st_b} = trunc i64 {st_sh} to i8").unwrap();
                        writeln!(ctx.ir, "  {st_64} = sext i8 {st_b} to i64").unwrap();
                        let uid = ctx.next_tmp();
                        let tag = &uid[1..];
                        let l_pre = format!("strcm_pre_{tag}");
                        let l_hdr = format!("strcm_hdr_{tag}");
                        let l_body = format!("strcm_body_{tag}");
                        let l_done = format!("strcm_done_{tag}");
                        writeln!(ctx.ir, "  br label %{l_pre}").unwrap();
                        writeln!(ctx.ir, "{l_pre}:").unwrap();
                        let c0 = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c0} = icmp ne i64 {cnt_init}, 0").unwrap();
                        writeln!(ctx.ir, "  br i1 {c0}, label %{l_hdr}, label %{l_done}").unwrap();
                        writeln!(ctx.ir, "{l_hdr}:").unwrap();
                        let p_src = ctx.next_tmp();
                        let p_dst = ctx.next_tmp();
                        let p_cnt = ctx.next_tmp();
                        let n_src = ctx.next_tmp();
                        let n_dst = ctx.next_tmp();
                        let n_cnt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {p_src} = phi i64 [ {src_init}, %{l_pre} ], [ {n_src}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  {p_dst} = phi i64 [ {dst_init}, %{l_pre} ], [ {n_dst}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  {p_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  br label %{l_body}").unwrap();
                        writeln!(ctx.ir, "{l_body}:").unwrap();
                        let ea = ctx.next_tmp();
                        let sp = ctx.next_tmp();
                        let dp = ctx.next_tmp();
                        let lv = ctx.next_tmp();
                        let rv = ctx.next_tmp();
                        writeln!(ctx.ir, "  {ea} = add i64 {p_src}, {seg_in}").unwrap();
                        writeln!(ctx.ir, "  {sp} = inttoptr i64 {ea} to ptr").unwrap();
                        writeln!(ctx.ir, "  {dp} = inttoptr i64 {p_dst} to ptr").unwrap();
                        writeln!(ctx.ir, "  {lv} = load {ty}, ptr {sp}, align 1").unwrap();
                        writeln!(ctx.ir, "  {rv} = load {ty}, ptr {dp}, align 1").unwrap();
                        let usub = ctx.next_tmp();
                        let ssub = ctx.next_tmp();
                        let diff = ctx.next_tmp();
                        let borrow = ctx.next_tmp();
                        let arm_c = ctx.next_tmp();
                        let of = ctx.next_tmp();
                        let nf = ctx.next_tmp();
                        let zf = ctx.next_tmp();
                        writeln!(ctx.ir, "  {usub} = call {{{ty}, i1}} @llvm.usub.with.overflow.{ty}({ty} {lv}, {ty} {rv})").unwrap();
                        writeln!(ctx.ir, "  {ssub} = call {{{ty}, i1}} @llvm.ssub.with.overflow.{ty}({ty} {lv}, {ty} {rv})").unwrap();
                        writeln!(ctx.ir, "  {diff} = extractvalue {{{ty}, i1}} {usub}, 0").unwrap();
                        writeln!(ctx.ir, "  {borrow} = extractvalue {{{ty}, i1}} {usub}, 1").unwrap();
                        writeln!(ctx.ir, "  {arm_c} = xor i1 {borrow}, true").unwrap();
                        writeln!(ctx.ir, "  {of} = extractvalue {{{ty}, i1}} {ssub}, 1").unwrap();
                        writeln!(ctx.ir, "  {nf} = icmp slt {ty} {diff}, 0").unwrap();
                        writeln!(ctx.ir, "  {zf} = icmp eq {ty} {diff}, 0").unwrap();
                        let packed = ctx.emit_nzcv_pack(&nf, &zf, &arm_c, &of);
                        ctx.store_nzcv(&packed, None);
                        let d64 = ctx.zext_from(&diff, mem_bits);
                        let l64 = ctx.zext_from(&lv, mem_bits);
                        let r64 = ctx.zext_from(&rv, mem_bits);
                        let x1 = ctx.next_tmp();
                        let x2 = ctx.next_tmp();
                        let afv = ctx.next_tmp();
                        writeln!(ctx.ir, "  store i64 {d64}, ptr %pf, align 8").unwrap();
                        writeln!(ctx.ir, "  {x1} = xor i64 {l64}, {r64}").unwrap();
                        writeln!(ctx.ir, "  {x2} = xor i64 {x1}, {d64}").unwrap();
                        writeln!(ctx.ir, "  {afv} = and i64 {x2}, 16").unwrap();
                        writeln!(ctx.ir, "  store i64 {afv}, ptr %af, align 8").unwrap();
                        if addr_is_32 {
                            let sr = ctx.next_tmp();
                            let dr = ctx.next_tmp();
                            writeln!(ctx.ir, "  {sr} = add i64 {p_src}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_src} = and i64 {sr}, 4294967295").unwrap();
                            writeln!(ctx.ir, "  {dr} = add i64 {p_dst}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_dst} = and i64 {dr}, 4294967295").unwrap();
                        } else {
                            writeln!(ctx.ir, "  {n_src} = add i64 {p_src}, {st_64}").unwrap();
                            writeln!(ctx.ir, "  {n_dst} = add i64 {p_dst}, {st_64}").unwrap();
                        }
                        writeln!(ctx.ir, "  {n_cnt} = sub i64 {p_cnt}, 1").unwrap();
                        let c_nz = ctx.next_tmp();
                        writeln!(ctx.ir, "  {c_nz} = icmp ne i64 {n_cnt}, 0").unwrap();
                        let c_cont = match cmp.repeat() {
                            StringRepeat::WhileEqual => {
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {t} = and i1 {c_nz}, {zf}").unwrap();
                                t
                            }
                            StringRepeat::WhileNotEqual => {
                                let nzf = ctx.next_tmp();
                                let t = ctx.next_tmp();
                                writeln!(ctx.ir, "  {nzf} = xor i1 {zf}, true").unwrap();
                                writeln!(ctx.ir, "  {t} = and i1 {c_nz}, {nzf}").unwrap();
                                t
                            }
                            StringRepeat::None => "false".to_string(),
                        };
                        writeln!(ctx.ir, "  br i1 {c_cont}, label %{l_hdr}, label %{l_done}").unwrap();
                        writeln!(ctx.ir, "{l_done}:").unwrap();
                        let out_src = ctx.next_tmp();
                        let out_dst = ctx.next_tmp();
                        let out_cnt = ctx.next_tmp();
                        writeln!(ctx.ir, "  {out_src} = phi i64 [ {src_init}, %{l_pre} ], [ {n_src}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  {out_dst} = phi i64 [ {dst_init}, %{l_pre} ], [ {n_dst}, %{l_body} ]").unwrap();
                        writeln!(ctx.ir, "  {out_cnt} = phi i64 [ {cnt_init}, %{l_pre} ], [ {n_cnt}, %{l_body} ]").unwrap();
                        ctx.store_res(iid, 0, &out_src);
                        ctx.store_res(iid, 1, &out_dst);
                        ctx.store_res(iid, 2, &out_cnt);
                    }

        _ => return Ok(false),
    }
    Ok(true)
}
