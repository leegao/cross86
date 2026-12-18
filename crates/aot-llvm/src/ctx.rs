use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use aarch64_ir::{
    IntegerSize, MemoryOffset, MemoryOperand, NzcvCondition, Opcode, StateSlot, SuperBlock, Type,
    ValueId,
};

use crate::{SuperBlockMetadata, TranslateOptions};

pub(crate) fn type_bits(ty: Type) -> u32 {
    match ty {
        Type::I8 => 8,
        Type::I16 => 16,
        Type::I32 => 32,
        Type::I64 | Type::Address32 | Type::Address64 => 64,
        _ => 64,
    }
}

pub(crate) fn int_size_bits(sz: IntegerSize) -> u32 {
    match sz {
        IntegerSize::I8 => 8,
        IntegerSize::I16 => 16,
        IntegerSize::I32 => 32,
        IntegerSize::I64 => 64,
    }
}

pub(crate) fn icmp_pred(cc: NzcvCondition) -> &'static str {
    match cc {
        NzcvCondition::Equal => "eq",
        NzcvCondition::NotEqual => "ne",
        NzcvCondition::CarrySet => "uge",
        NzcvCondition::CarryClear => "ult",
        NzcvCondition::Higher => "ugt",
        NzcvCondition::LowerOrSame => "ule",
        NzcvCondition::GreaterOrEqual => "sge",
        NzcvCondition::Less => "slt",
        NzcvCondition::Greater => "sgt",
        NzcvCondition::LessOrEqual => "sle",
        _ => "ne",
    }
}

#[derive(Clone, Debug)]
pub(crate) enum LastNzcvFlags {
    Sub { w: u32, a: String, b: String, res: String },
    Add { w: u32, res: String, cf: String, of: String },
    And { w: u32, res: String },
}

pub(crate) struct LlvmEmitCtx<'a> {
    pub ir: String,
    pub sb: &'a SuperBlock,
    pub opts: TranslateOptions,
    pub spec: &'a aot_cfg::FastAbiSpec,
    pub meta: &'a SuperBlockMetadata,
    pub ret_ty: String,
    pub touched_xmm: [bool; 16],
    pub val_slots: BTreeMap<u32, (String, bool)>,
    pub ip_to_bb_idx: BTreeMap<u64, usize>,
    pub last_flags: Option<LastNzcvFlags>,
    pub cond_write_gprs: u16,
    pub cond_write_xmms: u16,
    pub entry_rva: u32,
    tmp_id: Cell<usize>,
}

impl<'a> LlvmEmitCtx<'a> {
    pub fn new(
        sb: &'a SuperBlock,
        opts: TranslateOptions,
        spec: &'a aot_cfg::FastAbiSpec,
        meta: &'a SuperBlockMetadata,
    ) -> Self {
        let mut touched_xmm = [false; 16];
        for (_, inst) in sb.instructions() {
            if matches!(inst.opcode(), Opcode::ReadState | Opcode::WriteState) {
                if let Some(StateSlot::Vector(r)) = StateSlot::decode(inst.aux()) {
                    if (r as usize) < 16 {
                        touched_xmm[r as usize] = true;
                    }
                }
            }
        }
        for &r in spec.param_xmms.iter().chain(spec.ret_xmms.iter()) {
            if (r as usize) < 16 {
                touched_xmm[r as usize] = true;
            }
        }
        for r in 0u8..16 {
            if (spec.local_ssa_xmms & (1u16 << r)) != 0 {
                touched_xmm[r as usize] = true;
            }
        }

        let mut ip_to_bb_idx: BTreeMap<u64, usize> = BTreeMap::new();
        for (bb_id, blk) in sb.blocks() {
            let src = blk.entry_source().or_else(|| {
                sb.block_instructions(bb_id)
                    .and_then(|mut it| it.next())
                    .and_then(|iid| sb.instruction(iid))
                    .and_then(|inst| inst.source())
            });
            if let Some(src) = src {
                if let Some(info) = sb.source(src) {
                    ip_to_bb_idx.entry(info.ip()).or_insert(bb_id.index());
                }
            }
        }

        let ret_ty = crate::abi::fast_abi_ret_type_ex(spec, opts.v2_deopt);
        let mut param_g_mask = 0u16;
        for &g in &spec.param_gprs {
            if g < 16 { param_g_mask |= 1u16 << g; }
        }
        let mut param_x_mask = 0u16;
        for &r in &spec.param_xmms {
            if r < 16 { param_x_mask |= 1u16 << r; }
        }
        let ctx_load_g = if spec.needs_ctx_ptr { spec.ctx_param_gprs & spec.local_ssa_gprs } else { 0 };
        let ctx_load_x = if spec.needs_ctx_ptr { spec.ctx_param_xmms & spec.local_ssa_xmms } else { 0 };
        let cond_write_gprs = if opts.v2_deopt {
            (spec.local_ssa_gprs & spec.write_gprs) & !(param_g_mask | ctx_load_g | spec.static_dirty_gprs)
        } else {
            0
        };
        let cond_write_xmms = if opts.v2_deopt {
            (spec.local_ssa_xmms & spec.write_xmms) & !(param_x_mask | ctx_load_x | spec.static_dirty_xmms)
        } else {
            0
        };
        let entry_guest_ip = sb.blocks().next()
            .and_then(|(_, b)| b.entry_source())
            .and_then(|s| sb.source(s))
            .map(|i| i.ip())
            .unwrap_or(0);
        let entry_rva = entry_guest_ip.wrapping_sub(meta.image_base) as u32;
        Self {
            ir: String::new(),
            sb,
            opts,
            spec,
            meta,
            ret_ty,
            touched_xmm,
            val_slots: BTreeMap::new(),
            ip_to_bb_idx,
            last_flags: None,
            cond_write_gprs,
            cond_write_xmms,
            entry_rva,
            tmp_id: Cell::new(0),
        }
    }

    pub fn next_tmp(&self) -> String {
        let n = self.tmp_id.get() + 1;
        self.tmp_id.set(n);
        format!("%t{n}")
    }

    pub fn val_is_vec(&self, v: ValueId) -> bool {
        let resolved = self.sb.resolve_alias(v).unwrap_or(v);
        self.val_slots
            .get(&resolved.raw().get())
            .map(|(_, iv)| *iv)
            .unwrap_or_else(|| {
                self.sb
                    .value(v)
                    .map(|val| val.ty() == Type::V128)
                    .unwrap_or(false)
            })
    }

    pub fn val_bits(&self, v: ValueId) -> u32 {
        self.sb.value(v).map(|val| type_bits(val.ty())).unwrap_or(64)
    }

    pub fn load_val(&mut self, v: ValueId) -> String {
        let resolved = self.sb.resolve_alias(v).unwrap_or(v);
        let raw = resolved.raw().get();
        let t = self.next_tmp();
        if let Some((slot, is_vec)) = self.val_slots.get(&raw).cloned() {
            if is_vec {
                let vt = self.next_tmp();
                writeln!(self.ir, "  {vt} = load <2 x i64>, ptr {slot}, align 16").unwrap();
                writeln!(self.ir, "  {t} = extractelement <2 x i64> {vt}, i32 0").unwrap();
            } else {
                writeln!(self.ir, "  {t} = load i64, ptr {slot}, align 8").unwrap();
            }
        } else {
            writeln!(self.ir, "  {t} = add i64 0, 0").unwrap();
        }
        t
    }

    pub fn load_vec(&mut self, v: ValueId) -> String {
        let resolved = self.sb.resolve_alias(v).unwrap_or(v);
        let raw = resolved.raw().get();
        let t = self.next_tmp();
        if let Some((slot, is_vec)) = self.val_slots.get(&raw).cloned() {
            if is_vec {
                writeln!(self.ir, "  {t} = load <2 x i64>, ptr {slot}, align 16").unwrap();
            } else {
                let sv = self.next_tmp();
                writeln!(self.ir, "  {sv} = load i64, ptr {slot}, align 8").unwrap();
                writeln!(
                    self.ir,
                    "  {t} = insertelement <2 x i64> zeroinitializer, i64 {sv}, i32 0"
                )
                .unwrap();
            }
        } else {
            writeln!(self.ir, "  {t} = bitcast i128 0 to <2 x i64>").unwrap();
        }
        t
    }

    pub fn store_res(&mut self, iid: aarch64_ir::InstId, idx: u16, ssa: &str) {
        if let Some(vid) = self.sb.result_id(iid, idx) {
            let raw = vid.raw().get();
            if let Some((slot, is_vec)) = self.val_slots.get(&raw).cloned() {
                if is_vec {
                    let vt = self.next_tmp();
                    writeln!(
                        self.ir,
                        "  {vt} = insertelement <2 x i64> zeroinitializer, i64 {ssa}, i32 0"
                    )
                    .unwrap();
                    writeln!(self.ir, "  store <2 x i64> {vt}, ptr {slot}, align 16").unwrap();
                } else {
                    writeln!(self.ir, "  store i64 {ssa}, ptr {slot}, align 8").unwrap();
                }
            }
        }
    }

    pub fn store_vec_res(&mut self, iid: aarch64_ir::InstId, idx: u16, ssa: &str) {
        if let Some(vid) = self.sb.result_id(iid, idx) {
            let raw = vid.raw().get();
            if let Some((slot, is_vec)) = self.val_slots.get(&raw).cloned() {
                if is_vec {
                    writeln!(self.ir, "  store <2 x i64> {ssa}, ptr {slot}, align 16").unwrap();
                } else {
                    let st = self.next_tmp();
                    writeln!(self.ir, "  {st} = extractelement <2 x i64> {ssa}, i32 0").unwrap();
                    writeln!(self.ir, "  store i64 {st}, ptr {slot}, align 8").unwrap();
                }
            }
        }
    }

    pub fn trunc_to(&mut self, v: &str, w: u32) -> String {
        if w < 64 {
            let t = self.next_tmp();
            writeln!(self.ir, "  {t} = trunc i64 {v} to i{w}").unwrap();
            t
        } else {
            v.to_string()
        }
    }

    pub fn zext_from(&mut self, v: &str, w: u32) -> String {
        if w < 64 {
            let t = self.next_tmp();
            writeln!(self.ir, "  {t} = zext i{w} {v} to i64").unwrap();
            t
        } else {
            v.to_string()
        }
    }

    pub fn emit_nzcv_pack(&mut self, n: &str, z: &str, c: &str, v: &str) -> String {
        let n64 = self.next_tmp();
        let z64 = self.next_tmp();
        let c64 = self.next_tmp();
        let v64 = self.next_tmp();
        let ns = self.next_tmp();
        let zs = self.next_tmp();
        let cs = self.next_tmp();
        let vs = self.next_tmp();
        let o1 = self.next_tmp();
        let o2 = self.next_tmp();
        let o3 = self.next_tmp();
        writeln!(self.ir, "  {n64} = zext i1 {n} to i64").unwrap();
        writeln!(self.ir, "  {z64} = zext i1 {z} to i64").unwrap();
        writeln!(self.ir, "  {c64} = zext i1 {c} to i64").unwrap();
        writeln!(self.ir, "  {v64} = zext i1 {v} to i64").unwrap();
        writeln!(self.ir, "  {ns} = shl i64 {n64}, 31").unwrap();
        writeln!(self.ir, "  {zs} = shl i64 {z64}, 30").unwrap();
        writeln!(self.ir, "  {cs} = shl i64 {c64}, 29").unwrap();
        writeln!(self.ir, "  {vs} = shl i64 {v64}, 28").unwrap();
        writeln!(self.ir, "  {o1} = or i64 {ns}, {zs}").unwrap();
        writeln!(self.ir, "  {o2} = or i64 {cs}, {vs}").unwrap();
        writeln!(self.ir, "  {o3} = or i64 {o1}, {o2}").unwrap();
        o3
    }

    /// B8: Store to `%nzcv` while recording/clearing the per-block exact comparison source.
    pub fn store_nzcv(&mut self, val: &str, hint: Option<LastNzcvFlags>) {
        writeln!(self.ir, "  store i64 {val}, ptr %nzcv, align 8").unwrap();
        self.last_flags = hint;
    }

    pub fn eval_nzcv_cond(&mut self, cc: NzcvCondition) -> String {
        // B8: Direct `icmp` fusion for `SubWithFlags`/`SubNzcv` and `AndWithFlags`/`TestNz`/`TestZ`.
        // Prevents LLVM InstCombine from failing to fold `((a - b) < 0) ^ ssub.with.overflow(a, b)`
        // back into `icmp slt/sgt/sle/sge`, turning 8-10 insn flag chains into a single `cmp + b.cc`.
        if let Some(hint) = self.last_flags.clone() {
            match hint {
                LastNzcvFlags::Sub { w, a, b, res: diff } => {
                    match cc {
                        NzcvCondition::Minus => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp slt i{w} {diff}, 0").unwrap();
                            return r;
                        }
                        NzcvCondition::Plus => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp sge i{w} {diff}, 0").unwrap();
                            return r;
                        }
                        _ => {
                            let pred = match cc {
                                NzcvCondition::Equal => Some("eq"),
                                NzcvCondition::NotEqual => Some("ne"),
                                NzcvCondition::CarrySet => Some("uge"),
                                NzcvCondition::CarryClear => Some("ult"),
                                NzcvCondition::Higher => Some("ugt"),
                                NzcvCondition::LowerOrSame => Some("ule"),
                                NzcvCondition::GreaterOrEqual => Some("sge"),
                                NzcvCondition::Less => Some("slt"),
                                NzcvCondition::Greater => Some("sgt"),
                                NzcvCondition::LessOrEqual => Some("sle"),
                                _ => None,
                            };
                            if let Some(p) = pred {
                                let res = self.next_tmp();
                                writeln!(self.ir, "  {res} = icmp {p} i{w} {a}, {b}").unwrap();
                                return res;
                            }
                        }
                    }
                }
                LastNzcvFlags::Add { w, res: sum, cf, of } => {
                    match cc {
                        NzcvCondition::Equal => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp eq i{w} {sum}, 0").unwrap();
                            return r;
                        }
                        NzcvCondition::NotEqual => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp ne i{w} {sum}, 0").unwrap();
                            return r;
                        }
                        NzcvCondition::Minus => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp slt i{w} {sum}, 0").unwrap();
                            return r;
                        }
                        NzcvCondition::Plus => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = icmp sge i{w} {sum}, 0").unwrap();
                            return r;
                        }
                        NzcvCondition::CarrySet => return cf,
                        NzcvCondition::CarryClear => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = xor i1 {cf}, true").unwrap();
                            return r;
                        }
                        NzcvCondition::Overflow => return of,
                        NzcvCondition::NotOverflow => {
                            let r = self.next_tmp();
                            writeln!(self.ir, "  {r} = xor i1 {of}, true").unwrap();
                            return r;
                        }
                        _ => {}
                    }
                }
                LastNzcvFlags::And { w, res: v } => {
                    let pred = match cc {
                        NzcvCondition::Equal => Some("eq"),
                        NzcvCondition::NotEqual => Some("ne"),
                        NzcvCondition::Minus | NzcvCondition::Less => Some("slt"),
                        NzcvCondition::Plus | NzcvCondition::GreaterOrEqual => Some("sge"),
                        NzcvCondition::Greater => Some("sgt"),
                        NzcvCondition::LessOrEqual => Some("sle"),
                        _ => None,
                    };
                    if let Some(p) = pred {
                        let res = self.next_tmp();
                        writeln!(self.ir, "  {res} = icmp {p} i{w} {v}, 0").unwrap();
                        return res;
                    }
                }
            }
        }
        let f = self.next_tmp();
        writeln!(self.ir, "  {f} = load i64, ptr %nzcv, align 8").unwrap();
        let nb = self.next_tmp();
        let n1 = self.next_tmp();
        let zb = self.next_tmp();
        let z1 = self.next_tmp();
        let cb = self.next_tmp();
        let c1 = self.next_tmp();
        let vb = self.next_tmp();
        let v1 = self.next_tmp();
        writeln!(self.ir, "  {nb} = lshr i64 {f}, 31").unwrap();
        writeln!(self.ir, "  {n1} = trunc i64 {nb} to i1").unwrap();
        writeln!(self.ir, "  {zb} = lshr i64 {f}, 30").unwrap();
        writeln!(self.ir, "  {z1} = trunc i64 {zb} to i1").unwrap();
        writeln!(self.ir, "  {cb} = lshr i64 {f}, 29").unwrap();
        writeln!(self.ir, "  {c1} = trunc i64 {cb} to i1").unwrap();
        writeln!(self.ir, "  {vb} = lshr i64 {f}, 28").unwrap();
        writeln!(self.ir, "  {v1} = trunc i64 {vb} to i1").unwrap();
        let res = self.next_tmp();
        match cc {
            NzcvCondition::Equal => writeln!(self.ir, "  {res} = or i1 {z1}, false").unwrap(),
            NzcvCondition::NotEqual => writeln!(self.ir, "  {res} = xor i1 {z1}, true").unwrap(),
            NzcvCondition::CarrySet => writeln!(self.ir, "  {res} = or i1 {c1}, false").unwrap(),
            NzcvCondition::CarryClear => writeln!(self.ir, "  {res} = xor i1 {c1}, true").unwrap(),
            NzcvCondition::Minus => writeln!(self.ir, "  {res} = or i1 {n1}, false").unwrap(),
            NzcvCondition::Plus => writeln!(self.ir, "  {res} = xor i1 {n1}, true").unwrap(),
            NzcvCondition::Overflow => writeln!(self.ir, "  {res} = or i1 {v1}, false").unwrap(),
            NzcvCondition::NotOverflow => writeln!(self.ir, "  {res} = xor i1 {v1}, true").unwrap(),
            NzcvCondition::Higher => {
                let nz = self.next_tmp();
                writeln!(self.ir, "  {nz} = xor i1 {z1}, true").unwrap();
                writeln!(self.ir, "  {res} = and i1 {c1}, {nz}").unwrap();
            }
            NzcvCondition::LowerOrSame => {
                let nc = self.next_tmp();
                writeln!(self.ir, "  {nc} = xor i1 {c1}, true").unwrap();
                writeln!(self.ir, "  {res} = or i1 {nc}, {z1}").unwrap();
            }
            NzcvCondition::GreaterOrEqual => {
                writeln!(self.ir, "  {res} = icmp eq i1 {n1}, {v1}").unwrap();
            }
            NzcvCondition::Less => {
                writeln!(self.ir, "  {res} = icmp ne i1 {n1}, {v1}").unwrap();
            }
            NzcvCondition::Greater => {
                let nz = self.next_tmp();
                let eq = self.next_tmp();
                writeln!(self.ir, "  {nz} = xor i1 {z1}, true").unwrap();
                writeln!(self.ir, "  {eq} = icmp eq i1 {n1}, {v1}").unwrap();
                writeln!(self.ir, "  {res} = and i1 {nz}, {eq}").unwrap();
            }
            NzcvCondition::LessOrEqual => {
                let ne = self.next_tmp();
                writeln!(self.ir, "  {ne} = icmp ne i1 {n1}, {v1}").unwrap();
                writeln!(self.ir, "  {res} = or i1 {z1}, {ne}").unwrap();
            }
        }
        res
    }

    pub fn compute_mem_addr(&mut self, addr_ops: &[ValueId], aux: u64, nbytes: i64) -> String {
        let base_addr = self.load_val(addr_ops[0]);
        let Some(mo) = MemoryOperand::decode(aux) else {
            return base_addr;
        };
        match mo.offset() {
            MemoryOffset::Base => base_addr,
            MemoryOffset::Scaled(sc) => {
                let off = (sc as i64) * nbytes;
                if off == 0 {
                    base_addr
                } else {
                    let a = self.next_tmp();
                    writeln!(self.ir, "  {a} = add i64 {base_addr}, {off}").unwrap();
                    a
                }
            }
            MemoryOffset::Unscaled(o) => {
                let off = o as i64;
                if off == 0 {
                    base_addr
                } else {
                    let a = self.next_tmp();
                    writeln!(self.ir, "  {a} = add i64 {base_addr}, {off}").unwrap();
                    a
                }
            }
            MemoryOffset::Register { scaled } | MemoryOffset::RegisterSigned32 { scaled } => {
                let is_s32 = matches!(mo.offset(), MemoryOffset::RegisterSigned32 { .. });
                let idx_raw = if addr_ops.len() >= 2 {
                    self.load_val(addr_ops[1])
                } else {
                    let z = self.next_tmp();
                    writeln!(self.ir, "  {z} = add i64 0, 0").unwrap();
                    z
                };
                let idx_ext = if is_s32 {
                    let t32 = self.next_tmp();
                    let sx = self.next_tmp();
                    writeln!(self.ir, "  {t32} = trunc i64 {idx_raw} to i32").unwrap();
                    writeln!(self.ir, "  {sx} = sext i32 {t32} to i64").unwrap();
                    sx
                } else {
                    idx_raw
                };
                let scaled_v = if scaled && nbytes > 1 {
                    let shift = nbytes.trailing_zeros();
                    let s = self.next_tmp();
                    writeln!(self.ir, "  {s} = shl i64 {idx_ext}, {shift}").unwrap();
                    s
                } else {
                    idx_ext
                };
                let a = self.next_tmp();
                writeln!(self.ir, "  {a} = add i64 {base_addr}, {scaled_v}").unwrap();
                a
            }
        }
    }

    /// Return true if `(addr_ops, aux)` statically resolves to a guest VA inside a
    /// non-writable read-only PE section (`ctx.meta.immutable_va_ranges`).
    pub fn is_immutable_load_ip(&self, iid: aarch64_ir::InstId) -> bool {
        if self.meta.immutable_load_ips.is_empty() {
            return false;
        }
        self.sb
            .instruction(iid)
            .and_then(|inst| inst.source())
            .and_then(|sid| self.sb.source(sid))
            .map(|src| self.meta.immutable_load_ips.contains(&src.ip()))
            .unwrap_or(false)
    }

    pub fn is_immutable_rdata_addr(&self, addr_ops: &[ValueId], aux: u64, nbytes: i64) -> bool {
        if self.meta.immutable_va_ranges.is_empty() || addr_ops.is_empty() {
            return false;
        }
        let Some(mo) = MemoryOperand::decode(aux) else {
            return false;
        };
        let off: i64 = match mo.offset() {
            MemoryOffset::Base => 0,
            MemoryOffset::Scaled(sc) => (sc as i64) * nbytes,
            MemoryOffset::Unscaled(o) => o as i64,
            _ => return false,
        };
        // Resolve addr_ops[0] if it is a Constant or GuestAddress (RIP-relative)
        fn resolve_const_va(sb: &SuperBlock, vid: ValueId, depth: u8) -> Option<u64> {
            if depth > 4 {
                return None;
            }
            for (iid, inst) in sb.instructions() {
                if sb.result_ids(iid).map(|mut r| r.any(|id| id == vid)).unwrap_or(false) {
                    return match inst.opcode() {
                        Opcode::Immediate | Opcode::GuestAddress => Some(inst.aux()),
                        Opcode::Add => {
                            let ops = sb.operands(iid)?;
                            if ops.len() >= 2 {
                                let a = resolve_const_va(sb, ops[0], depth + 1)?;
                                let b = resolve_const_va(sb, ops[1], depth + 1)?;
                                Some(a.wrapping_add(b))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                }
            }
            None
        }
        let Some(base_va) = resolve_const_va(self.sb, addr_ops[0], 0) else {
            return false;
        };
        let va = base_va.wrapping_add(off as u64);
        self.meta
            .immutable_va_ranges
            .iter()
            .any(|&(s, e)| va >= s && va < e)
    }
}
