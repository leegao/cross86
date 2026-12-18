use std::collections::BTreeMap;
use std::fmt::Write as _;

use aarch64_ir::{
    BlockId, BranchCondition, BranchTarget, MemoryOffset, MemoryOperand, Opcode, Shift, ShiftType,
    SuperBlock, TerminatorKind, ValueDef, ValueId,
};

use crate::ctx::LlvmEmitCtx;


struct ExtractedJtIndex {
    tbl_base_vid: ValueId,
    tbl_disp: i64,
    add_base_vid: ValueId,
    idx_vid: ValueId,
}

fn unwrap_trivial_copy(sb: &SuperBlock, mut vid: ValueId) -> ValueId {
    for _ in 0..4 {
        let r = sb.resolve_alias(vid).unwrap_or(vid);
        let Some(val) = sb.value(r) else { return r; };
        if let ValueDef::Instruction { inst, .. } = val.definition() {
            if let Some(i) = sb.instruction(inst) {
                if matches!(i.opcode(), Opcode::Copy | Opcode::IntToAddress | Opcode::AddressToInt) {
                    if let Some(ops) = sb.operands(inst) {
                        if let Some(&inner) = ops.first() {
                            vid = inner;
                            continue;
                        }
                    }
                }
            }
        }
        return r;
    }
    sb.resolve_alias(vid).unwrap_or(vid)
}

/// Trace `target = Add[WithFlags](SignExtend/ZeroExtend(LoadMem(AddShift(tbl_base, idx, LSL #2) + disp)), add_base)`
/// so `terminator.rs` can emit a dense `switch i64 %idx` guarded by `%tbl_base + disp == table_va + slide`.
fn try_extract_jt_base_and_index(
    sb: &SuperBlock,
    target_vid: ValueId,
    kind: aot_cfg::JumpTableKind,
) -> Option<ExtractedJtIndex> {
    let tv = unwrap_trivial_copy(sb, target_vid);
    let ValueDef::Instruction { inst: add_iid, .. } = sb.value(tv)?.definition() else {
        return None;
    };
    let add_inst = sb.instruction(add_iid)?;
    if !matches!(add_inst.opcode(), Opcode::Add | Opcode::AddWithFlags | Opcode::AddressAdd) {
        return None;
    }
    let add_ops = sb.operands(add_iid)?;
    if add_ops.len() < 2 {
        return None;
    }

    // Try both operand orders: (offset, add_base) and (add_base, offset).
    for (off_cand, base_cand) in [(add_ops[0], add_ops[1]), (add_ops[1], add_ops[0])] {
        let ov = unwrap_trivial_copy(sb, off_cand);
        let ValueDef::Instruction { inst: ext_iid, .. } = sb.value(ov)?.definition() else {
            continue;
        };
        let ext_inst = sb.instruction(ext_iid)?;
        let load_vid = match (kind, ext_inst.opcode()) {
            (aot_cfg::JumpTableKind::GccMovsxd, Opcode::SignExtend) => *sb.operands(ext_iid)?.first()?,
            (aot_cfg::JumpTableKind::MsvcRva, Opcode::ZeroExtend) => *sb.operands(ext_iid)?.first()?,
            (aot_cfg::JumpTableKind::MsvcRva, Opcode::LoadMem) => ov,
            _ => continue,
        };
        let lv = unwrap_trivial_copy(sb, load_vid);
        let ValueDef::Instruction { inst: ld_iid, .. } = sb.value(lv)?.definition() else {
            continue;
        };
        let ld_inst = sb.instruction(ld_iid)?;
        if ld_inst.opcode() != Opcode::LoadMem {
            continue;
        }
        let ld_ops = sb.operands(ld_iid)?;
        let mut addr_vid = *ld_ops.first()?;
        let mut total_disp: i64 = 0;
        if let Some(mo) = MemoryOperand::decode(ld_inst.aux()) {
            match mo.offset() {
                MemoryOffset::Base => {}
                MemoryOffset::Scaled(sc) => total_disp += (sc as i64) * 4,
                MemoryOffset::Unscaled(o) => total_disp += o as i64,
                _ => continue,
            }
        }
        // Unwrap optional `AddConstant(inner_addr, disp)`
        let av0 = unwrap_trivial_copy(sb, addr_vid);
        if let ValueDef::Instruction { inst: aiid, .. } = sb.value(av0)?.definition() {
            if let Some(ainst) = sb.instruction(aiid) {
                if ainst.opcode() == Opcode::AddConstant {
                    total_disp = total_disp.wrapping_add(ainst.aux() as i64);
                    addr_vid = *sb.operands(aiid)?.first()?;
                }
            }
        }
        let av = unwrap_trivial_copy(sb, addr_vid);
        let ValueDef::Instruction { inst: sh_iid, .. } = sb.value(av)?.definition() else {
            continue;
        };
        let sh_inst = sb.instruction(sh_iid)?;
        if sh_inst.opcode() != Opcode::AddShift {
            continue;
        }
        let sh = Shift::decode(sh_inst.aux())?;
        if sh.ty() != ShiftType::Lsl || sh.amount() != 2 {
            continue;
        }
        let sh_ops = sb.operands(sh_iid)?;
        if sh_ops.len() < 2 {
            continue;
        }
        return Some(ExtractedJtIndex {
            tbl_base_vid: sh_ops[0],
            tbl_disp: total_disp,
            add_base_vid: base_cand,
            idx_vid: sh_ops[1],
        });
    }
    None
}

pub(crate) fn lower_terminator(
    ctx: &mut LlvmEmitCtx<'_>,
    bb_id: BlockId,
    blk: &aarch64_ir::Block,
    fast_callees: Option<&BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>>,
) -> Result<(), String> {
        // Terminator
        if let Some(term) = blk.terminator() {
            match term.kind() {
                TerminatorKind::Jump(edge) => {
                    writeln!(ctx.ir, "  br label %bb{}", edge.block().index()).unwrap();
                }
                TerminatorKind::Branch {
                    condition,
                    taken,
                    skipped,
                } => {
                    let cond_ssa = match condition {
                        BranchCondition::Value(vid) => {
                            let v = ctx.load_val(vid);
                            let c = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c} = icmp ne i64 {v}, 0").unwrap();
                            c
                        }
                        BranchCondition::Compare {
                            lhs,
                            rhs,
                            condition: cc,
                        } => {
                            let a = ctx.load_val(lhs);
                            let b = ctx.load_val(rhs);
                            let w = ctx.val_bits(lhs);
                            let at = ctx.trunc_to(&a, w);
                            let bt = ctx.trunc_to(&b, w);
                            let c = ctx.next_tmp();
                            writeln!(ctx.ir, "  {c} = icmp {} i{w} {at}, {bt}", crate::ctx::icmp_pred(cc)).unwrap();
                            c
                        }
                        BranchCondition::Nzcv(cc) => ctx.eval_nzcv_cond(cc),
                        BranchCondition::Constant(b) => {
                            if b {
                                "true".to_string()
                            } else {
                                "false".to_string()
                            }
                        }
                    };
                    let term_guest_ip = term.source().and_then(|sid| ctx.sb.source(sid)).map(|s| s.ip());
                    let mut pending_exits: Vec<(String, aarch64_ir::ExitReason, aarch64_ir::ExitTarget)> = Vec::new();
                    let mut resolve_bt = |bt: BranchTarget, suffix: &str| -> String {
                        match bt {
                            BranchTarget::Block(e) => format!("%bb{}", e.block().index()),
                            BranchTarget::Exit { reason, target } => {
                                let is_fault_exit = matches!(
                                    reason,
                                    aarch64_ir::ExitReason::Trap(_)
                                        | aarch64_ir::ExitReason::IntegerDivide { .. }
                                        | aarch64_ir::ExitReason::Syscall(_)
                                        | aarch64_ir::ExitReason::EnvironmentCall(_)
                                );
                                if !is_fault_exit {
                                    if let aarch64_ir::ExitTarget::Guest(ip) = target {
                                        if let Some(&idx) = ctx.ip_to_bb_idx.get(&ip) {
                                            return format!("%bb{idx}");
                                        }
                                    }
                                }
                                let lbl = format!("bb{}_exit_{suffix}", bb_id.index());
                                pending_exits.push((lbl.clone(), reason, target));
                                format!("%{lbl}")
                            }
                        }
                    };
                    let t_lbl = resolve_bt(taken, "t");
                    let s_lbl = resolve_bt(skipped, "s");
                    writeln!(ctx.ir, "  br i1 {cond_ssa}, label {t_lbl}, label {s_lbl}").unwrap();
                    for (lbl, reason, target) in pending_exits {
                        writeln!(ctx.ir, "{lbl}:").unwrap();
                        if matches!(reason, aarch64_ir::ExitReason::IntegerDivide { .. }) {
                            // Cold #DE deopt-exit: ExitTarget::Value holds the divisor, NOT guest RIP.
                            // Hand off the exact faulting DIV/IDIV instruction RIP to JIT.
                            if let Some(fault_ip) = term_guest_ip {
                                let rel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", fault_ip as i64).unwrap();
                                writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                            }
                        } else {
                            match target {
                                aarch64_ir::ExitTarget::Guest(ip) => {
                                    let rel = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", ip as i64).unwrap();
                                    writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                                }
                                aarch64_ir::ExitTarget::Value(vid) => {
                                    let tgt = ctx.load_val(vid);
                                    writeln!(ctx.ir, "  store i64 {tgt}, ptr %next_rip, align 8").unwrap();
                                }
                                aarch64_ir::ExitTarget::None => {}
                            }
                        }
                        if ctx.spec.has_normal_return && reason == aarch64_ir::ExitReason::Return {
                            if ctx.opts.v2_deopt && !ctx.spec.rai_safe {
                                let popped = ctx.next_tmp();
                                let ok = ctx.next_tmp();
                                writeln!(ctx.ir, "  {popped} = load i64, ptr %next_rip, align 8").unwrap();
                                writeln!(ctx.ir, "  {ok} = icmp eq i64 {popped}, %entry_ret_rip").unwrap();
                                writeln!(ctx.ir, "  br i1 {ok}, label %ret_normal, label %epilogue, !prof !0").unwrap();
                            } else {
                                writeln!(ctx.ir, "  br label %ret_normal").unwrap();
                            }
                        } else {
                            writeln!(ctx.ir, "  br label %epilogue").unwrap();
                        }
                    }
                }
                TerminatorKind::Call {
                    target,
                    return_address,
                } => {
                    match target {
                        aarch64_ir::ExitTarget::Guest(ip) => {
                            if let Some((callee_sym, callee_spec)) = fast_callees.and_then(|m| m.get(&ip)) {
                                // Universal Direct Intra-Module EC->EC Fast-ABI Call (register-budgeted hybrid)
                                if ctx.spec.needs_ctx_ptr {
                                    let flush_g = callee_spec.ctx_param_gprs & ctx.spec.local_ssa_gprs;
                                    for g in 0u8..16 {
                                        if (flush_g & (1u16 << g)) != 0 {
                                            let v = ctx.next_tmp();
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                                        }
                                    }
                                    let flush_x = callee_spec.ctx_param_xmms & ctx.spec.local_ssa_xmms;
                                    for r in 0u8..16 {
                                        if (flush_x & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                            let slot_idx = 12 + (r as usize);
                                            let v = ctx.next_tmp();
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                                        }
                                    }
                                }
                                if ctx.opts.v2_deopt {
                                    let callee_ret_ty = crate::abi::fast_abi_ret_type_ex(callee_spec, true);
                                    let mut c_args: Vec<String> = Vec::new();
                                    if callee_spec.needs_ctx_ptr {
                                        c_args.push("ptr %state".to_string());
                                    }
                                    for &g in &callee_spec.param_gprs {
                                        let v = ctx.next_tmp();
                                        if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || !ctx.spec.needs_ctx_ptr {
                                            writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                        } else {
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                        }
                                        c_args.push(format!("i64 {v}"));
                                    }
                                    for &r in &callee_spec.param_xmms {
                                        let v = ctx.next_tmp();
                                        if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize])
                                            || !ctx.spec.needs_ctx_ptr
                                        {
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                        } else {
                                            let slot_idx = 12 + (r as usize);
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                        }
                                        c_args.push(format!("<2 x i64> {v}"));
                                    }
                                    if callee_spec.reads_flags_live_in {
                                        let fnz = ctx.next_tmp();
                                        let fpf = ctx.next_tmp();
                                        let faf = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {fnz} = load i64, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  {fpf} = load i64, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  {faf} = load i64, ptr %af, align 8").unwrap();
                                        c_args.push(format!("i64 {fnz}"));
                                        c_args.push(format!("i64 {fpf}"));
                                        c_args.push(format!("i64 {faf}"));
                                    }
                                    // Phase 3.4: Build caller's sparse "deopt" bundle for multi-frame unwind.
                                    let mut deopt_bundle = crate::deopt::SparseDeoptBundle::default();
                                    for g in 0u8..16 {
                                        if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || ctx.spec.param_gprs.contains(&g) {
                                            let v = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                            deopt_bundle.gpr_ssa_vals.insert(g, v);
                                        }
                                    }
                                    for r in 0u8..16 {
                                        if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 || ctx.spec.param_xmms.contains(&r))
                                            && ctx.touched_xmm[r as usize]
                                        {
                                            let v = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                            deopt_bundle.xmm_ssa_vals.insert(r, v);
                                        }
                                    }
                                    let dmask = deopt_bundle.layout_mask().expect("valid caller deopt mask");
                                    let mut dops: Vec<String> = Vec::with_capacity(deopt_bundle.operand_count());
                                    dops.push(format!("i64 {dmask}"));
                                    for val in deopt_bundle.gpr_ssa_vals.values() {
                                        dops.push(format!("i64 {val}"));
                                    }
                                    for val in deopt_bundle.xmm_ssa_vals.values() {
                                        dops.push(format!("<2 x i64> {val}"));
                                    }
                                    let callee_ir_sym = crate::abi::fast_ir_symbol_ex(
                                        callee_sym,
                                        ctx.opts.external_fast_abi,
                                        callee_spec,
                                        true,
                                    );
                                    let total_rets = callee_spec.ret_gprs.len() + callee_spec.ret_xmms.len();
                                    let cres = if total_rets == 0 {
                                        writeln!(
                                            ctx.ir,
                                            "  call {} void @\"{callee_ir_sym}\"({}) [ \"deopt\"({}) ]", crate::aot_cc_ir(),
                                            c_args.join(", "),
                                            dops.join(", ")
                                        )
                                        .unwrap();
                                        String::new()
                                    } else {
                                        let rtmp = ctx.next_tmp();
                                        writeln!(
                                            ctx.ir,
                                            "  {rtmp} = call {} {callee_ret_ty} @\"{callee_ir_sym}\"({}) [ \"deopt\"({}) ]", crate::aot_cc_ir(),
                                            c_args.join(", "),
                                            dops.join(", ")
                                        )
                                        .unwrap();
                                        rtmp
                                    };
                                    if !callee_spec.has_normal_return {
                                        writeln!(ctx.ir, "  unreachable").unwrap();
                                    } else {
                                        // Copy returned registers into local allocas (0 cmp, 0 l_slow/l_ee/l_mis!)
                                        if total_rets == 1 {
                                            if let Some(&g) = callee_spec.ret_gprs.first() {
                                                if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || !ctx.spec.needs_ctx_ptr {
                                                    writeln!(ctx.ir, "  store i64 {cres}, ptr %gpr_{g}, align 8").unwrap();
                                                } else {
                                                    let p = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                    writeln!(ctx.ir, "  store i64 {cres}, ptr {p}, align 8").unwrap();
                                                }
                                            } else if let Some(&r) = callee_spec.ret_xmms.first() {
                                                if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize])
                                                    || !ctx.spec.needs_ctx_ptr
                                                {
                                                    writeln!(ctx.ir, "  store <2 x i64> {cres}, ptr %xmm_{r}, align 16").unwrap();
                                                } else {
                                                    let slot_idx = 12 + (r as usize);
                                                    let p = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                    writeln!(ctx.ir, "  store <2 x i64> {cres}, ptr {p}, align 16").unwrap();
                                                }
                                            }
                                        } else if total_rets >= 2 {
                                            let mut fidx = 0usize;
                                            for &g in &callee_spec.ret_gprs {
                                                let rv = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {fidx}").unwrap();
                                                if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || !ctx.spec.needs_ctx_ptr {
                                                    writeln!(ctx.ir, "  store i64 {rv}, ptr %gpr_{g}, align 8").unwrap();
                                                } else {
                                                    let p = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                    writeln!(ctx.ir, "  store i64 {rv}, ptr {p}, align 8").unwrap();
                                                }
                                                fidx += 1;
                                            }
                                            for &r in &callee_spec.ret_xmms {
                                                let rv = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {fidx}").unwrap();
                                                if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize])
                                                    || !ctx.spec.needs_ctx_ptr
                                                {
                                                    writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr %xmm_{r}, align 16").unwrap();
                                                } else {
                                                    let slot_idx = 12 + (r as usize);
                                                    let p = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                    writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr {p}, align 16").unwrap();
                                                }
                                                fidx += 1;
                                            }
                                        }
                                        if ctx.spec.needs_ctx_ptr {
                                            let reload_g = callee_spec.ctx_ret_gprs & ctx.spec.local_ssa_gprs;
                                            for g in 0u8..16 {
                                                if (reload_g & (1u16 << g)) != 0 {
                                                    let p = ctx.next_tmp();
                                                    let v = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                    writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                                    writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
                                                }
                                            }
                                            let reload_x = callee_spec.ctx_ret_xmms & ctx.spec.local_ssa_xmms;
                                            for r in 0u8..16 {
                                                if (reload_x & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                                    let slot_idx = 12 + (r as usize);
                                                    let p = ctx.next_tmp();
                                                    let v = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                                    writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                                                }
                                            }
                                        }
                                        if callee_spec.clobbers_flags_on_ret && !callee_spec.reads_flags_live_in {
                                            writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        }
                                        let static_ret_ip = crate::resolve_const_guest_ip(ctx.sb, return_address, 0);
                                        if let Some(ret_bb) = static_ret_ip.and_then(|rip| ctx.ip_to_bb_idx.get(&rip).copied()) {
                                            writeln!(ctx.ir, "  br label %bb{ret_bb}").unwrap();
                                        } else {
                                            let exp_rip = ctx.load_val(return_address);
                                            writeln!(ctx.ir, "  store i64 {exp_rip}, ptr %next_rip, align 8").unwrap();
                                            writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                        }
                                    }
                                } else {
                                let callee_ret_ty = crate::abi::fast_abi_ret_type(callee_spec);
                                let mut c_args: Vec<String> = Vec::new();
                                if callee_spec.needs_ctx_ptr {
                                    c_args.push("ptr %state".to_string());
                                }
                                for &g in &callee_spec.param_gprs {
                                    let v = ctx.next_tmp();
                                    if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || !ctx.spec.needs_ctx_ptr {
                                        writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                    } else {
                                        let p = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                        writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                    }
                                    c_args.push(format!("i64 {v}"));
                                }
                                for &r in &callee_spec.param_xmms {
                                    let v = ctx.next_tmp();
                                    if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize])
                                        || !ctx.spec.needs_ctx_ptr
                                    {
                                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                    } else {
                                        let slot_idx = 12 + (r as usize);
                                        let p = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                    }
                                    c_args.push(format!("<2 x i64> {v}"));
                                }
                                if callee_spec.reads_flags_live_in {
                                    let fnz = ctx.next_tmp();
                                    let fpf = ctx.next_tmp();
                                    let faf = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {fnz} = load i64, ptr %nzcv, align 8").unwrap();
                                    writeln!(ctx.ir, "  {fpf} = load i64, ptr %pf, align 8").unwrap();
                                    writeln!(ctx.ir, "  {faf} = load i64, ptr %af, align 8").unwrap();
                                    c_args.push(format!("i64 {fnz}"));
                                    c_args.push(format!("i64 {fpf}"));
                                    c_args.push(format!("i64 {faf}"));
                                }
                                let cres = ctx.next_tmp();
                                let got_rip = ctx.next_tmp();
                                let got_wmask = ctx.next_tmp();
                                let callee_ir_sym = crate::abi::fast_ir_symbol(
                                    callee_sym,
                                    ctx.opts.external_fast_abi,
                                    callee_spec,
                                );
                                writeln!(
                                    ctx.ir,
                                    "  {cres} = call {} {callee_ret_ty} @\"{callee_ir_sym}\"({})", crate::aot_cc_ir(),
                                    c_args.join(", ")
                                )
                                .unwrap();
                                writeln!(ctx.ir, "  {got_rip} = extractvalue {callee_ret_ty} {cres}, 0").unwrap();
                                writeln!(ctx.ir, "  {got_wmask} = extractvalue {callee_ret_ty} {cres}, 1").unwrap();

                                if !callee_spec.has_normal_return {
                                    // Callee always exits via EARLY_EXIT: propagate written_mask immediately!
                                    writeln!(ctx.ir, "  store i64 {got_wmask}, ptr %callee_wmask, align 8").unwrap();
                                    writeln!(ctx.ir, "  store i1 true, ptr %wrote_rip, align 1").unwrap();
                                    writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                } else {
                                    fn resolve_const_guest_ip_fast(sb: &SuperBlock, vid: aarch64_ir::ValueId, depth: u8) -> Option<u64> {
                                        if depth > 6 { return None; }
                                        let r = sb.resolve_alias(vid).unwrap_or(vid);
                                        let inst_id = match sb.value(r)?.definition() {
                                            aarch64_ir::ValueDef::Instruction { inst, .. } => inst,
                                            _ => return None,
                                        };
                                        let inst = sb.instruction(inst_id)?;
                                        match inst.opcode() {
                                            Opcode::GuestAddress | Opcode::Immediate => Some(inst.aux()),
                                            Opcode::Copy | Opcode::IntToAddress | Opcode::AddressToInt | Opcode::Push => {
                                                let ops = sb.operands(inst_id)?;
                                                resolve_const_guest_ip_fast(sb, *ops.first()?, depth + 1)
                                            }
                                            Opcode::AddConstant => {
                                                let ops = sb.operands(inst_id)?;
                                                let base = resolve_const_guest_ip_fast(sb, *ops.first()?, depth + 1)?;
                                                Some(base.wrapping_add(inst.aux()))
                                            }
                                            Opcode::Add | Opcode::AddressAdd => {
                                                let ops = sb.operands(inst_id)?;
                                                if ops.len() == 2 {
                                                    let a = resolve_const_guest_ip_fast(sb, ops[0], depth + 1)?;
                                                    let b = resolve_const_guest_ip_fast(sb, ops[1], depth + 1)?;
                                                    return Some(a.wrapping_add(b));
                                                }
                                                None
                                            }
                                            _ => None,
                                        }
                                    }
                                    let static_ret_ip = resolve_const_guest_ip_fast(ctx.sb, return_address, 0);
                                    let l_cont = format!("bb{}_fcall_cont", bb_id.index());
                                    let l_slow = format!("bb{}_fcall_slow", bb_id.index());
                                    let l_ee = format!("bb{}_fcall_ee", bb_id.index());
                                    let l_mis = format!("bb{}_fcall_mis", bb_id.index());
                                    if let Some(ret_bb) = static_ret_ip.and_then(|rip| ctx.ip_to_bb_idx.get(&rip).copied()) {
                                        let is_v2_bare_ret = ctx.opts.v2_rai_bare_ret && callee_spec.bare_ret_safe;
                                        let is_v2_rai_only = ctx.opts.v2_rai_bare_ret && callee_spec.rai_safe && !is_v2_bare_ret;
                                        if is_v2_bare_ret {
                                            // Phase 3.5: Callee is transitively RAI-Safe with zero early exits ->
                                            // bare native `bl` with ZERO `cmp got_rip, exp_rip` and ZERO `l_slow`/`l_mis`!
                                            writeln!(ctx.ir, "  br label %{l_cont}").unwrap();
                                        } else if is_v2_rai_only {
                                            // Phase 3.5: Callee is RAI-Safe but may early-exit -> check only `wmask < 0` (0 `l_mis`).
                                            let is_ee = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {is_ee} = icmp slt i64 {got_wmask}, 0").unwrap();
                                            writeln!(ctx.ir, "  br i1 {is_ee}, label %{l_slow}, label %{l_cont}, !prof !0").unwrap();
                                        } else {
                                            let exp_rip = ctx.load_val(return_address);
                                            let eq_ret = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {eq_ret} = icmp eq i64 {got_rip}, {exp_rip}").unwrap();
                                            writeln!(ctx.ir, "  br i1 {eq_ret}, label %{l_cont}, label %{l_slow}, !prof !0").unwrap();
                                        }
                                        // Hot path: copy returned registers into local allocas (0 AotContext memory ops!)
                                        writeln!(ctx.ir, "{l_cont}:").unwrap();
                                        let mut fidx = 2usize;
                                        let mut ret_dirty: u64 = 0;
                                        for &g in &callee_spec.ret_gprs {
                                            let rv = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {fidx}").unwrap();
                                            if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 || !ctx.spec.needs_ctx_ptr {
                                                writeln!(ctx.ir, "  store i64 {rv}, ptr %gpr_{g}, align 8").unwrap();
                                                if (ctx.spec.static_dirty_gprs & (1u16 << g)) == 0 {
                                                    ret_dirty |= 1u64 << g;
                                                }
                                            } else {
                                                let p = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                writeln!(ctx.ir, "  store i64 {rv}, ptr {p}, align 8").unwrap();
                                            }
                                            fidx += 1;
                                        }
                                        for &r in &callee_spec.ret_xmms {
                                            let rv = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {fidx}").unwrap();
                                            if ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize])
                                                || !ctx.spec.needs_ctx_ptr
                                            {
                                                writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr %xmm_{r}, align 16").unwrap();
                                                if (ctx.spec.static_dirty_xmms & (1u16 << r)) == 0 {
                                                    ret_dirty |= 1u64 << (16 + r);
                                                }
                                            } else {
                                                let slot_idx = 12 + (r as usize);
                                                let p = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr {p}, align 16").unwrap();
                                            }
                                            fidx += 1;
                                        }
                                        if ctx.spec.needs_ctx_ptr {
                                            let reload_g = callee_spec.ctx_ret_gprs & ctx.spec.local_ssa_gprs;
                                            for g in 0u8..16 {
                                                if (reload_g & (1u16 << g)) != 0 {
                                                    let p = ctx.next_tmp();
                                                    let v = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                    writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                                    writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
                                                }
                                            }
                                            let reload_x = callee_spec.ctx_ret_xmms & ctx.spec.local_ssa_xmms;
                                            for r in 0u8..16 {
                                                if (reload_x & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                                    let slot_idx = 12 + (r as usize);
                                                    let p = ctx.next_tmp();
                                                    let v = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                                    writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                                                }
                                            }
                                        }
                                        if ret_dirty != 0 {
                                            let dm0 = ctx.next_tmp();
                                            let dm1 = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {dm0} = load i64, ptr %dirty_mask, align 8").unwrap();
                                            writeln!(ctx.ir, "  {dm1} = or i64 {dm0}, {ret_dirty}").unwrap();
                                            writeln!(ctx.ir, "  store i64 {dm1}, ptr %dirty_mask, align 8").unwrap();
                                        }
                                        if callee_spec.clobbers_flags_on_ret && !callee_spec.reads_flags_live_in {
                                            writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        }
                                        writeln!(ctx.ir, "  br label %bb{ret_bb}").unwrap();
                                        if !is_v2_bare_ret {
                                        // Cold path: EARLY_EXIT (got_rip == 0) vs mismatched RET (longjmp/ROP)
                                        writeln!(ctx.ir, "{l_slow}:").unwrap();
                                        if callee_spec.may_early_exit || callee_spec.has_intra_calls {
                                            let is_ee = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {is_ee} = icmp slt i64 {got_wmask}, 0").unwrap();
                                            writeln!(ctx.ir, "  br i1 {is_ee}, label %{l_ee}, label %{l_mis}, !prof !0").unwrap();
                                            writeln!(ctx.ir, "{l_ee}:").unwrap();
                                            writeln!(ctx.ir, "  store i64 {got_wmask}, ptr %callee_wmask, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i1 true, ptr %wrote_rip, align 1").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                            writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                            writeln!(ctx.ir, "{l_mis}:").unwrap();
                                        }
                                        let mut mfidx = 2usize;
                                        let mut mis_wmask: u64 = (callee_spec.ctx_ret_gprs as u64)
                                            | ((callee_spec.ctx_ret_xmms as u64) << 16);
                                        for &g in &callee_spec.ret_gprs {
                                            let rv = ctx.next_tmp();
                                            let sp = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {mfidx}").unwrap();
                                            writeln!(ctx.ir, "  {sp} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  store i64 {rv}, ptr {sp}, align 8").unwrap();
                                            mis_wmask |= 1u64 << g;
                                            mfidx += 1;
                                        }
                                        for &r in &callee_spec.ret_xmms {
                                            let slot_idx = 12 + (r as usize);
                                            let rv = ctx.next_tmp();
                                            let sp = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {mfidx}").unwrap();
                                            writeln!(ctx.ir, "  {sp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr {sp}, align 16").unwrap();
                                            mis_wmask |= 1u64 << (16 + r);
                                            mfidx += 1;
                                        }
                                        if mis_wmask != 0 {
                                            writeln!(ctx.ir, "  store i64 {mis_wmask}, ptr %callee_wmask, align 8").unwrap();
                                        }
                                        writeln!(ctx.ir, "  store i64 {got_rip}, ptr %next_rip, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i1 false, ptr %wrote_rip, align 1").unwrap();
                                        // M6d.1: RFLAGS are caller-clobbered across x86-64 CALL; kill pre-call flag live ranges.
                                        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                        } // !is_v2_bare_ret
                                    } else {
                                        // Tail-like call outside SuperBlock: unwind via epilogue
                                        let is_ee = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {is_ee} = icmp slt i64 {got_wmask}, 0").unwrap();
                                        writeln!(ctx.ir, "  br i1 {is_ee}, label %{l_ee}, label %{l_mis}").unwrap();
                                        writeln!(ctx.ir, "{l_ee}:").unwrap();
                                        writeln!(ctx.ir, "  store i64 {got_wmask}, ptr %callee_wmask, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i1 true, ptr %wrote_rip, align 1").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                        writeln!(ctx.ir, "{l_mis}:").unwrap();
                                        let mut mfidx = 2usize;
                                        let mut mis_wmask: u64 = (callee_spec.ctx_ret_gprs as u64)
                                            | ((callee_spec.ctx_ret_xmms as u64) << 16);
                                        for &g in &callee_spec.ret_gprs {
                                            let rv = ctx.next_tmp();
                                            let sp = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {mfidx}").unwrap();
                                            writeln!(ctx.ir, "  {sp} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  store i64 {rv}, ptr {sp}, align 8").unwrap();
                                            mis_wmask |= 1u64 << g;
                                            mfidx += 1;
                                        }
                                        for &r in &callee_spec.ret_xmms {
                                            let slot_idx = 12 + (r as usize);
                                            let rv = ctx.next_tmp();
                                            let sp = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {rv} = extractvalue {callee_ret_ty} {cres}, {mfidx}").unwrap();
                                            writeln!(ctx.ir, "  {sp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  store <2 x i64> {rv}, ptr {sp}, align 16").unwrap();
                                            mis_wmask |= 1u64 << (16 + r);
                                            mfidx += 1;
                                        }
                                        if mis_wmask != 0 {
                                            writeln!(ctx.ir, "  store i64 {mis_wmask}, ptr %callee_wmask, align 8").unwrap();
                                        }
                                        writeln!(ctx.ir, "  store i64 {got_rip}, ptr %next_rip, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i1 false, ptr %wrote_rip, align 1").unwrap();
                                        // M6d.1: RFLAGS are caller-clobbered across x86-64 CALL; kill pre-call flag live ranges.
                                        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                    }
                                }
                                } // !v2_deopt
                            } else if let Some(&idx) = ctx.ip_to_bb_idx.get(&ip) {
                                writeln!(ctx.ir, "  br label %bb{idx}").unwrap();
                            } else {
                                let rel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", ip as i64).unwrap();
                                let static_ret_bb = crate::resolve_const_guest_ip(ctx.sb, return_address, 0)
                                    .and_then(|rip| ctx.ip_to_bb_idx.get(&rip).copied());
                                if ctx.opts.v2_deopt && ctx.spec.needs_ctx_ptr {
                                    if let Some(ret_bb) = static_ret_bb {
                                        // Phase 3.6: Synchronous external/JIT call via `@__c86_ext_call(target_rip, %state)`.
                                        for g in 0u8..16 {
                                            if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 {
                                                let v = ctx.next_tmp();
                                                let p = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                                            }
                                        }
                                        for r in 0u8..16 {
                                            if (ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                                let slot_idx = 12 + (r as usize);
                                                let v = ctx.next_tmp();
                                                let p = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                                            }
                                        }
                                        if ctx.spec.touches_df {
                                            let dfv = ctx.next_tmp();
                                            let dfp = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {dfv} = load i64, ptr %df_step, align 8").unwrap();
                                            writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                                            writeln!(ctx.ir, "  store i64 {dfv}, ptr {dfp}, align 8").unwrap();
                                        }
                                        writeln!(ctx.ir, "  call void @__c86_ext_call(i64 {rel}, ptr %state)").unwrap();
                                        for g in 0u8..16 {
                                            if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 {
                                                let p = ctx.next_tmp();
                                                let v = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                                writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                                writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
                                            }
                                        }
                                        for r in 0u8..16 {
                                            if (ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                                let slot_idx = 12 + (r as usize);
                                                let p = ctx.next_tmp();
                                                let v = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                                writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                                writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                                            }
                                        }
                                        if ctx.spec.touches_df {
                                            let dfp = ctx.next_tmp();
                                            let dfv = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                                            writeln!(ctx.ir, "  {dfv} = load i64, ptr {dfp}, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 {dfv}, ptr %df_step, align 8").unwrap();
                                        }
                                        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        writeln!(ctx.ir, "  br label %bb{ret_bb}").unwrap();
                                    } else {
                                        writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                        writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                    }
                                } else {
                                    writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                                    // B6 / M6d.1: RFLAGS are caller-clobbered across x86-64 CALL; kill dead pre-call flags.
                                    writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                    writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                    writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                    writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                }
                            }
                        }
                        aarch64_ir::ExitTarget::Value(vid) => {
                            let tgt = ctx.load_val(vid);
                            let static_ret_bb = crate::resolve_const_guest_ip(ctx.sb, return_address, 0)
                                .and_then(|rip| ctx.ip_to_bb_idx.get(&rip).copied());
                            if ctx.opts.v2_deopt && ctx.spec.needs_ctx_ptr {
                                if let Some(ret_bb) = static_ret_bb {
                                    // Phase 3.6: Synchronous indirect/IAT call via `@__c86_ext_call(target_rip, %state)`.
                                    for g in 0u8..16 {
                                        if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 {
                                            let v = ctx.next_tmp();
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                                        }
                                    }
                                    for r in 0u8..16 {
                                        if (ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                            let slot_idx = 12 + (r as usize);
                                            let v = ctx.next_tmp();
                                            let p = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                                        }
                                    }
                                    if ctx.spec.touches_df {
                                        let dfv = ctx.next_tmp();
                                        let dfp = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {dfv} = load i64, ptr %df_step, align 8").unwrap();
                                        writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                                        writeln!(ctx.ir, "  store i64 {dfv}, ptr {dfp}, align 8").unwrap();
                                    }
                                    writeln!(ctx.ir, "  call void @__c86_ext_call(i64 {tgt}, ptr %state)").unwrap();
                                    for g in 0u8..16 {
                                        if (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0 {
                                            let p = ctx.next_tmp();
                                            let v = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                                            writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                                            writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
                                        }
                                    }
                                    for r in 0u8..16 {
                                        if (ctx.spec.local_ssa_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                                            let slot_idx = 12 + (r as usize);
                                            let p = ctx.next_tmp();
                                            let v = ctx.next_tmp();
                                            writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                                            writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                                            writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                                        }
                                    }
                                    if ctx.spec.touches_df {
                                        let dfp = ctx.next_tmp();
                                        let dfv = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                                        writeln!(ctx.ir, "  {dfv} = load i64, ptr {dfp}, align 8").unwrap();
                                        writeln!(ctx.ir, "  store i64 {dfv}, ptr %df_step, align 8").unwrap();
                                    }
                                    writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
                                    writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
                                    writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
                                    writeln!(ctx.ir, "  br label %bb{ret_bb}").unwrap();
                                } else {
                                    writeln!(ctx.ir, "  store i64 {tgt}, ptr %next_rip, align 8").unwrap();
                                    writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                }
                            } else {
                                writeln!(ctx.ir, "  store i64 {tgt}, ptr %next_rip, align 8").unwrap();
                                writeln!(ctx.ir, "  br label %epilogue").unwrap();
                            }
                        }
                        aarch64_ir::ExitTarget::None => {
                            return Err("unsupported Call with ExitTarget::None".to_string());
                        }
                    }
                }
                TerminatorKind::Exit { reason, target } => {
                    match target {
                        aarch64_ir::ExitTarget::Guest(ip) => {
                            if !matches!(reason, aarch64_ir::ExitReason::Trap(_) | aarch64_ir::ExitReason::IntegerDivide { .. }) {
                                if let Some(&idx) = ctx.ip_to_bb_idx.get(&ip) {
                                    writeln!(ctx.ir, "  br label %bb{idx}").unwrap();
                                } else {
                                    let rel = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", ip as i64).unwrap();
                                    writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                                    writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                }
                            } else {
                                // Cold Trap deopt-exit: hand off exact trapping guest RIP to JIT
                                let rel = ctx.next_tmp();
                                writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", ip as i64).unwrap();
                                writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                                writeln!(ctx.ir, "  br label %epilogue").unwrap();
                            }
                        }
                        aarch64_ir::ExitTarget::Value(vid) => {
                            let tgt = ctx.load_val(vid);
                            writeln!(ctx.ir, "  store i64 {tgt}, ptr %next_rip, align 8").unwrap();
                            if reason != aarch64_ir::ExitReason::Return {
                                // M6a: Jump-table-scoped indirect-jump lowering.
                                // Only emit a `switch` over the targets statically proven for THIS
                                // indirect-branch site by `aot-cfg`; unresolved indirect tail calls
                                // and vtable dispatches route straight to `%epilogue` (EARLY_EXIT).
                                let branch_va = term
                                    .source()
                                    .and_then(|sid| ctx.sb.source(sid))
                                    .map(|s| s.ip())
                                    .or_else(|| {
                                        ctx.sb.block_instructions(bb_id).and_then(|iter| {
                                            iter.filter_map(|iid| {
                                                ctx.sb
                                                    .instruction(iid)
                                                    .and_then(|i| i.source())
                                                    .and_then(|sid| ctx.sb.source(sid))
                                                    .map(|s| s.ip())
                                            })
                                            .last()
                                        })
                                    });
                                let scoped_targets: Vec<(u64, usize)> = branch_va
                                    .and_then(|va| ctx.meta.jump_table_targets.get(&va))
                                    .map(|targets| {
                                        let mut seen = std::collections::BTreeSet::new();
                                        let mut out = Vec::new();
                                        for &ip in targets {
                                            if seen.insert(ip) {
                                                if let Some(&idx) = ctx.ip_to_bb_idx.get(&ip) {
                                                    out.push((ip, idx));
                                                }
                                            }
                                        }
                                        out
                                    })
                                    .unwrap_or_default();
                                if !ctx.meta.scoped_indirect_jumps {
                                    let unrel = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {unrel} = sub i64 {tgt}, %image_slide").unwrap();
                                    writeln!(ctx.ir, "  switch i64 {unrel}, label %epilogue [").unwrap();
                                    for (&ip, &idx) in &ctx.ip_to_bb_idx {
                                        writeln!(ctx.ir, "    i64 {}, label %bb{idx}", ip as i64).unwrap();
                                    }
                                    writeln!(ctx.ir, "  ]").unwrap();
                                } else if !scoped_targets.is_empty() {
                                    // M7.4b: Dense index-based jump-table lowering.
                                    // When the jump table is in immutable `.rdata` and we can extract
                                    // `(tbl_base, idx)` from the SSA expression, guard `%tbl_base + disp == table_va + slide`
                                    // and emit `switch i64 %idx` directly. LLVM folds the base check to `true`,
                                    // DCEs the guest table load when dead, and emits a native AArch64 jump table.
                                    let mut emitted_dense = false;
                                    if let Some(jt_info) = branch_va.and_then(|va| ctx.meta.jump_table_index_info.get(&va)) {
                                        if let Some(ext) = try_extract_jt_base_and_index(ctx.sb, vid, jt_info.kind) {
                                            let mut idx_cases: Vec<(usize, usize)> = Vec::with_capacity(jt_info.entry_targets.len());
                                            let mut all_mapped = true;
                                            for (case_i, &t_va) in jt_info.entry_targets.iter().enumerate() {
                                                if let Some(&bb_t) = ctx.ip_to_bb_idx.get(&t_va) {
                                                    idx_cases.push((case_i, bb_t));
                                                } else {
                                                    all_mapped = false;
                                                    break;
                                                }
                                            }
                                            if all_mapped && !idx_cases.is_empty() {
                                                let tbl_base_raw = ctx.load_val(ext.tbl_base_vid);
                                                let tbl_base_eff = if ext.tbl_disp != 0 {
                                                    let t = ctx.next_tmp();
                                                    writeln!(ctx.ir, "  {t} = add i64 {tbl_base_raw}, {}", ext.tbl_disp).unwrap();
                                                    t
                                                } else {
                                                    tbl_base_raw
                                                };
                                                let exp_tbl = ctx.next_tmp();
                                                let base_ok0 = ctx.next_tmp();
                                                writeln!(ctx.ir, "  {exp_tbl} = add i64 %image_slide, {}", jt_info.table_va as i64).unwrap();
                                                writeln!(ctx.ir, "  {base_ok0} = icmp eq i64 {tbl_base_eff}, {exp_tbl}").unwrap();
                                                let final_ok = match jt_info.kind {
                                                    aot_cfg::JumpTableKind::GccMovsxd => {
                                                        if unwrap_trivial_copy(ctx.sb, ext.add_base_vid)
                                                            == unwrap_trivial_copy(ctx.sb, ext.tbl_base_vid)
                                                            && ext.tbl_disp == 0
                                                        {
                                                            base_ok0
                                                        } else {
                                                            let ab = ctx.load_val(ext.add_base_vid);
                                                            let ok1 = ctx.next_tmp();
                                                            let both = ctx.next_tmp();
                                                            writeln!(ctx.ir, "  {ok1} = icmp eq i64 {ab}, {exp_tbl}").unwrap();
                                                            writeln!(ctx.ir, "  {both} = and i1 {base_ok0}, {ok1}").unwrap();
                                                            both
                                                        }
                                                    }
                                                    aot_cfg::JumpTableKind::MsvcRva => {
                                                        let ab = ctx.load_val(ext.add_base_vid);
                                                        let exp_ib = ctx.next_tmp();
                                                        let ok1 = ctx.next_tmp();
                                                        let both = ctx.next_tmp();
                                                        writeln!(ctx.ir, "  {exp_ib} = add i64 %image_slide, {}", jt_info.image_base as i64).unwrap();
                                                        writeln!(ctx.ir, "  {ok1} = icmp eq i64 {ab}, {exp_ib}").unwrap();
                                                        writeln!(ctx.ir, "  {both} = and i1 {base_ok0}, {ok1}").unwrap();
                                                        both
                                                    }
                                                };
                                                let idx_val = ctx.load_val(ext.idx_vid);
                                                let sw_lbl = format!("bb{}_jt_idx_sw", bb_id.index());
                                                writeln!(ctx.ir, "  br i1 {final_ok}, label %{sw_lbl}, label %epilogue, !prof !0").unwrap();
                                                writeln!(ctx.ir, "{sw_lbl}:").unwrap();
                                                writeln!(ctx.ir, "  switch i64 {idx_val}, label %epilogue [").unwrap();
                                                for (case_i, bb_t) in idx_cases {
                                                    writeln!(ctx.ir, "    i64 {case_i}, label %bb{bb_t}").unwrap();
                                                }
                                                writeln!(ctx.ir, "  ]").unwrap();
                                                emitted_dense = true;
                                            }
                                        }
                                    }
                                    if !emitted_dense {
                                        let unrel = ctx.next_tmp();
                                        writeln!(ctx.ir, "  {unrel} = sub i64 {tgt}, %image_slide").unwrap();
                                        writeln!(ctx.ir, "  switch i64 {unrel}, label %epilogue [").unwrap();
                                        for (ip, idx) in scoped_targets {
                                            writeln!(ctx.ir, "    i64 {}, label %bb{idx}", ip as i64).unwrap();
                                        }
                                        writeln!(ctx.ir, "  ]").unwrap();
                                    }
                                } else {
                                    writeln!(ctx.ir, "  br label %epilogue").unwrap();
                                }
                            } else if ctx.spec.has_normal_return {
                                if ctx.opts.v2_deopt && !ctx.spec.rai_safe {
                                    let ok = ctx.next_tmp();
                                    writeln!(ctx.ir, "  {ok} = icmp eq i64 {tgt}, %entry_ret_rip").unwrap();
                                    writeln!(ctx.ir, "  br i1 {ok}, label %ret_normal, label %epilogue, !prof !0").unwrap();
                                } else {
                                    writeln!(ctx.ir, "  br label %ret_normal").unwrap();
                                }
                            } else {
                                writeln!(ctx.ir, "  br label %epilogue").unwrap();
                            }
                        }
                        aarch64_ir::ExitTarget::None => {
                            writeln!(ctx.ir, "  br label %epilogue").unwrap();
                        }
                    }
                }
            }
        } else {
            writeln!(ctx.ir, "  br label %epilogue").unwrap();
        }

    Ok(())
}
