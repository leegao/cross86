use std::collections::{BTreeMap, BTreeSet};

use aarch64_ir::{BranchTarget, ExitReason, ExitTarget, Opcode, StateSlot, SuperBlock, TerminatorKind};

/// Static register-usage and exit-behavior summary for a single lifted `SuperBlock`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FnRegSummary {
    /// Guest GPRs (bit 0..15 = RAX..R15) that may be read before being written on some path from entry.
    pub live_in_gprs: u16,
    /// Guest XMMs (bit 0..15 = XMM0..XMM15) that may be read before being written on some path from entry.
    pub live_in_xmms: u16,
    /// All guest GPRs written anywhere in this function.
    pub write_gprs: u16,
    /// All guest XMMs written anywhere in this function.
    pub write_xmms: u16,
    /// M7.5: Win64 callee-saved GPRs saved in entry prologue and restored from the exact same
    /// stack slot on every normal `ExitReason::Return` path (net-zero delta on normal return).
    pub restored_callee_saved_gprs: u16,
    /// M7.5: Win64 callee-saved XMMs (XMM6..XMM15) saved in entry prologue and restored identically
    /// on every normal `ExitReason::Return` path.
    pub restored_callee_saved_xmms: u16,
    /// M7.5: GPRs written in entry block before any intra-block fault (`#DE`), guaranteed defined
    /// before any `EARLY_EXIT` in the function.
    pub entry_def_before_ee_gprs: u16,
    /// M7.5: XMMs written in entry block before any intra-block fault (`#DE`).
    pub entry_def_before_ee_xmms: u16,
    /// Guest GPRs guaranteed to be written on ALL paths from entry to any normal `ExitReason::Return`.
    pub must_def_gprs_on_ret: u16,
    /// Guest XMMs guaranteed to be written on ALL paths from entry to any normal `ExitReason::Return`.
    pub must_def_xmms_on_ret: u16,
    /// For each direct `Call` target VA, GPRs guaranteed to be defined before reaching that callsite.
    pub call_must_def_gprs: BTreeMap<u64, u16>,
    /// For each direct `Call` target VA, XMMs guaranteed to be defined before reaching that callsite.
    pub call_must_def_xmms: BTreeMap<u64, u16>,
    /// For each direct `Call` target VA, whether flags are guaranteed to be fully defined before that callsite.
    pub call_must_def_flags: BTreeMap<u64, bool>,
    /// True if any path from entry may read architectural flags (`NZCV`/`PF`/`AF`) before defining them.
    pub reads_flags_live_in: bool,
    /// True if this function writes architectural flags (`NZCV`/`PF`/`AF`).
    pub writes_flags: bool,
    /// M7.6 (B9): True if every normal RET path overwrites x86 flags (NZCV/PF/AF).
    pub must_def_flags_on_ret: bool,
    /// True if this function reads or writes `DirectionFlag` / `DirectionStep`.
    pub touches_df: bool,
    /// True if this function touches segment registers, MXCSR, YMM highs, or x87 state.
    pub touches_cold_state: bool,
    /// True if this function has any non-`Return` exit (external call, `#DE` fault guard, indirect jump, etc.).
    pub has_early_exit: bool,
    /// True if this function has at least one normal `ExitReason::Return`.
    pub has_normal_return: bool,
    /// True if this function uses `GuestAddress` (needs `image_slide` from `AotContext`).
    pub uses_guest_addr: bool,
    /// All direct `TerminatorKind::Call` guest VA targets inside this function.
    pub direct_call_targets: BTreeSet<u64>,
    /// True if this function executes an indirect `TerminatorKind::Call` (`ExitTarget::Value`).
    pub has_indirect_call: bool,
}

/// Universal Dual-Entry Fast-ABI signature specification for EVERY native AOT function.
///
/// Every native AOT function is split into:
/// - Outer thunk `#c86_aot_fn_<rva>(ptr %state)` (registered in `.c86meta` for JIT->AOT entry)
/// - Inner fast body `internal fastcc %RetTy @#c86_aot_fn_<rva>_fast(...)` (used for ALL intra-module EC->EC calls)
///
/// There is NO legacy `AotContext*` direct-call fallback path: 100% of native AOT functions use this ABI.
/// Hardware register budgets for ARM64EC `fastcc` (zero hidden `sret` spills, zero stack args).
pub const MAX_FAST_RET_GPRS: usize = 6; // x2..x7 (x0 = ret_rip, x1 = written_mask)
pub const MAX_FAST_RET_XMMS: usize = 8; // v0..v7
pub const MAX_FAST_PARAM_GPRS_WITH_CTX: usize = 7; // x1..x7 (x0 = %state)
pub const MAX_FAST_PARAM_GPRS_NO_CTX: usize = 8; // x0..x7
pub const MAX_FAST_PARAM_XMMS: usize = 8; // v0..v7

/// Configurable register-passing budget for Phase 3.7 Pareto sweep (`6..8` GPRs, `4..8` XMMs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastAbiBudget {
    pub max_param_gprs_with_ctx: usize,
    pub max_param_gprs_no_ctx: usize,
    pub max_param_xmms: usize,
    pub max_ret_gprs: usize,
    pub max_ret_xmms: usize,
}

impl Default for FastAbiBudget {
    fn default() -> Self {
        Self {
            max_param_gprs_with_ctx: MAX_FAST_PARAM_GPRS_WITH_CTX,
            max_param_gprs_no_ctx: MAX_FAST_PARAM_GPRS_NO_CTX,
            max_param_xmms: MAX_FAST_PARAM_XMMS,
            max_ret_gprs: MAX_FAST_RET_GPRS,
            max_ret_xmms: MAX_FAST_RET_XMMS,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FastAbiSpec {
    /// Whether `%state` (`ptr`) is passed as parameter 0 (`x0`).
    /// False for pure zero-context leaf helpers (e.g. `leaf_mix`).
    pub needs_ctx_ptr: bool,
    /// Ordered list of guest GPR indices (0..15) passed directly as `fastcc` parameters (`len <= 7` or `8`).
    pub param_gprs: Vec<u8>,
    /// Ordered list of guest XMM indices (0..15) passed directly as `fastcc` parameters (`len <= 8`).
    pub param_xmms: Vec<u8>,
    /// Transitive live-in / partial-write GPRs NOT in `param_gprs` (passed in-place via `%state`).
    pub ctx_param_gprs: u16,
    /// Transitive live-in / partial-write XMMs NOT in `param_xmms` (passed in-place via `%state`).
    pub ctx_param_xmms: u16,
    /// Ordered list of guest GPR indices (0..15) returned directly in the `fastcc` return struct (`len <= 6`).
    /// Empty when `!has_normal_return` (the function always exits via `EARLY_EXIT`).
    pub ret_gprs: Vec<u8>,
    /// Ordered list of guest XMM indices (0..15) returned directly in the `fastcc` return struct (`len <= 8`).
    /// Empty when `!has_normal_return`.
    pub ret_xmms: Vec<u8>,
    /// Transitive written GPRs NOT in `ret_gprs` (stored in-place to `%state` on normal `RET`).
    pub ctx_ret_gprs: u16,
    /// Transitive written XMMs NOT in `ret_xmms` (stored in-place to `%state` on normal `RET`).
    pub ctx_ret_xmms: u16,
    /// Exact bitmask of GPRs held in this function's local SSA `%gpr_g` allocas.
    /// Any register outside `local_ssa_gprs` is untouched by this function (zero prologue/epilogue/call traffic).
    pub local_ssa_gprs: u16,
    /// Exact bitmask of XMMs held in this function's local SSA `%xmm_r` allocas.
    pub local_ssa_xmms: u16,
    /// Transitive `write_gprs` (including normal-returning callees), used for `EARLY_EXIT` / `written_mask` spilling.
    pub write_gprs: u16,
    /// Transitive `write_xmms` (including normal-returning callees), used for `EARLY_EXIT` / `written_mask` spilling.
    pub write_xmms: u16,
    /// M7.5: Subset of `write_gprs & local_ssa_gprs` guaranteed to hold a valid architectural value
    /// at every `EARLY_EXIT` (initialized at entry or written in entry block before any fault).
    /// Eliminates dynamic `%dirty_mask` OR updates in the body and branch-diamonds in leaf epilogues.
    pub static_dirty_gprs: u16,
    /// M7.5: Subset of `write_xmms & local_ssa_xmms` guaranteed valid at every `EARLY_EXIT`.
    pub static_dirty_xmms: u16,
    /// M7.5: Net-zero Win64 callee-saved GPRs restored identically on every normal RET.
    /// Excluded from normal-return Fast-ABI signatures (zero caller poisoning), and written back
    /// to `%state` ONLY on the cold `%cont_idx != 0` post-call continuation return path.
    pub restored_callee_saved_gprs: u16,
    /// M7.5: Net-zero Win64 callee-saved XMMs restored identically on every normal RET.
    pub restored_callee_saved_xmms: u16,
    /// M7.6: Subset of `restored_callee_saved_gprs` whose `%state` slot may have been overwritten
    /// by an intra-module callee's `ctx_param`/`ctx_ret` traffic during normal execution.
    /// Written back to `%state` at `ret_normal` without exposing the reg as modified to callers.
    pub restored_state_wb_gprs: u16,
    /// M7.6: Subset of `restored_callee_saved_xmms` requiring `%state` restore at `ret_normal`.
    pub restored_state_wb_xmms: u16,
    /// True if this function or any transitive callee may return `EARLY_EXIT` (`returned_rip == 0`).
    pub may_early_exit: bool,
    /// True if this function makes intra-module calls (needs an entry-hoisted relaxed SMC epoch check).
    pub has_intra_calls: bool,
    /// True if this function has at least one normal `ExitReason::Return`.
    /// When false, the return type is `{ i64, i64 }` (`{ 0, written_mask }`) and `ret_normal` is omitted.
    pub has_normal_return: bool,
    /// True if live-in x86 flags (`nzcv`, `pf`, `af`) are passed as 3 extra `i64` parameters.
    pub reads_flags_live_in: bool,
    /// M7.6 (B9): True if every normal return path overwrites flags (safe for callers to kill pre-call flags on l_cont).
    pub clobbers_flags_on_ret: bool,
    /// True if this function reads/writes `DF` (`%state[22]`, requires `needs_ctx_ptr = true`).
    pub touches_df: bool,
    /// True if this function touches cold state (`%gs_base`, MXCSR, etc., requires `needs_ctx_ptr = true`).
    pub touches_cold_state: bool,
    /// Phase 3.5: Proven statically Return-Address-Integrity safe (`[rsp_entry+0..8)` unmodified).
    pub rai_safe: bool,
    /// Phase 3.5: Transitively `rai_safe && !may_early_exit && has_normal_return` across all
    /// direct intra-module callees — allows bare native `bl`/`ret` with zero `ret_rip`/`wmask` check.
    pub bare_ret_safe: bool,
}

fn is_flag_reading_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::LoadNzcv
            | Opcode::LoadPf
            | Opcode::LoadAf
            | Opcode::NzcvSelect
            | Opcode::SelectNzcv
            | Opcode::Adc
            | Opcode::AdcWithFlags
            | Opcode::AdcNzcv
            | Opcode::NarrowAdc
            | Opcode::Sbb
            | Opcode::SbbWithFlags
            | Opcode::SbbNzcv
            | Opcode::NarrowSbb
            | Opcode::CarryInvert
            | Opcode::RmifNzcv
            | Opcode::ShiftFlags
            | Opcode::RotateFlags
            | Opcode::SetSmallNzv
    )
}

fn is_full_flag_defining_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::AddWithFlags
            | Opcode::AddNzcv
            | Opcode::SubWithFlags
            | Opcode::SubNzcv
            | Opcode::AndWithFlags
            | Opcode::TestNz
            | Opcode::TestZ
            | Opcode::StoreNzcv
            | Opcode::WriteRflags
    )
}

fn is_any_flag_writing_op(op: Opcode) -> bool {
    is_full_flag_defining_op(op)
        || matches!(
            op,
            Opcode::AdcWithFlags
                | Opcode::AdcNzcv
                | Opcode::NarrowAdc
                | Opcode::SbbWithFlags
                | Opcode::SbbNzcv
                | Opcode::NarrowSbb
                | Opcode::CarryInvert
                | Opcode::RmifNzcv
                | Opcode::ShiftFlags
                | Opcode::RotateFlags
                | Opcode::SetSmallNzv
                | Opcode::SignedMulRflags
                | Opcode::StorePf
                | Opcode::StoreAf
        )
}


/// Win64 callee-saved GPR bitmask: RBX(3), RBP(5), RSI(6), RDI(7), R12(12)..R15(15).
const WIN64_CALLEE_SAVED_GPRS: u16 =
    (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15);
/// Win64 callee-saved XMM bitmask: XMM6..XMM15.
const WIN64_CALLEE_SAVED_XMMS: u16 = 0xFFC0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StackOff {
    Top,
    Const(i64),
    Bottom,
}

impl StackOff {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (StackOff::Top, x) | (x, StackOff::Top) => x,
            (StackOff::Const(a), StackOff::Const(b)) if a == b => StackOff::Const(a),
            _ => StackOff::Bottom,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ValSym {
    RspPlus(i64),
    Imm(i64),
    InitGpr(u8),
    InitXmm(u8),
    LoadedSlot(i64, u32),
    Other,
}

fn eval_mem_rsp_slot(
    sb: &SuperBlock,
    base_ops: &[aarch64_ir::ValueId],
    aux: u64,
    syms: &BTreeMap<u32, ValSym>,
) -> Option<(i64, u32)> {
    let mo = aarch64_ir::MemoryOperand::decode(aux)?;
    let acc = sb.memory_access(mo.access())?;
    let bytes = acc.size().bytes() as u32;
    if base_ops.len() != 1 {
        return None;
    }
    let b_raw = sb.resolve_alias(base_ops[0]).unwrap_or(base_ops[0]).raw().get();
    let ValSym::RspPlus(base_off) = syms.get(&b_raw).copied().unwrap_or(ValSym::Other) else {
        return None;
    };
    let disp = match mo.offset() {
        aarch64_ir::MemoryOffset::Base => 0i64,
        aarch64_ir::MemoryOffset::Scaled(sc) => (sc as i64) * (bytes as i64),
        aarch64_ir::MemoryOffset::Unscaled(o) => o as i64,
        _ => return None,
    };
    Some((base_off.wrapping_add(disp), bytes))
}

fn resolve_call_ret_block(
    sb: &SuperBlock,
    return_address: aarch64_ir::ValueId,
    ip_to_bb: &BTreeMap<u64, usize>,
) -> Option<usize> {
    fn resolve_ip(sb: &SuperBlock, vid: aarch64_ir::ValueId, depth: u8) -> Option<u64> {
        if depth > 6 {
            return None;
        }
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
                resolve_ip(sb, *ops.first()?, depth + 1)
            }
            Opcode::AddConstant => {
                let ops = sb.operands(inst_id)?;
                Some(resolve_ip(sb, *ops.first()?, depth + 1)?.wrapping_add(inst.aux()))
            }
            _ => None,
        }
    }
    let ip = resolve_ip(sb, return_address, 0)?;
    ip_to_bb.get(&ip).copied()
}

/// M7.5: Detect Win64 callee-saved GPRs and XMMs saved in the entry prologue to constant
/// `rsp_0 + off` stack slots and restored from the exact same slots on EVERY normal `RET` path.
fn detect_restored_callee_saved(
    sb: &SuperBlock,
    num_blocks: usize,
    entry_idx: usize,
    ret_blocks: &[usize],
) -> (u16, u16) {
    if num_blocks == 0 || ret_blocks.is_empty() {
        return (0, 0);
    }

    // Build exact CFG edges (for Call, only connect to the actual return_address continuation).
    let mut ip_to_bb: BTreeMap<u64, usize> = BTreeMap::new();
    for (bb_id, blk) in sb.blocks() {
        let src = blk.entry_source().or_else(|| {
            sb.block_instructions(bb_id)
                .and_then(|mut it| it.next())
                .and_then(|iid| sb.instruction(iid))
                .and_then(|inst| inst.source())
        });
        if let Some(ip) = src.and_then(|s| sb.source(s)).map(|i| i.ip()) {
            ip_to_bb.entry(ip).or_insert(bb_id.index());
        }
    }

    // Step 1: Forward constant-RSP / RBP delta fixpoint.
    let mut rsp_in = vec![StackOff::Top; num_blocks];
    let mut rbp_in = vec![StackOff::Top; num_blocks];
    let mut preds_exact: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    rsp_in[entry_idx] = StackOff::Const(0);
    rbp_in[entry_idx] = StackOff::Bottom;

    let mut succs_exact: Vec<Vec<(usize, bool)>> = vec![Vec::new(); num_blocks];
    for (bb_id, blk) in sb.blocks() {
        let bi = bb_id.index();
        if let Some(term) = blk.terminator() {
            match term.kind() {
                TerminatorKind::Jump(dst) => {
                    let s = dst.block().index();
                    if s < num_blocks {
                        succs_exact[bi].push((s, false));
                        preds_exact[s].push(bi);
                    }
                }
                TerminatorKind::Branch { taken, skipped, .. } => {
                    for bt in [taken, skipped] {
                        if let BranchTarget::Block(dst) = bt {
                            let s = dst.block().index();
                            if s < num_blocks {
                                succs_exact[bi].push((s, false));
                                preds_exact[s].push(bi);
                            }
                        }
                    }
                }
                TerminatorKind::Call { return_address, .. } => {
                    if let Some(s) = resolve_call_ret_block(sb, return_address, &ip_to_bb) {
                        if s < num_blocks {
                            succs_exact[bi].push((s, true));
                            preds_exact[s].push(bi);
                        }
                    }
                }
                TerminatorKind::Exit { .. } => {}
            }
        }
    }

    let step_block = |bb_id: aarch64_ir::BlockId,
                      init_rsp: StackOff,
                      init_rbp: StackOff,
                      is_entry: bool,
                      saved_gpr: Option<&mut [Option<i64>; 16]>,
                      saved_xmm: Option<&mut [Option<i64>; 16]>,
                      clobbered_slots: Option<&mut Vec<(i64, u32)>>,
                      check_restored: Option<(&[Option<i64>; 16], &[Option<i64>; 16], &mut u16, &mut u16)>|
     -> (StackOff, StackOff) {
        let mut cur_rsp = init_rsp;
        let mut cur_rbp = init_rbp;
        let mut syms: BTreeMap<u32, ValSym> = BTreeMap::new();
        let mut written_gpr_entry = 0u16;
        let mut written_xmm_entry = 0u16;
        let mut saved_gpr = saved_gpr;
        let mut saved_xmm = saved_xmm;
        let mut clobbered_slots = clobbered_slots;
        let mut check_restored = check_restored;

        let Some(iter) = sb.block_instructions(bb_id) else {
            return (cur_rsp, cur_rbp);
        };
        for iid in iter {
            let Some(inst) = sb.instruction(iid) else { continue; };
            let op = inst.opcode();
            let ops = sb.operands(iid).unwrap_or(&[]);
            let res_ids: Vec<aarch64_ir::ValueId> = sb.result_ids(iid).map(|it| it.collect()).unwrap_or_default();
            let get_sym = |vid: aarch64_ir::ValueId, syms: &BTreeMap<u32, ValSym>| -> ValSym {
                let r = sb.resolve_alias(vid).unwrap_or(vid).raw().get();
                syms.get(&r).copied().unwrap_or(ValSym::Other)
            };

            match op {
                Opcode::Immediate => {
                    if let Some(&r0) = res_ids.first() {
                        syms.insert(r0.raw().get(), ValSym::Imm(inst.aux() as i64));
                    }
                }
                Opcode::Copy | Opcode::IntToAddress | Opcode::AddressToInt => {
                    if let (Some(&r0), Some(&op0)) = (res_ids.first(), ops.first()) {
                        let s0 = get_sym(op0, &syms);
                        syms.insert(r0.raw().get(), s0);
                    }
                }
                Opcode::AddConstant => {
                    if let (Some(&r0), Some(&op0)) = (res_ids.first(), ops.first()) {
                        if let ValSym::RspPlus(d) = get_sym(op0, &syms) {
                            syms.insert(r0.raw().get(), ValSym::RspPlus(d.wrapping_add(inst.aux() as i64)));
                        }
                    }
                }
                Opcode::Add | Opcode::AddressAdd | Opcode::AddWithFlags => {
                    if let (Some(&r0), Some(&a), Some(&b)) = (res_ids.first(), ops.first(), ops.get(1)) {
                        match (get_sym(a, &syms), get_sym(b, &syms)) {
                            (ValSym::RspPlus(d), ValSym::Imm(k)) | (ValSym::Imm(k), ValSym::RspPlus(d)) => {
                                syms.insert(r0.raw().get(), ValSym::RspPlus(d.wrapping_add(k)));
                            }
                            _ => {}
                        }
                    }
                }
                Opcode::Sub | Opcode::SubWithFlags => {
                    if let (Some(&r0), Some(&a), Some(&b)) = (res_ids.first(), ops.first(), ops.get(1)) {
                        if let (ValSym::RspPlus(d), ValSym::Imm(k)) = (get_sym(a, &syms), get_sym(b, &syms)) {
                            syms.insert(r0.raw().get(), ValSym::RspPlus(d.wrapping_sub(k)));
                        }
                    }
                }
                Opcode::ReadState => {
                    if let (Some(&r0), Some(slot)) = (res_ids.first(), StateSlot::decode(inst.aux())) {
                        let sym = match slot {
                            StateSlot::Gpr(4) => match cur_rsp {
                                StackOff::Const(d) => ValSym::RspPlus(d),
                                _ => ValSym::Other,
                            },
                            StateSlot::Gpr(5) => {
                                if is_entry && (written_gpr_entry & (1 << 5)) == 0 {
                                    ValSym::InitGpr(5)
                                } else if let StackOff::Const(d) = cur_rbp {
                                    ValSym::RspPlus(d)
                                } else {
                                    ValSym::Other
                                }
                            }
                            StateSlot::Gpr(g) if (g as usize) < 16 => {
                                if is_entry
                                    && (WIN64_CALLEE_SAVED_GPRS & (1u16 << g)) != 0
                                    && (written_gpr_entry & (1u16 << g)) == 0
                                {
                                    ValSym::InitGpr(g)
                                } else {
                                    ValSym::Other
                                }
                            }
                            StateSlot::Vector(r) if (r as usize) < 16 => {
                                if is_entry
                                    && (WIN64_CALLEE_SAVED_XMMS & (1u16 << r)) != 0
                                    && (written_xmm_entry & (1u16 << r)) == 0
                                {
                                    ValSym::InitXmm(r)
                                } else {
                                    ValSym::Other
                                }
                            }
                            _ => ValSym::Other,
                        };
                        syms.insert(r0.raw().get(), sym);
                    }
                }
                Opcode::Push => {
                    if ops.len() >= 2 {
                        let val_sym = get_sym(ops[0], &syms);
                        let addr_sym = get_sym(ops[1], &syms);
                        let nbytes = sb
                            .value(ops[0])
                            .map(|v| match v.ty() {
                                aarch64_ir::Type::I16 => 2i64,
                                aarch64_ir::Type::I32 => 4i64,
                                _ => 8i64,
                            })
                            .unwrap_or(8);
                        if let ValSym::RspPlus(d) = addr_sym {
                            let slot_off = d.wrapping_sub(nbytes);
                            if let Some(&r0) = res_ids.first() {
                                syms.insert(r0.raw().get(), ValSym::RspPlus(slot_off));
                            }
                            if let Some(&r1) = res_ids.get(1) {
                                syms.insert(r1.raw().get(), val_sym);
                            }
                            let mut is_init_save = false;
                            if is_entry && nbytes == 8 {
                                if let ValSym::InitGpr(g) = val_sym {
                                    if let Some(sg) = saved_gpr.as_mut() {
                                        if sg[g as usize].is_none() {
                                            sg[g as usize] = Some(slot_off);
                                            is_init_save = true;
                                        }
                                    }
                                }
                            }
                            if !is_init_save {
                                if let Some(clob) = clobbered_slots.as_mut() {
                                    clob.push((slot_off, nbytes as u32));
                                }
                            }
                        }
                    }
                }
                Opcode::Pop => {
                    if let Some(&op0) = ops.first() {
                        let addr_sym = get_sym(op0, &syms);
                        let nbytes = sb
                            .results(iid)
                            .and_then(|r| r.get(1))
                            .map(|v| match v.ty() {
                                aarch64_ir::Type::I16 => 2i64,
                                aarch64_ir::Type::I32 => 4i64,
                                _ => 8i64,
                            })
                            .unwrap_or(8);
                        if let ValSym::RspPlus(d) = addr_sym {
                            if let Some(&r0) = res_ids.first() {
                                syms.insert(r0.raw().get(), ValSym::RspPlus(d.wrapping_add(nbytes)));
                            }
                            if let Some(&r1) = res_ids.get(1) {
                                syms.insert(r1.raw().get(), ValSym::LoadedSlot(d, nbytes as u32));
                            }
                        }
                    }
                }
                Opcode::StoreMem => {
                    if ops.len() >= 2 {
                        let val_sym = get_sym(ops[0], &syms);
                        if let Some((slot_off, bytes)) = eval_mem_rsp_slot(sb, &ops[1..], inst.aux(), &syms) {
                            let mut is_init_save = false;
                            if is_entry {
                                match (val_sym, bytes) {
                                    (ValSym::InitGpr(g), 8) => {
                                        if let Some(sg) = saved_gpr.as_mut() {
                                            if sg[g as usize].is_none() {
                                                sg[g as usize] = Some(slot_off);
                                                is_init_save = true;
                                            }
                                        }
                                    }
                                    (ValSym::InitXmm(r), 16) => {
                                        if let Some(sx) = saved_xmm.as_mut() {
                                            if sx[r as usize].is_none() {
                                                sx[r as usize] = Some(slot_off);
                                                is_init_save = true;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if !is_init_save {
                                if let Some(clob) = clobbered_slots.as_mut() {
                                    clob.push((slot_off, bytes));
                                }
                            }
                        }
                    }
                }
                Opcode::LoadMem => {
                    if let (Some(&r0), Some((slot_off, bytes))) =
                        (res_ids.first(), eval_mem_rsp_slot(sb, ops, inst.aux(), &syms))
                    {
                        syms.insert(r0.raw().get(), ValSym::LoadedSlot(slot_off, bytes));
                    }
                }
                Opcode::WriteState => {
                    if let (Some(&op0), Some(slot)) = (ops.first(), StateSlot::decode(inst.aux())) {
                        let v_sym = get_sym(op0, &syms);
                        match slot {
                            StateSlot::Gpr(4) => {
                                cur_rsp = match v_sym {
                                    ValSym::RspPlus(d) => StackOff::Const(d),
                                    _ => StackOff::Bottom,
                                };
                            }
                            StateSlot::Gpr(5) => {
                                written_gpr_entry |= 1 << 5;
                                cur_rbp = match v_sym {
                                    ValSym::RspPlus(d) => StackOff::Const(d),
                                    _ => StackOff::Bottom,
                                };
                                if let Some((sg, _, rg, _)) = check_restored.as_mut() {
                                    if matches!((sg[5], v_sym), (Some(s_off), ValSym::LoadedSlot(l_off, 8)) if s_off == l_off) {
                                        **rg |= 1 << 5;
                                    } else {
                                        **rg &= !(1 << 5);
                                    }
                                }
                            }
                            StateSlot::Gpr(g) if (g as usize) < 16 => {
                                written_gpr_entry |= 1u16 << g;
                                if let Some((sg, _, rg, _)) = check_restored.as_mut() {
                                    if matches!((sg[g as usize], v_sym), (Some(s_off), ValSym::LoadedSlot(l_off, 8)) if s_off == l_off) {
                                        **rg |= 1u16 << g;
                                    } else {
                                        **rg &= !(1u16 << g);
                                    }
                                }
                            }
                            StateSlot::Vector(r) if (r as usize) < 16 => {
                                written_xmm_entry |= 1u16 << r;
                                if let Some((_, sx, _, rx)) = check_restored.as_mut() {
                                    if matches!((sx[r as usize], v_sym), (Some(s_off), ValSym::LoadedSlot(l_off, 16)) if s_off == l_off) {
                                        **rx |= 1u16 << r;
                                    } else {
                                        **rx &= !(1u16 << r);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        (cur_rsp, cur_rbp)
    };

    let mut changed = true;
    while changed {
        changed = false;
        for (bb_id, _) in sb.blocks() {
            let bi = bb_id.index();
            if rsp_in[bi] == StackOff::Top && rbp_in[bi] == StackOff::Top {
                continue;
            }
            let (out_rsp, out_rbp) =
                step_block(bb_id, rsp_in[bi], rbp_in[bi], bi == entry_idx, None, None, None, None);
            for &(s, is_call) in &succs_exact[bi] {
                let edge_rsp = if is_call {
                    match out_rsp {
                        StackOff::Const(d) => StackOff::Const(d.wrapping_add(8)),
                        other => other,
                    }
                } else {
                    out_rsp
                };
                let nr = rsp_in[s].meet(edge_rsp);
                let nb = rbp_in[s].meet(out_rbp);
                if nr != rsp_in[s] || nb != rbp_in[s] {
                    rsp_in[s] = nr;
                    rbp_in[s] = nb;
                    changed = true;
                }
            }
        }
    }

    // Step 2: Record entry-block callee-saved stack slots.
    let mut saved_gpr: [Option<i64>; 16] = [None; 16];
    let mut saved_xmm: [Option<i64>; 16] = [None; 16];
    let mut clobbered: Vec<(i64, u32)> = Vec::new();
    for (bb_id, _) in sb.blocks() {
        let bi = bb_id.index();
        if bi == entry_idx {
            let _ = step_block(
                bb_id,
                rsp_in[bi],
                rbp_in[bi],
                true,
                Some(&mut saved_gpr),
                Some(&mut saved_xmm),
                Some(&mut clobbered),
                None,
            );
        } else if rsp_in[bi] != StackOff::Top || rbp_in[bi] != StackOff::Top {
            let _ = step_block(
                bb_id,
                rsp_in[bi],
                rbp_in[bi],
                false,
                None,
                None,
                Some(&mut clobbered),
                None,
            );
        }
    }

    // Step 3: Invalidate any saved slot overlapped by another stack write.
    let overlaps = |a_off: i64, a_sz: u32, b_off: i64, b_sz: u32| -> bool {
        let a_end = a_off.saturating_add(a_sz as i64);
        let b_end = b_off.saturating_add(b_sz as i64);
        a_off < b_end && b_off < a_end
    };
    for g in 0..16 {
        if let Some(off) = saved_gpr[g] {
            if clobbered.iter().any(|&(co, cs)| overlaps(off, 8, co, cs)) {
                saved_gpr[g] = None;
            }
        }
    }
    for r in 0..16 {
        if let Some(off) = saved_xmm[r] {
            if clobbered.iter().any(|&(co, cs)| overlaps(off, 16, co, cs)) {
                saved_xmm[r] = None;
            }
        }
    }

    if saved_gpr.iter().all(|x| x.is_none()) && saved_xmm.iter().all(|x| x.is_none()) {
        return (0, 0);
    }

    // Step 4: Forward must-restored fixpoint across blocks (handles both inline and shared epilogues).
    let mut rest_in_g = vec![0xFFFFu16; num_blocks];
    let mut rest_in_x = vec![0xFFFFu16; num_blocks];
    let mut rest_out_g = vec![0xFFFFu16; num_blocks];
    let mut rest_out_x = vec![0xFFFFu16; num_blocks];
    rest_in_g[entry_idx] = 0;
    rest_in_x[entry_idx] = 0;

    let mut r_changed = true;
    while r_changed {
        r_changed = false;
        for (bb_id, _) in sb.blocks() {
            let bi = bb_id.index();
            let (ig, ix) = if bi == entry_idx {
                (0u16, 0u16)
            } else if preds_exact[bi].is_empty() {
                (0u16, 0u16)
            } else {
                let mut g = 0xFFFFu16;
                let mut x = 0xFFFFu16;
                for &p in &preds_exact[bi] {
                    g &= rest_out_g[p];
                    x &= rest_out_x[p];
                }
                (g, x)
            };
            let mut og = ig;
            let mut ox = ix;
            if rsp_in[bi] != StackOff::Top || rbp_in[bi] != StackOff::Top {
                let _ = step_block(
                    bb_id,
                    rsp_in[bi],
                    rbp_in[bi],
                    bi == entry_idx,
                    None,
                    None,
                    None,
                    Some((&saved_gpr, &saved_xmm, &mut og, &mut ox)),
                );
            } else {
                og = 0;
                ox = 0;
            }
            if ig != rest_in_g[bi] || ix != rest_in_x[bi] || og != rest_out_g[bi] || ox != rest_out_x[bi] {
                rest_in_g[bi] = ig;
                rest_in_x[bi] = ix;
                rest_out_g[bi] = og;
                rest_out_x[bi] = ox;
                r_changed = true;
            }
        }
    }

    let mut all_g = 0xFFFFu16;
    let mut all_x = 0xFFFFu16;
    for &rb in ret_blocks {
        all_g &= rest_out_g[rb];
        all_x &= rest_out_x[rb];
    }
    (all_g & WIN64_CALLEE_SAVED_GPRS, all_x & WIN64_CALLEE_SAVED_XMMS)
}

/// Compute exact local register liveness (`live_in_gprs`, `live_in_xmms`), forward `must_def`
/// sets, and side-effect metadata for a single `SuperBlock`.
pub fn compute_fn_reg_summary(sb: &SuperBlock) -> FnRegSummary {
    let mut summary = FnRegSummary::default();
    let num_blocks = sb.blocks().count();
    if num_blocks == 0 {
        return summary;
    }

    let mut use_gpr = vec![0u16; num_blocks];
    let mut def_gpr = vec![0u16; num_blocks];
    let mut use_xmm = vec![0u16; num_blocks];
    let mut def_xmm = vec![0u16; num_blocks];
    let mut use_flg = vec![false; num_blocks];
    let mut def_flg = vec![false; num_blocks];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    let mut ret_blocks: Vec<usize> = Vec::new();
    let mut call_blocks: Vec<(usize, u64)> = Vec::new();
    let mut has_indirect_call = false;

    for (bb_id, blk) in sb.blocks() {
        let bi = bb_id.index();
        if let Some(iter) = sb.block_instructions(bb_id) {
            for iid in iter {
                let Some(inst) = sb.instruction(iid) else { continue; };
                let op = inst.opcode();
                if op == Opcode::GuestAddress {
                    summary.uses_guest_addr = true;
                }
                if is_flag_reading_op(op) && !def_flg[bi] {
                    use_flg[bi] = true;
                }
                if is_any_flag_writing_op(op) {
                    summary.writes_flags = true;
                    if is_full_flag_defining_op(op) {
                        def_flg[bi] = true;
                    }
                }
                match op {
                    Opcode::ReadState => {
                        if let Some(slot) = StateSlot::decode(inst.aux()) {
                            match slot {
                                StateSlot::Gpr(g) if (g as usize) < 16 => {
                                    let bit = 1u16 << g;
                                    if (def_gpr[bi] & bit) == 0 {
                                        use_gpr[bi] |= bit;
                                    }
                                }
                                StateSlot::Vector(r) if (r as usize) < 16 => {
                                    let bit = 1u16 << r;
                                    if (def_xmm[bi] & bit) == 0 {
                                        use_xmm[bi] |= bit;
                                    }
                                }
                                StateSlot::Flags => {
                                    if !def_flg[bi] {
                                        use_flg[bi] = true;
                                    }
                                }
                                StateSlot::DirectionFlag | StateSlot::DirectionStep => {
                                    summary.touches_df = true;
                                }
                                StateSlot::InstructionPointer => {}
                                _ => {
                                    summary.touches_cold_state = true;
                                }
                            }
                        }
                    }
                    Opcode::WriteState => {
                        if let Some(slot) = StateSlot::decode(inst.aux()) {
                            match slot {
                                StateSlot::Gpr(g) if (g as usize) < 16 => {
                                    let bit = 1u16 << g;
                                    def_gpr[bi] |= bit;
                                    summary.write_gprs |= bit;
                                }
                                StateSlot::Vector(r) if (r as usize) < 16 => {
                                    let bit = 1u16 << r;
                                    def_xmm[bi] |= bit;
                                    summary.write_xmms |= bit;
                                }
                                StateSlot::Flags => {
                                    def_flg[bi] = true;
                                    summary.writes_flags = true;
                                }
                                StateSlot::DirectionFlag | StateSlot::DirectionStep => {
                                    summary.touches_df = true;
                                }
                                StateSlot::InstructionPointer => {}
                                _ => {
                                    summary.touches_cold_state = true;
                                }
                            }
                        }
                    }
                    Opcode::SignedDivide | Opcode::UnsignedDivide | Opcode::UnsignedDivideWide => {
                        summary.has_early_exit = true;
                        summary.uses_guest_addr = true;
                    }
                    _ => {}
                }
            }
        }
        if let Some(term) = blk.terminator() {
            match term.kind() {
                TerminatorKind::Jump(dst) => {
                    if dst.block().index() < num_blocks {
                        let s = dst.block().index();
                        succs[bi].push(s);
                        preds[s].push(bi);
                    }
                }
                TerminatorKind::Branch { taken, skipped, .. } => {
                    for bt in [taken, skipped] {
                        match bt {
                            BranchTarget::Block(dst) => {
                                if dst.block().index() < num_blocks {
                                    let s = dst.block().index();
                                    succs[bi].push(s);
                                    preds[s].push(bi);
                                }
                            }
                            BranchTarget::Exit { reason, .. } => {
                                if matches!(reason, ExitReason::Return) {
                                    summary.has_normal_return = true;
                                    ret_blocks.push(bi);
                                } else {
                                    summary.has_early_exit = true;
                                }
                            }
                        }
                    }
                }
                TerminatorKind::Call { target, .. } => {
                    if let ExitTarget::Guest(ip) = target {
                        summary.direct_call_targets.insert(ip);
                        call_blocks.push((bi, ip));
                    } else {
                        summary.has_early_exit = true;
                        has_indirect_call = true;
                    }
                    // Conservatively connect to all later blocks in the SuperBlock that are
                    // Alternate/post-call continuations so registers read after CALL are live-in.
                    for (other_id, _) in sb.blocks() {
                        let oi = other_id.index();
                        if oi > bi && oi < num_blocks {
                            succs[bi].push(oi);
                            preds[oi].push(bi);
                        }
                    }
                }
                TerminatorKind::Exit { reason, .. } => {
                    if matches!(reason, ExitReason::Return) {
                        summary.has_normal_return = true;
                        ret_blocks.push(bi);
                    } else {
                        summary.has_early_exit = true;
                    }
                }
            }
        }
    }

    // 1. Backward liveness fixpoint over CFG blocks
    let mut live_in_g = vec![0u16; num_blocks];
    let mut live_in_x = vec![0u16; num_blocks];
    let mut live_in_f = vec![false; num_blocks];

    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..num_blocks).rev() {
            let mut out_g = 0u16;
            let mut out_x = 0u16;
            let mut out_f = false;
            for &s in &succs[bi] {
                out_g |= live_in_g[s];
                out_x |= live_in_x[s];
                out_f |= live_in_f[s];
            }
            let in_g = use_gpr[bi] | (out_g & !def_gpr[bi]);
            let in_x = use_xmm[bi] | (out_x & !def_xmm[bi]);
            let in_f = use_flg[bi] || (out_f && !def_flg[bi]);
            if in_g != live_in_g[bi] || in_x != live_in_x[bi] || in_f != live_in_f[bi] {
                live_in_g[bi] = in_g;
                live_in_x[bi] = in_x;
                live_in_f[bi] = in_f;
                changed = true;
            }
        }
    }

    let entry_idx = sb.blocks().next().map(|(id, _)| id.index()).unwrap_or(0);
    summary.live_in_gprs = live_in_g[entry_idx];
    summary.live_in_xmms = live_in_x[entry_idx];
    summary.reads_flags_live_in = live_in_f[entry_idx];

    // 2. Forward must-def dataflow fixpoint (intersection over predecessors)
    // Guarantees partial-write soundness: any register in `ret_gprs` NOT must-defined on all
    // paths to `RET` is automatically added to `param_gprs` so untaken branches preserve it.
    let mut must_in_g = vec![0xFFFFu16; num_blocks];
    let mut must_in_x = vec![0xFFFFu16; num_blocks];
    let mut must_in_f = vec![true; num_blocks];
    let mut must_out_g = vec![0xFFFFu16; num_blocks];
    let mut must_out_x = vec![0xFFFFu16; num_blocks];
    let mut must_out_f = vec![true; num_blocks];
    must_in_g[entry_idx] = 0;
    must_in_x[entry_idx] = 0;
    must_in_f[entry_idx] = false;
    must_out_g[entry_idx] = def_gpr[entry_idx];
    must_out_x[entry_idx] = def_xmm[entry_idx];
    must_out_f[entry_idx] = def_flg[entry_idx];

    let mut m_changed = true;
    while m_changed {
        m_changed = false;
        for bi in 0..num_blocks {
            let (in_g, in_x, in_f) = if bi == entry_idx {
                (0u16, 0u16, false)
            } else if preds[bi].is_empty() {
                (0u16, 0u16, false)
            } else {
                let mut ig = 0xFFFFu16;
                let mut ix = 0xFFFFu16;
                let mut iflg = true;
                for &p in &preds[bi] {
                    ig &= must_out_g[p];
                    ix &= must_out_x[p];
                    iflg &= must_out_f[p];
                }
                (ig, ix, iflg)
            };
            let og = in_g | def_gpr[bi];
            let ox = in_x | def_xmm[bi];
            let oflg = in_f || def_flg[bi];
            if in_g != must_in_g[bi]
                || in_x != must_in_x[bi]
                || in_f != must_in_f[bi]
                || og != must_out_g[bi]
                || ox != must_out_x[bi]
                || oflg != must_out_f[bi]
            {
                must_in_g[bi] = in_g;
                must_in_x[bi] = in_x;
                must_in_f[bi] = in_f;
                must_out_g[bi] = og;
                must_out_x[bi] = ox;
                must_out_f[bi] = oflg;
                m_changed = true;
            }
        }
    }

    if !ret_blocks.is_empty() {
        let mut mg = 0xFFFFu16;
        let mut mx = 0xFFFFu16;
        for &rb in &ret_blocks {
            mg &= must_out_g[rb];
            mx &= must_out_x[rb];
        }
        summary.must_def_gprs_on_ret = mg;
        summary.must_def_xmms_on_ret = mx;
        summary.must_def_flags_on_ret = ret_blocks.iter().all(|&rb| must_out_f[rb]);
    }

    for (cb, ip) in call_blocks {
        summary
            .call_must_def_gprs
            .entry(ip)
            .and_modify(|m| *m &= must_out_g[cb])
            .or_insert(must_out_g[cb]);
        summary
            .call_must_def_xmms
            .entry(ip)
            .and_modify(|m| *m &= must_out_x[cb])
            .or_insert(must_out_x[cb]);
        summary
            .call_must_def_flags
            .entry(ip)
            .and_modify(|f| *f &= must_out_f[cb])
            .or_insert(must_out_f[cb]);
    }

    // 3. M7.5: Compute entry-block defs guaranteed before any intra-block fault (`#DE`).
    if let Some((entry_bb_id, _)) = sb.blocks().next() {
        if let Some(iter) = sb.block_instructions(entry_bb_id) {
            for iid in iter {
                let Some(inst) = sb.instruction(iid) else { continue; };
                match inst.opcode() {
                    Opcode::SignedDivide | Opcode::UnsignedDivide | Opcode::UnsignedDivideWide => {
                        break;
                    }
                    Opcode::WriteState => {
                        if let Some(slot) = StateSlot::decode(inst.aux()) {
                            match slot {
                                StateSlot::Gpr(g) if (g as usize) < 16 => {
                                    summary.entry_def_before_ee_gprs |= 1u16 << g;
                                }
                                StateSlot::Vector(r) if (r as usize) < 16 => {
                                    summary.entry_def_before_ee_xmms |= 1u16 << r;
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 4. M7.5: Detect net-zero Win64 callee-saved prologue/epilogue save/restore pairs.
    // Functions with indirect calls can emit post-call continuations that re-enter after
    // spilling clobbered callee-saved regs into `%state`, so skip stripping for them.
    summary.has_indirect_call = has_indirect_call;
    if !has_indirect_call {
        let (rest_g, rest_x) = detect_restored_callee_saved(sb, num_blocks, entry_idx, &ret_blocks);
        summary.restored_callee_saved_gprs = rest_g & summary.write_gprs;
        summary.restored_callee_saved_xmms = rest_x & summary.write_xmms;
    }

    summary
}

/// Convert a 16-bit register mask into an ordered `Vec<u8>`.
fn mask_to_regs(mask: u16) -> Vec<u8> {
    (0u8..16).filter(|&r| (mask & (1u16 << r)) != 0).collect()
}

fn regs_to_mask(regs: &[u8]) -> u16 {
    let mut m = 0u16;
    for &r in regs {
        if r < 16 {
            m |= 1u16 << r;
        }
    }
    m
}

/// Win64 hot-first GPR priority for `fastcc` parameters (argument regs + RSP + RAX + volatiles before callee-saved).
const PARAM_GPR_PRIORITY: [u8; 16] = [1, 2, 8, 9, 4, 0, 10, 11, 3, 5, 6, 7, 12, 13, 14, 15];
/// Win64 hot-first GPR priority for `fastcc` returns (RAX + RSP + volatiles before callee-saved).
const RET_GPR_PRIORITY: [u8; 16] = [0, 4, 1, 2, 8, 9, 10, 11, 3, 5, 6, 7, 12, 13, 14, 15];
/// Win64 hot-first XMM priority (volatile XMM0..XMM5 before XMM6..XMM15).
const XMM_PRIORITY: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Partition `mask` into `(hot_regs_sorted, overflow_ctx_mask)` under `cap`, prioritizing
/// registers in `local_mask` first and then `priority` order.
fn select_hot_regs(mask: u16, local_mask: u16, priority: &[u8; 16], cap: usize) -> (Vec<u8>, u16) {
    if (mask.count_ones() as usize) <= cap {
        return (mask_to_regs(mask), 0);
    }
    let mut chosen = 0u16;
    let mut count = 0usize;
    // Tier 1: locally touched registers first
    for &r in priority {
        if count >= cap {
            break;
        }
        let bit = 1u16 << r;
        if (mask & local_mask & bit) != 0 && (chosen & bit) == 0 {
            chosen |= bit;
            count += 1;
        }
    }
    // Tier 2: remaining registers in priority order
    for &r in priority {
        if count >= cap {
            break;
        }
        let bit = 1u16 << r;
        if (mask & bit) != 0 && (chosen & bit) == 0 {
            chosen |= bit;
            count += 1;
        }
    }
    (mask_to_regs(chosen), mask & !chosen)
}

/// 2-pass interprocedural call-graph fixpoint computing **Universal Dual-Entry Fast-ABI**
/// signatures for **100% of native functions** in a module (zero rejections, zero legacy
/// `AotContext*` direct-call fallback).
pub fn compute_module_fast_abi(
    module_sbs: &BTreeMap<u64, &SuperBlock>,
) -> BTreeMap<u64, FastAbiSpec> {
    compute_module_fast_abi_with_pdata(module_sbs, 0, None)
}

/// Phase 3.2: Compute module-wide fast ABI specs using CFG-verified PE `.pdata` summaries
/// whenever available (retiring heuristic `detect_restored_callee_saved()` for every
/// `.pdata`-verified function).
pub fn compute_module_fast_abi_with_pdata(
    module_sbs: &BTreeMap<u64, &SuperBlock>,
    image_base: u64,
    verified_pdata: Option<&std::collections::HashMap<u32, crate::pdata_verify::VerifiedAbiSummary>>,
) -> BTreeMap<u64, FastAbiSpec> {
    compute_module_fast_abi_with_budget(module_sbs, image_base, verified_pdata, FastAbiBudget::default())
}

pub fn compute_module_fast_abi_with_budget(
    module_sbs: &BTreeMap<u64, &SuperBlock>,
    image_base: u64,
    verified_pdata: Option<&std::collections::HashMap<u32, crate::pdata_verify::VerifiedAbiSummary>>,
    budget: FastAbiBudget,
) -> BTreeMap<u64, FastAbiSpec> {
    let mut summaries: BTreeMap<u64, FnRegSummary> = module_sbs
        .iter()
        .map(|(&va, sb)| {
            let mut sum = compute_fn_reg_summary(sb);
            if let Some(vmap) = verified_pdata {
                let rva = va.saturating_sub(image_base) as u32;
                if let Some(vp) = vmap.get(&rva) {
                    if !vp.is_pdata_less_leaf {
                        let mut g_mask = 0u16;
                        for &r in &vp.verified_saved_gprs {
                            if r < 16 { g_mask |= 1u16 << r; }
                        }
                        let mut x_mask = 0u16;
                        for &r in &vp.verified_saved_xmms {
                            if r < 16 { x_mask |= 1u16 << r; }
                        }
                        // Retire heuristic detect_restored_callee_saved(): trust CFG-verified .pdata!
                        sum.restored_callee_saved_gprs = g_mask & sum.write_gprs;
                        sum.restored_callee_saved_xmms = x_mask & sum.write_xmms;
                    }
                }
            }
            (va, sum)
        })
        .collect();

    // Mark calls to targets outside `module_sbs` as external early exits.
    // Also detect functions with external calls (which emit post-call continuation thunks):
    // when a continuation re-enters mid-function after an external call spilled clobbered
    // callee-saved registers into `%state`, `ret_normal` MUST write the popped values back
    // to `%state`, so we keep restored callee-saved regs in normal-return write masks for
    // functions that can have post-call continuations.
    let known_vas: BTreeSet<u64> = module_sbs.keys().copied().collect();
    let mut sync_ext_call_vas: BTreeSet<u64> = BTreeSet::new();
    for (&va, s) in summaries.iter_mut() {
        let mut intra = BTreeSet::new();
        let mut has_ext_call = false;
        for &tgt in &s.direct_call_targets {
            if known_vas.contains(&tgt) {
                intra.insert(tgt);
            } else {
                s.has_early_exit = true;
                has_ext_call = true;
            }
        }
        if has_ext_call || s.has_indirect_call {
            // Unknown #82: Synchronous external/indirect calls (`@__c86_ext_call`) execute
            // in-place without unwinding AOT callers. Any live register held in a caller's
            // local SSA must be coherent in `%state` before entry and reloaded after return.
            sync_ext_call_vas.insert(va);
            s.restored_callee_saved_gprs = 0;
            s.restored_callee_saved_xmms = 0;
        }
        s.direct_call_targets = intra;
    }

    // Pass 1: Propagate transitive write masks, early-exit flags, and live-in requirements
    // across the intra-module call graph until fixpoint.
    let mut trans_live_g: BTreeMap<u64, u16> = summaries
        .iter()
        .map(|(&va, s)| {
            let m = if sync_ext_call_vas.contains(&va) { 0xFFFF } else { s.live_in_gprs };
            (va, m)
        })
        .collect();
    let mut trans_live_x: BTreeMap<u64, u16> = summaries
        .iter()
        .map(|(&va, s)| {
            let m = if sync_ext_call_vas.contains(&va) { 0xFFFF } else { s.live_in_xmms };
            (va, m)
        })
        .collect();
    // M7.5: Net-zero callee-saved registers restored identically on every normal RET do NOT
    // appear modified to callers after normal return, breaking transitive ABI poisoning.
    let mut trans_write_g: BTreeMap<u64, u16> = summaries
        .iter()
        .map(|(&va, s)| {
            let m = if sync_ext_call_vas.contains(&va) {
                0xFFFF
            } else {
                s.write_gprs & !s.restored_callee_saved_gprs
            };
            (va, m)
        })
        .collect();
    let mut trans_write_x: BTreeMap<u64, u16> = summaries
        .iter()
        .map(|(&va, s)| {
            let m = if sync_ext_call_vas.contains(&va) {
                0xFFFF
            } else {
                s.write_xmms & !s.restored_callee_saved_xmms
            };
            (va, m)
        })
        .collect();
    let mut trans_early: BTreeMap<u64, bool> = summaries
        .iter()
        .map(|(&va, s)| (va, s.has_early_exit || !s.has_normal_return))
        .collect();
    let mut trans_flags_in: BTreeMap<u64, bool> = summaries.iter().map(|(&va, s)| (va, s.reads_flags_live_in)).collect();

    let mut changed = true;
    while changed {
        changed = false;
        for (&va, s) in &summaries {
            let mut lg = trans_live_g[&va];
            let mut lx = trans_live_x[&va];
            let mut wg = trans_write_g[&va];
            let mut wx = trans_write_x[&va];
            let mut ee = trans_early[&va];
            let mut fi = trans_flags_in[&va];
            for &callee in &s.direct_call_targets {
                let c_must_g = s.call_must_def_gprs.get(&callee).copied().unwrap_or(0);
                let c_must_x = s.call_must_def_xmms.get(&callee).copied().unwrap_or(0);
                let c_must_f = s.call_must_def_flags.get(&callee).copied().unwrap_or(false);
                lg |= trans_live_g[&callee] & !c_must_g;
                lx |= trans_live_x[&callee] & !c_must_x;
                // Only union callee's write masks if callee can return normally to caller;
                // noreturn callees always spill their own dirty regs on EARLY_EXIT.
                if summaries[&callee].has_normal_return {
                    wg |= trans_write_g[&callee] & !s.restored_callee_saved_gprs;
                    wx |= trans_write_x[&callee] & !s.restored_callee_saved_xmms;
                }
                if trans_early[&callee] {
                    ee = true;
                }
                if trans_flags_in[&callee] && !c_must_f {
                    fi = true;
                }
            }
            if lg != trans_live_g[&va]
                || lx != trans_live_x[&va]
                || wg != trans_write_g[&va]
                || wx != trans_write_x[&va]
                || ee != trans_early[&va]
                || fi != trans_flags_in[&va]
            {
                trans_live_g.insert(va, lg);
                trans_live_x.insert(va, lx);
                trans_write_g.insert(va, wg);
                trans_write_x.insert(va, wx);
                trans_early.insert(va, ee);
                trans_flags_in.insert(va, fi);
                changed = true;
            }
        }
    }

    // Pass 2a: Register-Budgeted Partition for 100% of functions (ZERO sret, ZERO stack args!).
    let mut specs = BTreeMap::new();
    for (&va, s) in &summaries {
        let has_intra_calls = !s.direct_call_targets.is_empty();
        let has_normal_return = s.has_normal_return;
        let may_early_exit = trans_early[&va];
        let (raw_pg, raw_px, raw_rg, raw_rx) = if has_normal_return {
            // Partial-write soundness: any returned register not must-defined on all paths to RET
            // must also be initialized on entry so untaken branches preserve caller's value.
            let pg = trans_live_g[&va] | (trans_write_g[&va] & !s.must_def_gprs_on_ret);
            let px = trans_live_x[&va] | (trans_write_x[&va] & !s.must_def_xmms_on_ret);
            (pg, px, trans_write_g[&va], trans_write_x[&va])
        } else {
            (trans_live_g[&va], trans_live_x[&va], 0u16, 0u16)
        };

        let mut needs_ctx_ptr = may_early_exit
            || !has_normal_return
            || s.uses_guest_addr
            || has_intra_calls
            || s.touches_df
            || s.touches_cold_state
            || (raw_rg.count_ones() as usize) > budget.max_ret_gprs
            || (raw_rx.count_ones() as usize) > budget.max_ret_xmms
            || (raw_pg.count_ones() as usize) > budget.max_param_gprs_no_ctx
            || (raw_px.count_ones() as usize) > budget.max_param_xmms;
        let param_gpr_cap = if needs_ctx_ptr {
            budget.max_param_gprs_with_ctx
        } else {
            budget.max_param_gprs_no_ctx
        };
        if (raw_pg.count_ones() as usize) > param_gpr_cap {
            needs_ctx_ptr = true;
        }
        let param_gpr_cap = if needs_ctx_ptr {
            budget.max_param_gprs_with_ctx
        } else {
            budget.max_param_gprs_no_ctx
        };

        let local_pg = s.live_in_gprs | (s.write_gprs & !s.must_def_gprs_on_ret);
        let local_px = s.live_in_xmms | (s.write_xmms & !s.must_def_xmms_on_ret);
        let (param_gprs, ctx_param_gprs) =
            select_hot_regs(raw_pg, local_pg, &PARAM_GPR_PRIORITY, param_gpr_cap);
        let (param_xmms, ctx_param_xmms) =
            select_hot_regs(raw_px, local_px, &XMM_PRIORITY, budget.max_param_xmms);
        let local_ret_g = s.write_gprs & !s.restored_callee_saved_gprs;
        let local_ret_x = s.write_xmms & !s.restored_callee_saved_xmms;
        let (ret_gprs, ctx_ret_gprs) =
            select_hot_regs(raw_rg, local_ret_g, &RET_GPR_PRIORITY, budget.max_ret_gprs);
        let (ret_xmms, ctx_ret_xmms) =
            select_hot_regs(raw_rx, local_ret_x, &XMM_PRIORITY, budget.max_ret_xmms);

        if (ctx_param_gprs | ctx_param_xmms | ctx_ret_gprs | ctx_ret_xmms) != 0 {
            needs_ctx_ptr = true;
        }

        specs.insert(
            va,
            FastAbiSpec {
                needs_ctx_ptr,
                param_gprs,
                param_xmms,
                ctx_param_gprs,
                ctx_param_xmms,
                ret_gprs,
                ret_xmms,
                ctx_ret_gprs,
                ctx_ret_xmms,
                local_ssa_gprs: 0,
                local_ssa_xmms: 0,
                write_gprs: trans_write_g[&va] | s.write_gprs,
                write_xmms: trans_write_x[&va] | s.write_xmms,
                static_dirty_gprs: 0,
                static_dirty_xmms: 0,
                restored_callee_saved_gprs: s.restored_callee_saved_gprs,
                restored_callee_saved_xmms: s.restored_callee_saved_xmms,
                restored_state_wb_gprs: 0,
                restored_state_wb_xmms: 0,
                may_early_exit,
                has_intra_calls,
                has_normal_return,
                reads_flags_live_in: trans_flags_in[&va],
                clobbers_flags_on_ret: s.must_def_flags_on_ret,
                touches_df: s.touches_df,
                touches_cold_state: s.touches_cold_state,
                rai_safe: false,
                bare_ret_safe: false,
            },
        );
    }

    // Pass 2b: Demote callee-only `%state`-overflow registers out of wrapper callers' fast slots,
    // so innocent wrappers do ZERO work for cold registers that only deep callees touch via `%state`.
    let mut demote_changed = true;
    while demote_changed {
        demote_changed = false;
        let fast_in_g_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.param_gprs))).collect();
        let fast_out_g_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.ret_gprs))).collect();
        let fast_in_x_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.param_xmms))).collect();
        let fast_out_x_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.ret_xmms))).collect();

        for (&va, s) in &summaries {
            let sp = specs.get_mut(&va).unwrap();
            if !sp.needs_ctx_ptr {
                continue;
            }
            let mut active_g = s.live_in_gprs | s.write_gprs;
            // B7: ARM64EC has ZERO callee-saved 128-bit Q registers. For non-leaf functions that
            // already take `%state`, keeping callee-only XMMs in `%state` avoids spilling `q0..q7`
            // across every unrelated `bl` call in the function (marshal directly to/from `%state`
            // at the specific callsites that need them).
            let active_x = if sp.has_intra_calls {
                s.live_in_xmms | s.write_xmms
            } else {
                let mut ax = s.live_in_xmms | s.write_xmms;
                for &callee in &s.direct_call_targets {
                    ax |= fast_in_x_map[&callee] | fast_out_x_map[&callee];
                }
                ax
            };
            for &callee in &s.direct_call_targets {
                active_g |= fast_in_g_map[&callee] | fast_out_g_map[&callee];
            }
            let cur_pg = regs_to_mask(&sp.param_gprs);
            let cur_rg = regs_to_mask(&sp.ret_gprs);
            let cur_px = regs_to_mask(&sp.param_xmms);
            let cur_rx = regs_to_mask(&sp.ret_xmms);
            let new_pg = cur_pg & active_g;
            let new_rg = cur_rg & active_g;
            let new_px = cur_px & active_x;
            let new_rx = cur_rx & active_x;
            if new_pg != cur_pg || new_rg != cur_rg || new_px != cur_px || new_rx != cur_rx {
                sp.ctx_param_gprs |= cur_pg & !new_pg;
                sp.ctx_ret_gprs |= cur_rg & !new_rg;
                sp.ctx_param_xmms |= cur_px & !new_px;
                sp.ctx_ret_xmms |= cur_rx & !new_rx;
                sp.param_gprs = mask_to_regs(new_pg);
                sp.ret_gprs = mask_to_regs(new_rg);
                sp.param_xmms = mask_to_regs(new_px);
                sp.ret_xmms = mask_to_regs(new_rx);
                demote_changed = true;
            }
        }
    }

    // Pass 3: Compute exact `local_ssa_gprs` / `local_ssa_xmms` for each function.
    let fast_in_g_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.param_gprs))).collect();
    let fast_out_g_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.ret_gprs))).collect();
    let fast_in_x_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.param_xmms))).collect();
    let fast_out_x_map: BTreeMap<u64, u16> = specs.iter().map(|(&va, sp)| (va, regs_to_mask(&sp.ret_xmms))).collect();
    for (&va, s) in &summaries {
        let mut ssa_g = s.live_in_gprs | s.write_gprs | fast_in_g_map[&va] | fast_out_g_map[&va];
        let mut ssa_x = s.live_in_xmms | s.write_xmms | fast_in_x_map[&va] | fast_out_x_map[&va];
        let sp_needs_ctx = specs[&va].needs_ctx_ptr;
        for &callee in &s.direct_call_targets {
            ssa_g |= fast_in_g_map[&callee] | fast_out_g_map[&callee];
            if !sp_needs_ctx {
                ssa_x |= fast_in_x_map[&callee] | fast_out_x_map[&callee];
            }
        }
        let sp = specs.get_mut(&va).unwrap();
        sp.local_ssa_gprs = ssa_g;
        sp.local_ssa_xmms = ssa_x;

        // M7.5: Compute static_dirty_gprs / static_dirty_xmms:
        // Any register initialized at entry (via param or ctx_param) OR written in entry block
        // before any `#DE` fault is guaranteed valid at every EARLY_EXIT in this function.
        let init_g = regs_to_mask(&sp.param_gprs)
            | (if sp.needs_ctx_ptr { sp.ctx_param_gprs & ssa_g } else { 0 })
            | s.entry_def_before_ee_gprs;
        let init_x = regs_to_mask(&sp.param_xmms)
            | (if sp.needs_ctx_ptr { sp.ctx_param_xmms & ssa_x } else { 0 })
            | s.entry_def_before_ee_xmms;
        sp.static_dirty_gprs = init_g & sp.write_gprs & ssa_g;
        sp.static_dirty_xmms = init_x & sp.write_xmms & ssa_x;
    }

    // Pass 4 (M7.6): Exact %state scratch-clobber tracking for restored callee-saved registers.
    // If function F saves & restores register `r` (excluding `r` from F's normal return ABI),
    // `%state[r]` is untouched by F UNLESS F flushes `r` to `%state` for a direct callee's
    // `ctx_param`, or a transitive callee writes `r` to `%state` via `ctx_ret`.
    // For any such `r`, F writes its restored local SSA `%gpr_r`/`%xmm_r` back to `%state[r]`
    // in `ret_normal` — keeping `%state` exact without poisoning F's callers' Fast-ABI signatures.
    let mut state_clobber_g: BTreeMap<u64, u16> = specs
        .iter()
        .map(|(&va, sp)| (va, sp.ctx_ret_gprs))
        .collect();
    let mut state_clobber_x: BTreeMap<u64, u16> = specs
        .iter()
        .map(|(&va, sp)| (va, sp.ctx_ret_xmms))
        .collect();
    let mut sc_changed = true;
    while sc_changed {
        sc_changed = false;
        for (&va, s) in &summaries {
            let sp = &specs[&va];
            if !sp.needs_ctx_ptr {
                continue;
            }
            let mut cg = sp.ctx_ret_gprs;
            let mut cx = sp.ctx_ret_xmms;
            for &callee in &s.direct_call_targets {
                let csp = &specs[&callee];
                if summaries[&callee].has_normal_return {
                    cg |= (csp.ctx_param_gprs & sp.local_ssa_gprs)
                        | csp.ctx_ret_gprs
                        | state_clobber_g[&callee];
                    cx |= (csp.ctx_param_xmms & sp.local_ssa_xmms)
                        | csp.ctx_ret_xmms
                        | state_clobber_x[&callee];
                }
            }
            if cg != state_clobber_g[&va] || cx != state_clobber_x[&va] {
                state_clobber_g.insert(va, cg);
                state_clobber_x.insert(va, cx);
                sc_changed = true;
            }
        }
    }
    for (&va, s) in &summaries {
        let sp = &specs[&va];
        if !sp.needs_ctx_ptr {
            continue;
        }
        let mut cg = 0u16;
        let mut cx = 0u16;
        for &callee in &s.direct_call_targets {
            let csp = &specs[&callee];
            if summaries[&callee].has_normal_return {
                cg |= (csp.ctx_param_gprs & sp.local_ssa_gprs)
                    | csp.ctx_ret_gprs
                    | state_clobber_g[&callee];
                cx |= (csp.ctx_param_xmms & sp.local_ssa_xmms)
                    | csp.ctx_ret_xmms
                    | state_clobber_x[&callee];
            }
        }
        let wb_g = sp.restored_callee_saved_gprs & sp.local_ssa_gprs & !sp.ctx_ret_gprs & cg;
        let wb_x = sp.restored_callee_saved_xmms & sp.local_ssa_xmms & !sp.ctx_ret_xmms & cx;
        let sp_mut = specs.get_mut(&va).unwrap();
        sp_mut.restored_state_wb_gprs = wb_g;
        sp_mut.restored_state_wb_xmms = wb_x;
    }

    specs
}

/// Compute a Universal Dual-Entry `FastAbiSpec` for a standalone single `SuperBlock`.
pub fn compute_single_fn_fast_abi(sb: &SuperBlock) -> FastAbiSpec {
    let mut map = BTreeMap::new();
    map.insert(0u64, sb);
    compute_module_fast_abi(&map).remove(&0u64).unwrap()
}


/// Phase 3.5: Populate `rai_safe` from static CFG-worklist analysis (`analyze_rai_safe`) and
/// compute transitive `bare_ret_safe` via a sound monotone fixed-point over direct intra-module calls.
pub fn propagate_rai_bare_ret(
    pe: &crate::PeImage,
    module_sbs: &BTreeMap<u64, &SuperBlock>,
    specs: &mut BTreeMap<u64, FastAbiSpec>,
) {
    // 1. Compute local `rai_safe` for each lifted function from its PE machine-code span.
    //    Include BOTH `.pdata` root entries AND `.pdata`-less leaf functions discovered by
    //    `pe.build_logical_functions()` (Checkpoint v6 fix for Unknown #57: skipping leaf
    //    functions poisoned every caller of a leaf helper, e.g. `bench_rec_call` 0x13b0).
    let pdata_map = crate::pdata_summary::parse_pe_pdata_summaries(pe);
    let logical_spans: std::collections::HashMap<u32, u32> = pe
        .build_logical_functions()
        .into_iter()
        .filter_map(|f| {
            let end_rva = f
                .spans
                .iter()
                .find(|&&(b, _)| b == f.root_rva)
                .map(|&(_, e)| e)
                .or_else(|| f.spans.first().map(|&(_, e)| e))?;
            (end_rva > f.root_rva).then_some((f.root_rva, end_rva))
        })
        .collect();
    for (&va, spec) in specs.iter_mut() {
        let rva = va.saturating_sub(pe.image_base) as u32;
        let span_end = pdata_map
            .get(&rva)
            .filter(|sum| !sum.is_chained_subregion && sum.end_rva > sum.func_rva)
            .map(|sum| sum.end_rva)
            .or_else(|| logical_spans.get(&rva).copied());
        if let Some(end_rva) = span_end {
            let len = (end_rva - rva) as usize;
            if let Some(bytes) = pe.read_bytes_rva(rva, len) {
                let rep = crate::rai_safe::analyze_rai_safe(bytes, pe.image_base, rva);
                spec.rai_safe = rep.rai_safe;
            }
        }
        spec.bare_ret_safe = spec.rai_safe && !spec.may_early_exit && spec.has_normal_return;
    }

    // 2. Collect direct intra-module call edges per function.
    let mut call_edges: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (&va, sb) in module_sbs {
        let mut callees = Vec::new();
        for (_, blk) in sb.blocks() {
            if let Some(term) = blk.terminator() {
                if let aarch64_ir::TerminatorKind::Call {
                    target: aarch64_ir::ExitTarget::Guest(target_va),
                    ..
                } = term.kind()
                {
                    callees.push(target_va);
                }
            }
        }
        call_edges.insert(va, callees);
    }

    // 3. Monotone fixed-point: if any direct callee is not `bare_ret_safe` (or outside module),
    //    caller cannot be `bare_ret_safe`.
    loop {
        let mut changed = false;
        let vas: Vec<u64> = specs.keys().copied().collect();
        for va in vas {
            if !specs[&va].bare_ret_safe {
                continue;
            }
            if let Some(callees) = call_edges.get(&va) {
                for &cva in callees {
                    let ok = specs.get(&cva).map(|cs| cs.bare_ret_safe).unwrap_or(false);
                    if !ok {
                        if let Some(sp) = specs.get_mut(&va) {
                            sp.bare_ret_safe = false;
                            changed = true;
                        }
                        break;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PeImage;
    use aarch64_ir::{GuestMode, MemoryOrder};
    use x86_lifter::{BlockEntry, DecodedBlock, LiftOptions, SoftwareInterruptAbi, lift};

    #[test]
    fn test_universal_fast_abi_100pct_on_bench_rec_call_if_present() {
        let Ok(pe_path) = std::env::var("CROSS86_BENCH_REC_CALL_PE") else {
            return;
        };
        if !std::path::Path::new(&pe_path).exists() {
            return;
        }
        let pe = PeImage::load(&pe_path).expect("load bench_rec_call.exe");
        let funcs = pe.build_logical_functions();
        let lift_opts = LiftOptions {
            memory_order: MemoryOrder::Relaxed,
            relax_stack_memory: true,
            processor_id: 0,
            precise_faults: true,
            reproduce_imul_parity: false,
            deliver_pending_x87_exceptions: false,
            strict_simd_alignment: false,
            interrupt_polling: false,
            software_interrupt_abi: SoftwareInterruptAbi::Windows,
            x87_precision_guard: Some(false),
            x87_fast_stack: true,
            x87_fast_stack_ext80: false,
            hardware_apflg: false,
        };
        let mut sbs: BTreeMap<u64, SuperBlock> = BTreeMap::new();
        for f in &funcs {
            let va = pe.image_base + f.root_rva as u64;
            let primary_span = f
                .spans
                .iter()
                .find(|(b, e)| f.root_rva >= *b && f.root_rva < *e)
                .copied()
                .unwrap_or(f.spans[0]);
            let Some(bytes) = pe.read_bytes_rva(primary_span.0, (primary_span.1 - primary_span.0) as usize) else {
                continue;
            };
            let mut dec = iced_x86::Decoder::with_ip(64, bytes, pe.image_base + primary_span.0 as u64, iced_x86::DecoderOptions::NONE);
            let mut insns = Vec::new();
            while dec.can_decode() {
                let insn = dec.decode();
                if insn.is_invalid() { break; }
                insns.push(insn);
            }
            let mut leaders: BTreeSet<u64> = BTreeSet::new();
            let mut call_conts: BTreeSet<u64> = BTreeSet::new();
            leaders.insert(va);
            for insn in &insns {
                match insn.flow_control() {
                    iced_x86::FlowControl::Call => {
                        leaders.insert(insn.next_ip());
                        call_conts.insert(insn.next_ip());
                    }
                    iced_x86::FlowControl::ConditionalBranch | iced_x86::FlowControl::UnconditionalBranch => {
                        leaders.insert(insn.near_branch_target());
                        leaders.insert(insn.next_ip());
                    }
                    iced_x86::FlowControl::Return | iced_x86::FlowControl::IndirectBranch => {
                        leaders.insert(insn.next_ip());
                    }
                    _ => {}
                }
            }
            let mut blocks_storage: Vec<Vec<iced_x86::Instruction>> = Vec::new();
            let mut cur: Vec<iced_x86::Instruction> = Vec::new();
            for insn in insns {
                if !cur.is_empty() && leaders.contains(&insn.ip()) {
                    blocks_storage.push(std::mem::take(&mut cur));
                }
                cur.push(insn);
            }
            if !cur.is_empty() {
                blocks_storage.push(cur);
            }
            let decoded: Vec<DecodedBlock<'_>> = blocks_storage
                .iter()
                .enumerate()
                .map(|(i, insns)| {
                    let entry = if i == 0 {
                        BlockEntry::Primary
                    } else if call_conts.contains(&insns[0].ip()) {
                        BlockEntry::Alternate
                    } else {
                        BlockEntry::Internal
                    };
                    DecodedBlock::new(insns.as_slice(), entry)
                })
                .collect();
            if let Ok(sb) = lift(GuestMode::X86_64, lift_opts, &decoded) {
                sbs.insert(va, sb);
            }
        }
        let sb_refs: BTreeMap<u64, &SuperBlock> = sbs.iter().map(|(&k, v)| (k, v)).collect();
        let specs = compute_module_fast_abi(&sb_refs);
        assert_eq!(
            specs.len(),
            sb_refs.len(),
            "Universal Fast-ABI must specialize 100% of lifted functions!"
        );
        assert!(specs.contains_key(&0x140001370), "fib_rec must be present");
        assert!(specs.contains_key(&0x1400013b0), "leaf_mix must be present");
        assert!(
            !specs[&0x1400013b0].needs_ctx_ptr,
            "leaf_mix should have needs_ctx_ptr == false! spec={:?}",
            specs[&0x1400013b0]
        );
    }

    fn lift_bytes_at(va: u64, bytes: &[u8]) -> SuperBlock {
        let lift_opts = LiftOptions {
            memory_order: MemoryOrder::Relaxed,
            relax_stack_memory: true,
            processor_id: 0,
            precise_faults: true,
            reproduce_imul_parity: false,
            deliver_pending_x87_exceptions: false,
            strict_simd_alignment: false,
            interrupt_polling: false,
            software_interrupt_abi: SoftwareInterruptAbi::Windows,
            x87_precision_guard: Some(false),
            x87_fast_stack: true,
            x87_fast_stack_ext80: false,
            hardware_apflg: false,
        };
        let mut dec = iced_x86::Decoder::with_ip(64, bytes, va, iced_x86::DecoderOptions::NONE);
        let mut insns = Vec::new();
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.is_invalid() { break; }
            insns.push(insn);
        }
        let mut leaders: BTreeSet<u64> = BTreeSet::new();
        let mut call_conts: BTreeSet<u64> = BTreeSet::new();
        leaders.insert(va);
        for insn in &insns {
            match insn.flow_control() {
                iced_x86::FlowControl::Call => {
                    leaders.insert(insn.next_ip());
                    call_conts.insert(insn.next_ip());
                }
                iced_x86::FlowControl::ConditionalBranch | iced_x86::FlowControl::UnconditionalBranch => {
                    leaders.insert(insn.near_branch_target());
                    leaders.insert(insn.next_ip());
                }
                iced_x86::FlowControl::Return | iced_x86::FlowControl::IndirectBranch => {
                    leaders.insert(insn.next_ip());
                }
                _ => {}
            }
        }
        let mut blocks_storage: Vec<Vec<iced_x86::Instruction>> = Vec::new();
        let mut cur: Vec<iced_x86::Instruction> = Vec::new();
        for insn in insns {
            if !cur.is_empty() && leaders.contains(&insn.ip()) {
                blocks_storage.push(std::mem::take(&mut cur));
            }
            cur.push(insn);
        }
        if !cur.is_empty() {
            blocks_storage.push(cur);
        }
        let decoded: Vec<DecodedBlock<'_>> = blocks_storage
            .iter()
            .enumerate()
            .map(|(i, insns)| {
                let entry = if i == 0 {
                    BlockEntry::Primary
                } else if call_conts.contains(&insns[0].ip()) {
                    BlockEntry::Alternate
                } else {
                    BlockEntry::Internal
                };
                DecodedBlock::new(insns.as_slice(), entry)
            })
            .collect();
        lift(GuestMode::X86_64, lift_opts, &decoded).expect("lift test bytes")
    }

    #[test]
    fn test_m75_net_zero_callee_saved_leaf_strips_rbx() {
        // push rbx (53); mov rbx, rcx (48 89 cb); lea rax, [rbx+1] (48 8d 43 01); pop rbx (5b); ret (c3)
        let bytes: &[u8] = &[0x53, 0x48, 0x89, 0xcb, 0x48, 0x8d, 0x43, 0x01, 0x5b, 0xc3];
        let sb = lift_bytes_at(0x1000, bytes);
        let summary = compute_fn_reg_summary(&sb);
        assert_ne!(
            summary.restored_callee_saved_gprs & (1 << 3),
            0,
            "RBX (GPR 3) must be detected as net-zero callee-saved"
        );
        let spec = compute_single_fn_fast_abi(&sb);
        let ret_mask = regs_to_mask(&spec.ret_gprs) | spec.ctx_ret_gprs;
        assert_eq!(
            ret_mask & (1 << 3),
            0,
            "Leaf net-zero RBX must be excluded from normal-return ABI signature"
        );
    }

    #[test]
    fn test_m76_restored_callee_saved_excludes_from_caller_abi_and_tracks_state_wb() {
        // M7.6 (Unknown #52): Caller at 0x1000 saves/restores RDI and calls 0x2000.
        // Even when 0x2000 can EARLY_EXIT, RDI is excluded from 0x1000's normal-return ABI
        // (no caller poisoning), and restored_state_wb_gprs tracks exact %state clobbers.
        let caller_bytes: &[u8] = &[0x57, 0x48, 0x89, 0xcf, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0x5f, 0xc3];
        let callee_bytes: &[u8] = &[0xe8, 0xfb, 0x6f, 0x00, 0x00, 0xc3];
        let sb_caller = lift_bytes_at(0x1000, caller_bytes);
        let sb_callee = lift_bytes_at(0x2000, callee_bytes);
        let mut map = BTreeMap::new();
        map.insert(0x1000u64, &sb_caller);
        map.insert(0x2000u64, &sb_callee);
        let specs = compute_module_fast_abi(&map);
        let caller_spec = &specs[&0x1000];
        let ret_mask = regs_to_mask(&caller_spec.ret_gprs) | caller_spec.ctx_ret_gprs;
        assert_eq!(
            ret_mask & (1 << 7),
            0,
            "M7.6: Restored RDI must NOT poison caller Fast-ABI even with transitive EARLY_EXIT"
        );
        assert_ne!(
            caller_spec.restored_callee_saved_gprs & (1 << 7),
            0,
            "RDI must remain recorded in restored_callee_saved_gprs"
        );
    }

    #[test]
    fn test_m76_monotone_state_clobber_writeback_3_level_chain() {
        // 3-level chain: F (0x1000) -> C (0x2000) -> D (0x3000)
        // D reads 8+ GPRs so RDI (7) overflows into D.ctx_param_gprs (clobbering %state[7]).
        // C saves/restores RDI and calls D -> C must get RDI in restored_state_wb_gprs.
        // F saves/restores RDI and calls C -> because C writes C's entry RDI (F's scratch RDI)
        // into %state[7], monotone Pass 4 MUST also propagate RDI into F.restored_state_wb_gprs!
        //
        // F (0x1000): push rdi; mov rdi, rcx; call 0x2000; pop rdi; ret
        let f_bytes: &[u8] = &[0x57, 0x48, 0x89, 0xcf, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0x5f, 0xc3];
        // C (0x2000): push rdi; mov rdi, rdx; call 0x3000; pop rdi; ret
        let c_bytes: &[u8] = &[0x57, 0x48, 0x89, 0xd7, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0x5f, 0xc3];
        // D (0x3000): add rax, rcx; add rax, rdx; add rax, rbx; add rax, rbp; add rax, rsi;
        //             add rax, rdi; add rax, r8; add rax, r9; ret
        let d_bytes: &[u8] = &[
            0x48, 0x01, 0xc8, // add rax, rcx
            0x48, 0x01, 0xd0, // add rax, rdx
            0x48, 0x01, 0xd8, // add rax, rbx
            0x48, 0x01, 0xe8, // add rax, rbp
            0x48, 0x01, 0xf0, // add rax, rsi
            0x48, 0x01, 0xf8, // add rax, rdi
            0x4c, 0x01, 0xc0, // add rax, r8
            0x4c, 0x01, 0xc8, // add rax, r9
            0xc3,             // ret
        ];
        let sb_f = lift_bytes_at(0x1000, f_bytes);
        let sb_c = lift_bytes_at(0x2000, c_bytes);
        let sb_d = lift_bytes_at(0x3000, d_bytes);
        let mut map = BTreeMap::new();
        map.insert(0x1000u64, &sb_f);
        map.insert(0x2000u64, &sb_c);
        map.insert(0x3000u64, &sb_d);
        let specs = compute_module_fast_abi(&map);
        assert_ne!(
            specs[&0x3000].ctx_param_gprs & (1 << 7),
            0,
            "D should spill RDI to ctx_param_gprs (>7 GPR params)"
        );
        assert_ne!(
            specs[&0x2000].restored_state_wb_gprs & (1 << 7),
            0,
            "C must restore %state[RDI] because C flushes scratch RDI for D.ctx_param_gprs"
        );
        assert_ne!(
            specs[&0x1000].restored_state_wb_gprs & (1 << 7),
            0,
            "F must ALSO restore %state[RDI] (monotone fixpoint through C's writeback)"
        );
    }

    #[test]
    fn test_m76_b9_clobbers_flags_on_ret() {
        // sub rsp, 0x28; add rax, rcx; add rsp, 0x28; ret -> clobbers flags on all RET paths
        let bytes: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0x48, 0x01, 0xc8, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        let sb = lift_bytes_at(0x1000, bytes);
        let spec = compute_single_fn_fast_abi(&sb);
        assert!(spec.clobbers_flags_on_ret, "Function overwriting flags before RET must set clobbers_flags_on_ret");

        // mov rax, rcx; ret -> does NOT touch flags
        let pure_bytes: &[u8] = &[0x48, 0x89, 0xc8, 0xc3];
        let sb_pure = lift_bytes_at(0x2000, pure_bytes);
        let spec_pure = compute_single_fn_fast_abi(&sb_pure);
        assert!(!spec_pure.clobbers_flags_on_ret, "Flag-preserving leaf must NOT set clobbers_flags_on_ret");
    }

    #[test]
    fn test_unknown82_sync_ext_call_forces_full_state_coherence_for_callers() {
        // Unknown #82: Caller (0x1000) sets RCX and calls Helper (0x2000).
        // Helper (0x2000) does NOT touch RCX locally, but executes an external call (0x9000)
        // which lowers to synchronous `@__c86_ext_call(target, %state)`.
        // Helper MUST expose RCX (and all untouched regs) in `ctx_param_gprs` and `ctx_ret_gprs`
        // so Caller flushes RCX to `%state` before calling Helper and reloads after return.
        //
        // Caller (0x1000): mov rcx, rdx; call 0x2000; ret
        let caller_bytes: &[u8] = &[0x48, 0x89, 0xd1, 0xe8, 0xf8, 0x0f, 0x00, 0x00, 0xc3];
        // Helper (0x2000): call 0x9000; ret
        let helper_bytes: &[u8] = &[0xe8, 0xfb, 0x6f, 0x00, 0x00, 0xc3];
        let sb_caller = lift_bytes_at(0x1000, caller_bytes);
        let sb_helper = lift_bytes_at(0x2000, helper_bytes);
        let mut map = BTreeMap::new();
        map.insert(0x1000u64, &sb_caller);
        map.insert(0x2000u64, &sb_helper);
        let specs = compute_module_fast_abi(&map);
        let helper_spec = &specs[&0x2000];
        let helper_in = regs_to_mask(&helper_spec.param_gprs) | helper_spec.ctx_param_gprs;
        let helper_out = regs_to_mask(&helper_spec.ret_gprs) | helper_spec.ctx_ret_gprs;
        assert_eq!(helper_in, 0xFFFF, "Helper with ext call must require all 16 GPRs coherent");
        assert_eq!(helper_out, 0xFFFF, "Helper with ext call must expose all 16 GPRs as potentially modified");
        assert_ne!(
            helper_spec.ctx_param_gprs & (1 << 1),
            0,
            "Untouched RCX must be in helper.ctx_param_gprs so Caller flushes %gpr_1 to %state"
        );
    }
}
