pub mod aot_jit;
pub mod deopt;
pub mod stackmap_packer;
pub mod trampolines;
pub mod abi;
pub mod research;
pub mod metrics;
pub mod target_profile;
pub mod toolchain;
pub(crate) mod ctx;
pub(crate) mod lower;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use aarch64_ir::{GuestMode, MemoryOrder, SuperBlock};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
use x86_lifter::{BlockEntry, DecodedBlock, LiftOptions, SoftwareInterruptAbi, lift};

pub use abi::{emit_iat_call10_thunk_ir, fast_abi_param_types, fast_abi_ret_type, fast_abi_ret_type_ex, fast_ir_symbol, fast_ir_symbol_ex, is_cross_shard_fast_eligible, is_cross_shard_fast_eligible_ex};

/// Extra CFG metadata extracted by `aot-cfg` alongside a lifted `SuperBlock`.
#[derive(Clone, Debug, Default)]
pub struct SuperBlockMetadata {
    /// True when `aot-cfg` ran jump-table recovery (PE mode); false for raw snippet tests.
    pub scoped_indirect_jumps: bool,
    /// Map from indirect-branch guest VA -> resolved in-function target guest VAs.
    pub jump_table_targets: BTreeMap<u64, Vec<u64>>,
    /// Map from indirect-branch guest VA -> ordered index-table metadata for dense `switch i64 %idx` lowering.
    pub jump_table_index_info: BTreeMap<u64, aot_cfg::JumpTableIndexInfo>,
    /// Guest VAs of verified read-only jump-table load instructions (safe for `!cross86.immutable_rdata`).
    pub immutable_load_ips: BTreeSet<u64>,
    /// Read-only non-writable PE section `[start_va, end_va)` ranges for proven-safe `.rdata` TSO relaxation.
    pub immutable_va_ranges: Vec<(u64, u64)>,
    /// Guest PE ImageBase (used to compute continuation RVA symbol names `#c86_aot_cont_<rva>`).
    pub image_base: u64,
    /// Original decoded x86-64 instruction count for this function (Phase 0.3 R_x86).
    pub x86_insns: usize,
}

impl SuperBlockMetadata {
    /// Construct complete PE metadata from a lifted `aot_cfg::LiftedFunction`.
    pub fn from_lifted(
        lf: &aot_cfg::LiftedFunction,
        immutable_va_ranges: Vec<(u64, u64)>,
        image_base: u64,
    ) -> Self {
        Self {
            scoped_indirect_jumps: true,
            jump_table_targets: lf.jump_table_targets.clone(),
            jump_table_index_info: lf.jump_table_index_info.clone(),
            immutable_load_ips: lf.immutable_load_ips.clone(),
            immutable_va_ranges,
            image_base,
            x86_insns: lf.x86_insns,
        }
    }
}


/// Linkage/ABI mode for emitted LLVM functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitLinkage {
    /// External `#symbol` (ARM64EC native-callable entry point for test harnesses).
    ExternalArm64ec,
    /// `internal` linkage (zero `.wowthk$aa` / `__os_arm64x_dispatch_ret` references
    /// under `lld-link /machine:arm64ec /dll /noentry /nodefaultlib`; indexed via `.c86meta`).
    InternalAotDll,
}

/// Options controlling M1 IR-to-LLVM translation.
#[derive(Clone, Copy, Debug)]
pub struct TranslateOptions {
    /// True ONLY when PE Load Config provides Volatile Metadata (Layer 1 TSO relaxation).
    /// When false, guest memory loads/stores MUST emit acquire/release (TSO-preserving) semantics.
    pub has_volatile_metadata: bool,
    /// Function linkage mode.
    pub linkage: EmitLinkage,
    /// Omit intrinsic declarations (when concatenating multiple functions into one LLVM module).
    pub omit_declarations: bool,
    /// Prevent LLVM from inlining `_fast` into its outer thunk (for accurate thunk vs. body measurement;
    /// intra-module `_fast -> _fast` calls still inline normally).
    pub noinline_thunk_call: bool,
    /// Emit post-call continuation entry points (`#c86_aot_cont_<rva>`) for external/indirect calls (M6d).
    pub enable_continuations: bool,
    /// Place outer thunks and continuation thunks in `.text$zz_thunks` (M6e).
    pub cold_thunks: bool,
    /// Emit `dso_local fastcc` (instead of `internal fastcc`) on `_fast` bodies for cross-shard linking (M6e).
    pub external_fast_abi: bool,
    /// Phase 2.2: force deoptimization bailout at `stress_deopt_rate`% of guest RVAs (0..=100).
    pub stress_deopt_rate: u8,
    /// Phase 2.2: force deoptimization bailout at a specific guest RVA.
    pub stress_deopt_rva: Option<u32>,
    /// Phase 3.5: Emit bare native `bl`/`ret` for `bare_ret_safe` callees (eliding `cmp got_rip, exp_rip`,
    /// `l_mis`, and `l_ee` on transitively RAI-Safe normal-returning callees).
    pub v2_rai_bare_ret: bool,
    /// Phase 3.4: Enable zero-cost sparse `"deopt"` bundle lowering (`@__c86_deopt_exit`),
    /// removing `(ret_rip, written_mask)` from `_fast` return tuples and retiring `%dirty_mask`.
    pub v2_deopt: bool,
    /// Phase 3.3: Skip emitting the per-function `#c86_aot_fn_<rva>` outer thunk when the function
    /// is dispatched directly via a shared signature-shape trampoline (`shape_id < 31`).
    pub omit_outer_thunk: bool,
}

impl TranslateOptions {
    /// Returns true if Phase 2.2 `--stress-deopt-rate` or `--stress-deopt-rva` selects `guest_rva`
    /// for forced deoptimization bailout.
    pub fn should_stress_deopt(&self, guest_rva: u32) -> bool {
        if self.stress_deopt_rva == Some(guest_rva) {
            return true;
        }
        if self.stress_deopt_rate >= 100 {
            return true;
        }
        if self.stress_deopt_rate > 0 {
            let h = guest_rva.wrapping_mul(0x9E37_79B1) >> 24;
            return (h % 100) < (self.stress_deopt_rate as u32);
        }
        false
    }
}

impl Default for TranslateOptions {
    fn default() -> Self {
        Self {
            has_volatile_metadata: false,
            linkage: EmitLinkage::ExternalArm64ec,
            omit_declarations: false,
            noinline_thunk_call: false,
            enable_continuations: false,
            cold_thunks: false,
            external_fast_abi: false,
            stress_deopt_rate: 0,
            stress_deopt_rva: None,
            v2_rai_bare_ret: false,
            v2_deopt: false,
            omit_outer_thunk: false,
        }
    }
}

/// Lift an x86-64 machine-code snippet into an `aarch64_ir::SuperBlock`,
/// respecting BOTH `iced_x86::FlowControl` AND `x86_lifter::ends_block(&insn)`.
pub fn lift_x86_snippet(
    code: &[u8],
    base_rip: u64,
    has_volatile_metadata: bool,
) -> Result<SuperBlock, String> {
    let end_ip = base_rip + code.len() as u64;
    let mut leaders = BTreeSet::new();
    leaders.insert(base_rip);
    let mut dec = Decoder::with_ip(64, code, base_rip, DecoderOptions::NONE);
    while dec.can_decode() {
        let insn = dec.decode();
        if insn.is_invalid() {
            break;
        }
        let next_ip = insn.next_ip();
        match insn.flow_control() {
            FlowControl::ConditionalBranch => {
                let t = insn.near_branch_target();
                if t >= base_rip && t < end_ip {
                    leaders.insert(t);
                }
                if next_ip < end_ip {
                    leaders.insert(next_ip);
                }
            }
            FlowControl::UnconditionalBranch => {
                let t = insn.near_branch_target();
                if t >= base_rip && t < end_ip {
                    leaders.insert(t);
                }
                if next_ip < end_ip {
                    leaders.insert(next_ip);
                }
            }
            FlowControl::Call => {
                if next_ip < end_ip {
                    leaders.insert(next_ip);
                }
            }
            FlowControl::Return | FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                if next_ip < end_ip {
                    leaders.insert(next_ip);
                }
            }
            FlowControl::Next | FlowControl::XbeginXabortXend => {
                if x86_lifter::ends_block(&insn) && next_ip < end_ip {
                    leaders.insert(next_ip);
                }
            }
            _ => {}
        }
    }

    let leader_vec: Vec<u64> = leaders.into_iter().collect();
    let mut storage: Vec<Vec<Instruction>> = Vec::new();
    for (idx, &start_ip) in leader_vec.iter().enumerate() {
        // INTENTIONAL: last leader block extends to snippet end_ip
        let stop_ip = leader_vec.get(idx + 1).copied().unwrap_or(end_ip);
        let off = (start_ip - base_rip) as usize;
        let len = (stop_ip - start_ip) as usize;
        let mut d = Decoder::with_ip(64, &code[off..off + len], start_ip, DecoderOptions::NONE);
        let mut insns = Vec::new();
        while d.can_decode() {
            let insn = d.decode();
            if insn.is_invalid() {
                break;
            }
            // Stop before `hlt` (0xf4) used as test terminator in isa-tests
            if insn.mnemonic() == iced_x86::Mnemonic::Hlt {
                break;
            }
            insns.push(insn);
            let fc = insn.flow_control();
            if !matches!(fc, FlowControl::Next | FlowControl::XbeginXabortXend)
                || x86_lifter::ends_block(&insn)
            {
                break;
            }
        }
        if !insns.is_empty() {
            storage.push(insns);
        }
    }

    let mut call_cont_ips: BTreeSet<u64> = BTreeSet::new();
    for insns in &storage {
        if let Some(last) = insns.last() {
            if matches!(last.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                call_cont_ips.insert(last.next_ip());
            }
        }
    }
    let blocks: Vec<DecodedBlock<'_>> = storage
        .iter()
        .enumerate()
        .map(|(i, insns)| {
            let entry = if i == 0 {
                BlockEntry::Primary
            } else if call_cont_ips.contains(&insns[0].ip()) {
                BlockEntry::Alternate
            } else {
                BlockEntry::Internal
            };
            DecodedBlock::new(insns.as_slice(), entry)
        })
        .collect();

    if blocks.is_empty() {
        return Err("empty block list".into());
    }

    let lift_opts = LiftOptions {
        memory_order: if has_volatile_metadata {
            MemoryOrder::Relaxed
        } else {
            MemoryOrder::AcqRel
        },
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

    lift(GuestMode::X86_64, lift_opts, &blocks).map_err(|e| format!("{e:?}"))
}


/// Standard LLVM IR declaration for Phase 3.6 external-call native/JIT bridge.
pub const EXT_CALL_DECL: &str = "declare void @__c86_ext_call(i64, ptr) noinline\n";

/// Effective LLVM IR calling convention name for internal AOT bodies (`cc 124` if patched LLVM 21, else `fastcc`).
pub fn aot_cc_ir() -> &'static str {
    aot_llvm_sys::CallingConv::Cross86Aot.effective_ir_name()
}

/// Emit standard LLVM intrinsic declarations needed by translated modules.
pub fn emit_llvm_declarations(ir: &mut String) {
    emit_llvm_declarations_with(ir, true, true);
}

/// Emit standard LLVM intrinsic declarations, optionally omitting `@__c86_deopt_exit`
/// when the same module defines it directly.
pub fn emit_llvm_declarations_ex(ir: &mut String, emit_deopt_decl: bool) {
    emit_llvm_declarations_with(ir, emit_deopt_decl, true);
}

/// Emit standard LLVM intrinsic declarations, optionally omitting `@__c86_deopt_exit`
/// and/or `@__c86_ext_call` when the same module defines them directly.
pub fn emit_llvm_declarations_with(
    ir: &mut String,
    emit_deopt_decl: bool,
    emit_ext_call_decl: bool,
) {
    for w in [8, 16, 32, 64] {
        let _ = writeln!(ir, "declare {{i{w}, i1}} @llvm.uadd.with.overflow.i{w}(i{w}, i{w})");
        let _ = writeln!(ir, "declare {{i{w}, i1}} @llvm.sadd.with.overflow.i{w}(i{w}, i{w})");
        let _ = writeln!(ir, "declare {{i{w}, i1}} @llvm.usub.with.overflow.i{w}(i{w}, i{w})");
        let _ = writeln!(ir, "declare {{i{w}, i1}} @llvm.ssub.with.overflow.i{w}(i{w}, i{w})");
        let _ = writeln!(ir, "declare {{i{w}, i1}} @llvm.smul.with.overflow.i{w}(i{w}, i{w})");
        let _ = writeln!(ir, "declare i{w} @llvm.fshl.i{w}(i{w}, i{w}, i{w})");
        let _ = writeln!(ir, "declare i{w} @llvm.fshr.i{w}(i{w}, i{w}, i{w})");
        let _ = writeln!(ir, "declare i{w} @llvm.ctlz.i{w}(i{w}, i1)");
        let _ = writeln!(ir, "declare i{w} @llvm.cttz.i{w}(i{w}, i1)");
        let _ = writeln!(ir, "declare i{w} @llvm.ctpop.i{w}(i{w})");
        let _ = writeln!(ir, "declare i{w} @llvm.bitreverse.i{w}(i{w})");
    }
    let _ = writeln!(ir, "declare i16 @llvm.bswap.i16(i16)");
    let _ = writeln!(ir, "declare i32 @llvm.bswap.i32(i32)");
    let _ = writeln!(ir, "declare i64 @llvm.bswap.i64(i64)");
    let _ = writeln!(ir, "declare float @llvm.sqrt.f32(float)");
    let _ = writeln!(ir, "declare double @llvm.sqrt.f64(double)");
    let _ = writeln!(ir, "declare <4 x float> @llvm.sqrt.v4f32(<4 x float>)");
    let _ = writeln!(ir, "declare <2 x double> @llvm.sqrt.v2f64(<2 x double>)");
    let _ = writeln!(ir, "declare float @llvm.rint.f32(float)");
    let _ = writeln!(ir, "declare double @llvm.rint.f64(double)");
    let _ = writeln!(ir, "declare float @llvm.trunc.f32(float)");
    let _ = writeln!(ir, "declare double @llvm.trunc.f64(double)");
    let _ = writeln!(ir, "declare <4 x float> @llvm.rint.v4f32(<4 x float>)");
    let _ = writeln!(ir, "declare <2 x double> @llvm.rint.v2f64(<2 x double>)");
    for (n, w) in [(16, 8), (8, 16), (4, 32), (2, 64)] {
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.sadd.sat.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.uadd.sat.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.ssub.sat.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.usub.sat.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.smin.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.smax.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.umin.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.umax.v{n}i{w}(<{n} x i{w}>, <{n} x i{w}>)");
        let _ = writeln!(ir, "declare <{n} x i{w}> @llvm.abs.v{n}i{w}(<{n} x i{w}>, i1)");
    }
    if emit_deopt_decl { ir.push_str(deopt::DEOPT_EXIT_DECL); }
    if emit_ext_call_decl { ir.push_str(EXT_CALL_DECL); }
    abi::emit_early_exit_spill_helper(ir);
    let _ = writeln!(ir, "!0 = !{{!\"branch_weights\", i32 2000, i32 1}}");
    let _ = writeln!(ir, "!1 = !{{}}");
}

/// Dump a SuperBlock for diagnostics.
pub fn dump_superblock(sb: &SuperBlock) -> String {
    let mut s = String::new();
    for (bb_id, blk) in sb.blocks() {
        let _ = writeln!(s, "BB{}:", bb_id.index());
        if let Some(iter) = sb.block_instructions(bb_id) {
            for iid in iter {
                let inst = sb.instruction(iid).unwrap_or_else(|| {
                    panic!(
                        "invariant violation: missing instruction {iid:?} in dump_superblock BB{}",
                        bb_id.index()
                    )
                });
                // Diagnostic dumper: explicitly distinguish missing operand/result tables
                let ops = sb.operands(iid).unwrap_or(&[]); // INTENTIONAL: diagnostic dump
                let res = sb.results(iid).unwrap_or(&[]); // INTENTIONAL: diagnostic dump
                let _ = writeln!(
                    s,
                    "  res={:?} = {:?} ops={:?} aux={:#x}",
                    res,
                    inst.opcode(),
                    ops,
                    inst.aux()
                );
            }
        }
        let _ = writeln!(s, "  TERM: {:?}", blk.terminator().map(|t| t.kind()));
    }
    s
}

/// Translate an `aarch64_ir::SuperBlock` into LLVM IR operating on `MiniGuestState* %state`:
///   struct MiniGuestState {
///       uint64_t gpr[16]; // 0..15: RAX..R15
///       uint64_t nzcv;    // 16: packed NZCV in bits [31:28] (N=31, Z=30, C=29, V=28)
///       uint64_t gs_base; // 17: TEB pointer for GS:[offset]
///       uint64_t pf;      // 18: deferred PF raw value
///       uint64_t af;      // 19: deferred AF raw value
///       uint64_t next_rip;// 20: next guest RIP on exit (Call/Return/external Jump)


/// Translate a standalone `aarch64_ir::SuperBlock` using Universal Dual-Entry Fast-ABI.
pub fn translate_superblock_to_llvm_ir(
    fn_name: &str,
    sb: &SuperBlock,
    opts: TranslateOptions,
) -> Result<String, String> {
    let spec = aot_cfg::compute_single_fn_fast_abi(sb);
    let meta = SuperBlockMetadata::default();
    translate_superblock_with_meta(fn_name, sb, opts, &spec, None, &meta)
}

/// Translate an `aarch64_ir::SuperBlock` using Universal Dual-Entry Fast-ABI.
pub fn translate_superblock_to_llvm_ir_fast(
    fn_name: &str,
    sb: &SuperBlock,
    opts: TranslateOptions,
    spec: &aot_cfg::FastAbiSpec,
    fast_callees: Option<&BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>>,
) -> Result<String, String> {
    let meta = SuperBlockMetadata::default();
    translate_superblock_with_meta(fn_name, sb, opts, spec, fast_callees, &meta)
}

/// Translate an `aarch64_ir::SuperBlock` with explicit CFG metadata (`SuperBlockMetadata`),
/// enabling jump-table-scoped `switch` lowering (M6a) and future per-site optimizations.

/// Resolve a constant guest IP from a `SuperBlock` value (used for call return addresses).
pub fn resolve_const_guest_ip(
    sb: &SuperBlock,
    vid: aarch64_ir::ValueId,
    depth: u8,
) -> Option<u64> {
    if depth > 6 {
        return None;
    }
    let r = sb.resolve_alias(vid)?;
    let inst_id = match sb.value(r)?.definition() {
        aarch64_ir::ValueDef::Instruction { inst, .. } => inst,
        _ => return None,
    };
    let inst = sb.instruction(inst_id)?;
    match inst.opcode() {
        aarch64_ir::Opcode::GuestAddress | aarch64_ir::Opcode::Immediate => Some(inst.aux()),
        aarch64_ir::Opcode::Copy
        | aarch64_ir::Opcode::IntToAddress
        | aarch64_ir::Opcode::AddressToInt
        | aarch64_ir::Opcode::Push => {
            let ops = sb.operands(inst_id)?;
            resolve_const_guest_ip(sb, *ops.first()?, depth + 1)
        }
        aarch64_ir::Opcode::AddConstant => {
            let ops = sb.operands(inst_id)?;
            let base = resolve_const_guest_ip(sb, *ops.first()?, depth + 1)?;
            Some(base.wrapping_add(inst.aux()))
        }
        aarch64_ir::Opcode::Add | aarch64_ir::Opcode::AddressAdd => {
            let ops = sb.operands(inst_id)?;
            if ops.len() == 2 {
                let a = resolve_const_guest_ip(sb, ops[0], depth + 1)?;
                let b = resolve_const_guest_ip(sb, ops[1], depth + 1)?;
                return Some(a.wrapping_add(b));
            }
            None
        }
        _ => None,
    }
}

/// M6d: Extract all deterministic post-call continuation `(cont_guest_va, bb_idx)` pairs
/// for external/indirect `TerminatorKind::Call` sites whose `return_address` lands inside `sb`
/// (excluding `bb0`, and excluding direct calls already handled inline via `fast_callees`).
pub fn extract_post_call_continuations(
    sb: &SuperBlock,
    fast_callees: Option<&BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>>,
) -> Vec<(u64, usize)> {
    let mut ip_to_bb_idx: BTreeMap<u64, usize> = BTreeMap::new();
    let Some((first_bb_id, _)) = sb.blocks().next() else {
        return Vec::new();
    };
    let first_bb = first_bb_id.index();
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
    let mut seen_ips: BTreeSet<u64> = BTreeSet::new();
    let mut out: Vec<(u64, usize)> = Vec::new();
    for (_, blk) in sb.blocks() {
        let Some(term) = blk.terminator() else { continue; };
        if let aarch64_ir::TerminatorKind::Call { target, return_address } = term.kind() {
            let handled_inline = match target {
                aarch64_ir::ExitTarget::Guest(ip) => {
                    fast_callees.is_some_and(|m| m.contains_key(&ip))
                        || ip_to_bb_idx.contains_key(&ip)
                }
                _ => false,
            };
            if handled_inline {
                continue;
            }
            if let Some(ret_ip) = resolve_const_guest_ip(sb, return_address, 0) {
                if let Some(&ret_bb) = ip_to_bb_idx.get(&ret_ip) {
                    if ret_bb != first_bb && seen_ips.insert(ret_ip) {
                        out.push((ret_ip, ret_bb));
                    }
                }
            }
        }
    }
    out
}

pub fn translate_superblock_with_meta(
    fn_name: &str,
    sb: &SuperBlock,
    opts: TranslateOptions,
    spec: &aot_cfg::FastAbiSpec,
    fast_callees: Option<&BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>>,
    meta: &SuperBlockMetadata,
) -> Result<String, String> {
    let continuations = if opts.enable_continuations && spec.needs_ctx_ptr {
        extract_post_call_continuations(sb, fast_callees)
    } else {
        Vec::new()
    };
    if sb.blocks().next().is_none() {
        return Err(format!("invariant violation: SuperBlock for {fn_name} has 0 basic blocks"));
    }
    let mut ctx = ctx::LlvmEmitCtx::new(sb, opts, spec, meta);
    abi::emit_fast_abi_prologue(&mut ctx, fn_name, &continuations);

    // Phase 2.2 / 3.4: When stress-deopt selects this function, pick the last non-entry block
    // that has a known guest IP (or fall back to the entry block for single-block functions)
    // so mid-function SSA state & multi-frame recursion unwind are exercised live.
    let stress_deopt_target_bb: Option<(usize, u64)> = if opts.v2_deopt && opts.should_stress_deopt(ctx.entry_rva) {
        let mut first_bb_ip: Option<(usize, u64)> = None;
        let mut last_non_entry: Option<(usize, u64)> = None;
        for (idx_i, (bb_id, blk)) in sb.blocks().enumerate() {
            let src_ip = blk.entry_source()
                .or_else(|| {
                    sb.block_instructions(bb_id)
                        .and_then(|mut it| it.next())
                        .and_then(|iid| sb.instruction(iid))
                        .and_then(|inst| inst.source())
                })
                .and_then(|sid| sb.source(sid))
                .map(|info| info.ip());
            if let Some(ip) = src_ip {
                if idx_i == 0 {
                    first_bb_ip = Some((bb_id.index(), ip));
                } else {
                    last_non_entry = Some((bb_id.index(), ip));
                }
            }
        }
        last_non_entry.or(first_bb_ip)
    } else {
        None
    };

    for (bb_id, blk) in sb.blocks() {
        writeln!(ctx.ir, "bb{}:", bb_id.index()).unwrap();
        ctx.last_flags = None;
        if let Some((target_bb_idx, deopt_guest_va)) = stress_deopt_target_bb {
            if bb_id.index() == target_bb_idx {
                let rel = ctx.next_tmp();
                writeln!(ctx.ir, "  {rel} = add i64 %image_slide, {}", deopt_guest_va as i64).unwrap();
                writeln!(ctx.ir, "  store i64 {rel}, ptr %next_rip, align 8").unwrap();
                writeln!(ctx.ir, "  br label %epilogue").unwrap();
                continue;
            }
        }
        if let Some(inst_iter) = sb.block_instructions(bb_id) {
            for iid in inst_iter {
                let inst = sb.instruction(iid).unwrap();
                lower::lower_instruction(&mut ctx, iid, inst)?;
            }
        }
        lower::terminator::lower_terminator(&mut ctx, bb_id, blk, fast_callees)?;
    }

    abi::emit_normal_ret(&mut ctx, !continuations.is_empty());
    abi::emit_early_exit_epilogue(&mut ctx);
    if !continuations.is_empty() {
        abi::emit_fast_abi_cont_trampoline(&mut ctx.ir, fn_name, opts.external_fast_abi, spec, opts.v2_deopt);
        abi::emit_post_call_continuation_thunks(
            &mut ctx.ir,
            fn_name,
            opts.linkage,
            opts.cold_thunks,
            opts.noinline_thunk_call,
            spec,
            meta.image_base,
            &continuations,
            opts.v2_deopt,
        );
    }
    if !opts.omit_outer_thunk {
        abi::emit_fast_abi_outer_thunk(
            &mut ctx.ir,
            fn_name,
            opts.linkage,
            spec,
            opts.noinline_thunk_call,
            opts.cold_thunks,
            opts.external_fast_abi,
            opts.v2_deopt,
        );
    }

    if !opts.omit_declarations {
        emit_llvm_declarations(&mut ctx.ir);
    }

    Ok(ctx.ir)
}
