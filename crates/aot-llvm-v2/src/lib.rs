//! `aot-llvm-v2`: Thin, clean translator from verified `aot-x86-ir` (`X86Function`)
//! directly to LLVM 21 IR (`arm64ec-pc-windows-msvc`, `-O2` only, Phase 4.4).
//!
//! Design invariants:
//! - Zero `aarch64-ir` or `x86-lifter` dependency.
//! - Zero CFG discovery or heuristic flag/jump-table recovery inside the emitter.
//! - Runs `aot_x86_ir::verify_function()` unconditionally before emission.
//! - Symbolic `Cmp`/`Test`/`Sub`/`And` + `EvalCond` lowers directly to a single
//!   LLVM `icmp` across any basic-block boundary.
//! - 5-layer `MemOrder` lowers directly to non-atomic `load`/`store` (plus
//!   `!invariant.load !{}` on `ImmutableRdata`) vs `load atomic ... acquire` /
//!   `store atomic ... release` / `seq_cst`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use aot_x86_ir::{
    AddrExpr, AluKind, BitOpKind, BlockId, CondCode, DeoptState, FenceKind, FlagTokenId,
    FpBinOp, FpWidth, Gpr, MemOrder, MemProvenance, MemType, Terminator, ValueId, VecBitOp,
    VerifyError, Width, X86Function, X86Op, Xmm, verify_function,
};

#[derive(Debug, Clone)]
pub enum EmitError {
    VerificationFailed(Vec<VerifyError>),
    UnsupportedOp(String),
    LlvmCompileFailed(String),
}

#[derive(Debug, Clone)]
pub struct EmitOptions {
    pub triple: String,
    pub cpu: String,
    pub features: String,
    pub opt_level: u8,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            triple: "arm64ec-pc-windows-msvc".to_string(),
            cpu: "generic".to_string(),
            features: "+lse".to_string(),
            opt_level: 2,
        }
    }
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

fn llvm_mem_ty(ty: MemType) -> (&'static str, u32) {
    match ty {
        MemType::I8 => ("i8", 1),
        MemType::I16 => ("i16", 2),
        MemType::I32 => ("i32", 4),
        MemType::I64 => ("i64", 8),
        MemType::F32 => ("float", 4),
        MemType::F64 => ("double", 8),
        MemType::V128 => ("<2 x i64>", 16),
    }
}

fn val_name(v: ValueId) -> String {
    format!("%v{}", v.0)
}

fn bb_name(b: BlockId) -> String {
    format!("bb{}", b.0)
}

#[derive(Debug, Clone)]
enum FlagOrigin {
    Cmp { width: Width, lhs: ValueId, rhs: ValueId },
    Test { width: Width, lhs: ValueId, rhs: ValueId },
    ResultZero { width: Width, res: ValueId },
    FpCmp { fp_w: FpWidth, lhs: ValueId, rhs: ValueId },
}

fn cond_to_fcmp(cc: CondCode) -> Option<&'static str> {
    Some(match cc {
        CondCode::E => "oeq",
        CondCode::Ne => "une",
        CondCode::B => "ult",
        CondCode::Ae => "oge",
        CondCode::Be => "ule",
        CondCode::A => "ogt",
        CondCode::P => "uno",
        CondCode::Np => "ord",
        _ => return None,
    })
}

fn fp_binop_llvm(op: FpBinOp) -> &'static str {
    match op {
        FpBinOp::Add => "fadd",
        FpBinOp::Sub => "fsub",
        FpBinOp::Mul => "fmul",
        FpBinOp::Div => "fdiv",
    }
}

fn cond_to_icmp(cc: CondCode) -> Option<&'static str> {
    Some(match cc {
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
        _ => return None,
    })
}

struct Emitter {
    ir: String,
    tmp_idx: u32,
    val_widths: BTreeMap<ValueId, Width>,
    flag_origins: BTreeMap<FlagTokenId, FlagOrigin>,
    needed_intrinsics: BTreeSet<String>,
    needs_deopt_decl: bool,
}

impl Emitter {
    fn new() -> Self {
        Self {
            ir: String::new(),
            tmp_idx: 0,
            val_widths: BTreeMap::new(),
            flag_origins: BTreeMap::new(),
            needed_intrinsics: BTreeSet::new(),
            needs_deopt_decl: false,
        }
    }

    fn next_tmp(&mut self) -> String {
        let id = self.tmp_idx;
        self.tmp_idx += 1;
        format!("%t{id}")
    }

    fn emit_addr(&mut self, addr: &AddrExpr) -> String {
        // Compute 64-bit integer address: base + index*scale + disp (plus %gs_base if seg_gs)
        let mut cur: Option<String> = None;

        if addr.seg_gs {
            cur = Some("%gs_base".to_string());
        } else if addr.rip_rel {
            cur = Some("%image_slide".to_string());
        }

        if let Some(b) = addr.base {
            let b_s = val_name(b);
            cur = match cur {
                None => Some(b_s),
                Some(prev) => {
                    let t = self.next_tmp();
                    let _ = writeln!(self.ir, "  {t} = add i64 {prev}, {b_s}");
                    Some(t)
                }
            };
        }

        if let Some((idx, scale)) = addr.index {
            let idx_s = val_name(idx);
            let scaled = match scale {
                1 => idx_s,
                2 | 4 | 8 => {
                    let sh = scale.trailing_zeros();
                    let t = self.next_tmp();
                    let _ = writeln!(self.ir, "  {t} = shl i64 {idx_s}, {sh}");
                    t
                }
                _ => idx_s,
            };
            cur = match cur {
                None => Some(scaled),
                Some(prev) => {
                    let t = self.next_tmp();
                    let _ = writeln!(self.ir, "  {t} = add i64 {prev}, {scaled}");
                    Some(t)
                }
            };
        }

        let int_addr = match (cur, addr.disp) {
            (None, d) => {
                let t = self.next_tmp();
                let _ = writeln!(self.ir, "  {t} = add i64 0, {d}");
                t
            }
            (Some(prev), 0) => prev,
            (Some(prev), d) => {
                let t = self.next_tmp();
                let _ = writeln!(self.ir, "  {t} = add i64 {prev}, {d}");
                t
            }
        };

        let ptr = self.next_tmp();
        let _ = writeln!(self.ir, "  {ptr} = inttoptr i64 {int_addr} to ptr");
        ptr
    }

    fn emit_deopt_call(&mut self, target_rip: &str, deopt: &DeoptState) {
        self.needs_deopt_decl = true;
        let mut mask: u64 = 0;
        let mut vals = Vec::new();
        for &(gpr, v) in &deopt.live_gprs {
            mask |= 1u64 << (gpr as u8);
            vals.push(format!("i64 {}", val_name(v)));
        }
        let bundle = if vals.is_empty() {
            format!("i64 {mask}")
        } else {
            format!("i64 {mask}, {}", vals.join(", "))
        };
        let _ = writeln!(
            self.ir,
            "  call void @__c86_deopt_exit(i64 {target_rip}) [ \"deopt\"({bundle}) ]"
        );
    }

    fn gpr_arg_name(g: Gpr) -> &'static str {
        match g {
            Gpr::Rax => "%arg_rax",
            Gpr::Rcx => "%arg_rcx",
            Gpr::Rdx => "%arg_rdx",
            Gpr::Rbx => "%arg_rbx",
            Gpr::Rsp => "%arg_rsp",
            Gpr::Rbp => "%arg_rbp",
            Gpr::Rsi => "%arg_rsi",
            Gpr::Rdi => "%arg_rdi",
            Gpr::R8 => "%arg_r8",
            Gpr::R9 => "%arg_r9",
            Gpr::R10 => "%arg_r10",
            Gpr::R11 => "%arg_r11",
            Gpr::R12 => "%arg_r12",
            Gpr::R13 => "%arg_r13",
            Gpr::R14 => "%arg_r14",
            Gpr::R15 => "%arg_r15",
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum EmitMode<'a> {
    StandaloneSsa,
    GuestContext { sym_name: &'a str, omit_header: bool },
}

/// Emits a self-contained LLVM 21 IR module for a verified `X86Function`.
pub fn emit_function_ir(func: &X86Function, opts: &EmitOptions) -> Result<String, EmitError> {
    emit_ir_impl(func, opts, EmitMode::StandaloneSsa).map(|(ir, _, _)| ir)
}

/// Emits a `GuestContext`-ABI ARM64EC function (`define dso_local void @"#{sym_name}"(ptr %state) uwtable`)
/// ready to be linked into a `cross86-aot` `.aot.dll` shard.
pub fn emit_guest_context_function_ir(
    func: &X86Function,
    sym_name: &str,
    opts: &EmitOptions,
    omit_header: bool,
) -> Result<(String, BTreeSet<String>, bool), EmitError> {
    emit_ir_impl(func, opts, EmitMode::GuestContext { sym_name, omit_header })
}

fn emit_ir_impl(
    func: &X86Function,
    opts: &EmitOptions,
    mode: EmitMode<'_>,
) -> Result<(String, BTreeSet<String>, bool), EmitError> {
    if let Err(errs) = verify_function(func) {
        return Err(EmitError::VerificationFailed(errs));
    }

    let mut em = Emitter::new();

    // Pre-index value widths and symbolic flag origins across the whole CFG.
    for b in &func.blocks {
        for phi in &b.phis {
            em.val_widths.insert(phi.dst, phi.width);
        }
        for inst in &b.insts {
            if let (Some(dst), Some(w)) = (inst.dst, inst.dst_width) {
                em.val_widths.insert(dst, w);
            }
            if let Some(fdef) = inst.flag_def {
                match &inst.op {
                    X86Op::Cmp { width, lhs, rhs } => {
                        em.flag_origins.insert(
                            fdef,
                            FlagOrigin::Cmp {
                                width: *width,
                                lhs: *lhs,
                                rhs: *rhs,
                            },
                        );
                    }
                    X86Op::Test { width, lhs, rhs } => {
                        em.flag_origins.insert(
                            fdef,
                            FlagOrigin::Test {
                                width: *width,
                                lhs: *lhs,
                                rhs: *rhs,
                            },
                        );
                    }
                    X86Op::Alu { width, .. }
                    | X86Op::Shift { width, .. }
                    | X86Op::BitOp { width, .. }
                    | X86Op::AtomicCmpxchg { width, .. }
                    | X86Op::AtomicXadd { width, .. } => {
                        if let Some(res) = inst.dst {
                            em.flag_origins.insert(
                                fdef,
                                FlagOrigin::ResultZero {
                                    width: *width,
                                    res,
                                },
                            );
                        }
                    }
                    X86Op::FpCmp { fp_w, lhs, rhs } => {
                        em.flag_origins.insert(
                            fdef,
                            FlagOrigin::FpCmp {
                                fp_w: *fp_w,
                                lhs: *lhs,
                                rhs: *rhs,
                            },
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    // Collect only XMMs actually live at function entry (keeps integer-only signatures spotless).
    let mut entry_xmms: Vec<Xmm> = Vec::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let X86Op::EntryXmm(x) = inst.op {
                if !entry_xmms.contains(&x) {
                    entry_xmms.push(x);
                }
            }
        }
    }

    let mut uses_gs = false;
    let mut uses_rip_rel = false;
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. }
                | X86Op::Lea(addr)
                | X86Op::AtomicCmpxchg { addr, .. }
                | X86Op::AtomicXadd { addr, .. } => {
                    if addr.seg_gs { uses_gs = true; }
                    if addr.rip_rel { uses_rip_rel = true; }
                }
                _ => {}
            }
        }
    }

    match mode {
        EmitMode::StandaloneSsa => {
            let _ = writeln!(em.ir, "target triple = \"{}\"\n", opts.triple);
            let xmm_args: String = entry_xmms
                .iter()
                .map(|x| format!(", <2 x i64> %arg_xmm{}", x.0))
                .collect();
            let _ = writeln!(
                em.ir,
                "define dso_local i64 @{}(\
                 i64 %arg_rax, i64 %arg_rcx, i64 %arg_rdx, i64 %arg_rbx, \
                 i64 %arg_rsp, i64 %arg_rbp, i64 %arg_rsi, i64 %arg_rdi, \
                 i64 %arg_r8, i64 %arg_r9, i64 %arg_r10, i64 %arg_r11, \
                 i64 %arg_r12, i64 %arg_r13, i64 %arg_r14, i64 %arg_r15, \
                 i64 %gs_base, i64 %image_slide{xmm_args}) #0 {{",
                func.name
            );
        }
        EmitMode::GuestContext { sym_name, omit_header } => {
            if !omit_header {
                let _ = writeln!(em.ir, "target triple = \"{}\"\n", opts.triple);
            }
            let _ = writeln!(em.ir, "define dso_local void @\"#{sym_name}\"(ptr %state) uwtable {{");
        }
    }

    let mut cold_deopt_blocks: Vec<String> = Vec::new();

    for b in &func.blocks {
        let _ = writeln!(em.ir, "{}:", bb_name(b.id));
        if b.id == BlockId(0) && matches!(mode, EmitMode::GuestContext { .. }) {
            if uses_gs {
                let _ = writeln!(em.ir, "  %p_gs = getelementptr inbounds i64, ptr %state, i64 17");
                let _ = writeln!(em.ir, "  %gs_base = load i64, ptr %p_gs, align 8");
            }
            if uses_rip_rel {
                let _ = writeln!(em.ir, "  %p_sl = getelementptr inbounds i64, ptr %state, i64 21");
                let _ = writeln!(em.ir, "  %image_slide = load i64, ptr %p_sl, align 8");
            }
        }

        for phi in &b.phis {
            let ty = llvm_int_ty(phi.width);
            let incoming: Vec<String> = phi
                .incoming
                .iter()
                .map(|(pred, v)| format!("[ {}, %{} ]", val_name(*v), bb_name(*pred)))
                .collect();
            let _ = writeln!(
                em.ir,
                "  {} = phi {} {}",
                val_name(phi.dst),
                ty,
                incoming.join(", ")
            );
        }

        for inst in &b.insts {
            match &inst.op {
                X86Op::EntryGpr(g) => {
                    if let Some(dst) = inst.dst {
                        match mode {
                            EmitMode::StandaloneSsa => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = add i64 {}, 0",
                                    val_name(dst),
                                    Emitter::gpr_arg_name(*g)
                                );
                            }
                            EmitMode::GuestContext { .. } => {
                                let slot = *g as u8;
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {} = load i64, ptr {p}, align 8", val_name(dst));
                            }
                        }
                    }
                }
                X86Op::EntryFlags => {}
                X86Op::Const(w, c) => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*w);
                        let _ = writeln!(em.ir, "  {} = add {ty} 0, {}", val_name(dst), c & w.mask());
                    }
                }
                X86Op::Copy(w, src) => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*w);
                        let _ = writeln!(em.ir, "  {} = add {ty} {}, 0", val_name(dst), val_name(*src));
                    }
                }
                X86Op::Zext(dst_w, src) => {
                    if let Some(dst) = inst.dst {
                        let src_w = em.val_widths.get(src).copied().unwrap_or(Width::W32);
                        let src_ty = llvm_int_ty(src_w);
                        let dst_ty = llvm_int_ty(*dst_w);
                        if src_w == *dst_w {
                            let _ = writeln!(em.ir, "  {} = add {dst_ty} {}, 0", val_name(dst), val_name(*src));
                        } else {
                            let _ = writeln!(
                                em.ir,
                                "  {} = zext {src_ty} {} to {dst_ty}",
                                val_name(dst),
                                val_name(*src)
                            );
                        }
                    }
                }
                X86Op::Sext(dst_w, src) => {
                    if let Some(dst) = inst.dst {
                        let src_w = em.val_widths.get(src).copied().unwrap_or(Width::W32);
                        let src_ty = llvm_int_ty(src_w);
                        let dst_ty = llvm_int_ty(*dst_w);
                        if src_w == *dst_w {
                            let _ = writeln!(em.ir, "  {} = add {dst_ty} {}, 0", val_name(dst), val_name(*src));
                        } else {
                            let _ = writeln!(
                                em.ir,
                                "  {} = sext {src_ty} {} to {dst_ty}",
                                val_name(dst),
                                val_name(*src)
                            );
                        }
                    }
                }
                X86Op::Trunc(dst_w, src) => {
                    if let Some(dst) = inst.dst {
                        let src_w = em.val_widths.get(src).copied().unwrap_or(Width::W64);
                        let src_ty = llvm_int_ty(src_w);
                        let dst_ty = llvm_int_ty(*dst_w);
                        if src_w == *dst_w {
                            let _ = writeln!(em.ir, "  {} = add {dst_ty} {}, 0", val_name(dst), val_name(*src));
                        } else {
                            let _ = writeln!(
                                em.ir,
                                "  {} = trunc {src_ty} {} to {dst_ty}",
                                val_name(dst),
                                val_name(*src)
                            );
                        }
                    }
                }
                X86Op::InsertSubReg {
                    dst_full,
                    src,
                    width,
                    high8,
                } => {
                    if let Some(dst) = inst.dst {
                        let src_ty = llvm_int_ty(*width);
                        let z = em.next_tmp();
                        let _ = writeln!(em.ir, "  {z} = zext {src_ty} {} to i64", val_name(*src));
                        let (clear_mask, inserted) = if *high8 {
                            let sh = em.next_tmp();
                            let _ = writeln!(em.ir, "  {sh} = shl i64 {z}, 8");
                            (0xffff_ffff_ffff_00ffu64, sh)
                        } else if *width == Width::W8 {
                            (0xffff_ffff_ffff_ff00u64, z)
                        } else {
                            (0xffff_ffff_ffff_0000u64, z)
                        };
                        let masked = em.next_tmp();
                        let _ = writeln!(
                            em.ir,
                            "  {masked} = and i64 {}, {clear_mask}",
                            val_name(*dst_full)
                        );
                        let _ = writeln!(
                            em.ir,
                            "  {} = or i64 {masked}, {inserted}",
                            val_name(dst)
                        );
                    }
                }
                X86Op::Alu {
                    kind,
                    width,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let l = val_name(*lhs);
                        let d = val_name(dst);
                        match kind {
                            AluKind::Add => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = add {ty} {l}, {r}");
                            }
                            AluKind::Sub => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = sub {ty} {l}, {r}");
                            }
                            AluKind::And => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = and {ty} {l}, {r}");
                            }
                            AluKind::Or => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = or {ty} {l}, {r}");
                            }
                            AluKind::Xor => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = xor {ty} {l}, {r}");
                            }
                            AluKind::Mul | AluKind::Imul => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let _ = writeln!(em.ir, "  {d} = mul {ty} {l}, {r}");
                            }
                            AluKind::Neg => {
                                let _ = writeln!(em.ir, "  {d} = sub {ty} 0, {l}");
                            }
                            AluKind::Not => {
                                let _ = writeln!(em.ir, "  {d} = xor {ty} {l}, -1");
                            }
                            AluKind::Inc => {
                                let _ = writeln!(em.ir, "  {d} = add {ty} {l}, 1");
                            }
                            AluKind::Dec => {
                                let _ = writeln!(em.ir, "  {d} = sub {ty} {l}, 1");
                            }
                            other => {
                                return Err(EmitError::UnsupportedOp(format!(
                                    "AluKind::{other:?} not yet lowered in aot-llvm-v2"
                                )));
                            }
                        }
                    }
                }
                X86Op::Shift {
                    kind,
                    width,
                    val,
                    count,
                    ..
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let mask = if *width == Width::W64 { 63 } else { 31 };
                        let cnt_ext = if *width == Width::W8 {
                            val_name(*count)
                        } else {
                            let t = em.next_tmp();
                            let _ = writeln!(em.ir, "  {t} = zext i8 {} to {ty}", val_name(*count));
                            t
                        };
                        let cnt_m = em.next_tmp();
                        let _ = writeln!(em.ir, "  {cnt_m} = and {ty} {cnt_ext}, {mask}");
                        match kind {
                            AluKind::Shl | AluKind::Shr | AluKind::Sar => {
                                let op_s = match kind {
                                    AluKind::Shl => "shl",
                                    AluKind::Shr => "lshr",
                                    AluKind::Sar => "ashr",
                                    _ => unreachable!(),
                                };
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = {op_s} {ty} {}, {cnt_m}",
                                    val_name(dst),
                                    val_name(*val)
                                );
                            }
                            AluKind::Rol | AluKind::Ror => {
                                let intr = if *kind == AluKind::Rol {
                                    format!("llvm.fshl.{ty}")
                                } else {
                                    format!("llvm.fshr.{ty}")
                                };
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty}, {ty}, {ty})"));
                                let v = val_name(*val);
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = call {ty} @{intr}({ty} {v}, {ty} {v}, {ty} {cnt_m})",
                                    val_name(dst)
                                );
                            }
                            other => {
                                return Err(EmitError::UnsupportedOp(format!(
                                    "Shift::{other:?} not yet lowered in aot-llvm-v2"
                                )));
                            }
                        }
                    }
                }
                X86Op::Cmp { .. } | X86Op::Test { .. } => {
                    // Symbolic only — zero LLVM instructions emitted until consumed by EvalCond!
                }
                X86Op::EvalCond { cc, flags } => {
                    if let Some(dst) = inst.dst {
                        let origin = em.flag_origins.get(flags).cloned();
                        let cmp_i1 = em.next_tmp();
                        match origin {
                            Some(FlagOrigin::Cmp { width, lhs, rhs }) => {
                                let ty = llvm_int_ty(width);
                                let pred = cond_to_icmp(*cc).ok_or_else(|| {
                                    EmitError::UnsupportedOp(format!("CondCode::{cc:?} on Cmp"))
                                })?;
                                let _ = writeln!(
                                    em.ir,
                                    "  {cmp_i1} = icmp {pred} {ty} {}, {}",
                                    val_name(lhs),
                                    val_name(rhs)
                                );
                            }
                            Some(FlagOrigin::Test { width, lhs, rhs }) => {
                                let ty = llvm_int_ty(width);
                                let and_t = em.next_tmp();
                                let _ = writeln!(
                                    em.ir,
                                    "  {and_t} = and {ty} {}, {}",
                                    val_name(lhs),
                                    val_name(rhs)
                                );
                                let pred = cond_to_icmp(*cc).unwrap_or("ne");
                                let _ = writeln!(em.ir, "  {cmp_i1} = icmp {pred} {ty} {and_t}, 0");
                            }
                            Some(FlagOrigin::ResultZero { width, res }) => {
                                let ty = llvm_int_ty(width);
                                let pred = cond_to_icmp(*cc).unwrap_or("ne");
                                let _ = writeln!(
                                    em.ir,
                                    "  {cmp_i1} = icmp {pred} {ty} {}, 0",
                                    val_name(res)
                                );
                            }
                            Some(FlagOrigin::FpCmp { fp_w, lhs, rhs }) => {
                                let (vty, sty) = match fp_w {
                                    FpWidth::F32 => ("<4 x float>", "float"),
                                    FpWidth::F64 => ("<2 x double>", "double"),
                                };
                                let pred = cond_to_fcmp(*cc).ok_or_else(|| {
                                    EmitError::UnsupportedOp(format!("CondCode::{cc:?} on FpCmp"))
                                })?;
                                let lv = em.next_tmp();
                                let rv = em.next_tmp();
                                let ls = em.next_tmp();
                                let rs = em.next_tmp();
                                let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(lhs));
                                let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(rhs));
                                let _ = writeln!(em.ir, "  {ls} = extractelement {vty} {lv}, i32 0");
                                let _ = writeln!(em.ir, "  {rs} = extractelement {vty} {rv}, i32 0");
                                let _ = writeln!(em.ir, "  {cmp_i1} = fcmp {pred} {sty} {ls}, {rs}");
                            }
                            None => {
                                return Err(EmitError::UnsupportedOp(format!(
                                    "unresolved FlagTokenId({}) in EvalCond",
                                    flags.0
                                )));
                            }
                        }
                        let _ = writeln!(em.ir, "  {} = zext i1 {cmp_i1} to i8", val_name(dst));
                    }
                }
                X86Op::Select {
                    width,
                    cond,
                    true_val,
                    false_val,
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let c1 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {c1} = icmp ne i8 {}, 0", val_name(*cond));
                        let _ = writeln!(
                            em.ir,
                            "  {} = select i1 {c1}, {ty} {}, {ty} {}",
                            val_name(dst),
                            val_name(*true_val),
                            val_name(*false_val)
                        );
                    }
                }
                X86Op::Lea(addr) => {
                    if let Some(dst) = inst.dst {
                        let ptr = em.emit_addr(addr);
                        let _ = writeln!(em.ir, "  {} = ptrtoint ptr {ptr} to i64", val_name(dst));
                    }
                }
                X86Op::Load {
                    ty,
                    addr,
                    prov,
                    order,
                } => {
                    if let Some(dst) = inst.dst {
                        let ptr = em.emit_addr(addr);
                        let (lty, align) = llvm_mem_ty(*ty);
                        let inv = if matches!(prov, MemProvenance::ImmutableRdata { .. }) {
                            ", !invariant.load !99"
                        } else {
                            ""
                        };
                        match order {
                            MemOrder::Relaxed => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = load {lty}, ptr {ptr}, align {align}{inv}",
                                    val_name(dst)
                                );
                            }
                            MemOrder::TsoAcquire => {
                                if *ty == MemType::V128 {
                                    // ARM64EC LLVM 21: 128-bit atomic loads require i128 + bitcast (or volatile/relaxed).
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = load <2 x i64>, ptr {ptr}, align 16",
                                        val_name(dst)
                                    );
                                    let _ = writeln!(em.ir, "  fence acquire");
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = load atomic {lty}, ptr {ptr} acquire, align {align}",
                                        val_name(dst)
                                    );
                                }
                            }
                            MemOrder::TsoRelease | MemOrder::SeqCst => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = load atomic {lty}, ptr {ptr} seq_cst, align {align}",
                                    val_name(dst)
                                );
                            }
                        }
                    }
                }
                X86Op::Store {
                    ty,
                    addr,
                    val,
                    order,
                    ..
                } => {
                    let ptr = em.emit_addr(addr);
                    let (lty, align) = llvm_mem_ty(*ty);
                    let v = val_name(*val);
                    match order {
                        MemOrder::Relaxed => {
                            let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align {align}");
                        }
                        MemOrder::TsoRelease => {
                            if *ty == MemType::V128 {
                                let _ = writeln!(em.ir, "  fence release");
                                let _ = writeln!(em.ir, "  store <2 x i64> {v}, ptr {ptr}, align 16");
                            } else {
                                let _ = writeln!(
                                    em.ir,
                                    "  store atomic {lty} {v}, ptr {ptr} release, align {align}"
                                );
                            }
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            let _ = writeln!(
                                em.ir,
                                "  store atomic {lty} {v}, ptr {ptr} seq_cst, align {align}"
                            );
                        }
                    }
                }
                X86Op::BitOp { kind, width, src } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let s = val_name(*src);
                        let d = val_name(dst);
                        match kind {
                            BitOpKind::Popcnt => {
                                let intr = format!("llvm.ctpop.{ty}");
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty})"));
                                let _ = writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {s})");
                            }
                            BitOpKind::Tzcnt | BitOpKind::Bsf => {
                                let intr = format!("llvm.cttz.{ty}");
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty}, i1 immarg)"));
                                let _ =
                                    writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {s}, i1 false)");
                            }
                            BitOpKind::Lzcnt | BitOpKind::Bsr => {
                                let intr = format!("llvm.ctlz.{ty}");
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty}, i1 immarg)"));
                                let _ =
                                    writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {s}, i1 false)");
                            }
                        }
                    }
                }
                X86Op::Div {
                    signed,
                    width,
                    lo,
                    divisor,
                    deopt,
                    ..
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let is_zero = em.next_tmp();
                        let trap_bb = format!("deopt_div_{}", em.tmp_idx);
                        let ok_bb = format!("div_ok_{}", em.tmp_idx);
                        em.tmp_idx += 1;
                        let _ = writeln!(
                            em.ir,
                            "  {is_zero} = icmp eq {ty} {}, 0",
                            val_name(*divisor)
                        );
                        let _ = writeln!(
                            em.ir,
                            "  br i1 {is_zero}, label %{trap_bb}, label %{ok_bb}"
                        );
                        let _ = writeln!(em.ir, "{ok_bb}:");
                        let div_op = if *signed { "sdiv" } else { "udiv" };
                        let _ = writeln!(
                            em.ir,
                            "  {} = {div_op} {ty} {}, {}",
                            val_name(dst),
                            val_name(*lo),
                            val_name(*divisor)
                        );

                        // Stage cold #DE trap block at end of function.
                        em.needs_deopt_decl = true;
                        let mut mask: u64 = 0;
                        let mut vals = Vec::new();
                        for &(gpr, v) in &deopt.live_gprs {
                            mask |= 1u64 << (gpr as u8);
                            vals.push(format!("i64 {}", val_name(v)));
                        }
                        let bundle = if vals.is_empty() {
                            format!("i64 {mask}")
                        } else {
                            format!("i64 {mask}, {}", vals.join(", "))
                        };
                        cold_deopt_blocks.push(format!(
                            "{trap_bb}:\n  call void @__c86_deopt_exit(i64 {}) [ \"deopt\"({bundle}) ]\n  unreachable\n",
                            deopt.guest_rip
                        ));
                    }
                }
                X86Op::Fence(fk) => {
                    let ord = match fk {
                        FenceKind::Mfence => "seq_cst",
                        FenceKind::Lfence => "acquire",
                        FenceKind::Sfence => "release",
                    };
                    let _ = writeln!(em.ir, "  fence {ord}");
                }
                X86Op::AtomicCmpxchg {
                    width,
                    addr,
                    expected,
                    desired,
                } => {
                    if let Some(dst) = inst.dst {
                        let ptr = em.emit_addr(addr);
                        let ty = llvm_int_ty(*width);
                        let pair = em.next_tmp();
                        let _ = writeln!(
                            em.ir,
                            "  {pair} = cmpxchg ptr {ptr}, {ty} {}, {ty} {} seq_cst monotonic",
                            val_name(*expected),
                            val_name(*desired)
                        );
                        let _ = writeln!(
                            em.ir,
                            "  {} = extractvalue {{ {ty}, i1 }} {pair}, 0",
                            val_name(dst)
                        );
                    }
                }
                X86Op::AtomicXadd { width, addr, delta } => {
                    if let Some(dst) = inst.dst {
                        let ptr = em.emit_addr(addr);
                        let ty = llvm_int_ty(*width);
                        let _ = writeln!(
                            em.ir,
                            "  {} = atomicrmw add ptr {ptr}, {ty} {} seq_cst",
                            val_name(dst),
                            val_name(*delta)
                        );
                    }
                }
                X86Op::EntryXmm(x) => {
                    if let Some(dst) = inst.dst {
                        match mode {
                            EmitMode::StandaloneSsa => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = bitcast <2 x i64> %arg_xmm{} to <2 x i64>",
                                    val_name(dst),
                                    x.0
                                );
                            }
                            EmitMode::GuestContext { .. } => {
                                let slot = 12 + (x.0 as usize);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {} = load <2 x i64>, ptr {p}, align 16", val_name(dst));
                            }
                        }
                    }
                }
                X86Op::ZeroXmm => {
                    if let Some(dst) = inst.dst {
                        let _ = writeln!(
                            em.ir,
                            "  {} = bitcast <2 x i64> zeroinitializer to <2 x i64>",
                            val_name(dst)
                        );
                    }
                }
                X86Op::FpCmp { .. } => {
                    // Symbolic only — lowered directly to LLVM fcmp at EvalCond!
                }
                X86Op::ScalarFp {
                    op,
                    fp_w,
                    dst_vec,
                    src_vec,
                } => {
                    if let Some(dst) = inst.dst {
                        let (vty, sty) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "float"),
                            FpWidth::F64 => ("<2 x double>", "double"),
                        };
                        let dv = em.next_tmp();
                        let sv = em.next_tmp();
                        let d0 = em.next_tmp();
                        let s0 = em.next_tmp();
                        let r0 = em.next_tmp();
                        let rv = em.next_tmp();
                        let fop = fp_binop_llvm(*op);
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to {vty}", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to {vty}", val_name(*src_vec));
                        let _ = writeln!(em.ir, "  {d0} = extractelement {vty} {dv}, i32 0");
                        let _ = writeln!(em.ir, "  {s0} = extractelement {vty} {sv}, i32 0");
                        let _ = writeln!(em.ir, "  {r0} = {fop} {sty} {d0}, {s0}");
                        let _ = writeln!(em.ir, "  {rv} = insertelement {vty} {dv}, {sty} {r0}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {rv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::PackedFp { op, fp_w, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        let vty = match fp_w {
                            FpWidth::F32 => "<4 x float>",
                            FpWidth::F64 => "<2 x double>",
                        };
                        let lv = em.next_tmp();
                        let rv = em.next_tmp();
                        let res = em.next_tmp();
                        let fop = fp_binop_llvm(*op);
                        let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                        let _ = writeln!(em.ir, "  {res} = {fop} {vty} {lv}, {rv}");
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {res} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecBitwise { op, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        let bop = match op {
                            VecBitOp::Xor => "xor",
                            VecBitOp::And => "and",
                            VecBitOp::Or => "or",
                        };
                        let _ = writeln!(
                            em.ir,
                            "  {} = {bop} <2 x i64> {}, {}",
                            val_name(dst),
                            val_name(*lhs),
                            val_name(*rhs)
                        );
                    }
                }
                X86Op::LoadScalarFp {
                    fp_w,
                    addr,
                    prov,
                    order,
                } => {
                    if let Some(dst) = inst.dst {
                        let ptr = em.emit_addr(addr);
                        let (vty, sty, ity, align) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "float", "i32", 4),
                            FpWidth::F64 => ("<2 x double>", "double", "i64", 8),
                        };
                        let inv = if matches!(prov, MemProvenance::ImmutableRdata { .. }) {
                            ", !invariant.load !99"
                        } else {
                            ""
                        };
                        let sc = em.next_tmp();
                        match order {
                            MemOrder::Relaxed => {
                                let _ = writeln!(em.ir, "  {sc} = load {sty}, ptr {ptr}, align {align}{inv}");
                            }
                            MemOrder::TsoAcquire => {
                                let raw = em.next_tmp();
                                let _ = writeln!(em.ir, "  {raw} = load atomic {ity}, ptr {ptr} acquire, align {align}");
                                let _ = writeln!(em.ir, "  {sc} = bitcast {ity} {raw} to {sty}");
                            }
                            MemOrder::TsoRelease | MemOrder::SeqCst => {
                                let raw = em.next_tmp();
                                let _ = writeln!(em.ir, "  {raw} = load atomic {ity}, ptr {ptr} seq_cst, align {align}");
                                let _ = writeln!(em.ir, "  {sc} = bitcast {ity} {raw} to {sty}");
                            }
                        }
                        let ins = em.next_tmp();
                        let _ = writeln!(em.ir, "  {ins} = insertelement {vty} zeroinitializer, {sty} {sc}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {ins} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::StoreScalarFp {
                    fp_w,
                    addr,
                    val,
                    order,
                    ..
                } => {
                    let ptr = em.emit_addr(addr);
                    let (vty, sty, ity, align) = match fp_w {
                        FpWidth::F32 => ("<4 x float>", "float", "i32", 4),
                        FpWidth::F64 => ("<2 x double>", "double", "i64", 8),
                    };
                    let vv = em.next_tmp();
                    let sc = em.next_tmp();
                    let _ = writeln!(em.ir, "  {vv} = bitcast <2 x i64> {} to {vty}", val_name(*val));
                    let _ = writeln!(em.ir, "  {sc} = extractelement {vty} {vv}, i32 0");
                    match order {
                        MemOrder::Relaxed => {
                            let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align {align}");
                        }
                        MemOrder::TsoRelease => {
                            let raw = em.next_tmp();
                            let _ = writeln!(em.ir, "  {raw} = bitcast {sty} {sc} to {ity}");
                            let _ = writeln!(em.ir, "  store atomic {ity} {raw}, ptr {ptr} release, align {align}");
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            let raw = em.next_tmp();
                            let _ = writeln!(em.ir, "  {raw} = bitcast {sty} {sc} to {ity}");
                            let _ = writeln!(em.ir, "  store atomic {ity} {raw}, ptr {ptr} seq_cst, align {align}");
                        }
                    }
                }
                X86Op::MergeScalarFp {
                    fp_w,
                    dst_vec,
                    src_vec,
                } => {
                    if let Some(dst) = inst.dst {
                        let (vty, sty) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "float"),
                            FpWidth::F64 => ("<2 x double>", "double"),
                        };
                        let dv = em.next_tmp();
                        let sv = em.next_tmp();
                        let s0 = em.next_tmp();
                        let rv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to {vty}", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to {vty}", val_name(*src_vec));
                        let _ = writeln!(em.ir, "  {s0} = extractelement {vty} {sv}, i32 0");
                        let _ = writeln!(em.ir, "  {rv} = insertelement {vty} {dv}, {sty} {s0}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {rv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecShuffle {
                    fp_w,
                    lhs,
                    rhs,
                    mask,
                    lanes,
                } => {
                    if let Some(dst) = inst.dst {
                        let vty = match fp_w {
                            FpWidth::F32 => "<4 x float>",
                            FpWidth::F64 => "<2 x double>",
                        };
                        let lv = em.next_tmp();
                        let rv = em.next_tmp();
                        let sv = em.next_tmp();
                        let mask_s: Vec<String> = (0..(*lanes as usize))
                            .map(|i| format!("i32 {}", mask[i]))
                            .collect();
                        let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                        let _ = writeln!(
                            em.ir,
                            "  {sv} = shufflevector {vty} {lv}, {vty} {rv}, <{} x i32> <{}>",
                            lanes,
                            mask_s.join(", ")
                        );
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {sv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtPs2Pd { src } => {
                    if let Some(dst) = inst.dst {
                        let v4 = em.next_tmp();
                        let v2f = em.next_tmp();
                        let v2d = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v4} = bitcast <2 x i64> {} to <4 x float>", val_name(*src));
                        let _ = writeln!(em.ir, "  {v2f} = shufflevector <4 x float> {v4}, <4 x float> poison, <2 x i32> <i32 0, i32 1>");
                        let _ = writeln!(em.ir, "  {v2d} = fpext <2 x float> {v2f} to <2 x double>");
                        let _ = writeln!(em.ir, "  {} = bitcast <2 x double> {v2d} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtTsd2Si { width, src } => {
                    if let Some(dst) = inst.dst {
                        let ity = llvm_int_ty(*width);
                        let v2d = em.next_tmp();
                        let d0 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v2d} = bitcast <2 x i64> {} to <2 x double>", val_name(*src));
                        let _ = writeln!(em.ir, "  {d0} = extractelement <2 x double> {v2d}, i32 0");
                        let _ = writeln!(em.ir, "  {} = fptosi double {d0} to {ity}", val_name(dst));
                    }
                }
                other => {
                    return Err(EmitError::UnsupportedOp(format!(
                        "{other:?} not yet lowered in aot-llvm-v2"
                    )));
                }
            }
        }

        match &b.term {
            Terminator::Jump(t) => {
                let _ = writeln!(em.ir, "  br label %{}", bb_name(*t));
            }
            Terminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let c1 = em.next_tmp();
                let _ = writeln!(em.ir, "  {c1} = icmp ne i8 {}, 0", val_name(*cond));
                let _ = writeln!(
                    em.ir,
                    "  br i1 {c1}, label %{}, label %{}",
                    bb_name(*then_bb),
                    bb_name(*else_bb)
                );
            }
            Terminator::Switch {
                idx,
                targets,
                default,
            } => {
                let _ = writeln!(
                    em.ir,
                    "  switch i32 {}, label %{} [",
                    val_name(*idx),
                    bb_name(*default)
                );
                for (i, t) in targets.iter().enumerate() {
                    let _ = writeln!(em.ir, "    i32 {i}, label %{}", bb_name(*t));
                }
                let _ = writeln!(em.ir, "  ]");
            }
            Terminator::Ret {
                ret_val,
                rsp_out,
                out_gprs,
                out_xmms,
            } => match mode {
                EmitMode::StandaloneSsa => {
                    if let Some(rv) = ret_val {
                        let _ = writeln!(em.ir, "  ret i64 {}", val_name(*rv));
                    } else {
                        let _ = writeln!(em.ir, "  ret i64 0");
                    }
                }
                EmitMode::GuestContext { .. } => {
                    let ra_addr = em.next_tmp();
                    let ra_ptr = em.next_tmp();
                    let ra_val = em.next_tmp();
                    let _ = writeln!(em.ir, "  {ra_addr} = sub i64 {}, 8", val_name(*rsp_out));
                    let _ = writeln!(em.ir, "  {ra_ptr} = inttoptr i64 {ra_addr} to ptr");
                    let _ = writeln!(em.ir, "  {ra_val} = load i64, ptr {ra_ptr}, align 8");
                    for &(g, v) in out_gprs {
                        let slot = g as u8;
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                        let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                    }
                    for &(x, v) in out_xmms {
                        let slot = 12 + (x.0 as usize);
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                        let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                    }
                    let p_rip = em.next_tmp();
                    let _ = writeln!(em.ir, "  {p_rip} = getelementptr inbounds i64, ptr %state, i64 20");
                    let _ = writeln!(em.ir, "  store i64 {ra_val}, ptr {p_rip}, align 8");
                    let _ = writeln!(em.ir, "  ret void");
                }
            },
            Terminator::Deopt { target_rip, deopt } => {
                let tr = val_name(*target_rip);
                em.emit_deopt_call(&tr, deopt);
                let _ = writeln!(em.ir, "  unreachable");
            }
        }
    }

    for cb in cold_deopt_blocks {
        em.ir.push_str(&cb);
    }
    let _ = writeln!(em.ir, "}}\n");

    let omit_footer = matches!(mode, EmitMode::GuestContext { omit_header: true, .. });
    if !omit_footer {
        if em.needs_deopt_decl {
            let _ = writeln!(em.ir, "declare void @__c86_deopt_exit(i64) #1");
        }
        for decl in &em.needed_intrinsics {
            let _ = writeln!(em.ir, "{decl}");
        }
        let _ = writeln!(em.ir, "\nattributes #0 = {{ nounwind uwtable }}\nattributes #1 = {{ cold noreturn }}");
        let _ = writeln!(em.ir, "!99 = !{{}}");
    }

    Ok((em.ir, em.needed_intrinsics, em.needs_deopt_decl))
}

/// Compiles a verified `X86Function` through LLVM 21 `-O2` to an ARM64EC COFF object.
pub fn compile_function_arm64ec(
    func: &X86Function,
    opts: &EmitOptions,
) -> Result<(String, Vec<u8>), EmitError> {
    let ir = emit_function_ir(func, opts)?;
    aot_llvm_sys::init_aarch64();
    let compiled = aot_llvm_sys::compile_ir_ex(
        &ir,
        &opts.triple,
        &opts.cpu,
        &opts.features,
        opts.opt_level as i32,
        false,
        true,
    )
    .map_err(EmitError::LlvmCompileFailed)?;
    Ok((ir, compiled.object_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aot_x86_ir::lift::{LiftConfig, lift_function};
    use aot_x86_ir::passes::{self, tso_relax::TsoConfig};

    fn assert_zero_forbidden_ec_regs(disasm: &str) {
        for line in disasm.lines() {
            let trimmed = line.trim();
            // Skip non-instruction lines
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() < 4 || !parts[0].ends_with(':') {
                continue;
            }
            let operands = parts[3..].join(" ");
            for bad in [
                "x13", "w13", "x14", "w14", "x23", "w23", "x24", "w24", "x28", "w28",
            ] {
                assert!(
                    !operands.split(|c: char| !c.is_alphanumeric()).any(|t| t == bad),
                    "FORBIDDEN ARM64EC register '{bad}' found in: {trimmed}"
                );
            }
            for v in 16..=31 {
                for pfx in ["v", "q", "d", "s", "h", "b"] {
                    let tok = format!("{pfx}{v}");
                    if operands.contains(&tok) {
                        // Ignore branch mnemonics like b.gt (no digits)
                        assert!(
                            !operands.split(|c: char| !c.is_alphanumeric()).any(|t| t == tok),
                            "FORBIDDEN ARM64EC SIMD register '{tok}' found in: {trimmed}"
                        );
                    }
                }
            }
        }
    }

    fn disassemble_coff(obj_bytes: &[u8], tag: &str) -> String {
        let objdump = if let Ok(llvm_mingw) = std::env::var("CROSS86_LLVM_MINGW") {
            let p = std::path::PathBuf::from(&llvm_mingw)
                .join("bin")
                .join("llvm-objdump");
            assert!(
                p.is_file(),
                "CROSS86_LLVM_MINGW='{}' does not contain bin/llvm-objdump",
                llvm_mingw
            );
            p.to_string_lossy().into_owned()
        } else {
            "llvm-objdump".to_string()
        };
        let tmp_path = std::env::temp_dir().join(format!("aot_llvm_v2_{tag}.obj"));
        std::fs::write(&tmp_path, obj_bytes).expect("write temp obj");
        let out = std::process::Command::new(&objdump)
            .args(["-d", tmp_path.to_str().expect("utf8 path")])
            .output()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to run '{objdump}' (set CROSS86_LLVM_MINGW or ensure llvm-objdump is on PATH): {e}"
                )
            });
        let _ = std::fs::remove_file(&tmp_path);
        assert!(out.status.success(), "llvm-objdump failed");
        String::from_utf8(out.stdout).expect("utf8 disasm")
    }

    /// Pillar 4 Worked Example (AIO-Graphics-Test.exe 0x26590):
    ///   add eax, 1; cmp eax, edx; jg .Lloop; ret
    /// Must lower directly to `icmp sgt i32` in LLVM IR and compile at `-O2` ARM64EC
    /// with 0 forbidden EC regs and clean `cmp` + `b.gt` (zero flag bit-packing).
    #[test]
    fn aio_0x26590_compiles_clean_to_icmp_sgt_and_arm64ec_obj() {
        let code: &[u8] = &[
            0x83, 0xc0, 0x01, // add eax, 1
            0x39, 0xd0, // cmp eax, edx
            0x7f, 0xf9, // jg -7
            0xc3, // ret
        ];
        let mut func =
            lift_function("aio_26590", 0x140026590, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("icmp sgt i32"), "expected direct icmp sgt i32:\n{ir}");
        assert!(!obj.is_empty());

        let disasm = disassemble_coff(&obj, "aio_26590");
        assert_zero_forbidden_ec_regs(&disasm);
        // LLVM -O2 even recognizes the signed loop trip count or emits cmp + b.gt directly!
        assert!(
            !disasm.contains("tbnz") && !disasm.contains("cset"),
            "unexpected flag bit-packing in AArch64 output:\n{disasm}"
        );
        let insns = count_disasm_insns(&disasm);
        eprintln!(
            "[aot-llvm-v2] aio_0x26590: ir_bytes={}, arm64ec_text_insns={} (4 x86 insns -> R_x86={:.2}x)",
            ir.len(),
            insns,
            insns as f64 / 4.0
        );
    }

    /// 5-layer TSO end-to-end: stack/rdata/gs emit plain loads/stores (+ !invariant.load on .rdata),
    /// while heap emits `load atomic ... acquire` (`ldar`) and 0 forbidden EC regs.
    #[test]
    fn five_layer_tso_compiles_clean_arm64ec_with_relaxed_stack_and_tso_heap() {
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0x48, 0x89, 0x4c, 0x24, 0x10, // mov [rsp+0x10], rcx (stack -> Relaxed)
            0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rax, gs:[0x30] (TEB -> Relaxed)
            0x48, 0x8b, 0x15, 0x00, 0x10, 0x00, 0x00, // mov rdx, [rip+0x1000] (.rdata -> Relaxed + !invariant.load)
            0x4e, 0x8b, 0x44, 0x89, 0x08, // mov r8, [rcx+r9*4+8] (heap -> TsoAcquire)
            0x48, 0x01, 0xd0, // add rax, rdx
            0x4c, 0x01, 0xc0, // add rax, r8
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3, // ret
        ];
        let cfg = LiftConfig {
            rdata_ranges: vec![(0x140002000, 0x140004000)],
        };
        let mut func = lift_function("tso_5layer", 0x140001000, code, &cfg).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("!invariant.load !99"), "expected !invariant.load on .rdata:\n{ir}");
        assert!(ir.contains("load atomic i64"), "expected atomic acquire on heap load:\n{ir}");
        assert!(ir.contains("store i64"), "expected relaxed store on non-escaping stack:\n{ir}");

        let disasm = disassemble_coff(&obj, "tso_5layer");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(disasm.contains("ldar"), "expected ldar for heap TsoAcquire:\n{disasm}");
        assert!(!disasm.contains("stlr"), "stack store should be plain str, not stlr:\n{disasm}");
    }

    /// Stage C end-to-end: IMUL, CDQ, IDIV (cold #DE deopt), POPCNT, TZCNT, LOCK CMPXCHG, MFENCE.
    #[test]
    fn stage_c_compiles_clean_arm64ec_with_cold_deopt_and_zero_forbidden_regs() {
        let code: &[u8] = &[
            0x0f, 0xaf, 0xc2, // imul eax, edx
            0x99, // cdq
            0xf7, 0xf9, // idiv ecx
            0xf3, 0x0f, 0xb8, 0xc0, // popcnt eax, eax
            0xf3, 0x0f, 0xbc, 0xd0, // tzcnt edx, eax
            0xf0, 0x0f, 0xb1, 0x11, // lock cmpxchg [rcx], edx
            0x0f, 0xae, 0xf0, // mfence
            0xc3, // ret
        ];
        let mut func =
            lift_function("stage_c_fn", 0x140006000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("\"deopt\""), "expected cold #DE deopt bundle:\n{ir}");
        assert!(ir.contains("cmpxchg ptr"), "expected LLVM cmpxchg:\n{ir}");
        assert!(ir.contains("fence seq_cst"), "expected LLVM fence seq_cst:\n{ir}");

        let disasm = disassemble_coff(&obj, "stage_c_fn");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(disasm.contains("sdiv"), "expected AArch64 sdiv:\n{disasm}");
        assert!(disasm.contains("casal"), "expected ARMv8.1 LSE casal for LOCK CMPXCHG:\n{disasm}");
    }

    fn count_disasm_insns(disasm: &str) -> usize {
        let mut in_text = false;
        let mut n = 0;
        for l in disasm.lines() {
            if l.starts_with("Disassembly of section ") {
                in_text = l.contains(".text:");
                continue;
            }
            if !in_text {
                continue;
            }
            let p: Vec<&str> = l.trim().split_whitespace().collect();
            if p.len() >= 3 && p[0].ends_with(':') {
                n += 1;
            }
        }
        n
    }

    /// Stage D end-to-end: SSE2 4-wide FP dot-product loop + UCOMISS + JA.
    /// Verifies native NEON fmul/fadd/fmla + fcmp, 0 forbidden v16..v31 SIMD regs, 0 forbidden EC GPRs.
    #[test]
    fn stage_d_sse2_dot_product_compiles_clean_neon_and_zero_forbidden_v16_31() {
        // SSE2 dot-product kernel (12 x86 instructions):
        //   xorps  xmm0, xmm0             (0f 57 c0)
        // .Lloop:
        //   movups xmm1, [rcx]            (0f 10 09)
        //   mulps  xmm1, [rdx]            (0f 59 0a)
        //   addps  xmm0, xmm1             (0f 58 c1)
        //   add    rcx, 16                (48 83 c1 10)
        //   add    rdx, 16                (48 83 c2 10)
        //   dec    r8d                    (41 ff c8)
        //   jne    .Lloop (-19 = 0xed)    (75 ed)
        //   movss  [r9], xmm0             (f3 41 0f 11 01)
        //   ucomiss xmm0, xmm2            (0f 2e c2)
        //   seta   al                     (0f 97 c0)
        //   ret                           (c3)
        let code: &[u8] = &[
            0x0f, 0x57, 0xc0,
            0x0f, 0x10, 0x09,
            0x0f, 0x59, 0x0a,
            0x0f, 0x58, 0xc1,
            0x48, 0x83, 0xc1, 0x10,
            0x48, 0x83, 0xc2, 0x10,
            0x41, 0xff, 0xc8,
            0x75, 0xea,
            0xf3, 0x41, 0x0f, 0x11, 0x01,
            0x0f, 0x2e, 0xc2,
            0x0f, 0x97, 0xc0,
            0xc3,
        ];
        let mut func =
            lift_function("sse2_dot4", 0x140007000, code, &LiftConfig::default()).expect("lift");
        // Relax with Layer-1 volatile metadata (clean PE fast path) to measure hot NEON loop density.
        let tso_cfg = TsoConfig {
            has_volatile_metadata: true,
            hardware_tso: false,
            max_layer: 4,
        };
        passes::run_default_pipeline(&mut func, &tso_cfg);

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("fmul <4 x float>"), "expected packed fmul <4 x float>:\n{ir}");
        assert!(ir.contains("fadd <4 x float>"), "expected packed fadd <4 x float>:\n{ir}");
        assert!(ir.contains("fcmp ogt float"), "expected direct fcmp ogt float:\n{ir}");

        let disasm = disassemble_coff(&obj, "sse2_dot4");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(
            disasm.contains("fmla") || (disasm.contains("fmul") && disasm.contains("fadd")),
            "expected native NEON fmla or fmul+fadd:\n{disasm}"
        );
        assert!(disasm.contains("fcmp") || disasm.contains("fcmgt"), "expected native AArch64 fcmp/fcmgt:\n{disasm}");

        let insns = count_disasm_insns(&disasm);
        eprintln!(
            "[aot-llvm-v2] sse2_dot4: ir_bytes={}, arm64ec_insns={} (12 x86 insns -> R_x86={:.2}x)",
            ir.len(),
            insns,
            insns as f64 / 12.0
        );
    }
}
