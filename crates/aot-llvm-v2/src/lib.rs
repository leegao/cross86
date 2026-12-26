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

pub mod dual_st;
mod fast_abi;
mod flags;
mod state_sync;
mod string_helpers;

pub use dual_st::{
    C86_TSO_MT_FLAG, DualStCandidate, score_function_for_dual_st, select_dual_st_rvas,
};

pub use fast_abi::{analyze_v2_fast_callee, build_v2_fast_callees, build_v2_fast_callees_from_summaries, build_v2_fast_callees_from_summaries_full, build_v2_fast_callees_with_config, build_v2_fast_callees_with_stats, V2FastAbiConfig, compute_whole_program_no_escape_gprs, compute_whole_program_param_private_masks, build_v2_fast_callees_from_summaries_with_roots, summarize_v2_fast_callee, summarize_v2_fast_callee_with_allocs, summarize_v2_fast_callee_with_reason, FnSummary, V2FastCallee, V2FastRejectReason, V2FastStats};
use flags::{emit_eval_cond_i1, emit_pack_rflags_bits, FlagOrigin};
use string_helpers::{REP_MOVSB_HELPER_IR, REP_MOVSD_HELPER_IR, REP_MOVSQ_HELPER_IR, REP_MOVSW_HELPER_IR, REP_SCASB_HELPER_IR, REP_STOSB_HELPER_IR, REP_STOSD_HELPER_IR, REP_STOSQ_HELPER_IR, SDIV128_CHK_HELPER_IR, SDIV128_HELPER_IR, UDIV128_HELPER_IR};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

thread_local! {
    static TLS_SMT_CACHE: std::cell::RefCell<aot_x86_ir::passes::tso_smt::SmtScheduleCache> =
        std::cell::RefCell::new(aot_x86_ir::passes::tso_smt::SmtScheduleCache::new());
}

use aot_x86_ir::{
    AddrExpr, AluKind, BitOpKind, BlockId, DeoptState, FenceKind, FlagTokenId,
    FpBinOp, FpWidth, Gpr, MemOrder, MemProvenance, MemType, Terminator, ValueId, VecBitOp,
    VerifyError, Width, X86Function, X86Op, Xmm, verify_function,
};

#[derive(Debug, Clone)]
pub enum EmitError {
    VerificationFailed(Vec<VerifyError>),
    UnsupportedOp(String),
    LlvmCompileFailed(String),
    /// Checkpoint v56: Dedicated error variant for `--v2-verify-invariants` failures
    /// so `cross86_aot` fails fast instead of silently falling back to v1 and causing
    /// downstream `lld-link` undefined `_v2` symbol errors.
    InvariantViolation(String),
}

/// Returns `true` iff the current host CPU supports ARMv8.4-A `FEAT_LRCPC2` (`ldapur`/`stlur`).
///
/// Layer 5 TSO (`+rcpc-immo`) must NEVER be enabled on live QEMU/Hangover runs unless this
/// probe (or an explicit `--rcpc2` override on verified RCPC2 hardware) returns `true`.
pub fn host_supports_rcpc2() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            return cpuinfo
                .lines()
                .filter(|l| l.starts_with("Features"))
                .any(|l| l.split_whitespace().any(|tok| tok == "ilrcpc"));
        }
        false
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    {
        false
    }
}


/// Phase 5.2: ARM64EC exception personality routine for zero-cost `invoke`/`landingpad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EhPersonality {
    /// MinGW/GCC SEH Itanium-over-SEH (`@__gxx_personality_seh0`).
    GxxSeh0,
    /// MSVC SEH (`@__C_specific_handler`).
    CSpecificHandler,
    /// MSVC C++ EH v3 (`@__CxxFrameHandler3`).
    CxxFrameHandler3,
    /// MSVC C++ EH v4 (`@__CxxFrameHandler4`).
    CxxFrameHandler4,
}

impl EhPersonality {
    pub fn llvm_symbol(self) -> &'static str {
        match self {
            EhPersonality::GxxSeh0 => "__gxx_personality_seh0",
            EhPersonality::CSpecificHandler => "__C_specific_handler",
            EhPersonality::CxxFrameHandler3 => "__CxxFrameHandler3",
            EhPersonality::CxxFrameHandler4 => "__CxxFrameHandler4",
        }
    }
    pub fn uses_win_funclet(self) -> bool {
        !matches!(self, EhPersonality::GxxSeh0)
    }
}

/// Phase 5.2: Single `try` interval -> `landing_pad` extracted from x64 LSDA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhCallSiteSpec {
    pub try_start_va: u64,
    pub try_end_va: u64,
    pub landing_pad_va: u64,
    pub is_cleanup_only: bool,
}

/// Phase 5.2: Per-function EH specification attached to `EmitOptions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhSpec {
    pub personality: EhPersonality,
    pub call_sites: Vec<EhCallSiteSpec>,
}

impl EhSpec {
    pub fn find_site(&self, guest_rip: u64) -> Option<&EhCallSiteSpec> {
        self.call_sites
            .iter()
            .find(|cs| guest_rip >= cs.try_start_va && guest_rip < cs.try_end_va)
    }
}

/// Unknown #144: Win64 CRT memory operations eligible for freestanding inline
/// `"no-builtins"` LLVM IR lowering (eliminating `@__c86_ext_call` bridge overhead).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineMemOp {
    Memcpy,
    Memset,
    Memmove,
    Strlen,
    Memcmp,
    Strcmp,
    Strchr,
    Memchr,
}

impl InlineMemOp {
    fn arity(self) -> u8 {
        match self {
            InlineMemOp::Strlen => 1,
            InlineMemOp::Strcmp | InlineMemOp::Strchr => 2,
            InlineMemOp::Memcpy | InlineMemOp::Memset | InlineMemOp::Memmove | InlineMemOp::Memcmp | InlineMemOp::Memchr => 3,
        }
    }

    fn sym_name(self) -> &'static str {
        match self {
            InlineMemOp::Memcpy => "@__c86_inline_memcpy",
            InlineMemOp::Memset => "@__c86_inline_memset",
            InlineMemOp::Memmove => "@__c86_inline_memmove",
            InlineMemOp::Strlen => "@__c86_inline_strlen",
            InlineMemOp::Memcmp => "@__c86_inline_memcmp",
            InlineMemOp::Strcmp => "@__c86_inline_strcmp",
            InlineMemOp::Strchr => "@__c86_inline_strchr",
            InlineMemOp::Memchr => "@__c86_inline_memchr",
        }
    }

    fn helper_ir(self) -> String {
        match self {
            InlineMemOp::Memcpy => concat!(
                "define internal fastcc i64 @__c86_inline_memcpy(i64 %dst, i64 %src, i64 %len) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %z = icmp eq i64 %len, 0\n",
                "  %eq = icmp eq i64 %dst, %src\n",
                "  %skip = or i1 %z, %eq\n",
                "  br i1 %skip, label %done, label %chk\n",
                "chk:\n",
                "  %dp = inttoptr i64 %dst to ptr\n",
                "  %sp = inttoptr i64 %src to ptr\n",
                "  %gt = icmp ugt i64 %dst, %src\n",
                "  %diff = sub i64 %dst, %src\n",
                "  %ov = icmp ult i64 %diff, %len\n",
                "  %bwd = and i1 %gt, %ov\n",
                "  br i1 %bwd, label %bwd.loop, label %fwd.loop\n",
                "fwd.loop:\n",
                "  %fi = phi i64 [ 0, %chk ], [ %fi1, %fwd.loop ]\n",
                "  %fsp = getelementptr inbounds i8, ptr %sp, i64 %fi\n",
                "  %fb = load i8, ptr %fsp, align 1\n",
                "  %fdp = getelementptr inbounds i8, ptr %dp, i64 %fi\n",
                "  store i8 %fb, ptr %fdp, align 1\n",
                "  %fi1 = add nuw i64 %fi, 1\n",
                "  %fc = icmp ult i64 %fi1, %len\n",
                "  br i1 %fc, label %fwd.loop, label %done\n",
                "bwd.loop:\n",
                "  %bi = phi i64 [ %len, %chk ], [ %bi1, %bwd.loop ]\n",
                "  %bi1 = sub nuw i64 %bi, 1\n",
                "  %bsp = getelementptr inbounds i8, ptr %sp, i64 %bi1\n",
                "  %bb = load i8, ptr %bsp, align 1\n",
                "  %bdp = getelementptr inbounds i8, ptr %dp, i64 %bi1\n",
                "  store i8 %bb, ptr %bdp, align 1\n",
                "  %bc = icmp ne i64 %bi1, 0\n",
                "  br i1 %bc, label %bwd.loop, label %done\n",
                "done:\n",
                "  ret i64 %dst\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Memset => concat!(
                "define internal fastcc i64 @__c86_inline_memset(i64 %dst, i64 %val, i64 %len) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %z = icmp eq i64 %len, 0\n",
                "  br i1 %z, label %done, label %loop.pre\n",
                "loop.pre:\n",
                "  %dp = inttoptr i64 %dst to ptr\n",
                "  %b = trunc i64 %val to i8\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %loop.pre ], [ %i1, %loop ]\n",
                "  %dp_i = getelementptr inbounds i8, ptr %dp, i64 %i\n",
                "  store i8 %b, ptr %dp_i, align 1\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  %c = icmp ult i64 %i1, %len\n",
                "  br i1 %c, label %loop, label %done\n",
                "done:\n",
                "  ret i64 %dst\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Memmove => concat!(
                "define internal fastcc i64 @__c86_inline_memmove(i64 %dst, i64 %src, i64 %len) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %z = icmp eq i64 %len, 0\n",
                "  %eq = icmp eq i64 %dst, %src\n",
                "  %skip = or i1 %z, %eq\n",
                "  br i1 %skip, label %done, label %chk\n",
                "chk:\n",
                "  %dp = inttoptr i64 %dst to ptr\n",
                "  %sp = inttoptr i64 %src to ptr\n",
                "  %gt = icmp ugt i64 %dst, %src\n",
                "  %diff = sub i64 %dst, %src\n",
                "  %ov = icmp ult i64 %diff, %len\n",
                "  %bwd = and i1 %gt, %ov\n",
                "  br i1 %bwd, label %bwd.loop, label %fwd.loop\n",
                "fwd.loop:\n",
                "  %fi = phi i64 [ 0, %chk ], [ %fi1, %fwd.loop ]\n",
                "  %fsp = getelementptr inbounds i8, ptr %sp, i64 %fi\n",
                "  %fb = load i8, ptr %fsp, align 1\n",
                "  %fdp = getelementptr inbounds i8, ptr %dp, i64 %fi\n",
                "  store i8 %fb, ptr %fdp, align 1\n",
                "  %fi1 = add nuw i64 %fi, 1\n",
                "  %fc = icmp ult i64 %fi1, %len\n",
                "  br i1 %fc, label %fwd.loop, label %done\n",
                "bwd.loop:\n",
                "  %bi = phi i64 [ %len, %chk ], [ %bi1, %bwd.loop ]\n",
                "  %bi1 = sub nuw i64 %bi, 1\n",
                "  %bsp = getelementptr inbounds i8, ptr %sp, i64 %bi1\n",
                "  %bb = load i8, ptr %bsp, align 1\n",
                "  %bdp = getelementptr inbounds i8, ptr %dp, i64 %bi1\n",
                "  store i8 %bb, ptr %bdp, align 1\n",
                "  %bc = icmp ne i64 %bi1, 0\n",
                "  br i1 %bc, label %bwd.loop, label %done\n",
                "done:\n",
                "  ret i64 %dst\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Strlen => concat!(
                "define internal fastcc i64 @__c86_inline_strlen(i64 %s) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %p = inttoptr i64 %s to ptr\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]\n",
                "  %pi = getelementptr inbounds i8, ptr %p, i64 %i\n",
                "  %b = load i8, ptr %pi, align 1\n",
                "  %z = icmp eq i8 %b, 0\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  br i1 %z, label %done, label %loop\n",
                "done:\n",
                "  ret i64 %i\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Memcmp => concat!(
                "define internal fastcc i64 @__c86_inline_memcmp(i64 %s1, i64 %s2, i64 %len) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %z = icmp eq i64 %len, 0\n",
                "  %eq = icmp eq i64 %s1, %s2\n",
                "  %skip = or i1 %z, %eq\n",
                "  br i1 %skip, label %ret0, label %loop.pre\n",
                "loop.pre:\n",
                "  %p1 = inttoptr i64 %s1 to ptr\n",
                "  %p2 = inttoptr i64 %s2 to ptr\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %loop.pre ], [ %i1, %next ]\n",
                "  %q1 = getelementptr inbounds i8, ptr %p1, i64 %i\n",
                "  %q2 = getelementptr inbounds i8, ptr %p2, i64 %i\n",
                "  %b1 = load i8, ptr %q1, align 1\n",
                "  %b2 = load i8, ptr %q2, align 1\n",
                "  %ne = icmp ne i8 %b1, %b2\n",
                "  br i1 %ne, label %diff, label %next\n",
                "next:\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  %cont = icmp ult i64 %i1, %len\n",
                "  br i1 %cont, label %loop, label %ret0\n",
                "diff:\n",
                "  %u1 = zext i8 %b1 to i32\n",
                "  %u2 = zext i8 %b2 to i32\n",
                "  %d32 = sub nsw i32 %u1, %u2\n",
                "  %d64 = zext i32 %d32 to i64\n",
                "  ret i64 %d64\n",
                "ret0:\n",
                "  ret i64 0\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Strcmp => concat!(
                "define internal fastcc i64 @__c86_inline_strcmp(i64 %s1, i64 %s2) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %p1 = inttoptr i64 %s1 to ptr\n",
                "  %p2 = inttoptr i64 %s2 to ptr\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]\n",
                "  %q1 = getelementptr inbounds i8, ptr %p1, i64 %i\n",
                "  %q2 = getelementptr inbounds i8, ptr %p2, i64 %i\n",
                "  %b1 = load i8, ptr %q1, align 1\n",
                "  %b2 = load i8, ptr %q2, align 1\n",
                "  %ne = icmp ne i8 %b1, %b2\n",
                "  %nul = icmp eq i8 %b1, 0\n",
                "  %stop = or i1 %ne, %nul\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  br i1 %stop, label %done, label %loop\n",
                "done:\n",
                "  %u1 = zext i8 %b1 to i32\n",
                "  %u2 = zext i8 %b2 to i32\n",
                "  %d32 = sub nsw i32 %u1, %u2\n",
                "  %d64 = zext i32 %d32 to i64\n",
                "  ret i64 %d64\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Strchr => concat!(
                "define internal fastcc i64 @__c86_inline_strchr(i64 %s, i64 %c) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %p = inttoptr i64 %s to ptr\n",
                "  %t = trunc i64 %c to i8\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %entry ], [ %i1, %next ]\n",
                "  %q = getelementptr inbounds i8, ptr %p, i64 %i\n",
                "  %b = load i8, ptr %q, align 1\n",
                "  %hit = icmp eq i8 %b, %t\n",
                "  br i1 %hit, label %found, label %chk_nul\n",
                "chk_nul:\n",
                "  %nul = icmp eq i8 %b, 0\n",
                "  br i1 %nul, label %not_found, label %next\n",
                "next:\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  br label %loop\n",
                "found:\n",
                "  %res = add i64 %s, %i\n",
                "  ret i64 %res\n",
                "not_found:\n",
                "  ret i64 0\n",
                "}\n",
            ).to_string(),
            InlineMemOp::Memchr => concat!(
                "define internal fastcc i64 @__c86_inline_memchr(i64 %s, i64 %c, i64 %len) noinline nounwind uwtable \"no-builtins\" {\n",
                "entry:\n",
                "  %z = icmp eq i64 %len, 0\n",
                "  br i1 %z, label %not_found, label %loop.pre\n",
                "loop.pre:\n",
                "  %p = inttoptr i64 %s to ptr\n",
                "  %t = trunc i64 %c to i8\n",
                "  br label %loop\n",
                "loop:\n",
                "  %i = phi i64 [ 0, %loop.pre ], [ %i1, %next ]\n",
                "  %q = getelementptr inbounds i8, ptr %p, i64 %i\n",
                "  %b = load i8, ptr %q, align 1\n",
                "  %hit = icmp eq i8 %b, %t\n",
                "  br i1 %hit, label %found, label %next\n",
                "next:\n",
                "  %i1 = add nuw i64 %i, 1\n",
                "  %cont = icmp ult i64 %i1, %len\n",
                "  br i1 %cont, label %loop, label %not_found\n",
                "found:\n",
                "  %res = add i64 %s, %i\n",
                "  ret i64 %res\n",
                "not_found:\n",
                "  ret i64 0\n",
                "}\n",
            ).to_string(),
        }
    }
}

/// Checkpoint v39 (Unknown #144/#148): Freestanding `"no-builtins"` `uwtable` LLVM IR helper
/// implementing x86-64 `CPUID` (`<4 x i32> = {eax, ebx, ecx, edx}`).
pub fn cpuid_helper_ir(with_handler_ptr: bool) -> String {
    let linkage = if with_handler_ptr { "dso_local" } else { "internal" };
    let mut s = String::new();
    if with_handler_ptr {
        s.push_str("@c86_cpuid_handler_ptr = dso_local dllexport global ptr null, align 8\n");
    }
    s.push_str(&format!(
        "define {linkage} <4 x i32> @__c86_cpuid(i32 %leaf, i32 %subleaf) noinline nounwind uwtable \"no-builtins\" {{\n"
    ));
    s.push_str("entry:\n");
    if with_handler_ptr {
        s.push_str("  %h = load ptr, ptr @c86_cpuid_handler_ptr, align 8\n");
        s.push_str("  %has_h = icmp ne ptr %h, null\n");
        s.push_str("  br i1 %has_h, label %call_rt, label %fallback\n");
        s.push_str("call_rt:\n");
        s.push_str("  %out = alloca <4 x i32>, align 16\n");
        s.push_str("  call void %h(i32 %leaf, i32 %subleaf, ptr %out)\n");
        s.push_str("  %rt_res = load <4 x i32>, ptr %out, align 16\n");
        s.push_str("  ret <4 x i32> %rt_res\n");
        s.push_str("fallback:\n");
    }
    s.push_str("  switch i32 %leaf, label %def [\n");
    s.push_str("    i32 0, label %l0\n");
    s.push_str("    i32 1, label %l1\n");
    s.push_str("    i32 7, label %l7\n");
    s.push_str("    i32 -2147483648, label %le0\n");
    s.push_str("    i32 -2147483647, label %le1\n");
    s.push_str("    i32 -2147483646, label %le2\n");
    s.push_str("    i32 -2147483645, label %le3\n");
    s.push_str("    i32 -2147483644, label %le4\n");
    s.push_str("  ]\n");
    s.push_str("l0:\n  ret <4 x i32> <i32 13, i32 1970169159, i32 1818588270, i32 1231384169>\n");
    s.push_str("l1:\n  ret <4 x i32> <i32 656993, i32 67584, i32 -2103959039, i32 126614527>\n");
    s.push_str("l7:\n  ret <4 x i32> zeroinitializer\n");
    s.push_str("le0:\n  ret <4 x i32> <i32 -2147483644, i32 0, i32 0, i32 0>\n");
    s.push_str("le1:\n  ret <4 x i32> <i32 0, i32 0, i32 1, i32 739248128>\n");
    s.push_str("le2:\n  ret <4 x i32> <i32 1936683619, i32 540424307, i32 1953655126, i32 543973749>\n");
    s.push_str("le3:\n  ret <4 x i32> <i32 542462019, i32 538976288, i32 538976288, i32 538976288>\n");
    s.push_str("le4:\n  ret <4 x i32> <i32 538976288, i32 538976288, i32 538976288, i32 538976288>\n");
    s.push_str("def:\n  ret <4 x i32> zeroinitializer\n}\n");
    s
}

/// Checkpoint v50 (P1.4): Per-function PGO hotness hint derived from `--pgo-profile`
/// (`AOT_PROFILE_RVA` counts). Controls LLVM `inlinehint` / `cold optsize` attributes
/// and PIC-1 indirect-call inline-cache site selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PgoFnHint {
    #[default]
    None,
    Hot,
    Cold,
}

#[derive(Debug, Clone)]
pub struct EmitOptions {
    pub triple: String,
    pub cpu: String,
    pub features: String,
    pub opt_level: u8,
    /// When `true` (used by `aot_crosscheck` harness without stackmap unwinder),
    /// cold `#DE` deopt trap blocks flush `deopt.live_gprs` to `%state` before `@__c86_deopt_exit`.
    pub flush_state_on_deopt: bool,
    /// Phase 5.2: Optional x64 LSDA exception-handling spec for zero-cost `invoke`/`landingpad`.
    pub eh_spec: Option<EhSpec>,
    /// Emit `dso_local fastcc` for `_v2` inner bodies and `declare fastcc` for cross-shard calls.
    pub external_v2_fast_abi: bool,
    /// Unknown #133A SMC safety: when `false` (default), direct `_v2` calls whose callee spans
    /// any 4 KiB guest page outside the caller's own page range are marked `noinline` so LLVM
    /// cannot bake a cross-page callee body into the caller. Same-page helpers remain inlineable.
    pub allow_cross_page_v2_inlining: bool,
    /// Unknown #147: Maximum guest byte span for SMC-sound cross-4KiB inlining of pure
    /// leaf helpers (`!clobbers_state`) when `.c86deps` propagates callee page bits (0 = disabled).
    pub cross_page_inline_max_bytes: u32,
    /// Unknown #139: Proven interprocedural entry GPR alignment facts (empty for external roots).
    pub param_aligns: BTreeMap<Gpr, aot_x86_ir::passes::align_provenance::AlignInfo>,
    /// Unknown #139: Known 16-byte-aligned Win64 allocator IAT/thunk VAs.
    pub allocators: aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet,
    /// Phase 5 / Tier 7: Emit a guarded single-threaded (`_st`) variant.
    /// Forces state-clobbering callees through `@__c86_ext_call` and emits a post-call
    /// `TSO_MT_FLAG` (bit 32 of `smc_epoch`) bailout via `@__c86_deopt_exit(next_rip)`
    /// so in-flight `_st` frames immediately resume in strict mode after `CreateThread`
    /// or `NtMapViewOfSection`.
    pub single_thread_guarded: bool,
    /// Unknown #144: Map from Win64 IAT slot VA or 6-byte `ff 25` thunk VA to an inlineable
    /// freestanding `"no-builtins"` memory operation (`memcpy`/`memset`/`memmove`).
    pub memop_targets: BTreeMap<u64, InlineMemOp>,
    /// When `true` (TSO-enabled builds), emit boundary `fence release`/`fence acquire` around
    /// inline `@__c86_inline_mem*` helpers while keeping the inner loop barrier-free.
    pub tso_memop_fences: bool,
    /// Checkpoint v39: When `true`, shards emit `declare <4 x i32> @__c86_cpuid(i32, i32)`
    /// resolved by `meta.obj` (which also exports `@c86_cpuid_handler_ptr` for live runtime
    /// `CpuidTable` parity). When `false`, standalone single-function modules emit an inline
    /// freestanding `internal` `@__c86_cpuid` fallback.
    pub external_cpuid_helper: bool,
    /// Checkpoint v48: When `true` (used when `--v2-deopt` is disabled), cold `#DE`
    /// traps (`X86Op::Div`) and `Terminator::Deopt` in `GuestContext` functions flush
    /// `deopt.live_gprs`, clear lazy flags, store the slid `next_rip` into `%state`,
    /// and `ret void` cleanly instead of calling `@__c86_deopt_exit`. This keeps
    /// `needs_deopt == false` so `div`/`idiv` functions stay in native v2 instead of
    /// falling back to continuation-less v1.
    pub inline_state_deopt: bool,
    /// Checkpoint v50 (P1.2): Enable per-callsite 1-entry monomorphic inline cache (PIC-1)
    /// on hot indirect `CallExternal` sites (loop-nested or `PgoFnHint::Hot`, capped at 4/fn).
    pub enable_pic1: bool,
    /// Checkpoint v50 (P1.4): PGO hot/cold function hint (`inlinehint` vs `cold optsize`).
    pub pgo_hint: PgoFnHint,
    /// Checkpoint v55: Run the compile-time SSA invariant verifier on every emitted function
    /// and fail fast on omitted-entry leaks or silent register zeroing.
    pub verify_invariants: bool,
    /// Checkpoint v58: Optional guest RVA for compiler-instrumented Perfetto function
    /// enter/exit tracing (`--v2-perfetto-trace`). Emits `@__c86_trace_fn(0, rva, 0)` on
    /// entry and `@__c86_trace_fn(1, rva, 0)` before every return/tail-jump.
    pub perfetto_trace_rva: Option<u32>,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            triple: "arm64ec-pc-windows-msvc".to_string(),
            cpu: "generic".to_string(),
            features: "+lse".to_string(),
            opt_level: 2,
            flush_state_on_deopt: false,
            eh_spec: None,
            external_v2_fast_abi: false,
            allow_cross_page_v2_inlining: false,
            cross_page_inline_max_bytes: 0,
            param_aligns: BTreeMap::new(),
            allocators: aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default(),
            single_thread_guarded: false,
            memop_targets: BTreeMap::new(),
            tso_memop_fences: true,
            external_cpuid_helper: false,
            inline_state_deopt: false,
            enable_pic1: false,
            pgo_hint: PgoFnHint::None,
            verify_invariants: false,
            perfetto_trace_rva: None,
        }
    }
}

/// Phase 4 / Tier 6: Adjacent 64-bit TSO load/store pair fused into `ldiapp`/`stilp`.
#[derive(Debug, Clone)]
enum Rcpc3PairKind {
    LoadPair {
        low_addr: AddrExpr,
        low_dst: ValueId,
        high_dst: ValueId,
    },
    StorePair {
        low_addr: AddrExpr,
        low_val: ValueId,
        high_val: ValueId,
    },
}

/// Phase 4 / Tier 6: Identifies adjacent 16-byte-aligned 64-bit TSO acquire loads or
/// release stores (`[base + disp]` and `[base + disp + 8]`) within `b` that can be
/// soundly fused into a single `load/store atomic i128 acquire/release, align 16`
/// (`ldiapp`/`stilp`) under `+rcpc3,+lse2`.
fn find_rcpc3_pairs(
    b: &aot_x86_ir::BasicBlock,
    align_map: &aot_x86_ir::passes::align_provenance::AlignMap,
    tso_plan: &aot_x86_ir::passes::tso_delay_set::TsoBarrierPlan,
    has_rcpc3: bool,
    has_lse2: bool,
) -> (BTreeMap<usize, Rcpc3PairKind>, BTreeSet<usize>) {
    let mut starts = BTreeMap::new();
    let mut skips = BTreeSet::new();
    if !(has_rcpc3 && has_lse2) || b.insts.len() < 2 {
        return (starts, skips);
    }
    let same_base_index = |a0: &AddrExpr, a1: &AddrExpr| -> bool {
        a0.base == a1.base
            && a0.index == a1.index
            && a0.seg_gs == a1.seg_gs
            && a0.rip_rel == a1.rip_rel
    };
    let mut i = 0usize;
    while i + 1 < b.insts.len() {
        let i0 = &b.insts[i];
        let i1 = &b.insts[i + 1];
        if !tso_plan.force_plain(b.id, i) && !tso_plan.force_plain(b.id, i + 1) {
            match (&i0.op, &i1.op) {
                (
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: a0,
                        order: MemOrder::TsoAcquire,
                        ..
                    },
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: a1,
                        order: MemOrder::TsoAcquire,
                        ..
                    },
                ) => {
                    if let (Some(d0), Some(d1)) = (i0.dst, i1.dst) {
                        let dep_on_d0 =
                            a1.base == Some(d0) || a1.index.map(|(v, _)| v) == Some(d0);
                        if d0 != d1 && !dep_on_d0 && same_base_index(a0, a1) {
                            let pair_opt = if a0.disp.checked_add(8) == Some(a1.disp) {
                                Some((a0, align_map.inst_addr_align(b.id, i), d0, d1))
                            } else if a1.disp.checked_add(8) == Some(a0.disp) {
                                Some((a1, align_map.inst_addr_align(b.id, i + 1), d1, d0))
                            } else {
                                None
                            };
                            if let Some((low_addr, low_align, low_dst, high_dst)) = pair_opt {
                                if aot_x86_ir::passes::align_provenance::can_use_rcpc3_pair_atomic(
                                    low_align, has_rcpc3, has_lse2,
                                ) {
                                    starts.insert(
                                        i,
                                        Rcpc3PairKind::LoadPair {
                                            low_addr: low_addr.clone(),
                                            low_dst,
                                            high_dst,
                                        },
                                    );
                                    skips.insert(i + 1);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }
                }
                (
                    X86Op::Store {
                        ty: MemType::I64,
                        addr: a0,
                        val: v0,
                        order: MemOrder::TsoRelease,
                        ..
                    },
                    X86Op::Store {
                        ty: MemType::I64,
                        addr: a1,
                        val: v1,
                        order: MemOrder::TsoRelease,
                        ..
                    },
                ) => {
                    if same_base_index(a0, a1) {
                        let pair_opt = if a0.disp.checked_add(8) == Some(a1.disp) {
                            Some((a0, align_map.inst_addr_align(b.id, i), *v0, *v1))
                        } else if a1.disp.checked_add(8) == Some(a0.disp) {
                            Some((a1, align_map.inst_addr_align(b.id, i + 1), *v1, *v0))
                        } else {
                            None
                        };
                        if let Some((low_addr, low_align, low_val, high_val)) = pair_opt {
                            if aot_x86_ir::passes::align_provenance::can_use_rcpc3_pair_atomic(
                                low_align, has_rcpc3, has_lse2,
                            ) {
                                starts.insert(
                                    i,
                                    Rcpc3PairKind::StorePair {
                                        low_addr: low_addr.clone(),
                                        low_val,
                                        high_val,
                                    },
                                );
                                skips.insert(i + 1);
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    (starts, skips)
}


/// Checkpoint v49 (P0.6): Optimistic fixed-point analysis proving which `i64`
/// `ValueId`s are guaranteed to have zero upper 32 bits (`val <= u32::MAX`).
/// Allows `X86Op::Zext(W64, Trunc(W32, x))` to lower directly to `add i64 x, 0`
/// instead of a redundant `trunc` + `zext` (`mov wN, wN`) across loop phis.
fn compute_known_zero_upper32(
    func: &X86Function,
    val_widths: &BTreeMap<ValueId, Width>,
) -> (BTreeSet<ValueId>, BTreeMap<ValueId, ValueId>) {
    let mut trunc_w32_from_w64: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut known: BTreeSet<ValueId> = BTreeSet::new();
    let mut phis: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
    let mut copies: Vec<(ValueId, ValueId)> = Vec::new();
    let mut ands: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    let mut or_xors: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    let mut selects: Vec<(ValueId, ValueId, ValueId)> = Vec::new();

    for b in &func.blocks {
        for phi in &b.phis {
            if phi.width == Width::W64 && !phi.incoming.is_empty() {
                known.insert(phi.dst);
                phis.push((phi.dst, phi.incoming.iter().map(|&(_, v)| v).collect()));
            }
        }
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            match &inst.op {
                X86Op::Const(Width::W64, c) if *c <= u32::MAX as u64 => {
                    known.insert(dst);
                }
                X86Op::Zext(Width::W64, src) => {
                    let sw = val_widths.get(src).copied().unwrap_or(Width::W32);
                    if matches!(sw, Width::W8 | Width::W16 | Width::W32) {
                        known.insert(dst);
                    }
                }
                X86Op::Trunc(Width::W32, src) => {
                    if val_widths.get(src).copied().unwrap_or(Width::W64) == Width::W64 {
                        trunc_w32_from_w64.insert(dst, *src);
                    }
                }
                X86Op::Copy(Width::W64, src) => {
                    known.insert(dst);
                    copies.push((dst, *src));
                }
                X86Op::Alu { kind: AluKind::And, width: Width::W64, lhs, rhs: Some(rhs), .. } => {
                    known.insert(dst);
                    ands.push((dst, *lhs, *rhs));
                }
                X86Op::Alu { kind: AluKind::Or | AluKind::Xor, width: Width::W64, lhs, rhs: Some(rhs), .. } => {
                    known.insert(dst);
                    or_xors.push((dst, *lhs, *rhs));
                }
                X86Op::Select { width: Width::W64, true_val: tval, false_val: fval, .. } => {
                    known.insert(dst);
                    selects.push((dst, *tval, *fval));
                }
                _ => {}
            }
        }
    }

    loop {
        let mut changed = false;
        for (dst, srcs) in &phis {
            if known.contains(dst) && !srcs.iter().all(|v| known.contains(v)) {
                known.remove(dst);
                changed = true;
            }
        }
        for &(dst, src) in &copies {
            if known.contains(&dst) && !known.contains(&src) {
                known.remove(&dst);
                changed = true;
            }
        }
        for &(dst, l, r) in &ands {
            if known.contains(&dst) && !(known.contains(&l) || known.contains(&r)) {
                known.remove(&dst);
                changed = true;
            }
        }
        for &(dst, l, r) in &or_xors {
            if known.contains(&dst) && !(known.contains(&l) && known.contains(&r)) {
                known.remove(&dst);
                changed = true;
            }
        }
        for &(dst, t, f) in &selects {
            if known.contains(&dst) && !(known.contains(&t) && known.contains(&f)) {
                known.remove(&dst);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (known, trunc_w32_from_w64)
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


/// Returns `true` if the very next memory/barrier/call instruction in `rest` (same basic block)
/// unconditionally emits a leading `fence release` or `fence seq_cst` (`dmb ish`) before touching
/// memory. In that case, a preceding `fence acquire` (`dmb ishld`) with zero intervening memory
/// operations is strictly subsumed by the immediately following `dmb ish` and can be safely omitted
/// (Unknown #127).
#[allow(dead_code)]
fn next_mem_op_emits_leading_full_fence(
    rest: &[aot_x86_ir::X86Inst],
    opts: &EmitOptions,
) -> bool {
    let has_rcpc = opts.features.contains("+rcpc-immo");
    for next in rest {
        match &next.op {
            // Unknown #132A: Thread-private MemOrder::Relaxed accesses (proven non-escaping
            // stack frame, ImmutableRdata, ThreadLocalGs, NonVolatile) have zero inter-thread
            // visibility, so delaying `dmb ishld` past them to an immediately following `dmb ish`
            // is sound under x86-64 TSO.
            X86Op::Store { order: MemOrder::Relaxed, .. }
            | X86Op::StoreScalarFp { order: MemOrder::Relaxed, .. }
            | X86Op::Load { order: MemOrder::Relaxed, .. }
            | X86Op::LoadScalarFp { order: MemOrder::Relaxed, .. } => continue,
            X86Op::Store { ty, order, .. } => {
                let allow_atomic = *ty == MemType::I8 || (*ty != MemType::V128 && has_rcpc);
                return !allow_atomic
                    && matches!(order, MemOrder::TsoRelease | MemOrder::SeqCst | MemOrder::TsoAcquire);
            }
            X86Op::StoreScalarFp { order, .. } => {
                return !has_rcpc
                    && matches!(order, MemOrder::TsoRelease | MemOrder::SeqCst | MemOrder::TsoAcquire);
            }
            X86Op::Load { ty, order, .. } => {
                let allow_atomic = *ty == MemType::I8 || (*ty != MemType::V128 && has_rcpc);
                return !allow_atomic
                    && matches!(order, MemOrder::TsoRelease | MemOrder::SeqCst);
            }
            X86Op::LoadScalarFp { order, .. } => {
                return !has_rcpc
                    && matches!(order, MemOrder::TsoRelease | MemOrder::SeqCst);
            }
            X86Op::Fence(FenceKind::Mfence) | X86Op::Cpuid { .. } => return true,
            X86Op::Fence(_)
            | X86Op::AtomicCmpxchg { .. }
            | X86Op::AtomicXadd { .. } | X86Op::AtomicXchg { .. }
            | X86Op::CallDirect { .. }
            | X86Op::CallExternal { .. }
            | X86Op::RepMovs { .. }
            | X86Op::RepStos { .. }
            | X86Op::RepScas { .. }
            | X86Op::Div { .. } => return false,
            _ => continue,
        }
    }
    false
}

fn llvm_mem_ty(ty: MemType) -> (&'static str, u32) {
    match ty {
        MemType::I8 => ("i8", 1),
        MemType::I16 => ("i16", 2),
        MemType::I32 => ("i32", 4),
        MemType::I64 => ("i64", 8),
        MemType::F32 => ("float", 4),
        MemType::F64 => ("double", 8),
        MemType::V128 => ("<2 x i64>", 1),
    }
}

fn val_name(v: ValueId) -> String {
    format!("%v{}", v.0)
}

fn bb_name(b: BlockId) -> String {
    format!("bb{}", b.0)
}

fn fp_binop_llvm(op: FpBinOp) -> &'static str {
    match op {
        FpBinOp::Add => "fadd",
        FpBinOp::Sub => "fsub",
        FpBinOp::Mul => "fmul",
        FpBinOp::Div => "fdiv",
        FpBinOp::Sqrt => "sqrt",
        FpBinOp::Rcp => "rcp",
        FpBinOp::Rsqrt => "rsqrt",
        FpBinOp::Min => "min",
        FpBinOp::Max => "max",
    }
}

fn sse_fp_cmp_pred(pred: u8) -> &'static str {
    match pred & 7 {
        0 => "oeq",
        1 => "olt",
        2 => "ole",
        3 => "uno",
        4 => "une",
        5 => "uge",
        6 => "ugt",
        7 => "ord",
        _ => unreachable!(),
    }
}

fn block_split_count(op: &X86Op) -> usize {
    match op {
        X86Op::Div { signed: true, .. } => 2,
        X86Op::Div { signed: false, .. } => 1,
        X86Op::AtomicCmpxchg { width, .. } | X86Op::AtomicXadd { width, .. } | X86Op::AtomicXchg { width, .. } => {
            if *width != Width::W8 { 1 } else { 0 }
        }
        _ => 0,
    }
}

#[derive(Debug, Clone)]
enum CallResultSource {
    FromState,
    /// Unknown #149: In `V2FastInner`, call results from `@__c86_ext_call` are captured
    /// from `%state` immediately after the call, right before the outer caller's saved
    /// `%state` slots are restored.
    FromCapturedState {
        gprs: BTreeMap<Gpr, String>,
        xmms: BTreeMap<Xmm, String>,
    },
    FromFastStruct {
        res_var: String,
        ret_ty: String,
        out_gprs: Vec<Gpr>,
        out_xmms: Vec<Xmm>,
        pre_gprs: BTreeMap<Gpr, ValueId>,
        pre_xmms: BTreeMap<Xmm, ValueId>,
    },
}

const WIN64_VOLATILE_GPRS: [Gpr; 7] = [
    Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11,
];

/// Unknown #149: Computes the transitive set of `ValueId`s in a `V2FastInner` function
/// that originate solely from `EntryGpr`/`EntryXmm` registers omitted from `sig`.
/// Those values are emitted as dummy `0` inside `V2FastInner` and must never be
/// flushed into `%state` (which holds the outer caller's real live register values).
fn compute_omitted_v2_entry_vals(
    func: &X86Function,
    sig: &V2FastCallee,
    v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
    inline_memop_toks: &BTreeSet<ValueId>,
) -> BTreeSet<ValueId> {
    // Checkpoint v56: Greatest-fixpoint O(V+E) computation of omitted values.
    // A value is omitted iff it is reachable from an omitted EntryGpr/EntryXmm
    // (or untouched omitted CallResultXmm) through Copy/Phi/passthrough-CallResult
    // edges AND is NOT reachable from any non-omitted definition. Using a greatest
    // fixpoint (via complement BFS of `non_omitted`) handles irreducible loops and
    // mutually recursive Phi cycles (e.g. KittyToy `0x1404d3b80` bb3<->bb4) where a
    // least-fixpoint loop deadlocks and leaves pure-omitted cycle Phis non-omitted.
    let mut call_direct_info: BTreeMap<ValueId, (u64, &[(Gpr, ValueId)], &[(Xmm, ValueId)])> = BTreeMap::new();
    let mut call_ext_info: BTreeMap<ValueId, (&[(Gpr, ValueId)], &[(Xmm, ValueId)])> = BTreeMap::new();
    let mut omitted_seeds: BTreeSet<ValueId> = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            match &inst.op {
                X86Op::EntryGpr(g) if !sig.entry_gprs.contains(g) => {
                    omitted_seeds.insert(dst);
                }
                X86Op::EntryXmm(x) if !sig.entry_xmms.contains(x) => {
                    omitted_seeds.insert(dst);
                }
                X86Op::CallDirect { target_va, in_gprs, in_xmms, .. } => {
                    call_direct_info.insert(dst, (*target_va, in_gprs.as_slice(), in_xmms.as_slice()));
                }
                X86Op::CallExternal { deopt, in_xmms, .. } if inline_memop_toks.contains(&dst) => {
                    call_ext_info.insert(dst, (deopt.live_gprs.as_slice(), in_xmms.as_slice()));
                }
                _ => {}
            }
        }
    }
    if omitted_seeds.is_empty() {
        return BTreeSet::new();
    }

    let mut dependents: std::collections::HashMap<ValueId, Vec<ValueId>> = std::collections::HashMap::new();
    let mut non_omitted: std::collections::HashSet<ValueId> = std::collections::HashSet::new();

    for b in &func.blocks {
        for phi in &b.phis {
            let mut any_non_self = false;
            for &(_, iv) in &phi.incoming {
                if iv == phi.dst {
                    continue;
                }
                any_non_self = true;
                dependents.entry(iv).or_default().push(phi.dst);
            }
            if !any_non_self {
                non_omitted.insert(phi.dst);
            }
        }
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            if omitted_seeds.contains(&dst) {
                continue;
            }
            match &inst.op {
                X86Op::Copy(_, src) => {
                    dependents.entry(*src).or_default().push(dst);
                }
                X86Op::CallResultGpr { call_id, gpr } => {
                    let passthrough_src = if let Some(&(target_va, in_gprs, _)) = call_direct_info.get(call_id) {
                        if let Some(callee) = v2_fast_callees.get(&target_va) {
                            if !callee.out_gprs.contains(gpr) {
                                in_gprs.iter().find(|(g, _)| g == gpr).map(|(_, v)| *v)
                            } else {
                                None
                            }
                        } else if inline_memop_toks.contains(call_id) && *gpr != Gpr::Rax {
                            in_gprs.iter().find(|(g, _)| g == gpr).map(|(_, v)| *v)
                        } else {
                            None
                        }
                    } else if let Some(&(in_gprs, _)) = call_ext_info.get(call_id) {
                        if *gpr != Gpr::Rax {
                            in_gprs.iter().find(|(g, _)| g == gpr).map(|(_, v)| *v)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(pre_v) = passthrough_src {
                        dependents.entry(pre_v).or_default().push(dst);
                    } else {
                        non_omitted.insert(dst);
                    }
                }
                X86Op::CallResultXmm { call_id, xmm } => {
                    // None => call may modify xmm (non_omitted);
                    // Some(Some(pre_v)) => passthrough from pre_v;
                    // Some(None) => untouched EntryXmm(xmm) absent from in_xmms.
                    let passthrough = if let Some(&(target_va, _, in_xmms)) = call_direct_info.get(call_id) {
                        if let Some(callee) = v2_fast_callees.get(&target_va) {
                            if !callee.out_xmms.contains(xmm) {
                                Some(in_xmms.iter().find(|(x, _)| x == xmm).map(|(_, v)| *v))
                            } else {
                                None
                            }
                        } else if inline_memop_toks.contains(call_id) {
                            Some(in_xmms.iter().find(|(x, _)| x == xmm).map(|(_, v)| *v))
                        } else {
                            None
                        }
                    } else if let Some(&(_, in_xmms)) = call_ext_info.get(call_id) {
                        Some(in_xmms.iter().find(|(x, _)| x == xmm).map(|(_, v)| *v))
                    } else {
                        None
                    };
                    match passthrough {
                        Some(Some(pre_v)) => {
                            dependents.entry(pre_v).or_default().push(dst);
                        }
                        Some(None) if !sig.entry_xmms.contains(xmm) => {
                            omitted_seeds.insert(dst);
                        }
                        _ => {
                            non_omitted.insert(dst);
                        }
                    }
                }
                _ => {
                    non_omitted.insert(dst);
                }
            }
        }
    }

    // Propagate `non_omitted` forward to least fixpoint.
    let mut worklist: Vec<ValueId> = non_omitted.iter().copied().collect();
    while let Some(u) = worklist.pop() {
        if let Some(deps) = dependents.get(&u) {
            for &v in deps {
                if non_omitted.insert(v) {
                    worklist.push(v);
                }
            }
        }
    }

    // Propagate `omitted` forward from `omitted_seeds`, excluding `non_omitted`.
    let mut omitted: BTreeSet<ValueId> = BTreeSet::new();
    let mut om_work: Vec<ValueId> = Vec::new();
    for &seed in &omitted_seeds {
        if !non_omitted.contains(&seed) && omitted.insert(seed) {
            om_work.push(seed);
        }
    }
    while let Some(u) = om_work.pop() {
        if let Some(deps) = dependents.get(&u) {
            for &v in deps {
                if !non_omitted.contains(&v) && omitted.insert(v) {
                    om_work.push(v);
                }
            }
        }
    }
    omitted
}


/// Checkpoint v55: Compile-time SSA invariant verifier for `V2FastInner` and `GuestContext`
/// `_v2fast` callsites. Checks for silent register-zeroing and stale-`%state` miscompilations
/// that produce syntactically valid LLVM IR (invisible to `llvm::verifyModule`).
pub fn verify_v2_fast_invariants(
    func: &X86Function,
    v2_inner_sig: Option<&V2FastCallee>,
    has_state_ptr: bool,
    v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
    inline_memop_toks: &BTreeSet<ValueId>,
    omitted: &BTreeSet<ValueId>,
    caller_page_span: (u64, u64),
    allow_cross_page_v2_inlining: bool,
    cross_page_inline_max_bytes: u32,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut used_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut call_direct_info: BTreeMap<ValueId, (u64, &[(Gpr, ValueId)], &[(Xmm, ValueId)])> = BTreeMap::new();
    for b in &func.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.incoming {
                used_vals.insert(v);
            }
        }
        for inst in &b.insts {
            for u in inst.used_values() {
                used_vals.insert(u);
            }
            if let (Some(dst), X86Op::CallDirect { target_va, in_gprs, in_xmms, .. }) = (inst.dst, &inst.op) {
                call_direct_info.insert(dst, (*target_va, in_gprs.as_slice(), in_xmms.as_slice()));
            }
            match &inst.op {
                X86Op::CallDirect { in_gprs, in_xmms, .. } => {
                    for &(_, v) in in_gprs { used_vals.insert(v); }
                    for &(_, v) in in_xmms { used_vals.insert(v); }
                }
                X86Op::CallExternal { target, deopt, in_xmms, .. } => {
                    used_vals.insert(*target);
                    for &(_, v) in &deopt.live_gprs { used_vals.insert(v); }
                    for &(_, v) in in_xmms { used_vals.insert(v); }
                }
                _ => {}
            }
        }
        for u in b.term.used_values() {
            used_vals.insert(u);
        }
        match &b.term {
            Terminator::Ret { out_gprs, out_xmms, .. }
            | Terminator::TailJump { out_gprs, out_xmms, .. } => {
                for &(_, v) in out_gprs { used_vals.insert(v); }
                for &(_, v) in out_xmms { used_vals.insert(v); }
            }
            _ => {}
        }
    }

    // Compute values actually consumed by live operations (excluding dead Ret.out_* not in sig.out_*)
    let mut live_used: BTreeSet<ValueId> = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.dst.map_or(false, |d| omitted.contains(&d)) {
                continue;
            }
            match &inst.op {
                X86Op::EntryGpr(_) | X86Op::EntryXmm(_) | X86Op::Copy(..)
                | X86Op::CallResultGpr { .. } | X86Op::CallResultXmm { .. } => {}
                X86Op::CallDirect { target_va, in_gprs, in_xmms, .. } => {
                    if let Some(callee) = v2_fast_callees.get(target_va) {
                        let cross_page = !fast_abi::is_same_guest_page_span(
                            caller_page_span,
                            callee.guest_page_span(),
                        );
                        let guard_smc = cross_page
                            && !allow_cross_page_v2_inlining
                            && !callee.is_small_smc_inlineable(cross_page_inline_max_bytes);
                        for &(g, v) in in_gprs {
                            if callee.entry_gprs.contains(&g) || callee.clobbers_state || guard_smc {
                                live_used.insert(v);
                            }
                        }
                        for &(x, v) in in_xmms {
                            if callee.entry_xmms.contains(&x) || callee.clobbers_state || guard_smc {
                                live_used.insert(v);
                            }
                        }
                    } else if inst.dst.map_or(false, |t| inline_memop_toks.contains(&t)) {
                        for &(g, v) in in_gprs {
                            if matches!(g, Gpr::Rcx | Gpr::Rdx | Gpr::R8) {
                                live_used.insert(v);
                            }
                        }
                    } else {
                        for &(_, v) in in_gprs { live_used.insert(v); }
                        for &(_, v) in in_xmms { live_used.insert(v); }
                    }
                }
                X86Op::CallExternal { target, deopt, in_xmms, .. } => {
                    if inst.dst.map_or(false, |t| inline_memop_toks.contains(&t)) {
                        for &(g, v) in &deopt.live_gprs {
                            if matches!(g, Gpr::Rcx | Gpr::Rdx | Gpr::R8) {
                                live_used.insert(v);
                            }
                        }
                    } else {
                        live_used.insert(*target);
                        for &(_, v) in &deopt.live_gprs { live_used.insert(v); }
                        for &(_, v) in in_xmms { live_used.insert(v); }
                    }
                }
                _ => {
                    for u in inst.used_values() { live_used.insert(u); }
                }
            }
        }
        match &b.term {
            Terminator::Ret { out_gprs, out_xmms, .. } => {
                if let Some(sig) = v2_inner_sig {
                    for &(g, v) in out_gprs {
                        if sig.out_gprs.contains(&g) { live_used.insert(v); }
                    }
                    for &(x, v) in out_xmms {
                        if sig.out_xmms.contains(&x) { live_used.insert(v); }
                    }
                }
            }
            Terminator::TailJump { target_rip, out_gprs, out_xmms } => {
                live_used.insert(*target_rip);
                if let (Some(sig), Some(tva)) = (v2_inner_sig, fast_abi::resolve_direct_tail_jump_target(func, *target_rip)) {
                    if let Some(callee) = v2_fast_callees.get(&tva) {
                        for &(g, v) in out_gprs {
                            if callee.entry_gprs.contains(&g)
                                || callee.clobbers_state
                                || (sig.out_gprs.contains(&g) && !callee.out_gprs.contains(&g))
                            {
                                live_used.insert(v);
                            }
                        }
                        for &(x, v) in out_xmms {
                            if callee.entry_xmms.contains(&x)
                                || callee.clobbers_state
                                || (sig.out_xmms.contains(&x) && !callee.out_xmms.contains(&x))
                            {
                                live_used.insert(v);
                            }
                        }
                    }
                }
            }
            other => {
                for u in other.used_values() { live_used.insert(u); }
            }
        }
    }
    // Propagate live_used backwards through Phi, Copy, CallResult
    let mut ch = true;
    while ch {
        ch = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if live_used.contains(&phi.dst) {
                    for &(_, v) in &phi.incoming {
                        if live_used.insert(v) { ch = true; }
                    }
                }
            }
            for inst in &b.insts {
                if let Some(d) = inst.dst {
                    if live_used.contains(&d) {
                        if let X86Op::Copy(_, src) = &inst.op {
                            if live_used.insert(*src) { ch = true; }
                        }
                    }
                }
            }
        }
    }

    // 1. CheckA (omitted_phi_mix) & CheckB (omitted_inst_use)
    if let Some(sig) = v2_inner_sig {
        for b in &func.blocks {
            for phi in &b.phis {
                if !omitted.contains(&phi.dst) && live_used.contains(&phi.dst) {
                    for &(_, v) in &phi.incoming {
                        if v != phi.dst && omitted.contains(&v) {
                            let arms: Vec<String> = phi.incoming.iter().map(|&(pb, iv)| {
                                let is_om = omitted.contains(&iv);
                                format!("bb{}:v{}{}", pb.0, iv.0, if is_om { "(om)" } else { "" })
                            }).collect();
                            violations.push(format!(
                                "omitted_phi_mix: fn={:#x} bb{} phi=v{} has omitted incoming v{} (clobbers_state={}, arms=[{}])",
                                func.entry_rip, b.id.0, phi.dst.0, v.0, sig.clobbers_state, arms.join(",")
                            ));
                        }
                    }
                }
            }
            for inst in &b.insts {
                if inst.dst.map_or(false, |d| omitted.contains(&d)) {
                    continue;
                }
                match &inst.op {
                    X86Op::EntryGpr(_)
                    | X86Op::EntryXmm(_)
                    | X86Op::Copy(..)
                    | X86Op::CallResultGpr { .. }
                    | X86Op::CallResultXmm { .. }
                    | X86Op::CallDirect { .. }
                    | X86Op::CallExternal { .. } => {}
                    X86Op::Store { addr, val, prov, .. } => {
                        if let Some(base) = addr.base {
                            if omitted.contains(&base) {
                                violations.push(format!(
                                    "omitted_inst_use(store_base): fn={:#x} bb{} v{}",
                                    func.entry_rip, b.id.0, base.0
                                ));
                            }
                        }
                        if let Some((idx, _)) = addr.index {
                            if omitted.contains(&idx) {
                                violations.push(format!(
                                    "omitted_inst_use(store_idx): fn={:#x} bb{} v{}",
                                    func.entry_rip, b.id.0, idx.0
                                ));
                            }
                        }
                        // Prologue callee-save store in entry block to GuestStackFrame is allowed
                        // when !sig.clobbers_state (Unknown #130); flag any other omitted store val.
                        let is_prologue_stack_save = !sig.clobbers_state
                            && matches!(prov, MemProvenance::GuestStackFrame { offset: Some(_), .. });
                        if omitted.contains(val) && !is_prologue_stack_save {
                            violations.push(format!(
                                "omitted_inst_use(store_val): fn={:#x} bb{} v{}",
                                func.entry_rip, b.id.0, val.0
                            ));
                        }
                    }
                    _ => {
                        for u in inst.used_values() {
                            if omitted.contains(&u) {
                                violations.push(format!(
                                    "omitted_inst_use({:?}): fn={:#x} bb{} v{}",
                                    std::mem::discriminant(&inst.op), func.entry_rip, b.id.0, u.0
                                ));
                            }
                        }
                    }
                }
            }
            // CheckC (omitted_call_arg) and CheckD (unflushed_entry_xmm)
            for inst in &b.insts {
                match &inst.op {
                    X86Op::CallDirect { target_va, in_gprs, in_xmms, .. } => {
                        if let Some(callee) = v2_fast_callees.get(target_va) {
                            for &g in &callee.entry_gprs {
                                if let Some(&(_, gv)) = in_gprs.iter().find(|&&(ig, _)| ig == g) {
                                    if omitted.contains(&gv) && !sig.entry_gprs.contains(&g) && !has_state_ptr {
                                        violations.push(format!(
                                            "omitted_call_arg_gpr: fn={:#x} -> {:#x} gpr={:?}",
                                            func.entry_rip, target_va, g
                                        ));
                                    }
                                }
                            }
                            for &x in &callee.entry_xmms {
                                let opt_v = in_xmms.iter().find(|&&(ix, _)| ix == x).map(|&(_, v)| v);
                                if opt_v.map_or(true, |v| omitted.contains(&v))
                                    && !sig.entry_xmms.contains(&x)
                                    && !has_state_ptr
                                {
                                    violations.push(format!(
                                        "omitted_call_arg_xmm: fn={:#x} -> {:#x} xmm={:?}",
                                        func.entry_rip, target_va, x
                                    ));
                                }
                            }
                            let cross_page = !fast_abi::is_same_guest_page_span(
                                caller_page_span,
                                callee.guest_page_span(),
                            );
                            let guard_smc = cross_page
                                && !allow_cross_page_v2_inlining
                                && !callee.is_small_smc_inlineable(cross_page_inline_max_bytes);
                            let _ = (guard_smc, inline_memop_toks);
                        }
                    }
                    _ => {}
                }
            }

        }
    }

    // CheckE (call_result_xmm_zero_synth) — applies to BOTH V2FastInner and GuestContext!
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::CallResultXmm { call_id, xmm }) = (inst.dst, &inst.op) {
                if !used_vals.contains(&dst) || omitted.contains(&dst) {
                    continue;
                }
                if let Some(&(target_va, _, in_xmms)) = call_direct_info.get(call_id) {
                    if let Some(callee) = v2_fast_callees.get(&target_va) {
                        if !callee.out_xmms.contains(xmm) && !in_xmms.iter().any(|&(ix, _)| ix == *xmm) {
                            violations.push(format!(
                                "call_result_xmm_zero_synth: fn={:#x} bb{} call={:#x} xmm={:?} mode={}",
                                func.entry_rip,
                                b.id.0,
                                target_va,
                                xmm,
                                if v2_inner_sig.is_some() { "V2FastInner" } else { "GuestContext" }
                            ));
                        }
                    }
                }
            }
        }
    }
    violations
}

/// Pre-scans `func` for which `CallResultGpr`/`CallResultXmm` registers are read
/// from each call token so `V2FastInner` only captures needed outputs before restoring `%state`.
fn compute_call_needed_results(
    func: &X86Function,
) -> (BTreeMap<ValueId, BTreeSet<Gpr>>, BTreeMap<ValueId, BTreeSet<Xmm>>) {
    let mut gprs: BTreeMap<ValueId, BTreeSet<Gpr>> = BTreeMap::new();
    let mut xmms: BTreeMap<ValueId, BTreeSet<Xmm>> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.dst.is_none() {
                continue;
            }
            match &inst.op {
                X86Op::CallResultGpr { call_id, gpr } => {
                    gprs.entry(*call_id).or_default().insert(*gpr);
                }
                X86Op::CallResultXmm { call_id, xmm } => {
                    xmms.entry(*call_id).or_default().insert(*xmm);
                }
                _ => {}
            }
        }
    }
    (gprs, xmms)
}

/// Unknown #149: Tracks `%state` slots saved prior to an `@__c86_ext_call` inside
/// `EmitMode::V2FastInner` so they are restored immediately after capturing call results.
/// Computes the set of `BlockId`s belonging to any natural loop (where a back-edge
/// `u -> h` satisfies `h` dominates `u`). Used by PIC-1 site selection so GCC
/// `-freorder-blocks` cold out-of-line blocks jumping back to an earlier merge
/// block are not misclassified as loops (Checkpoint v51, Bug #3).
fn compute_natural_loop_blocks(func: &X86Function) -> BTreeSet<BlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return BTreeSet::new();
    }
    let mut bb_pos: BTreeMap<BlockId, usize> = BTreeMap::new();
    for (idx, blk) in func.blocks.iter().enumerate() {
        bb_pos.insert(blk.id, idx);
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, blk) in func.blocks.iter().enumerate() {
        for s in blk.term.successors() {
            if let Some(&s_idx) = bb_pos.get(&s) {
                succs[idx].push(s_idx);
                preds[s_idx].push(idx);
            }
        }
    }
    // BFS reachability from entry block 0.
    let mut reachable = vec![false; n];
    let mut q = std::collections::VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    // Iterative bitset dominators over reachable blocks.
    let words = (n + 63) / 64;
    let mut dom: Vec<Vec<u64>> = vec![vec![!0u64; words]; n];
    // Clear trailing bits beyond n in the last word.
    let tail_bits = n % 64;
    let last_mask = if tail_bits == 0 { !0u64 } else { (1u64 << tail_bits) - 1 };
    for d in &mut dom {
        d[words - 1] &= last_mask;
    }
    for w in &mut dom[0] {
        *w = 0;
    }
    dom[0][0] = 1u64;

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if !reachable[b] {
                continue;
            }
            let mut new_d = vec![!0u64; words];
            new_d[words - 1] &= last_mask;
            let mut any_pred = false;
            for &p in &preds[b] {
                if !reachable[p] {
                    continue;
                }
                any_pred = true;
                for w in 0..words {
                    new_d[w] &= dom[p][w];
                }
            }
            if !any_pred {
                continue;
            }
            new_d[b / 64] |= 1u64 << (b % 64);
            if new_d != dom[b] {
                dom[b] = new_d;
                changed = true;
            }
        }
    }

    let mut loop_blocks = BTreeSet::new();
    for u in 0..n {
        if !reachable[u] {
            continue;
        }
        for &h in &succs[u] {
            // Edge u -> h is a natural back-edge iff h dominates u.
            if (dom[u][h / 64] & (1u64 << (h % 64))) != 0 {
                let mut visited = vec![false; n];
                visited[h] = true;
                loop_blocks.insert(func.blocks[h].id);
                if !visited[u] {
                    visited[u] = true;
                    loop_blocks.insert(func.blocks[u].id);
                    let mut work = vec![u];
                    while let Some(cur) = work.pop() {
                        for &p in &preds[cur] {
                            if reachable[p] && !visited[p] {
                                visited[p] = true;
                                loop_blocks.insert(func.blocks[p].id);
                                work.push(p);
                            }
                        }
                    }
                }
            }
        }
    }
    loop_blocks
}

#[derive(Debug, Default)]
struct SavedV2StateSlots {
    gprs: Vec<(Gpr, String)>,
    xmms: Vec<(Xmm, String)>,
}

impl SavedV2StateSlots {
    fn is_empty(&self) -> bool {
        self.gprs.is_empty() && self.xmms.is_empty()
    }

    fn save_gpr_slot(&mut self, em: &mut Emitter, g: Gpr) {
        if self.gprs.iter().any(|(existing, _)| *existing == g) {
            return;
        }
        let p = em.next_tmp();
        let old = em.next_tmp();
        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
        let _ = writeln!(em.ir, "  {old} = load i64, ptr {p}, align 8");
        self.gprs.push((g, old));
    }

    fn save_xmm_slot(&mut self, em: &mut Emitter, x: Xmm) {
        if self.xmms.iter().any(|(existing, _)| *existing == x) {
            return;
        }
        let p = em.next_tmp();
        let old = em.next_tmp();
        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
        let _ = writeln!(em.ir, "  {old} = load <2 x i64>, ptr {p}, align 16");
        self.xmms.push((x, old));
    }

    /// Saves ALL Win64 volatile slots that an external callee could clobber, even
    /// when a slot is in `sig.out_*`, so multi-call `V2FastInner` functions never let
    /// Call #1 clobber an omitted passthrough register in `%state` before Call #2 reads it.
    fn save_all_volatiles(&mut self, em: &mut Emitter) {
        for g in WIN64_VOLATILE_GPRS {
            self.save_gpr_slot(em, g);
        }
        for idx in 0..6u8 {
            self.save_xmm_slot(em, Xmm(idx));
        }
    }

    fn emit_restore_into(&self, out: &mut String, em: &mut Emitter) {
        for &(g, ref old) in &self.gprs {
            let p = em.next_tmp();
            let _ = writeln!(out, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
            let _ = writeln!(out, "  store i64 {old}, ptr {p}, align 8");
        }
        for &(x, ref old) in &self.xmms {
            let p = em.next_tmp();
            let _ = writeln!(out, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
            let _ = writeln!(out, "  store <2 x i64> {old}, ptr {p}, align 16");
        }
    }

    fn emit_restore(&self, em: &mut Emitter) {
        let mut buf = String::new();
        self.emit_restore_into(&mut buf, em);
        em.ir.push_str(&buf);
    }
}

struct Emitter {
    ir: String,
    tmp_idx: u32,
    val_widths: BTreeMap<ValueId, Width>,
    flag_origins: BTreeMap<FlagTokenId, FlagOrigin>,
    needed_intrinsics: BTreeSet<String>,
    needs_deopt_decl: bool,
    call_sources: BTreeMap<ValueId, CallResultSource>,
    /// When `Some(base)`, `%rip_anchor = asm("", "=r,0")(%image_slide + base)`
    /// is hoisted once in `bb0` so RIP-relative addresses and call return
    /// addresses use small deltas instead of repeating 33-bit PE VAs (Unknown #127).
    rip_anchor_base: Option<u64>,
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
            call_sources: BTreeMap::new(),
            rip_anchor_base: None,
        }
    }

    /// Unknown #146: Emits ARMv8.4-A `FEAT_LSE2 + FEAT_LRCPC2` unaligned-safe `ldapur`/`ldapurh`
    /// via inline asm (avoiding LLVM `align 4/8` UB and `__atomic_load` libcalls), folding
    /// `[-256, 255]` displacements directly into the instruction.
    fn emit_unaligned_ldapur(&mut self, ty: MemType, addr: &AddrExpr, dst_name: &str) {
        if ty == MemType::V128 {
            // Checkpoint v39 (Unknown #146): Unaligned 16-byte SIMD TSO load on FEAT_LSE2 +
            // FEAT_LRCPC2 lowers to two 8-byte `ldapur` instructions (zero `dmb ishld`).
            let lo = self.next_tmp();
            let hi = self.next_tmp();
            let v0 = self.next_tmp();
            if let (Some(base), None, false, false) = (addr.base, addr.index, addr.rip_rel, addr.seg_gs) {
                if (-256..=247).contains(&addr.disp) {
                    let bv = val_name(base);
                    if addr.disp == 0 {
                        let _ = writeln!(self.ir, "  {lo} = call i64 asm sideeffect \"ldapur $0, [$1]\", \"=r,r,~{{memory}}\"(i64 {bv})");
                    } else {
                        let _ = writeln!(self.ir, "  {lo} = call i64 asm sideeffect \"ldapur $0, [$1, #{}]\", \"=r,r,~{{memory}}\"(i64 {bv})", addr.disp);
                    }
                    let d2 = addr.disp + 8;
                    if d2 == 0 {
                        let _ = writeln!(self.ir, "  {hi} = call i64 asm sideeffect \"ldapur $0, [$1]\", \"=r,r,~{{memory}}\"(i64 {bv})");
                    } else {
                        let _ = writeln!(self.ir, "  {hi} = call i64 asm sideeffect \"ldapur $0, [$1, #{}]\", \"=r,r,~{{memory}}\"(i64 {bv})", d2);
                    }
                    let _ = writeln!(self.ir, "  {v0} = insertelement <2 x i64> poison, i64 {lo}, i32 0");
                    let _ = writeln!(self.ir, "  {dst_name} = insertelement <2 x i64> {v0}, i64 {hi}, i32 1");
                    return;
                }
            }
            let ptr = self.emit_addr(addr);
            let _ = writeln!(self.ir, "  {lo} = call i64 asm sideeffect \"ldapur $0, [$1]\", \"=r,r,~{{memory}}\"(ptr {ptr})");
            let _ = writeln!(self.ir, "  {hi} = call i64 asm sideeffect \"ldapur $0, [$1, #8]\", \"=r,r,~{{memory}}\"(ptr {ptr})");
            let _ = writeln!(self.ir, "  {v0} = insertelement <2 x i64> poison, i64 {lo}, i32 0");
            let _ = writeln!(self.ir, "  {dst_name} = insertelement <2 x i64> {v0}, i64 {hi}, i32 1");
            return;
        }
        let (mnemonic, reg_fmt, ity, is_fp) = match ty {
            MemType::I16 => ("ldapurh", "${0:w}", "i16", false),
            MemType::I32 => ("ldapur", "${0:w}", "i32", false),
            MemType::I64 => ("ldapur", "$0", "i64", false),
            MemType::F32 => ("ldapur", "${0:w}", "i32", true),
            MemType::F64 => ("ldapur", "$0", "i64", true),
            _ => unreachable!("emit_unaligned_ldapur called for unsupported type {:?}", ty),
        };
        let raw_dst = if is_fp { self.next_tmp() } else { dst_name.to_string() };
        if let (Some(base), None, false, false) = (addr.base, addr.index, addr.rip_rel, addr.seg_gs) {
            if (-256..=255).contains(&addr.disp) {
                let bv = val_name(base);
                if addr.disp == 0 {
                    let _ = writeln!(
                        self.ir,
                        "  {raw_dst} = call {ity} asm sideeffect \"{mnemonic} {reg_fmt}, [$1]\", \"=r,r,~{{memory}}\"(i64 {bv})"
                    );
                } else {
                    let _ = writeln!(
                        self.ir,
                        "  {raw_dst} = call {ity} asm sideeffect \"{mnemonic} {reg_fmt}, [$1, #{}]\", \"=r,r,~{{memory}}\"(i64 {bv})",
                        addr.disp
                    );
                }
            } else {
                let ptr = self.emit_addr(addr);
                let _ = writeln!(
                    self.ir,
                    "  {raw_dst} = call {ity} asm sideeffect \"{mnemonic} {reg_fmt}, [$1]\", \"=r,r,~{{memory}}\"(ptr {ptr})"
                );
            }
        } else {
            let ptr = self.emit_addr(addr);
            let _ = writeln!(
                self.ir,
                "  {raw_dst} = call {ity} asm sideeffect \"{mnemonic} {reg_fmt}, [$1]\", \"=r,r,~{{memory}}\"(ptr {ptr})"
            );
        }
        if is_fp {
            let fty = if ty == MemType::F32 { "float" } else { "double" };
            let _ = writeln!(self.ir, "  {dst_name} = bitcast {ity} {raw_dst} to {fty}");
        }
    }

    /// Unknown #146: Emits ARMv8.4-A `FEAT_LSE2 + FEAT_LRCPC2` unaligned-safe `stlur`/`stlurh`
    /// via inline asm, folding `[-256, 255]` displacements directly into the instruction.
    fn emit_unaligned_stlur(&mut self, ty: MemType, addr: &AddrExpr, val_str: &str) {
        if ty == MemType::V128 {
            // Checkpoint v39 (Unknown #146): Unaligned 16-byte SIMD TSO store on FEAT_LSE2 +
            // FEAT_LRCPC2 lowers to two 8-byte `stlur` instructions (zero `dmb ish`).
            let lo = self.next_tmp();
            let hi = self.next_tmp();
            let _ = writeln!(self.ir, "  {lo} = extractelement <2 x i64> {val_str}, i32 0");
            let _ = writeln!(self.ir, "  {hi} = extractelement <2 x i64> {val_str}, i32 1");
            if let (Some(base), None, false, false) = (addr.base, addr.index, addr.rip_rel, addr.seg_gs) {
                if (-256..=247).contains(&addr.disp) {
                    let bv = val_name(base);
                    if addr.disp == 0 {
                        let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1]\", \"r,r,~{{memory}}\"(i64 {lo}, i64 {bv})");
                    } else {
                        let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1, #{}]\", \"r,r,~{{memory}}\"(i64 {lo}, i64 {bv})", addr.disp);
                    }
                    let d2 = addr.disp + 8;
                    if d2 == 0 {
                        let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1]\", \"r,r,~{{memory}}\"(i64 {hi}, i64 {bv})");
                    } else {
                        let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1, #{}]\", \"r,r,~{{memory}}\"(i64 {hi}, i64 {bv})", d2);
                    }
                    return;
                }
            }
            let ptr = self.emit_addr(addr);
            let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1]\", \"r,r,~{{memory}}\"(i64 {lo}, ptr {ptr})");
            let _ = writeln!(self.ir, "  call void asm sideeffect \"stlur $0, [$1, #8]\", \"r,r,~{{memory}}\"(i64 {hi}, ptr {ptr})");
            return;
        }
        let (mnemonic, reg_fmt, ity, is_fp) = match ty {
            MemType::I16 => ("stlurh", "${0:w}", "i16", false),
            MemType::I32 => ("stlur", "${0:w}", "i32", false),
            MemType::I64 => ("stlur", "$0", "i64", false),
            MemType::F32 => ("stlur", "${0:w}", "i32", true),
            MemType::F64 => ("stlur", "$0", "i64", true),
            _ => unreachable!("emit_unaligned_stlur called for unsupported type {:?}", ty),
        };
        let raw_val = if is_fp {
            let tmp = self.next_tmp();
            let fty = if ty == MemType::F32 { "float" } else { "double" };
            let _ = writeln!(self.ir, "  {tmp} = bitcast {fty} {val_str} to {ity}");
            tmp
        } else {
            val_str.to_string()
        };
        if let (Some(base), None, false, false) = (addr.base, addr.index, addr.rip_rel, addr.seg_gs) {
            if (-256..=255).contains(&addr.disp) {
                let bv = val_name(base);
                if addr.disp == 0 {
                    let _ = writeln!(
                        self.ir,
                        "  call void asm sideeffect \"{mnemonic} {reg_fmt}, [$1]\", \"r,r,~{{memory}}\"({ity} {raw_val}, i64 {bv})"
                    );
                } else {
                    let _ = writeln!(
                        self.ir,
                        "  call void asm sideeffect \"{mnemonic} {reg_fmt}, [$1, #{}]\", \"r,r,~{{memory}}\"({ity} {raw_val}, i64 {bv})",
                        addr.disp
                    );
                }
                return;
            }
        }
        let ptr = self.emit_addr(addr);
        let _ = writeln!(
            self.ir,
            "  call void asm sideeffect \"{mnemonic} {reg_fmt}, [$1]\", \"r,r,~{{memory}}\"({ity} {raw_val}, ptr {ptr})"
        );
    }

    fn emit_rip_va(&mut self, va: u64) -> String {
        if let Some(anchor_base) = self.rip_anchor_base {
            let delta = (va as i64).wrapping_sub(anchor_base as i64);
            if delta == 0 {
                return "%rip_anchor".to_string();
            }
            let t = self.next_tmp();
            let _ = writeln!(self.ir, "  {t} = add i64 %rip_anchor, {delta}");
            t
        } else {
            let t = self.next_tmp();
            let _ = writeln!(self.ir, "  {t} = add i64 %image_slide, {}", va as i64);
            t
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

        let mut effective_disp = addr.disp;
        if addr.seg_gs {
            cur = Some("%gs_base".to_string());
        } else if addr.rip_rel {
            if let Some(anchor_base) = self.rip_anchor_base {
                cur = Some("%rip_anchor".to_string());
                effective_disp = addr.disp.wrapping_sub(anchor_base as i64);
            } else {
                cur = Some("%image_slide".to_string());
            }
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

        let int_addr = match (cur, effective_disp) {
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
    V2FastInner { sig: &'a V2FastCallee },
}

/// Emits a self-contained LLVM 21 IR module for a verified `X86Function`.
pub fn emit_function_ir(func: &X86Function, opts: &EmitOptions) -> Result<String, EmitError> {
    let empty = BTreeMap::new();
    emit_ir_impl(func, opts, EmitMode::StandaloneSsa, &empty).map(|(ir, _, _)| ir)
}

/// Emits a `GuestContext`-ABI ARM64EC function (`define dso_local void @"#{sym_name}"(ptr %state) uwtable`)
/// ready to be linked into a `cross86-aot` `.aot.dll` shard.
pub fn emit_guest_context_function_ir(
    func: &X86Function,
    sym_name: &str,
    opts: &EmitOptions,
    omit_header: bool,
) -> Result<(String, BTreeSet<String>, bool), EmitError> {
    let empty = BTreeMap::new();
    emit_guest_context_function_ir_with_callees(func, sym_name, opts, omit_header, &empty)
}

/// Emits a `GuestContext`-ABI ARM64EC function (and optional `internal fastcc` inner body
/// for intra-module v2->v2 calls) ready to be linked into a `cross86-aot` `.aot.dll` shard.
pub fn emit_guest_context_function_ir_with_callees(
    func: &X86Function,
    sym_name: &str,
    opts: &EmitOptions,
    omit_header: bool,
    v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
) -> Result<(String, BTreeSet<String>, bool), EmitError> {
    // Phase 5 (Tier 7): `_st` dual-versioned bodies (`single_thread_guarded == true`)
    // always emit directly as `GuestContext` (`#..._st`) and never redefine the `_tso`
    // function's `V2FastInner` (`#..._v2`) symbol.
    if let Some(self_sig) = (!opts.single_thread_guarded).then(|| v2_fast_callees.get(&func.entry_rip)).flatten() {
        let (inner_ir, intrinsics, needs_deopt) =
            emit_ir_impl(func, opts, EmitMode::V2FastInner { sig: self_sig }, v2_fast_callees)?;
        let mut full = String::with_capacity(inner_ir.len() + 1024);
        if !omit_header {
            let _ = writeln!(full, "target triple = \"{}\"\n", opts.triple);
        }
        full.push_str(&inner_ir);
        let wrap_pgo = if opts.pgo_hint == PgoFnHint::Cold { " cold optsize" } else { "" };
        let _ = writeln!(full, "define dso_local void @\"#{sym_name}\"(ptr %state) uwtable{wrap_pgo} {{");
        let _ = writeln!(full, "entry:");
        let mut call_args: Vec<String> = Vec::new();
        if self_sig.needs_state {
            call_args.push("ptr %state".to_string());
        }
        for (i, &g) in self_sig.entry_gprs.iter().enumerate() {
            let slot = g as u8;
            let _ = writeln!(full, "  %p_ig{i} = getelementptr inbounds i64, ptr %state, i64 {slot}");
            let _ = writeln!(full, "  %ig{i} = load i64, ptr %p_ig{i}, align 8");
            call_args.push(format!("i64 %ig{i}"));
        }
        for (i, &x) in self_sig.entry_xmms.iter().enumerate() {
            let slot = 12 + (x.0 as usize);
            let _ = writeln!(full, "  %p_ix{i} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
            let _ = writeln!(full, "  %ix{i} = load <2 x i64>, ptr %p_ix{i}, align 16");
            call_args.push(format!("<2 x i64> %ix{i}"));
        }
        let ret_ty = self_sig.ret_ty();
        let total_outs = self_sig.out_gprs.len() + self_sig.out_xmms.len();
        if total_outs == 0 {
            let _ = writeln!(full, "  call fastcc void @\"{}\"({})", self_sig.ir_sym(opts.external_v2_fast_abi), call_args.join(", "));
        } else {
            let _ = writeln!(full, "  %res = call fastcc {ret_ty} @\"{}\"({})", self_sig.ir_sym(opts.external_v2_fast_abi), call_args.join(", "));
        }
        let mut rsp_out_var: Option<String> = None;
        for (i, &g) in self_sig.out_gprs.iter().enumerate() {
            let v = if total_outs == 1 {
                "%res".to_string()
            } else {
                let vn = format!("%og{i}");
                let _ = writeln!(full, "  {vn} = extractvalue {ret_ty} %res, {i}");
                vn
            };
            if g == Gpr::Rsp {
                rsp_out_var = Some(v.clone());
            }
            let slot = g as u8;
            let _ = writeln!(full, "  %p_og{i} = getelementptr inbounds i64, ptr %state, i64 {slot}");
            let _ = writeln!(full, "  store i64 {v}, ptr %p_og{i}, align 8");
        }
        for (j, &x) in self_sig.out_xmms.iter().enumerate() {
            let idx = self_sig.out_gprs.len() + j;
            let v = if total_outs == 1 {
                "%res".to_string()
            } else {
                let vn = format!("%ox{j}");
                let _ = writeln!(full, "  {vn} = extractvalue {ret_ty} %res, {idx}");
                vn
            };
            let slot = 12 + (x.0 as usize);
            let _ = writeln!(full, "  %p_ox{j} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
            let _ = writeln!(full, "  store <2 x i64> {v}, ptr %p_ox{j}, align 16");
        }
        let rsp_v = if let Some(rv) = rsp_out_var {
            rv
        } else {
            let _ = writeln!(full, "  %p_rsp_f = getelementptr inbounds i64, ptr %state, i64 4");
            let _ = writeln!(full, "  %rsp_f = load i64, ptr %p_rsp_f, align 8");
            "%rsp_f".to_string()
        };
        let _ = writeln!(full, "  %ra_addr = sub i64 {rsp_v}, 8");
        let _ = writeln!(full, "  %ra_ptr = inttoptr i64 %ra_addr to ptr");
        let _ = writeln!(full, "  %ra_val = load i64, ptr %ra_ptr, align 8");
        let _ = writeln!(full, "  %p_rip = getelementptr inbounds i64, ptr %state, i64 20");
        let _ = writeln!(full, "  store i64 %ra_val, ptr %p_rip, align 8");
        let _ = writeln!(full, "  ret void");
        let _ = writeln!(full, "}}\n");
        if !omit_header {
            for decl in &intrinsics {
                let _ = writeln!(full, "{decl}");
            }
            let _ = writeln!(full, "!95 = !{{!\"llvm.loop.unroll.disable\"}}\n!96 = distinct !{{!96, !95}}\n!98 = !{{!\"branch_weights\", i32 100000, i32 1}}\n!99 = !{{}}");
        }
        Ok((full, intrinsics, needs_deopt))
    } else {
        emit_ir_impl(
            func,
            opts,
            EmitMode::GuestContext { sym_name, omit_header },
            v2_fast_callees,
        )
    }
}

/// Unknown #137: Builds a deduplicated `cold noinline` slow-path tail thunk for cross-page
/// `_v2fast` calls when `smc_epoch != 0`. Keyed ONLY by `(out_gprs, out_xmms)` (~5-10 unique
/// shapes across an entire binary!) so every callsite shares the exact same `cold noinline`
/// return-address push + `@__c86_ext_call` + output-reload epilogue without exploding thunk
/// count across `in_gpr` subsets, while still marking the caller's `smc_slow` block cold for
/// LLVM `BranchProbabilityInfo` and register allocation.
fn build_smc_slow_thunk_ir(
    out_gprs: &[Gpr],
    out_xmms: &[Xmm],
    rty: &str,
) -> (String, String) {
    let mut sig = String::from("og");
    for &g in out_gprs {
        let _ = write!(sig, "_{}", g as u8);
    }
    sig.push_str("_ox");
    for &x in out_xmms {
        let _ = write!(sig, "_{}", x.0);
    }
    let sym = format!("@__c86_v2_smc_slow_{sig}");

    let mut ir = String::new();
    let _ = writeln!(
        ir,
        "define internal fastcc {rty} {sym}(ptr %state, i64 %tgt, i64 %ra, i64 %rsp_call) cold noinline uwtable \"no-builtins\" {{"
    );
    let _ = writeln!(ir, "entry:");
    let _ = writeln!(ir, "  %ra_p = inttoptr i64 %rsp_call to ptr");
    let _ = writeln!(ir, "  store i64 %ra, ptr %ra_p, align 8");
    let _ = writeln!(ir, "  %p_rsp = getelementptr inbounds i64, ptr %state, i64 {}", Gpr::Rsp as u8);
    let _ = writeln!(ir, "  store i64 %rsp_call, ptr %p_rsp, align 8");
    let _ = writeln!(ir, "  call void @__c86_ext_call(i64 %tgt, ptr %state)");
    let n_outs = out_gprs.len() + out_xmms.len();
    if n_outs == 0 {
        let _ = writeln!(ir, "  ret void");
    } else if n_outs == 1 {
        if let Some(&og) = out_gprs.first() {
            let _ = writeln!(ir, "  %po0 = getelementptr inbounds i64, ptr %state, i64 {}", og as u8);
            let _ = writeln!(ir, "  %rv = load i64, ptr %po0, align 8");
            let _ = writeln!(ir, "  ret i64 %rv");
        } else if let Some(&ox) = out_xmms.first() {
            let _ = writeln!(ir, "  %po0 = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + ox.0 as usize);
            let _ = writeln!(ir, "  %rv = load <2 x i64>, ptr %po0, align 16");
            let _ = writeln!(ir, "  ret <2 x i64> %rv");
        }
    } else {
        let mut acc = "undef".to_string();
        let mut fidx = 0usize;
        for &og in out_gprs {
            let _ = writeln!(ir, "  %po{fidx} = getelementptr inbounds i64, ptr %state, i64 {}", og as u8);
            let _ = writeln!(ir, "  %vo{fidx} = load i64, ptr %po{fidx}, align 8");
            let next_acc = format!("%acc{fidx}");
            let _ = writeln!(ir, "  {next_acc} = insertvalue {rty} {acc}, i64 %vo{fidx}, {fidx}");
            acc = next_acc;
            fidx += 1;
        }
        for &ox in out_xmms {
            let _ = writeln!(ir, "  %po{fidx} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + ox.0 as usize);
            let _ = writeln!(ir, "  %vo{fidx} = load <2 x i64>, ptr %po{fidx}, align 16");
            let next_acc = format!("%acc{fidx}");
            let _ = writeln!(ir, "  {next_acc} = insertvalue {rty} {acc}, <2 x i64> %vo{fidx}, {fidx}");
            acc = next_acc;
            fidx += 1;
        }
        let _ = writeln!(ir, "  ret {rty} {acc}");
    }
    let _ = writeln!(ir, "}}");
    (sym, ir)
}


/// Phase A3: Identify natural loop backedges `(latch_bb, header_bb)` whose loop body
/// contains `>= 4` TSO barriers (non-relaxed loads/stores, fences, or atomics).
/// Attaching `!llvm.loop !96` (`llvm.loop.unroll.count = 2`) prevents LLVM `-O2` from
/// 8x-unrolling barrier-heavy hash-table fill loops (e.g. `ZSTD_fillHashTable` `0x3be10`)
/// into massive barrier walls.
fn compute_barrier_capped_backedges(
    func: &X86Function,
) -> BTreeSet<(BlockId, BlockId)> {
    let mut capped = BTreeSet::new();
    let mut bb_idx: BTreeMap<BlockId, usize> = BTreeMap::new();
    for (i, b) in func.blocks.iter().enumerate() {
        bb_idx.insert(b.id, i);
    }
    let n = func.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut backedges: Vec<(usize, usize)> = Vec::new();
    for (i, b) in func.blocks.iter().enumerate() {
        for s_id in b.term.successors() {
            if let Some(&j) = bb_idx.get(&s_id) {
                preds[j].push(i);
                if j <= i {
                    backedges.push((i, j));
                }
            }
        }
    }
    if backedges.is_empty() {
        return capped;
    }
    let bb_barriers: Vec<usize> = func
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter(|inst| match &inst.op {
                    X86Op::Load { order, .. }
                    | X86Op::Store { order, .. }
                    | X86Op::LoadScalarFp { order, .. }
                    | X86Op::StoreScalarFp { order, .. } => *order != MemOrder::Relaxed,
                    X86Op::Fence(_)
                    | X86Op::AtomicCmpxchg { .. }
                    | X86Op::AtomicXadd { .. }
                    | X86Op::AtomicXchg { .. } => true,
                    _ => false,
                })
                .count()
        })
        .collect();
    for (latch, hdr) in backedges {
        let mut in_loop = vec![false; n];
        in_loop[hdr] = true;
        let mut stack = Vec::new();
        if !in_loop[latch] {
            in_loop[latch] = true;
            stack.push(latch);
        }
        while let Some(u) = stack.pop() {
            for &p_idx in &preds[u] {
                if !in_loop[p_idx] {
                    in_loop[p_idx] = true;
                    stack.push(p_idx);
                }
            }
        }
        let total_barriers: usize = in_loop
            .iter()
            .enumerate()
            .filter(|&(_, &m)| m)
            .map(|(idx, _)| bb_barriers[idx])
            .sum();
        if total_barriers >= 4 {
            capped.insert((func.blocks[latch].id, func.blocks[hdr].id));
        }
    }
    capped
}

/// Checkpoint v50 (P1.2): Emits either a per-callsite 1-entry write-once monomorphic
/// inline cache (PIC-1) or a plain `@__c86_ext_call(target, %state)` for a non-EH `CallExternal`.
///
/// Safety invariants:
/// - Populated exclusively by `@__c86_pic1_miss` copying an existing `@c86_ic_cache` entry,
///   which the runtime already filters to `!has_deopt` AOT targets (Unknown #165).
/// - Checked against `smc_epoch` low-32 == 0 on every hit (Unknown #133C).
/// - Lock-free write-once CAS on slot[3] prevents torn reads under multithreaded polymorphism.
#[allow(clippy::too_many_arguments)]
fn emit_call_external_dispatch(
    em: &mut Emitter,
    fn_entry_rip: u64,
    bb_id: BlockId,
    local_split_idx: &mut usize,
    use_pic1: bool,
    tgt_ext: &str,
    ra_v: &str,
    rsp_pre_v: &str,
    rsp_call: &str,
) {
    if use_pic1 {
        *local_split_idx += 1;
        let split = *local_split_idx;
        let tag = format!("{}_{split}", bb_id.0);
        let cont_lbl = format!("{}_s_{split}", bb_name(bb_id));
        let pic_sym = format!("__c86_pic1_{fn_entry_rip:x}_{}_{split}", bb_id.0);
        em.needed_intrinsics.insert(format!(
            "@\"{pic_sym}\" = internal global [4 x i64] zeroinitializer, align 32"
        ));
        em.needed_intrinsics.insert(
            "declare void @__c86_pic1_miss(i64, ptr, ptr)".to_string(),
        );
        let cached = em.next_tmp();
        let rip_eq = em.next_tmp();
        let try_hit = em.next_tmp();
        let _ = writeln!(em.ir, "  {cached} = load atomic i64, ptr @\"{pic_sym}\" acquire, align 8");
        let _ = writeln!(em.ir, "  {rip_eq} = icmp eq i64 {cached}, {tgt_ext}");
        let _ = writeln!(em.ir, "  {try_hit} = and i1 %smc_has, {rip_eq}");
        let _ = writeln!(em.ir, "  br i1 {try_hit}, label %pic_chk_{tag}, label %pic_miss_{tag}, !prof !98");

        let _ = writeln!(em.ir, "pic_chk_{tag}:");
        let smcp = em.next_tmp();
        let ep = em.next_tmp();
        let eplo = em.next_tmp();
        let epok = em.next_tmp();
        let _ = writeln!(em.ir, "  {smcp} = inttoptr i64 %smc_ptr_i to ptr");
        let _ = writeln!(em.ir, "  {ep} = load atomic i64, ptr {smcp} monotonic, align 8");
        let _ = writeln!(em.ir, "  {eplo} = trunc i64 {ep} to i32");
        let _ = writeln!(em.ir, "  {epok} = icmp eq i32 {eplo}, 0");
        let _ = writeln!(em.ir, "  br i1 {epok}, label %pic_hit_{tag}, label %pic_miss_{tag}, !prof !98");

        let _ = writeln!(em.ir, "pic_hit_{tag}:");
        let nextp = em.next_tmp();
        let saved_next = em.next_tmp();
        let tp = em.next_tmp();
        let bp = em.next_tmp();
        let ti = em.next_tmp();
        let bi = em.next_tmp();
        let is_sh = em.next_tmp();
        let _ = writeln!(em.ir, "  {nextp} = getelementptr inbounds i8, ptr %state, i64 160");
        let _ = writeln!(em.ir, "  {saved_next} = load i64, ptr {nextp}, align 8");
        let _ = writeln!(em.ir, "  {tp} = getelementptr inbounds [4 x i64], ptr @\"{pic_sym}\", i64 0, i64 1");
        let _ = writeln!(em.ir, "  {bp} = getelementptr inbounds [4 x i64], ptr @\"{pic_sym}\", i64 0, i64 2");
        let _ = writeln!(em.ir, "  {ti} = load i64, ptr {tp}, align 8");
        let _ = writeln!(em.ir, "  {bi} = load i64, ptr {bp}, align 8");
        let _ = writeln!(em.ir, "  {is_sh} = icmp ne i64 {bi}, 0");
        let _ = writeln!(em.ir, "  br i1 {is_sh}, label %pic_sh_{tag}, label %pic_v1_{tag}");

        let _ = writeln!(em.ir, "pic_sh_{tag}:");
        let tfn = em.next_tmp();
        let bptr = em.next_tmp();
        let _ = writeln!(em.ir, "  store i64 {ra_v}, ptr {nextp}, align 8");
        let _ = writeln!(em.ir, "  {tfn} = inttoptr i64 {ti} to ptr");
        let _ = writeln!(em.ir, "  {bptr} = inttoptr i64 {bi} to ptr");
        let _ = writeln!(em.ir, "  call void {tfn}(ptr %state, ptr {bptr})");
        let _ = writeln!(em.ir, "  br label %pic_post_{tag}");

        let _ = writeln!(em.ir, "pic_v1_{tag}:");
        let v1fn = em.next_tmp();
        let _ = writeln!(em.ir, "  store i64 0, ptr {nextp}, align 8");
        let _ = writeln!(em.ir, "  {v1fn} = inttoptr i64 {ti} to ptr");
        let _ = writeln!(em.ir, "  call void {v1fn}(ptr %state)");
        let _ = writeln!(em.ir, "  br label %pic_post_{tag}");

        let _ = writeln!(em.ir, "pic_post_{tag}:");
        let pnext = em.next_tmp();
        let rspp = em.next_tmp();
        let prsp = em.next_tmp();
        let ok1 = em.next_tmp();
        let ok2 = em.next_tmp();
        let ok = em.next_tmp();
        let _ = writeln!(em.ir, "  {pnext} = load i64, ptr {nextp}, align 8");
        let _ = writeln!(em.ir, "  {rspp} = getelementptr inbounds i8, ptr %state, i64 32");
        let _ = writeln!(em.ir, "  {prsp} = load i64, ptr {rspp}, align 8");
        let _ = writeln!(em.ir, "  {ok1} = icmp eq i64 {pnext}, {ra_v}");
        let _ = writeln!(em.ir, "  {ok2} = icmp eq i64 {prsp}, {rsp_pre_v}");
        let _ = writeln!(em.ir, "  {ok} = and i1 {ok1}, {ok2}");
        let _ = writeln!(em.ir, "  store i64 {saved_next}, ptr {nextp}, align 8");
        let _ = writeln!(em.ir, "  br i1 {ok}, label %{cont_lbl}, label %pic_tail_{tag}, !prof !98");

        let _ = writeln!(em.ir, "pic_tail_{tag}:");
        let same_rsp = em.next_tmp();
        let u1 = em.next_tmp();
        let sr = em.next_tmp();
        let u2 = em.next_tmp();
        let uo = em.next_tmp();
        let res = em.next_tmp();
        let _ = writeln!(em.ir, "  {same_rsp} = icmp eq i64 {prsp}, {rsp_call}");
        let _ = writeln!(em.ir, "  {u1} = icmp eq i64 {pnext}, 0");
        let _ = writeln!(em.ir, "  {sr} = icmp eq i64 {pnext}, {tgt_ext}");
        let _ = writeln!(em.ir, "  {u2} = and i1 {sr}, {same_rsp}");
        let _ = writeln!(em.ir, "  {uo} = or i1 {u1}, {u2}");
        let _ = writeln!(em.ir, "  {res} = select i1 {uo}, i64 {tgt_ext}, i64 {pnext}");
        let _ = writeln!(em.ir, "  call void @__c86_ext_call(i64 {res}, ptr %state)");
        let _ = writeln!(em.ir, "  br label %{cont_lbl}");

        let _ = writeln!(em.ir, "pic_miss_{tag}:");
        let _ = writeln!(em.ir, "  call void @__c86_pic1_miss(i64 {tgt_ext}, ptr %state, ptr @\"{pic_sym}\")");
        let _ = writeln!(em.ir, "  br label %{cont_lbl}");

        let _ = writeln!(em.ir, "{cont_lbl}:");
    } else {
        let _ = writeln!(em.ir, "  call void @__c86_ext_call(i64 {tgt_ext}, ptr %state)");
    }
}

fn emit_ir_impl(
    func: &X86Function,
    opts: &EmitOptions,
    mode: EmitMode<'_>,
    v2_fast_callees: &BTreeMap<u64, V2FastCallee>,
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
                            FlagOrigin::Sub {
                                width: *width,
                                lhs: *lhs,
                                rhs: *rhs,
                            },
                        );
                    }
                    X86Op::EntryFlags => {
                        em.flag_origins.insert(
                            fdef,
                            FlagOrigin::MaterializedRflags {
                                var: format!("%entry_rflags_{}", fdef.0),
                                defined_mask: 0x1F,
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
                    X86Op::AtomicCmpxchg { width, expected, .. } => {
                        if let Some(res) = inst.dst {
                            em.flag_origins.insert(
                                fdef,
                                FlagOrigin::Sub {
                                    width: *width,
                                    lhs: *expected,
                                    rhs: res,
                                },
                            );
                        }
                    }
                    X86Op::AtomicXadd { width, delta, .. } => {
                        if let Some(old) = inst.dst {
                            em.flag_origins.insert(
                                fdef,
                                FlagOrigin::Xadd {
                                    width: *width,
                                    old,
                                    delta: *delta,
                                },
                            );
                        }
                    }
                    X86Op::Alu { kind, width, lhs, rhs, carry_in, .. } => {
                        if let Some(res) = inst.dst {
                            let origin = match kind {
                                AluKind::Add => FlagOrigin::Add {
                                    width: *width,
                                    lhs: *lhs,
                                    rhs: rhs.unwrap_or(*lhs),
                                    res,
                                },
                                AluKind::Sub => FlagOrigin::Sub {
                                    width: *width,
                                    lhs: *lhs,
                                    rhs: rhs.unwrap_or(*lhs),
                                },
                                AluKind::Neg => FlagOrigin::Neg {
                                    width: *width,
                                    src: *lhs,
                                    res,
                                },
                                AluKind::And | AluKind::Or | AluKind::Xor => FlagOrigin::Logic {
                                    width: *width,
                                    res,
                                },
                                AluKind::Inc => FlagOrigin::IncDec {
                                    width: *width,
                                    is_inc: true,
                                    res,
                                    prev_cf: carry_in.and_then(|ft| em.flag_origins.get(&ft).cloned()).map(Box::new),
                                },
                                AluKind::Dec => FlagOrigin::IncDec {
                                    width: *width,
                                    is_inc: false,
                                    res,
                                    prev_cf: carry_in.and_then(|ft| em.flag_origins.get(&ft).cloned()).map(Box::new),
                                },
                                _ => FlagOrigin::ResultZero {
                                    width: *width,
                                    res,
                                },
                            };
                            em.flag_origins.insert(fdef, origin);
                        }
                    }
                    X86Op::BitOp { kind, width, src } => {
                        if let Some(res) = inst.dst {
                            let origin = match kind {
                                BitOpKind::Bsf | BitOpKind::Bsr => FlagOrigin::BitScan {
                                    width: *width,
                                    src: *src,
                                },
                                BitOpKind::Tzcnt | BitOpKind::Lzcnt => FlagOrigin::BitCount {
                                    width: *width,
                                    src: *src,
                                    res,
                                    is_popcnt: false,
                                },
                                BitOpKind::Popcnt => FlagOrigin::BitCount {
                                    width: *width,
                                    src: *src,
                                    res,
                                    is_popcnt: true,
                                },
                            };
                            em.flag_origins.insert(fdef, origin);
                        }
                    }
                    X86Op::ConstFlag { cf, prev } => {
                        let prev_o = prev.and_then(|ft| em.flag_origins.get(&ft).cloned()).map(Box::new);
                        em.flag_origins.insert(fdef, FlagOrigin::ConstCf { cf: *cf, prev: prev_o });
                    }
                    X86Op::BitTest { width, val, bit_idx } => {
                        em.flag_origins.insert(
                            fdef,
                            FlagOrigin::BitTest {
                                width: *width,
                                val: *val,
                                bit_idx: *bit_idx,
                            },
                        );
                    }
                    X86Op::Bzhi { width, index, .. } => {
                        if let Some(res) = inst.dst {
                            em.flag_origins.insert(
                                fdef,
                                FlagOrigin::Bzhi {
                                    width: *width,
                                    res,
                                    index: *index,
                                },
                            );
                        }
                    }
                    X86Op::DoubleShift { left, width, dst_in, count, prev_flags, .. } => {
                        if let Some(res) = inst.dst {
                            let prev_o = prev_flags.and_then(|ft| em.flag_origins.get(&ft).cloned()).map(Box::new);
                            em.flag_origins.insert(
                                fdef,
                                FlagOrigin::DoubleShift {
                                    is_left: *left,
                                    width: *width,
                                    dst_in: *dst_in,
                                    count: *count,
                                    res,
                                    prev: prev_o,
                                },
                            );
                        }
                    }
                    X86Op::Shift { kind, width, val, count, .. } => {
                        if let Some(res) = inst.dst {
                            let origin = match kind {
                                AluKind::Shl | AluKind::Shr | AluKind::Sar => FlagOrigin::Shift {
                                    kind: *kind,
                                    width: *width,
                                    lhs: *val,
                                    count: *count,
                                    res,
                                },
                                AluKind::Rol | AluKind::Ror => FlagOrigin::Rotate {
                                    is_left: *kind == AluKind::Rol,
                                    width: *width,
                                    res,
                                },
                                _ => FlagOrigin::ResultZero {
                                    width: *width,
                                    res,
                                },
                            };
                            em.flag_origins.insert(fdef, origin);
                        }
                    }
                    X86Op::X87CmpF64 { lhs, rhs } => { em.flag_origins.insert(fdef, FlagOrigin::X87Cmp { lhs: *lhs, rhs: *rhs }); }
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

    let caller_page_span = fast_abi::function_guest_page_span(func);
    let mut uses_gs = false;
    let mut uses_smc_guard = false;
    let mut rip_rel_count: usize = 0;
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                X86Op::CallExternal { .. } => {
                    rip_rel_count += 1;
                    if opts.single_thread_guarded {
                        uses_smc_guard = true;
                    }
                }
                X86Op::CallDirect { target_va, .. } => {
                    if opts.memop_targets.contains_key(target_va) {
                        // Unknown #144/#161: inline memop/strlen does not use %state or %image_slide.
                        continue;
                    }
                    let fast_callee = v2_fast_callees
                        .get(target_va)
                        .filter(|c| !opts.single_thread_guarded || !c.clobbers_state);
                    if let Some(callee) = fast_callee {
                        let cross_page = !fast_abi::is_same_guest_page_span(
                            caller_page_span,
                            callee.guest_page_span(),
                        );
                        if cross_page && !opts.allow_cross_page_v2_inlining && !callee.is_small_smc_inlineable(opts.cross_page_inline_max_bytes) {
                            uses_smc_guard = true;
                            rip_rel_count += 2;
                        } else if callee.clobbers_state {
                            // v52 Bug #3 (T070 fault_guard_page): CallDirect to a clobbers_state
                            // _v2fast callee stores `next_rip + %image_slide` at `[rsp_call]`.
                            rip_rel_count += 1;
                        }
                    } else {
                        rip_rel_count += 2;
                        if opts.single_thread_guarded {
                            uses_smc_guard = true;
                        }
                    }
                }
                X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. }
                | X86Op::Lea(addr)
                | X86Op::AtomicCmpxchg { addr, .. }
                | X86Op::AtomicXadd { addr, .. } | X86Op::AtomicXchg { addr, .. } => {
                    if addr.seg_gs { uses_gs = true; }
                    if addr.rip_rel { rip_rel_count += 1; }
                }
                X86Op::Div { .. } | X86Op::DeoptExit { .. } => {
                    // Unknown #158: Cold deopt targets are compile-time guest VAs and must be slid by %image_slide.
                    rip_rel_count += 1;
                }
                _ => {}
            }
        }
        if matches!(b.term, Terminator::Deopt { .. }) {
            rip_rel_count += 1;
        }
    }
    // Checkpoint v65 (Unknown #204): Promote direct or indirect self-tail-calls in GuestContext
    // functions (e.g. libstdc++ `__si_class_type_info::__do_dyncast` 0x1cb6aa0 walking C++
    // single-inheritance RTTI chains) into an inline loop back to `bb0` whenever `target_rip`
    // equals `func.entry_rip + %image_slide`. Avoids spilling/reloading `%state`, prologue/epilogue,
    // and `@__c86_ext_call` `slow_tail` bridge transitions on every recursive hop.
    let is_guest_context_early = matches!(mode, EmitMode::GuestContext { .. });
    let mut self_tail_blocks: BTreeSet<BlockId> = BTreeSet::new();
    let mut self_tail_entry_gprs: Vec<(Gpr, ValueId)> = Vec::new();
    let mut self_tail_entry_xmms: Vec<(Xmm, ValueId)> = Vec::new();
    if is_guest_context_early && !func.blocks.is_empty() && func.blocks[0].id == BlockId(0)
        && func.blocks[0].phis.is_empty() && func.blocks[0].flag_phis.is_empty()
    {
        let mut eligible = true;
        for b in &func.blocks {
            for inst in &b.insts {
                match inst.op {
                    X86Op::EntryFlags => {
                        eligible = false;
                        break;
                    }
                    X86Op::EntryGpr(g) => {
                        if b.id != BlockId(0) {
                            eligible = false;
                            break;
                        }
                        if let Some(dst) = inst.dst {
                            self_tail_entry_gprs.push((g, dst));
                        }
                    }
                    X86Op::EntryXmm(x) => {
                        if b.id != BlockId(0) {
                            eligible = false;
                            break;
                        }
                        if let Some(dst) = inst.dst {
                            self_tail_entry_xmms.push((x, dst));
                        }
                    }
                    _ => {}
                }
            }
            if !eligible {
                break;
            }
            if let Terminator::TailJump { target_rip, .. } = &b.term {
                let direct = fast_abi::resolve_direct_tail_jump_target(func, *target_rip);
                // Promote direct self-tail-calls and indirect tail-calls (which may target self);
                // skip statically-known direct tail-calls to a different function.
                if direct.is_none() || direct == Some(func.entry_rip) {
                    self_tail_blocks.insert(b.id);
                }
            }
        }
        if !eligible || self_tail_blocks.is_empty() {
            self_tail_blocks.clear();
            self_tail_entry_gprs.clear();
            self_tail_entry_xmms.clear();
        } else {
            rip_rel_count += 1;
        }
    }
    let enable_self_tail_loop = !self_tail_blocks.is_empty();
    if opts.eh_spec.is_some() {
        rip_rel_count += 1;
    }
    let uses_rip_rel = rip_rel_count > 0;
    if rip_rel_count >= 2 && func.entry_rip >= 0x1_0000 {
        // Anchor to the 4 KB page containing `func.entry_rip` so all intra-function
        // call return addresses fit in a single 12-bit AArch64 `add` immediate, and
        // same-image RIP-relative data accesses drop their upper 32-bit `movk`.
        em.rip_anchor_base = Some(func.entry_rip & !0xFFF);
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
            let pers_clause = match &opts.eh_spec {
                Some(eh) => {
                    let sym = eh.personality.llvm_symbol();
                    em.needed_intrinsics.insert(format!("declare i32 @{sym}(...)"));
                    format!(" personality ptr @{sym}")
                }
                None => String::new(),
            };
            let pgo_attr = match opts.pgo_hint {
                PgoFnHint::Cold => " cold optsize",
                PgoFnHint::Hot | PgoFnHint::None => "",
            };
            let _ = writeln!(em.ir, "define dso_local void @\"#{sym_name}\"(ptr %state) uwtable{pgo_attr}{pers_clause} {{");
        }
        EmitMode::V2FastInner { sig } => {
            let mut params: Vec<String> = Vec::new();
            if sig.needs_state {
                params.push("ptr %state".to_string());
            }
            for &g in &sig.entry_gprs {
                params.push(format!("i64 {}", Emitter::gpr_arg_name(g)));
            }
            for &x in &sig.entry_xmms {
                params.push(format!("<2 x i64> %arg_xmm{}", x.0));
            }
            let ret_ty = sig.ret_ty();
            let is_ext = opts.external_v2_fast_abi && sig.is_cross_shard_eligible();
            let linkage_kw = if is_ext { "dso_local" } else { "internal" };
            let inner_sym = sig.ir_sym(opts.external_v2_fast_abi);
            let pgo_attr = match opts.pgo_hint {
                PgoFnHint::Hot => " inlinehint",
                PgoFnHint::Cold => " cold optsize",
                PgoFnHint::None => "",
            };
            let _ = writeln!(
                em.ir,
                "define {linkage_kw} fastcc {ret_ty} @\"{inner_sym}\"({}) uwtable{pgo_attr} {{",
                params.join(", ")
            );
        }
    }

    let mut cold_deopt_blocks: Vec<String> = Vec::new();
    let has_state_ptr = match mode {
        EmitMode::GuestContext { .. } => true,
        EmitMode::V2FastInner { sig } => sig.needs_state,
        EmitMode::StandaloneSsa => false,
    };
    if !has_state_ptr && matches!(mode, EmitMode::V2FastInner { .. }) && (uses_rip_rel || uses_gs) {
        return Err(EmitError::UnsupportedOp(
            "V2FastInner requires %state when uses_rip_rel or uses_gs is true".to_string(),
        ));
    }

    // Unknown #149: Transitively track EntryGpr/EntryXmm ValueIds omitted from V2FastInner's
    // signature (through Copy, Phi, and passthrough CallResult) so external calls and cold
    // SMC slow paths never overwrite untouched %state slots with dummy 0.
    let v2_inner_sig: Option<&V2FastCallee> = match mode {
        EmitMode::V2FastInner { sig } => Some(sig),
        _ => None,
    };
    let rip_iat_load_va: BTreeMap<ValueId, u64> = if !opts.memop_targets.is_empty() {
        let mut map = BTreeMap::new();
        for b in &func.blocks {
            for inst in &b.insts {
                if let Some(dst) = inst.dst {
                    match &inst.op {
                        X86Op::Load { addr, .. } | X86Op::Lea(addr)
                            if addr.rip_rel && !addr.seg_gs && addr.base.is_none() && addr.index.is_none() =>
                        {
                            map.insert(dst, addr.disp as u64);
                        }
                        X86Op::Copy(_, src) => {
                            if let Some(&va) = map.get(src) {
                                map.insert(dst, va);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        map
    } else {
        BTreeMap::new()
    };
    // Unknown #150: Single source of truth for which CallDirect / CallExternal instructions
    // lower to freestanding `@__c86_inline_{memcpy,memset,memmove}`. Shared identically across
    // StateSync, compute_omitted_v2_entry_vals, and IR emission so StateSync never falsely
    // treats inline memops as `%state`-flushing external calls.
    let mut inline_memop_calls: BTreeMap<ValueId, InlineMemOp> = BTreeMap::new();
    if !opts.memop_targets.is_empty() && !opts.single_thread_guarded {
        for b in &func.blocks {
            for inst in &b.insts {
                let Some(tok) = inst.dst else { continue };
                if opts.eh_spec.as_ref().and_then(|e| e.find_site(inst.guest_rip)).is_some() {
                    continue;
                }
                match &inst.op {
                    X86Op::CallDirect { target_va, .. } => {
                        if !v2_fast_callees.contains_key(target_va) {
                            if let Some(&memop) = opts.memop_targets.get(target_va) {
                                inline_memop_calls.insert(tok, memop);
                            }
                        }
                    }
                    X86Op::CallExternal { target, .. } => {
                        if let Some(&memop) = rip_iat_load_va.get(target).and_then(|va| opts.memop_targets.get(va)) {
                            inline_memop_calls.insert(tok, memop);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let inline_memop_toks: BTreeSet<ValueId> = inline_memop_calls.keys().copied().collect();
    let omitted_v2_entry_vals: BTreeSet<ValueId> = match v2_inner_sig {
        Some(sig) => compute_omitted_v2_entry_vals(func, sig, v2_fast_callees, &inline_memop_toks),
        None => BTreeSet::new(),
    };
    if opts.verify_invariants || std::env::var_os("CROSS86_V2_VERIFY_INVARIANTS").is_some() {
        let viols = verify_v2_fast_invariants(
            func,
            v2_inner_sig,
            has_state_ptr,
            v2_fast_callees,
            &inline_memop_toks,
            &omitted_v2_entry_vals,
            caller_page_span,
            opts.allow_cross_page_v2_inlining,
            opts.cross_page_inline_max_bytes,
        );
        if !viols.is_empty() {
            for v in &viols {
                eprintln!("[V2_INVARIANT_VIOLATION] {v}");
            }
            if opts.verify_invariants {
                return Err(EmitError::InvariantViolation(format!(
                    "v2 invariant verifier failed ({} violation(s)): {}",
                    viols.len(),
                    viols[0]
                )));
            }
        }
    }
    let (call_needed_gprs, call_needed_xmms) = if v2_inner_sig.is_some() {
        compute_call_needed_results(func)
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };

    // Precompute each block's LLVM exit label so PHI nodes match predecessors even
    // when inline `X86Op::Div`, unaligned-safe atomics, EH invokes, or Unknown #133C
    // cross-page SMC guards split a block (Unknown #88/#92/#133C).
    // Checkpoint v50 (P1.2): Single source of truth for which non-EH `CallExternal` tokens
    // emit a per-callsite 1-entry monomorphic inline cache (PIC-1). Selected for blocks inside
    // natural loops or `PgoFnHint::Hot` functions, capped at 4 sites per function.
    let pic1_call_toks: BTreeSet<ValueId> = if opts.enable_pic1 && has_state_ptr {
        // Checkpoint v51 (Bug #3): Compute true dominator-based natural loop blocks
        // (avoids false positives on GCC `-freorder-blocks` cold out-of-line assert
        // blocks that jump back to an earlier merge block) and skip RIP-relative IAT
        // loads (external DLL calls never hit our AOT table).
        let loop_blocks = compute_natural_loop_blocks(func);
        let mut rip_rel_load_vals: BTreeSet<ValueId> = BTreeSet::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                if let (Some(dst), X86Op::Load { addr, .. }) = (inst.dst, &inst.op) {
                    if addr.rip_rel {
                        rip_rel_load_vals.insert(dst);
                    }
                }
            }
        }
        let mut toks = BTreeSet::new();
        'pic_scan: for blk in &func.blocks {
            if opts.pgo_hint != PgoFnHint::Hot && !loop_blocks.contains(&blk.id) {
                continue;
            }
            for inst in &blk.insts {
                if let X86Op::CallExternal { target, .. } = &inst.op {
                    if rip_rel_load_vals.contains(target) {
                        continue;
                    }
                    if let Some(tok) = inst.dst {
                        let is_memop = inline_memop_toks.contains(&tok);
                        let is_eh = opts.eh_spec.as_ref().and_then(|eh| eh.find_site(inst.guest_rip)).is_some();
                        if !is_memop && !is_eh {
                            toks.insert(tok);
                            if toks.len() >= 4 {
                                break 'pic_scan;
                            }
                        }
                    }
                }
            }
        }
        toks
    } else {
        BTreeSet::new()
    };
    if !pic1_call_toks.is_empty() {
        uses_smc_guard = true;
    }

    let block_exit_labels: BTreeMap<BlockId, String> = func
        .blocks
        .iter()
        .map(|b| {
            let n_splits: usize = b
                .insts
                .iter()
                .map(|i| {
                    let base = block_split_count(&i.op);
                    let eh_split = if let Some(eh) = &opts.eh_spec {
                        let is_ext_call = matches!(
                            &i.op,
                            X86Op::CallExternal { .. }
                            | X86Op::CallDirect { .. }
                        );
                        if is_ext_call && eh.find_site(i.guest_rip).is_some() { 1 } else { 0 }
                    } else {
                        0
                    };
                    let fast_callee_opt = if let X86Op::CallDirect { target_va, .. } = &i.op {
                        v2_fast_callees
                            .get(target_va)
                            .filter(|c| !opts.single_thread_guarded || !c.clobbers_state)
                    } else {
                        None
                    };
                    let smc_split = if eh_split == 0 && has_state_ptr && !opts.allow_cross_page_v2_inlining {
                        if let Some(callee) = fast_callee_opt {
                            if !fast_abi::is_same_guest_page_span(
                                caller_page_span,
                                callee.guest_page_span(),
                            ) && !callee.is_small_smc_inlineable(opts.cross_page_inline_max_bytes) {
                                1
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let st_split = if opts.single_thread_guarded && has_state_ptr {
                        match &i.op {
                            X86Op::CallExternal { .. } => 1,
                            X86Op::CallDirect { .. } if fast_callee_opt.is_none() => 1,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    let pic1_split = if i.dst.map_or(false, |t| pic1_call_toks.contains(&t)) { 1 } else { 0 };
                    base + eh_split + smc_split + st_split + pic1_split
                })
                .sum();
            let lbl = if n_splits == 0 {
                bb_name(b.id)
            } else {
                format!("{}_s_{}", bb_name(b.id), n_splits)
            };
            (b.id, lbl)
        })
        .collect();

    // Count emitted CFG edge multiplicity `(pred, succ)` so LLVM PHIs match
    // duplicate switch-case or cond-branch edges (Unknown #97).
    let mut edge_multiplicity: BTreeMap<(BlockId, BlockId), usize> = BTreeMap::new();
    for b in &func.blocks {
        match &b.term {
            Terminator::Jump(t) => {
                *edge_multiplicity.entry((b.id, *t)).or_insert(0) += 1;
            }
            Terminator::CondBranch { then_bb, else_bb, .. } => {
                *edge_multiplicity.entry((b.id, *then_bb)).or_insert(0) += 1;
                *edge_multiplicity.entry((b.id, *else_bb)).or_insert(0) += 1;
            }
            Terminator::Switch { targets, default, .. } => {
                *edge_multiplicity.entry((b.id, *default)).or_insert(0) += 1;
                for &t in targets {
                    if t != *default {
                        *edge_multiplicity.entry((b.id, t)).or_insert(0) += 1;
                    }
                }
            }
            Terminator::Ret { .. } | Terminator::Deopt { .. } | Terminator::TailJump { .. } => {}
        }
    }

    let is_guest_context = matches!(mode, EmitMode::GuestContext { .. });
    let (known_zero_upper32, trunc_w32_from_w64) = compute_known_zero_upper32(func, &em.val_widths);
    let block_entry_sync = if has_state_ptr && !enable_self_tail_loop {
        state_sync::compute_block_entry_sync(func, is_guest_context, v2_fast_callees, &inline_memop_toks)
    } else {
        BTreeMap::new()
    };
    let mut sync_calls = state_sync::StateSyncCalls::build(func, v2_fast_callees, &inline_memop_toks);

    // Pre-scan flag_phis: map each predecessor block -> list of (phi_dst, incoming_tok)
    // to materialize right before that predecessor's terminator, and pre-register all
    // FlagPhiNode destinations so backedges and cross-block flag phis resolve cleanly.
    let mut flag_phi_preds: BTreeMap<BlockId, Vec<(FlagTokenId, FlagTokenId)>> = BTreeMap::new();
    let mut flag_phi_masks: BTreeMap<FlagTokenId, u8> = BTreeMap::new();
    let mut flag_phi_needed: BTreeMap<FlagTokenId, u8> = BTreeMap::new();
    for b in &func.blocks {
        for fphi in &b.flag_phis {
            em.flag_origins.insert(
                fphi.dst,
                FlagOrigin::MaterializedRflags {
                    var: format!("%fphi_{}", fphi.dst.0),
                    defined_mask: 0x1F,
                },
            );
            flag_phi_masks.insert(fphi.dst, 0x1F);
            let mut seen_preds = BTreeSet::new();
            for &(pred_bb, in_tok) in &fphi.incoming {
                if seen_preds.insert(pred_bb) {
                    flag_phi_preds.entry(pred_bb).or_default().push((fphi.dst, in_tok));
                }
            }
        }
        for inst in &b.insts {
            match &inst.op {
                X86Op::EvalCond { cc, flags } => {
                    let need = match cc {
                        aot_x86_ir::CondCode::B | aot_x86_ir::CondCode::Ae => 1 << 0,
                        aot_x86_ir::CondCode::P | aot_x86_ir::CondCode::Np => 1 << 1,
                        aot_x86_ir::CondCode::E | aot_x86_ir::CondCode::Ne => 1 << 2,
                        aot_x86_ir::CondCode::S | aot_x86_ir::CondCode::Ns => 1 << 3,
                        aot_x86_ir::CondCode::O | aot_x86_ir::CondCode::No => 1 << 4,
                        aot_x86_ir::CondCode::Be | aot_x86_ir::CondCode::A => (1 << 0) | (1 << 2),
                        aot_x86_ir::CondCode::L | aot_x86_ir::CondCode::Ge => (1 << 3) | (1 << 4),
                        aot_x86_ir::CondCode::Le | aot_x86_ir::CondCode::G => (1 << 2) | (1 << 3) | (1 << 4),
                    };
                    *flag_phi_needed.entry(*flags).or_insert(0) |= need;
                }
                X86Op::MaterializeRflags { flags } => {
                    *flag_phi_needed.entry(*flags).or_insert(0) |= 0x1F;
                }
                X86Op::Alu { kind: AluKind::Adc | AluKind::Sbb, carry_in: Some(flags), .. } => {
                    *flag_phi_needed.entry(*flags).or_insert(0) |= 1 << 0;
                }
                _ => {}
            }
        }
    }

    let has_rcpc_immo = opts.features.contains("+rcpc-immo");
    let has_lse2 = opts.features.contains("+lse2");
    let has_rcpc3 = opts.features.contains("+rcpc3");
    let effective_param_aligns = match mode {
        EmitMode::V2FastInner { sig } if !sig.param_aligns.is_empty() => &sig.param_aligns,
        _ => &opts.param_aligns,
    };
    let align_map = aot_x86_ir::passes::align_provenance::analyze_with_params(
        func,
        effective_param_aligns,
        &opts.allocators,
    );
    let tier4_plan = aot_x86_ir::passes::tso_delay_set::analyze_with_features(
        func,
        &align_map,
        has_rcpc_immo,
        has_lse2,
        has_rcpc3,
    );
    let tso_plan = TLS_SMT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        aot_x86_ir::passes::tso_smt::refine_barrier_plan_with_rcpc3(
            func,
            &align_map,
            &tier4_plan,
            has_rcpc_immo,
            has_lse2,
            has_rcpc3,
            &mut cache,
        )
    });
    let barrier_capped_backedges = compute_barrier_capped_backedges(func);
    for b in &func.blocks {
        let mut cur_sync = block_entry_sync.get(&b.id).cloned().unwrap_or_default();
        let mut local_split_idx = 0usize;
        if b.id == BlockId(0) && enable_self_tail_loop {
            let _ = writeln!(em.ir, "bb0_entry:");
            if uses_gs {
                let _ = writeln!(em.ir, "  %p_gs = getelementptr inbounds i64, ptr %state, i64 17");
                let _ = writeln!(em.ir, "  %gs_base = load i64, ptr %p_gs, align 8");
            }
            let _ = writeln!(em.ir, "  %p_sl = getelementptr inbounds i64, ptr %state, i64 21");
            let _ = writeln!(em.ir, "  %image_slide = load i64, ptr %p_sl, align 8");
            let _ = writeln!(em.ir, "  %self_entry_va = add i64 %image_slide, {}", func.entry_rip as i64);
            if uses_smc_guard {
                let _ = writeln!(em.ir, "  %p_smc = getelementptr inbounds i64, ptr %state, i64 23");
                let _ = writeln!(em.ir, "  %smc_ptr_i = load i64, ptr %p_smc, align 8");
                let _ = writeln!(em.ir, "  %smc_has = icmp ne i64 %smc_ptr_i, 0");
            }
            if let Some(trace_rva) = opts.perfetto_trace_rva {
                em.needed_intrinsics
                    .insert("declare void @__c86_trace_fn(i32, i32, i64)".to_string());
                let _ = writeln!(em.ir, "  call void @__c86_trace_fn(i32 0, i32 {trace_rva}, i64 0)");
            }
            if let Some(anchor_base) = em.rip_anchor_base {
                let _ = writeln!(em.ir, "  %rip_anchor_raw = add i64 %image_slide, {}", anchor_base as i64);
                let _ = writeln!(em.ir, "  %rip_anchor = call i64 asm \"\", \"=r,0\"(i64 %rip_anchor_raw)");
            }
            for &(g, dst) in &self_tail_entry_gprs {
                let slot = g as u8;
                let p = em.next_tmp();
                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                let _ = writeln!(em.ir, "  %init_v{} = load i64, ptr {p}, align 8", dst.0);
            }
            for &(x, dst) in &self_tail_entry_xmms {
                let slot = 12 + (x.0 as usize);
                let p = em.next_tmp();
                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                let _ = writeln!(em.ir, "  %init_v{} = load <2 x i64>, ptr {p}, align 16", dst.0);
            }
            let _ = writeln!(em.ir, "  br label %bb0");
            let _ = writeln!(em.ir, "bb0:");
            for &(g, dst) in &self_tail_entry_gprs {
                let mut incoming = vec![format!("[ %init_v{}, %bb0_entry ]", dst.0)];
                for tb in &func.blocks {
                    if !self_tail_blocks.contains(&tb.id) {
                        continue;
                    }
                    if let Terminator::TailJump { out_gprs, .. } = &tb.term {
                        let plbl = block_exit_labels
                            .get(&tb.id)
                            .map(|s| s.as_str())
                            .unwrap_or("bb0");
                        let back_val = out_gprs
                            .iter()
                            .find(|&&(og, _)| og == g)
                            .map(|&(_, ov)| ov)
                            .unwrap_or(dst);
                        incoming.push(format!("[ {}, %{} ]", val_name(back_val), plbl));
                    }
                }
                let _ = writeln!(em.ir, "  {} = phi i64 {}", val_name(dst), incoming.join(", "));
            }
            for &(x, dst) in &self_tail_entry_xmms {
                let mut incoming = vec![format!("[ %init_v{}, %bb0_entry ]", dst.0)];
                for tb in &func.blocks {
                    if !self_tail_blocks.contains(&tb.id) {
                        continue;
                    }
                    if let Terminator::TailJump { out_xmms, .. } = &tb.term {
                        let plbl = block_exit_labels
                            .get(&tb.id)
                            .map(|s| s.as_str())
                            .unwrap_or("bb0");
                        let back_val = out_xmms
                            .iter()
                            .find(|&&(ox, _)| ox == x)
                            .map(|&(_, ov)| ov)
                            .unwrap_or(dst);
                        incoming.push(format!("[ {}, %{} ]", val_name(back_val), plbl));
                    }
                }
                let _ = writeln!(em.ir, "  {} = phi <2 x i64> {}", val_name(dst), incoming.join(", "));
            }
        } else {
            let _ = writeln!(em.ir, "{}:", bb_name(b.id));
            if b.id == BlockId(0) && has_state_ptr {
                if uses_gs {
                    let _ = writeln!(em.ir, "  %p_gs = getelementptr inbounds i64, ptr %state, i64 17");
                    let _ = writeln!(em.ir, "  %gs_base = load i64, ptr %p_gs, align 8");
                }
                if uses_rip_rel {
                    let _ = writeln!(em.ir, "  %p_sl = getelementptr inbounds i64, ptr %state, i64 21");
                    let _ = writeln!(em.ir, "  %image_slide = load i64, ptr %p_sl, align 8");
                }
                if uses_smc_guard {
                    let _ = writeln!(em.ir, "  %p_smc = getelementptr inbounds i64, ptr %state, i64 23");
                    let _ = writeln!(em.ir, "  %smc_ptr_i = load i64, ptr %p_smc, align 8");
                    let _ = writeln!(em.ir, "  %smc_has = icmp ne i64 %smc_ptr_i, 0");
                }
            }
            if b.id == BlockId(0) {
                if let Some(trace_rva) = opts.perfetto_trace_rva {
                    em.needed_intrinsics
                        .insert("declare void @__c86_trace_fn(i32, i32, i64)".to_string());
                    let _ = writeln!(em.ir, "  call void @__c86_trace_fn(i32 0, i32 {trace_rva}, i64 0)");
                }
                if has_state_ptr && uses_rip_rel {
                    if let Some(anchor_base) = em.rip_anchor_base {
                        let _ = writeln!(em.ir, "  %rip_anchor_raw = add i64 %image_slide, {}", anchor_base as i64);
                        let _ = writeln!(em.ir, "  %rip_anchor = call i64 asm \"\", \"=r,0\"(i64 %rip_anchor_raw)");
                    }
                } else {
                    em.rip_anchor_base = None;
                }
            }
        }

        for phi in &b.phis {
            let ty = llvm_int_ty(phi.width);
            let mut incoming: Vec<String> = Vec::new();
            for (pred, v) in &phi.incoming {
                let plbl = block_exit_labels
                    .get(pred)
                    .map(|s| s.as_str())
                    .unwrap_or("bb0");
                let mult = edge_multiplicity.get(&(*pred, b.id)).copied().unwrap_or(1);
                for _ in 0..mult {
                    incoming.push(format!("[ {}, %{} ]", val_name(*v), plbl));
                }
            }
            let _ = writeln!(
                em.ir,
                "  {} = phi {} {}",
                val_name(phi.dst),
                ty,
                incoming.join(", ")
            );
        }
        for fphi in &b.flag_phis {
            let mut incoming: Vec<String> = Vec::new();
            for &(pred_bb, _) in &fphi.incoming {
                let plbl = block_exit_labels
                    .get(&pred_bb)
                    .map(|s| s.as_str())
                    .unwrap_or("bb0");
                let mult = edge_multiplicity.get(&(pred_bb, b.id)).copied().unwrap_or(1);
                let in_var = format!("%fphi_in_{}_{}", fphi.dst.0, pred_bb.0);
                for _ in 0..mult {
                    incoming.push(format!("[ {in_var}, %{plbl} ]"));
                }
            }
            let _ = writeln!(
                em.ir,
                "  %fphi_{} = phi i64 {}",
                fphi.dst.0,
                incoming.join(", ")
            );
        }

        let (rcpc3_pair_starts, rcpc3_pair_skips) =
            find_rcpc3_pairs(b, &align_map, &tso_plan, has_rcpc3, has_lse2);
        for (inst_idx, inst) in b.insts.iter().enumerate() {
            if rcpc3_pair_skips.contains(&inst_idx) {
                continue;
            }
            if let Some(pair) = rcpc3_pair_starts.get(&inst_idx) {
                match pair {
                    Rcpc3PairKind::LoadPair {
                        low_addr,
                        low_dst,
                        high_dst,
                    } => {
                        let ptr = em.emit_addr(low_addr);
                        let raw = em.next_tmp();
                        let hi_sh = em.next_tmp();
                        let _ = writeln!(
                            em.ir,
                            "  {raw} = load atomic i128, ptr {ptr} acquire, align 16"
                        );
                        let _ = writeln!(em.ir, "  {} = trunc i128 {raw} to i64", val_name(*low_dst));
                        let _ = writeln!(em.ir, "  {hi_sh} = lshr i128 {raw}, 64");
                        let _ = writeln!(em.ir, "  {} = trunc i128 {hi_sh} to i64", val_name(*high_dst));
                    }
                    Rcpc3PairKind::StorePair {
                        low_addr,
                        low_val,
                        high_val,
                    } => {
                        let ptr = em.emit_addr(low_addr);
                        let lo128 = em.next_tmp();
                        let hi128 = em.next_tmp();
                        let hi_sh = em.next_tmp();
                        let combined = em.next_tmp();
                        let _ = writeln!(em.ir, "  {lo128} = zext i64 {} to i128", val_name(*low_val));
                        let _ = writeln!(em.ir, "  {hi128} = zext i64 {} to i128", val_name(*high_val));
                        let _ = writeln!(em.ir, "  {hi_sh} = shl nuw i128 {hi128}, 64");
                        let _ = writeln!(em.ir, "  {combined} = or i128 {lo128}, {hi_sh}");
                        let _ = writeln!(
                            em.ir,
                            "  store atomic i128 {combined}, ptr {ptr} release, align 16"
                        );
                    }
                }
                continue;
            }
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
                            EmitMode::V2FastInner { sig } => {
                                if sig.entry_gprs.contains(g) {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = add i64 {}, 0",
                                        val_name(dst),
                                        Emitter::gpr_arg_name(*g)
                                    );
                                } else {
                                    let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(dst));
                                }
                            }
                            EmitMode::GuestContext { .. } => {
                                if !enable_self_tail_loop {
                                    let slot = *g as u8;
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                    let _ = writeln!(em.ir, "  {} = load i64, ptr {p}, align 8", val_name(dst));
                                }
                            }
                        }
                    }
                }
                X86Op::EntryFlags => {
                    if let Some(fdef) = inst.flag_def {
                        if !has_state_ptr {
                            return Err(EmitError::UnsupportedOp(
                                "live EntryFlags in non-GuestContext mode".to_string(),
                            ));
                        }
                        let dst_var = format!("%entry_rflags_{}", fdef.0);
                        // Unpack MiniGuestState: nzcv (i64[16]: N=31, Z=30, !CF=29, V=28),
                        // pf (i64[18]: even popcount of low byte => PF=1), af (i64[19]: bit 4).
                        let p_nzcv = em.next_tmp();
                        let nzcv = em.next_tmp();
                        let cf_raw = em.next_tmp();
                        let cf_bit = em.next_tmp();
                        let zf_raw = em.next_tmp();
                        let zf_bit = em.next_tmp();
                        let sf_raw = em.next_tmp();
                        let sf_bit = em.next_tmp();
                        let of_raw = em.next_tmp();
                        let of_bit = em.next_tmp();
                        let p_pf = em.next_tmp();
                        let pf_raw = em.next_tmp();
                        let pf_b = em.next_tmp();
                        let pf_pop = em.next_tmp();
                        let pf_odd = em.next_tmp();
                        let pf_ev = em.next_tmp();
                        let pf_64 = em.next_tmp();
                        let pf_bit = em.next_tmp();
                        let p_af = em.next_tmp();
                        let af_raw = em.next_tmp();
                        let af_bit = em.next_tmp();
                        let r1 = em.next_tmp();
                        let r2 = em.next_tmp();
                        let r3 = em.next_tmp();
                        let r4 = em.next_tmp();
                        em.needed_intrinsics.insert("declare i8 @llvm.ctpop.i8(i8)".to_string());
                        let _ = writeln!(em.ir, "  {p_nzcv} = getelementptr inbounds i64, ptr %state, i64 16");
                        let _ = writeln!(em.ir, "  {nzcv} = load i64, ptr {p_nzcv}, align 8");
                        let _ = writeln!(em.ir, "  {cf_raw} = lshr i64 {nzcv}, 29");
                        let _ = writeln!(em.ir, "  {cf_bit} = and i64 {cf_raw}, 1");
                        let cf_inv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {cf_inv} = xor i64 {cf_bit}, 1");
                        let _ = writeln!(em.ir, "  {zf_raw} = lshr i64 {nzcv}, 30");
                        let _ = writeln!(em.ir, "  {zf_bit} = and i64 {zf_raw}, 1");
                        let zf_sh = em.next_tmp();
                        let _ = writeln!(em.ir, "  {zf_sh} = shl i64 {zf_bit}, 6");
                        let _ = writeln!(em.ir, "  {sf_raw} = lshr i64 {nzcv}, 31");
                        let _ = writeln!(em.ir, "  {sf_bit} = and i64 {sf_raw}, 1");
                        let sf_sh = em.next_tmp();
                        let _ = writeln!(em.ir, "  {sf_sh} = shl i64 {sf_bit}, 7");
                        let _ = writeln!(em.ir, "  {of_raw} = lshr i64 {nzcv}, 28");
                        let _ = writeln!(em.ir, "  {of_bit} = and i64 {of_raw}, 1");
                        let of_sh = em.next_tmp();
                        let _ = writeln!(em.ir, "  {of_sh} = shl i64 {of_bit}, 11");
                        let _ = writeln!(em.ir, "  {p_pf} = getelementptr inbounds i64, ptr %state, i64 18");
                        let _ = writeln!(em.ir, "  {pf_raw} = load i64, ptr {p_pf}, align 8");
                        let _ = writeln!(em.ir, "  {pf_b} = trunc i64 {pf_raw} to i8");
                        let _ = writeln!(em.ir, "  {pf_pop} = call i8 @llvm.ctpop.i8(i8 {pf_b})");
                        let _ = writeln!(em.ir, "  {pf_odd} = and i8 {pf_pop}, 1");
                        let _ = writeln!(em.ir, "  {pf_ev} = xor i8 {pf_odd}, 1");
                        let _ = writeln!(em.ir, "  {pf_64} = zext i8 {pf_ev} to i64");
                        let _ = writeln!(em.ir, "  {pf_bit} = shl i64 {pf_64}, 2");
                        let _ = writeln!(em.ir, "  {p_af} = getelementptr inbounds i64, ptr %state, i64 19");
                        let _ = writeln!(em.ir, "  {af_raw} = load i64, ptr {p_af}, align 8");
                        let _ = writeln!(em.ir, "  {af_bit} = and i64 {af_raw}, 16");
                        let _ = writeln!(em.ir, "  {r1} = or i64 {cf_inv}, {pf_bit}");
                        let _ = writeln!(em.ir, "  {r2} = or i64 {r1}, {af_bit}");
                        let _ = writeln!(em.ir, "  {r3} = or i64 {r2}, {zf_sh}");
                        let _ = writeln!(em.ir, "  {r4} = or i64 {r3}, {sf_sh}");
                        let _ = writeln!(em.ir, "  {dst_var} = or i64 {r4}, {of_sh}");
                    }
                }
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
                        } else if *dst_w == Width::W64
                            && src_w == Width::W32
                            && trunc_w32_from_w64
                                .get(src)
                                .map_or(false, |orig| known_zero_upper32.contains(orig))
                        {
                            let orig = trunc_w32_from_w64[src];
                            let _ = writeln!(em.ir, "  {} = add i64 {}, 0", val_name(dst), val_name(orig));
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
                    carry_in,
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
                            AluKind::UMulHi | AluKind::SMulHi => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let (wty, sh) = match *width {
                                    Width::W8 => ("i16", 8),
                                    Width::W16 => ("i32", 16),
                                    Width::W32 => ("i64", 32),
                                    Width::W64 => ("i128", 64),
                                    _ => return Err(EmitError::UnsupportedOp("MulHi width".to_string())),
                                };
                                let ext = if matches!(kind, AluKind::UMulHi) { "zext" } else { "sext" };
                                let le = em.next_tmp();
                                let re = em.next_tmp();
                                let pr = em.next_tmp();
                                let hi = em.next_tmp();
                                let _ = writeln!(em.ir, "  {le} = {ext} {ty} {l} to {wty}");
                                let _ = writeln!(em.ir, "  {re} = {ext} {ty} {r} to {wty}");
                                let _ = writeln!(em.ir, "  {pr} = mul {wty} {le}, {re}");
                                let _ = writeln!(em.ir, "  {hi} = lshr {wty} {pr}, {sh}");
                                let _ = writeln!(em.ir, "  {d} = trunc {wty} {hi} to {ty}");
                            }
                            AluKind::Neg => {
                                let _ = writeln!(em.ir, "  {d} = sub {ty} 0, {l}");
                            }
                            AluKind::Not => {
                                let _ = writeln!(em.ir, "  {d} = xor {ty} {l}, -1");
                            }
                            AluKind::Inc => {
                                let _ = writeln!(em.ir, "  {d} = add {ty} {l}, 1");
                                if let Some(fdef) = inst.flag_def {
                                    let prev_cf = carry_in
                                        .and_then(|ft| em.flag_origins.get(&ft).cloned())
                                        .map(Box::new);
                                    em.flag_origins.insert(fdef, FlagOrigin::IncDec {
                                        width: *width,
                                        is_inc: true,
                                        res: dst,
                                        prev_cf,
                                    });
                                }
                            }
                            AluKind::Dec => {
                                let _ = writeln!(em.ir, "  {d} = sub {ty} {l}, 1");
                                if let Some(fdef) = inst.flag_def {
                                    let prev_cf = carry_in
                                        .and_then(|ft| em.flag_origins.get(&ft).cloned())
                                        .map(Box::new);
                                    em.flag_origins.insert(fdef, FlagOrigin::IncDec {
                                        width: *width,
                                        is_inc: false,
                                        res: dst,
                                        prev_cf,
                                    });
                                }
                            }
                            AluKind::Adc | AluKind::Sbb => {
                                let r_id = rhs.unwrap_or(*lhs);
                                let r = val_name(r_id);
                                let cf_i1 = if let Some(ft) = carry_in {
                                    let origin = em.flag_origins.get(ft).cloned().ok_or_else(|| {
                                        EmitError::UnsupportedOp(format!(
                                            "unresolved carry_in FlagTokenId({}) in {kind:?}",
                                            ft.0
                                        ))
                                    })?;
                                    emit_eval_cond_i1(
                                        &mut em.ir,
                                        &mut em.tmp_idx,
                                        &mut em.needed_intrinsics,
                                        aot_x86_ir::CondCode::B,
                                        &origin,
                                    )?
                                } else {
                                    let t = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {t} = icmp ne i1 true, true");
                                    t
                                };
                                let cf_ext = em.next_tmp();
                                let s1 = em.next_tmp();
                                let op_s = if matches!(kind, AluKind::Adc) { "add" } else { "sub" };
                                let _ = writeln!(em.ir, "  {cf_ext} = zext i1 {cf_i1} to {ty}");
                                let _ = writeln!(em.ir, "  {s1} = {op_s} {ty} {l}, {r}");
                                let _ = writeln!(em.ir, "  {d} = {op_s} {ty} {s1}, {cf_ext}");
                                if let Some(fdef) = inst.flag_def {
                                    let origin = if matches!(kind, AluKind::Adc) {
                                        FlagOrigin::Adc {
                                            width: *width,
                                            lhs: *lhs,
                                            rhs: r_id,
                                            cf_i1,
                                            res: dst,
                                        }
                                    } else {
                                        FlagOrigin::Sbb {
                                            width: *width,
                                            lhs: *lhs,
                                            rhs: r_id,
                                            cf_i1,
                                            res: dst,
                                        }
                                    };
                                    em.flag_origins.insert(fdef, origin);
                                }
                            }
                            AluKind::Shl | AluKind::Shr | AluKind::Sar => {
                                let r = val_name(rhs.unwrap_or(*lhs));
                                let op_s = match kind {
                                    AluKind::Shl => "shl",
                                    AluKind::Shr => "lshr",
                                    AluKind::Sar => "ashr",
                                    _ => unreachable!(),
                                };
                                let _ = writeln!(em.ir, "  {d} = {op_s} {ty} {l}, {r}");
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
                                if matches!(width, Width::W8 | Width::W16) {
                                    // x86 masks 8/16-bit shift counts by 0x1F (0..31); widen to i32
                                    // so counts >= 8/16 are well-defined instead of LLVM poison (#96).
                                    let ext = if *kind == AluKind::Sar { "sext" } else { "zext" };
                                    let vw = em.next_tmp();
                                    let cw = em.next_tmp();
                                    let sw = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {vw} = {ext} {ty} {} to i32", val_name(*val));
                                    let _ = writeln!(em.ir, "  {cw} = zext {ty} {cnt_m} to i32");
                                    let _ = writeln!(em.ir, "  {sw} = {op_s} i32 {vw}, {cw}");
                                    let _ = writeln!(em.ir, "  {} = trunc i32 {sw} to {ty}", val_name(dst));
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = {op_s} {ty} {}, {cnt_m}",
                                        val_name(dst),
                                        val_name(*val)
                                    );
                                }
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
                X86Op::Cmp { .. } | X86Op::Test { .. } | X86Op::ConstFlag { .. } | X86Op::BitTest { .. } => {
                    // Symbolic only — zero LLVM instructions emitted until consumed by EvalCond!
                }
                X86Op::DoubleShift { left, width, dst_in, src, count, .. } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let di = val_name(*dst_in);
                        let sr = val_name(*src);
                        let cn = val_name(*count);
                        let d = val_name(dst);
                        let intr = if *left {
                            format!("llvm.fshl.{ty}")
                        } else {
                            format!("llvm.fshr.{ty}")
                        };
                        em.needed_intrinsics.insert(format!("declare {ty} @{intr}({ty}, {ty}, {ty})"));
                        if *left {
                            let _ = writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {di}, {ty} {sr}, {ty} {cn})");
                        } else {
                            let _ = writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {sr}, {ty} {di}, {ty} {cn})");
                        }
                    }
                }
                X86Op::MaterializeRflags { flags } => {
                    if let Some(dst) = inst.dst {
                        let origin = em.flag_origins.get(flags).cloned().ok_or_else(|| {
                            EmitError::UnsupportedOp(format!(
                                "unresolved FlagTokenId({}) in MaterializeRflags",
                                flags.0
                            ))
                        })?;
                        let cf = emit_eval_cond_i1(&mut em.ir, &mut em.tmp_idx, &mut em.needed_intrinsics, aot_x86_ir::CondCode::B, &origin)?;
                        let pf = emit_eval_cond_i1(&mut em.ir, &mut em.tmp_idx, &mut em.needed_intrinsics, aot_x86_ir::CondCode::P, &origin)?;
                        let zf = emit_eval_cond_i1(&mut em.ir, &mut em.tmp_idx, &mut em.needed_intrinsics, aot_x86_ir::CondCode::E, &origin)?;
                        let sf = emit_eval_cond_i1(&mut em.ir, &mut em.tmp_idx, &mut em.needed_intrinsics, aot_x86_ir::CondCode::S, &origin)?;
                        let of = emit_eval_cond_i1(&mut em.ir, &mut em.tmp_idx, &mut em.needed_intrinsics, aot_x86_ir::CondCode::O, &origin)?;
                        let cf64 = em.next_tmp();
                        let pf64 = em.next_tmp();
                        let pf_s = em.next_tmp();
                        let zf64 = em.next_tmp();
                        let zf_s = em.next_tmp();
                        let sf64 = em.next_tmp();
                        let sf_s = em.next_tmp();
                        let of64 = em.next_tmp();
                        let of_s = em.next_tmp();
                        let m0 = em.next_tmp();
                        let m1 = em.next_tmp();
                        let m2 = em.next_tmp();
                        let m3 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {cf64} = zext i1 {cf} to i64");
                        let _ = writeln!(em.ir, "  {pf64} = zext i1 {pf} to i64");
                        let _ = writeln!(em.ir, "  {pf_s} = shl i64 {pf64}, 2");
                        let _ = writeln!(em.ir, "  {zf64} = zext i1 {zf} to i64");
                        let _ = writeln!(em.ir, "  {zf_s} = shl i64 {zf64}, 6");
                        let _ = writeln!(em.ir, "  {sf64} = zext i1 {sf} to i64");
                        let _ = writeln!(em.ir, "  {sf_s} = shl i64 {sf64}, 7");
                        let _ = writeln!(em.ir, "  {of64} = zext i1 {of} to i64");
                        let _ = writeln!(em.ir, "  {of_s} = shl i64 {of64}, 11");
                        let _ = writeln!(em.ir, "  {m0} = or i64 514, {cf64}");
                        let _ = writeln!(em.ir, "  {m1} = or i64 {m0}, {pf_s}");
                        let _ = writeln!(em.ir, "  {m2} = or i64 {m1}, {zf_s}");
                        let _ = writeln!(em.ir, "  {m3} = or i64 {m2}, {sf_s}");
                        let _ = writeln!(em.ir, "  {} = or i64 {m3}, {of_s}", val_name(dst));
                    }
                }
                X86Op::EvalCond { cc, flags } => {
                    if let Some(dst) = inst.dst {
                        let origin = em.flag_origins.get(flags).cloned().ok_or_else(|| {
                            EmitError::UnsupportedOp(format!(
                                "unresolved FlagTokenId({}) in EvalCond",
                                flags.0
                            ))
                        })?;
                        let cmp_i1 = emit_eval_cond_i1(
                            &mut em.ir,
                            &mut em.tmp_idx,
                            &mut em.needed_intrinsics,
                            *cc,
                            &origin,
                        )?;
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
                        let dst_w = inst.dst_width.unwrap_or(Width::W64);
                        let dst_ty = llvm_int_ty(dst_w);
                        let _ = writeln!(em.ir, "  {} = ptrtoint ptr {ptr} to {dst_ty}", val_name(dst));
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
                        let priv_md = if matches!(
                            prov,
                            MemProvenance::GuestStackFrame { escapes: false, .. }
                                | MemProvenance::FreshAlloc { escapes: false }
                                | MemProvenance::ThreadPrivateParam
                                | MemProvenance::ThreadLocalGs
                                | MemProvenance::ImmutableRdata { .. }
                        ) {
                            ", !c86.tso.relaxed !99"
                        } else {
                            ""
                        };
                        match order {
                            MemOrder::Relaxed => {
                                // Unknown #106: x86-64 relaxed guest loads (including movdqu/movups) may be unaligned.
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = load {lty}, ptr {ptr}, align 1{inv}{priv_md}",
                                    val_name(dst)
                                );
                            }
                            MemOrder::TsoAcquire => {
                                // Phase B3: If tso_delay_set/tso_smt already proved this load's
                                // acquire barrier is redundant (elided), emit a plain load even
                                // on RCPC2/android-2020/2022 profiles (never re-insert ldapur!).
                                if tso_plan.elide_load_acquire(b.id, inst_idx) {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = load {lty}, ptr {ptr}, align 1",
                                        val_name(dst)
                                    );
                                } else {
                                let ainfo = align_map.inst_addr_align(b.id, inst_idx);
                                let allow_llvm_atomic = !tso_plan.force_plain(b.id, inst_idx) && (if *ty == MemType::V128 {
                                    aot_x86_ir::passes::align_provenance::can_use_rcpc3_v128_atomic(ainfo, has_rcpc3, has_lse2)
                                } else {
                                    aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(*ty, ainfo, has_rcpc_immo, has_lse2)
                                });
                                let allow_asm_rcpc2 = !tso_plan.force_plain(b.id, inst_idx)
                                    && !allow_llvm_atomic
                                    && aot_x86_ir::passes::align_provenance::can_use_unaligned_rcpc2_asm(*ty, ainfo, has_rcpc_immo, has_lse2);
                                if allow_llvm_atomic {
                                    if *ty == MemType::V128 {
                                        let raw = em.next_tmp();
                                        let _ = writeln!(
                                            em.ir,
                                            "  {raw} = load atomic i128, ptr {ptr} acquire, align 16"
                                        );
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = bitcast i128 {raw} to <2 x i64>",
                                            val_name(dst)
                                        );
                                    } else {
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = load atomic {lty}, ptr {ptr} acquire, align {align}",
                                            val_name(dst)
                                        );
                                    }
                                } else if allow_asm_rcpc2 {
                                    em.emit_unaligned_ldapur(*ty, addr, &val_name(dst));
                                } else {
                                    // Unknown #106 / #123: ARM64 ldar faults (SIGBUS) on unaligned multi-byte
                                    // addresses, and Wine NtContinueNative clobbers volatile q0 on fixup.
                                    // Plain align-1 load + fence acquire lowers to ldr + dmb ishld (unaligned-safe).
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = load {lty}, ptr {ptr}, align 1",
                                        val_name(dst)
                                    );
                                    let _ = writeln!(em.ir, "  fence acquire");
                                }
                                }
                            }
                            MemOrder::TsoRelease | MemOrder::SeqCst => {
                                let ainfo = align_map.inst_addr_align(b.id, inst_idx);
                                let allow_atomic = if *ty == MemType::V128 {
                                    aot_x86_ir::passes::align_provenance::can_use_rcpc3_v128_atomic(ainfo, has_rcpc3, has_lse2)
                                } else {
                                    aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(*ty, ainfo, has_rcpc_immo, has_lse2)
                                };
                                if allow_atomic {
                                    if *ty == MemType::V128 {
                                        let raw = em.next_tmp();
                                        let _ = writeln!(
                                            em.ir,
                                            "  {raw} = load atomic i128, ptr {ptr} seq_cst, align 16"
                                        );
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = bitcast i128 {raw} to <2 x i64>",
                                            val_name(dst)
                                        );
                                    } else {
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = load atomic {lty}, ptr {ptr} seq_cst, align {align}",
                                            val_name(dst)
                                        );
                                    }
                                } else {
                                    let _ = writeln!(em.ir, "  fence seq_cst");
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = load {lty}, ptr {ptr}, align 1",
                                        val_name(dst)
                                    );
                                    let _ = writeln!(em.ir, "  fence seq_cst");
                                }
                            }
                        }
                    }
                }
                X86Op::Store {
                    ty,
                    addr,
                    val,
                    prov,
                    order,
                    ..
                } => {
                    let ptr = em.emit_addr(addr);
                    let (lty, align) = llvm_mem_ty(*ty);
                    let v = val_name(*val);
                    let priv_md = if matches!(
                        prov,
                        MemProvenance::GuestStackFrame { escapes: false, .. }
                            | MemProvenance::FreshAlloc { escapes: false }
                            | MemProvenance::ThreadPrivateParam
                            | MemProvenance::ThreadLocalGs
                    ) {
                        ", !c86.tso.relaxed !99"
                    } else {
                        ""
                    };
                    match order {
                        MemOrder::Relaxed => {
                            // Unknown #106: x86-64 relaxed guest stores (including movdqu/movups) may be unaligned.
                            let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align 1{priv_md}");
                        }
                        MemOrder::TsoRelease => {
                            // Phase B3: Respect tso_delay_set/tso_smt elision (StoreBarrier::None)
                            // and cheaper StoreStore (dmb ishst) before emitting stlur/stlr.
                            let sb = tso_plan.store_barrier(b.id, inst_idx);
                            if matches!(sb, aot_x86_ir::passes::tso_delay_set::StoreBarrier::None) {
                                let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align 1");
                            } else if matches!(sb, aot_x86_ir::passes::tso_delay_set::StoreBarrier::StoreStore) {
                                let _ = writeln!(em.ir, "  fence release, !c86.tso.st_only !99");
                                let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align 1");
                            } else {
                            let ainfo = align_map.inst_addr_align(b.id, inst_idx);
                            let allow_llvm_atomic = !tso_plan.force_plain(b.id, inst_idx) && (if *ty == MemType::V128 {
                                aot_x86_ir::passes::align_provenance::can_use_rcpc3_v128_atomic(ainfo, has_rcpc3, has_lse2)
                            } else {
                                aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(*ty, ainfo, has_rcpc_immo, has_lse2)
                            });
                            let allow_asm_rcpc2 = !tso_plan.force_plain(b.id, inst_idx)
                                && !allow_llvm_atomic
                                && aot_x86_ir::passes::align_provenance::can_use_unaligned_rcpc2_asm(*ty, ainfo, has_rcpc_immo, has_lse2);
                            if allow_llvm_atomic {
                                if *ty == MemType::V128 {
                                    let raw = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {raw} = bitcast <2 x i64> {v} to i128");
                                    let _ = writeln!(
                                        em.ir,
                                        "  store atomic i128 {raw}, ptr {ptr} release, align 16"
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  store atomic {lty} {v}, ptr {ptr} release, align {align}"
                                    );
                                }
                            } else if allow_asm_rcpc2 {
                                em.emit_unaligned_stlur(*ty, addr, &v);
                            } else {
                                match tso_plan.store_barrier(b.id, inst_idx) {
                                    aot_x86_ir::passes::tso_delay_set::StoreBarrier::None => {}
                                    aot_x86_ir::passes::tso_delay_set::StoreBarrier::StoreStore => {
                                        // Phase 2B (Tier 4): emit standard LLVM fence with `!c86.tso.st_only !99`
                                        // so mid-end -O2 is not paralyzed; lowered post-O2 to `dmb ishst`.
                                        let _ = writeln!(em.ir, "  fence release, !c86.tso.st_only !99");
                                    }
                                    aot_x86_ir::passes::tso_delay_set::StoreBarrier::Full => {
                                        // Unknown #106 / #123: ARM64 stlr faults (SIGBUS) on unaligned multi-byte
                                        // addresses. fence release + align-1 store lowers to dmb ish + str (unaligned-safe).
                                        let _ = writeln!(em.ir, "  fence release");
                                    }
                                }
                                let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align 1");
                            }
                            }
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            let ainfo = align_map.inst_addr_align(b.id, inst_idx);
                            let allow_atomic = if *ty == MemType::V128 {
                                aot_x86_ir::passes::align_provenance::can_use_rcpc3_v128_atomic(ainfo, has_rcpc3, has_lse2)
                            } else {
                                aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(*ty, ainfo, has_rcpc_immo, has_lse2)
                            };
                            if allow_atomic {
                                if *ty == MemType::V128 {
                                    let raw = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {raw} = bitcast <2 x i64> {v} to i128");
                                    let _ = writeln!(
                                        em.ir,
                                        "  store atomic i128 {raw}, ptr {ptr} seq_cst, align 16"
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  store atomic {lty} {v}, ptr {ptr} seq_cst, align {align}"
                                    );
                                }
                            } else {
                                let _ = writeln!(em.ir, "  fence seq_cst");
                                let _ = writeln!(em.ir, "  store {lty} {v}, ptr {ptr}, align 1");
                                let _ = writeln!(em.ir, "  fence seq_cst");
                            }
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
                            BitOpKind::Lzcnt => {
                                let intr = format!("llvm.ctlz.{ty}");
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty}, i1 immarg)"));
                                let _ =
                                    writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {s}, i1 false)");
                            }
                            BitOpKind::Bsr => {
                                let intr = format!("llvm.ctlz.{ty}");
                                em.needed_intrinsics
                                    .insert(format!("declare {ty} @{intr}({ty}, i1 immarg)"));
                                let lz = em.next_tmp();
                                let max_bit = match width {
                                    Width::W8 => 7u32,
                                    Width::W16 => 15,
                                    Width::W32 => 31,
                                    Width::W64 | Width::W128 => 63,
                                };
                                let _ =
                                    writeln!(em.ir, "  {lz} = call {ty} @{intr}({ty} {s}, i1 false)");
                                let _ = writeln!(em.ir, "  {d} = sub {ty} {max_bit}, {lz}");
                            }
                        }
                    }
                }
                X86Op::Div {
                    signed,
                    width,
                    hi,
                    lo,
                    divisor,
                    deopt,
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let trap_bb = format!("deopt_div_{}", em.tmp_idx);
                        em.tmp_idx += 1;
                        if !*signed {
                            // Unsigned DIV: traps #DE iff divisor == 0 OR hi >= divisor (1 icmp uge!).
                            let bad = em.next_tmp();
                            local_split_idx += 1;
                            let ok_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                            let _ = writeln!(
                                em.ir,
                                "  {bad} = icmp uge {ty} {}, {}",
                                val_name(*hi),
                                val_name(*divisor)
                            );
                            let _ = writeln!(em.ir, "  br i1 {bad}, label %{trap_bb}, label %{ok_bb}");
                            let _ = writeln!(em.ir, "{ok_bb}:");
                            match width {
                                Width::W8 | Width::W16 | Width::W32 => {
                                    let (wty, sh) = match width {
                                        Width::W8 => ("i16", 8),
                                        Width::W16 => ("i32", 16),
                                        Width::W32 => ("i64", 32),
                                        _ => unreachable!(),
                                    };
                                    let hi_w = em.next_tmp();
                                    let hi_s = em.next_tmp();
                                    let lo_w = em.next_tmp();
                                    let num = em.next_tmp();
                                    let den = em.next_tmp();
                                    let q_w = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {hi_w} = zext {ty} {} to {wty}", val_name(*hi));
                                    let _ = writeln!(em.ir, "  {hi_s} = shl {wty} {hi_w}, {sh}");
                                    let _ = writeln!(em.ir, "  {lo_w} = zext {ty} {} to {wty}", val_name(*lo));
                                    let _ = writeln!(em.ir, "  {num} = or {wty} {hi_s}, {lo_w}");
                                    let _ = writeln!(em.ir, "  {den} = zext {ty} {} to {wty}", val_name(*divisor));
                                    let _ = writeln!(em.ir, "  {q_w} = udiv {wty} {num}, {den}");
                                    let _ = writeln!(em.ir, "  {} = trunc {wty} {q_w} to {ty}", val_name(dst));
                                }
                                Width::W64 | Width::W128 => {
                                    em.needed_intrinsics.insert(UDIV128_HELPER_IR.to_string());
                                    let pair = em.next_tmp();
                                    let _ = writeln!(
                                        em.ir,
                                        "  {pair} = call {{ i64, i64 }} @\"#__c86_v2_udiv128\"(i64 {}, i64 {}, i64 {})",
                                        val_name(*hi),
                                        val_name(*lo),
                                        val_name(*divisor)
                                    );
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = extractvalue {{ i64, i64 }} {pair}, 0",
                                        val_name(dst)
                                    );
                                }
                            }
                        } else {
                            // Signed IDIV: check divisor == 0 (split 1) and quotient overflow (split 2).
                            let is_zero = em.next_tmp();
                            local_split_idx += 1;
                            let div_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                            local_split_idx += 1;
                            let ok_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                            let _ = writeln!(em.ir, "  {is_zero} = icmp eq {ty} {}, 0", val_name(*divisor));
                            match width {
                                Width::W8 | Width::W16 | Width::W32 => {
                                    let (wty, sh, wmin) = match width {
                                        Width::W8 => ("i16", 8, "-32768"),
                                        Width::W16 => ("i32", 16, "-2147483648"),
                                        Width::W32 => ("i64", 32, "-9223372036854775808"),
                                        _ => unreachable!(),
                                    };
                                    let hi_w = em.next_tmp();
                                    let hi_s = em.next_tmp();
                                    let lo_w = em.next_tmp();
                                    let num = em.next_tmp();
                                    let den = em.next_tmp();
                                    let is_min = em.next_tmp();
                                    let is_m1 = em.next_tmp();
                                    let min_ovf = em.next_tmp();
                                    let pre_bad = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {hi_w} = zext {ty} {} to {wty}", val_name(*hi));
                                    let _ = writeln!(em.ir, "  {hi_s} = shl {wty} {hi_w}, {sh}");
                                    let _ = writeln!(em.ir, "  {lo_w} = zext {ty} {} to {wty}", val_name(*lo));
                                    let _ = writeln!(em.ir, "  {num} = or {wty} {hi_s}, {lo_w}");
                                    let _ = writeln!(em.ir, "  {den} = sext {ty} {} to {wty}", val_name(*divisor));
                                    let _ = writeln!(em.ir, "  {is_min} = icmp eq {wty} {num}, {wmin}");
                                    let _ = writeln!(em.ir, "  {is_m1} = icmp eq {wty} {den}, -1");
                                    let _ = writeln!(em.ir, "  {min_ovf} = and i1 {is_min}, {is_m1}");
                                    let _ = writeln!(em.ir, "  {pre_bad} = or i1 {is_zero}, {min_ovf}");
                                    let _ = writeln!(em.ir, "  br i1 {pre_bad}, label %{trap_bb}, label %{div_bb}");
                                    let _ = writeln!(em.ir, "{div_bb}:");
                                    let q_w = em.next_tmp();
                                    let q_t = em.next_tmp();
                                    let q_sext = em.next_tmp();
                                    let q_ovf = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {q_w} = sdiv {wty} {num}, {den}");
                                    let _ = writeln!(em.ir, "  {q_t} = trunc {wty} {q_w} to {ty}");
                                    let _ = writeln!(em.ir, "  {q_sext} = sext {ty} {q_t} to {wty}");
                                    let _ = writeln!(em.ir, "  {q_ovf} = icmp ne {wty} {q_sext}, {q_w}");
                                    let _ = writeln!(em.ir, "  br i1 {q_ovf}, label %{trap_bb}, label %{ok_bb}");
                                    let _ = writeln!(em.ir, "{ok_bb}:");
                                    let _ = writeln!(em.ir, "  {} = add {ty} {q_t}, 0", val_name(dst));
                                }
                                Width::W64 | Width::W128 => {
                                    em.needed_intrinsics.insert(UDIV128_HELPER_IR.to_string());
                                    em.needed_intrinsics.insert(SDIV128_CHK_HELPER_IR.to_string());
                                    let _ = writeln!(em.ir, "  br i1 {is_zero}, label %{trap_bb}, label %{div_bb}");
                                    let _ = writeln!(em.ir, "{div_bb}:");
                                    let tup = em.next_tmp();
                                    let q_v = em.next_tmp();
                                    let ovf = em.next_tmp();
                                    let _ = writeln!(
                                        em.ir,
                                        "  {tup} = call {{ i64, i64, i1 }} @\"#__c86_v2_sdiv128_chk\"(i64 {}, i64 {}, i64 {})",
                                        val_name(*hi),
                                        val_name(*lo),
                                        val_name(*divisor)
                                    );
                                    let _ = writeln!(em.ir, "  {q_v} = extractvalue {{ i64, i64, i1 }} {tup}, 0");
                                    let _ = writeln!(em.ir, "  {ovf} = extractvalue {{ i64, i64, i1 }} {tup}, 2");
                                    let _ = writeln!(em.ir, "  br i1 {ovf}, label %{trap_bb}, label %{ok_bb}");
                                    let _ = writeln!(em.ir, "{ok_bb}:");
                                    let _ = writeln!(em.ir, "  {} = add i64 {q_v}, 0", val_name(dst));
                                }
                            }
                        }

                        // Stage cold #DE trap block at end of function.
                        let slid_rip_tmp = em.next_tmp();
                        let slid_rip_ir = if let Some(anchor_base) = em.rip_anchor_base {
                            let delta = deopt.guest_rip.wrapping_sub(anchor_base) as i64;
                            format!("  {slid_rip_tmp} = add i64 %rip_anchor, {delta}\n")
                        } else {
                            format!("  {slid_rip_tmp} = add i64 %image_slide, {}\n", deopt.guest_rip as i64)
                        };
                        if opts.inline_state_deopt && has_state_ptr && v2_inner_sig.is_none() {
                            let mut flush_ir = String::new();
                            for &(gpr, v) in &deopt.live_gprs {
                                let slot = gpr as u8;
                                let p = em.next_tmp();
                                let _ = writeln!(flush_ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                let _ = writeln!(flush_ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                            }
                            let p_lo = em.next_tmp();
                            let p_hi = em.next_tmp();
                            let p_rip = em.next_tmp();
                            let _ = writeln!(flush_ir, "  {p_lo} = getelementptr inbounds i64, ptr %state, i64 18");
                            let _ = writeln!(flush_ir, "  store i64 0, ptr {p_lo}, align 8");
                            let _ = writeln!(flush_ir, "  {p_hi} = getelementptr inbounds i64, ptr %state, i64 19");
                            let _ = writeln!(flush_ir, "  store i64 0, ptr {p_hi}, align 8");
                            let _ = writeln!(flush_ir, "  {p_rip} = getelementptr inbounds i64, ptr %state, i64 20");
                            let _ = writeln!(flush_ir, "  store i64 {slid_rip_tmp}, ptr {p_rip}, align 8");
                            cold_deopt_blocks.push(format!(
                                "{trap_bb}:\n{slid_rip_ir}{flush_ir}  ret void\n"
                            ));
                        } else {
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
                            let mut flush_ir = String::new();
                            if opts.flush_state_on_deopt && has_state_ptr {
                                for &(gpr, v) in &deopt.live_gprs {
                                    let slot = gpr as u8;
                                    let p = em.next_tmp();
                                    let _ = writeln!(flush_ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                    let _ = writeln!(flush_ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                                }
                            }
                            cold_deopt_blocks.push(format!(
                                "{trap_bb}:\n{flush_ir}{slid_rip_ir}  call void @__c86_deopt_exit(i64 {slid_rip_tmp}) [ \"deopt\"({bundle}) ]\n  unreachable\n"
                            ));
                        }
                    }
                }
                X86Op::Rem {
                    signed,
                    width,
                    hi,
                    lo,
                    divisor,
                } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let rem_op = if *signed { "srem" } else { "urem" };
                        match width {
                            Width::W8 | Width::W16 | Width::W32 => {
                                let (wty, sh) = match width {
                                    Width::W8 => ("i16", 8),
                                    Width::W16 => ("i32", 16),
                                    Width::W32 => ("i64", 32),
                                    _ => unreachable!(),
                                };
                                let ext = if *signed { "sext" } else { "zext" };
                                let hi_w = em.next_tmp();
                                let hi_s = em.next_tmp();
                                let lo_w = em.next_tmp();
                                let num = em.next_tmp();
                                let den = em.next_tmp();
                                let r_w = em.next_tmp();
                                let _ = writeln!(em.ir, "  {hi_w} = zext {ty} {} to {wty}", val_name(*hi));
                                let _ = writeln!(em.ir, "  {hi_s} = shl {wty} {hi_w}, {sh}");
                                let _ = writeln!(em.ir, "  {lo_w} = zext {ty} {} to {wty}", val_name(*lo));
                                let _ = writeln!(em.ir, "  {num} = or {wty} {hi_s}, {lo_w}");
                                let _ = writeln!(em.ir, "  {den} = {ext} {ty} {} to {wty}", val_name(*divisor));
                                let _ = writeln!(em.ir, "  {r_w} = {rem_op} {wty} {num}, {den}");
                                let _ = writeln!(em.ir, "  {} = trunc {wty} {r_w} to {ty}", val_name(dst));
                            }
                            Width::W64 | Width::W128 => {
                                em.needed_intrinsics.insert(UDIV128_HELPER_IR.to_string());
                                let helper = if *signed {
                                    em.needed_intrinsics.insert(SDIV128_HELPER_IR.to_string());
                                    "\"#__c86_v2_sdiv128\""
                                } else {
                                    "\"#__c86_v2_udiv128\""
                                };
                                let pair = em.next_tmp();
                                let _ = writeln!(
                                    em.ir,
                                    "  {pair} = call {{ i64, i64 }} @{helper}(i64 {}, i64 {}, i64 {})",
                                    val_name(*hi),
                                    val_name(*lo),
                                    val_name(*divisor)
                                );
                                let _ = writeln!(
                                    em.ir,
                                    "  {} = extractvalue {{ i64, i64 }} {pair}, 1",
                                    val_name(dst)
                                );
                            }
                        }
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
                X86Op::Cpuid { leaf, subleaf } => {
                    if opts.external_cpuid_helper {
                        em.needed_intrinsics.insert("declare <4 x i32> @__c86_cpuid(i32, i32)".to_string());
                    } else {
                        em.needed_intrinsics.insert(cpuid_helper_ir(false));
                    }
                    let _ = writeln!(em.ir, "  fence seq_cst");
                    let l32 = em.next_tmp();
                    let s32 = em.next_tmp();
                    let raw = em.next_tmp();
                    let _ = writeln!(em.ir, "  {l32} = trunc i64 {} to i32", val_name(*leaf));
                    let _ = writeln!(em.ir, "  {s32} = trunc i64 {} to i32", val_name(*subleaf));
                    let _ = writeln!(em.ir, "  {raw} = call <4 x i32> @__c86_cpuid(i32 {l32}, i32 {s32})");
                    if let Some(dst) = inst.dst {
                        let _ = writeln!(em.ir, "  {} = bitcast <4 x i32> {raw} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CpuidExtract { vec, lane } => {
                    if let Some(dst) = inst.dst {
                        let v4 = em.next_tmp();
                        let e32 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v4} = bitcast <2 x i64> {} to <4 x i32>", val_name(*vec));
                        let _ = writeln!(em.ir, "  {e32} = extractelement <4 x i32> {v4}, i32 {lane}");
                        let _ = writeln!(em.ir, "  {} = zext i32 {e32} to i64", val_name(dst));
                    }
                }
                X86Op::AtomicCmpxchg {
                    width,
                    addr,
                    expected,
                    desired,
                } => {
                    let ptr = em.emit_addr(addr);
                    let ty = llvm_int_ty(*width);
                    let bytes = match width {
                        Width::W8 => 1u32,
                        Width::W16 => 2,
                        Width::W32 => 4,
                        Width::W64 | Width::W128 => 8,
                    };
                    if bytes == 1 {
                        let pair = em.next_tmp();
                        let _ = writeln!(
                            em.ir,
                            "  {pair} = cmpxchg ptr {ptr}, {ty} {}, {ty} {} seq_cst monotonic, align 1",
                            val_name(*expected),
                            val_name(*desired)
                        );
                        if let Some(dst) = inst.dst {
                            let _ = writeln!(
                                em.ir,
                                "  {} = extractvalue {{ {ty}, i1 }} {pair}, 0",
                                val_name(dst)
                            );
                        }
                    } else {
                        local_split_idx += 1;
                        let done_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                        let fast_bb = format!("{done_bb}_fast");
                        let slow_bb = format!("{done_bb}_slow");
                        let st_bb = format!("{done_bb}_st");
                        let ai = em.next_tmp();
                        let rem = em.next_tmp();
                        let is_al = em.next_tmp();
                        let pair = em.next_tmp();
                        let p_fast = em.next_tmp();
                        let p_slow = em.next_tmp();
                        let eq = em.next_tmp();
                        let _ = writeln!(em.ir, "  {ai} = ptrtoint ptr {ptr} to i64");
                        let _ = writeln!(em.ir, "  {rem} = and i64 {ai}, {}", bytes - 1);
                        let _ = writeln!(em.ir, "  {is_al} = icmp eq i64 {rem}, 0");
                        let _ = writeln!(em.ir, "  br i1 {is_al}, label %{fast_bb}, label %{slow_bb}");
                        let _ = writeln!(em.ir, "{fast_bb}:");
                        let _ = writeln!(
                            em.ir,
                            "  {pair} = cmpxchg ptr {ptr}, {ty} {}, {ty} {} seq_cst monotonic, align {bytes}",
                            val_name(*expected),
                            val_name(*desired)
                        );
                        let _ = writeln!(em.ir, "  {p_fast} = extractvalue {{ {ty}, i1 }} {pair}, 0");
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{slow_bb}:");
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  {p_slow} = load {ty}, ptr {ptr}, align 1");
                        let _ = writeln!(em.ir, "  {eq} = icmp eq {ty} {p_slow}, {}", val_name(*expected));
                        let _ = writeln!(em.ir, "  br i1 {eq}, label %{st_bb}, label %{done_bb}");
                        let _ = writeln!(em.ir, "{st_bb}:");
                        let _ = writeln!(em.ir, "  store {ty} {}, ptr {ptr}, align 1", val_name(*desired));
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{done_bb}:");
                        if let Some(dst) = inst.dst {
                            let _ = writeln!(
                                em.ir,
                                "  {} = phi {ty} [ {p_fast}, %{fast_bb} ], [ {p_slow}, %{slow_bb} ], [ {p_slow}, %{st_bb} ]",
                                val_name(dst)
                            );
                        }
                    }
                }
                X86Op::AtomicXchg { width, addr, val } => {
                    let ptr = em.emit_addr(addr);
                    let ty = llvm_int_ty(*width);
                    let bytes = match width {
                        Width::W8 => 1u32,
                        Width::W16 => 2,
                        Width::W32 => 4,
                        Width::W64 | Width::W128 => 8,
                    };
                    if bytes == 1 {
                        let out = inst.dst.map(val_name).unwrap_or_else(|| em.next_tmp());
                        let _ = writeln!(
                            em.ir,
                            "  {out} = atomicrmw xchg ptr {ptr}, {ty} {} seq_cst, align 1",
                            val_name(*val)
                        );
                    } else {
                        local_split_idx += 1;
                        let done_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                        let fast_bb = format!("{done_bb}_fast");
                        let slow_bb = format!("{done_bb}_slow");
                        let ai = em.next_tmp();
                        let rem = em.next_tmp();
                        let is_al = em.next_tmp();
                        let r_fast = em.next_tmp();
                        let r_slow = em.next_tmp();
                        let _ = writeln!(em.ir, "  {ai} = ptrtoint ptr {ptr} to i64");
                        let _ = writeln!(em.ir, "  {rem} = and i64 {ai}, {}", bytes - 1);
                        let _ = writeln!(em.ir, "  {is_al} = icmp eq i64 {rem}, 0");
                        let _ = writeln!(em.ir, "  br i1 {is_al}, label %{fast_bb}, label %{slow_bb}");
                        let _ = writeln!(em.ir, "{fast_bb}:");
                        let _ = writeln!(
                            em.ir,
                            "  {r_fast} = atomicrmw xchg ptr {ptr}, {ty} {} seq_cst, align {bytes}",
                            val_name(*val)
                        );
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{slow_bb}:");
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  {r_slow} = load {ty}, ptr {ptr}, align 1");
                        let _ = writeln!(em.ir, "  store {ty} {}, ptr {ptr}, align 1", val_name(*val));
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{done_bb}:");
                        if let Some(dst) = inst.dst {
                            let _ = writeln!(
                                em.ir,
                                "  {} = phi {ty} [ {r_fast}, %{fast_bb} ], [ {r_slow}, %{slow_bb} ]",
                                val_name(dst)
                            );
                        }
                    }
                }
                X86Op::Bzhi { width, src, index, .. } => {
                    if let Some(dst) = inst.dst {
                        let ty = llvm_int_ty(*width);
                        let w_bits = width.bits() as u64;
                        let n8 = em.next_tmp();
                        let ge = em.next_tmp();
                        let safe_n = em.next_tmp();
                        let sh = em.next_tmp();
                        let mask = em.next_tmp();
                        let masked = em.next_tmp();
                        let _ = writeln!(em.ir, "  {n8} = and {ty} {}, 255", val_name(*index));
                        let _ = writeln!(em.ir, "  {ge} = icmp uge {ty} {n8}, {w_bits}");
                        let _ = writeln!(em.ir, "  {safe_n} = select i1 {ge}, {ty} 0, {ty} {n8}");
                        let _ = writeln!(em.ir, "  {sh} = shl {ty} 1, {safe_n}");
                        let _ = writeln!(em.ir, "  {mask} = sub {ty} {sh}, 1");
                        let _ = writeln!(em.ir, "  {masked} = and {ty} {}, {mask}", val_name(*src));
                        let _ = writeln!(em.ir, "  {} = select i1 {ge}, {ty} {}, {ty} {masked}", val_name(dst), val_name(*src));
                    }
                }
                X86Op::AtomicXadd { width, addr, delta } => {
                    let ptr = em.emit_addr(addr);
                    let ty = llvm_int_ty(*width);
                    let bytes = match width {
                        Width::W8 => 1u32,
                        Width::W16 => 2,
                        Width::W32 => 4,
                        Width::W64 | Width::W128 => 8,
                    };
                    if bytes == 1 {
                        let out = inst.dst.map(val_name).unwrap_or_else(|| em.next_tmp());
                        let _ = writeln!(
                            em.ir,
                            "  {out} = atomicrmw add ptr {ptr}, {ty} {} seq_cst, align 1",
                            val_name(*delta)
                        );
                    } else {
                        local_split_idx += 1;
                        let done_bb = format!("{}_s_{}", bb_name(b.id), local_split_idx);
                        let fast_bb = format!("{done_bb}_fast");
                        let slow_bb = format!("{done_bb}_slow");
                        let ai = em.next_tmp();
                        let rem = em.next_tmp();
                        let is_al = em.next_tmp();
                        let r_fast = em.next_tmp();
                        let r_slow = em.next_tmp();
                        let nv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {ai} = ptrtoint ptr {ptr} to i64");
                        let _ = writeln!(em.ir, "  {rem} = and i64 {ai}, {}", bytes - 1);
                        let _ = writeln!(em.ir, "  {is_al} = icmp eq i64 {rem}, 0");
                        let _ = writeln!(em.ir, "  br i1 {is_al}, label %{fast_bb}, label %{slow_bb}");
                        let _ = writeln!(em.ir, "{fast_bb}:");
                        let _ = writeln!(
                            em.ir,
                            "  {r_fast} = atomicrmw add ptr {ptr}, {ty} {} seq_cst, align {bytes}",
                            val_name(*delta)
                        );
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{slow_bb}:");
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  {r_slow} = load {ty}, ptr {ptr}, align 1");
                        let _ = writeln!(em.ir, "  {nv} = add {ty} {r_slow}, {}", val_name(*delta));
                        let _ = writeln!(em.ir, "  store {ty} {nv}, ptr {ptr}, align 1");
                        let _ = writeln!(em.ir, "  fence seq_cst");
                        let _ = writeln!(em.ir, "  br label %{done_bb}");
                        let _ = writeln!(em.ir, "{done_bb}:");
                        if let Some(dst) = inst.dst {
                            let _ = writeln!(
                                em.ir,
                                "  {} = phi {ty} [ {r_fast}, %{fast_bb} ], [ {r_slow}, %{slow_bb} ]",
                                val_name(dst)
                            );
                        }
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
                            EmitMode::V2FastInner { sig } => {
                                if sig.entry_xmms.contains(x) {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = bitcast <2 x i64> %arg_xmm{} to <2 x i64>",
                                        val_name(dst),
                                        x.0
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = bitcast <2 x i64> zeroinitializer to <2 x i64>",
                                        val_name(dst)
                                    );
                                }
                            }
                            EmitMode::GuestContext { .. } => {
                                if !enable_self_tail_loop {
                                    let slot = 12 + (x.0 as usize);
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                    let _ = writeln!(em.ir, "  {} = load <2 x i64>, ptr {p}, align 16", val_name(dst));
                                }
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
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to {vty}", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to {vty}", val_name(*src_vec));
                        let _ = writeln!(em.ir, "  {s0} = extractelement {vty} {sv}, i32 0");
                        if matches!(op, FpBinOp::Sqrt) {
                            let intr = match fp_w {
                                FpWidth::F32 => "@llvm.sqrt.f32",
                                FpWidth::F64 => "@llvm.sqrt.f64",
                            };
                            em.needed_intrinsics.insert(format!("declare {sty} {intr}({sty})"));
                            let _ = writeln!(em.ir, "  {r0} = call {sty} {intr}({sty} {s0})");
                        } else if matches!(op, FpBinOp::Rcp) {
                            if matches!(mode, EmitMode::StandaloneSsa) {
                                let _ = writeln!(em.ir, "  {r0} = fdiv float 1.0, {s0}");
                            } else {
                                // Match cross86 JIT `emit_scalar_estimate` bit-for-bit on ARM64:
                                // frecpe + frecps + fmul (1 Newton-Raphson step).
                                em.needed_intrinsics.insert("declare float @llvm.aarch64.neon.frecpe.f32(float)".to_string());
                                em.needed_intrinsics.insert("declare float @llvm.aarch64.neon.frecps.f32(float, float)".to_string());
                                let est = em.next_tmp();
                                let step = em.next_tmp();
                                let _ = writeln!(em.ir, "  {est} = call float @llvm.aarch64.neon.frecpe.f32(float {s0})");
                                let _ = writeln!(em.ir, "  {step} = call float @llvm.aarch64.neon.frecps.f32(float {est}, float {s0})");
                                let _ = writeln!(em.ir, "  {r0} = fmul float {est}, {step}");
                            }
                        } else if matches!(op, FpBinOp::Rsqrt) {
                            if matches!(mode, EmitMode::StandaloneSsa) {
                                em.needed_intrinsics.insert("declare float @llvm.sqrt.f32(float)".to_string());
                                let sq = em.next_tmp();
                                let _ = writeln!(em.ir, "  {sq} = call float @llvm.sqrt.f32(float {s0})");
                                let _ = writeln!(em.ir, "  {r0} = fdiv float 1.0, {sq}");
                            } else {
                                // Match cross86 JIT `emit_scalar_estimate` bit-for-bit on ARM64:
                                // frsqrte + fmul + frsqrts + fmul (1 Newton-Raphson step).
                                em.needed_intrinsics.insert("declare float @llvm.aarch64.neon.frsqrte.f32(float)".to_string());
                                em.needed_intrinsics.insert("declare float @llvm.aarch64.neon.frsqrts.f32(float, float)".to_string());
                                let est = em.next_tmp();
                                let prod = em.next_tmp();
                                let step = em.next_tmp();
                                let _ = writeln!(em.ir, "  {est} = call float @llvm.aarch64.neon.frsqrte.f32(float {s0})");
                                let _ = writeln!(em.ir, "  {prod} = fmul float {s0}, {est}");
                                let _ = writeln!(em.ir, "  {step} = call float @llvm.aarch64.neon.frsqrts.f32(float {prod}, float {est})");
                                let _ = writeln!(em.ir, "  {r0} = fmul float {step}, {est}");
                            }
                        } else if matches!(op, FpBinOp::Min | FpBinOp::Max) {
                            let pred = if matches!(op, FpBinOp::Min) { "olt" } else { "ogt" };
                            let cmp = em.next_tmp();
                            let _ = writeln!(em.ir, "  {d0} = extractelement {vty} {dv}, i32 0");
                            let _ = writeln!(em.ir, "  {cmp} = fcmp {pred} {sty} {d0}, {s0}");
                            let _ = writeln!(em.ir, "  {r0} = select i1 {cmp}, {sty} {d0}, {sty} {s0}");
                        } else {
                            let fop = fp_binop_llvm(*op);
                            let _ = writeln!(em.ir, "  {d0} = extractelement {vty} {dv}, i32 0");
                            let _ = writeln!(em.ir, "  {r0} = {fop} {sty} {d0}, {s0}");
                        }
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
                        let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                        if matches!(op, FpBinOp::Sqrt) {
                            let intr = match fp_w {
                                FpWidth::F32 => "@llvm.sqrt.v4f32",
                                FpWidth::F64 => "@llvm.sqrt.v2f64",
                            };
                            em.needed_intrinsics.insert(format!("declare {vty} {intr}({vty})"));
                            let _ = writeln!(em.ir, "  {res} = call {vty} {intr}({vty} {rv})");
                        } else if matches!(op, FpBinOp::Rcp) {
                            if matches!(mode, EmitMode::StandaloneSsa) {
                                let _ = writeln!(em.ir, "  {res} = fdiv <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, {rv}");
                            } else {
                                em.needed_intrinsics.insert("declare <4 x float> @llvm.aarch64.neon.frecpe.v4f32(<4 x float>)".to_string());
                                em.needed_intrinsics.insert("declare <4 x float> @llvm.aarch64.neon.frecps.v4f32(<4 x float>, <4 x float>)".to_string());
                                let est = em.next_tmp();
                                let step = em.next_tmp();
                                let _ = writeln!(em.ir, "  {est} = call <4 x float> @llvm.aarch64.neon.frecpe.v4f32(<4 x float> {rv})");
                                let _ = writeln!(em.ir, "  {step} = call <4 x float> @llvm.aarch64.neon.frecps.v4f32(<4 x float> {est}, <4 x float> {rv})");
                                let _ = writeln!(em.ir, "  {res} = fmul <4 x float> {est}, {step}");
                            }
                        } else if matches!(op, FpBinOp::Rsqrt) {
                            if matches!(mode, EmitMode::StandaloneSsa) {
                                em.needed_intrinsics.insert("declare <4 x float> @llvm.sqrt.v4f32(<4 x float>)".to_string());
                                let sq = em.next_tmp();
                                let _ = writeln!(em.ir, "  {sq} = call <4 x float> @llvm.sqrt.v4f32(<4 x float> {rv})");
                                let _ = writeln!(em.ir, "  {res} = fdiv <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, {sq}");
                            } else {
                                em.needed_intrinsics.insert("declare <4 x float> @llvm.aarch64.neon.frsqrte.v4f32(<4 x float>)".to_string());
                                em.needed_intrinsics.insert("declare <4 x float> @llvm.aarch64.neon.frsqrts.v4f32(<4 x float>, <4 x float>)".to_string());
                                let est = em.next_tmp();
                                let prod = em.next_tmp();
                                let step = em.next_tmp();
                                let _ = writeln!(em.ir, "  {est} = call <4 x float> @llvm.aarch64.neon.frsqrte.v4f32(<4 x float> {rv})");
                                let _ = writeln!(em.ir, "  {prod} = fmul <4 x float> {rv}, {est}");
                                let _ = writeln!(em.ir, "  {step} = call <4 x float> @llvm.aarch64.neon.frsqrts.v4f32(<4 x float> {prod}, <4 x float> {est})");
                                let _ = writeln!(em.ir, "  {res} = fmul <4 x float> {step}, {est}");
                            }
                        } else if matches!(op, FpBinOp::Min | FpBinOp::Max) {
                            let pred = if matches!(op, FpBinOp::Min) { "olt" } else { "ogt" };
                            let bty = match fp_w {
                                FpWidth::F32 => "<4 x i1>",
                                FpWidth::F64 => "<2 x i1>",
                            };
                            let cmp = em.next_tmp();
                            let _ = writeln!(em.ir, "  {cmp} = fcmp {pred} {vty} {lv}, {rv}");
                            let _ = writeln!(em.ir, "  {res} = select {bty} {cmp}, {vty} {lv}, {vty} {rv}");
                        } else {
                            let fop = fp_binop_llvm(*op);
                            let _ = writeln!(em.ir, "  {res} = {fop} {vty} {lv}, {rv}");
                        }
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {res} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::ScalarFpCmpMask {
                    pred,
                    fp_w,
                    dst_vec,
                    src_vec,
                } => {
                    if let Some(dst) = inst.dst {
                        let (vty, sty, ivty, isty) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "float", "<4 x i32>", "i32"),
                            FpWidth::F64 => ("<2 x double>", "double", "<2 x i64>", "i64"),
                        };
                        let dv = em.next_tmp();
                        let sv = em.next_tmp();
                        let d0 = em.next_tmp();
                        let s0 = em.next_tmp();
                        let cmp = em.next_tmp();
                        let mask = em.next_tmp();
                        let div = em.next_tmp();
                        let rv = em.next_tmp();
                        let pstr = sse_fp_cmp_pred(*pred);
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to {vty}", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to {vty}", val_name(*src_vec));
                        let _ = writeln!(em.ir, "  {d0} = extractelement {vty} {dv}, i32 0");
                        let _ = writeln!(em.ir, "  {s0} = extractelement {vty} {sv}, i32 0");
                        let _ = writeln!(em.ir, "  {cmp} = fcmp {pstr} {sty} {d0}, {s0}");
                        let _ = writeln!(em.ir, "  {mask} = sext i1 {cmp} to {isty}");
                        if matches!(fp_w, FpWidth::F32) {
                            let _ = writeln!(em.ir, "  {div} = bitcast <2 x i64> {} to {ivty}", val_name(*dst_vec));
                            let _ = writeln!(em.ir, "  {rv} = insertelement {ivty} {div}, {isty} {mask}, i32 0");
                            let _ = writeln!(em.ir, "  {} = bitcast {ivty} {rv} to <2 x i64>", val_name(dst));
                        } else {
                            let _ = writeln!(em.ir, "  {} = insertelement <2 x i64> {}, i64 {mask}, i32 0", val_name(dst), val_name(*dst_vec));
                        }
                    }
                }
                X86Op::PackedFpCmpMask {
                    pred,
                    fp_w,
                    lhs,
                    rhs,
                } => {
                    if let Some(dst) = inst.dst {
                        let (vty, bty, ivty) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "<4 x i1>", "<4 x i32>"),
                            FpWidth::F64 => ("<2 x double>", "<2 x i1>", "<2 x i64>"),
                        };
                        let lv = em.next_tmp();
                        let rv = em.next_tmp();
                        let cmp = em.next_tmp();
                        let mask = em.next_tmp();
                        let pstr = sse_fp_cmp_pred(*pred);
                        let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                        let _ = writeln!(em.ir, "  {cmp} = fcmp {pstr} {vty} {lv}, {rv}");
                        if matches!(fp_w, FpWidth::F32) {
                            let _ = writeln!(em.ir, "  {mask} = sext {bty} {cmp} to {ivty}");
                            let _ = writeln!(em.ir, "  {} = bitcast {ivty} {mask} to <2 x i64>", val_name(dst));
                        } else {
                            let _ = writeln!(em.ir, "  {} = sext {bty} {cmp} to <2 x i64>", val_name(dst));
                        }
                    }
                }
                X86Op::VecBitwise { op, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        if matches!(op, VecBitOp::AndNot) {
                            let inv = em.next_tmp();
                            let _ = writeln!(
                                em.ir,
                                "  {inv} = xor <2 x i64> {}, <i64 -1, i64 -1>",
                                val_name(*lhs)
                            );
                            let _ = writeln!(
                                em.ir,
                                "  {} = and <2 x i64> {inv}, {}",
                                val_name(dst),
                                val_name(*rhs)
                            );
                        } else {
                            let bop = match op {
                                VecBitOp::Xor => "xor",
                                VecBitOp::And => "and",
                                VecBitOp::Or => "or",
                                VecBitOp::AndNot => unreachable!(),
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
                        let priv_md = if matches!(
                            prov,
                            MemProvenance::GuestStackFrame { escapes: false, .. }
                                | MemProvenance::FreshAlloc { escapes: false }
                                | MemProvenance::ThreadPrivateParam
                                | MemProvenance::ThreadLocalGs
                                | MemProvenance::ImmutableRdata { .. }
                        ) {
                            ", !c86.tso.relaxed !99"
                        } else {
                            ""
                        };
                        let sc = em.next_tmp();
                        match order {
                            MemOrder::Relaxed => {
                                let _ = writeln!(em.ir, "  {sc} = load {sty}, ptr {ptr}, align 1{inv}{priv_md}");
                            }
                            MemOrder::TsoAcquire => {
                                if tso_plan.elide_load_acquire(b.id, inst_idx) {
                                    let _ = writeln!(em.ir, "  {sc} = load {sty}, ptr {ptr}, align 1");
                                } else {
                                    let fp_mty = match fp_w { FpWidth::F32 => MemType::F32, FpWidth::F64 => MemType::F64 };
                                    if !tso_plan.force_plain(b.id, inst_idx)
                                        && aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(
                                            fp_mty,
                                            align_map.inst_addr_align(b.id, inst_idx),
                                            has_rcpc_immo,
                                            has_lse2,
                                        )
                                    {
                                        let raw = em.next_tmp();
                                        let _ = writeln!(em.ir, "  {raw} = load atomic {ity}, ptr {ptr} acquire, align {align}");
                                        let _ = writeln!(em.ir, "  {sc} = bitcast {ity} {raw} to {sty}");
                                    } else if !tso_plan.force_plain(b.id, inst_idx)
                                        && aot_x86_ir::passes::align_provenance::can_use_unaligned_rcpc2_asm(
                                            fp_mty,
                                            align_map.inst_addr_align(b.id, inst_idx),
                                            has_rcpc_immo,
                                            has_lse2,
                                        )
                                    {
                                        em.emit_unaligned_ldapur(fp_mty, addr, &sc);
                                    } else {
                                        let _ = writeln!(em.ir, "  {sc} = load {sty}, ptr {ptr}, align 1");
                                        let _ = writeln!(em.ir, "  fence acquire");
                                    }
                                }
                            }
                            MemOrder::TsoRelease | MemOrder::SeqCst => {
                                let fp_mty = match fp_w { FpWidth::F32 => MemType::F32, FpWidth::F64 => MemType::F64 };
                                if aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(
                                    fp_mty,
                                    align_map.inst_addr_align(b.id, inst_idx),
                                    has_rcpc_immo,
                                    has_lse2,
                                ) {
                                    let raw = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {raw} = load atomic {ity}, ptr {ptr} seq_cst, align {align}");
                                    let _ = writeln!(em.ir, "  {sc} = bitcast {ity} {raw} to {sty}");
                                } else {
                                    let _ = writeln!(em.ir, "  fence seq_cst");
                                    let _ = writeln!(em.ir, "  {sc} = load {sty}, ptr {ptr}, align 1");
                                    let _ = writeln!(em.ir, "  fence seq_cst");
                                }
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
                    prov,
                    order,
                    ..
                } => {
                    let ptr = em.emit_addr(addr);
                    let (vty, sty, ity, align) = match fp_w {
                        FpWidth::F32 => ("<4 x float>", "float", "i32", 4),
                        FpWidth::F64 => ("<2 x double>", "double", "i64", 8),
                    };
                    let priv_md = if matches!(
                        prov,
                        MemProvenance::GuestStackFrame { escapes: false, .. }
                            | MemProvenance::FreshAlloc { escapes: false }
                            | MemProvenance::ThreadPrivateParam
                            | MemProvenance::ThreadLocalGs
                    ) {
                        ", !c86.tso.relaxed !99"
                    } else {
                        ""
                    };
                    let vv = em.next_tmp();
                    let sc = em.next_tmp();
                    let _ = writeln!(em.ir, "  {vv} = bitcast <2 x i64> {} to {vty}", val_name(*val));
                    let _ = writeln!(em.ir, "  {sc} = extractelement {vty} {vv}, i32 0");
                    match order {
                        MemOrder::Relaxed => {
                            let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align 1{priv_md}");
                        }
                        MemOrder::TsoRelease => {
                            let sb = tso_plan.store_barrier(b.id, inst_idx);
                            if matches!(sb, aot_x86_ir::passes::tso_delay_set::StoreBarrier::None) {
                                let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align 1");
                            } else if matches!(sb, aot_x86_ir::passes::tso_delay_set::StoreBarrier::StoreStore) {
                                let _ = writeln!(em.ir, "  fence release, !c86.tso.st_only !99");
                                let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align 1");
                            } else {
                                let fp_mty = match fp_w { FpWidth::F32 => MemType::F32, FpWidth::F64 => MemType::F64 };
                                if !tso_plan.force_plain(b.id, inst_idx)
                                    && aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(
                                        fp_mty,
                                        align_map.inst_addr_align(b.id, inst_idx),
                                        has_rcpc_immo,
                                        has_lse2,
                                    )
                                {
                                    let raw = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {raw} = bitcast {sty} {sc} to {ity}");
                                    let _ = writeln!(em.ir, "  store atomic {ity} {raw}, ptr {ptr} release, align {align}");
                                } else if !tso_plan.force_plain(b.id, inst_idx)
                                    && aot_x86_ir::passes::align_provenance::can_use_unaligned_rcpc2_asm(
                                        fp_mty,
                                        align_map.inst_addr_align(b.id, inst_idx),
                                        has_rcpc_immo,
                                        has_lse2,
                                    )
                                {
                                    em.emit_unaligned_stlur(fp_mty, addr, &sc);
                                } else {
                                    let _ = writeln!(em.ir, "  fence release");
                                    let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align 1");
                                }
                            }
                        }
                        MemOrder::TsoAcquire | MemOrder::SeqCst => {
                            let fp_mty = match fp_w { FpWidth::F32 => MemType::F32, FpWidth::F64 => MemType::F64 };
                            if aot_x86_ir::passes::align_provenance::can_use_rcpc2_atomic(
                                fp_mty,
                                align_map.inst_addr_align(b.id, inst_idx),
                                has_rcpc_immo,
                                has_lse2,
                            ) {
                                let raw = em.next_tmp();
                                let _ = writeln!(em.ir, "  {raw} = bitcast {sty} {sc} to {ity}");
                                let _ = writeln!(em.ir, "  store atomic {ity} {raw}, ptr {ptr} seq_cst, align {align}");
                            } else {
                                let _ = writeln!(em.ir, "  fence seq_cst");
                                let _ = writeln!(em.ir, "  store {sty} {sc}, ptr {ptr}, align 1");
                                let _ = writeln!(em.ir, "  fence seq_cst");
                            }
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
                X86Op::X87UnaryF64 { op, src } => {
                    if let Some(dst) = inst.dst {
                        let d_in = em.next_tmp();
                        let d_out = em.next_tmp();
                        let _ = writeln!(em.ir, "  {d_in} = bitcast i64 {} to double", val_name(*src));
                        match op {
                            aot_x86_ir::X87UnaryOp::Neg => {
                                let _ = writeln!(em.ir, "  {d_out} = fneg double {d_in}");
                            }
                            aot_x86_ir::X87UnaryOp::Abs => {
                                em.needed_intrinsics.insert("declare double @llvm.fabs.f64(double)".to_string());
                                let _ = writeln!(em.ir, "  {d_out} = call double @llvm.fabs.f64(double {d_in})");
                            }
                            aot_x86_ir::X87UnaryOp::Sqrt => {
                                em.needed_intrinsics.insert("declare double @llvm.sqrt.f64(double)".to_string());
                                let _ = writeln!(em.ir, "  {d_out} = call double @llvm.sqrt.f64(double {d_in})");
                            }
                            aot_x86_ir::X87UnaryOp::Rint => {
                                em.needed_intrinsics.insert("declare double @llvm.rint.f64(double)".to_string());
                                let _ = writeln!(em.ir, "  {d_out} = call double @llvm.rint.f64(double {d_in})");
                            }
                        }
                        let _ = writeln!(em.ir, "  {} = bitcast double {d_out} to i64", val_name(dst));
                    }
                }
                X86Op::X87BinF64 { op, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        let dl = em.next_tmp();
                        let dr = em.next_tmp();
                        let d_out = em.next_tmp();
                        let _ = writeln!(em.ir, "  {dl} = bitcast i64 {} to double", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {dr} = bitcast i64 {} to double", val_name(*rhs));
                        let mop = match op {
                            FpBinOp::Add => "fadd",
                            FpBinOp::Sub => "fsub",
                            FpBinOp::Mul => "fmul",
                            FpBinOp::Div => "fdiv",
                            FpBinOp::Sqrt | FpBinOp::Rcp | FpBinOp::Rsqrt | FpBinOp::Min | FpBinOp::Max => unreachable!("X87BinF64 does not use Sqrt/Rcp/Rsqrt/Min/Max"),
                        };
                        let _ = writeln!(em.ir, "  {d_out} = {mop} double {dl}, {dr}");
                        let _ = writeln!(em.ir, "  {} = bitcast double {d_out} to i64", val_name(dst));
                    }
                }
                X86Op::X87F32ToF64(src) => {
                    if let Some(dst) = inst.dst {
                        let f32v = em.next_tmp();
                        let f64v = em.next_tmp();
                        let _ = writeln!(em.ir, "  {f32v} = bitcast i32 {} to float", val_name(*src));
                        let _ = writeln!(em.ir, "  {f64v} = fpext float {f32v} to double");
                        let _ = writeln!(em.ir, "  {} = bitcast double {f64v} to i64", val_name(dst));
                    }
                }
                X86Op::X87F64ToF32(src) => {
                    if let Some(dst) = inst.dst {
                        let f64v = em.next_tmp();
                        let f32v = em.next_tmp();
                        let _ = writeln!(em.ir, "  {f64v} = bitcast i64 {} to double", val_name(*src));
                        let _ = writeln!(em.ir, "  {f32v} = fptrunc double {f64v} to float");
                        let _ = writeln!(em.ir, "  {} = bitcast float {f32v} to i32", val_name(dst));
                    }
                }
                X86Op::X87F64ToExt80Sig(src) => {
                    if let Some(dst) = inst.dst {
                        // IEEE-754 f64 bits -> 64-bit x87 ext80 significand (with explicit integer bit):
                        // - exp == 0 && mant == 0 (zero): 0
                        // - exp == 0 && mant != 0 (subnormal): mant << ctlz(mant)
                        // - exp != 0 (normal/Inf/NaN): (1 << 63) | (mant << 11)
                        em.needed_intrinsics.insert("declare i64 @llvm.ctlz.i64(i64, i1)".to_string());
                        let sv = val_name(*src);
                        let exp_raw = em.next_tmp();
                        let exp = em.next_tmp();
                        let mant = em.next_tmp();
                        let is_exp0 = em.next_tmp();
                        let is_mant0 = em.next_tmp();
                        let norm_sh = em.next_tmp();
                        let norm_sig = em.next_tmp();
                        let lz = em.next_tmp();
                        let sub_sig = em.next_tmp();
                        let exp0_sig = em.next_tmp();
                        let _ = writeln!(em.ir, "  {exp_raw} = lshr i64 {sv}, 52");
                        let _ = writeln!(em.ir, "  {exp} = and i64 {exp_raw}, 2047");
                        let _ = writeln!(em.ir, "  {mant} = and i64 {sv}, 4503599627370495");
                        let _ = writeln!(em.ir, "  {is_exp0} = icmp eq i64 {exp}, 0");
                        let _ = writeln!(em.ir, "  {is_mant0} = icmp eq i64 {mant}, 0");
                        let _ = writeln!(em.ir, "  {norm_sh} = shl i64 {mant}, 11");
                        let _ = writeln!(em.ir, "  {norm_sig} = or i64 {norm_sh}, -9223372036854775808");
                        let _ = writeln!(em.ir, "  {lz} = call i64 @llvm.ctlz.i64(i64 {mant}, i1 false)");
                        let _ = writeln!(em.ir, "  {sub_sig} = shl i64 {mant}, {lz}");
                        let _ = writeln!(em.ir, "  {exp0_sig} = select i1 {is_mant0}, i64 0, i64 {sub_sig}");
                        let _ = writeln!(em.ir, "  {} = select i1 {is_exp0}, i64 {exp0_sig}, i64 {norm_sig}", val_name(dst));
                    }
                }
                X86Op::X87F64ToExt80Exp(src) => {
                    if let Some(dst) = inst.dst {
                        // IEEE-754 f64 bits -> 16-bit x87 ext80 (sign << 15) | biased_exp15:
                        // - exp == 0 && mant == 0 (zero): 0
                        // - exp == 0 && mant != 0 (subnormal): 15372 - ctlz(mant)
                        // - exp == 2047 (Inf/NaN): 0x7FFF (32767)
                        // - normal: exp + 15360
                        em.needed_intrinsics.insert("declare i64 @llvm.ctlz.i64(i64, i1)".to_string());
                        let sv = val_name(*src);
                        let sign64 = em.next_tmp();
                        let sign_bit = em.next_tmp();
                        let exp_raw = em.next_tmp();
                        let exp = em.next_tmp();
                        let mant = em.next_tmp();
                        let is_exp0 = em.next_tmp();
                        let is_mant0 = em.next_tmp();
                        let is_inf = em.next_tmp();
                        let norm_exp = em.next_tmp();
                        let non0_exp = em.next_tmp();
                        let lz = em.next_tmp();
                        let sub_exp = em.next_tmp();
                        let exp0_exp = em.next_tmp();
                        let final_exp = em.next_tmp();
                        let combined = em.next_tmp();
                        let _ = writeln!(em.ir, "  {sign64} = lshr i64 {sv}, 48");
                        let _ = writeln!(em.ir, "  {sign_bit} = and i64 {sign64}, 32768");
                        let _ = writeln!(em.ir, "  {exp_raw} = lshr i64 {sv}, 52");
                        let _ = writeln!(em.ir, "  {exp} = and i64 {exp_raw}, 2047");
                        let _ = writeln!(em.ir, "  {mant} = and i64 {sv}, 4503599627370495");
                        let _ = writeln!(em.ir, "  {is_exp0} = icmp eq i64 {exp}, 0");
                        let _ = writeln!(em.ir, "  {is_mant0} = icmp eq i64 {mant}, 0");
                        let _ = writeln!(em.ir, "  {is_inf} = icmp eq i64 {exp}, 2047");
                        let _ = writeln!(em.ir, "  {norm_exp} = add i64 {exp}, 15360");
                        let _ = writeln!(em.ir, "  {non0_exp} = select i1 {is_inf}, i64 32767, i64 {norm_exp}");
                        let _ = writeln!(em.ir, "  {lz} = call i64 @llvm.ctlz.i64(i64 {mant}, i1 false)");
                        let _ = writeln!(em.ir, "  {sub_exp} = sub i64 15372, {lz}");
                        let _ = writeln!(em.ir, "  {exp0_exp} = select i1 {is_mant0}, i64 0, i64 {sub_exp}");
                        let _ = writeln!(em.ir, "  {final_exp} = select i1 {is_exp0}, i64 {exp0_exp}, i64 {non0_exp}");
                        let _ = writeln!(em.ir, "  {combined} = or i64 {sign_bit}, {final_exp}");
                        let _ = writeln!(em.ir, "  {} = trunc i64 {combined} to i16", val_name(dst));
                    }
                }
                X86Op::X87SiToF64 { src_w, src } => {
                    if let Some(dst) = inst.dst {
                        let f64v = em.next_tmp();
                        let ty = llvm_int_ty(*src_w);
                        let _ = writeln!(em.ir, "  {f64v} = sitofp {ty} {} to double", val_name(*src));
                        let _ = writeln!(em.ir, "  {} = bitcast double {f64v} to i64", val_name(dst));
                    }
                }
                X86Op::X87F64ToSi { dst_w, src, truncate } => {
                    if let Some(dst) = inst.dst {
                        let f64v = em.next_tmp();
                        let _ = writeln!(em.ir, "  {f64v} = bitcast i64 {} to double", val_name(*src));
                        let fv = if *truncate {
                            f64v
                        } else {
                            em.needed_intrinsics.insert("declare double @llvm.rint.f64(double)".to_string());
                            let rv = em.next_tmp();
                            let _ = writeln!(em.ir, "  {rv} = call double @llvm.rint.f64(double {f64v})");
                            rv
                        };
                        let ty = llvm_int_ty(*dst_w);
                        let _ = writeln!(em.ir, "  {} = fptosi double {fv} to {ty}", val_name(dst));
                    }
                }
                X86Op::X87CmpF64 { .. } => {
                    // Lazy flag producer (FlagOrigin::X87Cmp): zero instructions until consumed.
                }
                X86Op::VecMoveMask { elem_bits, src } => {
                    if let Some(dst) = inst.dst {
                        let d = val_name(dst);
                        let dst_ty = llvm_int_ty(inst.dst_width.unwrap_or(Width::W32));
                        let (vty, cmp_ty, mask_ty) = match elem_bits {
                            8 => ("<16 x i8>", "<16 x i1>", "i16"),
                            32 => ("<4 x i32>", "<4 x i1>", "i4"),
                            64 => ("<2 x i64>", "<2 x i1>", "i2"),
                            _ => return Err(EmitError::UnsupportedOp(format!("VecMoveMask elem_bits={elem_bits}"))),
                        };
                        let vec_val = if *elem_bits == 64 {
                            val_name(*src)
                        } else {
                            let bc = em.next_tmp();
                            let _ = writeln!(em.ir, "  {bc} = bitcast <2 x i64> {} to {vty}", val_name(*src));
                            bc
                        };
                        let cmp = em.next_tmp();
                        let m = em.next_tmp();
                        let _ = writeln!(em.ir, "  {cmp} = icmp slt {vty} {vec_val}, zeroinitializer");
                        let _ = writeln!(em.ir, "  {m} = bitcast {cmp_ty} {cmp} to {mask_ty}");
                        let _ = writeln!(em.ir, "  {d} = zext {mask_ty} {m} to {dst_ty}");
                    }
                }
                X86Op::Bswap { width, src } => {
                    if let Some(dst) = inst.dst {
                        let d = val_name(dst);
                        let ty = llvm_int_ty(*width);
                        let intr = format!("llvm.bswap.{ty}");
                        em.needed_intrinsics.insert(format!("declare {ty} @{intr}({ty})"));
                        let _ = writeln!(em.ir, "  {d} = call {ty} @{intr}({ty} {})", val_name(*src));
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
                        let (ity, intr, lo_hex, hi_hex, sentinel) = match *width {
                            Width::W64 => (
                                "i64",
                                "@llvm.fptosi.sat.i64.f64",
                                "0xC3E0000000000000", // -2^63 exact
                                "0x43E0000000000000", // +2^63 exact
                                "-9223372036854775808",
                            ),
                            _ => (
                                "i32",
                                "@llvm.fptosi.sat.i32.f64",
                                "0xC1E0000000000000", // -2^31 exact
                                "0x41E0000000000000", // +2^31 exact
                                "-2147483648",
                            ),
                        };
                        em.needed_intrinsics.insert(format!("declare {ity} {intr}(double)"));
                        let v2d = em.next_tmp();
                        let d0 = em.next_tmp();
                        let sat = em.next_tmp();
                        let ok_lo = em.next_tmp();
                        let ok_hi = em.next_tmp();
                        let ok = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v2d} = bitcast <2 x i64> {} to <2 x double>", val_name(*src));
                        let _ = writeln!(em.ir, "  {d0} = extractelement <2 x double> {v2d}, i32 0");
                        let _ = writeln!(em.ir, "  {sat} = call {ity} {intr}(double {d0})");
                        let _ = writeln!(em.ir, "  {ok_lo} = fcmp oge double {d0}, {lo_hex}");
                        let _ = writeln!(em.ir, "  {ok_hi} = fcmp olt double {d0}, {hi_hex}");
                        let _ = writeln!(em.ir, "  {ok} = and i1 {ok_lo}, {ok_hi}");
                        let _ = writeln!(
                            em.ir,
                            "  {} = select i1 {ok}, {ity} {sat}, {ity} {sentinel}",
                            val_name(dst)
                        );
                    }
                }
                X86Op::CvtTss2Si { width, src } => {
                    if let Some(dst) = inst.dst {
                        let (ity, intr, lo_hex, hi_hex, sentinel) = match *width {
                            Width::W64 => (
                                "i64",
                                "@llvm.fptosi.sat.i64.f64",
                                "0xC3E0000000000000", // -2^63 exact
                                "0x43E0000000000000", // +2^63 exact
                                "-9223372036854775808",
                            ),
                            _ => (
                                "i32",
                                "@llvm.fptosi.sat.i32.f64",
                                "0xC1E0000000000000", // -2^31 exact
                                "0x41E0000000000000", // +2^31 exact
                                "-2147483648",
                            ),
                        };
                        em.needed_intrinsics.insert(format!("declare {ity} {intr}(double)"));
                        let v4f = em.next_tmp();
                        let f0 = em.next_tmp();
                        let d0 = em.next_tmp();
                        let sat = em.next_tmp();
                        let ok_lo = em.next_tmp();
                        let ok_hi = em.next_tmp();
                        let ok = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v4f} = bitcast <2 x i64> {} to <4 x float>", val_name(*src));
                        let _ = writeln!(em.ir, "  {f0} = extractelement <4 x float> {v4f}, i32 0");
                        let _ = writeln!(em.ir, "  {d0} = fpext float {f0} to double");
                        let _ = writeln!(em.ir, "  {sat} = call {ity} {intr}(double {d0})");
                        let _ = writeln!(em.ir, "  {ok_lo} = fcmp oge double {d0}, {lo_hex}");
                        let _ = writeln!(em.ir, "  {ok_hi} = fcmp olt double {d0}, {hi_hex}");
                        let _ = writeln!(em.ir, "  {ok} = and i1 {ok_lo}, {ok_hi}");
                        let _ = writeln!(
                            em.ir,
                            "  {} = select i1 {ok}, {ity} {sat}, {ity} {sentinel}",
                            val_name(dst)
                        );
                    }
                }
                X86Op::CvtDq2Ps { src } => {
                    if let Some(dst) = inst.dst {
                        let vi = em.next_tmp();
                        let vf = em.next_tmp();
                        let _ = writeln!(em.ir, "  {vi} = bitcast <2 x i64> {} to <4 x i32>", val_name(*src));
                        let _ = writeln!(em.ir, "  {vf} = sitofp <4 x i32> {vi} to <4 x float>");
                        let _ = writeln!(em.ir, "  {} = bitcast <4 x float> {vf} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtPd2Ps { src } => {
                    if let Some(dst) = inst.dst {
                        let vd = em.next_tmp();
                        let vf2 = em.next_tmp();
                        let vf4 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {vd} = bitcast <2 x i64> {} to <2 x double>", val_name(*src));
                        let _ = writeln!(em.ir, "  {vf2} = fptrunc <2 x double> {vd} to <2 x float>");
                        let _ = writeln!(em.ir, "  {vf4} = shufflevector <2 x float> {vf2}, <2 x float> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>");
                        let _ = writeln!(em.ir, "  {} = bitcast <4 x float> {vf4} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtDq2Pd { src } => {
                    if let Some(dst) = inst.dst {
                        let vi4 = em.next_tmp();
                        let vi2 = em.next_tmp();
                        let vd2 = em.next_tmp();
                        let _ = writeln!(em.ir, "  {vi4} = bitcast <2 x i64> {} to <4 x i32>", val_name(*src));
                        let _ = writeln!(em.ir, "  {vi2} = shufflevector <4 x i32> {vi4}, <4 x i32> poison, <2 x i32> <i32 0, i32 1>");
                        let _ = writeln!(em.ir, "  {vd2} = sitofp <2 x i32> {vi2} to <2 x double>");
                        let _ = writeln!(em.ir, "  {} = bitcast <2 x double> {vd2} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtTps2Dq { src } => {
                    if let Some(dst) = inst.dst {
                        em.needed_intrinsics.insert(
                            "declare <4 x i32> @llvm.fptosi.sat.v4i32.v4f64(<4 x double>)".to_string(),
                        );
                        let v4f = em.next_tmp();
                        let v4d = em.next_tmp();
                        let sat = em.next_tmp();
                        let ok_lo = em.next_tmp();
                        let ok_hi = em.next_tmp();
                        let ok = em.next_tmp();
                        let res = em.next_tmp();
                        let _ = writeln!(em.ir, "  {v4f} = bitcast <2 x i64> {} to <4 x float>", val_name(*src));
                        let _ = writeln!(em.ir, "  {v4d} = fpext <4 x float> {v4f} to <4 x double>");
                        let _ = writeln!(em.ir, "  {sat} = call <4 x i32> @llvm.fptosi.sat.v4i32.v4f64(<4 x double> {v4d})");
                        let _ = writeln!(em.ir, "  {ok_lo} = fcmp oge <4 x double> {v4d}, <double 0xC1E0000000000000, double 0xC1E0000000000000, double 0xC1E0000000000000, double 0xC1E0000000000000>");
                        let _ = writeln!(em.ir, "  {ok_hi} = fcmp olt <4 x double> {v4d}, <double 0x41E0000000000000, double 0x41E0000000000000, double 0x41E0000000000000, double 0x41E0000000000000>");
                        let _ = writeln!(em.ir, "  {ok} = and <4 x i1> {ok_lo}, {ok_hi}");
                        let _ = writeln!(em.ir, "  {res} = select <4 x i1> {ok}, <4 x i32> {sat}, <4 x i32> <i32 -2147483648, i32 -2147483648, i32 -2147483648, i32 -2147483648>");
                        let _ = writeln!(em.ir, "  {} = bitcast <4 x i32> {res} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecIntBin { op, elem_bits, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        let (vty, cty) = match *elem_bits {
                            8 => ("<16 x i8>", "<16 x i1>"),
                            16 => ("<8 x i16>", "<8 x i1>"),
                            32 => ("<4 x i32>", "<4 x i1>"),
                            64 => ("<2 x i64>", "<2 x i1>"),
                            _ => return Err(EmitError::UnsupportedOp(format!("VecIntBin elem_bits={elem_bits}"))),
                        };
                        match op {
                            aot_x86_ir::VecIntBinOp::Add | aot_x86_ir::VecIntBinOp::Sub => {
                                let iop = if matches!(op, aot_x86_ir::VecIntBinOp::Add) { "add" } else { "sub" };
                                if *elem_bits == 64 {
                                    let _ = writeln!(em.ir, "  {} = {iop} <2 x i64> {}, {}", val_name(dst), val_name(*lhs), val_name(*rhs));
                                } else {
                                    let lv = em.next_tmp();
                                    let rv = em.next_tmp();
                                    let res = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                                    let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                                    let _ = writeln!(em.ir, "  {res} = {iop} {vty} {lv}, {rv}");
                                    let _ = writeln!(em.ir, "  {} = bitcast {vty} {res} to <2 x i64>", val_name(dst));
                                }
                            }
                            aot_x86_ir::VecIntBinOp::CmpGt | aot_x86_ir::VecIntBinOp::CmpEq => {
                                let pred = if matches!(op, aot_x86_ir::VecIntBinOp::CmpGt) { "sgt" } else { "eq" };
                                let lv = em.next_tmp();
                                let rv = em.next_tmp();
                                let cmp = em.next_tmp();
                                let mask = em.next_tmp();
                                if *elem_bits == 64 {
                                    let _ = writeln!(em.ir, "  {cmp} = icmp {pred} <2 x i64> {}, {}", val_name(*lhs), val_name(*rhs));
                                    let _ = writeln!(em.ir, "  {} = sext <2 x i1> {cmp} to <2 x i64>", val_name(dst));
                                } else {
                                    let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                                    let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                                    let _ = writeln!(em.ir, "  {cmp} = icmp {pred} {vty} {lv}, {rv}");
                                    let _ = writeln!(em.ir, "  {mask} = sext {cty} {cmp} to {vty}");
                                    let _ = writeln!(em.ir, "  {} = bitcast {vty} {mask} to <2 x i64>", val_name(dst));
                                }
                            }
                            aot_x86_ir::VecIntBinOp::SubUsat => {
                                em.needed_intrinsics.insert("declare <16 x i8> @llvm.usub.sat.v16i8(<16 x i8>, <16 x i8>)".to_string());
                                let lv = em.next_tmp();
                                let rv = em.next_tmp();
                                let res = em.next_tmp();
                                let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to <16 x i8>", val_name(*lhs));
                                let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to <16 x i8>", val_name(*rhs));
                                let _ = writeln!(em.ir, "  {res} = call <16 x i8> @llvm.usub.sat.v16i8(<16 x i8> {lv}, <16 x i8> {rv})");
                                let _ = writeln!(em.ir, "  {} = bitcast <16 x i8> {res} to <2 x i64>", val_name(dst));
                            }
                            aot_x86_ir::VecIntBinOp::MulUdq => {
                                let ml = em.next_tmp();
                                let mr = em.next_tmp();
                                let _ = writeln!(em.ir, "  {ml} = and <2 x i64> {}, <i64 4294967295, i64 4294967295>", val_name(*lhs));
                                let _ = writeln!(em.ir, "  {mr} = and <2 x i64> {}, <i64 4294967295, i64 4294967295>", val_name(*rhs));
                                let _ = writeln!(em.ir, "  {} = mul <2 x i64> {ml}, {mr}", val_name(dst));
                            }
                            aot_x86_ir::VecIntBinOp::AvgU => {
                                // Checkpoint v62 (Unknown #197): SSE2 `PAVGB`/`PAVGW` = `(a + b + 1) >> 1`.
                                // Widening to i16/i32 and shifting right by 1 is exact for all unsigned
                                // inputs and lowers directly to ARM64 NEON `urhadd vN.16b` / `urhadd vN.8h`.
                                let (nty, wty, ones) = if *elem_bits == 8 {
                                    ("<16 x i8>", "<16 x i16>", "<i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>")
                                } else {
                                    ("<8 x i16>", "<8 x i32>", "<i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1>")
                                };
                                let lv = em.next_tmp();
                                let rv = em.next_tmp();
                                let lz = em.next_tmp();
                                let rz = em.next_tmp();
                                let s1 = em.next_tmp();
                                let s2 = em.next_tmp();
                                let sh = em.next_tmp();
                                let tr = em.next_tmp();
                                let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {nty}", val_name(*lhs));
                                let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {nty}", val_name(*rhs));
                                let _ = writeln!(em.ir, "  {lz} = zext {nty} {lv} to {wty}");
                                let _ = writeln!(em.ir, "  {rz} = zext {nty} {rv} to {wty}");
                                let _ = writeln!(em.ir, "  {s1} = add nuw {wty} {lz}, {rz}");
                                let _ = writeln!(em.ir, "  {s2} = add nuw {wty} {s1}, {ones}");
                                let _ = writeln!(em.ir, "  {sh} = lshr {wty} {s2}, {ones}");
                                let _ = writeln!(em.ir, "  {tr} = trunc {wty} {sh} to {nty}");
                                let _ = writeln!(em.ir, "  {} = bitcast {nty} {tr} to <2 x i64>", val_name(dst));
                            }
                            aot_x86_ir::VecIntBinOp::SadU8 => {
                                // Checkpoint v62 (Unknown #197): SSE2 `PSADBW` — sum of absolute unsigned
                                // byte differences per 8-byte half into two i64 lanes (upper 48 bits 0).
                                em.needed_intrinsics.insert("declare <16 x i16> @llvm.abs.v16i16(<16 x i16>, i1 immarg)".to_string());
                                em.needed_intrinsics.insert("declare i16 @llvm.vector.reduce.add.v8i16(<8 x i16>)".to_string());
                                let lv = em.next_tmp();
                                let rv = em.next_tmp();
                                let lz = em.next_tmp();
                                let rz = em.next_tmp();
                                let diff = em.next_tmp();
                                let adiff = em.next_tmp();
                                let lo8 = em.next_tmp();
                                let hi8 = em.next_tmp();
                                let slo = em.next_tmp();
                                let shi = em.next_tmp();
                                let zlo = em.next_tmp();
                                let zhi = em.next_tmp();
                                let v0 = em.next_tmp();
                                let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to <16 x i8>", val_name(*lhs));
                                let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to <16 x i8>", val_name(*rhs));
                                let _ = writeln!(em.ir, "  {lz} = zext <16 x i8> {lv} to <16 x i16>");
                                let _ = writeln!(em.ir, "  {rz} = zext <16 x i8> {rv} to <16 x i16>");
                                let _ = writeln!(em.ir, "  {diff} = sub nsw <16 x i16> {lz}, {rz}");
                                let _ = writeln!(em.ir, "  {adiff} = call <16 x i16> @llvm.abs.v16i16(<16 x i16> {diff}, i1 false)");
                                let _ = writeln!(em.ir, "  {lo8} = shufflevector <16 x i16> {adiff}, <16 x i16> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>");
                                let _ = writeln!(em.ir, "  {hi8} = shufflevector <16 x i16> {adiff}, <16 x i16> poison, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>");
                                let _ = writeln!(em.ir, "  {slo} = call i16 @llvm.vector.reduce.add.v8i16(<8 x i16> {lo8})");
                                let _ = writeln!(em.ir, "  {shi} = call i16 @llvm.vector.reduce.add.v8i16(<8 x i16> {hi8})");
                                let _ = writeln!(em.ir, "  {zlo} = zext i16 {slo} to i64");
                                let _ = writeln!(em.ir, "  {zhi} = zext i16 {shi} to i64");
                                let _ = writeln!(em.ir, "  {v0} = insertelement <2 x i64> zeroinitializer, i64 {zlo}, i32 0");
                                let _ = writeln!(em.ir, "  {} = insertelement <2 x i64> {v0}, i64 {zhi}, i32 1", val_name(dst));
                            }
                        }
                    }
                }
                X86Op::VecIntShiftVar { op, elem_bits, src, count_vec } => {
                    if let Some(dst) = inst.dst {
                        let (lanes, ety, vty) = match *elem_bits {
                            16 => (8usize, "i16", "<8 x i16>"),
                            32 => (4usize, "i32", "<4 x i32>"),
                            64 => (2usize, "i64", "<2 x i64>"),
                            _ => return Err(EmitError::UnsupportedOp(format!("VecIntShiftVar elem_bits={elem_bits}"))),
                        };
                        let sop = match op {
                            aot_x86_ir::VecShiftOp::Shl => "shl",
                            aot_x86_ir::VecShiftOp::Lshr => "lshr",
                            aot_x86_ir::VecShiftOp::Ashr => "ashr",
                        };
                        let t_cnt64 = em.next_tmp();
                        let t_ovf = em.next_tmp();
                        let t_clamped64 = em.next_tmp();
                        let t_clamped = em.next_tmp();
                        let _ = writeln!(em.ir, "  {t_cnt64} = extractelement <2 x i64> {}, i32 0", val_name(*count_vec));
                        let _ = writeln!(em.ir, "  {t_ovf} = icmp uge i64 {t_cnt64}, {}", *elem_bits);
                        let _ = writeln!(em.ir, "  {t_clamped64} = select i1 {t_ovf}, i64 {}, i64 {t_cnt64}", *elem_bits - 1);
                        if *elem_bits == 64 {
                            let _ = writeln!(em.ir, "  {t_clamped} = add i64 {t_clamped64}, 0");
                        } else {
                            let _ = writeln!(em.ir, "  {t_clamped} = trunc i64 {t_clamped64} to {ety}");
                        }
                        // Splat clamped shift count into vector of `lanes` elements.
                        let mut cur_s = em.next_tmp();
                        let _ = writeln!(em.ir, "  {cur_s} = insertelement {vty} poison, {ety} {t_clamped}, i32 0");
                        for lane_i in 1..lanes {
                            let nxt = em.next_tmp();
                            let _ = writeln!(em.ir, "  {nxt} = insertelement {vty} {cur_s}, {ety} {t_clamped}, i32 {lane_i}");
                            cur_s = nxt;
                        }
                        let t_src = em.next_tmp();
                        let t_shifted = em.next_tmp();
                        if *elem_bits == 64 {
                            let _ = writeln!(em.ir, "  {t_src} = add <2 x i64> {}, zeroinitializer", val_name(*src));
                        } else {
                            let _ = writeln!(em.ir, "  {t_src} = bitcast <2 x i64> {} to {vty}", val_name(*src));
                        }
                        let _ = writeln!(em.ir, "  {t_shifted} = {sop} {vty} {t_src}, {cur_s}");
                        let t_res = if matches!(op, aot_x86_ir::VecShiftOp::Ashr) {
                            t_shifted
                        } else {
                            let tr = em.next_tmp();
                            let _ = writeln!(em.ir, "  {tr} = select i1 {t_ovf}, {vty} zeroinitializer, {vty} {t_shifted}");
                            tr
                        };
                        if *elem_bits == 64 {
                            let _ = writeln!(em.ir, "  {} = add <2 x i64> {t_res}, zeroinitializer", val_name(dst));
                        } else {
                            let _ = writeln!(em.ir, "  {} = bitcast {vty} {t_res} to <2 x i64>", val_name(dst));
                        }
                    }
                }
                X86Op::VecInsertWord { src, val, lane } => {
                    if let Some(dst) = inst.dst {
                        let t_v = em.next_tmp();
                        let t_ins = em.next_tmp();
                        let _ = writeln!(em.ir, "  {t_v} = bitcast <2 x i64> {} to <8 x i16>", val_name(*src));
                        let _ = writeln!(em.ir, "  {t_ins} = insertelement <8 x i16> {t_v}, i16 {}, i32 {}", val_name(*val), *lane & 7);
                        let _ = writeln!(em.ir, "  {} = bitcast <8 x i16> {t_ins} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecIntShiftImm { op, elem_bits, src, count } => {
                    if let Some(dst) = inst.dst {
                        if *count >= *elem_bits && !matches!(op, aot_x86_ir::VecShiftOp::Ashr) {
                            let _ = writeln!(em.ir, "  {} = add <2 x i64> zeroinitializer, zeroinitializer", val_name(dst));
                        } else {
                            let (lanes, ety, vty) = match *elem_bits {
                                16 => (8usize, "i16", "<8 x i16>"),
                                32 => (4usize, "i32", "<4 x i32>"),
                                64 => (2usize, "i64", "<2 x i64>"),
                                _ => return Err(EmitError::UnsupportedOp(format!("VecIntShiftImm elem_bits={elem_bits}"))),
                            };
                            let eff = (*count).min(elem_bits - 1);
                            let sop = match op {
                                aot_x86_ir::VecShiftOp::Shl => "shl",
                                aot_x86_ir::VecShiftOp::Lshr => "lshr",
                                aot_x86_ir::VecShiftOp::Ashr => "ashr",
                            };
                            let splat: Vec<String> = (0..lanes).map(|_| format!("{ety} {eff}")).collect();
                            let splat_str = format!("<{}>", splat.join(", "));
                            if *elem_bits == 64 {
                                let _ = writeln!(em.ir, "  {} = {sop} <2 x i64> {}, {splat_str}", val_name(dst), val_name(*src));
                            } else {
                                let sv = em.next_tmp();
                                let res = em.next_tmp();
                                let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to {vty}", val_name(*src));
                                let _ = writeln!(em.ir, "  {res} = {sop} {vty} {sv}, {splat_str}", );
                                let _ = writeln!(em.ir, "  {} = bitcast {vty} {res} to <2 x i64>", val_name(dst));
                            }
                        }
                    }
                }
                X86Op::VecPackUsWb { lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        em.needed_intrinsics.insert("declare <8 x i16> @llvm.smax.v8i16(<8 x i16>, <8 x i16>)".to_string());
                        em.needed_intrinsics.insert("declare <8 x i16> @llvm.smin.v8i16(<8 x i16>, <8 x i16>)".to_string());
                        let l16 = em.next_tmp();
                        let r16 = em.next_tmp();
                        let l0 = em.next_tmp();
                        let l1 = em.next_tmp();
                        let r0 = em.next_tmp();
                        let r1 = em.next_tmp();
                        let l8 = em.next_tmp();
                        let r8 = em.next_tmp();
                        let comb = em.next_tmp();
                        let c255 = "<i16 255, i16 255, i16 255, i16 255, i16 255, i16 255, i16 255, i16 255>";
                        let _ = writeln!(em.ir, "  {l16} = bitcast <2 x i64> {} to <8 x i16>", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {r16} = bitcast <2 x i64> {} to <8 x i16>", val_name(*rhs));
                        let _ = writeln!(em.ir, "  {l0} = call <8 x i16> @llvm.smax.v8i16(<8 x i16> {l16}, <8 x i16> zeroinitializer)");
                        let _ = writeln!(em.ir, "  {l1} = call <8 x i16> @llvm.smin.v8i16(<8 x i16> {l0}, <8 x i16> {c255})");
                        let _ = writeln!(em.ir, "  {r0} = call <8 x i16> @llvm.smax.v8i16(<8 x i16> {r16}, <8 x i16> zeroinitializer)");
                        let _ = writeln!(em.ir, "  {r1} = call <8 x i16> @llvm.smin.v8i16(<8 x i16> {r0}, <8 x i16> {c255})");
                        let _ = writeln!(em.ir, "  {l8} = trunc <8 x i16> {l1} to <8 x i8>");
                        let _ = writeln!(em.ir, "  {r8} = trunc <8 x i16> {r1} to <8 x i8>");
                        let _ = writeln!(em.ir, "  {comb} = shufflevector <8 x i8> {l8}, <8 x i8> {r8}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>");
                        let _ = writeln!(em.ir, "  {} = bitcast <16 x i8> {comb} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecByteShift { left, src, bytes } => {
                    if let Some(dst) = inst.dst {
                        if *bytes >= 16 {
                            let _ = writeln!(em.ir, "  {} = add <2 x i64> zeroinitializer, zeroinitializer", val_name(dst));
                        } else if *bytes == 0 {
                            let _ = writeln!(em.ir, "  {} = add <2 x i64> {}, zeroinitializer", val_name(dst), val_name(*src));
                        } else {
                            let sv = em.next_tmp();
                            let sh = em.next_tmp();
                            let b = *bytes as usize;
                            let mask: Vec<String> = (0..16usize)
                                .map(|i| {
                                    let idx = if *left {
                                        if i >= b { i - b } else { 16 }
                                    } else {
                                        if i + b < 16 { i + b } else { 16 }
                                    };
                                    format!("i32 {idx}")
                                })
                                .collect();
                            let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to <16 x i8>", val_name(*src));
                            let _ = writeln!(em.ir, "  {sh} = shufflevector <16 x i8> {sv}, <16 x i8> zeroinitializer, <16 x i32> <{}>", mask.join(", "));
                            let _ = writeln!(em.ir, "  {} = bitcast <16 x i8> {sh} to <2 x i64>", val_name(dst));
                        }
                    }
                }
                X86Op::VecUnpack { elem_bits, high, lhs, rhs } => {
                    if let Some(dst) = inst.dst {
                        let (lanes, vty) = match *elem_bits {
                            8 => (16usize, "<16 x i8>"),
                            16 => (8usize, "<8 x i16>"),
                            _ => return Err(EmitError::UnsupportedOp(format!("VecUnpack elem_bits={elem_bits}"))),
                        };
                        let half = lanes / 2;
                        let base = if *high { half } else { 0 };
                        let mut mask = Vec::with_capacity(lanes);
                        for i in 0..half {
                            mask.push(format!("i32 {}", base + i));
                            mask.push(format!("i32 {}", lanes + base + i));
                        }
                        let lv = em.next_tmp();
                        let rv = em.next_tmp();
                        let sh = em.next_tmp();
                        let _ = writeln!(em.ir, "  {lv} = bitcast <2 x i64> {} to {vty}", val_name(*lhs));
                        let _ = writeln!(em.ir, "  {rv} = bitcast <2 x i64> {} to {vty}", val_name(*rhs));
                        let _ = writeln!(em.ir, "  {sh} = shufflevector {vty} {lv}, {vty} {rv}, <{lanes} x i32> <{}>", mask.join(", "));
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {sh} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::VecShuffle16 { high, src, imm8 } => {
                    if let Some(dst) = inst.dst {
                        let mut mask = Vec::with_capacity(8);
                        for k in 0..8usize {
                            let idx = if !*high {
                                if k < 4 { ((imm8 >> (2 * k)) & 3) as usize } else { k }
                            } else {
                                if k < 4 { k } else { 4 + (((imm8 >> (2 * (k - 4))) & 3) as usize) }
                            };
                            mask.push(format!("i32 {idx}"));
                        }
                        let sv = em.next_tmp();
                        let sh = em.next_tmp();
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to <8 x i16>", val_name(*src));
                        let _ = writeln!(em.ir, "  {sh} = shufflevector <8 x i16> {sv}, <8 x i16> poison, <8 x i32> <{}>", mask.join(", "));
                        let _ = writeln!(em.ir, "  {} = bitcast <8 x i16> {sh} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::Rorx { width, src, imm } => {
                    if let Some(dst) = inst.dst {
                        let (ty, mask_bits) = match width {
                            Width::W32 => ("i32", 31u8),
                            Width::W64 => ("i64", 63u8),
                            _ => return Err(EmitError::UnsupportedOp(format!("Rorx width={width:?}"))),
                        };
                        let eff = imm & mask_bits;
                        if eff == 0 {
                            let _ = writeln!(em.ir, "  {} = add {ty} {}, 0", val_name(dst), val_name(*src));
                        } else {
                            let intr = format!("llvm.fshr.{ty}");
                            em.needed_intrinsics
                                .insert(format!("declare {ty} @{intr}({ty}, {ty}, {ty})"));
                            let sv = val_name(*src);
                            let _ = writeln!(em.ir, "  {} = call {ty} @{intr}({ty} {sv}, {ty} {sv}, {ty} {eff})", val_name(dst));
                        }
                    }
                }
                X86Op::MovGprToXmm { width, src } => {
                    if let Some(dst) = inst.dst {
                        let v64 = if matches!(width, Width::W64) {
                            val_name(*src)
                        } else {
                            let z = em.next_tmp();
                            let _ = writeln!(em.ir, "  {z} = zext i32 {} to i64", val_name(*src));
                            z
                        };
                        let _ = writeln!(
                            em.ir,
                            "  {} = insertelement <2 x i64> zeroinitializer, i64 {v64}, i32 0",
                            val_name(dst)
                        );
                    }
                }
                X86Op::MovXmmToGpr { width, src } => {
                    if let Some(dst) = inst.dst {
                        if matches!(width, Width::W64) {
                            let _ = writeln!(
                                em.ir,
                                "  {} = extractelement <2 x i64> {}, i32 0",
                                val_name(dst),
                                val_name(*src)
                            );
                        } else {
                            let v4 = em.next_tmp();
                            let _ = writeln!(em.ir, "  {v4} = bitcast <2 x i64> {} to <4 x i32>", val_name(*src));
                            let _ = writeln!(em.ir, "  {} = extractelement <4 x i32> {v4}, i32 0", val_name(dst));
                        }
                    }
                }
                X86Op::CvtSs2Sd { dst_vec, src } => {
                    if let Some(dst) = inst.dst {
                        let dv = em.next_tmp();
                        let sv = em.next_tmp();
                        let s0 = em.next_tmp();
                        let d0 = em.next_tmp();
                        let rv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to <2 x double>", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to <4 x float>", val_name(*src));
                        let _ = writeln!(em.ir, "  {s0} = extractelement <4 x float> {sv}, i32 0");
                        let _ = writeln!(em.ir, "  {d0} = fpext float {s0} to double");
                        let _ = writeln!(em.ir, "  {rv} = insertelement <2 x double> {dv}, double {d0}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast <2 x double> {rv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtSd2Ss { dst_vec, src } => {
                    if let Some(dst) = inst.dst {
                        let dv = em.next_tmp();
                        let sv = em.next_tmp();
                        let s0 = em.next_tmp();
                        let f0 = em.next_tmp();
                        let rv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to <4 x float>", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {sv} = bitcast <2 x i64> {} to <2 x double>", val_name(*src));
                        let _ = writeln!(em.ir, "  {s0} = extractelement <2 x double> {sv}, i32 0");
                        let _ = writeln!(em.ir, "  {f0} = fptrunc double {s0} to float");
                        let _ = writeln!(em.ir, "  {rv} = insertelement <4 x float> {dv}, float {f0}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast <4 x float> {rv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::CvtSi2Fp { fp_w, int_w, dst_vec, src } => {
                    if let Some(dst) = inst.dst {
                        let (vty, sty) = match fp_w {
                            FpWidth::F32 => ("<4 x float>", "float"),
                            FpWidth::F64 => ("<2 x double>", "double"),
                        };
                        let ity = llvm_int_ty(*int_w);
                        let dv = em.next_tmp();
                        let f0 = em.next_tmp();
                        let rv = em.next_tmp();
                        let _ = writeln!(em.ir, "  {dv} = bitcast <2 x i64> {} to {vty}", val_name(*dst_vec));
                        let _ = writeln!(em.ir, "  {f0} = sitofp {ity} {} to {sty}", val_name(*src));
                        let _ = writeln!(em.ir, "  {rv} = insertelement {vty} {dv}, {sty} {f0}, i32 0");
                        let _ = writeln!(em.ir, "  {} = bitcast {vty} {rv} to <2 x i64>", val_name(dst));
                    }
                }
                X86Op::RepStos { elem_w: Width::W8, dst, val, count, df_zero: true } => {
                    em.needed_intrinsics.insert(REP_STOSB_HELPER_IR.to_string());
                    if opts.tso_memop_fences {
                        let _ = writeln!(em.ir, "  fence release");
                    }
                    let _ = writeln!(
                        em.ir,
                        "  call fastcc void @__c86_v2_rep_stosb(i64 {}, i8 {}, i64 {})",
                        val_name(*dst),
                        val_name(*val),
                        val_name(*count)
                    );
                    // Store-only RepStos does not require trailing fence acquire under x86-TSO.
                }
                X86Op::RepStos { elem_w: Width::W32, dst, val, count, df_zero: true } => {
                    em.needed_intrinsics.insert(REP_STOSD_HELPER_IR.to_string());
                    if opts.tso_memop_fences {
                        let _ = writeln!(em.ir, "  fence release");
                    }
                    let _ = writeln!(
                        em.ir,
                        "  call fastcc void @__c86_v2_rep_stosd(i64 {}, i32 {}, i64 {})",
                        val_name(*dst),
                        val_name(*val),
                        val_name(*count)
                    );
                    // Store-only RepStos does not require trailing fence acquire under x86-TSO.
                }
                X86Op::RepStos { elem_w: Width::W64, dst, val, count, df_zero: true } => {
                    em.needed_intrinsics.insert(REP_STOSQ_HELPER_IR.to_string());
                    if opts.tso_memop_fences {
                        let _ = writeln!(em.ir, "  fence release");
                    }
                    let _ = writeln!(
                        em.ir,
                        "  call fastcc void @__c86_v2_rep_stosq(i64 {}, i64 {}, i64 {})",
                        val_name(*dst),
                        val_name(*val),
                        val_name(*count)
                    );
                    // Store-only RepStos does not require trailing fence acquire under x86-TSO.
                }
                X86Op::RepMovs { elem_w, dst, src, count, df_zero: true } => {
                    let (helper_ir, helper_name) = match elem_w {
                        Width::W8 => (REP_MOVSB_HELPER_IR, "@__c86_v2_rep_movsb"),
                        Width::W16 => (REP_MOVSW_HELPER_IR, "@__c86_v2_rep_movsw"),
                        Width::W32 => (REP_MOVSD_HELPER_IR, "@__c86_v2_rep_movsd"),
                        Width::W64 => (REP_MOVSQ_HELPER_IR, "@__c86_v2_rep_movsq"),
                        other => {
                            return Err(EmitError::UnsupportedOp(format!("RepMovs({other:?})")));
                        }
                    };
                    em.needed_intrinsics.insert(helper_ir.to_string());
                    if opts.tso_memop_fences {
                        let _ = writeln!(em.ir, "  fence release");
                    }
                    let _ = writeln!(
                        em.ir,
                        "  call fastcc void {helper_name}(i64 {}, i64 {}, i64 {})",
                        val_name(*dst),
                        val_name(*src),
                        val_name(*count)
                    );
                    if opts.tso_memop_fences {
                        let _ = writeln!(em.ir, "  fence acquire");
                    }
                }
                X86Op::RepScas { elem_w: Width::W8, rep_ne, dst, val, count, df_zero: true } => {
                    em.needed_intrinsics.insert(REP_SCASB_HELPER_IR.to_string());
                    let rn = if *rep_ne { "true" } else { "false" };
                    if let Some(d) = inst.dst {
                        let _ = writeln!(
                            em.ir,
                            "  {} = call fastcc i64 @__c86_v2_rep_scasb(i64 {}, i8 {}, i64 {}, i1 {rn})",
                            val_name(d),
                            val_name(*dst),
                            val_name(*val),
                            val_name(*count)
                        );
                        if opts.tso_memop_fences {
                            let _ = writeln!(em.ir, "  fence acquire");
                        }
                    }
                }
                X86Op::CallDirect { target_va, next_rip, in_gprs, in_xmms } => {
                    let tok = inst.dst.unwrap();
                    let pre_gprs: BTreeMap<Gpr, ValueId> = in_gprs.iter().copied().collect();
                    let pre_xmms: BTreeMap<Xmm, ValueId> = in_xmms.iter().copied().collect();
                    let rsp_pre = pre_gprs[&Gpr::Rsp];
                    let rsp_call = em.next_tmp();
                    let _ = writeln!(em.ir, "  {rsp_call} = sub i64 {}, 8", val_name(rsp_pre));
                    if let Some(callee) = v2_fast_callees.get(target_va).filter(|c| !opts.single_thread_guarded || !c.clobbers_state) {
                        if opts.external_v2_fast_abi && callee.is_cross_shard_eligible() {
                            em.needed_intrinsics.insert(callee.declare_fast_ir());
                        }
                        let callee_ir_sym = callee.ir_sym(opts.external_v2_fast_abi);
                        let mut cargs: Vec<String> = Vec::new();
                        if callee.needs_state {
                            cargs.push("ptr %state".to_string());
                        }
                        for &g in &callee.entry_gprs {
                            if g == Gpr::Rsp {
                                cargs.push(format!("i64 {rsp_call}"));
                            } else if let Some(&gv) = pre_gprs.get(&g).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                cargs.push(format!("i64 {}", val_name(gv)));
                            } else if v2_inner_sig.map_or(false, |s| s.entry_gprs.contains(&g)) {
                                cargs.push(format!("i64 {}", Emitter::gpr_arg_name(g)));
                            } else if has_state_ptr {
                                let gp = em.next_tmp();
                                let gv = em.next_tmp();
                                let _ = writeln!(em.ir, "  {gp} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  {gv} = load i64, ptr {gp}, align 8");
                                cargs.push(format!("i64 {gv}"));
                            } else {
                                cargs.push("i64 0".to_string());
                            }
                        }
                        for &x in &callee.entry_xmms {
                            if let Some(&xv) = pre_xmms.get(&x).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                cargs.push(format!("<2 x i64> {}", val_name(xv)));
                            } else if v2_inner_sig.map_or(false, |s| s.entry_xmms.contains(&x)) {
                                // Unknown #151: Untouched pass-through XMM forwarded from V2FastInner entry.
                                cargs.push(format!("<2 x i64> %arg_xmm{}", x.0));
                            } else if has_state_ptr {
                                // Unknown #151: Untouched pass-through XMM still live in `%state`.
                                let slot = 12 + (x.0 as usize);
                                let xp = em.next_tmp();
                                let xv = em.next_tmp();
                                let _ = writeln!(em.ir, "  {xp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {xv} = load <2 x i64>, ptr {xp}, align 16");
                                cargs.push(format!("<2 x i64> {xv}"));
                            } else {
                                cargs.push("<2 x i64> zeroinitializer".to_string());
                            }
                        }
                        let rty = callee.ret_ty();
                        let res_var = em.next_tmp();
                        // Unknown #133A: prevent cross-page _v2 inlining so SMC patching on a
                        // callee's 4 KiB page cannot leave a stale inlined copy inside a caller
                        // executing on a different guest page.
                        let cross_page = !fast_abi::is_same_guest_page_span(
                            caller_page_span,
                            callee.guest_page_span(),
                        );
                        let guard_smc = cross_page && !opts.allow_cross_page_v2_inlining && !callee.is_small_smc_inlineable(opts.cross_page_inline_max_bytes);
                        let call_attrs = if guard_smc { " noinline" } else { "" };
                        // Checkpoint v50 (P1.1 Part 2A): `clobbers_state` `_v2fast` callees leave
                        // untouched XMMs in `%state` instead of taking all 16 XMMs as `fastcc` args.
                        // Flush any caller-modified XMM not in `callee.entry_xmms` to `%state` first
                        // (saving/restoring the outer slot if we are ourselves inside `V2FastInner`).
                        let mut saved_fast_xmms = SavedV2StateSlots::default();
                        if callee.clobbers_state && has_state_ptr {
                            // Checkpoint v52 (P0-C / T070): A `clobbers_state` `_v2fast` callee can
                            // invoke `@__c86_ext_call`, trigger a Windows exception/VEH/SEH/longjmp,
                            // and bail out to JIT. When JIT resumes inside the callee and executes
                            // `ret`, it pops the caller's return address from `[rsp_call]`, so we
                            // MUST push the slid return RIP before calling `callee`.
                            let ra_v = em.emit_rip_va(*next_rip);
                            let ra_p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {ra_p} = inttoptr i64 {rsp_call} to ptr");
                            let _ = writeln!(em.ir, "  store i64 {ra_v}, ptr {ra_p}, align 8");
                            // Checkpoint v52 (Bug #1): Save ALL Win64 volatiles and ALL
                            // `callee.out_*` slots (including those in `sig.out_*`) so multi-call
                            // `V2FastInner` functions never clobber omitted passthrough registers
                            // in `%state` between Call #1 and Call #2.
                            if v2_inner_sig.is_some() {
                                saved_fast_xmms.save_gpr_slot(&mut em, Gpr::Rsp);
                                saved_fast_xmms.save_all_volatiles(&mut em);
                                for &g in &callee.out_gprs {
                                    saved_fast_xmms.save_gpr_slot(&mut em, g);
                                }
                                for &x in &callee.out_xmms {
                                    saved_fast_xmms.save_xmm_slot(&mut em, x);
                                }
                            }
                            for &(g, v) in in_gprs {
                                if g == Gpr::Rsp
                                    || callee.entry_gprs.contains(&g)
                                    || omitted_v2_entry_vals.contains(&v)
                                    || cur_sync.get_gpr(g) == Some(v)
                                {
                                    continue;
                                }
                                if v2_inner_sig.is_some() {
                                    saved_fast_xmms.save_gpr_slot(&mut em, g);
                                }
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                            }
                            for &(x, v) in in_xmms {
                                if callee.entry_xmms.contains(&x)
                                    || omitted_v2_entry_vals.contains(&v)
                                    || cur_sync.get_xmm(x) == Some(v)
                                {
                                    continue;
                                }
                                if v2_inner_sig.is_some() {
                                    saved_fast_xmms.save_xmm_slot(&mut em, x);
                                }
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                            }
                            if let Some(sig) = v2_inner_sig {
                                // Checkpoint v55 (Bug #1): Flush untouched `sig.entry_xmms` omitted
                                // from `in_xmms` so `callee` never reads stale `%state[x]`.
                                for &x in &sig.entry_xmms {
                                    if callee.entry_xmms.contains(&x) || in_xmms.iter().any(|&(ix, _)| ix == x) {
                                        continue;
                                    }
                                    saved_fast_xmms.save_xmm_slot(&mut em, x);
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                    let _ = writeln!(em.ir, "  store <2 x i64> %arg_xmm{}, ptr {p}, align 16", x.0);
                                }
                            }
                        }
                        let eh_site = opts.eh_spec.as_ref().and_then(|eh| eh.find_site(inst.guest_rip).map(|s| (eh, s)));
                        if guard_smc && has_state_ptr {
                            // Unknown #133C: guard cross-page _v2fast calls with a lightweight
                            // runtime `smc_epoch == 0` check (MiniGuestState slot 23 = offset 0xb8).
                            // When SMC invalidates any page in this module, `smc_epoch` becomes >0
                            // and in-flight callers divert cleanly to `@__c86_ext_call` -> JIT.
                            em.needed_intrinsics.insert("declare void @__c86_ext_call(i64, ptr)".to_string());
                            local_split_idx += 1;
                            let cont_lbl = format!("{}_s_{local_split_idx}", bb_name(b.id));
                            let smc_tag = format!("{}_{local_split_idx}", b.id.0);
                            let chk_lbl = format!("smc_chk_{smc_tag}");
                            let fast_lbl = format!("smc_fast_{smc_tag}");
                            let slow_lbl = format!("smc_slow_{smc_tag}");

                            let _ = writeln!(em.ir, "  br i1 %smc_has, label %{chk_lbl}, label %{fast_lbl}");

                            let _ = writeln!(em.ir, "{chk_lbl}:");
                            let smc_p = em.next_tmp();
                            let smc_val = em.next_tmp();
                            let smc_ok = em.next_tmp();
                            let _ = writeln!(em.ir, "  {smc_p} = inttoptr i64 %smc_ptr_i to ptr");
                            let _ = writeln!(em.ir, "  {smc_val} = load atomic i64, ptr {smc_p} monotonic, align 8");
                            if opts.single_thread_guarded {
                                let _ = writeln!(em.ir, "  {smc_ok} = icmp eq i64 {smc_val}, 0");
                            } else {
                                let smc_low = em.next_tmp();
                                let _ = writeln!(em.ir, "  {smc_low} = trunc i64 {smc_val} to i32");
                                let _ = writeln!(em.ir, "  {smc_ok} = icmp eq i32 {smc_low}, 0");
                            }
                            let _ = writeln!(em.ir, "  br i1 {smc_ok}, label %{fast_lbl}, label %{slow_lbl}, !prof !98");

                            let res_fast = em.next_tmp();
                            let res_slow = em.next_tmp();
                            let lpad_lbl_opt = eh_site.map(|_| format!("eh_lpad_{}_s_{local_split_idx}", b.id.0));

                            // Fast path: direct _v2fast call
                            let _ = writeln!(em.ir, "{fast_lbl}:");
                            if let Some(lpad_lbl) = &lpad_lbl_opt {
                                if rty == "void" {
                                    let _ = writeln!(
                                        em.ir,
                                        "  invoke fastcc void @\"{callee_ir_sym}\"({}){call_attrs} to label %{cont_lbl} unwind label %{lpad_lbl}",
                                        cargs.join(", ")
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {res_fast} = invoke fastcc {rty} @\"{callee_ir_sym}\"({}){call_attrs} to label %{cont_lbl} unwind label %{lpad_lbl}",
                                        cargs.join(", ")
                                    );
                                }
                            } else {
                                if rty == "void" {
                                    let _ = writeln!(
                                        em.ir,
                                        "  call fastcc void @\"{callee_ir_sym}\"({}){call_attrs}",
                                        cargs.join(", ")
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {res_fast} = call fastcc {rty} @\"{callee_ir_sym}\"({}){call_attrs}",
                                        cargs.join(", ")
                                    );
                                }
                                let _ = writeln!(em.ir, "  br label %{cont_lbl}");
                            }

                            // Unknown #137 / #149: Spill modified regs to %state (saving & restoring outer
                            // %state slots when inside V2FastInner), then call shared per-output-shape
                            // `cold noinline` tail thunk (only ~5-10 unique thunks per shard!).
                            let _ = writeln!(em.ir, "{slow_lbl}:");
                            let mut saved_slow = SavedV2StateSlots::default();
                            if v2_inner_sig.is_some() {
                                saved_slow.save_gpr_slot(&mut em, Gpr::Rsp);
                                saved_slow.save_all_volatiles(&mut em);
                            }
                            for &(g, v) in in_gprs {
                                if g == Gpr::Rsp || omitted_v2_entry_vals.contains(&v) || cur_sync.get_gpr(g) == Some(v) {
                                    continue;
                                }
                                if v2_inner_sig.is_some() {
                                    saved_slow.save_gpr_slot(&mut em, g);
                                }
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                            }
                            for &(x, v) in in_xmms {
                                if omitted_v2_entry_vals.contains(&v) || cur_sync.get_xmm(x) == Some(v) {
                                    continue;
                                }
                                if v2_inner_sig.is_some() {
                                    saved_slow.save_xmm_slot(&mut em, x);
                                }
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                            }
                            if let Some(sig) = v2_inner_sig {
                                for &x in &sig.entry_xmms {
                                    if in_xmms.iter().any(|&(ix, _)| ix == x) {
                                        continue;
                                    }
                                    saved_slow.save_xmm_slot(&mut em, x);
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                    let _ = writeln!(em.ir, "  store <2 x i64> %arg_xmm{}, ptr {p}, align 16", x.0);
                                }
                            }
                            let ra_v = em.emit_rip_va(*next_rip);
                            let tgt = em.emit_rip_va(*target_va);
                            let thunk_args: Vec<String> = vec![
                                "ptr %state".to_string(),
                                format!("i64 {tgt}"),
                                format!("i64 {ra_v}"),
                                format!("i64 {rsp_call}"),
                            ];
                            let (thunk_sym, thunk_ir) = build_smc_slow_thunk_ir(
                                &callee.out_gprs,
                                &callee.out_xmms,
                                &rty,
                            );
                            em.needed_intrinsics.insert(thunk_ir);
                            let mut slow_phi_pred = slow_lbl.clone();
                            let slow_lpad_lbl_opt = if !saved_slow.is_empty() {
                                lpad_lbl_opt.as_ref().map(|_| format!("eh_lpad_slow_{}_s_{local_split_idx}", b.id.0))
                            } else {
                                None
                            };
                            if let Some(lpad_lbl) = &lpad_lbl_opt {
                                if !saved_slow.is_empty() {
                                    let slow_ret_lbl = format!("smc_slow_ret_{smc_tag}");
                                    let slow_lpad_lbl = slow_lpad_lbl_opt.as_ref().unwrap();
                                    if rty == "void" {
                                        let _ = writeln!(
                                            em.ir,
                                            "  invoke fastcc void {thunk_sym}({}) to label %{slow_ret_lbl} unwind label %{slow_lpad_lbl}",
                                            thunk_args.join(", ")
                                        );
                                    } else {
                                        let _ = writeln!(
                                            em.ir,
                                            "  {res_slow} = invoke fastcc {rty} {thunk_sym}({}) to label %{slow_ret_lbl} unwind label %{slow_lpad_lbl}",
                                            thunk_args.join(", ")
                                        );
                                    }
                                    let _ = writeln!(em.ir, "{slow_ret_lbl}:");
                                    saved_slow.emit_restore(&mut em);
                                    let _ = writeln!(em.ir, "  br label %{cont_lbl}");
                                    slow_phi_pred = slow_ret_lbl;
                                } else if rty == "void" {
                                    let _ = writeln!(
                                        em.ir,
                                        "  invoke fastcc void {thunk_sym}({}) to label %{cont_lbl} unwind label %{lpad_lbl}",
                                        thunk_args.join(", ")
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {res_slow} = invoke fastcc {rty} {thunk_sym}({}) to label %{cont_lbl} unwind label %{lpad_lbl}",
                                        thunk_args.join(", ")
                                    );
                                }
                            } else {
                                if rty == "void" {
                                    let _ = writeln!(
                                        em.ir,
                                        "  call fastcc void {thunk_sym}({}) cold",
                                        thunk_args.join(", ")
                                    );
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {res_slow} = call fastcc {rty} {thunk_sym}({}) cold",
                                        thunk_args.join(", ")
                                    );
                                }
                                saved_slow.emit_restore(&mut em);
                                let _ = writeln!(em.ir, "  br label %{cont_lbl}");
                            }

                            let _ = writeln!(em.ir, "{cont_lbl}:");
                            if rty != "void" {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = phi {rty} [ {res_fast}, %{fast_lbl} ], [ {res_slow}, %{slow_phi_pred} ]"
                                );
                            }

                            if let Some((eh, site)) = eh_site {
                                let emit_lpad = |lpad_lbl: &str, eh_tag: &str, restore_slow: bool, em: &mut Emitter| -> String {
                                    let mut lp = String::new();
                                    let _ = writeln!(lp, "{lpad_lbl}:");
                                    if eh.personality.uses_win_funclet() {
                                        let _ = writeln!(lp, "  %eh_pad_{eh_tag} = cleanuppad within none []");
                                        if restore_slow {
                                            saved_slow.emit_restore_into(&mut lp, em);
                                        }
                                        saved_fast_xmms.emit_restore_into(&mut lp, em);
                                        let _ = writeln!(lp, "  cleanupret from %eh_pad_{eh_tag} unwind to caller");
                                    } else {
                                        let clause = if site.is_cleanup_only { "cleanup" } else { "catch ptr null" };
                                        let _ = writeln!(lp, "  %eh_v_{eh_tag} = landingpad {{ ptr, i32 }} {clause}");
                                        if restore_slow {
                                            saved_slow.emit_restore_into(&mut lp, em);
                                        }
                                        saved_fast_xmms.emit_restore_into(&mut lp, em);
                                        if site.landing_pad_va != 0 && has_state_ptr {
                                            em.needs_deopt_decl = true;
                                            let _ = writeln!(lp, "  %eh_exc_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 0");
                                            let _ = writeln!(lp, "  %eh_sel_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 1");
                                            let _ = writeln!(lp, "  %eh_exc64_{eh_tag} = ptrtoint ptr %eh_exc_{eh_tag} to i64");
                                            let _ = writeln!(lp, "  %eh_sel64_{eh_tag} = zext i32 %eh_sel_{eh_tag} to i64");
                                            let _ = writeln!(lp, "  store i64 %eh_exc64_{eh_tag}, ptr %state, align 8");
                                            let _ = writeln!(lp, "  %eh_prdx_{eh_tag} = getelementptr inbounds i64, ptr %state, i64 2");
                                            let _ = writeln!(lp, "  store i64 %eh_sel64_{eh_tag}, ptr %eh_prdx_{eh_tag}, align 8");
                                            if let Some(anchor_base) = em.rip_anchor_base {
                                                let delta = site.landing_pad_va.wrapping_sub(anchor_base) as i64;
                                                let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %rip_anchor, {delta}");
                                            } else {
                                                let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %image_slide, {}", site.landing_pad_va as i64);
                                            }
                                            let _ = writeln!(lp, "  call void @__c86_deopt_exit(i64 %eh_rip_{eh_tag}) [ \"deopt\"(i64 0) ]");
                                            let _ = writeln!(lp, "  unreachable");
                                        } else {
                                            let _ = writeln!(lp, "  resume {{ ptr, i32 }} %eh_v_{eh_tag}");
                                        }
                                    }
                                    lp
                                };
                                let eh_tag = format!("{}_{local_split_idx}", b.id.0);
                                let lpad_lbl = lpad_lbl_opt.as_ref().unwrap();
                                cold_deopt_blocks.push(emit_lpad(lpad_lbl, &eh_tag, false, &mut em));
                                if let Some(slow_lpad_lbl) = &slow_lpad_lbl_opt {
                                    let slow_eh_tag = format!("slow_{}_{local_split_idx}", b.id.0);
                                    cold_deopt_blocks.push(emit_lpad(slow_lpad_lbl, &slow_eh_tag, true, &mut em));
                                }
                            }
                        } else if let Some((eh, site)) = eh_site {
                            local_split_idx += 1;
                            let cont_lbl = format!("{}_s_{local_split_idx}", bb_name(b.id));
                            let eh_tag = format!("{}_{local_split_idx}", b.id.0);
                            let lpad_lbl = format!("eh_lpad_{}_s_{local_split_idx}", b.id.0);
                            if rty == "void" {
                                let _ = writeln!(
                                    em.ir,
                                    "  invoke fastcc void @\"{callee_ir_sym}\"({}){call_attrs} to label %{cont_lbl} unwind label %{lpad_lbl}",
                                    cargs.join(", ")
                                );
                            } else {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = invoke fastcc {rty} @\"{callee_ir_sym}\"({}){call_attrs} to label %{cont_lbl} unwind label %{lpad_lbl}",
                                    cargs.join(", ")
                                );
                            }
                            let _ = writeln!(em.ir, "{cont_lbl}:");
                            let mut lp = String::new();
                            let _ = writeln!(lp, "{lpad_lbl}:");
                            if eh.personality.uses_win_funclet() {
                                let _ = writeln!(lp, "  %eh_pad_{eh_tag} = cleanuppad within none []");
                                saved_fast_xmms.emit_restore_into(&mut lp, &mut em);
                                let _ = writeln!(lp, "  cleanupret from %eh_pad_{eh_tag} unwind to caller");
                            } else {
                                let clause = if site.is_cleanup_only { "cleanup" } else { "catch ptr null" };
                                let _ = writeln!(lp, "  %eh_v_{eh_tag} = landingpad {{ ptr, i32 }} {clause}");
                                saved_fast_xmms.emit_restore_into(&mut lp, &mut em);
                                if site.landing_pad_va != 0 && has_state_ptr {
                                    em.needs_deopt_decl = true;
                                    let _ = writeln!(lp, "  %eh_exc_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 0");
                                    let _ = writeln!(lp, "  %eh_sel_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 1");
                                    let _ = writeln!(lp, "  %eh_exc64_{eh_tag} = ptrtoint ptr %eh_exc_{eh_tag} to i64");
                                    let _ = writeln!(lp, "  %eh_sel64_{eh_tag} = zext i32 %eh_sel_{eh_tag} to i64");
                                    let _ = writeln!(lp, "  store i64 %eh_exc64_{eh_tag}, ptr %state, align 8");
                                    let _ = writeln!(lp, "  %eh_prdx_{eh_tag} = getelementptr inbounds i64, ptr %state, i64 2");
                                    let _ = writeln!(lp, "  store i64 %eh_sel64_{eh_tag}, ptr %eh_prdx_{eh_tag}, align 8");
                                    if let Some(anchor_base) = em.rip_anchor_base {
                                            let delta = site.landing_pad_va.wrapping_sub(anchor_base) as i64;
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %rip_anchor, {delta}");
                                        } else {
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %image_slide, {}", site.landing_pad_va as i64);
                                        }
                                        let _ = writeln!(lp, "  call void @__c86_deopt_exit(i64 %eh_rip_{eh_tag}) [ \"deopt\"(i64 0) ]");
                                    let _ = writeln!(lp, "  unreachable");
                                } else {
                                    let _ = writeln!(lp, "  resume {{ ptr, i32 }} %eh_v_{eh_tag}");
                                }
                            }
                            cold_deopt_blocks.push(lp);
                        } else if rty == "void" {
                            let _ = writeln!(
                                em.ir,
                                "  call fastcc void @\"{callee_ir_sym}\"({}){call_attrs}",
                                cargs.join(", ")
                            );
                        } else {
                            let _ = writeln!(
                                em.ir,
                                "  {res_var} = call fastcc {rty} @\"{callee_ir_sym}\"({}){call_attrs}",
                                cargs.join(", ")
                            );
                        }
                        if !saved_fast_xmms.is_empty() {
                            saved_fast_xmms.emit_restore(&mut em);
                        }
                        let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(tok));
                        em.call_sources.insert(
                            tok,
                            CallResultSource::FromFastStruct {
                                res_var,
                                ret_ty: rty,
                                out_gprs: callee.out_gprs.clone(),
                                out_xmms: callee.out_xmms.clone(),
                                pre_gprs,
                                pre_xmms,
                            },
                        );
                    } else if let Some(&memop) = inline_memop_calls.get(&tok) {
                        let rcx_v = in_gprs.iter().find(|(g, _)| *g == Gpr::Rcx).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        let rdx_v = in_gprs.iter().find(|(g, _)| *g == Gpr::Rdx).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        let r8_v = in_gprs.iter().find(|(g, _)| *g == Gpr::R8).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        em.needed_intrinsics.insert(memop.helper_ir());
                        if opts.tso_memop_fences {
                            let _ = writeln!(em.ir, "  fence release");
                        }
                        let res_var = em.next_tmp();
                        match memop.arity() {
                            1 => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v})",
                                    memop.sym_name()
                                );
                            }
                            2 => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v}, i64 {rdx_v})",
                                    memop.sym_name()
                                );
                            }
                            _ => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v}, i64 {rdx_v}, i64 {r8_v})",
                                    memop.sym_name()
                                );
                            }
                        }
                        if opts.tso_memop_fences {
                            let _ = writeln!(em.ir, "  fence acquire");
                        }
                        let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(tok));
                        let pre_gprs: BTreeMap<Gpr, ValueId> = in_gprs.iter().copied().collect();
                        let pre_xmms: BTreeMap<Xmm, ValueId> = in_xmms.iter().copied().collect();
                        em.call_sources.insert(
                            tok,
                            CallResultSource::FromFastStruct {
                                res_var,
                                ret_ty: "i64".to_string(),
                                out_gprs: vec![Gpr::Rax],
                                out_xmms: vec![],
                                pre_gprs,
                                pre_xmms,
                            },
                        );
                    } else if has_state_ptr {
                        em.needed_intrinsics.insert("declare void @__c86_ext_call(i64, ptr)".to_string());
                        let ra_v = em.emit_rip_va(*next_rip);
                        let ra_p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {ra_p} = inttoptr i64 {rsp_call} to ptr");
                        let _ = writeln!(em.ir, "  store i64 {ra_v}, ptr {ra_p}, align 8");
                        let mut saved_ext = SavedV2StateSlots::default();
                        if v2_inner_sig.is_some() {
                            saved_ext.save_all_volatiles(&mut em);
                        }
                        for &(g, v) in in_gprs {
                            if g != Gpr::Rsp && (omitted_v2_entry_vals.contains(&v) || cur_sync.get_gpr(g) == Some(v)) {
                                continue;
                            }
                            if v2_inner_sig.is_some() {
                                saved_ext.save_gpr_slot(&mut em, g);
                            }
                            let slot = g as u8;
                            let p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                            if g == Gpr::Rsp {
                                let _ = writeln!(em.ir, "  store i64 {rsp_call}, ptr {p}, align 8");
                            } else {
                                let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                            }
                        }
                        for &(x, v) in in_xmms {
                            if omitted_v2_entry_vals.contains(&v) || cur_sync.get_xmm(x) == Some(v) {
                                continue;
                            }
                            if v2_inner_sig.is_some() {
                                saved_ext.save_xmm_slot(&mut em, x);
                            }
                            let slot = 12 + (x.0 as usize);
                            let p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                            let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                        }
                        if let Some(sig) = v2_inner_sig {
                            for &x in &sig.entry_xmms {
                                if in_xmms.iter().any(|&(ix, _)| ix == x) {
                                    continue;
                                }
                                saved_ext.save_xmm_slot(&mut em, x);
                                let slot = 12 + (x.0 as usize);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  store <2 x i64> %arg_xmm{}, ptr {p}, align 16", x.0);
                            }
                        }
                        let tgt = em.emit_rip_va(*target_va);
                        if let Some(eh) = &opts.eh_spec {
                            if let Some(site) = eh.find_site(inst.guest_rip) {
                                local_split_idx += 1;
                                let cont_lbl = format!("{}_s_{local_split_idx}", bb_name(b.id));
                                let eh_tag = format!("{}_{local_split_idx}", b.id.0);
                                let lpad_lbl = format!("eh_lpad_{}_s_{local_split_idx}", b.id.0);
                                let _ = writeln!(
                                    em.ir,
                                    "  invoke void @__c86_ext_call(i64 {tgt}, ptr %state) to label %{cont_lbl} unwind label %{lpad_lbl}"
                                );
                                let _ = writeln!(em.ir, "{cont_lbl}:");
                                let mut lp = String::new();
                                let _ = writeln!(lp, "{lpad_lbl}:");
                                if eh.personality.uses_win_funclet() {
                                    let _ = writeln!(lp, "  %eh_pad_{eh_tag} = cleanuppad within none []");
                                    saved_ext.emit_restore_into(&mut lp, &mut em);
                                    let _ = writeln!(lp, "  cleanupret from %eh_pad_{eh_tag} unwind to caller");
                                } else {
                                    let clause = if site.is_cleanup_only { "cleanup" } else { "catch ptr null" };
                                    let _ = writeln!(lp, "  %eh_v_{eh_tag} = landingpad {{ ptr, i32 }} {clause}");
                                    saved_ext.emit_restore_into(&mut lp, &mut em);
                                    if site.landing_pad_va != 0 {
                                        em.needs_deopt_decl = true;
                                        let _ = writeln!(lp, "  %eh_exc_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 0");
                                        let _ = writeln!(lp, "  %eh_sel_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 1");
                                        let _ = writeln!(lp, "  %eh_exc64_{eh_tag} = ptrtoint ptr %eh_exc_{eh_tag} to i64");
                                        let _ = writeln!(lp, "  %eh_sel64_{eh_tag} = zext i32 %eh_sel_{eh_tag} to i64");
                                        let _ = writeln!(lp, "  store i64 %eh_exc64_{eh_tag}, ptr %state, align 8");
                                        let _ = writeln!(lp, "  %eh_prdx_{eh_tag} = getelementptr inbounds i64, ptr %state, i64 2");
                                        let _ = writeln!(lp, "  store i64 %eh_sel64_{eh_tag}, ptr %eh_prdx_{eh_tag}, align 8");
                                        if let Some(anchor_base) = em.rip_anchor_base {
                                            let delta = site.landing_pad_va.wrapping_sub(anchor_base) as i64;
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %rip_anchor, {delta}");
                                        } else {
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %image_slide, {}", site.landing_pad_va as i64);
                                        }
                                        let _ = writeln!(lp, "  call void @__c86_deopt_exit(i64 %eh_rip_{eh_tag}) [ \"deopt\"(i64 0) ]");
                                        let _ = writeln!(lp, "  unreachable");
                                    } else {
                                        let _ = writeln!(lp, "  resume {{ ptr, i32 }} %eh_v_{eh_tag}");
                                    }
                                }
                                cold_deopt_blocks.push(lp);
                            } else {
                                let _ = writeln!(em.ir, "  call void @__c86_ext_call(i64 {tgt}, ptr %state)");
                            }
                        } else {
                            let _ = writeln!(em.ir, "  call void @__c86_ext_call(i64 {tgt}, ptr %state)");
                        }
                        if opts.single_thread_guarded {
                            local_split_idx += 1;
                            let st_cont = format!("{}_s_{local_split_idx}", bb_name(b.id));
                            let st_tag = format!("{}_{local_split_idx}", b.id.0);
                            let st_chk = format!("st_mt_chk_{st_tag}");
                            let st_bail = format!("st_mt_bail_{st_tag}");
                            let _ = writeln!(em.ir, "  br i1 %smc_has, label %{st_chk}, label %{st_cont}");
                            let _ = writeln!(em.ir, "{st_chk}:");
                            let st_p = em.next_tmp();
                            let st_ep = em.next_tmp();
                            let st_mt = em.next_tmp();
                            let st_ok = em.next_tmp();
                            let _ = writeln!(em.ir, "  {st_p} = inttoptr i64 %smc_ptr_i to ptr");
                            let _ = writeln!(em.ir, "  {st_ep} = load atomic i64, ptr {st_p} monotonic, align 8");
                            let _ = writeln!(em.ir, "  {st_mt} = and i64 {st_ep}, {C86_TSO_MT_FLAG}");
                            let _ = writeln!(em.ir, "  {st_ok} = icmp eq i64 {st_mt}, 0");
                            let _ = writeln!(em.ir, "  br i1 {st_ok}, label %{st_cont}, label %{st_bail}");
                            let _ = writeln!(em.ir, "{st_cont}:");
                            let mut cb = String::new();
                            let _ = writeln!(cb, "{st_bail}:");
                            // All live guest GPRs/XMMs were flushed to %state before @__c86_ext_call
                            // and updated by the callee on return, so writing next_rip and returning
                            // cleanly transfers control back to strict TSO mode without --v2-deopt.
                            let _ = writeln!(cb, "  %st_prip_{st_tag} = getelementptr inbounds i64, ptr %state, i64 20");
                            let _ = writeln!(cb, "  store i64 {ra_v}, ptr %st_prip_{st_tag}, align 8");
                            let _ = writeln!(cb, "  ret void");
                            cold_deopt_blocks.push(cb);
                        }
                        let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(tok));
                        if v2_inner_sig.is_some() {
                            let mut cap_gprs = BTreeMap::new();
                            if let Some(needed) = call_needed_gprs.get(&tok) {
                                for &g in needed {
                                    let p = em.next_tmp();
                                    let v = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                    let _ = writeln!(em.ir, "  {v} = load i64, ptr {p}, align 8");
                                    cap_gprs.insert(g, v);
                                }
                            }
                            let mut cap_xmms = BTreeMap::new();
                            if let Some(needed) = call_needed_xmms.get(&tok) {
                                for &x in needed {
                                    let p = em.next_tmp();
                                    let v = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                    let _ = writeln!(em.ir, "  {v} = load <2 x i64>, ptr {p}, align 16");
                                    cap_xmms.insert(x, v);
                                }
                            }
                            saved_ext.emit_restore(&mut em);
                            em.call_sources.insert(tok, CallResultSource::FromCapturedState { gprs: cap_gprs, xmms: cap_xmms });
                        } else {
                            em.call_sources.insert(tok, CallResultSource::FromState);
                        }
                    } else {
                        return Err(EmitError::UnsupportedOp("CallDirect to external callee without %state".to_string()));
                    }
                }
                X86Op::CallExternal { target, next_rip, deopt, in_xmms } => {
                    let tok = inst.dst.unwrap();
                    if let Some(&memop) = inline_memop_calls.get(&tok) {
                        let rcx_v = deopt.live_gprs.iter().find(|(g, _)| *g == Gpr::Rcx).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        let rdx_v = deopt.live_gprs.iter().find(|(g, _)| *g == Gpr::Rdx).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        let r8_v = deopt.live_gprs.iter().find(|(g, _)| *g == Gpr::R8).map(|(_, v)| val_name(*v)).unwrap_or_else(|| "0".to_string());
                        em.needed_intrinsics.insert(memop.helper_ir());
                        if opts.tso_memop_fences {
                            let _ = writeln!(em.ir, "  fence release");
                        }
                        let res_var = em.next_tmp();
                        match memop.arity() {
                            1 => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v})",
                                    memop.sym_name()
                                );
                            }
                            2 => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v}, i64 {rdx_v})",
                                    memop.sym_name()
                                );
                            }
                            _ => {
                                let _ = writeln!(
                                    em.ir,
                                    "  {res_var} = call fastcc i64 {}(i64 {rcx_v}, i64 {rdx_v}, i64 {r8_v})",
                                    memop.sym_name()
                                );
                            }
                        }
                        if opts.tso_memop_fences {
                            let _ = writeln!(em.ir, "  fence acquire");
                        }
                        let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(tok));
                        let pre_gprs: BTreeMap<Gpr, ValueId> = deopt.live_gprs.iter().copied().collect();
                        let pre_xmms: BTreeMap<Xmm, ValueId> = in_xmms.iter().copied().collect();
                        em.call_sources.insert(
                            tok,
                            CallResultSource::FromFastStruct {
                                res_var,
                                ret_ty: "i64".to_string(),
                                out_gprs: vec![Gpr::Rax],
                                out_xmms: vec![],
                                pre_gprs,
                                pre_xmms,
                            },
                        );
                    } else if !has_state_ptr {
                        return Err(EmitError::UnsupportedOp("CallExternal requires %state".to_string()));
                    } else {
                    em.needed_intrinsics.insert("declare void @__c86_ext_call(i64, ptr)".to_string());
                    let rsp_pre = deopt.live_gprs.iter().find(|(g, _)| *g == Gpr::Rsp).map(|(_, v)| *v).unwrap();
                    let rsp_call = em.next_tmp();
                    let _ = writeln!(em.ir, "  {rsp_call} = sub i64 {}, 8", val_name(rsp_pre));
                    let ra_v = em.emit_rip_va(*next_rip);
                    let ra_p = em.next_tmp();
                    let _ = writeln!(em.ir, "  {ra_p} = inttoptr i64 {rsp_call} to ptr");
                    let _ = writeln!(em.ir, "  store i64 {ra_v}, ptr {ra_p}, align 8");
                    let mut saved_ext = SavedV2StateSlots::default();
                    if v2_inner_sig.is_some() {
                        saved_ext.save_all_volatiles(&mut em);
                    }
                    for &(g, v) in &deopt.live_gprs {
                        if g != Gpr::Rsp && (omitted_v2_entry_vals.contains(&v) || cur_sync.get_gpr(g) == Some(v)) {
                            continue;
                        }
                        if v2_inner_sig.is_some() {
                            saved_ext.save_gpr_slot(&mut em, g);
                        }
                        let slot = g as u8;
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                        if g == Gpr::Rsp {
                            let _ = writeln!(em.ir, "  store i64 {rsp_call}, ptr {p}, align 8");
                        } else {
                            let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                        }
                    }
                    for &(x, v) in in_xmms {
                        if omitted_v2_entry_vals.contains(&v) || cur_sync.get_xmm(x) == Some(v) {
                            continue;
                        }
                        if v2_inner_sig.is_some() {
                            saved_ext.save_xmm_slot(&mut em, x);
                        }
                        let slot = 12 + (x.0 as usize);
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                        let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                    }
                    if let Some(sig) = v2_inner_sig {
                        for &x in &sig.entry_xmms {
                            if in_xmms.iter().any(|&(ix, _)| ix == x) {
                                continue;
                            }
                            saved_ext.save_xmm_slot(&mut em, x);
                            let slot = 12 + (x.0 as usize);
                            let p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                            let _ = writeln!(em.ir, "  store <2 x i64> %arg_xmm{}, ptr {p}, align 16", x.0);
                        }
                    }
                    let tgt_ext = val_name(*target);
                        if let Some(eh) = &opts.eh_spec {
                            if let Some(site) = eh.find_site(inst.guest_rip) {
                                local_split_idx += 1;
                                let cont_lbl = format!("{}_s_{local_split_idx}", bb_name(b.id));
                                let eh_tag = format!("{}_{local_split_idx}", b.id.0);
                                let lpad_lbl = format!("eh_lpad_{}_s_{local_split_idx}", b.id.0);
                                let _ = writeln!(
                                    em.ir,
                                    "  invoke void @__c86_ext_call(i64 {tgt_ext}, ptr %state) to label %{cont_lbl} unwind label %{lpad_lbl}"
                                );
                                let _ = writeln!(em.ir, "{cont_lbl}:");
                                let mut lp = String::new();
                                let _ = writeln!(lp, "{lpad_lbl}:");
                                if eh.personality.uses_win_funclet() {
                                    let _ = writeln!(lp, "  %eh_pad_{eh_tag} = cleanuppad within none []");
                                    saved_ext.emit_restore_into(&mut lp, &mut em);
                                    let _ = writeln!(lp, "  cleanupret from %eh_pad_{eh_tag} unwind to caller");
                                } else {
                                    let clause = if site.is_cleanup_only { "cleanup" } else { "catch ptr null" };
                                    let _ = writeln!(lp, "  %eh_v_{eh_tag} = landingpad {{ ptr, i32 }} {clause}");
                                    saved_ext.emit_restore_into(&mut lp, &mut em);
                                    if site.landing_pad_va != 0 {
                                        em.needs_deopt_decl = true;
                                        let _ = writeln!(lp, "  %eh_exc_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 0");
                                        let _ = writeln!(lp, "  %eh_sel_{eh_tag} = extractvalue {{ ptr, i32 }} %eh_v_{eh_tag}, 1");
                                        let _ = writeln!(lp, "  %eh_exc64_{eh_tag} = ptrtoint ptr %eh_exc_{eh_tag} to i64");
                                        let _ = writeln!(lp, "  %eh_sel64_{eh_tag} = zext i32 %eh_sel_{eh_tag} to i64");
                                        let _ = writeln!(lp, "  store i64 %eh_exc64_{eh_tag}, ptr %state, align 8");
                                        let _ = writeln!(lp, "  %eh_prdx_{eh_tag} = getelementptr inbounds i64, ptr %state, i64 2");
                                        let _ = writeln!(lp, "  store i64 %eh_sel64_{eh_tag}, ptr %eh_prdx_{eh_tag}, align 8");
                                        if let Some(anchor_base) = em.rip_anchor_base {
                                            let delta = site.landing_pad_va.wrapping_sub(anchor_base) as i64;
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %rip_anchor, {delta}");
                                        } else {
                                            let _ = writeln!(lp, "  %eh_rip_{eh_tag} = add i64 %image_slide, {}", site.landing_pad_va as i64);
                                        }
                                        let _ = writeln!(lp, "  call void @__c86_deopt_exit(i64 %eh_rip_{eh_tag}) [ \"deopt\"(i64 0) ]");
                                        let _ = writeln!(lp, "  unreachable");
                                    } else {
                                        let _ = writeln!(lp, "  resume {{ ptr, i32 }} %eh_v_{eh_tag}");
                                    }
                                }
                                cold_deopt_blocks.push(lp);
                            } else {
                                emit_call_external_dispatch(
                                    &mut em,
                                    func.entry_rip,
                                    b.id,
                                    &mut local_split_idx,
                                    pic1_call_toks.contains(&tok),
                                    &tgt_ext,
                                    &ra_v,
                                    &val_name(rsp_pre),
                                    &rsp_call,
                                );
                            }
                        } else {
                            emit_call_external_dispatch(
                                &mut em,
                                func.entry_rip,
                                b.id,
                                &mut local_split_idx,
                                pic1_call_toks.contains(&tok),
                                &tgt_ext,
                                &ra_v,
                                &val_name(rsp_pre),
                                &rsp_call,
                            );
                        }
                    if opts.single_thread_guarded {
                        local_split_idx += 1;
                        let st_cont = format!("{}_s_{local_split_idx}", bb_name(b.id));
                        let st_tag = format!("{}_{local_split_idx}", b.id.0);
                        let st_chk = format!("st_mt_chk_{st_tag}");
                        let st_bail = format!("st_mt_bail_{st_tag}");
                        let _ = writeln!(em.ir, "  br i1 %smc_has, label %{st_chk}, label %{st_cont}");
                        let _ = writeln!(em.ir, "{st_chk}:");
                        let st_p = em.next_tmp();
                        let st_ep = em.next_tmp();
                        let st_mt = em.next_tmp();
                        let st_ok = em.next_tmp();
                        let _ = writeln!(em.ir, "  {st_p} = inttoptr i64 %smc_ptr_i to ptr");
                        let _ = writeln!(em.ir, "  {st_ep} = load atomic i64, ptr {st_p} monotonic, align 8");
                        let _ = writeln!(em.ir, "  {st_mt} = and i64 {st_ep}, {C86_TSO_MT_FLAG}");
                        let _ = writeln!(em.ir, "  {st_ok} = icmp eq i64 {st_mt}, 0");
                        let _ = writeln!(em.ir, "  br i1 {st_ok}, label %{st_cont}, label %{st_bail}");
                        let _ = writeln!(em.ir, "{st_cont}:");
                        let mut cb = String::new();
                        let _ = writeln!(cb, "{st_bail}:");
                        let _ = writeln!(cb, "  %st_prip_{st_tag} = getelementptr inbounds i64, ptr %state, i64 20");
                        let _ = writeln!(cb, "  store i64 {ra_v}, ptr %st_prip_{st_tag}, align 8");
                        let _ = writeln!(cb, "  ret void");
                        cold_deopt_blocks.push(cb);
                    }
                    let _ = writeln!(em.ir, "  {} = add i64 0, 0", val_name(tok));
                    if v2_inner_sig.is_some() {
                        let mut cap_gprs = BTreeMap::new();
                        if let Some(needed) = call_needed_gprs.get(&tok) {
                            for &g in needed {
                                let p = em.next_tmp();
                                let v = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  {v} = load i64, ptr {p}, align 8");
                                cap_gprs.insert(g, v);
                            }
                        }
                        let mut cap_xmms = BTreeMap::new();
                        if let Some(needed) = call_needed_xmms.get(&tok) {
                            for &x in needed {
                                let p = em.next_tmp();
                                let v = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                let _ = writeln!(em.ir, "  {v} = load <2 x i64>, ptr {p}, align 16");
                                cap_xmms.insert(x, v);
                            }
                        }
                        saved_ext.emit_restore(&mut em);
                        em.call_sources.insert(tok, CallResultSource::FromCapturedState { gprs: cap_gprs, xmms: cap_xmms });
                    } else {
                        em.call_sources.insert(tok, CallResultSource::FromState);
                    }
                    }
                }
                X86Op::CallResultGpr { call_id, gpr } => {
                    if let Some(dst) = inst.dst {
                        match em.call_sources.get(call_id).cloned() {
                            Some(CallResultSource::FromState) => {
                                let slot = *gpr as u8;
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {} = load i64, ptr {p}, align 8", val_name(dst));
                            }
                            Some(CallResultSource::FromCapturedState { gprs, .. }) => {
                                if let Some(cap) = gprs.get(gpr) {
                                    let _ = writeln!(em.ir, "  {} = add i64 {cap}, 0", val_name(dst));
                                } else {
                                    let slot = *gpr as u8;
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                                    let _ = writeln!(em.ir, "  {} = load i64, ptr {p}, align 8", val_name(dst));
                                }
                            }
                            Some(CallResultSource::FromFastStruct {
                                res_var,
                                ret_ty,
                                out_gprs,
                                out_xmms,
                                pre_gprs,
                                ..
                            }) => {
                                let total = out_gprs.len() + out_xmms.len();
                                if let Some(idx) = out_gprs.iter().position(|g| g == gpr) {
                                    if total == 1 {
                                        let _ = writeln!(em.ir, "  {} = add i64 {res_var}, 0", val_name(dst));
                                    } else {
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = extractvalue {ret_ty} {res_var}, {idx}",
                                            val_name(dst)
                                        );
                                    }
                                } else {
                                    let _ = writeln!(
                                        em.ir,
                                        "  {} = add i64 {}, 0",
                                        val_name(dst),
                                        val_name(pre_gprs[gpr])
                                    );
                                }
                            }
                            None => {
                                return Err(EmitError::UnsupportedOp("CallResultGpr without Call source".to_string()));
                            }
                        }
                    }
                }
                X86Op::CallResultXmm { call_id, xmm } => {
                    if let Some(dst) = inst.dst {
                        match em.call_sources.get(call_id).cloned() {
                            Some(CallResultSource::FromState) => {
                                let slot = 12 + (xmm.0 as usize);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {} = load <2 x i64>, ptr {p}, align 16", val_name(dst));
                            }
                            Some(CallResultSource::FromCapturedState { xmms, .. }) => {
                                if let Some(cap) = xmms.get(xmm) {
                                    let _ = writeln!(em.ir, "  {} = bitcast <2 x i64> {cap} to <2 x i64>", val_name(dst));
                                } else {
                                    let slot = 12 + (xmm.0 as usize);
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                    let _ = writeln!(em.ir, "  {} = load <2 x i64>, ptr {p}, align 16", val_name(dst));
                                }
                            }
                            Some(CallResultSource::FromFastStruct {
                                res_var,
                                ret_ty,
                                out_gprs,
                                out_xmms,
                                pre_xmms,
                                ..
                            }) => {
                                let total = out_gprs.len() + out_xmms.len();
                                if let Some(j) = out_xmms.iter().position(|x| x == xmm) {
                                    let idx = out_gprs.len() + j;
                                    if total == 1 {
                                        let _ = writeln!(em.ir, "  {} = bitcast <2 x i64> {res_var} to <2 x i64>", val_name(dst));
                                    } else {
                                        let _ = writeln!(
                                            em.ir,
                                            "  {} = extractvalue {ret_ty} {res_var}, {idx}",
                                            val_name(dst)
                                        );
                                    }
                                } else if let Some(&pv) = pre_xmms.get(xmm).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                    let _ = writeln!(em.ir, "  {} = bitcast <2 x i64> {} to <2 x i64>", val_name(dst), val_name(pv));
                                } else if v2_inner_sig.map_or(false, |s| s.entry_xmms.contains(xmm)) {
                                    // Checkpoint v55 (Bug #3): Untouched pass-through XMM from V2FastInner entry.
                                    let _ = writeln!(em.ir, "  {} = bitcast <2 x i64> %arg_xmm{} to <2 x i64>", val_name(dst), xmm.0);
                                } else if has_state_ptr && !omitted_v2_entry_vals.contains(&dst) {
                                    // Checkpoint v55 (Bug #3): Untouched pass-through XMM still live in `%state`.
                                    let slot = 12 + (xmm.0 as usize);
                                    let p = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                    let _ = writeln!(em.ir, "  {} = load <2 x i64>, ptr {p}, align 16", val_name(dst));
                                } else {
                                    let _ = writeln!(em.ir, "  {} = bitcast <2 x i64> zeroinitializer to <2 x i64>", val_name(dst));
                                }
                            }
                            None => {
                                return Err(EmitError::UnsupportedOp("CallResultXmm without Call source".to_string()));
                            }
                        }
                    }
                }
                other => {
                    return Err(EmitError::UnsupportedOp(format!(
                        "{other:?} not yet lowered in aot-llvm-v2"
                    )));
                }
            }
            if has_state_ptr {
                cur_sync.step_inst(
                    &inst.op,
                    inst.dst,
                    is_guest_context,
                    v2_fast_callees,
                    &mut sync_calls,
                );
            }
        }

        if let Some(fphi_outs) = flag_phi_preds.get(&b.id) {
            for &(phi_dst, in_tok) in fphi_outs {
                let origin = em.flag_origins.get(&in_tok).cloned().ok_or_else(|| {
                    EmitError::UnsupportedOp(format!(
                        "unresolved incoming FlagTokenId({}) for FlagPhiNode({}) in bb{}",
                        in_tok.0, phi_dst.0, b.id.0
                    ))
                })?;
                let dst_var = format!("%fphi_in_{}_{}", phi_dst.0, b.id.0);
                let pred_mask = emit_pack_rflags_bits(
                    &mut em.ir,
                    &mut em.tmp_idx,
                    &mut em.needed_intrinsics,
                    &origin,
                    &dst_var,
                );
                if let Some(m) = flag_phi_masks.get_mut(&phi_dst) {
                    *m &= pred_mask;
                }
            }
        }
        match &b.term {
            Terminator::Jump(t) => {
                let loop_md = if barrier_capped_backedges.contains(&(b.id, *t)) {
                    ", !llvm.loop !96"
                } else {
                    ""
                };
                let _ = writeln!(em.ir, "  br label %{}{loop_md}", bb_name(*t));
            }
            Terminator::CondBranch {
                cond,
                then_bb,
                else_bb,
            } => {
                let c1 = em.next_tmp();
                let _ = writeln!(em.ir, "  {c1} = icmp ne i8 {}, 0", val_name(*cond));
                let loop_md = if barrier_capped_backedges.contains(&(b.id, *then_bb))
                    || barrier_capped_backedges.contains(&(b.id, *else_bb))
                {
                    ", !llvm.loop !96"
                } else {
                    ""
                };
                let _ = writeln!(
                    em.ir,
                    "  br i1 {c1}, label %{}, label %{}{loop_md}",
                    bb_name(*then_bb),
                    bb_name(*else_bb)
                );
            }
            Terminator::Switch {
                idx,
                targets,
                default,
            } => {
                let idx_w = em.val_widths.get(idx).copied().unwrap_or(Width::W64);
                let idx_ty = llvm_int_ty(idx_w);
                let _ = writeln!(
                    em.ir,
                    "  switch {idx_ty} {}, label %{} [",
                    val_name(*idx),
                    bb_name(*default)
                );
                for (i, t) in targets.iter().enumerate() {
                    if *t != *default {
                        let _ = writeln!(em.ir, "    {idx_ty} {i}, label %{}", bb_name(*t));
                    }
                }
                let _ = writeln!(em.ir, "  ]");
            }
            Terminator::Ret {
                ret_val,
                rsp_out,
                out_gprs,
                out_xmms,
            } => {
                if let Some(trace_rva) = opts.perfetto_trace_rva {
                    em.needed_intrinsics
                        .insert("declare void @__c86_trace_fn(i32, i32, i64)".to_string());
                    let _ = writeln!(em.ir, "  call void @__c86_trace_fn(i32 1, i32 {trace_rva}, i64 0)");
                }
                match mode {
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
                        if cur_sync.get_gpr(g) == Some(v) {
                            continue;
                        }
                        let slot = g as u8;
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                        let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                    }
                    for &(x, v) in out_xmms {
                        if cur_sync.get_xmm(x) == Some(v) {
                            continue;
                        }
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
                EmitMode::V2FastInner { sig } => {
                    let gmap: BTreeMap<Gpr, ValueId> = out_gprs.iter().copied().collect();
                    let xmap: BTreeMap<Xmm, ValueId> = out_xmms.iter().copied().collect();
                    let ret_ty = sig.ret_ty();
                    let total = sig.out_gprs.len() + sig.out_xmms.len();
                    let gpr_ret_val = |em: &mut Emitter, g: Gpr| -> String {
                        if let Some(&vid) = gmap.get(&g).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                            val_name(vid)
                        } else if sig.entry_gprs.contains(&g) {
                            Emitter::gpr_arg_name(g).to_string()
                        } else if has_state_ptr {
                            let gp = em.next_tmp();
                            let gv = em.next_tmp();
                            let _ = writeln!(em.ir, "  {gp} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                            let _ = writeln!(em.ir, "  {gv} = load i64, ptr {gp}, align 8");
                            gv
                        } else {
                            "0".to_string()
                        }
                    };
                    let xmm_ret_val = |em: &mut Emitter, x: Xmm| -> String {
                        if let Some(&vid) = xmap.get(&x).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                            val_name(vid)
                        } else if sig.entry_xmms.contains(&x) {
                            format!("%arg_xmm{}", x.0)
                        } else if has_state_ptr {
                            let xp = em.next_tmp();
                            let xv = em.next_tmp();
                            let _ = writeln!(em.ir, "  {xp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                            let _ = writeln!(em.ir, "  {xv} = load <2 x i64>, ptr {xp}, align 16");
                            xv
                        } else {
                            "zeroinitializer".to_string()
                        }
                    };
                    if total == 0 {
                        let _ = writeln!(em.ir, "  ret void");
                    } else if total == 1 {
                        if let Some(&g) = sig.out_gprs.first() {
                            let v = gpr_ret_val(&mut em, g);
                            let _ = writeln!(em.ir, "  ret i64 {v}");
                        } else {
                            let x = sig.out_xmms[0];
                            let v = xmm_ret_val(&mut em, x);
                            let _ = writeln!(em.ir, "  ret <2 x i64> {v}");
                        }
                    } else {
                        let mut cur = "poison".to_string();
                        for (i, &g) in sig.out_gprs.iter().enumerate() {
                            let v = gpr_ret_val(&mut em, g);
                            let nxt = em.next_tmp();
                            let _ = writeln!(em.ir, "  {nxt} = insertvalue {ret_ty} {cur}, i64 {v}, {i}");
                            cur = nxt;
                        }
                        for (j, &x) in sig.out_xmms.iter().enumerate() {
                            let idx = sig.out_gprs.len() + j;
                            let v = xmm_ret_val(&mut em, x);
                            let nxt = em.next_tmp();
                            let _ = writeln!(em.ir, "  {nxt} = insertvalue {ret_ty} {cur}, <2 x i64> {v}, {idx}");
                            cur = nxt;
                        }
                        let _ = writeln!(em.ir, "  ret {ret_ty} {cur}");
                    }
                }
            }
            }
,
            Terminator::Deopt { target_rip, deopt } => {
                // Unknown #158: `Terminator::Deopt` targets are compile-time unslid VAs
                // (`deopt.guest_rip`); slide them by `%image_slide` so ASLR-relocated
                // modules return a valid runtime RIP to the JIT/deopt unwinder.
                let tr = if deopt.guest_rip != 0 {
                    em.emit_rip_va(deopt.guest_rip)
                } else {
                    val_name(*target_rip)
                };
                if opts.inline_state_deopt && has_state_ptr && v2_inner_sig.is_none() {
                    for &(gpr, v) in &deopt.live_gprs {
                        if cur_sync.get_gpr(gpr) == Some(v) {
                            continue;
                        }
                        let slot = gpr as u8;
                        let p = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                        let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                    }
                    let p_lo = em.next_tmp();
                    let p_hi = em.next_tmp();
                    let p_rip = em.next_tmp();
                    let _ = writeln!(em.ir, "  {p_lo} = getelementptr inbounds i64, ptr %state, i64 18");
                    let _ = writeln!(em.ir, "  store i64 0, ptr {p_lo}, align 8");
                    let _ = writeln!(em.ir, "  {p_hi} = getelementptr inbounds i64, ptr %state, i64 19");
                    let _ = writeln!(em.ir, "  store i64 0, ptr {p_hi}, align 8");
                    let _ = writeln!(em.ir, "  {p_rip} = getelementptr inbounds i64, ptr %state, i64 20");
                    let _ = writeln!(em.ir, "  store i64 {tr}, ptr {p_rip}, align 8");
                    let _ = writeln!(em.ir, "  ret void");
                } else {
                    em.emit_deopt_call(&tr, deopt);
                    let _ = writeln!(em.ir, "  unreachable");
                }
            }
            Terminator::TailJump { target_rip, out_gprs, out_xmms } => {
                let is_self_tail_site = enable_self_tail_loop && self_tail_blocks.contains(&b.id);
                if is_self_tail_site {
                    let is_self = em.next_tmp();
                    let exit_lbl = format!("tail_exit_{}", b.id.0);
                    let _ = writeln!(em.ir, "  {is_self} = icmp eq i64 {}, %self_entry_va", val_name(*target_rip));
                    let _ = writeln!(em.ir, "  br i1 {is_self}, label %bb0, label %{exit_lbl}");
                    let _ = writeln!(em.ir, "{exit_lbl}:");
                }
                if let Some(trace_rva) = opts.perfetto_trace_rva {
                    em.needed_intrinsics
                        .insert("declare void @__c86_trace_fn(i32, i32, i64)".to_string());
                    let _ = writeln!(em.ir, "  call void @__c86_trace_fn(i32 1, i32 {trace_rva}, i64 0)");
                }
                match mode {
                    EmitMode::GuestContext { .. } => {
                        for &(g, v) in out_gprs {
                            if cur_sync.get_gpr(g) == Some(v) {
                                continue;
                            }
                            let slot = g as u8;
                            let p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {slot}");
                            let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                        }
                        for &(x, v) in out_xmms {
                            if cur_sync.get_xmm(x) == Some(v) {
                                continue;
                            }
                            let slot = 12 + (x.0 as usize);
                            let p = em.next_tmp();
                            let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                            let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                        }
                        let p_rip = em.next_tmp();
                        let _ = writeln!(em.ir, "  {p_rip} = getelementptr inbounds i64, ptr %state, i64 20");
                        let _ = writeln!(em.ir, "  store i64 {}, ptr {p_rip}, align 8", val_name(*target_rip));
                        let _ = writeln!(em.ir, "  ret void");
                    }
                    EmitMode::V2FastInner { sig } => {
                        // Checkpoint v50 (P1.1 Part 2B): Lower same-page direct TailJump via
                        // `call fastcc` (passing RSP as-is, no `sub rsp, 8`) + `ret`.
                        let target_va = fast_abi::resolve_direct_tail_jump_target(func, *target_rip)
                            .ok_or_else(|| {
                                EmitError::UnsupportedOp("indirect TailJump requires GuestContext".to_string())
                            })?;
                        let callee = v2_fast_callees.get(&target_va).ok_or_else(|| {
                            EmitError::UnsupportedOp("TailJump target is not an active _v2fast callee".to_string())
                        })?;
                        if !fast_abi::is_same_guest_page_span(caller_page_span, callee.guest_page_span()) {
                            return Err(EmitError::UnsupportedOp(
                                "cross-page TailJump requires GuestContext".to_string(),
                            ));
                        }
                        if opts.external_v2_fast_abi && callee.is_cross_shard_eligible() {
                            em.needed_intrinsics.insert(callee.declare_fast_ir());
                        }
                        let pre_gprs: BTreeMap<Gpr, ValueId> = out_gprs.iter().copied().collect();
                        let pre_xmms: BTreeMap<Xmm, ValueId> = out_xmms.iter().copied().collect();
                        let mut saved_fast_xmms = SavedV2StateSlots::default();
                        if callee.clobbers_state && has_state_ptr {
                            // Checkpoint v52 (Bug #1): Preserve ALL outer `%state` volatile and
                            // `callee.out_*` slots across a `clobbers_state` tail-jump target.
                            saved_fast_xmms.save_gpr_slot(&mut em, Gpr::Rsp);
                            saved_fast_xmms.save_all_volatiles(&mut em);
                            for &g in &callee.out_gprs {
                                saved_fast_xmms.save_gpr_slot(&mut em, g);
                            }
                            for &x in &callee.out_xmms {
                                saved_fast_xmms.save_xmm_slot(&mut em, x);
                            }
                            for &(g, v) in out_gprs {
                                if g == Gpr::Rsp
                                    || callee.entry_gprs.contains(&g)
                                    || omitted_v2_entry_vals.contains(&v)
                                {
                                    continue;
                                }
                                saved_fast_xmms.save_gpr_slot(&mut em, g);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  store i64 {}, ptr {p}, align 8", val_name(v));
                            }
                            for &(x, v) in out_xmms {
                                if callee.entry_xmms.contains(&x)
                                    || omitted_v2_entry_vals.contains(&v)
                                {
                                    continue;
                                }
                                saved_fast_xmms.save_xmm_slot(&mut em, x);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                let _ = writeln!(em.ir, "  store <2 x i64> {}, ptr {p}, align 16", val_name(v));
                            }
                            for &x in &sig.entry_xmms {
                                if callee.entry_xmms.contains(&x) || out_xmms.iter().any(|&(ox, _)| ox == x) {
                                    continue;
                                }
                                saved_fast_xmms.save_xmm_slot(&mut em, x);
                                let p = em.next_tmp();
                                let _ = writeln!(em.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                let _ = writeln!(em.ir, "  store <2 x i64> %arg_xmm{}, ptr {p}, align 16", x.0);
                            }
                        }
                        let callee_ir_sym = callee.ir_sym(opts.external_v2_fast_abi);
                        let mut cargs: Vec<String> = Vec::new();
                        if callee.needs_state {
                            cargs.push("ptr %state".to_string());
                        }
                        for &g in &callee.entry_gprs {
                            if let Some(&gv) = pre_gprs.get(&g).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                cargs.push(format!("i64 {}", val_name(gv)));
                            } else if sig.entry_gprs.contains(&g) {
                                cargs.push(format!("i64 {}", Emitter::gpr_arg_name(g)));
                            } else if has_state_ptr {
                                let gp = em.next_tmp();
                                let gv = em.next_tmp();
                                let _ = writeln!(em.ir, "  {gp} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                let _ = writeln!(em.ir, "  {gv} = load i64, ptr {gp}, align 8");
                                cargs.push(format!("i64 {gv}"));
                            } else {
                                cargs.push("i64 0".to_string());
                            }
                        }
                        for &x in &callee.entry_xmms {
                            if let Some(&xv) = pre_xmms.get(&x).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                cargs.push(format!("<2 x i64> {}", val_name(xv)));
                            } else if sig.entry_xmms.contains(&x) {
                                cargs.push(format!("<2 x i64> %arg_xmm{}", x.0));
                            } else if has_state_ptr {
                                let slot = 12 + (x.0 as usize);
                                let xp = em.next_tmp();
                                let xv = em.next_tmp();
                                let _ = writeln!(em.ir, "  {xp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot}");
                                let _ = writeln!(em.ir, "  {xv} = load <2 x i64>, ptr {xp}, align 16");
                                cargs.push(format!("<2 x i64> {xv}"));
                            } else {
                                cargs.push("<2 x i64> zeroinitializer".to_string());
                            }
                        }
                        let callee_rty = callee.ret_ty();
                        let callee_total = callee.out_gprs.len() + callee.out_xmms.len();
                        let can_tail = saved_fast_xmms.is_empty()
                            && sig.out_gprs == callee.out_gprs
                            && sig.out_xmms == callee.out_xmms;
                        let call_kw = if can_tail { "tail call" } else { "call" };
                        let res_var = em.next_tmp();
                        if callee_total == 0 {
                            let _ = writeln!(em.ir, "  {call_kw} fastcc void @\"{callee_ir_sym}\"({})", cargs.join(", "));
                        } else {
                            let _ = writeln!(em.ir, "  {res_var} = {call_kw} fastcc {callee_rty} @\"{callee_ir_sym}\"({})", cargs.join(", "));
                        }
                        if !saved_fast_xmms.is_empty() {
                            saved_fast_xmms.emit_restore(&mut em);
                        }
                        let sig_rty = sig.ret_ty();
                        let sig_total = sig.out_gprs.len() + sig.out_xmms.len();
                        if can_tail {
                            if sig_total == 0 {
                                let _ = writeln!(em.ir, "  ret void");
                            } else {
                                let _ = writeln!(em.ir, "  ret {sig_rty} {res_var}");
                            }
                        } else if sig_total == 0 {
                            let _ = writeln!(em.ir, "  ret void");
                        } else {
                            let mut out_gpr_vals: Vec<String> = Vec::with_capacity(sig.out_gprs.len());
                            for &g in &sig.out_gprs {
                                if let Some(ci) = callee.out_gprs.iter().position(|&cg| cg == g) {
                                    if callee_total == 1 {
                                        out_gpr_vals.push(res_var.clone());
                                    } else {
                                        let ev = em.next_tmp();
                                        let _ = writeln!(em.ir, "  {ev} = extractvalue {callee_rty} {res_var}, {ci}");
                                        out_gpr_vals.push(ev);
                                    }
                                } else if let Some(&gv) = pre_gprs.get(&g).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                    out_gpr_vals.push(val_name(gv));
                                } else if sig.entry_gprs.contains(&g) {
                                    out_gpr_vals.push(Emitter::gpr_arg_name(g).to_string());
                                } else if has_state_ptr {
                                    let gp = em.next_tmp();
                                    let gv = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {gp} = getelementptr inbounds i64, ptr %state, i64 {}", g as u8);
                                    let _ = writeln!(em.ir, "  {gv} = load i64, ptr {gp}, align 8");
                                    out_gpr_vals.push(gv);
                                } else {
                                    out_gpr_vals.push("0".to_string());
                                }
                            }
                            let mut out_xmm_vals: Vec<String> = Vec::with_capacity(sig.out_xmms.len());
                            for &x in &sig.out_xmms {
                                if let Some(ci) = callee.out_xmms.iter().position(|&cx| cx == x) {
                                    let field_idx = callee.out_gprs.len() + ci;
                                    if callee_total == 1 {
                                        out_xmm_vals.push(res_var.clone());
                                    } else {
                                        let ev = em.next_tmp();
                                        let _ = writeln!(em.ir, "  {ev} = extractvalue {callee_rty} {res_var}, {field_idx}");
                                        out_xmm_vals.push(ev);
                                    }
                                } else if let Some(&xv) = pre_xmms.get(&x).filter(|v| !omitted_v2_entry_vals.contains(v)) {
                                    out_xmm_vals.push(val_name(xv));
                                } else if sig.entry_xmms.contains(&x) {
                                    out_xmm_vals.push(format!("%arg_xmm{}", x.0));
                                } else if has_state_ptr {
                                    let xp = em.next_tmp();
                                    let xv = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {xp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {}", 12 + x.0 as usize);
                                    let _ = writeln!(em.ir, "  {xv} = load <2 x i64>, ptr {xp}, align 16");
                                    out_xmm_vals.push(xv);
                                } else {
                                    out_xmm_vals.push("zeroinitializer".to_string());
                                }
                            }
                            if sig_total == 1 {
                                if let Some(v) = out_gpr_vals.first() {
                                    let _ = writeln!(em.ir, "  ret i64 {v}");
                                } else {
                                    let _ = writeln!(em.ir, "  ret <2 x i64> {}", out_xmm_vals[0]);
                                }
                            } else {
                                let mut cur = "poison".to_string();
                                for (i, v) in out_gpr_vals.iter().enumerate() {
                                    let nxt = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {nxt} = insertvalue {sig_rty} {cur}, i64 {v}, {i}");
                                    cur = nxt;
                                }
                                for (j, v) in out_xmm_vals.iter().enumerate() {
                                    let idx = sig.out_gprs.len() + j;
                                    let nxt = em.next_tmp();
                                    let _ = writeln!(em.ir, "  {nxt} = insertvalue {sig_rty} {cur}, <2 x i64> {v}, {idx}");
                                    cur = nxt;
                                }
                                let _ = writeln!(em.ir, "  ret {sig_rty} {cur}");
                            }
                        }
                    }
                    EmitMode::StandaloneSsa => {
                        return Err(EmitError::UnsupportedOp("TailJump requires GuestContext".to_string()));
                    }
                }
            }
        }
    }

    for (phi_dst, have_mask) in &flag_phi_masks {
        let need_mask = flag_phi_needed.get(phi_dst).copied().unwrap_or(0);
        if (have_mask & need_mask) != need_mask {
            return Err(EmitError::UnsupportedOp(format!(
                "FlagPhiNode({}) missing required flag bits across predecessors (need={need_mask:#x}, have={have_mask:#x})",
                phi_dst.0
            )));
        }
    }
    for cb in cold_deopt_blocks {
        em.ir.push_str(&cb);
    }
    let _ = writeln!(em.ir, "}}\n");

    let omit_footer = matches!(mode, EmitMode::GuestContext { omit_header: true, .. } | EmitMode::V2FastInner { .. });
    if !omit_footer {
        if em.needs_deopt_decl {
            let _ = writeln!(em.ir, "declare void @__c86_deopt_exit(i64) #1");
        }
        for decl in &em.needed_intrinsics {
            let _ = writeln!(em.ir, "{decl}");
        }
        let _ = writeln!(em.ir, "\nattributes #0 = {{ nounwind uwtable }}\nattributes #1 = {{ cold noreturn }}");
        let _ = writeln!(em.ir, "!95 = !{{!\"llvm.loop.unroll.disable\"}}\n!96 = distinct !{{!96, !95}}\n!98 = !{{!\"branch_weights\", i32 100000, i32 1}}\n!99 = !{{}}");
    }

    Ok((em.ir, em.needed_intrinsics, em.needs_deopt_decl))
}

/// Compiles a verified `X86Function` through LLVM 21 `-O2` to an ARM64EC COFF object.

pub fn compile_ir_to_arm64ec_obj(ir: &str, opts: &EmitOptions) -> Result<Vec<u8>, EmitError> {
    aot_llvm_sys::init_aarch64();
    let compiled = aot_llvm_sys::compile_ir_ex(
        ir,
        &opts.triple,
        &opts.cpu,
        &opts.features,
        opts.opt_level as i32,
        false,
        true,
    )
    .map_err(EmitError::LlvmCompileFailed)?;
    Ok(compiled.object_bytes)
}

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
            ..Default::default()
        };
        let mut func = lift_function("tso_5layer", 0x140001000, code, &cfg).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("!invariant.load !99"), "expected !invariant.load on .rdata:\n{ir}");
        assert!(ir.contains("fence acquire"), "expected unaligned-safe fence acquire on heap load:\n{ir}");
        assert!(ir.contains("store i64"), "expected relaxed store on non-escaping stack:\n{ir}");

        let disasm = disassemble_coff(&obj, "tso_5layer");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(disasm.contains("dmb\tishld") || disasm.contains("dmb ishld"), "expected dmb ishld for unaligned-safe heap TsoAcquire:\n{disasm}");
        assert!(!disasm.contains("ldar\t") && !disasm.contains("ldar "), "multi-byte heap TsoAcquire without +rcpc-immo must not emit faulting ldar:\n{disasm}");
        assert!(!disasm.contains("stlr"), "stack store should be plain str, not stlr:\n{disasm}");
    }

    /// Unknown #123/#124 regression: multi-byte TSO loads/stores without `+rcpc-immo` must emit
    /// unaligned-safe `align 1` + `fence` (`ldr`+`dmb ishld` / `dmb ish`+`str`) so 4-byte-aligned
    /// 8-byte accesses never raise ARM64 `ldar`/`stlr` alignment faults, while 1-byte `I8` accesses
    /// still use `ldarb`/`stlrb`.
    #[test]
    fn unknown123_unaligned_tso_load_store_avoids_faulting_ldar_stlr() {
        let code: &[u8] = &[
            0x48, 0x8b, 0x41, 0x04, // mov rax, [rcx+4] (unaligned 8-byte TsoAcquire)
            0x48, 0x89, 0x42, 0x04, // mov [rdx+4], rax (unaligned 8-byte TsoRelease)
            0x0f, 0xb6, 0x49, 0x01, // movzx ecx, byte ptr [rcx+1] (1-byte TsoAcquire -> ldarb)
            0x88, 0x4a, 0x01,       // mov [rdx+1], cl (1-byte TsoRelease -> stlrb)
            0xc3,                   // ret
        ];
        let mut func = lift_function("unk123_tso", 0x140005000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let (ir, obj) = compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("load i64, ptr") && ir.contains("align 1"), "expected align 1 i64 load:
{ir}");
        assert!(ir.contains("store i64") && ir.contains("align 1"), "expected align 1 i64 store:
{ir}");
        // Unknown #127: Load(TsoAcquire) immediately followed by Store(TsoRelease) coalesces
        // `fence acquire` (dmb ishld) into the immediately following `fence release` (dmb ish).
        assert!(!ir.contains("fence acquire"), "expected fence acquire to coalesce into following fence release:\n{ir}");
        assert!(ir.contains("fence release"), "expected fence release:
{ir}");
        assert!(ir.contains("load atomic i8"), "1-byte TsoAcquire should still emit load atomic i8:
{ir}");
        assert!(ir.contains("store atomic i8"), "1-byte TsoRelease should still emit store atomic i8:
{ir}");

        let disasm = disassemble_coff(&obj, "unk123_tso");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(!disasm.contains("ldar	") && !disasm.contains("ldar "), "must not emit multi-byte ldar:
{disasm}");
        assert!(!disasm.contains("stlr	") && !disasm.contains("stlr "), "must not emit multi-byte stlr:
{disasm}");
        assert!(disasm.contains("ldarb"), "1-byte load should emit ldarb:
{disasm}");
        assert!(disasm.contains("stlrb"), "1-byte store should emit stlrb:
{disasm}");
        assert!(!disasm.contains("dmb	ishld") && !disasm.contains("dmb ishld"), "dmb ishld should coalesce into following dmb ish:\n{disasm}");
        assert!(disasm.contains("dmb	ish
") || disasm.contains("dmb ish
"), "expected dmb ish:
{disasm}");
    }

    /// Stage C end-to-end: IMUL, CDQ, IDIV (cold #DE deopt), POPCNT, TZCNT, LOCK CMPXCHG, MFENCE.
    #[test]
    fn pmovmskb_bswap_cwde_compile_clean_arm64ec_with_zero_forbidden_regs() {
        let code: &[u8] = &[
            0xf3, 0x0f, 0x6f, 0x01, // movdqu xmm0, [rcx]
            0x66, 0x0f, 0xd7, 0xc0, // pmovmskb eax, xmm0
            0x0f, 0x50, 0xd0,       // movmskps edx, xmm0
            0x66, 0x0f, 0x50, 0xc8, // movmskpd ecx, xmm0
            0x01, 0xd0,             // add eax, edx
            0x01, 0xc8,             // add eax, ecx
            0x98,                   // cwde
            0x0f, 0xc8,             // bswap eax
            0x48, 0x0f, 0xc8,       // bswap rax
            0xc3,                   // ret
        ];
        let mut func = lift_function("pmovmskb_bswap", 0x140007000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let (ir, obj) = compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("bitcast <16 x i1>"), "expected pmovmskb i16 bitcast:\n{ir}");
        assert!(ir.contains("@llvm.bswap.i64"), "expected bswap intrinsic:\n{ir}");
        let disasm = disassemble_coff(&obj, "pmovmskb_bswap");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(disasm.contains("rev"), "expected ARM64 rev for bswap:\n{disasm}");
    }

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
            volatile_meta: None,
            hardware_tso: false,
            relaxed_tso: false,
            store_release_non_loop_scalars: false,
            vector_relaxed: false,
            disable_loop_unroll: false,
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

    /// Layer 5 TSO (`+rcpc-immo` / `FEAT_LRCPC2`): verifies that enabling `enable_rcpc2`
    /// lowers `load atomic ... acquire` / `store atomic ... release` with immediate offsets
    /// to native ARMv8.4 `ldapur`/`stlur` with 0 forbidden ARM64EC registers.
    #[test]
    fn layer5_tso_rcpc2_emits_ldapur_stlur_with_zero_forbidden_regs() {
        // Unknown #136: prove 8-byte alignment on rcx/rdx via `and rcx, -8` / `and rdx, -8`
        // so RCPC2 `ldapur`/`stlur` are hardware-sound even without FEAT_LSE2.
        let code: &[u8] = &[
            0x48, 0x83, 0xe1, 0xf8, // and rcx, -8
            0x48, 0x83, 0xe2, 0xf8, // and rdx, -8
            0x48, 0x8b, 0x41, 0x10, // mov rax, [rcx+0x10] (proven 8B-aligned heap acquire load)
            0x48, 0x89, 0x42, 0x18, // mov [rdx+0x18], rax (proven 8B-aligned heap release store)
            0xc3, // ret
        ];
        let mut func =
            lift_function("tso_layer5_rcpc2", 0x140008000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let opts = EmitOptions {
            features: "+lse,+rcpc,+rcpc-immo".to_string(),
            ..Default::default()
        };
        let (_ir, obj) = compile_function_arm64ec(&func, &opts).expect("compile -O2 +rcpc-immo");
        let disasm = disassemble_coff(&obj, "tso_layer5_rcpc2");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(
            disasm.contains("ldapur") && disasm.contains("stlur"),
            "expected ARMv8.4 RCPC2 ldapur + stlur in disassembly:
{disasm}"
        );
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!host_supports_rcpc2(), "x86_64 host must never report RCPC2");
    }
    /// Unknown #136 regression: unaligned/unknown-alignment multi-byte heap pointers MUST NOT
    /// emit `ldapur`/`stlur`/`ldar`/`stlr` on `android-2020` (no LSE2) or `android-2024` (LSE2,
    /// where 16B-crossing faults); a 16B-granule-safe offset (+3, i32) emits `ldapur` ONLY with `+lse2`.
    #[test]
    fn unknown136_alignment_provenance_gates_rcpc2_and_lse2_soundly() {
        // 1. Unknown-alignment heap pointers -> MUST fall back to ldr/str + dmb on BOTH profiles.
        let unaligned_code: &[u8] = &[
            0x48, 0x8b, 0x41, 0x10, // mov rax, [rcx+0x10]
            0x48, 0x89, 0x42, 0x18, // mov [rdx+0x18], rax
            0xc3, // ret
        ];
        let mut func = lift_function("u136_unaligned", 0x140008100, unaligned_code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        // android-2020 (no LSE2): unknown-alignment heap access MUST fall back to ldr/str + dmb.
        {
            let opts = EmitOptions { features: "+lse,+rcpc,+rcpc-immo".to_string(), ..Default::default() };
            let (_ir, obj) = compile_function_arm64ec(&func, &opts).expect("compile");
            let disasm = disassemble_coff(&obj, "u136_unaligned");
            assert_zero_forbidden_ec_regs(&disasm);
            assert!(
                !disasm.contains("ldapur") && !disasm.contains("stlur") && !disasm.contains("ldar") && !disasm.contains("stlr"),
                "unknown-alignment heap access MUST NOT emit faulting atomic load/store without LSE2:\n{disasm}"
            );
        }
        // Unknown #152 (android-2022 +lse2,+rcpc-immo): unknown-alignment (align=1) multi-byte
        // accesses MAY cross a 16-byte granule and trigger SIGBUS alignment faults on real
        // FEAT_LSE2 hardware (116x decompress cliff on Neoverse N1/N2), so they MUST fall back
        // to ldr/str + dmb!
        {
            let opts = EmitOptions { features: "+lse,+lse2,+rcpc,+rcpc-immo".to_string(), ..Default::default() };
            let (_ir, obj) = compile_function_arm64ec(&func, &opts).expect("compile");
            let disasm = disassemble_coff(&obj, "u136_unaligned");
            assert_zero_forbidden_ec_regs(&disasm);
            assert!(
                !disasm.contains("ldapur") && !disasm.contains("stlur") && disasm.contains("dmb"),
                "unknown-alignment 8B access MUST NOT emit ldapur/stlur (Unknown #152 cross-16B SIGBUS):\n{disasm}"
            );
        }

        // 2. 16B-aligned pointer + offset 3 (i32: bytes 3..7 within 16B granule):
        //    android-2020 (no LSE2) -> MUST fall back; android-2024 (+lse2) -> emits `ldapur`!
        let granule_code: &[u8] = &[
            0x48, 0x83, 0xe1, 0xf0, // and rcx, -16
            0x8b, 0x41, 0x03,       // mov eax, [rcx+3]
            0xc3,                   // ret
        ];
        let mut gfunc = lift_function("u136_granule", 0x140008200, granule_code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut gfunc, &TsoConfig::default());
        let (_ir20, obj20) = compile_function_arm64ec(&gfunc, &EmitOptions {
            features: "+lse,+rcpc,+rcpc-immo".to_string(),
            ..Default::default()
        }).expect("compile android-2020");
        let dis20 = disassemble_coff(&obj20, "u136_granule");
        assert!(!dis20.contains("ldapur") && !dis20.contains("ldar"), "android-2020 without LSE2 must not emit ldapur on +3 offset:\n{dis20}");

        let (_ir24, obj24) = compile_function_arm64ec(&gfunc, &EmitOptions {
            features: "+lse,+lse2,+rcpc,+rcpc-immo".to_string(),
            ..Default::default()
        }).expect("compile android-2024");
        let dis24 = disassemble_coff(&obj24, "u136_granule");
        assert_zero_forbidden_ec_regs(&dis24);
        assert!(dis24.contains("ldapur"), "android-2024 with LSE2 should emit ldapur on 16B-granule-safe +3 offset:\n{dis24}");
    }


    /// Phase 5.3 end-to-end: static-depth SSA `double` x87 FPU modeling compiles
    /// `fld dword; fsqrt; fadd qword; fchs; fstp qword; ret` directly to native
    /// ARM64EC `fcvt`/`fsqrt`/`fadd`/`fneg` on `d0..d15` with zero `GuestContext` traffic
    /// and zero forbidden ARM64EC registers.
    #[test]
    fn phase5_3_x87_static_depth_ssa_compiles_clean_to_d0_d15_and_zero_forbidden_regs() {
        let code: &[u8] = &[
            0xd9, 0x01,       // fld dword ptr [rcx]
            0xd9, 0xfa,       // fsqrt
            0xdc, 0x02,       // fadd qword ptr [rdx]
            0xd9, 0xe0,       // fchs
            0x41, 0xdd, 0x18, // fstp qword ptr [r8]
            0xc3,             // ret
        ];
        let mut func =
            lift_function("x87_ssa_f64", 0x140009000, code, &LiftConfig::default()).expect("lift");
        let tso_cfg = TsoConfig {
            has_volatile_metadata: true,
            volatile_meta: None,
            hardware_tso: false,
            relaxed_tso: false,
            store_release_non_loop_scalars: false,
            vector_relaxed: false,
            disable_loop_unroll: false,
            max_layer: 4,
        };
        passes::run_default_pipeline(&mut func, &tso_cfg);

        let (ir, obj) =
            compile_function_arm64ec(&func, &EmitOptions::default()).expect("compile -O2");
        assert!(ir.contains("fpext float"), "expected fpext float -> double:
{ir}");
        assert!(ir.contains("@llvm.sqrt.f64"), "expected @llvm.sqrt.f64:
{ir}");
        assert!(ir.contains("fadd double"), "expected fadd double:
{ir}");
        assert!(ir.contains("fneg double"), "expected fneg double:
{ir}");

        let disasm = disassemble_coff(&obj, "x87_ssa_f64");
        assert_zero_forbidden_ec_regs(&disasm);
        assert!(disasm.contains("fsqrt"), "expected native AArch64 fsqrt:
{disasm}");
        assert!(disasm.contains("fadd"), "expected native AArch64 fadd:
{disasm}");
        assert!(disasm.contains("fneg"), "expected native AArch64 fneg:
{disasm}");
    }

    /// Phase 5.2 end-to-end: Zero-cost native C++ EH (`invoke` / `landingpad` via x64 LSDA).
    /// Verifies that attaching `__gxx_personality_seh0` + `try`/`landingpad` emits LLVM
    /// `invoke ... unwind label %eh_lpad_*`, compiles cleanly at `-O2` ARM64EC with
    /// 0 forbidden EC registers, and adds **0 happy-path instructions** before `ret`.
    #[test]
    fn phase5_2_zero_cost_invoke_landingpad_has_zero_happy_path_bloat() {
        // sub rsp, 0x28; call rel32 (+0x1000); add rsp, 0x28; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xe8, 0x00, 0x10, 0x00, 0x00,
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut func =
            lift_function("eh_try_fn", 0x14000a000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        // 1. Baseline (no EH)
        let opts_no_eh = EmitOptions::default();
        let (ir_no_eh, _, _) =
            emit_guest_context_function_ir(&func, "eh_try_no_eh", &opts_no_eh, false)
                .expect("emit no_eh");
        let obj_no_eh = compile_ir_to_arm64ec_obj(&ir_no_eh, &opts_no_eh).expect("compile no_eh");
        let dis_no_eh = disassemble_coff(&obj_no_eh, "eh_try_no_eh");
        assert_zero_forbidden_ec_regs(&dis_no_eh);

        // 2. With Phase 5.2 zero-cost EH (`__gxx_personality_seh0`)
        let opts_eh = EmitOptions {
            eh_spec: Some(EhSpec {
                personality: EhPersonality::GxxSeh0,
                call_sites: vec![EhCallSiteSpec {
                    try_start_va: 0x14000a004,
                    try_end_va: 0x14000a009,
                    landing_pad_va: 0x14000a020,
                    is_cleanup_only: true,
                }],
            }),
            ..Default::default()
        };
        let (ir_eh, _, _) =
            emit_guest_context_function_ir(&func, "eh_try_with_eh", &opts_eh, false)
                .expect("emit with_eh");
        assert!(ir_eh.contains("personality ptr @__gxx_personality_seh0"), "missing personality:
{ir_eh}");
        assert!(ir_eh.contains("invoke void @__c86_ext_call"), "missing invoke:
{ir_eh}");
        assert!(ir_eh.contains("landingpad { ptr, i32 } cleanup"), "missing landingpad:
{ir_eh}");

        let obj_eh = compile_ir_to_arm64ec_obj(&ir_eh, &opts_eh).expect("compile with_eh");
        let dis_eh = disassemble_coff(&obj_eh, "eh_try_with_eh");
        assert_zero_forbidden_ec_regs(&dis_eh);

        // Count happy-path instructions up to and including the first `ret` instruction!
        let happy_insns = |dis: &str| -> usize {
            let mut in_text = false;
            let mut n = 0;
            for l in dis.lines() {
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
                    if p[2] == "ret" {
                        break;
                    }
                }
            }
            n
        };
        let h_no_eh = happy_insns(&dis_no_eh);
        let h_eh = happy_insns(&dis_eh);
        eprintln!("[aot-llvm-v2] Phase 5.2 EH happy-path insns: no_eh={h_no_eh}, with_eh={h_eh}");
        assert_eq!(h_no_eh, h_eh, "EH must add 0 happy-path instructions!
NO_EH:
{dis_no_eh}
WITH_EH:
{dis_eh}");
    }

    #[test]
    fn test_unknown127_rip_anchor_hoisting_emits_page_anchor_and_zero_forbidden_regs() {
        // Two RIP-relative loads in a high-VA PE function (>= 0x140000000):
        //   mov rax, [rip + 0x2000]
        //   add rax, [rip + 0x2008]
        //   ret
        let code: &[u8] = &[
            0x48, 0x8b, 0x05, 0x00, 0x20, 0x00, 0x00,
            0x48, 0x03, 0x05, 0x01, 0x20, 0x00, 0x00,
            0xc3,
        ];
        let mut func = aot_x86_ir::lift::lift_function(
            "rip_anchor_probe",
            0x1400210c0,
            code,
            &aot_x86_ir::lift::LiftConfig::default(),
        )
        .expect("lift rip_anchor_probe");
        aot_x86_ir::passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "rip_anchor_probe", &opts, false)
            .expect("emit rip_anchor_probe");
        assert!(
            ir.contains("%rip_anchor = call i64 asm \"\", \"=r,0\"(i64 %rip_anchor_raw)"),
            "expected %rip_anchor hoisting in IR:\n{ir}"
        );
        assert!(
            ir.contains("add i64 %rip_anchor,"),
            "expected %rip_anchor-relative address arithmetic in IR:\n{ir}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile rip_anchor_probe");
        let dis = disassemble_coff(&obj, "rip_anchor_probe");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn test_unknown132_tso_skip_relaxed_and_consecutive_dmb_ishst() {
        // Sequence:
        //   mov rax, [rcx]       ; TsoAcquire load -> fence acquire omitted because next shared op is TsoRelease store!
        //   mov [rsp-8], rax     ; Relaxed stack store (thread-private!)
        //   mov [rdx], rax       ; TsoRelease store #1 -> fence release (dmb ish)
        //   mov [rdx+8], r8      ; TsoRelease store #2 -> llvm.aarch64.dmb(10) (dmb ishst)!
        //   mov r9, [rcx+8]      ; TsoAcquire load -> resets store barrier state!
        //   mov [rdx+16], r9     ; TsoRelease store #3 -> fence release (dmb ish) again!
        //   ret
        let code: &[u8] = &[
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0x48, 0x89, 0x44, 0x24, 0xf8, // mov [rsp-8], rax
            0x48, 0x89, 0x02,             // mov [rdx], rax
            0x4c, 0x89, 0x42, 0x08,       // mov [rdx+8], r8
            0x4c, 0x8b, 0x49, 0x08,       // mov r9, [rcx+8]
            0x4c, 0x89, 0x4a, 0x10,       // mov [rdx+16], r9
            0xc3,                         // ret
        ];
        let mut func = aot_x86_ir::lift::lift_function(
            "tso_u132_probe",
            0x140022000,
            code,
            &aot_x86_ir::lift::LiftConfig::default(),
        )
        .expect("lift tso_u132_probe");
        aot_x86_ir::passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "tso_u132_probe", &opts, false)
            .expect("emit tso_u132_probe");
        assert!(
            !ir.contains("fence acquire"),
            "expected both TsoAcquire fence acquires omitted before TsoRelease stores:
{ir}"
        );
        assert!(
            ir.contains("fence release, !c86.tso.st_only !99"),
            "expected consecutive TsoRelease store to emit dmb ishst intrinsic:
{ir}"
        );
        assert_eq!(
            ir.matches("  fence release\n").count(),
            2,
            "expected exactly 2 full fence release (store #1 and store #3 after load):
{ir}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile tso_u132_probe");
        let dis = disassemble_coff(&obj, "tso_u132_probe");
        assert!(dis.contains("dmb	ishst"), "expected dmb ishst in disassembly:
{dis}");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn unknown133a_cross_page_v2_call_emits_noinline_and_same_page_remains_inlineable() {
        // Callee: lea rax, [rcx + 7]; ret
        let callee_code: &[u8] = &[0x48, 0x8d, 0x41, 0x07, 0xc3];
        // Caller (same page): call rel32(+0x100); ret  (at 0x140001000 -> target 0x140001105)
        let same_caller_code: &[u8] = &[0xe8, 0x00, 0x01, 0x00, 0x00, 0xc3];
        // Caller (cross page): call rel32(+0x2000); ret (at 0x140001000 -> target 0x140003005)
        let cross_caller_code: &[u8] = &[0xe8, 0x00, 0x20, 0x00, 0x00, 0xc3];

        let mut lift_cfg = LiftConfig::default();
        lift_cfg.known_callees.insert(0x140001105);
        lift_cfg.known_callees.insert(0x140003005);
        let mut callee_same = lift_function("callee_same", 0x140001105, callee_code, &lift_cfg).unwrap();
        let mut callee_cross = lift_function("callee_cross", 0x140003005, callee_code, &lift_cfg).unwrap();
        let mut caller_same = lift_function("caller_same", 0x140001000, same_caller_code, &lift_cfg).unwrap();
        let mut caller_cross = lift_function("caller_cross", 0x140001000, cross_caller_code, &lift_cfg).unwrap();
        let tso = aot_x86_ir::passes::tso_relax::TsoConfig::default();
        for f in [&mut callee_same, &mut callee_cross, &mut caller_same, &mut caller_cross] {
            aot_x86_ir::passes::run_default_pipeline(f, &tso);
        }

        let fast_map = fast_abi::build_v2_fast_callees(&[
            (callee_same.entry_rip, "callee_same", &callee_same),
            (callee_cross.entry_rip, "callee_cross", &callee_cross),
        ]);
        let opts = EmitOptions::default();

        let (ir_same, _, _) = emit_guest_context_function_ir_with_callees(&caller_same, "caller_same", &opts, true, &fast_map).unwrap();
        let (ir_cross, intr_cross, _) = emit_guest_context_function_ir_with_callees(&caller_cross, "caller_cross", &opts, true, &fast_map).unwrap();

        let same_call_line = ir_same.lines().find(|l| l.contains("@\"#callee_same_v2\"")).expect("same-page fast call");
        let cross_call_line = ir_cross.lines().find(|l| l.contains("@\"#callee_cross_v2\"")).expect("cross-page fast call");

        assert!(!same_call_line.contains("noinline"), "same-page _v2 call should remain inlineable: {same_call_line}");
        assert!(cross_call_line.contains("noinline"), "cross-page _v2 call MUST carry noinline (Unknown #133A): {cross_call_line}");
        // Unknown #133C: cross-page call must emit smc_epoch == 0 guard with cold @__c86_ext_call fallback;
        // same-page call must NOT emit the smc_epoch guard.
        assert!(!ir_same.contains("smc_chk_"), "same-page _v2 call should not emit smc_epoch guard");
        assert!(ir_cross.contains("smc_chk_"), "cross-page _v2 call MUST emit smc_epoch guard (Unknown #133C)");
        assert!(ir_cross.contains("@__c86_v2_smc_slow_") && ir_cross.contains(") cold"), "cross-page _v2 call MUST emit outlined cold smc_slow thunk call (Unknown #137)");
        let thunk_def = intr_cross.iter().find(|d| d.contains("@__c86_v2_smc_slow_") && d.contains("cold noinline")).expect("outlined cold noinline smc_slow thunk definition (Unknown #137)");
        assert!(thunk_def.contains("call void @__c86_ext_call"), "outlined smc_slow thunk MUST call @__c86_ext_call (Unknown #133C/#137)");

        // Verify both Android-2020 and Android-2024 feature sets compile cleanly through LLVM 21
        // with zero forbidden ARM64EC registers.
        let mut full_ir = String::new();
        full_ir.push_str("target triple = \"arm64ec-pc-windows-msvc\"\n");
        full_ir.push_str("declare void @__c86_ext_call(i64, ptr)\n");
        let (ir_callee, _, _) = emit_guest_context_function_ir_with_callees(&callee_cross, "callee_cross", &opts, true, &fast_map).unwrap();
        full_ir.push_str(&ir_callee);
        full_ir.push_str(&ir_cross);
        for d in &intr_cross {
            if !d.starts_with("declare void @__c86_ext_call") {
                full_ir.push_str(d);
                full_ir.push('\n');
            }
        }
        full_ir.push_str("!98 = !{!\"branch_weights\", i32 100000, i32 1}\n");
        for feats in ["+lse,+rcpc,+rcpc-immo", "+lse,+lse2,+rcpc,+rcpc-immo,+rcpc3"] {
            let mut popts = EmitOptions::default();
            popts.features = feats.to_string();
            let obj = compile_ir_to_arm64ec_obj(&full_ir, &popts)
                .unwrap_or_else(|e| panic!("LLVM 21 failed for features '{feats}': {e:?}"));
            let disasm = disassemble_coff(&obj, "caller_cross");
            assert_zero_forbidden_ec_regs(&disasm);
            // Because cross-page call is noinline, caller_cross must keep a `bl` call to callee_cross_v2!
            assert!(disasm.contains("\tbl\t"), "cross-page noinline call was unexpectedly inlined for {feats}:\n{disasm}");
            // Unknown #133C: smc_epoch != 0 branch must be present in disassembly.
            assert!(disasm.contains("cbnz") || disasm.contains("cbz"), "cross-page smc_epoch guard missing branch for {feats}:\n{disasm}");
        }
    }

    #[test]
    fn test_phase4_rcpc3_ldiapp_stilp_emission_and_no_libcalls() {
        use aot_x86_ir::lift::{lift_function, LiftConfig};
        use aot_x86_ir::passes::align_provenance::AlignInfo;
        use aot_x86_ir::passes::run_default_pipeline;
        use aot_x86_ir::passes::tso_relax::TsoConfig;

        // 1. Adjacent 16B-aligned 64-bit TSO loads + stores -> ldiapp + stilp
        //    mov rax, [rcx]; mov r8, [rcx+8]; mov [rdx], rax; mov [rdx+8], r8; ret
        let pair_code: &[u8] = &[
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0x4c, 0x8b, 0x41, 0x08,       // mov r8, [rcx+8]
            0x48, 0x89, 0x02,             // mov [rdx], rax
            0x4c, 0x89, 0x42, 0x08,       // mov [rdx+8], r8
            0xc3,                         // ret
        ];
        // 2. 16B-aligned V128 TSO load + store -> ldiapp + stilp
        //    movdqu xmm0, [rcx]; movdqu [rdx], xmm0; ret
        let v128_code: &[u8] = &[
            0xf3, 0x0f, 0x6f, 0x01,       // movdqu xmm0, [rcx]
            0xf3, 0x0f, 0x7f, 0x02,       // movdqu [rdx], xmm0
            0xc3,                         // ret
        ];
        // 3. Unaligned (8B-aligned) V128 load -> MUST NOT emit atomic i128 (no __atomic_load!)
        //    movdqu xmm0, [rcx+8]; movdqu [rdx+8], xmm0; ret
        let unaligned_v128_code: &[u8] = &[
            0xf3, 0x0f, 0x6f, 0x41, 0x08, // movdqu xmm0, [rcx+8]
            0xf3, 0x0f, 0x7f, 0x42, 0x08, // movdqu [rdx+8], xmm0
            0xc3,                         // ret
        ];

        let mut f_pair = lift_function("rcpc3_pair", 0x140003000, pair_code, &LiftConfig::default()).unwrap();
        let mut f_v128 = lift_function("rcpc3_v128", 0x140003100, v128_code, &LiftConfig::default()).unwrap();
        let mut f_un = lift_function("rcpc3_unaligned", 0x140003200, unaligned_v128_code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut f_pair, &TsoConfig::default());
        run_default_pipeline(&mut f_v128, &TsoConfig::default());
        run_default_pipeline(&mut f_un, &TsoConfig::default());

        let mut opts = EmitOptions::default();
        opts.features = "+lse,+lse2,+rcpc,+rcpc-immo,+rcpc3".to_string();
        opts.param_aligns.insert(Gpr::Rcx, AlignInfo { align: 16, rem: 0 });
        opts.param_aligns.insert(Gpr::Rdx, AlignInfo { align: 16, rem: 0 });

        let ir_pair = emit_function_ir(&f_pair, &opts).unwrap();
        let ir_v128 = emit_function_ir(&f_v128, &opts).unwrap();
        let ir_un = emit_function_ir(&f_un, &opts).unwrap();

        assert!(ir_pair.contains("load atomic i128, ptr"), "pair load must fuse to atomic i128:\n{ir_pair}");
        assert!(ir_pair.contains("store atomic i128"), "pair store must fuse to atomic i128:\n{ir_pair}");
        assert!(ir_v128.contains("load atomic i128, ptr"), "V128 load must lower to atomic i128:\n{ir_v128}");
        assert!(ir_v128.contains("store atomic i128"), "V128 store must lower to atomic i128:\n{ir_v128}");
        assert!(!ir_un.contains("load atomic i128"), "8B-aligned V128 MUST NOT emit atomic i128:\n{ir_un}");
        assert!(!ir_un.contains("store atomic i128"), "8B-aligned V128 MUST NOT emit atomic i128:\n{ir_un}");

        // Compile all 3 through LLVM 21.1.8 ARM64EC backend and verify actual ldiapp/stilp instructions!
        let obj_pair = compile_ir_to_arm64ec_obj(&ir_pair, &opts).expect("LLVM 21.1.8 compile pair failed");
        let obj_v128 = compile_ir_to_arm64ec_obj(&ir_v128, &opts).expect("LLVM 21.1.8 compile v128 failed");
        let obj_un = compile_ir_to_arm64ec_obj(&ir_un, &opts).expect("LLVM 21.1.8 compile unaligned failed");
        assert!(!obj_pair.is_empty() && !obj_v128.is_empty() && !obj_un.is_empty());

        // Check for __atomic_load / __atomic_store symbols in COFF bytes (must be 0!)
        for (name, obj) in [("pair", &obj_pair), ("v128", &obj_v128), ("unaligned", &obj_un)] {
            let has_libcall = obj.windows(13).any(|w| w == b"__atomic_load" || w == b"__atomic_stor");
            assert!(!has_libcall, "{name} emitted forbidden __atomic_* libcall!");
        }
    }

    #[test]
    fn test_phase5_single_thread_guarded_emits_post_ext_call_mt_bailout_and_tso_ignores_mt_bit() {
        // Function calling an external address (e.g. CreateThread) then storing to [rcx].
        // 48 83 ec 28          sub rsp, 0x28
        // ff d2                call rdx
        // 48 c7 01 2a 00 00 00 mov qword ptr [rcx], 42
        // 48 83 c4 28          add rsp, 0x28
        // c3                   ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xff, 0xd2,
            0x48, 0xc7, 0x01, 0x2a, 0x00, 0x00, 0x00,
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut func = lift_function("st_guard_test", 0x140004000, code, &LiftConfig::default()).unwrap();
        let mut tcfg = TsoConfig::default();
        tcfg.relaxed_tso = true; // relaxed ST
        aot_x86_ir::passes::run_default_pipeline(&mut func, &tcfg);

        let mut opts = EmitOptions::default();
        opts.single_thread_guarded = true;
        let (ir, intrs, needs_deopt) = emit_guest_context_function_ir_with_callees(
            &func,
            "st_guard_test_st",
            &opts,
            true,
            &BTreeMap::new(),
        ).unwrap();

        assert!(!needs_deopt, "_st bailout uses direct state.rip store + ret void without --v2-deopt");
        assert!(ir.contains("st_mt_chk_"), "missing post-ext-call MT check:\n{ir}");
        assert!(ir.contains("4294967296"), "missing TSO_MT_FLAG (1<<32) mask:\n{ir}");
        assert!(ir.contains("%st_prip_") && ir.contains("ret void"), "missing direct state.rip bailout:\n{ir}");

        // Verify LLVM 21.1.8 ARM64EC compilation succeeds cleanly.
        let mut full_ir = String::from(
            "target datalayout = \"e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32\"\n             target triple = \"arm64ec-pc-windows-msvc\"\n             declare void @__c86_deopt_exit(i64)\n"
        );
        for d in intrs {
            full_ir.push_str(&d);
            full_ir.push('\n');
        }
        full_ir.push_str(&ir);
        let obj = compile_ir_to_arm64ec_obj(&full_ir, &opts).expect("LLVM 21.1.8 compile _st failed");
        assert!(!obj.is_empty());
    }

    #[test]
    fn unknown149_v2fast_inner_saves_and_restores_state_around_ext_call() {
        // Simulates KittyToy md5_process: push r14; mov r14, 0x1ce97079; call external_fn; pop r14; ret
        // r15 is untouched (omitted from V2FastInner entry_gprs) and must never be overwritten with 0.
        let code: &[u8] = &[
            0x41, 0x56,                                     // push r14
            0x41, 0xbe, 0x79, 0x70, 0xe9, 0x1c,             // mov r14d, 0x1ce97079
            0xe8, 0x00, 0x10, 0x00, 0x00,                   // call +0x1000 (external)
            0x41, 0x5e,                                     // pop r14
            0xc3,                                           // ret
        ];
        let mut lcfg = LiftConfig::default();
        lcfg.known_callees.insert(0x140010000 + 13 + 0x1000);
        let mut func = lift_function("u149_md5_like", 0x140010000, code, &lcfg).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut fast_map = BTreeMap::new();
        fast_map.insert(
            func.entry_rip,
            fast_abi::V2FastCallee {
                sym: "u149_md5_like".to_string(),
                guest_page_start: func.entry_rip >> 12,
                guest_page_end: func.entry_rip >> 12,
                guest_bytes: 32,
                needs_state: true,
                clobbers_state: true,
                entry_gprs: vec![Gpr::Rcx, Gpr::Rdx, Gpr::Rsp],
                entry_xmms: vec![],
                out_gprs: vec![Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rsp, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11],
                out_xmms: vec![],
                no_escape_gprs: 0,
                param_aligns: BTreeMap::new(),
            },
        );
        let opts = EmitOptions::default();
        let (ir, _intr, _deopt) = emit_guest_context_function_ir_with_callees(
            &func, "u149_md5_like", &opts, false, &fast_map,
        ).expect("emit");
        // Locate the V2FastInner body (define ... @"#u149_md5_like_v2")
        let inner_start = ir.find("@\"#u149_md5_like_v2\"").expect("inner v2 body");
        let inner_end = ir[inner_start..].find("\n}\n").map(|i| inner_start + i).unwrap_or(ir.len());
        let inner_ir = &ir[inner_start..inner_end];
        assert!(
            inner_ir.contains("call void @__c86_ext_call"),
            "inner body must invoke @__c86_ext_call:\n{inner_ir}"
        );
        // Slot 14 (r14) MUST be saved before and restored after @__c86_ext_call!
        let ext_pos = inner_ir.find("call void @__c86_ext_call").unwrap();
        let before_ext = &inner_ir[..ext_pos];
        let after_ext = &inner_ir[ext_pos..];
        assert!(
            before_ext.contains("getelementptr inbounds i64, ptr %state, i64 14"),
            "r14 slot must be saved before @__c86_ext_call:\n{before_ext}"
        );
        assert!(
            after_ext.contains("getelementptr inbounds i64, ptr %state, i64 14"),
            "r14 slot must be restored after @__c86_ext_call:\n{after_ext}"
        );
        // Untouched r15 (slot 15) must NOT be written with 0 before @__c86_ext_call.
        assert!(
            !before_ext.contains("getelementptr inbounds i64, ptr %state, i64 15"),
            "untouched r15 slot must NOT be clobbered before @__c86_ext_call:\n{before_ext}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "u149_md5_like_v2");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn unknown148_indirect_tail_jump_emits_fast_tail_exit_without_deopt() {
        // mov rax, rcx; jmp rax
        let code: &[u8] = &[0x48, 0x89, 0xc8, 0xff, 0xe0];
        let mut func = lift_function("u148_tail_jmp", 0x140020000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert!(
            func.blocks.iter().any(|b| matches!(b.term, aot_x86_ir::Terminator::TailJump { .. })),
            "indirect tail jump must lift to Terminator::TailJump"
        );
        let opts = EmitOptions::default();
        let (ir, _intr, needs_deopt) = emit_guest_context_function_ir_with_callees(
            &func, "u148_tail_jmp", &opts, false, &BTreeMap::new(),
        ).expect("emit");
        assert!(!needs_deopt, "TailJump must NOT require --v2-deopt");
        assert!(!ir.contains("@__c86_deopt_exit"), "TailJump must NOT call @__c86_deopt_exit:\n{ir}");
        assert!(ir.contains("getelementptr inbounds i64, ptr %state, i64 20"), "TailJump must write %state->rip:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "u148_tail_jmp");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn unknown144_inline_memop_lowers_without_ext_call_or_libcalls() {
        // call rel32(+0x1000) (registered as memcpy thunk); ret
        let code: &[u8] = &[0xe8, 0x00, 0x10, 0x00, 0x00, 0xc3];
        let entry_va = 0x140030000u64;
        let thunk_va = entry_va + 5 + 0x1000;
        let mut func = lift_function("u144_memcpy_caller", entry_va, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.memop_targets.insert(thunk_va, InlineMemOp::Memcpy);
        let (ir, _intr, _deopt) = emit_guest_context_function_ir_with_callees(
            &func, "u144_memcpy_caller", &opts, false, &BTreeMap::new(),
        ).expect("emit");
        assert!(ir.contains("@__c86_inline_memcpy"), "must call @__c86_inline_memcpy:\n{ir}");
        assert!(!ir.contains("@__c86_ext_call"), "must NOT fall back to @__c86_ext_call:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "u144_memcpy_caller");
        assert_zero_forbidden_ec_regs(&dis);
        // Verify no unresolved external `bl memcpy` libcall was emitted by LLVM LoopIdiomRecognize!
        let dis_helper = disassemble_coff(&obj, "__c86_inline_memcpy");
        let h_start = dis_helper.find("<__c86_inline_memcpy>:").expect("helper symbol");
        let h_end = dis_helper[h_start..].find("\n\nDisassembly of section").map(|i| h_start + i).unwrap_or(dis_helper.len());
        let helper_body = &dis_helper[h_start..h_end];
        assert!(!helper_body.contains("bl\t"), "no-builtins inline memcpy must not emit bl libcall:\n{helper_body}");
        assert!(helper_body.contains("ldp\tq0, q1"), "inline memcpy should vectorize to NEON ldp/stp:\n{helper_body}");
    }

    #[test]
    fn unknown161_inline_strlen_lowers_without_ext_call_or_libcalls() {
        // call rel32(+0x1000) (registered as strlen thunk); ret
        let code: &[u8] = &[0xe8, 0x00, 0x10, 0x00, 0x00, 0xc3];
        let entry_va = 0x140031000u64;
        let thunk_va = entry_va + 5 + 0x1000;
        let mut func = lift_function("u161_strlen_caller", entry_va, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.memop_targets.insert(thunk_va, InlineMemOp::Strlen);
        let (ir, _intr, _deopt) = emit_guest_context_function_ir_with_callees(
            &func, "u161_strlen_caller", &opts, false, &BTreeMap::new(),
        ).expect("emit");
        assert!(ir.contains("@__c86_inline_strlen"), "must call @__c86_inline_strlen:\n{ir}");
        assert!(!ir.contains("@__c86_ext_call"), "must NOT fall back to @__c86_ext_call:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "u161_strlen_caller");
        assert_zero_forbidden_ec_regs(&dis);
        let dis_helper = disassemble_coff(&obj, "__c86_inline_strlen");
        let h_start = dis_helper.find("<__c86_inline_strlen>:").expect("helper symbol");
        let h_end = dis_helper[h_start..].find("\n\nDisassembly of section").map(|i| h_start + i).unwrap_or(dis_helper.len());
        let helper_body = &dis_helper[h_start..h_end];
        assert!(!helper_body.contains("bl\t"), "no-builtins inline strlen must not emit bl libcall:\n{helper_body}");
        assert!(helper_body.contains("ldrb"), "inline strlen should scan bytes with ldrb:\n{helper_body}");
    }

    #[test]
    fn unknown147_small_cross_page_helper_inlines_when_c86deps_enabled() {
        let callee_code: &[u8] = &[0x48, 0x8d, 0x41, 0x07, 0xc3]; // lea rax, [rcx+7]; ret (5B <= 128B)
        let cross_caller_code: &[u8] = &[0xe8, 0x00, 0x20, 0x00, 0x00, 0xc3]; // call +0x2000; ret
        let mut lift_cfg = LiftConfig::default();
        lift_cfg.known_callees.insert(0x140003005);
        let mut callee = lift_function("u147_small", 0x140003005, callee_code, &lift_cfg).unwrap();
        let mut caller = lift_function("u147_caller", 0x140001000, cross_caller_code, &lift_cfg).unwrap();
        let tso = TsoConfig::default();
        passes::run_default_pipeline(&mut callee, &tso);
        passes::run_default_pipeline(&mut caller, &tso);
        let fast_map = fast_abi::build_v2_fast_callees(&[(callee.entry_rip, "u147_small", &callee)]);
        let mut opts = EmitOptions::default();
        opts.cross_page_inline_max_bytes = 128;
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(&caller, "u147_caller", &opts, true, &fast_map).unwrap();
        let call_line = ir.lines().find(|l| l.contains("@\"#u147_small_v2\"")).expect("fast call");
        assert!(!call_line.contains("noinline"), "small pure cross-page helper should be inlineable with cross_page_inline_max_bytes=128: {call_line}");
        assert!(!ir.contains("smc_chk_"), "small pure cross-page helper should skip smc_chk_ when .c86deps enabled");
    }

    #[test]
    fn v39_cpuid_lowers_cleanly_without_fallback() {
        // mov eax, 1; xor ecx, ecx; cpuid; ret
        let code: &[u8] = &[
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0x31, 0xc9,                   // xor ecx, ecx
            0x0f, 0xa2,                   // cpuid
            0xc3,                         // ret
        ];
        let func = lift_function("v39_cpuid_fn", 0x140001000, code, &LiftConfig::default()).expect("lift cpuid");
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "v39_cpuid_fn", &opts, false).expect("emit cpuid");
        assert!(ir.contains("call <4 x i32> @__c86_cpuid"), "expected @__c86_cpuid call:\n{ir}");
        assert!(ir.contains("fence seq_cst"), "expected serializing fence seq_cst:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile cpuid");
        let disasm = disassemble_coff(&obj, "v39_cpuid_fn");
        assert_zero_forbidden_ec_regs(&disasm);
    }

    #[test]
    fn v39_v128_unaligned_tso_lowers_to_dual_ldapur_stlur_without_dmb() {
        // Unknown #152:
        // (a) Unknown-alignment V128 (`movdqu xmm0, [rcx]`) MUST NOT emit dual ldapur/stlur
        //     (87.5% cross-16B SIGBUS rate on real FEAT_LSE2 hardware).
        let unaligned_code: &[u8] = &[
            0xf3, 0x0f, 0x6f, 0x01, // movdqu xmm0, [rcx]
            0xf3, 0x0f, 0x7f, 0x02, // movdqu [rdx], xmm0
            0xc3,                   // ret
        ];
        let func_u = lift_function("v39_v128_unaligned", 0x140001000, unaligned_code, &LiftConfig::default()).expect("lift v128");
        let mut opts = EmitOptions::default();
        opts.features = "+lse,+lse2,+rcpc,+rcpc-immo".to_string();
        let (ir_u, _, _) = emit_guest_context_function_ir(&func_u, "v39_v128_unaligned", &opts, false).expect("emit v128");
        let obj_u = compile_ir_to_arm64ec_obj(&ir_u, &opts).expect("compile v128");
        let disasm_u = disassemble_coff(&obj_u, "v39_v128_unaligned");
        assert!(!disasm_u.contains("ldapur") && !disasm_u.contains("stlur"),
            "unknown-alignment V128 MUST fall back to ldr/str + dmb (Unknown #152):\n{disasm_u}");
        assert_zero_forbidden_ec_regs(&disasm_u);

        // (b) 8-byte-aligned V128 (`and rcx, -8; and rdx, -8; movdqu ...`): Phase B3 (v48)
        //     avoids splitting V128 into 2x GPR ldapur/stlur + ins/umov cross-domain transfers,
        //     lowering directly to native NEON `ldr q0` + single coalesced `dmb ish` + `str q0`.
        let aligned8_code: &[u8] = &[
            0x48, 0x83, 0xe1, 0xf8, // and rcx, -8
            0x48, 0x83, 0xe2, 0xf8, // and rdx, -8
            0xf3, 0x0f, 0x6f, 0x01, // movdqu xmm0, [rcx]
            0xf3, 0x0f, 0x7f, 0x02, // movdqu [rdx], xmm0
            0xc3,                   // ret
        ];
        let func_a = lift_function("v39_v128_align8", 0x140001100, aligned8_code, &LiftConfig::default()).expect("lift v128 a8");
        let (ir_a, _, _) = emit_guest_context_function_ir(&func_a, "v39_v128_align8", &opts, false).expect("emit v128 a8");
        let obj_a = compile_ir_to_arm64ec_obj(&ir_a, &opts).expect("compile v128 a8");
        let disasm_a = disassemble_coff(&obj_a, "v39_v128_align8");
        assert!(!disasm_a.contains("ldapur") && !disasm_a.contains("stlur"),
            "Phase B3: 8B-aligned V128 should stay in NEON (ldr/str q) rather than GPR ldapur/stlur:\n{disasm_a}");
        assert!(disasm_a.contains("ldr\tq0") && disasm_a.contains("str\tq0"),
            "expected native NEON ldr/str q0 for V128:\n{disasm_a}");
        assert_eq!(disasm_a.matches("dmb\tish").count(), 1,
            "expected single coalesced dmb ish between V128 load and store:\n{disasm_a}");
        assert_zero_forbidden_ec_regs(&disasm_a);
    }

    #[test]
    fn v48_inline_state_deopt_keeps_div_in_v2_without_c86_deopt_decl() {
        let code: &[u8] = &[
            0x31, 0xd2,       // xor edx, edx
            0x89, 0xc8,       // mov eax, ecx
            0xf7, 0xf1,       // div ecx
            0xc3,             // ret
        ];
        let func = lift_function("v48_div_inline_deopt", 0x140001660, code, &LiftConfig::default())
            .expect("lift div");
        let mut opts = EmitOptions::default();
        opts.opt_level = 2;
        opts.inline_state_deopt = true;
        let (ir, _needs_ext, needs_deopt) =
            emit_guest_context_function_ir(&func, "v48_div_inline_deopt", &opts, false)
                .expect("emit div with inline_state_deopt");
        assert!(!needs_deopt, "inline_state_deopt must NOT require @__c86_deopt_exit:\n{ir}");
        assert!(!ir.contains("@__c86_deopt_exit"), "IR must not call @__c86_deopt_exit:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile div with inline_state_deopt");
        let disasm = disassemble_coff(&obj, "v48_div_inline_deopt");
        assert_zero_forbidden_ec_regs(&disasm);
    }

    #[test]
    fn unknown153_inline_memop_does_not_poison_stack_escape() {
        // Callee takes pointer in rcx and calls inline memcpy (does not escape rcx).
        let callee_va = 0x140050000u64;
        let memcpy_va = 0x140060000u64;
        // push rsi (56); sub rsp, 0x28 (48 83 ec 28); call rel32 (e8 ...); add rsp, 0x28 (48 83 c4 28); pop rsi (5e); ret (c3)
        let mut callee_code = vec![0x56, 0x48, 0x83, 0xec, 0x28, 0xe8];
        let next_rip_after_call = callee_va as i64 + callee_code.len() as i64 + 4;
        let rel_callee_to_memcpy = (memcpy_va as i64 - next_rip_after_call) as i32;
        callee_code.extend_from_slice(&rel_callee_to_memcpy.to_le_bytes());
        callee_code.extend_from_slice(&[0x31, 0xc0, 0x48, 0x83, 0xc4, 0x28, 0x5e, 0xc3]);
        let mut cfg = LiftConfig::default(); cfg.known_callees.insert(memcpy_va);
        let mut callee_fn = lift_function("u153_callee", callee_va, &callee_code, &cfg).expect("lift callee");
        passes::run_default_pipeline(&mut callee_fn, &TsoConfig::default());

        let mut summaries = BTreeMap::new();
        summaries.insert(callee_va, fast_abi::summarize_v2_fast_callee(&callee_fn, "u153_callee").expect("summary"));

        // Without inline_memop_targets, callee conservatively escapes rcx.
        let without = fast_abi::build_v2_fast_callees_from_summaries_full(
            summaries.clone(),
            &BTreeSet::new(),
            &BTreeSet::new(),
        );
        assert!(without.get(&callee_va).map_or(true, |s| (s.no_escape_gprs & (1 << (Gpr::Rcx as u8))) == 0));

        // With memcpy_va in inline_memop_targets, callee is proven no_escape for rcx and !clobbers_state!
        let mut memops = BTreeSet::new();
        memops.insert(memcpy_va);
        let with = fast_abi::build_v2_fast_callees_from_summaries_full(
            summaries,
            &BTreeSet::new(),
            &memops,
        );
        assert_ne!(with[&callee_va].no_escape_gprs & (1 << (Gpr::Rcx as u8)), 0,
            "callee calling only inline memcpy must preserve no_escape for rcx");
        assert!(!with[&callee_va].clobbers_state,
            "callee calling only inline memcpy must not clobber %state");
        assert_ne!(with[&callee_va].no_escape_gprs & (1 << (Gpr::Rsi as u8)), 0,
            "prologue push rsi must not mark rsi as escaped");
        for req in [Gpr::Rcx, Gpr::Rdx, Gpr::R8] {
            assert!(with[&callee_va].entry_gprs.contains(&req),
                "callee calling inline memcpy MUST keep {:?} in entry_gprs: {:?}",
                req, with[&callee_va].entry_gprs);
        }
    }


    #[test]
    fn unknown150_inline_memop_preserves_unsynced_state_for_subsequent_ext_call() {
        // Reproduces Unknown #150 (zstd BMK_benchFunction & KittyToy 0x3a0fe0 crash):
        //   mov rbx, rcx            (modify callee-saved rbx -> now UNSYNCED vs %state.rbx!)
        //   call rel32(memset)      (lowered to @__c86_inline_memset, does NOT write %state)
        //   call rel32(ext_fn)      (lowered to @__c86_ext_call -> MUST flush rbx to %state.rbx!)
        //   mov rax, rbx            (uses post-ext_call rbx reloaded from %state.rbx)
        //   ret
        let code: &[u8] = &[
            0x48, 0x89, 0xcb,                   // mov rbx, rcx
            0xe8, 0x00, 0x10, 0x00, 0x00,       // call +0x1000 (memset)
            0xe8, 0x00, 0x20, 0x00, 0x00,       // call +0x2000 (external fn)
            0x48, 0x89, 0xd8,                   // mov rax, rbx
            0xc3,                               // ret
        ];
        let entry_va = 0x140040000u64;
        let memset_va = entry_va + 3 + 5 + 0x1000;
        let mut func = lift_function("u150_memop_then_ext", entry_va, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.memop_targets.insert(memset_va, InlineMemOp::Memset);
        let (ir, _intr, _deopt) = emit_guest_context_function_ir_with_callees(
            &func, "u150_memop_then_ext", &opts, false, &BTreeMap::new(),
        ).expect("emit");
        assert!(ir.contains("@__c86_inline_memset"), "must inline memset:
{ir}");
        assert!(ir.contains("@__c86_ext_call"), "must call @__c86_ext_call for second call:
{ir}");
        // Between @__c86_inline_memset and @__c86_ext_call, %state.rbx (slot 3 = gep i64, ptr %state, i64 3)
        // MUST be stored so @__c86_ext_call does not reload stale pre-prologue %state.rbx!
        let pos_memset = ir.find("@__c86_inline_memset(").expect("memset call");
        let pos_ext = ir.find("@__c86_ext_call(").expect("ext_call");
        assert!(pos_memset < pos_ext);
        let between = &ir[pos_memset..pos_ext];
        assert!(
            between.contains("getelementptr inbounds i64, ptr %state, i64 3"),
            "Unknown #150: modified rbx MUST be flushed to %state slot 3 before @__c86_ext_call after inline memset!
Between calls:
{between}"
        );
    }

    #[test]
    fn unknown151_passthrough_xmm_forwarded_to_v2fast_callee() {
        // Recursive / pass-through function reading XMM2 (`addss xmm0, xmm2`) and forwarding
        // XMM2 unmodified to a recursive `CallDirect` to itself (mirrors `stbtt__tesselate_curve`
        // `0x140071610` in `AIO-Graphics-Test-64bit.exe`). Must NEVER pass `zeroinitializer`!
        use aot_x86_ir::lift::{lift_function, LiftConfig};
        let va: u64 = 0x140071610;
        // 0: f3 0f 58 c2  addss xmm0, xmm2
        // 4: 85 c9        test ecx, ecx
        // 6: 74 08        je +8 (to ret at 0x10)
        // 8: 83 e9 01     sub ecx, 1
        // b: e8 f0 ff ff ff call va (0x140071610, rel32 = -16)
        // 10: c3          ret
        let code: [u8; 17] = [
            0xf3, 0x0f, 0x58, 0xc2,
            0x85, 0xc9,
            0x74, 0x08,
            0x83, 0xe9, 0x01,
            0xe8, 0xf0, 0xff, 0xff, 0xff,
            0xc3,
        ];
        let mut known = BTreeSet::new();
        known.insert(va);
        let cfg = LiftConfig {
            known_callees: known,
            ..LiftConfig::default()
        };
        let mut func = lift_function("tesselate", va, &code, &cfg).expect("lift recursive xmm fn");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast = build_v2_fast_callees(&[(va, "tesselate", &func)]);
        assert!(fast.contains_key(&va), "recursive xmm fn should be _v2fast");
        assert!(
            fast[&va].entry_xmms.contains(&Xmm(2)),
            "XMM2 must be in entry_xmms: {:?}",
            fast[&va].entry_xmms
        );
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(
            &func,
            "c86_aot_fn_tesselate",
            &EmitOptions::default(),
            false,
            &fast,
        )
        .expect("emit v2 IR");
        let fast_call_lines: Vec<&str> = ir
            .lines()
            .filter(|l| l.contains("call fastcc") && l.contains("tesselate"))
            .collect();
        assert!(!fast_call_lines.is_empty(), "expected recursive fastcc call in IR:\n{ir}");
        for line in &fast_call_lines {
            assert!(
                !line.contains("zeroinitializer"),
                "Unknown #151 regression: pass-through XMM2 was replaced with zeroinitializer: {line}"
            );
        }
    }

    #[test]
    fn unknown153_whole_program_no_escape_and_caller_passthrough_soundness() {
        // Mirrors ZSTD_decompressSequences_default (0x0ac1f0) -> ZSTD_execSequenceEnd (0x0ab560)
        // -> ZSTD_safecopy (0x0aacc0):
        // 1) helper `safecopy` pushes/pops RSI without reading RSI (`!need_gprs.contains(Rsi)`),
        //    and modifies RAX/R9.
        // 2) `exec_end` moves R9 -> RSI, calls `safecopy`, stores R12 to [RSI], and has an error
        //    branch leaving R8/R9 untouched at `ret`.
        // 3) `compute_whole_program_no_escape_gprs` must prove BOTH R8 and R9 are no_escape!
        use aot_x86_ir::lift::{lift_function, LiftConfig};
        let safecopy_va: u64 = 0x1400aacc0;
        let exec_va: u64 = 0x1400ab560;
        let caller_va: u64 = 0x1400ac1f0;
        let mut known = BTreeSet::new();
        known.insert(safecopy_va);
        known.insert(exec_va);
        let cfg = LiftConfig { known_callees: known, ..LiftConfig::default() };

        // safecopy: push rsi; mov rax, rcx; mov r9d, 0; pop rsi; ret
        let safecopy_code: [u8; 12] = [
            0x56,                         // push rsi
            0x48, 0x89, 0xc8,             // mov rax, rcx
            0x41, 0xb9, 0, 0, 0, 0,       // mov r9d, 0
            0x5e,                         // pop rsi
            0xc3,                         // ret
        ];
        // exec_end: push rsi; mov rsi, r9; test rdx, rdx; je +14 (to pop rsi; ret);
        //           mov r12, [r8]; call safecopy; mov [rsi], r12; pop rsi; ret
        let mut exec_code = vec![
            0x56,                   // 0: push rsi
            0x4c, 0x89, 0xce,       // 1: mov rsi, r9
            0x48, 0x85, 0xd2,       // 4: test rdx, rdx
            0x74, 0x0b,             // 7: je +11 (to 0x14: pop rsi; ret)
            0x4d, 0x8b, 0x20,       // 9: mov r12, [r8]
            0xe8, 0, 0, 0, 0,       // c: call safecopy (next = exec_va + 0x11)
            0x4c, 0x89, 0x26,       // 11: mov [rsi], r12
            0x5e,                   // 14: pop rsi
            0xc3,                   // 15: ret
        ];
        let rel = (safecopy_va as i64 - (exec_va as i64 + 0x11)) as i32;
        exec_code[0x0d..0x11].copy_from_slice(&rel.to_le_bytes());

        let mut f_safe = lift_function("safe", safecopy_va, &safecopy_code, &cfg).expect("lift safe");
        passes::run_default_pipeline(&mut f_safe, &TsoConfig::default());
        let mut f_exec = lift_function("exec", exec_va, &exec_code, &cfg).expect("lift exec");
        passes::run_default_pipeline(&mut f_exec, &TsoConfig::default());

        let mut sums = BTreeMap::new();
        sums.insert(safecopy_va, summarize_v2_fast_callee(&f_safe, "safe").unwrap());
        sums.insert(exec_va, summarize_v2_fast_callee(&f_exec, "exec").unwrap());
        let no_esc = compute_whole_program_no_escape_gprs(&sums, &BTreeSet::new());
        let exec_mask = no_esc.get(&exec_va).copied().unwrap_or(0);
        assert_ne!(exec_mask & (1u16 << (Gpr::R8 as u8)), 0, "exec_end R8 must be no_escape");
        assert_ne!(exec_mask & (1u16 << (Gpr::R9 as u8)), 0, "exec_end R9 must be no_escape");

        // Soundness check: if caller passes [rsp-0x10] in R8 to `exec_end`, and THEN stores
        // the returned R8 to [rcx] (global memory), `stack_provenance` MUST still mark escapes=true!
        let mut caller_code = vec![
            0x48, 0x83, 0xec, 0x28,             // 0: sub rsp, 0x28
            0x4c, 0x8d, 0x44, 0x24, 0x10,       // 4: lea r8, [rsp+0x10]
            0x4c, 0x8d, 0x4c, 0x24, 0x18,       // 9: lea r9, [rsp+0x18]
            0xe8, 0, 0, 0, 0,                   // e: call exec_end (next = caller_va + 0x13)
            0x4c, 0x89, 0x01,                   // 13: mov [rcx], r8  <-- ESCAPES returned R8!
            0x48, 0x8b, 0x44, 0x24, 0x10,       // 16: mov rax, [rsp+0x10]
            0x48, 0x83, 0xc4, 0x28,             // 1b: add rsp, 0x28
            0xc3,                               // 1f: ret
        ];
        let rel2 = (exec_va as i64 - (caller_va as i64 + 0x13)) as i32;
        caller_code[0x0f..0x13].copy_from_slice(&rel2.to_le_bytes());
        let mut f_caller = lift_function("caller", caller_va, &caller_code, &cfg).expect("lift caller");
        aot_x86_ir::passes::stack_provenance::run_with_callees(&mut f_caller, &no_esc);
        let saw_escaped_load = f_caller.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                X86Op::Load { prov: MemProvenance::GuestStackFrame { escapes: true, .. }, .. }
            )
        });
        assert!(
            saw_escaped_load,
            "Soundness check failed: storing CallResultGpr(R8) after no_escape call must mark stack escaped"
        );
    }


    #[test]
    fn phase_b3_android2022_respects_elided_loads_and_store_barrier_none() {
        // Store-free leaf with 3 loads (last load is elided by delay-set analysis)
        // followed by a second function with 2 back-to-back stores to different addresses
        // (first store only needs StoreStore, not full stlur/stlr).
        let load_code: &[u8] = &[
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0x4c, 0x8b, 0x41, 0x08,       // mov r8, [rcx+8]
            0x48, 0x01, 0xc0,             // add rax, rax
            0x4c, 0x01, 0xc0,             // add rax, r8
            0xc3,                         // ret
        ];
        let mut func = lift_function("b3_elide_leaf", 0x140050000, load_code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());

        let mut opts = EmitOptions::default();
        opts.features = "+lse,+lse2,+rcpc,+rcpc-immo".to_string(); // android-2022
        let ir = emit_function_ir(&func, &opts).expect("emit");

        let total_loads: usize = func.blocks.iter()
            .flat_map(|b| b.insts.iter())
            .filter(|inst| matches!(inst.op, aot_x86_ir::X86Op::Load { .. }))
            .count();
        let atomic_load_count = ir.matches("load atomic ").count();
        let ldapur_asm_count = ir.matches("ldapur").count();
        assert_eq!(total_loads, 2, "expected 2 loads in b3_elide_leaf");
        assert!(
            atomic_load_count + ldapur_asm_count < total_loads,
            "android-2022 must respect elide_load_acquire (atomic={atomic_load_count}, ldapur={ldapur_asm_count}, total={total_loads})!\nIR:\n{ir}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile b3_elide_leaf");
        let dis = disassemble_coff(&obj, "b3_elide_leaf");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn v44_psrld_var_pinsrw_rep_stosd_and_lock_inc_compile_clean_arm64ec() {
        // psrld xmm0, xmm1; pinsrw xmm0, eax, 3; lock inc qword ptr [rcx]; ret
        let code: &[u8] = &[
            0x31, 0xd2,                   // xor edx, edx (define flags before lock inc carry_in)
            0x66, 0x0f, 0xd2, 0xc1,       // psrld xmm0, xmm1
            0x66, 0x0f, 0xc4, 0xc0, 0x03, // pinsrw xmm0, eax, 3
            0xf0, 0x48, 0xff, 0x01,       // lock inc qword ptr [rcx]
            0xc3,                         // ret
        ];
        let mut func = lift_function("v44_sse_lock", 0x140060000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let ir = emit_function_ir(&func, &opts).expect("emit");
        assert!(ir.contains("atomicrmw add"), "LOCK INC must emit atomicrmw add:\n{ir}");
        assert!(ir.contains("lshr <4 x i32>"), "psrld xmm0, xmm1 must emit lshr <4 x i32>:\n{ir}");
        assert!(ir.contains("insertelement <8 x i16>"), "pinsrw must emit insertelement <8 x i16>:\n{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile v44_sse_lock");
        let dis = disassemble_coff(&obj, "v44_sse_lock");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn v45_unknown158_deopt_and_div_trap_apply_aslr_image_slide() {
        // 1. Entry-instruction deopt (`fninit` = db e3; ret) — same pattern as `fpreset` in zstd.exe.
        let code_deopt: &[u8] = &[0xdb, 0xe3, 0xc3];
        let mut func = lift_function("v45_fpreset_deopt", 0x140114570, code_deopt, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "v45_fpreset_deopt", &opts, false).expect("emit");
        assert!(
            ir.contains("%image_slide = load i64"),
            "Terminator::Deopt must count toward rip_rel_count and load %image_slide:
{ir}"
        );
        assert!(
            ir.contains("add i64 %image_slide, 5369841008") || ir.contains("add i64 %rip_anchor"),
            "Terminator::Deopt must slide guest_rip (0x140114570 = 5369841008) by %image_slide:
{ir}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile v45_fpreset_deopt");
        let dis = disassemble_coff(&obj, "#v45_fpreset_deopt");
        assert_zero_forbidden_ec_regs(&dis);

        // 2. Integer `div rcx` (#DE trap path) must also load %image_slide and slide guest_rip.
        let code_div: &[u8] = &[0x48, 0xf7, 0xf1, 0xc3]; // div rcx; ret
        let mut func_div = lift_function("v45_div_slide", 0x140020000, code_div, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func_div, &TsoConfig::default());
        let (ir_div, _, _) = emit_guest_context_function_ir(&func_div, "v45_div_slide", &opts, false).expect("emit div");
        assert!(
            ir_div.contains("%image_slide = load i64"),
            "X86Op::Div #DE trap must count toward rip_rel_count and load %image_slide:
{ir_div}"
        );
        assert!(
            ir_div.contains("add i64 %image_slide, 5368840192") || ir_div.contains("add i64 %rip_anchor"),
            "X86Op::Div #DE trap must slide guest_rip (0x140020000 = 5368840192):
{ir_div}"
        );
        let obj_div = compile_ir_to_arm64ec_obj(&ir_div, &opts).expect("compile v45_div_slide");
        let dis_div = disassemble_coff(&obj_div, "#v45_div_slide");
        assert_zero_forbidden_ec_regs(&dis_div);
    }

    #[test]
    fn v45_phase_a2_fstp_ext80_and_direct_tail_jump_compile_clean_arm64ec() {
        // 1. `fld qword ptr [rcx]; fstp tbyte ptr [rdx]; ret` (closes __mingw_pformat fallback)
        let code_x87: &[u8] = &[
            0xdd, 0x01, // fld qword ptr [rcx]
            0xdb, 0x3a, // fstp tbyte ptr [rdx]
            0xc3,       // ret
        ];
        let mut func = lift_function("v45_fstp_ext80", 0x1401179a0, code_x87, &LiftConfig::default()).expect("lift");
        assert!(!func.blocks.iter().any(|b| matches!(b.term, aot_x86_ir::Terminator::Deopt { .. })), "fstp m80fp must not emit Terminator::Deopt");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "v45_fstp_ext80", &opts, false).expect("emit fstp");
        assert!(ir.contains("llvm.ctlz.i64"), "ext80 conversion must handle subnormals via llvm.ctlz.i64:
{ir}");
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile v45_fstp_ext80");
        let dis = disassemble_coff(&obj, "#v45_fstp_ext80");
        assert_zero_forbidden_ec_regs(&dis);

        // 2. Direct sibling tail-call `jmp +0x1000` (outside function body) -> TailJump with zero Deopt
        let code_tail: &[u8] = &[0xe9, 0xfb, 0x0f, 0x00, 0x00]; // jmp 0x1400b72a0
        let mut func_t = lift_function("v45_sibling_tail", 0x1400b62a0, code_tail, &LiftConfig::default()).expect("lift");
        assert!(!func_t.blocks.iter().any(|b| matches!(b.term, aot_x86_ir::Terminator::Deopt { .. })), "direct sibling tail-call must emit TailJump, not Deopt");
        passes::run_default_pipeline(&mut func_t, &TsoConfig::default());
        let (ir_t, _, _) = emit_guest_context_function_ir(&func_t, "v45_sibling_tail", &opts, false).expect("emit tail");
        assert!(ir_t.contains("%image_slide") || ir_t.contains("%rip_anchor"), "direct TailJump must slide target VA:
{ir_t}");
        let obj_t = compile_ir_to_arm64ec_obj(&ir_t, &opts).expect("compile v45_sibling_tail");
        let dis_t = disassemble_coff(&obj_t, "#v45_sibling_tail");
        assert_zero_forbidden_ec_regs(&dis_t);
    }

    #[test]
    fn v45_phase_a3_barrier_heavy_loop_disables_unroll_without_force_count() {
        // Loop with >= 4 TSO barriers (4 unaligned heap stores in a loop) must attach
        // `!llvm.loop !96` with `llvm.loop.unroll.disable` (Unknown #159: NEVER `unroll.count`!).
        let code: &[u8] = &[
            // loop:
            0x48, 0x89, 0x41, 0x01, // mov [rcx+1], rax
            0x48, 0x89, 0x41, 0x09, // mov [rcx+9], rax
            0x48, 0x89, 0x41, 0x11, // mov [rcx+17], rax
            0x48, 0x89, 0x41, 0x19, // mov [rcx+25], rax
            0x48, 0xff, 0xca,       // dec rdx
            0x75, 0xeb,             // jnz loop
            0xc3,                   // ret
        ];
        let mut func = lift_function("v45_barrier_loop", 0x14003be10, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "v45_barrier_loop", &opts, false).expect("emit");
        assert!(ir.contains("!llvm.loop !96"), "barrier-heavy loop must attach !llvm.loop !96:
{ir}");
        assert!(ir.contains("llvm.loop.unroll.disable"), "metadata must use llvm.loop.unroll.disable:
{ir}");
        assert!(!ir.contains("llvm.loop.unroll.count"), "Unknown #159: must NOT emit force-unroll llvm.loop.unroll.count:
{ir}");
    }

    #[test]
    fn v47_hotfix_v2fast_with_div_emits_valid_image_slide_and_compiles() {
        // Overwrite 7 GPRs before `div rcx` so 9 entry GPRs remain live in deopt.live_gprs
        // (mirrors KittyToy 0x141a462bf, exercising Phase C4 11-GPR cap with needs_state=true):
        // xor r8d,r8d; xor r9d,r9d; xor r10d,r10d; xor r11d,r11d; xor ebx,ebx; xor esi,esi; xor edi,edi; xor edx,edx; div rcx; ret
        let code: &[u8] = &[
            0x41, 0xb8, 0x00, 0x00, 0x00, 0x00, // mov r8d, 0
            0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, // mov r9d, 0
            0x41, 0xba, 0x00, 0x00, 0x00, 0x00, // mov r10d, 0
            0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, // mov r11d, 0
            0xbe, 0x00, 0x00, 0x00, 0x00,       // mov esi, 0
            0xba, 0x00, 0x00, 0x00, 0x00,       // mov edx, 0
            0x48, 0x85, 0xc9,                   // test rcx, rcx (kills EntryFlags)
            0x48, 0xf7, 0xf1, // div rcx
            0xc3,             // ret
        ];
        let va = 0x140030000u64;
        let mut func = lift_function("div_9gpr", va, code, &LiftConfig::default()).unwrap();
        aot_x86_ir::passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let sum = summarize_v2_fast_callee(&func, "div_9gpr").expect("div_9gpr should summarize");
        let mut summaries = BTreeMap::new();
        summaries.insert(va, sum);
        let fast = build_v2_fast_callees_from_summaries(summaries);
        // Unknown #164: has_deopt functions stay GuestContext (not _v2fast) so deopt unwind
        // always has guest return addresses on [rsp] and valid outer frame state.
        assert!(!fast.contains_key(&va), "Unknown #164: 9-GPR div fn must stay GuestContext");
        let opts = EmitOptions::default();
        let (ir, _, needs_deopt) =
            emit_guest_context_function_ir_with_callees(&func, "div_9gpr", &opts, false, &fast)
                .expect("V2FastInner with Div must emit without error");
        assert!(needs_deopt);
        assert!(ir.contains("%image_slide = load i64"), "V2FastInner with Div must load %image_slide:\n{ir}");
        let mut full_ir = ir;
        if !full_ir.contains("declare void @__c86_deopt_exit") {
            full_ir.push_str("\ndeclare void @__c86_deopt_exit(i64) #1\nattributes #1 = { cold noreturn }\n");
        }
        let obj = compile_ir_to_arm64ec_obj(&full_ir, &opts)
            .expect("LLVM must parse and compile V2FastInner with Div cleanly");
        assert!(!obj.is_empty());
    }

    #[test]
    fn test_phase_c3_rep_movsb_boundary_fences() {
        // cld; rep movsb; ret
        let code: &[u8] = &[0xfc, 0xf3, 0xa4, 0xc3];
        let mut func = lift_function("rep_movsb_fn", 0x140004000, code, &LiftConfig::default()).unwrap();
        aot_x86_ir::passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.tso_memop_fences = true;
        let (ir_strict, _, _) = emit_guest_context_function_ir(&func, "rep_movsb_fn", &opts, true).unwrap();
        assert!(ir_strict.contains("fence release"), "strict RepMovs must emit entry fence release:
{ir_strict}");
        assert!(ir_strict.contains("fence acquire"), "strict RepMovs must emit exit fence acquire:
{ir_strict}");
        opts.tso_memop_fences = false;
        let (ir_rel, _, _) = emit_guest_context_function_ir(&func, "rep_movsb_fn", &opts, true).unwrap();
        assert!(!ir_rel.contains("fence release"), "relaxed RepMovs must emit 0 boundary fences:
{ir_rel}");
    }

    #[test]
    fn v49_p05_inline_memcmp_strcmp_strchr_memchr_compile_arm64ec() {
        let thunk_va = 0x140020000u64;
        // call rel32 (thunk_va); ret
        let caller_va = 0x140010000u64;
        let rel = (thunk_va as i64 - (caller_va as i64 + 5)) as i32;
        let mut code = vec![0xe8];
        code.extend_from_slice(&rel.to_le_bytes());
        code.push(0xc3);
        for (op, expected_sym) in [
            (InlineMemOp::Memcmp, "@__c86_inline_memcmp"),
            (InlineMemOp::Strcmp, "@__c86_inline_strcmp"),
            (InlineMemOp::Strchr, "@__c86_inline_strchr"),
            (InlineMemOp::Memchr, "@__c86_inline_memchr"),
        ] {
            let mut func = lift_function("v49_memop_caller", caller_va, &code, &LiftConfig::default()).unwrap();
            passes::run_default_pipeline(&mut func, &TsoConfig::default());
            let mut opts = EmitOptions::default();
            opts.memop_targets.insert(thunk_va, op);
            let (ir, _, _) = emit_guest_context_function_ir(&func, "v49_memop_caller", &opts, false).unwrap();
            assert!(ir.contains(expected_sym), "expected {expected_sym} in IR:\n{ir}");
            assert!(!ir.contains("@__c86_ext_call"), "inline {op:?} must bypass @__c86_ext_call:\n{ir}");
            let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile inline memop");
            let dis = disassemble_coff(&obj, "#v49_memop_caller");
            assert_zero_forbidden_ec_regs(&dis);
        }
    }

    #[test]
    fn v49_p06_known_zero_upper32_elides_redundant_loop_zext() {
        // xor eax, eax; loop: add eax, 1; mov edx, eax; cmp eax, ecx; jb loop; mov eax, edx; ret
        let code: &[u8] = &[
            0x31, 0xc0,             // xor eax, eax
            0x83, 0xc0, 0x01,       // add eax, 1
            0x89, 0xc2,             // mov edx, eax
            0x39, 0xc8,             // cmp eax, ecx
            0x72, 0xf7,             // jb -9
            0x89, 0xd0,             // mov eax, edx
            0xc3,                   // ret
        ];
        let mut func = lift_function("v49_zero_u32", 0x140030000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir(&func, "v49_zero_u32", &opts, false).unwrap();
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile v49_zero_u32");
        let dis = disassemble_coff(&obj, "#v49_zero_u32");
        assert_zero_forbidden_ec_regs(&dis);
        // `mov edx, eax` and `mov eax, edx` should not re-emit redundant zext i32 -> i64 on known-zero-upper32 values.
        let zext_cnt = ir.matches("zext i32 ").count();
        assert!(zext_cnt <= 2, "expected <=2 zext i32 after known_zero_upper32 pruning, got {zext_cnt}:\n{ir}");
    }

    #[test]
    fn v49_p11_fastcc_16_entry_gprs_with_state_compiles_arm64ec() {
        // Function that passes all 16 GPRs + ptr %state into a _v2fast inner function.
        let code: &[u8] = &[0x48, 0x01, 0xd1, 0x48, 0x89, 0xc8, 0xc3]; // add rcx, rdx; mov rax, rcx; ret
        let mut func = lift_function("v49_16gpr_fast", 0x140040000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let sig = V2FastCallee {
            sym: "v49_16gpr_fast".to_string(),
            guest_page_start: 0x140040,
            guest_page_end: 0x140040,
            guest_bytes: code.len() as u32,
            needs_state: true,
            clobbers_state: true,
            entry_gprs: vec![
                Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx, Gpr::Rsp, Gpr::Rbp, Gpr::Rsi, Gpr::Rdi,
                Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
            ],
            entry_xmms: vec![],
            out_gprs: vec![Gpr::Rax, Gpr::Rsp],
            out_xmms: vec![],
            no_escape_gprs: 0,
            param_aligns: BTreeMap::new(),
        };
        let mut fast_map = BTreeMap::new();
        fast_map.insert(0x140040000u64, sig);
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(&func, "v49_16gpr_fast", &opts, false, &fast_map).unwrap();
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile 16-GPR + %state fastcc ARM64EC");
        let dis = disassemble_coff(&obj, "#v49_16gpr_fast");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn v50_p12_pic1_and_p14_pgo_hints_compile_clean_arm64ec() {
        // Loop calling indirect function pointer `[rbx]` `edx` times:
        //   push rbx; push rsi; sub rsp, 0x28
        //   mov rbx, rcx; mov esi, edx
        // loop:
        //   call qword ptr [rbx]
        //   dec esi
        //   jne loop
        //   add rsp, 0x28; pop rsi; pop rbx; ret
        let code: &[u8] = &[
            0x53, 0x56, 0x48, 0x83, 0xec, 0x28,
            0x48, 0x89, 0xcb, 0x89, 0xd6,
            0xff, 0x13,             // call qword ptr [rbx]
            0xff, 0xce,             // dec esi
            0x75, 0xfa,             // jne -6 (back to call [rbx])
            0x48, 0x83, 0xc4, 0x28, 0x5e, 0x5b, 0xc3,
        ];
        let mut func = lift_function("pic1_loop", 0x140008000, code, &LiftConfig::default()).unwrap();
        aot_x86_ir::passes::run_default_pipeline(&mut func, &aot_x86_ir::passes::tso_relax::TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.enable_pic1 = true;
        opts.pgo_hint = PgoFnHint::Hot;
        let (ir, intrs, _) = emit_guest_context_function_ir_with_callees(
            &func,
            "pic1_loop",
            &opts,
            false,
            &BTreeMap::new(),
        )
        .expect("emit PIC-1 loop IR");
        assert!(ir.contains("@__c86_pic1_miss"), "loop-nested CallExternal must emit PIC-1:\n{ir}");
        assert!(
            intrs.iter().any(|d| d.contains("internal global [4 x i64] zeroinitializer")),
            "PIC-1 must emit per-callsite 4x i64 global: {intrs:?}"
        );
        let obj = aot_llvm_sys::compile_ir(&ir, &opts.triple, &opts.cpu, &opts.features, 2)
            .expect("PIC-1 IR must compile cleanly to ARM64EC");
        assert!(obj.object_bytes.len() > 64);

        // Also verify Cold hint emits `cold optsize`
        opts.enable_pic1 = false;
        opts.pgo_hint = PgoFnHint::Cold;
        let (ir_cold, _, _) = emit_guest_context_function_ir_with_callees(
            &func,
            "pic1_loop_cold",
            &opts,
            false,
            &BTreeMap::new(),
        )
        .expect("emit cold IR");
        assert!(ir_cold.contains("cold optsize"), "Cold PgoFnHint must emit `cold optsize`:\n{ir_cold}");
    }

    #[test]
    fn v50_p11_part2b_same_page_direct_tail_jump_v2fast_compiles_arm64ec() {
        // Wrapper at 0x140005000: add rcx, 1; jmp 0x140005040 (same page)
        let wrap_code: &[u8] = &[0x48, 0x83, 0xc1, 0x01, 0xe9, 0x37, 0x00, 0x00, 0x00];
        // Target at 0x140005040: mov rax, rcx; ret
        let tgt_code: &[u8] = &[0x48, 0x89, 0xc8, 0xc3];
        let mut f_wrap = lift_function("tj_wrap", 0x140005000, wrap_code, &LiftConfig::default()).unwrap();
        let mut f_tgt = lift_function("tj_tgt", 0x140005040, tgt_code, &LiftConfig::default()).unwrap();
        let tso = aot_x86_ir::passes::tso_relax::TsoConfig::default();
        aot_x86_ir::passes::run_default_pipeline(&mut f_wrap, &tso);
        aot_x86_ir::passes::run_default_pipeline(&mut f_tgt, &tso);
        let fast = build_v2_fast_callees(&[
            (0x140005000, "tj_wrap", &f_wrap),
            (0x140005040, "tj_tgt", &f_tgt),
        ]);
        let opts = EmitOptions::default();
        let (ir_tgt, intrs_t, _) = emit_guest_context_function_ir_with_callees(&f_tgt, "tj_tgt", &opts, false, &fast).unwrap();
        let (ir_wrap, intrs_w, _) = emit_guest_context_function_ir_with_callees(&f_wrap, "tj_wrap", &opts, true, &fast).unwrap();
        assert!(ir_wrap.contains("call fastcc { i64, i64 } @\"#tj_tgt_v2\""), "same-page TailJump wrapper should call _v2fast callee directly:\n{ir_wrap}");
        assert!(!ir_wrap.contains("sub i64 %v4, 8"), "TailJump must pass RSP as-is without sub rsp, 8:\n{ir_wrap}");
        let mut full = format!("{ir_tgt}\n{ir_wrap}\n");
        let mut all_i = intrs_t;
        all_i.extend(intrs_w);
        for d in all_i {
            full.push_str(&d);
            full.push('\n');
        }
        let obj = aot_llvm_sys::compile_ir(&full, &opts.triple, &opts.cpu, &opts.features, 2)
            .expect("P1.1 Part 2B TailJump _v2fast must compile cleanly to ARM64EC");
        assert!(obj.object_bytes.len() > 64);
    }

    #[test]
    fn v51_bug2_v2fast_calling_clobbers_state_callee_saves_unreturned_volatiles() {
        // Outer _v2fast caller (0x140009000) calls inner _v2fast clobbers_state callee (0x140009040)
        // and then restores/preserves rdx (not in outer.out_gprs).
        // Caller: sub rsp, 0x28; call 0x140009040; add rsp, 0x28; mov eax, 1; ret
        let caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,             // sub rsp, 0x28
            0xe8, 0x37, 0x00, 0x00, 0x00,       // call 0x140009040
            0x48, 0x83, 0xc4, 0x28,             // add rsp, 0x28
            0xb8, 0x01, 0x00, 0x00, 0x00,       // mov eax, 1
            0xc3,                               // ret
        ];
        // Callee at 0x140009040: sub rsp, 0x28; call rax; add rsp, 0x28; ret
        let callee_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xff, 0xd0,
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut f_caller = lift_function("v51_outer", 0x140009000, caller_code, &LiftConfig::default()).unwrap();
        let mut f_callee = lift_function("v51_inner", 0x140009040, callee_code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut f_caller, &TsoConfig::default());
        passes::run_default_pipeline(&mut f_callee, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[
            (f_caller.entry_rip, "v51_outer", &f_caller),
            (f_callee.entry_rip, "v51_inner", &f_callee),
        ]);
        let mut outer_sig = fast_map.get(&0x140009000).expect("outer must be _v2fast").clone();
        // Simulate an outer caller whose out_gprs is ONLY [Rax] (omitting Rdx) so
        // `save_unreturned_volatiles` must save & restore %state[Rsp] and %state[Rdx].
        outer_sig.out_gprs = vec![Gpr::Rax];
        let mut test_map = fast_map.clone();
        test_map.insert(0x140009000, outer_sig);
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(
            &f_caller,
            "v51_outer",
            &opts,
            false,
            &test_map,
        )
        .expect("emit v51_outer");
        // Inner _v2fast function must save %state[Rsp] (slot 4) and %state[Rdx] (slot 2)
        // around the clobbers_state callee call.
        let inner_idx = ir.find("define internal fastcc").expect("must emit _v2fast inner");
        let inner_ir = &ir[inner_idx..];
        assert!(
            inner_ir.contains("getelementptr inbounds i64, ptr %state, i64 4"),
            "Bug #2: V2FastInner calling clobbers_state callee must save/restore %state[Rsp]:\n{inner_ir}"
        );
        assert!(
            inner_ir.contains("getelementptr inbounds i64, ptr %state, i64 2"),
            "Bug #2: V2FastInner calling clobbers_state callee must save/restore unreturned volatile %state[Rdx]:\n{inner_ir}"
        );
    }

    #[test]
    fn v51_bug3_cold_reordered_assert_and_iat_call_do_not_emit_pic1() {
        // 1) Diamond with GCC -freorder-blocks style cold block placed AFTER merge block:
        //    bb0: test ecx, ecx; jz bb_cold
        //    bb1 (merge): mov eax, 1; ret
        //    bb_cold: call rax; jmp bb1
        //    Because bb1 does NOT dominate bb_cold, bb_cold -> bb1 is NOT a natural loop!
        let cold_code: &[u8] = &[
            0x85, 0xc9,                   // test ecx, ecx
            0x74, 0x06,                   // jz +6 -> bb_cold
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0xc3,                         // ret
            0xff, 0xd0,                   // bb_cold: call rax
            0xeb, 0xf6,                   // jmp -10 -> bb1
        ];
        let mut f_cold = lift_function("v51_cold_assert", 0x14000a000, cold_code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut f_cold, &TsoConfig::default());
        let mut opts = EmitOptions::default();
        opts.enable_pic1 = true;
        opts.pgo_hint = PgoFnHint::None;
        let (ir_cold, _, _) = emit_guest_context_function_ir_with_callees(
            &f_cold,
            "v51_cold_assert",
            &opts,
            false,
            &BTreeMap::new(),
        )
        .expect("emit cold assert");
        assert!(
            !ir_cold.contains("@__c86_pic1_miss"),
            "Bug #3: cold out-of-line block jumping back to non-dominating merge must NOT emit PIC-1:\n{ir_cold}"
        );

        // 2) Real loop calling a RIP-relative IAT import (`call qword ptr [rip + 0x1000]`):
        //    push rbx; sub rsp, 0x20; mov ebx, ecx
        //  loop:
        //    call qword ptr [rip + 0x1000]
        //    dec ebx; jne loop
        //    add rsp, 0x20; pop rbx; ret
        let iat_loop_code: &[u8] = &[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xcb,
            0xff, 0x15, 0x00, 0x10, 0x00, 0x00, // call [rip+0x1000] (IAT)
            0xff, 0xcb,                         // dec ebx
            0x75, 0xf6,                         // jne -10
            0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3,
        ];
        let mut f_iat = lift_function("v51_iat_loop", 0x14000b000, iat_loop_code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut f_iat, &TsoConfig::default());
        let mut opts_hot = EmitOptions::default();
        opts_hot.enable_pic1 = true;
        opts_hot.pgo_hint = PgoFnHint::Hot;
        let (ir_iat, _, _) = emit_guest_context_function_ir_with_callees(
            &f_iat,
            "v51_iat_loop",
            &opts_hot,
            false,
            &BTreeMap::new(),
        )
        .expect("emit IAT loop");
        assert!(
            !ir_iat.contains("@__c86_pic1_miss"),
            "Bug #3: RIP-relative IAT CallExternal must NOT emit PIC-1:\n{ir_iat}"
        );
    }

    #[test]
    fn v52_bug1_and_bug3_v2fast_clobbers_state_saves_all_volatiles_and_stores_ret_rip() {
        // Callee at 0x14000c100: clobbers_state (calls external), returns rax
        //   sub rsp, 0x28; call rax; add rsp, 0x28; ret
        let callee_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xff, 0xd0,
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        // Caller at 0x14000c000: calls callee twice so Call #1 clobbers %state[Rax]
        //   sub rsp, 0x28; call +0xf7 (0x14000c100); call +0xf2 (0x14000c100); add rsp, 0x28; ret
        let caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xe8, 0xf7, 0x00, 0x00, 0x00, // next_rip = 0x14000c009
            0xe8, 0xf2, 0x00, 0x00, 0x00, // next_rip = 0x14000c00e
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut caller_cfg = LiftConfig::default();
        caller_cfg.known_callees.insert(0x14000c100);
        let mut f_callee = lift_function("v52_callee", 0x14000c100, callee_code, &LiftConfig::default()).unwrap();
        let mut f_caller = lift_function("v52_caller", 0x14000c000, caller_code, &caller_cfg).unwrap();
        passes::run_default_pipeline(&mut f_callee, &TsoConfig::default());
        passes::run_default_pipeline(&mut f_caller, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[
            (f_caller.entry_rip, "v52_caller", &f_caller),
            (f_callee.entry_rip, "v52_callee", &f_callee),
        ]);
        let callee_sig = fast_map.get(&0x14000c100).expect("callee must be _v2fast");
        assert!(callee_sig.clobbers_state, "callee must clobber state");
        let caller_sig = fast_map.get(&0x14000c000).expect("caller must be _v2fast");
        assert!(caller_sig.out_gprs.contains(&Gpr::Rax), "caller must return Rax");

        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(
            &f_caller,
            "v52_caller",
            &opts,
            false,
            &fast_map,
        )
        .expect("emit v52_caller");
        let inner_idx = ir.find("define internal fastcc").expect("must emit _v2fast inner");
        let inner_ir = &ir[inner_idx..];

        // Bug #1: V2FastInner must save %state[Rax] (slot 0) even though Rax is in caller's out_gprs!
        assert!(
            inner_ir.contains("getelementptr inbounds i64, ptr %state, i64 0"),
            "v52 Bug #1: V2FastInner must save/restore %state[Rax] even when Rax is in sig.out_gprs:\n{inner_ir}"
        );
        // Bug #3 (T070 fault_guard_page): CallDirect to a clobbers_state _v2fast callee must store
        // the slid return RIP (%rip_anchor + 9 = 0x14000c009 + slide) onto the guest stack slot [rsp_call]
        // before invoking the fastcc callee.
        assert!(
            inner_ir.contains("call fastcc") && inner_ir.contains("add i64 %rip_anchor, 9"),
            "v52 Bug #3: CallDirect to clobbers_state _v2fast callee must store slid next_rip (%rip_anchor + 9) at [rsp_call] before call fastcc:\n{inner_ir}"
        );
    }

    #[test]
    fn v52_bug2_v2fast_omitted_entry_gpr_loaded_from_state_on_ret() {
        // Function at 0x14000d000: reads rcx, calls external (so clobbers_state=true),
        // returns r10 untouched (simulated as omitted from in_gprs but present in out_gprs).
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0x48, 0x89, 0xc8, // mov rax, rcx
            0xff, 0xd0,       // call rax
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut func = lift_function("v52_omitted", 0x14000d000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let mut fast_map = fast_abi::build_v2_fast_callees(&[
            (func.entry_rip, "v52_omitted", &func),
        ]);
        let sig = fast_map.get_mut(&0x14000d000).expect("must be _v2fast");
        // Force R10 to be omitted from in_gprs while present in out_gprs.
        sig.entry_gprs.retain(|&g| g != Gpr::R10);
        if !sig.out_gprs.contains(&Gpr::R10) {
            sig.out_gprs.push(Gpr::R10);
        }
        let opts = EmitOptions::default();
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(
            &func,
            "v52_omitted",
            &opts,
            false,
            &fast_map,
        )
        .expect("emit v52_omitted");
        let inner_idx = ir.find("define internal fastcc").expect("must emit _v2fast inner");
        let inner_ir = &ir[inner_idx..];
        // On Ret, omitted entry R10 must be loaded from %state[10], never returned as literal 0.
        assert!(
            inner_ir.contains("getelementptr inbounds i64, ptr %state, i64 10"),
            "v52 Bug #2: omitted entry GPR R10 in out_gprs must load from %state[10]:\n{inner_ir}"
        );
    }

    #[test]
    fn v54_v2fast_call_external_eh_lpad_restores_saved_state() {
        // Function at 0x14000e000: `sub rsp, 0x28; mov rax, rcx; call rax; add rsp, 0x28; ret`
        // Promoted to _v2fast (clobbers_state=true). With an EH site on `call rax` (+7),
        // the unwind pad (%eh_lpad) MUST restore SavedV2StateSlots before cleanupret/resume.
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28  @ +0..4
            0x48, 0x89, 0xc8,       // mov rax, rcx   @ +4..7
            0xff, 0xd0,             // call rax       @ +7..9
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28  @ +9..13
            0xc3,                   // ret            @ +13
        ];
        let mut func = lift_function("v54_eh_ext", 0x14000e000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[
            (func.entry_rip, "v54_eh_ext", &func),
        ]);
        assert!(fast_map.contains_key(&0x14000e000), "must be _v2fast");

        for (pers, term_kw) in [
            (EhPersonality::GxxSeh0, "resume { ptr, i32 }"),
            (EhPersonality::CxxFrameHandler3, "cleanupret from"),
        ] {
            let mut opts = EmitOptions::default();
            opts.eh_spec = Some(EhSpec {
                personality: pers,
                call_sites: vec![EhCallSiteSpec {
                    try_start_va: 0x14000e007,
                    try_end_va: 0x14000e009,
                    landing_pad_va: 0,
                    is_cleanup_only: true,
                }],
            });
            let (ir, _, _) = emit_guest_context_function_ir_with_callees(
                &func,
                "v54_eh_ext",
                &opts,
                false,
                &fast_map,
            )
            .expect("emit v54_eh_ext");
            let inner_idx = ir.find("define internal fastcc").expect("must emit _v2fast inner");
            let inner_ir = &ir[inner_idx..];
            let lpad_def_idx = inner_ir
                .rfind("\neh_lpad_")
                .expect("must emit eh_lpad block in V2FastInner");
            let lpad_ir = &inner_ir[lpad_def_idx..];
            let term_idx = lpad_ir.find(term_kw).unwrap_or_else(|| {
                panic!("missing `{term_kw}` in eh_lpad:\n{lpad_ir}")
            });
            let before_term = &lpad_ir[..term_idx];
            assert!(
                before_term.contains("store i64") && before_term.contains("ptr %state"),
                "v54 Fix #3 ({pers:?}): eh_lpad must restore saved %state slots before `{term_kw}`:\n{lpad_ir}"
            );
        }
    }

    #[test]
    fn v55_bug1_v2fast_flushes_untouched_entry_xmm_before_ext_call() {
        // Branch 1 reads XMM0 (`addss xmm0, xmm0; ret`), pulling Xmm0 into `sig.entry_xmms`.
        // Branch 2 calls `[rax]` (`CallExternal`) without touching XMM0 before the call.
        // V2FastInner MUST flush `%arg_xmm0` to `%state` before `@__c86_ext_call`.
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0x48, 0x85, 0xc9,       // test rcx, rcx
            0x74, 0x09,             // je ext_path (+9 -> 0x12)
            0xf3, 0x0f, 0x58, 0xc0, // addss xmm0, xmm0
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
            // ext_path (+0x12):
            0xff, 0xd0,             // call rax
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
        ];
        let mut func = lift_function("v55_b1", 0x140055000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[(func.entry_rip, "v55_b1", &func)]);
        let sig = fast_map.get(&0x140055000).expect("must be _v2fast");
        assert!(sig.entry_xmms.contains(&Xmm(0)), "Xmm0 must be in entry_xmms");
        let mut opts = EmitOptions::default();
        opts.verify_invariants = true;
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(&func, "v55_b1", &opts, false, &fast_map)
            .expect("v55_b1 must pass verify_invariants");
        assert!(
            ir.contains("store <2 x i64> %arg_xmm0, ptr") || ir.contains("bitcast <2 x i64> %arg_xmm0"),
            "Bug #1: untouched %arg_xmm0 must be flushed to %state before CallExternal:\n{ir}"
        );
    }

    #[test]
    fn v55_bug2_phi_merging_entry_and_call_result_passes_verifier() {
        // `if (rcx != 0) { call rdx; } call r8; ret;`
        // Previously, `is_same_gpr_passthrough` walked through `Phi(EntryGpr(g), CallResultGpr(call1, g))`
        // and omitted `g` from `entry_gprs`, causing literal `0` to overwrite `%state[g]` on the
        // non-call path before `call r8`.
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0x48, 0x85, 0xc9,       // test rcx, rcx
            0x74, 0x02,             // je skip
            0xff, 0xd2,             // call rdx
            // skip:
            0x41, 0xff, 0xd0,       // call r8
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
        ];
        let mut func = lift_function("v55_b2", 0x140055100, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[(func.entry_rip, "v55_b2", &func)]);
        let mut opts = EmitOptions::default();
        opts.verify_invariants = true;
        emit_guest_context_function_ir_with_callees(&func, "v55_b2", &opts, false, &fast_map)
            .expect("v55_b2 must pass verify_invariants with 0 omitted_phi_mix violations");
    }

    #[test]
    fn v55_bug3_and_bug4_untouched_xmm_across_v2fast_call_preserved() {
        // Helper `C` at 0x140055200: `lea eax, [rcx + 1]; ret` (pure GPR leaf, out_xmms=[]).
        let callee_code: &[u8] = &[
            0x8d, 0x41, 0x01, // lea eax, [rcx + 1]
            0xc3,             // ret
        ];
        // Caller `F` at 0x140055210: calls `C` without touching XMM0, then computes `addss xmm0, xmm0; ret`.
        let caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,       // sub rsp, 0x28
            0xe8, 0xe7, 0xff, 0xff, 0xff, // call 0x140055200 (rel32 = -25 = 0xffffffe7)
            0xf3, 0x0f, 0x58, 0xc0,       // addss xmm0, xmm0
            0x48, 0x83, 0xc4, 0x28,       // add rsp, 0x28
            0xc3,                         // ret
        ];
        let mut cfg = LiftConfig::default();
        cfg.known_callees.insert(0x140055200);
        let mut fc = lift_function("v55_c", 0x140055200, callee_code, &cfg).unwrap();
        let mut ff = lift_function("v55_f", 0x140055210, caller_code, &cfg).unwrap();
        passes::run_default_pipeline(&mut fc, &TsoConfig::default());
        passes::run_default_pipeline(&mut ff, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[
            (fc.entry_rip, "v55_c", &fc),
            (ff.entry_rip, "v55_f", &ff),
        ]);
        let sig_f = fast_map.get(&0x140055210).expect("caller must be _v2fast");
        assert!(
            sig_f.entry_xmms.contains(&Xmm(0)),
            "Bug #4: trace_entry_xmms must pull untouched Xmm0 into caller.entry_xmms"
        );
        let mut opts = EmitOptions::default();
        opts.verify_invariants = true;
        let (ir, _, _) = emit_guest_context_function_ir_with_callees(&ff, "v55_f", &opts, false, &fast_map)
            .expect("v55_f must pass verify_invariants");
        let inner_idx = ir.find("define internal fastcc").expect("must emit _v2fast inner");
        let inner_ir = &ir[inner_idx..];
        assert!(
            inner_ir.contains("%arg_xmm0"),
            "Bug #3: CallResultXmm must preserve %arg_xmm0 instead of zeroinitializer:\n{inner_ir}"
        );
    }

    #[test]
    fn v55_bug5_higher_addr_block_jumping_back_to_ret_preserves_out_gprs() {
        // Models GCC shared epilogue (`ImGui::NavMoveRequestTryWrapping` 0x140048ab0):
        //   0x00: test rcx, rcx
        //   0x03: jnz  0x06
        //   0x05: ret              <-- lower-address Ret block lifted BEFORE 0x06!
        //   0x06: mov eax, 42
        //   0x0b: jmp  0x05        <-- jumps back to Ret after modifying RAX!
        let code: &[u8] = &[
            0x48, 0x85, 0xc9,             // test rcx, rcx
            0x75, 0x01,                   // jnz +1 (-> 0x06)
            0xc3,                         // ret (0x05)
            0xb8, 0x2a, 0x00, 0x00, 0x00, // mov eax, 42 (0x06)
            0xeb, 0xf8,                   // jmp -8 (-> 0x05)
        ];
        let mut func = lift_function("v55_b5", 0x140055300, code, &LiftConfig::default()).unwrap();
        // Verify Ret.out_gprs includes Gpr::Rax right out of lift_function!
        let ret_has_rax = func.blocks.iter().any(|b| match &b.term {
            aot_x86_ir::Terminator::Ret { out_gprs, .. } => out_gprs.iter().any(|&(g, _)| g == Gpr::Rax),
            _ => false,
        });
        assert!(ret_has_rax, "Bug #5: lift_function must include Rax in lower-address Ret.out_gprs");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[(func.entry_rip, "v55_b5", &func)]);
        let sig = fast_map.get(&0x140055300).expect("must be _v2fast");
        assert!(sig.out_gprs.contains(&Gpr::Rax), "Bug #5: Rax must be in sig.out_gprs");
        assert!(sig.entry_gprs.contains(&Gpr::Rax), "Bug #5: Rax must be in sig.entry_gprs for non-writing path");
        let mut opts = EmitOptions::default();
        opts.verify_invariants = true;
        emit_guest_context_function_ir_with_callees(&func, "v55_b5", &opts, false, &fast_map)
            .expect("v55_b5 must pass verify_invariants");
    }

    #[test]
    fn v55_fast_abi_config_ablation_and_bisect_limit() {
        let leaf_code: &[u8] = &[0x8d, 0x41, 0x01, 0xc3]; // lea eax, [rcx+1]; ret
        let ext_code: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        let mut f1 = lift_function("f1", 0x140055400, leaf_code, &LiftConfig::default()).unwrap();
        let mut f2 = lift_function("f2", 0x140055420, ext_code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut f1, &TsoConfig::default());
        passes::run_default_pipeline(&mut f2, &TsoConfig::default());
        let allocs = aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default();
        let mut summaries = BTreeMap::new();
        summaries.insert(f1.entry_rip, fast_abi::summarize_v2_fast_callee_with_allocs(&f1, "f1", &allocs).unwrap());
        summaries.insert(f2.entry_rip, fast_abi::summarize_v2_fast_callee_with_allocs(&f2, "f2", &allocs).unwrap());
        let empty = BTreeSet::new();

        // Default: both active
        let (m_all, _) = fast_abi::build_v2_fast_callees_with_config(
            summaries.clone(), &empty, &empty, false, fast_abi::V2FastAbiConfig::default(),
        );
        assert_eq!(m_all.len(), 2);

        // --v2-no-clobbers-state-fast: only leaf f1 active
        let (m_no_cs, _) = fast_abi::build_v2_fast_callees_with_config(
            summaries.clone(), &empty, &empty, false,
            fast_abi::V2FastAbiConfig { allow_clobbers_state: false, ..Default::default() },
        );
        assert_eq!(m_no_cs.len(), 1);
        assert!(m_no_cs.contains_key(&0x140055400));

        // --v2-fast-limit=1: capped at 1
        let (m_lim, _) = fast_abi::build_v2_fast_callees_with_config(
            summaries, &empty, &empty, false,
            fast_abi::V2FastAbiConfig { max_active_callees: Some(1), ..Default::default() },
        );
        assert_eq!(m_lim.len(), 1);
    }

    #[test]
    fn v56_greatest_fixpoint_omitted_phi_cycle_in_irreducible_loop() {
        // Reproduces KittyToy `0x1404d3b80` (bb3 <-> bb4 whitespace-skipping irreducible loop):
        // Two mutually recursive Phis carry untouched omitted callee-saved registers (R12..R15,
        // XMM6..XMM15) around a 2-block cycle before a `call rdx` (`clobbers_state=true`).
        // Previously, least-fixpoint `compute_omitted_v2_entry_vals` deadlocked on the cycle,
        // leaving both Phis non-omitted and triggering `omitted_phi_mix`.
        //
        // x86_64 machine code:
        //   00: sub rsp, 0x28
        //   04: test rcx, rcx
        //   07: je L_bb4 (+11 -> 0x14)
        // L_bb3 (0x09):
        //   09: movzx eax, byte ptr [rcx]
        //   0c: add rcx, 1
        //   10: cmp al, 0x09
        //   12: je L_bb3 (-9 -> 0x09)
        // L_bb4 (0x14):
        //   14: cmp al, 0x20
        //   16: je L_bb3 (-15 -> 0x09)
        //   18: call rdx
        //   1a: add rsp, 0x28
        //   1e: ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0x48, 0x85, 0xc9,
            0x74, 0x0b,
            0x0f, 0xb6, 0x01,
            0x48, 0x83, 0xc1, 0x01,
            0x3c, 0x09,
            0x74, 0xf5,
            0x3c, 0x20,
            0x74, 0xf1,
            0xff, 0xd2,
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let mut func = lift_function("v56_irred", 0x140056000, code, &LiftConfig::default()).unwrap();
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let fast_map = fast_abi::build_v2_fast_callees(&[(func.entry_rip, "v56_irred", &func)]);
        assert!(
            fast_map.contains_key(&func.entry_rip),
            "v56_irred must be promoted to _v2fast"
        );
        let mut opts = EmitOptions::default();
        opts.verify_invariants = true;
        emit_guest_context_function_ir_with_callees(&func, "v56_irred", &opts, false, &fast_map)
            .expect("irreducible mutually-recursive omitted Phi cycle must pass verify_invariants");
    }

    #[test]
    fn v58_perfetto_fn_trace_emits_balanced_enter_exit() {
        // mov rax, rcx; add rax, 1; ret
        let code: &[u8] = &[0x48, 0x89, 0xc8, 0x48, 0x83, 0xc0, 0x01, 0xc3];
        let func = lift_function("v58_trace", 0x14000_1234, code, &LiftConfig::default()).unwrap();
        let mut opts = EmitOptions::default();
        opts.perfetto_trace_rva = Some(0x1234);
        let (ir, intrs, _) = emit_guest_context_function_ir(&func, "fn_1234", &opts, true)
            .expect("emit");
        assert!(
            intrs.contains("declare void @__c86_trace_fn(i32, i32, i64)"),
            "missing @__c86_trace_fn declaration: {intrs:?}"
        );
        assert!(
            ir.contains("call void @__c86_trace_fn(i32 0, i32 4660, i64 0)"),
            "missing enter trace call in IR:\n{ir}"
        );
        assert!(
            ir.contains("call void @__c86_trace_fn(i32 1, i32 4660, i64 0)"),
            "missing exit trace call in IR:\n{ir}"
        );
    }

    #[test]
    fn v59_unknown184_relaxed_stack_md_and_rep_stos_no_trailing_acquire() {
        // Test 1: Proven non-escaping stack access emits `!c86.tso.relaxed !99` so
        // Cross86PostO2TsoLowerPass sees through guest-stack spills/reloads.
        //   sub rsp, 0x10; mov [rsp], rcx; mov [rdx], r8; mov rax, [rsp]; mov [rdx+8], r9; add rsp, 0x10; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xEC, 0x10,       // sub rsp, 0x10
            0x48, 0x89, 0x0C, 0x24,       // mov [rsp], rcx       (stack relaxed)
            0x4C, 0x89, 0x02,             // mov [rdx], r8        (heap store #1 -> dmb ish)
            0x48, 0x8B, 0x04, 0x24,       // mov rax, [rsp]       (stack relaxed)
            0x4C, 0x89, 0x4A, 0x08,       // mov [rdx+8], r9      (heap store #2 -> dmb ishst)
            0x48, 0x83, 0xC4, 0x10,       // add rsp, 0x10
            0xC3,                         // ret
        ];
        let mut func = lift_function("u184_stack_md", 0x140030000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let ir = emit_function_ir(&func, &opts).expect("emit");
        assert!(
            ir.contains("!c86.tso.relaxed !99"),
            "non-escaping stack load/store must emit !c86.tso.relaxed !99:
{ir}"
        );
        let obj = compile_ir_to_arm64ec_obj(&ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "u184_stack_md");
        assert_zero_forbidden_ec_regs(&dis);
        assert!(
            dis.contains("dmb	ishst") || dis.contains("dmb ishst"),
            "second heap store across relaxed stack reload must downgrade to dmb ishst:
{dis}"
        );

        // Test 2: RepStos (memset) emits leading `fence release` but NO spurious trailing `fence acquire`.
        //   cld; rep stosb; ret
        let stos_code: &[u8] = &[0xFC, 0xF3, 0xAA, 0xC3];
        let mut sfunc = lift_function("u184_rep_stosb", 0x140031000, stos_code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut sfunc, &TsoConfig::default());
        let sir = emit_function_ir(&sfunc, &opts).expect("emit");
        assert!(sir.contains("fence release"), "RepStos must keep leading fence release:
{sir}");
        assert!(
            !sir.contains("fence acquire"),
            "store-only RepStos must not emit spurious trailing fence acquire:
{sir}"
        );
    }

    #[test]
    fn v61_sse_rcp_rsqrt_and_cmp_mask_compile_clean_arm64ec() {
        // rsqrtss xmm0, xmm1; rcpss xmm2, xmm3; cmpless xmm0, xmm2; cmpltsd xmm1, xmm3; cmpps xmm0, xmm1, 0; ret
        let code: &[u8] = &[
            0xF3, 0x0F, 0x52, 0xC1,       // rsqrtss xmm0, xmm1
            0xF3, 0x0F, 0x53, 0xD3,       // rcpss xmm2, xmm3
            0xF3, 0x0F, 0xC2, 0xC2, 0x02, // cmpless xmm0, xmm2
            0xF2, 0x0F, 0xC2, 0xCB, 0x01, // cmpltsd xmm1, xmm3
            0x0F, 0xC2, 0xC1, 0x00,       // cmpeqps xmm0, xmm1
            0xC3,                         // ret
        ];
        let mut func = lift_function("v61_sse_ops", 0x140061000, code, &LiftConfig::default()).expect("lift");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (fn_ir, intrs, _) = emit_guest_context_function_ir(&func, "v61_sse_ops", &opts, true).expect("emit");
        assert!(fn_ir.contains("@llvm.aarch64.neon.frsqrte.f32"), "missing frsqrte:\n{fn_ir}");
        assert!(fn_ir.contains("@llvm.aarch64.neon.frecpe.f32"), "missing frecpe:\n{fn_ir}");
        assert!(fn_ir.contains("fcmp ole float"), "missing cmpless:\n{fn_ir}");
        assert!(fn_ir.contains("fcmp olt double"), "missing cmpltsd:\n{fn_ir}");
        let mut mod_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n");
        for decl in &intrs {
            mod_ir.push_str(decl);
            mod_ir.push('\n');
        }
        mod_ir.push_str(&fn_ir);
        mod_ir.push_str("!99 = !{}\n");
        let obj = compile_ir_to_arm64ec_obj(&mod_ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "v61_sse_ops");
        assert_zero_forbidden_ec_regs(&dis);
        assert!(dis.contains("frsqrte"), "missing ARM64 frsqrte:\n{dis}");
        assert!(dis.contains("frecpe"), "missing ARM64 frecpe:\n{dis}");
    }

    #[test]
    fn v61_unbounded_computed_goto_switch_compiles_with_sound_tailjump_fallback() {
        //   0x140062000: push r12                       (41 54)
        //   0x140062002: lea r12, [rip + 0x0FF7]        (4c 8d 25 f7 0f 00 00) -> 0x140063000
        //   0x140062009: jmp qword ptr [r12 + rax*8]    (41 ff 24 c4)
        //   0x14006200d: add rcx, 1                     (48 83 c1 01)
        //   0x140062011: pop r12                        (41 5c)
        //   0x140062013: ret                            (c3)
        let code: &[u8] = &[
            0x41, 0x54,
            0x4c, 0x8d, 0x25, 0xf7, 0x0f, 0x00, 0x00,
            0x41, 0xff, 0x24, 0xc4,
            0x48, 0x83, 0xc1, 0x01,
            0x41, 0x5c,
            0xc3,
        ];
        let mut tbl = Vec::new();
        tbl.extend_from_slice(&0x14006200du64.to_le_bytes());
        tbl.extend_from_slice(&0x140062011u64.to_le_bytes());
        tbl.extend_from_slice(&0u64.to_le_bytes());
        let rodata = [aot_x86_ir::jump_table::RodataSlice {
            va: 0x140063000,
            bytes: &tbl,
        }];
        let mut func = aot_x86_ir::lift::lift_function_with_rodata(
            "v61_cgoto",
            0x140062000,
            code,
            &LiftConfig::default(),
            &rodata,
        )
        .expect("lift computed goto");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(aot_x86_ir::verify_function(&func), Ok(()));
        let opts = EmitOptions::default();
        let (fn_ir, intrs, _) = emit_guest_context_function_ir(&func, "v61_cgoto", &opts, true).expect("emit");
        assert!(fn_ir.contains("switch i64"), "expected LLVM switch IR:\n{fn_ir}");
        let mut mod_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n");
        for decl in &intrs {
            mod_ir.push_str(decl);
            mod_ir.push('\n');
        }
        mod_ir.push_str(&fn_ir);
        mod_ir.push_str("\n!99 = !{}\n");
        let obj = compile_ir_to_arm64ec_obj(&mod_ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "v61_cgoto");
        assert_zero_forbidden_ec_regs(&dis);
    }
    #[test]
    fn v62_sse2_pavg_psadbw_cvtpd2ps_cvtdq2pd_compile_clean_arm64ec() {
        // pavgb xmm0, xmm1   -> 66 0f e0 c1
        // pavgw xmm0, xmm2   -> 66 0f e3 c2
        // psadbw xmm0, xmm1  -> 66 0f f6 c1
        // cvtdq2pd xmm2, xmm0 -> f3 0f e6 d0
        // cvtpd2ps xmm0, xmm3 -> 66 0f 5a c3 (independent live-in so LLVM doesn't fold with cvtdq2pd)
        // ret                -> c3
        let code: &[u8] = &[
            0x66, 0x0f, 0xe0, 0xc1,
            0x66, 0x0f, 0xe3, 0xc2,
            0x66, 0x0f, 0xf6, 0xc1,
            0xf3, 0x0f, 0xe6, 0xd0,
            0x66, 0x0f, 0x5a, 0xc3,
            0xc3,
        ];
        let mut func = aot_x86_ir::lift::lift_function(
            "v62_sse2_pack",
            0x140064000,
            code,
            &LiftConfig::default(),
        )
        .expect("lift v62 sse2");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(aot_x86_ir::verify_function(&func), Ok(()));
        let opts = EmitOptions::default();
        let (fn_ir, intrs, _) =
            emit_guest_context_function_ir(&func, "v62_sse2_pack", &opts, true).expect("emit");
        let mut mod_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n");
        for decl in &intrs {
            mod_ir.push_str(decl);
            mod_ir.push('\n');
        }
        mod_ir.push_str(&fn_ir);
        mod_ir.push_str("\n!99 = !{}\n");
        let obj = compile_ir_to_arm64ec_obj(&mod_ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "v62_sse2_pack");
        assert!(dis.contains("urhadd"), "expected ARM64 NEON urhadd in:\n{dis}");
        assert!(dis.contains("fcvtn"), "expected ARM64 NEON fcvtn for cvtpd2ps in:\n{dis}");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn v65_indirect_self_tail_call_promotes_to_inline_loop() {
        // Simulates `__si_class_type_info::__do_dyncast` (KittyToy 0x1cb6aa0):
        //   test rcx, rcx; je done; mov rcx, [rcx+8]; mov rax, [rcx]; jmp qword ptr [rax+0x38]
        //   done: mov eax, 1; ret
        let code: &[u8] = &[
            0x48, 0x85, 0xc9,             // test rcx, rcx
            0x74, 0x0b,                   // je +11 (done)
            0x48, 0x8b, 0x49, 0x08,       // mov rcx, [rcx+8]
            0x48, 0x8b, 0x01,             // mov rax, [rcx]
            0xff, 0x60, 0x38,             // jmp qword ptr [rax+0x38]
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0xc3,                         // ret
        ];
        let mut func = aot_x86_ir::lift::lift_function(
            "v65_self_tail_indirect",
            0x140070000,
            code,
            &LiftConfig::default(),
        )
        .expect("lift self tail indirect");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        assert_eq!(aot_x86_ir::verify_function(&func), Ok(()));
        let opts = EmitOptions::default();
        let (fn_ir, intrs, _) =
            emit_guest_context_function_ir(&func, "v65_self_tail_indirect", &opts, true)
                .expect("emit");
        assert!(
            fn_ir.contains("bb0_entry:") && fn_ir.contains("%self_entry_va") && fn_ir.contains("label %bb0, label %tail_exit_"),
            "expected self-tail-call loop promotion IR:\n{fn_ir}"
        );
        let mut mod_ir = String::from("target triple = \"arm64ec-pc-windows-msvc\"\n");
        for decl in &intrs {
            mod_ir.push_str(decl);
            mod_ir.push('\n');
        }
        mod_ir.push_str(&fn_ir);
        mod_ir.push_str("\n!99 = !{}\n");
        let obj = compile_ir_to_arm64ec_obj(&mod_ir, &opts).expect("compile obj");
        let dis = disassemble_coff(&obj, "v65_self_tail_indirect");
        assert_zero_forbidden_ec_regs(&dis);
    }

    #[test]
    fn v65_direct_non_self_tail_call_skips_loop_promotion() {
        // Direct tail-jump to a different function (`jmp rel32` to 0x140080000) should NOT
        // add a `bb0_entry:` self-tail-call check.
        //   add rcx, 1; jmp 0x140080000 (from 0x140071004, next=0x140071009, rel=0xeff7)
        let code: &[u8] = &[
            0x48, 0x83, 0xc1, 0x01,       // add rcx, 1
            0xe9, 0xf7, 0xef, 0x00, 0x00, // jmp 0x140080000
        ];
        let mut func = aot_x86_ir::lift::lift_function(
            "v65_other_tail",
            0x140071000,
            code,
            &LiftConfig::default(),
        )
        .expect("lift other tail");
        passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let opts = EmitOptions::default();
        let (fn_ir, _, _) =
            emit_guest_context_function_ir(&func, "v65_other_tail", &opts, true).expect("emit");
        assert!(
            !fn_ir.contains("bb0_entry:") && !fn_ir.contains("%self_entry_va"),
            "non-self direct tail-call should not emit self-tail loop:\n{fn_ir}"
        );
    }
}
