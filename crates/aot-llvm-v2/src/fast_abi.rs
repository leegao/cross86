//! Interprocedural `fastcc` ABI analysis for intra-module v2->v2 direct calls
//! (Unknown #87).
//!
//! In single-function lifting, `CallDirect` conservatively captures all 16 GPRs
//! as `in_gprs` and marks all Win64 volatile GPRs as `written_gprs`. This module
//! computes an exact, monotone interprocedural fixpoint over all v2-lifted
//! functions in a module to find each callee's true `entry_gprs`, `entry_xmms`,
//! `out_gprs`, `out_xmms`, and `needs_state` requirements so recursive/helper
//! functions stay within the 8-register ARM64 `fastcc` budget.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use aot_x86_ir::passes::align_provenance::{self, AlignInfo, CallArgAlignEdge};
use aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet;
use aot_x86_ir::{AluKind, BlockId, FpWidth, Gpr, MemProvenance, MemType, Terminator, ValueId, Width, X86Function, X86Op, Xmm};

/// Signature of an intra-module `fastcc` v2->v2 callee (`@"#<sym>_v2"`).
#[derive(Debug, Clone)]
pub struct V2FastCallee {
    pub sym: String,
    /// Inclusive 4 KiB guest code page range `[guest_page_start, guest_page_end]`
    /// spanned by this callee's lifted x86-64 instructions (Unknown #133A SMC guard).
    pub guest_page_start: u64,
    pub guest_page_end: u64,
    /// Approximate guest x86-64 code byte span of this callee (Unknown #147).
    pub guest_bytes: u32,
    pub needs_state: bool,
    /// True iff the callee may write to `%state` on a returning path (e.g. calls `@__c86_ext_call`).
    /// False when `%state` is only read for `image_slide` (`rip_rel`) or `teb` (`seg_gs`).
    pub clobbers_state: bool,
    pub entry_gprs: Vec<Gpr>,
    pub entry_xmms: Vec<Xmm>,
    pub out_gprs: Vec<Gpr>,
    pub out_xmms: Vec<Xmm>,
    /// Phase 2A Tier 2: bitmask of `Gpr` parameters (`1u16 << (gpr as u8)`) proven
    /// never to escape (stored to memory, passed to an escaping/external call, or
    /// returned in a different register) anywhere inside this callee or its transitive callees.
    pub no_escape_gprs: u16,
    /// Unknown #139: Proven interprocedural entry GPR alignment facts (only populated for
    /// provably internal-only `_v2fast` callees; empty for external roots / address-taken fns).
    pub param_aligns: BTreeMap<Gpr, AlignInfo>,
}

/// Compute the inclusive 4 KiB guest page range `(min_page, max_page)` covered by `func`.
pub fn function_guest_page_span(func: &X86Function) -> (u64, u64) {
    let mut min_pg = func.entry_rip >> 12;
    let mut max_pg = min_pg;
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.guest_rip != 0 {
                let pg = inst.guest_rip >> 12;
                if pg < min_pg {
                    min_pg = pg;
                }
                if pg > max_pg {
                    max_pg = pg;
                }
            }
        }
    }
    (min_pg, max_pg)
}

/// Returns `true` iff every 4 KiB guest code page touched by the callee is already
/// covered by the caller's own guest page range (Unknown #133A).
///
/// When `false`, inlining the callee into the caller would bake a cross-page guest
/// body into the caller's native code, creating stale-inlined-body risk under SMC
/// patching on the callee's page; callers therefore emit `noinline` on that call site.
#[inline]
pub fn is_same_guest_page_span(caller_span: (u64, u64), callee_span: (u64, u64)) -> bool {
    callee_span.0 >= caller_span.0 && callee_span.1 <= caller_span.1
}

impl V2FastCallee {
    /// Unknown #122 (mirrors Unknown #47): ARM64EC `AArch64Arm64ECCallLowering`
    /// corrupts COFF EC symbols on `dso_local fastcc @"#..."` and fails exit-thunk
    /// lowering when returning >8 GPRs or >8 XMMs. Cross-shard `_v2` bodies therefore
    /// use unprefixed `dso_local` IR names when eligible.
    /// Inclusive 4 KiB guest page span `(start_page, end_page)` of this callee.
    #[inline]
    pub fn guest_page_span(&self) -> (u64, u64) {
        (self.guest_page_start, self.guest_page_end)
    }

    /// Unknown #147: True iff this callee is a small pure helper (`<= max_bytes`,
    /// no external state-clobbering calls) safe for SMC-sound cross-4KiB inlining
    /// when the caller's `.c86deps` includes this callee's page bits.
    #[inline]
    pub fn is_small_smc_inlineable(&self, max_bytes: u32) -> bool {
        max_bytes > 0 && self.guest_bytes <= max_bytes && !self.clobbers_state
    }

    pub fn is_cross_shard_eligible(&self) -> bool {
        self.out_gprs.len() <= 8 && self.out_xmms.len() <= 8
    }

    pub fn ir_sym(&self, external_v2_fast_abi: bool) -> String {
        if external_v2_fast_abi && self.is_cross_shard_eligible() {
            format!("{}_v2", self.sym)
        } else {
            format!("#{}_v2", self.sym)
        }
    }

    /// Returns an LLVM `declare fastcc ...` line for cross-shard callers (unprefixed).
    pub fn declare_fast_ir(&self) -> String {
        let mut params: Vec<&'static str> = Vec::new();
        if self.needs_state {
            params.push("ptr");
        }
        for _ in &self.entry_gprs {
            params.push("i64");
        }
        for _ in &self.entry_xmms {
            params.push("<2 x i64>");
        }
        format!(
            "declare fastcc {} @\"{}_v2\"({})",
            self.ret_ty(),
            self.sym,
            params.join(", ")
        )
    }

    pub fn ret_ty(&self) -> String {
        let mut fields: Vec<&'static str> = Vec::new();
        for _ in &self.out_gprs {
            fields.push("i64");
        }
        for _ in &self.out_xmms {
            fields.push("<2 x i64>");
        }
        if fields.is_empty() {
            "void".to_string()
        } else if fields.len() == 1 {
            fields[0].to_string()
        } else {
            format!("{{ {} }}", fields.join(", "))
        }
    }
}

/// Single-function `V2FastCallee` check (used by unit tests and leaf helpers).

/// Checkpoint v49 (P0.2): Exact reason a lifted v2 function was excluded from `_v2fast`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum V2FastRejectReason {
    /// Entry-flag dependence (`X86Op::EntryFlags`).
    EntryFlags,
    /// Function contains `Terminator::TailJump` (incompatible with `V2FastInner`).
    HasTailJump,
    /// Function has no `Terminator::Ret` (noreturn / deopt-only).
    NoRet,
    /// Function emits `@__c86_deopt_exit` (`Div`, `DeoptExit`, or `Terminator::Deopt`) —
    /// Unknown #164: `_v2fast` elides guest return-address pushes and `"deopt"` bundles.
    HasDeopt,
    /// Live-in GPR count exceeds the ARM64 fastcc budget (11 with `%state`, 12 without).
    InGprsOverflow,
    /// Live-in XMM count exceeds 8.
    InXmmsOverflow,
    /// Modified-out GPR count exceeds 8 (ARM64 fastcc return budget, Unknown #122).
    OutGprsOverflow,
    /// Modified-out XMM count exceeds 8.
    OutXmmsOverflow,
}

impl V2FastRejectReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::EntryFlags => "entry_flags",
            Self::HasTailJump => "tail_jump",
            Self::NoRet => "no_ret",
            Self::HasDeopt => "has_deopt",
            Self::InGprsOverflow => "in_gprs>cap",
            Self::InXmmsOverflow => "in_xmms>8",
            Self::OutGprsOverflow => "out_gprs>8",
            Self::OutXmmsOverflow => "out_xmms>8",
        }
    }
}

/// Checkpoint v49 (P0.2): Aggregated `_v2fast` acceptance & rejection-reason histogram.
#[derive(Debug, Clone, Default)]
pub struct V2FastStats {
    pub accepted: usize,
    pub rejected: BTreeMap<V2FastRejectReason, usize>,
}

impl V2FastStats {
    pub fn record_reject(&mut self, reason: V2FastRejectReason) {
        *self.rejected.entry(reason).or_insert(0) += 1;
    }

    pub fn merge_rejects(&mut self, other: &BTreeMap<V2FastRejectReason, usize>) {
        for (&r, &c) in other {
            *self.rejected.entry(r).or_insert(0) += c;
        }
    }

    pub fn format_summary(&self) -> String {
        let total = self.accepted + self.rejected.values().sum::<usize>();
        let pct = if total > 0 {
            (self.accepted as f64) * 100.0 / (total as f64)
        } else {
            0.0
        };
        let parts: Vec<String> = self
            .rejected
            .iter()
            .map(|(r, c)| format!("{}={c}", r.label()))
            .collect();
        format!(
            "{}/{} accepted ({:.1}%); rejected: [{}]",
            self.accepted,
            total,
            pct,
            parts.join(", ")
        )
    }
}

pub fn analyze_v2_fast_callee(func: &X86Function, sym: &str) -> Option<V2FastCallee> {
    let mut map = build_v2_fast_callees(&[(func.entry_rip, sym, func)]);
    map.remove(&func.entry_rip)
}

/// Phase C2 (Tier 3A): Source provenance of an argument passed at a direct call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivateArgSource {
    /// Derived purely from the caller's `EntryGpr(Rsp)` stack pointer.
    LocalStack,
    /// Derived purely from the caller's `EntryGpr(g)` parameter (`g != Rsp`).
    CallerParam(Gpr),
}

/// Phase C2 (Tier 3A): Per-argument provenance edge at a `CallDirect` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallArgPrivateEdge {
    pub callee_va: u64,
    pub arg_gpr: Gpr,
    pub source: Option<PrivateArgSource>,
}

/// Per-function precomputed summary for the interprocedural fixpoint.
/// Per-function compact metadata summary for streaming cross-shard fixpoint (Unknown #119).
#[derive(Clone)]
pub struct FnSummary {
    pub sym: String,
    guest_page_start: u64,
    guest_page_end: u64,
    guest_bytes: u32,
    local_needs_state: bool,
    local_clobbers_state: bool,
    /// True if this function emits `@__c86_deopt_exit` (Div, DeoptExit, or Terminator::Deopt).
    pub has_deopt: bool,
    local_mod_gprs: BTreeSet<Gpr>,
    local_mod_xmms: BTreeSet<Xmm>,
    local_need_gprs: BTreeSet<Gpr>,
    local_need_xmms: BTreeSet<Xmm>,
    /// Unknown #154: Callee-saved registers whose prologue save skipped tracing `val`
    /// under Unknown #130. Must be added to `need_gprs`/`need_xmms` whenever
    /// `clobbers_state` becomes true so `@__c86_ext_call` JIT bailout never pops 0s.
    prologue_saved_gprs: BTreeSet<Gpr>,
    prologue_saved_xmms: BTreeSet<Xmm>,
    /// Direct callees referenced by `CallDirect` in this function.
    direct_callees: BTreeSet<u64>,
    /// Checkpoint v50 (P1.1 Part 2B): Same-page direct `Terminator::TailJump` callees.
    tail_jump_callees: BTreeSet<u64>,
    /// For each `(target_va, g)` in a `CallDirect.in_gprs` (or direct `TailJump.out_gprs`),
    /// which `EntryGpr`s can reach that argument if `target_va` needs `g`.
    call_gpr_sources: Vec<(u64, Gpr, Vec<Gpr>)>,
    /// For each `(target_va, x)` in a `CallDirect.in_xmms` (or direct `TailJump.out_xmms`),
    /// which `EntryXmm`s can reach that argument if `target_va` needs `x`.
    call_xmm_sources: Vec<(u64, Xmm, Vec<Xmm>)>,
    /// Checkpoint v50 (P1.1 Part 2A): Non-passthrough XMM args at `CallDirect` sites.
    /// When a `CallDirect` falls back to `@__c86_ext_call`, untouched `EntryXmm(x)` values
    /// remain live in `%state` and do NOT need to be pulled into `need_xmms`.
    call_gpr_non_passthrough_sources: Vec<(u64, Gpr, Vec<Gpr>)>,
    call_xmm_non_passthrough_sources: Vec<(u64, Xmm, Vec<Xmm>)>,
    /// Checkpoint v50 (P1.1 Part 2B): Entry GPR/XMM sources for `TailJump.out_*` so that if
    /// `mod_gprs`/`mod_xmms` grows in the fixpoint, `V2FastInner` has the entry reg to return.
    ret_out_gpr_sources: Vec<(Gpr, Vec<Gpr>)>,
    ret_out_xmm_sources: Vec<(Xmm, Vec<Xmm>)>,
    tail_out_gpr_sources: Vec<(Gpr, Vec<Gpr>)>,
    tail_out_xmm_sources: Vec<(Xmm, Vec<Xmm>)>,
    /// `CallDirect` targets whose `CallResultGpr(_, g)` can reach `Ret.out_gprs` for `g`.
    ret_gpr_call_deps: Vec<(Gpr, u64)>,
    ret_xmm_call_deps: Vec<(Xmm, u64)>,
    /// Phase 2A Tier 2: bitmask of `EntryGpr(g)` values that locally escape inside this function.
    local_escape_gprs: u16,
    /// Phase 2A Tier 2: `(callee_va, callee_gpr, caller_entry_gpr_mask)` edges where passing
    /// `caller_entry_gpr_mask` in `callee_gpr` causes those caller GPRs to escape iff `callee_gpr`
    /// escapes in `callee_va`.
    call_escape_deps: Vec<(u64, Gpr, u16)>,
    /// Unknown #153: `(callee_va, out_g, caller_mask)` for `Ret.out_gprs` entries
    /// sourced from `CallResultGpr(call_id, out_g)`: only escapes if `callee_va`
    /// actually modifies `out_g` (e.g., `inline_memop` only modifies `Rax`).
    ret_escape_deps: Vec<(u64, Gpr, Option<Gpr>, u16)>,
    /// Unknown #139: Call-site argument alignment edges extracted with local allocator/stack provenance.
    call_arg_aligns: Vec<CallArgAlignEdge>,
    /// Unknown #139: Guest VAs whose address was taken via `RIP`-relative `LEA` inside this function.
    lea_taken_vas: BTreeSet<u64>,
    /// Phase C2 (Tier 3A): Call-site argument provenance edges for interprocedural private-pointer analysis.
    call_arg_private: Vec<CallArgPrivateEdge>,
}

enum DefKind<'a> {
    Inst(&'a X86Op),
    Phi(&'a [(BlockId, ValueId)]),
}

/// Collects which `EntryGpr`s can reach `root` through `Phi`, `Copy`, and
/// `CallResultGpr` passthroughs.
fn trace_entry_gprs(
    root: ValueId,
    defs: &HashMap<ValueId, DefKind<'_>>,
    call_in_gprs: &HashMap<ValueId, &[(Gpr, ValueId)]>,
) -> Vec<Gpr> {
    let mut out = BTreeSet::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        match defs.get(&v) {
            Some(DefKind::Inst(X86Op::EntryGpr(g))) => {
                out.insert(*g);
            }
            Some(DefKind::Inst(X86Op::Copy(_, src))) => {
                stack.push(*src);
            }
            Some(DefKind::Inst(X86Op::CallResultGpr { call_id, gpr })) => {
                if let Some(in_gprs) = call_in_gprs.get(call_id) {
                    if let Some(&(_, pre_v)) = in_gprs.iter().find(|&&(g, _)| g == *gpr) {
                        stack.push(pre_v);
                    }
                }
            }
            Some(DefKind::Phi(incoming)) => {
                for &(_, iv) in *incoming {
                    stack.push(iv);
                }
            }
            _ => {}
        }
    }
    out.into_iter().collect()
}

fn trace_entry_xmms(
    root: ValueId,
    defs: &HashMap<ValueId, DefKind<'_>>,
    call_in_xmms: &HashMap<ValueId, &[(Xmm, ValueId)]>,
) -> Vec<Xmm> {
    let mut out = BTreeSet::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        match defs.get(&v) {
            Some(DefKind::Inst(X86Op::EntryXmm(x))) => {
                out.insert(*x);
            }
            Some(DefKind::Inst(X86Op::Copy(_, src))) => {
                stack.push(*src);
            }
            Some(DefKind::Inst(X86Op::CallResultXmm { call_id, xmm })) => {
                if let Some(in_xmms) = call_in_xmms.get(call_id) {
                    if let Some(&(_, pre_v)) = in_xmms.iter().find(|&&(x, _)| x == *xmm) {
                        stack.push(pre_v);
                    } else {
                        // Checkpoint v55 (Bug #4): Omitted from CallDirect `in_xmms` means
                        // untouched `EntryXmm(*xmm)` at the callsite.
                        out.insert(*xmm);
                    }
                }
            }
            Some(DefKind::Phi(incoming)) => {
                for &(_, iv) in *incoming {
                    stack.push(iv);
                }
            }
            _ => {}
        }
    }
    out.into_iter().collect()
}



/// Traces `root` through `Copy` chains to see if it is directly an `EntryGpr(g)`.
fn trace_direct_entry_gpr(root: ValueId, defs: &HashMap<ValueId, DefKind<'_>>) -> Option<Gpr> {
    let mut cur = root;
    let mut visited = HashSet::new();
    while visited.insert(cur) {
        match defs.get(&cur) {
            Some(DefKind::Inst(X86Op::EntryGpr(g))) => return Some(*g),
            Some(DefKind::Inst(X86Op::Copy(Width::W64, src))) => cur = *src,
            _ => return None,
        }
    }
    None
}

/// Traces `root` through `Copy` chains to see if it is directly an `EntryXmm(x)`.
fn trace_direct_entry_xmm(root: ValueId, defs: &HashMap<ValueId, DefKind<'_>>) -> Option<Xmm> {
    let mut cur = root;
    let mut visited = HashSet::new();
    while visited.insert(cur) {
        match defs.get(&cur) {
            Some(DefKind::Inst(X86Op::EntryXmm(x))) => return Some(*x),
            Some(DefKind::Inst(X86Op::Copy(Width::W128, src))) => cur = *src,
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `root` only reaches `EntryGpr(target_g)` through `Copy`,
/// same-register `CallResultGpr(_, target_g)`, and `Phi` nodes. Avoids pulling
/// untouched passthroughs or fresh same-register call outputs into `need_gprs`
/// across multi-call sequences in `clobbers_state` `_v2fast` functions.
fn is_same_gpr_passthrough(
    root: ValueId,
    target_g: Gpr,
    defs: &HashMap<ValueId, DefKind<'_>>,
    call_in_gprs: &HashMap<ValueId, &[(Gpr, ValueId)]>,
) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    let mut saw_entry = false;
    let mut saw_call_result = false;
    let mut saw_multi_phi = false;
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        match defs.get(&v) {
            Some(DefKind::Inst(X86Op::EntryGpr(g))) if *g == target_g => {
                saw_entry = true;
            }
            Some(DefKind::Inst(X86Op::Copy(Width::W64, src))) => {
                stack.push(*src);
            }
            Some(DefKind::Inst(X86Op::CallResultGpr { call_id, gpr: g })) if *g == target_g => {
                saw_call_result = true;
                if let Some(in_gprs) = call_in_gprs.get(call_id) {
                    if let Some(&(_, pre_v)) = in_gprs.iter().find(|&&(ig, _)| ig == target_g) {
                        stack.push(pre_v);
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            Some(DefKind::Phi(incoming)) if !incoming.is_empty() => {
                let mut distinct_non_self = 0usize;
                let mut first_iv: Option<ValueId> = None;
                for &(_, iv) in *incoming {
                    if iv == v {
                        continue;
                    }
                    if first_iv.map_or(true, |f| f != iv) {
                        distinct_non_self += 1;
                        if first_iv.is_none() {
                            first_iv = Some(iv);
                        }
                    }
                    stack.push(iv);
                }
                if distinct_non_self >= 2 {
                    saw_multi_phi = true;
                }
            }
            _ => return false,
        }
    }
    // Checkpoint v55 (Bug #2): A multi-arm Phi merging a CallResult with EntryGpr (or
    // another CallResult) becomes non-omitted if the call modifies `target_g` (or falls
    // back to `@__c86_ext_call`), which would lower the EntryGpr arm to literal `0` and
    // corrupt `%state[target_g]` on the non-call path.
    saw_entry && !(saw_multi_phi && saw_call_result)
}

/// Mirror of `is_same_gpr_passthrough` for 128-bit XMM registers.
fn is_same_xmm_passthrough(
    root: ValueId,
    target_x: Xmm,
    defs: &HashMap<ValueId, DefKind<'_>>,
    call_in_xmms: &HashMap<ValueId, &[(Xmm, ValueId)]>,
) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    let mut saw_entry = false;
    let mut saw_call_result = false;
    let mut saw_multi_phi = false;
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        match defs.get(&v) {
            Some(DefKind::Inst(X86Op::EntryXmm(x))) if *x == target_x => {
                saw_entry = true;
            }
            Some(DefKind::Inst(X86Op::Copy(Width::W128, src))) => {
                stack.push(*src);
            }
            Some(DefKind::Inst(X86Op::CallResultXmm { call_id, xmm: x })) if *x == target_x => {
                saw_call_result = true;
                if let Some(in_xmms) = call_in_xmms.get(call_id) {
                    if let Some(&(_, pre_v)) = in_xmms.iter().find(|&&(ix, _)| ix == target_x) {
                        stack.push(pre_v);
                    } else {
                        // Omitted from in_xmms means untouched EntryXmm(target_x).
                        saw_entry = true;
                    }
                } else {
                    return false;
                }
            }
            Some(DefKind::Phi(incoming)) if !incoming.is_empty() => {
                let mut distinct_non_self = 0usize;
                let mut first_iv: Option<ValueId> = None;
                for &(_, iv) in *incoming {
                    if iv == v {
                        continue;
                    }
                    if first_iv.map_or(true, |f| f != iv) {
                        distinct_non_self += 1;
                        if first_iv.is_none() {
                            first_iv = Some(iv);
                        }
                    }
                    stack.push(iv);
                }
                if distinct_non_self >= 2 {
                    saw_multi_phi = true;
                }
            }
            _ => return false,
        }
    }
    // Checkpoint v55 (Bug #2): Same multi-arm Phi + CallResult soundness guard for XMMs.
    saw_entry && !(saw_multi_phi && saw_call_result)
}

/// Checkpoint v50 (P1.1 Part 2B): Resolves `Terminator::TailJump.target_rip` through
/// `Copy` chains to a direct RIP-relative target guest VA (`Lea { rip_rel: true, base: None, index: None }`).
fn resolve_direct_tail_jump_target_defs(
    root: ValueId,
    defs: &HashMap<ValueId, DefKind<'_>>,
) -> Option<u64> {
    let mut cur = root;
    let mut visited = HashSet::new();
    while visited.insert(cur) {
        match defs.get(&cur) {
            Some(DefKind::Inst(X86Op::Lea(addr)))
                if addr.rip_rel && !addr.seg_gs && addr.base.is_none() && addr.index.is_none() =>
            {
                return Some(addr.disp as u64);
            }
            Some(DefKind::Inst(X86Op::Copy(Width::W64, src))) => cur = *src,
            _ => return None,
        }
    }
    None
}

/// Public helper for `lib.rs` to resolve a direct `Terminator::TailJump` target VA on `func`.
pub fn resolve_direct_tail_jump_target(func: &X86Function, target_rip: ValueId) -> Option<u64> {
    let mut defs: HashMap<ValueId, DefKind<'_>> = HashMap::new();
    for b in &func.blocks {
        for phi in &b.phis {
            defs.insert(phi.dst, DefKind::Phi(&phi.incoming));
        }
        for inst in &b.insts {
            if let Some(dst) = inst.dst {
                defs.insert(dst, DefKind::Inst(&inst.op));
            }
        }
    }
    resolve_direct_tail_jump_target_defs(target_rip, &defs)
}

/// Unknown #130: Proves which entry-block callee-saved stack slots `[entry_rsp + off]`
/// hold `EntryGpr(g)` / `EntryXmm(x)` unchanged across the entire function.
///
/// Soundness requirements (all verified statically on `X86Function`):
/// 1. The save occurs in `func.blocks[0]` (unique entry block, dominates all blocks)
///    before any `CallDirect`/`CallExternal`, at `GuestStackFrame { offset: Some(off) }`
///    with `off < 0` (prologue frame slot) or `off in [8, 32]` (Win64 home space for GPR).
/// 2. No dynamic-offset stack store (`GuestStackFrame { offset: None }`) and no
///    `RepStos`/`RepMovs` exists in the function.
/// 3. No stack store (`Store`, `StoreScalarFp`, `AtomicCmpxchg`, `AtomicXadd`) in any
///    block overlaps `[off, off + size)` except an identical store of the same entry reg.
/// 4. At every `CallDirect`/`CallExternal`, the guest stack pointer offset `call_rsp`
///    is statically known and its 32-byte Win64 shadow space (`[call_rsp, call_rsp + 32)`)
///    lies strictly below `off` (`call_rsp + 32 <= off`).
/// 5. No escaped stack pointer (`Store.val`, non-RSP/RBP `CallDirect.in_gprs`, or
///    non-RSP/RBP `CallExternal.deopt.live_gprs`) has unknown offset or `offset >= off`.
///
/// Returns `(saved_gpr_slots, saved_xmm_slots, gpr_save_inst_indices, xmm_save_inst_indices)`
/// where inst indices are inside `func.blocks[0]`.
fn find_saved_callee_slots(
    func: &X86Function,
    defs: &HashMap<ValueId, DefKind<'_>>,
) -> (
    HashMap<i32, Gpr>,
    HashMap<i32, Xmm>,
    usize,
    HashMap<usize, Gpr>,
    HashMap<usize, Xmm>,
) {
    let empty = (HashMap::new(), HashMap::new(), 0usize, HashMap::new(), HashMap::new());
    if func.blocks.is_empty() {
        return empty;
    }

    // 1. Recompute constant stack-pointer offsets (same fixpoint as stack_provenance.rs)
    //    so we can verify `call_rsp` shadow-space separation and escaped pointer bounds.
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut call_pre_rsp: HashMap<ValueId, ValueId> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match (inst.dst, &inst.op) {
                (Some(dst), X86Op::Const(_, v)) => {
                    consts.insert(dst, *v as i64);
                }
                (Some(tok), X86Op::CallDirect { in_gprs, .. }) => {
                    if let Some(&(_, rsp_v)) = in_gprs.iter().find(|&&(g, _)| g == Gpr::Rsp) {
                        call_pre_rsp.insert(tok, rsp_v);
                    }
                }
                (Some(tok), X86Op::CallExternal { deopt, .. }) => {
                    if let Some(&(_, rsp_v)) = deopt.live_gprs.iter().find(|&&(g, _)| g == Gpr::Rsp) {
                        call_pre_rsp.insert(tok, rsp_v);
                    }
                }
                _ => {}
            }
        }
    }
    // 2. Sound 2-phase stack-pointer propagation:
    //    Phase A: Mark every value that can originate from a non-stack source as `non_stack`
    //             and propagate to fixpoint (any Phi with a non-stack incoming edge is non-stack).
    //    Phase B: Propagate exact RSP-relative offsets (Some(off) / None) only across values
    //             proven NOT in `non_stack`, safely handling loop-carried RSP PHIs.
    let mut non_stack: std::collections::BTreeSet<ValueId> = std::collections::BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(dst) = inst.dst else { continue };
            let may_be_stack = matches!(
                &inst.op,
                X86Op::EntryGpr(Gpr::Rsp)
                    | X86Op::CallResultGpr { gpr: Gpr::Rsp, .. }
                    | X86Op::Copy(_, _)
                    | X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        rhs: Some(_),
                        ..
                    }
            ) || matches!(&inst.op, X86Op::Lea(addr) if !addr.seg_gs && addr.base.is_some());
            if !may_be_stack {
                non_stack.insert(dst);
            }
        }
    }
    let mut ns_changed = true;
    while ns_changed {
        ns_changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if !non_stack.contains(&phi.dst)
                    && phi.incoming.iter().any(|(_, v)| non_stack.contains(v))
                {
                    non_stack.insert(phi.dst);
                    ns_changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_stack.contains(&dst) {
                    continue;
                }
                let is_ns = match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => false,
                    X86Op::CallResultGpr { call_id, gpr: Gpr::Rsp } => call_pre_rsp
                        .get(call_id)
                        .map_or(true, |pre| non_stack.contains(pre)),
                    X86Op::Copy(_, src) => non_stack.contains(src),
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        addr.base.map_or(true, |base| non_stack.contains(&base))
                    }
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(_),
                        ..
                    } => non_stack.contains(lhs),
                    _ => true,
                };
                if is_ns {
                    non_stack.insert(dst);
                    ns_changed = true;
                }
            }
        }
    }

    let mut stack_ptrs: BTreeMap<ValueId, Option<i32>> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                if non_stack.contains(&phi.dst) {
                    continue;
                }
                let visited: Vec<Option<i32>> = phi
                    .incoming
                    .iter()
                    .filter(|(_, v)| *v != phi.dst)
                    .filter_map(|(_, v)| stack_ptrs.get(v).copied())
                    .collect();
                if !visited.is_empty() {
                    let first = visited[0];
                    let merged = if visited.iter().all(|&x| x == first) {
                        first
                    } else {
                        None
                    };
                    if stack_ptrs.get(&phi.dst).copied() != Some(merged) {
                        stack_ptrs.insert(phi.dst, merged);
                        changed = true;
                    }
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                if non_stack.contains(&dst) || matches!(stack_ptrs.get(&dst), Some(None)) {
                    continue;
                }
                let derived = match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => Some(Some(0i32)),
                    X86Op::CallResultGpr { call_id, gpr: Gpr::Rsp } => {
                        call_pre_rsp
                            .get(call_id)
                            .and_then(|pre| stack_ptrs.get(pre).copied())
                    }
                    X86Op::Copy(_, src) => stack_ptrs.get(src).copied(),
                    X86Op::Lea(addr) if !addr.seg_gs => {
                        addr.base.and_then(|base| {
                            stack_ptrs.get(&base).map(|base_off| {
                                if addr.index.is_some() {
                                    None
                                } else {
                                    base_off.and_then(|o| {
                                        (o as i64)
                                            .checked_add(addr.disp)
                                            .and_then(|s| i32::try_from(s).ok())
                                    })
                                }
                            })
                        })
                    }
                    X86Op::Alu {
                        kind: AluKind::Add | AluKind::Sub,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => {
                        if let Some(base_off) = stack_ptrs.get(lhs) {
                            let delta = consts.get(rhs).copied();
                            let new_off = match (base_off, delta, &inst.op) {
                                (Some(o), Some(d), X86Op::Alu { kind: AluKind::Add, .. }) => {
                                    (*o as i64).checked_add(d).and_then(|s| i32::try_from(s).ok())
                                }
                                (Some(o), Some(d), X86Op::Alu { kind: AluKind::Sub, .. }) => {
                                    (*o as i64).checked_sub(d).and_then(|s| i32::try_from(s).ok())
                                }
                                _ => None,
                            };
                            Some(new_off)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(off) = derived {
                    if stack_ptrs.get(&dst).copied() != Some(off) {
                        stack_ptrs.insert(dst, off);
                        changed = true;
                    }
                }
            }
        }
    }

    // 2. Scan all blocks for dynamic stack stores, RepStos/RepMovs, call shadow tops,
    //    and escaped stack pointer bounds.
    let mut max_call_shadow_top: Option<i32> = None;
    let mut max_escaped_off: Option<i32> = None;
    let mut has_unknown_escape = false;
    // All static stack stores: (offset, size_bytes, stored_gpr_opt, stored_xmm_opt)
    let mut stack_stores: Vec<(i32, i32, Option<Gpr>, Option<Xmm>)> = Vec::new();

    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                X86Op::RepStos { .. } | X86Op::RepMovs { .. } => {
                    return empty;
                }
                X86Op::Store { ty, val, prov, .. } => {
                    if let Some(&esc_off) = stack_ptrs.get(val) {
                        match esc_off {
                            Some(o) => max_escaped_off = Some(max_escaped_off.map_or(o, |m| m.max(o))),
                            None => has_unknown_escape = true,
                        }
                    }
                    match prov {
                        MemProvenance::GuestStackFrame { offset: None, .. } => return empty,
                        MemProvenance::GuestStackFrame { offset: Some(off), .. } => {
                            let sz: i32 = match ty {
                                MemType::I8 => 1,
                                MemType::I16 => 2,
                                MemType::I32 | MemType::F32 => 4,
                                MemType::I64 | MemType::F64 => 8,
                                MemType::V128 => 16,
                            };
                            let eg = if *ty == MemType::I64 { trace_direct_entry_gpr(*val, defs) } else { None };
                            let ex = if *ty == MemType::V128 { trace_direct_entry_xmm(*val, defs) } else { None };
                            stack_stores.push((*off, sz, eg, ex));
                        }
                        _ => {}
                    }
                }
                X86Op::StoreScalarFp { fp_w, prov, .. } => match prov {
                    MemProvenance::GuestStackFrame { offset: None, .. } => return empty,
                    MemProvenance::GuestStackFrame { offset: Some(off), .. } => {
                        let sz = if *fp_w == FpWidth::F64 { 8 } else { 4 };
                        stack_stores.push((*off, sz, None, None));
                    }
                    _ => {}
                },
                X86Op::AtomicCmpxchg { width, addr, .. } | X86Op::AtomicXadd { width, addr, .. } | X86Op::AtomicXchg { width, addr, .. } => {
                    if let Some(base) = addr.base {
                        if let Some(&base_off) = stack_ptrs.get(&base) {
                            match (base_off, addr.index) {
                                (Some(bo), None) => {
                                    if let Some(off) = (bo as i64).checked_add(addr.disp).and_then(|s| i32::try_from(s).ok()) {
                                        stack_stores.push((off, (width.bits() / 8) as i32, None, None));
                                    } else {
                                        return empty;
                                    }
                                }
                                _ => return empty,
                            }
                        }
                    }
                }
                X86Op::CallDirect { in_gprs, .. } => {
                    let rsp_off = in_gprs
                        .iter()
                        .find(|&&(g, _)| g == Gpr::Rsp)
                        .and_then(|&(_, v)| stack_ptrs.get(&v).copied().flatten());
                    match rsp_off.and_then(|o| o.checked_add(32)) {
                        Some(top) => max_call_shadow_top = Some(max_call_shadow_top.map_or(top, |m| m.max(top))),
                        None => return empty,
                    }
                    for &(g, v) in in_gprs {
                        if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                            if let Some(&esc_off) = stack_ptrs.get(&v) {
                                match esc_off {
                                    Some(o) => max_escaped_off = Some(max_escaped_off.map_or(o, |m| m.max(o))),
                                    None => has_unknown_escape = true,
                                }
                            }
                        }
                    }
                }
                X86Op::CallExternal { target, deopt, .. } => {
                    if let Some(&esc_off) = stack_ptrs.get(target) {
                        match esc_off {
                            Some(o) => max_escaped_off = Some(max_escaped_off.map_or(o, |m| m.max(o))),
                            None => has_unknown_escape = true,
                        }
                    }
                    let rsp_off = deopt
                        .live_gprs
                        .iter()
                        .find(|&&(g, _)| g == Gpr::Rsp)
                        .and_then(|&(_, v)| stack_ptrs.get(&v).copied().flatten());
                    match rsp_off.and_then(|o| o.checked_add(32)) {
                        Some(top) => max_call_shadow_top = Some(max_call_shadow_top.map_or(top, |m| m.max(top))),
                        None => return empty,
                    }
                    for &(g, v) in &deopt.live_gprs {
                        if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                            if let Some(&esc_off) = stack_ptrs.get(&v) {
                                match esc_off {
                                    Some(o) => max_escaped_off = Some(max_escaped_off.map_or(o, |m| m.max(o))),
                                    None => has_unknown_escape = true,
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if has_unknown_escape {
        return empty;
    }

    // 3. Locate the x86 prologue block: blocks[0] is the synthetic EntryGpr/EntryXmm
    //    materialization block which unconditionally branches to blocks[1]. Follow that
    //    single-predecessor edge so we scan the actual entry basic block.
    let mut prologue_bb_idx = 0usize;
    if let Terminator::Jump(succ) = func.blocks[0].term {
        if let Some(s_idx) = func.blocks.iter().position(|b| b.id == succ) {
            let pred_count = func
                .blocks
                .iter()
                .filter(|b| b.term.successors().contains(&succ))
                .count();
            if pred_count == 1 {
                prologue_bb_idx = s_idx;
            }
        }
    }

    let mut saved_gpr_slots: HashMap<i32, Gpr> = HashMap::new();
    let mut saved_xmm_slots: HashMap<i32, Xmm> = HashMap::new();
    let mut gpr_save_insts: HashMap<usize, Gpr> = HashMap::new();
    let mut xmm_save_insts: HashMap<usize, Xmm> = HashMap::new();

    for (idx, inst) in func.blocks[prologue_bb_idx].insts.iter().enumerate() {
        match &inst.op {
            X86Op::CallDirect { .. } | X86Op::CallExternal { .. } => break,
            X86Op::Store {
                ty: MemType::I64,
                val,
                prov: MemProvenance::GuestStackFrame { offset: Some(off), .. },
                ..
            } if *off < 0 || (*off >= 8 && *off <= 32) => {
                if let Some(g) = trace_direct_entry_gpr(*val, defs) {
                    if matches!(
                        g,
                        Gpr::Rbx | Gpr::Rbp | Gpr::Rdi | Gpr::Rsi | Gpr::R12 | Gpr::R13 | Gpr::R14 | Gpr::R15
                    ) {
                        let shadow_ok = max_call_shadow_top.map_or(true, |top| top <= *off);
                        let escape_ok = max_escaped_off.map_or(true, |eo| eo < *off);
                        let no_clobber = stack_stores.iter().all(|&(s_off, s_sz, s_eg, _)| {
                            let s_end = s_off.saturating_add(s_sz);
                            let c_end = off.saturating_add(8);
                            let overlaps = s_off < c_end && *off < s_end;
                            !overlaps || (s_off == *off && s_sz == 8 && s_eg == Some(g))
                        });
                        if shadow_ok && escape_ok && no_clobber {
                            saved_gpr_slots.insert(*off, g);
                            gpr_save_insts.insert(idx, g);
                        }
                    }
                }
            }
            X86Op::Store {
                ty: MemType::V128,
                val,
                prov: MemProvenance::GuestStackFrame { offset: Some(off), .. },
                ..
            } if *off < 0 => {
                if let Some(x) = trace_direct_entry_xmm(*val, defs) {
                    if x.0 >= 6 {
                        let shadow_ok = max_call_shadow_top.map_or(true, |top| top <= *off);
                        let escape_ok = max_escaped_off.map_or(true, |eo| eo < *off);
                        let no_clobber = stack_stores.iter().all(|&(s_off, s_sz, _, s_ex)| {
                            let s_end = s_off.saturating_add(s_sz);
                            let c_end = off.saturating_add(16);
                            let overlaps = s_off < c_end && *off < s_end;
                            !overlaps || (s_off == *off && s_sz == 16 && s_ex == Some(x))
                        });
                        if shadow_ok && escape_ok && no_clobber {
                            saved_xmm_slots.insert(*off, x);
                            xmm_save_insts.insert(idx, x);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (saved_gpr_slots, saved_xmm_slots, prologue_bb_idx, gpr_save_insts, xmm_save_insts)
}


/// Phase 2A Tier 2: Sound intraprocedural taint/escape summary for `EntryGpr(g)`.
///
/// Returns `(local_escape_gprs, call_escape_deps)` where:
/// - bit `g as u8` in `local_escape_gprs` is 1 iff a value derived from `EntryGpr(g)`
///   may be stored into memory, passed to an external call, exposed to a deopt exit,
///   or returned to the caller in a modified/different register.
/// - `(target_va, callee_gpr, caller_mask)` in `call_escape_deps` records that `caller_mask`
///   flows into `callee_gpr` at a `CallDirect` to `target_va`.
fn compute_local_gpr_escapes(
    func: &X86Function,
    defs: &HashMap<ValueId, DefKind<'_>>,
    call_target: &HashMap<ValueId, u64>,
    call_in_gprs: &HashMap<ValueId, &[(Gpr, ValueId)]>,
    saved_gpr_slots: &HashMap<i32, Gpr>,
    prologue_bb_idx: usize,
    gpr_save_insts: &HashMap<usize, Gpr>,
) -> (u16, Vec<(u64, Gpr, u16)>, Vec<(u64, Gpr, Option<Gpr>, u16)>) {
    // Unknown #153: Separate unconditional taint (`taint`) from call-modification-gated
    // cross-register taint (`mod_dep_taint`: `(callee_va, out_gpr) -> caller_entry_mask`).
    // If `callee_va` does NOT modify `out_gpr`, `CallResultGpr { call_id, gpr: out_gpr }`
    // only preserves `in_gprs[out_gpr]`'s taint and cannot smear unrelated live-across
    // callee-saved registers (e.g. `%rsi` holding `EntryGpr(R9)` across `ZSTD_safecopy`)
    // into untouched registers like `%r12`.
    let mut taint: HashMap<ValueId, u16> = HashMap::new();
    let mut mod_dep_taint: HashMap<ValueId, BTreeMap<(u64, Gpr, Option<Gpr>), u16>> = HashMap::new();
    let merge_dep = |dst_map: &mut HashMap<ValueId, BTreeMap<(u64, Gpr, Option<Gpr>), u16>>,
                     dst: ValueId,
                     src_entries: &[(u64, Gpr, Option<Gpr>, u16)]|
     -> bool {
        if src_entries.is_empty() {
            return false;
        }
        let entry = dst_map.entry(dst).or_default();
        let mut c = false;
        for &(tva, cg, ag, m) in src_entries {
            if m == 0 {
                continue;
            }
            let e = entry.entry((tva, cg, ag)).or_insert(0);
            if (*e | m) != *e {
                *e |= m;
                c = true;
            }
        }
        c
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                let mut m = 0u16;
                let mut deps: Vec<(u64, Gpr, Option<Gpr>, u16)> = Vec::new();
                for &(_, iv) in &phi.incoming {
                    if let Some(&tm) = taint.get(&iv) {
                        m |= tm;
                    }
                    if let Some(dm) = mod_dep_taint.get(&iv) {
                        for (&(tva, cg, ag), &vm) in dm {
                            deps.push((tva, cg, ag, vm));
                        }
                    }
                }
                if m != 0 {
                    let prev = taint.get(&phi.dst).copied().unwrap_or(0);
                    if (prev | m) != prev {
                        taint.insert(phi.dst, prev | m);
                        changed = true;
                    }
                }
                if merge_dep(&mut mod_dep_taint, phi.dst, &deps) {
                    changed = true;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                let mut deps: Vec<(u64, Gpr, Option<Gpr>, u16)> = Vec::new();
                let collect_deps = |v: ValueId, out: &mut Vec<(u64, Gpr, Option<Gpr>, u16)>| {
                    if let Some(dm) = mod_dep_taint.get(&v) {
                        for (&(tva, cg, ag), &vm) in dm {
                            out.push((tva, cg, ag, vm));
                        }
                    }
                };
                let m = match &inst.op {
                    X86Op::EntryGpr(g) => 1u16 << (*g as u8),
                    X86Op::Copy(_, src) => {
                        collect_deps(*src, &mut deps);
                        taint.get(src).copied().unwrap_or(0)
                    }
                    X86Op::Lea(addr) => {
                        if let Some(v) = addr.base { collect_deps(v, &mut deps); }
                        if let Some((v, _)) = addr.index { collect_deps(v, &mut deps); }
                        let bm = addr.base.and_then(|v| taint.get(&v).copied()).unwrap_or(0);
                        let im = addr.index.and_then(|(v, _)| taint.get(&v).copied()).unwrap_or(0);
                        bm | im
                    }
                    X86Op::Alu { lhs, rhs, .. } => {
                        collect_deps(*lhs, &mut deps);
                        if let Some(v) = rhs { collect_deps(*v, &mut deps); }
                        let lm = taint.get(lhs).copied().unwrap_or(0);
                        let rm = rhs.and_then(|v| taint.get(&v).copied()).unwrap_or(0);
                        lm | rm
                    }
                    X86Op::Select { true_val, false_val, .. } => {
                        collect_deps(*true_val, &mut deps);
                        collect_deps(*false_val, &mut deps);
                        taint.get(true_val).copied().unwrap_or(0)
                            | taint.get(false_val).copied().unwrap_or(0)
                    }
                    X86Op::CallResultGpr { call_id, gpr } => {
                        let args = call_in_gprs.get(call_id).copied().unwrap_or(&[]);
                        let mut same_m = 0u16;
                        let mut other_m = 0u16;
                        let opt_tva = call_target.get(call_id).copied();
                        for &(ag, v) in args {
                            if matches!(ag, Gpr::Rsp | Gpr::Rbp) {
                                continue;
                            }
                            let vm = taint.get(&v).copied().unwrap_or(0);
                            if ag == *gpr {
                                same_m |= vm;
                                collect_deps(v, &mut deps);
                            } else if vm != 0 {
                                if let Some(tva) = opt_tva {
                                    deps.push((tva, *gpr, Some(ag), vm));
                                } else {
                                    other_m |= vm;
                                }
                            }
                        }
                        if opt_tva.is_some() {
                            same_m
                        } else {
                            // Indirect/external call target unknown: conservatively merge all args.
                            same_m | other_m
                        }
                    }
                    _ => 0,
                };
                if m != 0 {
                    let prev = taint.get(&dst).copied().unwrap_or(0);
                    if (prev | m) != prev {
                        taint.insert(dst, prev | m);
                        changed = true;
                    }
                }
                if merge_dep(&mut mod_dep_taint, dst, &deps) {
                    changed = true;
                }
            }
        }
    }

    let get_t = |v: &ValueId| taint.get(v).copied().unwrap_or(0);
    let mut local_escape_gprs = 0u16;
    let mut prologue_save_escape_gprs = 0u16;
    let mut call_escape_deps: Vec<(u64, Gpr, u16)> = Vec::new();
    let mut ret_escape_deps: Vec<(u64, Gpr, Option<Gpr>, u16)> = Vec::new();
    let push_mod_deps = |v: &ValueId, mask_filter: u16, out: &mut Vec<(u64, Gpr, Option<Gpr>, u16)>| {
        if let Some(dm) = mod_dep_taint.get(v) {
            for (&(tva, cg, ag), &vm) in dm {
                let f = vm & mask_filter;
                if f != 0 {
                    out.push((tva, cg, ag, f));
                }
            }
        }
    };

    for (b_idx, b) in func.blocks.iter().enumerate() {
        for (i_idx, inst) in b.insts.iter().enumerate() {
            match &inst.op {
                X86Op::Store { val, .. } => {
                    // Unknown #153: Proven prologue callee-saved register spills to the
                    // function's private stack frame (e.g. `push %rsi` in `ZSTD_safecopy`)
                    // do NOT publish the register value unless this function's own stack
                    // pointer (`Rsp`) escapes. Defer them to `prologue_save_escape_gprs`.
                    if b_idx == prologue_bb_idx && gpr_save_insts.contains_key(&i_idx) {
                        prologue_save_escape_gprs |= get_t(val);
                    } else {
                        // Only the stored value escapes; dereferencing `addr` does not publish the pointer.
                        local_escape_gprs |= get_t(val);
                        push_mod_deps(val, u16::MAX, &mut ret_escape_deps);
                    }
                }
                X86Op::AtomicCmpxchg { expected, desired, .. } => {
                    local_escape_gprs |= get_t(expected) | get_t(desired);
                    push_mod_deps(expected, u16::MAX, &mut ret_escape_deps);
                    push_mod_deps(desired, u16::MAX, &mut ret_escape_deps);
                }
                X86Op::AtomicXadd { delta: val, .. }
                | X86Op::AtomicXchg { val, .. }
                | X86Op::RepStos { val, .. } => {
                    local_escape_gprs |= get_t(val);
                    push_mod_deps(val, u16::MAX, &mut ret_escape_deps);
                }
                X86Op::CallExternal { target, deopt, .. } => {
                    local_escape_gprs |= get_t(target);
                    push_mod_deps(target, u16::MAX, &mut ret_escape_deps);
                    for &(g, v) in &deopt.live_gprs {
                        if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                            local_escape_gprs |= get_t(&v);
                            push_mod_deps(&v, u16::MAX, &mut ret_escape_deps);
                        }
                    }
                }
                X86Op::CallDirect { target_va, in_gprs, .. } => {
                    for &(cg, v) in in_gprs {
                        if !matches!(cg, Gpr::Rsp | Gpr::Rbp) {
                            let m = get_t(&v);
                            if m != 0 {
                                call_escape_deps.push((*target_va, cg, m));
                            }
                            push_mod_deps(&v, u16::MAX, &mut ret_escape_deps);
                        }
                    }
                }
                X86Op::DeoptExit { deopt, .. } => {
                    for &(g, v) in &deopt.live_gprs {
                        if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                            local_escape_gprs |= get_t(&v);
                            push_mod_deps(&v, u16::MAX, &mut ret_escape_deps);
                        }
                    }
                }
                _ => {}
            }
        }
        match &b.term {
            Terminator::Ret { out_gprs, .. } => {
                for &(out_g, v) in out_gprs {
                    if matches!(out_g, Gpr::Rsp | Gpr::Rbp) {
                        continue;
                    }
                    // Unchanged passthrough or proven prologue callee-saved restore does not escape.
                    let unchanged = trace_direct_entry_gpr(v, defs) == Some(out_g)
                        || matches!(
                            defs.get(&v),
                            Some(DefKind::Inst(X86Op::Load {
                                ty: MemType::I64,
                                prov: MemProvenance::GuestStackFrame { offset: Some(off), .. },
                                ..
                            })) if saved_gpr_slots.get(off) == Some(&out_g)
                        );
                    if !unchanged {
                        // Unknown #153: Returning `EntryGpr(out_g)` in the SAME register `out_g`
                        // (including across a Phi when an error branch leaves `out_g` untouched,
                        // e.g. `ZSTD_execSequenceEnd` R8/R9) does not hide an escape because the
                        // caller's `stack_provenance::may_hold_stack_ptr` tracks same-GPR
                        // `CallResultGpr` passthrough. Only cross-register flows (`g != out_g`)
                        // escape through `Ret`.
                        let cross_mask = !((1u16 << (out_g as u8)) | (1u16 << (Gpr::Rsp as u8)));
                        local_escape_gprs |= get_t(&v) & cross_mask;
                        push_mod_deps(&v, cross_mask, &mut ret_escape_deps);
                    }
                }
            }
            Terminator::Deopt { deopt, .. } => {
                for &(g, v) in &deopt.live_gprs {
                    if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                        local_escape_gprs |= get_t(&v);
                        push_mod_deps(&v, u16::MAX, &mut ret_escape_deps);
                    }
                }
            }
            Terminator::TailJump { target_rip, out_gprs, .. } => {
                local_escape_gprs |= get_t(target_rip);
                push_mod_deps(target_rip, u16::MAX, &mut ret_escape_deps);
                for &(g, v) in out_gprs {
                    if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                        local_escape_gprs |= get_t(&v);
                        push_mod_deps(&v, u16::MAX, &mut ret_escape_deps);
                    }
                }
            }
            _ => {}
        }
    }

    let rsp_bit = 1u16 << (Gpr::Rsp as u8);
    let rsp_escapes = (local_escape_gprs & rsp_bit) != 0
        || call_escape_deps.iter().any(|&(_, _, m)| (m & rsp_bit) != 0);
    if rsp_escapes {
        local_escape_gprs |= prologue_save_escape_gprs;
    }

    (local_escape_gprs, call_escape_deps, ret_escape_deps)
}

/// Extracts compact `FnSummary` metadata from a lifted `X86Function` so the full IR can be dropped immediately.
pub fn summarize_v2_fast_callee<'a>(func: &'a X86Function, sym: impl Into<String>) -> Option<FnSummary> {
    summarize_v2_fast_callee_with_allocs(func, sym, &AllocatorSet::default())
}

/// Extracts compact `FnSummary` metadata from a lifted `X86Function` with allocator-seeded
/// alignment provenance (Unknown #139) so full IR can be dropped immediately.
pub fn summarize_v2_fast_callee_with_allocs<'a>(
    func: &'a X86Function,
    sym: impl Into<String>,
    allocators: &AllocatorSet,
) -> Option<FnSummary> {
    summarize_v2_fast_callee_with_reason(func, sym, allocators, true).ok()
}

/// Checkpoint v49 (P0.2/P2.3): Extracts `FnSummary` or the exact `V2FastRejectReason`.
/// When `aggressive_interproc` is `false`, skips expensive per-callsite alignment and
/// private-parameter provenance extraction (P2.3).
pub fn summarize_v2_fast_callee_with_reason<'a>(
    func: &'a X86Function,
    sym: impl Into<String>,
    allocators: &AllocatorSet,
    aggressive_interproc: bool,
) -> Result<FnSummary, V2FastRejectReason> {
    let sym = sym.into();
    let mut has_ret = false;
    let mut has_deopt = false;
    let mut local_needs_state = false;
    let mut local_clobbers_state = false;
    let mut defs: HashMap<ValueId, DefKind<'a>> = HashMap::new();
    let mut call_target: HashMap<ValueId, u64> = HashMap::new();
    let mut call_in_gprs: HashMap<ValueId, &'a [(Gpr, ValueId)]> = HashMap::new();
    let mut call_in_xmms: HashMap<ValueId, &'a [(Xmm, ValueId)]> = HashMap::new();
    let mut direct_callees: BTreeSet<u64> = BTreeSet::new();
    let mut tail_jump_callees: BTreeSet<u64> = BTreeSet::new();

    for b in &func.blocks {
        for phi in &b.phis {
            defs.insert(phi.dst, DefKind::Phi(&phi.incoming));
        }
        for inst in &b.insts {
            if let Some(dst) = inst.dst {
                defs.insert(dst, DefKind::Inst(&inst.op));
            }
            match &inst.op {
                X86Op::EntryFlags => return Err(V2FastRejectReason::EntryFlags),
                X86Op::CallDirect {
                    target_va,
                    in_gprs,
                    in_xmms,
                    ..
                } => {
                    direct_callees.insert(*target_va);
                    if let Some(tok) = inst.dst {
                        call_target.insert(tok, *target_va);
                        call_in_gprs.insert(tok, in_gprs.as_slice());
                        call_in_xmms.insert(tok, in_xmms.as_slice());
                    }
                }
                X86Op::CallExternal { .. } => {
                    local_needs_state = true;
                    local_clobbers_state = true;
                }
                X86Op::Lea(addr)
                | X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. }
                | X86Op::AtomicCmpxchg { addr, .. }
                | X86Op::AtomicXadd { addr, .. } | X86Op::AtomicXchg { addr, .. } => {
                    if addr.seg_gs || addr.rip_rel {
                        local_needs_state = true;
                    }
                }
                X86Op::Div { .. } | X86Op::DeoptExit { .. } => {
                    // Cold deopt traps slide compile-time guest RIPs by %image_slide (loaded from %state).
                    local_needs_state = true;
                    has_deopt = true;
                }
                _ => {}
            }
        }
        match &b.term {
            Terminator::Ret { .. } => {
                has_ret = true;
            }
            Terminator::Deopt { .. } => {
                // Terminator::Deopt slides deopt.guest_rip by %image_slide (loaded from %state).
                local_needs_state = true;
                has_deopt = true;
            }
            Terminator::TailJump { target_rip, .. } => {
                // Checkpoint v50 (P1.1 Part 2B): Allow direct RIP-relative TailJumps;
                // `build_v2_fast_callees_with_stats` verifies the target is an active
                // same-page `_v2fast` callee and prunes with `HasTailJump` otherwise.
                if let Some(tva) = resolve_direct_tail_jump_target_defs(*target_rip, &defs) {
                    tail_jump_callees.insert(tva);
                    has_ret = true;
                } else {
                    return Err(V2FastRejectReason::HasTailJump);
                }
            }
            _ => {}
        }
    }
    if !has_ret {
        return Err(V2FastRejectReason::NoRet);
    }

    // Unknown #130: Identify provably unchanged entry-block callee-saved stack slots.
    let (saved_gpr_slots, saved_xmm_slots, prologue_bb_idx, gpr_save_insts, xmm_save_insts) =
        find_saved_callee_slots(func, &defs);
    let has_mid_fn_deopt = func.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Deopt { .. } | Terminator::TailJump { .. } | Terminator::Switch { .. })
            || b.insts.iter().any(|i| matches!(i.op, X86Op::Div { .. } | X86Op::DeoptExit { .. }))
    });

    // 1. Determine locally modified GPRs/XMMs vs passthroughs from Entry/CallDirect.
    let mut local_mod_gprs: BTreeSet<Gpr> = BTreeSet::new();
    let mut local_mod_xmms: BTreeSet<Xmm> = BTreeSet::new();
    let mut ret_gpr_call_deps: Vec<(Gpr, u64)> = Vec::new();
    let mut ret_xmm_call_deps: Vec<(Xmm, u64)> = Vec::new();

    for b in &func.blocks {
        if let Terminator::Ret {
            out_gprs, out_xmms, ..
        }
        | Terminator::TailJump {
            out_gprs, out_xmms, ..
        } = &b.term
        {
            for &(g, root_v) in out_gprs {
                let mut visited = HashSet::new();
                let mut stack = vec![root_v];
                while let Some(v) = stack.pop() {
                    if !visited.insert(v) {
                        continue;
                    }
                    match defs.get(&v) {
                        Some(DefKind::Inst(X86Op::EntryGpr(g2))) if *g2 == g => {}
                        Some(DefKind::Inst(X86Op::Load {
                            ty: MemType::I64,
                            prov: MemProvenance::GuestStackFrame { offset: Some(off), .. },
                            ..
                        })) if saved_gpr_slots.get(off) == Some(&g) => {}
                        Some(DefKind::Inst(X86Op::Copy(Width::W64, src))) => {
                            stack.push(*src);
                        }
                        Some(DefKind::Inst(X86Op::CallResultGpr { call_id, gpr }))
                            if *gpr == g =>
                        {
                            if let Some(&tva) = call_target.get(call_id) {
                                ret_gpr_call_deps.push((g, tva));
                                if let Some(in_gprs) = call_in_gprs.get(call_id) {
                                    if let Some(&(_, pre_v)) =
                                        in_gprs.iter().find(|&&(cg, _)| cg == g)
                                    {
                                        stack.push(pre_v);
                                    }
                                }
                            } else {
                                local_mod_gprs.insert(g);
                            }
                        }
                        Some(DefKind::Phi(incoming)) => {
                            for &(_, iv) in *incoming {
                                stack.push(iv);
                            }
                        }
                        _ => {
                            local_mod_gprs.insert(g);
                        }
                    }
                }
            }
            for &(x, root_v) in out_xmms {
                let mut visited = HashSet::new();
                let mut stack = vec![root_v];
                while let Some(v) = stack.pop() {
                    if !visited.insert(v) {
                        continue;
                    }
                    match defs.get(&v) {
                        Some(DefKind::Inst(X86Op::EntryXmm(x2))) if *x2 == x => {}
                        Some(DefKind::Inst(X86Op::Load {
                            ty: MemType::V128,
                            prov: MemProvenance::GuestStackFrame { offset: Some(off), .. },
                            ..
                        })) if saved_xmm_slots.get(off) == Some(&x) => {}
                        Some(DefKind::Inst(X86Op::Copy(Width::W128, src))) => {
                            stack.push(*src);
                        }
                        Some(DefKind::Inst(X86Op::CallResultXmm { call_id, xmm }))
                            if *xmm == x =>
                        {
                            if let Some(&tva) = call_target.get(call_id) {
                                ret_xmm_call_deps.push((x, tva));
                                if let Some(in_xmms) = call_in_xmms.get(call_id) {
                                    if let Some(&(_, pre_v)) =
                                        in_xmms.iter().find(|&&(cx, _)| cx == x)
                                    {
                                        stack.push(pre_v);
                                    }
                                }
                            } else {
                                local_mod_xmms.insert(x);
                            }
                        }
                        Some(DefKind::Phi(incoming)) => {
                            for &(_, iv) in *incoming {
                                stack.push(iv);
                            }
                        }
                        _ => {
                            local_mod_xmms.insert(x);
                        }
                    }
                }
            }
        }
    }

    // 2. Determine locally needed EntryGprs / EntryXmms (any value used by a
    // real instruction/terminator other than CallDirect.in_* and Ret.out_*).
    let mut local_need_gprs: BTreeSet<Gpr> = BTreeSet::new();
    let mut local_need_xmms: BTreeSet<Xmm> = BTreeSet::new();
    let mut prologue_saved_gprs: BTreeSet<Gpr> = BTreeSet::new();
    let mut prologue_saved_xmms: BTreeSet<Xmm> = BTreeSet::new();
    let mut call_gpr_sources: Vec<(u64, Gpr, Vec<Gpr>)> = Vec::new();
    let mut call_xmm_sources: Vec<(u64, Xmm, Vec<Xmm>)> = Vec::new();
    let mut call_gpr_non_passthrough_sources: Vec<(u64, Gpr, Vec<Gpr>)> = Vec::new();
    let mut call_xmm_non_passthrough_sources: Vec<(u64, Xmm, Vec<Xmm>)> = Vec::new();
    let mut ret_out_gpr_sources: Vec<(Gpr, Vec<Gpr>)> = Vec::new();
    let mut ret_out_xmm_sources: Vec<(Xmm, Vec<Xmm>)> = Vec::new();
    let mut tail_out_gpr_sources: Vec<(Gpr, Vec<Gpr>)> = Vec::new();
    let mut tail_out_xmm_sources: Vec<(Xmm, Vec<Xmm>)> = Vec::new();
    let ret_gpr_dep_set: HashSet<Gpr> = ret_gpr_call_deps.iter().map(|&(g, _)| g).collect();
    let ret_xmm_dep_set: HashSet<Xmm> = ret_xmm_call_deps.iter().map(|&(x, _)| x).collect();

    for (b_idx, b) in func.blocks.iter().enumerate() {
        for (i_idx, inst) in b.insts.iter().enumerate() {
            match &inst.op {
                X86Op::CallDirect {
                    target_va,
                    in_gprs,
                    in_xmms,
                    ..
                } => {
                    // `Rsp` is always adjusted (`sub rsp, 8`) at every CallDirect.
                    if let Some(&(_, rsp_v)) = in_gprs.iter().find(|&&(g, _)| g == Gpr::Rsp) {
                        for eg in trace_entry_gprs(rsp_v, &defs, &call_in_gprs) {
                            local_need_gprs.insert(eg);
                        }
                    }
                    for &(g, v) in in_gprs {
                        let srcs = trace_entry_gprs(v, &defs, &call_in_gprs);
                        if !srcs.is_empty() {
                            if g == Gpr::Rsp || !is_same_gpr_passthrough(v, g, &defs, &call_in_gprs) {
                                call_gpr_non_passthrough_sources.push((*target_va, g, srcs.clone()));
                            }
                            call_gpr_sources.push((*target_va, g, srcs));
                        }
                    }
                    for &(x, v) in in_xmms {
                        let srcs = trace_entry_xmms(v, &defs, &call_in_xmms);
                        if !srcs.is_empty() {
                            if !is_same_xmm_passthrough(v, x, &defs, &call_in_xmms) {
                                call_xmm_non_passthrough_sources.push((*target_va, x, srcs.clone()));
                            }
                            call_xmm_sources.push((*target_va, x, srcs));
                        }
                    }
                    // Unknown #151: Any XMM omitted from `in_xmms` was untouched since caller entry;
                    // if the callee needs it, the caller must receive `EntryXmm(x)` to forward it.
                    for x in Xmm::ALL {
                        if !in_xmms.iter().any(|&(ix, _)| ix == x) {
                            call_xmm_sources.push((*target_va, x, vec![x]));
                        }
                    }
                }
                X86Op::CallExternal { target, deopt, in_xmms, .. } => {
                    // Checkpoint v50 (P1.1 Part 2A): Trace `target` and `live_gprs` normally,
                    // but do NOT pull untouched `EntryXmm(x)` passthroughs into `local_need_xmms`
                    // — those remain live in `%state` across `clobbers_state` `_v2fast` calls.
                    for eg in trace_entry_gprs(*target, &defs, &call_in_gprs) {
                        local_need_gprs.insert(eg);
                    }
                    for &(g, v) in &deopt.live_gprs {
                        if g == Gpr::Rsp || !is_same_gpr_passthrough(v, g, &defs, &call_in_gprs) {
                            for eg in trace_entry_gprs(v, &defs, &call_in_gprs) {
                                local_need_gprs.insert(eg);
                            }
                        }
                    }
                    for &(x, v) in in_xmms {
                        if !is_same_xmm_passthrough(v, x, &defs, &call_in_xmms) {
                            for ex in trace_entry_xmms(v, &defs, &call_in_xmms) {
                                local_need_xmms.insert(ex);
                            }
                        }
                    }
                }
                X86Op::Copy(..) | X86Op::CallResultGpr { .. } | X86Op::CallResultXmm { .. } => {}
                X86Op::Store { addr, val, .. }
                    if !has_mid_fn_deopt
                        && b_idx == prologue_bb_idx
                        && (gpr_save_insts.get(&i_idx).map_or(false, |g| {
                            !local_mod_gprs.contains(g) && !ret_gpr_dep_set.contains(g)
                        }) || xmm_save_insts.get(&i_idx).map_or(false, |x| {
                            !local_mod_xmms.contains(x) && !ret_xmm_dep_set.contains(x)
                        })) =>
                {
                    // Unknown #130: Pure prologue save of a provably restored callee-saved
                    // register in a deopt-free function: only trace the address (RSP), not `val`.
                    // Unknown #154: Record the skipped register so `build_v2_fast_callees`
                    // restores it into `need_gprs`/`need_xmms` if `clobbers_state` is true.
                    let _ = val;
                    if let Some(&g) = gpr_save_insts.get(&i_idx) {
                        prologue_saved_gprs.insert(g);
                    }
                    if let Some(&x) = xmm_save_insts.get(&i_idx) {
                        prologue_saved_xmms.insert(x);
                    }
                    if let Some(base) = addr.base {
                        for eg in trace_entry_gprs(base, &defs, &call_in_gprs) {
                            local_need_gprs.insert(eg);
                        }
                    }
                    if let Some((idx, _)) = addr.index {
                        for eg in trace_entry_gprs(idx, &defs, &call_in_gprs) {
                            local_need_gprs.insert(eg);
                        }
                    }
                }
                _ => {
                    for u in inst.used_values() {
                        for eg in trace_entry_gprs(u, &defs, &call_in_gprs) {
                            local_need_gprs.insert(eg);
                        }
                        for ex in trace_entry_xmms(u, &defs, &call_in_xmms) {
                            local_need_xmms.insert(ex);
                        }
                    }
                }
            }
        }
        match &b.term {
            Terminator::Ret {
                out_gprs, out_xmms, ..
            } => {
                // Only modified outputs pull in their entry sources. Record all
                // return-edge entry sources so the interprocedural fixpoint also
                // pulls them in if `mod_gprs`/`mod_xmms` later grows via callees
                // or `@__c86_ext_call` fallbacks (Checkpoint v51, Bug #1).
                for &(g, v) in out_gprs {
                    let srcs = trace_entry_gprs(v, &defs, &call_in_gprs);
                    if !srcs.is_empty() {
                        if local_mod_gprs.contains(&g) {
                            local_need_gprs.extend(srcs.iter().copied());
                        }
                        ret_out_gpr_sources.push((g, srcs));
                    }
                }
                for &(x, v) in out_xmms {
                    let srcs = trace_entry_xmms(v, &defs, &call_in_xmms);
                    if !srcs.is_empty() {
                        if local_mod_xmms.contains(&x) {
                            local_need_xmms.extend(srcs.iter().copied());
                        }
                        ret_out_xmm_sources.push((x, srcs));
                    }
                }
                for x in Xmm::ALL {
                    if !out_xmms.iter().any(|&(ix, _)| ix == x) {
                        if local_mod_xmms.contains(&x) {
                            local_need_xmms.insert(x);
                        }
                        ret_out_xmm_sources.push((x, vec![x]));
                    }
                }
            }
            Terminator::TailJump {
                target_rip,
                out_gprs,
                out_xmms,
            } => {
                if let Some(tva) = resolve_direct_tail_jump_target_defs(*target_rip, &defs) {
                    for &(g, v) in out_gprs {
                        let srcs = trace_entry_gprs(v, &defs, &call_in_gprs);
                        if !srcs.is_empty() {
                            if g == Gpr::Rsp || !is_same_gpr_passthrough(v, g, &defs, &call_in_gprs) {
                                call_gpr_non_passthrough_sources.push((tva, g, srcs.clone()));
                            }
                            call_gpr_sources.push((tva, g, srcs.clone()));
                            tail_out_gpr_sources.push((g, srcs.clone()));
                            if local_mod_gprs.contains(&g) {
                                local_need_gprs.extend(srcs);
                            }
                        }
                    }
                    for &(x, v) in out_xmms {
                        let srcs = trace_entry_xmms(v, &defs, &call_in_xmms);
                        if !srcs.is_empty() {
                            if !is_same_xmm_passthrough(v, x, &defs, &call_in_xmms) {
                                call_xmm_non_passthrough_sources.push((tva, x, srcs.clone()));
                            }
                            call_xmm_sources.push((tva, x, srcs.clone()));
                            tail_out_xmm_sources.push((x, srcs.clone()));
                            if local_mod_xmms.contains(&x) {
                                local_need_xmms.extend(srcs);
                            }
                        }
                    }
                    for x in Xmm::ALL {
                        if !out_xmms.iter().any(|&(ix, _)| ix == x) {
                            if local_mod_xmms.contains(&x) {
                                local_need_xmms.insert(x);
                            }
                            call_xmm_sources.push((tva, x, vec![x]));
                            tail_out_xmm_sources.push((x, vec![x]));
                        }
                    }
                }
            }
            other => {
                for u in other.used_values() {
                    for eg in trace_entry_gprs(u, &defs, &call_in_gprs) {
                        local_need_gprs.insert(eg);
                    }
                    for ex in trace_entry_xmms(u, &defs, &call_in_xmms) {
                        local_need_xmms.insert(ex);
                    }
                }
            }
        }
    }

    let (local_escape_gprs, call_escape_deps, ret_escape_deps) =
        compute_local_gpr_escapes(func, &defs, &call_target, &call_in_gprs, &saved_gpr_slots, prologue_bb_idx, &gpr_save_insts);
    let (guest_page_start, guest_page_end) = function_guest_page_span(func);
    let mut min_rip = func.entry_rip;
    let mut max_rip = func.entry_rip;
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.guest_rip != 0 {
                min_rip = min_rip.min(inst.guest_rip);
                max_rip = max_rip.max(inst.guest_rip);
            }
        }
    }
    let guest_bytes = max_rip.saturating_sub(min_rip).saturating_add(16).min(u32::MAX as u64) as u32;
    let (call_arg_aligns, lea_taken_vas, call_arg_private) = if aggressive_interproc {
        let local_align_map = align_provenance::analyze_with_params(func, &BTreeMap::new(), allocators);
        (
            align_provenance::extract_call_arg_aligns(func, &local_align_map),
            align_provenance::extract_lea_taken_vas(func),
            extract_call_arg_private(func),
        )
    } else {
        (Vec::new(), BTreeSet::new(), Vec::new())
    };
    Ok(FnSummary {
        sym,
        guest_page_start,
        guest_page_end,
        guest_bytes,
        local_needs_state,
        local_clobbers_state,
        has_deopt,
        local_mod_gprs,
        local_mod_xmms,
        local_need_gprs,
        local_need_xmms,
        prologue_saved_gprs,
        prologue_saved_xmms,
        direct_callees,
        tail_jump_callees,
        call_gpr_sources,
        call_xmm_sources,
        call_gpr_non_passthrough_sources,
        call_xmm_non_passthrough_sources,
        ret_out_gpr_sources,
        ret_out_xmm_sources,
        tail_out_gpr_sources,
        tail_out_xmm_sources,
        ret_gpr_call_deps,
        ret_xmm_call_deps,
        local_escape_gprs,
        call_escape_deps,
        ret_escape_deps,
        call_arg_aligns,
        lea_taken_vas,
        call_arg_private,
    })
}

/// Builds the intra-module `V2FastCallee` table via monotone interprocedural
/// fixpoint over all v2-lifted functions in the module.
pub fn build_v2_fast_callees(fns: &[(u64, &str, &X86Function)]) -> BTreeMap<u64, V2FastCallee> {
    let mut summaries: BTreeMap<u64, FnSummary> = BTreeMap::new();
    for &(va, sym, func) in fns {
        if let Some(s) = summarize_v2_fast_callee(func, sym) {
            summaries.insert(va, s);
        }
    }
    build_v2_fast_callees_from_summaries(summaries)
}

/// Builds the intra-module or cross-shard `V2FastCallee` table from pre-extracted
/// `FnSummary` records (used in streaming sharded mode with zero IR retention, Unknown #119).
pub fn build_v2_fast_callees_from_summaries(
    summaries: BTreeMap<u64, FnSummary>,
) -> BTreeMap<u64, V2FastCallee> {
    build_v2_fast_callees_from_summaries_with_roots(summaries, &BTreeSet::new())
}

/// Unknown #139: Bounded monotone interprocedural fixpoint for entry parameter alignment
/// across internal-only `_v2fast` callees.
///
/// Soundness invariants:
/// 1. Any function in `external_roots`, any address-taken function (`lea_taken_vas`),
///    and any function with 0 direct callers in `summaries` is pinned to `AlignInfo::UNKNOWN`.
/// 2. Every direct call site in `summaries` (including callers pruned from `active`)
///    is joined via `AlignInfo::join`; mixed aligned + unaligned callers safely degrade
///    to `AlignInfo::UNKNOWN`.
fn compute_interproc_param_aligns(
    summaries: &BTreeMap<u64, FnSummary>,
    active: &BTreeSet<u64>,
    need_gprs: &BTreeMap<u64, BTreeSet<Gpr>>,
    external_roots: &BTreeSet<u64>,
) -> BTreeMap<u64, BTreeMap<Gpr, AlignInfo>> {
    let mut pinned_unknown: BTreeSet<u64> = external_roots.clone();
    let mut incoming_edges: BTreeMap<(u64, Gpr), Vec<(u64, CallArgAlignEdge)>> = BTreeMap::new();
    let mut has_direct_caller: BTreeSet<u64> = BTreeSet::new();

    for (&caller_va, s) in summaries {
        for &va in &s.lea_taken_vas {
            pinned_unknown.insert(va);
        }
        for &tva in &s.direct_callees {
            has_direct_caller.insert(tva);
        }
        for &tva in &s.tail_jump_callees {
            pinned_unknown.insert(tva);
        }
        for &edge in &s.call_arg_aligns {
            incoming_edges
                .entry((edge.callee_va, edge.arg_gpr))
                .or_default()
                .push((caller_va, edge));
        }
    }

    for &va in active {
        if !has_direct_caller.contains(&va) {
            pinned_unknown.insert(va);
        }
    }

    // Optimistic bounded fixpoint (AlignInfo lattice height <= 5; 16 iterations suffices).
    let mut cur: BTreeMap<(u64, Gpr), AlignInfo> = BTreeMap::new();
    for _iter in 0..16 {
        let mut changed = false;
        for &va in active {
            if pinned_unknown.contains(&va) {
                continue;
            }
            for &g in &need_gprs[&va] {
                if g == Gpr::Rsp {
                    continue;
                }
                let Some(edges) = incoming_edges.get(&(va, g)) else {
                    continue;
                };
                if edges.is_empty() {
                    continue;
                }
                let mut acc: Option<AlignInfo> = None;
                for &(caller_va, edge) in edges {
                    let edge_align = match edge.from_caller_param {
                        Some((cg, rem)) => {
                            let caller_tracked = !pinned_unknown.contains(&caller_va)
                                && active.contains(&caller_va)
                                && need_gprs
                                    .get(&caller_va)
                                    .map_or(false, |ng| ng.contains(&cg));
                            if !caller_tracked {
                                Some(AlignInfo::UNKNOWN)
                            } else {
                                cur.get(&(caller_va, cg))
                                    .map(|ca| ca.add(AlignInfo { align: 16, rem }))
                            }
                        }
                        None => Some(edge.local_align),
                    };
                    if let Some(ea) = edge_align {
                        acc = Some(match acc {
                            None => ea,
                            Some(prev) => prev.join(ea),
                        });
                    }
                }
                if let Some(new_a) = acc {
                    if cur.get(&(va, g)).copied() != Some(new_a) {
                        cur.insert((va, g), new_a);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut result: BTreeMap<u64, BTreeMap<Gpr, AlignInfo>> = BTreeMap::new();
    for ((va, g), a) in cur {
        if a.align > 1 {
            result.entry(va).or_default().insert(g, a);
        }
    }
    result
}

/// Builds the intra-module or cross-shard `V2FastCallee` table from pre-extracted
/// `FnSummary` records with explicit external ABI roots (Unknown #119 + Unknown #139).
pub fn build_v2_fast_callees_from_summaries_with_roots(
    summaries: BTreeMap<u64, FnSummary>,
    external_roots: &BTreeSet<u64>,
) -> BTreeMap<u64, V2FastCallee> {
    build_v2_fast_callees_from_summaries_full(summaries, external_roots, &BTreeSet::new())
}

/// Phase C2 (Tier 3A): Extract per-call-site argument provenance (`LocalStack`, `CallerParam(g)`,
/// or `None`) for all `CallDirect` instructions in `func`.
fn extract_call_arg_private(func: &X86Function) -> Vec<CallArgPrivateEdge> {
    // Fast path: leaf functions with zero direct calls emit zero call-arg edges.
    let mut has_direct_call = false;
    let mut max_vid: usize = 0;
    for b in &func.blocks {
        for p in &b.phis {
            max_vid = max_vid.max(p.dst.0 as usize);
        }
        for inst in &b.insts {
            if let Some(d) = inst.dst {
                max_vid = max_vid.max(d.0 as usize);
            }
            if matches!(inst.op, X86Op::CallDirect { .. }) {
                has_direct_call = true;
            }
        }
    }
    if !has_direct_call {
        return Vec::new();
    }

    // Flat Vec lattice indexed by ValueId.0:
    //   0 = Unknown / Top (default for all non-pointer-derived values)
    //   1 = LocalStack
    //   2..=17 = CallerParam(Gpr::ALL[code - 2])
    //   255 = Poisoned / Top (explicitly joined to unknown)
    const LAT_UNKNOWN: u8 = 0;
    const LAT_LOCAL_STACK: u8 = 1;
    const LAT_TOP: u8 = 255;
    #[inline]
    fn decode_lat(code: u8) -> Option<PrivateArgSource> {
        match code {
            LAT_LOCAL_STACK => Some(PrivateArgSource::LocalStack),
            2..=17 => Some(PrivateArgSource::CallerParam(Gpr::ALL[(code - 2) as usize])),
            _ => None,
        }
    }
    #[inline]
    fn get_known(lat: &[u8], v: ValueId) -> u8 {
        let c = lat.get(v.0 as usize).copied().unwrap_or(LAT_UNKNOWN);
        if c == LAT_TOP { LAT_UNKNOWN } else { c }
    }

    let mut lat = vec![LAT_UNKNOWN; max_vid + 1];
    for b in &func.blocks {
        for inst in &b.insts {
            if let Some(d) = inst.dst {
                match &inst.op {
                    X86Op::EntryGpr(Gpr::Rsp) => lat[d.0 as usize] = LAT_LOCAL_STACK,
                    X86Op::EntryGpr(g) => lat[d.0 as usize] = 2 + (*g as u8),
                    _ => {}
                }
            }
        }
    }

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 16 {
        changed = false;
        iters += 1;
        for b in &func.blocks {
            for p in &b.phis {
                let d_idx = p.dst.0 as usize;
                if lat[d_idx] == LAT_TOP {
                    continue;
                }
                let mut acc: u8 = 0;
                let mut first = true;
                for &(_, iv) in &p.incoming {
                    let s = get_known(&lat, iv);
                    if s == LAT_UNKNOWN {
                        acc = LAT_TOP;
                        break;
                    }
                    if first {
                        acc = s;
                        first = false;
                    } else if acc != s {
                        acc = LAT_TOP;
                        break;
                    }
                }
                let next = if first { LAT_TOP } else { acc };
                if lat[d_idx] != next {
                    lat[d_idx] = next;
                    changed = true;
                }
            }
            for inst in &b.insts {
                let Some(d) = inst.dst else { continue };
                let d_idx = d.0 as usize;
                let next = match &inst.op {
                    X86Op::EntryGpr(_) => continue,
                    X86Op::Copy(_, s) => get_known(&lat, *s),
                    X86Op::Lea(addr) => match (addr.base, addr.index) {
                        (Some(base), None) => get_known(&lat, base),
                        (Some(base), Some((idx, _))) => {
                            let bs = get_known(&lat, base);
                            let is = get_known(&lat, idx);
                            if bs != LAT_UNKNOWN && is == LAT_UNKNOWN { bs } else { LAT_UNKNOWN }
                        }
                        _ => LAT_UNKNOWN,
                    },
                    X86Op::Alu { kind: AluKind::Add, width: Width::W64, lhs, rhs, .. } => {
                        let ls = get_known(&lat, *lhs);
                        let rs = rhs.map_or(LAT_UNKNOWN, |r| get_known(&lat, r));
                        match (ls, rs) {
                            (s, LAT_UNKNOWN) | (LAT_UNKNOWN, s) => s,
                            _ => LAT_UNKNOWN,
                        }
                    }
                    X86Op::Alu { kind: AluKind::Sub, width: Width::W64, lhs, rhs, .. } => {
                        let ls = get_known(&lat, *lhs);
                        let rs = rhs.map_or(LAT_UNKNOWN, |r| get_known(&lat, r));
                        if ls != LAT_UNKNOWN && rs == LAT_UNKNOWN { ls } else { LAT_UNKNOWN }
                    }
                    _ => continue,
                };
                if lat[d_idx] != next {
                    lat[d_idx] = next;
                    changed = true;
                }
            }
        }
    }

    let mut edges = Vec::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let X86Op::CallDirect { target_va, in_gprs, .. } = &inst.op {
                for &(g, v) in in_gprs {
                    if g == Gpr::Rsp {
                        continue;
                    }
                    edges.push(CallArgPrivateEdge {
                        callee_va: *target_va,
                        arg_gpr: g,
                        source: decode_lat(get_known(&lat, v)),
                    });
                }
            }
        }
    }
    edges
}

/// Phase C2 (Tier 3A): Computes whole-program interprocedural thread-private parameter
/// bitmasks (`1u16 << (gpr as u8)`) across all summarized internal-only functions.
///
/// Soundness invariants:
/// 1. Any function in `external_roots`, any address-taken function (`lea_taken_vas`),
///    and any function with 0 direct callers in `summaries` is pinned to `0` (non-private).
/// 2. A parameter `g` of callee `va` can only be thread-private if `g` ALSO does not escape
///    inside `va` (`no_escape_gprs[va]` bit `g == 1`).
/// 3. Every incoming direct call edge `(caller_va, edge)` for `(va, g)` must pass either:
///    - `LocalStack` from a caller whose own stack frame does not escape (`no_escape_gprs[caller]` bit `Rsp == 1`), or
///    - `CallerParam(cg)` where `cg` is itself proven thread-private in `caller_va`.
pub fn compute_whole_program_param_private_masks(
    summaries: &BTreeMap<u64, FnSummary>,
    no_escape_gprs: &BTreeMap<u64, u16>,
    external_roots: &BTreeSet<u64>,
) -> BTreeMap<u64, u16> {
    let mut pinned_non_private: HashSet<u64> = external_roots.iter().copied().collect();
    let mut has_direct_caller: HashSet<u64> = HashSet::with_capacity(summaries.len());
    let mut incoming_edges: HashMap<(u64, Gpr), Vec<(u64, Option<PrivateArgSource>)>> =
        HashMap::new();

    for (&caller_va, s) in summaries {
        for &va in &s.lea_taken_vas {
            pinned_non_private.insert(va);
        }
        for &tva in &s.direct_callees {
            has_direct_caller.insert(tva);
        }
        for &tva in &s.tail_jump_callees {
            pinned_non_private.insert(tva);
        }
        for &edge in &s.call_arg_private {
            incoming_edges
                .entry((edge.callee_va, edge.arg_gpr))
                .or_default()
                .push((caller_va, edge.source));
        }
    }

    let rsp_bit = 1u16 << (Gpr::Rsp as u8);
    let mut priv_mask: HashMap<u64, u16> = HashMap::with_capacity(summaries.len());
    let mut active_vas: Vec<u64> = Vec::new();
    for &va in summaries.keys() {
        if pinned_non_private.contains(&va) || !has_direct_caller.contains(&va) {
            continue;
        }
        let mut init = no_escape_gprs.get(&va).copied().unwrap_or(0) & !rsp_bit;
        if init == 0 {
            continue;
        }
        // Only keep bits that actually have at least one incoming call edge.
        for g_idx in 0u8..16 {
            let bit = 1u16 << g_idx;
            if (init & bit) != 0 {
                let g = Gpr::ALL[g_idx as usize];
                if !incoming_edges.get(&(va, g)).map_or(false, |v| !v.is_empty()) {
                    init &= !bit;
                }
            }
        }
        if init != 0 {
            priv_mask.insert(va, init);
            active_vas.push(va);
        }
    }

    // Greatest fixpoint (monotone shrinking): clear any bit whose incoming edges are not all private.
    for _iter in 0..32 {
        let mut changed = false;
        active_vas.retain(|&va| {
            let cur = priv_mask.get(&va).copied().unwrap_or(0);
            if cur == 0 {
                return false;
            }
            let mut next = cur;
            for g_idx in 0u8..16 {
                let bit = 1u16 << g_idx;
                if (cur & bit) == 0 {
                    continue;
                }
                let g = Gpr::ALL[g_idx as usize];
                let Some(edges) = incoming_edges.get(&(va, g)) else {
                    next &= !bit;
                    continue;
                };
                let all_private = edges.iter().all(|&(caller_va, opt_src)| match opt_src {
                    Some(PrivateArgSource::LocalStack) => {
                        (no_escape_gprs.get(&caller_va).copied().unwrap_or(0) & rsp_bit) != 0
                    }
                    Some(PrivateArgSource::CallerParam(cg)) => {
                        (priv_mask.get(&caller_va).copied().unwrap_or(0)
                            & (1u16 << (cg as u8)))
                            != 0
                    }
                    None => false,
                });
                if !all_private {
                    next &= !bit;
                }
            }
            if next != cur {
                if next == 0 {
                    priv_mask.remove(&va);
                } else {
                    priv_mask.insert(va, next);
                }
                changed = true;
            }
            next != 0
        });
        if !changed {
            break;
        }
    }

    priv_mask.into_iter().filter(|&(_, m)| m != 0).collect()
}

/// Unknown #153: Computes sound whole-program `no_escape_gprs` bitmasks across ALL
/// summarized functions (including `GuestContext` callees pruned from `V2FastCallee`
/// for exceeding the 7-GPR `fastcc` budget, such as `ZSTD_execSequenceEnd` `0x0ab560`).
///
/// Decoupling escape analysis from `fastcc` register-budget pruning prevents large
/// non-escaping callees from poisoning their callers' private stack frames with strict
/// `dmb ish` barriers on every local stack slot.
#[inline]
fn gpr_bit(g: Gpr) -> u16 {
    1u16 << (g as u8)
}

#[inline]
fn xmm_bit(x: Xmm) -> u16 {
    1u16 << x.0
}

#[inline]
fn gpr_set_mask(set: &BTreeSet<Gpr>) -> u16 {
    let mut m = 0u16;
    for &g in set {
        m |= gpr_bit(g);
    }
    m
}

#[inline]
fn xmm_set_mask(set: &BTreeSet<Xmm>) -> u16 {
    let mut m = 0u16;
    for &x in set {
        m |= xmm_bit(x);
    }
    m
}

#[inline]
fn gpr_slice_mask(slice: &[Gpr]) -> u16 {
    let mut m = 0u16;
    for &g in slice {
        m |= gpr_bit(g);
    }
    m
}

#[inline]
fn xmm_slice_mask(slice: &[Xmm]) -> u16 {
    let mut m = 0u16;
    for &x in slice {
        m |= xmm_bit(x);
    }
    m
}

fn mask_to_gpr_vec(mask: u16) -> Vec<Gpr> {
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    for g in Gpr::ALL {
        if (mask & gpr_bit(g)) != 0 {
            out.push(g);
        }
    }
    out
}

fn mask_to_xmm_vec(mask: u16) -> Vec<Xmm> {
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    for x in Xmm::ALL {
        if (mask & xmm_bit(x)) != 0 {
            out.push(x);
        }
    }
    out
}

fn mask_to_gpr_set(mask: u16) -> BTreeSet<Gpr> {
    let mut out = BTreeSet::new();
    for g in Gpr::ALL {
        if (mask & gpr_bit(g)) != 0 {
            out.insert(g);
        }
    }
    out
}

pub fn compute_whole_program_no_escape_gprs(
    summaries: &BTreeMap<u64, FnSummary>,
    inline_memop_targets: &BTreeSet<u64>,
) -> BTreeMap<u64, u16> {
    // Checkpoint v60 (Unknown #189): Dense-index u16-bitmask fixpoint replaces
    // BTreeMap<u64, BTreeSet<Gpr>> heap churn across 50k+ function binaries (KittyToy).
    let n = summaries.len();
    let mut vas: Vec<u64> = Vec::with_capacity(n);
    let mut va_to_idx: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::with_capacity(n);
    let mut sum_refs: Vec<&FnSummary> = Vec::with_capacity(n);
    for (&va, s) in summaries {
        let idx = vas.len();
        vas.push(va);
        va_to_idx.insert(va, idx);
        sum_refs.push(s);
    }

    let mut mod_gprs: Vec<u16> = vec![0; n];
    let mut need_gprs: Vec<u16> = vec![0; n];
    let mut escape_gprs: Vec<u16> = vec![0; n];

    let mut ret_gpr_deps: Vec<Vec<(usize, u16)>> = Vec::with_capacity(n);
    let mut call_gpr_deps: Vec<Vec<(usize, u16, u16)>> = Vec::with_capacity(n);
    let mut call_esc_deps: Vec<Vec<(usize, u16, u16)>> = Vec::with_capacity(n);
    let mut ret_esc_deps: Vec<Vec<(usize, u16, u16, u16)>> = Vec::with_capacity(n);

    for (i, s) in sum_refs.iter().enumerate() {
        let mut mg = gpr_set_mask(&s.local_mod_gprs);
        let mut ng = gpr_set_mask(&s.local_need_gprs);
        let mut eg = s.local_escape_gprs;

        for &tva in &s.direct_callees {
            if !va_to_idx.contains_key(&tva) {
                if inline_memop_targets.contains(&tva) {
                    for &(g, dep_va) in &s.ret_gpr_call_deps {
                        if dep_va == tva && g == Gpr::Rax {
                            mg |= gpr_bit(g);
                        }
                    }
                    for &(dep_va, cg, ref src_gprs) in &s.call_gpr_sources {
                        if dep_va == tva && matches!(cg, Gpr::Rcx | Gpr::Rdx | Gpr::R8) {
                            ng |= gpr_slice_mask(src_gprs);
                        }
                    }
                    for &(dep_va, out_g, opt_arg_g, caller_mask) in &s.ret_escape_deps {
                        if dep_va == tva
                            && out_g == Gpr::Rax
                            && opt_arg_g.map_or(true, |ag| ag == Gpr::Rcx)
                        {
                            eg |= caller_mask;
                        }
                    }
                } else {
                    for &(g, dep_va) in &s.ret_gpr_call_deps {
                        if dep_va == tva {
                            mg |= gpr_bit(g);
                        }
                    }
                    for &(dep_va, _, ref src_gprs) in &s.call_gpr_sources {
                        if dep_va == tva {
                            ng |= gpr_slice_mask(src_gprs);
                        }
                    }
                    for &(dep_va, _, caller_mask) in &s.call_escape_deps {
                        if dep_va == tva {
                            eg |= caller_mask;
                        }
                    }
                    for &(dep_va, _, _, caller_mask) in &s.ret_escape_deps {
                        if dep_va == tva {
                            eg |= caller_mask;
                        }
                    }
                }
            }
        }
        mod_gprs[i] = mg;
        need_gprs[i] = ng;
        escape_gprs[i] = eg;

        let mut rg = Vec::new();
        for &(g, tva) in &s.ret_gpr_call_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                rg.push((ti, gpr_bit(g)));
            }
        }
        ret_gpr_deps.push(rg);

        let mut cg_v = Vec::new();
        for (tva, cg, src_gprs) in &s.call_gpr_sources {
            if let Some(&ti) = va_to_idx.get(tva) {
                let sm = gpr_slice_mask(src_gprs);
                if sm != 0 {
                    cg_v.push((ti, gpr_bit(*cg), sm));
                }
            }
        }
        call_gpr_deps.push(cg_v);

        let mut ce_v = Vec::new();
        for &(tva, cg, caller_mask) in &s.call_escape_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                if caller_mask != 0 {
                    ce_v.push((ti, gpr_bit(cg), caller_mask));
                }
            }
        }
        call_esc_deps.push(ce_v);

        let mut re_v = Vec::new();
        for &(tva, out_g, opt_arg_g, caller_mask) in &s.ret_escape_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                if caller_mask != 0 {
                    let arg_bit = opt_arg_g.map_or(0u16, gpr_bit);
                    re_v.push((ti, gpr_bit(out_g), arg_bit, caller_mask));
                }
            }
        }
        ret_esc_deps.push(re_v);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            let mut mg = mod_gprs[i];
            for &(ti, gbit) in &ret_gpr_deps[i] {
                if (mod_gprs[ti] & gbit) != 0 {
                    mg |= gbit;
                }
            }
            if mg != mod_gprs[i] {
                mod_gprs[i] = mg;
                changed = true;
            }

            let mut ng = need_gprs[i];
            for &(ti, cg_bit, src_mask) in &call_gpr_deps[i] {
                if (need_gprs[ti] & cg_bit) != 0 {
                    ng |= src_mask;
                }
            }
            if ng != need_gprs[i] {
                need_gprs[i] = ng;
                changed = true;
            }

            let mut eg = escape_gprs[i];
            for &(ti, cg_bit, caller_mask) in &call_esc_deps[i] {
                if (escape_gprs[ti] & cg_bit) != 0 {
                    eg |= caller_mask;
                }
            }
            for &(ti, out_bit, arg_bit, caller_mask) in &ret_esc_deps[i] {
                if (mod_gprs[ti] & out_bit) != 0
                    && (arg_bit == 0 || (need_gprs[ti] & arg_bit) != 0)
                {
                    eg |= caller_mask;
                }
            }
            if eg != escape_gprs[i] {
                escape_gprs[i] = eg;
                changed = true;
            }
        }
    }

    let mut result: BTreeMap<u64, u16> = BTreeMap::new();
    for i in 0..n {
        let no_esc = !escape_gprs[i];
        if no_esc != 0 {
            result.insert(vas[i], no_esc);
        }
    }
    for &va in inline_memop_targets {
        result.insert(va, u16::MAX);
    }
    result
}

/// Builds the intra-module or cross-shard `V2FastCallee` table from pre-extracted
/// `FnSummary` records with explicit external ABI roots (Unknown #119/#139) and
/// freestanding inline-memop targets (`memcpy`/`memset`/`memmove`, Unknown #144/#153).
///
/// Inline-memop targets are lowered to `@__c86_inline_{memcpy,memset,memmove}` without
/// touching `%state` and NEVER escape pointer arguments to other threads, so callers
/// (e.g. `ZSTD_safecopy` -> `ZSTD_execSequenceEnd` -> `ZSTD_decompressSequences_*`)
/// retain `no_escape` stack provenance and avoid inner-loop `dmb ish` storms.
pub fn build_v2_fast_callees_from_summaries_full(
    summaries: BTreeMap<u64, FnSummary>,
    external_roots: &BTreeSet<u64>,
    inline_memop_targets: &BTreeSet<u64>,
) -> BTreeMap<u64, V2FastCallee> {
    build_v2_fast_callees_with_stats(summaries, external_roots, inline_memop_targets, true).0
}

/// Checkpoint v55: Feature-ablation and binary-search bisect configuration for `_v2fast`
/// callee selection (`--v2-no-clobbers-state-fast`, `--v2-no-tailjump-fast`, `--v2-fast-limit=N`).
#[derive(Debug, Clone, Copy)]
pub struct V2FastAbiConfig {
    pub allow_clobbers_state: bool,
    pub allow_tail_jump: bool,
    pub max_active_callees: Option<usize>,
}

impl Default for V2FastAbiConfig {
    fn default() -> Self {
        Self {
            allow_clobbers_state: true,
            allow_tail_jump: true,
            max_active_callees: None,
        }
    }
}

/// Checkpoint v49 (Unknown #164 + P0.2 + P2.3): Builds the `_v2fast` callee map while
/// recording exact rejection reasons and unconditionally excluding `has_deopt` callees.
pub fn build_v2_fast_callees_with_stats(
    summaries: BTreeMap<u64, FnSummary>,
    external_roots: &BTreeSet<u64>,
    inline_memop_targets: &BTreeSet<u64>,
    compute_param_aligns: bool,
) -> (BTreeMap<u64, V2FastCallee>, V2FastStats) {
    build_v2_fast_callees_with_config(
        summaries,
        external_roots,
        inline_memop_targets,
        compute_param_aligns,
        V2FastAbiConfig::default(),
    )
}

/// Checkpoint v55: Configurable `_v2fast` callee selection supporting ablation and VA-prefix bisection.
pub fn build_v2_fast_callees_with_config(
    summaries: BTreeMap<u64, FnSummary>,
    external_roots: &BTreeSet<u64>,
    inline_memop_targets: &BTreeSet<u64>,
    compute_param_aligns: bool,
    abi_cfg: V2FastAbiConfig,
) -> (BTreeMap<u64, V2FastCallee>, V2FastStats) {
    // Checkpoint v60 (Unknown #189): Dense-index u16-bitmask fixpoint replaces nested
    // BTreeMap<u64, BTreeSet<Gpr/Xmm>> rebuilds across 50k+ function binaries (KittyToy).
    let mut stats = V2FastStats::default();
    let n = summaries.len();
    let mut vas: Vec<u64> = Vec::with_capacity(n);
    let mut va_to_idx: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::with_capacity(n);
    let mut sum_refs: Vec<&FnSummary> = Vec::with_capacity(n);
    let mut is_active: Vec<bool> = vec![false; n];
    for (&va, s) in &summaries {
        let idx = vas.len();
        vas.push(va);
        va_to_idx.insert(va, idx);
        sum_refs.push(s);
        if s.has_deopt {
            stats.record_reject(V2FastRejectReason::HasDeopt);
        } else if !abi_cfg.allow_tail_jump && !s.tail_jump_callees.is_empty() {
            stats.record_reject(V2FastRejectReason::HasTailJump);
        } else {
            is_active[idx] = true;
        }
    }

    struct DenseFnData {
        local_ns: bool,
        local_cs: bool,
        local_mg: u16,
        local_mx: u16,
        local_ng: u16,
        local_nx: u16,
        local_eg: u16,
        prologue_g: u16,
        prologue_x: u16,
        ext_ns: bool,
        ext_cs: bool,
        ext_mg: u16,
        ext_mx: u16,
        ext_ng: u16,
        ext_nx: u16,
        ext_eg: u16,
        direct_callees: Vec<(usize, bool, bool, u16, u16, u16, u16, u16)>,
        tail_callees: Vec<(Option<usize>, bool)>,
        ret_gpr_deps: Vec<(usize, u16)>,
        ret_xmm_deps: Vec<(usize, u16)>,
        call_gpr_deps: Vec<(usize, u16, u16)>,
        call_gpr_non_pt: Vec<(usize, bool, u16)>,
        call_xmm_deps: Vec<(usize, u16, u16)>,
        call_xmm_non_pt: Vec<(usize, bool, u16)>,
        ret_out_gpr: Vec<(u16, u16)>,
        tail_out_gpr: Vec<(u16, u16)>,
        ret_out_xmm: Vec<(u16, u16)>,
        tail_out_xmm: Vec<(u16, u16)>,
        call_esc_deps: Vec<(usize, u16, u16)>,
        ret_esc_deps: Vec<(usize, u16, u16, u16)>,
    }

    let mut dense: Vec<DenseFnData> = Vec::with_capacity(n);
    for i in 0..n {
        let s = sum_refs[i];
        let mut ext_ns = false;
        let mut ext_cs = false;
        let mut ext_mg = 0u16;
        let mut ext_mx = 0u16;
        let mut ext_ng = 0u16;
        let mut ext_nx = 0u16;
        let mut ext_eg = 0u16;
        let mut direct_callees = Vec::new();

        for &tva in &s.direct_callees {
            let is_memop = inline_memop_targets.contains(&tva);
            let mut fb_mg = 0u16;
            let mut fb_mx = 0u16;
            let mut fb_ng = 0u16;
            let mut fb_nx = 0u16;
            let mut fb_eg = 0u16;
            if is_memop {
                for (dep_va, g, srcs) in &s.call_gpr_sources {
                    if *dep_va == tva && matches!(g, Gpr::Rcx | Gpr::Rdx | Gpr::R8) {
                        fb_ng |= gpr_slice_mask(srcs);
                    }
                }
                for &(g, dep_va) in &s.ret_gpr_call_deps {
                    if dep_va == tva && g == Gpr::Rax {
                        fb_mg |= gpr_bit(g);
                    }
                }
                for &(dep_va, out_g, opt_arg_g, caller_mask) in &s.ret_escape_deps {
                    if dep_va == tva
                        && out_g == Gpr::Rax
                        && opt_arg_g.map_or(true, |ag| ag == Gpr::Rcx)
                    {
                        fb_eg |= caller_mask;
                    }
                }
            } else {
                for (dep_va, _, srcs) in &s.call_gpr_non_passthrough_sources {
                    if *dep_va == tva {
                        fb_ng |= gpr_slice_mask(srcs);
                    }
                }
                for (dep_va, _, srcs) in &s.call_xmm_non_passthrough_sources {
                    if *dep_va == tva {
                        fb_nx |= xmm_slice_mask(srcs);
                    }
                }
                for &(g, dep_va) in &s.ret_gpr_call_deps {
                    if dep_va == tva {
                        fb_mg |= gpr_bit(g);
                    }
                }
                for &(x, dep_va) in &s.ret_xmm_call_deps {
                    if dep_va == tva {
                        fb_mx |= xmm_bit(x);
                    }
                }
                for &(dep_va, _, caller_mask) in &s.call_escape_deps {
                    if dep_va == tva {
                        fb_eg |= caller_mask;
                    }
                }
                for &(dep_va, _, _, caller_mask) in &s.ret_escape_deps {
                    if dep_va == tva {
                        fb_eg |= caller_mask;
                    }
                }
            }

            if let Some(&ti) = va_to_idx.get(&tva) {
                let ts = sum_refs[ti];
                let cross_page = !is_same_guest_page_span(
                    (s.guest_page_start, s.guest_page_end),
                    (ts.guest_page_start, ts.guest_page_end),
                );
                direct_callees.push((ti, is_memop, cross_page, fb_mg, fb_mx, fb_ng, fb_nx, fb_eg));
            } else {
                if !is_memop {
                    ext_ns = true;
                    ext_cs = true;
                }
                ext_mg |= fb_mg;
                ext_mx |= fb_mx;
                ext_ng |= fb_ng;
                ext_nx |= fb_nx;
                ext_eg |= fb_eg;
            }
        }

        let mut tail_callees = Vec::with_capacity(s.tail_jump_callees.len());
        for &tva in &s.tail_jump_callees {
            if let Some(&ti) = va_to_idx.get(&tva) {
                let ts = sum_refs[ti];
                let same_page = is_same_guest_page_span(
                    (s.guest_page_start, s.guest_page_end),
                    (ts.guest_page_start, ts.guest_page_end),
                );
                tail_callees.push((Some(ti), same_page));
            } else {
                tail_callees.push((None, false));
            }
        }

        let mut ret_gpr_deps = Vec::new();
        for &(g, tva) in &s.ret_gpr_call_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                ret_gpr_deps.push((ti, gpr_bit(g)));
            }
        }
        let mut ret_xmm_deps = Vec::new();
        for &(x, tva) in &s.ret_xmm_call_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                ret_xmm_deps.push((ti, xmm_bit(x)));
            }
        }
        let mut call_gpr_deps = Vec::new();
        for (tva, g, srcs) in &s.call_gpr_sources {
            if let Some(&ti) = va_to_idx.get(tva) {
                let sm = gpr_slice_mask(srcs);
                if sm != 0 {
                    call_gpr_deps.push((ti, gpr_bit(*g), sm));
                }
            }
        }
        let mut call_gpr_non_pt = Vec::new();
        for (tva, _, srcs) in &s.call_gpr_non_passthrough_sources {
            if let Some(&ti) = va_to_idx.get(tva) {
                let sm = gpr_slice_mask(srcs);
                if sm != 0 {
                    let ts = sum_refs[ti];
                    let cross_page = !is_same_guest_page_span(
                        (s.guest_page_start, s.guest_page_end),
                        (ts.guest_page_start, ts.guest_page_end),
                    );
                    call_gpr_non_pt.push((ti, cross_page, sm));
                }
            }
        }
        let mut call_xmm_deps = Vec::new();
        for (tva, x, srcs) in &s.call_xmm_sources {
            if let Some(&ti) = va_to_idx.get(tva) {
                let sm = xmm_slice_mask(srcs);
                if sm != 0 {
                    call_xmm_deps.push((ti, xmm_bit(*x), sm));
                }
            }
        }
        let mut call_xmm_non_pt = Vec::new();
        for (tva, _, srcs) in &s.call_xmm_non_passthrough_sources {
            if let Some(&ti) = va_to_idx.get(tva) {
                let sm = xmm_slice_mask(srcs);
                if sm != 0 {
                    let ts = sum_refs[ti];
                    let cross_page = !is_same_guest_page_span(
                        (s.guest_page_start, s.guest_page_end),
                        (ts.guest_page_start, ts.guest_page_end),
                    );
                    call_xmm_non_pt.push((ti, cross_page, sm));
                }
            }
        }
        let ret_out_gpr: Vec<(u16, u16)> = s
            .ret_out_gpr_sources
            .iter()
            .filter_map(|(g, srcs)| {
                let sm = gpr_slice_mask(srcs);
                if sm != 0 { Some((gpr_bit(*g), sm)) } else { None }
            })
            .collect();
        let tail_out_gpr: Vec<(u16, u16)> = s
            .tail_out_gpr_sources
            .iter()
            .filter_map(|(g, srcs)| {
                let sm = gpr_slice_mask(srcs);
                if sm != 0 { Some((gpr_bit(*g), sm)) } else { None }
            })
            .collect();
        let ret_out_xmm: Vec<(u16, u16)> = s
            .ret_out_xmm_sources
            .iter()
            .filter_map(|(x, srcs)| {
                let sm = xmm_slice_mask(srcs);
                if sm != 0 { Some((xmm_bit(*x), sm)) } else { None }
            })
            .collect();
        let tail_out_xmm: Vec<(u16, u16)> = s
            .tail_out_xmm_sources
            .iter()
            .filter_map(|(x, srcs)| {
                let sm = xmm_slice_mask(srcs);
                if sm != 0 { Some((xmm_bit(*x), sm)) } else { None }
            })
            .collect();
        let mut call_esc_deps = Vec::new();
        for &(tva, cg, caller_mask) in &s.call_escape_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                if caller_mask != 0 {
                    call_esc_deps.push((ti, gpr_bit(cg), caller_mask));
                }
            }
        }
        let mut ret_esc_deps = Vec::new();
        for &(tva, out_g, opt_arg_g, caller_mask) in &s.ret_escape_deps {
            if let Some(&ti) = va_to_idx.get(&tva) {
                if caller_mask != 0 {
                    ret_esc_deps.push((ti, gpr_bit(out_g), opt_arg_g.map_or(0u16, gpr_bit), caller_mask));
                }
            }
        }

        dense.push(DenseFnData {
            local_ns: s.local_needs_state,
            local_cs: s.local_clobbers_state,
            local_mg: gpr_set_mask(&s.local_mod_gprs),
            local_mx: xmm_set_mask(&s.local_mod_xmms),
            local_ng: gpr_set_mask(&s.local_need_gprs),
            local_nx: xmm_set_mask(&s.local_need_xmms),
            local_eg: s.local_escape_gprs,
            prologue_g: gpr_set_mask(&s.prologue_saved_gprs),
            prologue_x: xmm_set_mask(&s.prologue_saved_xmms),
            ext_ns,
            ext_cs,
            ext_mg,
            ext_mx,
            ext_ng,
            ext_nx,
            ext_eg,
            direct_callees,
            tail_callees,
            ret_gpr_deps,
            ret_xmm_deps,
            call_gpr_deps,
            call_gpr_non_pt,
            call_xmm_deps,
            call_xmm_non_pt,
            ret_out_gpr,
            tail_out_gpr,
            ret_out_xmm,
            tail_out_xmm,
            call_esc_deps,
            ret_esc_deps,
        });
    }

    let mut needs_state: Vec<bool> = vec![false; n];
    let mut clobbers_state: Vec<bool> = vec![false; n];
    let mut mod_gprs: Vec<u16> = vec![0; n];
    let mut mod_xmms: Vec<u16> = vec![0; n];
    let mut need_gprs: Vec<u16> = vec![0; n];
    let mut need_xmms: Vec<u16> = vec![0; n];
    let mut escape_gprs: Vec<u16> = vec![0; n];
    let mut active_list: Vec<usize> = Vec::with_capacity(n);

    loop {
        loop {
            let mut pruned_any = false;
            for i in 0..n {
                if !is_active[i] {
                    continue;
                }
                if dense[i]
                    .tail_callees
                    .iter()
                    .any(|&(opt_ti, same_page)| !same_page || opt_ti.map_or(true, |ti| !is_active[ti]))
                {
                    is_active[i] = false;
                    stats.record_reject(V2FastRejectReason::HasTailJump);
                    pruned_any = true;
                }
            }
            if !pruned_any {
                break;
            }
        }

        active_list.clear();
        for i in 0..n {
            if !is_active[i] {
                continue;
            }
            active_list.push(i);
            let d = &dense[i];
            let mut ns = d.local_ns || d.ext_ns;
            let mut cs = d.local_cs || d.ext_cs;
            let mut mg = d.local_mg | d.ext_mg;
            let mut mx = d.local_mx | d.ext_mx;
            let mut ng = d.local_ng | d.ext_ng;
            let mut nx = d.local_nx | d.ext_nx;
            let mut eg = d.local_eg | d.ext_eg;
            for &(ti, is_memop, _cross_page, fb_mg, fb_mx, fb_ng, fb_nx, fb_eg) in &d.direct_callees {
                if !is_active[ti] {
                    if !is_memop {
                        ns = true;
                        cs = true;
                    }
                    mg |= fb_mg;
                    mx |= fb_mx;
                    ng |= fb_ng;
                    nx |= fb_nx;
                    eg |= fb_eg;
                }
            }
            if cs {
                ng |= d.prologue_g;
                nx |= d.prologue_x;
            }
            needs_state[i] = ns;
            clobbers_state[i] = cs;
            mod_gprs[i] = mg;
            mod_xmms[i] = mx;
            need_gprs[i] = ng;
            need_xmms[i] = nx;
            escape_gprs[i] = eg;
        }

        let mut changed = true;
        while changed {
            changed = false;
            for &i in &active_list {
                let d = &dense[i];
                let mut ns = needs_state[i];
                let mut cs = clobbers_state[i];
                for &(ti, _is_memop, cross_page, ..) in &d.direct_callees {
                    if is_active[ti] {
                        ns |= needs_state[ti] | cross_page;
                        cs |= clobbers_state[ti] | cross_page;
                    }
                }
                for &(opt_ti, _) in &d.tail_callees {
                    if let Some(ti) = opt_ti {
                        if is_active[ti] {
                            ns |= needs_state[ti];
                            cs |= clobbers_state[ti];
                        }
                    }
                }
                if ns != needs_state[i] {
                    needs_state[i] = ns;
                    changed = true;
                }
                if cs != clobbers_state[i] {
                    clobbers_state[i] = cs;
                    changed = true;
                }

                let mut mg = mod_gprs[i];
                for &(ti, gbit) in &d.ret_gpr_deps {
                    if is_active[ti] && (mod_gprs[ti] & gbit) != 0 {
                        mg |= gbit;
                    }
                }
                for &(opt_ti, _) in &d.tail_callees {
                    if let Some(ti) = opt_ti {
                        if is_active[ti] {
                            mg |= mod_gprs[ti];
                        }
                    }
                }
                if mg != mod_gprs[i] {
                    mod_gprs[i] = mg;
                    changed = true;
                }

                let mut mx = mod_xmms[i];
                for &(ti, xbit) in &d.ret_xmm_deps {
                    if is_active[ti] && (mod_xmms[ti] & xbit) != 0 {
                        mx |= xbit;
                    }
                }
                for &(opt_ti, _) in &d.tail_callees {
                    if let Some(ti) = opt_ti {
                        if is_active[ti] {
                            mx |= mod_xmms[ti];
                        }
                    }
                }
                if mx != mod_xmms[i] {
                    mod_xmms[i] = mx;
                    changed = true;
                }

                let mut ng = need_gprs[i];
                if cs {
                    ng |= d.prologue_g;
                }
                for &(ti, gbit, src_mask) in &d.call_gpr_deps {
                    if is_active[ti] && (need_gprs[ti] & gbit) != 0 {
                        ng |= src_mask;
                    }
                }
                for &(ti, cross_page, src_mask) in &d.call_gpr_non_pt {
                    if is_active[ti] && (clobbers_state[ti] || cross_page) {
                        ng |= src_mask;
                    }
                }
                for &(gbit, src_mask) in &d.ret_out_gpr {
                    if (mg & gbit) != 0 {
                        ng |= src_mask;
                    }
                }
                for &(gbit, src_mask) in &d.tail_out_gpr {
                    if (mg & gbit) != 0 {
                        ng |= src_mask;
                    }
                }
                if ng != need_gprs[i] {
                    need_gprs[i] = ng;
                    changed = true;
                }

                let mut nx = need_xmms[i];
                if cs {
                    nx |= d.prologue_x;
                }
                for &(ti, xbit, src_mask) in &d.call_xmm_deps {
                    if is_active[ti] && (need_xmms[ti] & xbit) != 0 {
                        nx |= src_mask;
                    }
                }
                for &(ti, cross_page, src_mask) in &d.call_xmm_non_pt {
                    if is_active[ti] && (clobbers_state[ti] || cross_page) {
                        nx |= src_mask;
                    }
                }
                for &(xbit, src_mask) in &d.ret_out_xmm {
                    if (mx & xbit) != 0 {
                        nx |= src_mask;
                    }
                }
                for &(xbit, src_mask) in &d.tail_out_xmm {
                    if (mx & xbit) != 0 {
                        nx |= src_mask;
                    }
                }
                if nx != need_xmms[i] {
                    need_xmms[i] = nx;
                    changed = true;
                }

                let mut eg = escape_gprs[i];
                for &(ti, cg_bit, caller_mask) in &d.call_esc_deps {
                    if is_active[ti] && (escape_gprs[ti] & cg_bit) != 0 {
                        eg |= caller_mask;
                    }
                }
                for &(ti, out_bit, arg_bit, caller_mask) in &d.ret_esc_deps {
                    if is_active[ti]
                        && (mod_gprs[ti] & out_bit) != 0
                        && (arg_bit == 0 || (need_gprs[ti] & arg_bit) != 0)
                    {
                        eg |= caller_mask;
                    }
                }
                if eg != escape_gprs[i] {
                    escape_gprs[i] = eg;
                    changed = true;
                }
            }
        }

        let mut pruned_any = false;
        for &i in &active_list {
            let max_in_gprs = if needs_state[i] { 11 } else { 12 };
            let reason = if !abi_cfg.allow_clobbers_state && clobbers_state[i] {
                Some(V2FastRejectReason::InXmmsOverflow)
            } else if mod_gprs[i].count_ones() > 8 {
                Some(V2FastRejectReason::OutGprsOverflow)
            } else if need_gprs[i].count_ones() > max_in_gprs {
                Some(V2FastRejectReason::InGprsOverflow)
            } else if need_xmms[i].count_ones() > 8 {
                Some(V2FastRejectReason::InXmmsOverflow)
            } else if mod_xmms[i].count_ones() > 8 {
                Some(V2FastRejectReason::OutXmmsOverflow)
            } else {
                None
            };
            if let Some(r) = reason {
                is_active[i] = false;
                stats.record_reject(r);
                pruned_any = true;
            }
        }
        if !pruned_any {
            if let Some(limit) = abi_cfg.max_active_callees {
                if active_list.len() > limit {
                    for &i in active_list.iter().skip(limit) {
                        is_active[i] = false;
                    }
                    continue;
                }
            }
            let mut param_align_map = if compute_param_aligns {
                let active_set: BTreeSet<u64> = active_list.iter().map(|&i| vas[i]).collect();
                let need_gprs_map: BTreeMap<u64, BTreeSet<Gpr>> = active_list
                    .iter()
                    .map(|&i| (vas[i], mask_to_gpr_set(need_gprs[i])))
                    .collect();
                compute_interproc_param_aligns(&summaries, &active_set, &need_gprs_map, external_roots)
            } else {
                BTreeMap::new()
            };
            let mut result = BTreeMap::new();
            for &i in &active_list {
                let va = vas[i];
                let s = sum_refs[i];
                result.insert(
                    va,
                    V2FastCallee {
                        sym: s.sym.clone(),
                        guest_page_start: s.guest_page_start,
                        guest_page_end: s.guest_page_end,
                        guest_bytes: s.guest_bytes,
                        needs_state: needs_state[i],
                        clobbers_state: clobbers_state[i],
                        entry_gprs: mask_to_gpr_vec(need_gprs[i]),
                        entry_xmms: mask_to_xmm_vec(need_xmms[i]),
                        out_gprs: mask_to_gpr_vec(mod_gprs[i]),
                        out_xmms: mask_to_xmm_vec(mod_xmms[i]),
                        no_escape_gprs: !escape_gprs[i],
                        param_aligns: param_align_map.remove(&va).unwrap_or_default(),
                    },
                );
            }
            stats.accepted = result.len();
            return (result, stats);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aot_x86_ir::lift::{lift_function, LiftConfig};
    use aot_x86_ir::passes::run_default_pipeline;
    use aot_x86_ir::passes::tso_relax::TsoConfig;

    #[test]
    fn test_unknown130_callee_saved_restore_pruned_from_fast_abi() {
        // push rbx; push rbp; push rdi; push rsi; push r12; push r13; push r14; push r15;
        // sub rsp, 0x20;
        // mov rbx, rcx; mov rbp, rdx; lea rax, [rbx + rbp];
        // add rsp, 0x20;
        // pop r15; pop r14; pop r13; pop r12; pop rsi; pop rdi; pop rbp; pop rbx; ret
        let code: &[u8] = &[
            0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
            0x48, 0x83, 0xec, 0x20,
            0x48, 0x89, 0xcb, 0x48, 0x89, 0xd5, 0x48, 0x8d, 0x04, 0x2b,
            0x48, 0x83, 0xc4, 0x20,
            0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5e, 0x5f, 0x5d, 0x5b, 0xc3,
        ];
        let mut func = lift_function("test_u130", 0x140001000, code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut func, &TsoConfig::default());
        let sig = analyze_v2_fast_callee(&func, "test_u130").expect("should be fast_abi eligible after callee-saved pruning!");
        assert!(sig.is_cross_shard_eligible(), "must be cross-shard eligible: {:?}", sig);
        // None of the 8 saved/restored callee-saved GPRs should be in out_gprs or entry_gprs!
        for g in [Gpr::Rbx, Gpr::Rbp, Gpr::Rdi, Gpr::Rsi, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15] {
            assert!(!sig.out_gprs.contains(&g), "restored {:?} leaked into out_gprs: {:?}", g, sig.out_gprs);
            assert!(!sig.entry_gprs.contains(&g), "save-only {:?} leaked into entry_gprs: {:?}", g, sig.entry_gprs);
        }
        assert!(sig.out_gprs.contains(&Gpr::Rax));
        assert!(sig.entry_gprs.contains(&Gpr::Rcx));
        assert!(sig.entry_gprs.contains(&Gpr::Rdx));
    }

    #[test]
    fn test_unknown133a_same_guest_page_span_semantics() {
        assert!(is_same_guest_page_span((0x140001, 0x140001), (0x140001, 0x140001)));
        assert!(is_same_guest_page_span((0x140001, 0x140003), (0x140002, 0x140002)));
        assert!(!is_same_guest_page_span((0x140001, 0x140001), (0x140002, 0x140002)));
        // Callee starts on caller's page but spills into next page -> cross-page!
        assert!(!is_same_guest_page_span((0x140001, 0x140001), (0x140001, 0x140002)));
    }

    #[test]
    fn test_phase2a_tier2_fast_abi_no_escape_gprs_fixpoint() {
        // Leaf helper A (0x140002000): mov eax, [rcx]; add eax, [rdx]; ret
        // Dereferences RCX and RDX without storing them -> both RCX and RDX are no-escape!
        let leaf_ok: &[u8] = &[
            0x8b, 0x01,       // mov eax, [rcx]
            0x03, 0x02,       // add eax, [rdx]
            0xc3,             // ret
        ];
        // Leaf helper B (0x140002100): mov [rdx], rcx; ret
        // Stores RCX into [RDX] -> RCX escapes, RDX does NOT escape!
        let leaf_esc: &[u8] = &[
            0x48, 0x89, 0x0a, // mov [rdx], rcx
            0xc3,             // ret
        ];
        let mut fa = lift_function("leaf_ok", 0x140002000, leaf_ok, &LiftConfig::default()).unwrap();
        let mut fb = lift_function("leaf_esc", 0x140002100, leaf_esc, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut fa, &TsoConfig::default());
        run_default_pipeline(&mut fb, &TsoConfig::default());
        let map = build_v2_fast_callees(&[
            (0x140002000, "leaf_ok", &fa),
            (0x140002100, "leaf_esc", &fb),
        ]);
        let sa = &map[&0x140002000];
        let sb = &map[&0x140002100];
        assert_ne!(sa.no_escape_gprs & (1u16 << (Gpr::Rcx as u8)), 0, "leaf_ok RCX must be no-escape");
        assert_ne!(sa.no_escape_gprs & (1u16 << (Gpr::Rdx as u8)), 0, "leaf_ok RDX must be no-escape");
        assert_eq!(sb.no_escape_gprs & (1u16 << (Gpr::Rcx as u8)), 0, "leaf_esc RCX must be marked escaping");
        assert_ne!(sb.no_escape_gprs & (1u16 << (Gpr::Rdx as u8)), 0, "leaf_esc RDX (store dest only) must be no-escape");
    }

    #[test]
    fn test_unknown139_interproc_param_align_multi_hop_from_malloc() {
        // root (0x140001000): sub rsp, 0x28; call malloc_thunk (0x140009000); mov rcx, rax; call mid (0x140001100); add rsp, 0x28; ret
        // mid  (0x140001100): sub rsp, 0x28; add rcx, 0x10; call leaf (0x140001200); add rsp, 0x28; ret
        // leaf (0x140001200): mov rax, [rcx]; ret
        let root_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,             // sub rsp, 0x28
            0xe8, 0xf7, 0x7f, 0x00, 0x00,       // call 0x140009000 (0x140001009 + 0x7ff7)
            0x48, 0x89, 0xc1,                   // mov rcx, rax
            0xe8, 0xef, 0x00, 0x00, 0x00,       // call 0x140001100 (0x140001011 + 0xef)
            0x48, 0x83, 0xc4, 0x28,             // add rsp, 0x28
            0xc3,                               // ret
        ];
        let mid_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,             // sub rsp, 0x28
            0x48, 0x83, 0xc1, 0x10,             // add rcx, 0x10
            0xe8, 0xf3, 0x00, 0x00, 0x00,       // call 0x140001200 (0x14000110d + 0xf3)
            0x48, 0x83, 0xc4, 0x28,             // add rsp, 0x28
            0xc3,                               // ret
        ];
        let leaf_code: &[u8] = &[
            0x48, 0x8b, 0x01,                   // mov rax, [rcx]
            0xc3,                               // ret
        ];
        let mut lcfg = LiftConfig::default();
        lcfg.known_callees.insert(0x140001100);
        lcfg.known_callees.insert(0x140001200);
        lcfg.known_callees.insert(0x140009000);
        let mut f_root = lift_function("root", 0x140001000, root_code, &lcfg).unwrap();
        let mut f_mid = lift_function("mid", 0x140001100, mid_code, &lcfg).unwrap();
        let mut f_leaf = lift_function("leaf", 0x140001200, leaf_code, &lcfg).unwrap();
        run_default_pipeline(&mut f_root, &TsoConfig::default());
        run_default_pipeline(&mut f_mid, &TsoConfig::default());
        run_default_pipeline(&mut f_leaf, &TsoConfig::default());

        let mut allocs = AllocatorSet::default();
        allocs.thunk_vas.insert(0x140009000);

        let mut summaries = BTreeMap::new();
        summaries.insert(0x140001000, summarize_v2_fast_callee_with_allocs(&f_root, "root", &allocs).unwrap());
        summaries.insert(0x140001100, summarize_v2_fast_callee_with_allocs(&f_mid, "mid", &allocs).unwrap());
        summaries.insert(0x140001200, summarize_v2_fast_callee_with_allocs(&f_leaf, "leaf", &allocs).unwrap());

        let mut roots = BTreeSet::new();
        roots.insert(0x140001000);
        let map = build_v2_fast_callees_from_summaries_with_roots(summaries, &roots);

        if let Some(sr) = map.get(&0x140001000) { assert!(sr.param_aligns.is_empty(), "root must stay UNKNOWN"); }
        assert_eq!(map[&0x140001100].param_aligns.get(&Gpr::Rcx), Some(&AlignInfo { align: 16, rem: 0 }));
        assert_eq!(map[&0x140001200].param_aligns.get(&Gpr::Rcx), Some(&AlignInfo { align: 16, rem: 0 }));
    }

    #[test]
    fn test_unknown139_mixed_callers_and_external_root_degrade_safely() {
        // caller_aligned (0x140001000): calls malloc -> passes rax to leaf (0x140001200)
        // caller_unaligned (0x140001100): passes raw entry rcx to leaf (0x140001200)
        // leaf (0x140001200): mov rax, [rcx]; ret
        let caller1_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xe8, 0xf7, 0x7f, 0x00, 0x00,       // call 0x140009000
            0x48, 0x89, 0xc1,                   // mov rcx, rax
            0xe8, 0xef, 0x01, 0x00, 0x00,       // call 0x140001200 (0x140001011 + 0x1ef)
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let caller2_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,
            0xe8, 0xf7, 0x00, 0x00, 0x00,       // call 0x140001200 (0x140001109 + 0xf7)
            0x48, 0x83, 0xc4, 0x28,
            0xc3,
        ];
        let leaf_code: &[u8] = &[
            0x48, 0x8b, 0x01,                   // mov rax, [rcx]
            0xc3,                               // ret
        ];
        let mut lcfg = LiftConfig::default();
        lcfg.known_callees.insert(0x140001200);
        lcfg.known_callees.insert(0x140009000);
        let mut f1 = lift_function("c1", 0x140001000, caller1_code, &lcfg).unwrap();
        let mut f2 = lift_function("c2", 0x140001100, caller2_code, &lcfg).unwrap();
        let mut fl = lift_function("leaf", 0x140001200, leaf_code, &lcfg).unwrap();
        run_default_pipeline(&mut f1, &TsoConfig::default());
        run_default_pipeline(&mut f2, &TsoConfig::default());
        run_default_pipeline(&mut fl, &TsoConfig::default());

        let mut allocs = AllocatorSet::default();
        allocs.thunk_vas.insert(0x140009000);

        // Case A: Mixed callers (c1 aligned + c2 unaligned) -> leaf MUST degrade to UNKNOWN!
        let mut summaries = BTreeMap::new();
        summaries.insert(0x140001000, summarize_v2_fast_callee_with_allocs(&f1, "c1", &allocs).unwrap());
        summaries.insert(0x140001100, summarize_v2_fast_callee_with_allocs(&f2, "c2", &allocs).unwrap());
        summaries.insert(0x140001200, summarize_v2_fast_callee_with_allocs(&fl, "leaf", &allocs).unwrap());
        let map = build_v2_fast_callees_from_summaries_with_roots(summaries, &BTreeSet::new());
        assert!(
            map[&0x140001200].param_aligns.get(&Gpr::Rcx).is_none(),
            "mixed aligned + unaligned callers MUST degrade to UNKNOWN: {:?}",
            map[&0x140001200].param_aligns
        );

        // Case B: Only aligned caller, BUT leaf is marked in external_roots -> MUST stay UNKNOWN!
        let mut summaries2 = BTreeMap::new();
        summaries2.insert(0x140001000, summarize_v2_fast_callee_with_allocs(&f1, "c1", &allocs).unwrap());
        summaries2.insert(0x140001200, summarize_v2_fast_callee_with_allocs(&fl, "leaf", &allocs).unwrap());
        let mut ext_roots = BTreeSet::new();
        ext_roots.insert(0x140001200);
        let map2 = build_v2_fast_callees_from_summaries_with_roots(summaries2, &ext_roots);
        assert!(
            map2[&0x140001200].param_aligns.is_empty(),
            "external root MUST stay UNKNOWN: {:?}",
            map2[&0x140001200].param_aligns
        );
    }

    #[test]
    fn test_unknown154_clobbers_state_preserves_prologue_saved_gprs() {
        // Reproduces Unknown #154 (KittyToy.exe 0x477ec5 crash):
        //   caller (0x140001000): push rbx; sub rsp, 0x20; call callee; add rsp, 0x20; pop rbx; ret
        // Case A (cross-page callee at 0x140002000): caller emits an SMC guard with a cold
        // `@__c86_ext_call` fallback (`clobbers_state == true`), so `Gpr::Rbx` MUST remain
        // in `entry_gprs` to prevent pushing literal `0` onto the real guest stack.
        // Case B (same-page pure callee at 0x140001100): `clobbers_state == false`, so
        // Unknown #130 still prunes `Gpr::Rbx` from `entry_gprs`.
        let callee_code: &[u8] = &[0x89, 0xc8, 0xc3]; // mov eax, ecx; ret
        let make_caller = |caller_va: u64, target_va: u64| -> Vec<u8> {
            let mut c = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0xe8];
            let next_rip = caller_va as i64 + c.len() as i64 + 4;
            let rel = (target_va as i64 - next_rip) as i32;
            c.extend_from_slice(&rel.to_le_bytes());
            c.extend_from_slice(&[0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);
            c
        };
        let caller_va = 0x140001000u64;
        let xpage_va = 0x140002000u64;
        let spage_va = 0x140001100u64;

        let mut lcfg = LiftConfig::default();
        lcfg.known_callees.insert(xpage_va);
        lcfg.known_callees.insert(spage_va);

        let mut f_xcaller = lift_function("u154_xcaller", caller_va, &make_caller(caller_va, xpage_va), &lcfg).unwrap();
        let mut f_xcallee = lift_function("u154_xcallee", xpage_va, callee_code, &lcfg).unwrap();
        run_default_pipeline(&mut f_xcaller, &TsoConfig::default());
        run_default_pipeline(&mut f_xcallee, &TsoConfig::default());
        let xmap = build_v2_fast_callees(&[(caller_va, "u154_xcaller", &f_xcaller), (xpage_va, "u154_xcallee", &f_xcallee)]);
        let xsig = &xmap[&caller_va];
        assert!(xsig.clobbers_state, "cross-page caller must have clobbers_state=true");
        assert!(
            xsig.entry_gprs.contains(&Gpr::Rbx),
            "Unknown #154: clobbers_state callee MUST keep prologue-saved RBX in entry_gprs: {:?}",
            xsig.entry_gprs
        );

        let mut f_scaller = lift_function("u154_scaller", caller_va, &make_caller(caller_va, spage_va), &lcfg).unwrap();
        let mut f_scallee = lift_function("u154_scallee", spage_va, callee_code, &lcfg).unwrap();
        run_default_pipeline(&mut f_scaller, &TsoConfig::default());
        run_default_pipeline(&mut f_scallee, &TsoConfig::default());
        let smap = build_v2_fast_callees(&[(caller_va, "u154_scaller", &f_scaller), (spage_va, "u154_scallee", &f_scallee)]);
        let ssig = &smap[&caller_va];
        assert!(!ssig.clobbers_state, "same-page pure caller must have clobbers_state=false");
        assert!(
            !ssig.entry_gprs.contains(&Gpr::Rbx),
            "Unknown #130: pure same-page caller should still prune prologue-saved RBX: {:?}",
            ssig.entry_gprs
        );
    }

    #[test]
    fn v47_hotfix_div_and_deopt_require_needs_state() {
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
        let mut func = lift_function("div_fn", 0x140020000, code, &LiftConfig::default()).unwrap();
        aot_x86_ir::passes::run_default_pipeline(&mut func, &aot_x86_ir::passes::tso_relax::TsoConfig::default());
        let sum = summarize_v2_fast_callee(&func, "div_fn").expect("div fn should summarize");
        assert!(sum.local_needs_state, "X86Op::Div must set local_needs_state=true for %image_slide");
        assert!(sum.has_deopt, "X86Op::Div must set has_deopt=true");
        let mut map = BTreeMap::new();
        map.insert(0x140020000, sum);
        let fast = build_v2_fast_callees_from_summaries(map);
        // Unknown #164: has_deopt functions are excluded from _v2fast unconditionally.
        assert!(!fast.contains_key(&0x140020000), "Unknown #164: has_deopt function must stay GuestContext");
    }

    #[test]
    fn v47_hotfix_mixed_ret_and_tail_jump_excluded_from_v2fast() {
        // Mirrors AIO-Graphics-Test-64bit.exe 0x000ded50:
        // test rcx, rcx; je +2; ret; jmp 0x140002000 (external sibling tail-call)
        let code: &[u8] = &[
            0x48, 0x85, 0xc9,             // test rcx, rcx
            0x74, 0x01,                   // je +1 (to jmp)
            0xc3,                         // ret
            0xe9, 0xf5, 0x0f, 0x00, 0x00, // jmp 0x140002000
        ];
        let mut func = lift_function("mixed_tail", 0x140001000, code, &LiftConfig::default()).unwrap();
        aot_x86_ir::passes::run_default_pipeline(&mut func, &aot_x86_ir::passes::tso_relax::TsoConfig::default());
        assert!(
            func.blocks.iter().any(|b| matches!(b.term, Terminator::Ret { .. }))
                && func.blocks.iter().any(|b| matches!(b.term, Terminator::TailJump { .. })),
            "fixture must contain both Ret and TailJump"
        );
        assert!(
            analyze_v2_fast_callee(&func, "mixed_tail").is_none(),
            "function with external/cross-page Terminator::TailJump must be excluded from _v2fast"
        );
    }

    #[test]
    fn test_phase_c2_interproc_param_private_masks() {
        // caller (0x140001000): sub rsp, 0x28; lea rcx, [rsp+0x20]; call 0x140001100; add rsp, 0x28; ret
        let caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,             // sub rsp, 0x28
            0x48, 0x8d, 0x4c, 0x24, 0x20,       // lea rcx, [rsp+0x20]
            0xe8, 0xf2, 0x00, 0x00, 0x00,       // call +0xf2 -> 0x140001100
            0x48, 0x83, 0xc4, 0x28,             // add rsp, 0x28
            0xc3,                               // ret
        ];
        // callee (0x140001100): mov rax, [rcx]; ret
        let callee_code: &[u8] = &[
            0x48, 0x8b, 0x01, // mov rax, [rcx]
            0xc3,             // ret
        ];
        let mut cfg = LiftConfig::default();
        cfg.known_callees.insert(0x140001000);
        cfg.known_callees.insert(0x140001100);
        let mut f_caller = lift_function("caller", 0x140001000, caller_code, &cfg).unwrap();
        let mut f_callee = lift_function("callee", 0x140001100, callee_code, &cfg).unwrap();
        run_default_pipeline(&mut f_caller, &TsoConfig::default());
        run_default_pipeline(&mut f_callee, &TsoConfig::default());
        let mut summaries = BTreeMap::new();
        summaries.insert(0x140001000, summarize_v2_fast_callee(&f_caller, "caller").unwrap());
        summaries.insert(0x140001100, summarize_v2_fast_callee(&f_callee, "callee").unwrap());
        let no_esc = compute_whole_program_no_escape_gprs(&summaries, &BTreeSet::new());
        let mut ext_roots = BTreeSet::new();
        ext_roots.insert(0x140001000);
        let priv_masks = compute_whole_program_param_private_masks(&summaries, &no_esc, &ext_roots);
        assert_eq!(priv_masks.get(&0x140001000).copied().unwrap_or(0), 0, "external root must be 0");
        let callee_mask = priv_masks.get(&0x140001100).copied().unwrap_or(0);
        assert_ne!(callee_mask & (1u16 << (Gpr::Rcx as u8)), 0, "callee rcx should be proven thread-private: mask={callee_mask:#x} no_esc={no_esc:?} edges={:?} direct={:?}", summaries[&0x140001000].call_arg_private, summaries[&0x140001000].direct_callees);
    }

    #[test]
    fn test_phase_c4_widened_10_gpr_input_fast_abi() {
        // Leaf summing 10 input GPRs into rax:
        // lea rax, [rcx + rdx]; add rax, r8; add rax, r9; add rax, r10; add rax, r11;
        // add rax, rsi; add rax, rdi; add rax, rbx; add rax, rbp; ret
        let code: &[u8] = &[
            0x48, 0x8d, 0x04, 0x11, // lea rax, [rcx+rdx]
            0x4c, 0x01, 0xc0,       // add rax, r8
            0x4c, 0x01, 0xc8,       // add rax, r9
            0x4c, 0x01, 0xd0,       // add rax, r10
            0x4c, 0x01, 0xd8,       // add rax, r11
            0x48, 0x01, 0xf0,       // add rax, rsi
            0x48, 0x01, 0xf8,       // add rax, rdi
            0x48, 0x01, 0xd8,       // add rax, rbx
            0x48, 0x01, 0xe8,       // add rax, rbp
            0xc3,                   // ret
        ];
        let mut func = lift_function("sum10", 0x140003000, code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut func, &TsoConfig::default());
        let sig = analyze_v2_fast_callee(&func, "sum10").expect("10-GPR input leaf should now be _v2fast eligible under Phase C4!");
        assert!(sig.entry_gprs.len() >= 10, "expected >=10 entry GPRs (10 inputs + rsp): {:?}", sig.entry_gprs);
        assert!(sig.is_cross_shard_eligible(), "1-GPR output must remain cross-shard eligible");
    }

    #[test]
    fn v49_u164_has_deopt_callee_excluded_from_v2fast() {
        // Function with `div rcx` (has_deopt=true) must be excluded from `_v2fast`
        // unconditionally (Unknown #164) and recorded as V2FastRejectReason::HasDeopt.
        let code: &[u8] = &[
            0x48, 0x89, 0xC8, // mov rax, rcx
            0x31, 0xD2,       // xor edx, edx
            0x48, 0xF7, 0xF1, // div rcx
            0xC3,             // ret
        ];
        let mut func = aot_x86_ir::lift::lift_function("div_fn", 0x14000_9000, code, &LiftConfig::default())
            .expect("lift div_fn");
        aot_x86_ir::passes::run_default_pipeline(&mut func, &TsoConfig::default());
        let sum = summarize_v2_fast_callee(&func, "div_fn").expect("summary should still be extracted");
        assert!(sum.has_deopt, "div_fn must have has_deopt=true");
        let mut summaries = BTreeMap::new();
        summaries.insert(func.entry_rip, sum);
        let (fast, stats) = build_v2_fast_callees_with_stats(
            summaries,
            &BTreeSet::new(),
            &BTreeSet::new(),
            false,
        );
        assert!(
            !fast.contains_key(&func.entry_rip),
            "Unknown #164: has_deopt function must NEVER be promoted to _v2fast"
        );
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.rejected.get(&V2FastRejectReason::HasDeopt).copied(), Some(1));
    }

    #[test]
    fn v50_p11_part2a_clobbers_state_keeps_untouched_xmms_in_state() {
        // Function calling an indirect target (`call rax`) without touching any XMM:
        // sub rsp, 0x28; call rax; add rsp, 0x28; ret
        let code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0xff, 0xd0,             // call rax
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
        ];
        let mut func = lift_function("ext_caller", 0x140004000, code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut func, &TsoConfig::default());
        let sig = analyze_v2_fast_callee(&func, "ext_caller")
            .expect("P1.1 Part 2A: function with CallExternal and untouched XMMs must be _v2fast eligible!");
        assert!(sig.clobbers_state, "CallExternal must set clobbers_state=true");
        assert!(
            sig.entry_xmms.is_empty(),
            "untouched XMMs must remain in %state, not entry_xmms: {:?}",
            sig.entry_xmms
        );
    }

    #[test]
    fn v50_p11_part2b_same_page_direct_tail_jump_promoted_to_v2fast() {
        // Wrapper at 0x140005000: add rcx, 1; jmp 0x140005040 (same 4 KiB page!)
        let wrap_code: &[u8] = &[
            0x48, 0x83, 0xc1, 0x01,       // add rcx, 1
            0xe9, 0x37, 0x00, 0x00, 0x00, // jmp 0x140005040
        ];
        // Target at 0x140005040: mov rax, rcx; ret
        let tgt_code: &[u8] = &[
            0x48, 0x89, 0xc8, // mov rax, rcx
            0xc3,             // ret
        ];
        let mut f_wrap = lift_function("tj_wrap", 0x140005000, wrap_code, &LiftConfig::default()).unwrap();
        let mut f_tgt = lift_function("tj_tgt", 0x140005040, tgt_code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut f_wrap, &TsoConfig::default());
        run_default_pipeline(&mut f_tgt, &TsoConfig::default());
        let fast = build_v2_fast_callees(&[
            (0x140005000, "tj_wrap", &f_wrap),
            (0x140005040, "tj_tgt", &f_tgt),
        ]);
        let w = fast.get(&0x140005000).expect("same-page direct TailJump wrapper must be _v2fast!");
        assert!(w.entry_gprs.contains(&Gpr::Rcx), "wrapper must need rcx: {:?}", w.entry_gprs);
        assert!(w.out_gprs.contains(&Gpr::Rax), "wrapper must propagate target out_gprs (rax): {:?}", w.out_gprs);
    }

    #[test]
    fn v51_bug1_early_ret_with_cold_ext_call_preserves_untouched_volatiles() {
        // Early-return fast path + cold indirect call (`call rax`):
        //   test ecx, ecx
        //   jz fast_ret        ; rdx & xmm0 are untouched on fast_ret!
        //   sub rsp, 0x28
        //   call rax           ; clobbers Win64 volatiles (rcx, rdx, r8..r11, xmm0..5)
        //   add rsp, 0x28
        // fast_ret:
        //   ret
        let code: &[u8] = &[
            0x85, 0xc9,             // test ecx, ecx
            0x74, 0x0a,             // jz +10 -> ret
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0xff, 0xd0,             // call rax
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
        ];
        let mut func = lift_function("early_ret_ext", 0x140006000, code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut func, &TsoConfig::default());
        let sig = analyze_v2_fast_callee(&func, "early_ret_ext")
            .expect("early-return + cold CallExternal should be _v2fast eligible");
        // Because the cold CallExternal modifies Win64 volatiles (rdx, xmm0, etc.),
        // every modified output register that passes through untouched on the early-return
        // path MUST be in `entry_gprs`/`entry_xmms` so early-ret does not emit 0/zeroinitializer!
        for &g in &sig.out_gprs {
            if g != Gpr::Rsp {
                assert!(
                    sig.entry_gprs.contains(&g),
                    "Bug #1: out_gpr {g:?} must be in entry_gprs for early-return passthrough! entry={:?} out={:?}",
                    sig.entry_gprs, sig.out_gprs
                );
            }
        }
        for &x in &sig.out_xmms {
            assert!(
                sig.entry_xmms.contains(&x),
                "Bug #1: out_xmm {x:?} must be in entry_xmms for early-return passthrough! entry={:?} out={:?}",
                sig.entry_xmms, sig.out_xmms
            );
        }
    }

    #[test]
    fn v53_unknown173_active_clobbers_state_callee_pulls_non_passthrough_sources() {
        // Callee at 0x140007040: `sub rsp, 0x28; call rax; add rsp, 0x28; ret`
        // (clobbers_state=true, leaves rcx & xmm0 state-resident, i.e. NOT in callee.entry_gprs/entry_xmms).
        let callee_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
            0xff, 0xd0,             // call rax
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0xc3,                   // ret
        ];
        // Caller at 0x140007000: `sub rsp, 0x28; mov rcx, rdx; movaps xmm0, xmm1; call 0x140007040; add rsp, 0x28; ret`
        let caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,       // sub rsp, 0x28      @ +0..4
            0x48, 0x89, 0xd1,             // mov rcx, rdx       @ +4..7
            0x0f, 0x28, 0xc1,             // movaps xmm0, xmm1  @ +7..10
            0xe8, 0x31, 0x00, 0x00, 0x00, // call 0x140007040   @ +10..15 (rel32 = 0x40 - 0x0f = 0x31)
            0x48, 0x83, 0xc4, 0x28,       // add rsp, 0x28
            0xc3,                         // ret
        ];
        let mut f_callee = lift_function("ext_callee", 0x140007040, callee_code, &LiftConfig::default()).unwrap();
        let mut f_caller = lift_function("wrap_caller", 0x140007000, caller_code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut f_callee, &TsoConfig::default());
        run_default_pipeline(&mut f_caller, &TsoConfig::default());
        let fast = build_v2_fast_callees(&[
            (0x140007000, "wrap_caller", &f_caller),
            (0x140007040, "ext_callee", &f_callee),
        ]);
        let callee_sig = fast.get(&0x140007040).expect("callee must be _v2fast");
        assert!(callee_sig.clobbers_state);
        assert!(!callee_sig.entry_gprs.contains(&Gpr::Rcx), "callee leaves rcx state-resident");
        assert!(!callee_sig.entry_xmms.contains(&Xmm(0)), "callee leaves xmm0 state-resident");
        let caller_sig = fast.get(&0x140007000).expect("caller must be _v2fast");
        assert!(
            caller_sig.entry_gprs.contains(&Gpr::Rdx),
            "Unknown #173: caller must pull rdx into entry_gprs to flush rcx=rdx to %state before calling clobbers_state callee! entry_gprs={:?}",
            caller_sig.entry_gprs
        );
        assert!(
            caller_sig.entry_xmms.contains(&Xmm(1)),
            "Unknown #173: caller must pull xmm1 into entry_xmms to flush xmm0=xmm1 to %state before calling clobbers_state callee! entry_xmms={:?}",
            caller_sig.entry_xmms
        );
    }

    #[test]
    fn v54_tail_jump_omitted_xmm_pulls_entry_when_modified_on_other_path() {
        // Target at 0x140008040: `add eax, 1; ret` (does not touch xmm0)
        let target_code: &[u8] = &[
            0x83, 0xc0, 0x01, // add eax, 1
            0xc3,             // ret
        ];
        // Caller at 0x140008000:
        //   test ecx, ecx; jz +6 (to jmp target); xorps xmm0, xmm0; ret; jmp 0x140008040
        // Path 1 modifies xmm0 and returns; Path 2 leaves xmm0 untouched and tail-jumps to target.
        // Because local_mod_xmms contains Xmm0, the TailJump path must pull Xmm0 into entry_xmms.
        let caller_code: &[u8] = &[
            0x85, 0xc9,                   // test ecx, ecx    @ +0..2
            0x74, 0x04,                   // jz +4 (to +8)    @ +2..4
            0x0f, 0x57, 0xc0,             // xorps xmm0, xmm0 @ +4..7
            0xc3,                         // ret              @ +7..8
            0xe9, 0x33, 0x00, 0x00, 0x00, // jmp 0x140008040  @ +8..13 (rel32 = 0x40 - 0x0d = 0x33)
        ];
        let mut f_tgt = lift_function("tj_tgt", 0x140008040, target_code, &LiftConfig::default()).unwrap();
        let mut f_clr = lift_function("tj_clr", 0x140008000, caller_code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut f_tgt, &TsoConfig::default());
        run_default_pipeline(&mut f_clr, &TsoConfig::default());
        let fast = build_v2_fast_callees(&[
            (0x140008000, "tj_clr", &f_clr),
            (0x140008040, "tj_tgt", &f_tgt),
        ]);
        let clr_sig = fast.get(&0x140008000).expect("caller must be _v2fast");
        assert!(clr_sig.out_xmms.contains(&Xmm(0)), "caller modifies xmm0 on ret path");
        assert!(
            clr_sig.entry_xmms.contains(&Xmm(0)),
            "v54 Fix #4: TailJump with omitted Xmm0 must pull Xmm0 into entry_xmms when local_mod_xmms contains Xmm0! entry_xmms={:?}",
            clr_sig.entry_xmms
        );
    }

    #[test]
    fn v54_tail_jump_pins_interproc_align_and_private_unknown() {
        // Callee at 0x140009080: `mov eax, [rcx]; ret` (reads rcx, does not escape rcx)
        let callee_code: &[u8] = &[
            0x8b, 0x01, // mov eax, [rcx]
            0xc3,       // ret
        ];
        // Direct caller at 0x140009000: passes local stack pointer `&[rsp]` (aligned + thread-private)
        let direct_caller_code: &[u8] = &[
            0x48, 0x83, 0xec, 0x28,       // sub rsp, 0x28
            0x48, 0x8d, 0x0c, 0x24,       // lea rcx, [rsp]
            0xe8, 0x73, 0x00, 0x00, 0x00, // call 0x140009080 (0x80 - 0x0d = 0x73)
            0x48, 0x83, 0xc4, 0x28,       // add rsp, 0x28
            0xc3,                         // ret
        ];
        // Tail-jump caller at 0x140009040: forwards arbitrary unaligned/shared rcx via TailJump
        let tail_caller_code: &[u8] = &[
            0xe9, 0x3b, 0x00, 0x00, 0x00, // jmp 0x140009080 (0x80 - 0x45 = 0x3b)
        ];
        let mut f_cal = lift_function("cal", 0x140009080, callee_code, &LiftConfig::default()).unwrap();
        let mut f_dir = lift_function("dir", 0x140009000, direct_caller_code, &LiftConfig::default()).unwrap();
        let mut f_tj = lift_function("tj", 0x140009040, tail_caller_code, &LiftConfig::default()).unwrap();
        run_default_pipeline(&mut f_cal, &TsoConfig::default());
        run_default_pipeline(&mut f_dir, &TsoConfig::default());
        run_default_pipeline(&mut f_tj, &TsoConfig::default());
        let mut summaries = BTreeMap::new();
        for (va, sym, f) in [
            (0x140009000u64, "dir", &f_dir),
            (0x140009040u64, "tj", &f_tj),
            (0x140009080u64, "cal", &f_cal),
        ] {
            summaries.insert(va, summarize_v2_fast_callee_with_reason(f, sym, &aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default(), true).unwrap());
        }
        let no_esc = compute_whole_program_no_escape_gprs(&summaries, &BTreeSet::new());
        let priv_masks = compute_whole_program_param_private_masks(&summaries, &no_esc, &BTreeSet::new());
        assert_eq!(
            priv_masks.get(&0x140009080).copied().unwrap_or(0),
            0,
            "v54 Fix #4: callee reached by TailJump must be pinned non-private!"
        );
        let fast = build_v2_fast_callees_from_summaries_full(summaries, &BTreeSet::new(), &BTreeSet::new());
        let cal_sig = fast.get(&0x140009080).expect("callee must be _v2fast");
        assert!(
            cal_sig.param_aligns.get(&Gpr::Rcx).is_none(),
            "v54 Fix #4: callee reached by TailJump must be pinned AlignInfo::UNKNOWN! got {:?}",
            cal_sig.param_aligns
        );
    }
}
