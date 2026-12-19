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

use aot_x86_ir::{BlockId, Gpr, Terminator, ValueId, Width, X86Function, X86Op, Xmm};

/// Signature of an intra-module `fastcc` v2->v2 callee (`@"#<sym>_v2"`).
#[derive(Debug, Clone)]
pub struct V2FastCallee {
    pub sym: String,
    pub needs_state: bool,
    pub entry_gprs: Vec<Gpr>,
    pub entry_xmms: Vec<Xmm>,
    pub out_gprs: Vec<Gpr>,
    pub out_xmms: Vec<Xmm>,
}

impl V2FastCallee {
    /// Unknown #122 (mirrors Unknown #47): ARM64EC `AArch64Arm64ECCallLowering`
    /// corrupts COFF EC symbols on `dso_local fastcc @"#..."` and fails exit-thunk
    /// lowering when returning >8 GPRs or >8 XMMs. Cross-shard `_v2` bodies therefore
    /// use unprefixed `dso_local` IR names when eligible.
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
pub fn analyze_v2_fast_callee(func: &X86Function, sym: &str) -> Option<V2FastCallee> {
    let mut map = build_v2_fast_callees(&[(func.entry_rip, sym, func)]);
    map.remove(&func.entry_rip)
}

/// Per-function precomputed summary for the interprocedural fixpoint.
/// Per-function compact metadata summary for streaming cross-shard fixpoint (Unknown #119).
pub struct FnSummary {
    pub sym: String,
    local_needs_state: bool,
    local_mod_gprs: BTreeSet<Gpr>,
    local_mod_xmms: BTreeSet<Xmm>,
    local_need_gprs: BTreeSet<Gpr>,
    local_need_xmms: BTreeSet<Xmm>,
    /// Direct callees referenced by `CallDirect` in this function.
    direct_callees: BTreeSet<u64>,
    /// For each `(target_va, g)` in a `CallDirect.in_gprs`, which `EntryGpr`s
    /// can reach that argument if `target_va` needs `g`.
    call_gpr_sources: Vec<(u64, Gpr, Vec<Gpr>)>,
    /// For each `(target_va, x)` in a `CallDirect.in_xmms`, which `EntryXmm`s
    /// can reach that argument if `target_va` needs `x`.
    call_xmm_sources: Vec<(u64, Xmm, Vec<Xmm>)>,
    /// All `EntryGpr`s emitted in `func` (needed if any `CallDirect` falls back
    /// to `@__c86_ext_call`).
    all_entry_gprs: BTreeSet<Gpr>,
    all_entry_xmms: BTreeSet<Xmm>,
    /// `CallDirect` targets whose `CallResultGpr(_, g)` can reach `Ret.out_gprs` for `g`.
    ret_gpr_call_deps: Vec<(Gpr, u64)>,
    ret_xmm_call_deps: Vec<(Xmm, u64)>,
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

/// Extracts compact `FnSummary` metadata from a lifted `X86Function` so the full IR can be dropped immediately.
pub fn summarize_v2_fast_callee<'a>(func: &'a X86Function, sym: impl Into<String>) -> Option<FnSummary> {
    let sym = sym.into();
    let mut has_ret = false;
    let mut local_needs_state = false;
    let mut defs: HashMap<ValueId, DefKind<'a>> = HashMap::new();
    let mut call_target: HashMap<ValueId, u64> = HashMap::new();
    let mut call_in_gprs: HashMap<ValueId, &'a [(Gpr, ValueId)]> = HashMap::new();
    let mut call_in_xmms: HashMap<ValueId, &'a [(Xmm, ValueId)]> = HashMap::new();
    let mut direct_callees: BTreeSet<u64> = BTreeSet::new();
    let mut all_entry_gprs: BTreeSet<Gpr> = BTreeSet::new();
    let mut all_entry_xmms: BTreeSet<Xmm> = BTreeSet::new();

    for b in &func.blocks {
        for phi in &b.phis {
            defs.insert(phi.dst, DefKind::Phi(&phi.incoming));
        }
        for inst in &b.insts {
            if let Some(dst) = inst.dst {
                defs.insert(dst, DefKind::Inst(&inst.op));
            }
            match &inst.op {
                X86Op::EntryFlags => return None,
                X86Op::EntryGpr(g) => {
                    all_entry_gprs.insert(*g);
                }
                X86Op::EntryXmm(x) => {
                    all_entry_xmms.insert(*x);
                }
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
                }
                X86Op::Lea(addr)
                | X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. }
                | X86Op::AtomicCmpxchg { addr, .. }
                | X86Op::AtomicXadd { addr, .. } => {
                    if addr.seg_gs || addr.rip_rel {
                        local_needs_state = true;
                    }
                }
                _ => {}
            }
        }
        if matches!(b.term, Terminator::Ret { .. }) {
            has_ret = true;
        }
    }
    if !has_ret {
        return None;
    }

    // 1. Determine locally modified GPRs/XMMs vs passthroughs from Entry/CallDirect.
    let mut local_mod_gprs: BTreeSet<Gpr> = BTreeSet::new();
    let mut local_mod_xmms: BTreeSet<Xmm> = BTreeSet::new();
    let mut ret_gpr_call_deps: Vec<(Gpr, u64)> = Vec::new();
    let mut ret_xmm_call_deps: Vec<(Xmm, u64)> = Vec::new();

    for b in &func.blocks {
        if let Terminator::Ret {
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
    let mut call_gpr_sources: Vec<(u64, Gpr, Vec<Gpr>)> = Vec::new();
    let mut call_xmm_sources: Vec<(u64, Xmm, Vec<Xmm>)> = Vec::new();

    for b in &func.blocks {
        for inst in &b.insts {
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
                            call_gpr_sources.push((*target_va, g, srcs));
                        }
                    }
                    for &(x, v) in in_xmms {
                        let srcs = trace_entry_xmms(v, &defs, &call_in_xmms);
                        if !srcs.is_empty() {
                            call_xmm_sources.push((*target_va, x, srcs));
                        }
                    }
                }
                X86Op::Copy(..) | X86Op::CallResultGpr { .. } | X86Op::CallResultXmm { .. } => {}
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
                // Only modified outputs pull in their entry sources.
                for &(g, v) in out_gprs {
                    if local_mod_gprs.contains(&g) {
                        for eg in trace_entry_gprs(v, &defs, &call_in_gprs) {
                            local_need_gprs.insert(eg);
                        }
                    }
                }
                for &(x, v) in out_xmms {
                    if local_mod_xmms.contains(&x) {
                        for ex in trace_entry_xmms(v, &defs, &call_in_xmms) {
                            local_need_xmms.insert(ex);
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

    Some(FnSummary {
        sym,
        local_needs_state,
        local_mod_gprs,
        local_mod_xmms,
        local_need_gprs,
        local_need_xmms,
        direct_callees,
        call_gpr_sources,
        call_xmm_sources,
        all_entry_gprs,
        all_entry_xmms,
        ret_gpr_call_deps,
        ret_xmm_call_deps,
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

    let mut active: BTreeSet<u64> = summaries.keys().copied().collect();

    loop {
        // Compute monotone fixpoint of (needs_state, mod_gprs, mod_xmms, need_gprs, need_xmms)
        // for the current `active` candidate set.
        let mut needs_state: BTreeMap<u64, bool> = BTreeMap::new();
        let mut mod_gprs: BTreeMap<u64, BTreeSet<Gpr>> = BTreeMap::new();
        let mut mod_xmms: BTreeMap<u64, BTreeSet<Xmm>> = BTreeMap::new();
        let mut need_gprs: BTreeMap<u64, BTreeSet<Gpr>> = BTreeMap::new();
        let mut need_xmms: BTreeMap<u64, BTreeSet<Xmm>> = BTreeMap::new();

        for &va in &active {
            let s = &summaries[&va];
            let mut ns = s.local_needs_state;
            let mut mg = s.local_mod_gprs.clone();
            let mut mx = s.local_mod_xmms.clone();
            let mut ng = s.local_need_gprs.clone();
            let mut nx = s.local_need_xmms.clone();
            for &tva in &s.direct_callees {
                if !active.contains(&tva) {
                    // Fallback to `@__c86_ext_call`: needs `%state` and all entry regs.
                    ns = true;
                    ng.extend(s.all_entry_gprs.iter().copied());
                    nx.extend(s.all_entry_xmms.iter().copied());
                    for &(g, dep_va) in &s.ret_gpr_call_deps {
                        if dep_va == tva {
                            mg.insert(g);
                        }
                    }
                    for &(x, dep_va) in &s.ret_xmm_call_deps {
                        if dep_va == tva {
                            mx.insert(x);
                        }
                    }
                }
            }
            needs_state.insert(va, ns);
            mod_gprs.insert(va, mg);
            mod_xmms.insert(va, mx);
            need_gprs.insert(va, ng);
            need_xmms.insert(va, nx);
        }

        let mut changed = true;
        while changed {
            changed = false;
            for &va in &active {
                let s = &summaries[&va];
                // Propagate needs_state
                let mut ns = needs_state[&va];
                for &tva in &s.direct_callees {
                    if active.contains(&tva) && needs_state[&tva] {
                        ns = true;
                    }
                }
                if ns && !needs_state[&va] {
                    needs_state.insert(va, true);
                    changed = true;
                }
                // Propagate mod_gprs / mod_xmms from callees
                let mut add_mg = Vec::new();
                for &(g, tva) in &s.ret_gpr_call_deps {
                    if active.contains(&tva) && mod_gprs[&tva].contains(&g) && !mod_gprs[&va].contains(&g) {
                        add_mg.push(g);
                    }
                }
                if !add_mg.is_empty() {
                    mod_gprs.get_mut(&va).unwrap().extend(add_mg);
                    changed = true;
                }
                let mut add_mx = Vec::new();
                for &(x, tva) in &s.ret_xmm_call_deps {
                    if active.contains(&tva) && mod_xmms[&tva].contains(&x) && !mod_xmms[&va].contains(&x) {
                        add_mx.push(x);
                    }
                }
                if !add_mx.is_empty() {
                    mod_xmms.get_mut(&va).unwrap().extend(add_mx);
                    changed = true;
                }
                // Propagate need_gprs / need_xmms from callees
                let mut add_ng = Vec::new();
                for (tva, g, srcs) in &s.call_gpr_sources {
                    if active.contains(tva) && need_gprs[tva].contains(g) {
                        for &eg in srcs {
                            if !need_gprs[&va].contains(&eg) {
                                add_ng.push(eg);
                            }
                        }
                    }
                }
                if !add_ng.is_empty() {
                    need_gprs.get_mut(&va).unwrap().extend(add_ng);
                    changed = true;
                }
                let mut add_nx = Vec::new();
                for (tva, x, srcs) in &s.call_xmm_sources {
                    if active.contains(tva) && need_xmms[tva].contains(x) {
                        for &ex in srcs {
                            if !need_xmms[&va].contains(&ex) {
                                add_nx.push(ex);
                            }
                        }
                    }
                }
                if !add_nx.is_empty() {
                    need_xmms.get_mut(&va).unwrap().extend(add_nx);
                    changed = true;
                }
            }
        }

        // Prune any function that exceeds the ARM64 fastcc 8-register budget.
        let mut to_remove: Vec<u64> = Vec::new();
        for &va in &active {
            let max_in_gprs = if needs_state[&va] { 7 } else { 8 };
            if need_gprs[&va].len() > max_in_gprs
                || need_xmms[&va].len() > 8
                || mod_gprs[&va].len() > 8
                || mod_xmms[&va].len() > 8
            {
                to_remove.push(va);
            }
        }
        if to_remove.is_empty() {
            let mut result = BTreeMap::new();
            for &va in &active {
                let s = &summaries[&va];
                result.insert(
                    va,
                    V2FastCallee {
                        sym: s.sym.clone(),
                        needs_state: needs_state[&va],
                        entry_gprs: need_gprs[&va].iter().copied().collect(),
                        entry_xmms: need_xmms[&va].iter().copied().collect(),
                        out_gprs: mod_gprs[&va].iter().copied().collect(),
                        out_xmms: mod_xmms[&va].iter().copied().collect(),
                    },
                );
            }
            return result;
        }
        for va in to_remove {
            active.remove(&va);
        }
    }
}
