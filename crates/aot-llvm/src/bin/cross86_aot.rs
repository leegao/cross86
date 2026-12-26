use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use aot_cfg::PeImage;
use aot_llvm::{
    EmitLinkage, SuperBlockMetadata, TranslateOptions, aot_jit, emit_llvm_declarations_with,
    extract_post_call_continuations, fast_abi_param_types, fast_abi_ret_type_ex,
    is_cross_shard_fast_eligible_ex,
    target_profile::{
        C86_GLOBAL_FLAG_TSO_DUAL_ST, C86_GLOBAL_FLAG_TSO_RELAXED, C86_GLOBAL_FLAG_VOLATILE_META, TargetProfile,
        format_required_isa_flags,
    },
    toolchain, translate_superblock_with_meta,
};

/// Entry flags in `.c86meta`:
///   bit 0: AOT_FLAG_NATIVE_BODY (1 = full translated body, 0 = fallback stub)
///   bit 1: AOT_FLAG_HAS_EH_OR_UH (1 = function has SEH/unwind handler)
///   bit 2: AOT_FLAG_VOLATILE_META (1 = PE has Volatile Metadata -> Layer-1 TSO relaxed)
const AOT_FLAG_NATIVE_BODY: u32 = 1 << 0;
const AOT_FLAG_HAS_EH_OR_UH: u32 = 1 << 1;
const AOT_FLAG_VOLATILE_META: u32 = 1 << 2;
const AOT_FLAG_CONTINUATION: u32 = 1 << 3;


/// Returns true if `f` is a pure 1-instruction `ff 25 <disp32>` indirect jump stub
/// (such as a PE IAT thunk for `strlen`, `memcpy`, `memset`, etc.), optionally followed
/// only by `0x90` (NOP) or `0xcc` (INT3) alignment padding.
/// Emitting AOT entries for these stubs causes a wasted `jit_to_aot_thunk` round-trip
/// on every import call just to load the target pointer into `state.rip` and immediately
/// exit back to the JIT. Skipping them lets the JIT dispatch directly to the target.
/// Unknown #139: Collects guest VAs that may be invoked externally or indirectly
/// (PE entry point, exports, 64-bit `.reloc` targets) so interprocedural alignment
/// propagation never specializes them.
fn collect_pe_external_alignment_roots(pe: &PeImage) -> BTreeSet<u64> {
    let mut roots = pe.reloc_target_vas();
    if pe.entry_point_rva != 0 {
        roots.insert(pe.image_base + pe.entry_point_rva as u64);
    }
    for &rva in &pe.export_rvas {
        roots.insert(pe.image_base + rva as u64);
    }
    roots
}

/// Unknown #139: Conservatively scans raw x86-64 bytes of a non-v2 fallback function for
/// `E8 rel32` direct calls and `RIP`-relative `LEA` targets so any v2 function reachable
/// from a fallback caller is pinned to `AlignInfo::UNKNOWN`.
fn collect_fallback_callee_targets(
    pe: &PeImage,
    spans: &[(u32, u32)],
    out: &mut BTreeSet<u64>,
) {
    let img_end = pe.image_base.saturating_add(pe.image_size);
    for &(beg, end) in spans {
        let len = end.saturating_sub(beg) as usize;
        let Some(bytes) = pe.read_bytes_rva(beg, len) else { continue };
        let base_va = pe.image_base + beg as u64;
        for i in 0..bytes.len() {
            // Direct near call: `E8 rel32`
            if bytes[i] == 0xe8 && i + 5 <= bytes.len() {
                let disp = i32::from_le_bytes([bytes[i + 1], bytes[i + 2], bytes[i + 3], bytes[i + 4]]) as i64;
                let tgt = (base_va + i as u64 + 5).wrapping_add(disp as u64);
                if tgt >= pe.image_base && tgt < img_end {
                    out.insert(tgt);
                }
            }
            // RIP-relative LEA: `(48|4C) 8D <mod=00, rm=101> disp32`
            if (bytes[i] == 0x48 || bytes[i] == 0x4c)
                && i + 7 <= bytes.len()
                && bytes[i + 1] == 0x8d
                && (bytes[i + 2] & 0xc7) == 0x05
            {
                let disp = i32::from_le_bytes([bytes[i + 3], bytes[i + 4], bytes[i + 5], bytes[i + 6]]) as i64;
                let tgt = (base_va + i as u64 + 7).wrapping_add(disp as u64);
                if tgt >= pe.image_base && tgt < img_end {
                    out.insert(tgt);
                }
            }
        }
    }
}

fn is_pure_iat_jmp_stub(pe: &PeImage, root_rva: u32, spans: &[(u32, u32)]) -> bool {
    if spans.len() != 1 {
        return false;
    }
    let (sp_start, sp_end) = spans[0];
    if sp_start != root_rva {
        return false;
    }
    let len = sp_end.saturating_sub(sp_start) as usize;
    if !(6..=16).contains(&len) {
        return false;
    }
    let Some(bytes) = pe.read_bytes_rva(sp_start, len) else {
        return false;
    };
    if bytes[0] != 0xff || bytes[1] != 0x25 {
        return false;
    }
    bytes[6..].iter().all(|&b| b == 0x90 || b == 0xcc)
}

fn is_safe_aot_body(sb: &aarch64_ir::SuperBlock) -> bool {
    use aarch64_ir::{BranchTarget, ExitReason, ExitTarget, TerminatorKind};
    let is_safe_exit = |reason: ExitReason, target: ExitTarget| -> bool {
        if matches!(target, ExitTarget::None) {
            return false;
        }
        !matches!(reason, ExitReason::Syscall(_))
    };
    for (_, blk) in sb.blocks() {
        let Some(term) = blk.terminator() else {
            return false;
        };
        match term.kind() {
            TerminatorKind::Jump(_) => {}
            TerminatorKind::Call { target, .. } => {
                if matches!(target, ExitTarget::None) {
                    return false;
                }
            }
            TerminatorKind::Branch { taken, skipped, .. } => {
                for bt in [taken, skipped] {
                    if let BranchTarget::Exit { reason, target } = bt {
                        if !is_safe_exit(reason, target) {
                            return false;
                        }
                    }
                }
            }
            TerminatorKind::Exit { reason, target } => {
                if !is_safe_exit(reason, target) {
                    return false;
                }
            }
        }
    }
    true
}

struct MetaEntry {
    guest_rva: u32,
    guest_size: u32,
    flags: u32,
    sym: Option<String>,
    /// Phase 5 / Tier 7: Optional single-threaded relaxed entry symbol (`#{sym}_st`).
    st_sym: Option<String>,
    shape_id: u8,
    param_ret_desc: u16,
}

fn parse_hex_rva(raw: &str) -> Result<u32, String> {
    let s = raw.trim();
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u32::from_str_radix(hex, 16).map_err(|e| format!("invalid hex RVA '{raw}': {e}"))
}

/// Checkpoint v48 (Phase D2): Parse a PGO profile file into a set of hot guest RVAs.
/// Accepts:
///   - `AOT_PROFILE_RVA 0x1234:500 ...` lines emitted by `CROSS86_AOT_PROFILE=1`
///   - plain `0x1234:500` or `0x1234` tokens (whitespace/comma/newline separated)
///   - JSON containing hex RVAs (`"0x1234": 500` or `["0x1234", ...]`)
fn parse_pgo_profile_text(text: &str) -> BTreeMap<u32, u64> {
    let mut out: BTreeMap<u32, u64> = BTreeMap::new();
    // If the input is a raw runtime log containing `AOT_PROFILE_RVA[...]` lines, only
    // parse tokens following that marker so unrelated hex values in log output are ignored.
    let has_rva_marker = text.lines().any(|l| l.contains("AOT_PROFILE_RVA"));
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let slice = if has_rva_marker {
            let Some(pos) = trimmed.find("AOT_PROFILE_RVA") else {
                continue;
            };
            let rest = &trimmed[pos + "AOT_PROFILE_RVA".len()..];
            if let Some(end_bracket) = rest.find(']') {
                &rest[end_bracket + 1..]
            } else {
                rest
            }
        } else {
            trimmed
        };
        let toks: Vec<&str> = slice
            .split(|c: char| c.is_whitespace() || c == ',' || c == '{' || c == '}' || c == '[' || c == ']')
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .collect();
        let mut ti = 0usize;
        while ti < toks.len() {
            let t = toks[ti].trim_matches('"');
            if let Some((lhs, rhs)) = t.split_once(':') {
                let l = lhs.trim().trim_matches('"');
                let r = rhs.trim().trim_matches('"');
                if let Ok(rva) = parse_hex_rva(l) {
                    let cnt = if !r.is_empty() {
                        r.parse::<u64>().unwrap_or(1)
                    } else if ti + 1 < toks.len() {
                        if let Ok(next_cnt) = toks[ti + 1].trim_matches('"').parse::<u64>() {
                            ti += 1;
                            next_cnt
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                    if cnt > 0 {
                        *out.entry(rva).or_insert(0) += cnt;
                    }
                }
            } else if !has_rva_marker && (t.starts_with("0x") || t.starts_with("0X")) {
                if let Ok(rva) = parse_hex_rva(t) {
                    *out.entry(rva).or_insert(0) += 1;
                }
            }
            ti += 1;
        }
    }
    out
}

fn parse_pgo_profile_file(path: &str) -> Result<BTreeMap<u32, u64>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read --pgo-profile '{path}': {e}"))?;
    Ok(parse_pgo_profile_text(&text))
}

fn parse_rva_list(raw: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            out.push(parse_hex_rva(trimmed)?);
        }
    }
    if out.is_empty() {
        return Err(format!("empty RVA list '{raw}'"));
    }
    Ok(out)
}

fn parse_rva_range(raw: &str) -> Result<(u32, u32, bool), String> {
    if let Some((lo_s, hi_s)) = raw.split_once("..=") {
        let lo = parse_hex_rva(lo_s)?;
        let hi = parse_hex_rva(hi_s)?;
        if lo > hi {
            return Err(format!("invalid --bisect-range '{raw}': lo > hi"));
        }
        return Ok((lo, hi, true));
    }
    if let Some((lo_s, hi_s)) = raw.split_once("..") {
        let lo = parse_hex_rva(lo_s)?;
        let hi = parse_hex_rva(hi_s)?;
        if lo > hi {
            return Err(format!("invalid --bisect-range '{raw}': lo > hi"));
        }
        return Ok((lo, hi, false));
    }
    Err(format!(
        "invalid --bisect-range '{raw}': expected LO..HI or LO..=HI (hex RVAs)"
    ))
}

struct BisectFilter {
    only_rvas: BTreeSet<u32>,
    exclude_rvas: BTreeSet<u32>,
    bisect_range: Option<(u32, u32, bool)>,
}

impl BisectFilter {
    fn allows(&self, rva: u32) -> bool {
        if self.exclude_rvas.contains(&rva) {
            return false;
        }
        if !self.only_rvas.is_empty() && !self.only_rvas.contains(&rva) {
            return false;
        }
        if let Some((lo, hi, inclusive)) = self.bisect_range {
            if inclusive {
                if rva < lo || rva > hi {
                    return false;
                }
            } else if rva < lo || rva >= hi {
                return false;
            }
        }
        true
    }

    fn is_active(&self) -> bool {
        !self.only_rvas.is_empty() || !self.exclude_rvas.is_empty() || self.bisect_range.is_some()
    }
}

fn function_guest_bytes(f: &aot_cfg::FunctionSpanSet) -> usize {
    f.spans
        .iter()
        .map(|&(start, end)| end.saturating_sub(start) as usize)
        .sum()
}

/// Partition `funcs` into contiguous shards bounded by both function count (`max_funcs`)
/// and active guest `.text` byte volume (`max_guest_bytes`, 0 = unlimited).
/// Prevents heavy C++ template / monolithic shards from causing multi-GB LLVM RSS spikes
/// (Unknown #128) while keeping a single oversized function in its own 1-function shard.
fn partition_shards<'a>(
    funcs: &'a [aot_cfg::FunctionSpanSet],
    max_funcs: usize,
    max_guest_bytes: usize,
    bisect: &BisectFilter,
) -> Vec<&'a [aot_cfg::FunctionSpanSet]> {
    let max_funcs = max_funcs.max(1);
    if max_guest_bytes == 0 {
        return funcs.chunks(max_funcs).collect();
    }
    let mut shards = Vec::new();
    let mut start = 0usize;
    let mut active_count = 0usize;
    let mut active_bytes = 0usize;
    for (i, f) in funcs.iter().enumerate() {
        let active = bisect.allows(f.root_rva);
        let fn_bytes = if active { function_guest_bytes(f) } else { 0 };
        let would_exceed_count = active_count >= max_funcs;
        let would_exceed_bytes = active && active_bytes.saturating_add(fn_bytes) > max_guest_bytes;
        if active_count > 0 && (would_exceed_count || would_exceed_bytes) {
            shards.push(&funcs[start..i]);
            start = i;
            active_count = 0;
            active_bytes = 0;
        }
        if active {
            active_count += 1;
            active_bytes = active_bytes.saturating_add(fn_bytes);
        }
    }
    if start < funcs.len() {
        shards.push(&funcs[start..]);
    }
    shards
}


/// Phase A3: LPT (Longest Processing Time first) IR-weight shard bin-packing.
/// Co-locates `<= 128B` leaf helpers with their same-4KiB-page cluster so LLVM inlining
/// across same-page helpers is preserved, while balancing heavy functions evenly across
/// worker shards to eliminate straggler shards.
fn partition_shards_lpt(
    funcs: &[aot_cfg::FunctionSpanSet],
    ir_weights: &BTreeMap<u32, usize>,
    call_edges: &BTreeMap<u32, Vec<u32>>,
    pgo_raw_weights: Option<&BTreeMap<u32, u64>>,
    max_funcs: usize,
    max_guest_bytes: usize,
    min_shards: usize,
    bisect: &BisectFilter,
) -> Vec<Vec<aot_cfg::FunctionSpanSet>> {
    if funcs.is_empty() {
        return Vec::new();
    }
    let mut active_count = 0usize;
    let mut active_bytes = 0usize;
    for f in funcs {
        if bisect.allows(f.root_rva) {
            active_count += 1;
            active_bytes = active_bytes.saturating_add(function_guest_bytes(f));
        }
    }
    if active_count == 0 {
        return vec![funcs.to_vec()];
    }
    let by_funcs = if max_funcs > 0 { (active_count + max_funcs - 1) / max_funcs } else { 1 };
    let by_bytes = if max_guest_bytes > 0 { (active_bytes + max_guest_bytes - 1) / max_guest_bytes } else { 1 };
    let mut num_shards = by_funcs.max(by_bytes).max(min_shards.max(1)).min(active_count.max(1));
    // Avoid a 1-shard straggler wave (e.g. 5 shards on 2 or 4 cores -> 4 balanced shards)
    // whenever dropping 1 shard still fits within `max_guest_bytes`.
    if min_shards > 1 && num_shards > min_shards && (num_shards % min_shards) == 1 {
        let reduced = num_shards - 1;
        if max_guest_bytes == 0 || (active_bytes + reduced - 1) / reduced <= max_guest_bytes {
            num_shards = reduced;
        }
    }
    if num_shards <= 1 {
        return vec![funcs.to_vec()];
    }

    let mut small_page_groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut work_units: Vec<(usize, usize, u32, Vec<usize>)> = Vec::new();
    for (idx, f) in funcs.iter().enumerate() {
        let active = bisect.allows(f.root_rva);
        let gb = if active { function_guest_bytes(f) } else { 0 };
        if active && gb <= 128 {
            small_page_groups.entry(f.root_rva & !0xFFF).or_default().push(idx);
        } else {
            let w = if active {
                ir_weights.get(&f.root_rva).copied().unwrap_or(gb.max(1))
            } else {
                0
            };
            work_units.push((w, gb, f.root_rva, vec![idx]));
        }
    }
    for (_page, idxs) in small_page_groups {
        let mut total_w = 0usize;
        let mut total_b = 0usize;
        let first_rva = funcs[idxs[0]].root_rva;
        for &idx in &idxs {
            let f = &funcs[idx];
            let gb = function_guest_bytes(f);
            total_b = total_b.saturating_add(gb);
            total_w = total_w.saturating_add(ir_weights.get(&f.root_rva).copied().unwrap_or(gb.max(1)));
        }
        work_units.push((total_w, total_b, first_rva, idxs));
    }

    // Checkpoint v50 (P1.4): When a PGO profile is supplied, place hot work units first
    // so hot caller/callee clusters claim shard affinity before cold functions fill slack.
    let unit_hot_weight = |idxs: &[usize]| -> u64 {
        let Some(pgo) = pgo_raw_weights else { return 0; };
        idxs.iter()
            .map(|&idx| pgo.get(&funcs[idx].root_rva).copied().unwrap_or(0))
            .fold(0u64, |acc, v| acc.saturating_add(v))
    };
    work_units.sort_by(|a, b| {
        unit_hot_weight(&b.3)
            .cmp(&unit_hot_weight(&a.3))
            .then_with(|| b.0.cmp(&a.0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    // Checkpoint v49/v50 (P1.3 + P1.4): Build undirected call-graph affinity map (weighted by
    // PGO hotness when available) so hot callers and callees co-locate in the same LLVM shard
    // within a 20% LPT balance slack for intra-shard inlining.
    let mut affinity_adj: BTreeMap<u32, BTreeMap<u32, u64>> = BTreeMap::new();
    for (&src_rva, dsts) in call_edges {
        for &dst_rva in dsts {
            if src_rva != dst_rva {
                let edge_w: u64 = if let Some(pgo) = pgo_raw_weights {
                    let h = pgo.get(&src_rva).copied().unwrap_or(0)
                        .max(pgo.get(&dst_rva).copied().unwrap_or(0));
                    if h > 0 {
                        1u64.saturating_add((64 - h.leading_zeros()) as u64 * 4)
                    } else {
                        1
                    }
                } else {
                    1
                };
                let e1 = affinity_adj.entry(src_rva).or_default().entry(dst_rva).or_insert(0);
                *e1 = (*e1).max(edge_w);
                let e2 = affinity_adj.entry(dst_rva).or_default().entry(src_rva).or_insert(0);
                *e2 = (*e2).max(edge_w);
            }
        }
    }
    let raw_total_w: usize = work_units.iter().map(|u| u.0).sum();
    let raw_avg_bin_w: usize = (raw_total_w / num_shards.max(1)).max(1);
    // Checkpoint v62 (Unknown #189 Phase 2): Clamp outlier single-function mega-units
    // when computing `target_bin_w` / `balance_slack` so 1-function mega-shards cannot
    // inflate slack and overload normal shards with 1,000+ functions.
    let outlier_cap: usize = raw_avg_bin_w.saturating_mul(2);
    let trimmed_total_w: usize = work_units.iter().map(|u| u.0.min(outlier_cap)).sum();
    let target_bin_w: usize = (trimmed_total_w / num_shards.max(1)).max(1);
    // Checkpoint v64 (Unknown #189 Ph4): Tighten call-graph clustering slack on large
    // shard counts (>=16 shards, e.g. KittyToy 100 shards) from 20% to 12% so affinity
    // grouping cannot overload individual shards (`shard_045`/`shard_079`) by +50-100%.
    let balance_slack: usize = if num_shards >= 16 {
        (target_bin_w.saturating_mul(3) / 25).max(1)
    } else {
        target_bin_w / 5
    };
    let avg_funcs_per_bin: usize = (active_count / num_shards.max(1)).max(1);
    let max_funcs_soft: usize = avg_funcs_per_bin
        .max(max_funcs.min(avg_funcs_per_bin.saturating_mul(2)))
        .saturating_mul(3)
        / 2
        + 1;

    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); num_shards];
    let mut bin_weights: Vec<usize> = vec![0; num_shards];
    let mut bin_rvas: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); num_shards];
    for (w, _b, _rva, idxs) in work_units {
        let min_w = *bin_weights.iter().min().unwrap_or(&0);
        let is_hot_unit = unit_hot_weight(&idxs) > 0;
        let max_allowed_w = if is_hot_unit {
            min_w.saturating_add(balance_slack).max(target_bin_w.saturating_add(balance_slack).saturating_sub(w))
        } else {
            min_w.saturating_add(balance_slack)
        };
        let mut best = 0usize;
        let mut best_aff = 0u64;
        let mut found_affine = false;
        if !affinity_adj.is_empty() {
            for i in 0..num_shards {
                if bin_weights[i] > max_allowed_w || bins[i].len().saturating_add(idxs.len()) > max_funcs_soft {
                    continue;
                }
                let mut aff = 0u64;
                for &idx in &idxs {
                    if let Some(nbrs) = affinity_adj.get(&funcs[idx].root_rva) {
                        for (n, &ew) in nbrs {
                            if bin_rvas[i].contains(n) {
                                aff = aff.saturating_add(ew);
                            }
                        }
                    }
                }
                if aff > 0 && (!found_affine || aff > best_aff || (aff == best_aff && bin_weights[i] < bin_weights[best])) {
                    best = i;
                    best_aff = aff;
                    found_affine = true;
                }
            }
        }
        if !found_affine {
            best = 0;
            for i in 1..num_shards {
                if bin_weights[i] < bin_weights[best] {
                    best = i;
                }
            }
        }
        for &idx in &idxs {
            bin_rvas[best].insert(funcs[idx].root_rva);
        }
        bins[best].extend(idxs);
        bin_weights[best] = bin_weights[best].saturating_add(w);
    }
    if !call_edges.is_empty() {
        let mut rva_to_bin: BTreeMap<u32, usize> = BTreeMap::new();
        for (bi, rset) in bin_rvas.iter().enumerate() {
            for &r in rset {
                rva_to_bin.insert(r, bi);
            }
        }
        let mut total_edges = 0usize;
        let mut intra_edges = 0usize;
        for (&src, dsts) in call_edges {
            if let Some(&sb) = rva_to_bin.get(&src) {
                for &dst in dsts {
                    if let Some(&db) = rva_to_bin.get(&dst) {
                        total_edges += 1;
                        if sb == db {
                            intra_edges += 1;
                        }
                    }
                }
            }
        }
        if total_edges > 0 {
            eprintln!(
                "[v2] P1.3 call-graph shard clustering ({} shards): {}/{} direct call edges intra-shard ({:.1}%)",
                num_shards,
                intra_edges,
                total_edges,
                100.0 * intra_edges as f64 / total_edges as f64,
            );
        }
    }

    let mut out = Vec::with_capacity(num_shards);
    for mut idxs in bins {
        if idxs.is_empty() {
            continue;
        }
        idxs.sort_unstable();
        out.push(idxs.into_iter().map(|i| funcs[i].clone()).collect());
    }
    out
}

fn load_fallback_manifest(path: &str) -> Result<BTreeSet<u32>, String> {
    let txt = fs::read_to_string(path)
        .map_err(|e| format!("failed to read --fallback-manifest '{path}': {e}"))?;
    let mut allowed = BTreeSet::new();
    for (line_no, raw) in txt.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let token = line.split_whitespace().next().unwrap_or("");
        let rva = parse_hex_rva(token).map_err(|e| {
            format!("fallback manifest '{path}' line {}: {e}", line_no + 1)
        })?;
        allowed.insert(rva);
    }
    Ok(allowed)
}

fn resolve_load_config_asm() -> Result<PathBuf, String> {
    let candidates = [
        PathBuf::from("frontends/frontend-arm64ec/load-config.S"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../frontends/frontend-arm64ec/load-config.S"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err("could not locate frontends/frontend-arm64ec/load-config.S".to_string())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

#[derive(Debug, Clone)]
enum V2PerfettoTraceMode {
    Off,
    All,
    PgoHot,
    Rvas(BTreeSet<u32>),
}

impl V2PerfettoTraceMode {
    fn should_trace(&self, rva: u32, pgo_hot: Option<&BTreeSet<u32>>) -> bool {
        match self {
            Self::Off => false,
            Self::All => true,
            Self::PgoHot => pgo_hot.map_or(false, |h| h.contains(&rva)),
            Self::Rvas(set) => set.contains(&rva),
        }
    }
}

fn run() -> Result<(), String> {
    let t0 = Instant::now();
    let mut perfetto_compile_trace_path: Option<String> = None;
    let mut v2_perfetto_trace = V2PerfettoTraceMode::Off;
    let mut compile_trace: Option<aot_perfetto::TraceBuffer> = None;
    let args: Vec<String> = std::env::args().collect();
    let mut positional: Vec<&str> = Vec::new();
    let mut shard_size: usize = 1000;
    let mut shard_size_explicit = false;
    let mut shard_bytes: usize = 0;
    let mut shard_bytes_explicit = false;
    let mut jobs: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let mut opt_level: i32 = 2;
    let mut enable_direct_calls = true;
    let mut enable_continuations = true;
    let mut keep_continuations = false;
    let mut cold_thunks = true;
    let mut enable_rcpc2 = false;
    let mut target_profile = TargetProfile::Generic;
    let mut v2_rai_bare_ret = false;
    let mut v2_c86meta = false;
    let mut v2_deopt = false;
    let mut use_aot_jit = false;
    let mut use_v2_ir = false;
    let mut use_v2_native_eh = false;
    let mut v2_max_funcs: Option<usize> = None;
    let mut v2_verify_invariants = std::env::var("CROSS86_V2_VERIFY_INVARIANTS").map_or(false, |v| !v.is_empty() && v != "0");
    let mut v2_fast_abi_cfg = aot_llvm_v2::V2FastAbiConfig::default();
    let mut v2_exclude_rvas: BTreeSet<u32> = BTreeSet::new();
    let mut tso_max_layer: u8 = 4;
    let mut tso_relaxed = false;
    let mut selective_tso_mode = aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off;
    let mut tso_vector_relaxed = false;
    let mut tso_strict_rvas: BTreeSet<u32> = BTreeSet::new();
    let mut tso_dual_st = false;
    let mut tso_aggressive_interproc = false;
    let mut tso_no_loop_unroll = false;
    let mut tso_dual_budget_pct: u32 = 12;
    let mut keep_objs = false;
    let mut strict_no_fallback = false;
    let mut max_fallbacks: Option<usize> = None;
    let mut fallback_manifest_path: Option<String> = None;
    let mut pgo_profile_path: Option<String> = None;
    let mut enable_pic1_cli = false;
    let mut llvm_mingw_override: Option<String> = None;
    let mut stress_deopt_rate: u8 = 0;
    let mut stress_deopt_rva: Option<u32> = None;
    let mut bisect = BisectFilter {
        only_rvas: BTreeSet::new(),
        exclude_rvas: BTreeSet::new(),
        bisect_range: None,
    };

    for a in args.iter().skip(1) {
        if let Some(v) = a.strip_prefix("--shard-size=") {
            shard_size = v.parse().map_err(|_| format!("invalid --shard-size='{v}'"))?;
            shard_size_explicit = true;
        } else if let Some(v) = a.strip_prefix("--shard-bytes=") {
            shard_bytes = v.parse().map_err(|_| format!("invalid --shard-bytes='{v}'"))?;
            shard_bytes_explicit = true;
        } else if let Some(v) = a.strip_prefix("--jobs=") {
            jobs = v
                .parse::<usize>()
                .map_err(|_| format!("invalid --jobs='{v}'"))?
                .max(1);
        } else if let Some(v) = a.strip_prefix("--opt=") {
            opt_level = v.parse().map_err(|_| format!("invalid --opt='{v}'"))?;
        } else if let Some(v) = a.strip_prefix("--llvm-mingw=") {
            llvm_mingw_override = Some(v.to_string());
        } else if a == "--no-direct-calls" {
            enable_direct_calls = false;
        } else if a == "--no-continuations" {
            enable_continuations = false;
        } else if a == "--keep-continuations" {
            keep_continuations = true;
        } else if a == "--no-cold-thunks" {
            cold_thunks = false;
        } else if a == "--rcpc2" {
            enable_rcpc2 = true;
        } else if let Some(p) = a.strip_prefix("--target-profile=") {
            target_profile = TargetProfile::parse(p)?;
        } else if a == "--v2-rai-bare-ret" {
            v2_rai_bare_ret = true;
        } else if a == "--v2-c86meta" {
            v2_c86meta = true;
        } else if a == "--v2-deopt" {
            v2_deopt = true;
            if !v2_c86meta {
                eprintln!("[cross86-aot] note: --v2-deopt requires .c86meta shape tables; implicitly enabling --v2-c86meta");
                v2_c86meta = true;
            }
        } else if a == "--aot-jit" || a == "--backend=aot-jit" {
            use_aot_jit = true;
            use_v2_ir = false;
        } else if a == "--backend=llvm" {
            use_aot_jit = false;
            use_v2_ir = false;
        } else if let Some(l) = a.strip_prefix("--tso-layer=") {
            tso_max_layer = l.parse::<u8>().unwrap_or(4).clamp(1, 5);
        } else if a == "--tso-relaxed" {
            tso_relaxed = true;
        } else if a == "--tso-dual-st" {
            tso_dual_st = true;
        } else if a == "--tso-aggressive-interproc" {
            tso_aggressive_interproc = true;
        } else if a == "--tso-no-loop-unroll" {
            tso_no_loop_unroll = true;
        } else if let Some(v) = a.strip_prefix("--tso-dual-budget-pct=") {
            tso_dual_budget_pct = v
                .parse::<u32>()
                .map_err(|_| format!("invalid --tso-dual-budget-pct='{v}'"))?
                .min(100);
        } else if let Some(m) = a.strip_prefix("--tso-mode=") {
            match m.to_ascii_lowercase().as_str() {
                "relaxed" | "none" | "off" => {
                    tso_relaxed = true;
                    selective_tso_mode = aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off;
                }
                "strict" | "acqrel" | "tso" => {
                    tso_relaxed = false;
                    selective_tso_mode = aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off;
                }
                "selective" | "smart" => {
                    tso_relaxed = false;
                    selective_tso_mode = aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Selective;
                }
                "selective-store-release" | "selective-half" => {
                    tso_relaxed = false;
                    selective_tso_mode = aot_x86_ir::passes::tso_classify::SelectiveTsoMode::SelectiveStoreRelease;
                }
                _ => return Err(format!("invalid --tso-mode='{m}' (expected strict|relaxed|selective|selective-store-release)")),
            }
        } else if a == "--tso-vector-relaxed" {
            tso_vector_relaxed = true;
        } else if let Some(raw) = a.strip_prefix("--tso-strict-rva=") {
            for tok in raw.split(',').filter(|t| !t.trim().is_empty()) {
                tso_strict_rvas.insert(parse_hex_rva(tok)?);
            }
        } else if a == "--backend=v2" {
            use_aot_jit = false;
            use_v2_ir = true;
        } else if a == "--v2-native-eh" {
            use_v2_native_eh = true;
        } else if a == "--v2-verify-invariants" {
            v2_verify_invariants = true;
        } else if a == "--v2-no-clobbers-state-fast" {
            v2_fast_abi_cfg.allow_clobbers_state = false;
        } else if a == "--v2-no-tailjump-fast" {
            v2_fast_abi_cfg.allow_tail_jump = false;
        } else if let Some(v) = a.strip_prefix("--v2-fast-limit=") {
            v2_fast_abi_cfg.max_active_callees = Some(v.parse().map_err(|_| format!("invalid --v2-fast-limit='{v}'"))?);
        } else if let Some(v) = a.strip_prefix("--v2-max-funcs=") {
            v2_max_funcs = Some(v.parse().map_err(|_| format!("invalid --v2-max-funcs='{v}'"))?);
        } else if let Some(v) = a.strip_prefix("--v2-exclude-rva=") {
            for rva in parse_rva_list(v)? { v2_exclude_rvas.insert(rva); }
        } else if a == "--keep-objs" {
            keep_objs = true;
        } else if a == "--strict-no-fallback" {
            strict_no_fallback = true;
        } else if let Some(v) = a.strip_prefix("--max-fallbacks=") {
            max_fallbacks = Some(v.parse().map_err(|_| format!("invalid --max-fallbacks='{v}'"))?);
        } else if let Some(v) = a.strip_prefix("--pgo-profile=") {
            pgo_profile_path = Some(v.to_string());
        } else if a == "--enable-pic1" {
            enable_pic1_cli = true;
        } else if let Some(v) = a.strip_prefix("--perfetto-compile-trace=") {
            perfetto_compile_trace_path = Some(v.to_string());
        } else if a == "--v2-perfetto-trace" || a == "--v2-perfetto-trace=all" {
            v2_perfetto_trace = V2PerfettoTraceMode::All;
        } else if a == "--v2-perfetto-trace=pgo" {
            v2_perfetto_trace = V2PerfettoTraceMode::PgoHot;
        } else if let Some(v) = a.strip_prefix("--v2-perfetto-trace=") {
            let mut set = BTreeSet::new();
            for rva in parse_rva_list(v)? {
                set.insert(rva);
            }
            v2_perfetto_trace = V2PerfettoTraceMode::Rvas(set);
        } else if let Some(v) = a.strip_prefix("--fallback-manifest=") {
            fallback_manifest_path = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--only-rva=") {
            for rva in parse_rva_list(v)? {
                bisect.only_rvas.insert(rva);
            }
        } else if let Some(v) = a.strip_prefix("--exclude-rva=") {
            for rva in parse_rva_list(v)? {
                bisect.exclude_rvas.insert(rva);
            }
        } else if let Some(v) = a.strip_prefix("--bisect-range=") {
            bisect.bisect_range = Some(parse_rva_range(v)?);
        } else if let Some(v) = a.strip_prefix("--stress-deopt-rate=") {
            stress_deopt_rate = v.parse::<u8>().map_err(|_| format!("invalid --stress-deopt-rate='{v}' (0..=100)"))?.min(100);
        } else if let Some(v) = a.strip_prefix("--stress-deopt-rva=") {
            let rvas = parse_rva_list(v)?;
            stress_deopt_rva = rvas.first().copied();
        } else if a.starts_with("--") {
            return Err(format!("unknown flag '{a}'"));
        } else {
            positional.push(a.as_str());
        }
    }

    if positional.len() < 2 {
        return Err(
            "Usage: cross86_aot [options] <input.exe> <output.aot.dll>\n\
             Required env (or CLI): CROSS86_LLVM_MINGW (or --llvm-mingw=<dir>)\n\
             Fail-loud flags: --strict-no-fallback | --max-fallbacks=N | --fallback-manifest=<path>\n\
             Bisection flags: --only-rva=0x... | --exclude-rva=0x... | --bisect-range=LO..HI"
                .to_string(),
        );
    }

    if (v2_deopt || use_v2_ir) && !keep_continuations {
        enable_continuations = false;
    }
    let input_pe = positional[0];
    let out_dll = positional[1];

    // Phase 0.1: Hermetic toolchain resolution & pinned LLVM 21 + lld-link check.
    let llvm_mingw_dir = toolchain::require_llvm_mingw(llvm_mingw_override.as_deref())?;
    let versions = toolchain::verify_toolchain_versions(&llvm_mingw_dir)?;
    let lld_link = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "lld-link")?;
    let llvm_objdump = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "llvm-objdump")?;
    let arm64ec_clang = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "arm64ec-w64-mingw32-clang")?;
    let load_config_asm = resolve_load_config_asm()?;

    let fallback_manifest = match fallback_manifest_path.as_deref() {
        Some(p) => Some(load_fallback_manifest(p)?),
        None => None,
    };

    let target_triple = "arm64ec-pc-windows-msvc";
    let resolved_isa = target_profile.resolve(
        enable_rcpc2,
        aot_llvm_v2::host_supports_rcpc2(),
        tso_max_layer,
    );
    let effective_rcpc2 = resolved_isa.enable_rcpc2;
    let target_features = resolved_isa.llvm_features;
    let required_isa_flags = resolved_isa.required_meta_flags;

    let out_dll_path = PathBuf::from(out_dll);
    if let Some(parent) = out_dll_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir '{}': {e}", parent.display()))?;
        }
    }

    let pe = PeImage::load(input_pe)?;
    let funcs = pe.build_logical_functions();
    let leaf_funcs = funcs.iter().filter(|f| f.is_leaf_discovered).count();
    let pdata_funcs = funcs.len() - leaf_funcs;
    if use_v2_ir && !shard_size_explicit {
        // Checkpoint v48: Keep small binaries (<=500 funcs and <=512KB guest .text, e.g. CoreMark)
        // in a single LLVM module for whole-program cross-function inlining while sharding large PEs.
        shard_size = 500;
    }
    if use_v2_ir && !shard_bytes_explicit {
        shard_bytes = 524_288; // 512 KB guest .text cap per shard (Unknown #147)
    }
    let total_guest_bytes: usize = funcs.iter().map(function_guest_bytes).sum();
    if perfetto_compile_trace_path.is_some() {
        let mut tb = aot_perfetto::TraceBuffer::with_capacity(65_536);
        tb.register_name(1, "pe_load_and_cfg".to_string());
        tb.register_name(2, "v2_prepass".to_string());
        tb.register_name(3, "shard_clustering_lpt".to_string());
        tb.register_name(4, "meta_obj_emit".to_string());
        tb.register_name(5, "lld_link".to_string());
        tb.register_name(6, "v2_prepass_lift".to_string());
        tb.register_name(7, "v2_prepass_fixpoint".to_string());
        tb.register_name(8, "v2_prepass_tso_classify".to_string());
        let load_end_ns = t0.elapsed().as_nanos() as u64;
        tb.push(aot_perfetto::TraceRecord::new(0, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 1, funcs.len() as u64, 0));
        tb.push(aot_perfetto::TraceRecord::new(load_end_ns, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 1, 0, 0));
        compile_trace = Some(tb);
    }
    let sharded = funcs.len() > shard_size
        || (shard_bytes > 0 && total_guest_bytes > shard_bytes && funcs.len() > 1);
    let backend_name = if use_aot_jit { "aot-jit" } else if use_v2_ir { "v2" } else { "llvm" };
    let effective_relaxed_tso = pe.has_volatile_metadata || tso_relaxed;
    let tso_mode_name = match selective_tso_mode {
        aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Selective => "selective",
        aot_x86_ir::passes::tso_classify::SelectiveTsoMode::SelectiveStoreRelease => "selective-store-release",
        aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off => if tso_relaxed { "relaxed" } else { "strict" },
    };
    eprintln!(
        "=== cross86-aot: loaded {} ({} bytes, {} logical funcs [{} pdata + {} leaf], exports={}, vol_meta={}, tso={}, writable_code={}, backend={}, profile={}, isa_flags=0x{:x} [{}], sharded={}, shard_size={}, shard_bytes={}, jobs={}, triple={}, features='{}', opt=O{}, llvm={}, lld='{}') ===",
        input_pe,
        pe.raw.len(),
        funcs.len(),
        pdata_funcs,
        leaf_funcs,
        pe.export_rvas.len(),
        pe.has_volatile_metadata,
        tso_mode_name,
        pe.has_writable_code_section,
        backend_name,
        target_profile.as_str(),
        required_isa_flags,
        format_required_isa_flags(required_isa_flags),
        sharded,
        shard_size,
        shard_bytes,
        jobs,
        target_triple,
        target_features,
        opt_level,
        versions.llvm_version,
        versions.lld_version
    );

    aot_llvm_sys::init_aarch64();

    let mut entries: Vec<MetaEntry> = Vec::with_capacity(funcs.len());
    let mut native_count = 0usize;
    let mut stub_count = 0usize;
    let mut bisect_excluded_count = 0usize;
    let mut fallback_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut fallback_rvas: Vec<(u32, String)> = Vec::new();
    let mut link_objs: Vec<PathBuf> = Vec::new();
    let mut total_obj_bytes: usize = 0;

    let linkage = if sharded || v2_c86meta || use_aot_jit {
        EmitLinkage::ExternalArm64ec
    } else {
        EmitLinkage::InternalAotDll
    };

    let mut direct_callees: BTreeMap<u64, String> = BTreeMap::new();
    let mut lifted_sbs: BTreeMap<u64, aarch64_ir::SuperBlock> = BTreeMap::new();
    let mut lifted_metas: BTreeMap<u64, SuperBlockMetadata> = BTreeMap::new();
    let mut v2_lifted_ir: BTreeMap<u64, String> = BTreeMap::new();
    let mut v2_lifted_has_deopt: BTreeSet<u64> = BTreeSet::new();
    let mut v2_direct_call_edges: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut v2_intrinsics: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // Unknown #105: Automatically exclude `returns_twice` (`setjmp*`) callers from AOT so
    // `longjmp` never unwinds past an active AOT host frame or resumes at an interior RIP
    // with orphaned host state.
    {
        let rt_iat_rvas = pe.import_iat_rvas_matching(|sym| {
            let low = sym.to_ascii_lowercase();
            low == "setjmp" || low == "_setjmp" || low == "_setjmpex"
                || low == "__intrinsic_setjmp" || low == "__intrinsic_setjmpex"
        });
        if !rt_iat_rvas.is_empty() {
            let mut rt_thunk_rvas: BTreeSet<u32> = BTreeSet::new();
            // Pass 1: find 1-instruction `ff 25 <disp32>` thunks pointing to setjmp* IAT slots.
            for f in &funcs {
                let rva = f.root_rva;
                if let Some(b6) = pe.read_bytes_rva(rva, 6) {
                    if b6[0] == 0xff && b6[1] == 0x25 {
                        let disp = i32::from_le_bytes([b6[2], b6[3], b6[4], b6[5]]) as i64;
                        let target_rva = (rva as i64 + 6 + disp) as u32;
                        if rt_iat_rvas.contains(&target_rva) {
                            rt_thunk_rvas.insert(rva);
                        }
                    }
                }
            }
            // Pass 2: scan functions for `e8 <rel32>` calling a setjmp* thunk or `ff 15 <disp32>` calling IAT directly.
            let mut auto_excluded = 0usize;
            for f in &funcs {
                let rva = f.root_rva;
                if rt_thunk_rvas.contains(&rva) {
                    continue;
                }
                let mut calls_setjmp = false;
                for &(sp_start, sp_end) in &f.spans {
                    let len = sp_end.saturating_sub(sp_start) as usize;
                    let Some(bytes) = pe.read_bytes_rva(sp_start, len) else { continue };
                    for off in 0..bytes.len().saturating_sub(5) {
                        if bytes[off] == 0xe8 && off + 5 <= bytes.len() {
                            let rel = i32::from_le_bytes([bytes[off+1], bytes[off+2], bytes[off+3], bytes[off+4]]) as i64;
                            let target_rva = (sp_start as i64 + off as i64 + 5 + rel) as u32;
                            if rt_thunk_rvas.contains(&target_rva) {
                                calls_setjmp = true;
                                break;
                            }
                        } else if bytes[off] == 0xff && bytes[off + 1] == 0x15 && off + 6 <= bytes.len() {
                            let disp = i32::from_le_bytes([bytes[off+2], bytes[off+3], bytes[off+4], bytes[off+5]]) as i64;
                            let target_rva = (sp_start as i64 + off as i64 + 6 + disp) as u32;
                            if rt_iat_rvas.contains(&target_rva) {
                                calls_setjmp = true;
                                break;
                            }
                        }
                    }
                    if calls_setjmp { break; }
                }
                if calls_setjmp {
                    bisect.exclude_rvas.insert(rva);
                    auto_excluded += 1;
                }
            }
            if auto_excluded > 0 {
                eprintln!(
                    "Auto-excluded {auto_excluded} returns_twice (setjmp*) caller(s) from AOT ({} IAT slots, {} thunks)",
                    rt_iat_rvas.len(),
                    rt_thunk_rvas.len()
                );
            }
        }
    }
    // Unknown #125: Skip pure 6-byte `ff 25 <disp32>` IAT jump stubs from AOT so import
    // calls (`strlen`, `memcpy`, `memset`, etc.) do not pay a wasted `jit_to_aot_thunk`
    // round-trip on every invocation.
    {
        let mut iat_stubs_skipped = 0usize;
        for f in &funcs {
            if is_pure_iat_jmp_stub(&pe, f.root_rva, &f.spans) && bisect.exclude_rvas.insert(f.root_rva) {
                iat_stubs_skipped += 1;
            }
        }
        if iat_stubs_skipped > 0 {
            eprintln!(
                "Auto-excluded {iat_stubs_skipped} pure 6-byte IAT jump stub(s) (ff 25) from AOT"
            );
        }
    }
    let imm_ranges = pe.immutable_va_ranges();
    let v2_rodata_slices: Vec<aot_x86_ir::jump_table::RodataSlice<'_>> = if use_v2_ir && !pe.has_writable_code_section {
        imm_ranges
            .iter()
            .filter_map(|&(va_lo, va_hi)| {
                let rva = va_lo.checked_sub(pe.image_base)? as u32;
                let len = va_hi.saturating_sub(va_lo) as usize;
                let bytes = pe.read_bytes_rva(rva, len)?;
                Some(aot_x86_ir::jump_table::RodataSlice { va: va_lo, bytes })
            })
            .collect()
    } else {
        Vec::new()
    };
    let v2_lift_cfg_opt = if use_v2_ir && !pe.has_writable_code_section {
        let all_pe_vas: BTreeSet<u64> = funcs.iter().map(|f| pe.image_base + f.root_rva as u64).collect();
        Some(aot_x86_ir::lift::LiftConfig {
            rdata_ranges: imm_ranges.clone(),
            known_callees: all_pe_vas,
        })
    } else {
        None
    };
    let v2_tso_cfg_opt = if use_v2_ir && !pe.has_writable_code_section {
        Some(aot_x86_ir::passes::tso_relax::TsoConfig {
            has_volatile_metadata: pe.has_volatile_metadata,
            volatile_meta: if pe.has_volatile_metadata && !pe.volatile_info_ranges.is_empty() {
                Some(aot_x86_ir::passes::tso_relax::VolatileMetaTable {
                    image_base: pe.image_base,
                    access_rvas: pe.volatile_access_rvas.clone(),
                    info_ranges: pe.volatile_info_ranges.clone(),
                })
            } else {
                None
            },
            hardware_tso: false,
            relaxed_tso: tso_relaxed,
            store_release_non_loop_scalars: false,
            vector_relaxed: tso_vector_relaxed,
            disable_loop_unroll: tso_no_loop_unroll,
            max_layer: tso_max_layer,
        })
    } else {
        None
    };
    let mut v2_emit_opts_opt = if use_v2_ir && !pe.has_writable_code_section {
        Some(aot_llvm_v2::EmitOptions {
            triple: target_triple.to_string(),
            cpu: "generic".to_string(),
            features: target_features.to_string(),
            opt_level: opt_level.clamp(0, 3) as u8,
            flush_state_on_deopt: false,
            eh_spec: None,
            external_v2_fast_abi: sharded,
            allow_cross_page_v2_inlining: false,
            param_aligns: BTreeMap::new(),
            allocators: aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default(),
            single_thread_guarded: false,
            inline_state_deopt: !v2_deopt,
            ..Default::default()
        })
    } else {
        None
    };
    let mut v2_fast_callees: BTreeMap<u64, aot_llvm_v2::V2FastCallee> = BTreeMap::new();
    let mut v2_callee_no_escape: BTreeMap<u64, u16> = BTreeMap::new();
    let mut v2_param_private_masks: BTreeMap<u64, u16> = BTreeMap::new();
    let mut v2_selective_strict_vas: BTreeSet<u64> = BTreeSet::new();
    let v2_allocators: aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet = {
        let mut set = aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default();
        let alloc_iat_rvas = pe.import_iat_rvas_matching(
            aot_x86_ir::passes::fresh_alloc_provenance::is_known_fresh_allocator_import,
        );
        for &rva in &alloc_iat_rvas {
            set.iat_vas.insert(pe.image_base + rva as u64);
        }
        if !alloc_iat_rvas.is_empty() {
            for f in &funcs {
                let rva = f.root_rva;
                if let Some(b6) = pe.read_bytes_rva(rva, 6) {
                    if b6[0] == 0xff && b6[1] == 0x25 {
                        let disp = i32::from_le_bytes([b6[2], b6[3], b6[4], b6[5]]) as i64;
                        let target_rva = (rva as i64 + 6 + disp) as u32;
                        if alloc_iat_rvas.contains(&target_rva) {
                            set.thunk_vas.insert(pe.image_base + rva as u64);
                        }
                    }
                }
            }
        }
        if !set.is_empty() {
            eprintln!(
                "[v2] Phase 2A fresh-alloc discovery: {} IAT slot(s), {} thunk(s)",
                set.iat_vas.len(),
                set.thunk_vas.len(),
            );
        }
        set
    };
    let v2_aligned_allocators: aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet = {
        let mut set = aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet::default();
        let alloc_iat_rvas = pe.import_iat_rvas_matching(
            aot_x86_ir::passes::align_provenance::is_16b_aligned_allocator_import,
        );
        for &rva in &alloc_iat_rvas {
            set.iat_vas.insert(pe.image_base + rva as u64);
        }
        if !alloc_iat_rvas.is_empty() {
            for f in &funcs {
                let rva = f.root_rva;
                if let Some(b6) = pe.read_bytes_rva(rva, 6) {
                    if b6[0] == 0xff && b6[1] == 0x25 {
                        let disp = i32::from_le_bytes([b6[2], b6[3], b6[4], b6[5]]) as i64;
                        let target_rva = (rva as i64 + 6 + disp) as u32;
                        if alloc_iat_rvas.contains(&target_rva) {
                            set.thunk_vas.insert(pe.image_base + rva as u64);
                        }
                    }
                }
            }
        }
        set
    };
    let v2_memop_targets: BTreeMap<u64, aot_llvm_v2::InlineMemOp> = {
        let mut map = BTreeMap::new();
        for (op, names) in [
            (aot_llvm_v2::InlineMemOp::Memcpy, &["memcpy"][..]),
            (aot_llvm_v2::InlineMemOp::Memset, &["memset"][..]),
            (aot_llvm_v2::InlineMemOp::Memmove, &["memmove"][..]),
            (aot_llvm_v2::InlineMemOp::Strlen, &["strlen"][..]),
            (aot_llvm_v2::InlineMemOp::Memcmp, &["memcmp"][..]),
            (aot_llvm_v2::InlineMemOp::Strcmp, &["strcmp"][..]),
            (aot_llvm_v2::InlineMemOp::Strchr, &["strchr"][..]),
            (aot_llvm_v2::InlineMemOp::Memchr, &["memchr"][..]),
        ] {
            let iat_rvas = pe.import_iat_rvas_matching(|sym| {
                let low = sym.to_ascii_lowercase();
                names.iter().any(|&n| low == n)
            });
            for &rva in &iat_rvas {
                map.insert(pe.image_base + rva as u64, op);
            }
            if !iat_rvas.is_empty() {
                for f in &funcs {
                    let rva = f.root_rva;
                    if let Some(b6) = pe.read_bytes_rva(rva, 6) {
                        if b6[0] == 0xff && b6[1] == 0x25 {
                            let disp = i32::from_le_bytes([b6[2], b6[3], b6[4], b6[5]]) as i64;
                            let target_rva = (rva as i64 + 6 + disp) as u32;
                            if iat_rvas.contains(&target_rva) {
                                map.insert(pe.image_base + rva as u64, op);
                            }
                        }
                    }
                }
            }
        }
        if !map.is_empty() {
            eprintln!(
                "[v2] Unknown #144 inline memop discovery: {} IAT/thunk target(s)",
                map.len(),
            );
        }
        map
    };
    let v2_inline_memop_set: BTreeSet<u64> = v2_memop_targets.keys().copied().collect();
    let v2_rdata_fn_ptrs: BTreeMap<u64, u64> = if use_v2_ir && !pe.has_writable_code_section {
        let valid_fn_vas: BTreeSet<u64> = funcs
            .iter()
            .map(|f| pe.image_base + f.root_rva as u64)
            .collect();
        let iat_vas: BTreeSet<u64> = pe
            .import_iat_rvas_matching(|_| true)
            .into_iter()
            .map(|rva| pe.image_base + rva as u64)
            .collect();
        let mut map: BTreeMap<u64, u64> = BTreeMap::new();
        for sl in &v2_rodata_slices {
            let align_rem = (sl.va & 7) as usize;
            let start = if align_rem == 0 { 0 } else { 8 - align_rem };
            let mut off = start;
            while off + 8 <= sl.bytes.len() {
                let slot_va = sl.va + off as u64;
                if !iat_vas.contains(&slot_va) {
                    let val = u64::from_le_bytes(sl.bytes[off..off + 8].try_into().unwrap());
                    if valid_fn_vas.contains(&val) {
                        map.insert(slot_va, val);
                    }
                }
                off += 8;
            }
        }
        if !map.is_empty() {
            eprintln!(
                "[v2] P1.2 static .rdata fn-ptr scan: {} immutable slots -> known PE functions (excluded {} IAT slots)",
                map.len(),
                iat_vas.len(),
            );
        }
        map
    } else {
        BTreeMap::new()
    };
    if let Some(ref mut eopts) = v2_emit_opts_opt {
        eopts.allocators = v2_aligned_allocators.clone();
        eopts.memop_targets = v2_memop_targets;
        eopts.tso_memop_fences = !effective_relaxed_tso;
        eopts.external_cpuid_helper = true;
        eopts.enable_pic1 = use_v2_ir && !pe.has_writable_code_section && (pgo_profile_path.is_some() || enable_pic1_cli);
        eopts.verify_invariants = v2_verify_invariants;
        if v2_c86meta && !pe.has_writable_code_section {
            eopts.cross_page_inline_max_bytes = 128;
        }
    }
    let mut v2_external_align_roots = collect_pe_external_alignment_roots(&pe);
    let mut v2_sharded_allowed_rvas: Option<BTreeSet<u32>> = None;
    let mut v2_dual_st_rvas: BTreeSet<u32> = BTreeSet::new();
    let mut v2_lifted_st_ir: BTreeMap<u64, String> = BTreeMap::new();
    let mut v2_ir_weights: BTreeMap<u32, usize> = BTreeMap::new();
    let prepass_trace_start = t0.elapsed().as_nanos() as u64;
    let enable_param_aligns = tso_aggressive_interproc || effective_rcpc2;
    if use_v2_ir && !pe.has_writable_code_section && sharded {
        let pre_t0 = Instant::now();
        let pre_lift_start_ns = t0.elapsed().as_nanos() as u64;
        let v2_lift_cfg = v2_lift_cfg_opt.as_ref().unwrap();
        let _v2_tso_cfg = v2_tso_cfg_opt.as_ref().unwrap();
        let mut summaries: BTreeMap<u64, aot_llvm_v2::FnSummary> = BTreeMap::new();
        let mut allowed_rvas: BTreeSet<u32> = BTreeSet::new();
        let mut dual_st_cands: Vec<aot_llvm_v2::DualStCandidate> = Vec::new();
        let mut sync_summaries: Vec<aot_x86_ir::passes::tso_classify::FunctionSyncSummary> = Vec::new();
        let mut v2_fallback_reasons: BTreeMap<String, usize> = BTreeMap::new();
        let mut v2_sharded_rai_cnt: usize = 0;
        let mut v2_sharded_bare_ret_cnt: usize = 0;
        let max_v2 = v2_max_funcs.unwrap_or(usize::MAX);

        // Phase A3 + Checkpoint v63 (Unknown #200): Parallelize v2 metadata pre-pass across `jobs`
        // threads via std::thread::scope. Sort `eligible_idxs` by descending guest byte size so
        // monster functions start at t=0 (eliminating pre-pass tail stragglers) and steal in
        // chunks of `PREPASS_CHUNK` to cut atomic contention across 50K-function binaries.
        let mut eligible_idxs: Vec<usize> = funcs
            .iter()
            .enumerate()
            .filter_map(|(idx, f)| {
                let root_rva = f.root_rva;
                if !bisect.allows(root_rva) || v2_exclude_rvas.contains(&root_rva) || f.spans.len() > 1 {
                    return None;
                }
                Some(idx)
            })
            .collect();
        eligible_idxs.sort_by(|&a, &b| {
            let span_len = |i: usize| -> u32 {
                let f = &funcs[i];
                let s = f
                    .spans
                    .iter()
                    .find(|&&(beg, _)| beg == f.root_rva)
                    .copied()
                    .unwrap_or(f.spans[0]);
                s.1.saturating_sub(s.0)
            };
            span_len(b).cmp(&span_len(a)).then_with(|| a.cmp(&b))
        });

        enum PrePassOutcome {
            Ok {
                idx: usize,
                root_rva: u32,
                guest_va: u64,
                ir_weight: usize,
                sync_summary: Option<aot_x86_ir::passes::tso_classify::FunctionSyncSummary>,
                rai_safe: bool,
                bare_ret_safe: bool,
                edges: Vec<u32>,
                summary: Result<aot_llvm_v2::FnSummary, aot_llvm_v2::V2FastRejectReason>,
                dual_st_cand: Option<aot_llvm_v2::DualStCandidate>,
                devirt_calls: usize,
            },
            Err {
                idx: usize,
                reason: String,
            },
        }

        let pe_ref = &pe;
        let funcs_ref = &funcs;
        let rodata_ref = &v2_rodata_slices;
        let rdata_fn_ptrs_ref = &v2_rdata_fn_ptrs;
        let _allocs_ref = &v2_allocators;
        let aligned_allocs_ref = &v2_aligned_allocators;
        let num_pre_workers = jobs.min(eligible_idxs.len().max(1)).max(1);
        let next_work = AtomicUsize::new(0);
        let worker_outcomes: Vec<Vec<PrePassOutcome>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_pre_workers)
                .map(|_| {
                    s.spawn(|| {
                        let mut local = Vec::new();
                        let _empty_no_escape: BTreeMap<u64, u16> = BTreeMap::new();
                        // Checkpoint v64 (Unknown #200 Ph2): Guided self-scheduling.
                        // `eligible_idxs` is sorted descending by guest byte size, so claiming
                        // 16 functions at a time from index 0 gave Worker 0 all 16 largest
                        // monster functions at once (regressing `v2_prepass_lift` from 157s to
                        // 224s on KittyToy). Steal 1-by-1 for the top `jobs * 64` largest
                        // functions, then switch to chunk=16 for the small-function tail.
                        const PREPASS_TAIL_CHUNK: usize = 16;
                        let single_cutoff: usize = jobs.saturating_mul(64);
                        loop {
                            let cur = next_work.load(Ordering::Relaxed);
                            if cur >= eligible_idxs.len() {
                                break;
                            }
                            let chunk = if cur < single_cutoff { 1 } else { PREPASS_TAIL_CHUNK };
                            let start = next_work.fetch_add(chunk, Ordering::Relaxed);
                            if start >= eligible_idxs.len() {
                                break;
                            }
                            let end = (start + chunk).min(eligible_idxs.len());
                            for &idx in &eligible_idxs[start..end] {
                            let f = &funcs_ref[idx];
                            let root_rva = f.root_rva;
                            let primary_span = f
                                .spans
                                .iter()
                                .find(|&&(b, _)| b == root_rva)
                                .copied()
                                .unwrap_or(f.spans[0]);
                            let guest_size = primary_span.1.saturating_sub(primary_span.0);
                            let Some(bytes) = pe_ref.read_bytes_rva(primary_span.0, guest_size as usize) else {
                                continue;
                            };
                            let guest_va = pe_ref.image_base + root_rva as u64;
                            let sym = format!("c86_aot_fn_{root_rva:08x}");
                            match aot_x86_ir::lift::lift_function_with_rodata(
                                &sym,
                                guest_va,
                                bytes,
                                v2_lift_cfg,
                                rodata_ref,
                            ) {
                                Ok(mut v2_fn) => {
                                    let devirt_calls = if !rdata_fn_ptrs_ref.is_empty() {
                                        aot_x86_ir::passes::devirt::devirtualize_rdata_calls(&mut v2_fn, rdata_fn_ptrs_ref)
                                    } else {
                                        0
                                    };
                                    aot_x86_ir::passes::run_pipeline_for_prepass(
                                        &mut v2_fn,
                                        &v2_lift_cfg.rdata_ranges,
                                    );
                                    // Checkpoint v60 (Unknown #189): Super-linear CFG-aware LPT weight
                                    // (`insts + blocks + (blocks * insts) / 16`) tracks LLVM -O2
                                    // regalloc/GVN/LICM cost so switch-heavy monster functions land in
                                    // dedicated light shards instead of creating 2.8x tail stragglers.
                                    // Checkpoint v62 (Unknown #189 Phase 2): Add realistic per-function
                                    // LLVM pass-pipeline floor (+128) and cap the quadratic CFG term at
                                    // 32 * ir_insts so a few mega-functions don't inflate `target_bin_w`
                                    // and pack 1,100+ small functions into a single 66s straggler shard.
                                    // Checkpoint v64 (Unknown #189 Ph4): Keep full `(64, 32)`
                                    // quadratic CFG weighting across all opt levels. v63's 4x
                                    // `-O1` down-scaling under-weighted monster functions whose
                                    // LLVM `-O1` Greedy RA + SelectionDAG + LiveIntervals cost
                                    // stays super-linear, causing 90-92s outliers on KittyToy.
                                    let ir_blocks = v2_fn.blocks.len();
                                    let ir_insts: usize = v2_fn.blocks.iter().map(|b| b.insts.len()).sum();
                                    let quad = (ir_blocks.saturating_mul(ir_insts) / 64)
                                        .min(ir_insts.saturating_mul(32));
                                    let ir_weight: usize = 128usize
                                        .saturating_add(ir_insts)
                                        .saturating_add(ir_blocks.saturating_mul(4))
                                        .saturating_add(quad);
                                    let sync_summary = if selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off {
                                        Some(aot_x86_ir::passes::tso_classify::summarize_function_sync(
                                            &v2_fn,
                                            guest_size,
                                            pe_ref.image_base,
                                            &pe_ref.volatile_info_ranges,
                                        ))
                                    } else {
                                        None
                                    };
                                    let has_normal_ret = v2_fn.blocks.iter().any(|b| matches!(b.term, aot_x86_ir::Terminator::Ret { .. }));
                                    let has_ind_jmp = v2_fn.blocks.iter().any(|b| matches!(b.term, aot_x86_ir::Terminator::Deopt { .. }));
                                    let has_call = v2_fn.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i.op, aot_x86_ir::X86Op::CallDirect { .. } | aot_x86_ir::X86Op::CallExternal { .. })));
                                    let rai_safe = has_normal_ret && !has_ind_jmp;
                                    let bare_ret_safe = rai_safe && !has_call;
                                    let mut edges: Vec<u32> = Vec::new();
                                    for bb in &v2_fn.blocks {
                                        for inst in &bb.insts {
                                            if let aot_x86_ir::X86Op::CallDirect { target_va, .. } = &inst.op {
                                                if *target_va >= pe_ref.image_base {
                                                    let tgt_rva = (*target_va - pe_ref.image_base) as u32;
                                                    if !edges.contains(&tgt_rva) {
                                                        edges.push(tgt_rva);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    let summary = aot_llvm_v2::summarize_v2_fast_callee_with_reason(&v2_fn, sym, aligned_allocs_ref, enable_param_aligns);
                                    let dual_st_cand = if tso_dual_st && !tso_relaxed {
                                        Some(aot_llvm_v2::score_function_for_dual_st(
                                            &v2_fn,
                                            root_rva,
                                            bytes.len() as u32,
                                        ))
                                    } else {
                                        None
                                    };
                                    local.push(PrePassOutcome::Ok {
                                        idx,
                                        root_rva,
                                        guest_va,
                                        ir_weight,
                                        sync_summary,
                                        rai_safe,
                                        bare_ret_safe,
                                        edges,
                                        summary,
                                        dual_st_cand,
                                        devirt_calls,
                                    });
                                }
                                Err(err) => {
                                    let key = format!("{err:?}");
                                    let short = if key.len() > 96 { key[..96].to_string() } else { key };
                                    local.push(PrePassOutcome::Err { idx, reason: short });
                                }
                            }
                            }
                        }
                        local
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("pre-pass worker panicked")).collect()
        });

        let mut flat: Vec<PrePassOutcome> = worker_outcomes.into_iter().flatten().collect();
        let mut prepass_rejects: BTreeMap<aot_llvm_v2::V2FastRejectReason, usize> = BTreeMap::new();
        let mut total_devirt_calls: usize = 0;
        flat.sort_by_key(|o| match o {
            PrePassOutcome::Ok { idx, .. } | PrePassOutcome::Err { idx, .. } => *idx,
        });
        for outcome in flat {
            if allowed_rvas.len() >= max_v2 {
                break;
            }
            match outcome {
                PrePassOutcome::Ok {
                    idx,
                    root_rva,
                    guest_va,
                    ir_weight,
                    sync_summary,
                    rai_safe,
                    bare_ret_safe,
                    edges,
                    summary,
                    dual_st_cand,
                    devirt_calls,
                } => {
                    total_devirt_calls += devirt_calls;
                    allowed_rvas.insert(root_rva);
                    v2_ir_weights.insert(root_rva, ir_weight);
                    if let Some(ss) = sync_summary {
                        sync_summaries.push(ss);
                    }
                    if rai_safe {
                        v2_sharded_rai_cnt += 1;
                        if bare_ret_safe {
                            v2_sharded_bare_ret_cnt += 1;
                        }
                    }
                    if !edges.is_empty() {
                        v2_direct_call_edges.insert(root_rva, edges);
                    }
                    match summary {
                        Ok(s) => {
                            summaries.insert(guest_va, s);
                        }
                        Err(reason) => {
                            *prepass_rejects.entry(reason).or_insert(0) += 1;
                            collect_fallback_callee_targets(&pe, &funcs[idx].spans, &mut v2_external_align_roots);
                        }
                    }
                    if let Some(c) = dual_st_cand {
                        dual_st_cands.push(c);
                    }
                }
                PrePassOutcome::Err { idx, reason } => {
                    collect_fallback_callee_targets(&pe, &funcs[idx].spans, &mut v2_external_align_roots);
                    *v2_fallback_reasons.entry(reason).or_insert(0) += 1;
                }
            }
        }
        for f in &funcs {
            let gva = pe.image_base + f.root_rva as u64;
            if !summaries.contains_key(&gva) {
                collect_fallback_callee_targets(&pe, &f.spans, &mut v2_external_align_roots);
            }
        }
        let pre_fixpoint_start_ns = t0.elapsed().as_nanos() as u64;
        if let Some(tb) = compile_trace.as_mut() {
            tb.push(aot_perfetto::TraceRecord::new(pre_lift_start_ns, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 6, allowed_rvas.len() as u64, 0));
            tb.push(aot_perfetto::TraceRecord::new(pre_fixpoint_start_ns, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 6, 0, 0));
        }
        let summary_cnt = summaries.len();
        // Unknown #153: Compute whole-program no_escape_gprs across ALL summaries
        // (including GuestContext callees > 7 GPRs like ZSTD_execSequenceEnd).
        v2_callee_no_escape = aot_llvm_v2::compute_whole_program_no_escape_gprs(
            &summaries,
            &v2_inline_memop_set,
        );
        if tso_aggressive_interproc {
            v2_param_private_masks = aot_llvm_v2::compute_whole_program_param_private_masks(
                &summaries,
                &v2_callee_no_escape,
                &v2_external_align_roots,
            );
            eprintln!(
                "[v2] Phase C2 interproc param_private (sharded): {}/{} callees with proven thread-private ptr params",
                v2_param_private_masks.len(),
                summary_cnt,
            );
        }
        let (built_fast, mut v2_fast_stats) = aot_llvm_v2::build_v2_fast_callees_with_config(
            summaries,
            &v2_external_align_roots,
            &v2_inline_memop_set,
            enable_param_aligns,
            v2_fast_abi_cfg,
        );
        let pre_fixpoint_end_ns = t0.elapsed().as_nanos() as u64;
        if let Some(tb) = compile_trace.as_mut() {
            tb.push(aot_perfetto::TraceRecord::new(pre_fixpoint_start_ns, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 7, summary_cnt as u64, 0));
            tb.push(aot_perfetto::TraceRecord::new(pre_fixpoint_end_ns, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 7, 0, 0));
        }
        v2_fast_stats.merge_rejects(&prepass_rejects);
        v2_fast_callees = built_fast;
        eprintln!(
            "[v2] _v2fast eligibility (sharded): {}",
            v2_fast_stats.format_summary()
        );
        let v2_param_aligned_cnt = v2_fast_callees
            .values()
            .filter(|c| !c.param_aligns.is_empty())
            .count();
        eprintln!(
            "[v2] Unknown #139 interproc param_align (enabled={enable_param_aligns}, aggressive={tso_aggressive_interproc}): {v2_param_aligned_cnt}/{} _v2fast callees specialized ({} external/address-taken roots pinned UNKNOWN); Unknown #153 whole-program no_escape: {}/{} callees",
            v2_fast_callees.len(),
            v2_external_align_roots.len(),
            v2_callee_no_escape.len(),
            summary_cnt,
        );
        let mut v2_shape_direct = 0usize;
        let mut v2_shape_generic = 0usize;
        for c in v2_fast_callees.values() {
            let mut spec = aot_cfg::FastAbiSpec::default();
            spec.has_normal_return = true;
            spec.param_gprs = c.entry_gprs.iter().map(|g| *g as u8).collect();
            spec.param_xmms = c.entry_xmms.iter().map(|x| x.0).collect();
            spec.ret_gprs = c.out_gprs.iter().map(|g| *g as u8).collect();
            spec.ret_xmms = c.out_xmms.iter().map(|x| x.0).collect();
            let shape = aot_cfg::abi_shape::classify_abi_shape(&spec);
            if shape.shape_id < aot_cfg::abi_shape::SHAPE_ID_GENERIC {
                v2_shape_direct += 1;
            } else {
                v2_shape_generic += 1;
            }
        }
        v2_fast_callees.retain(|_, c| c.is_cross_shard_eligible());
        eprintln!(
            "[v2] sharded streaming metadata pre-pass (Unknown #118/#119): {} v2-eligible, {} summaries -> {} cross-shard _v2fast callees, {} call-edge roots, {} static .rdata devirt calls in {:.2}s (0 IR text retained)",
            allowed_rvas.len(),
            summary_cnt,
            v2_fast_callees.len(),
            v2_direct_call_edges.len(),
            total_devirt_calls,
            pre_t0.elapsed().as_secs_f64(),
        );
        eprintln!(
            "Phase 3.5 v2_rai_bare_ret (v2 sharded): {v2_sharded_rai_cnt}/{} rai_safe, {v2_sharded_bare_ret_cnt}/{} bare_ret_safe",
            allowed_rvas.len(),
            allowed_rvas.len(),
        );
        eprintln!(
            "Phase 3.3 Shapes 0..30 activation (v2 sharded): {v2_shape_direct} direct-shape bodies, {v2_shape_generic} Shape-31 generic"
        );
        if !v2_fallback_reasons.is_empty() {
            let mut reasons_sorted: Vec<(String, usize)> = v2_fallback_reasons.into_iter().collect();
            reasons_sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (reason, cnt) in reasons_sorted.into_iter().take(10) {
                eprintln!("[v2] sharded fallback ({cnt}x): {reason}");
            }
        }
        if tso_dual_st && !tso_relaxed && !dual_st_cands.is_empty() {
            v2_dual_st_rvas = aot_llvm_v2::select_dual_st_rvas(&dual_st_cands, tso_dual_budget_pct, 4);
            eprintln!(
                "[v2] Phase 5 dual-ST selector (sharded): {}/{} hot barrier-dense funcs selected (budget={tso_dual_budget_pct}%)",
                v2_dual_st_rvas.len(),
                dual_st_cands.len(),
            );
        }
        if selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off {
            let pre_tso_start_ns = t0.elapsed().as_nanos() as u64;
            let (classes, st) = aot_x86_ir::passes::tso_classify::classify_whole_program_tso(
                &sync_summaries,
                &tso_strict_rvas,
                pe.image_base,
            );
            for (va, (cls, _)) in &classes {
                if *cls == aot_x86_ir::passes::tso_classify::TsoClass::StrictTso {
                    v2_selective_strict_vas.insert(*va);
                }
            }
            let pct = if st.total_funcs > 0 {
                (st.strict_funcs as f64) * 100.0 / (st.total_funcs as f64)
            } else {
                0.0
            };
            let pre_tso_end_ns = t0.elapsed().as_nanos() as u64;
            if let Some(tb) = compile_trace.as_mut() {
                tb.push(aot_perfetto::TraceRecord::new(pre_tso_start_ns, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 8, st.total_funcs as u64, 0));
                tb.push(aot_perfetto::TraceRecord::new(pre_tso_end_ns, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 8, 0, 0));
            }
            eprintln!(
                "[v2] Phase B1 selective-tso (sharded, mode={tso_mode_name}): {}/{} funcs strict ({pct:.2}%) [atomic={}, spin={}, vol={}, 1hop={}, rva={}], {}/{} relaxed",
                st.strict_funcs, st.total_funcs, st.by_explicit_sync, st.by_spin_loop, st.by_vol_meta, st.by_1hop_helper, st.by_explicit_rva, st.relaxed_funcs, st.total_funcs,
            );
        }
        v2_sharded_allowed_rvas = Some(allowed_rvas);
    }
    if use_v2_ir && !pe.has_writable_code_section && !sharded {
        let v2_lift_cfg = v2_lift_cfg_opt.as_ref().unwrap();
        let v2_tso_cfg = v2_tso_cfg_opt.as_ref().unwrap();
        let v2_emit_opts = v2_emit_opts_opt.as_ref().unwrap();
        let mut v2_fallback_reasons: BTreeMap<String, usize> = BTreeMap::new();
        let mut v2_lifted_rvas: Vec<u32> = Vec::new();
        let mut v2_lifted_fns: Vec<(u32, u64, String, aot_x86_ir::X86Function)> = Vec::new();
        for f in &funcs {
            let root_rva = f.root_rva;
            if !bisect.allows(root_rva) {
                continue;
            }
            if f.spans.len() > 1 {
                *v2_fallback_reasons.entry("multi_span".to_string()).or_insert(0) += 1;
                continue;
            }
            let primary_span = f
                .spans
                .iter()
                .find(|&&(b, _)| b == root_rva)
                .copied()
                .unwrap_or(f.spans[0]);
            let guest_size = primary_span.1.saturating_sub(primary_span.0);
            let Some(bytes) = pe.read_bytes_rva(primary_span.0, guest_size as usize) else {
                *v2_fallback_reasons.entry("read_bytes_oob".to_string()).or_insert(0) += 1;
                continue;
            };
            let guest_va = pe.image_base + root_rva as u64;
            let sym = format!("c86_aot_fn_{root_rva:08x}");
            match aot_x86_ir::lift::lift_function_with_rodata(&sym, guest_va, bytes, v2_lift_cfg, &v2_rodata_slices) {
                Ok(mut v2_fn) => {
                    if !v2_rdata_fn_ptrs.is_empty() {
                        let _ = aot_x86_ir::passes::devirt::devirtualize_rdata_calls(&mut v2_fn, &v2_rdata_fn_ptrs);
                    }
                    aot_x86_ir::passes::run_pipeline_with_full_context(
                        &mut v2_fn,
                        v2_tso_cfg,
                        &BTreeMap::new(),
                        &v2_lift_cfg.rdata_ranges,
                        &v2_allocators,
                    );
                    v2_lifted_fns.push((root_rva, guest_va, sym, v2_fn));
                }
                Err(e) => {
                    let raw = format!("v2_lift:{e:?}");
                    let key = if let Some(pos) = raw.find("rip: ") {
                        if let Some(comma) = raw[pos..].find(", ") {
                            format!("{}{}", &raw[..pos], &raw[pos + comma + 2..])
                        } else {
                            raw
                        }
                    } else {
                        raw
                    };
                    let key = key.chars().take(64).collect::<String>();
                    *v2_fallback_reasons.entry(key).or_insert(0) += 1;
                }
            }
        }
        // Pass 2: Build intra-module v2->v2 fastcc callee table (for single-shard modules)
        // via interprocedural modified/needed register & `needs_state` fixpoint (Unknown #87).
        // Apply --v2-exclude-rva and --v2-max-funcs BEFORE building v2_fast_callees so
        // excluded/capped functions are never referenced as direct _v2fast callees.
        let v2_fast_callees: BTreeMap<u64, aot_llvm_v2::V2FastCallee> = if !sharded {
            let mut ns_summaries: BTreeMap<u64, aot_llvm_v2::FnSummary> = BTreeMap::new();
            for (_, va, sym, f) in v2_lifted_fns
                .iter()
                .filter(|(rva, _, _, _)| !v2_exclude_rvas.contains(rva))
                .take(v2_max_funcs.unwrap_or(usize::MAX))
            {
                if let Some(s) = aot_llvm_v2::summarize_v2_fast_callee_with_allocs(f, sym.as_str(), &v2_aligned_allocators) {
                    ns_summaries.insert(*va, s);
                }
            }
            for f in &funcs {
                let gva = pe.image_base + f.root_rva as u64;
                if !ns_summaries.contains_key(&gva) {
                    collect_fallback_callee_targets(&pe, &f.spans, &mut v2_external_align_roots);
                }
            }
            v2_callee_no_escape = aot_llvm_v2::compute_whole_program_no_escape_gprs(
                &ns_summaries,
                &v2_inline_memop_set,
            );
            let ns_summary_cnt = ns_summaries.len();
            if tso_aggressive_interproc {
                v2_param_private_masks = aot_llvm_v2::compute_whole_program_param_private_masks(
                    &ns_summaries,
                    &v2_callee_no_escape,
                    &v2_external_align_roots,
                );
                eprintln!(
                    "[v2] Phase C2 interproc param_private (non-sharded): {}/{} callees with proven thread-private ptr params",
                    v2_param_private_masks.len(),
                    ns_summary_cnt,
                );
            }
            let (ns_fast, ns_stats) = aot_llvm_v2::build_v2_fast_callees_with_config(
                ns_summaries,
                &v2_external_align_roots,
                &v2_inline_memop_set,
                enable_param_aligns,
                v2_fast_abi_cfg,
            );
            eprintln!(
                "[v2] _v2fast eligibility (non-sharded): {}",
                ns_stats.format_summary()
            );
            ns_fast
        } else {
            BTreeMap::new()
        };
        if !sharded && selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off {
            let sync_summaries: Vec<_> = v2_lifted_fns
                .iter()
                .map(|(rva, _, _, f)| {
                    let gsz = funcs
                        .iter()
                        .find(|pf| pf.root_rva == *rva)
                        .and_then(|pf| pf.spans.first().map(|(b, e)| e.saturating_sub(*b)))
                        .unwrap_or(64);
                    aot_x86_ir::passes::tso_classify::summarize_function_sync(
                        f,
                        gsz,
                        pe.image_base,
                        &pe.volatile_info_ranges,
                    )
                })
                .collect();
            let (classes, st) = aot_x86_ir::passes::tso_classify::classify_whole_program_tso(
                &sync_summaries,
                &tso_strict_rvas,
                pe.image_base,
            );
            for (va, (cls, _)) in &classes {
                if *cls == aot_x86_ir::passes::tso_classify::TsoClass::StrictTso {
                    v2_selective_strict_vas.insert(*va);
                }
            }
            let pct = if st.total_funcs > 0 {
                (st.strict_funcs as f64) * 100.0 / (st.total_funcs as f64)
            } else {
                0.0
            };
            eprintln!(
                "[v2] Phase B1 selective-tso (non-sharded, mode={tso_mode_name}): {}/{} funcs strict ({pct:.2}%) [atomic={}, spin={}, vol={}, 1hop={}, rva={}], {}/{} relaxed",
                st.strict_funcs, st.total_funcs, st.by_explicit_sync, st.by_spin_loop, st.by_vol_meta, st.by_1hop_helper, st.by_explicit_rva, st.relaxed_funcs, st.total_funcs,
            );
        }
        if !sharded && (!v2_callee_no_escape.is_empty() || !v2_param_private_masks.is_empty() || selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off) {
            for (_, guest_va, _, v2_fn) in &mut v2_lifted_fns {
                let pmask = v2_param_private_masks.get(guest_va).copied().unwrap_or(0);
                if !v2_callee_no_escape.is_empty() || pmask != 0 {
                    aot_x86_ir::passes::stack_provenance::run_with_callees_and_private_params(v2_fn, &v2_callee_no_escape, pmask);
                    aot_x86_ir::passes::fresh_alloc_provenance::run(v2_fn, &v2_allocators, &v2_callee_no_escape);
                }
                let mut fn_tcfg = v2_tso_cfg.clone();
                if selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off {
                    let is_strict = v2_selective_strict_vas.contains(guest_va);
                    fn_tcfg.relaxed_tso = !is_strict;
                    fn_tcfg.store_release_non_loop_scalars = !is_strict
                        && selective_tso_mode == aot_x86_ir::passes::tso_classify::SelectiveTsoMode::SelectiveStoreRelease;
                }
                aot_x86_ir::passes::tso_relax::run(v2_fn, &fn_tcfg);
            }
        }
        let active_v2_fns: Vec<&(u32, u64, String, aot_x86_ir::X86Function)> = v2_lifted_fns
            .iter()
            .filter(|(rva, _, _, _)| !v2_exclude_rvas.contains(rva))
            .take(v2_max_funcs.unwrap_or(usize::MAX))
            .collect();
        if tso_dual_st && !tso_relaxed {
            let mut cands = Vec::with_capacity(active_v2_fns.len());
            for (rva, _, _, f) in &active_v2_fns {
                let gsz = funcs
                    .iter()
                    .find(|pf| pf.root_rva == *rva)
                    .and_then(|pf| pf.spans.first().map(|(b, e)| e.saturating_sub(*b)))
                    .unwrap_or(64);
                cands.push(aot_llvm_v2::score_function_for_dual_st(f, *rva, gsz));
            }
            v2_dual_st_rvas = aot_llvm_v2::select_dual_st_rvas(&cands, tso_dual_budget_pct, 4);
            eprintln!(
                "[v2] Phase 5 dual-ST selector (non-sharded): {}/{} hot barrier-dense funcs selected (budget={tso_dual_budget_pct}%)",
                v2_dual_st_rvas.len(),
                cands.len(),
            );
        }
        let (eh_audit, eh_parsed_map) = aot_cfg::eh_lsda::parse_all_pe_eh(&pe);
        let mut v2_eh_specs: BTreeMap<u32, aot_llvm_v2::EhSpec> = BTreeMap::new();
        if use_v2_native_eh && eh_audit.eh_annotated > 0 {
            for (beg_rva, parsed) in &eh_parsed_map {
                let personality = match parsed.personality {
                    aot_cfg::eh_lsda::PersonalityKind::GxxPersonalitySeh0 => aot_llvm_v2::EhPersonality::GxxSeh0,
                    aot_cfg::eh_lsda::PersonalityKind::CSpecificHandler => aot_llvm_v2::EhPersonality::CSpecificHandler,
                    aot_cfg::eh_lsda::PersonalityKind::CxxFrameHandler3 => aot_llvm_v2::EhPersonality::CxxFrameHandler3,
                    aot_cfg::eh_lsda::PersonalityKind::CxxFrameHandler4 => aot_llvm_v2::EhPersonality::CxxFrameHandler4,
                    aot_cfg::eh_lsda::PersonalityKind::Unknown(_) => continue,
                };
                let call_sites = parsed
                    .call_sites
                    .iter()
                    .filter(|cs| cs.landing_pad_rva != 0)
                    .map(|cs| aot_llvm_v2::EhCallSiteSpec {
                        try_start_va: pe.image_base + cs.try_start_rva as u64,
                        try_end_va: pe.image_base + cs.try_end_rva as u64,
                        landing_pad_va: pe.image_base + cs.landing_pad_rva as u64,
                        is_cleanup_only: cs.is_cleanup_only,
                    })
                    .collect();
                v2_eh_specs.insert(
                    *beg_rva,
                    aot_llvm_v2::EhSpec {
                        personality,
                        call_sites,
                    },
                );
            }
        }
        if eh_audit.eh_annotated > 0 {
            eprintln!(
                "[v2] EH LSDA audit: {}/{} EH funcs parsed ({} call sites; native-eh={}, attached={})",
                eh_audit.parsed_ok,
                eh_audit.eh_annotated,
                eh_audit.total_call_sites,
                use_v2_native_eh,
                v2_eh_specs.len()
            );
        }
        for (root_rva, guest_va, sym, v2_fn) in active_v2_fns {
            for b in &v2_fn.blocks {
                for inst in &b.insts {
                    if let aot_x86_ir::X86Op::CallDirect { target_va, .. } = &inst.op {
                        if v2_fast_callees.contains_key(target_va) && *target_va >= pe.image_base {
                            let callee_rva = (*target_va - pe.image_base) as u32;
                            v2_direct_call_edges.entry(callee_rva).or_default().push(*root_rva);
                        }
                    }
                }
            }
            let mut fn_emit_opts = if let Some(spec) = v2_eh_specs.get(root_rva) {
                let mut opts = v2_emit_opts.clone();
                opts.eh_spec = Some(spec.clone());
                opts
            } else {
                v2_emit_opts.clone()
            };
            if v2_perfetto_trace.should_trace(*root_rva, None) {
                fn_emit_opts.perfetto_trace_rva = Some(*root_rva);
            }
            match aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                v2_fn,
                sym,
                &fn_emit_opts,
                true,
                &v2_fast_callees,
            ) {
                Ok((fn_ir, intrinsics, needs_deopt)) => {
                    if needs_deopt && !v2_deopt {
                        *v2_fallback_reasons.entry("needs_deopt_decl".to_string()).or_insert(0) += 1;
                    } else {
                        v2_lifted_ir.insert(*guest_va, fn_ir);
                        if needs_deopt {
                            v2_lifted_has_deopt.insert(*guest_va);
                        }
                        v2_intrinsics.extend(intrinsics);
                        v2_lifted_rvas.push(*root_rva);
                        if v2_dual_st_rvas.contains(root_rva) {
                            let mut st_fn = v2_fn.clone();
                            let mut st_tso_cfg = v2_tso_cfg.clone();
                            st_tso_cfg.relaxed_tso = true;
                            aot_x86_ir::passes::tso_relax::run(&mut st_fn, &st_tso_cfg);
                            let mut st_opts = fn_emit_opts.clone();
                            st_opts.single_thread_guarded = true;
                            let st_sym = format!("{sym}_st");
                            if let Ok((st_ir, st_intrs, st_needs_deopt)) =
                                aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                                    &st_fn,
                                    &st_sym,
                                    &st_opts,
                                    true,
                                    &v2_fast_callees,
                                )
                            {
                                if !st_needs_deopt || v2_deopt {
                                    v2_lifted_st_ir.insert(*guest_va, st_ir);
                                    if st_needs_deopt {
                                        v2_lifted_has_deopt.insert(*guest_va);
                                    }
                                    v2_intrinsics.extend(st_intrs);
                                }
                            }
                        }
                    }
                }
                Err(aot_llvm_v2::EmitError::InvariantViolation(msg)) => {
                    return Err(format!("v2 invariant violation in {sym}: {msg}"));
                }
                Err(e) => {
                    let key = format!("v2_emit:{e:?}").chars().take(64).collect::<String>();
                    *v2_fallback_reasons.entry(key).or_insert(0) += 1;
                }
            }
        }
        eprintln!(
            "[v2] lifted {}/{} functions via aot-x86-ir + aot-llvm-v2 ({} fallback to aotv1)",
            v2_lifted_ir.len(),
            funcs.len(),
            funcs.len().saturating_sub(v2_lifted_ir.len())
        );
        if !v2_lifted_rvas.is_empty() {
            let preview: Vec<String> = v2_lifted_rvas.iter().take(12).map(|r| format!("{r:#x}")).collect();
            eprintln!("[v2] lifted RVAs (first 12): {} (last: {:#x})", preview.join(", "), v2_lifted_rvas.last().unwrap());
            if let Ok(dump_str) = std::env::var("CROSS86_V2_DUMP_RVA") {
                if let Ok(dump_rva) = u32::from_str_radix(dump_str.trim_start_matches("0x"), 16) {
                    if let Some(ir) = v2_lifted_ir.get(&(pe.image_base + dump_rva as u64)) {
                        eprintln!("=== V2 IR FOR RVA {dump_rva:#x} ===
{ir}
=== END V2 IR ===");
                    }
                }
            }
        }
        let mut reasons_sorted: Vec<_> = v2_fallback_reasons.into_iter().collect();
        reasons_sorted.sort_by(|a, b| b.1.cmp(&a.1));
        for (reason, cnt) in reasons_sorted.into_iter().take(12) {
            eprintln!("[v2] fallback ({cnt}x): {reason}");
        }
    }
    if !use_aot_jit && enable_direct_calls && !pe.has_writable_code_section && !(use_v2_ir && sharded) {
        for f in &funcs {
            let root_rva = f.root_rva;
            if !bisect.allows(root_rva) {
                continue;
            }
            if v2_lifted_ir.contains_key(&(pe.image_base + root_rva as u64)) {
                continue;
            }
            if let Ok(lf) = aot_cfg::lift_pe_function(&pe, f, effective_relaxed_tso) {
                let meta = SuperBlockMetadata::from_lifted(&lf, imm_ranges.clone(), pe.image_base);
                let sb = lf.sb;
                if is_safe_aot_body(&sb) {
                    let sym = format!("c86_aot_fn_{root_rva:08x}");
                    let single_spec = aot_cfg::compute_single_fn_fast_abi(&sb);
                    if translate_superblock_with_meta(
                        &sym,
                        &sb,
                        TranslateOptions {
                            has_volatile_metadata: effective_relaxed_tso,
                            linkage,
                            omit_declarations: true,
                            noinline_thunk_call: false,
                            enable_continuations: false,
                            cold_thunks: false,
                            external_fast_abi: sharded,
                            stress_deopt_rate,
                            stress_deopt_rva,
                            v2_rai_bare_ret: false,
                            v2_deopt,
                            omit_outer_thunk: false,
                        },
                        &single_spec,
                        None,
                        &meta,
                    )
                    .is_ok()
                    {
                        let va = pe.image_base + root_rva as u64;
                        direct_callees.insert(va, sym);
                        lifted_sbs.insert(va, sb);
                        lifted_metas.insert(va, meta);
                    }
                }
            }
        }
    }
    let sb_refs: BTreeMap<u64, &aarch64_ir::SuperBlock> =
        lifted_sbs.iter().map(|(&k, v)| (k, v)).collect();
    // Checkpoint v60 (Unknown #189): Skip v1 .pdata CFG-verify and v1 fast-ABI computation when
    // `lifted_sbs` is empty (the standard v2 sharded path), avoiding wasted single-threaded
    // disassembly across 50k+ functions (KittyToy).
    let mut fast_specs = if !sb_refs.is_empty() {
        let (verified_pdata, pdata_stats) = aot_cfg::verify_all_pe_pdata(&pe);
        eprintln!(
            "Phase 3.2 .pdata CFG-verify: {}/{} root verified ({} chained skipped, {} with callee-saved restores, {} mismatches)",
            pdata_stats.verified_ok,
            pdata_stats.root_entries,
            pdata_stats.chained_subregions,
            pdata_stats.verified_with_saves,
            pdata_stats.mismatches.len(),
        );
        for err in pdata_stats.mismatches.iter().take(5) {
            eprintln!("  .pdata mismatch (falling back safely): {:?}", err);
        }
        aot_cfg::compute_module_fast_abi_with_pdata(
            &sb_refs,
            pe.image_base,
            Some(&verified_pdata),
        )
    } else {
        BTreeMap::new()
    };
    if v2_rai_bare_ret || v2_deopt {
        aot_cfg::propagate_rai_bare_ret(&pe, &sb_refs, &mut fast_specs);
        let rai_cnt = fast_specs.values().filter(|s| s.rai_safe).count();
        let bare_cnt = fast_specs.values().filter(|s| s.bare_ret_safe).count();
        eprintln!(
            "Phase 3.5 v2_rai_bare_ret: {rai_cnt}/{} rai_safe, {bare_cnt}/{} bare_ret_safe",
            fast_specs.len(),
            fast_specs.len()
        );
    }
    let mut fn_shape_ids: BTreeMap<u64, (u8, u16)> = BTreeMap::new();
    if v2_deopt && v2_c86meta {
        let mut shape_direct_cnt = 0usize;
        let mut shape_generic_cnt = 0usize;
        for (&va, spec) in fast_specs.iter_mut() {
            let has_cont = if enable_continuations && spec.needs_ctx_ptr {
                lifted_sbs.get(&va).is_some_and(|sb| !extract_post_call_continuations(sb, None).is_empty())
            } else {
                false
            };
            let shape = aot_cfg::abi_shape::classify_abi_shape(spec);
            if spec.has_normal_return
                && !spec.reads_flags_live_in
                && !has_cont
                && shape.shape_id < aot_cfg::abi_shape::SHAPE_ID_GENERIC
            {
                spec.needs_ctx_ptr = true;
                spec.param_gprs = (0u8..16).filter(|&r| (shape.param_gprs & (1u16 << r)) != 0).collect();
                spec.param_xmms = (0u8..16).filter(|&r| (shape.param_xmms & (1u16 << r)) != 0).collect();
                spec.ret_gprs = (0u8..16).filter(|&r| (shape.ret_gprs & (1u16 << r)) != 0).collect();
                spec.ret_xmms = (0u8..16).filter(|&r| (shape.ret_xmms & (1u16 << r)) != 0).collect();
                spec.local_ssa_gprs |= shape.param_gprs | shape.ret_gprs;
                spec.local_ssa_xmms |= shape.param_xmms | shape.ret_xmms;
                fn_shape_ids.insert(va, (shape.shape_id, shape.param_ret_desc));
                shape_direct_cnt += 1;
            } else {
                fn_shape_ids.insert(va, (aot_cfg::abi_shape::SHAPE_ID_GENERIC, 0));
                shape_generic_cnt += 1;
            }
        }
        eprintln!(
            "Phase 3.3 Shapes 0..30 activation: {shape_direct_cnt} direct-shape bodies (0 outer thunks), {shape_generic_cnt} Shape-31 generic"
        );
    }
    let fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = fast_specs
        .iter()
        .filter_map(|(&va, spec)| {
            direct_callees
                .get(&va)
                .map(|sym| (va, (sym.clone(), spec.clone())))
        })
        .collect();
    if !fast_callees.is_empty() {
        eprintln!(
            "M5 Dual-Entry Fast-ABI: {}/{} native functions specialized (zero full-context spill/unspill)",
            fast_callees.len(),
            direct_callees.len()
        );
    }
    let sym_to_fast_spec: BTreeMap<String, aot_cfg::FastAbiSpec> = fast_callees
        .values()
        .map(|(sym, spec)| (sym.clone(), spec.clone()))
        .collect();

    let (pgo_raw_weights, pgo_hot_rvas): (Option<BTreeMap<u32, u64>>, Option<BTreeSet<u32>>) =
        if let Some(ref ppath) = pgo_profile_path {
            let raw_hits = parse_pgo_profile_file(ppath)?;
            let mut hot: BTreeSet<u32> = raw_hits.keys().copied().collect();
            // Expand hot set by 1-hop direct call edges (caller->callee and reverse) so hot
            // callers' callees stay at full -O2 and receive inlinehint.
            let seed: Vec<u32> = hot.iter().copied().collect();
            for (&src_rva, dsts) in &v2_direct_call_edges {
                if seed.contains(&src_rva) {
                    hot.extend(dsts.iter().copied());
                } else if dsts.iter().any(|c| seed.contains(c)) {
                    hot.insert(src_rva);
                }
            }
            eprintln!(
                "[pgo] loaded --pgo-profile='{}': {} raw hot RVAs -> {} hot RVAs after 1-hop expansion (cold shards compile at -O1)",
                ppath,
                raw_hits.len(),
                hot.len(),
            );
            (Some(raw_hits), Some(hot))
        } else {
            (None, None)
        };
    let cluster_trace_start = t0.elapsed().as_nanos() as u64;
    if let Some(tb) = compile_trace.as_mut() {
        tb.push(aot_perfetto::TraceRecord::new(prepass_trace_start, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 2, 0, 0));
        tb.push(aot_perfetto::TraceRecord::new(cluster_trace_start, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 2, 0, 0));
    }
    let chunks: Vec<Vec<aot_cfg::FunctionSpanSet>> = if sharded && use_v2_ir {
        let ch = partition_shards_lpt(
            &funcs,
            &v2_ir_weights,
            &v2_direct_call_edges,
            pgo_raw_weights.as_ref(),
            shard_size,
            shard_bytes,
            jobs,
            &bisect,
        );
        if !v2_direct_call_edges.is_empty() && ch.len() > 1 {
            let mut rva_shard: BTreeMap<u32, usize> = BTreeMap::new();
            for (si, sh) in ch.iter().enumerate() {
                for f in sh {
                    rva_shard.insert(f.root_rva, si);
                }
            }
            let mut total_edges = 0usize;
            let mut intra_edges = 0usize;
            for (&src, dsts) in &v2_direct_call_edges {
                if let Some(&s_src) = rva_shard.get(&src) {
                    for &dst in dsts {
                        if let Some(&s_dst) = rva_shard.get(&dst) {
                            total_edges += 1;
                            if s_src == s_dst {
                                intra_edges += 1;
                            }
                        }
                    }
                }
            }
            if total_edges > 0 {
                eprintln!(
                    "[v2] P1.3/P1.4 shard call-graph affinity: {intra_edges}/{total_edges} ({:.1}%) direct call edges intra-shard across {} shards (pgo={})",
                    (intra_edges as f64) * 100.0 / (total_edges as f64),
                    ch.len(),
                    pgo_raw_weights.is_some(),
                );
            }
        }
        ch
    } else {
        partition_shards(&funcs, shard_size, shard_bytes, &bisect)
            .into_iter()
            .map(|sl| sl.to_vec())
            .collect()
    };
    let num_shards = chunks.len();
    if let Some(tb) = compile_trace.as_mut() {
        let cluster_end = t0.elapsed().as_nanos() as u64;
        tb.push(aot_perfetto::TraceRecord::new(cluster_trace_start, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 3, num_shards as u64, 0));
        tb.push(aot_perfetto::TraceRecord::new(cluster_end, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 3, 0, 0));
    }
    let ctx = ShardCompileContext {
        input_pe,
        pe: &pe,
        imm_ranges: &imm_ranges,
        lifted_sbs: &lifted_sbs,
        lifted_metas: &lifted_metas,
        v2_lifted_ir: &v2_lifted_ir,
        v2_lifted_has_deopt: &v2_lifted_has_deopt,
        v2_lifted_st_ir: &v2_lifted_st_ir,
        v2_dual_st_rvas: &v2_dual_st_rvas,
        selective_tso_mode,
        v2_selective_strict_vas: &v2_selective_strict_vas,
        v2_intrinsics: &v2_intrinsics,
        v2_direct_call_edges: &v2_direct_call_edges,
        v2_lift_cfg: v2_lift_cfg_opt.as_ref(),
        v2_rodata_slices: &v2_rodata_slices,
        v2_rdata_fn_ptrs: &v2_rdata_fn_ptrs,
        v2_tso_cfg: v2_tso_cfg_opt.as_ref(),
        v2_emit_opts: v2_emit_opts_opt.as_ref(),
        v2_fast_callees: &v2_fast_callees,
        v2_callee_no_escape: &v2_callee_no_escape,
        v2_param_private_masks: &v2_param_private_masks,
        v2_allocators: &v2_allocators,
        v2_sharded_allowed_rvas: v2_sharded_allowed_rvas.as_ref(),
        fast_specs: &fast_specs,
        fast_callees: &fast_callees,
        sym_to_fast_spec: &sym_to_fast_spec,
        bisect: &bisect,
        linkage,
        sharded,
        v2_perfetto_trace: &v2_perfetto_trace,
        compile_t0: t0,
        num_shards,
        target_triple,
        target_features,
        opt_level,
        pgo_hot_rvas: pgo_hot_rvas.as_ref(),
        enable_continuations,
        cold_thunks,
        stress_deopt_rate,
        stress_deopt_rva,
        v2_rai_bare_ret,
        v2_c86meta,
        v2_deopt,
        use_v2_ir,
        fn_shape_ids: &fn_shape_ids,
        use_aot_jit,
        effective_relaxed_tso,
        tso_relaxed,
        required_isa_flags,
        enable_rcpc2: effective_rcpc2,
        arm64ec_clang: &arm64ec_clang,
        out_dll_path: &out_dll_path,
    };

    let shard_outputs: Vec<ShardOutput> = if sharded && num_shards > 1 && jobs > 1 {
        let num_workers = jobs.min(num_shards);
        let next_idx = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);
        let worker_results: Vec<Vec<(usize, Result<ShardOutput, String>)>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..num_workers)
                    .map(|_| {
                        s.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let shard_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if shard_idx >= num_shards {
                                    break;
                                }
                                let res = compile_shard(&ctx, shard_idx, &chunks[shard_idx]);
                                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                                if done % 10 == 0 || done == num_shards {
                                    eprintln!(
                                        "  [shard {done}/{num_shards}] elapsed={:.1}s",
                                        t0.elapsed().as_secs_f64()
                                    );
                                }
                                local.push((shard_idx, res));
                            }
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(v) => v,
                        Err(_) => vec![(0, Err("shard worker thread panicked".to_string()))],
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<ShardOutput>> = (0..num_shards).map(|_| None).collect();
        for batch in worker_results {
            for (idx, res) in batch {
                ordered[idx] = Some(res?);
            }
        }
        ordered
            .into_iter()
            .enumerate()
            .map(|(idx, item)| {
                item.ok_or_else(|| format!("invariant violation: missing output for shard {idx}"))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let mut outs = Vec::with_capacity(num_shards);
        for (shard_idx, chunk) in chunks.iter().enumerate() {
            let out = compile_shard(&ctx, shard_idx, chunk)?;
            if sharded && ((shard_idx + 1) % 10 == 0 || shard_idx + 1 == num_shards) {
                eprintln!(
                    "  [shard {}/{}] elapsed={:.1}s",
                    shard_idx + 1,
                    num_shards,
                    t0.elapsed().as_secs_f64()
                );
            }
            outs.push(out);
        }
        outs
    };

    if num_shards > 1 {
        let mut by_time: Vec<(usize, f64, usize, usize, u32, u32)> = shard_outputs
            .iter()
            .map(|o| (o.shard_idx, o.elapsed_secs, o.native_count, o.obj_bytes_len, o.first_rva, o.last_rva))
            .collect();
        by_time.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!("[shard-profile] top slowest shards (of {num_shards}):");
        for (idx, secs, nat, bytes, lo, hi) in by_time.into_iter().take(5) {
            eprintln!("  shard #{idx:03} ({lo:#x}..{hi:#x}): {secs:.2}s, {nat} native, {bytes} obj bytes");
        }
    }
    if let Some(tb) = compile_trace.as_mut() {
        for out in &shard_outputs {
            let sid = 1000u32 + out.shard_idx as u32;
            tb.register_name(sid, format!("shard_{:03}", out.shard_idx));
            tb.push(aot_perfetto::TraceRecord::new(
                out.start_ns,
                out.worker_tid,
                aot_perfetto::RecordKind::SliceBegin,
                aot_perfetto::TraceCategory::CompilePhase,
                sid,
                out.native_count as u64,
                out.obj_bytes_len as u64,
            ));
            tb.push(aot_perfetto::TraceRecord::new(
                out.end_ns,
                out.worker_tid,
                aot_perfetto::RecordKind::SliceEnd,
                aot_perfetto::TraceCategory::CompilePhase,
                sid,
                0,
                0,
            ));
        }
    }
    for out in shard_outputs {
        native_count += out.native_count;
        stub_count += out.stub_count;
        bisect_excluded_count += out.bisect_excluded_count;
        total_obj_bytes += out.obj_bytes_len;
        if let Some(obj_path) = out.obj_path {
            link_objs.push(obj_path);
        }
        entries.extend(out.entries);
        for (k, v) in out.fallback_reasons {
            *fallback_reasons.entry(k).or_insert(0) += v;
        }
        fallback_rvas.extend(out.fallback_rvas);
    }

    // Phase 0.2: Enforce fallback governance before linking.
    if !fallback_reasons.is_empty() {
        let mut sorted: Vec<_> = fallback_reasons.iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(a.1));
        eprintln!("Top fallback reasons ({stub_count} total fallbacks):");
        for (k, v) in sorted.iter().take(15) {
            eprintln!("  {:4}x  {}", v, k);
        }
    }
    if strict_no_fallback && stub_count > 0 {
        return Err(format!(
            "--strict-no-fallback violated: {stub_count} function(s) fell back to JIT (first: {:#x} {})",
            fallback_rvas[0].0, fallback_rvas[0].1
        ));
    }
    if let Some(limit) = max_fallbacks {
        if stub_count > limit {
            return Err(format!(
                "--max-fallbacks={limit} violated: {stub_count} function(s) fell back to JIT"
            ));
        }
    }
    if let Some(allowed) = &fallback_manifest {
        let unexpected: Vec<&(u32, String)> = fallback_rvas
            .iter()
            .filter(|(rva, _)| !allowed.contains(rva))
            .collect();
        if !unexpected.is_empty() {
            let sample: Vec<String> = unexpected
                .iter()
                .take(10)
                .map(|(rva, reason)| format!("{rva:#x} ({reason})"))
                .collect();
            return Err(format!(
                "--fallback-manifest violated: {} unexpected fallback RVA(s): {}",
                unexpected.len(),
                sample.join(", ")
            ));
        }
    }
    if bisect.is_active() {
        eprintln!(
            "Bisect filter active: native={} bisect_excluded={} fallbacks={}",
            native_count, bisect_excluded_count, stub_count
        );
    }

    if sharded || use_aot_jit {
        dedup_and_sort_meta_entries(&mut entries);
        let mut meta_ir = String::new();
        writeln!(meta_ir, "; cross86-aot ARM64EC metadata module for {input_pe}").unwrap();
        writeln!(meta_ir, "target triple = \"{target_triple}\"\n").unwrap();
        emit_meta_sections(
            &mut meta_ir,
            &pe,
            &entries,
            true,
            required_isa_flags,
            tso_relaxed,
            v2_c86meta,
            v2_deopt,
            v2_deopt || use_v2_ir,
            &v2_direct_call_edges,
        );
        let compile_out = aot_llvm_sys::compile_ir_ex(
            &meta_ir,
            target_triple,
            "generic",
            "",
            opt_level.max(2),
            pe.has_volatile_metadata,
            false,
        )
        .map_err(|e| format!("LLVM 21 compilation of metadata module failed: {e}"))?;
        let meta_obj = out_dll_path.with_extension("meta.obj");
        total_obj_bytes += compile_out.object_bytes.len();
        fs::write(&meta_obj, &compile_out.object_bytes)
            .map_err(|e| format!("failed to write '{}': {e}", meta_obj.display()))?;
        link_objs.push(meta_obj);
        eprintln!(
            "Compiled {} shards + meta.obj: {} native-translated bodies, {} fallback stubs, {} total functions, {} total obj bytes in {:.2}s",
            link_objs.len() - 1,
            native_count,
            stub_count,
            entries.len(),
            total_obj_bytes,
            t0.elapsed().as_secs_f64()
        );
    }

    // Assemble official ARM64EC _load_config_used + __chpe_metadata
    let lc_obj = out_dll_path.with_extension("load_config.o");
    let lc_st = Command::new(&arm64ec_clang)
        .args(["-c", "-O2"])
        .arg(&load_config_asm)
        .arg("-o")
        .arg(&lc_obj)
        .output()
        .map_err(|e| format!("failed to invoke '{}': {e}", arm64ec_clang.display()))?;
    if !lc_st.status.success() {
        return Err(format!(
            "load-config.S asm failed: {}",
            String::from_utf8_lossy(&lc_st.stderr)
        ));
    }

    let rsp_path = out_dll_path.with_extension("link.rsp");
    let mut rsp = String::new();
    writeln!(rsp, "/machine:arm64ec").unwrap();
    writeln!(rsp, "/dll").unwrap();
    writeln!(rsp, "/noentry").unwrap();
    writeln!(rsp, "/nodefaultlib").unwrap();
    writeln!(rsp, "/opt:noref").unwrap();
    writeln!(rsp, "/out:{}", out_dll_path.display()).unwrap();
    for obj in &link_objs {
        writeln!(rsp, "{}", obj.display()).unwrap();
    }
    writeln!(rsp, "{}", lc_obj.display()).unwrap();

    // Link compiler-rt builtins for 128-bit divide libcalls (#__udivti3/#__divti3, Unknown #27)
    let builtins_out = Command::new(&arm64ec_clang)
        .arg("--print-libgcc-file-name")
        .output()
        .map_err(|e| format!("failed to query compiler-rt builtins path: {e}"))?;
    if !builtins_out.status.success() {
        return Err(format!(
            "arm64ec-w64-mingw32-clang --print-libgcc-file-name failed: {}",
            String::from_utf8_lossy(&builtins_out.stderr)
        ));
    }
    let builtins_path = String::from_utf8_lossy(&builtins_out.stdout)
        .trim()
        .to_string();
    if !builtins_path.is_empty() {
        writeln!(rsp, "{builtins_path}").unwrap();
    }
    if use_v2_native_eh {
        let msvcrt_lib = llvm_mingw_dir.join("aarch64-w64-mingw32/lib/libmsvcrt.a");
        if msvcrt_lib.exists() {
            writeln!(rsp, "{}", msvcrt_lib.display()).unwrap();
        }
    }
    fs::write(&rsp_path, &rsp)
        .map_err(|e| format!("failed to write '{}': {e}", rsp_path.display()))?;

    let link_trace_start = t0.elapsed().as_nanos() as u64;
    let link = Command::new(&lld_link)
        .arg(format!("@{}", rsp_path.display()))
        .output()
        .map_err(|e| format!("failed to invoke '{}': {e}", lld_link.display()))?;

    if !link.status.success() {
        return Err(format!(
            "lld-link FAILED:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        ));
    }

    let dll_len = fs::metadata(&out_dll_path)
        .map_err(|e| format!("lld-link succeeded but '{}' is missing: {e}", out_dll_path.display()))?
        .len();
    if dll_len == 0 {
        return Err(format!("lld-link produced a 0-byte DLL at '{}'", out_dll_path.display()));
    }
    if let Some(tb) = compile_trace.as_mut() {
        let link_end = t0.elapsed().as_nanos() as u64;
        tb.push(aot_perfetto::TraceRecord::new(link_trace_start, 1, aot_perfetto::RecordKind::SliceBegin, aot_perfetto::TraceCategory::CompilePhase, 5, dll_len, 0));
        tb.push(aot_perfetto::TraceRecord::new(link_end, 1, aot_perfetto::RecordKind::SliceEnd, aot_perfetto::TraceCategory::CompilePhase, 5, 0, 0));
    }
    if let (Some(trace_path), Some(tb)) = (&perfetto_compile_trace_path, &compile_trace) {
        let pftrace = tb.serialize_pftrace(1_000_000_000, "cross86-aot-compile", std::process::id());
        fs::write(trace_path, &pftrace)
            .map_err(|e| format!("failed to write --perfetto-compile-trace '{trace_path}': {e}"))?;
        eprintln!(
            "[perfetto] wrote compile trace '{}' ({} events, {} bytes)",
            trace_path,
            tb.len(),
            pftrace.len()
        );
    }
    eprintln!(
        "SUCCESS: Linked {} ({} bytes) with ZERO unresolved symbols in {:.2}s!",
        out_dll_path.display(),
        dll_len,
        t0.elapsed().as_secs_f64()
    );

    if sharded && !keep_objs {
        for obj in &link_objs {
            // INTENTIONAL: best-effort cleanup of intermediate shard objects
            let _ = fs::remove_file(obj);
        }
        // INTENTIONAL: best-effort cleanup of intermediate linker response file & load_config.o
        let _ = fs::remove_file(&rsp_path);
        let _ = fs::remove_file(&lc_obj);
    }

    let objdump = Command::new(&llvm_objdump)
        .args(["-h"])
        .arg(&out_dll_path)
        .output()
        .map_err(|e| format!("failed to run llvm-objdump -h: {e}"))?;
    if !objdump.status.success() {
        return Err(format!(
            "llvm-objdump -h failed: {}",
            String::from_utf8_lossy(&objdump.stderr)
        ));
    }
    println!("{}", String::from_utf8_lossy(&objdump.stdout));
    Ok(())
}

fn dedup_and_sort_meta_entries(entries: &mut Vec<MetaEntry>) {
    entries.sort_by_key(|e| (e.guest_rva, (e.flags & AOT_FLAG_CONTINUATION) != 0));
    entries.dedup_by_key(|e| e.guest_rva);
}

fn emit_meta_sections(
    ir: &mut String,
    pe: &PeImage,
    entries: &[MetaEntry],
    emit_decls: bool,
    required_isa_flags: u32,
    tso_relaxed: bool,
    v2_c86meta: bool,
    v2_deopt: bool,
    emit_ext_call_stub: bool,
    v2_direct_call_edges: &BTreeMap<u32, Vec<u32>>,
) {
    if v2_deopt {
        // Unknown #63: Cross-DLL deopt handler pointer (patched by aot_loader at DLL load time)
        // + 3-instruction unmangled naked tail-call stub (avoids Unknown #61 '#' crash, preserves x30/sp).
        writeln!(ir, "@c86_deopt_handler_ptr = dso_local dllexport global ptr null, align 8\n").unwrap();
        writeln!(ir, "define dso_local void @__c86_deopt_exit(i64 %target_rip) naked noinline cold noreturn uwtable {{").unwrap();
        writeln!(ir, "  call void asm sideeffect \"adrp x16, c86_deopt_handler_ptr\\0Aldr x16, [x16, :lo12:c86_deopt_handler_ptr]\\0Abr x16\", \"\"()").unwrap();
        writeln!(ir, "  unreachable").unwrap();
        writeln!(ir, "}}\n").unwrap();
    }
    if emit_ext_call_stub {
        // Phase 3.6 + Phase C1 + Checkpoint v64 (Unknown #201 + #202): Cross-DLL external-call
        // bridge pointers + 8,192-slot (2,048 sets x 4 ways, 256 KB, align 64) lock-free seqlock
        // 4-way set-associative inline indirect-call dispatch cache (`@c86_ic_cache_v2`, 4x i64/slot:
        // [guest_rip, trampoline_or_fn, body_fn_or_0 | has_deopt_bit, seqlock_seq]).
        // - `!has_deopt` hits dispatch directly via `blr` without entering Rust.
        // - `has_deopt` hits dispatch via lightweight anchor-protected `@c86_ic_deopt_call_handler_ptr`
        //   (`#cross86_aot_ic_deopt_call`), skipping registry/fast_cache/global-atomic bridge overhead
        //   while preserving 100% Unknown #165 deopt unwinding safety.
        writeln!(ir, "@c86_ext_call_handler_ptr = dso_local dllexport global ptr null, align 8").unwrap();
        writeln!(ir, "@c86_ext_call_resume_handler_ptr = dso_local dllexport global ptr null, align 8").unwrap();
        writeln!(ir, "@c86_ic_deopt_call_handler_ptr = dso_local dllexport global ptr null, align 8").unwrap();
        writeln!(ir, "@c86_ic_ec_call_handler_ptr = dso_local dllexport global ptr null, align 8").unwrap();
        writeln!(ir, "@c86_ic_cache_v2 = dso_local dllexport global [32768 x i64] zeroinitializer, align 64\n").unwrap();
        writeln!(ir, "@c86_trace_handler_ptr = dso_local dllexport global ptr null, align 8").unwrap();
        writeln!(ir, "define dso_local void @__c86_trace_fn(i32 %kind, i32 %rva, i64 %extra) noinline uwtable {{").unwrap();
        writeln!(ir, "entry:").unwrap();
        writeln!(ir, "  %h = load ptr, ptr @c86_trace_handler_ptr, align 8").unwrap();
        writeln!(ir, "  %ok = icmp ne ptr %h, null").unwrap();
        writeln!(ir, "  br i1 %ok, label %do_call, label %done").unwrap();
        writeln!(ir, "do_call:").unwrap();
        writeln!(ir, "  call void %h(i32 %kind, i32 %rva, i64 %extra)").unwrap();
        writeln!(ir, "  br label %done").unwrap();
        writeln!(ir, "done:").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();
        // Checkpoint v65 (P0 + Unknown #203):
        // - Direct ARM64EC cross-DLL IC fast-path (`body_raw & 2 != 0`) dispatches directly to
        //   `@c86_ic_ec_call_handler_ptr` (`#cross86_aot_ic_ec_call`), skipping Rust bridge lookup
        //   and global atomic counters on hot Win32/CRT/OpenGL calls.
        // - Bounded inline tail-chain loop (`hop < 8`) handles clean non-deopt intra-module
        //   `TailJump` chains (`post_rsp == rsp_val && post_next > 1 && post_next != cur_rip`)
        //   directly inside `@__c86_ext_call`; `deopt_ic_fired` ALWAYS routes to `slow_tail:` and
        //   any miss on `hop > 0` preserves `(%rsp_val, %ret_rip)` via `@c86_ext_call_resume_handler_ptr`.
        writeln!(ir, "define dso_local void @__c86_ext_call(i64 %target_rip, ptr %state) noinline uwtable {{").unwrap();
        writeln!(ir, "entry:").unwrap();
        writeln!(ir, "  %valid_rip = icmp ugt i64 %target_rip, 1").unwrap();
        writeln!(ir, "  br i1 %valid_rip, label %chk_smc, label %slow").unwrap();
        writeln!(ir, "chk_smc:").unwrap();
        writeln!(ir, "  %smc_ptr_p = getelementptr inbounds i8, ptr %state, i64 184").unwrap();
        writeln!(ir, "  %smc_ptr_i = load i64, ptr %smc_ptr_p, align 8").unwrap();
        writeln!(ir, "  %smc_ok = icmp ne i64 %smc_ptr_i, 0").unwrap();
        writeln!(ir, "  br i1 %smc_ok, label %init_loop, label %slow").unwrap();
        writeln!(ir, "init_loop:").unwrap();
        writeln!(ir, "  %smc_ptr = inttoptr i64 %smc_ptr_i to ptr").unwrap();
        writeln!(ir, "  %next_p = getelementptr inbounds i8, ptr %state, i64 160").unwrap();
        writeln!(ir, "  %rsp_p = getelementptr inbounds i8, ptr %state, i64 32").unwrap();
        writeln!(ir, "  br label %chk_epoch").unwrap();
        writeln!(ir, "chk_epoch:").unwrap();
        writeln!(ir, "  %cur_rip = phi i64 [ %target_rip, %init_loop ], [ %post_next, %tail_retry ]").unwrap();
        writeln!(ir, "  %hop = phi i32 [ 0, %init_loop ], [ %hop_next, %tail_retry ]").unwrap();
        writeln!(ir, "  %saved_next_loop = phi i64 [ 0, %init_loop ], [ %saved_next, %tail_retry ]").unwrap();
        writeln!(ir, "  %rsp_val_loop = phi i64 [ 0, %init_loop ], [ %rsp_val, %tail_retry ]").unwrap();
        writeln!(ir, "  %ret_rip_loop = phi i64 [ 0, %init_loop ], [ %ret_rip, %tail_retry ]").unwrap();
        writeln!(ir, "  %epoch = load atomic i64, ptr %smc_ptr monotonic, align 8").unwrap();
        writeln!(ir, "  %epoch_lo = trunc i64 %epoch to i32").unwrap();
        writeln!(ir, "  %epoch_clean = icmp eq i32 %epoch_lo, 0").unwrap();
        writeln!(ir, "  br i1 %epoch_clean, label %probe, label %ic_miss").unwrap();
        writeln!(ir, "probe:").unwrap();
        writeln!(ir, "  %h1 = lshr i64 %cur_rip, 4").unwrap();
        writeln!(ir, "  %h2 = lshr i64 %cur_rip, 13").unwrap();
        writeln!(ir, "  %hx = xor i64 %h1, %h2").unwrap();
        writeln!(ir, "  %set = and i64 %hx, 2047").unwrap();
        writeln!(ir, "  %way0_base = shl nuw nsw i64 %set, 4").unwrap();
        writeln!(ir, "  %slot0_rip_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way0_base").unwrap();
        writeln!(ir, "  %cached_rip0 = load atomic i64, ptr %slot0_rip_p monotonic, align 8").unwrap();
        writeln!(ir, "  %hit0 = icmp eq i64 %cached_rip0, %cur_rip").unwrap();
        writeln!(ir, "  br i1 %hit0, label %fast_hit, label %probe_way1").unwrap();
        writeln!(ir, "probe_way1:").unwrap();
        writeln!(ir, "  %way1_base = or disjoint i64 %way0_base, 4").unwrap();
        writeln!(ir, "  %slot1_rip_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way1_base").unwrap();
        writeln!(ir, "  %cached_rip1 = load atomic i64, ptr %slot1_rip_p monotonic, align 8").unwrap();
        writeln!(ir, "  %hit1 = icmp eq i64 %cached_rip1, %cur_rip").unwrap();
        writeln!(ir, "  br i1 %hit1, label %fast_hit, label %probe_way2").unwrap();
        writeln!(ir, "probe_way2:").unwrap();
        writeln!(ir, "  %way2_base = or disjoint i64 %way0_base, 8").unwrap();
        writeln!(ir, "  %slot2_rip_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way2_base").unwrap();
        writeln!(ir, "  %cached_rip2 = load atomic i64, ptr %slot2_rip_p monotonic, align 8").unwrap();
        writeln!(ir, "  %hit2 = icmp eq i64 %cached_rip2, %cur_rip").unwrap();
        writeln!(ir, "  br i1 %hit2, label %fast_hit, label %probe_way3").unwrap();
        writeln!(ir, "probe_way3:").unwrap();
        writeln!(ir, "  %way3_base = or disjoint i64 %way0_base, 12").unwrap();
        writeln!(ir, "  %slot3_rip_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way3_base").unwrap();
        writeln!(ir, "  %cached_rip3 = load atomic i64, ptr %slot3_rip_p monotonic, align 8").unwrap();
        writeln!(ir, "  %hit3 = icmp eq i64 %cached_rip3, %cur_rip").unwrap();
        writeln!(ir, "  br i1 %hit3, label %fast_hit, label %ic_miss").unwrap();
        writeln!(ir, "fast_hit:").unwrap();
        writeln!(ir, "  %base_idx = phi i64 [ %way0_base, %probe ], [ %way1_base, %probe_way1 ], [ %way2_base, %probe_way2 ], [ %way3_base, %probe_way3 ]").unwrap();
        writeln!(ir, "  %seq_idx = or disjoint i64 %base_idx, 3").unwrap();
        writeln!(ir, "  %seq_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %seq_idx").unwrap();
        writeln!(ir, "  %seq1 = load atomic i64, ptr %seq_p acquire, align 8").unwrap();
        writeln!(ir, "  %seq_odd = and i64 %seq1, 1").unwrap();
        writeln!(ir, "  %seq_even = icmp eq i64 %seq_odd, 0").unwrap();
        writeln!(ir, "  br i1 %seq_even, label %seqlock_read, label %ic_miss").unwrap();
        writeln!(ir, "seqlock_read:").unwrap();
        writeln!(ir, "  %rip_chk_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %base_idx").unwrap();
        writeln!(ir, "  %tramp_idx = or disjoint i64 %base_idx, 1").unwrap();
        writeln!(ir, "  %body_idx = or disjoint i64 %base_idx, 2").unwrap();
        writeln!(ir, "  %tramp_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %tramp_idx").unwrap();
        writeln!(ir, "  %body_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %body_idx").unwrap();
        writeln!(ir, "  %rip_chk = load atomic i64, ptr %rip_chk_p monotonic, align 8").unwrap();
        writeln!(ir, "  %tramp_i = load atomic i64, ptr %tramp_p monotonic, align 8").unwrap();
        writeln!(ir, "  %body_raw = load atomic i64, ptr %body_p monotonic, align 8").unwrap();
        writeln!(ir, "  fence acquire").unwrap();
        writeln!(ir, "  %seq2 = load atomic i64, ptr %seq_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ok_seq = icmp eq i64 %seq1, %seq2").unwrap();
        writeln!(ir, "  %ok_rip_chk = icmp eq i64 %rip_chk, %cur_rip").unwrap();
        writeln!(ir, "  %snap_ok = and i1 %ok_seq, %ok_rip_chk").unwrap();
        writeln!(ir, "  br i1 %snap_ok, label %dispatch_ic, label %ic_miss").unwrap();
        writeln!(ir, "dispatch_ic:").unwrap();
        writeln!(ir, "  %is_ec_bit = and i64 %body_raw, 2").unwrap();
        writeln!(ir, "  %is_direct_ec = icmp ne i64 %is_ec_bit, 0").unwrap();
        writeln!(ir, "  br i1 %is_direct_ec, label %call_ec_ic, label %dispatch_aot_ic").unwrap();
        writeln!(ir, "call_ec_ic:").unwrap();
        writeln!(ir, "  %h_ec = load ptr, ptr @c86_ic_ec_call_handler_ptr, align 8").unwrap();
        writeln!(ir, "  %has_h_ec = icmp ne ptr %h_ec, null").unwrap();
        writeln!(ir, "  br i1 %has_h_ec, label %do_call_ec_ic, label %ic_miss").unwrap();
        writeln!(ir, "do_call_ec_ic:").unwrap();
        writeln!(ir, "  %ec_hop0 = icmp eq i32 %hop, 0").unwrap();
        writeln!(ir, "  br i1 %ec_hop0, label %ec_go, label %ec_restore_next").unwrap();
        writeln!(ir, "ec_restore_next:").unwrap();
        writeln!(ir, "  store i64 %saved_next_loop, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  br label %ec_go").unwrap();
        writeln!(ir, "ec_go:").unwrap();
        writeln!(ir, "  tail call void %h_ec(i64 %tramp_i, ptr %state)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "dispatch_aot_ic:").unwrap();
        writeln!(ir, "  %has_deopt_bit = and i64 %body_raw, 1").unwrap();
        writeln!(ir, "  %body_i = and i64 %body_raw, -4").unwrap();
        writeln!(ir, "  %aot_hop0 = icmp eq i32 %hop, 0").unwrap();
        writeln!(ir, "  br i1 %aot_hop0, label %load_call_frame, label %call_frame_ready").unwrap();
        writeln!(ir, "load_call_frame:").unwrap();
        writeln!(ir, "  %sn0 = load i64, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %rv0 = load i64, ptr %rsp_p, align 8").unwrap();
        writeln!(ir, "  %ra_p0 = inttoptr i64 %rv0 to ptr").unwrap();
        writeln!(ir, "  %rr0 = load i64, ptr %ra_p0, align 1").unwrap();
        writeln!(ir, "  br label %call_frame_ready").unwrap();
        writeln!(ir, "call_frame_ready:").unwrap();
        writeln!(ir, "  %saved_next = phi i64 [ %sn0, %load_call_frame ], [ %saved_next_loop, %dispatch_aot_ic ]").unwrap();
        writeln!(ir, "  %rsp_val = phi i64 [ %rv0, %load_call_frame ], [ %rsp_val_loop, %dispatch_aot_ic ]").unwrap();
        writeln!(ir, "  %ret_rip = phi i64 [ %rr0, %load_call_frame ], [ %ret_rip_loop, %dispatch_aot_ic ]").unwrap();
        writeln!(ir, "  %needs_deopt_anchor = icmp ne i64 %has_deopt_bit, 0").unwrap();
        writeln!(ir, "  br i1 %needs_deopt_anchor, label %call_deopt_ic, label %call_direct_ic").unwrap();
        writeln!(ir, "call_deopt_ic:").unwrap();
        writeln!(ir, "  %h_deopt = load ptr, ptr @c86_ic_deopt_call_handler_ptr, align 8").unwrap();
        writeln!(ir, "  %has_h_deopt = icmp ne ptr %h_deopt, null").unwrap();
        writeln!(ir, "  br i1 %has_h_deopt, label %do_call_deopt_ic, label %deopt_ic_unavail").unwrap();
        writeln!(ir, "do_call_deopt_ic:").unwrap();
        writeln!(ir, "  %deopt_is_shape = icmp ne i64 %body_i, 0").unwrap();
        writeln!(ir, "  %deopt_init_next = select i1 %deopt_is_shape, i64 %ret_rip, i64 0").unwrap();
        writeln!(ir, "  store i64 %deopt_init_next, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %deopt_rc = call i64 %h_deopt(i64 %cur_rip, ptr %state, i64 %tramp_i, i64 %body_i)").unwrap();
        writeln!(ir, "  %deopt_clean = icmp eq i64 %deopt_rc, 0").unwrap();
        writeln!(ir, "  br i1 %deopt_clean, label %after_call, label %deopt_ic_non_clean").unwrap();
        writeln!(ir, "deopt_ic_non_clean:").unwrap();
        writeln!(ir, "  %deopt_did_fire = icmp eq i64 %deopt_rc, 1").unwrap();
        writeln!(ir, "  br i1 %deopt_did_fire, label %deopt_ic_fired, label %deopt_ic_unavail").unwrap();
        writeln!(ir, "deopt_ic_fired:").unwrap();
        writeln!(ir, "  %d_post_next = load i64, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  store i64 %saved_next, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %d_post_rsp = load i64, ptr %rsp_p, align 8").unwrap();
        writeln!(ir, "  br label %slow_tail").unwrap();
        writeln!(ir, "deopt_ic_unavail:").unwrap();
        writeln!(ir, "  store i64 %saved_next, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  br label %ic_miss").unwrap();
        writeln!(ir, "call_direct_ic:").unwrap();
        writeln!(ir, "  %is_shape = icmp ne i64 %body_i, 0").unwrap();
        writeln!(ir, "  br i1 %is_shape, label %call_shape, label %call_v1").unwrap();
        writeln!(ir, "call_shape:").unwrap();
        writeln!(ir, "  store i64 %ret_rip, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %tramp_fn = inttoptr i64 %tramp_i to ptr").unwrap();
        writeln!(ir, "  %body_ptr = inttoptr i64 %body_i to ptr").unwrap();
        writeln!(ir, "  call void %tramp_fn(ptr %state, ptr %body_ptr)").unwrap();
        writeln!(ir, "  br label %after_call").unwrap();
        writeln!(ir, "call_v1:").unwrap();
        writeln!(ir, "  store i64 0, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %v1_fn = inttoptr i64 %tramp_i to ptr").unwrap();
        writeln!(ir, "  call void %v1_fn(ptr %state)").unwrap();
        writeln!(ir, "  br label %after_call").unwrap();
        writeln!(ir, "after_call:").unwrap();
        writeln!(ir, "  %post_next = load i64, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %post_rsp = load i64, ptr %rsp_p, align 8").unwrap();
        writeln!(ir, "  %expected_rsp = add i64 %rsp_val, 8").unwrap();
        writeln!(ir, "  %ok_rip = icmp eq i64 %post_next, %ret_rip").unwrap();
        writeln!(ir, "  %ok_rsp = icmp eq i64 %post_rsp, %expected_rsp").unwrap();
        writeln!(ir, "  %ok = and i1 %ok_rip, %ok_rsp").unwrap();
        writeln!(ir, "  br i1 %ok, label %done, label %chk_tail").unwrap();
        writeln!(ir, "done:").unwrap();
        writeln!(ir, "  store i64 %saved_next, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "chk_tail:").unwrap();
        writeln!(ir, "  %same_rsp_t = icmp eq i64 %post_rsp, %rsp_val").unwrap();
        writeln!(ir, "  %nz_next_t = icmp ugt i64 %post_next, 1").unwrap();
        writeln!(ir, "  %diff_rip_t = icmp ne i64 %post_next, %cur_rip").unwrap();
        writeln!(ir, "  %hop_ok_t = icmp ult i32 %hop, 8").unwrap();
        writeln!(ir, "  %t1 = and i1 %same_rsp_t, %nz_next_t").unwrap();
        writeln!(ir, "  %t2 = and i1 %diff_rip_t, %hop_ok_t").unwrap();
        writeln!(ir, "  %can_chain = and i1 %t1, %t2").unwrap();
        writeln!(ir, "  br i1 %can_chain, label %tail_retry, label %slow_tail_restore").unwrap();
        writeln!(ir, "tail_retry:").unwrap();
        writeln!(ir, "  %hop_next = add nuw nsw i32 %hop, 1").unwrap();
        writeln!(ir, "  br label %chk_epoch").unwrap();
        writeln!(ir, "slow_tail_restore:").unwrap();
        writeln!(ir, "  store i64 %saved_next, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  br label %slow_tail").unwrap();
        writeln!(ir, "slow_tail:").unwrap();
        writeln!(ir, "  %st_post_next = phi i64 [ %post_next, %slow_tail_restore ], [ %d_post_next, %deopt_ic_fired ]").unwrap();
        writeln!(ir, "  %st_post_rsp = phi i64 [ %post_rsp, %slow_tail_restore ], [ %d_post_rsp, %deopt_ic_fired ]").unwrap();
        writeln!(ir, "  %use_orig1 = icmp eq i64 %st_post_next, 0").unwrap();
        writeln!(ir, "  %same_rip = icmp eq i64 %st_post_next, %cur_rip").unwrap();
        writeln!(ir, "  %same_rsp = icmp eq i64 %st_post_rsp, %rsp_val").unwrap();
        writeln!(ir, "  %use_orig2 = and i1 %same_rip, %same_rsp").unwrap();
        writeln!(ir, "  %use_orig = or i1 %use_orig1, %use_orig2").unwrap();
        writeln!(ir, "  %resume_rip = select i1 %use_orig, i64 %cur_rip, i64 %st_post_next").unwrap();
        writeln!(ir, "  %h_resume = load ptr, ptr @c86_ext_call_resume_handler_ptr, align 8").unwrap();
        writeln!(ir, "  %has_resume = icmp ne ptr %h_resume, null").unwrap();
        writeln!(ir, "  br i1 %has_resume, label %slow_tail_resume, label %slow_tail_legacy").unwrap();
        writeln!(ir, "slow_tail_resume:").unwrap();
        writeln!(ir, "  tail call void %h_resume(i64 %resume_rip, ptr %state, i64 %rsp_val, i64 %ret_rip)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "slow_tail_legacy:").unwrap();
        writeln!(ir, "  %h_tail = load ptr, ptr @c86_ext_call_handler_ptr, align 8").unwrap();
        writeln!(ir, "  tail call void %h_tail(i64 %resume_rip, ptr %state)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "ic_miss:").unwrap();
        writeln!(ir, "  %is_hop0 = icmp eq i32 %hop, 0").unwrap();
        writeln!(ir, "  br i1 %is_hop0, label %slow, label %miss_from_tail").unwrap();
        writeln!(ir, "miss_from_tail:").unwrap();
        writeln!(ir, "  store i64 %saved_next_loop, ptr %next_p, align 8").unwrap();
        writeln!(ir, "  %h_mres = load ptr, ptr @c86_ext_call_resume_handler_ptr, align 8").unwrap();
        writeln!(ir, "  %has_mres = icmp ne ptr %h_mres, null").unwrap();
        writeln!(ir, "  br i1 %has_mres, label %miss_tail_resume, label %miss_tail_legacy").unwrap();
        writeln!(ir, "miss_tail_resume:").unwrap();
        writeln!(ir, "  tail call void %h_mres(i64 %cur_rip, ptr %state, i64 %rsp_val_loop, i64 %ret_rip_loop)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "miss_tail_legacy:").unwrap();
        writeln!(ir, "  %h_mleg = load ptr, ptr @c86_ext_call_handler_ptr, align 8").unwrap();
        writeln!(ir, "  tail call void %h_mleg(i64 %cur_rip, ptr %state)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "slow:").unwrap();
        writeln!(ir, "  %h = load ptr, ptr @c86_ext_call_handler_ptr, align 8").unwrap();
        writeln!(ir, "  tail call void %h(i64 %target_rip, ptr %state)").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();

        // Checkpoint v50 (P1.2 Part B): Per-callsite 1-entry write-once lock-free monomorphic
        // inline cache miss helper. Dispatches via `@__c86_ext_call` first, then checks if
        // `@c86_ic_cache` now holds a verified entry for `%target_rip` (so PIC-1 inherits
        // Unknown #165's safety invariants — never caching EH-throwing or non-AOT targets),
        // and populates `pic_slot` once via cmpxchg on `pic_slot[3]` (state: 0->1->2) +
        // release store on `pic_slot[0] = target_rip`.
        writeln!(ir, "define dso_local void @__c86_pic1_miss(i64 %target_rip, ptr %state, ptr %pic_slot) noinline uwtable {{").unwrap();
        writeln!(ir, "entry:").unwrap();
        writeln!(ir, "  call void @__c86_ext_call(i64 %target_rip, ptr %state)").unwrap();
        writeln!(ir, "  %valid = icmp ugt i64 %target_rip, 1").unwrap();
        writeln!(ir, "  br i1 %valid, label %chk_slot, label %done").unwrap();
        writeln!(ir, "chk_slot:").unwrap();
        writeln!(ir, "  %st_p = getelementptr inbounds [4 x i64], ptr %pic_slot, i64 0, i64 3").unwrap();
        writeln!(ir, "  %st_cur = load atomic i64, ptr %st_p monotonic, align 8").unwrap();
        writeln!(ir, "  %is_empty = icmp eq i64 %st_cur, 0").unwrap();
        writeln!(ir, "  br i1 %is_empty, label %probe_ic, label %done").unwrap();
        writeln!(ir, "probe_ic:").unwrap();
        writeln!(ir, "  %h1 = lshr i64 %target_rip, 4").unwrap();
        writeln!(ir, "  %h2 = lshr i64 %target_rip, 13").unwrap();
        writeln!(ir, "  %hx = xor i64 %h1, %h2").unwrap();
        writeln!(ir, "  %set = and i64 %hx, 2047").unwrap();
        writeln!(ir, "  %way0_base = shl nuw nsw i64 %set, 4").unwrap();
        writeln!(ir, "  %ic_rip0_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way0_base").unwrap();
        writeln!(ir, "  %ic_rip0 = load atomic i64, ptr %ic_rip0_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ic_hit0 = icmp eq i64 %ic_rip0, %target_rip").unwrap();
        writeln!(ir, "  br i1 %ic_hit0, label %seqlock_chk, label %probe_ic_way1").unwrap();
        writeln!(ir, "probe_ic_way1:").unwrap();
        writeln!(ir, "  %way1_base = or disjoint i64 %way0_base, 4").unwrap();
        writeln!(ir, "  %ic_rip1_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way1_base").unwrap();
        writeln!(ir, "  %ic_rip1 = load atomic i64, ptr %ic_rip1_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ic_hit1 = icmp eq i64 %ic_rip1, %target_rip").unwrap();
        writeln!(ir, "  br i1 %ic_hit1, label %seqlock_chk, label %probe_ic_way2").unwrap();
        writeln!(ir, "probe_ic_way2:").unwrap();
        writeln!(ir, "  %way2_base = or disjoint i64 %way0_base, 8").unwrap();
        writeln!(ir, "  %ic_rip2_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way2_base").unwrap();
        writeln!(ir, "  %ic_rip2 = load atomic i64, ptr %ic_rip2_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ic_hit2 = icmp eq i64 %ic_rip2, %target_rip").unwrap();
        writeln!(ir, "  br i1 %ic_hit2, label %seqlock_chk, label %probe_ic_way3").unwrap();
        writeln!(ir, "probe_ic_way3:").unwrap();
        writeln!(ir, "  %way3_base = or disjoint i64 %way0_base, 12").unwrap();
        writeln!(ir, "  %ic_rip3_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %way3_base").unwrap();
        writeln!(ir, "  %ic_rip3 = load atomic i64, ptr %ic_rip3_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ic_hit3 = icmp eq i64 %ic_rip3, %target_rip").unwrap();
        writeln!(ir, "  br i1 %ic_hit3, label %seqlock_chk, label %done").unwrap();
        writeln!(ir, "seqlock_chk:").unwrap();
        writeln!(ir, "  %base_idx = phi i64 [ %way0_base, %probe_ic ], [ %way1_base, %probe_ic_way1 ], [ %way2_base, %probe_ic_way2 ], [ %way3_base, %probe_ic_way3 ]").unwrap();
        writeln!(ir, "  %seq_idx = or disjoint i64 %base_idx, 3").unwrap();
        writeln!(ir, "  %seq_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %seq_idx").unwrap();
        writeln!(ir, "  %seq1 = load atomic i64, ptr %seq_p acquire, align 8").unwrap();
        writeln!(ir, "  %seq_odd = and i64 %seq1, 1").unwrap();
        writeln!(ir, "  %seq_even = icmp eq i64 %seq_odd, 0").unwrap();
        writeln!(ir, "  br i1 %seq_even, label %seqlock_read, label %done").unwrap();
        writeln!(ir, "seqlock_read:").unwrap();
        writeln!(ir, "  %ic_rip_chk_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %base_idx").unwrap();
        writeln!(ir, "  %tramp_idx = or disjoint i64 %base_idx, 1").unwrap();
        writeln!(ir, "  %body_idx = or disjoint i64 %base_idx, 2").unwrap();
        writeln!(ir, "  %ic_tramp_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %tramp_idx").unwrap();
        writeln!(ir, "  %ic_body_p = getelementptr inbounds [32768 x i64], ptr @c86_ic_cache_v2, i64 0, i64 %body_idx").unwrap();
        writeln!(ir, "  %ic_rip_chk = load atomic i64, ptr %ic_rip_chk_p monotonic, align 8").unwrap();
        writeln!(ir, "  %tramp_i = load atomic i64, ptr %ic_tramp_p monotonic, align 8").unwrap();
        writeln!(ir, "  %body_raw = load atomic i64, ptr %ic_body_p monotonic, align 8").unwrap();
        writeln!(ir, "  fence acquire").unwrap();
        writeln!(ir, "  %seq2 = load atomic i64, ptr %seq_p monotonic, align 8").unwrap();
        writeln!(ir, "  %ok_seq = icmp eq i64 %seq1, %seq2").unwrap();
        writeln!(ir, "  %ok_rip = icmp eq i64 %ic_rip_chk, %target_rip").unwrap();
        writeln!(ir, "  %has_special_bits = and i64 %body_raw, 3").unwrap();
        writeln!(ir, "  %no_deopt = icmp eq i64 %has_special_bits, 0").unwrap();
        writeln!(ir, "  %snap_ok = and i1 %ok_seq, %ok_rip").unwrap();
        writeln!(ir, "  %pic_safe = and i1 %snap_ok, %no_deopt").unwrap();
        writeln!(ir, "  br i1 %pic_safe, label %try_claim, label %done").unwrap();
        writeln!(ir, "try_claim:").unwrap();
        writeln!(ir, "  %cas = cmpxchg ptr %st_p, i64 0, i64 1 acq_rel monotonic").unwrap();
        writeln!(ir, "  %won = extractvalue {{ i64, i1 }} %cas, 1").unwrap();
        writeln!(ir, "  br i1 %won, label %fill, label %done").unwrap();
        writeln!(ir, "fill:").unwrap();
        writeln!(ir, "  %p_tramp = getelementptr inbounds [4 x i64], ptr %pic_slot, i64 0, i64 1").unwrap();
        writeln!(ir, "  %p_body = getelementptr inbounds [4 x i64], ptr %pic_slot, i64 0, i64 2").unwrap();
        writeln!(ir, "  store i64 %tramp_i, ptr %p_tramp, align 8").unwrap();
        writeln!(ir, "  store i64 %body_raw, ptr %p_body, align 8").unwrap();
        writeln!(ir, "  store atomic i64 %target_rip, ptr %pic_slot release, align 8").unwrap();
        writeln!(ir, "  store atomic i64 2, ptr %st_p release, align 8").unwrap();
        writeln!(ir, "  br label %done").unwrap();
        writeln!(ir, "done:").unwrap();
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();
    }
    if emit_ext_call_stub {
        // Checkpoint v39 (Unknown #144/#148): Cross-DLL CPUID handler pointer + freestanding helper.
        ir.push_str(&aot_llvm_v2::cpuid_helper_ir(true));
        ir.push('\n');
    }
    if emit_decls && !v2_c86meta {
        for e in entries {
            if let Some(sym) = &e.sym {
                writeln!(ir, "declare void @\"#{sym}\"(ptr)").unwrap();
            }
        }
        ir.push('\n');
    }
    writeln!(ir, "%C86MetaEntry = type {{ i32, i32, i32, i32, ptr }}").unwrap();
    writeln!(
        ir,
        "%C86MetaSection = type {{ i32, i32, i64, i64, i32, i32, [{} x %C86MetaEntry] }}",
        entries.len()
    )
    .unwrap();
    let global_flags: u32 = (if pe.has_volatile_metadata {
        C86_GLOBAL_FLAG_VOLATILE_META
    } else {
        0
    }) | required_isa_flags
        | (if tso_relaxed {
            C86_GLOBAL_FLAG_TSO_RELAXED
        } else {
            0
        })
        | (if entries.iter().any(|e| e.st_sym.is_some()) {
            C86_GLOBAL_FLAG_TSO_DUAL_ST
        } else {
            0
        });
    if v2_c86meta {
        let mut used_shapes = BTreeSet::new();
        for e in entries {
            if e.sym.is_some() {
                used_shapes.insert(e.shape_id);
            }
        }
        if used_shapes.is_empty() {
            used_shapes.insert(aot_cfg::abi_shape::SHAPE_ID_GENERIC);
        }
        let tramp_ir = aot_llvm::trampolines::emit_shared_shape_trampolines_ir(&used_shapes);
        ir.push_str(&tramp_ir);
        let v2_entries: Vec<(u32, Option<&str>, u8, u8, u16)> = entries
            .iter()
            .map(|e| {
                (
                    e.guest_rva,
                    e.sym.as_deref(),
                    e.shape_id,
                    (e.flags & 0xff) as u8,
                    e.param_ret_desc,
                )
            })
            .collect();
        let meta_asm = aot_llvm::trampolines::emit_c86meta_v2_module_asm(
            pe.image_base,
            pe.image_size,
            global_flags,
            &used_shapes,
            &v2_entries,
        );
        ir.push_str(&meta_asm);
        ir.push('\n');
    } else {
        writeln!(
            ir,
            "@c86_meta_table = internal constant %C86MetaSection {{ i32 1295398979, i32 1, i64 {}, i64 {}, i32 {}, i32 {}, [{} x %C86MetaEntry] [",
            pe.image_base,
            pe.image_size,
            entries.len(),
            global_flags,
            entries.len()
        )
        .unwrap();
        for (i, e) in entries.iter().enumerate() {
            let comma = if i + 1 < entries.len() { "," } else { "" };
            if let Some(sym) = &e.sym {
                writeln!(
                    ir,
                    "  %C86MetaEntry {{ i32 {}, i32 {}, i32 {}, i32 0, ptr @\"#{sym}\" }}{comma}",
                    e.guest_rva, e.guest_size, e.flags
                )
                .unwrap();
            } else {
                writeln!(
                    ir,
                    "  %C86MetaEntry {{ i32 {}, i32 {}, i32 {}, i32 0, ptr null }}{comma}",
                    e.guest_rva, e.guest_size, e.flags
                )
                .unwrap();
            }
        }
        writeln!(ir, "] }}, section \".c86meta\", align 8\n").unwrap();
    }

    // Phase 5 / Tier 7: Emit optional `.c86st` v1 single-threaded dual-version table.
    let st_entries: Vec<(u32, &str)> = entries
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.st_sym.as_deref().map(|sym| (i as u32, sym)))
        .collect();
    if !st_entries.is_empty() {
        let st_asm = aot_llvm::trampolines::emit_c86st_module_asm(&st_entries);
        ir.push_str(&st_asm);
        ir.push('\n');
    }

    // Phase 5.4: Emit `.c86deps` v2 binary per-4KB-page dependency table:
    //   Header:  magic="C86D" (4B), version=2 (u32), num_pages (u32), num_entries (u32)
    //   Pages:   sorted [(guest_page_idx: u32, start_off: u32, count: u32); num_pages]
    //   Indices: [meta_entry_idx: u32; num_entries]
    let rva_to_idx: std::collections::BTreeMap<u32, u32> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.guest_rva, i as u32))
        .collect();
    let mut page_sets: std::collections::BTreeMap<u32, std::collections::BTreeSet<u32>> =
        std::collections::BTreeMap::new();
    for (idx, e) in entries.iter().enumerate() {
        // Transitive closure over direct `_v2fast` callers (Unknown #110):
        // if guest code in `e` is modified, invalidate `e` AND every caller
        // that reaches `e` via a direct ARM64 `BL #..._v2`.
        let mut affected: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        affected.insert(idx as u32);
        queue.push_back(e.guest_rva);
        let mut visited_rvas: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        visited_rvas.insert(e.guest_rva);
        while let Some(cur_rva) = queue.pop_front() {
            if let Some(callers) = v2_direct_call_edges.get(&cur_rva) {
                for &caller_rva in callers {
                    if visited_rvas.insert(caller_rva) {
                        if let Some(&caller_idx) = rva_to_idx.get(&caller_rva) {
                            affected.insert(caller_idx);
                        }
                        queue.push_back(caller_rva);
                    }
                }
            }
        }
        let start_pg = e.guest_rva >> 12;
        let end_pg = e.guest_rva.saturating_add(e.guest_size.saturating_sub(1)) >> 12;
        for pg in start_pg..=end_pg {
            page_sets.entry(pg).or_default().extend(affected.iter().copied());
        }
    }
    let page_map: std::collections::BTreeMap<u32, Vec<u32>> = page_sets
        .into_iter()
        .map(|(pg, s)| (pg, s.into_iter().collect()))
        .collect();
    let mut raw_deps: Vec<u8> = Vec::new();
    let num_pages = page_map.len() as u32;
    let num_indices: u32 = page_map.values().map(|v| v.len() as u32).sum();
    raw_deps.extend_from_slice(b"C86D");
    raw_deps.extend_from_slice(&2u32.to_le_bytes());
    raw_deps.extend_from_slice(&num_pages.to_le_bytes());
    raw_deps.extend_from_slice(&num_indices.to_le_bytes());
    let mut cur_off = 0u32;
    for (&pg, idxs) in &page_map {
        raw_deps.extend_from_slice(&pg.to_le_bytes());
        raw_deps.extend_from_slice(&cur_off.to_le_bytes());
        raw_deps.extend_from_slice(&(idxs.len() as u32).to_le_bytes());
        cur_off += idxs.len() as u32;
    }
    for idxs in page_map.values() {
        for &idx in idxs {
            raw_deps.extend_from_slice(&idx.to_le_bytes());
        }
    }
    let deps_bytes: Vec<String> = raw_deps.iter().map(|b| format!("i8 {b}")).collect();
    writeln!(
        ir,
        "@c86_deps_table = internal constant [{} x i8] [{}], section \".c86deps\", align 4\n",
        raw_deps.len(),
        deps_bytes.join(", ")
    )
    .unwrap();

    let mut used_ptrs: Vec<&str> = Vec::new();
    if !v2_c86meta {
        used_ptrs.push("ptr @c86_meta_table");
    }
    used_ptrs.push("ptr @c86_deps_table");
    if v2_deopt {
        used_ptrs.push("ptr @c86_deopt_handler_ptr");
        used_ptrs.push("ptr @__c86_deopt_exit");
    }
    if emit_ext_call_stub {
        used_ptrs.push("ptr @c86_ext_call_handler_ptr");
        used_ptrs.push("ptr @c86_ic_deopt_call_handler_ptr");
        used_ptrs.push("ptr @c86_ic_cache_v2");
        used_ptrs.push("ptr @__c86_ext_call");
        used_ptrs.push("ptr @__c86_pic1_miss");
        used_ptrs.push("ptr @c86_cpuid_handler_ptr");
        used_ptrs.push("ptr @__c86_cpuid");
        used_ptrs.push("ptr @c86_trace_handler_ptr");
        used_ptrs.push("ptr @__c86_trace_fn");
    }
    writeln!(
        ir,
        "@llvm.used = appending global [{} x ptr] [{}], section \"llvm.metadata\"\n",
        used_ptrs.len(),
        used_ptrs.join(", ")
    )
    .unwrap();
}

struct ShardCompileContext<'a> {
    input_pe: &'a str,
    pe: &'a PeImage,
    imm_ranges: &'a [(u64, u64)],
    lifted_sbs: &'a BTreeMap<u64, aarch64_ir::SuperBlock>,
    lifted_metas: &'a BTreeMap<u64, SuperBlockMetadata>,
    v2_lifted_ir: &'a BTreeMap<u64, String>,
    v2_lifted_has_deopt: &'a BTreeSet<u64>,
    v2_lifted_st_ir: &'a BTreeMap<u64, String>,
    v2_dual_st_rvas: &'a BTreeSet<u32>,
    selective_tso_mode: aot_x86_ir::passes::tso_classify::SelectiveTsoMode,
    v2_selective_strict_vas: &'a BTreeSet<u64>,
    v2_intrinsics: &'a BTreeSet<String>,
    v2_direct_call_edges: &'a BTreeMap<u32, Vec<u32>>,
    v2_lift_cfg: Option<&'a aot_x86_ir::lift::LiftConfig>,
    v2_rodata_slices: &'a [aot_x86_ir::jump_table::RodataSlice<'a>],
    v2_rdata_fn_ptrs: &'a BTreeMap<u64, u64>,
    v2_tso_cfg: Option<&'a aot_x86_ir::passes::tso_relax::TsoConfig>,
    v2_emit_opts: Option<&'a aot_llvm_v2::EmitOptions>,
    v2_fast_callees: &'a BTreeMap<u64, aot_llvm_v2::V2FastCallee>,
    v2_callee_no_escape: &'a BTreeMap<u64, u16>,
    v2_param_private_masks: &'a BTreeMap<u64, u16>,
    v2_allocators: &'a aot_x86_ir::passes::fresh_alloc_provenance::AllocatorSet,
    v2_sharded_allowed_rvas: Option<&'a BTreeSet<u32>>,
    fast_specs: &'a BTreeMap<u64, aot_cfg::FastAbiSpec>,
    fast_callees: &'a BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>,
    sym_to_fast_spec: &'a BTreeMap<String, aot_cfg::FastAbiSpec>,
    bisect: &'a BisectFilter,
    linkage: EmitLinkage,
    sharded: bool,
    v2_perfetto_trace: &'a V2PerfettoTraceMode,
    compile_t0: Instant,
    num_shards: usize,
    target_triple: &'a str,
    target_features: &'a str,
    opt_level: i32,
    pgo_hot_rvas: Option<&'a BTreeSet<u32>>,
    enable_continuations: bool,
    cold_thunks: bool,
    stress_deopt_rate: u8,
    stress_deopt_rva: Option<u32>,
    v2_rai_bare_ret: bool,
    v2_c86meta: bool,
    v2_deopt: bool,
    use_v2_ir: bool,
    fn_shape_ids: &'a BTreeMap<u64, (u8, u16)>,
    use_aot_jit: bool,
    effective_relaxed_tso: bool,
    tso_relaxed: bool,
    required_isa_flags: u32,
    enable_rcpc2: bool,
    arm64ec_clang: &'a Path,
    out_dll_path: &'a Path,
}

struct ShardOutput {
    entries: Vec<MetaEntry>,
    native_count: usize,
    stub_count: usize,
    bisect_excluded_count: usize,
    fallback_reasons: BTreeMap<String, usize>,
    fallback_rvas: Vec<(u32, String)>,
    obj_path: Option<PathBuf>,
    obj_bytes_len: usize,
    shard_idx: usize,
    elapsed_secs: f64,
    start_ns: u64,
    end_ns: u64,
    worker_tid: u32,
    first_rva: u32,
    last_rva: u32,
}

fn extract_ir_decl_symbol(line: &str) -> Option<&str> {
    if !(line.starts_with("declare ") || line.starts_with("define ")) {
        return None;
    }
    let at = line.find('@')?;
    let rest = &line[at..];
    let paren = rest.find('(')?;
    Some(&rest[..=paren])
}

fn append_dedup_v2_intrinsics(ir: &mut String, v2_intrinsics: &BTreeSet<String>) {
    if v2_intrinsics.is_empty() {
        return;
    }
    // Single-pass O(N) symbol table of all existing `declare`/`define` headers in the shard
    // (Unknown #85 hardening: avoids O(N*M) rescanning on 4M+ line shards and handles
    // multi-line helper definitions cleanly).
    let mut declared: std::collections::HashSet<String> = ir
        .lines()
        .filter_map(extract_ir_decl_symbol)
        .map(str::to_string)
        .collect();
    for decl in v2_intrinsics {
        if decl.starts_with("declare ") && (decl.contains("@__c86_ext_call") || decl.contains("@__c86_deopt_exit")) {
            continue;
        }
        if decl == "declare i32 @__gxx_personality_seh0(...)" {
            let _ = writeln!(ir, "define linkonce_odr dso_local i32 @__gxx_personality_seh0(...) uwtable {{ ret i32 1 }}");
            continue;
        }
        if decl == "declare i32 @__CxxFrameHandler4(...)" {
            let _ = writeln!(ir, "define linkonce_odr dso_local i32 @__CxxFrameHandler4(...) uwtable {{ ret i32 1 }}");
            continue;
        }
        let first_line = decl.lines().find(|l| !l.trim().is_empty()).unwrap_or(decl);
        let key = extract_ir_decl_symbol(first_line).map(str::to_string);
        if let Some(k) = key {
            if !declared.insert(k) {
                continue;
            }
        }
        ir.push_str(decl);
        ir.push('\n');
    }
}

fn compile_shard(
    ctx: &ShardCompileContext<'_>,
    shard_idx: usize,
    chunk: &[aot_cfg::FunctionSpanSet],
) -> Result<ShardOutput, String> {
    let shard_t0 = Instant::now();
    let shard_start_ns = ctx.compile_t0.elapsed().as_nanos() as u64;
    let first_rva = chunk.first().map_or(0, |f| f.root_rva);
    let last_rva = chunk.last().map_or(0, |f| f.root_rva);
    let mut ir = String::new();
    writeln!(
        ir,
        "; cross86-aot ARM64EC shard {shard_idx}/{} for {}",
        ctx.num_shards, ctx.input_pe
    )
    .unwrap();
    writeln!(ir, "target triple = \"{}\"\n", ctx.target_triple).unwrap();

    let mut entries: Vec<MetaEntry> = Vec::with_capacity(chunk.len());
    let mut native_count = 0usize;
    let mut stub_count = 0usize;
    let mut bisect_excluded_count = 0usize;
    let mut direct_call_sites = 0usize;
    let mut continuation_count = 0usize;
    let mut fallback_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut fallback_rvas: Vec<(u32, String)> = Vec::new();
    let mut asm_buf = if ctx.use_aot_jit {
        String::from(".section .text,\"xr\"\n")
    } else {
        String::new()
    };
    let aot_jit_pool = aarch64_codegen::BufferPool::default();


    let mut shard_defined_syms: BTreeSet<String> = BTreeSet::new();
    let mut shard_v2_intrinsics: BTreeSet<String> = BTreeSet::new();
    let shard_vas: BTreeSet<u64> = chunk
        .iter()
        .map(|f| ctx.pe.image_base + f.root_rva as u64)
        .collect();
    let shard_fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = if ctx.sharded {
        ctx.fast_callees
            .iter()
            .filter(|(va, (_, spec))| {
                shard_vas.contains(va) || is_cross_shard_fast_eligible_ex(spec, ctx.v2_deopt)
            })
            .map(|(&va, v)| (va, v.clone()))
            .collect()
    } else {
        ctx.fast_callees.clone()
    };

    for f in chunk {
        let root_rva = f.root_rva;
        let sym = format!("c86_aot_fn_{root_rva:08x}");
        let mut flags = 0u32;
        if f.has_eh_or_uh() {
            flags |= AOT_FLAG_HAS_EH_OR_UH;
        }
        if ctx.pe.has_volatile_metadata {
            flags |= AOT_FLAG_VOLATILE_META;
        }
        let primary_span = f
            .spans
            .iter()
            .find(|&&(b, _)| b == root_rva)
            .copied()
            // INTENTIONAL: logical functions always have at least one span in f.spans
            .unwrap_or(f.spans[0]);
        let guest_size = primary_span.1.saturating_sub(primary_span.0);

        if !ctx.bisect.allows(root_rva) {
            bisect_excluded_count += 1;
            entries.push(MetaEntry {
                guest_rva: root_rva,
                guest_size,
                flags,
                sym: None,
                st_sym: None,
                shape_id: aot_cfg::abi_shape::SHAPE_ID_GENERIC,
                param_ret_desc: 0,
            });
            continue;
        }

        let mut emitted_body = false;
        let mut emitted_shape_id = aot_cfg::abi_shape::SHAPE_ID_GENERIC;
        let mut emitted_shape_desc: u16 = 0;
        let mut emitted_entry_sym: Option<String> = None;
        let guest_va = ctx.pe.image_base + root_rva as u64;
        if let Some(v2_ir) = ctx.v2_lifted_ir.get(&guest_va) {
            ir.push_str(v2_ir);
            ir.push('\n');
            let mut emitted_st_sym: Option<String> = None;
            if let Some(st_ir) = ctx.v2_lifted_st_ir.get(&guest_va) {
                ir.push_str(st_ir);
                ir.push('\n');
                let st_sym = format!("{sym}_st");
                shard_defined_syms.insert(st_sym.clone());
                emitted_st_sym = Some(st_sym);
            }
            flags |= AOT_FLAG_NATIVE_BODY;
            if ctx.v2_lifted_has_deopt.contains(&guest_va) {
                flags |= aot_cfg::abi_shape::C86_META_FLAG_HAS_DEOPT as u32;
            }
            native_count += 1;
            emitted_entry_sym = Some(sym.clone());
            shard_defined_syms.insert(sym.clone());
            entries.push(MetaEntry {
                guest_rva: root_rva,
                guest_size,
                flags,
                sym: emitted_entry_sym,
                st_sym: emitted_st_sym,
                shape_id: emitted_shape_id,
                param_ret_desc: emitted_shape_desc,
            });
            continue;
        } else if ctx.sharded && ctx.use_v2_ir && !ctx.pe.has_writable_code_section {
            let allowed = ctx.v2_sharded_allowed_rvas.map_or(true, |s| s.contains(&root_rva));
            if allowed && f.spans.len() == 1 {
                if let (Some(lcfg), Some(tcfg), Some(eopts)) =
                    (ctx.v2_lift_cfg, ctx.v2_tso_cfg, ctx.v2_emit_opts)
                {
                    let (beg, end) = f.spans[0];
                    if let Some(bytes) = ctx.pe.read_bytes_rva(beg, end.saturating_sub(beg) as usize) {
                        if let Ok(mut v2_fn) = aot_x86_ir::lift::lift_function_with_rodata(
                            &sym,
                            guest_va,
                            bytes,
                            lcfg,
                            ctx.v2_rodata_slices,
                        ) {
                            if !ctx.v2_rdata_fn_ptrs.is_empty() {
                                let _ = aot_x86_ir::passes::devirt::devirtualize_rdata_calls(
                                    &mut v2_fn,
                                    ctx.v2_rdata_fn_ptrs,
                                );
                            }
                            let mut fn_tcfg = tcfg.clone();
                            let mut fn_eopts_owned: Option<aot_llvm_v2::EmitOptions> = None;
                            if ctx.selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off {
                                let is_strict = ctx.v2_selective_strict_vas.contains(&guest_va);
                                fn_tcfg.relaxed_tso = !is_strict;
                                fn_tcfg.store_release_non_loop_scalars = !is_strict
                                    && ctx.selective_tso_mode == aot_x86_ir::passes::tso_classify::SelectiveTsoMode::SelectiveStoreRelease;
                                if !is_strict {
                                    let mut eo = eopts.clone();
                                    eo.tso_memop_fences = false;
                                    fn_eopts_owned = Some(eo);
                                }
                            }
                            if let Some(hot_set) = ctx.pgo_hot_rvas {
                                let eo = fn_eopts_owned.get_or_insert_with(|| eopts.clone());
                                eo.pgo_hint = if hot_set.contains(&root_rva) {
                                    aot_llvm_v2::PgoFnHint::Hot
                                } else {
                                    aot_llvm_v2::PgoFnHint::Cold
                                };
                            }
                            if ctx.v2_perfetto_trace.should_trace(root_rva, ctx.pgo_hot_rvas) {
                                let eo = fn_eopts_owned.get_or_insert_with(|| eopts.clone());
                                eo.perfetto_trace_rva = Some(root_rva);
                            }
                            let eff_eopts = fn_eopts_owned.as_ref().unwrap_or(eopts);
                            let pmask = ctx.v2_param_private_masks.get(&guest_va).copied().unwrap_or(0);
                            aot_x86_ir::passes::run_pipeline_with_private_params(
                                &mut v2_fn,
                                &fn_tcfg,
                                ctx.v2_callee_no_escape,
                                pmask,
                                &lcfg.rdata_ranges,
                                ctx.v2_allocators,
                            );
                            let v2_emit_res = aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                                &v2_fn,
                                &sym,
                                eff_eopts,
                                true,
                                ctx.v2_fast_callees,
                            );
                            if let Err(aot_llvm_v2::EmitError::InvariantViolation(msg)) = &v2_emit_res {
                                return Err(format!("v2 invariant violation in {sym}: {msg}"));
                            }
                            if let Ok((fn_ir, intrs, needs_deopt)) = v2_emit_res {
                                if !needs_deopt || ctx.v2_deopt {
                                    ir.push_str(&fn_ir);
                                    ir.push('\n');
                                    shard_v2_intrinsics.extend(intrs);
                                    let mut emitted_st_sym: Option<String> = None;
                                    let mut emitted_st_has_deopt = false;
                                    if ctx.v2_dual_st_rvas.contains(&root_rva) {
                                        let mut st_fn = v2_fn.clone();
                                        let mut st_tso_cfg = tcfg.clone();
                                        st_tso_cfg.relaxed_tso = true;
                                        aot_x86_ir::passes::tso_relax::run(&mut st_fn, &st_tso_cfg);
                                        let mut st_opts = eopts.clone();
                                        st_opts.single_thread_guarded = true;
                                        let st_sym = format!("{sym}_st");
                                        if let Ok((st_ir, st_intrs, st_needs_deopt)) =
                                            aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                                                &st_fn,
                                                &st_sym,
                                                &st_opts,
                                                true,
                                                ctx.v2_fast_callees,
                                            )
                                        {
                                            if !st_needs_deopt || ctx.v2_deopt {
                                                ir.push_str(&st_ir);
                                                ir.push('\n');
                                                shard_v2_intrinsics.extend(st_intrs);
                                                shard_defined_syms.insert(st_sym.clone());
                                                emitted_st_sym = Some(st_sym);
                                                emitted_st_has_deopt = st_needs_deopt;
                                            }
                                        }
                                    }
                                    flags |= AOT_FLAG_NATIVE_BODY;
                                    if needs_deopt || emitted_st_has_deopt {
                                        flags |= aot_cfg::abi_shape::C86_META_FLAG_HAS_DEOPT as u32;
                                    }
                                    native_count += 1;
                                    emitted_entry_sym = Some(sym.clone());
                                    shard_defined_syms.insert(sym.clone());
                                    entries.push(MetaEntry {
                                        guest_rva: root_rva,
                                        guest_size,
                                        flags,
                                        sym: emitted_entry_sym,
                                        st_sym: emitted_st_sym,
                                        shape_id: emitted_shape_id,
                                        param_ret_desc: emitted_shape_desc,
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        let lifted_owned;
        let meta_owned;
        let (sb_ref, meta_ref, from_prepass) = if let Some(sb) = ctx.lifted_sbs.get(&guest_va) {
            let meta = ctx.lifted_metas.get(&guest_va).ok_or_else(|| {
                format!(
                    "invariant violation: lifted function {guest_va:#x} ({sym}) missing from lifted_metas"
                )
            })?;
            (Ok(sb), Ok(meta), true)
        } else {
            let v1_fn_relaxed = ctx.effective_relaxed_tso
                || (ctx.selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off
                    && ctx.v2_sharded_allowed_rvas.map_or(false, |s| s.contains(&root_rva))
                    && !ctx.v2_selective_strict_vas.contains(&guest_va));
            match aot_cfg::lift_pe_function(ctx.pe, f, v1_fn_relaxed) {
                Ok(lf) => {
                    meta_owned = SuperBlockMetadata::from_lifted(
                        &lf,
                        ctx.imm_ranges.to_vec(),
                        ctx.pe.image_base,
                    );
                    lifted_owned = lf.sb;
                    (Ok(&lifted_owned), Ok(&meta_owned), false)
                }
                Err(e) => (Err(e), Err(()), false),
            }
        };

        let mut fn_continuations: Vec<(u32, u32, String)> = Vec::new();
        match (sb_ref, meta_ref) {
            (Ok(sb), Ok(fn_meta)) => {
                if is_safe_aot_body(sb) {
                    if ctx.use_aot_jit {
                        match aot_jit::compile_superblock_aot_jit(
                            &sym,
                            sb,
                            &aot_jit_pool,
                            ctx.effective_relaxed_tso,
                        ) {
                            Ok(fn_asm) => {
                                asm_buf.push_str(&fn_asm);
                                flags |= AOT_FLAG_NATIVE_BODY;
                                native_count += 1;
                                emitted_body = true;
                            }
                            Err(e) => {
                                let key = e
                                    .split_whitespace()
                                    .take(8)
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                *fallback_reasons.entry(key.clone()).or_insert(0) += 1;
                                fallback_rvas.push((root_rva, key));
                            }
                        }
                    } else {
                        let single_spec_storage;
                        let self_fast = if from_prepass {
                            ctx.fast_specs.get(&guest_va).ok_or_else(|| {
                                format!(
                                    "invariant violation: lifted function {guest_va:#x} ({sym}) missing from module fast_specs"
                                )
                            })?
                        } else {
                            single_spec_storage = aot_cfg::compute_single_fn_fast_abi(sb);
                            &single_spec_storage
                        };
                        let fast_callees_opt = if !shard_fast_callees.is_empty() {
                            Some(&shard_fast_callees)
                        } else {
                            None
                        };
                        let (fn_shape_id, fn_shape_desc) = if ctx.v2_deopt && ctx.v2_c86meta {
                            ctx.fn_shape_ids
                                .get(&guest_va)
                                .copied()
                                .unwrap_or((aot_cfg::abi_shape::SHAPE_ID_GENERIC, 0))
                        } else {
                            (aot_cfg::abi_shape::SHAPE_ID_GENERIC, 0)
                        };
                        let use_direct_shape = ctx.v2_deopt
                            && ctx.v2_c86meta
                            && fn_shape_id < aot_cfg::abi_shape::SHAPE_ID_GENERIC;
                        let v1_fn_relaxed = ctx.effective_relaxed_tso
                            || (ctx.selective_tso_mode != aot_x86_ir::passes::tso_classify::SelectiveTsoMode::Off
                                && ctx.v2_sharded_allowed_rvas.map_or(false, |s| s.contains(&root_rva))
                                && !ctx.v2_selective_strict_vas.contains(&guest_va));
                        match translate_superblock_with_meta(
                            &sym,
                            sb,
                            TranslateOptions {
                                has_volatile_metadata: v1_fn_relaxed,
                                linkage: ctx.linkage,
                                omit_declarations: true,
                                noinline_thunk_call: false,
                                enable_continuations: ctx.enable_continuations && !use_direct_shape,
                                cold_thunks: ctx.cold_thunks,
                                external_fast_abi: ctx.sharded || (ctx.v2_deopt && ctx.v2_c86meta),
                                stress_deopt_rate: ctx.stress_deopt_rate,
                                stress_deopt_rva: ctx.stress_deopt_rva,
                                v2_rai_bare_ret: ctx.v2_rai_bare_ret,
                                v2_deopt: ctx.v2_deopt,
                                omit_outer_thunk: use_direct_shape,
                            },
                            self_fast,
                            fast_callees_opt,
                            fn_meta,
                        ) {
                            Ok(fn_ir) => {
                                direct_call_sites +=
                                    fn_ir.matches("call fastcc ").count().saturating_sub(1);
                                ir.push_str(&fn_ir);
                                ir.push('\n');
                                flags |= AOT_FLAG_NATIVE_BODY;
                                native_count += 1;
                                emitted_body = true;
                                emitted_shape_id = fn_shape_id;
                                emitted_shape_desc = fn_shape_desc;
                                emitted_entry_sym = Some(if use_direct_shape {
                                    format!("{sym}_fast")
                                } else {
                                    sym.clone()
                                });
                                if ctx.v2_deopt {
                                    flags |= aot_cfg::abi_shape::C86_META_FLAG_HAS_DEOPT as u32;
                                    if self_fast.rai_safe {
                                        flags |= aot_cfg::abi_shape::C86_META_FLAG_RAI_SAFE as u32;
                                    }
                                }
                                shard_defined_syms.insert(sym.clone());
                                if ctx.enable_continuations && self_fast.needs_ctx_ptr {
                                    for (cont_va, _) in
                                        extract_post_call_continuations(sb, fast_callees_opt)
                                    {
                                        let cont_rva =
                                            cont_va.wrapping_sub(ctx.pe.image_base) as u32;
                                        let cont_size =
                                            primary_span.1.saturating_sub(cont_rva).max(1);
                                        fn_continuations.push((
                                            cont_rva,
                                            cont_size,
                                            format!("c86_aot_cont_{cont_rva:08x}"),
                                        ));
                                    }
                                }
                            }
                            Err(e) => {
                                let key = e
                                    .split_whitespace()
                                    .take(8)
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                *fallback_reasons.entry(key.clone()).or_insert(0) += 1;
                                fallback_rvas.push((root_rva, key));
                            }
                        }
                    }
                } else {
                    let key = "unsafe_terminator(trap/syscall)".to_string();
                    *fallback_reasons.entry(key.clone()).or_insert(0) += 1;
                    fallback_rvas.push((root_rva, key));
                }
            }
            (Err(e), _) => {
                let key = format!(
                    "lift_err:{}",
                    e.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
                );
                *fallback_reasons.entry(key.clone()).or_insert(0) += 1;
                fallback_rvas.push((root_rva, key));
            }
            _ => {}
        }

        if !emitted_body {
            stub_count += 1;
        }
        entries.push(MetaEntry {
            guest_rva: root_rva,
            guest_size,
            flags,
            sym: if emitted_body { emitted_entry_sym.or(Some(sym)) } else { None },
            st_sym: None,
            shape_id: emitted_shape_id,
            param_ret_desc: emitted_shape_desc,
        });
        for (cont_rva, cont_size, cont_sym) in fn_continuations {
            continuation_count += 1;
            entries.push(MetaEntry {
                guest_rva: cont_rva,
                guest_size: cont_size,
                flags: flags | AOT_FLAG_CONTINUATION,
                sym: Some(cont_sym),
                st_sym: None,
                shape_id: aot_cfg::abi_shape::SHAPE_ID_GENERIC,
                param_ret_desc: 0,
            });
        }
    }

    let (obj_path, obj_bytes_len) = if ctx.use_aot_jit {
        if native_count > 0 {
            let ext = if ctx.sharded {
                format!("shard{shard_idx:03}.S")
            } else {
                "aot_jit.S".to_string()
            };
            let asm_path = ctx.out_dll_path.with_extension(ext);
            let obj_ext = if ctx.sharded {
                format!("shard{shard_idx:03}.obj")
            } else {
                "obj".to_string()
            };
            let shard_obj = ctx.out_dll_path.with_extension(obj_ext);
            fs::write(&asm_path, &asm_buf)
                .map_err(|e| format!("failed to write '{}': {e}", asm_path.display()))?;
            let st = Command::new(ctx.arm64ec_clang)
                .args(["-c", "-O2"])
                .arg(&asm_path)
                .arg("-o")
                .arg(&shard_obj)
                .output()
                .map_err(|e| format!("failed to invoke '{}': {e}", ctx.arm64ec_clang.display()))?;
            let _ = fs::remove_file(&asm_path);
            if !st.status.success() {
                return Err(format!(
                    "aot-jit asm failed on shard {shard_idx}: {}",
                    String::from_utf8_lossy(&st.stderr)
                ));
            }
            let len = fs::metadata(&shard_obj)
                .map(|m| m.len() as usize)
                .unwrap_or(0);
            (Some(shard_obj), len)
        } else {
            (None, 0)
        }
    } else if ctx.sharded {
        if native_count > 0 {
            let mut declared_ext: BTreeSet<String> = BTreeSet::new();
            let mut ext_decls = String::new();
            let mut rest = ir.as_str();
            while let Some(pos) = rest.find("@\"c86_aot_fn_") {
                let after = &rest[pos + 2..];
                if let Some(end_q) = after.find('"') {
                    let full = &after[..end_q];
                    if let Some(base_sym) = full.strip_suffix("_fast") {
                        if !shard_defined_syms.contains(base_sym)
                            && declared_ext.insert(base_sym.to_string())
                        {
                            let cspec = ctx.sym_to_fast_spec.get(base_sym).ok_or_else(|| {
                                format!(
                                    "invariant violation: cross-shard callee '{base_sym}_fast' missing from sym_to_fast_spec"
                                )
                            })?;
                            let rty = fast_abi_ret_type_ex(cspec, ctx.v2_deopt);
                            let ptys = fast_abi_param_types(cspec);
                            writeln!(
                                ext_decls,
                                "declare dso_local {} {rty} @\"{base_sym}_fast\"({})", aot_llvm::aot_cc_ir(),
                                ptys.join(", ")
                            )
                            .unwrap();
                        }
                    }
                    rest = &after[end_q + 1..];
                } else {
                    break;
                }
            }
            ir.push_str(&ext_decls);
            emit_llvm_declarations_with(&mut ir, true, true);
            if ir.contains("!invariant.load !99") || ir.contains("!c86.tso.st_only !99") || ir.contains("!prof !98") || ir.contains("!llvm.loop !96") {
                let _ = writeln!(ir, "!95 = !{{!\"llvm.loop.unroll.disable\"}}\n!96 = distinct !{{!96, !95}}\n!98 = !{{!\"branch_weights\", i32 100000, i32 1}}\n!99 = !{{}}");
            }
            if ir.contains("@llvm.aarch64.dmb") {
                let _ = writeln!(ir, "declare void @llvm.aarch64.dmb(i32)");
            }
            if ctx.sharded && ctx.use_v2_ir {
                append_dedup_v2_intrinsics(&mut ir, &shard_v2_intrinsics);
            } else {
                append_dedup_v2_intrinsics(&mut ir, ctx.v2_intrinsics);
            }
            let shard_is_cold = ctx.pgo_hot_rvas.is_some_and(|hot| {
                !chunk.iter().any(|f| hot.contains(&f.root_rva))
            });
            let shard_opt = if shard_is_cold { ctx.opt_level.min(1) } else { ctx.opt_level };
            let compile_out = aot_llvm_sys::compile_ir_ex(
                &ir,
                ctx.target_triple,
                "generic",
                ctx.target_features,
                shard_opt,
                ctx.effective_relaxed_tso,
                true,
            )
            .map_err(|e| format!("LLVM O{} failed on shard {shard_idx}: {e}", ctx.opt_level))?;
            let shard_obj = ctx
                .out_dll_path
                .with_extension(format!("shard{shard_idx:03}.obj"));
            let len = compile_out.object_bytes.len();
            fs::write(&shard_obj, &compile_out.object_bytes)
                .map_err(|e| format!("failed to write '{}': {e}", shard_obj.display()))?;
            (Some(shard_obj), len)
        } else {
            (None, 0)
        }
    } else {
        dedup_and_sort_meta_entries(&mut entries);
        let emit_ext_call_stub = ctx.v2_deopt || ctx.use_v2_ir;
        emit_meta_sections(
            &mut ir,
            ctx.pe,
            &entries,
            false,
            ctx.required_isa_flags,
            ctx.tso_relaxed,
            ctx.v2_c86meta,
            ctx.v2_deopt,
            emit_ext_call_stub,
            ctx.v2_direct_call_edges,
        );
        emit_llvm_declarations_with(&mut ir, !ctx.v2_deopt, !emit_ext_call_stub);
        if ir.contains("!invariant.load !99") || ir.contains("!c86.tso.st_only !99") || ir.contains("!prof !98") || ir.contains("!llvm.loop !96") {
            let _ = writeln!(ir, "!95 = !{{!\"llvm.loop.unroll.disable\"}}\n!96 = distinct !{{!96, !95}}\n!98 = !{{!\"branch_weights\", i32 100000, i32 1}}\n!99 = !{{}}");
        }
        if ir.contains("@llvm.aarch64.dmb") {
            let _ = writeln!(ir, "declare void @llvm.aarch64.dmb(i32)");
        }
        append_dedup_v2_intrinsics(&mut ir, ctx.v2_intrinsics);
        eprintln!(
            "Generated LLVM IR: {} bytes ({} native bodies, {} continuations, {} fallback stubs, {} bisect_excluded, {} meta entries, {} direct fastcc calls, rcpc2={})",
            ir.len(),
            native_count,
            continuation_count,
            stub_count,
            bisect_excluded_count,
            entries.len(),
            direct_call_sites,
            ctx.enable_rcpc2
        );
        let compile_out = aot_llvm_sys::compile_ir_ex(
            &ir,
            ctx.target_triple,
            "generic",
            ctx.target_features,
            ctx.opt_level,
            ctx.effective_relaxed_tso,
            true,
        )
        .map_err(|e| format!("LLVM 21 compilation of .aot.dll module failed: {e}"))?;
        let obj_path = ctx.out_dll_path.with_extension("obj");
        let len = compile_out.object_bytes.len();
        fs::write(&obj_path, &compile_out.object_bytes)
            .map_err(|e| format!("failed to write '{}': {e}", obj_path.display()))?;
        (Some(obj_path), len)
    };

    Ok(ShardOutput {
        entries,
        native_count,
        stub_count,
        bisect_excluded_count,
        fallback_reasons,
        fallback_rvas,
        obj_path,
        obj_bytes_len,
        shard_idx,
        elapsed_secs: shard_t0.elapsed().as_secs_f64(),
        start_ns: shard_start_ns,
        end_ns: ctx.compile_t0.elapsed().as_nanos() as u64,
        worker_tid: (shard_idx as u32 % 64) + 10,
        first_rva,
        last_rva,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_fn(rva: u32, size: u32) -> aot_cfg::FunctionSpanSet {
        aot_cfg::FunctionSpanSet {
            root_rva: rva,
            spans: vec![(rva, rva + size)],
            unwind_flags: 0,
            is_leaf_discovered: false,
        }
    }

    fn empty_bisect() -> BisectFilter {
        BisectFilter {
            only_rvas: BTreeSet::new(),
            exclude_rvas: BTreeSet::new(),
            bisect_range: None,
        }
    }

    #[test]
    fn partition_shards_splits_on_guest_byte_cap() {
        let funcs = vec![
            mk_fn(0x1000, 50_000),
            mk_fn(0x2000, 50_000),
            mk_fn(0x3000, 50_000),
            mk_fn(0x4000, 10_000),
        ];
        let shards = partition_shards(&funcs, 250, 100_000, &empty_bisect());
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].len(), 2);
        assert_eq!(shards[1].len(), 2);
    }

    #[test]
    fn partition_shards_isolates_oversized_single_function() {
        let funcs = vec![
            mk_fn(0x1000, 10_000),
            mk_fn(0x2000, 200_000),
            mk_fn(0x3000, 10_000),
        ];
        let shards = partition_shards(&funcs, 250, 131_072, &empty_bisect());
        assert_eq!(shards.len(), 3);
        assert_eq!(shards[0].len(), 1);
        assert_eq!(shards[1].len(), 1);
        assert_eq!(shards[2].len(), 1);
    }

    #[test]
    fn partition_shards_respects_max_funcs_and_zero_byte_cap() {
        let funcs = vec![
            mk_fn(0x1000, 100),
            mk_fn(0x2000, 100),
            mk_fn(0x3000, 100),
            mk_fn(0x4000, 100),
            mk_fn(0x5000, 100),
        ];
        let shards = partition_shards(&funcs, 2, 0, &empty_bisect());
        assert_eq!(shards.len(), 3);
        assert_eq!(shards[0].len(), 2);
        assert_eq!(shards[1].len(), 2);
        assert_eq!(shards[2].len(), 1);
    }

    #[test]
    fn partition_shards_lpt_balances_ir_weights_colocates_leaves_and_aligns_waves() {
        // 2 heavy functions + 4 tiny leaf helpers on the same 4KiB page (0x1000..0x10f0).
        let funcs = vec![
            mk_fn(0x1000, 64),
            mk_fn(0x1040, 64),
            mk_fn(0x1080, 64),
            mk_fn(0x10c0, 64),
            mk_fn(0x5000, 10_000),
            mk_fn(0x9000, 10_000),
        ];
        let mut weights = BTreeMap::new();
        weights.insert(0x1000, 50);
        weights.insert(0x1040, 50);
        weights.insert(0x1080, 50);
        weights.insert(0x10c0, 50);
        weights.insert(0x5000, 5_000);
        weights.insert(0x9000, 5_000);

        let shards = partition_shards_lpt(&funcs, &weights, &BTreeMap::new(), None, 250, 12_000, 2, &empty_bisect());
        assert_eq!(shards.len(), 2, "2 heavy funcs + 1 leaf-page group should pack into 2 balanced shards");
        // Verify all 4 leaf helpers on page 0x1000 stayed co-located in the same shard.
        let leaf_shards: Vec<usize> = [0x1000u32, 0x1040, 0x1080, 0x10c0]
            .iter()
            .map(|rva| shards.iter().position(|sh| sh.iter().any(|f| f.root_rva == *rva)).unwrap())
            .collect();
        assert!(leaf_shards.iter().all(|&s| s == leaf_shards[0]), "same-4KiB-page <=128B leaves must stay co-located: {leaf_shards:?}");
    }
}

#[cfg(test)]
mod v48_pgo_tests {
    use super::*;

    #[test]
    fn parse_pgo_profile_text_handles_raw_log_and_standalone_formats() {
        let raw_log = r#"
0024:err:cross86: AOT loaded .aot.dll base=0x180000000 guest_base=0x140000000
0024:err:cross86: AOT_PROFILE[exit] top_hits=0x140001660:50000 | top_ext_calls=0x7ff00000:10
0024:err:cross86: AOT_PROFILE_RVA[exit] 0x1660:50000 0x1820:32000 0x21b0:1500
0024:err:cross86: AOT_PROFILE_RVA[periodic] 0x1660:1000
"#;
        let parsed = parse_pgo_profile_text(raw_log);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed.get(&0x1660), Some(&51000));
        assert_eq!(parsed.get(&0x1820), Some(&32000));
        assert_eq!(parsed.get(&0x21b0), Some(&1500));

        let standalone = "# hot coremark functions\n0x1660:42000\n0x1820\n{\"0x21b0\": 99}\n";
        let parsed2 = parse_pgo_profile_text(standalone);
        assert_eq!(parsed2.get(&0x1660), Some(&42000));
        assert_eq!(parsed2.get(&0x1820), Some(&1));
        assert_eq!(parsed2.get(&0x21b0), Some(&99));
    }

    #[test]
    fn v49_p13_partition_shards_lpt_colocates_call_graph_neighbors() {
        let mk = |rva: u32, sz: u32| aot_cfg::FunctionSpanSet {
            root_rva: rva,
            spans: vec![(rva, rva + sz)],
            is_leaf_discovered: false,
            unwind_flags: 0,
        };
        let funcs = vec![mk(0x1000, 300), mk(0x2000, 300), mk(0x5000, 300), mk(0x6000, 300)];
        let mut weights = BTreeMap::new();
        for f in &funcs {
            weights.insert(f.root_rva, 100);
        }
        let mut edges = BTreeMap::new();
        edges.insert(0x1000, vec![0x5000]);
        edges.insert(0x2000, vec![0x6000]);
        let shards = partition_shards_lpt(&funcs, &weights, &edges, None, 2, 100_000, 2, &BisectFilter { exclude_rvas: BTreeSet::new(), only_rvas: BTreeSet::new(), bisect_range: None });
        assert_eq!(shards.len(), 2);
        let s0: BTreeSet<u32> = shards[0].iter().map(|f| f.root_rva).collect();
        let s1: BTreeSet<u32> = shards[1].iter().map(|f| f.root_rva).collect();
        assert_eq!(s0.contains(&0x1000), s0.contains(&0x5000), "caller/callee 0x1000/0x5000 must co-locate: s0={s0:?}, s1={s1:?}");
        assert_eq!(s1.contains(&0x2000), s1.contains(&0x6000), "caller/callee 0x2000/0x6000 must co-locate: s0={s0:?}, s1={s1:?}");
    }

    #[test]
    fn v50_p14_pgo_weighted_shard_clustering_colocates_hot_pair() {
        let mk = |rva: u32, sz: u32| aot_cfg::FunctionSpanSet {
            root_rva: rva,
            spans: vec![(rva, rva + sz)],
            is_leaf_discovered: false,
            unwind_flags: 0,
        };
        // 0x1000 has a cold edge to 0x2000 and a hot edge to 0x5000 (with 0x3000/0x4000 filling shards).
        let funcs = vec![
            mk(0x1000, 300),
            mk(0x2000, 300),
            mk(0x3000, 300),
            mk(0x4000, 300),
            mk(0x5000, 300),
            mk(0x6000, 300),
        ];
        let mut weights = BTreeMap::new();
        for f in &funcs {
            weights.insert(f.root_rva, 100);
        }
        let mut edges = BTreeMap::new();
        edges.insert(0x1000, vec![0x2000, 0x5000]);
        edges.insert(0x2000, vec![0x3000, 0x4000]);
        let mut pgo = BTreeMap::new();
        pgo.insert(0x1000, 50_000u64);
        pgo.insert(0x5000, 48_000u64);
        let shards = partition_shards_lpt(
            &funcs,
            &weights,
            &edges,
            Some(&pgo),
            3,
            100_000,
            2,
            &BisectFilter {
                exclude_rvas: BTreeSet::new(),
                only_rvas: BTreeSet::new(),
                bisect_range: None,
            },
        );
        assert_eq!(shards.len(), 2);
        let s0: BTreeSet<u32> = shards[0].iter().map(|f| f.root_rva).collect();
        assert_eq!(
            s0.contains(&0x1000),
            s0.contains(&0x5000),
            "hot PGO pair 0x1000/0x5000 must co-locate in the same shard: shards={:?}",
            shards.iter().map(|sh| sh.iter().map(|f| f.root_rva).collect::<Vec<_>>()).collect::<Vec<_>>()
        );
    }
    #[test]
    fn v62_partition_shards_lpt_outlier_does_not_overload_normal_shards() {
        let mk_fn = |rva: u32, len: u32| aot_cfg::FunctionSpanSet {
            root_rva: rva,
            spans: vec![(rva, rva + len)],
            is_leaf_discovered: false,
            unwind_flags: 0,
        };
        let mut funcs = vec![mk_fn(0x1000, 2000)];
        let mut ir_weights = BTreeMap::new();
        ir_weights.insert(0x1000, 500_000);
        let mut call_edges: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for i in 1..=20u32 {
            let rva = 0x1000 + i * 0x1000;
            funcs.push(mk_fn(rva, 256));
            ir_weights.insert(rva, 200);
            call_edges.entry(0x2000).or_default().push(rva);
        }
        let shards = partition_shards_lpt(
            &funcs,
            &ir_weights,
            &call_edges,
            None,
            6,
            0,
            4,
            &BisectFilter {
                exclude_rvas: BTreeSet::new(),
                only_rvas: BTreeSet::new(),
                bisect_range: None,
            },
        );
        assert_eq!(shards.len(), 4);
        let max_shard_len = shards.iter().map(|s| s.len()).max().unwrap();
        assert!(
            max_shard_len <= 10,
            "expected outlier-trimmed LPT to cap normal shard size (got max={max_shard_len}, lens={:?})",
            shards.iter().map(|s| s.len()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn v63_ic_cache_2way_4096_slots_compiles_clean_arm64ec() {
        let mut ir = String::from(
            "target datalayout = \"e-m:w-p:64:64-i32:32-i64:64-i128:128-n32:64-S128\"\n             target triple = \"arm64ec-pc-windows-msvc\"\n\n",
        );
        let dummy_pe = PeImage {
            raw: Vec::new(),
            image_base: 0x1_4000_0000,
            image_size: 0x10000,
            entry_point_rva: 0x1000,
            export_rvas: Vec::new(),
            sections: Vec::new(),
            pdata: Vec::new(),
            has_volatile_metadata: false,
            volatile_access_rvas: BTreeSet::new(),
            volatile_info_ranges: Vec::new(),
            has_writable_code_section: false,
        };
        emit_meta_sections(
            &mut ir,
            &dummy_pe,
            &[],
            false,
            0,
            false,
            true,
            true,
            true,
            &BTreeMap::new(),
        );
        assert!(
            ir.contains("@c86_ic_cache_v2 = dso_local dllexport global [32768 x i64] zeroinitializer, align 64"),
            "expected 8192-slot 4-way seqlock @c86_ic_cache_v2 global"
        );
        assert!(
            ir.contains("@c86_ic_deopt_call_handler_ptr = dso_local dllexport global ptr null, align 8"),
            "expected @c86_ic_deopt_call_handler_ptr export"
        );
        assert!(ir.contains("probe_way3:"), "expected 4-way probe in @__c86_ext_call");
        assert!(ir.contains("seqlock_read:"), "expected seqlock snapshot read in @__c86_ext_call");
        assert!(ir.contains("call_deopt_ic:"), "expected anchor-protected has_deopt IC path in @__c86_ext_call");
        assert!(ir.contains("probe_ic_way3:"), "expected 4-way probe in @__c86_pic1_miss");
        assert!(ir.contains("%has_special_bits = and i64 %body_raw, 3"), "expected PIC-1 !has_deopt && !is_direct_ec guard");
        assert!(ir.contains("@c86_ic_ec_call_handler_ptr"), "expected v65 direct EC IC handler");
        assert!(ir.contains("chk_tail:") && ir.contains("tail_retry:"), "expected v65 inline tail-chain loop");
        assert!(ir.contains("and i64 %hx, 2047"), "expected 2048-set mask");
        aot_llvm_sys::init_aarch64();
        let out = aot_llvm_sys::compile_ir(
            &ir,
            "arm64ec-pc-windows-msvc",
            "generic",
            "",
            2,
        )
        .expect("v63 2-way @c86_ic_cache IR must compile cleanly to ARM64EC COFF");
        assert!(!out.object_bytes.is_empty(), "compiled object must be non-empty");
    }
}
