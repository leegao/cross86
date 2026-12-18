//! Research CLI for side-by-side AOT-JIT vs. AOT-LLVM-ARM64EC optimization-barrier
//! analysis across real PE binaries (`KittyToy.exe`, `cpu_fidelity_suite.exe`,
//! `AIO-Graphics-Test.exe`, `d3d11_bc7_sample.exe`, and synthetic benchmarks).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use aarch64_ir::{BranchTarget, ExitReason, ExitTarget, SuperBlock, TerminatorKind};
use aot_cfg::{FastAbiSpec, PeImage};
use aot_llvm::research::{
    BarrierReport, InsnBreakdown, analyze_barriers, compile_jit_words, count_ir_opcodes,
    disasm_coff_by_symbol, disasm_jit_words, gpr_name, make_jit_config,
};
use aot_llvm::{
    EmitLinkage, SuperBlockMetadata, TranslateOptions, emit_llvm_declarations,
    translate_superblock_with_meta,
};

fn is_safe_aot_body(sb: &SuperBlock) -> bool {
    let is_safe_exit = |reason: ExitReason, target: ExitTarget| -> bool {
        !matches!(target, ExitTarget::None) && !matches!(reason, ExitReason::Syscall(_))
    };
    for (_, blk) in sb.blocks() {
        let Some(term) = blk.terminator() else { return false; };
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

fn has_unresolved_call_truncation(
    sb: &SuperBlock,
    fast_callees: &BTreeMap<u64, (String, FastAbiSpec)>,
) -> bool {
    for (_, blk) in sb.blocks() {
        if let Some(term) = blk.terminator() {
            if let TerminatorKind::Call { target, .. } = term.kind() {
                match target {
                    ExitTarget::Guest(ip) => {
                        if !fast_callees.contains_key(&ip) {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
        }
    }
    false
}

struct LiftedFn {
    rva: u32,
    va: u64,
    sym: String,
    sb: SuperBlock,
    meta: SuperBlockMetadata,
}

fn lift_pe_functions(pe: &PeImage, max_funcs: usize, target_rva: Option<u32>) -> Vec<LiftedFn> {
    let funcs = pe.build_logical_functions();
    let imm_ranges = pe.immutable_va_ranges();
    let mut out = Vec::new();
    let mut seen_target = false;
    for func in funcs.iter() {
        let is_target = target_rva == Some(func.root_rva);
        if out.len() >= max_funcs && !is_target {
            if target_rva.is_none() || seen_target {
                break;
            }
            continue;
        }
        if let Ok(lf) = aot_cfg::lift_pe_function(pe, func, false) {
            let meta = SuperBlockMetadata::from_lifted(&lf, imm_ranges.clone(), pe.image_base);
            let sb = lf.sb;
            if !is_safe_aot_body(&sb) {
                continue;
            }
            let va = pe.image_base + func.root_rva as u64;
            let sym = format!("c86_aot_fn_{:08x}", func.root_rva);
            if is_target {
                seen_target = true;
            }
            out.push(LiftedFn {
                rva: func.root_rva,
                va,
                sym,
                sb,
                meta,
            });
        }
    }
    out
}

fn format_gpr_list(regs: &[u8]) -> String {
    regs.iter().map(|&g| gpr_name(g)).collect::<Vec<_>>().join(",")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: aot_research <pe_path> [--max-funcs N] [--full-only] [--top-bloat K] [--min-jit M] [--rcpc2] [--rva 0xHEX] [--dump-a64ir] [--dump-raw-ir] [--dump-opt-ir] [--dump-asm]"
        );
        std::process::exit(1);
    }

    let pe_path = &args[1];
    let mut max_funcs: usize = 300;
    let mut full_only = false;
    let mut top_bloat: usize = 15;
    let mut min_jit: usize = 15;
    let mut rcpc2 = false;
    let mut target_rva: Option<u32> = None;
    let mut dump_a64ir = false;
    let mut dump_raw_ir = false;
    let mut dump_opt_ir = false;
    let mut dump_asm = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--max-funcs" => {
                i += 1;
                max_funcs = args[i].parse().expect("valid --max-funcs");
            }
            "--full-only" => full_only = true,
            "--top-bloat" => {
                i += 1;
                top_bloat = args[i].parse().expect("valid --top-bloat");
            }
            "--min-jit" => {
                i += 1;
                min_jit = args[i].parse().expect("valid --min-jit");
            }
            "--rcpc2" => rcpc2 = true,
            "--rva" => {
                i += 1;
                let s = args[i].trim_start_matches("0x").trim_start_matches("0X");
                target_rva = Some(u32::from_str_radix(s, 16).expect("valid hex --rva"));
            }
            "--dump-a64ir" => dump_a64ir = true,
            "--dump-raw-ir" => dump_raw_ir = true,
            "--dump-opt-ir" => dump_opt_ir = true,
            "--dump-asm" => dump_asm = true,
            other => {
                eprintln!("Unknown flag: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let pe = PeImage::load(pe_path).expect("load PE");
    let mut lifted = lift_pe_functions(&pe, max_funcs, target_rva);
    // Keep only functions that translate cleanly so fast_callees has zero undefined symbols.
    lifted.retain(|lf| {
        let single_spec = aot_cfg::compute_single_fn_fast_abi(&lf.sb);
        translate_superblock_with_meta(
            &lf.sym,
            &lf.sb,
            TranslateOptions {
                has_volatile_metadata: false,
                linkage: EmitLinkage::ExternalArm64ec,
                omit_declarations: true,
                noinline_thunk_call: false,
                enable_continuations: false,
                cold_thunks: false,
                external_fast_abi: false,
                    ..Default::default()
    },
            &single_spec,
            None,
            &lf.meta,
        )
        .is_ok()
    });
    let sb_map: BTreeMap<u64, &SuperBlock> = lifted.iter().map(|f| (f.va, &f.sb)).collect();
    let fast_specs = aot_cfg::compute_module_fast_abi(&sb_map);
    let fast_callees: BTreeMap<u64, (String, FastAbiSpec)> = lifted
        .iter()
        .filter_map(|f| fast_specs.get(&f.va).map(|s| (f.va, (f.sym.clone(), s.clone()))))
        .collect();

    let jit_cfg = make_jit_config();

    if let Some(rva) = target_rva {
        let Some(lf) = lifted.iter().find(|f| f.rva == rva) else {
            eprintln!("RVA 0x{rva:08x} not found among lifted functions.");
            std::process::exit(1);
        };
        let spec = &fast_specs[&lf.va];
        let jit_words = compile_jit_words(&lf.sb, jit_cfg).expect("JIT compile");
        let (jit_bd, jit_lines) = disasm_jit_words(&jit_words, &lf.sym).expect("JIT disasm");

        // Compile full module so intra-module callees exist (avoids LLVM 21 `#`-declare crash).
        let mut mod_ir = String::with_capacity(2 * 1024 * 1024);
        emit_llvm_declarations(&mut mod_ir);
        let opts = TranslateOptions {
            has_volatile_metadata: false,
            linkage: EmitLinkage::ExternalArm64ec,
            omit_declarations: true,
            noinline_thunk_call: true,
            enable_continuations: false,
            cold_thunks: true,
            external_fast_abi: false,
                ..Default::default()
    };
        let mut target_raw_ir = String::new();
        for f in &lifted {
            let fspec = &fast_specs[&f.va];
            if let Ok(ir) = translate_superblock_with_meta(&f.sym, &f.sb, opts, fspec, Some(&fast_callees), &f.meta) {
                if f.rva == rva {
                    target_raw_ir = ir.clone();
                }
                mod_ir.push_str(&ir);
            }
        }
        let features = if rcpc2 { "+lse,+rcpc,+rcpc-immo" } else { "+lse" };
        aot_llvm_sys::init_aarch64();
        let out = aot_llvm_sys::compile_ir_ex(
            &mod_ir,
            "arm64ec-pc-windows-msvc",
            "generic",
            features,
            2,
            false,
            true,
        )
        .expect("LLVM compile");
        let obj_path = "/tmp/c86_research_rva.obj";
        std::fs::write(obj_path, &out.object_bytes).expect("write obj");
        let map = disasm_coff_by_symbol(obj_path).expect("disasm");
        let _ = std::fs::remove_file(obj_path);

        let fast_sym = format!("#{}_fast", lf.sym);
        let thunk_sym = format!("#{}", lf.sym);
        let fast_disasm = map.get(&fast_sym).cloned().unwrap_or_default();
        let thunk_disasm = map.get(&thunk_sym).cloned().unwrap_or_default();
        let llvm_bd = &fast_disasm.breakdown;
        let barriers = analyze_barriers(spec, &jit_bd, llvm_bd, &fast_disasm.lines);
        let ratio = if jit_bd.total == 0 { 0.0 } else { llvm_bd.total as f64 / jit_bd.total as f64 };

        println!("=== DEEP-DIVE: {} (rva=0x{:08x}, va=0x{:x}, rcpc2={}) ===", pe_path, lf.rva, lf.va, rcpc2);
        println!(
            "FastAbiSpec: needs_ctx={} has_ret={} may_ee={} intra_calls={} flags_in={}",
            spec.needs_ctx_ptr, spec.has_normal_return, spec.may_early_exit, spec.has_intra_calls, spec.reads_flags_live_in
        );
        println!("  param_gprs ({:2}): [{}]", spec.param_gprs.len(), format_gpr_list(&spec.param_gprs));
        println!("  ret_gprs   ({:2}): [{}]  (sret_spill={})", spec.ret_gprs.len(), format_gpr_list(&spec.ret_gprs), barriers.sret_spill);
        println!("  param_xmms ({:2}): {:?}  ret_xmms ({:2}): {:?}", spec.param_xmms.len(), spec.param_xmms, spec.ret_xmms.len(), spec.ret_xmms);
        println!(
            "  roundtrip_callee_saved_gprs: [{}]  roundtrip_rsp={}  spill_helper_calls={}",
            format_gpr_list(&barriers.roundtrip_callee_saved_gprs),
            barriers.roundtrip_rsp,
            barriers.spill_helper_calls
        );
        println!("SIZE: JIT={} insns | LLVM_fast={} insns ({:.3}x, delta={:+}) | Thunk={} insns",
            jit_bd.total, llvm_bd.total, ratio, llvm_bd.total as isize - jit_bd.total as isize, thunk_disasm.breakdown.total);
        println!("{}", jit_bd.summary_line("AOT-JIT"));
        println!("{}", llvm_bd.summary_line("LLVM _fast"));
        println!("{}", thunk_disasm.breakdown.summary_line("LLVM thunk"));

        let op_counts = count_ir_opcodes(&lf.sb);
        let mut top_ops: Vec<(String, usize)> = op_counts.into_iter().collect();
        top_ops.sort_by(|a, b| b.1.cmp(&a.1));
        let top_ops_str: Vec<String> = top_ops.into_iter().take(12).map(|(k, v)| format!("{k}:{v}")).collect();
        println!("Top aarch64-ir ops: {}", top_ops_str.join(", "));

        if dump_a64ir {
            println!("\n--- AARCH64-IR ---\n{}", aot_llvm::dump_superblock(&lf.sb));
        }
        if dump_raw_ir {
            println!("\n--- RAW LLVM IR ---\n{}", target_raw_ir);
        }
        if dump_opt_ir {
            println!("\n--- POST-O2 LLVM IR ({fast_sym}) ---");
            let mut in_fn = false;
            for line in out.optimized_ir.lines() {
                if line.starts_with("define ") && line.contains(&fast_sym) {
                    in_fn = true;
                }
                if in_fn {
                    println!("{line}");
                    if line == "}" {
                        break;
                    }
                }
            }
        }
        if dump_asm {
            println!("\n--- AOT-JIT AARCH64 ASM ({} insns) ---", jit_lines.len());
            for l in &jit_lines {
                println!("{l}");
            }
            println!("\n--- LLVM-ARM64EC _fast AARCH64 ASM ({} insns) ---", fast_disasm.lines.len());
            for l in &fast_disasm.lines {
                println!("{l}");
            }
        }
        return;
    }

    // Batch corpus scan mode
    let mut mod_ir = String::with_capacity(2 * 1024 * 1024);
    emit_llvm_declarations(&mut mod_ir);
    let opts = TranslateOptions {
        has_volatile_metadata: false,
        linkage: EmitLinkage::ExternalArm64ec,
        omit_declarations: true,
        noinline_thunk_call: true,
        enable_continuations: false,
        cold_thunks: true,
        external_fast_abi: false,
            ..Default::default()
    };

    let mut eligible: Vec<&LiftedFn> = Vec::new();
    for lf in &lifted {

        let spec = &fast_specs[&lf.va];
        if let Ok(ir) = translate_superblock_with_meta(
            &lf.sym,
            &lf.sb,
            opts,
            spec,
            Some(&fast_callees),
            &lf.meta,
        ) {
            mod_ir.push_str(&ir);
            eligible.push(lf);
        }
    }

    let features = if rcpc2 { "+lse,+rcpc,+rcpc-immo" } else { "+lse" };
    aot_llvm_sys::init_aarch64();
    let out = aot_llvm_sys::compile_ir_ex(
        &mod_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        features,
        2,
        false,
        true,
    )
    .expect("LLVM batch compile");
    let obj_path = "/tmp/c86_research_batch.obj";
    std::fs::write(obj_path, &out.object_bytes).expect("write batch obj");
    let llvm_map = disasm_coff_by_symbol(obj_path).expect("disasm batch obj");
    let _ = std::fs::remove_file(obj_path);

    struct Row {
        rva: u32,
        is_full: bool,
        jit_bd: InsnBreakdown,
        llvm_bd: InsnBreakdown,
        barriers: BarrierReport,
    }

    let mut rows: Vec<Row> = Vec::new();
    let mut agg_jit = InsnBreakdown::default();
    let mut agg_llvm = InsnBreakdown::default();
    let mut sret_count = 0usize;
    let mut sret_excess_insns = 0isize;
    let mut roundtrip_cs_count = 0usize;
    let mut roundtrip_rsp_count = 0usize;
    let mut ee_count = 0usize;
    let mut spill_helper_fns = 0usize;

    for lf in &eligible {
        let is_full = !has_unresolved_call_truncation(&lf.sb, &fast_callees);
        if full_only && !is_full {
            continue;
        }
        let Ok(jit_words) = compile_jit_words(&lf.sb, jit_cfg) else { continue; };
        let Ok((jit_bd, _)) = disasm_jit_words(&jit_words, "batch") else { continue; };
        let fast_sym = format!("#{}_fast", lf.sym);
        let Some(llvm_fd) = llvm_map.get(&fast_sym) else { continue; };
        let llvm_bd = llvm_fd.breakdown;
        let spec = &fast_specs[&lf.va];
        let barriers = analyze_barriers(spec, &jit_bd, &llvm_bd, &llvm_fd.lines);

        agg_jit.add_assign(&jit_bd);
        agg_llvm.add_assign(&llvm_bd);
        if barriers.sret_spill {
            sret_count += 1;
            sret_excess_insns += llvm_bd.total as isize - jit_bd.total as isize;
        }
        if !barriers.roundtrip_callee_saved_gprs.is_empty() {
            roundtrip_cs_count += 1;
        }
        if barriers.roundtrip_rsp {
            roundtrip_rsp_count += 1;
        }
        if barriers.has_early_exit {
            ee_count += 1;
        }
        if barriers.spill_helper_calls > 0 {
            spill_helper_fns += 1;
        }

        rows.push(Row {
            rva: lf.rva,
            is_full,
            jit_bd,
            llvm_bd,
            barriers,
        });
    }

    let ratio = if agg_jit.total == 0 {
        0.0
    } else {
        agg_llvm.total as f64 / agg_jit.total as f64
    };
    println!(
        "=== RESEARCH SCAN: {} (matched={}, full_only={}, rcpc2={}) ===",
        pe_path,
        rows.len(),
        full_only,
        rcpc2
    );
    println!(
        "AGGREGATE: JIT={} | LLVM_fast={} ({:.3}x, delta={:+})",
        agg_jit.total,
        agg_llvm.total,
        ratio,
        agg_llvm.total as isize - agg_jit.total as isize
    );
    println!("{}", agg_jit.summary_line("AOT-JIT"));
    println!("{}", agg_llvm.summary_line("LLVM _fast"));
    println!(
        "BARRIER SUMMARY: sret_spill={}/{} (net_delta={:+}) | roundtrip_callee_saved={}/{} | roundtrip_rsp={}/{} | may_ee={}/{} | spill_helper_fns={}/{}",
        sret_count, rows.len(), sret_excess_insns,
        roundtrip_cs_count, rows.len(),
        roundtrip_rsp_count, rows.len(),
        ee_count, rows.len(),
        spill_helper_fns, rows.len(),
    );
    println!(
        "CATEGORY DELTAS (LLVM - JIT): alu={:+} | mem={:+} | tso={:+} | stack={:+} | cf={:+} | flag/bf={:+} | simd={:+}",
        agg_llvm.scalar_alu as isize - agg_jit.scalar_alu as isize,
        agg_llvm.guest_mem as isize - agg_jit.guest_mem as isize,
        agg_llvm.tso_barrier as isize - agg_jit.tso_barrier as isize,
        agg_llvm.host_stack as isize - agg_jit.host_stack as isize,
        agg_llvm.branch_cf as isize - agg_jit.branch_cf as isize,
        agg_llvm.flag_bitfield as isize - agg_jit.flag_bitfield as isize,
        agg_llvm.simd_fp as isize - agg_jit.simd_fp as isize,
    );

    // Sort by absolute excess (LLVM - JIT) descending
    let mut by_excess: Vec<&Row> = rows.iter().filter(|r| r.jit_bd.total >= min_jit).collect();
    by_excess.sort_by(|a, b| {
        let da = a.llvm_bd.total as isize - a.jit_bd.total as isize;
        let db = b.llvm_bd.total as isize - b.jit_bd.total as isize;
        db.cmp(&da)
    });

    println!("\n--- TOP {} LARGEST EXCESS (LLVM - JIT, min_jit={}) ---", top_bloat, min_jit);
    for r in by_excess.iter().take(top_bloat) {
        let d = r.llvm_bd.total as isize - r.jit_bd.total as isize;
        let rat = r.llvm_bd.total as f64 / r.jit_bd.total as f64;
        let mut tags = String::new();
        if r.barriers.sret_spill {
            let _ = write!(tags, "SRET(ret={}) ", r.barriers.ret_gpr_count);
        }
        if !r.barriers.roundtrip_callee_saved_gprs.is_empty() {
            let _ = write!(tags, "RT_CS({}) ", r.barriers.roundtrip_callee_saved_gprs.len());
        }
        if r.barriers.spill_helper_calls > 0 {
            let _ = write!(tags, "SPILL_H({}) ", r.barriers.spill_helper_calls);
        }
        println!(
            "  0x{:08x} [{}] JIT={:4} LLVM={:4} ({:.2}x, {:+4}) | d_stk={:+4} d_mem={:+4} d_alu={:+4} d_cf={:+3} d_flg={:+3} d_simd={:+3} | in={}/{} out={}/{} | {}",
            r.rva,
            if r.is_full { "F" } else { "T" },
            r.jit_bd.total,
            r.llvm_bd.total,
            rat,
            d,
            r.barriers.stack_excess,
            r.barriers.mem_excess,
            r.barriers.alu_excess,
            r.barriers.cf_excess,
            r.barriers.flag_excess,
            r.barriers.simd_excess,
            r.barriers.param_gpr_count,
            r.barriers.param_xmm_count,
            r.barriers.ret_gpr_count,
            r.barriers.ret_xmm_count,
            tags.trim()
        );
    }

    // Sort by worst ratio (LLVM / JIT) descending
    let mut by_ratio: Vec<&Row> = rows.iter().filter(|r| r.jit_bd.total >= min_jit).collect();
    by_ratio.sort_by(|a, b| {
        let ra = a.llvm_bd.total as f64 / a.jit_bd.total as f64;
        let rb = b.llvm_bd.total as f64 / b.jit_bd.total as f64;
        rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
    });

    println!("\n--- TOP {} WORST RATIO (LLVM / JIT, min_jit={}) ---", top_bloat, min_jit);
    for r in by_ratio.iter().take(top_bloat) {
        let d = r.llvm_bd.total as isize - r.jit_bd.total as isize;
        let rat = r.llvm_bd.total as f64 / r.jit_bd.total as f64;
        println!(
            "  0x{:08x} [{}] JIT={:4} LLVM={:4} ({:.2}x, {:+4}) | d_stk={:+4} d_mem={:+4} d_alu={:+4} d_cf={:+3} d_flg={:+3} d_simd={:+3} | in={}/{} out={}/{}",
            r.rva,
            if r.is_full { "F" } else { "T" },
            r.jit_bd.total,
            r.llvm_bd.total,
            rat,
            d,
            r.barriers.stack_excess,
            r.barriers.mem_excess,
            r.barriers.alu_excess,
            r.barriers.cf_excess,
            r.barriers.flag_excess,
            r.barriers.simd_excess,
            r.barriers.param_gpr_count,
            r.barriers.param_xmm_count,
            r.barriers.ret_gpr_count,
            r.barriers.ret_xmm_count,
        );
    }
}
