use std::fs;
use std::path::Path;
use std::time::Instant;

use aot_cfg::audit_pe_binary;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_path = String::from("artifacts/tmp/safety_report.json");
    let mut pe_paths: Vec<String> = Vec::new();
    for a in args.iter().skip(1) {
        if let Some(p) = a.strip_prefix("--out=") {
            out_path = p.to_string();
        } else {
            pe_paths.push(a.clone());
        }
    }
    if pe_paths.is_empty() {
        eprintln!("Usage: aot-cfg [--out=<report.json>] <pe1.exe> [pe2.exe ...]");
        std::process::exit(1);
    }

    let mut json_entries = Vec::new();
    let mut total_funcs = 0usize;
    let mut total_lift_ok = 0usize;
    let mut total_lift_err = 0usize;

    for path in &pe_paths {
        let name = Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path.as_str());
        let t0 = Instant::now();
        let rep = audit_pe_binary(name, path).expect("audit failed");
        let elapsed = t0.elapsed().as_secs_f64();
        total_funcs += rep.logical_functions;
        total_lift_ok += rep.lift_ok;
        total_lift_err += rep.lift_err;

        println!("=== {} ({:.2}s) ===", rep.name, elapsed);
        println!(
            "  pdata={} -> logical={} (multi_span={}, non_empty={}, empty={}), vol_meta={}, rw_code={}",
            rep.raw_pdata_entries,
            rep.logical_functions,
            rep.multi_span_functions,
            rep.non_empty_functions,
            rep.empty_functions,
            rep.has_volatile_metadata,
            rep.has_writable_code_section
        );
        println!(
            "  lift_ok={}/{} ({:.2}%), lift_err={}, bbs={}, x86_insns={}, ir_ops={}",
            rep.lift_ok,
            rep.non_empty_functions,
            100.0 * rep.lift_ok as f64 / rep.non_empty_functions.max(1) as f64,
            rep.lift_err,
            rep.total_bbs,
            rep.total_x86_insns,
            rep.total_ir_ops
        );
        println!(
            "  jump_tables: msvc={}, gcc_movsxd={}, iat_tail={}, vtable_reg_tail={}, direct_ext_tail={}, mid_tail={}",
            rep.jump_tables_msvc_recovered,
            rep.jump_tables_gcc_movsxd_recovered,
            rep.indirect_jmp_iat_tailcall,
            rep.indirect_jmp_vtable_or_reg_tailcall,
            rep.direct_external_tailcalls,
            rep.mid_func_tail_jumps
        );
        println!(
            "  features: eh_or_uh={} ({:.1}%), needs_ctx={} ({:.1}%), ldmxcsr={}, rsp_realign={}, non_const_rsp_sub={}, non_const_rsp_mov={}",
            rep.funcs_eh_or_uh,
            100.0 * rep.funcs_eh_or_uh as f64 / rep.logical_functions.max(1) as f64,
            rep.funcs_needs_ctx,
            100.0 * rep.funcs_needs_ctx as f64 / rep.non_empty_functions.max(1) as f64,
            rep.funcs_ldmxcsr,
            rep.funcs_rsp_realign,
            rep.funcs_non_const_rsp_sub,
            rep.funcs_non_const_rsp_mov
        );
        println!(
            "  SafetyAnalyzer: strict_eh_eligible={}/{} ({:.1}%), best_effort_eh_eligible={}/{} ({:.1}%)",
            rep.funcs_eligible_strict_eh,
            rep.non_empty_functions,
            100.0 * rep.funcs_eligible_strict_eh as f64 / rep.non_empty_functions.max(1) as f64,
            rep.funcs_eligible_best_effort_eh,
            rep.non_empty_functions,
            100.0 * rep.funcs_eligible_best_effort_eh as f64 / rep.non_empty_functions.max(1) as f64
        );
        println!(
            "  strict_disqualified_reasons: {:?}",
            rep.funcs_disqualified_strict_reasons
        );
        if !rep.lift_error_kinds.is_empty() {
            println!("  lift_error_kinds: {:?}", rep.lift_error_kinds);
        }
        json_entries.push(rep.to_json());
    }

    println!(
        "\n=== GRAND TOTAL ACROSS ALL {} BINARIES: logical={}, lift_ok={}, lift_err={} ===",
        pe_paths.len(),
        total_funcs,
        total_lift_ok,
        total_lift_err
    );

    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create report parent dir");
        }
    }
    let out_json = format!("[\n{}\n]\n", json_entries.join(",\n"));
    fs::write(&out_path, &out_json).expect("write safety report json");
    println!("Wrote machine-readable report to {}", out_path);
}
