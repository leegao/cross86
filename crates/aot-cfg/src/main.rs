use std::fs;
use std::time::Instant;

use aot_cfg::audit_pe_binary;

fn main() {
    let binaries = [
        (
            "d3d11_bc7_sample.exe",
            "/working_dir/c_0df5b0716ec8cf89/hangover_bundle/proot-qemu/d3d11_bc7_sample.exe",
        ),
        (
            "AIO-Graphics-Test.exe",
            "/working_dir/c_0df5b0716ec8cf89/build_env_archives/AIO-Graphics-Test.exe",
        ),
        (
            "KittyToy.exe",
            "/working_dir/c_0df5b0716ec8cf89/artifacts/KittyToy/KittyToy.exe",
        ),
    ];

    let mut json_entries = Vec::new();
    let mut total_funcs = 0usize;
    let mut total_lift_ok = 0usize;
    let mut total_lift_err = 0usize;

    for (name, path) in binaries {
        let t0 = Instant::now();
        let rep = audit_pe_binary(name, path).expect("audit failed");
        let elapsed = t0.elapsed().as_secs_f64();
        total_funcs += rep.logical_functions;
        total_lift_ok += rep.lift_ok;
        total_lift_err += rep.lift_err;

        println!(
            "=== {} ({:.2}s) ===",
            rep.name, elapsed
        );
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
        println!("  strict_disqualified_reasons: {:?}", rep.funcs_disqualified_strict_reasons);
        if !rep.lift_error_kinds.is_empty() {
            println!("  lift_error_kinds: {:?}", rep.lift_error_kinds);
        }
        json_entries.push(rep.to_json());
    }

    println!(
        "\n=== GRAND TOTAL ACROSS ALL 3 BINARIES: logical={}, lift_ok={}, lift_err={} ===",
        total_funcs, total_lift_ok, total_lift_err
    );

    let out_json = format!("[\n{}\n]\n", json_entries.join(",\n"));
    let out_path = "/working_dir/c_4a0814259d6261f0/artifacts/tmp/safety_report_all3.json";
    fs::write(out_path, &out_json).expect("write safety report json");
    println!("Wrote machine-readable report to {}", out_path);
}
