//! Phase 3.7: Register-Budget vs. `%state` Traffic Pareto Sweep (`phase3_pareto_sweep`).
//!
//! Empirically sweeps register-passing caps (`6..8` GPRs, `4..8` XMMs) at `-O2` on
//! `arm64ec-pc-windows-msvc` across `bench_rec_call.exe` and the 4 benchmark PE binaries,
//! measuring exact AArch64 instruction count, stack spill count, `%state` overflow count,
//! and 0-forbidden-ARM64EC-register compliance.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use aot_cfg::{
    compute_module_fast_abi_with_budget, lift_pe_function, verify_all_pe_pdata, FastAbiBudget,
    PeImage,
};
use aot_llvm::{
    toolchain, translate_superblock_with_meta, EmitLinkage, SuperBlockMetadata,
    TranslateOptions,
};

struct SweepConfig {
    name: &'static str,
    budget: FastAbiBudget,
}

fn count_insns_and_spills(llvm_objdump: &PathBuf, obj_path: &PathBuf) -> Result<(usize, usize), String> {
    let out = Command::new(llvm_objdump)
        .args(["-d", "--no-show-raw-insn", "--section=.text"])
        .arg(obj_path)
        .output()
        .map_err(|e| format!("llvm-objdump failed: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut insns = 0usize;
    let mut spills = 0usize;
    for line in text.lines() {
        let t = line.trim();
        if let Some((addr, rest)) = t.split_once(':') {
            if !addr.is_empty() && addr.chars().all(|c| c.is_ascii_hexdigit()) && !rest.trim().is_empty() {
                insns += 1;
                let lower = rest.to_ascii_lowercase();
                if lower.contains("[sp")
                    && (lower.contains("str")
                        || lower.contains("stp")
                        || lower.contains("ldr")
                        || lower.contains("ldp"))
                {
                    spills += 1;
                }
            }
        }
    }
    Ok((insns, spills))
}

fn main() -> Result<(), String> {
    aot_llvm_sys::init_aarch64();
    let llvm_mingw = toolchain::require_llvm_mingw(None)?;
    let llvm_objdump = toolchain::llvm_mingw_tool(&llvm_mingw, "llvm-objdump")?;

    let args: Vec<String> = std::env::args().collect();
    let max_funcs: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("--max-funcs="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let work_dir = PathBuf::from(
        std::env::var("CROSS86_ARTIFACTS_DIR")
            .map(|d| format!("{d}/phase3_pareto"))
            .unwrap_or_else(|_| "artifacts/phase3_pareto".to_string()),
    );
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let pe_paths: Vec<String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .collect();

    let configs = [
        SweepConfig {
            name: "6G/4X",
            budget: FastAbiBudget {
                max_param_gprs_with_ctx: 5,
                max_param_gprs_no_ctx: 6,
                max_param_xmms: 4,
                max_ret_gprs: 5,
                max_ret_xmms: 4,
            },
        },
        SweepConfig {
            name: "7G/6X (v2 x7=%state)",
            budget: FastAbiBudget {
                max_param_gprs_with_ctx: 6,
                max_param_gprs_no_ctx: 7,
                max_param_xmms: 6,
                max_ret_gprs: 6,
                max_ret_xmms: 6,
            },
        },
        SweepConfig {
            name: "8G/6X (v2 TEB lazy)",
            budget: FastAbiBudget {
                max_param_gprs_with_ctx: 7,
                max_param_gprs_no_ctx: 8,
                max_param_xmms: 6,
                max_ret_gprs: 6,
                max_ret_xmms: 6,
            },
        },
        SweepConfig {
            name: "8G/8X (v17 default)",
            budget: FastAbiBudget::default(),
        },
    ];

    for pe_path in &pe_paths {
        let pe = PeImage::load(pe_path)?;
        let fname = std::path::Path::new(pe_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(pe_path);
        let (verified_pdata, _) = verify_all_pe_pdata(&pe);

        let logical_fns = pe.build_logical_functions();
        let mut lifted = Vec::new();
        for f in logical_fns.iter().take(max_funcs) {
            if let Ok(lf) = lift_pe_function(&pe, f, false) {
                lifted.push((f.root_rva, lf));
            }
        }
        let sb_map: BTreeMap<u64, &aarch64_ir::SuperBlock> = lifted
            .iter()
            .map(|(rva, lf)| (pe.image_base + *rva as u64, &lf.sb))
            .collect();

        println!("\n=== Pareto Sweep: {fname} ({} lifted fns, -O2, arm64ec) ===", lifted.len());
        println!(
            "{:<22} | {:>8} | {:>8} | {:>10} | {:>10} | {:>8}",
            "Budget", "Insns", "SP ops", "CtxOvflFn", "NeedsCtx%", "Gate"
        );
        println!("{}", "-".repeat(78));

        let imm_ranges: Vec<(u64, u64)> = pe
            .sections
            .iter()
            .filter(|s| (s.characteristics & 0x8000_0000) == 0 && (s.characteristics & 0x4000_0000) != 0)
            .map(|s| {
                let st = pe.image_base + s.rva as u64;
                (st, st + s.vsize.max(s.raw_size) as u64)
            })
            .collect();

        for cfg in &configs {
            let specs = compute_module_fast_abi_with_budget(
                &sb_map,
                pe.image_base,
                Some(&verified_pdata),
                cfg.budget,
            );
            let mut ctx_ovfl_fns = 0usize;
            let mut needs_ctx_fns = 0usize;
            for sp in specs.values() {
                if sp.needs_ctx_ptr {
                    needs_ctx_fns += 1;
                }
                if (sp.ctx_param_gprs | sp.ctx_param_xmms | sp.ctx_ret_gprs | sp.ctx_ret_xmms) != 0 {
                    ctx_ovfl_fns += 1;
                }
            }

            let fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = lifted
                .iter()
                .filter_map(|(rva, _)| {
                    let va = pe.image_base + *rva as u64;
                    specs.get(&va).map(|sp| (va, (format!("c86_aot_fn_{rva:08x}"), sp.clone())))
                })
                .collect();

            let mut total_insns = 0usize;
            let mut total_spills = 0usize;
            let mut gate_ok = true;

            let mut mod_ir = String::with_capacity(256 * 1024);
            mod_ir.push_str(
                "target datalayout = \"e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                 target triple = \"arm64ec-pc-windows-msvc\"\n\n",
            );
            let mut first = true;
            for (rva, lf) in &lifted {
                let va = pe.image_base + *rva as u64;
                let Some(sp) = specs.get(&va) else { continue; };
                let meta = SuperBlockMetadata::from_lifted(lf, imm_ranges.clone(), pe.image_base);
                let opts = TranslateOptions {
                    has_volatile_metadata: pe.has_volatile_metadata,
                    linkage: EmitLinkage::ExternalArm64ec,
                    omit_declarations: !first,
                    noinline_thunk_call: true,
                    cold_thunks: true,
                    ..TranslateOptions::default()
                };
                let sym = format!("c86_aot_fn_{rva:08x}");
                if let Ok(ir) = translate_superblock_with_meta(
                    &sym,
                    &lf.sb,
                    opts,
                    sp,
                    Some(&fast_callees),
                    &meta,
                ) {
                    mod_ir.push_str(&ir);
                    mod_ir.push('\n');
                    first = false;
                }
            }

            if !first {
                let compiled = aot_llvm_sys::compile_ir_ex(
                    &mod_ir,
                    "arm64ec-pc-windows-msvc",
                    "generic",
                    "+lse",
                    2,
                    pe.has_volatile_metadata,
                    true,
                )?;
                let tag = cfg.name.replace(['/', ' ', '(', ')', '%', '='], "_");
                let obj_path = work_dir.join(format!("{fname}.{tag}.obj"));
                fs::write(&obj_path, &compiled.object_bytes).map_err(|e| e.to_string())?;
                let (ins, sp) = count_insns_and_spills(&llvm_objdump, &obj_path)?;
                total_insns = ins;
                total_spills = sp;
                let gate = Command::new("python3")
                    .arg("scripts/check_arm64ec_regs.py")
                    .arg(&obj_path)
                    .output()
                    .map_err(|e| e.to_string())?;
                gate_ok = gate.status.success();
            }

            println!(
                "{:<22} | {:>8} | {:>8} | {:>10} | {:>9.1}% | {:>8}",
                cfg.name,
                total_insns,
                total_spills,
                ctx_ovfl_fns,
                100.0 * needs_ctx_fns as f64 / lifted.len().max(1) as f64,
                if gate_ok { "PASS(0)" } else { "FAIL" }
            );
        }
    }
    Ok(())
}
