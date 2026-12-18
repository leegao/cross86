//! Phase 1 Spikes S1-A & S2-A: Empirical LLVM 21.1.8 COFF ARM64EC probe.
//!
//! Tests directly against our linked LLVM 21.1.8 (`aot-llvm-sys`) + `lld-link`:
//!   - S1-A: Built-in calling conventions (`aarch64_vector_pcs`, `preserve_most`,
//!           `preserve_all`, `fastcc`) with 10 live 128-bit `<2 x i64>` XMMs across
//!           internal calls and native `cc 0` Win32 calls. Inspects `.xdata` unwind
//!           records and ARM64EC forbidden-register legality.
//!   - S2-A: `.llvm_stackmaps` emission on `arm64ec-pc-windows-msvc` COFF via:
//!           (1) `@llvm.experimental.stackmap` with i64 GPRs, stack allocas, constants,
//!               and 128-bit `<2 x i64>` XMMs;
//!           (2) `@llvm.experimental.gc.statepoint` + `"deopt"(...)` bundle;
//!           (3) plain `call` + `"deopt"(...)` operand bundle;
//!           (4) `@llvm.experimental.deoptimize` + `"deopt"(...)`.
//!           Verifies `.obj` section emission and `lld-link /machine:arm64ec` preservation.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn run_cmd(bin: &str, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {bin}: {e}"));
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn compile_and_inspect(
    name: &str,
    ir: &str,
    out_dir: &PathBuf,
    mingw_bin: &PathBuf,
    link_dll: bool,
) {
    if let Some(f) = std::env::args().nth(1) {
        if f != name {
            return;
        }
    }
    println!("\n==================== SPIKE PROBE: {name} ====================");
    let obj_path = out_dir.join(format!("{name}.obj"));
    let ll_path = out_dir.join(format!("{name}.ll"));
    fs::write(&ll_path, ir).unwrap();

    match aot_llvm_sys::compile_ir_ex(
        ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        "",
        2,
        false,
        false, // disable custom cross86 passes to test raw LLVM 21 behavior
    ) {
        Ok(res) => {
            fs::write(&obj_path, &res.object_bytes).unwrap();
            println!(
                "COMPILE OK: {} bytes -> {}",
                res.object_bytes.len(),
                obj_path.display()
            );
        }
        Err(e) => {
            println!("COMPILE FAILED: {e}");
            return;
        }
    }

    let readobj = mingw_bin.join("llvm-readobj").to_string_lossy().into_owned();
    let objdump = mingw_bin.join("llvm-objdump").to_string_lossy().into_owned();
    let lld = mingw_bin.join("lld-link").to_string_lossy().into_owned();
    let obj_s = obj_path.to_string_lossy().into_owned();

    // 1. Sections
    let (_, sec_out, _) = run_cmd(&readobj, &["--sections", &obj_s]);
    let sec_names: Vec<&str> = sec_out
        .lines()
        .filter(|l| l.trim().starts_with("Name:"))
        .map(|l| l.trim())
        .collect();
    println!("OBJ SECTIONS: {sec_names:?}");

    // 2. Unwind (.xdata / .pdata)
    let (_, unw_out, _) = run_cmd(&readobj, &["--unwind", &obj_s]);
    if !unw_out.trim().is_empty() {
        let preview: Vec<&str> = unw_out.lines().take(55).collect();
        println!("OBJ UNWIND (.pdata/.xdata):\n{}", preview.join("\n"));
    }

    // 3. Disassembly
    let (_, dis_out, _) = run_cmd(&objdump, &["-d", "--no-show-raw-insn", &obj_s]);
    println!("OBJ DISASM:\n{dis_out}");

    // 4. Forbidden ARM64EC register scan
    let (reg_ok, reg_out, reg_err) =
        run_cmd("python3", &["scripts/check_arm64ec_regs.py", &obj_s]);
    println!(
        "FORBIDDEN REG SCAN (ok={reg_ok}): {}{}",
        reg_out.trim(),
        reg_err.trim()
    );

    // 5. Optional lld-link /machine:arm64ec /dll test (check if .llvm_stackmaps survives link)
    if link_dll {
        let dll_path = out_dir.join(format!("{name}.dll"));
        let dll_s = dll_path.to_string_lossy().into_owned();
        let (lnk_ok, lnk_out, lnk_err) = run_cmd(
            &lld,
            &[
                "/machine:arm64ec",
                "/dll",
                "/noentry",
                "/force:unresolved",
                &format!("/out:{dll_s}"),
                &obj_s,
            ],
        );
        println!(
            "LLD-LINK (ok={lnk_ok}): {}{}",
            lnk_out.trim(),
            lnk_err.trim()
        );
        if lnk_ok {
            let (_, dsec_out, _) = run_cmd(&readobj, &["--sections", &dll_s]);
            let dsec_names: Vec<&str> = dsec_out
                .lines()
                .filter(|l| l.trim().starts_with("Name:"))
                .map(|l| l.trim())
                .collect();
            println!("DLL SECTIONS: {dsec_names:?}");
        }
    }
}

fn main() {
    aot_llvm_sys::init_aarch64();
    let mingw = std::env::var("CROSS86_LLVM_MINGW").expect("set CROSS86_LLVM_MINGW");
    let mingw_bin = PathBuf::from(mingw).join("bin");
    let out_dir = PathBuf::from("artifacts/spikes_phase1/llvm_probes");
    fs::create_dir_all(&out_dir).unwrap();

    // =========================================================================
    // S1-A1: aarch64_vector_pcs (cc 101) with 10 live 128-bit XMMs across:
    //   (a) internal aarch64_vector_pcs call, and
    //   (b) native ARM64EC cc 0 Win32 call
    // =========================================================================
    let ir_s1_vpcs = r##"
target triple = "arm64ec-pc-windows-msvc"

declare void @"ext_win32_cc0"(i64)
declare aarch64_vector_pcs <2 x i64> @"callee_vpcs"(<2 x i64>)

define dso_local aarch64_vector_pcs <2 x i64> @"s1_vpcs_caller"(ptr %p) uwtable {
entry:
  %v0 = load <2 x i64>, ptr %p, align 16
  %p1 = getelementptr <2 x i64>, ptr %p, i64 1
  %v1 = load <2 x i64>, ptr %p1, align 16
  %p2 = getelementptr <2 x i64>, ptr %p, i64 2
  %v2 = load <2 x i64>, ptr %p2, align 16
  %p3 = getelementptr <2 x i64>, ptr %p, i64 3
  %v3 = load <2 x i64>, ptr %p3, align 16
  %p4 = getelementptr <2 x i64>, ptr %p, i64 4
  %v4 = load <2 x i64>, ptr %p4, align 16
  %p5 = getelementptr <2 x i64>, ptr %p, i64 5
  %v5 = load <2 x i64>, ptr %p5, align 16
  %p6 = getelementptr <2 x i64>, ptr %p, i64 6
  %v6 = load <2 x i64>, ptr %p6, align 16
  %p7 = getelementptr <2 x i64>, ptr %p, i64 7
  %v7 = load <2 x i64>, ptr %p7, align 16
  %p8 = getelementptr <2 x i64>, ptr %p, i64 8
  %v8 = load <2 x i64>, ptr %p8, align 16
  %p9 = getelementptr <2 x i64>, ptr %p, i64 9
  %v9 = load <2 x i64>, ptr %p9, align 16

  ; Call another aarch64_vector_pcs function (should keep q8..q15 live without spilling!)
  %c1 = call aarch64_vector_pcs <2 x i64> @"callee_vpcs"(<2 x i64> %v0)

  ; Combine all 10 live XMMs
  %s0 = add <2 x i64> %c1, %v1
  %s1 = add <2 x i64> %s0, %v2
  %s2 = add <2 x i64> %s1, %v3
  %s3 = add <2 x i64> %s2, %v4
  %s4 = add <2 x i64> %s3, %v5
  %s5 = add <2 x i64> %s4, %v6
  %s6 = add <2 x i64> %s5, %v7
  %s7 = add <2 x i64> %s6, %v8
  %s8 = add <2 x i64> %s7, %v9
  ret <2 x i64> %s8
}

define dso_local aarch64_vector_pcs <2 x i64> @"s1_vpcs_calls_cc0"(ptr %p) uwtable {
entry:
  %v0 = load <2 x i64>, ptr %p, align 16
  %p1 = getelementptr <2 x i64>, ptr %p, i64 1
  %v1 = load <2 x i64>, ptr %p1, align 16
  ; Call native ARM64EC cc 0 Win32 function — MUST spill full 128-bit v0, v1!
  call void @"ext_win32_cc0"(i64 42)
  %sum = add <2 x i64> %v0, %v1
  ret <2 x i64> %sum
}
"##;
    compile_and_inspect("s1_vpcs", ir_s1_vpcs, &out_dir, &mingw_bin, true);

    // =========================================================================
    // S1-A2: preserve_allcc (cc 10) on arm64ec-pc-windows-msvc (check CSRs & forbidden regs)
    // =========================================================================
    let ir_s1_preserve_all = r##"
target triple = "arm64ec-pc-windows-msvc"

declare preserve_allcc <2 x i64> @"callee_pall"(<2 x i64>)

define dso_local preserve_allcc <2 x i64> @"s1_pall_caller"(ptr %p) uwtable {
entry:
  %v0 = load <2 x i64>, ptr %p, align 16
  %p1 = getelementptr <2 x i64>, ptr %p, i64 1
  %v1 = load <2 x i64>, ptr %p1, align 16
  %p2 = getelementptr <2 x i64>, ptr %p, i64 2
  %v2 = load <2 x i64>, ptr %p2, align 16
  %c1 = call preserve_allcc <2 x i64> @"callee_pall"(<2 x i64> %v0)
  %s0 = add <2 x i64> %c1, %v1
  %s1 = add <2 x i64> %s0, %v2
  ret <2 x i64> %s1
}
"##;
    compile_and_inspect(
        "s1_preserve_all",
        ir_s1_preserve_all,
        &out_dir,
        &mingw_bin,
        false,
    );

    let ir_s1_pmost = ir_s1_preserve_all.replace("preserve_allcc", "preserve_mostcc").replace("s1_pall", "s1_pmost").replace("callee_pall", "callee_pmost");
    compile_and_inspect("s1_pmost", &ir_s1_pmost, &out_dir, &mingw_bin, false);

    let ir_s1_fastcc = ir_s1_preserve_all.replace("preserve_allcc", "fastcc").replace("s1_pall", "s1_fastcc").replace("callee_pall", "callee_fastcc");
    compile_and_inspect("s1_fastcc", &ir_s1_fastcc, &out_dir, &mingw_bin, false);


    // =========================================================================
    // S2-A1: @llvm.experimental.stackmap with i64 GPRs, stack alloca, const, AND <2 x i64> XMM
    // =========================================================================
    let ir_s2_stackmap = r##"
target triple = "arm64ec-pc-windows-msvc"

declare void @llvm.experimental.stackmap(i64, i32, ...)
declare void @"__c86_deopt_exit"(i64)

define dso_local i64 @"s2_stackmap_xmm"(i64 %a, i64 %b, <2 x i64> %x0, i1 %cond) uwtable {
entry:
  %slot = alloca i64, align 8
  store i64 %b, ptr %slot, align 8
  %sum = add i64 %a, %b
  br i1 %cond, label %hot, label %cold

hot:
  ret i64 %sum

cold:
  call void (i64, i32, ...) @llvm.experimental.stackmap(i64 42, i32 0, i64 %a, i64 %sum, ptr %slot, i64 12345, <2 x i64> %x0)
  call void @"__c86_deopt_exit"(i64 4096)
  ret i64 0
}
"##;
    compile_and_inspect(
        "s2_stackmap_xmm",
        ir_s2_stackmap,
        &out_dir,
        &mingw_bin,
        true,
    );

    // =========================================================================
    // S2-A2: @llvm.experimental.gc.statepoint + "deopt"(...) with i64 AND <2 x i64> XMM
    // =========================================================================
    let ir_s2_statepoint = r##"
target triple = "arm64ec-pc-windows-msvc"

declare token @llvm.experimental.gc.statepoint.p0(i64, i32, ptr, i32, i32, ...)
declare void @"__c86_deopt_exit"(i64)

define dso_local i64 @"s2_statepoint_deopt"(i64 %a, i64 %b, <2 x i64> %x0, i1 %cond) uwtable gc "statepoint-example" {
entry:
  %sum = add i64 %a, %b
  br i1 %cond, label %hot, label %cold

hot:
  ret i64 %sum

cold:
  %tok = call token (i64, i32, ptr, i32, i32, ...) @llvm.experimental.gc.statepoint.p0(
      i64 99, i32 0, ptr elementtype(void (i64)) @"__c86_deopt_exit", i32 1, i32 0,
      i64 4096, i32 0, i32 0) [ "deopt"(i64 %a, i64 %sum, i64 777, <2 x i64> %x0) ]
  ret i64 0
}
"##;
    compile_and_inspect(
        "s2_statepoint_deopt",
        ir_s2_statepoint,
        &out_dir,
        &mingw_bin,
        true,
    );

    // =========================================================================
    // S2-A3: Plain call with "deopt"(...) operand bundle (NO gc "statepoint-example")
    // =========================================================================
    let ir_s2_plain_deopt = r##"
target triple = "arm64ec-pc-windows-msvc"

declare void @"__c86_deopt_exit"(i64)

define dso_local i64 @"s2_plain_deopt"(i64 %a, i64 %b, <2 x i64> %x0, i1 %cond) uwtable {
entry:
  %sum = add i64 %a, %b
  br i1 %cond, label %hot, label %cold

hot:
  ret i64 %sum

cold:
  call void @"__c86_deopt_exit"(i64 4096) [ "deopt"(i64 %a, i64 %sum, <2 x i64> %x0) ]
  ret i64 0
}
"##;
    compile_and_inspect(
        "s2_plain_deopt",
        ir_s2_plain_deopt,
        &out_dir,
        &mingw_bin,
        true,
    );

    // =========================================================================
    // S2-A4: @llvm.experimental.gc.statepoint + "deopt"(...) splitting XMM into 2 x i64
    // =========================================================================
    let ir_s2_statepoint_split = r##"
target triple = "arm64ec-pc-windows-msvc"

declare token @llvm.experimental.gc.statepoint.p0(i64, i32, ptr, i32, i32, ...)
declare void @"__c86_deopt_exit"(i64)

define dso_local i64 @"s2_statepoint_split"(i64 %a, i64 %b, <2 x i64> %x0, i1 %cond) uwtable gc "statepoint-example" {
entry:
  %sum = add i64 %a, %b
  br i1 %cond, label %hot, label %cold

hot:
  ret i64 %sum

cold:
  %lo = extractelement <2 x i64> %x0, i32 0
  %hi = extractelement <2 x i64> %x0, i32 1
  %tok = call token (i64, i32, ptr, i32, i32, ...) @llvm.experimental.gc.statepoint.p0(
      i64 100, i32 0, ptr elementtype(void (i64)) @"__c86_deopt_exit", i32 1, i32 0,
      i64 4096, i32 0, i32 0) [ "deopt"(i64 %a, i64 %sum, i64 %lo, i64 %hi) ]
  ret i64 0
}
"##;
    compile_and_inspect(
        "s2_statepoint_split",
        ir_s2_statepoint_split,
        &out_dir,
        &mingw_bin,
        true,
    );
}
