use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

#[repr(C)]
struct RawResult {
    ok: i32,
    obj_data: *mut u8,
    obj_len: usize,
    opt_ir: *mut c_char,
    opt_ir_len: usize,
    error_msg: *mut c_char,
}

/// Calling conventions supported by `cross86` AOT LLVM IR emission (Phase 3.1).
///
/// Unknown #80: In Ubuntu LLVM 21.1.8 `CallingConv.h`, IDs `112..=123` are occupied
/// by `RISCV_VLSCall_32..65536`. `Cross86Aot` therefore uses ID `124` (the first
/// collision-free target CC slot below `MaxID = 1023`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallingConv {
    C,
    Fast,
    Cross86Aot,
}

impl CallingConv {
    pub const CROSS86_AOT_ID: u32 = 124;

    pub const fn id(self) -> u32 {
        match self {
            CallingConv::C => 0,
            CallingConv::Fast => 8,
            CallingConv::Cross86Aot => Self::CROSS86_AOT_ID,
        }
    }

    pub const fn ir_name(self) -> &'static str {
        match self {
            CallingConv::C => "",
            CallingConv::Fast => "fastcc",
            CallingConv::Cross86Aot => "cc 124",
        }
    }

    pub fn effective_ir_name(self) -> &'static str {
        match self {
            CallingConv::Cross86Aot if !supports_cross86_aot_cc() => "fastcc",
            _ => self.ir_name(),
        }
    }
}

unsafe extern "C" {
    fn c86_llvm_version_major() -> c_int;
    fn c86_llvm_version_string() -> *const c_char;
    fn c86_llvm_supports_cross86_aot_cc() -> c_int;
    fn c86_llvm_init_aarch64();
    fn c86_llvm_compile_ir_ex(
        ir_text: *const c_char,
        ir_len: usize,
        target_triple: *const c_char,
        cpu: *const c_char,
        features: *const c_char,
        opt_level: c_int,
        has_volatile_metadata: c_int,
        run_cross86_passes: c_int,
    ) -> RawResult;
    fn c86_llvm_result_free(res: *mut RawResult);
}

pub struct CompileOutput {
    pub object_bytes: Vec<u8>,
    pub optimized_ir: String,
}

/// Returns the major version of the statically linked LLVM library (expected: 21).
pub fn llvm_version_major() -> i32 {
    unsafe { c86_llvm_version_major() }
}

/// Returns the full version string of the statically linked LLVM library (e.g. `"21.1.8"`).
pub fn llvm_version_string() -> String {
    let ptr = unsafe { c86_llvm_version_string() };
    if ptr.is_null() {
        "unknown".to_string()
    } else {
        unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }
}

/// Returns true if the linked LLVM 21 backend includes the `CC_Cross86_Aot` (`cc 124`) patch.
pub fn supports_cross86_aot_cc() -> bool {
    unsafe { c86_llvm_supports_cross86_aot_cc() != 0 }
}

pub fn init_aarch64() {
    unsafe { c86_llvm_init_aarch64() };
}

pub fn compile_ir(
    ir_text: &str,
    target_triple: &str,
    cpu: &str,
    features: &str,
    opt_level: i32,
) -> Result<CompileOutput, String> {
    compile_ir_ex(ir_text, target_triple, cpu, features, opt_level, false, false)
}

pub fn compile_ir_ex(
    ir_text: &str,
    target_triple: &str,
    cpu: &str,
    features: &str,
    opt_level: i32,
    has_volatile_metadata: bool,
    run_cross86_passes: bool,
) -> Result<CompileOutput, String> {
    if target_triple.is_empty() {
        return Err("target_triple must not be empty".to_string());
    }
    let c_triple = CString::new(target_triple).map_err(|e| e.to_string())?;
    let c_cpu = CString::new(cpu).map_err(|e| e.to_string())?;
    let c_features = CString::new(features).map_err(|e| e.to_string())?;

    let mut raw = unsafe {
        c86_llvm_compile_ir_ex(
            ir_text.as_ptr() as *const c_char,
            ir_text.len(),
            c_triple.as_ptr(),
            c_cpu.as_ptr(),
            c_features.as_ptr(),
            opt_level,
            i32::from(has_volatile_metadata),
            i32::from(run_cross86_passes),
        )
    };

    let result = if raw.ok != 0 {
        if raw.obj_data.is_null() || raw.obj_len == 0 {
            Err("LLVM reported ok=1 but emitted 0 object bytes".to_string())
        } else {
            let object_bytes =
                unsafe { std::slice::from_raw_parts(raw.obj_data, raw.obj_len).to_vec() };
            let optimized_ir = if raw.opt_ir.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(raw.opt_ir).to_string_lossy().into_owned() }
            };
            Ok(CompileOutput {
                object_bytes,
                optimized_ir,
            })
        }
    } else {
        let msg = if raw.error_msg.is_null() {
            "unknown LLVM error".to_string()
        } else {
            unsafe { CStr::from_ptr(raw.error_msg).to_string_lossy().into_owned() }
        };
        Err(msg)
    };

    unsafe { c86_llvm_result_free(&mut raw) };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llvm_version_pinned_21() {
        assert_eq!(llvm_version_major(), 21, "expected LLVM 21.x");
        assert!(
            llvm_version_string().starts_with("21."),
            "unexpected LLVM version string: {}",
            llvm_version_string()
        );
    }

    #[test]
    fn test_calling_conv_cross86_aot_api() {
        assert_eq!(CallingConv::C.id(), 0);
        assert_eq!(CallingConv::Fast.id(), 8);
        assert_eq!(CallingConv::Cross86Aot.id(), 124);
        assert_eq!(CallingConv::Cross86Aot.ir_name(), "cc 124");
        if supports_cross86_aot_cc() {
            assert_eq!(CallingConv::Cross86Aot.effective_ir_name(), "cc 124");
        } else {
            assert_eq!(CallingConv::Cross86Aot.effective_ir_name(), "fastcc");
        }
    }

    #[test]
    fn test_missing_uwtable_fails_loud() {
        let ir = r#"
define dso_local i64 @c86_no_uwtable(i64 %x) {
entry:
  ret i64 %x
}
"#;
        let err = compile_ir(ir, "arm64ec-pc-windows-msvc", "generic", "", 2)
            .err()
            .expect("missing uwtable MUST fail loud");
        assert!(
            err.contains("uwtable"),
            "error should mention uwtable, got: {err}"
        );
    }

    #[test]
    fn test_invalid_ir_fails_verify_module_loud() {
        let ir = r#"
define dso_local i64 @c86_bad_ir(i64 %x) uwtable {
entry:
  %bad = add i64 %x, %undefined_ssa_val
  ret i64 %bad
}
"#;
        let err = compile_ir(ir, "arm64ec-pc-windows-msvc", "generic", "", 2)
            .err()
            .expect("invalid IR MUST fail loud");
        assert!(
            err.contains("parse failed") || err.contains("verifyModule"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_emit_arm64ec_coff_o2() {
        let ir = r#"
define dso_local i64 @c86_test_fn(i64 %x, i64 %y) uwtable {
entry:
  %sum = add i64 %x, %y
  %doubled = shl i64 %sum, 1
  ret i64 %doubled
}
"#;
        let out = compile_ir(ir, "arm64ec-pc-windows-msvc", "generic", "+lse", 2)
            .expect("LLVM 21 ARM64EC compilation failed");
        assert!(out.object_bytes.len() >= 20, "COFF object too small");
        let machine = u16::from_le_bytes([out.object_bytes[0], out.object_bytes[1]]);
        assert_eq!(machine, 0xA641, "expected COFF ARM64EC machine 0xA641");
        assert!(out.optimized_ir.contains("arm64ec-pc-windows-msvc"));
    }

    #[test]
    fn test_cross86_flag_simplify_pass_interblock() {
        let ir = r#"
define dso_local i64 @c86_flag_test(i64 %x, i1 %cond) uwtable {
entry:
  %nzcv = alloca i64, align 8
  %dead_flag = xor i64 %x, 12345
  store i64 %dead_flag, ptr %nzcv, align 8
  br i1 %cond, label %bb1, label %bb2

bb1:
  store i64 1073741824, ptr %nzcv, align 8
  br label %merge

bb2:
  store i64 536870912, ptr %nzcv, align 8
  br label %merge

merge:
  %live = load i64, ptr %nzcv, align 8
  ret i64 %live
}
"#;
        let out = compile_ir_ex(ir, "arm64ec-pc-windows-msvc", "generic", "+lse", 0, false, true)
            .expect("Cross86FlagSimplifyPass failed");
        assert!(
            !out.optimized_ir.contains("12345"),
            "Dead cross-block flag computation was NOT eliminated!\n{}",
            out.optimized_ir
        );
        assert!(
            out.optimized_ir.contains("1073741824") && out.optimized_ir.contains("536870912"),
            "Live flag stores should be preserved!\n{}",
            out.optimized_ir
        );
    }

    #[test]
    fn test_cross86_tso_relax_pass_gating() {
        let ir = r#"
define dso_local i64 @c86_tso_test(ptr %p1, ptr %p2) uwtable {
entry:
  %v1 = load atomic i64, ptr %p1 acquire, align 8
  %v2 = load atomic i64, ptr %p2 acquire, align 8, !cross86.volatile_mem !0
  store atomic i64 %v1, ptr %p1 release, align 8
  %sum = add i64 %v1, %v2
  ret i64 %sum
}
!0 = !{}
"#;
        let strict = compile_ir_ex(ir, "arm64ec-pc-windows-msvc", "generic", "+lse", 0, false, true)
            .expect("strict TSO pass failed");
        assert_eq!(
            strict.optimized_ir.matches("load atomic").count(),
            2,
            "HasVolatileMetadata==false MUST preserve both atomic acquire loads!\n{}",
            strict.optimized_ir
        );
        assert_eq!(
            strict.optimized_ir.matches("store atomic").count(),
            1,
            "HasVolatileMetadata==false MUST preserve atomic release store!\n{}",
            strict.optimized_ir
        );

        let relaxed = compile_ir_ex(ir, "arm64ec-pc-windows-msvc", "generic", "+lse", 0, true, true)
            .expect("relaxed TSO pass failed");
        assert_eq!(
            relaxed.optimized_ir.matches("load atomic").count(),
            1,
            "HasVolatileMetadata==true should relax non-volatile load and keep volatile_mem load!\n{}",
            relaxed.optimized_ir
        );
        assert_eq!(
            relaxed.optimized_ir.matches("store atomic").count(),
            0,
            "HasVolatileMetadata==true should relax non-volatile store!\n{}",
            relaxed.optimized_ir
        );
    }

    #[test]
    fn test_cross86_ctx_lower_pass_lazy_hoist() {
        let ir_no_ctx = r#"
declare ptr @__cross86_get_ctx()
define dso_local i64 @c86_no_ctx(i64 %a, i64 %b) uwtable {
entry:
  %r = add i64 %a, %b
  ret i64 %r
}
"#;
        let out_no = compile_ir_ex(ir_no_ctx, "arm64ec-pc-windows-msvc", "generic", "+lse", 0, false, true)
            .expect("no_ctx pass failed");
        assert!(
            !out_no.optimized_ir.contains("x18") && !out_no.optimized_ir.contains("6024"),
            "Function with needs_ctx==false MUST emit 0 TEB loads!\n{}",
            out_no.optimized_ir
        );

        let ir_with_ctx = r#"
declare ptr @__cross86_get_ctx()
define dso_local i64 @c86_with_ctx(i64 %n) uwtable {
entry:
  %c0 = call ptr @__cross86_get_ctx()
  %v0 = load i64, ptr %c0, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi i64 [ %v0, %entry ], [ %acc1, %loop ]
  %c1 = call ptr @__cross86_get_ctx()
  %v1 = load i64, ptr %c1, align 8
  %c2 = call ptr @__cross86_get_ctx()
  %v2 = load i64, ptr %c2, align 8
  %s = add i64 %v1, %v2
  %acc1 = add i64 %acc, %s
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %acc1
}
"#;
        let out_yes = compile_ir_ex(ir_with_ctx, "arm64ec-pc-windows-msvc", "generic", "+lse", 0, false, true)
            .expect("with_ctx pass failed");
        assert!(
            !out_yes.optimized_ir.contains("call ptr @__cross86_get_ctx"),
            "All @__cross86_get_ctx calls must be lowered!\n{}",
            out_yes.optimized_ir
        );
        assert_eq!(
            out_yes.optimized_ir.matches("mov $0, x18").count(),
            1,
            "Expected EXACTLY 1 hoisted entry-block TEB load!\n{}",
            out_yes.optimized_ir
        );
        assert!(
            out_yes.optimized_ir.contains("6024") && out_yes.optimized_ir.contains("48"),
            "Expected TEB +0x1788 (6024) and CpuArea +0x30 (48) offsets!\n{}",
            out_yes.optimized_ir
        );
    }

    #[test]
    fn test_m50_arm64ec_multi_value_return_and_forbidden_regs() {
        init_aarch64();
        let ir = r#"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64ec-pc-windows-msvc"

%FastRet5 = type { i64, i64, i64, i64, i64, <2 x i64> }

define internal %FastRet5 @callee_ccc(
    ptr %ctx, i64 %rsp, i64 %rcx, i64 %rdx, i64 %r8, i64 %r9, i64 %rax, i64 %rbp,
    <2 x i64> %xmm0, <2 x i64> %xmm1, <2 x i64> %xmm2, <2 x i64> %xmm3
) noinline uwtable {
entry:
  %a = add i64 %rcx, %rdx
  %b = xor i64 %r8, %r9
  %c = add i64 %rax, %rbp
  %v0 = add <2 x i64> %xmm0, %xmm1
  %v1 = xor <2 x i64> %v0, %xmm2
  %v2 = add <2 x i64> %v1, %xmm3
  %r0 = insertvalue %FastRet5 poison, i64 %a, 0
  %r1 = insertvalue %FastRet5 %r0, i64 %rsp, 1
  %r2 = insertvalue %FastRet5 %r1, i64 %b, 2
  %r3 = insertvalue %FastRet5 %r2, i64 %c, 3
  %d = sub i64 %rcx, %rbp
  %r4 = insertvalue %FastRet5 %r3, i64 %d, 4
  %r5 = insertvalue %FastRet5 %r4, <2 x i64> %v2, 5
  ret %FastRet5 %r5
}

define internal fastcc %FastRet5 @callee_fastcc(
    ptr %ctx, i64 %rsp, i64 %rcx, i64 %rdx, i64 %r8, i64 %r9, i64 %rax, i64 %rbp,
    <2 x i64> %xmm0, <2 x i64> %xmm1, <2 x i64> %xmm2, <2 x i64> %xmm3
) noinline uwtable {
entry:
  %a = add i64 %rcx, %rdx
  %b = xor i64 %r8, %r9
  %c = add i64 %rax, %rbp
  %v0 = add <2 x i64> %xmm0, %xmm1
  %v1 = xor <2 x i64> %v0, %xmm2
  %v2 = add <2 x i64> %v1, %xmm3
  %r0 = insertvalue %FastRet5 poison, i64 %a, 0
  %r1 = insertvalue %FastRet5 %r0, i64 %rsp, 1
  %r2 = insertvalue %FastRet5 %r1, i64 %b, 2
  %r3 = insertvalue %FastRet5 %r2, i64 %c, 3
  %d = sub i64 %rcx, %rbp
  %r4 = insertvalue %FastRet5 %r3, i64 %d, 4
  %r5 = insertvalue %FastRet5 %r4, <2 x i64> %v2, 5
  ret %FastRet5 %r5
}

define dso_local i64 @caller_test(ptr %ctx, i64 %rsp, i64 %x, i64 %y, i64 %z0, i64 %w) uwtable {
entry:
  %zv = insertelement <2 x i64> zeroinitializer, i64 %x, i32 0
  %res2 = call fastcc %FastRet5 @callee_fastcc(ptr %ctx, i64 %rsp, i64 %x, i64 %y, i64 %z0, i64 %w, i64 %rsp, i64 %x, <2 x i64> %zv, <2 x i64> %zv, <2 x i64> %zv, <2 x i64> %zv)
  %f0 = extractvalue %FastRet5 %res2, 0
  %f1 = extractvalue %FastRet5 %res2, 1
  %f2 = extractvalue %FastRet5 %res2, 2
  %f3 = extractvalue %FastRet5 %res2, 3
  %f4 = extractvalue %FastRet5 %res2, 4
  %fv = extractvalue %FastRet5 %res2, 5
  %fl = extractelement <2 x i64> %fv, i32 0
  %s0 = add i64 %f0, %f1
  %s1 = add i64 %s0, %f2
  %s2 = add i64 %s1, %f3
  %s3 = add i64 %s2, %f4
  %s4 = add i64 %s3, %fl
  ret i64 %s4
}
"#;
        let out = compile_ir_ex(ir, "arm64ec-pc-windows-msvc", "generic", "", 2, false, false)
            .expect("M5.0 ARM64EC multi-value return compile failed");
        let tmp_obj = std::env::temp_dir().join("m50_arm64ec_mvret.obj");
        std::fs::write(&tmp_obj, &out.object_bytes).expect("write tmp obj");
        let dump = std::process::Command::new("llvm-objdump")
            .args(["-d", "--no-show-raw-insn"])
            .arg(&tmp_obj)
            .output()
            .expect("run llvm-objdump");
        // INTENTIONAL: best-effort cleanup of temp test object
        let _ = std::fs::remove_file(&tmp_obj);
        assert!(dump.status.success(), "llvm-objdump failed");
        let asm = String::from_utf8_lossy(&dump.stdout);

        let forbidden = [
            "x13", "w13", "x14", "w14", "x23", "w23", "x24", "w24", "x28", "w28",
            "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
            "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
            "q16", "q17", "q18", "q19", "q20", "q21", "q22", "q23",
            "q24", "q25", "q26", "q27", "q28", "q29", "q30", "q31",
        ];
        for line in asm.lines() {
            if !line.contains(':') || line.ends_with(':') {
                continue;
            }
            for reg in forbidden {
                let padded = format!(" {line} ");
                for tok in padded.split(|c: char| !c.is_alphanumeric()) {
                    assert_ne!(
                        tok, reg,
                        "Forbidden ARM64EC register `{reg}` found in line: {line}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_cross86_tso_relax_layer2_stack_and_rdata() {
        let ir_safe = r##"
target triple = "arm64ec-pc-windows-msvc"

define internal fastcc i64 @"#m6c_safe_stack_and_rdata"(i64 %arg_gpr_4, i64 %global_addr, i64 %rdata_addr) uwtable {
entry:
  %sp_slot_i = add i64 %arg_gpr_4, -16
  %sp_slot = inttoptr i64 %sp_slot_i to ptr
  store atomic i64 42, ptr %sp_slot release, align 8
  %v_stack = load atomic i64, ptr %sp_slot acquire, align 8
  %rdata_p = inttoptr i64 %rdata_addr to ptr
  %v_rdata = load atomic i64, ptr %rdata_p acquire, align 8, !cross86.immutable_rdata !0
  %glob_p = inttoptr i64 %global_addr to ptr
  %v_glob = load atomic i64, ptr %glob_p acquire, align 8
  %s1 = add i64 %v_stack, %v_rdata
  %s2 = add i64 %s1, %v_glob
  ret i64 %s2
}

!0 = !{}
"##;
        let out_safe = compile_ir_ex(ir_safe, "arm64ec-pc-windows-msvc", "generic", "", 0, false, true)
            .expect("compile_ir_ex safe failed");
        assert_eq!(out_safe.optimized_ir.matches("load atomic").count(), 1, "only untagged global load should remain atomic:\n{}", out_safe.optimized_ir);
        assert_eq!(out_safe.optimized_ir.matches("store atomic").count(), 0, "non-escaping stack store should be relaxed:\n{}", out_safe.optimized_ir);

        let ir_escaping = r##"
target triple = "arm64ec-pc-windows-msvc"

define internal fastcc i64 @"#m6c_escaping_stack"(i64 %arg_gpr_4, ptr %escape_sink) uwtable {
entry:
  %sp_slot_i = add i64 %arg_gpr_4, -16
  store i64 %sp_slot_i, ptr %escape_sink, align 8
  %sp_slot = inttoptr i64 %sp_slot_i to ptr
  store atomic i64 99, ptr %sp_slot release, align 8
  %v = load atomic i64, ptr %sp_slot acquire, align 8
  ret i64 %v
}
"##;
        let out_esc = compile_ir_ex(ir_escaping, "arm64ec-pc-windows-msvc", "generic", "", 0, false, true)
            .expect("compile_ir_ex escaping failed");
        assert_eq!(out_esc.optimized_ir.matches("load atomic").count(), 1, "escaping stack load MUST stay atomic:\n{}", out_esc.optimized_ir);
        assert_eq!(out_esc.optimized_ir.matches("store atomic").count(), 1, "escaping stack store MUST stay atomic:\n{}", out_esc.optimized_ir);
    }
}
