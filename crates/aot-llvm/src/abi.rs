use std::fmt::Write as _;

use aarch64_ir::Type;

use crate::EmitLinkage;
use crate::ctx::LlvmEmitCtx;


/// Build the LLVM struct return type for a Fast-ABI inner body:
/// `{ i64 /* ret_rip (0 = EARLY_EXIT) */, i64 /* written_mask */, i64... /* ret_gprs */, <2 x i64>... /* ret_xmms */ }`.
/// Build the ordered LLVM parameter type list for a Fast-ABI `_fast` declaration.
/// M6e (Unknown #47): ARM64EC `AArch64Arm64ECCallLowering` crashes on `declare dso_local @"#..."`
/// and fails `musttail` exit-thunk lowering when an external `dso_local fastcc` returns >6 GPRs or >8 XMMs.
/// Eligible cross-shard `_fast` functions therefore use unprefixed `dso_local` IR names (which LLVM
/// automatically mangles to `#...` in COFF), while high-arity or single-module `_fast` functions stay `internal` with `#`.
pub fn is_cross_shard_fast_eligible_ex(spec: &aot_cfg::FastAbiSpec, v2_deopt: bool) -> bool {
    let max_ret_gprs = if v2_deopt { 8 } else { 6 };
    spec.ret_gprs.len() <= max_ret_gprs && spec.ret_xmms.len() <= 8
}

pub fn is_cross_shard_fast_eligible(spec: &aot_cfg::FastAbiSpec) -> bool {
    is_cross_shard_fast_eligible_ex(spec, false)
}

pub fn fast_ir_symbol_ex(
    fn_name: &str,
    external_fast_abi: bool,
    spec: &aot_cfg::FastAbiSpec,
    v2_deopt: bool,
) -> String {
    if external_fast_abi && is_cross_shard_fast_eligible_ex(spec, v2_deopt) {
        format!("{fn_name}_fast")
    } else {
        format!("#{fn_name}_fast")
    }
}

pub fn fast_ir_symbol(fn_name: &str, external_fast_abi: bool, spec: &aot_cfg::FastAbiSpec) -> String {
    fast_ir_symbol_ex(fn_name, external_fast_abi, spec, false)
}

pub fn fast_abi_param_types(spec: &aot_cfg::FastAbiSpec) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    if spec.needs_ctx_ptr {
        parts.push("ptr".to_string());
    }
    for _ in &spec.param_gprs {
        parts.push("i64".to_string());
    }
    for _ in &spec.param_xmms {
        parts.push("<2 x i64>".to_string());
    }
    if spec.reads_flags_live_in {
        parts.push("i64".to_string());
        parts.push("i64".to_string());
        parts.push("i64".to_string());
    }
    parts
}

pub fn fast_abi_ret_type_ex(spec: &aot_cfg::FastAbiSpec, v2_deopt: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !v2_deopt {
        parts.push("i64".to_string());
        parts.push("i64".to_string());
    }
    for _ in &spec.ret_gprs {
        parts.push("i64".to_string());
    }
    for _ in &spec.ret_xmms {
        parts.push("<2 x i64>".to_string());
    }
    if v2_deopt {
        if parts.is_empty() {
            "void".to_string()
        } else if parts.len() == 1 {
            parts.into_iter().next().unwrap()
        } else {
            format!("{{ {} }}", parts.join(", "))
        }
    } else {
        format!("{{ {} }}", parts.join(", "))
    }
}

pub fn fast_abi_ret_type(spec: &aot_cfg::FastAbiSpec) -> String {
    fast_abi_ret_type_ex(spec, false)
}

/// Emit the Outer Thunk Header (`#c86_aot_fn_<rva>(ptr %state)`) registered in `.c86meta`.
/// Unpacks only `spec.param_gprs` / `spec.param_xmms` from `%state`, calls `#<fn_name>_fast`,
/// and on normal return (`ret_rip != 0`) stores `spec.ret_gprs`, `spec.ret_xmms`, and `next_rip`.
/// On `EARLY_EXIT` (`ret_rip == 0`), `%state` is already 100% populated by the `written_mask` unwind.
pub(crate) fn emit_fast_abi_outer_thunk(
    ir: &mut String,
    fn_name: &str,
    linkage: EmitLinkage,
    spec: &aot_cfg::FastAbiSpec,
    noinline_thunk_call: bool,
    cold_thunks: bool,
    external_fast_abi: bool,
    v2_deopt: bool,
) {
    let ret_ty = fast_abi_ret_type_ex(spec, v2_deopt);
    let cold_attr = if cold_thunks {
        " cold section \".text$zz_thunks\""
    } else {
        ""
    };
    match linkage {
        EmitLinkage::ExternalArm64ec => {
            writeln!(ir, "define dso_local void @\"#{fn_name}\"(ptr %state) uwtable{cold_attr} {{").unwrap();
        }
        EmitLinkage::InternalAotDll => {
            writeln!(ir, "define internal void @\"#{fn_name}\"(ptr %state) uwtable{cold_attr} {{").unwrap();
        }
    }
    writeln!(ir, "entry:").unwrap();
    let mut call_args: Vec<String> = Vec::new();
    if spec.needs_ctx_ptr {
        call_args.push("ptr %state".to_string());
    }
    for &g in &spec.param_gprs {
        writeln!(ir, "  %tp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
        writeln!(ir, "  %tv_g{g} = load i64, ptr %tp_g{g}, align 8").unwrap();
        call_args.push(format!("i64 %tv_g{g}"));
    }
    for &r in &spec.param_xmms {
        let slot_idx = 12 + (r as usize);
        writeln!(ir, "  %tp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
        writeln!(ir, "  %tv_x{r} = load <2 x i64>, ptr %tp_x{r}, align 16").unwrap();
        call_args.push(format!("<2 x i64> %tv_x{r}"));
    }
    if spec.reads_flags_live_in {
        writeln!(ir, "  %tp_nzcv = getelementptr inbounds i64, ptr %state, i64 16").unwrap();
        writeln!(ir, "  %tv_nzcv = load i64, ptr %tp_nzcv, align 8").unwrap();
        writeln!(ir, "  %tp_pf = getelementptr inbounds i64, ptr %state, i64 18").unwrap();
        writeln!(ir, "  %tv_pf = load i64, ptr %tp_pf, align 8").unwrap();
        writeln!(ir, "  %tp_af = getelementptr inbounds i64, ptr %state, i64 19").unwrap();
        writeln!(ir, "  %tv_af = load i64, ptr %tp_af, align 8").unwrap();
        call_args.push("i64 %tv_nzcv".to_string());
        call_args.push("i64 %tv_pf".to_string());
        call_args.push("i64 %tv_af".to_string());
    }
    let noinline_attr = if noinline_thunk_call { " noinline" } else { "" };
    let fast_sym = fast_ir_symbol_ex(fn_name, external_fast_abi, spec, v2_deopt);
    if v2_deopt {
        let total_rets = spec.ret_gprs.len() + spec.ret_xmms.len();
        if total_rets == 0 {
            writeln!(
                ir,
                "  call {} void @\"{fast_sym}\"({}){noinline_attr}", crate::aot_cc_ir(),
                call_args.join(", ")
            )
            .unwrap();
        } else {
            writeln!(
                ir,
                "  %res = call {} {ret_ty} @\"{fast_sym}\"({}){noinline_attr}", crate::aot_cc_ir(),
                call_args.join(", ")
            )
            .unwrap();
            if total_rets == 1 {
                if let Some(&g) = spec.ret_gprs.first() {
                    writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                    writeln!(ir, "  store i64 %res, ptr %rp_g{g}, align 8").unwrap();
                } else if let Some(&r) = spec.ret_xmms.first() {
                    let slot_idx = 12 + (r as usize);
                    writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                    writeln!(ir, "  store <2 x i64> %res, ptr %rp_x{r}, align 16").unwrap();
                }
            } else {
                let mut field_idx = 0usize;
                for &g in &spec.ret_gprs {
                    writeln!(ir, "  %rv_g{g} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                    writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                    writeln!(ir, "  store i64 %rv_g{g}, ptr %rp_g{g}, align 8").unwrap();
                    field_idx += 1;
                }
                for &r in &spec.ret_xmms {
                    let slot_idx = 12 + (r as usize);
                    writeln!(ir, "  %rv_x{r} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                    writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                    writeln!(ir, "  store <2 x i64> %rv_x{r}, ptr %rp_x{r}, align 16").unwrap();
                    field_idx += 1;
                }
            }
        }
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();
        return;
    }
    writeln!(
        ir,
        "  %res = call {} {ret_ty} @\"{fast_sym}\"({}){noinline_attr}", crate::aot_cc_ir(),
        call_args.join(", ")
    )
    .unwrap();
    if !spec.has_normal_return {
        // Function always exits via EARLY_EXIT (%state already populated by written_mask unwind).
        writeln!(ir, "  ret void").unwrap();
        writeln!(ir, "}}\n").unwrap();
        return;
    }
    writeln!(ir, "  %ret_rip = extractvalue {ret_ty} %res, 0").unwrap();
    if spec.may_early_exit || spec.has_intra_calls {
        writeln!(ir, "  %ret_wmask = extractvalue {ret_ty} %res, 1").unwrap();
        writeln!(ir, "  %is_early = icmp slt i64 %ret_wmask, 0").unwrap();
        writeln!(ir, "  br i1 %is_early, label %done, label %normal_ret").unwrap();
        writeln!(ir, "normal_ret:").unwrap();
    }
    let mut field_idx = 2usize;
    for &g in &spec.ret_gprs {
        writeln!(ir, "  %rv_g{g} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
        writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
        writeln!(ir, "  store i64 %rv_g{g}, ptr %rp_g{g}, align 8").unwrap();
        field_idx += 1;
    }
    for &r in &spec.ret_xmms {
        let slot_idx = 12 + (r as usize);
        writeln!(ir, "  %rv_x{r} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
        writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
        writeln!(ir, "  store <2 x i64> %rv_x{r}, ptr %rp_x{r}, align 16").unwrap();
        field_idx += 1;
    }
    writeln!(ir, "  %rp_rip = getelementptr inbounds i64, ptr %state, i64 20").unwrap();
    writeln!(ir, "  store i64 %ret_rip, ptr %rp_rip, align 8").unwrap();
    writeln!(ir, "  ret void").unwrap();
    if spec.may_early_exit || spec.has_intra_calls {
        writeln!(ir, "done:").unwrap();
        writeln!(ir, "  ret void").unwrap();
    }
    writeln!(ir, "}}\n").unwrap();
}




/// M6d: Thin `_fast` trampoline forwarding to `_body(i32 0, ...)` when post-call continuations exist.
pub(crate) fn emit_fast_abi_cont_trampoline(
    ir: &mut String,
    fn_name: &str,
    external_fast_abi: bool,
    spec: &aot_cfg::FastAbiSpec,
    v2_deopt: bool,
) {
    let ret_ty = fast_abi_ret_type_ex(spec, v2_deopt);
    let mut params: Vec<String> = Vec::new();
    let mut args: Vec<String> = vec!["i32 0".to_string()];
    if spec.needs_ctx_ptr {
        params.push("ptr %state".to_string());
        args.push("ptr %state".to_string());
    }
    for &g in &spec.param_gprs {
        params.push(format!("i64 %arg_gpr_{g}"));
        args.push(format!("i64 %arg_gpr_{g}"));
    }
    for &r in &spec.param_xmms {
        params.push(format!("<2 x i64> %arg_xmm_{r}"));
        args.push(format!("<2 x i64> %arg_xmm_{r}"));
    }
    if spec.reads_flags_live_in {
        params.push("i64 %arg_nzcv".to_string());
        params.push("i64 %arg_pf".to_string());
        params.push("i64 %arg_af".to_string());
        args.push("i64 %arg_nzcv".to_string());
        args.push("i64 %arg_pf".to_string());
        args.push("i64 %arg_af".to_string());
    }
    let is_ext = external_fast_abi && is_cross_shard_fast_eligible_ex(spec, v2_deopt);
    let link_kw = if is_ext { "dso_local" } else { "internal" };
    let fast_sym = fast_ir_symbol_ex(fn_name, external_fast_abi, spec, v2_deopt);
    writeln!(
        ir,
        "define {link_kw} {} {ret_ty} @\"{fast_sym}\"({}) uwtable {{", crate::aot_cc_ir(),
        params.join(", ")
    )
    .unwrap();
    writeln!(ir, "entry:").unwrap();
    if ret_ty == "void" {
        writeln!(ir, "  tail call {} void @\"#{fn_name}_body\"({})", crate::aot_cc_ir(), args.join(", ")).unwrap();
        writeln!(ir, "  ret void").unwrap();
    } else {
        writeln!(
            ir,
            "  %r = tail call {} {ret_ty} @\"#{fn_name}_body\"({})", crate::aot_cc_ir(),
            args.join(", ")
        )
        .unwrap();
        writeln!(ir, "  ret {ret_ty} %r").unwrap();
    }
    writeln!(ir, "}}
").unwrap();
}

/// M6d: Emit outer continuation thunks `#c86_aot_cont_<rva>(ptr %state)` registered in `.c86meta`.
/// When an external Win32/DLL call returns to `cont_rva`, `aot_loader` dispatches directly into
/// `#c86_aot_cont_<rva>` instead of falling back to JIT for the remainder of the function.
pub(crate) fn emit_post_call_continuation_thunks(
    ir: &mut String,
    fn_name: &str,
    linkage: EmitLinkage,
    cold_thunks: bool,
    noinline_thunk_call: bool,
    spec: &aot_cfg::FastAbiSpec,
    image_base: u64,
    continuations: &[(u64, usize)],
    v2_deopt: bool,
) {
    let ret_ty = fast_abi_ret_type_ex(spec, v2_deopt);
    let cold_attr = if cold_thunks {
        " cold section \".text$zz_thunks\""
    } else {
        ""
    };
    let noinline_attr = if noinline_thunk_call { " noinline" } else { "" };
    for (idx, &(cont_va, _)) in continuations.iter().enumerate() {
        let cont_rva = cont_va.wrapping_sub(image_base) as u32;
        let cont_sym = format!("c86_aot_cont_{cont_rva:08x}");
        match linkage {
            EmitLinkage::ExternalArm64ec => {
                writeln!(ir, "define dso_local void @\"#{cont_sym}\"(ptr %state) uwtable{cold_attr} {{").unwrap();
            }
            EmitLinkage::InternalAotDll => {
                writeln!(ir, "define internal void @\"#{cont_sym}\"(ptr %state) uwtable{cold_attr} {{").unwrap();
            }
        }
        writeln!(ir, "entry:").unwrap();
        let mut call_args: Vec<String> = vec![format!("i32 {}", idx + 1)];
        if spec.needs_ctx_ptr {
            call_args.push("ptr %state".to_string());
        }
        for _ in &spec.param_gprs {
            call_args.push("i64 0".to_string());
        }
        for _ in &spec.param_xmms {
            call_args.push("<2 x i64> zeroinitializer".to_string());
        }
        if spec.reads_flags_live_in {
            call_args.push("i64 0".to_string());
            call_args.push("i64 0".to_string());
            call_args.push("i64 0".to_string());
        }
        if v2_deopt {
            let total_rets = spec.ret_gprs.len() + spec.ret_xmms.len();
            if total_rets == 0 {
                writeln!(ir, "  call {} void @\"#{fn_name}_body\"({}){noinline_attr}", crate::aot_cc_ir(), call_args.join(", ")).unwrap();
            } else {
                writeln!(ir, "  %res = call {} {ret_ty} @\"#{fn_name}_body\"({}){noinline_attr}", crate::aot_cc_ir(), call_args.join(", ")).unwrap();
                if total_rets == 1 {
                    if let Some(&g) = spec.ret_gprs.first() {
                        writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ir, "  store i64 %res, ptr %rp_g{g}, align 8").unwrap();
                    } else if let Some(&r) = spec.ret_xmms.first() {
                        let slot_idx = 12 + (r as usize);
                        writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ir, "  store <2 x i64> %res, ptr %rp_x{r}, align 16").unwrap();
                    }
                } else {
                    let mut field_idx = 0usize;
                    for &g in &spec.ret_gprs {
                        writeln!(ir, "  %rv_g{g} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                        writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ir, "  store i64 %rv_g{g}, ptr %rp_g{g}, align 8").unwrap();
                        field_idx += 1;
                    }
                    for &r in &spec.ret_xmms {
                        let slot_idx = 12 + (r as usize);
                        writeln!(ir, "  %rv_x{r} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
                        writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ir, "  store <2 x i64> %rv_x{r}, ptr %rp_x{r}, align 16").unwrap();
                        field_idx += 1;
                    }
                }
            }
            writeln!(ir, "  ret void").unwrap();
            writeln!(ir, "}}\n").unwrap();
            continue;
        }
        writeln!(
            ir,
            "  %res = call {} {ret_ty} @\"#{fn_name}_body\"({}){noinline_attr}", crate::aot_cc_ir(),
            call_args.join(", ")
        )
        .unwrap();
        if !spec.has_normal_return {
            writeln!(ir, "  ret void").unwrap();
            writeln!(ir, "}}
").unwrap();
            continue;
        }
        writeln!(ir, "  %ret_rip = extractvalue {ret_ty} %res, 0").unwrap();
        if spec.may_early_exit || spec.has_intra_calls {
            writeln!(ir, "  %ret_wmask = extractvalue {ret_ty} %res, 1").unwrap();
            writeln!(ir, "  %is_early = icmp slt i64 %ret_wmask, 0").unwrap();
            writeln!(ir, "  br i1 %is_early, label %done, label %normal_ret").unwrap();
            writeln!(ir, "normal_ret:").unwrap();
        }
        let mut field_idx = 2usize;
        for &g in &spec.ret_gprs {
            writeln!(ir, "  %rv_g{g} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
            writeln!(ir, "  %rp_g{g} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
            writeln!(ir, "  store i64 %rv_g{g}, ptr %rp_g{g}, align 8").unwrap();
            field_idx += 1;
        }
        for &r in &spec.ret_xmms {
            let slot_idx = 12 + (r as usize);
            writeln!(ir, "  %rv_x{r} = extractvalue {ret_ty} %res, {field_idx}").unwrap();
            writeln!(ir, "  %rp_x{r} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
            writeln!(ir, "  store <2 x i64> %rv_x{r}, ptr %rp_x{r}, align 16").unwrap();
            field_idx += 1;
        }
        writeln!(ir, "  %rp_rip = getelementptr inbounds i64, ptr %state, i64 20").unwrap();
        writeln!(ir, "  store i64 %ret_rip, ptr %rp_rip, align 8").unwrap();
        writeln!(ir, "  ret void").unwrap();
        if spec.may_early_exit || spec.has_intra_calls {
            writeln!(ir, "done:").unwrap();
            writeln!(ir, "  ret void").unwrap();
        }
        writeln!(ir, "}}
").unwrap();
    }
}

pub(crate) fn emit_fast_abi_prologue(
    ctx: &mut LlvmEmitCtx<'_>,
    fn_name: &str,
    continuations: &[(u64, usize)],
) {
    let ret_ty = ctx.ret_ty.clone();
    let mut params: Vec<String> = Vec::new();
    if !continuations.is_empty() {
        params.push("i32 %cont_idx".to_string());
    }
    if ctx.spec.needs_ctx_ptr {
        params.push("ptr %state".to_string());
    }
    for &g in &ctx.spec.param_gprs {
        params.push(format!("i64 %arg_gpr_{g}"));
    }
    for &r in &ctx.spec.param_xmms {
        params.push(format!("<2 x i64> %arg_xmm_{r}"));
    }
    if ctx.spec.reads_flags_live_in {
        params.push("i64 %arg_nzcv".to_string());
        params.push("i64 %arg_pf".to_string());
        params.push("i64 %arg_af".to_string());
    }
    let (link_kw, def_sym) = if !continuations.is_empty() {
        ("internal", format!("#{fn_name}_body"))
    } else if ctx.opts.external_fast_abi && is_cross_shard_fast_eligible_ex(ctx.spec, ctx.opts.v2_deopt) {
        ("dso_local", format!("{fn_name}_fast"))
    } else {
        ("internal", format!("#{fn_name}_fast"))
    };
    writeln!(
        ctx.ir,
        "define {link_kw} {} {ret_ty} @\"{def_sym}\"({}) uwtable {{", crate::aot_cc_ir(),
        params.join(", ")
    )
    .unwrap();
    writeln!(ctx.ir, "entry:").unwrap();

    // Universal Fast-ABI prologue: ZERO AotContext GPR/XMM loads!
    // Under v2_deopt non-leaf functions, preload conditionally-written local_ssa regs from %state
    // so every direct call site's sparse "deopt" bundle has 100% valid values without dirty_mask.
    let ctx_load_gprs = if ctx.spec.needs_ctx_ptr {
        let base = ctx.spec.ctx_param_gprs & ctx.spec.local_ssa_gprs;
        if ctx.opts.v2_deopt && ctx.spec.has_intra_calls {
            base | ctx.cond_write_gprs
        } else {
            base
        }
    } else {
        0u16
    };
    for g in 0u8..16 {
        writeln!(ctx.ir, "  %gpr_{g} = alloca i64, align 8").unwrap();
        if ctx.spec.param_gprs.contains(&g) {
            writeln!(ctx.ir, "  store i64 %arg_gpr_{g}, ptr %gpr_{g}, align 8").unwrap();
        } else if (ctx_load_gprs & (1u16 << g)) != 0 {
            let p = ctx.next_tmp();
            let v = ctx.next_tmp();
            writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
            writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
            writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
        } else {
            writeln!(ctx.ir, "  store i64 0, ptr %gpr_{g}, align 8").unwrap();
        }
    }
    writeln!(ctx.ir, "  %nzcv = alloca i64, align 8").unwrap();
    writeln!(ctx.ir, "  %pf = alloca i64, align 8").unwrap();
    writeln!(ctx.ir, "  %af = alloca i64, align 8").unwrap();
    if ctx.spec.reads_flags_live_in {
        writeln!(ctx.ir, "  store i64 %arg_nzcv, ptr %nzcv, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 %arg_pf, ptr %pf, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 %arg_af, ptr %af, align 8").unwrap();
    } else {
        writeln!(ctx.ir, "  store i64 0, ptr %nzcv, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 0, ptr %pf, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 0, ptr %af, align 8").unwrap();
    }
    writeln!(ctx.ir, "  %next_rip = alloca i64, align 8").unwrap();
    writeln!(ctx.ir, "  store i64 0, ptr %next_rip, align 8").unwrap();
    writeln!(ctx.ir, "  %df_step = alloca i64, align 8").unwrap();
    if ctx.spec.touches_df && ctx.spec.needs_ctx_ptr {
        writeln!(ctx.ir, "  %df_init_p = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
        writeln!(ctx.ir, "  %df_init_v = load i64, ptr %df_init_p, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 %df_init_v, ptr %df_step, align 8").unwrap();
    } else {
        writeln!(ctx.ir, "  store i64 1, ptr %df_step, align 8").unwrap();
    }
    if !ctx.opts.v2_deopt {
        writeln!(ctx.ir, "  %dirty_mask = alloca i64, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 0, ptr %dirty_mask, align 8").unwrap();
        writeln!(ctx.ir, "  %callee_wmask = alloca i64, align 8").unwrap();
        writeln!(ctx.ir, "  store i64 0, ptr %callee_wmask, align 8").unwrap();
        writeln!(ctx.ir, "  %wrote_rip = alloca i1, align 1").unwrap();
        writeln!(ctx.ir, "  store i1 false, ptr %wrote_rip, align 1").unwrap();
        let ee_write_gprs = ctx.spec.write_gprs & ctx.spec.local_ssa_gprs;
        let ee_write_xmms = ctx.spec.write_xmms & ctx.spec.local_ssa_xmms;
        let use_outlined_ee = ctx.spec.has_intra_calls && (ee_write_gprs.count_ones() + ee_write_xmms.count_ones()) >= 10;
        if ctx.spec.needs_ctx_ptr && use_outlined_ee {
            writeln!(ctx.ir, "  %ee_gbuf = alloca [21 x i64], align 16").unwrap();
            if ee_write_xmms != 0 {
                writeln!(ctx.ir, "  %ee_xbuf = alloca [16 x <2 x i64>], align 16").unwrap();
            }
        }
    } else {
        if !ctx.spec.has_intra_calls {
            for g in 0u8..16 {
                if (ctx.cond_write_gprs & (1u16 << g)) != 0 {
                    writeln!(ctx.ir, "  %w_g{g} = alloca i1, align 1").unwrap();
                    writeln!(ctx.ir, "  store i1 false, ptr %w_g{g}, align 1").unwrap();
                }
            }
            for r in 0u8..16 {
                if (ctx.cond_write_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                    writeln!(ctx.ir, "  %w_x{r} = alloca i1, align 1").unwrap();
                    writeln!(ctx.ir, "  store i1 false, ptr %w_x{r}, align 1").unwrap();
                }
            }
        }
        if ctx.spec.has_normal_return && !ctx.spec.rai_safe {
            // Phase 3.5: Non-rai_safe callee captures entry return slot [RSP] to validate on RET.
            writeln!(ctx.ir, "  %entry_rsp_v = load i64, ptr %gpr_4, align 8").unwrap();
            writeln!(ctx.ir, "  %entry_rsp_p = inttoptr i64 %entry_rsp_v to ptr").unwrap();
            writeln!(ctx.ir, "  %entry_ret_rip = load i64, ptr %entry_rsp_p, align 8").unwrap();
        }
    }
    if ctx.spec.needs_ctx_ptr {
        writeln!(ctx.ir, "  %gs_base_ptr = getelementptr inbounds i64, ptr %state, i64 17").unwrap();
        writeln!(ctx.ir, "  %gs_base = load i64, ptr %gs_base_ptr, align 8").unwrap();
        writeln!(ctx.ir, "  %image_slide_ptr = getelementptr inbounds i64, ptr %state, i64 21").unwrap();
        writeln!(ctx.ir, "  %image_slide = load i64, ptr %image_slide_ptr, align 8").unwrap();
        writeln!(ctx.ir, "  %smc_ep_slot = getelementptr inbounds i64, ptr %state, i64 23").unwrap();
        writeln!(ctx.ir, "  %smc_ep_addr = load i64, ptr %smc_ep_slot, align 8").unwrap();
    } else {
        writeln!(ctx.ir, "  %gs_base = add i64 0, 0").unwrap();
        writeln!(ctx.ir, "  %image_slide = add i64 0, 0").unwrap();
        writeln!(ctx.ir, "  %smc_ep_addr = add i64 0, 0").unwrap();
    }
    let ctx_load_xmms = if ctx.spec.needs_ctx_ptr {
        let base = ctx.spec.ctx_param_xmms & ctx.spec.local_ssa_xmms;
        if ctx.opts.v2_deopt && ctx.spec.has_intra_calls {
            base | ctx.cond_write_xmms
        } else {
            base
        }
    } else {
        0u16
    };
    for r in 0u8..16 {
        if ctx.touched_xmm[r as usize] {
            writeln!(ctx.ir, "  %xmm_{r} = alloca <2 x i64>, align 16").unwrap();
            if ctx.spec.param_xmms.contains(&r) {
                writeln!(ctx.ir, "  store <2 x i64> %arg_xmm_{r}, ptr %xmm_{r}, align 16").unwrap();
            } else if (ctx_load_xmms & (1u16 << r)) != 0 {
                let slot_idx = 12 + (r as usize);
                let p = ctx.next_tmp();
                let v = ctx.next_tmp();
                writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
            } else {
                writeln!(ctx.ir, "  store <2 x i64> zeroinitializer, ptr %xmm_{r}, align 16").unwrap();
            }
        }
    }

    // Alloca backing slot for every ValueId (LLVM SROA/mem2reg promotes to SSA registers)
        for (iid, _) in ctx.sb.instructions() {
        if let Some(res_ids) = ctx.sb.result_ids(iid) {
            for vid in res_ids {
                let raw = vid.raw().get();
                let is_vec = ctx.sb.value(vid).map(|v| v.ty() == Type::V128).unwrap_or(false);
                ctx.val_slots.entry(raw).or_insert_with(|| {
                    let slot = format!("%vslot_{raw}");
                    if is_vec {
                        writeln!(ctx.ir, "  {slot} = alloca <2 x i64>, align 16").unwrap();
                        writeln!(ctx.ir, "  store <2 x i64> zeroinitializer, ptr {slot}, align 16").unwrap();
                    } else {
                        writeln!(ctx.ir, "  {slot} = alloca i64, align 8").unwrap();
                        writeln!(ctx.ir, "  store i64 0, ptr {slot}, align 8").unwrap();
                    }
                    (slot, is_vec)
                });
            }
        }
    }

    let first_bb = ctx.sb.blocks().next().map(|(id, _)| id.index()).expect("invariant violation: SuperBlock has 0 basic blocks");
    let entry_guest_ip = ctx.sb.blocks().next().and_then(|(_, b)| b.entry_source()).and_then(|s| ctx.sb.source(s)).map(|i| i.ip()).unwrap_or(0);
    if !continuations.is_empty() && ctx.spec.needs_ctx_ptr {
        writeln!(ctx.ir, "  switch i32 %cont_idx, label %entry_normal [").unwrap();
        for (idx, &(_, _ret_bb)) in continuations.iter().enumerate() {
            writeln!(ctx.ir, "    i32 {}, label %cont_entry_{idx}", idx + 1).unwrap();
        }
        writeln!(ctx.ir, "  ]").unwrap();
        for (idx, &(_, ret_bb)) in continuations.iter().enumerate() {
            writeln!(ctx.ir, "cont_entry_{idx}:").unwrap();
            for g in 0u8..16 {
                let p = ctx.next_tmp();
                let v = ctx.next_tmp();
                writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                writeln!(ctx.ir, "  {v} = load i64, ptr {p}, align 8").unwrap();
                writeln!(ctx.ir, "  store i64 {v}, ptr %gpr_{g}, align 8").unwrap();
            }
            for r in 0u8..16 {
                if ctx.touched_xmm[r as usize] {
                    let slot_idx = 12 + (r as usize);
                    let p = ctx.next_tmp();
                    let v = ctx.next_tmp();
                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr {p}, align 16").unwrap();
                    writeln!(ctx.ir, "  store <2 x i64> {v}, ptr %xmm_{r}, align 16").unwrap();
                }
            }
            let pnz = ctx.next_tmp();
            let vnz = ctx.next_tmp();
            writeln!(ctx.ir, "  {pnz} = getelementptr inbounds i64, ptr %state, i64 16").unwrap();
            writeln!(ctx.ir, "  {vnz} = load i64, ptr {pnz}, align 8").unwrap();
            writeln!(ctx.ir, "  store i64 {vnz}, ptr %nzcv, align 8").unwrap();
            let ppf = ctx.next_tmp();
            let vpf = ctx.next_tmp();
            writeln!(ctx.ir, "  {ppf} = getelementptr inbounds i64, ptr %state, i64 18").unwrap();
            writeln!(ctx.ir, "  {vpf} = load i64, ptr {ppf}, align 8").unwrap();
            writeln!(ctx.ir, "  store i64 {vpf}, ptr %pf, align 8").unwrap();
            let paf = ctx.next_tmp();
            let vaf = ctx.next_tmp();
            writeln!(ctx.ir, "  {paf} = getelementptr inbounds i64, ptr %state, i64 19").unwrap();
            writeln!(ctx.ir, "  {vaf} = load i64, ptr {paf}, align 8").unwrap();
            writeln!(ctx.ir, "  store i64 {vaf}, ptr %af, align 8").unwrap();
            writeln!(ctx.ir, "  br label %bb{ret_bb}").unwrap();
        }
        writeln!(ctx.ir, "entry_normal:").unwrap();
    }
    if ctx.spec.has_intra_calls && ctx.spec.needs_ctx_ptr {
        // M5b Relaxed entry-hoisted SMC check (1 relaxed ldr + cbnz at entry instead of ldar per BL)
        let ep_null = ctx.next_tmp();
        writeln!(ctx.ir, "  {ep_null} = icmp eq i64 %smc_ep_addr, 0").unwrap();
        writeln!(ctx.ir, "  br i1 {ep_null}, label %bb{first_bb}, label %entry_smc_chk").unwrap();
        writeln!(ctx.ir, "entry_smc_chk:").unwrap();
        let ep_ptr = ctx.next_tmp();
        let ep_val = ctx.next_tmp();
        let ep_ok = ctx.next_tmp();
        writeln!(ctx.ir, "  {ep_ptr} = inttoptr i64 %smc_ep_addr to ptr").unwrap();
        writeln!(ctx.ir, "  {ep_val} = load i64, ptr {ep_ptr}, align 8").unwrap();
        writeln!(ctx.ir, "  {ep_ok} = icmp eq i64 {ep_val}, 0").unwrap();
        writeln!(ctx.ir, "  br i1 {ep_ok}, label %bb{first_bb}, label %entry_smc_bail, !prof !0").unwrap();
        writeln!(ctx.ir, "entry_smc_bail:").unwrap();
        let bail_rip = ctx.next_tmp();
        writeln!(ctx.ir, "  {bail_rip} = add i64 %image_slide, {}", entry_guest_ip as i64).unwrap();
        if ctx.opts.v2_deopt {
            writeln!(ctx.ir, "  store i64 {bail_rip}, ptr %next_rip, align 8").unwrap();
            writeln!(ctx.ir, "  br label %epilogue").unwrap();
        } else {
            let bail_nrp = ctx.next_tmp();
            writeln!(ctx.ir, "  {bail_nrp} = getelementptr inbounds i64, ptr %state, i64 20").unwrap();
            writeln!(ctx.ir, "  store i64 {bail_rip}, ptr {bail_nrp}, align 8").unwrap();
            writeln!(ctx.ir, "  br label %ret_early_common").unwrap();
        }
    } else {
        writeln!(ctx.ir, "  br label %bb{first_bb}").unwrap();
    }

}

pub(crate) fn emit_normal_ret(ctx: &mut LlvmEmitCtx<'_>, has_continuations: bool) {
    let ret_ty = ctx.ret_ty.clone();
    if ctx.spec.has_normal_return {
        // Normal RET path: ZERO AotContext GPR/XMM memory stores!
        writeln!(ctx.ir, "ret_normal:").unwrap();
        if ctx.spec.touches_df && ctx.spec.needs_ctx_ptr {
            let dfv = ctx.next_tmp();
            let dfp = ctx.next_tmp();
            writeln!(ctx.ir, "  {dfv} = load i64, ptr %df_step, align 8").unwrap();
            writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
            writeln!(ctx.ir, "  store i64 {dfv}, ptr {dfp}, align 8").unwrap();
        }
        if has_continuations && ctx.spec.needs_ctx_ptr {
            let cont_wb_gprs = ctx.spec.restored_callee_saved_gprs
                & ctx.spec.local_ssa_gprs
                & !(ctx.spec.ctx_ret_gprs | ctx.spec.restored_state_wb_gprs);
            let cont_wb_xmms = ctx.spec.restored_callee_saved_xmms
                & ctx.spec.local_ssa_xmms
                & !(ctx.spec.ctx_ret_xmms | ctx.spec.restored_state_wb_xmms);
            if (cont_wb_gprs | cont_wb_xmms) != 0 || ctx.opts.v2_deopt {
                // M7.5 / Unknown #71: On post-call continuation re-entry (`%cont_idx != 0`), `%state`
                // holds spilled callee-saved regs AND `[old_rsp]` is NOT the guest return address
                // (prologue already adjusted RSP), so write restored regs and `%next_rip` to `%state`.
                let is_normal = ctx.next_tmp();
                writeln!(ctx.ir, "  {is_normal} = icmp eq i32 %cont_idx, 0").unwrap();
                writeln!(ctx.ir, "  br i1 {is_normal}, label %ret_normal_body, label %ret_cont_wb, !prof !0").unwrap();
                writeln!(ctx.ir, "ret_cont_wb:").unwrap();
                if ctx.opts.v2_deopt {
                    let nrv = ctx.next_tmp();
                    let nrp = ctx.next_tmp();
                    writeln!(ctx.ir, "  {nrv} = load i64, ptr %next_rip, align 8").unwrap();
                    writeln!(ctx.ir, "  {nrp} = getelementptr inbounds i64, ptr %state, i64 20").unwrap();
                    writeln!(ctx.ir, "  store i64 {nrv}, ptr {nrp}, align 8").unwrap();
                }
                for g in 0u8..16 {
                    if (cont_wb_gprs & (1u16 << g)) != 0 {
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                    }
                }
                for r in 0u8..16 {
                    if (cont_wb_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                        let slot_idx = 12 + (r as usize);
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                    }
                }
                writeln!(ctx.ir, "  br label %ret_normal_body").unwrap();
                writeln!(ctx.ir, "ret_normal_body:").unwrap();
            }
        }
        if ctx.spec.needs_ctx_ptr {
            let ctx_store_gprs = (ctx.spec.ctx_ret_gprs | ctx.spec.restored_state_wb_gprs) & ctx.spec.local_ssa_gprs;
            for g in 0u8..16 {
                if (ctx_store_gprs & (1u16 << g)) != 0 {
                    let v = ctx.next_tmp();
                    let p = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                    writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                }
            }
            let ctx_store_xmms = (ctx.spec.ctx_ret_xmms | ctx.spec.restored_state_wb_xmms) & ctx.spec.local_ssa_xmms;
            for r in 0u8..16 {
                if (ctx_store_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                    let slot_idx = 12 + (r as usize);
                    let v = ctx.next_tmp();
                    let p = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                    writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                    writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                }
            }
        }
        if ctx.opts.v2_deopt {
            let total_rets = ctx.spec.ret_gprs.len() + ctx.spec.ret_xmms.len();
            if total_rets == 0 {
                writeln!(ctx.ir, "  ret void").unwrap();
            } else if total_rets == 1 {
                if let Some(&g) = ctx.spec.ret_gprs.first() {
                    let v = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                    writeln!(ctx.ir, "  ret i64 {v}").unwrap();
                } else if let Some(&r) = ctx.spec.ret_xmms.first() {
                    let v = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                    writeln!(ctx.ir, "  ret <2 x i64> {v}").unwrap();
                }
            } else {
                let mut cur_agg = "poison".to_string();
                let mut fidx = 0usize;
                for &g in &ctx.spec.ret_gprs {
                    let v = ctx.next_tmp();
                    let na = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                    writeln!(ctx.ir, "  {na} = insertvalue {ret_ty} {cur_agg}, i64 {v}, {fidx}").unwrap();
                    cur_agg = na;
                    fidx += 1;
                }
                for &r in &ctx.spec.ret_xmms {
                    let v = ctx.next_tmp();
                    let na = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                    writeln!(ctx.ir, "  {na} = insertvalue {ret_ty} {cur_agg}, <2 x i64> {v}, {fidx}").unwrap();
                    cur_agg = na;
                    fidx += 1;
                }
                writeln!(ctx.ir, "  ret {ret_ty} {cur_agg}").unwrap();
            }
        } else {
            let nrv = ctx.next_tmp();
            writeln!(ctx.ir, "  {nrv} = load i64, ptr %next_rip, align 8").unwrap();
            let mut cur_agg = ctx.next_tmp();
            writeln!(ctx.ir, "  {cur_agg} = insertvalue {ret_ty} poison, i64 {nrv}, 0").unwrap();
            let next_agg = ctx.next_tmp();
            writeln!(ctx.ir, "  {next_agg} = insertvalue {ret_ty} {cur_agg}, i64 0, 1").unwrap();
            cur_agg = next_agg;
            let mut fidx = 2usize;
            for &g in &ctx.spec.ret_gprs {
                let v = ctx.next_tmp();
                let na = ctx.next_tmp();
                writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                writeln!(ctx.ir, "  {na} = insertvalue {ret_ty} {cur_agg}, i64 {v}, {fidx}").unwrap();
                cur_agg = na;
                fidx += 1;
            }
            for &r in &ctx.spec.ret_xmms {
                let v = ctx.next_tmp();
                let na = ctx.next_tmp();
                writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                writeln!(ctx.ir, "  {na} = insertvalue {ret_ty} {cur_agg}, <2 x i64> {v}, {fidx}").unwrap();
                cur_agg = na;
                fidx += 1;
            }
            writeln!(ctx.ir, "  ret {ret_ty} {cur_agg}").unwrap();
        }
    }

}

pub(crate) fn emit_early_exit_epilogue(ctx: &mut LlvmEmitCtx<'_>) {
    let ret_ty = ctx.ret_ty.clone();
    writeln!(ctx.ir, "epilogue:").unwrap();
    if ctx.opts.v2_deopt {
        let can_deopt = ctx.spec.may_early_exit
            || ctx.spec.has_intra_calls
            || !ctx.spec.has_normal_return
            || !ctx.spec.rai_safe
            || ctx.opts.should_stress_deopt(ctx.entry_rva);
        if can_deopt {
            if ctx.spec.touches_df && ctx.spec.needs_ctx_ptr {
                let dfv = ctx.next_tmp();
                let dfp = ctx.next_tmp();
                writeln!(ctx.ir, "  {dfv} = load i64, ptr %df_step, align 8").unwrap();
                writeln!(ctx.ir, "  {dfp} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                writeln!(ctx.ir, "  store i64 {dfv}, ptr {dfp}, align 8").unwrap();
            }
            let mut bundle = crate::deopt::SparseDeoptBundle::default();
            for g in 0u8..16 {
                let in_ssa = (ctx.spec.local_ssa_gprs & (1u16 << g)) != 0
                    || ctx.spec.param_gprs.contains(&g);
                if in_ssa {
                    let cur = ctx.next_tmp();
                    writeln!(ctx.ir, "  {cur} = load i64, ptr %gpr_{g}, align 8").unwrap();
                    let val = if !ctx.spec.has_intra_calls
                        && (ctx.cond_write_gprs & (1u16 << g)) != 0
                        && ctx.spec.needs_ctx_ptr
                    {
                        let w = ctx.next_tmp();
                        let sp = ctx.next_tmp();
                        let orig = ctx.next_tmp();
                        let sel = ctx.next_tmp();
                        writeln!(ctx.ir, "  {w} = load i1, ptr %w_g{g}, align 1").unwrap();
                        writeln!(ctx.ir, "  {sp} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ctx.ir, "  {orig} = load i64, ptr {sp}, align 8").unwrap();
                        writeln!(ctx.ir, "  {sel} = select i1 {w}, i64 {cur}, i64 {orig}").unwrap();
                        sel
                    } else {
                        cur
                    };
                    bundle.gpr_ssa_vals.insert(g, val);
                }
            }
            for r in 0u8..16 {
                let in_ssa = ((ctx.spec.local_ssa_xmms & (1u16 << r)) != 0
                    || ctx.spec.param_xmms.contains(&r))
                    && ctx.touched_xmm[r as usize];
                if in_ssa {
                    let cur = ctx.next_tmp();
                    writeln!(ctx.ir, "  {cur} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                    let val = if !ctx.spec.has_intra_calls
                        && (ctx.cond_write_xmms & (1u16 << r)) != 0
                        && ctx.spec.needs_ctx_ptr
                    {
                        let slot_idx = 12 + (r as usize);
                        let w = ctx.next_tmp();
                        let sp = ctx.next_tmp();
                        let orig = ctx.next_tmp();
                        let sel = ctx.next_tmp();
                        writeln!(ctx.ir, "  {w} = load i1, ptr %w_x{r}, align 1").unwrap();
                        writeln!(ctx.ir, "  {sp} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ctx.ir, "  {orig} = load <2 x i64>, ptr {sp}, align 16").unwrap();
                        writeln!(ctx.ir, "  {sel} = select i1 {w}, <2 x i64> {cur}, <2 x i64> {orig}").unwrap();
                        sel
                    } else {
                        cur
                    };
                    bundle.xmm_ssa_vals.insert(r, val);
                }
            }
            let fnz = ctx.next_tmp();
            let fpf = ctx.next_tmp();
            let faf = ctx.next_tmp();
            writeln!(ctx.ir, "  {fnz} = load i64, ptr %nzcv, align 8").unwrap();
            writeln!(ctx.ir, "  {fpf} = load i64, ptr %pf, align 8").unwrap();
            writeln!(ctx.ir, "  {faf} = load i64, ptr %af, align 8").unwrap();
            bundle.flag_ssa_vals.insert(0, fnz);
            bundle.flag_ssa_vals.insert(1, fpf);
            bundle.flag_ssa_vals.insert(2, faf);
            let deopt_rip = ctx.next_tmp();
            writeln!(ctx.ir, "  {deopt_rip} = load i64, ptr %next_rip, align 8").unwrap();
            crate::deopt::emit_sparse_deopt_call(&mut ctx.ir, &deopt_rip, &bundle)
                .expect("valid SparseDeoptBundle in epilogue");
        } else {
            writeln!(ctx.ir, "  unreachable").unwrap();
        }
        writeln!(ctx.ir, "}}\n").unwrap();
        return;
    }
    // Cold EARLY_EXIT path: spill ONLY dirty registers not already written by a deeper callee
    if ctx.spec.needs_ctx_ptr && (ctx.spec.may_early_exit || ctx.spec.has_intra_calls || !ctx.spec.has_normal_return) {
        let ee_write_gprs = ctx.spec.write_gprs & ctx.spec.local_ssa_gprs;
        let ee_write_xmms = ctx.spec.write_xmms & ctx.spec.local_ssa_xmms;
        let static_dm: u64 = (ctx.spec.static_dirty_gprs as u64)
            | ((ctx.spec.static_dirty_xmms as u64) << 16);
        let dyn_ee_g = ee_write_gprs & !ctx.spec.static_dirty_gprs;
        let dyn_ee_x = ee_write_xmms & !ctx.spec.static_dirty_xmms;
        let dm = if (dyn_ee_g | dyn_ee_x) == 0 {
            format!("{static_dm}")
        } else {
            let dm_dyn = ctx.next_tmp();
            writeln!(ctx.ir, "  {dm_dyn} = load i64, ptr %dirty_mask, align 8").unwrap();
            if static_dm != 0 {
                let dm_comb = ctx.next_tmp();
                writeln!(ctx.ir, "  {dm_comb} = or i64 {dm_dyn}, {static_dm}").unwrap();
                dm_comb
            } else {
                dm_dyn
            }
        };
        let cw = ctx.next_tmp();
        let inv_cw = ctx.next_tmp();
        let to_write = ctx.next_tmp();
        let out_wm = ctx.next_tmp();
        writeln!(ctx.ir, "  {cw} = load i64, ptr %callee_wmask, align 8").unwrap();
        writeln!(ctx.ir, "  {inv_cw} = xor i64 {cw}, -1").unwrap();
        writeln!(ctx.ir, "  {to_write} = and i64 {dm}, {inv_cw}").unwrap();
        writeln!(ctx.ir, "  {out_wm} = or i64 {dm}, {cw}").unwrap();
        let use_outlined_ee = ctx.spec.has_intra_calls && (ee_write_gprs.count_ones() + ee_write_xmms.count_ones()) >= 10;
        if use_outlined_ee {
            // M6b (non-leaf): Function already has a stack frame and dynamic `callee_wmask`.
            // Pack written GPRs/XMMs + flags straight-line into %ee_gbuf/%ee_xbuf and delegate
            // masked writeback to the shared outlined cold helper `#c86_aot_early_exit_spill`.
            for g in 0u8..16 {
                if (ee_write_gprs & (1u16 << g)) != 0 {
                    let v = ctx.next_tmp();
                    let p = ctx.next_tmp();
                    writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                    writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %ee_gbuf, i64 {g}").unwrap();
                    writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                }
            }
            let has_xbuf = ee_write_xmms != 0;
            if has_xbuf {
                for r in 0u8..16 {
                    if (ee_write_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %ee_xbuf, i64 {r}").unwrap();
                        writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                    }
                }
            }
            let fv2 = ctx.next_tmp();
            let fp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {fv2} = load i64, ptr %nzcv, align 8").unwrap();
            writeln!(ctx.ir, "  {fp2} = getelementptr inbounds i64, ptr %ee_gbuf, i64 16").unwrap();
            writeln!(ctx.ir, "  store i64 {fv2}, ptr {fp2}, align 8").unwrap();
            let pfv2 = ctx.next_tmp();
            let pfp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {pfv2} = load i64, ptr %pf, align 8").unwrap();
            writeln!(ctx.ir, "  {pfp2} = getelementptr inbounds i64, ptr %ee_gbuf, i64 17").unwrap();
            writeln!(ctx.ir, "  store i64 {pfv2}, ptr {pfp2}, align 8").unwrap();
            let afv2 = ctx.next_tmp();
            let afp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {afv2} = load i64, ptr %af, align 8").unwrap();
            writeln!(ctx.ir, "  {afp2} = getelementptr inbounds i64, ptr %ee_gbuf, i64 18").unwrap();
            writeln!(ctx.ir, "  store i64 {afv2}, ptr {afp2}, align 8").unwrap();
            if ctx.spec.touches_df {
                let dfv2 = ctx.next_tmp();
                let dfp2 = ctx.next_tmp();
                writeln!(ctx.ir, "  {dfv2} = load i64, ptr %df_step, align 8").unwrap();
                writeln!(ctx.ir, "  {dfp2} = getelementptr inbounds i64, ptr %ee_gbuf, i64 19").unwrap();
                writeln!(ctx.ir, "  store i64 {dfv2}, ptr {dfp2}, align 8").unwrap();
            }
            let nrv2 = ctx.next_tmp();
            let nrp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {nrv2} = load i64, ptr %next_rip, align 8").unwrap();
            writeln!(ctx.ir, "  {nrp2} = getelementptr inbounds i64, ptr %ee_gbuf, i64 20").unwrap();
            writeln!(ctx.ir, "  store i64 {nrv2}, ptr {nrp2}, align 8").unwrap();
            let wr = ctx.next_tmp();
            writeln!(ctx.ir, "  {wr} = load i1, ptr %wrote_rip, align 1").unwrap();
            let xbuf_arg = if has_xbuf { "%ee_xbuf" } else { "null" };
            let tdf_arg = if ctx.spec.touches_df { "true" } else { "false" };
            writeln!(
                ctx.ir,
                "  call fastcc void @\"#c86_aot_early_exit_spill\"(ptr %state, ptr %ee_gbuf, ptr {xbuf_arg}, i64 {to_write}, i1 {wr}, i1 {tdf_arg})"
            )
            .unwrap();
        } else {
            // M6b (leaf): Keep leaf functions stack-frame-free! Since `callee_wmask == 0` and
            // `wrote_rip == false`, LLVM constant-folds `dirty_mask` tests on single-exit paths
            // directly into straight-line `stp` stores into `%state` with zero `x30` spill.
            for g in 0u8..16 {
                if (ee_write_gprs & (1u16 << g)) != 0 {
                    if !ctx.spec.has_intra_calls && (ctx.spec.static_dirty_gprs & (1u16 << g)) != 0 {
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                    } else {
                        let bit = ctx.next_tmp();
                        let cond = ctx.next_tmp();
                        writeln!(ctx.ir, "  {bit} = and i64 {to_write}, {}", 1u64 << g).unwrap();
                        writeln!(ctx.ir, "  {cond} = icmp ne i64 {bit}, 0").unwrap();
                        writeln!(ctx.ir, "  br i1 {cond}, label %ee_st_g{g}, label %ee_sk_g{g}").unwrap();
                        writeln!(ctx.ir, "ee_st_g{g}:").unwrap();
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        writeln!(ctx.ir, "  {v} = load i64, ptr %gpr_{g}, align 8").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds i64, ptr %state, i64 {g}").unwrap();
                        writeln!(ctx.ir, "  store i64 {v}, ptr {p}, align 8").unwrap();
                        writeln!(ctx.ir, "  br label %ee_sk_g{g}").unwrap();
                        writeln!(ctx.ir, "ee_sk_g{g}:").unwrap();
                    }
                }
            }
            for r in 0u8..16 {
                if (ee_write_xmms & (1u16 << r)) != 0 && ctx.touched_xmm[r as usize] {
                    if !ctx.spec.has_intra_calls && (ctx.spec.static_dirty_xmms & (1u16 << r)) != 0 {
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        let slot_idx = 12 + (r as usize);
                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                    } else {
                        let bit = ctx.next_tmp();
                        let cond = ctx.next_tmp();
                        writeln!(ctx.ir, "  {bit} = and i64 {to_write}, {}", 1u64 << (16 + r)).unwrap();
                        writeln!(ctx.ir, "  {cond} = icmp ne i64 {bit}, 0").unwrap();
                        writeln!(ctx.ir, "  br i1 {cond}, label %ee_st_x{r}, label %ee_sk_x{r}").unwrap();
                        writeln!(ctx.ir, "ee_st_x{r}:").unwrap();
                        let v = ctx.next_tmp();
                        let p = ctx.next_tmp();
                        let slot_idx = 12 + (r as usize);
                        writeln!(ctx.ir, "  {v} = load <2 x i64>, ptr %xmm_{r}, align 16").unwrap();
                        writeln!(ctx.ir, "  {p} = getelementptr inbounds <2 x i64>, ptr %state, i64 {slot_idx}").unwrap();
                        writeln!(ctx.ir, "  store <2 x i64> {v}, ptr {p}, align 16").unwrap();
                        writeln!(ctx.ir, "  br label %ee_sk_x{r}").unwrap();
                        writeln!(ctx.ir, "ee_sk_x{r}:").unwrap();
                    }
                }
            }
            let wr = ctx.next_tmp();
            writeln!(ctx.ir, "  {wr} = load i1, ptr %wrote_rip, align 1").unwrap();
            writeln!(ctx.ir, "  br i1 {wr}, label %ee_ret, label %ee_st_rip").unwrap();
            writeln!(ctx.ir, "ee_st_rip:").unwrap();
            let fv2 = ctx.next_tmp();
            let fp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {fv2} = load i64, ptr %nzcv, align 8").unwrap();
            writeln!(ctx.ir, "  {fp2} = getelementptr inbounds i64, ptr %state, i64 16").unwrap();
            writeln!(ctx.ir, "  store i64 {fv2}, ptr {fp2}, align 8").unwrap();
            let pfv2 = ctx.next_tmp();
            let pfp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {pfv2} = load i64, ptr %pf, align 8").unwrap();
            writeln!(ctx.ir, "  {pfp2} = getelementptr inbounds i64, ptr %state, i64 18").unwrap();
            writeln!(ctx.ir, "  store i64 {pfv2}, ptr {pfp2}, align 8").unwrap();
            let afv2 = ctx.next_tmp();
            let afp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {afv2} = load i64, ptr %af, align 8").unwrap();
            writeln!(ctx.ir, "  {afp2} = getelementptr inbounds i64, ptr %state, i64 19").unwrap();
            writeln!(ctx.ir, "  store i64 {afv2}, ptr {afp2}, align 8").unwrap();
            if ctx.spec.touches_df {
                let dfv2 = ctx.next_tmp();
                let dfp2 = ctx.next_tmp();
                writeln!(ctx.ir, "  {dfv2} = load i64, ptr %df_step, align 8").unwrap();
                writeln!(ctx.ir, "  {dfp2} = getelementptr inbounds i64, ptr %state, i64 22").unwrap();
                writeln!(ctx.ir, "  store i64 {dfv2}, ptr {dfp2}, align 8").unwrap();
            }
            let nrv2 = ctx.next_tmp();
            let nrp2 = ctx.next_tmp();
            writeln!(ctx.ir, "  {nrv2} = load i64, ptr %next_rip, align 8").unwrap();
            writeln!(ctx.ir, "  {nrp2} = getelementptr inbounds i64, ptr %state, i64 20").unwrap();
            writeln!(ctx.ir, "  store i64 {nrv2}, ptr {nrp2}, align 8").unwrap();
            writeln!(ctx.ir, "  br label %ee_ret").unwrap();
            writeln!(ctx.ir, "ee_ret:").unwrap();
        }
        writeln!(ctx.ir, "  br label %epilogue_done").unwrap();
        writeln!(ctx.ir, "epilogue_done:").unwrap();
        let out_wm_ee = ctx.next_tmp();
        writeln!(ctx.ir, "  {out_wm_ee} = or i64 {out_wm}, -9223372036854775808").unwrap();
        writeln!(ctx.ir, "  br label %ret_early_common").unwrap();
        writeln!(ctx.ir, "ret_early_common:").unwrap();
        let final_wm = if ctx.spec.has_intra_calls {
            let phi = ctx.next_tmp();
            writeln!(ctx.ir, "  {phi} = phi i64 [ {out_wm_ee}, %epilogue_done ], [ -9223372036854775808, %entry_smc_bail ]").unwrap();
            phi
        } else {
            out_wm_ee
        };
        let e0 = ctx.next_tmp();
        let e1 = ctx.next_tmp();
        writeln!(ctx.ir, "  {e0} = insertvalue {ret_ty} poison, i64 {final_wm}, 1").unwrap();
        writeln!(ctx.ir, "  {e1} = insertvalue {ret_ty} {e0}, i64 0, 0").unwrap();
        writeln!(ctx.ir, "  ret {ret_ty} {e1}").unwrap();
    } else {
        writeln!(ctx.ir, "  unreachable").unwrap();
    }
    writeln!(ctx.ir, "}}\n").unwrap();

    // Emit Outer Thunk Header registered in .c86meta

}


/// Emit an LLVM 21 ARM64EC AOT -> Native Win32 IAT marshaling thunk supporting up to 10 arguments.
/// Reads Win64 register args (RCX, RDX, R8, R9) from `MiniGuestState.gpr[1,2,8,9]`, pops the x86
/// return address from `[guest_rsp+0x00]`, reads stack args 5..10 from `[guest_rsp+0x28..0x50]`,
/// invokes `%target_fn` via ARM64EC indirect call lowering (`__os_arm64x_check_icall` + `.wowthk$aa`),
/// and writes `RAX`, `RSP += 8`, and `next_rip`.
pub fn emit_iat_call10_thunk_ir(fn_name: &str) -> String {
    format!(
        r##"target triple = "arm64ec-pc-windows-msvc"

define dso_local void @"#{fn_name}"(ptr %state, ptr %target_fn) uwtable {{
entry:
  %p_rcx = getelementptr inbounds i64, ptr %state, i64 1
  %a1 = load i64, ptr %p_rcx, align 8
  %p_rdx = getelementptr inbounds i64, ptr %state, i64 2
  %a2 = load i64, ptr %p_rdx, align 8
  %p_r8 = getelementptr inbounds i64, ptr %state, i64 8
  %a3 = load i64, ptr %p_r8, align 8
  %p_r9 = getelementptr inbounds i64, ptr %state, i64 9
  %a4 = load i64, ptr %p_r9, align 8
  %p_rsp = getelementptr inbounds i64, ptr %state, i64 4
  %rsp = load i64, ptr %p_rsp, align 8
  %rsp_ptr = inttoptr i64 %rsp to ptr

  %ret_rip = load i64, ptr %rsp_ptr, align 8
  %p_a5 = getelementptr inbounds i8, ptr %rsp_ptr, i64 40
  %a5 = load i64, ptr %p_a5, align 8
  %p_a6 = getelementptr inbounds i8, ptr %rsp_ptr, i64 48
  %a6 = load i64, ptr %p_a6, align 8
  %p_a7 = getelementptr inbounds i8, ptr %rsp_ptr, i64 56
  %a7 = load i64, ptr %p_a7, align 8
  %p_a8 = getelementptr inbounds i8, ptr %rsp_ptr, i64 64
  %a8 = load i64, ptr %p_a8, align 8
  %p_a9 = getelementptr inbounds i8, ptr %rsp_ptr, i64 72
  %a9 = load i64, ptr %p_a9, align 8
  %p_a10 = getelementptr inbounds i8, ptr %rsp_ptr, i64 80
  %a10 = load i64, ptr %p_a10, align 8

  %ret = call i64 %target_fn(i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9, i64 %a10)

  %p_rax = getelementptr inbounds i64, ptr %state, i64 0
  store i64 %ret, ptr %p_rax, align 8
  %new_rsp = add i64 %rsp, 8
  store i64 %new_rsp, ptr %p_rsp, align 8
  %p_next = getelementptr inbounds i64, ptr %state, i64 20
  store i64 %ret_rip, ptr %p_next, align 8
  ret void
}}
"##
    )
}


/// M6b: Emit the shared outlined cold EARLY_EXIT spill helper once per LLVM module.
/// Placed in `.text.cold` with `noinline cold` so LLVM's BranchProbabilityInfo automatically
/// treats all caller `epilogue:` paths as cold and sinks epilogue-only work off hot paths.
pub fn emit_early_exit_spill_helper(ir: &mut String) {
    ir.push_str(
        r##"
define internal fastcc void @"#c86_aot_early_exit_spill"(ptr %state, ptr %gbuf, ptr %xbuf, i64 %to_write, i1 %wrote_rip, i1 %touches_df) noinline cold uwtable section ".text.cold" {
entry:
  %gmask = and i64 %to_write, 65535
  %has_g = icmp ne i64 %gmask, 0
  br i1 %has_g, label %gloop, label %chk_x
gloop:
  %gi = phi i64 [ 0, %entry ], [ %gi_next, %gstep ]
  %gbit = shl i64 1, %gi
  %ghit = and i64 %gmask, %gbit
  %gdo = icmp ne i64 %ghit, 0
  br i1 %gdo, label %gst, label %gstep
gst:
  %gp_src = getelementptr inbounds i64, ptr %gbuf, i64 %gi
  %gv = load i64, ptr %gp_src, align 8
  %gp_dst = getelementptr inbounds i64, ptr %state, i64 %gi
  store i64 %gv, ptr %gp_dst, align 8
  br label %gstep
gstep:
  %gi_next = add nuw nsw i64 %gi, 1
  %gdone = icmp eq i64 %gi_next, 16
  br i1 %gdone, label %chk_x, label %gloop
chk_x:
  %xmask = lshr i64 %to_write, 16
  %xmask16 = and i64 %xmask, 65535
  %has_x = icmp ne i64 %xmask16, 0
  %xbuf_ok = icmp ne ptr %xbuf, null
  %do_x = and i1 %has_x, %xbuf_ok
  br i1 %do_x, label %xloop, label %chk_rip
xloop:
  %xi = phi i64 [ 0, %chk_x ], [ %xi_next, %xstep ]
  %xbit = shl i64 1, %xi
  %xhit = and i64 %xmask16, %xbit
  %xdo = icmp ne i64 %xhit, 0
  br i1 %xdo, label %xst, label %xstep
xst:
  %xp_src = getelementptr inbounds <2 x i64>, ptr %xbuf, i64 %xi
  %xv = load <2 x i64>, ptr %xp_src, align 16
  %xslot = add nuw nsw i64 %xi, 12
  %xp_dst = getelementptr inbounds <2 x i64>, ptr %state, i64 %xslot
  store <2 x i64> %xv, ptr %xp_dst, align 16
  br label %xstep
xstep:
  %xi_next = add nuw nsw i64 %xi, 1
  %xdone = icmp eq i64 %xi_next, 16
  br i1 %xdone, label %chk_rip, label %xloop
chk_rip:
  br i1 %wrote_rip, label %done, label %st_rip
st_rip:
  %p_nzcv_s = getelementptr inbounds i64, ptr %gbuf, i64 16
  %v_nzcv = load i64, ptr %p_nzcv_s, align 8
  %p_nzcv_d = getelementptr inbounds i64, ptr %state, i64 16
  store i64 %v_nzcv, ptr %p_nzcv_d, align 8
  %p_pf_s = getelementptr inbounds i64, ptr %gbuf, i64 17
  %v_pf = load i64, ptr %p_pf_s, align 8
  %p_pf_d = getelementptr inbounds i64, ptr %state, i64 18
  store i64 %v_pf, ptr %p_pf_d, align 8
  %p_af_s = getelementptr inbounds i64, ptr %gbuf, i64 18
  %v_af = load i64, ptr %p_af_s, align 8
  %p_af_d = getelementptr inbounds i64, ptr %state, i64 19
  store i64 %v_af, ptr %p_af_d, align 8
  %p_rip_s = getelementptr inbounds i64, ptr %gbuf, i64 20
  %v_rip = load i64, ptr %p_rip_s, align 8
  %p_rip_d = getelementptr inbounds i64, ptr %state, i64 20
  store i64 %v_rip, ptr %p_rip_d, align 8
  br i1 %touches_df, label %st_df, label %done
st_df:
  %p_df_s = getelementptr inbounds i64, ptr %gbuf, i64 19
  %v_df = load i64, ptr %p_df_s, align 8
  %p_df_d = getelementptr inbounds i64, ptr %state, i64 22
  store i64 %v_df, ptr %p_df_d, align 8
  br label %done
done:
  ret void
}
"##,
    );
}
