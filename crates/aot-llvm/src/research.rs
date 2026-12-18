//! Reusable side-by-side AOT-JIT vs. AOT-LLVM-ARM64EC research and
//! optimization-barrier analysis helpers.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::process::Command;

use aarch64_codegen::{
    BufferPool, CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet,
    StateBinding, StateBindings, StateOffset, VectorClass, VectorRegister, compile_with,
};
use aarch64_ir::{Opcode, StateSlot, SuperBlock, Type, VectorConstantKind};
use aot_cfg::FastAbiSpec;

use crate::{
    EmitLinkage, SuperBlockMetadata, TranslateOptions, emit_llvm_declarations,
    translate_superblock_with_meta,
};

const NOP_WORD: u32 = 0xd503_201f;

// Exact ARM64EC_JIT_ABI register assignments from crates/backend-aarch64/src/shared/abi.rs
const ARM64EC_GUEST_GPRS: [u8; 16] = [
    8, 0, 1, 27, 23, 29, 25, 26, 2, 3, 4, 5, 19, 20, 21, 22,
];
const ARM64EC_GUEST_VECTORS: [u8; 16] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const ARM64EC_ALLOCATABLE_GPRS: [u8; 6] = [6, 7, 14, 15, 16, 30];
const ARM64EC_SCRATCH_GPRS: [u8; 4] = [10, 11, 12, 13];

const fn register_mask(regs: &[u8]) -> u32 {
    let mut bits = 0u32;
    let mut i = 0;
    while i < regs.len() {
        bits |= 1u32 << regs[i];
        i += 1;
    }
    bits
}

struct Arm64ecJitBindings;

impl StateBindings for Arm64ecJitBindings {
    fn fixed_gprs(&self) -> RegisterSet<GprClass> {
        RegisterSet::from_bits(register_mask(&ARM64EC_GUEST_GPRS)).unwrap()
    }

    fn fixed_vectors(&self) -> RegisterSet<VectorClass> {
        RegisterSet::from_bits(register_mask(&ARM64EC_GUEST_VECTORS)).unwrap()
    }

    fn flags(&self) -> NativeFlags {
        NativeFlags::new(Gpr::new(9).unwrap(), Gpr::new(24).unwrap()).unwrap()
    }

    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>> {
        if let StateSlot::Gpr(idx) = slot {
            if ty.is_integer() {
                return ARM64EC_GUEST_GPRS
                    .get(usize::from(idx))
                    .and_then(|&r| Gpr::new(r))
                    .map(StateBinding::Register);
            }
        }
        let off: u32 = match slot {
            StateSlot::Mxcsr => 0x210,
            StateSlot::X87Control => 0x214,
            StateSlot::DirectionFlag => 0x218,
            StateSlot::DirectionStep => 0x21c,
            StateSlot::RflagsSystem => 0x220,
            StateSlot::FsBase => 0x228,
            StateSlot::GsBase => 0x230,
            StateSlot::Es => 0x238,
            StateSlot::Cs => 0x23a,
            StateSlot::Ss => 0x23c,
            StateSlot::Ds => 0x23e,
            StateSlot::Fs => 0x240,
            StateSlot::Gs => 0x242,
            StateSlot::SegmentBaseDirty => 0x244,
            StateSlot::InstructionPointer => 0x200,
            _ => return None,
        };
        Some(StateBinding::Memory(StateOffset::new(off)))
    }

    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>> {
        if let StateSlot::Vector(idx) = slot {
            if idx < 16 && ty == Type::V128 {
                return ARM64EC_GUEST_VECTORS
                    .get(usize::from(idx))
                    .and_then(|&r| VectorRegister::new(r))
                    .map(StateBinding::Register);
            }
        }
        if let StateSlot::YmmHigh(idx) = slot {
            if idx < 16 && ty == Type::V128 {
                return Some(StateBinding::Memory(StateOffset::new(
                    0x400 + u32::from(idx) * 16,
                )));
            }
        }
        None
    }

    fn vector_constant(&self, kind: VectorConstantKind) -> Option<StateOffset> {
        let off = match kind {
            VectorConstantKind::ByteBitWeights => 0x600,
            VectorConstantKind::ReverseDwords => 0x610,
            VectorConstantKind::AesKeyGenSwizzle => 0x620,
            VectorConstantKind::Sha1Round0 => 0x630,
            VectorConstantKind::Sha1Round1 => 0x640,
            VectorConstantKind::Sha1Round2 => 0x650,
            VectorConstantKind::Sha1Round3 => 0x660,
            VectorConstantKind::Fp32EvenSignMask => 0x670,
            VectorConstantKind::Fp64EvenSignMask => 0x680,
        };
        Some(StateOffset::new(off))
    }
}

pub fn make_jit_config() -> CompileConfig {
    let gprs = RegisterBank::new(
        RegisterSet::from_bits(register_mask(&ARM64EC_ALLOCATABLE_GPRS)).unwrap(),
        RegisterSet::from_bits(register_mask(&ARM64EC_SCRATCH_GPRS)).unwrap(),
    )
    .unwrap();
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(0xfffc_0000).unwrap(),
        RegisterSet::from_bits(0x0003_0000).unwrap(),
    )
    .unwrap();
    CompileConfig::new(gprs, vectors, Gpr::new(10).unwrap(), Gpr::new(28).unwrap()).unwrap()
}

/// Mutually exclusive pure AArch64 instruction categories.
#[derive(Clone, Copy, Debug, Default)]
pub struct InsnBreakdown {
    pub total: usize,
    pub tso_barrier: usize,
    pub host_stack: usize,
    pub branch_cf: usize,
    pub simd_fp: usize,
    pub guest_mem: usize,
    pub flag_bitfield: usize,
    pub scalar_alu: usize,
}

impl InsnBreakdown {
    pub fn add_assign(&mut self, other: &InsnBreakdown) {
        self.total += other.total;
        self.tso_barrier += other.tso_barrier;
        self.host_stack += other.host_stack;
        self.branch_cf += other.branch_cf;
        self.simd_fp += other.simd_fp;
        self.guest_mem += other.guest_mem;
        self.flag_bitfield += other.flag_bitfield;
        self.scalar_alu += other.scalar_alu;
    }

    pub fn record(&mut self, mnemonic: &str, operands: &str) {
        self.total += 1;
        let m = mnemonic;
        if matches!(
            m,
            "ldar" | "ldarb" | "ldarh" | "stlr" | "stlrb" | "stlrh" | "ldapr" | "ldaprb"
                | "ldaprh" | "ldapur" | "ldapurb" | "ldapurh" | "stlur" | "stlurb" | "stlurh"
                | "dmb" | "dsb" | "isb"
        ) {
            self.tso_barrier += 1;
            return;
        }
        let touches_sp = operands.contains("[sp")
            || operands.starts_with("sp,")
            || operands.contains("[x29")
            || (m == "bl" && operands.contains("chkstk"));
        if touches_sp
            && (m.starts_with("st")
                || m.starts_with("ld")
                || m == "sub"
                || m == "add"
                || m == "mov"
                || m == "bl")
        {
            self.host_stack += 1;
            return;
        }
        if m == "b"
            || m.starts_with("b.")
            || matches!(
                m,
                "cbz" | "cbnz" | "tbz" | "tbnz" | "bl" | "blr" | "br" | "ret" | "retaa" | "retab"
            )
        {
            self.branch_cf += 1;
            return;
        }
        let has_vec_reg = operands.split(|c: char| !c.is_alphanumeric()).any(|tok| {
            let b = tok.as_bytes();
            b.len() >= 2
                && matches!(b[0], b'v' | b'q' | b'd' | b's')
                && b[1..].iter().all(|c| c.is_ascii_digit())
        });
        if m.starts_with('f') || has_vec_reg {
            self.simd_fp += 1;
            return;
        }
        if m.starts_with("ld") || m.starts_with("st") || m.starts_with("cas") || m.starts_with("swp")
        {
            self.guest_mem += 1;
            return;
        }
        if matches!(
            m,
            "ubfx" | "sbfx" | "bfi" | "bfxil" | "ubfiz" | "sbfiz" | "rbit" | "clz" | "cls"
                | "csel" | "cset" | "csetm" | "csinc" | "csinv" | "csneg" | "cinc" | "cinv"
                | "cneg" | "ccmp" | "ccmn" | "mrs" | "msr" | "rmif" | "setf8" | "setf16" | "extr"
        ) {
            self.flag_bitfield += 1;
            return;
        }
        self.scalar_alu += 1;
    }

    pub fn summary_line(&self, label: &str) -> String {
        let pct = |n: usize| {
            if self.total == 0 {
                0.0
            } else {
                (n as f64) * 100.0 / (self.total as f64)
            }
        };
        format!(
            "  {label:<18} total={:6} | alu={:5} ({:4.1}%) | mem={:5} ({:4.1}%) | tso={:5} ({:4.1}%) | stack={:5} ({:4.1}%) | cf={:5} ({:4.1}%) | flag/bf={:5} ({:4.1}%) | simd={:5} ({:4.1}%)",
            self.total,
            self.scalar_alu,
            pct(self.scalar_alu),
            self.guest_mem,
            pct(self.guest_mem),
            self.tso_barrier,
            pct(self.tso_barrier),
            self.host_stack,
            pct(self.host_stack),
            self.branch_cf,
            pct(self.branch_cf),
            self.flag_bitfield,
            pct(self.flag_bitfield),
            self.simd_fp,
            pct(self.simd_fp),
        )
    }
}

/// Compile a `SuperBlock` with `aarch64-codegen` (ARM64EC JIT ABI) and return raw AArch64 words.
pub fn compile_jit_words(sb: &SuperBlock, config: CompileConfig) -> Result<Vec<u32>, String> {
    let mut sb_jit = sb.clone();
    aarch64_ir::optimize(&mut sb_jit, true);
    let pool = BufferPool::default();
    let compiled = compile_with(&sb_jit, &Arm64ecJitBindings, config, &pool)
        .map_err(|e| format!("JIT compile_with failed: {e:?}"))?;
    let parts = compiled.into_parts();
    let start_w = parts.code_word_offset + parts.body_word_offset;
    let mut end_w = parts
        .literal_pool_offset
        .map(|w| start_w + w as usize)
        .unwrap_or(parts.words.len())
        .min(parts.words.len());
    while end_w > start_w && parts.words[end_w - 1] == NOP_WORD {
        end_w -= 1;
    }
    Ok(parts.words[start_w..end_w].to_vec())
}

/// Disassemble raw AArch64 words into `(InsnBreakdown, Vec<String>)`.
pub fn disasm_jit_words(words: &[u32], tag: &str) -> Result<(InsnBreakdown, Vec<String>), String> {
    if words.is_empty() {
        return Ok((InsnBreakdown::default(), Vec::new()));
    }
    let tmp_bin = format!("/tmp/c86_research_jit_{tag}.bin");
    let tmp_elf = format!("/tmp/c86_research_jit_{tag}.elf");
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp_bin, &bytes).map_err(|e| format!("write {tmp_bin}: {e}"))?;
    let oc = Command::new("llvm-objcopy")
        .args([
            "-I",
            "binary",
            "-O",
            "elf64-littleaarch64",
            "--rename-section",
            ".data=.text,code,alloc,load,readonly",
            &tmp_bin,
            &tmp_elf,
        ])
        .output()
        .map_err(|e| format!("llvm-objcopy: {e}"))?;
    let _ = std::fs::remove_file(&tmp_bin);
    if !oc.status.success() {
        return Err(format!(
            "llvm-objcopy failed: {}",
            String::from_utf8_lossy(&oc.stderr)
        ));
    }
    let out = Command::new("llvm-objdump")
        .args(["-d", "--no-show-raw-insn", &tmp_elf])
        .output()
        .map_err(|e| format!("llvm-objdump: {e}"))?;
    let _ = std::fs::remove_file(&tmp_elf);
    if !out.status.success() {
        return Err(format!(
            "llvm-objdump failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut bd = InsnBreakdown::default();
    let mut lines = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let trimmed = line.trim();
        if let Some(colon) = trimmed.find(':') {
            let addr_part = &trimmed[..colon];
            if !addr_part.is_empty() && addr_part.chars().all(|c| c.is_ascii_hexdigit()) {
                let rest = trimmed[colon + 1..].trim();
                let mut parts = rest.splitn(2, char::is_whitespace);
                let Some(mnem) = parts.next() else { continue; };
                if mnem.starts_with("udf") || mnem.starts_with('.') {
                    continue;
                }
                let ops = parts.next().unwrap_or("").trim();
                bd.record(mnem, ops);
                lines.push(format!("  {addr_part:>6}: {mnem:<10} {ops}"));
            }
        }
    }
    Ok((bd, lines))
}

#[derive(Clone, Debug, Default)]
pub struct CoffFnDisasm {
    pub breakdown: InsnBreakdown,
    pub lines: Vec<String>,
}

/// Disassemble an ARM64EC COFF `.obj` file per exact symbol name.
pub fn disasm_coff_by_symbol(obj_path: &str) -> Result<BTreeMap<String, CoffFnDisasm>, String> {
    let sym_out = Command::new("llvm-objdump")
        .args(["-t", obj_path])
        .output()
        .map_err(|e| format!("llvm-objdump -t: {e}"))?;
    let mut sec_syms: BTreeMap<usize, BTreeMap<u64, String>> = BTreeMap::new();
    for line in String::from_utf8_lossy(&sym_out.stdout).lines() {
        if let Some(sec_start) = line.find("(sec ") {
            let after = &line[sec_start + 5..];
            if let Some(rp) = after.find(')') {
                if let Ok(sec_num) = after[..rp].trim().parse::<usize>() {
                    let tokens: Vec<&str> = line.split_whitespace().collect();
                    if tokens.len() >= 2 {
                        let sym_name = tokens[tokens.len() - 1];
                        let off_tok = tokens[tokens.len() - 2];
                        let is_fn_ty = line.contains("(ty  20)") || line.contains("(ty 20)");
                        let is_c86 = sym_name.starts_with("#c86_aot_fn_")
                            || sym_name.starts_with("c86_aot_fn_");
                        if is_c86 || is_fn_ty {
                            if let Some(hex) = off_tok.strip_prefix("0x") {
                                if let Ok(off) = u64::from_str_radix(hex, 16) {
                                    let entry = sec_syms.entry(sec_num).or_default();
                                    if is_c86 || !entry.contains_key(&off) {
                                        entry.insert(off, sym_name.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let hdr_out = Command::new("llvm-objdump")
        .args(["-h", obj_path])
        .output()
        .map_err(|e| format!("llvm-objdump -h: {e}"))?;
    let mut nonempty_text_secs: Vec<usize> = Vec::new();
    for line in String::from_utf8_lossy(&hdr_out.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 5 && (parts[1] == ".text" || parts[1].starts_with(".text$")) {
            if let (Ok(idx), Ok(size)) = (
                parts[0].parse::<usize>(),
                u64::from_str_radix(parts[2], 16),
            ) {
                if size > 0 {
                    nonempty_text_secs.push(idx + 1);
                }
            }
        }
    }

    let out = Command::new("llvm-objdump")
        .args(["-d", "--no-show-raw-insn", obj_path])
        .output()
        .map_err(|e| format!("llvm-objdump -d: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);

    let mut result: BTreeMap<String, CoffFnDisasm> = BTreeMap::new();
    let mut text_sec_cursor: usize = 0;
    let mut cur_sec_num: Option<usize> = None;
    let mut cur_sym: Option<String> = None;
    let mut cur_insns: Vec<(String, String, String)> = Vec::new();

    let flush = |sym: &mut Option<String>,
                 insns: &mut Vec<(String, String, String)>,
                 map: &mut BTreeMap<String, CoffFnDisasm>| {
        if let Some(s) = sym.take() {
            while let Some((_, m, _)) = insns.last() {
                if m == "nop" || m.starts_with("udf") {
                    insns.pop();
                } else {
                    break;
                }
            }
            let mut fd = CoffFnDisasm::default();
            for (addr, m, ops) in insns.drain(..) {
                fd.breakdown.record(&m, &ops);
                fd.lines.push(format!("  {addr:>6}: {m:<10} {ops}"));
            }
            map.insert(s, fd);
        } else {
            insns.clear();
        }
    };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(sec_name) = trimmed.strip_prefix("Disassembly of section ") {
            flush(&mut cur_sym, &mut cur_insns, &mut result);
            let sec_clean = sec_name.trim_end_matches(':');
            if sec_clean == ".text" || sec_clean.starts_with(".text$") {
                cur_sec_num = nonempty_text_secs.get(text_sec_cursor).copied();
                text_sec_cursor += 1;
            } else {
                cur_sec_num = None;
            }
            continue;
        }
        if cur_sec_num.is_none() {
            continue;
        }
        if trimmed.ends_with(">:") {
            if let (Some(lt), Some(gt)) = (trimmed.find('<'), trimmed.rfind('>')) {
                let off_hex = trimmed[..lt].trim();
                let off = u64::from_str_radix(off_hex, 16).unwrap_or(u64::MAX);
                let label = &trimmed[lt + 1..gt];
                let resolved = cur_sec_num
                    .and_then(|sn| sec_syms.get(&sn))
                    .and_then(|m| m.get(&off))
                    .cloned()
                    .unwrap_or_else(|| label.to_string());
                flush(&mut cur_sym, &mut cur_insns, &mut result);
                cur_sym = Some(resolved);
            }
            continue;
        }
        if let Some(colon) = trimmed.find(':') {
            let addr_part = &trimmed[..colon];
            if !addr_part.is_empty() && addr_part.chars().all(|c| c.is_ascii_hexdigit()) {
                let addr = u64::from_str_radix(addr_part, 16).unwrap_or(u64::MAX);
                if let Some(new_sym) = cur_sec_num
                    .and_then(|sn| sec_syms.get(&sn))
                    .and_then(|m| m.get(&addr))
                {
                    if cur_sym.as_deref() != Some(new_sym.as_str()) {
                        flush(&mut cur_sym, &mut cur_insns, &mut result);
                        cur_sym = Some(new_sym.clone());
                    }
                }
                let rest = trimmed[colon + 1..].trim();
                let mut parts = rest.splitn(2, char::is_whitespace);
                let Some(mnem) = parts.next() else { continue; };
                if mnem.starts_with('.') {
                    continue;
                }
                let ops = parts.next().unwrap_or("").trim().to_string();
                cur_insns.push((addr_part.to_string(), mnem.to_string(), ops));
            }
        }
    }
    flush(&mut cur_sym, &mut cur_insns, &mut result);
    Ok(result)
}

/// Automated optimization-barrier diagnostics for a single function.
#[derive(Clone, Debug, Default)]
pub struct BarrierReport {
    pub sret_spill: bool,
    pub ret_gpr_count: usize,
    pub ret_xmm_count: usize,
    pub param_gpr_count: usize,
    pub param_xmm_count: usize,
    /// Callee-saved Win64 GPRs (RBX=3, RBP=5, RSI=6, RDI=7, R12..R15=12..15) in BOTH param & ret.
    pub roundtrip_callee_saved_gprs: Vec<u8>,
    /// True if RSP (gpr 4) is in both param & ret.
    pub roundtrip_rsp: bool,
    pub has_early_exit: bool,
    pub has_intra_calls: bool,
    pub stack_excess: isize,
    pub mem_excess: isize,
    pub flag_excess: isize,
    pub cf_excess: isize,
    pub simd_excess: isize,
    pub tso_excess: isize,
    pub alu_excess: isize,
    pub spill_helper_calls: usize,
    pub uses_state_ptr_in_body: bool,
}

const WIN64_CALLEE_SAVED: [u8; 8] = [3, 5, 6, 7, 12, 13, 14, 15];

pub fn gpr_name(g: u8) -> &'static str {
    match g {
        0 => "rax",
        1 => "rcx",
        2 => "rdx",
        3 => "rbx",
        4 => "rsp",
        5 => "rbp",
        6 => "rsi",
        7 => "rdi",
        8 => "r8",
        9 => "r9",
        10 => "r10",
        11 => "r11",
        12 => "r12",
        13 => "r13",
        14 => "r14",
        15 => "r15",
        _ => "r?",
    }
}

pub fn analyze_barriers(
    spec: &FastAbiSpec,
    jit: &InsnBreakdown,
    llvm: &InsnBreakdown,
    llvm_lines: &[String],
) -> BarrierReport {
    let mut r = BarrierReport {
        sret_spill: spec.ret_gprs.len() + 2 > 8 || spec.ret_xmms.len() > 8,
        ret_gpr_count: spec.ret_gprs.len(),
        ret_xmm_count: spec.ret_xmms.len(),
        param_gpr_count: spec.param_gprs.len(),
        param_xmm_count: spec.param_xmms.len(),
        has_early_exit: spec.may_early_exit,
        has_intra_calls: spec.has_intra_calls,
        stack_excess: llvm.host_stack as isize - jit.host_stack as isize,
        mem_excess: llvm.guest_mem as isize - jit.guest_mem as isize,
        flag_excess: llvm.flag_bitfield as isize - jit.flag_bitfield as isize,
        cf_excess: llvm.branch_cf as isize - jit.branch_cf as isize,
        simd_excess: llvm.simd_fp as isize - jit.simd_fp as isize,
        tso_excess: llvm.tso_barrier as isize - jit.tso_barrier as isize,
        alu_excess: llvm.scalar_alu as isize - jit.scalar_alu as isize,
        uses_state_ptr_in_body: spec.needs_ctx_ptr,
        ..Default::default()
    };
    for &g in &WIN64_CALLEE_SAVED {
        if spec.param_gprs.contains(&g) && spec.ret_gprs.contains(&g) {
            r.roundtrip_callee_saved_gprs.push(g);
        }
    }
    r.roundtrip_rsp = spec.param_gprs.contains(&4) && spec.ret_gprs.contains(&4);
    for line in llvm_lines {
        if line.contains("c86_aot_early_exit_spill") {
            r.spill_helper_calls += 1;
        }
    }
    r
}

pub struct SingleInspectResult {
    pub raw_ir: String,
    pub opt_ir: String,
    pub fast_disasm: CoffFnDisasm,
    pub thunk_disasm: CoffFnDisasm,
}

/// Compile a single function (with its module's `fast_callees` declared) through LLVM 21 `-O2`
/// and return raw IR, post-`-O2` IR, and disassembled `_fast` + outer thunk.
pub fn inspect_single_llvm(
    fn_name: &str,
    sb: &SuperBlock,
    spec: &FastAbiSpec,
    meta: &SuperBlockMetadata,
    fast_callees: &BTreeMap<u64, (String, FastAbiSpec)>,
    rcpc2: bool,
) -> Result<SingleInspectResult, String> {
    let mut raw_ir = String::with_capacity(64 * 1024);
    emit_llvm_declarations(&mut raw_ir);
    // Declare any intra-module callees referenced by this function
    for (_, blk) in sb.blocks() {
        if let Some(term) = blk.terminator() {
            if let aarch64_ir::TerminatorKind::Call {
                target: aarch64_ir::ExitTarget::Guest(ip),
                ..
            } = term.kind()
            {
                if let Some((csym, cspec)) = fast_callees.get(&ip) {
                    if csym != fn_name {
                        let ptypes = crate::fast_abi_param_types(cspec);
                        let rty = crate::fast_abi_ret_type(cspec);
                        let sym = crate::fast_ir_symbol(csym, false, cspec);
                        let _ = writeln!(
                            raw_ir,
                            "declare fastcc {rty} @\"{sym}\"({})",
                            ptypes.join(", ")
                        );
                    }
                }
            }
        }
    }
    let opts = TranslateOptions {
        has_volatile_metadata: false,
        linkage: EmitLinkage::ExternalArm64ec,
        omit_declarations: true,
        noinline_thunk_call: true,
        enable_continuations: false,
        cold_thunks: true,
        external_fast_abi: false,
        ..TranslateOptions::default()
    };
    let body_ir = translate_superblock_with_meta(
        fn_name,
        sb,
        opts,
        spec,
        Some(fast_callees),
        meta,
    )?;
    raw_ir.push_str(&body_ir);

    let features = if rcpc2 { "+lse,+rcpc,+rcpc-immo" } else { "+lse" };
    aot_llvm_sys::init_aarch64();
    let out = aot_llvm_sys::compile_ir_ex(
        &raw_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        features,
        2,
        false,
        true,
    )?;
    let obj_path = format!("/tmp/c86_research_single_{fn_name}.obj");
    std::fs::write(&obj_path, &out.object_bytes).map_err(|e| format!("write obj: {e}"))?;
    let map = disasm_coff_by_symbol(&obj_path)?;
    let _ = std::fs::remove_file(&obj_path);

    let fast_sym = format!("#{fn_name}_fast");
    let thunk_sym = format!("#{fn_name}");
    let fast_disasm = map.get(&fast_sym).cloned().unwrap_or_default();
    let thunk_disasm = map.get(&thunk_sym).cloned().unwrap_or_default();

    Ok(SingleInspectResult {
        raw_ir,
        opt_ir: out.optimized_ir,
        fast_disasm,
        thunk_disasm,
    })
}

/// Count how many `aarch64-ir` opcodes of each kind appear in a `SuperBlock` (for barrier correlation).
pub fn count_ir_opcodes(sb: &SuperBlock) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (bb_id, _) in sb.blocks() {
        if let Some(iter) = sb.block_instructions(bb_id) {
            for iid in iter {
                if let Some(inst) = sb.instruction(iid) {
                    let op = inst.opcode();
                    if op == Opcode::Immediate {
                        continue;
                    }
                    *counts.entry(format!("{op:?}")).or_default() += 1;
                }
            }
        }
    }
    counts
}
