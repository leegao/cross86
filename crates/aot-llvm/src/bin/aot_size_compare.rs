//! Epilogue-3 P0: Apples-to-apples pure AArch64 instruction-size analyzer
//! comparing cross86 AOT-JIT (`crates/aarch64-codegen` under ARM64EC JIT ABI)
//! against AOT-LLVM-ARM64EC (`crates/aot-llvm` + LLVM 21 `-O2`, no JIT-SRA)
//! on the exact same lifted `SuperBlock`s.
//!
//! Strictly counts pure AArch64 machine instructions and instruction bytes only
//! (excluding literal pools, jump tables, rodata, `.pdata`, `.c86meta`,
//! `.a64xrm`, fallback stubs, and trailing alignment `nop`/`udf` padding).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::process::Command;

use aarch64_codegen::{
    BufferPool, CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet,
    StateBinding, StateBindings, StateOffset, VectorClass, VectorRegister, compile_with,
};
use aarch64_ir::{StateSlot, Type, VectorConstantKind};
use aot_cfg::PeImage;
use aot_llvm::metrics::{
    AggregateMetrics, BaselineReport, BinaryBaselineMetrics, StructuralBreakdown,
    classify_function_structural,
};
use aot_llvm::{
    EmitLinkage, SuperBlockMetadata, TranslateOptions, emit_llvm_declarations,
    translate_superblock_with_meta,
};

const NOP_WORD: u32 = 0xd503_201f;

fn has_unresolved_call_truncation(
    sb: &aarch64_ir::SuperBlock,
    fast_callees: &BTreeMap<u64, (String, aot_cfg::FastAbiSpec)>,
) -> bool {
    use aarch64_ir::{ExitTarget, TerminatorKind};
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
        // Representative context offsets (16-byte aligned where needed) for non-GPR slots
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
                return Some(StateBinding::Memory(StateOffset::new(0x400 + u32::from(idx) * 16)));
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

fn make_jit_config() -> CompileConfig {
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


/// Mutually exclusive pure AArch64 instruction categories for bloat root-cause analysis.
#[derive(Clone, Copy, Debug, Default)]
struct InsnBreakdown {
    total: usize,
    tso_barrier: usize,
    host_stack: usize,
    branch_cf: usize,
    simd_fp: usize,
    guest_mem: usize,
    flag_bitfield: usize,
    scalar_alu: usize,
}

impl InsnBreakdown {
    fn add_assign(&mut self, other: &InsnBreakdown) {
        self.total += other.total;
        self.tso_barrier += other.tso_barrier;
        self.host_stack += other.host_stack;
        self.branch_cf += other.branch_cf;
        self.simd_fp += other.simd_fp;
        self.guest_mem += other.guest_mem;
        self.flag_bitfield += other.flag_bitfield;
        self.scalar_alu += other.scalar_alu;
    }

    fn record(&mut self, mnemonic: &str, operands: &str) {
        self.total += 1;
        let m = mnemonic;
        // 1. TSO acquire/release barriers
        if matches!(
            m,
            "ldar" | "ldarb" | "ldarh" | "stlr" | "stlrb" | "stlrh" | "ldapr" | "ldaprb" | "ldaprh"
                | "dmb" | "dsb" | "isb"
        ) {
            self.tso_barrier += 1;
            return;
        }
        // 2. Host stack frame / spills / __chkstk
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
        // 3. Branches & control flow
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
        // 4. SIMD / FP vector ops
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
        // 5. Guest memory loads / stores (non-stack, non-TSO)
        if m.starts_with("ld") || m.starts_with("st") || m.starts_with("cas") || m.starts_with("swp") {
            self.guest_mem += 1;
            return;
        }
        // 6. Flag / bitfield / conditional-select emulation
        if matches!(
            m,
            "ubfx" | "sbfx" | "bfi" | "bfxil" | "ubfiz" | "sbfiz" | "rbit" | "clz" | "cls"
                | "csel" | "cset" | "csetm" | "csinc" | "csinv" | "csneg" | "cinc" | "cinv" | "cneg"
                | "ccmp" | "ccmn" | "mrs" | "msr" | "rmif" | "setf8" | "setf16" | "extr"
        ) {
            self.flag_bitfield += 1;
            return;
        }
        // 7. Scalar ALU / moves / immediates
        self.scalar_alu += 1;
    }

    fn summary_line(&self, label: &str) -> String {
        let pct = |n: usize| {
            if self.total == 0 {
                0.0
            } else {
                (n as f64) * 100.0 / (self.total as f64)
            }
        };
        format!(
            "  {label:<18} total={:6} | alu={:6} ({:4.1}%) | mem={:6} ({:4.1}%) | tso={:6} ({:4.1}%) | stack={:6} ({:4.1}%) | cf={:6} ({:4.1}%) | flag/bf={:6} ({:4.1}%) | simd={:5} ({:4.1}%)",
            self.total,
            self.scalar_alu, pct(self.scalar_alu),
            self.guest_mem, pct(self.guest_mem),
            self.tso_barrier, pct(self.tso_barrier),
            self.host_stack, pct(self.host_stack),
            self.branch_cf, pct(self.branch_cf),
            self.flag_bitfield, pct(self.flag_bitfield),
            self.simd_fp, pct(self.simd_fp),
        )
    }
}

/// Disassemble raw AArch64 instruction words (from cross86 JIT) in one batch via `llvm-objdump`.
fn classify_jit_words_batch(words: &[u32], tag: &str) -> Result<InsnBreakdown, String> {
    if words.is_empty() {
        return Ok(InsnBreakdown::default());
    }
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let tmp_bin = tmp_dir.join(format!("jit_words_{pid}_{tag}.bin")).to_string_lossy().into_owned();
    let tmp_elf = tmp_dir.join(format!("jit_words_{pid}_{tag}.elf")).to_string_lossy().into_owned();
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp_bin, &bytes).map_err(|e| format!("write {tmp_bin}: {e}"))?;
    let oc = Command::new("llvm-objcopy")
        .args([
            "-I", "binary", "-O", "elf64-littleaarch64",
            "--rename-section", ".data=.text,code,alloc,load,readonly",
            &tmp_bin, &tmp_elf,
        ])
        .output()
        .map_err(|e| format!("run llvm-objcopy on jit bin: {e}"))?;
    let _ = std::fs::remove_file(&tmp_bin);
    if !oc.status.success() {
        return Err(format!("llvm-objcopy failed: {}", String::from_utf8_lossy(&oc.stderr)));
    }
    let out = Command::new("llvm-objdump")
        .args(["-d", "--no-show-raw-insn", &tmp_elf])
        .output()
        .map_err(|e| format!("run llvm-objdump on jit elf: {e}"))?;
    let _ = std::fs::remove_file(&tmp_elf);
    if !out.status.success() {
        return Err(format!(
            "llvm-objdump jit bin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut bd = InsnBreakdown::default();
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
            }
        }
    }
    Ok(bd)
}

/// Count and classify pure AArch64 instructions per EXACT COFF symbol name (keeping
/// `#c86_aot_fn_<rva>` outer thunk and `#c86_aot_fn_<rva>_fast` inner body separate!).
#[derive(Clone, Debug, Default)]
struct SymbolDisasm {
    bd: InsnBreakdown,
    insns: Vec<(String, String)>,
}

fn count_pure_llvm_insns_exact(
    obj_path: &str,
) -> Result<BTreeMap<String, SymbolDisasm>, String> {
    let sym_out = Command::new("llvm-objdump")
        .args(["-t", obj_path])
        .output()
        .map_err(|e| format!("failed to run llvm-objdump -t: {e}"))?;
    if !sym_out.status.success() {
        return Err(format!(
            "llvm-objdump -t failed: {}",
            String::from_utf8_lossy(&sym_out.stderr)
        ));
    }
    // Map (1-based COFF section number) -> (byte offset -> symbol name) for all function symbols.
    // Using exact (section, offset) ranges avoids COFF symbol collisions when multiple internal
    // `_fast` functions share one `.text` section or when offset 0 is labeled `<.text>:`.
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
                        let is_c86 = sym_name.starts_with("#c86_aot_fn_") || sym_name.starts_with("c86_aot_fn_");
                        if is_c86 || is_fn_ty {
                            if let Some(hex) = off_tok.strip_prefix("0x") {
                                if let Ok(off) = u64::from_str_radix(hex, 16) {
                                    // Prefer c86_aot_fn_ names over generic labels at the same offset.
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
        .map_err(|e| format!("failed to run llvm-objdump -h: {e}"))?;
    if !hdr_out.status.success() {
        return Err(format!(
            "llvm-objdump -h failed: {}",
            String::from_utf8_lossy(&hdr_out.stderr)
        ));
    }
    let mut nonempty_text_secs: Vec<usize> = Vec::new();
    for line in String::from_utf8_lossy(&hdr_out.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 5 && parts[1] == ".text" {
            if let (Ok(idx), Ok(size)) = (parts[0].parse::<usize>(), u64::from_str_radix(parts[2], 16)) {
                if size > 0 {
                    nonempty_text_secs.push(idx + 1);
                }
            }
        }
    }

    let out = Command::new("llvm-objdump")
        .args(["-d", "--no-show-raw-insn", obj_path])
        .output()
        .map_err(|e| format!("failed to run llvm-objdump -d: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llvm-objdump -d failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut counts: BTreeMap<String, SymbolDisasm> = BTreeMap::new();
    let mut text_sec_cursor: usize = 0;
    let mut cur_sec_num: Option<usize> = None;
    let mut cur_sym: Option<String> = None;
    let mut cur_insns: Vec<(String, String)> = Vec::new();

    let flush = |sym: &mut Option<String>,
                 insns: &mut Vec<(String, String)>,
                 map: &mut BTreeMap<String, SymbolDisasm>| {
        if let Some(name) = sym.take() {
            if name.starts_with("#c86_aot_fn_") || name.starts_with("c86_aot_fn_") {
                while let Some((last_m, _)) = insns.last() {
                    if last_m == "nop" || last_m.starts_with("udf") {
                        insns.pop();
                    } else {
                        break;
                    }
                }
                let entry = map.entry(name).or_default();
                for (m, ops) in insns.drain(..) {
                    if !m.starts_with("udf") && !m.starts_with('.') {
                        entry.bd.record(&m, &ops);
                        entry.insns.push((m, ops));
                    }
                }
            } else {
                insns.clear();
            }
        } else {
            insns.clear();
        }
    };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(sec_name) = trimmed
            .strip_prefix("Disassembly of section ")
            .and_then(|s| s.strip_suffix(':'))
        {
            flush(&mut cur_sym, &mut cur_insns, &mut counts);
            if sec_name == ".text" {
                cur_sec_num = nonempty_text_secs.get(text_sec_cursor).copied();
                text_sec_cursor += 1;
            } else {
                cur_sec_num = None;
            }
            continue;
        }
        if trimmed.ends_with(">:") {
            continue;
        }
        if let Some(sec_num) = cur_sec_num {
            if let Some(colon) = trimmed.find(':') {
                let addr_part = &trimmed[..colon];
                if !addr_part.is_empty() && addr_part.chars().all(|c| c.is_ascii_hexdigit()) {
                    if let Ok(addr) = u64::from_str_radix(addr_part, 16) {
                        let owner = sec_syms
                            .get(&sec_num)
                            .and_then(|m| m.range(..=addr).next_back())
                            .map(|(_, s)| s.as_str());
                        if owner != cur_sym.as_deref() {
                            flush(&mut cur_sym, &mut cur_insns, &mut counts);
                            cur_sym = owner.map(|s| s.to_string());
                        }
                        if cur_sym.is_some() {
                            let rest = trimmed[colon + 1..].trim();
                            let mut parts = rest.splitn(2, char::is_whitespace);
                            if let Some(mnem) = parts.next() {
                                let ops = parts.next().unwrap_or("").trim();
                                cur_insns.push((mnem.to_string(), ops.to_string()));
                            }
                        }
                    }
                }
            }
        }
    }
    flush(&mut cur_sym, &mut cur_insns, &mut counts);
    Ok(counts)
}

#[derive(Debug)]
struct FnRow {
    rva: u32,
    guest_bytes: u32,
    x86_insns: usize,
    jit_insns: usize,
    unthunked_insns: usize,
    thunk_insns: usize,
    structural: StructuralBreakdown,
    has_normal_return: bool,
}

#[derive(Clone, Copy)]
struct CliOpts {
    detail: bool,
    separate_thunks: bool,
    bloat_breakdown: bool,
    relax_tso: bool,
    v2_rai_bare_ret: bool,
    backend_v2: bool,
    tso_layer: u8,
    target_features: &'static str,
    opt_level: i32,
    max_funcs: Option<usize>,
}

fn print_pareto(label: &str, jit: usize, unthunked: usize, thunks: usize) {
    if jit == 0 {
        return;
    }
    let u_ratio = unthunked as f64 / jit as f64;
    let t_ratio = thunks as f64 / jit as f64;
    let tot_ratio = (unthunked + thunks) as f64 / jit as f64;
    println!(
        "  PARETO [{label}]: JIT={jit} | Unthunked={unthunked} ({u_ratio:.3}x) | Thunks={thunks} ({t_ratio:.3}x) | Combined={} ({tot_ratio:.3}x)",
        unthunked + thunks
    );
    if thunks > 0 {
        if unthunked <= jit {
            let p_star = ((jit - unthunked) as f64 / thunks as f64) * 100.0;
            println!(
                "    Break-even JIT->EC entry fraction p* = {:.1}% (at p <= {:.1}%, Unthunked + p*Thunks <= AOT-JIT!)",
                p_star.min(100.0),
                p_star.min(100.0)
            );
        } else {
            let need_p0 = (1.0 - (jit as f64 / unthunked as f64)) * 100.0;
            let need_p5 = (1.0 - ((jit as f64 - 0.05 * thunks as f64) / unthunked as f64)) * 100.0;
            let need_p10 = (1.0 - ((jit as f64 - 0.10 * thunks as f64) / unthunked as f64)) * 100.0;
            let need_p100 = (1.0 - ((jit as f64 - thunks as f64) / unthunked as f64)) * 100.0;
            println!(
                "    Unthunked > JIT by {:+.1}% -> Required unthunked reduction r(p) for 1.0x parity: p=0%: {:.1}% | p=5%: {:.1}% | p=10%: {:.1}% | p=100%: {:.1}%",
                (u_ratio - 1.0) * 100.0,
                need_p0,
                need_p5,
                need_p10,
                need_p100,
            );
        }
    }
}

fn analyze_binary(pe_path: &str, cli: CliOpts) -> Result<Option<BinaryBaselineMetrics>, String> {
    let pe = PeImage::load(pe_path)?;
    let all_funcs = pe.build_logical_functions();
    let total_pe_funcs = all_funcs.len();

    // Stratified sampling across the entire .text section when binary exceeds `--max-funcs`
    let funcs: Vec<&_> = if let Some(limit) = cli.max_funcs {
        if all_funcs.len() > limit {
            let stride = all_funcs.len() as f64 / limit as f64;
            (0..limit)
                .map(|i| &all_funcs[((i as f64) * stride) as usize])
                .collect()
        } else {
            all_funcs.iter().collect()
        }
    } else {
        all_funcs.iter().collect()
    };

    let vol_meta = pe.has_volatile_metadata || cli.relax_tso;
    let bindings = Arm64ecJitBindings;
    let jit_cfg = make_jit_config();
    let pool = BufferPool::default();

    // Pre-pass: lift all safe native functions via aot_cfg::lift_pe_function + compute Universal Fast-ABI specs
    let mut direct_callees: BTreeMap<u64, String> = BTreeMap::new();
    let mut lifted_sbs: BTreeMap<u64, aarch64_ir::SuperBlock> = BTreeMap::new();
    let mut lifted_metas: BTreeMap<u64, SuperBlockMetadata> = BTreeMap::new();
    let mut jt_sites_total: usize = 0;
    for &f in &funcs {
        let root_rva = f.root_rva;
        let sym = format!("c86_aot_fn_{root_rva:08x}");
        if let Ok(lf) = aot_cfg::lift_pe_function(&pe, f, vol_meta) {
            let meta = SuperBlockMetadata::from_lifted(&lf, pe.immutable_va_ranges(), pe.image_base);
            let sb = lf.sb;
            if is_safe_aot_body(&sb) {
                let single_spec = aot_cfg::compute_single_fn_fast_abi(&sb);
                if translate_superblock_with_meta(
                    &sym,
                    &sb,
                    TranslateOptions {
                        has_volatile_metadata: vol_meta,
                        linkage: EmitLinkage::ExternalArm64ec,
                        omit_declarations: true,
                        noinline_thunk_call: false,
                ..Default::default()
                    },
                    &single_spec,
                    None,
                    &meta,
                )
                .is_ok()
                {
                    let va = pe.image_base + root_rva as u64;
                    jt_sites_total += meta.jump_table_targets.len();
                    direct_callees.insert(va, sym);
                    lifted_sbs.insert(va, sb);
                    lifted_metas.insert(va, meta);
                }
            }
        }
    }
    eprintln!("M6a jump-table sites resolved across lifted functions: {jt_sites_total}");

    let sb_refs: BTreeMap<u64, &aarch64_ir::SuperBlock> =
        lifted_sbs.iter().map(|(&k, v)| (k, v)).collect();
    let (verified_pdata, _) = aot_cfg::verify_all_pe_pdata(&pe);
    let mut fast_specs = aot_cfg::compute_module_fast_abi_with_pdata(
        &sb_refs,
        pe.image_base,
        Some(&verified_pdata),
    );
    if cli.v2_rai_bare_ret {
        aot_cfg::propagate_rai_bare_ret(&pe, &sb_refs, &mut fast_specs);
        let rai_cnt = fast_specs.values().filter(|s| s.rai_safe).count();
        let bare_cnt = fast_specs.values().filter(|s| s.bare_ret_safe).count();
        eprintln!(
            "Phase 3.5 v2_rai_bare_ret: {rai_cnt}/{} rai_safe, {bare_cnt}/{} bare_ret_safe",
            fast_specs.len(),
            fast_specs.len()
        );
    }
    let fast_callees: BTreeMap<u64, (String, aot_cfg::FastAbiSpec)> = fast_specs
        .iter()
        .filter_map(|(&va, spec)| {
            direct_callees.get(&va).map(|sym| (va, (sym.clone(), spec.clone())))
        })
        .collect();

    // Optional `--backend=v2`: lift functions through `aot-x86-ir` + `aot-llvm-v2`
    let mut v2_lifted_ir: BTreeMap<u64, String> = BTreeMap::new();
    let mut v2_intrinsics: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    if cli.backend_v2 {
        let imm_ranges = pe.immutable_va_ranges();
        let all_pe_vas: std::collections::BTreeSet<u64> =
            all_funcs.iter().map(|f| pe.image_base + f.root_rva as u64).collect();
        let v2_lift_cfg = aot_x86_ir::lift::LiftConfig {
            rdata_ranges: imm_ranges.clone(),
            known_callees: all_pe_vas,
        };
        let v2_rodata_slices: Vec<aot_x86_ir::jump_table::RodataSlice<'_>> = imm_ranges
            .iter()
            .filter_map(|&(va_lo, va_hi)| {
                let rva = va_lo.checked_sub(pe.image_base)? as u32;
                let len = va_hi.saturating_sub(va_lo) as usize;
                let bytes = pe.read_bytes_rva(rva, len)?;
                Some(aot_x86_ir::jump_table::RodataSlice { va: va_lo, bytes })
            })
            .collect();
        let v2_tso_cfg = aot_x86_ir::passes::tso_relax::TsoConfig {
            has_volatile_metadata: pe.has_volatile_metadata || cli.relax_tso,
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
            relaxed_tso: false,
            store_release_non_loop_scalars: false,
            vector_relaxed: false,
            disable_loop_unroll: false,
            max_layer: cli.tso_layer,
        };
        let v2_emit_opts = aot_llvm_v2::EmitOptions {
            triple: "arm64ec-pc-windows-msvc".to_string(),
            cpu: "generic".to_string(),
            features: cli.target_features.to_string(),
            opt_level: cli.opt_level.clamp(0, 3) as u8,
            flush_state_on_deopt: false,
            eh_spec: None,
            external_v2_fast_abi: false,
            allow_cross_page_v2_inlining: false,
            ..Default::default()
        };
        let mut v2_fns: Vec<(u32, u64, String, aot_x86_ir::X86Function)> = Vec::new();
        for &f in &funcs {
            if f.spans.len() > 1 {
                continue;
            }
            let root_rva = f.root_rva;
            let primary_span = f
                .spans
                .iter()
                .find(|&&(b, _)| b == root_rva)
                .copied()
                .unwrap_or(f.spans[0]);
            let guest_size = primary_span.1.saturating_sub(primary_span.0);
            let Some(bytes) = pe.read_bytes_rva(primary_span.0, guest_size as usize) else {
                continue;
            };
            let guest_va = pe.image_base + root_rva as u64;
            let sym = format!("c86_aot_fn_{root_rva:08x}");
            if let Ok(mut x86_fn) = aot_x86_ir::lift::lift_function_with_rodata(
                &sym,
                guest_va,
                bytes,
                &v2_lift_cfg,
                &v2_rodata_slices,
            ) {
                aot_x86_ir::passes::run_default_pipeline(&mut x86_fn, &v2_tso_cfg);
                if aot_x86_ir::verify::verify_function(&x86_fn).is_ok() {
                    v2_fns.push((root_rva, guest_va, sym, x86_fn));
                }
            }
        }
        let fn_refs: Vec<(u64, &str, &aot_x86_ir::X86Function)> = v2_fns
            .iter()
            .map(|(_, va, sym, f)| (*va, sym.as_str(), f))
            .collect();
        let mut v2_fast_map = aot_llvm_v2::build_v2_fast_callees(&fn_refs);
        let mut failed_vas: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
        for (_root_rva, guest_va, sym, x86_fn) in &v2_fns {
            match aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                x86_fn,
                sym,
                &v2_emit_opts,
                true,
                &v2_fast_map,
            ) {
                Ok((ir_text, intrs, _needs_deopt)) => {
                    v2_intrinsics.extend(intrs);
                    v2_lifted_ir.insert(*guest_va, ir_text);
                }
                Err(_) => {
                    failed_vas.insert(*guest_va);
                }
            }
        }
        // Unknown #127 Part 3: If any function that failed emission was in v2_fast_map,
        // prune it and re-emit so no caller references an undefined `_v2fast` symbol.
        if failed_vas.iter().any(|va| v2_fast_map.contains_key(va)) {
            for va in &failed_vas {
                v2_fast_map.remove(va);
            }
            v2_intrinsics.clear();
            v2_lifted_ir.clear();
            for (_root_rva, guest_va, sym, x86_fn) in &v2_fns {
                if failed_vas.contains(guest_va) {
                    continue;
                }
                if let Ok((ir_text, intrs, _needs_deopt)) =
                    aot_llvm_v2::emit_guest_context_function_ir_with_callees(
                        x86_fn,
                        sym,
                        &v2_emit_opts,
                        true,
                        &v2_fast_map,
                    )
                {
                    v2_intrinsics.extend(intrs);
                    v2_lifted_ir.insert(*guest_va, ir_text);
                }
            }
        }
        eprintln!(
            "aot-llvm-v2 (--tso-layer={}): lifted {}/{} functions natively",
            cli.tso_layer,
            v2_lifted_ir.len(),
            funcs.len()
        );
    }

    let mut llvm_ir = String::new();
    writeln!(llvm_ir, "target triple = \"arm64ec-pc-windows-msvc\"\n").unwrap();
    let mut matched: Vec<(u32, String, u32, usize, usize, bool)> = Vec::new(); // (rva, mangled, guest_bytes, x86_insns, jit_insns, no_dce)
    let mut jit_all_words: Vec<u32> = Vec::new();
    let mut jit_fullret_words: Vec<u32> = Vec::new();
    let mut jit_fail = 0usize;
    let mut llvm_fail = 0usize;
    let lift_fail = 0usize;

    for &f in &funcs {
        let root_rva = f.root_rva;
        let sym = format!("c86_aot_fn_{root_rva:08x}");
        let guest_va = pe.image_base + root_rva as u64;
        let Some(sb) = lifted_sbs.get(&guest_va) else {
            llvm_fail += 1;
            continue;
        };
        let primary_span = f
            .spans
            .iter()
            .find(|&&(b, _)| b == root_rva)
            .copied()
            .unwrap_or(f.spans[0]);
        let guest_size = primary_span.1.saturating_sub(primary_span.0);
        let self_fast = fast_specs.get(&guest_va).ok_or_else(|| {
            format!(
                "invariant violation: lifted function {guest_va:#x} ({sym}) missing from module fast_specs"
            )
        })?;
        let fast_callees_opt = if !fast_callees.is_empty() {
            Some(&fast_callees)
        } else {
            None
        };
        let fn_meta = lifted_metas.get(&guest_va).ok_or_else(|| {
            format!(
                "invariant violation: lifted function {guest_va:#x} ({sym}) missing from lifted_metas"
            )
        })?;
        let fn_ir = if cli.backend_v2 {
            match v2_lifted_ir.get(&guest_va) {
                Some(ir) => ir.clone(),
                None => {
                    llvm_fail += 1;
                    continue;
                }
            }
        } else {
            match translate_superblock_with_meta(
                &sym,
                sb,
                TranslateOptions {
                    has_volatile_metadata: vol_meta,
                    linkage: EmitLinkage::ExternalArm64ec,
                    omit_declarations: true,
                    noinline_thunk_call: cli.separate_thunks,
                    cold_thunks: false,
                    v2_rai_bare_ret: cli.v2_rai_bare_ret,
                    ..Default::default()
                },
                self_fast,
                fast_callees_opt,
                fn_meta,
            ) {
                Ok(ir) => ir,
                Err(_) => {
                    llvm_fail += 1;
                    continue;
                }
            }
        };

        let mut sb_jit = sb.clone();
        aarch64_ir::optimize(&mut sb_jit, true);
        let Ok(compiled) = compile_with(&sb_jit, &bindings, jit_cfg, &pool) else {
            jit_fail += 1;
            continue;
        };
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
        let slice = &parts.words[start_w..end_w];
        let jit_insns = slice.len();
        if cli.bloat_breakdown {
            jit_all_words.extend_from_slice(slice);
            let no_dce = self_fast.has_normal_return && !has_unresolved_call_truncation(sb, &fast_callees);
            if no_dce {
                jit_fullret_words.extend_from_slice(slice);
            }
        }

        llvm_ir.push_str(&fn_ir);
        llvm_ir.push('\n');
        let no_dce_flag = self_fast.has_normal_return && !has_unresolved_call_truncation(sb, &fast_callees);
        matched.push((root_rva, format!("#{sym}"), guest_size, fn_meta.x86_insns, jit_insns, no_dce_flag));
    }

    if matched.is_empty() {
        println!("BINARY {pe_path}: 0 matched functions");
        return Ok(None);
    }

    let initial_ir_bytes = llvm_ir.len();
    let initial_ir_lines = llvm_ir.lines().count();
    println!(
        "  INITIAL_LLVM_IR [{}]: {} bytes ({} lines, {:.1} B/fn across {} funcs)",
        if cli.backend_v2 { "v2" } else { "v1" },
        initial_ir_bytes,
        initial_ir_lines,
        initial_ir_bytes as f64 / matched.len().max(1) as f64,
        matched.len()
    );
    if cli.backend_v2 {
        for intr in &v2_intrinsics {
            writeln!(llvm_ir, "{intr}").unwrap();
        }
        if llvm_ir.contains("@__c86_deopt_exit") && !v2_intrinsics.iter().any(|d| d.contains("@__c86_deopt_exit")) {
            writeln!(llvm_ir, "declare void @__c86_deopt_exit(i64)").unwrap();
        }
        if llvm_ir.contains("@__c86_ext_call") && !v2_intrinsics.iter().any(|d| d.contains("@__c86_ext_call")) {
            writeln!(llvm_ir, "declare void @__c86_ext_call(i64, ptr)").unwrap();
        }
        writeln!(llvm_ir, "!99 = !{{}}").unwrap();
    } else {
        emit_llvm_declarations(&mut llvm_ir);
    }
    aot_llvm_sys::init_aarch64();
    let obj_out = aot_llvm_sys::compile_ir_ex(
        &llvm_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        cli.target_features,
        cli.opt_level,
        vol_meta,
        true,
    )
    .map_err(|e| format!("LLVM compile failed for {pe_path}: {e}"))?;
    let bname = std::path::Path::new(pe_path)
        .file_name()
        .unwrap()
        .to_string_lossy();
    let tmp_obj = std::env::temp_dir().join(format!("aot_size_cmp_{}_{bname}.obj", std::process::id())).to_string_lossy().into_owned();
    std::fs::write(&tmp_obj, &obj_out.object_bytes).map_err(|e| format!("write {tmp_obj}: {e}"))?;
    let llvm_exact = count_pure_llvm_insns_exact(&tmp_obj)?;
    let _ = std::fs::remove_file(&tmp_obj);

    let mut rows: Vec<FnRow> = Vec::new();
    let mut tot_guest_bytes: u64 = 0;
    let mut tot_x86: usize = 0;
    let mut tot_jit: usize = 0;
    let mut tot_unthunked: usize = 0;
    let mut tot_thunk: usize = 0;
    let mut tot_struct = StructuralBreakdown::default();

    let mut full_guest_bytes: u64 = 0;
    let mut full_x86: usize = 0;
    let mut full_jit: usize = 0;
    let mut full_unthunked: usize = 0;
    let mut full_thunk: usize = 0;
    let mut full_count: usize = 0;
    let mut full_struct = StructuralBreakdown::default();

    let mut bd_llvm_unthunked_all = InsnBreakdown::default();
    let mut bd_llvm_unthunked_full = InsnBreakdown::default();
    let mut bd_llvm_thunks_all = InsnBreakdown::default();

    for (rva, mangled, gbytes, x86_insns, jit_insns, has_ret) in matched {
        let fast_sym = format!("{mangled}_fast");
        let empty_sd = SymbolDisasm::default();
        let thunk_sd = llvm_exact.get(&mangled).unwrap_or(&empty_sd); // INTENTIONAL: thunk absent if only _fast emitted
        let fast_sd = llvm_exact.get(&fast_sym).unwrap_or(&empty_sd); // INTENTIONAL: _fast absent if inlined into outer symbol
        let thunk_bd = thunk_sd.bd;
        let fast_bd = fast_sd.bd;
        if thunk_bd.total == 0 && fast_bd.total == 0 {
            continue;
        }
        // When separate_thunks is false, single-caller _fast is inlined into thunk_sym.
        let (unthunked_insns, thunk_insns, fn_struct) = if cli.separate_thunks {
            let mut s = classify_function_structural(&fast_sd.insns, false);
            s.add_assign(&classify_function_structural(&thunk_sd.insns, true));
            (fast_bd.total, thunk_bd.total, s)
        } else if fast_bd.total > 0 {
            let mut s = classify_function_structural(&fast_sd.insns, false);
            s.add_assign(&classify_function_structural(&thunk_sd.insns, true));
            (fast_bd.total, thunk_bd.total, s)
        } else {
            let s = classify_function_structural(&thunk_sd.insns, false);
            (thunk_bd.total, 0, s)
        };
        assert_eq!(
            fn_struct.total(),
            unthunked_insns + thunk_insns,
            "invariant violation: structural total {} != combined {} for fn {rva:#x}",
            fn_struct.total(),
            unthunked_insns + thunk_insns
        );

        tot_guest_bytes += gbytes as u64;
        tot_x86 += x86_insns;
        tot_jit += jit_insns;
        tot_unthunked += unthunked_insns;
        tot_thunk += thunk_insns;
        tot_struct.add_assign(&fn_struct);

        if has_ret {
            full_count += 1;
            full_guest_bytes += gbytes as u64;
            full_x86 += x86_insns;
            full_jit += jit_insns;
            full_unthunked += unthunked_insns;
            full_thunk += thunk_insns;
            full_struct.add_assign(&fn_struct);
        }

        if cli.bloat_breakdown {
            if cli.separate_thunks {
                bd_llvm_unthunked_all.add_assign(&fast_bd);
                bd_llvm_thunks_all.add_assign(&thunk_bd);
                if has_ret {
                    bd_llvm_unthunked_full.add_assign(&fast_bd);
                }
            } else {
                bd_llvm_unthunked_all.add_assign(&fast_bd);
                bd_llvm_unthunked_all.add_assign(&thunk_bd);
            }
        }

        rows.push(FnRow {
            rva,
            guest_bytes: gbytes,
            x86_insns,
            jit_insns,
            unthunked_insns,
            thunk_insns,
            structural: fn_struct,
            has_normal_return: has_ret,
        });
    }

    let opt_str = match cli.opt_level {
        1 => "O1",
        2 => "O2",
        3 => "O3",
        4 => "Os",
        5 => "Oz",
        _ => "O0",
    };

    println!(
        "\n=== {bname} (pe_funcs={total_pe_funcs}, sampled={}, matched={}, full_ret={full_count}, fast_abi={}, opt={opt_str}, vol_meta={vol_meta}, sep_thunks={}) ===",
        funcs.len(),
        rows.len(),
        fast_callees.len(),
        cli.separate_thunks,
    );
    let mut med_ratios: Vec<f64> = rows
        .iter()
        .filter(|r| r.jit_insns > 0)
        .map(|r| r.unthunked_insns as f64 / r.jit_insns as f64)
        .collect();
    med_ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_unthunked = if med_ratios.is_empty() { 0.0 } else { med_ratios[med_ratios.len() / 2] };

    println!(
        "AGGREGATE (ALL {}): x86={}B | JIT={} | Unthunked={} ({:.3}x, med={:.3}x) | Thunks={} ({:.3}x) | Combined={} ({:.3}x)",
        rows.len(),
        tot_guest_bytes,
        tot_jit,
        tot_unthunked,
        tot_unthunked as f64 / tot_jit.max(1) as f64,
        med_unthunked,
        tot_thunk,
        tot_thunk as f64 / tot_jit.max(1) as f64,
        tot_unthunked + tot_thunk,
        (tot_unthunked + tot_thunk) as f64 / tot_jit.max(1) as f64,
    );
    print_pareto("ALL", tot_jit, tot_unthunked, tot_thunk);
    println!("{}", tot_struct.summary_line("STRUCT (ALL)", tot_x86));
    if full_count > 0 && full_count < rows.len() {
        print_pareto("100%-REACHABLE / NO-DCE (exact apples-to-apples)", full_jit, full_unthunked, full_thunk);
        println!("{}", full_struct.summary_line("STRUCT (full)", full_x86));
    }

    if cli.bloat_breakdown {
        let bd_jit_all = classify_jit_words_batch(&jit_all_words, &format!("{bname}_all"))?;
        println!("BLOAT BREAKDOWN (ALL MATCHED FUNCTIONS):");
        println!("{}", bd_jit_all.summary_line("AOT-JIT"));
        println!("{}", bd_llvm_unthunked_all.summary_line("LLVM Unthunked"));
        if cli.separate_thunks {
            println!("{}", bd_llvm_thunks_all.summary_line("LLVM Thunks"));
        }
        if full_count > 0 && full_count < rows.len() {
            let bd_jit_full = classify_jit_words_batch(&jit_fullret_words, &format!("{bname}_full"))?;
            println!("BLOAT BREAKDOWN (100%-REACHABLE / NO-DCE FUNCTIONS ONLY — exact apples-to-apples):");
            println!("{}", bd_jit_full.summary_line("AOT-JIT (full)"));
            println!("{}", bd_llvm_unthunked_full.summary_line("LLVM Unth (full)"));
        }
    }

    if cli.detail {
        for r in &rows {
            println!(
                "  fn 0x{:08x} (x86={:4}B/{:4}i, ret={}): JIT={:5} | Unth={:5} ({:.3}x) | Thunk={:3} | Tot={:5} | R_x86_hot={:.2}x",
                r.rva,
                r.guest_bytes,
                r.x86_insns,
                if r.has_normal_return { "Y" } else { "N" },
                r.jit_insns,
                r.unthunked_insns,
                r.unthunked_insns as f64 / r.jit_insns.max(1) as f64,
                r.thunk_insns,
                r.unthunked_insns + r.thunk_insns,
                r.structural.r_x86_hot(r.x86_insns),
            );
        }
    } else {
        let mut by_size: Vec<&FnRow> = rows.iter().collect();
        by_size.sort_by(|a, b| b.jit_insns.cmp(&a.jit_insns));
        for r in by_size.into_iter().take(5) {
            println!(
                "  [top] fn 0x{:08x} (x86={:4}B, ret={}): JIT={:5} | Unth={:5} ({:.3}x) | Thunk={:3} | Tot={:5}",
                r.rva,
                r.guest_bytes,
                if r.has_normal_return { "Y" } else { "N" },
                r.jit_insns,
                r.unthunked_insns,
                r.unthunked_insns as f64 / r.jit_insns.max(1) as f64,
                r.thunk_insns,
                r.unthunked_insns + r.thunk_insns,
            );
        }
    }

    if lift_fail > 0 || llvm_fail > 0 || jit_fail > 0 {
        eprintln!(
            "  [stats] {bname}: lift_fail={lift_fail}, llvm_fail={llvm_fail}, jit_fail={jit_fail}"
        );
    }
    let all_agg = AggregateMetrics {
        x86_insns: tot_x86,
        guest_bytes: tot_guest_bytes,
        jit_insns: tot_jit,
        unthunked_insns: tot_unthunked,
        thunk_insns: tot_thunk,
        combined_insns: tot_unthunked + tot_thunk,
        structural: tot_struct,
    };
    let full_agg = AggregateMetrics {
        x86_insns: full_x86,
        guest_bytes: full_guest_bytes,
        jit_insns: full_jit,
        unthunked_insns: full_unthunked,
        thunk_insns: full_thunk,
        combined_insns: full_unthunked + full_thunk,
        structural: full_struct,
    };
    Ok(Some(BinaryBaselineMetrics {
        binary: bname.into_owned(),
        opt_level: opt_str.to_string(),
        target_features: cli.target_features.to_string(),
        separate_thunks: cli.separate_thunks,
        max_funcs: cli.max_funcs,
        pe_funcs: total_pe_funcs,
        sampled_funcs: funcs.len(),
        matched_funcs: rows.len(),
        full_ret_funcs: full_count,
        all: all_agg,
        full_ret: full_agg,
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: aot_size_compare [--detail] [--separate-thunks] [--bloat-breakdown] [--relax-tso] [--rcpc|--rcpc2] [--opt 2] [--max-funcs N] [--emit-json <path>] [--baseline-json <path>] <pe1.exe> ..."
        );
        std::process::exit(1);
    }
    let mut cli = CliOpts {
        detail: false,
        separate_thunks: false,
        bloat_breakdown: false,
        relax_tso: false,
        v2_rai_bare_ret: false,
        backend_v2: false,
        tso_layer: 4,
        target_features: "",
        opt_level: 2,
        max_funcs: None,
    };
    let mut emit_json: Option<String> = None;
    let mut baseline_json: Option<String> = None;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(p) = arg.strip_prefix("--emit-json=") {
            emit_json = Some(p.to_string());
        } else if let Some(p) = arg.strip_prefix("--baseline-json=") {
            baseline_json = Some(p.to_string());
        } else if let Some(v) = arg.strip_prefix("--max-funcs=") {
            cli.max_funcs = Some(v.parse::<usize>().unwrap_or_else(|e| {
                eprintln!("Invalid --max-funcs value '{v}': {e}");
                std::process::exit(1);
            }));
        } else {
            match arg {
                "--detail" => cli.detail = true,
                "--separate-thunks" => cli.separate_thunks = true,
                "--bloat-breakdown" => cli.bloat_breakdown = true,
                "--relax-tso" => cli.relax_tso = true,
                "--v2-rai-bare-ret" => cli.v2_rai_bare_ret = true,
                "--backend=v2" => cli.backend_v2 = true,
                "--backend=v1" => cli.backend_v2 = false,
                s if s.starts_with("--tso-layer=") => {
                    cli.tso_layer = s["--tso-layer=".len()..].parse::<u8>().unwrap_or(4).clamp(1, 5);
                }
                "--rcpc" => cli.target_features = "+rcpc",
                "--rcpc2" => cli.target_features = "+rcpc-immo",
                "--opt" => {
                    i += 1;
                    cli.opt_level = match args.get(i).map(|s| s.as_str()) {
                        Some("0") => 0,
                        Some("1") => 1,
                        Some("2") => 2,
                        Some("3") => 3,
                        Some("s") | Some("Os") => 4,
                        Some("z") | Some("Oz") => 5,
                        other => {
                            eprintln!("Unknown --opt value: {other:?}");
                            std::process::exit(1);
                        }
                    };
                }
                "--max-funcs" => {
                    i += 1;
                    let raw = args.get(i).unwrap_or_else(|| {
                        eprintln!("Missing value after --max-funcs");
                        std::process::exit(1);
                    });
                    cli.max_funcs = Some(raw.parse::<usize>().unwrap_or_else(|e| {
                        eprintln!("Invalid --max-funcs value '{raw}': {e}");
                        std::process::exit(1);
                    }));
                }
                "--emit-json" => {
                    i += 1;
                    let raw = args.get(i).unwrap_or_else(|| {
                        eprintln!("Missing path after --emit-json");
                        std::process::exit(1);
                    });
                    emit_json = Some(raw.clone());
                }
                "--baseline-json" => {
                    i += 1;
                    let raw = args.get(i).unwrap_or_else(|| {
                        eprintln!("Missing path after --baseline-json");
                        std::process::exit(1);
                    });
                    baseline_json = Some(raw.clone());
                }
                other => files.push(other.to_string()),
            }
        }
        i += 1;
    }

    let mut report = BaselineReport {
        schema_version: 1,
        opt_policy: format!(
            "-{}",
            match cli.opt_level {
                1 => "O1",
                2 => "O2",
                3 => "O3",
                4 => "Os",
                5 => "Oz",
                _ => "O0",
            }
        ),
        binaries: Vec::new(),
    };

    for f in files {
        match analyze_binary(&f, cli) {
            Ok(Some(m)) => report.binaries.push(m),
            Ok(None) => {}
            Err(e) => {
                eprintln!("ERROR on {f}: {e}");
                std::process::exit(1);
            }
        }
    }

    if let Some(out_path) = emit_json {
        if let Some(parent) = std::path::Path::new(&out_path).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    eprintln!("ERROR creating directory for {out_path}: {e}");
                    std::process::exit(1);
                }
            }
        }
        if let Err(e) = std::fs::write(&out_path, report.to_json_pretty()) {
            eprintln!("ERROR writing baseline JSON {out_path}: {e}");
            std::process::exit(1);
        }
        eprintln!("Wrote R_x86 baseline JSON to {out_path}");
    }

    if let Some(base_path) = baseline_json {
        let txt = std::fs::read_to_string(&base_path).unwrap_or_else(|e| {
            eprintln!("ERROR reading baseline JSON {base_path}: {e}");
            std::process::exit(1);
        });
        let base = BaselineReport::from_json_str(&txt).unwrap_or_else(|e| {
            eprintln!("ERROR parsing baseline JSON {base_path}: {e}");
            std::process::exit(1);
        });
        print!("{}", base.format_diff(&report));
    }
}
