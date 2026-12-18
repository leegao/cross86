//! Fast non-LLVM AOT-JIT emitter using `aarch64-codegen` under ARM64EC-safe registers.
//!
//! Emits ARM64EC assembly (`.long` machine words) targeting `MiniGuestState* %x0`
//! with ZERO forbidden ARM64EC registers (`x13, x14, x23, x24, x28, v16..v31`).

use std::fmt::Write as _;

use aarch64_asm::enc;
use aarch64_codegen::{
    Aarch64Features, BufferPool, CompileConfig, CompiledExitTarget, Gpr, GprClass, NativeFlags,
    RegisterBank, RegisterSet, StateBinding, StateBindings, StateOffset, VectorClass,
    VectorRegister, compile_with,
};
use aarch64_ir::{StateSlot, SuperBlock, Type};

const STATE_BASE_REG: u8 = 19; // x19 (callee-saved, saved by __cross86_jit_to_aot_thunk)
const PF_REG: u8 = 11; // x11 (ARM64EC-safe)
const AF_REG: u8 = 12; // x12 (ARM64EC-safe)
const RESULT_REG: u8 = 0; // x0

// MiniGuestState byte offsets (must match frontends/frontend-arm64ec/src/aot_loader.rs).
const OFF_NZCV: u32 = 0x80;
const OFF_GS_BASE: u32 = 0x88;
const OFF_PF: u32 = 0x90;
const OFF_AF: u32 = 0x98;
const OFF_NEXT_RIP: u32 = 0xa0;
const OFF_IMAGE_SLIDE: u32 = 0xa8;
const OFF_DF_STEP: u32 = 0xb0;
const OFF_XMM_BASE: u32 = 0xc0;

// ARM64EC-safe GPRs:
//   scratch:      x0..x10, x15  (excludes x11/x12=PF/AF, x13/x14=forbidden, x16..x18=platform)
//   callee-saved: x20..x22, x25..x27 (excludes x19=state_base, x23/x24/x28=forbidden, x29/x30=fp/lr)
const SCRATCH_GPRS_MASK: u32 =
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)
        | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 15);
const ALLOCATABLE_GPRS_MASK: u32 =
    SCRATCH_GPRS_MASK | (1 << 20) | (1 << 21) | (1 << 22) | (1 << 25) | (1 << 26) | (1 << 27);

// ARM64EC-safe Vectors: v0..v15 only (v16..v31 are forbidden on ARM64EC).
const ALLOCATABLE_VECTORS_MASK: u32 = 0x0000_ffff;
const SCRATCH_VECTORS_MASK: u32 = 0x0000_000f;

const PROLOGUE_SLOTS: usize = 6;

struct MiniGuestStateBindings {
    flags: NativeFlags,
    fixed_gprs: RegisterSet<GprClass>,
    fixed_vectors: RegisterSet<VectorClass>,
}

impl StateBindings for MiniGuestStateBindings {
    fn fixed_gprs(&self) -> RegisterSet<GprClass> {
        self.fixed_gprs
    }

    fn fixed_vectors(&self) -> RegisterSet<VectorClass> {
        self.fixed_vectors
    }

    fn flags(&self) -> NativeFlags {
        self.flags
    }

    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>> {
        if let StateSlot::Gpr(idx) = slot {
            if idx < 16 && ty.is_integer() {
                return Some(StateBinding::Memory(StateOffset::new(u32::from(idx) * 8)));
            }
            return None;
        }
        let off = match slot {
            StateSlot::GsBase => OFF_GS_BASE,
            StateSlot::DirectionStep => OFF_DF_STEP,
            StateSlot::InstructionPointer => OFF_NEXT_RIP,
            _ => return None,
        };
        Some(StateBinding::Memory(StateOffset::new(off)))
    }

    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>> {
        if let StateSlot::Vector(idx) = slot {
            if idx < 16 && ty == Type::V128 {
                return Some(StateBinding::Memory(StateOffset::new(
                    OFF_XMM_BASE + u32::from(idx) * 16,
                )));
            }
        }
        None
    }
}

fn prologue_word_count(_spill_bytes: u32) -> Option<usize> {
    Some(PROLOGUE_SLOTS)
}

fn make_aot_jit_config(has_volatile_metadata: bool) -> Result<(CompileConfig, NativeFlags), String> {
    let gpr_alloc = RegisterSet::from_bits(ALLOCATABLE_GPRS_MASK)
        .ok_or_else(|| "invalid GPR alloc mask".to_string())?;
    let gpr_scratch = RegisterSet::from_bits(SCRATCH_GPRS_MASK)
        .ok_or_else(|| "invalid GPR scratch mask".to_string())?;
    let gprs = RegisterBank::new(gpr_alloc, gpr_scratch)
        .ok_or_else(|| "GPR bank error".to_string())?;

    let vec_alloc = RegisterSet::from_bits(ALLOCATABLE_VECTORS_MASK)
        .ok_or_else(|| "invalid vec alloc mask".to_string())?;
    let vec_scratch = RegisterSet::from_bits(SCRATCH_VECTORS_MASK)
        .ok_or_else(|| "invalid vec scratch mask".to_string())?;
    let vectors = RegisterBank::new(vec_alloc, vec_scratch)
        .ok_or_else(|| "Vector bank error".to_string())?;

    let result = Gpr::new(RESULT_REG).ok_or_else(|| "invalid result GPR".to_string())?;
    let state_base = Gpr::new(STATE_BASE_REG).ok_or_else(|| "invalid state_base GPR".to_string())?;
    let pf = Gpr::new(PF_REG).ok_or_else(|| "invalid PF GPR".to_string())?;
    let af = Gpr::new(AF_REG).ok_or_else(|| "invalid AF GPR".to_string())?;
    let flags = NativeFlags::new(pf, af).ok_or_else(|| "NativeFlags::new failed".to_string())?;

    let cfg = CompileConfig::new(gprs, vectors, result, state_base)
        .ok_or_else(|| "CompileConfig::new failed".to_string())?
        .with_features(Aarch64Features::LSE)
        .with_prologue_words(prologue_word_count)
        .with_eager_tso_fallbacks(!has_volatile_metadata);
    Ok((cfg, flags))
}

#[inline]
fn mov_x(rd: u8, rn: u8) -> u32 {
    enc::orr_shifted(1, u32::from(rd), 31, u32::from(rn), 0, 0)
}

fn push_mov_imm64(out: &mut Vec<u32>, rd: u8, val: u64) {
    let rd = u32::from(rd);
    let c0 = (val & 0xffff) as u32;
    let c1 = ((val >> 16) & 0xffff) as u32;
    let c2 = ((val >> 32) & 0xffff) as u32;
    let c3 = ((val >> 48) & 0xffff) as u32;
    out.push(enc::movz(1, rd, c0, 0));
    if c1 != 0 {
        out.push(enc::movk(1, rd, c1, 1));
    }
    if c2 != 0 {
        out.push(enc::movk(1, rd, c2, 2));
    }
    if c3 != 0 {
        out.push(enc::movk(1, rd, c3, 3));
    }
}

/// Compile one `SuperBlock` via `aarch64-codegen` into ARM64EC-safe assembly
/// implementing `void #<sym>(MiniGuestState* state /*x0*/)`.
pub fn compile_superblock_aot_jit(
    sym: &str,
    sb: &SuperBlock,
    pool: &BufferPool,
    has_volatile_metadata: bool,
) -> Result<String, String> {
    let mut sb_opt = sb.clone();
    aarch64_ir::optimize(&mut sb_opt, true);

    let (cfg, flags) = make_aot_jit_config(has_volatile_metadata)?;
    let fixed_gprs = RegisterSet::from_bits(0)
        .ok_or_else(|| "invalid empty GPR set".to_string())?;
    let fixed_vectors = RegisterSet::from_bits(0)
        .ok_or_else(|| "invalid empty vector set".to_string())?;
    let bindings = MiniGuestStateBindings {
        flags,
        fixed_gprs,
        fixed_vectors,
    };
    let compiled = compile_with(&sb_opt, &bindings, cfg, pool)
        .map_err(|e| format!("aot-jit compile_with failed: {e:?}"))?;

    let parts = compiled.into_parts();
    if !parts.faults.is_empty() {
        return Err("aot-jit: synchronous fault handlers unsupported".to_string());
    }
    let spill_bytes = (parts.spill_bytes + 15) & !15;
    if spill_bytes > 4080 {
        return Err(format!("aot-jit: spill_bytes={spill_bytes} exceeds 4080"));
    }

    let code_start = parts.code_word_offset;
    let body_rel = parts.body_word_offset;
    if body_rel < PROLOGUE_SLOTS {
        return Err(format!(
            "aot-jit: body_word_offset={body_rel} < PROLOGUE_SLOTS={PROLOGUE_SLOTS}"
        ));
    }

    // Copy emitted body + literal pool words into our own Vec<u32> starting at index 0.
    let mut words: Vec<u32> = parts.words[code_start..].to_vec();

    // 1. Write prologue into words[0..body_rel].
    let mut pro: Vec<u32> = Vec::with_capacity(body_rel);
    pro.push(mov_x(STATE_BASE_REG, 0));
    if spill_bytes > 0 {
        pro.push(enc::sub_imm(1, 31, 31, spill_bytes, 0));
    }
    pro.push(enc::ldr_uoff(1, 1, u32::from(STATE_BASE_REG), OFF_NZCV / 8));
    pro.push(enc::msr(enc::NZCV_SYSREG, 1));
    pro.push(enc::ldr_uoff(
        1,
        u32::from(PF_REG),
        u32::from(STATE_BASE_REG),
        OFF_PF / 8,
    ));
    pro.push(enc::ldr_uoff(
        1,
        u32::from(AF_REG),
        u32::from(STATE_BASE_REG),
        OFF_AF / 8,
    ));
    while pro.len() < body_rel {
        pro.push(enc::nop());
    }
    words[..body_rel].copy_from_slice(&pro);

    // 2. Append exit stubs and shared epilogue after the body/literal pool.
    let mut tail_words: Vec<u32> = Vec::with_capacity(parts.exits.len() * 8 + 16);
    let tail_base = words.len();

    let mut exit_patch_targets: Vec<(usize, usize)> = Vec::with_capacity(parts.exits.len());
    let mut epilogue_branches: Vec<usize> = Vec::with_capacity(parts.exits.len());

    for exit in &parts.exits {
        let patch_pos = body_rel + exit.word_offset() as usize;
        let stub_pos = tail_base + tail_words.len();
        exit_patch_targets.push((patch_pos, stub_pos));

        match exit.target() {
            CompiledExitTarget::Guest(rip) => {
                push_mov_imm64(&mut tail_words, RESULT_REG, rip);
                tail_words.push(enc::ldr_uoff(
                    1,
                    1,
                    u32::from(STATE_BASE_REG),
                    OFF_IMAGE_SLIDE / 8,
                ));
                tail_words.push(enc::add_shifted(
                    1,
                    u32::from(RESULT_REG),
                    u32::from(RESULT_REG),
                    1,
                    0,
                    0,
                ));
                let br_pos = tail_words.len();
                tail_words.push(enc::nop());
                epilogue_branches.push(br_pos);
            }
            CompiledExitTarget::Register(reg) => {
                if reg.index() != RESULT_REG {
                    tail_words.push(mov_x(RESULT_REG, reg.index()));
                }
                let br_pos = tail_words.len();
                tail_words.push(enc::nop());
                epilogue_branches.push(br_pos);
            }
            CompiledExitTarget::None => {
                return Err("aot-jit: CompiledExitTarget::None unsupported".to_string());
            }
        }
    }

    // Shared epilogue: store NZCV, PF, AF, next_rip (x0), restore sp, ret.
    let epilogue_pos = tail_words.len();
    tail_words.push(enc::mrs(1, enc::NZCV_SYSREG));
    tail_words.push(enc::str_uoff(
        1,
        1,
        u32::from(STATE_BASE_REG),
        OFF_NZCV / 8,
    ));
    tail_words.push(enc::str_uoff(
        1,
        u32::from(PF_REG),
        u32::from(STATE_BASE_REG),
        OFF_PF / 8,
    ));
    tail_words.push(enc::str_uoff(
        1,
        u32::from(AF_REG),
        u32::from(STATE_BASE_REG),
        OFF_AF / 8,
    ));
    tail_words.push(enc::str_uoff(
        1,
        u32::from(RESULT_REG),
        u32::from(STATE_BASE_REG),
        OFF_NEXT_RIP / 8,
    ));
    if spill_bytes > 0 {
        tail_words.push(enc::add_imm(1, 31, 31, spill_bytes, 0));
    }
    tail_words.push(enc::ret(30));

    // Patch branches from exit stubs to shared epilogue.
    for br_pos in epilogue_branches {
        let delta = i32::try_from(epilogue_pos as isize - br_pos as isize)
            .map_err(|_| "epilogue branch out of range".to_string())?;
        tail_words[br_pos] = enc::b(delta);
    }

    words.extend_from_slice(&tail_words);

    // Patch each exit's `ret` in body to branch to its exit stub.
    for (patch_pos, stub_pos) in exit_patch_targets {
        let delta = i32::try_from(stub_pos as isize - patch_pos as isize)
            .map_err(|_| "exit stub branch out of range".to_string())?;
        words[patch_pos] = enc::b(delta);
    }

    // Format as ARM64EC assembly.
    let mut asm = String::with_capacity(words.len() * 16 + 128);
    writeln!(asm, ".p2align 4").unwrap();
    writeln!(asm, ".globl \"#{sym}\"").unwrap();
    writeln!(asm, "\"#{sym}\":").unwrap();
    for w in &words {
        writeln!(asm, "  .long 0x{w:08x}").unwrap();
    }
    Ok(asm)
}
