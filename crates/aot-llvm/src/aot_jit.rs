//! ARM64EC-compliant AOT-JIT backend using `aarch64-codegen`.
//!
//! Compiles lifted `aarch64_ir::SuperBlock` functions directly to ARM64EC
//! assembly (`.S`) without going through LLVM, using **zero** forbidden
//! ARM64EC registers (`x13, x14, x18, x23, x24, x28, v16..v31`).
//!
//! # Calling Convention & State Contract (`MiniGuestState`)
//!
//! Every emitted function exports `"#<sym>"` with signature:
//! `void "#<sym>"(MiniGuestState *state /* x0 */)`
//!
//! Register assignments inside the compiled body:
//! - `x19`: `state_base` (`*mut MiniGuestState`, copied from `x0` in prologue)
//! - `x20`: `NativeFlags::pf` (`[x19, #0x90]`)
//! - `x21`: `NativeFlags::af` (`[x19, #0x98]`)
//! - `x26`: `image_slide` (`[x19, #0xa8]`, added to all guest VA constants & exits)
//! - `x0..x9, x22, x25, x27`: allocatable GPRs (13 legal ARM64EC GPRs)
//! - `x10, x11, x12, x15`: scratch GPRs (`result = x10`)
//! - `x16`: reserved for exit stub `next_rip` / `nzcv` writeback
//! - `v0..v11`: allocatable vectors, `v12..v15`: scratch vectors (zero `v16..v31`)
//! - Guest GPRs (`0..15`) and XMMs (`0..15`) are bound to `StateBinding::Memory`
//!   directly in `MiniGuestState` (no static JIT-SRA register pinning).

use std::fmt::Write as _;

use aarch64_codegen::{
    Aarch64Features, BufferPool, CompileConfig, CompiledExitTarget, Gpr, GprClass, NativeFlags,
    RegisterBank, RegisterSet, StateBinding, StateBindings, StateOffset, StringFaultSemantics,
    VectorClass, VectorRegister, compile_with,
};
use aarch64_ir::{StateSlot, SuperBlock, Type, VectorConstantKind};

// `MiniGuestState` byte offsets (must match `frontends/frontend-arm64ec/src/aot_loader.rs`).
const OFF_GPR_BASE: u32 = 0x00;
const OFF_NZCV: u32 = 0x80;
const OFF_GS_BASE: u32 = 0x88;
const OFF_PF: u32 = 0x90;
const OFF_AF: u32 = 0x98;
const OFF_NEXT_RIP: u32 = 0xa0;
const OFF_IMAGE_SLIDE: u32 = 0xa8;
const OFF_DF_STEP: u32 = 0xb0;
const OFF_XMM_BASE: u32 = 0xc0;

// Fixed host registers inside the AOT-JIT body (all legal ARM64EC callee-saved).
const REG_STATE_BASE: u8 = 19;
const REG_PF: u8 = 20;
const REG_AF: u8 = 21;
const REG_IMAGE_SLIDE: u8 = 26;
const REG_RESULT: u8 = 10;

// Legal ARM64EC allocatable & scratch register banks.
// Excludes forbidden ARM64EC regs (x13, x14, x23, x24, x28, v16..v31),
// TEB (x18), reserved IP0/IP1 (x16, x17), FP/LR (x29, x30), and fixed regs above.
const AOT_JIT_ALLOCATABLE_GPRS: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 22, 25, 27];
const AOT_JIT_SCRATCH_GPRS: [u8; 4] = [10, 11, 12, 15];

// Size of the callee-saved register save area in bytes (16-byte aligned).
// Saves: x19..x22 (32B), x25..x27+x29 (32B), x30 (16B padded), q8..q15 (128B) = 208B.
const CALLEE_SAVE_BYTES: u32 = 208;
// Maximum spill frame without emitting a Windows `__chkstk` probe.
const MAX_SPILL_BYTES: u32 = 3840;

// Canonical AArch64 `ret` instruction encoding emitted by `aarch64-codegen` at exits.
const AARCH64_RET_WORD: u32 = 0xd65f_03c0;

const fn register_mask(regs: &[u8]) -> u32 {
    let mut bits = 0u32;
    let mut i = 0;
    while i < regs.len() {
        bits |= 1u32 << regs[i];
        i += 1;
    }
    bits
}

/// `StateBindings` mapping all guest state directly to `MiniGuestState` memory slots
/// with zero forbidden ARM64EC registers.
struct AotJitBindings;

impl StateBindings for AotJitBindings {
    fn fixed_gprs(&self) -> RegisterSet<GprClass> {
        RegisterSet::EMPTY
    }

    fn fixed_vectors(&self) -> RegisterSet<VectorClass> {
        RegisterSet::EMPTY
    }

    fn flags(&self) -> NativeFlags {
        NativeFlags::new(Gpr::new(REG_PF).unwrap(), Gpr::new(REG_AF).unwrap()).unwrap()
    }

    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>> {
        match slot {
            StateSlot::Gpr(idx) if idx < 16 && ty.is_integer() => Some(StateBinding::Memory(
                StateOffset::new(OFF_GPR_BASE + u32::from(idx) * 8),
            )),
            StateSlot::GsBase => Some(StateBinding::Memory(StateOffset::new(OFF_GS_BASE))),
            StateSlot::DirectionStep => Some(StateBinding::Memory(StateOffset::new(OFF_DF_STEP))),
            // Fail loud for any slot not backed by `MiniGuestState` (e.g. DirectionFlag,
            // Mxcsr, FsBase, X87Control, segment selectors) so `cross86_aot` falls back
            // cleanly to JIT rather than reading/writing unbacked offsets.
            _ => None,
        }
    }

    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>> {
        match slot {
            StateSlot::Vector(idx) if idx < 16 && ty == Type::V128 => Some(StateBinding::Memory(
                StateOffset::new(OFF_XMM_BASE + u32::from(idx) * 16),
            )),
            _ => None,
        }
    }

    fn vector_constant(&self, _kind: VectorConstantKind) -> Option<StateOffset> {
        // `MiniGuestState` does not carry SIMD constant pool tables; fail loud to JIT.
        None
    }
}

fn make_aot_jit_config() -> CompileConfig {
    let gprs = RegisterBank::new(
        RegisterSet::from_bits(register_mask(&AOT_JIT_ALLOCATABLE_GPRS)).unwrap(),
        RegisterSet::from_bits(register_mask(&AOT_JIT_SCRATCH_GPRS)).unwrap(),
    )
    .expect("valid ARM64EC GPR bank");
    // v0..v11 allocatable (0x0fff), v12..v15 scratch (0xf000). Zero v16..v31.
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(0x0fff).unwrap(),
        RegisterSet::from_bits(0xf000).unwrap(),
    )
    .expect("valid ARM64EC vector bank");

    CompileConfig::new(
        gprs,
        vectors,
        Gpr::new(REG_RESULT).unwrap(),
        Gpr::new(REG_STATE_BASE).unwrap(),
    )
    .expect("valid AOT-JIT CompileConfig")
    .with_features(Aarch64Features::BASELINE)
    .with_guest_address_slots(true)
    .with_dynamic_unaligned_tso_patches(false)
    .with_string_fault_semantics(StringFaultSemantics::Windows)
}

fn emit_load_u64_asm(out: &mut String, reg: u8, val: u64) {
    let h0 = (val & 0xffff) as u16;
    let h1 = ((val >> 16) & 0xffff) as u16;
    let h2 = ((val >> 32) & 0xffff) as u16;
    let h3 = ((val >> 48) & 0xffff) as u16;
    writeln!(out, "  movz x{reg}, #{h0:#x}").unwrap();
    if h1 != 0 {
        writeln!(out, "  movk x{reg}, #{h1:#x}, lsl #16").unwrap();
    }
    if h2 != 0 {
        writeln!(out, "  movk x{reg}, #{h2:#x}, lsl #32").unwrap();
    }
    if h3 != 0 {
        writeln!(out, "  movk x{reg}, #{h3:#x}, lsl #48").unwrap();
    }
}

/// Compile one lifted `SuperBlock` into an ARM64EC-compliant assembly function
/// exporting `"#<sym>"` with signature `void "#<sym>"(MiniGuestState *x0)`.
pub fn compile_superblock_aot_jit(
    sym: &str,
    sb: &SuperBlock,
    pool: &BufferPool,
    has_volatile_metadata: bool,
) -> Result<String, String> {
    let _ = has_volatile_metadata;
    let mut sb_owned = sb.clone();
    aarch64_ir::optimize(&mut sb_owned, true);

    let cfg = make_aot_jit_config();
    let compiled = compile_with(&sb_owned, &AotJitBindings, cfg, pool)
        .map_err(|e| format!("aot-jit compile_with failed: {e:?}"))?;
    let parts = compiled.into_parts();

    if !parts.atomic_slow_paths.is_empty() {
        return Err(format!(
            "aot-jit unsupported atomic_slow_paths ({})",
            parts.atomic_slow_paths.len()
        ));
    }
    if !parts.tso_patches.is_empty() {
        return Err(format!(
            "aot-jit unexpected dynamic tso_patches ({})",
            parts.tso_patches.len()
        ));
    }
    let non_mem_faults = parts
        .faults
        .iter()
        .filter(|f| !matches!(f.kind(), aarch64_codegen::CompiledFaultKind::Memory(_)))
        .count();
    if non_mem_faults > 0 {
        return Err(format!(
            "aot-jit unsupported trap/fault sites ({non_mem_faults})"
        ));
    }

    let spill_aligned = (parts.spill_bytes + 15) & !15;
    if spill_aligned > MAX_SPILL_BYTES {
        return Err(format!(
            "aot-jit spill frame {spill_aligned}B exceeds {MAX_SPILL_BYTES}B non-probed limit"
        ));
    }

    let body_start = parts.code_word_offset + parts.body_word_offset;
    let body_words = &parts.words[body_start..];
    if body_words.is_empty() {
        return Err("aot-jit emitted empty body".to_string());
    }

    // Map word index -> replacement assembly lines (preserving exact 4-byte word count!).
    // Every entry in `word_patches` replaces `span_words` machine words starting at `word_idx`
    // with assembly emitting the EXACT same number of 4-byte instructions so all internal
    // PC-relative branches and literal-pool loads remain bit-exact.
    #[derive(Clone)]
    enum WordPatch {
        ExitBranch { exit_idx: usize },
        GuestAddrInline4 { reg: u8, addr: u64 },
        GuestAddrTramp4 { ga_idx: usize },
    }

    let mut patches: Vec<(usize, usize, WordPatch)> = Vec::new();
    let mut ool_guest_addrs: Vec<(usize, u8, u64, usize)> = Vec::new();

    for (exit_idx, exit) in parts.exits.iter().enumerate() {
        if !matches!(
            exit.reason(),
            aarch64_ir::ExitReason::Direct
                | aarch64_ir::ExitReason::Indirect
                | aarch64_ir::ExitReason::Call
                | aarch64_ir::ExitReason::Return
        ) {
            return Err(format!(
                "aot-jit unsupported trap/fault exit reason ({:?})",
                exit.reason()
            ));
        }
        let off = exit.word_offset() as usize;
        if off >= body_words.len() {
            return Err(format!(
                "aot-jit exit {exit_idx} word_offset {off} out of bounds (len={})",
                body_words.len()
            ));
        }
        if body_words[off] != AARCH64_RET_WORD {
            return Err(format!(
                "aot-jit exit {exit_idx} at word {off} expected ret ({AARCH64_RET_WORD:#010x}), found {:#010x}",
                body_words[off]
            ));
        }
        patches.push((off, 1, WordPatch::ExitBranch { exit_idx }));
    }

    for (ga_idx, slot) in parts.guest_address_slots.iter().enumerate() {
        let off = slot.word_offset as usize;
        if off + 4 > body_words.len() {
            return Err(format!(
                "aot-jit guest_address_slot {ga_idx} at word {off} out of bounds (len={})",
                body_words.len()
            ));
        }
        if (slot.guest_address >> 48) == 0 {
            patches.push((
                off,
                4,
                WordPatch::GuestAddrInline4 {
                    reg: slot.register,
                    addr: slot.guest_address,
                },
            ));
        } else {
            ool_guest_addrs.push((ga_idx, slot.register, slot.guest_address, off + 4));
            patches.push((off, 4, WordPatch::GuestAddrTramp4 { ga_idx }));
        }
    }

    patches.sort_by_key(|(off, _, _)| *off);
    for pair in patches.windows(2) {
        if pair[0].0 + pair[0].1 > pair[1].0 {
            return Err(format!(
                "aot-jit overlapping patches at words {}..{} and {}",
                pair[0].0,
                pair[0].0 + pair[0].1,
                pair[1].0
            ));
        }
    }

    let mut asm = String::with_capacity(body_words.len() * 18 + 1024);
    let mangled = format!("#{sym}");

    writeln!(asm, ".p2align 4").unwrap();
    writeln!(asm, ".globl \"{mangled}\"").unwrap();
    writeln!(asm, ".seh_proc \"{mangled}\"").unwrap();
    writeln!(asm, "\"{mangled}\":").unwrap();

    // Prologue: save ARM64EC callee-saved GPRs + Q8..Q15 + allocate spill frame.
    // Note: spill area sits at [sp, #0 .. #spill_aligned), callee-saved area above it.
    writeln!(asm, "  stp x19, x20, [sp, #-{CALLEE_SAVE_BYTES}]!").unwrap();
    writeln!(asm, "  .seh_save_regp_x x19, {CALLEE_SAVE_BYTES}").unwrap();
    writeln!(asm, "  stp x21, x22, [sp, #16]").unwrap();
    writeln!(asm, "  .seh_save_regp x21, 16").unwrap();
    writeln!(asm, "  stp x25, x26, [sp, #32]").unwrap();
    writeln!(asm, "  .seh_save_regp x25, 32").unwrap();
    writeln!(asm, "  stp x27, x29, [sp, #48]").unwrap();
    writeln!(asm, "  .seh_save_regp x27, 48").unwrap();
    writeln!(asm, "  str x30, [sp, #64]").unwrap();
    writeln!(asm, "  .seh_save_reg x30, 64").unwrap();
    writeln!(asm, "  stp q8, q9, [sp, #80]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q8, 80").unwrap();
    writeln!(asm, "  stp q10, q11, [sp, #112]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q10, 112").unwrap();
    writeln!(asm, "  stp q12, q13, [sp, #144]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q12, 144").unwrap();
    writeln!(asm, "  stp q14, q15, [sp, #176]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q14, 176").unwrap();
    if spill_aligned > 0 {
        writeln!(asm, "  sub sp, sp, #{spill_aligned}").unwrap();
        writeln!(asm, "  .seh_stackalloc {spill_aligned}").unwrap();
    }
    writeln!(asm, "  .seh_endprologue").unwrap();

    // Load fixed state base, image_slide, and incoming guest flags.
    writeln!(asm, "  mov x{REG_STATE_BASE}, x0").unwrap();
    writeln!(asm, "  ldr x{REG_IMAGE_SLIDE}, [x{REG_STATE_BASE}, #{OFF_IMAGE_SLIDE}]").unwrap();
    writeln!(asm, "  ldr x16, [x{REG_STATE_BASE}, #{OFF_NZCV}]").unwrap();
    writeln!(asm, "  msr nzcv, x16").unwrap();
    writeln!(asm, "  ldr x{REG_PF}, [x{REG_STATE_BASE}, #{OFF_PF}]").unwrap();
    writeln!(asm, "  ldr x{REG_AF}, [x{REG_STATE_BASE}, #{OFF_AF}]").unwrap();

    // Emit body words with exact 1-to-1 word-offset preservation.
    // Mark literal-pool data region (if present) with `__c86_litpool_<sym>` so COFF
    // disassembly gates (`check_arm64ec_regs.py`) do not mis-disassemble constants as code.
    let litpool_start = parts
        .literal_pool_offset
        .map(|w| w as usize)
        .filter(|&w| w < body_words.len());
    let mut patch_cursor = 0usize;
    let mut i = 0usize;
    while i < body_words.len() {
        if litpool_start == Some(i) {
            writeln!(asm, "__c86_litpool_{sym}:").unwrap();
        }
        // Emit return label if any out-of-line 64-bit guest_address stub returns here.
        for &(ga_idx, _, _, ret_word) in &ool_guest_addrs {
            if ret_word == i {
                writeln!(asm, ".L{sym}_ga_ret_{ga_idx}:").unwrap();
            }
        }
        if patch_cursor < patches.len() && patches[patch_cursor].0 == i {
            let (_, span, ref kind) = patches[patch_cursor];
            match *kind {
                WordPatch::ExitBranch { exit_idx } => {
                    writeln!(asm, "  b .L{sym}_exit_{exit_idx}").unwrap();
                }
                WordPatch::GuestAddrInline4 { reg, addr } => {
                    let h0 = (addr & 0xffff) as u16;
                    let h1 = ((addr >> 16) & 0xffff) as u16;
                    let h2 = ((addr >> 32) & 0xffff) as u16;
                    writeln!(asm, "  movz x{reg}, #{h0:#x}").unwrap();
                    writeln!(asm, "  movk x{reg}, #{h1:#x}, lsl #16").unwrap();
                    writeln!(asm, "  movk x{reg}, #{h2:#x}, lsl #32").unwrap();
                    writeln!(asm, "  add x{reg}, x{reg}, x{REG_IMAGE_SLIDE}").unwrap();
                }
                WordPatch::GuestAddrTramp4 { ga_idx } => {
                    writeln!(asm, "  b .L{sym}_ga_{ga_idx}").unwrap();
                    writeln!(asm, "  nop").unwrap();
                    writeln!(asm, "  nop").unwrap();
                    writeln!(asm, "  nop").unwrap();
                }
            }
            patch_cursor += 1;
            i += span;
        } else {
            writeln!(asm, "  .long {:#010x}", body_words[i]).unwrap();
            i += 1;
        }
    }
    for &(ga_idx, _, _, ret_word) in &ool_guest_addrs {
        if ret_word == body_words.len() {
            writeln!(asm, ".L{sym}_ga_ret_{ga_idx}:").unwrap();
        }
    }

    if litpool_start.is_some() {
        writeln!(asm, "__c86_exits_{sym}:").unwrap();
    }

    // Out-of-line 64-bit guest address relocation stubs (only for addr >= 2^48).
    for &(ga_idx, reg, addr, _) in &ool_guest_addrs {
        writeln!(asm, ".L{sym}_ga_{ga_idx}:").unwrap();
        emit_load_u64_asm(&mut asm, reg, addr);
        writeln!(asm, "  add x{reg}, x{reg}, x{REG_IMAGE_SLIDE}").unwrap();
        writeln!(asm, "  b .L{sym}_ga_ret_{ga_idx}").unwrap();
    }

    // Exit stubs: write `next_rip`, save `nzcv`/`pf`/`af`, branch to shared epilogue.
    for (exit_idx, exit) in parts.exits.iter().enumerate() {
        writeln!(asm, ".L{sym}_exit_{exit_idx}:").unwrap();
        match exit.target() {
            CompiledExitTarget::Guest(rip) => {
                emit_load_u64_asm(&mut asm, 16, rip);
                writeln!(asm, "  add x16, x16, x{REG_IMAGE_SLIDE}").unwrap();
            }
            CompiledExitTarget::Register(reg) => {
                writeln!(asm, "  mov x16, x{}", reg.index()).unwrap();
            }
            CompiledExitTarget::None => {
                writeln!(asm, "  mov x16, #0").unwrap();
            }
        }
        writeln!(asm, "  str x16, [x{REG_STATE_BASE}, #{OFF_NEXT_RIP}]").unwrap();
        writeln!(asm, "  b .L{sym}_epilogue").unwrap();
    }

    // Shared epilogue: flush flags, tear down stack, restore callee-saved regs, ret.
    writeln!(asm, ".L{sym}_epilogue:").unwrap();
    writeln!(asm, "  mrs x16, nzcv").unwrap();
    writeln!(asm, "  str x16, [x{REG_STATE_BASE}, #{OFF_NZCV}]").unwrap();
    writeln!(asm, "  str x{REG_PF}, [x{REG_STATE_BASE}, #{OFF_PF}]").unwrap();
    writeln!(asm, "  str x{REG_AF}, [x{REG_STATE_BASE}, #{OFF_AF}]").unwrap();
    writeln!(asm, "  .seh_startepilogue").unwrap();
    if spill_aligned > 0 {
        writeln!(asm, "  add sp, sp, #{spill_aligned}").unwrap();
        writeln!(asm, "  .seh_stackalloc {spill_aligned}").unwrap();
    }
    writeln!(asm, "  ldp q14, q15, [sp, #176]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q14, 176").unwrap();
    writeln!(asm, "  ldp q12, q13, [sp, #144]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q12, 144").unwrap();
    writeln!(asm, "  ldp q10, q11, [sp, #112]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q10, 112").unwrap();
    writeln!(asm, "  ldp q8, q9, [sp, #80]").unwrap();
    writeln!(asm, "  .seh_save_any_reg_p q8, 80").unwrap();
    writeln!(asm, "  ldr x30, [sp, #64]").unwrap();
    writeln!(asm, "  .seh_save_reg x30, 64").unwrap();
    writeln!(asm, "  ldp x27, x29, [sp, #48]").unwrap();
    writeln!(asm, "  .seh_save_regp x27, 48").unwrap();
    writeln!(asm, "  ldp x25, x26, [sp, #32]").unwrap();
    writeln!(asm, "  .seh_save_regp x25, 32").unwrap();
    writeln!(asm, "  ldp x21, x22, [sp, #16]").unwrap();
    writeln!(asm, "  .seh_save_regp x21, 16").unwrap();
    writeln!(asm, "  ldp x19, x20, [sp], #{CALLEE_SAVE_BYTES}").unwrap();
    writeln!(asm, "  .seh_save_regp_x x19, {CALLEE_SAVE_BYTES}").unwrap();
    writeln!(asm, "  .seh_endepilogue").unwrap();
    writeln!(asm, "  ret").unwrap();
    writeln!(asm, ".seh_endproc\n").unwrap();

    Ok(asm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift_bytes(base: u64, bytes: &[u8]) -> SuperBlock {
        crate::lift_x86_snippet(bytes, base, true).expect("lift_x86_snippet")
    }

    #[test]
    fn aot_jit_emits_aslr_relocated_lea_and_exit() {
        // lea rax, [rip + 0x100]; ret
        let sb = lift_bytes(0x140001000, &[0x48, 0x8d, 0x05, 0x00, 0x01, 0x00, 0x00, 0xc3]);
        let pool = BufferPool::default();
        let asm = compile_superblock_aot_jit("test_aslr_lea", &sb, &pool, true)
            .expect("aot_jit compile");
        assert!(asm.contains(".globl \"#test_aslr_lea\""));
        assert!(asm.contains("add x"), "expected ASLR image_slide add in:\n{asm}");
        assert!(asm.contains(", x26"), "expected x26 image_slide register in:\n{asm}");
        assert!(asm.contains("str x16, [x19, #160]"), "expected next_rip store in:\n{asm}");
        assert!(asm.contains(".Ltest_aslr_lea_epilogue:"));
    }

    #[test]
    fn aot_jit_handles_direct_call_exit_with_image_slide() {
        // add rax, rcx; ret
        let sb = lift_bytes(0x140002000, &[0x48, 0x01, 0xc8, 0xc3]);
        let pool = BufferPool::default();
        let asm = compile_superblock_aot_jit("test_add_ret", &sb, &pool, true)
            .expect("aot_jit compile");
        assert!(asm.contains(".seh_proc \"#test_add_ret\""));
        assert!(asm.contains(".seh_endproc"));
    }

    #[test]
    fn aot_jit_rejects_div_zero_trap_superblock() {
        // xor edx, edx; div rcx; ret — emits CompiledFaultKind::Trap(DivideByZero)
        let sb = lift_bytes(0x140003000, &[0x31, 0xd2, 0x48, 0xf7, 0xf1, 0xc3]);
        let pool = BufferPool::default();
        let err = compile_superblock_aot_jit("test_div_trap", &sb, &pool, true)
            .expect_err("aot_jit must reject superblocks with Trap fault sites");
        assert!(
            err.contains("unsupported trap/fault"),
            "unexpected error: {err}"
        );
    }
}
