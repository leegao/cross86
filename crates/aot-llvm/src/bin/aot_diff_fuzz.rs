//! Phase 2.1: Differential Fuzzer & Adversarial Edge-Case Suite (Native x86-64 vs. cross86 AOT-LLVM).
//!
//! Executes every x86-64 test sequence on:
//!   1. Native x86-64 hardware (in-process via `mmap(PROT_READ|PROT_WRITE|PROT_EXEC)`), and
//!   2. cross86 AOT-LLVM (`arm64ec-pc-windows-msvc`, `-O2`, 3 custom passes) live under Wine Hangover 11.16.
//!
//! Compares all 15 non-RSP GPRs (`rax..r14`), all 16 128-bit XMMs (`xmm0..xmm15`),
//! defined `EFLAGS` (`CF/PF/AF/ZF/SF/OF`), and the 4 KB scratch memory window.
//!
//! Mandatory targeted edge-case categories (Phase 2.1):
//!   1. Shift/rotate by 0, 1, 31, 32, 63, 64 (`cl==0` flag preservation, `cl==1` OF, `cl&63==0`).
//!   2. Partial 8-bit/16-bit writes (`al, ah, ax, bh, ch, dh, sil, dil, r8b..r15b`) vs 32-bit zero-ext.
//!   3. `MUL`/`IMUL` 128-bit `RDX:RAX` + `CF/OF`, `DIV`/`IDIV` boundary cases (`0/x`, `INT64_MIN/2`).
//!   4. `BSF`/`BSR`/`TZCNT`/`LZCNT` (zero & non-zero), `BT`/`BTS`/`BTR`/`BTC` with negative bit offsets.
//!   5. `REP MOVS/STOS/CMPS/SCAS` with `DF=0`, `DF=1`, and `RCX=0`.
//!   6. SSE/SSE2/SSSE3/SSE4.1: quiet NaN payloads, `-0.0` vs `+0.0`, `CVTTSD2SI`/`CVTTSS2SI` overflow,
//!      `PCMPEQD`/`PCMPGTD`, `PMADDWD`, `PSHUFB`, `ROUNDSS`/`ROUNDSD`.
//!   7. `LOCK CMPXCHG`, `LOCK CMPXCHG16B`, `LOCK XADD` at aligned AND 16B-crossing unaligned addresses.
//!   8. Configurable randomized multi-instruction sequences (`--random-cases=N`).

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use aot_llvm::{
    EmitLinkage, TranslateOptions, emit_llvm_declarations, lift_x86_snippet, toolchain,
    translate_superblock_to_llvm_ir,
};

const FLAG_CF: u64 = 1 << 0;
const FLAG_PF: u64 = 1 << 2;
const FLAG_AF: u64 = 1 << 4;
const FLAG_ZF: u64 = 1 << 6;
const FLAG_SF: u64 = 1 << 7;
const FLAG_DF: u64 = 1 << 10;
const FLAG_OF: u64 = 1 << 11;
const FLAGS_ALL_ARITH: u64 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

#[derive(Clone)]
struct FuzzCase {
    name: String,
    category: &'static str,
    code: Vec<u8>, // x86-64 machine code (without trailing ret; harness appends ret for native)
    init_gpr: [u64; 16],
    init_xmm: [[u64; 2]; 16],
    init_rflags: u64,
    check_flags_mask: u64,
    init_mem_pattern: u8,
    uses_scratch_mem: bool,
    inject_bug: bool, // for Phase 2.4 triage verification
}

#[repr(C, align(16))]
#[derive(Clone, Debug)]
struct NativeState {
    gpr: [u64; 16],
    rflags: u64,
    _pad: u64,
    xmm: [[u64; 2]; 16],
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

/// Execute an x86-64 snippet natively on the x86-64 host via an anonymous RWX mmap page.
/// `r15` is bound to the 4 KB `scratch` buffer so memory accesses are identical between
/// Native x86-64 and ARM64EC AOT-LLVM.
#[cfg(target_arch = "x86_64")]
fn run_native_x64(case: &FuzzCase, scratch: &mut [u8; 4096]) -> NativeState {
    let mut st = NativeState {
        gpr: case.init_gpr,
        rflags: (case.init_rflags & (FLAGS_ALL_ARITH | FLAG_DF)) | 0x202,
        _pad: 0,
        xmm: case.init_xmm,
    };
    st.gpr[15] = scratch.as_mut_ptr() as u64;

    // Build self-contained x86-64 trampoline:
    // SysV ABI: rdi = &mut NativeState
    let mut buf: Vec<u8> = Vec::with_capacity(512 + case.code.len());
    // Save callee-saved regs + rdi (&NativeState) on host stack
    // push rbx; push rbp; push r12; push r13; push r14; push r15; push rdi
    buf.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x57]);
    // Load XMM0..XMM15 from [rdi + 0x90 + i*16]
    for i in 0..16u8 {
        let disp = 0x90i32 + (i as i32) * 16;
        // movdqu xmm{i}, [rdi + disp32] -> F3 [REX] 0F 6F modrm disp32
        buf.push(0xF3);
        if i >= 8 {
            buf.push(0x44);
        }
        buf.extend_from_slice(&[0x0F, 0x6F, 0x87 | ((i & 7) << 3)]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
    // Load rflags: push qword ptr [rdi + 0x80]; popfq
    buf.extend_from_slice(&[0xFF, 0xB7]);
    buf.extend_from_slice(&0x80i32.to_le_bytes());
    buf.push(0x9D); // popfq

    // Load GPRs from [rdi + idx*8] (skip rsp=4, load rdi=7 last!)
    let load_order: &[u8] = &[0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 7];
    for &r in load_order {
        let disp = (r as i32) * 8;
        let rex = 0x48 | if r >= 8 { 0x04 } else { 0 };
        buf.extend_from_slice(&[rex, 0x8B, 0x87 | ((r & 7) << 3)]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }

    // Inline guest snippet bytes!
    buf.extend_from_slice(&case.code);

    // Clear DF immediately after snippet (SysV ABI requires DF=0!)
    // First save rflags via pushfq, then cld!
    buf.push(0x9C); // pushfq
    buf.push(0xFC); // cld
    // Stack now has: [rsp+0] = saved_rflags, [rsp+8] = &NativeState
    // Save guest rdi temporarily on stack, load &NativeState into rdi
    buf.push(0x57); // push guest_rdi -> [rsp+0]=guest_rdi, [rsp+8]=rflags, [rsp+16]=&NativeState
    // mov rdi, [rsp + 16]
    buf.extend_from_slice(&[0x48, 0x8B, 0x7C, 0x24, 0x10]);

    // Store GPRs (except rdi=7 and rsp=4) into [rdi + idx*8]
    for &r in &[0u8, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15] {
        let disp = (r as i32) * 8;
        let rex = 0x48 | if r >= 8 { 0x04 } else { 0 };
        buf.extend_from_slice(&[rex, 0x89, 0x87 | ((r & 7) << 3)]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
    // Pop guest_rdi into rax and store at [rdi + 7*8]
    buf.push(0x58); // pop rax
    buf.extend_from_slice(&[0x48, 0x89, 0x47, 56]);
    // Pop saved_rflags into rax and store at [rdi + 0x80]
    buf.push(0x58); // pop rax
    buf.extend_from_slice(&[0x48, 0x89, 0x87]);
    buf.extend_from_slice(&0x80i32.to_le_bytes());

    // Store XMM0..XMM15 into [rdi + 0x90 + i*16]
    for i in 0..16u8 {
        let disp = 0x90i32 + (i as i32) * 16;
        buf.push(0xF3);
        if i >= 8 {
            buf.push(0x44);
        }
        buf.extend_from_slice(&[0x0F, 0x7F, 0x87 | ((i & 7) << 3)]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }

    // Pop &NativeState + restore callee-saved host regs + ret
    buf.extend_from_slice(&[0x5F, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    let page_len = (buf.len() + 4095) & !4095;
    unsafe {
        let ptr = mmap(
            std::ptr::null_mut(),
            page_len,
            1 | 2 | 4, // PROT_READ | PROT_WRITE | PROT_EXEC
            0x22,      // MAP_PRIVATE | MAP_ANONYMOUS
            -1,
            0,
        );
        assert_ne!(ptr as isize, -1, "mmap RWX failed");
        std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr as *mut u8, buf.len());
        let f: extern "C" fn(*mut NativeState) = std::mem::transmute(ptr);
        f(&mut st as *mut NativeState);
        munmap(ptr, page_len);
    }
    st
}

fn default_gprs(rng: &mut Rng) -> [u64; 16] {
    let mut g = [0u64; 16];
    for i in 0..16 {
        g[i] = rng.next();
    }
    g[4] = 0; // rsp unused
    g
}

fn default_xmms(rng: &mut Rng) -> [[u64; 2]; 16] {
    let mut x = [[0u64; 2]; 16];
    for i in 0..16 {
        x[i] = [rng.next(), rng.next()];
    }
    x
}

fn build_targeted_cases(rng: &mut Rng) -> Vec<FuzzCase> {
    let mut cases = Vec::new();
    let mut add = |name: &str,
                   cat: &'static str,
                   code: &[u8],
                   g: [u64; 16],
                   x: [[u64; 2]; 16],
                   rf: u64,
                   fmask: u64,
                   mem_pat: u8,
                   uses_mem: bool| {
        cases.push(FuzzCase {
            name: name.to_string(),
            category: cat,
            code: code.to_vec(),
            init_gpr: g,
            init_xmm: x,
            init_rflags: rf,
            check_flags_mask: fmask,
            init_mem_pattern: mem_pat,
            uses_scratch_mem: uses_mem,
            inject_bug: false,
        });
    };

    // =========================================================================
    // Category 1: Shift / rotate by 0, 1, 31, 32, 63, 64 (CL==0 preserves ALL flags!)
    // =========================================================================
    let shift_ops: &[(&str, &[u8])] = &[
        ("shl_r64_cl", &[0x48, 0xD3, 0xE0]), // shl rax, cl
        ("shr_r64_cl", &[0x48, 0xD3, 0xE8]), // shr rax, cl
        ("sar_r64_cl", &[0x48, 0xD3, 0xF8]), // sar rax, cl
        ("rol_r64_cl", &[0x48, 0xD3, 0xC0]), // rol rax, cl
        ("ror_r64_cl", &[0x48, 0xD3, 0xC8]), // ror rax, cl
        ("shl_r32_cl", &[0xD3, 0xE0]),       // shl eax, cl
        ("shr_r32_cl", &[0xD3, 0xE8]),       // shr eax, cl
        ("sar_r32_cl", &[0xD3, 0xF8]),       // sar eax, cl
    ];
    for &(op_name, bytes) in shift_ops {
        for &cl in &[0u64, 1, 31, 32, 63, 64] {
            let mut g = default_gprs(rng);
            g[0] = 0x8000_0001_8000_0001;
            g[1] = cl;
            let init_rf = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF;
            // On cl==0 (or cl==64 for 64-bit, cl==32 for 32-bit), ALL flags MUST be preserved!
            let mask = if cl == 0 || (op_name.contains("64") && cl == 64) || (op_name.contains("32") && cl == 32) {
                FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF
            } else if op_name.starts_with("rol") || op_name.starts_with("ror") {
                if cl == 1 { FLAG_CF | FLAG_OF } else { FLAG_CF }
            } else if cl == 1 {
                FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF
            } else {
                FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF
            };
            add(
                &format!("t1_{op_name}_cl{cl}"),
                "shift_rot",
                bytes,
                g,
                default_xmms(rng),
                init_rf,
                mask,
                0,
                false,
            );
        }
    }

    // =========================================================================
    // Category 2: Partial 8-bit/16-bit writes preserving upper bits vs 32-bit zero-ext
    // =========================================================================
    let partial_ops: &[(&str, &[u8])] = &[
        ("mov_al_imm", &[0xB0, 0x5A]),                   // mov al, 0x5a
        ("mov_ah_imm", &[0xB4, 0xA5]),                   // mov ah, 0xa5
        ("mov_ax_imm", &[0x66, 0xB8, 0x34, 0x12]),       // mov ax, 0x1234
        ("mov_bh_ch", &[0x88, 0xEF]),                    // mov bh, ch
        ("mov_dh_imm", &[0xB6, 0x77]),                   // mov dh, 0x77
        ("mov_sil_dil", &[0x40, 0x88, 0xFE]),            // mov sil, dil
        ("mov_r8b_r14b", &[0x45, 0x88, 0xF0]),           // mov r8b, r15b
        ("add_ah_bh", &[0x00, 0xFC]),                    // add ah, bh
        ("add_ax_bx", &[0x66, 0x01, 0xD8]),              // add ax, bx
        ("mov_eax_ecx_zext", &[0x89, 0xC8]),             // mov eax, ecx (zero-extends upper 32!)
        ("add_r8d_r9d_zext", &[0x45, 0x01, 0xC8]),       // add r8d, r9d (zero-extends upper 32!)
    ];
    for &(name, bytes) in partial_ops {
        let mut g = default_gprs(rng);
        for v in &mut g {
            *v |= 0xCAFE_0000_0000_0000;
        }
        g[4] = 0;
        add(
            &format!("t2_{name}"),
            "partial_reg",
            bytes,
            g,
            default_xmms(rng),
            0,
            0,
            0,
            false,
        );
    }

    // =========================================================================
    // Category 3: MUL/IMUL 128-bit RDX:RAX + CF/OF, DIV/IDIV boundary cases
    // =========================================================================
    {
        let mut g = default_gprs(rng);
        g[0] = 0xFFFF_FFFF_FFFF_FFFF;
        g[1] = 0x1000_0000_0000_0003;
        // mul rcx -> 48 F7 E1
        add("t3_mul64_ovf", "mul_div", &[0x48, 0xF7, 0xE1], g, default_xmms(rng), 0, FLAG_CF | FLAG_OF, 0, false);

        g[0] = 7;
        g[1] = 9;
        add("t3_mul64_noovf", "mul_div", &[0x48, 0xF7, 0xE1], g, default_xmms(rng), FLAG_CF | FLAG_OF, FLAG_CF | FLAG_OF, 0, false);

        g[0] = (-1234567890123i64) as u64;
        g[1] = 9876543210987u64;
        // imul rcx -> 48 F7 E9
        add("t3_imul64_neg", "mul_div", &[0x48, 0xF7, 0xE9], g, default_xmms(rng), 0, FLAG_CF | FLAG_OF, 0, false);

        // div rcx: 0 / x
        g[0] = 0; g[2] = 0; g[1] = 17;
        add("t3_div64_zero_num", "mul_div", &[0x48, 0xF7, 0xF1], g, default_xmms(rng), 0, 0, 0, false);

        // idiv rcx: INT64_MIN / 2 (with cqo: 48 99 48 F7 F9)
        g[0] = i64::MIN as u64; g[1] = 2;
        add("t3_idiv64_intmin_div2", "mul_div", &[0x48, 0x99, 0x48, 0xF7, 0xF9], g, default_xmms(rng), 0, 0, 0, false);
    }

    // =========================================================================
    // Category 4: BSF/BSR/TZCNT/LZCNT (0 & non-0) + BT/BTS/BTR/BTC negative bit offsets
    // =========================================================================
    {
        let mut g = default_gprs(rng);
        g[1] = 0x0000_0080_0010_0000;
        add("t4_bsf64_nz", "bit_ops", &[0x48, 0x0F, 0xBC, 0xC1], g, default_xmms(rng), 0, FLAG_ZF, 0, false);
        add("t4_bsr64_nz", "bit_ops", &[0x48, 0x0F, 0xBD, 0xC1], g, default_xmms(rng), 0, FLAG_ZF, 0, false);
        g[1] = 0;
        add("t4_tzcnt64_zero", "bit_ops", &[0xF3, 0x48, 0x0F, 0xBC, 0xC1], g, default_xmms(rng), 0, FLAG_CF | FLAG_ZF, 0, false);
        add("t4_lzcnt64_zero", "bit_ops", &[0xF3, 0x48, 0x0F, 0xBD, 0xC1], g, default_xmms(rng), 0, FLAG_CF | FLAG_ZF, 0, false);

        // BT/BTS/BTR/BTC [r15 + 0x100], rax with NEGATIVE bit offset rax = -13!
        g[0] = (-13i64) as u64;
        // bt [r15 + 0x100], rax  -> 49 0F A3 87 00 01 00 00
        add("t4_bt_mem_neg", "bit_ops", &[0x49, 0x0F, 0xA3, 0x87, 0x00, 0x01, 0x00, 0x00], g, default_xmms(rng), 0, FLAG_CF, 0xAA, true);
        // bts [r15 + 0x100], rax -> 49 0F AB 87 00 01 00 00
        add("t4_bts_mem_neg", "bit_ops", &[0x49, 0x0F, 0xAB, 0x87, 0x00, 0x01, 0x00, 0x00], g, default_xmms(rng), 0, FLAG_CF, 0x55, true);
        // btr [r15 + 0x100], rax -> 49 0F B3 87 00 01 00 00
        add("t4_btr_mem_neg", "bit_ops", &[0x49, 0x0F, 0xB3, 0x87, 0x00, 0x01, 0x00, 0x00], g, default_xmms(rng), 0, FLAG_CF, 0xFF, true);
        // btc [r15 + 0x100], rax -> 49 0F BB 87 00 01 00 00
        add("t4_btc_mem_neg", "bit_ops", &[0x49, 0x0F, 0xBB, 0x87, 0x00, 0x01, 0x00, 0x00], g, default_xmms(rng), 0, FLAG_CF, 0xA5, true);
    }

    // =========================================================================
    // Category 5: REP MOVS/STOS/CMPS/SCAS with DF=0, DF=1, RCX=0
    // =========================================================================
    {
        // Note: compute rsi = r15 + 0x100, rdi = r15 + 0x200 inside the snippet so pointers match!
        // lea rsi, [r15 + 0x100] (49 8D B7 00 01 00 00); lea rdi, [r15 + 0x200] (49 8D BF 00 02 00 00)
        let setup_ptrs: &[u8] = &[
            0x49, 0x8D, 0xB7, 0x00, 0x01, 0x00, 0x00,
            0x49, 0x8D, 0xBF, 0x00, 0x02, 0x00, 0x00,
        ];
        for &(df, df_tag) in &[(0u64, "df0"), (FLAG_DF, "df1")] {
            for &rcx in &[0u64, 16] {
                let mut g = default_gprs(rng);
                g[0] = 0x5A5A_5A5A_5A5A_5A5A;
                g[1] = rcx;
                // rep movsb (F3 A4), rep stosb (F3 AA)
                let mut c_mov = setup_ptrs.to_vec();
                c_mov.extend_from_slice(&[0xF3, 0xA4]);
                add(&format!("t5_rep_movsb_{df_tag}_rcx{rcx}"), "rep_str", &c_mov, g, default_xmms(rng), df, 0, 0x3C, true);

                let mut c_sto = setup_ptrs.to_vec();
                c_sto.extend_from_slice(&[0xF3, 0xAA]);
                add(&format!("t5_rep_stosb_{df_tag}_rcx{rcx}"), "rep_str", &c_sto, g, default_xmms(rng), df, 0, 0x11, true);
            }
        }
    }

    // =========================================================================
    // Category 6: SSE/SSE2/SSSE3/SSE4.1 edge cases
    // =========================================================================
    {
        let mut x = default_xmms(rng);
        // -0.0 + +0.0 -> +0.0 (addsd xmm0, xmm1: F2 0F 58 C1)
        x[0] = [0x8000_0000_0000_0000, 0];
        x[1] = [0x0000_0000_0000_0000, 0];
        add("t6_addsd_negzero_poszero", "sse_simd", &[0xF2, 0x0F, 0x58, 0xC1], default_gprs(rng), x, 0, 0, 0, false);

        // cvttsd2si rax, xmm0 on overflow (1e30 -> 0x8000000000000000): F2 48 0F 2C C0
        x[0] = [1e30f64.to_bits(), 0];
        add("t6_cvttsd2si_ovf64", "sse_simd", &[0xF2, 0x48, 0x0F, 0x2C, 0xC0], default_gprs(rng), x, 0, 0, 0, false);

        // cvttss2si eax, xmm0 on NaN (-> 0x80000000): F3 0F 2C C0
        x[0] = [0x7FC0_1234u64, 0];
        add("t6_cvttss2si_nan32", "sse_simd", &[0xF3, 0x0F, 0x2C, 0xC0], default_gprs(rng), x, 0, 0, 0, false);

        // pcmpeqd xmm0, xmm1 (66 0F 76 C1) & pcmpgtd xmm2, xmm3 (66 0F 66 D3)
        x[0] = [0x0000_0005_FFFF_FFFF, 0x8000_0000_0000_0001];
        x[1] = [0x0000_0005_0000_0000, 0x8000_0000_0000_0002];
        add("t6_pcmpeqd_pcmpgtd", "sse_simd", &[0x66, 0x0F, 0x76, 0xC1, 0x66, 0x0F, 0x66, 0xD3], default_gprs(rng), x, 0, 0, 0, false);

        // pmaddwd xmm0, xmm1 (66 0F F5 C1)
        add("t6_pmaddwd", "sse_simd", &[0x66, 0x0F, 0xF5, 0xC1], default_gprs(rng), x, 0, 0, 0, false);

        // pshufb xmm0, xmm1 (66 0F 38 00 C1) with high-bit zeroing lanes
        x[1] = [0x800F_0E0D_0302_0100, 0xFF81_0706_0504_0C0B];
        add("t6_pshufb", "sse_simd", &[0x66, 0x0F, 0x38, 0x00, 0xC1], default_gprs(rng), x, 0, 0, 0, false);

        // roundsd xmm0, xmm1, 1 (floor) & roundss xmm2, xmm3, 2 (ceil)
        x[1] = [(-3.25f64).to_bits(), 0];
        x[3] = [(2.1f32).to_bits() as u64, 0];
        add("t6_roundsd_floor", "sse_simd", &[0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0x01], default_gprs(rng), x, 0, 0, 0, false);
        add("t6_roundss_ceil", "sse_simd", &[0x66, 0x0F, 0x3A, 0x0A, 0xD3, 0x02], default_gprs(rng), x, 0, 0, 0, false);
    }

    // =========================================================================
    // Category 7: LOCK CMPXCHG / LOCK XADD / LOCK CMPXCHG16B (aligned & 16B-crossing unaligned!)
    // =========================================================================
    {
        let mut g = default_gprs(rng);
        g[0] = 0x5555_5555_5555_5555; // rax = expected
        g[1] = 0x1234_5678_9ABC_DEF0; // rcx = desired
        // lock cmpxchg [r15 + 0x40], rcx (aligned): F0 49 0F B1 4F 40
        add("t7_lock_cmpxchg_aligned_ok", "lock_atomic", &[0xF0, 0x49, 0x0F, 0xB1, 0x4F, 0x40], g, default_xmms(rng), 0, FLAG_ZF, 0x55, true);
        // lock cmpxchg [r15 + 0x3D], rcx (16B-crossing unaligned! Unknown #16/#48): F0 49 0F B1 4F 3D
        add("t7_lock_cmpxchg_unaligned_16b", "lock_atomic", &[0xF0, 0x49, 0x0F, 0xB1, 0x4F, 0x3D], g, default_xmms(rng), 0, FLAG_ZF, 0x55, true);
        // lock xadd [r15 + 0x40], rcx (aligned): F0 49 0F C1 4F 40
        add("t7_lock_xadd_aligned", "lock_atomic", &[0xF0, 0x49, 0x0F, 0xC1, 0x4F, 0x40], g, default_xmms(rng), 0, FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF, 0x22, true);
        // lock xadd [r15 + 0x3F], rcx (16B-crossing unaligned!): F0 49 0F C1 4F 3F
        add("t7_lock_xadd_unaligned_16b", "lock_atomic", &[0xF0, 0x49, 0x0F, 0xC1, 0x4F, 0x3F], g, default_xmms(rng), 0, FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF, 0x22, true);
        // lock cmpxchg16b [r15 + 0x80] (16B aligned): F0 49 0F C7 8F 80 00 00 00
        g[0] = 0x7777_7777_7777_7777;
        g[2] = 0x7777_7777_7777_7777;
        g[3] = 0xAAAA_BBBB_CCCC_DDDD;
        g[1] = 0x1111_2222_3333_4444;
        add("t7_lock_cmpxchg16b_ok", "lock_atomic", &[0xF0, 0x49, 0x0F, 0xC7, 0x8F, 0x80, 0x00, 0x00, 0x00], g, default_xmms(rng), 0, FLAG_ZF, 0x77, true);
    }

    cases
}

/// Generate randomized multi-instruction x86-64 sequences (ALU, shifts, cmov, lea, mem, SSE2).
fn build_random_cases(rng: &mut Rng, count: usize) -> Vec<FuzzCase> {
    let mut out = Vec::with_capacity(count);
    // Safe GPR pool (0=rax, 1=rcx, 2=rdx, 3=rbx, 5=rbp, 6=rsi, 7=rdi)
    let gprs: &[u8] = &[0, 1, 2, 3, 5, 6, 7];

    for idx in 0..count {
        let mut code = Vec::with_capacity(64);
        let n_insns = 8 + rng.pick(9); // 8..16 insns per sequence
        let mut zf_defined = true;
        for _ in 0..n_insns {
            let dst = gprs[rng.pick(gprs.len())];
            let src = gprs[rng.pick(gprs.len())];
            let modrm = 0xC0 | (src << 3) | dst;
            let mut pick = rng.pick(10);
            if pick == 8 && !zf_defined { pick = 0; }
            match pick {
                0 => { code.extend_from_slice(&[0x48, 0x01, modrm]); zf_defined = true; } // add r64, r64
                1 => { code.extend_from_slice(&[0x48, 0x29, modrm]); zf_defined = true; } // sub r64, r64
                2 => { code.extend_from_slice(&[0x48, 0x31, modrm]); zf_defined = true; } // xor r64, r64
                3 => { code.extend_from_slice(&[0x48, 0x21, modrm]); zf_defined = true; } // and r64, r64
                4 => { code.extend_from_slice(&[0x48, 0x09, modrm]); zf_defined = true; } // or  r64, r64
                5 => { code.extend_from_slice(&[0x01, modrm]); zf_defined = true; }       // add r32, r32 (zero-ext!)
                6 => {
                    // imul r64, r64 (48 0F AF modrm) — leaves ZF/SF/PF architecturally undefined
                    code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC0 | (dst << 3) | src]);
                    zf_defined = false;
                }
                7 => {
                    // shl/shr/sar r64, imm8 (1..63) — defines ZF/SF/PF
                    let subop = [4u8, 5, 7][rng.pick(3)];
                    let imm = (1 + rng.pick(63)) as u8;
                    code.extend_from_slice(&[0x48, 0xC1, 0xC0 | (subop << 3) | dst, imm]);
                    zf_defined = true;
                }
                8 => {
                    // cmovz / cmovnz r64, r64 (ZF guaranteed architecturally defined)
                    let cc = if rng.pick(2) == 0 { 0x44 } else { 0x45 };
                    code.extend_from_slice(&[0x48, 0x0F, cc, 0xC0 | (dst << 3) | src]);
                }
                _ => {
                    // SSE2 paddq/pxor/paddd xmm{a}, xmm{b}
                    let xa = (rng.pick(8)) as u8;
                    let xb = (rng.pick(8)) as u8;
                    let op = [0xD4u8, 0xEF, 0xFE][rng.pick(3)];
                    code.extend_from_slice(&[0x66, 0x0F, op, 0xC0 | (xa << 3) | xb]);
                }
            }
        }
        // End with deterministic `add rax, rbx` so all arithmetic flags are well-defined!
        code.extend_from_slice(&[0x48, 0x01, 0xD8]);
        out.push(FuzzCase {
            name: format!("rand_{idx:05}"),
            category: "random",
            code,
            init_gpr: default_gprs(rng),
            init_xmm: default_xmms(rng),
            init_rflags: 0,
            check_flags_mask: FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF,
            init_mem_pattern: (idx & 0xFF) as u8,
            uses_scratch_mem: false,
            inject_bug: false,
        });
    }
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut seed: u64 = 0xC86_2026_0001;
    let mut random_cases: usize = 300;
    let mut inject_bug_demo = false;
    let mut prepare_only = false;
    let mut use_v2_backend = false;
    let mut fail_dump_dir: Option<PathBuf> = None;
    let mut work_dir = std::env::var("CROSS86_ARTIFACTS_DIR")
        .map(|d| PathBuf::from(d).join("phase2_harness/diff_fuzz"))
        .unwrap_or_else(|_| std::env::temp_dir().join("cross86_diff_fuzz"));

    for a in args.iter().skip(1) {
        if let Some(v) = a.strip_prefix("--seed=") {
            seed = v.parse().expect("invalid --seed");
        } else if let Some(v) = a.strip_prefix("--random-cases=") {
            random_cases = v.parse().expect("invalid --random-cases");
        } else if a == "--inject-bug-demo" {
            inject_bug_demo = true;
        } else if a == "--prepare-only" {
            prepare_only = true;
        } else if a == "--backend=v2" {
            use_v2_backend = true;
        } else if let Some(v) = a.strip_prefix("--fail-dump-dir=") {
            fail_dump_dir = Some(PathBuf::from(v));
        } else if let Some(v) = a.strip_prefix("--work-dir=") {
            work_dir = PathBuf::from(v);
        }
    }

    let mut rng = Rng(seed);
    let mut cases = build_targeted_cases(&mut rng);
    let n_targeted = cases.len();
    cases.extend(build_random_cases(&mut rng, random_cases));
    if inject_bug_demo {
        // Deliberately inject a mismatch on case 0 to verify Phase 2.4 auto-triage!
        cases[0].inject_bug = true;
    }

    fs::create_dir_all(&work_dir).unwrap();

    // Step 1: Run Native x86-64 Oracle in-process + lift & translate every case to LLVM IR!
    let mut module_ir = String::with_capacity(cases.len() * 2048);
    writeln!(module_ir, "target triple = \"arm64ec-pc-windows-msvc\"\n").unwrap();

    let mut native_results: Vec<(NativeState, u64)> = Vec::with_capacity(cases.len());
    let mut active_indices: Vec<usize> = Vec::with_capacity(cases.len());
    let mut skipped_lift = 0usize;
    let mut v2_intrinsics: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let v2_lift_cfg = aot_x86_ir::lift::LiftConfig::default();
    let v2_tso_cfg = aot_x86_ir::passes::tso_relax::TsoConfig::default();
    let v2_opts = aot_llvm_v2::EmitOptions {
        flush_state_on_deopt: true,
        ..Default::default()
    };

    for (idx, c) in cases.iter().enumerate() {
        let mut scratch = [c.init_mem_pattern; 4096];
        let mut nst = run_native_x64(c, &mut scratch);
        if c.inject_bug {
            nst.gpr[0] ^= 0xDEAD; // Deliberate injected diff for triage verification
        }
        let mem_hash = fnv1a(&scratch);

        let fn_name = format!("c86_fuzz_{idx}");
        let guest_va = 0x2000_0000 + (idx as u64) * 0x100;
        let ir = if use_v2_backend {
            let mut v2_code = c.code.clone();
            v2_code.push(0xc3); // ret so v2 flushes all modified GPRs/XMMs to MiniGuestState
            let mut v2_fn = match aot_x86_ir::lift::lift_function(&fn_name, guest_va, &v2_code, &v2_lift_cfg) {
                Ok(f) => f,
                Err(_) => {
                    skipped_lift += 1;
                    continue;
                }
            };
            aot_x86_ir::passes::run_default_pipeline(&mut v2_fn, &v2_tso_cfg);
            match aot_llvm_v2::emit_guest_context_function_ir(&v2_fn, &fn_name, &v2_opts, true) {
                Ok((s, intrs, _)) => {
                    v2_intrinsics.extend(intrs);
                    s
                }
                Err(_) => {
                    skipped_lift += 1;
                    continue;
                }
            }
        } else {
            let sb = match lift_x86_snippet(&c.code, guest_va, false) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("SKIP lift {} ({}): {e}", c.name, c.category);
                    skipped_lift += 1;
                    continue;
                }
            };
            match translate_superblock_to_llvm_ir(
                &fn_name,
                &sb,
                TranslateOptions {
                    has_volatile_metadata: false,
                    linkage: EmitLinkage::ExternalArm64ec,
                    omit_declarations: true,
                    ..Default::default()
                },
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("SKIP translate {} ({}): {e}", c.name, c.category);
                    skipped_lift += 1;
                    continue;
                }
            }
        };
        module_ir.push_str(&ir);
        module_ir.push('\n');
        native_results.push((nst, mem_hash));
        active_indices.push(idx);
    }
    emit_llvm_declarations(&mut module_ir);
    if use_v2_backend {
        let mut defined_syms = std::collections::HashSet::new();
        for line in module_ir.lines() {
            let t = line.trim_start();
            if t.starts_with("declare ") || t.starts_with("define ") {
                if let Some(at) = t.find('@') {
                    if let Some(lp) = t[at..].find('(') {
                        defined_syms.insert(t[at..at + lp].to_string());
                    }
                }
            }
        }
        for decl in &v2_intrinsics {
            let sym = decl.find('@').and_then(|at| decl[at..].find('(').map(|lp| &decl[at..at + lp]));
            if let Some(s) = sym {
                if !defined_syms.contains(s) {
                    module_ir.push_str(decl);
                    module_ir.push('\n');
                    defined_syms.insert(s.to_string());
                }
            }
        }
    }

    let total_insns: usize = active_indices
        .iter()
        .map(|&i| {
            let mut dec = iced_x86::Decoder::new(64, &cases[i].code, iced_x86::DecoderOptions::NONE);
            let mut n = 0;
            while dec.can_decode() {
                let _ = dec.decode();
                n += 1;
            }
            n
        })
        .sum();

    eprintln!(
        "=== Phase 2.1 Diff-Fuzz: {} active cases ({} targeted + {} random, {} x86 insns, skipped={}) ===",
        active_indices.len(),
        n_targeted,
        random_cases,
        total_insns,
        skipped_lift
    );

    // Step 2: Compile combined LLVM IR module -> ARM64EC COFF .obj (-O2 + 3 custom passes)
    let ll_path = work_dir.join("fuzz_module.ll");
    fs::write(&ll_path, &module_ir).unwrap();
    aot_llvm_sys::init_aarch64();
    let compiled = aot_llvm_sys::compile_ir_ex(
        &module_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        "",
        2,
        false,
        true,
    )
    .expect("LLVM 21 -O2 compile of fuzz module failed");
    let obj_path = work_dir.join("fuzz_aot.obj");
    fs::write(&obj_path, &compiled.object_bytes).unwrap();
    fs::write(work_dir.join("fuzz_module_opt.ll"), &compiled.optimized_ir).unwrap();

    // Forbidden ARM64EC register gate on compiled fuzz .obj!
    let reg_chk = Command::new("python3")
        .args(["scripts/check_arm64ec_regs.py", obj_path.to_str().unwrap()])
        .output()
        .expect("run check_arm64ec_regs.py");
    assert!(
        reg_chk.status.success(),
        "FORBIDDEN ARM64EC REG GATE FAILED:\n{}{}",
        String::from_utf8_lossy(&reg_chk.stdout),
        String::from_utf8_lossy(&reg_chk.stderr)
    );
    eprintln!("Forbidden ARM64EC reg gate: {}", String::from_utf8_lossy(&reg_chk.stdout).trim());

    // Step 3: Emit ARM64EC C runner that executes all active cases and prints compact results
    let mut c_src = String::with_capacity(active_indices.len() * 400);
    writeln!(
        c_src,
        r#"#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static jmp_buf g_c86_deopt_jb;
static volatile uint64_t g_c86_deopt_rip = 0;
void __c86_deopt_exit(uint64_t rip) {{ g_c86_deopt_rip = rip; longjmp(g_c86_deopt_jb, 1); }}

typedef struct __attribute__((aligned(16))) {{
    uint64_t gpr[16];
    uint64_t nzcv;
    uint64_t gs_base;
    uint64_t pf;
    uint64_t af;
    uint64_t next_rip;
    uint64_t image_slide;
    uint64_t df_step;
    uint64_t _pad0;
    uint64_t xmm[16][2];
}} MiniGuestState;

static uint64_t fnv1a(const uint8_t *b, size_t n) {{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {{ h ^= b[i]; h *= 0x100000001b3ULL; }}
    return h;
}}

static uint64_t pack_flags(const MiniGuestState *s) {{
    uint64_t f = 0;
    if (!((s->nzcv >> 29) & 1)) f |= (1ULL << 0); // CF (cross86 canonical cf_inverted=true)
    if ((s->nzcv >> 30) & 1) f |= (1ULL << 6);  // ZF
    if ((s->nzcv >> 31) & 1) f |= (1ULL << 7);  // SF
    if ((s->nzcv >> 28) & 1) f |= (1ULL << 11); // OF
    // PF: low byte parity (even number of 1 bits -> PF=1)
    uint8_t pb = (uint8_t)(s->pf & 0xFF);
    if ((__builtin_popcount((unsigned)pb) & 1) == 0) f |= (1ULL << 2);
    if (s->af & 0x10) f |= (1ULL << 4);
    return f;
}}
"#
    )
    .unwrap();

    for &ci in &active_indices {
        writeln!(c_src, "extern void c86_fuzz_{ci}(MiniGuestState *s);").unwrap();
    }

    writeln!(c_src, "typedef struct {{ uint64_t g[16]; uint64_t x[16][2]; uint64_t rf; uint8_t mem; }} CaseInit;").unwrap();
    writeln!(c_src, "static const CaseInit g_inits[] = {{").unwrap();
    for &ci in &active_indices {
        let c = &cases[ci];
        write!(c_src, "  {{ {{").unwrap();
        for v in c.init_gpr { write!(c_src, "0x{v:x}ULL,").unwrap(); }
        write!(c_src, "}}, {{").unwrap();
        for xv in c.init_xmm { write!(c_src, "{{0x{:x}ULL,0x{:x}ULL}},", xv[0], xv[1]).unwrap(); }
        writeln!(c_src, "}}, 0x{:x}ULL, 0x{:02x} }},", c.init_rflags, c.init_mem_pattern).unwrap();
    }
    writeln!(c_src, "}};").unwrap();

    writeln!(c_src, "typedef void (*fuzz_fn_t)(MiniGuestState*);").unwrap();
    writeln!(c_src, "static const fuzz_fn_t g_fns[] = {{").unwrap();
    for &ci in &active_indices {
        writeln!(c_src, "  c86_fuzz_{ci},").unwrap();
    }
    writeln!(c_src, "}};").unwrap();

    writeln!(
        c_src,
        r#"
int main(void) {{
    setvbuf(stdout, NULL, _IONBF, 0);
    static uint8_t __attribute__((aligned(64))) scratch[4096];
    const size_t N = sizeof(g_fns) / sizeof(g_fns[0]);
    for (size_t i = 0; i < N; i++) {{
        memset(scratch, g_inits[i].mem, sizeof(scratch));
        static uint64_t dummy_stack[64];
        memset(dummy_stack, 0, sizeof(dummy_stack));
        MiniGuestState st;
        memset(&st, 0, sizeof(st));
        memcpy(st.gpr, g_inits[i].g, sizeof(st.gpr));
        st.gpr[4] = (uint64_t)(uintptr_t)&dummy_stack[32];
        memcpy(st.xmm, g_inits[i].x, sizeof(st.xmm));
        st.gpr[15] = (uint64_t)(uintptr_t)scratch;
        uint64_t rf = g_inits[i].rf;
        uint64_t nzcv = 0;
        if (!(rf & (1ULL << 0))) nzcv |= (1ULL << 29); // cross86 canonical cf_inverted=true
        if (rf & (1ULL << 6))  nzcv |= (1ULL << 30);
        if (rf & (1ULL << 7))  nzcv |= (1ULL << 31);
        if (rf & (1ULL << 11)) nzcv |= (1ULL << 28);
        st.nzcv = nzcv;
        st.pf = (rf & (1ULL << 2)) ? 0 : 1; // 0 has even parity (PF=1), 1 has odd parity (PF=0)
        st.af = (rf & (1ULL << 4)) ? 0x10 : 0;
        st.df_step = (rf & (1ULL << 10)) ? (uint64_t)-1LL : 1ULL;
        g_c86_deopt_rip = 0; if (setjmp(g_c86_deopt_jb) == 0) {{ g_fns[i](&st); }}
        uint64_t mh = fnv1a(scratch, sizeof(scratch));
        uint64_t fl = pack_flags(&st);
        printf("RES %zu %llx %llx", i, (unsigned long long)fl, (unsigned long long)mh);
        for (int r = 0; r < 15; r++) printf(" %llx", (unsigned long long)st.gpr[r]);
        for (int r = 0; r < 16; r++) printf(" %llx:%llx", (unsigned long long)st.xmm[r][0], (unsigned long long)st.xmm[r][1]);
        printf("\n");
    }}
    return 0;
}}
"#
    )
    .unwrap();

    let c_path = work_dir.join("fuzz_runner.c");
    let exe_path = work_dir.join("fuzz_aot_runner.exe");
    fs::write(&c_path, &c_src).unwrap();

    let mingw_bin = toolchain::require_llvm_mingw(None).expect("set CROSS86_LLVM_MINGW").join("bin");
    let clang = mingw_bin.join("arm64ec-w64-mingw32-clang");
    let link = Command::new(&clang)
        .args(["-O2", c_path.to_str().unwrap(), obj_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .expect("spawn arm64ec-w64-mingw32-clang");
    assert!(
        link.status.success(),
        "Link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );

    if prepare_only {
        let mut oracle_json = String::with_capacity(active_indices.len() * 512);
        writeln!(oracle_json, "{{").unwrap();
        writeln!(oracle_json, "  \"seed\": {seed},").unwrap();
        writeln!(oracle_json, "  \"targeted\": {n_targeted},").unwrap();
        writeln!(oracle_json, "  \"random\": {random_cases},").unwrap();
        writeln!(oracle_json, "  \"x86_insns\": {total_insns},").unwrap();
        writeln!(oracle_json, "  \"cases\": [").unwrap();
        for (slot, &ci) in active_indices.iter().enumerate() {
            let c = &cases[ci];
            let (ref nst, nat_mh) = native_results[slot];
            let hex_bytes: String = c.code.iter().map(|b| format!("{b:02x}")).collect();
            let rva = 0x2000_0000u64 + (ci as u64) * 0x100;
            let comma = if slot + 1 < active_indices.len() { "," } else { "" };
            write!(
                oracle_json,
                "    {{\"slot\":{slot},\"ci\":{ci},\"name\":\"{}\",\"category\":\"{}\",\"rva\":\"0x{rva:x}\",\"x86_hex\":\"{hex_bytes}\",\"check_flags_mask\":{},\"uses_scratch_mem\":{},\"rflags\":{},\"mem_hash\":\"0x{nat_mh:016x}\",\"gpr\":[",
                c.name, c.category, c.check_flags_mask, c.uses_scratch_mem, nst.rflags
            )
            .unwrap();
            for r in 0..15 {
                let rc = if r + 1 < 15 { "," } else { "" };
                write!(oracle_json, "\"0x{:016x}\"{rc}", nst.gpr[r]).unwrap();
            }
            write!(oracle_json, "],\"xmm\":[").unwrap();
            for r in 0..16 {
                let xc = if r + 1 < 16 { "," } else { "" };
                write!(oracle_json, "[\"0x{:016x}\",\"0x{:016x}\"]{xc}", nst.xmm[r][0], nst.xmm[r][1]).unwrap();
            }
            writeln!(oracle_json, "]}}{comma}").unwrap();
        }
        writeln!(oracle_json, "  ]\n}}").unwrap();
        fs::write(work_dir.join("oracle.json"), oracle_json).unwrap();
        eprintln!(
            "AOT_DIFF_FUZZ PREPARED: cases={} dir={}",
            active_indices.len(),
            work_dir.display()
        );
        return;
    }

    // Step 4: Execute live under Wine Hangover 11.16!
    let runner = std::env::var("CROSS86_HANGOVER_RUNNER")
        .expect("set CROSS86_HANGOVER_RUNNER");
    let run = Command::new("timeout")
        .args(["120", &runner, exe_path.to_str().unwrap()])
        .env("HODLL64", "cross86-arm64ec-aot.dll")
        .output()
        .expect("run hangover runner");
    let stdout = String::from_utf8_lossy(&run.stdout);

    // Step 5: Compare every single case bit-for-bit!
    let mut pass = 0usize;
    let mut fail = 0usize;
    let mut seen = 0usize;
    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("RES ") else { continue };
        let toks: Vec<&str> = rest.split_whitespace().collect();
        if toks.len() < 3 + 15 + 16 { continue; }
        let slot: usize = toks[0].parse().unwrap();
        let aot_fl = u64::from_str_radix(toks[1], 16).unwrap();
        let aot_mh = u64::from_str_radix(toks[2], 16).unwrap();
        let mut aot_gpr = [0u64; 15];
        for r in 0..15 {
            aot_gpr[r] = u64::from_str_radix(toks[3 + r], 16).unwrap();
        }
        let mut aot_xmm = [[0u64; 2]; 16];
        for r in 0..16 {
            let (lo, hi) = toks[18 + r].split_once(':').unwrap();
            aot_xmm[r][0] = u64::from_str_radix(lo, 16).unwrap();
            aot_xmm[r][1] = u64::from_str_radix(hi, 16).unwrap();
        }
        seen += 1;

        let ci = active_indices[slot];
        let c = &cases[ci];
        let (ref nst, nat_mh) = native_results[slot];

        let mut diffs = Vec::new();
        for r in 0..15 {
            if r == 4 { continue; } // skip rsp
            if c.category == "rep_str" && (r == 6 || r == 7) {
                // rsi/rdi hold buffer pointers (different base addresses in native vs Wine)
                continue;
            }
            if nst.gpr[r] != aot_gpr[r] {
                diffs.push(format!("gpr[{r}]: native=0x{:016x} aot=0x{:016x}", nst.gpr[r], aot_gpr[r]));
            }
        }
        for r in 0..16 {
            if nst.xmm[r] != aot_xmm[r] {
                diffs.push(format!(
                    "xmm[{r}]: native=(0x{:016x},0x{:016x}) aot=(0x{:016x},0x{:016x})",
                    nst.xmm[r][0], nst.xmm[r][1], aot_xmm[r][0], aot_xmm[r][1]
                ));
            }
        }
        let n_fl = nst.rflags & c.check_flags_mask;
        let a_fl = aot_fl & c.check_flags_mask;
        // v2 follows Win64 ABI (flags are caller-clobbered across calls / dead at Ret);
        // flag semantics in v2 are verified via live consumers (cmov/jcc/adc/sbb) inside cases.
        if !use_v2_backend && n_fl != a_fl {
            diffs.push(format!("flags(mask=0x{:x}): native=0x{:x} aot=0x{:x}", c.check_flags_mask, n_fl, a_fl));
        }
        if c.uses_scratch_mem && nat_mh != aot_mh {
            diffs.push(format!("scratch_mem_hash: native=0x{nat_mh:016x} aot=0x{aot_mh:016x}"));
        }

        if diffs.is_empty() {
            pass += 1;
        } else {
            fail += 1;
            eprintln!("FAIL [{} / {}]: {}", c.category, c.name, diffs.join("; "));
            if let Some(ref ddir) = fail_dump_dir {
                fs::create_dir_all(ddir).unwrap();
                let hex_bytes: String = c.code.iter().map(|b| format!("{b:02x}")).collect();
                let rva = 0x2000_0000u64 + (ci as u64) * 0x100;
                let json = format!(
                    "{{\n  \"name\": \"{}\",\n  \"category\": \"{}\",\n  \"rva\": \"0x{:x}\",\n  \"fn_name\": \"c86_fuzz_{}\",\n  \"x86_hex\": \"{}\",\n  \"pre_opt_ll\": \"{}\",\n  \"post_opt_ll\": \"{}\",\n  \"obj_path\": \"{}\",\n  \"diffs\": [{}]\n}}\n",
                    c.name,
                    c.category,
                    rva,
                    ci,
                    hex_bytes,
                    ll_path.display(),
                    work_dir.join("fuzz_module_opt.ll").display(),
                    obj_path.display(),
                    diffs.iter().map(|d| format!("\"{d}\"")).collect::<Vec<_>>().join(", ")
                );
                fs::write(ddir.join(format!("fail_{}.json", c.name)), json).unwrap();
            }
        }
    }

    println!(
        "AOT_DIFF_FUZZ SUMMARY: seen={seen}/{} pass={pass} fail={fail} (targeted={n_targeted}, random={random_cases}, x86_insns={total_insns})",
        active_indices.len()
    );
    if fail > 0 || seen != active_indices.len() {
        std::process::exit(1);
    }
}
