use std::fs;
use std::process::Command;

use aot_llvm::{TranslateOptions, dump_superblock, lift_x86_snippet, translate_superblock_to_llvm_ir};

#[test]
fn test_m1_scalar_flag_div_gs_tso_and_loop() {
    // 1. `inc`/`dec` CF preservation:
    //    stc (f9); inc rax (48 ff c0); adc rdx, 0 (48 83 d2 00);
    //    clc (f8); dec rax (48 ff c8); adc rbx, 0 (48 83 d3 00); ret (c3)
    let code_inc_cf: &[u8] = &[
        0xf9, 0x48, 0xff, 0xc0, 0x48, 0x83, 0xd2, 0x00,
        0xf8, 0x48, 0xff, 0xc8, 0x48, 0x83, 0xd3, 0x00,
        0xc3,
    ];

    // 2. `DIV` 64-bit (requires ends_block splitting!):
    //    xor edx, edx (31 d2); mov rax, rcx (48 89 c8); div r8 (49 f7 f0); ret (c3)
    let code_div64: &[u8] = &[0x31, 0xd2, 0x48, 0x89, 0xc8, 0x49, 0xf7, 0xf0, 0xc3];

    // 3. `GS:[0x30]` TEB access:
    //    mov rax, gs:[0x30] (65 48 8b 04 25 30 00 00 00); ret (c3)
    let code_gs_teb: &[u8] = &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, 0xc3];

    // 4. Memory load+store (for HasVolatileMetadata == false TSO vs true Relaxed verification):
    //    mov rax, [rcx] (48 8b 01); mov [rdx], rax (48 89 02); ret (c3)
    let code_mem_tso: &[u8] = &[0x48, 0x8b, 0x01, 0x48, 0x89, 0x02, 0xc3];

    // 5. Multi-block loop with live backedge flags + `lock xadd`:
    //    loop: add rax, rcx (48 01 c8); sub rdx, 1 (48 83 ea 01); jnz loop (75 f6); ret (c3)
    let code_loop: &[u8] = &[0x48, 0x01, 0xc8, 0x48, 0x83, 0xea, 0x01, 0x75, 0xf7, 0xc3];

    let cases: [(&str, &[u8], bool); 6] = [
        ("c86_m1_inc_cf", code_inc_cf, false),
        ("c86_m1_div64", code_div64, false),
        ("c86_m1_gs_teb", code_gs_teb, false),
        ("c86_m1_mem_tso_strict", code_mem_tso, false),
        ("c86_m1_mem_tso_relaxed", code_mem_tso, true),
        ("c86_m1_loop_flags", code_loop, false),
    ];

    let out_dir_buf = std::env::temp_dir().join("c86_m1_objs");
    let out_dir = out_dir_buf.to_str().unwrap();
    fs::create_dir_all(out_dir).unwrap();
    let llvm_mingw = aot_llvm::toolchain::require_llvm_mingw(None).expect("CROSS86_LLVM_MINGW required");
    let objdump_path = aot_llvm::toolchain::llvm_mingw_tool(&llvm_mingw, "llvm-objdump").expect("llvm-objdump required");
    let objdump = objdump_path.to_str().unwrap();

    for (name, bytes, vol_meta) in cases {
        let sb = lift_x86_snippet(bytes, 0x14000_1000, vol_meta)
            .unwrap_or_else(|e| panic!("lift failed for {name}: {e}"));
        let ir = translate_superblock_to_llvm_ir(
            name,
            &sb,
            TranslateOptions {
                has_volatile_metadata: vol_meta,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| {
            eprintln!("SUPERBLOCK DUMP for {name}:\n{}", dump_superblock(&sb));
            panic!("translate failed for {name}: {e}");
        });

        let compiled = aot_llvm_sys::compile_ir(
            &ir,
            "arm64ec-pc-windows-msvc",
            "generic",
            "+lse",
            2,
        )
        .unwrap_or_else(|e| panic!("LLVM 21 compile failed for {name}: {e}\nIR:\n{ir}"));

        // Verify COFF-ARM64EC machine header (0xA641)
        let machine = u16::from_le_bytes([compiled.object_bytes[0], compiled.object_bytes[1]]);
        assert_eq!(machine, 0xA641, "{name}: expected COFF-ARM64EC 0xA641");

        let obj_path = format!("{out_dir}/{name}.obj");
        fs::write(&obj_path, &compiled.object_bytes).unwrap();

        let dis = Command::new(objdump)
            .args(["-d", &obj_path])
            .output()
            .expect("llvm-objdump");
        let dis_txt = String::from_utf8_lossy(&dis.stdout);
        println!("=== {name} (vol_meta={vol_meta}, {} B COFF-ARM64EC) ===\n{}", compiled.object_bytes.len(), dis_txt);

        // Explicitly assert TSO preservation when HasVolatileMetadata == false!
        if name == "c86_m1_mem_tso_strict" {
            assert!(
                dis_txt.contains("ldar") && dis_txt.contains("stlr"),
                "HasVolatileMetadata==false MUST emit ldar/stlr!\n{dis_txt}"
            );
        }
        if name == "c86_m1_mem_tso_relaxed" {
            assert!(
                !dis_txt.contains("ldar") && !dis_txt.contains("stlr"),
                "HasVolatileMetadata==true should relax to plain ldr/str!\n{dis_txt}"
            );
        }
    }
}
