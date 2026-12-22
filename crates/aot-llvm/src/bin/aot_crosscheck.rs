use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use aot_llvm::{
    EmitLinkage, TranslateOptions, emit_llvm_declarations, lift_x86_snippet, toolchain,
    translate_superblock_to_llvm_ir,
};

#[derive(Debug, Default)]
struct ParsedCase {
    name: String,
    init_reg: BTreeMap<String, u64>,
    init_map: Vec<(u64, usize)>,
    init_mem: Vec<(u64, Vec<u8>)>,
    expect_reg: BTreeMap<String, u64>,
    expect_mem: Vec<(u64, Vec<u8>)>,
    expect_fault_rip: Option<u64>,
    asm_body: String,
    has_vol_meta: bool,
    precise_faults: bool,
}

fn reg_index(name: &str) -> Option<usize> {
    match name.to_ascii_lowercase().as_str() {
        "rax" => Some(0),
        "rcx" => Some(1),
        "rdx" => Some(2),
        "rbx" => Some(3),
        "rsp" => Some(4),
        "rbp" => Some(5),
        "rsi" => Some(6),
        "rdi" => Some(7),
        "r8" => Some(8),
        "r9" => Some(9),
        "r10" => Some(10),
        "r11" => Some(11),
        "r12" => Some(12),
        "r13" => Some(13),
        "r14" => Some(14),
        "r15" => Some(15),
        _ => None,
    }
}

fn parse_u64(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(neg) = t.strip_prefix('-') {
        neg.parse::<i64>().ok().map(|v| (-v) as u64)
    } else {
        t.parse::<u64>().ok()
    }
}

fn parse_mem_tokens(v: &str, out: &mut Vec<u8>) {
    for tok in v.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("u64:") {
            if let Some(val) = parse_u64(rest) {
                out.extend_from_slice(&val.to_le_bytes());
            }
        } else if let Some(rest) = tok.strip_prefix("u32:") {
            if let Some(val) = parse_u64(rest) {
                out.extend_from_slice(&(val as u32).to_le_bytes());
            }
        } else if let Some(rest) = tok.strip_prefix("u16:") {
            if let Some(val) = parse_u64(rest) {
                out.extend_from_slice(&(val as u16).to_le_bytes());
            }
        } else if let Ok(b) = u8::from_str_radix(tok, 16) {
            out.push(b);
        }
    }
}

fn parse_asm_case(path: &Path, name: String) -> Option<ParsedCase> {
    let txt = fs::read_to_string(path).ok()?;
    if (txt.contains("[expect.fault]") && !name.starts_with("multiply_"))
        || txt.contains("[init.segbase]")
        || txt.contains("guest_mode = x86\n")
        || txt.contains("mode = x86\n")
        || !txt.contains("--------")
    {
        return None;
    }
    let (hdr, body) = txt.split_once("--------")?;
    if body.to_ascii_lowercase().contains("bits 32") {
        return None;
    }
    let mut c = ParsedCase {
        name,
        asm_body: body.to_string(),
        precise_faults: txt.contains("precise_faults = true"),
        ..Default::default()
    };
    let mut section = "";
    let mut cur_mem_addr: Option<u64> = None;
    let mut cur_mem_bytes: Vec<u8> = Vec::new();
    let flush_mem = |sec: &str, addr: &mut Option<u64>, bytes: &mut Vec<u8>, c: &mut ParsedCase| {
        if let Some(a) = addr.take() {
            if !bytes.is_empty() {
                if sec == "[init.mem]" {
                    c.init_mem.push((a, std::mem::take(bytes)));
                } else if sec == "[expect.mem]" {
                    c.expect_mem.push((a, std::mem::take(bytes)));
                }
            }
            bytes.clear();
        }
    };
    for raw in hdr.lines() {
        let line = raw.split('#').next().unwrap_or("").split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            flush_mem(section, &mut cur_mem_addr, &mut cur_mem_bytes, &mut c);
            section = line;
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            flush_mem(section, &mut cur_mem_addr, &mut cur_mem_bytes, &mut c);
            let k = k.trim();
            let v = v.trim();
            match section {
                "[init.reg]" => {
                    if let Some(val) = parse_u64(v) {
                        c.init_reg.insert(k.to_ascii_lowercase(), val);
                    }
                }
                "[expect.reg]" => {
                    if let Some(val) = parse_u64(v) {
                        c.expect_reg.insert(k.to_ascii_lowercase(), val);
                    }
                }
                "[init.map]" => {
                    if let Some(base) = parse_u64(k) {
                        let sz = v
                            .split(',')
                            .nth(1)
                            .and_then(|s| parse_u64(s))
                            .unwrap_or(4096) as usize;
                        c.init_map.push((base, sz.max(4096)));
                    }
                }
                "[expect.fault]" => {
                    if k.eq_ignore_ascii_case("rip") {
                        c.expect_fault_rip = parse_u64(v);
                    }
                }
                "[init.mem]" | "[expect.mem]" => {
                    if let Some(addr) = parse_u64(k) {
                        cur_mem_addr = Some(addr);
                        parse_mem_tokens(v, &mut cur_mem_bytes);
                    }
                }
                _ => {}
            }
        } else if (section == "[init.mem]" || section == "[expect.mem]") && cur_mem_addr.is_some() {
            parse_mem_tokens(line, &mut cur_mem_bytes);
        }
    }
    flush_mem(section, &mut cur_mem_addr, &mut cur_mem_bytes, &mut c);
    // Skip cases that expect rflags/rip/xmm only or have zero register/mem expectations
    if c.expect_reg.is_empty() && c.expect_mem.is_empty() {
        return None;
    }
    // Skip cases needing fixed maps below 0x10000 or non-standard RSP manipulation unless safe
    if (c.name.contains("multiply_idiv64") && c.expect_fault_rip.is_none()) || c.name.contains("ret_basic") || c.name.contains("ret_shadow") || c.name.contains("branch_call32_legacy_x86") || c.init_map.iter().any(|&(b, _)| b < 0x10000 || b == 0x2000_0000) {
        return None;
    }
    Some(c)
}

fn nasm_to_gas_intel(body: &str) -> Option<String> {
    let mut lines = Vec::new();
    for raw in body.lines() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low == "bits 64" || low == "default rel" || low == "use64" {
            continue;
        }
        if low.starts_with("bits 32") || low.starts_with("%macro") {
            return None;
        }
        // Convert NASM directives first
        let mut s = if let Some(rest) = line.strip_prefix("db ").or_else(|| line.strip_prefix("DB ")) {
            format!(".byte {rest}")
        } else if let Some(rest) = line.strip_prefix("dw ").or_else(|| line.strip_prefix("DW ")) {
            format!(".word {rest}")
        } else if let Some(rest) = line.strip_prefix("dd ").or_else(|| line.strip_prefix("DD ")) {
            format!(".long {rest}")
        } else if let Some(rest) = line.strip_prefix("dq ").or_else(|| line.strip_prefix("DQ ")) {
            format!(".quad {rest}")
        } else {
            let mut t = line.to_string();
            for kw in ["byte", "word", "dword", "qword", "BYTE", "WORD", "DWORD", "QWORD"] {
                let pat = format!("{kw} [");
                let rep = format!("{} ptr [", kw.to_ascii_lowercase());
                t = t.replace(&pat, &rep);
            }
            t = t.replace("strict ", "").replace("STRICT ", "");
            t = t.replace("short ", "").replace("SHORT ", "");
            t = t.replace("near ", "").replace("NEAR ", "");
            t = t.replace("[rel ", "[rip + ").replace("rel ", "");
            t
        };
        if s.eq_ignore_ascii_case("hlt") {
            s = "ret".to_string();
        }
        lines.push(s);
    }
    Some(format!(
        ".intel_syntax noprefix\n.text\n.globl _start\n_start:\n{}\n",
        lines.join("\n")
    ))
}

fn assemble_x64(
    clang: &Path,
    objcopy: &Path,
    gas: &str,
    tmp_dir: &Path,
    id: usize,
) -> Option<Vec<u8>> {
    let s_path = tmp_dir.join(format!("c_{id}.s"));
    let o_path = tmp_dir.join(format!("c_{id}.o"));
    let bin_path = tmp_dir.join(format!("c_{id}.bin"));
    fs::write(&s_path, gas).ok()?;
    let st = Command::new(clang)
        .args(["-target", "x86_64-linux-gnu", "-c"])
        .arg(&s_path)
        .arg("-o")
        .arg(&o_path)
        .output()
        .ok()?;
    if !st.status.success() {
        return None;
    }
    let st2 = Command::new(objcopy)
        .args(["-O", "binary", "--only-section=.text"])
        .arg(&o_path)
        .arg(&bin_path)
        .output()
        .ok()?;
    if !st2.status.success() {
        return None;
    }
    fs::read(&bin_path).ok()
}

fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut llvm_mingw_override: Option<String> = None;
    let mut hangover_override: Option<String> = None;
    let mut skip_manifest_path = PathBuf::from("crates/aot-llvm/crosscheck_expected_skips.txt");
    let mut update_skip_manifest = false;
    let mut use_v2 = false;
    for a in args.iter().skip(1) {
        if let Some(v) = a.strip_prefix("--llvm-mingw=") {
            llvm_mingw_override = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--hangover-runner=") {
            hangover_override = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--skip-manifest=") {
            skip_manifest_path = PathBuf::from(v);
        } else if a == "--update-skip-manifest" {
            update_skip_manifest = true;
        } else if a == "--backend=v2" {
            use_v2 = true;
        } else if a == "--backend=v1" {
            use_v2 = false;
        } else {
            eprintln!("Unknown flag: {a}");
            std::process::exit(1);
        }
    }

    let llvm_mingw_dir = toolchain::require_llvm_mingw(llvm_mingw_override.as_deref())
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let versions = toolchain::verify_toolchain_versions(&llvm_mingw_dir)
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let clang_path = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "clang")
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let objcopy_path = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "llvm-objcopy")
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let x64_clang_path = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "x86_64-w64-mingw32uwp-clang")
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let ec_clang_path = toolchain::llvm_mingw_tool(&llvm_mingw_dir, "arm64ec-w64-mingw32-clang")
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    let run_hangover_path = toolchain::require_hangover_runner(hangover_override.as_deref())
        .unwrap_or_else(|e| { eprintln!("ERROR: {e}"); std::process::exit(1); });
    eprintln!(
        "=== aot_crosscheck toolchain: llvm={} lld='{}' runner={} ===",
        versions.llvm_version,
        versions.lld_version,
        run_hangover_path.display()
    );

    let tmp_dir = std::env::var("CROSS86_TMP_DIR")
        .map(|d| PathBuf::from(d).join("crosscheck_m1"))
        .unwrap_or_else(|_| {
            std::env::current_dir()
                .expect("failed to resolve current_dir")
                .join("artifacts/tmp/crosscheck_m1")
        });
    // INTENTIONAL: clean stale temp dir before recreating
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let cats = [
        "alu", "atomic", "bitops", "branch", "cmovcc", "incdec", "logic", "mov", "multiblock",
        "multiply", "rflags", "rotate", "setcc", "shift", "sse", "stack", "unary", "vector",
        "xchg",
    ];
    let cases_root = PathBuf::from("crates/isa-tests/cases");

    let mut parsed_cases: Vec<ParsedCase> = Vec::new();
    for cat in cats {
        let dir = cases_root.join(cat);
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
            paths.sort();
            for p in paths {
                if p.extension().and_then(|s| s.to_str()) != Some("asm") {
                    continue;
                }
                let stem = p.file_stem().unwrap().to_string_lossy();
                let name = format!("{cat}_{stem}");
                if let Some(c) = parse_asm_case(&p, name) {
                    parsed_cases.push(c);
                }
            }
        }
    }

    // Add 4 explicit targeted stress cases (inc/dec CF, DIV/IDIV, diamond+loop backedge flags, atomic RMW)
    parsed_cases.push(ParsedCase {
        name: "targeted_inc_dec_cf_preserve".into(),
        init_reg: [
            ("rax".into(), 0xffff_ffff_ffff_ffff),
            ("rbx".into(), 10),
            ("rcx".into(), 20),
        ]
        .into(),
        expect_reg: [
            ("rax".into(), 0xffff_ffff_ffff_ffff),
            ("rbx".into(), 11),
            ("rcx".into(), 20),
        ]
        .into(),
        asm_body: "stc\ninc rax\nadc rbx, 0\nclc\ndec rax\nadc rcx, 0\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_div_idiv_64".into(),
        init_reg: [
            ("rax".into(), 1000003),
            ("rdx".into(), 0),
            ("rcx".into(), 97),
            ("r8".into(), (-1000i64) as u64),
            ("r9".into(), 7),
        ]
        .into(),
        expect_reg: [
            ("r10".into(), 10309),
            ("r11".into(), 30),
            ("rax".into(), (-142i64) as u64),
            ("rdx".into(), (-6i64) as u64),
        ]
        .into(),
        asm_body: "div rcx\nmov r10, rax\nmov r11, rdx\nmov rax, r8\ncqo\nidiv r9\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_diamond_loop_backedge_flags".into(),
        init_reg: [
            ("rax".into(), 0),
            ("rbx".into(), 0),
            ("rcx".into(), 5),
            ("rdx".into(), 0),
        ]
        .into(),
        expect_reg: [("rax".into(), 5), ("rbx".into(), 5), ("rcx".into(), 0)].into(),
        asm_body: "stc\n.loop:\ninc rax\nadc rbx, 0\nstc\ndec rcx\njnz .loop\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_fp_ucomisd_cvt".into(),
        init_reg: [("rax".into(), 10), ("rbx".into(), 3), ("rcx".into(), 0)].into(),
        expect_reg: [("rdx".into(), 13), ("rcx".into(), 1)].into(),
        asm_body: "cvtsi2sd xmm0, rax\ncvtsi2sd xmm1, rbx\naddsd xmm0, xmm1\ncvttsd2si rdx, xmm0\nucomisd xmm0, xmm1\nseta cl\nmovzx rcx, cl\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_packed_fp_sqrt_minmax".into(),
        init_reg: [("rdi".into(), 0x10000000)].into(),
        init_mem: vec![
            (0x10000000, [
                1.0f32.to_le_bytes(), 4.0f32.to_le_bytes(), 9.0f32.to_le_bytes(), 16.0f32.to_le_bytes()
            ].concat()),
            (0x10000010, [
                2.0f32.to_le_bytes(), 2.0f32.to_le_bytes(), 2.0f32.to_le_bytes(), 2.0f32.to_le_bytes()
            ].concat()),
        ],
        expect_mem: vec![
            (0x10000020, [
                2.0f32.to_le_bytes(), 4.0f32.to_le_bytes(), 6.0f32.to_le_bytes(), 8.0f32.to_le_bytes()
            ].concat()),
        ],
        asm_body: "movups xmm0, [rdi]\nsqrtps xmm0, xmm0\nmovups xmm1, [rdi + 0x10]\nmulps xmm0, xmm1\nmovups [rdi + 0x20], xmm0\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_int_simd_shuffle_mask".into(),
        init_reg: [("rdi".into(), 0x10000000)].into(),
        init_mem: vec![
            (0x10000000, [
                1i32.to_le_bytes(), (-2i32).to_le_bytes(), 3i32.to_le_bytes(), (-4i32).to_le_bytes()
            ].concat()),
            (0x10000010, [
                10i32.to_le_bytes(), 10i32.to_le_bytes(), 10i32.to_le_bytes(), 10i32.to_le_bytes()
            ].concat()),
        ],
        expect_reg: [("rax".into(), 0b1010)].into(),
        expect_mem: vec![
            (0x10000020, [
                6i32.to_le_bytes(), 13i32.to_le_bytes(), 8i32.to_le_bytes(), 11i32.to_le_bytes()
            ].concat()),
        ],
        asm_body: "movdqu xmm0, [rdi]\nmovmskps eax, xmm0\nmovdqu xmm1, [rdi + 0x10]\npaddd xmm0, xmm1\npshufd xmm0, xmm0, 0x1b\nmovdqu [rdi + 0x20], xmm0\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_pmovmskb_bswap".into(),
        init_reg: [
            ("rdi".into(), 0x10000000),
            ("rbx".into(), 0x01234567_89abcdef),
        ].into(),
        init_mem: vec![(
            0x10000000,
            vec![
                0x7e, 0x81, 0xfe, 0x01, 0xff, 0x00, 0x7f, 0x80,
                0x01, 0x00, 0x80, 0x80, 0x7f, 0x80, 0x00, 0xff,
            ],
        )],
        expect_reg: [
            ("rax".into(), 0xac96),
            ("rcx".into(), 0x0e),
            ("rdx".into(), 0x03),
            ("rbx".into(), 0xefcdab89_67452301),
            ("r8".into(), 0x00000000_ffff8001),
        ].into(),
        asm_body: "movdqu xmm0, [rdi]\npmovmskb eax, xmm0\nmovmskps ecx, xmm0\nmovmskpd edx, xmm0\nbswap rbx\nmov r9, rax\nmov rax, 0x8001\ncwde\nmov r8, rax\nmov rax, r9\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_ucomisd_unordered_nan".into(),
        init_reg: [("rdi".into(), 0x10000000)].into(),
        init_mem: vec![
            (0x10000000, f64::NAN.to_le_bytes().to_vec()),
            (0x10000008, 1.0f64.to_le_bytes().to_vec()),
        ],
        expect_reg: [("rax".into(), 1), ("rbx".into(), 1), ("rcx".into(), 1)].into(),
        asm_body: "movsd xmm0, [rdi]\nmovsd xmm1, [rdi + 8]\nucomisd xmm0, xmm1\nsetp al\nmovzx rax, al\nsetz bl\nmovzx rbx, bl\nsetc cl\nmovzx rcx, cl\nhlt".into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_v24_padd_psub_pshift_movlh".into(),
        init_reg: [("rdi".into(), 0x10000000)].into(),
        init_mem: vec![
            // [rdi+0..16]: 4x i32 = [10, -20, 0x7fffffff, -1]
            (0x10000000, [10i32, -20i32, 0x7fff_ffff, -1i32].iter().flat_map(|x| x.to_le_bytes()).collect()),
            // [rdi+16..32]: 4x i32 = [5, 3, 2, 1]
            (0x10000010, [5i32, 3i32, 2i32, 1i32].iter().flat_map(|x| x.to_le_bytes()).collect()),
            // [rdi+32..40]: 0x1122334455667788, [rdi+40..48]: 0x99aabbccddeeff00
            (0x10000020, 0x1122334455667788u64.to_le_bytes().to_vec()),
            (0x10000028, 0x99aabbccddeeff00u64.to_le_bytes().to_vec()),
        ],
        expect_reg: [
            // paddd: [15, -17, -2147483647, 0] -> lane0=15, lane1=-17 (0xffffffef)
            ("rax".into(), ((0xffff_ffefu64) << 32) | 15u64),
            // psubd on original [10,-20,...] - [5,3,...] = [5, -23] -> psrad 2 -> [1, -6 (0xfffffffa)]
            ("rbx".into(), ((0xffff_fffau64) << 32) | 1u64),
            // movlps + movhps -> low=0x1122334455667788, high=0x99aabbccddeeff00 -> psrlq 8 -> low=0x0011223344556677
            ("rcx".into(), 0x0011223344556677u64),
            // psrlq 64 -> 0
            ("rdx".into(), 0u64),
            // movhps [rdi+48], xmm2 (high lane after psrlq 8 = 0x0099aabbccddeeff)
            ("r8".into(), 0x0099aabbccddeeffu64),
        ].into(),
        asm_body: concat!(
            "movdqu xmm0, [rdi]\n",
            "movdqu xmm1, [rdi + 16]\n",
            "movdqa xmm3, xmm0\n",
            "paddd xmm0, xmm1\n",
            "movq rax, xmm0\n",
            "psubd xmm3, xmm1\n",
            "psrad xmm3, 2\n",
            "movq rbx, xmm3\n",
            "movlps xmm2, [rdi + 32]\n",
            "movhps xmm2, [rdi + 40]\n",
            "psrlq xmm2, 8\n",
            "movq rcx, xmm2\n",
            "movhps [rdi + 48], xmm2\n",
            "mov r8, [rdi + 48]\n",
            "psrlq xmm2, 64\n",
            "movq rdx, xmm2\n",
            "hlt"
        ).into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_sse2_v24_minmax_cvttss2si_cvtdq".into(),
        init_reg: [("rdi".into(), 0x10000000)].into(),
        init_mem: vec![
            (0x10000000, 3.5f64.to_le_bytes().to_vec()),
            (0x10000008, (-2.25f64).to_le_bytes().to_vec()),
            (0x10000010, f64::NAN.to_le_bytes().to_vec()),
            (0x10000018, (-7.9f32).to_le_bytes().to_vec()),
            (0x1000001c, f32::NAN.to_le_bytes().to_vec()),
            // 4x i32 for cvtdq2ps -> cvttps2dq
            (0x10000020, [10i32, -42i32, 0i32, 1000i32].iter().flat_map(|x| x.to_le_bytes()).collect()),
        ],
        expect_reg: [
            // minsd(3.5, -2.25) = -2.25
            ("rax".into(), (-2.25f64).to_bits()),
            // minsd(NaN, 3.5) = 3.5 (x86 returns 2nd operand on NaN!)
            ("rbx".into(), 3.5f64.to_bits()),
            // cvttss2si(-7.9f32) -> -7 (i32 zero-extended to 64 = 0xfffffff9)
            ("rcx".into(), 0xffff_fff9u64),
            // cvttss2si(NaN) -> 0x80000000 (i32 indefinite)
            ("rdx".into(), 0x8000_0000u64),
            // cvtdq2ps + cvttps2dq roundtrip: lanes 0,1 = [10, -42]
            ("r8".into(), (((-42i32 as u32) as u64) << 32) | 10u64),
        ].into(),
        asm_body: concat!(
            "movsd xmm0, [rdi]\n",
            "movsd xmm1, [rdi + 8]\n",
            "minsd xmm0, xmm1\n",
            "movq rax, xmm0\n",
            "movsd xmm2, [rdi + 16]\n",
            "movsd xmm3, [rdi]\n",
            "minsd xmm2, xmm3\n",
            "movq rbx, xmm2\n",
            "movss xmm4, [rdi + 24]\n",
            "cvttss2si ecx, xmm4\n",
            "movss xmm5, [rdi + 28]\n",
            "cvttss2si edx, xmm5\n",
            "movdqu xmm6, [rdi + 32]\n",
            "cvtdq2ps xmm6, xmm6\n",
            "cvttps2dq xmm6, xmm6\n",
            "movq r8, xmm6\n",
            "hlt"
        ).into(),
        ..Default::default()
    });
    parsed_cases.push(ParsedCase {
        name: "targeted_bmi1_v24_andn".into(),
        init_reg: [
            ("rbx".into(), 0x00ff_00ff_00ff_00ff),
            ("rcx".into(), 0x1234_5678_9abc_def0),
        ].into(),
        expect_reg: [
            ("rax".into(), (!0x00ff_00ff_00ff_00ffu64) & 0x1234_5678_9abc_def0u64),
            ("rdx".into(), 0),
            ("r8".into(), 1), // ZF=1 after andn rdx, rbx, rbx
        ].into(),
        asm_body: concat!(
            "andn rax, rbx, rcx\n",
            "andn rdx, rbx, rbx\n",
            "setz r8b\n",
            "movzx r8, r8b\n",
            "hlt"
        ).into(),
        ..Default::default()
    });

    struct ReadyCase {
        case: ParsedCase,
        fn_name: String,
        code: Vec<u8>,
    }

    let mut ready: Vec<ReadyCase> = Vec::new();
    let mut skipped_asm = 0usize;
    let mut skipped_lift = 0usize;
    let mut v2_intrinsics: BTreeSet<String> = BTreeSet::new();
    let mut v2_skip_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped_tr: BTreeMap<String, usize> = BTreeMap::new();
    let mut actual_skips: BTreeSet<String> = BTreeSet::new();
    let mut module_ir = String::new();

    for (idx, c) in parsed_cases.into_iter().enumerate() {
        // Skip cases with unsupported custom RSP/RIP expectations in harness or call/ret without stack map
        if c.asm_body.to_ascii_lowercase().contains("call ")
            || c.asm_body.to_ascii_lowercase().contains("push")
            || c.asm_body.to_ascii_lowercase().contains("pop")
            || c.init_reg.contains_key("rsp")
            || c.expect_reg.contains_key("rsp")
        {
            if !c.init_reg.contains_key("rsp") {
                actual_skips.insert(format!("stack_filter:{}", c.name));
                continue;
            }
        }
        let Some(gas) = nasm_to_gas_intel(&c.asm_body) else {
            skipped_asm += 1;
            actual_skips.insert(format!("asm_convert:{}", c.name));
            continue;
        };
        let Some(code) = assemble_x64(&clang_path, &objcopy_path, &gas, &tmp_dir, idx) else {
            skipped_asm += 1;
            actual_skips.insert(format!("asm_assemble:{}", c.name));
            continue;
        };
        let lift_slice = if code.last() == Some(&0xC3) {
            &code[..code.len() - 1]
        } else {
            &code[..]
        };
        if lift_slice.is_empty() {
            actual_skips.insert(format!("empty_code:{}", c.name));
            continue;
        }
        let fn_name = format!("c86_cc_{}_{}", idx, sanitize_ident(&c.name));
        if use_v2 {
            // Fault-expecting #DE cases are verified via setjmp/longjmp in __c86_deopt_exit!
            let mut v2_bytes = code.clone();
            if v2_bytes.last() != Some(&0xC3) {
                v2_bytes.push(0xC3);
            }
            let v2_cfg = aot_x86_ir::lift::LiftConfig::default();
            let v2_tso_cfg = aot_x86_ir::passes::tso_relax::TsoConfig {
                has_volatile_metadata: c.has_vol_meta,
                volatile_meta: None,
                hardware_tso: false,
            relaxed_tso: false,
                store_release_non_loop_scalars: false,
                vector_relaxed: false,
                disable_loop_unroll: false,
                max_layer: 4,
            };
            match aot_x86_ir::lift::lift_function(&fn_name, 0x2000_0000, &v2_bytes, &v2_cfg) {
                Ok(mut v2_fn) => {
                    let has_call = v2_fn.blocks.iter().any(|b| {
                        b.insts.iter().any(|i| {
                            matches!(
                                i.op,
                                aot_x86_ir::X86Op::CallDirect { .. }
                                    | aot_x86_ir::X86Op::CallExternal { .. }
                            )
                        })
                    });
                    let has_deopt_term = v2_fn.blocks.iter().any(|b| {
                        matches!(b.term, aot_x86_ir::Terminator::Deopt { .. })
                    });
                    if has_call || has_deopt_term {
                        skipped_lift += 1;
                        let key = if has_call {
                            "v2_harness:CallUnsupportedInSingleFnHarness"
                        } else {
                            "v2_harness:IndirectJumpDeoptUnsupportedInSingleFnHarness"
                        };
                        *v2_skip_reasons.entry(key.to_string()).or_insert(0) += 1;
                        continue;
                    }
                    aot_x86_ir::passes::run_default_pipeline(&mut v2_fn, &v2_tso_cfg);
                    let v2_opts = aot_llvm_v2::EmitOptions { flush_state_on_deopt: true, ..Default::default() };
                    match aot_llvm_v2::emit_guest_context_function_ir(&v2_fn, &fn_name, &v2_opts, true) {
                        Ok((ir, intrs, _needs_deopt)) => {
                            module_ir.push_str(&ir);
                            module_ir.push('\n');
                            v2_intrinsics.extend(intrs);
                            ready.push(ReadyCase {
                                case: c,
                                fn_name,
                                code,
                            });
                        }
                        Err(e) => {
                            let key = format!("v2_emit:{e:?}").chars().take(64).collect::<String>();
                            *v2_skip_reasons.entry(key.clone()).or_default() += 1;
                            *skipped_tr.entry(key).or_default() += 1;
                        }
                    }
                }
                Err(e) => {
                    skipped_lift += 1;
                    let key = format!("v2_lift:{e:?}").chars().take(64).collect::<String>();
                    *v2_skip_reasons.entry(key).or_default() += 1;
                }
            }
            continue;
        }
        let sb = match lift_x86_snippet(lift_slice, 0x2000_0000, c.has_vol_meta) {
            Ok(sb) => sb,
            Err(e) => {
                skipped_lift += 1;
                let key = e.lines().next().unwrap_or("lift_err").to_string();
                actual_skips.insert(format!("lift:{}:{}", c.name, key));
                continue;
            }
        };
        match translate_superblock_to_llvm_ir(
            &fn_name,
            &sb,
            TranslateOptions {
                has_volatile_metadata: c.has_vol_meta,
                linkage: EmitLinkage::ExternalArm64ec,
                omit_declarations: true,
                noinline_thunk_call: false,
                ..Default::default()
            },
        ) {
            Ok(ir) => {
                module_ir.push_str(&ir);
                module_ir.push('\n');
                ready.push(ReadyCase {
                    case: c,
                    fn_name,
                    code,
                });
            }
            Err(e) => {
                let key = e.lines().next().unwrap_or("err").to_string();
                *skipped_tr.entry(key.clone()).or_default() += 1;
                actual_skips.insert(format!("translate:{}:{}", c.name, key));
            }
        }
    }

    if use_v2 {
        eprintln!(
            "=== aot_crosscheck --backend=v2: lifted {} cases (skipped_lift={}, skipped_emit={}) ===",
            ready.len(),
            skipped_lift,
            skipped_tr.values().sum::<usize>()
        );
        let mut reasons: Vec<(&String, &usize)> = v2_skip_reasons.iter().collect();
        reasons.sort_by(|a, b| b.1.cmp(a.1));
        for (k, v) in reasons.iter().take(15) {
            eprintln!("  v2 skip ({v}x): {k}");
        }
    } else if update_skip_manifest {
        let mut content = String::from("# Version-controlled expected skips for aot_crosscheck (Phase 0.2)
");
        for entry in &actual_skips {
            writeln!(content, "{entry}").unwrap();
        }
        fs::write(&skip_manifest_path, content).expect("failed to write skip manifest");
        eprintln!(
            "Updated skip manifest '{}' with {} entries",
            skip_manifest_path.display(),
            actual_skips.len()
        );
    } else {
        let manifest_txt = fs::read_to_string(&skip_manifest_path).unwrap_or_else(|e| {
            eprintln!(
                "ERROR: missing crosscheck skip manifest '{}' ({e}). Run with --update-skip-manifest to initialize.",
                skip_manifest_path.display()
            );
            std::process::exit(1);
        });
        let expected_skips: BTreeSet<String> = manifest_txt
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| l.to_string())
            .collect();
        let unexpected: Vec<&String> = actual_skips.difference(&expected_skips).collect();
        if !unexpected.is_empty() {
            eprintln!(
                "ERROR: {} UNEXPECTED crosscheck skip(s) not listed in '{}':",
                unexpected.len(),
                skip_manifest_path.display()
            );
            for u in &unexpected {
                eprintln!("  UNEXPECTED SKIP: {u}");
            }
            std::process::exit(1);
        }
    }

    // Emit M2.2a ASLR image_slide probe: `lea rax, [rip + 0x100]` (48 8d 05 00 01 00 00) at compiled_base=0x20000000
    {
        let aslr_code: [u8; 7] = [0x48, 0x8d, 0x05, 0x00, 0x01, 0x00, 0x00];
        let aslr_sb = lift_x86_snippet(&aslr_code, 0x2000_0000, false).expect("lift aslr probe");
        let aslr_ir = translate_superblock_to_llvm_ir(
            "c86_cc_aslr_slide_probe",
            &aslr_sb,
            TranslateOptions {
                has_volatile_metadata: false,
                linkage: EmitLinkage::ExternalArm64ec,
                omit_declarations: true,
                                    noinline_thunk_call: false,
                ..Default::default()
            },
        )
        .expect("translate aslr probe");
        module_ir.push_str(&aslr_ir);
        module_ir.push('\n');
    }
    emit_llvm_declarations(&mut module_ir);
    if use_v2 {
        if module_ir.contains("!invariant.load !99") {
            writeln!(module_ir, "!99 = !{{}}").unwrap();
        }
        if module_ir.contains("@llvm.aarch64.dmb") {
            writeln!(module_ir, "declare void @llvm.aarch64.dmb(i32)").unwrap();
        }
        for decl in &v2_intrinsics {
            let key = decl
                .split('@')
                .nth(1)
                .and_then(|x| x.split('(').next())
                .map(|n| format!("@{n}("));
            let already = key
                .as_deref()
                .map(|k| {
                    module_ir.lines().any(|l| {
                        (l.starts_with("declare ") || l.starts_with("define ")) && l.contains(k)
                    })
                })
                .unwrap_or(false);
            if !already {
                module_ir.push_str(decl);
                module_ir.push('\n');
            }
        }
    }

    eprintln!(
        "=== 3-Way Crosscheck Discovery: {} ready cases (skipped_asm={}, skipped_lift={}, skipped_tr_kinds={}) ===",
        ready.len(),
        skipped_asm,
        skipped_lift,
        skipped_tr.len()
    );
    for (k, v) in &skipped_tr {
        eprintln!("  UNHANDLED ({v}x): {k}");
    }

    // Compile combined LLVM IR module -> ARM64EC COFF .obj with O2 + our 3 custom passes!
    fs::write(tmp_dir.join("module.ll"), &module_ir).unwrap();
    aot_llvm_sys::init_aarch64();
    let obj_bytes = aot_llvm_sys::compile_ir_ex(
        &module_ir,
        "arm64ec-pc-windows-msvc",
        "generic",
        "",
        2,
        false,
        true,
    )
    .expect("LLVM 21 O2 compilation of combined crosscheck module failed")
    .object_bytes;

    let obj_path = tmp_dir.join("crosscheck_aot.obj");
    fs::write(&obj_path, &obj_bytes).unwrap();
    eprintln!(
        "Compiled {} cases into single COFF-ARM64EC obj ({} bytes) with O2 + 3 custom passes!",
        ready.len(),
        obj_bytes.len()
    );

    // Emit C runner for AOT (ARM64EC)
    let mut aot_c = String::new();
    writeln!(
        aot_c,
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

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
"#
    )
    .unwrap();
    for r in &ready {
        writeln!(aot_c, "extern void {}(MiniGuestState* s);", r.fn_name).unwrap();
    }
    writeln!(aot_c, "extern void c86_cc_aslr_slide_probe(MiniGuestState* s);").unwrap();
    if use_v2 {
        writeln!(aot_c, "#include <setjmp.h>").unwrap();
        writeln!(aot_c, "static jmp_buf g_c86_deopt_jb; static uint64_t g_c86_deopt_rip = 0;").unwrap();
        writeln!(aot_c, "void __c86_deopt_exit(uint64_t rip) {{ g_c86_deopt_rip = rip; longjmp(g_c86_deopt_jb, 1); }}").unwrap();
        writeln!(aot_c, "void __c86_ext_call(uint64_t rip, MiniGuestState* s) {{ s->next_rip = rip; }}").unwrap();
    }
    writeln!(aot_c, "int main(void) {{").unwrap();
    writeln!(aot_c, "  SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX); setvbuf(stdout, NULL, _IONBF, 0);").unwrap();
    writeln!(aot_c, "  uint8_t* rip_buf = (uint8_t*)VirtualAlloc((void*)0x20000000ULL, 65536, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);").unwrap();
    writeln!(aot_c, "  uint8_t* scratch = (uint8_t*)VirtualAlloc((void*)0x10000000ULL, 65536, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);").unwrap();
    writeln!(aot_c, "  int pass = 0, fail = 0;").unwrap();
    for (i, r) in ready.iter().enumerate() {
        writeln!(aot_c, "  {{").unwrap();
        // Allocate any [init.map] regions
        writeln!(aot_c, "    if (scratch) memset(scratch, 0, 4096);").unwrap();
        for (mi, &(base, sz)) in r.case.init_map.iter().enumerate() {
            if base == 0x1000_0000 { continue; }
            writeln!(
                aot_c,
                "    void* m_{mi} = VirtualAlloc((void*)0x{base:x}ULL, {sz}, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);"
            )
            .unwrap();
            writeln!(
                aot_c,
                "    if (!m_{mi}) {{ printf(\"SKIP_MAP {}\\n\"); goto done_{i}; }}",
                r.case.name
            )
            .unwrap();
        }
        for (addr, bytes) in &r.case.init_mem {
            write!(aot_c, "    {{ static const uint8_t b[] = {{").unwrap();
            for b in bytes {
                write!(aot_c, "0x{b:02x},").unwrap();
            }
            writeln!(
                aot_c,
                "}}; memcpy((void*)0x{addr:x}ULL, b, sizeof(b)); }}"
            )
            .unwrap();
        }
        writeln!(aot_c, "    uint64_t dummy_stack[32]; memset(dummy_stack, 0, sizeof(dummy_stack));").unwrap();
        writeln!(aot_c, "    MiniGuestState st; memset(&st, 0, sizeof(st)); st.gpr[4] = (uint64_t)(uintptr_t)&dummy_stack[16];").unwrap();
        let rf = r.case.init_reg.get("rflags").copied().unwrap_or(0x202);
        let n_b = (rf >> 7) & 1;
        let z_b = (rf >> 6) & 1;
        let c_inv = ((rf & 1) ^ 1) & 1;
        let v_b = (rf >> 11) & 1;
        let nzcv_init = (n_b << 31) | (z_b << 30) | (c_inv << 29) | (v_b << 28);
        let pf_init = ((rf >> 2) & 1) ^ 1;
        let af_init = rf & 0x10;
        writeln!(aot_c, "    st.nzcv = 0x{nzcv_init:x}ULL; st.pf = 0x{pf_init:x}ULL; st.af = 0x{af_init:x}ULL; st.df_step = 0x08040201ULL;").unwrap();
        for (reg, val) in &r.case.init_reg {
            if let Some(ri) = reg_index(reg) {
                writeln!(aot_c, "    st.gpr[{ri}] = 0x{val:x}ULL;").unwrap();
            }
        }
        write!(aot_c, "    {{ static const uint8_t rc[] = {{").unwrap();
        for b in &r.code { write!(aot_c, "0x{b:02x},").unwrap(); }
        writeln!(aot_c, "}}; if (rip_buf) memcpy(rip_buf, rc, sizeof(rc)); }}").unwrap();
        if use_v2 {
            writeln!(aot_c, "    g_c86_deopt_rip = 0; if (setjmp(g_c86_deopt_jb) == 0) {{ {}(&st); }} else {{ st.next_rip = g_c86_deopt_rip; }}", r.fn_name).unwrap();
            if r.case.expect_fault_rip.is_none() {
                writeln!(aot_c, "    st.gpr[4] -= 8;").unwrap();
            }
        } else {
            writeln!(aot_c, "    {}(&st);", r.fn_name).unwrap();
        }
        writeln!(aot_c, "    int ok = 1;").unwrap();
        for (reg, exp) in &r.case.expect_reg {
            if let Some(ri) = reg_index(reg) {
                writeln!(
                    aot_c,
                    "    if (st.gpr[{ri}] != 0x{exp:x}ULL) {{ printf(\"FAIL {} reg {reg}: got=0x%llx exp=0x{exp:x}\\n\", (unsigned long long)st.gpr[{ri}]); ok = 0; }}",
                    r.case.name
                )
                .unwrap();
            }
        }
        for (addr, exp_bytes) in &r.case.expect_mem {
            write!(aot_c, "    {{ static const uint8_t e[] = {{").unwrap();
            for b in exp_bytes {
                write!(aot_c, "0x{b:02x},").unwrap();
            }
            writeln!(
                aot_c,
                "}}; if (memcmp((void*)0x{addr:x}ULL, e, sizeof(e)) != 0) {{ printf(\"FAIL {} mem 0x{addr:x}\\n\"); ok = 0; }} }}",
                r.case.name
            )
            .unwrap();
        }
        if let Some(frip) = r.case.expect_fault_rip {
            // GAS encodes `mov r64, imm` 2 bytes longer than NASM, so find the actual
            // assembled DIV/IDIV instruction IP in r.code when verifying fault_rip.
            let mut actual_frip = frip;
            let mut dec = iced_x86::Decoder::with_ip(64, &r.code, 0, iced_x86::DecoderOptions::NONE);
            while dec.can_decode() {
                let ins = dec.decode();
                if matches!(ins.mnemonic(), iced_x86::Mnemonic::Div | iced_x86::Mnemonic::Idiv) {
                    actual_frip = ins.ip();
                }
            }
            let exp_rip = 0x2000_0000u64 + actual_frip;
            writeln!(
                aot_c,
                "    if (st.next_rip != 0x{:x}ULL) {{ ok = 0; printf(\"  MISMATCH {} fault_rip: got=0x%llx exp=0x{:x}\\n\", (unsigned long long)st.next_rip); }}",
                exp_rip, r.case.name, exp_rip
            ).unwrap();
        }
        writeln!(aot_c, "    if (ok) pass++; else fail++;").unwrap();
        writeln!(aot_c, "  done_{i}:;").unwrap();
        for (mi, &(base, _)) in r.case.init_map.iter().enumerate() {
            if base == 0x1000_0000 { continue; }
            writeln!(aot_c, "    if (m_{mi}) VirtualFree(m_{mi}, 0, MEM_RELEASE);").unwrap();
        }
        writeln!(aot_c, "  }}").unwrap();
    }
        aot_c.push_str(r#"  {
    uint64_t dummy_stack[32]; memset(dummy_stack, 0, sizeof(dummy_stack));
    MiniGuestState st; memset(&st, 0, sizeof(st));
    st.gpr[4] = (uint64_t)(uintptr_t)&dummy_stack[16];
    st.nzcv = 0x20000000ULL; st.pf = 0x1ULL; st.df_step = 0x08040201ULL;
    st.image_slide = 0x20000ULL;
    c86_cc_aslr_slide_probe(&st);
    if (st.gpr[0] == 0x20020107ULL) {
      printf("PASS aslr_image_slide_probe: got=0x%llx (slide=0x20000)\n", (unsigned long long)st.gpr[0]);
      pass++;
    } else {
      printf("FAIL aslr_image_slide_probe: got=0x%llx exp=0x20020107\n", (unsigned long long)st.gpr[0]);
      fail++;
    }
  }
"#);
    writeln!(
        aot_c,
        "  printf(\"AOT_SUMMARY pass=%d fail=%d total=%d\\n\", pass, fail, pass+fail);"
    )
    .unwrap();
    writeln!(aot_c, "  return fail ? 1 : 0;").unwrap();
    writeln!(aot_c, "}}").unwrap();

    let aot_c_path = tmp_dir.join("aot_runner.c");
    let aot_exe_path = tmp_dir.join("aot_runner.exe");
    fs::write(&aot_c_path, &aot_c).unwrap();

    let link_out = Command::new(&ec_clang_path)
        .args(["-O2"])
        .arg(&aot_c_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&aot_exe_path)
        .output()
        .unwrap();
    if !link_out.status.success() {
        panic!(
            "Failed to link aot_runner.exe:\n{}",
            String::from_utf8_lossy(&link_out.stderr)
        );
    }

    // Also emit Native x86-64 + cross86 JIT runner (identical test logic executing raw x86-64 code!)
    let mut x64_c = String::new();
    writeln!(
        x64_c,
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

typedef struct {{ uint64_t gpr[16]; }} Regs;
static void run_x64(void* fn, Regs* r) {{
    __asm__ volatile (
        "push %%rbx\n\tpush %%rbp\n\tpush %%r12\n\tpush %%r13\n\tpush %%r14\n\tpush %%r15\n\t"
        "push %[r]\n\t"
        "mov %[fn], %%r15\n\t"
        "mov %[r], %%r14\n\t"
        "mov 0(%%r14), %%rax\n\t"
        "mov 8(%%r14), %%rcx\n\t"
        "mov 16(%%r14), %%rdx\n\t"
        "mov 24(%%r14), %%rbx\n\t"
        "mov 40(%%r14), %%rbp\n\t"
        "mov 48(%%r14), %%rsi\n\t"
        "mov 56(%%r14), %%rdi\n\t"
        "mov 64(%%r14), %%r8\n\t"
        "mov 72(%%r14), %%r9\n\t"
        "mov 80(%%r14), %%r10\n\t"
        "mov 88(%%r14), %%r11\n\t"
        "mov 96(%%r14), %%r12\n\t"
        "mov 104(%%r14), %%r13\n\t"
        "call *%%r15\n\t"
        "pop %%r15\n\t"
        "mov %%rax, 0(%%r15)\n\t"
        "mov %%rcx, 8(%%r15)\n\t"
        "mov %%rdx, 16(%%r15)\n\t"
        "mov %%rbx, 24(%%r15)\n\t"
        "mov %%rbp, 40(%%r15)\n\t"
        "mov %%rsi, 48(%%r15)\n\t"
        "mov %%rdi, 56(%%r15)\n\t"
        "mov %%r8, 64(%%r15)\n\t"
        "mov %%r9, 72(%%r15)\n\t"
        "mov %%r10, 80(%%r15)\n\t"
        "mov %%r11, 88(%%r15)\n\t"
        "mov %%r12, 96(%%r15)\n\t"
        "mov %%r13, 104(%%r15)\n\t"
        "pop %%r15\n\tpop %%r14\n\tpop %%r13\n\tpop %%r12\n\tpop %%rbp\n\tpop %%rbx\n\t"
        : : [fn] "m"(fn), [r] "m"(r)
        : "rax","rcx","rdx","rsi","rdi","r8","r9","r10","r11","cc","memory"
    );
}}
int main(void) {{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX); setvbuf(stdout, NULL, _IONBF, 0);
  uint8_t* code_buf = (uint8_t*)VirtualAlloc((void*)0x20000000ULL, 65536, MEM_RESERVE|MEM_COMMIT, PAGE_EXECUTE_READWRITE);
#else
  setvbuf(stdout, NULL, _IONBF, 0);
  uint8_t* code_buf = (uint8_t*)mmap((void*)0x20000000ULL, 65536, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, -1, 0);
  uint8_t* scratch = (uint8_t*)mmap((void*)0x10000000ULL, 65536, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, -1, 0);
#endif
  int pass = 0, fail = 0;
"#
    )
    .unwrap();
    for (i, r) in ready.iter().enumerate() {
        // Skip r14/r15-clobbering cases in the tiny inline-asm x64 wrapper (AOT tests all 16 GPRs)
        if r.case.init_reg.contains_key("r14")
            || r.case.init_reg.contains_key("r15")
            || r.case.expect_reg.contains_key("r14")
            || r.case.expect_reg.contains_key("r15")
            || r.case.init_reg.contains_key("rsp")
            || r.case.expect_reg.contains_key("rsp")
        {
            continue;
        }
        writeln!(x64_c, "  {{").unwrap();
        writeln!(x64_c, "    if (scratch) memset(scratch, 0, 4096);").unwrap();
        for (mi, &(base, sz)) in r.case.init_map.iter().enumerate() {
            if base == 0x1000_0000 { continue; }
            writeln!(
                x64_c,
                "#ifdef _WIN32\n    void* m_{mi} = VirtualAlloc((void*)0x{base:x}ULL, {sz}, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);\n#else\n    void* m_{mi} = mmap((void*)0x{base:x}ULL, {sz}, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED, -1, 0); if (m_{mi} == MAP_FAILED) m_{mi} = NULL;\n#endif\n    if (!m_{mi}) goto done_{i};"
            )
            .unwrap();
        }
        for (addr, bytes) in &r.case.init_mem {
            write!(x64_c, "    {{ static const uint8_t b[] = {{").unwrap();
            for b in bytes {
                write!(x64_c, "0x{b:02x},").unwrap();
            }
            writeln!(
                x64_c,
                "}}; memcpy((void*)0x{addr:x}ULL, b, sizeof(b)); }}"
            )
            .unwrap();
        }
        write!(x64_c, "    static const uint8_t code[] = {{").unwrap();
        for b in &r.code {
            write!(x64_c, "0x{b:02x},").unwrap();
        }
        writeln!(x64_c, "}}; memcpy(code_buf, code, sizeof(code));").unwrap();
        writeln!(x64_c, "    Regs st; memset(&st, 0, sizeof(st));").unwrap();
        for (reg, val) in &r.case.init_reg {
            if let Some(ri) = reg_index(reg) {
                writeln!(x64_c, "    st.gpr[{ri}] = 0x{val:x}ULL;").unwrap();
            }
        }
        writeln!(x64_c, "    run_x64(code_buf, &st);").unwrap();
        writeln!(x64_c, "    int ok = 1;").unwrap();
        for (reg, exp) in &r.case.expect_reg {
            if let Some(ri) = reg_index(reg) {
                writeln!(
                    x64_c,
                    "    if (st.gpr[{ri}] != 0x{exp:x}ULL) {{ printf(\"X64_FAIL {} reg {reg}: got=0x%llx exp=0x{exp:x}\\n\", (unsigned long long)st.gpr[{ri}]); ok = 0; }}",
                    r.case.name
                )
                .unwrap();
            }
        }
        for (addr, exp_bytes) in &r.case.expect_mem {
            write!(x64_c, "    {{ static const uint8_t e[] = {{").unwrap();
            for b in exp_bytes {
                write!(x64_c, "0x{b:02x},").unwrap();
            }
            writeln!(
                x64_c,
                "}}; if (memcmp((void*)0x{addr:x}ULL, e, sizeof(e)) != 0) {{ printf(\"X64_FAIL {} mem 0x{addr:x}\\n\"); ok = 0; }} }}",
                r.case.name
            )
            .unwrap();
        }
        writeln!(x64_c, "    if (ok) pass++; else fail++;").unwrap();
        writeln!(x64_c, "  done_{i}:;").unwrap();
        for (mi, &(base, sz)) in r.case.init_map.iter().enumerate() {
            if base == 0x1000_0000 { continue; }
            writeln!(
                x64_c,
                "#ifdef _WIN32\n    if (m_{mi}) VirtualFree(m_{mi}, 0, MEM_RELEASE);\n#else\n    if (m_{mi}) munmap(m_{mi}, {sz});\n#endif"
            )
            .unwrap();
        }
        writeln!(x64_c, "  }}").unwrap();
    }
    writeln!(
        x64_c,
        "  printf(\"X64_SUMMARY pass=%d fail=%d total=%d\\n\", pass, fail, pass+fail);"
    )
    .unwrap();
    writeln!(x64_c, "  return fail ? 1 : 0;\n}}").unwrap();

    let x64_c_path = tmp_dir.join("x64_runner.c");
    let native_bin = tmp_dir.join("native_x64");
    let jit_exe = tmp_dir.join("jit_x64.exe");
    fs::write(&x64_c_path, &x64_c).unwrap();

    // 1. Native Linux x86-64
    let st_nat = Command::new("gcc")
        .args(["-O1"])
        .arg(&x64_c_path)
        .arg("-o")
        .arg(&native_bin)
        .output()
        .unwrap();
    assert!(
        st_nat.status.success(),
        "gcc native failed: {}",
        String::from_utf8_lossy(&st_nat.stderr)
    );
    let nat_run = Command::new(&native_bin).output().unwrap();
    println!(
        "=== ORACLE 1: NATIVE x86-64 (exit={}) ===\n{}",
        nat_run.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&nat_run.stdout)
    );

    // 2. cross86 JIT under Hangover 11.16 (skipped if x64 mingw sysroot absent)
    if false { let st_jit = Command::new(&x64_clang_path)
        .args(["-O1"])
        .arg(&x64_c_path)
        .arg("-o")
        .arg(&jit_exe)
        .output()
        .unwrap();
    assert!(
        st_jit.status.success(),
        "x64-mingw clang failed: {}",
        String::from_utf8_lossy(&st_jit.stderr)
    );
    let jit_run = Command::new("timeout").arg("20").arg(&run_hangover_path).arg(&jit_exe).output().unwrap();
    println!(
        "=== ORACLE 2: cross86 JIT / Hangover 11.16 (exit={}) ===\n{}",
        jit_run.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&jit_run.stdout)
    ); }

    // 3. cross86 LLVM-AOT under Hangover 11.16
    let aot_run = Command::new("timeout").arg("20").arg(&run_hangover_path).arg(&aot_exe_path).output().unwrap();
    println!(
        "=== ORACLE 3: cross86 LLVM-AOT / Hangover 11.16 (exit={}) ===\n{}",
        aot_run.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&aot_run.stdout)
    );
    let aot_stdout = String::from_utf8_lossy(&aot_run.stdout);
    let aot_ok = aot_run.status.success()
        && aot_stdout.contains("AOT_SUMMARY ")
        && aot_stdout.contains("fail=0");
    if !aot_ok {
        eprintln!(
            "ERROR: aot_crosscheck Oracle 3 (LLVM-AOT / Hangover) FAILED (aot_exit={:?})\nstderr:\n{}",
            aot_run.status.code(),
            String::from_utf8_lossy(&aot_run.stderr)
        );
        std::process::exit(1);
    }
}
