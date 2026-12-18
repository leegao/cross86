use std::env;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-env-changed=CROSS86_LLVM21_DIR");
    let llvm_dir = env::var("CROSS86_LLVM21_DIR").unwrap_or_else(|_| {
        panic!(
            "CROSS86_LLVM21_DIR environment variable is required to build aot-llvm-sys \
             (point it to the prebuilt LLVM 21 directory containing include/ and lib/)"
        )
    });
    let llvm_inc = PathBuf::from(&llvm_dir).join("include");
    let llvm_lib = PathBuf::from(&llvm_dir).join("lib");
    assert!(
        llvm_inc.is_dir() && llvm_lib.is_dir(),
        "CROSS86_LLVM21_DIR='{}' does not contain include/ and lib/ directories",
        llvm_dir
    );

    let cpp_dir = manifest_dir.join("cpp");
    for f in [
        "llvm_bridge.h",
        "llvm_bridge.cpp",
        "cross86_passes.h",
        "cross86_passes.cpp",
        "glibc_c23_compat.c",
    ] {
        println!("cargo:rerun-if-changed={}", cpp_dir.join(f).display());
    }

    let bridge_obj = out_dir.join("llvm_bridge.o");
    let passes_obj = out_dir.join("cross86_passes.o");
    let compat_obj = out_dir.join("glibc_c23_compat.o");
    let bridge_lib = out_dir.join("libc86_llvm_bridge.a");

    for (src, obj) in [
        ("llvm_bridge.cpp", &bridge_obj),
        ("cross86_passes.cpp", &passes_obj),
    ] {
        let status = Command::new("g++")
            .args([
                "-std=c++20",
                "-O2",
                "-fno-exceptions",
                "-fno-rtti",
                "-fPIC",
                &format!("-I{}", llvm_inc.display()),
                "-c",
            ])
            .arg(cpp_dir.join(src))
            .arg("-o")
            .arg(obj)
            .status()
            .expect("failed to invoke g++");
        assert!(status.success(), "g++ failed compiling {src}");
    }

    let status = Command::new("gcc")
        .args(["-O2", "-fPIC", "-c"])
        .arg(cpp_dir.join("glibc_c23_compat.c"))
        .arg("-o")
        .arg(&compat_obj)
        .status()
        .expect("failed to invoke gcc");
    assert!(status.success(), "gcc failed compiling glibc_c23_compat.c");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&bridge_lib)
        .arg(&bridge_obj)
        .arg(&passes_obj)
        .arg(&compat_obj)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    let zstd_link = out_dir.join("libzstd.so");
    if !zstd_link.exists() {
        // INTENTIONAL: best-effort symlink for Debian Bookworm where libzstd.so.1 exists without libzstd.so
        let _ = symlink("/lib/x86_64-linux-gnu/libzstd.so.1", &zstd_link); // INTENTIONAL: symlink may already exist from prior build
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", llvm_lib.display());
    println!("cargo:rustc-link-lib=static=c86_llvm_bridge");

    let mut llvm_names: Vec<String> = Vec::new();
    let llvm_config = PathBuf::from(&llvm_dir).join("bin").join("llvm-config");
    if llvm_config.is_file() {
        let out = Command::new(&llvm_config)
            .args([
                "--link-static",
                "--libs",
                "aarch64",
                "core",
                "irreader",
                "passes",
                "asmparser",
                "support",
                "target",
                "targetparser",
                "mc",
                "bitwriter",
                "object",
                "analysis",
                "scalaropts",
                "ipo",
                "vectorize",
                "instcombine",
                "transformutils",
                "codegen",
                "selectiondag",
                "asmprinter",
                "globalisel",
                "mcdisassembler",
            ])
            .output();
        if let Ok(out) = out {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                for tok in stdout.split_whitespace() {
                    if let Some(lib) = tok.strip_prefix("-l") {
                        let static_candidate = llvm_lib.join(format!("lib{lib}.a"));
                        if static_candidate.is_file() {
                            llvm_names.push(lib.to_string());
                        }
                    }
                }
            }
        }
    }
    if llvm_names.is_empty() {
        llvm_names = fs::read_dir(&llvm_lib)
            .expect("failed to read LLVM lib dir")
            .map(|e| e.expect("failed to read entry in LLVM lib dir"))
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("libLLVM") && name.ends_with(".a") {
                    Some(name[3..name.len() - 2].to_string())
                } else {
                    None
                }
            })
            .collect();
        llvm_names.sort();
    }
    assert!(
        !llvm_names.is_empty(),
        "no libLLVM*.a static libraries found in {}",
        llvm_lib.display()
    );
    for name in &llvm_names {
        println!("cargo:rustc-link-lib=static:-bundle={name}");
    }

    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=z");
    println!("cargo:rustc-link-lib=dylib=zstd");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-lib=dylib=m");
}
