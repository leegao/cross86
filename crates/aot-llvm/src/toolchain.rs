//! Hermetic toolchain path resolution and version pinning (Phase 0.1).
//!
//! All external tool paths (`lld-link`, `llvm-objdump`, `clang`, `arm64ec-w64-mingw32-clang`,
//! `run_cross86_exe.sh`) resolve exclusively via CLI overrides or required environment variables
//! (`CROSS86_LLVM_MINGW`, `CROSS86_HANGOVER_RUNNER`). Missing variables fail loud immediately.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
pub struct ToolchainVersions {
    pub llvm_major: i32,
    pub llvm_version: String,
    pub lld_version: String,
}

/// Resolve a required directory or file path from an optional CLI override or environment variable.
pub fn require_path(cli_override: Option<&str>, env_var: &str, purpose: &str) -> Result<PathBuf, String> {
    let raw = match cli_override {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => std::env::var(env_var).map_err(|_| {
            format!(
                "missing required environment variable {env_var} (needed for {purpose}). \
                 Set {env_var} or pass the corresponding CLI flag."
            )
        })?,
    };
    let path = PathBuf::from(&raw);
    if !path.exists() {
        return Err(format!(
            "{env_var}='{raw}' (needed for {purpose}) does not exist on disk"
        ));
    }
    Ok(path)
}

/// Resolve the `llvm-mingw` root directory from `--llvm-mingw` or `CROSS86_LLVM_MINGW`.
pub fn require_llvm_mingw(cli_override: Option<&str>) -> Result<PathBuf, String> {
    let dir = require_path(
        cli_override,
        "CROSS86_LLVM_MINGW",
        "lld-link, llvm-objdump, and ARM64EC/x86_64 mingw clang",
    )?;
    if !dir.join("bin").is_dir() {
        return Err(format!(
            "CROSS86_LLVM_MINGW='{}' does not contain a bin/ directory",
            dir.display()
        ));
    }
    Ok(dir)
}

/// Resolve a specific executable inside `<CROSS86_LLVM_MINGW>/bin/<name>`.
pub fn llvm_mingw_tool(llvm_mingw_dir: &Path, tool_name: &str) -> Result<PathBuf, String> {
    let p = llvm_mingw_dir.join("bin").join(tool_name);
    if !p.is_file() {
        return Err(format!(
            "expected tool '{}' not found at '{}'",
            tool_name,
            p.display()
        ));
    }
    Ok(p)
}

/// Resolve the Wine Hangover runner script from `--hangover-runner` or `CROSS86_HANGOVER_RUNNER`.
pub fn require_hangover_runner(cli_override: Option<&str>) -> Result<PathBuf, String> {
    require_path(
        cli_override,
        "CROSS86_HANGOVER_RUNNER",
        "executing Windows x86-64 / ARM64EC binaries under Wine Hangover",
    )
}

/// Startup toolchain pin (Phase 0.1):
///   1. Asserts the statically linked LLVM in `aot-llvm-sys` is LLVM 21.x.
///   2. Asserts `lld-link` is present in `llvm_mingw_dir/bin` and exits 0 on `--version`.
pub fn verify_toolchain_versions(llvm_mingw_dir: &Path) -> Result<ToolchainVersions, String> {
    let llvm_major = aot_llvm_sys::llvm_version_major();
    let llvm_version = aot_llvm_sys::llvm_version_string();
    if llvm_major != 21 {
        return Err(format!(
            "toolchain version mismatch: linked LLVM is {llvm_version} (major={llvm_major}), expected LLVM 21.x"
        ));
    }
    let lld = llvm_mingw_tool(llvm_mingw_dir, "lld-link")?;
    let out = Command::new(&lld)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to execute '{} --version': {e}", lld.display()))?;
    if !out.status.success() {
        return Err(format!(
            "'{} --version' failed with status {}: {}",
            lld.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let lld_version = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if lld_version.is_empty() {
        return Err(format!(
            "'{} --version' returned empty version output",
            lld.display()
        ));
    }
    Ok(ToolchainVersions {
        llvm_major,
        llvm_version,
        lld_version,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_path_fails_loud_when_missing() {
        let err = require_path(None, "CROSS86_DEFINITELY_UNSET_VAR_XYZ", "unit test")
            .err()
            .expect("missing env var must return Err");
        assert!(
            err.contains("CROSS86_DEFINITELY_UNSET_VAR_XYZ"),
            "error must name missing env var: {err}"
        );
    }
}
