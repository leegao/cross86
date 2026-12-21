//! Target ISA profiles and `.c86meta` global ISA feature bitmasks (Checkpoint v30 Phase 1).
//!
//! Centralizes the mapping between user-facing `--target-profile=<name>` CLI flags,
//! LLVM AArch64 subtarget feature strings (`-mattr`), and the `.c86meta` header
//! `flags: u32` bitmask checked by `frontend-arm64ec::aot_loader` before executing
//! any AOT instruction.
//!
//! ABI compatibility:
//! - Bits 0 and 1 preserve the existing v1/v2 `.c86meta` header meanings
//!   (`VOLATILE_META` and `REQUIRES_RCPC2`).
//! - Pre-v30 `.aot.dll` binaries have `flags & C86_GLOBAL_ISA_REQUIRED_MASK == 0`
//!   (or only `REQUIRES_RCPC2`), so older binaries continue to load without any
//!   version bump.

/// PE binary carries ARM64EC Volatile Metadata (Layer-1 TSO relaxation active).
pub const C86_GLOBAL_FLAG_VOLATILE_META: u32 = 1 << 0;

/// `.aot.dll` emits ARMv8.4-A `FEAT_LRCPC2` instructions (`ldapur` / `stlur`).
pub const C86_GLOBAL_FLAG_REQUIRES_RCPC2: u32 = 1 << 1;

/// `.aot.dll` emits ARMv8.1-A `FEAT_LSE` atomic instructions (`ldaddal`, `casal`, `swpal`).
pub const C86_GLOBAL_FLAG_REQUIRES_LSE: u32 = 1 << 2;

/// `.aot.dll` relies on ARMv8.4-A `FEAT_LSE2` single-copy unaligned atomicity.
pub const C86_GLOBAL_FLAG_REQUIRES_LSE2: u32 = 1 << 3;

/// `.aot.dll` emits ARMv8.9-A / ARMv9.4-A `FEAT_LRCPC3` instructions (post-index/SIMD acquire-release).
pub const C86_GLOBAL_FLAG_REQUIRES_RCPC3: u32 = 1 << 4;

/// `.aot.dll` emits ARMv8.3-A `FEAT_LRCPC` instructions (`ldapr`).
pub const C86_GLOBAL_FLAG_REQUIRES_RCPC: u32 = 1 << 5;

/// Informational bit: `.aot.dll` was compiled with `--tso-mode=relaxed`.
/// Does NOT require any host ISA extension.
pub const C86_GLOBAL_FLAG_TSO_RELAXED: u32 = 1 << 6;

/// Informational bit: `.aot.dll` carries a `.c86st` single-threaded dual-version table
/// (Phase 5 / Tier 7). Older loaders ignore `.c86st` and safely execute `_tso` entries.
pub const C86_GLOBAL_FLAG_TSO_DUAL_ST: u32 = 1 << 7;

/// Mask of all `.c86meta` header flag bits that represent mandatory host ARM64 ISA extensions.
/// The runtime loader MUST verify `(header.flags & MASK) & !host_isa == 0` before running AOT code.
pub const C86_GLOBAL_ISA_REQUIRED_MASK: u32 = C86_GLOBAL_FLAG_REQUIRES_RCPC
    | C86_GLOBAL_FLAG_REQUIRES_RCPC2
    | C86_GLOBAL_FLAG_REQUIRES_RCPC3
    | C86_GLOBAL_FLAG_REQUIRES_LSE
    | C86_GLOBAL_FLAG_REQUIRES_LSE2;

/// Named target CPU/ISA profiles for `cross86_aot --target-profile=<name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetProfile {
    /// Portable ARMv8.0-A baseline (safe on every ARM64 host, including QEMU without RCPC2).
    #[default]
    Generic,
    /// Android 2020+ flagship/midrange baseline (Snapdragon 865 / Dimensity 1000 / Tensor G1+):
    /// ARMv8.2-A + `FEAT_LSE` + `FEAT_LRCPC` + `FEAT_LRCPC2`.
    Android2020,
    /// Android 2022+ / ARMv8.4-A server baseline (Snapdragon 8 Gen 1+, Tensor G2+,
    /// Neoverse N1/N2 / `ubuntu-24.04-arm`):
    /// ARMv8.4-A + `FEAT_LSE` + `FEAT_LSE2` + `FEAT_LRCPC` + `FEAT_LRCPC2` (no `FEAT_LRCPC3`).
    Android2022,
    /// Android 2024+ flagship baseline (Snapdragon 8 Gen 3 / 8 Elite / Dimensity 9300+):
    /// ARMv9.2-A + `FEAT_LSE` + `FEAT_LSE2` + `FEAT_LRCPC` + `FEAT_LRCPC2` + `FEAT_LRCPC3`.
    Android2024,
}

/// Resolved LLVM subtarget features and `.c86meta` header requirements for a compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTargetIsa {
    pub profile: TargetProfile,
    /// Comma-separated LLVM AArch64 `-mattr` string (empty string for generic ARMv8.0-A).
    pub llvm_features: &'static str,
    /// Mandatory host ISA bits to OR into `C86MetaHeader.flags`.
    pub required_meta_flags: u32,
    /// Whether Layer-5 RCPC2 (`ldapur`/`stlur`) emission is enabled.
    pub enable_rcpc2: bool,
}

impl TargetProfile {
    /// Parse a `--target-profile=<value>` CLI argument.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "generic" | "armv8.0" | "baseline" => Ok(Self::Generic),
            "android-2020" | "android2020" => Ok(Self::Android2020),
            "android-2022" | "android2022" => Ok(Self::Android2022),
            "android-2024" | "android2024" => Ok(Self::Android2024),
            _ => Err(format!(
                "invalid --target-profile='{raw}' (expected generic|android-2020|android-2022|android-2024)"
            )),
        }
    }

    /// Canonical lowercase CLI name for logging and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Android2020 => "android-2020",
            Self::Android2022 => "android-2022",
            Self::Android2024 => "android-2024",
        }
    }

    /// Resolve concrete LLVM feature flags and `.c86meta` ISA requirement bits.
    ///
    /// When `self` is `Generic`, preserves legacy `--rcpc2` / Layer-5 auto-probe behavior.
    /// Named Android profiles unconditionally enable their documented ISA extensions and
    /// record every required bit in `required_meta_flags` so older hosts safely reject
    /// the `.aot.dll` instead of faulting with `SIGILL`.
    pub fn resolve(
        self,
        explicit_rcpc2: bool,
        host_supports_rcpc2: bool,
        tso_max_layer: u8,
    ) -> ResolvedTargetIsa {
        match self {
            Self::Generic => {
                let rcpc2 = explicit_rcpc2 || (tso_max_layer >= 5 && host_supports_rcpc2);
                if rcpc2 {
                    ResolvedTargetIsa {
                        profile: self,
                        llvm_features: "+rcpc-immo",
                        required_meta_flags: C86_GLOBAL_FLAG_REQUIRES_RCPC2,
                        enable_rcpc2: true,
                    }
                } else {
                    ResolvedTargetIsa {
                        profile: self,
                        llvm_features: "",
                        required_meta_flags: 0,
                        enable_rcpc2: false,
                    }
                }
            }
            Self::Android2020 => ResolvedTargetIsa {
                profile: self,
                llvm_features: "+lse,+rcpc,+rcpc-immo",
                required_meta_flags: C86_GLOBAL_FLAG_REQUIRES_LSE
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC2,
                enable_rcpc2: true,
            },
            Self::Android2022 => ResolvedTargetIsa {
                profile: self,
                llvm_features: "+lse,+lse2,+rcpc,+rcpc-immo",
                required_meta_flags: C86_GLOBAL_FLAG_REQUIRES_LSE
                    | C86_GLOBAL_FLAG_REQUIRES_LSE2
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC2,
                enable_rcpc2: true,
            },
            Self::Android2024 => ResolvedTargetIsa {
                profile: self,
                llvm_features: "+lse,+lse2,+rcpc,+rcpc-immo,+rcpc3",
                required_meta_flags: C86_GLOBAL_FLAG_REQUIRES_LSE
                    | C86_GLOBAL_FLAG_REQUIRES_LSE2
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC2
                    | C86_GLOBAL_FLAG_REQUIRES_RCPC3,
                enable_rcpc2: true,
            },
        }
    }
}

/// Format the required ISA bits in `flags` as a comma-separated human-readable list.
pub fn format_required_isa_flags(flags: u32) -> String {
    let mut names = Vec::new();
    if (flags & C86_GLOBAL_FLAG_REQUIRES_LSE) != 0 {
        names.push("LSE");
    }
    if (flags & C86_GLOBAL_FLAG_REQUIRES_LSE2) != 0 {
        names.push("LSE2");
    }
    if (flags & C86_GLOBAL_FLAG_REQUIRES_RCPC) != 0 {
        names.push("RCPC");
    }
    if (flags & C86_GLOBAL_FLAG_REQUIRES_RCPC2) != 0 {
        names.push("RCPC2");
    }
    if (flags & C86_GLOBAL_FLAG_REQUIRES_RCPC3) != 0 {
        names.push("RCPC3");
    }
    if names.is_empty() {
        "none (ARMv8.0 baseline)".to_string()
    } else {
        names.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_profile_parse_accepts_known_and_rejects_unknown() {
        assert_eq!(TargetProfile::parse("generic").unwrap(), TargetProfile::Generic);
        assert_eq!(TargetProfile::parse("android-2020").unwrap(), TargetProfile::Android2020);
        assert_eq!(TargetProfile::parse("Android-2024").unwrap(), TargetProfile::Android2024);
        assert!(TargetProfile::parse("android-2018").is_err());
    }

    #[test]
    fn target_profile_resolution_sets_exact_isa_bits() {
        let g0 = TargetProfile::Generic.resolve(false, false, 4);
        assert_eq!(g0.llvm_features, "");
        assert_eq!(g0.required_meta_flags, 0);
        assert!(!g0.enable_rcpc2);

        let g_rcpc2 = TargetProfile::Generic.resolve(true, false, 4);
        assert_eq!(g_rcpc2.llvm_features, "+rcpc-immo");
        assert_eq!(g_rcpc2.required_meta_flags, C86_GLOBAL_FLAG_REQUIRES_RCPC2);
        assert!(g_rcpc2.enable_rcpc2);

        let a20 = TargetProfile::Android2020.resolve(false, false, 4);
        assert_eq!(a20.llvm_features, "+lse,+rcpc,+rcpc-immo");
        assert_eq!(
            a20.required_meta_flags,
            C86_GLOBAL_FLAG_REQUIRES_LSE
                | C86_GLOBAL_FLAG_REQUIRES_RCPC
                | C86_GLOBAL_FLAG_REQUIRES_RCPC2
        );
        assert_eq!(format_required_isa_flags(a20.required_meta_flags), "LSE, RCPC, RCPC2");

        let a24 = TargetProfile::Android2024.resolve(false, false, 4);
        assert_eq!(a24.llvm_features, "+lse,+lse2,+rcpc,+rcpc-immo,+rcpc3");
        assert_eq!(a24.required_meta_flags, C86_GLOBAL_ISA_REQUIRED_MASK);
        assert_eq!(
            format_required_isa_flags(a24.required_meta_flags),
            "LSE, LSE2, RCPC, RCPC2, RCPC3"
        );
    }

    #[test]
    fn informational_flags_are_excluded_from_required_isa_mask() {
        assert_eq!(C86_GLOBAL_FLAG_VOLATILE_META & C86_GLOBAL_ISA_REQUIRED_MASK, 0);
        assert_eq!(C86_GLOBAL_FLAG_TSO_RELAXED & C86_GLOBAL_ISA_REQUIRED_MASK, 0);
        assert_eq!(C86_GLOBAL_FLAG_TSO_DUAL_ST & C86_GLOBAL_ISA_REQUIRED_MASK, 0);
    }

    #[test]
    fn android_2022_profile_matches_neoverse_lse2_rcpc2_without_rcpc3() {
        let p = TargetProfile::parse("android-2022").expect("parse");
        assert_eq!(p, TargetProfile::Android2022);
        assert_eq!(p.as_str(), "android-2022");
        let r = p.resolve(false, false, 5);
        assert_eq!(r.llvm_features, "+lse,+lse2,+rcpc,+rcpc-immo");
        assert!(r.enable_rcpc2);
        assert_eq!(
            r.required_meta_flags,
            C86_GLOBAL_FLAG_REQUIRES_LSE
                | C86_GLOBAL_FLAG_REQUIRES_LSE2
                | C86_GLOBAL_FLAG_REQUIRES_RCPC
                | C86_GLOBAL_FLAG_REQUIRES_RCPC2
        );
        assert_eq!(r.required_meta_flags & C86_GLOBAL_FLAG_REQUIRES_RCPC3, 0);
    }
}
