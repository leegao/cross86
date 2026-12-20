//! Phase 0.3 — North-star `R_x86` & 4-bucket structural scaffolding metrics.
//!
//! Classifies every emitted AArch64 instruction into 4 mutually exclusive
//! structural buckets:
//!   1. `body_hot`          — guest ALU, guest memory, SIMD/FP, hot branches, native `bl`/`ret`
//!   2. `prologue_epilogue` — host frame setup/teardown (`stp`/`ldp`, `sub`/`add sp`, `__chkstk`)
//!   3. `deopt_cold`        — cold `EARLY_EXIT`, `l_ee`, `l_mis`, `smc_epoch`, `#DE`, `ret_cont_wb`
//!   4. `thunks`            — outer boundary thunks / shared shape trampolines
//!
//! Invariant (verified by unit tests and runtime assertions):
//!   `body_hot + prologue_epilogue + deopt_cold + thunks == total_insns`

use std::fmt::Write as _;

/// Mutually exclusive structural bucket for a single emitted AArch64 instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralBucket {
    BodyHot,
    PrologueEpilogue,
    DeoptCold,
    Thunks,
}

/// 4-bucket structural instruction counts for a function or binary aggregate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StructuralBreakdown {
    pub body_hot: usize,
    pub prologue_epilogue: usize,
    pub deopt_cold: usize,
    pub thunks: usize,
}

impl StructuralBreakdown {
    pub fn record(&mut self, bucket: StructuralBucket) {
        match bucket {
            StructuralBucket::BodyHot => self.body_hot += 1,
            StructuralBucket::PrologueEpilogue => self.prologue_epilogue += 1,
            StructuralBucket::DeoptCold => self.deopt_cold += 1,
            StructuralBucket::Thunks => self.thunks += 1,
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.body_hot += other.body_hot;
        self.prologue_epilogue += other.prologue_epilogue;
        self.deopt_cold += other.deopt_cold;
        self.thunks += other.thunks;
    }

    pub fn total(&self) -> usize {
        self.body_hot + self.prologue_epilogue + self.deopt_cold + self.thunks
    }

    /// Hot-body AArch64 instructions per original x86-64 instruction (`body_hot / x86_insns`).
    pub fn r_x86_hot(&self, x86_insns: usize) -> f64 {
        if x86_insns == 0 {
            0.0
        } else {
            self.body_hot as f64 / x86_insns as f64
        }
    }

    /// Total AArch64 instructions per original x86-64 instruction (`total / x86_insns`).
    pub fn r_x86_tot(&self, x86_insns: usize) -> f64 {
        if x86_insns == 0 {
            0.0
        } else {
            self.total() as f64 / x86_insns as f64
        }
    }

    /// Scaffolding overhead ratio (`(prologue_epilogue + deopt_cold + thunks) / body_hot`).
    pub fn s_scaff(&self) -> f64 {
        if self.body_hot == 0 {
            0.0
        } else {
            (self.prologue_epilogue + self.deopt_cold + self.thunks) as f64 / self.body_hot as f64
        }
    }

    pub fn summary_line(&self, label: &str, x86_insns: usize) -> String {
        let tot = self.total();
        let pct = |n: usize| {
            if tot == 0 {
                0.0
            } else {
                (n as f64) * 100.0 / (tot as f64)
            }
        };
        format!(
            "  {label:<18} x86={:6} | total={:6} | body_hot={:6} ({:4.1}%) | pro_epi={:5} ({:4.1}%) | deopt_cold={:5} ({:4.1}%) | thunks={:5} ({:4.1}%) | R_x86_hot={:.3}x | R_x86_tot={:.3}x | S_scaff={:.3}x",
            x86_insns,
            tot,
            self.body_hot,
            pct(self.body_hot),
            self.prologue_epilogue,
            pct(self.prologue_epilogue),
            self.deopt_cold,
            pct(self.deopt_cold),
            self.thunks,
            pct(self.thunks),
            self.r_x86_hot(x86_insns),
            self.r_x86_tot(x86_insns),
            self.s_scaff(),
        )
    }
}

/// Returns true if an AArch64 instruction is host stack-frame / CSR prologue/epilogue scaffolding.
fn is_prologue_epilogue_insn(mnem: &str, ops: &str) -> bool {
    let touches_sp = ops.contains("[sp")
        || ops.starts_with("sp,")
        || ops.ends_with(", sp")
        || ops.contains("[x29")
        || (mnem == "bl" && ops.contains("chkstk"));
    touches_sp
        && (mnem.starts_with("st")
            || mnem.starts_with("ld")
            || mnem == "sub"
            || mnem == "add"
            || mnem == "mov"
            || mnem == "bl")
}

/// Returns true if an instruction directly invokes/references cold deopt/SMC scaffolding.
fn is_direct_deopt_or_smc_insn(mnem: &str, ops: &str) -> bool {
    if mnem == "brk" {
        return true;
    }
    if ops.contains("smc_epoch") || ops.contains("__c86_deopt") || ops.contains("__c86_early_exit") {
        return true;
    }
    false
}

/// Classify a function's disassembled `(mnemonic, operands)` sequence into the 4 disjoint
/// structural buckets.
///
/// - When `is_thunk` is true, every instruction is assigned to `StructuralBucket::Thunks`.
/// - Otherwise, instructions strictly after the first `ret`/`retaa`/`retab` (which LLVM
///   `MachineBlockPlacement` with `!prof` branch weights places as cold `EARLY_EXIT` /
///   `l_mis` / `#DE` / `ret_cont_wb` tails) and direct SMC/deopt trap instructions are
///   assigned to `StructuralBucket::DeoptCold`; host frame/CSR instructions go to
///   `StructuralBucket::PrologueEpilogue`; all remaining instructions go to
///   `StructuralBucket::BodyHot`.
pub fn classify_function_structural(
    insns: &[(String, String)],
    is_thunk: bool,
) -> StructuralBreakdown {
    let mut bd = StructuralBreakdown::default();
    if is_thunk {
        for _ in insns {
            bd.record(StructuralBucket::Thunks);
        }
        debug_assert_eq!(bd.total(), insns.len());
        return bd;
    }

    // Unknown #127: Use the *last* `ret` (not the first) so multi-return functions with an
    // early guard return at the top do not misclassify the main hot body as `deopt_cold`.
    let last_ret_idx = insns
        .iter()
        .rposition(|(m, _)| matches!(m.as_str(), "ret" | "retaa" | "retab"));

    for (idx, (mnem, ops)) in insns.iter().enumerate() {
        let bucket = if last_ret_idx.is_some_and(|r| idx > r)
            || is_direct_deopt_or_smc_insn(mnem, ops)
        {
            StructuralBucket::DeoptCold
        } else if is_prologue_epilogue_insn(mnem, ops) {
            StructuralBucket::PrologueEpilogue
        } else {
            StructuralBucket::BodyHot
        };
        bd.record(bucket);
    }

    assert_eq!(
        bd.total(),
        insns.len(),
        "invariant violation: 4-bucket structural sum {} != total insns {}",
        bd.total(),
        insns.len()
    );
    bd
}

/// Aggregate metrics for either ALL matched functions or the 100%-reachable (full_ret) subset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AggregateMetrics {
    pub x86_insns: usize,
    pub guest_bytes: u64,
    pub jit_insns: usize,
    pub unthunked_insns: usize,
    pub thunk_insns: usize,
    pub combined_insns: usize,
    pub structural: StructuralBreakdown,
}

impl AggregateMetrics {
    pub fn r_x86_hot(&self) -> f64 {
        self.structural.r_x86_hot(self.x86_insns)
    }

    pub fn r_x86_tot(&self) -> f64 {
        self.structural.r_x86_tot(self.x86_insns)
    }

    pub fn s_scaff(&self) -> f64 {
        self.structural.s_scaff()
    }

    pub fn llvm_vs_jit_unthunked(&self) -> f64 {
        if self.jit_insns == 0 {
            0.0
        } else {
            self.unthunked_insns as f64 / self.jit_insns as f64
        }
    }

    pub fn llvm_vs_jit_combined(&self) -> f64 {
        if self.jit_insns == 0 {
            0.0
        } else {
            self.combined_insns as f64 / self.jit_insns as f64
        }
    }

    fn write_json(&self, out: &mut String, indent: &str) {
        let _ = writeln!(out, "{{"); // INTENTIONAL: fmt::Write for String is infallible
        let _ = writeln!(out, "{indent}  \"x86_insns\": {},", self.x86_insns); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"guest_bytes\": {},", self.guest_bytes); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"jit_insns\": {},", self.jit_insns); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"unthunked_insns\": {},", self.unthunked_insns); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"thunk_insns\": {},", self.thunk_insns); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"combined_insns\": {},", self.combined_insns); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"body_hot\": {},", self.structural.body_hot); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"prologue_epilogue\": {},", self.structural.prologue_epilogue); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"deopt_cold\": {},", self.structural.deopt_cold); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"thunks\": {},", self.structural.thunks); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"r_x86_hot\": {:.6},", self.r_x86_hot()); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"r_x86_tot\": {:.6},", self.r_x86_tot()); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"s_scaff\": {:.6},", self.s_scaff()); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"llvm_vs_jit_unthunked\": {:.6},", self.llvm_vs_jit_unthunked()); // INTENTIONAL: infallible
        let _ = writeln!(out, "{indent}  \"llvm_vs_jit_combined\": {:.6}", self.llvm_vs_jit_combined()); // INTENTIONAL: infallible
        let _ = write!(out, "{indent}}}"); // INTENTIONAL: infallible
    }
}

/// Per-binary baseline record emitted by `aot_size_compare --emit-json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BinaryBaselineMetrics {
    pub binary: String,
    pub opt_level: String,
    pub target_features: String,
    pub separate_thunks: bool,
    pub max_funcs: Option<usize>,
    pub pe_funcs: usize,
    pub sampled_funcs: usize,
    pub matched_funcs: usize,
    pub full_ret_funcs: usize,
    pub all: AggregateMetrics,
    pub full_ret: AggregateMetrics,
}

/// Top-level JSON baseline file format (`docs/baselines/v17_r_x86_baseline.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineReport {
    pub schema_version: u32,
    pub opt_policy: String,
    pub binaries: Vec<BinaryBaselineMetrics>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

impl BaselineReport {
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{{"); // INTENTIONAL: infallible
        let _ = writeln!(out, "  \"schema_version\": {},", self.schema_version); // INTENTIONAL: infallible
        let _ = writeln!(out, "  \"opt_policy\": \"{}\",", json_escape(&self.opt_policy)); // INTENTIONAL: infallible
        let _ = writeln!(out, "  \"binaries\": ["); // INTENTIONAL: infallible
        for (i, b) in self.binaries.iter().enumerate() {
            let _ = writeln!(out, "    {{"); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"binary\": \"{}\",", json_escape(&b.binary)); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"opt_level\": \"{}\",", json_escape(&b.opt_level)); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"target_features\": \"{}\",", json_escape(&b.target_features)); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"separate_thunks\": {},", b.separate_thunks); // INTENTIONAL: infallible
            match b.max_funcs {
                Some(n) => {
                    let _ = writeln!(out, "      \"max_funcs\": {n},"); // INTENTIONAL: infallible
                }
                None => {
                    let _ = writeln!(out, "      \"max_funcs\": null,"); // INTENTIONAL: infallible
                }
            }
            let _ = writeln!(out, "      \"pe_funcs\": {},", b.pe_funcs); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"sampled_funcs\": {},", b.sampled_funcs); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"matched_funcs\": {},", b.matched_funcs); // INTENTIONAL: infallible
            let _ = writeln!(out, "      \"full_ret_funcs\": {},", b.full_ret_funcs); // INTENTIONAL: infallible
            let _ = write!(out, "      \"all\": "); // INTENTIONAL: infallible
            b.all.write_json(&mut out, "      ");
            let _ = writeln!(out, ","); // INTENTIONAL: infallible
            let _ = write!(out, "      \"full_ret\": "); // INTENTIONAL: infallible
            b.full_ret.write_json(&mut out, "      ");
            let _ = writeln!(out); // INTENTIONAL: infallible
            if i + 1 < self.binaries.len() {
                let _ = writeln!(out, "    }},"); // INTENTIONAL: infallible
            } else {
                let _ = writeln!(out, "    }}"); // INTENTIONAL: infallible
            }
        }
        let _ = writeln!(out, "  ]"); // INTENTIONAL: infallible
        let _ = writeln!(out, "}}"); // INTENTIONAL: infallible
        out
    }

    /// Parse a `BaselineReport` emitted by `to_json_pretty` for `--baseline-json` diffing.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let mut report = BaselineReport {
            schema_version: 1,
            opt_policy: String::new(),
            binaries: Vec::new(),
        };
        let mut cur_bin: Option<BinaryBaselineMetrics> = None;
        let mut section: &str = "root"; // "root" | "bin" | "all" | "full_ret"

        for raw in json.lines() {
            let line = raw.trim().trim_end_matches(',');
            if line.is_empty() || line == "[" || line == "]" {
                continue;
            }
            if line == "\"binaries\": [" {
                continue;
            }
            if line == "{" {
                if section == "root" && cur_bin.is_none() {
                    // Opening root or binary object; distinguish by indentation
                    if raw.starts_with("    {") {
                        cur_bin = Some(BinaryBaselineMetrics::default());
                        section = "bin";
                    }
                }
                continue;
            }
            if line == "}" {
                match section {
                    "all" | "full_ret" => section = "bin",
                    "bin" => {
                        if let Some(b) = cur_bin.take() {
                            report.binaries.push(b);
                        }
                        section = "root";
                    }
                    _ => {}
                }
                continue;
            }
            let Some((k_raw, v_raw)) = line.split_once(':') else {
                continue;
            };
            let key = k_raw.trim().trim_matches('"');
            let val = v_raw.trim();

            if key == "all" && val == "{" {
                section = "all";
                continue;
            }
            if key == "full_ret" && val == "{" {
                section = "full_ret";
                continue;
            }

            let parse_usize = |s: &str| -> Result<usize, String> {
                s.parse::<usize>()
                    .map_err(|e| format!("invalid usize for '{key}': '{s}' ({e})"))
            };
            let parse_u64 = |s: &str| -> Result<u64, String> {
                s.parse::<u64>()
                    .map_err(|e| format!("invalid u64 for '{key}': '{s}' ({e})"))
            };
            let parse_str = |s: &str| -> String { s.trim_matches('"').to_string() };

            match section {
                "root" => match key {
                    "schema_version" => {
                        report.schema_version = val
                            .parse::<u32>()
                            .map_err(|e| format!("invalid schema_version: {e}"))?;
                    }
                    "opt_policy" => report.opt_policy = parse_str(val),
                    _ => {}
                },
                "bin" => {
                    let b = cur_bin
                        .as_mut()
                        .ok_or_else(|| "malformed JSON: bin field outside object".to_string())?;
                    match key {
                        "binary" => b.binary = parse_str(val),
                        "opt_level" => b.opt_level = parse_str(val),
                        "target_features" => b.target_features = parse_str(val),
                        "separate_thunks" => b.separate_thunks = val == "true",
                        "max_funcs" => {
                            b.max_funcs = if val == "null" {
                                None
                            } else {
                                Some(parse_usize(val)?)
                            };
                        }
                        "pe_funcs" => b.pe_funcs = parse_usize(val)?,
                        "sampled_funcs" => b.sampled_funcs = parse_usize(val)?,
                        "matched_funcs" => b.matched_funcs = parse_usize(val)?,
                        "full_ret_funcs" => b.full_ret_funcs = parse_usize(val)?,
                        _ => {}
                    }
                }
                "all" | "full_ret" => {
                    let b = cur_bin
                        .as_mut()
                        .ok_or_else(|| "malformed JSON: agg field outside binary".to_string())?;
                    let agg = if section == "all" {
                        &mut b.all
                    } else {
                        &mut b.full_ret
                    };
                    match key {
                        "x86_insns" => agg.x86_insns = parse_usize(val)?,
                        "guest_bytes" => agg.guest_bytes = parse_u64(val)?,
                        "jit_insns" => agg.jit_insns = parse_usize(val)?,
                        "unthunked_insns" => agg.unthunked_insns = parse_usize(val)?,
                        "thunk_insns" => agg.thunk_insns = parse_usize(val)?,
                        "combined_insns" => agg.combined_insns = parse_usize(val)?,
                        "body_hot" => agg.structural.body_hot = parse_usize(val)?,
                        "prologue_epilogue" => agg.structural.prologue_epilogue = parse_usize(val)?,
                        "deopt_cold" => agg.structural.deopt_cold = parse_usize(val)?,
                        "thunks" => agg.structural.thunks = parse_usize(val)?,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(report)
    }

    /// Format a concise delta table comparing `current` against `self` (baseline).
    pub fn format_diff(&self, current: &BaselineReport) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "\n=== BASELINE DIFF vs {} ===", self.opt_policy); // INTENTIONAL: infallible
        for cur in &current.binaries {
            let Some(base) = self.binaries.iter().find(|b| b.binary == cur.binary) else {
                let _ = writeln!(out, "  {}: (no matching entry in baseline JSON)", cur.binary); // INTENTIONAL: infallible
                continue;
            };
            let b_agg = if base.full_ret_funcs > 0 {
                &base.full_ret
            } else {
                &base.all
            };
            let c_agg = if cur.full_ret_funcs > 0 {
                &cur.full_ret
            } else {
                &cur.all
            };
            let d_comb = c_agg.combined_insns as isize - b_agg.combined_insns as isize;
            let d_unth = c_agg.unthunked_insns as isize - b_agg.unthunked_insns as isize;
            let d_rhot = c_agg.r_x86_hot() - b_agg.r_x86_hot();
            let d_rtot = c_agg.r_x86_tot() - b_agg.r_x86_tot();
            let d_scaff = c_agg.s_scaff() - b_agg.s_scaff();
            let _ = writeln!(
                out,
                "  {:<24} | Unth {:+} ({:.3}x -> {:.3}x) | Comb {:+} ({:.3}x -> {:.3}x) | R_x86_hot {:+.3}x ({:.3}x -> {:.3}x) | R_x86_tot {:+.3}x | S_scaff {:+.3}x",
                cur.binary,
                d_unth,
                b_agg.llvm_vs_jit_unthunked(),
                c_agg.llvm_vs_jit_unthunked(),
                d_comb,
                b_agg.llvm_vs_jit_combined(),
                c_agg.llvm_vs_jit_combined(),
                d_rhot,
                b_agg.r_x86_hot(),
                c_agg.r_x86_hot(),
                d_rtot,
                d_scaff,
            ); // INTENTIONAL: infallible
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_structural_buckets_sum_invariant_body_with_cold_tail() {
        let insns: Vec<(String, String)> = vec![
            // Prologue (3 insns)
            ("sub".into(), "sp, sp, #0x20".into()),
            ("stp".into(), "x29, x30, [sp, #0x10]".into()),
            ("mov".into(), "x29, sp".into()),
            // Body hot (4 insns)
            ("add".into(), "x8, x0, x1".into()),
            ("cmp".into(), "x8, #0".into()),
            ("b.eq".into(), "0x30".into()),
            ("mov".into(), "x0, x8".into()),
            // Epilogue + ret (2 insns: ldp = pro_epi, ret = body_hot)
            ("ldp".into(), "x29, x30, [sp, #0x10]".into()),
            ("add".into(), "sp, sp, #0x20".into()),
            ("ret".into(), "".into()),
            // Cold EARLY_EXIT tail placed after ret (3 insns)
            ("str".into(), "x8, [x19, #0x10]".into()),
            ("mov".into(), "x0, #0x1400".into()),
            ("b".into(), "0x1c".into()),
        ];

        let bd = classify_function_structural(&insns, false);
        assert_eq!(bd.prologue_epilogue, 5);
        assert_eq!(bd.body_hot, 5);
        assert_eq!(bd.deopt_cold, 3);
        assert_eq!(bd.thunks, 0);
        assert_eq!(bd.total(), insns.len());
        assert!((bd.r_x86_hot(5) - 1.0).abs() < 1e-9);
        assert!((bd.r_x86_tot(5) - 2.6).abs() < 1e-9);
        assert!((bd.s_scaff() - 1.6).abs() < 1e-9);
    }

    #[test]
    fn test_structural_buckets_multi_return_not_misclassified_as_deopt_cold() {
        let insns: Vec<(String, String)> = vec![
            ("cbz".into(), "x0, 0x10".into()),
            ("mov".into(), "x0, #0".into()),
            ("ret".into(), "".into()), // early return
            ("add".into(), "x0, x0, #1".into()),
            ("mul".into(), "x0, x0, x1".into()),
            ("ret".into(), "".into()), // final return
            ("brk".into(), "#1".into()), // cold trap tail after last ret
        ];
        let bd = classify_function_structural(&insns, false);
        assert_eq!(bd.body_hot, 6);
        assert_eq!(bd.deopt_cold, 1);
        assert_eq!(bd.total(), insns.len());
    }

    #[test]
    fn test_structural_buckets_sum_invariant_thunk() {
        let insns: Vec<(String, String)> = vec![
            ("stp".into(), "x29, x30, [sp, #-0x10]!".into()),
            ("ldr".into(), "x0, [x19, #0x0]".into()),
            ("bl".into(), "#c86_aot_fn_1000_fast".into()),
            ("ldp".into(), "x29, x30, [sp], #0x10".into()),
            ("ret".into(), "".into()),
        ];
        let bd = classify_function_structural(&insns, true);
        assert_eq!(bd.thunks, 5);
        assert_eq!(bd.body_hot, 0);
        assert_eq!(bd.prologue_epilogue, 0);
        assert_eq!(bd.deopt_cold, 0);
        assert_eq!(bd.total(), insns.len());
    }

    #[test]
    fn test_baseline_json_roundtrip_and_diff() {
        let mut agg = AggregateMetrics {
            x86_insns: 1000,
            guest_bytes: 4096,
            jit_insns: 2000,
            unthunked_insns: 1800,
            thunk_insns: 200,
            combined_insns: 2000,
            structural: StructuralBreakdown {
                body_hot: 1400,
                prologue_epilogue: 250,
                deopt_cold: 150,
                thunks: 200,
            },
        };
        assert_eq!(agg.structural.total(), agg.combined_insns);

        let report = BaselineReport {
            schema_version: 1,
            opt_policy: "-O2".into(),
            binaries: vec![BinaryBaselineMetrics {
                binary: "test.exe".into(),
                opt_level: "O2".into(),
                target_features: "+rcpc-immo".into(),
                separate_thunks: true,
                max_funcs: Some(500),
                pe_funcs: 1000,
                sampled_funcs: 500,
                matched_funcs: 100,
                full_ret_funcs: 80,
                all: agg.clone(),
                full_ret: agg.clone(),
            }],
        };
        let json = report.to_json_pretty();
        let parsed = BaselineReport::from_json_str(&json).expect("roundtrip parse");
        assert_eq!(parsed, report);

        agg.structural.body_hot = 1200;
        agg.unthunked_insns = 1600;
        agg.combined_insns = 1800;
        let mut cur = report.clone();
        cur.binaries[0].full_ret = agg;
        let diff = report.format_diff(&cur);
        assert!(diff.contains("test.exe"));
        assert!(diff.contains("-200"));
    }
}
