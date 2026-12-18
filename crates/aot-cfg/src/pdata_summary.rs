//! Phase 3.2: PE `.pdata` / `UNWIND_INFO` Summary Provider (`pdata_summary`).
//!
//! Parses Windows x64 `RUNTIME_FUNCTION` (`.pdata`) + `UNWIND_INFO` (`.xdata`) from a
//! loaded `PeImage` into structured `PdataSummary` records, following `UNW_FLAG_CHAININFO`
//! chains (up to depth 16) and skipping linker-GC'd COMDAT entries (`begin == 0 && end == 0`).
//!
//! Works directly with `crate::pdata_verify::verify_pdata_against_code` so `cross86_aot`
//! can retire heuristic `detect_restored_callee_saved()` wherever `.pdata` is present and
//! CFG-verified, while failing loud (logging exact RVA) on any mismatch.

use std::collections::{BTreeMap, HashMap};

use crate::pdata_verify::{
    verify_pdata_against_code, PdataSummary, PdataVerifyError, VerifiedAbiSummary,
};
use crate::PeImage;

const UNW_FLAG_EHANDLER: u8 = 0x01;
const UNW_FLAG_UHANDLER: u8 = 0x02;
const UNW_FLAG_CHAININFO: u8 = 0x04;

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_NONVOL_FAR: u8 = 5;
const UWOP_EPILOG: u8 = 6;
const UWOP_SPARE_CODE: u8 = 7;
const UWOP_SAVE_XMM128: u8 = 8;
const UWOP_SAVE_XMM128_FAR: u8 = 9;
const UWOP_PUSH_MACHFRAME: u8 = 10;

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse a single `UNWIND_INFO` chain rooted at `unwind_rva` into a `PdataSummary`.
///
/// Note on Windows x64 `UNWIND_INFO` offsets:
/// - `UWOP_PUSH_NONVOL` decrements RSP by 8 in prologue order; in `.xdata` unwind codes are
///   stored in *reverse* execution order (highest code_offset first). We track total stack
///   allocation (`total_alloc`) first, then compute each push/save slot relative to `rsp_entry`.
/// - `UWOP_SAVE_NONVOL` / `UWOP_SAVE_XMM128` store offsets relative to the *final* allocated
///   `RSP` (after all `SUB RSP` and `PUSH`es in that prologue), so relative to `rsp_entry`
///   their offset is `-(total_alloc as i64) + slot_off_from_rsp_final`.
pub fn parse_unwind_info_chain(
    pe: &PeImage,
    func_rva: u32,
    end_rva: u32,
    root_unwind_rva: u32,
) -> Option<PdataSummary> {
    let mut summary = PdataSummary {
        func_rva,
        end_rva,
        prolog_size: 0,
        frame_size: 0,
        frame_reg: None,
        saved_gprs: BTreeMap::new(),
        saved_xmms: BTreeMap::new(),
        has_eh: false,
        chain_depth: 0,
        has_pdata: true,
        is_chained_subregion: false,
        parent_func_rva: None,
    };

    // Walk chain from leaf to root (max 16 to prevent cycles in malformed PEs).
    let mut chain_rvas: Vec<u32> = Vec::with_capacity(4);
    let mut cur_rva = root_unwind_rva;
    for depth in 0u8..16 {
        let hdr = pe.read_bytes_rva(cur_rva, 4)?;
        let version = hdr[0] & 0x07;
        if version != 1 && version != 2 {
            return None;
        }
        let flags = hdr[0] >> 3;
        let prolog_size = hdr[1];
        let count_of_codes = hdr[2] as usize;
        if depth == 0 {
            summary.prolog_size = prolog_size;
        }
        if (flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)) != 0 {
            summary.has_eh = true;
        }
        chain_rvas.push(cur_rva);

        if (flags & UNW_FLAG_CHAININFO) != 0 {
            summary.chain_depth = summary.chain_depth.saturating_add(1);
            let aligned_codes = (count_of_codes + 1) & !1;
            let chain_off = 4 + aligned_codes * 2;
            let chain_bytes = pe.read_bytes_rva(cur_rva + chain_off as u32, 12)?;
            let parent_begin = read_u32_le(chain_bytes, 0)?;
            let parent_unwind = read_u32_le(chain_bytes, 8)?;
            summary.is_chained_subregion = true;
            if parent_begin != 0 {
                summary.parent_func_rva = Some(parent_begin);
            }
            if parent_unwind == 0 || chain_rvas.contains(&parent_unwind) {
                break;
            }
            cur_rva = parent_unwind;
        } else {
            break;
        }
    }

    // Process from outermost parent to innermost child so `rsp_delta` accumulates in execution order.
    let mut cumulative_alloc: i64 = 0;
    for &u_rva in chain_rvas.iter().rev() {
        let hdr = pe.read_bytes_rva(u_rva, 4)?;
        let count_of_codes = hdr[2] as usize;
        let frame_reg_raw = hdr[3] & 0x0F;
        if frame_reg_raw != 0 && summary.frame_reg.is_none() {
            summary.frame_reg = Some(frame_reg_raw);
        }
        let codes_bytes = pe.read_bytes_rva(u_rva + 4, count_of_codes * 2)?;

        // Decode all unwind ops in this UNWIND_INFO first (stored in reverse execution order).
        #[derive(Clone, Copy)]
        enum DecodedOp {
            PushNonVol(u8),
            Alloc(u64),
            SaveNonVol { reg: u8, off_from_rsp: u64 },
            SaveXmm128 { reg: u8, off_from_rsp: u64 },
            SetFpReg,
            MachFrame(u64),
            Other,
        }

        let mut ops: Vec<DecodedOp> = Vec::with_capacity(count_of_codes);
        let mut idx = 0usize;
        while idx < count_of_codes {
            let word = read_u16_le(codes_bytes, idx * 2)?;
            let op_code = ((word >> 8) & 0x0F) as u8;
            let op_info = ((word >> 12) & 0x0F) as u8;
            match op_code {
                UWOP_PUSH_NONVOL => {
                    ops.push(DecodedOp::PushNonVol(op_info));
                    idx += 1;
                }
                UWOP_ALLOC_LARGE => {
                    if op_info == 0 {
                        let sz = read_u16_le(codes_bytes, (idx + 1) * 2)? as u64 * 8;
                        ops.push(DecodedOp::Alloc(sz));
                        idx += 2;
                    } else {
                        let sz = read_u32_le(codes_bytes, (idx + 1) * 2)? as u64;
                        ops.push(DecodedOp::Alloc(sz));
                        idx += 3;
                    }
                }
                UWOP_ALLOC_SMALL => {
                    let sz = (op_info as u64 + 1) * 8;
                    ops.push(DecodedOp::Alloc(sz));
                    idx += 1;
                }
                UWOP_SET_FPREG => {
                    ops.push(DecodedOp::SetFpReg);
                    idx += 1;
                }
                UWOP_SAVE_NONVOL => {
                    let off = read_u16_le(codes_bytes, (idx + 1) * 2)? as u64 * 8;
                    ops.push(DecodedOp::SaveNonVol { reg: op_info, off_from_rsp: off });
                    idx += 2;
                }
                UWOP_SAVE_NONVOL_FAR => {
                    let off = read_u32_le(codes_bytes, (idx + 1) * 2)? as u64;
                    ops.push(DecodedOp::SaveNonVol { reg: op_info, off_from_rsp: off });
                    idx += 3;
                }
                UWOP_SAVE_XMM128 => {
                    let off = read_u16_le(codes_bytes, (idx + 1) * 2)? as u64 * 16;
                    ops.push(DecodedOp::SaveXmm128 { reg: op_info, off_from_rsp: off });
                    idx += 2;
                }
                UWOP_SAVE_XMM128_FAR => {
                    let off = read_u32_le(codes_bytes, (idx + 1) * 2)? as u64;
                    ops.push(DecodedOp::SaveXmm128 { reg: op_info, off_from_rsp: off });
                    idx += 3;
                }
                UWOP_PUSH_MACHFRAME => {
                    let sz = if op_info == 0 { 40 } else { 48 };
                    ops.push(DecodedOp::MachFrame(sz));
                    idx += 1;
                }
                UWOP_EPILOG | UWOP_SPARE_CODE => {
                    ops.push(DecodedOp::Other);
                    idx += 1;
                }
                _ => {
                    idx += 1;
                }
            }
        }

        // First pass in execution order (reverse of unwind array): compute total stack delta
        // and record PushNonVol slots relative to `rsp_entry`.
        let mut local_saves_gpr: Vec<(u8, u64)> = Vec::new();
        let mut local_saves_xmm: Vec<(u8, u64)> = Vec::new();
        for op in ops.into_iter().rev() {
            match op {
                DecodedOp::PushNonVol(r) => {
                    cumulative_alloc += 8;
                    summary.saved_gprs.insert(r, -cumulative_alloc);
                }
                DecodedOp::Alloc(sz) => {
                    cumulative_alloc += sz as i64;
                }
                DecodedOp::MachFrame(sz) => {
                    cumulative_alloc += sz as i64;
                }
                DecodedOp::SaveNonVol { reg, off_from_rsp } => {
                    local_saves_gpr.push((reg, off_from_rsp));
                }
                DecodedOp::SaveXmm128 { reg, off_from_rsp } => {
                    local_saves_xmm.push((reg, off_from_rsp));
                }
                DecodedOp::SetFpReg | DecodedOp::Other => {}
            }
        }

        // Now resolve SaveNonVol / SaveXmm128 relative to `rsp_entry` using post-prologue RSP.
        for (reg, off_from_rsp) in local_saves_gpr {
            summary.saved_gprs.insert(reg, -cumulative_alloc + off_from_rsp as i64);
        }
        for (reg, off_from_rsp) in local_saves_xmm {
            summary.saved_xmms.insert(reg, -cumulative_alloc + off_from_rsp as i64);
        }
    }

    summary.frame_size = cumulative_alloc.max(0) as u64;
    Some(summary)
}

/// Build a map `func_rva -> PdataSummary` for all valid `.pdata` entries in `pe`.
/// Skips linker-GC'd COMDAT entries (`begin == 0 && end == 0`) discovered in Spike S4.
pub fn parse_pe_pdata_summaries(pe: &PeImage) -> HashMap<u32, PdataSummary> {
    let mut out = HashMap::with_capacity(pe.pdata.len());
    for entry in &pe.pdata {
        if entry.beg_rva == 0 && entry.end_rva == 0 {
            continue;
        }
        if entry.end_rva <= entry.beg_rva || entry.unwind_rva == 0 {
            continue;
        }
        if let Some(summary) =
            parse_unwind_info_chain(pe, entry.beg_rva, entry.end_rva, entry.unwind_rva)
        {
            // Prefer the first (primary) entry if duplicate begin_rva exists.
            out.entry(entry.beg_rva).or_insert(summary);
        }
    }
    out
}

/// Verify a single PE function's `PdataSummary` against its actual x86-64 machine code bytes.
pub fn verify_pe_function_pdata(
    pe: &PeImage,
    summary: &PdataSummary,
) -> Result<VerifiedAbiSummary, Vec<PdataVerifyError>> {
    let len = summary.end_rva.saturating_sub(summary.func_rva) as usize;
    let bytes = pe.read_bytes_rva(summary.func_rva, len).unwrap_or(&[]);
    verify_pdata_against_code(summary, bytes, pe.image_base + summary.func_rva as u64)
}

/// Summary statistics from auditing & verifying `.pdata` across an entire PE binary.
#[derive(Clone, Debug, Default)]
pub struct PePdataVerifyStats {
    pub total_entries: usize,
    pub chained_subregions: usize,
    pub root_entries: usize,
    pub verified_ok: usize,
    pub verified_with_saves: usize,
    pub mismatches: Vec<PdataVerifyError>,
}

/// Run `verify_pe_function_pdata` across every parsed `.pdata` entry in `pe`.
pub fn verify_all_pe_pdata(pe: &PeImage) -> (HashMap<u32, VerifiedAbiSummary>, PePdataVerifyStats) {
    let summaries = parse_pe_pdata_summaries(pe);
    let mut verified = HashMap::with_capacity(summaries.len());
    let mut stats = PePdataVerifyStats {
        total_entries: summaries.len(),
        ..Default::default()
    };
    for (rva, sum) in &summaries {
        if sum.is_chained_subregion {
            stats.chained_subregions += 1;
            continue;
        }
        stats.root_entries += 1;
        match verify_pe_function_pdata(pe, sum) {
            Ok(v) => {
                stats.verified_ok += 1;
                if !v.verified_saved_gprs.is_empty() || !v.verified_saved_xmms.is_empty() {
                    stats.verified_with_saves += 1;
                }
                verified.insert(*rva, v);
            }
            Err(e) => {
                stats.mismatches.extend(e);
            }
        }
    }
    (verified, stats)
}
