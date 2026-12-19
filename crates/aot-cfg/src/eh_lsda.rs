//! Phase 5.2: x64 PE `UNWIND_INFO` & LSDA Parser for Zero-Cost Native C++ EH.
//!
//! Parses x64 `UNWIND_INFO` language-specific data (LSDA) for:
//! - `__gxx_personality_seh0` (MinGW/GCC DWARF-over-SEH LSDA — e.g. Godot `KittyToy.exe`)
//! - `__C_specific_handler` (MSVC SEH `SCOPE_TABLE`)
//! - `__CxxFrameHandler3` (MSVC C++ EH `FuncInfo` / `TryBlockMap` / `UnwindMap`)
//!
//! Extracts `(try_start_rva, try_end_rva, landing_pad_rva, action_offset)` intervals
//! so `aot-llvm-v2` can emit zero-happy-path-overhead LLVM `invoke ... unwind label %lpad`
//! with ARM64EC personality routines.

use crate::PeImage;
use std::collections::BTreeMap;

/// Identified x64 exception personality routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PersonalityKind {
    /// MinGW/GCC SEH C++ personality (`__gxx_personality_seh0`, DWARF LSDA).
    GxxPersonalitySeh0,
    /// MSVC C++ EH v3 (`__CxxFrameHandler3`, `FuncInfo` magic `0x19930520..=0x19930522`).
    CxxFrameHandler3,
    /// MSVC C++ EH v4 (`__CxxFrameHandler4`, compressed FH4 metadata).
    CxxFrameHandler4,
    /// MSVC SEH (`__C_specific_handler`, `SCOPE_TABLE`).
    CSpecificHandler,
    /// Unclassified handler RVA.
    Unknown(u32),
}

/// A single extracted exception-handling region (`try` interval -> `landing_pad`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhCallSite {
    pub try_start_rva: u32,
    pub try_end_rva: u32,
    /// Landing pad RVA (`0` means no landing pad / resume unwind).
    pub landing_pad_rva: u32,
    /// Personality-specific action / state / handler index (`0` = cleanup-only for GCC LSDA).
    pub action: u32,
    /// True if this region is a cleanup-only pad (e.g. C++ destructor unwind, no `catch`).
    pub is_cleanup_only: bool,
}

/// Parsed EH metadata for a single `.pdata` runtime function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEhInfo {
    pub fn_beg_rva: u32,
    pub fn_end_rva: u32,
    pub handler_rva: u32,
    pub lsda_rva: u32,
    pub personality: PersonalityKind,
    pub call_sites: Vec<EhCallSite>,
    /// Raw action table bytes (for GCC `__gxx_personality_seh0` type-filter decoding).
    pub action_table: Vec<u8>,
}

/// Aggregate EH audit across an entire PE binary.
#[derive(Debug, Clone, Default)]
pub struct PeEhAudit {
    pub total_pdata: usize,
    pub eh_annotated: usize,
    pub parsed_ok: usize,
    pub total_call_sites: usize,
    pub cleanup_only_sites: usize,
    pub catch_sites: usize,
    pub by_personality: BTreeMap<String, usize>,
    pub parse_failures: usize,
}

// --- DWARF pointer encoding constants (DW_EH_PE_*) ---
const DW_EH_PE_OMIT: u8 = 0xff;
const DW_EH_PE_ULEB128: u8 = 0x01;
const DW_EH_PE_UDATA2: u8 = 0x02;
const DW_EH_PE_UDATA4: u8 = 0x03;
const DW_EH_PE_UDATA8: u8 = 0x04;
const DW_EH_PE_SLEB128: u8 = 0x09;
const DW_EH_PE_SDATA2: u8 = 0x0a;
const DW_EH_PE_SDATA4: u8 = 0x0b;
const DW_EH_PE_SDATA8: u8 = 0x0c;

fn read_uleb128(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn read_sleb128(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let mut result = 0i64;
    let mut shift = 0u32;
    let mut byte = 0u8;
    while *pos < buf.len() {
        byte = buf[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as i64) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            break;
        }
        if shift >= 64 {
            return None;
        }
    }
    if shift < 64 && (byte & 0x40) != 0 {
        result |= !0i64 << shift;
    }
    Some(result)
}

fn read_encoded_u64(buf: &[u8], pos: &mut usize, enc: u8) -> Option<u64> {
    match enc & 0x0f {
        DW_EH_PE_ULEB128 => read_uleb128(buf, pos),
        DW_EH_PE_UDATA2 => {
            let b: [u8; 2] = buf.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            Some(u16::from_le_bytes(b) as u64)
        }
        DW_EH_PE_UDATA4 => {
            let b: [u8; 4] = buf.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            Some(u32::from_le_bytes(b) as u64)
        }
        DW_EH_PE_UDATA8 => {
            let b: [u8; 8] = buf.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(u64::from_le_bytes(b))
        }
        DW_EH_PE_SLEB128 => read_sleb128(buf, pos).map(|v| v as u64),
        DW_EH_PE_SDATA2 => {
            let b: [u8; 2] = buf.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            Some(i16::from_le_bytes(b) as i64 as u64)
        }
        DW_EH_PE_SDATA4 => {
            let b: [u8; 4] = buf.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            Some(i32::from_le_bytes(b) as i64 as u64)
        }
        DW_EH_PE_SDATA8 => {
            let b: [u8; 8] = buf.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(i64::from_le_bytes(b) as u64)
        }
        _ => None,
    }
}

/// Parse a GCC/MinGW DWARF LSDA table (`__gxx_personality_seh0`) starting at `lsda_bytes`.
pub fn parse_gcc_lsda(
    fn_beg_rva: u32,
    fn_end_rva: u32,
    lsda_bytes: &[u8],
) -> Option<(Vec<EhCallSite>, Vec<u8>)> {
    let mut pos = 0usize;
    let lpstart_enc = *lsda_bytes.get(pos)?;
    pos += 1;
    let lp_base_rva = if lpstart_enc == DW_EH_PE_OMIT {
        fn_beg_rva
    } else {
        let off = read_encoded_u64(lsda_bytes, &mut pos, lpstart_enc)?;
        fn_beg_rva.wrapping_add(off as u32)
    };

    let ttype_enc = *lsda_bytes.get(pos)?;
    pos += 1;
    let ttype_end = if ttype_enc != DW_EH_PE_OMIT {
        let ttype_off = read_uleb128(lsda_bytes, &mut pos)? as usize;
        Some(pos.saturating_add(ttype_off))
    } else {
        None
    };

    let cs_enc = *lsda_bytes.get(pos)?;
    pos += 1;
    if cs_enc == DW_EH_PE_OMIT {
        return Some((Vec::new(), Vec::new()));
    }
    let cs_table_len = read_uleb128(lsda_bytes, &mut pos)? as usize;
    let cs_end = pos.checked_add(cs_table_len)?;
    if cs_end > lsda_bytes.len() {
        return None;
    }

    let fn_len = fn_end_rva.saturating_sub(fn_beg_rva);
    let mut sites = Vec::new();
    while pos < cs_end {
        let cs_start = read_encoded_u64(lsda_bytes, &mut pos, cs_enc)? as u32;
        let cs_len = read_encoded_u64(lsda_bytes, &mut pos, cs_enc)? as u32;
        let cs_lp = read_encoded_u64(lsda_bytes, &mut pos, cs_enc)? as u32;
        let cs_action = read_uleb128(lsda_bytes, &mut pos)? as u32;

        // Sanity-check bounds against the function's .pdata span.
        if cs_start > fn_len || cs_start.saturating_add(cs_len) > fn_len.saturating_add(16) {
            return None;
        }
        let landing_pad_rva = if cs_lp == 0 {
            0
        } else {
            lp_base_rva.wrapping_add(cs_lp)
        };
        sites.push(EhCallSite {
            try_start_rva: fn_beg_rva.wrapping_add(cs_start),
            try_end_rva: fn_beg_rva.wrapping_add(cs_start.saturating_add(cs_len)),
            landing_pad_rva,
            action: cs_action,
            is_cleanup_only: landing_pad_rva != 0 && cs_action == 0,
        });
    }

    let action_end = ttype_end.unwrap_or(cs_end).min(lsda_bytes.len());
    let action_table = if action_end > cs_end {
        lsda_bytes[cs_end..action_end].to_vec()
    } else {
        Vec::new()
    };

    Some((sites, action_table))
}

/// Parse an MSVC `__C_specific_handler` `SCOPE_TABLE` at `lsda_bytes`.
pub fn parse_msvc_scope_table(
    fn_beg_rva: u32,
    fn_end_rva: u32,
    lsda_bytes: &[u8],
) -> Option<Vec<EhCallSite>> {
    let count = u32::from_le_bytes(lsda_bytes.get(0..4)?.try_into().ok()?) as usize;
    if count == 0 || count > 4096 {
        return None;
    }
    let need = 4 + count * 16;
    if lsda_bytes.len() < need {
        return None;
    }
    let mut sites = Vec::with_capacity(count);
    for i in 0..count {
        let base = 4 + i * 16;
        let beg = u32::from_le_bytes(lsda_bytes[base..base + 4].try_into().ok()?);
        let end = u32::from_le_bytes(lsda_bytes[base + 4..base + 8].try_into().ok()?);
        let handler = u32::from_le_bytes(lsda_bytes[base + 8..base + 12].try_into().ok()?);
        let target = u32::from_le_bytes(lsda_bytes[base + 12..base + 16].try_into().ok()?);
        if beg < fn_beg_rva || end > fn_end_rva.saturating_add(16) || beg > end {
            return None;
        }
        // In MSVC SCOPE_TABLE, JumpTarget == 0 means __finally cleanup; JumpTarget != 0 means __except.
        let lp = if target != 0 { target } else { handler };
        sites.push(EhCallSite {
            try_start_rva: beg,
            try_end_rva: end,
            landing_pad_rva: lp,
            action: handler,
            is_cleanup_only: target == 0,
        });
    }
    Some(sites)
}

/// Parse an MSVC `__CxxFrameHandler3` `FuncInfo` table referenced by the 4-byte RVA at `lsda_rva`.
pub fn parse_msvc_cxx_fh3(pe: &PeImage, fn_beg_rva: u32, fn_end_rva: u32, lsda_rva: u32) -> Option<Vec<EhCallSite>> {
    let func_info_rva = pe.read_u32_rva(lsda_rva)?;
    let fi = pe.read_bytes_rva(func_info_rva, 36)?;
    let magic = u32::from_le_bytes(fi[0..4].try_into().ok()?) & 0x1fff_ffff;
    if !(0x1993_0520..=0x1993_0522).contains(&magic) {
        return None;
    }
    let max_state = u32::from_le_bytes(fi[4..8].try_into().ok()?);
    let _p_unwind_map = u32::from_le_bytes(fi[8..12].try_into().ok()?);
    let n_try_blocks = u32::from_le_bytes(fi[12..16].try_into().ok()?) as usize;
    let p_try_block_map = u32::from_le_bytes(fi[16..20].try_into().ok()?);
    if max_state > 65536 || n_try_blocks > 4096 {
        return None;
    }
    let mut sites = Vec::new();
    // Each TryBlockMapEntry is 20 bytes: (tryLow, tryHigh, catchHigh, nCatches, pHandlerArray)
    if n_try_blocks > 0 && p_try_block_map != 0 {
        if let Some(tbm) = pe.read_bytes_rva(p_try_block_map, n_try_blocks * 20) {
            for i in 0..n_try_blocks {
                let b = i * 20;
                let try_low = u32::from_le_bytes(tbm[b..b + 4].try_into().ok()?);
                let n_catches = u32::from_le_bytes(tbm[b + 12..b + 16].try_into().ok()?);
                let p_handlers = u32::from_le_bytes(tbm[b + 16..b + 20].try_into().ok()?);
                let mut lp_rva = 0u32;
                if n_catches > 0 && p_handlers != 0 {
                    // HandlerType is 20 bytes; dispOfHandler is at +12.
                    if let Some(ht) = pe.read_bytes_rva(p_handlers, 20) {
                        lp_rva = u32::from_le_bytes(ht[12..16].try_into().ok()?);
                    }
                }
                sites.push(EhCallSite {
                    try_start_rva: fn_beg_rva,
                    try_end_rva: fn_end_rva,
                    landing_pad_rva: lp_rva,
                    action: try_low + 1,
                    is_cleanup_only: n_catches == 0,
                });
            }
        }
    } else if max_state > 0 {
        // Unwind-only C++ function (destructors, no try/catch blocks).
        sites.push(EhCallSite {
            try_start_rva: fn_beg_rva,
            try_end_rva: fn_end_rva,
            landing_pad_rva: 0,
            action: 0,
            is_cleanup_only: true,
        });
    }
    Some(sites)
}


/// Read an MSVC FH4 compressed unsigned integer (`ehdata4_export.h` `ReadUnsigned`).
fn read_fh4_uint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let b0 = *buf.get(*pos)?;
    if (b0 & 0x01) == 0 {
        *pos += 1;
        Some((b0 >> 1) as u32)
    } else if (b0 & 0x03) == 0x01 {
        let b: [u8; 2] = buf.get(*pos..*pos + 2)?.try_into().ok()?;
        *pos += 2;
        Some((u16::from_le_bytes(b) >> 2) as u32)
    } else if (b0 & 0x07) == 0x03 {
        let b = buf.get(*pos..*pos + 3)?;
        *pos += 3;
        let v = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
        Some(v >> 3)
    } else if (b0 & 0x0f) == 0x07 {
        let b: [u8; 4] = buf.get(*pos..*pos + 4)?.try_into().ok()?;
        *pos += 4;
        Some(u32::from_le_bytes(b) >> 4)
    } else {
        let b: [u8; 4] = buf.get(*pos + 1..*pos + 5)?.try_into().ok()?;
        *pos += 5;
        Some(u32::from_le_bytes(b))
    }
}

/// Parse an MSVC `__CxxFrameHandler4` compressed `FuncInfo4` table (Unknown #108).
pub fn parse_msvc_cxx_fh4(
    pe: &PeImage,
    fn_beg_rva: u32,
    fn_end_rva: u32,
    lsda_rva: u32,
) -> Option<Vec<EhCallSite>> {
    let func_info_rva = pe.read_u32_rva(lsda_rva)?;
    let fi_off = pe.rva_to_off(func_info_rva)?;
    let fi = pe.raw.get(fi_off..(fi_off + 64).min(pe.raw.len()))?;
    let mut pos = 0usize;
    let header = *fi.get(pos)?;
    pos += 1;
    // Bit 7 is reserved/unused in standard MSVC FH4 FuncInfo4 headers.
    if (header & 0x80) != 0 {
        return None;
    }
    let has_bbt = (header & 0x04) != 0;
    let has_unwind_map = (header & 0x08) != 0;
    let has_try_block_map = (header & 0x10) != 0;

    if has_bbt {
        let _bbt = read_fh4_uint(fi, &mut pos)?;
    }
    let disp_unwind_map = if has_unwind_map {
        let b: [u8; 4] = fi.get(pos..pos + 4)?.try_into().ok()?;
        pos += 4;
        u32::from_le_bytes(b)
    } else {
        0
    };
    let disp_try_block_map = if has_try_block_map {
        let b: [u8; 4] = fi.get(pos..pos + 4)?.try_into().ok()?;
        pos += 4;
        u32::from_le_bytes(b)
    } else {
        0
    };
    let _disp_ip_to_state = {
        let b: [u8; 4] = fi.get(pos..pos + 4)?.try_into().ok()?;
        u32::from_le_bytes(b)
    };

    let mut sites = Vec::new();
    if has_try_block_map && disp_try_block_map != 0 {
        if let Some(tbm_off) = pe.rva_to_off(disp_try_block_map) {
          if let Some(tbm) = pe.raw.get(tbm_off..(tbm_off + 1024).min(pe.raw.len())) {
            let mut tpos = 0usize;
            let num_try = read_fh4_uint(tbm, &mut tpos)? as usize;
            if num_try > 4096 {
                return None;
            }
            for _ in 0..num_try {
                let try_low = read_fh4_uint(tbm, &mut tpos)?;
                let _try_high = read_fh4_uint(tbm, &mut tpos)?;
                let _catch_high = read_fh4_uint(tbm, &mut tpos)?;
                let h_rva = u32::from_le_bytes(tbm.get(tpos..tpos + 4)?.try_into().ok()?);
                tpos += 4;
                let mut lp_rva = 0u32;
                if h_rva != 0 {
                    if let Some(hb) = pe.read_bytes_rva(h_rva, 64) {
                        let mut hpos = 0usize;
                        let n_handlers = read_fh4_uint(hb, &mut hpos).unwrap_or(0);
                        if n_handlers > 0 {
                            let h_hdr = *hb.get(hpos).unwrap_or(&0);
                            hpos += 1;
                            if (h_hdr & 0x01) != 0 { let _ = read_fh4_uint(hb, &mut hpos); } // adjectives
                            if (h_hdr & 0x02) != 0 { hpos += 4; } // dispType
                            if (h_hdr & 0x04) != 0 { let _ = read_fh4_uint(hb, &mut hpos); } // dispCatchObj
                            if let Some(b) = hb.get(hpos..hpos + 4) {
                                lp_rva = u32::from_le_bytes(b.try_into().unwrap());
                            }
                        }
                    }
                }
                sites.push(EhCallSite {
                    try_start_rva: fn_beg_rva,
                    try_end_rva: fn_end_rva,
                    landing_pad_rva: lp_rva,
                    action: try_low + 1,
                    is_cleanup_only: lp_rva == 0,
                });
            }
          }
        }
    }
    if sites.is_empty() && has_unwind_map && disp_unwind_map != 0 {
        sites.push(EhCallSite {
            try_start_rva: fn_beg_rva,
            try_end_rva: fn_end_rva,
            landing_pad_rva: 0,
            action: 0,
            is_cleanup_only: true,
        });
    }
    Some(sites)
}

/// Resolve an imported personality name if `handler_rva` is an `ff 25 <disp32>` IAT thunk.
fn resolve_personality_by_iat(
    pe: &PeImage,
    handler_rva: u32,
    iat_map: &BTreeMap<u32, PersonalityKind>,
) -> Option<PersonalityKind> {
    let mut cur = handler_rva;
    for _ in 0..3 {
        if let Some(&k) = iat_map.get(&cur) {
            return Some(k);
        }
        let code = pe.read_bytes_rva(cur, 6)?;
        if code[0] == 0xff && code[1] == 0x25 {
            let disp = i32::from_le_bytes(code[2..6].try_into().ok()?);
            let iat_rva = (cur as i64 + 6 + disp as i64) as u32;
            if let Some(&k) = iat_map.get(&iat_rva) {
                return Some(k);
            }
            return None;
        } else if code[0] == 0xe9 {
            let disp = i32::from_le_bytes(code[1..5].try_into().ok()?);
            cur = (cur as i64 + 5 + disp as i64) as u32;
        } else {
            // Check for MSVC `__GSHandlerCheck_EH4` / `__GSHandlerCheck_SEH` wrapper
            // calling `__CxxFrameHandler4` or `__C_specific_handler` within first 96 bytes.
            if let Some(body) = pe.read_bytes_rva(cur, 96) {
                for i in 0..body.len().saturating_sub(6) {
                    if body[i] == 0xe8 || body[i] == 0xe9 {
                        let disp = i32::from_le_bytes(body[i + 1..i + 5].try_into().unwrap());
                        let tgt = (cur as i64 + i as i64 + 5 + disp as i64) as u32;
                        if let Some(tc) = pe.read_bytes_rva(tgt, 6) {
                            if tc[0] == 0xff && tc[1] == 0x25 {
                                let d2 = i32::from_le_bytes(tc[2..6].try_into().unwrap());
                                let iat = (tgt as i64 + 6 + d2 as i64) as u32;
                                if let Some(&k) = iat_map.get(&iat) {
                                    return Some(k);
                                }
                            }
                        }
                    } else if body[i] == 0xff && (body[i + 1] == 0x15 || body[i + 1] == 0x25) {
                        let disp = i32::from_le_bytes(body[i + 2..i + 6].try_into().unwrap());
                        let iat = (cur as i64 + i as i64 + 6 + disp as i64) as u32;
                        if let Some(&k) = iat_map.get(&iat) {
                            return Some(k);
                        }
                    }
                }
            }
            return None;
        }
    }
    None
}

fn build_personality_iat_map(pe: &PeImage) -> BTreeMap<u32, PersonalityKind> {
    let mut map = BTreeMap::new();
    for (needle, kind) in [
        ("__gxx_personality_seh0", PersonalityKind::GxxPersonalitySeh0),
        ("__CxxFrameHandler3", PersonalityKind::CxxFrameHandler3),
        ("__CxxFrameHandler4", PersonalityKind::CxxFrameHandler4),
        ("__C_specific_handler", PersonalityKind::CSpecificHandler),
    ] {
        for rva in pe.import_iat_rvas_matching(|n| n.contains(needle)) {
            map.insert(rva, kind);
        }
    }
    map
}

/// Parse the x64 `UNWIND_INFO` exception handler and LSDA for a single `.pdata` entry.
pub fn parse_pdata_eh(
    pe: &PeImage,
    beg_rva: u32,
    end_rva: u32,
    unwind_rva: u32,
    iat_map: &BTreeMap<u32, PersonalityKind>,
) -> Option<ParsedEhInfo> {
    let uo = pe.rva_to_off(unwind_rva)?;
    if uo + 4 > pe.raw.len() {
        return None;
    }
    let flags = pe.raw[uo] >> 3;
    if (flags & 3) == 0 || (flags & 4) != 0 {
        return None;
    }
    let ncodes = pe.raw[uo + 2] as usize;
    let aligned = (ncodes + 1) & !1;
    let eh_off = uo + 4 + aligned * 2;
    if eh_off + 4 > pe.raw.len() {
        return None;
    }
    let handler_rva = u32::from_le_bytes(pe.raw[eh_off..eh_off + 4].try_into().ok()?);
    let lsda_off = eh_off + 4;
    let lsda_rva = unwind_rva + 4 + (aligned * 2) as u32 + 4;
    let lsda_slice = pe.raw.get(lsda_off..(lsda_off + 4096).min(pe.raw.len()))?;

    let hinted = resolve_personality_by_iat(pe, handler_rva, iat_map);

    // 1. Try hinted personality first.
    if let Some(kind) = hinted {
        match kind {
            PersonalityKind::GxxPersonalitySeh0 => {
                if let Some((sites, act)) = parse_gcc_lsda(beg_rva, end_rva, lsda_slice) {
                    return Some(ParsedEhInfo {
                        fn_beg_rva: beg_rva,
                        fn_end_rva: end_rva,
                        handler_rva,
                        lsda_rva,
                        personality: kind,
                        call_sites: sites,
                        action_table: act,
                    });
                }
            }
            PersonalityKind::CSpecificHandler => {
                if let Some(sites) = parse_msvc_scope_table(beg_rva, end_rva, lsda_slice) {
                    return Some(ParsedEhInfo {
                        fn_beg_rva: beg_rva,
                        fn_end_rva: end_rva,
                        handler_rva,
                        lsda_rva,
                        personality: kind,
                        call_sites: sites,
                        action_table: Vec::new(),
                    });
                }
            }
            PersonalityKind::CxxFrameHandler3 => {
                if let Some(sites) = parse_msvc_cxx_fh3(pe, beg_rva, end_rva, lsda_rva) {
                    return Some(ParsedEhInfo {
                        fn_beg_rva: beg_rva,
                        fn_end_rva: end_rva,
                        handler_rva,
                        lsda_rva,
                        personality: kind,
                        call_sites: sites,
                        action_table: Vec::new(),
                    });
                }
            }
            PersonalityKind::CxxFrameHandler4 => {
                if let Some(sites) = parse_msvc_cxx_fh4(pe, beg_rva, end_rva, lsda_rva) {
                    return Some(ParsedEhInfo {
                        fn_beg_rva: beg_rva,
                        fn_end_rva: end_rva,
                        handler_rva,
                        lsda_rva,
                        personality: kind,
                        call_sites: sites,
                        action_table: Vec::new(),
                    });
                }
            }
            _ => {}
        }
    }

    // 2. Structural detection for statically linked personalities (e.g. MinGW KittyToy.exe
    //    statically links `__gxx_personality_seh0` into `.text` with no IAT entry).
    if let Some(sites) = parse_msvc_cxx_fh3(pe, beg_rva, end_rva, lsda_rva) {
        return Some(ParsedEhInfo {
            fn_beg_rva: beg_rva,
            fn_end_rva: end_rva,
            handler_rva,
            lsda_rva,
            personality: PersonalityKind::CxxFrameHandler3,
            call_sites: sites,
            action_table: Vec::new(),
        });
    }
    if let Some(sites) = parse_msvc_scope_table(beg_rva, end_rva, lsda_slice) {
        return Some(ParsedEhInfo {
            fn_beg_rva: beg_rva,
            fn_end_rva: end_rva,
            handler_rva,
            lsda_rva,
            personality: PersonalityKind::CSpecificHandler,
            call_sites: sites,
            action_table: Vec::new(),
        });
    }
    if let Some((sites, act)) = parse_gcc_lsda(beg_rva, end_rva, lsda_slice) {
        return Some(ParsedEhInfo {
            fn_beg_rva: beg_rva,
            fn_end_rva: end_rva,
            handler_rva,
            lsda_rva,
            personality: PersonalityKind::GxxPersonalitySeh0,
            call_sites: sites,
            action_table: act,
        });
    }

    None
}

/// Parse and audit all `.pdata` EH-annotated functions in a PE image.
pub fn parse_all_pe_eh(pe: &PeImage) -> (PeEhAudit, BTreeMap<u32, ParsedEhInfo>) {
    let iat_map = build_personality_iat_map(pe);
    let mut audit = PeEhAudit {
        total_pdata: pe.pdata.len(),
        ..Default::default()
    };
    let mut parsed_map = BTreeMap::new();

    for p in &pe.pdata {
        if (p.flags & 3) == 0 || (p.flags & 4) != 0 {
            continue;
        }
        audit.eh_annotated += 1;
        match parse_pdata_eh(pe, p.beg_rva, p.end_rva, p.unwind_rva, &iat_map) {
            Some(info) => {
                audit.parsed_ok += 1;
                audit.total_call_sites += info.call_sites.len();
                for cs in &info.call_sites {
                    if cs.is_cleanup_only {
                        audit.cleanup_only_sites += 1;
                    } else if cs.landing_pad_rva != 0 {
                        audit.catch_sites += 1;
                    }
                }
                let key = format!("{:?}", info.personality);
                *audit.by_personality.entry(key).or_insert(0) += 1;
                parsed_map.insert(p.beg_rva, info);
            }
            None => {
                audit.parse_failures += 1;
            }
        }
    }
    (audit, parsed_map)
}

/// Audit all `.pdata` EH-annotated functions in a PE image.
pub fn audit_pe_eh(pe: &PeImage) -> PeEhAudit {
    parse_all_pe_eh(pe).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gcc_gxx_personality_seh0_lsda_call_sites() {
        // Synthetic GCC LSDA (lpstart=omit, ttype=omit, cs_enc=uleb128, 2 call sites):
        //   site 0: start=0x10, len=0x20, lp=0x50, action=0 (cleanup only)
        //   site 1: start=0x30, len=0x18, lp=0x64, action=1 (catch handler)
        let lsda: &[u8] = &[
            DW_EH_PE_OMIT,   // lpstart_enc
            DW_EH_PE_OMIT,   // ttype_enc
            DW_EH_PE_ULEB128, // call_site_enc
            8,               // call_site_table_length = 8 bytes
            0x10, 0x20, 0x50, 0x00,
            0x30, 0x18, 0x64, 0x01,
        ];
        let (sites, _act) = parse_gcc_lsda(0x1000, 0x1100, lsda).expect("parse gcc lsda");
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].try_start_rva, 0x1010);
        assert_eq!(sites[0].try_end_rva, 0x1030);
        assert_eq!(sites[0].landing_pad_rva, 0x1050);
        assert!(sites[0].is_cleanup_only);
        assert_eq!(sites[1].try_start_rva, 0x1030);
        assert_eq!(sites[1].try_end_rva, 0x1048);
        assert_eq!(sites[1].landing_pad_rva, 0x1064);
        assert!(!sites[1].is_cleanup_only);
    }

    #[test]
    fn parses_msvc_c_specific_handler_scope_table() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&2u32.to_le_bytes()); // count = 2
        // Entry 0: __except (JumpTarget != 0)
        buf.extend_from_slice(&0x2010u32.to_le_bytes());
        buf.extend_from_slice(&0x2040u32.to_le_bytes());
        buf.extend_from_slice(&0x2080u32.to_le_bytes()); // filter
        buf.extend_from_slice(&0x2090u32.to_le_bytes()); // jump target
        // Entry 1: __finally (JumpTarget == 0)
        buf.extend_from_slice(&0x2040u32.to_le_bytes());
        buf.extend_from_slice(&0x2060u32.to_le_bytes());
        buf.extend_from_slice(&0x20a0u32.to_le_bytes()); // finally handler
        buf.extend_from_slice(&0u32.to_le_bytes());

        let sites = parse_msvc_scope_table(0x2000, 0x2100, &buf).expect("parse scope table");
        assert_eq!(sites.len(), 2);
        assert!(!sites[0].is_cleanup_only);
        assert_eq!(sites[0].landing_pad_rva, 0x2090);
        assert!(sites[1].is_cleanup_only);
        assert_eq!(sites[1].landing_pad_rva, 0x20a0);
    }

    #[test]
    #[ignore]
    fn audit_benchmark_pes_eh_lsda() {
        for path in [
            "/working_dir/c_0df5b0716ec8cf89/artifacts/KittyToy/KittyToy.exe",
            "/working_dir/c_0df5b0716ec8cf89/build_env_archives/AIO-Graphics-Test.exe",
            "/working_dir/c_0df5b0716ec8cf89/hangover_bundle/proot-qemu/d3d11_bc7_sample.exe",
            "/working_dir/c_0df5b0716ec8cf89/hangover_bundle/debian-arm64-rootfs/tmp/cpu_fidelity_suite.exe",
        ] {
            if let Ok(pe) = PeImage::load(path) {
                let a = audit_pe_eh(&pe);
                let eligible = a.total_pdata - a.parse_failures;
                let pct = if a.total_pdata > 0 { 100.0 * eligible as f64 / a.total_pdata as f64 } else { 100.0 };
                println!(
                    "EH_AUDIT {}: pdata={} eh_annotated={} parsed_ok={} fail={} eligible={:.2}% call_sites={} (cleanup={} catch={}) by_pers={:?}",
                    path.rsplit('/').next().unwrap_or(path),
                    a.total_pdata, a.eh_annotated, a.parsed_ok, a.parse_failures,
                    pct, a.total_call_sites, a.cleanup_only_sites, a.catch_sites, a.by_personality
                );
            }
        }
    }
}
