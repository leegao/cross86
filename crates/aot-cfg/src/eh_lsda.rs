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

/// Resolve an imported personality name if `handler_rva` is an `ff 25 <disp32>` IAT thunk.
fn resolve_personality_by_iat(
    pe: &PeImage,
    handler_rva: u32,
    iat_map: &BTreeMap<u32, PersonalityKind>,
) -> Option<PersonalityKind> {
    if let Some(&k) = iat_map.get(&handler_rva) {
        return Some(k);
    }
    let code = pe.read_bytes_rva(handler_rva, 6)?;
    if code[0] == 0xff && code[1] == 0x25 {
        let disp = i32::from_le_bytes(code[2..6].try_into().ok()?);
        let iat_rva = (handler_rva as i64 + 6 + disp as i64) as u32;
        if let Some(&k) = iat_map.get(&iat_rva) {
            return Some(k);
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

/// Audit all `.pdata` EH-annotated functions in a PE image.
pub fn audit_pe_eh(pe: &PeImage) -> PeEhAudit {
    let iat_map = build_personality_iat_map(pe);
    let mut audit = PeEhAudit {
        total_pdata: pe.pdata.len(),
        ..Default::default()
    };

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
            }
            None => {
                audit.parse_failures += 1;
            }
        }
    }
    audit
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
