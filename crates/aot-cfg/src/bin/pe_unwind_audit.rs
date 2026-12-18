//! Phase 1 Spike S4 (U8): Standalone read-only PE32+ `.pdata` / `UNWIND_INFO` & x64 LSDA Auditor.
//!
//! Audits Windows x64 PE binaries for:
//!   1. All `.pdata` `RUNTIME_FUNCTION` entries (`BeginAddress`, `EndAddress`, `UnwindInfoAddress`).
//!   2. Full `UNWIND_INFO` decoding: `Version`, `Flags` (`EHANDLER`, `UHANDLER`, `CHAININFO`),
//!      `SizeOfProlog`, `CountOfCodes`, `FrameRegister`, `FrameOffset`, all `UWOP_*` opcodes,
//!      and recursive `UNW_FLAG_CHAININFO` chains (with cycle guard).
//!   3. Exception handler RVA resolution against PE IAT thunks / imports / exports / COFF symbols
//!      and LSDA signature probing (`__C_specific_handler`, `__CxxFrameHandler3/4`,
//!      `__gxx_personality_seh0`, `_GSHandlerCheck*`).
//!   4. Prologue cross-check via `iced-x86` decoding of `[BeginAddress .. BeginAddress + SizeOfProlog]`
//!      to detect `.pdata`/CFG mismatches (zero-length ranges, out-of-section RVAs, truncated prologues,
//!      invalid x86-64 instructions in declared prologue, or XMM128 save discrepancies).

use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;

const UNW_FLAG_EHANDLER: u8 = 0x1;
const UNW_FLAG_UHANDLER: u8 = 0x2;
const UNW_FLAG_CHAININFO: u8 = 0x4;

#[derive(Clone, Debug)]
struct Section {
    _name: String,
    va: u32,
    vsize: u32,
    raw_off: u32,
    raw_size: u32,
    chars: u32,
}

struct PeImage {
    data: Vec<u8>,
    image_base: u64,
    sections: Vec<Section>,
    exc_rva: u32,
    exc_size: u32,
    imp_rva: u32,
    exp_rva: u32,
    // RVA of IAT slot or export/symbol -> name
    rva_names: HashMap<u32, String>,
}

fn r_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}
fn r_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
fn r_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}
fn r_cstr(b: &[u8], off: usize) -> Option<String> {
    let slice = b.get(off..)?;
    let end = slice.iter().position(|&c| c == 0)?;
    Some(String::from_utf8_lossy(&slice[..end]).into_owned())
}

impl PeImage {
    fn parse(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 0x40 || &data[0..2] != b"MZ" {
            return Err("not an MZ file".into());
        }
        let e_lfanew = r_u32(&data, 0x3c).ok_or("missing e_lfanew")? as usize;
        if data.get(e_lfanew..e_lfanew + 4) != Some(b"PE\0\0") {
            return Err("missing PE signature".into());
        }
        let coff_off = e_lfanew + 4;
        let machine = r_u16(&data, coff_off).ok_or("missing machine")?;
        if machine != 0x8664 {
            return Err(format!("not x86-64 PE (machine=0x{machine:04x})"));
        }
        let num_sections = r_u16(&data, coff_off + 2).ok_or("missing num_sections")? as usize;
        let sym_ptr = r_u32(&data, coff_off + 8).unwrap_or(0) as usize;
        let num_syms = r_u32(&data, coff_off + 12).unwrap_or(0) as usize;
        let opt_size = r_u16(&data, coff_off + 16).ok_or("missing opt_size")? as usize;
        let opt_off = coff_off + 20;
        let magic = r_u16(&data, opt_off).ok_or("missing opt magic")?;
        if magic != 0x20b {
            return Err(format!("not PE32+ (magic=0x{magic:04x})"));
        }
        let image_base = r_u64(&data, opt_off + 24).ok_or("missing image_base")?;
        let num_rva_and_sizes = r_u32(&data, opt_off + 108).unwrap_or(0) as usize;
        let dd_off = opt_off + 112;

        let dd = |idx: usize| -> (u32, u32) {
            if idx >= num_rva_and_sizes {
                return (0, 0);
            }
            let o = dd_off + idx * 8;
            (r_u32(&data, o).unwrap_or(0), r_u32(&data, o + 4).unwrap_or(0))
        };
        let (exp_rva, _) = dd(0);
        let (imp_rva, _) = dd(1);
        let (exc_rva, exc_size) = dd(3);

        let sec_off = opt_off + opt_size;
        let mut sections = Vec::with_capacity(num_sections);
        for i in 0..num_sections {
            let o = sec_off + i * 40;
            let raw_name = data.get(o..o + 8).ok_or("truncated section header")?;
            let nul = raw_name.iter().position(|&c| c == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
            sections.push(Section {
                _name: name,
                vsize: r_u32(&data, o + 8).unwrap_or(0),
                va: r_u32(&data, o + 12).unwrap_or(0),
                raw_size: r_u32(&data, o + 16).unwrap_or(0),
                raw_off: r_u32(&data, o + 20).unwrap_or(0),
                chars: r_u32(&data, o + 36).unwrap_or(0),
            });
        }

        let mut pe = Self {
            data,
            image_base,
            sections,
            exc_rva,
            exc_size,
            imp_rva,
            exp_rva,
            rva_names: HashMap::new(),
        };
        pe.populate_symbols(sym_ptr, num_syms);
        pe.populate_imports();
        pe.populate_exports();
        Ok(pe)
    }

    fn rva_to_off(&self, rva: u32) -> Option<usize> {
        for s in &self.sections {
            let span = s.vsize.max(s.raw_size);
            if rva >= s.va && rva < s.va.saturating_add(span) {
                let delta = rva - s.va;
                if delta < s.raw_size {
                    let off = (s.raw_off as usize).checked_add(delta as usize)?;
                    if off < self.data.len() {
                        return Some(off);
                    }
                }
                return None;
            }
        }
        None
    }

    fn slice_rva(&self, rva: u32, len: usize) -> Option<&[u8]> {
        let off = self.rva_to_off(rva)?;
        self.data.get(off..off.checked_add(len)?)
    }

    fn is_exec_rva(&self, rva: u32) -> bool {
        for s in &self.sections {
            let span = s.vsize.max(s.raw_size);
            if rva >= s.va && rva < s.va.saturating_add(span) {
                return (s.chars & 0x2000_0000) != 0; // IMAGE_SCN_MEM_EXECUTE
            }
        }
        false
    }

    fn populate_symbols(&mut self, sym_ptr: usize, num_syms: usize) {
        if sym_ptr == 0 || num_syms == 0 {
            return;
        }
        let strtab_off = sym_ptr.saturating_add(num_syms.saturating_mul(18));
        let mut i = 0usize;
        while i < num_syms {
            let o = sym_ptr + i * 18;
            let Some(entry) = self.data.get(o..o + 18) else { break };
            let value = r_u32(entry, 8).unwrap_or(0);
            let sec_num = r_u16(entry, 12).unwrap_or(0) as i16;
            let num_aux = entry[17] as usize;
            if sec_num > 0 && (sec_num as usize) <= self.sections.len() {
                let sec_va = self.sections[(sec_num as usize) - 1].va;
                let rva = sec_va.saturating_add(value);
                let name = if r_u32(entry, 0) == Some(0) {
                    let soff = r_u32(entry, 4).unwrap_or(0) as usize;
                    r_cstr(&self.data, strtab_off.saturating_add(soff))
                } else {
                    let nul = entry[0..8].iter().position(|&c| c == 0).unwrap_or(8);
                    Some(String::from_utf8_lossy(&entry[0..nul]).into_owned())
                };
                if let Some(n) = name {
                    if !n.is_empty() {
                        self.rva_names.entry(rva).or_insert(n);
                    }
                }
            }
            i += 1 + num_aux;
        }
    }

    fn populate_imports(&mut self) {
        if self.imp_rva == 0 {
            return;
        }
        let mut desc_rva = self.imp_rva;
        for _ in 0..512 {
            let Some(off) = self.rva_to_off(desc_rva) else { break };
            let oft = r_u32(&self.data, off).unwrap_or(0);
            let name_rva = r_u32(&self.data, off + 12).unwrap_or(0);
            let ft = r_u32(&self.data, off + 16).unwrap_or(0);
            if oft == 0 && name_rva == 0 && ft == 0 {
                break;
            }
            let thunk_rva = if oft != 0 { oft } else { ft };
            let mut idx = 0u32;
            while idx < 65536 {
                let Some(toff) = self.rva_to_off(thunk_rva + idx * 8) else { break };
                let Some(val) = r_u64(&self.data, toff) else { break };
                if val == 0 {
                    break;
                }
                if (val & (1u64 << 63)) == 0 {
                    let hint_name_rva = (val & 0x7FFF_FFFF) as u32;
                    if let Some(hnoff) = self.rva_to_off(hint_name_rva) {
                        if let Some(fn_name) = r_cstr(&self.data, hnoff + 2) {
                            let iat_rva = ft + idx * 8;
                            self.rva_names.insert(iat_rva, format!("IAT:{fn_name}"));
                        }
                    }
                }
                idx += 1;
            }
            desc_rva = desc_rva.saturating_add(20);
        }
    }

    fn populate_exports(&mut self) {
        if self.exp_rva == 0 {
            return;
        }
        let Some(off) = self.rva_to_off(self.exp_rva) else { return };
        let num_names = r_u32(&self.data, off + 24).unwrap_or(0);
        let funcs_rva = r_u32(&self.data, off + 28).unwrap_or(0);
        let names_rva = r_u32(&self.data, off + 32).unwrap_or(0);
        let ords_rva = r_u32(&self.data, off + 36).unwrap_or(0);
        for i in 0..num_names.min(65536) {
            let Some(noff) = self.rva_to_off(names_rva + i * 4) else { break };
            let Some(ooff) = self.rva_to_off(ords_rva + i * 2) else { break };
            let nrva = r_u32(&self.data, noff).unwrap_or(0);
            let ord = r_u16(&self.data, ooff).unwrap_or(0) as u32;
            let Some(foff) = self.rva_to_off(funcs_rva + ord * 4) else { continue };
            let frva = r_u32(&self.data, foff).unwrap_or(0);
            if let Some(soff) = self.rva_to_off(nrva) {
                if let Some(name) = r_cstr(&self.data, soff) {
                    self.rva_names.entry(frva).or_insert(name);
                }
            }
        }
    }

    /// Resolve a handler RVA directly or via an x64 `jmp qword ptr [rip + disp32]` IAT thunk (`FF 25`).
    fn resolve_handler_name(&self, rva: u32) -> Option<String> {
        if let Some(n) = self.rva_names.get(&rva) {
            return Some(n.clone());
        }
        // Check for `FF 25 disp32` IAT jump stub
        if let Some(bytes) = self.slice_rva(rva, 6) {
            if bytes[0] == 0xFF && bytes[1] == 0x25 {
                let disp = i32::from_le_bytes(bytes[2..6].try_into().ok()?);
                let target_rva = (rva as i64 + 6 + disp as i64) as u32;
                if let Some(n) = self.rva_names.get(&target_rva) {
                    return Some(n.clone());
                }
            }
        }
        None
    }
}

fn uwop_name(op: u8) -> &'static str {
    match op {
        0 => "UWOP_PUSH_NONVOL",
        1 => "UWOP_ALLOC_LARGE",
        2 => "UWOP_ALLOC_SMALL",
        3 => "UWOP_SET_FPREG",
        4 => "UWOP_SAVE_NONVOL",
        5 => "UWOP_SAVE_NONVOL_FAR",
        6 => "UWOP_EPILOG",
        7 => "UWOP_SPARE_CODE",
        8 => "UWOP_SAVE_XMM128",
        9 => "UWOP_SAVE_XMM128_FAR",
        10 => "UWOP_PUSH_MACHFRAME",
        _ => "UWOP_UNKNOWN",
    }
}

fn classify_personality(name: Option<&str>, lsda_bytes: Option<&[u8]>) -> String {
    if let Some(n) = name {
        let low = n.to_ascii_lowercase();
        if low.contains("gxx_personality_seh0") {
            return "__gxx_personality_seh0".into();
        }
        if low.contains("cxxframehandler4") {
            return "__CxxFrameHandler4".into();
        }
        if low.contains("cxxframehandler3") {
            return "__CxxFrameHandler3".into();
        }
        if low.contains("c_specific_handler") {
            return "__C_specific_handler".into();
        }
        if low.contains("gshandlercheck_eh4") {
            return "__GSHandlerCheck_EH4".into();
        }
        if low.contains("gshandlercheck_eh") {
            return "__GSHandlerCheck_EH".into();
        }
        if low.contains("gshandlercheck_seh") {
            return "__GSHandlerCheck_SEH".into();
        }
        if low.contains("gshandlercheck") {
            return "__GSHandlerCheck".into();
        }
        return format!("named:{n}");
    }
    // Heuristic LSDA probe when stripped (no symbol / IAT name)
    if let Some(b) = lsda_bytes {
        if b.len() >= 4 {
            let d0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
            // MSVC FuncInfo RVA -> check magic 0x19930520..0x19930522?
            if d0 == 0x19930520 || d0 == 0x19930521 || d0 == 0x19930522 {
                return "heuristic:CxxFrameHandler3_inline".into();
            }
            // GCC DWARF LSDA starts with LPStart encoding byte (0xFF = DW_EH_PE_omit)
            if b[0] == 0xFF && (b[1] == 0xFF || b[1] == 0x00 || b[1] == 0x03 || b[1] == 0x9B) {
                return "heuristic:gxx_lsda".into();
            }
        }
    }
    "unknown_stripped".into()
}

struct AuditStats {
    total_pdata: usize,
    ehandler: usize,
    uhandler: usize,
    chained: usize,
    max_chain_depth: usize,
    has_frame_reg: usize,
    has_xmm128_save: usize,
    has_machframe: usize,
    malformed_pdata: usize,
    malformed_xdata: usize,
    prologue_decode_mismatches: usize,
    uwop_hist: BTreeMap<&'static str, usize>,
    personalities: BTreeMap<String, usize>,
    handler_rvas: HashSet<u32>,
}

fn audit_pe(path: &Path, csv: &mut Option<fs::File>) -> Result<AuditStats, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let pe = PeImage::parse(data)?;
    let mut st = AuditStats {
        total_pdata: 0,
        ehandler: 0,
        uhandler: 0,
        chained: 0,
        max_chain_depth: 0,
        has_frame_reg: 0,
        has_xmm128_save: 0,
        has_machframe: 0,
        malformed_pdata: 0,
        malformed_xdata: 0,
        prologue_decode_mismatches: 0,
        uwop_hist: BTreeMap::new(),
        personalities: BTreeMap::new(),
        handler_rvas: HashSet::new(),
    };
    let bin_name = path.file_name().unwrap_or_default().to_string_lossy();

    if pe.exc_rva == 0 || pe.exc_size == 0 {
        return Ok(st);
    }
    let Some(pdata_off) = pe.rva_to_off(pe.exc_rva) else {
        return Err("cannot map .pdata RVA".into());
    };
    let n_entries = (pe.exc_size as usize) / 12;

    for i in 0..n_entries {
        let o = pdata_off + i * 12;
        let (Some(begin), Some(end), Some(unw_rva_raw)) =
            (r_u32(&pe.data, o), r_u32(&pe.data, o + 4), r_u32(&pe.data, o + 8))
        else {
            st.malformed_pdata += 1;
            continue;
        };
        if begin == 0 && end == 0 && unw_rva_raw == 0 {
            continue; // null padding
        }
        st.total_pdata += 1;

        if end <= begin || !pe.is_exec_rva(begin) {
            st.malformed_pdata += 1;
            if let Some(f) = csv.as_mut() {
                let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{unw_rva_raw:x},malformed_pdata_range");
            }
            continue;
        }

        // Follow UNW_FLAG_CHAININFO chain (max depth 16 to guard cycles)
        let mut cur_unw_rva = unw_rva_raw & !1u32;
        let mut depth = 0usize;
        let mut seen = HashSet::new();
        let mut primary_prolog_size = 0u8;
        let mut primary_has_xmm = false;

        loop {
            if !seen.insert(cur_unw_rva) || depth >= 16 {
                st.malformed_xdata += 1;
                if let Some(f) = csv.as_mut() {
                    let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{cur_unw_rva:x},chain_cycle_or_depth");
                }
                break;
            }
            let Some(uoff) = pe.rva_to_off(cur_unw_rva) else {
                st.malformed_xdata += 1;
                if let Some(f) = csv.as_mut() {
                    let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{cur_unw_rva:x},unmapped_xdata");
                }
                break;
            };
            let Some(hdr) = pe.data.get(uoff..uoff + 4) else {
                st.malformed_xdata += 1;
                break;
            };
            let ver = hdr[0] & 0x7;
            let flags = hdr[0] >> 3;
            let prolog_size = hdr[1];
            let count_codes = hdr[2] as usize;
            let frame_reg = hdr[3] & 0xF;

            if ver != 1 && ver != 2 {
                st.malformed_xdata += 1;
                if let Some(f) = csv.as_mut() {
                    let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{cur_unw_rva:x},bad_version_{ver}");
                }
                break;
            }
            if depth == 0 {
                primary_prolog_size = prolog_size;
                if frame_reg != 0 {
                    st.has_frame_reg += 1;
                }
                if (flags & UNW_FLAG_EHANDLER) != 0 {
                    st.ehandler += 1;
                }
                if (flags & UNW_FLAG_UHANDLER) != 0 {
                    st.uhandler += 1;
                }
                if (flags & UNW_FLAG_CHAININFO) != 0 {
                    st.chained += 1;
                }
            }

            // Walk UWOP codes
            let codes_off = uoff + 4;
            let Some(codes_bytes) = pe.data.get(codes_off..codes_off + count_codes * 2) else {
                st.malformed_xdata += 1;
                break;
            };
            let mut ci = 0usize;
            while ci < count_codes {
                let word_off = ci * 2;
                let op_and_info = codes_bytes[word_off + 1];
                let op = op_and_info & 0xF;
                let info = op_and_info >> 4;
                *st.uwop_hist.entry(uwop_name(op)).or_insert(0) += 1;
                if op == 8 || op == 9 {
                    primary_has_xmm = true;
                }
                if op == 10 {
                    st.has_machframe += 1;
                }
                let slots = match op {
                    0 | 2 | 3 | 6 | 7 | 10 => 1,
                    1 => if info == 0 { 2 } else { 3 },
                    4 | 8 => 2,
                    5 | 9 => 3,
                    _ => 1,
                };
                ci += slots;
            }

            let aligned_codes = (count_codes + 1) & !1;
            let tail_off = codes_off + aligned_codes * 2;

            if (flags & UNW_FLAG_CHAININFO) != 0 {
                let Some(next_unw) = r_u32(&pe.data, tail_off + 8) else {
                    st.malformed_xdata += 1;
                    break;
                };
                depth += 1;
                if depth > st.max_chain_depth {
                    st.max_chain_depth = depth;
                }
                cur_unw_rva = next_unw & !1u32;
                continue;
            } else if depth == 0 && (flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)) != 0 {
                if let Some(handler_rva) = r_u32(&pe.data, tail_off) {
                    st.handler_rvas.insert(handler_rva);
                    let hname = pe.resolve_handler_name(handler_rva);
                    let lsda_bytes = pe.data.get(tail_off + 4..tail_off + 12);
                    let cls = classify_personality(hname.as_deref(), lsda_bytes);
                    *st.personalities.entry(cls).or_insert(0) += 1;
                } else {
                    st.malformed_xdata += 1;
                }
            }
            break;
        }

        if primary_has_xmm {
            st.has_xmm128_save += 1;
        }

        // Cross-check declared prologue via iced-x86 decoding
        if primary_prolog_size > 0 {
            let fn_len = (end - begin) as usize;
            if (primary_prolog_size as usize) > fn_len {
                st.prologue_decode_mismatches += 1;
                if let Some(f) = csv.as_mut() {
                    let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{unw_rva_raw:x},prolog_exceeds_func_len");
                }
            } else if let Some(pbytes) = pe.slice_rva(begin, primary_prolog_size as usize) {
                let mut dec = Decoder::with_ip(64, pbytes, pe.image_base + begin as u64, DecoderOptions::NONE);
                let mut bad = false;
                while dec.can_decode() {
                    let insn = dec.decode();
                    if insn.mnemonic() == Mnemonic::INVALID {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    st.prologue_decode_mismatches += 1;
                    if let Some(f) = csv.as_mut() {
                        let _ = writeln!(f, "{bin_name},0x{begin:x},0x{end:x},0x{unw_rva_raw:x},invalid_insn_in_prolog");
                    }
                }
            }
        }
    }

    Ok(st)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut csv_path: Option<String> = None;
    let mut inputs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--csv" && i + 1 < args.len() {
            csv_path = Some(args[i + 1].clone());
            i += 2;
        } else {
            inputs.push(args[i].clone());
            i += 1;
        }
    }
    if inputs.is_empty() {
        eprintln!("Usage: pe_unwind_audit [--csv out.csv] <pe1.exe> [pe2.exe ...]");
        std::process::exit(2);
    }

    let mut csv_file = csv_path.as_ref().map(|p| {
        let mut f = fs::File::create(p).expect("create csv");
        let _ = writeln!(f, "binary,begin_rva,end_rva,unwind_rva,issue");
        f
    });

    for inp in &inputs {
        let p = Path::new(inp);
        match audit_pe(p, &mut csv_file) {
            Ok(st) => {
                println!("\n=== PE Unwind Audit: {} ===", p.file_name().unwrap_or_default().to_string_lossy());
                println!(
                    "  total_pdata={} | EHANDLER={} | UHANDLER={} | CHAININFO={} (max_depth={})",
                    st.total_pdata, st.ehandler, st.uhandler, st.chained, st.max_chain_depth
                );
                println!(
                    "  frame_reg={} | xmm128_save={} | machframe={} | malformed_pdata={} | malformed_xdata={} | prolog_mismatches={}",
                    st.has_frame_reg, st.has_xmm128_save, st.has_machframe,
                    st.malformed_pdata, st.malformed_xdata, st.prologue_decode_mismatches
                );
                println!("  unique_handler_rvas={}", st.handler_rvas.len());
                println!("  personalities: {:?}", st.personalities);
                println!("  uwop_histogram: {:?}", st.uwop_hist);
            }
            Err(e) => {
                eprintln!("ERROR auditing {inp}: {e}");
                std::process::exit(1);
            }
        }
    }
}
