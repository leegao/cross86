pub mod abi_shape;
pub use abi_shape::*;
pub mod eh_lsda;
pub mod pdata_summary;
pub use pdata_summary::*;
pub mod pdata_verify;
pub use pdata_verify::*;
pub mod rai_safe;
pub use rai_safe::*;
pub mod jump_tables;
pub use jump_tables::*;
pub mod liveness;
pub use liveness::*;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;

use aarch64_ir::{GuestMode, MemoryOrder, Opcode, StateSlot};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use x86_lifter::{BlockEntry, DecodedBlock, LiftOptions, SoftwareInterruptAbi, lift};

pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

pub struct PeSection {
    pub name: String,
    pub rva: u32,
    pub vsize: u32,
    pub raw_ptr: u32,
    pub raw_size: u32,
    pub characteristics: u32,
}

pub struct PdataRaw {
    pub beg_rva: u32,
    pub end_rva: u32,
    pub unwind_rva: u32,
    pub flags: u8,
    pub chain_parent_beg: Option<u32>,
}

#[derive(Clone)]
pub struct FunctionSpanSet {
    pub root_rva: u32,
    pub spans: Vec<(u32, u32)>,
    pub unwind_flags: u8,
    pub is_leaf_discovered: bool,
}

impl FunctionSpanSet {
    pub fn has_eh_or_uh(&self) -> bool {
        (self.unwind_flags & 3) != 0
    }
    pub fn contains(&self, rva: u32) -> bool {
        self.spans.iter().any(|&(b, e)| rva >= b && rva < e)
    }
    pub fn span_end_for(&self, rva: u32) -> Option<u32> {
        self.spans
            .iter()
            .find(|&&(b, e)| rva >= b && rva < e)
            .map(|&(_, e)| e)
    }
}

pub struct PeImage {
    pub raw: Vec<u8>,
    pub image_base: u64,
    pub image_size: u64,
    pub entry_point_rva: u32,
    pub export_rvas: Vec<u32>,
    pub sections: Vec<PeSection>,
    pub pdata: Vec<PdataRaw>,
    pub has_volatile_metadata: bool,
    /// Sorted RVAs from `IMAGE_VOLATILE_METADATA.VolatileAccessTable` (must remain TSO-ordered).
    pub volatile_access_rvas: std::collections::BTreeSet<u32>,
    /// `(start_rva, end_rva)` half-open ranges from `IMAGE_VOLATILE_METADATA.VolatileInfoRangeTable`.
    pub volatile_info_ranges: Vec<(u32, u32)>,
    pub has_writable_code_section: bool,
}

impl PeImage {
    /// Scan the PE32+ import directory and return IAT slot RVAs whose imported symbol name
    /// satisfies `pred` (case-insensitive matching is up to `pred`).
    pub fn import_iat_rvas_matching<F: Fn(&str) -> bool>(&self, pred: F) -> std::collections::BTreeSet<u32> {
        let mut out = std::collections::BTreeSet::new();
        if self.raw.len() < 0x100 {
            return out;
        }
        let pe_off = u32::from_le_bytes(self.raw[0x3c..0x40].try_into().unwrap()) as usize;
        let opt_off = pe_off + 24;
        if opt_off + 128 > self.raw.len() {
            return out;
        }
        let imp_rva = u32::from_le_bytes(self.raw[opt_off + 112 + 8..opt_off + 112 + 12].try_into().unwrap());
        if imp_rva == 0 {
            return out;
        }
        let mut desc_rva = imp_rva;
        for _ in 0..4096 {
            let Some(desc) = self.read_bytes_rva(desc_rva, 20) else { break };
            let orig_first_thunk = u32::from_le_bytes(desc[0..4].try_into().unwrap());
            let name_rva = u32::from_le_bytes(desc[12..16].try_into().unwrap());
            let first_thunk = u32::from_le_bytes(desc[16..20].try_into().unwrap());
            if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
                break;
            }
            let lookup_rva = if orig_first_thunk != 0 { orig_first_thunk } else { first_thunk };
            if lookup_rva != 0 && first_thunk != 0 {
                for idx in 0u32..16384 {
                    let Some(tb) = self.read_bytes_rva(lookup_rva.wrapping_add(idx * 8), 8) else { break };
                    let entry = u64::from_le_bytes(tb.try_into().unwrap());
                    if entry == 0 {
                        break;
                    }
                    if (entry & (1u64 << 63)) != 0 {
                        continue; // import by ordinal
                    }
                    let hint_name_rva = (entry & 0x7fff_ffff) as u32;
                    if let Some(nb) = self.read_bytes_rva(hint_name_rva.wrapping_add(2), 64) {
                        let len = nb.iter().position(|&b| b == 0).unwrap_or(nb.len());
                        if let Ok(sym) = std::str::from_utf8(&nb[..len]) {
                            if pred(sym) {
                                out.insert(first_thunk.wrapping_add(idx * 8));
                            }
                        }
                    }
                }
            }
            desc_rva = desc_rva.wrapping_add(20);
        }
        out
    }

    /// Return `[start_va, end_va)` ranges for all read-only, non-writable PE sections
    /// (e.g., `.rdata`, `.text` constant pools) whose contents cannot be mutated by other threads.
    /// Unknown #139: Scan PE32+ Data Directory #5 (`IMAGE_DIRECTORY_ENTRY_BASERELOC`) for
    /// 64-bit `IMAGE_REL_BASED_DIR64` (type 10) relocation entries whose stored VA lies
    /// inside `[image_base, image_base + image_size)`. Used to identify vtable/callback/
    /// function-pointer targets that may be invoked indirectly and must stay `AlignInfo::UNKNOWN`.
    pub fn reloc_target_vas(&self) -> std::collections::BTreeSet<u64> {
        let mut out = std::collections::BTreeSet::new();
        if self.raw.len() < 0x100 {
            return out;
        }
        let pe_off = u32::from_le_bytes(self.raw[0x3c..0x40].try_into().unwrap()) as usize;
        let opt_off = pe_off + 24;
        // DataDirectory[5] = Base Relocation Table at opt_off + 112 + 5*8
        if opt_off + 112 + 48 > self.raw.len() {
            return out;
        }
        let reloc_rva =
            u32::from_le_bytes(self.raw[opt_off + 112 + 40..opt_off + 112 + 44].try_into().unwrap());
        let reloc_size =
            u32::from_le_bytes(self.raw[opt_off + 112 + 44..opt_off + 112 + 48].try_into().unwrap());
        if reloc_rva == 0 || reloc_size < 8 {
            return out;
        }
        let Some(tbl) = self.read_bytes_rva(reloc_rva, reloc_size as usize) else {
            return out;
        };
        let mut off = 0usize;
        let img_end = self.image_base.saturating_add(self.image_size);
        while off + 8 <= tbl.len() {
            let page_rva = u32::from_le_bytes(tbl[off..off + 4].try_into().unwrap());
            let block_sz = u32::from_le_bytes(tbl[off + 4..off + 8].try_into().unwrap()) as usize;
            if block_sz < 8 || off + block_sz > tbl.len() {
                break;
            }
            let mut eoff = off + 8;
            while eoff + 2 <= off + block_sz {
                let entry = u16::from_le_bytes(tbl[eoff..eoff + 2].try_into().unwrap());
                let kind = entry >> 12;
                let delta = (entry & 0x0fff) as u32;
                // IMAGE_REL_BASED_DIR64 = 10
                if kind == 10 {
                    let slot_rva = page_rva.wrapping_add(delta);
                    if let Some(b8) = self.read_bytes_rva(slot_rva, 8) {
                        let target_va = u64::from_le_bytes(b8.try_into().unwrap());
                        if target_va >= self.image_base && target_va < img_end {
                            out.insert(target_va);
                        }
                    }
                }
                eoff += 2;
            }
            off += block_sz;
        }
        out
    }

    pub fn immutable_va_ranges(&self) -> Vec<(u64, u64)> {
        const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
        self.sections
            .iter()
            .filter(|s| {
                (s.characteristics & IMAGE_SCN_MEM_WRITE) == 0
                    && (s.characteristics & IMAGE_SCN_MEM_READ) != 0
            })
            .map(|s| {
                let start = self.image_base + s.rva as u64;
                let len = s.vsize.max(s.raw_size) as u64;
                (start, start + len)
            })
            .collect()
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if raw.len() < 0x100 {
            return Err("file too small".into());
        }
        let pe_off = u32::from_le_bytes(raw[0x3c..0x40].try_into().unwrap()) as usize;
        let num_sec = u16::from_le_bytes(raw[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
        let opt_sz = u16::from_le_bytes(raw[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
        let opt_off = pe_off + 24;
        let entry_point_rva =
            u32::from_le_bytes(raw[opt_off + 16..opt_off + 20].try_into().unwrap());
        let image_base = u64::from_le_bytes(raw[opt_off + 24..opt_off + 32].try_into().unwrap());
        let image_size =
            u32::from_le_bytes(raw[opt_off + 56..opt_off + 60].try_into().unwrap()) as u64;
        let exp_rva =
            u32::from_le_bytes(raw[opt_off + 112..opt_off + 116].try_into().unwrap());
        let exp_sz =
            u32::from_le_bytes(raw[opt_off + 116..opt_off + 120].try_into().unwrap());
        let exc_rva =
            u32::from_le_bytes(raw[opt_off + 112 + 24..opt_off + 112 + 28].try_into().unwrap());
        let exc_sz =
            u32::from_le_bytes(raw[opt_off + 112 + 28..opt_off + 112 + 32].try_into().unwrap());
        let lc_rva =
            u32::from_le_bytes(raw[opt_off + 112 + 80..opt_off + 112 + 84].try_into().unwrap());

        let sec_off = opt_off + opt_sz;
        let mut sections = Vec::with_capacity(num_sec);
        let mut has_writable_code_section = false;
        for i in 0..num_sec {
            let s = sec_off + i * 40;
            let name = String::from_utf8_lossy(&raw[s..s + 8])
                .trim_end_matches('\0')
                .to_string();
            let vsize = u32::from_le_bytes(raw[s + 8..s + 12].try_into().unwrap());
            let rva = u32::from_le_bytes(raw[s + 12..s + 16].try_into().unwrap());
            let raw_size = u32::from_le_bytes(raw[s + 16..s + 20].try_into().unwrap());
            let raw_ptr = u32::from_le_bytes(raw[s + 20..s + 24].try_into().unwrap());
            let characteristics = u32::from_le_bytes(raw[s + 36..s + 40].try_into().unwrap());
            if (characteristics & IMAGE_SCN_MEM_WRITE) != 0
                && (characteristics & IMAGE_SCN_MEM_EXECUTE) != 0
            {
                has_writable_code_section = true;
            }
            sections.push(PeSection {
                name,
                rva,
                vsize,
                raw_ptr,
                raw_size,
                characteristics,
            });
        }

        let mut img = PeImage {
            raw,
            image_base,
            image_size,
            entry_point_rva,
            export_rvas: Vec::new(),
            sections,
            pdata: Vec::new(),
            has_volatile_metadata: false,
            volatile_access_rvas: std::collections::BTreeSet::new(),
            volatile_info_ranges: Vec::new(),
            has_writable_code_section,
        };

        if exp_rva != 0 && exp_sz >= 40 {
            if let Some(eo) = img.rva_to_off(exp_rva) {
                if eo + 40 <= img.raw.len() {
                    let num_funcs = u32::from_le_bytes(img.raw[eo + 20..eo + 24].try_into().unwrap()) as usize;
                    let addr_tbl_rva = u32::from_le_bytes(img.raw[eo + 28..eo + 32].try_into().unwrap());
                    let exp_end = exp_rva.saturating_add(exp_sz);
                    if let Some(ao) = img.rva_to_off(addr_tbl_rva) {
                        for i in 0..num_funcs.min(65536) {
                            let off = ao + i * 4;
                            if off + 4 > img.raw.len() {
                                break;
                            }
                            let fn_rva = u32::from_le_bytes(img.raw[off..off + 4].try_into().unwrap());
                            // Skip null entries and export forwarder strings inside export directory
                            if fn_rva != 0 && !(fn_rva >= exp_rva && fn_rva < exp_end) {
                                if img.exec_section_end(fn_rva).is_some() {
                                    img.export_rvas.push(fn_rva);
                                }
                            }
                        }
                    }
                }
            }
        }

        if lc_rva != 0 {
            if let Some(lo) = img.rva_to_off(lc_rva) {
                if lo + 4 <= img.raw.len() {
                    let sz = u32::from_le_bytes(img.raw[lo..lo + 4].try_into().unwrap()) as usize;
                    if sz >= 0x108 && lo + 0x108 <= img.raw.len() {
                        let vol = u64::from_le_bytes(
                            img.raw[lo + 0x100..lo + 0x108].try_into().unwrap(),
                        );
                        img.has_volatile_metadata = vol != 0;
                        if vol != 0 && vol >= img.image_base {
                            let vm_rva = (vol - img.image_base) as u32;
                            if let Some(vo) = img.rva_to_off(vm_rva) {
                                if vo + 24 <= img.raw.len() {
                                    let vat_rva = u32::from_le_bytes(img.raw[vo + 8..vo + 12].try_into().unwrap());
                                    let vat_sz = u32::from_le_bytes(img.raw[vo + 12..vo + 16].try_into().unwrap()) as usize;
                                    let virt_rva = u32::from_le_bytes(img.raw[vo + 16..vo + 20].try_into().unwrap());
                                    let virt_sz = u32::from_le_bytes(img.raw[vo + 20..vo + 24].try_into().unwrap()) as usize;
                                    if vat_rva != 0 && vat_sz >= 4 {
                                        if let Some(ao) = img.rva_to_off(vat_rva) {
                                            for i in 0..(vat_sz / 4) {
                                                let off = ao + i * 4;
                                                if off + 4 <= img.raw.len() {
                                                    let r = u32::from_le_bytes(img.raw[off..off + 4].try_into().unwrap());
                                                    img.volatile_access_rvas.insert(r);
                                                }
                                            }
                                        }
                                    }
                                    if virt_rva != 0 && virt_sz >= 8 {
                                        if let Some(ro) = img.rva_to_off(virt_rva) {
                                            for i in 0..(virt_sz / 8) {
                                                let off = ro + i * 8;
                                                if off + 8 <= img.raw.len() {
                                                    let start = u32::from_le_bytes(img.raw[off..off + 4].try_into().unwrap());
                                                    let len = u32::from_le_bytes(img.raw[off + 4..off + 8].try_into().unwrap());
                                                    if len > 0 {
                                                        img.volatile_info_ranges.push((start, start.saturating_add(len)));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if exc_rva != 0 {
            if let Some(po) = img.rva_to_off(exc_rva) {
                let count = (exc_sz / 12) as usize;
                img.pdata.reserve(count);
                for i in 0..count {
                    let p = po + i * 12;
                    if p + 12 > img.raw.len() {
                        break;
                    }
                    let beg_rva = u32::from_le_bytes(img.raw[p..p + 4].try_into().unwrap());
                    let end_rva = u32::from_le_bytes(img.raw[p + 4..p + 8].try_into().unwrap());
                    let unwind_rva = u32::from_le_bytes(img.raw[p + 8..p + 12].try_into().unwrap());
                    let mut flags = 0u8;
                    let mut chain_parent_beg = None;
                    if let Some(uo) = img.rva_to_off(unwind_rva) {
                        if uo + 4 <= img.raw.len() {
                            flags = img.raw[uo] >> 3;
                            if (flags & 4) != 0 {
                                let ncodes = img.raw[uo + 2] as usize;
                                let aligned = (ncodes + 1) & !1;
                                let co = uo + 4 + aligned * 2;
                                if co + 4 <= img.raw.len() {
                                    let pb = u32::from_le_bytes(
                                        img.raw[co..co + 4].try_into().unwrap(),
                                    );
                                    chain_parent_beg = Some(pb);
                                }
                            }
                        }
                    }
                    img.pdata.push(PdataRaw {
                        beg_rva,
                        end_rva,
                        unwind_rva,
                        flags,
                        chain_parent_beg,
                    });
                }
            }
        }
        Ok(img)
    }

    pub fn rva_to_off(&self, rva: u32) -> Option<usize> {
        for s in &self.sections {
            let span = s.vsize.max(s.raw_size);
            if rva >= s.rva && rva < s.rva + span {
                let off = s.raw_ptr as usize + (rva - s.rva) as usize;
                if off < self.raw.len() {
                    return Some(off);
                }
            }
        }
        None
    }

    pub fn read_bytes_rva(&self, rva: u32, len: usize) -> Option<&[u8]> {
        let off = self.rva_to_off(rva)?;
        self.raw.get(off..off + len)
    }

    pub fn read_u32_rva(&self, rva: u32) -> Option<u32> {
        let b: [u8; 4] = self.read_bytes_rva(rva, 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    pub fn read_i32_rva(&self, rva: u32) -> Option<i32> {
        let b: [u8; 4] = self.read_bytes_rva(rva, 4)?.try_into().ok()?;
        Some(i32::from_le_bytes(b))
    }

    /// If `rva` lies inside an executable PE section, returns the section's end RVA.
    pub fn exec_section_end(&self, rva: u32) -> Option<u32> {
        for s in &self.sections {
            if (s.characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 {
                continue;
            }
            let span = s.raw_size.min(s.vsize.max(s.raw_size));
            if rva >= s.rva && rva < s.rva.saturating_add(span) {
                return Some(s.rva.saturating_add(span));
            }
        }
        None
    }

    /// Build logical functions from `.pdata` entries, then augment with non-`.pdata`
    /// zero-frame leaf functions discovered from PE exports, entry point, and direct `CALL` targets (M2.4).
    pub fn build_logical_functions(&self) -> Vec<FunctionSpanSet> {
        let mut parent_map: BTreeMap<u32, u32> = BTreeMap::new();
        let mut flags_map: BTreeMap<u32, u8> = BTreeMap::new();
        for p in &self.pdata {
            if let Some(par) = p.chain_parent_beg {
                parent_map.insert(p.beg_rva, par);
            }
            flags_map.insert(p.beg_rva, p.flags);
        }
        let find_root = |mut rva: u32| -> u32 {
            for _ in 0..16 {
                if let Some(&par) = parent_map.get(&rva) {
                    if par == rva {
                        break;
                    }
                    rva = par;
                } else {
                    break;
                }
            }
            rva
        };

        let mut groups: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for p in &self.pdata {
            let root = find_root(p.beg_rva);
            groups.entry(root).or_default().push((p.beg_rva, p.end_rva));
        }
        let mut funcs: Vec<FunctionSpanSet> = groups
            .into_iter()
            .map(|(root_rva, mut spans)| {
                spans.sort_unstable();
                let unwind_flags = flags_map.get(&root_rva).copied().unwrap_or(0);
                FunctionSpanSet {
                    root_rva,
                    spans,
                    unwind_flags,
                    is_leaf_discovered: false,
                }
            })
            .collect();

        let leaves = self.discover_leaf_functions(&funcs);
        funcs.extend(leaves);
        funcs.sort_by_key(|f| f.root_rva);
        funcs
    }

    /// M2.4: Discover zero-frame leaf functions omitted from `.pdata` by seeding from:
    ///   1. PE Export Table RVAs,
    ///   2. PE `AddressOfEntryPoint`,
    ///   3. Direct `CALL rel32` targets scanned from `.pdata` functions and recursively from leaf functions.
    fn discover_leaf_functions(&self, pdata_funcs: &[FunctionSpanSet]) -> Vec<FunctionSpanSet> {
        let mut pdata_spans: Vec<(u32, u32)> = Vec::new();
        for f in pdata_funcs {
            for &(b, e) in &f.spans {
                if e > b {
                    pdata_spans.push((b, e));
                }
            }
        }
        pdata_spans.sort_unstable();

        let is_in_pdata = |rva: u32| -> bool {
            let idx = pdata_spans.partition_point(|&(b, _)| b <= rva);
            if idx == 0 {
                return false;
            }
            let (b, e) = pdata_spans[idx - 1];
            rva >= b && rva < e
        };

        let next_pdata_beg = |rva: u32| -> u32 {
            let idx = pdata_spans.partition_point(|&(b, _)| b <= rva);
            pdata_spans.get(idx).map(|&(b, _)| b).unwrap_or(u32::MAX)
        };

        let mut leaf_seeds: BTreeSet<u32> = BTreeSet::new();
        let mut lea_only_seeds: BTreeSet<u32> = BTreeSet::new();
        let mut seed_wl: VecDeque<u32> = VecDeque::new();
        let enqueue_seed = |rva: u32, seeds: &mut BTreeSet<u32>, lea_only: &mut BTreeSet<u32>, wl: &mut VecDeque<u32>| {
            if rva != 0 && self.exec_section_end(rva).is_some() && !is_in_pdata(rva) {
                lea_only.remove(&rva);
                if seeds.insert(rva) {
                    wl.push_back(rva);
                }
            }
        };

        // 1. Entry point & PE exports
        enqueue_seed(self.entry_point_rva, &mut leaf_seeds, &mut lea_only_seeds, &mut seed_wl);
        for &exp_rva in &self.export_rvas {
            enqueue_seed(exp_rva, &mut leaf_seeds, &mut lea_only_seeds, &mut seed_wl);
        }

        // 2. Scan all `.pdata` spans for direct CALL targets and RIP-relative LEA code pointers
        // (Unknown #148: discovers `.pdata`-less asm helpers like HUF_decompress4X1/4X2_fast_asm_loop
        // invoked via function pointer).
        for &(beg, end) in &pdata_spans {
            let Some(bytes) = self.read_bytes_rva(beg, (end - beg) as usize) else {
                continue;
            };
            let mut dec = Decoder::with_ip(64, bytes, self.image_base + beg as u64, DecoderOptions::NONE);
            while dec.can_decode() {
                let insn = dec.decode();
                if insn.is_invalid() {
                    break;
                }
                if insn.flow_control() == FlowControl::Call {
                    let t = insn.near_branch_target();
                    if t >= self.image_base && t < self.image_base + self.image_size {
                        enqueue_seed((t - self.image_base) as u32, &mut leaf_seeds, &mut lea_only_seeds, &mut seed_wl);
                    }
                } else if insn.mnemonic() == Mnemonic::Lea && insn.is_ip_rel_memory_operand() {
                    let t = insn.ip_rel_memory_address();
                    if t >= self.image_base && t < self.image_base + self.image_size {
                        let trva = (t - self.image_base) as u32;
                        if trva != 0 && self.exec_section_end(trva).is_some() && !is_in_pdata(trva) {
                            if let Some(b4) = self.read_bytes_rva(trva, 4) {
                                if b4[0] != 0xcc && !(b4[0] == 0x00 && b4[1] == 0x00) {
                                    let mut probe = Decoder::with_ip(64, b4, t, DecoderOptions::NONE);
                                    let first = probe.decode();
                                    if !first.is_invalid()
                                        && !matches!(first.mnemonic(), Mnemonic::Int3 | Mnemonic::Ud2 | Mnemonic::Hlt | Mnemonic::Nop)
                                    {
                                        if leaf_seeds.insert(trva) {
                                            lea_only_seeds.insert(trva);
                                            seed_wl.push_back(trva);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Fixed-point BFS over leaf seeds to discover nested leaf callees & compute raw spans
        let mut raw_spans: BTreeMap<u32, u32> = BTreeMap::new();
        while let Some(root_rva) = seed_wl.pop_front() {
            let Some(sec_end) = self.exec_section_end(root_rva) else {
                continue;
            };
            let hard_limit = sec_end
                .min(next_pdata_beg(root_rva))
                .min(root_rva.saturating_add(16384));
            if hard_limit <= root_rva {
                continue;
            }
            let mut visited: BTreeSet<u32> = BTreeSet::new();
            let mut bb_wl: VecDeque<u32> = VecDeque::new();
            bb_wl.push_back(root_rva);
            let mut max_end: u32 = root_rva;
            let mut valid_first = false;
            let mut saw_valid_exit = false;
            let mut saw_invalid = false;

            while let Some(bb_rva) = bb_wl.pop_front() {
                if !visited.insert(bb_rva) || bb_rva < root_rva || bb_rva >= hard_limit {
                    continue;
                }
                let Some(bytes) = self.read_bytes_rva(bb_rva, (hard_limit - bb_rva) as usize) else {
                    continue;
                };
                let mut dec = Decoder::with_ip(64, bytes, self.image_base + bb_rva as u64, DecoderOptions::NONE);
                while dec.can_decode() {
                    let insn = dec.decode();
                    if insn.is_invalid() {
                        saw_invalid = true;
                        break;
                    }
                    let mn = insn.mnemonic();
                    if matches!(mn, Mnemonic::Int3 | Mnemonic::Ud2 | Mnemonic::Hlt) {
                        saw_invalid = true;
                        break;
                    }
                    if bb_rva == root_rva && !valid_first {
                        valid_first = true;
                    }
                    let next_rva = (insn.next_ip() - self.image_base) as u32;
                    if next_rva > max_end {
                        max_end = next_rva;
                    }
                    match insn.flow_control() {
                        FlowControl::Next | FlowControl::XbeginXabortXend => {
                            if next_rva >= hard_limit {
                                break;
                            }
                        }
                        FlowControl::ConditionalBranch => {
                            let t = insn.near_branch_target();
                            if t >= self.image_base && t < self.image_base + self.image_size {
                                let trva = (t - self.image_base) as u32;
                                if trva >= root_rva && trva < hard_limit && !is_in_pdata(trva) {
                                    bb_wl.push_back(trva);
                                }
                            }
                            if next_rva < hard_limit && !is_in_pdata(next_rva) {
                                bb_wl.push_back(next_rva);
                            }
                            break;
                        }
                        FlowControl::UnconditionalBranch => {
                            let t = insn.near_branch_target();
                            if t >= self.image_base && t < self.image_base + self.image_size {
                                let trva = (t - self.image_base) as u32;
                                // Internal jump if strictly inside [root_rva, hard_limit) and not another known seed
                                if trva >= root_rva && trva < hard_limit && !is_in_pdata(trva) && (trva == root_rva || !leaf_seeds.contains(&trva)) {
                                    bb_wl.push_back(trva);
                                } else {
                                    // External tail-call target -> enqueue as separate leaf seed
                                    enqueue_seed(trva, &mut leaf_seeds, &mut lea_only_seeds, &mut seed_wl);
                                }
                            }
                            break;
                        }
                        FlowControl::Call => {
                            let t = insn.near_branch_target();
                            if t >= self.image_base && t < self.image_base + self.image_size {
                                let trva = (t - self.image_base) as u32;
                                enqueue_seed(trva, &mut leaf_seeds, &mut lea_only_seeds, &mut seed_wl);
                            }
                            if next_rva >= hard_limit || is_in_pdata(next_rva) || (next_rva != root_rva && leaf_seeds.contains(&next_rva)) {
                                break;
                            }
                        }
                        FlowControl::Return | FlowControl::IndirectBranch => {
                            saw_valid_exit = true;
                            break;
                        }
                        FlowControl::Exception | FlowControl::Interrupt => {
                            break;
                        }
                        FlowControl::IndirectCall => {
                            if next_rva >= hard_limit || is_in_pdata(next_rva) {
                                break;
                            }
                        }
                    }
                }
            }
            let lea_ok = !lea_only_seeds.contains(&root_rva) || (saw_valid_exit && !saw_invalid);
            if valid_first && max_end > root_rva && lea_ok {
                raw_spans.insert(root_rva, max_end);
            }
        }

        // 4. Clamp any leaf span so it never overlaps a subsequent discovered leaf root
        let roots: Vec<u32> = raw_spans.keys().copied().collect();
        let mut out = Vec::with_capacity(roots.len());
        for (i, &root_rva) in roots.iter().enumerate() {
            let mut end_rva = raw_spans[&root_rva];
            if let Some(&next_root) = roots.get(i + 1) {
                if end_rva > next_root {
                    end_rva = next_root;
                }
            }
            if end_rva > root_rva {
                out.push(FunctionSpanSet {
                    root_rva,
                    spans: vec![(root_rva, end_rva)],
                    unwind_flags: 0,
                    is_leaf_discovered: true,
                });
            }
        }
        out
    }
}

#[derive(Default, Debug)]
pub struct BinaryAuditReport {
    pub name: String,
    pub file_size: usize,
    pub raw_pdata_entries: usize,
    pub logical_functions: usize,
    pub multi_span_functions: usize,
    pub has_volatile_metadata: bool,
    pub has_writable_code_section: bool,
    pub non_empty_functions: usize,
    pub empty_functions: usize,
    pub lift_ok: usize,
    pub lift_err: usize,
    pub lift_error_kinds: BTreeMap<String, usize>,
    pub total_bbs: usize,
    pub total_x86_insns: usize,
    pub total_ir_ops: usize,
    // Jump tables & tail-calls
    pub indirect_jmp_total: usize,
    pub jump_tables_msvc_recovered: usize,
    pub jump_tables_gcc_movsxd_recovered: usize,
    pub indirect_jmp_iat_tailcall: usize,
    pub indirect_jmp_vtable_or_reg_tailcall: usize,
    pub direct_external_tailcalls: usize,
    pub mid_func_tail_jumps: usize,
    // Feature & SafetyAnalyzer breakdown
    pub funcs_eh_or_uh: usize,
    pub funcs_needs_ctx: usize,
    pub funcs_ldmxcsr: usize,
    pub funcs_rsp_realign: usize,
    pub funcs_non_const_rsp_sub: usize,
    pub funcs_non_const_rsp_mov: usize,
    pub funcs_eligible_strict_eh: usize,
    pub funcs_eligible_best_effort_eh: usize,
    pub funcs_disqualified_strict_reasons: BTreeMap<String, usize>,
}

pub fn audit_pe_binary(name: &str, path: &str) -> Result<BinaryAuditReport, String> {
    let pe = PeImage::load(path)?;
    let logical = pe.build_logical_functions();
    let all_roots: BTreeSet<u32> = logical.iter().map(|f| f.root_rva).collect();

    let mut rep = BinaryAuditReport {
        name: name.to_string(),
        file_size: pe.raw.len(),
        raw_pdata_entries: pe.pdata.len(),
        logical_functions: logical.len(),
        has_volatile_metadata: pe.has_volatile_metadata,
        has_writable_code_section: pe.has_writable_code_section,
        ..Default::default()
    };

    let lift_opts = LiftOptions {
        memory_order: if pe.has_volatile_metadata {
            MemoryOrder::Relaxed
        } else {
            MemoryOrder::AcqRel
        },
        relax_stack_memory: true,
        processor_id: 0,
        precise_faults: false,
        reproduce_imul_parity: false,
        deliver_pending_x87_exceptions: false,
        strict_simd_alignment: false,
        interrupt_polling: false,
        software_interrupt_abi: SoftwareInterruptAbi::Windows,
        x87_precision_guard: Some(false),
        x87_fast_stack: true,
        x87_fast_stack_ext80: false,
        hardware_apflg: false,
    };

    for func in &logical {
        if func.spans.len() > 1 {
            rep.multi_span_functions += 1;
        }
        if func.has_eh_or_uh() {
            rep.funcs_eh_or_uh += 1;
        }

        let mut leaders: BTreeSet<u32> = BTreeSet::new();
        let mut interior_bytes: BTreeSet<u32> = BTreeSet::new();
        let mut jt_leaders: BTreeSet<u32> = BTreeSet::new();
        let mut visited: BTreeSet<u32> = BTreeSet::new();
        let mut wl: VecDeque<u32> = VecDeque::new();
        let mut fn_rip_bases: BTreeMap<Register, u32> = BTreeMap::new();
        let mut pred_bounds: BTreeMap<u32, u32> = BTreeMap::new();
        leaders.insert(func.root_rva);
        wl.push_back(func.root_rva);

        let mut func_has_ldmxcsr = false;
        let mut func_has_rsp_realign = false;
        let mut func_has_non_const_rsp_sub = false;
        let mut func_has_non_const_rsp_mov = false;

        // Pass 1: discover all basic block leaders (respecting BOTH FlowControl and x86_lifter::ends_block)
        while let Some(rva) = wl.pop_front() {
            if !visited.insert(rva) {
                continue;
            }
            let Some(end_rva) = func.span_end_for(rva) else {
                continue;
            };
            let Some(bytes) = pe.read_bytes_rva(rva, (end_rva - rva) as usize) else {
                continue;
            };
            let mut dec = Decoder::with_ip(64, bytes, pe.image_base + rva as u64, DecoderOptions::NONE);
            let mut block_insns = Vec::new();
            while dec.can_decode() {
                let insn = dec.decode();
                if insn.is_invalid() {
                    break;
                }
                if insn.mnemonic() == Mnemonic::Ldmxcsr || insn.mnemonic() == Mnemonic::Vldmxcsr {
                    func_has_ldmxcsr = true;
                }
                if insn.op_count() >= 2
                    && insn.op0_kind() == OpKind::Register
                    && insn.op0_register() == Register::RSP
                {
                    match insn.mnemonic() {
                        Mnemonic::And => func_has_rsp_realign = true,
                        Mnemonic::Sub | Mnemonic::Add => {
                            if !matches!(
                                insn.op1_kind(),
                                OpKind::Immediate8
                                    | OpKind::Immediate8to64
                                    | OpKind::Immediate32to64
                                    | OpKind::Immediate32
                            ) {
                                func_has_non_const_rsp_sub = true;
                            }
                        }
                        Mnemonic::Mov => {
                            if insn.op1_register() != Register::RBP {
                                func_has_non_const_rsp_mov = true;
                            }
                        }
                        _ => {}
                    }
                }

                let insn_rva = (insn.ip() - pe.image_base) as u32;
                for off in 1..insn.len() as u32 { interior_bytes.insert(insn_rva + off); }
                block_insns.push(insn);
                let fc = insn.flow_control();
                let next_rva = (insn.next_ip() - pe.image_base) as u32;

                match fc {
                    FlowControl::ConditionalBranch => {
                        collect_rip_rel_bases(&pe, &block_insns, &mut fn_rip_bases);
                        if let Some(bound) = extract_switch_bound(&block_insns) {
                            if func.contains(next_rva) {
                                pred_bounds.insert(next_rva, bound);
                            }
                        }
                        let t = (insn.near_branch_target().wrapping_sub(pe.image_base)) as u32;
                        if func.contains(t) {
                            leaders.insert(t);
                            wl.push_back(t);
                        }
                        if func.contains(next_rva) {
                            leaders.insert(next_rva);
                            wl.push_back(next_rva);
                        }
                        break;
                    }
                    FlowControl::UnconditionalBranch => {
                        let t = (insn.near_branch_target().wrapping_sub(pe.image_base)) as u32;
                        if func.contains(t) {
                            leaders.insert(t);
                            wl.push_back(t);
                        } else if all_roots.contains(&t) {
                            rep.direct_external_tailcalls += 1;
                        } else {
                            rep.mid_func_tail_jumps += 1;
                        }
                        break;
                    }
                    FlowControl::IndirectBranch => {
                        collect_rip_rel_bases(&pe, &block_insns, &mut fn_rip_bases);
                        rep.indirect_jmp_total += 1;
                        if insn.op0_kind() == OpKind::Memory && insn.memory_base() == Register::RIP {
                            rep.indirect_jmp_iat_tailcall += 1;
                        } else if let Some(jt) = try_recover_jump_table(
                            &pe,
                            func,
                            &block_insns,
                            &fn_rip_bases,
                            pred_bounds.get(&rva).copied(),
                        ) {
                            match jt.kind {
                                JumpTableKind::MsvcRva => rep.jump_tables_msvc_recovered += 1,
                                JumpTableKind::GccMovsxd => rep.jump_tables_gcc_movsxd_recovered += 1,
                            }
                            for t_va in jt.targets {
                                let t = (t_va - pe.image_base) as u32;
                                if !interior_bytes.contains(&t) {
                                    jt_leaders.insert(t);
                                    leaders.insert(t);
                                    wl.push_back(t);
                                }
                            }
                        } else {
                            // Epilogue / vtable indirect tail-call (`jmp [rax+off]` or `pop..; jmp reg`)
                            rep.indirect_jmp_vtable_or_reg_tailcall += 1;
                        }
                        break;
                    }
                    FlowControl::Return | FlowControl::Exception | FlowControl::Interrupt => {
                        break;
                    }
                    FlowControl::Call | FlowControl::IndirectCall => {
                        if func.contains(next_rva) {
                            leaders.insert(next_rva);
                            wl.push_back(next_rva);
                        }
                        break;
                    }
                    FlowControl::Next | FlowControl::XbeginXabortXend => {
                        if x86_lifter::ends_block(&insn) {
                            if func.contains(next_rva) {
                                leaders.insert(next_rva);
                                wl.push_back(next_rva);
                            }
                            break;
                        }
                    }
                }
            }
        }

        // Pass 2: prune any speculative jump-table leader that lands mid-instruction, then build DecodedBlocks
        leaders.retain(|rva| !(jt_leaders.contains(rva) && interior_bytes.contains(rva)));
        let leader_vec: Vec<u32> = leaders.iter().copied().collect();
        let mut decoded_blocks_storage: Vec<Vec<Instruction>> = Vec::with_capacity(leader_vec.len());
        for (idx, &start_rva) in leader_vec.iter().enumerate() {
            let Some(span_end) = func.span_end_for(start_rva) else {
                continue;
            };
            let next_leader = leader_vec
                .get(idx + 1)
                .copied()
                .filter(|&nl| nl > start_rva && nl < span_end)
                .unwrap_or(span_end);
            let Some(bytes) = pe.read_bytes_rva(start_rva, (next_leader - start_rva) as usize) else {
                continue;
            };
            let mut dec = Decoder::with_ip(64, bytes, pe.image_base + start_rva as u64, DecoderOptions::NONE);
            let mut insns = Vec::new();
            while dec.can_decode() {
                let insn = dec.decode();
                if insn.is_invalid() {
                    break;
                }
                insns.push(insn);
                let fc = insn.flow_control();
                if !matches!(fc, FlowControl::Next | FlowControl::XbeginXabortXend)
                    || x86_lifter::ends_block(&insn)
                {
                    break;
                }
            }
            if !insns.is_empty() {
                rep.total_x86_insns += insns.len();
                decoded_blocks_storage.push(insns);
            }
        }

        if decoded_blocks_storage.is_empty() {
            rep.empty_functions += 1;
            continue;
        }
        rep.non_empty_functions += 1;
        rep.total_bbs += decoded_blocks_storage.len();

        let mut call_cont_ips: BTreeSet<u64> = BTreeSet::new();
        for insns in &decoded_blocks_storage {
            if let Some(last) = insns.last() {
                if matches!(last.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                    call_cont_ips.insert(last.next_ip());
                }
            }
        }
        let decoded_blocks: Vec<DecodedBlock<'_>> = decoded_blocks_storage
            .iter()
            .enumerate()
            .map(|(i, insns)| {
                let entry = if i == 0 {
                    BlockEntry::Primary
                } else if call_cont_ips.contains(&insns[0].ip()) {
                    BlockEntry::Alternate
                } else {
                    BlockEntry::Internal
                };
                DecodedBlock::new(insns.as_slice(), entry)
            })
            .collect();

        let mut func_needs_ctx = false;
        let lift_ok = match lift(GuestMode::X86_64, lift_opts, &decoded_blocks) {
            Ok(sb) => {
                rep.lift_ok += 1;
                for (_, inst) in sb.instructions() {
                    rep.total_ir_ops += 1;
                    let op = inst.opcode();
                    if matches!(op, Opcode::ReadState | Opcode::WriteState) {
                        if let Some(slot) = StateSlot::decode(inst.aux()) {
                            if matches!(
                                slot,
                                StateSlot::YmmHigh(_)
                                    | StateSlot::X87Slot(_)
                                    | StateSlot::X87Ext80Slot(_)
                                    | StateSlot::X87Control
                                    | StateSlot::X87Meta
                                    | StateSlot::Mxcsr
                            ) {
                                func_needs_ctx = true;
                            }
                        }
                    }
                    let op_name = format!("{op:?}");
                    if op_name.contains("X87") || op_name.contains("Ext80") || op_name.contains("String") {
                        func_needs_ctx = true;
                    }
                }
                true
            }
            Err(e) => {
                rep.lift_err += 1;
                *rep.lift_error_kinds.entry(format!("{:?}", e)).or_insert(0) += 1;
                false
            }
        };

        if func_needs_ctx {
            rep.funcs_needs_ctx += 1;
        }
        if func_has_ldmxcsr {
            rep.funcs_ldmxcsr += 1;
        }
        if func_has_rsp_realign {
            rep.funcs_rsp_realign += 1;
        }
        if func_has_non_const_rsp_sub {
            rep.funcs_non_const_rsp_sub += 1;
        }
        if func_has_non_const_rsp_mov {
            rep.funcs_non_const_rsp_mov += 1;
        }

        // SafetyAnalyzer classification
        let mut strict_reason: Option<&'static str> = None;
        let mut best_effort_ok = true;
        if !lift_ok {
            strict_reason = Some("lift_error");
            best_effort_ok = false;
        } else if pe.has_writable_code_section {
            strict_reason = Some("writable_code_section");
            best_effort_ok = false;
        } else if func_has_non_const_rsp_mov {
            strict_reason = Some("non_standard_rsp_pivot");
            best_effort_ok = false;
        } else if func_has_ldmxcsr {
            strict_reason = Some("ldmxcsr_rounding_mode");
            best_effort_ok = false;
        } else if func.has_eh_or_uh() {
            strict_reason = Some("eh_or_uh_handler");
            // Eligible under --eh-policy=best-effort
        }

        if let Some(reason) = strict_reason {
            *rep.funcs_disqualified_strict_reasons
                .entry(reason.to_string())
                .or_insert(0) += 1;
        } else {
            rep.funcs_eligible_strict_eh += 1;
        }
        if best_effort_ok {
            rep.funcs_eligible_best_effort_eh += 1;
        }
    }

    Ok(rep)
}

impl BinaryAuditReport {
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"name\": \"{}\",\n", self.name));
        out.push_str(&format!("  \"file_size\": {},\n", self.file_size));
        out.push_str(&format!("  \"raw_pdata_entries\": {},\n", self.raw_pdata_entries));
        out.push_str(&format!("  \"logical_functions\": {},\n", self.logical_functions));
        out.push_str(&format!("  \"multi_span_functions\": {},\n", self.multi_span_functions));
        out.push_str(&format!("  \"has_volatile_metadata\": {},\n", self.has_volatile_metadata));
        out.push_str(&format!("  \"has_writable_code_section\": {},\n", self.has_writable_code_section));
        out.push_str(&format!("  \"non_empty_functions\": {},\n", self.non_empty_functions));
        out.push_str(&format!("  \"empty_functions\": {},\n", self.empty_functions));
        out.push_str(&format!("  \"lift_ok\": {},\n", self.lift_ok));
        out.push_str(&format!("  \"lift_err\": {},\n", self.lift_err));
        out.push_str(&format!("  \"total_bbs\": {},\n", self.total_bbs));
        out.push_str(&format!("  \"total_x86_insns\": {},\n", self.total_x86_insns));
        out.push_str(&format!("  \"total_ir_ops\": {},\n", self.total_ir_ops));
        out.push_str(&format!("  \"indirect_jmp_total\": {},\n", self.indirect_jmp_total));
        out.push_str(&format!("  \"jump_tables_msvc_recovered\": {},\n", self.jump_tables_msvc_recovered));
        out.push_str(&format!("  \"jump_tables_gcc_movsxd_recovered\": {},\n", self.jump_tables_gcc_movsxd_recovered));
        out.push_str(&format!("  \"indirect_jmp_iat_tailcall\": {},\n", self.indirect_jmp_iat_tailcall));
        out.push_str(&format!("  \"indirect_jmp_vtable_or_reg_tailcall\": {},\n", self.indirect_jmp_vtable_or_reg_tailcall));
        out.push_str(&format!("  \"direct_external_tailcalls\": {},\n", self.direct_external_tailcalls));
        out.push_str(&format!("  \"mid_func_tail_jumps\": {},\n", self.mid_func_tail_jumps));
        out.push_str(&format!("  \"funcs_eh_or_uh\": {},\n", self.funcs_eh_or_uh));
        out.push_str(&format!("  \"funcs_needs_ctx\": {},\n", self.funcs_needs_ctx));
        out.push_str(&format!("  \"funcs_ldmxcsr\": {},\n", self.funcs_ldmxcsr));
        out.push_str(&format!("  \"funcs_rsp_realign\": {},\n", self.funcs_rsp_realign));
        out.push_str(&format!("  \"funcs_non_const_rsp_sub\": {},\n", self.funcs_non_const_rsp_sub));
        out.push_str(&format!("  \"funcs_non_const_rsp_mov\": {},\n", self.funcs_non_const_rsp_mov));
        out.push_str(&format!("  \"funcs_eligible_strict_eh\": {},\n", self.funcs_eligible_strict_eh));
        out.push_str(&format!("  \"funcs_eligible_best_effort_eh\": {},\n", self.funcs_eligible_best_effort_eh));
        out.push_str("  \"disqualified_strict_reasons\": {");
        for (i, (k, v)) in self.funcs_disqualified_strict_reasons.iter().enumerate() {
            if i > 0 { out.push_str(", "); }
            out.push_str(&format!("\"{}\": {}", k, v));
        }
        out.push_str("}\n}");
        out
    }
}
