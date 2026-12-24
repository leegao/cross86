//! Unknown #136 & Unknown #139: Modular Alignment Provenance Analysis (`AlignInfo` abstract domain).
//!
//! Tracks `v ≡ rem (mod align)` for `align ∈ {1, 2, 4, 8, 16}` across the SSA CFG
//! (including loops via monotone fixpoint iteration), seeded from:
//! - Win64 entry stack alignment (`RSP ≡ 8 (mod 16)`),
//! - PE 64 KiB image base (`rip_rel`) and 4 KiB Win64 TEB (`gs:`),
//! - 16-byte aligned Win64 allocator returns (`malloc`, `calloc`, `HeapAlloc`, `VirtualAlloc`, etc.),
//! - Proven interprocedural `param_aligns` propagated across internal `_v2fast` call edges
//!   (Unknown #139; never specialized for external ABI roots or address-taken functions).
//!
//! Hardware alignment gates (shared identically by `tso_delay_set`, `tso_smt`, and `aot-llvm-v2`):
//! - `android-2020` (`+rcpc-immo`, no `+lse2`, Cortex-A76/A77/A78): requires proven
//!   natural alignment (`guaranteed_align() >= ty.byte_size()`), preventing `SIGBUS`
//!   alignment faults on unaligned multi-byte heap accesses.
//! - `android-2024` (`+rcpc-immo,+lse2,+rcpc3`, Cortex-X3/X4/X925/Oryon):
//!   - 1..8B scalar accesses: permits naturally aligned OR 16B-granule-contained accesses
//!     (`align == 16 && rem + sz <= 16`).
//!   - 16B `V128` or adjacent 64-bit pair (`ldiapp`/`stilp`): requires proven 16-byte
//!     alignment (`guaranteed_align() >= 16`), because LLVM lowers `load/store atomic i128`
//!     with `align < 16` to an unresolved `__atomic_load`/`__atomic_store` libcall.
//! - 1-byte (`MemType::I8`) accesses are always safe (`ldarb`/`stlrb`/`ldaprb`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{AddrExpr, AluKind, BlockId, Gpr, MemType, ValueId, Width, X86Function, X86Op};
use crate::passes::fresh_alloc_provenance::AllocatorSet;

/// Modular alignment fact: concrete runtime value `v` satisfies `v ≡ rem (mod align)`,
/// where `align ∈ {1, 2, 4, 8, 16}` is a power of two and `rem < align`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignInfo {
    pub align: u8,
    pub rem: u8,
}

impl AlignInfo {
    /// Bottom (no alignment guarantee): `v ≡ 0 (mod 1)`.
    pub const UNKNOWN: Self = Self { align: 1, rem: 0 };

    /// Exact constant alignment modulo 16.
    #[inline]
    pub const fn from_const(v: u64) -> Self {
        Self {
            align: 16,
            rem: (v & 15) as u8,
        }
    }

    /// Exact power-of-2 alignment with remainder 0 (clamped to 16).
    #[inline]
    pub const fn from_align(a: u8) -> Self {
        let clamped = if a >= 16 {
            16
        } else if a >= 8 {
            8
        } else if a >= 4 {
            4
        } else if a >= 2 {
            2
        } else {
            1
        };
        Self {
            align: clamped,
            rem: 0,
        }
    }

    /// Largest power-of-2 alignment `<= 16` that unconditionally divides `v`.
    #[inline]
    pub const fn guaranteed_align(self) -> u8 {
        if self.rem == 0 {
            self.align
        } else {
            let tz = self.rem.trailing_zeros();
            let r_align = if tz >= 4 { 16 } else { 1u8 << tz };
            if r_align < self.align {
                r_align
            } else {
                self.align
            }
        }
    }

    /// Returns `true` iff a `byte_size`-byte access at this address is guaranteed
    /// never to cross a 16-byte aligned boundary (the `FEAT_LSE2` single-copy
    /// atomicity granule).
    #[inline]
    pub const fn fits_within_16b_granule(self, byte_size: u8) -> bool {
        if byte_size <= 1 {
            return true;
        }
        if self.guaranteed_align() >= byte_size {
            return true;
        }
        self.align == 16 && (self.rem as u16 + byte_size as u16) <= 16
    }

    /// Lattice join (least upper bound / conservative merge at CFG Phis and call sites).
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        let mut a = if self.align < other.align {
            self.align
        } else {
            other.align
        };
        while a > 1 {
            let mask = a - 1;
            if (self.rem & mask) == (other.rem & mask) {
                return Self {
                    align: a,
                    rem: self.rem & mask,
                };
            }
            a >>= 1;
        }
        Self::UNKNOWN
    }

    /// Modular addition: `(a1, r1) + (a2, r2)`.
    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        let a = if self.align < rhs.align {
            self.align
        } else {
            rhs.align
        };
        Self {
            align: a,
            rem: self.rem.wrapping_add(rhs.rem) & (a - 1),
        }
    }

    /// Modular subtraction: `(a1, r1) - (a2, r2)`.
    #[inline]
    pub const fn sub(self, rhs: Self) -> Self {
        let a = if self.align < rhs.align {
            self.align
        } else {
            rhs.align
        };
        Self {
            align: a,
            rem: self.rem.wrapping_sub(rhs.rem) & (a - 1),
        }
    }

    /// Shift left by constant `shift` bits (`scale` factor `1 << shift`).
    #[inline]
    pub const fn shl_const(self, shift: u32) -> Self {
        if shift >= 4 {
            return Self { align: 16, rem: 0 };
        }
        let s = shift as u8;
        let a = self.align << s;
        let clamped_a = if a > 16 || a == 0 { 16 } else { a };
        let r = (self.rem << s) & (clamped_a - 1);
        Self {
            align: clamped_a,
            rem: r,
        }
    }

    /// Multiply by x86 SIB scale (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn scale_sib(self, scale: u8) -> Self {
        match scale {
            2 => self.shl_const(1),
            4 => self.shl_const(2),
            8 => self.shl_const(3),
            _ => self,
        }
    }

    /// Bitwise AND with a known constant mask.
    #[inline]
    pub const fn and_const(self, mask: u64) -> Self {
        let tz = mask.trailing_zeros();
        let mask_align = if tz >= 4 { 16 } else { 1u8 << tz };
        // If `self` already had `align == 16`, we know exact low 4 bits (`self.rem & (mask as u8)`).
        if self.align == 16 {
            let r = self.rem & (mask as u8) & 15;
            return Self { align: 16, rem: r };
        }
        // Otherwise, any cleared low bits in `mask` force those bits to 0.
        let low_align = if self.align > mask_align {
            self.align
        } else {
            mask_align
        };
        if self.align >= low_align {
            let m = (low_align - 1) as u8;
            Self {
                align: low_align,
                rem: self.rem & (mask as u8) & m,
            }
        } else {
            Self {
                align: mask_align,
                rem: 0,
            }
        }
    }

    /// Bitwise OR with a known constant mask.
    /// Because bitwise OR has no carries between bit positions, all known low bits
    /// below `self.align` remain exact: `(x | imm) mod A == (rem | (imm & (A - 1)))`.
    #[inline]
    pub const fn or_const(self, imm: u64) -> Self {
        if self.align <= 1 {
            return Self::UNKNOWN;
        }
        let m = (self.align - 1) as u8;
        Self {
            align: self.align,
            rem: (self.rem | (imm as u8)) & m,
        }
    }

    /// Bitwise XOR with a known constant mask.
    /// Because bitwise XOR has no carries between bit positions, all known low bits
    /// below `self.align` remain exact: `(x ^ imm) mod A == (rem ^ (imm & (A - 1)))`.
    #[inline]
    pub const fn xor_const(self, imm: u64) -> Self {
        if self.align <= 1 {
            return Self::UNKNOWN;
        }
        let m = (self.align - 1) as u8;
        Self {
            align: self.align,
            rem: (self.rem ^ (imm as u8)) & m,
        }
    }
}

/// Shared hardware soundness predicate for emitting ARM64 scalar atomic TSO instructions
/// (`ldarb`/`stlrb`, `ldapur`/`stlur`, `ldapr`/`stlr`) instead of plain `ldr`/`str` + `dmb`.
#[inline]
pub fn can_use_rcpc2_atomic(
    ty: MemType,
    addr_align: AlignInfo,
    has_rcpc_immo: bool,
    has_lse2: bool,
) -> bool {
    if ty == MemType::I8 {
        return true;
    }
    if ty == MemType::V128 || !has_rcpc_immo {
        return false;
    }
    let sz = ty.byte_size();
    if addr_align.guaranteed_align() >= sz {
        return true;
    }
    has_lse2 && addr_align.fits_within_16b_granule(sz)
}

/// Phase 4 / Tier 6: Hardware soundness predicate for lowering a 128-bit `MemType::V128`
/// TSO load/store to `load/store atomic i128 acquire/release, align 16` (`ldiapp`/`stilp`).
///
/// Requires `+rcpc3` AND `+lse2` AND proven 16-byte alignment (`guaranteed_align() >= 16`),
/// because LLVM lowers `load/store atomic i128` with `align < 16` to `__atomic_load`/`__atomic_store`
/// libcalls that do not exist in freestanding ARM64EC AOT DLLs.
#[inline]
pub fn can_use_rcpc3_v128_atomic(addr_align: AlignInfo, has_rcpc3: bool, has_lse2: bool) -> bool {
    has_rcpc3 && has_lse2 && addr_align.guaranteed_align() >= 16
}

/// Phase 4 / Tier 6: Hardware soundness predicate for fusing two adjacent 64-bit TSO
/// loads or stores (`[base + disp]` and `[base + disp + 8]`) into a single 128-bit
/// `ldiapp`/`stilp` pair (`load/store atomic i128 acquire/release, align 16`).
#[inline]
pub fn can_use_rcpc3_pair_atomic(addr_align: AlignInfo, has_rcpc3: bool, has_lse2: bool) -> bool {
    has_rcpc3 && has_lse2 && addr_align.guaranteed_align() >= 16
}

/// Unified hardware soundness predicate shared identically by `tso_delay_set`, `tso_smt`,
/// and `aot-llvm-v2` so barrier analysis and IR emission never disagree across all widths
/// (1B..8B RCPC2/LSE2 + 16B V128 RCPC3/LSE2).
/// Unknown #146 / #152: On ARMv8.4-A (`FEAT_LSE2` + `FEAT_LRCPC2`), `ldapur`/`stlur`
/// are alignment-fault-free ONLY when the access does NOT cross a 16-byte aligned granule
/// (`(addr & 15) + size <= 16`). Crossing a 16-byte boundary triggers a hardware alignment
/// fault (`SIGBUS` -> `EXCEPTION_DATATYPE_MISALIGNMENT` -> software emulation in
/// `resolve_native_alignment()`, causing a 116x decompress cliff on Neoverse N1/N2).
///
/// Therefore:
/// - For `I16 | I32 | I64 | F32 | F64`: allow inline-asm `ldapur`/`stlur` ONLY when
///   `addr_align.fits_within_16b_granule(ty.byte_size())` is statically proven.
/// - For `V128` (dual-8B `ldapur`/`stlur` at `[base+0]` and `[base+8]`): allow ONLY when
///   `addr_align.guaranteed_align() >= 8` so neither 8-byte half can cross a 16-byte boundary.
/// - Unknown-alignment (`align == 1`) multi-byte accesses MUST return `false` and use
///   unaligned-safe `ldr + dmb ishld` / `dmb ish + str`.
#[inline]
pub fn can_use_unaligned_rcpc2_asm(
    ty: MemType,
    addr_align: AlignInfo,
    has_rcpc_immo: bool,
    has_lse2: bool,
) -> bool {
    if !(has_lse2 && has_rcpc_immo) {
        return false;
    }
    match ty {
        MemType::I16 | MemType::I32 | MemType::I64 | MemType::F32 | MemType::F64 => {
            addr_align.fits_within_16b_granule(ty.byte_size())
        }
        // Checkpoint v48 (Phase B3): Keep 128-bit SIMD movdqu as native NEON ldr/str q0
        // instead of splitting into 2x scalar GPR ldapur/stlur + ins/umov cross-domain transfers.
        MemType::V128 => false,
        MemType::I8 => false,
    }
}

pub fn can_use_tso_atomic(
    ty: MemType,
    addr_align: AlignInfo,
    has_rcpc_immo: bool,
    has_lse2: bool,
    has_rcpc3: bool,
) -> bool {
    if ty == MemType::V128 {
        can_use_rcpc3_v128_atomic(addr_align, has_rcpc3, has_lse2)
            || can_use_unaligned_rcpc2_asm(ty, addr_align, has_rcpc_immo, has_lse2)
    } else {
        can_use_rcpc2_atomic(ty, addr_align, has_rcpc_immo, has_lse2)
            || can_use_unaligned_rcpc2_asm(ty, addr_align, has_rcpc_immo, has_lse2)
    }
}

/// Returns `true` if `sym` is a Win64/CRT allocator import guaranteed to return
/// 16-byte aligned pointers (`MEMORY_ALLOCATION_ALIGNMENT == 16` on x86-64 Windows).
/// Explicitly excludes `_aligned_offset_malloc` (caller-chosen unaligned offset).
pub fn is_16b_aligned_allocator_import(sym: &str) -> bool {
    matches!(
        sym,
        "malloc"
            | "calloc"
            | "_aligned_malloc"
            | "_malloc_base"
            | "_calloc_base"
            | "HeapAlloc"
            | "RtlAllocateHeap"
            | "LocalAlloc"
            | "GlobalAlloc"
            | "VirtualAlloc"
            | "VirtualAllocEx"
            | "CoTaskMemAlloc"
            | "??2@YAPEAX_K@Z"
            | "??_U@YAPEAX_K@Z"
    )
}

/// Unknown #139: Compact interprocedural call-site argument alignment edge.
///
/// Extracted during the streaming metadata pre-pass (`FnSummary`) so full `X86Function` IR
/// can be dropped immediately while still propagating alignment across arbitrary call depths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallArgAlignEdge {
    pub callee_va: u64,
    pub arg_gpr: Gpr,
    /// Local alignment computed with all non-RSP caller params = `UNKNOWN` (captures
    /// stack pointers, allocator returns, `rip_rel`, `gs:`, constants, and `and` masks).
    pub local_align: AlignInfo,
    /// If this argument is provably equal to `EntryGpr(caller_g) + rem (mod 16)` on every
    /// path reaching the call site, stores `Some((caller_g, rem))` so the interprocedural
    /// fixpoint can propagate `caller_param_align[caller_g] + (16, rem)`.
    pub from_caller_param: Option<(Gpr, u8)>,
}

/// Per-function alignment facts for every SSA `ValueId` and every memory-access instruction.
#[derive(Debug, Default, Clone)]
pub struct AlignMap {
    pub values: BTreeMap<ValueId, AlignInfo>,
    pub inst_addrs: BTreeMap<(BlockId, usize), AlignInfo>,
}

impl AlignMap {
    #[inline]
    pub fn value_align(&self, v: ValueId) -> AlignInfo {
        self.values.get(&v).copied().unwrap_or(AlignInfo::UNKNOWN)
    }

    #[inline]
    pub fn inst_addr_align(&self, bb: BlockId, idx: usize) -> AlignInfo {
        self.inst_addrs
            .get(&(bb, idx))
            .copied()
            .unwrap_or(AlignInfo::UNKNOWN)
    }
}

/// Helper: returns the constant VA of an `AddrExpr` if it is a pure absolute/RIP-relative address.
fn const_addr_va(addr: &AddrExpr, consts: &BTreeMap<ValueId, u64>) -> Option<u64> {
    if addr.seg_gs || addr.index.is_some() {
        return None;
    }
    match addr.base {
        None => Some(addr.disp as u64),
        Some(b) => consts.get(&b).map(|&base| base.wrapping_add(addr.disp as u64)),
    }
}

/// Collects `CallDirect`/`CallExternal` instruction result tokens (`inst.dst`) that call a
/// known 16-byte-aligned allocator in `allocators`.
fn find_allocator_call_tokens(
    func: &X86Function,
    consts: &BTreeMap<ValueId, u64>,
    allocators: &AllocatorSet,
) -> BTreeSet<ValueId> {
    let mut alloc_tokens = BTreeSet::new();
    if allocators.is_empty() {
        return alloc_tokens;
    }
    let mut iat_load_vas: BTreeMap<ValueId, u64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Load { addr, .. }) = (inst.dst, &inst.op) {
                if let Some(va) = const_addr_va(addr, consts) {
                    if allocators.iat_vas.contains(&va) {
                        iat_load_vas.insert(dst, va);
                    }
                }
            }
        }
    }
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(tok) = inst.dst else { continue };
            match &inst.op {
                X86Op::CallDirect { target_va, .. } => {
                    if allocators.thunk_vas.contains(target_va) {
                        alloc_tokens.insert(tok);
                    }
                }
                X86Op::CallExternal { target, .. } => {
                    let is_alloc = iat_load_vas.contains_key(target)
                        || consts
                            .get(target)
                            .map_or(false, |va| allocators.thunk_vas.contains(va));
                    if is_alloc {
                        alloc_tokens.insert(tok);
                    }
                }
                _ => {}
            }
        }
    }
    alloc_tokens
}

/// Runs intraprocedural monotone fixpoint alignment provenance analysis over `func`
/// (all non-RSP entry parameters assumed `UNKNOWN`, no allocator seeding).
pub fn analyze(func: &X86Function) -> AlignMap {
    analyze_with_params(func, &BTreeMap::new(), &AllocatorSet::default())
}

/// Runs monotone fixpoint alignment provenance analysis over `func` with optional
/// interprocedural `param_aligns` (Unknown #139) and 16-byte-aligned `allocators`.
pub fn analyze_with_params(
    func: &X86Function,
    param_aligns: &BTreeMap<Gpr, AlignInfo>,
    allocators: &AllocatorSet,
) -> AlignMap {
    // Collect exact integer constants for `And` / `Shl` / `Mul` transfer functions and allocator calls.
    let mut consts: BTreeMap<ValueId, u64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Const(_, v)) = (inst.dst, &inst.op) {
                consts.insert(dst, *v);
            }
        }
    }
    let alloc_call_tokens = find_allocator_call_tokens(func, &consts, allocators);

    // Checkpoint v60 (Unknown #185): Track non-escaping local 8-byte stack slots
    // (`GuestStackFrame { escapes: false, offset: Some(off) }` with `off < 0`) so spilled
    // aligned pointers (e.g. `rsp + k`, `malloc()`, or aligned params) keep their alignment
    // across stack reloads. Conservative soundness guards:
    // - Any unknown-offset stack store (`offset: None`) disables stack-slot forwarding.
    // - Any slot touched by a non-I64 store or overlapping byte range is pinned UNKNOWN.
    // - Only local callee-frame slots (`off < 0`) with at least one exact I64 store participate.
    let mut wild_stack_store = false;
    let mut stack_write_ranges: Vec<(i32, i32, bool)> = Vec::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let X86Op::Store { ty, prov, .. } = &inst.op {
                if let crate::ir::MemProvenance::GuestStackFrame { offset, .. } = prov {
                    match offset {
                        None => {
                            wild_stack_store = true;
                        }
                        Some(off) => {
                            let sz = ty.byte_size() as i32;
                            stack_write_ranges.push((*off, off.saturating_add(sz), *ty == MemType::I64));
                        }
                    }
                }
            }
        }
    }
    let mut eligible_stack_slots: BTreeSet<i32> = BTreeSet::new();
    if !wild_stack_store {
        let mut candidate_i64_offs: BTreeSet<i32> = BTreeSet::new();
        for &(lo, _hi, is_i64) in &stack_write_ranges {
            if is_i64 && lo < 0 {
                candidate_i64_offs.insert(lo);
            }
        }
        for off in candidate_i64_offs {
            let end = off.saturating_add(8);
            let clean = stack_write_ranges.iter().all(|&(lo, hi, is_i64)| {
                // Either completely disjoint from [off, off+8) or an exact I64 store to [off, off+8).
                hi <= off || lo >= end || (is_i64 && lo == off && hi == end)
            });
            if clean {
                eligible_stack_slots.insert(off);
            }
        }
    }
    let mut slot_aligns: BTreeMap<i32, AlignInfo> = BTreeMap::new();

    // Track `Option<AlignInfo>` where missing = Top (unvisited) during optimistic fixpoint.
    let mut val_map: BTreeMap<ValueId, AlignInfo> = BTreeMap::new();

    let eval_addr = |addr: &AddrExpr, map: &BTreeMap<ValueId, AlignInfo>| -> AlignInfo {
        if addr.rip_rel || addr.seg_gs {
            // PE image base is 64 KiB aligned (`image_slide ≡ 0 mod 16`); Win64 TEB (`gs:`) is 4 KiB aligned.
            return AlignInfo::from_const(addr.disp as u64);
        }
        let mut cur = match addr.base {
            Some(b) => map.get(&b).copied().unwrap_or(AlignInfo::UNKNOWN),
            None => AlignInfo { align: 16, rem: 0 },
        };
        if let Some((idx, scale)) = addr.index {
            let idx_a = map.get(&idx).copied().unwrap_or(AlignInfo::UNKNOWN);
            cur = cur.add(idx_a.scale_sib(scale));
        }
        if addr.disp != 0 {
            cur = cur.add(AlignInfo::from_const(addr.disp as u64));
        }
        cur
    };

    // Bounded fixpoint (lattice height per ValueId is <= 5: 16->8->4->2->1).
    for _iter in 0..16 {
        let mut changed = false;
        for b in &func.blocks {
            // 1. Phi nodes: join all currently visited incoming values.
            for phi in &b.phis {
                let mut acc: Option<AlignInfo> = None;
                for &(_, inc_v) in &phi.incoming {
                    if let Some(&inc_a) = val_map.get(&inc_v) {
                        acc = Some(match acc {
                            None => inc_a,
                            Some(prev) => prev.join(inc_a),
                        });
                    }
                }
                if let Some(new_a) = acc {
                    let old = val_map.get(&phi.dst).copied();
                    if old != Some(new_a) {
                        val_map.insert(phi.dst, new_a);
                        changed = true;
                    }
                }
            }

            // 2. Instructions
            for inst in &b.insts {
                if let X86Op::Store {
                    ty: MemType::I64,
                    val,
                    prov: crate::ir::MemProvenance::GuestStackFrame { escapes: false, offset: Some(off) },
                    ..
                } = &inst.op
                {
                    if eligible_stack_slots.contains(off) {
                        if let Some(&va) = val_map.get(val) {
                            let new_sa = match slot_aligns.get(off).copied() {
                                None => va,
                                Some(prev) => prev.join(va),
                            };
                            if slot_aligns.get(off).copied() != Some(new_sa) {
                                slot_aligns.insert(*off, new_sa);
                                changed = true;
                            }
                        }
                    }
                }
                let Some(dst) = inst.dst else {
                    continue;
                };
                let new_a = match &inst.op {
                    X86Op::Const(_, v) => AlignInfo::from_const(*v),
                    X86Op::EntryGpr(Gpr::Rsp) => {
                        // Win64 ABI: at function entry, `call` pushed an 8-byte return address
                        // onto a 16-byte-aligned stack -> RSP ≡ 8 (mod 16).
                        AlignInfo { align: 16, rem: 8 }
                    }
                    X86Op::EntryGpr(g) => param_aligns.get(g).copied().unwrap_or(AlignInfo::UNKNOWN),
                    X86Op::CallResultGpr {
                        call_id,
                        gpr: Gpr::Rax,
                    } if alloc_call_tokens.contains(call_id) => {
                        // Win64 heap allocators guarantee 16-byte alignment (`MEMORY_ALLOCATION_ALIGNMENT`).
                        AlignInfo { align: 16, rem: 0 }
                    }
                    X86Op::Copy(_, s) | X86Op::Zext(_, s) | X86Op::Sext(_, s) => {
                        val_map.get(s).copied().unwrap_or(AlignInfo::UNKNOWN)
                    }
                    X86Op::Trunc(w, s) => match w {
                        Width::W8 | Width::W16 | Width::W32 | Width::W64 | Width::W128 => {
                            // 256, 65536, 2^32 are all multiples of 16 -> mod-16 alignment preserved.
                            val_map.get(s).copied().unwrap_or(AlignInfo::UNKNOWN)
                        }
                    },
                    X86Op::Lea(addr) => eval_addr(addr, &val_map),
                    X86Op::Alu {
                        kind,
                        lhs,
                        rhs,
                        ..
                    } => {
                        let la = val_map.get(lhs).copied().unwrap_or(AlignInfo::UNKNOWN);
                        let ra = rhs
                            .and_then(|r| val_map.get(&r).copied())
                            .unwrap_or(AlignInfo::UNKNOWN);
                        match kind {
                            AluKind::Add => la.add(ra),
                            AluKind::Sub => la.sub(ra),
                            AluKind::Inc => la.add(AlignInfo::from_const(1)),
                            AluKind::Dec => la.sub(AlignInfo::from_const(1)),
                            AluKind::And => {
                                if let Some(rc) = rhs.and_then(|r| consts.get(&r).copied()) {
                                    la.and_const(rc)
                                } else if let Some(lc) = consts.get(lhs).copied() {
                                    ra.and_const(lc)
                                } else {
                                    AlignInfo::UNKNOWN
                                }
                            }
                            AluKind::Shl => {
                                if let Some(rc) = rhs.and_then(|r| consts.get(&r).copied()) {
                                    la.shl_const((rc & 63) as u32)
                                } else {
                                    AlignInfo::UNKNOWN
                                }
                            }
                            AluKind::Mul | AluKind::Imul => {
                                let g = (la.guaranteed_align() as u16)
                                    .saturating_mul(ra.guaranteed_align() as u16)
                                    .min(16) as u8;
                                AlignInfo::from_align(g)
                            }
                            AluKind::Or => {
                                if let Some(rc) = rhs.and_then(|r| consts.get(&r).copied()) {
                                    la.or_const(rc)
                                } else if let Some(lc) = consts.get(lhs).copied() {
                                    ra.or_const(lc)
                                } else {
                                    AlignInfo::UNKNOWN
                                }
                            }
                            AluKind::Xor => {
                                if let Some(rc) = rhs.and_then(|r| consts.get(&r).copied()) {
                                    la.xor_const(rc)
                                } else if let Some(lc) = consts.get(lhs).copied() {
                                    ra.xor_const(lc)
                                } else {
                                    AlignInfo::UNKNOWN
                                }
                            }
                            AluKind::Neg => AlignInfo::from_const(0).sub(la),
                            _ => AlignInfo::UNKNOWN,
                        }
                    }
                    X86Op::Shift {
                        kind: AluKind::Shl,
                        val,
                        count,
                        ..
                    } => {
                        let va = val_map.get(val).copied().unwrap_or(AlignInfo::UNKNOWN);
                        if let Some(c) = consts.get(count).copied() {
                            va.shl_const((c & 63) as u32)
                        } else {
                            AlignInfo::UNKNOWN
                        }
                    }
                    X86Op::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        let ta = val_map.get(true_val).copied().unwrap_or(AlignInfo::UNKNOWN);
                        let fa = val_map.get(false_val).copied().unwrap_or(AlignInfo::UNKNOWN);
                        ta.join(fa)
                    }
                    X86Op::Load {
                        ty: MemType::I64,
                        prov: crate::ir::MemProvenance::GuestStackFrame { escapes: false, offset: Some(off) },
                        ..
                    } if eligible_stack_slots.contains(off) => {
                        slot_aligns.get(off).copied().unwrap_or(AlignInfo::UNKNOWN)
                    }
                    _ => AlignInfo::UNKNOWN,
                };
                let old = val_map.get(&dst).copied();
                if old != Some(new_a) {
                    val_map.insert(dst, new_a);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Materialize per-instruction address alignments.
    let mut inst_addrs: BTreeMap<(BlockId, usize), AlignInfo> = BTreeMap::new();
    for b in &func.blocks {
        for (idx, inst) in b.insts.iter().enumerate() {
            match &inst.op {
                X86Op::Load { addr, .. }
                | X86Op::Store { addr, .. }
                | X86Op::LoadScalarFp { addr, .. }
                | X86Op::StoreScalarFp { addr, .. } => {
                    inst_addrs.insert((b.id, idx), eval_addr(addr, &val_map));
                }
                _ => {}
            }
        }
    }

    AlignMap {
        values: val_map,
        inst_addrs,
    }
}

/// Unknown #139: Extracts compact `CallArgAlignEdge` records for every `CallDirect` in `func`.
///
/// Uses `local_align_map` (computed via `analyze_with_params(func, &BTreeMap::new(), allocators)`)
/// and a sound linear-offset tracker for `EntryGpr(g) + rem (mod 16)` passthroughs.
pub fn extract_call_arg_aligns(
    func: &X86Function,
    local_align_map: &AlignMap,
) -> Vec<CallArgAlignEdge> {
    let mut consts: BTreeMap<ValueId, u64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Const(_, v)) = (inst.dst, &inst.op) {
                consts.insert(dst, *v);
            }
        }
    }

    // Track exact `EntryGpr(g) + rem (mod 16)` origin:
    //   None = Top (unvisited), Some(Some((g, rem))) = exact origin, Some(None) = Bottom (mixed/non-param).
    let mut origin: BTreeMap<ValueId, Option<(Gpr, u8)>> = BTreeMap::new();
    for _iter in 0..8 {
        let mut changed = false;
        for b in &func.blocks {
            for phi in &b.phis {
                let mut acc: Option<Option<(Gpr, u8)>> = None;
                for &(_, iv) in &phi.incoming {
                    if let Some(&o) = origin.get(&iv) {
                        acc = Some(match acc {
                            None => o,
                            Some(prev) if prev == o => prev,
                            Some(_) => None,
                        });
                    }
                }
                if let Some(new_o) = acc {
                    if origin.get(&phi.dst).copied() != Some(new_o) {
                        origin.insert(phi.dst, new_o);
                        changed = true;
                    }
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst else { continue };
                let new_o: Option<(Gpr, u8)> = match &inst.op {
                    X86Op::EntryGpr(g) if *g != Gpr::Rsp => Some((*g, 0)),
                    X86Op::Copy(_, s) | X86Op::Zext(_, s) | X86Op::Sext(_, s) | X86Op::Trunc(_, s) => {
                        origin.get(s).copied().flatten()
                    }
                    X86Op::Lea(addr) if !addr.rip_rel && !addr.seg_gs && addr.index.is_none() => {
                        addr.base.and_then(|base| {
                            origin.get(&base).copied().flatten().map(|(g, rem)| {
                                (g, rem.wrapping_add((addr.disp & 15) as u8) & 15)
                            })
                        })
                    }
                    X86Op::Alu {
                        kind: AluKind::Add,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => {
                        if let (Some((g, rem)), Some(&c)) =
                            (origin.get(lhs).copied().flatten(), consts.get(rhs))
                        {
                            Some((g, rem.wrapping_add((c & 15) as u8) & 15))
                        } else if let (Some(&c), Some((g, rem))) =
                            (consts.get(lhs), origin.get(rhs).copied().flatten())
                        {
                            Some((g, rem.wrapping_add((c & 15) as u8) & 15))
                        } else {
                            None
                        }
                    }
                    X86Op::Alu {
                        kind: AluKind::Sub,
                        lhs,
                        rhs: Some(rhs),
                        ..
                    } => {
                        if let (Some((g, rem)), Some(&c)) =
                            (origin.get(lhs).copied().flatten(), consts.get(rhs))
                        {
                            Some((g, rem.wrapping_sub((c & 15) as u8) & 15))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if origin.get(&dst).copied() != Some(new_o) {
                    origin.insert(dst, new_o);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut edges = Vec::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let X86Op::CallDirect {
                target_va,
                in_gprs,
                ..
            } = &inst.op
            {
                for &(arg_gpr, val) in in_gprs {
                    if arg_gpr == Gpr::Rsp {
                        continue;
                    }
                    let local_align = local_align_map.value_align(val);
                    // Only attach `from_caller_param` when local_align doesn't already give
                    // strictly stronger exact mod-16 info (e.g. `and rcx, -16` overrides `rcx`).
                    let from_caller_param = if local_align.align == 16 {
                        None
                    } else {
                        origin.get(&val).copied().flatten()
                    };
                    edges.push(CallArgAlignEdge {
                        callee_va: *target_va,
                        arg_gpr,
                        local_align,
                        from_caller_param,
                    });
                }
            }
        }
    }
    edges
}

/// Unknown #139: Collects all guest VAs whose address is taken via `RIP`-relative `LEA`
/// inside `func` (e.g., callback function pointers or dispatch tables).
/// Any function whose VA is address-taken MUST be pinned to `AlignInfo::UNKNOWN`.
pub fn extract_lea_taken_vas(func: &X86Function) -> BTreeSet<u64> {
    let mut vas = BTreeSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let X86Op::Lea(addr) = &inst.op {
                if addr.rip_rel && addr.base.is_none() && addr.index.is_none() && addr.disp > 0 {
                    vas.insert(addr.disp as u64);
                }
            }
        }
    }
    vas
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, MemOrder, MemProvenance, Terminator, X86Inst};

    #[test]
    fn align_info_win64_rsp_prologue_and_masked_heap() {
        let rsp = AlignInfo { align: 16, rem: 8 };
        assert_eq!(rsp.guaranteed_align(), 8);
        assert!(can_use_rcpc2_atomic(MemType::I64, rsp, true, false));
        // After `sub rsp, 0x28`: (16, 8) - (16, 8) = (16, 0)
        let frame = rsp.sub(AlignInfo::from_const(0x28));
        assert_eq!(frame, AlignInfo { align: 16, rem: 0 });
        assert_eq!(frame.guaranteed_align(), 16);
        assert!(can_use_rcpc2_atomic(MemType::I64, frame, true, false));
        // Unaligned offset +3 from 16B frame:
        let unaligned_in_granule = frame.add(AlignInfo::from_const(3));
        assert_eq!(unaligned_in_granule.guaranteed_align(), 1);
        // android-2020 (no LSE2): MUST reject multi-byte atomic!
        assert!(!can_use_rcpc2_atomic(MemType::I32, unaligned_in_granule, true, false));
        // android-2024 (with LSE2): 3 + 4 = 7 <= 16 -> SAFE within 16B granule!
        assert!(can_use_rcpc2_atomic(MemType::I32, unaligned_in_granule, true, true));
        // 16B-crossing offset +14 with I32 (14 + 4 = 18 > 16): MUST reject even with LSE2!
        let crossing = frame.add(AlignInfo::from_const(14));
        assert!(!can_use_rcpc2_atomic(MemType::I32, crossing, true, true));
        // Unknown heap pointer: MUST reject multi-byte on both android-2020 and android-2024!
        assert!(!can_use_rcpc2_atomic(MemType::I64, AlignInfo::UNKNOWN, true, false));
        assert!(!can_use_rcpc2_atomic(MemType::I64, AlignInfo::UNKNOWN, true, true));
        // 1-byte I8: ALWAYS safe!
        assert!(can_use_rcpc2_atomic(MemType::I8, AlignInfo::UNKNOWN, false, false));
        assert!(can_use_rcpc2_atomic(MemType::I8, AlignInfo::UNKNOWN, true, false));
    }

    #[test]
    fn rcpc3_v128_and_pair_require_16b_alignment_and_both_features() {
        let a16 = AlignInfo { align: 16, rem: 0 };
        let a8 = AlignInfo { align: 16, rem: 8 };
        let a4 = AlignInfo { align: 16, rem: 4 };

        // Both +rcpc3 and +lse2 AND 16B alignment -> allowed
        assert!(can_use_rcpc3_v128_atomic(a16, true, true));
        assert!(can_use_rcpc3_pair_atomic(a16, true, true));
        assert!(can_use_tso_atomic(MemType::V128, a16, true, true, true));

        // 8B alignment -> MUST reject RCPC3 single-op (LLVM lowers atomic i128 align 8 to __atomic_load libcall!),
        // and Phase B3 (v48) disables RCPC2 dual-8B GPR splitting for V128 (uses native NEON ldr/str q + dmb).
        assert!(!can_use_rcpc3_v128_atomic(a8, true, true));
        assert!(!can_use_rcpc3_pair_atomic(a8, true, true));
        assert!(!can_use_tso_atomic(MemType::V128, a8, true, true, true));
        assert!(!can_use_rcpc3_v128_atomic(a4, true, true));
        assert!(!can_use_rcpc3_v128_atomic(AlignInfo::UNKNOWN, true, true));

        // Missing either +rcpc3 or +lse2 -> MUST reject RCPC3 single-op; without RCPC3, V128 uses NEON + dmb.
        assert!(!can_use_rcpc3_v128_atomic(a16, true, false));
        assert!(!can_use_rcpc3_v128_atomic(a16, false, true));
        assert!(!can_use_tso_atomic(MemType::V128, a16, true, true, false));
        assert!(!can_use_tso_atomic(MemType::V128, a16, false, true, false));
        assert!(!can_use_tso_atomic(MemType::V128, a16, true, false, false));
    }

    #[test]
    fn analyze_with_params_seeds_allocator_rax_and_param_aligns() {
        let mut func = X86Function::new("test_alloc_and_param", 0x1000);
        let mk = |dst: Option<ValueId>, op: X86Op, rip: u64| X86Inst {
            dst,
            dst_width: dst.map(|_| Width::W64),
            flag_def: None,
            op,
            guest_rip: rip,
        };
        let v_rcx = ValueId(0);
        let v_call = ValueId(1);
        let v_rax = ValueId(2);
        let v_ld_param = ValueId(3);
        let v_ld_alloc = ValueId(4);
        func.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                mk(Some(v_rcx), X86Op::EntryGpr(Gpr::Rcx), 0x1000),
                mk(
                    Some(v_call),
                    X86Op::CallDirect {
                        target_va: 0x14000_9000,
                        next_rip: 0x1005,
                        in_gprs: vec![(Gpr::Rcx, v_rcx)],
                        in_xmms: vec![],
                    },
                    0x1002,
                ),
                mk(
                    Some(v_rax),
                    X86Op::CallResultGpr {
                        call_id: v_call,
                        gpr: Gpr::Rax,
                    },
                    0x1005,
                ),
                mk(
                    Some(v_ld_param),
                    X86Op::Load {
                        ty: MemType::V128,
                        addr: AddrExpr::base_disp(v_rcx, 0),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x1008,
                ),
                mk(
                    Some(v_ld_alloc),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_rax, 8),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x100c,
                ),
            ],
            term: Terminator::Ret {
                ret_val: Some(v_ld_alloc),
                rsp_out: v_rcx,
                out_gprs: vec![(Gpr::Rax, v_ld_alloc)],
                out_xmms: vec![],
            },
        });

        let mut allocs = AllocatorSet::default();
        allocs.thunk_vas.insert(0x14000_9000);
        let mut palign = BTreeMap::new();
        palign.insert(Gpr::Rcx, AlignInfo { align: 16, rem: 0 });

        let amap = analyze_with_params(&func, &palign, &allocs);
        assert_eq!(amap.inst_addr_align(BlockId(0), 3), AlignInfo { align: 16, rem: 0 });
        assert_eq!(amap.inst_addr_align(BlockId(0), 4), AlignInfo { align: 16, rem: 8 });
        assert!(can_use_rcpc3_v128_atomic(amap.inst_addr_align(BlockId(0), 3), true, true));
        assert!(can_use_rcpc2_atomic(MemType::I64, amap.inst_addr_align(BlockId(0), 4), true, false));
    }

    #[test]
    fn align_provenance_tracks_and_mask_and_rip_rel() {
        let mut func = X86Function::new("test_align", 0x1000);
        let mk = |dst: Option<ValueId>, op: X86Op, rip: u64| X86Inst {
            dst,
            dst_width: dst.map(|_| Width::W64),
            flag_def: None,
            op,
            guest_rip: rip,
        };
        let v_rcx = ValueId(0);
        let v_mask = ValueId(1);
        let v_aligned = ValueId(2);
        let v_ld1 = ValueId(3);
        let v_ld2 = ValueId(4);
        let v_ld3 = ValueId(5);
        func.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x1000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                mk(Some(v_rcx), X86Op::EntryGpr(Gpr::Rcx), 0x1000),
                mk(Some(v_mask), X86Op::Const(Width::W64, !7u64), 0x1002),
                mk(
                    Some(v_aligned),
                    X86Op::Alu {
                        kind: AluKind::And,
                        width: Width::W64,
                        lhs: v_rcx,
                        rhs: Some(v_mask),
                        carry_in: None,
                        flag_needed: false,
                    },
                    0x1005,
                ),
                mk(
                    Some(v_ld1),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_aligned, 8),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x1008,
                ),
                mk(
                    Some(v_ld2),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_rcx, 0),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x100c,
                ),
                mk(
                    Some(v_ld3),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr {
                            base: None,
                            index: None,
                            disp: 0x1_4002_0008,
                            seg_gs: false,
                            rip_rel: true,
                        },
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x1010,
                ),
            ],
            term: Terminator::Ret {
                ret_val: Some(v_ld1),
                rsp_out: v_rcx,
                out_gprs: vec![(Gpr::Rax, v_ld1)],
                out_xmms: vec![],
            },
        });

        let amap = analyze(&func);
        assert_eq!(amap.inst_addr_align(BlockId(0), 3).guaranteed_align(), 8);
        assert_eq!(amap.inst_addr_align(BlockId(0), 4).guaranteed_align(), 1);
        assert_eq!(amap.inst_addr_align(BlockId(0), 5).guaranteed_align(), 8);
        assert!(can_use_rcpc2_atomic(MemType::I64, amap.inst_addr_align(BlockId(0), 3), true, false));
        assert!(!can_use_rcpc2_atomic(MemType::I64, amap.inst_addr_align(BlockId(0), 4), true, false));
        assert!(can_use_rcpc2_atomic(MemType::I64, amap.inst_addr_align(BlockId(0), 5), true, false));
    }

    #[test]
    fn v60_or_and_xor_const_preserve_alignment() {
        let a8 = AlignInfo { align: 8, rem: 0 };
        assert_eq!(a8.or_const(4), AlignInfo { align: 8, rem: 4 });
        assert!(can_use_rcpc2_atomic(MemType::I32, a8.or_const(4), true, false));
        let a16 = AlignInfo { align: 16, rem: 8 };
        assert_eq!(a16.xor_const(8), AlignInfo { align: 16, rem: 0 });
        assert_eq!(a16.or_const(0x100), AlignInfo { align: 16, rem: 8 });
        assert_eq!(AlignInfo::UNKNOWN.or_const(4), AlignInfo::UNKNOWN);
    }

    #[test]
    fn v60_private_stack_slot_forwards_aligned_pointer_across_spill_reload() {
        use crate::ir::{AddrExpr, BasicBlock, BlockId, MemOrder, MemProvenance, Terminator, ValueId, Width, X86Function, X86Inst};
        let mk = |dst: Option<ValueId>, op: X86Op, rip: u64| X86Inst {
            dst,
            dst_width: dst.map(|_| Width::W64),
            flag_def: None,
            op,
            guest_rip: rip,
        };
        let mut f = X86Function::new("spill_reload", 0x140001000);
        let v_rsp = ValueId(0);
        let v_ptr = ValueId(1);
        let v_reloaded = ValueId(2);
        let v_loaded = ValueId(3);
        f.blocks.push(BasicBlock {
            id: BlockId(0),
            guest_rip: 0x140001000,
            phis: vec![],
            flag_phis: vec![],
            insts: vec![
                mk(Some(v_rsp), X86Op::EntryGpr(Gpr::Rsp), 0x140001000),
                // v_ptr = rsp - 0x28 -> (8 - 40) mod 16 = 0 (16-byte aligned!)
                mk(Some(v_ptr), X86Op::Lea(AddrExpr::base_disp(v_rsp, -0x28)), 0x140001000),
                // Spill v_ptr into private stack slot [rsp - 0x10]
                mk(
                    None,
                    X86Op::Store {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_rsp, -0x10),
                        val: v_ptr,
                        prov: MemProvenance::GuestStackFrame { escapes: false, offset: Some(-0x10) },
                        order: MemOrder::Relaxed,
                    },
                    0x140001004,
                ),
                // Reload v_reloaded from [rsp - 0x10]
                mk(
                    Some(v_reloaded),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_rsp, -0x10),
                        prov: MemProvenance::GuestStackFrame { escapes: false, offset: Some(-0x10) },
                        order: MemOrder::Relaxed,
                    },
                    0x140001008,
                ),
                // Dereference [v_reloaded + 8] -> 8-byte aligned -> RCPC2 atomic safe!
                mk(
                    Some(v_loaded),
                    X86Op::Load {
                        ty: MemType::I64,
                        addr: AddrExpr::base_disp(v_reloaded, 8),
                        prov: MemProvenance::HeapOrGlobal,
                        order: MemOrder::TsoAcquire,
                    },
                    0x14000100c,
                ),
            ],
            term: Terminator::Ret {
                ret_val: Some(v_loaded),
                rsp_out: v_rsp,
                out_gprs: vec![(Gpr::Rax, v_loaded)],
                out_xmms: vec![],
            },
        });

        let amap = analyze(&f);
        assert_eq!(amap.value_align(v_reloaded), AlignInfo { align: 16, rem: 0 });
        assert!(can_use_rcpc2_atomic(MemType::I64, amap.inst_addr_align(BlockId(0), 4), true, true));

        // Negative soundness check: overlapping 4-byte store to [rsp - 0x0c] invalidates [rsp - 0x10].
        f.blocks[0].insts.insert(
            3,
            mk(
                None,
                X86Op::Store {
                    ty: MemType::I32,
                    addr: AddrExpr::base_disp(v_rsp, -0x0c),
                    val: v_ptr,
                    prov: MemProvenance::GuestStackFrame { escapes: false, offset: Some(-0x0c) },
                    order: MemOrder::Relaxed,
                },
                0x140001006,
            ),
        );
        let amap_clobbered = analyze(&f);
        assert_eq!(amap_clobbered.value_align(v_reloaded), AlignInfo::UNKNOWN);
    }
}
