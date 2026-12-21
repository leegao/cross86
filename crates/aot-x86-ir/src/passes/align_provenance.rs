//! Unknown #136: Modular Alignment Provenance Analysis (`AlignInfo` abstract domain).
//!
//! Tracks `v ≡ rem (mod align)` for `align ∈ {1, 2, 4, 8, 16}` across the SSA CFG
//! (including loops via monotone fixpoint iteration) so that `FEAT_LRCPC2`
//! (`ldapur`/`ldapr`/`stlur`/`stlr`) is ONLY emitted when hardware alignment
//! guarantees hold:
//! - `android-2020` (`+rcpc-immo`, no `+lse2`, Cortex-A76/A77/A78): requires proven
//!   natural alignment (`guaranteed_align() >= ty.byte_size()`), preventing `SIGBUS`
//!   alignment faults on unaligned multi-byte heap accesses.
//! - `android-2024` (`+rcpc-immo,+lse2`, Cortex-X3/X4/X925/Oryon): permits naturally
//!   aligned accesses OR accesses proven not to cross a 16-byte granule
//!   (`align == 16 && rem + sz <= 16`). Unknown-alignment heap pointers still fall back
//!   to unaligned-safe `ldr`/`str` + Tier 4 delay-set barriers.
//! - 1-byte (`MemType::I8`) accesses are always safe (`ldarb`/`stlrb`/`ldaprb`).

use std::collections::BTreeMap;

use crate::ir::{AddrExpr, AluKind, BlockId, Gpr, MemType, ValueId, Width, X86Function, X86Op};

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

    /// Lattice join (least upper bound / conservative merge at CFG Phis).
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
            // Preserve `self`'s known low bits masked by `mask`, if all bits below `self.align` are known.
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
}

/// Shared hardware soundness predicate for emitting ARM64 atomic TSO instructions
/// (`ldarb`/`stlrb`, `ldapur`/`stlur`, `ldapr`/`stlr`) instead of plain `ldr`/`str` + `dmb`.
///
/// Called identically by both `tso_delay_set` (analysis) and `aot-llvm-v2` (LLVM IR emission)
/// so the two never disagree.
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

/// Runs monotone fixpoint alignment provenance analysis over `func`.
pub fn analyze(func: &X86Function) -> AlignMap {
    // Collect exact integer constants for `And` / `Shl` / `Mul` transfer functions.
    let mut consts: BTreeMap<ValueId, u64> = BTreeMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let (Some(dst), X86Op::Const(_, v)) = (inst.dst, &inst.op) {
                consts.insert(dst, *v);
            }
        }
    }

    // Track `Option<AlignInfo>` where `None` = Top (unvisited) during optimistic fixpoint.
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
                    X86Op::EntryGpr(_) => AlignInfo::UNKNOWN,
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
}
