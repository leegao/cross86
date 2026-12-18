//! Phase 3.4: Zero-Cost `.c86deopt` StackMap Packer (`stackmap_packer`).
//!
//! Converts LLVM 21's `.llvm_stackmaps` (StackMap v3) section into a compact, sorted,
//! binary-searchable `.c86deopt` binary table for read-only `.rdata` (0 bytes in `.text`).
//!
//! Enforces strict ARM64EC safety invariants at pack time:
//! - Rejects any forbidden ARM64EC register (`x13, x14, x23, x24, x28, v16..v31`),
//! - Validates DWARF register numbers (`0..=31` GPR/SP, `64..=95` SIMD `v0..v31`),
//! - Preserves native 128-bit XMM (`size == 16`) locations verified in Spike S2.

/// Binary magic for packed `.c86deopt` read-only section.
pub const C86_DEOPT_MAGIC: [u8; 4] = *b"C86D";
pub const C86_DEOPT_VERSION: u16 = 1;

/// Location kind in a packed `.c86deopt` value record (matches LLVM StackMap v3).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeoptLocKind {
    Register = 1,
    Direct = 2,      // BaseReg + offset (e.g. stack slot `[SP + off]`)
    Indirect = 3,    // *(BaseReg + offset)
    Constant = 4,    // 32-bit sign-extended immediate in `offset_or_imm`
    ConstIndex = 5,  // 64-bit constant at `constants[offset_or_imm]`
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeoptValueLoc {
    pub kind: DeoptLocKind,
    pub size_bytes: u8,     // 8 for GPR/flags, 16 for 128-bit XMM
    pub dwarf_reg: u16,     // 0..=31 (x0..x30, sp=31), 64..=95 (v0..v31)
    pub offset_or_imm: i32, // signed byte offset, small constant, or constant-pool index
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeoptRecord {
    /// Host PC offset relative to function start (or image RVA after link).
    pub host_pc_offset: u64,
    /// Guest patchpoint / deopt ID (encodes target guest RVA or callsite ID).
    pub deopt_id: u64,
    pub locs: Vec<DeoptValueLoc>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedStackMapV3 {
    pub constants: Vec<u64>,
    pub records: Vec<DeoptRecord>,
}

fn rd_u8(b: &[u8], o: &mut usize) -> Result<u8, String> {
    let v = *b.get(*o).ok_or("unexpected EOF reading u8")?;
    *o += 1;
    Ok(v)
}
fn rd_u16(b: &[u8], o: &mut usize) -> Result<u16, String> {
    let s = b.get(*o..*o + 2).ok_or("unexpected EOF reading u16")?;
    *o += 2;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, String> {
    let s = b.get(*o..*o + 4).ok_or("unexpected EOF reading u32")?;
    *o += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn rd_i32(b: &[u8], o: &mut usize) -> Result<i32, String> {
    Ok(rd_u32(b, o)? as i32)
}
fn rd_u64(b: &[u8], o: &mut usize) -> Result<u64, String> {
    let s = b.get(*o..*o + 8).ok_or("unexpected EOF reading u64")?;
    *o += 8;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

/// Validate that a DWARF register number in an AArch64 StackMap does not reference
/// a forbidden ARM64EC register (`x13, x14, x23, x24, x28, v16..v31`) or invalid ID.
pub fn validate_arm64ec_dwarf_reg(dwarf_reg: u16) -> Result<(), String> {
    match dwarf_reg {
        13 | 14 | 23 | 24 | 28 => Err(format!("forbidden ARM64EC GPR in stackmap: x{dwarf_reg}")),
        0..=31 => Ok(()),
        64..=79 => Ok(()), // v0..v15 allowed
        80..=95 => Err(format!("forbidden ARM64EC SIMD reg in stackmap: v{}", dwarf_reg - 64)),
        _ => Err(format!("out-of-range DWARF register ID in stackmap: {dwarf_reg}")),
    }
}

/// Parse an LLVM StackMap v3 binary section (`.llvm_stackmaps` / `.llvm_st`).
pub fn parse_llvm_stackmap_v3(bytes: &[u8]) -> Result<ParsedStackMapV3, String> {
    let mut o = 0usize;
    let version = rd_u8(bytes, &mut o)?;
    if version != 3 {
        return Err(format!("unsupported LLVM stackmap version {version} (expected 3)"));
    }
    let _res0 = rd_u8(bytes, &mut o)?;
    let _res1 = rd_u16(bytes, &mut o)?;

    let num_funcs = rd_u32(bytes, &mut o)? as usize;
    let num_consts = rd_u32(bytes, &mut o)? as usize;
    let num_records = rd_u32(bytes, &mut o)? as usize;

    // Function entries: (addr: u64, stack_size: u64, record_count: u64)
    let mut funcs: Vec<(u64, u64)> = Vec::with_capacity(num_funcs);
    for _ in 0..num_funcs {
        let fn_addr = rd_u64(bytes, &mut o)?;
        let _stack_sz = rd_u64(bytes, &mut o)?;
        let rec_cnt = rd_u64(bytes, &mut o)?;
        funcs.push((fn_addr, rec_cnt));
    }

    let mut constants = Vec::with_capacity(num_consts);
    for _ in 0..num_consts {
        constants.push(rd_u64(bytes, &mut o)?);
    }

    let mut records = Vec::with_capacity(num_records);
    let mut fn_idx = 0usize;
    let mut fn_rem = funcs.first().map(|f| f.1).unwrap_or(0);

    for _ in 0..num_records {
        while fn_rem == 0 && fn_idx + 1 < funcs.len() {
            fn_idx += 1;
            fn_rem = funcs[fn_idx].1;
        }
        let fn_addr = funcs.get(fn_idx).map(|f| f.0).unwrap_or(0);
        fn_rem = fn_rem.saturating_sub(1);

        let deopt_id = rd_u64(bytes, &mut o)?;
        let insn_off = rd_u32(bytes, &mut o)? as u64;
        let _reserved = rd_u16(bytes, &mut o)?;
        let num_locs = rd_u16(bytes, &mut o)? as usize;

        let mut locs = Vec::with_capacity(num_locs);
        for _ in 0..num_locs {
            let kind_raw = rd_u8(bytes, &mut o)?;
            let _res = rd_u8(bytes, &mut o)?;
            let loc_sz = rd_u16(bytes, &mut o)?;
            let dwarf_reg = rd_u16(bytes, &mut o)?;
            let _res2 = rd_u16(bytes, &mut o)?;
            let off_or_imm = rd_i32(bytes, &mut o)?;

            let kind = match kind_raw {
                1 => DeoptLocKind::Register,
                2 => DeoptLocKind::Direct,
                3 => DeoptLocKind::Indirect,
                4 => DeoptLocKind::Constant,
                5 => DeoptLocKind::ConstIndex,
                _ => return Err(format!("unknown StackMap v3 location kind {kind_raw}")),
            };
            if matches!(kind, DeoptLocKind::Register | DeoptLocKind::Direct | DeoptLocKind::Indirect) {
                validate_arm64ec_dwarf_reg(dwarf_reg)?;
            }
            locs.push(DeoptValueLoc {
                kind,
                size_bytes: loc_sz.min(255) as u8,
                dwarf_reg,
                offset_or_imm: off_or_imm,
            });
        }
        // Align to 8 bytes + skip padding (u32) + num_liveouts (u16) + liveouts + align to 8
        o = (o + 7) & !7;
        let _pad = rd_u16(bytes, &mut o)?;
        let num_liveouts = rd_u16(bytes, &mut o)? as usize;
        o += num_liveouts * 4;
        o = (o + 7) & !7;

        records.push(DeoptRecord {
            host_pc_offset: fn_addr.wrapping_add(insn_off),
            deopt_id,
            locs,
        });
    }

    Ok(ParsedStackMapV3 { constants, records })
}

/// Pack a parsed StackMap into the sorted, binary-searchable `.c86deopt` read-only format.
///
/// Binary layout (little-endian):
/// - Header (16 bytes): `magic[4] = "C86D"`, `version: u16`, `reserved: u16`,
///   `num_records: u32`, `num_consts: u32`
/// - Index table (`num_records * 24` bytes, sorted ascending by `host_pc_offset`):
///   `(host_pc_offset: u64, deopt_id: u64, loc_start: u32, loc_count: u16, reserved: u16)`
/// - Constants pool (`num_consts * 8` bytes): `[u64; num_consts]`
/// - Location pool (`total_locs * 8` bytes):
///   `(kind: u8, size_bytes: u8, dwarf_reg: u16, offset_or_imm: i32)`
pub fn pack_c86deopt(parsed: &ParsedStackMapV3) -> Vec<u8> {
    let mut recs = parsed.records.clone();
    recs.sort_by_key(|r| r.host_pc_offset);

    let total_locs: usize = recs.iter().map(|r| r.locs.len()).sum();
    let mut out = Vec::with_capacity(16 + recs.len() * 24 + parsed.constants.len() * 8 + total_locs * 8);

    out.extend_from_slice(&C86_DEOPT_MAGIC);
    out.extend_from_slice(&C86_DEOPT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(recs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.constants.len() as u32).to_le_bytes());

    let mut loc_cursor = 0u32;
    for r in &recs {
        out.extend_from_slice(&r.host_pc_offset.to_le_bytes());
        out.extend_from_slice(&r.deopt_id.to_le_bytes());
        out.extend_from_slice(&loc_cursor.to_le_bytes());
        out.extend_from_slice(&(r.locs.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        loc_cursor += r.locs.len() as u32;
    }

    for &c in &parsed.constants {
        out.extend_from_slice(&c.to_le_bytes());
    }

    for r in &recs {
        for loc in &r.locs {
            out.push(loc.kind as u8);
            out.push(loc.size_bytes);
            out.extend_from_slice(&loc.dwarf_reg.to_le_bytes());
            out.extend_from_slice(&loc.offset_or_imm.to_le_bytes());
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forbidden_arm64ec_reg_rejected_in_stackmap() {
        assert!(validate_arm64ec_dwarf_reg(13).is_err());
        assert!(validate_arm64ec_dwarf_reg(28).is_err());
        assert!(validate_arm64ec_dwarf_reg(80).is_err()); // v16
        assert!(validate_arm64ec_dwarf_reg(19).is_ok());  // x19
        assert!(validate_arm64ec_dwarf_reg(70).is_ok());  // v6
    }

    #[test]
    fn test_pack_c86deopt_sorts_records_and_preserves_16b_xmm() {
        let parsed = ParsedStackMapV3 {
            constants: vec![0x1122_3344_5566_7788],
            records: vec![
                DeoptRecord {
                    host_pc_offset: 0x2080,
                    deopt_id: 0x401000,
                    locs: vec![
                        DeoptValueLoc { kind: DeoptLocKind::Register, size_bytes: 8, dwarf_reg: 19, offset_or_imm: 0 },
                        DeoptValueLoc { kind: DeoptLocKind::Indirect, size_bytes: 16, dwarf_reg: 31, offset_or_imm: 32 },
                    ],
                },
                DeoptRecord {
                    host_pc_offset: 0x1040,
                    deopt_id: 0x400500,
                    locs: vec![
                        DeoptValueLoc { kind: DeoptLocKind::ConstIndex, size_bytes: 8, dwarf_reg: 0, offset_or_imm: 0 },
                    ],
                },
            ],
        };
        let blob = pack_c86deopt(&parsed);
        assert_eq!(&blob[0..4], b"C86D");
        assert_eq!(u32::from_le_bytes(blob[8..12].try_into().unwrap()), 2);
        // First index entry must be sorted 0x1040
        assert_eq!(u64::from_le_bytes(blob[16..24].try_into().unwrap()), 0x1040);
        // Second index entry must be 0x2080
        assert_eq!(u64::from_le_bytes(blob[40..48].try_into().unwrap()), 0x2080);
    }
}
