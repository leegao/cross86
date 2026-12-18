//! Phase 3.4: `#![no_std]` Zero-Cost `.c86deopt` Table Lookup & State Reconstructor.
//!
//! Used by the ARM64EC runtime (`frontend-arm64ec`) when an AOT function triggers
//! `@__c86_deopt_exit(target_rip)`. Walks the sorted read-only `.c86deopt` table via
//! O(log N) binary search and reconstructs architectural values (64-bit GPRs & 128-bit XMMs)
//! from the unwound host `CONTEXT` + host stack, with strict register-ID (`0..31`) and
//! stack-bounds (`[stack_limit, stack_base)`) checks on every dereference.

#[cfg(test)]
extern crate alloc;

pub const C86_DEOPT_MAGIC: [u8; 4] = *b"C86D";
pub const C86_DEOPT_VERSION: u16 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeoptUnwindError {
    BadHeader,
    NotFound { host_pc_offset: u64 },
    InvalidRegisterId { dwarf_reg: u16 },
    ForbiddenArm64ecRegister { dwarf_reg: u16 },
    StackOutOfBounds { addr: u64, size: u8, stack_limit: u64, stack_base: u64 },
    ConstIndexOutOfBounds { idx: i32, num_consts: u32 },
    UnsupportedLocationKind { kind: u8 },
    TruncatedTable,
}

/// Unwound host ARM64EC frame state provided by `ntdll!RtlVirtualUnwind`.
#[derive(Clone, Copy, Debug)]
pub struct HostFrameSnapshot {
    /// Host GPRs `x0..x30` plus `sp` at index 31.
    pub gpr: [u64; 32],
    /// Host 128-bit SIMD registers `q0..q15` (low 64, high 64).
    pub xmm: [[u64; 2]; 16],
    /// Host thread stack bounds from TEB (`[stack_limit, stack_base)`).
    pub stack_limit: u64,
    pub stack_base: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconstructedValue {
    Scalar64(u64),
    Vec128(u64, u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeoptRecordRef {
    pub host_pc_offset: u64,
    pub deopt_id: u64,
    pub loc_start: u32,
    pub loc_count: u16,
}

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// O(log N) binary search for `host_pc_offset` inside a read-only `.c86deopt` blob.
pub fn lookup_c86deopt_record(
    table: &[u8],
    host_pc_offset: u64,
) -> Result<(DeoptRecordRef, u32, u32), DeoptUnwindError> {
    if table.len() < 16 || table[0..4] != C86_DEOPT_MAGIC {
        return Err(DeoptUnwindError::BadHeader);
    }
    let version = rd_u16(table, 4).ok_or(DeoptUnwindError::BadHeader)?;
    if version != C86_DEOPT_VERSION {
        return Err(DeoptUnwindError::BadHeader);
    }
    let num_records = rd_u32(table, 8).ok_or(DeoptUnwindError::BadHeader)?;
    let num_consts = rd_u32(table, 12).ok_or(DeoptUnwindError::BadHeader)?;

    let idx_end = 16usize
        .checked_add((num_records as usize).checked_mul(24).ok_or(DeoptUnwindError::TruncatedTable)?)
        .ok_or(DeoptUnwindError::TruncatedTable)?;
    if table.len() < idx_end {
        return Err(DeoptUnwindError::TruncatedTable);
    }

    let mut lo = 0u32;
    let mut hi = num_records;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = 16 + (mid as usize) * 24;
        let pc = rd_u64(table, off).ok_or(DeoptUnwindError::TruncatedTable)?;
        if pc < host_pc_offset {
            lo = mid + 1;
        } else if pc > host_pc_offset {
            hi = mid;
        } else {
            let deopt_id = rd_u64(table, off + 8).ok_or(DeoptUnwindError::TruncatedTable)?;
            let loc_start = rd_u32(table, off + 16).ok_or(DeoptUnwindError::TruncatedTable)?;
            let loc_count = rd_u16(table, off + 20).ok_or(DeoptUnwindError::TruncatedTable)?;
            return Ok((
                DeoptRecordRef { host_pc_offset: pc, deopt_id, loc_start, loc_count },
                num_records,
                num_consts,
            ));
        }
    }

    Err(DeoptUnwindError::NotFound { host_pc_offset })
}

/// Reconstruct all deopt values for `rec` into `out_buf`, returning the number of values written.
///
/// `read_stack_bytes` abstracts safe host-stack reads (in production, reads from validated
/// `[stack_limit, stack_base)` memory; in tests, reads from a mock stack slice).
pub fn reconstruct_deopt_values<F>(
    table: &[u8],
    rec: DeoptRecordRef,
    num_records: u32,
    num_consts: u32,
    frame: &HostFrameSnapshot,
    out_buf: &mut [ReconstructedValue],
    mut read_stack_bytes: F,
) -> Result<usize, DeoptUnwindError>
where
    F: FnMut(u64, &mut [u8]) -> bool,
{
    let consts_off = 16usize + (num_records as usize) * 24;
    let locs_off = consts_off + (num_consts as usize) * 8;
    let count = rec.loc_count as usize;
    if count > out_buf.len() {
        return Err(DeoptUnwindError::TruncatedTable);
    }

    for i in 0..count {
        let entry_off = locs_off + ((rec.loc_start as usize) + i) * 8;
        if entry_off + 8 > table.len() {
            return Err(DeoptUnwindError::TruncatedTable);
        }
        let kind = table[entry_off];
        let size_bytes = table[entry_off + 1];
        let dwarf_reg = rd_u16(table, entry_off + 2).ok_or(DeoptUnwindError::TruncatedTable)?;
        let off_or_imm = rd_u32(table, entry_off + 4).ok_or(DeoptUnwindError::TruncatedTable)? as i32;

        let val = match kind {
            // 1: Register
            1 => {
                if matches!(dwarf_reg, 13 | 14 | 23 | 24 | 28 | 80..=95) {
                    return Err(DeoptUnwindError::ForbiddenArm64ecRegister { dwarf_reg });
                }
                if dwarf_reg <= 31 {
                    ReconstructedValue::Scalar64(frame.gpr[dwarf_reg as usize])
                } else if (64..=79).contains(&dwarf_reg) {
                    let q = frame.xmm[(dwarf_reg - 64) as usize];
                    ReconstructedValue::Vec128(q[0], q[1])
                } else {
                    return Err(DeoptUnwindError::InvalidRegisterId { dwarf_reg });
                }
            }
            // 2: Direct (`base_reg + offset`)
            2 => {
                if dwarf_reg > 31 {
                    return Err(DeoptUnwindError::InvalidRegisterId { dwarf_reg });
                }
                let addr = frame.gpr[dwarf_reg as usize].wrapping_add(off_or_imm as i64 as u64);
                ReconstructedValue::Scalar64(addr)
            }
            // 3: Indirect (`*(base_reg + offset)`) — strictly bounds-checked against [stack_limit, stack_base)
            3 => {
                if dwarf_reg > 31 {
                    return Err(DeoptUnwindError::InvalidRegisterId { dwarf_reg });
                }
                let addr = frame.gpr[dwarf_reg as usize].wrapping_add(off_or_imm as i64 as u64);
                let end = addr.checked_add(size_bytes as u64).ok_or(DeoptUnwindError::StackOutOfBounds {
                    addr,
                    size: size_bytes,
                    stack_limit: frame.stack_limit,
                    stack_base: frame.stack_base,
                })?;
                if addr < frame.stack_limit || end > frame.stack_base {
                    return Err(DeoptUnwindError::StackOutOfBounds {
                        addr,
                        size: size_bytes,
                        stack_limit: frame.stack_limit,
                        stack_base: frame.stack_base,
                    });
                }
                if size_bytes == 16 {
                    let mut raw = [0u8; 16];
                    if !read_stack_bytes(addr, &mut raw) {
                        return Err(DeoptUnwindError::StackOutOfBounds {
                            addr,
                            size: size_bytes,
                            stack_limit: frame.stack_limit,
                            stack_base: frame.stack_base,
                        });
                    }
                    let lo = u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]);
                    let hi = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
                    ReconstructedValue::Vec128(lo, hi)
                } else {
                    let mut raw = [0u8; 8];
                    let n = (size_bytes as usize).min(8);
                    if !read_stack_bytes(addr, &mut raw[..n]) {
                        return Err(DeoptUnwindError::StackOutOfBounds {
                            addr,
                            size: size_bytes,
                            stack_limit: frame.stack_limit,
                            stack_base: frame.stack_base,
                        });
                    }
                    ReconstructedValue::Scalar64(u64::from_le_bytes(raw))
                }
            }
            // 4: Small Constant
            4 => ReconstructedValue::Scalar64(off_or_imm as i64 as u64),
            // 5: Constant pool index
            5 => {
                if off_or_imm < 0 || (off_or_imm as u32) >= num_consts {
                    return Err(DeoptUnwindError::ConstIndexOutOfBounds { idx: off_or_imm, num_consts });
                }
                let c_off = consts_off + (off_or_imm as usize) * 8;
                let c = rd_u64(table, c_off).ok_or(DeoptUnwindError::TruncatedTable)?;
                ReconstructedValue::Scalar64(c)
            }
            other => return Err(DeoptUnwindError::UnsupportedLocationKind { kind: other }),
        };
        out_buf[i] = val;
    }

    Ok(count)
}

/// Apply a reconstructed sparse/delta `"deopt"` payload (Rule #56) onto an existing guest state.
///
/// `values[0]` MUST be `ReconstructedValue::Scalar64(layout_mask)`:
/// - bits `0..16`:  guest GPR bitmask (`0..15`), ascending order -> `gpr_out[r]`
/// - bits `16..32`: guest 128-bit XMM bitmask (`0..15`), ascending order -> `xmm_out[x]`
/// - bits `32..35`: guest flag bitmask (`0=NZCV, 1=PF, 2=AF`), ascending order -> `flags_out[f]`
///
/// Untouched guest registers are NOT modified (they remain valid in `MiniGuestState`).
/// Apply a reconstructed sparse/delta `"deopt"` payload onto guest state while respecting
/// `already_written_mask` (for multi-frame unwind from innermost callee to outer callers).
/// Only registers whose bit is 0 in `*already_written_mask` are written; written bits are
/// then ORed into `*already_written_mask`.
pub fn apply_sparse_deopt_with_mask(
    values: &[ReconstructedValue],
    gpr_out: &mut [u64; 16],
    xmm_out: &mut [[u64; 2]; 16],
    flags_out: &mut [u64; 3],
    already_written_mask: &mut u64,
) -> Result<u64, DeoptUnwindError> {
    let layout_mask = match values.first() {
        Some(ReconstructedValue::Scalar64(m)) => *m,
        _ => return Err(DeoptUnwindError::BadHeader),
    };
    let mut idx = 1usize;
    let mut newly_written = 0u64;
    for r in 0u8..16 {
        let bit = 1u64 << r;
        if (layout_mask & bit) != 0 {
            let v = match values.get(idx) {
                Some(ReconstructedValue::Scalar64(x)) => *x,
                _ => return Err(DeoptUnwindError::TruncatedTable),
            };
            if (*already_written_mask & bit) == 0 {
                gpr_out[r as usize] = v;
                newly_written |= bit;
            }
            idx += 1;
        }
    }
    for x in 0u8..16 {
        let bit = 1u64 << (16 + x);
        if (layout_mask & bit) != 0 {
            let (lo, hi) = match values.get(idx) {
                Some(ReconstructedValue::Vec128(lo, hi)) => (*lo, *hi),
                Some(ReconstructedValue::Scalar64(lo)) => (*lo, 0),
                None => return Err(DeoptUnwindError::TruncatedTable),
            };
            if (*already_written_mask & bit) == 0 {
                xmm_out[x as usize] = [lo, hi];
                newly_written |= bit;
            }
            idx += 1;
        }
    }
    for f in 0u8..3 {
        let bit = 1u64 << (32 + f);
        if (layout_mask & bit) != 0 {
            let v = match values.get(idx) {
                Some(ReconstructedValue::Scalar64(x)) => *x,
                _ => return Err(DeoptUnwindError::TruncatedTable),
            };
            if (*already_written_mask & bit) == 0 {
                flags_out[f as usize] = v;
                newly_written |= bit;
            }
            idx += 1;
        }
    }
    *already_written_mask |= newly_written;
    Ok(layout_mask)
}

/// Parse one or more concatenated LLVM v3 `.llvm_stackmaps` (`.llvm_st`) blobs from a linked
/// `.aot.dll` into a single sorted packed `.c86deopt` v1 (`C86D`) byte buffer (Unknown #65).
pub fn parse_concatenated_llvm_stackmaps_to_c86deopt(
    raw: &[u8],
    dll_base: u64,
) -> Option<alloc::vec::Vec<u8>> {
    use alloc::vec::Vec;
    struct Rec {
        host_pc_offset: u64,
        deopt_id: u64,
        locs: Vec<(u8, u8, u16, i32)>,
    }
    let mut all_consts: Vec<u64> = Vec::new();
    let mut all_recs: Vec<Rec> = Vec::new();
    let mut off = 0usize;

    while off < raw.len() {
        // Skip inter-shard 8-byte zero padding inserted by lld-link.
        while off < raw.len() && raw[off] == 0 {
            off += 1;
        }
        if off + 16 > raw.len() {
            break;
        }
        let ver = raw[off];
        if ver != 3 {
            break;
        }
        let num_funcs = rd_u32(raw, off + 4)? as usize;
        let num_consts = rd_u32(raw, off + 8)? as usize;
        let _num_recs = rd_u32(raw, off + 12)? as usize;
        off += 16;

        let mut funcs: Vec<(u64, u64)> = Vec::with_capacity(num_funcs);
        for _ in 0..num_funcs {
            if off + 24 > raw.len() {
                return None;
            }
            let fn_addr = rd_u64(raw, off)?;
            let rec_cnt = rd_u64(raw, off + 16)?;
            funcs.push((fn_addr, rec_cnt));
            off += 24;
        }

        let const_base = all_consts.len() as i32;
        for _ in 0..num_consts {
            if off + 8 > raw.len() {
                return None;
            }
            all_consts.push(rd_u64(raw, off)?);
            off += 8;
        }

        for &(fn_addr, rec_cnt) in &funcs {
            for _ in 0..rec_cnt {
                if off + 16 > raw.len() {
                    return None;
                }
                let patchpoint_id = rd_u64(raw, off)?;
                let insn_off = rd_u32(raw, off + 8)? as u64;
                let num_locs = rd_u16(raw, off + 14)? as usize;
                off += 16;

                let mut locs: Vec<(u8, u8, u16, i32)> = Vec::with_capacity(num_locs);
                // LLVM v3 statepoint/deopt records have 3 fixed header locations (CC, flags,
                // num_deopt_args) before the actual `"deopt"` bundle operands; however,
                // `call ... [ "deopt"(...) ]` emits locations starting at index 3 when
                // `patchpoint_id == 0xABCDEF0F` (LLVM's default deopt patchpoint ID).
                let skip_prefix = if patchpoint_id == 0xABCD_EF0F && num_locs >= 3 { 3 } else { 0 };
                for li in 0..num_locs {
                    if off + 12 > raw.len() {
                        return None;
                    }
                    let kind = raw[off];
                    let size = raw[off + 2];
                    let reg = rd_u16(raw, off + 4)?;
                    let mut val = rd_u32(raw, off + 8)? as i32;
                    if kind == 5 {
                        val = val.saturating_add(const_base);
                    }
                    if li >= skip_prefix {
                        locs.push((kind, size, reg, val));
                    }
                    off += 12;
                }
                // Align to 8 bytes, then skip padding(u16) + num_liveouts(u16) + liveouts(4B each), align 8
                off = (off + 7) & !7;
                if off + 4 > raw.len() {
                    return None;
                }
                let num_liveouts = rd_u16(raw, off + 2)? as usize;
                off += 4 + num_liveouts * 4;
                off = (off + 7) & !7;

                let host_pc_offset = fn_addr.wrapping_sub(dll_base).wrapping_add(insn_off);
                all_recs.push(Rec {
                    host_pc_offset,
                    deopt_id: patchpoint_id,
                    locs,
                });
            }
        }
    }

    if all_recs.is_empty() {
        return None;
    }
    all_recs.sort_by_key(|r| r.host_pc_offset);

    let total_locs: usize = all_recs.iter().map(|r| r.locs.len()).sum();
    let mut out = Vec::with_capacity(16 + all_recs.len() * 24 + all_consts.len() * 8 + total_locs * 8);
    out.extend_from_slice(&C86_DEOPT_MAGIC);
    out.extend_from_slice(&C86_DEOPT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(all_recs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(all_consts.len() as u32).to_le_bytes());

    let mut loc_cursor = 0u32;
    for r in &all_recs {
        out.extend_from_slice(&r.host_pc_offset.to_le_bytes());
        out.extend_from_slice(&r.deopt_id.to_le_bytes());
        out.extend_from_slice(&loc_cursor.to_le_bytes());
        out.extend_from_slice(&(r.locs.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        loc_cursor += r.locs.len() as u32;
    }
    for &c in &all_consts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for r in &all_recs {
        for &(kind, size, reg, val) in &r.locs {
            out.push(kind);
            out.push(size);
            out.extend_from_slice(&reg.to_le_bytes());
            out.extend_from_slice(&(val as u32).to_le_bytes());
        }
    }
    Some(out)
}

pub fn apply_sparse_deopt_to_guest_state(
    values: &[ReconstructedValue],
    gpr_out: &mut [u64; 16],
    xmm_out: &mut [[u64; 2]; 16],
    flags_out: &mut [u64; 3],
) -> Result<u64, DeoptUnwindError> {
    let layout_mask = match values.first() {
        Some(ReconstructedValue::Scalar64(m)) => *m,
        _ => return Err(DeoptUnwindError::BadHeader),
    };
    let mut idx = 1usize;
    for r in 0u8..16 {
        if (layout_mask & (1u64 << r)) != 0 {
            let Some(ReconstructedValue::Scalar64(v)) = values.get(idx) else {
                return Err(DeoptUnwindError::TruncatedTable);
            };
            gpr_out[r as usize] = *v;
            idx += 1;
        }
    }
    for x in 0u8..16 {
        if (layout_mask & (1u64 << (16 + x))) != 0 {
            let Some(ReconstructedValue::Vec128(lo, hi)) = values.get(idx) else {
                return Err(DeoptUnwindError::TruncatedTable);
            };
            xmm_out[x as usize] = [*lo, *hi];
            idx += 1;
        }
    }
    for f in 0u8..3 {
        if (layout_mask & (1u64 << (32 + f))) != 0 {
            let Some(ReconstructedValue::Scalar64(v)) = values.get(idx) else {
                return Err(DeoptUnwindError::TruncatedTable);
            };
            flags_out[f as usize] = *v;
            idx += 1;
        }
    }
    Ok(layout_mask)
}

/// Unwind a single AOT frame via an injected `RtlVirtualUnwind`-compatible stepper and
/// reconstruct its sparse `.c86deopt` values into `gpr_out` / `xmm_out` / `flags_out`.
///
/// Keeping the host unwind callback generic (`unwind_step`) allows the exact same `#![no_std]`
/// implementation to run against live `ntdll!RtlVirtualUnwind` in ARM64EC Wine/Windows AND
/// deterministic depth-8+ mock call-chain tests without stubs.
pub fn reconstruct_frame_from_c86deopt<R>(
    c86deopt_table: &[u8],
    dll_base: u64,
    host_pc: u64,
    frame: &HostFrameSnapshot,
    gpr_out: &mut [u64; 16],
    xmm_out: &mut [[u64; 2]; 16],
    flags_out: &mut [u64; 3],
    read_stack_bytes: R,
) -> Result<u64, DeoptUnwindError>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let host_pc_offset = host_pc.checked_sub(dll_base).ok_or(DeoptUnwindError::NotFound {
        host_pc_offset: host_pc,
    })?;
    let (rec, num_records, num_consts) = lookup_c86deopt_record(c86deopt_table, host_pc_offset)?;
    let mut scratch = [ReconstructedValue::Scalar64(0); 40];
    let n = reconstruct_deopt_values(
        c86deopt_table,
        rec,
        num_records,
        num_consts,
        frame,
        &mut scratch,
        read_stack_bytes,
    )?;
    apply_sparse_deopt_to_guest_state(&scratch[..n], gpr_out, xmm_out, flags_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_c86deopt_table() -> [u8; 16 + 2 * 24 + 8 + 4 * 8] {
        // 2 sorted records (pc 0x100 and 0x240), 1 const (0xDEAD_BEEF_CAFE_BABE), 4 locs
        let mut buf = [0u8; 16 + 2 * 24 + 8 + 4 * 8];
        buf[0..4].copy_from_slice(&C86_DEOPT_MAGIC);
        buf[4..6].copy_from_slice(&C86_DEOPT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&2u32.to_le_bytes()); // num_records
        buf[12..16].copy_from_slice(&1u32.to_le_bytes()); // num_consts

        // Record 0: pc = 0x100, deopt_id = 0x1000, loc_start = 0, loc_count = 3
        let r0 = 16;
        buf[r0..r0 + 8].copy_from_slice(&0x100u64.to_le_bytes());
        buf[r0 + 8..r0 + 16].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[r0 + 16..r0 + 20].copy_from_slice(&0u32.to_le_bytes());
        buf[r0 + 20..r0 + 22].copy_from_slice(&3u16.to_le_bytes());

        // Record 1: pc = 0x240, deopt_id = 0x2000, loc_start = 3, loc_count = 1 (forbidden reg v16=80)
        let r1 = 16 + 24;
        buf[r1..r1 + 8].copy_from_slice(&0x240u64.to_le_bytes());
        buf[r1 + 8..r1 + 16].copy_from_slice(&0x2000u64.to_le_bytes());
        buf[r1 + 16..r1 + 20].copy_from_slice(&3u32.to_le_bytes());
        buf[r1 + 20..r1 + 22].copy_from_slice(&1u16.to_le_bytes());

        // Const 0
        let c0 = 16 + 48;
        buf[c0..c0 + 8].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

        // Locs start at c0 + 8
        let l = c0 + 8;
        // Loc 0: Register x0 (dwarf_reg=0), size=8
        buf[l] = 1;
        buf[l + 1] = 8;
        buf[l + 2..l + 4].copy_from_slice(&0u16.to_le_bytes());
        // Loc 1: Register q6 (dwarf_reg=70), size=16
        buf[l + 8] = 1;
        buf[l + 9] = 16;
        buf[l + 10..l + 12].copy_from_slice(&70u16.to_le_bytes());
        // Loc 2: Indirect [sp + 16] (dwarf_reg=31), size=16
        buf[l + 16] = 3;
        buf[l + 17] = 16;
        buf[l + 18..l + 20].copy_from_slice(&31u16.to_le_bytes());
        buf[l + 20..l + 24].copy_from_slice(&16i32.to_le_bytes());
        // Loc 3: Forbidden Register v16 (dwarf_reg=80), size=16
        buf[l + 24] = 1;
        buf[l + 25] = 16;
        buf[l + 26..l + 28].copy_from_slice(&80u16.to_le_bytes());

        buf
    }

    #[test]
    fn binary_search_and_128bit_xmm_reconstruct_ok() {
        let table = build_test_c86deopt_table();
        let (rec, n_rec, n_const) = lookup_c86deopt_record(&table, 0x100).unwrap();
        assert_eq!(rec.deopt_id, 0x1000);
        assert_eq!(rec.loc_count, 3);

        let mut frame = HostFrameSnapshot {
            gpr: [0; 32],
            xmm: [[0; 2]; 16],
            stack_limit: 0x7000,
            stack_base: 0x8000,
        };
        frame.gpr[0] = 0x1234_5678_9ABC_DEF0;
        frame.gpr[31] = 0x7F00; // sp
        frame.xmm[6] = [0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011];

        let mut mock_stack = [0u8; 64];
        mock_stack[16..24].copy_from_slice(&0xCAFE_0001_0002_0003u64.to_le_bytes());
        mock_stack[24..32].copy_from_slice(&0xBEEF_0004_0005_0006u64.to_le_bytes());

        let mut out = [ReconstructedValue::Scalar64(0); 8];
        let n = reconstruct_deopt_values(&table, rec, n_rec, n_const, &frame, &mut out, |addr, dst| {
            let off = (addr - 0x7F00) as usize;
            dst.copy_from_slice(&mock_stack[off..off + dst.len()]);
            true
        })
        .unwrap();
        assert_eq!(n, 3);
        assert_eq!(out[0], ReconstructedValue::Scalar64(0x1234_5678_9ABC_DEF0));
        assert_eq!(out[1], ReconstructedValue::Vec128(0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011));
        assert_eq!(out[2], ReconstructedValue::Vec128(0xCAFE_0001_0002_0003, 0xBEEF_0004_0005_0006));
    }

    #[test]
    fn rejects_forbidden_arm64ec_reg_and_oob_stack() {
        let table = build_test_c86deopt_table();
        let mut frame = HostFrameSnapshot {
            gpr: [0; 32],
            xmm: [[0; 2]; 16],
            stack_limit: 0x7000,
            stack_base: 0x8000,
        };
        let mut out = [ReconstructedValue::Scalar64(0); 8];

        // Record 1 uses forbidden v16 (DWARF 80)
        let (rec1, n_rec, n_const) = lookup_c86deopt_record(&table, 0x240).unwrap();
        let err = reconstruct_deopt_values(&table, rec1, n_rec, n_const, &frame, &mut out, |_, _| true);
        assert_eq!(err, Err(DeoptUnwindError::ForbiddenArm64ecRegister { dwarf_reg: 80 }));

        // Record 0 with SP out of [stack_limit, stack_base) must fail with StackOutOfBounds
        frame.gpr[31] = 0x7FF8; // 0x7FF8 + 16 + 16 > 0x8000
        let (rec0, _, _) = lookup_c86deopt_record(&table, 0x100).unwrap();
        let err2 = reconstruct_deopt_values(&table, rec0, n_rec, n_const, &frame, &mut out, |_, _| true);
        assert!(matches!(err2, Err(DeoptUnwindError::StackOutOfBounds { .. })));
    }

    #[test]
    fn sparse_deopt_depth8_unwind_preserves_untouched_guest_regs() {
        // Build a .c86deopt table with 8 frames (depth 0..7) at host PC offsets 0x1000..0x8000.
        // Each frame updates a sparse subset: GPR[depth] (via host x1), XMM[depth] (via host q2),
        // and NZCV flag (via small constant 0x6000_0000 + depth), leaving all other guest regs untouched.
        const DEPTH: usize = 8;
        const HDR: usize = 16;
        const REC_SZ: usize = 24;
        const LOCS_PER_REC: usize = 4; // [layout_mask, gpr, xmm, nzcv]
        let mut buf = [0u8; HDR + DEPTH * REC_SZ + DEPTH * 8 + DEPTH * LOCS_PER_REC * 8];
        buf[0..4].copy_from_slice(&C86_DEOPT_MAGIC);
        buf[4..6].copy_from_slice(&C86_DEOPT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&(DEPTH as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(DEPTH as u32).to_le_bytes()); // 1 const (layout_mask) per frame

        let consts_off = HDR + DEPTH * REC_SZ;
        let locs_off = consts_off + DEPTH * 8;

        for d in 0..DEPTH {
            let r_off = HDR + d * REC_SZ;
            let pc_off = ((d + 1) as u64) * 0x1000;
            buf[r_off..r_off + 8].copy_from_slice(&pc_off.to_le_bytes());
            buf[r_off + 8..r_off + 16].copy_from_slice(&(0x14000_1000u64 + (d as u64) * 0x100).to_le_bytes());
            buf[r_off + 16..r_off + 20].copy_from_slice(&((d * LOCS_PER_REC) as u32).to_le_bytes());
            buf[r_off + 20..r_off + 22].copy_from_slice(&(LOCS_PER_REC as u16).to_le_bytes());

            let mask: u64 = (1u64 << d) | (1u64 << (16 + d)) | (1u64 << 32);
            let c_off = consts_off + d * 8;
            buf[c_off..c_off + 8].copy_from_slice(&mask.to_le_bytes());

            let l = locs_off + d * LOCS_PER_REC * 8;
            // Loc 0: layout_mask from constant pool index d
            buf[l] = 5;
            buf[l + 1] = 8;
            buf[l + 4..l + 8].copy_from_slice(&(d as i32).to_le_bytes());
            // Loc 1: GPR[d] in host x1 (dwarf_reg=1)
            buf[l + 8] = 1;
            buf[l + 9] = 8;
            buf[l + 10..l + 12].copy_from_slice(&1u16.to_le_bytes());
            // Loc 2: XMM[d] in host q2 (dwarf_reg=66)
            buf[l + 16] = 1;
            buf[l + 17] = 16;
            buf[l + 18..l + 20].copy_from_slice(&66u16.to_le_bytes());
            // Loc 3: NZCV in small constant
            buf[l + 24] = 4;
            buf[l + 25] = 8;
            buf[l + 28..l + 32].copy_from_slice(&(0x6000_0000i32 + d as i32).to_le_bytes());
        }

        // Pre-populate guest state with sentinel values to verify untouched regs survive intact.
        let mut gpr_out = [0xAAAA_BBBB_CCCC_DDDDu64; 16];
        let mut xmm_out = [[0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64]; 16];
        let mut flags_out = [0u64, 0x1234, 0x5678]; // PF & AF untouched
        let dll_base = 0x0000_7FF6_0000_0000u64;

        // Simulate unwinding 8 frames from innermost (d=7) to outermost (d=0).
        for d in (0..DEPTH).rev() {
            let mut frame = HostFrameSnapshot {
                gpr: [0; 32],
                xmm: [[0; 2]; 16],
                stack_limit: 0x7000,
                stack_base: 0x8000,
            };
            frame.gpr[1] = 0xDE00_0000_0000_0000u64 | (d as u64);
            frame.xmm[2] = [0xF000_0000u64 | (d as u64), 0xE000_0000u64 | (d as u64)];
            let host_pc = dll_base + ((d + 1) as u64) * 0x1000;
            let applied_mask = reconstruct_frame_from_c86deopt(
                &buf,
                dll_base,
                host_pc,
                &frame,
                &mut gpr_out,
                &mut xmm_out,
                &mut flags_out,
                |_, _| false,
            )
            .unwrap();
            assert_eq!(applied_mask, (1u64 << d) | (1u64 << (16 + d)) | (1u64 << 32));
        }

        // Verify all 8 unwound GPRs/XMMs updated, while GPR[8..16], XMM[8..16], PF, AF stayed untouched!
        for d in 0..DEPTH {
            assert_eq!(gpr_out[d], 0xDE00_0000_0000_0000u64 | (d as u64));
            assert_eq!(xmm_out[d], [0xF000_0000u64 | (d as u64), 0xE000_0000u64 | (d as u64)]);
        }
        for u in DEPTH..16 {
            assert_eq!(gpr_out[u], 0xAAAA_BBBB_CCCC_DDDDu64);
            assert_eq!(xmm_out[u], [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64]);
        }
        assert_eq!(flags_out[0], 0x6000_0000); // outermost d=0 wrote NZCV last
        assert_eq!(flags_out[1], 0x1234);      // PF untouched
        assert_eq!(flags_out[2], 0x5678);      // AF untouched
    }
}
