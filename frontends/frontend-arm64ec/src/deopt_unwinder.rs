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
    // Unknown #70: When LLVM -O2 inlines a callee with a "deopt" bundle into a caller callsite
    // that also has a "deopt" bundle, InlineFunction concatenates them outer-to-inner:
    //   [outer_mask, outer_vals..., inner_mask, inner_vals...].
    // Slice all concatenated sub-frames and apply them innermost-to-outermost so inner values win.
    if values.is_empty() {
        return Err(DeoptUnwindError::BadHeader);
    }
    const MAX_INLINED_SUBFRAMES: usize = 32;
    let mut subframes = [(0usize, 0u64); MAX_INLINED_SUBFRAMES];
    let mut n_sub = 0usize;
    let mut cursor = 0usize;
    while cursor < values.len() {
        if n_sub >= MAX_INLINED_SUBFRAMES {
            return Err(DeoptUnwindError::TruncatedTable);
        }
        let layout_mask = match values.get(cursor) {
            Some(ReconstructedValue::Scalar64(m)) => *m,
            _ => return Err(DeoptUnwindError::BadHeader),
        };
        let expected_vals = (layout_mask & 0x7_FFFF_FFFF).count_ones() as usize;
        if cursor + 1 + expected_vals > values.len() {
            return Err(DeoptUnwindError::TruncatedTable);
        }
        subframes[n_sub] = (cursor, layout_mask);
        n_sub += 1;
        cursor += 1 + expected_vals;
    }

    let mut combined_mask = 0u64;
    for &(start, layout_mask) in subframes[..n_sub].iter().rev() {
        let mut idx = start + 1;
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
        combined_mask |= layout_mask;
    }
    Ok(combined_mask)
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


/// Pure `#![no_std]` Windows ARM64 `.pdata`/`.xdata` single-frame unwinder (Unknown #69 & #72).
///
/// Unwinds one AOT host frame directly from the `.aot.dll`'s PE `.pdata` exception directory and
/// `.xdata` unwind codes, avoiding Wine Hangover 11.16 ARM64EC `ntdll!RtlVirtualUnwind`'s
/// AMD64-vs-ARM64 `CONTEXT` layout mismatch (which overflowed 912 B and halted multi-frame unwinds).
///
/// Updates `frame.gpr` (`x19..x30`, `sp = gpr[31]`), `frame.xmm` (`q6..q15`), and returns the
/// caller's return PC (`new_pc`).
pub fn unwind_arm64_pe_frame<R>(
    pe_bytes_at_rva: impl Fn(u32, usize) -> Option<&'static [u8]>,
    pdata_rva: u32,
    pdata_size: u32,
    pc_rva: u32,
    frame: &mut HostFrameSnapshot,
    mut read_stack_bytes: R,
) -> Option<u64>
where
    R: FnMut(u64, &mut [u8]) -> bool,
{
    let entry_count = (pdata_size / 8) as usize;
    if entry_count == 0 {
        return None;
    }
    let pdata = pe_bytes_at_rva(pdata_rva, entry_count * 8)?;

    // Binary search for greatest BeginAddress <= pc_rva.
    let mut lo = 0usize;
    let mut hi = entry_count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let begin = rd_u32(pdata, mid * 8)?;
        if begin <= pc_rva {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        // Leaf frame with no .pdata entry: caller PC is in x30.
        return Some(frame.gpr[30]);
    }
    let idx = lo - 1;
    let begin_rva = rd_u32(pdata, idx * 8)?;
    let unwind_data = rd_u32(pdata, idx * 8 + 4)?;
    let flag = unwind_data & 3;

    let read_u64 = |read_stack: &mut R, addr: u64| -> Option<u64> {
        let mut b = [0u8; 8];
        if !read_stack(addr, &mut b) {
            return None;
        }
        Some(u64::from_le_bytes(b))
    };
    let read_u128_pair = |read_stack: &mut R, addr: u64| -> Option<[u64; 2]> {
        let mut b = [0u8; 16];
        if !read_stack(addr, &mut b) {
            return None;
        }
        Some([
            u64::from_le_bytes(b[0..8].try_into().ok()?),
            u64::from_le_bytes(b[8..16].try_into().ok()?),
        ])
    };

    if flag == 1 || flag == 2 {
        // Packed ARM64 unwind data.
        let func_len = ((unwind_data >> 2) & 0x7ff) * 4;
        if pc_rva >= begin_rva.saturating_add(func_len) {
            return Some(frame.gpr[30]);
        }
        let reg_f = ((unwind_data >> 13) & 0x7) as usize;
        let reg_i = ((unwind_data >> 16) & 0xf) as usize;
        let h = ((unwind_data >> 20) & 1) != 0;
        let cr = (unwind_data >> 21) & 3;
        let frame_size = (((unwind_data >> 23) & 0x1ff) as u64) * 16;

        let mut int_sz = reg_i * 8;
        if cr == 1 {
            int_sz += 8;
        }
        let fp_sz = if reg_f > 0 { (reg_f + 1) * 8 } else { 0 };
        let mut reg_save_size = ((int_sz + fp_sz + 15) & !15) as u64;
        if cr == 3 {
            reg_save_size += 16;
        }
        let home_size = if h { 64u64 } else { 0u64 };
        let local_alloc = frame_size.saturating_sub(reg_save_size + home_size);
        let save_base = frame.gpr[31].wrapping_add(local_alloc);

        if cr == 3 {
            // Chained FP/LR at save_base (frame.gpr[29] == save_base).
            frame.gpr[29] = read_u64(&mut read_stack_bytes, save_base)?;
            frame.gpr[30] = read_u64(&mut read_stack_bytes, save_base + 8)?;
        }
        let mut cur = save_base + if cr == 3 { 16 } else { 0 };
        for i in 0..reg_i {
            let r = 19 + i;
            if r < 29 {
                frame.gpr[r] = read_u64(&mut read_stack_bytes, cur)?;
            }
            cur += 8;
        }
        if cr == 1 {
            frame.gpr[30] = read_u64(&mut read_stack_bytes, cur)?;
            cur += 8;
        }
        if reg_f > 0 {
            for i in 0..=reg_f {
                let f = 8 + i;
                if f < 16 {
                    frame.xmm[f][0] = read_u64(&mut read_stack_bytes, cur)?;
                }
                cur += 8;
            }
        }
        frame.gpr[31] = frame.gpr[31].wrapping_add(frame_size);
        return Some(frame.gpr[30]);
    }

    if flag != 0 {
        return None;
    }

    // Unpacked .xdata record at `unwind_data` RVA.
    let xhdr = pe_bytes_at_rva(unwind_data, 8)?;
    let word0 = rd_u32(xhdr, 0)?;
    let func_len = (word0 & 0x3_ffff) * 4;
    if pc_rva >= begin_rva.saturating_add(func_len) {
        return Some(frame.gpr[30]);
    }
    let e_flag = ((word0 >> 21) & 1) != 0;
    let mut epilogue_count = ((word0 >> 22) & 0x1f) as usize;
    let mut code_words = ((word0 >> 27) & 0x1f) as usize;
    let mut header_bytes = 4usize;
    if epilogue_count == 0 && code_words == 0 {
        let word1 = rd_u32(xhdr, 4)?;
        epilogue_count = (word1 & 0xffff) as usize;
        code_words = ((word1 >> 16) & 0xff) as usize;
        header_bytes = 8;
    }
    let scope_bytes = if e_flag { 0 } else { epilogue_count * 4 };
    let code_bytes = code_words * 4;
    let full_xdata = pe_bytes_at_rva(unwind_data, header_bytes + scope_bytes + code_bytes)?;
    let codes = &full_xdata[header_bytes + scope_bytes..header_bytes + scope_bytes + code_bytes];

    // Walk unwind opcodes forward (already stored in reverse-prologue = unwind order).
    let mut i = 0usize;
    let mut pending_save_next: usize = 0;
    while i < codes.len() {
        let b0 = codes[i];
        if b0 <= 0x1f {
            // alloc_s: sp += (b0 & 0x1f) * 16
            frame.gpr[31] = frame.gpr[31].wrapping_add(((b0 & 0x1f) as u64) * 16);
            i += 1;
        } else if b0 <= 0x3f {
            // save_r19r20_x: ldp x19, x20, [sp], #z*8
            let z = ((b0 & 0x1f) as u64) * 8;
            let base_sp = frame.gpr[31];
            frame.gpr[19] = read_u64(&mut read_stack_bytes, base_sp)?;
            frame.gpr[20] = read_u64(&mut read_stack_bytes, base_sp + 8)?;
            for k in 1..=pending_save_next {
                let r = 19 + 2 * k;
                if r + 1 <= 30 {
                    frame.gpr[r] = read_u64(&mut read_stack_bytes, base_sp + (k as u64) * 16)?;
                    frame.gpr[r + 1] = read_u64(&mut read_stack_bytes, base_sp + (k as u64) * 16 + 8)?;
                }
            }
            pending_save_next = 0;
            frame.gpr[31] = base_sp.wrapping_add(z);
            i += 1;
        } else if b0 <= 0x7f {
            // save_fplr: ldp x29, x30, [sp, #z*8]
            let z = ((b0 & 0x3f) as u64) * 8;
            let addr = frame.gpr[31].wrapping_add(z);
            frame.gpr[29] = read_u64(&mut read_stack_bytes, addr)?;
            frame.gpr[30] = read_u64(&mut read_stack_bytes, addr + 8)?;
            i += 1;
        } else if b0 <= 0xbf {
            // save_fplr_x: ldp x29, x30, [sp], #(z+1)*8
            let z = (((b0 & 0x3f) as u64) + 1) * 8;
            let addr = frame.gpr[31];
            frame.gpr[29] = read_u64(&mut read_stack_bytes, addr)?;
            frame.gpr[30] = read_u64(&mut read_stack_bytes, addr + 8)?;
            frame.gpr[31] = addr.wrapping_add(z);
            i += 1;
        } else if b0 <= 0xc7 {
            // alloc_m (2B)
            let b1 = *codes.get(i + 1)?;
            let sz = ((((b0 & 7) as u64) << 8) | (b1 as u64)) * 16;
            frame.gpr[31] = frame.gpr[31].wrapping_add(sz);
            i += 2;
        } else if b0 <= 0xcb {
            // save_regp (2B): ldp x(19+x), x(20+x), [sp, #z*8]
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 3) as usize) << 2) | ((b1 >> 6) as usize);
            let z = ((b1 & 0x3f) as u64) * 8;
            let base = frame.gpr[31].wrapping_add(z);
            let r0 = 19 + x;
            if r0 + 1 <= 30 {
                frame.gpr[r0] = read_u64(&mut read_stack_bytes, base)?;
                frame.gpr[r0 + 1] = read_u64(&mut read_stack_bytes, base + 8)?;
            }
            for k in 1..=pending_save_next {
                let rk = r0 + 2 * k;
                if rk + 1 <= 30 {
                    frame.gpr[rk] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16)?;
                    frame.gpr[rk + 1] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16 + 8)?;
                }
            }
            pending_save_next = 0;
            i += 2;
        } else if b0 <= 0xcf {
            // save_regp_x (2B): ldp x(19+x), x(20+x), [sp], #(z+1)*8
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 3) as usize) << 2) | ((b1 >> 6) as usize);
            let z = (((b1 & 0x3f) as u64) + 1) * 8;
            let base = frame.gpr[31];
            let r0 = 19 + x;
            if r0 + 1 <= 30 {
                frame.gpr[r0] = read_u64(&mut read_stack_bytes, base)?;
                frame.gpr[r0 + 1] = read_u64(&mut read_stack_bytes, base + 8)?;
            }
            for k in 1..=pending_save_next {
                let rk = r0 + 2 * k;
                if rk + 1 <= 30 {
                    frame.gpr[rk] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16)?;
                    frame.gpr[rk + 1] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16 + 8)?;
                }
            }
            pending_save_next = 0;
            frame.gpr[31] = base.wrapping_add(z);
            i += 2;
        } else if b0 <= 0xd3 {
            // save_reg (2B): ldr x(19+x), [sp, #z*8]
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 3) as usize) << 2) | ((b1 >> 6) as usize);
            let z = ((b1 & 0x3f) as u64) * 8;
            let r0 = 19 + x;
            if r0 <= 30 {
                frame.gpr[r0] = read_u64(&mut read_stack_bytes, frame.gpr[31].wrapping_add(z))?;
            }
            i += 2;
        } else if b0 <= 0xd5 {
            // save_reg_x (2B): ldr x(19+x), [sp], #(z+1)*8
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 1) as usize) << 3) | ((b1 >> 5) as usize);
            let z = (((b1 & 0x1f) as u64) + 1) * 8;
            let r0 = 19 + x;
            if r0 <= 30 {
                frame.gpr[r0] = read_u64(&mut read_stack_bytes, frame.gpr[31])?;
            }
            frame.gpr[31] = frame.gpr[31].wrapping_add(z);
            i += 2;
        } else if b0 <= 0xd7 {
            // save_lrpair (2B): ldp x(19+2*x), lr, [sp, #z*8]
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 1) as usize) << 2) | ((b1 >> 6) as usize);
            let z = ((b1 & 0x3f) as u64) * 8;
            let base = frame.gpr[31].wrapping_add(z);
            let r0 = 19 + 2 * x;
            if r0 <= 30 {
                frame.gpr[r0] = read_u64(&mut read_stack_bytes, base)?;
            }
            frame.gpr[30] = read_u64(&mut read_stack_bytes, base + 8)?;
            i += 2;
        } else if b0 <= 0xd9 {
            // save_fregp (2B): ldp d(8+x), d(9+x), [sp, #z*8]
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 1) as usize) << 2) | ((b1 >> 6) as usize);
            let z = ((b1 & 0x3f) as u64) * 8;
            let base = frame.gpr[31].wrapping_add(z);
            let f0 = 8 + x;
            if f0 + 1 < 16 {
                frame.xmm[f0][0] = read_u64(&mut read_stack_bytes, base)?;
                frame.xmm[f0 + 1][0] = read_u64(&mut read_stack_bytes, base + 8)?;
            }
            for k in 1..=pending_save_next {
                let fk = f0 + 2 * k;
                if fk + 1 < 16 {
                    frame.xmm[fk][0] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16)?;
                    frame.xmm[fk + 1][0] = read_u64(&mut read_stack_bytes, base + (k as u64) * 16 + 8)?;
                }
            }
            pending_save_next = 0;
            i += 2;
        } else if b0 <= 0xdb {
            // save_fregp_x (2B)
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 1) as usize) << 2) | ((b1 >> 6) as usize);
            let z = (((b1 & 0x3f) as u64) + 1) * 8;
            let base = frame.gpr[31];
            let f0 = 8 + x;
            if f0 + 1 < 16 {
                frame.xmm[f0][0] = read_u64(&mut read_stack_bytes, base)?;
                frame.xmm[f0 + 1][0] = read_u64(&mut read_stack_bytes, base + 8)?;
            }
            pending_save_next = 0;
            frame.gpr[31] = base.wrapping_add(z);
            i += 2;
        } else if b0 <= 0xdd {
            // save_freg (2B)
            let b1 = *codes.get(i + 1)?;
            let x = (((b0 & 1) as usize) << 2) | ((b1 >> 6) as usize);
            let z = ((b1 & 0x3f) as u64) * 8;
            let f0 = 8 + x;
            if f0 < 16 {
                frame.xmm[f0][0] = read_u64(&mut read_stack_bytes, frame.gpr[31].wrapping_add(z))?;
            }
            i += 2;
        } else if b0 == 0xde {
            // save_freg_x (2B)
            let b1 = *codes.get(i + 1)?;
            let x = (b1 >> 5) as usize;
            let z = (((b1 & 0x1f) as u64) + 1) * 8;
            let f0 = 8 + x;
            if f0 < 16 {
                frame.xmm[f0][0] = read_u64(&mut read_stack_bytes, frame.gpr[31])?;
            }
            frame.gpr[31] = frame.gpr[31].wrapping_add(z);
            i += 2;
        } else if b0 == 0xe0 {
            // alloc_l (4B)
            let b1 = *codes.get(i + 1)? as u64;
            let b2 = *codes.get(i + 2)? as u64;
            let b3 = *codes.get(i + 3)? as u64;
            let sz = ((b1 << 16) | (b2 << 8) | b3) * 16;
            frame.gpr[31] = frame.gpr[31].wrapping_add(sz);
            i += 4;
        } else if b0 == 0xe1 {
            // set_fp (1B)
            frame.gpr[31] = frame.gpr[29];
            i += 1;
        } else if b0 == 0xe2 {
            // add_fp (2B)
            let b1 = *codes.get(i + 1)? as u64;
            frame.gpr[31] = frame.gpr[29].wrapping_sub(b1 * 8);
            i += 2;
        } else if b0 == 0xe3 {
            // nop
            i += 1;
        } else if b0 == 0xe4 || b0 == 0xe5 {
            // end / end_c
            break;
        } else if b0 == 0xe6 {
            // save_next (1B): applies to the following pair opcode in reverse-prologue order.
            pending_save_next += 1;
            i += 1;
        } else if b0 == 0xe7 {
            // save_any_reg (3B): 11100111 | 0 p h r4..r0 | c1 c0 o5..o0
            //   p  = b1 bit 6 (pair vs single)
            //   h  = b1 bit 5 (pre-dec in prolog / post-inc in epilog)
            //   r  = b1 bits 4..0 (register number)
            //   cr = b2 bits 7..6 (0=X, 1=D, 2=Q)
            //   o  = b2 bits 5..0 (offset units: 16B if Q or post_inc, else 8B)
            let b1 = *codes.get(i + 1)?;
            let b2 = *codes.get(i + 2)?;
            let is_pair = (b1 & 0x40) != 0;
            let post_inc = (b1 & 0x20) != 0;
            let reg_class = (b2 >> 6) & 3; // 0=X, 1=D, 2=Q
            let reg = (b1 & 0x1f) as usize;
            let off_units = (b2 & 0x3f) as u64;
            let scale = if reg_class == 2 || post_inc { 16u64 } else { 8u64 };
            let off = if post_inc { (off_units + 1) * scale } else { off_units * scale };
            let base = if post_inc { frame.gpr[31] } else { frame.gpr[31].wrapping_add(off) };
            match reg_class {
                0 => {
                    if reg <= 30 {
                        frame.gpr[reg] = read_u64(&mut read_stack_bytes, base)?;
                    }
                    if is_pair && reg + 1 <= 30 {
                        frame.gpr[reg + 1] = read_u64(&mut read_stack_bytes, base + 8)?;
                    }
                }
                1 => {
                    if reg < 16 {
                        frame.xmm[reg][0] = read_u64(&mut read_stack_bytes, base)?;
                    }
                    if is_pair && reg + 1 < 16 {
                        frame.xmm[reg + 1][0] = read_u64(&mut read_stack_bytes, base + 8)?;
                    }
                }
                2 => {
                    if reg < 16 {
                        frame.xmm[reg] = read_u128_pair(&mut read_stack_bytes, base)?;
                    }
                    if is_pair && reg + 1 < 16 {
                        frame.xmm[reg + 1] = read_u128_pair(&mut read_stack_bytes, base + 16)?;
                    }
                }
                _ => {}
            }
            if post_inc {
                frame.gpr[31] = base.wrapping_add(off);
            }
            i += 3;
        } else {
            // Unknown opcode; stop safely.
            break;
        }
    }
    Some(frame.gpr[30])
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

    #[test]
    fn inlined_concatenated_deopt_bundles_innermost_wins() {
        // Unknown #70: Outer frame has RAX=0x1111, R8=0x8888; inlined inner frame has R8=0, NZCV=0x4000_0000.
        // LLVM concatenates them outer-first; apply_sparse_deopt_with_mask must apply inner-first.
        let outer_mask: u64 = (1u64 << 0) | (1u64 << 8);
        let inner_mask: u64 = (1u64 << 8) | (1u64 << 32);
        let values = [
            ReconstructedValue::Scalar64(outer_mask),
            ReconstructedValue::Scalar64(0x1111),
            ReconstructedValue::Scalar64(0x8888),
            ReconstructedValue::Scalar64(inner_mask),
            ReconstructedValue::Scalar64(0),
            ReconstructedValue::Scalar64(0x4000_0000),
        ];
        let mut gpr = [0xDEADu64; 16];
        let mut xmm = [[0u64; 2]; 16];
        let mut flags = [0u64; 3];
        let mut written = 0u64;
        let combined = apply_sparse_deopt_with_mask(&values, &mut gpr, &mut xmm, &mut flags, &mut written).unwrap();
        assert_eq!(combined, outer_mask | inner_mask);
        assert_eq!(gpr[0], 0x1111); // from outer (not touched by inner)
        assert_eq!(gpr[8], 0);      // inner overwrites outer's stale 0x8888
        assert_eq!(flags[0], 0x4000_0000);
        assert_eq!(written, outer_mask | inner_mask);
    }

    #[test]
    fn unwind_arm64_pe_frame_handles_real_m5b_xdata_and_save_next() {
        // Real .xdata from m5b_deep_unwind_probe.exe.aot.dll 0x180002664:
        // sub sp, #224; stp x19,x20,[sp,#160]; stp x21,x22,[sp,#176]; stp x25,x26,[sp,#192]; stp x27,x30,[sp,#208]
        // Unwind codes: d7 1a, c9 98, e6, c8 14, 0e, e4
        static PE: [u8; 60] = [
            // .pdata at RVA 0 (8 bytes): begin=0x2664, xdata_rva=0x10
            0x64, 0x26, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0, 0, 0, 0, 0, 0, 0, 0,
            // .xdata at RVA 0x10: word0 = func_len/4 (76 = 0x4c) | e=0 | epilog=0 | code_words=2 (2 << 27)
            0x4c, 0x00, 0x00, 0x10,
            // 8 bytes of unwind codes:
            0xd7, 0x1a, 0xc9, 0x98, 0xe6, 0xc8, 0x14, 0x0e,
            // padding
            0xe4, 0xe3, 0xe3, 0xe3, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut stack = [0u8; 256];
        stack[160..168].copy_from_slice(&0x1919u64.to_le_bytes());
        stack[168..176].copy_from_slice(&0x2020u64.to_le_bytes());
        stack[176..184].copy_from_slice(&0x2121u64.to_le_bytes());
        stack[184..192].copy_from_slice(&0x2222u64.to_le_bytes());
        stack[192..200].copy_from_slice(&0x2525u64.to_le_bytes());
        stack[200..208].copy_from_slice(&0x2626u64.to_le_bytes());
        stack[208..216].copy_from_slice(&0x2727u64.to_le_bytes());
        stack[216..224].copy_from_slice(&0x3030u64.to_le_bytes());

        let mut frame = HostFrameSnapshot {
            gpr: [0; 32],
            xmm: [[0; 2]; 16],
            stack_limit: 0x1000,
            stack_base: 0x2000,
        };
        frame.gpr[31] = 0x1000;
        let new_pc = unwind_arm64_pe_frame(
            |rva, len| PE.get(rva as usize..rva as usize + len),
            0,
            8,
            0x2744,
            &mut frame,
            |addr, dst| {
                let off = (addr - 0x1000) as usize;
                dst.copy_from_slice(&stack[off..off + dst.len()]);
                true
            },
        )
        .unwrap();
        assert_eq!(new_pc, 0x3030);
        assert_eq!(frame.gpr[31], 0x1000 + 224);
        assert_eq!(frame.gpr[19], 0x1919);
        assert_eq!(frame.gpr[20], 0x2020);
        assert_eq!(frame.gpr[21], 0x2121);
        assert_eq!(frame.gpr[22], 0x2222);
        assert_eq!(frame.gpr[25], 0x2525);
        assert_eq!(frame.gpr[26], 0x2626);
        assert_eq!(frame.gpr[27], 0x2727);
    }

    #[test]
    fn unwind_arm64_pe_frame_decodes_save_any_reg_0xe7_q_pairs() {
        // Unknown #172: Real .xdata pattern from AIO.aot.dll:
        //   stp q6, q7, [sp, #-0xc0]!  -> 0xe7 0x66 0x8b (p=1, h=1, r=6, cr=2(Q), o=11 => 192B)
        //   stp q8, q9, [sp, #0x20]    -> 0xe7 0x48 0x82 (p=1, h=0, r=8, cr=2(Q), o=2  => +32B)
        // Reverse-prolog unwind order: 0xe7 0x48 0x82, then 0xe7 0x66 0x8b, then end (0xe4).
        static PE: [u8; 48] = [
            // .pdata at RVA 0 (8 bytes): begin=0x1000, xdata_rva=0x10
            0x00, 0x10, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0, 0, 0, 0, 0, 0, 0, 0,
            // .xdata at RVA 0x10: word0 = func_len/4 (16 = 0x10) | code_words=2 (2 << 27)
            0x10, 0x00, 0x00, 0x10,
            // 8 bytes of unwind codes:
            0xe7, 0x48, 0x82,
            0xe7, 0x66, 0x8b,
            0xe4, 0xe3,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        let mut stack = [0u8; 256];
        // q6 at [sp + 0], q7 at [sp + 16]
        stack[0..8].copy_from_slice(&0x6001u64.to_le_bytes());
        stack[8..16].copy_from_slice(&0x6002u64.to_le_bytes());
        stack[16..24].copy_from_slice(&0x7001u64.to_le_bytes());
        stack[24..32].copy_from_slice(&0x7002u64.to_le_bytes());
        // q8 at [sp + 0x20], q9 at [sp + 0x30]
        stack[0x20..0x28].copy_from_slice(&0x8001u64.to_le_bytes());
        stack[0x28..0x30].copy_from_slice(&0x8002u64.to_le_bytes());
        stack[0x30..0x38].copy_from_slice(&0x9001u64.to_le_bytes());
        stack[0x38..0x40].copy_from_slice(&0x9002u64.to_le_bytes());

        let mut frame = HostFrameSnapshot {
            gpr: [0xDEAD; 32],
            xmm: [[0; 2]; 16],
            stack_limit: 0x1000,
            stack_base: 0x2000,
        };
        frame.gpr[30] = 0xCAFE_BABE;
        frame.gpr[31] = 0x1000;
        let new_pc = unwind_arm64_pe_frame(
            |rva, len| PE.get(rva as usize..rva as usize + len),
            0,
            8,
            0x1020,
            &mut frame,
            |addr, dst| {
                let off = (addr - 0x1000) as usize;
                dst.copy_from_slice(&stack[off..off + dst.len()]);
                true
            },
        )
        .unwrap();
        assert_eq!(new_pc, 0xCAFE_BABE);
        assert_eq!(frame.gpr[31], 0x1000 + 0xc0);
        assert_eq!(frame.xmm[6], [0x6001, 0x6002]);
        assert_eq!(frame.xmm[7], [0x7001, 0x7002]);
        assert_eq!(frame.xmm[8], [0x8001, 0x8002]);
        assert_eq!(frame.xmm[9], [0x9001, 0x9002]);
        // Must NOT corrupt x8/x9!
        assert_eq!(frame.gpr[8], 0xDEAD);
        assert_eq!(frame.gpr[9], 0xDEAD);
    }
}
