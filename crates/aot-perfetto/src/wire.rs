//! Minimal zero-dependency Protobuf wire encoder and decoder (`#![no_std]` + `alloc`).
//!
//! Supports the subset of Protobuf wire types required by Perfetto `.pftrace`
//! (`Varint`, `Fixed64`, `LengthDelimited`) without `unwrap()` or `expect()`.

use alloc::vec::Vec;

pub const WIRE_VARINT: u32 = 0;
pub const WIRE_FIXED64: u32 = 1;
pub const WIRE_LEN: u32 = 2;
pub const WIRE_FIXED32: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    Truncated,
    VarintOverflow,
    UnknownWireType(u32),
    InvalidUtf8,
}

/// Append a base-128 varint to `out`.
#[inline]
pub fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Append a protobuf field tag `(field_number << 3) | wire_type`.
#[inline]
pub fn encode_tag(out: &mut Vec<u8>, field_number: u32, wire_type: u32) {
    encode_varint(out, ((field_number as u64) << 3) | (wire_type as u64));
}

#[inline]
pub fn encode_uint64(out: &mut Vec<u8>, field_number: u32, value: u64) {
    encode_tag(out, field_number, WIRE_VARINT);
    encode_varint(out, value);
}

#[inline]
pub fn encode_int64(out: &mut Vec<u8>, field_number: u32, value: i64) {
    encode_tag(out, field_number, WIRE_VARINT);
    encode_varint(out, value as u64);
}

#[inline]
pub fn encode_uint32(out: &mut Vec<u8>, field_number: u32, value: u32) {
    encode_tag(out, field_number, WIRE_VARINT);
    encode_varint(out, value as u64);
}

#[inline]
pub fn encode_int32(out: &mut Vec<u8>, field_number: u32, value: i32) {
    encode_tag(out, field_number, WIRE_VARINT);
    encode_varint(out, value as i64 as u64);
}

#[inline]
pub fn encode_bool(out: &mut Vec<u8>, field_number: u32, value: bool) {
    encode_tag(out, field_number, WIRE_VARINT);
    out.push(u8::from(value));
}

#[inline]
pub fn encode_bytes(out: &mut Vec<u8>, field_number: u32, bytes: &[u8]) {
    encode_tag(out, field_number, WIRE_LEN);
    encode_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

#[inline]
pub fn encode_str(out: &mut Vec<u8>, field_number: u32, s: &str) {
    encode_bytes(out, field_number, s.as_bytes());
}

/// Encode a nested message by writing into a temporary scratch buffer and
/// prefixing with tag + varint length.
#[inline]
pub fn encode_message<F: FnOnce(&mut Vec<u8>)>(out: &mut Vec<u8>, field_number: u32, f: F) {
    let mut sub = Vec::new();
    f(&mut sub);
    encode_bytes(out, field_number, &sub);
}

/// Streaming cursor over a protobuf wire buffer.
pub struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum FieldValue<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> WireReader<'a> {
    #[inline]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub fn read_varint(&mut self) -> Result<u64, WireError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            if shift >= 64 {
                return Err(WireError::VarintOverflow);
            }
            result |= ((b & 0x7f) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(WireError::Truncated)
    }

    pub fn next_field(&mut self) -> Result<Option<(u32, FieldValue<'a>)>, WireError> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let tag = self.read_varint()?;
        let field_number = (tag >> 3) as u32;
        let wire_type = (tag & 7) as u32;
        let val = match wire_type {
            WIRE_VARINT => FieldValue::Varint(self.read_varint()?),
            WIRE_FIXED64 => {
                if self.buf.len().saturating_sub(self.pos) < 8 {
                    return Err(WireError::Truncated);
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
                self.pos += 8;
                FieldValue::Fixed64(u64::from_le_bytes(arr))
            }
            WIRE_LEN => {
                let len = self.read_varint()? as usize;
                if self.buf.len().saturating_sub(self.pos) < len {
                    return Err(WireError::Truncated);
                }
                let slice = &self.buf[self.pos..self.pos + len];
                self.pos += len;
                FieldValue::Bytes(slice)
            }
            WIRE_FIXED32 => {
                if self.buf.len().saturating_sub(self.pos) < 4 {
                    return Err(WireError::Truncated);
                }
                let mut arr = [0u8; 4];
                arr.copy_from_slice(&self.buf[self.pos..self.pos + 4]);
                self.pos += 4;
                FieldValue::Fixed32(u32::from_le_bytes(arr))
            }
            other => return Err(WireError::UnknownWireType(other)),
        };
        Ok(Some((field_number, val)))
    }
}
