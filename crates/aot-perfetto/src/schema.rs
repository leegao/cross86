//! Perfetto `.pftrace` protobuf schema encoder (`TracePacket`, `TrackDescriptor`,
//! `TrackEvent`, `DebugAnnotation`, `CounterDescriptor`).
//!
//! Field numbers strictly follow Perfetto's official `.proto` definitions so
//! emitted `.pftrace` files open directly in `ui.perfetto.dev` and `trace_processor`.

use alloc::vec::Vec;

use crate::wire;

// Official Perfetto proto field numbers
pub const TRACE_PACKET_FIELD: u32 = 1;

pub const PACKET_TIMESTAMP: u32 = 8;
pub const PACKET_TRUSTED_SEQ_ID: u32 = 10;
pub const PACKET_TRACK_EVENT: u32 = 11;
pub const PACKET_SEQUENCE_FLAGS: u32 = 13;
pub const PACKET_TRACK_DESCRIPTOR: u32 = 60;

pub const SEQ_INCREMENTAL_STATE_CLEARED: u32 = 1;

pub const TRACK_DESC_UUID: u32 = 1;
pub const TRACK_DESC_NAME: u32 = 2;
pub const TRACK_DESC_PROCESS: u32 = 3;
pub const TRACK_DESC_THREAD: u32 = 4;
pub const TRACK_DESC_PARENT_UUID: u32 = 5;
pub const TRACK_DESC_COUNTER: u32 = 8;

pub const PROCESS_DESC_PID: u32 = 1;
pub const PROCESS_DESC_NAME: u32 = 6;

pub const THREAD_DESC_PID: u32 = 1;
pub const THREAD_DESC_TID: u32 = 2;
pub const THREAD_DESC_NAME: u32 = 5;

pub const COUNTER_DESC_UNIT: u32 = 2;
pub const COUNTER_DESC_IS_INCREMENTAL: u32 = 4;
pub const COUNTER_UNIT_COUNT: i32 = 2;

pub const TRACK_EVENT_DEBUG_ANNOTATIONS: u32 = 4;
pub const TRACK_EVENT_TYPE: u32 = 9;
pub const TRACK_EVENT_TRACK_UUID: u32 = 11;
pub const TRACK_EVENT_CATEGORIES: u32 = 22;
pub const TRACK_EVENT_NAME: u32 = 23;
pub const TRACK_EVENT_COUNTER_VALUE: u32 = 30;

pub const DEBUG_ANN_INT_VALUE: u32 = 3;
pub const DEBUG_ANN_UINT_VALUE: u32 = 4;
pub const DEBUG_ANN_STRING_VALUE: u32 = 6;
pub const DEBUG_ANN_NAME: u32 = 10;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackEventType {
    SliceBegin = 1,
    SliceEnd = 2,
    Instant = 3,
    Counter = 4,
}

#[derive(Debug, Clone, Copy)]
pub enum AnnotationValue<'a> {
    Uint(u64),
    Int(i64),
    Str(&'a str),
}

#[derive(Debug, Clone, Copy)]
pub struct DebugAnnotation<'a> {
    pub name: &'a str,
    pub value: AnnotationValue<'a>,
}

/// Incremental `.pftrace` protobuf writer.
pub struct PftraceWriter {
    buf: Vec<u8>,
    seq_id: u32,
    emitted_first_packet: bool,
}

impl PftraceWriter {
    pub fn new(seq_id: u32) -> Self {
        Self {
            buf: Vec::new(),
            seq_id,
            emitted_first_packet: false,
        }
    }

    pub fn with_capacity(seq_id: u32, cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            seq_id,
            emitted_first_packet: false,
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    fn write_packet<F: FnOnce(&mut Vec<u8>)>(&mut self, f: F) {
        let first = !self.emitted_first_packet;
        self.emitted_first_packet = true;
        let seq_id = self.seq_id;
        wire::encode_message(&mut self.buf, TRACE_PACKET_FIELD, |pkt| {
            wire::encode_uint32(pkt, PACKET_TRUSTED_SEQ_ID, seq_id);
            if first {
                wire::encode_uint32(pkt, PACKET_SEQUENCE_FLAGS, SEQ_INCREMENTAL_STATE_CLEARED);
            }
            f(pkt);
        });
    }

    /// Emit a Process `TrackDescriptor`.
    pub fn emit_process_track(&mut self, uuid: u64, pid: i32, name: &str) {
        self.write_packet(|pkt| {
            wire::encode_message(pkt, PACKET_TRACK_DESCRIPTOR, |td| {
                wire::encode_uint64(td, TRACK_DESC_UUID, uuid);
                wire::encode_message(td, TRACK_DESC_PROCESS, |pd| {
                    wire::encode_int32(pd, PROCESS_DESC_PID, pid);
                    wire::encode_str(pd, PROCESS_DESC_NAME, name);
                });
            });
        });
    }

    /// Emit a Thread `TrackDescriptor` nested under `parent_uuid`.
    pub fn emit_thread_track(
        &mut self,
        uuid: u64,
        parent_uuid: u64,
        pid: i32,
        tid: i32,
        name: &str,
    ) {
        self.write_packet(|pkt| {
            wire::encode_message(pkt, PACKET_TRACK_DESCRIPTOR, |td| {
                wire::encode_uint64(td, TRACK_DESC_UUID, uuid);
                wire::encode_uint64(td, TRACK_DESC_PARENT_UUID, parent_uuid);
                wire::encode_message(td, TRACK_DESC_THREAD, |th| {
                    wire::encode_int32(th, THREAD_DESC_PID, pid);
                    wire::encode_int32(th, THREAD_DESC_TID, tid);
                    wire::encode_str(th, THREAD_DESC_NAME, name);
                });
            });
        });
    }

    /// Emit a Counter `TrackDescriptor` nested under `parent_uuid`.
    pub fn emit_counter_track(&mut self, uuid: u64, parent_uuid: u64, name: &str) {
        self.write_packet(|pkt| {
            wire::encode_message(pkt, PACKET_TRACK_DESCRIPTOR, |td| {
                wire::encode_uint64(td, TRACK_DESC_UUID, uuid);
                wire::encode_uint64(td, TRACK_DESC_PARENT_UUID, parent_uuid);
                wire::encode_str(td, TRACK_DESC_NAME, name);
                wire::encode_message(td, TRACK_DESC_COUNTER, |cd| {
                    wire::encode_int32(cd, COUNTER_DESC_UNIT, COUNTER_UNIT_COUNT);
                    wire::encode_bool(cd, COUNTER_DESC_IS_INCREMENTAL, false);
                });
            });
        });
    }

    /// Emit a `SliceBegin` or `Instant` `TrackEvent`.
    pub fn emit_slice_or_instant(
        &mut self,
        timestamp_ns: u64,
        track_uuid: u64,
        ev_type: TrackEventType,
        category: &str,
        name: &str,
        annotations: &[DebugAnnotation<'_>],
    ) {
        self.write_packet(|pkt| {
            wire::encode_uint64(pkt, PACKET_TIMESTAMP, timestamp_ns);
            wire::encode_message(pkt, PACKET_TRACK_EVENT, |te| {
                wire::encode_uint32(te, TRACK_EVENT_TYPE, ev_type as u32);
                wire::encode_uint64(te, TRACK_EVENT_TRACK_UUID, track_uuid);
                if !category.is_empty() {
                    wire::encode_str(te, TRACK_EVENT_CATEGORIES, category);
                }
                if !name.is_empty() {
                    wire::encode_str(te, TRACK_EVENT_NAME, name);
                }
                for ann in annotations {
                    wire::encode_message(te, TRACK_EVENT_DEBUG_ANNOTATIONS, |da| {
                        wire::encode_str(da, DEBUG_ANN_NAME, ann.name);
                        match ann.value {
                            AnnotationValue::Uint(v) => wire::encode_uint64(da, DEBUG_ANN_UINT_VALUE, v),
                            AnnotationValue::Int(v) => wire::encode_int64(da, DEBUG_ANN_INT_VALUE, v),
                            AnnotationValue::Str(s) => wire::encode_str(da, DEBUG_ANN_STRING_VALUE, s),
                        }
                    });
                }
            });
        });
    }

    /// Emit a `SliceEnd` `TrackEvent` (closes the innermost open slice on `track_uuid`).
    pub fn emit_slice_end(
        &mut self,
        timestamp_ns: u64,
        track_uuid: u64,
        annotations: &[DebugAnnotation<'_>],
    ) {
        self.write_packet(|pkt| {
            wire::encode_uint64(pkt, PACKET_TIMESTAMP, timestamp_ns);
            wire::encode_message(pkt, PACKET_TRACK_EVENT, |te| {
                wire::encode_uint32(te, TRACK_EVENT_TYPE, TrackEventType::SliceEnd as u32);
                wire::encode_uint64(te, TRACK_EVENT_TRACK_UUID, track_uuid);
                for ann in annotations {
                    wire::encode_message(te, TRACK_EVENT_DEBUG_ANNOTATIONS, |da| {
                        wire::encode_str(da, DEBUG_ANN_NAME, ann.name);
                        match ann.value {
                            AnnotationValue::Uint(v) => wire::encode_uint64(da, DEBUG_ANN_UINT_VALUE, v),
                            AnnotationValue::Int(v) => wire::encode_int64(da, DEBUG_ANN_INT_VALUE, v),
                            AnnotationValue::Str(s) => wire::encode_str(da, DEBUG_ANN_STRING_VALUE, s),
                        }
                    });
                }
            });
        });
    }

    /// Emit a `Counter` `TrackEvent`.
    pub fn emit_counter(&mut self, timestamp_ns: u64, counter_track_uuid: u64, value: i64) {
        self.write_packet(|pkt| {
            wire::encode_uint64(pkt, PACKET_TIMESTAMP, timestamp_ns);
            wire::encode_message(pkt, PACKET_TRACK_EVENT, |te| {
                wire::encode_uint32(te, TRACK_EVENT_TYPE, TrackEventType::Counter as u32);
                wire::encode_uint64(te, TRACK_EVENT_TRACK_UUID, counter_track_uuid);
                wire::encode_int64(te, TRACK_EVENT_COUNTER_VALUE, value);
            });
        });
    }
}
