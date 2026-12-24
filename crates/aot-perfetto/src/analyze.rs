//! Offline `.pftrace` protobuf decoder and bottleneck analyzer (`#![no_std]` + `alloc`).
//!
//! Parses Perfetto `TracePacket` streams back into structured slices and counters,
//! computing inclusive time, self time, call counts, max latency, and runtime
//! translation-overhead breakdown per category and per RVA.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::schema::{
    DEBUG_ANN_INT_VALUE, DEBUG_ANN_NAME, DEBUG_ANN_STRING_VALUE, DEBUG_ANN_UINT_VALUE,
    PACKET_TIMESTAMP, PACKET_TRACK_DESCRIPTOR, PACKET_TRACK_EVENT, TRACE_PACKET_FIELD,
    TRACK_DESC_NAME, TRACK_DESC_UUID, TRACK_EVENT_CATEGORIES, TRACK_EVENT_COUNTER_VALUE,
    TRACK_EVENT_DEBUG_ANNOTATIONS, TRACK_EVENT_NAME, TRACK_EVENT_TRACK_UUID, TRACK_EVENT_TYPE,
    TrackEventType,
};
use crate::wire::{FieldValue, WireError, WireReader};

#[derive(Debug, Clone)]
pub struct DecodedEvent {
    pub timestamp_ns: u64,
    pub track_uuid: u64,
    pub ev_type: u32,
    pub category: String,
    pub name: String,
    pub counter_value: Option<i64>,
    pub rva: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct SpanStats {
    pub calls: u64,
    pub inclusive_ns: u64,
    pub self_ns: u64,
    pub max_ns: u64,
}

#[derive(Debug, Clone, Default)]
pub struct TraceSummary {
    pub packet_count: u64,
    pub event_count: u64,
    pub total_span_ns: u64,
    pub by_category: BTreeMap<String, SpanStats>,
    pub by_name: BTreeMap<String, SpanStats>,
    pub instant_counts: BTreeMap<String, u64>,
    pub counter_max: BTreeMap<String, i64>,
}

struct OpenSlice {
    start_ns: u64,
    child_ns: u64,
    category: String,
    name: String,
}

/// Decode a `.pftrace` binary buffer and aggregate per-category and per-function
/// inclusive/self time statistics.
pub fn analyze_pftrace(bytes: &[u8]) -> Result<TraceSummary, WireError> {
    let mut reader = WireReader::new(bytes);
    let mut summary = TraceSummary::default();
    let mut track_names: BTreeMap<u64, String> = BTreeMap::new();
    let mut stacks: BTreeMap<u64, Vec<OpenSlice>> = BTreeMap::new();
    let mut min_ts = u64::MAX;
    let mut max_ts = 0u64;

    while let Some((field, val)) = reader.next_field()? {
        if field != TRACE_PACKET_FIELD {
            continue;
        }
        let FieldValue::Bytes(pkt_bytes) = val else {
            continue;
        };
        summary.packet_count += 1;

        let mut pkt = WireReader::new(pkt_bytes);
        let mut ts = 0u64;
        let mut ev_bytes: Option<&[u8]> = None;
        let mut td_bytes: Option<&[u8]> = None;

        while let Some((pf, pv)) = pkt.next_field()? {
            match (pf, pv) {
                (PACKET_TIMESTAMP, FieldValue::Varint(v)) => ts = v,
                (PACKET_TRACK_EVENT, FieldValue::Bytes(b)) => ev_bytes = Some(b),
                (PACKET_TRACK_DESCRIPTOR, FieldValue::Bytes(b)) => td_bytes = Some(b),
                _ => {}
            }
        }

        if let Some(td_b) = td_bytes {
            let mut td = WireReader::new(td_b);
            let mut uuid = 0u64;
            let mut name = String::new();
            while let Some((tf, tv)) = td.next_field()? {
                match (tf, tv) {
                    (TRACK_DESC_UUID, FieldValue::Varint(v)) => uuid = v,
                    (TRACK_DESC_NAME, FieldValue::Bytes(b)) => {
                        if let Ok(s) = core::str::from_utf8(b) {
                            name = s.to_string();
                        }
                    }
                    _ => {}
                }
            }
            if uuid != 0 && !name.is_empty() {
                track_names.insert(uuid, name);
            }
        }

        if let Some(ev_b) = ev_bytes {
            summary.event_count += 1;
            if ts < min_ts {
                min_ts = ts;
            }
            if ts > max_ts {
                max_ts = ts;
            }

            let mut ev = WireReader::new(ev_b);
            let mut ev_type = 0u32;
            let mut track_uuid = 0u64;
            let mut category = String::new();
            let mut name = String::new();
            let mut counter_val: Option<i64> = None;

            while let Some((ef, eval)) = ev.next_field()? {
                match (ef, eval) {
                    (TRACK_EVENT_TYPE, FieldValue::Varint(v)) => ev_type = v as u32,
                    (TRACK_EVENT_TRACK_UUID, FieldValue::Varint(v)) => track_uuid = v,
                    (TRACK_EVENT_CATEGORIES, FieldValue::Bytes(b)) => {
                        if let Ok(s) = core::str::from_utf8(b) {
                            category = s.to_string();
                        }
                    }
                    (TRACK_EVENT_NAME, FieldValue::Bytes(b)) => {
                        if let Ok(s) = core::str::from_utf8(b) {
                            name = s.to_string();
                        }
                    }
                    (TRACK_EVENT_COUNTER_VALUE, FieldValue::Varint(v)) => {
                        counter_val = Some(v as i64);
                    }
                    (TRACK_EVENT_DEBUG_ANNOTATIONS, FieldValue::Bytes(ab)) => {
                        // Validate nested DebugAnnotation wire integrity.
                        let mut ar = WireReader::new(ab);
                        while let Some((af, av)) = ar.next_field()? {
                            if af == DEBUG_ANN_NAME || af == DEBUG_ANN_STRING_VALUE {
                                if let FieldValue::Bytes(sb) = av {
                                    let _ = core::str::from_utf8(sb)
                                        .map_err(|_| WireError::InvalidUtf8)?;
                                }
                            } else if af == DEBUG_ANN_INT_VALUE || af == DEBUG_ANN_UINT_VALUE {
                                let _ = av;
                            }
                        }
                    }
                    _ => {}
                }
            }

            if ev_type == TrackEventType::SliceBegin as u32 {
                stacks.entry(track_uuid).or_default().push(OpenSlice {
                    start_ns: ts,
                    child_ns: 0,
                    category,
                    name,
                });
            } else if ev_type == TrackEventType::SliceEnd as u32 {
                if let Some(stack) = stacks.get_mut(&track_uuid) {
                    if let Some(open) = stack.pop() {
                        let dur = ts.saturating_sub(open.start_ns);
                        let self_dur = dur.saturating_sub(open.child_ns);
                        if let Some(parent) = stack.last_mut() {
                            parent.child_ns = parent.child_ns.saturating_add(dur);
                        }
                        let cat_e = summary.by_category.entry(open.category).or_default();
                        cat_e.calls += 1;
                        cat_e.inclusive_ns = cat_e.inclusive_ns.saturating_add(dur);
                        cat_e.self_ns = cat_e.self_ns.saturating_add(self_dur);
                        if dur > cat_e.max_ns {
                            cat_e.max_ns = dur;
                        }

                        let name_e = summary.by_name.entry(open.name).or_default();
                        name_e.calls += 1;
                        name_e.inclusive_ns = name_e.inclusive_ns.saturating_add(dur);
                        name_e.self_ns = name_e.self_ns.saturating_add(self_dur);
                        if dur > name_e.max_ns {
                            name_e.max_ns = dur;
                        }
                    }
                }
            } else if ev_type == TrackEventType::Instant as u32 {
                *summary.instant_counts.entry(name).or_insert(0) += 1;
            } else if ev_type == TrackEventType::Counter as u32 {
                if let Some(cv) = counter_val {
                    let cname = track_names
                        .get(&track_uuid)
                        .cloned()
                        .unwrap_or_else(|| "counter".to_string());
                    let entry = summary.counter_max.entry(cname).or_insert(i64::MIN);
                    if cv > *entry {
                        *entry = cv;
                    }
                }
            }
        }
    }

    if max_ts >= min_ts {
        summary.total_span_ns = max_ts - min_ts;
    }
    Ok(summary)
}
