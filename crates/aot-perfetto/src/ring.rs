//! Fixed-capacity, low-overhead trace event ring buffer for cross86 AOT-LLVM v2
//! runtime and compiler profiling (`#![no_std]` + `alloc`).
//!
//! Design invariants:
//! - Each `TraceRecord` is compact (32 bytes) and `Copy`, storing raw monotonic
//!   counter ticks (`cntvct_el0` on AArch64 or `Instant` nanos on host) so the
//!   hot path performs zero division, zero formatting, and zero heap allocation.
//! - Tick-to-nanosecond conversion and `.pftrace` protobuf serialization happen
//!   strictly off the hot path during `flush_to_pftrace`.
//! - Ring overflow is explicitly tracked in `dropped` and emitted as an instant
//!   diagnostic event in the trace so analysts never mistake a truncated trace
//!   for a complete one.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::schema::{AnnotationValue, DebugAnnotation, PftraceWriter, TrackEventType};

/// Logical category of a cross86 AOT-LLVM v2 trace event.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TraceCategory {
    /// Top-level JIT -> AOT entry (`try_execute_aot`).
    AotEntry = 0,
    /// Slow-path `@__c86_ext_call` -> `#cross86_aot_ext_call_bridge`.
    ExtCallBridge = 1,
    /// AOT fast-path hop inside `cross86_aot_ext_call_bridge`.
    ExtCallAotHop = 2,
    /// Tail-call chain hop inside `cross86_aot_ext_call_bridge`.
    ExtCallTailChain = 3,
    /// Synchronous JIT fallback (`run_jit_call_until`) from `ext_call_bridge`.
    ExtCallJitFallback = 4,
    /// Direct ARM64EC Win32 DLL thunk (`call_arm64ec_direct_from_context`).
    Arm64ecThunk = 5,
    /// Deopt stack unwind & state reconstruction (`cross86_deopt_unwind_and_reconstruct`).
    DeoptUnwind = 6,
    /// Hot-deopt demotion (entry demoted to JIT after 16 deopts).
    HotDeoptDemote = 7,
    /// TSO single-thread -> multi-thread transition.
    TsoTransition = 8,
    /// Compiler-instrumented v2 function enter/exit (`--v2-perfetto-trace`).
    V2FnTrace = 9,
    /// Compiler pipeline phase (`--perfetto-compile-trace`).
    CompilePhase = 10,
    /// Runtime counter sample (`aot_hits`, `aot_ext_calls`, `aot_deopts`, etc.).
    RuntimeCounter = 11,
}

impl TraceCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AotEntry => "aot.entry",
            Self::ExtCallBridge => "aot.ext_call",
            Self::ExtCallAotHop => "aot.ext_call.aot_hop",
            Self::ExtCallTailChain => "aot.ext_call.tail_chain",
            Self::ExtCallJitFallback => "aot.ext_call.jit_fallback",
            Self::Arm64ecThunk => "aot.arm64ec_thunk",
            Self::DeoptUnwind => "aot.deopt",
            Self::HotDeoptDemote => "aot.deopt.demote",
            Self::TsoTransition => "aot.tso",
            Self::V2FnTrace => "aot.v2_fn",
            Self::CompilePhase => "aot.compile",
            Self::RuntimeCounter => "aot.counter",
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::AotEntry,
            1 => Self::ExtCallBridge,
            2 => Self::ExtCallAotHop,
            3 => Self::ExtCallTailChain,
            4 => Self::ExtCallJitFallback,
            5 => Self::Arm64ecThunk,
            6 => Self::DeoptUnwind,
            7 => Self::HotDeoptDemote,
            8 => Self::TsoTransition,
            9 => Self::V2FnTrace,
            10 => Self::CompilePhase,
            _ => Self::RuntimeCounter,
        }
    }
}

/// Runtime counter identifiers used with `TraceCategory::RuntimeCounter`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterId {
    AotHits = 1,
    AotExtCalls = 2,
    AotDeopts = 3,
    AotJitFallbacks = 4,
    AotDemotedEntries = 5,
    AotIcPopulates = 6,
}

impl CounterId {
    pub const fn name(self) -> &'static str {
        match self {
            Self::AotHits => "aot_hits",
            Self::AotExtCalls => "aot_ext_calls",
            Self::AotDeopts => "aot_deopts",
            Self::AotJitFallbacks => "aot_jit_fallbacks",
            Self::AotDemotedEntries => "aot_demoted_entries",
            Self::AotIcPopulates => "aot_ic_populates",
        }
    }

    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::AotHits),
            2 => Some(Self::AotExtCalls),
            3 => Some(Self::AotDeopts),
            4 => Some(Self::AotJitFallbacks),
            5 => Some(Self::AotDemotedEntries),
            6 => Some(Self::AotIcPopulates),
            _ => None,
        }
    }
}

/// Kind of event stored in a `TraceRecord`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    SliceBegin = 1,
    SliceEnd = 2,
    Instant = 3,
    Counter = 4,
}

/// Compact 32-byte trace record stored in the ring buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TraceRecord {
    /// Raw monotonic counter ticks (converted to ns during flush).
    pub ticks: u64,
    /// Auxiliary payload 0 (e.g. target_rip, counter value, shard_id).
    pub arg0: u64,
    /// Auxiliary payload 1 (e.g. written_mask, frames_unwound, ok flag).
    pub arg1: u64,
    /// Guest RVA (or CounterId / phase ID for compiler traces).
    pub rva: u32,
    /// OS thread ID (or worker index).
    pub tid: u32,
    /// `RecordKind` packed into low nibble, `TraceCategory` in next byte.
    pub kind: u8,
    pub category: u8,
    pub _pad: u16,
}

impl TraceRecord {
    #[inline]
    pub const fn new(
        ticks: u64,
        tid: u32,
        kind: RecordKind,
        category: TraceCategory,
        rva: u32,
        arg0: u64,
        arg1: u64,
    ) -> Self {
        Self {
            ticks,
            arg0,
            arg1,
            rva,
            tid,
            kind: kind as u8,
            category: category as u8,
            _pad: 0,
        }
    }
}

/// Ring buffer overflow policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RingMode {
    /// Keep the first `capacity` events and drop newer events once full.
    /// Ideal for startup and early-frame call-stack capture.
    #[default]
    DropNewest,
    /// Circular ring: overwrite the oldest event once full, preserving the most
    /// recent `capacity` events in chronological order (ideal for steady-state
    /// profiling when startup work would otherwise saturate the buffer).
    Overwrite,
}

impl RingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DropNewest => "drop",
            Self::Overwrite => "overwrite",
        }
    }
}

/// Fixed-capacity trace event buffer.
///
/// Supports both `RingMode::DropNewest` (default for `with_capacity`) and
/// `RingMode::Overwrite` (circular ring for steady-state capture), tracking
/// `dropped` explicitly in both modes.
#[derive(Clone)]
pub struct TraceBuffer {
    records: Vec<TraceRecord>,
    capacity: usize,
    mode: RingMode,
    write_idx: usize,
    wrapped: bool,
    dropped: u64,
    base_ticks: u64,
    custom_names: BTreeMap<u32, String>,
}

impl TraceBuffer {
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_mode(capacity, RingMode::DropNewest)
    }

    pub fn with_mode(capacity: usize, mode: RingMode) -> Self {
        let cap = capacity.max(64);
        Self {
            records: Vec::with_capacity(cap),
            capacity: cap,
            mode,
            write_idx: 0,
            wrapped: false,
            dropped: 0,
            base_ticks: 0,
            custom_names: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn mode(&self) -> RingMode {
        self.mode
    }

    pub fn register_name(&mut self, id: u32, name: String) {
        self.custom_names.insert(id, name);
    }

    #[inline]
    pub fn push(&mut self, rec: TraceRecord) {
        if self.records.is_empty() {
            self.base_ticks = rec.ticks;
        }
        if self.records.len() < self.capacity {
            self.records.push(rec);
            self.write_idx = self.records.len() % self.capacity;
        } else {
            self.dropped = self.dropped.saturating_add(1);
            if self.mode == RingMode::Overwrite {
                self.records[self.write_idx] = rec;
                self.write_idx = (self.write_idx + 1) % self.capacity;
                self.wrapped = true;
            }
        }
    }

    /// Iterate over buffered records in strict chronological order (oldest to newest).
    pub fn iter_chronological(&self) -> impl Iterator<Item = &TraceRecord> {
        let (first, second): (&[TraceRecord], &[TraceRecord]) = if self.wrapped {
            (&self.records[self.write_idx..], &self.records[..self.write_idx])
        } else {
            (&self.records[..], &[])
        };
        first.iter().chain(second.iter())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    pub fn clear(&mut self) {
        self.records.clear();
        self.write_idx = 0;
        self.wrapped = false;
        self.dropped = 0;
        self.base_ticks = 0;
    }

    /// Convert raw counter ticks relative to `base_ticks` into nanoseconds using
    /// 128-bit arithmetic to avoid overflow at multi-hour uptimes.
    #[inline]
    fn ticks_to_ns(delta_ticks: u64, freq_hz: u64) -> u64 {
        if freq_hz == 0 || freq_hz == 1_000_000_000 {
            return delta_ticks;
        }
        ((delta_ticks as u128 * 1_000_000_000u128) / (freq_hz as u128)) as u64
    }

    /// Serialize all buffered records into a valid Perfetto `.pftrace` byte buffer.
    pub fn serialize_pftrace(&self, freq_hz: u64, process_name: &str, pid: u32) -> Vec<u8> {
        let process_uuid: u64 = 0xC860_0000_0000_0001u64 ^ (pid as u64);
        let mut writer = PftraceWriter::with_capacity(1, self.records.len() * 48 + 1024);
        writer.emit_process_track(process_uuid, pid as i32, process_name);

        // Emit unique thread tracks and counter tracks up front.
        let mut thread_uuids: BTreeMap<u32, u64> = BTreeMap::new();
        let mut counter_uuids: BTreeMap<u32, u64> = BTreeMap::new();

        for rec in self.iter_chronological() {
            if rec.kind == RecordKind::Counter as u8 {
                if !counter_uuids.contains_key(&rec.rva) {
                    let cuuid = 0xC860_C000_0000_0000u64 | (rec.rva as u64);
                    counter_uuids.insert(rec.rva, cuuid);
                    let cname = CounterId::from_u32(rec.rva)
                        .map(CounterId::name)
                        .unwrap_or("aot_counter");
                    writer.emit_counter_track(cuuid, process_uuid, cname);
                }
            } else if !thread_uuids.contains_key(&rec.tid) {
                let tuuid = 0xC860_7000_0000_0000u64 | (rec.tid as u64);
                thread_uuids.insert(rec.tid, tuuid);
                let tname = format!("tid-{}", rec.tid);
                writer.emit_thread_track(tuuid, process_uuid, pid as i32, rec.tid as i32, &tname);
            }
        }

        let effective_base = self
            .iter_chronological()
            .next()
            .map(|r| r.ticks)
            .unwrap_or(self.base_ticks);
        let mut name_buf = String::with_capacity(64);
        for rec in self.iter_chronological() {
            let delta = rec.ticks.saturating_sub(effective_base);
            let ts_ns = Self::ticks_to_ns(delta, freq_hz);
            let cat = TraceCategory::from_u8(rec.category);

            if rec.kind == RecordKind::Counter as u8 {
                if let Some(&cuuid) = counter_uuids.get(&rec.rva) {
                    writer.emit_counter(ts_ns, cuuid, rec.arg0 as i64);
                }
                continue;
            }

            let Some(&tuuid) = thread_uuids.get(&rec.tid) else {
                continue;
            };

            if rec.kind == RecordKind::SliceEnd as u8 {
                if rec.arg0 != 0 || rec.arg1 != 0 {
                    let anns = [
                        DebugAnnotation {
                            name: "arg0",
                            value: AnnotationValue::Uint(rec.arg0),
                        },
                        DebugAnnotation {
                            name: "arg1",
                            value: AnnotationValue::Uint(rec.arg1),
                        },
                    ];
                    writer.emit_slice_end(ts_ns, tuuid, &anns);
                } else {
                    writer.emit_slice_end(ts_ns, tuuid, &[]);
                }
                continue;
            }

            let ev_type = if rec.kind == RecordKind::SliceBegin as u8 {
                TrackEventType::SliceBegin
            } else {
                TrackEventType::Instant
            };

            name_buf.clear();
            if let Some(custom) = self.custom_names.get(&rec.rva) {
                name_buf.push_str(custom);
            } else {
                let _ = write!(&mut name_buf, "{}@0x{:x}", cat.as_str(), rec.rva);
            }

            let mut anns_arr: [DebugAnnotation<'_>; 3] = [
                DebugAnnotation {
                    name: "rva",
                    value: AnnotationValue::Uint(rec.rva as u64),
                },
                DebugAnnotation {
                    name: "arg0",
                    value: AnnotationValue::Uint(rec.arg0),
                },
                DebugAnnotation {
                    name: "arg1",
                    value: AnnotationValue::Uint(rec.arg1),
                },
            ];
            let ann_len = match (rec.arg0 != 0, rec.arg1 != 0) {
                (false, false) => 1,
                (true, false) => 2,
                _ => 3,
            };
            // Provide semantic annotation names for key categories.
            match cat {
                TraceCategory::DeoptUnwind => {
                    anns_arr[0].name = "entry_rva";
                    anns_arr[1].name = "target_rip";
                    anns_arr[2].name = "frames_unwound";
                }
                TraceCategory::ExtCallTailChain => {
                    anns_arr[0].name = "from_rva";
                    anns_arr[1].name = "to_rip";
                    anns_arr[2].name = "hop";
                }
                TraceCategory::ExtCallJitFallback => {
                    anns_arr[0].name = "target_rva";
                    anns_arr[1].name = "resume_rip";
                    anns_arr[2].name = "ok";
                }
                _ => {}
            }

            writer.emit_slice_or_instant(
                ts_ns,
                tuuid,
                ev_type,
                cat.as_str(),
                &name_buf,
                &anns_arr[..ann_len],
            );
        }

        if self.dropped > 0 {
            if let Some(&first_tuuid) = thread_uuids.values().next() {
                let last_ts = self
                    .iter_chronological()
                    .last()
                    .map(|r| Self::ticks_to_ns(r.ticks.saturating_sub(effective_base), freq_hz))
                    .unwrap_or(0);
                let anns = [
                    DebugAnnotation {
                        name: "dropped_events",
                        value: AnnotationValue::Uint(self.dropped),
                    },
                    DebugAnnotation {
                        name: "ring_mode",
                        value: AnnotationValue::Str(self.mode.as_str()),
                    },
                ];
                writer.emit_slice_or_instant(
                    last_ts,
                    first_tuuid,
                    TrackEventType::Instant,
                    "aot.trace_meta",
                    "ring_buffer_overflow",
                    &anns,
                );
            }
        }

        writer.into_bytes()
    }
}
