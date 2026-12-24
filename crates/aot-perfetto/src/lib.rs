//! Zero-dependency Perfetto `.pftrace` tracing library for cross86 AOT-LLVM v2.
//!
//! Shared across:
//! - `frontend-arm64ec` (`#![no_std]` + `alloc`): runtime mechanism & v2 function tracing
//! - `aot-llvm` (`cross86_aot`): compile-pipeline Perfetto trace emission
//! - `cross86_trace_analyze`: offline `.pftrace` validation & bottleneck breakdown

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod analyze;
pub mod ring;
pub mod schema;
pub mod wire;

pub use analyze::{SpanStats, TraceSummary, analyze_pftrace};
pub use ring::{CounterId, RecordKind, TraceBuffer, TraceCategory, TraceRecord};
pub use schema::{AnnotationValue, DebugAnnotation, PftraceWriter, TrackEventType};
pub use wire::WireError;

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn roundtrip_nested_slices_and_counters() {
        let mut buf = TraceBuffer::with_capacity(128);
        buf.register_name(0x1004d0, "LOREM_genWord".to_string());
        // Simulate 100 MHz ARM64 generic timer (10 ns per tick).
        let freq = 100_000_000u64;
        buf.push(TraceRecord::new(
            1000,
            42,
            RecordKind::SliceBegin,
            TraceCategory::AotEntry,
            0x1000,
            0,
            0,
        ));
        buf.push(TraceRecord::new(
            1100,
            42,
            RecordKind::SliceBegin,
            TraceCategory::ExtCallBridge,
            0x1004d0,
            0x1401004d0,
            0,
        ));
        buf.push(TraceRecord::new(
            1150,
            42,
            RecordKind::SliceBegin,
            TraceCategory::ExtCallJitFallback,
            0x1004d0,
            0x1401004d0,
            0,
        ));
        buf.push(TraceRecord::new(
            1450,
            42,
            RecordKind::SliceEnd,
            TraceCategory::ExtCallJitFallback,
            0x1004d0,
            1,
            0,
        ));
        buf.push(TraceRecord::new(
            1500,
            42,
            RecordKind::SliceEnd,
            TraceCategory::ExtCallBridge,
            0x1004d0,
            0,
            0,
        ));
        buf.push(TraceRecord::new(
            1600,
            42,
            RecordKind::Instant,
            TraceCategory::HotDeoptDemote,
            0x7210,
            0x140007210,
            16,
        ));
        buf.push(TraceRecord::new(
            1650,
            42,
            RecordKind::Counter,
            TraceCategory::RuntimeCounter,
            CounterId::AotExtCalls as u32,
            1234,
            0,
        ));
        buf.push(TraceRecord::new(
            2000,
            42,
            RecordKind::SliceEnd,
            TraceCategory::AotEntry,
            0x1000,
            0,
            0,
        ));

        let pftrace = buf.serialize_pftrace(freq, "zstd.exe", 777);
        assert!(!pftrace.is_empty());

        let summary = analyze_pftrace(&pftrace).expect("valid pftrace");
        assert_eq!(summary.event_count, 8);
        assert_eq!(summary.total_span_ns, 10_000); // (2000 - 1000) * 10 ns

        let aot = summary.by_category.get("aot.entry").expect("aot.entry");
        assert_eq!(aot.calls, 1);
        assert_eq!(aot.inclusive_ns, 10_000);
        assert_eq!(aot.self_ns, 6_000); // 10_000 - 4_000 (ExtCallBridge)

        let ext = summary.by_category.get("aot.ext_call").expect("aot.ext_call");
        assert_eq!(ext.calls, 1);
        assert_eq!(ext.inclusive_ns, 4_000);
        assert_eq!(ext.self_ns, 1_000); // 4_000 - 3_000 (JitFallback)

        let jit = summary
            .by_category
            .get("aot.ext_call.jit_fallback")
            .expect("jit_fallback");
        assert_eq!(jit.calls, 1);
        assert_eq!(jit.inclusive_ns, 3_000);
        assert_eq!(jit.self_ns, 3_000);

        assert_eq!(
            summary.counter_max.get("aot_ext_calls").copied(),
            Some(1234)
        );
        assert_eq!(
            summary.instant_counts.get("aot.deopt.demote@0x7210").copied(),
            Some(1)
        );
    }

    #[test]
    fn ring_overflow_emits_diagnostic_instant() {
        let mut buf = TraceBuffer::with_capacity(64);
        for i in 0..80u64 {
            buf.push(TraceRecord::new(
                i * 10,
                1,
                RecordKind::Instant,
                TraceCategory::ExtCallTailChain,
                0x2000,
                0x140003000,
                i,
            ));
        }
        assert_eq!(buf.len(), 64);
        assert_eq!(buf.dropped(), 16);
        let bytes = buf.serialize_pftrace(1_000_000_000, "test", 1);
        let summary = analyze_pftrace(&bytes).expect("valid pftrace");
        assert_eq!(
            summary.instant_counts.get("ring_buffer_overflow").copied(),
            Some(1)
        );
    }
}
