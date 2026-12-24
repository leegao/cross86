//! Offline Perfetto `.pftrace` bottleneck analyzer for cross86 AOT-LLVM v2.
//!
//! Usage:
//!   cross86_trace_analyze <trace.pftrace> [--top N]

use std::env;
use std::fs;
use std::process;

use aot_perfetto::analyze_pftrace;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" {
        eprintln!("Usage: cross86_trace_analyze <trace.pftrace> [--top N]");
        process::exit(1);
    }

    let path = &args[1];
    let mut top_n: usize = 25;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--top" {
            if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                top_n = v;
                i += 2;
                continue;
            }
        }
        i += 1;
    }

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed to read {path}: {e}");
            process::exit(1);
        }
    };

    let summary = match analyze_pftrace(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to decode Perfetto protobuf {path}: {e:?}");
            process::exit(1);
        }
    };

    println!("=== cross86 Perfetto Trace Analysis: {path} ===");
    println!(
        "Packets: {} | TrackEvents: {} | Trace Span: {:.3} ms",
        summary.packet_count,
        summary.event_count,
        summary.total_span_ns as f64 / 1e6
    );

    println!("\n--- By Category (sorted by self time) ---");
    println!(
        "{:<28} {:>10} {:>12} {:>12} {:>10}",
        "Category", "Calls", "Self (ms)", "Incl (ms)", "Max (us)"
    );
    let mut cats: Vec<_> = summary.by_category.iter().collect();
    cats.sort_by(|a, b| b.1.self_ns.cmp(&a.1.self_ns));
    for (cat, st) in cats {
        println!(
            "{:<28} {:>10} {:>12.3} {:>12.3} {:>10.2}",
            cat,
            st.calls,
            st.self_ns as f64 / 1e6,
            st.inclusive_ns as f64 / 1e6,
            st.max_ns as f64 / 1e3
        );
    }

    println!("\n--- Top {top_n} Hotspots (sorted by self time) ---");
    println!(
        "{:<40} {:>10} {:>12} {:>12} {:>10}",
        "Name / RVA", "Calls", "Self (ms)", "Incl (ms)", "Max (us)"
    );
    let mut names: Vec<_> = summary.by_name.iter().collect();
    names.sort_by(|a, b| b.1.self_ns.cmp(&a.1.self_ns));
    for (name, st) in names.into_iter().take(top_n) {
        println!(
            "{:<40} {:>10} {:>12.3} {:>12.3} {:>10.2}",
            name,
            st.calls,
            st.self_ns as f64 / 1e6,
            st.inclusive_ns as f64 / 1e6,
            st.max_ns as f64 / 1e3
        );
    }

    if !summary.instant_counts.is_empty() {
        println!("\n--- Instant Events ---");
        let mut insts: Vec<_> = summary.instant_counts.iter().collect();
        insts.sort_by(|a, b| b.1.cmp(a.1));
        for (name, cnt) in insts.into_iter().take(top_n) {
            println!("  {name:<40} {cnt}");
        }
    }

    if !summary.counter_max.is_empty() {
        println!("\n--- Counters (max observed) ---");
        for (name, val) in &summary.counter_max {
            println!("  {name:<28} {val}");
        }
    }
}
