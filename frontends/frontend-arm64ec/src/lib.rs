#![no_std]
#![allow(missing_docs)]

//! ARM64EC binary-translation module for Wine.

extern crate alloc;

mod abi;
mod aot_loader;
mod aot_trace;
#[cfg(not(test))]
mod allocator;
mod cache_service;
mod call_checker;
mod callret;
mod context_bridge;
mod cpu;
mod deferred_invalidation;
mod eflags_sideband;
mod exception;
mod exception_resume;
mod exports;
mod failure;
mod hang_watchdog;
mod image_identity;
mod memory;
mod memory_events;
mod ntdll;
mod perf_map;
mod process;
mod sha256;
mod syscall_fastpath;
mod thread;
mod volatile_metadata;
mod xstate;

pub use exports::*;
pub mod deopt_unwinder;
