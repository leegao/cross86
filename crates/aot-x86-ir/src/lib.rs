//! `aot-x86-ir`: Clean-slate, zero-LLVM x86-64 SSA intermediate representation
//! for `cross86 AOT-LLVM v2` (Pillar 4).
//!
//! Design goals:
//! - Preserves x86-64 CISC addressing (`AddrExpr`) and memory provenance
//!   (`MemProvenance`) for sound 5-layer TSO relaxation.
//! - Symbolic lazy flags (`FlagTokenId` + `EvalCond` / `EvalFlag`) that lower
//!   directly to LLVM `icmp` across basic-block boundaries when dead flags are
//!   eliminated.
//! - Pruned SSA with mandatory structural verification (`verify::verify_function`).
//! - Zero LLVM or `aarch64-ir` dependencies.

pub mod ir;
pub mod jump_table;
pub mod lift;
pub mod passes;
pub mod verify;
pub mod x87;

pub use ir::*;
pub use verify::{VerifyError, verify_function};
