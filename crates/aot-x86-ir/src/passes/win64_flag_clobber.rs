//! Win64 ABI volatile EFLAGS clobber pass (`win64_flag_clobber.rs`).
//!
//! Under the Windows x64 ABI, `EFLAGS` (CF, PF, AF, ZF, SF, OF) are volatile
//! across function calls (`CallDirect` and `CallExternal`). Any flag token
//! defined *before* a call cannot survive past the call — if any instruction
//! after the call still references a pre-call flag token (e.g. from a stale
//! lifter state), this pass rebinds it to a fresh post-call `EntryFlags`
//! barrier so dead-flag elimination can immediately kill the pre-call flag
//! computation.

use std::collections::BTreeSet;

use crate::ir::{FlagTokenId, X86Function, X86Inst, X86Op};

/// Returns the number of call-clobbered flag uses rewritten to post-call barriers.
pub fn run(func: &mut X86Function) -> usize {
    let mut rewritten = 0;

    for b_idx in 0..func.blocks.len() {
        let mut pre_call_defs: BTreeSet<FlagTokenId> = BTreeSet::new();
        let mut post_call_barrier: Option<FlagTokenId> = None;
        let mut new_insts = Vec::with_capacity(func.blocks[b_idx].insts.len());

        let insts = std::mem::take(&mut func.blocks[b_idx].insts);
        for mut inst in insts {
            let is_call = matches!(
                inst.op,
                X86Op::CallDirect { .. } | X86Op::CallExternal { .. }
            );

            if is_call {
                // Any flag defined earlier in this block is now clobbered by the call.
                let barrier_tok = func.alloc_flag();
                let rip = inst.guest_rip;
                new_insts.push(inst);
                new_insts.push(X86Inst {
                    dst: None,
                    dst_width: None,
                    flag_def: Some(barrier_tok),
                    op: X86Op::EntryFlags,
                    guest_rip: rip,
                });
                post_call_barrier = Some(barrier_tok);
                continue;
            }

            if let Some(barrier) = post_call_barrier {
                let mut rewrite_flag = |f: &mut FlagTokenId| {
                    if pre_call_defs.contains(f) {
                        *f = barrier;
                        rewritten += 1;
                    }
                };
                match &mut inst.op {
                    X86Op::EvalCond { flags, .. } | X86Op::EvalFlag { flags, .. } => {
                        rewrite_flag(flags);
                    }
                    X86Op::Alu {
                        carry_in: Some(f), ..
                    } => rewrite_flag(f),
                    X86Op::Shift {
                        prev_flags: Some(f),
                        ..
                    } => rewrite_flag(f),
                    _ => {}
                }
            }

            if let Some(fdef) = inst.flag_def {
                if post_call_barrier.is_none() {
                    pre_call_defs.insert(fdef);
                }
            }
            new_insts.push(inst);
        }

        func.blocks[b_idx].insts = new_insts;
    }

    rewritten
}
