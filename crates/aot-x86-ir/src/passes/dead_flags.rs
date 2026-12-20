//! Dead-flag elimination pass (`dead_flags.rs`).
//!
//! Iterates to a fixed point across the entire CFG (including `FlagPhiNode`s):
//! - Computes the exact set of `FlagTokenId`s transitively read by any live
//!   `EvalCond`, `EvalFlag`, `Adc`/`Sbb` (`carry_in`), `Shift` (`prev_flags`),
//!   `DeoptState`, or live `FlagPhiNode`.
//! - Clears `flag_def = None` and `flag_needed = false` on any `Alu`/`Shift`
//!   whose flag output is dead.
//! - Removes pure `Cmp`/`Test` instructions and `FlagPhiNode`s whose flag token
//!   has zero live consumers.

use std::collections::BTreeSet;

use crate::ir::{FlagTokenId, X86Function, X86Op};

/// Returns the number of dead flag definitions eliminated.
pub fn run(func: &mut X86Function) -> usize {
    let mut total_eliminated = 0;
    loop {
        let mut live_flags: BTreeSet<FlagTokenId> = BTreeSet::new();

        // Seed with all non-flag-phi consumers.
        for b in &func.blocks {
            for inst in &b.insts {
                for fl in inst.used_flags() {
                    live_flags.insert(fl);
                }
            }
            for fl in b.term.used_flags() {
                live_flags.insert(fl);
            }
        }

        // Propagate liveness backward through FlagPhiNodes.
        let mut changed = true;
        while changed {
            changed = false;
            for b in &func.blocks {
                for fphi in &b.flag_phis {
                    if live_flags.contains(&fphi.dst) {
                        for &(_, incoming) in &fphi.incoming {
                            if live_flags.insert(incoming) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        let mut removed_this_round = 0;

        for b in &mut func.blocks {
            let before_fphis = b.flag_phis.len();
            b.flag_phis.retain(|fp| live_flags.contains(&fp.dst));
            removed_this_round += before_fphis - b.flag_phis.len();

            let mut new_insts = Vec::with_capacity(b.insts.len());
            for mut inst in b.insts.drain(..) {
                if let Some(fdef) = inst.flag_def {
                    if !live_flags.contains(&fdef) {
                        match &mut inst.op {
                            X86Op::Cmp { .. } | X86Op::Test { .. } | X86Op::EntryFlags => {
                                removed_this_round += 1;
                                continue;
                            }
                            X86Op::Alu { flag_needed, .. } | X86Op::Bzhi { flag_needed, .. } => {
                                *flag_needed = false;
                                inst.flag_def = None;
                                removed_this_round += 1;
                            }
                            X86Op::Shift {
                                flag_needed,
                                prev_flags,
                                ..
                            } => {
                                *flag_needed = false;
                                *prev_flags = None;
                                inst.flag_def = None;
                                removed_this_round += 1;
                            }
                            _ => {
                                inst.flag_def = None;
                                removed_this_round += 1;
                            }
                        }
                    }
                }
                new_insts.push(inst);
            }
            b.insts = new_insts;
        }

        total_eliminated += removed_this_round;
        if removed_this_round == 0 {
            break;
        }
    }
    total_eliminated
}
