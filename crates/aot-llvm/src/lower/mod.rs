pub(crate) mod alu;
pub(crate) mod memory;
pub(crate) mod terminator;
pub(crate) mod vector;

use aarch64_ir::{InstId, Instruction};

use crate::ctx::{LlvmEmitCtx, type_bits};

pub(crate) fn lower_instruction(
    ctx: &mut LlvmEmitCtx<'_>,
    iid: InstId,
    inst: &Instruction,
) -> Result<(), String> {
    let op = inst.opcode();
    let ops = ctx.sb.operands(iid).ok_or_else(|| {
        format!("invariant violation: missing operands for {iid:?} ({:?})", inst.opcode())
    })?;
    let aux = inst.aux();
    let res_bits = ctx
        .sb
        .results(iid)
        .and_then(|r| r.first())
        .map(|v| type_bits(v.ty()))
        .unwrap_or(64);

    if alu::try_lower_alu(ctx, iid, op, ops, aux, res_bits)? {
        return Ok(());
    }
    if memory::try_lower_memory(ctx, iid, op, ops, aux, res_bits)? {
        return Ok(());
    }
    if vector::try_lower_vector(ctx, iid, op, ops, aux, res_bits)? {
        return Ok(());
    }
    Err(format!(
        "M1 translator unsupported opcode: {op:?} (aux={aux:#x}, ops={ops:?})\n{}",
        crate::dump_superblock(ctx.sb)
    ))
}
