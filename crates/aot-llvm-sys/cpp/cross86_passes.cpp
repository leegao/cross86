#include "llvm/IR/IntrinsicsAArch64.h"
#include "cross86_passes.h"

#include <unordered_map>
#include <vector>

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace cross86 {

// ============================================================================
// 1. Cross86FlagSimplifyPass
//    Backward inter-block liveness over %nzcv, %pf, %af flag allocas.
//    If a store to a flag slot is never read before being overwritten on all
//    paths (or before a return that does not expose the alloca), erase the
//    store and recursively delete trivially dead producer instructions.
// ============================================================================
static int flag_slot_index(const Value* V) {
    if (const auto* AI = dyn_cast<AllocaInst>(V)) {
        StringRef name = AI->getName();
        if (name == "nzcv") return 0;
        if (name == "pf") return 1;
        if (name == "af") return 2;
    }
    return -1;
}

PreservedAnalyses Cross86FlagSimplifyPass::run(Function& F, FunctionAnalysisManager&) {
    if (F.isDeclaration()) return PreservedAnalyses::all();

    // Collect flag allocas and verify they do not escape (only direct Load/Store).
    AllocaInst* slots[3] = {nullptr, nullptr, nullptr};
    for (Instruction& I : F.getEntryBlock()) {
        int idx = flag_slot_index(&I);
        if (idx >= 0) {
            slots[idx] = cast<AllocaInst>(&I);
        }
    }
    uint8_t tracked_mask = 0;
    for (int i = 0; i < 3; ++i) {
        if (!slots[i]) continue;
        bool safe = true;
        for (const User* U : slots[i]->users()) {
            if (const auto* LI = dyn_cast<LoadInst>(U)) {
                if (LI->getPointerOperand() != slots[i]) safe = false;
            } else if (const auto* SI = dyn_cast<StoreInst>(U)) {
                if (SI->getPointerOperand() != slots[i]) safe = false;
            } else {
                safe = false;
            }
        }
        if (safe) tracked_mask |= (1u << i);
    }
    if (tracked_mask == 0) return PreservedAnalyses::all();

    // Compute per-block GEN (read before write) and KILL (written before read) bitmasks.
    std::unordered_map<const BasicBlock*, uint8_t> gen_map, kill_map, live_in, live_out;
    for (const BasicBlock& BB : F) {
        uint8_t gen = 0, kill = 0;
        for (const Instruction& I : BB) {
            if (const auto* LI = dyn_cast<LoadInst>(&I)) {
                int idx = flag_slot_index(LI->getPointerOperand());
                if (idx >= 0 && (tracked_mask & (1u << idx))) {
                    if (!(kill & (1u << idx))) gen |= (1u << idx);
                }
            } else if (const auto* SI = dyn_cast<StoreInst>(&I)) {
                int idx = flag_slot_index(SI->getPointerOperand());
                if (idx >= 0 && (tracked_mask & (1u << idx))) {
                    kill |= (1u << idx);
                }
            }
        }
        gen_map[&BB] = gen;
        kill_map[&BB] = kill;
        live_in[&BB] = 0;
        live_out[&BB] = 0;
    }

    // Iterative backward dataflow until fixed point.
    bool changed_df = true;
    while (changed_df) {
        changed_df = false;
        for (const BasicBlock& BB : F) {
            uint8_t out = 0;
            for (const BasicBlock* Succ : successors(&BB)) {
                out |= live_in[Succ];
            }
            uint8_t in = gen_map[&BB] | (out & ~kill_map[&BB]);
            if (out != live_out[&BB] || in != live_in[&BB]) {
                live_out[&BB] = out;
                live_in[&BB] = in;
                changed_df = true;
            }
        }
    }

    // Walk each basic block backwards; erase dead flag stores and their dead operands.
    SmallVector<Instruction*, 32> to_erase;
    for (BasicBlock& BB : F) {
        uint8_t live = live_out[&BB];
        for (auto it = BB.rbegin(); it != BB.rend(); ++it) {
            Instruction& I = *it;
            if (auto* SI = dyn_cast<StoreInst>(&I)) {
                int idx = flag_slot_index(SI->getPointerOperand());
                if (idx >= 0 && (tracked_mask & (1u << idx))) {
                    uint8_t bit = (1u << idx);
                    if (!(live & bit)) {
                        to_erase.push_back(SI);
                    } else {
                        live &= ~bit; // killed by this live store
                    }
                }
            } else if (auto* LI = dyn_cast<LoadInst>(&I)) {
                int idx = flag_slot_index(LI->getPointerOperand());
                if (idx >= 0 && (tracked_mask & (1u << idx))) {
                    live |= (1u << idx);
                }
            }
        }
    }

    if (to_erase.empty()) return PreservedAnalyses::all();

    for (Instruction* DeadStore : to_erase) {
        Value* Val = cast<StoreInst>(DeadStore)->getValueOperand();
        DeadStore->eraseFromParent();
        if (auto* Prod = dyn_cast<Instruction>(Val)) {
            RecursivelyDeleteTriviallyDeadInstructions(Prod);
        }
    }
    return PreservedAnalyses::none();
}

// ============================================================================
// 2. Cross86TsoRelaxPass (M6c Layer 1 + Layer 2 Proven-Safe TSO Relaxation)
//    - Layer 1 (`HasVolatileMetadata == true`): relax all Acquire/Release ops
//      except those tagged `!cross86.volatile_mem`.
//    - Layer 2 (`HasVolatileMetadata == false`): strictly preserve Acquire/Release
//      on all general/escaping memory, relaxing ONLY:
//        (a) Loads tagged `!cross86.immutable_rdata` (read-only PE sections).
//        (b) Loads/stores to proven non-escaping local guest stack-frame slots
//            derived strictly from `%arg_gpr_4` (guest RSP) via constant offsets.
//            If ANY `%arg_gpr_4`-derived value escapes (stored to memory other
//            than `%state[4]`/`%ee_gbuf[4]`, passed in a non-RSP call arg,
//            returned as a negative-offset frame pointer, or used in atomic RMW),
//            ZERO stack ops in the function are relaxed.
// ============================================================================
static bool is_state_rsp_slot(const Value* Ptr) {
    // Allow spilling guest RSP into %state[4] (offset 32) or %ee_gbuf[4] (alloca)
    if (const auto* GEP = dyn_cast<GetElementPtrInst>(Ptr)) {
        const Value* Base = GEP->getPointerOperand();
        if (Base->getName() == "state" || Base->getName() == "ee_gbuf") {
            return true;
        }
    }
    if (const auto* AI = dyn_cast<AllocaInst>(Ptr)) {
        if (AI->getName() == "gpr_4") return true;
    }
    return false;
}

static bool collect_non_escaping_rsp_addrs(
    Function& F,
    SmallPtrSetImpl<const Value*>& SafePtrs
) {
    // Find entry guest RSP argument (`%arg_gpr_4`)
    const Argument* RspArg = nullptr;
    for (const Argument& Arg : F.args()) {
        if (Arg.getName() == "arg_gpr_4") {
            RspArg = &Arg;
            break;
        }
    }
    if (!RspArg) return false;

    // Map each RSP-derived SSA value -> optional constant signed offset from entry RSP.
    std::unordered_map<const Value*, int64_t> RspOffsets;
    SmallVector<const Value*, 32> Worklist;
    RspOffsets[RspArg] = 0;
    Worklist.push_back(RspArg);

    while (!Worklist.empty()) {
        const Value* V = Worklist.pop_back_val();
        int64_t BaseOff = RspOffsets[V];

        for (const User* U : V->users()) {
            const auto* I = dyn_cast<Instruction>(U);
            if (!I) return false; // constant expr or unknown user -> conservative bail

            if (const auto* BO = dyn_cast<BinaryOperator>(I)) {
                if (BO->getOpcode() == Instruction::Add || BO->getOpcode() == Instruction::Sub) {
                    const ConstantInt* CI = nullptr;
                    if (BO->getOperand(0) == V) {
                        CI = dyn_cast<ConstantInt>(BO->getOperand(1));
                    } else if (BO->getOpcode() == Instruction::Add && BO->getOperand(1) == V) {
                        CI = dyn_cast<ConstantInt>(BO->getOperand(0));
                    }
                    if (!CI) {
                        // Dynamic offset from RSP (e.g. stack array indexing) -> conservative bail
                        return false;
                    }
                    int64_t Delta = CI->getSExtValue();
                    int64_t NewOff = (BO->getOpcode() == Instruction::Add)
                        ? (BaseOff + Delta) : (BaseOff - Delta);
                    auto It = RspOffsets.find(BO);
                    if (It == RspOffsets.end()) {
                        RspOffsets[BO] = NewOff;
                        Worklist.push_back(BO);
                    }
                } else if (BO->getOpcode() == Instruction::Xor ||
                           BO->getOpcode() == Instruction::And ||
                           BO->getOpcode() == Instruction::LShr) {
                    // AF/PF/alignment flag calculation (e.g. `xor %rsp, %res; and 16` or `lshr 63`)
                    // cannot leak a valid pointer as long as it isn't converted to a pointer.
                    // Check all users are pure scalar ops (and/xor/icmp/trunc/store-to-flag-slot).
                    bool flag_only = true;
                    for (const User* BU : BO->users()) {
                        if (isa<IntToPtrInst>(BU) || isa<CallInst>(BU) || isa<InsertValueInst>(BU)) {
                            flag_only = false;
                            break;
                        }
                        if (const auto* BSI = dyn_cast<StoreInst>(BU)) {
                            // Only allow storing to flag allocas/state flag slots, never guest mem
                            const Value* P = BSI->getPointerOperand();
                            bool is_flag = false;
                            if (const auto* AI = dyn_cast<AllocaInst>(P)) {
                                StringRef nm = AI->getName();
                                is_flag = (nm == "pf" || nm == "af" || nm == "nzcv");
                            }
                            if (!is_flag) { flag_only = false; break; }
                        }
                    }
                    if (!flag_only) return false;
                } else {
                    return false;
                }
            } else if (const auto* I2P = dyn_cast<IntToPtrInst>(I)) {
                if (RspOffsets.find(I2P) == RspOffsets.end()) {
                    RspOffsets[I2P] = BaseOff;
                    Worklist.push_back(I2P);
                }
                SafePtrs.insert(I2P);
            } else if (const auto* GEP = dyn_cast<GetElementPtrInst>(I)) {
                if (GEP->getPointerOperand() != V) return false;
                APInt ApOff(64, 0);
                if (!GEP->accumulateConstantOffset(F.getDataLayout(), ApOff)) {
                    return false;
                }
                int64_t NewOff = BaseOff + ApOff.getSExtValue();
                if (RspOffsets.find(GEP) == RspOffsets.end()) {
                    RspOffsets[GEP] = NewOff;
                    Worklist.push_back(GEP);
                }
                SafePtrs.insert(GEP);
            } else if (const auto* BC = dyn_cast<BitCastInst>(I)) {
                if (RspOffsets.find(BC) == RspOffsets.end()) {
                    RspOffsets[BC] = BaseOff;
                    Worklist.push_back(BC);
                }
                if (BC->getType()->isPointerTy()) SafePtrs.insert(BC);
            } else if (const auto* LI = dyn_cast<LoadInst>(I)) {
                if (LI->getPointerOperand() != V) return false;
                // Pointer use in load does not escape the address
            } else if (const auto* SI = dyn_cast<StoreInst>(I)) {
                if (SI->getValueOperand() == V) {
                    // Storing an RSP-derived address as a VALUE escapes UNLESS it is saving
                    // guest RSP itself into `%state[4]`, `%ee_gbuf[4]`, or `%gpr_4`.
                    if (!is_state_rsp_slot(SI->getPointerOperand())) {
                        return false;
                    }
                }
                // Pointer use in store does not escape the address
            } else if (isa<ICmpInst>(I)) {
                // Comparison (e.g. stack probe) does not leak the pointer
            } else if (const auto* IV = dyn_cast<InsertValueInst>(I)) {
                // Returning RSP on normal `ret` has BaseOff >= 0 (typically +8).
                // Returning a negative-offset pointer (`lea rax, [rsp-0x20]; ret`) could
                // escape a local frame address -> conservative bail.
                if (IV->getInsertedValueOperand() == V && BaseOff < 0) {
                    return false;
                }
            } else if (const auto* II = dyn_cast<IntrinsicInst>(I)) {
                // Pure arithmetic overflow intrinsics (`sub rsp, N` / `add rsp, N` flag lowering)
                // NEVER escape pointers; track their result (extractvalue ..., 0) if constant delta!
                Intrinsic::ID id = II->getIntrinsicID();
                if (id == Intrinsic::uadd_with_overflow || id == Intrinsic::usub_with_overflow ||
                    id == Intrinsic::sadd_with_overflow || id == Intrinsic::ssub_with_overflow) {
                    const ConstantInt* CI = dyn_cast<ConstantInt>(II->getArgOperand(1));
                    if (CI && II->getArgOperand(0) == V) {
                        int64_t Delta = CI->getSExtValue();
                        bool is_sub = (id == Intrinsic::usub_with_overflow || id == Intrinsic::ssub_with_overflow);
                        int64_t NewOff = is_sub ? (BaseOff - Delta) : (BaseOff + Delta);
                        for (const User* IU : II->users()) {
                            if (const auto* EV = dyn_cast<ExtractValueInst>(IU)) {
                                if (EV->getNumIndices() == 1 && EV->getIndices()[0] == 0) {
                                    if (RspOffsets.find(EV) == RspOffsets.end()) {
                                        RspOffsets[EV] = NewOff;
                                        Worklist.push_back(EV);
                                    }
                                }
                                // index 1 is the i1 overflow/carry flag — never escapes a pointer!
                            } else {
                                return false;
                            }
                        }
                    }
                    // If non-constant operand (or overflow-only ssub), it computes i1 flags only
                } else {
                    return false;
                }
            } else if (const auto* CI = dyn_cast<CallInst>(I)) {
                // Only allow passing RSP as the callee's own `%arg_gpr_4` (never in RCX/RDX/R8/R9!)
                const Function* Callee = CI->getCalledFunction();
                if (!Callee) return false;
                bool ok_call = true;
                for (unsigned idx = 0; idx < CI->arg_size(); ++idx) {
                    if (CI->getArgOperand(idx) == V) {
                        if (idx >= Callee->arg_size() ||
                            Callee->getArg(idx)->getName() != "arg_gpr_4") {
                            ok_call = false;
                            break;
                        }
                    }
                }
                if (!ok_call) return false;
            } else {
                // AtomicRMW, AtomicCmpXchg, PHI with unknown incoming, Select, PtrToInt, etc.
                // Conservative: treat as potentially escaping!
                return false;
            }
        }
    }
    return !SafePtrs.empty();
}

PreservedAnalyses Cross86TsoRelaxPass::run(Function& F, FunctionAnalysisManager&) {
    if (F.isDeclaration()) {
        return PreservedAnalyses::all();
    }

    bool changed = false;
    if (HasVolatileMetadata) {
        // Layer 1: PE Load Config Volatile Metadata guarantees non-volatile accesses are non-atomic.
        for (BasicBlock& BB : F) {
            for (Instruction& I : BB) {
                if (I.getMetadata("cross86.volatile_mem") != nullptr) {
                    continue;
                }
                if (auto* LI = dyn_cast<LoadInst>(&I)) {
                    if (LI->getOrdering() == AtomicOrdering::Acquire) {
                        LI->setOrdering(AtomicOrdering::NotAtomic);
                        changed = true;
                    }
                } else if (auto* SI = dyn_cast<StoreInst>(&I)) {
                    if (SI->getOrdering() == AtomicOrdering::Release) {
                        SI->setOrdering(AtomicOrdering::NotAtomic);
                        changed = true;
                    }
                }
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }

    // Layer 2 (`HasVolatileMetadata == false`):
    // 2a) Proven immutable read-only PE section loads (`!cross86.immutable_rdata`)
    // 2b) Proven non-escaping local guest stack-frame loads/stores (`%arg_gpr_4 + C`)
    SmallPtrSet<const Value*, 32> SafeStackPtrs;
    bool HasSafeStack = collect_non_escaping_rsp_addrs(F, SafeStackPtrs);

    for (BasicBlock& BB : F) {
        for (Instruction& I : BB) {
            if (I.getMetadata("cross86.volatile_mem") != nullptr) {
                continue;
            }
            if (auto* LI = dyn_cast<LoadInst>(&I)) {
                if (LI->getOrdering() == AtomicOrdering::Acquire) {
                    bool is_rdata = (I.getMetadata("cross86.immutable_rdata") != nullptr);
                    bool is_safe_stack = HasSafeStack && SafeStackPtrs.count(LI->getPointerOperand());
                    if (is_rdata || is_safe_stack) {
                        LI->setOrdering(AtomicOrdering::NotAtomic);
                        changed = true;
                    }
                }
            } else if (auto* SI = dyn_cast<StoreInst>(&I)) {
                if (SI->getOrdering() == AtomicOrdering::Release) {
                    bool is_safe_stack = HasSafeStack && SafeStackPtrs.count(SI->getPointerOperand());
                    if (is_safe_stack) {
                        SI->setOrdering(AtomicOrdering::NotAtomic);
                        changed = true;
                    }
                }
            }
        }
    }
    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 3. Cross86CtxLowerPass
//    Hoists a single TEB -> CpuArea* (+0x1788) -> GuestContext* (+0x30) load
//    to function entry ONLY if `@__cross86_get_ctx()` is actually called.
// ============================================================================
PreservedAnalyses Cross86CtxLowerPass::run(Function& F, FunctionAnalysisManager&) {
    if (F.isDeclaration()) return PreservedAnalyses::all();

    SmallVector<CallInst*, 8> ctx_calls;
    for (BasicBlock& BB : F) {
        for (Instruction& I : BB) {
            if (auto* CI = dyn_cast<CallInst>(&I)) {
                if (Function* Callee = CI->getCalledFunction()) {
                    if (Callee->getName() == "__cross86_get_ctx") {
                        ctx_calls.push_back(CI);
                    }
                }
            }
        }
    }

    if (ctx_calls.empty()) {
        // Zero TEB loads emitted for the ~99% of functions that don't need GuestContext!
        return PreservedAnalyses::all();
    }

    LLVMContext& Ctx = F.getContext();
    IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
    Type* PtrTy = PointerType::getUnqual(Ctx);
    Type* I8Ty = Type::getInt8Ty(Ctx);
    Type* I64Ty = Type::getInt64Ty(Ctx);

    // 1. Read Windows ARM64EC TEB pointer from x18
    FunctionType* AsmTy = FunctionType::get(PtrTy, false);
    InlineAsm* ReadX18 = InlineAsm::get(AsmTy, "mov $0, x18", "=r", /*hasSideEffects=*/false);
    Value* TebPtr = B.CreateCall(AsmTy, ReadX18, {}, "c86.teb");

    // 2. Load CpuArea* from [x18, #0x1788] (TEB_CPU_AREA_OFFSET)
    Value* CpuAreaSlot = B.CreateInBoundsGEP(I8Ty, TebPtr, ConstantInt::get(I64Ty, 0x1788), "c86.cpu_area.slot");
    LoadInst* CpuAreaPtr = B.CreateLoad(PtrTy, CpuAreaSlot, "c86.cpu_area");
    CpuAreaPtr->setAlignment(Align(8));

    // 3. Load GuestContext* from [cpu_area, #0x30] (offset_of!(CpuArea, emulator_data[0]))
    Value* CtxSlot = B.CreateInBoundsGEP(I8Ty, CpuAreaPtr, ConstantInt::get(I64Ty, 0x30), "c86.ctx.slot");
    LoadInst* GuestCtxPtr = B.CreateLoad(PtrTy, CtxSlot, "c86.ctx");
    GuestCtxPtr->setAlignment(Align(8));

    for (CallInst* CI : ctx_calls) {
        CI->replaceAllUsesWith(GuestCtxPtr);
        CI->eraseFromParent();
    }

    return PreservedAnalyses::none();
}


PreservedAnalyses Cross86PostO2TsoLowerPass::run(Function& F, FunctionAnalysisManager& /*AM*/) {
    if (F.isDeclaration()) {
        return PreservedAnalyses::all();
    }

    LLVMContext& Ctx = F.getContext();
    unsigned StOnlyMDKind = Ctx.getMDKindID("c86.tso.st_only");
    unsigned RelaxedMDKind = Ctx.getMDKindID("c86.tso.relaxed");
    MDNode* EmptyMD = MDNode::get(Ctx, {});
    bool Changed = false;

    // Checkpoint v49 (P0.3): Thread-private alloca accesses do not need TSO ordering
    // with respect to shared-memory fences, so they must not block fence coalescing.
    auto isThreadPrivateAlloca = [](const Value* Ptr) -> bool {
        if (!Ptr) return false;
        const Value* Base = Ptr->stripPointerCastsAndAliases();
        while (auto* GEP = dyn_cast<GEPOperator>(Base)) {
            Base = GEP->getPointerOperand()->stripPointerCastsAndAliases();
        }
        return isa<AllocaInst>(Base);
    };

    // Checkpoint v49 (P0.3): Check if a BasicBlock begins with a full fence (`dmb ish`)
    // before any shared memory operation (load/store/call/atomic).
    auto startsWithFullFence = [&](const BasicBlock* Succ) -> bool {
        for (const Instruction& SI : *Succ) {
            if (auto* SFI = dyn_cast<FenceInst>(&SI)) {
                bool SStOnly = (SFI->getMetadata(StOnlyMDKind) != nullptr);
                AtomicOrdering SOrd = SFI->getOrdering();
                bool SAcq = (SOrd == AtomicOrdering::Acquire) && !SStOnly;
                return !SStOnly && !SAcq;
            }
            if (auto* LI = dyn_cast<LoadInst>(&SI)) {
                if (LI->hasMetadata(LLVMContext::MD_invariant_load) ||
                    (!LI->isAtomic() && (LI->hasMetadata(RelaxedMDKind) ||
                                         isThreadPrivateAlloca(LI->getPointerOperand())))) {
                    continue;
                }
                return false;
            }
            if (auto* STI = dyn_cast<StoreInst>(&SI)) {
                if (!STI->isAtomic() && (STI->hasMetadata(RelaxedMDKind) ||
                                         isThreadPrivateAlloca(STI->getPointerOperand()))) {
                    continue;
                }
                return false;
            }
            if (SI.mayReadOrWriteMemory()) {
                return false;
            }
        }
        return false;
    };

    SmallVector<FenceInst*, 16> ToErase;
    SmallVector<FenceInst*, 16> StOnlyFences;

    for (BasicBlock& BB : F) {
        FenceInst* Pending = nullptr;
        bool PendingIsFull = false;
        bool PendingIsAcq = false;
        bool PendingIsStOnly = false;
        // Tracks whether a full `dmb ish` has executed in this BB with NO subsequent
        // shared load, call, or atomic. Preserved across downgraded `dmb ishst` fences
        // so 3rd/4th/Nth post-inlining stores also downgrade to `dmb ishst` (Unknown #184).
        bool PriorFullFence = false;
        bool SawLoad = false;
        bool SawStore = false;
        bool SawCallOrAtomic = false;

        for (Instruction& I : BB) {
            if (auto* FI = dyn_cast<FenceInst>(&I)) {
                bool IsStOnly = (FI->getMetadata(StOnlyMDKind) != nullptr);
                AtomicOrdering Ord = FI->getOrdering();
                bool IsAcq = (Ord == AtomicOrdering::Acquire) && !IsStOnly;
                bool IsFull = !IsStOnly && !IsAcq;

                if (Pending != nullptr) {
                    if (!SawLoad && !SawStore && !SawCallOrAtomic) {
                        // Back-to-back fences with no intervening shared memory operations.
                        if (PendingIsFull) {
                            if (Ord == AtomicOrdering::SequentiallyConsistent &&
                                Pending->getOrdering() != AtomicOrdering::SequentiallyConsistent) {
                                ToErase.push_back(Pending);
                                Pending = FI;
                                PendingIsFull = true;
                                PendingIsAcq = false;
                                PendingIsStOnly = false;
                                PriorFullFence = true;
                            } else {
                                ToErase.push_back(FI);
                            }
                            Changed = true;
                            continue;
                        } else if (IsFull) {
                            // Full fence subsumes preceding acquire or st_only fence.
                            ToErase.push_back(Pending);
                            Pending = FI;
                            PendingIsFull = true;
                            PendingIsAcq = false;
                            PendingIsStOnly = false;
                            PriorFullFence = true;
                            Changed = true;
                            continue;
                        } else if ((PendingIsAcq && IsAcq) || (PendingIsStOnly && IsStOnly)) {
                            ToErase.push_back(FI);
                            Changed = true;
                            continue;
                        }
                    } else if (PriorFullFence && IsFull &&
                               Ord == AtomicOrdering::Release &&
                               !SawLoad && !SawCallOrAtomic && SawStore) {
                        // Post-inlining win: a prior full `dmb ish` already ordered all earlier
                        // loads, and only non-atomic shared stores occurred since -> downgrade
                        // to `dmb ishst` while keeping `PriorFullFence = true`.
                        FI->setMetadata(StOnlyMDKind, EmptyMD);
                        IsStOnly = true;
                        IsFull = false;
                        Changed = true;
                    }
                }

                Pending = FI;
                PendingIsFull = IsFull;
                PendingIsAcq = IsAcq;
                PendingIsStOnly = IsStOnly;
                if (IsFull) {
                    PriorFullFence = true;
                }
                SawLoad = false;
                SawStore = false;
                SawCallOrAtomic = false;
            } else if (auto* LI = dyn_cast<LoadInst>(&I)) {
                if (LI->hasMetadata(LLVMContext::MD_invariant_load) ||
                    (!LI->isAtomic() && (LI->hasMetadata(RelaxedMDKind) ||
                                         isThreadPrivateAlloca(LI->getPointerOperand())))) {
                    continue;
                }
                SawLoad = true;
                PriorFullFence = false;
                if (LI->isAtomic()) {
                    SawCallOrAtomic = true;
                }
            } else if (auto* SI = dyn_cast<StoreInst>(&I)) {
                if (!SI->isAtomic() && (SI->hasMetadata(RelaxedMDKind) ||
                                        isThreadPrivateAlloca(SI->getPointerOperand()))) {
                    continue;
                }
                SawStore = true;
                if (SI->isAtomic()) {
                    SawCallOrAtomic = true;
                    PriorFullFence = false;
                }
            } else if (I.mayReadOrWriteMemory()) {
                SawCallOrAtomic = true;
                PriorFullFence = false;
            }
        }

        // Checkpoint v49 (P0.3): Cross-BB trailing acquire/st_only subsumption.
        // If BB ends with a trailing `fence acquire` (`dmb ishld`) or `st_only` (`dmb ishst`)
        // with no subsequent shared memory ops in BB, and EVERY successor BB starts with
        // a full fence (`dmb ish`) before any shared memory op, then the trailing fence is
        // 100% subsumed by the successor's full fence.
        if (Pending != nullptr && (PendingIsAcq || PendingIsStOnly) &&
            !SawLoad && !SawStore && !SawCallOrAtomic) {
            const Instruction* Term = BB.getTerminator();
            unsigned NumSuccs = Term ? Term->getNumSuccessors() : 0;
            if (NumSuccs > 0) {
                bool AllSuccsFull = true;
                for (unsigned si = 0; si < NumSuccs; ++si) {
                    const BasicBlock* Succ = Term->getSuccessor(si);
                    if (Succ == &BB || !startsWithFullFence(Succ)) {
                        AllSuccsFull = false;
                        break;
                    }
                }
                if (AllSuccsFull) {
                    ToErase.push_back(Pending);
                    Changed = true;
                }
            }
        }
    }

    for (FenceInst* FI : ToErase) {
        FI->eraseFromParent();
    }

    // Collect remaining `!c86.tso.st_only` fences and lower them to `@llvm.aarch64.dmb(i32 10)` (`dmb ishst`).
    for (BasicBlock& BB : F) {
        for (Instruction& I : BB) {
            if (auto* FI = dyn_cast<FenceInst>(&I)) {
                if (FI->getMetadata(StOnlyMDKind) != nullptr) {
                    StOnlyFences.push_back(FI);
                }
            }
        }
    }

    if (!StOnlyFences.empty()) {
        Function* DmbFn = Intrinsic::getOrInsertDeclaration(F.getParent(), Intrinsic::aarch64_dmb);
        Type* I32Ty = Type::getInt32Ty(Ctx);
        Value* IshSt = ConstantInt::get(I32Ty, 10); // ARM64 `dmb ishst`
        for (FenceInst* FI : StOnlyFences) {
            CallInst::Create(DmbFn, {IshSt}, "", FI->getIterator());
            FI->eraseFromParent();
        }
        Changed = true;
    }

    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

} // namespace cross86
