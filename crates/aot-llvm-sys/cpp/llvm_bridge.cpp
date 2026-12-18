#include "llvm_bridge.h"
#include "cross86_passes.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

static char* dup_str(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

static C86LlvmResult make_err(const std::string& msg) {
    C86LlvmResult r{};
    r.ok = 0;
    r.error_msg = dup_str(msg);
    return r;
}

extern "C" void c86_llvm_init_aarch64(void) {
    static std::once_flag flag;
    std::call_once(flag, []() {
        LLVMInitializeAArch64TargetInfo();
        LLVMInitializeAArch64Target();
        LLVMInitializeAArch64TargetMC();
        LLVMInitializeAArch64AsmPrinter();
        LLVMInitializeAArch64AsmParser();
    });
}

extern "C" C86LlvmResult c86_llvm_compile_ir_ex(
    const char* ir_text,
    size_t ir_len,
    const char* target_triple,
    const char* cpu,
    const char* features,
    int32_t opt_level,
    int32_t has_volatile_metadata,
    int32_t run_cross86_passes
) {
    c86_llvm_init_aarch64();

    if (!ir_text || !target_triple) {
        return make_err("null ir_text or target_triple");
    }

    llvm::LLVMContext ctx;
    llvm::SMDiagnostic diag;
    std::string ir_copy(ir_text, ir_len);
    std::unique_ptr<llvm::Module> mod = llvm::parseAssemblyString(ir_copy, diag, ctx);
    if (!mod) {
        std::string err_str;
        llvm::raw_string_ostream os(err_str);
        diag.print("c86_llvm_compile_ir", os);
        return make_err("IR parse failed: " + os.str());
    }

    llvm::Triple triple(target_triple);
    std::string target_err;
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple, target_err);
    if (!target) {
        return make_err("lookupTarget failed for " + std::string(target_triple) + ": " + target_err);
    }

    llvm::TargetOptions opts;
    llvm::CodeGenOptLevel cg_opt = llvm::CodeGenOptLevel::Default;
    if (opt_level <= 0) cg_opt = llvm::CodeGenOptLevel::None;
    else if (opt_level == 1) cg_opt = llvm::CodeGenOptLevel::Less;
    else if (opt_level == 2) cg_opt = llvm::CodeGenOptLevel::Default;
    else cg_opt = llvm::CodeGenOptLevel::Aggressive;

    std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
        triple,
        cpu ? cpu : "generic",
        features ? features : "",
        opts,
        llvm::Reloc::PIC_,
        std::nullopt,
        cg_opt
    ));
    if (!tm) {
        return make_err("createTargetMachine returned null");
    }

    mod->setTargetTriple(triple);
    mod->setDataLayout(tm->createDataLayout());

    {
        std::string ver_err;
        llvm::raw_string_ostream os(ver_err);
        if (llvm::verifyModule(*mod, &os)) {
            return make_err("Pre-opt verifyModule failed: " + os.str());
        }
    }

    if (run_cross86_passes || opt_level > 0) {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;

        llvm::PassBuilder pb(tm.get());
        if (run_cross86_passes && opt_level > 0) {
            bool vol_flag = (has_volatile_metadata != 0);
            pb.registerPeepholeEPCallback(
                [vol_flag](llvm::FunctionPassManager& fpm, llvm::OptimizationLevel) {
                    fpm.addPass(cross86::Cross86TsoRelaxPass(vol_flag));
                });
        }
        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);

        llvm::ModulePassManager mpm;
        if (run_cross86_passes) {
            llvm::FunctionPassManager c86_fpm;
            c86_fpm.addPass(cross86::Cross86FlagSimplifyPass());
            c86_fpm.addPass(cross86::Cross86TsoRelaxPass(has_volatile_metadata != 0));
            c86_fpm.addPass(cross86::Cross86CtxLowerPass());
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(c86_fpm)));
        }
        if (opt_level > 0) {
            llvm::OptimizationLevel ol = llvm::OptimizationLevel::O2;
            if (opt_level == 1) ol = llvm::OptimizationLevel::O1;
            else if (opt_level == 3) ol = llvm::OptimizationLevel::O3;
            else if (opt_level == 4) ol = llvm::OptimizationLevel::Os;
            else if (opt_level >= 5) ol = llvm::OptimizationLevel::Oz;
            mpm.addPass(pb.buildPerModuleDefaultPipeline(ol));
        }
        mpm.run(*mod, mam);

        std::string ver_err;
        llvm::raw_string_ostream os(ver_err);
        if (llvm::verifyModule(*mod, &os)) {
            return make_err("Post-opt verifyModule failed: " + os.str());
        }
    }

    std::string opt_ir_str;
    {
        llvm::raw_string_ostream ir_os(opt_ir_str);
        mod->print(ir_os, nullptr);
    }

    llvm::SmallVector<char, 0> obj_buf;
    llvm::raw_svector_ostream obj_os(obj_buf);
    llvm::legacy::PassManager codegen_pm;
    if (tm->addPassesToEmitFile(codegen_pm, obj_os, nullptr, llvm::CodeGenFileType::ObjectFile)) {
        return make_err("TargetMachine cannot emit ObjectFile for " + std::string(target_triple));
    }
    codegen_pm.run(*mod);

    C86LlvmResult res{};
    res.ok = 1;
    res.obj_len = obj_buf.size();
    res.obj_data = static_cast<uint8_t*>(std::malloc(res.obj_len > 0 ? res.obj_len : 1));
    if (res.obj_data && res.obj_len > 0) {
        std::memcpy(res.obj_data, obj_buf.data(), res.obj_len);
    }
    res.opt_ir_len = opt_ir_str.size();
    res.opt_ir = dup_str(opt_ir_str);
    return res;
}

extern "C" C86LlvmResult c86_llvm_compile_ir(
    const char* ir_text,
    size_t ir_len,
    const char* target_triple,
    const char* cpu,
    const char* features,
    int32_t opt_level
) {
    return c86_llvm_compile_ir_ex(ir_text, ir_len, target_triple, cpu, features, opt_level, 0, 0);
}

extern "C" void c86_llvm_result_free(C86LlvmResult* res) {
    if (!res) return;
    std::free(res->obj_data);
    std::free(res->opt_ir);
    std::free(res->error_msg);
    res->obj_data = nullptr;
    res->opt_ir = nullptr;
    res->error_msg = nullptr;
    res->obj_len = 0;
    res->opt_ir_len = 0;
}
