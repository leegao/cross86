#include "llvm_bridge.h"
#include "cross86_passes.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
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

static std::string sanitize_tag(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
        if (out.size() >= 64) break;
    }
    if (out.empty()) out = "module";
    return out;
}

static std::string first_defined_fn_name(const llvm::Module& mod) {
    for (const llvm::Function& f : mod) {
        if (!f.isDeclaration()) {
            return sanitize_tag(f.getName().str());
        }
    }
    return "module";
}

// Dump failing IR to artifacts/debug/failed_<stage>_<fn>.ll for postmortem inspection.
static std::string dump_failed_ir(const std::string& stage, const std::string& fn_tag, const std::string& ir_text) {
    std::error_code ec;
    std::filesystem::path dir("artifacts/debug");
    std::filesystem::create_directories(dir, ec);
    std::filesystem::path out_path = dir / ("failed_" + sanitize_tag(stage) + "_" + sanitize_tag(fn_tag) + ".ll");
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (ofs) {
        ofs.write(ir_text.data(), static_cast<std::streamsize>(ir_text.size()));
        ofs.close();
        return out_path.string();
    }
    return {};
}

extern "C" int32_t c86_llvm_version_major(void) {
    return LLVM_VERSION_MAJOR;
}

extern "C" const char* c86_llvm_version_string(void) {
    return LLVM_VERSION_STRING;
}

extern "C" int32_t c86_llvm_supports_cross86_aot_cc(void) {
#ifdef LLVM_HAS_CROSS86_AOT_CC
    return 1;
#else
    return 0;
#endif
}

extern "C" void c86_llvm_init_aarch64(void) {
    static std::once_flag flag;
    std::call_once(flag, []() {
        LLVMInitializeAArch64TargetInfo();
        LLVMInitializeAArch64Target();
        LLVMInitializeAArch64TargetMC();
        LLVMInitializeAArch64AsmPrinter();
        LLVMInitializeAArch64AsmParser();
        // Checkpoint v49 (P0.4): Collapse multi-epilogue q6..q15 duplication on ARM64EC
        // (ARM64EC callee-saves q6..q15 = 10 vector regs; default tail-dup duplicates whole
        // epilogues across cold return blocks, inflating .text and I-cache pressure).
        const char* cl_args[] = {
            "cross86_aot",
            "-tail-dup-size=2",
            // Unknown #166: -enable-shrink-wrap=true breaks LLVM 21 ARM64EC Win64 SEH prologue directives.
        };
        llvm::cl::ParseCommandLineOptions(static_cast<int>(sizeof(cl_args) / sizeof(cl_args[0])), cl_args, "", nullptr, nullptr, /*LongOptionsUseDoubleDash=*/false);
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

    if (!ir_text || ir_len == 0) {
        return make_err("null or empty ir_text");
    }
    if (!target_triple || target_triple[0] == '\0') {
        return make_err("null or empty target_triple");
    }

    const char* cpu_str = (cpu && cpu[0] != '\0') ? cpu : "generic";
    const char* feat_str = features ? features : "";

    llvm::LLVMContext ctx;
    llvm::SMDiagnostic diag;
    std::string ir_copy(ir_text, ir_len);
    std::unique_ptr<llvm::Module> mod = llvm::parseAssemblyString(ir_copy, diag, ctx);
    if (!mod) {
        std::string err_str;
        llvm::raw_string_ostream os(err_str);
        diag.print("c86_llvm_compile_ir", os);
        std::string dumped = dump_failed_ir("parse", "module", ir_copy);
        std::string suffix = dumped.empty() ? "" : (" (dumped to " + dumped + ")");
        return make_err("IR parse failed: " + os.str() + suffix);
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
        cpu_str,
        feat_str,
        opts,
        llvm::Reloc::PIC_,
        std::nullopt,
        cg_opt
    ));
    if (!tm) {
        return make_err("createTargetMachine returned null for triple=" + std::string(target_triple) +
                        " cpu=" + std::string(cpu_str) + " features=" + std::string(feat_str));
    }

    mod->setTargetTriple(triple);
    mod->setDataLayout(tm->createDataLayout());

    // Phase 0.2: Unconditional pre-opt IR verification (fatal + .ll dump on failure).
    {
        std::string ver_err;
        llvm::raw_string_ostream os(ver_err);
        if (llvm::verifyModule(*mod, &os)) {
            std::string dumped = dump_failed_ir("pre_opt", first_defined_fn_name(*mod), ir_copy);
            std::string suffix = dumped.empty() ? "" : (" (dumped to " + dumped + ")");
            return make_err("Pre-opt verifyModule failed: " + os.str() + suffix);
        }
    }

    // Phase 0.2: Prevent Unknown #26 (silent .pdata omission) by requiring `uwtable` on every defined function.
    for (const llvm::Function& f : *mod) {
        if (!f.isDeclaration() && !f.hasUWTable()) {
            std::string fn_name = f.getName().str();
            std::string dumped = dump_failed_ir("missing_uwtable", fn_name, ir_copy);
            std::string suffix = dumped.empty() ? "" : (" (dumped to " + dumped + ")");
            return make_err("Invariant violation (Unknown #26): defined function @" + fn_name +
                            " is missing required `uwtable` attribute" + suffix);
        }
    }

    if (true) { // Always run post-O2 TSO barrier lowering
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
        {
            llvm::FunctionPassManager post_tso_fpm;
            post_tso_fpm.addPass(cross86::Cross86PostO2TsoLowerPass());
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(post_tso_fpm)));
        }
        mpm.run(*mod, mam);

        // Phase 0.2: Unconditional post-opt IR verification (fatal + .ll dump on failure).
        std::string ver_err;
        llvm::raw_string_ostream os(ver_err);
        if (llvm::verifyModule(*mod, &os)) {
            std::string post_ir;
            llvm::raw_string_ostream ir_os(post_ir);
            mod->print(ir_os, nullptr);
            std::string dumped = dump_failed_ir("post_opt", first_defined_fn_name(*mod), post_ir);
            std::string suffix = dumped.empty() ? "" : (" (dumped to " + dumped + ")");
            return make_err("Post-opt verifyModule failed: " + os.str() + suffix);
        }
    }

    // Re-assert `uwtable` survived optimization passes before backend codegen.
    for (const llvm::Function& f : *mod) {
        if (!f.isDeclaration() && !f.hasUWTable()) {
            std::string fn_name = f.getName().str();
            std::string post_ir;
            llvm::raw_string_ostream ir_os(post_ir);
            mod->print(ir_os, nullptr);
            std::string dumped = dump_failed_ir("post_opt_missing_uwtable", fn_name, post_ir);
            std::string suffix = dumped.empty() ? "" : (" (dumped to " + dumped + ")");
            return make_err("Post-opt invariant violation (Unknown #26): defined function @" + fn_name +
                            " lost `uwtable` attribute during optimization" + suffix);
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

    if (obj_buf.empty()) {
        return make_err("LLVM codegen produced a 0-byte object for triple=" + std::string(target_triple) +
                        " features=" + std::string(feat_str));
    }

    C86LlvmResult res{};
    res.ok = 1;
    res.obj_len = obj_buf.size();
    res.obj_data = static_cast<uint8_t*>(std::malloc(res.obj_len));
    if (!res.obj_data) {
        return make_err("malloc failed for emitted object buffer (" + std::to_string(res.obj_len) + " bytes)");
    }
    std::memcpy(res.obj_data, obj_buf.data(), res.obj_len);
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
