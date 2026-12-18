#include "llvm_bridge.h"

#include <cstdio>
#include <cstring>

static const char* kSampleIR = R"(
define dso_local i64 @c86_smoke_add_loop(i64 %a, i64 %b, i64 %n) local_unnamed_addr uwtable {
entry:
  %acc = alloca i64, align 8
  %i = alloca i64, align 8
  store i64 %a, ptr %acc, align 8
  store i64 0, ptr %i, align 8
  br label %loop

loop:
  %iv = load i64, ptr %i, align 8
  %cond = icmp slt i64 %iv, %n
  br i1 %cond, label %body, label %exit

body:
  %cur = load i64, ptr %acc, align 8
  %next = add i64 %cur, %b
  store i64 %next, ptr %acc, align 8
  %iv1 = add i64 %iv, 1
  store i64 %iv1, ptr %i, align 8
  br label %loop

exit:
  %res = load i64, ptr %acc, align 8
  ret i64 %res
}
)";

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <out.obj>\n", argv[0]);
        return 1;
    }
    const char* out_path = argv[1];
    C86LlvmResult r = c86_llvm_compile_ir(
        kSampleIR,
        std::strlen(kSampleIR),
        "arm64ec-pc-windows-msvc",
        "generic",
        "+lse",
        2
    );
    if (!r.ok) {
        std::fprintf(stderr, "ERROR: %s\n", r.error_msg ? r.error_msg : "(null)");
        c86_llvm_result_free(&r);
        return 1;
    }
    std::printf("SUCCESS: emitted %zu bytes of ARM64EC COFF .obj\n", r.obj_len);
    std::printf("--- Post-O2 IR ---\n%s\n", r.opt_ir ? r.opt_ir : "");
    FILE* f = std::fopen(out_path, "wb");
    if (!f) {
        std::perror("fopen");
        c86_llvm_result_free(&r);
        return 1;
    }
    std::fwrite(r.obj_data, 1, r.obj_len, f);
    std::fclose(f);
    c86_llvm_result_free(&r);
    return 0;
}
