#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint64_t gpr[16]; // 0=RAX,1=RCX,2=RDX,3=RBX,4=RSP,5=RBP,6=RSI,7=RDI,8..15=R8..R15
    uint64_t nzcv;    // [31:28] = N,Z,C,V
    uint64_t gs_base; // simulated TEB pointer
    uint64_t pf;
    uint64_t af;
    uint64_t next_rip;
} MiniGuestState;

extern void c86_m1_inc_cf(MiniGuestState* s);
extern void c86_m1_div64(MiniGuestState* s);
extern void c86_m1_gs_teb(MiniGuestState* s);
extern void c86_m1_mem_tso_strict(MiniGuestState* s);
extern void c86_m1_mem_tso_relaxed(MiniGuestState* s);
extern void c86_m1_loop_flags(MiniGuestState* s);

int main(void) {
    printf("=== M1 LLVM-21 ARM64EC Live Execution Verification (Hangover 11.16) ===\n");
    int fails = 0;

    // 1. inc/dec CF preservation:
    //    stc; inc rax (0xffffffffffffffff -> 0, MUST preserve CF=1!); adc rdx, 0 (rdx += 1);
    //    clc; dec rax (0 -> 0xffffffffffffffff, MUST preserve CF=0!); adc rbx, 0 (rbx += 0); ret
    {
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gpr[0] = 0xffffffffffffffffULL; // RAX
        s.gpr[2] = 10;                    // RDX
        s.gpr[3] = 20;                    // RBX
        c86_m1_inc_cf(&s);
        int ok = (s.gpr[0] == 0xffffffffffffffffULL) && (s.gpr[2] == 11) && (s.gpr[3] == 20);
        printf("[1] inc/dec CF preservation: RAX=0x%llx RDX=%llu RBX=%llu -> %s\n",
               (unsigned long long)s.gpr[0], (unsigned long long)s.gpr[2],
               (unsigned long long)s.gpr[3], ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // 2. DIV 64-bit (ends_block split): 1000000007 / 13 = 76923077 rem 6
    {
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gpr[1] = 1000000007ULL; // RCX -> RAX
        s.gpr[8] = 13ULL;         // R8 divisor
        c86_m1_div64(&s);
        int ok = (s.gpr[0] == 76923077ULL) && (s.gpr[2] == 6ULL);
        printf("[2] DIV 64-bit (ends_block): Q=%llu R=%llu -> %s\n",
               (unsigned long long)s.gpr[0], (unsigned long long)s.gpr[2], ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // 3. GS:[0x30] TEB access
    {
        uint64_t fake_teb[16];
        memset(fake_teb, 0, sizeof(fake_teb));
        fake_teb[0x30 / 8] = 0x1122334455667788ULL;
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gs_base = (uint64_t)(uintptr_t)fake_teb;
        c86_m1_gs_teb(&s);
        int ok = (s.gpr[0] == 0x1122334455667788ULL);
        printf("[3] GS:[0x30] TEB read: RAX=0x%llx -> %s\n",
               (unsigned long long)s.gpr[0], ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // 4. Memory load+store (HasVolatileMetadata == false TSO strict: ldar/stlr)
    {
        uint64_t src = 0xCAFEBABE12345678ULL, dst = 0;
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gpr[1] = (uint64_t)(uintptr_t)&src;
        s.gpr[2] = (uint64_t)(uintptr_t)&dst;
        c86_m1_mem_tso_strict(&s);
        int ok = (s.gpr[0] == src) && (dst == src);
        printf("[4] Memory TSO strict (ldar/stlr): dst=0x%llx -> %s\n",
               (unsigned long long)dst, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // 5. Memory load+store (HasVolatileMetadata == true Relaxed: ldr/str)
    {
        uint64_t src = 0x0123456789ABCDEFULL, dst = 0;
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gpr[1] = (uint64_t)(uintptr_t)&src;
        s.gpr[2] = (uint64_t)(uintptr_t)&dst;
        c86_m1_mem_tso_relaxed(&s);
        int ok = (s.gpr[0] == src) && (dst == src);
        printf("[5] Memory TSO relaxed (ldr/str): dst=0x%llx -> %s\n",
               (unsigned long long)dst, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // 6. Loop with backedge flags: RAX=5, RCX=7, RDX=10 -> RAX = 5 + 7*10 = 75, RDX = 0
    {
        MiniGuestState s;
        memset(&s, 0, sizeof(s));
        s.gpr[0] = 5;
        s.gpr[1] = 7;
        s.gpr[2] = 10;
        c86_m1_loop_flags(&s);
        int ok = (s.gpr[0] == 75) && (s.gpr[2] == 0);
        printf("[6] Loop with backedge flags (O2 closed-form!): RAX=%llu RDX=%llu -> %s\n",
               (unsigned long long)s.gpr[0], (unsigned long long)s.gpr[2], ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    printf("=== RESULT: %d/6 PASSED ===\n", 6 - fails);
    fflush(stdout);
    return fails ? 1 : 0;
}
