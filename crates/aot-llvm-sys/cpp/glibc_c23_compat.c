// Compatibility shim for linking glibc >= 2.38 prebuilt static archives
// (third_party/prebuilts/llvm-21/lib/libLLVM*.a) on glibc 2.36 (Debian 12 Bookworm).
#include <features.h>
#if defined(__GLIBC__) && !__GLIBC_PREREQ(2, 38)

#include <ctype.h>
#include <stdlib.h>

static const char* maybe_strip_binary_prefix(const char* s, int* base) {
    const char* p = s;
    while (isspace((unsigned char)*p)) ++p;
    if (*p == '+' || *p == '-') ++p;
    if ((*base == 0 || *base == 2) && p[0] == '0' && (p[1] == 'b' || p[1] == 'B') &&
        (p[2] == '0' || p[2] == '1')) {
        // Note: preserves sign via caller fallback if needed; LLVM only uses base 10/16/0.
        *base = 2;
        return p + 2;
    }
    return NULL;
}

long __isoc23_strtol(const char* nptr, char** endptr, int base) {
    int b = base;
    const char* bin = maybe_strip_binary_prefix(nptr, &b);
    if (bin) {
        const char* p = nptr;
        while (isspace((unsigned char)*p)) ++p;
        long sign = (*p == '-') ? -1 : 1;
        return sign * strtol(bin, endptr, 2);
    }
    return strtol(nptr, endptr, base);
}

long long __isoc23_strtoll(const char* nptr, char** endptr, int base) {
    int b = base;
    const char* bin = maybe_strip_binary_prefix(nptr, &b);
    if (bin) {
        const char* p = nptr;
        while (isspace((unsigned char)*p)) ++p;
        long long sign = (*p == '-') ? -1 : 1;
        return sign * strtoll(bin, endptr, 2);
    }
    return strtoll(nptr, endptr, base);
}

unsigned long long __isoc23_strtoull(const char* nptr, char** endptr, int base) {
    int b = base;
    const char* bin = maybe_strip_binary_prefix(nptr, &b);
    if (bin) {
        const char* p = nptr;
        while (isspace((unsigned char)*p)) ++p;
        unsigned long long val = strtoull(bin, endptr, 2);
        return (*p == '-') ? (0ULL - val) : val;
    }
    return strtoull(nptr, endptr, base);
}

#endif
