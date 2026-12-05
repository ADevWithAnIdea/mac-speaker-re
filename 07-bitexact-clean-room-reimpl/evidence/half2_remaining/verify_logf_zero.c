#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static double INVC[129];
static double LOGT[129];

static inline float cr_logf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return -INFINITY;
    if (ax > 0x7f800000u) return x;
    if (ux >= 0x80000000u) return u2f(0x7fc00000u);
    if (ux == 0x7f800000u) return INFINITY;

    int e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = f2u(x);
        e = -24;
    }
    e += (int)(ux >> 23) - 127;
    uint32_t mant = ux & 0x007fffffu;
    int j = (int)((mant + 0x00008000u) >> 16);
    double m = (double)u2f(0x3f800000u | mant);
    if (j == 128) {
        j = 0;
        e += 1;
        m *= 0.5;
    }
    double r = fma(m, INVC[j], -1.0);
    const double c1 =  0x1.fffffffff6c3ap-1;
    const double c2 = -0x1.0000600200000p-1; /* -0.5000028612558... */
    const double c3 =  0x1.5556160000000p-2; /* +0.3333362042904... */
    const double LN2 = 0x1.62e42fefa39efp-1;

    double poly = r * fma(r, fma(r, c3, c2), c1);
    double y = fma((double)e, LN2, LOGT[j] + poly);
    return (float)y;
}

int main(void) {
    for (int j = 0; j <= 128; j++) {
        double cj = 1.0 + (double)j * 0x1.0p-7;
        INVC[j] = 1.0 / cj;
        LOGT[j] = log(cj);
    }

    uint64_t diffs = 0;
    for (uint64_t u = 0; u < 0x100000000ULL; u++) {
        float x = u2f((uint32_t)u);
        float ref = logf(x);
        float cr  = cr_logf(x);
        if (f2u(ref) != f2u(cr)) {
            if (diffs < 15)
                printf("  DIFF x=0x%08x: ref=0x%08x cr=0x%08x\n", (uint32_t)u, f2u(ref), f2u(cr));
            diffs++;
        }
    }
    printf("EXHAUSTIVE 2^32 cr_logf RESULT: diffs = %llu / 4294967296\n", (unsigned long long)diffs);
    return diffs ? 1 : 0;
}
