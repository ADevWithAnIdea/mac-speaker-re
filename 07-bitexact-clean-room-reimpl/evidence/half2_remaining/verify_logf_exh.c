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
    if (ax > 0x7f800000u) return x + x; /* check NaN behavior! */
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
    const double c2 = -0x1.00006000541aap-1;
    const double c3 =  0x1.55560a86fae9cp-2;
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

    /* Check special values first (NaN payload, +-0, -1, +-Inf, subnormals) */
    float sp[] = {0.0f, -0.0f, -1.0f, 1.0f, INFINITY, -INFINITY, NAN, u2f(0x7fc01234), u2f(0xffc01234), u2f(0x7fa01234), u2f(1)};
    printf("Special values:\n");
    for (int i = 0; i < (int)(sizeof(sp)/4); i++) {
        float ref = logf(sp[i]), cr = cr_logf(sp[i]);
        printf("  x=0x%08x: ref=0x%08x cr=0x%08x %s\n",
               f2u(sp[i]), f2u(ref), f2u(cr), f2u(ref)==f2u(cr) ? "OK" : "DIFF");
    }

    /* Exhaustive check over ALL 2^31 positive floats (0x00000000 .. 0x7fffffff)! */
    printf("Running EXHAUSTIVE check over ALL 2^31 positive float32 inputs...\n");
    uint64_t diffs = 0;
    for (uint32_t u = 0; u < 0x80000000u; u++) {
        float x = u2f(u);
        float ref = logf(x);
        float cr  = cr_logf(x);
        if (f2u(ref) != f2u(cr)) {
            if (diffs < 15)
                printf("  DIFF x=0x%08x (%a): ref=0x%08x cr=0x%08x\n", u, x, f2u(ref), f2u(cr));
            diffs++;
        }
    }
    printf("EXHAUSTIVE 2^31 positive floats RESULT: diffs = %llu / 2147483648\n", (unsigned long long)diffs);
    return 0;
}
