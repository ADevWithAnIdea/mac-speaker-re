#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));
    float bc[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c6), u2f(0x3c088946), u2f(0x3ab73ddc), u2f(0x394fd4b2) };

    printf("=== MISS DISTRIBUTION OF bc ACROSS [-0.34657, +0.34657] ===\n");
    uint64_t total_miss = 0;
    int shown = 0;
    for (int b = -7; b < 7; b++) {
        double xa = b * 0.0495, xb = (b + 1) * 0.0495;
        if (fabs(xa) < 0.001) xa = (xa >= 0) ? 0.001 : -0.001;
        if (fabs(xb) < 0.001) xb = (xb >= 0) ? 0.001 : -0.001;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        if (xa < 0) { uint32_t t = ua; ua = ub; ub = t; }
        uint64_t up = 0, dn = 0, tot = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float y = eval_p0(in[i], bc);
                if (f2u(y) != f2u(ym[i])) {
                    if (y > ym[i]) up++; else dn++;
                    total_miss++;
                    if (shown < 12 && fabs(in[i]) > 0.25f) {
                        printf("  miss r=0x%08x (%+.9f): got=0x%08x ref=0x%08x diff=%+d\n",
                               u + i, in[i], f2u(y), f2u(ym[i]), (int32_t)f2u(y) - (int32_t)f2u(ym[i]));
                        shown++;
                    }
                }
                tot++;
            }
        }
        printf("  [%+6.3f, %+6.3f]: up=%5llu dn=%5llu (tot=%8llu)\n", xa, xb, up, dn, tot);
    }
    printf("Total misses across ALL ~140M float32 in [-0.3465, +0.3465]: %llu\n", total_miss);

    // Also test what if vvexpm1f does:
    //   y = r + r2 * P(r) where P(r) is computed in DOUBLE or with c0 != 0.5 or degree 6!
    // Wait: check exact residuals of p0 with double poly on the same bins!
    printf("\n=== CHECKING IF c2..c7 ARE CLEAN NUMBERS OR IF THERE IS A c8 TERM ===\n");
    printf("  c2 = %.10g (1/2    = %.10g)\n", bc[0], 0.5);
    printf("  c3 = %.10g (1/6    = %.10g, diff=%+.3e)\n", bc[1], 1.0/6.0, bc[1] - 1.0/6.0);
    printf("  c4 = %.10g (1/24   = %.10g, diff=%+.3e)\n", bc[2], 1.0/24.0, bc[2] - 1.0/24.0);
    printf("  c5 = %.10g (1/120  = %.10g, diff=%+.3e)\n", bc[3], 1.0/120.0, bc[3] - 1.0/120.0);
    printf("  c6 = %.10g (1/720  = %.10g, diff=%+.3e)\n", bc[4], 1.0/720.0, bc[4] - 1.0/720.0);
    printf("  c7 = %.10g (1/5040 = %.10g, diff=%+.3e)\n", bc[5], 1.0/5040.0, bc[5] - 1.0/5040.0);

    // Check vvexpf(u) on [-0.34657, +0.34657] vs 1.0f + vvexpm1f(u)!
    printf("\n=== CHECKING vvexpf(u) vs 1.0f + vvexpm1f(u) ON k=0 ===\n");
    float *ye = malloc(CHUNK * sizeof(float));
    uint64_t de = 0, te = 0;
    for (uint32_t u = f2u(0.01f); u <= 0x3eb17218u; u += CHUNK) {
        int k = (0x3eb17218u - u + 1 < (uint32_t)CHUNK) ? (int)(0x3eb17218u - u + 1) : CHUNK;
        for (int i = 0; i < k; i++) in[i] = u2f(u + i);
        vvexpm1f(ym, in, &k);
        vvexpf(ye, in, &k);
        for (int i = 0; i < k; i++) {
            if (f2u(1.0f + ym[i]) != f2u(ye[i])) de++;
            te++;
        }
    }
    printf("  1.0f + vvexpm1f(u) vs vvexpf(u) on [0.01, ln2/2]: diffs = %llu / %llu (%.4f%%)\n",
           de, te, 100.0 * de / te);

    free(in); free(ym); free(ye);
    return 0;
}
