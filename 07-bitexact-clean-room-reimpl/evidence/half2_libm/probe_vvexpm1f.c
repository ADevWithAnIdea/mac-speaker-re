#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *in2 = malloc(CHUNK * sizeof(float));
    float *yt = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // 1. Check vvtanhf(x) == vvexpm1f(2x)/(vvexpm1f(2x)+2) EXHAUSTIVELY over [0, 9.5]!
    printf("=== 1. CHECKING vvtanhf(x) == vvexpm1f(2x)/(vvexpm1f(2x)+2) EXHAUSTIVELY ===\n");
    uint64_t tot = 0, diffs = 0;
    int shown = 0;
    // Check from 0x00000000 to 0x41180000 (9.5f), stride 1 for [0x33000000..0x41180000] and stride 1000 below
    for (uint32_t u = 0x33000000u; u <= 0x41180000u; u += CHUNK) {
        int k = (0x41180000u - u + 1 < (uint32_t)CHUNK) ? (int)(0x41180000u - u + 1) : CHUNK;
        for (int i = 0; i < k; i++) { in[i] = u2f(u + i); in2[i] = 2.0f * in[i]; }
        vvtanhf(yt, in, &k);
        vvexpm1f(ym, in2, &k);
        for (int i = 0; i < k; i++) {
            float pred = ym[i] / (ym[i] + 2.0f);
            if (f2u(pred) != f2u(yt[i])) {
                diffs++;
                if (shown < 15) {
                    printf("  DIFF x=0x%08x (%.9g): pred=0x%08x got=0x%08x (ym=0x%08x)\n",
                           u + i, in[i], f2u(pred), f2u(yt[i]), f2u(ym[i]));
                    shown++;
                }
            }
            tot++;
        }
    }
    printf("  Total [0x33000000, 9.5f]: diffs = %llu / %llu\n", diffs, tot);

    // Also check tiny x < 0x33000000 and large x > 9.5f
    printf("  Checking tiny x < 0x33000000 (sample 65536) and large x in [9.5, Inf]...\n");
    uint64_t d_tiny = 0, d_large = 0;
    int k = CHUNK;
    for (int i = 0; i < k; i++) in[i] = u2f((uint32_t)i * (0x33000000u / CHUNK));
    vvtanhf(yt, in, &k);
    for (int i = 0; i < k; i++) if (f2u(yt[i]) != f2u(in[i])) d_tiny++;
    for (int i = 0; i < k; i++) in[i] = u2f(0x410aa123u + (uint32_t)i * ((0x7f800000u - 0x410aa123u) / CHUNK));
    vvtanhf(yt, in, &k);
    for (int i = 0; i < k; i++) if (f2u(yt[i]) != 0x3f800000u) d_large++;
    printf("  tiny != x: %llu / %d; large (>= 0x410aa123) != 1.0f: %llu / %d\n", d_tiny, k, d_large, k);

    // 2. Now SPECTROSCOPY of vvexpm1f(u) on [0, 3.0]!!
    printf("\n=== 2. VVEXPM1F(u) SPECTROSCOPY ON [0, 2.5] ===\n");
    for (int b = 0; b < 50; b++) {
        double xa = 0.05 * b, xb = xa + 0.05;
        if (b == 0) xa = 0.001;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        double sum_e = 0, min_e = 100, max_e = -100;
        uint64_t cnt = 0, d1 = 0, d2 = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int n = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int i = 0; i < n; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &n);
            for (int i = 0; i < n; i++) {
                double ref = expm1((double)in[i]);
                float rf = (float)ref;
                int eb = (int)((f2u(rf) >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double e = ((double)ym[i] - ref) / ulp;
                sum_e += e;
                if (e < min_e) min_e = e;
                if (e > max_e) max_e = e;
                int32_t du = abs((int32_t)f2u(ym[i]) - (int32_t)f2u(rf));
                if (du == 1) d1++; else if (du >= 2) d2++;
                cnt++;
            }
        }
        printf("  [%5.3f,%5.3f] (u/ln2=%5.3f): mean=%+7.4f min=%+7.4f max=%+7.4f d1=%5.2f%% d2=%5.2f%%\n",
               xa, xb, 0.5*(xa+xb)/0.69314718056, sum_e/cnt, min_e, max_e, 100.0*d1/cnt, 100.0*d2/cnt);
    }

    // 3. Check vvexpm1f(u) for TINY u (2^-26 to 2^-10)
    printf("\n=== 3. VVEXPM1F(u) TINY u ===\n");
    for (int e = -26; e <= -10; e++) {
        uint32_t u0e = f2u(ldexpf(1.0f, e));
        int n = 4096;
        for (int i = 0; i < n; i++) in[i] = u2f(u0e + i * 2048);
        vvexpm1f(ym, in, &n);
        int d = 0;
        for (int i = 0; i < n; i++) if (f2u(ym[i]) != f2u(in[i])) d++;
        printf("  u in [2^%+3d, 2^%+3d): diffs_vs_u = %4d / %d\n", e, e+1, d, n);
    }

    // 4. Print 10 consecutive values of vvexpm1f around u = 2^-23!
    printf("\n=== 4. VVEXPM1F(u) AROUND u = 2^-23 ===\n");
    {
        uint32_t u0 = f2u(ldexpf(1.0f, -23));
        int n = 16;
        for (int i = 0; i < n; i++) in[i] = u2f(u0 + i * 100000);
        vvexpm1f(ym, in, &n);
        for (int i = 0; i < n; i++) {
            printf("  u=0x%08x (%.9g): ym=0x%08x (%.9g) du=%+d\n",
                   f2u(in[i]), in[i], f2u(ym[i]), ym[i], (int32_t)f2u(ym[i]) - (int32_t)f2u(in[i]));
        }
    }

    free(in); free(in2); free(yt); free(ym);
    return 0;
}
