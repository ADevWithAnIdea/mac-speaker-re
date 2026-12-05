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
    // 1. Test black-box hypotheses comparing vvtanhf to vvexpf, vvexpm1f, vvsinhf/vvcoshf, expf, expm1f!
    const int N = 100000;
    float *x = malloc(N * sizeof(float));
    float *x2 = malloc(N * sizeof(float));
    float *xm2 = malloc(N * sizeof(float));
    float *yt = malloc(N * sizeof(float));
    float *ye = malloc(N * sizeof(float));
    float *yem = malloc(N * sizeof(float));
    float *ym1 = malloc(N * sizeof(float));
    float *ysh = malloc(N * sizeof(float));
    float *ych = malloc(N * sizeof(float));

    // Sample across [0.001, 8.6]
    uint32_t u0 = f2u(0.001f), u1 = f2u(8.6f);
    uint32_t step = (u1 - u0) / N;
    for (int i = 0; i < N; i++) {
        x[i] = u2f(u0 + i * step);
        x2[i] = 2.0f * x[i];
        xm2[i] = -2.0f * x[i];
    }
    int n = N;
    vvtanhf(yt, x, &n);
    vvexpf(ye, x2, &n);
    vvexpf(yem, xm2, &n);
    vvexpm1f(ym1, x2, &n);
    vvsinhf(ysh, x, &n);
    vvcoshf(ych, x, &n);

    uint64_t d_e1 = 0, d_e2 = 0, d_em1 = 0, d_em2 = 0, d_m1 = 0, d_sc = 0, d_m1_alt = 0;
    uint64_t d_e1_hi = 0, d_e2_hi = 0, d_em1_hi = 0, d_m1_lo = 0, d_sc_lo = 0, d_sc_hi = 0;
    uint64_t n_lo = 0, n_hi = 0;
    for (int i = 0; i < N; i++) {
        uint32_t ref = f2u(yt[i]);
        float c_e1 = (ye[i] - 1.0f) / (ye[i] + 1.0f);
        float c_e2 = 1.0f - 2.0f / (ye[i] + 1.0f);
        float c_em1 = (1.0f - yem[i]) / (1.0f + yem[i]);
        float c_em2 = 1.0f - 2.0f * yem[i] / (1.0f + yem[i]);
        float c_m1 = ym1[i] / (ym1[i] + 2.0f);
        float c_m1_alt = 1.0f - 2.0f / (ym1[i] + 2.0f);
        float c_sc = ysh[i] / ych[i];
        if (f2u(c_e1) != ref) d_e1++;
        if (f2u(c_e2) != ref) d_e2++;
        if (f2u(c_em1) != ref) d_em1++;
        if (f2u(c_em2) != ref) d_em2++;
        if (f2u(c_m1) != ref) d_m1++;
        if (f2u(c_m1_alt) != ref) d_m1_alt++;
        if (f2u(c_sc) != ref) d_sc++;
        if (x[i] < 0.7f) {
            n_lo++;
            if (f2u(c_m1) != ref) d_m1_lo++;
            if (f2u(c_sc) != ref) d_sc_lo++;
        } else {
            n_hi++;
            if (f2u(c_e1) != ref) d_e1_hi++;
            if (f2u(c_e2) != ref) d_e2_hi++;
            if (f2u(c_em1) != ref) d_em1_hi++;
            if (f2u(c_sc) != ref) d_sc_hi++;
        }
    }
    printf("=== VVTANHF BLACK-BOX IDENTITY CHECK (N=%d) ===\n", N);
    printf("  (vvexpf(2x)-1)/(vvexpf(2x)+1):  diffs = %llu (x>=0.7: %llu/%llu)\n", d_e1, d_e1_hi, n_hi);
    printf("  1 - 2/(vvexpf(2x)+1):           diffs = %llu (x>=0.7: %llu/%llu)\n", d_e2, d_e2_hi, n_hi);
    printf("  (1-vvexpf(-2x))/(1+vvexpf(-2x)):diffs = %llu (x>=0.7: %llu/%llu)\n", d_em1, d_em1_hi, n_hi);
    printf("  1 - 2*e^-2x/(1+e^-2x):          diffs = %llu\n", d_em2);
    printf("  vvexpm1f(2x)/(vvexpm1f(2x)+2):  diffs = %llu (x<0.7: %llu/%llu)\n", d_m1, d_m1_lo, n_lo);
    printf("  1 - 2/(vvexpm1f(2x)+2):         diffs = %llu\n", d_m1_alt);
    printf("  vvsinhf(x)/vvcoshf(x):          diffs = %llu (x<0.7: %llu/%llu, x>=0.7: %llu/%llu)\n", d_sc, d_sc_lo, n_lo, d_sc_hi, n_hi);

    // 2. Also check exact transition points around 0.96..1.05, 0.68..0.72, 0.24..0.28, 0.14..0.18!
    double zones[][2] = {{0.14, 0.19}, {0.24, 0.28}, {0.68, 0.72}, {0.95, 1.06}};
    for (int zi = 0; zi < 4; zi++) {
        printf("\n=== ZOOM [%.3f, %.3f] ===\n", zones[zi][0], zones[zi][1]);
        for (int b = 0; b < 20; b++) {
            double xa = zones[zi][0] + (zones[zi][1] - zones[zi][0]) * b / 20;
            double xb = zones[zi][0] + (zones[zi][1] - zones[zi][0]) * (b + 1) / 20;
            uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
            int k = (int)(ub - ua);
            if (k > N) k = N;
            for (int i = 0; i < k; i++) x[i] = u2f(ua + i);
            vvtanhf(yt, x, &k);
            double mx = 0, mn = 0; uint64_t d1 = 0, d2 = 0;
            for (int i = 0; i < k; i++) {
                double ref = tanh((double)x[i]);
                float rf = (float)ref;
                int eb = (int)((f2u(rf) >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double e = ((double)yt[i] - ref) / ulp;
                if (e > mx) mx = e;
                if (e < mn) mn = e;
                int32_t du = abs((int32_t)f2u(yt[i]) - (int32_t)f2u(rf));
                if (du == 1) d1++; else if (du >= 2) d2++;
            }
            printf("  [%.5f, %.5f]: min=%+7.4f max=%+7.4f d1=%5.2f%% d2=%5.2f%%\n",
                   xa, xb, mn, mx, 100.0*d1/k, 100.0*d2/k);
        }
    }

    // 3. Check vvexpf(-2x) vs (float)exp(-2x) AND check why vvtanhf(x) != x at 0x333504f4!
    printf("\n=== CHECKING 2^-25..2^-21 ANOMALY IN VVTANHF ===\n");
    for (int e = -26; e <= -10; e++) {
        uint32_t u0e = f2u(ldexpf(1.0f, e));
        int k = 4096;
        for (int i = 0; i < k; i++) x[i] = u2f(u0e + i * 2048);
        vvtanhf(yt, x, &k);
        int diffs = 0;
        for (int i = 0; i < k; i++) if (f2u(yt[i]) != f2u(x[i])) diffs++;
        printf("  exp 2^%+3d (%.3e): diffs_vs_x = %4d / %d\n", e, ldexpf(1.0f, e), diffs, k);
    }

    free(x); free(x2); free(xm2); free(yt); free(ye); free(yem); free(ym1); free(ysh); free(ych);
    return 0;
}
