#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    const float c1 = u2f(0x3fb8aa3bu);
    const float c2 = u2f(0xbf38aa2du);
    const float c3 = u2f(0x3ef63993u);
    const float c4 = u2f(0xbeb92e1du);
    const float c5 = u2f(0x3e920aa6u);

    /* 1. Test Bin 5 (c = 1.0, T = 0) with e = -126, -10, -1, 0, 1, 2, 10, 127! */
    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    int es[] = {-126, -10, -1, 0, 1, 2, 10, 127};
    printf("1. Bin 5 (c = 1.0) with e != 0:\n");
    for (int ei = 0; ei < 8; ei++) {
        int e = es[ei];
        for (int i = 0; i < N; i++) xs[i] = ldexpf(u2f(0x3f780000u + i * 16u), e);
        int n = N;
        vvlog2f(ys, xs, &n);
        int d0=0, d1=0, d2=0, d3=0;
        for (int i = 0; i < N; i++) {
            float m = u2f(0x3f780000u + i * 16u);
            float r = m - 1.0f;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            uint32_t ref = f2u(ys[i]);
            /* 0: fmaf(r5, c5, fmaf(r, p03, (float)e)) */
            if (f2u(fmaf(r5, c5, fmaf(r, p03, (float)e))) != ref) d0++;
            /* 1: fmaf(r5, c5, r * p03) + (float)e */
            if (f2u(fmaf(r5, c5, r * p03) + (float)e) != ref) d1++;
            /* 2: fmaf(r, p03, fmaf(r5, c5, (float)e)) */
            if (f2u(fmaf(r, p03, fmaf(r5, c5, (float)e))) != ref) d2++;
            /* 3: (float)e + fmaf(r5, c5, r * p03) -> same as 1; try fmaf(r5, c5, r * p03 + (float)e) */
            if (f2u(fmaf(r5, c5, r * p03 + (float)e)) != ref) d3++;
        }
        printf("  e=%4d: fma(r5,c5,fma(r,p03,e))=%5d  poly+e=%5d  fma(r,p03,fma(r5,c5,e))=%5d  fma(r5,c5,r*p03+e)=%5d\n",
               e, d0, d1, d2, d3);
    }

    /* 2. Test Bin 8 (c = 1.375) and Bin 6 (c = 1.125) with T_hi + T_lo and different r! */
    printf("\n2. Bin 6 (c = 1.125) and Bin 8 (c = 1.375) with T_hi, T_lo, and invc variants:\n");
    uint32_t c_hex[2] = {0x3f900000u, 0x3fb00000u};
    uint32_t lo_hex[2] = {0x3f880000u, 0x3fa80000u};
    for (int bi = 0; bi < 2; bi++) {
        float c = u2f(c_hex[bi]);
        float invc = (float)(1.0 / (double)c);
        double log2c = log2((double)c);
        float Thi = (float)log2c;
        float Tlo = (float)(log2c - (double)Thi);
        /* Also test exact -log2(invc) as Thi/Tlo! */
        double log2_invc = -log2((double)invc);
        float Ti_hi = (float)log2_invc;
        float Ti_lo = (float)(log2_invc - (double)Ti_hi);

        for (int i = 0; i < N; i++) xs[i] = u2f(lo_hex[bi] + i * 8u);
        int n = N;
        vvlog2f(ys, xs, &n);

        int d[12] = {0};
        for (int i = 0; i < N; i++) {
            float m = xs[i];
            float r_sub = (m - c) * invc;
            float r_div = (m - c) / c;
            float r_fma = fmaf(m, invc, -1.0f);
            uint32_t ref = f2u(ys[i]);

            /* Test combos of (r_sub, r_div, r_fma) x (T_hi + T_lo orders) */
            float rs[3] = {r_sub, r_div, r_fma};
            for (int ri = 0; ri < 3; ri++) {
                float r = rs[ri];
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float th = (ri == 2) ? Ti_hi : Thi;
                float tl = (ri == 2) ? Ti_lo : Tlo;

                /* 0: fmaf(r5, c5, fmaf(r, p03, tl)) + th */
                if (f2u(fmaf(r5, c5, fmaf(r, p03, tl)) + th) != ref) d[ri*4 + 0]++;
                /* 1: fmaf(r5, c5, fmaf(r, p03, th) + tl) */
                if (f2u(fmaf(r5, c5, fmaf(r, p03, th) + tl)) != ref) d[ri*4 + 1]++;
                /* 2: fmaf(r5, c5, fmaf(r, p03, th)) + tl */
                if (f2u(fmaf(r5, c5, fmaf(r, p03, th)) + tl) != ref) d[ri*4 + 2]++;
                /* 3: fmaf(r5, c5, fmaf(r, p03, th)) (no tl) */
                if (f2u(fmaf(r5, c5, fmaf(r, p03, th))) != ref) d[ri*4 + 3]++;
            }
        }
        printf("  c=%.4f (invc=0x%08x, Thi=0x%08x, Tlo=%+.3e, Ti_hi=0x%08x, Ti_lo=%+.3e):\n",
               c, f2u(invc), f2u(Thi), Tlo, f2u(Ti_hi), Ti_lo);
        const char *rnames[3] = {"(m-c)*invc", "(m-c)/c   ", "fma(m,i,-1)"};
        for (int ri = 0; ri < 3; ri++) {
            printf("    %s: fma(r,p,tl)+th=%5d  fma+tl=%5d  after_r5+tl=%5d  no_tl=%5d\n",
                   rnames[ri], d[ri*4+0], d[ri*4+1], d[ri*4+2], d[ri*4+3]);
        }
    }

    free(xs); free(ys);
    return 0;
}
