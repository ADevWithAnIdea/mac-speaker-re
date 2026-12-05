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

    /* 1. Test Bin 5 (c = 1.0) across ALL e = -126, -10, -2, -1, 0, 1, 2, 10, 127! */
    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    int es[] = {-126, -10, -2, -1, 0, 1, 2, 10, 127};
    printf("1. Bin 5 (c = 1.0): test rp + fmaf(r5, c5, (float)e) AND fmaf(r, p03, fmaf(r5, c5, e)):\n");
    for (int ei = 0; ei < 9; ei++) {
        int e = es[ei];
        for (int i = 0; i < N; i++) xs[i] = ldexpf(u2f(0x3f780000u + i * 16u), e);
        int n = N;
        vvlog2f(ys, xs, &n);
        int d_add = 0, d_fma = 0;
        for (int i = 0; i < N; i++) {
            float m = u2f(0x3f780000u + i * 16u);
            float r = m - 1.0f;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float base = fmaf(r5, c5, (float)e);
            if (f2u(r * p03 + base) != f2u(ys[i])) d_add++;
            if (f2u(fmaf(r, p03, base)) != f2u(ys[i])) d_fma++;
        }
        printf("  e=%4d: rp + fma(r5,c5,e) = %5d   fma(r,p03,fma(r5,c5,e)) = %5d\n", e, d_add, d_fma);
    }

    /* 2. Test ALL 9 bins in [sqrt(2)/2, sqrt(2)) with rp + fmaf(r5, c5, T) AND check how r and T are defined! */
    printf("\n2. All 9 bins (e=0): test rp + fmaf(r5, c5, T) with (m-c)*invc, (m-c)/c, fma(m,invc,-1):\n");
    uint32_t bounds[10] = {
        0x3f3504f4u, 0x3f380000u, 0x3f480000u, 0x3f580000u, 0x3f680000u,
        0x3f780000u, 0x3f880000u, 0x3f980000u, 0x3fa80000u, 0x3fb504f4u
    };
    uint32_t centers[9] = {
        0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
        0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u
    };
    for (int bi = 0; bi < 9; bi++) {
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        int cnt = (int)((hi - lo) / 16u);
        for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i * 16u);
        vvlog2f(ys, xs, &cnt);

        float c = u2f(centers[bi]);
        float invc = (float)(1.0 / (double)c);
        float T = (float)log2((double)c);
        int d_sub = 0, d_div = 0, d_fma = 0, d_sub_f = 0;
        for (int i = 0; i < cnt; i++) {
            float m = xs[i];
            float rs[3] = {(m - c) * invc, (m - c) / c, fmaf(m, invc, -1.0f)};
            uint32_t ref = f2u(ys[i]);
            for (int k = 0; k < 3; k++) {
                float r = rs[k], r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != ref) { if (k==0) d_sub++; else if (k==1) d_div++; else d_fma++; }
            }
            /* Also test fmaf(r, p03, fmaf(r5, c5, T)) */
            float r = rs[0], r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            if (f2u(fmaf(r, p03, fmaf(r5, c5, T))) != ref) d_sub_f++;
        }
        printf("  Bin %d (c=%.4f, N=%5d): (m-c)*invc=%5d  (m-c)/c=%5d  fma(m,i,-1)=%5d  outer_fma=%5d\n",
               bi, c, cnt, d_sub, d_div, d_fma, d_sub_f);
    }

    free(xs); free(ys);
    return 0;
}
