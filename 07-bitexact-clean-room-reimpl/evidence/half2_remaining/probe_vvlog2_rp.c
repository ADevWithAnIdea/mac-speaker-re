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

    /* 1. Check why e=1, -1, 2 had 365, 759, 165 diffs on Bin 5! */
    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int e = -1; e <= 2; e++) {
        if (e == 0) continue;
        for (int i = 0; i < N; i++) xs[i] = ldexpf(u2f(0x3f780000u + i * 16u), e);
        int n = N;
        vvlog2f(ys, xs, &n);
        int d_fma_r5 = 0, d_add_r5 = 0, d_r5_then_e = 0, d_two_sum = 0, d_no_r5 = 0;
        int shown = 0;
        for (int i = 0; i < N; i++) {
            float m = u2f(0x3f780000u + i * 16u);
            float r = m - 1.0f;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float rp = r * p03;
            uint32_t ref = f2u(ys[i]);

            float y0 = fmaf(r5, c5, rp + (float)e);
            float y1 = (rp + (float)e) + r5 * c5;
            float y2 = fmaf(r5, c5, rp) + (float)e;
            float y3 = rp + (float)e;
            /* TwoSum / Dekker: hi = e + rp; lo = (e - hi) + rp + r5*c5; y = hi + lo !! */
            float hi = (float)e + rp;
            float lo = fmaf(r5, c5, ((float)e - hi) + rp);
            float y4 = hi + lo;

            if (f2u(y0) != ref) {
                d_fma_r5++;
                if (e == 1 && shown < 8) {
                    printf("  e=1 diff m=0x%08x (r=%+.5f): vv2=0x%08x y0=0x%08x y2=0x%08x y3=0x%08x y4=0x%08x\n",
                           f2u(m), r, ref, f2u(y0), f2u(y2), f2u(y3), f2u(y4));
                    shown++;
                }
            }
            if (f2u(y1) != ref) d_add_r5++;
            if (f2u(y2) != ref) d_r5_then_e++;
            if (f2u(y3) != ref) d_no_r5++;
            if (f2u(y4) != ref) d_two_sum++;
        }
        printf("Bin 5 e=%+d: fma(r5,c5,rp+e)=%d  (rp+e)+r5*c5=%d  fma(r5,c5,rp)+e=%d  rp+e=%d  twosum=%d\n",
               e, d_fma_r5, d_add_r5, d_r5_then_e, d_no_r5, d_two_sum);
    }

    /* 2. Check Bin 6 (c = 1.125) and Bin 8 (c = 1.375) with rp + T and fma(r5, c5, rp + T) and TwoSum! */
    printf("\nBin 6 (c=1.125) and Bin 8 (c=1.375) with SEPARATE rp = r * p03:\n");
    uint32_t c_hex[2] = {0x3f900000u, 0x3fb00000u};
    uint32_t lo_hex[2] = {0x3f880000u, 0x3fa80000u};
    for (int bi = 0; bi < 2; bi++) {
        float c = u2f(c_hex[bi]);
        float invc = (float)(1.0 / (double)c);
        float Thi = (float)log2((double)c);
        float Tlo = (float)(log2((double)c) - (double)Thi);
        for (int i = 0; i < N; i++) xs[i] = u2f(lo_hex[bi] + i * 8u);
        int n = N;
        vvlog2f(ys, xs, &n);

        int d0=0, d1=0, d2=0, d3=0, d4=0;
        for (int i = 0; i < N; i++) {
            float m = xs[i];
            float r = (m - c) * invc;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float rp = r * p03;
            uint32_t ref = f2u(ys[i]);

            if (f2u(fmaf(r5, c5, rp + Thi)) != ref) d0++;
            if (f2u(fmaf(r5, c5, (rp + Tlo) + Thi)) != ref) d1++;
            if (f2u(fmaf(r5, c5, rp) + Thi) != ref) d2++;
            if (f2u((fmaf(r5, c5, rp) + Tlo) + Thi) != ref) d3++;
            float r_fma = fmaf(m, invc, -1.0f);
            float r2f = r_fma * r_fma, r5f = (r2f * r2f) * r_fma;
            float p03f = fmaf(r2f, fmaf(r_fma, c4, c3), fmaf(r_fma, c2, c1));
            float Ti = (float)(-log2((double)invc));
            float Tilo = (float)(-log2((double)invc) - (double)Ti);
            if (f2u(fmaf(r5f, c5, (r_fma * p03f + Tilo) + Ti)) != ref) d4++;
        }
        printf("  c=%.4f: fma(r5,c5,rp+Thi)=%d  (rp+Tlo)+Thi=%d  poly+Thi=%d  (poly+Tlo)+Thi=%d  fma_r+Tilo=%d\n",
               c, d0, d1, d2, d3, d4);
    }

    free(xs); free(ys);
    return 0;
}
