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

    /* Test Bin 6 (c = 1.125, N = 65536 across [0x3f880000, 0x3f980000)) with:
     * - Different masks for T_hi (full 24-bit, or bottom k bits masked off for k=0..16)
     * - Different ways to combine T_hi, T_lo, rp, r5*c5
     * - Different r: (m-c)*invc, (m-c)/c, fma(m,invc,-1)
     */
    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f880000u + i * 16u);
    int n = N;
    vvlog2f(ys, xs, &n);

    float c = 1.125f;
    float invc = (float)(1.0 / 1.125);
    double log2c = log2(1.125);

    printf("Bin 6 (c = 1.125, N = %d): test T_hi mask bits k = 0..16:\n", N);
    for (int k = 0; k <= 16; k++) {
        uint32_t mask = (k == 0) ? 0xffffffffu : (~((1u << k) - 1u));
        float Thi = u2f(f2u((float)log2c) & mask);
        float Tlo = (float)(log2c - (double)Thi);

        /* Also test rounded-to-top-(24-k) bits */
        float Thi_r = u2f((f2u((float)log2c) + (k > 0 ? (1u << (k - 1)) : 0u)) & mask);
        float Tlo_r = (float)(log2c - (double)Thi_r);

        int d[8] = {0};
        for (int i = 0; i < N; i++) {
            float m = xs[i];
            float r = (m - c) * invc;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            uint32_t ref = f2u(ys[i]);

            /* 0: fmaf(r, p03, Tlo) + fmaf(r5, c5, Thi) */
            if (f2u(fmaf(r, p03, Tlo) + fmaf(r5, c5, Thi)) != ref) d[0]++;
            /* 1: (r * p03 + Tlo) + fmaf(r5, c5, Thi) */
            if (f2u((r * p03 + Tlo) + fmaf(r5, c5, Thi)) != ref) d[1]++;
            /* 2: fmaf(r, p03, Tlo_r) + fmaf(r5, c5, Thi_r) */
            if (f2u(fmaf(r, p03, Tlo_r) + fmaf(r5, c5, Thi_r)) != ref) d[2]++;
            /* 3: (r * p03 + Tlo_r) + fmaf(r5, c5, Thi_r) */
            if (f2u((r * p03 + Tlo_r) + fmaf(r5, c5, Thi_r)) != ref) d[3]++;
            /* 4: (r * p03 + fmaf(r5, c5, Tlo)) + Thi */
            if (f2u((r * p03 + fmaf(r5, c5, Tlo)) + Thi) != ref) d[4]++;
            /* 5: fmaf(r, p03, fmaf(r5, c5, Tlo)) + Thi */
            if (f2u(fmaf(r, p03, fmaf(r5, c5, Tlo)) + Thi) != ref) d[5]++;
            /* 6: (r * p03 + Thi) + fmaf(r5, c5, Tlo) */
            if (f2u((r * p03 + Thi) + fmaf(r5, c5, Tlo)) != ref) d[6]++;
            /* 7: fmaf(r5, c5, Tlo) + (r * p03 + Thi) (same as 6), try r = (m-c)/c with #0! */
            float rd = (m - c) / c;
            float rd2 = rd * rd, rd5 = (rd2 * rd2) * rd;
            float pd03 = fmaf(rd2, fmaf(rd, c4, c3), fmaf(rd, c2, c1));
            if (f2u(fmaf(rd, pd03, Tlo) + fmaf(rd5, c5, Thi)) != ref) d[7]++;
        }
        printf("  k=%2d: d0=%5d d1=%5d d2=%5d d3=%5d d4=%5d d5=%5d d6=%5d d7(div)=%5d\n",
               k, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
    }

    free(xs); free(ys);
    return 0;
}
