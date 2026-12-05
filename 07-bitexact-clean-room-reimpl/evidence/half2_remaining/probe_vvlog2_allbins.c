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

    /* Test all 9 sub-intervals of [0x3f3504f4, 0x3fb504f4) with centers:
     * 0: 0x3f300000 (11/16) -> [0x3f3504f4, 0x3f380000)
     * 1: 0x3f400000 (12/16) -> [0x3f380000, 0x3f480000)
     * 2: 0x3f500000 (13/16) -> [0x3f480000, 0x3f580000)
     * 3: 0x3f600000 (14/16) -> [0x3f580000, 0x3f680000)
     * 4: 0x3f700000 (15/16) -> [0x3f680000, 0x3f780000)
     * 5: 0x3f800000 ( 8/ 8) -> [0x3f780000, 0x3f880000)
     * 6: 0x3f900000 ( 9/ 8) -> [0x3f880000, 0x3f980000)
     * 7: 0x3fa00000 (10/ 8) -> [0x3f980000, 0x3fa80000)
     * 8: 0x3fb00000 (11/ 8) -> [0x3fa80000, 0x3fb504f4)
     */
    uint32_t bounds[10] = {
        0x3f3504f4u, 0x3f380000u, 0x3f480000u, 0x3f580000u, 0x3f680000u,
        0x3f780000u, 0x3f880000u, 0x3f980000u, 0x3fa80000u, 0x3fb504f4u
    };
    uint32_t centers[9] = {
        0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
        0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u
    };

    float *xs = malloc(1048576 * 4), *ys = malloc(1048576 * 4);
    for (int bi = 0; bi < 9; bi++) {
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        int cnt = (int)(hi - lo);
        for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i);
        vvlog2f(ys, xs, &cnt);

        float c = u2f(centers[bi]);
        float invc = (float)(1.0 / (double)c);
        float T = (float)log2((double)c);

        /* Test 4 ways to compute r:
         * 0: fmaf(m, invc, -1.0f)
         * 1: (m - c) * invc
         * 2: (m - c) / c
         * 3: m * invc - 1.0f
         */
        int dr[4] = {0};
        for (int i = 0; i < cnt; i++) {
            float m = xs[i];
            float rs[4];
            rs[0] = fmaf(m, invc, -1.0f);
            rs[1] = (m - c) * invc;
            rs[2] = (m - c) / c;
            rs[3] = m * invc - 1.0f;
            uint32_t ref = f2u(ys[i]);
            for (int k = 0; k < 4; k++) {
                float r = rs[k];
                float r2 = r * r, r5 = (r2 * r2) * r;
                float t0 = fmaf(r, fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1)), T);
                float y = fmaf(r5, c5, t0);
                if (f2u(y) != ref) dr[k]++;
            }
        }
        printf("Bin %d (c=0x%08x=%.4f, T=0x%08x, invc=0x%08x, N=%7d): fma=%6d (m-c)*invc=%6d (m-c)/c=%6d m*invc-1=%6d\n",
               bi, centers[bi], c, f2u(T), f2u(invc), cnt, dr[0], dr[1], dr[2], dr[3]);
    }

    /* Check e != 0 for bin 0 (c = 1.0) and bin 6 (c = 1.125) across e = -126, -1, 1, 2, 10, 127! */
    printf("\nCheck e != 0 combination order on bin 5 (c=1.0) and bin 6 (c=1.125):\n");
    int es[] = {-126, -10, -1, 1, 2, 10, 127};
    for (int ei = 0; ei < 7; ei++) {
        int e = es[ei];
        int cnt = 65536;
        for (int i = 0; i < cnt; i++) xs[i] = ldexpf(u2f(0x3f880000u + i * 16u), e);
        vvlog2f(ys, xs, &cnt);

        float c = 1.125f;
        float invc = (float)(1.0 / 1.125);
        float T = (float)log2(1.125);
        float T_lo = (float)(log2(1.125) - (double)T);
        int d_add_first = 0, d_add_after_t0 = 0, d_add_after_r5 = 0, d_tlo = 0;
        for (int i = 0; i < cnt; i++) {
            float m = u2f(0x3f880000u + i * 16u);
            float r = fmaf(m, invc, -1.0f);
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            uint32_t ref = f2u(ys[i]);

            /* 0: fmaf(r5, c5, fmaf(r, p03, (float)e + T)) */
            float y0 = fmaf(r5, c5, fmaf(r, p03, (float)e + T));
            /* 1: fmaf(r5, c5, fmaf(r, p03, T) + (float)e) */
            float y1 = fmaf(r5, c5, fmaf(r, p03, T) + (float)e);
            /* 2: fmaf(r5, c5, fmaf(r, p03, T)) + (float)e */
            float y2 = fmaf(r5, c5, fmaf(r, p03, T)) + (float)e;
            /* 3: with T_lo */
            float y3 = fmaf(r5, c5, fmaf(r, p03, ((float)e + T) + T_lo));

            if (f2u(y0) != ref) d_add_first++;
            if (f2u(y1) != ref) d_add_after_t0++;
            if (f2u(y2) != ref) d_add_after_r5++;
            if (f2u(y3) != ref) d_tlo++;
        }
        printf("  e=%4d: fma(r,p,e+T)=%5d  fma(r,p,T)+e=%5d  after_r5=%5d  with_Tlo=%5d\n",
               e, d_add_first, d_add_after_t0, d_add_after_r5, d_tlo);
    }

    free(xs); free(ys);
    return 0;
}
