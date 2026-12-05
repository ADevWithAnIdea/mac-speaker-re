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

    /* For Bin 6 (m in [1.0625, 1.1875)), search invc around 0.891346 (0x3f642f00)
     * with T = (float)(-log2((double)invc)) and y = r*p03 + fmaf(r5, c5, T) where r = fmaf(m, invc, -1.0f)! */
    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    uint32_t bounds[10] = {
        0x3f3504f4u, 0x3f380000u, 0x3f480000u, 0x3f580000u, 0x3f680000u,
        0x3f780000u, 0x3f880000u, 0x3f980000u, 0x3fa80000u, 0x3fb504f4u
    };

    for (int bi = 0; bi < 9; bi++) {
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        int cnt = (int)((hi - lo) / 32u);
        for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i * 32u);
        vvlog2f(ys, xs, &cnt);

        /* Coarse search invc around 2 / (u2f(lo) + u2f(hi)) */
        double a = (double)u2f(lo), b = (double)u2f(hi);
        double inv_est = 0.5 * (1.0 / a + 1.0 / b);
        uint32_t u_est = f2u((float)inv_est);

        int best_d = cnt;
        uint32_t best_u = u_est;
        for (int delta = -200000; delta <= 200000; delta += 1000) {
            uint32_t u = u_est + delta;
            float invc = u2f(u);
            double log2_inv = -log2((double)invc);
            float Thi = (float)log2_inv;
            int d = 0;
            for (int i = 0; i < cnt; i += 8) {
                float m = xs[i];
                float r = fmaf(m, invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, Thi);
                if (f2u(y) != f2u(ys[i])) { d++; if (d >= best_d) break; }
            }
            if (d < best_d) { best_d = d; best_u = u; }
        }
        /* Fine search +-2000 step 10, then +-20 step 1 */
        int bd2 = cnt;
        uint32_t bu2 = best_u;
        for (int delta = -2000; delta <= 2000; delta += 20) {
            uint32_t u = best_u + delta;
            float invc = u2f(u);
            float Thi = (float)(-log2((double)invc));
            int d = 0;
            for (int i = 0; i < cnt; i += 2) {
                float m = xs[i];
                float r = fmaf(m, invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, Thi);
                if (f2u(y) != f2u(ys[i])) { d++; if (d >= bd2) break; }
            }
            if (d < bd2) { bd2 = d; bu2 = u; }
        }
        int bd3 = cnt;
        uint32_t bu3 = bu2;
        for (int delta = -25; delta <= 25; delta++) {
            uint32_t u = bu2 + delta;
            float invc = u2f(u);
            float Thi = (float)(-log2((double)invc));
            int d = 0;
            for (int i = 0; i < cnt; i++) {
                float m = xs[i];
                float r = fmaf(m, invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, Thi);
                if (f2u(y) != f2u(ys[i])) { d++; if (d >= bd3) break; }
            }
            if (d < bd3) { bd3 = d; bu3 = u; }
        }
        float invc = u2f(bu3);
        double l2 = -log2((double)invc);
        printf("Bin %d [0x%08x..0x%08x]: invc=0x%08x (%.8f, 1/invc=%.8f) T=0x%08x (exact-T=%+.3e) diffs=%d / %d\n",
               bi, lo, hi, bu3, invc, 1.0/(double)invc, f2u((float)l2), l2 - (double)(float)l2, bd3, cnt);
    }

    free(xs); free(ys);
    return 0;
}
