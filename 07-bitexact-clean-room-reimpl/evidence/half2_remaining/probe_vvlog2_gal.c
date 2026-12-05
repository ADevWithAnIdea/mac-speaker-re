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

    /* Find exact Gal-accurate-table (invc[j], T[j]) for all 9 sub-intervals!
     * For each bin, scan EVERY uint32_t u within +-0x80000 of 1/center and check those with
     * small |-log2(u2f(u)) - (float)(-log2(u2f(u)))| < 5e-11 (or test on 16 probe points fast!). */
    uint32_t bounds[10] = {
        0x3f3504f4u, 0x3f380000u, 0x3f480000u, 0x3f580000u, 0x3f680000u,
        0x3f780000u, 0x3f880000u, 0x3f980000u, 0x3fa80000u, 0x3fb504f4u
    };

    float *xs = malloc(1048576 * 4), *ys = malloc(1048576 * 4);
    for (int bi = 0; bi < 9; bi++) {
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        /* Pick 64 test points across the bin */
        float tx[64], ty[64];
        int nt = 64;
        for (int i = 0; i < nt; i++) tx[i] = u2f(lo + (uint32_t)((uint64_t)i * (hi - lo - 1) / (nt - 1)));
        vvlog2f(ty, tx, &nt);

        double a = (double)u2f(lo), b = (double)u2f(hi);
        double inv_est = 0.5 * (1.0 / a + 1.0 / b);
        uint32_t u_est = f2u((float)inv_est);
        uint32_t u_lo = u_est - 0x40000u;
        uint32_t u_hi = u_est + 0x40000u;
        if (bi == 5) { u_lo = 0x3f800000u; u_hi = 0x3f800000u; }

        int best_d = 65;
        uint32_t best_u = 0;
        for (uint32_t u = u_lo; u <= u_hi; u++) {
            float invc = u2f(u);
            double l2 = -log2((double)invc);
            float T = (float)l2;
            /* Fast filter on first 4 points */
            int ok = 1;
            for (int i = 0; i < 4; i++) {
                float r = fmaf(tx[i], invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != f2u(ty[i])) { ok = 0; break; }
            }
            if (!ok) continue;
            int d = 0;
            for (int i = 0; i < nt; i++) {
                float r = fmaf(tx[i], invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != f2u(ty[i])) d++;
            }
            if (d < best_d) { best_d = d; best_u = u; if (d == 0) break; }
        }

        /* Verify across ALL floats in this bin! */
        int cnt = (int)(hi - lo);
        for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i);
        vvlog2f(ys, xs, &cnt);

        float invc = u2f(best_u);
        double l2 = -log2((double)invc);
        float T = (float)l2;
        int full_d = 0;
        for (int i = 0; i < cnt; i++) {
            float r = fmaf(xs[i], invc, -1.0f);
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float y = r * p03 + fmaf(r5, c5, T);
            if (f2u(y) != f2u(ys[i])) full_d++;
        }
        printf("Bin %d [0x%08x..0x%08x]: invc=0x%08x (%.8f) T=0x%08x (|Tlo|=%.3e) FULL DIFFS = %d / %d\n",
               bi, lo, hi, best_u, invc, f2u(T), fabs(l2 - (double)T), full_d, cnt);
    }

    free(xs); free(ys);
    return 0;
}
