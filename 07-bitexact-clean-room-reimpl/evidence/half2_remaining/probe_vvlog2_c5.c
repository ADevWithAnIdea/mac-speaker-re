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
    const float c3 = u2f(0x3ef638b0u);
    const float c4 = u2f(0xbeb8f450u);

    /* 1. Print (vv2 - t0) / r^5 across [-0.03125, +0.0625] */
    printf("Measure (vv2 - t0) and (vv2 - t0)/r^5 across bin 0:\n");
    for (int k = -10; k <= 20; k++) {
        if (k >= -4 && k <= 4) continue;
        float m = 1.0f + k * 0.003f;
        uint32_t u0 = f2u(m);
        float xs[256], ys[256];
        int n = 256;
        for (int i = 0; i < n; i++) xs[i] = u2f(u0 + i);
        vvlog2f(ys, xs, &n);
        double s = 0;
        for (int i = 0; i < n; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            s += (double)ys[i] - (double)t0;
        }
        double avg = s / n;
        double r = (double)u2f(u0 + 128) - 1.0;
        printf("  r=%+8.5f: avg(vv2-t0)=%+11.4e  /r^5=%+8.4f  exact(log2-t0)/r^5=%+8.4f\n",
               r, avg, avg / pow(r, 5),
               (log2(1.0 + r) - (double)(r * fmaf(r*r, fmaf(r, c4, c3), fmaf(r, c2, c1)))) / pow(r, 5));
    }

    /* 2. Sweep c5 (and c6) for fmaf(r5, c5, t0) AND fmaf(r5, fmaf(r, c6, c5), t0) AND t0 + r4*(r*c5) on bin 0! */
    const int N = 32768;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f780000u + i * 32u);
    int n = N;
    vvlog2f(ys, xs, &n);

    int bd_c5 = N;
    uint32_t bc5 = 0;
    for (int d5 = -1000000; d5 <= 1000000; d5 += 2000) {
        uint32_t u5 = 0x3e93ba2fu + d5;
        float c5 = u2f(u5);
        int d = 0;
        for (int i = 0; i < N; i += 4) {
            float r = xs[i] - 1.0f;
            float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            if (f2u(fmaf(r5, c5, t0)) != f2u(ys[i])) d++;
        }
        if (d < bd_c5) { bd_c5 = d; bc5 = u5; }
    }
    printf("\nSweep c5 alone (fmaf(r5, c5, t0)): best c5=0x%08x (%a = %.7f) diffs=%d / %d\n",
           bc5, u2f(bc5), u2f(bc5), bd_c5, N/4);

    /* Wait: WHAT IF r5 is NOT added to t0 — what if it's fmaf(r5, c5, ...) with DIFFERENT r^4/r^5/c4/c5?!
     * Check diffs of best c5 across buckets! */
    float c5 = u2f(bc5);
    printf("Diffs of fmaf(r5, best_c5, t0) across [0.96875, 1.0625) in 16 buckets:\n");
    for (int b = 0; b < 16; b++) {
        int d = 0, s0 = b * (N/16), s1 = (b + 1) * (N/16);
        double se = 0;
        for (int i = s0; i < s1; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float p = fmaf(r5, c5, t0);
            if (f2u(p) != f2u(ys[i])) d++;
            se += (double)ys[i] - (double)p;
        }
        printf("  b=%2d r=%+8.5f: diffs=%4d / %d  avg(vv2-p)=%+10.3e\n",
               b, xs[s0] - 1.0f, d, N/16, se / (s1 - s0));
    }

    /* Check why 108/81920 diffs existed in [0, 0.0195)! Print 15 of those diffs! */
    printf("\nFirst 15 diffs in [0x3f800001, 0x3f828000] with c2=0xbf38aa2d, c3=0x3ef638b0, c4=0xbeb8f450:\n");
    int shown = 0;
    for (uint32_t u = 0x3f800001u; u < 0x3f828000u && shown < 15; u++) {
        float m = u2f(u), y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        float r = m - 1.0f, r2 = r * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        if (f2u(t0) != f2u(y)) {
            printf("  0x%08x (r=%.6f): vv2=0x%08x t0=0x%08x (%+d)\n",
                   u, r, f2u(y), f2u(t0), (int)f2u(y) - (int)f2u(t0));
            shown++;
        }
    }

    free(xs); free(ys);
    return 0;
}
