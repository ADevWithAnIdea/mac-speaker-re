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
    /* Pin (c2, c3, c4) on [-0.0156, +0.0156] (0x3f7e0000..0x3f820000, 262144 floats)! */
    const int NZ = 262144;
    float *xs = malloc(NZ * 4), *ys = malloc(NZ * 4);
    for (int i = 0; i < NZ; i++) xs[i] = u2f(0x3f7e0000u + i);
    int n = NZ;
    vvlog2f(ys, xs, &n);

    float c1 = u2f(0x3fb8aa3bu);

    /* Wait: FIRST check if c4 is around -0.36067 (0xbeb8aa3b) or much further!
     * Sweep (c2, c3, c4) coarsely on stride 32 */
    int best_d = NZ;
    uint32_t bu2 = 0, bu3 = 0, bu4 = 0;
    for (uint32_t u2 = 0xbf38aa2cu; u2 <= 0xbf38aa2eu; u2++) {
        float c2 = u2f(u2);
        for (uint32_t u3 = 0x3ef63960u; u3 <= 0x3ef63a20u; u3 += 8) {
            float c3 = u2f(u3);
            for (int d4 = -50000; d4 <= 150000; d4 += 2000) {
                uint32_t u4 = 0xbeb8aa3bu + d4;
                float c4 = u2f(u4);
                int d = 0;
                for (int i = 0; i < NZ; i += 32) {
                    float r = xs[i] - 1.0f;
                    float r2 = r * r;
                    float p = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                    if (f2u(p) != f2u(ys[i])) d++;
                }
                if (d < best_d) { best_d = d; bu2 = u2; bu3 = u3; bu4 = u4; }
            }
        }
    }
    printf("Coarse 3D on [-1/64,+1/64]: c2=0x%08x c3=0x%08x c4=0x%08x (%a = %.7f) diffs=%d / %d\n",
           bu2, bu3, bu4, u2f(bu4), u2f(bu4), best_d, NZ/32);

    /* Medium + fine 3D around best */
    int bd2 = NZ;
    uint32_t fu2 = bu2, fu3 = bu3, fu4 = bu4;
    for (int d2 = -1; d2 <= 1; d2++) {
        uint32_t u2 = bu2 + d2;
        float c2 = u2f(u2);
        for (int d3 = -24; d3 <= 24; d3 += 2) {
            uint32_t u3 = bu3 + d3;
            float c3 = u2f(u3);
            for (int d4 = -4000; d4 <= 4000; d4 += 200) {
                uint32_t u4 = bu4 + d4;
                float c4 = u2f(u4);
                int d = 0;
                for (int i = 0; i < NZ; i += 8) {
                    float r = xs[i] - 1.0f;
                    float r2 = r * r;
                    float p = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                    if (f2u(p) != f2u(ys[i])) d++;
                }
                if (d < bd2) { bd2 = d; fu2 = u2; fu3 = u3; fu4 = u4; }
            }
        }
    }
    printf("Medium 3D: c2=0x%08x c3=0x%08x c4=0x%08x diffs=%d / %d\n", fu2, fu3, fu4, bd2, NZ/8);

    /* Ultra-fine 3D on ALL NZ floats */
    int bd3 = NZ;
    uint32_t xu2 = fu2, xu3 = fu3, xu4 = fu4;
    for (int d3 = -4; d3 <= 4; d3++) {
        uint32_t u3 = fu3 + d3;
        float c3 = u2f(u3);
        for (int d4 = -400; d4 <= 400; d4 += 10) {
            uint32_t u4 = fu4 + d4;
            float c4 = u2f(u4);
            int d = 0;
            for (int i = 0; i < NZ; i++) {
                float r = xs[i] - 1.0f;
                float r2 = r * r;
                float p = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, u2f(fu2), c1));
                if (f2u(p) != f2u(ys[i])) d++;
            }
            if (d < bd3) { bd3 = d; xu2 = fu2; xu3 = u3; xu4 = u4; }
        }
    }
    /* Final +-15 on u4 */
    for (int d4 = -15; d4 <= 15; d4++) {
        uint32_t u4 = xu4 + d4;
        int d = 0;
        for (int i = 0; i < NZ; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r;
            float p = r * fmaf(r2, fmaf(r, u2f(u4), u2f(xu3)), fmaf(r, u2f(xu2), c1));
            if (f2u(p) != f2u(ys[i])) d++;
        }
        if (d < bd3) { bd3 = d; xu4 = u4; }
    }
    printf("EXACT 3D on ALL %d floats in [-1/64, +1/64]:\n", NZ);
    printf("  c1 = 0x%08x (%+.9f)\n", f2u(c1), c1);
    printf("  c2 = 0x%08x (%+.9f)\n", xu2, u2f(xu2));
    printf("  c3 = 0x%08x (%+.9f)\n", xu3, u2f(xu3));
    printf("  c4 = 0x%08x (%+.9f)\n", xu4, u2f(xu4));
    printf("  diffs = %d / %d\n", bd3, NZ);

    /* Now inspect vv2 - t0 on FULL bin 0 [0x3f780000, 0x3f880000) with these EXACT c1..c4! */
    const int NF = 1048576;
    float *xf = malloc(NF * 4), *yf = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xf[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(yf, xf, &nf);

    float c2 = u2f(xu2), c3 = u2f(xu3), c4 = u2f(xu4);
    printf("\nNow measure (vv2 - t0) / r^5 across [-0.031, +0.062] with exact t0:\n");
    for (int k = -10; k <= 20; k++) {
        if (k >= -5 && k <= 5) continue;
        uint32_t u0 = f2u(1.0f + k * 0.003f);
        double s = 0;
        int cnt = 256;
        for (int i = 0; i < cnt; i++) {
            int idx = (int)((u0 + i) - 0x3f780000u);
            if (idx < 0 || idx >= NF) continue;
            float r = xf[idx] - 1.0f;
            float r2 = r * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            s += (double)yf[idx] - (double)t0;
        }
        double r = (double)u2f(u0 + 128) - 1.0;
        double avg = s / cnt;
        printf("  r=%+8.5f: avg(vv2-t0)=%+11.4e  /r^5=%+8.4f\n", r, avg, avg / pow(r, 5));
    }

    /* Sweep (c5, c6) for fmaf(r5, fmaf(r, c6, c5), t0) on full bin 0! */
    int bdf = NF;
    uint32_t bu5 = 0, bu6 = 0;
    for (int d5 = -300000; d5 <= 600000; d5 += 10000) {
        uint32_t u5 = 0x3e93ba2fu + d5;
        float c5 = u2f(u5);
        for (int d6 = -500000; d6 <= 500000; d6 += 25000) {
            uint32_t u6 = 0xbe76384fu + d6;
            float c6 = u2f(u6);
            int d = 0;
            for (int i = 0; i < NF; i += 64) {
                float r = xf[i] - 1.0f;
                float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
                float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                if (f2u(fmaf(r5, fmaf(r, c6, c5), t0)) != f2u(yf[i])) d++;
            }
            if (d < bdf) { bdf = d; bu5 = u5; bu6 = u6; }
        }
    }
    printf("\nCoarse (c5, c6) on full bin 0 (stride 64): c5=0x%08x (%+.7f) c6=0x%08x (%+.7f) diffs=%d / %d\n",
           bu5, u2f(bu5), bu6, u2f(bu6), bdf, NF/64);

    /* Fine (c5, c6) on full bin 0 */
    int bdf2 = NF;
    uint32_t fu5 = bu5, fu6 = bu6;
    for (int d5 = -20000; d5 <= 20000; d5 += 500) {
        uint32_t u5 = bu5 + d5;
        float c5 = u2f(u5);
        for (int d6 = -50000; d6 <= 50000; d6 += 2000) {
            uint32_t u6 = bu6 + d6;
            float c6 = u2f(u6);
            int d = 0;
            for (int i = 0; i < NF; i += 16) {
                float r = xf[i] - 1.0f;
                float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
                float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                if (f2u(fmaf(r5, fmaf(r, c6, c5), t0)) != f2u(yf[i])) d++;
            }
            if (d < bdf2) { bdf2 = d; fu5 = u5; fu6 = u6; }
        }
    }
    int full_d = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        if (f2u(fmaf(r5, fmaf(r, u2f(fu6), u2f(fu5)), t0)) != f2u(yf[i])) full_d++;
    }
    printf("Fine (c5, c6) on FULL bin 0: c5=0x%08x (%+.7f) c6=0x%08x (%+.7f) diffs=%d / %d\n",
           fu5, u2f(fu5), fu6, u2f(fu6), full_d, NF);

    free(xs); free(ys); free(xf); free(yf);
    return 0;
}
