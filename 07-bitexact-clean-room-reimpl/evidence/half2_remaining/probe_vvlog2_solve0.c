#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Incremental coefficient recovery on bin c=1.0:
 * Step 1: r in [0, 2^-11] -> pins c1, c2
 * Step 2: r in [0, 2^-8]  -> pins c3
 * Step 3: r in [0, 2^-6]  -> pins c4
 * Step 4: r in [-1/32, +1/16] (full bin 0) -> pins c5, c6 and exact Estrin tree!
 */
int main(void) {
    const float c1 = u2f(0x3fb8aa3bu);

    /* Step 1: check exact range of c2 that gives 0 diffs on [-2^-11, +2^-11] */
    {
        float xp[4096], yp[4096], xn[4096], yn[4096];
        int n = 4096;
        for (int i = 0; i < n; i++) { xp[i] = u2f(0x3f800001u + i); xn[i] = u2f(0x3f7fffffu - i); }
        vvlog2f(yp, xp, &n);
        vvlog2f(yn, xn, &n);
        float c3 = u2f(0x3ef6384fu);
        printf("Exact c2 with 0 diffs on +-4096:\n");
        for (uint32_t u2 = 0xbf38aa20u; u2 <= 0xbf38aa45u; u2++) {
            float c2 = u2f(u2);
            int d = 0;
            for (int i = 0; i < n; i++) {
                float rp = xp[i] - 1.0f, rn = xn[i] - 1.0f;
                if (f2u(rp * fmaf(rp*rp, c3, fmaf(rp, c2, c1))) != f2u(yp[i])) d++;
                if (f2u(rn * fmaf(rn*rn, c3, fmaf(rn, c2, c1))) != f2u(yn[i])) d++;
            }
            if (d <= 2) printf("  c2=0x%08x: diffs=%d\n", u2, d);
        }
    }

    /* Step 2: check r up to 2^-8 (0x3f800000 .. 0x3f808000, 32768 floats, step 4) to pin c2 & c3! */
    const int N2 = 16384;
    float *xs = malloc(N2 * 4), *ys = malloc(N2 * 4);
    for (int i = 0; i < N2/2; i++) xs[i] = u2f(0x3f800001u + i * 4);
    for (int i = 0; i < N2/2; i++) xs[N2/2 + i] = u2f(0x3f7fffffu - i * 4);
    int n2 = N2;
    vvlog2f(ys, xs, &n2);

    /* Test Estrin trees:
     * T0: r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1))  (deg 4!)
     * T1: r * fmaf(r2, fmaf(r2, c5, fmaf(r, c4, c3)), fmaf(r, c2, c1)) (deg 5!)
     * T2: r * fmaf(r4, c5, fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1))) (deg 5!)
     * T3: r * fmaf(r2, fmaf(r, fmaf(r, c5, c4), c3), fmaf(r, c2, c1)) (deg 5!)
     */
    const float c4_init = u2f(0xbeb8aa3bu);
    const float c5_init = u2f(0x3e93ba2fu);
    uint32_t best_c2 = 0, best_c3 = 0;
    int best_d = N2;
    for (uint32_t u2 = 0xbf38aa24u; u2 <= 0xbf38aa3bu; u2++) {
        float c2 = u2f(u2);
        for (int dc3 = -200; dc3 <= 200; dc3 += 5) {
            uint32_t u3 = 0x3ef6384fu + dc3;
            float c3 = u2f(u3);
            int d = 0;
            for (int i = 0; i < N2; i++) {
                float r = xs[i] - 1.0f;
                float r2 = r * r;
                float p = r * fmaf(r2, fmaf(r2, c5_init, fmaf(r, c4_init, c3)), fmaf(r, c2, c1));
                if (f2u(p) != f2u(ys[i])) d++;
            }
            if (d < best_d) { best_d = d; best_c2 = u2; best_c3 = u3; }
        }
    }
    printf("\nCoarse search on +-2^-8 (N=%d): best c2=0x%08x c3=0x%08x diffs=%d\n",
           N2, best_c2, best_c3, best_d);

    /* Fine search around best_c2, best_c3 on N2 */
    int best_d2 = N2;
    uint32_t bc2 = best_c2, bc3 = best_c3;
    for (int d2 = -3; d2 <= 3; d2++) {
        float c2 = u2f(best_c2 + d2);
        for (int d3 = -15; d3 <= 15; d3++) {
            float c3 = u2f(best_c3 + d3);
            int d = 0;
            for (int i = 0; i < N2; i++) {
                float r = xs[i] - 1.0f;
                float r2 = r * r;
                float p = r * fmaf(r2, fmaf(r2, c5_init, fmaf(r, c4_init, c3)), fmaf(r, c2, c1));
                if (f2u(p) != f2u(ys[i])) d++;
            }
            if (d < best_d2) { best_d2 = d; bc2 = best_c2 + d2; bc3 = best_c3 + d3; }
        }
    }
    printf("Fine search on +-2^-8: best c2=0x%08x c3=0x%08x diffs=%d / %d\n", bc2, bc3, best_d2, N2);

    /* Now test full bin 0 [0x3f780000, 0x3f880000) (sampled every 32 -> 32768 floats) to identify c4, c5 and exact tree! */
    const int N3 = 32768;
    float *x3 = malloc(N3 * 4), *y3 = malloc(N3 * 4);
    for (int i = 0; i < N3; i++) x3[i] = u2f(0x3f780000u + i * 32u);
    int n3 = N3;
    vvlog2f(y3, x3, &n3);

    float c2 = u2f(bc2), c3 = u2f(bc3);
    /* First see error (y3[i]/r - (c1 + c2*r + c3*r^2)) / r^3 to read off c4 and c5 directly! */
    printf("\nDirect readout of (vvlog2f(1+r)/r - (c1+c2*r+c3*r^2)) / r^3:\n");
    for (int k = 1; k <= 8; k++) {
        float m = 1.0f + k * 0.007f;
        float r = m - 1.0f;
        float y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        double q = ((double)y / (double)r - ((double)c1 + (double)c2 * r + (double)c3 * r * r)) / (r * r * r);
        printf("  r=%+.4f: q = %+.8f (exact c4+c5*r = %+.8f)\n", r, q, -0.25/log(2.0) + 0.2/log(2.0)*r);
    }

    /* Check all 4 trees (T0=deg4, T1, T2, T3) on N3 with c4, c5 sweep! */
    for (int tree = 0; tree < 4; tree++) {
        int bd = N3;
        uint32_t bc4 = 0, bc5 = 0;
        for (int d4 = -10000; d4 <= 10000; d4 += 200) {
            uint32_t u4 = 0xbeb8aa3bu + d4;
            float c4 = u2f(u4);
            for (int d5 = -100000; d5 <= 100000; d5 += 20000) {
                uint32_t u5 = 0x3e93ba2fu + d5;
                float c5 = u2f(u5);
                int d = 0;
                for (int i = 0; i < N3; i += 4) {
                    float r = x3[i] - 1.0f;
                    float r2 = r * r;
                    float r4 = r2 * r2;
                    float p01 = fmaf(r, c2, c1);
                    float p;
                    if (tree == 0) p = r * fmaf(r2, fmaf(r, c4, c3), p01);
                    else if (tree == 1) p = r * fmaf(r2, fmaf(r2, c5, fmaf(r, c4, c3)), p01);
                    else if (tree == 2) p = r * fmaf(r4, c5, fmaf(r2, fmaf(r, c4, c3), p01));
                    else p = r * fmaf(r2, fmaf(r, fmaf(r, c5, c4), c3), p01);
                    if (f2u(p) != f2u(y3[i])) d++;
                }
                if (d < bd) { bd = d; bc4 = u4; bc5 = u5; }
                if (tree == 0) break;
            }
        }
        printf("Tree %d coarse best: c4=0x%08x (%a) c5=0x%08x (%a) diffs=%d / %d\n",
               tree, bc4, u2f(bc4), bc5, u2f(bc5), bd, N3/4);
    }

    free(xs); free(ys); free(x3); free(y3);
    return 0;
}
