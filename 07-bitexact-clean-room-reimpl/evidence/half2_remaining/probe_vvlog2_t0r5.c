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

    /* First tune c4 on [0x3f800001, 0x3f828000) where r5*c5 < 0.5 ULP so t0 is EXACT! */
    const int N1 = 163840; /* up to r = 0.0195 */
    float *x1 = malloc(N1 * 4), *y1 = malloc(N1 * 4);
    for (int i = 0; i < N1; i++) x1[i] = u2f(0x3f800001u + i);
    int n1 = N1;
    vvlog2f(y1, x1, &n1);

    /* Coarse + fine sweep on c4 (around 0xbeb8aa3b = -0.36067376) */
    int best_d = N1;
    uint32_t best_c4 = 0;
    for (int d4 = -50000; d4 <= 50000; d4 += 250) {
        uint32_t u4 = 0xbeb8aa3bu + d4;
        float c4 = u2f(u4);
        int d = 0;
        for (int i = 0; i < N1; i += 8) {
            float r = x1[i] - 1.0f;
            float r2 = r * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            if (f2u(t0) != f2u(y1[i])) d++;
        }
        if (d < best_d) { best_d = d; best_c4 = u4; }
    }
    printf("Coarse c4 on [0, 0.0195): c4=0x%08x (%a) diffs=%d / %d\n", best_c4, u2f(best_c4), best_d, N1/8);

    /* Fine sweep c2, c3, c4 together on [0, 0.0195) AND [-0.0195, 0)! */
    int bd2 = N1;
    uint32_t bc4 = best_c4;
    for (int d4 = -500; d4 <= 500; d4 += 5) {
        uint32_t u4 = best_c4 + d4;
        float c4 = u2f(u4);
        int d = 0;
        for (int i = 0; i < N1; i += 2) {
            float r = x1[i] - 1.0f;
            float r2 = r * r;
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            if (f2u(t0) != f2u(y1[i])) d++;
        }
        if (d < bd2) { bd2 = d; bc4 = u4; }
    }
    printf("Fine c4: c4=0x%08x (%a) diffs=%d / %d\n", bc4, u2f(bc4), bd2, N1/2);

    /* Now test full [0x3f780000, 0x3f880000) (1,048,576 floats) with t0 + r5 * (c5 + c6*r) etc.! */
    const int NF = 1048576;
    float *xf = malloc(NF * 4), *yf = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xf[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(yf, xf, &nf);

    float c4 = u2f(bc4);
    /* Check variants of the high-order term added to t0:
     * A: fmaf(r5, c5, t0)
     * B: fmaf(r5, fmaf(r, c6, c5), t0)
     * C: fmaf(r4, r * fmaf(r, c6, c5), t0)
     * D: t0 + r5 * c5
     * E: fmaf(r4*r, fmaf(r, c6, c5), t0)
     * Also check deg 7: c5 + r*(c6 + r*c7)!
     */
    const float c5_ex = (float)(0.2 / log(2.0));
    const float c6_ex = (float)(-1.0 / (6.0 * log(2.0)));
    const float c7_ex = (float)(1.0 / (7.0 * log(2.0)));

    int da = 0, db = 0, dc = 0, dd = 0, de = 0, df = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r;
        float r4 = r2 * r2;
        float r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        uint32_t ref = f2u(yf[i]);
        if (f2u(fmaf(r5, c5_ex, t0)) != ref) da++;
        if (f2u(fmaf(r5, fmaf(r, c6_ex, c5_ex), t0)) != ref) db++;
        if (f2u(fmaf(r4, r * fmaf(r, c6_ex, c5_ex), t0)) != ref) dc++;
        if (f2u(t0 + r5 * c5_ex) != ref) dd++;
        if (f2u(fmaf(r5, fmaf(r, fmaf(r, c7_ex, c6_ex), c5_ex), t0)) != ref) de++;
        if (f2u(fmaf(r2 * r, r2 * fmaf(r, c6_ex, c5_ex), t0)) != ref) df++;
    }
    printf("\nFull bin 0 [0.96875, 1.0625) (N=%d) with exact c5,c6,c7:\n", NF);
    printf("  A fma(r5, c5, t0)               : %d\n", da);
    printf("  B fma(r5, fma(r,c6,c5), t0)     : %d\n", db);
    printf("  C fma(r4, r*fma(r,c6,c5), t0)   : %d\n", dc);
    printf("  D t0 + r5*c5                    : %d\n", dd);
    printf("  E fma(r5, deg7, t0)             : %d\n", de);
    printf("  F fma(r3, r2*fma(r,c6,c5), t0)  : %d\n", df);

    free(x1); free(y1); free(xf); free(yf);
    return 0;
}
