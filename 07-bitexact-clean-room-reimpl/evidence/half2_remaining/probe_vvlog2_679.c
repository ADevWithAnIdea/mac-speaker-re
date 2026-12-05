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
    const int NF = 1048576;
    float *xf = malloc(NF * 4), *yf = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xf[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(yf, xf, &nf);

    float c1 = u2f(0x3fb8aa3bu);
    float c2 = u2f(0xbf38aa2du);
    float c3 = u2f(0x3ef6398bu);
    float c4 = u2f(0xbeb92d8cu);
    float c5 = u2f(0x3e920aa6u);

    int hist[16] = {0};
    int pos = 0, neg = 0, shown = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        float p = fmaf(r5, c5, t0);
        if (f2u(p) != f2u(yf[i])) {
            hist[i / (NF / 16)]++;
            int sdiff = (int)f2u(yf[i]) - (int)f2u(p);
            if (p < 0) sdiff = -sdiff;
            if (sdiff > 0) pos++; else neg++;
            if (shown < 25) {
                printf("  0x%08x (r=%+9.6f): vv2=0x%08x p=0x%08x (%+d)\n",
                       0x3f780000u + i, r, f2u(yf[i]), f2u(p), sdiff);
                shown++;
            }
        }
    }
    printf("\n679 diffs: pos=%d neg=%d\n", pos, neg);
    for (int b = 0; b < 16; b++) {
        printf("  b=%2d [0x%08x] r=%+.5f: %d\n",
               b, 0x3f780000u + b * (NF/16), u2f(0x3f780000u + b*(NF/16)) - 1.0f, hist[b]);
    }

    /* Check if r5*c5 is added via a DIFFERENT r5 or if t0 = fmaf(r, p03, 0) vs fmaf(r, p03, r5*c5)!!
     * WAIT A SECOND!! CHECK fmaf(r, p03, r5 * c5)!!
     * When t0 = r * p03 is NOT rounded first, wait no: earlier we SAW the 1-ULP jumps in t0!
     * Wait: what about fmaf(r, p03, r5 * c5)? No, in fmaf(r, p03, r5*c5), r*p03 is NOT rounded before adding r5*c5!
     * What about: y = fmaf(r, fmaf(r2, p23, p01), 0) + ...? That's the same.
     * WAIT: WHAT ABOUT p23 = fmaf(r, c4, c3) vs fmaf(r2, ..., ...)? Let's check ALL variants! */
    int dv[8] = {0};
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r, r4 = r2 * r2, r5 = r4 * r;
        float p01 = fmaf(r, c2, c1);
        float p23 = fmaf(r, c4, c3);
        float p03 = fmaf(r2, p23, p01);
        float t0 = r * p03;
        uint32_t ref = f2u(yf[i]);
        /* v0: fmaf(r5, c5, t0) */
        if (f2u(fmaf(r5, c5, t0)) != ref) dv[0]++;
        /* v1: fmaf(r, p03, r5 * c5) */
        if (f2u(fmaf(r, p03, r5 * c5)) != ref) dv[1]++;
        /* v2: fmaf(r, p03, r4 * (r * c5)) */
        if (f2u(fmaf(r, p03, r4 * (r * c5))) != ref) dv[2]++;
        /* v3: fmaf(r5, c5, fmaf(r, p03, 0.0f)) -> same as v0 */
        /* v3: fmaf(r2, r3*c5, t0) */
        if (f2u(fmaf(r2, (r2 * r) * c5, t0)) != ref) dv[3]++;
        /* v4: t0 + (r2 * r) * (r2 * c5) */
        if (f2u(t0 + (r2 * r) * (r2 * c5)) != ref) dv[4]++;
        /* v5: fmaf(r, r4 * c5, t0) */
        if (f2u(fmaf(r, r4 * c5, t0)) != ref) dv[5]++;
        /* v6: fmaf(r, p03, (r2 * r2) * (r * c5)) */
        if (f2u(fmaf(r, p03, (r2 * r2) * (r * c5))) != ref) dv[6]++;
        /* v7: fmaf(r2*r, r2*c5, fmaf(r, p03, 0)) */
        if (f2u(fmaf(r2 * r, r2 * c5, t0)) != ref) dv[7]++;
    }
    printf("\nVariants:\n");
    for (int k = 0; k < 8; k++) printf("  v%d: %d\n", k, dv[k]);

    free(xf); free(yf);
    return 0;
}
