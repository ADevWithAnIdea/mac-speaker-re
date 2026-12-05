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
    /* Compare FMA vs non-FMA and all deg-4/5/6 trees on [0x3f7e0000, 0x3f820000) (r in [-1/64, +1/64]) */
    const int NZ = 262144;
    float *xs = malloc(NZ * 4), *ys = malloc(NZ * 4);
    for (int i = 0; i < NZ; i++) xs[i] = u2f(0x3f7e0000u + i);
    int n = NZ;
    vvlog2f(ys, xs, &n);

    float c1 = u2f(0x3fb8aa3bu);
    float c2 = u2f(0xbf38aa2du);
    float c3 = u2f(0x3ef638dfu);
    float c4 = u2f(0xbeb8f4b4u);
    float c5 = u2f(0x3e93ba2fu);

    /* Print where the 250 diffs occur in [0x3f7e0000, 0x3f820000)! */
    int hist[16] = {0};
    int shown = 0;
    for (int i = 0; i < NZ; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        if (f2u(t0) != f2u(ys[i])) {
            hist[i / (NZ / 16)]++;
            if (shown < 20) {
                printf("  0x%08x (r=%+.6f): vv2=0x%08x t0=0x%08x (%+d)\n",
                       f2u(xs[i]), r, f2u(ys[i]), f2u(t0), (int)f2u(ys[i]) - (int)f2u(t0));
                shown++;
            }
        }
    }
    printf("Histogram of 250 diffs across 16 sub-buckets of [-1/64, +1/64]:\n");
    for (int b = 0; b < 16; b++) {
        printf("  b=%2d [0x%08x] r=%+.5f: %d\n",
               b, 0x3f7e0000u + b * (NZ / 16), u2f(0x3f7e0000u + b * (NZ / 16)) - 1.0f, hist[b]);
    }

    /* Test alternative inner trees on NZ:
     * A: r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1))  (our current)
     * B: r * (fmaf(r, c2, c1) + r2 * fmaf(r, c4, c3))    (no outer fma)
     * C: r * ((c1 + r * c2) + r2 * (c3 + r * c4))        (no fma at all)
     * D: r * fmaf(r2, (c3 + r * c4), (c1 + r * c2))
     * E: r * fmaf(r2, fmaf(r, fmaf(r, c5, c4), c3), fmaf(r, c2, c1))
     * F: r * fmaf(r, c2, c1) + (r * r2) * fmaf(r, c4, c3)
     * G: fmaf(r2 * r, fmaf(r, c4, c3), r * fmaf(r, c2, c1))
     * H: r * fmaf(r2, fmaf(r, c4, c3), c1 + r * c2)
     */
    int da=0, db=0, dc=0, dd=0, de=0, df=0, dg=0, dh=0;
    for (int i = 0; i < NZ; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        uint32_t ref = f2u(ys[i]);
        if (f2u(r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1))) != ref) da++;
        if (f2u(r * (fmaf(r, c2, c1) + r2 * fmaf(r, c4, c3))) != ref) db++;
        if (f2u(r * ((c1 + r * c2) + r2 * (c3 + r * c4))) != ref) dc++;
        if (f2u(r * fmaf(r2, (c3 + r * c4), (c1 + r * c2))) != ref) dd++;
        if (f2u(r * fmaf(r2, fmaf(r, fmaf(r, c5, c4), c3), fmaf(r, c2, c1))) != ref) de++;
        if (f2u(r * fmaf(r, c2, c1) + (r * r2) * fmaf(r, c4, c3)) != ref) df++;
        if (f2u(fmaf(r2 * r, fmaf(r, c4, c3), r * fmaf(r, c2, c1))) != ref) dg++;
        if (f2u(r * fmaf(r2, fmaf(r, c4, c3), c1 + r * c2)) != ref) dh++;
    }
    printf("\nTree comparison on NZ (N=%d):\n", NZ);
    printf("  A (all FMA Estrin): %d\n", da);
    printf("  B (no outer FMA)  : %d\n", db);
    printf("  C (zero FMA)      : %d\n", dc);
    printf("  D (outer FMA only): %d\n", dd);
    printf("  E (deg5 inside)   : %d\n", de);
    printf("  F (split r*p01+)  : %d\n", df);
    printf("  G (fma r3*p23)    : %d\n", dg);
    printf("  H (c1+r*c2 nofma) : %d\n", dh);

    /* WAIT A SECOND! Check if c2=0xbf38aa3b (exact -1/(2 ln2)) works with B, C, or D!! */
    float c2e = u2f(0xbf38aa3bu), c3e = u2f(0x3ef6384fu), c4e = u2f(0xbeb8aa3bu);
    int dce = 0, dbe = 0;
    for (int i = 0; i < NZ; i++) {
        float r = xs[i] - 1.0f, r2 = r * r;
        uint32_t ref = f2u(ys[i]);
        if (f2u(r * ((c1 + r * c2e) + r2 * (c3e + r * c4e))) != ref) dce++;
        if (f2u(r * (fmaf(r, c2e, c1) + r2 * fmaf(r, c4e, c3e))) != ref) dbe++;
    }
    printf("  With exact c2..c4: C=%d  B=%d\n", dce, dbe);

    free(xs); free(ys);
    return 0;
}
