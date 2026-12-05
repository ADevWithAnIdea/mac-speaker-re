#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Test ALL possible f32 polynomial structures on bin c = 1.0 (e = 0, r = m - 1, T = 0)
 * over [0x3f780000, 0x3f880000) (1M floats) */
int main(void) {
    /* Wait: FIRST check why c=1.0 had 361,615 diffs even for deg 6!
     * Print the FIRST 20 diffs of Horner deg 5 AND Estrin deg 5 vs vvlog2f near r = 0.001, 0.01, 0.03, 0.05! */
    const float c1 = (float)(1.0 / log(2.0));       /* 0x3fb8aa3b */
    const float c2 = (float)(-0.5 / log(2.0));      /* 0xbf38aa3b */
    const float c3 = (float)(1.0 / (3.0 * log(2.0)));/* 0x3ef6384f */
    const float c4 = (float)(-0.25 / log(2.0));     /* 0xbeb8aa3b */
    const float c5 = (float)(0.2 / log(2.0));       /* 0x3e93ba2f */
    const float c6 = (float)(-1.0 / (6.0 * log(2.0)));/* 0xbe76384f */

    /* Test multiple evaluation trees for log2(1+r) at r = m - 1 on [0x3f800001, 0x3f880000) */
    const int N = 524287;
    float *xs = malloc(N * 4);
    float *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f800001u + i);
    int n = N;
    vvlog2f(ys, xs, &n);

    /* Tree 1: Standard Horner: r * (c1 + r*(c2 + r*(c3 + r*(c4 + r*c5)))) */
    /* Tree 2: Separate linear: fmaf(r2, (c2 + r*(c3 + r*(c4 + r*c5))), r*c1) */
    /* Tree 3: Separate linear + c1 hi/lo! */
    /* Tree 4: Estrin: (c1*r + c2*r^2) + r^3*(c3 + c4*r) + r^5*(c5 + c6*r) */
    /* Tree 5: Estrin2: fmaf(r2, fmaf(r, c3, c2), r*c1) + r4*fmaf(r, c5, c4) */
    /* Tree 6: Estrin3: lo = fmaf(r2, fmaf(r2, c4, fmaf(r, c3, c2)), r*c1); lo + r4*r*c5 */
    /* Tree 7: ln(1+r) first, then * LOG2E */
    /* Tree 8: t = r / (2 + r), odd poly */
    int d[12] = {0};
    for (int i = 0; i < N; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        float r3 = r2 * r;
        float r4 = r2 * r2;
        uint32_t ref = f2u(ys[i]);

        float p1 = r * fmaf(r, fmaf(r, fmaf(r, fmaf(r, c5, c4), c3), c2), c1);
        float p2 = fmaf(r2, fmaf(r, fmaf(r, fmaf(r, c5, c4), c3), c2), r * c1);
        float p3 = fmaf(r, c1, r2 * fmaf(r, fmaf(r, fmaf(r, c5, c4), c3), c2));
        float p4 = fmaf(r4, fmaf(r, c5, c4), fmaf(r2, fmaf(r, c3, c2), r * c1));
        float p5 = fmaf(r4, c4, fmaf(r2, fmaf(r, c3, c2), r * c1)) + r4 * r * c5;
        float p6 = fmaf(r4, fmaf(r, c5, c4), fmaf(r2, c2, r * c1) + r3 * c3);
        /* ln(1+r) in f32 then * c1 */
        float ln5 = fmaf(r2, fmaf(r, fmaf(r, fmaf(r, 0.2f, -0.25f), 1.0f/3.0f), -0.5f), r);
        float p7 = ln5 * c1;
        /* Estrin with c0=0: ((0 + c1*r) + r^2*(c2 + c3*r)) + r^4*(c4 + c5*r) */
        float p8 = fmaf(r2, fmaf(r, c3, c2), r * c1) + r4 * fmaf(r, c5, c4);
        /* deg 4 + r^5 * c5 */
        float p9 = fmaf(r2, fmaf(r, fmaf(r, c4, c3), c2), r * c1) + r4 * (r * c5);
        /* hi/lo c1 */
        float c1_lo = (float)(1.0/log(2.0) - (double)c1);
        float p10 = fmaf(r, c1, fmaf(r, c1_lo, r2 * fmaf(r, fmaf(r, fmaf(r, c5, c4), c3), c2)));
        /* exact f32(log2(x)) */
        float p11 = (float)log2((double)xs[i]);

        if (f2u(p1) != ref) d[1]++;
        if (f2u(p2) != ref) d[2]++;
        if (f2u(p3) != ref) d[3]++;
        if (f2u(p4) != ref) d[4]++;
        if (f2u(p5) != ref) d[5]++;
        if (f2u(p6) != ref) d[6]++;
        if (f2u(p7) != ref) d[7]++;
        if (f2u(p8) != ref) d[8]++;
        if (f2u(p9) != ref) d[9]++;
        if (f2u(p10) != ref) d[10]++;
        if (f2u(p11) != ref) d[11]++;
    }
    printf("Diffs on (1.0, 1.0625) (N=%d):\n", N);
    printf("  1 Horner5          : %d\n", d[1]);
    printf("  2 fma(r2,h,r*c1)   : %d\n", d[2]);
    printf("  3 fma(r,c1,r2*h)   : %d\n", d[3]);
    printf("  4 Estrin fma       : %d\n", d[4]);
    printf("  5 Estrin+r5        : %d\n", d[5]);
    printf("  6 Estrin3          : %d\n", d[6]);
    printf("  7 ln5*c1           : %d\n", d[7]);
    printf("  8 Estrin add       : %d\n", d[8]);
    printf("  9 deg4 + r5*c5     : %d\n", d[9]);
    printf(" 10 hi/lo c1         : %d\n", d[10]);
    printf(" 11 exact (f64)      : %d\n", d[11]);

    /* Print first 10 diffs of #11 (exact) and #3 for tiny r (0x3f800001..0x3f800040)! */
    printf("\nTiny r (0x3f800001..0x3f800015):\n");
    for (int i = 0; i < 20; i++) {
        float r = xs[i] - 1.0f;
        float p2 = fmaf(r*r, c2, r * c1);
        float p3 = fmaf(r, c1, r*r * c2);
        float ex = (float)log2((double)xs[i]);
        printf("  0x%08x: vv2=0x%08x  ex=0x%08x  p2=0x%08x  p3=0x%08x  r*c1=0x%08x\n",
               f2u(xs[i]), f2u(ys[i]), f2u(ex), f2u(p2), f2u(p3), f2u(r * c1));
    }

    /* Check if vvlog2f(m) is IDENTICAL to log2f(m) or different! */
    int d_libm = 0;
    for (int i = 0; i < N; i++) {
        if (f2u(log2f(xs[i])) != f2u(ys[i])) d_libm++;
    }
    printf("\nCompare vvlog2f vs libm log2f on (1.0, 1.0625): diffs = %d\n", d_libm);

    free(xs); free(ys);
    return 0;
}
