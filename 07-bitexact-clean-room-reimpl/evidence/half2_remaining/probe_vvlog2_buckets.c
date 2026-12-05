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
    const float c4 = u2f(0xbeb8aa3bu);
    const float c5 = u2f(0x3e93ba2fu);

    /* Find the VERY FIRST diff as u increases from 0x3f800001 to 0x3f880000! */
    const int N = 524287;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f800001u + i);
    int n = N;
    vvlog2f(ys, xs, &n);

    /* Check diff rate in buckets of 0x00004000 (16384 floats) */
    printf("Diffs per 16384-float bucket from 0x3f800000 to 0x3f880000 (using c2=0xbf38aa2d, c3=0x3ef638b0):\n");
    for (int b = 0; b < 32; b++) {
        int d_t0 = 0, d_t1 = 0, d_t2 = 0, d_t3 = 0, d_t4 = 0;
        int start = b * 16384, end = (b + 1) * 16384;
        if (end > N) end = N;
        double sum_err_t2 = 0;
        for (int i = start; i < end; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r, r4 = r2 * r2;
            uint32_t ref = f2u(ys[i]);
            float p01 = fmaf(r, c2, c1);
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), p01);
            float t1 = r * fmaf(r2, fmaf(r2, c5, fmaf(r, c4, c3)), p01);
            float t2 = r * fmaf(r4, c5, fmaf(r2, fmaf(r, c4, c3), p01));
            /* t3: Estrin with deg-6 (c5 + c6*r) */
            float c6 = u2f(0xbe76384fu);
            float t3 = r * fmaf(r4, fmaf(r, c6, c5), fmaf(r2, fmaf(r, c4, c3), p01));
            /* t4: Estrin WITHOUT final r* inside, i.e., fmaf(r2, c3, fmaf(r, c2, c1))? No, wait:
             * what about fmaf(r3, fmaf(r, c4, c3), fmaf(r2, c2, r*c1))? Already failed at k=9.
             * What about: fmaf(r, p01, r3 * fmaf(r, c4, c3))? */
            float t4 = fmaf(r * r2, fmaf(r2, c5, fmaf(r, c4, c3)), r * p01);
            if (f2u(t0) != ref) d_t0++;
            if (f2u(t1) != ref) d_t1++;
            if (f2u(t2) != ref) d_t2++;
            if (f2u(t3) != ref) d_t3++;
            if (f2u(t4) != ref) d_t4++;
            sum_err_t2 += (double)ys[i] - (double)t2;
        }
        printf("  b=%2d [0x%08x] r=%.5f: t0=%5d t1=%5d t2=%5d t3=%5d t4=%5d | avg(vv2-t2)=%+10.3e\n",
               b, 0x3f800001u + start, xs[start] - 1.0f, d_t0, d_t1, d_t2, d_t3, d_t4,
               sum_err_t2 / (end - start));
    }

    /* Print the 2 diffs in [0, 32768] (r <= 2^-8) */
    printf("\nFirst 10 diffs of t2 in [0x3f800001, 0x3f810000]:\n");
    int shown = 0;
    for (int i = 0; i < 65536 && shown < 10; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r, r4 = r2 * r2;
        float t2 = r * fmaf(r4, c5, fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1)));
        if (f2u(t2) != f2u(ys[i])) {
            printf("  i=%5d (0x%08x, r=%.6f): vv2=0x%08x t2=0x%08x (%+d)\n",
                   i, f2u(xs[i]), r, f2u(ys[i]), f2u(t2), (int)f2u(ys[i]) - (int)f2u(t2));
            shown++;
        }
    }

    free(xs); free(ys);
    return 0;
}
