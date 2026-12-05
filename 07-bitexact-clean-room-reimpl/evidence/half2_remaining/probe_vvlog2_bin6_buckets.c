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

    const int N = 65536;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f880000u + i * 16u);
    int n = N;
    vvlog2f(ys, xs, &n);

    float c = 1.125f;
    float invc = (float)(1.0 / 1.125);
    float Thi = (float)log2(1.125);
    float Tlo = (float)(log2(1.125) - (double)Thi);

    printf("Bin 6 (c=1.125) diffs in 16 buckets across [1.0625, 1.1875):\n");
    for (int b = 0; b < 16; b++) {
        int d = 0;
        double se = 0;
        for (int i = b * 4096; i < (b + 1) * 4096; i++) {
            float m = xs[i];
            float r = (m - c) * invc;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float y = fmaf(r, p03, Tlo) + fmaf(r5, c5, Thi);
            if (f2u(y) != f2u(ys[i])) d++;
            se += (double)ys[i] - (double)y;
        }
        printf("  b=%2d [0x%08x] m=%.5f: diffs=%4d / 4096  avg(vv2-y)=%+11.4e\n",
               b, 0x3f880000u + b * 4096 * 16u, u2f(0x3f880000u + b * 4096 * 16u), d, se / 4096.0);
    }

    /* Print first 15 diffs right near m = 1.125 (b=8)!! */
    printf("\nDiffs right around m = 1.125 (0x3f900000):\n");
    int shown = 0;
    for (uint32_t u = 0x3f8ff000u; u < 0x3f901000u && shown < 15; u++) {
        float m = u2f(u), y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        float r = (m - c) * invc;
        float r2 = r * r, r5 = (r2 * r2) * r;
        float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        float pred = fmaf(r, p03, Tlo) + fmaf(r5, c5, Thi);
        if (f2u(pred) != f2u(y)) {
            printf("  0x%08x (m=%.7f, r=%+.6f): vv2=0x%08x pred=0x%08x (%+d)\n",
                   u, m, r, f2u(y), f2u(pred), (int)f2u(y) - (int)f2u(pred));
            shown++;
        }
    }
    if (shown == 0) printf("  ZERO DIFFS in [0x3f8ff000, 0x3f901000) (8192 floats)!!\n");

    free(xs); free(ys);
    return 0;
}
