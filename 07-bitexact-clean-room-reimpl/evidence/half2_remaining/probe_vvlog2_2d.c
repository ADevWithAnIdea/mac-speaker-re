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
    /* Exhaustive check of (c2, c3) on [-0.004, +0.004] (0x3f7f0000 .. 0x3f808000, 98304 floats) */
    const int N = 98304;
    float *xs = malloc(N * 4), *ys = malloc(N * 4);
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f7f0000u + i);
    int n = N;
    vvlog2f(ys, xs, &n);

    float c1 = u2f(0x3fb8aa3bu);
    float c4 = u2f(0xbeb8f4b4u);

    /* Try ALL c2 in [0xbf38aa24, 0xbf38aa32] and c3 in [0x3ef63800, 0x3ef63c00] */
    int best_d = N;
    uint32_t best_u2 = 0, best_u3 = 0;
    for (uint32_t u2 = 0xbf38aa26u; u2 <= 0xbf38aa32u; u2++) {
        float c2 = u2f(u2);
        for (uint32_t u3 = 0x3ef63800u; u3 <= 0x3ef63b00u; u3 += 8) {
            float c3 = u2f(u3);
            int d = 0;
            for (int i = 0; i < N; i += 4) {
                float r = xs[i] - 1.0f;
                float r2 = r * r;
                float p = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                if (f2u(p) != f2u(ys[i])) d++;
            }
            if (d < best_d) { best_d = d; best_u2 = u2; best_u3 = u3; }
        }
    }
    printf("Coarse 2D on [-0.004, +0.004]: c2=0x%08x c3=0x%08x diffs=%d / %d\n", best_u2, best_u3, best_d, N/4);

    /* Fine 2D around best */
    int bd2 = N;
    uint32_t bu2 = best_u2, bu3 = best_u3;
    for (int d2 = -2; d2 <= 2; d2++) {
        float c2 = u2f(best_u2 + d2);
        for (int d3 = -32; d3 <= 32; d3++) {
            float c3 = u2f(best_u3 + d3);
            int d = 0;
            for (int i = 0; i < N; i++) {
                float r = xs[i] - 1.0f;
                float r2 = r * r;
                float p = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                if (f2u(p) != f2u(ys[i])) d++;
            }
            if (d < bd2) { bd2 = d; bu2 = best_u2 + d2; bu3 = best_u3 + d3; }
        }
    }
    printf("Fine 2D on [-0.004, +0.004]: c2=0x%08x c3=0x%08x diffs=%d / %d\n", bu2, bu3, bd2, N);

    /* Print ALL remaining diffs with bu2, bu3! */
    float c2 = u2f(bu2), c3 = u2f(bu3);
    int shown = 0;
    for (int i = 0; i < N && shown < 20; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        float p01 = fmaf(r, c2, c1);
        float p23 = fmaf(r, c4, c3);
        float p03 = fmaf(r2, p23, p01);
        float p = r * p03;
        if (f2u(p) != f2u(ys[i])) {
            /* Compute exact double value of p01 + r2*p23 */
            double exact_p03 = (double)p01 + (double)r2 * (double)p23;
            double ulp_p03 = ldexp(1.0, -23);
            double frac = (exact_p03 - (double)p03) / ulp_p03;
            printf("  0x%08x (r=%+.6f): vv2=0x%08x p=0x%08x (%+d) | p03=0x%08x frac_ulp=%+.4f\n",
                   f2u(xs[i]), r, f2u(ys[i]), f2u(p), (int)f2u(ys[i]) - (int)f2u(p),
                   f2u(p03), frac);
            shown++;
        }
    }

    free(xs); free(ys);
    return 0;
}
