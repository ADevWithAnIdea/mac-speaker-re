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

    uint32_t u1 = 0x3fb8aa3bu;
    uint32_t u2 = 0xbf38aa2du;
    uint32_t u3 = 0x3ef6398fu;
    uint32_t u4 = 0xbeb92cb3u;
    uint32_t u5 = 0x3e920aa6u;

    /* Test immediately! */
    float c1 = u2f(u1), c2 = u2f(u2), c3 = u2f(u3), c4 = u2f(u4), c5 = u2f(u5);
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r;
        float r4 = r2 * r2;
        float r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        uint32_t ref = f2u(yf[i]);
        if (f2u(fmaf(r5, c5, t0)) != ref) d0++;
        if (f2u(fmaf(r4, r * c5, t0)) != ref) d1++;
        if (f2u(fmaf(r2 * r, r2 * c5, t0)) != ref) d2++;
        if (f2u(t0 + r5 * c5) != ref) d3++;
    }
    printf("Immediate test on ALL 1,048,576 floats of bin 0:\n");
    printf("  fmaf(r5, c5, t0)      : %d\n", d0);
    printf("  fmaf(r4, r*c5, t0)    : %d\n", d1);
    printf("  fmaf(r3, r2*c5, t0)   : %d\n", d2);
    printf("  t0 + r5*c5            : %d\n", d3);

    /* Polish u2, u3, u4, u5 by +-100 around these values! */
    int best_d = d0;
    for (int iter = 0; iter < 3; iter++) {
        uint32_t *vars[4] = {&u2, &u3, &u4, &u5};
        int rad[4] = {2, 10, 200, 500};
        for (int vi = 0; vi < 4; vi++) {
            uint32_t base = *vars[vi];
            uint32_t best = base;
            for (int delta = -rad[vi]; delta <= rad[vi]; delta++) {
                *vars[vi] = base + (uint32_t)delta;
                float tc2 = u2f(u2), tc3 = u2f(u3), tc4 = u2f(u4), tc5 = u2f(u5);
                int d = 0;
                for (int i = 0; i < NF; i++) {
                    float r = xf[i] - 1.0f;
                    float r2 = r * r;
                    float r5 = (r2 * r2) * r;
                    float t0 = r * fmaf(r2, fmaf(r, tc4, tc3), fmaf(r, tc2, c1));
                    if (f2u(fmaf(r5, tc5, t0)) != f2u(yf[i])) {
                        d++;
                        if (d >= best_d) break;
                    }
                }
                if (d < best_d) { best_d = d; best = *vars[vi]; }
            }
            *vars[vi] = best;
        }
    }
    printf("\nAfter polish on ALL 1,048,576 floats of bin 0:\n");
    printf("  c1 = 0x%08x (%a = %+.9f)\n", u1, u2f(u1), u2f(u1));
    printf("  c2 = 0x%08x (%a = %+.9f)\n", u2, u2f(u2), u2f(u2));
    printf("  c3 = 0x%08x (%a = %+.9f)\n", u3, u2f(u3), u2f(u3));
    printf("  c4 = 0x%08x (%a = %+.9f)\n", u4, u2f(u4), u2f(u4));
    printf("  c5 = 0x%08x (%a = %+.9f)\n", u5, u2f(u5), u2f(u5));
    printf("  DIFFS = %d / %d\n", best_d, NF);

    /* Compare r5 ways with polished coeffs */
    c2 = u2f(u2); c3 = u2f(u3); c4 = u2f(u4); c5 = u2f(u5);
    d0 = d1 = d2 = d3 = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        float r2 = r * r;
        float r4 = r2 * r2;
        float r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        uint32_t ref = f2u(yf[i]);
        if (f2u(fmaf(r5, c5, t0)) != ref) d0++;
        if (f2u(fmaf(r4, r * c5, t0)) != ref) d1++;
        if (f2u(fmaf(r2 * r, r2 * c5, t0)) != ref) d2++;
        if (f2u(t0 + r5 * c5) != ref) d3++;
    }
    printf("  fmaf(r4*r, c5, t0)=%d  fmaf(r4, r*c5, t0)=%d  fmaf(r3, r2*c5, t0)=%d  t0+r5*c5=%d\n",
           d0, d1, d2, d3);

    free(xf); free(yf);
    return 0;
}
