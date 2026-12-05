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
    /* Sweep c2 on [0x3f800001, 0x3f801000] (4096 floats, r <= 2^-11) where c3*r^2 <= 1.2e-7 (~1 ULP of c1) */
    const int N = 4096;
    float xs[4096], ys[4096];
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f800001u + i);
    int n = N;
    vvlog2f(ys, xs, &n);

    const float c1 = u2f(0x3fb8aa3bu);
    const float c3 = u2f(0x3ef6384fu);

    /* Try:
     * A: r * fmaf(r, fmaf(r, c3, c2), c1)
     * B: fmaf(r*r, fmaf(r, c3, c2), r * c1)  -- wait we already know this failed at k=9,13,19!
     * C: Estrin: fmaf(r2, c2, r*c1) -- failed at k=9!
     * D: r * fmaf(r2, c3, fmaf(r, c2, c1))  <-- WAIT A SECOND!! CHECK THIS!!
     *    In D, fmaf(r, c2, c1) is evaluated FIRST without c3*r^2, THEN r2*c3 is added!
     */
    int best_dA = N, best_dD = N;
    uint32_t best_c2A = 0, best_c2D = 0;
    for (int delta = -500; delta <= 500; delta++) {
        uint32_t u2 = 0xbf38aa3bu + delta;
        float c2 = u2f(u2);
        int dA = 0, dD = 0;
        for (int i = 0; i < N; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r;
            uint32_t ref = f2u(ys[i]);
            float pA = r * fmaf(r, fmaf(r, c3, c2), c1);
            float pD = r * fmaf(r2, c3, fmaf(r, c2, c1));
            if (f2u(pA) != ref) dA++;
            if (f2u(pD) != ref) dD++;
        }
        if (dA < best_dA) { best_dA = dA; best_c2A = u2; }
        if (dD < best_dD) { best_dD = dD; best_c2D = u2; }
    }
    printf("Best A (Horner): c2=0x%08x (%a) diffs=%d / %d\n", best_c2A, u2f(best_c2A), best_dA, N);
    printf("Best D (Estrin inside r*(...)): c2=0x%08x (%a) diffs=%d / %d\n", best_c2D, u2f(best_c2D), best_dD, N);

    /* Print diffs for best_c2D! */
    float c2 = u2f(best_c2D);
    int shown = 0;
    for (int i = 0; i < N && shown < 15; i++) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        float pD = r * fmaf(r2, c3, fmaf(r, c2, c1));
        if (f2u(pD) != f2u(ys[i])) {
            printf("  D diff i=%d (0x%08x): vv2=0x%08x pD=0x%08x (%+d)\n",
                   i, f2u(xs[i]), f2u(ys[i]), f2u(pD), (int)f2u(ys[i]) - (int)f2u(pD));
            shown++;
        }
    }

    /* ALSO check negative r around 1.0 (0x3f7ff000 .. 0x3f7fffff)! */
    float xsn[4096], ysn[4096];
    for (int i = 0; i < N; i++) xsn[i] = u2f(0x3f7fffffu - i);
    vvlog2f(ysn, xsn, &n);
    int dA_neg = 0, dD_neg = 0;
    for (int i = 0; i < N; i++) {
        float r = xsn[i] - 1.0f;
        float r2 = r * r;
        uint32_t ref = f2u(ysn[i]);
        if (f2u(r * fmaf(r, fmaf(r, c3, u2f(best_c2A)), c1)) != ref) dA_neg++;
        if (f2u(r * fmaf(r2, c3, fmaf(r, u2f(best_c2D), c1))) != ref) dD_neg++;
    }
    printf("Neg r (4096 floats below 1.0): A_neg=%d  D_neg=%d\n", dA_neg, dD_neg);
    return 0;
}
