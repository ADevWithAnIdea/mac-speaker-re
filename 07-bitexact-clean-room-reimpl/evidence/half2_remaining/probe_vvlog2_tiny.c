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
    const int N = 4096;
    float xs[4096], ys[4096];
    for (int i = 0; i < N; i++) xs[i] = u2f(0x3f800001u + i);
    int n = N;
    vvlog2f(ys, xs, &n);

    const float c1 = u2f(0x3fb8aa3bu);
    const float c2 = u2f(0xbf38aa3bu);
    const float c3 = u2f(0x3ef6384fu);
    const float c4 = u2f(0xbeb8aa3bu);
    const float c5 = u2f(0x3e93ba2fu);

    int d_horner = 0, d_ln_mul = 0, d_t_odd = 0, d_horner_no_fma = 0;
    for (int i = 0; i < N; i++) {
        float m = xs[i];
        float r = m - 1.0f;
        uint32_t ref = f2u(ys[i]);

        /* 1. Horner in log2(1+r) */
        float p1 = r * fmaf(r, fmaf(r, c3, c2), c1);
        /* 2. Horner in ln(1+r) then * c1 */
        float p2 = (r * fmaf(r, fmaf(r, 1.0f/3.0f, -0.5f), 1.0f)) * c1;
        /* 3. t = (m-1)/(m+1), t * (2*c1 + t^2 * ...) */
        float t = (m - 1.0f) / (m + 1.0f);
        float p3 = t * fmaf(t*t, (float)(2.0/(3.0*log(2.0))), (float)(2.0/log(2.0)));
        /* 4. Horner without fma */
        float p4 = r * (c1 + r * (c2 + r * c3));

        if (f2u(p1) != ref) d_horner++;
        if (f2u(p2) != ref) d_ln_mul++;
        if (f2u(p3) != ref) d_t_odd++;
        if (f2u(p4) != ref) d_horner_no_fma++;
    }
    printf("First 4096 floats above 1.0 (r in [2^-23, 2^-11]):\n");
    printf("  r*fma(r,c2,c1)=%d  (r*fma(r,-0.5,1))*c1=%d  t_odd=%d  no_fma=%d\n",
           d_horner, d_ln_mul, d_t_odd, d_horner_no_fma);

    /* Print first 10 diffs of r*fma(r,c2,c1) */
    int shown = 0;
    for (int i = 0; i < N && shown < 10; i++) {
        float r = xs[i] - 1.0f;
        float p1 = r * fmaf(r, fmaf(r, c3, c2), c1);
        if (f2u(p1) != f2u(ys[i])) {
            printf("  i=%d (0x%08x): vv2=0x%08x p1=0x%08x (diff=%+d)\n",
                   i, f2u(xs[i]), f2u(ys[i]), f2u(p1), (int)f2u(ys[i]) - (int)f2u(p1));
            shown++;
        }
    }

    /* Try varying c1 by +-2 ULPs and c2 by +-100 ULPs on first 4096 floats! */
    printf("\nSearch c1 around 0x3fb8aa3b:\n");
    for (int d1 = -2; d1 <= 2; d1++) {
        float tc1 = u2f(0x3fb8aa3bu + d1);
        int cnt = 0;
        for (int i = 0; i < N; i++) {
            float r = xs[i] - 1.0f;
            float p = r * fmaf(r, fmaf(r, c3, c2), tc1);
            if (f2u(p) != f2u(ys[i])) cnt++;
        }
        printf("  c1=0x%08x: diffs=%d\n", f2u(tc1), cnt);
    }

    /* Check if (r * c1) + (r^2 * c2) with NO FMA or (fmaf(r, c2, c1) * r) vs t = (m - 1) / (m + 1) with 2*t * ... */
    printf("\nTest variants on first 4096 floats:\n");
    int dv[10] = {0};
    for (int i = 0; i < N; i++) {
        float m = xs[i], r = m - 1.0f;
        uint32_t ref = f2u(ys[i]);
        /* v0: fmaf(r, c1, 0) -> no */
        /* v0: (r + r*r*(-0.5f)) * c1 */
        float v0 = fmaf(r*r, -0.5f, r) * c1;
        /* v1: (r * (1 - 0.5f*r)) * c1 */
        float v1 = (r * (1.0f - 0.5f * r)) * c1;
        /* v2: fmaf(r, c2*r, r*c1) */
        float v2 = r * c1 + (r * r) * c2;
        /* v3: fmaf(r*r, c2, r*c1) */
        float v3 = fmaf(r * r, c2, r * c1);
        /* v4: (2*r/(2+r)) * c1 */
        float v4 = ((2.0f * r) / (2.0f + r)) * c1;
        /* v5: (r/(1 + 0.5f*r)) * c1 */
        float v5 = (r / fmaf(0.5f, r, 1.0f)) * c1;
        /* v6: fmaf(r, c2, c1) * r */
        float v6 = fmaf(r, c2, c1) * r;
        /* v7: r * c1 + r * (r * c2) */
        float v7 = fmaf(r, r * c2, r * c1);
        /* v8: r * (c1 + (c2 * r)) */
        float v8 = r * (c1 + (c2 * r));
        /* v9: (r - 0.5f * r * r) * c1 */
        float v9 = (r - 0.5f * (r * r)) * c1;
        if (f2u(v0) != ref) dv[0]++;
        if (f2u(v1) != ref) dv[1]++;
        if (f2u(v2) != ref) dv[2]++;
        if (f2u(v3) != ref) dv[3]++;
        if (f2u(v4) != ref) dv[4]++;
        if (f2u(v5) != ref) dv[5]++;
        if (f2u(v6) != ref) dv[6]++;
        if (f2u(v7) != ref) dv[7]++;
        if (f2u(v8) != ref) dv[8]++;
        if (f2u(v9) != ref) dv[9]++;
    }
    for (int k = 0; k < 10; k++) printf("  v%d: diffs=%d\n", k, dv[k]);
    return 0;
}
