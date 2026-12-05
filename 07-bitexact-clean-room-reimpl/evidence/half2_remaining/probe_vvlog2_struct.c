#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* Test relations among vvlog2f, vvlogf, vvlog10f */
    const int N = 4096;
    float x[N], y2[N], ye[N], y10[N];
    for (int i = 0; i < N; i++) {
        uint32_t u = 0x3f3504f4u + (uint32_t)i * 2048u;
        x[i] = u2f(u);
    }
    int n = N;
    vvlog2f(y2, x, &n);
    vvlogf(ye, x, &n);
    vvlog10f(y10, x, &n);

    int d_e_from_2 = 0, d_2_from_e = 0, d_10_from_2 = 0;
    const float LN2 = u2f(0x3f317218u);
    const float LOG2E = u2f(0x3fb8aa3bu);
    const float LOG10_2 = u2f(0x3e9a209bu);
    for (int i = 0; i < N; i++) {
        if (f2u(LN2 * y2[i]) != f2u(ye[i])) d_e_from_2++;
        if (f2u(LOG2E * ye[i]) != f2u(y2[i])) d_2_from_e++;
        if (f2u(LOG10_2 * y2[i]) != f2u(y10[i])) d_10_from_2++;
    }
    printf("On [sqrt(2)/2, sqrt(2)] (N=%d): LN2*vv2==vve diffs=%d, LOG2E*vve==vv2 diffs=%d, LOG10_2*vv2==vv10 diffs=%d\n",
           N, d_e_from_2, d_2_from_e, d_10_from_2);

    /* Check why vvlog2f(2^e * m) differed from (float)e + vvlog2f(m)! */
    printf("\nInspect e-add diffs carefully (compare fma vs add for e = -126, -1, 1, 10):\n");
    for (int i = 0; i < 16; i++) {
        uint32_t mu = 0x3f3514f4u + i * 0x1000u;
        float m = u2f(mu);
        float x1 = ldexpf(m, 1);
        float x10 = ldexpf(m, 10);
        float xm126 = ldexpf(m, -126);
        int one = 1;
        float ym, y_1, y_10, y_m126;
        vvlog2f(&ym, &m, &one);
        vvlog2f(&y_1, &x1, &one);
        vvlog2f(&y_10, &x10, &one);
        vvlog2f(&y_m126, &xm126, &one);
        float em, e1, e10, em126;
        vvlogf(&em, &m, &one);
        vvlogf(&e1, &x1, &one);
        vvlogf(&e10, &x10, &one);
        vvlogf(&em126, &xm126, &one);
        printf("  m=0x%08x: ym=0x%08x  (1+ym)=0x%08x vs y_1=0x%08x (diff=%d)  (-126+ym)=0x%08x vs y_m126=0x%08x (diff=%d)  fma(LOG2E,em,-126)=0x%08x (diff=%d)\n",
               mu, f2u(ym),
               f2u(1.0f + ym), f2u(y_1), (int)f2u(y_1) - (int)f2u(1.0f + ym),
               f2u(-126.0f + ym), f2u(y_m126), (int)f2u(y_m126) - (int)f2u(-126.0f + ym),
               f2u(fmaf(LOG2E, em, -126.0f)), (int)f2u(y_m126) - (int)f2u(fmaf(LOG2E, em, -126.0f)));
    }

    /* Check vvlog2f(m) / (m-1) for very small f = m - 1: k = 1..16 */
    printf("\nvvlog2f(1 + k*2^-23) and (y - f*LOG2E)/f^2:\n");
    for (int k = -8; k <= 8; k++) {
        if (k == 0) continue;
        float m = u2f(0x3f800000u + k);
        float y2v, yev;
        int one = 1;
        vvlog2f(&y2v, &m, &one);
        vvlogf(&yev, &m, &one);
        double f = (double)m - 1.0;
        printf("  k=%+2d f=%+.3e: vv2=%a(0x%08x) exact=%a(0x%08x) diff=%+.3e  vve=%a(0x%08x) exact_e=%a(0x%08x)\n",
               k, f, y2v, f2u(y2v), (float)log2((double)m), f2u((float)log2((double)m)),
               (double)y2v - log2((double)m),
               yev, f2u(yev), (float)log((double)m), f2u((float)log((double)m)));
    }

    /* Check if vvlog2f has a lookup table! Look at error vs m with fine steps in [0.707, 1.414] */
    printf("\nCheck for table discontinuities in vvlog2f over [0x3f3504f4, 0x3fb504f3]:\n");
    const int CH = 65536;
    float *bx = malloc(CH * 4);
    float *by = malloc(CH * 4);
    double prev = 0;
    int njumps = 0;
    for (uint32_t base = 0x3f3504f4u; base < 0x3fb504f3u; base += CH) {
        int cnt = (base + CH <= 0x3fb504f3u) ? CH : (int)(0x3fb504f3u - base);
        for (int i = 0; i < cnt; i++) bx[i] = u2f(base + i);
        vvlog2f(by, bx, &cnt);
        for (int i = 0; i < cnt; i++) {
            double err = (double)by[i] - log2((double)bx[i]);
            if ((base > 0x3f3504f4u || i > 0) && fabs(err - prev) > 3e-8) {
                if (njumps < 20)
                    printf("  JUMP at 0x%08x (%a): %+.4e -> %+.4e (delta=%+.4e)\n",
                           base + i, bx[i], prev, err, err - prev);
                njumps++;
            }
            prev = err;
        }
    }
    printf("Total jumps (>3e-8) in [sqrt(2)/2, sqrt(2)]: %d\n", njumps);
    free(bx); free(by);
    return 0;
}
