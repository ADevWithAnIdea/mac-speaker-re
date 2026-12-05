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
    /* Compare exact error curve of vvlog2f(m) - log2(m) in [sqrt(2)/2, sqrt(2)]
     * Plot at 32 evenly spaced points in m, and check symmetry in t = (m-1)/(m+1) vs asymmetry in f = m - 1!
     * Wait: if vvlog2f uses t = (m-1)/(m+1), then t(1/m) = -t(m), so error(1/m) == -error(m) up to rounding! */
    printf("Check odd symmetry of (vvlog2f(m) - log2(m)) under m <-> 1/m:\n");
    for (int i = 1; i <= 15; i++) {
        double md = 1.0 - i * 0.019; /* down to ~0.715 */
        float m1 = (float)md;
        float m2 = (float)(1.0 / (double)m1);
        float y1, y2;
        int one = 1;
        vvlog2f(&y1, &m1, &one);
        vvlog2f(&y2, &m2, &one);
        double e1 = (double)y1 - log2((double)m1);
        double e2 = (double)y2 - log2((double)m2);
        printf("  m1=%.5f e1=%+10.3e | m2=%.5f e2=%+10.3e | e1+e2=%+10.3e | e1-e2=%+10.3e\n",
               m1, e1, m2, e2, e1 + e2, e1 - e2);
    }

    /* Check error at 64 points across [sqrt(2)/2, sqrt(2)] to see equioscillation ripples (count zeros / extrema!) */
    printf("\nError ripples vvlog2f(m) - log2(m) across [0.7071, 1.4142] (averaged over 256 adjacent floats to kill rounding noise!):\n");
    for (int i = 0; i <= 40; i++) {
        uint32_t u0 = 0x3f3504f4u + (uint32_t)((double)i * (0x3fb504f3u - 0x3f3504f4u - 256) / 40.0);
        float xs[256], ys[256];
        for (int k = 0; k < 256; k++) xs[k] = u2f(u0 + k);
        int n = 256;
        vvlog2f(ys, xs, &n);
        double sum_e = 0;
        for (int k = 0; k < 256; k++) sum_e += (double)ys[k] - log2((double)xs[k]);
        double avg_e = sum_e / 256.0;
        double m = (double)u2f(u0 + 128);
        double t = (m - 1.0) / (m + 1.0);
        printf("  i=%2d m=%.5f t=%+.5f: avg_err = %+11.4e\n", i, m, t, avg_e);
    }
    return 0;
}
