#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* Fine scan of avg_err across [0.7071, 1.4142] in 128 bins of 65536 floats?
     * Even better: scan [1.0, 1.4142] at every 0x00010000 (1/128 step in mantissa)
     * averaging 2048 floats around each point, and also check around exact power-of-2 boundaries! */
    printf("Fine scan across [0x3f800000, 0x3fb50000] step 0x4000 (1/512 of [1,2]):\n");
    for (uint32_t u = 0x3f800000u; u < 0x3fb50000u; u += 0x00010000u) {
        /* average over 4096 floats in [u, u+0x1000) and [u+0x8000, u+0x9000) and [u+0xf000, u+0x10000) */
        double s0 = 0, s1 = 0, s2 = 0;
        float xs[1024], ys[1024];
        int n = 1024;
        for (int k = 0; k < n; k++) xs[k] = u2f(u + k);
        vvlog2f(ys, xs, &n);
        for (int k = 0; k < n; k++) s0 += (double)ys[k] - log2((double)xs[k]);

        for (int k = 0; k < n; k++) xs[k] = u2f(u + 0x7c00u + k);
        vvlog2f(ys, xs, &n);
        for (int k = 0; k < n; k++) s1 += (double)ys[k] - log2((double)xs[k]);

        for (int k = 0; k < n; k++) xs[k] = u2f(u + 0xfc00u + k);
        vvlog2f(ys, xs, &n);
        for (int k = 0; k < n; k++) s2 += (double)ys[k] - log2((double)xs[k]);

        printf("  0x%08x (%.5f): start=%+10.3e  mid=%+10.3e  end=%+10.3e\n",
               u, u2f(u), s0/n, s1/n, s2/n);
    }

    /* Also check if vvlog2f(x) == exact f32(log2(x))? Count ULPs over [0.7071, 1.4142]! */
    const int CH = 65536;
    float *bx = malloc(CH * 4);
    float *by = malloc(CH * 4);
    int hist[7] = {0}; /* -3..+3 ulp */
    double max_err = 0;
    uint32_t max_u = 0;
    for (uint32_t base = 0x3f3504f4u; base < 0x3fb504f4u; base += CH) {
        int cnt = (base + CH <= 0x3fb504f4u) ? CH : (int)(0x3fb504f4u - base);
        for (int i = 0; i < cnt; i++) bx[i] = u2f(base + i);
        vvlog2f(by, bx, &cnt);
        for (int i = 0; i < cnt; i++) {
            double ex = log2((double)bx[i]);
            float exf = (float)ex;
            int d = (int)f2u(by[i]) - (int)f2u(exf);
            if (by[i] < 0) d = -d; /* signed error in ULPs */
            int idx = d + 3;
            if (idx < 0) idx = 0;
            if (idx > 6) idx = 6;
            hist[idx]++;
            double e = fabs((double)by[i] - ex);
            if (e > max_err) { max_err = e; max_u = base + i; }
        }
    }
    printf("\nULP histogram vs (float)log2(x) over ALL 8,388,608 floats in [sqrt(2)/2, sqrt(2)]:\n");
    for (int i = 0; i < 7; i++) printf("  ulp=%+d: %d\n", i - 3, hist[i]);
    printf("  max_abs_err = %.4e at 0x%08x (%a)\n", max_err, max_u, u2f(max_u));
    free(bx); free(by);
    return 0;
}
