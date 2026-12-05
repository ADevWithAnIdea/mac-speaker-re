#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static double avg_err_at(uint32_t u0, int w) {
    float xs[256], ys[256];
    for (int i = 0; i < w; i++) xs[i] = u2f(u0 + (uint32_t)i);
    int n = w;
    vvlog2f(ys, xs, &n);
    double s = 0;
    for (int i = 0; i < w; i++) s += (double)ys[i] - log2((double)xs[i]);
    return s / w;
}

int main(void) {
    /* Scan [0x3f800000, 0x3fa00000] with step 256, window 256, find where avg jumps by > 3e-9 */
    double prev = avg_err_at(0x3f800000u, 256);
    printf("Discontinuities in avg_err (step 256) in [1.0, 1.25]:\n");
    for (uint32_t u = 0x3f800100u; u < 0x3fa00000u; u += 256) {
        double cur = avg_err_at(u, 256);
        if (fabs(cur - prev) > 3e-9) {
            /* Refine to exact uint32_t by checking single-point jump in [u-256, u+256] */
            double best_d = 0;
            uint32_t best_u = u;
            float xs[520], ys[520];
            int n = 516;
            for (int i = 0; i < n; i++) xs[i] = u2f(u - 256 + i);
            vvlog2f(ys, xs, &n);
            for (int i = 16; i < n - 16; i++) {
                double s1 = 0, s2 = 0;
                for (int k = 0; k < 16; k++) {
                    s1 += (double)ys[i - 16 + k] - log2((double)xs[i - 16 + k]);
                    s2 += (double)ys[i + k] - log2((double)xs[i + k]);
                }
                double d = fabs(s2 - s1) / 16.0;
                if (d > best_d) { best_d = d; best_u = u - 256 + i; }
            }
            printf("  u=0x%08x (m=%.7f, 1/m=%.7f): %+.3e -> %+.3e (jump=%.3e)\n",
                   best_u, u2f(best_u), 1.0 / (double)u2f(best_u), prev, cur, best_d);
        }
        prev = cur;
    }
    return 0;
}
