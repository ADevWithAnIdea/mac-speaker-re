#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;
    double EXP2_T[128];
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    double E1 = 0x1.62e4453e0fbf9p-1, E2 = 0x1.ebfbdfeff1fe7p-3;
    double l2_10 = 3.0 + p_log2(1.25);

    int d10 = 0;
    for (uint32_t u = 0x35000000u; u < 0x421a0000u; u++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            if (y == 1.0f || y < -45.0f || y > 38.5f) continue;
            double t = (double)y * l2_10;
            double kd = round(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(re, fma(re, E2, E1), 1.0);
            float a = p_powf(10.0f, y);
            if (f2u((float)v) != f2u(a)) {
                d10++;
                double mid = 0.5 * ((double)a + (double)(float)v);
                printf("diff #%d: y=%.9g (%08x) t=%.10f j=%d re=%+.6e (v-mid)/scale=%+.3e a=%08x m=%08x\n",
                       d10, y, f2u(y), t, (int)(k&127), re, (v - mid) / scale, f2u(a), f2u((float)v));
            }
        }
    }
    printf("Total d10 = %d\n", d10);

    /* Also test if l2_10 is computed as (double)e + LOG2_T[32] (exact 53-bit) vs fma / double-double!
       Check (3.0 + log2(1.25)) vs log2(10.0) */
    printf("3.0 + log2(1.25) = %a, log2(10.0) = %a\n", 3.0 + p_log2(1.25), p_log2(10.0));
    /* Check if E1, E2 are float32 or exact double! */
    printf("E1=%a E2=%a\n", E1, E2);
    return 0;
}
