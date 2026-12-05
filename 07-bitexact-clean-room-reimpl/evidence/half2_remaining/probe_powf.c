#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint64_t rng_s = 0x123456789abcdef1ULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_pow)(double, double) = pow;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;

    /* 1. Probe powf(10.0f, y) across y in [0.001, 38.5] */
    int d_pow64 = 0, d_exp2log2 = 0, max_ulp = 0, total = 0;
    for (uint32_t u = 0x3b000000u; u < 0x421a0000u; u += 13) {
        float y = u2f(u);
        float a = p_powf(10.0f, y);
        float b = (float)p_pow(10.0, (double)y);
        float c = (float)p_exp2((double)y * p_log2(10.0));
        total++;
        if (f2u(a) != f2u(b)) {
            d_pow64++;
            int ulp = abs((int)(f2u(a) - f2u(b)));
            if (ulp > max_ulp) max_ulp = ulp;
            if (d_pow64 <= 10)
                printf("powf(10, %.9g): apple=%08x d64=%08x (diff=%+d) frac(y*log2(10))=%.6f\n",
                       y, f2u(a), f2u(b), (int)(f2u(a)-f2u(b)),
                       (double)y * p_log2(10.0) - floor((double)y * p_log2(10.0)));
        }
        if (f2u(a) != f2u(c)) d_exp2log2++;
    }
    printf("powf(10, y) [%d pts]: vs (float)pow(10,y)=%d (max_ulp=%d), vs (float)exp2(y*log2(10))=%d\n",
           total, d_pow64, max_ulp, d_exp2log2);

    /* 2. Probe general powf(x, y) across 1M random positive finite (x, y) in normal output range */
    int gd_pow = 0, gd_e2l2 = 0, gmax_ulp = 0, gtot = 0;
    for (int i = 0; i < 1000000; i++) {
        /* x in [2^-20, 2^20], y such that |y * log2(x)| < 120 */
        uint32_t ux = ((107u + (xorshift32() % 41u)) << 23) | (xorshift32() & 0x7fffffu);
        float x = u2f(ux);
        double lx = p_log2((double)x);
        double ymax = 120.0 / (fabs(lx) + 0.1);
        if (ymax > 100.0) ymax = 100.0;
        double yd = (((double)xorshift32() / 4294967296.0) * 2.0 - 1.0) * ymax;
        float y = (float)yd;
        float a = p_powf(x, y);
        float b = (float)p_pow((double)x, (double)y);
        float c = (float)p_exp2((double)y * p_log2((double)x));
        gtot++;
        if (f2u(a) != f2u(b)) {
            gd_pow++;
            int ulp = abs((int)(f2u(a) - f2u(b)));
            if (ulp > gmax_ulp) gmax_ulp = ulp;
        }
        if (f2u(a) != f2u(c)) gd_e2l2++;
    }
    printf("general powf(x, y) [%d pts]: vs pow64=%d (max_ulp=%d), vs exp2(y*log2)=%d\n",
           gtot, gd_pow, gmax_ulp, gd_e2l2);

    /* 3. Probe powf(x, 1.0f) and powf(2.0f, y) to isolate log2 vs exp2 halves! */
    int d_2y = 0, d_x2 = 0, d_xhalf = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u += 13) {
        float t = u2f(u);
        if (f2u(p_powf(2.0f, t)) != f2u((float)p_exp2((double)t))) d_2y++;
        if (f2u(p_powf(t, 2.0f)) != f2u((float)((double)t * (double)t))) d_x2++;
        if (f2u(p_powf(t, 0.5f)) != f2u((float)sqrt((double)t))) d_xhalf++;
    }
    printf("On [1, 2) (~645k pts): powf(2,y) vs exp2=%d, powf(x,2) vs x^2=%d, powf(x,0.5) vs sqrt=%d\n",
           d_2y, d_x2, d_xhalf);
    return 0;
}
