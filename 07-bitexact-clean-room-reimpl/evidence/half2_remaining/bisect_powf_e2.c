#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;
    double EXP2_T[128];
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    double E1 = 0x1.62e4453e0fbf9p-1;
    double l2_10 = 3.0 + p_log2(1.25);

    struct { float x; uint32_t uy; } pts[] = {
        { 10.0f, 0x3a223c5au }, { 10.0f, 0xbfb7847fu },
        { 10.0f, 0x3ebdc4d8u }, {  2.0f, 0xbc3b0a77u },
        { 10.0f, 0xb99c0da3u }, { 10.0f, 0xb9d941eau },
        { 10.0f, 0xbb312dabu },
    };
    double e2_lo = 0.0, e2_hi = 1.0;
    for (int i = 0; i < 7; i++) {
        float y = u2f(pts[i].uy);
        double t = (pts[i].x == 2.0f) ? (double)y : ((double)y * l2_10);
        double kd = round(t * 128.0); int64_t k = (int64_t)kd;
        double re = t - kd * (1.0 / 128.0);
        double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
        float a = p_powf(pts[i].x, y);
        double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
        double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
        double r2 = re * re;
        double bound_lo = (lo - E1 * re) / r2;
        double bound_hi = (hi - E1 * re) / r2;
        printf("pt %d (x=%.0f y=%08x re=%+.5e): E2 in [%a, %a]\n", i, pts[i].x, pts[i].uy, re, bound_lo, bound_hi);
        if (bound_lo > e2_lo) e2_lo = bound_lo;
        if (bound_hi < e2_hi) e2_hi = bound_hi;
    }
    printf("INTERSECTION: E2 in [%a, %a] (gap=%+.3e, mid=%a)\n",
           e2_lo, e2_hi, e2_hi - e2_lo, 0.5*(e2_lo + e2_hi));
    return 0;
}
