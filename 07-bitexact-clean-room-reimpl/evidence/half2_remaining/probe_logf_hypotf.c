#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static uint32_t rng = 0x31415926u;
static uint32_t xorshift32(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng = x;
}

int main(void) {
    /* ===== PART 1: hypotf ===== */
    printf("=== 1. Probe hypotf ===\n");
    int d_mul = 0, d_fma = 0;
    for (int i = 0; i < 2000000; i++) {
        uint32_t ux = xorshift32(), uy = xorshift32();
        /* Avoid NaN/Inf in random loop first */
        if ((ux & 0x7f800000u) == 0x7f800000u) ux &= 0x7f7fffffu;
        if ((uy & 0x7f800000u) == 0x7f800000u) uy &= 0x7f7fffffu;
        float x = u2f(ux), y = u2f(uy);
        float ref = hypotf(x, y);
        double dx = (double)x, dy = (double)y;
        float c_mul = (float)sqrt(dx * dx + dy * dy);
        float c_fma = (float)sqrt(fma(dx, dx, dy * dy));
        if (f2u(c_mul) != f2u(ref)) {
            if (d_mul < 5) printf("  hypotf mul DIFF x=%a y=%a: ref=0x%08x mul=0x%08x fma=0x%08x\n",
                                  x, y, f2u(ref), f2u(c_mul), f2u(c_fma));
            d_mul++;
        }
        if (f2u(c_fma) != f2u(ref)) {
            if (d_fma < 5) printf("  hypotf fma DIFF x=%a y=%a: ref=0x%08x mul=0x%08x fma=0x%08x\n",
                                  x, y, f2u(ref), f2u(c_mul), f2u(c_fma));
            d_fma++;
        }
    }
    printf("hypotf (2M random finite): mul_diffs=%d  fma_diffs=%d\n", d_mul, d_fma);

    /* Test hypotf with same-exponent pairs (hardest for double rounding!) and subnormals/overflows */
    int d_same_mul = 0, d_same_fma = 0;
    for (int i = 0; i < 2000000; i++) {
        uint32_t e = (xorshift32() % 253 + 1) << 23;
        float x = u2f(e | (xorshift32() & 0x7fffffu));
        float y = u2f(e | (xorshift32() & 0x7fffffu));
        float ref = hypotf(x, y);
        double dx = (double)x, dy = (double)y;
        if (f2u((float)sqrt(dx * dx + dy * dy)) != f2u(ref)) d_same_mul++;
        if (f2u((float)sqrt(fma(dx, dx, dy * dy))) != f2u(ref)) d_same_fma++;
    }
    printf("hypotf (2M same-exponent): mul_diffs=%d  fma_diffs=%d\n", d_same_mul, d_same_fma);

    /* Test hypotf edge cases */
    float hedges[] = {
        0.0f, -0.0f, 1.0f, -1.0f, u2f(1), u2f(0x007fffff), u2f(0x7f7fffff),
        INFINITY, -INFINITY, NAN, u2f(0x7fc01234), u2f(0x7fa01234)
    };
    int nh = sizeof(hedges)/sizeof(hedges[0]);
    printf("hypotf special cases where (float)sqrt(dx*dx+dy*dy) != hypotf:\n");
    for (int i = 0; i < nh; i++) {
        for (int j = 0; j < nh; j++) {
            float ref = hypotf(hedges[i], hedges[j]);
            double dx = (double)hedges[i], dy = (double)hedges[j];
            float cand = (float)sqrt(dx * dx + dy * dy);
            if (f2u(cand) != f2u(ref)) {
                printf("  x=0x%08x y=0x%08x -> ref=0x%08x (%a) cand=0x%08x (%a)\n",
                       f2u(hedges[i]), f2u(hedges[j]), f2u(ref), ref, f2u(cand), cand);
            }
        }
    }

    /* ===== PART 2: logf (and log10f) ===== */
    printf("\n=== 2. Probe logf & log10f diffs vs (float)log((double)x) on [0.5, 2.0) ===\n");
    int d_log = 0, d_log10 = 0;
    int bins64[64] = {0}, bins128[128] = {0};
    double max_err_log = 0, max_err_log10 = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
        float x = u2f(u);
        float y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            if (d_log < 20) {
                double ulp = ldexp(1.0, (int)((f2u(exf) >> 23) & 0xff) - 127 - 23);
                double mid = 0.5 * ((double)y + (double)exf);
                printf("  logf diff 0x%08x (m=%.7f): logf=0x%08x ex=0x%08x (mid-ex)/ulp=%+.5f\n",
                       u, x, f2u(y), f2u(exf), (mid - ex) / ulp);
            }
            bins64[(u >> 17) & 63]++;
            bins128[(u >> 16) & 127]++;
            double e = fabs((double)y - ex);
            if (e > max_err_log) max_err_log = e;
            d_log++;
        }
        float y10 = log10f(x);
        double ex10 = log10((double)x);
        float ex10f = (float)ex10;
        if (f2u(y10) != f2u(ex10f)) {
            if (d_log10 < 10) {
                double ulp = ldexp(1.0, (int)((f2u(ex10f) >> 23) & 0xff) - 127 - 23);
                double mid = 0.5 * ((double)y10 + (double)ex10f);
                printf("  log10f diff 0x%08x (m=%.7f): log10f=0x%08x ex=0x%08x (mid-ex)/ulp=%+.5f\n",
                       u, x, f2u(y10), f2u(ex10f), (mid - ex10) / ulp);
            }
            double e = fabs((double)y10 - ex10);
            if (e > max_err_log10) max_err_log10 = e;
            d_log10++;
        }
    }
    printf("On ALL 8,388,608 floats in [1.0, 2.0): logf diffs=%d, log10f diffs=%d\n", d_log, d_log10);

    /* Print where in the sub-interval (mod 2^17 for N=64, mod 2^16 for N=128) the logf diffs occur!
     * Look at the distribution of (u & 0x1ffff) for N=64, (u & 0xffff) for N=128, (u & 0x3ffff) for N=32, (u & 0x7ffff) for N=16! */
    printf("\nPhase histogram of logf diffs inside sub-intervals (8 phase buckets each):\n");
    for (int lgN = 3; lgN <= 8; lgN++) {
        int shift = 23 - lgN;
        uint32_t mask = (1u << shift) - 1u;
        int ph[8] = {0};
        for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
            float x = u2f(u);
            if (f2u(logf(x)) != f2u((float)log((double)x))) {
                int p = (int)(((u & mask) * 8ULL) >> shift);
                ph[p]++;
            }
        }
        printf("  N=%3d: [%3d %3d %3d %3d %3d %3d %3d %3d]\n",
               1 << lgN, ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]);
    }
    return 0;
}
