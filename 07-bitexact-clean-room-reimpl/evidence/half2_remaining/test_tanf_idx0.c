#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpio2_106.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double TO[7] = {
    0x1.55559bdd4aaf6p-2, 0x1.10feafb7e6742p-3, 0x1.bd40ccacd483ap-5,
    0x1.464557df921e2p-6, 0x1.cc6d92fb7fd03p-7, -0x1.d933e6d8f8a09p-9,
    0x1.8b8cd69031e46p-8
};
static inline double eval_T15(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, TO[6], TO[5]), TO[4]), TO[3]), TO[2]), TO[1]), TO[0]), r);
}

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double PIO2_HI = 0x1.921fb54442d18p+0;

    /* Test 6 indexing formulas across ALL 105 exponents e = 23..127! */
    const char *names[6] = {
        "k = (e-23)&~1 (step2,23)",
        "k = (e-24)&~1 (step2,24)",
        "k = (e-22)&~1 (step2,22)",
        "k = (e-23)    (step1,23)",
        "k = (e-24)    (step1,24)",
        "k = ((e-23)&~1)+1       "
    };
    for (int mode = 0; mode < 1; mode++) {
        int tot_d = 0, bad_exps = 0;
        for (int e = 23; e <= 127; e++) {
            int k = 0;
            if (mode == 0) k = (e >= 25) ? ((e - 23) & ~1) : 0;
            if (mode == 1) k = (e >= 26) ? ((e - 24) & ~1) : 0;
            if (mode == 2) k = (e >= 24) ? ((e - 22) & ~1) : 0;
            if (mode == 3) k = (e >= 24) ? (e - 23) : 0;
            if (mode == 4) k = (e >= 25) ? (e - 24) : 0;
            if (mode == 5) k = (e >= 25) ? (((e - 23) & ~1) + 1) : 0;
            uint32_t base = (uint32_t)(e + 127) << 23;
            int d = 0;
            for (uint32_t j = 0; j < 5000; j++) {
                float x = u2f(base + j * 1627);
                double dx = (double)x;
                double qh = dx * T2PI_HI[k];
                double qd = rint(qh);
                int64_t q = (int64_t)qd;
                double rt = fma(dx, T2PI_LO[k], qh - qd) * PIO2_HI;
                double v = (q & 1) ? (-1.0 / eval_T15(rt)) : eval_T15(rt);
                if (f2u((float)v) != f2u(p_tanf(x))) d++;
            }
            tot_d += d;
            if (d > 0) { printf("  e=%3d k=%3d: d=%d\n", e, k, d); bad_exps++; }
        }
        printf("mode %d [%s]: tot_diffs=%5d / 525,000, bad_exps=%3d\n", mode, names[mode], tot_d, bad_exps);
    }
    return 0;
}
