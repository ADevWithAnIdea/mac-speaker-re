#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;

static const double F_S3 = -0x1.55554526896fcp-3;
static const double F_S5 =  0x1.11073afcc5e7dp-7;
static const double F_S7 = -0x1.9943e0dfb6049p-13;
static const double F_C2 = -0x1.ffffffcb82acap-2;
static const double F_C4 =  0x1.55553c78802f1p-5;
static const double F_C6 = -0x1.6c07f15eaa9e4p-10;
static const double F_C8 =  0x1.99169d3406e68p-16;

static inline double eval_S7(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r);
}
static inline double eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0);
}

int main(void) {
    float (*volatile p_cosf)(float) = cosf;
    for (int e = 5; e <= 14; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d1 = 0, d2 = 0;
        uint32_t first_d1 = 0, last_d2 = 0;
        for (uint32_t u = base; u < base + 0x800000u; u++) {
            float x = u2f(u);
            double dx = (double)x;
            double qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            uint32_t a = f2u(p_cosf(x));
            double r1 = fma(-qd, PIO2_HI, dx);
            double r2 = fma(-qd, PIO2_LO, r1);
            double v1 = (q & 1) ? eval_S7(r1) : eval_C8(r1);
            double v2 = (q & 1) ? eval_S7(r2) : eval_C8(r2);
            if ((q + 1) & 2) { v1 = -v1; v2 = -v2; }
            if (f2u((float)v1) != a) { d1++; if (!first_d1) first_d1 = u; }
            if (f2u((float)v2) != a) { d2++; last_d2 = u; }
        }
        printf("cosf exp=%2d (full 8.38M): fma1=%5d (first=%08x %.6g)  fma2=%3d (last=%08x %.6g)\n",
               e, d1, first_d1, u2f(first_d1), d2, last_d2, u2f(last_d2));
    }
    return 0;
}
