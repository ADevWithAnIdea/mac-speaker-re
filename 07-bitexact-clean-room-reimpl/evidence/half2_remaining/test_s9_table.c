#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double S3 = -0x1.55553c1e4cb45p-3;
static const double S5 =  0x1.110c7557a9ac2p-7;
static const double S7 = -0x1.9f084f36d84aap-13;
static const double S9 =  0x1.5869b16057741p-19;

static inline double eval_S9(double t) {
    double t2 = t * t;
    return fma(t * t2, fma(t2, fma(t2, fma(t2, S9, S7), S5), S3), t);
}

static inline float my_sinf_large(float x) {
    uint32_t u = f2u(x);
    int e = (int)((u >> 23) & 0xff) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double q_hi = dx * INVPI_HI[idx];
    double q = rint(q_hi);
    double frac = fma(dx, INVPI_LO[idx], q_hi - q);
    double t = frac * M_PI;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

static inline float my_cosf_large(float x) {
    uint32_t u = f2u(x);
    int e = (int)((u >> 23) & 0xff) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double q_hi = dx * INVPI_HI[idx];
    double q = rint(q_hi + 0.5);
    double frac = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q);
    double t = frac * M_PI;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;

    int tot_s = 0, tot_c = 0;
    for (int e = 7; e <= 127; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int ds = 0, dc = 0;
        for (uint32_t j = 0; j < 20000; j++) {
            uint32_t u = base + j * 409;
            float x = u2f(u);
            if (f2u(my_sinf_large(x)) != f2u(p_sinf(x))) ds++;
            if (e >= 26) {
                if (f2u(my_cosf_large(x)) != f2u(p_cosf(x))) dc++;
            }
        }
        tot_s += ds;
        tot_c += dc;
        if (ds > 2 || dc > 2 || e == 7 || e == 25 || e == 26 || e == 27 || e == 58 || e == 127)
            printf("exp=%3d (idx=%2d): sin_diffs=%4d / 20k, cos_diffs=%4d / 20k\n",
                   e, (e >= 25 ? (e - 23) >> 1 : 0), ds, dc);
    }
    printf("TOTAL across ALL 121 exponents (2.42M sin, 2.04M cos): sin=%d, cos=%d\n", tot_s, tot_c);
    return 0;
}
