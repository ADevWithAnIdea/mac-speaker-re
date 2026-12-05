#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static const double PI_D = 0x1.921fb54442d18p+1;
static const double L_S3 = -0x1.55553c1e9ecdbp-3;
static const double L_S5 =  0x1.110c75604d1c1p-7;
static const double L_S7 = -0x1.9f0850ac24796p-13;
static const double L_S9 =  0x1.5869c6ba70ed4p-19;

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    uint32_t us[5] = { 0x5b795daeu, 0x58a0df8du, 0x61ff81d1u, 0x6f483ce1u, 0x7db335a3u };
    int is_c[5] = { 0, 1, 1, 1, 1 };
    for (int i = 0; i < 5; i++) {
        uint32_t ax = us[i];
        float x = u2f(ax);
        int e = (int)(ax >> 23) - 127, idx = (e - 23) >> 1;
        double dx = (double)x, q_hi = dx * INVPI_HI[idx];
        double q = is_c[i] ? rint(q_hi + 0.5) : rint(q_hi);
        double rem = is_c[i] ? ((q_hi + 0.5) - q) : (q_hi - q);
        double f = fma(dx, INVPI_LO[idx], rem);
        if (((int64_t)q) & 1) f = -f;
        double t = f * PI_D, t2 = t * t;
        double r = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
        float a = is_c[i] ? p_cosf(x) : p_sinf(x);
        double mid = 0.5 * ((double)a + (double)(float)r);
        /* Also check cosf with q_hi - 0.5 instead of q_hi + 0.5! */
        double q2 = rint(q_hi - 0.5);
        double rem2 = (q_hi - 0.5) - q2;
        double f2 = fma(dx, INVPI_LO[idx], rem2);
        if ((((int64_t)q2) & 1) == 0) f2 = -f2; /* sin(x + pi/2) = -sin(x - pi/2) */
        double t_2 = f2 * PI_D, t2_2 = t_2 * t_2;
        double r2 = fma(t_2*t2_2, fma(t2_2, fma(t2_2, fma(t2_2, L_S9, L_S7), L_S5), L_S3), t_2);
        /* Also check q_hi_cos = fma(dx, INVPI_HI[idx], 0.5) vs (dx*INVPI_HI + 0.5)! */
        double qh3 = fma(dx, INVPI_HI[idx], 0.5), q3 = rint(qh3);
        double f3 = fma(dx, INVPI_LO[idx], qh3 - q3);
        if (((int64_t)q3) & 1) f3 = -f3;
        double t_3 = f3 * PI_D, t2_3 = t_3 * t_3;
        double r3 = fma(t_3*t2_3, fma(t2_3, fma(t2_3, fma(t2_3, L_S9, L_S7), L_S5), L_S3), t_3);

        printf("%s u=%08x e=%3d idx=%2d q_hi=%.10g f=%+.15f t=%+.12f r-mid=%+.3e | a=%08x r=%08x r2=%08x r3=%08x\n",
               is_c[i]?"COS":"SIN", ax, e, idx, q_hi, f, t, r - mid,
               f2u(a), f2u((float)r), f2u((float)r2), f2u((float)r3));
    }
    return 0;
}
