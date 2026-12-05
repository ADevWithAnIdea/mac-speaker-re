#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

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

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    double (*volatile p_sin)(double) = sin;
    double (*volatile p_cos)(double) = cos;

    /* For each exponent e=24..64, tightly bracket delta_c = (dt / pi) / x using both bel (+1) and abv (-1) */
    for (int e = 24; e <= 64; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        double max_bel = 0, min_bel_norm = 1e9;
        double max_abv = 0, min_abv_norm = 1e9;
        for (uint32_t j = 0; j < 200000; j++) {
            uint32_t u = base + j * 41;
            float x = u2f(u);
            double dx = (double)x;
            double ds = p_sin(dx), dc = p_cos(dx);
            double t = asin(ds);
            double t_alt = (t >= 0 ? M_PI - t : -M_PI - t);
            float a = p_sinf(x);
            float m1 = (float)eval_S9(t);
            float m2 = (float)eval_S9(t_alt);
            if (f2u(m1) == f2u(m2)) continue;
            double dt = M_PI/2.0 - fabs(t);
            double dc_est = (dt / M_PI) / dx;
            if (dt > 0.12) continue; /* filter out rare rounding edge cases */
            if (dc * ds > 0) {
                if (f2u(a) == f2u(m2)) { if (dc_est > max_bel) max_bel = dc_est; }
                else if (f2u(a) == f2u(m1)) { if (dc_est < min_bel_norm) min_bel_norm = dc_est; }
            } else {
                if (f2u(a) == f2u(m2)) { if (dc_est > max_abv) max_abv = dc_est; }
                else if (f2u(a) == f2u(m1)) { if (dc_est < min_abv_norm) min_abv_norm = dc_est; }
            }
        }
        double val = 0;
        const char *sgn = " 0";
        if (max_bel > 0 && max_bel > max_abv) { val = 0.5*(max_bel + min_bel_norm); sgn = "+1"; }
        else if (max_abv > 0)                 { val = -0.5*(max_abv + min_abv_norm); sgn = "-1"; }
        /* Express val * 2^(e+6) to see exact normalized error! */
        printf("e=%2d (%s): dc=%+.5e  dc*2^(e+6)=%+.5f  [bel:%.3e..%.3e abv:%.3e..%.3e]\n",
               e, sgn, val, val * ldexp(1.0, e + 6), max_bel, min_bel_norm, max_abv, min_abv_norm);
    }
    return 0;
}
