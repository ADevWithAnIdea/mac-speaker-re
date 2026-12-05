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

    for (int e = 20; e <= 78; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int n_alt_bel = 0, n_alt_abv = 0, n_other = 0;
        double max_bel = 0, max_abv = 0;
        for (uint32_t j = 0; j < 50000; j++) {
            uint32_t u = base + j * 157;
            float x = u2f(u);
            double dx = (double)x;
            double ds = p_sin(dx), dc = p_cos(dx);
            double t = asin(ds);
            double t_alt = (t >= 0 ? M_PI - t : -M_PI - t);
            float a = p_sinf(x);
            float m1 = (float)eval_S9(t);
            if (f2u(a) != f2u(m1)) {
                float m2 = (float)eval_S9(t_alt);
                if (f2u(a) == f2u(m2)) {
                    double dt = M_PI/2.0 - fabs(t);
                    if (dc * ds > 0) { n_alt_bel++; if (dt > max_bel) max_bel = dt; }
                    else             { n_alt_abv++; if (dt > max_abv) max_abv = dt; }
                } else {
                    n_other++;
                }
            }
        }
        if (n_alt_bel + n_alt_abv > 0 || e <= 36)
            printf("exp=%2d: bel=%3d(%.4f) abv=%3d(%.4f) oth=%d\n",
                   e, n_alt_bel, max_bel, n_alt_abv, max_abv, n_other);
    }
    return 0;
}
