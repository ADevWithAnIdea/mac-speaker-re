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

    /* For exp = 23..32, find the EXACT min and max of (frac_x_over_pi) where apple matches S9(pi-t) instead of S9(t)! */
    for (int e = 22; e <= 34; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int n_alt = 0, n_other = 0;
        double min_pos_t = 10, max_neg_t = -10;
        double max_dt_pos = 0, max_dt_neg = 0;
        /* Also check sign of cos(x) * sin(x) (which tells us whether t_exact is approaching +pi/2 from below or above!) */
        int q_cnt[4] = {0};
        for (uint32_t j = 0; j < 200000; j++) {
            uint32_t u = base + j * 41;
            float x = u2f(u);
            double dx = (double)x;
            double ds = p_sin(dx), dc = p_cos(dx);
            double t = asin(ds); /* in [-pi/2, pi/2] */
            double t_alt = (t >= 0 ? M_PI - t : -M_PI - t);
            float a = p_sinf(x);
            float m1 = (float)eval_S9(t);
            float m2 = (float)eval_S9(t_alt);
            if (f2u(a) != f2u(m1)) {
                if (f2u(a) == f2u(m2)) {
                    n_alt++;
                    /* quadrant from (ds, dc):
                       ds>0,dc>0 -> 0 (t in [0,pi/2], x mod 2pi in [0,pi/2])
                       ds>0,dc<0 -> 1 (x mod 2pi in [pi/2,pi])
                       ds<0,dc<0 -> 2 (x mod 2pi in [pi,3pi/2])
                       ds<0,dc>0 -> 3 (x mod 2pi in [3pi/2,2pi]) */
                    int q = (ds >= 0) ? (dc >= 0 ? 0 : 1) : (dc < 0 ? 2 : 3);
                    q_cnt[q]++;
                    double dt = M_PI/2.0 - fabs(t);
                    if (dc * ds > 0) { if (dt > max_dt_pos) max_dt_pos = dt; }
                    else             { if (dt > max_dt_neg) max_dt_neg = dt; }
                } else {
                    n_other++;
                }
            }
        }
        printf("exp=%2d: alt=%4d other=%2d q=[%3d,%3d,%3d,%3d] max_dt(below_pi/2)=%.5f max_dt(above_pi/2)=%.5f\n",
               e, n_alt, n_other, q_cnt[0], q_cnt[1], q_cnt[2], q_cnt[3], max_dt_pos, max_dt_neg);
    }
    return 0;
}
