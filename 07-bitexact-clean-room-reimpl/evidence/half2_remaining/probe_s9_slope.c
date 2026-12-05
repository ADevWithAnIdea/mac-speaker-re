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

    /* For e=26, 27, 28, 29, 30, 58: find exact ratio (pi/2 - |t|) / x for alt points! */
    int exps[] = { 25, 26, 27, 28, 29, 30, 58 };
    for (int ei = 0; ei < 7; ei++) {
        int e = exps[ei];
        uint32_t base = (uint32_t)(e + 127) << 23;
        printf("\n=== exp=%d (2^%d = %.6g) ===\n", e, e, ldexp(1.0, e));
        /* Divide mantissa [1, 2) into 4 quarters and find max (pi/2 - |t|) in each quarter! */
        double qmax[4] = {0};
        double qmin_normal[4] = {10, 10, 10, 10};
        for (uint32_t j = 0; j < 400000; j++) {
            uint32_t u = base + j * 19;
            float x = u2f(u);
            double dx = (double)x;
            double ds = p_sin(dx), dc = p_cos(dx);
            double t = asin(ds);
            double t_alt = (t >= 0 ? M_PI - t : -M_PI - t);
            float a = p_sinf(x);
            float m1 = (float)eval_S9(t);
            float m2 = (float)eval_S9(t_alt);
            if (f2u(m1) == f2u(m2)) continue; /* ambiguous point */
            double dt = M_PI/2.0 - fabs(t);
            int is_bel = (dc * ds > 0);
            int target_side = (e == 25 || e == 26) ? 1 : 0; /* 1=bel, 0=abv */
            if (is_bel != target_side) continue;
            int qtr = (int)((u & 0x7fffffu) >> 21); /* 0..3 */
            if (f2u(a) == f2u(m2)) {
                if (dt > qmax[qtr]) qmax[qtr] = dt;
            } else if (f2u(a) == f2u(m1)) {
                if (dt < qmin_normal[qtr]) qmin_normal[qtr] = dt;
            }
        }
        for (int q = 0; q < 4; q++) {
            double xmid = ldexp(1.0 + (q + 0.5) * 0.25, e);
            printf("  qtr %d (x~%.4g): max_alt_dt=%.6f, min_norm_dt=%.6f, (dt/pi)/x=%.4e\n",
                   q, xmid, qmax[q], qmin_normal[q], (qmax[q] / M_PI) / xmid);
        }
    }
    return 0;
}
