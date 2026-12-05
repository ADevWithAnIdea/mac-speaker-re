#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[6]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[6][6];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1;
        double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0;
            for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a;
        double Pa[6] = {0};
        double aPa = 0.0;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j];
            aPa += a[i] * Pa[i];
        }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa);
        double alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

static inline double get_frac_sin(float x, int *neg_out) {
    uint32_t u = f2u(x);
    int e = (int)((u >> 23) & 0xff) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double q_hi = dx * INVPI_HI[idx];
    double q = rint(q_hi);
    double frac = fma(dx, INVPI_LO[idx], q_hi - q);
    *neg_out = (int)(((int64_t)q) & 1);
    return frac;
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;

    /* Collect tight constraints from ALL diffs + near-midpoints in [128, 256) */
    double s[6] = { -0x1.55553c1e4cb45p-3, 0x1.110c7557a9ac2p-7, -0x1.9f084f36d84aap-13, 0x1.5869b16057741p-19, 0, 0 };

    int cap = 300000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;

    /* Scan ALL of [128, 256) (8.38M floats) and keep constraints where |eval - mid| < 1e-10! */
    for (uint32_t u = 0x43000000u; u < 0x43800000u && n + 2 <= cap; u++) {
        float x = u2f(u);
        int neg;
        double f = get_frac_sin(x, &neg);
        if (neg) f = -f;
        double t = f * M_PI;
        if (t <= 0.001) continue;
        double t2 = t * t;
        double cur = fma(t * t2, fma(t2, fma(t2, fma(t2, s[3], s[2]), s[1]), s[0]), t);
        float a = p_sinf(x);
        if (a <= 0.0f) continue;
        float a_up = u2f(f2u(a) + 1);
        float a_dn = u2f(f2u(a) - 1);
        double hi = 0.5 * ((double)a + (double)a_up);
        double lo = 0.5 * ((double)a + (double)a_dn);
        if (cur < lo + 1e-10 || cur > hi - 1e-10) {
            double t3 = t * t2, t5 = t3 * t2, t7 = t5 * t2, t9 = t7 * t2;
            ineqs[n++] = (Ineq){{ t3, t5, t7, t9, t, 0 }, hi - t};
            ineqs[n++] = (Ineq){{ -t3, -t5, -t7, -t9, -t, 0 }, -(lo - t)};
        }
    }
    printf("Collected %d tight constraints on [128, 256)\n", n);

    /* Solve 4-param S9(t) = t + s3*t^3 + s5*t^5 + s7*t^7 + s9*t^9 */
    double r4[6] = { 1e-9, 1e-9, 1e-9, 1e-9, 0, 0 };
    int it = solve_ellipsoid(4, s, r4, ineqs, n, 40000);
    printf("S9(t) 4-param it=%d:\n  s3=%a\n  s5=%a\n  s7=%a\n  s9=%a\n", it, s[0], s[1], s[2], s[3]);

    /* Also solve 5-param P(f) = p1*f + p3*f^3 + p5*f^5 + p7*f^7 + p9*f^9 (i.e. with free ds1!) */
    double s5[6] = { s[0], s[1], s[2], s[3], 0.0, 0.0 };
    double r5[6] = { 1e-8, 1e-8, 1e-8, 1e-8, 1e-9, 0 };
    int it5 = solve_ellipsoid(5, s5, r5, ineqs, n, 50000);
    printf("S9(t)+ds1 5-param it=%d:\n  ds1=%a (p1=%a)\n  s3=%a\n  s5=%a\n  s7=%a\n  s9=%a\n",
           it5, s5[4], (1.0 + s5[4]) * M_PI, s5[0], s5[1], s5[2], s5[3]);

    /* Test on ALL of [128, 256) (8,388,608 floats!) */
    double *use = (it >= 0) ? s : s5;
    double ds1 = (it >= 0) ? 0.0 : s5[4];
    int d_horner = 0, d_estrin = 0, d_pf = 0;
    double p1 = (1.0 + ds1) * M_PI;
    double p3 = use[0] * M_PI * M_PI * M_PI;
    double p5 = use[1] * pow(M_PI, 5);
    double p7 = use[2] * pow(M_PI, 7);
    double p9 = use[3] * pow(M_PI, 9);
    for (uint32_t u = 0x43000000u; u < 0x43800000u; u++) {
        float x = u2f(u);
        int neg;
        double f = get_frac_sin(x, &neg);
        if (neg) f = -f;
        double t = f * M_PI;
        double t2 = t * t, t4 = t2 * t2;
        double r_h = fma(t * t2, fma(t2, fma(t2, fma(t2, use[3], use[2]), use[1]), use[0]), t);
        double r_e = fma(t * t2, fma(t4, fma(t2, use[3], use[2]), fma(t2, use[1], use[0])), t);
        double f2 = f * f;
        double r_p = f * fma(f2, fma(f2, fma(f2, fma(f2, p9, p7), p5), p3), p1);
        uint32_t a = f2u(p_sinf(x));
        if (f2u((float)r_h) != a) d_horner++;
        if (f2u((float)r_e) != a) d_estrin++;
        if (f2u((float)r_p) != a) d_pf++;
    }
    printf("Full [128, 256) (8,388,608 floats): horner=%d, estrin=%d, P(f)=%d\n", d_horner, d_estrin, d_pf);
    return 0;
}
