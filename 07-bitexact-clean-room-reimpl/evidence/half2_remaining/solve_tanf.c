#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[8]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[8][8];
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
        double Pa[8] = {0};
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

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double (*volatile p_tan)(double) = tan;

    /* 1. Inspect error of 1/tanf(x) vs -tan(x - pi/2) on [pi/4, pi/2] in 16 bins of r = pi/2 - x! */
    printf("=== On [pi/4, pi/2]: compare (-1/tanf(x)) - tan(pi/2 - x) ===\n");
    double lo[16], hi[16];
    int dcnt[16] = {0}, tcnt[16] = {0};
    for (int b = 0; b < 16; b++) { lo[b] = -1.0; hi[b] = 1.0; }
    for (uint32_t u = 0x3f490fdcu; u < 0x3fc90fdbu; u += 3) {
        float x = u2f(u);
        double r = M_PI / 2.0 - (double)x;
        if (r <= 1e-4) continue;
        int b = (int)(r / (M_PI / 4.0) * 16.0); if (b >= 16) b = 15;
        float a = p_tanf(x);
        float d = (float)p_tan((double)x);
        tcnt[b]++;
        if (f2u(a) != f2u(d)) dcnt[b]++;
        /* a in [a_lo, a_hi] => 1/a in [1/a_hi, 1/a_lo] */
        double a_hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double a_lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double inv_hi = 1.0 / a_lo - p_tan(r);
        double inv_lo = 1.0 / a_hi - p_tan(r);
        if (inv_lo > lo[b]) lo[b] = inv_lo;
        if (inv_hi < hi[b]) hi[b] = inv_hi;
    }
    for (int b = 0; b < 16; b++)
        printf("  b=%2d r=%.4f: diffs=%4d/%5d (%4.1f%%)  1/tanf - tan(r) in [%+.3e, %+.3e]\n",
               b, (b+0.5)*M_PI/64.0, dcnt[b], tcnt[b], 100.0*dcnt[b]/(tcnt[b]+1e-9), lo[b], hi[b]);

    /* 2. Fit deg-13 odd polynomial on [0, pi/4]: x + t3*x^3 + t5*x^5 + t7*x^7 + t9*x^9 + t11*x^11 + t13*x^13 */
    int cap = 100000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3c000000u; u <= 0x3f490fdbu && n + 2 <= cap; u += 29) {
        float x = u2f(u);
        double dx = (double)x;
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2 = dx*dx, x3 = dx*x2, x5 = x3*x2, x7 = x5*x2, x9 = x7*x2, x11 = x9*x2, x13 = x11*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, 0, 0 }, -(lo_v - dx)};
    }
    printf("\nCollected %d constraints on [0, pi/4]\n", n);
    /* Taylor coeffs of tan(x): 1/3, 2/15, 17/315, 62/2835, 1382/155925, 21844/6081075 */
    double t[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    double rad[8] = { 1e-4, 1e-3, 1e-2, 1e-1, 1e-1, 1e-1, 0, 0 };
    int it = solve_ellipsoid(6, t, rad, ineqs, n, 100000);
    printf("T13 (6 params) it=%d:\n", it);
    for (int i = 0; i < 6; i++) printf("  t%d = %a\n", 2*i+3, t[i]);

    if (it >= 0) {
        int dq0 = 0, dq1 = 0;
        for (uint32_t u = 0x3a000000u; u <= 0x3f490fdbu; u += 13) {
            double r = (double)u2f(u), r2 = r*r;
            double v = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, t[5], t[4]), t[3]), t[2]), t[1]), t[0]), r);
            if (f2u((float)v) != f2u(p_tanf(u2f(u)))) dq0++;
        }
        double PIO2_HI = 0x1.921fb54442d18p+0, PIO2_LO = 0x1.1a62633145c07p-54;
        for (uint32_t u = 0x3f490fdcu; u <= 0x3fc90fdbu; u += 13) {
            double dx = (double)u2f(u);
            double r = fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
            double r2 = r*r;
            double tv = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, t[5], t[4]), t[3]), t[2]), t[1]), t[0]), r);
            double v = -1.0 / tv;
            if (f2u((float)v) != f2u(p_tanf(u2f(u)))) dq1++;
        }
        printf("Verify T13: [0, pi/4] diffs=%d, [pi/4, pi/2] (-1/T13(r)) diffs=%d\n", dq0, dq1);
    }
    return 0;
}
