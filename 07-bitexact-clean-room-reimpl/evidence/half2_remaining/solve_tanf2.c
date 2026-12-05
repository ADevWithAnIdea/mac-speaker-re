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

    /* 1. Collect uniform constraints across [0.02, pi/4] for T13(x) = x + t3*x^3 + ... + t13*x^13 */
    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3ca00000u; u <= 0x3f490fdbu && n + 2 <= cap; u += 499) {
        float x = u2f(u);
        double dx = (double)x;
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2 = dx*dx, x3 = dx*x2, x5 = x3*x2, x7 = x5*x2, x9 = x7*x2, x11 = x9*x2, x13 = x11*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, 0, 0 }, -(lo_v - dx)};
    }
    printf("T13 constraints: %d (up to x=%.5f)\n", n, u2f(0x3f490fdbu));
    double t[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    double rad[8] = { 1e-4, 1e-3, 1e-2, 1e-1, 1e-1, 1e-1, 0, 0 };
    int it = solve_ellipsoid(6, t, rad, ineqs, n, 150000);
    printf("T13 (6 params) it=%d:\n", it);
    for (int i = 0; i < 6; i++) printf("  t%d = %a\n", 2*i+3, t[i]);

    if (it >= 0) {
        int dq0 = 0;
        for (uint32_t u = 0x3a000000u; u <= 0x3f490fdbu; u += 13) {
            double r = (double)u2f(u), r2 = r*r;
            double v = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, t[5], t[4]), t[3]), t[2]), t[1]), t[0]), r);
            if (f2u((float)v) != f2u(p_tanf(u2f(u)))) dq0++;
        }
        printf("Verify T13 on [0, pi/4]: diffs = %d / 6,821,098\n", dq0);
    }

    /* 2. Collect uniform constraints across [pi/4, pi/2] for cot(r) = (1 + c2*r^2 + c4*r^4 + c6*r^6 + c8*r^8 + c10*r^10) / r
          where r = pi/2 - x in (0, pi/4]! */
    double PIO2_HI = 0x1.921fb54442d18p+0, PIO2_LO = 0x1.1a62633145c07p-54;
    n = 0;
    for (uint32_t u = 0x3f490fdcu; u <= 0x3fc8f000u && n + 2 <= cap; u += 131) {
        float x = u2f(u);
        double dx = (double)x;
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx)); /* pi/2 - x > 0 */
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) * r - 1.0;
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) * r - 1.0;
        double r2 = r*r, r4 = r2*r2, r6 = r4*r2, r8 = r6*r2, r10 = r8*r2, r12 = r10*r2;
        ineqs[n++] = (Ineq){{ r2, r4, r6, r8, r10, r12, 0, 0 }, hi_v};
        ineqs[n++] = (Ineq){{ -r2, -r4, -r6, -r8, -r10, -r12, 0, 0 }, -lo_v};
    }
    printf("\nCot constraints: %d\n", n);
    /* Taylor of r*cot(r) - 1: -1/3, -1/45, -2/945, -1/4725, -2/93555, -1382/638512875 */
    double c10[8] = { -1.0/3.0, -1.0/45.0, -2.0/945.0, -1.0/4725.0, -2.0/93555.0, -1382.0/638512875.0, 0, 0 };
    double rc10[8] = { 1e-4, 1e-3, 1e-2, 1e-1, 1e-1, 1e-1, 0, 0 };
    int itc5 = solve_ellipsoid(5, c10, rc10, ineqs, n, 150000);
    printf("Cot deg-10 (5 params c2..c10) it=%d:\n", itc5);
    for (int i = 0; i < 5; i++) printf("  c%d = %a\n", 2*i+2, c10[i]);

    if (itc5 < 0) {
        double c12[8] = { -1.0/3.0, -1.0/45.0, -2.0/945.0, -1.0/4725.0, -2.0/93555.0, -1382.0/638512875.0, 0, 0 };
        int itc6 = solve_ellipsoid(6, c12, rc10, ineqs, n, 150000);
        printf("Cot deg-12 (6 params c2..c12) it=%d:\n", itc6);
        for (int i = 0; i < 6; i++) printf("  c%d = %a\n", 2*i+2, c12[i]);
    } else {
        int dq1 = 0;
        for (uint32_t u = 0x3f490fdcu; u <= 0x3fc90fdbu; u += 13) {
            double dx = (double)u2f(u);
            double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
            double r2 = r*r;
            double v = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c10[4], c10[3]), c10[2]), c10[1]), c10[0]), 1.0) / r;
            if (f2u((float)v) != f2u(p_tanf(u2f(u)))) dq1++;
        }
        printf("Verify Cot deg-10 on [pi/4, pi/2]: diffs = %d / 645,278\n", dq1);
    }
    return 0;
}
