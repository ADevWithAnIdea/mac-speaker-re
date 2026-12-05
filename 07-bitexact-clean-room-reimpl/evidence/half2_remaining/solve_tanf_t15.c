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
    double P[8][8]; memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1; double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0; for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a; double Pa[8] = {0}, aPa = 0.0;
        for (int i = 0; i < d; i++) { for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j]; aPa += a[i] * Pa[i]; }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa), alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double PIO2_HI = 0x1.921fb54442d18p+0, PIO2_LO = 0x1.1a62633145c07p-54;

    /* 1. Uniformly sample 40,000 points across [0.02, pi/4] for T15_even */
    int cap = 100000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    uint32_t u_start = 0x3ca3d70au, u_end = 0x3f490fdbu;
    uint32_t step = (u_end - u_start) / 40000u;
    for (uint32_t u = u_start; u <= u_end && n + 2 <= cap; u += step) {
        float x = u2f(u); double dx = (double)x; float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2=dx*dx, x3=dx*x2, x5=x3*x2, x7=x5*x2, x9=x7*x2, x11=x9*x2, x13=x11*x2, x15=x13*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, x15, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, -x15, 0 }, -(lo_v - dx)};
    }
    double te[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 929569.0/638512875.0, 0 };
    double rad[8] = { 1e-3, 1e-2, 1e-1, 1.0, 1.0, 1.0, 1.0, 0 };
    int ite = solve_ellipsoid(7, te, rad, ineqs, n, 200000);
    printf("T15_even (n=%d) it=%d:\n", n, ite);
    for (int i = 0; i < 7; i++) printf("  te%d = %a\n", 2*i+3, te[i]);

    /* 2. Uniformly sample 40,000 points across [pi/4 + 1e-4, pi/2 - 1e-3] for 1/T15_odd */
    n = 0;
    u_start = 0x3f491000u; u_end = 0x3fc8f000u;
    step = (u_end - u_start) / 40000u;
    for (uint32_t u = u_start; u <= u_end && n + 2 <= cap; u += step) {
        float x = u2f(u); double dx = (double)x;
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
        float a = p_tanf(x);
        double hi_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)-1)));
        double lo_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)+1)));
        double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2, r15=r13*r2;
        ineqs[n++] = (Ineq){{ r3, r5, r7, r9, r11, r13, r15, 0 }, hi_v - r};
        ineqs[n++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, -r15, 0 }, -(lo_v - r)};
    }
    double to[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 929569.0/638512875.0, 0 };
    int ito = solve_ellipsoid(7, to, rad, ineqs, n, 200000);
    printf("\n1/T15_odd (n=%d) it=%d:\n", n, ito);
    for (int i = 0; i < 7; i++) printf("  to%d = %a\n", 2*i+3, to[i]);

    /* Verify BOTH on FULL [0, pi/4] and FULL [pi/4, pi/2]! */
    int d0 = 0, d1 = 0, d1_same = 0;
    for (uint32_t u = 0x3a000000u; u <= 0x3f490fdbu; u += 13) {
        double r = (double)u2f(u), r2 = r*r;
        double v = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, te[6], te[5]), te[4]), te[3]), te[2]), te[1]), te[0]), r);
        if (f2u((float)v) != f2u(p_tanf(u2f(u)))) d0++;
    }
    for (uint32_t u = 0x3f490fdcu; u <= 0x3fc90fdbu; u += 13) {
        double dx = (double)u2f(u);
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx)), r2 = r*r;
        double vo = 1.0 / fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, to[6], to[5]), to[4]), to[3]), to[2]), to[1]), to[0]), r);
        double vs = 1.0 / fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, te[6], te[5]), te[4]), te[3]), te[2]), te[1]), te[0]), r);
        uint32_t a = f2u(p_tanf(u2f(u)));
        if (f2u((float)vo) != a) d1++;
        if (f2u((float)vs) != a) d1_same++;
    }
    printf("\nVerify: Q0 [0,pi/4] diffs=%d / 6.82M, Q1 [pi/4,pi/2] (1/to) diffs=%d / 645k, (1/te) diffs=%d / 645k\n",
           d0, d1, d1_same);
    return 0;
}
