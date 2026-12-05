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
    double (*volatile p_tan)(double) = tan;

    /* 1. Zoom into [0.775, 0.795] in 20 bins of width 0.001 */
    printf("=== Zoom [0.775, 0.795] ===\n");
    for (int b = 0; b < 20; b++) {
        double x0 = 0.775 + b * 0.001, x1 = x0 + 0.001;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double lo = -1, hi = 1;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u), a = p_tanf(x);
            double ex = p_tan((double)x);
            double h = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - ex;
            double l = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - ex;
            if (l > lo) lo = l; if (h < hi) hi = h;
        }
        printf("  [%.3f, %.3f]: [%+.3e, %+.3e]\n", x0, x1, lo, hi);
    }

    /* 2. Solve T13 on [0.05, 0.78] and test it across [0, 0.7854] to see EXACTLY where diffs happen! */
    int cap = 100000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3d4ccccdu; u <= 0x3f47ae14u && n + 2 <= cap; u += 401) {
        float x = u2f(u); double dx = (double)x; float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2=dx*dx, x3=dx*x2, x5=x3*x2, x7=x5*x2, x9=x7*x2, x11=x9*x2, x13=x11*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, 0, 0 }, -(lo_v - dx)};
    }
    double t13[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    double rbig[8] = { 1e-2, 1e-1, 1.0, 1.0, 1.0, 1.0, 1.0, 0 };
    int it = solve_ellipsoid(6, t13, rbig, ineqs, n, 150000);
    printf("\nT13 on [0.05, 0.78] it=%d:\n", it);
    for (int i = 0; i < 6; i++) printf("  t%d = %a\n", 2*i+3, t13[i]);
    if (it >= 0) {
        int d_all = 0;
        for (uint32_t u = 0x3a000000u; u <= 0x3f490fdbu; u += 13) {
            double r = (double)u2f(u), r2 = r*r;
            double v = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, t13[5], t13[4]), t13[3]), t13[2]), t13[1]), t13[0]), r);
            if (f2u((float)v) != f2u(p_tanf(u2f(u)))) {
                d_all++;
                if (d_all <= 15)
                    printf("  T13 diff u=%08x x=%.8f a=%08x m=%08x (v-ex=%+.2e)\n",
                           u, u2f(u), f2u(p_tanf(u2f(u))), f2u((float)v), v - p_tan(r));
            }
        }
        printf("Total T13 diffs on [0, pi/4] (stride 13): %d\n", d_all);
    }
    return 0;
}
