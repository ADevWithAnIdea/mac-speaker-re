#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[9]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[9][9];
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
        double Pa[9] = {0};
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

    /* 1. Check for ANY discontinuity in (tanf(x) - tan(x)) across [0, pi/2] (64 bins) */
    printf("=== Fine error profile of tanf(x) - tan(x) near pi/4 (x in [0.70, 0.86]) ===\n");
    for (int b = 0; b < 16; b++) {
        double x0 = 0.70 + b * 0.01, x1 = x0 + 0.01;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double lo = -1, hi = 1;
        for (uint32_t u = u0; u < u1; u += 1) {
            float x = u2f(u), a = p_tanf(x);
            double ex = p_tan((double)x);
            double h = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - ex;
            double l = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - ex;
            if (l > lo) lo = l;
            if (h < hi) hi = h;
        }
        printf("  [%.2f, %.2f]: [%+.3e, %+.3e]\n", x0, x1, lo, hi);
    }

    /* 2. Test T13 on [0.05, 0.78] with LARGER radius (1.0) + also test T15 and Rational P5/Q6! */
    int cap = 100000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3d4ccccdu; u <= 0x3f47ae14u && n + 2 <= cap; u += 401) { /* [0.05, 0.78] */
        float x = u2f(u);
        double dx = (double)x;
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2 = dx*dx, x3 = dx*x2, x5 = x3*x2, x7 = x5*x2, x9 = x7*x2, x11 = x9*x2, x13 = x11*x2, x15 = x13*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, x15, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, -x15, 0, 0 }, -(lo_v - dx)};
    }
    printf("\nCollected %d constraints on [0.05, 0.78]\n", n);

    double t13[9] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0, 0 };
    double r13[9] = { 1e-2, 1e-1, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0 };
    int it13 = solve_ellipsoid(6, t13, r13, ineqs, n, 150000);
    printf("T13 (6 params, big rad) it=%d\n", it13);

    double t15[9] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 929569.0/638512875.0, 0, 0 };
    int it15 = solve_ellipsoid(7, t15, r13, ineqs, n, 150000);
    printf("T15 (7 params, big rad) it=%d\n", it15);

    /* Test Rational: (x + p3*x^3 + p5*x^5) / (1 + q2*x^2 + q4*x^4 + q6*x^6) in [lo_v, hi_v]
       => x + p3*x^3 + p5*x^5 - hi_v * (q2*x^2 + q4*x^4 + q6*x^6) <= hi_v
          -x - p3*x^3 - p5*x^5 + lo_v * (q2*x^2 + q4*x^4 + q6*x^6) <= -lo_v */
    n = 0;
    for (uint32_t u = 0x3d4ccccdu; u <= 0x3f47ae14u && n + 2 <= cap; u += 401) {
        float x = u2f(u);
        double dx = (double)x;
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2 = dx*dx, x3 = dx*x2, x4 = x2*x2, x5 = x3*x2, x6 = x4*x2;
        ineqs[n++] = (Ineq){{ x3, x5, -hi_v*x2, -hi_v*x4, -hi_v*x6, 0, 0, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, lo_v*x2, lo_v*x4, lo_v*x6, 0, 0, 0, 0 }, -(lo_v - dx)};
    }
    /* Pade [5/4] of tan(x): (x - x^3/9 + x^5/945) / (1 - 4/9 x^2 + x^4/63) */
    double rp[9] = { -1.0/9.0, 1.0/945.0, -4.0/9.0, 1.0/63.0, 0.0, 0, 0, 0, 0 };
    double rpr[9] = { 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0, 0, 0 };
    int itr4 = solve_ellipsoid(4, rp, rpr, ineqs, n, 150000);
    printf("Rational [5/4] (p3,p5,q2,q4) it=%d: %a %a %a %a\n", itr4, rp[0], rp[1], rp[2], rp[3]);

    double rp5[9] = { -1.0/9.0, 1.0/945.0, -4.0/9.0, 1.0/63.0, 0.0, 0, 0, 0, 0 };
    int itr5 = solve_ellipsoid(5, rp5, rpr, ineqs, n, 150000);
    printf("Rational [5/6] (p3,p5,q2,q4,q6) it=%d: %a %a %a %a %a\n", itr5, rp5[0], rp5[1], rp5[2], rp5[3], rp5[4]);
    return 0;
}
