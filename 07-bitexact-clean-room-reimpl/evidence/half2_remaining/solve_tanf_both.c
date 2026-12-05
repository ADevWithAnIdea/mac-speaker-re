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
    double PIO2_HI = 0x1.921fb54442d18p+0, PIO2_LO = 0x1.1a62633145c07p-54;
    double INV_PIO2 = 0x1.45f306dc9c883p-1;

    int cap = 120000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));

    /* 1. Solve T13 on [0.02, pi/4] */
    int n = 0;
    for (uint32_t u = 0x3ca00000u; u <= 0x3f490fdbu && n + 2 <= cap; u += 751) {
        float x = u2f(u); double dx = (double)x;
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        double x2=dx*dx, x3=dx*x2, x5=x3*x2, x7=x5*x2, x9=x7*x2, x11=x9*x2, x13=x11*x2;
        ineqs[n++] = (Ineq){{ x3, x5, x7, x9, x11, x13, 0, 0 }, hi_v - dx};
        ineqs[n++] = (Ineq){{ -x3, -x5, -x7, -x9, -x11, -x13, 0, 0 }, -(lo_v - dx)};
    }
    double t13[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    double rbig[8] = { 1e-2, 1e-1, 1.0, 1.0, 1.0, 1.0, 1.0, 0 };
    int it_t = solve_ellipsoid(6, t13, rbig, ineqs, n, 150000);
    printf("T13 (n=%d) it=%d:\n", n, it_t);
    for (int i = 0; i < 6; i++) printf("  t%d = %a\n", 2*i+3, t13[i]);

    /* Verify T13 on ALL [0, pi/4] (6,821,098 * 13 ~ 88M -> check stride 1 in [0.01, pi/4]!) */
    int dt0 = 0;
    for (uint32_t u = 0x3c23d70au; u <= 0x3f490fdbu; u++) {
        double r = (double)u2f(u), r2 = r*r;
        double v = fma(r*r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, t13[5], t13[4]), t13[3]), t13[2]), t13[1]), t13[0]), r);
        if (f2u((float)v) != f2u(p_tanf(u2f(u)))) dt0++;
    }
    printf("Verify T13 on FULL [0.01, pi/4] (52.7M floats): diffs = %d\n", dt0);

    /* 2. Solve Cot on [pi/4 + 0.001, pi/2 - 0.001] with big rad! */
    n = 0;
    for (uint32_t u = 0x3f493000u; u <= 0x3fc8f000u && n + 2 <= cap; u += 139) {
        float x = u2f(u); double dx = (double)x;
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
        float a = p_tanf(x);
        double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) * r - 1.0;
        double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) * r - 1.0;
        double r2=r*r, r4=r2*r2, r6=r4*r2, r8=r6*r2, r10=r8*r2, r12=r10*r2;
        ineqs[n++] = (Ineq){{ r2, r4, r6, r8, r10, r12, 1.0, 0 }, hi_v};
        ineqs[n++] = (Ineq){{ -r2, -r4, -r6, -r8, -r10, -r12, -1.0, 0 }, -lo_v};
    }
    printf("\nCot constraints: %d\n", n);
    /* Try deg 10 (5 params), deg 12 (6 params), and deg 10 + dc0 */
    double c10[8] = { -1.0/3.0, -1.0/45.0, -2.0/945.0, -1.0/4725.0, -2.0/93555.0, 0, 0, 0 };
    int itc5 = solve_ellipsoid(5, c10, rbig, ineqs, n, 150000);
    printf("Cot deg-10 (c2..c10) it=%d\n", itc5);
    if (itc5 >= 0) for (int i = 0; i < 5; i++) printf("  c%d = %a\n", 2*i+2, c10[i]);

    double c12[8] = { -1.0/3.0, -1.0/45.0, -2.0/945.0, -1.0/4725.0, -2.0/93555.0, -1382.0/638512875.0, 0, 0 };
    int itc6 = solve_ellipsoid(6, c12, rbig, ineqs, n, 150000);
    printf("Cot deg-12 (c2..c12) it=%d\n", itc6);
    if (itc6 >= 0) for (int i = 0; i < 6; i++) printf("  c%d = %a\n", 2*i+2, c12[i]);

    /* Also test if [pi/4, pi/2] is -1 / T11(r) (odd poly in denominator with 5 params!) */
    n = 0;
    for (uint32_t u = 0x3f493000u; u <= 0x3fc8f000u && n + 2 <= cap; u += 139) {
        float x = u2f(u); double dx = (double)x;
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
        float a = p_tanf(x);
        double a_hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
        double a_lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
        /* 1/a in [1/a_hi, 1/a_lo] */
        double hi_v = 1.0 / a_lo;
        double lo_v = 1.0 / a_hi;
        double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2;
        ineqs[n++] = (Ineq){{ r3, r5, r7, r9, r11, r13, 0, 0 }, hi_v - r};
        ineqs[n++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, 0, 0 }, -(lo_v - r)};
    }
    double d11[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    int itd5 = solve_ellipsoid(5, d11, rbig, ineqs, n, 150000);
    printf("1/T11 (5 params) it=%d\n", itd5);
    if (itd5 >= 0) for (int i = 0; i < 5; i++) printf("  d%d = %a\n", 2*i+3, d11[i]);

    double d13[8] = { 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 21844.0/6081075.0, 0, 0 };
    int itd6 = solve_ellipsoid(6, d13, rbig, ineqs, n, 150000);
    printf("1/T13 (6 params) it=%d\n", itd6);
    if (itd6 >= 0) for (int i = 0; i < 6; i++) printf("  d%d = %a\n", 2*i+3, d13[i]);

    /* Also test 1/T11 with free r^1 coefficient! */
    n = 0;
    for (uint32_t u = 0x3f493000u; u <= 0x3fc8f000u && n + 2 <= cap; u += 139) {
        float x = u2f(u); double dx = (double)x;
        double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
        float a = p_tanf(x);
        double hi_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)-1)));
        double lo_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)+1)));
        double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2;
        ineqs[n++] = (Ineq){{ r, r3, r5, r7, r9, r11, 0, 0 }, hi_v};
        ineqs[n++] = (Ineq){{ -r, -r3, -r5, -r7, -r9, -r11, 0, 0 }, -lo_v};
    }
    double d11f[8] = { 1.0, 1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0, 1382.0/155925.0, 0, 0 };
    int itd6f = solve_ellipsoid(6, d11f, rbig, ineqs, n, 150000);
    printf("1/T11 (+d1 free, 6 params) it=%d\n", itd6f);
    if (itd6f >= 0) for (int i = 0; i < 6; i++) printf("  d%d = %a\n", 2*i+1, d11f[i]);
    return 0;
}
