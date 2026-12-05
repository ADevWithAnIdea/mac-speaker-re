#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[5]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[5][5];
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
        double Pa[5] = {0};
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
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;

    double EXP2_T[128], INVC[128], LOG2_T[128];
    for (int j = 0; j < 128; j++) {
        EXP2_T[j] = p_exp2((double)j / 128.0);
        double c = 1.0 + (double)j / 128.0;
        INVC[j] = 1.0 / c;
        LOG2_T[j] = p_log2(c);
    }

    /* Collect ALL diffs + near-midpoints of powf(2, y) in [-1, 1) */
    double E1 = 0x1.62e4453e23d98p-1, E2 = 0x1.ebfbdf095d509p-3;
    int cap = 300000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u && n + 4 <= cap; u++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, E2, E1), 1.0);
            float a = p_powf(2.0f, y);
            int diff = (f2u((float)v) != f2u(a));
            if (diff || ((u & 0x1ff) == 0)) {
                double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
                double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
                double cur = fma(r, fma(r, E2, E1), 0.0);
                if (diff || cur < lo + 2e-11 || cur > hi - 2e-11) {
                    ineqs[n++] = (Ineq){{ r, r*r, r*r*r, 1.0, 0 }, hi};
                    ineqs[n++] = (Ineq){{ -r, -r*r, -r*r*r, -1.0, 0 }, -lo};
                }
            }
        }
    }
    printf("Collected %d constraints on powf(2, y) in [-1, 1)\n", n);

    /* Fit deg-2 */
    double d2[5] = { E1, E2, 0, 0, 0 }, rd2[5] = { 1e-6, 1e-4, 0, 0, 0 };
    int it2 = solve_ellipsoid(2, d2, rd2, ineqs, n, 40000);
    printf("deg-2 (e1,e2) it=%d: E1=%a E2=%a\n", it2, d2[0], d2[1]);

    /* Fit deg-3 */
    double d3[5] = { E1, E2, 0, 0, 0 }, rd3[5] = { 1e-6, 1e-4, 1e-2, 0, 0 };
    int it3 = solve_ellipsoid(3, d3, rd3, ineqs, n, 40000);
    printf("deg-3 (e1..3) it=%d: E1=%a E2=%a E3=%a\n", it3, d3[0], d3[1], d3[2]);

    /* Test BOTH deg-2 (if converged) and deg-3 across ALL y in [-1, 1) (218M floats!) */
    double *eu = (it2 >= 0) ? d2 : d3;
    int edeg = (it2 >= 0) ? 2 : 3;
    int d_all = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u; u++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double poly = (edeg == 2) ? fma(r, fma(r, eu[1], eu[0]), 1.0)
                                      : fma(r, fma(r, fma(r, eu[2], eu[1]), eu[0]), 1.0);
            if (f2u((float)(scale * poly)) != f2u(p_powf(2.0f, y))) {
                d_all++;
                if (d_all <= 10)
                    printf("  rem diff y=%+.8f j=%d r=%+.5e a=%08x m=%08x\n",
                           y, (int)(k&127), r, f2u(p_powf(2.0f, y)), f2u((float)(scale * poly)));
            }
        }
    }
    printf("FULL [-1, 1) powf(2, y) (218,103,808 floats) deg-%d: diffs = %d\n", edeg, d_all);

    /* Also test on ALL powf(10, y) in [-45, 38.5] (full stride 1!) */
    double L1 = 0x1.71547652b8186p+0, L2 = -0x1.7154763d2c634p-1;
    double L3 = 0x1.ec70f15bc93cfp-2, L4 = -0x1.71aa69a6e0648p-2;
    uint32_t u10 = f2u(10.0f);
    uint32_t m10 = u10 & 0x7fffffu;
    int j10 = (int)((m10 + 0x8000u) >> 16), e10 = (int)(u10 >> 23) - 127;
    double r10 = fma((double)u2f(0x3f800000u | m10), INVC[j10], -1.0);
    double l2_10 = (double)e10 + (LOG2_T[j10] + r10 * fma(r10, fma(r10, fma(r10, L4, L3), L2), L1));
    int d10 = 0;
    for (uint32_t u = 0x35000000u; u < 0x421a0000u; u += 1) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            if (y == 1.0f || y < -45.0f || y > 38.5f) continue;
            double t = (double)y * l2_10;
            double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double poly = (edeg == 2) ? fma(re, fma(re, eu[1], eu[0]), 1.0)
                                      : fma(re, fma(re, fma(re, eu[2], eu[1]), eu[0]), 1.0);
            if (f2u((float)(scale * poly)) != f2u(p_powf(10.0f, y))) d10++;
        }
    }
    printf("FULL [-45, 38.5] powf(10, y) (~438M floats): diffs = %d\n", d10);
    return 0;
}
