#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    double INV_PI = 1.0 / M_PI;
    double PI_HI  = 0x1.921fb54442d18p+1;
    double PI_LO  = 0x1.1a62633145c07p-53;

    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;

    for (uint32_t u = 0x43000000u; u < 0x43400000u && n + 2 <= cap; u += 13) {
        float x = u2f(u);
        double dx = (double)x;
        double kd = rint(dx * INV_PI);
        int64_t k = (int64_t)kd;
        double t = fma(-kd, PI_LO, fma(-kd, PI_HI, dx));
        /* sin(x) = (-1)^k * sin(t), t in [-pi/2, pi/2] */
        if (k & 1) t = -t;
        if (t <= 0.01) continue;
        float a = p_sinf(x);
        if (a <= 0.0f) continue;
        float a_up = u2f(f2u(a) + 1);
        float a_dn = u2f(f2u(a) - 1);
        double hi = 0.5 * ((double)a + (double)a_up);
        double lo = 0.5 * ((double)a + (double)a_dn);
        double t2 = t * t, t3 = t * t2, t5 = t3 * t2, t7 = t5 * t2, t9 = t7 * t2, t11 = t9 * t2;
        ineqs[n++] = (Ineq){{ t3, t5, t7, t9, t11, t }, hi - t};
        ineqs[n++] = (Ineq){{ -t3, -t5, -t7, -t9, -t11, -t }, -(lo - t)};
    }
    printf("Collected n=%d constraints on t in (0, pi/2]\n", n);

    /* Fit S9: t + s3*t^3 + s5*t^5 + s7*t^7 + s9*t^9 (4 params) */
    double s[6] = { -1.0/6.0, 1.0/120.0, -1.0/5040.0, 1.0/362880.0, 0, 0 };
    double rad[6] = { 1e-4, 1e-4, 1e-4, 1e-4, 0, 0 };
    int it = solve_ellipsoid(4, s, rad, ineqs, n, 30000);
    printf("S9 (4 params) it=%d:\n  s3=%a\n  s5=%a\n  s7=%a\n  s9=%a\n", it, s[0], s[1], s[2], s[3]);

    /* Test S9 on [128, 256) for sinf and [2^26, 2^27) for cosf! */
    if (it >= 0) {
        int d_sin = 0, d_cos = 0;
        for (uint32_t u = 0x43000000u; u < 0x43800000u; u += 11) {
            float x = u2f(u);
            double dx = (double)x;
            double kd = rint(dx * INV_PI);
            int64_t k = (int64_t)kd;
            double t = fma(-kd, PI_LO, fma(-kd, PI_HI, dx));
            if (k & 1) t = -t;
            double t2 = t * t;
            double r = fma(t * t2, fma(t2, fma(t2, fma(t2, s[3], s[2]), s[1]), s[0]), t);
            if (f2u((float)r) != f2u(p_sinf(x))) d_sin++;
        }
        /* For cos(x) = sin(x + pi/2) -> k = rint((x + pi/2)/pi) = rint(x/pi + 0.5) */
        for (uint32_t u = 0x4c800000u; u < 0x4d000000u; u += 11) {
            float x = u2f(u);
            double dx = (double)x;
            double kd = rint(dx * INV_PI + 0.5);
            int64_t k = (int64_t)kd;
            double t = fma(-(kd - 0.5), PI_LO, fma(-(kd - 0.5), PI_HI, dx));
            if (k & 1) t = -t;
            double t2 = t * t;
            double r = fma(t * t2, fma(t2, fma(t2, fma(t2, s[3], s[2]), s[1]), s[0]), t);
            if (f2u((float)r) != f2u(p_cosf(x))) d_cos++;
        }
        printf("Verification: sin[128,256) diffs=%d / 762601, cos[2^26,2^27) diffs=%d / 762601\n", d_sin, d_cos);
    }

    /* Also test S9 with free s1 (5 params) just in case */
    if (it < 0) {
        Ineq *in2 = malloc(n * sizeof(Ineq));
        for (int i = 0; i < n; i++) {
            in2[i].a[0] = ineqs[i].a[0];
            in2[i].a[1] = ineqs[i].a[1];
            in2[i].a[2] = ineqs[i].a[2];
            in2[i].a[3] = ineqs[i].a[3];
            in2[i].a[4] = ineqs[i].a[5]; /* ds1 */
            in2[i].b = ineqs[i].b;
        }
        double s2[6] = { -1.0/6.0, 1.0/120.0, -1.0/5040.0, 1.0/362880.0, 0, 0 };
        double r2[6] = { 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 0 };
        int it2 = solve_ellipsoid(5, s2, r2, in2, n, 40000);
        printf("S9 (+ds1) it=%d: ds1=%a s3=%a s5=%a s7=%a s9=%a\n", it2, s2[4], s2[0], s2[1], s2[2], s2[3]);
        free(in2);
    }
    return 0;
}
