#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[4]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[4][4];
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
        double Pa[4] = {0};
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
    double EXP2_T[128];
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    double E1 = 0x1.62e4453e23d98p-1 - 5e-12;
    double E2 = 0x1.ebfbdff82c58ep-3;

    /* Check diffs on ALL of [-1, 1) (218M floats) first! */
    int cap = 100000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0, diffs = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u; u++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, E2, E1), 1.0);
            float a = p_powf(2.0f, y);
            int isd = (f2u((float)v) != f2u(a));
            if (isd) {
                diffs++;
                if (diffs <= 20) {
                    double mid = 0.5 * ((double)a + (double)(float)v);
                    printf("  diff #%2d: y=%+.8f j=%3d r=%+.6e (v-mid)/scale=%+.3e\n",
                           diffs, y, (int)(k&127), r, (v - mid) / scale);
                }
            }
            if ((isd || (u & 0x3ff) == 0) && n + 2 <= cap && fabs(r) > 1e-4) {
                double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
                double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
                double cur = fma(r, fma(r, E2, E1), 0.0);
                if (isd || cur < lo + 5e-12 || cur > hi - 5e-12) {
                    ineqs[n++] = (Ineq){{ r, r*r, 0, 0 }, hi};
                    ineqs[n++] = (Ineq){{ -r, -r*r, 0, 0 }, -lo};
                }
            }
        }
    }
    printf("Initial diffs on ALL 218M floats in [-1, 1): %d (collected %d constraints)\n", diffs, n);

    double ev[4] = { E1, E2, 0, 0 }, rv[4] = { 1e-9, 1e-7, 0, 0 };
    int it = solve_ellipsoid(2, ev, rv, ineqs, n, 40000);
    printf("LP it=%d: E1=%a E2=%a\n", it, ev[0], ev[1]);
    if (it >= 0) {
        E1 = ev[0]; E2 = ev[1];
        int d2 = 0;
        for (uint32_t u = 0x38000000u; u < 0x3f800000u; u++) {
            for (int sgn = 0; sgn < 2; sgn++) {
                float y = sgn ? -u2f(u) : u2f(u);
                double dy = (double)y, kd = rint(dy * 128.0);
                int64_t k = (int64_t)kd;
                double r = dy - kd * (1.0 / 128.0);
                double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
                double v = scale * fma(r, fma(r, E2, E1), 1.0);
                if (f2u((float)v) != f2u(p_powf(2.0f, y))) d2++;
            }
        }
        printf("AFTER LP: diffs on ALL 218M floats in [-1, 1): %d\n", d2);
    }
    return 0;
}
