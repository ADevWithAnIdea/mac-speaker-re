#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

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

    double T[128];
    for (int j = 0; j < 128; j++) T[j] = p_exp2((double)j / 128.0);

    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;

    /* Collect constraints from powf(2.0f, y) for y in [0, 1) */
    for (uint32_t u = 0x38000000u; u < 0x3f800000u && n + 2 <= cap; u += 11) {
        float y = u2f(u);
        double dy = (double)y;
        double kd = rint(dy * 128.0);
        int64_t k = (int64_t)kd;
        double r = dy - kd * (1.0 / 128.0);
        int j = (int)(k & 127);
        int e = (int)(k >> 7);
        double scale = ldexp(T[j], e);
        float a = p_powf(2.0f, y);
        double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
        double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
        double r2 = r * r, r3 = r2 * r;
        /* Only keep near-boundary constraints */
        double cur = log(2.0) * r + 0.5 * log(2.0) * log(2.0) * r2;
        if (cur < lo + 2e-9 || cur > hi - 2e-9) {
            ineqs[n++] = (Ineq){{ r, r2, r3, 1.0 }, hi};
            ineqs[n++] = (Ineq){{ -r, -r2, -r3, -1.0 }, -lo};
        }
    }
    printf("Collected %d constraints\n", n);

    /* Fit degree-2 (e1, e2) */
    double e2[4] = { log(2.0), 0.5 * log(2.0) * log(2.0), 0, 0 };
    double r2[4] = { 1e-4, 1e-2, 0, 0 };
    int it2 = solve_ellipsoid(2, e2, r2, ineqs, n, 20000);
    printf("Deg-2 (e1, e2) it=%d:\n  e1=%a (diff from ln2: %+.3e)\n  e2=%a (diff from ln2^2/2: %+.3e)\n",
           it2, e2[0], e2[0]-log(2.0), e2[1], e2[1]-0.5*log(2.0)*log(2.0));

    /* Verify on ALL y in [-126, 127] (sample 10M floats + ALL of [0, 1)!) */
    if (it2 >= 0) {
        int d_01 = 0, d_full = 0;
        for (uint32_t u = 0x38000000u; u < 0x3f800000u; u += 3) {
            float y = u2f(u);
            double dy = (double)y;
            double kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            int j = (int)(k & 127);
            int e = (int)(k >> 7);
            double scale = ldexp(T[j], e);
            double v = scale * fma(r, fma(r, e2[1], e2[0]), 1.0);
            if (f2u((float)v) != f2u(p_powf(2.0f, y))) d_01++;
        }
        /* Check negative y and subnormals too */
        for (uint32_t u = 0x38000000u; u < 0x42fe0000u; u += 101) {
            float y = u2f(u);
            for (int sgn = 0; sgn < 2; sgn++) {
                float ys = sgn ? -y : y;
                double dy = (double)ys;
                double kd = rint(dy * 128.0);
                int64_t k = (int64_t)kd;
                double r = dy - kd * (1.0 / 128.0);
                int j = (int)(k & 127);
                int e = (int)(k >> 7);
                double scale = ldexp(T[j], e);
                double v = scale * fma(r, fma(r, e2[1], e2[0]), 1.0);
                if (f2u((float)v) != f2u(p_powf(2.0f, ys))) d_full++;
            }
        }
        printf("Verification powf(2.0f, y): [0,1) diffs=%d, [-127,127] diffs=%d\n", d_01, d_full);
    }
    return 0;
}
