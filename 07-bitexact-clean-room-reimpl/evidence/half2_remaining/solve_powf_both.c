#pragma STDC FP_CONTRACT OFF
#include <math.h>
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

static double EXP2_T[128];
static double E1 = 0x1.62e4453dfba63p-1;
static double E2 = 0x1.ebfbf44a39cf5p-3;

static inline double my_exp2_pow(double t) {
    double kd = rint(t * 128.0);
    int64_t k = (int64_t)kd;
    double r = t - kd * (1.0 / 128.0);
    int j = (int)(k & 127);
    int e = (int)(k >> 7);
    double scale = ldexp(EXP2_T[j], e);
    return scale * fma(r, fma(r, E2, E1), 1.0);
}

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    /* 1. Tighten E1, E2 on ALL of y in [0, 1) (collect ALL diffs + tight near-midpoints across all j=0..127) */
    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u && n + 2 <= cap; u += 1) {
        float y = u2f(u);
        double dy = (double)y;
        double kd = rint(dy * 128.0);
        int64_t k = (int64_t)kd;
        double r = dy - kd * (1.0 / 128.0);
        int j = (int)(k & 127);
        int e = (int)(k >> 7);
        double scale = ldexp(EXP2_T[j], e);
        double v = scale * fma(r, fma(r, E2, E1), 1.0);
        float a = p_powf(2.0f, y);
        if (f2u((float)v) != f2u(a) || ((u & 0xff) == 0)) {
            double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
            double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
            double cur = fma(r, fma(r, E2, E1), 0.0);
            if (f2u((float)v) != f2u(a) || cur < lo + 1e-11 || cur > hi - 1e-11) {
                ineqs[n++] = (Ineq){{ r, r*r, 0, 0 }, hi};
                ineqs[n++] = (Ineq){{ -r, -r*r, 0, 0 }, -lo};
            }
        }
    }
    double e2[4] = { E1, E2, 0, 0 };
    double rad[4] = { 1e-8, 1e-6, 0, 0 };
    int it = solve_ellipsoid(2, e2, rad, ineqs, n, 30000);
    printf("Tightened E1, E2 (n=%d, it=%d):\n  E1=%a\n  E2=%a\n", n, it, e2[0], e2[1]);
    if (it >= 0) { E1 = e2[0]; E2 = e2[1]; }

    /* Verify powf(2.0f, y) on ALL y in [0, 1) (109M floats -> stride 1 in [0.5, 1) = 8.38M!) */
    int d05 = 0;
    for (uint32_t u = 0x3f000000u; u < 0x3f800000u; u++) {
        float y = u2f(u);
        if (f2u((float)my_exp2_pow((double)y)) != f2u(p_powf(2.0f, y))) {
            d05++;
            if (d05 <= 10) {
                double dy = (double)y, kd = rint(dy * 128.0);
                double r = dy - kd * (1.0 / 128.0);
                printf("  diff y=%08x j=%d r=%+.6e a=%08x m=%08x\n",
                       u, (int)((int64_t)kd & 127), r, f2u(p_powf(2.0f, y)), f2u((float)my_exp2_pow(dy)));
            }
        }
    }
    printf("powf(2.0f, y) on FULL [0.5, 1.0) (8,388,608 floats): diffs = %d\n", d05);

    /* 2. Now test powf(10.0f, y) and general powf(x, y) using my_exp2_pow(y * exact_log2(x))!! */
    int d10 = 0, d_x128 = 0, d_x64 = 0, d_gen = 0;
    for (uint32_t u = 0x3b000000u; u < 0x421a0000u; u += 97) {
        float y = u2f(u);
        if (f2u((float)my_exp2_pow((double)y * p_log2(10.0))) != f2u(p_powf(10.0f, y))) d10++;
    }
    printf("powf(10.0f, y) with my_exp2_pow(y * exact_log2(10)): diffs = %d / ~1.2M\n", d10);

    /* Probe log2 error using y = 128.0f on x in [1, 1.5)!! */
    printf("\n=== Phase histogram of powf(x, 128.0f) vs my_exp2_pow(128 * exact_log2(x)) on x in [1, 1.5) ===\n");
    int Ns[] = { 16, 32, 64, 128, 256 };
    for (int ni = 0; ni < 5; ni++) {
        int N = Ns[ni];
        int h[8] = {0}, s[8] = {0}, tot_d = 0;
        for (uint32_t u = 0x3f800000u; u < 0x3fc00000u; u += 3) {
            float x = u2f(u);
            float a = p_powf(x, 128.0f);
            float m = (float)my_exp2_pow(128.0 * p_log2((double)x));
            if (f2u(a) != f2u(m)) {
                tot_d++;
                double ph = (x - 1.0) * N - floor((x - 1.0) * N);
                int b = (int)(ph * 8.0); if (b >= 8) b = 7;
                h[b]++; s[b] += (a > m ? 1 : -1);
            }
        }
        printf("N_log=%3d (tot=%5d): ", N, tot_d);
        for (int b = 0; b < 8; b++) printf("%4d(%+4d) ", h[b], s[b]);
        printf("\n");
    }
    return 0;
}
