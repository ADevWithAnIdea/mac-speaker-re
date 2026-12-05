#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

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

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double PI_D     = 0x1.921fb54442d18p+1;

static double F_S3 = -0x1.55554526896fcp-3;
static double F_S5 =  0x1.11073afcc5e7dp-7;
static double F_S7 = -0x1.9943e0dfb6049p-13;
static double F_C2 = -0x1.ffffffcb82acap-2;
static double F_C4 =  0x1.55553c78802f1p-5;
static double F_C6 = -0x1.6c07f15eaa9e4p-10;
static double F_C8 =  0x1.99169d3406e68p-16;

static double L_S3 = -0x1.55553c1e9edb2p-3;
static double L_S5 =  0x1.110c7560525a3p-7;
static double L_S7 = -0x1.9f0850ada46f9p-13;
static double L_S9 =  0x1.5869c6d5a8eedp-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static inline double eval_S7(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r);
}
static inline double eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0);
}
static inline double eval_S9(double t) {
    double t2 = t * t;
    return fma(t * t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
}

/* Check all fast-path cosf diffs */
int main(void) {
    printf("=== ALL fast-path cosf diffs [0, 2^26) with fma1 vs fma2 ===\n");
    int fma1_fix = 0, fma2_cnt = 0;
    uint32_t cos_fast_u[64];
    int n_cf = 0;
    for (uint32_t u = 0x3f490fdcu; u < 0x4c800000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r2_red = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        double res2 = (q & 1) ? eval_S7(r2_red) : eval_C8(r2_red);
        if ((q + 1) & 2) res2 = -res2;
        float a = p_cosf(x);
        if (f2u((float)res2) != f2u(a)) {
            fma2_cnt++;
            if (n_cf < 64) cos_fast_u[n_cf++] = u;
            double r1_red = fma(-qd, PIO2_HI, dx);
            double res1 = (q & 1) ? eval_S7(r1_red) : eval_C8(r1_red);
            if ((q + 1) & 2) res1 = -res1;
            int ok1 = (f2u((float)res1) == f2u(a));
            if (ok1) fma1_fix++;
            double mid = 0.5 * ((double)a + (double)(float)res2);
            printf("  u=%08x e=%2d x=%.8g q=%lld(%s) r=%+.10f res2-mid=%+.3e fma1_ok=%d\n",
                   u, (int)(u>>23)-127, x, (long long)q, (q&1)?"S":"C", r2_red, res2 - mid, ok1);
        }
    }
    printf("Total fast-path cosf diffs (fma2): %d (fma1 fixes %d)\n", fma2_cnt, fma1_fix);
    return 0;
}
