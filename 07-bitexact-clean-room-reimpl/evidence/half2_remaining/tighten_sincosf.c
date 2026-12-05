#pragma STDC FP_CONTRACT OFF
#include <math.h>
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

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;

    /* 0. Quick check: cosf with fma1 vs fma2 at exp=6..25 */
    double f_s3 = -0x1.55554526896fcp-3, f_s5 = 0x1.11073afcc5e7dp-7, f_s7 = -0x1.9943e0dfb6049p-13;
    double f_c2 = -0x1.ffffffcb821fcp-2, f_c4 = 0x1.55553c786501dp-5, f_c6 = -0x1.6c07f15ea2eebp-10, f_c8 = 0x1.99169ef92cbb4p-16;
    for (int e = 5; e <= 25; e += 4) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d1 = 0, d2 = 0;
        for (uint32_t j = 0; j < 100000; j++) {
            float x = u2f(base + j * 83);
            double dx = (double)x;
            double qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            uint32_t a = f2u(p_cosf(x));
            for (int m = 0; m < 2; m++) {
                double r = (m == 0) ? fma(-qd, PIO2_HI, dx) : fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
                double r2 = r * r;
                double res = (q & 1) ? fma(r*r2, fma(r2, fma(r2, f_s7, f_s5), f_s3), r)
                                     : fma(r2, fma(r2, fma(r2, fma(r2, f_c8, f_c6), f_c4), f_c2), 1.0);
                if ((q + 1) & 2) res = -res;
                if (f2u((float)res) != a) { if (m == 0) d1++; else d2++; }
            }
        }
        printf("cosf exp=%2d: fma1=%d fma2=%d / 100k\n", e, d1, d2);
    }

    /* 1. Tighten F_S3..F_S7 and F_C2..F_C8 using ALL tight constraints from [0, 120] (sinf with fma1) + [0, 128] (cosf with fma2)! */
    int cap = 200000;
    Ineq *si = malloc(cap * sizeof(Ineq));
    Ineq *ci = malloc(cap * sizeof(Ineq));
    int ns = 0, nc = 0;

    /* Scan sinf in [0, 120.0f] and cosf in [0, 2^12] */
    for (uint32_t u = 0x3b000000u; u <= 0x42f00000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        /* sinf uses fma1 */
        double r = fma(-qd, PIO2_HI, dx);
        double r2 = r * r;
        double cur = (q & 1) ? fma(r2, fma(r2, fma(r2, fma(r2, f_c8, f_c6), f_c4), f_c2), 1.0)
                             : fma(r*r2, fma(r2, fma(r2, f_s7, f_s5), f_s3), r);
        double sign = (q & 2) ? -1.0 : 1.0;
        float a = p_sinf(x);
        float mf = (float)(sign * cur);
        if (f2u(mf) != f2u(a) || fabs(sign * cur - (double)a) > 0.499999 * fabs((double)u2f(f2u(a)+1) - (double)a)) {
            /* Only keep very tight constraints near midpoint */
            float a_signed = (float)(sign * (double)a);
            if (a_signed <= 0.0f) continue;
            float a_up = u2f(f2u(a_signed) + 1);
            float a_dn = u2f(f2u(a_signed) - 1);
            double hi = 0.5 * ((double)a_signed + (double)a_up);
            double lo = 0.5 * ((double)a_signed + (double)a_dn);
            if (cur > lo + 1e-12 && cur < hi - 1e-12) continue;
            if ((q & 1) == 0 && r > 0.05 && ns + 2 <= cap) {
                double r3 = r * r2, r5 = r3 * r2, r7 = r5 * r2;
                si[ns++] = (Ineq){{ r3, r5, r7, 0, 0 }, hi - r};
                si[ns++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(lo - r)};
            } else if ((q & 1) == 1 && fabs(r) > 0.05 && nc + 2 <= cap) {
                double r4 = r2 * r2, r6 = r4 * r2, r8 = r6 * r2;
                ci[nc++] = (Ineq){{ r2, r4, r6, r8, 0 }, hi - 1.0};
                ci[nc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(lo - 1.0)};
            }
        }
    }
    printf("Fast-path tight constraints: ns=%d, nc=%d\n", ns, nc);
    double fs[5] = { f_s3, f_s5, f_s7, 0, 0 };
    double fs_rad[5] = { 1e-11, 1e-11, 1e-11, 0, 0 };
    int its = solve_ellipsoid(3, fs, fs_rad, si, ns, 30000);
    printf("F_S7 it=%d:\n  F_S3=%a\n  F_S5=%a\n  F_S7=%a\n", its, fs[0], fs[1], fs[2]);

    double fc[5] = { f_c2, f_c4, f_c6, f_c8, 0 };
    double fc_rad[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
    int itc = solve_ellipsoid(4, fc, fc_rad, ci, nc, 30000);
    printf("F_C8 it=%d:\n  F_C2=%a\n  F_C4=%a\n  F_C6=%a\n  F_C8=%a\n", itc, fc[0], fc[1], fc[2], fc[3]);

    /* 2. Tighten L_S3..L_S9 using tight constraints from [128, 256) + [2^32, 2^36) + [2^64, 2^68) */
    double ls[5] = { -0x1.55553c1e9b3cap-3, 0x1.110c755fcd6a1p-7, -0x1.9f085097a111ep-13, 0x1.5869c5bb8f2cdp-19, 0 };
    int nl = 0;
    uint32_t ranges[][2] = {
        { 0x43000000u, 0x43800000u },
        { 0x4f800000u, 0x51800000u },
        { 0x5f800000u, 0x61800000u },
        { 0x6f800000u, 0x71800000u },
    };
    for (int ri = 0; ri < 4; ri++) {
        for (uint32_t u = ranges[ri][0]; u < ranges[ri][1] && nl + 2 <= cap; u++) {
            float x = u2f(u);
            int e = (int)(u >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x;
            double q_hi = dx * INVPI_HI[idx];
            double q = rint(q_hi);
            double frac = fma(dx, INVPI_LO[idx], q_hi - q);
            double t = frac * PI_D;
            if (((int64_t)q) & 1) t = -t;
            if (t <= 0.05) continue;
            double t2 = t * t;
            double cur = fma(t*t2, fma(t2, fma(t2, fma(t2, ls[3], ls[2]), ls[1]), ls[0]), t);
            float a = p_sinf(x);
            if (a <= 0.0f) continue;
            float a_up = u2f(f2u(a) + 1);
            float a_dn = u2f(f2u(a) - 1);
            double hi = 0.5 * ((double)a + (double)a_up);
            double lo = 0.5 * ((double)a + (double)a_dn);
            if (cur > lo + 5e-12 && cur < hi - 5e-12) continue;
            double t3 = t*t2, t5 = t3*t2, t7 = t5*t2, t9 = t7*t2;
            si[nl++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - t};
            si[nl++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - t)};
        }
    }
    printf("Large-path tight constraints: nl=%d\n", nl);
    double ls_rad[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
    int itl = solve_ellipsoid(4, ls, ls_rad, si, nl, 40000);
    printf("L_S9 it=%d:\n  L_S3=%a\n  L_S5=%a\n  L_S7=%a\n  L_S9=%a\n", itl, ls[0], ls[1], ls[2], ls[3]);

    free(si); free(ci);
    return 0;
}
