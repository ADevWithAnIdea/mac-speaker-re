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

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double PI_D     = 0x1.921fb54442d18p+1;

static const double F_S3 = -0x1.555545268a243p-3;
static const double F_S5 =  0x1.11073afd1f1dp-7;
static const double F_S7 = -0x1.9943e0ff37086p-13;
static const double F_C2 = -0x1.ffffffcb82e3p-2;
static const double F_C4 =  0x1.55553c78983f6p-5;
static const double F_C6 = -0x1.6c07f16911077p-10;
static const double F_C8 =  0x1.99169fcb075bdp-16;

static double L_S1 =  1.0;
static double L_S3 = -0x1.55553c1e9edb2p-3;
static double L_S5 =  0x1.110c7560525a3p-7;
static double L_S7 = -0x1.9f0850ada46f9p-13;
static double L_S9 =  0x1.5869c6d5a8eedp-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static inline double eval_S9(double t) {
    double t2 = t * t;
    return t * fma(t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), L_S1);
}

typedef struct {
    uint32_t start, end;
    Ineq *ls;
    int nls, cap;
    uint64_t sd, cd;
} WArg;

static void *worker(void *arg) {
    WArg *w = (WArg *)arg;
    uint64_t sd = 0, cd = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        if (ax > 0x42f00000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double res = eval_S9(t);
            float a = p_sinf(x);
            if (f2u((float)res) != f2u(a)) {
                sd++;
                double sgn = (t < 0) ? -1.0 : 1.0;
                double at = fabs(t);
                float as = (float)(sgn * (double)a);
                if (as > 0.0f && at > 0.01 && w->nls + 2 <= w->cap) {
                    double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                    double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                    double t2=at*at, t3=at*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                    w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, at, 0 }, hi};
                    w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, -at, 0 }, -lo};
                }
            }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double res = eval_S9(t);
            float a = p_cosf(x);
            if (f2u((float)res) != f2u(a)) {
                cd++;
                double sgn = (t < 0) ? -1.0 : 1.0;
                double at = fabs(t);
                float as = (float)(sgn * (double)a);
                if (as > 0.0f && at > 0.01 && w->nls + 2 <= w->cap) {
                    double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                    double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                    double t2=at*at, t3=at*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                    w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, at, 0 }, hi};
                    w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, -at, 0 }, -lo};
                }
            }
        }
    }
    w->sd = sd; w->cd = cd;
    return NULL;
}

int main(void) {
    /* 1. Test S7 tree variants on the 2 fast-path diffs */
    uint32_t fu[2] = { 0x402b8e8fu, 0x4266904au };
    int is_cos[2] = { 0, 1 };
    for (int k = 0; k < 2; k++) {
        float x = u2f(fu[k]);
        double dx = (double)x, qd = rint(dx * INV_PIO2), r = fma(-qd, PIO2_HI, dx);
        int64_t q = (int64_t)qd;
        double sgn = is_cos[k] ? (((q+1)&2)?-1.0:1.0) : ((q&2)?-1.0:1.0);
        double r2 = r*r, r3 = r*r2, r4 = r2*r2;
        uint32_t a = f2u(is_cos[k] ? p_cosf(x) : p_sinf(x));
        double t0 = fma(r3, fma(r2, fma(r2, F_S7, F_S5), F_S3), r);
        double t1 = r * fma(r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), 1.0);
        double t2 = fma(r3, fma(r4, F_S7, fma(r2, F_S5, F_S3)), r);
        double t3 = fma(r, fma(r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), 0.0), r);
        double t4 = r + r3 * (F_S3 + r2 * (F_S5 + r2 * F_S7));
        printf("fast %s u=%08x apple=%08x: t0=%d t1=%d t2=%d t3=%d t4=%d\n",
               is_cos[k]?"cos":"sin", fu[k], a,
               f2u((float)(sgn*t0))==a, f2u((float)(sgn*t1))==a,
               f2u((float)(sgn*t2))==a, f2u((float)(sgn*t3))==a, f2u((float)(sgn*t4))==a);
    }

    /* 2. Seed tight constraints for L_S9 from [128, 256) */
    int ACC_CAP = 500000;
    Ineq *acc = malloc(ACC_CAP * sizeof(Ineq));
    int nacc = 0;
    for (uint32_t u = 0x43000000u; u < 0x43800000u; u += 3) {
        float x = u2f(u); double dx = (double)x;
        double q_hi = dx * INVPI_HI[0], q = rint(q_hi);
        double t = fma(dx, INVPI_LO[0], q_hi - q) * PI_D;
        if (((int64_t)q) & 1) t = -t;
        if (t <= 0.05) continue;
        float sa = p_sinf(x); if (sa <= 0) continue;
        double hi = 0.5*((double)sa + (double)u2f(f2u(sa)+1));
        double lo = 0.5*((double)sa + (double)u2f(f2u(sa)-1));
        double sv = eval_S9(t);
        if ((sv < lo + 5e-12 || sv > hi - 5e-12) && nacc + 2 <= ACC_CAP) {
            double t2=t*t, t3=t*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
            acc[nacc++] = (Ineq){{ t3, t5, t7, t9, t, 0 }, hi};
            acc[nacc++] = (Ineq){{ -t3, -t5, -t7, -t9, -t, 0 }, -lo};
        }
    }
    printf("Seeded large constraints: %d\n", nacc);

    pthread_t th[8]; WArg wa[8];
    for (int i = 0; i < 8; i++) { wa[i].ls = malloc(50000 * sizeof(Ineq)); wa[i].cap = 50000; }

    for (int round = 0; round < 4; round++) {
        uint32_t start = 0x42f00001u, end = 0x7f800000u, chunk = (end - start) / 8;
        for (int i = 0; i < 8; i++) {
            wa[i].start = start + i * chunk; wa[i].end = (i == 7) ? end : start + (i + 1) * chunk;
            wa[i].nls = 0;
            pthread_create(&th[i], NULL, worker, &wa[i]);
        }
        uint64_t sd = 0, cd = 0;
        for (int i = 0; i < 8; i++) {
            pthread_join(th[i], NULL);
            sd += wa[i].sd; cd += wa[i].cd;
            for (int k = 0; k < wa[i].nls && nacc < ACC_CAP; k++) acc[nacc++] = wa[i].ls[k];
        }
        printf("Round %d: large sinf=%llu, cosf=%llu (nacc=%d)\n", round, (unsigned long long)sd, (unsigned long long)cd, nacc);
        if (sd == 0 && cd == 0) break;

        /* First try 4-param (L_S1=1 fixed), then 5-param (L_S1 free) */
        double x5[6] = { L_S3, L_S5, L_S7, L_S9, L_S1, 0 };
        double r5[6] = { 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 0 };
        int it = solve_ellipsoid(5, x5, r5, acc, nacc, 80000);
        printf("  5-param LP it=%d: S1=%a (p1=%a)\n    S3=%a S5=%a S7=%a S9=%a\n",
               it, x5[4], x5[4]*PI_D, x5[0], x5[1], x5[2], x5[3]);
        if (it >= 0) { L_S3 = x5[0]; L_S5 = x5[1]; L_S7 = x5[2]; L_S9 = x5[3]; L_S1 = x5[4]; }
        else break;
    }
    return 0;
}
