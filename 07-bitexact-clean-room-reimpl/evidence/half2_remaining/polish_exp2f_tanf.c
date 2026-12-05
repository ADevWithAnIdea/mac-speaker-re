#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpio2_106.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[8]; double b; } Ineq;
static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[8][8]; memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1; double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0; for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a; double Pa[8] = {0}, aPa = 0.0;
        for (int i = 0; i < d; i++) { for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j]; aPa += a[i] * Pa[i]; }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa), alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

static double EXP2_T[128];

static inline float cr_exp2f(float x) {
    uint32_t ux = f2u(x), ax = ux & 0x7fffffffu;
    if (ax == 0u) return 1.0f;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? ((ux >> 31) ? 0.0f : x) : (x + x);
    if (x >= 128.0f) return u2f(0x7f800000u);
    if (x <= -150.0f) return 0.0f;
    double dx = (double)x, kd = round(dx * 128.0);
    int64_t k = (int64_t)kd;
    double r = dx - kd * (1.0 / 128.0);
    uint64_t tb; memcpy(&tb, &EXP2_T[k & 127], 8);
    tb += (uint64_t)((int64_t)(k >> 7) << 52);
    double scale; memcpy(&scale, &tb, 8);
    return (float)(scale * fma(r, fma(r, 0x1.ebfbdff280000p-3, 0x1.62e4453e10400p-1), 1.0));
}

static double TO[8] = {
    0x1.55559bdd4aaf6p-2, 0x1.10feafb7e6742p-3, 0x1.bd40ccacd483ap-5,
    0x1.464557df921e2p-6, 0x1.cc6d92fb7fd03p-7, -0x1.d933e6d8f8a09p-9,
    0x1.8b8cd69031e46p-8, 0
};
static inline double eval_T15(double r, const double *c) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c[6], c[5]), c[4]), c[3]), c[2]), c[1]), c[0]), r);
}

static float (*volatile p_exp2f)(float) = exp2f;
static float (*volatile p_tanf)(float)  = tanf;

typedef struct {
    uint32_t start, end;
    Ineq *io; int no, cap;
    uint64_t dt;
} TArg;

static void *tan_worker(void *arg) {
    TArg *t = (TArg *)arg;
    uint64_t dt = 0;
    for (uint64_t u = t->start; u < t->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        int e = (int)(ax >> 23) - 127;
        int k = (e >= 26) ? ((e - 23) & ~1) : 0;
        double dx = (double)x, qh = dx * T2PI_HI[k], qd = rint(qh);
        int64_t q = (int64_t)qd;
        double r = fma(dx, T2PI_LO[k], qh - qd) * 0x1.921fb54442d18p+0;
        double tv = eval_T15(r, TO);
        double v = (q & 1) ? (-1.0 / tv) : tv;
        float a = p_tanf(x);
        if (f2u((float)v) != f2u(a)) {
            dt++;
            if (t->no + 2 <= t->cap && fabs(r) > 0.01) {
                double ar = fabs(r);
                double aa = fabs((double)a);
                float af = (float)aa;
                double a_hi = 0.5 * ((double)af + (double)u2f(f2u(af)+1));
                double a_lo = 0.5 * ((double)af + (double)u2f(f2u(af)-1));
                double hi_v = (q & 1) ? (1.0 / a_lo) : a_hi;
                double lo_v = (q & 1) ? (1.0 / a_hi) : a_lo;
                double r2=ar*ar, r3=ar*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2, r15=r13*r2;
                t->io[t->no++] = (Ineq){{ r3, r5, r7, r9, r11, r13, r15, 0 }, hi_v - ar};
                t->io[t->no++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, -r15, 0 }, -(lo_v - ar)};
            }
        }
    }
    t->dt = dt;
    return NULL;
}

int main(void) {
    double (*volatile p_exp2)(double) = exp2;
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    /* 1. Print first 20 diffs of cr_exp2f across [-150, 128) (and check specials/negatives!) */
    int de = 0;
    for (uint64_t u = 0; u < (1ULL << 32); u += 1) {
        /* Skip regions that trivially match: |x| > 150 except NaNs/Infs */
        uint32_t ax = (uint32_t)u & 0x7fffffffu;
        if (ax > 0x43160000u && ax < 0x7f800000u) continue;
        if (ax > 0x7f800010u) continue;
        float x = u2f((uint32_t)u);
        uint32_t a = f2u(p_exp2f(x)), m = f2u(cr_exp2f(x));
        if (a != m) {
            de++;
            if (de <= 25)
                printf("exp2f diff #%2d: u=%08x x=%.9g apple=%08x mine=%08x\n",
                       de, (uint32_t)u, x, a, m);
        }
    }
    printf("Total exp2f diffs scanned: %d\n\n", de);

    /* 2. Seed + accumulating LP for tanf TO across ALL [pi/4, +Inf) (2 rounds!) */
    int ACC_CAP = 300000;
    Ineq *acc = malloc(ACC_CAP * sizeof(Ineq));
    int nacc = 0;
    /* Seed from [pi/4, pi/2] */
    for (uint32_t u = 0x3f490fdcu; u <= 0x3fc8f000u; u += 127) {
        float x = u2f(u); double dx = (double)x;
        double qh = dx * T2PI_HI[0], qd = rint(qh);
        double r = fabs(fma(dx, T2PI_LO[0], qh - qd) * 0x1.921fb54442d18p+0);
        if (r < 0.01) continue;
        float a = p_tanf(x);
        double tv = eval_T15(r, TO);
        double hi_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)-1)));
        double lo_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)+1)));
        if ((tv < lo_v + 5e-11 || tv > hi_v - 5e-11) && nacc + 2 <= ACC_CAP) {
            double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2, r15=r13*r2;
            acc[nacc++] = (Ineq){{ r3, r5, r7, r9, r11, r13, r15, 0 }, hi_v - r};
            acc[nacc++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, -r15, 0 }, -(lo_v - r)};
        }
    }
    printf("Seeded TO constraints: %d\n", nacc);

    pthread_t th[8]; TArg ta[8];
    for (int i = 0; i < 8; i++) { ta[i].io = malloc(50000 * sizeof(Ineq)); ta[i].cap = 50000; }

    for (int rnd = 0; rnd < 4; rnd++) {
        uint32_t start = 0x3f490fdcu, end = 0x7f800000u, chunk = (end - start) / 8;
        for (int i = 0; i < 8; i++) {
            ta[i].start = start + i * chunk; ta[i].end = (i == 7) ? end : start + (i + 1) * chunk;
            ta[i].no = 0;
            pthread_create(&th[i], NULL, tan_worker, &ta[i]);
        }
        uint64_t dt = 0;
        for (int i = 0; i < 8; i++) {
            pthread_join(th[i], NULL);
            dt += ta[i].dt;
            for (int k = 0; k < ta[i].no && nacc < ACC_CAP; k++) acc[nacc++] = ta[i].io[k];
        }
        printf("tanf TO rnd %d: pos_diffs=%llu / 1,077,342,244 (nacc=%d)\n", rnd, (unsigned long long)dt, nacc);
        if (dt == 0) break;
        double rad[8] = { 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-5, 0 };
        int it = solve_ellipsoid(7, TO, rad, acc, nacc, 200000);
        printf("  LP it=%d:\n", it);
        for (int i = 0; i < 7; i++) printf("    TO[%d] = %a\n", i, TO[i]);
        if (it < 0) break;
    }
    return 0;
}
