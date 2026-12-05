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

static const double P1_0 =  0x1.921fb54442d17p+1;
static const double P3_0 = -0x1.4abbb5f416f47p+2;
static const double P5_0 =  0x1.46664446d79f2p+1;
static const double P7_0 = -0x1.3208fcaa3cb51p-1;
static const double P9_0 =  0x1.39502de6d147cp-4;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

typedef struct { double f; uint32_t target; } Pt;
typedef struct { uint32_t start, end; Pt *lp; int nlp, cap; } CArg;

static inline double eval_P(double f, double p1, double p3, double p5, double p7, double p9) {
    double f2 = f * f;
    return f * fma(f2, fma(f2, fma(f2, fma(f2, p9, p7), p5), p3), p1);
}

static void *collect(void *arg) {
    CArg *c = (CArg *)arg;
    for (uint64_t u = c->start; u < c->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        if (ax > 0x42f00000u) {
            int e = (int)(ax >> 23) - 127, idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double f = fma(dx, INVPI_LO[idx], q_hi - q);
            if (((int64_t)q) & 1) f = -f;
            double v = eval_P(f, P1_0, P3_0, P5_0, P7_0, P9_0);
            float a = p_sinf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) { if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ f, ua }; }
            else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                if (fabs(v - 0.5*((double)mf + (double)nb)) < 2e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ f, ua };
            }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127, idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double f = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q);
            if (((int64_t)q) & 1) f = -f;
            double v = eval_P(f, P1_0, P3_0, P5_0, P7_0, P9_0);
            float a = p_cosf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) { if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ f, ua }; }
            else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                if (fabs(v - 0.5*((double)mf + (double)nb)) < 2e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ f, ua };
            }
        }
    }
    return NULL;
}

int main(void) {
    pthread_t th[8]; CArg ca[8];
    const int CAP = 50000;
    uint32_t start = 0x42f00001u, end = 0x7f800000u, chunk = (end - start) / 8;
    for (int i = 0; i < 8; i++) {
        ca[i].start = start + i * chunk; ca[i].end = (i == 7) ? end : start + (i + 1) * chunk;
        ca[i].lp = malloc(CAP * sizeof(Pt)); ca[i].nlp = 0; ca[i].cap = CAP;
        pthread_create(&th[i], NULL, collect, &ca[i]);
    }
    int nlp = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); nlp += ca[i].nlp; }
    Pt *lp = malloc(nlp * sizeof(Pt));
    int p = 0;
    for (int i = 0; i < 8; i++) { memcpy(lp + p, ca[i].lp, ca[i].nlp * sizeof(Pt)); p += ca[i].nlp; }

    Ineq *ineqs = malloc(2 * nlp * sizeof(Ineq));
    int ni = 0;
    for (int i = 0; i < nlp; i++) {
        double f = lp[i].f;
        float a = u2f(lp[i].target);
        if (f < 0) { f = -f; a = -a; }
        if (a <= 0.0f) continue;
        double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - 1e-16;
        double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) + 1e-16;
        double f2 = f*f, f3 = f*f2, f5 = f3*f2, f7 = f5*f2, f9 = f7*f2;
        ineqs[ni++] = (Ineq){{ f, f3, f5, f7, f9 }, hi};
        ineqs[ni++] = (Ineq){{ -f, -f3, -f5, -f7, -f9 }, -lo};
    }
    double x[5] = { P1_0, P3_0, P5_0, P7_0, P9_0 };
    double rad[5] = { 1e-13, 1e-12, 1e-11, 1e-11, 1e-11 };
    int it = solve_ellipsoid(5, x, rad, ineqs, ni, 100000);
    int diffs = 0;
    for (int i = 0; i < nlp; i++)
        if (f2u((float)eval_P(lp[i].f, x[0], x[1], x[2], x[3], x[4])) != lp[i].target) diffs++;
    printf("Ellipsoid P(f) (nlp=%d, ni=%d): it=%d, diffs=%d\n", nlp, ni, it, diffs);
    printf("  P1=%a\n  P3=%a\n  P5=%a\n  P7=%a\n  P9=%a\n", x[0], x[1], x[2], x[3], x[4]);
    return 0;
}
