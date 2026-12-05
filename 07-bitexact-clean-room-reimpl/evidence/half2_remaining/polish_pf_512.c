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
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static const double PI_D = 0x1.921fb54442d18p+1;
static const double L_S3 = -0x1.55553c1e9ecdbp-3;
static const double L_S5 =  0x1.110c75604d1c1p-7;
static const double L_S7 = -0x1.9f0850ac24796p-13;
static const double L_S9 =  0x1.5869c6ba70ed4p-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

typedef struct { double f; uint32_t target; } Pt;
typedef struct { uint32_t start, end; Pt *lp; int nlp, cap; } CArg;

static inline double eval_P(double f, double p1, double p3, double p5, double p7, double p9, int mode) {
    double f2 = f * f;
    if (mode == 0) return f * fma(f2, fma(f2, fma(f2, fma(f2, p9, p7), p5), p3), p1);
    if (mode == 1) return fma(f * f2, fma(f2, fma(f2, fma(f2, p9, p7), p5), p3), f * p1);
    if (mode == 2) return f * fma(f2, fma(f2*f2, fma(f2, p9, p7), fma(f2, p5, p3)), p1);
    return fma(f * f2, fma(f2*f2, fma(f2, p9, p7), fma(f2, p5, p3)), f * p1);
}

static void *collect(void *arg) {
    CArg *c = (CArg *)arg;
    for (uint64_t u = c->start; u < c->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        if (ax > 0x42f00000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double f = fma(dx, INVPI_LO[idx], q_hi - q);
            if (((int64_t)q) & 1) f = -f;
            double t = f * PI_D, t2 = t * t;
            double v = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
            float a = p_sinf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ f, ua };
            } else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 1.5e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ f, ua };
            }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double f = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q);
            if (((int64_t)q) & 1) f = -f;
            double t = f * PI_D, t2 = t * t;
            double v = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
            float a = p_cosf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ f, ua };
            } else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 1.5e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ f, ua };
            }
        }
    }
    return NULL;
}

static int cnt(const Pt *pts, int n, double p1, double p3, double p5, double p7, double p9, int mode) {
    int d = 0;
    for (int i = 0; i < n; i++)
        if (f2u((float)eval_P(pts[i].f, p1, p3, p5, p7, p9, mode)) != pts[i].target) d++;
    return d;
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
    printf("Collected nlp=%d\n", nlp);

    double pi = 3.14159265358979323846;
    for (int mode = 0; mode < 4; mode++) {
        double p1 = pi;
        double p3 = L_S3 * pi * pi * pi;
        double p5 = L_S5 * pow(pi, 5);
        double p7 = L_S7 * pow(pi, 7);
        double p9 = L_S9 * pow(pi, 9);
        int best = cnt(lp, nlp, p1, p3, p5, p7, p9, mode);
        for (int step = 512; step >= 1 && best > 0; step /= 2) {
            int imp = 1;
            while (imp && best > 0) {
                imp = 0;
                for (int d1 = -1; d1 <= 1; d1++)
                for (int d3 = -1; d3 <= 1; d3++)
                for (int d5 = -1; d5 <= 1; d5++)
                for (int d7 = -1; d7 <= 1; d7++)
                for (int d9 = -1; d9 <= 1; d9++) {
                    double t1 = u2d(d2u(p1) + d1 * step);
                    double t3 = u2d(d2u(p3) + d3 * step);
                    double t5 = u2d(d2u(p5) + d5 * step);
                    double t7 = u2d(d2u(p7) + d7 * step);
                    double t9 = u2d(d2u(p9) + d9 * step);
                    int c = cnt(lp, nlp, t1, t3, t5, t7, t9, mode);
                    if (c < best) { best = c; p1=t1; p3=t3; p5=t5; p7=t7; p9=t9; imp = 1; }
                }
            }
        }
        printf("P(f) mode %d -> best=%d:\n  P1=%a P3=%a P5=%a P7=%a P9=%a\n", mode, best, p1, p3, p5, p7, p9);
    }
    return 0;
}
