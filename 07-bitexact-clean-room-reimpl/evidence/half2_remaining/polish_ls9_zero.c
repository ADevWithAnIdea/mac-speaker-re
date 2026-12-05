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
static double L_S3 = -0x1.55553c1e9ecdbp-3;
static double L_S5 =  0x1.110c75604d201p-7;
static double L_S7 = -0x1.9f0850ac24796p-13;
static double L_S9 =  0x1.5869c6ba70f54p-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

typedef struct { double t; uint32_t target; } Pt;
typedef struct { uint32_t start, end; Pt *lp; int nlp, cap; } CArg;

static inline double eval_S9_mode(double t, double s3, double s5, double s7, double s9, int mode) {
    double t2 = t * t;
    if (mode == 0) return fma(t * t2, fma(t2, fma(t2, fma(t2, s9, s7), s5), s3), t);
    if (mode == 1) return t * fma(t2, fma(t2, fma(t2, fma(t2, s9, s7), s5), s3), 1.0);
    if (mode == 2) return fma(t * t2, fma(t2 * t2, fma(t2, s9, s7), fma(t2, s5, s3)), t);
    return t + (t * t2) * (s3 + t2 * (s5 + t2 * (s7 + t2 * s9)));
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
            double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double v = eval_S9_mode(t, L_S3, L_S5, L_S7, L_S9, 0);
            float a = p_sinf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ t, ua };
            } else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 1.5e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ t, ua };
            }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double v = eval_S9_mode(t, L_S3, L_S5, L_S7, L_S9, 0);
            float a = p_cosf(x), mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ t, ua };
            } else {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 1.5e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ t, ua };
            }
        }
    }
    return NULL;
}

static int cnt(const Pt *pts, int n, double s3, double s5, double s7, double s9, int mode) {
    int d = 0;
    for (int i = 0; i < n; i++)
        if (f2u((float)eval_S9_mode(pts[i].t, s3, s5, s7, s9, mode)) != pts[i].target) d++;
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
    printf("Collected ALL near-midpoint pts (<1.5e-15): nlp=%d\n", nlp);

    for (int mode = 0; mode < 4; mode++) {
        double bl3 = L_S3, bl5 = L_S5, bl7 = L_S7, bl9 = L_S9;
        int best = cnt(lp, nlp, bl3, bl5, bl7, bl9, mode);
        for (int step = 64; step >= 1 && best > 0; step /= 2) {
            int imp = 1;
            while (imp && best > 0) {
                imp = 0;
                for (int d3 = -1; d3 <= 1; d3++)
                for (int d5 = -1; d5 <= 1; d5++)
                for (int d7 = -1; d7 <= 1; d7++)
                for (int d9 = -1; d9 <= 1; d9++) {
                    double t3 = u2d(d2u(bl3) + d3 * step);
                    double t5 = u2d(d2u(bl5) + d5 * step);
                    double t7 = u2d(d2u(bl7) + d7 * step);
                    double t9 = u2d(d2u(bl9) + d9 * step);
                    int c = cnt(lp, nlp, t3, t5, t7, t9, mode);
                    if (c < best) { best = c; bl3 = t3; bl5 = t5; bl7 = t7; bl9 = t9; imp = 1; }
                }
            }
        }
        printf("mode %d -> best=%d: S3=%a S5=%a S7=%a S9=%a\n", mode, best, bl3, bl5, bl7, bl9);
    }
    return 0;
}
