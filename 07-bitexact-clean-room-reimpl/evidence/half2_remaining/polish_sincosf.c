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

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double PI_D     = 0x1.921fb54442d18p+1;

static double F_S3 = -0x1.555545268a243p-3;
static double F_S5 =  0x1.11073afd1f1dp-7;
static double F_S7 = -0x1.9943e0ff37086p-13;
static double F_C2 = -0x1.ffffffcb82e3p-2;
static double F_C4 =  0x1.55553c78983f6p-5;
static double F_C6 = -0x1.6c07f16911077p-10;
static double F_C8 =  0x1.99169fcb075bdp-16;

static double L_S3 = -0x1.55553c1e9ecf3p-3;
static double L_S5 =  0x1.110c75604d269p-7;
static double L_S7 = -0x1.9f0850ac247fep-13;
static double L_S9 =  0x1.5869c6ba70fbcp-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static inline double eval_S7(double r, double s3, double s5, double s7) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
}
static inline double eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0);
}
static inline double eval_S9(double t, double s3, double s5, double s7, double s9) {
    double t2 = t * t;
    return fma(t * t2, fma(t2, fma(t2, fma(t2, s9, s7), s5), s3), t);
}

/* Step 1: Collect all near-midpoint points (within 2e-15 of midpoint) for F_S7 and L_S9,
   then do integer-ULP coordinate search to hit 0 diffs on ALL of them! */
typedef struct { double r; uint32_t target; double sgn; } Pt;

typedef struct {
    uint32_t start, end;
    Pt *fp, *lp;
    int nfp, nlp, cap;
} CArg;

static void *collect(void *arg) {
    CArg *c = (CArg *)arg;
    for (uint64_t u = c->start; u < c->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        /* Fast S7 from sinf <= 120 and cosf < 2^26 */
        if (ax <= 0x42f00000u && ax >= 0x3d000000u) {
            double dx = (double)x, qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            if ((q & 1) == 0) {
                double r = fma(-qd, PIO2_HI, dx);
                double sgn = (q & 2) ? -1.0 : 1.0;
                double v = sgn * eval_S7(r, F_S3, F_S5, F_S7);
                float a = p_sinf(x);
                float mf = (float)v;
                uint32_t ua = f2u(a);
                if (f2u(mf) != ua) {
                    if (c->nfp < c->cap) c->fp[c->nfp++] = (Pt){ r, ua, sgn };
                } else {
                    float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                    double mid = 0.5 * ((double)mf + (double)nb);
                    if (fabs(v - mid) < 2e-15 && c->nfp < c->cap)
                        c->fp[c->nfp++] = (Pt){ r, ua, sgn };
                }
            }
        }
        if (ax < 0x4c800000u && ax >= 0x3f490fdcu) {
            double dx = (double)x, qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            if ((q & 1) == 1) {
                double r = fma(-qd, PIO2_HI, dx);
                if (ax > 0x42f00000u) r = fma(-qd, PIO2_LO, r);
                double sgn = ((q + 1) & 2) ? -1.0 : 1.0;
                double v = sgn * eval_S7(r, F_S3, F_S5, F_S7);
                float a = p_cosf(x);
                float mf = (float)v;
                uint32_t ua = f2u(a);
                if (f2u(mf) != ua) {
                    if (c->nfp < c->cap) c->fp[c->nfp++] = (Pt){ r, ua, sgn };
                } else {
                    float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                    double mid = 0.5 * ((double)mf + (double)nb);
                    if (fabs(v - mid) < 2e-15 && c->nfp < c->cap)
                        c->fp[c->nfp++] = (Pt){ r, ua, sgn };
                }
            }
        }
        /* Large S9 from sinf > 120 and cosf >= 2^26 */
        if (ax > 0x42f00000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double v = eval_S9(t, L_S3, L_S5, L_S7, L_S9);
            float a = p_sinf(x);
            float mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ t, ua, 1.0 };
            } else if ((u & 0x7) == 0) {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 3e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ t, ua, 1.0 };
            }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double v = eval_S9(t, L_S3, L_S5, L_S7, L_S9);
            float a = p_cosf(x);
            float mf = (float)v;
            uint32_t ua = f2u(a);
            if (f2u(mf) != ua) {
                if (c->nlp < c->cap) c->lp[c->nlp++] = (Pt){ t, ua, 1.0 };
            } else if ((u & 0x7) == 0) {
                float nb = (v > (double)mf) ? u2f(f2u(mf) + (mf >= 0 ? 1 : -1)) : u2f(f2u(mf) + (mf >= 0 ? -1 : 1));
                double mid = 0.5 * ((double)mf + (double)nb);
                if (fabs(v - mid) < 3e-15 && c->nlp < c->cap)
                    c->lp[c->nlp++] = (Pt){ t, ua, 1.0 };
            }
        }
    }
    return NULL;
}

static int count_fs(const Pt *pts, int n, double s3, double s5, double s7) {
    int d = 0;
    for (int i = 0; i < n; i++)
        if (f2u((float)(pts[i].sgn * eval_S7(pts[i].r, s3, s5, s7))) != pts[i].target) d++;
    return d;
}
static int count_ls(const Pt *pts, int n, double s3, double s5, double s7, double s9) {
    int d = 0;
    for (int i = 0; i < n; i++)
        if (f2u((float)eval_S9(pts[i].r, s3, s5, s7, s9)) != pts[i].target) d++;
    return d;
}

int main(void) {
    pthread_t th[8]; CArg ca[8];
    const int CAP = 50000;
    uint32_t total = 0x7f800000u, chunk = total / 8;
    for (int i = 0; i < 8; i++) {
        ca[i].start = i * chunk; ca[i].end = (i == 7) ? total : (i + 1) * chunk;
        ca[i].fp = malloc(CAP * sizeof(Pt)); ca[i].lp = malloc(CAP * sizeof(Pt));
        ca[i].nfp = ca[i].nlp = 0; ca[i].cap = CAP;
        pthread_create(&th[i], NULL, collect, &ca[i]);
    }
    int nfp = 0, nlp = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); nfp += ca[i].nfp; nlp += ca[i].nlp; }
    Pt *fp = malloc(nfp * sizeof(Pt)), *lp = malloc(nlp * sizeof(Pt));
    int p1 = 0, p2 = 0;
    for (int i = 0; i < 8; i++) {
        memcpy(fp + p1, ca[i].fp, ca[i].nfp * sizeof(Pt)); p1 += ca[i].nfp;
        memcpy(lp + p2, ca[i].lp, ca[i].nlp * sizeof(Pt)); p2 += ca[i].nlp;
    }
    printf("Collected near-midpoint pts: nfp=%d (cur diffs=%d), nlp=%d (cur diffs=%d)\n",
           nfp, count_fs(fp, nfp, F_S3, F_S5, F_S7),
           nlp, count_ls(lp, nlp, L_S3, L_S5, L_S7, L_S9));

    /* Coordinate + pairwise ULP search on F_S7 */
    double bf3 = F_S3, bf5 = F_S5, bf7 = F_S7;
    int best_f = count_fs(fp, nfp, bf3, bf5, bf7);
    for (int step = 32; step >= 1 && best_f > 0; step /= 2) {
        int improved = 1;
        while (improved && best_f > 0) {
            improved = 0;
            for (int d3 = -2; d3 <= 2; d3++)
            for (int d5 = -2; d5 <= 2; d5++)
            for (int d7 = -2; d7 <= 2; d7++) {
                double t3 = u2d(d2u(bf3) + d3 * step);
                double t5 = u2d(d2u(bf5) + d5 * step);
                double t7 = u2d(d2u(bf7) + d7 * step);
                int c = count_fs(fp, nfp, t3, t5, t7);
                if (c < best_f) { best_f = c; bf3 = t3; bf5 = t5; bf7 = t7; improved = 1; }
            }
        }
    }
    printf("Best F_S7 (%d diffs): F_S3=%a F_S5=%a F_S7=%a\n", best_f, bf3, bf5, bf7);

    /* Coordinate search on L_S9 */
    double bl3 = L_S3, bl5 = L_S5, bl7 = L_S7, bl9 = L_S9;
    int best_l = count_ls(lp, nlp, bl3, bl5, bl7, bl9);
    for (int step = 64; step >= 1 && best_l > 0; step /= 2) {
        int improved = 1;
        while (improved && best_l > 0) {
            improved = 0;
            for (int d3 = -1; d3 <= 1; d3++)
            for (int d5 = -1; d5 <= 1; d5++)
            for (int d7 = -1; d7 <= 1; d7++)
            for (int d9 = -1; d9 <= 1; d9++) {
                double t3 = u2d(d2u(bl3) + d3 * step);
                double t5 = u2d(d2u(bl5) + d5 * step);
                double t7 = u2d(d2u(bl7) + d7 * step);
                double t9 = u2d(d2u(bl9) + d9 * step);
                int c = count_ls(lp, nlp, t3, t5, t7, t9);
                if (c < best_l) { best_l = c; bl3 = t3; bl5 = t5; bl7 = t7; bl9 = t9; improved = 1; }
            }
        }
    }
    printf("Best L_S9 (%d diffs): L_S3=%a L_S5=%a L_S7=%a L_S9=%a\n", best_l, bl3, bl5, bl7, bl9);
    return 0;
}
