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

static const double L_S3 = -0x1.55553c1e9edb2p-3;
static const double L_S5 =  0x1.110c7560525a3p-7;
static const double L_S7 = -0x1.9f0850ada46f9p-13;
static const double L_S9 =  0x1.5869c6d5a8eedp-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static inline double eval_S7(double r) { double r2=r*r; return fma(r*r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r); }
static inline double eval_C8(double r) { double r2=r*r; return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0); }
static inline double eval_S9(double t) { double t2=t*t; return fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t); }

typedef struct {
    uint32_t start, end;
    uint32_t su[256], cu[256];
    int ns, nc;
    uint64_t sd, cd;
} TArg;

static void *worker(void *arg) {
    TArg *a = (TArg *)arg;
    uint64_t sd = 0, cd = 0;
    for (uint64_t u = a->start; u < a->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        /* sinf */
        float ms;
        if (ax <= 0x42f00000u) {
            double dx = (double)x, qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            double r = fma(-qd, PIO2_HI, dx);
            double res = (q & 1) ? eval_C8(r) : eval_S7(r);
            if (q & 2) res = -res;
            ms = (float)res;
        } else {
            int e = (int)(ax >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            ms = (float)eval_S9(t);
        }
        if (f2u(ms) != f2u(p_sinf(x))) { sd++; if (a->ns < 256) a->su[a->ns++] = ax; }

        /* cosf */
        float mc;
        if (ax < 0x4c800000u) {
            double dx = (double)x, qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            double r = fma(-qd, PIO2_HI, dx);
            if (ax > 0x42f00000u) r = fma(-qd, PIO2_LO, r);
            double res = (q & 1) ? eval_S7(r) : eval_C8(r);
            if ((q + 1) & 2) res = -res;
            mc = (float)res;
        } else {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            mc = (float)eval_S9(t);
        }
        if (f2u(mc) != f2u(p_cosf(x))) { cd++; if (a->nc < 256) a->cu[a->nc++] = ax; }
    }
    a->sd = sd; a->cd = cd;
    return NULL;
}

int main(void) {
    pthread_t th[8];
    TArg ta[8];
    uint32_t total = 0x7f800000u, chunk = total / 8;
    for (int i = 0; i < 8; i++) {
        ta[i].start = i * chunk; ta[i].end = (i == 7) ? total : (i + 1) * chunk;
        ta[i].ns = ta[i].nc = 0;
        pthread_create(&th[i], NULL, worker, &ta[i]);
    }
    uint64_t sd = 0, cd = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); sd += ta[i].sd; cd += ta[i].cd; }
    printf("TOTAL positive [0, +Inf): sinf=%llu, cosf=%llu\n", (unsigned long long)sd, (unsigned long long)cd);

    /* Print ALL fast-path diffs and first 30 large-path diffs with exact residuals */
    int lp = 0;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < ta[i].ns; j++) {
            uint32_t ax = ta[i].su[j];
            float x = u2f(ax), a = p_sinf(x);
            if (ax <= 0x42f00000u) {
                double dx = (double)x, qd = rint(dx * INV_PIO2), r = fma(-qd, PIO2_HI, dx);
                int64_t q = (int64_t)qd;
                double res = (q & 1) ? eval_C8(r) : eval_S7(r);
                if (q & 2) res = -res;
                double mid = 0.5 * ((double)a + (double)(float)res);
                printf("FAST SIN: u=%08x x=%.9g q=%lld(%s) r=%+.12f res-mid=%+.3e\n",
                       ax, x, (long long)q, (q&1)?"C":"S", r, res - mid);
            } else if (lp < 25) {
                lp++;
                int e = (int)(ax >> 23) - 127, idx = (e >= 25) ? ((e - 23) >> 1) : 0;
                double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
                double frac = fma(dx, INVPI_LO[idx], q_hi - q);
                double t = frac * PI_D;
                if (((int64_t)q) & 1) t = -t;
                double res = eval_S9(t);
                double mid = 0.5 * ((double)a + (double)(float)res);
                printf("LARGE SIN: u=%08x e=%3d idx=%2d t=%+.12f res-mid=%+.3e (apple=%08x mine=%08x)\n",
                       ax, e, idx, t, res - mid, f2u(a), f2u((float)res));
            }
        }
        for (int j = 0; j < ta[i].nc; j++) {
            uint32_t ax = ta[i].cu[j];
            float x = u2f(ax), a = p_cosf(x);
            if (ax < 0x4c800000u) {
                double dx = (double)x, qd = rint(dx * INV_PIO2), r = fma(-qd, PIO2_HI, dx);
                if (ax > 0x42f00000u) r = fma(-qd, PIO2_LO, r);
                int64_t q = (int64_t)qd;
                double res = (q & 1) ? eval_S7(r) : eval_C8(r);
                if ((q + 1) & 2) res = -res;
                double mid = 0.5 * ((double)a + (double)(float)res);
                printf("FAST COS: u=%08x x=%.9g q=%lld(%s) r=%+.12f res-mid=%+.3e\n",
                       ax, x, (long long)q, (q&1)?"S":"C", r, res - mid);
            }
        }
    }
    return 0;
}
