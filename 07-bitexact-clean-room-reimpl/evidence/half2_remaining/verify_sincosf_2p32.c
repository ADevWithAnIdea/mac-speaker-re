#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double PI_D     = 0x1.921fb54442d18p+1;

static const double F_S3 = -0x1.555545268a223p-3;
static const double F_S5 =  0x1.11073afd1f19p-7;
static const double F_S7 = -0x1.9943e0ff37046p-13;
static const double F_C2 = -0x1.ffffffcb82e3p-2;
static const double F_C4 =  0x1.55553c78983f6p-5;
static const double F_C6 = -0x1.6c07f16911077p-10;
static const double F_C8 =  0x1.99169fcb075bdp-16;

static const double L_S3 = -0x1.55553c1e9ecdbp-3;
static const double L_S5 =  0x1.110c75604d1c1p-7;
static const double L_S7 = -0x1.9f0850ac24796p-13;
static const double L_S9 =  0x1.5869c6ba70ed4p-19;

static inline double eval_S7(double r) { double r2=r*r; return fma(r*r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r); }
static inline double eval_C8(double r) { double r2=r*r; return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0); }
static inline double eval_S9(double t) { double t2=t*t; return fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t); }

static inline float cr_sinf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0) return x;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? u2f(0x7fc00000u) : (x + x);
    if (ax <= 0x42f00000u) {
        double dx = (double)x, qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_HI, dx);
        double res = (q & 1) ? eval_C8(r) : eval_S7(r);
        if (q & 2) res = -res;
        return (float)res;
    }
    int e = (int)(ax >> 23) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
    double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

static inline float cr_cosf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? u2f(0x7fc00000u) : (u2f(ax) + u2f(ax));
    if (ax < 0x4c800000u) {
        double dx = (double)u2f(ax), qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_HI, dx);
        if (ax > 0x42f00000u) r = fma(-qd, PIO2_LO, r);
        double res = (q & 1) ? eval_S7(r) : eval_C8(r);
        if ((q + 1) & 2) res = -res;
        return (float)res;
    }
    int e = (int)(ax >> 23) - 127;
    int idx = (e - 23) >> 1;
    double dx = (double)u2f(ax), q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
    double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

typedef struct {
    uint64_t start, end;
    uint64_t sd, cd;
    uint32_t su[16], cu[16];
    int ns, nc;
} W;

static void *worker(void *arg) {
    W *w = (W *)arg;
    uint64_t sd = 0, cd = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        float x = u2f((uint32_t)u);
        if (f2u(cr_sinf(x)) != f2u(p_sinf(x))) { sd++; if (w->ns < 16) w->su[w->ns++] = (uint32_t)u; }
        if (f2u(cr_cosf(x)) != f2u(p_cosf(x))) { cd++; if (w->nc < 16) w->cu[w->nc++] = (uint32_t)u; }
    }
    w->sd = sd; w->cd = cd;
    return NULL;
}

int main(void) {
    pthread_t th[8]; W w[8];
    uint64_t total = 1ULL << 32, chunk = total / 8;
    for (int i = 0; i < 8; i++) {
        w[i].start = i * chunk; w[i].end = (i + 1) * chunk;
        w[i].ns = w[i].nc = 0;
        pthread_create(&th[i], NULL, worker, &w[i]);
    }
    uint64_t sd = 0, cd = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); sd += w[i].sd; cd += w[i].cd; }
    printf("EXHAUSTIVE 2^32 (4,294,967,296) RESULT:\n");
    printf("  cr_sinf diffs = %llu / 4294967296\n", (unsigned long long)sd);
    printf("  cr_cosf diffs = %llu / 4294967296\n", (unsigned long long)cd);
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < w[i].ns; j++) {
            uint32_t u = w[i].su[j];
            printf("  SIN diff: u=%08x apple=%08x mine=%08x\n", u, f2u(p_sinf(u2f(u))), f2u(cr_sinf(u2f(u))));
        }
        for (int j = 0; j < w[i].nc; j++) {
            uint32_t u = w[i].cu[j];
            printf("  COS diff: u=%08x apple=%08x mine=%08x\n", u, f2u(p_cosf(u2f(u))), f2u(cr_cosf(u2f(u))));
        }
    }
    return 0;
}
