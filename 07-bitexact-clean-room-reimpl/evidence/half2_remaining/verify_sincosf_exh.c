#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* Small-arg S7 / C8 */
static const double F_S3 = -0x1.55554526896fcp-3;
static const double F_S5 =  0x1.11073afcc5e7dp-7;
static const double F_S7 = -0x1.9943e0dfb6049p-13;

static const double F_C2 = -0x1.ffffffcb82acap-2;
static const double F_C4 =  0x1.55553c78802f1p-5;
static const double F_C6 = -0x1.6c07f15eaa9e4p-10;
static const double F_C8 =  0x1.99169d3406e68p-16;

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;

/* Large-arg S9 */
static const double L_S3 = -0x1.55553c1e9edb2p-3;
static const double L_S5 =  0x1.110c7560525a3p-7;
static const double L_S7 = -0x1.9f0850ada46f9p-13;
static const double L_S9 =  0x1.5869c6d5a8eedp-19;
static const double PI_D =  0x1.921fb54442d18p+1;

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

static inline float cr_sinf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0) return x;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? u2f(0x7fc00000u) : (x + x);
    if (ax <= 0x42f00000u) { /* |x| <= 120.0f */
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_HI, dx);
        double res = (q & 1) ? eval_C8(r) : eval_S7(r);
        if (q & 2) res = -res;
        return (float)res;
    }
    int e = (int)(ax >> 23) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double q_hi = dx * INVPI_HI[idx];
    double q = rint(q_hi);
    double frac = fma(dx, INVPI_LO[idx], q_hi - q);
    double t = frac * PI_D;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

static inline float cr_cosf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? u2f(0x7fc00000u) : (u2f(ax) + u2f(ax));
    if (ax < 0x4c800000u) { /* |x| < 2^26 */
        double dx = (double)u2f(ax);
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        double res = (q & 1) ? eval_S7(r) : eval_C8(r);
        if ((q + 1) & 2) res = -res;
        return (float)res;
    }
    int e = (int)(ax >> 23) - 127;
    int idx = (e - 23) >> 1;
    double dx = (double)u2f(ax);
    double q_hi = dx * INVPI_HI[idx];
    double q = rint(q_hi + 0.5);
    double frac = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q);
    double t = frac * PI_D;
    if (((int64_t)q) & 1) t = -t;
    return (float)eval_S9(t);
}

typedef struct {
    uint32_t start, end;
    uint64_t sin_diffs, cos_diffs;
    uint32_t sin_ex[8], cos_ex[8];
    int n_sex, n_cex;
} Task;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static void *worker(void *arg) {
    Task *t = (Task *)arg;
    uint64_t sd = 0, cd = 0;
    int ns = 0, nc = 0;
    for (uint64_t u = t->start; u < t->end; u++) {
        float x = u2f((uint32_t)u);
        if (f2u(cr_sinf(x)) != f2u(p_sinf(x))) {
            sd++;
            if (ns < 8) t->sin_ex[ns++] = (uint32_t)u;
        }
        if (f2u(cr_cosf(x)) != f2u(p_cosf(x))) {
            cd++;
            if (nc < 8) t->cos_ex[nc++] = (uint32_t)u;
        }
    }
    t->sin_diffs = sd; t->cos_diffs = cd;
    t->n_sex = ns; t->n_cex = nc;
    return NULL;
}

int main(void) {
    /* First test special values including NaN payloads, +-0, +-Inf, negative inputs */
    uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
        0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u,
        0xbf800000u, 0xc2f00000u, 0xc2f00001u, 0xcc800000u, 0xcc800001u
    };
    for (int i = 0; i < (int)(sizeof(specials)/4); i++) {
        float x = u2f(specials[i]);
        uint32_t sa = f2u(p_sinf(x)), sm = f2u(cr_sinf(x));
        uint32_t ca = f2u(p_cosf(x)), cm = f2u(cr_cosf(x));
        if (sa != sm || ca != cm)
            printf("SPECIAL u=%08x: sin(a=%08x m=%08x) cos(a=%08x m=%08x)\n", specials[i], sa, sm, ca, cm);
    }

    /* Full positive float32 sweep [0, 0x7f800000) across 8 threads */
    const int NT = 8;
    pthread_t th[8];
    Task tasks[8];
    uint32_t total = 0x7f800000u;
    uint32_t chunk = total / NT;
    for (int i = 0; i < NT; i++) {
        tasks[i].start = i * chunk;
        tasks[i].end = (i == NT - 1) ? total : (i + 1) * chunk;
        pthread_create(&th[i], NULL, worker, &tasks[i]);
    }
    uint64_t sd = 0, cd = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        sd += tasks[i].sin_diffs;
        cd += tasks[i].cos_diffs;
    }
    printf("FULL POSITIVE [0, +Inf) (2,139,095,040 floats):\n");
    printf("  cr_sinf diffs = %llu\n", (unsigned long long)sd);
    printf("  cr_cosf diffs = %llu\n", (unsigned long long)cd);
    for (int i = 0; i < NT; i++) {
        for (int j = 0; j < tasks[i].n_sex; j++) {
            uint32_t u = tasks[i].sin_ex[j];
            printf("  sin diff: u=%08x (e=%d, x=%.9g) apple=%08x mine=%08x\n",
                   u, (int)(u>>23)-127, u2f(u), f2u(p_sinf(u2f(u))), f2u(cr_sinf(u2f(u))));
        }
        for (int j = 0; j < tasks[i].n_cex; j++) {
            uint32_t u = tasks[i].cos_ex[j];
            printf("  cos diff: u=%08x (e=%d, x=%.9g) apple=%08x mine=%08x\n",
                   u, (int)(u>>23)-127, u2f(u), f2u(p_cosf(u2f(u))), f2u(cr_cosf(u2f(u))));
        }
    }
    return 0;
}
