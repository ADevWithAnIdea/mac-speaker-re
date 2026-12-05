#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "invpio2_106.h"

#pragma STDC FP_CONTRACT OFF

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static inline uint64_t d2u(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static inline double u2d(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }

static float (*volatile apple_exp2f)(float) = exp2f;
static float (*volatile apple_tanf)(float) = tanf;

/* Copy CR_EXP2_T_128 from apple_libm_extra.c via include or inline */
#include "/Users/user/gravity/audio_investigation/bitexact_reimpl/primitives/apple_libm_extra.c"

static inline double cr_rint_portable(double x) {
    /* IEEE 754 round-to-nearest-even for |x| < 2^52 */
    double t = (x >= 0.0) ? (x + 0x1.0p52) - 0x1.0p52 : (x - 0x1.0p52) + 0x1.0p52;
    return t;
}

static float my_exp2f(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return 1.0f;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return (ux >> 31) ? 0.0f : x;
    }
    if (x >= 128.0f) return u2f(0x7f800000u);
    if (x <= -150.0f) return 0.0f;
    double dx = (double)x;
    double kd = cr_rint_portable(dx * 128.0);
    int64_t k = (int64_t)kd;
    double r = dx - kd * 0x1.0p-7;
    uint64_t tb = d2u(CR_EXP2_T_128[(uint64_t)k & 127u]);
    int64_t sh = k >> 7;
    double scale = u2d(tb + ((uint64_t)sh << 52));
    double p = fma(r, fma(r, 0x1.ebfbdff280000p-3, 0x1.62e4453e10400p-1), 1.0);
    return (float)(scale * p);
}

static const double TE[7] = {
    0x1.555555d8dc1e9p-2,
    0x1.1110746d26d16p-3,
    0x1.ba586aa6c3b53p-5,
    0x1.61eb5070b9904p-6,
    0x1.487db0ed7fa04p-7,
    0x1.1e9c3e3eedd1p-10,
    0x1.fe5dba2c7dfa6p-9
};

static const double TO[7] = {
    0x1.55559bdd25b2fp-2,
    0x1.10feafbea0e49p-3,
    0x1.bd40cbbe57265p-5,
    0x1.4645603309cd3p-6,
    0x1.cc6d6afac5179p-7,
    -0x1.d933224e03055p-9,
    0x1.8b8ca64bd2dc9p-8
};

static inline double eval_T15(double r, const double c[7]) {
    double r2 = r * r;
    double p = fma(r2, c[6], c[5]);
    p = fma(r2, p, c[4]);
    p = fma(r2, p, c[3]);
    p = fma(r2, p, c[2]);
    p = fma(r2, p, c[1]);
    p = fma(r2, p, c[0]);
    return fma(r * r2, p, r);
}

static float my_tanf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return u2f(0x7fc00000u);
    }
    if (ax <= 0x3f490fdbu) {
        if (ax < 0x38000000u) return x;
        return (float)eval_T15((double)x, TE);
    }
    double dx = (double)x;
    int e = (int)(ax >> 23) - 127;
    int k = (e >= 26) ? ((e - 23) & ~1) : 0;
    double qh = dx * T2PI_HI[k];
    double qd = cr_rint_portable(qh);
    int64_t q = (int64_t)qd;
    double frac = fma(dx, T2PI_LO[k], qh - qd);
    double r = frac * 0x1.921fb54442d18p+0;
    double v = eval_T15(r, TO);
    if (q & 1) v = -1.0 / v;
    return (float)v;
}

typedef struct {
    uint64_t start, end;
    uint64_t exp2_diffs;
    uint64_t tan_diffs;
} Worker;

static void *worker_fn(void *arg) {
    Worker *w = (Worker *)arg;
    uint64_t ed = 0, td = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        float x = u2f((uint32_t)u);
        uint32_t ae = f2u(apple_exp2f(x));
        uint32_t me = f2u(my_exp2f(x));
        if (ae != me) {
            ed++;
            if (ed <= 10) {
                printf("exp2f diff: u=%08x x=%.9g apple=%08x mine=%08x\n",
                       (uint32_t)u, x, ae, me);
            }
        }
        uint32_t at = f2u(apple_tanf(x));
        uint32_t mt = f2u(my_tanf(x));
        if (at != mt) {
            td++;
            if (td <= 10) {
                uint32_t ax = (uint32_t)u & 0x7fffffffu;
                int e = (int)(ax >> 23) - 127;
                int k = (e >= 26) ? ((e - 23) & ~1) : 0;
                double dx = (double)x;
                double qh = dx * T2PI_HI[k];
                double qd = cr_rint_portable(qh);
                int64_t q = (int64_t)qd;
                double frac = fma(dx, T2PI_LO[k], qh - qd);
                double r = frac * 0x1.921fb54442d18p+0;
                double v = eval_T15(r, TO);
                if (q & 1) v = -1.0 / v;
                printf("tanf diff: u=%08x x=%.9g e=%d k=%d q=%lld frac=%+.17g r=%+.17g v=%a apple=%08x mine=%08x\n",
                       (uint32_t)u, x, e, k, (long long)q, frac, r, v, at, mt);
            }
        }
    }
    w->exp2_diffs = ed;
    w->tan_diffs = td;
    return NULL;
}

int main(void) {
    pthread_t th[8];
    Worker w[8];
    uint64_t step = (1ULL << 32) / 8;
    for (int i = 0; i < 8; i++) {
        w[i].start = i * step;
        w[i].end = (i == 7) ? (1ULL << 32) : (i + 1) * step;
        w[i].exp2_diffs = 0;
        w[i].tan_diffs = 0;
        pthread_create(&th[i], NULL, worker_fn, &w[i]);
    }
    uint64_t tot_e = 0, tot_t = 0;
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
        tot_e += w[i].exp2_diffs;
        tot_t += w[i].tan_diffs;
    }
    printf("\nTOTAL exp2f diffs: %llu / 4,294,967,296\n", (unsigned long long)tot_e);
    printf("TOTAL tanf  diffs: %llu / 4,294,967,296\n", (unsigned long long)tot_t);
    return 0;
}
