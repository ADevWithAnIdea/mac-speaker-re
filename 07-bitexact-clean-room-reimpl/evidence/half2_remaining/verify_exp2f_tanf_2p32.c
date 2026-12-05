#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpio2_106.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static double EXP2_T[128];

static inline float cr_exp2f(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return 1.0f;
    if (ax >= 0x7f800000u) {
        if (ax == 0x7f800000u) return (ux >> 31) ? 0.0f : x;
        return x + x;
    }
    if (x >= 128.0f) return u2f(0x7f800000u);
    if (x <= -150.0f) return 0.0f;
    double dx = (double)x;
    double kd = round(dx * 128.0);
    int64_t k = (int64_t)kd;
    double r = dx - kd * (1.0 / 128.0);
    int j = (int)(k & 127);
    int e = (int)(k >> 7);
    uint64_t tb;
    memcpy(&tb, &EXP2_T[j], 8);
    tb += (uint64_t)((int64_t)e << 52);
    double scale;
    memcpy(&scale, &tb, 8);
    const double E1 = 0x1.62e4453e10400p-1;
    const double E2 = 0x1.ebfbdff280000p-3;
    return (float)(scale * fma(r, fma(r, E2, E1), 1.0));
}

static const double TE[7] = {
    0x1.555555d8dc1e9p-2, 0x1.1110746d26d16p-3, 0x1.ba586aa6c3b53p-5,
    0x1.61eb5070b9904p-6, 0x1.487db0ed7fa04p-7, 0x1.1e9c3e3eedd1p-10,
    0x1.fe5dba2c7dfa6p-9
};
static const double TO[7] = {
    0x1.55559bdd4aaf6p-2, 0x1.10feafb7e6742p-3, 0x1.bd40ccacd483ap-5,
    0x1.464557df921e2p-6, 0x1.cc6d92fb7fd03p-7, -0x1.d933e6d8f8a09p-9,
    0x1.8b8cd69031e46p-8
};
static inline double eval_T15(double r, const double *c) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c[6], c[5]), c[4]), c[3]), c[2]), c[1]), c[0]), r);
}

static inline float cr_tanf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return x;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? u2f(0x7fc00000u) : (x + x);
    if (ax <= 0x3f490fdbu) { /* |x| <= pi/4 */
        return (float)eval_T15((double)x, TE);
    }
    int e = (int)(ax >> 23) - 127;
    int k = (e >= 26) ? ((e - 23) & ~1) : 0;
    double dx = (double)x;
    double qh = dx * T2PI_HI[k];
    double qd = rint(qh);
    int64_t q = (int64_t)qd;
    double r = fma(dx, T2PI_LO[k], qh - qd) * 0x1.921fb54442d18p+0;
    double tv = eval_T15(r, TO);
    return (float)((q & 1) ? (-1.0 / tv) : tv);
}

static float (*volatile p_exp2f)(float) = exp2f;
static float (*volatile p_tanf)(float)  = tanf;

typedef struct {
    uint64_t start, end;
    uint64_t de, dt;
    uint32_t ex_e[8], ex_t[16];
    int ne, nt;
} W;

static void *worker(void *arg) {
    W *w = (W *)arg;
    uint64_t de = 0, dt = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        float x = u2f((uint32_t)u);
        if (f2u(cr_exp2f(x)) != f2u(p_exp2f(x))) { de++; if (w->ne < 8) w->ex_e[w->ne++] = (uint32_t)u; }
        if (f2u(cr_tanf(x))  != f2u(p_tanf(x)))  { dt++; if (w->nt < 16) w->ex_t[w->nt++] = (uint32_t)u; }
    }
    w->de = de; w->dt = dt;
    return NULL;
}

int main(void) {
    double (*volatile p_exp2)(double) = exp2;
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    pthread_t th[8]; W w[8];
    uint64_t total = 1ULL << 32, chunk = total / 8;
    for (int i = 0; i < 8; i++) {
        w[i].start = i * chunk; w[i].end = (i + 1) * chunk;
        w[i].ne = w[i].nt = 0;
        pthread_create(&th[i], NULL, worker, &w[i]);
    }
    uint64_t de = 0, dt = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); de += w[i].de; dt += w[i].dt; }
    printf("EXHAUSTIVE 2^32:\n");
    printf("  cr_exp2f diffs = %llu / 4,294,967,296\n", (unsigned long long)de);
    printf("  cr_tanf  diffs = %llu / 4,294,967,296\n", (unsigned long long)dt);
    int printed = 0;
    for (int i = 0; i < 8 && printed < 20; i++) {
        for (int j = 0; j < w[i].nt && printed < 20; j++) {
            uint32_t u = w[i].ex_t[j];
            printf("  TAN diff: u=%08x (e=%d, x=%.9g) apple=%08x mine=%08x\n",
                   u, (int)((u>>23)&0xff)-127, u2f(u), f2u(p_tanf(u2f(u))), f2u(cr_tanf(u2f(u))));
            printed++;
        }
    }
    return 0;
}
