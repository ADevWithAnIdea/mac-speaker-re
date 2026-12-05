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
static inline double cr_rint(double x) {
    return (x >= 0.0) ? (x + 0x1.0p52) - 0x1.0p52 : (x - 0x1.0p52) + 0x1.0p52;
}

static float (*volatile apple_tanf)(float) = tanf;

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

static double g_pio2;
static int g_mode;

typedef struct { uint32_t s, e; uint64_t d; } W;
static void *wfn(void *arg) {
    W *w = (W *)arg;
    uint64_t d = 0;
    for (uint32_t u = w->s; u < w->e; u++) {
        float x = u2f(u);
        double dx = (double)x;
        int e = (int)(u >> 23) - 127;
        int k = (e >= 26) ? ((e - 23) & ~1) : 0;
        double qh = dx * T2PI_HI[k];
        double qd = cr_rint(qh);
        int64_t q = (int64_t)qd;
        double frac = fma(dx, T2PI_LO[k], qh - qd);
        double v;
        if (g_mode == 0) {
            double r = frac * g_pio2;
            v = eval_T15(r, TO);
        } else {
            /* r = fma(frac, PIO2_HI, frac * PIO2_LO) */
            double r = fma(frac, 0x1.921fb54442d18p+0, frac * 0x1.1a62633145c07p-54);
            v = eval_T15(r, TO);
        }
        if (q & 1) v = -1.0 / v;
        if (f2u((float)v) != f2u(apple_tanf(x))) {
            d++;
            if (d <= 5) printf("  diff u=%08x e=%d q=%lld v=%a apple=%08x mine=%08x\n",
                               u, e, (long long)q, v, f2u(apple_tanf(x)), f2u((float)v));
        }
    }
    w->d = d;
    return NULL;
}

static uint64_t test_pos(double pio2, int mode, const char *label) {
    g_pio2 = pio2; g_mode = mode;
    uint32_t start = 0x3f490fdcu, end = 0x7f800000u;
    uint32_t span = (end - start) / 8;
    pthread_t th[8]; W w[8];
    for (int i = 0; i < 8; i++) {
        w[i].s = start + i * span;
        w[i].e = (i == 7) ? end : start + (i + 1) * span;
        pthread_create(&th[i], NULL, wfn, &w[i]);
    }
    uint64_t tot = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); tot += w[i].d; }
    printf("%s: pos_diffs = %llu / 1,077,342,244\n", label, (unsigned long long)tot);
    return tot;
}

int main(void) {
    test_pos(0x1.921fb54442d18p+0, 0, "PIO2_HI (0x...d18)");
    test_pos(0x1.921fb54442d19p+0, 0, "PIO2_HI+1 (0x...d19)");
    test_pos(0.0, 1, "PIO2_HI + PIO2_LO");
    return 0;
}
