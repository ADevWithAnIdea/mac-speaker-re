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

static inline double eval_T15_horner(double r, const double c[7]) {
    double r2 = r * r;
    double p = fma(r2, c[6], c[5]);
    p = fma(r2, p, c[4]);
    p = fma(r2, p, c[3]);
    p = fma(r2, p, c[2]);
    p = fma(r2, p, c[1]);
    p = fma(r2, p, c[0]);
    return fma(r * r2, p, r);
}

static inline double eval_T15_estrin(double r, const double c[7]) {
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double p01 = fma(r2, c[1], c[0]);
    double p23 = fma(r2, c[3], c[2]);
    double p45 = fma(r2, c[5], c[4]);
    double q0 = fma(r4, p23, p01);
    double q1 = fma(r4, c[6], p45);
    return fma(r * r2, fma(r8, q1, q0), r);
}

static void inspect_u(uint32_t u) {
    float x = u2f(u);
    float ay = apple_tanf(x);
    uint32_t ax = u & 0x7fffffffu;
    int e = (int)(ax >> 23) - 127;
    int k = (e >= 26) ? ((e - 23) & ~1) : 0;
    double dx = (double)x;
    double qh = dx * T2PI_HI[k];
    double qd = cr_rint(qh);
    int64_t q = (int64_t)qd;

    /* Variant A: frac = fma(dx, T2PI_LO[k], qh - qd) */
    double fracA = fma(dx, T2PI_LO[k], qh - qd);
    /* Variant B: frac = fma(dx, T2PI_HI[k], -qd) + dx * T2PI_LO[k] */
    double fracB = fma(dx, T2PI_HI[k], -qd) + dx * T2PI_LO[k];
    /* Variant C: frac = fma(dx, T2PI_LO[k], fma(dx, T2PI_HI[k], -qd)) */
    double fracC = fma(dx, T2PI_LO[k], fma(dx, T2PI_HI[k], -qd));
    /* Variant D: exact frac using qh - qd + dx * T2PI_LO[k] (unfused) */
    double fracD = (qh - qd) + dx * T2PI_LO[k];

    double fracs[4] = { fracA, fracB, fracC, fracD };
    const char *names[4] = { "fma(lo, qh-qd)", "fma(hi,-qd)+dx*lo", "fma(lo,fma(hi,-qd))", "(qh-qd)+dx*lo" };

    printf("=== u=%08x x=%.9g e=%d k=%d q=%lld apple=%08x (%.9g) ===\n",
           u, x, e, k, (long long)q, f2u(ay), ay);
    printf("  T2PI_HI[%d]=%a  T2PI_LO[%d]=%a\n", k, T2PI_HI[k], k, T2PI_LO[k]);
    printf("  qh=%a  qd=%a  qh-qd=%a  fma(dx,hi,-qd)=%a\n", qh, qd, qh-qd, fma(dx, T2PI_HI[k], -qd));
    for (int i = 0; i < 4; i++) {
        double r = fracs[i] * 0x1.921fb54442d18p+0;
        double vh = eval_T15_horner(r, TO);
        double ve = eval_T15_estrin(r, TO);
        if (q & 1) { vh = -1.0 / vh; ve = -1.0 / ve; }
        printf("  %-20s: frac=%a  horner=%a (%08x)  estrin=%a (%08x)\n",
               names[i], fracs[i], vh, f2u((float)vh), ve, f2u((float)ve));
    }
    /* Also check 1-ULP neighbors of T2PI_LO[k] and PIO2_HI */
    double pio2_m1 = u2d(d2u(0x1.921fb54442d18p+0) - 1);
    double pio2_p1 = u2d(d2u(0x1.921fb54442d18p+0) + 1);
    double r_m1 = fracA * pio2_m1, r_p1 = fracA * pio2_p1;
    double vm1 = -1.0 / eval_T15_horner(r_m1, TO);
    double vp1 = -1.0 / eval_T15_horner(r_p1, TO);
    printf("  PIO2-1ulp: %a (%08x)   PIO2+1ulp: %a (%08x)\n", vm1, f2u((float)vm1), vp1, f2u((float)vp1));
}

int main(void) {
    inspect_u(0x6feb0cb5u);
    inspect_u(0x7835eb2eu);
    return 0;
}
