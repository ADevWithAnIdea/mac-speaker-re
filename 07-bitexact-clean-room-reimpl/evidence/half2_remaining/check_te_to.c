#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "invpio2_106.h"

#pragma STDC FP_CONTRACT OFF

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static inline double cr_rint(double x) {
    return (x >= 0.0) ? (x + 0x1.0p52) - 0x1.0p52 : (x - 0x1.0p52) + 0x1.0p52;
}

static float (*volatile apple_tanf)(float) = tanf;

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

/* Check TE vs TO vs P_frac(8 params) */
int main(void) {
    printf("TE(r) - tan(r) on [0, pi/4]:\n");
    for (int i = 1; i <= 16; i++) {
        double r = i * 0.05;
        if (r > 0.785398) r = 0.7853981633974483;
        double e = eval_T15(r, TE) - tan(r);
        printf("  r=%.4f  TE_err=%+.6e  TO_err=%+.6e  (TO-TE)=%+.6e\n",
               r, e, eval_T15(r, TO) - tan(r), eval_T15(r, TO) - eval_T15(r, TE));
    }

    /* Check apple_tanf on q=2 (even, around pi) vs q=1 (odd, around pi/2):
       Wait: does Apple use TE on q=2 (even) and TO on q=1 (odd), or TO on BOTH?! */
    printf("\nChecking TE vs TO on q=1 (odd) and q=2 (even) and q=3 (odd) and q=4 (even):\n");
    double base[4] = { M_PI/2.0, M_PI, 1.5*M_PI, 2.0*M_PI };
    for (int qi = 0; qi < 4; qi++) {
        uint32_t u0 = f2u((float)(base[qi] - 0.78));
        uint32_t u1 = f2u((float)(base[qi] + 0.78));
        int dTE = 0, dTO = 0, n = 0;
        for (uint32_t u = u0; u <= u1; u += 13) {
            float x = u2f(u);
            double dx = (double)x;
            double qh = dx * T2PI_HI[0];
            double qd = cr_rint(qh);
            int64_t q = (int64_t)qd;
            if (q != qi + 1) continue;
            n++;
            double frac = fma(dx, T2PI_LO[0], qh - qd);
            double r = frac * 0x1.921fb54442d18p+0;
            double vE = eval_T15(r, TE);
            double vO = eval_T15(r, TO);
            if (q & 1) { vE = -1.0 / vE; vO = -1.0 / vO; }
            uint32_t ay = f2u(apple_tanf(x));
            if (f2u((float)vE) != ay) dTE++;
            if (f2u((float)vO) != ay) dTO++;
        }
        printf("  q=%d (%s): n=%d  dTE=%d  dTO=%d\n", qi+1, ((qi+1)&1)?"odd":"even", n, dTE, dTO);
    }

    /* Check if TO is actually a rational function r * P(r^2) / Q(r^2) or P(frac)!
       Wait: look at the 2 remaining diffs (u=6feb0cb5, u=7835eb2e) AND their neighbors:
       Check ALL diffs for |x| < 1e29! */
    return 0;
}
